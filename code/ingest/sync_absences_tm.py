"""从 Transfermarkt 采集 12 联赛赛前伤病与停赛快照。

特点：
- 复用 sync_coaches_tm 的礼貌抓取与解析工具，单页间隔 >= 0.9s，最大翻页上限 15
- 写入 SQLite（tm_absences_snapshot），按 (snapshot_date, league, absence_type) 事务幂等替换
- 抓取失败时保留旧快照并在末尾汇总失败列表
- 导出最新 snapshot_date 快照至 output/分析基础/赛前伤停快照_TM.csv
"""
import sys as _sys
from pathlib import Path as _Path
_CODE_DIR = str(_Path(__file__).resolve().parents[1])
if _CODE_DIR not in _sys.path:
    _sys.path.insert(0, _CODE_DIR)

import argparse
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from datetime import date, datetime, timezone

import requests
from bs4 import BeautifulSoup

from core.common import DB, ROOT, connect, write_csv, write_with_retry
from core.team_lookup import load_team_names, resolve_team
from ingest.sync_coaches_tm import (
    BASE,
    FetchBlockedError,
    FetchFailedError,
    HEADERS,
    LEAGUES,
    REQUEST_SLEEP,
    get_html,
    parse_int,
    parse_tm_date,
)

ABSENCE_ENDPOINTS = (
    ('suspension', 'sperrenausfaelle'),
    ('injury', 'verletztespieler'),
)
ABSENCE_LABELS = {'suspension': '停赛', 'injury': '伤病'}
PAGE_SLEEP = max(REQUEST_SLEEP, 0.9)
MAX_PAGES = 15
OUT_CSV = ROOT / 'output' / '分析基础' / '赛前伤停快照_TM.csv'
CSV_HEADERS = [
    '快照日期', '联赛', '伤停类型', '球队ID', '球队名',
    '球员ID', '球员名', '位置', '原因', '预计复出/截止日',
    '禁赛场次', '身价', '采集时间',
]

_PLAYER_ID_RE = re.compile(r'/spieler/(\d+)')
_CLUB_ID_RE = re.compile(r'/verein/(\d+)')
_PAGE_RE = re.compile(r'/page/(\d+)')


def ensure_table(conn):
    """创建 tm_absences_snapshot 与 tm_absences_runs 表，并将旧 4 列主键平滑迁移为含 fetched_at 的 5 列主键。"""
    conn.execute('''CREATE TABLE IF NOT EXISTS tm_absences_runs (
        snapshot_date TEXT NOT NULL,
        fetched_at TEXT NOT NULL,
        league TEXT NOT NULL,
        absence_type TEXT NOT NULL,
        status TEXT NOT NULL,
        row_count INTEGER,
        PRIMARY KEY (snapshot_date, fetched_at, league, absence_type)
    )''')
    cols = conn.execute("PRAGMA table_info('tm_absences_snapshot')").fetchall()
    if not cols:
        conn.execute('''CREATE TABLE IF NOT EXISTS tm_absences_snapshot (
            snapshot_date TEXT NOT NULL,
            league TEXT NOT NULL,
            absence_type TEXT NOT NULL,
            tm_player_id TEXT NOT NULL,
            player_name TEXT NOT NULL,
            position TEXT,
            tm_club_id TEXT,
            club_name TEXT NOT NULL,
            team_id TEXT,
            reason TEXT,
            until_date TEXT,
            matches_missed INTEGER,
            market_value TEXT,
            fetched_at TEXT NOT NULL,
            PRIMARY KEY (snapshot_date, fetched_at, league, absence_type, tm_player_id)
        )''')
        return

    # 检查 fetched_at 是否已在主键中（pk > 0）；旧表仅 4 列主键，需要无损重建。
    fetched_pk = next((r[5] for r in cols if r[1] == 'fetched_at'), 0)
    if fetched_pk == 0:
        def _migrate():
            conn.execute('''CREATE TABLE tm_absences_snapshot_new (
                snapshot_date TEXT NOT NULL,
                league TEXT NOT NULL,
                absence_type TEXT NOT NULL,
                tm_player_id TEXT NOT NULL,
                player_name TEXT NOT NULL,
                position TEXT,
                tm_club_id TEXT,
                club_name TEXT NOT NULL,
                team_id TEXT,
                reason TEXT,
                until_date TEXT,
                matches_missed INTEGER,
                market_value TEXT,
                fetched_at TEXT NOT NULL,
                PRIMARY KEY (snapshot_date, fetched_at, league, absence_type, tm_player_id)
            )''')
            conn.execute('''INSERT OR REPLACE INTO tm_absences_snapshot_new
                SELECT snapshot_date, league, absence_type, tm_player_id, player_name,
                       position, tm_club_id, club_name, team_id, reason,
                       until_date, matches_missed, market_value, fetched_at
                FROM tm_absences_snapshot''')
            conn.execute('DROP TABLE tm_absences_snapshot')
            conn.execute('ALTER TABLE tm_absences_snapshot_new RENAME TO tm_absences_snapshot')
        write_with_retry(conn, _migrate)


def load_tm_club_map(conn):
    """从 tm_clubs 读取已有的 tm_club_id -> team_id 映射（若表不存在则返回空字典）。"""
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='tm_clubs'"
    ).fetchone()
    if not exists:
        return {}
    return {
        str(cid): tid
        for cid, tid in conn.execute(
            'SELECT tm_club_id, team_id FROM tm_clubs WHERE team_id IS NOT NULL AND team_id != ""'
        )
    }


def _find_main_table(soup):
    """定位球员伤停主表，避免误抓页面右侧的积分榜 table.items。"""
    for tbl in soup.select('table.items'):
        headers = [th.get_text(' ', strip=True).lower() for th in tbl.select('thead th')]
        if any('player' in h for h in headers):
            return tbl
    return None


def _extract_max_page(soup):
    """从分页组件中解析最大页码，受 MAX_PAGES 上限保护。"""
    max_page = 1
    for a in soup.select('ul.tm-pagination a[href], div.pager a[href]'):
        m = _PAGE_RE.search(a.get('href', ''))
        if m:
            max_page = max(max_page, int(m.group(1)))
    return min(max_page, MAX_PAGES)


def parse_absences_html(html, absence_type):
    """解析单页 TM 伤停 HTML，返回 (rows, max_page)；页面结构异常时返回 (None, 1)。"""
    if not html:
        return None, 1
    soup = BeautifulSoup(html, 'html.parser')
    tbl = _find_main_table(soup)
    if tbl is None:
        # 部分联赛当前无停赛记录时，TM 可能只渲染空态提示而无 table.items
        if soup.select_one('div.box, span.empty, div.responsive-table'):
            return [], 1
        return None, 1

    max_page = _extract_max_page(soup)
    rows = []
    for tr in tbl.select('tbody > tr'):
        tds = tr.find_all('td', recursive=False)
        if len(tds) < 5:
            continue

        player_a = tds[0].select_one('a[href*="/spieler/"]')
        if not player_a:
            continue
        pm = _PLAYER_ID_RE.search(player_a.get('href', ''))
        if not pm:
            continue
        tm_player_id = pm.group(1)
        player_name = player_a.get_text(' ', strip=True)

        # 位置通常位于 td[0] 内嵌 inline-table 的第二行
        pos_td = tds[0].select_one('table.inline-table tr:nth-of-type(2) td')
        position = pos_td.get_text(' ', strip=True) if pos_td else ''
        if not position:
            raw_parts = [p.strip() for p in tds[0].get_text('\n', strip=True).splitlines() if p.strip()]
            position = raw_parts[-1] if len(raw_parts) >= 2 and raw_parts[-1] != player_name else ''

        club_a = tds[1].select_one('a[href*="/verein/"]')
        club_img = tds[1].select_one('img')
        tm_club_id = None
        if club_a:
            cm = _CLUB_ID_RE.search(club_a.get('href', ''))
            if cm:
                tm_club_id = cm.group(1)
        club_name = (
            (club_a.get('title') if club_a else None)
            or (club_img.get('alt') if club_img else None)
            or (club_img.get('title') if club_img else None)
            or (club_a.get_text(' ', strip=True) if club_a else '')
            or ''
        ).strip()

        reason = tds[2].get_text(' ', strip=True) or None
        until_date = parse_tm_date(tds[3].get_text(' ', strip=True))
        col4 = tds[4].get_text(' ', strip=True)
        matches_missed = parse_int(col4) if absence_type == 'suspension' else None
        market_value = (col4 or None) if absence_type == 'injury' else None

        rows.append({
            'tm_player_id': tm_player_id,
            'player_name': player_name,
            'position': position or None,
            'tm_club_id': tm_club_id,
            'club_name': club_name,
            'reason': reason,
            'until_date': until_date,
            'matches_missed': matches_missed,
            'market_value': market_value,
        })
    return rows, max_page


def fetch_league_absences(session, league, absence_type, endpoint):
    """抓取单组伤停的全部分页，任一页失败则保留该组旧快照。"""
    slug, code = LEAGUES[league]
    base_url = f'{BASE}/{slug}/{endpoint}/wettbewerb/{code}'
    first_html = get_html(session, base_url, raise_on_failure=True)
    rows, max_page = parse_absences_html(first_html, absence_type)
    if rows is None:
        raise FetchFailedError('第 1 页未识别伤停表或空态')

    all_rows = list(rows)
    for page in range(2, max_page + 1):
        time.sleep(PAGE_SLEEP)
        page_html = get_html(session, f'{base_url}/page/{page}', raise_on_failure=True)
        page_rows, _ = parse_absences_html(page_html, absence_type)
        if page_rows is None:
            raise FetchFailedError(f'第 {page} 页未识别伤停表或空态')
        if not page_rows:
            break
        all_rows.extend(page_rows)
    return all_rows


def record_run(conn, snapshot_date, fetched_at, league, absence_type, status, row_count=None):
    """记录单次伤停抓取批次状态（ok/failed），用于区分“成功返回 0 人”与“抓取失败”。"""
    def _write():
        conn.execute(
            '''INSERT OR REPLACE INTO tm_absences_runs
               (snapshot_date, fetched_at, league, absence_type, status, row_count)
               VALUES (?, ?, ?, ?, ?, ?)''',
            (snapshot_date, fetched_at, league, absence_type, status, row_count),
        )

    write_with_retry(conn, _write)


def save_snapshot(conn, snapshot_date, league, absence_type, rows, tm_club_map, team_idx, fetched_at):
    """单事务幂等替换某个 (snapshot_date, fetched_at, league, absence_type) 批次快照，并登记 ok 批次状态。"""
    records = []
    for row in rows:
        cid = row.get('tm_club_id')
        team_id = tm_club_map.get(str(cid)) if cid else None
        if not team_id and row.get('club_name'):
            team_id = resolve_team(team_idx, league, row['club_name'])
        records.append((
            snapshot_date,
            league,
            absence_type,
            row['tm_player_id'],
            row['player_name'],
            row.get('position'),
            cid,
            row['club_name'],
            team_id,
            row.get('reason'),
            row.get('until_date'),
            row.get('matches_missed'),
            row.get('market_value'),
            fetched_at,
        ))

    def _write():
        conn.execute(
            'DELETE FROM tm_absences_snapshot WHERE snapshot_date=? AND fetched_at=? AND league=? AND absence_type=?',
            (snapshot_date, fetched_at, league, absence_type),
        )
        if records:
            conn.executemany(
                '''INSERT OR REPLACE INTO tm_absences_snapshot (
                    snapshot_date, league, absence_type, tm_player_id, player_name,
                    position, tm_club_id, club_name, team_id, reason,
                    until_date, matches_missed, market_value, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                records,
            )
        conn.execute(
            '''INSERT OR REPLACE INTO tm_absences_runs
               (snapshot_date, fetched_at, league, absence_type, status, row_count)
               VALUES (?, ?, ?, ?, 'ok', ?)''',
            (snapshot_date, fetched_at, league, absence_type, len(records)),
        )

    write_with_retry(conn, _write)
    return len(records)


def export_latest_snapshot(conn, out_path=OUT_CSV):
    """导出最新 snapshot_date 下每个 (league, absence_type) 最新成功批次的伤停快照到 CSV。"""
    has_runs = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='tm_absences_runs'"
    ).fetchone()
    dates = []
    snap_max = conn.execute('SELECT MAX(snapshot_date) FROM tm_absences_snapshot').fetchone()
    if snap_max and snap_max[0]:
        dates.append(snap_max[0])
    if has_runs:
        run_max = conn.execute("SELECT MAX(snapshot_date) FROM tm_absences_runs WHERE status='ok'").fetchone()
        if run_max and run_max[0]:
            dates.append(run_max[0])
    latest_date = max(dates) if dates else None
    if not latest_date:
        write_csv(out_path, CSV_HEADERS, [])
        return None, 0

    latest_batches = {}
    for lg, atype, max_f in conn.execute(
        'SELECT league, absence_type, MAX(fetched_at) FROM tm_absences_snapshot WHERE snapshot_date=? GROUP BY league, absence_type',
        (latest_date,),
    ):
        latest_batches[(lg, atype)] = max_f
    if has_runs:
        for lg, atype, max_f in conn.execute(
            "SELECT league, absence_type, MAX(fetched_at) FROM tm_absences_runs WHERE snapshot_date=? AND status='ok' GROUP BY league, absence_type",
            (latest_date,),
        ):
            latest_batches[(lg, atype)] = max_f

    cur = conn.execute(
        '''SELECT snapshot_date, league, absence_type, team_id, club_name,
                  tm_player_id, player_name, position, reason, until_date,
                  matches_missed, market_value, fetched_at
           FROM tm_absences_snapshot
           WHERE snapshot_date = ?
           ORDER BY league, absence_type, club_name, player_name''',
        (latest_date,),
    )
    csv_rows = []
    for r in cur:
        if r[12] != latest_batches.get((r[1], r[2])):
            continue
        csv_rows.append({
            '快照日期': r[0],
            '联赛': r[1],
            '伤停类型': ABSENCE_LABELS.get(r[2], r[2]),
            '球队ID': r[3] or '',
            '球队名': r[4],
            '球员ID': r[5],
            '球员名': r[6],
            '位置': r[7] or '',
            '原因': r[8] or '',
            '预计复出/截止日': r[9] or '',
            '禁赛场次': '' if r[10] is None else r[10],
            '身价': r[11] or '',
            '采集时间': r[12],
        })
    write_csv(out_path, CSV_HEADERS, csv_rows)
    return latest_date, len(csv_rows)


def export_latest_json(conn, out_path, leagues=None):
    """导出最新 snapshot_date 下各 (league, absence_type) 最新成功批次，供推送 ECS 幂等导入。"""
    snap_max = conn.execute('SELECT MAX(snapshot_date) FROM tm_absences_snapshot').fetchone()
    if not snap_max or not snap_max[0]:
        payload = {'snapshot_date': None, 'runs': [], 'rows': []}
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        return payload

    latest_date = snap_max[0]
    league_set = set(leagues) if leagues else None
    batches = {}
    for lg, atype, max_ts in conn.execute(
        'SELECT league, absence_type, MAX(fetched_at) FROM tm_absences_runs '
        'WHERE snapshot_date=? AND status=? GROUP BY league, absence_type',
        (latest_date, 'ok'),
    ):
        if league_set and lg not in league_set:
            continue
        batches[(lg, atype)] = max_ts

    runs = []
    rows = []
    for (lg, atype), ts in sorted(batches.items()):
        cur_rows = conn.execute(
            '''SELECT snapshot_date, league, absence_type, tm_player_id, player_name,
                      position, tm_club_id, club_name, team_id, reason,
                      until_date, matches_missed, market_value, fetched_at
               FROM tm_absences_snapshot
               WHERE snapshot_date=? AND fetched_at=? AND league=? AND absence_type=?''',
            (latest_date, ts, lg, atype),
        ).fetchall()
        runs.append({
            'snapshot_date': latest_date,
            'fetched_at': ts,
            'league': lg,
            'absence_type': atype,
            'status': 'ok',
            'row_count': len(cur_rows),
        })
        for r in cur_rows:
            rows.append(list(r))

    payload = {'snapshot_date': latest_date, 'runs': runs, 'rows': rows}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return payload


def import_absences_json(conn, json_path):
    """按 (snapshot_date, fetched_at, league, absence_type) 单事务幂等导入伤停快照 JSON。"""
    payload = json.loads(Path(json_path).read_text(encoding='utf-8-sig'))
    runs = payload.get('runs') or []
    rows = payload.get('rows') or []
    if not runs:
        return {'snapshot_date': payload.get('snapshot_date'), 'batches': 0, 'rows': 0}

    def _write():
        for run in runs:
            conn.execute(
                'DELETE FROM tm_absences_snapshot WHERE snapshot_date=? AND fetched_at=? AND league=? AND absence_type=?',
                (run['snapshot_date'], run['fetched_at'], run['league'], run['absence_type']),
            )
            conn.execute(
                '''INSERT OR REPLACE INTO tm_absences_runs
                   (snapshot_date, fetched_at, league, absence_type, status, row_count)
                   VALUES (?, ?, ?, ?, ?, ?)''',
                (run['snapshot_date'], run['fetched_at'], run['league'], run['absence_type'], run.get('status', 'ok'), run.get('row_count', 0)),
            )
        if rows:
            conn.executemany(
                '''INSERT OR REPLACE INTO tm_absences_snapshot (
                    snapshot_date, league, absence_type, tm_player_id, player_name,
                    position, tm_club_id, club_name, team_id, reason,
                    until_date, matches_missed, market_value, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                [tuple(r) for r in rows],
            )

    write_with_retry(conn, _write)
    return {'snapshot_date': payload.get('snapshot_date'), 'batches': len(runs), 'rows': len(rows)}


BIG5_TM_LEAGUES = ('英超', '西甲', '德甲', '意甲', '法甲')


def check_absences_health(conn, *, leagues=None, as_of_date=None, max_age_days=7):
    """按 (league, absence_type) 最近成功批次校验 TM 伤停覆盖完整性与新鲜度（支持 ok=0 行）。"""
    target_leagues = list(leagues) if leagues else list(BIG5_TM_LEAGUES)
    expected = [(lg, atype) for lg in target_leagues for atype, _ in ABSENCE_ENDPOINTS]
    ref_day = date.fromisoformat(str(as_of_date)[:10]) if as_of_date else datetime.now(timezone.utc).date()

    # 以每个 (league, absence_type) 最近一次 status='ok' 的 snapshot_date 判定新鲜度，不拿整表 MAX 冒充全齐。
    latest_ok = {}
    for lg, atype, max_snap in conn.execute(
        'SELECT league, absence_type, MAX(snapshot_date) FROM tm_absences_runs '
        'WHERE status=? GROUP BY league, absence_type',
        ('ok',),
    ):
        latest_ok[(lg, atype)] = str(max_snap)[:10] if max_snap else None

    missing_batches = []
    stale_batches = []
    ages = []
    oldest_date = None
    for lg, atype in expected:
        snap = latest_ok.get((lg, atype))
        if not snap:
            missing_batches.append(f'{lg}/{atype}')
            continue
        age_days = (ref_day - date.fromisoformat(snap)).days
        ages.append(age_days)
        if oldest_date is None or snap < oldest_date:
            oldest_date = snap
        if age_days > int(max_age_days):
            stale_batches.append({'batch': f'{lg}/{atype}', 'snapshot_date': snap, 'age_days': age_days})

    ok_batches = len(expected) - len(missing_batches) - len(stale_batches)
    return {
        'ok': (not missing_batches) and (not stale_batches),
        'as_of_date': ref_day.isoformat(),
        'max_age_days_limit': int(max_age_days),
        'expected_batches': len(expected),
        'fresh_ok_batches': ok_batches,
        'oldest_snapshot_date': oldest_date,
        'max_observed_age_days': max(ages) if ages else None,
        'missing_batches': missing_batches,
        'stale_batches': stale_batches,
    }


def _format_health_notice(health):
    if health['ok']:
        return (
            f'[TM伤停健康] 完整且新鲜：{health["fresh_ok_batches"]}/{health["expected_batches"]} 批，'
            f'最旧批次={health["oldest_snapshot_date"]}（最大滞后 {health["max_observed_age_days"]} 天 <= {health["max_age_days_limit"]} 天）。'
        )
    parts = []
    if health['missing_batches']:
        parts.append(f'缺失 {len(health["missing_batches"])} 批：{", ".join(health["missing_batches"])}')
    if health['stale_batches']:
        stale_txt = ', '.join(f'{x["batch"]}({x["snapshot_date"]}/{x["age_days"]}天)' for x in health['stale_batches'])
        parts.append(f'过期超 {health["max_age_days_limit"]} 天 {len(health["stale_batches"])} 批：{stale_txt}')
    return f'[TM伤停告警] 仅影响依赖 TM 3 列的扩展线（五大主线不受影响）：{"；".join(parts)}'


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='采集 Transfermarkt 12 联赛赛前伤停快照')
    parser.add_argument('--leagues', default='', help='逗号分隔的联赛中文名（默认全部 12 联赛）')
    parser.add_argument('--export-only', action='store_true', help='仅从数据库导出最新快照 CSV')
    parser.add_argument('--export-json', type=Path, help='同步后将本次/最新有效快照导出为 JSON 供推送 ECS')
    parser.add_argument('--import-json', type=Path, help='复用调度文件锁按批次幂等导入伤停快照 JSON')
    parser.add_argument('--check-health', action='store_true', help='只读校验目标联赛 10 批次完整性与 7 天新鲜度')
    parser.add_argument('--max-age-days', type=int, default=7, help='健康检查允许的最大快照滞后天数（默认 7 天）')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.check_health:
        target_leagues = [lg.strip() for lg in args.leagues.split(',') if lg.strip()] if args.leagues.strip() else list(BIG5_TM_LEAGUES)
        db_path = Path(os.getenv('CLOUD_DB_PATH', str(DB))).expanduser()
        conn = connect(db_path=db_path)
        try:
            ensure_table(conn)
            health = check_absences_health(conn, leagues=target_leagues, max_age_days=args.max_age_days)
        finally:
            conn.close()
        print(_format_health_notice(health), flush=True)
        return 0 if health['ok'] else 2

    if args.import_json:
        from app.cloud_scheduler import DEFAULT_STATE, file_lock, load_env

        load_env()
        db_path = Path(os.getenv('CLOUD_DB_PATH', str(DB))).expanduser()
        state_path = Path(os.getenv('CLOUD_STATE_PATH', str(DEFAULT_STATE))).expanduser()
        # 复用生产调度器的独占文件锁，锁忙时由本机保留增量以便重试。
        with file_lock(state_path.with_name('cloud_scheduler.lock')) as acquired:
            if not acquired:
                print('云端调度锁忙，TM 伤停快照待重试。', flush=True)
                return 1
            conn = connect(db_path=db_path)
            try:
                ensure_table(conn)
                stats = import_absences_json(conn, args.import_json)
                health = check_absences_health(conn, leagues=BIG5_TM_LEAGUES, max_age_days=args.max_age_days)
            finally:
                conn.close()
        print(f'TM 伤停快照导入：日期={stats["snapshot_date"]}，{stats["batches"]} 批，{stats["rows"]} 行。', flush=True)
        print(_format_health_notice(health), flush=True)
        return 0

    if args.leagues.strip():
        target_leagues = [lg.strip() for lg in args.leagues.split(',') if lg.strip()]
        invalid = [lg for lg in target_leagues if lg not in LEAGUES]
        if invalid:
            raise ValueError(f'未知联赛: {invalid}')
    else:
        target_leagues = list(LEAGUES.keys())

    DB.parent.mkdir(parents=True, exist_ok=True)
    conn = connect(db_path=DB)
    try:
        ensure_table(conn)
        failures = {}
        if not args.export_only:
            tm_club_map = load_tm_club_map(conn)
            team_idx = load_team_names()
            session = requests.Session()
            session.headers.update(HEADERS)
            snapshot_date = datetime.now(timezone.utc).date().isoformat()
            jobs = [(league, kind, endpoint) for league in target_leagues for kind, endpoint in ABSENCE_ENDPOINTS]
            skipped = 0
            for idx, (league, absence_type, endpoint) in enumerate(jobs):
                if idx:
                    time.sleep(PAGE_SLEEP)
                try:
                    rows = fetch_league_absences(session, league, absence_type, endpoint)
                except (FetchBlockedError, FetchFailedError) as exc:
                    fetched_at = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
                    record_run(conn, snapshot_date, fetched_at, league, absence_type, 'failed')
                    failures.setdefault(str(exc), []).append(f'{league}/{absence_type}')
                    if isinstance(exc, FetchBlockedError):
                        # 仅登记已请求的失败项，访问校验后的余项留待下一次计划运行。
                        skipped = len(jobs) - idx - 1
                        break
                else:
                    fetched_at = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
                    saved = save_snapshot(
                        conn, snapshot_date, league, absence_type,
                        rows, tm_club_map, team_idx, fetched_at,
                    )
                    print(f'[完成] {league} {absence_type}: {saved} 条', flush=True)

            if failures:
                count = sum(map(len, failures.values()))
                reasons = '；'.join(f'{reason}（{len(items)} 项：{", ".join(items)}）' for reason, items in failures.items())
                print(f'[TM伤停] 失败 {count}/{len(jobs)} 项，未请求 {skipped} 项，保留旧快照。{reasons}', flush=True)

        latest_date, exported = export_latest_snapshot(conn, OUT_CSV)
        print(f'导出最新快照日期={latest_date}，共 {exported} 条 -> {OUT_CSV}', flush=True)
        if args.export_json:
            jinfo = export_latest_json(conn, args.export_json, leagues=target_leagues)
            print(f'导出 JSON 快照日期={jinfo["snapshot_date"]}，{len(jinfo["runs"])} 批，{len(jinfo["rows"])} 行 -> {args.export_json}', flush=True)
            health = check_absences_health(conn, leagues=target_leagues, max_age_days=args.max_age_days)
            print(_format_health_notice(health), flush=True)
        return 1 if (not args.export_only and failures) else 0
    finally:
        conn.close()


if __name__ == '__main__':
    raise SystemExit(main())
