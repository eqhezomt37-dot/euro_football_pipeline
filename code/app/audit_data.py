"""只读巡检 SQLite 数据与项目已知例外。"""
import sys as _sys
from pathlib import Path as _Path
_CODE_DIR = str(_Path(__file__).resolve().parents[1])
if _CODE_DIR not in _sys.path:
    _sys.path.insert(0, _CODE_DIR)

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from core.common import BIG5_LEAGUES, DB, FIVEDOLLAR_LEAGUES, ROOT, connect

BIG5_LEAGUE_IDS = tuple(FIVEDOLLAR_LEAGUES[lg] for lg in BIG5_LEAGUES)
DE2_LEAGUE_ID = FIVEDOLLAR_LEAGUES['德乙']
LEDGER = ROOT / 'data' / 'reference' / '已知数据异常清单.json'
EXPORT_DIRS = ('五大联赛', '次级联赛', '历史基座', '赛程与阵容', '分析基础')
# ESPN 与 PitchAPI 已知正常/进行中状态白名单，避免宽泛通配放行未知异常状态。
ESPN_NORMAL_STATUSES = {
    'STATUS_FULL_TIME', 'STATUS_FINAL_AET', 'STATUS_FINAL_PEN', 'STATUS_SCHEDULED',
    'STATUS_POSTPONED', 'STATUS_DELAYED', 'STATUS_IN_PROGRESS', 'STATUS_HALFTIME',
    'STATUS_FIRST_HALF', 'STATUS_SECOND_HALF', 'STATUS_EXTRA_TIME', 'STATUS_SHOOTOUT',
}
PITCH_NORMAL_STATUSES = {'finished', 'not_started', 'canceled', 'postponed', 'awarded'}


def tables(conn):
    return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def columns(conn, table):
    return {row[1] for row in conn.execute(f'PRAGMA table_info("{table}")')}


def finding(id, category, match_key, detail):
    return {'id': id, 'category': category, 'match_key': match_key, 'detail': detail}


def _fmt_num(value):
    return 'null' if value is None else f'{value:g}'


def inspect_db(conn, root=ROOT):
    """返回可审计发现；不存在的可选表或字段跳过，不猜测字段口径。"""
    found = []
    for row in conn.execute('PRAGMA quick_check'):
        if row[0] != 'ok':
            found.append(finding('db-quick-check', '数据库健康', 'quick_check', row[0]))
            break
    fk_errors = list(conn.execute('PRAGMA foreign_key_check'))
    if fk_errors:
        found.append(finding('db-foreign-key-check', '数据库健康', 'foreign_key_check', f'{len(fk_errors)} 条外键错误'))

    names = tables(conn)

    if 'context_raw' in names and {'source', 'match_id', 'kind', 'payload'} <= columns(conn, 'context_raw'):
        natural_status_count = 0
        for source, match_id, payload in conn.execute(
                "SELECT source,match_id,payload FROM context_raw WHERE kind='fixture'"):
            try:
                data = json.loads(payload)
            except (TypeError, json.JSONDecodeError):
                found.append(finding('invalid-context-json', '原始数据', f'{source}|{match_id}', 'fixture payload 不是有效 JSON'))
                continue
            status = data.get('status') or {}
            if isinstance(status, dict):
                status = (status.get('type') or {}).get('name') or status.get('name') or ''
            status = str(status)
            if source == 'ESPN' and status == 'STATUS_ABANDONED':
                key = f"ESPN|{match_id}|{str(data.get('date', ''))[:10]}|{status}"
                found.append(finding(f'espn-abandoned-{match_id}', '比赛状态', key, f'{match_id} {status}'))
            elif source == 'PitchAPI' and status == 'awarded':
                key = f"PitchAPI|{match_id}|{data.get('date', '')}|{status}"
                found.append(finding(f'pitch-awarded-{match_id}', '比赛状态', key, f'{match_id} awarded'))
            elif (source == 'ESPN' and status == 'STATUS_CANCELED') or (source == 'PitchAPI' and status in {'canceled', 'postponed'}):
                natural_status_count += 1
            elif status and not (
                    (source == 'ESPN' and status in ESPN_NORMAL_STATUSES)
                    or (source == 'PitchAPI' and status in PITCH_NORMAL_STATUSES)):
                found.append(finding('unknown-match-status', '比赛状态', f'{source}|{match_id}|{status}', status))
            # canceled/postponed 与白名单内常规完赛/未开赛状态属于源站正常态，不报异常。
        if natural_status_count:
            found.append(finding('context-natural-cancel-statuses', '比赛状态规则',
                                 'ESPN|STATUS_CANCELED;PitchAPI|canceled;PitchAPI|postponed',
                                 f'{natural_status_count} 条源站自然取消/推迟记录'))
        if {'source', 'kind'} <= columns(conn, 'context_raw'):
            n = conn.execute("SELECT COUNT(*) FROM context_raw WHERE source='ESPN' AND kind='summary_missing'").fetchone()[0]
            if n:
                found.append(finding('espn-summary-missing', '源站能力边界',
                                     'ESPN|summary_missing|international_friendlies,national_cups',
                                     f'{n} 条 ESPN summary_missing 标记'))

    if 'fixture_revisions' in names:
        # 从变更记录取前后值，单看已被覆盖的 fixtures 无法发现完赛后的改期。
        for fid, when, old_ko, new_ko, oh, nh, oa, na in conn.execute(
                'SELECT * FROM fixture_revisions ORDER BY rowid'):
            found.append(finding(
                'finished-fixture-revision', '完赛场次修订', f'{fid}|{when}',
                f'开球 {old_ko} → {new_ko}，主队 ID {oh} → {nh}，客队 ID {oa} → {na}',
            ))

    if 'fixtures' in names:
        cols = columns(conn, 'fixtures')
        if {'status', 'home_goals', 'away_goals', 'fixture_id'} <= cols:
            for fixture_id, home, away in conn.execute(
                    "SELECT fixture_id,home_goals,away_goals FROM fixtures WHERE status='finished' AND (home_goals IS NULL OR away_goals IS NULL)"):
                found.append(finding('finished-score-missing', '比赛字段', str(fixture_id), 'finished 比赛缺少全场比分'))
        if {'fixture_id', 'home_goals', 'away_goals'} <= cols:
            for fixture_id, home, away in conn.execute('SELECT fixture_id,home_goals,away_goals FROM fixtures WHERE home_goals<0 OR away_goals<0'):
                found.append(finding('negative-score', '脏比分', str(fixture_id), f'{home}-{away}'))
        if {'status', 'fixture_id'} <= cols:
            allowed = ('finished', 'not_started', 'scheduled', 'canceled', 'postponed', 'awarded')
            for fixture_id, status in conn.execute('SELECT fixture_id,status FROM fixtures'):
                if status and status not in allowed:
                    found.append(finding('unknown-fixtures-status', '比赛状态', f'{fixture_id}|{status}', status))
        if {'league_id', 'home_id', 'away_id', 'home_team', 'away_team'} <= cols:
            # 巡检主要联赛中同队出现多个上游 5Dollar team_id 的漂移情况。
            from core.team_lookup import translate_name
            tracked = set(FIVEDOLLAR_LEAGUES.values())
            lg_names = {v: k for k, v in FIVEDOLLAR_LEAGUES.items()}
            by_team: dict[tuple[int, str], set[str]] = {}
            for lid, tid, tname in conn.execute(
                'SELECT league_id, home_id, home_team FROM fixtures WHERE home_team IS NOT NULL '
                'UNION SELECT league_id, away_id, away_team FROM fixtures WHERE away_team IS NOT NULL'
            ):
                if lid not in tracked or tid is None or str(tid).strip() == '':
                    continue
                cn = translate_name(tname, league=lg_names.get(lid)) or str(tname)
                by_team.setdefault((lid, cn), set()).add(str(tid))
            for (lid, cn), tids in sorted(by_team.items()):
                if len(tids) > 1:
                    found.append(finding(
                        'fixtures-multi-team-id', '球队ID漂移',
                        f'{lid}|{cn}', f'{lg_names.get(lid, lid)} {cn} 存在多个上游 team_id: {sorted(tids)}',
                    ))

    if 'fd_matches' in names:
        cols = columns(conn, 'fd_matches')
        if {'match_id', 'match_date', 'fthg', 'ftag'} <= cols:
            for match_id, date, home, away in conn.execute(
                    "SELECT match_id,match_date,fthg,ftag FROM fd_matches WHERE match_date < date('now') AND (fthg IS NULL OR ftag IS NULL)"):
                found.append(finding('fd-finished-score-missing', '比赛字段', str(match_id), f'{date} 完赛行缺比分'))
        if {'match_id', 'fthg', 'ftag'} <= cols:
            for match_id, home, away in conn.execute('SELECT match_id,fthg,ftag FROM fd_matches WHERE fthg<0 OR ftag<0'):
                found.append(finding('negative-score', '脏比分', str(match_id), f'{home}-{away}'))
        if {'match_id', 'pc_o25', 'pc_u25'} <= cols:
            for match_id, o, u in conn.execute(
                    'SELECT match_id,pc_o25,pc_u25 FROM fd_matches WHERE (pc_o25 IS NOT NULL AND pc_o25<=1) OR (pc_u25 IS NOT NULL AND pc_u25<=1)'):
                key = f'{match_id}|pc_o25={_fmt_num(o)}|pc_u25={_fmt_num(u)}'
                issue_id = 'fd-pinnacle-zero-2025-10-18' if match_id == 'FD-2526-SP1:2025-10-18:Barcelona:Girona' else 'fd-pinnacle-bad-odds'
                found.append(finding(issue_id, '脏报价与源站偏差', key, f'Pinnacle O/U 2.5={o}/{u}'))

    if 'match_links' in names:
        cols = columns(conn, 'match_links')
        if {'match_id', 'espn_id', 'api_id', 'duplicate_api_ids'} <= cols:
            for row in conn.execute("SELECT match_id,api_id,duplicate_api_ids FROM match_links WHERE duplicate_api_ids IS NOT NULL AND trim(duplicate_api_ids)!=''"):
                match_id, api_id, duplicates = row
                key = f'{match_id}|{api_id}|{duplicates}'
                id = 'duplicate-api-2716010485' if '2716010485' in str(duplicates) else 'duplicate-api-id'
                found.append(finding(id, '跨源重复 ID', key, f'{match_id} duplicate_api_ids={duplicates}'))
            for label, col in (('ESPN', 'espn_id'), ('API', 'api_id')):
                for value, n in conn.execute(f"SELECT {col},COUNT(*) n FROM match_links WHERE {col} IS NOT NULL AND trim({col})!='' GROUP BY {col} HAVING n>1"):
                    found.append(finding('duplicate-match-link-id', '重复主键', f'{label}|{value}', f'{n} 行'))
            for match_id, espn_id, api_id in conn.execute(
                    "SELECT match_id,espn_id,api_id FROM match_links WHERE espn_id IS NULL OR trim(espn_id)='' OR api_id IS NULL OR trim(api_id)=''"):
                found.append(finding('orphan-match-link', '跨源关联', str(match_id),
                                     f'关联缺少来源 ID：ESPN={espn_id!r}, API={api_id!r}'))

    if 'betarchives_odds' in names:
        cols = columns(conn, 'betarchives_odds')
        if {'is_main', 'opening', 'closing'} <= cols:
            # 主盘赔率 <= 1.0 属严重脏报价，逐行检出并触发复核；非主盘汇总校验占位情形。
            main_cols = 'match_slug,market,line,opening,closing' if {'match_slug', 'market', 'line'} <= cols else 'rowid,"","",opening,closing'
            for slug, market, line, op, cl in conn.execute(
                    f'SELECT {main_cols} FROM betarchives_odds WHERE is_main=1 AND ((opening IS NOT NULL AND opening<=1) OR (closing IS NOT NULL AND closing<=1))'):
                found.append(finding('betarchives-main-odds-bad', '脏报价与源站偏差',
                                     f'{slug}|{market}|{line}', f'主盘赔率异常 opening={op}, closing={cl}'))
            n = conn.execute('SELECT COUNT(*) FROM betarchives_odds WHERE is_main=0 AND ((opening IS NOT NULL AND opening<=1) OR (closing IS NOT NULL AND closing<=1))').fetchone()[0]
            if n:
                found.append(finding('betarchives-nonmain-odds-placeholder', '脏报价与源站偏差',
                                     'betarchives_odds|non-main|opening_or_closing<=1.0', f'{n} 条非主盘赔率 <=1.0'))

    if {'betarchives_match', 'fixtures'} <= names:
        required = {'match_date', 'home_name', 'away_name', 'home_goals', 'away_goals'}
        if required <= columns(conn, 'betarchives_match') and {'kickoff_utc', 'home_team', 'away_team', 'home_goals', 'away_goals'} <= columns(conn, 'fixtures'):
            sql = """SELECT b.match_date,b.home_name,b.away_name,b.home_goals,b.away_goals,
                            f.home_goals,f.away_goals
                     FROM betarchives_match b JOIN fixtures f
                       ON date(f.kickoff_utc)=b.match_date
                      AND lower(f.home_team)=lower(b.home_name) AND lower(f.away_team)=lower(b.away_name)
                     WHERE b.home_goals IS NOT f.home_goals OR b.away_goals IS NOT f.away_goals"""
            for date, home, away, bh, ba, fh, fa in conn.execute(sql):
                key = f'{date}|{home}|{away}'
                id = {'2026-10-25|Eintracht Braunschweig|Hannover 96': 'betarchives-score-braunschweig-hannover',
                      '2026-11-22|Kaiserslautern|Dynamo Dresden': 'betarchives-score-kaiserslautern-dresden',
                      '2026-11-22|Cottbus|Hertha Berlin': 'betarchives-score-cottbus-hertha'}.get(key, 'betarchives-score-discrepancy')
                found.append(finding(id, '脏报价与源站偏差', key, f'BetArchives {bh}-{ba}，fixtures {fh}-{fa}'))

    if 'team_name_cache' in names and 'fixtures' in names:
        if {'league_id', 'home_id', 'away_id', 'home_team', 'away_team'} <= columns(conn, 'fixtures') and {'source', 'source_team_id'} <= columns(conn, 'team_name_cache'):
            # 历史降级队不在本季 5Dollar standings 缓存中，若已在权威球队别名表绑定 5Dollar ID 则视为已覆盖。
            alias_5d_ids = set()
            aliases_path = root / 'data' / 'reference' / '球队别名.csv'
            if aliases_path.is_file():
                with aliases_path.open(encoding='utf-8-sig', newline='') as handle:
                    for row in csv.DictReader(handle):
                        if row.get('来源') == '5Dollar' and (row.get('来源球队ID') or '').strip():
                            alias_5d_ids.add(row['来源球队ID'].strip())
            sql = f"""SELECT DISTINCT CAST(x.team_id AS TEXT),x.team_name FROM (
                         SELECT home_id team_id,home_team team_name FROM fixtures WHERE league_id={DE2_LEAGUE_ID}
                         UNION SELECT away_id,away_team FROM fixtures WHERE league_id={DE2_LEAGUE_ID}
                     ) x LEFT JOIN team_name_cache t ON t.source='5Dollar' AND t.source_team_id=CAST(x.team_id AS TEXT)
                     WHERE t.source_team_id IS NULL"""
            for team_id, name in conn.execute(sql):
                if team_id not in alias_5d_ids:
                    found.append(finding('bundesliga2-team-cache-missing', '球队缓存', team_id, f'DE 2. Bundesliga {name} 缺 team_name_cache'))

    # 导出中的冲突与待核对项均需人工处理；仅读 CSV，不写 output/。
    for filename, issue_id, label in (
            ('球队中文名冲突.csv', 'team-name-conflict', '中文名冲突'),
            ('球队待核对.csv', 'team-name-pending', '球队待核对')):
        path = root / 'output' / '分析基础' / filename
        if path.is_file():
            with path.open(encoding='utf-8-sig', newline='') as handle:
                count = sum(1 for _ in csv.DictReader(handle))
            if count:
                found.append(finding(issue_id, '队名映射', f'{filename}|rows={count}', f'{count} 条{label}记录'))

    # 比较数据库最新抓取时间与本地 CSV 修改时间，只读文件元数据。
    latest_db = None
    for table in ('source_raw', 'context_raw', 'fd_matches'):
        if table in names and 'fetched_at' in columns(conn, table):
            value = conn.execute(f'SELECT MAX(fetched_at) FROM {table}').fetchone()[0]
            if value and (latest_db is None or value > latest_db):
                latest_db = value
    latest_csv = max((p.stat().st_mtime for folder in EXPORT_DIRS
                      for p in (root / 'output' / folder).glob('*.csv')), default=None)
    if latest_db and latest_csv is not None:
        db_time = datetime.fromisoformat(latest_db.replace('Z', '+00:00'))
        if db_time.tzinfo is None:
            db_time = db_time.replace(tzinfo=timezone.utc)
        csv_time = datetime.fromtimestamp(latest_csv, timezone.utc)
        if csv_time < db_time:
            found.append(finding('exports-behind-db', '导出时效', 'output_csv|mtime<latest_db_fetch',
                                 f'最新 CSV {csv_time.isoformat()} 早于 DB 抓取 {db_time.isoformat()}'))

    # W1-A 确认的回填完整性：记录数用于防止已闭合窗口在后续回归中静默缺行。
    if 'source_raw' in names and {'source', 'season'} <= columns(conn, 'source_raw'):
        n = conn.execute("SELECT COUNT(*) FROM source_raw WHERE source='5Dollar' AND season='25/26'").fetchone()[0]
        if n != 1166:
            found.append(finding('5dollar-2526-count', '回填窗口', '5Dollar|25/26|source_raw=1166', f'当前 {n} 行，已核实基线 1,166'))
    if {'fixtures', 'fixture_odds'} <= names and {'fixture_id', 'league_id', 'season'} <= columns(conn, 'fixtures'):
        n = conn.execute(
            "SELECT COUNT(*) FROM fixtures f JOIN fixture_odds o USING(fixture_id) WHERE f.league_id=? AND f.season='25/26'",
            (DE2_LEAGUE_ID,),
        ).fetchone()[0]
        if n < 304:
            found.append(finding('bundesliga2-2526-odds-count', '回填窗口', 'Bundesliga-II|25/26|fixture_odds=304', f'当前 {n} 场，已核实基线 304'))
    if 'fixtures' in names and {'fixture_id', 'league_id', 'season', 'status', 'home_team', 'away_team'} <= columns(conn, 'fixtures'):
        placeholders = ','.join('?' for _ in BIG5_LEAGUE_IDS)
        for lid, season, home, away, cnt, fids in conn.execute(
                f"""SELECT league_id, season, home_team, away_team, COUNT(*), GROUP_CONCAT(fixture_id)
                    FROM fixtures
                    WHERE status='finished' AND league_id IN ({placeholders})
                    GROUP BY league_id, season, home_team, away_team
                    HAVING COUNT(*) > 1""",
                BIG5_LEAGUE_IDS):
            found.append(finding('big5-duplicate-matchup', '串类与重复比赛',
                                 f'{lid}|{season}|{home}|{away}', f'同赛季完赛重复 {cnt} 场（{fids}）'))
    return found


def classify(findings, ledger):
    """仅以台账 ID + 精确 match_key 放行；已登记但消失的可核对项列为 stale。"""
    entries = ledger.get('entries', [])
    exact = {(item['id'], item['match_key']): item for item in entries}
    new, matched, seen = [], [], set()
    for item in findings:
        known = exact.get((item['id'], item['match_key']))
        if known:
            matched.append(item)
            seen.add((known['id'], known['match_key']))
        else:
            new.append(item)
    stale = [item for item in entries if item.get('check') and (item['id'], item['match_key']) not in seen]
    return {'NEW_ISSUES': new, 'KNOWN_EXCEPTIONS_MATCHED': matched, 'STALE_EXCEPTIONS': stale}


def profile_db(conn, db_path: Path) -> dict:
    """只读汇总库文件、表行数、显式二级索引及联赛赛季覆盖。"""
    table_names = sorted(tables(conn))
    table_rows = {
        name: int(conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0])
        for name in table_names
    }
    indexes = []
    for table in table_names:
        for idx in conn.execute(f'PRAGMA index_list("{table}")'):
            if len(idx) > 3 and idx[3] == 'c':
                cols = [r[2] for r in conn.execute(f'PRAGMA index_info("{idx[1]}")')]
                indexes.append({'table': table, 'name': idx[1], 'columns': cols})
    coverage = {}
    if 'fixtures' in table_names and {'league_id', 'season'}.issubset(columns(conn, 'fixtures')):
        by_id = {int(lid): name for name, lid in FIVEDOLLAR_LEAGUES.items()}
        for lid, season, count in conn.execute(
            'SELECT league_id, season, COUNT(*) FROM fixtures GROUP BY league_id, season ORDER BY season, league_id'
        ):
            if lid is not None and int(lid) in by_id:
                coverage.setdefault(by_id[int(lid)], {})[str(season or '')] = int(count)
    file_state = {}
    for suffix, name in (('', 'database'), ('-wal', 'wal'), ('-shm', 'shm')):
        path = Path(f'{db_path}{suffix}')
        file_state[name] = {'path': str(path), 'exists': path.exists(), 'size_bytes': path.stat().st_size if path.exists() else 0}
    return {'files': file_state, 'table_rows': table_rows, 'secondary_indexes': indexes, 'season_league_coverage': coverage}


def main(argv=None):
    parser = argparse.ArgumentParser(description='只读审计足球数据并对照已知例外台账')
    parser.add_argument('--strict', action='store_true', help='存在未登记问题时返回退出码 1')
    parser.add_argument('--json', action='store_true', help='输出机器可读 JSON')
    parser.add_argument('--profile', action='store_true', help='输出主库文件、行数、索引与赛季联赛覆盖摘要')
    parser.add_argument('--db', type=Path, default=DB, help=argparse.SUPPRESS)
    parser.add_argument('--ledger', type=Path, default=LEDGER, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    ledger = json.loads(args.ledger.read_text(encoding='utf-8'))
    conn = connect(db_path=args.db, readonly=True)
    try:
        report = classify(inspect_db(conn, args.db.resolve().parents[1]), ledger)
        if args.profile:
            report['profile'] = profile_db(conn, args.db)
    finally:
        conn.close()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        if args.profile:
            print(json.dumps(report['profile'], ensure_ascii=False, indent=2))
            return 0
        print(f"NEW_ISSUES ({len(report['NEW_ISSUES'])})")
        for item in report['NEW_ISSUES']:
            print(f"  [{item['category']}] {item['match_key']}: {item['detail']}")
        print(f"KNOWN_EXCEPTIONS_MATCHED ({len(report['KNOWN_EXCEPTIONS_MATCHED'])})")
        counts = Counter(item['category'] for item in report['KNOWN_EXCEPTIONS_MATCHED'])
        for category, count in sorted(counts.items()):
            print(f'  {category}: {count}')
        print(f"STALE_EXCEPTIONS ({len(report['STALE_EXCEPTIONS'])})")
        for item in report['STALE_EXCEPTIONS']:
            print(f"  {item['id']} — {item['scope']}")
    return 1 if args.strict and report['NEW_ISSUES'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
