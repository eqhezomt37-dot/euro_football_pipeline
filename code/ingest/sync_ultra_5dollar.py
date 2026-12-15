"""5Dollar Ultra API 全量数据采集与多公司赔率收敛入库。

统一从 5Dollar Ultra API 拉取欧洲主流联赛及杯赛、国家队赛事 × 5 个赛季（22/23 ~ 26/27）的：
1. 赛程、赛果与统计（含全/半场危险进攻、射门、控球）写入 `fixtures`；
2. 8 家代表性公司（Bet365/Pinnacle/Crown/澳彩/威廉/1xBet/香港马会/中国竞彩）全 12 市场赔率，
   Bet365 主盘与原始报文写入 `fixture_odds`，各公司拆行写入 `fixture_odds_multi`（支持断点续传）。
"""
import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests

CODE_DIR = str(Path(__file__).resolve().parents[1])
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from core.common import (
    APIError,
    BASE,
    FIVEDOLLAR_CUPS,
    FIVEDOLLAR_INTL,
    FIVEDOLLAR_LEAGUES,
    NON_BIG5_LEAGUES,
    connect,
    load_keys,
    now,
    save_fixture,
    save_odds,
    write_with_retry,
)

DEFAULT_BOOKMAKERS = (
    'bet365',
    'pinnacle',
    'crown',
    'macauslot',
    'williamhill',
    '1xbet',
    'hkjc',
    'chinasportslottery',
)
DEFAULT_SEASONS = ('26/27', '25/26', '24/25', '23/24', '22/23')
# 按 UTC 赛季起止日划分（避开跨年错季），兼容 5Dollar /leagues/{id}/fixtures 的 start_time/end_time 过滤
SEASON_WINDOWS = {
    '17/18': ('2017-07-01T00:00:00Z', '2018-06-30T23:59:59Z'),
    '18/19': ('2018-07-01T00:00:00Z', '2019-06-30T23:59:59Z'),
    '19/20': ('2019-07-01T00:00:00Z', '2020-08-19T23:59:59Z'),  # 疫情复赛延至 2020-08 中旬，避开 20/21 法甲 08-21 揭幕战
    '20/21': ('2020-08-20T00:00:00Z', '2021-06-30T23:59:59Z'),
    '21/22': ('2021-07-01T00:00:00Z', '2022-06-30T23:59:59Z'),
    '22/23': ('2022-07-01T00:00:00Z', '2023-06-30T23:59:59Z'),
    '23/24': ('2023-07-01T00:00:00Z', '2024-06-30T23:59:59Z'),
    '24/25': ('2024-07-01T00:00:00Z', '2025-06-30T23:59:59Z'),
    '25/26': ('2025-07-01T00:00:00Z', '2026-06-30T23:59:59Z'),
    '26/27': ('2026-07-01T00:00:00Z', '2027-06-30T23:59:59Z'),
}


def _to_unix_ts(iso_str: str) -> int:
    return int(datetime.fromisoformat(iso_str.replace('Z', '+00:00')).timestamp())


class UltraClient:
    """线程安全的 Ultra 请求器：共享发车槽位令牌桶（重叠 RTT）+ 每线程独立 Session + 429 自动退避。"""

    def __init__(self, key: str, min_interval: float = 1.58):
        if not key:
            raise APIError('缺少 FIVEDOLLAR_API_KEY 环境变量。')
        self.key = key
        self.min_interval = max(0.0, float(min_interval))
        self._tls = threading.local()
        self._slot_lock = threading.Lock()
        self._next_slot = 0.0
        self.calls = 0

    def _get_session(self) -> requests.Session:
        s = getattr(self._tls, 'session', None)
        if s is None:
            s = requests.Session()
            s.headers.update({'Authorization': f'Bearer {self.key}', 'Accept': 'application/json'})
            self._tls.session = s
        return s

    def _reset_session(self) -> None:
        s = getattr(self._tls, 'session', None)
        if s is not None:
            try:
                s.close()
            except Exception:
                pass
            self._tls.session = None

    def _acquire_slot(self) -> None:
        """发请求前预约令牌槽位并在锁外睡眠，使网络 RTT 与限速间隔并发重叠。"""
        if self.min_interval <= 0:
            return
        with self._slot_lock:
            now_ts = time.monotonic()
            target = max(now_ts, self._next_slot)
            self._next_slot = target + self.min_interval
            wait = target - now_ts
        if wait > 0:
            time.sleep(wait)

    def _push_back_slots(self, delay: float) -> None:
        with self._slot_lock:
            self._next_slot = max(self._next_slot, time.monotonic() + delay)

    def get(self, path: str, **params) -> dict:
        rate_waits = 0
        net_retries = 0
        while True:
            self._acquire_slot()
            try:
                r = self._get_session().get(BASE + path, params=params or None, timeout=30)
            except requests.RequestException as exc:
                net_retries += 1
                if net_retries > 8:
                    raise APIError(f'网络连接失败（重试耗尽）: {type(exc).__name__}: {exc}') from exc
                self._reset_session()
                delay = min(2 ** net_retries, 45)
                # 断网或连接中断时同步顺延全局槽位，避免并发线程同时撞错跳过大量市场。
                self._push_back_slots(delay)
                time.sleep(delay)
                continue

            with self._slot_lock:
                self.calls += 1

            if r.status_code == 429:
                rate_waits += 1
                if rate_waits > 10:
                    raise APIError('连续 10 次触发 429 限流，中止等待。')
                ra = r.headers.get('Retry-After', '')
                delay = max(int(ra) + 2, 15) if str(ra).isdigit() else 60
                self._push_back_slots(delay)
                print(f'[{datetime.now().strftime("%H:%M:%S")}] 触发 429 限流，全局顺延 {delay}s（第 {rate_waits}/10 次）', flush=True)
                time.sleep(delay)
                continue

            if r.status_code >= 500:
                net_retries += 1
                if net_retries > 8:
                    raise APIError(f'服务端 {r.status_code} 连续失败: {r.text[:300]}')
                delay = min(2 ** net_retries, 45)
                self._push_back_slots(delay)
                time.sleep(delay)
                continue

            if r.status_code in (401, 403):
                raise APIError(f'HTTP {r.status_code} 认证或套餐权限不足: {r.text[:300]}')

            if not r.ok:
                raise APIError(f'HTTP {r.status_code} 请求 {path}: {r.text[:300]}')

            payload = r.json()
            if payload.get('success') not in (1, True):
                raise APIError(f'服务端返回失败 {path}: {str(payload.get("error"))[:300]}')
            return payload


def ensure_multi_odds_table(conn) -> None:
    """确保多公司赔率拆行表 fixture_odds_multi 存在。"""
    conn.execute('''
        CREATE TABLE IF NOT EXISTS fixture_odds_multi (
            fixture_id INTEGER NOT NULL,
            bookmaker TEXT NOT NULL,
            bookmaker_name TEXT,
            odds_json TEXT NOT NULL,
            fetched_at TEXT NOT NULL,
            PRIMARY KEY (fixture_id, bookmaker)
        )
    ''')


def ensure_events_table(conn) -> None:
    """确保 Ultra 补充分钟事件时间轴表 fixture_events 存在。"""
    conn.execute('''
        CREATE TABLE IF NOT EXISTS fixture_events (
            fixture_id INTEGER PRIMARY KEY,
            events_json TEXT NOT NULL,
            fetched_at TEXT NOT NULL
        )
    ''')


def save_multi_odds(conn, fixture_id: int, payload: dict) -> int:
    """将单场多公司赔率同步写入 fixture_odds（Bet365 主盘）及 fixture_odds_multi（按公司拆行）。"""
    save_odds(conn, fixture_id, payload)
    bms = (payload.get('data') or {}).get('bookmakers') or []
    ts = now()
    # 完赛同步以 5Dollar 终盘整场覆写，避免残留赛前 OddsPapi 写入的旧行导致口径混杂。
    conn.execute('DELETE FROM fixture_odds_multi WHERE fixture_id = ?', (fixture_id,))
    if not bms:
        # 写占位记录避免上游确实无赔率的场次每次重跑反复请求
        conn.execute(
            'INSERT OR REPLACE INTO fixture_odds_multi VALUES (?,?,?,?,?)',
            (fixture_id, '__none__', 'NoBookmaker', '{}', ts),
        )
        return 0
    for bm in bms:
        slug = str(bm.get('slug') or bm.get('name') or 'unknown').lower()
        name = str(bm.get('name') or slug)
        odds_str = json.dumps(bm.get('odds') or {}, ensure_ascii=False)
        conn.execute(
            'INSERT OR REPLACE INTO fixture_odds_multi VALUES (?,?,?,?,?)',
            (fixture_id, slug, name, odds_str, ts),
        )
    return len(bms)


def sync_fixtures(conn, client, leagues: dict[str, int], seasons: tuple[str, ...]) -> int:
    """阶段 1：按联赛 × 赛季拉取已完赛赛程与统计（含危险进攻/半场统计）入库 fixtures。"""
    total_saved = 0
    for ssn in seasons:
        if ssn not in SEASON_WINDOWS:
            raise ValueError(f'不支持的赛季格式: {ssn}，可选: {list(SEASON_WINDOWS)}')
        st_ts = _to_unix_ts(SEASON_WINDOWS[ssn][0])
        ed_ts = _to_unix_ts(SEASON_WINDOWS[ssn][1])
        for lg, lid in leagues.items():
            lg_saved = 0
            for page in range(1, 30):
                resp = client.get(
                    f'/leagues/{lid}/fixtures',
                    start_time=st_ts,
                    end_time=ed_ts,
                    status='finished',
                    per_page=100,
                    page=page,
                    order='asc',
                    include='stats',
                )
                rows = resp.get('data') or []
                if rows:
                    def _write_page(batch=rows, s=ssn):
                        for fx in batch:
                            if fx.get('id') is not None:
                                save_fixture(conn, fx, s)
                    write_with_retry(conn, _write_page)
                    lg_saved += len(rows)
                if not (resp.get('pagination') or {}).get('has_more'):
                    break
            total_saved += lg_saved
            print(f'[阶段1赛程] {ssn} {lg} (id={lid}): 入库 {lg_saved} 场（累计 {total_saved}）', flush=True)
    return total_saved


def sync_multi_odds(
    conn,
    client,
    leagues: dict[str, int],
    seasons: tuple[str, ...],
    bookmakers: tuple[str, ...] = DEFAULT_BOOKMAKERS,
    limit: int = 0,
    workers: int = 1,
) -> int:
    """阶段 2：补齐 fixtures 中尚未拉取多公司赔率的场次（支持并发抓取 + 主线程串行短事务落库）。"""
    ensure_multi_odds_table(conn)
    conn.commit()

    lids = list(leagues.values())
    ph_l = ','.join('?' for _ in lids)
    ph_s = ','.join('?' for _ in seasons)
    # 排序：未入 fixture_odds 的场次最优先，其次按赛季与开球时间倒序；
    # 若某场仅有赛前核价写入（fetched_at < kickoff_utc），完赛后仍允许重新拉取并覆盖为 5Dollar 终盘。
    pending = conn.execute(
        f'''
        SELECT f.fixture_id, f.season, f.league_id
        FROM fixtures f
        LEFT JOIN fixture_odds o ON f.fixture_id = o.fixture_id
        WHERE f.league_id IN ({ph_l})
          AND f.season IN ({ph_s})
          AND NOT EXISTS (
              SELECT 1 FROM fixture_odds_multi m
              WHERE m.fixture_id = f.fixture_id
                AND (f.kickoff_utc IS NULL OR datetime(m.fetched_at) >= datetime(f.kickoff_utc))
          )
        ORDER BY (CASE WHEN o.fixture_id IS NULL THEN 0 ELSE 1 END) ASC,
                 f.season DESC, f.kickoff_utc DESC, f.fixture_id ASC
        ''',
        (*lids, *seasons),
    ).fetchall()

    if limit and limit > 0:
        pending = pending[:limit]
    total = len(pending)
    if not total:
        print('[阶段2赔率] 所有目标场次已全部入库 fixture_odds_multi，无需额外请求。', flush=True)
        return 0

    bm_param = ','.join(bookmakers)
    workers = max(1, int(workers))
    print(f'[阶段2赔率] 待拉取 {total} 场（workers={workers}，{len(bookmakers)} 家公司: {bm_param}）...', flush=True)
    saved = 0
    done_cnt = 0
    t0 = time.monotonic()

    def _fetch_one(row):
        fid, ssn, _ = row
        try:
            return fid, ssn, client.get(f'/fixtures/{fid}/odds', bookmakers=bm_param), None
        except APIError as exc:
            return fid, ssn, None, str(exc)

    def _handle_result(fid, ssn, payload, err_msg):
        nonlocal saved, done_cnt
        done_cnt += 1
        if err_msg is not None:
            if '401' in err_msg or '403' in err_msg:
                raise APIError(err_msg)
            print(f'[跳过] fixture_id={fid} ({ssn}) 拉取失败: {err_msg}', flush=True)
        else:
            write_with_retry(conn, lambda f=fid, p=payload: save_multi_odds(conn, f, p))
            saved += 1
        if done_cnt % 50 == 0 or done_cnt == total:
            elapsed_min = max((time.monotonic() - t0) / 60.0, 1e-6)
            rate = done_cnt / elapsed_min
            print(f'[阶段2进度] {done_cnt}/{total}（本次已入库 {saved} 场，速率 {rate:.1f} 场/分，最新 fid={fid}, {ssn}）', flush=True)

    if workers <= 1:
        for row in pending:
            _handle_result(*_fetch_one(row))
    else:
        batch_size = max(workers * 30, 100)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, total, batch_size):
                chunk = pending[start:start + batch_size]
                for res in pool.map(_fetch_one, chunk):
                    _handle_result(*res)
    return saved


def sync_events(
    conn,
    client,
    leagues: dict[str, int],
    seasons: tuple[str, ...],
    limit: int = 0,
    workers: int = 3,
) -> int:
    """补齐 fixtures 中尚未拥有分钟级 events 时间轴的场次（自动跳过 web_odds_5d 与 source_raw 已有场次）。"""
    ensure_events_table(conn)
    conn.commit()

    existing_events: set[int] = {r[0] for r in conn.execute('SELECT fixture_id FROM fixture_events').fetchall()}
    has_table = lambda t: bool(conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (t,)).fetchone())
    if has_table('web_odds_5d'):
        existing_events.update(
            r[0] for r in conn.execute(
                "SELECT fixture_id FROM web_odds_5d WHERE events_json IS NOT NULL AND events_json != '' AND events_json != '[]'"
            ).fetchall()
        )
    if has_table('source_raw'):
        existing_events.update(
            int(r[0]) for r in conn.execute(
                "SELECT source_id FROM source_raw WHERE source='5Dollar' AND json_array_length(json_extract(payload, '$.data.events')) > 0"
            ).fetchall()
            if str(r[0]).isdigit()
        )

    lids = list(leagues.values())
    ph_l = ','.join('?' for _ in lids)
    ph_s = ','.join('?' for _ in seasons)
    rows = conn.execute(
        f'''
        SELECT fixture_id, season
        FROM fixtures
        WHERE league_id IN ({ph_l}) AND season IN ({ph_s})
        ORDER BY season DESC, kickoff_utc DESC, fixture_id ASC
        ''',
        (*lids, *seasons),
    ).fetchall()
    pending = [(fid, ssn) for fid, ssn in rows if fid not in existing_events]
    if limit and limit > 0:
        pending = pending[:limit]
    total = len(pending)
    if not total:
        print('[阶段3 events] 所有目标场次已拥有事件时间轴，无需额外拉取。', flush=True)
        return 0

    workers = max(1, int(workers))
    print(f'[阶段3 events] 待补齐 {total} 场（workers={workers}）...', flush=True)
    saved = 0
    done_cnt = 0
    t0 = time.monotonic()

    def _fetch_one(row):
        fid, ssn = row
        try:
            return fid, ssn, client.get(f'/fixtures/{fid}', include='events'), None
        except APIError as exc:
            return fid, ssn, None, str(exc)

    def _handle_result(fid, ssn, payload, err_msg):
        nonlocal saved, done_cnt
        done_cnt += 1
        if err_msg is not None:
            if '401' in err_msg or '403' in err_msg:
                raise APIError(err_msg)
            print(f'[跳过 events] fixture_id={fid} ({ssn}) 失败: {err_msg}', flush=True)
        else:
            evs = (payload.get('data') or {}).get('events') or []
            ev_str = json.dumps(evs, ensure_ascii=False)
            ts = now()
            write_with_retry(
                conn,
                lambda f=fid, s=ev_str, t=ts: conn.execute(
                    'INSERT OR REPLACE INTO fixture_events VALUES (?,?,?)', (f, s, t)
                ),
            )
            saved += 1
        if done_cnt % 50 == 0 or done_cnt == total:
            rate = done_cnt / max((time.monotonic() - t0) / 60.0, 1e-6)
            print(f'[events进度] {done_cnt}/{total}（已入库 {saved} 场，速率 {rate:.1f} 场/分，最新 fid={fid}, {ssn}）', flush=True)

    if workers <= 1:
        for row in pending:
            _handle_result(*_fetch_one(row))
    else:
        batch_size = max(workers * 30, 100)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, total, batch_size):
                for res in pool.map(_fetch_one, pending[start:start + batch_size]):
                    _handle_result(*res)
    return saved


def _resolve_leagues(arg: str | None, scope: str = 'leagues') -> dict[str, int]:
    pools = {
        'leagues': FIVEDOLLAR_LEAGUES,
        'non_big5': {name: FIVEDOLLAR_LEAGUES[name] for name in NON_BIG5_LEAGUES},
        'cups': FIVEDOLLAR_CUPS,
        'intl': FIVEDOLLAR_INTL,
        'all': {**FIVEDOLLAR_LEAGUES, **FIVEDOLLAR_CUPS, **FIVEDOLLAR_INTL},
    }
    if scope not in pools:
        raise ValueError(f'未知赛事范围: {scope}，可选: {tuple(pools)}')
    pool = dict(pools[scope])
    if not arg:
        return pool
    picked = {}
    for x in [s.strip() for s in arg.split(',') if s.strip()]:
        if x not in pool:
            raise ValueError(f'未知赛事: {x}，可选: {list(pool)}')
        picked[x] = pool[x]
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description='5Dollar Ultra 全量赛程、事件与多公司赔率收敛同步')
    parser.add_argument('--stage', choices=('fixtures', 'odds', 'events', 'all'), default='all', help='执行阶段')
    parser.add_argument('--scope', choices=('leagues', 'non_big5', 'cups', 'intl', 'all'), default='leagues', help='赛事范围')
    parser.add_argument('--seasons', type=str, default=','.join(DEFAULT_SEASONS), help='逗号分隔赛季')
    parser.add_argument('--leagues', type=str, default='', help='逗号分隔中文赛事名，默认按 --scope 全选')
    parser.add_argument('--bookmakers', type=str, default=','.join(DEFAULT_BOOKMAKERS), help='逗号分隔公司 slug')
    parser.add_argument('--interval', type=float, default=1.58, help='全局令牌桶发车间隔秒（40 req/min 下推荐 1.58）')
    parser.add_argument('--workers', type=int, default=3, help='并发请求线程数（默认 3）')
    parser.add_argument('--limit', type=int, default=0, help='最多拉取场次数（0 表示全量）')
    args = parser.parse_args()

    load_keys()
    key = os.getenv('FIVEDOLLAR_API_KEY')
    if not key:
        raise SystemExit('缺少 FIVEDOLLAR_API_KEY，请在 .env 或环境变量配置。')

    leagues = _resolve_leagues(args.leagues, scope=args.scope)
    seasons = tuple(s.strip() for s in args.seasons.split(',') if s.strip())
    bookmakers = tuple(b.strip().lower() for b in args.bookmakers.split(',') if b.strip())

    client = UltraClient(key, min_interval=args.interval)
    with connect() as conn:
        ensure_multi_odds_table(conn)
        ensure_events_table(conn)
        if args.stage in ('fixtures', 'all'):
            sync_fixtures(conn, client, leagues, seasons)
        if args.stage in ('odds', 'all'):
            sync_multi_odds(conn, client, leagues, seasons, bookmakers=bookmakers, limit=args.limit, workers=args.workers)
        if args.stage in ('events', 'all'):
            sync_events(conn, client, leagues, seasons, limit=args.limit, workers=args.workers)


if __name__ == '__main__':
    main()
