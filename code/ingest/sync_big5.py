"""增量同步 2026–27 五大联赛原始数据到 SQLite（source_raw）。"""
import sys as _sys
from pathlib import Path as _Path
_CODE_DIR = str(_Path(__file__).resolve().parents[1])
if _CODE_DIR not in _sys.path:
    _sys.path.insert(0, _CODE_DIR)

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

from core.common import (APIError, Client, FIVEDOLLAR_LEAGUES, SEASON_5D, SEASON_LABEL,
                         SEASON_START_YEAR, connect, ensure_source_raw, fivedollar_min_interval,
                         get_nested, has_complete_fixture_detail, load_keys,
                         normalize_list_odds_payload, save_odds, season_months,
                         thread_session_get, write_with_retry)
from core.common import save_fixture
from ingest.sync_ultra_5dollar import ensure_events_table

ROOT = Path(__file__).resolve().parents[2]
SEASON = SEASON_5D
ESPN_SEASON = SEASON_LABEL
ESPN_LEAGUES = {'英超': 'eng.1', '西甲': 'esp.1', '意甲': 'ita.1', '德甲': 'ger.1', '法甲': 'fra.1'}
BASE = 'https://site.api.espn.com/apis/site/v2/sports/soccer/'


def take_fields(data, fields):
    return {field: data[field] for field in fields if field in data}


def compact_event(event):
    # 比赛匹配只需日期、ID、比分和球队 ID；保留赛事赔率字段供后续建模。
    competition = (event.get('competitions') or [{}])[0]
    return {**take_fields(event, ('id', 'date', 'odds', 'pickcenter')),
            'competitions': [{
                **take_fields(competition, ('odds', 'name')),
                'competitors': [take_fields(team, ('id', 'homeAway', 'score'))
                                for team in competition.get('competitors') or []],
            }]}


def compact_summary(summary):
    # 只留主表会导出的比赛、阵容和统计字段；ESPN 赔率原样保留。
    game_info = summary.get('gameInfo') or {}
    rosters = []
    for group in summary.get('rosters') or []:
        roster = []
        for player in group.get('roster') or []:
            roster.append({**take_fields(player, ('jersey', 'starter', 'subbedIn', 'subbedOut', 'formationPlace')),
                           'athlete': take_fields(player.get('athlete') or {}, ('id', 'displayName')),
                           'position': take_fields(player.get('position') or {}, ('abbreviation',)),
                           'stats': [take_fields(stat, ('name', 'value', 'displayValue'))
                                     for stat in player.get('stats') or []]})
        rosters.append({'team': take_fields(group.get('team') or {}, ('id',)),
                        'formation': group.get('formation'), 'roster': roster})
    changes = []
    for change in summary.get('keyEvents') or []:
        if (change.get('type') or {}).get('type') != 'substitution':
            continue
        changes.append({'type': take_fields(change.get('type') or {}, ('type',)),
                        'team': take_fields(change.get('team') or {}, ('id',)),
                        'clock': take_fields(change.get('clock') or {}, ('displayValue',)),
                        'participants': [{'athlete': take_fields((item.get('athlete') or {}), ('id', 'displayName'))}
                                         for item in (change.get('participants') or [])[:2]]})
    teams = []
    for team in (summary.get('boxscore') or {}).get('teams') or []:
        teams.append({'homeAway': team.get('homeAway'),
                      'statistics': [take_fields(stat, ('name', 'displayValue'))
                                     for stat in team.get('statistics') or []]})
    return {**take_fields(summary, ('odds', 'pickcenter')),
            'gameInfo': {'venue': take_fields(game_info.get('venue') or {}, ('fullName',)),
                         'officials': [{'position': take_fields(official.get('position') or {}, ('name',)),
                                        **take_fields(official, ('displayName', 'fullName'))}
                                       for official in game_info.get('officials') or []]},
            'rosters': rosters, 'keyEvents': changes, 'boxscore': {'teams': teams}}


def sync_espn(conn, full=False):
    cached = {source_id for source_id, in conn.execute(
        "SELECT source_id FROM source_raw WHERE source='ESPN' AND season=?", (SEASON,))}
    existing_leagues = {league for league, in conn.execute(
        "SELECT DISTINCT league FROM source_raw WHERE source='ESPN' AND season=?", (SEASON,))}
    now = datetime.now(timezone.utc)
    all_months = season_months(SEASON_START_YEAR, now_dt=now, full=True, cap_to_now=True)
    recent_months = season_months(SEASON_START_YEAR, now_dt=now, back_months=1, forward_months=0, full=False, cap_to_now=True)

    board_tasks = []
    for league, slug in ESPN_LEAGUES.items():
        months = all_months if (full or league not in existing_leagues) else recent_months
        for month in months:
            board_tasks.append((league, slug, month))

    def fetch_board(task):
        league, slug, month = task
        try:
            response = thread_session_get(BASE + slug + '/scoreboard', requests_mod=requests,
                                          params={'dates': month, 'limit': 1000}, timeout=(5, 25))
            response.raise_for_status()
            return league, slug, month, response.json()
        except (requests.RequestException, ValueError):
            return league, slug, month, None

    failures = []
    pending_events = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for league, slug, month, payload in pool.map(fetch_board, board_tasks):
            if not isinstance(payload, dict):
                failures.append(f'ESPN {league} {month}')
                continue
            for event in payload.get('events') or []:
                if (event.get('id') and (event.get('status') or {}).get('type', {}).get('completed')
                        and str(event['id']) not in cached):
                    pending_events[(league, str(event['id']))] = (league, slug, str(event['id']), event)

    summary_tasks = list(pending_events.values())

    def fetch_summary(task):
        league, slug, event_id, event = task
        try:
            response = thread_session_get(BASE + slug + '/summary', requests_mod=requests,
                                          params={'event': event_id}, timeout=(5, 25))
            response.raise_for_status()
            return league, event_id, event, response.json()
        except (requests.RequestException, ValueError):
            return league, event_id, event, None

    saved, batch = 0, []
    if summary_tasks:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for idx, (league, event_id, event, summary) in enumerate(pool.map(fetch_summary, summary_tasks), 1):
                if not isinstance(summary, dict):
                    failures.append(f'ESPN {league} {event_id}')
                    continue
                payload = {'event': compact_event(event), 'summary': compact_summary(summary)}
                batch.append((
                    'ESPN', league, SEASON, event_id,
                    json.dumps(payload, ensure_ascii=False), datetime.now(timezone.utc).isoformat(),
                ))
                saved += 1
                if len(batch) >= 50:
                    to_write = batch
                    write_with_retry(conn, lambda rows=to_write: conn.executemany(
                        'INSERT OR REPLACE INTO source_raw VALUES (?,?,?,?,?,?)', rows))
                    batch = []
                    print(f'  ESPN 五大联赛详情进度 {idx}/{len(summary_tasks)}（已存 {saved}）', flush=True)
        if batch:
            to_write = batch
            write_with_retry(conn, lambda rows=to_write: conn.executemany(
                'INSERT OR REPLACE INTO source_raw VALUES (?,?,?,?,?,?)', rows))
    print(f'ESPN 五大联赛新增详情 {saved}/{len(summary_tasks)} 场，失败 {len(failures)}（模式={"全量" if full else "近期"}）。', flush=True)
    for failure in failures:
        print('未取得', failure, flush=True)


def sync_fivedollar(conn, key):
    # fixtures 由 core.common.connect 初始化；事件表复用 Ultra 的建表函数。
    ensure_events_table(conn)
    client = Client(key, min_interval=fivedollar_min_interval(), retry_429=True)
    # 直接使用公共联赛 ID 表，避免空库或新赛季冷启动时无法反推 ID。
    league_ids = {league: FIVEDOLLAR_LEAGUES[league] for league in ESPN_LEAGUES}

    cached = {source_id for source_id, in conn.execute(
        "SELECT source_id FROM source_raw WHERE source='5Dollar' AND season=?", (SEASON,))}
    # 线上只处理本档到期且尚未完赛的 ID，手动全量同步仍走原有入口。
    scope = json.loads(os.environ["CLOUD_SCORE_IDS"]) if "CLOUD_SCORE_IDS" in os.environ else None
    if scope is not None:
        pending_ids = set(scope) - cached
        if not pending_ids:
            return
        leagues = {scope[fid] for fid in pending_ids}
        league_ids = {name: lid for name, lid in league_ids.items() if name in leagues}
    saved = 0
    detail_hits = detail_fallbacks = odds_hits = odds_fallbacks = 0
    list_include = 'stats,events,odds'
    for league, league_id in league_ids.items():
        for page in range(1, 16):
            params = dict(season=SEASON, status='finished', order='desc', per_page=50, page=page)
            try:
                response = client.get(f'/leagues/{league_id}/fixtures', **params, include=list_include)
            except APIError as exc:
                if list_include == 'stats,events,odds' and any(code in str(exc) for code in ('HTTP 400:', 'HTTP 403:', 'HTTP 422:')):
                    list_include = 'stats'
                    print('5Dollar 列表不支持 stats,events,odds，降级为 include=stats。', flush=True)
                    response = client.get(f'/leagues/{league_id}/fixtures', **params, include=list_include)
                else:
                    raise
            fixtures = response.get('data') or []
            pending = [fixture for fixture in fixtures if str(fixture['id']) not in cached]
            if scope is not None:
                pending = [f for f in pending if str(f["id"]) in pending_ids]
            print(f'5Dollar {league} 第 {page} 页待补 {len(pending)} 场。', flush=True)
            for fixture in pending:
                if has_complete_fixture_detail(fixture):
                    data = fixture
                    detail_hits += 1
                else:
                    detail = client.get(f"/fixtures/{fixture['id']}", include='stats,events')
                    data = detail.get('data') or {}
                    detail_fallbacks += 1
                # 某些套餐只在列表响应中返回统计；保留两种响应中有值的内容。
                for field in ('statistics', 'corners', 'cards', 'goals', 'events'):
                    if not data.get(field) and fixture.get(field):
                        data[field] = fixture[field]
                payload = {'success': 1, 'data': data}
                row = (
                    '5Dollar', league, SEASON, str(fixture['id']),
                    json.dumps(payload, ensure_ascii=False), datetime.now(timezone.utc).isoformat(),
                )
                write_with_retry(conn, lambda r=row: conn.execute(
                    'INSERT OR REPLACE INTO source_raw VALUES (?,?,?,?,?,?)', r))
                # 列表/详情响应已是完赛数据，直接复用 Ultra 的赛果字段映射，不增加 API 请求。
                write_with_retry(conn, lambda d=data: save_fixture(conn, d, SEASON))
                events = data.get('events') or []
                if events:
                    event_row = (int(fixture['id']), json.dumps(events, ensure_ascii=False),
                                 datetime.now(timezone.utc).isoformat())
                    write_with_retry(conn, lambda r=event_row: conn.execute(
                        'INSERT OR REPLACE INTO fixture_events VALUES (?,?,?)', r))
                cached.add(str(fixture['id']))
                saved += 1
                list_odds = normalize_list_odds_payload(fixture)
                if list_odds and str(get_nested(list_odds, 'data', 'fixture_id')) == str(fixture['id']):
                    write_with_retry(conn, lambda fid=int(fixture['id']), p=list_odds: save_odds(conn, fid, p))
                    odds_hits += 1
                else:
                    odds_fallbacks += 1
            if not pending or not (response.get('pagination') or {}).get('has_more'):
                break
    print(f'5Dollar 新增 {saved} 场。', flush=True)
    print(f'5Dollar 详情批量命中 {detail_hits} 场、降级逐场 {detail_fallbacks} 场；'
          f'赔率批量命中 {odds_hits} 场、降级逐场 {odds_fallbacks} 场。', flush=True)
    backfill_fixture_events_from_source_raw(conn, season=SEASON)


def backfill_fixture_events_from_source_raw(conn, season=None) -> int:
    """从本地 5Dollar 原始响应补齐缺失或为空的比赛事件。"""
    ensure_events_table(conn)
    ensure_source_raw(conn)
    existing = {fixture_id for fixture_id, in conn.execute('''
        SELECT fixture_id FROM fixture_events
        WHERE events_json IS NOT NULL AND trim(events_json) NOT IN ('', '[]', 'null')
    ''')}
    sql = "SELECT source_id, payload, fetched_at FROM source_raw WHERE source='5Dollar'"
    params = ()
    if season is not None:
        sql += ' AND season=?'
        params = (season,)

    batch = []
    for source_id, raw_payload, fetched_at in conn.execute(sql, params):
        if not source_id or not re.fullmatch(r'[0-9]+', source_id):
            continue
        fixture_id = int(source_id)
        if fixture_id in existing:
            continue
        try:
            payload = json.loads(raw_payload)
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        # 优先读取详情层事件，旧响应缺少该字段时回退到顶层。
        data = payload.get('data') or {}
        events = data.get('events', payload.get('events')) if isinstance(data, dict) else payload.get('events')
        if isinstance(events, list) and events:
            batch.append((fixture_id, json.dumps(events, ensure_ascii=False),
                          fetched_at or datetime.now(timezone.utc).isoformat()))
            existing.add(fixture_id)

    # 分批提交，缩短每次写事务的持锁时间。
    for start in range(0, len(batch), 200):
        chunk = batch[start:start + 200]
        write_with_retry(conn, lambda chunk=chunk: conn.executemany(
            'INSERT OR REPLACE INTO fixture_events VALUES (?,?,?)', chunk))
    print(f'5Dollar 补写比赛事件 {len(batch)} 条（{season if season is not None else "全部赛季"}）。', flush=True)
    return len(batch)


def backfill_fixtures_from_source_raw(conn, season=None) -> dict[str, int]:
    """仅从本地 5Dollar 原始完赛响应幂等补齐 fixtures 与已有事件时间轴。"""
    ensure_events_table(conn)
    sql = """
        SELECT s.source_id, s.season, s.payload
        FROM source_raw s
        LEFT JOIN fixtures f ON CAST(s.source_id AS INTEGER) = f.fixture_id
        WHERE s.source = '5Dollar' AND f.fixture_id IS NULL
    """
    params = ()
    if season is not None:
        sql += ' AND s.season = ?'
        params = (season,)
    fixtures_saved = events_saved = 0
    for source_id, source_season, raw_payload in conn.execute(sql, params):
        try:
            data = (json.loads(raw_payload) or {}).get('data') or {}
        except (TypeError, ValueError):
            continue
        # 防止将未完赛缓存误当作赛果；5Dollar 状态在不同响应中可能是字符串或对象。
        status = data.get('status')
        if isinstance(status, dict):
            status = status.get('short') or status.get('name') or status.get('long')
        if str(status or '').strip().lower() not in {'finished', 'complete', 'completed', 'ft', 'aet', 'pen'}:
            continue
        if data.get('id') is None:
            data['id'] = source_id
        write_with_retry(conn, lambda d=data, s=source_season: save_fixture(conn, d, s))
        fixtures_saved += 1
        events = data.get('events') or []
        if events:
            row = (int(data['id']), json.dumps(events, ensure_ascii=False),
                   datetime.now(timezone.utc).isoformat())
            write_with_retry(conn, lambda r=row: conn.execute(
                'INSERT OR REPLACE INTO fixture_events VALUES (?,?,?)', r))
            events_saved += 1
    return {'fixtures': fixtures_saved, 'events': events_saved}


def sync_fivedollar_odds(conn, key, limit=50, interval=None, wait_on_429=False):
    """按从旧到新顺序补拉五大联赛完整 Bet365 水位到 fixture_odds（支持断点续传）。"""
    # 套餐只开放最近 12 个月历史：留 1 天缓冲避开边缘 403，提前过滤避免白耗额度。
    # Ultra 默认按 1.6 秒节拍；限 300 次/小时的后台长跑可用 --odds-interval 12.5。
    cutoff = (datetime.now(timezone.utc) - timedelta(days=364)).strftime('%Y-%m-%d')
    rows = conn.execute('''
        SELECT s.source_id, s.season
        FROM source_raw s
        LEFT JOIN fixture_odds o ON CAST(s.source_id AS INTEGER) = o.fixture_id
        WHERE s.source = '5Dollar' AND o.fixture_id IS NULL
          AND json_extract(s.payload, '$.data.kickoff_utc') >= ?
        ORDER BY s.season ASC, json_extract(s.payload, '$.data.kickoff_utc') ASC, CAST(s.source_id AS INTEGER) ASC
    ''', (cutoff,)).fetchall()
    pending = rows[:limit] if limit and limit > 0 else rows
    if not pending:
        print('5Dollar 五大联赛水位已全部入库。', flush=True)
        return 0
    client = Client(key, min_interval=fivedollar_min_interval() if interval is None else interval, retry_429=True)
    saved = 0
    for source_id, season in pending:
        payload = None
        aborted = False
        for wait_try in range(11):
            try:
                payload = client.get(f'/fixtures/{source_id}/odds')
                break
            except APIError as exc:
                msg = str(exc)
                is_rate = '429' in msg or '请求达到额度' in msg
                is_net = '网络连接失败' in msg
                if (is_rate or is_net) and wait_on_429 and wait_try < 10:
                    # 后台长跑遇限流或断网时休眠等待恢复，避免跳过大量场次或提前退出。
                    match = re.search(r'Retry-After=(\d+)', msg) if is_rate else None
                    delay = max(int(match.group(1)) + 5, 60) if match else (600 if is_rate else 60)
                    now_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    tag = '429 限流' if is_rate else '网络断开'
                    print(f'[{now_str}] 触发{tag}，休眠 {delay} 秒后继续（第 {wait_try + 1}/10 次等待）: {msg}', flush=True)
                    time.sleep(delay)
                    continue
                if is_rate or (is_net and wait_on_429):
                    # 额度耗尽（非等待模式）或连续等待 10 次仍失败时立即中止。
                    print(f'5Dollar 水位补拉中止（{msg}）。', flush=True)
                    aborted = True
                    break
                print(f'5Dollar {season} 比赛 {source_id} 水位跳过（{msg}）。', flush=True)
                break
        if aborted:
            break
        if payload is None:
            continue
        if str(get_nested(payload, 'data', 'fixture_id')) != str(source_id):
            print(f'5Dollar {season} 比赛 {source_id} 赔率响应未通过比赛 ID 核对。', flush=True)
            continue
        write_with_retry(conn, lambda fid=int(source_id), p=payload: save_odds(conn, fid, p))
        saved += 1
    print(f'5Dollar 水位新增 {saved}/{len(pending)} 场（剩余待补 {len(rows) - len(pending)} 场）。', flush=True)
    return saved


def main(full=False, odds_only=False, odds_limit=50, odds_interval=None, wait_on_429=False,
         backfill_events_only=False, results_only=False):
    # 仅补写时直接读取本地缓存，无需加载 API 密钥。
    if backfill_events_only:
        with connect() as conn:
            backfill_fixture_events_from_source_raw(conn)
        return
    load_keys()
    key = os.getenv('FIVEDOLLAR_API_KEY')
    if not key:
        raise SystemExit('缺少 FIVEDOLLAR_API_KEY。')
    with connect() as conn:
        ensure_source_raw(conn)
        if results_only:
            sync_fivedollar(conn, key)
            return
        if not odds_only:
            sync_espn(conn, full=full)
            sync_fivedollar(conn, key)
        sync_fivedollar_odds(conn, key, limit=odds_limit, interval=odds_interval, wait_on_429=wait_on_429)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true', help='扫描本赛季全部月份 ESPN 赛程')
    parser.add_argument('--odds-only', action='store_true', help='仅补拉五大联赛 fixture_odds 完整水位')
    parser.add_argument('--backfill-events-only', action='store_true', help='仅从本地缓存补写全部赛季比赛事件')
    parser.add_argument('--results-only', action='store_true', help='仅更新 5Dollar 五大联赛完赛赛果')
    parser.add_argument('--odds-limit', type=int, default=50, help='单次最多补拉水位场次（0 表示不限）')
    parser.add_argument('--odds-interval', type=float, default=fivedollar_min_interval(), help='单次水位请求最小间隔秒数；默认读取 FIVEDOLLAR_MIN_INTERVAL（Ultra 默认 1.6）')
    parser.add_argument('--wait-on-429', action='store_true', help='触发 429 额度上限时自动休眠等待恢复后继续，适合后台长跑')
    args = parser.parse_args()
    main(full=args.full, odds_only=args.odds_only, odds_limit=args.odds_limit,
         odds_interval=args.odds_interval, wait_on_429=args.wait_on_429,
         backfill_events_only=args.backfill_events_only, results_only=args.results_only)
