"""采集赛前 5Dollar 赔率，以及 ESPN / API-Football 官方阵容和主裁快照。"""
import sys as _sys
from pathlib import Path as _Path
_CODE_DIR = str(_Path(__file__).resolve().parents[1])
if _CODE_DIR not in _sys.path:
    _sys.path.insert(0, _CODE_DIR)

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import requests

from core.common import (APIError, Client, FIVEDOLLAR_LEAGUES, SEASON_5D, SEASON_LABEL,
                         connect, fivedollar_min_interval, get_nested, load_keys, load_env_vars,
                         normalize_list_odds_payload, odds_block,
                         thread_session_get)
from ingest.sync_big5 import BASE as ESPN_BASE, ESPN_LEAGUES
from core.team_lookup import translate_name

LEAGUES = FIVEDOLLAR_LEAGUES


def _ensure_odds_tables(conn):
    conn.execute('''CREATE TABLE IF NOT EXISTS odds_snapshots (
        id INTEGER PRIMARY KEY, source TEXT NOT NULL, league TEXT NOT NULL,
        season TEXT NOT NULL, fixture_id TEXT NOT NULL, kickoff_utc TEXT NOT NULL,
        home_team TEXT NOT NULL, away_team TEXT NOT NULL, collected_at TEXT NOT NULL,
        bookmaker TEXT NOT NULL, odds_json TEXT NOT NULL)''')
    conn.execute('''CREATE TABLE IF NOT EXISTS upcoming_fixtures (
        league TEXT NOT NULL, fixture_id TEXT NOT NULL, kickoff_utc TEXT NOT NULL,
        home_team TEXT NOT NULL, away_team TEXT NOT NULL, fetched_at TEXT NOT NULL,
        PRIMARY KEY (league, fixture_id))''')
    conn.execute('''CREATE TABLE IF NOT EXISTS fixture_odds_multi (
        fixture_id INTEGER NOT NULL, bookmaker TEXT NOT NULL, bookmaker_name TEXT,
        odds_json TEXT NOT NULL, fetched_at TEXT NOT NULL,
        PRIMARY KEY (fixture_id, bookmaker))''')


def _ensure_lineup_table(conn):
    conn.execute('''CREATE TABLE IF NOT EXISTS lineup_snapshots (
        id INTEGER PRIMARY KEY, source TEXT NOT NULL, league TEXT NOT NULL, season TEXT NOT NULL,
        fixture_id TEXT NOT NULL, kickoff_utc TEXT NOT NULL, collected_at TEXT NOT NULL,
        payload TEXT NOT NULL)''')


_PRESNAP_MULTI_SLUGS = frozenset({'bet365', 'crown', 'pinnacle'})
_PRESNAP_BOOKMAKERS_PARAM = 'bet365,crown,pinnacle'


def _extract_presnap_multi_rows(payload, fixture_id, captured_iso):
    """从同一次 5Dollar 赔率报文中顺手提取 Bet365/皇冠/平博，零额外请求落盘 fixture_odds_multi。"""
    try:
        fid_int = int(fixture_id)
    except (TypeError, ValueError):
        return []
    bms = (payload.get('data') or {}).get('bookmakers') or []
    rows = []
    for bm in bms:
        if not isinstance(bm, dict):
            continue
        slug = str(bm.get('slug') or bm.get('name') or '').strip().lower()
        if slug not in _PRESNAP_MULTI_SLUGS:
            continue
        bm_odds = bm.get('odds')
        if not isinstance(bm_odds, dict) or not bm_odds:
            continue
        rows.append((
            fid_int, slug, str(bm.get('name') or slug),
            json.dumps(bm_odds, ensure_ascii=False), captured_iso,
        ))
    return rows


def _fetch_odds_data(multi_out=None):
    """并发拉取未来赛程与 24 小时内的 Bet365 盘口（纯网络请求，主线程统一写库）。"""
    api_key = os.getenv('FIVEDOLLAR_API_KEY')
    min_interval = fivedollar_min_interval()
    tls = threading.local()

    def thread_client():
        if not hasattr(tls, 'client'):
            tls.client = Client(api_key, min_interval=min_interval, retry_429=True)
        return tls.client

    failures, upcoming_rows, snapshot_rows, candidates, ok_leagues = [], [], [], [], set()
    include_lock = threading.Lock()
    list_include = 'odds'
    odds_bookmakers = _PRESNAP_BOOKMAKERS_PARAM

    def fetch_league(item):
        nonlocal list_include
        league, league_id = item
        client = thread_client()
        l_upcoming, l_candidates = [], []
        try:
            for page in range(1, 16):
                params = dict(season=SEASON_5D, status='scheduled', order='asc', per_page=50, page=page)
                with include_lock:
                    use_include = list_include
                try:
                    result = (client.get(f'/leagues/{league_id}/fixtures', **params, include=use_include)
                              if use_include else client.get(f'/leagues/{league_id}/fixtures', **params))
                except APIError as exc:
                    if use_include == 'odds' and any(code in str(exc) for code in ('HTTP 400:', 'HTTP 403:', 'HTTP 422:')):
                        with include_lock:
                            if list_include == 'odds':
                                list_include = None
                                print('5Dollar scheduled 列表不支持 include=odds，降级为不带 include。', flush=True)
                        result = client.get(f'/leagues/{league_id}/fixtures', **params)
                    else:
                        raise
                listed_at = datetime.now(timezone.utc)
                for fixture in result.get('data') or []:
                    kickoff = datetime.fromisoformat(fixture['kickoff_utc'].replace('Z', '+00:00'))
                    current = datetime.now(timezone.utc)
                    # 赛程独立保存，不因盘口缺失而漏掉比赛；旧记录保留采集时间供核对。
                    l_upcoming.append((
                        league, str(fixture['id']), kickoff.isoformat(),
                        fixture['teams']['home']['name'], fixture['teams']['away']['name'],
                        current.isoformat(),
                    ))
                    if current < kickoff <= current + timedelta(hours=24):
                        l_candidates.append((league, fixture, listed_at))
                has_more = (result.get('pagination') or {}).get('has_more')
                if not has_more:
                    break
                if page == 15:
                    # 页数上限后仍有下一页时，本联赛结果不完整，不能据此清理旧赛程。
                    return league, l_upcoming, l_candidates, f'{league} 赛程超过 15 页，结果不完整'
            return league, l_upcoming, l_candidates, None
        except (APIError, ValueError, KeyError) as exc:
            return league, l_upcoming, l_candidates, f'{league} 赛程 {type(exc).__name__}'

    with ThreadPoolExecutor(max_workers=3) as pool:
        for league, l_upcoming, l_candidates, err in pool.map(fetch_league, LEAGUES.items()):
            upcoming_rows.extend(l_upcoming)
            candidates.extend(l_candidates)
            if err:
                failures.append(err)
            else:
                ok_leagues.add(league)

    def fetch_candidate_odds(item):
        nonlocal odds_bookmakers
        league, fixture, listed_at = item
        client = thread_client()
        try:
            kickoff = datetime.fromisoformat(fixture['kickoff_utc'].replace('Z', '+00:00'))
            payload = normalize_list_odds_payload(fixture)
            captured = listed_at
            is_batch = False
            if payload and str(get_nested(payload, 'data', 'fixture_id')) == str(fixture['id']) and captured < kickoff:
                is_batch = True
            else:
                if datetime.now(timezone.utc) >= kickoff:
                    return None, False, None
                with include_lock:
                    bm_param = odds_bookmakers
                try:
                    # 同一单场赔率请求附带三家公司（零额外额度）；Pro 套餐不支持多庄时自动降级为默认 Bet365。
                    payload = (client.get(f"/fixtures/{fixture['id']}/odds", bookmakers=bm_param)
                               if bm_param else client.get(f"/fixtures/{fixture['id']}/odds"))
                except APIError as exc:
                    if bm_param and any(code in str(exc) for code in ('HTTP 400:', 'HTTP 403:', 'HTTP 422:')):
                        with include_lock:
                            if odds_bookmakers:
                                odds_bookmakers = None
                                print('5Dollar 单场赔率不支持多庄 bookmakers 参数，自动降级为默认 Bet365。', flush=True)
                        payload = client.get(f"/fixtures/{fixture['id']}/odds")
                    else:
                        raise
                captured = datetime.now(timezone.utc)
            if captured >= kickoff:
                return None, not is_batch, None
            if str(get_nested(payload, 'data', 'fixture_id')) != str(fixture['id']):
                return None, not is_batch, f"{league} {fixture['id']} 赔率比赛 ID 不符"
            odds = odds_block(payload)
            if not odds:
                return None, not is_batch, None
            # 原始 opening/closing/inplay 均保留，采集时刻严格早于开球。
            captured_iso = captured.isoformat()
            row = (
                '5Dollar', league, SEASON_LABEL, str(fixture['id']), kickoff.isoformat(),
                fixture['teams']['home']['name'], fixture['teams']['away']['name'],
                captured_iso, 'Bet365', json.dumps(odds, ensure_ascii=False),
            )
            multi_items = _extract_presnap_multi_rows(payload, fixture['id'], captured_iso) if multi_out is not None else []
            return (row, multi_items), not is_batch, None
        except (APIError, ValueError, KeyError) as exc:
            return None, True, f"{league} {fixture.get('id')} {type(exc).__name__}"

    odds_batch_hits = odds_fallbacks = 0
    if candidates:
        with ThreadPoolExecutor(max_workers=3) as pool:
            for row, used_fallback, err in pool.map(fetch_candidate_odds, candidates):
                if used_fallback:
                    odds_fallbacks += 1
                else:
                    odds_batch_hits += 1
                if err:
                    failures.append(err)
                elif row is not None:
                    snap_row, multi_items = row
                    snapshot_rows.append(snap_row)
                    if multi_out is not None and multi_items:
                        multi_out.extend(multi_items)
    print(f'5Dollar 赛前赔率列表批量命中 {odds_batch_hits} 场、降级逐场 {odds_fallbacks} 场。', flush=True)
    return len(candidates), upcoming_rows, snapshot_rows, failures, ok_leagues


def _write_odds_data(conn, upcoming_rows, snapshot_rows, ok_leagues=None, multi_rows=None):
    _ensure_odds_tables(conn)
    with conn:
        # 仅在对应联赛完整拉取成功时，清理已取消或移出 scheduled 的旧赛程记录。
        for league in (ok_leagues or ()):
            kept_ids = [row[1] for row in upcoming_rows if row[0] == league]
            if kept_ids:
                placeholders = ','.join('?' for _ in kept_ids)
                conn.execute(
                    f'DELETE FROM upcoming_fixtures WHERE league=? AND fixture_id NOT IN ({placeholders})',
                    (league, *kept_ids),
                )
            else:
                conn.execute('DELETE FROM upcoming_fixtures WHERE league=?', (league,))
        if upcoming_rows:
            conn.executemany('INSERT OR REPLACE INTO upcoming_fixtures VALUES (?,?,?,?,?,?)', upcoming_rows)
        if snapshot_rows:
            conn.executemany('''INSERT INTO odds_snapshots
                (source,league,season,fixture_id,kickoff_utc,home_team,away_team,collected_at,bookmaker,odds_json)
                VALUES (?,?,?,?,?,?,?,?,?,?)''', snapshot_rows)
        if multi_rows:
            # 重试报文可能只带最新 closing；写入前保留已存市场中首次出现的 opening。
            multi_fixture_ids = sorted({row[0] for row in multi_rows})
            existing_rows = conn.execute(
                'SELECT fixture_id, bookmaker, odds_json FROM fixture_odds_multi WHERE fixture_id IN ('
                + ','.join('?' for _ in multi_fixture_ids) + ')',
                multi_fixture_ids,
            ).fetchall()
            existing_odds = {}
            for fixture_id, bookmaker, odds_json in existing_rows:
                try:
                    existing_odds[(fixture_id, bookmaker)] = json.loads(odds_json)
                except (TypeError, ValueError):
                    continue
            merged_rows = []
            for fixture_id, bookmaker, bookmaker_name, odds_json, fetched_at in multi_rows:
                new_odds = json.loads(odds_json)
                old_odds = existing_odds.get((fixture_id, bookmaker), {})
                if isinstance(old_odds, dict) and isinstance(new_odds, dict):
                    for market, old_quote in old_odds.items():
                        new_quote = new_odds.get(market)
                        if (isinstance(old_quote, dict) and isinstance(old_quote.get('opening'), dict)
                                and (not isinstance(new_quote, dict) or not isinstance(new_quote.get('opening'), dict))):
                            new_quote = dict(new_quote) if isinstance(new_quote, dict) else {}
                            new_quote['opening'] = old_quote['opening']
                            new_odds[market] = new_quote
                merged_rows.append((
                    fixture_id, bookmaker, bookmaker_name,
                    json.dumps(new_odds, ensure_ascii=False), fetched_at,
                ))
            conn.executemany(
                '''INSERT INTO fixture_odds_multi VALUES (?,?,?,?,?)
                   ON CONFLICT(fixture_id, bookmaker) DO UPDATE SET
                       bookmaker_name=COALESCE(NULLIF(excluded.bookmaker_name, ''), fixture_odds_multi.bookmaker_name),
                       odds_json=excluded.odds_json,
                       fetched_at=CASE WHEN fixture_odds_multi.fetched_at < excluded.fetched_at
                                       THEN fixture_odds_multi.fetched_at ELSE excluded.fetched_at END''',
                merged_rows,
            )


def _call_fetch_odds(multi_out):
    """兼容既有测试将 _fetch_odds_data 替换为无参 lambda 的场景。"""
    try:
        return _fetch_odds_data(multi_out=multi_out)
    except TypeError:
        return _fetch_odds_data()


_API_FOOTBALL_LEAGUES = {
    39: '英超', 140: '西甲', 135: '意甲', 78: '德甲', 61: '法甲',
    40: '英冠', 141: '西乙', 136: '意乙', 79: '德乙', 62: '法乙', 88: '荷甲', 94: '葡超',
}
_API_FOOTBALL_BIG5_IDS = frozenset({39, 140, 135, 78, 61})
_API_FOOTBALL_BASE = 'https://v3.football.api-sports.io'


def _api_referee(value):
    """提取 API-Football 主裁姓名。"""
    if isinstance(value, dict):
        return str(value.get('name') or value.get('full_name') or value.get('fullName') or '').strip()
    return str(value or '').strip()


def _load_known_api_football():
    """读取近 7 天已保存的 API-Football 主裁快照，减少重复落盘。"""
    try:
        from core.common import DB_PATH, open_readonly_db
        if not DB_PATH or not _Path(DB_PATH).is_file():
            return {}
        since = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat()
        with open_readonly_db(DB_PATH) as conn:
            rows = conn.execute(
                "SELECT fixture_id,payload FROM lineup_snapshots WHERE source='API-Football' AND collected_at>=? ORDER BY collected_at DESC",
                (since,),
            ).fetchall()
        result = {}
        for fid, raw in rows:
            try:
                result.setdefault(str(fid), json.loads(raw) if raw else {})
            except (TypeError, ValueError):
                continue
        return result
    except Exception:
        return {}


def _fetch_api_football_data(espn_rows=None, known_matches=None):
    """每天按 UTC 日期批量查 12 个联赛主裁，五大赛前 2 小时内按需补首发。"""
    key = os.getenv('API_FOOTBALL_KEY')
    if not key:
        return [], ['未配置 API_FOOTBALL_KEY，跳过 API-Football 备用源（5Dollar 与 ESPN 继续运行）。']
    now = datetime.now(timezone.utc)
    deadline = now + timedelta(hours=48)
    # 48 小时窗口可能跨两个 UTC 日期边界；逐日批量查询，最多三次即可完整覆盖。
    days = tuple(now.date() + timedelta(days=offset)
                 for offset in range((deadline.date() - now.date()).days + 1))
    known = known_matches if known_matches is not None else _load_known_api_football()
    espn_rows = espn_rows() if callable(espn_rows) else (espn_rows or [])
    warnings, rows, fixtures = [], [], []
    headers = {'x-apisports-key': key}
    for day in days:
        try:
            response = requests.get(f'{_API_FOOTBALL_BASE}/fixtures', headers=headers,
                                    params={'date': day.isoformat()}, timeout=(5, 15))
            response.raise_for_status()
            for item in response.json().get('response') or []:
                league_id = (item.get('league') or {}).get('id')
                league = _API_FOOTBALL_LEAGUES.get(league_id)
                fixture = item.get('fixture') or {}
                if not league or not fixture.get('date'):
                    continue
                kickoff = datetime.fromisoformat(fixture['date'].replace('Z', '+00:00'))
                if not now < kickoff <= deadline:
                    continue
                teams = item.get('teams') or {}
                fixtures.append((league_id, league, str(fixture.get('id') or ''), kickoff,
                                 str((teams.get('home') or {}).get('name') or ''),
                                 str((teams.get('away') or {}).get('name') or ''),
                                 _api_referee(fixture.get('referee'))))
        except Exception as exc:
            warnings.append(f'API-Football {day} 主裁批量查询失败（{type(exc).__name__}: {exc}）')

    def _norm_team_key(name, league_name):
        """统一映射为中文标准队名再小写比对，消除 Bayern Munich / Bayern München 等拼写漂移。"""
        text = str(name or '').strip()
        if not text:
            return ''
        return (translate_name(text, league=league_name) or text).strip().casefold()

    def has_espn_xi(league, kickoff, home, away):
        target_pair = (_norm_team_key(home, league), _norm_team_key(away, league))
        for row in espn_rows:
            try:
                payload = json.loads(row[6])
                row_kickoff = datetime.fromisoformat(str(row[4]).replace('Z', '+00:00'))
                names = tuple(_norm_team_key((payload.get(side + '_team') or {}).get('name'), league)
                              for side in ('home', 'away'))
                if (row[1] == league and abs((row_kickoff - kickoff).total_seconds()) <= 900
                        and names == target_pair
                        and all((payload.get(side) or {}).get('confirmed') is True
                                and len((payload.get(side) or {}).get('starters') or []) == 11
                                for side in ('home', 'away'))):
                    return True
            except (ValueError, TypeError, IndexError, KeyError):
                continue
        return False

    for league_id, league, fid, kickoff, home, away, referee in fixtures:
        if not fid or not home or not away:
            continue
        if datetime.now(timezone.utc) >= kickoff:
            continue
        old_referee = _api_referee((known.get(fid) or {}).get('referee'))
        old_payload = known.get(fid) or {}
        old_confirmed_xi = all(
            (old_payload.get(side) or {}).get('confirmed') is True
            and len((old_payload.get(side) or {}).get('starters') or []) == 11
            for side in ('home', 'away')
        )
        payload = {'match_id': fid, 'referee': referee or old_referee,
                   'home_team': {'name': home}, 'away_team': {'name': away}}
        espn_confirmed = has_espn_xi(league, kickoff, home, away)
        needs_lineup = (league_id in _API_FOOTBALL_BIG5_IDS
                        and kickoff - now <= timedelta(hours=2)
                        and not espn_confirmed and not old_confirmed_xi)
        if needs_lineup:
            try:
                response = requests.get(f'{_API_FOOTBALL_BASE}/fixtures/lineups', headers=headers,
                                        params={'fixture': fid}, timeout=(5, 15))
                response.raise_for_status()
                sides = {}
                home_key = _norm_team_key(home, league)
                away_key = _norm_team_key(away, league)
                for entry in response.json().get('response') or []:
                    team_key = _norm_team_key((entry.get('team') or {}).get('name'), league)
                    side = 'home' if team_key == home_key else 'away' if team_key == away_key else ''
                    starters = []
                    for node in entry.get('startXI') or []:
                        player = node.get('player') or {}
                        pid, name = player.get('id'), str(player.get('name') or '').strip()
                        if pid is not None and name:
                            starters.append({'player_id': str(pid), 'name': name,
                                'shirt_number': str(player.get('number') or ''),
                                'position_id': 11 if str(player.get('pos') or '').upper() == 'G' else 1})
                    if side and len(starters) == 11 and len({player['player_id'] for player in starters}) == 11:
                        sides[side] = {'confirmed': True, 'starters': starters}
                if len(sides) == 2:
                    payload.update(sides)
            except Exception as exc:
                warnings.append(f'API-Football {league} {home} vs {away} 首发查询失败（{type(exc).__name__}: {exc}）')
        # 仅当主裁未变更且无需补查首发时跳过重复落盘；若足协临场更换主裁则及时写入更新。
        if old_referee and (not referee or referee == old_referee) and not needs_lineup:
            continue
        if not payload['referee'] and 'home' not in payload:
            continue
        collected = datetime.now(timezone.utc)
        if collected < kickoff:
            rows.append(('API-Football', league, SEASON_LABEL, fid, kickoff.isoformat(),
                         collected.isoformat(), json.dumps(payload, ensure_ascii=False)))
    return rows, warnings


def _parse_espn_lineup_payload(event_id, home_team, away_team, summary):
    """将 ESPN summary 官方首发转为统一 payload；双方均满 11 名首发才返回。"""
    rosters = summary.get('rosters') or []
    if not rosters:
        return None
    sides = {}
    home_id, away_id = str(home_team.get('id') or ''), str(away_team.get('id') or '')
    for group in rosters:
        ha = str(group.get('homeAway') or '').lower()
        tid = str((group.get('team') or {}).get('id') or '')
        side = ha if ha in ('home', 'away') else ('home' if tid and tid == home_id else ('away' if tid and tid == away_id else ''))
        if not side or (tid and tid != (home_id if side == 'home' else away_id)):
            continue
        starters = []
        for player in group.get('roster') or []:
            if player.get('starter') is not True:
                continue
            athlete = player.get('athlete') or {}
            pos_abbr = str((player.get('position') or {}).get('abbreviation') or '').upper()
            is_gk = (pos_abbr == 'G') or (str(player.get('formationPlace') or '').strip() == '1')
            starters.append({
                'player_id': str(athlete.get('id') or '').strip(),
                'name': str(athlete.get('displayName') or '').strip(),
                'shirt_number': str(player.get('jersey') or '').strip(),
                'position_id': 11 if is_gk else 1,
            })
        # 只有 11 个不同的有效 ESPN 球员 ID 才能作为官方名单进入临场推理。
        player_ids = {player['player_id'] for player in starters}
        if len(starters) == len(player_ids) == 11 and '' not in player_ids:
            sides[side] = {
                'formation': str(group.get('formation') or '').strip(),
                'confirmed': True,
                'starters': starters,
            }
    if 'home' not in sides or 'away' not in sides:
        return None
    # 同步提取 ESPN gameInfo.officials 中的主裁姓名，供线上 7 项裁判特征复用。
    referee = ''
    for off in ((summary.get('gameInfo') or {}).get('officials') or []):
        if isinstance(off, dict):
            name = str(off.get('fullName') or off.get('displayName') or '').strip()
            if name:
                referee = name
                break
    return {
        'match_id': str(event_id),
        'referee': referee,
        'home_team': {'id': home_id, 'name': str(home_team.get('name') or '').strip()},
        'away_team': {'id': away_id, 'name': str(away_team.get('name') or '').strip()},
        'home': sides['home'],
        'away': sides['away'],
    }


def _fetch_espn_lineups_data():
    """抓取赛前 2 小时内五大联赛 ESPN 官方 11 人首发（免费公开接口，异常只告警不阻塞主流程）。"""
    rows, warnings = [], []
    now = datetime.now(timezone.utc)
    deadline = now + timedelta(hours=2)
    # ESPN scoreboard 的 dates 只传单日，跨 UTC 零点才请求第二天。
    dates = tuple(dict.fromkeys(day.strftime('%Y%m%d') for day in (now, deadline)))
    def getter(url, *, params, start=None):
        # 仅重试瞬时网络故障和 5xx。缩短补抓超时，避免单场拖住整波临场。
        for attempt in range(3):
            try:
                resp = thread_session_get(url, requests_mod=requests, params=params,
                                          timeout=(5, 12) if not attempt else (3, 5))
                resp.raise_for_status()
                return resp
            except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as exc:
                if isinstance(exc, requests.HTTPError) and (
                    exc.response is None or not 500 <= exc.response.status_code < 600
                ):
                    raise
                if attempt == 2 or (start and datetime.now(timezone.utc) >= start):
                    raise

    def failure_reason(exc):
        if isinstance(exc, requests.HTTPError) and exc.response is not None:
            return f'HTTP {exc.response.status_code}'
        return type(exc).__name__

    def fetch_league_events(item):
        league, slug = item
        jobs, errors = [], []
        for day in dates:
            try:
                resp = getter(f'{ESPN_BASE}{slug}/scoreboard', params={'dates': day})
                events = resp.json().get('events') or []
            except Exception as exc:
                errors.append(f'ESPN {league} scoreboard {day} 失败({failure_reason(exc)})')
                continue
            for event in events:
                try:
                    start = datetime.fromisoformat(str(event['date']).replace('Z', '+00:00'))
                    if not (now < start <= deadline):
                        continue
                    comp = (event.get('competitions') or [{}])[0]
                    teams = {}
                    for c in comp.get('competitors') or []:
                        ha = str(c.get('homeAway') or '').lower()
                        t = c.get('team') or {}
                        if ha in ('home', 'away'):
                            teams[ha] = {'id': str(t.get('id') or ''), 'name': str(t.get('displayName') or t.get('name') or '')}
                    if event['id'] and 'home' in teams and 'away' in teams:
                        jobs.append((league, slug, str(event['id']), start, teams['home'], teams['away']))
                except (ValueError, KeyError, TypeError):
                    continue
        return jobs, errors

    summary_jobs = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        for jobs, errors in pool.map(fetch_league_events, ESPN_LEAGUES.items()):
            warnings.extend(errors)
            for job in jobs:
                summary_jobs.setdefault(job[2], job)

    def fetch_summary(job):
        league, slug, event_id, start, home_team, away_team = job
        try:
            if datetime.now(timezone.utc) >= start:
                return None, None
            resp = getter(f'{ESPN_BASE}{slug}/summary', params={'event': event_id}, start=start)
            captured = datetime.now(timezone.utc)
            if captured >= start:
                return None, None
            payload = _parse_espn_lineup_payload(event_id, home_team, away_team, resp.json())
            if payload is None:
                return None, None
            return (
                'ESPN', league, SEASON_LABEL, event_id, start.isoformat(),
                captured.isoformat(), json.dumps(payload, ensure_ascii=False),
            ), None
        except Exception as exc:
            teams = f"{home_team['name']} vs {away_team['name']}"
            return None, f'ESPN {league} {event_id} summary 失败({failure_reason(exc)}) {teams}'

    if summary_jobs:
        with ThreadPoolExecutor(max_workers=5) as pool:
            for row, warn in pool.map(fetch_summary, summary_jobs.values()):
                if warn:
                    warnings.append(warn)
                elif row is not None:
                    rows.append(row)
    return rows, warnings


def _write_lineups_data(conn, lineup_rows):
    _ensure_lineup_table(conn)
    if lineup_rows:
        with conn:
            conn.executemany('''INSERT INTO lineup_snapshots
                (source,league,season,fixture_id,kickoff_utc,collected_at,payload)
                VALUES (?,?,?,?,?,?,?)''', lineup_rows)


def main():
    load_keys()
    # API-Football 密钥单独从 .env 读取，避免扩大公共密钥白名单。
    load_env_vars(('API_FOOTBALL_KEY',), skip_empty=True)
    multi_rows = []
    # 赔率与 ESPN 并行执行；API-Football 等 ESPN 结果返回后再按缺口补查。
    with ThreadPoolExecutor(max_workers=3) as pool:
        odds_fut = pool.submit(_call_fetch_odds, multi_rows)
        espn_fut = pool.submit(_fetch_espn_lineups_data)
        cand_count, upcoming_rows, snapshot_rows, odds_failures, ok_leagues = odds_fut.result()
        espn_rows, espn_warnings = espn_fut.result()
    lineup_rows, lineup_warnings = _fetch_api_football_data(espn_rows=espn_rows)
    with connect() as conn:
        _write_odds_data(conn, upcoming_rows, snapshot_rows, ok_leagues=ok_leagues, multi_rows=multi_rows)
        _write_lineups_data(conn, lineup_rows + espn_rows)
    print(f'赛前 24 小时内 {cand_count} 场，保存 {len(snapshot_rows)} 份赔率快照（多庄 {len(multi_rows)} 条）。', flush=True)
    print(f'保存赛前阵容快照 API-Football {len(lineup_rows)} 份、ESPN 官方首发 {len(espn_rows)} 份。', flush=True)
    for warn in espn_warnings:
        print('ESPN 首发告警（不影响主流程）', warn)
    # 临场父进程提供本波独立临时路径，避免前一波的异常混入邮件。
    if len(_sys.argv) == 3 and _sys.argv[1] == '--espn-status':
        _Path(_sys.argv[2]).write_text(json.dumps({'warnings': espn_warnings + lineup_warnings}, ensure_ascii=False), encoding='utf-8')
    failures = odds_failures
    for warning in lineup_warnings:
        print('API-Football 赛前告警（不影响主流程）', warning, flush=True)
    for failure in failures:
        # 调度器用 stderr 附上失败原因，普通采集进度仍走 stdout。
        print('采集失败', failure, file=_sys.stderr, flush=True)
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
