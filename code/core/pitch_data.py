"""将 PitchAPI 球队统计补到五大联赛现有比赛。"""
import sys as _sys
from pathlib import Path as _Path
_CODE_DIR = str(_Path(__file__).resolve().parents[1])
if _CODE_DIR not in _sys.path:
    _sys.path.insert(0, _CODE_DIR)

import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import requests

from core.common import SEASON_PITCH, thread_session_get
from core.team_lookup import load_team_names, resolve_team

PITCH_BASE = 'https://api.pitchapi.dev/v1'
LEAGUES = {'英超': 'l_4WFCIZ', '西甲': 'l_0ErfuF', '意甲': 'l_0ALvwF',
           '德甲': 'l_1Isor4', '法甲': 'l_3FJFUl'}


def pitch_get(path, key, params=None, timeout=(5, 15), getter=None):
    """统一请求 PitchAPI，内置超时、线程本地 Session 长连接与 429/5xx 重试，返回 (payload, error)。"""
    call = getter or (lambda url, **kw: thread_session_get(url, requests_mod=requests, **kw))
    error = '未知错误'
    for attempt in range(3):
        try:
            response = call(PITCH_BASE + path, headers={'X-API-KEY': key}, params=params, timeout=timeout)
            if response.ok:
                payload = response.json()
                if isinstance(payload.get('data'), dict):
                    return payload, None
                return None, '响应缺少 data'
            error = f'HTTP {response.status_code}'
            if response.status_code < 500 and response.status_code != 429:
                return None, error
            if response.status_code == 429 and attempt < 2:
                retry_after = response.headers.get('Retry-After', '')
                delay = float(retry_after) if str(retry_after).replace('.', '', 1).isdigit() else (attempt + 2) * 2.0
                time.sleep(max(1.0, min(delay, 30.0)))
                continue
        except (requests.RequestException, ValueError) as exc:
            error = type(exc).__name__
        if attempt < 2:
            time.sleep(attempt + 1)
    return None, error
ADVANCED = {
    'PPDA': ('defending', 'ppda'), '前场夺回球权': ('defending', 'high_turnovers'),
    '推进传球': ('passing', 'progressive_passes'), '传入禁区': ('passing', 'passes_into_box'),
    '关键传球': ('passing', 'key_passes'), '进入禁区': ('territory', 'box_entries'),
}
STATS = {'重大机会': 'big_chance', '错失重大机会': 'big_chance_missed_title',
         '非点球xG': 'expected_goals_non_penalty'}
PERIODS = {'All': '', 'FirstHalf': '上半场', 'SecondHalf': '下半场'}
FIELDS = [*ADVANCED, *(prefix + name for name in STATS for prefix in PERIODS.values())]
TEAM_SIDES = (('home', '主队'), ('away', '客队'))


def pitch_links(rows, league, fixtures):
    # 仅用同联赛、同开球时间及主客比分一致的唯一候选建立球队映射。
    def match_key(when, home, away):
        return datetime.fromisoformat(when.replace('Z', '+00:00')), str(home), str(away)

    index, by_score = defaultdict(list), defaultdict(list)
    team_names = load_team_names()
    for fixture in fixtures:
        if fixture.get('status') == 'finished' and fixture.get('time_utc'):
            when, home, away = match_key(fixture['time_utc'], fixture['score_home'], fixture['score_away'])
            index[(when, home, away)].append(fixture)
            by_score[(home, away)].append((when, fixture))
    votes, reverse = defaultdict(set), defaultdict(set)
    candidates = []
    for row in rows:
        if row['联赛'] != league:
            continue
        options = index[match_key(row['开赛UTC'], row['主队全场进球'], row['客队全场进球'])]
        candidates.append((row, options))
        if len(options) == 1:
            for side, label in TEAM_SIDES:
                team_id = options[0][side + '_team']['id']
                votes[row[label]].add(team_id)
                reverse[team_id].add(row[label])
    links = {}
    for row, options in candidates:
        def same_teams(match):
            return all(votes[row[label]] == {match[side + '_team']['id']}
                       and reverse[match[side + '_team']['id']] == {row[label]} for side, label in TEAM_SIDES)

        fits = [m for m in options if same_teams(m)]
        if not fits:
            # 已确认对照仅辅助球队身份判断，比赛仍需核对时间和主客比分。
            identifiers = [resolve_team(team_names, league, row[label]) for _, label in TEAM_SIDES]
            if all(identifiers):
                fits = [m for m in options if all(
                    team_id == 'PITCH-' + str(m[side + '_team']['id'])
                    for (side, _), team_id in zip(TEAM_SIDES, identifiers))]
        if not fits:
            # 球队已唯一映射时，允许同比分场次的记录开球时间相差 5 分钟。
            when, home, away = match_key(row['开赛UTC'], row['主队全场进球'], row['客队全场进球'])
            fits = [m for start, m in by_score[(home, away)]
                    if abs((start - when).total_seconds()) <= 300 and same_teams(m)]
        if len(fits) == 1:
            links[row['比赛ID']] = fits[0]
    uses = Counter(match['id'] for match in links.values())
    return {match_id: match for match_id, match in links.items() if uses[match['id']] == 1}


def fetch_pitch(conn, rows, key):
    conn.execute('''CREATE TABLE IF NOT EXISTS pitch_raw (
        match_id TEXT NOT NULL, pitch_id TEXT NOT NULL, kind TEXT NOT NULL,
        payload TEXT NOT NULL, fetched_at TEXT NOT NULL, PRIMARY KEY (match_id, kind)
    )''')
    if not key:
        return

    def read(path, **params):
        return pitch_get(path, key, params=params or None, timeout=(5, 12))

    def league_matches(league):
        return read(f'/leagues/{LEAGUES[league]}/matches', season=SEASON_PITCH)

    cached = {(match_id, pitch_id, kind) for match_id, pitch_id, kind
              in conn.execute('SELECT match_id,pitch_id,kind FROM pitch_raw')}
    cached_kinds = {(match_id, kind) for match_id, _, kind in cached}
    pending = [row for row in rows if any((row['比赛ID'], kind) not in cached_kinds
                                          for kind in ('advanced', 'stats'))]
    leagues = sorted({row['联赛'] for row in pending})
    jobs, matched = [], 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for league, (payload, error) in zip(leagues, pool.map(league_matches, leagues)):
            if error:
                print(f'PitchAPI {league}赛程查询失败（{error}），导出使用已有缓存。')
                continue
            links = pitch_links(rows, league, payload['data'].get('matches', []))
            for row in pending:
                match = links.get(row['比赛ID'])
                if row['联赛'] != league or match is None:
                    continue
                matched += 1
                for kind in ('advanced', 'stats'):
                    if (row['比赛ID'], match['id'], kind) not in cached:
                        jobs.append((row['比赛ID'], match, kind))

        def fetch(job):
            match_id, match, kind = job
            pitch_id = match['id']
            payload, error = read(f'/matches/{pitch_id}/{kind}')
            if payload:
                data = payload['data']
                team_ids = [match[side + '_team']['id'] for side, _ in TEAM_SIDES]
                if kind == 'advanced':
                    response_ids = [t.get('team', {}).get('id') for t in data.get('teams', [])]
                    complete = sorted(str(i) for i in response_ids) == sorted(team_ids)
                else:
                    response_ids = [data.get(side + '_team', {}).get('id') for side, _ in TEAM_SIDES]
                    complete = response_ids == team_ids and any(p.get('period') == 'All' and p.get('groups')
                                                                for p in data.get('periods', []))
                if data.get('match_id') != pitch_id or not complete:
                    return match_id, pitch_id, kind, None, '比赛、主客队或统计未确认'
                # 保留原始响应。另存主队 ID，解析进阶统计时按 ID 找主客。
                return match_id, pitch_id, kind, {'home_id': team_ids[0], 'raw': payload}, None
            return match_id, pitch_id, kind, None, error

        failures, saved = defaultdict(int), 0
        for match_id, pitch_id, kind, payload, error in pool.map(fetch, jobs):
            if error:
                failures[error] += 1
                continue
            with conn:
                conn.execute('INSERT OR REPLACE INTO pitch_raw VALUES (?,?,?,?,?)',
                             (match_id, pitch_id, kind, json.dumps(payload, ensure_ascii=False),
                              datetime.now(timezone.utc).isoformat()))
            saved += 1
    print(f'PitchAPI {len(pending)} 场待补、匹配 {matched} 场，新缓存 {saved}/{len(jobs)} 份，失败 {dict(failures)}。')


def fetch_referees(conn, rows, key):
    # 复用已核对的 PitchAPI 比赛关联，获取可统一使用的裁判来源。
    if not key:
        return
    cached = {match_id for match_id, in conn.execute("SELECT match_id FROM pitch_raw WHERE kind='fixture'")}
    missing = {row['比赛ID']: row for row in rows if row['比赛ID'] not in cached}
    jobs = []
    for match_id, pitch_id, raw in conn.execute("SELECT match_id,pitch_id,payload FROM pitch_raw WHERE kind='advanced'"):
        if match_id in missing:
            entry = json.loads(raw)
            teams = {team['team']['id'] for team in entry['raw']['data']['teams']}
            jobs.append((match_id, pitch_id, entry['home_id'], teams))

    def fetch(job):
        match_id, pitch_id, home_id, teams = job
        payload, _ = pitch_get(f'/matches/{pitch_id}', key, timeout=(5, 12))
        if payload:
            data = payload.get('data') or {}
            ids = {data.get('home_team', {}).get('id'), data.get('away_team', {}).get('id')}
            if data.get('id') == pitch_id and data.get('home_team', {}).get('id') == home_id and ids == teams and data.get('referee'):
                return match_id, pitch_id, payload
        return match_id, pitch_id, None

    saved = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for match_id, pitch_id, payload in pool.map(fetch, jobs):
            if payload:
                with conn:
                    conn.execute('INSERT OR REPLACE INTO pitch_raw VALUES (?,?,?,?,?)',
                                 (match_id, pitch_id, 'fixture', json.dumps({'raw': payload}, ensure_ascii=False),
                                  datetime.now(timezone.utc).isoformat()))
                saved += 1
    print(f'裁判待补 {len(missing)} 场，已有比赛关联 {len(jobs)} 场，新缓存 {saved} 场。')


def add_pitch(conn, rows):
    by_id = {row['比赛ID']: row for row in rows}
    referee_conflicts = 0
    for row in rows:
        row.update({side + field: None for _, side in TEAM_SIDES for field in FIELDS})
    for match_id, kind, raw in conn.execute('SELECT match_id,kind,payload FROM pitch_raw'):
        row = by_id.get(match_id)
        if row is None:
            continue
        entry = json.loads(raw)
        data = entry['raw']['data']
        if kind == 'fixture':
            # PitchAPI 优先，缺失时保留 ESPN；来源差异不丢弃原始记录。
            referee = data.get('referee')
            if referee and row.get('裁判') and referee.casefold() != row['裁判'].casefold():
                referee_conflicts += 1
            row['裁判'] = referee or row.get('裁判')
        elif kind == 'advanced':
            for team in data['teams']:
                side = '主队' if team['team']['id'] == entry['home_id'] else '客队'
                for field, (group, key) in ADVANCED.items():
                    row[side + field] = (team.get(group) or {}).get(key)
        else:
            for period in data['periods']:
                prefix = PERIODS.get(period['period'])
                if prefix is None:
                    continue
                items = {item['key']: item for group in period['groups'] for item in group['items']}
                for side, label in TEAM_SIDES:
                    for field, key in STATS.items():
                        row[label + prefix + field] = items.get(key, {}).get(side)
    coverage = {field: sum(all(row[side + field] not in (None, '') for _, side in TEAM_SIDES) for row in rows)
                for field in FIELDS}
    print(f'PitchAPI 字段覆盖（双方都有值的场数 / {len(rows)}）：{coverage}')
    print(f'PitchAPI 与 ESPN 裁判姓名不同：{referee_conflicts} 场。')
