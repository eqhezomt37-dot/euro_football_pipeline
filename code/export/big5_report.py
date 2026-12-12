"""从本地 SQLite 原始响应生成五大联赛三张主表。"""
import sys as _sys
from pathlib import Path as _Path
_CODE_DIR = str(_Path(__file__).resolve().parents[1])
if _CODE_DIR not in _sys.path:
    _sys.path.insert(0, _CODE_DIR)

import datetime as dt
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from core.common import APIError, SEASON_5D, SEASON_LABEL, connect, get_nested, load_keys, write_csv
from core.pitch_data import add_pitch, fetch_pitch, fetch_referees
from core.settlement import market_row
from core.team_lookup import load_team_names, resolve_team


PLAYER_STATS = {
    'appearances': '出场', 'foulsCommitted': '犯规', 'foulsSuffered': '被犯规',
    'ownGoals': '乌龙球', 'redCards': '红牌', 'subIns': '替补出场', 'yellowCards': '黄牌',
    'goalsConceded': '失球', 'saves': '扑救', 'shotsFaced': '面对射门',
    'goalAssists': '助攻', 'shotsOnTarget': '射正', 'totalGoals': '进球',
    'totalShots': '射门', 'offsides': '越位',
}

TEAM_STATS = {
    'foulsCommitted': '犯规', 'yellowCards': '黄牌', 'redCards': '红牌', 'offsides': '越位',
    'wonCorners': '角球', 'saves': '扑救', 'possessionPct': '控球率', 'totalShots': '射门',
    'shotsOnTarget': '射正', 'penaltyKickGoals': '点球进球', 'penaltyKickShots': '点球射门',
    'accuratePasses': '成功传球', 'totalPasses': '传球', 'accurateCrosses': '成功传中',
    'totalCrosses': '传中', 'totalLongBalls': '长传', 'accurateLongBalls': '成功长传',
    'blockedShots': '封堵射门', 'effectiveTackles': '成功抢断', 'totalTackles': '抢断',
    'interceptions': '拦截', 'effectiveClearance': '有效解围', 'totalClearance': '解围',
    'shotPct': '射正率', 'passPct': '传球成功率', 'crossPct': '传中成功率',
    'longballPct': '长传成功率', 'tacklePct': '抢断成功率',
}

POSITIONS = {
    'SUB': '替补', 'G': '门将', 'CD-L': '左中后卫', 'CD-R': '右中后卫', 'CD': '中后卫',
    'LM': '左中场', 'RM': '右中场', 'F': '前锋', 'LB': '左后卫', 'RB': '右后卫',
    'AM': '前腰', 'CM-L': '左中前卫', 'CM-R': '右中前卫', 'CM': '中前卫',
    'AM-L': '左前腰', 'AM-R': '右前腰', 'CF-L': '左中锋', 'CF-R': '右中锋',
    'LF': '左前锋', 'RF': '右前锋', 'DM': '后腰', 'SW': '清道夫', 'RCF': '后撤中锋',
}


def parse_kickoff(value):
    return dt.datetime.fromisoformat(value.replace('Z', '+00:00'))


def espn_teams(event):
    return {x['homeAway']: x for x in event['competitions'][0]['competitors']}


def build_team_map(api, espn):
    """用唯一开赛时间与比分投票建立 ESPN -> 5Dollar 球队映射。"""
    api_index = defaultdict(list)
    for league, match in api:
        goals = match.get('goals') or {}
        api_index[(league, parse_kickoff(match['kickoff_utc']), str(goals.get('home')), str(goals.get('away')))].append(match)

    # 唯一比赛作为证据；名称偶尔中英切换时采用多数值，平票仍停止导出。
    team_votes = defaultdict(Counter)
    team_id_votes = defaultdict(Counter)
    for league, data in espn:
        event = data['event']
        teams = espn_teams(event)
        key = (league, parse_kickoff(event['date']), teams['home']['score'], teams['away']['score'])
        candidates = api_index[key]
        if len(candidates) == 1:
            for side in ('home', 'away'):
                team_votes[(league, teams[side]['id'])][candidates[0]['teams'][side]['name']] += 1
                team_id_votes[(league, teams[side]['id'])][candidates[0]['teams'][side]['id']] += 1

    team_names, team_ids = {}, {}
    name_conflicts = 0
    for key, votes in team_votes.items():
        highest = max(votes.values())
        winners = [name for name, count in votes.items() if count == highest]
        if len(winners) != 1:
            raise APIError(f'5Dollar 和 ESPN 的球队名称映射无法唯一确认: {key} {dict(votes)}')
        team_names[key] = winners[0]
        id_votes = team_id_votes[key]
        highest_id = max(id_votes.values())
        id_winners = [team_id for team_id, count in id_votes.items() if count == highest_id]
        if len(id_winners) == 1:
            team_ids[key] = id_winners[0]
        name_conflicts += len(votes) > 1
    if name_conflicts:
        print(f'5Dollar 球队名称有 {name_conflicts} 组跨语言写法，已按唯一多数值统一。')
    return team_names, team_ids, team_votes


def build_match_row(base, fixture, summary, teams):
    """汇总单场 5Dollar 与 ESPN 统计、差异列及角球/罚牌事件核对。"""
    game_info = summary.get('gameInfo') or {}
    formations = {group.get('team', {}).get('id'): group.get('formation')
                  for group in summary.get('rosters', [])}
    referee = next((o.get('displayName') or o.get('fullName') for o in game_info.get('officials', [])
                    if get_nested(o, 'position', 'name') == 'Referee'), None)
    match = {**base, '轮次': fixture.get('round'),
             '场地': (game_info.get('venue') or {}).get('fullName'), '裁判': referee,
             # CSV 中使用短横线字符区分阵型文本与 Excel 日期。
             '主队阵型': (formations.get(teams['home']['id']) or '').replace('-', '–'),
             '客队阵型': (formations.get(teams['away']['id']) or '').replace('-', '–')}
    differences = []
    espn_stats = {t['homeAway']: {s['name']: s.get('displayValue') for s in t.get('statistics', [])}
                  for t in summary.get('boxscore', {}).get('teams', [])}
    for side, label in (('home', '主队'), ('away', '客队')):
        other = 'half_' + side
        stats = espn_stats.get(side, {})
        for title, source, key in (
            ('全场进球', 'goals', side), ('半场进球', 'goals', other),
            ('全场角球', 'corners', side), ('半场角球', 'corners', other),
        ):
            match[label + title] = get_nested(fixture, source, key)
        for kind in ('进球', '角球'):
            full, half = match[label + '全场' + kind], match[label + '半场' + kind]
            match[label + '下半场' + kind] = full - half if None not in (full, half) and full >= half else None
        for color, cn in (('yellow', '黄牌'), ('red', '红牌')):
            match[label + cn] = get_nested(fixture, 'cards', side, color)
        for field, cn in TEAM_STATS.items():
            if field not in ('yellowCards', 'redCards', 'wonCorners'):
                match[label + cn] = stats.get(field)
        # ESPN 的比例只给一位小数，用原始次数计算百分比，避免误读精度。
        for cn, numerator, denominator in (
            ('射正率', 'shotsOnTarget', 'totalShots'), ('传球成功率', 'accuratePasses', 'totalPasses'),
            ('传中成功率', 'accurateCrosses', 'totalCrosses'), ('长传成功率', 'accurateLongBalls', 'totalLongBalls'),
            ('抢断成功率', 'effectiveTackles', 'totalTackles'),
        ):
            a, b = stats.get(numerator), stats.get(denominator)
            match[label + cn] = round(float(a) / float(b) * 100, 2) if a not in (None, '') and b not in (None, '') and float(b) else None
        for field, cn in (('attacks', '进攻'), ('dangerous_attacks', '危险进攻'), ('shots_off_target', '射偏')):
            match[label + cn] = get_nested(fixture, 'statistics', field, side)
        for field, cn in (('attacks', '上半场进攻'), ('dangerous_attacks', '上半场危险进攻'),
                          ('shots_on_target', '上半场射正'), ('shots_off_target', '上半场射偏'),
                          ('possession', '上半场控球率')):
            match[label + cn] = get_nested(fixture, 'statistics', 'first_half', field, side)
        for cn, espn_field, value in (('角球', 'wonCorners', get_nested(fixture, 'corners', side)),
                                      ('黄牌', 'yellowCards', get_nested(fixture, 'cards', side, 'yellow')),
                                      ('红牌', 'redCards', get_nested(fixture, 'cards', side, 'red'))):
            alternate = stats.get(espn_field)
            if value is not None and alternate not in (None, '') and str(value) != str(alternate):
                differences.append(f'{label}{cn} {value}/{alternate}')
        goals = get_nested(fixture, 'goals', side)
        if goals is not None and str(goals) != str(teams[side].get('score')):
            differences.append(f"{label}进球 {goals}/{teams[side].get('score')}")
    match['统计差异（5Dollar/ESPN）'] = '；'.join(differences)

    # 保留来源的时间和累计编号；缺少事件字段与空列表分别表示未知和无事件。
    events = fixture.get('events')
    for title, types in (('角球', {'corner': '角球'}),
                         ('罚牌', {'yellow_card': '黄牌', 'red_card': '红牌'})):
        selected = [e for e in events if e.get('type') in types] if isinstance(events, list) else None
        match[title + '事件JSON'] = (json.dumps([
            {'时间分钟': e.get('minute'), '主客': {'home': '主队', 'away': '客队'}.get(e.get('team')),
             '类型': types[e['type']], '累计编号': e.get('count')} for e in selected
        ], ensure_ascii=False, separators=(',', ':')) if selected is not None else None)
        checks = []
        for side, cn in (('home', '主队'), ('away', '客队')):
            for kind, name in types.items():
                total = (get_nested(fixture, 'corners', side) if kind == 'corner'
                         else get_nested(fixture, 'cards', side, 'yellow' if kind == 'yellow_card' else 'red'))
                if selected is None or total is None:
                    checks.append(f'{cn}{name}缺少数据')
                else:
                    count = sum(e.get('type') == kind and e.get('team') == side for e in selected)
                    if count != total:
                        checks.append(f'{cn}{name}事件{count}/汇总{total}')
        if selected is not None and any(e.get('team') not in ('home', 'away') for e in selected):
            checks.append('存在球队方向未知的事件')
        match[title + '事件核对'] = '；'.join(checks) if checks else '一致'
    return match


def build_player_rows(base, league, names, event_id, summary, teams):
    """解析单场 ESPN 阵容与换人事件，返回球员明细行列表。"""
    substitutions = {}
    for change in summary.get('keyEvents', []):
        if get_nested(change, 'type', 'type') != 'substitution':
            continue
        participants = change.get('participants') or []
        if len(participants) < 2:
            continue
        incoming, outgoing = (p.get('athlete') or {} for p in participants[:2])
        team_id = get_nested(change, 'team', 'id')
        minute = get_nested(change, 'clock', 'displayValue')
        substitutions[(team_id, incoming.get('id'), '入')] = (minute, outgoing.get('displayName'))
        substitutions[(team_id, outgoing.get('id'), '出')] = (minute, incoming.get('displayName'))

    rows = []
    for group in summary.get('rosters', []):
        team_id = group.get('team', {}).get('id')
        side = next((s for s in ('home', 'away') if teams[s]['id'] == team_id), None)
        if side is None:
            raise APIError(f"ESPN 比赛 {event_id} 的球员球队无法匹配。")
        for player in group.get('roster', []):
            athlete, position = player.get('athlete') or {}, player.get('position') or {}
            sub_in = substitutions.get((team_id, athlete.get('id'), '入'), (None, None))
            sub_out = substitutions.get((team_id, athlete.get('id'), '出'), (None, None))
            row = {'比赛ID': base['比赛ID'], '联赛': league, '赛季': base['赛季'],
                   '开赛UTC': base['开赛UTC'], '球队': names[0 if side == 'home' else 1],
                   '主客场': '主场' if side == 'home' else '客场', '球员ID': athlete.get('id'),
                   '球员原名': athlete.get('displayName'), '球衣号': player.get('jersey'),
                   '是否首发': player.get('starter'), '是否换入': player.get('subbedIn'),
                   '是否换下': player.get('subbedOut'),
                   '位置': POSITIONS.get(position.get('abbreviation'), position.get('abbreviation')),
                   '阵型位置': player.get('formationPlace'), '换入时间': sub_in[0], '换下球员': sub_in[1],
                   '换下时间': sub_out[0], '换入球员': sub_out[1]}
            stats = {s['name']: s.get('value', s.get('displayValue')) for s in player.get('stats', [])}
            row.update({cn: stats.get(field) for field, cn in PLAYER_STATS.items()})
            rows.append(row)
    return rows


def big5_rows(conn):
    """关联本赛季 ESPN 与 5Dollar 原始响应，生成盘口、比赛与球员三张表行数据。"""
    raw = conn.execute('SELECT source,league,payload FROM source_raw WHERE season=?', (SEASON_5D,)).fetchall()
    api = [(r['league'], json.loads(r['payload'])['data']) for r in raw if r['source'] == '5Dollar']
    espn = [(r['league'], json.loads(r['payload'])) for r in raw if r['source'] == 'ESPN']
    if not api or not espn:
        raise APIError('数据库中缺少 5Dollar 或 ESPN 的五大联赛原始数据。')

    team_names, team_ids, team_votes = build_team_map(api, espn)
    market_rows, match_rows, player_rows = [], [], []
    used_api = set()
    team_registry = load_team_names()
    # 预解析开球时间并按 (联赛, 主队ID/队名) 建索引，把 O(N^2) 全季嵌套扫描降为 O(N)。
    api_by_home_id = defaultdict(list)
    api_by_home_name = defaultdict(list)
    for idx, (lg, m) in enumerate(api):
        entry = (idx, m, parse_kickoff(m['kickoff_utc']))
        api_by_home_id[(lg, m['teams']['home']['id'])].append(entry)
        api_by_home_name[(lg, m['teams']['home']['name'])].append(entry)

    for league, data in sorted(espn, key=lambda x: (x[1]['event']['date'], x[1]['event']['id'])):
        event, summary = data['event'], data['summary']
        teams = espn_teams(event)
        names = [team_names.get((league, teams[side]['id'])) for side in ('home', 'away')]
        if not all(names):
            raise APIError(f"{league} ESPN 比赛 {event['id']} 的球队未能唯一映射。")
        aliases = [set(team_votes[(league, teams[side]['id'])]) for side in ('home', 'away')]
        home_tid = team_ids.get((league, teams['home']['id']))
        away_tid = team_ids.get((league, teams['away']['id']))
        event_dt = parse_kickoff(event['date'])
        pool_map = {}
        if home_tid is not None:
            for item in api_by_home_id.get((league, home_tid), ()):
                pool_map[item[0]] = item
        for alias in aliases[0]:
            for item in api_by_home_name.get((league, alias), ()):
                pool_map[item[0]] = item
        candidates = [
            m for _, m, m_dt in pool_map.values()
            if (away_tid == m['teams']['away']['id'] or m['teams']['away']['name'] in aliases[1])
            and abs((m_dt - event_dt).total_seconds()) < 86400
        ]
        # 一场存在两个来源 ID，只有唯一准确开赛时间和比分均一致时才合并，并保留两个 ID。
        if len(candidates) > 1:
            exact = [m for m in candidates if parse_kickoff(m['kickoff_utc']) == event_dt
                     and str(m['goals']['home']) == teams['home']['score']
                     and str(m['goals']['away']) == teams['away']['score']]
            if len(exact) != 1 or any(m['goals'] != exact[0]['goals'] for m in candidates):
                raise APIError(f"{league} ESPN 比赛 {event['id']} 存在无法确认的重复赛事。")
            fixture = exact[0]
        elif len(candidates) == 1:
            fixture = candidates[0]
        else:
            raise APIError(f"{league} ESPN 比赛 {event['id']} 未匹配 5Dollar。")
        used_api.update(m['id'] for m in candidates)

        base = {'比赛ID': 'ESPN-' + event['id'], '联赛': league, '赛季': SEASON_LABEL,
                '开赛UTC': event['date'], '主队': names[0], '客队': names[1],
                '主队球队ID': resolve_team(team_registry, league, names[0]),
                '客队球队ID': resolve_team(team_registry, league, names[1]),
                '对阵': ' vs '.join(names),
                '5Dollar比赛ID': fixture['id'], 'ESPN比赛ID': event['id'],
                '5Dollar重复比赛ID': ','.join(str(m['id']) for m in candidates if m['id'] != fixture['id'])}
        market_rows.append(market_row(base, fixture.get('odds') or {}))
        match_rows.append(build_match_row(base, fixture, summary, teams))
        player_rows.extend(build_player_rows(base, league, names, event['id'], summary, teams))

    if len(used_api) != len(api):
        raise APIError(f'有 {len(api) - len(used_api)} 条 5Dollar 原始比赛未匹配，已停止导出以防遗漏。')
    return market_rows, match_rows, player_rows


def match_columns(row):
    # 按指标配对主客，未列出的基础字段和核对字段仍保留。
    leading = ['比赛ID', '联赛', '赛季', '开赛UTC', '主队', '客队', '对阵', '轮次',
               '场地', '裁判', '主队阵型', '客队阵型']
    metrics = [
        '全场进球', '半场进球', '下半场进球', '非点球xG', '上半场非点球xG',
        '下半场非点球xG', '点球进球', '点球射门', '射门', '射正', '射偏', '射正率', '上半场射正', '上半场射偏',
        '重大机会', '错失重大机会', '上半场重大机会', '上半场错失重大机会', '下半场重大机会', '下半场错失重大机会',
        '全场角球', '半场角球', '下半场角球', '角球事件JSON', '角球事件核对',
        '黄牌', '红牌', '犯规', '罚牌事件JSON', '罚牌事件核对',
        '控球率', '上半场控球率', '传球', '成功传球', '传球成功率',
        '传中', '成功传中', '传中成功率', '长传', '成功长传', '长传成功率', '推进传球', '关键传球',
        '传入禁区', '进入禁区', '进攻', '危险进攻', '上半场进攻', '上半场危险进攻', '越位',
        'PPDA', '前场夺回球权', '抢断', '成功抢断', '抢断成功率', '拦截', '解围', '有效解围', '封堵射门', '扑救',
    ]
    columns = list(leading)
    for metric in metrics:
        if metric in row:
            columns.append(metric)
        else:
            columns.extend(side + metric for side in ('主队', '客队') if side + metric in row)
    return columns + [field for field in row if field not in columns]


def report_big5(conn, pitch_key=None):
    markets, matches, players = big5_rows(conn)
    fetch_pitch(conn, matches, pitch_key)
    fetch_referees(conn, matches, pitch_key)
    add_pitch(conn, matches)
    # 只在整批匹配成功后更新关联，保留原始来源记录及重复 ID。
    with conn:
        conn.execute('''CREATE TABLE IF NOT EXISTS match_links (
            match_id TEXT PRIMARY KEY, season TEXT NOT NULL, league TEXT NOT NULL,
            espn_id TEXT NOT NULL, api_id TEXT NOT NULL, duplicate_api_ids TEXT
        )''')
        conn.execute('DELETE FROM match_links WHERE season=?', (SEASON_LABEL,))
        conn.executemany('INSERT INTO match_links VALUES (?,?,?,?,?,?)', [
            (r['比赛ID'], r['赛季'], r['联赛'], r['ESPN比赛ID'], str(r['5Dollar比赛ID']), r['5Dollar重复比赛ID'])
            for r in matches
        ])
    for filename, rows in (('01_五大联赛盘口.csv', markets), ('02_五大联赛比赛数据.csv', matches),
                           ('03_五大联赛球员数据.csv', players)):
        write_csv(Path('五大联赛') / filename, match_columns(rows[0]) if rows is matches else list(rows[0]), rows)
    print(f'导出比赛 {len(matches)} 场，盘口 {len(markets)} 场，球员名单 {len(players)} 条。')


def main():
    """独立导出五大联赛三张主表，便于脱离采集步骤按需重导。"""
    load_keys()
    with connect() as conn:
        try:
            report_big5(conn, os.getenv('PITCHAPI_KEY'))
        except APIError as exc:
            if '5Dollar 原始比赛未匹配' not in str(exc):
                raise
            print(f'ESPN 与 5Dollar 仍有比赛无法唯一匹配，原三张表保留。{exc}', flush=True)
            return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
