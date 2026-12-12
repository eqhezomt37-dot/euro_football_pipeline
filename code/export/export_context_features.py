"""导出本赛季球员分钟、球队赛程负荷、裁判执法记录及两张赛前快照表。"""
import sys as _sys
from pathlib import Path as _Path
_CODE_DIR = str(_Path(__file__).resolve().parents[1])
if _CODE_DIR not in _sys.path:
    _sys.path.insert(0, _CODE_DIR)

import argparse
import csv
import json
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

from core.common import OUT, ROOT, SEASON_5D, SEASON_LABEL, SEASON_PITCH, connect, get_nested, read_csv, write_csv
from core.pitch_data import pitch_links
from core.settlement import to_hk_odds
from core.team_lookup import display_team, load_display_names, loose_key, normalize_person_name, resolve_team

FIFA_WINDOWS_PATH = ROOT / 'data' / 'reference' / 'FIFA国际比赛日窗口.csv'
# 国家队赛事不参与俱乐部 FIFA 窗口后首战打标
NATIONAL_COMPETITIONS = {
    '欧国联', '欧洲区世预赛', '南美世预赛', '非洲世预赛', '亚洲世预赛',
    '中北美世预赛', '国际友谊赛', '非洲杯预选赛', '中北美欧国联', '世界杯',
}
# 非欧或跨洲举办的国家队赛事（2026 美加墨世界杯对欧洲俱乐部同样属于跨洲赛事）
INTERCONTINENTAL_COMPETITIONS = {
    '南美世预赛', '非洲世预赛', '亚洲世预赛', '中北美世预赛',
    '非洲杯预选赛', '中北美欧国联', '世界杯',
}
# 11 个欧洲目标俱乐部联赛（用于 FIFA L2 窗口前零泄露俱乐部归属与主力判定）
CLUB_LEAGUES_11 = {
    '英超', '西甲', '意甲', '德甲', '法甲',
    '英冠', '西乙', '意乙', '德乙', '法乙', '荷甲',
}
# UEFA 55 个成员协会英文名（小写，兼容 ESPN 常见写法），用于国际友谊赛区分欧洲内 vs 跨洲
UEFA_TEAMS = {
    'albania', 'andorra', 'armenia', 'austria', 'azerbaijan', 'belarus', 'belgium',
    'bosnia and herzegovina', 'bosnia-herzegovina', 'bulgaria', 'croatia', 'cyprus',
    'czechia', 'czech republic', 'denmark', 'england', 'estonia', 'faroe islands',
    'finland', 'france', 'georgia', 'germany', 'gibraltar', 'greece', 'hungary',
    'iceland', 'israel', 'italy', 'kazakhstan', 'kosovo', 'latvia', 'liechtenstein',
    'lithuania', 'luxembourg', 'malta', 'moldova', 'montenegro', 'netherlands',
    'north macedonia', 'macedonia', 'northern ireland', 'norway', 'poland', 'portugal',
    'republic of ireland', 'ireland', 'romania', 'russia', 'san marino', 'scotland',
    'serbia', 'slovakia', 'slovenia', 'spain', 'sweden', 'switzerland', 'turkey',
    'türkiye', 'ukraine', 'wales',
}
L2_LOAD_FIELDS = (
    'FIFA窗口征召人数', 'FIFA窗口出场人数', 'FIFA窗口主力出场人数',
    'FIFA窗口跨洲出场人数', 'FIFA窗口国脚累计分钟', 'FIFA窗口主力累计分钟',
    '最晚国脚归队距开球小时',
)
# 用于识别周中杯赛或欧战消耗的赛事集合
CUP_OR_EURO_COMPETITIONS = {
    '欧冠', '欧联', '欧协联',
    '英格兰足总杯', '英格兰联赛杯', '国王杯', '意大利杯', '德国杯', '法国杯',
}


def minute(value):
    if value in (None, ''):
        return None
    text = str(value).replace("'", '').strip()
    try:
        # 按常规 90 分钟统计，补时保留在原始字段，不推算实际补时长度。
        return min(int(text.split('+')[0]), 90)
    except ValueError:
        return None


def espn_players(event, summary, league, match_id):
    """按单次扫描建换人索引，计算 ESPN 球员常规时间出场分钟。"""
    subs = defaultdict(lambda: {'in': None, 'out': None})
    for event_row in summary.get('keyEvents') or []:
        if get_nested(event_row, 'type', 'type') != 'substitution':
            continue
        team_id = str(get_nested(event_row, 'team', 'id') or '')
        clock = get_nested(event_row, 'clock', 'displayValue')
        people = event_row.get('participants') or []
        for index, direction in ((0, 'in'), (1, 'out')):
            if len(people) > index:
                aid = str(get_nested(people[index], 'athlete', 'id') or '')
                if team_id and aid:
                    subs[(team_id, aid)][direction] = clock

    for group in summary.get('rosters') or []:
        team = group.get('team') or {}
        team_id = str(team.get('id') or '')
        for player in group.get('roster') or []:
            athlete = player.get('athlete') or {}
            aid = str(athlete.get('id') or '')
            changes = subs.get((team_id, aid), {'in': None, 'out': None})
            starter, subbed = player.get('starter'), player.get('subbedIn')
            # 换下标志存在而事件缺失时不猜测分钟，避免把不完整数据当成踢满。
            start = 0 if starter else minute(changes['in']) if subbed else None
            end = minute(changes['out']) if player.get('subbedOut') else 90
            if not starter and not subbed:
                minutes, status = 0, '未出场'
            elif start is None or end is None or end < start:
                minutes, status = None, '换人时间缺失'
            else:
                minutes, status = end - start, '估算，未计补时及红牌'
            yield {'赛事': league, '赛季': SEASON_LABEL, '来源': 'ESPN', '比赛ID': str(match_id),
                   '开赛UTC': event.get('date'), '球队ID': team.get('id'), '球员ID': athlete.get('id'),
                   '球员': athlete.get('displayName'), '是否首发': starter,
                   '换入时间': changes['in'], '换下时间': changes['out'], '常规时间分钟': minutes, '分钟口径': status}


def export_snapshots(conn, names):
    """提取赛前盘口赔率快照与赛前阵容快照。"""
    odds_rows, lineup_rows = [], []
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if 'odds_snapshots' in tables:
        for snap in conn.execute('SELECT * FROM odds_snapshots ORDER BY id'):
            for market, entry in json.loads(snap['odds_json']).items():
                price = entry.get('closing') if isinstance(entry, dict) else None
                if isinstance(price, dict):
                    # 1X2 胜平负保留欧赔；其余双边盘口统一转为港式水位
                    is_1x2 = str(market).lower() == '1x2'
                    odds_rows.append({'快照ID': snap['id'], '联赛': snap['league'], '赛季': snap['season'],
                                      '比赛ID': snap['fixture_id'], '开赛UTC': snap['kickoff_utc'],
                                      '主队': display_team(names, '5Dollar', '', snap['league'], snap['home_team']),
                                      '客队': display_team(names, '5Dollar', '', snap['league'], snap['away_team']),
                                      '采集UTC': snap['collected_at'], '盘口公司': snap['bookmaker'],
                                      '市场': market, '盘口线': price.get('line'),
                                      '主队赔率': price.get('home') if is_1x2 else to_hk_odds(price.get('home')),
                                      '客队赔率': price.get('away') if is_1x2 else to_hk_odds(price.get('away')),
                                      '大球赔率': price.get('over') if is_1x2 else to_hk_odds(price.get('over')),
                                      '小球赔率': price.get('under') if is_1x2 else to_hk_odds(price.get('under')),
                                      '平局赔率': price.get('draw')})
    if 'lineup_snapshots' in tables:
        for snap in conn.execute('SELECT * FROM lineup_snapshots ORDER BY id'):
            data = json.loads(snap['payload'])
            for side in ('home', 'away'):
                team = data.get(side + '_team') or {}
                group = data.get(side) or {}
                for kind in ('starters', 'subs'):
                    for player in group.get(kind) or []:
                        lineup_rows.append({'快照ID': snap['id'], '联赛': snap['league'], '赛季': snap['season'],
                                            '比赛ID': snap['fixture_id'], '开赛UTC': snap['kickoff_utc'],
                                            '采集UTC': snap['collected_at'], '球队ID': team.get('id'),
                                            '球队': display_team(names, 'PitchAPI', team.get('id'), snap['league'], team.get('name')),
                                            '球员ID': player.get('player_id'), '球员': player.get('name'),
                                            '是否首发': kind == 'starters', '是否确认': group.get('confirmed'),
                                            '预计阵容类型': group.get('lineup_type')})
    return odds_rows, lineup_rows


def collect_players_fixtures(conn):
    """汇总 ESPN 与 PitchAPI 的球员分钟和同源球队赛程列表。"""
    players, fixtures = [], []
    for league, mid, payload in conn.execute(
            "SELECT league,source_id,payload FROM source_raw WHERE source='ESPN' AND season=?", (SEASON_5D,)):
        data = json.loads(payload)
        event, summary = data['event'], data['summary']
        players.extend(espn_players(event, summary, league, mid))
        comps = event.get('competitions', [{}])[0].get('competitors', [])
        team_entries = [
            (str(t['id']), (t.get('team') or {}).get('displayName') or t.get('displayName') or '')
            for t in comps if t.get('id')
        ]
        for idx, (tid, tname) in enumerate(team_entries):
            opp_id, opp_name = team_entries[1 - idx] if len(team_entries) == 2 else ('', '')
            fixtures.append({'赛事': league, '来源': 'ESPN', '比赛ID': str(mid),
                             '开赛UTC': event.get('date'), '球队ID': tid, '球队原名': tname,
                             '对手ID': opp_id, '对手原名': opp_name})

    summaries = {(name, mid): json.loads(raw) for name, mid, raw in conn.execute(
        "SELECT competition,match_id,payload FROM context_raw WHERE source='ESPN' AND season=? AND kind='summary'", (SEASON_LABEL,))}
    for name, mid, raw in conn.execute(
            "SELECT competition,match_id,payload FROM context_raw WHERE source='ESPN' AND season=? AND kind='fixture'", (SEASON_LABEL,)):
        event = json.loads(raw)
        summary = summaries.get((name, mid))
        if summary:
            players.extend(espn_players(event, summary, name, mid))
            team_entries = [
                (str((g.get('team') or {}).get('id')), (g.get('team') or {}).get('displayName') or '')
                for g in (summary.get('rosters') or []) if (g.get('team') or {}).get('id')
            ]
            for idx, (tid, tname) in enumerate(team_entries):
                opp_id, opp_name = team_entries[1 - idx] if len(team_entries) == 2 else ('', '')
                fixtures.append({'赛事': name, '来源': 'ESPN', '比赛ID': str(mid),
                                 '开赛UTC': event.get('date'), '球队ID': tid,
                                 '球队原名': tname, '对手ID': opp_id, '对手原名': opp_name})
        elif (event.get('status') or {}).get('type', {}).get('completed'):
            # 无 ESPN 名单（如法国杯/部分国内杯赛）时，仍从已完赛赛程提取两队 ID 计入休息天数与负荷。
            comps = (event.get('competitions') or [{}])[0].get('competitors', [])
            team_entries = []
            for team in comps:
                tid = team.get('id') or (team.get('team') or {}).get('id')
                if tid:
                    tname = (team.get('team') or {}).get('displayName') or team.get('displayName') or ''
                    team_entries.append((str(tid), tname))
            for idx, (tid, tname) in enumerate(team_entries):
                opp_id, opp_name = team_entries[1 - idx] if len(team_entries) == 2 else ('', '')
                fixtures.append({'赛事': name, '来源': 'ESPN', '比赛ID': str(mid),
                                 '开赛UTC': event.get('date'), '球队ID': tid,
                                 '球队原名': tname, '对手ID': opp_id, '对手原名': opp_name})

    pitch_events = {(name, mid): json.loads(raw) for name, mid, raw in conn.execute(
        "SELECT competition,match_id,payload FROM context_raw WHERE source='PitchAPI' AND season=? AND kind='events'", (SEASON_PITCH,))}
    pitch_fixtures = {(name, mid): json.loads(raw) for name, mid, raw in conn.execute(
        "SELECT competition,match_id,payload FROM context_raw WHERE source='PitchAPI' AND season=? AND kind='fixture'", (SEASON_PITCH,))}
    for (name, mid), match in pitch_fixtures.items():
        if match.get('status') != 'finished':
            continue
        team_entries = [
            (str((match.get(side) or {}).get('id')), (match.get(side) or {}).get('name') or '')
            for side in ('home_team', 'away_team') if (match.get(side) or {}).get('id')
        ]
        for idx, (tid, tname) in enumerate(team_entries):
            opp_id, opp_name = team_entries[1 - idx] if len(team_entries) == 2 else ('', '')
            fixtures.append({'赛事': name, '来源': 'PitchAPI', '比赛ID': str(mid),
                             '开赛UTC': match.get('time_utc'), '球队ID': tid,
                             '球队原名': tname, '对手ID': opp_id, '对手原名': opp_name})

    # 干净库或测试库可能尚未创建 pitch_raw / match_links，查询前先确认两张表均存在
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if {'pitch_raw', 'match_links'}.issubset(tables):
        for league, mid, raw in conn.execute(
                "SELECT l.league,p.pitch_id,p.payload FROM pitch_raw p JOIN match_links l ON p.match_id=l.match_id "
                "WHERE p.kind='fixture' AND l.season=?", (SEASON_LABEL,)):
            data = json.loads(raw)['raw']['data']
            team_entries = [
                (str((data.get(side) or {}).get('id')), (data.get(side) or {}).get('name') or '')
                for side in ('home_team', 'away_team') if (data.get(side) or {}).get('id')
            ]
            for idx, (tid, tname) in enumerate(team_entries):
                opp_id, opp_name = team_entries[1 - idx] if len(team_entries) == 2 else ('', '')
                fixtures.append({'赛事': league, '来源': 'PitchAPI', '比赛ID': str(mid),
                                 '开赛UTC': data.get('time_utc'), '球队ID': tid,
                                 '球队原名': tname, '对手ID': opp_id, '对手原名': opp_name})

    for name, mid, raw in conn.execute(
            "SELECT competition,match_id,payload FROM context_raw WHERE source='PitchAPI' AND season=? AND kind='lineups'", (SEASON_PITCH,)):
        lineup = json.loads(raw)
        match = pitch_fixtures.get((name, mid), {})
        event_data = pitch_events.get((name, mid))
        for side in ('home', 'away'):
            team_id = (lineup.get(side + '_team') or {}).get('id')
            group = lineup.get(side) or {}
            changes = {}
            for event in (event_data or {}).get('events') or []:
                if event.get('event_type') != 'substitution':
                    continue
                when = event.get('minute')
                outgoing = (event.get('player') or {}).get('id')
                incoming = (event.get('sub_in_player') or {}).get('id')
                if outgoing:
                    changes.setdefault(outgoing, {})['out'] = when
                if incoming:
                    changes.setdefault(incoming, {})['in'] = when
            for key, starter in (('starters', True), ('subs', False)):
                for player in group.get(key) or []:
                    pid = player.get('player_id')
                    change = changes.get(pid, {})
                    start = 0 if starter else minute(change.get('in'))
                    end = minute(change.get('out')) if change.get('out') is not None else 90
                    if event_data is None:
                        minutes, status = None, '缺少事件'
                    elif not starter and start is None:
                        minutes, status = 0, '名单替补未见换入'
                    else:
                        minutes, status = max(0, end - start), '估算，未计补时及红牌'
                    players.append({'赛事': name, '赛季': SEASON_LABEL, '来源': 'PitchAPI', '比赛ID': mid,
                                    '开赛UTC': match.get('time_utc'), '球队ID': team_id, '球员ID': pid,
                                    '球员': player.get('name'), '是否首发': starter,
                                    '换入时间': change.get('in'), '换下时间': change.get('out'),
                                    '常规时间分钟': minutes, '分钟口径': status})
    return players, fixtures


def load_fifa_window_records(path=FIFA_WINDOWS_PATH):
    """读取 FIFA 国际比赛日参考表完整记录（含赛季、名称、起止日期），按开始日期升序返回。"""
    if not path or not Path(path).exists():
        return []
    records = []
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            start_text = (row.get('开始日期') or '').strip()
            end_text = (row.get('结束日期') or '').strip()
            if not start_text or not end_text:
                continue
            records.append({
                '赛季': (row.get('赛季') or '').strip(),
                '窗口名称': (row.get('窗口名称') or '').strip(),
                '开始日期': date.fromisoformat(start_text),
                '结束日期': date.fromisoformat(end_text),
                '类型': (row.get('类型') or '').strip(),
            })
    records.sort(key=lambda item: item['开始日期'])
    return records


def load_fifa_windows(path=FIFA_WINDOWS_PATH):
    """读取 FIFA 国际比赛日参考表，返回按开始日期排序的 (开始日, 结束日, 名称) 列表。"""
    return [(r['开始日期'], r['结束日期'], r['窗口名称']) for r in load_fifa_window_records(path)]


def is_intercontinental(competition, national_team_name=''):
    """判断一场国家队比赛对欧洲俱乐部国脚而言是否属于跨洲征召。"""
    if competition in INTERCONTINENTAL_COMPETITIONS:
        return True
    if competition in ('欧国联', '欧洲区世预赛'):
        return False
    # 国际友谊赛按国家队是否属于 UEFA 成员协会区分欧洲内 vs 非欧跨洲
    norm_name = str(national_team_name or '').strip().lower()
    if not norm_name:
        return False
    return norm_name not in UEFA_TEAMS


def _match_fifa_window(match_date, season, competition, window_records):
    """将单场国家队比赛唯一归属到一个 FIFA 窗口（精确区间优先，跨时区 ±1 天就近归属）。"""
    same_season = [w for w in window_records if not season or w['赛季'] == season]
    # 世界杯决赛圈直接匹配大赛窗口
    if competition == '世界杯':
        for w in same_season:
            if w['类型'] == '大赛窗口' and w['开始日期'] - timedelta(days=1) <= match_date <= w['结束日期'] + timedelta(days=1):
                return w
    exact = [w for w in same_season if w['开始日期'] <= match_date <= w['结束日期']]
    if exact:
        return exact[0]
    near = [w for w in same_season if w['开始日期'] - timedelta(days=1) <= match_date <= w['结束日期'] + timedelta(days=1)]
    if not near:
        return None
    near.sort(key=lambda w: min(abs((match_date - w['开始日期']).days), abs((match_date - w['结束日期']).days)))
    return near[0]


def _intl_player_minutes(summary):
    """解析一场 ESPN 国际赛事各球员的常规时间出场分钟（换人时间戳缺失时给保守兜底）。"""
    subs = defaultdict(lambda: {'in': None, 'out': None})
    for ev in summary.get('keyEvents') or []:
        if get_nested(ev, 'type', 'type') != 'substitution':
            continue
        team_id = str(get_nested(ev, 'team', 'id') or '')
        clock = get_nested(ev, 'clock', 'displayValue')
        people = ev.get('participants') or []
        for idx, direction in ((0, 'in'), (1, 'out')):
            if len(people) > idx:
                aid = str(get_nested(people[idx], 'athlete', 'id') or '')
                if team_id and aid:
                    subs[(team_id, aid)][direction] = clock

    result = []
    for group in summary.get('rosters') or []:
        nt = group.get('team') or {}
        nt_id = str(nt.get('id') or '')
        nt_name = (nt.get('displayName') or '').strip()
        for player in group.get('roster') or []:
            aid = str(get_nested(player, 'athlete', 'id') or '')
            if not aid:
                continue
            starter = bool(player.get('starter'))
            sub_in = bool(player.get('subbedIn'))
            sub_out = bool(player.get('subbedOut'))
            if not starter and not sub_in:
                mins = 0
            else:
                ch = subs.get((nt_id, aid), {'in': None, 'out': None})
                start_m = 0 if starter else minute(ch['in'])
                end_m = minute(ch['out']) if sub_out else 90
                if start_m is not None and end_m is not None and end_m >= start_m:
                    mins = end_m - start_m
                else:
                    mins = 75 if starter else 20
            result.append((aid, nt_name, mins))
    return result


def collect_fifa_l2_inputs(conn):
    """从 SQLite 读取全赛季（含 2025-26 历史与当前季）ESPN 俱乐部名单与国际赛事详情。"""
    club_rosters = []
    seen_club = set()

    def push_club_summary(season, league, mid, kickoff, summary):
        if not kickoff or not summary or (season, league, str(mid)) in seen_club:
            return
        seen_club.add((season, league, str(mid)))
        for group in summary.get('rosters') or []:
            team = group.get('team') or {}
            tid = str(team.get('id') or '')
            if not tid:
                continue
            roster_items = []
            for p in group.get('roster') or []:
                aid = str(get_nested(p, 'athlete', 'id') or '')
                if aid:
                    roster_items.append((aid, bool(p.get('starter'))))
            if roster_items:
                club_rosters.append({
                    '赛季': season, '联赛': league, '比赛ID': str(mid), '开赛UTC': kickoff,
                    'ESPN球队ID': tid, '球队英文名': (team.get('displayName') or '').strip(),
                    '球员列表': roster_items,
                })

    # 1. 当前赛季五大联赛来自 source_raw
    for league, mid, raw in conn.execute(
            "SELECT league, source_id, payload FROM source_raw WHERE source='ESPN' AND season=?", (SEASON_5D,)):
        data = json.loads(raw)
        event = data.get('event') or {}
        push_club_summary(SEASON_LABEL, league, mid, event.get('date') or '', data.get('summary') or {})

    # 2. 全赛季（2025-26 历史 + 2026-27 本季）11 联赛与国际赛事来自 context_raw
    fixtures = {}
    for comp, season, mid, raw in conn.execute(
            "SELECT competition, season, match_id, payload FROM context_raw WHERE source='ESPN' AND kind='fixture'"):
        fixtures[(season, comp, str(mid))] = json.loads(raw)

    intl_matches = []
    for comp, season, mid, raw in conn.execute(
            "SELECT competition, season, match_id, payload FROM context_raw WHERE source='ESPN' AND kind='summary'"):
        ev = fixtures.get((season, comp, str(mid)))
        if not ev:
            continue
        kickoff = ev.get('date') or ''
        summary = json.loads(raw)
        if comp in CLUB_LEAGUES_11:
            push_club_summary(season, comp, mid, kickoff, summary)
        elif comp in NATIONAL_COMPETITIONS:
            if (ev.get('status') or {}).get('type', {}).get('completed', True):
                intl_matches.append({
                    '赛季': season, '赛事': comp, '比赛ID': str(mid),
                    '开赛UTC': kickoff, 'summary': summary,
                })
    return club_rosters, intl_matches


def build_fifa_l2_loads(club_rosters, intl_matches, names=None, window_records=None):
    """零泄露计算各赛季 × FIFA 窗口 × 俱乐部的国脚征召与出场损耗（L2）。"""
    if names is None:
        names = ({}, {}, {})
    if window_records is None:
        window_records = load_fifa_window_records()
    teams_map = names[0]

    # 1. 建俱乐部与球员时间轴（严格保留日期，后续按 < 窗口开始日 切片，杜绝未来信息泄露）
    club_meta = {}  # (season, club_key) -> {league, std_id, espn_tid, team_cn, team_en}
    club_matches = defaultdict(list)  # (season, club_key) -> [(mdate, kickoff, mid, starters_set)]
    player_history = defaultdict(list)  # (season, aid) -> [(mdate, kickoff, club_key)]

    for rec in club_rosters:
        kickoff = rec.get('开赛UTC') or ''
        if len(kickoff) < 10:
            continue
        season = rec['赛季']
        league = rec['联赛']
        espn_tid = str(rec['ESPN球队ID'])
        team_en = rec.get('球队英文名') or ''
        std_id = resolve_team_id(names, 'ESPN', espn_tid, league, team_en)
        club_key = ('STD', std_id) if std_id else ('ESPN', espn_tid)
        team_cn = teams_map.get(std_id) if std_id else (team_en or espn_tid)
        mdate = date.fromisoformat(kickoff[:10])
        starters = {aid for aid, is_starter in rec['球员列表'] if is_starter}

        prev_meta = club_meta.get((season, club_key))
        if prev_meta is None or kickoff >= prev_meta['_latest']:
            club_meta[(season, club_key)] = {
                '联赛': league, '标准球队ID': std_id or '', 'ESPN球队ID': espn_tid,
                '球队': team_cn, '球队英文名': team_en, '_latest': kickoff,
            }
        club_matches[(season, club_key)].append((mdate, kickoff, rec['比赛ID'], starters))
        for aid, _ in rec['球员列表']:
            player_history[(season, aid)].append((mdate, kickoff, club_key))

    for seq in club_matches.values():
        seq.sort(key=lambda item: (item[0], item[1], item[2]))
    for seq in player_history.values():
        seq.sort(key=lambda item: (item[0], item[1]))

    # 2. 将国际赛事唯一归属到 FIFA 窗口
    intl_by_window = defaultdict(list)
    for match in intl_matches:
        kickoff = match.get('开赛UTC') or ''
        if len(kickoff) < 10:
            continue
        mdate = date.fromisoformat(kickoff[:10])
        win = _match_fifa_window(mdate, match.get('赛季') or '', match['赛事'], window_records)
        if win:
            intl_by_window[(win['赛季'], win['窗口名称'])].append(match)

    # 3. 逐窗口零泄露聚合
    rows = []
    for win in window_records:
        season = win['赛季']
        wname = win['窗口名称']
        wstart, wend = win['开始日期'], win['结束日期']
        w_matches = intl_by_window.get((season, wname), [])
        if not w_matches:
            continue

        # 计算窗口开始前每支俱乐部最近 5 场联赛的球员首发次数 -> 判定主力集合
        core_players = {}  # club_key -> set(aid)
        active_clubs = []
        for (s, club_key), seq in club_matches.items():
            if s != season:
                continue
            prior = [item for item in seq if item[0] < wstart]
            if not prior:
                continue
            active_clubs.append(club_key)
            recent = prior[-5:]
            # 正常 5 场取 >=3 次首发；赛季初不足 5 场时取 >= max(2, ceil(n/2))（若仅 1 场则首发即主力）
            threshold = 3 if len(recent) >= 5 else (1 if len(recent) == 1 else max(2, (len(recent) + 1) // 2))
            counts = defaultdict(int)
            for _, _, _, starters in recent:
                for aid in starters:
                    counts[aid] += 1
            core_players[club_key] = {aid for aid, cnt in counts.items() if cnt >= threshold}

        if not active_clubs:
            continue

        # 汇总该窗口全部完赛国际赛
        stats = {
            ck: {
                'called': set(), 'played': set(), 'core_played': set(), 'inter_played': set(),
                'mins': 0, 'core_mins': 0, 'last_utc': None,
            }
            for ck in active_clubs
        }
        for match in w_matches:
            comp = match['赛事']
            kickoff = match['开赛UTC']
            for aid, nt_name, mins in _intl_player_minutes(match['summary']):
                hist = player_history.get((season, aid))
                if not hist:
                    continue
                # 严格早于窗口开始日的最后一次俱乐部联赛名单确定归属
                club_key = None
                for mdate, _, ck in reversed(hist):
                    if mdate < wstart:
                        club_key = ck
                        break
                if club_key is None or club_key not in stats:
                    continue
                bucket = stats[club_key]
                bucket['called'].add(aid)
                if mins > 0:
                    bucket['played'].add(aid)
                    bucket['mins'] += mins
                    if aid in core_players.get(club_key, ()):
                        bucket['core_played'].add(aid)
                        bucket['core_mins'] += mins
                    if is_intercontinental(comp, nt_name):
                        bucket['inter_played'].add(aid)
                    if bucket['last_utc'] is None or kickoff > bucket['last_utc']:
                        bucket['last_utc'] = kickoff

        win_rows = []
        for ck in active_clubs:
            meta = club_meta[(season, ck)]
            b = stats[ck]
            win_rows.append({
                '赛季': season,
                '窗口名称': wname,
                '窗口开始日期': wstart.isoformat(),
                '窗口结束日期': wend.isoformat(),
                '联赛': meta['联赛'],
                '标准球队ID': meta['标准球队ID'],
                'ESPN球队ID': meta['ESPN球队ID'],
                '球队': meta['球队'],
                '球队英文名': meta['球队英文名'],
                'FIFA窗口征召人数': len(b['called']),
                'FIFA窗口出场人数': len(b['played']),
                'FIFA窗口主力出场人数': len(b['core_played']),
                'FIFA窗口跨洲出场人数': len(b['inter_played']),
                'FIFA窗口国脚累计分钟': b['mins'],
                'FIFA窗口主力累计分钟': b['core_mins'],
                '最晚国脚出场UTC': b['last_utc'],
            })
        win_rows.sort(key=lambda r: (-r['FIFA窗口国脚累计分钟'], -r['FIFA窗口主力累计分钟'], r['联赛'], r['球队']))
        rows.extend(win_rows)
    return rows


def attach_fifa_l2_to_loads(loads, l2_rows, window_records=None):
    """将严格早于本场开球的最近 FIFA 窗口 L2 特征挂入球队赛程负荷表（非窗口期留空）。"""
    if window_records is None:
        window_records = load_fifa_window_records()
    by_std = {}
    by_espn = {}
    has_window = set()
    for r in l2_rows:
        has_window.add((r['赛季'], r['窗口名称']))
        if r.get('标准球队ID'):
            by_std[(r['赛季'], r['窗口名称'], r['标准球队ID'])] = r
        if r.get('ESPN球队ID'):
            by_espn[(r['赛季'], r['窗口名称'], str(r['ESPN球队ID']))] = r

    for row in loads:
        for field in L2_LOAD_FIELDS:
            row[field] = None
        if row.get('赛事') in NATIONAL_COMPETITIONS or not row.get('开赛UTC'):
            continue
        days_after = row.get('距上个FIFA窗口结束天数')
        crossed = bool(row.get('上场间隔跨FIFA窗口'))
        # 仅在窗口结束后 1~14 天内（或上场间隔跨越 FIFA 窗口且已结束）才挂载 L2 损耗
        if days_after is None or days_after <= 0 or (days_after > 14 and not crossed):
            continue
        kickoff_dt = datetime.fromisoformat(row['开赛UTC'].replace('Z', '+00:00'))
        mdate = kickoff_dt.date()
        season = row.get('赛季') or ''
        ended = [w for w in window_records if w['赛季'] == season and w['结束日期'] < mdate]
        if not ended:
            continue
        win = max(ended, key=lambda w: w['结束日期'])
        if (season, win['窗口名称']) not in has_window:
            continue
        l2 = None
        if row.get('标准球队ID'):
            l2 = by_std.get((season, win['窗口名称'], row['标准球队ID']))
        if l2 is None and 'ESPN' in (row.get('来源') or ''):
            l2 = by_espn.get((season, win['窗口名称'], str(row.get('球队ID') or '')))
        if l2 is None:
            continue
        row['FIFA窗口征召人数'] = l2['FIFA窗口征召人数']
        row['FIFA窗口出场人数'] = l2['FIFA窗口出场人数']
        row['FIFA窗口主力出场人数'] = l2['FIFA窗口主力出场人数']
        row['FIFA窗口跨洲出场人数'] = l2['FIFA窗口跨洲出场人数']
        row['FIFA窗口国脚累计分钟'] = l2['FIFA窗口国脚累计分钟']
        row['FIFA窗口主力累计分钟'] = l2['FIFA窗口主力累计分钟']
        last_utc = l2.get('最晚国脚出场UTC')
        if last_utc:
            last_dt = datetime.fromisoformat(last_utc.replace('Z', '+00:00'))
            if last_dt < kickoff_dt:
                row['最晚国脚归队距开球小时'] = round((kickoff_dt - last_dt).total_seconds() / 3600, 1)
    return loads


def resolve_team_id(names, source, source_id, league, team_name=''):
    """把来源球队 ID 或队名解析为球队对照表中的统一标准球队 ID。"""
    teams, ids, aliases = names
    matches = ids.get((source, str(source_id or '')), set()) if source_id else set()
    if len(matches) == 1:
        return next(iter(matches))
    if not matches and team_name:
        return resolve_team(aliases, league, team_name)
    return None


def fifa_window_flags(match_date, prev_date, windows):
    """计算单场俱乐部赛相对于 FIFA 国际比赛日窗口的三项 L1 特征。"""
    if not windows:
        return None, False, False
    days_since_end = None
    is_first_after = False
    # 若比赛本身落在窗口期间，距窗口结束天数为 0 且不算窗口后首战
    in_window = any(start <= match_date <= end for start, end, _ in windows)
    if in_window:
        days_since_end = 0
    else:
        ended = [end for _, end, _ in windows if end < match_date]
        if ended:
            last_end = max(ended)
            days_since_end = (match_date - last_end).days
            # 窗口结束后 10 天内，且本队上一场在窗口结束日或之前（或赛季首战）即为窗口后首战
            if 1 <= days_since_end <= 10 and (prev_date is None or prev_date <= last_end):
                is_first_after = True
    crossed = bool(prev_date is not None and any(
        prev_date < end and start < match_date for start, end, _ in windows
    ))
    return days_since_end, is_first_after, crossed


def build_team_loads(fixtures, names=None, fifa_windows=None):
    """按统一俱乐部主键跨源合并去重，计算全赛事负荷、周中杯赛与 FIFA L1 窗口标记。"""
    if names is None:
        names = ({}, {}, {})
    if fifa_windows is None:
        fifa_windows = load_fifa_windows()
    teams_map = names[0]

    # 1. 按 (来源, 球队ID, 比赛ID) 先去掉同源重复（如 pitch_raw 与 context_raw 同时存在）
    seen = set()
    groups = defaultdict(list)
    for row in fixtures:
        if not row.get('开赛UTC'):
            continue
        source = row['来源']
        raw_tid = str(row['球队ID'])
        dedup_key = (source, raw_tid, str(row['比赛ID']))
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        std_id = resolve_team_id(names, source, raw_tid, row['赛事'], row.get('球队原名') or '')
        opp_id = str(row.get('对手ID') or '')
        opp_name = row.get('对手原名') or ''
        opp_std = resolve_team_id(names, source, opp_id, row['赛事'], opp_name) if (opp_id or opp_name) else ''
        opp_key = opp_std or loose_key(opp_name) or opp_id
        group_key = ('STD', std_id) if std_id else ('RAW', source, raw_tid)
        team_label = teams_map.get(std_id) if std_id else (row.get('球队原名') or raw_tid)
        groups[group_key].append({**row, '_std_id': std_id, '_team_label': team_label, '_opp_key': opp_key})

    loads = []
    for (kind, *_), raw_matches in groups.items():
        # 同队赛程按开赛时间排序，跨源同场时优先保留 ESPN 记录并合并来源标记
        raw_matches.sort(key=lambda r: (r['开赛UTC'], 0 if r['来源'] == 'ESPN' else 1, str(r['比赛ID'])))
        merged = []
        for row in raw_matches:
            current = datetime.fromisoformat(row['开赛UTC'].replace('Z', '+00:00'))
            # 仅在跨源、同赛事、开赛时间差 <= 12h 且双方对手不冲突时合并来源；同源或对手冲突均保留并标冲突
            if merged:
                prev_item, prev_dt, prev_sources = merged[-1]
                same_comp_win = prev_item['赛事'] == row['赛事'] and abs((current - prev_dt).total_seconds()) <= 12 * 3600
                if same_comp_win:
                    opp_a, opp_b = prev_item.get('_opp_key') or '', row.get('_opp_key') or ''
                    opp_compatible = (not opp_a) or (not opp_b) or (opp_a == opp_b)
                    if row['来源'] not in prev_sources and opp_compatible:
                        prev_sources.add(row['来源'])
                        prev_item['来源'] = '+'.join(sorted(prev_sources))
                        continue
                    prev_item['_conflict'] = True
                    row = {**row, '_conflict': True}
            merged.append((dict(row), current, {row['来源']}))

        previous = []  # 元素为 (开赛datetime, 赛事名)，仅保留已确认无冲突的赛程
        for row, current, _ in merged:
            # 计算休息天数与近 7/14 天场次时，仅消费已确认赛程；同日冲突场次保留在表内待核实，不写入 previous
            earlier = [(dt, comp) for dt, comp in previous if dt < current]
            prev_dt, prev_comp = earlier[-1] if earlier else (None, None)
            recent_7d = [(dt, comp) for dt, comp in earlier if (current - dt).total_seconds() <= 7 * 86400]
            recent_14d = [(dt, comp) for dt, comp in earlier if (current - dt).total_seconds() <= 14 * 86400]
            is_national = row['赛事'] in NATIONAL_COMPETITIONS
            if is_national:
                days_since_fifa, is_first_after_fifa, crossed_fifa = None, None, None
                note = '国家队赛事'
            else:
                days_since_fifa, is_first_after_fifa, crossed_fifa = fifa_window_flags(
                    current.date(), prev_dt.date() if prev_dt else None, fifa_windows
                )
                note = '全赛事跨源合并（联赛+欧战+国内杯赛）' if kind == 'STD' else '未命中统一球队ID，仅按同来源统计'
            if row.get('_conflict'):
                note = f'{note}；存在同日赛程冲突待核实'
            loads.append({
                '赛事': row['赛事'],
                '来源': row['来源'],
                '比赛ID': row['比赛ID'],
                '开赛UTC': row['开赛UTC'],
                '标准球队ID': row['_std_id'] or '',
                '球队ID': row['球队ID'],
                '球队': row['_team_label'],
                '赛季': SEASON_LABEL,
                '上场赛事': prev_comp,
                '上场间隔天数': round((current - prev_dt).total_seconds() / 86400, 2) if prev_dt else None,
                '近7天比赛数': len(recent_7d),
                '近14天比赛数': len(recent_14d),
                '近7天含欧战或杯赛': any(comp in CUP_OR_EURO_COMPETITIONS for _, comp in recent_7d),
                '距上个FIFA窗口结束天数': days_since_fifa,
                '是否FIFA窗口后首战': is_first_after_fifa,
                '上场间隔跨FIFA窗口': crossed_fifa,
                '覆盖说明': note,
            })
            if not row.get('_conflict'):
                previous.append((current, row['赛事']))
    loads.sort(key=lambda r: (r['开赛UTC'] or '', r['标准球队ID'] or r['球队ID'], r['赛事']))
    return loads


def extract_pitch_match_stats(raw_payload):
    """从 PitchAPI stats 载荷中提取全场角球、黄牌、红牌与犯规（主/客）。"""
    data = ((raw_payload.get('raw') or {}).get('data') or {}) if isinstance(raw_payload, dict) else {}
    for period in data.get('periods') or []:
        if period.get('period') != 'All':
            continue
        items = {
            item['key']: item
            for group in (period.get('groups') or [])
            for item in (group.get('items') or [])
            if item.get('key')
        }

        def pick(key, empty_as_zero=False):
            if key not in items:
                return None, None
            out = []
            for side in ('home', 'away'):
                val = items[key].get(side)
                if val is None:
                    out.append(None)
                elif val == '':
                    out.append('0' if empty_as_zero else None)
                else:
                    out.append(val)
            return out[0], out[1]

        hc, ac = pick('corners')
        hy, ay = pick('yellow_cards', empty_as_zero=True)
        hr, ar = pick('red_cards', empty_as_zero=True)
        hf, af = pick('fouls')
        return {
            '主队全场角球': hc, '客队全场角球': ac,
            '主队黄牌': hy, '客队黄牌': ay,
            '主队红牌': hr, '客队红牌': ar,
            '主队犯规': hf, '客队犯规': af,
        }
    return {}


def load_pitch_history_referees(conn):
    """读取 context_raw 中历史赛季（非当前赛季）PitchAPI 裁判与 stats，供跨年赛前基线累加。"""
    fixtures = {}
    for comp, season, mid, raw in conn.execute(
        "SELECT competition, season, match_id, payload FROM context_raw "
        "WHERE source='PitchAPI' AND season != ? AND kind='fixture'",
        (SEASON_PITCH,),
    ):
        if comp in CLUB_LEAGUES_11:
            fixtures[(comp, season, mid)] = json.loads(raw)

    stats_map = {}
    for comp, season, mid, raw in conn.execute(
        "SELECT competition, season, match_id, payload FROM context_raw "
        "WHERE source='PitchAPI' AND season != ? AND kind='stats'",
        (SEASON_PITCH,),
    ):
        if comp in CLUB_LEAGUES_11:
            stats_map[(comp, season, mid)] = extract_pitch_match_stats(json.loads(raw))

    history = []
    for comp, season, mid, raw in conn.execute(
        "SELECT competition, season, match_id, payload FROM context_raw "
        "WHERE source='PitchAPI' AND season != ? AND kind='referee'",
        (SEASON_PITCH,),
    ):
        if comp not in CLUB_LEAGUES_11:
            continue
        ref = (json.loads(raw) or {}).get('referee')
        match = fixtures.get((comp, season, mid))
        if not ref or not match or match.get('status') != 'finished' or not match.get('time_utc'):
            continue
        st = stats_map.get((comp, season, mid), {})
        history.append({
            '比赛ID': mid,
            '联赛': comp,
            '赛季': season.replace('/', '-'),
            '开赛UTC': match.get('time_utc'),
            '主队': (match.get('home_team') or {}).get('name'),
            '客队': (match.get('away_team') or {}).get('name'),
            '裁判': ref,
            '主队全场角球': st.get('主队全场角球'),
            '客队全场角球': st.get('客队全场角球'),
            '主队黄牌': st.get('主队黄牌'),
            '客队黄牌': st.get('客队黄牌'),
            '主队红牌': st.get('主队红牌'),
            '客队红牌': st.get('客队红牌'),
            '主队犯规': st.get('主队犯规'),
            '客队犯规': st.get('客队犯规'),
            '_仅历史基线': True,
        })
    return history


def add_referee_history(referees):
    """按同联赛、同裁判严格早于本场开球的历史样本，计算赛前场均角球、红黄牌与犯规。"""
    history = defaultdict(list)
    ordered = sorted(referees, key=lambda value: value['开赛UTC'])
    for row in ordered:
        key = (row['联赛'], normalize_person_name(row['裁判']))
        prior = [item for item in history[key] if item['开赛UTC'] < row['开赛UTC']]
        row['赛前执法样本数'] = len(prior)
        for title, fields in (('赛前场均角球', ('主队全场角球', '客队全场角球')),
                              ('赛前场均黄牌', ('主队黄牌', '客队黄牌')),
                              ('赛前场均红牌', ('主队红牌', '客队红牌')),
                              ('赛前场均犯规', ('主队犯规', '客队犯规'))):
            values = [sum(float(item[field]) for field in fields) for item in prior
                      if all(item.get(field) not in (None, '') for field in fields)]
            row[title] = round(sum(values) / len(values), 2) if values else None
            row[title + '样本数'] = len(values)
        history[key].append(row)
    return [row for row in ordered if not row.pop('_仅历史基线', False)]


def build_referee_records(conn):
    """汇总当前赛季五大联赛与次级联赛裁判赛果，并融合历史赛季样本计算零泄露赛前均值。"""
    referees = []
    fields = ('比赛ID', '联赛', '赛季', '开赛UTC', '主队', '客队',
              '裁判', '主队全场角球', '客队全场角球', '主队黄牌', '客队黄牌', '主队红牌', '客队红牌')

    # 读取当前赛季 PitchAPI stats（含犯规），并兼容五大联赛 pitch_raw 中的 stats
    cur_stats = {(comp, mid): extract_pitch_match_stats(json.loads(raw))
                 for comp, mid, raw in conn.execute(
                     "SELECT competition, match_id, payload FROM context_raw "
                     "WHERE source='PitchAPI' AND season=? AND kind='stats'", (SEASON_PITCH,))}
    has_pitch_raw = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='pitch_raw'"
    ).fetchone()
    big5_pitch_stats = {}
    if has_pitch_raw:
        for mid, raw in conn.execute("SELECT match_id, payload FROM pitch_raw WHERE kind='stats'"):
            big5_pitch_stats[mid] = extract_pitch_match_stats(json.loads(raw))

    for row in read_csv(OUT / '五大联赛' / '02_五大联赛比赛数据.csv'):
        if row.get('裁判'):
            rec = {key: row.get(key) for key in fields}
            st = big5_pitch_stats.get(row['比赛ID'], {})
            rec['主队犯规'] = st.get('主队犯规')
            rec['客队犯规'] = st.get('客队犯规')
            referees.append(rec)

    second_rows = read_csv(OUT / '次级联赛' / '02_比赛数据.csv')
    for league in ('英冠', '西乙', '意乙', '德乙', '法乙', '荷甲'):
        candidates = [row for row in second_rows if row['联赛'] == league
                      and row.get('主队全场进球') not in (None, '')
                      and row.get('客队全场进球') not in (None, '')]
        fixtures = [json.loads(raw) for raw, in conn.execute(
            "SELECT payload FROM context_raw WHERE source='PitchAPI' AND season=? "
            "AND competition=? AND kind='fixture'", (SEASON_PITCH, league))]
        links = pitch_links(candidates, league, fixtures)
        refs = {mid: json.loads(raw).get('referee') for mid, raw in conn.execute(
            "SELECT match_id,payload FROM context_raw WHERE source='PitchAPI' AND season=? "
            "AND competition=? AND kind='referee'", (SEASON_PITCH, league))}
        for row in candidates:
            linked = links.get(row['比赛ID'])
            referee = refs.get(linked['id']) if linked else None
            if referee:
                rec = {key: referee if key == '裁判' else row.get(key) for key in fields}
                st = cur_stats.get((league, linked['id']), {}) if linked else {}
                rec['主队犯规'] = st.get('主队犯规')
                rec['客队犯规'] = st.get('客队犯规')
                referees.append(rec)
        print(f'{league} 次级联赛裁判关联 {sum(bool(refs.get(match["id"])) for match in links.values())}/{len(candidates)} 场。')

    history = load_pitch_history_referees(conn)
    print(f'融合 PitchAPI 历史裁判样本 {len(history)} 场用于跨年基线。')
    ordered = add_referee_history(referees + history)
    # 保持原有 20 列在前兼容，将新增犯规字段统一置于末尾
    for rec in ordered:
        hf = rec.pop('主队犯规', None)
        af = rec.pop('客队犯规', None)
        rec['主队犯规'] = hf
        rec['客队犯规'] = af
    return ordered


def coach_name(value):
    if isinstance(value, dict):
        return (value.get('name') or value.get('full_name') or '').strip() or None
    text = str(value or '').strip()
    return text or None


def export_match_coaches(conn, names):
    """导出本季 11 联赛完赛场次的 PitchAPI 临场主帅与阵型。"""
    fixtures = {(name, mid): json.loads(raw) for name, mid, raw in conn.execute(
        "SELECT competition,match_id,payload FROM context_raw WHERE source='PitchAPI' AND season=? AND kind='fixture'",
        (SEASON_PITCH,))}
    rows = []
    for league, mid, raw in conn.execute(
            "SELECT competition,match_id,payload FROM context_raw WHERE source='PitchAPI' AND season=? AND kind='coach'",
            (SEASON_PITCH,)):
        data = json.loads(raw)
        match = fixtures.get((league, mid), {})
        home_team = data.get('home_team') or match.get('home_team') or {}
        away_team = data.get('away_team') or match.get('away_team') or {}
        home = data.get('home') or {}
        away = data.get('away') or {}
        rows.append({
            '联赛': league, '赛季': SEASON_LABEL, 'PitchAPI比赛ID': mid,
            '开赛UTC': match.get('time_utc'),
            '主队ID': home_team.get('id'),
            '主队': display_team(names, 'PitchAPI', home_team.get('id'), league, home_team.get('name')),
            '客队ID': away_team.get('id'),
            '客队': display_team(names, 'PitchAPI', away_team.get('id'), league, away_team.get('name')),
            '主队临场主帅': coach_name(home.get('coach')),
            '主队阵型': home.get('formation'),
            '主队阵容已确认': home.get('confirmed'),
            '客队临场主帅': coach_name(away.get('coach')),
            '客队阵型': away.get('formation'),
            '客队阵容已确认': away.get('confirmed'),
        })
    rows.sort(key=lambda r: (r['开赛UTC'] or '', r['联赛'], r['PitchAPI比赛ID']))
    return rows


def main(argv=None):
    all_targets = ('snapshots', 'players', 'loads', 'fifa', 'referees', 'coaches')
    parser = argparse.ArgumentParser(description='导出上下文特征与快照 CSV')
    parser.add_argument(
        '--only',
        type=str,
        default='',
        help='可选逗号分隔导出子集（snapshots,players,loads,fifa,referees,coaches），默认全部导出',
    )
    args = parser.parse_args(argv)
    if args.only:
        selected = {x.strip() for x in args.only.split(',') if x.strip()}
        invalid = selected - set(all_targets)
        if invalid:
            raise ValueError(f'未知导出项: {sorted(invalid)}')
    else:
        selected = set(all_targets)

    names = load_display_names()
    need_fifa = bool(selected & {'loads', 'fifa'})
    need_players = bool(selected & {'players', 'loads'})
    window_records = load_fifa_window_records() if need_fifa else []
    fifa_windows = [(r['开始日期'], r['结束日期'], r['窗口名称']) for r in window_records]

    odds_rows, lineup_rows, players, loads, fifa_l2, referees, coaches = [], [], [], [], [], [], []
    with connect() as conn:
        if 'snapshots' in selected:
            odds_rows, lineup_rows = export_snapshots(conn, names)
        if need_players:
            players, fixtures = collect_players_fixtures(conn)
        if 'loads' in selected:
            loads = build_team_loads(fixtures, names=names, fifa_windows=fifa_windows)
        if need_fifa:
            club_rosters, intl_matches = collect_fifa_l2_inputs(conn)
            fifa_l2 = build_fifa_l2_loads(club_rosters, intl_matches, names=names, window_records=window_records)
            if 'loads' in selected:
                attach_fifa_l2_to_loads(loads, fifa_l2, window_records=window_records)
        if 'referees' in selected:
            referees = build_referee_records(conn)
        if 'coaches' in selected:
            coaches = export_match_coaches(conn, names)

    outputs = (
        ('players', '球员出场分钟.csv', players),
        ('loads', '球队赛程负荷.csv', loads),
        ('fifa', '球队FIFA国脚损耗.csv', fifa_l2),
        ('referees', '裁判执法记录.csv', referees),
        ('snapshots', '赛前盘口赔率快照.csv', odds_rows),
        ('snapshots', '赛前阵容快照.csv', lineup_rows),
        ('coaches', '比赛临场主帅与阵型.csv', coaches),
    )
    for key, filename, rows in outputs:
        if key not in selected:
            continue
        if rows:
            write_csv(Path('分析基础') / filename, list(rows[0]), rows)
        print(filename, len(rows))


if __name__ == '__main__':
    main()
