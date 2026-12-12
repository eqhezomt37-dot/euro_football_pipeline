from datetime import date
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from export import export_context_features as ecf


def test_espn_players_substitution_minutes():
    event = {'date': '2026-11-10T20:00:00Z'}
    summary = {
        'keyEvents': [
            {
                'type': {'type': 'substitution'},
                'team': {'id': '10'},
                'clock': {'displayValue': "65'"},
                'participants': [
                    {'athlete': {'id': 'p2'}},  # 换入
                    {'athlete': {'id': 'p1'}},  # 换下
                ],
            }
        ],
        'rosters': [{
            'team': {'id': '10'},
            'roster': [
                {'athlete': {'id': 'p1', 'displayName': 'Starter Out'}, 'starter': True, 'subbedIn': False, 'subbedOut': True},
                {'athlete': {'id': 'p2', 'displayName': 'Sub In'}, 'starter': False, 'subbedIn': True, 'subbedOut': False},
                {'athlete': {'id': 'p3', 'displayName': 'Full'}, 'starter': True, 'subbedIn': False, 'subbedOut': False},
                {'athlete': {'id': 'p4', 'displayName': 'Bench'}, 'starter': False, 'subbedIn': False, 'subbedOut': False},
                {'athlete': {'id': 'p5', 'displayName': 'Missing Sub'}, 'starter': True, 'subbedIn': False, 'subbedOut': True},
            ],
        }],
    }
    rows = {r['球员ID']: r for r in ecf.espn_players(event, summary, '英超', 'm1')}
    assert rows['p1']['常规时间分钟'] == 65
    assert rows['p2']['常规时间分钟'] == 25
    assert rows['p3']['常规时间分钟'] == 90
    assert rows['p4']['常规时间分钟'] == 0 and rows['p4']['分钟口径'] == '未出场'
    assert rows['p5']['常规时间分钟'] is None and rows['p5']['分钟口径'] == '换人时间缺失'


def test_add_referee_history_strictly_prematch_and_per_league():
    records = [
        {'比赛ID': 'm1', '联赛': '英超', '开赛UTC': '2026-10-01T15:00:00Z', '裁判': 'Ref A',
         '主队全场角球': '6', '客队全场角球': '4', '主队黄牌': '2', '客队黄牌': '1', '主队红牌': '0', '客队红牌': '0'},
        {'比赛ID': 'm2', '联赛': '英超', '开赛UTC': '2026-10-08T15:00:00Z', '裁判': 'Ref A',
         '主队全场角球': '8', '客队全场角球': '6', '主队黄牌': '3', '客队黄牌': '2', '主队红牌': '1', '客队红牌': '0'},
        {'比赛ID': 'm3', '联赛': '英冠', '开赛UTC': '2026-10-15T15:00:00Z', '裁判': 'Ref A',
         '主队全场角球': '5', '客队全场角球': '5', '主队黄牌': '1', '客队黄牌': '1', '主队红牌': '0', '客队红牌': '0'},
    ]
    ordered = {r['比赛ID']: r for r in ecf.add_referee_history(records)}
    # 首场无赛前样本；第二场只计第一场，不泄露自身；跨联赛单独统计
    assert ordered['m1']['赛前执法样本数'] == 0 and ordered['m1']['赛前场均角球'] is None
    assert ordered['m2']['赛前执法样本数'] == 1 and ordered['m2']['赛前场均角球'] == 10.0
    assert ordered['m2']['赛前场均黄牌'] == 3.0 and ordered['m2']['赛前场均红牌'] == 0.0
    assert ordered['m3']['赛前执法样本数'] == 0


def test_add_referee_history_normalizes_person_names():
    records = [
        {'比赛ID': 'f1', '联赛': '法甲', '开赛UTC': '2026-10-01T19:00:00Z', '裁判': 'Jérôme Brisard',
         '主队全场角球': '6', '客队全场角球': '4', '主队黄牌': '2', '客队黄牌': '2', '主队红牌': '0', '客队红牌': '0'},
        {'比赛ID': 'f2', '联赛': '法甲', '开赛UTC': '2026-10-08T19:00:00Z', '裁判': 'Jerome Brisard',
         '主队全场角球': '5', '客队全场角球': '3', '主队黄牌': '1', '客队黄牌': '1', '主队红牌': '0', '客队红牌': '0'},
        {'比赛ID': 'g1', '联赛': '德甲', '开赛UTC': '2026-10-02T18:30:00Z', '裁判': 'Dr. Matthias Jöllenbeck',
         '主队全场角球': '7', '客队全场角球': '5', '主队黄牌': '3', '客队黄牌': '1', '主队红牌': '0', '客队红牌': '0'},
        {'比赛ID': 'g2', '联赛': '德甲', '开赛UTC': '2026-10-09T18:30:00Z', '裁判': 'Matthias Jöllenbeck',
         '主队全场角球': '4', '客队全场角球': '4', '主队黄牌': '2', '客队黄牌': '0', '主队红牌': '0', '客队红牌': '0'},
    ]
    ordered = {r['比赛ID']: r for r in ecf.add_referee_history(records)}
    assert ordered['f2']['赛前执法样本数'] == 1 and ordered['f2']['赛前场均角球'] == 10.0
    assert ordered['f2']['裁判'] == 'Jerome Brisard'
    assert ordered['g2']['赛前执法样本数'] == 1 and ordered['g2']['赛前场均角球'] == 12.0
    assert ordered['g2']['裁判'] == 'Matthias Jöllenbeck'


def test_add_referee_history_cross_season_and_zero_leakage():
    import json
    import sqlite3

    # 1. 验证 add_referee_history 跨赛季累加、犯规均值及严格零泄露（不泄露同场及未来场次）
    records = [
        {'比赛ID': 'h1', '联赛': '英超', '赛季': '2024-25', '开赛UTC': '2025-05-01T15:00:00Z', '裁判': 'Ref X',
         '主队全场角球': '5', '客队全场角球': '5', '主队黄牌': '2', '客队黄牌': '2',
         '主队红牌': '0', '客队红牌': '0', '主队犯规': '10', '客队犯规': '12', '_仅历史基线': True},
        {'比赛ID': 'h2', '联赛': '英超', '赛季': '2025-26', '开赛UTC': '2026-02-01T15:00:00Z', '裁判': 'Ref X',
         '主队全场角球': '7', '客队全场角球': '3', '主队黄牌': '1', '客队黄牌': '3',
         '主队红牌': '1', '客队红牌': '0', '主队犯规': '8', '客队犯规': '10', '_仅历史基线': True},
        {'比赛ID': 'cur1', '联赛': '英超', '赛季': '2026-27', '开赛UTC': '2026-08-15T15:00:00Z', '裁判': 'Ref X',
         '主队全场角球': '9', '客队全场角球': '9', '主队黄牌': '4', '客队黄牌': '4',
         '主队红牌': '1', '客队红牌': '1', '主队犯规': '15', '客队犯规': '15'},
        {'比赛ID': 'cur_same_ts', '联赛': '英超', '赛季': '2026-27', '开赛UTC': '2026-08-15T15:00:00Z', '裁判': 'Ref X',
         '主队全场角球': '1', '客队全场角球': '1', '主队黄牌': '0', '客队黄牌': '0',
         '主队红牌': '0', '客队红牌': '0', '主队犯规': '2', '客队犯规': '2'},
        {'比赛ID': 'cur_future', '联赛': '英超', '赛季': '2026-27', '开赛UTC': '2026-09-01T15:00:00Z', '裁判': 'Ref X',
         '主队全场角球': '4', '客队全场角球': '4', '主队黄牌': '2', '客队黄牌': '2',
         '主队红牌': '0', '客队红牌': '0', '主队犯规': '10', '客队犯规': '10'},
    ]
    ordered = {r['比赛ID']: r for r in ecf.add_referee_history(records)}
    assert 'h1' not in ordered and 'h2' not in ordered
    # cur1 只计入 h1 和 h2，绝不计入同场及同时间戳 cur_same_ts、未来 cur_future
    assert ordered['cur1']['赛前执法样本数'] == 2
    assert ordered['cur1']['赛前场均角球'] == 10.0
    assert ordered['cur1']['赛前场均黄牌'] == 4.0
    assert ordered['cur1']['赛前场均红牌'] == 0.5
    assert ordered['cur1']['赛前场均犯规'] == 20.0
    assert ordered['cur_same_ts']['赛前执法样本数'] == 2
    assert ordered['cur_future']['赛前执法样本数'] == 4

    # 2. 验证 load_pitch_history_referees 对 yellow_cards='' 当 0 及忽略未完赛场次
    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE context_raw (source TEXT, competition TEXT, season TEXT, match_id TEXT, kind TEXT, payload TEXT, fetched_at TEXT)')
    conn.execute('INSERT INTO context_raw VALUES (?,?,?,?,?,?,?)', (
        'PitchAPI', '英超', '2024/2025', 'm_hist', 'fixture',
        json.dumps({'id': 'm_hist', 'time_utc': '2025-03-01T15:00:00Z', 'status': 'finished',
                    'home_team': {'name': 'A'}, 'away_team': {'name': 'B'}}), '2025-03-02T00:00:00Z'))
    conn.execute('INSERT INTO context_raw VALUES (?,?,?,?,?,?,?)', (
        'PitchAPI', '英超', '2024/2025', 'm_hist', 'referee',
        json.dumps({'referee': 'Ref Y', 'finished': True}), '2025-03-02T00:00:00Z'))
    conn.execute('INSERT INTO context_raw VALUES (?,?,?,?,?,?,?)', (
        'PitchAPI', '英超', '2024/2025', 'm_hist', 'stats',
        json.dumps({'home_id': '1', 'raw': {'data': {'periods': [{'period': 'All', 'groups': [{'items': [
            {'key': 'corners', 'home': '6', 'away': '4'},
            {'key': 'yellow_cards', 'home': '2', 'away': ''},
            {'key': 'red_cards', 'home': '0', 'away': '0'},
            {'key': 'fouls', 'home': '11', 'away': '9'},
        ]}]}]}}}), '2025-03-02T00:00:00Z'))
    hist = ecf.load_pitch_history_referees(conn)
    assert len(hist) == 1
    assert hist[0]['主队黄牌'] == '2' and hist[0]['客队黄牌'] == '0'
    assert hist[0]['主队犯规'] == '11' and hist[0]['客队犯规'] == '9'


def test_build_team_loads_merges_cross_source_and_marks_cup_and_fifa():
    # 构造同一俱乐部在 ESPN(联赛+国内杯赛) 与 PitchAPI(联赛+欧冠) 的跨源赛程
    names = (
        {'T1': '阿森纳'},
        {('ESPN', '359'): {'T1'}, ('PitchAPI', 't_ars'): {'T1'}},
        {},
    )
    windows = [
        (date(2026, 11, 9), date(2026, 11, 17), '2026年11月FIFA窗口'),
    ]
    fixtures = [
        # 11-08 联赛（ESPN 与 PitchAPI 两源同时存在，应合并去重不重复计次）
        {'赛事': '英超', '来源': 'ESPN', '比赛ID': 'e1', '开赛UTC': '2026-11-08T15:00:00Z', '球队ID': '359', '球队原名': 'Arsenal'},
        {'赛事': '英超', '来源': 'PitchAPI', '比赛ID': 'p1', '开赛UTC': '2026-11-08T15:00:00Z', '球队ID': 't_ars', '球队原名': 'Arsenal'},
        # 11-21 FIFA 窗口结束后首场联赛（距窗口结束 4 天，且上场间隔跨越 FIFA 窗口）
        {'赛事': '英超', '来源': 'ESPN', '比赛ID': 'e2', '开赛UTC': '2026-11-21T15:00:00Z', '球队ID': '359', '球队原名': 'Arsenal'},
        # 11-24 周中欧冠（来自 PitchAPI，应与 ESPN 联赛无缝串在同一时间轴）
        {'赛事': '欧冠', '来源': 'PitchAPI', '比赛ID': 'p2', '开赛UTC': '2026-11-24T20:00:00Z', '球队ID': 't_ars', '球队原名': 'Arsenal'},
        # 11-28 周末联赛（近 7 天内含欧冠，且不再是 FIFA 窗口后首战）
        {'赛事': '英超', '来源': 'ESPN', '比赛ID': 'e3', '开赛UTC': '2026-11-28T15:00:00Z', '球队ID': '359', '球队原名': 'Arsenal'},
        # 11-14 欧国联国家队赛事（落在 FIFA 窗口内，国家队行不做俱乐部 FIFA L1 打标）
        {'赛事': '欧国联', '来源': 'ESPN', '比赛ID': 'n1', '开赛UTC': '2026-11-14T19:45:00Z', '球队ID': 'nat1', '球队原名': 'England'},
    ]
    loads = ecf.build_team_loads(fixtures, names=names, fifa_windows=windows)
    # 5 条俱乐部赛（两源同场英超已合并为 1 条）+ 1 条国家队赛 = 5 条
    assert len(loads) == 5
    ars = [r for r in loads if r['标准球队ID'] == 'T1']
    assert [r['比赛ID'] for r in ars] == ['e1', 'e2', 'p2', 'e3']
    assert ars[0]['来源'] == 'ESPN+PitchAPI'
    assert ars[0]['球队'] == '阿森纳'

    # e2: FIFA 窗口后第 4 天首战，且跨 FIFA 窗口
    assert ars[1]['距上个FIFA窗口结束天数'] == 4
    assert ars[1]['是否FIFA窗口后首战'] is True
    assert ars[1]['上场间隔跨FIFA窗口'] is True
    assert ars[1]['近7天比赛数'] == 0
    assert ars[1]['近14天比赛数'] == 1

    # p2: 欧冠在 e2 之后 3.21 天，不再是窗口后首战
    assert ars[2]['上场赛事'] == '英超'
    assert ars[2]['是否FIFA窗口后首战'] is False
    assert ars[2]['上场间隔跨FIFA窗口'] is False
    assert ars[2]['近7天比赛数'] == 1

    # e3: 紧随周中欧冠，近 7 天比赛数=2（e2 刚好 7 天整 + p2 欧冠），近7天含欧战或杯赛=True
    assert ars[3]['上场赛事'] == '欧冠'
    assert ars[3]['近7天比赛数'] == 2
    assert ars[3]['近7天含欧战或杯赛'] is True

    # 国家队赛事不打俱乐部 FIFA 标签
    nat = [r for r in loads if r['赛事'] == '欧国联'][0]
    assert nat['是否FIFA窗口后首战'] is None and nat['覆盖说明'] == '国家队赛事'


def test_fifa_window_flags_boundary():
    windows = [(date(2026, 9, 21), date(2026, 10, 6), '秋窗')]
    # 落在窗口内：距结束天数=0，不算窗口后首战
    assert ecf.fifa_window_flags(date(2026, 10, 1), date(2026, 9, 19), windows) == (0, False, True)
    # 窗口结束后第 11 天超过 10 天阈值，不算窗口后首战
    assert ecf.fifa_window_flags(date(2026, 10, 17), date(2026, 9, 19), windows) == (11, False, True)


def test_build_fifa_l2_loads_zero_leakage_and_attach():
    names = (
        {'T1': '阿森纳', 'T2': '皇家马德里'},
        {('ESPN', '359'): {'T1'}, ('ESPN', '86'): {'T2'}},
        {},
    )
    window_records = [
        {'赛季': '2025-26', '窗口名称': '2025年11月FIFA窗口',
         '开始日期': date(2025, 11, 10), '结束日期': date(2025, 11, 18), '类型': '常规窗口'},
        {'赛季': '2026-27', '窗口名称': '2026年11月FIFA窗口',
         '开始日期': date(2026, 11, 9), '结束日期': date(2026, 11, 17), '类型': '常规窗口'},
    ]
    # 构造 2026-27 窗口前阿森纳 5 场联赛：
    # - p_core 首发 4 场（主力）
    # - p_bench 仅首发 1 场（非主力）
    # - p_future 仅在窗口后 11-21 首次代表阿森纳出场（不应泄露归属到 11 月窗口）
    # - p_transfer 窗口前归属皇马，窗口后 11-21 代表阿森纳（窗口内必须归属皇马，不能泄露到阿森纳）
    club_rosters = [
        {'赛季': '2026-27', '联赛': '英超', '比赛ID': f'a{i}', '开赛UTC': f'2026-10-{10 + i * 5:02d}T15:00:00Z',
         'ESPN球队ID': '359', '球队英文名': 'Arsenal',
         '球员列表': [('p_core', i < 4), ('p_bench', i == 0)]}
        for i in range(5)
    ] + [
        # 窗口后出场（检验零泄露）
        {'赛季': '2026-27', '联赛': '英超', '比赛ID': 'a_after', '开赛UTC': '2026-11-21T15:00:00Z',
         'ESPN球队ID': '359', '球队英文名': 'Arsenal',
         '球员列表': [('p_core', True), ('p_future', True), ('p_transfer', True)]},
        # 皇马窗口前 3 场：p_transfer 首发 3 场（主力）
        {'赛季': '2026-27', '联赛': '西甲', '比赛ID': 'r1', '开赛UTC': '2026-10-25T19:00:00Z',
         'ESPN球队ID': '86', '球队英文名': 'Real Madrid', '球员列表': [('p_transfer', True)]},
        {'赛季': '2026-27', '联赛': '西甲', '比赛ID': 'r2', '开赛UTC': '2026-11-01T19:00:00Z',
         'ESPN球队ID': '86', '球队英文名': 'Real Madrid', '球员列表': [('p_transfer', True)]},
        {'赛季': '2026-27', '联赛': '西甲', '比赛ID': 'r3', '开赛UTC': '2026-11-07T19:00:00Z',
         'ESPN球队ID': '86', '球队英文名': 'Real Madrid', '球员列表': [('p_transfer', True)]},
        # 2025-26 历史窗口前阿森纳 2 场：p_hist 首发 2 场（验证两赛季隔离）
        {'赛季': '2025-26', '联赛': '英超', '比赛ID': 'h1', '开赛UTC': '2025-11-01T15:00:00Z',
         'ESPN球队ID': '359', '球队英文名': 'Arsenal', '球员列表': [('p_hist', True)]},
        {'赛季': '2025-26', '联赛': '英超', '比赛ID': 'h2', '开赛UTC': '2025-11-08T15:00:00Z',
         'ESPN球队ID': '359', '球队英文名': 'Arsenal', '球员列表': [('p_hist', True)]},
    ]
    intl_matches = [
        # 2026-27 欧国联（非跨洲）：p_core 踢满 90 分钟，p_bench 进名单未出场
        {'赛季': '2026-27', '赛事': '欧国联', '比赛ID': 'i1', '开赛UTC': '2026-11-14T19:45:00Z',
         'summary': {
             'rosters': [{'team': {'id': 'eng', 'displayName': 'England'}, 'roster': [
                 {'athlete': {'id': 'p_core'}, 'starter': True, 'subbedIn': False, 'subbedOut': False},
                 {'athlete': {'id': 'p_bench'}, 'starter': False, 'subbedIn': False, 'subbedOut': False},
                 {'athlete': {'id': 'p_future'}, 'starter': True, 'subbedIn': False, 'subbedOut': False},
             ]}],
             'keyEvents': [],
         }},
        # 2026-27 国际友谊赛（巴西=非欧跨洲）：p_transfer 踢 60 分钟，最晚出场 11-17T23:00Z
        {'赛季': '2026-27', '赛事': '国际友谊赛', '比赛ID': 'i2', '开赛UTC': '2026-11-17T23:00:00Z',
         'summary': {
             'rosters': [{'team': {'id': 'bra', 'displayName': 'Brazil'}, 'roster': [
                 {'athlete': {'id': 'p_transfer'}, 'starter': True, 'subbedIn': False, 'subbedOut': True},
             ]}],
             'keyEvents': [{'type': {'type': 'substitution'}, 'team': {'id': 'bra'},
                            'clock': {'displayValue': "60'"},
                            'participants': [{'athlete': {'id': 'other'}}, {'athlete': {'id': 'p_transfer'}}]}],
         }},
        # 2025-26 非洲世预赛（跨洲）：p_hist 踢满 90 分钟
        {'赛季': '2025-26', '赛事': '非洲世预赛', '比赛ID': 'ih1', '开赛UTC': '2025-11-15T18:00:00Z',
         'summary': {
             'rosters': [{'team': {'id': 'gha', 'displayName': 'Ghana'}, 'roster': [
                 {'athlete': {'id': 'p_hist'}, 'starter': True, 'subbedIn': False, 'subbedOut': False},
             ]}],
             'keyEvents': [],
         }},
    ]
    l2_rows = ecf.build_fifa_l2_loads(club_rosters, intl_matches, names=names, window_records=window_records)
    by_key = {(r['赛季'], r['标准球队ID']): r for r in l2_rows}

    # 2026-27 阿森纳：仅含 p_core（首发90m）+ p_bench（征召未出场），不含 p_future 与 p_transfer
    ars26 = by_key[('2026-27', 'T1')]
    assert ars26['FIFA窗口征召人数'] == 2
    assert ars26['FIFA窗口出场人数'] == 1
    assert ars26['FIFA窗口主力出场人数'] == 1
    assert ars26['FIFA窗口跨洲出场人数'] == 0
    assert ars26['FIFA窗口国脚累计分钟'] == 90
    assert ars26['FIFA窗口主力累计分钟'] == 90

    # 2026-27 皇马：p_transfer 归属皇马且计入跨洲主力 60 分钟
    rma26 = by_key[('2026-27', 'T2')]
    assert rma26['FIFA窗口出场人数'] == 1 and rma26['FIFA窗口主力出场人数'] == 1
    assert rma26['FIFA窗口跨洲出场人数'] == 1 and rma26['FIFA窗口国脚累计分钟'] == 60

    # 2025-26 历史赛季阿森纳独立统计
    ars25 = by_key[('2025-26', 'T1')]
    assert ars25['FIFA窗口跨洲出场人数'] == 1 and ars25['FIFA窗口国脚累计分钟'] == 90

    # 挂载到球队赛程负荷表：窗口后 4 天挂载、超过 14 天且不跨窗留空、国家队留空
    loads = [
        {'赛事': '西甲', '来源': 'ESPN', '比赛ID': 'm_after', '开赛UTC': '2026-11-21T23:00:00Z',
         '标准球队ID': 'T2', '球队ID': '86', '赛季': '2026-27',
         '距上个FIFA窗口结束天数': 4, '上场间隔跨FIFA窗口': True},
        {'赛事': '西甲', '来源': 'ESPN', '比赛ID': 'm_later', '开赛UTC': '2026-12-06T20:00:00Z',
         '标准球队ID': 'T2', '球队ID': '86', '赛季': '2026-27',
         '距上个FIFA窗口结束天数': 19, '上场间隔跨FIFA窗口': False},
        {'赛事': '欧国联', '来源': 'ESPN', '比赛ID': 'm_nat', '开赛UTC': '2026-11-14T19:45:00Z',
         '标准球队ID': '', '球队ID': 'eng', '赛季': '2026-27',
         '距上个FIFA窗口结束天数': None, '上场间隔跨FIFA窗口': None},
    ]
    ecf.attach_fifa_l2_to_loads(loads, l2_rows, window_records=window_records)
    assert loads[0]['FIFA窗口国脚累计分钟'] == 60
    assert loads[0]['FIFA窗口跨洲出场人数'] == 1
    assert loads[0]['最晚国脚归队距开球小时'] == 96.0
    assert loads[1]['FIFA窗口国脚累计分钟'] is None and loads[1]['最晚国脚归队距开球小时'] is None
    assert loads[2]['FIFA窗口国脚累计分钟'] is None


def test_export_snapshots_hk_odds_and_1x2_decimal():
    import json
    import sqlite3

    conn = sqlite3.connect(':memory:')
    conn.row_factory = sqlite3.Row
    conn.execute('''CREATE TABLE odds_snapshots (
        id INTEGER PRIMARY KEY, league TEXT, season TEXT, fixture_id TEXT,
        kickoff_utc TEXT, home_team TEXT, away_team TEXT, collected_at TEXT,
        bookmaker TEXT, odds_json TEXT
    )''')
    payload = {
        '1x2': {'closing': {'home': 2.10, 'draw': 3.40, 'away': 3.50}},
        'asian_handicap': {'closing': {'line': -0.5, 'home': 1.85, 'away': 2.05}},
        'goal_line': {'closing': {'line': 2.5, 'over': 1.92, 'under': 1.98}},
    }
    conn.execute(
        'INSERT INTO odds_snapshots VALUES (?,?,?,?,?,?,?,?,?,?)',
        (1, '英超', '2026-27', 'f1', '2026-11-26T20:00:00Z', 'Arsenal', 'Chelsea',
         '2026-11-26T18:00:00Z', 'Bet365', json.dumps(payload)),
    )

    odds_rows, lineup_rows = ecf.export_snapshots(conn, ({}, {}, {}))
    assert lineup_rows == []
    by_mkt = {r['市场']: r for r in odds_rows}
    # 1X2 胜平负保留欧赔
    assert by_mkt['1x2']['主队赔率'] == 2.10
    assert by_mkt['1x2']['平局赔率'] == 3.40
    assert by_mkt['1x2']['客队赔率'] == 3.50
    # 双边盘口转为港式水位
    assert by_mkt['asian_handicap']['主队赔率'] == 0.85
    assert by_mkt['asian_handicap']['客队赔率'] == 1.05
    assert by_mkt['goal_line']['大球赔率'] == 0.92
    assert by_mkt['goal_line']['小球赔率'] == 0.98


def test_collect_players_fixtures_includes_completed_espn_without_summary():
    import json
    import sqlite3

    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE source_raw (source TEXT, league TEXT, season TEXT, source_id TEXT, payload TEXT)')
    conn.execute('CREATE TABLE context_raw (source TEXT, competition TEXT, season TEXT, match_id TEXT, kind TEXT, payload TEXT)')
    cup_event = {
        'id': '9001',
        'date': '2026-10-15T19:00:00Z',
        'status': {'type': {'name': 'STATUS_FULL_TIME', 'completed': True}},
        'competitions': [{'competitors': [
            {'id': 't_h', 'homeAway': 'home', 'team': {'id': 't_h', 'displayName': 'Home Cup FC'}},
            {'id': 't_a', 'homeAway': 'away', 'team': {'id': 't_a', 'displayName': 'Away Cup FC'}},
        ]}],
    }
    conn.execute('INSERT INTO context_raw VALUES (?,?,?,?,?,?)',
                 ('ESPN', '法国杯', ecf.SEASON_LABEL, '9001', 'fixture', json.dumps(cup_event)))

    players, fixtures = ecf.collect_players_fixtures(conn)
    assert players == []
    assert {(f['赛事'], f['比赛ID'], f['球队ID']) for f in fixtures} == {
        ('法国杯', '9001', 't_h'),
        ('法国杯', '9001', 't_a'),
    }
    conn.close()


def test_export_context_features_only_flag_writes_selected_subset(monkeypatch, tmp_path):
    import json
    import sqlite3

    db_file = tmp_path / 'ctx.sqlite3'
    conn = sqlite3.connect(db_file)
    conn.execute('CREATE TABLE context_raw (source TEXT, competition TEXT, season TEXT, match_id TEXT, kind TEXT, payload TEXT)')
    conn.execute(
        'INSERT INTO context_raw VALUES (?,?,?,?,?,?)',
        ('PitchAPI', '英超', ecf.SEASON_PITCH, 'm1', 'fixture',
         json.dumps({'time_utc': '2026-10-01T14:00:00Z', 'home_team': {'id': 'h1', 'name': 'Arsenal'}, 'away_team': {'id': 'a1', 'name': 'Chelsea'}})),
    )
    conn.execute(
        'INSERT INTO context_raw VALUES (?,?,?,?,?,?)',
        ('PitchAPI', '英超', ecf.SEASON_PITCH, 'm1', 'coach',
         json.dumps({'home': {'coach': 'Mikel Arteta', 'formation': '4-3-3', 'confirmed': True},
                     'away': {'coach': 'Enzo Maresca', 'formation': '4-2-3-1', 'confirmed': True}})),
    )
    conn.commit()
    conn.close()

    monkeypatch.setattr(ecf, 'connect', lambda: sqlite3.connect(db_file))
    monkeypatch.setattr(ecf, 'load_display_names', lambda: ({}, {}, {}))
    written = []
    monkeypatch.setattr(ecf, 'write_csv', lambda rel, fields, rows: written.append((str(rel), len(rows))))

    ecf.main(['--only', 'coaches'])
    assert len(written) == 1
    assert written[0][0].endswith('比赛临场主帅与阵型.csv')
    assert written[0][1] == 1


def test_build_team_loads_keeps_same_day_different_opponent_conflict():
    names = (
        {'T_CAEN': '卡昂', 'T_CHOISY': '舒瓦西', 'T_CHAMBLY': '尚布利'},
        {('ESPN', 'c1'): {'T_CAEN'}, ('PitchAPI', 'pc1'): {'T_CAEN'}},
        {},
    )
    fixtures = [
        # 5 天前的常规法乙赛（供验证休息天数不被同日 2 小时冲突场污染）
        {'赛事': '法乙', '来源': 'ESPN', '比赛ID': 'l1', '开赛UTC': '2026-11-09T19:00:00Z',
         '球队ID': 'c1', '球队原名': 'Caen', '对手ID': 'x1', '对手原名': 'Laval'},
        # 跨源同场（ESPN + PitchAPI 对手一致 -> 应合并为 1 条 ESPN+PitchAPI）
        {'赛事': '法乙', '来源': 'PitchAPI', '比赛ID': 'p_l1', '开赛UTC': '2026-11-09T19:00:00Z',
         '球队ID': 'pc1', '球队原名': 'Caen', '对手ID': 'px1', '对手原名': 'Laval'},
        # 同日相隔 2 小时、同赛事、不同对手 -> 两条均保留且标同日赛程冲突
        {'赛事': '法国杯', '来源': 'ESPN', '比赛ID': 'cup1', '开赛UTC': '2026-11-14T15:00:00Z',
         '球队ID': 'c1', '球队原名': 'Caen', '对手ID': 'o1', '对手原名': 'Choisy Au Bac'},
        {'赛事': '法国杯', '来源': 'ESPN', '比赛ID': 'cup2', '开赛UTC': '2026-11-14T17:00:00Z',
         '球队ID': 'c1', '球队原名': 'Caen', '对手ID': 'o2', '对手原名': 'FC Chambly'},
        # 3 天后的正常联赛，不得把待核实同日冲突场计入近 7/14 天场次
        {'赛事': '法乙', '来源': 'ESPN', '比赛ID': 'l2', '开赛UTC': '2026-11-17T19:00:00Z',
         '球队ID': 'c1', '球队原名': 'Caen', '对手ID': 'x2', '对手原名': 'Red Star'},
    ]
    rows = ecf.build_team_loads(fixtures, names=names, fifa_windows=[])
    assert len(rows) == 4
    assert rows[0]['来源'] == 'ESPN+PitchAPI'
    cups = [r for r in rows if r['赛事'] == '法国杯']
    assert [c['比赛ID'] for c in cups] == ['cup1', 'cup2']
    assert all('存在同日赛程冲突待核实' in c['覆盖说明'] for c in cups)
    # 第二场法国杯与 11-17 正常联赛均不把待核实冲突场纳入历史负荷
    assert cups[1]['上场赛事'] == '法乙'
    assert cups[1]['上场间隔天数'] > 4.5
    next_league = rows[-1]
    assert next_league['比赛ID'] == 'l2'
    assert next_league['上场赛事'] == '法乙'
    assert next_league['近7天比赛数'] == 0
    assert next_league['近14天比赛数'] == 1
