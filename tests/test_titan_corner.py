"""sync_titan_corner 单元测试：覆盖公司优先级、回退逻辑与港式角球盘口解析。"""
import json
import sqlite3
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1] / 'code'
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from ingest.sync_titan_corner import (
    _parse_titan_schedule_js,
    build_direct_schedule_targets,
    ensure_titan_corner_odds,
    filter_pending_matches,
    link_fivedollar_ids,
    parse_corner_line,
    parse_corner_table_html,
    parse_hk_odds,
    pick_bookmaker,
    resolve_leagues,
)
from core.common import normalize_season
import sqlite3


def test_pick_bookmaker_same_company_priority():
    """同时覆盖让角与大小角时，按 36* > Crow* > 其余 优先挑选同一家公司。"""
    ah_rows = [
        {'bookmaker': 'Easybet', 'line': '-0.5'},
        {'bookmaker': 'Crow*', 'line': '-0.5'},
        {'bookmaker': '36*', 'line': '-0.5'},
    ]
    ou_rows = [
        {'bookmaker': 'Crow*', 'line': '9.5'},
        {'bookmaker': '36*', 'line': '9.5'},
    ]
    picked = pick_bookmaker(ah_rows, ou_rows)
    assert picked['same_bookmaker'] is True
    assert picked['bookmaker'] == '36*'
    assert picked['ah']['bookmaker'] == '36*'
    assert picked['ou']['bookmaker'] == '36*'


def test_pick_bookmaker_crown_when_36_only_one_side():
    """36* 仅覆盖单边而 Crow* 同时覆盖双边时，应优先同公司 Crow*。"""
    ah_rows = [
        {'bookmaker': '36*', 'line': '-0.5'},
        {'bookmaker': 'Crow*', 'line': '-0.5'},
    ]
    ou_rows = [
        {'bookmaker': 'Crow*', 'line': '10'},
        {'bookmaker': 'Macau', 'line': '10'},
    ]
    picked = pick_bookmaker(ah_rows, ou_rows)
    assert picked['same_bookmaker'] is True
    assert picked['bookmaker'] == 'Crow*'
    assert picked['ah']['bookmaker'] == 'Crow*'
    assert picked['ou']['bookmaker'] == 'Crow*'


def test_pick_bookmaker_fallback_independently():
    """没有同时覆盖双边的公司时，各自按 36* > Crow* > 其余 回退。"""
    ah_rows = [
        {'bookmaker': 'Macau', 'line': '-0.5'},
        {'bookmaker': '36*', 'line': '-0.25'},
    ]
    ou_rows = [
        {'bookmaker': 'Easybet', 'line': '9.5/10'},
        {'bookmaker': 'Crow*', 'line': '9.5'},
    ]
    picked = pick_bookmaker(ah_rows, ou_rows)
    assert picked['same_bookmaker'] is False
    assert picked['bookmaker'] == '36*|Crow*'
    assert picked['ah']['bookmaker'] == '36*'
    assert picked['ou']['bookmaker'] == 'Crow*'


def test_parse_hk_corner_lines_and_odds():
    """验证港式角球复合盘口线与水位解析。"""
    assert parse_corner_line('9.5') == 9.5
    assert parse_corner_line('9.5/10') == 9.75
    assert parse_corner_line('-0.5/1') == -0.75
    assert parse_corner_line('0/0.5') == 0.25
    assert parse_corner_line('-') is None

    assert parse_hk_odds('0.88') == 0.88
    assert parse_hk_odds('1.05') == 1.05
    assert parse_hk_odds('--') is None


def test_ensure_titan_corner_odds_schema(tmp_path):
    """验证独立表 titan_corner_odds 建表字段完整。"""
    db_file = tmp_path / 'test.sqlite3'
    conn = sqlite3.connect(db_file)
    ensure_titan_corner_odds(conn)
    cols = {row[1] for row in conn.execute('PRAGMA table_info(titan_corner_odds)').fetchall()}
    conn.close()
    expected = {
        'titan_match_id', 'league', 'season', 'kickoff_utc', 'home_team', 'away_team',
        'fivedollar_id', 'bookmaker',
        'corner_ah_open_line', 'corner_ah_open_h', 'corner_ah_open_a',
        'corner_ah_close_line', 'corner_ah_close_h', 'corner_ah_close_a',
        'corner_ou_open_line', 'corner_ou_open_o', 'corner_ou_open_u',
        'corner_ou_close_line', 'corner_ou_close_o', 'corner_ou_close_u',
        'corner_ou_half_close_line', 'corner_ou_half_close_o', 'corner_ou_half_close_u',
        'raw_json', 'fetched_at',
    }
    assert expected <= cols


def test_parse_corner_table_html():
    """验证球探 Corner.aspx 赔率表 HTML 解析（港式水位与复合盘口）。"""
    sample_html = '''
    <table>
      <tr><th>博彩公司</th><th>初盘</th><th>盘口</th><th>客</th><th>终盘</th><th>盘口</th><th>客</th></tr>
      <tr><td>Crow*</td><td>0.90</td><td>1.5</td><td>0.92</td><td>0.92</td><td>1/1.5</td><td>0.90</td></tr>
      <tr><td>36*</td><td>0.93</td><td>10</td><td>0.88</td><td>0.95</td><td>9.5/10</td><td>0.85</td></tr>
    </table>
    '''
    rows = parse_corner_table_html(sample_html)
    assert len(rows) == 2
    assert rows[0]['bookmaker'] == 'Crow*'
    assert rows[0]['open_line'] == 1.5
    assert rows[0]['close_line'] == 1.25
    assert rows[0]['close_h'] == 0.92 and rows[0]['close_a'] == 0.90
    assert rows[1]['bookmaker'] == '36*'
    assert rows[1]['close_line'] == 9.75


def test_parse_corner_table_html_11_cols():
    """验证真实 11 列球探表格（含滚球列）能跳过滚球列并精确取到赛前终盘。"""
    sample_html = '''
    <table>
      <tr>
        <th>公司</th><th>初主</th><th>初盘</th><th>初客</th>
        <th>滚主</th><th>滚盘</th><th>滚客</th>
        <th>终主</th><th>终盘</th><th>终客</th><th>详</th>
      </tr>
      <tr>
        <td>36*</td><td>0.82</td><td>9</td><td>0.98</td>
        <td>1.35</td><td>10.5</td><td>0.57</td>
        <td>0.98</td><td>9.5</td><td>0.82</td><td>详</td>
      </tr>
    </table>
    '''
    rows = parse_corner_table_html(sample_html)
    assert len(rows) == 1
    row = rows[0]
    assert row['bookmaker'] == '36*'
    assert row['open_h'] == 0.82
    assert row['open_line'] == 9.0
    assert row['open_a'] == 0.98
    assert row['close_h'] == 0.98
    assert row['close_line'] == 9.5
    assert row['close_a'] == 0.82


def test_parse_history_schedule_js_and_normalize_season():
    """验证历史赛程 JS 提取（含空槽位、仅取已完赛 -1）与 normalize_season 标准化。"""
    sample_js = """
    var arrTeam = [[10,'阿森纳','阿仙奴','Arsenal',''],[20,'切尔西','車路士','Chelsea','']];
    jh["R_1"] = [[2590898,36,-1,'2024-08-17 22:00',10,20,'2-0','1-0',,,],[2590899,36,0,'2024-08-18 22:00',20,10,'','',,,],[2590900,37,0,'',[],[]]];
    """
    assert len(_parse_titan_schedule_js(sample_js, '英超', season='2024-2025', finished_only=False)) == 2
    matches = _parse_titan_schedule_js(sample_js, '英超', season='2024-2025', finished_only=True)
    assert len(matches) == 1
    assert matches[0]['titan_match_id'] == 2590898
    assert matches[0]['season'] == '2024-25'
    assert matches[0]['home_cn'] == '阿森纳'

    assert normalize_season('2024-2025') == '2024-25'
    assert normalize_season('23/24') == '2023-24'

    targets = build_direct_schedule_targets(matches)
    assert len(targets) == 1
    assert targets[0]['fivedollar_id'] is None
    assert targets[0]['season'] == '2024-25'


def test_filter_pending_matches_skips_existing(tmp_path):
    """验证断点续传会跳过 titan_corner_odds 中已入库的 titan_match_id。"""
    db_file = tmp_path / 'test.sqlite3'
    conn = sqlite3.connect(db_file)
    ensure_titan_corner_odds(conn)
    conn.execute(
        'INSERT INTO titan_corner_odds (titan_match_id, league, season) VALUES (?, ?, ?)',
        (1001, '英超', '2024-25'),
    )
    conn.commit()
    targets = [
        {'titan_match_id': 1001, 'league': '英超', 'season': '2024-25'},
        {'titan_match_id': 1002, 'league': '英超', 'season': '2024-25'},
    ]
    pending, done_count = filter_pending_matches(conn, targets)
    conn.close()
    assert done_count == 1
    assert [m['titan_match_id'] for m in pending] == [1002]


def test_resolve_leagues_names_and_ids():
    """验证 --leagues 支持中文联赛名与实测确认的 15 个球探赛事 ID。"""
    resolved = resolve_leagues('英冠,33,德乙,荷甲')
    assert resolved == {37: '英冠', 33: '西乙', 9: '德乙', 16: '荷甲'}
    assert len(resolve_leagues('')) == 5
    from ingest.sync_titan_corner import ALL_TITAN_LEAGUE_IDS
    assert len(ALL_TITAN_LEAGUE_IDS) == 15


def test_filter_pending_matches_missing_only(tmp_path):
    """验证 --missing-only 自动跳过 web_odds_5d 已有双角球盘口的场次（含 ±1 天容差）。"""
    db_file = tmp_path / 'test_missing.sqlite3'
    conn = sqlite3.connect(db_file)
    ensure_titan_corner_odds(conn)
    conn.execute(
        'CREATE TABLE web_odds_5d (league TEXT, kickoff_utc TEXT, home_team TEXT, away_team TEXT, bet365_json TEXT)'
    )
    conn.execute(
        'INSERT INTO web_odds_5d VALUES (?, ?, ?, ?, ?)',
        (
            '英超',
            '2024-08-17T23:30:00+00:00',
            'Arsenal',
            'Wolves',
            json.dumps({'corner_line': {'closing': {'line': 10.5, 'over': 1.9, 'under': 1.9}},
                        'corner_asian': {'closing': {'line': -2.5, 'home': 1.9, 'away': 1.9}}}),
        ),
    )
    conn.commit()
    targets = [
        {'titan_match_id': 2001, 'league': '英超', 'kickoff_utc': '2024-08-18T00:30:00+00:00', 'home_team': '阿森纳', 'away_team': '狼队'},
        {'titan_match_id': 2002, 'league': '英超', 'kickoff_utc': '2024-08-18T15:00:00+00:00', 'home_team': '切尔西', 'away_team': '曼城'},
    ]
    pending, _ = filter_pending_matches(conn, targets, missing_only=True)
    conn.close()
    assert [m['titan_match_id'] for m in pending] == [2002]


def test_fetch_html_checked_and_fallback():
    """验证优先免渲染 ctx.request.get，失败时安全回退到 page.goto。"""
    from ingest.sync_titan_corner import _fetch_html_checked

    class FakeResp:
        def __init__(self, status, body):
            self.status = status
            self._body = body
        def text(self):
            return self._body

    class FakeCtxOk:
        class request:
            @staticmethod
            def get(url, timeout=25000):
                return FakeResp(200, '<html>ok-fast</html>')

    class FakeCtxErr:
        class request:
            @staticmethod
            def get(url, timeout=25000):
                raise RuntimeError('net err')

    class FakePage:
        def goto(self, url, wait_until='domcontentloaded', timeout=25000):
            pass
        def content(self):
            return '<html>fallback-page</html>'

    html1, blk1 = _fetch_html_checked(FakeCtxOk(), FakePage(), 'https://vip.titan007.com/Corner.aspx?id=1')
    assert html1 == '<html>ok-fast</html>' and blk1 is None

    html2, blk2 = _fetch_html_checked(FakeCtxErr(), FakePage(), 'https://vip.titan007.com/Corner.aspx?id=1')
    assert html2 == '<html>fallback-page</html>' and blk2 is None


def test_titan_schedule_cache_reuse_and_ttl(tmp_path, monkeypatch):
    """验证历史季缓存永久复用（0 浏览器启动）、当季 12h TTL 过期及 --refresh-schedule。"""
    import os
    import time
    from types import SimpleNamespace
    import playwright.sync_api as pw_sync
    from ingest import sync_titan_corner as stc

    monkeypatch.setattr(stc, 'SCHEDULE_CACHE_DIR', tmp_path)

    # 1) 写入历史已完赛赛季（2024-2025）和当前赛季（2026-2027）缓存
    hist_matches = [
        {'titan_match_id': 9001, 'league': '英超', 'season': '2024-25', 'status': '-1'},
        {'titan_match_id': 9002, 'league': '英超', 'season': '2024-25', 'status': '0'},
    ]
    cur_matches = [
        {'titan_match_id': 9101, 'league': '英超', 'season': '2026-27', 'status': '-1'},
    ]
    stc._save_schedule_cache('2024-2025', 36, '英超', hist_matches)
    stc._save_schedule_cache('2026-2027', 36, '英超', cur_matches)
    # 即使历史缓存文件 mtime 超过 30 天，历史季仍直接命中
    old_ts = time.time() - 30 * 86400
    os.utime(tmp_path / '2024-2025_36.json', (old_ts, old_ts))

    def fail_playwright():
        raise AssertionError('命中本地缓存时不应启动浏览器')

    monkeypatch.setattr(pw_sync, 'sync_playwright', fail_playwright)

    got_hist = stc.fetch_titan_schedules_public(seasons=['2024-2025'], leagues={36: '英超'}, finished_only=True)
    assert [m['titan_match_id'] for m in got_hist] == [9001]

    got_cur = stc.fetch_titan_schedules_public(seasons=['2026-2027'], leagues={36: '英超'}, finished_only=True)
    assert [m['titan_match_id'] for m in got_cur] == [9101]

    # 2) 当前赛季超过 12h TTL 或强制 refresh_schedule=True 时，应触发浏览器拉取
    expired_ts = time.time() - (12 * 3600 + 60)
    os.utime(tmp_path / '2026-2027_36.json', (expired_ts, expired_ts))

    class FakePage:
        url = 'https://zq.titan007.com/cn/League/2026-2027/36.html'
        def goto(self, url, wait_until='domcontentloaded', timeout=25000):
            return SimpleNamespace(status=200)
        def evaluate(self, script, arg=None):
            if 'arrSubLeague' in script:
                return []
            return """
            var arrTeam = [[10,'阿森纳','阿仙奴','Arsenal',''],[20,'切尔西','車路士','Chelsea','']];
            jh["R_1"] = [[9201,36,-1,'2026-08-17 22:00',10,20,'1-0','0-0',,,]];
            """
        def content(self):
            return '<script src="/jsData/matchResult/2026-2027/s36.js"></script>'

    class FakeCtx:
        def new_page(self):
            return FakePage()
        def close(self):
            pass

    class FakeBrowser:
        def new_context(self):
            return FakeCtx()
        def close(self):
            pass

    class FakePW:
        def __enter__(self):
            return SimpleNamespace(chromium=SimpleNamespace(launch=lambda **kw: FakeBrowser()))
        def __exit__(self, *args):
            return False

    monkeypatch.setattr(pw_sync, 'sync_playwright', lambda: FakePW())
    monkeypatch.setattr(stc.time, 'sleep', lambda _: None)

    refreshed = stc.fetch_titan_schedules_public(seasons=['2026-2027'], leagues={36: '英超'}, finished_only=True)
    assert [m['titan_match_id'] for m in refreshed] == [9201]

    # 3) CLI --refresh-schedule 正确透传
    seen = {}
    monkeypatch.setattr(
        stc,
        'fetch_titan_schedules_public',
        lambda **kw: seen.update(kw) or [],
    )
    monkeypatch.setattr(sys, 'argv', ['sync_titan_corner.py', '--direct-schedule', '--refresh-schedule', '--seasons', '2024-2025'])
    stc.main()
    assert seen['refresh_schedule'] is True


def test_titan_default_interval_by_mode(monkeypatch):
    """验证默认 interval：无头自动 0.8s，--headed 默认 2.2s，显式传参优先。"""
    from ingest import sync_titan_corner as stc

    assert stc._resolve_interval(None, headless=True) == 0.8
    assert stc._resolve_interval(None, headless=False) == 2.2
    assert stc._resolve_interval(1.8, headless=True) == 1.8

    calls = []
    monkeypatch.setattr(stc, 'fetch_corner_odds', lambda **kw: calls.append(kw) or 0)

    monkeypatch.setattr(sys, 'argv', ['sync_titan_corner.py', '--fetch'])
    stc.main()
    assert calls[-1]['interval'] is None and calls[-1]['headless'] is True

    monkeypatch.setattr(sys, 'argv', ['sync_titan_corner.py', '--fetch', '--headed'])
    stc.main()
    assert calls[-1]['interval'] is None and calls[-1]['headless'] is False

    monkeypatch.setattr(sys, 'argv', ['sync_titan_corner.py', '--fetch', '--interval', '1.4'])
    stc.main()
    assert calls[-1]['interval'] == 1.4


def test_missing_only_skips_direct_schedule_with_en_names(tmp_path):
    """--direct-schedule 仅提供 home_en/away_en 时，--missing-only 仍应跳过 web_odds_5d 已覆盖场次。"""
    db_file = tmp_path / 'corner_missing.sqlite3'
    conn = sqlite3.connect(db_file)
    ensure_titan_corner_odds(conn)
    conn.execute(
        'CREATE TABLE web_odds_5d (fixture_id INTEGER, league TEXT, kickoff_utc TEXT, home_team TEXT, away_team TEXT, bet365_json TEXT)'
    )
    b365 = json.dumps({
        'corner_line': {'opening': {'line': 9.5, 'over': 1.85, 'under': 1.95}},
        'corner_asian': {'closing': {'line': -0.5, 'home': 1.9, 'away': 1.9}},
    })
    conn.execute(
        'INSERT INTO web_odds_5d VALUES (?,?,?,?,?,?)',
        (1001, '英超', '2024-09-14T14:00:00+00:00', 'Liverpool', 'Nottingham Forest', b365),
    )
    conn.commit()

    targets = [
        {
            'titan_match_id': 2789101,
            'league': '英超',
            'season': '2024-25',
            'kickoff_utc': '2024-09-14T14:00:00+00:00',
            'home_cn': '利物浦',
            'home_en': 'Liverpool',
            'away_cn': '诺丁汉森林',
            'away_en': 'Nottingham Forest',
        },
        {
            'titan_match_id': 2789102,
            'league': '英超',
            'season': '2024-25',
            'kickoff_utc': '2024-09-15T14:00:00+00:00',
            'home_cn': '阿森纳',
            'home_en': 'Arsenal',
            'away_cn': '切尔西',
            'away_en': 'Chelsea',
        },
    ]
    pending, _ = filter_pending_matches(conn, targets, limit=0, missing_only=True)
    conn.close()
    assert [m['titan_match_id'] for m in pending] == [2789102]


def test_link_fivedollar_ids_and_missing_only_respects_valid_corner_asian(tmp_path):
    """验证本地 fivedollar_id 回填与 --missing-only 仅跳过真正含有效让角的 fixture_odds。"""
    from ingest.sync_titan_corner import link_fivedollar_ids

    db_file = tmp_path / 'link.sqlite3'
    conn = sqlite3.connect(db_file)
    ensure_titan_corner_odds(conn)
    conn.execute('''CREATE TABLE fixtures (
        fixture_id INTEGER PRIMARY KEY, league_id INTEGER, kickoff_utc TEXT,
        season TEXT, status TEXT, home_team TEXT, away_team TEXT
    )''')
    conn.execute('CREATE TABLE fixture_odds (fixture_id INTEGER PRIMARY KEY, bet365_json TEXT)')

    # 8801 只有 goal_line 没有 corner_asian；8802 有有效 corner_asian
    conn.execute(
        "INSERT INTO fixtures VALUES (8801, 4160026622, '2025-10-01T14:00:00+00:00', '25/26', 'finished', 'Arsenal', 'Chelsea')"
    )
    conn.execute(
        "INSERT INTO fixtures VALUES (8802, 4160026622, '2025-10-02T14:00:00+00:00', '25/26', 'finished', 'Liverpool', 'Everton')"
    )
    conn.execute('INSERT INTO fixture_odds VALUES (?,?)',
                 (8801, json.dumps({'goal_line': {'closing': {'line': 2.5, 'over': 1.9, 'under': 1.9}}})))
    conn.execute('INSERT INTO fixture_odds VALUES (?,?)',
                 (8802, json.dumps({'corner_asian': {'closing': {'line': -1.5, 'home': 1.9, 'away': 1.9}}})))

    # 插入一条 season='25/26' 且无 fivedollar_id 的球探记录
    conn.execute(
        '''INSERT INTO titan_corner_odds
           (titan_match_id, league, season, kickoff_utc, home_team, away_team, fivedollar_id, bookmaker)
           VALUES (?,?,?,?,?,?,?,?)''',
        (90001, '英超', '25/26', '2025-10-01T14:00:00+00:00', '阿森纳', '切尔西', None, '36*'),
    )
    conn.commit()

    stats = link_fivedollar_ids(conn)
    assert stats['season_normalized'] == 1
    assert stats['linked'] == 1
    row = conn.execute('SELECT season, fivedollar_id FROM titan_corner_odds WHERE titan_match_id=90001').fetchone()
    assert row == ('2025-26', '8801')

    # --missing-only 应跳过 8802（有有效让角），保留 8801 对应的新场次（无让角）
    targets = [
        {'titan_match_id': 90002, 'league': '英超', 'season': '2025-26', 'kickoff_utc': '2025-10-02T14:00:00+00:00',
         'home_en': 'Liverpool', 'away_en': 'Everton'},
        {'titan_match_id': 90003, 'league': '英超', 'season': '2025-26', 'kickoff_utc': '2025-10-01T14:00:00+00:00',
         'home_en': 'Arsenal', 'away_en': 'Chelsea'},
    ]
    pending, _ = filter_pending_matches(conn, targets, limit=0, missing_only=True)
    conn.close()
    assert [m['titan_match_id'] for m in pending] == [90003]
    assert resolve_leagues('all') and len(resolve_leagues('all')) == 15


def test_link_fivedollar_ids_uses_schedule_en_and_secondary_aliases(tmp_path):
    sched_dir = tmp_path / 'titan_schedules'
    sched_dir.mkdir(parents=True, exist_ok=True)
    (sched_dir / '2025-2026_16.json').write_text(
        json.dumps({
            'matches': [
                {'titan_match_id': 91001, 'home_en': 'Excelsior SBV', 'away_en': 'NAC Breda'},
                {'titan_match_id': 91002, 'home_en': 'Southampton', 'away_en': 'Oxford United'},
            ]
        }, ensure_ascii=False),
        encoding='utf-8-sig',
    )

    conn = sqlite3.connect(':memory:')
    ensure_titan_corner_odds(conn)
    conn.execute(
        '''CREATE TABLE fixtures (
            fixture_id INTEGER PRIMARY KEY, league_id INTEGER, kickoff_utc TEXT,
            season TEXT, status TEXT, home_team TEXT, away_team TEXT
        )'''
    )
    conn.executemany(
        'INSERT INTO fixtures VALUES (?,?,?,?,?,?,?)',
        [
            (9901, 137325260, '2025-09-20T18:00:00+00:00', '25/26', 'finished', 'Excelsior', 'NAC'),
            (9902, 1161691669, '2025-09-21T14:00:00+00:00', '25/26', 'finished', 'Southampton', 'Oxford Utd'),
        ],
    )
    conn.executemany(
        '''INSERT INTO titan_corner_odds
           (titan_match_id, league, season, kickoff_utc, home_team, away_team, fivedollar_id, bookmaker)
           VALUES (?,?,?,?,?,?,?,?)''',
        [
            (91001, '荷甲', '2025-26', '2025-09-20T18:00:00+00:00', 'SBV精英', '布雷达', None, '36*'),
            (91002, '英冠', '2025-26', '2025-09-21T14:00:00+00:00', '南安普敦', '牛津联队', None, '36*'),
        ],
    )
    conn.commit()

    stats = link_fivedollar_ids(conn, schedule_dir=sched_dir)
    assert stats['linked'] == 2
    assert stats['unmatched'] == 0
    rows = dict(conn.execute('SELECT titan_match_id, fivedollar_id FROM titan_corner_odds').fetchall())
    conn.close()
    assert rows == {91001: '9901', 91002: '9902'}


def test_parse_cup_schedule_js_and_link_portugal_euro_cups():
    """验证欧战杯赛 c{id}.js（瑞士轮平铺 + 两回合淘汰赛嵌套）解析与葡超/欧协联22-23 回填关联。"""
    assert resolve_leagues('葡超,欧冠,欧联,欧协联') == {23: '葡超', 103: '欧冠', 113: '欧联', 2187: '欧协联'}

    cup_js = """
    var arrTeam = [[19,'阿森纳','阿仙奴','Arsenal',''],[92,'毕尔巴鄂','畢爾包','Athletic Bilbao',''],[82,'皇马','皇馬','Real Madrid','']];
    jh["G27245A"] = [[2861142,103,-1,'2025-09-17 00:45',92,19,'0-2','0-0']];
    jh["G28324"] = [[82,19,2,3,[2963204,103,-1,'2026-04-08 03:00',82,19,'1-2','0-1'],[2963209,103,-1,'2026-04-16 03:00',19,82,'1-1','0-0']]];
    jh["S27245A"] = [[1,19,8,8,0,0,23,4]];
    """
    parsed = _parse_titan_schedule_js(cup_js, '欧冠', season='2025-2026', finished_only=True)
    assert [m['titan_match_id'] for m in parsed] == [2861142, 2963204, 2963209]
    assert parsed[0]['home_en'] == 'Athletic Bilbao' and parsed[0]['away_en'] == 'Arsenal'

    conn = sqlite3.connect(':memory:')
    ensure_titan_corner_odds(conn)
    conn.execute(
        '''CREATE TABLE fixtures (
            fixture_id INTEGER PRIMARY KEY, league_id INTEGER, kickoff_utc TEXT,
            season TEXT, status TEXT, home_team TEXT, away_team TEXT
        )'''
    )
    conn.executemany(
        'INSERT INTO fixtures VALUES (?,?,?,?,?,?,?)',
        [
            (7001, 650171110, '2025-10-05T18:00:00+00:00', '25/26', 'finished', 'Porto', 'Benfica'),
            (7002, 1796163392, '2022-10-06T19:00:00+00:00', '22/23', 'finished', 'West Ham', 'Anderlecht'),
        ],
    )
    conn.executemany(
        '''INSERT INTO titan_corner_odds
           (titan_match_id, league, season, kickoff_utc, home_team, away_team, fivedollar_id, bookmaker)
           VALUES (?,?,?,?,?,?,?,?)''',
        [
            (92001, '葡超', '2025-26', '2025-10-05T18:00:00+00:00', 'Porto', 'Benfica', None, '36*'),
            (92002, '欧协联', '2022-23', '2022-10-06T19:00:00+00:00', 'West Ham', 'Anderlecht', None, '36*'),
        ],
    )
    conn.commit()
    stats = link_fivedollar_ids(conn)
    rows = dict(conn.execute('SELECT titan_match_id, fivedollar_id FROM titan_corner_odds').fetchall())
    conn.close()
    assert stats['linked'] == 2
    assert rows == {92001: '7001', 92002: '7002'}
