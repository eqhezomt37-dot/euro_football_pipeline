from datetime import datetime, timedelta, timezone
import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from core.common import SEASON_PITCH
from ingest import sync_coaches_tm as tm


def test_same_coach_normalization_and_abbreviations():
    # 去重音（解决波城 Thierry Debes / Thierry Debès 误触发）
    assert tm.same_coach('Thierry Debes', 'Thierry Debès') is True
    # 首字母缩写
    assert tm.same_coach('M. Arteta', 'Mikel Arteta') is True
    # 西班牙双姓省略与单称外号
    assert tm.same_coach('Luis Enrique', 'Luis Enrique Martínez') is True
    assert tm.same_coach('José Pacheta', 'Pacheta') is True
    # 常见昵称前缀与巴斯克语单字符拼写差异
    assert tm.same_coach('Hans-Dieter Flick', 'Hansi Flick') is True
    assert tm.same_coach('Adolf Hütter', 'Adi Hütter') is True
    assert tm.same_coach('Michél Kniat', 'Mitch Kniat') is True
    assert tm.same_coach('Ion Ansotegui', 'Ion Ansotegi') is True
    assert tm.same_coach('Jokin Arambarri', 'Jokin Aranbarri') is True
    # 不同主帅及同姓兄弟不误判
    assert tm.same_coach('John Stegeman', 'Jurgen Streppel') is False
    assert tm.same_coach('Filippo Inzaghi', 'Simone Inzaghi') is False


def test_classify_coach_status_three_branches():
    # 1. 同人稳定执教 -> 正常
    seq_ok = [('2026-10-01T15:00Z', '英超', 'm1', 'Mikel Arteta'),
              ('2026-10-08T15:00Z', '英超', 'm2', 'M. Arteta')]
    assert tm.classify_coach_status(seq_ok, [{'coach_name': 'Mikel Arteta'}], False) == ('正常', 2)

    # 2. 换帅且 TM 已更新 -> 正式换帅或官方代理
    seq_chg = [('2026-10-01T15:00Z', '英超', 'm1', 'Old Boss'),
               ('2026-10-08T15:00Z', '英超', 'm2', 'New Boss')]
    assert tm.classify_coach_status(seq_chg, [{'coach_name': 'New Boss'}], True) == ('正式换帅或官方代理', 1)

    # 3. TM 未变且仅偶发 1 场不同 -> 临场代班（停赛/病缺助教代班）
    assert tm.classify_coach_status(seq_chg, [{'coach_name': 'Old Boss'}], False) == ('临场代班', 1)

    # 4. TM 未变但连续 >= 2 场均为另一人 -> 待核实代理主帅/TM延迟
    seq_interim = [
        ('2026-10-01T15:00Z', '英超', 'm1', 'Old Boss'),
        ('2026-10-08T15:00Z', '英超', 'm2', 'Caretaker X'),
        ('2026-10-15T15:00Z', '英超', 'm3', 'Caretaker X'),
    ]
    assert tm.classify_coach_status(seq_interim, [{'coach_name': 'Old Boss'}], False) == ('待核实代理主帅/TM延迟', 2)


def test_sync_coach_changes_triggers_and_cooldown(monkeypatch, tmp_path):
    conn = sqlite3.connect(tmp_path / 'pitch_coaches.sqlite3')
    tm.ensure_tables(conn)
    conn.execute('''CREATE TABLE context_raw (
        source TEXT NOT NULL, competition TEXT NOT NULL, season TEXT NOT NULL,
        match_id TEXT NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL, fetched_at TEXT NOT NULL,
        PRIMARY KEY (source, competition, season, match_id, kind)
    )''')
    now = datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc)

    # 3 支测试俱乐部：C1 正常无变动；C2 换帅触发刷新且更新 TM；C3 跨源不一致但在 72h 冷却期内
    conn.executemany(
        'INSERT INTO tm_clubs (tm_club_id, club_name, leagues, seasons, club_slug, fetched_at, team_id) VALUES (?,?,?,?,?,?,?)',
        [
            ('1', 'Club One', '英超', '2026-27', 'club-one', now.isoformat(), 'T1'),
            ('2', 'Club Two', '英超', '2026-27', 'club-two', now.isoformat(), 'T2'),
            ('3', 'Club Three', '英超', '2026-27', 'club-three', now.isoformat(), 'T3'),
        ],
    )
    conn.executemany(
        'INSERT INTO tm_coach_tenures VALUES (?,?,?,?,?,?,?,?,?,?,?)',
        [
            ('1', 'c10', 'Coach A', None, '2025-07-01', None, 500, 50, 2.0, 1, '2026-11-20T00:00:00+00:00'),
            ('2', 'c20', 'Old Two', None, '2025-07-01', None, 500, 50, 1.2, 1, '2026-11-20T00:00:00+00:00'),
            ('3', 'c30', 'Old Three', None, '2025-07-01', None, 500, 50, 1.1, 1, '2026-11-20T00:00:00+00:00'),
        ],
    )
    # C3 24 小时前刚刷新过 -> 处于 72h 冷却期内
    conn.execute(
        'INSERT INTO tm_coach_sync_log VALUES (?,?,?,?)',
        ('3', (now - timedelta(hours=24)).isoformat(), '跨源不一致', 'ok'),
    )

    def add_match(mid, kickoff, hid, hname, hcoach, aid, aname, acoach):
        conn.execute(
            'INSERT INTO context_raw VALUES (?,?,?,?,?,?,?)',
            ('PitchAPI', '英超', SEASON_PITCH, mid, 'fixture',
             json.dumps({'id': mid, 'time_utc': kickoff,
                         'home_team': {'id': hid, 'name': hname},
                         'away_team': {'id': aid, 'name': aname}}), now.isoformat()),
        )
        conn.execute(
            'INSERT INTO context_raw VALUES (?,?,?,?,?,?,?)',
            ('PitchAPI', '英超', SEASON_PITCH, mid, 'coach',
             json.dumps({'match_id': mid,
                         'home_team': {'id': hid, 'name': hname},
                         'away_team': {'id': aid, 'name': aname},
                         'home': {'coach': hcoach}, 'away': {'coach': acoach}}), now.isoformat()),
        )

    add_match('m1', '2026-11-15T15:00:00Z', 'p1', 'Club One', 'Coach A', 'p2', 'Club Two', 'Old Two')
    add_match('m2', '2026-11-22T15:00:00Z', 'p1', 'Club One', 'Coach A', 'p2', 'Club Two', 'New Two')
    add_match('m3', '2026-11-16T15:00:00Z', 'p3', 'Club Three', 'Interim Three', 'p1', 'Club One', 'Coach A')
    add_match('m4', '2026-11-23T15:00:00Z', 'p3', 'Club Three', 'Interim Three', 'p1', 'Club One', 'Coach A')

    monkeypatch.setattr(tm, 'load_display_names', lambda: (
        {'T1': '一队', 'T2': '二队', 'T3': '三队'},
        {('PitchAPI', 'p1'): {'T1'}, ('PitchAPI', 'p2'): {'T2'}, ('PitchAPI', 'p3'): {'T3'}},
        {},
    ))
    monkeypatch.setattr(tm, 'sync_club_mapping', lambda _conn: {'1': 'T1', '2': 'T2', '3': 'T3'})
    monkeypatch.setattr(tm, 'write_csv', lambda *a, **kw: None)

    fetched = []

    def fake_fetch(session, _conn, cid, slug, cname):
        fetched.append(cid)
        # 模拟 C2 刷新后 TM 现任已变为 New Two（新主帅 ID c21）
        _conn.execute('UPDATE tm_coach_tenures SET is_current=0, end_date=? WHERE tm_club_id=?', ('2026-11-18', cid))
        _conn.execute(
            'INSERT INTO tm_coach_tenures VALUES (?,?,?,?,?,?,?,?,?,?,?)',
            (cid, 'c21', 'New Two', None, '2026-11-19', None, 5, 1, 3.0, 1, now.isoformat()),
        )
        return True

    monkeypatch.setattr(tm, 'fetch_club_tenures', fake_fetch)
    audit, failures = tm.sync_coach_changes(conn, now_dt=now, cooldown_hours=72)
    assert failures == []
    # 仅 C2 触发实际抓取；C1 无变动不抓，C3 在 72h 冷却期内跳过
    assert fetched == ['2']
    by_id = {r['TM俱乐部ID']: r for r in audit}
    assert by_id['1']['状态'] == '正常' and by_id['1']['本次是否刷新TM'] is False
    assert by_id['2']['状态'] == '正式换帅或官方代理' and by_id['2']['需补拉新主帅履历'] is True
    assert by_id['3']['状态'] == '待核实代理主帅/TM延迟' and '冷却跳过' in by_id['3']['触发原因']


def test_five_seasons_config_and_incremental_backfill(monkeypatch, tmp_path):
    # 1. 验证 5 季配置与礼貌请求间隔 >= 1.5s
    assert tm.SEASONS == (
        ('2022-23', 2022),
        ('2023-24', 2023),
        ('2024-25', 2024),
        ('2025-26', 2025),
        ('2026-27', 2026),
    )
    assert tm.REQUEST_SLEEP >= 1.5

    # 2. 验证增量补抓只抓 tm_clubs 中尚不存在的新增俱乐部，并合并老俱乐部 seasons
    conn = sqlite3.connect(tmp_path / 'backfill.sqlite3')
    tm.ensure_tables(conn)
    conn.execute(
        'INSERT INTO tm_clubs VALUES (?,?,?,?,?,?,?)',
        ('1', 'Existing Club', '英超', '2025-26|2026-27', 'existing-club', '2026-11-20T00:00:00+00:00', 'T1'),
    )
    monkeypatch.setattr(tm.time, 'sleep', lambda *_a, **_kw: None)
    monkeypatch.setattr(tm, 'LEAGUES', {'英超': ('premier-league', 'GB1')})
    monkeypatch.setattr(tm, 'sync_club_mapping', lambda _conn: {'1': 'T1', '99': 'T99'})
    monkeypatch.setattr(tm, 'export_csv', lambda _conn: None)

    def fake_fetch_clubs(_session, league, slug, code, season_label, season_id):
        if season_label == '2022-23':
            return [('1', 'Existing Club', 'existing-club'), ('99', 'Relegated Old Club', 'relegated-old')]
        return []

    fetched_tenures = []

    def fake_fetch_tenures(_session, _conn, cid, slug, cname):
        fetched_tenures.append(cid)
        return True

    monkeypatch.setattr(tm, 'fetch_league_clubs', fake_fetch_clubs)
    monkeypatch.setattr(tm, 'fetch_club_tenures', fake_fetch_tenures)

    res = tm.sync_backfill_clubs(conn, session=None, refresh=False, seasons=(('2022-23', 2022),))
    assert fetched_tenures == ['99']
    assert res['new_clubs'] == 1
    assert res['mapped_new'] == 1
    assert res['failures'] == []
    seasons_row = conn.execute('SELECT seasons FROM tm_clubs WHERE tm_club_id=?', ('1',)).fetchone()[0]
    assert seasons_row == '2022-23|2025-26|2026-27'


def test_get_html_stops_on_human_verification_and_429(monkeypatch):
    class DummyResp:
        def __init__(self, status_code, text='', headers=None):
            self.status_code = status_code
            self.text = text
            self.headers = headers or {}

    class DummySession:
        def __init__(self, status_code, text='', headers=None):
            self.status_code = status_code
            self.text = text
            self.headers = headers
            self.calls = 0

        def get(self, url, timeout=None):
            self.calls += 1
            return DummyResp(self.status_code, self.text, self.headers)

    monkeypatch.setattr(tm.time, 'sleep', lambda *_a, **_kw: None)

    s_405 = DummySession(405, '<title>Human Verification</title>')
    with pytest.raises(tm.FetchBlockedError):
        tm.get_html(s_405, 'https://example.com')
    assert s_405.calls == 1

    s_429 = DummySession(429, 'rate limit')
    with pytest.raises(tm.FetchBlockedError):
        tm.get_html(s_429, 'https://example.com')
    assert s_429.calls == 4

    s_202 = DummySession(202, headers={'x-amzn-waf-action': 'challenge'})
    with pytest.raises(tm.FetchBlockedError, match='HTTP 202.*challenge'):
        tm.get_html(s_202, 'https://example.com')
    assert s_202.calls == 1

    s_503 = DummySession(503)
    with pytest.raises(tm.FetchFailedError, match='HTTP 503'):
        tm.get_html(s_503, 'https://example.com', raise_on_failure=True)
    assert s_503.calls == 4


def league_page(*changes):
    # 实页俱乐部列为带 title 的队徽链接，离任人和继任人各在独立列。
    rows = ['<tr><td colspan="7">Change(s) in coach during the season</td></tr>']
    for cid, slug, cname, date, coach in changes:
        successor = f'<a href="/successor/profil/trainer/22">{coach}</a> Manager' if coach else '-'
        rows.append(f'<tr><td><a href="/{slug}/mitarbeiterhistorie/verein/{cid}/saison_id/2026" '
                    f'title="{cname}"><img></a></td><td><a href="/old/profil/trainer/20">Old Coach</a></td>'
                    f'<td>10</td><td>{date}</td><td>123</td><td>{successor}</td><td>11</td></tr>')
    return '<table class="items"><tbody>' + ''.join(rows) + '</tbody></table>'


def test_parse_league_coach_changes_latest_per_club():
    html = league_page(
        ('1', 'club-one', 'Club One', '12/09/2026', 'Previous Coach'),
        ('2', 'club-two', 'Club Two', '25/10/2026', 'Míchel New'),
        ('1', 'club-one', 'Club One', '01/11/2026', 'Current Coach'),
        ('3', 'club-three', 'Club Three', '12/09/2026', 'Previous Three'),
        ('3', 'club-three', 'Club Three', '03/11/2026', ''),
    ) + '<table class="items"><tbody><tr><td>1</td><td><a href="/arsenal/spielplan/verein/11">Arsenal</a></td></tr></tbody></table>'
    assert tm.parse_league_coach_changes(html) == [
        ('1', 'club-one', 'Club One', 'Current Coach'),
        ('2', 'club-two', 'Club Two', 'Míchel New'),
    ]


@pytest.fixture
def league_db(tmp_path, monkeypatch):
    monkeypatch.setattr(tm.time, 'sleep', lambda _: None)
    conn = sqlite3.connect(tmp_path / 'league.sqlite3')
    tm.ensure_tables(conn)
    with conn:
        conn.executemany('INSERT INTO tm_coach_tenures VALUES (?,?,?,?,?,?,?,?,?,?,?)', [
            ('1', '10', 'Mikel Arteta', None, '2025-07-01', None, 500, 50, 2.0, 1, 'old'),
            ('2', '20', 'Old Two', None, '2025-07-01', None, 501, 51, 1.2, 1, 'old'),
        ])
    yield conn
    conn.close()


@pytest.mark.parametrize('dry_run', [False, True])
def test_sync_league_changes_skips_club_pages(league_db, tmp_path, monkeypatch, dry_run):
    leagues = []

    def fake_html(_session, url, *, raise_on_failure):
        assert raise_on_failure
        leagues.append(url.rsplit('/', 1)[-1])
        return league_page(('1', 'club-one', 'Club One', '12/09/2026', 'M. Arteta'),
                           ('2', 'club-two', 'Club Two', '12/09/2026', 'New Two' if dry_run else 'Old Two'))

    def unexpected_write(*_args):
        pytest.fail('本次扫描不应抓单队或导出 CSV')

    monkeypatch.setattr(tm, 'get_html', fake_html)
    monkeypatch.setattr(tm, 'fetch_club_tenures', unexpected_write)
    monkeypatch.setattr(tm, 'export_csv', unexpected_write)
    path = tmp_path / 'delta.json'
    result = tm.sync_league_changes(league_db, session=object(), changed_out=path, dry_run=dry_run)
    assert leagues == ['GB1', 'ES1', 'L1', 'IT1', 'FR1']
    assert result == {'candidates': int(dry_run), 'updated': 0, 'failures': []}
    assert json.loads(path.read_text(encoding='utf-8-sig'))['clubs'] == {}


def test_sync_league_changes_exports_full_tenures(league_db, tmp_path, monkeypatch):
    calls = []
    history = '''<table class="items"><tbody>
      <tr><td><a href="/old-two/profil/trainer/20">Old Two</a></td><td>Manager</td>
        <td>01/07/2025</td><td>12/11/2026</td><td>499</td><td>50</td></tr>
      <tr><td><a href="/new-two/profil/trainer/22">New Two</a></td><td>Manager</td>
        <td>13/11/2026</td><td>-</td><td>5</td><td>1</td></tr>
    </tbody></table>'''

    def fake_html(_session, url, **_kwargs):
        calls.append(url)
        if '/trainerwechsel/' in url:
            return league_page(('1', 'club-one', 'Club One', '12/11/2026', 'M. Arteta'),
                               ('2', 'club-two', 'Club Two', '12/11/2026', 'New Two'))
        return history

    exports = []
    monkeypatch.setattr(tm, 'get_html', fake_html)
    monkeypatch.setattr(tm, 'export_csv', exports.append)
    path = tmp_path / 'runtime' / 'delta.json'
    now = datetime(2026, 12, 8, tzinfo=timezone.utc)
    result = tm.sync_league_changes(league_db, session=object(), leagues=['英超'], now_dt=now, changed_out=path)
    assert result == {'candidates': 1, 'updated': 1, 'failures': []}
    assert calls == [f'{tm.BASE}/premier-league/trainerwechsel/wettbewerb/GB1',
                     f'{tm.BASE}/club-two/mitarbeiterhistorie/verein/2']
    assert exports == [league_db]
    assert path.read_bytes().startswith(b'\xef\xbb\xbf')
    payload = json.loads(path.read_text(encoding='utf-8-sig'))
    rows = league_db.execute("SELECT * FROM tm_coach_tenures WHERE tm_club_id='2' ORDER BY start_date").fetchall()
    assert payload == {'updated_at': now.isoformat(), 'clubs': {'2': [list(r) for r in rows]}}
    assert [(row[2], row[5], row[9]) for row in rows] == [('Old Two', '2026-11-12', 0), ('New Two', None, 1)]


@pytest.mark.parametrize('block_club', [False, True])
def test_sync_league_changes_stops_on_waf(league_db, tmp_path, monkeypatch, block_club):
    calls = []

    def fake_html(_session, url, **_kwargs):
        calls.append(url.rsplit('/', 1)[-1])
        if block_club and '/trainerwechsel/' in url:
            return league_page(('1', 'club-one', 'Club One', '12/09/2026', 'New One'),
                               ('2', 'club-two', 'Club Two', '12/09/2026', 'New Two'))
        raise tm.FetchBlockedError('AWS WAF')

    monkeypatch.setattr(tm, 'get_html', fake_html)
    path = tmp_path / 'delta.json'
    result = tm.sync_league_changes(league_db, session=object(), leagues=['英超', '西甲'], changed_out=path)
    assert calls == (['GB1', 'ES1', '1'] if block_club else ['GB1'])
    assert result['failures'] == [('Club One (1)' if block_club else '英超', '风控安全停止：AWS WAF')]
    assert result['updated'] == 0
    assert json.loads(path.read_text(encoding='utf-8-sig'))['clubs'] == {}


def test_import_coach_delta_replaces_only_listed_clubs(league_db, tmp_path):
    path = tmp_path / 'delta.json'
    other = league_db.execute("SELECT * FROM tm_coach_tenures WHERE tm_club_id='1'").fetchone()
    new = ('2', '22', 'New Two', None, '2026-11-13', None, 5, 1, 3.0, 1, 'new')
    path.write_text(json.dumps({'clubs': {'2': [new]}}), encoding='utf-8-sig')
    for _ in range(2):
        assert tm.import_coach_delta_json(league_db, path) == {'clubs': 1, 'rows': 1}
        assert league_db.execute('SELECT * FROM tm_coach_tenures ORDER BY tm_club_id').fetchall() == [other, new]

    path.write_text(json.dumps({'clubs': {'2': [other]}}), encoding='utf-8-sig')
    with pytest.raises(ValueError, match='俱乐部 ID 不符'):
        tm.import_coach_delta_json(league_db, path)
    assert league_db.execute('SELECT * FROM tm_coach_tenures ORDER BY tm_club_id').fetchall() == [other, new]
