"""sync_absences_tm.py 离线单元测试：HTML 解析、翻页、映射、幂等、失败保护与 CSV 导出。"""
import csv
import sqlite3
import sys
from pathlib import Path

import pytest
from requests import Response

ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / 'code'
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from ingest import sync_absences_tm as mod


SUSPENSION_HTML = """
<html><body>
<div class="box">
  <table class="items">
    <thead><tr><th>Player</th><th>Club</th><th>Reason</th><th>until</th><th>No. of matches</th></tr></thead>
    <tbody>
      <tr class="odd">
        <td>
          <table class="inline-table">
            <tr><td><a href="/oscar-zambrano/profil/spieler/893658">Óscar Zambrano</a></td></tr>
            <tr><td>Defensive Midfield</td></tr>
          </table>
        </td>
        <td><a href="/hull-city/startseite/verein/3008" title="Hull City"><img alt="Hull City" /></a></td>
        <td>Red card suspension</td>
        <td>05/12/2026</td>
        <td>2</td>
      </tr>
    </tbody>
  </table>
  <table class="items">
    <thead><tr><th>#</th><th>Club</th><th></th><th>+/-</th><th>Pts</th></tr></thead>
    <tbody><tr><td>1</td><td></td><td>Arsenal</td><td>10</td><td>28</td></tr></tbody>
  </table>
</div>
</body></html>
"""

INJURY_PAGE1_HTML = """
<html><body>
<div class="box">
  <table class="items">
    <thead><tr><th>Player/Position</th><th>Club</th><th>Injury</th><th>until</th><th>Market Value</th></tr></thead>
    <tbody>
      <tr class="odd">
        <td>
          <table class="inline-table">
            <tr><td><a href="/david-raya/profil/spieler/262749">David Raya</a></td></tr>
            <tr><td>Goalkeeper</td></tr>
          </table>
        </td>
        <td><a href="/fc-arsenal/startseite/verein/11" title="Arsenal FC"><img alt="Arsenal FC" /></a></td>
        <td>Shoulder injury</td>
        <td>04/12/2026</td>
        <td>€30.00M</td>
      </tr>
    </tbody>
  </table>
  <ul class="tm-pagination">
    <li><a href="/premier-league/verletztespieler/wettbewerb/GB1/page/2">2</a></li>
  </ul>
</div>
</body></html>
"""

INJURY_PAGE2_HTML = """
<html><body>
<div class="box">
  <table class="items">
    <thead><tr><th>Player/Position</th><th>Club</th><th>Injury</th><th>until</th><th>Market Value</th></tr></thead>
    <tbody>
      <tr class="even">
        <td>
          <table class="inline-table">
            <tr><td><a href="/unknown-player/profil/spieler/999001">Test Player</a></td></tr>
            <tr><td>Centre-Back</td></tr>
          </table>
        </td>
        <td><a href="/unknown-fc/startseite/verein/77777" title="Fallback FC"><img alt="Fallback FC" /></a></td>
        <td>Hamstring</td>
        <td>Dec 20, 2026</td>
        <td>€5.00M</td>
      </tr>
    </tbody>
  </table>
</div>
</body></html>
"""


def test_parse_absences_html_suspension_and_injury():
    susp_rows, max_p = mod.parse_absences_html(SUSPENSION_HTML, 'suspension')
    assert max_p == 1
    assert len(susp_rows) == 1
    assert susp_rows[0] == {
        'tm_player_id': '893658',
        'player_name': 'Óscar Zambrano',
        'position': 'Defensive Midfield',
        'tm_club_id': '3008',
        'club_name': 'Hull City',
        'reason': 'Red card suspension',
        'until_date': '2026-12-05',
        'matches_missed': 2,
        'market_value': None,
    }

    inj_rows, max_p2 = mod.parse_absences_html(INJURY_PAGE1_HTML, 'injury')
    assert max_p2 == 2
    assert len(inj_rows) == 1
    assert inj_rows[0]['tm_player_id'] == '262749'
    assert inj_rows[0]['until_date'] == '2026-12-04'
    assert inj_rows[0]['matches_missed'] is None
    assert inj_rows[0]['market_value'] == '€30.00M'


def test_fetch_pagination_and_failure(monkeypatch):
    pages = {
        'https://www.transfermarkt.com/premier-league/verletztespieler/wettbewerb/GB1': INJURY_PAGE1_HTML,
        'https://www.transfermarkt.com/premier-league/verletztespieler/wettbewerb/GB1/page/2': INJURY_PAGE2_HTML,
    }
    monkeypatch.setattr(mod.time, 'sleep', lambda _: None)
    monkeypatch.setattr(mod, 'get_html', lambda _sess, url, **kwargs: pages.get(url))

    rows = mod.fetch_league_absences(None, '英超', 'injury', 'verletztespieler')
    assert rows is not None
    assert [r['tm_player_id'] for r in rows] == ['262749', '999001']

    # 第 2 页异常时，整组失败以保留旧快照。
    pages['https://www.transfermarkt.com/premier-league/verletztespieler/wettbewerb/GB1/page/2'] = None
    with pytest.raises(mod.FetchFailedError, match='第 2 页'):
        mod.fetch_league_absences(None, '英超', 'injury', 'verletztespieler')


def test_save_idempotent_team_fallback_and_csv_export(tmp_path):
    db_path = tmp_path / 'test.sqlite3'
    conn = sqlite3.connect(db_path)
    mod.ensure_table(conn)
    conn.execute(
        'CREATE TABLE tm_clubs (tm_club_id TEXT PRIMARY KEY, team_id TEXT)'
    )
    conn.execute("INSERT INTO tm_clubs VALUES ('11', 'PITCH-t_arsenal')")
    conn.commit()

    team_idx = {('英超', 'fallbackfc'): {'PITCH-t_fallback'}}
    tm_map = mod.load_tm_club_map(conn)

    rows_v1, _ = mod.parse_absences_html(INJURY_PAGE1_HTML, 'injury')
    rows_v2, _ = mod.parse_absences_html(INJURY_PAGE2_HTML, 'injury')
    mod.save_snapshot(conn, '2026-11-26', '英超', 'injury', rows_v1, tm_map, team_idx, '2026-11-26T08:00:00Z')
    # 同日不同 fetched_at 保留多批次不覆盖；导出 CSV 仅输出最新批次 999001
    mod.save_snapshot(conn, '2026-11-26', '英超', 'injury', rows_v2, tm_map, team_idx, '2026-11-26T09:00:00Z')
    # 再写入一条 262749 到前一天，验证导出仅输出最新 snapshot_date
    mod.save_snapshot(conn, '2026-11-25', '英超', 'injury', rows_v1, tm_map, team_idx, '2026-11-25T09:00:00Z')

    cur = conn.execute(
        "SELECT tm_player_id, team_id, fetched_at FROM tm_absences_snapshot WHERE snapshot_date='2026-11-26' ORDER BY fetched_at"
    ).fetchall()
    assert cur == [
        ('262749', 'PITCH-t_arsenal', '2026-11-26T08:00:00Z'),
        ('999001', 'PITCH-t_fallback', '2026-11-26T09:00:00Z'),
    ]

    out_csv = tmp_path / 'out.csv'
    latest_date, count = mod.export_latest_snapshot(conn, out_csv)
    assert latest_date == '2026-11-26'
    assert count == 1

    with out_csv.open(encoding='utf-8-sig', newline='') as f:
        reader = list(csv.DictReader(f))
    assert list(reader[0].keys()) == mod.CSV_HEADERS
    assert reader[0]['伤停类型'] == '伤病'
    assert reader[0]['球队ID'] == 'PITCH-t_fallback'
    assert reader[0]['球员ID'] == '999001'
    assert reader[0]['预计复出/截止日'] == '2026-12-20'
    conn.close()


@pytest.mark.parametrize('waf_blocked', [False, True])
def test_main_failure_keeps_old_snapshot(monkeypatch, tmp_path, capsys, waf_blocked):
    db_path = tmp_path / 'main.sqlite3'
    out_csv = tmp_path / 'snap.csv'
    conn = sqlite3.connect(db_path)
    mod.ensure_table(conn)
    conn.execute(
        '''INSERT INTO tm_absences_snapshot VALUES
           ('2026-11-26', '英超', 'suspension', '100', 'Old Player', 'FW', '1',
            'Old Club', 'T1', 'Ban', '2026-12-01', 1, NULL, '2026-11-26T00:00:00Z')'''
    )
    conn.commit()
    conn.close()

    monkeypatch.setattr(mod, 'DB', db_path)
    monkeypatch.setattr(mod, 'OUT_CSV', out_csv)
    monkeypatch.setattr(mod.time, 'sleep', lambda _: None)
    monkeypatch.setattr(mod, 'load_team_names', lambda: {})

    class FakeDT:
        @classmethod
        def now(cls, _tz=None):
            from datetime import datetime, timezone
            return datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc)

    monkeypatch.setattr(mod, 'datetime', FakeDT)

    # 普通 HTTP 失败只影响一组；AWS WAF 发生后不会再请求下一组。
    fetched = []
    def fake_fetch(_sess, _lg, absence_type, _ep):
        fetched.append(absence_type)
        if absence_type == 'suspension':
            raise mod.FetchFailedError('HTTP 404')
        rows, _ = mod.parse_absences_html(INJURY_PAGE1_HTML, 'injury')
        return rows

    if waf_blocked:
        def blocked_get(_sess, url, **kwargs):
            fetched.append(url)
            response = Response()
            response.status_code = 202
            response.headers['x-amzn-waf-action'] = 'challenge'
            response._content = b''
            return response

        monkeypatch.setattr(mod.requests.Session, 'get', blocked_get)
    else:
        monkeypatch.setattr(mod, 'fetch_league_absences', fake_fetch)
    assert mod.main(['--leagues', '英超']) == 1

    conn = sqlite3.connect(db_path)
    kept = conn.execute(
        "SELECT tm_player_id FROM tm_absences_snapshot WHERE absence_type='suspension'"
    ).fetchall()
    runs = conn.execute('SELECT absence_type, status FROM tm_absences_runs ORDER BY status').fetchall()
    conn.close()
    assert kept == [('100',)]
    assert out_csv.is_file()
    summary, = [line for line in capsys.readouterr().out.splitlines() if '[TM伤停]' in line]
    assert '失败 1/2 项' in summary
    if waf_blocked:
        url, = fetched
        assert '/sperrenausfaelle/' in url
        assert runs == [('suspension', 'failed')]
        assert '未请求 1 项' in summary and 'HTTP 202' in summary and 'x-amzn-waf-action: challenge' in summary
    else:
        assert fetched == ['suspension', 'injury']
        assert runs == [('suspension', 'failed'), ('injury', 'ok')]
        assert '未请求 0 项' in summary and 'HTTP 404' in summary


def test_empty_ok_run_clears_previous_players_while_failed_run_keeps(tmp_path):
    db_path = tmp_path / 'empty_run.sqlite3'
    conn = sqlite3.connect(db_path)
    mod.ensure_table(conn)
    rows_v1, _ = mod.parse_absences_html(SUSPENSION_HTML, 'suspension')
    mod.save_snapshot(conn, '2026-11-28', '英超', 'suspension', rows_v1, {}, {}, '2026-11-28T08:00:00Z')
    # 同日稍晚成功抓到 0 人停赛，应登记 ok(0) 并清空导出，不再留用 08:00 旧停赛球员
    mod.save_snapshot(conn, '2026-11-28', '英超', 'suspension', [], {}, {}, '2026-11-28T12:00:00Z')
    # 再晚抓取失败，仍应保持 12:00 的空名单结果
    mod.record_run(conn, '2026-11-28', '2026-11-28T14:00:00Z', '英超', 'suspension', 'failed', None)

    out_csv = tmp_path / 'empty.csv'
    latest_date, count = mod.export_latest_snapshot(conn, out_csv)
    conn.close()
    assert latest_date == '2026-11-28'
    assert count == 0


def test_ensure_table_migrates_legacy_4col_pk_without_data_loss(tmp_path):
    db_path = tmp_path / 'legacy.sqlite3'
    conn = sqlite3.connect(db_path)
    conn.execute('''CREATE TABLE tm_absences_snapshot (
        snapshot_date TEXT NOT NULL, league TEXT NOT NULL, absence_type TEXT NOT NULL,
        tm_player_id TEXT NOT NULL, player_name TEXT NOT NULL, position TEXT,
        tm_club_id TEXT, club_name TEXT NOT NULL, team_id TEXT, reason TEXT,
        until_date TEXT, matches_missed INTEGER, market_value TEXT, fetched_at TEXT NOT NULL,
        PRIMARY KEY (snapshot_date, league, absence_type, tm_player_id)
    )''')
    conn.execute('''INSERT INTO tm_absences_snapshot VALUES
        ('2026-11-26', '英超', 'injury', '1', 'Player A', 'FW', '10', 'Arsenal', 'T1', 'Knock', NULL, NULL, '10m', '2026-11-26T08:00:00Z')''')
    conn.commit()
    mod.ensure_table(conn)
    mod.save_snapshot(conn, '2026-11-26', '英超', 'injury',
                      [{'tm_player_id': '1', 'player_name': 'Player A', 'club_name': 'Arsenal'}],
                      {'10': 'T1'}, {}, '2026-11-26T12:00:00Z')
    cnt = conn.execute('SELECT COUNT(*) FROM tm_absences_snapshot').fetchone()[0]
    conn.close()
    assert cnt == 2
