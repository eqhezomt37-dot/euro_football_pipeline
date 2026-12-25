import json
import sqlite3
from datetime import datetime as real_datetime

from ingest import sync_espn_context as sync


def test_caches_completed_matches_and_retries_missing_rosters(tmp_path, monkeypatch):
    monkeypatch.setattr(sync, 'DB', tmp_path / 'test.sqlite3')
    monkeypatch.setattr(sync, 'ROOT', tmp_path)
    monkeypatch.setattr(sync, 'COMPETITIONS', {'杯赛': 'cup'})

    class Clock(real_datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 8, 31, tzinfo=tz)

    monkeypatch.setattr(sync, 'datetime', Clock)
    with sqlite3.connect(sync.DB) as conn:
        conn.execute('CREATE TABLE source_raw (source TEXT, season TEXT, payload TEXT)')
        payload = {'event': {'competitions': [{'competitors': [{'id': 'club'}]}]}}
        conn.execute('INSERT INTO source_raw VALUES (?,?,?)', ('ESPN', '26/27', json.dumps(payload)))

    calls = []
    incomplete = [False]
    def get(url, params, timeout):
        calls.append((url, params))
        class Response:
            def raise_for_status(self):
                pass
            def json(self):
                if url.endswith('scoreboard'):
                    def event(mid, team, completed=True):
                        return {'id': mid, 'status': {'type': {'completed': completed}},
                                'competitions': [{'competitors': [{'team': {'id': team}}]}]}
                    return {'events': [event('1', 'club'), event('2', 'other'), event('3', 'club', False)]}
                player = {'athlete': {'id': 'p1', 'displayName': 'Player'}, 'starter': True}
                return {'rosters': [{'roster': [player]}, {'roster': [] if incomplete[0] else [player]}]}
        return Response()

    monkeypatch.setattr(sync.requests, 'get', get)
    assert sync.main() == 0
    with sqlite3.connect(sync.DB) as conn:
        # 所有赛程都会入库，已完赛场次拉取 summary 与 referee，未完赛不拉 summary
        rows = conn.execute('SELECT match_id,kind FROM context_raw ORDER BY match_id,kind').fetchall()
        assert ('1', 'fixture') in rows and ('1', 'summary') in rows
        assert ('2', 'fixture') in rows and ('2', 'summary') in rows
        assert ('3', 'fixture') in rows and ('3', 'summary') not in rows
    assert len(list((tmp_path / 'output' / '赛程与阵容').glob('*.csv'))) == 2
    calls.clear()
    assert sync.main() == 0
    # 已缓存 summary 且无裁判时，完赛场次仅因缺裁判会在 7 天冷却后重试，不会重复拉完赛名单
    assert any(url.endswith('scoreboard') for url, _ in calls)
    with sqlite3.connect(sync.DB) as conn:
        conn.execute("DELETE FROM context_raw WHERE kind='summary'")
    incomplete[0] = True
    assert sync.main() == 0
    with sqlite3.connect(sync.DB) as conn:
        assert conn.execute("SELECT COUNT(*) FROM context_raw WHERE kind='summary'").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM context_raw WHERE kind='summary_missing'").fetchone()[0] == 2
    incomplete[0] = False
    with sqlite3.connect(sync.DB) as conn:
        conn.execute("DELETE FROM context_raw WHERE kind='summary_missing'")
    assert sync.main() == 0
    with sqlite3.connect(sync.DB) as conn:
        assert conn.execute("SELECT COUNT(*) FROM context_raw WHERE kind='summary'").fetchone()[0] == 2


def test_seals_old_missing_ref_and_roster_and_limits_month_window(tmp_path, monkeypatch):
    monkeypatch.setattr(sync, 'DB', tmp_path / 'seal.sqlite3')
    monkeypatch.setattr(sync, 'ROOT', tmp_path)
    monkeypatch.setattr(sync, 'COMPETITIONS', {'杯赛': 'cup'})

    class Clock(real_datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 11, 20, 12, 0, tzinfo=tz)

    monkeypatch.setattr(sync, 'datetime', Clock)

    # 预置：已有赛事记录 + 一场 30 天前完赛且赛后 5 天复查过仍无裁判/无名单的旧场（应封存）
    # + 一场 30 天前完赛但仅在开赛当天查过的旧场（未满 3 天复查守卫，仍应复查一次）
    with sqlite3.connect(sync.DB) as conn:
        conn.execute('''CREATE TABLE context_raw (
            source TEXT NOT NULL, competition TEXT NOT NULL, season TEXT NOT NULL,
            match_id TEXT NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL, fetched_at TEXT NOT NULL,
            PRIMARY KEY (source, competition, season, match_id, kind))''')
        old_fixture = {'id': 'old_sealed', 'date': '2026-10-10T14:00:00Z',
                       'status': {'type': {'name': 'STATUS_FULL_TIME', 'completed': True}}}
        early_checked = {'id': 'old_early', 'date': '2026-10-10T14:00:00Z',
                         'status': {'type': {'name': 'STATUS_FULL_TIME', 'completed': True}}}
        conn.executemany('INSERT INTO context_raw VALUES (?,?,?,?,?,?,?)', [
            ('ESPN', '杯赛', sync.SEASON, 'old_sealed', 'fixture', json.dumps(old_fixture), '2026-10-15T14:00:00+00:00'),
            ('ESPN', '杯赛', sync.SEASON, 'old_sealed', 'referee',
             json.dumps({'referee': None, 'finished': True}), '2026-10-15T14:00:00+00:00'),
            ('ESPN', '杯赛', sync.SEASON, 'old_sealed', 'summary_missing', '{}', '2026-10-15T14:00:00+00:00'),
            ('ESPN', '杯赛', sync.SEASON, 'old_early', 'fixture', json.dumps(early_checked), '2026-10-10T20:00:00+00:00'),
            ('ESPN', '杯赛', sync.SEASON, 'old_early', 'referee',
             json.dumps({'referee': None, 'finished': True}), '2026-10-10T20:00:00+00:00'),
            ('ESPN', '杯赛', sync.SEASON, 'old_early', 'summary_missing', '{}', '2026-10-10T20:00:00+00:00'),
        ])

    calls = []
    def fake_get(url, params, timeout):
        calls.append((url, dict(params or {})))
        class Resp:
            def raise_for_status(self):
                pass
            def json(self):
                if url.endswith('scoreboard'):
                    return {'events': []}
                return {'rosters': []}
        return Resp()

    monkeypatch.setattr(sync.requests, 'get', fake_get)
    assert sync.main(full=False) == 0
    board_months = sorted(p['dates'] for u, p in calls if u.endswith('scoreboard'))
    assert board_months == ['202610', '202611', '202612', '202701']
    summary_ids = [p['event'] for u, p in calls if u.endswith('summary')]
    assert 'old_sealed' not in summary_ids
    assert 'old_early' in summary_ids

    # full=True 扫全季 12 个月并重查已封存场次
    calls.clear()
    assert sync.main(full=True) == 0
    assert len([p for u, p in calls if u.endswith('scoreboard')]) == 12
    assert 'old_sealed' in [p['event'] for u, p in calls if u.endswith('summary')]


def test_compact_event_preserves_competitors_and_cup_scores():
    raw_event = {
        'id': '401859852',
        'date': '2026-04-18T19:00Z',
        'name': 'Real Sociedad at Atletico Madrid',
        'status': {'type': {'name': 'STATUS_FINAL_PEN', 'completed': True, 'detail': 'FT - Pens', 'shortDetail': 'FT-P'}},
        'competitions': [{
            'name': 'Copa del Rey',
            'competitors': [
                {'id': '1068', 'homeAway': 'home', 'score': '1', 'shootoutScore': '4', 'winner': True,
                 'team': {'id': '1068', 'displayName': 'Atletico Madrid', 'abbreviation': 'ATM'}},
                {'id': '89', 'homeAway': 'away', 'score': '1', 'shootoutScore': '3', 'winner': False,
                 'team': {'id': '89', 'displayName': 'Real Sociedad', 'abbreviation': 'RSO'}},
            ],
        }],
    }
    comp = sync.compact_event(raw_event)
    assert comp['status']['type']['detail'] == 'FT - Pens'
    comps = comp['competitions'][0]['competitors']
    assert len(comps) == 2
    assert comps[0]['team']['id'] == '1068' and comps[0]['shootoutScore'] == '4'
    assert comps[1]['score'] == '1' and comps[1]['winner'] is False


def test_select_pre_window_matches_limits_per_team_and_excludes_future():
    from datetime import date

    events = {
        '英超': {
            f'm{i}': {
                'id': f'm{i}',
                'date': f'2025-10-{i:02d}T15:00:00Z',
                'status': {'type': {'completed': True}},
                'competitions': [{'competitors': [{'id': '1'}, {'id': '2'}]}],
            }
            for i in range(1, 9)
        }
    }
    # 加入一场落在窗口开始日当天与窗口后的比赛（均不应被选中）
    events['英超']['m_on'] = {
        'id': 'm_on', 'date': '2025-10-10T15:00:00Z',
        'status': {'type': {'completed': True}},
        'competitions': [{'competitors': [{'id': '1'}, {'id': '2'}]}],
    }
    windows = [(date(2025, 10, 10), date(2025, 10, 18), '10月窗')]
    picked = sync.select_pre_window_matches(events, windows, limit_per_team=3)
    assert picked == {('英超', 'm6'), ('英超', 'm7'), ('英超', 'm8')}


def test_uefa_competitions_and_season_comp_filters(tmp_path, monkeypatch):
    assert sync.COMPETITIONS['欧冠'] == 'uefa.champions'
    assert sync.COMPETITIONS['欧联'] == 'uefa.europa'
    assert sync.COMPETITIONS['欧协联'] == 'uefa.europa.conf'

    monkeypatch.setattr(sync, 'DB', tmp_path / 'uefa.sqlite3')
    monkeypatch.setattr(sync, 'ROOT', tmp_path)

    calls = []

    def fake_get(url, params, timeout):
        calls.append((url, dict(params or {})))

        class Resp:
            def raise_for_status(self):
                pass

            def json(self):
                if url.endswith('scoreboard'):
                    return {'events': [{'id': 'e1', 'date': '2025-09-18T19:00:00Z',
                                        'status': {'type': {'completed': True}}}]}
                player = {'athlete': {'id': 'a1', 'displayName': 'Player'}, 'starter': True}
                return {'rosters': [{'roster': [player]}, {'roster': [player]}]}

        return Resp()

    monkeypatch.setattr(sync.requests, 'get', fake_get)
    assert sync.main(seasons='2025-26', comps='欧冠') == 0
    assert all('uefa.champions' in u for u, _ in calls)
    with sqlite3.connect(sync.DB) as conn:
        kinds = {r[0] for r in conn.execute(
            "SELECT kind FROM context_raw WHERE source='ESPN' AND competition='欧冠' AND season='2025-26' AND match_id='e1'"
        )}
        assert {'fixture', 'summary', 'referee'} <= kinds
    # 幂等重跑：已入库 summary 不再重复请求
    calls.clear()
    assert sync.main(seasons='2025-26', comps='欧冠') == 0
    assert not any(u.endswith('summary') for u, _ in calls)
