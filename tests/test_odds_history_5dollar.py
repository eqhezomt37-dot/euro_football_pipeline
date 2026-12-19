import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
import ssl

import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))

from core.common import ensure_fixture_odds_history  # noqa: E402
from ingest.sync_odds_history_5dollar import (  # noqa: E402
    CORE_MARKETS,
    FAST_MARKETS,
    DEFAULT_PER_PAGE,
    HistoryClient,
    MARKET_KEYS,
    _fetch_market,
    _parse_markets,
    _read_fixture_ids,
    _resolve_league_ids,
    _safe_error_label,
    load_cutoff_market_quotes,
    resolve_early_cutoff_utc,
    extract_snapshot_at_cutoff,
    sync_history,
    sync_seasons,
)


def _utc_for_bjt(value):
    local = datetime.fromisoformat(value).replace(tzinfo=timezone(timedelta(hours=8)))
    return local.astimezone(timezone.utc).isoformat().replace('+00:00', 'Z')


@pytest.mark.parametrize(('local', 'expected', 'status'), [
    ('2026-08-10T11:59:00', '2026-08-09T11:00:00Z', 'covered'),
    ('2026-08-10T12:00:00', None, 'pre_1900_kickoff'),
    ('2026-08-10T18:59:00', None, 'pre_1900_kickoff'),
    ('2026-08-10T19:00:00', '2026-08-10T11:00:00Z', 'covered'),
    ('2026-08-11T03:00:00', '2026-08-10T11:00:00Z', 'covered'),
    ('2026-08-11T11:59:00', '2026-08-10T11:00:00Z', 'covered'),
])
def test_resolve_early_cutoff_sales_day_edges(local, expected, status):
    assert resolve_early_cutoff_utc(_utc_for_bjt(local)) == (expected, status)


def test_extract_snapshot_never_reads_after_cutoff():
    ticks = [
        {'minute': None, 'recorded_at': '2026-08-10T10:59:59Z', 'line': 2.5},
        {'minute': None, 'recorded_at': '2026-08-10T11:00:00Z', 'line': 2.75},
        {'minute': None, 'recorded_at': '2026-08-10T11:00:01Z', 'line': 3},
        {'minute': 1, 'recorded_at': '2026-08-10T10:59:59Z', 'line': 4},
    ]
    assert extract_snapshot_at_cutoff(ticks, '2026-08-10T11:00:00Z') == ticks[1]
    assert extract_snapshot_at_cutoff(ticks[2:], '2026-08-10T11:00:00Z') is None


class FakeClient:
    def __init__(self, pages):
        self.pages = pages
        self.calls = 0
        self.min_interval = 1.58

    def get(self, path, **params):
        self.calls += 1
        page = params['page']
        self.pages.seen.append((path, params.copy()))
        return self.pages.responses[page]


class Pages:
    def __init__(self, responses):
        self.responses = responses
        self.seen = []


def test_history_client_retries_ssleof_with_a_fresh_session(monkeypatch):
    sessions = []

    class Response:
        status_code = 200
        headers = {}
        text = ''
        ok = True

        @staticmethod
        def json():
            return {'success': 1, 'data': {'ticks': []}, 'pagination': {'has_more': False}}

    def fake_get(session, url, params=None, timeout=None):
        sessions.append(session)
        if len(sessions) == 1:
            raise ssl.SSLEOFError('mocked EOF')
        return Response()

    monkeypatch.setattr(requests.Session, 'get', fake_get)
    monkeypatch.setattr('ingest.sync_odds_history_5dollar.time.sleep', lambda _: None)
    client = HistoryClient('test-only-placeholder', min_interval=0)
    assert client.get('/fixtures/1/odds/history', market='asian')['success'] == 1
    assert len(sessions) == 2
    assert sessions[0] is not sessions[1]


def test_fetch_market_combines_pages_deduplicates_and_filters_live_ticks():
    first = {'minute': None, 'recorded_at': '2026-08-10T10:00:00Z', 'line': 2.5}
    duplicate = dict(first)
    live = {'minute': 3, 'recorded_at': '2026-08-10T10:01:00Z', 'line': 2.5}
    later = {'minute': None, 'recorded_at': '2026-08-10T10:02:00Z', 'line': 2.75}
    pages = Pages({
        1: {'data': {'bookmaker': {'slug': 'bet365'}, 'ticks': [first, live]},
            'pagination': {'has_more': True}},
        2: {'data': {'bookmaker': {'slug': 'bet365'}, 'ticks': [duplicate, later]},
            'pagination': {'has_more': False}},
    })
    ticks, complete, page_count = _fetch_market(FakeClient(pages), 12, 'asian', 'bet365', None, False)
    assert [tick['recorded_at'] for tick in ticks] == [first['recorded_at'], later['recorded_at']]
    assert complete is True
    assert page_count == 2
    assert [call[1]['per_page'] for call in pages.seen] == [DEFAULT_PER_PAGE, DEFAULT_PER_PAGE]


def test_fetch_market_default_reads_all_pages_even_after_cutoff():
    pages = Pages({
        1: {'data': {'ticks': [{'minute': None, 'recorded_at': '2026-08-10T12:00:00Z'}]},
            'pagination': {'has_more': True}},
        2: {'data': {'ticks': []}, 'pagination': {'has_more': False}},
    })
    ticks, complete, page_count = _fetch_market(FakeClient(pages), 12, 'asian', 'bet365',
                                                 '2026-08-10T11:00:00Z', False)
    assert len(ticks) == 1
    assert complete is True
    assert page_count == 2
    assert len(pages.seen) == 2


def test_optional_cutoff_stop_marks_market_incomplete():
    pages = Pages({
        1: {'data': {'ticks': [
            {'minute': None, 'recorded_at': '2026-08-10T12:00:00Z'},
            {'minute': None, 'recorded_at': '2026-08-10T12:01:00Z'},
        ]}, 'pagination': {'has_more': True}},
    })
    _, complete, page_count = _fetch_market(FakeClient(pages), 12, 'asian', 'bet365',
                                             '2026-08-10T11:00:00Z', True)
    assert complete is False
    assert page_count == 1
    assert len(pages.seen) == 1


def _memory_db():
    conn = sqlite3.connect(':memory:')
    conn.row_factory = sqlite3.Row
    conn.execute('CREATE TABLE fixtures (fixture_id INTEGER PRIMARY KEY, season TEXT, status TEXT, league_id INTEGER, kickoff_utc TEXT)')
    ensure_fixture_odds_history(conn)
    return conn


def test_fixture_id_file_preserves_int64_and_rejects_empty_or_duplicate(tmp_path):
    ids_path = tmp_path / 'fixture_ids.txt'
    ids_path.write_text('\ufeff# approved fixtures\n3308019339\n4294967295\n', encoding='utf-8')
    assert _read_fixture_ids(ids_path) == (3308019339, 4294967295)

    ids_path.write_text('  \n# no IDs\n', encoding='utf-8')
    with pytest.raises(ValueError, match='白名单为空'):
        _read_fixture_ids(ids_path)

    ids_path.write_text('3308019339\n3308019339\n', encoding='utf-8')
    with pytest.raises(ValueError, match='重复 ID'):
        _read_fixture_ids(ids_path)

    ids_path.write_text('9223372036854775808\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Int64'):
        _read_fixture_ids(ids_path)


def test_fixture_id_allowlist_fetches_only_exact_finished_ids():
    conn = _memory_db()
    conn.executemany('INSERT INTO fixtures VALUES (?,?,?,?,?)', [
        (3308019339, '26/27', 'finished', 4160026622, '2026-08-10T14:00:00Z'),
        (2716010485, '26/27', 'finished', 4160026622, '2026-08-10T14:00:00Z'),
        (4294967295, '26/27', 'finished', 4160026622, '2026-08-10T15:00:00Z'),
    ])
    pages = Pages({1: {'data': {'bookmaker': {'slug': 'bet365'}, 'ticks': []},
                   'pagination': {'has_more': False}}})
    client = FakeClient(pages)

    result = sync_history(
        conn, client, markets=('asian',), workers=1,
        fixture_ids=(3308019339,),
    )

    assert result['matches'] == 1
    assert result['saved'] == 1
    assert client.calls == 1
    assert pages.seen[0][0] == '/fixtures/3308019339/odds/history'
    assert conn.execute('SELECT fixture_id FROM fixture_odds_history').fetchone()[0] == 3308019339


def test_fixture_id_allowlist_fails_closed_before_requests():
    conn = _memory_db()
    conn.execute('INSERT INTO fixtures VALUES (1, "26/27", "finished", 4160026622, "2026-08-10T14:00:00Z")')
    client = FakeClient(Pages({1: {'data': {'ticks': []}, 'pagination': {'has_more': False}}}))

    with pytest.raises(ValueError, match='白名单为空'):
        sync_history(conn, client, markets=('asian',), fixture_ids=())
    with pytest.raises(ValueError, match='重复 ID'):
        sync_history(conn, client, markets=('asian',), fixture_ids=(1, '1'))
    with pytest.raises(ValueError, match='不属于指定赛季/联赛'):
        sync_history(conn, client, markets=('asian',), fixture_ids=(4294967295,))
    with pytest.raises(ValueError, match='截断'):
        sync_history(conn, client, markets=('asian',), fixture_ids=(1, 2), limit=1)
    assert client.calls == 0


def test_empty_market_placeholder_and_resume_skip():
    conn = _memory_db()
    conn.execute('INSERT INTO fixtures VALUES (1, "26/27", "finished", 4160026622, "2026-08-10T14:00:00Z")')
    pages = Pages({1: {'data': {'bookmaker': {'slug': 'bet365'}, 'ticks': []},
                      'pagination': {'has_more': False}}})
    client = FakeClient(pages)
    first = sync_history(conn, client, markets=('asian',), workers=1)
    saved = conn.execute('SELECT ticks_json,tick_count,is_complete FROM fixture_odds_history').fetchone()
    assert (saved['ticks_json'], saved['tick_count'], saved['is_complete']) == ('[]', 0, 1)
    assert first['calls'] == 1
    second = sync_history(conn, client, markets=('asian',), workers=1)
    assert second['calls'] == 0
    assert client.calls == 1


def test_sync_seasons_runs_in_order_and_resumes_completed_markets():
    conn = _memory_db()
    conn.executemany('INSERT INTO fixtures VALUES (?,?,?,?,?)', [
        (1, '25/26', 'finished', 4160026622, '2025-08-10T14:00:00Z'),
        (2, '24/25', 'finished', 4160026622, '2024-08-10T14:00:00Z'),
    ])
    pages = Pages({1: {'data': {'bookmaker': {'slug': 'bet365'}, 'ticks': []},
                    'pagination': {'has_more': False}}})
    client = FakeClient(pages)
    first = sync_seasons(conn, client, ('25/26', '24/25'), markets=('asian',), workers=1)
    assert [item['season'] for item in first] == ['25/26', '24/25']
    assert [item['saved'] for item in first] == [1, 1]
    assert client.calls == 2
    resumed = sync_seasons(conn, client, ('25/26', '24/25'), markets=('asian',), workers=1)
    assert [item['season'] for item in resumed] == ['25/26', '24/25']
    assert [item['saved'] for item in resumed] == [0, 0]
    assert client.calls == 2


def test_scope_filter_and_fast_markets():
    from core.common import FIVEDOLLAR_CUPS, FIVEDOLLAR_INTL, FIVEDOLLAR_LEAGUES, NON_BIG5_LEAGUES

    assert _parse_markets('fast') == ('1x2', 'asian', 'goalline') == FAST_MARKETS
    assert _parse_markets('1x2,asian,goalline') == FAST_MARKETS
    assert _resolve_league_ids() == tuple(FIVEDOLLAR_LEAGUES[name] for name in ('英超', '西甲', '意甲', '德甲', '法甲'))
    assert _resolve_league_ids('non_big5') == tuple(FIVEDOLLAR_LEAGUES[name] for name in NON_BIG5_LEAGUES)
    assert _resolve_league_ids('cups', '欧冠') == (FIVEDOLLAR_CUPS['欧冠'],)
    assert _resolve_league_ids('intl', '国际友谊赛') == (FIVEDOLLAR_INTL['国际友谊赛'],)
    with pytest.raises(ValueError):
        _resolve_league_ids('big5', '英冠')


def test_sync_history_and_seasons_use_selected_league_ids():
    conn = _memory_db()
    selected_id = 137325260
    other_id = 4160026622
    conn.executemany('INSERT INTO fixtures VALUES (?,?,?,?,?)', [
        (1, '26/27', 'finished', selected_id, '2026-08-10T14:00:00Z'),
        (2, '26/27', 'finished', other_id, '2026-08-10T15:00:00Z'),
    ])
    pages = Pages({1: {'data': {'bookmaker': {'slug': 'bet365'}, 'ticks': []},
                   'pagination': {'has_more': False}}})
    client = FakeClient(pages)

    result = sync_history(conn, client, markets=('asian',), workers=1, league_ids=(selected_id,))
    assert result['matches'] == 1
    assert result['saved'] == 1
    season_result = sync_seasons(conn, client, ('26/27',), markets=('asian',), workers=1,
                                 league_ids=(selected_id,))[0]
    assert season_result['matches'] == 1
    assert set(season_result['cutoff_report']['coverage']) == {'asian'}
    assert client.calls == 1


def test_market_mapping_cutoff_quotes_coverage_and_pre1900_stats():
    conn = _memory_db()
    conn.executemany('INSERT INTO fixtures VALUES (?,?,?,?,?)', [
        (1, '26/27', 'finished', 4160026622, '2026-08-10T14:00:00Z'),  # 22:00 BJT
        (2, '26/27', 'finished', 4160026622, '2026-08-10T10:59:00Z'),  # 18:59 BJT
    ])
    tick = {'minute': None, 'recorded_at': '2026-08-10T11:00:00Z', 'line': 2.5, 'home': 0.9}
    conn.executemany(
        '''INSERT INTO fixture_odds_history
           (fixture_id,market,bookmaker,ticks_json,tick_count,is_complete,fetched_at)
           VALUES (?,?,?,?,?,1,'2026-08-11T00:00:00Z')''',
        [(1, market, 'bet365', json.dumps([tick]), 1) for market in CORE_MARKETS],
    )
    report = load_cutoff_market_quotes(conn, [1, 2])
    assert set(report['fixtures'][1]) == set(MARKET_KEYS.values())
    assert all(report['fixtures'][1][key] == tick for key in MARKET_KEYS.values())
    assert all(item['covered'] == 1 and item['eligible'] == 1 for item in report['coverage'].values())
    assert report['stats']['pre_1900_kickoff'] == [2]
    assert report['stats']['eligible_fixture_count'] == 1


def test_cutoff_loader_ignores_incomplete_early_stop_rows():
    conn = _memory_db()
    conn.execute('INSERT INTO fixtures VALUES (1, "26/27", "finished", 4160026622, "2026-08-10T14:00:00Z")')
    tick = {'minute': None, 'recorded_at': '2026-08-10T10:59:00Z', 'line': 2.5}
    conn.execute(
        '''INSERT INTO fixture_odds_history
           (fixture_id,market,bookmaker,ticks_json,tick_count,is_complete,fetched_at)
           VALUES (1,'asian','bet365',?,1,0,'2026-08-11T00:00:00Z')''',
        (json.dumps([tick]),),
    )
    report = load_cutoff_market_quotes(conn, [1])
    assert report['fixtures'][1]['asian_handicap'] is None
    assert report['coverage']['asian']['covered'] == 0


def test_sync_history_retries_failed_markets_and_sanitizes_error_label(monkeypatch):
    from core.common import APIError

    class FlakyClient:
        def __init__(self):
            self.calls = 0
            self.min_interval = 0.0
            self.attempts = {}

        def get(self, path, **params):
            self.calls += 1
            key = (path, params['market'])
            self.attempts[key] = self.attempts.get(key, 0) + 1
            if self.attempts[key] == 1:
                raise APIError('服务端 502 连续失败: secret-token-should-never-echo')
            return {'data': {'bookmaker': {'slug': 'bet365'}, 'ticks': []}, 'pagination': {'has_more': False}}

    monkeypatch.setattr('ingest.sync_odds_history_5dollar.time.sleep', lambda _: None)
    assert _safe_error_label(APIError('服务端 502 连续失败: secret-token')) == 'APIError(HTTP_502)'
    assert 'secret' not in _safe_error_label(APIError('服务端 502 连续失败: secret-token'))
    assert _safe_error_label(APIError('TLS 连接连续失败（SSLEOFError）')) == 'APIError(SSLEOFError)'

    conn = _memory_db()
    conn.execute('INSERT INTO fixtures VALUES (1, "24/25", "finished", 4160026622, "2024-12-21T17:30:00Z")')
    res = sync_history(conn, FlakyClient(), season='24/25', markets=('corner',), workers=1, retry_rounds=2)
    assert res['saved'] == 1
    assert res['failed'] == 0
    assert conn.execute('SELECT COUNT(*) FROM fixture_odds_history WHERE fixture_id=1 AND market="corner"').fetchone()[0] == 1


def test_only_with_closing_skips_unquoted_markets_and_resolves_new_ids():
    from core.common import FIVEDOLLAR_CUPS, FIVEDOLLAR_INTL

    assert _resolve_league_ids('cups', '欧协联22/23') == (FIVEDOLLAR_CUPS['欧协联22/23'],)
    assert _resolve_league_ids('intl', '欧国联A,中北美欧国联') == (
        FIVEDOLLAR_INTL['欧国联A'],
        FIVEDOLLAR_INTL['中北美欧国联'],
    )

    conn = _memory_db()
    conn.execute('CREATE TABLE fixture_odds (fixture_id INTEGER PRIMARY KEY, bet365_json TEXT)')
    conn.executemany('INSERT INTO fixtures VALUES (?,?,?,?,?)', [
        (10, '25/26', 'finished', 137325260, '2025-09-01T18:00:00Z'),
        (11, '25/26', 'finished', 137325260, '2025-09-02T18:00:00Z'),
    ])
    conn.executemany('INSERT INTO fixture_odds VALUES (?,?)', [
        (10, json.dumps({
            'corner_asian': {'closing': {'line': -1.5, 'home': 1.9, 'away': 1.9}},
            'card_line': {'closing': {'line': None}},
        })),
        (11, json.dumps({
            'corner_asian': None,
            'card_line': {'opening': {'line': 3.5, 'over': 1.85, 'under': 1.95}},
        })),
    ])
    pages = Pages({1: {'data': {'bookmaker': {'slug': 'bet365'}, 'ticks': []},
                   'pagination': {'has_more': False}}})
    client = FakeClient(pages)
    res = sync_history(
        conn, client, season='25/26', markets=('corner_asian', 'cards'),
        workers=1, league_ids=(137325260,), only_with_closing=True,
    )
    assert res['tasks'] == 2
    assert res['saved'] == 2
    assert res['skipped_no_closing'] == 2
    assert client.calls == 2
    saved_pairs = {
        (r['fixture_id'], r['market'])
        for r in conn.execute('SELECT fixture_id, market FROM fixture_odds_history').fetchall()
    }
    assert saved_pairs == {(10, 'corner_asian'), (11, 'cards')}
