"""sync_ultra_5dollar 单元测试：验证赛事范围、多公司落库与断点优先级排序。"""
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1] / 'code'
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import sqlite3
from core.common import FIVEDOLLAR_INTL, FIVEDOLLAR_LEAGUES, NON_BIG5_LEAGUES
from ingest.sync_ultra_5dollar import (
    ensure_multi_odds_table,
    save_multi_odds,
    sync_multi_odds,
)


def _setup_mem_db():
    conn = sqlite3.connect(':memory:')
    conn.executescript('''
        CREATE TABLE fixtures (
            fixture_id INTEGER PRIMARY KEY, league_id INTEGER, kickoff_utc TEXT,
            season TEXT, status TEXT, home_id INTEGER, home_team TEXT,
            away_id INTEGER, away_team TEXT, home_corners INTEGER, away_corners INTEGER,
            home_yellows INTEGER, away_yellows INTEGER, home_reds INTEGER, away_reds INTEGER,
            home_goals INTEGER, away_goals INTEGER, raw_json TEXT, fetched_at TEXT
        );
        CREATE TABLE fixture_odds (
            fixture_id INTEGER PRIMARY KEY, bet365_json TEXT NOT NULL,
            raw_json TEXT NOT NULL, fetched_at TEXT
        );
    ''')
    ensure_multi_odds_table(conn)
    return conn


def test_fivedollar_leagues_has_all_12():
    expected = {'英超', '西甲', '意甲', '德甲', '法甲', '德乙', '英冠', '西乙', '意乙', '法乙', '荷甲', '葡超'}
    assert set(FIVEDOLLAR_LEAGUES.keys()) == expected
    assert '荷乙' not in FIVEDOLLAR_LEAGUES


def test_save_multi_odds_writes_bet365_and_multi_rows():
    conn = _setup_mem_db()
    payload = {
        'success': 1,
        'data': {
            'fixture_id': 1001,
            'bookmakers': [
                {'name': 'Bet 365', 'slug': 'bet365', 'odds': {'1x2': {'closing': {'home': 2.1}}}},
                {'name': 'Pinnacle', 'slug': 'pinnacle', 'odds': {'1x2': {'closing': {'home': 2.15}}}},
                {'name': 'China Sports Lottery', 'slug': 'chinasportslottery', 'odds': {'1x2': {'closing': {'home': 1.95}}}},
            ],
        },
    }
    cnt = save_multi_odds(conn, 1001, payload)
    assert cnt == 3

    b365 = json.loads(conn.execute('SELECT bet365_json FROM fixture_odds WHERE fixture_id=1001').fetchone()[0])
    assert b365 == {'1x2': {'closing': {'home': 2.1}}}

    rows = conn.execute('SELECT bookmaker FROM fixture_odds_multi WHERE fixture_id=1001 ORDER BY bookmaker').fetchall()
    conn.close()
    assert [r[0] for r in rows] == ['bet365', 'chinasportslottery', 'pinnacle']


def test_sync_multi_odds_priority_and_resume():
    conn = _setup_mem_db()
    # 101: 已在 fixture_odds 与 fixture_odds_multi（应跳过）
    # 102: 已在 fixture_odds 但未入 fixture_odds_multi（优先级 1）
    # 103: 两表均缺（优先级 0，最先拉取）
    for fid in (101, 102, 103):
        conn.execute(
            'INSERT INTO fixtures (fixture_id, league_id, kickoff_utc, season) VALUES (?,?,?,?)',
            (fid, 1161691669, '2025-09-01T14:00:00+00:00', '25/26'),
        )
    conn.execute("INSERT INTO fixture_odds VALUES (101, '{}', '{}', '2026-01-01')")
    conn.execute("INSERT INTO fixture_odds VALUES (102, '{}', '{}', '2026-01-01')")
    conn.execute("INSERT INTO fixture_odds_multi VALUES (101, 'bet365', 'Bet 365', '{}', '2026-01-01')")

    called = []

    class DummyClient:
        def get(self, path, **params):
            fid = int(path.split('/')[2])
            called.append(fid)
            return {
                'success': 1,
                'data': {
                    'fixture_id': fid,
                    'bookmakers': [{'name': 'Bet 365', 'slug': 'bet365', 'odds': {'1x2': {}}}],
                },
            }

    saved = sync_multi_odds(conn, DummyClient(), {'英冠': 1161691669}, ('25/26',))
    conn.close()
    assert saved == 2
    assert called == [103, 102]


def test_sync_multi_odds_concurrent_workers():
    """workers=3 时应正确并发拉取并在主线程串行落库 fixture_odds 与 fixture_odds_multi。"""
    conn = _setup_mem_db()
    for fid in (201, 202, 203, 204):
        conn.execute(
            'INSERT INTO fixtures (fixture_id, league_id, kickoff_utc, season) VALUES (?,?,?,?)',
            (fid, 1161691669, '2025-09-01T14:00:00+00:00', '25/26'),
        )

    class DummyClient:
        def get(self, path, **params):
            fid = int(path.split('/')[2])
            return {
                'success': 1,
                'data': {
                    'fixture_id': fid,
                    'bookmakers': [
                        {'name': 'Bet 365', 'slug': 'bet365', 'odds': {'1x2': {'closing': {'home': 2.0}}}},
                        {'name': 'Pinnacle', 'slug': 'pinnacle', 'odds': {'1x2': {'closing': {'home': 2.05}}}},
                    ],
                },
            }

    saved = sync_multi_odds(conn, DummyClient(), {'英冠': 1161691669}, ('25/26',), workers=3)
    odds_cnt = conn.execute('SELECT COUNT(*) FROM fixture_odds').fetchone()[0]
    multi_cnt = conn.execute('SELECT COUNT(*) FROM fixture_odds_multi').fetchone()[0]
    conn.close()
    assert saved == 4
    assert odds_cnt == 4
    assert multi_cnt == 8


def test_sync_events_skips_web_odds_and_saves_missing():
    """sync_events 应自动跳过 web_odds_5d 已有 events_json 的场次，仅补齐缺失场次。"""
    from ingest.sync_ultra_5dollar import ensure_events_table, sync_events

    conn = _setup_mem_db()
    ensure_events_table(conn)
    conn.execute('CREATE TABLE web_odds_5d (fixture_id INTEGER PRIMARY KEY, events_json TEXT)')
    for fid in (301, 302):
        conn.execute(
            'INSERT INTO fixtures (fixture_id, league_id, kickoff_utc, season) VALUES (?,?,?,?)',
            (fid, 1161691669, '2025-09-01T14:00:00+00:00', '25/26'),
        )
    conn.execute('INSERT INTO web_odds_5d VALUES (301, ?)', (json.dumps([{'type': 'goal', 'minute': 10}]),))

    called = []

    class DummyClient:
        def get(self, path, **params):
            fid = int(path.split('/')[2])
            called.append(fid)
            return {'success': 1, 'data': {'id': fid, 'events': [{'type': 'corner', 'minute': 22}]}}

    saved = sync_events(conn, DummyClient(), {'英冠': 1161691669}, ('25/26',), workers=2)
    rows = conn.execute('SELECT fixture_id, events_json FROM fixture_events').fetchall()
    conn.close()
    assert saved == 1
    assert called == [302]
    assert rows[0][0] == 302 and 'corner' in rows[0][1]


def test_resolve_scope_cups():
    from ingest.sync_ultra_5dollar import FIVEDOLLAR_CUPS, _resolve_leagues

    cups = _resolve_leagues('', scope='cups')
    assert len(cups) == 10
    assert set(FIVEDOLLAR_CUPS.keys()) == {'欧冠', '欧联', '欧协联', '欧协联22/23', '英足总杯', '英联赛杯', '国王杯', '德国杯', '意大利杯', '法国杯'}


def test_resolve_all_scopes():
    from ingest.sync_ultra_5dollar import FIVEDOLLAR_CUPS, FIVEDOLLAR_INTL, _resolve_leagues

    assert set(_resolve_leagues('', 'non_big5')) == set(NON_BIG5_LEAGUES)
    assert len(_resolve_leagues('', 'leagues')) == 12
    assert _resolve_leagues('', 'intl') == FIVEDOLLAR_INTL
    assert len(_resolve_leagues('', 'all')) == 12 + len(FIVEDOLLAR_CUPS) + len(FIVEDOLLAR_INTL)


def test_sync_events_international_scope_fixture():
    from ingest.sync_ultra_5dollar import ensure_events_table, sync_events

    conn = _setup_mem_db()
    ensure_events_table(conn)
    conn.execute('INSERT INTO fixtures (fixture_id, league_id, kickoff_utc, season) VALUES (?,?,?,?)',
                 (501, FIVEDOLLAR_INTL['国际友谊赛'], '2025-09-01T14:00:00Z', '25/26'))

    class DummyClient:
        def get(self, path, **params):
            assert path == '/fixtures/501'
            return {'success': 1, 'data': {'id': 501, 'events': []}}

    assert sync_events(conn, DummyClient(), {'国际友谊赛': FIVEDOLLAR_INTL['国际友谊赛']}, ('25/26',)) == 1
    assert conn.execute('SELECT fixture_id FROM fixture_events').fetchone()[0] == 501


def test_sync_multi_odds_refreshes_prematch_rows_and_skips_postmatch():
    """赛前写入的 fixture_odds_multi 完赛后应整场覆写为 5Dollar 终盘，完赛后已入库的继续跳过。"""
    conn = _setup_mem_db()
    # 401: 仅有赛前 OddsPapi 写入（fetched_at < kickoff_utc），完赛后应刷新并清理旧行
    # 402: 已有完赛后写入（fetched_at >= kickoff_utc），应继续跳过
    for fid in (401, 402):
        conn.execute(
            'INSERT INTO fixtures (fixture_id, league_id, kickoff_utc, season) VALUES (?,?,?,?)',
            (fid, 1161691669, '2026-12-01T20:00:00+00:00', '26/27'),
        )
    conn.execute(
        "INSERT INTO fixture_odds_multi VALUES (401, 'crown', 'SingBet', ?, '2026-12-01T10:00:00+00:00')",
        (json.dumps({'card_line': {'closing': {'line': 3.5, 'over': 1.87, 'under': 1.95}}}),),
    )
    conn.execute(
        "INSERT INTO fixture_odds_multi VALUES (402, 'bet365', 'Bet 365', '{}', '2026-12-02T05:00:00+00:00')"
    )

    called = []

    class DummyClient:
        def get(self, path, **params):
            fid = int(path.split('/')[2])
            called.append(fid)
            return {
                'success': 1,
                'data': {
                    'fixture_id': fid,
                    'bookmakers': [
                        {'name': 'Bet 365', 'slug': 'bet365', 'odds': {'1x2': {'closing': {'home': 2.0}}}},
                        {'name': 'Pinnacle', 'slug': 'pinnacle', 'odds': {'1x2': {'closing': {'home': 2.05}}}},
                    ],
                },
            }

    saved = sync_multi_odds(conn, DummyClient(), {'英冠': 1161691669}, ('26/27',))
    rows_401 = conn.execute(
        'SELECT bookmaker, odds_json FROM fixture_odds_multi WHERE fixture_id=401 ORDER BY bookmaker'
    ).fetchall()
    conn.close()
    assert saved == 1
    assert called == [401]
    # 赛前旧的 crown 行已被整场覆写清理，只保留本次 5Dollar 完赛终盘
    assert [r[0] for r in rows_401] == ['bet365', 'pinnacle']
    assert 'card_line' not in json.loads(rows_401[1][1])
