"""用临时 SQLite 验证 5Dollar 历史事件补写。"""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta

from ingest import sync_big5


EVENTS = [{'minute': 12, 'type': '进球'}]
FETCHED_AT = '2026-11-23T22:00:00Z'


def seed_source(conn, source_id, payload, season='26/27', source='5Dollar', fetched_at=FETCHED_AT):
    sync_big5.ensure_source_raw(conn)
    conn.execute('INSERT INTO source_raw VALUES (?,?,?,?,?,?)', (
        source, '英超', season, source_id, payload, fetched_at,
    ))


def test_backfill_repairs_empty_events(tmp_path):
    nested = json.dumps({'data': {'events': EVENTS}})
    top_level = json.dumps({'data': {}, 'events': EVENTS})
    original = '[{"minute": 88, "type": "goal"}]'
    with closing(sqlite3.connect(tmp_path / 'events.sqlite')) as conn:
        sync_big5.ensure_events_table(conn)
        seed_source(conn, '101', nested)
        seed_source(conn, '102', top_level)
        seed_source(conn, '103', nested, fetched_at='')
        seed_source(conn, '104', nested)
        seed_source(conn, '105', nested, season='25/26')
        seed_source(conn, '106', '{')
        seed_source(conn, '107x', nested)
        seed_source(conn, '108', json.dumps({'data': {'events': []}}))
        seed_source(conn, '109', json.dumps({'data': {'events': {'minute': 12}}}))
        seed_source(conn, '110', nested, source='ESPN')
        seed_source(conn, '111', '[]')
        conn.executemany('INSERT INTO fixture_events VALUES (?,?,?)', [
            (102, ' [] ', 'old'), (103, 'null', 'old'), (104, original, 'old'),
        ])
        conn.commit()

        # 原始响应有事件，但事件表只有空占位和一条已有时间轴。
        assert conn.execute('SELECT fixture_id, events_json FROM fixture_events ORDER BY fixture_id').fetchall() == [
            (102, ' [] '), (103, 'null'), (104, original),
        ]
        assert sync_big5.backfill_fixture_events_from_source_raw(conn, season='26/27') == 3
        rows = {fixture_id: (events, fetched_at) for fixture_id, events, fetched_at in conn.execute(
            'SELECT fixture_id, events_json, fetched_at FROM fixture_events'
        )}
        assert set(rows) == {101, 102, 103, 104}
        expected = json.dumps(EVENTS, ensure_ascii=False)
        assert rows[101] == rows[102] == (expected, FETCHED_AT)
        assert rows[103][0] == expected
        assert datetime.fromisoformat(rows[103][1]).utcoffset() == timedelta(0)
        assert rows[104] == (original, 'old')

        assert sync_big5.backfill_fixture_events_from_source_raw(conn) == 1
        assert sync_big5.backfill_fixture_events_from_source_raw(conn) == 0
        assert conn.execute('SELECT events_json, fetched_at FROM fixture_events WHERE fixture_id=105').fetchone() == (
            expected, FETCHED_AT,
        )


def test_sync_fivedollar_repairs_cached_fixture(tmp_path, monkeypatch):
    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def get(self, path, **kwargs):
            assert path.startswith('/leagues/')
            return {'data': [{'id': 201}]}

    monkeypatch.setattr(sync_big5, 'Client', FakeClient)
    with closing(sqlite3.connect(tmp_path / 'sync.sqlite')) as conn:
        seed_source(conn, '201', json.dumps({'data': {'events': EVENTS}}), season=sync_big5.SEASON)
        conn.commit()
        sync_big5.sync_fivedollar(conn, 'unused')
        assert conn.execute('SELECT events_json FROM fixture_events WHERE fixture_id=201').fetchone() == (
            json.dumps(EVENTS, ensure_ascii=False),
        )


def test_backfill_only_without_api_key(tmp_path, monkeypatch):
    def unexpected_call(*args, **kwargs):
        raise AssertionError('仅补写事件时不应读取密钥或访问网络')

    monkeypatch.delenv('FIVEDOLLAR_API_KEY', raising=False)
    for name in ('load_keys', 'Client', 'sync_espn', 'sync_fivedollar', 'sync_fivedollar_odds'):
        monkeypatch.setattr(sync_big5, name, unexpected_call)

    with closing(sqlite3.connect(tmp_path / 'main.sqlite')) as conn:
        seed_source(conn, '301', json.dumps({'data': {'events': EVENTS}}), season='25/26')
        conn.commit()
        monkeypatch.setattr(sync_big5, 'connect', lambda: conn)

        sync_big5.main(backfill_events_only=True)

        assert conn.execute('SELECT fixture_id, events_json, fetched_at FROM fixture_events').fetchall() == [
            (301, json.dumps(EVENTS, ensure_ascii=False), FETCHED_AT),
        ]
