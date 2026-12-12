"""五大联赛赛果闭环与 context_raw 增量签名顺序契约。"""
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

CODE_DIR = str(Path(__file__).resolve().parents[1] / "code")
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from core.common import connect, ensure_source_raw
from ingest import sync_big5
from model.features import v2_loaders


def _finished_fixture(fid=901):
    return {
        "id": fid, "status": "FT", "kickoff_utc": "2026-11-23T20:00:00Z",
        "league": {"id": 8}, "teams": {"home": {"id": 1, "name": "A"}, "away": {"id": 2, "name": "B"}},
        "goals": {"home": 2, "away": 1}, "corners": {"home": 4, "away": 3},
        "cards": {"home": {"yellow": 1, "red": 0}, "away": {"yellow": 2, "red": 0}},
        "events": [{"minute": 12, "type": "goal"}],
    }


def test_sync_fivedollar_writes_source_fixture_and_events(tmp_path, monkeypatch):
    """源响应、赛果主表与事件表由同一完赛响应闭环写入。"""
    conn = connect(tmp_path / "fixtures.sqlite")
    ensure_source_raw(conn)
    fixture = _finished_fixture()

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def get(self, path, **kwargs):
            assert path.startswith("/leagues/")
            return {"data": [fixture], "pagination": {"has_more": False}}

    monkeypatch.setattr(sync_big5, "Client", FakeClient)
    monkeypatch.setattr(sync_big5, "has_complete_fixture_detail", lambda value: True)
    sync_big5.sync_fivedollar(conn, "not-used")
    assert conn.execute("SELECT source_id FROM source_raw WHERE source='5Dollar'").fetchone()[0] == "901"
    assert tuple(conn.execute("SELECT home_goals, away_goals FROM fixtures WHERE fixture_id=901").fetchone()) == (2, 1)
    assert json.loads(conn.execute("SELECT events_json FROM fixture_events WHERE fixture_id=901").fetchone()[0]) == fixture["events"]
    conn.close()


def test_backfill_is_local_and_idempotent(tmp_path):
    """本地 source_raw 可重复回填，不依赖 API 客户端。"""
    conn = connect(tmp_path / "backfill.sqlite")
    ensure_source_raw(conn)
    data = _finished_fixture(902)
    conn.execute("INSERT INTO source_raw VALUES (?,?,?,?,?,?)", (
        "5Dollar", "英超", "26/27", "902",
        json.dumps({"success": 1, "data": data}, ensure_ascii=False), "2026-11-23T22:00:00Z",
    ))
    conn.commit()
    assert sync_big5.backfill_fixtures_from_source_raw(conn) == {"fixtures": 1, "events": 1}
    assert sync_big5.backfill_fixtures_from_source_raw(conn) == {"fixtures": 0, "events": 0}
    assert conn.execute("SELECT home_goals FROM fixtures WHERE fixture_id=902").fetchone()[0] == 2
    conn.close()


def test_context_signature_matches_rowid_scan_and_uses_composite_index(tmp_path):
    """优化查询签名与旧 rowid 全表扫描逐字节一致，且查询计划命中复合索引。"""
    db = tmp_path / "signatures.sqlite"
    conn = sqlite3.connect(db)
    conn.executescript("""
        CREATE TABLE fixtures (fixture_id INTEGER PRIMARY KEY, raw_json TEXT);
        CREATE TABLE fixture_odds (fixture_id INTEGER PRIMARY KEY, bet365_json TEXT);
        CREATE TABLE fixture_odds_multi (fixture_id INTEGER, odds_json TEXT);
        CREATE TABLE fixture_events (fixture_id INTEGER, events_json TEXT);
        CREATE TABLE web_odds_5d (fixture_id INTEGER, events_json TEXT);
        CREATE TABLE titan_corner_odds (fivedollar_id INTEGER, bookmaker TEXT,
            corner_ah_close_line REAL, corner_ah_close_h REAL, corner_ah_close_a REAL);
        CREATE TABLE context_raw (source TEXT, kind TEXT, match_id TEXT, payload TEXT);
        CREATE INDEX idx_context_source_kind_match ON context_raw(source, kind, match_id);
    """)
    rows = [
        ("PitchAPI", "referee", "p1", '{"r":1}'),
        ("ESPN", "summary", "e1", '{"e":1}'),
        ("PitchAPI", "fixture", "p1", '{"p":1}'),
        ("ESPN", "summary", "other", '{"ignored":true}'),
        ("ESPN", "referee", "e1", '{"e":2}'),
    ]
    conn.executemany("INSERT INTO context_raw VALUES (?,?,?,?)", rows)
    spine = pd.DataFrame([{"fixture_id": 77, "espn_event_id": "e1", "pitch_id": "p1"}])

    old_sources = {"context_raw": []}
    # SQLite 无 ORDER BY 的旧表扫描按 rowid 读取；复现旧实现的列表追加顺序。
    for mid, source, kind, payload in conn.execute("SELECT match_id,source,kind,payload FROM context_raw"):
        if mid in {"e1", "p1"}:
            old_sources["context_raw"].append((source, kind, payload))
    old_raw = json.dumps([{"fixture_id": 77, "espn_event_id": "e1", "pitch_id": "p1"}, old_sources],
                         ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":"))
    old_signature = hashlib.sha256(old_raw.encode("utf-8")).hexdigest()
    actual = v2_loaders._match_signatures(conn.cursor(), spine)
    assert actual[77] == old_signature
    plan = conn.execute("EXPLAIN QUERY PLAN SELECT rowid,match_id,source,kind,payload FROM context_raw "
                        "WHERE source=? AND kind=? AND match_id IN (?,?)",
                        ("ESPN", "summary", "e1", "p1")).fetchall()
    assert any("idx_context_source_kind_match" in row[3] for row in plan), plan
    assert not any("SCAN context_raw" in row[3] for row in plan), plan
    conn.close()


def test_reference_fingerprint_tracks_player_links_and_tm_refresh_time(tmp_path):
    """同条数的球员映射或 TM 数据修订通过更新时间使缓存失效。"""
    db = tmp_path / "references.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE player_links (tm_player_id TEXT, updated_at TEXT)")
        conn.execute("INSERT INTO player_links VALUES ('tm-1','2026-11-01')")
        conn.execute("CREATE TABLE tm_player_roster (tm_player_id TEXT, fetched_at TEXT)")
        conn.execute("INSERT INTO tm_player_roster VALUES ('tm-1','2026-11-01')")
    fifa = tmp_path / "fifa.csv"
    fifa.write_text("window\nA\n", encoding="utf-8")
    first = v2_loaders._reference_dependency_fingerprint(db, root=tmp_path, fifa_csv=fifa)
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE player_links SET updated_at='2026-11-02'")
    second = v2_loaders._reference_dependency_fingerprint(db, root=tmp_path, fifa_csv=fifa)
    assert first != second
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE tm_player_roster SET fetched_at='2026-11-03'")
    assert second != v2_loaders._reference_dependency_fingerprint(db, root=tmp_path, fifa_csv=fifa)
