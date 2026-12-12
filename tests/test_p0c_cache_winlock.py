"""P0-C 缓存代际、依赖签名与 Windows 锁探活回归。"""
from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import time

import pandas as pd
import pytest


def _raw_inputs():
    meta = pd.DataFrame({
        "match_id": ["m1"], "pair_id": ["p1"], "mcat": ["goal"], "kind": ["total"],
        "is_half": [0], "season": ["2026-27"], "rel_round": [1], "kickoff_utc": ["2026-01-01T00:00:00Z"],
    })
    duals = [{("L1c", "lin_reg"): [0.25]}]
    metadata = {
        "components": [{"name": "base", "weight": 1.0, "views": ["L1c"], "family_weights": {"lin_reg": 1.0}}],
        "views": ["L1c"], "cal_rounds": [1], "data_snapshot_sha": "data", "protocol_sha": "protocol",
        "train_cutoff_utc": "2026-01-01T00:00:00Z", "fit_count": 1,
    }
    return meta, duals, metadata


def test_raw_oof_store_accepts_same_generation_and_rejects_mixed_parquet(tmp_path):
    from model.core.raw_oof_store import RawOOFStore

    frame, duals, metadata = _raw_inputs()
    store = RawOOFStore(tmp_path)
    store.save_window_raw("model", "empty", frame.iloc[:0], [{("L1c", "lin_reg"): []}],
                          frame.iloc[:0], [{("L1c", "lin_reg"): []}], metadata)
    assert store.load_window_raw("model", "empty")["valid_raw"].empty
    store.save_window_raw("model", "window", frame, duals, frame, duals, metadata)
    loaded = store.load_window_raw("model", "window")
    assert len(loaded["valid_raw"]) == len(loaded["cal_tail_raw"]) == 1
    assert loaded["metadata"]["schema_ver"] == 2 and loaded["metadata"]["generation_id"]

    metadata_path = tmp_path / "model" / "window" / "metadata.json"
    saved_metadata = metadata_path.read_text(encoding="utf-8")
    import json
    parsed = json.loads(saved_metadata)
    parsed["valid_row_count"] = 2
    metadata_path.write_text(json.dumps(parsed), encoding="utf-8")
    with pytest.raises(ValueError, match="valid_raw.parquet 行数不匹配"):
        store.load_window_raw("model", "window")
    parsed["valid_row_count"] = 1
    parsed.pop("cal_tail_raw_sha256")
    metadata_path.write_text(json.dumps(parsed), encoding="utf-8")
    with pytest.raises(ValueError, match="缺少 schema v2"):
        store.load_window_raw("model", "window")
    metadata_path.write_text(saved_metadata, encoding="utf-8")

    cal_path = tmp_path / "model" / "window" / "cal_tail_raw.parquet"
    altered = pd.read_parquet(cal_path)
    altered["comp__0__L1c__lin_reg"] = 0.75
    altered.to_parquet(cal_path, index=False, compression="zstd")
    with pytest.raises(ValueError, match="cal_tail_raw.*SHA-256"):
        store.load_window_raw("model", "window")


def _signature_db(path):
    with sqlite3.connect(path) as conn:
        conn.executescript("""
            CREATE TABLE fixtures (fixture_id INTEGER, raw_json TEXT);
            CREATE TABLE fixture_odds (fixture_id INTEGER, bet365_json TEXT);
            CREATE TABLE fixture_odds_multi (fixture_id INTEGER, odds_json TEXT);
            CREATE TABLE fixture_events (fixture_id INTEGER, events_json TEXT);
            CREATE TABLE web_odds_5d (fixture_id INTEGER, bet365_json TEXT, events_json TEXT);
            CREATE TABLE lineup_snapshots (fixture_id INTEGER, source TEXT, league TEXT, collected_at TEXT, payload TEXT);
            CREATE TABLE titan_corner_odds (fivedollar_id INTEGER, bookmaker TEXT, corner_ah_close_line REAL, corner_ah_close_h REAL, corner_ah_close_a REAL);
            CREATE TABLE context_raw (match_id TEXT, source TEXT, kind TEXT, payload TEXT);
            CREATE TABLE source_raw (source_id TEXT, source TEXT, payload TEXT);
            INSERT INTO fixtures VALUES (1, '{}');
            INSERT INTO fixture_odds VALUES (1, '{}');
            INSERT INTO fixture_odds_multi VALUES (1, '{}');
            INSERT INTO fixture_events VALUES (1, '[]');
            INSERT INTO web_odds_5d VALUES (1, '{"line":2.5}', '[]');
        """)


def test_web_odds_signature_tracks_prices_and_dependency_tables(tmp_path):
    from model.features import v2_loaders

    db = tmp_path / "signatures.sqlite"
    _signature_db(db)
    spine = pd.DataFrame([{"fixture_id": 1, "espn_event_id": None, "pitch_id": None}])
    with sqlite3.connect(db) as conn:
        before = v2_loaders._match_signatures(conn.cursor(), spine)
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE web_odds_5d SET bet365_json=? WHERE fixture_id=1", ('{"line":3.5}',))
    with sqlite3.connect(db) as conn:
        after = v2_loaders._match_signatures(conn.cursor(), spine)
    assert before[1] != after[1]

    first = v2_loaders._reference_dependency_fingerprint(db, root=tmp_path, fifa_csv=tmp_path / "fifa.csv")
    with sqlite3.connect(db) as conn:
        conn.execute("INSERT INTO web_odds_5d VALUES (2, '{}', '[]')")
    second = v2_loaders._reference_dependency_fingerprint(db, root=tmp_path, fifa_csv=tmp_path / "fifa.csv")
    assert "web_odds_5d" in first["tables"] and "fixture_odds" in first["tables"]
    assert first["tables"]["web_odds_5d"] != second["tables"]["web_odds_5d"]


def test_existing_optional_table_sql_errors_are_not_silenced(tmp_path):
    from model.features import v2_loaders

    db = tmp_path / "broken.sqlite"
    with sqlite3.connect(db) as conn:
        conn.executescript("""
            CREATE TABLE fixtures (fixture_id INTEGER, raw_json TEXT);
            CREATE TABLE fixture_odds (fixture_id INTEGER, bet365_json TEXT);
            CREATE TABLE fixture_odds_multi (fixture_id INTEGER, odds_json TEXT);
            CREATE TABLE fixture_events (fixture_id INTEGER);
            CREATE TABLE titan_corner_odds (fivedollar_id INTEGER, bookmaker TEXT, corner_ah_close_line REAL, corner_ah_close_h REAL, corner_ah_close_a REAL);
            CREATE TABLE context_raw (match_id TEXT, source TEXT, kind TEXT, payload TEXT);
            CREATE TABLE source_raw (source_id TEXT, source TEXT, payload TEXT);
        """)
    spine = pd.DataFrame([{"fixture_id": 1, "espn_event_id": None, "pitch_id": None}])
    with sqlite3.connect(db) as conn, pytest.raises(ValueError, match="fixture_events"):
        v2_loaders._match_signatures(conn.cursor(), spine)


def test_pid_liveness_and_stale_lock_cleanup(tmp_path, monkeypatch):
    from model.core import cache_store

    assert cache_store._is_pid_alive(os.getpid())
    assert not cache_store._is_pid_alive(2**31 - 1)
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait(timeout=10)
    assert not cache_store._is_pid_alive(child.pid)

    cache = cache_store.CacheStore(tmp_path, enabled=True)
    payload = {"key": "stale"}
    key = cache_store.make_cache_key("test", payload)
    lock = cache._entry_path("test", key).with_suffix(".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(f"{2**31 - 1} {time.time() - 600}", encoding="utf-8")
    os.utime(lock, (time.time() - 600, time.time() - 600))
    monkeypatch.setattr(cache_store.os, "kill", lambda *_: pytest.fail("Windows 探活不得调用 os.kill"))
    monkeypatch.setattr(cache_store, "_is_pid_alive", lambda pid: pid == os.getpid())
    assert cache.get_or_compute("test", payload, lambda: "computed") == "computed"
    assert not lock.exists()

    live_payload = {"key": "live"}
    live_key = cache_store.make_cache_key("test", live_payload)
    live_lock = cache._entry_path("test", live_key).with_suffix(".lock")
    live_lock.write_text(f"{os.getpid()} {time.time() - 600}", encoding="utf-8")
    os.utime(live_lock, (time.time() - 600, time.time() - 600))
    monkeypatch.setattr(cache_store.time, "sleep", lambda _: (_ for _ in ()).throw(TimeoutError("waited")))
    with pytest.raises(TimeoutError):
        cache.get_or_compute("test", live_payload, lambda: pytest.fail("活锁不得执行计算"))
    assert live_lock.exists()


def test_windows_pid_probe_never_sends_signal(monkeypatch):
    from model.core import cache_store

    class ApiCall:
        def __init__(self, call):
            self.call = call

        def __call__(self, *args):
            return self.call(*args)

    class Kernel32:
        def __init__(self):
            self.OpenProcess = ApiCall(self.open_process)
            self.GetExitCodeProcess = ApiCall(self.get_exit_code)
            self.CloseHandle = ApiCall(self.close_handle)

        def open_process(self, access, inherit, pid):
            assert access == 0x1000 and inherit is False
            return 123

        def get_exit_code(self, handle, code_ptr):
            code_ptr._obj.value = 259
            return 1

        def close_handle(self, handle):
            assert handle == 123
            return 1

    kernel = Kernel32()
    monkeypatch.setattr(cache_store.ctypes, "WinDLL", lambda *_args, **_kwargs: kernel, raising=False)
    monkeypatch.setattr(cache_store.os, "name", "nt")
    monkeypatch.setattr(cache_store.os, "kill", lambda *_: pytest.fail("Windows 探活不得调用 os.kill"))
    assert cache_store._is_pid_alive(1234)
    kernel.GetExitCodeProcess.call = lambda _handle, code_ptr: (setattr(code_ptr._obj, "value", 0) or 1)
    assert not cache_store._is_pid_alive(1234)
    kernel.OpenProcess.call = lambda *_: 0
    monkeypatch.setattr(cache_store.ctypes, "get_last_error", lambda: 5, raising=False)
    assert cache_store._is_pid_alive(1234)
    monkeypatch.setattr(cache_store.ctypes, "get_last_error", lambda: 87, raising=False)
    assert not cache_store._is_pid_alive(1234)
