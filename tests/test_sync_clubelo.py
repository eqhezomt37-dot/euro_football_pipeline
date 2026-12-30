from contextlib import contextmanager
import sqlite3
from ingest import sync_clubelo as clubelo


def test_today_skips_full_date_scan(tmp_path, monkeypatch):
    conn = sqlite3.connect(tmp_path/"elo.sqlite3")
    queries = []
    conn.set_trace_callback(queries.append)
    @contextmanager
    def connect(**kwargs):
        yield conn
    monkeypatch.setattr(clubelo, "connect", connect)
    monkeypatch.setattr(clubelo, "_build_opener", lambda: None)
    monkeypatch.setattr(clubelo, "fetch_web_snapshot", lambda *_: [("2026-12-30","A","ENG",1,1500.0,"mock","2026-12-30")])
    assert clubelo.main(today_only=True) == 0
    assert not any("SELECT DISTINCT snapshot_date" in sql for sql in queries)
    assert conn.execute("SELECT COUNT(*) FROM elo_club_ratings").fetchone()[0] == 1
    conn.close()
