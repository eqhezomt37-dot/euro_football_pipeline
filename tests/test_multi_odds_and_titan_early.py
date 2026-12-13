import json
import sqlite3
from datetime import datetime, timedelta, timezone

from ingest import sync_presnap
from model.features import build_big5_v2


def test_presnap_multi_retry_keeps_earliest_time_and_opening():
    conn = sqlite3.connect(":memory:")
    early_odds = {
        "corner_asian": {
            "opening": {"line": -1.0, "home": 0.91, "away": 0.93},
            "closing": {"line": -1.25, "home": 0.88, "away": 0.96},
        }
    }
    retry_odds = {"corner_asian": {"closing": {"line": -1.5, "home": 0.86, "away": 0.98}}}

    sync_presnap._write_odds_data(
        conn, [], [], multi_rows=[
            (123, "bet365", "Bet365", json.dumps(early_odds), "2026-12-12T10:55:00+00:00"),
        ],
    )
    sync_presnap._write_odds_data(
        conn, [], [], multi_rows=[
            (123, "bet365", "", json.dumps(retry_odds), "2026-12-12T11:29:00+00:00"),
        ],
    )

    fetched_at, bookmaker_name, odds_json = conn.execute(
        "SELECT fetched_at, bookmaker_name, odds_json FROM fixture_odds_multi WHERE fixture_id=123 AND bookmaker='bet365'"
    ).fetchone()
    as_of_hits = conn.execute(
        "SELECT COUNT(*) FROM fixture_odds_multi WHERE fixture_id=123 AND fetched_at <= ?",
        ("2026-12-12T10:56:00+00:00",),
    ).fetchone()[0]
    saved_odds = json.loads(odds_json)

    assert fetched_at == "2026-12-12T10:55:00+00:00"
    assert as_of_hits == 1
    assert bookmaker_name == "Bet365"
    assert saved_odds["corner_asian"]["opening"] == early_odds["corner_asian"]["opening"]
    assert saved_odds["corner_asian"]["closing"] == retry_odds["corner_asian"]["closing"]


def test_titan_corner_uses_open_early_and_close_live_only():
    conn = sqlite3.connect(":memory:")
    conn.execute("""CREATE TABLE titan_corner_odds (
        fivedollar_id TEXT, bookmaker TEXT,
        corner_ah_open_line REAL, corner_ah_open_h REAL, corner_ah_open_a REAL,
        corner_ah_close_line REAL, corner_ah_close_h REAL, corner_ah_close_a REAL
    )""")
    conn.executemany(
        "INSERT INTO titan_corner_odds VALUES (?,?,?,?,?,?,?,?)",
        [
            ("1", "36*", -1.0, 0.90, 0.94, -1.5, 0.85, 0.99),
            ("2", "36*", None, None, None, -0.75, 0.91, 0.93),
        ],
    )
    rows = conn.execute(
        "SELECT corner_ah_open_line, corner_ah_open_h, corner_ah_open_a, "
        "corner_ah_close_line, corner_ah_close_h, corner_ah_close_a "
        "FROM titan_corner_odds ORDER BY fivedollar_id"
    ).fetchall()
    early_path = build_big5_v2.Path("big5_v32_early1900_dataset.parquet")
    live_path = build_big5_v2.Path("big5_v32_live_t20_dataset.parquet")

    assert build_big5_v2._is_early_titan_track(early_path)
    assert not build_big5_v2._is_early_titan_track(live_path)
    assert build_big5_v2._titan_corner_values(rows[0][:3], rows[0][3:], early_track=True) == rows[0][:3]
    assert build_big5_v2._titan_corner_values(rows[0][:3], rows[0][3:], early_track=False) == rows[0][3:]
    assert build_big5_v2._titan_corner_values(rows[1][:3], rows[1][3:], early_track=True) == (None, None, None)
    assert build_big5_v2._titan_corner_values(rows[1][:3], rows[1][3:], early_track=False) == rows[1][3:]


def test_08_bjt_live_decision_does_not_infer_early_track():
    # ECS 08:00 BJT 对应 00:00 UTC；时点不代表早盘轨道，轨道只由明确路径名决定。
    decision_as_of_utc = "2026-12-14T00:00:00+00:00"
    live_path = build_big5_v2.Path("big5_v32_live_checkpoint.parquet")

    assert datetime.fromisoformat(decision_as_of_utc).astimezone(timezone(timedelta(hours=8))).hour == 8
    assert not build_big5_v2._is_early_titan_track(live_path)
