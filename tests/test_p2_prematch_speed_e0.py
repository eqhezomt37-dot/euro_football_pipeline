from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from pandas.testing import assert_frame_equal

from model.features.context_align import compute_match_referee_features
from model.features.multi_season_state import build_multi_season_state
from model.features.v2_prematch import _finished_prefix_signature
from model.features.v2_prematch import _load_schedule_window
from model.features.v2_prematch import build_v2_prematch_rows
from model.features.build_big5_v2 import compute_schedule_load
from model.features.match_spine import open_readonly_db
from model.pipelines.predict_daily import discover_sales_day_matches


def _history_db(path: Path) -> None:
    with sqlite3.connect(path) as conn:
        conn.executescript("""
            CREATE TABLE fixtures (fixture_id INTEGER PRIMARY KEY, raw_json TEXT);
            CREATE TABLE context_raw (source TEXT, competition TEXT, season TEXT, match_id TEXT,
                kind TEXT, payload TEXT, fetched_at TEXT);
            CREATE TABLE source_raw (source TEXT, league TEXT, season TEXT, source_id TEXT, payload TEXT, fetched_at TEXT);
        """)
        for fid in range(1, 5):
            conn.execute("INSERT INTO fixtures VALUES (?, ?)", (fid, json.dumps({"statistics": {
                "dangerous_attacks": {"home": fid * 10, "away": fid * 5},
                "first_half": {"dangerous_attacks": {"home": fid * 3, "away": fid * 2}},
            }})))
            conn.execute("INSERT INTO context_raw VALUES ('PitchAPI','英超','2024/2025',?,'stats',?,'2025-01-01')",
                         (f"p{fid}", json.dumps({"periods": [{"period": "All", "groups": [{"items": [
                             {"key": "expected_goals", "home": fid / 2, "away": fid / 3},
                             {"key": "fouls", "home": 10, "away": 12},
                         ]}]}]})))
            conn.execute("INSERT INTO context_raw VALUES ('PitchAPI','英超','2024/2025',?,'referee',?,'2025-01-01')",
                         (f"p{fid}", json.dumps({"referee": "Test Ref"})))


def _spine() -> pd.DataFrame:
    rows = []
    for fid, kickoff, status in (
        (1, "2025-01-01T12:00:00+00:00", "finished"),
        (2, "2025-01-01T13:00:00+00:00", "finished"),
        (3, "2025-01-01T16:00:00+00:00", "finished"),
        (4, "2025-01-02T12:00:00+00:00", "finished"),
    ):
        rows.append({
            "fixture_id": fid, "league": "英超", "season": "2024-25", "kickoff_utc": kickoff,
            "decision_as_of_utc": kickoff, "status": status, "norm_home": f"队{fid}",
            "norm_away": f"队{fid + 1}", "home_goals": fid % 3, "away_goals": 1,
            "home_yellows": 1, "home_reds": 0, "away_yellows": 2, "away_reds": 0,
            "pitch_id": f"p{fid}", "espn_event_id": None,
            "has_pitch_stats": True, "has_pitch_adv": False,
        })
    upcoming = dict(rows[-1])
    upcoming.update(fixture_id=5, kickoff_utc="2025-01-02T15:00:00+00:00",
                    decision_as_of_utc="2025-01-02T15:00:00+00:00", status="scheduled",
                    norm_home="队5", norm_away="队6", pitch_id=None,
                    home_goals=np.nan, away_goals=np.nan, home_yellows=np.nan,
                    home_reds=np.nan, away_yellows=np.nan, away_reds=np.nan,
                    has_pitch_stats=False)
    rows.append(upcoming)
    return pd.DataFrame(rows)


def _assert_upcoming_equal(expected: pd.DataFrame, actual: pd.DataFrame) -> None:
    expected = expected.loc[expected.fixture_id.eq(5)].reset_index(drop=True)
    actual = actual.loc[actual.fixture_id.eq(5)].reset_index(drop=True)
    assert list(expected.columns) == list(actual.columns)
    for col in expected.columns:
        if pd.api.types.is_numeric_dtype(expected[col]):
            np.testing.assert_allclose(expected[col], actual[col], atol=1e-12, rtol=0, equal_nan=True)
        else:
            assert expected[col].tolist() == actual[col].tolist()


def test_referee_and_multi_season_incremental_state_e0(tmp_path: Path) -> None:
    db = tmp_path / "history.sqlite"
    _history_db(db)
    spine = _spine()
    part1, part2, upcoming = spine.iloc[:1], spine.iloc[1:3], spine.iloc[3:]

    ref_full = compute_match_referee_features(spine, db_path=db, prior_matches=10)
    _, ref_state1 = compute_match_referee_features(part1, db_path=db, prior_matches=10, return_state=True)
    _, ref_state2 = compute_match_referee_features(part2, db_path=db, prior_matches=10,
                                                   init_state=ref_state1, return_state=True)
    ref_split = compute_match_referee_features(upcoming, db_path=db, prior_matches=10, init_state=ref_state2)
    _assert_upcoming_equal(ref_full, ref_split)
    assert ref_state1["pending_updates"]  # 首场赛果未满 150 分钟，仍留在快照中。

    state_full = build_multi_season_state(spine, db_path=db)
    _, multi_state1 = build_multi_season_state(part1, db_path=db, return_state=True)
    _, multi_state2 = build_multi_season_state(part2, db_path=db, init_state=multi_state1, return_state=True)
    state_split = build_multi_season_state(upcoming, db_path=db, init_state=multi_state2)
    _assert_upcoming_equal(state_full, state_split)
    assert multi_state1["history_buffer"]["pending"]


def test_finished_prefix_signature_invalidates_changed_history(tmp_path: Path) -> None:
    db = tmp_path / "signature.sqlite"
    _history_db(db)
    spine = _spine().iloc[:2]
    with sqlite3.connect(db) as conn:
        before = _finished_prefix_signature(conn, spine)
        conn.execute("UPDATE fixtures SET raw_json=? WHERE fixture_id=1", (json.dumps({"changed": True}),))
        after = _finished_prefix_signature(conn, spine)
    assert before != after


def test_daily_sales_day_public_alias_is_callable() -> None:
    assert callable(discover_sales_day_matches)


def test_schedule_window_and_load_boundaries(tmp_path: Path) -> None:
    db = tmp_path / "schedule.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE fixtures (league_id INTEGER, kickoff_utc TEXT, home_team TEXT, away_team TEXT, status TEXT)")
        # 回看窗口为 45 天、前瞻窗口为 10 天，-50 与 +15 均落在窗外。
        for day, league_id in ((-50, 1), (-10, 1), (-5, 1), (0, 1), (3, 999), (15, 1)):
            kickoff = datetime(2025, 1, 20, 12, tzinfo=timezone.utc) + pd.Timedelta(days=day)
            conn.execute("INSERT INTO fixtures VALUES (?, ?, 'Team', 'Opponent', 'finished')",
                         (league_id, kickoff.isoformat()))
    target = datetime(2025, 1, 20, 12, tzinfo=timezone.utc)
    with open_readonly_db(db) as conn:
        schedule = _load_schedule_window(conn.cursor(), {"team"}, target, target)
    dates = [row[0] for row in schedule["Team"]]
    assert [d.day for d in dates] == [10, 15, 20, 23]
    assert compute_schedule_load(schedule["Team"], dates, target, target) == (5.0, 1.0, 2.0, 1.0)


def test_prematch_cache_cold_hot_and_history_revision(tmp_path: Path, monkeypatch) -> None:
    db = tmp_path / "prematch.sqlite"
    with sqlite3.connect(db) as conn:
        conn.executescript("""
            CREATE TABLE fixtures (fixture_id INTEGER PRIMARY KEY, league_id INTEGER, kickoff_utc TEXT,
                home_team TEXT, away_team TEXT, status TEXT, raw_json TEXT);
            CREATE TABLE context_raw (source TEXT, competition TEXT, season TEXT, match_id TEXT,
                kind TEXT, payload TEXT, fetched_at TEXT);
            CREATE TABLE tm_clubs (tm_club_id TEXT, club_name TEXT, leagues TEXT);
            CREATE TABLE tm_coach_tenures (tm_club_id TEXT, coach_id TEXT, coach_name TEXT, start_date TEXT, end_date TEXT);
            CREATE TABLE tm_player_absences_history (tm_player_id TEXT, absence_type TEXT, from_date TEXT, until_date TEXT);
        """)
        conn.execute("INSERT INTO fixtures VALUES (1, 39, '2025-01-01T12:00:00+00:00', 'Team A', 'Team B', 'finished', ?)",
                     (json.dumps({"statistics": {"dangerous_attacks": {"home": 20, "away": 10}}}),))
        conn.execute("INSERT INTO context_raw VALUES ('PitchAPI','英超','2024/2025','p1','referee',?,'2025-01-01')",
                     (json.dumps({"referee": "Test Ref"}),))
    finished = pd.DataFrame([{
        "fixture_id": 1, "league_id": 39, "league": "英超", "season": "2024-25",
        "season_norm": "2024-25", "kickoff_utc": "2025-01-01T12:00:00+00:00",
        "kickoff_date": "2025-01-01", "status": "finished", "home_team": "Team A", "away_team": "Team B",
        "norm_home": "Team A", "norm_away": "Team B", "home_goals": 2, "away_goals": 1,
        "home_yellows": 1, "away_yellows": 1, "home_reds": 0, "away_reds": 0,
        "home_corners": 4, "away_corners": 3, "pitch_id": "p1", "espn_event_id": None,
        "has_pitch_stats": False, "has_pitch_adv": False,
    }])
    monkeypatch.setattr("model.features.v2_prematch.build_match_spine", lambda **_: finished.copy())
    ckpt = tmp_path / "checkpoint.joblib"
    joblib.dump({}, ckpt)
    match = {"match_id": "m1", "league": "英超", "home": "Team A", "away": "Team B",
             "kickoff_utc": "2025-02-01T12:00:00+00:00",
             "odds_json": {"1x2": {"closing": {"home": 2.1, "draw": 3.2, "away": 3.8}}}}
    options = {"db_path": db, "ckpt_path": ckpt, "as_of_utc": datetime(2025, 2, 1, 8, tzinfo=timezone.utc)}
    baseline = build_v2_prematch_rows([match], use_context_cache=False, **options)
    cache_file = ckpt.with_name("v2_prematch_context_state.joblib")
    assert not cache_file.exists()
    cold = build_v2_prematch_rows([match], use_context_cache=True, **options)
    cached_mtime = cache_file.stat().st_mtime_ns
    hot = build_v2_prematch_rows([match], use_context_cache=True, **options)
    assert cache_file.stat().st_mtime_ns == cached_mtime
    assert_frame_equal(baseline, cold, check_exact=True)
    assert_frame_equal(cold, hot, check_exact=True)
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE fixtures SET raw_json=? WHERE fixture_id=1",
                     (json.dumps({"statistics": {"dangerous_attacks": {"home": 80, "away": 10}}}),))
    revised_baseline = build_v2_prematch_rows([match], use_context_cache=False, **options)
    revised_cached = build_v2_prematch_rows([match], use_context_cache=True, **options)
    assert_frame_equal(revised_baseline, revised_cached, check_exact=True)
