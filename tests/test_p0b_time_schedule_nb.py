"""P0-B regressions for schedule cutoffs, as-of history and derived NB markets."""
from datetime import datetime, timedelta, timezone
import sqlite3

import numpy as np
import pandas as pd

from model.features.build_big5_v2 import compute_schedule_load
from model.features.context_align import compute_match_referee_features
from model.features.history_buffer import HistoryEventBuffer
from model.features.multi_season_state import build_multi_season_state
from model.features.v2_prematch import _restore_and_flush_state
from model.features.v2_prematch import _v3_market_specs
from model.features.water_lines import _single_team_pmf, derive_team_totals


def test_schedule_load_excludes_target_fixture_for_offline_and_online():
    kickoff = datetime(2025, 1, 20, tzinfo=timezone.utc)
    schedule = [(kickoff - timedelta(days=10), "league"),
                (kickoff - timedelta(days=5), "league"),
                (kickoff, "league")]
    result = compute_schedule_load(schedule, [d for d, _ in schedule], kickoff)
    assert result == (5.0, 1.0, 2.0, 0.0)


def test_high_mean_nb_tail_is_below_error_budget():
    raw_pmf = _single_team_pmf(14.0, "corner", False)
    assert 1.0 - float(raw_pmf.sum()) < 1e-6


def test_derived_team_totals_requires_both_sides():
    assert derive_team_totals({}) is None


def test_online_uses_shared_derived_goal_quotes():
    quotes = {"goal_line": (2.5, 1.9, 1.9), "asian_handicap": (-0.25, 1.9, 1.9)}
    shared = derive_team_totals(quotes)
    odds_json = {
        key: {"closing": {"line": line, "over" if "line" in key else "home": first,
                          "under" if "line" in key else "away": second}}
        for key, (line, first, second) in quotes.items()
    }
    online = {spec[2]: (spec[5], spec[8], spec[6] - 1.0, spec[7] - 1.0)
              for spec in _v3_market_specs(odds_json) if spec[1] == "team_total"}
    assert shared is not None
    assert online["home_goal_ft"] == shared["home_goal_ft"]
    assert online["away_goal_ft"] == shared["away_goal_ft"]


def _asof_spine():
    return pd.DataFrame([
        {"fixture_id": 1, "league": "英超", "season": "2024-25",
         "kickoff_utc": "2025-01-20T21:00:00+00:00", "decision_as_of_utc": "2025-01-20T19:00:00+00:00",
         "status": "finished", "norm_home": "甲队", "norm_away": "乙队", "home_goals": 3, "away_goals": 0,
         "home_yellows": 3, "home_reds": 0, "away_yellows": 2, "away_reds": 0,
         "referee": "Test Ref", "pitch_id": None, "espn_event_id": None,
         "has_pitch_stats": False, "has_pitch_adv": False},
        {"fixture_id": 2, "league": "英超", "season": "2024-25",
         "kickoff_utc": "2025-01-21T00:00:00+00:00", "decision_as_of_utc": "2025-01-20T19:00:00+00:00",
         "status": "scheduled", "norm_home": "甲队", "norm_away": "丙队", "home_goals": np.nan, "away_goals": np.nan,
         "home_yellows": np.nan, "home_reds": np.nan, "away_yellows": np.nan, "away_reds": np.nan,
         "referee": "Test Ref", "pitch_id": None, "espn_event_id": None,
         "has_pitch_stats": False, "has_pitch_adv": False},
    ])


def test_asof_cutoff_hides_21_00_result_from_standings_and_referee(tmp_path):
    db = tmp_path / "asof.sqlite3"
    conn = sqlite3.connect(db)
    conn.executescript("CREATE TABLE fixtures (fixture_id INTEGER PRIMARY KEY, raw_json TEXT);"
                       "CREATE TABLE context_raw (source TEXT, competition TEXT, season TEXT, match_id TEXT, kind TEXT, payload TEXT, fetched_at TEXT);")
    conn.commit()
    conn.close()
    spine = _asof_spine()

    state = build_multi_season_state(spine, db_path=db)
    target_state = state.loc[state.fixture_id.eq(2)].iloc[0]
    assert target_state.home_pts == 0
    assert target_state.home_rank != target_state.away_rank

    referee = compute_match_referee_features(spine, db_path=db, prior_matches=1.0)
    target_ref = referee.loc[referee.fixture_id.eq(2)].iloc[0]
    assert target_ref.ref_hist_n == 0
    assert target_ref.ref_eff_cards_bayes == 4.0


def test_prematch_checkpoint_flush_obeys_19_00_cutoff():
    history = HistoryEventBuffer()
    history.push(1, "2025-01-20T21:00:00+00:00", {"kickoff_utc": "2025-01-20T21:00:00+00:00"})
    state = _restore_and_flush_state({"history_buffer": history.export_state()}, "2025-01-20T19:00:00+00:00")
    assert not state["team_played_ssn"]
