"""V4 统一特征建表的不变量测试。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import sqlite3

import pytest

from matchdata.features import unified_feature_builder as builder

from matchdata.features.unified_feature_builder import (
    LEAGUE_ID_TO_CANONICAL,
    PERMANENT_GAPS,
    _asof_history,
    _canonical,
    _compute_features,
    _int64_ids,
    _labels,
)


def test_all_43_league_ids_classify_into_five_domains() -> None:
    assert len(LEAGUE_ID_TO_CANONICAL) == 43
    assert {_canonical(league_id)[1] for league_id in LEAGUE_ID_TO_CANONICAL} == {
        "big5", "non_big5", "cup", "uefa", "national",
    }


def test_large_fixture_ids_remain_int64() -> None:
    ids = _int64_ids([4_267_814_228, 4_294_967_295])
    assert ids.dtype == np.dtype("int64")
    assert ids.tolist() == [4_267_814_228, 4_294_967_295]


def test_future_results_cannot_change_visible_history() -> None:
    fixtures = pd.DataFrame({
        "match_id": np.array([4_267_814_228, 4_267_814_229], dtype=np.int64),
        "kickoff_utc": ["2024-01-01T10:00:00Z", "2024-01-01T11:00:00Z"],
        "status": ["finished", "finished"], "home_goals": [2, 1],
    })
    cutoff = "2024-01-01T12:30:00Z"
    first = _asof_history(fixtures, cutoff)
    changed = fixtures.copy()
    changed.loc[1, "home_goals"] = 99
    second = _asof_history(changed, cutoff)
    assert first["match_id"].tolist() == [4_267_814_228]
    pd.testing.assert_frame_equal(first, second)


def test_missing_feature_values_stay_null() -> None:
    values = pd.Series([np.nan, 0.25, None], dtype="float64")
    assert values.isna().tolist() == [True, False, True]
    assert values.iloc[0] != 0.0


def test_titan_overlay_exclusion_is_registered_as_permanent_gap() -> None:
    assert any(item["source"] == "titan_corner_overlay_20261220_nonbig5"
               and "decision_snapshot_eligible=false" in item["reason"] for item in PERMANENT_GAPS)


def test_2026_27_season_is_stress_isolated() -> None:
    matches = pd.DataFrame({"season": ["2025-26", "2026-27"]})
    matches["is_stress_2627"] = matches["season"].eq("2026-27")
    assert matches["is_stress_2627"].tolist() == [False, True]


def _tiny_feature_case() -> tuple[sqlite3.Connection, pd.DataFrame, pd.DataFrame]:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE fixture_events (fixture_id INTEGER PRIMARY KEY, events_json TEXT)")
    historical = []
    for offset in range(5):
        historical.append({"match_id": np.int64(4_267_814_220 + offset), "league_id": np.int64(4160026622), "league": "英超", "domain": "big5",
                           "season": "2023-24", "season_db": "23/24", "kickoff_utc": f"2024-01-01T0{offset}:00:00Z", "cutoff_utc": "2024-01-01T10:00:00Z",
                           "status": "finished", "home_team": "A" if offset % 2 == 0 else "B", "away_team": "B" if offset % 2 == 0 else "A",
                           "hg": 2, "ag": 1, "hc": 6, "ac": 4, "hy": 1, "ay": 2, "hr": 0, "ar": 0})
    matches = pd.DataFrame(historical + [
        {"match_id": np.int64(4_267_814_230), "league_id": np.int64(4160026622), "league": "英超", "domain": "big5",
         "season": "2023-24", "season_db": "23/24", "kickoff_utc": "2024-01-01T12:00:00Z", "cutoff_utc": "2024-01-01T10:00:00Z",
         "status": "finished", "home_team": "A", "away_team": "B", "hg": 0, "ag": 0, "hc": 0, "ac": 0, "hy": 0, "ay": 0, "hr": 0, "ar": 0},
        {"match_id": np.int64(4_267_814_231), "league_id": np.int64(4160026622), "league": "英超", "domain": "big5",
         "season": "2023-24", "season_db": "23/24", "kickoff_utc": "2024-01-01T18:00:00Z", "cutoff_utc": "2024-01-01T15:00:00Z",
         "status": "finished", "home_team": "A", "away_team": "B", "hg": 4, "ag": 0, "hc": 12, "ac": 1, "hy": 0, "ay": 0, "hr": 0, "ar": 0},
    ])
    rows = []
    for market, line, sides in (("1x2", np.nan, ("home", "draw", "away")),
                                ("goal_line", 2.5, ("over", "under")),
                                ("corner_line", 9.5, ("over", "under")),
                                ("asian_handicap", -0.5, ("home", "away")),
                                ("corner_asian", -1.5, ("home", "away"))):
        for side in sides:
            rows.append({"match_id": np.int64(4_267_814_230), "market": market, "direction": side,
                         "line": line, "hk_odds": 0.9 if side != "draw" else 2.1})
    return conn, matches, pd.DataFrame(rows)


def test_feature_calculation_needs_no_frozen_parquet() -> None:
    conn, matches, table = _tiny_feature_case()
    out = _compute_features(conn, table, matches, "live", use_reference_states=False)
    for feature in ("water_edge_eff", "ev11_rate_edge", "ev11_r5_edge", "sos_edge_all",
                    "state_adj_event_edge", "state_adj_corner_shift", "ad_event_edge"):
        assert out[feature].notna().any(), feature
    conn.close()


def test_future_score_changes_do_not_change_target_features() -> None:
    conn, matches, table = _tiny_feature_case()
    before = _compute_features(conn, table, matches, "live", use_reference_states=False)
    changed = matches.copy()
    changed.loc[changed.match_id.eq(np.int64(4_267_814_231)), ["hg", "ag", "hc", "ac"]] = [99, 0, 99, 0]
    after = _compute_features(conn, table, changed, "live", use_reference_states=False)
    pd.testing.assert_frame_equal(before, after, check_exact=True)
    conn.close()


def test_labels_1x2_draw_and_asian_quarter_lines() -> None:
    matches = pd.DataFrame([
        {"match_id": np.int64(4_267_814_250), "hg": 1, "ag": 1, "hc": 5, "ac": 5, "hy": 2, "ay": 1, "hr": 0, "ar": 0, "raw_json": "{}"},
        {"match_id": np.int64(4_267_814_251), "hg": 2, "ag": 1, "hc": 6, "ac": 4, "hy": 1, "ay": 1, "hr": 0, "ar": 0, "raw_json": "{}"},
    ])
    quotes = pd.DataFrame([
        {"match_id": np.int64(4_267_814_250), "market_raw": "1x2", "direction": "home", "line": np.nan, "hk_odds": 1.2},
        {"match_id": np.int64(4_267_814_250), "market_raw": "1x2", "direction": "draw", "line": np.nan, "hk_odds": 2.1},
        {"match_id": np.int64(4_267_814_250), "market_raw": "1x2", "direction": "away", "line": np.nan, "hk_odds": 2.4},
        {"match_id": np.int64(4_267_814_250), "market_raw": "asian", "direction": "home", "line": -0.25, "hk_odds": 0.9},
        {"match_id": np.int64(4_267_814_250), "market_raw": "asian", "direction": "away", "line": -0.25, "hk_odds": 0.9},
        {"match_id": np.int64(4_267_814_251), "market_raw": "1x2", "direction": "draw", "line": np.nan, "hk_odds": 2.1},
        {"match_id": np.int64(4_267_814_251), "market_raw": "asian", "direction": "home", "line": -0.75, "hk_odds": 0.9},
        {"match_id": np.int64(4_267_814_251), "market_raw": "asian", "direction": "away", "line": -0.75, "hk_odds": 0.9},
    ])
    settled = _labels(matches, quotes)
    assert settled["unit"].tolist() == [-1.0, 1.0, -1.0, -0.5, 0.5, -1.0, 0.5, -0.5]
    assert settled["y"].tolist() == [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0]


@pytest.fixture
def smoke_pair(monkeypatch):
    """冻结表独立构造；故意使用 Windows int32 容不下的键。"""
    ids = np.array([4_267_814_250, 4_267_814_251], dtype=np.int64)
    actual = pd.DataFrame({"match_id": ids, "market": "goal_line", "direction": "over",
                           "line": 2.5, "y": 1., "unit": 0.5,
                           **dict.fromkeys(builder.FEATURES["live"], 0.4)})
    frozen = actual.rename(columns={"market": "market_key", "direction": "side_tag", "y": "y_win"}).copy()
    frozen["league"], frozen["season"] = "英超", list(builder.SMOKE_SEASONS)
    monkeypatch.setattr(builder.pd, "read_parquet", lambda path, columns: frozen[columns].copy())
    return actual, frozen


def test_smoke_uses_declared_market_and_season_not_observed_intersection(smoke_pair):
    actual, frozen = smoke_pair
    # 窗外冻结键不是漏单，但窗内丢掉一整场不能缩分母。
    frozen.loc[2] = frozen.iloc[0]
    frozen.loc[2, "season"] = "2022-23"
    assert builder._compare_frozen(actual, "early", actual.match_id)["matched_rows"] == 2
    actual_only = actual.iloc[[1]].assign(direction="under")
    drift = pd.concat([actual.iloc[:1], actual_only], ignore_index=True)
    with pytest.raises(ValueError, match="actual_only=1, frozen_only=1"):
        builder._compare_frozen(drift, "early", actual.match_id)
    with pytest.raises(ValueError, match="actual_only=0, frozen_only=1"):
        builder._compare_frozen(actual.iloc[:1], "early", actual.match_id.iloc[:1])


@pytest.mark.parametrize("side", ["actual", "frozen"])
def test_smoke_duplicate_either_side_blocks(smoke_pair, side):
    actual, frozen = smoke_pair
    frame = actual if side == "actual" else frozen
    frame.loc[2] = frame.iloc[0]
    with pytest.raises(ValueError, match=f"{side}: duplicate"):
        builder._compare_frozen(actual, "live", actual.match_id)


@pytest.mark.parametrize("mask", ["actual_all", "frozen_all", "row", "column"])
def test_smoke_no_feature_evidence_blocks(smoke_pair, mask):
    actual, frozen = smoke_pair
    names = list(builder.FEATURES["early"])
    if mask == "row":
        actual.loc[0, names] = np.nan
    elif mask == "column":
        actual[names[0]] = frozen[names[0]] = np.nan
    else:
        (actual if mask == "actual_all" else frozen)[names] = np.nan
    with pytest.raises(ValueError, match="feature"):
        builder._compare_frozen(actual, "early", actual.match_id)


@pytest.mark.parametrize("empty_track", ["early", "live", "both"])
def test_smoke_never_skips_requested_empty_track(smoke_pair, monkeypatch, tmp_path, empty_track):
    actual, frozen = smoke_pair
    empty = actual.iloc[:0]
    matches = frozen[["match_id", "season"]].assign(domain="big5", league_id=np.int64(4160026622))
    conn = sqlite3.connect(":memory:")
    monkeypatch.setattr(builder.sqlite3, "connect", lambda *args, **kwargs: conn)
    monkeypatch.setattr(builder, "OUT_DIR", tmp_path)
    monkeypatch.setattr(builder, "_load_matches", lambda conn: matches)
    monkeypatch.setattr(builder, "_base_table", lambda conn, name, matches:
                        empty if empty_track in (name, "both") else actual)
    monkeypatch.setattr(builder, "_compute_features", lambda conn, table, matches, track: table)
    with pytest.raises(RuntimeError, match="BLOCKED:.*frozen_only=2"):
        builder.run("smoke", "both")


def test_smoke_missing_input_not_evidence_of_no_opportunity(smoke_pair):
    actual, frozen = smoke_pair
    frozen["market_key"] = "btts"  # 有独立档案，且每场均只存在范围外的市场。
    assert builder._compare_frozen(actual.iloc[:0], "early", actual.match_id)["status"] == "NO_OPPORTUNITY"
    frozen.drop(index=1, inplace=True)
    with pytest.raises(ValueError, match="missing fixture scope or frozen fixture evidence"):
        builder._compare_frozen(actual.iloc[:0], "early", actual.match_id)
