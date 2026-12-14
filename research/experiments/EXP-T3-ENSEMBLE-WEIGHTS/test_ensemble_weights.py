"""双轨融合实验的核心不变量测试。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from run_ensemble_weights import (
    causal_fit_mask, equal_score, production_equal_score,
    _eligible_candidates, _fit_eligible, _select_core, _zpen_scores,
)
from core.picks_common import split_daily_tiers
from model.core.postprocess import apply_zpen


def test_causal_mask_excludes_current_future_and_unmatured_rows() -> None:
    ready = pd.to_datetime([
        "2024-01-01T00:00:00Z",
        "2024-02-01T00:00:00Z",
        "2024-03-01T00:00:00Z",
        "2024-04-01T00:00:00Z",
    ], utc=True)
    source = np.array([0, 1, 2, 2])
    cutoff = pd.Timestamp("2024-03-15T00:00:00Z")
    mask = causal_fit_mask(source, ready, current_window=2, cutoff=cutoff)
    assert mask.tolist() == [True, True, False, False]


def test_equal_weight_matches_production() -> None:
    rng = np.random.default_rng(2718)
    n, components, views, families = 31, 2, 6, 6
    valid = rng.normal(size=(n, components, views, families))
    cal = rng.normal(size=(97, components, views, families))
    scales = np.maximum(cal.std(axis=0), 1e-6)
    scaled = np.clip(valid / scales[None, ...], -3.0, 3.0)
    assert np.max(np.abs(equal_score(scaled) - production_equal_score(valid, cal))) <= 1e-12


def test_linear_stacking_preserves_pair_antisymmetry() -> None:
    rng = np.random.default_rng(314)
    x = rng.normal(size=(12, 36))
    x[1::2] = -x[::2]
    weights = rng.random(36)
    weights /= weights.sum()
    score = x @ weights
    assert np.max(np.abs(score[::2] + score[1::2])) <= 1e-12
    assert np.max(np.abs(x @ np.full(36, 1 / 36) - x.mean(axis=1))) <= 1e-12


def test_fast_core_selection_matches_production() -> None:
    frame = pd.DataFrame({
        "match_id": [1, 1, 2, 2, 3],
        "market_key": ["a", "b", "c", "d", "e"],
        "market": ["A", "B", "C", "D", "E"],
        "side_tag": ["over", "under", "over", "under", "over"],
        "line": [1.5, 2.5, 1.5, 2.5, 1.5],
    })
    score = np.array([2.1, 1.9, 1.8, 1.2, 1.7])
    active = {"thresholds": {"reference": 1.6, "regular": 1.8,
                             "high_confidence": 2.0, "super_signal": 2.2},
              "max_picks_per_match": 1}
    production_input = frame.assign(score=score)
    production = split_daily_tiers(production_input, thresholds=active["thresholds"], match_cap=1)[0]
    frame["_row_pos"] = np.arange(len(frame), dtype=np.int64)
    fast = _select_core(frame, score, active)
    assert fast[["match_id", "score"]].reset_index(drop=True).equals(
        production[["match_id", "score"]].reset_index(drop=True)
    )


def test_all20_reorder_keeps_fit_mask_and_scores_on_original_rows() -> None:
    frame = pd.DataFrame({
        "match_id": [1, 1, 2, 3],
        "mcat": ["goal", "goal", "corner", "card"],
        "kind": ["team_total", "total", "total", "team_total"],
        "is_star": [1, 0, 0, 1],
        "price_origin": ["model_derived", "observed", "observed", "model_derived"],
        "is_half": [0, 0, 0, 0],
        "market": ["derived", "real", "watch", "derived"],
        "market_key": ["home_goal_ft", "goal_total_ft", "corner_total_ft", "away_card_ft"],
        "side_tag": ["over", "under", "over", "under"],
        "line": [2.5, 2.5, 10.5, 1.5],
        "hk_odds": [0.90, 0.90, 0.90, 0.90],
        "round_no": [5, 5, 5, 5],
    })
    active = {"min_season_round": 5, "pool": "all_20", "min_hk": 0.76,
              "watchlist_only_markets": ["watch"],
              "thresholds": {"reference": 1.6, "regular": 1.8,
                             "high_confidence": 2.0, "super_signal": 2.2},
              "max_picks_per_match": 1}
    score = np.array([1.7, 2.4, 1.6, 1.95], dtype=np.float64)

    mask = _fit_eligible(frame, active)
    eligible = _eligible_candidates(frame, active, set(active["watchlist_only_markets"]))
    assert mask.tolist() == [True, True, False, True]
    assert eligible["_row_pos"].to_list() == [1, 0, 3]
    assert eligible.index.tolist() != eligible["_row_pos"].to_list()

    picks = _select_core(eligible, score, active)
    assert picks[["match_id", "score"]].to_dict("records") == [
        {"match_id": 1, "score": 2.4},
        {"match_id": 3, "score": 1.95},
    ]


def test_numpy_zpen_matches_production() -> None:
    valid = pd.DataFrame({
        "match_id": [1, 1, 1, 1], "mcat": ["goal"] * 4, "kind": ["total"] * 4,
        "is_half": [0, 1, 0, 1], "side_tag": ["over", "over", "under", "under"],
        "market_key": ["goal_total_ft", "goal_total_half", "goal_total_ft", "goal_total_half"],
        "market": ["全场大小球"] * 4,
    })
    cal = pd.DataFrame({
        "mcat": ["goal"] * 8, "kind": ["total"] * 8,
        "is_half": [0, 1] * 4,
    })
    valid_raw = np.array([1.7, 0.8, -1.7, -0.8], dtype=np.float64)
    cal_raw = np.array([1.0, 0.7, -1.0, -0.7, 0.6, 0.4, -0.6, -0.4], dtype=np.float64)
    _, fast_015, fast_030 = _zpen_scores(valid, cal, valid_raw, cal_raw)
    fallback = max(float(cal_raw.std()), 1e-6)
    scales = {}
    for key in {("goal", "total", 0), ("goal", "total", 1)}:
        mask = ((cal["mcat"].to_numpy() == key[0]) & (cal["kind"].to_numpy() == key[1])
                & (cal["is_half"].to_numpy() == key[2]))
        sd = float(cal_raw[mask].std())
        scales[key] = max(sd, 1e-6) if sd > 1e-6 else fallback
    source = valid.assign(score=valid_raw)
    prod_015 = apply_zpen(source, "score", gamma=0.15, grp_sd_map=scales)
    prod_030 = apply_zpen(source, "score", gamma=0.30, grp_sd_map=scales)
    assert np.max(np.abs(fast_015 - prod_015)) <= 1e-12
    assert np.max(np.abs(fast_030 - prod_030)) <= 1e-12

