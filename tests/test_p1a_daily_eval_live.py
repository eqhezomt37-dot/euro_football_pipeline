"""P1-A 回归反例：日报消融、风险顺序、仓位 ROI、候选配对与现役策略。"""
import json

import numpy as np
import pandas as pd
import pytest

from model.core import evaluation
from model.pipelines import predict_daily


class _LinearPredictor:
    def __init__(self):
        self.seen = None

    def predict_batch(self, frame):
        self.seen = frame.copy()
        return 2 * frame.f1.to_numpy() + frame.f2.to_numpy(), {}


def test_daily_ablation_zeros_one_feature_and_preserves_isolated_match_peers():
    rows = pd.DataFrame({
        "match_id": ["m1", "m1"], "pair_id": ["ft", "ht"],
        "f1": [1., 1.], "f2": [1., 1.], "_score_row_id": [10, 11],
    })
    predictor = _LinearPredictor()
    matrix, ablated = predict_daily._compute_daily_ablation(rows, ["f1", "f2"], predictor)
    assert (3. - matrix[:, 0]).tolist() == [2., 1.]
    assert ablated.groupby("_abl_feature").size().tolist() == [2, 2]
    assert ablated.groupby("_abl_feature").match_id.nunique().tolist() == [1, 1]
    assert ablated.groupby("_abl_feature").pair_id.nunique().tolist() == [2, 2]
    assert ablated.groupby("_abl_feature").apply(lambda g: g.match_id.iloc[0]).tolist() == ["m1__abl_0", "m1__abl_1"]
    assert predictor.seen.groupby("_abl_feature").apply(lambda g: (g.f1.eq(0).all(), g.f2.eq(0).all())).tolist() == [
        (True, False), (False, True)
    ]


def test_risk_uses_kickoff_order_and_aggregates_simultaneous_results():
    df = pd.DataFrame({
        "match_id": list("abcdef"),
        "kickoff_utc": pd.to_datetime(["2026-01-01", "2026-01-03", "2026-01-05", "2026-01-02", "2026-01-04", "2026-01-06"], utc=True),
        "score": [6, 5, 4, 3, 2, 1], "unit": [1, 1, 1, -1, -1, -1], "hk_odds": [.8] * 6,
    })
    risk = evaluation.evaluate_equity_and_risk(df)["fixed_1u"]
    assert risk["max_drawdown_units"] == pytest.approx(1.4)
    assert risk["longest_losing_streak"] == 1

    simultaneous = pd.DataFrame({
        "match_id": ["a", "b", "c"],
        "kickoff_utc": pd.to_datetime(["2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"], utc=True),
        "unit": [1., -1., -1.], "hk_odds": [.8] * 3,
    })
    risk = evaluation.evaluate_equity_and_risk(simultaneous)["fixed_1u"]
    assert risk["max_drawdown_units"] == pytest.approx(1.2)
    assert risk["max_drawdown_duration"] == 2


def test_roi_bootstrap_uses_summed_pnl_and_stake_per_resampled_week():
    df = pd.DataFrame({
        "week": ["small"] * 2 + ["large"] * 20,
        "pnl_a": [2.] * 2 + [-.1] * 20, "stake_a": [1.] * 2 + [1.] * 20,
        "pnl_b": [0.] * 22, "stake_b": [1.] * 22,
    })
    result = evaluation.block_bootstrap_roi_diff(df, "pnl_a", "pnl_b", stake_a="stake_a", stake_b="stake_b", n_boot=100)
    assert result["mean_diff"] == pytest.approx(df.pnl_a.sum() / df.stake_a.sum())
    assert result["mean_diff"] != pytest.approx((2.0 - .1) / 2)


def test_candidate_pair_uses_full_opportunity_set_strategy_returns():
    df = pd.DataFrame({
        "match_id": [f"m{i}" for i in range(8)], "candidate_id": [f"c{i}" for i in range(8)],
        "week": ["w0"] * 4 + ["w1"] * 4, "season_round_key": ["r0"] * 4 + ["r1"] * 4,
        "score_a": [10, 1, 1, 1, 10, 1, 1, 1], "score_b": [1, 1, 1, 10, 1, 1, 1, 10],
        "unit": [1., 0., 0., -1., 1., 0., 0., -1.],
        "y_unb": [1, 1, 1, 0, 1, 1, 1, 0], "y_win": [1, 1, 1, 0, 1, 1, 1, 0],
    })
    result = evaluation.paired_model_test(df, "score_a", "score_b", k_per_round=1, n_boot=100)
    pair = result["candidate_id_paired"]
    assert pair["mean_diff"] > 0
    assert pair["ci_low"] > 0
    assert pair["p_two_sided"] < .05
    assert pair["n_paired_candidates"] == 0
    assert pair["n_opportunity_candidates"] == 8
