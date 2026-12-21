from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v4.legacy import m3_05_expanded_and_history_runner as runner
from v4.legacy.m3_schedule_utils import effective_sample_size, exponential_weights


def test_fold_fit_drops_all_empty_feature(monkeypatch):
    runner._S.clear()
    runner._S.update({"features": ("live_empty", "signal"),
                      "df": pl.DataFrame({"live_empty": [None] * 8, "signal": [0., 1., 0., 1., 0., 1., 0., 1.]}),
                      "y": np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)})
    seen = []

    class FakeAdapter:
        def fit(self, x, y, weights, seed):
            seen.append(x.shape[1])
            return lambda values: np.zeros((len(values), 1), dtype=np.float64)

    monkeypatch.setattr(runner, "LogisticAdapter", FakeAdapter)
    monkeypatch.setattr(runner, "LightGBMAdapter", FakeAdapter)
    monkeypatch.setattr(runner, "XGBoostAdapter", FakeAdapter)
    runner._fit_heads(np.arange(6), np.arange(6, 8), 37)
    assert seen == [1, 1, 1]


def test_exponential_weights_and_ess_match_contract():
    got = exponential_weights(np.array([0., 180., 360.]), 180)
    np.testing.assert_allclose(got, [1., .5, .25])
    assert effective_sample_size(np.array([1., 1., 1.])) == 3.
    np.testing.assert_allclose(effective_sample_size(got), (1.75 ** 2) / 1.3125)


def test_cycle_reuses_fit_and_excludes_future_and_stress(monkeypatch):
    # 2024-01 与 2024-02 共用 2M 期初模型；所有训练标签成熟时间必须早于首窗。
    months = ["2024-01", "2024-02"]
    start_ns = int(runner._month_bounds(months[0])[0].timestamp() * 1e9)
    future_ns = int(runner._month_bounds(months[-1])[1].timestamp() * 1e9)
    historical = [start_ns - (i + 2) * 86400_000_000_000 for i in range(102)]
    ko = np.asarray([*historical, start_ns - 1, start_ns + 1,
                     start_ns + 20 * 86400_000_000_000, future_ns + 1], dtype=np.int64)
    ready = ko.copy()
    ready[102] = start_ns + 1  # 开赛早于窗，但标签在窗开始后成熟，必须排除。
    seasons = np.array(["2023-24"] * 105 + ["2026-27"])
    runner._S.clear()
    runner._S.update({"ko": ko, "ready": ready, "season": seasons,
                      "y": np.arange(106, dtype=np.int64) % 2, "mid": np.arange(106, dtype=np.int64),
                      "stress": np.array([False] * 105 + [True]),
                      "unit": np.ones(106), "domain": np.array(["big5"] * 106), "league": np.array(["英超"] * 106),
                      "market_category": np.array(["goal"] * 106), "market": np.array(["goal_line"] * 106),
                      "direction": np.array(["over"] * 106), "line": np.ones(106), "odds": np.ones(106),
                      "kickoff": np.array(["2024-01-01T00:00:00Z"] * 106), "days": np.array(["2024-01-01"] * 106),
                      "df": pl.DataFrame({"is_stress_2627": [False] * 105 + [True], "f": np.arange(106, dtype=np.float64)}),
                      "features": ("f",)})
    calls = []
    def fit(fit_idx, val_idx, seed, weights=None):
        calls.append((fit_idx.copy(), val_idx.copy()))
        return {"prob_logit": np.full(len(val_idx), .5), "prob_lgbm": np.full(len(val_idx), .5),
                "prob_xgb": np.full(len(val_idx), .5)}
    monkeypatch.setattr(runner, "_fit_heads", fit)
    task = {"role": "dev", "seed": 37, "months": months, "arm": (None, None, 2), "arm_id": "H_ALL_NONE_2M"}
    receipt = runner._predict_block(task)
    assert receipt["fit_calls"] == 1
    assert len(calls) == 1
    assert np.all(ko[calls[0][0]] < start_ns)
    assert not np.any(seasons[calls[0][0]] == "2026-27")


def test_int64_ids_and_raw_oof_schema():
    huge = np.int64(4_100_000_000)
    frame = pl.DataFrame({"match_id": pl.Series([huge], dtype=pl.Int64), "season": ["2025-26"],
                          "league": ["英超"], "market": ["goal_line"], "market_category": ["goal"],
                          "direction": ["over"], "line": [2.5], "hk_odds": [.9],
                          "kickoff_utc": ["2026-01-01T00:00:00Z"], "y": [1], "unit": [1.],
                          "seed": [37], "arm_id": ["H_36M_NONE_1M"], "role": ["dev"],
                          "prob_logit": [.6], "prob_lgbm": [.7], "prob_xgb": [.65], "prob_a4": [.65], "cal_tail": [False]})
    assert frame.schema["match_id"] == pl.Int64
    assert frame["match_id"][0] == huge
    required = {"match_id", "season", "league", "market", "market_category", "direction", "line", "hk_odds",
                "kickoff_utc", "y", "unit", "seed", "arm_id", "role", "prob_logit", "prob_lgbm", "prob_xgb", "prob_a4", "cal_tail"}
    assert required <= set(frame.columns)


def test_blocks_fit_reuse_only_within_requested_cadence():
    assert runner._blocks(["2024-01", "2024-02", "2024-03"], 2) == [["2024-01", "2024-02"], ["2024-03"]]
    assert runner._blocks(["2024-01", "2024-04"], 3) == [["2024-01"], ["2024-04"]]
