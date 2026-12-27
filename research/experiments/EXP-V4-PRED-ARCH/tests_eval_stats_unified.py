"""统一统计评估器的合成数学边界测试。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


MODULE_PATH = Path(__file__).with_name("eval_stats_unified.py")
SPEC = importlib.util.spec_from_file_location("eval_stats_unified_test", MODULE_PATH)
stats = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stats)


def frame(days: int, values: np.ndarray, *, start: str = "2024-01-01", window: str = "w") -> pd.DataFrame:
    dates = pd.date_range(start, periods=days, freq="D", tz="UTC")
    n = len(values)
    return pd.DataFrame({
        "window_id": window, "kickoff_utc": np.resize(dates, n),
        "match_id": np.arange(n, dtype=np.int64), "market": "goal", "side": "over", "line": 2.5,
        "ev_unit": values.astype(float), "unit": values.astype(float), "hk_odds": 0.9,
    })


def test_identical_prediction_has_exact_zero_delta_and_ci():
    x = frame(16, np.tile(np.array([-1., -.5, 0., .5, 1.]), 4))
    got = stats.paired_bootstrap(x, x.copy(), "full_ic", B=40, seed=7)
    assert got["delta_b_minus_a"] == 0.0
    assert got["ci95_low"] == got["ci95_high"] == 0.0


def test_zero_effect_random_noise_and_known_positive_negative_effects():
    rng = np.random.default_rng(12)
    noise = rng.normal(size=80)
    same = frame(24, noise)
    assert stats.paired_bootstrap(same, same.copy(), "unit_per_pick", B=80)["delta_b_minus_a"] == 0.0
    positive = frame(24, np.ones(80))
    negative = frame(24, -np.ones(80))
    zero = frame(24, np.zeros(80))
    assert stats.paired_bootstrap(zero, positive, "unit_per_pick", B=40)["delta_b_minus_a"] == 1.0
    assert stats.paired_bootstrap(zero, negative, "unit_per_pick", B=40)["delta_b_minus_a"] == -1.0


def test_true_spearman_ic_exactly_recovers_positive_and_negative_order():
    x = np.arange(40, dtype=float)
    a = frame(20, np.random.default_rng(3).permutation(x))
    a["unit"] = x
    positive, negative = frame(20, x), frame(20, -x)
    positive["unit"] = x
    negative["unit"] = x
    pos = stats.paired_bootstrap(a, positive, "full_ic", B=25)
    neg = stats.paired_bootstrap(a, negative, "full_ic", B=25)
    from scipy.stats import spearmanr
    expected_a = spearmanr(a.ev_unit, a.unit).statistic
    assert np.isclose(pos["delta_b_minus_a"], 1.0 - expected_a)
    assert np.isclose(neg["delta_b_minus_a"], -1.0 - expected_a)


def test_circular_sampling_keeps_exact_calendar_day_count():
    for days in (1, 4, 7, 8, 31):
        ix = stats.circular_day_indices(days, 7, np.random.default_rng(days))
        assert len(ix) == days
        assert ((ix >= 0) & (ix < days)).all()


def test_short_window_and_empty_calendar_days_are_explicit():
    # 4 个样本日之间留出空日；窗口轴按真实日历补足为 7 天。
    a = frame(4, np.array([0., 0., 0., 0.]), start="2024-01-01")
    b = frame(4, np.array([1., 1., 1., 1.]), start="2024-01-01")
    b = b.iloc[[0, 3]].copy()
    b["match_id"] = np.array([10, 13], dtype=np.int64)
    got = stats.paired_bootstrap(a, b, "unit_per_pick", B=20, seed=4)
    win = got["sampling"]["windows"][0]
    assert win["calendar_days"] == 4
    assert win["block_length"] == 4
    assert win["draw_days_per_replicate"] == 4
    assert got["sampling"]["natural_sample_sizes"] == {"a": 4, "b": 2, "difference_b_minus_a": -2}


def test_point_ci_position_is_diagnostic_only_and_holm_bh_are_provided():
    rows = [{"p_two_sided": .01}, {"p_two_sided": .04}, {"p_two_sided": .2}]
    stats.adjust_pvalues(rows, "holm")
    stats.adjust_pvalues(rows, "bh")
    assert all("p_holm_adjusted" in x and "p_bh_adjusted" in x for x in rows)
    x = frame(10, np.arange(20, dtype=float))
    result = stats.paired_bootstrap(x, x.copy(), "unit_per_pick", B=20)
    assert result["point_vs_ci_diagnostic"]["inside"] is True


def test_paired_daily_difference_bootstrap_has_exact_daily_axis_length():
    daily = pd.DataFrame({"window": ["w"] * 3, "day": ["2024-01-01", "2024-01-03", "2024-01-05"],
                          "value": [1., -1., 1.], "weight": [2., 1., 3.]})
    result = stats.daily_mean_bootstrap(daily, B=20, seed=3)
    window = result["sampling"]["windows"][0]
    assert result["delta_b_minus_a"] == 4. / 6.
    assert window["calendar_days"] == 5
    assert window["empty_calendar_days"] == 2
    assert window["draw_days_per_replicate"] == 5

