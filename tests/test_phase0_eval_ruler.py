"""Phase 0A：从手工配对、逐天枚举重采样独立构造金标准，不读取任何仓外资产。"""
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from dataprep.odds_expand import ALL_20_MARKETS
from infrastructure.eval_protocol import (
    canonical_pair_key,
    validate_canonical_pairs,
    window_calendar_block_bootstrap,
)


def row(side, line, **kwargs):
    return dict(dict(fixture_id=np.int64(2**32 + 17), clock="early_1900",
                     decision_at="2025-03-01T19:00:00+08:00", market="asian_handicap",
                     period="full", side=side, line=line, price_origin="observed"), **kwargs)


def test_two_opposite_home_lines_and_level_ball_do_not_collide():
    # 刻意交错、索引重复：正确键保留主让/客让，位置不依赖 index 或输入相邻。
    df = pd.DataFrame([row("away", -.5), row("home", -.5), row("away", .5),
                       row("home", .5), row("away", 0), row("home", -0.)], index=[9] * 6)
    pairs = validate_canonical_pairs(df)
    assert {k[5]: v for k, v in pairs.items()} == {-2: (1, 2), 2: (3, 0), 0: (5, 4)}
    k = canonical_pair_key(**row("away", .5))
    assert k == (2**32 + 17, "early_1900", pd.Timestamp("2025-03-01T11:00:00Z"),
                 "asian_handicap", "full", -2, "observed")
    assert type(k[0]) is type(k[5]) is np.int64
    assert canonical_pair_key(**row("home", -.5, decision_at="2025-03-01T11:00:00Z")) == k


def test_authoritative_all20_market_names_and_unlined_btts():
    # 市场池独立来源；每一种市场单独校验，不能通过丢弃陌生键得绿。
    rows = []
    for market in sorted(ALL_20_MARKETS | {"btts"}):
        period = "half" if market.endswith(("_half", "_h1")) else "full"
        sides = (("yes", "no") if market == "btts" else ("home", "away") if "asian" in market
                 else ("over", "under"))
        for side in sides:
            rows.append(row(side, None if market == "btts" else -.75 if side == "away" else .75,
                            market=market, period=period))
    pairs = validate_canonical_pairs(pd.DataFrame(rows))
    assert len(pairs) == len(ALL_20_MARKETS) + 1 == 21
    assert {k[3] for k in pairs if k[5] is None} == {"btts"}


def test_same_quote_different_origins_must_pair_only_inside_each_ledger():
    df = pd.DataFrame([row("home", -.25, price_origin="model_derived"), row("away", .25),
                       row("home", -.25), row("away", .25, price_origin="model_derived")])
    pairs = validate_canonical_pairs(df)
    assert {k[-1]: v for k, v in pairs.items()} == {"model_derived": (0, 3), "observed": (2, 1)}
    with pytest.raises(ValueError, match="互补"):
        validate_canonical_pairs(df.iloc[:2])


@pytest.mark.parametrize("rows", [
    [row("home", 0), row("home", 0)],                     # 平手盘双 home 非配对
    [row("away", 0), row("home", 0), row("away", 0)],      # 三行不可配
    [row("home", -.5), row("away", -.5)],                 # 同号盘口
    [row("over", 2, market="goal_line"), row("under", 2.25, market="goal_line")],
    [row("home", -.5), row("away", .5, clock="live_t20")],
    [row("home", -.5), row("away", .5, decision_at="2025-03-01T11:00:01Z")],
    [row("home", 0, market="goal_line"), row("away", 0, market="goal_line")],
])
def test_incomplete_duplicate_or_incompatible_pairs_fail_closed(rows):
    with pytest.raises(ValueError):
        validate_canonical_pairs(pd.DataFrame(rows))


@pytest.mark.parametrize("changes", [
    {"line": Decimal("0.250000000251")}, {"line": True}, {"line": float("nan")},
    {"line": float("inf")}, {"line": None}, {"line": 2**61},
    {"side": "away", "line": -(2**61)}, {"fixture_id": 1.3}, {"fixture_id": True},
    {"fixture_id": 2**63}, {"market": "btts", "side": "yes", "line": 0},
    {"decision_at": "2025-03-01 11:00:00"}, {"price_origin": "unknown"},
])
def test_key_component_rejections(changes):
    with pytest.raises(ValueError):
        canonical_pair_key(**(row("home", 0) | changes))


def test_tick_tolerance_and_int64_high_bits_are_not_float_rounding():
    assert canonical_pair_key(**row("away", Decimal("-0.25000000025")))[5] == 1
    assert canonical_pair_key(**row("home", Decimal("-0.24999999975")))[5] == -1
    assert canonical_pair_key(**row("home", 2**60 + 1))[5] == 2**62 + 4


def test_unbroken_calendar_and_window_local_draws_match_independent_daily_oracle():
    # 每窗两端都有空日、两窗相隔数月；索引只按真实自然日。两臂须用同一组日下标。
    bounds = {"A": ("2024-11-01", "2024-11-16"), "B": ("2025-03-01", "2025-03-15")}
    offsets = [[1, 3, 3, 12, 14], [1, 2, 6, 10, 13]]
    windows, dates, rows = [], [], []
    daily_tables = []
    for idx, (name, (start, end)) in enumerate(bounds.items()):
        grid = pd.date_range(start, end)
        daily = np.zeros((len(grid), 2))
        for j, day in enumerate(offsets[idx]):
            pair = (idx + j / 2, 2 * (j % 3) - idx)
            windows.append(name)
            dates.append(grid[day])
            rows.append(pair)
            daily[day] += pair
        daily_tables.append(daily)
    B, seed = 71, 23
    r = window_calendar_block_bootstrap(windows, dates, rows, window_bounds=bounds, n_boot=B, seed=seed)
    assert r["point_estimate"] == sum(b for a, b in rows) - sum(a for a, b in rows)
    assert r["windows"] == {"A": {"calendar_days": 16, "empty_days": 12},
                            "B": {"calendar_days": 15, "empty_days": 10}}
    rng = np.random.default_rng(seed)
    samples = np.zeros((B, 2))
    for daily in daily_tables:
        # 独立慢路径：原日表上逐块取行加总，不依赖实现中的前缀和或索引编码。
        for length, count in ((7, len(daily) // 7), (len(daily) % 7, 1)):
            starts = rng.integers(0, len(daily) - length + 1, size=(B, count))
            for k in range(B):
                for start in starts[k]:
                    samples[k] += daily[start:start + length].sum(axis=0)
    deltas = samples[:, 1] - samples[:, 0]
    assert r["status"] == "OK" and r["draws_undefined"] == 0
    assert r["se"] == pytest.approx(deltas.std(ddof=1))
    assert (r["ci_low"], r["ci_high"]) == pytest.approx(np.quantile(deltas, [0.025, .975]))
    assert r["p_value"] == np.mean(deltas * np.sign(r["point_estimate"]) <= 0)


def test_full_sample_ratio_not_day_means_and_zero_crossings_not_true_zero_p():
    # 每天注数不同且两臂分母不同；点估计不能由分窗均值或 bootstrap 均值替代。
    days = pd.date_range("2025-02-01", periods=25)
    base = np.arange(1, 26, dtype=float)
    nums = np.column_stack((base / 4, base + 1))
    dens = np.column_stack((base + 2, base + 3))
    direct = nums[:, 1].sum() / dens[:, 1].sum() - nums[:, 0].sum() / dens[:, 0].sum()
    for seed in (0, 83):
        r = window_calendar_block_bootstrap(["w"] * len(days), days, nums, dens,
                                            window_bounds={"w": (days[0], days[-1])}, seed=seed, n_boot=51)
        assert r["point_estimate"] - direct == 0.0
        assert r["p_value"] is None and r["p_upper_bound"] == 1 / 51


def test_zero_denominator_resamples_do_not_forge_zero_or_silently_redraw():
    nums, dens = [[1, 3]], [[2, 4]]
    r = window_calendar_block_bootstrap(["w"], ["2024-11-01"], nums, dens,
                                        window_bounds={"w": ("2024-11-01", "2024-11-30")}, n_boot=100)
    assert r["status"] == "INSUFFICIENT_EVIDENCE" and r["draws_undefined"] > 0
    assert r["point_estimate"] == .25 and all(r[k] is None for k in ("se", "ci_low", "ci_high", "p_value"))


@pytest.mark.parametrize("block", [0, -1, 28, 29, True, 1.5, 14])
def test_reject_bad_or_degenerate_block_lengths(block):
    with pytest.raises(ValueError):
        window_calendar_block_bootstrap(["w"], ["2025-01-01"], [[0, 1]],
                                       window_bounds={"w": ("2025-01-01", "2025-01-14")}, block_days=block)


@pytest.mark.parametrize("day", ["2025-02-01", None, "2025-01-02T19:00:00+08:00"])
def test_reject_day_outside_declared_window_and_missing_or_unconverted_dates(day):
    with pytest.raises(ValueError):
        window_calendar_block_bootstrap(["w"], [day], [[0, 1]],
                                       window_bounds={"w": ("2025-01-01", "2025-01-31")})
