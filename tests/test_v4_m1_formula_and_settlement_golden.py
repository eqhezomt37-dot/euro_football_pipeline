"""M1 黄金算例：期望值独立手算；只消费内存快照，不证明生产 A/A。"""

import math

import numpy as np
import pandas as pd
import polars as pl
import pytest

from infrastructure.eval_protocol import (
    evaluate_15col_bridge,
    paired_block_bootstrap,
    probability_diagnostics,
    score_diagnostics,
)
from legacy.m3_eval_cards import build_eval_card
from dataprep.odds import standardize_corner_quotes
from products.policy import settle_market_rows
from products.settlement import five_state_geometry, settle_contract_unit, settlement_pnl
from core.settlement import settle_contract_unit as frozen_contract_unit
from model.core.evaluation import settlement_pnl as frozen_pnl


MATCH = np.int64(2**31 + 17)
# 90 分钟 1:1；加时另记 2:2、点球 4:3。后两组数字不能用于结算。
REGULATION = {
    "actual_home_score": 1, "actual_away_score": 1,
    "extra_time_home_score": 2, "extra_time_away_score": 2,
    "penalty_home_score": 4, "penalty_away_score": 3,
}


@pytest.mark.parametrize("kind,side,lines", [
    ("hcap", "home", (+0.5, +0.25, 0.0, -0.25, -0.5)),
    ("hcap", "away", (+0.5, +0.25, 0.0, -0.25, -0.5)),
    ("total", "over", (1.5, 1.75, 2.0, 2.25, 2.5)),
    ("total", "under", (2.5, 2.25, 2.0, 1.75, 1.5)),
])
@pytest.mark.parametrize("slot,pure,water", [
    pytest.param(0, +1.0, +0.78, id="FW"),
    pytest.param(1, +0.5, +0.39, id="HW"),
    pytest.param(2, 0.0, 0.0, id="P"),
    pytest.param(3, -0.5, -0.5, id="HL"),
    pytest.param(4, -1.0, -1.0, id="FL"),
])
def test_regulation_five_states_and_two_ledgers(kind, side, lines, slot, pure, water):
    # 每档单独过正式双账入口，避免合计恰好抵消错误。港水 0.78，输半赔半注。
    row = {"match_id": MATCH, "mcat": "goal", "kind": kind, "side_tag": side,
           "is_half": False, "exec_line": lines[slot], "hk_odds": 0.78,
           "kickoff_utc": pd.Timestamp("2025-01-10T19:00:00Z"),
           "season": "2024-25", "sales_day": "2025-01-10"}
    # 同份比赛事实，先核五态（含主客统计），再独立按实水结算；逐值零容差。
    observed = settle_contract_unit(REGULATION, row, row)
    assert observed == frozen_contract_unit(REGULATION, row, row)
    assert observed[0] == pure
    unit, hk = np.array([observed[0]]), np.array([row["hk_odds"]])
    np.testing.assert_array_equal(settlement_pnl(unit, hk), frozen_pnl(unit, hk))
    assert settlement_pnl(unit, hk).item() == water
    settled = settle_market_rows([row], {str(MATCH): REGULATION})
    assert settled[0]["unit"] == pure
    metrics = evaluate_15col_bridge(pd.DataFrame(settled))
    assert (metrics["picks"], metrics["pure_unit"], metrics["pnl_u"]) == (1, pure, water)


def test_k01_2_settlement_uses_regulation_time_fields_only():
    base = {
        "actual_home_score": 2, "actual_away_score": 1,
        "主队全场进球": 2, "客队全场进球": 1,
        "主队全场角球": 5, "客队全场角球": 3,
        "主队全场牌数": 2, "客队全场牌数": 4,
    }
    with_extra = {**base, "extra_time_home_score": 4, "extra_time_away_score": 3,
                  "penalty_home_score": 5, "penalty_away_score": 4}
    cases = [
        ({"kind": "total", "mcat": "goal", "side_tag": "over"}, {"exec_line": 2.5}),
        ({"kind": "hcap", "mcat": "goal", "side_tag": "home"}, {"exec_line": -0.5}),
        ({"kind": "total", "mcat": "corner", "side_tag": "over"}, {"exec_line": 7.5}),
    ]
    # 给同一份 90 分钟赛果补上加时和点球字段，三个盘口的结算都应相同。
    for forecast, decision in cases:
        assert frozen_contract_unit(base, decision, forecast) == (
            frozen_contract_unit(with_extra, decision, forecast)
        )


@pytest.mark.parametrize("half,kind,side,line,pure,water", [
    ((0, 0), "hcap", "home", -.25, -.5, -.5),
    ((0, 0), "hcap", "away", +.25, +.5, +.39),
    ((0, 0), "total", "over", 0., 0., 0.),
    ((0, 0), "total", "under", .25, +.5, +.39),
    ((1, 0), "hcap", "home", -.25, 1., .78),
    ((1, 0), "total", "under", .25, -1., -1.),
])
def test_half_score_five_states_and_two_ledgers(half, kind, side, line, pure, water):
    # 半场 0:0 主让 -0.25 拆成 0（走）和 -0.5（输）；全场 2:1 会给出相反结果。
    facts = {"actual_home_score": 2, "actual_away_score": 1,
             "主队半场进球": half[0], "客队半场进球": half[1]}
    row = {"match_id": MATCH, "kind": kind, "mcat": "goal", "side_tag": side,
           "is_half": True, "exec_line": line, "hk_odds": .78}
    settled = settle_market_rows([row], {str(MATCH): facts})
    assert settled[0]["unit"] == pure
    assert frozen_contract_unit(facts, row, row)[0] == pure
    assert settlement_pnl(np.array([pure]), np.array([.78])).item() == water


def test_selected_side_handicap_on_non_draw():
    # 2:1 时主让 0.75 赢半，反买客受让 0.75 输半，绝不能正反都返回同一档。
    rows = [{"match_id": MATCH, "mcat": "goal", "kind": "hcap", "is_half": False,
             "side_tag": side, "exec_line": line} for side, line in [("home", -0.75), ("away", 0.75)]]
    settled = settle_market_rows(rows, {str(MATCH): {"actual_home_score": 2, "actual_away_score": 1}})
    assert [pick["unit"] for pick in settled] == [0.5, -0.5]


def _opportunities():
    # 第三、四条同场；若按行取 Top-2，会错报 1/2 而非 2/2。
    rows = []
    for i, (fid, p, target) in enumerate([
        (MATCH + np.int64(2), 0.125, 0), (MATCH + np.int64(1), 0.25, 1),
        (MATCH, 0.75, 0), (MATCH, 0.875, 1),
    ]):
        arm = {"selected": False, "score": p, "probability": p}
        rows.append({"unit_id": fid, "opportunity_id": str(i), "sales_day": "2025-01-10",
                     "season": "2024-25", "domain": "big5", "competition": "league",
                     "outcome": bool(target), "prediction_target": target,
                     "baseline": dict(arm), "candidate": dict(arm)})
    return rows


def test_ic_rank_ic_probability_and_per_fixture_topk():
    rows = _opportunities()
    scores = [r["baseline"]["score"] for r in rows]
    y = [r["prediction_target"] for r in rows]
    # 中心化分数 = [-3,-2,2,3]/8，中心化 y = [-1,1,-1,1]/2。
    # 分数秩中心化为 [-1.5,-.5,.5,1.5]；二元目标的中秩中心化为 [-1,1,-1,1]。
    rank_ic = 1 / math.sqrt(5)
    expected = {"brier": 37 / 128, "log_loss": math.log(32 / 7) / 2}
    assert score_diagnostics(scores, y, ())["spearman_rank_ic"] == pytest.approx(rank_ic, abs=1e-12)
    # 两个等宽箱各 2 条，观测率均 1/2，均值为 3/16 与 13/16。
    assert probability_diagnostics(scores, y, bins=2) == pytest.approx(
        {**expected, "ece": 5 / 16}, abs=1e-12)
    card = build_eval_card("big5_live", rows, top_k=2)["dev"]["total"]["candidate"]
    assert {k: card[k] for k in ("ic", "rank_ic", "brier", "log_loss")} == pytest.approx(
        {"ic": 1 / math.sqrt(26), "rank_ic": rank_ic, **expected}, abs=1e-12)
    assert card["top_k"] == {"k": 2, "status": "OK", "unbeaten_rate": 1.0}
    short = build_eval_card("big5_live", rows, top_k=4)["dev"]["total"]["candidate"]
    assert short["top_k"] == {"k": 4, "status": "NOT_COMPARABLE_AT_K", "unbeaten_rate": None}


def test_paired_day_bootstrap_golden_interval_and_fixed_seed():
    # A 日两条差值 -1,+3，B 日一条 +5；抽 AA/AB/BA/BB 仅得 1,7/3,7/3,5。
    args = (["2025-01-10", "2025-01-10", "2025-01-11"], [4, -2, 8], [3, 1, 13])
    report = paired_block_bootstrap(*args, n_resamples=512, seed=42)
    assert report == {"difference_mean": 7 / 3, "ci_low": 1.0, "ci_high": 5.0,
                      "confidence_level": 0.95, "seed": 42, "n_resamples": 512}
    assert report == paired_block_bootstrap(*args, n_resamples=512, seed=42)
    # 只抽一次可区分是否真用了 seed，而非恰巧两次取到相同总体分位数。
    for seed, expected in [(42, 7 / 3), (0, 5.0)]:
        one = paired_block_bootstrap(*args, n_resamples=1, seed=seed)
        assert (one["ci_low"], one["ci_high"]) == (expected, expected)


@pytest.mark.parametrize("line", [None, float("nan")])
def test_missing_market_line_is_not_push_or_a_real_quote(line):
    missing = {"match_id": MATCH, "kind": "total", "mcat": "goal", "side_tag": "over",
               "exec_line": line, "is_half": False}
    assert settle_market_rows([missing], {str(MATCH): REGULATION})[0]["unit"] is None
    # 同一来源同样的双方价格；真零盘口必须保留，缺盘口不得补成零。
    rows = [{"fixture_id": MATCH, "bet365_json": {"corner_asian": {
        "opening": {"line": line, "home": 1.8, "away": 2.0},
        "closing": {"line": 0.0, "home": 1.8, "away": 2.0}}}}]
    quotes = standardize_corner_quotes(rows, [])
    assert quotes.select("fixture_id", "phase", "line").rows() == [(MATCH, "close", 0.0)]
    assert quotes.schema["fixture_id"] == pl.Int64


def test_empty_samples_are_not_measurements():
    assert standardize_corner_quotes([], []).is_empty()
    assert settle_market_rows([], {}) == []
    for fn, args in [(score_diagnostics, ([], [])), (probability_diagnostics, ([], [])),
                     (paired_block_bootstrap, ([], [], []))]:
        with pytest.raises(ValueError, match="非空"):
            fn(*args)
    empty = build_eval_card("big5_live", [], top_k=1)["dev"]["total"]
    assert empty["eligible"] == 0
    assert empty["coverage"]["status"] == "INSUFFICIENT_EVIDENCE"
    assert empty["candidate"]["ic"] is None


def test_five_state_geometry_signed_and_nonnegative_support():
    rows = pd.DataFrame([
        ("hcap", "away", 0.25, 0),
        ("hcap", "home", -0.25, 0),
        ("total", "over", 0.0, 0),
        ("total", "under", 0.0, 0),
        ("team_total", "over", 1.125, 1),
    ], columns=["kind", "side", "line", "is_star"])
    assert five_state_geometry(rows)[2].tolist() == [25, 19, 20, 5, 17]


def test_batch_geometry_scatter_matches_row_reference(monkeypatch):
    from products import settlement

    inputs = [
        ("hcap", "away", -0.25, 0), ("handicap", "home", 0.5, False),
        ("total", "over", 0.0, False), ("total", "under", 0.0, 0),
        ("team_total", "under", 1.125, 1), ("team_total", "over", 1.875, True),
        ("hcap", "away", "-0.25", False), ("total", "over", 2.5, True),
        ("total", "over", "2.50", 0),
    ]
    indices = np.random.default_rng(42).integers(len(inputs), size=32000)
    rows = pd.DataFrame([inputs[i] for i in indices], columns=["kind", "side", "line", "is_star"])
    rows.index = indices  # 乱序且 index 标签高度重复，不能按标签做回填。
    scalar = settlement._pivot_states
    canonical = [(kind, side, float(line), bool(star)) for kind, side, line, star in inputs]
    # 旧逐行算法独立生成期望值；总盘在枢轴 0 时没有左尾。
    expected = []
    for i in indices:
        kind, side, line, star = canonical[i]
        pivot, states = scalar(kind, side, line, star)
        support = states[1:] if kind in ("team_total", "total") and pivot == 0 else states
        mask = int(np.bitwise_or.reduce([1 << j for j in support]))
        expected.append((pivot, states, mask))

    calls = []
    def record(*key):
        calls.append(key)
        return scalar(*key)

    monkeypatch.setattr(settlement, "_pivot_states", record)
    for actual, reference in zip(five_state_geometry(rows), zip(*expected), strict=True):
        assert actual.dtype == np.dtype("int64")
        np.testing.assert_array_equal(actual, reference)
    assert calls == list(dict.fromkeys(canonical[i] for i in indices))


@pytest.mark.parametrize("column,value", [
    ("line", 1.125), ("line", np.nan), ("line", np.inf), ("line", "bad"),
    ("line", -0.25), ("kind", "bad"), ("kind", None), ("side", "away"),
    ("is_star", "False"), ("is_star", np.nan),
])
def test_batch_geometry_invalid_key_cannot_hide_among_duplicates(column, value):
    rows = pd.DataFrame([("total", "over", 1.25, False)] * 4,
                        columns=["kind", "side", "line", "is_star"], dtype=object)
    rows.loc[2, column] = value
    with pytest.raises((ValueError, TypeError)):
        five_state_geometry(rows)
