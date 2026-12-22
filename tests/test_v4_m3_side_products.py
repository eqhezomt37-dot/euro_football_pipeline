"""M3.10 预注册与合成手算；不执行现役数据回放、实验筛选或训练。"""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from model.core.evaluation import drawdown_curve
from matchdata.clock import planned_cutoff, utc_time
from products.policy import ZCPolicy, run_zc_policy, settle_jc_ticket, settle_ww_pick


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "configs/plans/m3_side_products_specs.json"
PRODUCTS = ROOT / "configs/products.json"


@pytest.fixture(scope="module")
def specs():
    return json.loads(PLAN.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def groups(specs):
    return {group["products"][0]: group for group in specs["groups"]}


def test_three_groups_have_independent_product_schema(specs, groups):
    products = json.loads(PRODUCTS.read_text(encoding="utf-8"))["products"]
    assert specs["schema"] == 1 and specs["status"] == "PREREGISTRATION_ONLY"
    assert len(specs["groups"]) == len(groups) == 3
    assert set(groups) == {"ww_win_dd", "jc_big5_2x1", "zc_leadgen"}
    assert len({group["group_id"] for group in groups.values()}) == 3
    for lane_id, group in groups.items():
        assert group["products"] == [lane_id] and "lane_id" not in group
        assert group["stage"] == "M3.10" and group["clock"] == products[lane_id]["clock"]
        assert f"{lane_id}:B1" in group["prerequisites"]
        assert group["arms"][0]["recipe_key"] == products[lane_id]["predictor"]
        assert set(group["grain"]) == {"opportunity", "decision", "settlement", "paired_block"}
        assert all(group["grain"].values()) and group["notes"] and group["clock_contract"]
        assert not {"unbeaten_rate", "big5_pure_unit", "universal_score"} & set(group["primary_metrics"])
    assert len({tuple(group["primary_metrics"]) for group in groups.values()}) == 3

    ww, jc, zc = (groups[lane] for lane in ("ww_win_dd", "jc_big5_2x1", "zc_leadgen"))
    assert ww["feature_candidate"] == jc["feature_candidate"] == {
        "feature_set_id": "ww_jc_shared_early_19_candidate", "feature_count": 19,
        "candidate_only": True, "freeze_names_order_and_hash_before_fit": True,
    }
    assert "feature_candidate" not in zc
    assert jc["primary_metrics"] == ["fixed_budget_ticket_net_return", "sales_day_ticket_drawdown"]
    assert "whole_ticket_hit_rate" in jc["diagnostics"]
    assert set(zc["plays"]) == {"rj9", "sfc14"}
    for key in ("head_scope", "settlement_unit"):
        assert len({play[key] for play in zc["plays"].values()}) == 2
    assert all(play["budget"] == "frozen_per_play_B1_budget_same_for_all_arms" for play in zc["plays"].values())


def test_four_to_six_arms_same_bounds_and_no_open_season(specs, groups):
    limits = specs["constraints"]
    assert (limits["min_arms"], limits["max_arms"]) == (4, 6)
    assert "HOLD" in limits["binding_rule"]
    assert limits["max_finalists_per_group"] == 2
    assert limits["cartesian_grid"] is False and limits["universal_score"] is False
    assert limits["same_eligible_keys_and_budget_per_group"] is True
    assert limits["shared_feature_inputs_do_not_share_heads_or_thresholds"] is True
    assert set(limits["slices"]) == {"big5", "non_big5", "cup", "league", "quarter"}
    assert limits["timezone"] == "UTC" and limits["id_dtype"] == "int64"
    assert limits["dev_seasons"] == ["2022-23", "2023-24", "2024-25", "2025-26"]
    assert limits["comparison_seasons"] == limits["dev_seasons"][1:]
    assert limits["stress"] == {
        "season": "2026-27", "role": "exposure_only", "tuning_allowed": False,
        "selection_allowed": False, "promotion_allowed": False,
    }
    candidates = []
    for group in groups.values():
        arms = group["arms"]
        ids = [arm["arm_id"] for arm in arms]
        assert 4 <= len(ids) <= 6 and ids[0] == limits["fixed_first_arm"] == "B1"
        assert len(set(ids)) == len(ids)
        assert 4 <= len({arm["recipe_key"] for arm in arms}) <= 6
        assert len({arm["recipe_key"] for arm in arms}) == len(arms)
        assert arms[0]["change"] == "none"
        assert all(set(arm) == {"arm_id", "change", "recipe_key", "recipe"}
                   and arm["recipe_key"] and arm["recipe"] for arm in arms)
        assert all(arm["change"] != "none" for arm in arms[1:])
        candidates.extend(ids[1:])
    assert len(candidates) == len(set(candidates))


def test_alternate_fit_and_ranking_are_not_renamed_baselines(groups):
    ww, jc, zc = (groups[lane] for lane in ("ww_win_dd", "jc_big5_2x1", "zc_leadgen"))
    assert ww["arms"][3]["recipe_key"] == "ww_ordered_conditional_margin7"
    assert ww["arms"][3]["change"] == "ordinal_factorization_only"
    assert jc["arms"][3]["recipe_key"] == "jc_min_leg_then_ticket_hit"
    assert jc["arms"][3]["change"] == "ticket_ranking_only"
    assert zc["arms"][1]["recipe_key"] == "zc_wdl_brier"
    assert zc["arms"][1]["change"] == "fit_loss_only"

    # 同一正确赛果下，对数损失偏好较高真类概率，Brier 另计概率放错到其余类的代价。
    probs = np.array([[.60, .39, .01], [.55, .225, .225]])
    truth = np.array([1., 0., 0.])
    assert np.argmin(-np.log(probs[:, 0])) == 0
    assert np.argmin(np.square(probs - truth).sum(axis=1)) == 1
    # 规则 B 按整票 p_hit；改看较弱一腿的概率会反转这一对合法候选的顺序。
    legs = np.array([[.90, .56], [.70, .70]])
    assert np.argmax(legs.prod(axis=1)) == 0
    assert np.argmax(legs.min(axis=1)) == 1


@pytest.mark.parametrize(("option", "score", "result"), [
    ("win_home", (1, 0), "won"), ("win_home", (0, 0), "lost"),
    ("dd_home", (0, 0), "won"), ("dd_home", (2, 0), "lost"),
    ("dd_away", (0, 1), "won"), ("dd_away", (1, 0), "lost"),
])
def test_ww_keeps_win_and_directional_double_draw_separate(option, score, result):
    assert settle_ww_pick({"option": option, "display_odds": 1.7}, score)["result"] == result


def _zc_replay(group, sale_end, contract_in, rollover):
    """合成适配器：审计滚存的开奖和可见性，不把滚存送入选择/评分。"""
    cutoff = planned_cutoff(group["clock"], sale_end_at=sale_end)
    fields = group["decision_input_fields"]
    inputs = {key: contract_in[key] for key in fields}
    audit_amount = None
    if group["rollover_contract"]["audit_requires_prior_issue_and_draw_available_by_cutoff"]:
        try:
            draw_at = utc_time(rollover["draw_at"])
            available_at = utc_time(rollover["available_at"])
        except ValueError:
            draw_at = available_at = None  # 缺可用时点即未知，不回填。
        if (rollover["draw_num"] < inputs["draw_num"] and draw_at is not None
                and draw_at <= available_at <= cutoff):
            audit_amount = rollover["pool_yuan"]
    selection = run_zc_policy(
        inputs["slot_ordered_probabilities"],
        config=inputs["frozen_play_budget_and_thresholds"],
    )
    return audit_amount, {
        play: (selection[play], selection[play]["p_pred"]) for play in group["plays"]
    }


@pytest.mark.parametrize(("draw_offset", "available_offset", "draw_num"), [
    (1, 2, "601"),    # 相邻上期在本期冻结后开奖。
    (-1, 1, "601"),   # 已开奖但迟于本期冻结才可见。
    (-2, -1, "602"),  # 不是已开奖的前一期，即使时间声称合法。
    (-2, None, "601"),  # 没有实际可用时点，不能回填。
    (1, -1, "601"),   # 脏数据：可用时间早于来源。
])
def test_zc_future_rollover_preserves_current_selection_and_score(groups, draw_offset, available_offset, draw_num):
    group = groups["zc_leadgen"]
    assert group["rollover_contract"] == {
        "selection_allowed": False, "scoring_allowed": False, "future_rollover_action": "ignore",
        "audit_requires_prior_issue_and_draw_available_by_cutoff": True,
        "known_amount_role": "post_decision_accounting_only", "missing_time": "unknown_no_backfill",
    }
    sale_end = datetime(2025, 11, 9, 20, tzinfo=timezone(timedelta(hours=8)))
    cutoff = planned_cutoff(group["clock"], sale_end_at=sale_end)
    assert cutoff == datetime(2025, 11, 9, 9, tzinfo=timezone.utc)
    assert cutoff == sale_end - timedelta(minutes=group["sale_end_offset_minutes"])
    inputs = {
        "draw_num": "602",
        "slot_ordered_probabilities": [(.7, .2, .1)] * 14,
        "frozen_play_budget_and_thresholds": ZCPolicy(
            rj9_budget=2, sfc14_budget=4, rj9_top50_threshold=0., sfc14_top50_threshold=0.,
        ),
    }
    rollover = {
        "draw_num": draw_num, "pool_yuan": 1000,
        "draw_at": cutoff + timedelta(minutes=draw_offset),
        "available_at": None if available_offset is None else cutoff + timedelta(minutes=available_offset),
    }
    audit_before, before = _zc_replay(group, sale_end, inputs, rollover)
    audit_after, after = _zc_replay(group, sale_end, inputs, {**rollover, "pool_yuan": 999999})
    assert audit_before is audit_after is None and before == after
    assert before["rj9"][0]["stake_yuan"] == 2 and before["sfc14"][0]["stake_yuan"] == 4
    assert all(score > 0 for _, score in before.values())  # 确保确实有出票、有评分。
    # 边界正例：刚好到截止时已知的上期金额进入审计，但仍不进入本期评分。
    audit, same_selection = _zc_replay(group, sale_end, inputs, {
        **rollover, "draw_num": "601", "draw_at": cutoff - timedelta(minutes=1), "available_at": cutoff,
    })
    assert audit == 1000 and same_selection == before


def test_jc_daily_drawdown_is_from_whole_ticket_cash_and_keeps_int64(specs, groups):
    group = groups["jc_big5_2x1"]
    terms = group["ticket"]
    assert terms["drawdown_grain"] == "whole_ticket_net_aggregated_by_sales_day_bjt"
    assert terms["cash_basis"] == "published_gross_minus_whole_ticket_stake"
    assert terms["split_stake_across_legs"] is False and terms["distinct_fixtures"] is True
    assert terms["legs"] == 2 and terms["stake_cents"] == 100000
    # 第一注全中，另两注各中一腿仍亏整票；第四注未结算不写成 0。
    ids = np.arange(2**32 - 8, 2**32, dtype=np.int64).reshape(-1, terms["legs"])
    dates = pd.to_datetime(["2025-11-10", "2025-11-10", "2025-11-11", "2025-11-11"])
    leg_scores = [(2, 0), (1, 0), (1, 0), (0, 1), (1, 0), (0, 1), (1, 0)]
    results = {str(fid): score for fid, score in zip(ids.ravel(), leg_scores)}
    gross_cents = [300000, 0, 0, None]
    day_cash = []
    outcomes = []
    settled_leg_outcomes = []
    for fids, date, gross in zip(ids, dates, gross_cents):
        ticket = {"legs": [{"match_id": fid, "option": "had_h"} for fid in fids], "combined_odds": 3.0}
        receipt = settle_jc_ticket(ticket, results)
        assert len(set(fids)) == 2
        assert all(isinstance(leg["match_id"], np.int64) for leg in receipt["legs"])
        outcomes.append(receipt["result"])
        if receipt["result"] != "pending":
            settled_leg_outcomes.extend(leg["result"] for leg in receipt["legs"])
            day_cash.append((date, gross - terms["stake_cents"]))
    assert ids.dtype == np.dtype(specs["constraints"]["id_dtype"]) and ids.min() > 2**31
    assert outcomes == ["won", "lost", "lost", "pending"]
    assert (outcomes.count("won"), len(day_cash)) == (1, 3)
    assert (settled_leg_outcomes.count("won"), len(settled_leg_outcomes)) == (4, 6)
    daily = pd.DataFrame(day_cash, columns=["sales_day", "net_cents"]).groupby("sales_day").sum()
    assert daily["net_cents"].tolist() == [100000, -100000]
    assert drawdown_curve(daily["net_cents"].to_numpy()).max() == 100000
    # 单票事件曲线和按销售日聚合的曲线不同，不可混用。
    assert drawdown_curve(np.array([cash for _, cash in day_cash])).max() == 200000
