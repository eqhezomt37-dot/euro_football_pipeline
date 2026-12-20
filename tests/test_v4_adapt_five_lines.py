"""五线前向调度、预算、时钟和票键手算；不替代真实选单/结算验收。"""

from dataclasses import replace

import pandas as pd
import pytest

from model.core.selector import REFERENCE_SEASON
from model.policy.auto_adapt import (
    ProductReplay,
    V4_ADAPT_LANES,
    V4_DEV_SEASONS,
    check_reference_placebo,
    run_nested_policy_adapt,
)


def _fixture(lane):
    rows = []
    outcomes = []
    # 机会键跨 32 位且含轨道；JC 机会代表整张组合，ZC 机会代表整期。
    for i, season in enumerate((*V4_DEV_SEASONS, REFERENCE_SEASON)):
        for j, day in enumerate((1, 2, 2)):
            key = f"{lane}:{3_100_000_000 + 10 * i + j}"
            cutoff = pd.Timestamp(year=2022 + i, month=10, day=day, hour=11, tz="UTC")
            rows.append((key, season, cutoff, ("wrong", "winner"), ("winner", "wrong")))
            outcomes.append((key, cutoff + pd.Timedelta(hours=3), "winner"))
    frame = pd.DataFrame(rows, columns=["opportunity_key", "season", "decision_at", "a", "b"])
    labels = pd.DataFrame(outcomes, columns=["opportunity_key", "label_available_at", "winning_ticket"])

    def select(batch, score_col, policy_id):
        assert batch["decision_at"].nunique() == 1
        assert set(batch) == {"season", "decision_at", score_col}
        if policy_id == "disable_optional":
            return {key: () for key in batch.index}
        idx = ("P0", "P1").index(policy_id)
        return {key: (f"{lane}:{ticket[idx]}",) for key, ticket in batch[score_col].items()}

    def evaluate(scope, tickets):
        assert set(scope.index) == set(tickets)
        hits = sum(f"{lane}:{v}" in tickets[k] for k, v in scope["winning_ticket"].items())
        total = sum(bool(keys) for keys in tickets.values())
        return {"hits": hits, "settled": total, "eligible": len(scope)}

    return frame, ProductReplay(
        policy_ids=("P0", "P1"), p0_policy="P0", final_cutoff="2026-06-01T11:00Z",
        outcomes=labels, select=select, evaluate=evaluate,
        rank=lambda m: (m["hits"] / m["settled"],) if m["settled"] else None,
        loo={"P1": {"optional_plugin": "disable_optional"}},
    )


def _run(frame, replay, lane="big5_live", **kwargs):
    return run_nested_policy_adapt(frame, product=replay, lane=lane,
                                   score_a_col="a", score_b_col="b", **kwargs)


@pytest.mark.parametrize("lane", V4_ADAPT_LANES)
def test_five_lanes_independent_budget_frozen_loo_and_stress_placebo(lane):
    frame, product = _fixture(lane)
    dev = _run(frame, product, lane)
    result = _run(frame, product, lane, include_ref_2627=True)
    assert dev["dev_decision_hash"] == result["dev_decision_hash"]
    assert dev["ref_2627"] is None
    assert dev["loo_frozen"]["status"] == "BLOCKED_NO_REFERENCE"
    assert result["equal_budget_k"] == 2
    assert result["final_dev_policies"] == {"A": "P1", "B": "P0"}
    assert tuple(x["season"] for x in result["folds"]) == V4_DEV_SEASONS[1:]
    for i, fold in enumerate(result["folds"], start=1):
        trials = result["budget_receipts"][fold["season"]]
        assert trials["A"]["mature_keys"] == trials["B"]["mature_keys"]
        assert len(trials["A"]["mature_keys"]) == i * 3
        assert [t["policy_id"] for t in trials["A"]["trials"]] == ["P0", "P1"]
        assert [t["policy_id"] for t in trials["B"]["trials"]] == ["P0", "P1"]
        assert fold["fixed"]["A"]["metrics"]["hits"] == 0
        assert fold["adapted"]["A"]["metrics"]["hits"] == 3
        assert fold["adapted"]["B"]["metrics"]["hits"] == 3
        assert set(fold["adapted"]["A"]["ticket_keys"].values()) == {(f"{lane}:winner",)}
        assert trials["A"]["status"] == trials["B"]["status"] == "CHOSEN"
        assert fold["cnr"]["added"] == fold["cnr"]["removed"] == {}
        assert len(fold["cnr"]["common"]) == 3
    assert result["ref_2627"]["status"] == "STRESS_ONLY"
    loo = result["loo_frozen"]["ablations"]
    assert loo["A"]["optional_plugin"]["metrics"] == {"hits": 0, "settled": 0, "eligible": 3}
    assert loo["A"]["optional_plugin"]["added"] == {}
    assert loo["A"]["optional_plugin"]["removed"] == {
        key: [f"{lane}:winner"]
        for key in frame.loc[frame["season"].eq(REFERENCE_SEASON), "opportunity_key"]
    }
    assert loo["B"] == {}
    assert all(t["policy_id"] != "disable_optional" for stage in result["budget_receipts"].values()
               for arm in stage.values() for t in arm["trials"])

    keys = set(frame.loc[frame["season"].eq(REFERENCE_SEASON), "opportunity_key"])
    changed = product.outcomes.loc[product.outcomes["opportunity_key"].isin(keys)].copy()
    changed["winning_ticket"] = "wrong"
    placebo = check_reference_placebo(frame, product=product, stress_outcomes=changed,
                                     lane=lane, score_a_col="a", score_b_col="b")
    assert placebo == {"dev_invariant": True, "dev_decision_hash": dev["dev_decision_hash"],
                       "stress_metrics_changed": True}


def test_exact_cutoff_keeps_group_complete_and_ignores_outer_labels():
    frame, product = _fixture("big5_live")
    first, second = V4_DEV_SEASONS[:2]
    second_start = frame.loc[frame["season"].eq(second), "decision_at"].min()
    labels = product.outcomes.copy()
    labels.loc[1, "label_available_at"] = second_start
    labels.loc[frame["season"].eq(second), "winning_ticket"] = "wrong"
    result = _run(frame, replace(product, outcomes=labels))
    search = result["budget_receipts"][second]
    expected = frame.loc[frame["season"].eq(first), "opportunity_key"].iloc[0]
    assert search["A"]["mature_keys"] == search["B"]["mature_keys"] == [expected]
    assert result["folds"][0]["adapted"]["A"]["policy_id"] == "P1"
    assert result["folds"][0]["adapted"]["A"]["metrics"]["hits"] == 0


@pytest.mark.parametrize("kwargs", [
    {"dev_seasons": (*V4_DEV_SEASONS, REFERENCE_SEASON)},
    {"dev_seasons": (*V4_DEV_SEASONS, "26/27")},
    {"dev_seasons": V4_DEV_SEASONS[::-1]},
    {"dev_seasons": (V4_DEV_SEASONS[0], V4_DEV_SEASONS[0])},
    {"warmup_seasons": 0},
    {"warmup_seasons": 1.5},
    {"warmup_seasons": len(V4_DEV_SEASONS)},
])
def test_v4_rejects_open_duplicate_disordered_and_zero_warmup(kwargs):
    frame, product = _fixture("big5_live")
    with pytest.raises(ValueError, match="season|warmup"):
        _run(frame.iloc[0:0], product, **kwargs)


def test_missing_trial_coverage_is_not_no_action_and_ids_are_unique():
    frame, product = _fixture("big5_live")
    with pytest.raises(ValueError, match="registered policy IDs"):
        _run(frame, replace(product, policy_ids=("P0", "P1", "P1")))
    with pytest.raises(ValueError, match="missing/extra opportunity"):
        _run(frame, replace(product, select=lambda batch, *_: {}))
    with pytest.raises(ValueError, match="one separate outcome"):
        _run(frame, replace(product, outcomes=product.outcomes.iloc[1:]))
    receipt = _run(frame, replace(product, select=lambda batch, *_: {k: () for k in batch.index}))
    assert receipt["final_dev_policies"] == {"A": "P0", "B": "P0"}
    assert all(arm["status"] == "INSUFFICIENT_EVIDENCE_FROZEN_P0"
               for stage in receipt["budget_receipts"].values() for arm in stage.values())
    assert receipt["folds"][0]["fixed"]["A"]["metrics"] == {"hits": 0, "settled": 0, "eligible": 3}


def test_unproven_or_too_late_maturity_fails_closed():
    frame, product = _fixture("big5_live")
    labels = product.outcomes.copy()
    labels["label_available_at"] = labels["label_available_at"].dt.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware"):
        _run(frame, replace(product, outcomes=labels))
    labels = product.outcomes.copy()
    labels.loc[:2, "label_available_at"] = frame["decision_at"].iloc[3]
    with pytest.raises(ValueError, match="no prior mature Dev opportunity"):
        _run(frame, replace(product, outcomes=labels))
