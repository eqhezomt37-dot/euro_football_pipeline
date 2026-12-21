from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from v4.legacy.m3_08_policy_sweep import Metrics, Opportunity, Outcome, Threshold, run_policy_sweep
from v4.legacy.m3_protocol import DEV_SEASONS, STRESS_SEASON


def _evaluate(rows):
    # 合成产品合同：仅用于证明统计和选阈值，非任何现役产品晋级线。
    active = [r.outcome.values for r in rows if r.selected]
    hit = sum(x["won"] for x in active) / len(active) if active else None
    net = sum(x["net"] for x in active)
    loss_count = sum(x["net"] < 0 for x in active)
    return Metrics({"hit_rate": hit, "net": net}, {"loss_count": loss_count},
                   None if hit is None else (hit, -loss_count))


def _scenario(count=10):
    seasons = (*DEV_SEASONS, STRESS_SEASON)
    starts = {s: datetime(2022 + i, 8, 1, tzinfo=timezone.utc) for i, s in enumerate(seasons)}
    rows, prediction, outcomes = [], {}, {}
    for i, season in enumerate(seasons):
        for j in range(count):
            # 超过 float64 的精确整数范围，仍不能在 NumPy 或键比较中并成一条。
            key = f"source:snapshot:quote:{i}-{j}"
            at = starts[season] + timedelta(days=3 + j)
            row = Opportunity(key, np.int64(2**53 + i * count + j), season, at)
            rows.append(row)
            prediction[key] = 0.8 if j else 0.2
            outcomes[key] = Outcome(at + timedelta(hours=4), {"won": j != 0, "net": 1 if j else -1})
    return dict(
        product="big5_early", roster=tuple(rows), scores={"fixed": prediction, "candidate": dict(prediction)},
        outcomes=outcomes, thresholds=tuple(Threshold(name, score) for name, score in
                                            (("B1", 0.1), ("tight", 0.5), ("empty", 0.9), ("all", 0.0))),
        reference_arm="fixed", season_starts=starts,
        report_asof=starts[STRESS_SEASON] + timedelta(days=15), evaluate=_evaluate,
    )


def test_shared_budget_and_frozen_outer_choose_only_past():
    data = _scenario()
    result = run_policy_sweep(**data)
    assert result["shared_budget"] == 4 and result["fit_base_calls"] == 0
    assert result["outer_folds"][DEV_SEASONS[0]]["inner"]["candidate"]["status"] == "FIRST_DEV_FROZEN_B1"
    for index, s in enumerate(DEV_SEASONS[1:], 1):
        fold = result["outer_folds"][s]
        assert fold["by_arm"]["candidate"]["policy_id"] == "tight"
        for arm in ("fixed", "candidate"):
            inner = fold["inner"][arm]
            assert len(inner["trials"]) == 4
            assert inner["common_mature"] == 10 * index
            assert len(inner["mature_keys"]) == len(set(inner["mature_keys"]))
            held_out = {r.key for r in data["roster"] if r.season == s}
            assert not (held_out & set(inner["mature_keys"]))
    assert result["terminal"]["by_arm"]["candidate"]["effective_policy_id"] == "tight"
    assert result["coverage"]["candidate"]["relative_to_b1"] == 37 / 40
    last = result["outer_folds"][DEV_SEASONS[-1]]["by_arm"]["candidate"]
    assert last["fixed_b1"]["quality"]["hit_rate"] == 0.9
    assert last["adapted"]["quality"]["hit_rate"] == 1.0
    assert last["adapted"]["risk"]["loss_count"] == 0
    assert last["coverage"]["confirmed_no_action"] == 1


def test_stress_label_and_score_tamper_has_zero_dev_effect():
    data = _scenario()
    a = run_policy_sweep(**data)
    for row in data["roster"]:
        if row.season == STRESS_SEASON:
            data["scores"]["candidate"][row.key] = float("nan")
            data["scores"]["fixed"][row.key] = -1e10
            data["outcomes"][row.key] = {"invalid_stress_label_is_not_read": object()}
    b = run_policy_sweep(**data)
    assert a == b
    stress = b["stress"]
    assert stress == {"status": "STRESS_ONLY", "opportunities": 10,
                      "scored_by_sweep": False, "selection_allowed": False}


def test_lie_about_stress_season_rejected_by_frozen_calendar():
    data = _scenario()
    rows = list(data["roster"])
    rows[-1] = replace(rows[-1], season=DEV_SEASONS[-1])
    with pytest.raises(ValueError, match="frozen season bounds"):
        run_policy_sweep(**{**data, "roster": rows})


def test_same_time_pending_row_holds_entire_inner_batch_and_outer_tamper_isolation():
    data = _scenario()
    prior = data["roster"][:10]
    cutoff = data["season_starts"][DEV_SEASONS[1]]
    # 恰在外层截止才知道的标签不可用于内层，且不能只保留同窗其他行。
    twins = (replace(prior[0], decision_at=prior[1].decision_at), *data["roster"][1:])
    data["outcomes"][prior[0].key] = replace(data["outcomes"][prior[0].key], ready_at=cutoff)
    a = run_policy_sweep(**{**data, "roster": twins})
    f = a["outer_folds"][DEV_SEASONS[1]]
    mature = set(f["inner"]["candidate"]["mature_keys"])
    assert mature == {r.key for r in prior[2:]}
    for row in twins:
        if row.season == DEV_SEASONS[1]:
            data["outcomes"][row.key] = replace(data["outcomes"][row.key], values={"won": False, "net": -42})
            data["scores"]["candidate"][row.key] = -0.03
    b = run_policy_sweep(**{**data, "roster": twins})
    assert f["inner"] == b["outer_folds"][DEV_SEASONS[1]]["inner"]
    assert f["by_arm"]["candidate"]["policy_id"] == b["outer_folds"][DEV_SEASONS[1]]["by_arm"]["candidate"]["policy_id"]


def test_loo_removes_only_a_historical_season_and_never_influences_gate():
    data = _scenario()
    result = run_policy_sweep(**data)
    assert not result["outer_folds"][DEV_SEASONS[0]]["loo_diagnostic"]
    second = result["outer_folds"][DEV_SEASONS[1]]["loo_diagnostic"][DEV_SEASONS[0]]["candidate"]
    assert second["policy_id"] == "B1" and second["mature_keys"] == ()
    last = result["outer_folds"][DEV_SEASONS[-1]]["loo_diagnostic"]
    assert tuple(last) == DEV_SEASONS[:-1]
    for omitted, arms in last.items():
        for arm in arms.values():
            kept = tuple(r for r in data["roster"] if r.key in arm["mature_keys"])
            assert len(kept) == 20
            assert {r.season for r in kept} == set(DEV_SEASONS[:-1]) - {omitted}
            assert arm["trials_evaluated"] == 4
    assert set(result["terminal"]["loo_diagnostic"]) == set(DEV_SEASONS)


def test_single_season_warning_degrades_without_retuning_outer_folds():
    data = _scenario()
    season = DEV_SEASONS[-1]
    for r in tuple(r for r in data["roster"] if r.season == season)[-2:]:
        data["scores"]["candidate"][r.key] = 0.2
    result = run_policy_sweep(**data)
    assert result["coverage"]["candidate"]["relative_to_b1"] == 35 / 40
    assert result["coverage"]["candidate"]["warning_slices"] == (season, "four_dev_total")
    assert result["coverage"]["candidate"]["status"] == "WARN"
    assert result["terminal"]["by_arm"]["candidate"]["effective_policy_id"] == "B1"
    last = result["outer_folds"][season]["by_arm"]["candidate"]
    assert last["policy_id"] == "tight" and last["coverage"]["relative_to_b1"] == 0.7
    assert result["coverage"]["fixed"]["status"] == "OK"


def test_total_warning_even_when_each_outer_season_clears_its_guard():
    # 完整池上每季恰好 80%，但四季合计未达到更严的 90%。
    data = _scenario()
    for i, row in enumerate(data["roster"]):
        if i % 10 < 2:
            data["scores"]["candidate"][row.key] = -0.1
    result = run_policy_sweep(**data)
    assert result["coverage"]["candidate"]["warning_slices"] == ("four_dev_total",)
    assert result["coverage"]["candidate"]["relative_to_b1"] == 0.8
    handoff = result["terminal"]["by_arm"]["candidate"]
    assert handoff["effective_policy_id"] == "B1" and handoff["effective_arm"] == "fixed"


def test_terminal_candidate_cannot_borrow_walk_forward_coverage():
    data = _scenario()
    season = DEV_SEASONS[-1]
    last_key = [r.key for r in data["roster"] if r.season == season][-1]
    data["scores"]["candidate"][last_key] = 0.2  # 最后一季与 B1 相比剩 8/10。
    result = run_policy_sweep(**data)
    last = result["outer_folds"][season]["by_arm"]["candidate"]
    assert last["policy_id"] == "tight" and last["coverage"]["relative_to_b1"] == 0.8
    assert result["coverage"]["candidate"]["status"] == "OK"  # OOS：10+9+9+8
    assert result["coverage"]["candidate"]["relative_to_b1"] == 0.9
    trace = result["terminal"]["inner"]["candidate"]
    strict = next(t for t in trace["trials"] if t["policy_id"] == "tight")
    assert strict["relative_to_b1"] == 35 / 40 and not strict["coverage_ok"]  # 同一阈值重放 9+9+9+8
    assert result["terminal"]["by_arm"]["candidate"]["selected_on_mature_dev"] == "B1"
    assert result["terminal"]["by_arm"]["candidate"]["effective_policy_id"] == "B1"


def test_missing_prediction_distinct_from_true_no_action_and_no_shrunken_denominator():
    data = _scenario()
    last = [r for r in data["roster"] if r.season == DEV_SEASONS[-1]]
    missing = last[1].key
    del data["scores"]["candidate"][missing]
    result = run_policy_sweep(**data)
    card = result["outer_folds"][DEV_SEASONS[-1]]["by_arm"]["candidate"]
    assert card["coverage"]["missing_keys"] == (missing,)
    assert card["coverage"]["confirmed_no_action"] == 1
    assert card["coverage"]["received"] == 9
    assert card["coverage"]["legal_opportunities"] == 10
    assert card["coverage"]["relative_to_b1"] is None
    assert card["adapted"]["settled_pairs"] == 9
    assert result["coverage"]["candidate"]["status"] == "HOLD"
    assert result["terminal"]["by_arm"]["candidate"]["effective_policy_id"] is None


def test_known_low_score_is_not_pending_or_missing():
    data = _scenario()
    key = data["roster"][0].key
    data["scores"]["candidate"][key] = -0.3
    result = run_policy_sweep(**data)
    cov = result["outer_folds"][DEV_SEASONS[0]]["by_arm"]["candidate"]["coverage"]
    assert cov["received"] == 10 and cov["confirmed_no_action"] == 1 and cov["missing_keys"] == ()


def test_missing_readiness_and_b1_zero_are_not_pass():
    data = _scenario()
    del data["outcomes"][data["roster"][0].key]
    assert run_policy_sweep(**data)["coverage"]["candidate"]["blocked_slices"] == (DEV_SEASONS[0],)
    data = _scenario()
    for row in data["roster"][:10]:
        data["scores"]["fixed"][row.key] = -100
    r = run_policy_sweep(**data)
    assert r["outer_folds"][DEV_SEASONS[0]]["by_arm"]["candidate"]["coverage"]["relative_to_b1"] is None
    assert r["coverage"]["candidate"]["status"] == "HOLD"


def test_empty_future_fold_cannot_peek_at_outcomes_after_report_cutoff():
    data = _scenario()
    rows = data["roster"][:10]
    keys = {r.key for r in rows}
    report_at = rows[-1].decision_at + timedelta(hours=1)
    result = run_policy_sweep(**{**data, "roster": rows, "report_asof": report_at,
                                 "scores": {a: {k: v for k, v in s.items() if k in keys}
                                            for a, s in data["scores"].items()},
                                 "outcomes": {k: outcome for k, outcome in data["outcomes"].items() if k in keys}})
    second = result["outer_folds"][DEV_SEASONS[1]]
    assert second["cutoff"] == report_at.isoformat()
    assert rows[-1].key not in second["inner"]["candidate"]["mature_keys"]
    assert result["coverage"]["candidate"]["status"] == "HOLD"


def test_canonical_digest_exact_int64_and_utc():
    data = _scenario()
    a = run_policy_sweep(**data)
    ids = [r.unit_id for r in data["roster"]]
    assert all(type(x) is np.int64 for x in ids) and len(set(ids)) == len(ids)
    shifted = tuple(replace(r, decision_at=r.decision_at.astimezone(timezone(timedelta(hours=8))))
                    for r in reversed(data["roster"]))
    assert run_policy_sweep(**{**data, "roster": shifted}) == a
    with pytest.raises(ValueError, match="Int64"):
        replace(shifted[-1], unit_id=float(2**53 + 1))
    with pytest.raises(ValueError, match="Int64"):
        replace(shifted[-1], unit_id=np.uint64(2**63))
    with pytest.raises(ValueError, match="timezone-aware"):
        replace(shifted[-1], decision_at=shifted[-1].decision_at.replace(tzinfo=None))


@pytest.mark.parametrize("grid,error", [
    ((Threshold("B1", 0.1), Threshold("two", 0.2)), "4–6"),
    ((Threshold("no_B1", 0.1), Threshold("two", 0.2), Threshold("three", 0.3), Threshold("four", 0.4)), "B1"),
    ((Threshold("B1", 0.1), Threshold("two", 0.1), Threshold("three", 0.3), Threshold("four", 0.4)), "duplicate"),
])
def test_preregistered_budget_cannot_be_shrunk_or_padded(grid, error):
    with pytest.raises(ValueError, match=error):
        run_policy_sweep(**{**_scenario(), "thresholds": grid})


def test_unknown_receipts_and_duplicate_slots_fail_closed():
    data = _scenario()
    data["scores"]["candidate"]["not_in_frozen_roster"] = 0.9
    with pytest.raises(ValueError, match="unknown opportunity"):
        run_policy_sweep(**data)
    data = _scenario()
    duplicate = replace(data["roster"][0], key="duplicate-slot")
    with pytest.raises(ValueError, match="unique exact keys"):
        run_policy_sweep(**{**data, "roster": (*data["roster"], duplicate)})
