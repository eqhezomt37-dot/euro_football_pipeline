from dataclasses import replace

import pytest

from v4.legacy.m3_finalist_gate import (
    GatePlan, Metrics, ScreenReceipt, SeasonUse, SeedReceipt, SliceReceipt,
    ThresholdLock, assess_finalist, render_decision,
)
from v4.legacy.m3_protocol import DEV_SEASONS, STRESS_SEASON


BASE = Metrics(.70, 4, 10)
CHALLENGER = Metrics(.73, 3, 11)
QUARTERS = ("2022-Q3", "2023-Q3", "2024-Q3", "2025-Q3")


@pytest.fixture
def evidence():
    # 仅合成占位数，不向配置写入任何真实晋级阈值。
    plan = GatePlan("big5_early", ("B1", "candidate", "adjacent", "far"), ("candidate",),
                    (5, 17), ("w1", "w2", "w3"), QUARTERS,
                    {"candidate": ("adjacent",)}, SeasonUse((), DEV_SEASONS[:2], DEV_SEASONS),
                    ThresholdLock(.03, .015, -1., .90, .80))
    screen = tuple(ScreenReceipt(arm, 5, "screen/common", DEV_SEASONS[:2], summary)
                   for arm, summary in zip(plan.arm_ids,
                                           (BASE, Metrics(.72, 4, 11), Metrics(.71, 4, 9), BASE)))
    def slice_receipt(dimension, value, count):
        return SliceReceipt(dimension, value, count, BASE, CHALLENGER)

    slices = (
        slice_receipt("domain", "big5", 30), slice_receipt("domain", "non_big5", 10),
        slice_receipt("competition", "cup", 4), slice_receipt("competition", "league", 36),
        *(slice_receipt("quarter", quarter, 10) for quarter in QUARTERS),
        *(slice_receipt("season", season, 10) for season in DEV_SEASONS),
    )
    finals = tuple(SeedReceipt("candidate", seed, plan.window_ids, DEV_SEASONS, "finals/common",
                               BASE, CHALLENGER, (-.01, .05),
                               dict.fromkeys(DEV_SEASONS, (10, 10)), slices, paired_total=40)
                   for seed in plan.seeds)
    return plan, screen, finals


def decision(evidence, *, plan=None, screen=None, finals=None):
    original_plan, original_screen, original_finals = evidence
    return assess_finalist(original_plan if plan is None else plan, "candidate",
                           original_screen if screen is None else screen,
                           original_finals if finals is None else finals)


def assert_check(result, number, verdict):
    assert result.verdict == verdict
    assert any(item.check.startswith(number) and item.verdict == verdict for item in result.findings)


def test_pass_has_all_checks_and_markdown_does_not_certify_assets(evidence):
    result = decision(evidence)
    assert result.verdict == "PASS"
    assert len(result.findings) == 6
    report = render_decision(result)
    assert "B2" in report and "**PASS**" in report and "非真实资产" in report
    assert "VERIFIED" not in report and "总分" not in report


@pytest.mark.parametrize("fields", [
    {"arm_ids": ("B1", "candidate", "adjacent", "far", "x", "y", "z")},
    {"arm_ids": ("far", "candidate", "adjacent", "B1")},
    {"arm_ids": ("B1", "candidate", "adjacent", "Candidate")},
    {"finalist_ids": ("candidate", "adjacent", "far")},
    {"finalist_ids": ("B1", "candidate")},
])
def test_budget_rejects_excess_missing_b1_duplicate_or_excess_advance(evidence, fields):
    assert_check(decision(evidence, plan=replace(evidence[0], **fields)), "01", "REJECT")


def test_unreported_screen_or_unregistered_actual_arm_cannot_pass(evidence):
    _, screen, _ = evidence
    assert_check(decision(evidence, screen=screen[:-1]), "01", "HOLD")
    assert_check(decision(evidence, screen=(*screen, replace(screen[0], arm_id="off-plan"))),
                 "01", "REJECT")


def test_seed_missing_reports_hold_not_better_seed_pass(evidence):
    _, _, finals = evidence
    assert_check(decision(evidence, finals=finals[:1]), "02", "HOLD")


@pytest.mark.parametrize("changes", [
    {"seed": 5}, {"seed": 99}, {"seed": True},
    {"window_ids": ("w1", "w2")}, {"window_ids": ("w2", "w1", "w3")},
    {"paired_scope": "other"},
])
def test_both_registered_seeds_need_same_complete_windows_and_scope(evidence, changes):
    _, _, finals = evidence
    assert_check(decision(evidence, finals=(finals[0], replace(finals[1], **changes))), "02", "REJECT")


def test_two_finalists_each_need_two_seed_receipts(evidence):
    plan, _, finals = evidence
    plan = replace(plan, finalist_ids=("candidate", "adjacent"))
    other = tuple(replace(row, arm_id="adjacent") for row in finals)
    assert_check(decision(evidence, plan=plan, finals=finals + other[:1]), "02", "HOLD")
    assert decision(evidence, plan=plan, finals=finals + other).verdict == "PASS"


def test_missing_neighborhood_holds_and_b1_is_not_a_distinct_peer(evidence):
    plan, _, _ = evidence
    assert_check(decision(evidence, plan=replace(plan, neighbors={})), "03", "HOLD")
    assert_check(decision(evidence, plan=replace(plan, neighbors={"candidate": ("B1",)})),
                 "03", "REJECT")


def test_isolated_peak_rejected_even_if_neighbors_beat_baseline(evidence):
    _, screen, _ = evidence
    peaked = replace(screen[1], metrics=Metrics(.80, 3, 14))
    assert_check(decision(evidence, screen=(screen[0], peaked, *screen[2:])), "03", "REJECT")


def test_screen_scope_cannot_change_for_neighbor(evidence):
    _, screen, _ = evidence
    assert_check(decision(evidence, screen=(*screen[:2], replace(screen[2], paired_scope="different"),
                                          screen[3])), "03", "REJECT")


@pytest.mark.parametrize("metrics", [
    Metrics(.69, 1, 999), Metrics(.90, 5, 999), Metrics(.90, 1, 5),
    Metrics(float("nan"), 0, 30), Metrics(.90, -1, 30),
])
def test_each_seed_must_hold_product_accuracy_and_stability_before_return(evidence, metrics):
    _, _, finals = evidence
    assert_check(decision(evidence, finals=(finals[0], replace(finals[1], candidate=metrics))),
                 "04", "REJECT")


def test_unlocked_or_inconclusive_ci_cannot_promote(evidence):
    plan, _, finals = evidence
    assert_check(decision(evidence, plan=replace(plan, lock=None)), "04", "HOLD")
    for interval in (None, (-.031, .06)):
        assert_check(decision(evidence, finals=(finals[0], replace(finals[1], accuracy_ci=interval))),
                     "04", "HOLD")


def test_initial_observation_line_only_warns_but_locked_coverage_can_reject(evidence):
    plan, _, finals = evidence
    coverage = {**finals[1].season_coverage, DEV_SEASONS[0]: (10, 7)}
    changed = (finals[0], replace(finals[1], season_coverage=coverage))
    assert_check(decision(evidence, finals=changed), "04", "REJECT")
    watch_only = replace(plan, lock=replace(plan.lock, season_coverage=.70))
    result = decision(evidence, plan=watch_only, finals=changed)
    assert result.verdict == "PASS"
    assert "WARN" in render_decision(result)


@pytest.mark.parametrize("phase", ["tuning", "selection", "advancement"])
def test_stress_cannot_influence_tuning_selection_or_advancement(evidence, phase):
    plan, _, _ = evidence
    seasons = replace(plan.seasons, **{phase: (STRESS_SEASON,)})
    assert_check(decision(evidence, plan=replace(plan, seasons=seasons)), "05", "REJECT")


def test_stress_rejected_even_if_plan_claims_only_dev(evidence):
    _, screen, finals = evidence
    assert_check(decision(evidence, finals=(finals[0], replace(finals[1], seasons=(*DEV_SEASONS,
                                                                                   STRESS_SEASON)))),
                 "05", "REJECT")
    assert_check(decision(evidence, screen=(*screen[:-1], replace(screen[-1], seasons=(STRESS_SEASON,)))),
                 "05", "REJECT")


@pytest.mark.parametrize("required_dim", ["domain", "competition", "quarter", "season"])
def test_missing_or_empty_slice_holds_instead_of_inventing_support(evidence, required_dim):
    _, _, finals = evidence
    original = finals[1]
    index = next(i for i, row in enumerate(original.slices)
                 if row.dimension == required_dim and row.value not in ("non_big5", "cup"))
    row = original.slices[index]
    for changed in (original.slices[:index] + original.slices[index + 1:],
                    original.slices[:index] + (replace(row, paired_count=0, baseline=None, candidate=None),)
                    + original.slices[index + 1:]):
        assert_check(decision(evidence, finals=(finals[0], replace(original, slices=changed))),
                     "06", "HOLD")


def test_duplicate_phantom_and_nonreconciling_slices_rejected(evidence):
    _, _, finals = evidence
    original = finals[1]
    for changed in ((*original.slices, original.slices[0]),
                    (*original.slices, SliceReceipt("quarter", "2026-Q3", 5, BASE, CHALLENGER)),
                    (replace(original.slices[0], paired_count=31), *original.slices[1:])):
        assert_check(decision(evidence, finals=(finals[0], replace(original, slices=changed))),
                     "06", "REJECT")



def test_slice_counts_without_outcomes_hold(evidence):
    _, _, finals = evidence
    original = finals[1]
    counts_only = (replace(original.slices[0], baseline=None), *original.slices[1:])
    assert_check(decision(evidence, finals=(finals[0], replace(original, slices=counts_only))),
                 "06", "HOLD")


def product_evidence(evidence, product, *, zero_optional=False):
    plan, screen, finals = evidence
    lock = replace(plan.lock, accuracy_ci_loss=None, neighbor_accuracy_gap=None,
                   neighbor_return_gap=4.) if product == "jc_big5_2x1" else plan.lock
    plan = replace(plan, product=product, lock=lock)

    def normalize(metrics):
        if metrics is None:
            return None
        if product == "ww_win_dd":
            return replace(metrics, winning_active_day_rate=.75)
        if product == "zc_leadgen":
            return replace(metrics, longest_no_win_issue_streak=4)
        return metrics

    def slices(items, total):
        result = []
        for item in items:
            if product in ("big5_early", "big5_live", "jc_big5_2x1"):
                if item.value in ("big5", "league"):
                    item = replace(item, paired_count=total)
                if item.value in ("non_big5", "cup"):
                    if zero_optional:
                        result.append(replace(item, paired_count=0, baseline=None, candidate=None))
                    continue
            result.append(replace(item, baseline=normalize(item.baseline), candidate=normalize(item.candidate)))
        return tuple(result)

    screen = tuple(replace(item, metrics=normalize(item.metrics)) for item in screen)
    finals = tuple(replace(row, baseline=normalize(row.baseline), candidate=normalize(row.candidate),
                           slices=slices(row.slices, row.paired_total), return_ci=(0., 3.)) for row in finals)
    return plan, screen, finals


@pytest.mark.parametrize("product", ["big5_early", "big5_live", "jc_big5_2x1"])
@pytest.mark.parametrize("zero_optional", [False, True])
def test_big5_jc_allow_absent_or_explicit_zero_optional_slices(evidence, product, zero_optional):
    case = product_evidence(evidence, product, zero_optional=zero_optional)
    assert decision(case).verdict == "PASS"
    _, _, finals = case
    for required in ("big5", "league"):
        dropped = tuple(item for item in finals[1].slices if item.value != required)
        assert_check(decision(case, finals=(finals[0], replace(finals[1], slices=dropped))),
                     "06", "HOLD")


@pytest.mark.parametrize("total, verdict", [(None, "HOLD"), (39, "REJECT"), (41, "REJECT"),
                                             (0, "REJECT"), (-1, "REJECT"), (True, "REJECT")])
def test_independent_total_not_inferred_from_self_consistent_slices(evidence, total, verdict):
    _, _, finals = evidence
    assert_check(decision(evidence, finals=(finals[0], replace(finals[1], paired_total=total))),
                 "06", verdict)


@pytest.mark.parametrize("product", ["ww_win_dd", "zc_leadgen"])
def test_ww_zc_require_product_scope_and_not_empty_domain_slices(evidence, product):
    case = product_evidence(evidence, product)
    _, _, finals = case
    for required in ("non_big5", "cup"):
        dropped = tuple(item for item in finals[1].slices if item.value != required)
        assert_check(decision(case, finals=(finals[0], replace(finals[1], slices=dropped))),
                     "06", "HOLD")


def test_jc_challenger_and_neighbors_can_lose_hit_rate_when_payout_and_risk_hold(evidence):
    case = product_evidence(evidence, "jc_big5_2x1")
    _, screen, finals = case
    screen = tuple(replace(row, metrics=replace(row.metrics, accuracy=.20 if row.arm_id != "B1" else .70))
                   for row in screen)
    finals = tuple(replace(row, candidate=replace(row.candidate, accuracy=.55 if index == 0 else None),
                           accuracy_ci=None if index == 0 else (-.8, -.4))
                   for index, row in enumerate(finals))
    result = decision(case, screen=screen, finals=finals)
    assert result.verdict == "PASS"
    assert "命中率只诊断" in render_decision(result)


@pytest.mark.parametrize("updates, verdict", [
    ({"net_return": 1}, "REJECT"), ({"drawdown": 5}, "REJECT"),
    ({"net_return": None}, "HOLD"), ({"drawdown": None}, "HOLD"),
])
def test_jc_payout_and_daily_drawdown_are_mandatory_even_with_high_hit_rate(evidence, updates, verdict):
    case = product_evidence(evidence, "jc_big5_2x1")
    _, _, finals = case
    candidate = replace(finals[1].candidate, accuracy=.99, **updates)
    assert_check(decision(case, finals=(finals[0], replace(finals[1], candidate=candidate))),
                 "04", verdict)


@pytest.mark.parametrize("ci, verdict", [(None, "HOLD"), ((-2., 3.), "HOLD"), ((1., 25.), "PASS"),
                                          ((1., float("inf")), "REJECT")])
def test_jc_uses_matched_payout_confidence_interval_not_hit_ci(evidence, ci, verdict):
    case = product_evidence(evidence, "jc_big5_2x1")
    _, _, finals = case
    result = decision(case, finals=(finals[0], replace(finals[1], return_ci=ci)))
    assert_check(result, "04", verdict)


@pytest.mark.parametrize("updates", [{"net_return": 100}, {"net_return": 5}, {"drawdown": 10}])
def test_jc_stability_neighborhood_rejects_low_cash_or_risk_or_isolated_payout_peak(evidence, updates):
    case = product_evidence(evidence, "jc_big5_2x1")
    _, screen, _ = case
    index = 1 if updates.get("net_return") == 100 else 2
    altered = replace(screen[index], metrics=replace(screen[index].metrics, accuracy=1., **updates))
    assert_check(decision(case, screen=(*screen[:index], altered, *screen[index + 1:])), "03", "REJECT")


@pytest.mark.parametrize("product, metric, regression, improvement, invalid", [
    ("ww_win_dd", "winning_active_day_rate", .74, .80, 1.01),
    ("zc_leadgen", "longest_no_win_issue_streak", 5, 3, True),
])
def test_stability_is_product_specific_for_each_seed_and_neighbor(evidence, product, metric, regression,
                                                                improvement, invalid):
    case = product_evidence(evidence, product)
    _, screen, finals = case

    def change_final(value, dd):
        changed = replace(finals[1], candidate=replace(finals[1].candidate, drawdown=dd, **{metric: value}))
        return (finals[0], changed)

    # 收益与回撤更好也不能替代本线真实稳定指标；反向则只报告非主尺回撤。
    assert_check(decision(case, finals=change_final(regression, 0.)), "04", "REJECT")
    assert_check(decision(case, finals=change_final(improvement, 1000.)), "04", "PASS")
    assert_check(decision(case, finals=change_final(None, 0.)), "04", "HOLD")
    assert_check(decision(case, finals=change_final(invalid, 0.)), "04", "REJECT")
    altered = replace(screen[2], metrics=replace(screen[2].metrics, drawdown=0., **{metric: regression}))
    assert_check(decision(case, screen=(*screen[:2], altered, screen[3])), "03", "REJECT")
