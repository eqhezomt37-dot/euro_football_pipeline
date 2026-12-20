from dataclasses import replace

import pytest

from v4.m3_finalist_gate import (
    GatePlan, Metrics, ScreenReceipt, SeasonUse, SeedReceipt, SliceReceipt,
    ThresholdLock, assess_finalist, render_decision,
)
from v4.m3_protocol import DEV_SEASONS, STRESS_SEASON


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
                               dict.fromkeys(DEV_SEASONS, (10, 10)), slices)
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
    index = next(i for i, row in enumerate(original.slices) if row.dimension == required_dim)
    row = original.slices[index]
    for changed in (original.slices[:index] + original.slices[index + 1:],
                    original.slices[:index] + (replace(row, paired_count=0),) + original.slices[index + 1:]):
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
