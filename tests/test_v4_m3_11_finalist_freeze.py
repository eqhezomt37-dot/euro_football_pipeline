"""M3.11 对抗合成回执，不读取真实资产、不冻结上线资格。"""
from dataclasses import replace

import numpy as np
import pytest

pytestmark = pytest.mark.research

from infrastructure.contracts import digest_json
from legacy.m3_finalist_gate import BIG5_SCOPE, JC, WW, ZC, GatePlan, Metrics, ScreenReceipt, SeasonUse, ThresholdLock
from legacy.m3_11_finalist_freeze import PairedRow, Result, ScopeRow, SeedRun, SliceLimit, freeze_finalist, scope_sha256
from legacy.m3_protocol import DEV_SEASONS, PRODUCTS

QUARTERS = ("2022-Q3", "2023-Q3", "2024-Q3", "2025-Q3")
WIN = Result("WIN", 10.)
LOSS = Result("LOSS", -1.)
PUSH = Result("PUSH", 0.)
NONE = Result("NO_ACTION")
LIMITS = {dim: SliceLimit(0., 0.) for dim in ("season", "league", "market")}


def fixtures(product="big5_early"):
    lock = ThresholdLock(.05, .05, -1., .9, .8, neighbor_return_gap=1.)
    seasons = SeasonUse(DEV_SEASONS[:2], DEV_SEASONS[:2], DEV_SEASONS)
    plan = GatePlan(product, ("B1", "test", "neighbor", "far"), ("test",), (23, 41),
                    ("w1", "w2", "w3", "w4"), QUARTERS, {"test": ("neighbor",)}, seasons, lock)
    metric = Metrics(.7, 2., 10., winning_active_day_rate=.65, longest_no_win_issue_streak=4)
    screen = tuple(ScreenReceipt(arm, 23, "screen/common", seasons.selection, metric) for arm in plan.arm_ids)
    roster = tuple(ScopeRow(f"q:{i}:{j}", np.int64(2**53 + 8 * i + j), plan.window_ids[i], season, QUARTERS[i],
                            "big5" if j < 2 or product in BIG5_SCOPE else "non_big5",
                            "league" if j < 2 or product in BIG5_SCOPE else "cup",
                            "fr" if j < 2 else "uk", "goals" if j % 2 == 0 else "corners", product == ZC)
                   for i, season in enumerate(DEV_SEASONS) for j in range(4))
    runs = tuple(SeedRun("test", seed, f"{i}" * 64, DEV_SEASONS,
                         tuple(PairedRow(r.key, WIN, WIN) for r in roster), False if product == ZC else None)
                 for i, seed in enumerate(plan.seeds, 1))
    return plan, screen, roster, runs


def assess(case=None, **opts):
    plan, screen, roster, runs = case or fixtures()
    args = {"expected_scope_sha": scope_sha256(roster), "candidate_recipe_sha": "f" * 64,
            "slice_limits": LIMITS, "zc_game": "rj9" if plan.product == ZC else None,
            "n_resamples": 256, "bootstrap_seed": 53}
    args.update(opts)
    return freeze_finalist(plan, "test", screen, roster, runs, **args)


@pytest.mark.parametrize("product", PRODUCTS)
def test_each_product_passes_only_its_own_complete_scope(product):
    result = assess(fixtures(product))
    assert result["status"] == "PASS", result["reasons"]
    assert result["equal_seed"]["seeds"] == (23, 41)
    assert result["equal_seed"]["paired_ci"]["confidence_level"] == .95
    assert result["equal_seed"]["paired_ci"]["ci_low"] == result["equal_seed"]["paired_ci"]["ci_high"] == 0.
    assert {receipt["seed"] for receipt in result["seeds"]} == {23, 41}
    assert all({s["axis"] for s in row["slices"]} == set(LIMITS) for row in result["seeds"])
    assert result["manifest"]["shadow_release_approved"] is False
    assert result["manifest"]["kind"] == "B2_CANDIDATE_ONLY"
    assert result["manifest_sha256"] == digest_json(result["manifest"])


def test_missing_worse_seed_holds_and_bad_seed_rejects_despite_good_mean():
    plan, screen, roster, runs = fixtures()
    assert assess((plan, screen, roster, runs[:1]))["status"] == "HOLD"
    weak = replace(runs[1], pairs=(replace(runs[1].pairs[0], candidate=LOSS), *runs[1].pairs[1:]))
    bad = assess((plan, screen, roster, (runs[0], weak)))
    assert bad["status"] == "REJECT" and bad["manifest"] is None
    assert any(reason["scope"].startswith("04") for reason in bad["reasons"])


def test_repeat_asset_under_other_seed_is_rejected():
    plan, screen, roster, runs = fixtures()
    bad = replace(runs[1], asset_sha=runs[0].asset_sha)
    assert assess((plan, screen, roster, (runs[0], bad)))["status"] == "REJECT"


def test_scope_fingerprint_is_order_neutral_and_large_ids_are_exact():
    plan, screen, roster, runs = fixtures()
    rev = tuple(replace(r, pairs=r.pairs[::-1]) for r in runs[::-1])
    orig = assess((plan, screen, roster, runs))
    perm = assess((plan, screen[::-1], roster[::-1], rev))
    assert orig["manifest_sha256"] == perm["manifest_sha256"]
    changed = (replace(roster[0], cluster_id=np.int64(roster[0].cluster_id + 1)), *roster[1:])
    assert scope_sha256(changed) != scope_sha256(roster)
    assert assess((plan, screen, changed, runs), expected_scope_sha=scope_sha256(roster))["status"] == "REJECT"


@pytest.mark.parametrize("status", [None, Result("PENDING")])
def test_missing_and_pending_are_not_no_action(status):
    plan, screen, roster, runs = fixtures()
    absent = replace(runs[0], pairs=(replace(runs[0].pairs[0], candidate=status), *runs[0].pairs[1:]))
    assert assess((plan, screen, roster, (absent, runs[1])))["status"] == "HOLD"


def test_key_loss_and_extra_rows_are_not_silently_intersected():
    plan, screen, roster, runs = fixtures()
    missing = replace(runs[0], pairs=runs[0].pairs[:-1])
    assert assess((plan, screen, roster, (missing, runs[1])))["status"] == "HOLD"
    extra = replace(runs[0], pairs=(*runs[0].pairs, PairedRow("new quote", WIN, WIN)))
    assert assess((plan, screen, roster, (extra, runs[1])))["status"] == "REJECT"


def test_slice_degradation_rejects_despite_passing_global_seed_metrics():
    plan, screen, roster, runs = fixtures()
    # 法甲首行掉点、另一联赛补回同等点数；总准确率/收益/回撤都相同。
    pairs = list(runs[0].pairs)
    pairs[0] = replace(pairs[0], candidate=LOSS)
    pairs[2] = replace(pairs[2], baseline=LOSS)
    compromised = replace(runs[0], pairs=tuple(pairs))
    modified = assess((plan, screen, roster, (compromised, runs[1])))
    assert modified["status"] == "REJECT"
    assert any("league/fr" in r["reason"] for r in modified["reasons"])
    assert modified["seeds"][0]["baseline"]["accuracy"] == modified["seeds"][0]["candidate"]["accuracy"]


def test_no_locked_scope_slice_preregistration_or_neighborhood_means_hold():
    plan, screen, roster, runs = fixtures()
    for opts in ({"slice_limits": None}, {"expected_scope_sha": None}, {"candidate_recipe_sha": None}):
        assert assess((plan, screen, roster, runs), **opts)["status"] == "HOLD"
    assert assess((replace(plan, neighbors={}), screen, roster, runs))["status"] == "HOLD"
    assert assess((replace(plan, lock=None), screen, roster, runs))["status"] == "HOLD"


def test_isolated_peak_is_not_a_frozen_candidate():
    plan, screen, roster, runs = fixtures()
    peak = replace(screen[1], metrics=replace(screen[1].metrics, accuracy=.9))
    result = assess((plan, (screen[0], peak, *screen[2:]), roster, runs))
    assert result["status"] == "REJECT"
    assert any(f["scope"].startswith("03") for f in result["reasons"])


def test_2026_27_rejected_in_scope_and_actual_seed_usage():
    plan, screen, roster, runs = fixtures()
    stress = (replace(roster[0], season="2026-27"), *roster[1:])
    assert assess((plan, screen, stress, runs))["status"] == "REJECT"
    used = replace(runs[1], seasons=(*DEV_SEASONS, "2026-27"))
    assert assess((plan, screen, roster, (runs[0], used)))["status"] == "REJECT"


def test_big5_and_jc_refuse_positive_out_of_scope_rows():
    for product in ("big5_early", JC):
        plan, screen, roster, runs = fixtures(product)
        extra = (replace(roster[0], domain="non_big5", competition="cup"), *roster[1:])
        assert assess((plan, screen, extra, runs))["status"] == "REJECT"


def test_zc_tracks_and_future_rollover_stay_isolated():
    case = fixtures(ZC)
    assert assess(case, zc_game="sfc14")["manifest"]["zc_game"] == "sfc14"
    assert assess(case, zc_game="combined")["status"] == "REJECT"
    plan, screen, roster, runs = case
    wrong = replace(runs[1], future_rollover_used=True)
    unknown = replace(runs[1], future_rollover_used=None)
    assert assess((plan, screen, roster, (runs[0], wrong)))["status"] == "REJECT"
    assert assess((plan, screen, roster, (runs[0], unknown)))["status"] == "HOLD"


def test_jc_net_return_and_drawdown_not_hit_rate_drive_gate():
    plan, screen, roster, runs = fixtures(JC)
    # 候选只中每两张中的一张，先验证净收益不能掩盖更差回撤。
    pairs = tuple(PairedRow(r.key, WIN, Result("WIN", 30.) if i % 4 < 2 else LOSS)
                  for i, r in enumerate(roster))
    result = assess((plan, screen, roster, tuple(replace(r, pairs=pairs) for r in runs)),
                    slice_limits={dim: SliceLimit(100., 2.) for dim in LIMITS})
    assert result["status"] == "REJECT"  # 相比全赢 B1，回撤仍劣，收益不能覆盖它。
    # 每个销售日独立聚簇：候选整票命中 2/4 而非 3/4，但每个日簇
    # 及其联赛 / 玩法切面净额都上升，回撤不坏；真实通过同一锁定阈值。
    day_roster = tuple(replace(r, cluster_id=roster[4 * (i // 4)].cluster_id) for i, r in enumerate(roster))
    pairs = tuple(PairedRow(r.key, WIN if i % 4 < 3 else Result("LOSS", -2.),
                           Result("WIN", 50.) if i % 4 in (0, 3) else LOSS)
                  for i, r in enumerate(day_roster))
    result = assess((plan, screen, day_roster, tuple(replace(r, pairs=pairs) for r in runs)))
    assert result["status"] == "PASS", result["reasons"]
    assert result["equal_seed"]["paired_ci"]["statistic"] == "equal_seed_total"
    assert result["seeds"][0]["baseline"]["accuracy"] == .75
    assert result["seeds"][0]["candidate"]["accuracy"] == .5


def test_equal_seed_ci_is_not_pooled_over_unequal_denominators():
    plan, screen, roster, runs = fixtures()
    # Seed 1 比率差 1/4；seed 2 为 0。不同分母下等权是 .125，不是池化 .166...
    pairs_a = tuple(PairedRow(r.key, LOSS if i % 4 == 0 else WIN, WIN) for i, r in enumerate(roster))
    pairs_b = tuple(PairedRow(r.key, NONE if i % 4 == 0 else WIN, NONE if i % 4 == 0 else WIN)
                    for i, r in enumerate(roster))
    result = assess((plan, screen, roster, (replace(runs[0], pairs=pairs_a), replace(runs[1], pairs=pairs_b))))
    assert result["status"] == "PASS", result["reasons"]
    assert result["equal_seed"]["paired_ci"]["difference"] == .125
    assert result["equal_seed"]["baseline"]["accuracy"] == .875
    assert result["equal_seed"]["candidate"]["accuracy"] == 1.
    assert result["equal_seed"]["coverage"]["total"] == 1.


def test_undefined_bootstrap_draws_hold_instead_of_drop_or_fill():
    plan, screen, roster, runs = fixtures()
    narrowed = tuple(PairedRow(row.key, WIN if i % 4 == 0 else NONE, WIN if i % 4 == 0 else NONE)
                     for i, row in enumerate(roster))
    result = assess((plan, screen, roster, tuple(replace(r, pairs=narrowed) for r in runs)), n_resamples=1000)
    assert result["status"] == "HOLD"
    assert result["equal_seed"]["paired_ci"]["draws_undefined"] > 0
    assert result["manifest"] is None


def test_more_than_two_preregistered_seeds_all_contribute_and_can_block():
    plan, screen, roster, runs = fixtures()
    plan = replace(plan, seeds=(23, 41, 61))
    third = replace(runs[1], seed=61, asset_sha="3" * 64)
    assert assess((plan, screen, roster, runs))["status"] == "HOLD"
    complete = assess((plan, screen, roster, (*runs, third)))
    assert complete["status"] == "PASS" and complete["equal_seed"]["seeds"] == (23, 41, 61)
    assert len(complete["seeds"]) == 3
    bad = replace(third, pairs=(replace(third.pairs[0], candidate=LOSS), *third.pairs[1:]))
    result = assess((plan, screen, roster, (*runs, bad)))
    assert result["status"] == "REJECT" and result["equal_seed"]["candidate"]["accuracy"] < 1


def test_big5_unbeaten_includes_push_and_half_win_but_not_void_or_half_loss():
    plan, screen, roster, runs = fixtures()
    statuses = (Result("HALF_WIN", 0.5), PUSH, Result("VOID", 0.0), Result("HALF_LOSS", -0.5))
    rows = tuple(PairedRow(r.key, statuses[i % 4], statuses[i % 4]) for i, r in enumerate(roster))
    case = (plan, screen, roster, tuple(replace(r, pairs=rows) for r in runs))
    result = assess(case)
    assert result["equal_seed"]["candidate"]["accuracy"] == pytest.approx(2 / 3)
    # 两种副线都不能把赢半 / 输半当成玩法合法的赛果。
    for product in (WW, JC):
        plan, screen, roster, runs = fixtures(product)
        assert assess((plan, screen, roster, tuple(replace(r, pairs=rows) for r in runs)))["status"] == "REJECT"
