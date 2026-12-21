"""M1 同分母、双账本、晋级门禁和五线显式策略配置：全部为合成样例。"""
from dataclasses import replace
from decimal import Decimal
import json
from time import perf_counter

import numpy as np
import pytest

from v4.infrastructure.contracts import digest_json
from v4.infrastructure.eval_protocol import align_exact_keys, paired_block_bootstrap, ww_day_stability
from v4.legacy.m3_finalist_gate import CHECKS, Decision, Finding
from v4.infrastructure.manifest import (VERSION_FIELDS, build_experiment_manifest, build_run_manifest,
                         validate_promotion_eligibility, validate_reuse_manifest, write_run_manifest)
from v4.products.policy import strict_policy_config


def row_bootstrap(days, base, candidate, n_resamples, seed, confidence):
    """冻结旧参考：每次按销售日抽索引、拼回整块行，不使用日均值。"""
    days, codes = np.unique(np.asarray(days, dtype=object), return_inverse=True)
    blocks = [np.flatnonzero(codes == i) for i in range(len(days))]
    delta = candidate - base
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_resamples):
        selected = rng.integers(0, len(days), size=len(days))
        rows = np.concatenate([blocks[i] for i in selected])
        draws.append(delta[rows].mean())
    tail = (1 - confidence) / 2
    return (delta.mean(), *np.quantile(draws, (tail, 1 - tail)))


@pytest.mark.parametrize("day_sizes", [[43], [17, 1, 3, 41, 2], [5] * 11])
def test_day_bootstrap_matches_row_oracle(day_sizes):
    rng = np.random.default_rng(51)
    days = rng.permutation(np.repeat(np.arange(len(day_sizes)), day_sizes))
    base = rng.normal(size=len(days))
    candidate = base + days + rng.normal(size=len(days))
    expected = row_bootstrap(days, base, candidate, 123, 19, .81)
    result = paired_block_bootstrap(days, base, candidate, n_resamples=123, seed=19, confidence_level=.81)
    np.testing.assert_allclose([result[k] for k in ("difference_mean", "ci_low", "ci_high")],
                               expected, atol=1e-12, rtol=0)


def test_day_bootstrap_extreme_cancellation_retains_row_arithmetic():
    days = np.tile([0, 1, 0, 1], 32)
    base = np.zeros(len(days))
    candidate = np.tile([1e16, 1., -1e16, 1.], 32)
    expected = row_bootstrap(days, base, candidate, 83, 3, .45)
    actual = paired_block_bootstrap(days, base, candidate, n_resamples=83, seed=3, confidence_level=.45)
    np.testing.assert_array_equal([actual[k] for k in ("difference_mean", "ci_low", "ci_high")], expected)


def test_large_single_day_does_not_drift_with_ticket_count():
    # 顺序累加百万个 0.1 会产生超过 1e-12 的均值偏差。
    days = np.zeros(1_000_000, dtype=np.int64)
    base = np.zeros(len(days))
    candidate = np.full(len(days), .1)
    result = paired_block_bootstrap(days, base, candidate, n_resamples=2)
    np.testing.assert_allclose([result["ci_low"], result["ci_high"]], candidate.mean(), atol=1e-12, rtol=0)


def test_day_bootstrap_speed_and_equivalence():
    # 非均匀销售日，跨向量化分批边界；预热后比较各自三次中位耗时。
    rng = np.random.default_rng(81)
    days = rng.permutation(np.repeat(np.arange(257), rng.integers(4, 30, size=257)))
    base, candidate = rng.normal(size=(2, len(days)))

    def optimized(draws):
        report = paired_block_bootstrap(days, base, candidate, n_resamples=draws, seed=37)
        return [report[k] for k in ("difference_mean", "ci_low", "ci_high")]

    def measure(run):
        run(4)
        elapsed = []
        for _ in range(3):
            start = perf_counter()
            value = run(4096)
            elapsed.append(perf_counter() - start)
        return np.median(elapsed), value

    old, expected = measure(lambda draws: row_bootstrap(days, base, candidate, draws, 37, .95))
    new, actual = measure(optimized)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
    print(f"rows={len(days)}, days=257, draws=4096, old={old:.5f}s, new={new:.5f}s, "
          f"speedup={old/new:.2f}x, max_error={np.max(np.abs(np.subtract(actual, expected))):.3g}")
    assert old / new >= 10


def key(mid, line=2.25):
    return dict(match_id=mid, market="goals_ft", line_key=line, side="under")


def test_exact_denominator_preserves_order_and_int64_identity():
    a, b = key(np.uint32(4_294_967_290)), key(np.int64(3_000_000_001))
    result = align_exact_keys([a, b], [b, a])
    assert result["coverage"] == 1 and result["dropped_rows"] == 0
    assert result["baseline_indices"].dtype == np.int64
    assert result["baseline_indices"].tolist() == [1, 0]
    assert result["candidate_indices"].tolist() == [0, 1]
    assert result["key_set_hash"] == align_exact_keys([b, a], [b, a])["key_set_hash"]


@pytest.mark.parametrize("change", [{"market": "corners_ft"}, {"line_key": 2.25000001},
                                    {"side": "over"}, {"match_id": 3_000_000_002}])
def test_same_length_different_keys_never_pair(change):
    a = key(3_000_000_001)
    with pytest.raises(ValueError, match="key sets differ"):
        align_exact_keys([a], [dict(a, **change)], allow_low_coverage=True)


def test_coverage_uses_independent_eligible_roster():
    a, b = key(1), key(2)
    with pytest.raises(ValueError, match="coverage"):
        align_exact_keys([a], [a], eligible=[a, b], min_coverage=.6)
    result = align_exact_keys([a], [a], eligible=[a, b], min_coverage=.6, allow_low_coverage=True)
    assert (result["paired_rows"], result["coverage"], result["dropped_rows"]) == (1, .5, 1)
    with pytest.raises(ValueError, match="duplicate"):
        align_exact_keys([a, a], [a])
    with pytest.raises(ValueError, match="ineligible"):
        align_exact_keys([b], [b], eligible=[a])


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), True, ""])
def test_no_missing_or_rounded_line(bad):
    with pytest.raises(ValueError, match="line_key"):
        align_exact_keys([key(1, bad)], [key(1, bad)])


@pytest.mark.parametrize("mid", [True, -1, 1.5, 2**63])
def test_reject_lossy_fixture_ids(mid):
    with pytest.raises(ValueError, match="int64"):
        align_exact_keys([key(mid)], [key(mid)])


def test_ww_mixed_and_break_even_days_are_not_net_positive():
    rows = [("2025-12-01", True, .45), ("2025-12-01", False, -1),
            ("2025-12-02", True, .1), ("2025-12-02", True, .2), ("2025-12-02", False, -.3),
            ("2025-12-03", True, Decimal("0.01"))]
    result = ww_day_stability([dict(sales_day=d, hit=h, net_pnl=p) for d, h, p in rows])
    assert result == dict(active_days=3, hit_day_rate=1, net_profitable_day_rate=1/3,
                          primary_metric="net_profitable_day_rate")
    with pytest.raises(ValueError):
        ww_day_stability([dict(sales_day="2025-12-03", hit=True, net_pnl=None)])


def args(**changes):
    versions = dict.fromkeys(VERSION_FIELDS, "v1")
    versions.update(code_sha="a"*40, model_recipe="candidate")
    return dict(dict(run_id="test", research_level="L3", product_id="big5_live",
                     clock="live", seed=37, environment={}, status="COMPLETED", versions=versions,
                     artifacts={"candidate.json": "a"*64}, resources={"track": "live"}), **changes)


def passing_gate():
    return Decision("big5_live", "candidate", "PASS", tuple(Finding(c, "PASS", "synthetic") for c in CHECKS))


def test_unlabeled_legacy_cannot_be_mistaken_for_either_ledger():
    legacy = build_run_manifest(**args())
    assert legacy.accounting_mode == "legacy_unspecified"
    with pytest.raises(ValueError, match="accounting_mode"):
        validate_promotion_eligibility(legacy)
    with pytest.raises(TypeError):
        build_experiment_manifest(**args())
    for mode in ("legacy_unspecified", "guess", None):
        with pytest.raises(ValueError):
            build_experiment_manifest(**args(), accounting_mode=mode)
    source = build_experiment_manifest(**args(), accounting_mode="historical_parity")
    expected = build_experiment_manifest(**args(), accounting_mode="causal_fixed")
    assert source.manifest_sha256 != expected.manifest_sha256
    with pytest.raises(ValueError, match="accounting_mode"):
        validate_reuse_manifest(source.to_dict(), expected, {})


@pytest.mark.parametrize("stage", ["promoted", "frozen"])
def test_marked_artifact_requires_bound_passing_checks_before_write(tmp_path, stage):
    gate = passing_gate()
    kwargs = dict(**args(), accounting_mode="causal_fixed", artifact_stage=stage)
    for bad in (None, "PASS", replace(gate, verdict="REJECT"), replace(gate, product="ww_win_dd"),
                replace(gate, candidate="other"), replace(gate, findings=gate.findings[1:]),
                replace(gate, findings=(replace(gate.findings[0], verdict="HOLD"), *gate.findings[1:]))):
        with pytest.raises(ValueError, match="finalist_gate"):
            build_experiment_manifest(**kwargs, finalist_gate=bad)
    valid = build_experiment_manifest(**kwargs, finalist_gate=gate)
    assert validate_promotion_eligibility(valid)["artifact_stage"] == stage
    parsed = json.loads(json.dumps(valid.to_dict()))
    parsed["finalist_gate"]["verdict"] = "HOLD"
    parsed["manifest_sha256"] = digest_json({k: v for k, v in parsed.items() if k != "manifest_sha256"})
    with pytest.raises(ValueError, match="finalist_gate"):
        write_run_manifest(parsed, tmp_path / "bad.json")
    assert not (tmp_path / "bad.json").exists()
    assert write_run_manifest(valid, tmp_path / "accepted.json").exists()


def test_no_promotion_from_stress_ledger_or_exposed_tuning():
    for mode, seasons in (("read_only_stress", ()), ("causal_fixed", ("26/27",))):
        with pytest.raises(ValueError):
            build_experiment_manifest(**args(tuning_seasons=seasons), accounting_mode=mode,
                                      artifact_stage="promoted", finalist_gate=passing_gate())


CASES = [
    ("big5_early", dict(threshold=1.85, min_hk=.76, zpen_gamma=.30)),
    ("big5_live", dict(threshold=1.82, min_hk=.76, zpen_gamma=.15, away_corner_floor=1.55)),
    ("ww_win_dd", dict(p_win_min=.66, ev_win_min=-.04, odds_win_min=1.4, odds_win_max=1.95,
                       p_dd_min=.58, ev_dd_est_min=0., odds_dd_min=1.45, odds_dd_max=2.2,
                       dd_max_haircut=-.06)),
    ("jc_big5_2x1", dict(leg_min_odds=1.25, ticket_min_odds=2., ticket_max_odds=2.7,
                         p_min=.35, ev_min=-.08, cap=1)),
    ("zc_leadgen", dict(rj9_budget=1296, rj9_max_slips=4, sfc14_budget=6144,
                        rj9_top50_threshold=.34, sfc14_top50_threshold=.035, rj9_gate="multi_ticket")),
]


@pytest.mark.parametrize("product,values", CASES)
def test_strict_five_lane_thresholds_require_every_key(product, values):
    assert strict_policy_config(product, values) is not None
    for missing in values:
        with pytest.raises(ValueError, match="missing"):
            strict_policy_config(product, {k: v for k, v in values.items() if k != missing})
    with pytest.raises(ValueError, match="unexpected"):
        strict_policy_config(product, dict(values, unknown=1))


@pytest.mark.parametrize("idx,changes", [
    (0, {"min_hk": float("nan")}), (1, {"away_corner_floor": 1.9}),
    (2, {"odds_win_max": 1.3}), (3, {"ticket_max_odds": 1.9}),
    (4, {"rj9_budget": True}), (4, {"rj9_top50_threshold": 1.1}),
])
def test_strict_thresholds_reject_conflicts(idx, changes):
    product, values = CASES[idx]
    with pytest.raises(ValueError):
        strict_policy_config(product, {**values, **changes})
