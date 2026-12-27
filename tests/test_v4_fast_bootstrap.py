"""使用合成数据；-qs 输出独立计时，不对跨机器耗时设断言。"""
from datetime import date
from statistics import median
from time import perf_counter

import numpy as np
import pytest

from infrastructure.fast_bootstrap import paired_cluster_bootstrap, summarize_groups


def _reference_groups(keys, numerators, denominators):
    """独立按原始行聚合，确保基线不复用被测 bincount 实现。"""
    groups = {}
    for key, (a, b), (na, nb) in zip(keys, numerators, denominators, strict=True):
        values = groups.setdefault(key, [0.0] * 4)
        values[0] += a
        values[1] += b
        values[2] += na
        values[3] += nb
    return [groups[key] for key in sorted(groups)]


def _loop_draws(blocks, n_resamples, *, numpy_sum):
    """同一抽样序列，分别模拟逐聚簇 Python 和带 NumPy 求和的逐次循环。"""
    rng = np.random.default_rng(42)
    draws = []
    if numpy_sum:
        array = np.asarray(blocks, dtype=np.float64)
    for _ in range(n_resamples):
        indices = rng.integers(0, len(blocks), len(blocks), dtype=np.int64)
        if numpy_sum:
            a, b, na, nb = array[indices].sum(axis=0)
        else:
            a = b = na = nb = 0.0
            for index in indices.tolist():
                wa, wb, ca, cb = blocks[index]
                a += wa
                b += wb
                na += ca
                nb += cb
        if na > 0 and nb > 0:
            draws.append(b / nb - a / na)
    return draws


def _reference(keys, numerators, denominators, n_resamples, *, numpy_sum):
    blocks = _reference_groups(keys.tolist(), numerators.tolist(), denominators.tolist())
    a, b, na, nb = [sum(column) for column in zip(*blocks)]
    draws = _loop_draws(blocks, n_resamples, numpy_sum=numpy_sum)
    return (b / nb - a / na, *np.quantile(draws, [0.025, 0.975])), n_resamples - len(draws)


@pytest.mark.parametrize("kind", ["fixture", "ticket", "issue", "sales_day"])
def test_cluster_summary_keeps_arm_denominators_and_sorted_int64_ids(kind):
    first = date(2025, 9, 19).toordinal() if kind == "sales_day" else 2**32 - 3
    keys = np.array([first + 2, first, first + 2, first], dtype=np.uint32)
    numerators = np.array([[.25, 0], [0, .5], [.5, 1], [1.25, .75]])
    denominators = np.array([[1, 0], [0, 1], [1, 1], [2, 1]])
    grouped = summarize_groups(keys, numerators, denominators)
    np.testing.assert_array_equal(grouped.cluster_ids, [first, first + 2])
    np.testing.assert_array_equal(grouped.row_counts, [2, 2])
    np.testing.assert_array_equal(grouped.numerators, [[1.25, 1.25], [.75, 1]])
    np.testing.assert_array_equal(grouped.denominators, [[2., 2.], [2., 1.]])
    assert grouped.cluster_ids.dtype == grouped.row_counts.dtype == np.int64
    assert grouped.numerators.dtype == grouped.denominators.dtype == np.float64
    result = paired_cluster_bootstrap(keys, numerators, denominators)
    assert result["difference"] == .25  # 2.25/3 - 2/4，不是臂内组均值之差。


def test_both_arms_use_same_sampled_blocks():
    keys = [2**31 + 2, 2**31 + 1, 2**31 + 2, 2**31 + 1]
    inputs = [[100.25, 100.25], [0, 0], [0, 0], [-13, -13]]
    result = paired_cluster_bootstrap(keys, inputs)
    assert (result["statistic"], result["difference"], result["ci_low"], result["ci_high"]) == (
        "total", 0.0, 0.0, 0.0,
    )


def test_additive_total_does_not_turn_into_a_row_mean():
    result = paired_cluster_bootstrap([5, 9, 9], [[0, 1], [.5, 3], [1., 3.5]])
    assert result["difference"] == 6.0
    assert result["ci_low"] == 2.0 and result["ci_high"] == 10.0


def test_batch_size_does_not_change_rng_even_with_odd_cluster_count():
    keys = [1, 2, 3, 4, 5, 5]
    nums = [[.5, 1], [.3, 0], [.6, .5], [0, .1], [0, .4], [0, .3]]
    denoms = [[1, 1], [1, 1], [2, 1], [2, 2], [1, 1], [1, 1]]
    settings = {"n_resamples": 103, "seed": 7, "confidence_level": .8}
    first = paired_cluster_bootstrap(keys, nums, denoms, batch_size=1, **settings)
    assert first == paired_cluster_bootstrap(keys, nums, denoms, batch_size=16, **settings)
    assert first == paired_cluster_bootstrap(keys, nums, denoms, batch_size=103, **settings)
    assert first["status"] == "OK" and first["draws_used"] == 103
    alternate = paired_cluster_bootstrap(keys, nums, denoms, n_resamples=103, seed=19,
                                         confidence_level=.8)
    assert alternate["ci_low"] != first["ci_low"] or alternate["ci_high"] != first["ci_high"]


def test_undefined_draws_fail_or_are_explicit_without_resampling_them():
    nums = np.array([[1, 0], [0, 1]])
    dens = nums.copy()
    with pytest.raises(ValueError, match="resampled paired denominator"):
        paired_cluster_bootstrap([5, 9], nums, dens)
    reported = paired_cluster_bootstrap([5, 9], nums, dens, zero_denominator="report")
    pairs = np.random.default_rng(42).integers(0, 2, (2000, 2), dtype=np.int64)
    expected_undefined = np.count_nonzero(pairs[:, 0] == pairs[:, 1])
    assert reported["status"] == "INSUFFICIENT_EVIDENCE"
    assert reported["draws_undefined"] == expected_undefined
    assert reported["draws_used"] == 2000 - expected_undefined
    assert reported["difference"] == reported["ci_low"] == reported["ci_high"] == 0


def test_all_undefined_draws_have_no_interval():
    result = paired_cluster_bootstrap([5, 9], [[1, 0], [0, 1]], [[1, 0], [0, 1]],
                                      n_resamples=1, seed=0, zero_denominator="report")
    assert result["status"] == "INSUFFICIENT_EVIDENCE"
    assert result["draws_used"] == 0 and result["draws_undefined"] == 1
    assert result["ci_low"] is None and result["ci_high"] is None


@pytest.mark.parametrize(("keys", "nums", "dens", "match"), [
    ([], [], None, "int64"),
    ([1., 2.], [[0, 0], [0, 0]], None, "int64"),
    (np.array([2**63, 2**63 + 1], dtype=np.uint64), [[0, 0], [0, 0]], None, "int64"),
    ([1, 2], [0, 1], None, "rows, 2"),
    ([1, 2], [[0, 1], [0, np.nan]], None, "finite"),
    ([1, 2], [[0, 0], [0, 0]], [[1, 0], [np.inf, 1]], "finite"),
    ([1, 2], [[0, 1], [0, 1]], [[0, 0], [0, 1]], "zero requires zero"),
    ([1, 2], [[0, 0], [0, 1]], [[1, -1], [1, 1]], "nonnegative"),
    ([1, 2], [[0, 0], [0, 1]], [[0, 0], [0, 1]], "observed paired denominator"),
    ([1, 1], [[0, 0], [0, 1]], None, "two clusters"),
    ([1, 1, 2], [[1e308, 0], [1e308, 0], [0, 1]], None, "grouped sum"),
    ([1, 2], [[1e308, 0], [0, -1e308]], None, "non-finite bootstrap"),
])
def test_invalid_or_missing_evidence_is_never_coerced_to_zero(keys, nums, dens, match):
    with pytest.raises(ValueError, match=match):
        paired_cluster_bootstrap(keys, nums, dens)


@pytest.mark.parametrize("settings", [
    {"n_resamples": 0}, {"seed": True}, {"seed": -1}, {"batch_size": 0},
    {"confidence_level": float("nan")}, {"confidence_level": 1}, {"zero_denominator": "drop"},
])
def test_invalid_sampling_settings(settings):
    with pytest.raises(ValueError):
        paired_cluster_bootstrap([1, 2], [[0, 0], [0, 1]], **settings)


@pytest.mark.slow
def test_large_synthetic_equivalence_and_timing():
    rng = np.random.default_rng(20261220)
    clusters, rows_per_cluster, draws = 1536, 16, 2000
    keys = rng.permutation(np.repeat(np.arange(2**32, 2**32 + clusters, dtype=np.int64),
                                     rows_per_cluster))
    denominators = (rng.uniform(size=(keys.size, 2)) > .25).astype(np.float64)
    values = rng.uniform(size=(keys.size, 2)) * denominators
    args = keys, values, denominators
    times = {name: [] for name in ("Python", "NumPy-per-draw", "batched")}
    # 交替执行三条路径；每条都计入分组与最终区间，显示 3 次的中位数。
    for _ in range(3):
        start = perf_counter()
        expected, missing = _reference(*args, draws, numpy_sum=False)
        times["Python"].append(perf_counter() - start)
        start = perf_counter()
        per_draw, other_missing = _reference(*args, draws, numpy_sum=True)
        times["NumPy-per-draw"].append(perf_counter() - start)
        start = perf_counter()
        fast = paired_cluster_bootstrap(*args, n_resamples=draws)
        times["batched"].append(perf_counter() - start)
        actual = [fast[k] for k in ("difference", "ci_low", "ci_high")]
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual, per_draw, rtol=0, atol=1e-12)
        assert fast["draws_undefined"] == missing == other_missing == 0
    python_time, numpy_time, batched_time = map(median, times.values())
    max_error = max(np.max(np.abs(np.asarray(actual) - reference))
                    for reference in (np.asarray(expected), np.asarray(per_draw)))
    print(f"paired bootstrap: {keys.size} rows, {clusters} clusters, {draws} draws, "
          f"PCG64 seed 42, median of 3; Python {python_time:.4f}s; "
          f"NumPy-per-draw {numpy_time:.4f}s; batched {batched_time:.4f}s; "
          f"{python_time / batched_time:.2f}x vs Python, "
          f"{numpy_time / batched_time:.2f}x vs NumPy-per-draw; "
          f"max abs difference {max_error:.3g}", flush=True)
