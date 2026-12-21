"""候选减基线的配对聚簇区间；新算子，未接入既有评估门禁。"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class GroupSums:
    cluster_ids: NDArray[np.int64]
    row_counts: NDArray[np.int64]
    numerators: NDArray[np.float64]
    denominators: NDArray[np.float64] | None


def _pairs(values: ArrayLike, size: int, name: str) -> NDArray[np.float64]:
    raw = np.asarray(values)
    if raw.shape != (size, 2) or raw.dtype.kind not in "biuf":
        raise ValueError(f"{name} must be a real (rows, 2) array: baseline, candidate")
    with np.errstate(over="ignore"):
        pairs = raw.astype(np.float64, copy=False)
    if not np.isfinite(pairs).all():
        raise ValueError(f"{name} must contain finite float64 values")
    return pairs


def summarize_groups(cluster_ids: ArrayLike, numerators: ArrayLike,
                     denominators: ArrayLike | None = None) -> GroupSums:
    """按 ID 升序汇总已对齐的两臂逐行贡献，不按任一臂是否出单筛样本。

    场、票、期可直接传 int64 身份；销售日由调用方按既有时钟预先转成 int64
    日序号。两列依次为基线、候选。明确无出单用分子和分母均为 0，不接受
    NaN 代替缺的收据；不传分母表示总量指标而非比率。
    """
    ids = np.asarray(cluster_ids)
    if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu"
            or (ids.dtype.kind == "u" and ids.max() > np.uint64(np.iinfo(np.int64).max))):
        raise ValueError("cluster_ids must be a non-empty vector of int64-compatible IDs")
    numer = _pairs(numerators, ids.size, "numerators")
    denom = None if denominators is None else _pairs(denominators, ids.size, "denominators")
    if denom is not None:
        if (denom < 0).any() or ((denom == 0) & (numer != 0)).any():
            raise ValueError("denominators must be nonnegative; zero requires zero numerator")
    keys, codes, counts = np.unique(ids.astype(np.int64, copy=False),
                                    return_inverse=True, return_counts=True)

    def group(values: NDArray[np.float64]) -> NDArray[np.float64]:
        # 只对稠密编码做 bincount，不能用原始 ID 当数组下标。
        totals = np.column_stack([np.bincount(codes, weights=values[:, arm]) for arm in (0, 1)])
        if not np.isfinite(totals).all():
            raise ValueError("invalid or overflowing grouped sum")
        return totals

    return GroupSums(keys, counts.astype(np.int64, copy=False),
                     group(numer), None if denom is None else group(denom))


def paired_cluster_bootstrap(cluster_ids: ArrayLike, numerators: ArrayLike,
                             denominators: ArrayLike | None = None, *,
                             n_resamples: int = 2000, seed: int = 42,
                             confidence_level: float = 0.95, batch_size: int = 256,
                             zero_denominator: Literal["raise", "report"] = "raise") -> dict:
    """整组有放回，同一组序列给两臂；比较各自总量或各自分子和 / 分母和。

    输入至少有两个独立聚簇。观察样本任一臂分母为空直接报错。重抽样若出现空
    分母，默认报错；显式 report 时只给有定义子样本的诊断区间和准确缺失计数，
    状态为 INSUFFICIENT_EVIDENCE，不能作晋级证据。无定义抽样不替换为零或补抽。
    """
    for name, value, minimum in (("n_resamples", n_resamples, 1), ("batch_size", batch_size, 1),
                                 ("seed", seed, 0)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if (isinstance(confidence_level, (bool, np.bool_)) or not isinstance(confidence_level, Real)
            or not 0 < confidence_level < 1):
        raise ValueError("confidence_level must be finite and between 0 and 1")
    if zero_denominator not in ("raise", "report"):
        raise ValueError("zero_denominator must be 'raise' or 'report'")

    groups = summarize_groups(cluster_ids, numerators, denominators)
    size = groups.cluster_ids.size
    if size < 2:
        raise ValueError("paired bootstrap requires at least two clusters")
    n_resamples = int(n_resamples)
    # 顺序固定为排序后的身份；PCG64 与分批大小解耦，共用相同的两臂抽样索引。
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    # 临时矩阵通常最多约 100 万个索引与等量的值；单个特别宽的抽样行除外。
    batch = min(int(batch_size), max(1, 1_000_000 // size))
    draws = np.empty(n_resamples, dtype=np.float64)
    used = 0

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            point = groups.numerators.sum(axis=0)
            if groups.denominators is not None:
                observed_counts = groups.denominators.sum(axis=0)
                if (observed_counts == 0).any():
                    raise ValueError("observed paired denominator is zero")
                point /= observed_counts
            difference = float(point[1] - point[0])
            for first in range(0, n_resamples, batch):
                sample = rng.integers(0, size, size=(min(batch, n_resamples - first), size),
                                      dtype=np.int64)
                a = groups.numerators[:, 0][sample].sum(axis=1)
                b = groups.numerators[:, 1][sample].sum(axis=1)
                if groups.denominators is not None:
                    na = groups.denominators[:, 0][sample].sum(axis=1)
                    nb = groups.denominators[:, 1][sample].sum(axis=1)
                    valid = (na > 0) & (nb > 0)
                    if not valid.all() and zero_denominator == "raise":
                        raise ValueError("resampled paired denominator is zero")
                    deltas = b[valid] / nb[valid] - a[valid] / na[valid]
                else:
                    deltas = b - a
                draws[used:used + deltas.size] = deltas
                used += deltas.size
            tail = (1 - float(confidence_level)) / 2
            low, high = (map(float, np.quantile(draws[:used], [tail, 1 - tail])) if used
                         else (None, None))
    except FloatingPointError as exc:
        raise ValueError("non-finite bootstrap calculation") from exc

    return {
        "statistic": "total" if denominators is None else "ratio",
        "status": "OK" if used == n_resamples else "INSUFFICIENT_EVIDENCE",
        "difference": difference,
        "ci_low": low,
        "ci_high": high,
        "draws_used": used,
        "draws_undefined": n_resamples - used,
        "clusters": size,
        "n_resamples": n_resamples,
        "confidence_level": float(confidence_level),
        "seed": int(seed),
    }
