"""M3.05 的时间权重、Kish ESS 与实际重训日历骨架；不拟合或读取资产。"""
from __future__ import annotations

from calendar import monthrange
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite
from numbers import Integral, Real

import numpy as np

from matchdata.clock import utc_time


def _nonnegative_vector(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 1 or raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a one-dimensional real vector")
    vector = raw.astype(np.float64, copy=False)
    if not np.isfinite(vector).all() or (vector < 0).any():
        raise ValueError(f"{name} must be finite and nonnegative")
    return vector


def exponential_weights(age_days: Sequence[float] | np.ndarray,
                        half_life_days: float | None) -> np.ndarray:
    """沿用 SampleRecipe 的 2^(-age/half_life)；None 为等权，不补负年龄。"""
    ages = _nonnegative_vector(age_days, "age_days")
    if half_life_days is None:
        return np.ones(ages.shape, dtype=np.float64)
    if (isinstance(half_life_days, bool) or not isinstance(half_life_days, Real)
            or not isfinite(half_life_days) or half_life_days <= 0):
        raise ValueError("half_life_days must be finite and positive or None")
    # 极短半衰期允许浮点下溢为零；不偷偷换成等权，也不授权零权重拟合。
    with np.errstate(over="ignore", under="ignore"):
        return np.exp2(-ages / half_life_days)


def effective_sample_size(weights: Sequence[float] | np.ndarray) -> float:
    """Kish ESS = (sum w)^2/sum(w^2)；空样本或全零权重返回 0。"""
    values = _nonnegative_vector(weights, "weights")
    largest = values.max(initial=0.0)
    if largest == 0:
        return 0.0
    # ESS 与共同尺度无关；先缩放，避免极小权重平方下溢或极大权重溢出。
    with np.errstate(under="ignore"):
        scaled = values / largest
        ess = scaled.sum() ** 2 / np.dot(scaled, scaled)
    return min(float(ess), float(values.size))


@dataclass(frozen=True)
class RetrainSlice:
    """一次预定 fit 及随后的复用区间；训练上界含端点，评估上界不含端点。"""

    train_start: datetime
    train_end: datetime
    eval_start: datetime
    eval_end: datetime

    def __post_init__(self) -> None:
        for field in ("train_start", "train_end", "eval_start", "eval_end"):
            object.__setattr__(self, field, utc_time(getattr(self, field), field))
        if not self.train_start <= self.train_end < self.eval_start < self.eval_end:
            raise ValueError("require train_start <= train_end < eval_start < eval_end")


def _shift_months(value: datetime, months: int) -> datetime:
    year, month0 = divmod(value.year * 12 + value.month - 1 + months, 12)
    month = month0 + 1
    return value.replace(year=year, month=month, day=min(value.day, monthrange(year, month)[1]))


def retrain_schedule(eval_start: datetime, eval_end: datetime, *, history_start: datetime,
                     cadence_months: int | None,
                     history_months: int | None = None) -> tuple[RetrainSlice, ...]:
    """用 UTC 自然月生成无交叠的评估区间；首月可不完整，None 为冻结模型。

    每个区间开始才计划一次 fit，区间内部继续更新动态特征但复用该模型。
    区间数只是预定 fit 数，实际 fit 数须以执行收据计，不以合成日期冒充。
    """
    left = utc_time(eval_start, "eval_start")
    right = utc_time(eval_end, "eval_end")
    lower = utc_time(history_start, "history_start")
    if not lower < left < right:
        raise ValueError("require history_start < eval_start < eval_end")
    if cadence_months is not None and (
            isinstance(cadence_months, bool) or not isinstance(cadence_months, Integral)
            or cadence_months not in (1, 2, 3)):
        raise ValueError("cadence_months must be 1, 2, 3 or None (frozen)")
    if history_months is not None and (
            isinstance(history_months, bool) or not isinstance(history_months, Integral)
            or history_months not in (12, 24, 36, 48, 60)):
        raise ValueError("history_months must be 12, 24, 36, 48, 60 or None (full)")

    # 以首个评估日所在 UTC 月锚定，部分首月不推迟后续的自然月切换。
    anchor = left.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    windows = []
    while left < right:
        if cadence_months is None:
            end = right
        else:
            anchor = _shift_months(anchor, int(cadence_months))
            end = min(anchor, right)
        start = lower if history_months is None else max(lower, _shift_months(left, -int(history_months)))
        windows.append(RetrainSlice(start, left - timedelta(microseconds=1), left, end))
        left = end
    return tuple(windows)


def eligible_train_ids(window: RetrainSlice, fixture_ids: Sequence[int] | np.ndarray,
                       decision_at: Sequence[datetime],
                       label_ready_at: Sequence[datetime]) -> np.ndarray:
    """只在已合法的样本中做时间筛选；未声明成熟时间不回填，不替代样本准入。"""
    if not len(fixture_ids) == len(decision_at) == len(label_ready_at):
        raise ValueError("fixture_ids, decision_at and label_ready_at must have equal length")
    kept = []
    for fixture_id, decision, ready in zip(fixture_ids, decision_at, label_ready_at, strict=True):
        if (isinstance(fixture_id, bool) or not isinstance(fixture_id, Integral)
                or not 0 < fixture_id < 2**63):
            raise ValueError("fixture_id must be a positive Int64")
        decision = utc_time(decision, "decision_at")
        ready = utc_time(ready, "label_ready_at")
        if ready < decision:
            raise ValueError("label_ready_at cannot precede the decision")
        if window.train_start <= decision <= ready <= window.train_end:
            kept.append(fixture_id)
    return np.asarray(kept, dtype=np.int64)
