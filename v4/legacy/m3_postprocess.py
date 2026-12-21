"""M3.07/.08 离线后处理：复用 RawOOF，绝不调用基础模型或策略的 fit。

上游须按完整机会键对齐二元 Target、各模型版本、季别与真实成熟证据；此处不
把逻辑指纹当作真实资产验收，也不把裸分当成真概率。
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from numbers import Real
from types import MappingProxyType
import re

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from v4.data.clock import utc_time
from v4.infrastructure.contracts import digest_json
from v4.prediction.engine import Component, Snapshot
from v4.legacy.m3_protocol import DEV_SEASONS, PRODUCTS, STRESS_SEASON

Vector = tuple[float, ...]
_HISTORY = frozenset(("2019-20", "2020-21", "2021-22", *DEV_SEASONS))


def _name(value: str) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip()


def _vector(values: Sequence[float]) -> Vector:
    # 不把字符串、布尔或已溢出的分数自动改成数值。
    parts = tuple(values)
    if not parts or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) or not isfinite(v)
                        for v in parts):
        raise ValueError("scores must be a non-empty finite numeric vector")
    return tuple(float(v) for v in parts)


@dataclass(frozen=True)
class RawOOF:
    """同窗各基础模型已对齐的一维分数；多输出模型须先明确绑定二元 Target。"""

    snapshot: Snapshot
    base_fit_sha: str
    seasons: tuple[str, ...]
    scores: Mapping[Component, Vector]
    score_kind: str  # score=裸分，logit=明确声明的二元 log-odds

    def __post_init__(self) -> None:
        snapshot, seasons = self.snapshot, tuple(self.seasons)
        if (snapshot.product not in PRODUCTS or snapshot.phase not in ("cal_tail", "predict")
                or not isinstance(self.base_fit_sha, str) or not re.fullmatch(r"[a-f0-9]{64}", self.base_fit_sha)
                or self.score_kind not in ("score", "logit")):
            raise ValueError("invalid RawOOF product, phase, base fit identity or score kind")
        if (len(seasons) != len(snapshot.rows)
                or any(not isinstance(s, str) or s not in _HISTORY | {STRESS_SEASON} for s in seasons)):
            raise ValueError("RawOOF needs one registered season for each row")
        raw = {}
        for component, scores in self.scores.items():
            if type(component) is not tuple or len(component) != 2 or not all(map(_name, component)):
                raise ValueError("component must be a canonical (view, family) key")
            raw[component] = _vector(scores)
        if not raw or any(len(scores) != len(snapshot.rows) for scores in raw.values()):
            raise ValueError("RawOOF scores do not match frozen row order")
        object.__setattr__(self, "seasons", seasons)
        object.__setattr__(self, "scores", MappingProxyType(raw))

    @property
    def sha256(self) -> str:
        return digest_json((self.snapshot.sha256, self.base_fit_sha, self.seasons, self.score_kind,
                            sorted(self.scores.items())))


def _weights(scores: Mapping[Component, Vector], weights: Mapping[Component, float]) -> dict[Component, float]:
    if not scores or scores.keys() != weights.keys():
        raise ValueError("weights must explicitly match all RawOOF components")
    keys = sorted(scores)
    vector = np.asarray(_vector([weights[key] for key in keys]), dtype=np.float64)
    if (vector < 0).any() or vector.max() == 0:
        raise ValueError("weights must be nonnegative with a positive total")
    vector /= vector.max()  # 先缩放，有限大权重也不会因直接求和溢出。
    return dict(zip(keys, (vector / vector.sum()).tolist(), strict=True))


def _fuse(scores: Mapping[Component, Vector], normalized: Mapping[Component, float]) -> Vector:
    # 固定累加顺序，不依赖字典插入顺序，也不对当前预测批次重估权重。
    fused = np.zeros(len(next(iter(scores.values()))), dtype=np.float64)
    for key, weight in normalized.items():
        fused += weight * np.asarray(scores[key], dtype=np.float64)
    return _vector(fused)


def fuse_scores(raw: RawOOF, weights: Mapping[Component, float]) -> Vector:
    return _fuse(raw.scores, _weights(raw.scores, weights))


@dataclass(frozen=True)
class TailScale:
    center: float
    spread: float

    def apply(self, scores: Vector) -> Vector:
        return _vector((np.asarray(scores, dtype=np.float64) - self.center) / self.spread)


@dataclass(frozen=True)
class Calibrator:
    method: str
    slope: float
    intercept: float

    def predict(self, scores: Vector) -> Vector:
        logits = _vector(np.asarray(scores, dtype=np.float64) * self.slope + self.intercept)
        return tuple(expit(logits).tolist())


def _fit_calibration(method: str, scores: Vector, tail: Snapshot) -> Calibrator:
    x = np.asarray(scores, dtype=np.float64)
    y = np.asarray([label.value for label in tail.labels])
    if y.dtype.kind not in "iuf" or set(y.tolist()) != {0, 1}:
        raise ValueError("probability calibration requires both binary outcomes")
    sample_weight = np.asarray([label.weight for label in tail.labels], dtype=np.float64)
    sample_weight /= sample_weight.max()
    if set(y[sample_weight > 0].tolist()) != {0, 1}:
        raise ValueError("calibration requires effective weight for both outcomes")
    sample_weight /= sample_weight.sum()
    platt = method == "platt"

    def objective(params: np.ndarray):
        logits = params[0] * x + (params[1] if platt else 0.0)
        # logaddexp 稳定计算负对数似然；Platt 加固定轻正则，避免小尾样本完全分离。
        loss = np.dot(sample_weight, np.logaddexp(0, (1 - 2 * y) * logits))
        error = sample_weight * (expit(logits) - y)
        slope_grad = np.dot(error, x)
        if platt:
            loss += 0.5e-6 * params[0] ** 2
            return loss, np.asarray((slope_grad + 1e-6 * params[0], error.sum()))
        return loss, np.asarray((slope_grad,))

    # 正温度为 1/slope，截距固定为零；Platt 截距独立，斜率非负以保留顺序。
    result = minimize(objective, [1.0, 0.0] if platt else [1.0], jac=True, method="L-BFGS-B",
                      bounds=[(0.0, 20.0), (-40.0, 40.0)] if platt else [(0.05, 20.0)])
    if not result.success or not isfinite(result.fun) or not np.isfinite(result.x).all():
        raise ValueError("calibration fit failed; no parameters emitted")
    return Calibrator(method, float(result.x[0]), float(result.x[1]) if platt else 0.0)


@dataclass(frozen=True)
class FittedPostprocess:
    scope: tuple[str, str, str, str]
    base_fit_sha: str
    tail_sha: str
    tail_start: datetime
    cutoff: datetime
    tail_rows: frozenset[str]
    tail_fixtures: frozenset[int]
    score_kind: str
    weights: tuple[tuple[Component, float], ...]
    scale: TailScale
    calibrator: Calibrator | None

    @property
    def sha256(self) -> str:
        cal = self.calibrator
        return digest_json((self.scope, self.base_fit_sha, self.tail_sha, self.tail_start.isoformat(),
                            self.cutoff.isoformat(), self.score_kind, self.weights,
                            (self.scale.center, self.scale.spread),
                            (cal.method, cal.slope, cal.intercept) if cal else None))


def _fixtures(snapshot: Snapshot) -> frozenset[int]:
    return frozenset(fid for row in snapshot.rows for fid in row.fixture_ids)


def fit_postprocess(tail: RawOOF, weights: Mapping[Component, float], *,
                    tail_start: datetime, cutoff: datetime,
                    scale: str, calibration: str) -> FittedPostprocess:
    """只在前向窗之前的独立 cal-tail 重算标尺及可选概率参数。"""
    if scale not in ("identity", "zscore") or calibration not in ("none", "temperature", "platt"):
        raise ValueError("declare a supported scale and probability calibration")
    if calibration == "temperature" and (tail.score_kind != "logit" or scale != "identity"):
        raise ValueError("temperature requires explicit logits and identity scale")
    start, end = utc_time(tail_start, "tail_start"), utc_time(cutoff, "cutoff")
    snapshot = tail.snapshot
    if (snapshot.phase != "cal_tail" or not start < end or not set(tail.seasons) <= _HISTORY
            or any(not start <= row.decision_at < label.ready_at < end
                   for row, label in zip(snapshot.rows, snapshot.labels, strict=True))):
        raise ValueError("cal-tail requires historical mature labels strictly before cutoff")
    normalized = _weights(tail.scores, weights)
    fused = _fuse(tail.scores, normalized)
    tail_scale = TailScale(0.0, 1.0)
    if scale == "zscore":
        # 只依赖历史尾部分数。退化尺度报缺证，不拿预测窗重补。
        tail_scale = TailScale(float(np.mean(fused)), float(np.std(fused, ddof=0)))
        if min(fused) == max(fused) or not (isfinite(tail_scale.center) and isfinite(tail_scale.spread) and tail_scale.spread > 0):
            raise ValueError("cal-tail zscore requires positive finite spread")
    scaled = tail_scale.apply(fused)
    calibrator = None if calibration == "none" else _fit_calibration(calibration, scaled, snapshot)
    return FittedPostprocess(snapshot.scope, tail.base_fit_sha, tail.sha256, start, end,
                             frozenset(row.row_id for row in snapshot.rows), _fixtures(snapshot),
                             tail.score_kind, tuple(normalized.items()), tail_scale, calibrator)


@dataclass(frozen=True)
class FixedPrediction:
    raw: RawOOF
    postprocess_sha: str
    fused: Vector
    scaled: Vector
    probability: Vector | None

    @property
    def sha256(self) -> str:
        return digest_json((self.raw.sha256, self.postprocess_sha, self.fused, self.scaled, self.probability))


def predict_postprocess(fitted: FittedPostprocess, forward: RawOOF) -> FixedPrediction:
    """前向批只应用冻结参数；对手臂永远看不到本批标签。"""
    snapshot = forward.snapshot
    weights = dict(fitted.weights)
    if (snapshot.phase != "predict" or snapshot.scope != fitted.scope or forward.base_fit_sha != fitted.base_fit_sha
            or forward.score_kind != fitted.score_kind or forward.scores.keys() != weights.keys()):
        raise ValueError("forward RawOOF mismatch in phase, scope or base fit identity")
    if (_fixtures(snapshot) & fitted.tail_fixtures or fitted.tail_rows & {row.row_id for row in snapshot.rows}
            or any(row.decision_at < fitted.cutoff for row in snapshot.rows)):
        raise ValueError("forward rows precede cutoff or overlap the calibration tail")
    fused = _fuse(forward.scores, weights)
    scaled = fitted.scale.apply(fused)
    if fitted.calibrator is not None:
        prob = fitted.calibrator.predict(scaled)
    else:
        # 只有明确注册的原始 log-odds 才有未校准概率基线，裸分不冒充概率。
        prob = tuple(expit(fused).tolist()) if fitted.score_kind == "logit" else None
    return FixedPrediction(forward, fitted.sha256, fused, scaled, prob)


@dataclass(frozen=True)
class StrategyReceipt:
    strategy_id: str
    prediction_sha: str
    fit_calls: int  # 执行器收据里的基础模型 fit 计数，不是小型概率校准计数。


def compare_fixed(prediction: FixedPrediction, receipts: Iterable[StrategyReceipt]) -> tuple[StrategyReceipt, ...]:
    """只验多策略复用了同一冻结预测；不调用策略/训练器，也不选赢家。"""
    if not set(prediction.raw.seasons) <= set(DEV_SEASONS):
        raise ValueError("strategy comparison requires Dev only; stress predictions are diagnostic only")
    rows, prediction_sha = tuple(receipts), prediction.sha256
    if (len(rows) < 2 or any(not _name(row.strategy_id) or row.prediction_sha != prediction_sha for row in rows)
            or len({row.strategy_id for row in rows}) != len(rows)):
        raise ValueError("unique strategies must bind the same frozen prediction SHA")
    if any(type(row.fit_calls) is not int or row.fit_calls != 0 for row in rows):
        raise ValueError("fixed prediction comparison requires fit_calls == 0")
    return rows
