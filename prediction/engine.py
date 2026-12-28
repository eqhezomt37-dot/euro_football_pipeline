"""V4 训练/推理边界骨架：调用已登记的算法，不自带生产配方或写资产。

适配器从已准入样本构造快照，提供已冻结的版本及预期指纹。此处不替代源时间、
五产品 Target、特征血缘或模型真实序列化验证；适配器在拟合后必须只读。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from inspect import signature
from math import isfinite
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any, Callable, Literal, Mapping, Sequence

from dataprep.clock import label_before_cutoff, utc_time
from infrastructure.contracts import Family, Matrix, Predictor, Scalar, Trainer, digest_json

Scores = tuple[tuple[float, ...], ...]
Component = tuple[str, str]  # (view, family)
RawScores = Mapping[Component, Scores]
Phase = Literal["train", "cal_tail", "predict"]


def _name(value: str) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip()


def _names(values) -> tuple[str, ...]:
    if isinstance(values, str):
        raise ValueError("require a sequence of names, not one string")
    out = tuple(values)
    if not out or not all(_name(x) for x in out) or len(set(out)) != len(out):
        raise ValueError("require unique canonical names")
    return out


def _scalar(value: Scalar) -> Scalar:
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("expected immutable scalar")
    if isinstance(value, Integral):
        return int(value)
    out = float(value)
    if not isfinite(out):
        raise ValueError("non-finite scalar")
    return out


def _fixture_id(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 < value < 2**63:
        raise ValueError("fixture ID must be positive Int64")
    return int(value)


@dataclass(frozen=True)
class FeatureRow:
    """row_id 由上游按完整合同或票/期规范化；fixture_ids 是赛事实体集合。"""

    row_id: str
    fixture_ids: tuple[int, ...]
    decision_at: datetime
    values: tuple[Scalar, ...]

    def __post_init__(self) -> None:
        ids = tuple(sorted(_fixture_id(x) for x in self.fixture_ids))
        if not _name(self.row_id) or not ids or len(set(ids)) != len(ids):
            raise ValueError("missing row identity or duplicate fixture ID")
        object.__setattr__(self, "fixture_ids", ids)
        object.__setattr__(self, "decision_at", utc_time(self.decision_at, "decision_at"))
        object.__setattr__(self, "values", tuple(_scalar(x) for x in self.values))


@dataclass(frozen=True)
class Label:
    value: Scalar
    ready_at: datetime
    weight: float

    def __post_init__(self) -> None:
        value, weight = _scalar(self.value), _scalar(self.weight)
        if value is None or not isinstance(weight, (int, float)) or not isfinite(weight) or weight <= 0:
            raise ValueError("known target and positive finite weight required")
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "weight", float(weight))
        object.__setattr__(self, "ready_at", utc_time(self.ready_at, "label_ready_at"))


@dataclass(frozen=True)
class Snapshot:
    """已准入样本的不可变视图：绑定顺序、特征、逐键时间、标签/权重及上游快照。"""

    product: str
    clock: str
    window_id: str
    target: str
    source_snapshot: str
    phase: Phase
    features: tuple[str, ...]
    rows: tuple[FeatureRow, ...]
    labels: tuple[Label, ...] = ()
    row_meta: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not all(_name(x) for x in self.scope + (self.source_snapshot,)):
            raise ValueError("incomplete snapshot scope or source")
        features, rows, labels = _names(self.features), tuple(self.rows), tuple(self.labels)
        if not rows or any(type(r) is not FeatureRow or len(r.values) != len(features) for r in rows):
            raise ValueError("empty or misaligned feature rows")
        if len({r.row_id for r in rows}) != len(rows):
            raise ValueError("duplicate snapshot row ID")
        if self.phase == "predict":
            if labels:
                raise ValueError("prediction snapshot must not contain labels")
        elif self.phase in ("train", "cal_tail"):
            if (len(labels) != len(rows) or any(
                type(y) is not Label or y.ready_at <= row.decision_at for row, y in zip(rows, labels)
            )):
                raise ValueError("aligned mature labels required")
        else:
            raise ValueError("invalid snapshot phase")
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "labels", labels)
        if self.row_meta is not None:
            # 列式元数据仅允许逐行不可变标量，不传入整个 DataFrame（尤其是预测标签）。
            if not isinstance(self.row_meta, Mapping):
                raise ValueError("row_meta requires named aligned columns")
            meta = {}
            for key, values in self.row_meta.items():
                if not _name(key) or isinstance(values, (str, bytes)) or len(values) != len(rows):
                    raise ValueError("row_meta must align with snapshot rows")
                meta[key] = tuple(v if isinstance(v, bool) else _scalar(v) for v in values)
            object.__setattr__(self, "row_meta", MappingProxyType(meta))

    @property
    def scope(self) -> tuple[str, str, str, str]:
        return self.product, self.clock, self.window_id, self.target

    @property
    def sha256(self) -> str:
        # 使用仓内已有规范 JSON 身份；不读/写真实 SQLite、Parquet 或模型包。
        return digest_json({
            **({"row_meta": dict(self.row_meta)} if self.row_meta is not None else {}),
            "schema": 1, "scope": self.scope, "source": self.source_snapshot,
            "phase": self.phase, "features": self.features,
            "rows": [(r.row_id, r.fixture_ids, r.decision_at.isoformat(), r.values) for r in self.rows],
            "labels": [(y.value, y.ready_at.isoformat(), y.weight) for y in self.labels],
        })


@dataclass(frozen=True)
class View:
    name: str
    version: str
    features: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "features", _names(self.features))


# 标尺可以读取原始分量并处理已经融合的分值，不把现役公式硬编码成新默认。
Fuse = Callable[[RawScores], Sequence[Sequence[float]]]
Scale = Callable[[RawScores, Scores], Sequence[Sequence[float]]]
FitScale = Callable[[RawScores, Scores], Scale]
Calibrate = Callable[[Scores], Sequence[Sequence[float]]]
FitCalibration = Callable[[Scores, tuple[Label, ...]], Calibrate]


@dataclass(frozen=True)
class ScoreStages:
    fusion_id: str
    fuse: Fuse
    scale_id: str
    fit_scale: FitScale
    probability_id: str | None = None
    fit_probability: FitCalibration | None = None

    def __post_init__(self) -> None:
        if not (_name(self.fusion_id) and callable(self.fuse)
                and _name(self.scale_id) and callable(self.fit_scale)):
            raise ValueError("fusion and scale must be explicit and versioned")
        if not (self.probability_id is None and self.fit_probability is None
                or _name(self.probability_id) and callable(self.fit_probability)):
            raise ValueError("probability calibration must be explicitly versioned or disabled")


@dataclass(frozen=True)
class Recipe:
    """单产品单窗口，视角/算法、目标、拟合时界和后处理均独立声明。"""

    product: str
    clock: str
    window_id: str
    target: str
    components: tuple[Component, ...]
    seed: int
    train_cutoff: datetime
    predict_from: datetime
    stages: ScoreStages
    fit_transform: Callable[[Snapshot], Callable[[Snapshot], Snapshot]] | None = None

    def __post_init__(self) -> None:
        if any(isinstance(c, str) for c in self.components):
            raise ValueError("component must be a view/family pair")
        parts = tuple(tuple(c) for c in self.components)
        if self.fit_transform is not None and not callable(self.fit_transform):
            raise ValueError("fit_transform must be callable")
        if (not parts or any(len(x) != 2 or not all(_name(v) for v in x) for x in parts)
                or len(set(parts)) != len(parts)):
            raise ValueError("require unique registered view/family components")
        if not all(_name(x) for x in self.scope) or type(self.seed) is not int or self.seed < 0:
            raise ValueError("invalid recipe scope or seed")
        cut = utc_time(self.train_cutoff, "train_cutoff")
        start = utc_time(self.predict_from, "predict_from")
        if cut >= start:
            raise ValueError("training cutoff must precede prediction window")
        object.__setattr__(self, "components", parts)
        object.__setattr__(self, "train_cutoff", cut)
        object.__setattr__(self, "predict_from", start)

    @property
    def scope(self) -> tuple[str, str, str, str]:
        return self.product, self.clock, self.window_id, self.target


@dataclass(frozen=True)
class Prediction:
    fit_sha: str
    input_sha: str
    row_ids: tuple[str, ...]
    raw: RawScores
    fused: Scores
    scaled: Scores
    probabilities: Scores | None


@dataclass(frozen=True)
class FittedRun:
    recipe: Recipe
    train_sha: str
    tail_sha: str
    base_fit_sha: str
    fit_sha: str
    tail_raw: RawScores
    tail_row_ids: tuple[str, ...]
    _features: tuple[str, ...] = field(repr=False)
    _fit_fixtures: frozenset[int] = field(repr=False)
    _models: tuple[tuple[Component, View, Predictor], ...] = field(repr=False)
    _scale: Scale = field(repr=False)
    _calibrate: Calibrate | None = field(repr=False)
    _transform: Callable[[Snapshot], Snapshot] | None = field(default=None, repr=False)

    def save_artifacts(self, directory) -> Mapping[Component, Mapping[str, str]]:
        """将已注册的原生模型族逐个写成可校验 artifact。"""
        from pathlib import Path
        from prediction.model_adapters import save_deterministic_artifact

        root = Path(directory)
        result = {}
        for component, _view, predictor in self._models:
            filename = f"{component[0]}__{component[1]}.json"
            result[component] = save_deterministic_artifact(predictor, root / filename)
        return MappingProxyType(result)


def _check_snapshot(snapshot: Snapshot, recipe: Recipe, phase: Phase, expected_sha: str) -> str:
    if snapshot.scope != recipe.scope or snapshot.phase != phase:
        raise ValueError("snapshot scope or phase mismatch")
    actual_sha = snapshot.sha256
    if actual_sha != expected_sha:
        raise ValueError("snapshot fingerprint mismatch")
    return actual_sha


def _fixture_set(snapshot: Snapshot) -> frozenset[int]:
    return frozenset(fid for row in snapshot.rows for fid in row.fixture_ids)


def _matrix(snapshot: Snapshot, view: View) -> Matrix:
    missing = set(view.features) - set(snapshot.features)
    if missing:
        raise ValueError(f"missing view features: {sorted(missing)}")
    indices = [snapshot.features.index(name) for name in view.features]
    return tuple(tuple(row.values[i] for i in indices) for row in snapshot.rows)


def _scores(result, rows: int, *, probability=False) -> Scores:
    out = tuple(tuple(_scalar(x) for x in row) for row in result)
    if (len(out) != rows or not out[0] or any(len(row) != len(out[0]) for row in out)
            or any(not isinstance(x, (int, float)) or (probability and not 0 <= x <= 1)
                   for row in out for x in row)):
        raise ValueError("invalid probability output" if probability else "invalid score shape or values")
    return tuple(tuple(float(x) for x in row) for row in out)


def _view_matrices(snapshot, specs):
    # 一个不可变快照的同一视角只投影一次；拟合前仍须校验所有请求列。
    views = dict.fromkeys(view for _, view, _ in specs)
    return {view: _matrix(snapshot, view) for view in views}


def _with_meta(fn, *args, row_meta, view=None, **kwargs):
    # 只有显式声明 row_meta 的组件才消费；不捕获组件内部 TypeError 再重试。
    if row_meta is not None:
        try:
            params = signature(fn).parameters
        except (TypeError, ValueError):  # 无 Python 签名的旧 callable 仍按原签名调用。
            params = {}
        if "row_meta" in params:
            kwargs["row_meta"] = row_meta
            if view is not None and "view" in params:
                kwargs["view"] = view
    return fn(*args, **kwargs)


def _transformed(snapshot, transform):
    if transform is None:
        return snapshot
    out = transform(snapshot)
    # 转换器只可改变特征，不可借由切换标签、样本顺序或时点绕开上游门禁。
    if (not isinstance(out, Snapshot) or out.scope != snapshot.scope or out.phase != snapshot.phase
            or out.source_snapshot != snapshot.source_snapshot or out.labels != snapshot.labels
            or out.row_meta != snapshot.row_meta or len(out.rows) != len(snapshot.rows)
            or any((a.row_id, a.fixture_ids, a.decision_at) != (b.row_id, b.fixture_ids, b.decision_at)
                   for a, b in zip(out.rows, snapshot.rows))):
        raise ValueError("transform changed sample identity, clock, labels or metadata")
    return out


def _raw(models, snapshot: Snapshot) -> RawScores:
    matrices = _view_matrices(snapshot, models)
    return MappingProxyType({
        key: _scores(_with_meta(model, matrices[view], row_meta=snapshot.row_meta), len(snapshot.rows))
        for key, view, model in models
    })


class Engine:
    """仅编排 adapter；不拟合任何未显式登记的模型、算法或参数。"""

    def __init__(self) -> None:
        self._views: dict[str, View] = {}
        self._families: dict[str, Family] = {}

    @staticmethod
    def _register(entry, registry) -> None:
        if not _name(entry.name) or not _name(entry.version) or entry.name in registry:
            raise ValueError("invalid or duplicate registration")
        registry[entry.name] = entry

    def register_view(self, view: View) -> None:
        self._register(view, self._views)

    def register_family(self, family: Family) -> None:
        if not callable(family.fit):
            raise ValueError("family requires a fit adapter")
        self._register(family, self._families)

    def fit(self, recipe: Recipe, train: Snapshot, cal_tail: Snapshot, *,
            expected_train_sha: str, expected_tail_sha: str) -> FittedRun:
        train_sha = _check_snapshot(train, recipe, "train", expected_train_sha)
        tail_sha = _check_snapshot(cal_tail, recipe, "cal_tail", expected_tail_sha)
        train_ids, tail_ids = _fixture_set(train), _fixture_set(cal_tail)
        if train_ids & tail_ids:
            raise ValueError("same fixture crosses fitting and calibration")
        if train.features != cal_tail.features:
            raise ValueError("calibration features must match training order")
        for snapshot, first, cutoff in (
            (train, None, recipe.train_cutoff),
            (cal_tail, recipe.train_cutoff, recipe.predict_from),
        ):
            if any((first is not None and row.decision_at < first)
                   or not label_before_cutoff(label.ready_at, cutoff)
                   for row, label in zip(snapshot.rows, snapshot.labels)):
                raise ValueError("fitting or calibration labels fall outside their causal window")
        if any(view not in self._views or family not in self._families for view, family in recipe.components):
            raise ValueError("unknown view or family")
        specs = [(key, self._views[key[0]], self._families[key[1]]) for key in recipe.components]
        # 所有视角列与时间门禁先通过，才调用可能昂贵的原生 fit adapter。
        original_features = train.features
        transform = None if recipe.fit_transform is None else recipe.fit_transform(train)
        if recipe.fit_transform is not None and not callable(transform):
            raise ValueError("fit_transform must return a frozen callable")
        train, cal_tail = _transformed(train, transform), _transformed(cal_tail, transform)
        if train.features != cal_tail.features:
            raise ValueError("transform produced inconsistent feature order")
        matrices = _view_matrices(train, specs)
        y, w = tuple(label.value for label in train.labels), tuple(label.weight for label in train.labels)
        models = tuple((key, view, _with_meta(family.fit, matrices[view], y, w, seed=recipe.seed,
                                               row_meta=train.row_meta, view=view))
                       for key, view, family in specs)
        raw = _raw(models, cal_tail)
        stage = recipe.stages
        fused = _scores(stage.fuse(raw), len(cal_tail.rows))
        scale = _with_meta(stage.fit_scale, raw, fused, row_meta=cal_tail.row_meta)
        if not callable(scale):
            raise ValueError("scale fit must return a frozen adapter")
        scaled = _scores(_with_meta(scale, raw, fused, row_meta=cal_tail.row_meta), len(cal_tail.rows))
        calibrate = None
        if stage.fit_probability is not None:
            calibrate = stage.fit_probability(scaled, cal_tail.labels)
            if not callable(calibrate):
                raise ValueError("probability fit must return a frozen adapter")
        base_sha = digest_json({
            **({"transform_train_sha": train.sha256, "transform_id": getattr(recipe.fit_transform, "version", None)}
               if transform is not None else {}),
            "schema": 1, "scope": recipe.scope, "seed": recipe.seed, "training": train_sha,
            "train_cutoff": recipe.train_cutoff.isoformat(),
            "components": [(key, v.version, v.features, f.version) for key, v, f in specs],
        })
        fit_sha = digest_json({
            "base": base_sha, "tail": tail_sha, "predict_from": recipe.predict_from.isoformat(),
            "fusion": stage.fusion_id, "scale": stage.scale_id, "probability": stage.probability_id,
        })
        return FittedRun(recipe, train_sha, tail_sha, base_sha, fit_sha, raw,
                         tuple(row.row_id for row in cal_tail.rows), original_features,
                         train_ids | tail_ids, models, scale, calibrate, transform)

    def predict(self, fitted: FittedRun, snapshot: Snapshot, *, expected_sha: str) -> Prediction:
        recipe = fitted.recipe
        input_sha = _check_snapshot(snapshot, recipe, "predict", expected_sha)
        if snapshot.features != fitted._features:
            raise ValueError("prediction features must match training order")
        if (any(row.decision_at < recipe.predict_from for row in snapshot.rows)
                or fitted._fit_fixtures & _fixture_set(snapshot)):
            raise ValueError("prediction precedes the forward window or repeats a fitted fixture")
        snapshot = _transformed(snapshot, fitted._transform)
        n = len(snapshot.rows)
        raw = _raw(fitted._models, snapshot)
        if any(len(raw[key][0]) != len(fitted.tail_raw[key][0]) for key in raw):
            raise ValueError("raw prediction width differs from frozen calibration")
        # predict 不会调用任何 fit；加入预测批次不相关行不能重算 cal-tail 标尺。
        fused = _scores(recipe.stages.fuse(raw), n)
        scaled = _scores(_with_meta(fitted._scale, raw, fused, row_meta=snapshot.row_meta), n)
        probabilities = None if fitted._calibrate is None else _scores(fitted._calibrate(scaled), n, probability=True)
        return Prediction(fitted.fit_sha, input_sha, tuple(r.row_id for r in snapshot.rows),
                          raw, fused, scaled, probabilities)
