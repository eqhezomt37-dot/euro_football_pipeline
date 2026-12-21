"""M3.03 特征消融预注册与折内标准化；不算新特征、不训练、不接触资产。"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite

import polars as pl

from v4.legacy.m3_protocol import DEV_SEASONS, PRODUCTS, load_protocol, validate_screen_arms
from v4.data.polars_ops import normalize_ids

_MISSING = "__missing"
_PERMANENT = "__permanent_missing"


def _ordered_names(values: Sequence[str], label: str) -> tuple[str, ...]:
    if (isinstance(values, (str, bytes)) or not isinstance(values, Sequence)
            or not values or any(not isinstance(x, str) or not x or x != x.strip() for x in values)
            or len(set(values)) != len(values)):
        raise ValueError(f"{label} must contain unique, nonempty names in order")
    return tuple(values)


@dataclass(frozen=True)
class AblationArm:
    arm_id: str
    drop_family: str | None
    features: tuple[str, ...]


@dataclass(frozen=True)
class AblationGroup:
    group_id: str
    product: str
    arms: tuple[AblationArm, ...]


def register_ablation_group(
    group_id: str,
    *,
    product: str,
    baseline_features: Sequence[str],
    family_features: Mapping[str, Sequence[str]],
    arms: Sequence[tuple[str, str | None]],
) -> AblationGroup:
    """冻结一个 B1 首臂、每候选仅消一个族的实际选列方案。

    族映射由上游特征登记提供；受影响的跨族派生列也须逐列登记。函数不推断
    依赖、不复制公式、不改变待比较样本；有效选列相同则不算独立臂。
    """
    _ordered_names((group_id,), "group_id")
    if product not in PRODUCTS:
        raise ValueError("unknown product")
    baseline = _ordered_names(baseline_features, "baseline_features")
    validate_screen_arms(tuple(arm_id for arm_id, _ in arms))
    if arms[0][1] is not None:
        raise ValueError("B1 must preserve the entire frozen baseline")

    drops: dict[str, frozenset[str]] = {}
    for family, columns in family_features.items():
        _ordered_names((family,), "feature family")
        excluded = frozenset(_ordered_names(columns, family))
        if not excluded <= set(baseline):
            raise ValueError(f"{family} includes a feature outside B1")
        drops[family] = excluded

    registered = [AblationArm("B1", None, baseline)]
    effective = {baseline}
    for arm_id, family in arms[1:]:
        if family not in drops:
            raise ValueError(f"{arm_id} must disable one registered feature family")
        features = tuple(name for name in baseline if name not in drops[family])
        if not features:
            raise ValueError(f"{arm_id} removes every feature")
        if features in effective:
            raise ValueError(f"{arm_id} duplicates an effective feature arm")
        effective.add(features)
        registered.append(AblationArm(arm_id, family, features))
    return AblationGroup(group_id, product, tuple(registered))


@dataclass(frozen=True)
class FeatureScale:
    name: str
    observed_fit: int
    center: float | None
    scale: float | None


@dataclass(frozen=True)
class FoldScaler:
    """只持有 fit 相位统计，不保存 DataFrame 或引用 val/cal-tail。"""

    id_columns: tuple[str, ...]
    scales: tuple[FeatureScale, ...]


def _prepare(frame: pl.DataFrame, names: tuple[str, ...], ids: tuple[str, ...]) -> pl.DataFrame:
    required = set(ids + names)
    if missing := required - set(frame.columns):
        raise ValueError(f"schema missing columns: {sorted(missing)}")
    reserved = set(ids) | {"fixture_id", "match_id", "phase", "season"}
    if any(name in reserved or name.endswith((_MISSING, _PERMANENT)) for name in names):
        raise ValueError("identity, phase, season and generated masks cannot be scaled")
    if any(name.endswith((_MISSING, _PERMANENT)) for name in ids):
        raise ValueError("identity columns cannot collide with generated masks")
    if any(frame[name].null_count() for name in ids):
        raise ValueError("identity columns cannot be null")
    try:
        keyed = normalize_ids(frame.select(ids), *ids)
    except pl.exceptions.InvalidOperationError as exc:
        raise ValueError("identity columns must fit signed Int64") from exc

    expressions = []
    for name in names:
        dtype = frame.schema[name]
        if not dtype.is_numeric() and dtype != pl.Null:
            raise ValueError(f"{name}: explicit numeric feature or Null expected")
        flag = name + _PERMANENT
        if flag in frame.columns:
            if frame.schema[flag] != pl.Boolean or frame[flag].null_count():
                raise ValueError(f"{flag}: must be a non-null Boolean")
            permanent = pl.col(flag)
        else:
            permanent = pl.lit(False)
        expressions.extend([pl.col(name).cast(pl.Float64), permanent.alias(flag)])
    values = frame.select(expressions)
    invalid = values.select(
        (pl.col(name).is_not_null()
         & (~pl.col(name).is_finite() | pl.col(name + _PERMANENT))).any()
        for name in names
    ).row(0)
    if any(invalid):
        name = names[invalid.index(True)]
        raise ValueError(f"{name}: non-finite value or observation marked permanently missing")
    return keyed.hstack(values)


def fit_fold_scaler(
    fit: pl.DataFrame,
    feature_names: Sequence[str],
    *,
    id_columns: Sequence[str] = ("fixture_id",),
) -> FoldScaler:
    """从非空、已准入且逐行标记 phase=train 的历史折拟合总体均值/标准差。

    上游仍须证明实际窗口归属和可用时点。验证/校准尾部/压测行只能调用 transform。
    常量列用比例 1；fit 全空列无中心/标尺，任何相位都不借后来值回填。
    """
    names = _ordered_names(feature_names, "feature_names")
    ids = _ordered_names(id_columns, "id_columns")
    if fit.is_empty() or not {"phase", "season"} <= set(fit.columns):
        raise ValueError("nonempty train phase and season evidence required")
    if fit.schema["phase"] != pl.String or fit["phase"].null_count() or (fit["phase"] != "train").any():
        raise ValueError("fit may contain only train phase rows")
    history_start = int(load_protocol()["protocol"]["data"]["legal_history_start"][:4])
    last_dev_start = int(DEV_SEASONS[-1][:4])
    allowed = tuple(f"{y}-{(y + 1) % 100:02d}" for y in range(history_start, last_dev_start + 1))
    if (fit.schema["season"] != pl.String or fit["season"].null_count()
            or (~fit["season"].is_in(allowed)).any()):
        raise ValueError("fit requires registered historical seasons; stress is transform only")
    data = _prepare(fit, names, ids)
    values = data.select(
        expr.alias(f"{i}_{stat}")
        for i, name in enumerate(names)
        for stat, expr in (
            ("n", pl.col(name).count()),
            ("mean", pl.col(name).mean()),
            ("std", pl.col(name).std(ddof=0)),
        )
    ).row(0)
    scales = []
    for i, name in enumerate(names):
        count, center, spread = values[3 * i:3 * i + 3]
        if count:
            if center is None or spread is None or not (isfinite(center) and isfinite(spread)):
                raise ValueError(f"{name}: fit statistics are not finite")
            scales.append(FeatureScale(name, count, center, spread if spread > 0 else 1.0))
        else:
            scales.append(FeatureScale(name, 0, None, None))
    return FoldScaler(ids, tuple(scales))


def transform_fold(frame: pl.DataFrame, scaler: FoldScaler) -> pl.DataFrame:
    """只应用冻结值；返回 Int64 原顺序 ID、标准化值和两个互斥布尔掩码。

    普通 Null 和显式永久缺失均保留 Null；NaN/Inf 不是 Null。fit 全空但当期
    有真实值时两个掩码均为 False，标准化值仍为 Null，可从 observed_fit 确认原因。
    """
    names = tuple(item.name for item in scaler.scales)
    data = _prepare(frame, names, scaler.id_columns)
    scaled = []
    masks = []
    for item in scaler.scales:
        name = item.name
        permanent = pl.col(name + _PERMANENT)
        masks.extend([(pl.col(name).is_null() & ~permanent).alias(name + _MISSING), permanent])
        # 用条件表达式令空切片/全空 fit 的 Null 保持原行数。
        if item.observed_fit:
            value = (pl.col(name) - item.center) / item.scale
        else:
            value = pl.col(name) * pl.lit(None, dtype=pl.Float64)
        scaled.append(value.alias(name))
    output = data.select(*scaler.id_columns, *scaled, *masks)
    if any(output.select((~pl.col(name).is_finite()).any() for name in names).row(0)):
        raise ValueError("transformed feature is non-finite")
    return output
