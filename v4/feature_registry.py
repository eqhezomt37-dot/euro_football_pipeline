"""V4 轻量特征定义和逐依赖证据；不计算特征、不创建资产。"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import Enum
from math import isfinite
from numbers import Real
from typing import Mapping

from .clock import DecisionContext, utc_time


class FeatureStage(str, Enum):
    HISTORY = "history"
    SNAPSHOT = "snapshot"
    MODEL = "model"


class MissingPolicy(str, Enum):
    REJECT = "reject"
    ALLOW_NULL = "allow_null"


class LabelReadySource(str, Enum):
    """标签成熟时间的来源；历史代理不能冒充真实完赛或结算时间。"""

    ACTUAL_END_AT = "actual_end_at"
    OBSERVED_SETTLEMENT = "observed_settlement"
    KICKOFF_PLUS_150MIN_PROXY = "kickoff_plus_150min_proxy"


def _name(value: object) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip()


@dataclass(frozen=True)
class FeatureSpec:
    """引用唯一公式入口；sources 声明本列所有必要的原始事实依赖（含传递依赖）。"""

    name: str
    family: str
    sources: tuple[str, ...]
    stage: FeatureStage
    implementation: str
    version: str
    requires_available_at: bool = True
    missing: MissingPolicy = MissingPolicy.REJECT

    def __post_init__(self) -> None:
        if (not all(_name(x) for x in (self.name, self.implementation, self.version))
                or self.family not in {f"F{i:02d}" for i in range(1, 15)}):
            raise ValueError("invalid feature name, family, implementation or version")
        if (not isinstance(self.sources, tuple) or not self.sources
                or not all(_name(s) for s in self.sources)
                or len(set(self.sources)) != len(self.sources)):
            raise ValueError("declare each required feature source exactly once")
        if (not isinstance(self.stage, FeatureStage) or not isinstance(self.missing, MissingPolicy)
                or type(self.requires_available_at) is not bool):
            raise ValueError("invalid feature stage, missing policy or time requirement")


@dataclass(frozen=True)
class SourceEvidence:
    """一个源字段的冻结记录标识；available_at 不是赛程、执行或写缓存时间。"""

    source: str
    record_id: str
    available_at: datetime | None = None


@dataclass(frozen=True)
class FeatureValue:
    value: object
    evidence: tuple[SourceEvidence, ...] = ()


class FeatureRegistry:
    """轻量注册：同名定义不能覆盖；生产/研究启用状态仍由配方独立决定。"""

    def __init__(self) -> None:
        self._specs: dict[str, FeatureSpec] = {}

    def register(self, spec: FeatureSpec) -> None:
        if spec.name in self._specs:
            raise ValueError(f"duplicate feature registration: {spec.name}")
        self._specs[spec.name] = spec

    def validate(self, names: tuple[str, ...], values: Mapping[str, FeatureValue],
                 context: DecisionContext) -> tuple[object, ...]:
        """输出配方顺序；未知来源/晚到值不允许伪装成 0 或普通缺失。"""
        if not names or len(set(names)) != len(names) or any(n not in self._specs for n in names):
            raise ValueError("feature set must contain unique registered names")
        if set(values) != set(names):
            raise ValueError("feature payload must match the registered set; missing values must be explicit")

        result = []
        for name in names:
            spec = self._specs[name]
            value = values[name]
            if value.value is None and spec.missing is MissingPolicy.REJECT:
                raise ValueError(f"{name}: missing value not permitted")
            # ALLOW_NULL 允许来源中已证实的空值；没有来源的缺项不是已知空值。
            if value.value is not None and not isinstance(value.value, (Real, Decimal, str)):
                raise ValueError(f"{name}: feature must be a scalar or an explicit null")
            if ((isinstance(value.value, Real) and not isfinite(value.value))
                    or (isinstance(value.value, Decimal) and not value.value.is_finite())):
                raise ValueError(f"{name}: non-finite value is not an explicit null")

            source_ids = [proof.source for proof in value.evidence]
            if len(source_ids) != len(spec.sources) or set(source_ids) != set(spec.sources):
                raise ValueError(f"{name}: missing, duplicate or unexpected source evidence")
            for proof in value.evidence:
                if not _name(proof.record_id):
                    raise ValueError(f"{name}: missing source record identity")
                if proof.available_at is None:
                    if spec.requires_available_at:
                        raise ValueError(f"{name}: missing available_at evidence")
                elif utc_time(proof.available_at, "available_at") > context.decision_at:
                    raise ValueError(f"{name}: source available after decision")
            result.append(value.value)
        return tuple(result)
