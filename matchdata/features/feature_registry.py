"""V4 轻量特征定义和逐依赖证据；不计算特征、不创建资产。"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import Enum
from math import isfinite
from numbers import Real
from typing import Mapping

from matchdata.clock import DecisionContext, utc_time


class FeatureStage(str, Enum):
    HISTORY = "history"
    SNAPSHOT = "snapshot"
    MODEL = "model"


class MissingPolicy(str, Enum):
    REJECT = "reject"
    ALLOW_NULL = "allow_null"


class LabelReadySource(str, Enum):
    """标签成熟时间的来源；历史代理不能冒充真实完赛或结算时间。"""

    EXPLICIT_END_TS = "explicit_end_ts"
    FLOOR_150MIN_PROXY = "floor_150min_proxy"
    UNKNOWN = "unknown"


class FeatureValueStatus(str, Enum):
    """逐列区分有值、允许的真实空值及缺失来源证据。"""

    VALID = "valid"
    MISSING_VALUE = "missing_value"
    MISSING_PROVENANCE = "missing_provenance"
    MISSING_AVAILABLE_AT = "missing_available_at"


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


@dataclass(frozen=True)
class FeatureAudit:
    """验证结果及可供报告汇总的逐列证据状态。"""

    values: tuple[object, ...]
    statuses: Mapping[str, FeatureValueStatus]
    counts: Mapping[FeatureValueStatus, int]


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
        """输出配方顺序；缺少可用来源证据时拒绝进入下游。"""
        audit = self.audit(names, values, context)
        for name, status in audit.statuses.items():
            spec = self._specs[name]
            if status is FeatureValueStatus.MISSING_PROVENANCE:
                raise ValueError(f"{name}: missing, duplicate or unexpected source evidence")
            if status is FeatureValueStatus.MISSING_AVAILABLE_AT:
                raise ValueError(f"{name}: missing available_at evidence")
            if status is FeatureValueStatus.MISSING_VALUE and spec.missing is MissingPolicy.REJECT:
                raise ValueError(f"{name}: missing value not permitted")
        return audit.values

    def audit(self, names: tuple[str, ...], values: Mapping[str, FeatureValue],
              context: DecisionContext) -> FeatureAudit:
        """返回列状态与计数；缺证据单独标记，且不能通过正式 validate。"""
        if not names or len(set(names)) != len(names) or any(n not in self._specs for n in names):
            raise ValueError("feature set must contain unique registered names")
        if set(values) != set(names):
            raise ValueError("feature payload must match the registered set; missing values must be explicit")

        result = []
        statuses: dict[str, FeatureValueStatus] = {}
        for name in names:
            spec = self._specs[name]
            value = values[name]
            if value.value is not None and not isinstance(value.value, (Real, Decimal, str)):
                raise ValueError(f"{name}: feature must be a scalar or an explicit null")
            if ((isinstance(value.value, Real) and not isfinite(value.value))
                    or (isinstance(value.value, Decimal) and not value.value.is_finite())):
                raise ValueError(f"{name}: non-finite value is not an explicit null")

            source_ids = [proof.source for proof in value.evidence]
            if (len(source_ids) != len(spec.sources) or set(source_ids) != set(spec.sources)
                    or any(not _name(proof.record_id) for proof in value.evidence)):
                statuses[name] = FeatureValueStatus.MISSING_PROVENANCE
                result.append(value.value)
                continue
            if (spec.requires_available_at
                    and any(proof.available_at is None for proof in value.evidence)):
                statuses[name] = FeatureValueStatus.MISSING_AVAILABLE_AT
                result.append(value.value)
                continue
            for proof in value.evidence:
                if proof.available_at is not None and utc_time(proof.available_at, "available_at") > context.decision_at:
                    raise ValueError(f"{name}: source available after decision")
            result.append(value.value)
            # 只有完整来源记录（以及配置要求的可用时点）证明了空值，才是普通 missing value。
            statuses[name] = (FeatureValueStatus.MISSING_VALUE if value.value is None
                              else FeatureValueStatus.VALID)
        counts = Counter(statuses.values())
        return FeatureAudit(tuple(result), statuses,
                            {status: counts.get(status, 0) for status in FeatureValueStatus})
