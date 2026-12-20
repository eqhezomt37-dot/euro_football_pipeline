"""V4 单场候选的无状态样本、结算目标及权重合同；不拟合模型。"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from numbers import Integral
from pathlib import Path
import re
import sys
from typing import Mapping, Sequence

from .clock import DecisionContext, history_ready_at, label_before_cutoff, utc_time
from .contracts import CandidateKey, DEV, REFERENCE
from .feature_registry import FeatureRegistry, FeatureValue, LabelReadySource

# 沿用现役结算状态；不重算盘口、赛事统计、真实赔率或票面收益。
_CODE_ROOT = str(Path(__file__).resolve().parents[1] / "code")
if _CODE_ROOT not in sys.path:
    sys.path.insert(0, _CODE_ROOT)

from core.settlement import SCORE_UNIT  # noqa: E402


# 冻结顺序从现役 unit 推导，半赢/半输不合并；模型目标不是结算事实。
FIVE_STATES = ("FW", "HW", "P", "HL", "FL")
_SETTLEMENT_TARGET = dict(zip(sorted(SCORE_UNIT, key=SCORE_UNIT.__getitem__, reverse=True),
                              FIVE_STATES, strict=True))
_DEV = ("2022-23", *DEV)


def five_state_target(settlement: str) -> str:
    try:
        return _SETTLEMENT_TARGET[settlement]
    except (KeyError, TypeError) as exc:
        raise ValueError("five-state target requires an authoritative settled outcome") from exc


@dataclass(frozen=True)
class SampleWindow:
    train_from: datetime
    train_cutoff: datetime
    validation_until: datetime
    report_cutoff: datetime

    def __post_init__(self) -> None:
        for name in ("train_from", "train_cutoff", "validation_until", "report_cutoff"):
            object.__setattr__(self, name, utc_time(getattr(self, name), name))
        if not self.train_from < self.train_cutoff < self.validation_until <= self.report_cutoff:
            raise ValueError("invalid chronological train/validation/report bounds")


@dataclass(frozen=True)
class WeightRecipe:
    """基线等权；可显式启用按决策年龄半衰减或按场归一，不指定正式参数。"""

    half_life_days: float | None = None
    balance_fixtures: bool = False

    def __post_init__(self) -> None:
        if self.half_life_days is not None and (
            isinstance(self.half_life_days, bool) or not isinstance(self.half_life_days, (int, float))
            or not isfinite(self.half_life_days) or self.half_life_days <= 0
        ):
            raise ValueError("half_life_days must be finite and positive")
        if type(self.balance_fixtures) is not bool:
            raise ValueError("balance_fixtures must be boolean")


@dataclass(frozen=True)
class SampleRecipe:
    """产品各自指定时钟、特征及窗口；本骨架只实现单场结算型目标。"""

    product: str
    clock: str
    features: tuple[str, ...]
    window: SampleWindow
    weights: WeightRecipe = WeightRecipe()


@dataclass(frozen=True)
class Sample:
    key: CandidateKey
    context: DecisionContext
    season: str
    features: Mapping[str, FeatureValue]
    settlement: str
    label_ready: datetime
    label_ready_source: LabelReadySource
    label_source: str


@dataclass(frozen=True)
class PreparedSample:
    sample: Sample
    features: tuple[object, ...]
    target: str
    weight: float | None  # 验证集没有训练权重


def prepare_fold(train: Sequence[Sample], validation: Sequence[Sample], *,
                 recipe: SampleRecipe, registry: FeatureRegistry
                 ) -> tuple[tuple[PreparedSample, ...], tuple[PreparedSample, ...]]:
    """先核准整折再算权重；不把非法样本按低权重留在训练中。

    调用方从已经过时钟/报价资格校验的输入与权威结算构造行；
    本层验证声明的身份与时点，不认证源库、牌照或资产内容。
    """
    if not train or not validation:
        raise ValueError("both train and validation require evidence")
    # 用已归一的主场次，而非报价、方向、玩法或变更后的 kickoff 防止同场穿折。
    train_ids = {row.context.fixture_id for row in train}
    if train_ids & {row.context.fixture_id for row in validation}:
        raise ValueError("same canonical fixture appears in train and validation")

    window = recipe.window
    prepared: list[tuple[PreparedSample, ...]] = []
    for rows, fitting in ((train, True), (validation, False)):
        seen = set()
        partition = []
        for row in rows:
            ctx, key = row.context, row.key
            if (ctx.product, ctx.clock) != (recipe.product, recipe.clock):
                raise ValueError("sample product or clock does not match recipe")
            if (isinstance(key.fixture_id, bool) or not isinstance(key.fixture_id, Integral)
                    or (key.fixture_id, key.clock, utc_time(key.decision_at, "candidate decision_at"))
                    != (ctx.fixture_id, ctx.clock, ctx.decision_at)):
                raise ValueError("candidate key does not match its frozen context")
            ticks = key.line_quarters
            if (any(not isinstance(x, str) or not x or x != x.strip()
                    for x in (key.market, key.period, key.direction, key.target))
                    or (ticks is not None and (isinstance(ticks, bool) or not isinstance(ticks, Integral)
                                               or not -(2**63) <= ticks < 2**63))):
                raise ValueError("noncanonical candidate contract identity")
            # 显式用 Context 的 UTC 时轴防止夏令时回拨的不同表示绕过去重。
            identity = (ctx.fixture_id, ctx.clock, ctx.decision_at, key.market, key.period,
                        key.direction, key.target, ticks)
            if identity in seen:
                raise ValueError("duplicate canonical sample key")
            seen.add(identity)

            if row.season == REFERENCE:
                raise ValueError("26/27 is stress-only, not a tuning fold")
            year = re.fullmatch(r"([0-9]{4})-([0-9]{2})", row.season) if isinstance(row.season, str) else None
            if (not year or (int(year[1]) + 1) % 100 != int(year[2])
                    or int(year[1]) > int(_DEV[-1][:4]) or (not fitting and row.season not in _DEV)):
                raise ValueError("invalid season or outside the admitted Dev validation seasons")

            if fitting:
                if not window.train_from <= ctx.decision_at < window.train_cutoff:
                    raise ValueError("training decision outside the registered window")
                cutoff = window.train_cutoff
            else:
                if not window.train_cutoff <= ctx.decision_at < window.validation_until:
                    raise ValueError("validation decision outside the registered window")
                cutoff = window.report_cutoff
            ready = utc_time(row.label_ready, "label_ready")
            if (not isinstance(row.label_ready_source, LabelReadySource)
                    or not isinstance(row.label_source, str) or not row.label_source.strip()
                    or row.label_ready_source is LabelReadySource.UNKNOWN
                    or ready < ctx.kickoff_at
                    or not label_before_cutoff(ready, cutoff)):
                raise ValueError("label has no valid maturity evidence strictly before its cutoff")
            if (row.label_ready_source is LabelReadySource.FLOOR_150MIN_PROXY
                    and ready != history_ready_at(ctx.kickoff_at)):
                raise ValueError("floor proxy label maturity must equal kickoff plus 150 minutes")
            if (row.label_ready_source is LabelReadySource.EXPLICIT_END_TS
                    and ready < history_ready_at(ctx.kickoff_at)):
                raise ValueError("explicit label maturity cannot precede the kickoff plus 150-minute floor")

            target = five_state_target(row.settlement)
            features = registry.validate(recipe.features, row.features, ctx)
            partition.append(PreparedSample(row, features, target, None))
        prepared.append(tuple(partition))

    counts = Counter(row.context.fixture_id for row in train)
    weighted = []
    for row in prepared[0]:
        ctx = row.sample.context
        weight = 1.0
        if recipe.weights.half_life_days is not None:
            age_days = (window.train_cutoff - ctx.decision_at).total_seconds() / 86400
            weight = 2.0 ** (-age_days / recipe.weights.half_life_days)
        if recipe.weights.balance_fixtures:
            weight /= counts[ctx.fixture_id]
        if not isfinite(weight) or weight <= 0:
            raise ValueError("decay produced an invalid training weight")
        weighted.append(PreparedSample(row.sample, row.features, row.target, weight))
    return tuple(weighted), prepared[1]
