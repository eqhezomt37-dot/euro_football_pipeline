"""V4 单场候选的无状态样本、结算目标及权重合同；不拟合模型。"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite
from numbers import Integral
from pathlib import Path
import re
import sys
from typing import Mapping, Sequence

from matchdata.clock import DecisionContext, guard_research_season, fixture_int64, history_ready_at, label_before_cutoff, utc_time
from infrastructure.contracts import CandidateKey, DEV
from matchdata.features.feature_registry import FeatureRegistry, FeatureValue, LabelReadySource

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


@dataclass(frozen=True)
class JCLeg:
    """JC 一腿的权威赛果、赔率与标签成熟凭证。"""

    fixture_id: int
    result: str
    odds: float
    label_ready: datetime
    label_ready_source: LabelReadySource
    season: str | None = None
    kickoff_at: datetime | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "fixture_id", fixture_int64(self.fixture_id))


@dataclass(frozen=True)
class JCTicketSample:
    """JC 整票目标：两腿全中才按组合赔率派彩。"""

    ticket_id: str
    legs: tuple[JCLeg, JCLeg]

    @property
    def ticket_label_ready(self) -> datetime:
        # 保留原始标签到达时间；训练准入还须逐腿核验开球 + 150 分钟。
        return max(utc_time(leg.label_ready, "leg label_ready") for leg in self.legs)

    @property
    def label_ready_source(self) -> LabelReadySource:
        # 整票成熟证据须覆盖最晚一腿；来源枚举不表示具体结束时间的大小。
        latest = self.ticket_label_ready
        sources = {leg.label_ready_source for leg in self.legs
                   if utc_time(leg.label_ready, "leg label_ready") == latest}
        if LabelReadySource.UNKNOWN in sources:
            return LabelReadySource.UNKNOWN
        if LabelReadySource.EXPLICIT_END_TS in sources:
            return LabelReadySource.EXPLICIT_END_TS
        return LabelReadySource.FLOOR_150MIN_PROXY

    @property
    def target(self) -> str:
        return "won" if all(leg.result == "won" for leg in self.legs) else "lost"

    @property
    def pnl_u(self) -> float:
        if self.target == "lost":
            return -1.0
        return self.legs[0].odds * self.legs[1].odds - 1.0


@dataclass(frozen=True)
class ZCRollover:
    """决策时已知的上一期奖池；以来源期成熟时间证明因果可见性。"""

    source_issue_id: str
    source_sale_end_utc: datetime
    known_at: datetime
    value: float


@dataclass(frozen=True)
class ZCMatchSample:
    fixture_id: int
    result: str  # 官方 90 分钟赛果：3/1/0
    label_ready: datetime
    label_ready_source: LabelReadySource
    season: str | None = None
    kickoff_at: datetime | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "fixture_id", fixture_int64(self.fixture_id))


@dataclass(frozen=True)
class ZCIssueSample:
    """ZC 一整期 14 场；本期结果与决策特征分开保存。"""

    issue_id: str
    sale_end_utc: datetime
    decision_at: datetime
    matches: tuple[ZCMatchSample, ...]
    features: Mapping[str, object]
    rollover: ZCRollover | None = None

    @property
    def issue_label_ready(self) -> datetime:
        return max(utc_time(match.label_ready, "match label_ready") for match in self.matches)


def zc_results_asof(current: ZCIssueSample, history: Sequence[ZCIssueSample]
                    ) -> dict[str, tuple[str, ...]]:
    """将整期历史赛果投影为决策特征；本期、未截售和未成熟的整期永不进入。"""
    cutoff = utc_time(current.decision_at, "decision_at")
    if cutoff > utc_time(current.sale_end_utc, "sale_end_utc") - timedelta(hours=3):
        raise ValueError("ZC decision must be no later than sale end minus 3 hours")
    past = {}
    for issue in history:
        if issue.issue_id == current.issue_id or utc_time(issue.sale_end_utc) >= cutoff:
            continue
        if (len(issue.matches) != 14 or len({m.fixture_id for m in issue.matches}) != 14):
            raise ValueError("past ZC issue requires 14 distinct matches")
        if (any(not isinstance(m.label_ready_source, LabelReadySource)
                or m.label_ready_source is LabelReadySource.UNKNOWN for m in issue.matches)
                or issue.issue_label_ready >= cutoff):
            continue
        values = tuple(m.result for m in issue.matches)
        if issue.issue_id in past or any(v not in {"3", "1", "0"} for v in values):
            raise ValueError("duplicate or invalid past ZC issue results")
        past[issue.issue_id] = values
    return dict(sorted(past.items()))


def _valid_fixture_id(value: object) -> bool:
    return (not isinstance(value, bool) and isinstance(value, Integral)
            and 0 < value < 2**63)


def _valid_ready(ready: datetime, source: LabelReadySource, cutoff: datetime) -> None:
    ready_utc = utc_time(ready, "label_ready")
    if not isinstance(source, LabelReadySource) or source is LabelReadySource.UNKNOWN:
        raise ValueError("unknown label maturity source cannot enter training")
    if source is LabelReadySource.FLOOR_150MIN_PROXY:
        raise ValueError("floor proxy is not actual label maturity evidence for training")
    if ready_utc >= cutoff:
        raise ValueError("label maturity must be strictly before train cutoff")


def prepare_jc_fold(train: Sequence[JCTicketSample], validation: Sequence[JCTicketSample], *,
                    train_cutoff_utc: datetime, validation_role: str = "evaluate") -> tuple[tuple[JCTicketSample, ...], tuple[JCTicketSample, ...]]:
    """校验 JC 整票成熟度与所有腿的跨折隔离；保留票级收益。"""
    if not train or not validation:
        raise ValueError("both train and validation require evidence")
    cutoff = utc_time(train_cutoff_utc, "train_cutoff_utc")
    train_ids = {leg.fixture_id for ticket in train for leg in ticket.legs}
    validation_ids = {leg.fixture_id for ticket in validation for leg in ticket.legs}
    if train_ids & validation_ids:
        raise ValueError("same JC fixture appears in train and validation")
    for rows, role in ((train, "train"), (validation, validation_role)):
        for ticket in rows:
            for leg in ticket.legs:
                # 老票没有开球元数据时，成熟日仅作保守上界，不当成实际开球证明。
                guard_research_season(role=role, season=leg.season,
                                      fixture_at=leg.kickoff_at or leg.label_ready)
    for ticket in (*train, *validation):
        if (not isinstance(ticket.ticket_id, str) or not ticket.ticket_id.strip()
                or len(ticket.legs) != 2):
            raise ValueError("JC ticket requires an identity and exactly two legs")
        if ticket.legs[0].fixture_id == ticket.legs[1].fixture_id:
            raise ValueError("JC ticket legs must refer to distinct fixtures")
        for leg in ticket.legs:
            if (not _valid_fixture_id(leg.fixture_id) or leg.result not in {"won", "lost"}
                    or isinstance(leg.odds, bool) or not isinstance(leg.odds, (int, float))
                    or not isfinite(leg.odds) or leg.odds <= 1):
                raise ValueError("invalid JC leg identity, result or odds")
    for ticket in train:
        for leg in ticket.legs:
            # 到期是下限，不是到达凭证：必须有真实标签，并保留其原始来源。
            if leg.kickoff_at is None:
                raise ValueError("JC training requires kickoff_at for the 150-minute floor")
            if utc_time(leg.label_ready) < utc_time(leg.kickoff_at):
                raise ValueError("JC label maturity cannot precede kickoff")
            _valid_ready(history_ready_at(leg.kickoff_at, leg.label_ready), leg.label_ready_source, cutoff)
    return tuple(train), tuple(validation)


_ZC_FORBIDDEN_FEATURES = frozenset({
    "rollover_pool", "jackpot_after_issue", "pool_after_issue", "current_issue_rollover",
    "future_rollover", "future_jackpot",
})


def _has_rollover_field(value: object) -> bool:
    """递归拦截任何层级的本期或未来奖池字段，避免藏入复合特征。"""
    if isinstance(value, Mapping):
        for name, item in value.items():
            key = str(name).casefold().replace("-", "_").replace(" ", "_")
            if (key in _ZC_FORBIDDEN_FEATURES or "rollover" in key or "jackpot" in key
                    or ("pool" in key and any(flag in key for flag in ("after", "current", "future")))):
                return True
            if _has_rollover_field(item):
                return True
    elif isinstance(value, (tuple, list)):
        return any(_has_rollover_field(item) for item in value)
    return False


def prepare_zc_fold(train: Sequence[ZCIssueSample], validation: Sequence[ZCIssueSample], *,
                    train_cutoff_utc: datetime, validation_role: str = "evaluate") -> tuple[tuple[ZCIssueSample, ...], tuple[ZCIssueSample, ...]]:
    """校验 ZC 整期样本、截售前三小时与上一期滚存的因果可见性。"""
    if not train or not validation:
        raise ValueError("both train and validation require evidence")
    cutoff = utc_time(train_cutoff_utc, "train_cutoff_utc")
    if {row.issue_id for row in train} & {row.issue_id for row in validation}:
        raise ValueError("same ZC issue appears in train and validation")
    train_ids = {match.fixture_id for issue in train for match in issue.matches}
    validation_ids = {match.fixture_id for issue in validation for match in issue.matches}
    if train_ids & validation_ids:
        raise ValueError("same ZC fixture appears in train and validation")
    for rows, role in ((train, "train"), (validation, validation_role)):
        for issue in rows:
            guard_research_season(role=role, fixture_at=issue.sale_end_utc)
            for match in issue.matches:
                guard_research_season(role=role, season=match.season,
                                      fixture_at=match.kickoff_at or match.label_ready)
    for issue in (*train, *validation):
        sale_end = utc_time(issue.sale_end_utc, "sale_end_utc")
        decision = utc_time(issue.decision_at, "decision_at")
        if decision > sale_end - timedelta(hours=3):
            raise ValueError("ZC decision must be no later than sale end minus 3 hours")
        if len(issue.matches) != 14:
            raise ValueError("ZC issue requires exactly 14 matches")
        ids = [match.fixture_id for match in issue.matches]
        if any(not _valid_fixture_id(fixture_id) for fixture_id in ids) or len(set(ids)) != 14:
            raise ValueError("ZC issue requires 14 distinct positive Int64 fixture IDs")
        if any(match.result not in {"3", "1", "0"} for match in issue.matches):
            raise ValueError("ZC labels must be official 90-minute 3/1/0 results")
        if _has_rollover_field(issue.features):
            raise ValueError("current or future rollover fields cannot be ZC features")
        if issue.rollover is not None:
            known_at = utc_time(issue.rollover.known_at, "rollover known_at")
            source_sale_end = utc_time(issue.rollover.source_sale_end_utc, "rollover source sale end")
            if (issue.rollover.source_issue_id == issue.issue_id or source_sale_end >= decision
                    or not source_sale_end <= known_at <= decision or isinstance(issue.rollover.value, bool)
                    or not isinstance(issue.rollover.value, (int, float))
                    or not isfinite(issue.rollover.value)
                    or issue.rollover.value < 0):
                raise ValueError("ZC rollover must come from a previous issue known by decision_at")
        if issue in train:
            # 未来期即便声称已出赛果，也不能按它自报的成熟时间倒灌进历史。
            if decision >= cutoff or sale_end >= cutoff:
                raise ValueError("ZC decision and sale end must be strictly before train cutoff")
            for match in issue.matches:
                _valid_ready(match.label_ready, match.label_ready_source, cutoff)
    return tuple(train), tuple(validation)


def prepare_fold(train: Sequence[Sample], validation: Sequence[Sample], *,
                 recipe: SampleRecipe, registry: FeatureRegistry, validation_role: str = "evaluate"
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

            role = "train" if fitting else validation_role
            guard_research_season(role=role, season=row.season, fixture_at=ctx.kickoff_at)
            year = re.fullmatch(r"([0-9]{4})-([0-9]{2})", row.season) if isinstance(row.season, str) else None
            if role != "read_only_stress" and (not year or (not fitting and row.season not in _DEV)):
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
