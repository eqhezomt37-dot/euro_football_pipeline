"""M3.09 早临四臂合同；只核已冻结数据，不拟合、不改线上双确认或仓位。"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from math import isfinite
from numbers import Integral, Real
from typing import Literal

import numpy as np

from v4.data.clock import DecisionContext, TimedRecord, planned_cutoff, utc_time
from v4.infrastructure.contracts import CandidateKey
from v4.infrastructure.fast_bootstrap import paired_cluster_bootstrap
from v4.legacy.m3_protocol import DEV_SEASONS, STRESS_SEASON

EL_ARMS = ("EL0", "EL1", "EL2", "EL3")
Purpose = Literal["dev", "stress"]
Origin = Literal["early_archive", "early_causal_rebuild", "live_real_t20"]
_BEIJING = timezone(timedelta(hours=8))


def _name(value: object) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip()


def _integer(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, (bool, np.bool_))


def _finite(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and isfinite(value)


@dataclass(frozen=True)
class MarketIdentity:
    """两钟共有的经济合约；不含任何时钟、出单状态、报价 ID 或分数。"""

    fixture_id: int
    market: str
    period: str
    direction: str
    target: str
    line_quarters: int | None
    line_required: bool = True

    def __post_init__(self) -> None:
        if not _integer(self.fixture_id) or not 0 < int(self.fixture_id) < 2**63:
            raise ValueError("fixture_id must be a positive signed Int64")
        if not all(_name(v) for v in (self.market, self.period, self.direction, self.target)):
            raise ValueError("market, period, direction and target must use canonical names")
        if (type(self.line_required) is not bool
                or (self.line_required and (not _integer(self.line_quarters)
                                            or not -(2**63) <= self.line_quarters < 2**63))
                or (not self.line_required and self.line_quarters is not None)):
            raise ValueError("quarter line required, unless roster explicitly declares a line-free market")
        object.__setattr__(self, "fixture_id", np.int64(self.fixture_id))

    def matches(self, key: CandidateKey) -> bool:
        return (isinstance(key, CandidateKey) and _integer(key.fixture_id)
                and (key.line_quarters is None or _integer(key.line_quarters))
                and (key.fixture_id, key.market, key.period, key.direction, key.target, key.line_quarters)
                == (self.fixture_id, self.market, self.period, self.direction, self.target, self.line_quarters))


@dataclass(frozen=True)
class Opportunity:
    """独立于四臂结果的目标底册；每钟保留决策时点、快照和赛程版本。"""

    opportunity_id: str
    season: str
    sales_day: date
    market: MarketIdentity
    early: DecisionContext
    live: DecisionContext
    score_scale_id: str

    def __post_init__(self) -> None:
        if not all(_name(v) for v in (self.opportunity_id, self.score_scale_id)):
            raise ValueError("opportunity and frozen common scale identities are required")
        if type(self.sales_day) is not date:
            raise ValueError("sales_day must be an explicit Beijing date")
        if (self.early.product, self.early.clock, self.live.product, self.live.clock) != (
            "big5_early", "early_1900", "big5_live", "live_t20"
        ):
            raise ValueError("Early and Live require distinct role-specific clocks")
        if (self.early.fixture_id != self.market.fixture_id
                or self.live.fixture_id != self.market.fixture_id
                or self.early.kickoff_at != self.live.kickoff_at
                or self.early.snapshot == self.live.snapshot):
            raise ValueError("paired clocks require the same fixture/kickoff and distinct frozen snapshots")
        earliest = planned_cutoff("early_1900", sales_day=self.sales_day) - timedelta(hours=7)
        # 19:00 是上限，不把实际 18:55 归档冻结改写为 19:00。
        if not earliest <= self.early.decision_at <= planned_cutoff("early_1900", sales_day=self.sales_day):
            raise ValueError("Early freeze is outside its Beijing sales day before the 19:00 anchor")
        if ((self.live.kickoff_at.astimezone(_BEIJING) - timedelta(hours=12)).date() != self.sales_day
                or self.live.decision_at != planned_cutoff("live_t20", kickoff_at=self.live.kickoff_at)
                or not self.early.decision_at < self.live.decision_at):
            raise ValueError("Live must be the same sales-day true T-20 after Early")


@dataclass(frozen=True)
class QuoteProof:
    """上游已核对的实盘 tick；TTL、两侧价格合规性仍由原报价合同负责。"""

    candidate: CandidateKey
    tick: TimedRecord
    origin: Literal["observed", "derived", "proxy"]


@dataclass(frozen=True)
class Prediction:
    opportunity_id: str
    season: str
    context: DecisionContext
    candidate: CandidateKey
    origin: Origin
    prediction_id: str
    scale_id: str
    score: float | None
    selected: bool | None  # False 是已评估未选；None 是未交正式决定。
    input_available_at: datetime | None  # 所有传递依赖的最晚有效时点。
    quote: QuoteProof | None
    output_available_at: datetime | None = None   # 归档 Early 必有实际可用时点。
    causal_rebuild_id: str | None = None  # 严格 Early 因果重建的独立证据，不冒充存档。


@dataclass(frozen=True)
class PairRow:
    opportunity: Opportunity
    early: Prediction | None
    live: Prediction | None
    el1_confirmed: bool | None
    el2_early_input: float | None
    el3_live_minus_early: float | None
    issues: tuple[str, ...]

    @property
    def comparable(self) -> bool:
        return not self.issues


@dataclass(frozen=True)
class EarlyLiveReport:
    purpose: Purpose
    pairs: tuple[PairRow, ...]
    early_extra: tuple[str, ...]
    live_extra: tuple[str, ...]
    status: Literal["OK", "HOLD"]

    @property
    def common(self) -> tuple[PairRow, ...]:
        return tuple(row for row in self.pairs if row.comparable)


def _validate(row: Prediction | None, opportunity: Opportunity, *, early: bool) -> str | None:
    if row is None:
        return "MISSING_RECEIPT"
    expected = opportunity.early if early else opportunity.live
    allowed = ("early_archive", "early_causal_rebuild") if early else ("live_real_t20",)
    if row.origin not in allowed or row.context != expected:
        return "WRONG_CLOCK_SNAPSHOT_OR_ORIGIN"
    if row.season != opportunity.season:
        return "SEASON_MISMATCH"
    key = row.candidate
    if (not opportunity.market.matches(key) or key.clock != expected.clock
            or utc_time(key.decision_at, "prediction key time") != expected.decision_at):
        return "CONTRACT_MISMATCH"
    if not _name(row.prediction_id) or not _name(row.scale_id) or not _finite(row.score):
        return "MISSING_OR_INVALID_PREDICTION"
    if row.selected is not None and type(row.selected) is not bool:
        return "INVALID_SELECTION_EVIDENCE"
    if row.input_available_at is None:
        return "MISSING_INPUT_TIME"
    input_at = utc_time(row.input_available_at, "prediction inputs")
    if input_at > expected.decision_at:
        return "FUTURE_INPUT"
    if row.quote is None:
        return "MISSING_QUOTE"
    tick = row.quote.tick
    allowed_grades = ("T1", "T2", "T3A") if row.origin == "early_causal_rebuild" else ("T1", "T2")
    if (row.quote.candidate != key or tick.fixture_id != key.fixture_id
            or tick.schedule_id != expected.schedule_id):
        return "QUOTE_CONTRACT_MISMATCH"
    if (row.quote.origin != "observed" or tick.evidence not in allowed_grades
            or tick.available_at > expected.decision_at):
        return "NON_REAL_OR_FUTURE_QUOTE"
    if tick.available_at > input_at:
        return "INCONSISTENT_INPUT_RECEIPT"
    if row.origin == "early_archive":
        if row.output_available_at is None:
            return "MISSING_EARLY_OUTPUT_TIME"
        output = utc_time(row.output_available_at, "archived Early output")
        if not expected.decision_at <= output <= opportunity.live.decision_at or row.causal_rebuild_id is not None:
            return "EARLY_OUTPUT_NOT_AVAILABLE_TO_LIVE"
    elif row.origin == "early_causal_rebuild":
        if not _name(row.causal_rebuild_id) or row.output_available_at is not None:
            return "UNPROVEN_CAUSAL_REBUILD"
    else:
        if row.causal_rebuild_id is not None:
            return "WRONG_CLOCK_SNAPSHOT_OR_ORIGIN"
        if row.output_available_at is not None:
            output = utc_time(row.output_available_at, "Live output")
            if not expected.decision_at <= output < expected.kickoff_at:
                return "LIVE_OUTPUT_OUTSIDE_DECISION_WINDOW"
    return None


def _index(rows: Sequence[Prediction], seasons: set[str]) -> dict[str, Prediction]:
    index = {}
    for row in rows:
        if not _name(row.opportunity_id) or row.opportunity_id in index or row.season not in seasons:
            raise ValueError("receipt identities must be unique and remain inside the declared season role")
        index[row.opportunity_id] = row
    return index


def prepare_early_live(
    roster: Sequence[Opportunity], early: Sequence[Prediction], live: Sequence[Prediction], *,
    early_confirmation_min: float, live_confirmation_min: float, purpose: Purpose = "dev",
) -> EarlyLiveReport:
    """EL0 保存独立基线；EL1 仅双边正式达线；EL2 传 Early 值；EL3 同尺相减。

    传入冻结门槛，不搜参。市场同一不表示报价记录、采样时点或快照同一。
    缺整行/证据不记为 False 或 0；错误不从另一时钟补齐。
    """
    if purpose not in ("dev", "stress") or not all(_finite(x) for x in (early_confirmation_min, live_confirmation_min)):
        raise ValueError("registered purpose and finite frozen thresholds required")
    seasons = set(DEV_SEASONS) if purpose == "dev" else {STRESS_SEASON}
    ids = {r.opportunity_id for r in roster}
    if (len(ids) != len(roster) or any(r.season not in seasons for r in roster)
            or len({(r.sales_day, r.market) for r in roster}) != len(roster)):
        raise ValueError("roster must contain unique contract identities inside the declared season role")
    early_idx, live_idx = _index(early, seasons), _index(live, seasons)
    rows = []
    for opportunity in roster:
        a, b = early_idx.get(opportunity.opportunity_id), live_idx.get(opportunity.opportunity_id)
        left_issue = _validate(a, opportunity, early=True)
        right_issue = _validate(b, opportunity, early=False)
        issues = [f"{role}:{issue}" for role, issue in (("early", left_issue), ("live", right_issue)) if issue]
        # EL0 不依赖另一边；证明不合格的输入不作独立基线保留。
        a, b = (None if left_issue else a), (None if right_issue else b)
        confirmed = early_input = delta = None
        if a is not None and b is not None:
            if a.prediction_id == b.prediction_id:
                issues.append("SHARED_PREDICTION_ID")
            if a.scale_id != opportunity.score_scale_id or b.scale_id != opportunity.score_scale_id:
                issues.append("SCORE_SCALE_MISMATCH")
            if not issues:
                early_input = float(a.score)
                delta = float(b.score) - early_input
                if not isfinite(delta):
                    raise ValueError("score difference must be finite")
                if a.selected is None or b.selected is None:
                    issues.append("MISSING_SELECTION_EVIDENCE")
                else:
                    confirmed = bool(a.selected and b.selected and a.score >= early_confirmation_min
                                     and b.score >= live_confirmation_min)
        rows.append(PairRow(opportunity, a, b, confirmed, early_input, delta, tuple(issues)))
    early_extra = tuple(sorted(early_idx.keys() - ids))
    live_extra = tuple(sorted(live_idx.keys() - ids))
    status = "OK" if rows and not (early_extra or live_extra or any(row.issues for row in rows)) else "HOLD"
    return EarlyLiveReport(purpose, tuple(rows), early_extra, live_extra, status)


@dataclass(frozen=True)
class PairedArmReport:
    status: Literal["OK", "HOLD"]
    common_count: int
    reasons: tuple[str, ...]
    versus_el0: Mapping[str, Mapping]


def compare_paired_arms(
    report: EarlyLiveReport, metrics: Mapping[str, Mapping[str, tuple[float, float] | None]], *,
    n_resamples: int = 2000, seed: int = 42,
) -> PairedArmReport:
    """四臂提交同一机会的分子/分母；同一销售日成簇，与 EL0 配对，不裁决晋级。"""
    if report.purpose != "dev":
        raise ValueError("2026-27 is stress-only, not Dev paired inference")
    if set(metrics) != set(EL_ARMS):
        raise ValueError("paired inference requires exactly EL0, EL1, EL2 and EL3")
    rows = report.common
    if report.status != "OK":
        return PairedArmReport("HOLD", len(rows), ("INCOMPLETE_CLOCK_PAIRING",), {})
    ids = tuple(r.opportunity.opportunity_id for r in rows)
    expected = set(ids)
    values = {}
    issues = []
    for arm in EL_ARMS:
        supplied = metrics[arm]
        if supplied.keys() - expected:
            issues.append(f"{arm}:EXTRA_METRIC")
        items = tuple(supplied.get(key) for key in ids)
        if any(x is None for x in items):
            issues.append(f"{arm}:MISSING_METRIC")
            continue
        if any(not isinstance(x, tuple) or len(x) != 2 or not all(_finite(v) for v in x)
               or x[1] < 0 or (x[1] == 0 and x[0] != 0) for x in items):
            raise ValueError("arm metric requires finite numerator and nonnegative denominator; 0/0 is explicit no action")
        values[arm] = np.asarray(items, dtype=np.float64)
        if not values[arm][:, 1].any():
            issues.append(f"{arm}:ZERO_DENOMINATOR")
    days = np.asarray([r.opportunity.sales_day.toordinal() for r in rows], dtype=np.int64)
    if np.unique(days).size < 2:
        issues.append("INSUFFICIENT_SALES_DAYS")
    if issues:
        return PairedArmReport("HOLD", len(rows), tuple(issues), {})
    comparisons = {}
    for arm in EL_ARMS[1:]:
        comparisons[arm] = paired_cluster_bootstrap(
            days,
            np.column_stack((values["EL0"][:, 0], values[arm][:, 0])),
            np.column_stack((values["EL0"][:, 1], values[arm][:, 1])),
            n_resamples=n_resamples, seed=seed, zero_denominator="report",
        )
        if comparisons[arm]["status"] != "OK":
            issues.append(f"{arm}:UNDEFINED_RESAMPLES")
    return PairedArmReport("HOLD" if issues else "OK", len(rows), tuple(issues), comparisons)
