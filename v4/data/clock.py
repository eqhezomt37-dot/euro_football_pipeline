"""V4 三时钟的纯合同；不读取生产库，不把计划或回放当成真实时点证明。"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import re
from numbers import Integral

import numpy as np
from typing import Iterable

from v4.infrastructure.contracts import _PRODUCT_CLOCK, assert_asof

# 北京销售时钟固定 UTC+08:00；计算当前 V4 时段不依赖机器本地时区。
_BEIJING = timezone(timedelta(hours=8))
_EVIDENCE_BY_USE = {
    "production": frozenset(("T1",)),
    "historical": frozenset(("T1", "T2", "T3A")),
    "proxy": frozenset(("T1", "T2", "T3A", "T3B")),
}


def utc_time(value: datetime, name: str = "timestamp") -> datetime:
    """仅接受明确带时区的时刻，不用当地时区、开球或当前时间补缺。"""
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be a timezone-aware datetime")
    return value.astimezone(timezone.utc)


def _identity(value: str, name: str) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be a canonical non-empty string")


def fixture_int64(value: int) -> np.int64:
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 < value < 2**63:
        raise ValueError("fixture_id must be a positive Int64")
    return np.int64(value)


# 比赛日按 UTC 判断；赛季标签与比赛日独立触发，不能用旧季标签洗掉新日期。
STRESS_START = date(2026, 7, 1)
_RESEARCH_ROLES = frozenset({"train", "fit", "calibrate", "tune", "evaluate",
                             "select_params", "promote", "read_only_stress"})


def validate_research_role(role: str) -> None:
    if not isinstance(role, str) or role not in _RESEARCH_ROLES:
        raise ValueError(f"unknown research role: {role!r}")


def guard_research_season(*, role: str, season: str | None = None,
                          fixture_at: datetime | date | None = None) -> None:
    """公开研究入口。暴露样本只能只读；输入无时区或无身份不作过去样本。"""
    validate_research_role(role)
    if season is None and fixture_at is None:
        raise ValueError("research requires season or fixture date evidence")
    exposed = False
    if season is not None:
        match = re.fullmatch(r"([0-9]{2}|[0-9]{4})[-/]([0-9]{2}|[0-9]{4})", season) if isinstance(season, str) else None
        if not match:
            raise ValueError(f"invalid season: {season!r}")
        start, end = match.groups()
        year = int(start) + (2000 if len(start) == 2 else 0)
        if int(end) != ((year + 1) % 100 if len(end) == 2 else year + 1):
            raise ValueError(f"invalid consecutive season: {season!r}")
        exposed = year >= 2026
    if fixture_at is not None:
        if not isinstance(fixture_at, date):
            raise ValueError("fixture_at must be a date or timezone-aware datetime")
        day = utc_time(fixture_at, "fixture_at").date() if isinstance(fixture_at, datetime) else fixture_at
        exposed = exposed or day >= STRESS_START
    if exposed and role != "read_only_stress":
        raise ValueError("26/27 exposed season (2026-27 onward) is stress-only: use read_only_stress")


def planned_cutoff(clock: str, *, sales_day: date | None = None,
                   kickoff_at: datetime | None = None, sale_end_at: datetime | None = None) -> datetime:
    """计划锚点只依赖明确的销售日、冻结开球或官方截售时间；不是历史实际输入回执。"""
    if clock == "early_1900":
        if not isinstance(sales_day, date) or isinstance(sales_day, datetime):
            raise ValueError("early_1900 requires an explicit Beijing sales_day")
        return utc_time(datetime.combine(sales_day, time(19), _BEIJING))
    if clock == "live_t20":
        return utc_time(kickoff_at, "kickoff_at") - timedelta(minutes=20)
    if clock == "sale_end_minus_180m":
        return utc_time(sale_end_at, "sale_end_at") - timedelta(minutes=180)
    raise ValueError(f"unknown decision clock: {clock!r}")


def _known_times(source_at: datetime, available_at: datetime) -> tuple[datetime, datetime]:
    source = utc_time(source_at, "source_at")
    available = utc_time(available_at, "available_at")
    if available < source:
        raise ValueError("available_at cannot precede source_at")
    return source, available


@dataclass(frozen=True)
class ScheduleVersion:
    fixture_id: int
    schedule_id: str
    kickoff_at: datetime | None  # 已知取消用显式空值；不能回退至旧开球。
    source_at: datetime
    available_at: datetime

    def __post_init__(self) -> None:
        _identity(self.schedule_id, "schedule_id")
        source, available = _known_times(self.source_at, self.available_at)
        object.__setattr__(self, "fixture_id", fixture_int64(self.fixture_id))
        object.__setattr__(self, "source_at", source)
        object.__setattr__(self, "available_at", available)
        if self.kickoff_at is not None:
            object.__setattr__(self, "kickoff_at", utc_time(self.kickoff_at, "kickoff_at"))


def schedule_asof(versions: Iterable[ScheduleVersion], *, fixture_id: int,
                  decision_at: datetime) -> ScheduleVersion:
    """选截止前已获知的最新赛程，不因事后改期或重复采回旧版本重写历史。"""
    cutoff = utc_time(decision_at, "decision_at")
    fixture_id = fixture_int64(fixture_id)
    eligible = [row for row in versions if row.fixture_id == fixture_id and row.available_at <= cutoff]
    if not eligible:
        raise ValueError("no schedule version available by decision_at")
    newest = max(row.source_at for row in eligible)
    revisions = [row for row in eligible if row.source_at == newest]
    if len({(row.schedule_id, row.kickoff_at) for row in revisions}) != 1:
        raise ValueError("conflicting schedule revisions at the same source time")
    return min(revisions, key=lambda row: row.available_at)


@dataclass(frozen=True)
class DecisionContext:
    product: str
    clock: str
    fixture_id: int
    decision_at: datetime
    snapshot: str
    schedule: ScheduleVersion

    def __post_init__(self) -> None:
        _identity(self.product, "product")
        if _PRODUCT_CLOCK.get(self.product) != self.clock or self.clock not in _PRODUCT_CLOCK.values():
            raise ValueError("unknown or mismatched product clock")
        _identity(self.snapshot, "snapshot")
        fixture_id = fixture_int64(self.fixture_id)
        decision_at = utc_time(self.decision_at, "decision_at")
        if (not isinstance(self.schedule, ScheduleVersion) or self.schedule.fixture_id != fixture_id
                or self.schedule.kickoff_at is None):
            raise ValueError("decision requires its own active schedule version")
        assert_asof(available_at=self.schedule.available_at, decision_at=decision_at,
                    kickoff_at=self.schedule.kickoff_at)
        # 迟跑只记在 DecisionRun.executed_at；不能用执行时间改写冻结赛程的 T-20。
        if self.clock == "live_t20" and decision_at > planned_cutoff(self.clock, kickoff_at=self.schedule.kickoff_at):
            raise ValueError("decision_at exceeds frozen schedule's true T-20; record execution in DecisionRun")
        object.__setattr__(self, "fixture_id", fixture_id)
        object.__setattr__(self, "decision_at", decision_at)

    @property
    def kickoff_at(self) -> datetime:
        return self.schedule.kickoff_at

    @property
    def schedule_id(self) -> str:
        return self.schedule.schedule_id


@dataclass(frozen=True)
class DecisionRun:
    """运行/发布时间只是收据，不进入输入过滤；提前准备不算执行决策。"""

    context: DecisionContext
    executed_at: datetime
    published_at: datetime | None = None

    def __post_init__(self) -> None:
        executed = utc_time(self.executed_at, "executed_at")
        published = utc_time(self.published_at, "published_at") if self.published_at is not None else None
        if executed < self.context.decision_at or (published is not None and published < executed):
            raise ValueError("execution and publication cannot precede their inputs")
        object.__setattr__(self, "executed_at", executed)
        object.__setattr__(self, "published_at", published)


@dataclass(frozen=True)
class TimedRecord:
    """不从时间戳推断证据等级；来源提供等级与完整庄家/市场/盘口键。"""

    fixture_id: int
    schedule_id: str
    key: str
    source_at: datetime
    available_at: datetime
    evidence: str
    value: object
    collected_at: datetime | None = None

    def __post_init__(self) -> None:
        _identity(self.key, "key")
        _identity(self.schedule_id, "schedule_id")
        source, available = _known_times(self.source_at, self.available_at)
        if self.evidence not in _EVIDENCE_BY_USE["proxy"] and self.evidence != "T4":
            raise ValueError("invalid clock evidence grade")
        # 实际采集不等于进入决策可用视图；生产级凭据必须两者都明确。
        if self.collected_at is not None:
            collected = utc_time(self.collected_at, "collected_at")
            if not source <= collected <= available:
                raise ValueError("collected_at must lie between source_at and available_at")
            object.__setattr__(self, "collected_at", collected)
        elif self.evidence == "T1":
            raise ValueError("T1 requires explicit collected_at")
        object.__setattr__(self, "fixture_id", fixture_int64(self.fixture_id))
        object.__setattr__(self, "source_at", source)
        object.__setattr__(self, "available_at", available)


def latest_asof(context: DecisionContext, rows: Iterable[TimedRecord], *,
                use: str = "production") -> dict[str, TimedRecord]:
    """先截断原始记录再按同键选择最新；空键不从其他市场、未来或旧赛程补值。"""
    if use not in _EVIDENCE_BY_USE:
        raise ValueError(f"unknown clock evidence use: {use!r}")
    eligible = [row for row in rows if row.fixture_id == context.fixture_id
                and row.schedule_id == context.schedule_id
                and row.evidence in _EVIDENCE_BY_USE[use]
                and row.available_at <= context.decision_at]
    eligible.sort(key=lambda row: row.available_at)
    eligible.sort(key=lambda row: row.source_at, reverse=True)
    latest: dict[str, TimedRecord] = {}
    for row in eligible:
        previous = latest.setdefault(row.key, row)
        if (row.source_at == previous.source_at
                and (row.evidence != previous.evidence or row.value != previous.value)):
            raise ValueError("conflicting records at the same source time and key")
    return dict(sorted(latest.items()))


def history_ready_at(kickoff_at: datetime, explicit_ready_at: datetime | None = None) -> datetime:
    """D92 取 150 分钟硬下界与显式时间较晚者；硬下界不证明实际标签到达。"""
    floor = utc_time(kickoff_at, "kickoff_at") + timedelta(minutes=150)
    return floor if explicit_ready_at is None else max(floor, utc_time(explicit_ready_at, "explicit_ready_at"))


def label_before_cutoff(ready_at: datetime, train_cutoff: datetime) -> bool:
    """D124：标签等于截点也未进入该次拟合；不能把 UTC 缺值作已成熟。"""
    return utc_time(ready_at, "ready_at") < utc_time(train_cutoff, "train_cutoff")


def ticket_dates(decision_at: datetime, as_of: datetime) -> tuple[datetime, datetime, date]:
    decision, reading = utc_time(decision_at, "decision_at"), utc_time(as_of, "as_of")
    if reading < decision:
        raise ValueError("as_of precedes ticket freeze")
    # 北京销售日以北京时间 12:00 划分；时间比较全部用 UTC。
    return decision, reading, (decision - timedelta(hours=4)).date()
