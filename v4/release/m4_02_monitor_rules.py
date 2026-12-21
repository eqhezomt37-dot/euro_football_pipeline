"""M4.02 离线五维监控规则。只处理已分级的真实收据，不运行生产动作。

调用方冻结指标、阈值、采样周期及硬门禁来源，再把观测送入对应产品自己的状态。
告警是可合并进现有邮件队列的意向，不代表已送达；状态和意向须一起持久化。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum

from v4.data.clock import utc_time
from v4.infrastructure.contracts import PRODUCTS


DIMENSIONS = ("data", "run", "prediction", "product", "market")


class Stage(str, Enum):
    NORMAL = "NORMAL"
    OBSERVE = "OBSERVE"
    CONFIRMED = "CONFIRMED"
    SEVERE = "SEVERE"
    RECOVERY = "RECOVERY"


class Signal(str, Enum):
    HEALTHY = "HEALTHY"
    BREACH = "BREACH"
    CRITICAL = "CRITICAL"
    UNKNOWN = "UNKNOWN"


class NoticeKind(str, Enum):
    FIRST = "FIRST"
    ESCALATED = "ESCALATED"
    PERSISTENT = "PERSISTENT"
    RECOVERED = "RECOVERED"


class Advice(str, Enum):
    NONE = "NONE"
    INVESTIGATE = "INVESTIGATE"
    REVIEW_VALIDATED_DEGRADATION = "REVIEW_VALIDATED_DEGRADATION"
    REVIEW_PAUSE = "REVIEW_PAUSE"


def _identity(value: object) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip()


@dataclass(frozen=True)
class MonitorKey:
    product: str
    dimension: str
    metric: str
    scope: str

    def __post_init__(self) -> None:
        if (self.product not in PRODUCTS or self.dimension not in DIMENSIONS
                or not _identity(self.metric) or not _identity(self.scope)):
            raise ValueError("invalid product, dimension, metric or scope")


@dataclass(frozen=True)
class MonitorRule:
    key: MonitorKey
    policy_id: str  # 已冻结分级及合法暂停/降级手册的身份，非运行时参数。
    hard_gate: bool  # True 仅限已核准的确定性不可用故障，不是统计漂移。
    confirm_after: int
    severe_after: int
    recover_after: int
    max_observation_gap: timedelta
    reminder_window: timedelta

    def __post_init__(self) -> None:
        if (not _identity(self.policy_id) or type(self.hard_gate) is not bool
                or (self.key.dimension == "market" and self.hard_gate)):
            raise ValueError("requires frozen rule; market drift is never a hard gate")
        if (any(type(x) is not int or x < 1 for x in (self.confirm_after, self.severe_after, self.recover_after))
                or self.severe_after <= self.confirm_after):
            raise ValueError("invalid explicit confirmation/severity/recovery counts")
        if any(not isinstance(x, timedelta) or x <= timedelta(0)
               for x in (self.max_observation_gap, self.reminder_window)):
            raise ValueError("observation gap and reminder window must be positive")


@dataclass(frozen=True)
class Observation:
    key: MonitorKey
    observed_at: datetime
    signal: Signal
    evidence: str | None  # 证据来自上游；缺测不填健康值。

    def __post_init__(self) -> None:
        object.__setattr__(self, "observed_at", utc_time(self.observed_at, "observed_at"))
        if (not isinstance(self.signal, Signal)
                or (self.evidence is None and self.signal != Signal.UNKNOWN)
                or (self.evidence is not None and not _identity(self.evidence))):
            raise ValueError("known observations require explicit evidence and signal")


@dataclass(frozen=True)
class DegradationProof:
    key: MonitorKey
    policy_id: str
    approved_at: datetime
    expires_at: datetime
    receipt: str  # 上游已验证、审阅的回执标识；不是指针、命令或模型参数。

    def __post_init__(self) -> None:
        approved = utc_time(self.approved_at, "approved_at")
        expires = utc_time(self.expires_at, "expires_at")
        if not _identity(self.policy_id) or not _identity(self.receipt) or expires <= approved:
            raise ValueError("invalid degradation review proof")
        object.__setattr__(self, "approved_at", approved)
        object.__setattr__(self, "expires_at", expires)


@dataclass(frozen=True)
class MonitorState:
    rule: MonitorRule
    last_observation: Observation
    stage: Stage
    consecutive_bad: int
    consecutive_healthy: int
    last_notice_at: datetime | None


@dataclass(frozen=True)
class Notice:
    key: MonitorKey
    observed_at: datetime
    kind: NoticeKind
    stage: Stage

    @property
    def dedup_key(self) -> tuple[MonitorKey, datetime, NoticeKind]:
        return self.key, self.observed_at, self.kind


@dataclass(frozen=True)
class MonitorUpdate:
    state: MonitorState
    notice: Notice | None
    advice: Advice  # 人工检查建议，不会执行、切换指针、暂停或自动恢复任何产品。


def _advice(state: MonitorState, proof: DegradationProof | None) -> Advice:
    if state.stage in (Stage.NORMAL, Stage.RECOVERY):
        return Advice.NONE
    if state.stage not in (Stage.CONFIRMED, Stage.SEVERE) or not state.rule.hard_gate:
        return Advice.INVESTIGATE
    # 失配、未来签发或过期的回执不算可用，且不影响其他产品的状态。
    if (proof is not None and proof.key == state.rule.key and proof.policy_id == state.rule.policy_id
            and proof.approved_at <= state.last_observation.observed_at < proof.expires_at):
        return Advice.REVIEW_VALIDATED_DEGRADATION
    return Advice.REVIEW_PAUSE


def advance_monitor(rule: MonitorRule, observation: Observation, state: MonitorState | None = None, *,
                    degradation: DegradationProof | None = None) -> MonitorUpdate:
    """推进一个独立监控键的状态；重复收据不加计数，乱序/同槽冲突拒绝。

    轻微单次异常只观察。确认/严重状态需连续健康收据才转恢复；缺测或大时间
    缺口打断连续证据，不自动清除故障。恢复后须再收到健康收据才回正常。
    """
    if observation.key != rule.key or (state is not None and state.rule != rule):
        raise ValueError("cannot mix monitor keys or frozen rule versions")
    now = observation.observed_at
    prev = state.stage if state is not None else Stage.NORMAL
    consecutive_bad = consecutive_healthy = 0
    last_notice_at = state.last_notice_at if state is not None else None
    if state is not None:
        last = state.last_observation
        if now < last.observed_at or (now == last.observed_at and observation != last):
            raise ValueError("out-of-order or conflicting monitor observation")
        if now == last.observed_at:
            return MonitorUpdate(state, None, _advice(state, degradation))
        if now - last.observed_at <= rule.max_observation_gap:
            consecutive_bad, consecutive_healthy = state.consecutive_bad, state.consecutive_healthy

    signal = observation.signal
    bad = signal in (Signal.BREACH, Signal.CRITICAL)
    active_incident = prev in (Stage.CONFIRMED, Stage.SEVERE)
    event = None
    if bad:
        consecutive_bad, consecutive_healthy = consecutive_bad + 1, 0
        if prev == Stage.SEVERE or signal == Signal.CRITICAL or consecutive_bad >= rule.severe_after:
            stage = Stage.SEVERE
        elif prev == Stage.CONFIRMED or consecutive_bad >= rule.confirm_after:
            stage = Stage.CONFIRMED
        else:
            stage = Stage.OBSERVE
        if stage in (Stage.CONFIRMED, Stage.SEVERE):
            if not active_incident:
                event = NoticeKind.FIRST
            elif stage != prev:
                event = NoticeKind.ESCALATED
            elif last_notice_at is None or now - last_notice_at >= rule.reminder_window:
                event = NoticeKind.PERSISTENT
    elif signal == Signal.HEALTHY:
        consecutive_bad = 0
        if active_incident:
            consecutive_healthy += 1
            stage = Stage.RECOVERY if consecutive_healthy >= rule.recover_after else prev
            if stage == Stage.RECOVERY:
                event = NoticeKind.RECOVERED
                consecutive_healthy = 0
        else:
            stage, consecutive_healthy = Stage.NORMAL, 0
    else:
        consecutive_bad = consecutive_healthy = 0
        stage = prev if active_incident else Stage.OBSERVE

    notice = Notice(rule.key, now, event, stage) if event is not None else None
    next_state = MonitorState(rule, observation, stage, consecutive_bad, consecutive_healthy,
                              now if notice is not None else last_notice_at)
    return MonitorUpdate(next_state, notice, _advice(next_state, degradation))
