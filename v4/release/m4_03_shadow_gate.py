"""M4.03 单产品离线申核：同合法输入的真实前向、逐线审批、隔离回滚演练。

调用方必须从独立可信来源核验合法机会清单（含无机会时段）、真实采集出处、
发布包、审批人权限及演练原始记录，提供相应预期 SHA。这里仅验证内容、
时钟及身份一致性，不认证签名、写 registry、发布或执行回滚。
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, fields
from datetime import datetime, timedelta
import re

import numpy as np

from v4.data.clock import _PRODUCT_CLOCK, utc_time
from v4.infrastructure.contracts import digest_json
from v4.release.release_guard import ReleaseLock, ShadowReceipt, lock_identity
from v4.release.shadow_diff import ShadowRow, _int64, reconcile_shadow


DEFAULT_MIN_WINDOW = timedelta(days=14)
TYPICAL_LONG_WINDOW = timedelta(days=28)
_ZC_TRACKS = ("rj9", "sfc14")


def _sha(value: str | None) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _name(value: str) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip()


def _receipt_time(value: datetime) -> datetime | None:
    try:
        return utc_time(value)
    except ValueError:
        return None


def _canonical(value):
    if isinstance(value, datetime):
        return utc_time(value).isoformat()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, tuple):
        return tuple(map(_canonical, value))
    return value


def _payload(record: object) -> dict:
    return {field.name: _canonical(getattr(record, field.name)) for field in fields(record)}


@dataclass(frozen=True, kw_only=True)
class LegalInput:
    """独立观察清单的一项：身份按 shadow_diff 键；SHA 绑定全体合法输入而非选中报价。"""

    wave_id: str
    opportunity_id: str
    identity_ids: tuple[np.int64, ...]
    clock: str
    decision_at: datetime
    input_available_at: datetime
    capture_deadline: datetime
    snapshot_sha256: str
    input_sha256: str
    zc_track: str | None = None

    def __post_init__(self) -> None:
        if (not all(_name(x) for x in (self.wave_id, self.opportunity_id, self.clock))
                or self.zc_track not in (None, *_ZC_TRACKS)):
            raise ValueError("legal opportunity identities must be canonical")
        if not all(_sha(x) for x in (self.snapshot_sha256, self.input_sha256)):
            raise ValueError("snapshot and consumed input must have canonical SHA-256")
        ids = tuple(sorted(map(_int64, self.identity_ids)))
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("legal opportunity needs distinct Int64 identities")
        object.__setattr__(self, "identity_ids", ids)
        for name in ("decision_at", "input_available_at", "capture_deadline"):
            object.__setattr__(self, name, utc_time(getattr(self, name), name))
        if not self.input_available_at <= self.decision_at <= self.capture_deadline:
            raise ValueError("legal input must be known by its decision and before capture deadline")

    @property
    def key(self) -> tuple:
        return self.zc_track or "", self.wave_id, self.opportunity_id, self.identity_ids


@dataclass(frozen=True, kw_only=True)
class ShadowWindow:
    product: str
    started_at: datetime
    ended_at: datetime
    closed: bool
    roster: tuple[LegalInput, ...]
    # 非密集赛程可附监控连续及空窗回执；独立预期 SHA 由外层另行核验。
    coverage_evidence_sha256: str | None = None


def window_identity(window: ShadowWindow) -> str:
    return digest_json({"contract": "m4-shadow-window-v1", "product": window.product,
                        "started_at": _canonical(window.started_at),
                        "ended_at": _canonical(window.ended_at), "closed": window.closed,
                        "coverage_evidence_sha256": window.coverage_evidence_sha256,
                        "roster": [_payload(r) for r in sorted(window.roster, key=lambda r: r.key)]})


@dataclass(frozen=True, kw_only=True)
class Observed:
    row: ShadowRow
    release_sha256: str
    input_sha256: str  # 已记录的实际读取输入，而非事后拟合出来的键。
    captured_at: datetime
    origin: str  # forward_capture，而非 archived_replay。
    published_external: bool
    uses_exposed_samples: bool  # 真实未来实况可属于 26/27；只拒既已暴露样本。


@dataclass(frozen=True, kw_only=True)
class RollbackDrill:
    product: str
    drill_id: str
    incumbent_sha256: str
    candidate_sha256: str
    restored_sha256: str
    completed_at: datetime
    evidence_sha256: str
    isolated: bool
    atomic: bool
    other_products_unchanged: bool
    succeeded: bool


@dataclass(frozen=True, kw_only=True)
class LaneApproval:
    product: str
    incumbent_sha256: str
    candidate_sha256: str
    rollback_sha256: str
    evidence_sha256: str
    drill_receipt_sha256: str
    review_id: str
    reviewer: str
    reviewed_at: datetime
    independent: bool
    review_verdict: str
    approval_id: str
    approved_by: str
    approved_at: datetime
    authorized: bool


def drill_identity(drill: RollbackDrill) -> str:
    return digest_json(("m4-shadow-drill-v1", _payload(drill)))


def approval_identity(approval: LaneApproval) -> str:
    return digest_json(("m4-shadow-approval-v1", _payload(approval)))


@dataclass(frozen=True)
class EvidenceCheck:
    status: str  # COMPLETE_FOR_REVIEW / HOLD / BLOCKED
    reasons: tuple[str, ...]
    evidence_sha256: str | None = None
    diff: dict | None = None
    effective_start: datetime | None = None
    effective_end: datetime | None = None


@dataclass(frozen=True)
class GateResult:
    status: str  # READY_FOR_SWITCH_REVIEW / HOLD / BLOCKED
    reasons: tuple[str, ...]
    evidence: EvidenceCheck
    shadow: ShadowReceipt | None = None
    # 审核结果永远不是真实切流动作；仍须现有单写者事务与其外层授权校验。
    can_switch_production: bool = field(default=False, init=False)


def audit_shadow(
    *, window: ShadowWindow, expected_roster_sha256: str | None,
    incumbent: ReleaseLock, candidate: ReleaseLock,
    incumbent_log: Iterable[Observed], candidate_log: Iterable[Observed],
    now: datetime, max_shadow_age: timedelta, min_window: timedelta = DEFAULT_MIN_WINDOW,
    expected_coverage_evidence_sha256: str | None = None,
) -> EvidenceCheck:
    """对账及产生绑定全部输入/输出的审核指纹，不使用传入日志的并集自证分母。"""
    if not isinstance(min_window, timedelta) or min_window < DEFAULT_MIN_WINDOW:
        raise ValueError("minimum shadow window cannot be less than 14 days")
    if not isinstance(max_shadow_age, timedelta) or max_shadow_age <= timedelta(0):
        raise ValueError("maximum shadow age must be explicit and positive")
    now = utc_time(now, "now")
    incumbent_sha, candidate_sha = lock_identity(incumbent), lock_identity(candidate)
    product = window.product
    if (product != incumbent.product or product != candidate.product or incumbent_sha == candidate_sha
            or candidate.rollback_sha256 != incumbent_sha):
        return EvidenceCheck("BLOCKED", ("WRONG_LANE_OR_RELEASE_PAIR",))
    if not _sha(expected_roster_sha256):
        return EvidenceCheck("HOLD", ("MISSING_TRUSTED_ORIGINAL_ROSTER",))
    if type(window.roster) is not tuple or any(not isinstance(r, LegalInput) for r in window.roster):
        return EvidenceCheck("BLOCKED", ("INVALID_ORIGINAL_ROSTER",))
    if window_identity(window) != expected_roster_sha256:
        return EvidenceCheck("BLOCKED", ("ORIGINAL_ROSTER_SHA_MISMATCH",))
    start, end = utc_time(window.started_at), utc_time(window.ended_at)
    continuous = window.coverage_evidence_sha256 is not None
    if continuous and (not _sha(expected_coverage_evidence_sha256)
                       or window.coverage_evidence_sha256 != expected_coverage_evidence_sha256):
        return EvidenceCheck("HOLD", ("UNVERIFIED_CONTINUOUS_OBSERVATION_ATTESTATION",))
    if not max(utc_time(incumbent.frozen_at), utc_time(candidate.frozen_at)) <= start < end <= now:
        return EvidenceCheck("BLOCKED", ("NOT_NEW_FORWARD_OR_FUTURE_WINDOW",))
    if window.closed is not True or end - start < min_window:
        return EvidenceCheck("HOLD", ("WINDOW_INCOMPLETE_OR_TOO_SHORT",))
    if now - end > max_shadow_age:
        return EvidenceCheck("HOLD", ("STALE_SHADOW_OBSERVATION",))
    roster = {r.key: r for r in window.roster}
    expected_tracks = set(_ZC_TRACKS) if product == "zc_leadgen" else {None}
    expected_arity = 2 if product == "jc_big5_2x1" else 1
    if (len(roster) != len(window.roster) or any(
        r.zc_track not in expected_tracks or r.clock != _PRODUCT_CLOCK[product]
        or len(r.identity_ids) != expected_arity
        or not start <= r.decision_at <= r.capture_deadline <= end for r in roster.values()
    )):
        return EvidenceCheck("BLOCKED", ("INVALID_ORIGINAL_ROSTER",))
    if {r.zc_track for r in roster.values()} != expected_tracks:
        return EvidenceCheck("HOLD", ("EMPTY_ROSTER_OR_MISSING_REQUIRED_TRACK",))

    # 外部清单逐行验证候选和现役，而非只比较两臂恰好都有的子集。
    indexes, captures, by_track_time, holds, blocks = [], [], {}, [], []
    for arm, records, release_sha in (
        ("INCUMBENT", incumbent_log, incumbent_sha), ("CANDIDATE", candidate_log, candidate_sha),
    ):
        index = {}
        for rec in records:
            if not isinstance(rec, Observed) or not isinstance(rec.row, ShadowRow):
                blocks.append(f"{arm}_MALFORMED_OBSERVATION")
                continue
            row = rec.row
            key = (row.zc_track or "", *row.key)
            orig = roster.get(key)
            if key in index or orig is None or row.product != product:
                blocks.append(f"{arm}_DUPLICATE_OR_UNKNOWN_OPPORTUNITY")
                continue
            index[key] = row
            try:
                observed = utc_time(rec.captured_at, "captured_at")
            except ValueError:
                blocks.append(f"{arm}_MALFORMED_OBSERVATION_TIME")
                continue
            by_track_time.setdefault((arm, row.zc_track), []).append(observed)
            if (rec.release_sha256 != release_sha or rec.input_sha256 != orig.input_sha256
                    or (row.clock, row.decision_at, row.snapshot)
                    != (orig.clock, orig.decision_at, orig.snapshot_sha256)):
                blocks.append(f"{arm}_RELEASE_OR_LEGAL_INPUT_MISMATCH")
            if (rec.origin != "forward_capture" or rec.uses_exposed_samples is not False
                    or not orig.decision_at <= observed <= orig.capture_deadline):
                blocks.append(f"{arm}_NOT_REAL_CONTEMPORANEOUS_CAPTURE")
            if type(rec.published_external) is not bool or (arm == "CANDIDATE" and rec.published_external):
                blocks.append(f"{arm}_EXTERNAL_PUBLICATION_NOT_ALLOWED")
            captures.append((arm, _canonical(key), observed.isoformat(),
                             rec.release_sha256, rec.input_sha256, rec.origin, rec.published_external,
                             rec.uses_exposed_samples))
        if roster.keys() - index.keys():
            holds.append(f"{arm}_MISSING_ORIGINAL_OPPORTUNITIES")
        indexes.append(index)
    if blocks:
        return EvidenceCheck("BLOCKED", tuple(sorted(set(blocks + holds))))
    if holds:
        return EvidenceCheck("HOLD", tuple(holds))
    if not continuous:
        # 没有独立连续观察回执时，以各臂各通道都实际观察到的跨度为准。
        start = max(min(times) for times in by_track_time.values())
        end = min(max(times) for times in by_track_time.values())
        if end - start < min_window:
            return EvidenceCheck("HOLD", ("ACTUAL_OBSERVATION_SPAN_TOO_SHORT",))
        if now - end > max_shadow_age:
            return EvidenceCheck("HOLD", ("STALE_SHADOW_OBSERVATION",))

    comparison = reconcile_shadow(indexes[0].values(), indexes[1].values())
    section = comparison["products"][product]
    sections = section if product == "zc_leadgen" else {product: section}
    if any(lane["status"] == "HOLD" for lane in sections.values()):
        return EvidenceCheck("HOLD", ("UNRESOLVED_COMPARISON_EVIDENCE",), diff=section)
    if candidate.change_kind == "engineering_equivalence" and any(
        lane["status"] != "MATCH" for lane in sections.values()
    ):
        return EvidenceCheck("BLOCKED", ("ENGINEERING_EQUIVALENCE_DIFF",), diff=section)
    # 研究升级允许观察到变化；不能从 DIFF 反推质量合格，必须绑定独立审阅。
    identity = digest_json(("m4-shadow-evidence-v1", expected_roster_sha256, incumbent_sha, candidate_sha,
                            start.isoformat(), end.isoformat(), min_window // timedelta(microseconds=1),
                            max_shadow_age // timedelta(microseconds=1), sorted(captures), section))
    return EvidenceCheck("COMPLETE_FOR_REVIEW", (), identity, section, start, end)


def check_shadow_gate(
    *, window: ShadowWindow, expected_roster_sha256: str | None,
    incumbent: ReleaseLock, candidate: ReleaseLock,
    incumbent_log: Iterable[Observed], candidate_log: Iterable[Observed],
    now: datetime, max_shadow_age: timedelta, min_window: timedelta = DEFAULT_MIN_WINDOW,
    expected_coverage_evidence_sha256: str | None = None,
    approval: LaneApproval | None = None, expected_approval_sha256: str | None = None,
    drill: RollbackDrill | None = None, expected_drill_sha256: str | None = None,
) -> GateResult:
    """仅当同线、同版本、同窗口、同回滚目标的独立凭证齐备才交接外层审查。"""
    evidence = audit_shadow(window=window, expected_roster_sha256=expected_roster_sha256,
                            incumbent=incumbent, candidate=candidate, incumbent_log=incumbent_log,
                            candidate_log=candidate_log, now=now, max_shadow_age=max_shadow_age,
                            min_window=min_window,
                            expected_coverage_evidence_sha256=expected_coverage_evidence_sha256)
    if evidence.status != "COMPLETE_FOR_REVIEW":
        return GateResult(evidence.status, evidence.reasons, evidence)

    product, incumbent_sha, candidate_sha = window.product, lock_identity(incumbent), lock_identity(candidate)
    now, ended = utc_time(now), utc_time(window.ended_at)
    reasons = []
    drilled = _receipt_time(drill.completed_at) if isinstance(drill, RollbackDrill) else None
    reviewed = _receipt_time(approval.reviewed_at) if isinstance(approval, LaneApproval) else None
    approved = _receipt_time(approval.approved_at) if isinstance(approval, LaneApproval) else None
    if not isinstance(drill, RollbackDrill) or not _sha(expected_drill_sha256):
        reasons.append("MISSING_TRUSTED_ROLLBACK_DRILL")
    elif (drilled is None or drill_identity(drill) != expected_drill_sha256 or not _name(drill.drill_id)
          or not _sha(drill.evidence_sha256)
          or (drill.product, drill.incumbent_sha256, drill.candidate_sha256, drill.restored_sha256)
          != (product, incumbent_sha, candidate_sha, incumbent_sha)
          or not all(x is True for x in (drill.isolated, drill.atomic, drill.other_products_unchanged,
                                          drill.succeeded))
          or not max(utc_time(incumbent.frozen_at), utc_time(candidate.frozen_at))
          <= drilled <= now):
        reasons.append("INVALID_OR_WRONG_LANE_ROLLBACK_DRILL")
    if not isinstance(approval, LaneApproval) or not _sha(expected_approval_sha256):
        reasons.append("MISSING_TRUSTED_LANE_APPROVAL")
    elif (reviewed is None or approved is None or approval_identity(approval) != expected_approval_sha256
          or (approval.product, approval.incumbent_sha256, approval.candidate_sha256,
              approval.rollback_sha256, approval.evidence_sha256, approval.drill_receipt_sha256)
          != (product, incumbent_sha, candidate_sha, incumbent_sha, evidence.evidence_sha256,
              expected_drill_sha256)
          or not all(_name(x) for x in (approval.review_id, approval.reviewer,
                                        approval.approval_id, approval.approved_by))
          or approval.independent is not True or approval.review_verdict != "PASS"
          or approval.authorized is not True
          or not ended <= reviewed <= approved <= now or (drilled is not None and drilled > approved)):
        reasons.append("INVALID_OR_WRONG_LANE_APPROVAL")
    if reasons:
        return GateResult("BLOCKED", tuple(reasons), evidence)
    shadow = ShadowReceipt(product=product, candidate_sha256=candidate_sha, incumbent_sha256=incumbent_sha,
                           candidate_input_sha256=expected_roster_sha256, incumbent_input_sha256=expected_roster_sha256,
                           started_at=evidence.effective_start, ended_at=evidence.effective_end,
                           reviewed_at=reviewed, verdict="PASS",
                           independent=True, new_forward=True, legal_inputs=True, uses_exposed_samples=False)
    return GateResult("READY_FOR_SWITCH_REVIEW", (), evidence, shadow)
