from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from v4.data.clock import _PRODUCT_CLOCK
from v4.infrastructure.contracts import digest_json
from v4.release.m4_03_shadow_gate import (
    LaneApproval, LegalInput, Observed, RollbackDrill, ShadowWindow, approval_identity, audit_shadow,
    check_shadow_gate, drill_identity, window_identity,
)
from v4.release.release_guard import ARTIFACT_ROLES, Artifact, ReleaseLock, lock_identity
from v4.release.shadow_diff import ShadowRow


def _case(product="big5_live", *, kind="research_upgrade"):
    # 26/27 日历里的新鲜实况合法；此门不跑训练、选参或回灌已暴露赛果。
    start = datetime(2026, 10, 1, tzinfo=timezone.utc)
    end = start + timedelta(days=21)
    artifacts = tuple(Artifact(role, role, "a" * 64) for role in sorted(ARTIFACT_ROLES))
    incumbent = ReleaseLock(product, "v34", "fixed_recipe_retrain", start - timedelta(days=5), artifacts, None)
    incumbent_sha = lock_identity(incumbent)
    candidate = ReleaseLock(product, "v4", kind, start - timedelta(days=1), artifacts, incumbent_sha)
    candidate_sha = lock_identity(candidate)
    roster, left, right = [], [], []
    clock = _PRODUCT_CLOCK[product]
    tracks = ("rj9", "sfc14") if product == "zc_leadgen" else (None,)
    idx = 0
    for track in tracks:
        for day in (1, 10, 19):
            ident = np.int64(2**53 + idx)
            ids = (ident, np.int64(2**53 + 100 + idx)) if product == "jc_big5_2x1" else (ident,)
            idx += 1
            at = start + timedelta(days=day)
            snapshot = digest_json(("snapshot", day, track))
            inputs = digest_json(("features-quotes", day, track))
            legal = LegalInput(wave_id=f"window:{day}", opportunity_id=f"identifier:{idx}", identity_ids=ids,
                               clock=clock, decision_at=at, input_available_at=at - timedelta(minutes=2),
                               capture_deadline=at + timedelta(minutes=4), snapshot_sha256=snapshot,
                               input_sha256=inputs, zc_track=track)
            row = ShadowRow(product=product, clock=clock, wave_id=legal.wave_id, decision_at=at,
                            snapshot=snapshot, unit_id=ident, opportunity_id=legal.opportunity_id,
                            fixture_ids=ids if product == "jc_big5_2x1" else (), zc_track=track, selected=False)
            prior = Observed(row=row, release_sha256=incumbent_sha, input_sha256=inputs,
                             captured_at=at + timedelta(seconds=1), origin="forward_capture",
                             published_external=False, uses_exposed_samples=False)
            left.append(prior)
            right.append(replace(prior, release_sha256=candidate_sha))
            roster.append(legal)
    window = ShadowWindow(product=product, started_at=start, ended_at=end, closed=True, roster=tuple(roster))
    return dict(window=window, expected_roster_sha256=window_identity(window),
                incumbent=incumbent, candidate=candidate, incumbent_log=tuple(left), candidate_log=tuple(right),
                now=end + timedelta(days=1), max_shadow_age=timedelta(days=7))


def _auth(data):
    check = audit_shadow(**data)
    assert check.status == "COMPLETE_FOR_REVIEW", check
    product = data["window"].product
    end = data["window"].ended_at
    a, b = (lock_identity(data[k]) for k in ("incumbent", "candidate"))
    drill = RollbackDrill(drill_id="isolated-drill-123", product=product, incumbent_sha256=a,
                          candidate_sha256=b, restored_sha256=a, completed_at=end, evidence_sha256="7" * 64,
                          isolated=True, atomic=True, other_products_unchanged=True, succeeded=True)
    approval = LaneApproval(product=product, incumbent_sha256=a, candidate_sha256=b, rollback_sha256=a,
                            evidence_sha256=check.evidence_sha256, drill_receipt_sha256=drill_identity(drill),
                            review_id="independent-review-456", reviewer="test-reviewer",
                            reviewed_at=end + timedelta(minutes=1), independent=True, review_verdict="PASS",
                            approval_id="explicit-lane-approval-789", approved_by="test-owner",
                            approved_at=end + timedelta(minutes=2), authorized=True)
    return dict(approval=approval, expected_approval_sha256=approval_identity(approval),
                drill=drill, expected_drill_sha256=drill_identity(drill))


@pytest.mark.parametrize("product", ("big5_early", "big5_live", "ww_win_dd", "jc_big5_2x1", "zc_leadgen"))
def test_each_product_valid_with_separate_rj9_and_sfc14(product):
    data = _case(product)
    check = check_shadow_gate(**data, **_auth(data))
    assert check.status == "READY_FOR_SWITCH_REVIEW" and not check.can_switch_production
    assert check.shadow.product == product
    assert check.shadow.candidate_input_sha256 == check.shadow.incumbent_input_sha256 == data["expected_roster_sha256"]
    assert check.shadow.candidate_sha256 == lock_identity(data["candidate"])
    assert check.shadow.started_at == data["candidate_log"][0].captured_at
    assert check.shadow.ended_at < data["window"].ended_at  # 不是人为用收据结束日充观察跨度。
    if product == "zc_leadgen":
        assert set(check.evidence.diff) == {"rj9", "sfc14"}
    digest = check.evidence.evidence_sha256
    rev = replace(data["window"], roster=tuple(reversed(data["window"].roster)))
    assert window_identity(rev) == data["expected_roster_sha256"]
    r = audit_shadow(**{**data, "window": rev, "candidate_log": reversed(data["candidate_log"])})
    assert r.evidence_sha256 == digest


def test_missing_approvals_and_drill_never_yield_operational_receipt():
    data = _case()
    r = check_shadow_gate(**data)
    assert r.status == "BLOCKED" and r.shadow is None and not r.can_switch_production
    assert set(r.reasons) == {"MISSING_TRUSTED_LANE_APPROVAL", "MISSING_TRUSTED_ROLLBACK_DRILL"}
    creds = _auth(data)
    creds["expected_approval_sha256"] = None
    assert check_shadow_gate(**data, **creds).status == "BLOCKED"


@pytest.mark.parametrize("field,value", (("product", "big5_early"), ("incumbent_sha256", "1" * 64),
                                        ("rollback_sha256", "1" * 64), ("authorized", False),
                                        ("independent", False), ("review_verdict", "HOLD")))
def test_approval_wrong_scope_even_if_fresh_and_its_sha_agrees(field, value):
    data = _case()
    creds = _auth(data)
    creds["approval"] = approval = replace(creds["approval"], **{field: value})
    creds["expected_approval_sha256"] = approval_identity(approval)
    check = check_shadow_gate(**data, **creds)
    assert check.status == "BLOCKED" and check.shadow is None
    assert check.reasons == ("INVALID_OR_WRONG_LANE_APPROVAL",)


@pytest.mark.parametrize("field,value", (("product", "big5_early"), ("restored_sha256", "1" * 64),
                                        ("isolated", False), ("atomic", False),
                                        ("other_products_unchanged", False), ("succeeded", False)))
def test_failed_isolation_or_other_target_cannot_be_covered_by_approval(field, value):
    data = _case()
    creds = _auth(data)
    creds["drill"] = drill = replace(creds["drill"], **{field: value})
    creds["expected_drill_sha256"] = drill_identity(drill)
    creds["approval"] = approval = replace(creds["approval"], drill_receipt_sha256=creds["expected_drill_sha256"])
    creds["expected_approval_sha256"] = approval_identity(approval)
    assert check_shadow_gate(**data, **creds).reasons == ("INVALID_OR_WRONG_LANE_ROLLBACK_DRILL",)


def test_both_arms_missing_vs_explicit_no_action_and_roster_tamper():
    data = _case()
    assert audit_shadow(**data).status == "COMPLETE_FOR_REVIEW"  # 每行明确未出单
    short = {**data, **{k: data[k][1:] for k in ("incumbent_log", "candidate_log")}}
    assert audit_shadow(**short).reasons == ("INCUMBENT_MISSING_ORIGINAL_OPPORTUNITIES",
                                           "CANDIDATE_MISSING_ORIGINAL_OPPORTUNITIES")
    collapsed = replace(data["window"], roster=data["window"].roster[1:])
    assert audit_shadow(**{**short, "window": collapsed}).reasons == ("ORIGINAL_ROSTER_SHA_MISMATCH",)
    assert audit_shadow(**{**short, "expected_roster_sha256": None}).status == "HOLD"


@pytest.mark.parametrize("field,value,reason", [
    ("input_sha256", "1" * 64, "CANDIDATE_RELEASE_OR_LEGAL_INPUT_MISMATCH"),
    ("release_sha256", "1" * 64, "CANDIDATE_RELEASE_OR_LEGAL_INPUT_MISMATCH"),
    ("origin", "archived_replay", "CANDIDATE_NOT_REAL_CONTEMPORANEOUS_CAPTURE"),
    ("uses_exposed_samples", True, "CANDIDATE_NOT_REAL_CONTEMPORANEOUS_CAPTURE"),
    ("published_external", True, "CANDIDATE_EXTERNAL_PUBLICATION_NOT_ALLOWED"),
])
def test_observation_cannot_pass_by_changing_only_legal_key_or_origin(field, value, reason):
    data = _case()
    old, *rest = data["candidate_log"]
    result = audit_shadow(**{**data, "candidate_log": (replace(old, **{field: value}), *rest)})
    assert result.status == "BLOCKED" and reason in result.reasons


def test_clock_capture_after_deadline_and_snapshot_changes_rejected():
    data = _case()
    old, *rest = data["candidate_log"]
    late = replace(old, captured_at=data["window"].roster[0].capture_deadline + timedelta(seconds=1))
    changed = replace(old, row=replace(old.row, decision_at=old.row.decision_at + timedelta(seconds=1)))
    for rec, reason in ((late, "CANDIDATE_NOT_REAL_CONTEMPORANEOUS_CAPTURE"),
                        (changed, "CANDIDATE_RELEASE_OR_LEGAL_INPUT_MISMATCH")):
        check = audit_shadow(**{**data, "candidate_log": (rec, *rest)})
        assert check.status == "BLOCKED" and reason in check.reasons


def test_declared_window_cannot_stretch_short_actual_capture_or_refresh_stale_receipt():
    data = _case()
    compact = data["window"].roster[:2]
    short = replace(data["window"], roster=compact)
    args = {**data, "window": short, "expected_roster_sha256": window_identity(short),
            "incumbent_log": data["incumbent_log"][:2], "candidate_log": data["candidate_log"][:2]}
    assert audit_shadow(**args).reasons == ("ACTUAL_OBSERVATION_SPAN_TOO_SHORT",)
    # 独立监控回执可以证明合法无机会空窗，而不是在日志只有数天时默默增日期。
    verified = replace(short, coverage_evidence_sha256="c" * 64)
    with_cont = {**args, "window": verified, "expected_roster_sha256": window_identity(verified)}
    assert audit_shadow(**with_cont).reasons == ("UNVERIFIED_CONTINUOUS_OBSERVATION_ATTESTATION",)
    assert audit_shadow(**with_cont, expected_coverage_evidence_sha256="c" * 64).status == "COMPLETE_FOR_REVIEW"
    # 声称窗口结束仍新鲜，但最后真实观察已过期；不能借窗口日期续命。
    aged = {**data, "now": data["window"].ended_at + timedelta(days=6)}
    assert audit_shadow(**aged).reasons == ("STALE_SHADOW_OBSERVATION",)


def test_incomplete_window_and_14_day_hard_floor():
    data = _case()
    open_window = replace(data["window"], closed=False)
    result = audit_shadow(**{**data, "window": open_window, "expected_roster_sha256": window_identity(open_window)})
    assert result.reasons == ("WINDOW_INCOMPLETE_OR_TOO_SHORT",)
    assert audit_shadow(**data, min_window=timedelta(days=28)).reasons == ("WINDOW_INCOMPLETE_OR_TOO_SHORT",)
    assert audit_shadow(**data, min_window=timedelta(days=30)).status == "HOLD"  # 28 不是禁止延长的硬上限。
    with pytest.raises(ValueError, match="less than 14 days"):
        audit_shadow(**data, min_window=timedelta(days=13))


def test_zc_single_subtrack_is_not_an_approved_zc_window():
    data = _case("zc_leadgen")
    chopped = replace(data["window"], roster=data["window"].roster[:3])
    r = audit_shadow(**{**data, "window": chopped, "expected_roster_sha256": window_identity(chopped),
                        "incumbent_log": data["incumbent_log"][:3], "candidate_log": data["candidate_log"][:3]})
    assert r.status == "HOLD" and r.reasons == ("EMPTY_ROSTER_OR_MISSING_REQUIRED_TRACK",)


def test_settlement_missing_holds_and_research_diff_requires_bound_review():
    data = _case()
    old, *rest = data["candidate_log"]
    left, *left_rest = data["incumbent_log"]
    row_kwargs = dict(settlement="won", net_return=1.0, selected=True, directions=("home",),
                      decimal_odds=2.0, price_basis="observed", quote_id="captured")
    # 两臂必须都交真实报价证据，哪怕现役最终明确不出单。
    left = replace(left, row=replace(left.row, decimal_odds=2.0, price_basis="observed", quote_id="captured"))
    old = replace(old, row=replace(old.row, **{**row_kwargs, "settlement": None, "net_return": None}))
    changed = {**data, "incumbent_log": (left, *left_rest), "candidate_log": (old, *rest)}
    assert audit_shadow(**changed).reasons == ("UNRESOLVED_COMPARISON_EVIDENCE",)
    complete = {**changed, "candidate_log": (replace(old, row=replace(old.row, **row_kwargs)), *rest)}
    evidence = audit_shadow(**complete)
    assert evidence.diff["status"] == "DIFF" and evidence.diff["flag_counts"]["extra_pick"] == 1
    assert check_shadow_gate(**complete, **_auth(data)).status == "BLOCKED"
    assert check_shadow_gate(**complete, **_auth(complete)).status == "READY_FOR_SWITCH_REVIEW"


def test_engineering_equivalence_refuses_observed_output_difference():
    data = _case(kind="engineering_equivalence")
    old, *rest = data["candidate_log"]
    changed = replace(old, row=replace(old.row, threshold=0.6))
    check = audit_shadow(**{**data, "candidate_log": (changed, *rest)})
    assert check.status == "BLOCKED" and check.reasons == ("ENGINEERING_EQUIVALENCE_DIFF",)


def test_review_before_window_and_drill_after_approval_fail_closed():
    data = _case()
    creds = _auth(data)
    prior = replace(creds["approval"], reviewed_at=data["window"].ended_at - timedelta(seconds=1))
    assert check_shadow_gate(**data, **{**creds, "approval": prior,
                                      "expected_approval_sha256": approval_identity(prior)}).status == "BLOCKED"
    naive = replace(creds["approval"], approved_at=prior.approved_at.replace(tzinfo=None))
    assert check_shadow_gate(**data, **{**creds, "approval": naive}).reasons == ("INVALID_OR_WRONG_LANE_APPROVAL",)
    late = replace(creds["drill"], completed_at=creds["approval"].approved_at + timedelta(seconds=1))
    rejected = replace(creds["approval"], drill_receipt_sha256=drill_identity(late))
    assert check_shadow_gate(**data, drill=late, expected_drill_sha256=drill_identity(late),
                             approval=rejected, expected_approval_sha256=approval_identity(rejected)).reasons == (
                                 "INVALID_OR_WRONG_LANE_APPROVAL",)


def test_successful_receipt_is_compatible_with_existing_advisory_plan():
    from hashlib import sha256
    from v4.legacy.m3_protocol import PRODUCTS
    from v4.release.release_guard import ProductionPointer, RegistrySnapshot, plan_switch

    data = _case()
    # 用测试字节构造真正能通过既有校验器的锁包，再轨迹匹配锁包身份。无实际指针写入。
    blobs = {role: role.encode("ascii") for role in ARTIFACT_ROLES}
    artifacts = tuple(Artifact(role, role, sha256(blobs[role]).hexdigest()) for role in sorted(blobs))
    incumbent = replace(data["incumbent"], artifacts=artifacts)
    incumbent_sha = lock_identity(incumbent)
    candidate = replace(data["candidate"], artifacts=artifacts, rollback_sha256=incumbent_sha)
    candidate_sha = lock_identity(candidate)
    data.update(incumbent=incumbent, candidate=candidate,
                incumbent_log=tuple(replace(r, release_sha256=incumbent_sha) for r in data["incumbent_log"]),
                candidate_log=tuple(replace(r, release_sha256=candidate_sha) for r in data["candidate_log"]))
    evidence = check_shadow_gate(**data, **_auth(data))
    previous = RegistrySnapshot(12, tuple(ProductionPointer(p, incumbent_sha if p == candidate.product else "e" * 64)
                                          for p in PRODUCTS))
    proposed = plan_switch(previous, {incumbent_sha: incumbent, candidate_sha: candidate}, blobs,
                           candidate_sha256=candidate_sha, shadow=evidence.shadow,
                           now=data["now"], max_shadow_age=data["max_shadow_age"])
    assert proposed.expected == previous and proposed.replacement.generation == 13
    assert sum(a != b for a, b in zip(proposed.expected.pointers, proposed.replacement.pointers)) == 1
