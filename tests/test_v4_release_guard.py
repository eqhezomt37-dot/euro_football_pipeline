"""M4.01 合成锁包与单指针纯回归，不接触现役注册表。"""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256

import pytest

from v4.legacy.m3_protocol import PRODUCTS
from v4.release.release_guard import (
    ARTIFACT_ROLES,
    Artifact,
    ProductionPointer,
    RegistrySnapshot,
    ReleaseLock,
    ShadowReceipt,
    check_expected,
    lock_identity,
    plan_rollback,
    plan_switch,
    validate_lock,
)


FREEZE = datetime(2027, 11, 1, 12, tzinfo=timezone.utc)
NOW = FREEZE + timedelta(days=18)
LEGAL_INPUT = sha256(b"common lawful forward opportunity keys and snapshots").hexdigest()


def _lock(lane, tag, rollback=None):
    snapshots = {f"{tag}/{role}": f"{tag}: {role} bytes".encode() for role in ARTIFACT_ROLES}
    refs = tuple(Artifact(key.split("/")[1], key, sha256(data).hexdigest())
                 for key, data in sorted(snapshots.items()))
    frozen = FREEZE if rollback else FREEZE - timedelta(days=90)
    spec = ReleaseLock(lane, tag, "research_upgrade", frozen, refs, rollback)
    return lock_identity(spec), spec, snapshots


@pytest.fixture(params=PRODUCTS)
def evidence(request):
    lane = request.param
    old_sha, old, old_data = _lock(lane, "incumbent")
    new_sha, new, new_data = _lock(lane, "candidate", old_sha)
    # 其余四线只携带冻结指针；本产品切换不会读取其他产品模型或数据。
    pointers = tuple(ProductionPointer(p, old_sha if p == lane else sha256(p.encode()).hexdigest())
                     for p in PRODUCTS)
    snapshot = RegistrySnapshot(9, pointers)
    approval = ShadowReceipt(
        product=lane, candidate_sha256=new_sha, incumbent_sha256=old_sha,
        candidate_input_sha256=LEGAL_INPUT, incumbent_input_sha256=LEGAL_INPUT,
        started_at=FREEZE + timedelta(days=1), ended_at=FREEZE + timedelta(days=15),
        reviewed_at=FREEZE + timedelta(days=16), verdict="PASS",
        independent=True, new_forward=True, legal_inputs=True, uses_exposed_samples=False,
    )
    return snapshot, {old_sha: old, new_sha: new}, old_data | new_data, approval


def _switch(evidence, **changes):
    snapshot, locks, blobs, approval = evidence
    return plan_switch(snapshot, locks, blobs, **{
        "candidate_sha256": approval.candidate_sha256, "shadow": approval,
        "now": NOW, "max_shadow_age": timedelta(days=3),
        **changes,
    })


def test_valid_five_lane_locks_and_atomic_rollback_plan(evidence):
    snapshot, locks, blobs, receipt = evidence
    for identity, lock in locks.items():
        validate_lock(lock, blobs, expected_sha256=identity)
    switch = _switch(evidence)
    before = dict((r.product, r.lock_sha256) for r in switch.expected.pointers)
    after = dict((r.product, r.lock_sha256) for r in switch.replacement.pointers)
    assert set(before) == set(after) == set(PRODUCTS)
    assert {lane for lane in before if before[lane] != after[lane]} == {receipt.product}
    assert after[receipt.product] == receipt.candidate_sha256
    assert switch.expected == snapshot
    assert switch.replacement.generation == snapshot.generation + 1
    check_expected(switch, snapshot)

    # 生产回滚目标的全部字节正确即可救回已损坏的候选；返回的还是建议，不写注册表。
    damaged = dict(blobs)
    damaged["candidate/model"] = b"damage after activation"
    rollback = plan_rollback(switch.replacement, locks, damaged, product=receipt.product)
    assert rollback.replacement.pointers == snapshot.pointers
    assert rollback.replacement.generation == snapshot.generation + 2
    check_expected(rollback, switch.replacement)
    with pytest.raises(ValueError, match="snapshot changed"):
        check_expected(switch, rollback.replacement)  # 指针内容恢复也不能重用旧计划。
    assert snapshot.generation == 9


def test_lock_identity_binds_metadata_and_all_roles(evidence):
    _, locks, blobs, receipt = evidence
    identity = receipt.candidate_sha256
    lock = locks[identity]
    local_timezone = timezone(timedelta(hours=8))
    reordered = replace(lock, artifacts=lock.artifacts[::-1],
                        frozen_at=lock.frozen_at.astimezone(local_timezone))
    assert lock_identity(reordered) == identity
    for mutation in (replace(lock, release_id="changed"), replace(lock, rollback_sha256=None),
                     replace(lock, change_kind="fixed_recipe_retrain")):
        with pytest.raises(ValueError, match="lock SHA-256 mismatch"):
            validate_lock(mutation, blobs, expected_sha256=identity)
    with pytest.raises(ValueError, match="missing artifact roles"):
        lock_identity(replace(lock, artifacts=tuple(a for a in lock.artifacts if a.role != "calibration")))
    with pytest.raises(ValueError, match="lowercase SHA-256"):
        lock_identity(replace(lock, artifacts=(replace(lock.artifacts[0], sha256="bad"), *lock.artifacts[1:])))


@pytest.mark.parametrize("tag", ("incumbent", "candidate"))
def test_one_byte_tamper_of_any_locked_role_is_rejected(evidence, tag):
    snapshot, locks, blobs, receipt = evidence
    for role in ARTIFACT_ROLES:
        key = f"{tag}/{role}"
        data = blobs[key]
        damaged = blobs | {key: bytes([data[0] ^ 1]) + data[1:]}
        with pytest.raises(ValueError, match=f"changed artifact: {role}/"):
            _switch((snapshot, locks, damaged, receipt))


def test_missing_rollback_package_or_bytes_rejected(evidence):
    snapshot, locks, blobs, receipt = evidence
    with pytest.raises(ValueError, match="missing locked package"):
        _switch((snapshot, {receipt.candidate_sha256: locks[receipt.candidate_sha256]}, blobs, receipt))
    incomplete = {key: data for key, data in blobs.items() if key != "incumbent/feature"}
    with pytest.raises(ValueError, match="missing or changed artifact: feature/"):
        _switch((snapshot, locks, incomplete, receipt))
    plan = _switch(evidence)
    with pytest.raises(ValueError, match="missing or changed artifact: feature/"):
        plan_rollback(plan.replacement, locks, incomplete, product=receipt.product)


@pytest.mark.parametrize(("mutation", "message"), (
    ({"verdict": "HOLD"}, "independent, new forward"),
    ({"independent": False}, "independent, new forward"),
    ({"new_forward": False}, "independent, new forward"),
    ({"legal_inputs": False}, "independent, new forward"),
    ({"uses_exposed_samples": True}, "independent, new forward"),
    ({"candidate_sha256": "a" * 64}, "not bound"),
    ({"incumbent_sha256": "a" * 64}, "not bound"),
    ({"incumbent_input_sha256": "a" * 64}, "same legal input"),
    ({"started_at": FREEZE - timedelta(seconds=1)}, "after freezing"),
    ({"reviewed_at": NOW + timedelta(seconds=1)}, "non-future review"),
    ({"ended_at": FREEZE + timedelta(days=14)}, "too short or stale"),
    ({"started_at": FREEZE.replace(tzinfo=None)}, "timezone-aware"),
))
def test_shadow_must_be_fresh_independent_and_bound(evidence, mutation, message):
    with pytest.raises(ValueError, match=message):
        _switch(evidence, shadow=replace(evidence[3], **mutation))


def test_missing_or_stale_shadow_is_rejected(evidence):
    with pytest.raises(ValueError, match="shadow evidence is required"):
        _switch(evidence, shadow=None)
    with pytest.raises(ValueError, match="too short or stale"):
        _switch(evidence, now=NOW + timedelta(seconds=1), shadow=replace(evidence[3], reviewed_at=NOW))
    with pytest.raises(ValueError, match="at least two weeks"):
        _switch(evidence, min_shadow_duration=timedelta(days=1))


def test_duplicate_even_identical_production_pointers_conflict(evidence):
    snapshot, locks, blobs, receipt = evidence
    lane_pointer = next(p for p in snapshot.pointers if p.product == receipt.product)
    for duplicate in (lane_pointer, replace(lane_pointer, lock_sha256=receipt.candidate_sha256)):
        with pytest.raises(ValueError, match="second production pointer"):
            _switch((replace(snapshot, pointers=(*snapshot.pointers, duplicate)), locks, blobs, receipt))
    with pytest.raises(ValueError, match="exactly one production pointer"):
        _switch((replace(snapshot, pointers=snapshot.pointers[:-1]), locks, blobs, receipt))


def test_rollback_must_match_current_pointer_and_product(evidence):
    snapshot, locks, blobs, receipt = evidence
    lane_pointer = next(p for p in snapshot.pointers if p.product == receipt.product)
    other_lane = next(p for p in PRODUCTS if p != receipt.product)
    wrong_sha, wrong, wrong_data = _lock(other_lane, "wrong-incumbent")
    other = replace(lane_pointer, lock_sha256=wrong_sha)
    snapshot = replace(snapshot, pointers=tuple(other if p == lane_pointer else p for p in snapshot.pointers))
    with pytest.raises(ValueError, match="rollback target must be .* existing"):
        _switch((snapshot, locks, blobs, receipt))
    forged = replace(locks[receipt.candidate_sha256], rollback_sha256=wrong_sha)
    forged_sha = lock_identity(forged)
    new_locks = locks | {wrong_sha: wrong, forged_sha: forged}
    with pytest.raises(ValueError, match="another product"):
        _switch((snapshot, new_locks, blobs | wrong_data, replace(receipt, candidate_sha256=forged_sha)))


def test_shadow_cannot_start_before_incumbent_freeze(evidence):
    snapshot, locks, blobs, receipt = evidence
    incumbent = replace(locks[receipt.incumbent_sha256], frozen_at=receipt.started_at + timedelta(seconds=1))
    incumbent_sha = lock_identity(incumbent)
    candidate = replace(locks[receipt.candidate_sha256], rollback_sha256=incumbent_sha)
    candidate_sha = lock_identity(candidate)
    pinned = tuple(replace(p, lock_sha256=incumbent_sha) if p.product == receipt.product else p
                   for p in snapshot.pointers)
    borrowed = replace(receipt, candidate_sha256=candidate_sha, incumbent_sha256=incumbent_sha)
    with pytest.raises(ValueError, match="after freezing"):
        _switch((replace(snapshot, pointers=pinned), {incumbent_sha: incumbent, candidate_sha: candidate},
                 blobs, borrowed))
