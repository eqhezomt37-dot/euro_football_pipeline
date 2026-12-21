from dataclasses import replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path

import pytest

from v4.release import m4_01_release_bundle as release
from v4.legacy.m3_protocol import PRODUCTS
from v4.release.release_guard import (
    ARTIFACT_ROLES, Artifact, ProductionPointer, RegistrySnapshot, ShadowReceipt,
    lock_identity, plan_switch,
)

T0 = datetime(2025, 9, 1, tzinfo=timezone.utc)
T1 = T0 + timedelta(days=8)
P = "jc_big5_2x1"


def _sha(raw):
    return sha256(raw).hexdigest()


def _recipe(**changes):
    data = {f"{part}_sha256": _sha(part.encode()) for part in (
        "feature", "training", "fusion_calibration", "policy", "data_contract"
    )}
    return release.RecipeIdentity(**(data | changes))


def _bundle(product=P, *, predecessor=None, changes=(), kind=release.ENGINEERING,
            recipe=None, frozen_at=None, omit=()):
    new = bool(predecessor)
    roles = ARTIFACT_ROLES - set(omit)
    blobs, assets = {}, []
    for role in sorted(roles):
        v = b"new" if role in changes else b"v1"
        raw = b":".join((v, role.encode(), b"no-calibration" if role == "calibration" else b"fixture"))
        # 公共资产按不透明内容身份复用，不为五条线复制五份。
        key = f"{role}/{_sha(raw)}"
        blobs[key] = raw
        assets.append(Artifact(role, key, _sha(raw)))
    recipe = recipe or _recipe()
    bundle = release.build_bundle(
        product=product, release_id=f"{product}/{'candidate' if new else 'root'}",
        change_kind=kind, frozen_at=frozen_at or (T1 if new else T0),
        artifacts=tuple(assets), recipe=recipe,
        rollback_sha256=release.bundle_identity(predecessor) if new else None,
    )
    key, raw = recipe.blob()
    blobs[key] = raw
    return bundle, blobs


def _mk_registry(*, target_changes=("code",), kind=release.ENGINEERING):
    bundles, blobs = {}, {}
    roots = {}
    for product in PRODUCTS:
        root, payload = _bundle(product)
        bundles[release.bundle_identity(root)] = root
        blobs.update(payload)
        roots[product] = root
    current, payload = _bundle(predecessor=roots[P], changes=target_changes, kind=kind)
    current_id = release.bundle_identity(current)
    bundles[current_id] = current
    blobs.update(payload)
    pointers = tuple(ProductionPointer(p, current_id if p == P else release.bundle_identity(roots[p]))
                     for p in PRODUCTS)
    return RegistrySnapshot(17, pointers), bundles, blobs, current, roots[P]


@pytest.mark.parametrize("product", PRODUCTS)
def test_five_independent_canonical_manifests_and_existing_identity(product):
    bundle, blobs = _bundle(product)
    digest = release.bundle_identity(bundle)
    assert digest == lock_identity(bundle.lock)
    raw = release.manifest_bytes(bundle)
    assert json.loads(raw)["lock_sha256"] == digest
    parsed = release.parse_manifest(raw, expected_sha256=digest)
    assert release.manifest_bytes(parsed) == raw
    release.validate_bundle(parsed, blobs, expected_sha256=digest, bootstrap=True)
    assert parsed.lock.product == product
    assert {a.role for a in parsed.lock.artifacts} == ARTIFACT_ROLES


def test_shared_assets_do_not_collapse_lane_identity():
    snap, bundles, blobs, _, _ = _mk_registry()
    assert len(bundles) == 6
    assert len({p.lock_sha256 for p in snap.pointers}) == 5
    roots = [b for b in bundles.values() if b.lock.rollback_sha256 is None]
    assert len(set(b.lock.artifacts for b in roots)) == 1
    assert len(blobs) < len(bundles) * len(roots[0].lock.artifacts)


def test_manifest_canonicalization_preserves_artifact_order_and_utc_semantics():
    bundle, _ = _bundle()
    reordered = replace(bundle, lock=replace(bundle.lock,
        artifacts=tuple(reversed(bundle.lock.artifacts)),
        frozen_at=T0.astimezone(timezone(timedelta(hours=8)))))
    assert release.manifest_bytes(bundle) == release.manifest_bytes(reordered)
    assert release.bundle_identity(bundle) == release.bundle_identity(reordered)


@pytest.mark.parametrize("omitted", sorted(ARTIFACT_ROLES))
def test_required_payload_role_is_not_satisfied_by_recipe_only(omitted):
    with pytest.raises(ValueError, match="artifact roles|separate release evidence"):
        _bundle(omit=(omitted,))


def test_manifest_requires_complete_unique_fields_and_expected_external_identity():
    bundle, _ = _bundle()
    raw, digest = release.manifest_bytes(bundle), release.bundle_identity(bundle)
    for changed in (b" " + raw, b'{"schema":1,' + raw[1:], raw.replace(b'"schema":1', b'"schema":2')):
        with pytest.raises(ValueError, match="noncanonical"):
            release.parse_manifest(changed, expected_sha256=digest)
    missing = json.loads(raw)
    missing["lock"].pop("rollback_sha256")
    with pytest.raises(ValueError, match="fields"):
        release.parse_manifest(json.dumps(missing).encode(), expected_sha256=digest)
    with pytest.raises(ValueError, match="external SHA-256"):
        release.parse_manifest(raw, expected_sha256="0" * 64)


@pytest.mark.parametrize("role", sorted(ARTIFACT_ROLES))
def test_detects_single_byte_tamper_in_every_artifact_role(role):
    bundle, blobs = _bundle()
    item = next(a for a in bundle.lock.artifacts if a.role == role)
    raw = blobs[item.key]
    blobs[item.key] = raw[:-1] + bytes([raw[-1] ^ 1])
    with pytest.raises(ValueError, match="missing or changed artifact"):
        release.validate_bundle(bundle, blobs, expected_sha256=release.bundle_identity(bundle), bootstrap=True)


def test_recipe_cannot_be_changed_without_changing_legacy_lock_identity():
    bundle, blobs = _bundle()
    changed = _recipe(training_sha256="f" * 64)
    with pytest.raises(ValueError, match="not bound"):
        release.bundle_identity(replace(bundle, recipe=changed))
    key, _ = bundle.recipe.blob()
    del blobs[key]
    with pytest.raises(ValueError, match="missing or changed artifact"):
        release.validate_bundle(bundle, blobs, expected_sha256=release.bundle_identity(bundle), bootstrap=True)


@pytest.mark.parametrize(("changes", "kind"), [
    (("code",), release.ENGINEERING),
    (("model", "data"), release.RETRAIN),
    (("model",), release.RETRAIN),
    (("calibration",), release.RESEARCH),
    (("feature",), release.RESEARCH),
    (("policy",), release.RESEARCH),
    (("code", "model"), release.RESEARCH),
])
def test_change_classification_and_candidate_validation(changes, kind):
    _, _, blobs, candidate, incumbent = _mk_registry(target_changes=changes, kind=kind)
    assert release.classify_change(incumbent, candidate) == kind
    release.validate_bundle(candidate, blobs, expected_sha256=release.bundle_identity(candidate),
                            rollback=incumbent)


def test_recipe_change_cannot_pass_as_routine_retrain():
    incumbent, prior = _bundle()
    next_, new = _bundle(predecessor=incumbent, changes=("model", "data"), kind=release.RETRAIN,
                         recipe=_recipe(training_sha256="1" * 64))
    assert release.classify_change(incumbent, next_) == release.RESEARCH
    with pytest.raises(ValueError, match="declared change kind"):
        release.validate_bundle(next_, prior | new, expected_sha256=release.bundle_identity(next_),
                                rollback=incumbent)


def test_evidence_only_is_not_a_release_change():
    incumbent, _ = _bundle()
    candidate, _ = _bundle(predecessor=incumbent)
    with pytest.raises(ValueError, match="no artifact change"):
        release.classify_change(incumbent, candidate)


def test_genuine_same_product_older_rollback_is_required():
    incumbent, old = _bundle("ww_win_dd")
    candidate, new = _bundle(predecessor=incumbent, changes=("code",))
    with pytest.raises(ValueError, match="same product"):
        release.validate_bundle(candidate, old | new,
                                expected_sha256=release.bundle_identity(candidate), rollback=incumbent)
    earlier, other = _bundle(product="ww_win_dd", predecessor=incumbent, changes=("code",),
                             frozen_at=T0 - timedelta(hours=1))
    with pytest.raises(ValueError, match="predate"):
        release.validate_bundle(earlier, old | other,
                                expected_sha256=release.bundle_identity(earlier), rollback=incumbent)
    with pytest.raises(ValueError, match="only explicit bootstrap"):
        release.validate_bundle(incumbent, old, expected_sha256=release.bundle_identity(incumbent))
    unrelated, unrelated_blobs = _bundle()
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        release.validate_bundle(candidate, old | new | unrelated_blobs,
                                expected_sha256=release.bundle_identity(candidate), rollback=unrelated)


def test_synthetic_atomic_rollback_checks_full_snapshot_and_changes_only_one_lane(monkeypatch):
    snap, bundles, blobs, current, target = _mk_registry()
    current_id, target_id = map(release.bundle_identity, (current, target))
    calls = []
    replace_fn = release.os.replace

    def observe(src, dst):
        assert Path(src).parent == Path(dst).parent
        assert Path(dst).name == "synthetic-pointer.json"
        baseline = json.loads(Path(dst).read_bytes())
        incoming = json.loads(Path(src).read_bytes())
        assert baseline["generation"] == 17 and incoming["generation"] == 18
        assert len(baseline["pointers"]) == len(incoming["pointers"]) == 5
        pairs = [(a, b) for a, b in zip(baseline["pointers"], incoming["pointers"]) if a != b]
        assert pairs == [({"product": P, "lock_sha256": current_id},
                          {"product": P, "lock_sha256": target_id})]
        calls.append(Path(dst).parent)
        replace_fn(src, dst)

    monkeypatch.setattr(release.os, "replace", observe)
    receipt = release.rehearse_rollback(snap, bundles, blobs, product=P)
    assert receipt.status == "SYNTHETIC_ONLY"
    assert receipt.target_sha256 == target_id and receipt.lane == P
    assert receipt.snapshot_before_sha256 != receipt.snapshot_after_sha256
    assert [p.lock_sha256 for p in snap.pointers if p.product == P] == [current_id]
    assert len(calls) == 1 and not calls[0].exists()


def test_rehearsal_stale_snapshot_missing_target_and_tamper_never_stage(monkeypatch):
    snap, bundles, blobs, candidate, target = _mk_registry()
    target_id = release.bundle_identity(target)
    staged = []
    monkeypatch.setattr(release.os, "replace", lambda a, b: staged.append((a, b)))
    with pytest.raises(ValueError, match="snapshot changed"):
        release.rehearse_rollback(snap, bundles, blobs, product=P,
                                  observed=replace(snap, generation=snap.generation + 2))
    with pytest.raises(ValueError, match="missing locked package"):
        release.rehearse_rollback(snap, {k: b for k, b in bundles.items() if k != target_id},
                                  blobs, product=P)
    asset = next(a for a in target.lock.artifacts if a.role == "model")
    with pytest.raises(ValueError, match="missing or changed artifact"):
        release.rehearse_rollback(snap, bundles, blobs | {asset.key: b"foreign"}, product=P)
    with pytest.raises(ValueError, match="second production pointer"):
        release.rehearse_rollback(replace(snap, pointers=(*snap.pointers, snap.pointers[0])),
                                  bundles, blobs, product=P)
    assert staged == []


def test_synthetic_rehearsal_survives_current_asset_loss_but_reports_failed_replace(monkeypatch):
    snap, bundles, blobs, current, _ = _mk_registry()
    broken = next(a for a in current.lock.artifacts if a.role == "code")
    del blobs[broken.key]
    assert release.rehearse_rollback(snap, bundles, blobs, product=P).status == "SYNTHETIC_ONLY"
    seen = []

    def fail(src, dst):
        seen.append(Path(dst).parent)
        assert json.loads(Path(dst).read_bytes())["generation"] == snap.generation
        raise OSError("injected atomic replacement failure")

    monkeypatch.setattr(release.os, "replace", fail)
    with pytest.raises(OSError, match="injected"):
        release.rehearse_rollback(snap, bundles, blobs, product=P)
    assert len(seen) == 1 and not seen[0].exists()


def test_shadow_receipt_can_bind_exact_existing_release_guard_identifiers():
    snap, bundles, blobs, candidate, incumbent = _mk_registry()
    candidate_id, incumbent_id = map(release.bundle_identity, (candidate, incumbent))
    old_pointers = tuple(ProductionPointer(p.product, incumbent_id if p.product == P else p.lock_sha256)
                         for p in snap.pointers)
    roster_hash = _sha(b"independently frozen legal opportunity identities")
    end = T1 + timedelta(days=16)
    shadow = ShadowReceipt(P, candidate_id, incumbent_id, roster_hash, roster_hash,
                           T1 + timedelta(days=1), end, end, "PASS", True, True, True, False)
    plan = plan_switch(RegistrySnapshot(16, old_pointers), {k: b.lock for k, b in bundles.items()},
                       blobs, candidate_sha256=candidate_id, shadow=shadow,
                       now=end, max_shadow_age=timedelta(days=3))
    assert plan.product == P and plan.replacement == snap
