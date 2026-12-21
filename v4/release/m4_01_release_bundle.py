"""M4.01 五线离线锁包；复用 release_guard，不接生产注册表或运行产物。"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from v4.data.clock import utc_time
from v4.release.release_guard import (
    ARTIFACT_ROLES,
    Artifact,
    PointerPlan,
    RegistrySnapshot,
    ReleaseLock,
    check_expected,
    lock_identity,
    plan_rollback,
    validate_lock,
)

ENGINEERING = "engineering_equivalence"
RETRAIN = "fixed_recipe_retrain"
RESEARCH = "research_upgrade"
_RECIPE_PREFIX = "v4/frozen-release-recipe/"


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


@dataclass(frozen=True)
class RecipeIdentity:
    """由调用方锁定内容身份；训练配方应含架构、切分/窗口、损失、超参与权重公式。"""

    feature_sha256: str
    training_sha256: str
    fusion_calibration_sha256: str
    policy_sha256: str
    data_contract_sha256: str

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
                raise ValueError(f"{name} requires lowercase SHA-256")

    def blob(self) -> tuple[str, bytes]:
        content = _json_bytes({"schema": 1, "recipe": asdict(self)})
        return _RECIPE_PREFIX + sha256(content).hexdigest(), content


@dataclass(frozen=True)
class ReleaseBundle:
    """原有 SHA 绑定配方证据，不增设另一套发布指针或独立产品 ID。"""

    lock: ReleaseLock
    recipe: RecipeIdentity


def build_bundle(*, product: str, release_id: str, change_kind: str, frozen_at: datetime,
                 artifacts: tuple[Artifact, ...], recipe: RecipeIdentity,
                 rollback_sha256: str | None) -> ReleaseBundle:
    """五线都使用现有 role 命名，feature/model 分别绑定特征/权重；校准停用也要锁字节。"""
    if type(artifacts) is not tuple:
        raise ValueError("artifacts must be an immutable tuple")
    if any(a.key.startswith(_RECIPE_PREFIX) for a in artifacts):
        raise ValueError("recipe evidence key is reserved")
    key, payload = recipe.blob()
    lock = ReleaseLock(product, release_id, change_kind, utc_time(frozen_at, "frozen_at"),
                       (*artifacts, Artifact("evidence", key, sha256(payload).hexdigest())),
                       rollback_sha256)
    bundle = ReleaseBundle(lock, recipe)
    bundle_identity(bundle)
    return bundle


def bundle_identity(bundle: ReleaseBundle) -> str:
    identity = lock_identity(bundle.lock)
    key, raw = bundle.recipe.blob()
    bindings = [a for a in bundle.lock.artifacts if a.key.startswith(_RECIPE_PREFIX)]
    if bindings != [Artifact("evidence", key, sha256(raw).hexdigest())]:
        raise ValueError("frozen recipe is not bound to this release lock")
    if not any(a.role == "evidence" and a.key != key for a in bundle.lock.artifacts):
        raise ValueError("separate release evidence artifact is required in addition to recipe")
    return identity


def manifest_bytes(bundle: ReleaseBundle) -> bytes:
    """仅生成规范清单字节，不读写路径；同身份的资产顺序和时区写法一致。"""
    identity = bundle_identity(bundle)
    lock = asdict(bundle.lock)
    lock["frozen_at"] = utc_time(bundle.lock.frozen_at).isoformat()
    lock["artifacts"] = sorted(lock["artifacts"], key=lambda a: (a["role"], a["key"]))
    return _json_bytes({"schema": 1, "lock_sha256": identity, "lock": lock, "recipe": asdict(bundle.recipe)})


def parse_manifest(raw: bytes, *, expected_sha256: str) -> ReleaseBundle:
    """只接收规范字节及外部期望值，不能使用同一份送验文件自证。"""
    if type(raw) is not bytes:
        raise ValueError("release manifest must be bytes")
    try:
        doc = json.loads(raw)
        lock = doc["lock"]
        bundle = ReleaseBundle(ReleaseLock(
            **(lock | {"frozen_at": datetime.fromisoformat(lock["frozen_at"]),
                       "artifacts": tuple(Artifact(**row) for row in lock["artifacts"])})),
            RecipeIdentity(**doc["recipe"]),
        )
        canonical = manifest_bytes(bundle)
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise ValueError("invalid release manifest fields") from exc
    if canonical != raw:
        raise ValueError("noncanonical release manifest")
    if bundle_identity(bundle) != expected_sha256:
        raise ValueError("release manifest does not match external SHA-256")
    return bundle


def _assets(bundle: ReleaseBundle) -> dict[str, tuple[tuple[str, str], ...]]:
    return {role: tuple(sorted((a.key, a.sha256) for a in bundle.lock.artifacts if a.role == role))
            for role in ARTIFACT_ROLES - {"evidence"}}


def classify_change(incumbent: ReleaseBundle, candidate: ReleaseBundle) -> str:
    """按冻结配方与字节确定验收类别；没有证明时，不把研发变更降级为重训。"""
    bundle_identity(incumbent)
    bundle_identity(candidate)
    if incumbent.lock.product != candidate.lock.product:
        raise ValueError("change comparison requires same product")
    prior, next_ = _assets(incumbent), _assets(candidate)
    changed = {role for role in prior if prior[role] != next_[role]}
    if incumbent.recipe != candidate.recipe:
        return RESEARCH
    if not changed:
        raise ValueError("no artifact change outside evidence")
    if changed == {"code"}:
        return ENGINEERING
    if "model" in changed and changed <= {"model", "data"}:
        return RETRAIN
    return RESEARCH


def _check_bundle(bundle: ReleaseBundle, blobs: Mapping[str, bytes], expected: str) -> None:
    bundle_identity(bundle)
    validate_lock(bundle.lock, blobs, expected_sha256=expected)


def validate_bundle(bundle: ReleaseBundle, blobs: Mapping[str, bytes], *, expected_sha256: str,
                    rollback: ReleaseBundle | None = None, bootstrap: bool = False) -> None:
    """锁定候选与同线前版；不声明独立影子、工程等价或发布许可已经通过。"""
    _check_bundle(bundle, blobs, expected_sha256)
    target = bundle.lock.rollback_sha256
    if target is None:
        if bootstrap is not True or rollback is not None:
            raise ValueError("candidate requires a rollback target; only explicit bootstrap may omit it")
        return
    if bootstrap is not False or rollback is None:
        raise ValueError("candidate requires the supplied rollback bundle")
    _check_bundle(rollback, blobs, target)
    if rollback.lock.product != bundle.lock.product:
        raise ValueError("rollback target must belong to same product")
    if utc_time(rollback.lock.frozen_at) >= utc_time(bundle.lock.frozen_at):
        raise ValueError("rollback target must predate candidate freeze")
    if classify_change(rollback, bundle) != bundle.lock.change_kind:
        raise ValueError("declared change kind does not match the frozen bundle diff")


@dataclass(frozen=True)
class RollbackRehearsal:
    """只表示合成写入演练；真实回滚另需可信复现与现役单写者。"""

    lane: str
    target_sha256: str
    generation_before: int
    generation_after: int
    snapshot_before_sha256: str
    snapshot_after_sha256: str
    status: str = "SYNTHETIC_ONLY"


def _snapshot_bytes(snapshot: RegistrySnapshot) -> bytes:
    return _json_bytes(asdict(snapshot))


def _stage_tmp(plan: PointerPlan) -> tuple[str, str]:
    """只使用内部创建的临时目录，不接收路径，也没有 active.json 的文件名。"""
    before, after = map(_snapshot_bytes, (plan.expected, plan.replacement))
    with TemporaryDirectory(prefix="v4-rollback-rehearsal-") as tmp:
        pointer = Path(tmp) / "synthetic-pointer.json"
        incoming = Path(tmp) / "synthetic-replacement.json"
        pointer.write_bytes(before)
        with incoming.open("xb") as stream:
            stream.write(after)
            stream.flush()
            os.fsync(stream.fileno())
        if pointer.read_bytes() != before:
            raise ValueError("synthetic pointer changed before replacement")
        os.replace(incoming, pointer)
        readback = pointer.read_bytes()
        if readback != after:
            raise ValueError("synthetic pointer readback mismatch")
    return sha256(before).hexdigest(), sha256(readback).hexdigest()


def rehearse_rollback(snapshot: RegistrySnapshot, bundles: Mapping[str, ReleaseBundle],
                       blobs: Mapping[str, bytes], *, product: str,
                       observed: RegistrySnapshot | None = None) -> RollbackRehearsal:
    """先验证唯一完整快照、同产品回滚及目标字节，再在 tmp 原子替换合成快照。"""
    plan = plan_rollback(snapshot, {key: b.lock for key, b in bundles.items()},
                         blobs, product=product)
    check_expected(plan, snapshot if observed is None else observed)
    source_id = next(p.lock_sha256 for p in plan.expected.pointers if p.product == product)
    target_id = next(p.lock_sha256 for p in plan.replacement.pointers if p.product == product)
    source, target = bundles[source_id], bundles[target_id]
    # 当前产物可能损坏，仍可按可信锁身份退回完整旧包；不要求当前资产字节完好。
    if bundle_identity(source) != source_id:
        raise ValueError("source release identity mismatch")
    _check_bundle(target, blobs, target_id)
    if utc_time(target.lock.frozen_at) >= utc_time(source.lock.frozen_at):
        raise ValueError("rollback target must predate candidate freeze")
    before, after = _stage_tmp(plan)
    return RollbackRehearsal(product, target_id, plan.expected.generation,
                             plan.replacement.generation, before, after)
