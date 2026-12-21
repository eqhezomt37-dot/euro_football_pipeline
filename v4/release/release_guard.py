"""M4.01 离线发布校验：只处理冻结快照，不读取或写入真实注册表。"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from hashlib import sha256
import re

from v4.data.clock import utc_time
from v4.infrastructure.contracts import digest_json
from v4.infrastructure.contracts import PRODUCTS


ARTIFACT_ROLES = frozenset(("code", "feature", "model", "calibration", "policy", "data", "evidence"))
CHANGE_KINDS = frozenset(("engineering_equivalence", "fixed_recipe_retrain", "research_upgrade"))
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Artifact:
    role: str
    key: str  # 调用者快照中的不透明键，不在此模块解析文件路径。
    sha256: str


@dataclass(frozen=True)
class ReleaseLock:
    product: str
    release_id: str
    change_kind: str
    frozen_at: datetime
    artifacts: tuple[Artifact, ...]  # 各角色须显式存在；不校准也须冻结 none 配置字节。
    rollback_sha256: str | None  # 仅整个链首份现役包可没有前驱；切换候选必须绑定现役。


@dataclass(frozen=True)
class ShadowReceipt:
    """调用方从独立可信验收源取得；不回填候选证据文件，避免身份循环。"""

    product: str
    candidate_sha256: str
    incumbent_sha256: str
    candidate_input_sha256: str
    incumbent_input_sha256: str
    started_at: datetime
    ended_at: datetime
    reviewed_at: datetime
    verdict: str
    independent: bool
    new_forward: bool
    legal_inputs: bool
    uses_exposed_samples: bool


@dataclass(frozen=True)
class ProductionPointer:
    product: str
    lock_sha256: str


@dataclass(frozen=True)
class RegistrySnapshot:
    """完整注册表快照；单调代次避免先切走又切回时误用旧计划。"""

    generation: int
    pointers: tuple[ProductionPointer, ...]


@dataclass(frozen=True)
class PointerPlan:
    product: str
    expected: RegistrySnapshot
    replacement: RegistrySnapshot


def _check_sha(value: str, field: str) -> None:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256")


def lock_identity(lock: ReleaseLock) -> str:
    """校验声明字段，按角色/键规范排序，身份同时绑定回滚目标。"""
    if (lock.product not in PRODUCTS or not isinstance(lock.release_id, str)
            or not lock.release_id or lock.release_id != lock.release_id.strip()
            or not isinstance(lock.change_kind, str) or lock.change_kind not in CHANGE_KINDS):
        raise ValueError("invalid lock product, release ID or change kind")
    if lock.rollback_sha256 is not None:
        _check_sha(lock.rollback_sha256, "rollback")
    frozen = utc_time(lock.frozen_at, "frozen_at")
    if type(lock.artifacts) is not tuple:
        raise ValueError("lock artifacts must be an immutable tuple")
    roles = set()
    rows = {}
    for artifact in lock.artifacts:
        if (not isinstance(artifact.role, str) or artifact.role not in ARTIFACT_ROLES
                or not isinstance(artifact.key, str)
                or not artifact.key or artifact.key != artifact.key.strip() or artifact.key in rows):
            raise ValueError("invalid or duplicate artifact role/key")
        _check_sha(artifact.sha256, artifact.role)
        roles.add(artifact.role)
        rows[artifact.key] = (artifact.role, artifact.sha256)
    if roles != ARTIFACT_ROLES:
        raise ValueError(f"missing artifact roles: {sorted(ARTIFACT_ROLES - roles)}")
    return digest_json({
        "schema": 1, "product": lock.product, "release_id": lock.release_id,
        "change_kind": lock.change_kind, "frozen_at": frozen.isoformat(),
        "artifacts": rows, "rollback_sha256": lock.rollback_sha256,
    })


def _locked(locks: Mapping[str, ReleaseLock], identity: str, product: str | None = None) -> ReleaseLock:
    _check_sha(identity, "lock identity")
    lock = locks.get(identity)
    if lock is None:
        raise ValueError(f"missing locked package: {identity}")
    if lock_identity(lock) != identity:
        raise ValueError("release lock SHA-256 mismatch")
    if product is not None and lock.product != product:
        raise ValueError("rollback or production pointer belongs to another product")
    return lock


def validate_lock(lock: ReleaseLock, blobs: Mapping[str, bytes], *, expected_sha256: str) -> None:
    """核验可信外部锁包身份，加上同一组只读原始字节；不会解码或执行产物。"""
    _check_sha(expected_sha256, "expected lock SHA-256")
    if lock_identity(lock) != expected_sha256:
        raise ValueError("release lock SHA-256 mismatch")
    _check_blobs(lock, blobs)


def _check_blobs(lock: ReleaseLock, blobs: Mapping[str, bytes]) -> None:
    for artifact in lock.artifacts:
        payload = blobs.get(artifact.key)
        if type(payload) is not bytes or not payload or sha256(payload).hexdigest() != artifact.sha256:
            raise ValueError(f"missing or changed artifact: {artifact.role}/{artifact.key}")


def _pointers(snapshot: RegistrySnapshot) -> dict[str, str]:
    if type(snapshot.generation) is not int or snapshot.generation < 0:
        raise ValueError("registry generation must be a nonnegative integer")
    if type(snapshot.pointers) is not tuple:
        raise ValueError("production pointers must be an immutable tuple")
    pointers = {}
    for row in snapshot.pointers:
        if row.product not in PRODUCTS or row.product in pointers:
            raise ValueError("unknown or second production pointer for product")
        _check_sha(row.lock_sha256, "production pointer")
        pointers[row.product] = row.lock_sha256
    if set(pointers) != set(PRODUCTS):
        raise ValueError("exactly one production pointer is required for each of the five products")
    return pointers


def _shadow_ok(receipt: ShadowReceipt | None, *, candidate: ReleaseLock, identity: str,
               incumbent: ReleaseLock, incumbent_sha256: str, now: datetime, max_shadow_age: timedelta,
               min_shadow_duration: timedelta) -> None:
    if receipt is None:
        raise ValueError("independent fresh shadow evidence is required")
    if (receipt.product != candidate.product or receipt.candidate_sha256 != identity
            or receipt.incumbent_sha256 != incumbent_sha256):
        raise ValueError("shadow receipt is not bound to this product, candidate and incumbent")
    if (receipt.verdict != "PASS" or receipt.independent is not True or receipt.new_forward is not True
            or receipt.legal_inputs is not True or receipt.uses_exposed_samples is not False):
        raise ValueError("shadow verdict must be independent, new forward and unexposed on legal inputs")
    _check_sha(receipt.candidate_input_sha256, "shadow candidate input SHA-256")
    if receipt.candidate_input_sha256 != receipt.incumbent_input_sha256:
        raise ValueError("shadow candidate and incumbent must consume the same legal input snapshot")
    started = utc_time(receipt.started_at, "shadow started_at")
    ended = utc_time(receipt.ended_at, "shadow ended_at")
    reviewed = utc_time(receipt.reviewed_at, "shadow reviewed_at")
    now = utc_time(now, "release review time")
    if not max(utc_time(candidate.frozen_at), utc_time(incumbent.frozen_at)) <= started < ended <= reviewed <= now:
        raise ValueError("shadow must run after freezing with completed, non-future review")
    if not isinstance(min_shadow_duration, timedelta) or min_shadow_duration < timedelta(days=14):
        raise ValueError("shadow policy must require at least two weeks")
    if not isinstance(max_shadow_age, timedelta) or max_shadow_age <= timedelta(0):
        raise ValueError("maximum shadow age must be explicit and positive")
    # 新鲜度从实际观察结束算，不能用晚写收据日期刷新早已过期的实证。
    if ended - started < min_shadow_duration or now - ended > max_shadow_age:
        raise ValueError("shadow evidence is too short or stale")


def _plan(snapshot: RegistrySnapshot, pointers: dict[str, str], lane: str, target: str) -> PointerPlan:
    if pointers[lane] == target:
        raise ValueError("source and replacement pointers must differ")
    new = tuple(ProductionPointer(p, target if p == lane else pointers[p]) for p in PRODUCTS)
    before = tuple(ProductionPointer(p, pointers[p]) for p in PRODUCTS)
    return PointerPlan(lane, RegistrySnapshot(snapshot.generation, before),
                       RegistrySnapshot(snapshot.generation + 1, new))


def plan_switch(snapshot: RegistrySnapshot, locks: Mapping[str, ReleaseLock],
                blobs: Mapping[str, bytes], *, candidate_sha256: str,
                shadow: ShadowReceipt | None, now: datetime, max_shadow_age: timedelta,
                min_shadow_duration: timedelta = timedelta(days=14)) -> PointerPlan:
    """仅生成单产品替换建议；实际切换还须用户授权并由现有单写者事务完成。"""
    pointers = _pointers(snapshot)
    candidate = _locked(locks, candidate_sha256)
    incumbent_sha = pointers[candidate.product]
    if candidate.rollback_sha256 != incumbent_sha or candidate_sha256 == incumbent_sha:
        raise ValueError("candidate rollback target must be the product's existing production lock")
    incumbent = _locked(locks, incumbent_sha, candidate.product)
    _check_blobs(incumbent, blobs)
    _check_blobs(candidate, blobs)
    _shadow_ok(shadow, candidate=candidate, identity=candidate_sha256,
               incumbent=incumbent, incumbent_sha256=incumbent_sha,
               now=now, max_shadow_age=max_shadow_age, min_shadow_duration=min_shadow_duration)
    return _plan(snapshot, pointers, candidate.product, candidate_sha256)


def plan_rollback(snapshot: RegistrySnapshot, locks: Mapping[str, ReleaseLock],
                  blobs: Mapping[str, bytes], *, product: str) -> PointerPlan:
    """生成单产品回滚建议；当前产物已损坏时仍可依冻结声明回到完整包。"""
    pointers = _pointers(snapshot)
    if product not in pointers:
        raise ValueError("unknown rollback product")
    source = _locked(locks, pointers[product], product)
    target_sha = source.rollback_sha256
    if target_sha is None:
        raise ValueError("missing rollback target")
    target = _locked(locks, target_sha, product)
    _check_blobs(target, blobs)
    return _plan(snapshot, pointers, product, target_sha)


def check_expected(plan: PointerPlan, current: RegistrySnapshot) -> None:
    """事务内比较快照；此函数不是 CAS 写入器，不能单独用于实际切换。"""
    if (current.generation != plan.expected.generation
            or _pointers(current) != _pointers(plan.expected)):
        raise ValueError("production pointer snapshot changed; discard the old plan")
