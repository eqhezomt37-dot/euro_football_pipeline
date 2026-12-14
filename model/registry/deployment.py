"""现役部署配置真源：统一管理 active.json 读取、轨道切换、锁包校验与原子回滚。"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Mapping

from model.core.cache_store import file_sha256
from model.core.serving import load_v2_model_package
from model.registry import MODEL_RECIPES, _atomic_json, validate_model_id

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ACTIVE_PATH = PROJECT_ROOT / "model" / "registry" / "deployments" / "active.json"
DEFAULT_THRESHOLDS: dict[str, float] = {
    "reference": 1.6,
    "regular": 1.8,
    "high_confidence": 2.0,
    "super_signal": 2.2,
}
VALID_LIVE_CONFIRM_POLICIES = ("route_b_layered", "same_category_swap", "exclude_added", "include_added")
VALID_VIP_POLICIES = ("prob_head", "early_live_consensus")


def load_active_deployment(project_root: Path | str = PROJECT_ROOT) -> dict:
    """读取部署指针，确保调用方共享同一份角色与包配置。"""
    path = Path(project_root) / "model" / "registry" / "deployments" / "active.json"
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"部署指针必须是 JSON 对象：{path}")
    return payload


def get_active_thresholds(
    active: Mapping | None = None,
    *,
    track: str | None = None,
    project_root: Path | str = PROJECT_ROOT,
) -> dict[str, float]:
    """统一读取现役选单阈值；传入 track 时叠加上轨道专属门槛（如早盘 1.85 / 临场 1.82）。"""
    payload = active
    if payload is None:
        try:
            payload = load_active_deployment(project_root)
        except (OSError, UnicodeError, ValueError):
            payload = None
    raw = payload.get("thresholds") if isinstance(payload, Mapping) else None
    merged = (
        {**DEFAULT_THRESHOLDS, **{str(k): float(v) for k, v in raw.items()}}
        if isinstance(raw, Mapping) and "regular" in raw
        else dict(DEFAULT_THRESHOLDS)
    )
    if track and isinstance(payload, Mapping):
        track_map = payload.get("track_thresholds")
        override = track_map.get(str(track)) if isinstance(track_map, Mapping) else None
        if isinstance(override, Mapping):
            merged.update({str(k): float(v) for k, v in override.items()})
    return merged


def get_vip_policy(
    active: Mapping | None = None,
    *,
    project_root: Path | str = PROJECT_ROOT,
    active_path: Path | str | None = None,
) -> str:
    """统一读取临场 VIP 判定策略；缺省保持旧 prob_head 兼容。"""
    payload = active
    if payload is None:
        path = Path(active_path) if active_path is not None else (
            Path(project_root) / "model" / "registry" / "deployments" / "active.json"
        )
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return "prob_head"
    policy = payload.get("vip_policy") if isinstance(payload, Mapping) else None
    return str(policy) if policy in VALID_VIP_POLICIES else "prob_head"


def get_live_confirm_policy(
    active: Mapping | None = None,
    *,
    project_root: Path | str = PROJECT_ROOT,
    active_path: Path | str | None = None,
) -> str:
    """统一读取临场确认策略；配置缺失或异常时默认 S2 same_category_swap。"""
    payload = active
    if payload is None:
        path = Path(active_path) if active_path is not None else (
            Path(project_root) / "model" / "registry" / "deployments" / "active.json"
        )
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return "same_category_swap"
    policy = payload.get("live_confirm_policy") if isinstance(payload, Mapping) else None
    return policy if policy in VALID_LIVE_CONFIRM_POLICIES else "same_category_swap"


def select_track_deployment(active: dict, track: str | None = None) -> tuple[dict, str, str | None]:
    """按早盘/临场轨道解析生产指针；临场映射至通用 prod 槽以复用锁包校验。"""
    track_name = track or str(active.get("default_track", "early"))
    if track_name not in ("early", "live"):
        raise ValueError("track 仅支持 early 或 live")
    selected = dict(active)
    if track_name == "live":
        live_id = active.get("prod_live")
        live_package = (active.get("packages") or {}).get("prod_live")
        if not live_id or not live_package:
            raise ValueError("active.json 缺少 prod_live 临场模型及锁包配置")
        selected["prod"] = live_id
        selected["packages"] = dict(active.get("packages") or {})
        selected["packages"]["prod"] = live_package
    # 分轨门槛（如早盘 1.85 / 临场 1.82）在此合入 selected["thresholds"]，确保推理、日报与落库同口径。
    if isinstance(active.get("track_thresholds"), Mapping):
        selected["thresholds"] = get_active_thresholds(active, track=track_name)
    shadow_id = selected.get("shadow") if track_name == "early" else None
    return selected, track_name, shadow_id


def rollback_deployment(deployment_path: Path, *, reason: str = "manual_rollback") -> dict:
    """将生产模型 ID 与锁定模型包作为同一份部署指针原子回滚。"""
    path = Path(deployment_path)
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    rollback_target = payload.get("rollback_target")
    target = rollback_target.get("model_id") if isinstance(rollback_target, Mapping) else rollback_target
    validate_model_id(target)
    recipe = MODEL_RECIPES.get(target)
    if recipe is None or recipe.status == "prototype":
        raise ValueError(f"回滚目标必须是已登记的非 prototype 模型 ID：{target}")
    packages = payload.get("packages")
    target_package = packages.get("rollback_target") if isinstance(packages, Mapping) else None
    if target_package is None and isinstance(rollback_target, Mapping):
        target_package = rollback_target.get("package") or rollback_target.get("package_info")
    if not isinstance(target_package, Mapping):
        raise ValueError(f"回滚目标 {target} 缺少模型包元数据，拒绝只切换模型 ID")
    if target_package.get("canonical_id") != target:
        raise ValueError(f"回滚目标模型包 canonical_id 与目标不一致：{target}")
    if target_package.get("package_path") and target_package.get("package_sha256"):
        resolved_path = path.resolve()
        root = (
            resolved_path.parents[3]
            if resolved_path.parent.name == "deployments" and len(resolved_path.parents) >= 4
            else resolved_path.parent
        )
        resolve_deployed_package("rollback_target", active={**payload, "_project_root": str(root)})
    prod = payload.get("prod")
    previous = prod.get("model_id") if isinstance(prod, Mapping) else prod
    payload["previous_prod"] = previous
    payload["prod"] = target
    if not isinstance(payload.get("packages"), dict):
        payload["packages"] = {}
    payload["packages"]["prod"] = dict(target_package)
    payload["rollback_reason"] = reason
    rolled_back_at = datetime.now(timezone.utc).isoformat()
    payload["rolled_back_at_utc"] = rolled_back_at
    payload["updated_at_utc"] = rolled_back_at
    _atomic_json(path, payload)
    return payload


def locked_artifact_paths(project_root: Path | str = PROJECT_ROOT) -> set[Path]:
    """返回 active.json 锁定的现役/回滚模型包与概率头绝对路径集合。"""
    root = Path(project_root).resolve()
    active_file = root / "model" / "registry" / "deployments" / "active.json"
    if not active_file.is_file():
        return set()
    active = load_active_deployment(root)
    locked: set[Path] = set()
    packages = active.get("packages")
    if isinstance(packages, dict):
        for entry in packages.values():
            rel = entry.get("package_path") if isinstance(entry, dict) else None
            if rel:
                locked.add((root / str(rel)).resolve())
    prob_head = active.get("prob_head_path")
    if prob_head:
        locked.add((root / str(prob_head)).resolve())
    return locked


def resolve_deployed_package(
    role: str,
    active: dict | None = None,
    verify_sha: bool = True,
) -> dict | None:
    """按 active 锁包定位并校验模型身份；临时旧指针才按 canonical_id 回退。"""
    deployment = active if active is not None else load_active_deployment()
    if role not in ("prod", "prod_live", "shadow", "rollback_target"):
        raise ValueError(f"未知部署角色：{role}")
    canonical_id = deployment.get(role)
    if not canonical_id:
        # 影子与回滚轨可在单轨部署中下线，生产轨仍必须明确配置。
        if role in ("shadow", "rollback_target"):
            return None
        raise ValueError(f"部署指针缺少角色 {role} 的 canonical_id")

    locked = deployment.get("packages", {}).get(role) if isinstance(deployment.get("packages"), dict) else None
    root = Path(deployment.get("_project_root", PROJECT_ROOT)).resolve()
    if locked:
        if locked.get("canonical_id") != canonical_id:
            raise ValueError(f"{role} 锁包 canonical_id 与部署指针不一致")
        relative = Path(str(locked.get("package_path") or ""))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"{role} 锁包路径必须是项目根目录内的相对路径")
        path = root / relative
        expected_sha = str(locked.get("package_sha256") or "")
        if not path.is_file():
            raise FileNotFoundError(f"{role} 锁定模型包缺失：{relative.as_posix()}")
        actual_sha = file_sha256(path)
        if verify_sha and (not expected_sha or actual_sha != expected_sha):
            raise ValueError(f"{role} 锁定模型包 SHA-256 不匹配：{relative.as_posix()}")
        package = load_v2_model_package(path)
        meta = package["meta"]
        if meta.get("canonical_id") != canonical_id:
            raise ValueError(f"{role} 锁定模型包 canonical_id 不匹配：{relative.as_posix()}")
        if locked.get("run_id") and meta.get("run_id") != locked["run_id"]:
            raise ValueError(f"{role} 锁定模型包 run_id 不匹配：{relative.as_posix()}")
        package.update(path=path, package_sha256=actual_sha)
        return package

    # 兼容单测或临时目录中的旧格式指针；正式 active.json 必须提供 packages。
    active_path = Path(deployment.get("_active_path", ACTIVE_PATH))
    root = (Path(deployment["_project_root"]).resolve() if deployment.get("_project_root") else
            active_path.resolve().parents[3] if active_path.name == "active.json" else PROJECT_ROOT)
    runs = root / "model" / "artifacts" / "runs"
    candidates = sorted(runs.glob("**/model_package.joblib"), key=lambda item: item.stat().st_mtime, reverse=True)
    for path in candidates:
        try:
            package = load_v2_model_package(path)
        except (OSError, ValueError, EOFError):
            continue
        if package["meta"].get("canonical_id") == canonical_id:
            package.update(path=path, package_sha256=file_sha256(path))
            return package
    raise FileNotFoundError(f"找不到 canonical_id={canonical_id} 的 V2 模型包")
