"""模型长命名注册表与发布指针。"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_MODEL_ID_RE = re.compile(
    r"^(?P<scope>[a-z][a-z0-9_]*)\.(?P<timing>[a-z][a-z0-9_]*)\."
    r"(?P<task>[a-z][a-z0-9_]*)\.(?P<arch>[a-z][a-z0-9_]*)-v"
    r"(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)


@dataclass(frozen=True)
class ParsedModelId:
    scope: str
    timing: str
    task: str
    arch: str
    major: int
    minor: int
    patch: int


@dataclass(frozen=True)
class ModelRecipe:
    model_id: str
    recipe_id: str
    description: str
    # 生命周期用于区分可训练配方与仅供研究登记的原型。
    status: str = "trainable"


def parse_model_id(model_id: str) -> ParsedModelId:
    """解析严格的四段模型 ID 与语义化版本。"""
    if not isinstance(model_id, str):
        raise ValueError("model_id 必须是字符串")
    match = _MODEL_ID_RE.fullmatch(model_id)
    if not match:
        raise ValueError(f"无效模型 ID：{model_id!r}")
    values = match.groupdict()
    return ParsedModelId(
        values["scope"], values["timing"], values["task"], values["arch"],
        int(values["major"]), int(values["minor"]), int(values["patch"]),
    )


def validate_model_id(model_id: str) -> bool:
    """校验模型 ID；无效时抛出 ValueError。"""
    parse_model_id(model_id)
    return True


_RECIPES = (
    ("big5.closing_proxy.multi.btri-v1.0.0", "btri_v3", "BTRI frozen recipe", "deployable"),
    ("big5.closing_proxy.multi.het6v-v1.1.0", "het6v_zpen30", "Heterogeneous six-view recipe", "deployable"),
    ("big5.closing_proxy_early.multi.v23_clean-v2.3.0", "v23_early_clean", "Clean v2.3 early recipe", "trainable"),
    ("big5.closing_proxy_live.multi.v23_clean-v2.3.0", "v23_live_clean", "Clean v2.3 live recipe", "trainable"),
    ("big5.closing_proxy_early.multi.v24_clean-v2.4.0", "v24_early_clean", "Clean v2.4 early recipe", "trainable"),
    ("big5.closing_proxy_early.multi.v25_clean-v2.5.0", "v25_early_clean", "Clean v2.5 early recipe", "trainable"),
    ("big5.closing_proxy_live.multi.v24_clean-v2.4.0", "v24_live_clean", "Clean v2.4 live recipe", "trainable"),
    ("big5.closing_proxy_early.multi.v30_clean-v3.0.0", "v30_early_clean", "Clean v3.0 early recipe", "trainable"),
    ("big5.closing_proxy_live.multi.v30_clean-v3.0.0", "v30_live_clean", "Clean v3.0 live recipe", "trainable"),
    ("big5.closing_proxy_early.multi.v31_clean-v3.1.0", "v31_early_clean", "Clean v3.1 early recipe", "trainable"),
    ("big5.closing_proxy_live.multi.v31_clean-v3.1.0", "v31_live_clean", "Clean v3.1 live recipe", "trainable"),
    ("big5.closing_proxy_early.multi.v32_clean-v3.2.0", "v32_early_clean", "Clean v3.2 early recipe", "trainable"),
    ("big5.closing_proxy_live.multi.v32_clean-v3.2.0", "v32_live_clean", "Clean v3.2 live recipe", "trainable"),
    ("big5.closing_proxy_early.multi.v33_clean-v3.3.0", "v33_early_clean", "Clean v3.3 C1 debiased early recipe", "trainable"),
    ("big5.closing_proxy_live.multi.v33_clean-v3.3.0", "v33_live_clean", "Clean v3.3 C1 debiased live recipe", "trainable"),
    ("big5.closing_proxy_early.multi.v34_clean-v3.4.0", "v34_early_clean", "Clean v3.4 F1_tree75 early recipe", "trainable"),
    ("big5.closing_proxy_live.multi.v34_clean-v3.4.0", "v34_live_clean", "Clean v3.4 F0_eq6 zpen015 live recipe", "trainable"),
    ("big5.closing_proxy.multi.dist_challenger-v1.0.0", "dist_challenger", "Distribution challenger recipe", "prototype"),
)
STANDARD_MODEL_IDS = tuple(row[0] for row in _RECIPES)
MODEL_RECIPES = {
    model_id: ModelRecipe(model_id, recipe_id, description, status)
    for model_id, recipe_id, description, status in _RECIPES
}
LEGACY_MODEL_ALIASES = {
    "btri_v3": "big5.closing_proxy.multi.btri-v1.0.0",
    "het6v_zpen30": "big5.closing_proxy.multi.het6v-v1.1.0",
    "v23_early_clean": "big5.closing_proxy_early.multi.v23_clean-v2.3.0",
    "v23_live_clean": "big5.closing_proxy_live.multi.v23_clean-v2.3.0",
    "v24_early_clean": "big5.closing_proxy_early.multi.v24_clean-v2.4.0",
    "v25_early_clean": "big5.closing_proxy_early.multi.v25_clean-v2.5.0",
    "v24_live_clean": "big5.closing_proxy_live.multi.v24_clean-v2.4.0",
    "v30_early_clean": "big5.closing_proxy_early.multi.v30_clean-v3.0.0",
    "v30_live_clean": "big5.closing_proxy_live.multi.v30_clean-v3.0.0",
    "v31_early_clean": "big5.closing_proxy_early.multi.v31_clean-v3.1.0",
    "v31_live_clean": "big5.closing_proxy_live.multi.v31_clean-v3.1.0",
    "v32_early_clean": "big5.closing_proxy_early.multi.v32_clean-v3.2.0",
    "v32_live_clean": "big5.closing_proxy_live.multi.v32_clean-v3.2.0",
    "v33_early_clean": "big5.closing_proxy_early.multi.v33_clean-v3.3.0",
    "v33_live_clean": "big5.closing_proxy_live.multi.v33_clean-v3.3.0",
    "v34_early_clean": "big5.closing_proxy_early.multi.v34_clean-v3.4.0",
    "v34_live_clean": "big5.closing_proxy_live.multi.v34_clean-v3.4.0",
}
# 旧冠军简称指向含混且已下架，明确提示迁移目标，避免静默落到另一条轨道。
DEPRECATED_MODEL_ALIASES = {
    "v2_early_champ": "老冠军简称已废弃，请改用 v23_early_clean / v24_early_clean 等显式早盘规范 ID",
    "v2_live_champ": "老冠军简称已废弃，请改用 v23_live_clean / v24_live_clean 等显式临场规范 ID",
}
STANDARD_TO_LEGACY_ALIASES = {
    model_id: tuple(alias for alias, target in LEGACY_MODEL_ALIASES.items() if target == model_id)
    for model_id in STANDARD_MODEL_IDS
}


def resolve_model_id(model_id: str) -> str:
    """将 legacy 短名解析为标准 ID；标准 ID 校验后原样返回。"""
    if model_id in DEPRECATED_MODEL_ALIASES:
        raise ValueError(DEPRECATED_MODEL_ALIASES[model_id])
    if model_id in LEGACY_MODEL_ALIASES:
        return LEGACY_MODEL_ALIASES[model_id]
    validate_model_id(model_id)
    return model_id


def ensure_model_capability(model_id: str, required: tuple[str, ...] = ("trainable", "deployable")) -> ModelRecipe:
    """校验配方生命周期是否满足调用方能力要求，并返回配方元数据。"""
    # Prototype 尚无通用 legacy alias，但 CLI 仍可用其登记的 recipe_id 调用校验。
    recipe_names = {recipe.recipe_id: canonical_id for canonical_id, recipe in MODEL_RECIPES.items()}
    resolved_id = recipe_names[model_id] if model_id in recipe_names else resolve_model_id(model_id)
    recipe = MODEL_RECIPES.get(resolved_id)
    if recipe is None:
        raise ValueError(f"模型 ID 未登记配方：{resolved_id}")
    if recipe.status not in required:
        raise ValueError(
            f"模型 {model_id} 当前状态为 {recipe.status}，不可用于此操作；"
            f"要求状态：{', '.join(required)}"
        )
    return recipe


def _atomic_json(path: Path, payload: dict[str, Any], *, immutable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable and path.exists():
        raise FileExistsError(f"发布 manifest 已存在且不可覆盖：{path}")
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if immutable:
            # 硬链接创建是原子的，避免并发发布覆盖已有 manifest。
            try:
                os.link(temp_name, path)
            except FileExistsError:
                raise FileExistsError(f"发布 manifest 已存在且不可覆盖：{path}")
        else:
            os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def write_release_manifest(
    manifest_path: str | Path,
    *,
    model_id: str,
    feature_schema_id: str,
    recipe_id: str,
    data_snapshot_id: str,
    training_run_id: str,
    strategy_id: str,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """一次性原子发布不可变 manifest。"""
    resolved_id = resolve_model_id(model_id)
    manifest = {
        "model_id": resolved_id,
        "feature_schema_id": feature_schema_id,
        "recipe_id": recipe_id,
        "data_snapshot_id": data_snapshot_id,
        "training_run_id": training_run_id,
        "strategy_id": strategy_id,
        "metadata": metadata or {},
    }
    path = Path(manifest_path)
    _atomic_json(path, manifest, immutable=True)
    return path


def write_release_pointer(root: str | Path, channel: str, manifest_path: str | Path) -> Path:
    """原子更新 champion 或 challenger 指针。"""
    if channel not in {"champion", "challenger"}:
        raise ValueError("channel 仅支持 champion 或 challenger")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    for key in ("model_id", "feature_schema_id", "recipe_id", "data_snapshot_id", "training_run_id", "strategy_id"):
        if key not in manifest:
            raise ValueError(f"manifest 缺少字段：{key}")
    pointer = {"channel": channel, "manifest_path": os.path.relpath(manifest_path, root), **manifest}
    path = Path(root) / "pointers" / f"{channel}.json"
    _atomic_json(path, pointer)
    return path


def read_release_pointer(root: str | Path, channel: str) -> dict[str, Any]:
    """读取当前发布指针。"""
    if channel not in {"champion", "challenger"}:
        raise ValueError("channel 仅支持 champion 或 challenger")
    return json.loads((Path(root) / "pointers" / f"{channel}.json").read_text(encoding="utf-8"))


__all__ = [
    "DEPRECATED_MODEL_ALIASES", "LEGACY_MODEL_ALIASES", "MODEL_RECIPES", "STANDARD_MODEL_IDS",
    "STANDARD_TO_LEGACY_ALIASES", "ModelRecipe", "ParsedModelId", "parse_model_id",
    "ensure_model_capability", "read_release_pointer", "resolve_model_id", "validate_model_id",
    "write_release_manifest", "write_release_pointer",
]
