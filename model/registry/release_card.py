"""生成不可变的中文模型发布卡。"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def render_release_card_md(
    meta: Mapping[str, Any],
    *,
    active_deployment: Mapping[str, Any] | None = None,
    model_package_path: str | Path | None = None,
    validation_summary: Mapping[str, Any] | None = None,
) -> str:
    """按发布元数据与当前部署指针渲染简洁发布卡。"""
    active = active_deployment
    if active is None:
        active_path = PROJECT_ROOT / "model" / "registry" / "deployments" / "active.json"
        active = json.loads(active_path.read_text(encoding="utf-8")) if active_path.is_file() else {}
    scales = meta.get("ref_scales")
    scale_items = scales if isinstance(scales, list) else [scales] if isinstance(scales, Mapping) else []
    scale_summary = []
    for index, scale in enumerate(scale_items, 1):
        if isinstance(scale, Mapping):
            rounds = scale.get("cal_rounds") or []
            scale_summary.append(
                f"标尺 {index}：basis={scale.get('scale_basis', '未记录')}，"
                f"校准轮次 {len(rounds)} 轮（{', '.join(map(str, rounds[:3]))}"
                f"{'…' if len(rounds) > 3 else ''}），样本 {scale.get('cal_rows', '未记录')} 行，"
                f"zpen_sd={scale.get('zpen_sd', '未记录')}"
            )
    lines = [
        f"# 模型发布卡：{meta.get('run_id', '未记录')}",
        "",
        "## 身份与配方真源",
        f"- canonical_id：`{meta.get('canonical_id', '未记录')}`",
        f"- 短名 config_name：`{meta.get('config_name', '未记录')}`；版本：`{meta.get('version', '未记录')}`",
        f"- feature_set：`{meta.get('feature_set', '未记录')}`；recipe_hash：`{meta.get('recipe_hash', '未记录')}`",
        f"- feature_schema_id：`{meta.get('feature_schema_id', '未记录')}`",
        f"- data_snapshot_id：`{meta.get('data_snapshot_id', '未记录')}`",
        f"- environment_lock_sha：`{meta.get('environment_lock_sha', '未记录')}`",
        f"- 模型包路径：`{model_package_path if model_package_path is not None else '未记录'}`",
        f"- 生成 UTC 时间：`{datetime.now(timezone.utc).isoformat(timespec='seconds')}`",
        "",
        "## 训练数据范围",
        f"- train_max_kickoff_utc：`{meta.get('train_max_kickoff_utc', '未记录')}`",
        f"- train_max_rel_round：`{meta.get('train_max_rel_round', '未记录')}`",
    ]
    lines.extend(f"- {item}" for item in (scale_summary or ["未提供 ref_scales 校准标尺。 "]))
    lines.extend([
        "",
        "## 验证口径与适用边界",
        "- 验证口径：`Real_Executable / orig_main` 真实可执行主盘；最小港水 `0.76`、同场最多 1 单、S10 `availability_buffer_min = 150`。",
        "- 适用轨道：早盘 `early`、临盘 `live`；本卡标识训练产物，不代表两条轨道均已部署。",
        "- 本卡与历史回测不能替代未来未见轮次的前瞻验证。",
    ])
    if validation_summary:
        lines.extend(f"- {key}：`{value}`" for key, value in validation_summary.items())
    thresholds = active.get("thresholds", {})
    lines.extend([
        "",
        "## 部署与回滚配置",
        f"- 当前 prod：`{active.get('prod', '未配置')}`",
        f"- 当前 shadow：`{active.get('shadow', '未配置')}`",
        f"- rollback_target：`{active.get('rollback_target', '未配置')}`",
        f"- 阈值口径：regular=`{thresholds.get('regular', '未配置')}`，high_confidence=`{thresholds.get('high_confidence', '未配置')}`，super_signal=`{thresholds.get('super_signal', '未配置')}`",
        "",
    ])
    return "\n".join(lines)


def generate_release_card(
    meta: Mapping[str, Any],
    *,
    releases_root: Path | None = None,
    active_deployment: Mapping[str, Any] | None = None,
    model_package_path: str | Path | None = None,
    validation_summary: Mapping[str, Any] | None = None,
    immutable: bool = True,
) -> Path:
    """原子写入 run_id 独占的发布卡。"""
    run_id = str(meta["run_id"])
    path = (releases_root or PROJECT_ROOT / "model" / "registry" / "releases") / run_id / "model_card.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    content = render_release_card_md(
        meta, active_deployment=active_deployment, model_package_path=model_package_path,
        validation_summary=validation_summary,
    )
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        if immutable:
            try:
                os.link(temp_name, path)
            except FileExistsError:
                raise FileExistsError(f"发布卡已存在且不可覆盖：{path}")
        else:
            os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    return path
