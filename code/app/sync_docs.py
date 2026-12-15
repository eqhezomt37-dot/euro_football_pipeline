"""从模型配置、注册表和实验账本生成 docs/generated 机器视图。"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path


NOTICE = "<!-- 本文件由 `code/app/sync_docs.py` 自动生成，请勿手工修改。 -->"


def _cell(value: object) -> str:
    """将表格字段压成单行，避免来源文本破坏 Markdown 表格。"""
    return str(value if value is not None else "").replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _render_deployment(root: Path, recipes: dict, deprecated_aliases: dict) -> str:
    """渲染日常部署指针与注册配方清单。"""
    active_path = root / "model" / "registry" / "deployments" / "active.json"
    if active_path.is_file():
        active = json.loads(active_path.read_text(encoding="utf-8"))
        active_text = ", ".join(
            f"{key}=`{('已下线' if key in ('shadow', 'rollback_target') and not value else value)}`"
            for key, value in sorted(active.items())
        )
    else:
        active_text = "部署指针缺失。"
    lines = [NOTICE, "# 当前部署机器视图", "", f"## 日常部署\n\n{active_text}", "", "## 已登记模型配方", "", "| canonical_id | recipe_id | status |", "| --- | --- | --- |"]
    for model_id, recipe in sorted(recipes.items()):
        lines.append(f"| `{_cell(model_id)}` | `{_cell(recipe.recipe_id)}` | `{_cell(recipe.status)}` |")
    lines.extend(("", "## 已废弃老简称", ""))
    for alias, description in sorted(deprecated_aliases.items()):
        lines.append(f"- `{_cell(alias)}`：{_cell(description)}。")
    lines.append("")
    return "\n".join(lines)


def _render_evolution(specs: list, recipes: dict) -> str:
    """按冻结 ModelSpec 与注册状态生成配方真源对照。"""
    lines = [NOTICE, "# 模型配方真源对照", "", "配方参数来自 `model/configs/__init__.py`；发布生命周期来自 `model/registry/__init__.py`。原型仅作为生命周期登记，不代表正式发布。", "", "| canonical_id | recipe_id | status | feature_set | views | decay | components | recipe_hash |", "| --- | --- | --- | --- | --- | ---: | --- | --- |"]
    for spec in sorted(specs, key=lambda item: item.canonical_id):
        recipe = recipes.get(spec.canonical_id)
        recipe_id = recipe.recipe_id if recipe else spec.name
        status = recipe.status if recipe else spec.status
        components = ", ".join(f"{name} × {weight:g}" for name, weight in spec.components) or "—"
        views = ", ".join(spec.views) or "—"
        lines.append(
            f"| `{_cell(spec.canonical_id)}` | `{_cell(recipe_id)}` | `{_cell(status)}` | `{_cell(spec.feature_set)}` | `{_cell(views)}` | {spec.decay:g} | {_cell(components)} | `{spec.recipe_hash}` |"
        )
    return "\n".join(lines) + "\n"


def _render_research(root: Path) -> str:
    """从 CSV 和可选发现文档渲染实验总账及发现索引。"""
    root = root.resolve()
    ledger_path = root / "research" / "ledger.csv"
    rows = []
    if ledger_path.is_file():
        with ledger_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    lines = [
        NOTICE,
        "# 研究实验总账机器视图",
        "",
        "状态按 `research/ledger.csv`（v2 结构化账本）原样呈现；`legacy_unbound` 表示旧记录未绑定数据指纹，`invalidated` 与 `inconclusive` 不代表正向验证；`模型 / 策略 / 生产` 列区分裸模型、策略适配与现役生产状态。",
        "",
        "| 实验 | 日期 | 赛道 | 证据状态 / 等级 | 结论状态 | 模型 / 策略 / 生产 | 样本数 | 不败率 | 港水 ROI% | 摘要 |",
        "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        exp_id = row.get("experiment_id", "")
        raw_summary = row.get("summary_path") or f"research/experiments/{exp_id}/summary.md"
        summary_path = Path(raw_summary.replace("\\", "/"))
        summary_link = ""
        if not summary_path.is_absolute():
            target = (root / summary_path).resolve()
            # 只从项目内取摘要，缺失或越界只影响当行。
            if target.is_relative_to(root) and target.is_file():
                summary_link = Path(os.path.relpath(target, root / "docs" / "generated")).as_posix()
        summary = f"[摘要]({summary_link})" if summary_link else "摘要缺失"
        ev_status = row.get("evidence_status", "")
        ev_grade = row.get("evidence_grade", "")
        ev_cell = f"`{_cell(ev_status)}` / `{_cell(ev_grade)}`" if ev_grade else f"`{_cell(ev_status)}`"
        verdict_parts = [p for p in (row.get("model_verdict", ""), row.get("policy_verdict", ""), row.get("production_status", "")) if p]
        verdict_cell = " / ".join(f"`{_cell(p)}`" for p in verdict_parts) if verdict_parts else "—"
        roi_cell = _cell(row.get("hk_roi_pct") or row.get("r5_unit", ""))
        lines.append("| " + " | ".join((
            f"`{_cell(exp_id)}`",
            _cell(row.get("date", "")),
            f"`{_cell(row.get('lane', ''))}`" if row.get("lane") else "—",
            ev_cell,
            f"`{_cell(row.get('conclusion_status', ''))}`",
            verdict_cell,
            _cell(row.get("sample_count", "")),
            _cell(row.get("r5_unb", "")),
            roi_cell,
            summary,
        )) + " |")
    findings_root = root / "research" / "findings"
    findings = sorted(findings_root.glob("*.md")) if findings_root.is_dir() else []
    experiment_findings = sorted((root / "research" / "experiments").glob("*/findings/*.md"))
    lines.extend(("", "## 发现索引", "", "| 发现 | 实验摘要 |", "| --- | --- |"))
    if findings:
        for finding in findings:
            rel = Path(os.path.relpath(finding, root / "docs" / "generated")).as_posix()
            lines.append(f"| [{finding.stem}]({rel}) | — |")
    for finding in experiment_findings:
        exp_id = finding.parents[1].name
        finding_link = Path(os.path.relpath(finding, root / "docs" / "generated")).as_posix()
        summary = root / "research" / "experiments" / exp_id / "summary.md"
        summary_link = Path(os.path.relpath(summary, root / "docs" / "generated")).as_posix() if summary.is_file() else ""
        summary_cell = f"[摘要]({summary_link})" if summary_link else "摘要缺失"
        lines.append(f"| `{exp_id}` · [{finding.stem}]({finding_link}) | {summary_cell} |")
    if not findings and not experiment_findings:
        lines.append("`research/findings/*.md` 与实验级 `findings/*.md` 当前均无发现文档。")
    return "\n".join(lines) + "\n"


def generate(root: Path) -> dict[Path, str]:
    """读取真源并返回目标文件内容，不在此处写磁盘。"""
    # 加入指定仓库根目录，让直接运行脚本和 --root 均可导入项目真源。
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from model.configs import _REGISTRY
    from model.core.feature_catalog import render_feature_dictionary_md
    from model.registry import DEPRECATED_MODEL_ALIASES, MODEL_RECIPES

    specs = list(_REGISTRY.values())
    outputs = {
        Path("docs/generated/current_deployment.md"): _render_deployment(root, MODEL_RECIPES, DEPRECATED_MODEL_ALIASES),
        Path("docs/generated/model_evolution.md"): _render_evolution(specs, MODEL_RECIPES),
        Path("docs/generated/feature_dictionary.md"): NOTICE + "\n" + render_feature_dictionary_md(),
        Path("docs/generated/research_ledger.md"): _render_research(root),
    }
    return outputs


def main(argv: list[str] | None = None) -> int:
    """支持生成与只读漂移检查两种模式。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2], help="仓库根目录")
    parser.add_argument("--check", action="store_true", help="只检查磁盘文档是否与真源一致")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    stale = []
    for relative_path, content in generate(root).items():
        target = root / relative_path
        if args.check:
            if not target.is_file() or target.read_text(encoding="utf-8") != content:
                stale.append(relative_path.as_posix())
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8", newline="\n")
            print(f"已生成：{relative_path.as_posix()}")
    if stale:
        print("机器文档与真源不一致：" + "、".join(stale), file=sys.stderr)
        return 1
    if args.check:
        print("机器文档与当前真源一致。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
