"""机器可读实验归档、不可变运行记录与轻量台账重建。"""

from __future__ import annotations

import csv
import json
import os
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

CONCLUSION_STATUSES = ("supported", "rejected", "inconclusive", "invalidated")
RUN_STATUSES = ("planned", "running", "completed", "failed", "aborted")
RUN_PURPOSES = ("smoke", "development", "forward")


def _atomic_text(path: Path, content: str) -> None:
    """同目录临时文件加原子替换，避免中断留下半份 JSON/Markdown。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _validate_conclusion(conclusion_status: Any) -> str:
    """结论只能来自显式机器枚举，不再从自然语言猜测。"""
    if isinstance(conclusion_status, dict):
        conclusion_status = conclusion_status.get("status")
    if conclusion_status not in CONCLUSION_STATUSES:
        raise ValueError(f"conclusion_status 必须是 {CONCLUSION_STATUSES} 之一")
    return str(conclusion_status)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def start_experiment_run(
    exp_dir: str | Path, *, experiment_id: str, run_id: str | None = None,
    purpose: str = "development", identity: dict[str, Any] | None = None,
    scope: dict[str, Any] | None = None, execution: dict[str, Any] | None = None,
    parent_run_id: str | None = None, attempt: int = 1,
) -> Path:
    """以独立目录创建运行清单；已存在的 run_id 永不复用。"""
    if purpose not in RUN_PURPOSES:
        raise ValueError(f"purpose 必须是 {RUN_PURPOSES} 之一")
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:8]
    run_dir = Path(exp_dir) / "runs" / run_id
    run_json = run_dir / "run.json"
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "experiment_id": experiment_id, "run_id": run_id, "purpose": purpose,
        "status": "running", "started_at_utc": _utc_now(), "finished_at_utc": None,
        "identity": identity or {}, "scope": scope or {}, "execution": execution or {},
        "parent_run_id": parent_run_id, "attempt": attempt,
    }
    try:
        _atomic_text(run_json, json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    except Exception:
        run_dir.rmdir()
        raise
    return run_json


def finish_experiment_run(
    run_json_path: str | Path, *, status: str = "completed", counts: dict[str, Any] | None = None,
    artifacts: list[str] | None = None, metrics: dict[str, Any] | None = None,
    metrics_uri: str | None = None, candidate_keys_sha: str | None = None,
    validation_errors: list[str] | None = None, conclusion_status: str | None = None,
    execution: dict[str, Any] | None = None,
) -> Path:
    """写入运行终态；completed 清单不可再次修改，smoke 不触碰实验正式摘要。"""
    if status not in ("completed", "failed", "aborted"):
        raise ValueError("终态 status 必须是 completed、failed 或 aborted")
    path = Path(run_json_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("status") == "completed":
        raise FileExistsError(f"已完成 run 不可变: {path}")
    if conclusion_status is not None:
        manifest["conclusion_status"] = _validate_conclusion(conclusion_status)
    manifest.update({
        "status": status, "finished_at_utc": _utc_now(), "counts": counts or {},
        "artifacts": artifacts or [], "metrics_uri": metrics_uri,
        "candidate_keys_sha": candidate_keys_sha, "validation_errors": validation_errors or [],
    })
    if metrics is not None:
        # 指标摘要只存在 run 清单内；正式实验级结果由明确的研究归档流程写入。
        manifest["metrics"] = metrics
    if execution is not None:
        manifest["execution"] = execution
    _atomic_text(path, json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    return path


def record_experiment(
    exp_dir: str | Path, hypothesis: str, metadata: dict[str, Any], metrics: dict[str, Any],
    conclusion: str | dict[str, Any], negative_findings: list[str] | None = None,
    *, conclusion_status: str | dict[str, Any] | None = None,
) -> Path:
    """原子归档实验级正式结果；结论状态必须显式给出。"""
    path = Path(exp_dir)
    status_value = conclusion_status if conclusion_status is not None else (
        conclusion.get("status") if isinstance(conclusion, dict) else None
    )
    status = _validate_conclusion(status_value)
    result = {
        "experiment_id": metadata.get("experiment_id", path.name), "date": metadata.get("date", date.today().isoformat()),
        "metadata": metadata, "metrics": metrics, "conclusion": conclusion,
        "conclusion_status": status, "negative_findings": negative_findings or [],
        "artifacts": metadata.get("artifacts", []),
    }
    _atomic_text(path / "hypothesis.md", hypothesis.rstrip() + "\n")
    _atomic_text(path / "result.json", json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    conclusion_text = conclusion if isinstance(conclusion, str) else json.dumps(conclusion, ensure_ascii=False)
    summary = f"# {result['experiment_id']}\n\n- 日期：{result['date']}\n- 结论状态：`{status}`\n- 结论：{conclusion_text}\n- 指标摘要：{json.dumps(metrics, ensure_ascii=False, sort_keys=True)}\n"
    _atomic_text(path / "summary.md", summary)
    findings_dir = path / "findings"
    if findings_dir.exists():
        for old_finding in findings_dir.glob("*.md"):
            old_finding.unlink()
    if negative_findings:
        for index, finding in enumerate(negative_findings, 1):
            _atomic_text(findings_dir / f"{index:02d}.md", f"# 记录 {index}\n\n{finding.rstrip()}\n")
    return path / "result.json"


def rebuild_ledger_csv(experiments_root: str | Path, out_csv: str | Path) -> Path:
    """按实验一行生成轻量 BOM CSV，不将嵌套指标对象塞入单元格。"""
    columns = ["experiment_id", "date", "model_and_baseline", "unique_variable", "data_fingerprint",
               "evidence_status", "sample_count", "r5_unb", "r5_unit", "conclusion_status",
               "latest_run_status", "summary_path", "artifacts_path"]
    rows = []
    for result_path in sorted(Path(experiments_root).rglob("result.json")):
        result = json.loads(result_path.read_text(encoding="utf-8"))
        metadata, metrics = result.get("metadata", {}), result.get("metrics", {})
        if isinstance(metrics, dict):
            # 只提取少量标量指标；复杂历史结构留在原 result.json 中。
            r5_unb = metrics.get("r5_unb", "")
            r5_unit = metrics.get("r5_unit", "")
        else:
            r5_unb = r5_unit = ""
        run_status = ""
        runs_dir = result_path.parent / "runs"
        run_files = sorted(runs_dir.glob("*/run.json"), key=lambda p: p.stat().st_mtime) if runs_dir.exists() else []
        if run_files:
            run_status = json.loads(run_files[-1].read_text(encoding="utf-8")).get("status", "")
        conclusion_status = result.get("conclusion_status", "")
        if conclusion_status not in CONCLUSION_STATUSES:
            raise ValueError(f"非法 conclusion_status: {result_path}")
        rows.append({
            "experiment_id": result.get("experiment_id", result_path.parent.name), "date": result.get("date", ""),
            "model_and_baseline": metadata.get("model_and_baseline", metadata.get("model", "")),
            "unique_variable": metadata.get("unique_variable", ""),
            "data_fingerprint": "" if metadata.get("legacy_status") == "legacy_unbound" else metadata.get("data_fingerprint", ""),
            "evidence_status": result.get("legacy_status", metadata.get("legacy_status", "bound")),
            "sample_count": metadata.get("sample_count", metadata.get("n_samples", "")),
            "r5_unb": r5_unb, "r5_unit": r5_unit, "conclusion_status": conclusion_status,
            "latest_run_status": run_status, "summary_path": str(result_path.parent / "summary.md"),
            "artifacts_path": ";".join(map(str, result.get("artifacts", []))),
        })
    destination = Path(out_csv)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, destination)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    return destination


__all__ = ["CONCLUSION_STATUSES", "RUN_STATUSES", "RUN_PURPOSES", "start_experiment_run",
           "finish_experiment_run", "record_experiment", "rebuild_ledger_csv"]
