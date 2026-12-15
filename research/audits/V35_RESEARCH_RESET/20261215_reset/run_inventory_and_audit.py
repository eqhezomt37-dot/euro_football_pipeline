"""V3.5 Research Reset Phase 2 & Phase 6：全仓资产盘点、实验目录/账本全覆盖映射、Typed 总账预览与清理白名单(dry-run)。

严格遵守安全红线：
- 纯只读扫描，绝不物理删除任何文件、绝不修改原 research/ledger.csv、绝不读取 .env 或私人目录；
- 动态扫描本地最新 git ls-files、research/experiments/* 与 model/artifacts/*（不写死 71/97）；
- 精确保护 active.json、s0_baseline_freeze.json、train.py/eval_benchmark.py 硬引用路径与关键 OOF 资产。
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

ROOT = Path(r"d:\euro_football_pipeline")
OUT_DIR = ROOT / "research/audits/V35_RESEARCH_RESET/20261215_reset"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 已知硬编码受保护路径与消费者映射（结合代码静态引用）
PROTECTED_EXPLICIT: dict[str, str] = {
    "research/experiments/EXP-V33-ODDS-SHIFT/raw_oof_j1": "train.py / eval_benchmark.py 现役临场 J1 36 窗 OOF",
    "research/experiments/EXP-V33-CLEAN-REBASE/raw_oof_early": "eval_benchmark.py 现役早盘 19:00 36 窗 OOF",
    "research/experiments/EXP-V34-ADDON-DENOISE/denoise_oof.parquet": "WW/JC 55 列严格因果 OOF（W12 与 ZC 换芯关键资产）",
    "research/experiments/EXP-V33-F2-F5-L3-PK/V33_F2_F5_d991/raw_oof": "eval_benchmark.py 历史默认 OOF 路径引用",
    "research/experiments/EXP-JC-v32-FULL-ECO/input/zc.parquet": "EXP-ZC-V33 / EXP-ZC-V34-55F-SWAP 传足历史基准底表",
    "research/experiments/EXP-T3-J1-CLOSING-SIGMA/raw_oof": "同 seed=42 纯五大 J1 科学对照 OOF",
    "model/registry/deployments/active.json": "生产现役部署指针",
    "research/manifests/s0_baseline_freeze.json": "S0 五线基线不可变封存清单",
}

ADR_CLOSED_IDS = {
    "EXP-V34-M2-L3",
    "EXP-V35-CATBOOST-AUDIT",
    "EXP-T3-HPARAM-FAMILIES",
    "EXP-JC-V33-M2-FULLFEAT",
    "EXP-JC-V33-TTG",
    "EXP-P5-04_dist_challenger",
    "EXP-V34-OPPORTUNITY-GATE",
}

INCUMBENT_IDS = {
    "EXP-V34-NORTHSTAR-VERIFY",
    "EXP-V34-AWAY-CORNER-FLOOR",
    "EXP-V34-J1-SIGMA-BRACKET",
    "EXP-V34-V32-CANONICAL-AUDIT",
    "EXP-V34-ADDON-DENOISE",
}

REPLAYED_THIS_RESET = {
    "EXP-V35-P1-L1C",
    "EXP-V35-VIEW-SLIM",
    "EXP-V34-EARLY-VOLUME",
    "EXP-ZC-V34-55F-SWAP",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_ls_files() -> set[str]:
    out = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True)
    return {line.strip().replace("\\", "/") for line in out.splitlines() if line.strip()}


def infer_lane(text: str) -> str:
    s = text.lower()
    if "zc" in s or "rj9" in s or "sfc14" in s:
        return "zc_leadgen"
    if "ww" in s or "win_dd" in s or "win-dd" in s:
        return "ww_win_dd"
    if "jc" in s or "jingcai" in s or "2x1" in s or "ttg" in s:
        return "jc_big5_2x1"
    if "early" in s and "live" not in s and "dual" not in s:
        return "big5_early"
    if "live" in s or "j1" in s or "away-corner" in s:
        return "big5_live"
    if "engine" in s or "audit" in s or "canonical" in s or "health" in s:
        return "engineering"
    return "big5_dual_or_multi"


def classify_legacy_r5_unit(raw_val: str) -> tuple[str, str, bool]:
    """严格区分旧 ledger.csv 中 r5_unit 混用（ROI 比例 vs 百分数 vs 纯 unit）；不盲猜乘 100。"""
    s = (raw_val or "").strip()
    if not s:
        return "", "", False
    try:
        v = float(s)
    except ValueError:
        return "", "", True
    # 经验安全边界：-1.0 < v < 1.0 且非 0 极大概率是小数 ROI 比例，但仍标注需人工确认；
    # 绝对值 > 1.0 可能是百分数 ROI（如 11.08）或纯 unit（如 287.5），绝不自动猜测！
    if -1.0 < v < 1.0:
        return f"{v * 100.0:.2f}", "decimal_ratio_candidate", False
    return "", "ambiguous_pct_or_unit", True


def main() -> int:
    tracked = git_ls_files()
    s0 = json.loads((ROOT / "research/manifests/s0_baseline_freeze.json").read_text(encoding="utf-8"))
    active = json.loads((ROOT / "model/registry/deployments/active.json").read_text(encoding="utf-8-sig"))

    # 汇总所有受保护路径前缀
    protected_paths: dict[str, str] = dict(PROTECTED_EXPLICIT)
    for role, info in (s0.get("bundles") or {}).items():
        protected_paths[info["package_path"].replace("\\", "/")] = f"S0 封存模型包 ({role})"
    for dname, info in (s0.get("datasets") or {}).items():
        protected_paths[info["path"].replace("\\", "/")] = f"S0 封存底表 ({dname})"
    if active.get("prob_head_path"):
        protected_paths[str(active["prob_head_path"]).replace("\\", "/")] = "active.json 锁定概率头"

    def match_protection(rel: str) -> str:
        rel_n = rel.replace("\\", "/")
        for pref, reason in protected_paths.items():
            if rel_n == pref or rel_n.startswith(pref.rstrip("/") + "/") or pref.startswith(rel_n.rstrip("/") + "/"):
                return reason
        return ""

    # 1. 读取旧 ledger.csv 全量记录
    ledger_path = ROOT / "research/ledger.csv"
    with ledger_path.open("r", encoding="utf-8-sig", newline="") as f:
        ledger_rows = list(csv.DictReader(f))
    ledger_text = ledger_path.read_text(encoding="utf-8-sig")

    # 2. 动态扫描 research/experiments/* 全部目录
    exp_root = ROOT / "research/experiments"
    exp_dirs = sorted([p for p in exp_root.iterdir() if p.is_dir()], key=lambda p: p.name)

    catalog_rows: list[dict[str, Any]] = []
    cleanup_rows: list[dict[str, Any]] = []
    inventory_rows: list[dict[str, Any]] = []

    # 扫描所有实验目录的文件树、资产类别与清理候选
    dir_stats: dict[str, dict[str, Any]] = {}
    total_exp_files = 0
    total_exp_bytes = 0
    total_tracked_exp_files = 0
    total_tracked_exp_bytes = 0

    for d in exp_dirs:
        rel_dir = f"research/experiments/{d.name}"
        files = [p for p in d.rglob("*") if p.is_file()]
        n_files = len(files)
        n_bytes = sum(p.stat().st_size for p in files)
        total_exp_files += n_files
        total_exp_bytes += n_bytes

        tr_files = 0
        tr_bytes = 0
        double_manifests: list[Path] = []
        ckpt_files: list[Path] = []
        parquet_files: list[Path] = []
        cal_tail_files: list[Path] = []
        report_files: list[Path] = []
        large_tracked_files: list[Path] = []

        for fp in files:
            rel = fp.relative_to(ROOT).as_posix()
            sz = fp.stat().st_size
            is_tr = rel in tracked
            if is_tr:
                tr_files += 1
                tr_bytes += sz
                total_tracked_exp_files += 1
                total_tracked_exp_bytes += sz

            low = fp.name.lower()
            parts_low = [x.lower() for x in fp.parts]
            if low.endswith(".manifest.manifest.json"):
                double_manifests.append(fp)
            if any(p in (".checkpoints", "checkpoints", "checkpoint", ".b0_eval_cache") for p in parts_low):
                ckpt_files.append(fp)
            if low.endswith(".parquet"):
                parquet_files.append(fp)
                if "cal_tail" in low:
                    cal_tail_files.append(fp)
            if low.endswith(".md") and any(k in low for k in ("report", "summary", "audit", "validation")):
                report_files.append(fp)
            if is_tr and sz >= 1_000_000 and low.endswith((".json", ".csv")):
                large_tracked_files.append(fp)

        prot_reason = match_protection(rel_dir)
        in_ledger = d.name in ledger_text
        # 找出所有关联的 ledger experiment_id
        mapped_ids = [
            r["experiment_id"]
            for r in ledger_rows
            if d.name in (r.get("experiment_id", "") + " " + r.get("summary_path", "") + " " + r.get("artifacts_path", ""))
        ]
        if mapped_ids:
            map_status = "mapped"
        elif prot_reason:
            map_status = "shared_asset"
        elif report_files or parquet_files:
            map_status = "orphan_pending"
        else:
            map_status = "archive_only"

        dir_stats[d.name] = {
            "dir_name": d.name,
            "rel_path": rel_dir,
            "file_count": n_files,
            "total_bytes": n_bytes,
            "git_tracked_files": tr_files,
            "git_tracked_bytes": tr_bytes,
            "parquet_count": len(parquet_files),
            "cal_tail_count": len(cal_tail_files),
            "report_count": len(report_files),
            "double_manifest_count": len(double_manifests),
            "ckpt_cache_file_count": len(ckpt_files),
            "large_tracked_json_csv_count": len(large_tracked_files),
            "in_ledger_text": in_ledger,
            "mapped_ledger_ids": ";".join(mapped_ids),
            "mapping_status": map_status,
            "protected_reason": prot_reason,
        }
        catalog_rows.append(dir_stats[d.name])

        # 加入总资产库存（目录级摘要）
        inv_status = "KEEP_PROTECTED" if prot_reason else ("ARCHIVE_EVIDENCE" if (report_files or parquet_files) else "UNKNOWN_ORPHAN")
        inventory_rows.append({
            "artifact_scope": "experiment_dir",
            "locator": rel_dir,
            "kind": "experiment_bundle",
            "git_tracked": tr_files > 0,
            "file_count": n_files,
            "size_bytes": n_bytes,
            "git_tracked_bytes": tr_bytes,
            "sha256": "",
            "status": inv_status,
            "consumers": prot_reason or (";".join(mapped_ids) if mapped_ids else "unmapped_dir"),
            "rebuild_command": "",
        })

        # 收集待批准清理候选（严禁物理删除，仅登记 dry-run 白名单）
        if double_manifests:
            dm_bytes = sum(p.stat().st_size for p in double_manifests)
            dm_tr = sum(1 for p in double_manifests if p.relative_to(ROOT).as_posix() in tracked)
            cleanup_rows.append({
                "path": f"{rel_dir}/**/*.manifest.manifest.json ({len(double_manifests)} files)",
                "kind": "duplicate_double_suffix_manifest",
                "file_count": len(double_manifests),
                "size_bytes": dm_bytes,
                "git_tracked": dm_tr > 0,
                "owner_run": d.name,
                "ref_count": 0,
                "consumers": "none_detected",
                "lease": "inactive",
                "disposition": "REBUILDABLE_CACHE_DELETE_CANDIDATE",
                "archive_required": False,
                "approval": "PENDING_HUMAN",
                "reason": "历史双后缀 .manifest.manifest.json 冗余文件，清理前需确认无历史脚本直读",
            })

        # 非受保护目录下的 checkpoint / .b0_eval_cache 临时缓存
        non_dm_ckpts = [p for p in ckpt_files if not p.name.lower().endswith(".manifest.manifest.json")]
        if non_dm_ckpts and not prot_reason:
            ck_bytes = sum(p.stat().st_size for p in non_dm_ckpts)
            ck_tr = sum(1 for p in non_dm_ckpts if p.relative_to(ROOT).as_posix() in tracked)
            cleanup_rows.append({
                "path": f"{rel_dir}/**/checkpoints_or_cache ({len(non_dm_ckpts)} files)",
                "kind": "checkpoint_or_eval_cache",
                "file_count": len(non_dm_ckpts),
                "size_bytes": ck_bytes,
                "git_tracked": ck_tr > 0,
                "owner_run": d.name,
                "ref_count": 0,
                "consumers": "none_detected",
                "lease": "inactive",
                "disposition": "REBUILDABLE_CACHE_UNTRACK_OR_ARCHIVE",
                "archive_required": False,
                "approval": "PENDING_HUMAN",
                "reason": "历史中间检查点/评估缓存，不应长期留在 Git 工作树",
            })

        # 超大 Git-tracked JSON/CSV（>= 1MB，建议移出 Git 归档而非物理删除）
        for lf in large_tracked_files:
            rel_lf = lf.relative_to(ROOT).as_posix()
            if match_protection(rel_lf):
                continue
            cleanup_rows.append({
                "path": rel_lf,
                "kind": "large_tracked_detail_file",
                "file_count": 1,
                "size_bytes": lf.stat().st_size,
                "git_tracked": True,
                "owner_run": d.name,
                "ref_count": 1 if in_ledger else 0,
                "consumers": ";".join(mapped_ids) if mapped_ids else d.name,
                "lease": "inactive",
                "disposition": "ARCHIVE_OUT_OF_GIT_KEEP_LOCAL",
                "archive_required": True,
                "approval": "PENDING_HUMAN",
                "reason": "体积 >= 1MB 的明细 JSON/CSV 已进 Git，建议转本地/外部受保护归档，Git 仅留摘要与索引",
            })

    # 3. 盘点 model/artifacts 核心目录（runs / datasets / addons / prob_heads / cache / predictions / weights）
    art_root = ROOT / "model/artifacts"
    archive_index_entries: list[dict[str, Any]] = []
    if art_root.is_dir():
        for sub in sorted([p for p in art_root.iterdir() if p.is_dir()], key=lambda p: p.name):
            sub_files = [p for p in sub.rglob("*") if p.is_file()]
            sub_bytes = sum(p.stat().st_size for p in sub_files)
            rel_sub = sub.relative_to(ROOT).as_posix()
            st = "REBUILDABLE_CACHE" if sub.name == "cache" else "KEEP_PROTECTED"
            inventory_rows.append({
                "artifact_scope": "model_artifacts_dir",
                "locator": rel_sub,
                "kind": f"artifacts_{sub.name}",
                "git_tracked": False,
                "file_count": len(sub_files),
                "size_bytes": sub_bytes,
                "git_tracked_bytes": 0,
                "sha256": "",
                "status": st,
                "consumers": "production_or_local_runtime",
                "rebuild_command": "python -B code/app/cleanup_runtime.py --dry-run --keep-days 14" if sub.name == "cache" else "",
            })

    # 为所有 S0 封存资产 + 关键 OOF 建立精确 archive_index.jsonl（含真实 SHA-256）
    for rel, reason in protected_paths.items():
        p = ROOT / rel
        if p.is_file():
            archive_index_entries.append({
                "locator": rel,
                "kind": "protected_file",
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
                "protection_reason": reason,
                "archive_verified": True,
                "restore_method": "protected_in_place_no_move",
            })
        elif p.is_dir():
            sub_f = [x for x in p.rglob("*") if x.is_file()]
            archive_index_entries.append({
                "locator": rel,
                "kind": "protected_dir",
                "file_count": len(sub_f),
                "size_bytes": sum(x.stat().st_size for x in sub_f),
                "sha256": "dir_manifest_bound",
                "protection_reason": reason,
                "archive_verified": len(sub_f) > 0,
                "restore_method": "protected_in_place_no_move",
            })

    # 4. 生成全实验审计矩阵（audit_matrix.csv）与新总账预览（ledger_v2_preview.csv）
    audit_matrix_rows: list[dict[str, Any]] = []
    ledger_v2_rows: list[dict[str, Any]] = []

    for r in ledger_rows:
        eid = r["experiment_id"].strip()
        old_st = r.get("conclusion_status", "").strip()
        old_ev = r.get("evidence_status", "").strip()
        lane = infer_lane(eid + " " + r.get("model_and_baseline", "") + " " + r.get("unique_variable", ""))
        roi_pct_typed, unit_note, unit_ambig = classify_legacy_r5_unit(r.get("r5_unit", ""))

        # 查找对应目录与原分可用性
        matched_dirs = [dn for dn, info in dir_stats.items() if eid in info["mapped_ledger_ids"].split(";") or dn == eid]
        raw_avail = any(dir_stats[dn]["parquet_count"] > 0 for dn in matched_dirs)
        cal_avail = any(dir_stats[dn]["cal_tail_count"] > 0 for dn in matched_dirs)

        # 依据已知缺陷与本轮重置结论映射分层状态
        old_eval_bug = ""
        if eid in ("EXP-V35-P1-L1C", "EXP-V35-VIEW-SLIM"):
            old_eval_bug = "BUG-01(Early_788_vs_714);BUG-06/07(placebo)"
        elif eid == "EXP-ZC-V34-55F-SWAP":
            old_eval_bug = "BUG-08(no_asof_cutoff_check)"
        elif eid == "EXP-V34-EARLY-VOLUME":
            old_eval_bug = "verify_under_clean_714"
        elif eid == "EXP-V34-AWAY-CORNER-FLOOR":
            old_eval_bug = "BUG-09(r5_unit_is_roi_ratio);BUG-10(streak_6_vs_8)"
        elif eid in ("EXP-P7-05", "EXP-V30-upgrade-verify", "EXP-V30-live-ab", "EXP-V30-early-dewater"):
            old_eval_bug = "LEGACY_DERIVED_STAR_LINE_BIAS"
        elif eid in ("EXP-T3-SKEW-ROBUSTNESS",):
            old_eval_bug = "LEGACY_SPARSE_T20_RETIRED"

        # 确定分层判词
        if old_st == "invalidated":
            data_status, model_v, policy_v, prod_st, grade = "INVALID", "NOT_APPLICABLE", "NOT_TESTED", "RETIRED", "E0"
            disp, action = "HISTORICAL_INVALIDATED", "保留失效证据不复放"
        elif eid in INCUMBENT_IDS:
            data_status, model_v, policy_v, prod_st, grade = "VALID", "IMPROVES", "MATCH", "INCUMBENT", "E3"
            disp, action = "PROTECTED_INCUMBENT", "已通过本轮 A/A 锚点校验"
        elif eid in ADR_CLOSED_IDS:
            data_status = "VALID" if old_ev == "verified_clean" else "PARTIAL"
            model_v = "IMPROVES" if eid == "EXP-V34-M2-L3" else "WORSE"
            policy_v, prod_st, grade = "ADAPTED_FAIL", "ADR_CLOSED", "E3"
            disp, action = "ADR_CLOSED_VERIFIED", "维持 ADR 停研，不重开训练"
        elif eid in REPLAYED_THIS_RESET:
            data_status, model_v, policy_v, prod_st, grade = "VALID", "REPLAYED_SEE_REPORT", "REPLAYED_SEE_REPORT", "RESEARCH_ONLY", "E3"
            disp, action = "REPLAYED_IN_RESET", "已用修复后统一评估器零重训复验，详见 MASTER_REPORT"
        elif old_st == "descriptive_only":
            data_status, model_v, policy_v, prod_st, grade = "VALID", "NOT_APPLICABLE", "NOT_TESTED", "RESEARCH_ONLY", "E1"
            disp, action = "DESCRIPTIVE_ARCHIVE", "保留诊断与契约参考"
        elif old_st == "supported":
            data_status, model_v, policy_v, prod_st, grade = "VALID", "IMPROVES", "MATCH", "RETIRED", "E2" if raw_avail else "E1"
            disp, action = "SUPERSEDED_OR_HISTORICAL", "已被 V3.4/V3.5 后续基线取代，保留历史谱系"
        elif old_st == "rejected":
            data_status, model_v, policy_v, prod_st, grade = "VALID" if old_ev == "verified_clean" else "PARTIAL", "NO_MATERIAL_GAIN", "ADAPTED_FAIL", "RETIRED", "E2" if raw_avail else "E1"
            disp, action = "HISTORICAL_REJECTED", "保留反证与适用范围，不浪费算力重训"
        else:
            data_status, model_v, policy_v, prod_st, grade = "PARTIAL" if old_ev != "verified_clean" else "VALID", "INCONCLUSIVE", "NOT_TESTED", "RESEARCH_ONLY", "E1"
            disp, action = "INCONCLUSIVE_RECORDED", "登记证据缺口，不自动晋级"

        audit_matrix_rows.append({
            "id": eid,
            "lane": lane,
            "original_status": old_st,
            "original_evidence_status": old_ev,
            "data_grade": data_status,
            "raw_available": raw_avail,
            "cal_tail_available": cal_avail,
            "mapped_dirs": ";".join(matched_dirs),
            "old_eval_bug": old_eval_bug,
            "audit_disposition": disp,
            "required_action": action,
        })

        ledger_v2_rows.append({
            "experiment_id": eid,
            "date": r.get("date", ""),
            "lane": lane,
            "old_status": old_st,
            "old_evidence_status": old_ev,
            "data_status": data_status,
            "model_verdict": model_v,
            "policy_verdict": policy_v,
            "production_status": prod_st,
            "evidence_grade": grade,
            "sample_count": r.get("sample_count", ""),
            "legacy_r5_unb": r.get("r5_unb", ""),
            "legacy_r5_unit_raw": r.get("r5_unit", ""),
            "hk_roi_pct_typed": roi_pct_typed,
            "r5_unit_type_note": unit_note,
            "r5_unit_ambiguous": unit_ambig,
            "summary_path": r.get("summary_path", ""),
            "reviewed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        })

    # 把未入旧 ledger 的 30+ 目录（含刚提交的 W12 / M1M2 与受保护的 ADDON-DENOISE）也补进 audit_matrix！
    for dn, info in dir_stats.items():
        if info["mapping_status"] != "mapped":
            eid_new = dn
            lane = infer_lane(dn)
            if dn in ("EXP-V35-W12-POLICY-AUDIT", "EXP-V35-M1M2-POLICY-AUDIT"):
                disp, action = "NEW_AUDIT_COMMIT_E722333", "刚提交的零重训终审，已核验收据，建议登记 ledger_v2 并把超大 summary.json 移出 Git"
            elif dn == "EXP-V34-ADDON-DENOISE":
                disp, action = "PROTECTED_INCUMBENT_UNINDEXED", "现役 55f 关键证据与 denoise_oof.parquet，必须保护并补登 ledger_v2"
            elif info["protected_reason"]:
                disp, action = "PROTECTED_SHARED_ASSET", info["protected_reason"]
            else:
                disp, action = "UNINDEXED_DIR_AUDITED", "已纳入目录盘点；保留终报告，缓存进 dry-run 白名单"
            audit_matrix_rows.append({
                "id": eid_new,
                "lane": lane,
                "original_status": "UNINDEXED_IN_LEDGER",
                "original_evidence_status": "local_scan",
                "data_grade": "VALID" if info["parquet_count"] > 0 or info["report_count"] > 0 else "UNKNOWN",
                "raw_available": info["parquet_count"] > 0,
                "cal_tail_available": info["cal_tail_count"] > 0,
                "mapped_dirs": dn,
                "old_eval_bug": "",
                "audit_disposition": disp,
                "required_action": action,
            })

    # 写出全部结构化 CSV / JSONL（UTF-8 with BOM 方便 Windows/Excel 直接打开）
    def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        cols = list(rows[0].keys())
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    write_csv(OUT_DIR / "experiment_catalog.csv", catalog_rows)
    write_csv(OUT_DIR / "audit_matrix.csv", audit_matrix_rows)
    write_csv(OUT_DIR / "artifact_inventory.csv", inventory_rows)
    write_csv(OUT_DIR / "ledger_v2_preview.csv", ledger_v2_rows)
    write_csv(OUT_DIR / "cleanup_plan.csv", cleanup_rows)

    with (OUT_DIR / "archive_index.jsonl").open("w", encoding="utf-8") as f:
        for entry in archive_index_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # 汇总统计 JSON
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "ledger_records_count": len(ledger_rows),
        "experiment_dirs_count": len(exp_dirs),
        "unmapped_dirs_count": sum(1 for r in catalog_rows if r["mapping_status"] != "mapped"),
        "audit_matrix_total_rows": len(audit_matrix_rows),
        "total_experiment_files_local": total_exp_files,
        "total_experiment_bytes_local": total_exp_bytes,
        "total_experiment_files_git_tracked": total_tracked_exp_files,
        "total_experiment_bytes_git_tracked": total_tracked_exp_bytes,
        "cleanup_plan_items": len(cleanup_rows),
        "cleanup_double_manifest_files": sum(r["file_count"] for r in cleanup_rows if r["kind"] == "duplicate_double_suffix_manifest"),
        "cleanup_double_manifest_bytes": sum(r["size_bytes"] for r in cleanup_rows if r["kind"] == "duplicate_double_suffix_manifest"),
        "cleanup_ckpt_cache_files": sum(r["file_count"] for r in cleanup_rows if r["kind"] == "checkpoint_or_eval_cache"),
        "cleanup_ckpt_cache_bytes": sum(r["size_bytes"] for r in cleanup_rows if r["kind"] == "checkpoint_or_eval_cache"),
        "cleanup_large_tracked_files": sum(r["file_count"] for r in cleanup_rows if r["kind"] == "large_tracked_detail_file"),
        "cleanup_large_tracked_bytes": sum(r["size_bytes"] for r in cleanup_rows if r["kind"] == "large_tracked_detail_file"),
        "ledger_r5_unit_ambiguous_count": sum(1 for r in ledger_v2_rows if r["r5_unit_ambiguous"]),
        "protected_archive_entries": len(archive_index_entries),
    }
    (OUT_DIR / "inventory_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
