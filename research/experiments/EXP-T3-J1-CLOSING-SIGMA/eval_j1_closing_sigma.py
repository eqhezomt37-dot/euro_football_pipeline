"""硬终盘 J1 σ 扫频 Stage-1（seed=42）完整北极星只读汇总，直接复用 scripts/eval_benchmark.py。"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = Path(__file__).resolve().parent
RAW_DIR = EXP_DIR / "raw_oof"
SUMMARY_PATH = EXP_DIR / "summary.json"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import eval_benchmark as eb  # noqa: E402


def main() -> int:
    t0 = time.perf_counter()
    active = json.loads(eb.ACTIVE_PATH.read_text(encoding="utf-8-sig"))
    specs = eb._variant_specs(active)
    watch = frozenset(active.get("watchlist_only_markets") or [])

    arm_defs = [
        ("J1_2seed_prod", eb.J1_OOF_DIR, eb.J1_NAME, 0.008, "2-seed(42,2024)"),
        ("J1_s008_seed42", RAW_DIR, "J1_s008_seed42", 0.008, "1-seed(42)"),
        ("J1_s020_seed42", RAW_DIR, "J1_s020_seed42", 0.020, "1-seed(42)"),
        ("J1_s035_seed42", RAW_DIR, "J1_s035_seed42", 0.035, "1-seed(42)"),
    ]

    replayed: dict[str, dict[str, Any]] = {}
    print(f"[0/{len(arm_defs)}] 开始读取 4 组硬终盘 36 窗 OOF（复用 eval_benchmark 口径）", flush=True)
    for idx, (label, oof_dir, name, sigma, seed_tag) in enumerate(arm_defs, 1):
        step_t0 = time.perf_counter()
        oof = eb.replay_oof(oof_dir, name, eb.J1_DS, "live_j1")
        r5_pool = eb._r5_pool(oof, active)
        active_weeks, season_weeks, effective_matches = eb._week_context(r5_pool)
        base = r5_pool.loc[r5_pool["hk_odds"].astype(float).ge(float(active.get("min_hk", 0.76)))].copy()
        selected = eb._select_variants(base, active, specs, prepared=True)
        replayed[label] = {
            "sigma": sigma,
            "seed_tag": seed_tag,
            "oof_dir": str(oof_dir.relative_to(ROOT)).replace("\\", "/"),
            "name": name,
            "r5_pool": r5_pool,
            "base": base,
            "active_weeks": active_weeks,
            "season_weeks": season_weeks,
            "effective_matches": effective_matches,
            "selected": selected,
            "baseline_picks": selected["+zpen_0.30"],
        }
        dt = time.perf_counter() - step_t0
        print(f"[{idx}/{len(arm_defs)}] {label} 载入完成 ({dt:.1f}s)", flush=True)

    prod_picks = replayed["J1_2seed_prod"]["baseline_picks"]
    s008_picks = replayed["J1_s008_seed42"]["baseline_picks"]
    prod_k_dev = int(prod_picks["season"].astype(str).isin(eb.DEV_SEASONS).sum())
    prod_k_ref = int(prod_picks["season"].astype(str).eq(eb.REFERENCE_SEASON).sum())
    s008_k_dev = int(s008_picks["season"].astype(str).isin(eb.DEV_SEASONS).sum())
    s008_k_ref = int(s008_picks["season"].astype(str).eq(eb.REFERENCE_SEASON).sum())

    # 汇总各组完整北极星、同 seed 对照与 2-seed 锚点对照。
    arms_out: dict[str, Any] = {}
    for label, ctx in replayed.items():
        base = ctx["base"]
        aw, sw = ctx["active_weeks"], ctx["season_weeks"]
        picks = ctx["baseline_picks"]
        metrics = eb._report_metrics(picks, aw, sw, s008_picks)
        metrics["diff_rbp_vs_s008"] = eb.diff_rbp(s008_picks, picks)
        metrics["diff_rbp_vs_prod2s"] = eb.diff_rbp(prod_picks, picks)

        ablations = eb.plugin_ablation(
            ctx["r5_pool"], active, base=base, active_weeks=aw, season_weeks=sw, gate_scan=True
        )
        # 严格等量 Top-K：分别锁死到同 seed 基准 s008 与 2-seed 线上锚点 prod。
        tk_s008 = eb._select_variants(
            base, active, [("+zpen_0.30", "score_zpen_030", watch), ("+zpen_0.15", "score_zpen_015", watch)],
            score_min=-float("inf"), topk={"dev": s008_k_dev, "ref": s008_k_ref}, prepared=True
        )
        tk_prod = eb._select_variants(
            base, active, [("+zpen_0.30", "score_zpen_030", watch), ("+zpen_0.15", "score_zpen_015", watch)],
            score_min=-float("inf"), topk={"dev": prod_k_dev, "ref": prod_k_ref}, prepared=True
        )
        arms_out[label] = {
            "sigma": ctx["sigma"],
            "seed_tag": ctx["seed_tag"],
            "oof_dir": ctx["oof_dir"],
            "name": ctx["name"],
            "metrics_zpen030": metrics,
            "metrics_zpen015": {
                **eb._report_metrics(ctx["selected"]["+zpen_0.15"], aw, sw, replayed["J1_s008_seed42"]["selected"]["+zpen_0.15"]),
                "diff_rbp_vs_prod2s_z030": eb.diff_rbp(prod_picks, ctx["selected"]["+zpen_0.15"]),
            },
            "topk_vs_s008": {
                "k_dev": s008_k_dev,
                "k_ref": s008_k_ref,
                "+zpen_0.30": eb._report_metrics(tk_s008["+zpen_0.30"], aw, sw, s008_picks),
                "+zpen_0.15": eb._report_metrics(tk_s008["+zpen_0.15"], aw, sw, s008_picks),
            },
            "topk_vs_prod2s": {
                "k_dev": prod_k_dev,
                "k_ref": prod_k_ref,
                "+zpen_0.30": eb._report_metrics(tk_prod["+zpen_0.30"], aw, sw, prod_picks),
                "+zpen_0.15": eb._report_metrics(tk_prod["+zpen_0.15"], aw, sw, prod_picks),
            },
            "slices_zpen030": eb.slice_report(picks, aw, sw),
            "drift_zpen030": eb.season_drift(ctx["r5_pool"], picks, sw),
            "ablations_and_gates": ablations,
        }

    summary = {
        "experiment": "EXP-T3-J1-CLOSING-SIGMA",
        "dataset": "model/artifacts/datasets/big5_v32_dataset.parquet",
        "stage": "Stage-1 single-seed (seed=42) screening vs J1_2seed_prod",
        "zpen_max_abs_error": dict(eb.ZPEN_MAX_ABS_ERROR),
        "topk_targets": {
            "s008_seed42": {"dev": s008_k_dev, "ref": s008_k_ref},
            "prod_2seed": {"dev": prod_k_dev, "ref": prod_k_ref},
        },
        "arms": arms_out,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[完成] 汇总写入 {SUMMARY_PATH}，耗时 {summary['elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
