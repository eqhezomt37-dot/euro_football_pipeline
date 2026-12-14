"""招式 1（1000x 零训练 σ 风向探针）：用现成 4 档 36 窗硬终盘 OOF 连续混合扫参。

只读复用：
- σ=0.000：EXP-V33-ODDS-SHIFT/raw_oof/CLOSING_on_CLOSING（2-seed & comp__0 seed=42）
- σ=0.008：现役 J1_CLOSING_on_CLOSING（2-seed）与 EXP-T3-J1-CLOSING-SIGMA/raw_oof/J1_s008_seed42
- σ=0.020 / 0.035：EXP-T3-J1-CLOSING-SIGMA/raw_oof/J1_s020_seed42 & J1_s035_seed42
在 V3.4 临盘新口径（zpen=0.15 @ 1.82）下用标准 15 列 + 等量 Top-K 瞬间探明 σ 最优区间与多 σ 融合增益。
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "code"))

import eval_benchmark as eb  # noqa: E402
from model.core.raw_oof_store import RawOOFStore, combine_view_family_duals, compute_ref_scales_from_duals  # noqa: E402

OLD_SIGMA_RAW = ROOT / "research/experiments/EXP-T3-J1-CLOSING-SIGMA/raw_oof"
ODDS_SHIFT_RAW = ROOT / "research/experiments/EXP-V33-ODDS-SHIFT/raw_oof"
REPORT_PATH = EXP_DIR / "blend_probe_report.md"


def _replay_comp0_z015(oof_dir: Path, name: str, *, base_meta_frame: pd.DataFrame) -> np.ndarray:
    """只读提取多组件 RawOOFStore 的第 0 组件（seed=42），计算同源 zpen=0.15 分数。"""
    store = RawOOFStore(oof_dir)
    wids = sorted(store.list_windows(name))
    parts: list[pd.DataFrame] = []
    for wid in wids:
        stored = store.load_window_raw(name, wid)
        meta, valid, cal = stored["metadata"], stored["valid_raw"], stored["cal_tail_raw"]
        comp = meta["components"][0]
        views = comp["views"]
        fw = comp["family_weights"]
        prefix = "comp__0__"
        va_duals = {(v, f): valid[f"{prefix}{v}__{f}"].to_numpy(dtype=float) for v in views for f in fw}
        cal_duals = {(v, f): cal[f"{prefix}{v}__{f}"].to_numpy(dtype=float) for v in views for f in fw}
        scales = compute_ref_scales_from_duals(cal, cal_duals, views, fw, cal_rounds=meta.get("cal_rounds"))
        raw = combine_view_family_duals(valid, va_duals, views, fw, ref_scales=scales, zpen_gamma=0.0, mkt_zcal=False)
        pen = combine_view_family_duals(valid, va_duals, views, fw, ref_scales=scales, zpen_gamma=1.0, mkt_zcal=False)
        z015 = raw - 0.15 * (raw - pen)
        sub = valid[["match_id", "market_key", "side_tag", "line"]].copy()
        sub["match_id"] = pd.to_numeric(sub["match_id"], errors="raise").astype("int64")
        sub["_k"] = eb._bet_keys(sub)
        sub["score_z015"] = z015
        parts.append(sub[["_k", "score_z015"]])
    df = pd.concat(parts, ignore_index=True)
    base_keys = pd.DataFrame({"_k": eb._bet_keys(base_meta_frame)})
    merged = base_keys.merge(df, on="_k", how="left", validate="one_to_one")
    return merged["score_z015"].to_numpy(dtype=float)


def _align_score(base_frame: pd.DataFrame, other_frame: pd.DataFrame, col: str) -> np.ndarray:
    left = pd.DataFrame({"_k": eb._bet_keys(base_frame)})
    right = pd.DataFrame({"_k": eb._bet_keys(other_frame), col: other_frame[col].to_numpy(dtype=float)})
    merged = left.merge(right, on="_k", how="left", validate="one_to_one")
    return merged[col].to_numpy(dtype=float)


def main() -> int:
    t0 = time.perf_counter()
    active = json.loads(eb.ACTIVE_PATH.read_text(encoding="utf-8-sig"))
    watch = frozenset(active.get("watchlist_only_markets") or [])

    print("[0/5] 开始读取现成 4 档硬终盘 OOF（零训练）", flush=True)
    oof_s008 = eb.replay_oof(OLD_SIGMA_RAW, "J1_s008_seed42", eb.J1_DS, "live_j1")
    oof_s020 = eb.replay_oof(OLD_SIGMA_RAW, "J1_s020_seed42", eb.J1_DS, "live_j1")
    oof_s035 = eb.replay_oof(OLD_SIGMA_RAW, "J1_s035_seed42", eb.J1_DS, "live_j1")
    oof_s000_2s = eb.replay_oof(ODDS_SHIFT_RAW, "CLOSING_on_CLOSING", eb.J1_DS, "live_j1")
    oof_s008_2s = eb.replay_oof(eb.J1_OOF_DIR, eb.J1_NAME, eb.J1_DS, "live_j1")

    r5 = eb._r5_pool(oof_s008, active)
    aw, sw, _ = eb._week_context(r5)
    base = r5.loc[r5["hk_odds"].astype(float).ge(float(active.get("min_hk", 0.76)))].copy().reset_index(drop=True)

    # 严格对齐全部 4 档 seed=42 与 2 档 2-seed 分数，并取严格公共宇宙（仅剔除 CLOSING_on_CLOSING 缺失的 1 场 12 条派生线）
    base["s000"] = _replay_comp0_z015(ODDS_SHIFT_RAW, "CLOSING_on_CLOSING", base_meta_frame=base)
    base["s008"] = base["score_zpen_015"].to_numpy(dtype=float)
    base["s020"] = _align_score(base, oof_s020, "score_zpen_015")
    base["s035"] = _align_score(base, oof_s035, "score_zpen_015")
    base["p000_2s"] = _align_score(base, oof_s000_2s, "score_zpen_015")
    base["p008_2s"] = _align_score(base, oof_s008_2s, "score_zpen_015")
    common_mask = np.isfinite(base[["s000", "s008", "s020", "s035", "p000_2s", "p008_2s"]].to_numpy(dtype=float)).all(axis=1)
    dropped = int((~common_mask).sum())
    if dropped > 20:
        raise ValueError(f"公共宇宙缺失行数异常：{dropped}")
    base = base.loc[common_mask].copy().reset_index(drop=True)
    print(f"[对齐] 公共宇宙 {len(base)} 行（剔除旧底表缺失 {dropped} 行）", flush=True)

    # 构造同 seed=42 连续混合点
    single_seed_specs = [
        ("σ=0.000 (无抖动)", base["s000"]),
        ("混 75%·0.000 + 25%·0.008 (~0.002)", 0.75 * base["s000"] + 0.25 * base["s008"]),
        ("混 50%·0.000 + 50%·0.008 (~0.004)", 0.50 * base["s000"] + 0.50 * base["s008"]),
        ("混 25%·0.000 + 75%·0.008 (~0.006)", 0.25 * base["s000"] + 0.75 * base["s008"]),
        ("σ=0.008 (现役基准 seed=42)", base["s008"]),
        ("混 75%·0.008 + 25%·0.020 (~0.011)", 0.75 * base["s008"] + 0.25 * base["s020"]),
        ("混 50%·0.008 + 50%·0.020 (~0.014)", 0.50 * base["s008"] + 0.50 * base["s020"]),
        ("混 25%·0.008 + 75%·0.020 (~0.017)", 0.25 * base["s008"] + 0.75 * base["s020"]),
        ("σ=0.020 (大抖动)", base["s020"]),
        ("σ=0.035 (强抖动)", base["s035"]),
    ]

    two_seed_specs = [
        ("2-seed σ=0.000 (无抖动)", base["p000_2s"]),
        ("2-seed 混 50%·0.000 + 50%·0.008", 0.50 * base["p000_2s"] + 0.50 * base["p008_2s"]),
        ("2-seed 混 25%·0.000 + 75%·0.008", 0.25 * base["p000_2s"] + 0.75 * base["p008_2s"]),
        ("2-seed σ=0.008 (V3.4 临盘主推)", base["p008_2s"]),
    ]

    lines: list[str] = [
        "# EXP-V34-J1-SIGMA-BRACKET 招式 1：现成四档 σ 零训练连续混合探针（V3.4 口径 `zpen=0.15 @ 1.82`）",
        "",
        "- **用途**：零训练 1000x 极速探明最优 `σ` 风向（往更小还是更大走），并检验多 `σ` 混合是否自带降方差增益。",
        "- **评估主尺**：按全维临盘产品口径，以 **纯 `unit` + 不败率 / 连黑 / 纯 `unit` 回撤** 为先，实水 `PnL / ROI` 作护栏。",
        "",
        "## 一、同 `seed=42` 连续光谱（`σ = 0.000 → 0.035`，门槛 `1.82`）",
        "",
    ]

    for i, (_, arr) in enumerate(single_seed_specs):
        base[f"m_{i}"] = arr
    s008_picks = eb._select_variants(base, active, [("ref", "s008", watch)], score_min=1.82, prepared=True)["ref"]
    k_dev = int(s008_picks["season"].astype(str).isin(eb.DEV_SEASONS).sum())
    k_ref = int(s008_picks["season"].astype(str).eq(eb.REFERENCE_SEASON).sum())

    rows_main: list[tuple[str, dict[str, Any]]] = []
    rows_tk: list[tuple[str, dict[str, Any]]] = []
    for i, (label, _) in enumerate(single_seed_specs):
        col = f"m_{i}"
        p = eb._select_variants(base, active, [("x", col, watch)], score_min=1.82, prepared=True)["x"]
        tk = eb._select_variants(
            base, active, [("tk", col, watch)], score_min=-float("inf"), topk={"dev": k_dev, "ref": k_ref}, prepared=True
        )["tk"]
        is_ref = label == "σ=0.008 (现役基准 seed=42)"
        rows_main.append((label, eb._report_metrics(p, aw, sw, None if is_ref else s008_picks)))
        rows_tk.append((f"{label} Top-K", eb._report_metrics(tk, aw, sw, None if is_ref else s008_picks)))

    lines.extend(eb._std15_table(rows_main))
    lines.extend(["", f"### 等量 Top-K 对照（统一取 Dev {k_dev} 单 / 26-27 {k_ref} 单）", ""])
    lines.extend(eb._std15_table(rows_tk))
    lines.extend(["", "## 二、现役 2-seed 实测对照（`σ=0.000` × `σ=0.008` 混合，门槛 `1.82`）", ""])

    for i, (_, arr) in enumerate(two_seed_specs):
        base[f"p_{i}"] = arr
    p008_picks = eb._select_variants(base, active, [("ref", "p008_2s", watch)], score_min=1.82, prepared=True)["ref"]
    pk_dev = int(p008_picks["season"].astype(str).isin(eb.DEV_SEASONS).sum())
    pk_ref = int(p008_picks["season"].astype(str).eq(eb.REFERENCE_SEASON).sum())
    rows_2s: list[tuple[str, dict[str, Any]]] = []
    rows_2s_tk: list[tuple[str, dict[str, Any]]] = []
    for i, (label, _) in enumerate(two_seed_specs):
        col = f"p_{i}"
        p = eb._select_variants(base, active, [("x", col, watch)], score_min=1.82, prepared=True)["x"]
        tk = eb._select_variants(
            base, active, [("tk", col, watch)], score_min=-float("inf"), topk={"dev": pk_dev, "ref": pk_ref}, prepared=True
        )["tk"]
        is_ref = label == "2-seed σ=0.008 (V3.4 临盘主推)"
        rows_2s.append((label, eb._report_metrics(p, aw, sw, None if is_ref else p008_picks)))
        rows_2s_tk.append((f"{label} Top-K", eb._report_metrics(tk, aw, sw, None if is_ref else p008_picks)))
    lines.extend(eb._std15_table(rows_2s))
    lines.extend(["", f"### 2-seed 等量 Top-K 对照（统一取 Dev {pk_dev} 单 / 26-27 {pk_ref} 单）", ""])
    lines.extend(eb._std15_table(rows_2s_tk))
    lines.append("")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"[完成] 零训练 σ 混合探针报告写入：{REPORT_PATH}，总耗时 {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
