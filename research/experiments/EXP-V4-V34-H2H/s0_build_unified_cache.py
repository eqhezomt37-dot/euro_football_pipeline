"""Stage 0: H00 资产盘点与 V3.4/V4 统一只读缓存底表构建（0-fit）。

运行方式（在独立 worktree 根目录执行，无 sys.path.insert）：
  $env:PYTHONPATH='D:\\euro_football_pipeline_v34_h2h;D:\\euro_football_pipeline_v34_h2h\\code'
  python -B -u research/experiments/EXP-V4-V34-H2H/s0_build_unified_cache.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import ctypes
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from model.core.raw_oof_store import (
    RawOOFStore,
    combine_spec_component_scores,
    combine_view_family_duals,
    compute_ref_scales_from_duals,
)
from model.core.selector import SelectorPolicy, select_official_picks
from products.policy import is_derived_corner_mask
from products.settlement import settlement_pnl

# 只读共享主仓库大资产；所有新产物严格隔离写入独立 worktree 的 artifacts/m3_v34_h2h/。
MAIN_ROOT = Path(r"D:\euro_football_pipeline")
WT_ROOT = Path(__file__).resolve().parents[3]
OUT_ROOT = WT_ROOT / "artifacts" / "m3_v34_h2h"
CACHE_DIR = OUT_ROOT / "cache"

DEV_SEASONS = ("2023-24", "2024-25", "2025-26")
ALL_VIEWS = ("L6d", "L6c", "L3c", "L7d", "L1c", "Lfh")
ALL_FAMILIES = ("lin_reg", "cls_bt", "krr_nys", "lgb_reg", "xgb_reg", "lgb_cls")
TREE_FAMILIES = ("lgb_reg", "xgb_reg", "lgb_cls")
LINEAR_KERNEL_FAMILIES = ("lin_reg", "cls_bt", "krr_nys")

WEIGHT_EQ6 = {fam: 1.0 for fam in ALL_FAMILIES}
WEIGHT_TREE75 = {
    "lgb_reg": 0.25,
    "xgb_reg": 0.25,
    "lgb_cls": 0.25,
    "lin_reg": 1.0 / 12.0,
    "cls_bt": 1.0 / 12.0,
    "krr_nys": 1.0 / 12.0,
}

CONTRACT_KEY = ["match_id", "market_key", "side_tag", "line", "is_half", "is_star"]
P5_COLS = ["p_loss", "p_half_loss", "p_push", "p_half_win", "p_win"]

ASSET_SPECS: dict[str, dict[str, Any]] = {
    # V3.4 资产
    "v34_active_json": {
        "track": "V3.4",
        "category": "policy_config",
        "path": MAIN_ROOT / "model/registry/deployments/active.json",
        "reuse": "只读参考现役配置，严禁修改",
    },
    "v34_early_raw_oof_dir": {
        "track": "V3.4_Early",
        "category": "raw_oof_store",
        "path": MAIN_ROOT / "research/experiments/EXP-V33-CLEAN-REBASE/raw_oof_early/CLEAN_EARLY_1900",
        "reuse": "36 窗逐组件原始 OOF（仅用 31 Dev 窗），可零重训还原 F1_tree75 与 6 视角 × 6 族分解",
    },
    "v34_early_dataset": {
        "track": "V3.4_Early",
        "category": "training_dataset",
        "path": MAIN_ROOT / "model/artifacts/datasets/big5_v32_early1900_dataset.parquet",
        "reuse": "只读补充 league 与 team_played_min 等字段",
    },
    "v34_live_j1_raw_oof_dir": {
        "track": "V3.4_Live_J1",
        "category": "raw_oof_store",
        "path": MAIN_ROOT / "research/experiments/EXP-V33-ODDS-SHIFT/raw_oof_j1/J1_CLOSING_on_CLOSING",
        "reuse": "36 窗逐组件 J1 代理原始 OOF（仅用 31 Dev 窗），非严格 T-20",
    },
    "v34_live_dataset": {
        "track": "V3.4_Live_J1",
        "category": "training_dataset",
        "path": MAIN_ROOT / "model/artifacts/datasets/big5_v32_dataset.parquet",
        "reuse": "只读补充 league 与 team_played_min 等字段",
    },
    "v34_early_picks_ref": {
        "track": "V3.4_Early",
        "category": "official_picks_ref",
        "path": MAIN_ROOT / "artifacts/m3_mic/agent_m/dev_early_picks.csv",
        "reuse": "用于校验 V3.4 Early 714 单零误差对账",
    },
    "v34_live_picks_ref": {
        "track": "V3.4_Live_J1",
        "category": "official_picks_ref",
        "path": MAIN_ROOT / "artifacts/m3_mic/agent_m/dev_live_picks.csv",
        "reuse": "用于校验 V3.4 Live J1 1,382 单零误差对账",
    },
    # V4 资产
    "v4_early_clean_ds": {
        "track": "V4_Early",
        "category": "training_dataset",
        "path": MAIN_ROOT / "artifacts/m3_d0_clean/rb_v1_clean/big5_early_dev_clean.parquet",
        "reuse": "M3-D0 清洗包，含 19:00 快照特征与赛果",
    },
    "v4_early_oof_b04b": {
        "track": "V4_Early",
        "category": "oof_predictions",
        "path": MAIN_ROOT / "artifacts/m3_batch4_v1/kaggle_run/b4_cpu_early/b4_cpu_early/big5_early_B04_B_5state_init_score.parquet",
        "reuse": "31 Dev 窗 5 种子 LGBM 理论五态先验残差 OOF",
    },
    "v4_early_oof_b04c_xgb": {
        "track": "V4_Early",
        "category": "oof_predictions",
        "path": MAIN_ROOT / "artifacts/m3_batch4_v1/colab_run/b4_gpu_early/big5_early_B04_C_hist_freq_prior_resid_xgb.parquet",
        "reuse": "31 Dev 窗 5 种子 XGB 历史频次先验残差 OOF",
    },
    "v4_live_j1_clean_ds": {
        "track": "V4_Live_J1",
        "category": "training_dataset",
        "path": MAIN_ROOT / "artifacts/m3_d0_clean/rb_v1_clean/big5_live_dev_clean.parquet",
        "reuse": "Live J1 代理清洗底表（用于与 V3.4 Live J1 做同口径 H02 公平交叉实验）",
    },
    "v4_live_j1_oof_b04b": {
        "track": "V4_Live_J1",
        "category": "oof_predictions",
        "path": MAIN_ROOT / "artifacts/m3_batch4_v1/live_turbo_run/local_9arms/big5_live_B04_B_5state_init_score.parquet",
        "reuse": "Live J1 代理 31 Dev 窗 5 种子 LGBM OOF（与 V3.4 Live J1 严格同报价时点）",
    },
    "v4_live_j1_oof_b04c_xgb": {
        "track": "V4_Live_J1",
        "category": "oof_predictions",
        "path": MAIN_ROOT / "artifacts/m3_batch4_v1/colab_run/b4_gpu_live/big5_live_B04_C_hist_freq_prior_resid_xgb.parquet",
        "reuse": "Live J1 代理 31 Dev 窗 5 种子 XGB OOF（与 V3.4 Live J1 严格同报价时点）",
    },
    "v4_live_t20_clean_ds": {
        "track": "V4_Live_T20",
        "category": "training_dataset",
        "path": MAIN_ROOT / "artifacts/m3_final_val/t20_pack/big5_live_dev_clean.parquet",
        "reuse": "严格 T-20 重建清洗底表",
    },
    "v4_live_t20_oof_b04b": {
        "track": "V4_Live_T20",
        "category": "oof_predictions",
        "path": MAIN_ROOT / "artifacts/m3_final_val/local_t20_lgbm/big5_live_B04_B_5state_init_score.parquet",
        "reuse": "严格 T-20 31 Dev 窗 5 种子 LGBM OOF",
    },
    "v4_live_t20_oof_b04c_xgb": {
        "track": "V4_Live_T20",
        "category": "oof_predictions",
        "path": MAIN_ROOT / "artifacts/m3_final_val/cloud_out/t20_xgb/big5_live_B04_C_hist_freq_prior_resid_xgb.parquet",
        "reuse": "严格 T-20 31 Dev 窗 5 种子 XGB OOF",
    },
    "v4_live_candidate_bundle": {
        "track": "V4_Live_T20",
        "category": "frozen_candidate_weights",
        "path": MAIN_ROOT / "artifacts/m3_strategy_conv/track_f/candidate_live/model_manifest.json",
        "reuse": "严格 <2026-07-01 的 Live 10-fit 候选冻结资产（非逐窗历史权重）",
    },
    "v4_track_s_summary": {
        "track": "V4_Evidence",
        "category": "existing_receipt",
        "path": MAIN_ROOT / "artifacts/m3_strategy_conv/track_s/track_s_summary.json",
        "reuse": "既有 Track S CAP4/S2/S-CAP 机器回执（可交叉核验）",
    },
    "v4_track_r_summary": {
        "track": "V4_Evidence",
        "category": "existing_receipt",
        "path": MAIN_ROOT / "artifacts/m3_strategy_conv/track_r/track_r_summary.json",
        "reuse": "既有 Track R 机器回执（可交叉核验）",
    },
}


def set_below_normal() -> None:
    if os.name != "nt":
        return
    try:
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.SetPriorityClass.restype = ctypes.c_int
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_sales_day(kickoff_utc: pd.Series) -> pd.Series:
    ts = pd.to_datetime(kickoff_utc, utc=True, format="mixed")
    # 销售日按北京时间 12:00 切日，等价于 UTC 04:00 切日（kickoff_utc - 4h 的日期）
    return (ts.dt.tz_convert("Asia/Shanghai") - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d")


def compute_v34_window_scores(
    valid: pd.DataFrame,
    cal: pd.DataFrame,
    metadata: dict[str, Any],
    views: tuple[str, ...],
    family_weights: dict[str, float],
    gamma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """严格按官方 RawOOFStore 合同合成双 seed 原始分与单位 zpen 扣分。"""
    raw_parts: list[tuple[float, np.ndarray]] = []
    pen_parts: list[tuple[float, np.ndarray]] = []
    cal_rounds = metadata.get("cal_rounds")

    for idx, comp in enumerate(metadata["components"]):
        w = float(comp["weight"])
        vlist = list(views)
        va_duals = {
            (v, f): valid[f"comp__{idx}__{v}__{f}"].to_numpy(dtype=float)
            for v in vlist
            for f in family_weights
        }
        cal_duals = {
            (v, f): cal[f"comp__{idx}__{v}__{f}"].to_numpy(dtype=float)
            for v in vlist
            for f in family_weights
        }
        scales = compute_ref_scales_from_duals(
            cal, cal_duals, vlist, family_weights, cal_rounds=cal_rounds
        )
        bundle = combine_view_family_duals(
            valid, va_duals, vlist, family_weights, scales,
            zpen_gamma=1.0, mkt_zcal=False, return_bundle=True,
        )
        raw_parts.append((w, bundle["score_raw_odd"]))
        pen_parts.append((w, bundle["peer_conflict_penalty"]))

    raw = combine_spec_component_scores(raw_parts)
    pen = combine_spec_component_scores(pen_parts)
    return raw, raw - gamma * pen


def build_v34_full_oof(
    lane: str,
    oof_dir: Path,
    arm_name: str,
    ds_path: Path,
    family_weights: dict[str, float],
    gamma: float,
) -> pd.DataFrame:
    """逐窗重建 V3.4 Dev 31 窗全候选评分 + 6 单视角 + LOO + 树族/线核族分。"""
    store = RawOOFStore(oof_dir)
    windows = sorted(store.list_windows(arm_name))
    ds = pd.read_parquet(ds_path, columns=["match_id", "team_played_min", "league"]).drop_duplicates("match_id")
    ds["match_id"] = pd.to_numeric(ds["match_id"], errors="raise").astype(np.int64)

    frames: list[pd.DataFrame] = []
    t0 = time.perf_counter()
    print(f"[0/{len(windows)}] 重建 V3.4 {lane} 全候选 OOF + 多视角分解 ({arm_name})", flush=True)
    for i, win in enumerate(windows, 1):
        rec = store.load_window_raw(arm_name, win)
        meta, valid, cal = rec["metadata"], rec["valid_raw"], rec["cal_tail_raw"]
        dev_mask = valid["season"].isin(DEV_SEASONS).to_numpy(dtype=bool)
        if not dev_mask.any():
            continue

        base_cols = [c for c in valid.columns if not c.startswith("comp__")]
        df = valid.loc[dev_mask, base_cols].copy()
        df["window_id"] = win

        # 完整 V3.4 评分
        raw, score_zpen = compute_v34_window_scores(valid, cal, meta, ALL_VIEWS, family_weights, gamma)
        df["v34_score_raw"] = raw[dev_mask]
        df["v34_score_zpen"] = score_zpen[dev_mask]
        df["v34_unit_pen"] = ((raw - score_zpen) / gamma)[dev_mask] if gamma > 0 else 0.0

        # 6 个单视角独立分（均用同一组 family_weights，不含 zpen 与含 zpen）
        for v in ALL_VIEWS:
            v_raw, v_zp = compute_v34_window_scores(valid, cal, meta, (v,), family_weights, gamma)
            df[f"view_{v}_raw"] = v_raw[dev_mask]
            df[f"view_{v}_zpen"] = v_zp[dev_mask]
            # LOO：去掉该视角后的 5 视角融合分
            loo_views = tuple(x for x in ALL_VIEWS if x != v)
            loo_raw, loo_zp = compute_v34_window_scores(valid, cal, meta, loo_views, family_weights, gamma)
            df[f"loo_no_{v}_zpen"] = loo_zp[dev_mask]

        # 树族 vs 线性/核族（全 6 视角）
        w_tree = {f: family_weights[f] for f in TREE_FAMILIES}
        w_lk = {f: family_weights[f] for f in LINEAR_KERNEL_FAMILIES}
        _, tree_zp = compute_v34_window_scores(valid, cal, meta, ALL_VIEWS, w_tree, gamma)
        _, lk_zp = compute_v34_window_scores(valid, cal, meta, ALL_VIEWS, w_lk, gamma)
        df["fam_tree_zpen"] = tree_zp[dev_mask]
        df["fam_linkern_zpen"] = lk_zp[dev_mask]

        # 4 正交视角（EXP-V35-VIEW-SLIM: L3c+L7d+Lfh+L1c）对照
        _, v4o_zp = compute_v34_window_scores(valid, cal, meta, ("L3c", "L7d", "Lfh", "L1c"), family_weights, gamma)
        df["views_4ortho_zpen"] = v4o_zp[dev_mask]

        frames.append(df)
        if i in (1, 10, 20, 31, len(windows)):
            el = time.perf_counter() - t0
            eta = el * (len(windows) - i) / max(i, 1)
            print(f"[{i}/{len(windows)}] V3.4 {lane} {win} 已耗时 {el:.1f}s，预计剩余 {eta:.1f}s", flush=True)

    full = pd.concat(frames, ignore_index=True)
    full["match_id"] = pd.to_numeric(full["match_id"], errors="raise").astype(np.int64)
    full["is_half"] = pd.to_numeric(full["is_half"], errors="raise").astype(np.int64)
    full["is_star"] = pd.to_numeric(full["is_star"], errors="raise").astype(np.int64)
    full["line"] = pd.to_numeric(full["line"], errors="raise").astype(float)
    full["hk_odds"] = pd.to_numeric(full["hk_odds"], errors="raise").astype(float)
    full["unit"] = pd.to_numeric(full["unit"], errors="raise").astype(float)
    full["y_unb"] = pd.to_numeric(full["y_unb"], errors="coerce").astype(float)
    full = full.merge(ds, on="match_id", how="left", validate="many_to_one")
    full["round_no"] = pd.to_numeric(full["team_played_min"], errors="coerce") + 1
    full["sales_day"] = make_sales_day(full["kickoff_utc"])
    full["water"] = settlement_pnl(full["unit"].to_numpy(dtype=float), full["hk_odds"].to_numpy(dtype=float))
    return full


def verify_v34_picks_parity(v34_df: pd.DataFrame, ref_csv: Path, active: dict[str, Any], lane: str) -> dict[str, Any]:
    """用官方 select_official_picks 验证 V3.4 重放与 dev_{lane}_picks.csv 零漂移。"""
    ref = pd.read_csv(ref_csv)
    ref["match_id"] = pd.to_numeric(ref["match_id"], errors="raise").astype(np.int64)
    work = v34_df.copy()
    if lane == "early":
        work = work.loc[~is_derived_corner_mask(work)].copy()
        policy = SelectorPolicy(
            regular_threshold=1.85,
            min_season_round=5,
            min_hk=0.76,
            pool="all_20",
            watchlist=frozenset(active["watchlist_only_markets"]),
        )
    else:
        policy = SelectorPolicy(
            regular_threshold=1.82,
            min_season_round=5,
            min_hk=0.76,
            pool="all_20",
            watchlist=frozenset(active["watchlist_only_markets"]),
            market_regular_thresholds=dict(active["live_market_regular_thresholds"]),
        )
    picked = select_official_picks(work, score_col="v34_score_zpen", policy=policy)
    k_cols = ["match_id", "market_key", "side_tag", "line"]
    p_keys = set(zip(picked["match_id"], picked["market_key"], picked["side_tag"], np.round(picked["line"], 4)))
    r_keys = set(zip(ref["match_id"], ref["market_key"], ref["side_tag"], np.round(ref["line"], 4)))
    return {
        "lane": lane,
        "replayed_n": int(len(picked)),
        "ref_n": int(len(ref)),
        "replayed_unit": float(picked["unit"].sum()),
        "ref_unit": float(ref["unit"].sum()),
        "replayed_water": float(picked["water"].sum()),
        "ref_water": float(settlement_pnl(ref["unit"].to_numpy(float), ref["hk_odds"].to_numpy(float)).sum()),
        "exact_key_diff": int(len(p_keys ^ r_keys)),
        "exact_parity": len(p_keys ^ r_keys) == 0,
    }


def load_v4_dual(b_path: Path, c_path: Path) -> pd.DataFrame:
    """加载 V4 B04_B + B04_C_xgb 31 Dev 窗 OOF 并构造 DUAL_eq 及双模分量列。"""
    cols = CONTRACT_KEY + [
        "season", "league", "season_round", "mcat", "kind", "market",
        "price_origin", "hk_odds", "kickoff_utc", "decision_at", "label_available_at",
        "legal_mask", "ev_unit", "unit", "y_unb", *P5_COLS,
    ]
    b = pd.read_parquet(b_path, columns=cols)
    c = pd.read_parquet(c_path, columns=CONTRACT_KEY + ["legal_mask", "ev_unit", *P5_COLS])
    for d in (b, c):
        d["match_id"] = pd.to_numeric(d["match_id"], errors="raise").astype(np.int64)
        d["is_half"] = pd.to_numeric(d["is_half"], errors="raise").astype(np.int64)
        d["is_star"] = pd.to_numeric(d["is_star"], errors="raise").astype(np.int64)
        d["line"] = pd.to_numeric(d["line"], errors="raise").astype(float)

    b = b.rename(columns={k: f"{k}_lgbm" for k in ("legal_mask", "ev_unit", *P5_COLS)})
    c = c.rename(columns={k: f"{k}_xgb" for k in ("legal_mask", "ev_unit", *P5_COLS)})
    m = b.merge(c, on=CONTRACT_KEY, how="inner", validate="one_to_one")
    m = m.loc[m["season"].isin(DEV_SEASONS)].copy()
    m["ev_unit"] = 0.5 * m["ev_unit_lgbm"] + 0.5 * m["ev_unit_xgb"]
    for p in P5_COLS:
        m[p] = 0.5 * m[f"{p}_lgbm"] + 0.5 * m[f"{p}_xgb"]
    m["ev_diff_abs"] = np.abs(m["ev_unit_lgbm"] - m["ev_unit_xgb"])
    m["p5_l1_diff"] = sum(np.abs(m[f"{p}_lgbm"] - m[f"{p}_xgb"]) for p in P5_COLS)
    m["legal_mask"] = m["legal_mask_lgbm"]
    m["unit"] = pd.to_numeric(m["unit"], errors="raise").astype(float)
    m["hk_odds"] = pd.to_numeric(m["hk_odds"], errors="raise").astype(float)
    m["y_unb"] = pd.to_numeric(m["y_unb"], errors="coerce").astype(float)
    m["sales_day"] = make_sales_day(m["kickoff_utc"])
    m["water"] = settlement_pnl(m["unit"].to_numpy(dtype=float), m["hk_odds"].to_numpy(dtype=float))
    # 计算期望实水 EV_water（用于 H06 诊断对照，不改变核心 EV_unit）
    hk = m["hk_odds"].to_numpy(dtype=float)
    m["ev_water"] = (
        m["p_win"].to_numpy(float) * hk
        + 0.5 * m["p_half_win"].to_numpy(float) * hk
        - 0.5 * m["p_half_loss"].to_numpy(float)
        - m["p_loss"].to_numpy(float)
    )
    return m


def main() -> None:
    set_below_normal()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    print("[0/6] 开始 Stage 0：H00 资产核验与 V3.4/V4 统一缓存构建", flush=True)

    # 1. H00.1 资产清单与 SHA-256
    manifest: dict[str, Any] = {
        "generated_at_utc": pd.Timestamp.utcnow().isoformat(),
        "main_root": str(MAIN_ROOT),
        "worktree_root": str(WT_ROOT),
        "new_model_fits": 0,
        "exposure_season_used": False,
        "assets": {},
        "missing_or_blocked_assets": [
            {
                "asset": "v34_live_t20_per_window_frozen_weights",
                "status": "MISSING",
                "impact": "V3.4 完整严格 T-20 历史重推理与 H02 严格 T-20 2x2 交叉实验标 BLOCKED；仅能在合法共同 J1 口径与 Early 19:00 完成完整 2x2 交叉实验",
            },
            {
                "asset": "v4_per_window_model_weights_31w",
                "status": "MISSING",
                "impact": "DUAL_eq 真实联合盘口扰动继续 BLOCKED，采用单模扰动回执的三角不等式数学上界",
            },
            {
                "asset": "historical_ext_edge_and_card_drift_expected_source",
                "status": "MISSING",
                "impact": "Corner_EXT / 牌盘漂移熔断历史全候选实证回放标 BLOCKED",
            },
        ],
    }
    for k, spec in ASSET_SPECS.items():
        p = Path(spec["path"])
        exists = p.exists()
        rec = {
            "track": spec["track"],
            "category": spec["category"],
            "path": str(p),
            "status": "AVAILABLE" if exists else "MISSING",
            "bytes": int(p.stat().st_size) if p.is_file() else None,
            "sha256": sha256_file(p) if p.is_file() else None,
            "n_subdirs": len([x for x in p.iterdir() if x.is_dir()]) if p.is_dir() else None,
            "reuse": spec["reuse"],
        }
        manifest["assets"][k] = rec
    print(f"[1/6] 资产 SHA-256 盘点完成 ({time.perf_counter()-t_all:.1f}s)", flush=True)

    active = json.loads(ASSET_SPECS["v34_active_json"]["path"].read_text(encoding="utf-8-sig"))

    # 2. 重建 V3.4 Early 与 V3.4 Live J1 全候选 OOF + 多视角分解
    v34_early = build_v34_full_oof(
        "early",
        ASSET_SPECS["v34_early_raw_oof_dir"]["path"].parent,
        ASSET_SPECS["v34_early_raw_oof_dir"]["path"].name,
        ASSET_SPECS["v34_early_dataset"]["path"],
        WEIGHT_TREE75,
        0.30,
    )
    parity_early = verify_v34_picks_parity(v34_early, ASSET_SPECS["v34_early_picks_ref"]["path"], active, "early")
    v34_early.to_parquet(CACHE_DIR / "v34_early_full_oof.parquet", index=False)
    print(f"[2/6] V3.4 Early 缓存落盘: rows={len(v34_early)}, parity={parity_early} ({time.perf_counter()-t_all:.1f}s)", flush=True)

    v34_live = build_v34_full_oof(
        "live_j1",
        ASSET_SPECS["v34_live_j1_raw_oof_dir"]["path"].parent,
        ASSET_SPECS["v34_live_j1_raw_oof_dir"]["path"].name,
        ASSET_SPECS["v34_live_dataset"]["path"],
        WEIGHT_EQ6,
        0.15,
    )
    parity_live = verify_v34_picks_parity(v34_live, ASSET_SPECS["v34_live_picks_ref"]["path"], active, "live")
    v34_live.to_parquet(CACHE_DIR / "v34_live_j1_full_oof.parquet", index=False)
    print(f"[3/6] V3.4 Live J1 缓存落盘: rows={len(v34_live)}, parity={parity_live} ({time.perf_counter()-t_all:.1f}s)", flush=True)

    # 3. 加载 V4 Early / Live J1 / Live T-20 DUAL_eq 全候选 OOF
    v4_early = load_v4_dual(ASSET_SPECS["v4_early_oof_b04b"]["path"], ASSET_SPECS["v4_early_oof_b04c_xgb"]["path"])
    v4_early.to_parquet(CACHE_DIR / "v4_early_dual_oof.parquet", index=False)
    print(f"[4/6] V4 Early DUAL_eq 缓存落盘: rows={len(v4_early)}, matches={v4_early['match_id'].nunique()} ({time.perf_counter()-t_all:.1f}s)", flush=True)

    v4_live_j1 = load_v4_dual(ASSET_SPECS["v4_live_j1_oof_b04b"]["path"], ASSET_SPECS["v4_live_j1_oof_b04c_xgb"]["path"])
    v4_live_j1.to_parquet(CACHE_DIR / "v4_live_j1_dual_oof.parquet", index=False)

    v4_live_t20 = load_v4_dual(ASSET_SPECS["v4_live_t20_oof_b04b"]["path"], ASSET_SPECS["v4_live_t20_oof_b04c_xgb"]["path"])
    v4_live_t20.to_parquet(CACHE_DIR / "v4_live_t20_dual_oof.parquet", index=False)
    print(f"[5/6] V4 Live J1 ({len(v4_live_j1)}) & Live T-20 ({len(v4_live_t20)}) 缓存落盘 ({time.perf_counter()-t_all:.1f}s)", flush=True)

    # 4. 关键合约键对齐审计
    def align_stats(v34_df: pd.DataFrame, v4_df: pd.DataFrame, label: str) -> dict[str, Any]:
        # 对齐到共同合法合约键
        v34_sub = v34_df[CONTRACT_KEY + ["v34_score_raw", "v34_score_zpen", "hk_odds", "unit"]].drop_duplicates(CONTRACT_KEY)
        v4_sub = v4_df[CONTRACT_KEY + ["ev_unit", "hk_odds", "unit"]].drop_duplicates(CONTRACT_KEY)
        joined = v4_sub.merge(v34_sub, on=CONTRACT_KEY, how="inner", suffixes=("_v4", "_v34"))
        hk_diff = np.abs(joined["hk_odds_v4"] - joined["hk_odds_v34"])
        unit_diff = np.abs(joined["unit_v4"] - joined["unit_v34"])
        m_v34 = set(v34_df["match_id"].unique())
        m_v4 = set(v4_df["match_id"].unique())
        return {
            "label": label,
            "v34_rows": int(len(v34_df)),
            "v4_rows": int(len(v4_df)),
            "v34_matches": int(len(m_v34)),
            "v4_matches": int(len(m_v4)),
            "common_matches": int(len(m_v34 & m_v4)),
            "common_contract_rows": int(len(joined)),
            "hk_exact_match_rate": float((hk_diff < 1e-6).mean()) if len(joined) else 0.0,
            "unit_exact_match_rate": float((unit_diff < 1e-6).mean()) if len(joined) else 0.0,
            "score_spearman_on_common": float(joined["ev_unit"].corr(joined["v34_score_zpen"], method="spearman")) if len(joined) else None,
        }

    manifest["v34_parity"] = {"early": parity_early, "live_j1": parity_live}
    manifest["alignment_audit"] = {
        "early_1900": align_stats(v34_early, v4_early, "Early 19:00 V3.4 vs V4"),
        "live_j1_common": align_stats(v34_live, v4_live_j1, "Live J1 Proxy V3.4 vs V4 (同报价时点)"),
        "live_j1_vs_t20": align_stats(v34_live, v4_live_t20, "Live V3.4(J1) vs V4(Strict T-20, 跨时点)"),
    }
    (OUT_ROOT / "h00_asset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8-sig"
    )
    print(f"[6/6] Stage 0 完成！总耗时 {time.perf_counter()-t_all:.1f}s", flush=True)
    print(json.dumps(manifest["alignment_audit"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
