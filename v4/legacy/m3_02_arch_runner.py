"""M3.02 架构价值初筛与优胜者全量双 seed 复核运行器（五线独立）。

严格遵守 M3 预注册协议与已锁定的 M3.01 非劣效门槛：
1. --mode screen：
   - 五大主线（big5_early / big5_live）：在 12 个跨四季代表月窗（每季 3 月：10/01/04）运行
     * Group A（ARCH_MODEL_FAMILY，6 臂，含 B1 与折内标准化 Logistic 臂）
     * Group B（ARCH_MARKET_GROUPING，5 臂，共享 / 球角牌独立 / 球角+牌 / 球牌+角）
   - 三条副线（ww_win_dd / jc_big5_2x1 / zc_leadgen）：全量 Dev 四季 5 臂对照（含强正则/LGBM/XGB/线树融合）。
   - screen 阶段严禁碰 2026-27 压测窗。
2. --mode finalist --arms <arm1,arm2>：
   - 只把前 1–2 名优胜架构送去五大主线全量 41 Dev 窗 + 5 个 2026-27 独立只读压测窗，
     并执行双 seed（37, 101）均值汇总（严禁挑最优 seed）。
3. 严格只读冻结输入，不碰 main / active.json / model/ 或生产写库；Windows BelowNormal + 4 线程 env=1 + Int64 ID。
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v4.infrastructure.fast_bootstrap import paired_cluster_bootstrap
from v4.legacy.m3_b1_addons_runner import JC_PARQUET, ZC_PARQUET, _build_match_features, _norm_season
from v4.legacy.m3_b1_big5_runner import (
    DEFAULT_WORKERS,
    EARLY_PARQUET,
    LIVE_PARQUET,
    MIN_CAL_ROWS,
    MIN_FIT_ROWS,
    TRACK_SPECS,
    _flatten_feature_set,
    _month_bounds,
    _set_below_normal_priority,
    _sigmoid_arr,
)
from v4.legacy.m3_b1_pipeline import admit_legal_quotes, guard_fit_seasons, read_frozen_parquet
from v4.legacy.m3_eval_cards import build_eval_card
from v4.legacy.m3_protocol import DEV_SEASONS, STRESS_SEASON, load_protocol, protocol_semantic_sha256
from v4.prediction.model_adapters import (
    CatBoostAdapter,
    LightGBMAdapter,
    LogisticAdapter,
    RidgeAdapter,
    XGBoostAdapter,
)

UTC = timezone.utc
OUT_ROOT = ROOT / "output" / "v4" / "m3_02_arch"

# 12 个跨四季代表月窗（每季覆盖季初 10 月、季中 01 月、季末 04 月，完全不含 2026-27）
REPRESENTATIVE_12_WINDOWS: tuple[str, ...] = (
    "2022-10", "2023-01", "2023-04",
    "2023-10", "2024-01", "2024-04",
    "2024-10", "2025-01", "2025-04",
    "2025-10", "2026-01", "2026-04",
)

# Group A（6 臂，首臂 B1）：模型族与折内标准化对比
GROUP_A_ARMS: tuple[dict[str, Any], ...] = (
    {"arm_id": "B1", "label": "冻结B1(未缩放Logit+Ridge+LGBM)", "families": ("logistic_raw", "ridge_raw", "lightgbm"), "grouping": "shared"},
    {"arm_id": "A1_STD_LOGIT", "label": "折内标准化Logistic单族", "families": ("logistic_std",), "grouping": "shared"},
    {"arm_id": "A2_LGBM_ONLY", "label": "单族LightGBM", "families": ("lightgbm",), "grouping": "shared"},
    {"arm_id": "A3_STD_LIN_LGBM", "label": "折内标准化(Logit+Ridge)+LGBM", "families": ("logistic_std", "ridge_std", "lightgbm"), "grouping": "shared"},
    {"arm_id": "A4_STD_LGBM_XGB", "label": "折内标准化Logit+LGBM+XGB", "families": ("logistic_std", "lightgbm", "xgboost"), "grouping": "shared"},
    {"arm_id": "A5_STD_5FAMILY", "label": "折内标准化五族全融合(含CatBoost)", "families": ("logistic_std", "ridge_std", "lightgbm", "xgboost", "catboost"), "grouping": "shared"},
)

# Group B（5 臂，首臂 B1）：球/角/牌市场分组架构对比（固定使用 A3_STD_LIN_LGBM 底座隔离分组效应）
GROUP_B_ARMS: tuple[dict[str, Any], ...] = (
    {"arm_id": "B1", "label": "冻结B1(全市场共享)", "families": ("logistic_raw", "ridge_raw", "lightgbm"), "grouping": "shared"},
    {"arm_id": "GR_STD_SHARED", "label": "全市场共享(StdLin+LGBM)", "families": ("logistic_std", "ridge_std", "lightgbm"), "grouping": "shared"},
    {"arm_id": "GR_INDEPENDENT", "label": "球/角/牌完全独立建模", "families": ("logistic_std", "ridge_std", "lightgbm"), "grouping": "independent"},
    {"arm_id": "GR_GOALS_CORNERS", "label": "球角共享+牌独立", "families": ("logistic_std", "ridge_std", "lightgbm"), "grouping": "goals_corners_vs_cards"},
    {"arm_id": "GR_GOALS_CARDS", "label": "球牌共享+角独立", "families": ("logistic_std", "ridge_std", "lightgbm"), "grouping": "goals_cards_vs_corners"},
)

ARM_REGISTRY: dict[str, dict[str, Any]] = {a["arm_id"]: a for a in (*GROUP_A_ARMS, *GROUP_B_ARMS)}

_WORKER_STATE: dict[str, Any] = {}


def _init_big5_worker(parquet_path: str, product: str, feature_set_name: str, protocol_sha: str) -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    _set_below_normal_priority()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    features = _flatten_feature_set(feature_set_name)
    raw = read_frozen_parquet(parquet_path)
    admitted = admit_legal_quotes(raw, features=features, product=product)
    df = admitted.rows.with_columns(
        pl.col("kickoff_utc").str.to_datetime(time_zone="UTC", strict=True).alias("_ko"),
        pl.col("label_available_at").str.to_datetime(time_zone="UTC", strict=True).alias("_ready"),
        pl.col("kickoff_utc").str.slice(0, 7).alias("_ym"),
        pl.col("kickoff_utc").str.slice(0, 10).alias("_day"),
    )
    x_all = np.ascontiguousarray(
        df.select([pl.col(c).cast(pl.Float64).fill_nan(0.0).fill_null(0.0) for c in features]).to_numpy(),
        dtype=np.float64,
    )
    y_all = (df["y_unb"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy() > 0.5).astype(np.int64)
    unit_all = df["unit"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy().astype(np.float64)
    mid_all = df["match_id"].to_numpy().astype(np.int64)
    ko_ns = df["_ko"].dt.epoch("ns").to_numpy().astype(np.int64)
    ready_ns = df["_ready"].dt.epoch("ns").to_numpy().astype(np.int64)
    seasons = np.array(df["season"].to_list())
    days = np.array(df["_day"].to_list())
    mcats = np.array(df["mcat"].to_list() if "mcat" in df.columns else df["market"].to_list())

    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "product": product,
            "protocol_sha": protocol_sha,
            "x_all": x_all,
            "y_all": y_all,
            "unit_all": unit_all,
            "mid_all": mid_all,
            "ko_ns": ko_ns,
            "ready_ns": ready_ns,
            "seasons": seasons,
            "days": days,
            "mcats": mcats,
        }
    )


def _fit_predict_families(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_val: np.ndarray,
    families: tuple[str, ...],
    seed: int,
) -> np.ndarray:
    """在当前训练子集上拟合指定模型族并返回等权融合概率（折内标准化严格只用 x_fit）。"""
    w_fit = np.ones(len(y_fit), dtype=np.float64)
    # 折内标准化统计量严格只来自训练折 x_fit
    mu = x_fit.mean(axis=0)
    sd = x_fit.std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    x_fit_std = np.ascontiguousarray((x_fit - mu) / sd, dtype=np.float64)
    x_val_std = np.ascontiguousarray((x_val - mu) / sd, dtype=np.float64)

    preds: list[np.ndarray] = []
    for fam in families:
        if fam == "logistic_raw":
            m = LogisticAdapter().fit(x_fit, y_fit, w_fit, seed=seed)
            p = _sigmoid_arr(m(x_val).ravel())
        elif fam == "logistic_std":
            m = LogisticAdapter().fit(x_fit_std, y_fit, w_fit, seed=seed)
            p = _sigmoid_arr(m(x_val_std).ravel())
        elif fam == "ridge_raw":
            m = RidgeAdapter().fit(x_fit, y_fit, w_fit, seed=seed)
            p = np.clip(m(x_val).ravel(), 1e-6, 1.0 - 1e-6)
        elif fam == "ridge_std":
            m = RidgeAdapter().fit(x_fit_std, y_fit, w_fit, seed=seed)
            p = np.clip(m(x_val_std).ravel(), 1e-6, 1.0 - 1e-6)
        elif fam == "lightgbm":
            m = LightGBMAdapter().fit(x_fit, y_fit, w_fit, seed=seed)
            p = np.clip(m(x_val).ravel(), 1e-6, 1.0 - 1e-6)
        elif fam == "xgboost":
            m = XGBoostAdapter().fit(x_fit, y_fit, w_fit, seed=seed)
            p = np.clip(m(x_val).ravel(), 1e-6, 1.0 - 1e-6)
        elif fam == "catboost":
            m = CatBoostAdapter().fit(x_fit, y_fit, w_fit, seed=seed)
            p = np.clip(m(x_val).ravel(), 1e-6, 1.0 - 1e-6)
        else:
            raise ValueError(f"未知模型族: {fam}")
        preds.append(np.clip(p, 1e-6, 1.0 - 1e-6))
    return np.mean(preds, axis=0)


def _group_buckets(grouping: str) -> tuple[tuple[str, ...], ...]:
    if grouping == "shared":
        return (("goal", "corner", "card"),)
    if grouping == "independent":
        return (("goal",), ("corner",), ("card",))
    if grouping == "goals_corners_vs_cards":
        return (("goal", "corner"), ("card",))
    if grouping == "goals_cards_vs_corners":
        return (("goal", "card"), ("corner",))
    raise ValueError(f"未知分组: {grouping}")


def _run_big5_window_arms(task: dict[str, Any]) -> dict[str, Any]:
    """在单个月窗上一次性跑完该组全部 arms，返回每臂预测概率（同窗同分母零偏差）。"""
    t0 = time.perf_counter()
    st = _WORKER_STATE
    ym = task["ym"]
    role = task["role"]  # "dev" | "stress"
    seed = int(task["seed"])
    arm_ids: list[str] = list(task["arm_ids"])

    start_dt, end_dt = _month_bounds(ym)
    train_cutoff_dt = datetime(2026, 8, 1, tzinfo=UTC) if role == "stress" else start_dt
    start_ns = int(start_dt.timestamp() * 1_000_000_000)
    end_ns = int(end_dt.timestamp() * 1_000_000_000)
    cutoff_ns = int(train_cutoff_dt.timestamp() * 1_000_000_000)

    ko_ns = st["ko_ns"]
    ready_ns = st["ready_ns"]
    seasons = st["seasons"]
    mcats = st["mcats"]

    val_idx = np.flatnonzero((ko_ns >= start_ns) & (ko_ns < end_ns))
    if len(val_idx) == 0:
        return {"ym": ym, "role": role, "status": "SKIPPED_EMPTY", "elapsed_s": round(time.perf_counter() - t0, 3)}

    val_seasons = sorted(set(seasons[val_idx].tolist()))
    guard_fit_seasons(val_seasons, role="stress_read" if role == "stress" else "dev_selection")

    train_idx = np.flatnonzero(ready_ns <= cutoff_ns)
    if len(train_idx) < (MIN_FIT_ROWS + MIN_CAL_ROWS):
        return {"ym": ym, "role": role, "status": "SKIPPED_INSUFFICIENT_HISTORY", "elapsed_s": round(time.perf_counter() - t0, 3)}

    train_seasons = sorted(set(seasons[train_idx].tolist()))
    guard_fit_seasons(train_seasons, role="train")

    # 按时间顺序切 80% 拟合 / 20% 校准尾（与 M3.01 B1 完全一致）
    order = np.argsort(ko_ns[train_idx], kind="mergesort")
    sorted_tr = train_idx[order]
    n_cal = max(MIN_CAL_ROWS, int(round(len(sorted_tr) * 0.2)))
    fit_idx = sorted_tr[:-n_cal]

    x_all, y_all = st["x_all"], st["y_all"]
    arm_probs: dict[str, np.ndarray] = {}
    arm_times: dict[str, float] = {}

    for arm_id in arm_ids:
        ta = time.perf_counter()
        spec = ARM_REGISTRY[arm_id]
        families = spec["families"]
        grouping = spec["grouping"]
        buckets = _group_buckets(grouping)
        if len(buckets) == 1:
            probs = _fit_predict_families(x_all[fit_idx], y_all[fit_idx], x_all[val_idx], families, seed)
        else:
            probs = np.full(len(val_idx), np.nan, dtype=np.float64)
            # 先算一个全局回退，防止个别极早窗某小类样本不足
            fallback_p: np.ndarray | None = None
            for bucket in buckets:
                v_sub_mask = np.isin(mcats[val_idx], bucket)
                if not np.any(v_sub_mask):
                    continue
                f_sub_idx = fit_idx[np.isin(mcats[fit_idx], bucket)]
                if len(f_sub_idx) < 200 or len(np.unique(y_all[f_sub_idx])) < 2:
                    if fallback_p is None:
                        fallback_p = _fit_predict_families(x_all[fit_idx], y_all[fit_idx], x_all[val_idx], families, seed)
                    probs[v_sub_mask] = fallback_p[v_sub_mask]
                else:
                    probs[v_sub_mask] = _fit_predict_families(
                        x_all[f_sub_idx], y_all[f_sub_idx], x_all[val_idx[v_sub_mask]], families, seed
                    )
        arm_probs[arm_id] = probs.astype(np.float64)
        arm_times[arm_id] = round(time.perf_counter() - ta, 3)

    return {
        "ym": ym,
        "role": role,
        "status": "DONE",
        "val_idx": val_idx.tolist(),
        "mid": st["mid_all"][val_idx].tolist(),
        "y": y_all[val_idx].tolist(),
        "unit": st["unit_all"][val_idx].tolist(),
        "season": seasons[val_idx].tolist(),
        "day": st["days"][val_idx].tolist(),
        "mcat": mcats[val_idx].tolist(),
        "arm_probs": {k: v.tolist() for k, v in arm_probs.items()},
        "arm_times": arm_times,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def _compute_big5_arm_metrics(
    mids: np.ndarray,
    y: np.ndarray,
    unit: np.ndarray,
    days: np.ndarray,
    probs: np.ndarray,
    mcats: np.ndarray,
) -> dict[str, Any]:
    """计算单臂纯预测指标 + 场级 Top-25% 等量不败率 + 日最大回撤（与 M3.01 口径一致）。"""
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    ll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    brier = float(np.mean((p - y) ** 2))
    ic = float(np.corrcoef(p, y)[0, 1]) if np.std(p) > 1e-12 and np.std(y) > 1e-12 else 0.0

    # 场级最高分 1 选，取 Top-25% 场
    best_by_match: dict[int, tuple[float, int, float, str]] = {}
    for m, pv, yv, uv, dv in zip(mids, p, y, unit, days):
        mi = int(m)
        cur = best_by_match.get(mi)
        if cur is None or pv > cur[0]:
            best_by_match[mi] = (float(pv), int(yv), float(uv), str(dv))
    ranked = sorted(best_by_match.items(), key=lambda kv: (-kv[1][0], kv[0]))
    k25 = max(1, int(round(len(ranked) * 0.25)))
    top25 = ranked[:k25]
    top25_unb = float(np.mean([v[1] for _, v in top25]))
    top25_units = float(np.sum([v[2] for _, v in top25]))

    # Top-25% 选单的日最大回撤
    daily_pnl: dict[str, float] = defaultdict(float)
    for _, (_, _, uv, dv) in top25:
        daily_pnl[dv] += uv
    eq = np.r_[0.0, np.cumsum([daily_pnl[d] for d in sorted(daily_pnl)], dtype=np.float64)]
    top25_dd = float(np.max(np.maximum.accumulate(eq) - eq))

    # 分玩法大类 Top-25% 诊断（防角/牌负迁移被球盘掩盖）
    by_mcat: dict[str, dict[str, float]] = {}
    for mc in ("goal", "corner", "card"):
        mask = mcats == mc
        if not np.any(mask):
            continue
        p_m, y_m, mid_m = p[mask], y[mask], mids[mask]
        ll_m = float(-np.mean(y_m * np.log(p_m) + (1.0 - y_m) * np.log(1.0 - p_m)))
        ic_m = float(np.corrcoef(p_m, y_m)[0, 1]) if np.std(p_m) > 1e-12 and np.std(y_m) > 1e-12 else 0.0
        bm: dict[int, tuple[float, int]] = {}
        for mm, pm, ym_v in zip(mid_m, p_m, y_m):
            mi = int(mm)
            if mi not in bm or pm > bm[mi][0]:
                bm[mi] = (float(pm), int(ym_v))
        rk = sorted(bm.items(), key=lambda kv: (-kv[1][0], kv[0]))
        km = max(1, int(round(len(rk) * 0.25)))
        by_mcat[mc] = {
            "top25_unb": round(float(np.mean([v[1] for _, v in rk[:km]])), 4),
            "log_loss": round(ll_m, 5),
            "ic": round(ic_m, 5),
        }

    return {
        "rows": int(len(y)),
        "unique_matches": int(len(best_by_match)),
        "top_k_25pct_k": int(k25),
        "top_k_25pct_unbeaten_rate": round(top25_unb, 4),
        "top_k_25pct_units": round(top25_units, 2),
        "top_k_25pct_daily_dd": round(top25_dd, 2),
        "log_loss": round(ll, 5),
        "brier": round(brier, 5),
        "ic": round(ic, 5),
        "by_mcat": by_mcat,
        "_top25_match_map": {mi: (1.0, float(v[1])) for mi, v in top25},
        "_all_match_ids": sorted(best_by_match.keys()),
    }


def _paired_top25_ci(base_metrics: dict[str, Any], cand_metrics: dict[str, Any]) -> dict[str, Any]:
    """在共同合法场次集合上用 fast_bootstrap 计算 Top-25% 不败率配对 95% CI（候选减 B1）。"""
    all_mids = base_metrics["_all_match_ids"]
    b_map = base_metrics["_top25_match_map"]
    c_map = cand_metrics["_top25_match_map"]
    clusters = np.array(all_mids, dtype=np.int64)
    nums = np.zeros((len(all_mids), 2), dtype=np.float64)
    dens = np.zeros((len(all_mids), 2), dtype=np.float64)
    for i, mi in enumerate(all_mids):
        if mi in b_map:
            dens[i, 0], nums[i, 0] = b_map[mi]
        if mi in c_map:
            dens[i, 1], nums[i, 1] = c_map[mi]
    res = paired_cluster_bootstrap(clusters, nums, dens, n_resamples=2000, seed=42, zero_denominator="report")
    return {
        "delta": round(float(res["difference"]), 4) if res["difference"] is not None else None,
        "ci95_low": round(float(res["ci_low"]), 4) if res["ci_low"] is not None else None,
        "ci95_high": round(float(res["ci_high"]), 4) if res["ci_high"] is not None else None,
        "status": res["status"],
    }


def _evaluate_big5_group(
    product: str,
    group_name: str,
    arm_ids: list[str],
    results: list[dict[str, Any]],
    locked_rules: dict[str, Any],
) -> dict[str, Any]:
    done = [r for r in results if r["status"] == "DONE"]
    mids = np.concatenate([np.array(r["mid"], dtype=np.int64) for r in done])
    y = np.concatenate([np.array(r["y"], dtype=np.int64) for r in done])
    unit = np.concatenate([np.array(r["unit"], dtype=np.float64) for r in done])
    days = np.concatenate([np.array(r["day"]) for r in done])
    mcats = np.concatenate([np.array(r["mcat"]) for r in done])

    arm_metrics: dict[str, dict[str, Any]] = {}
    arm_wall: dict[str, float] = {a: round(sum(r["arm_times"][a] for r in done), 2) for a in arm_ids}
    for a in arm_ids:
        probs = np.concatenate([np.array(r["arm_probs"][a], dtype=np.float64) for r in done])
        arm_metrics[a] = _compute_big5_arm_metrics(mids, y, unit, days, probs, mcats)

    base = arm_metrics["B1"]
    table: list[dict[str, Any]] = []
    for a in arm_ids:
        m = arm_metrics[a]
        ci = _paired_top25_ci(base, m) if a != "B1" else {"delta": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "status": "BASELINE"}
        d_ll = round(m["log_loss"] - base["log_loss"], 5)
        d_ic = round(m["ic"] - base["ic"], 5)
        dd_ratio = round(m["top_k_25pct_daily_dd"] / max(base["top_k_25pct_daily_dd"], 1.0), 3)
        if a == "B1":
            verdict = "BASELINE"
        else:
            ok_top = (ci["ci95_low"] is not None and ci["ci95_low"] >= locked_rules["top_k_25pct_ci95_low_min_delta"])
            ok_pt = (ci["delta"] is not None and ci["delta"] >= locked_rules["top_k_25pct_point_min_delta"])
            ok_ll = d_ll <= locked_rules["log_loss_max_delta"]
            ok_ic = d_ic >= locked_rules["ic_min_delta"]
            ok_dd = dd_ratio <= locked_rules["drawdown_max_ratio"]
            verdict = "PASS_NONINF" if (ok_top and ok_pt and ok_ll and ok_ic and ok_dd) else "FAIL_GATE"

        clean_m = {k: v for k, v in m.items() if not k.startswith("_")}
        clean_m.update(
            {
                "arm_id": a,
                "label": ARM_REGISTRY[a]["label"],
                "fit_wall_s": arm_wall[a],
                "vs_b1_top25_ci95": ci,
                "vs_b1_log_loss_delta": d_ll,
                "vs_b1_ic_delta": d_ic,
                "vs_b1_dd_ratio": dd_ratio,
                "gate_verdict": verdict,
            }
        )
        table.append(clean_m)

    return {
        "product": product,
        "group": group_name,
        "windows_done": len(done),
        "arms": table,
    }


def _run_big5_screen(protocol_sha: str, locked: dict[str, Any], workers: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    all_arm_ids = list(dict.fromkeys([a["arm_id"] for a in (*GROUP_A_ARMS, *GROUP_B_ARMS)]))
    # 注意：Group A 和 Group B 共用 B1，总共只需跑 10 个唯一臂，每个代表窗一次性拟合全部 10 臂（零重复读表）
    for spec in TRACK_SPECS:
        product = spec["product"]
        t_track = time.perf_counter()
        print(f"\n=== [{product}] M3.02 12 代表窗架构初筛：{len(all_arm_ids)} 个唯一臂（Group A 6 臂 + Group B 5 臂）===", flush=True)
        tasks = [
            {"ym": ym, "role": "dev", "seed": 37, "arm_ids": all_arm_ids}
            for ym in REPRESENTATIVE_12_WINDOWS
        ]
        results: list[dict[str, Any]] = []
        with ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)),
            initializer=_init_big5_worker,
            initargs=(str(spec["parquet"]), product, spec["feature_set"], protocol_sha),
        ) as ex:
            futs = {ex.submit(_run_big5_window_arms, t): t["ym"] for t in tasks}
            done_cnt = 0
            for fut in as_completed(futs):
                r = fut.result()
                results.append(r)
                done_cnt += 1
                el = time.perf_counter() - t_track
                eta = el / done_cnt * (len(tasks) - done_cnt)
                print(
                    f"[{product}] [{done_cnt}/{len(tasks)}] {r['ym']} -> {r['status']} ({r['elapsed_s']}s) | 累计 {el:.1f}s, 预计剩余 {eta:.1f}s",
                    flush=True,
                )
        results.sort(key=lambda x: x["ym"])
        grp_a = _evaluate_big5_group(product, "ARCH_MODEL_FAMILY", [a["arm_id"] for a in GROUP_A_ARMS], results, locked[product])
        grp_b = _evaluate_big5_group(product, "ARCH_MARKET_GROUPING", [a["arm_id"] for a in GROUP_B_ARMS], results, locked[product])
        out[product] = {
            "wall_s": round(time.perf_counter() - t_track, 2),
            "windows": list(REPRESENTATIVE_12_WINDOWS),
            "ARCH_MODEL_FAMILY": grp_a,
            "ARCH_MARKET_GROUPING": grp_b,
        }
    return out


def _fit_predict_multiclass_arm(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, arm_id: str, seed: int) -> np.ndarray:
    """三副线 3 分类架构臂（单线程确定性，严格折内标准化）。"""
    mu = x_tr.mean(axis=0)
    sd = np.where(x_tr.std(axis=0) > 1e-8, x_tr.std(axis=0), 1.0)
    x_tr_s = (x_tr - mu) / sd
    x_te_s = (x_te - mu) / sd

    def _fit_logit(c_val: float) -> np.ndarray:
        clf = LogisticRegression(C=c_val, solver="lbfgs", max_iter=500, random_state=seed)
        clf.fit(x_tr_s, y_tr)
        pr = clf.predict_proba(x_te_s)
        out = np.zeros((len(x_te), 3), dtype=np.float64)
        for i, cls in enumerate(clf.classes_):
            out[:, int(cls)] = pr[:, i]
        return out

    def _fit_lgb() -> np.ndarray:
        import lightgbm as lgb

        clf = lgb.LGBMClassifier(
            objective="multiclass", num_class=3, n_estimators=80, learning_rate=0.04,
            num_leaves=7, max_depth=3, min_child_samples=20, subsample=0.75, subsample_freq=1,
            colsample_bytree=0.75, reg_alpha=2.0, reg_lambda=15.0, random_state=seed,
            n_jobs=1, verbosity=-1, deterministic=True, force_col_wise=True,
        )
        clf.fit(x_tr, y_tr)
        return np.asarray(clf.predict_proba(x_te), dtype=np.float64)

    def _fit_xgb() -> np.ndarray:
        from xgboost import XGBClassifier

        clf = XGBClassifier(
            objective="multi:softprob", num_class=3, tree_method="hist", n_estimators=80,
            learning_rate=0.04, max_depth=3, min_child_weight=20, subsample=0.75,
            colsample_bytree=0.75, reg_alpha=2.0, reg_lambda=15.0, random_state=seed,
            n_jobs=1, nthread=1, verbosity=0, eval_metric="mlogloss",
        )
        clf.fit(x_tr, y_tr)
        return np.asarray(clf.predict_proba(x_te), dtype=np.float64)

    if arm_id == "B1":
        return _fit_logit(0.5)
    if arm_id == "A1_LOGIT_C01":
        return _fit_logit(0.1)
    if arm_id == "A2_LGBM_3CLS":
        return _fit_lgb()
    if arm_id == "A3_XGB_3CLS":
        return _fit_xgb()
    if arm_id == "A4_BLEND_LIN_LGBM":
        return 0.5 * _fit_logit(0.5) + 0.5 * _fit_lgb()
    raise ValueError(f"未知副线臂: {arm_id}")


def _run_addons_screen(locked: dict[str, Any]) -> dict[str, Any]:
    """三副线（WW / JC / ZC）5 臂架构初筛（仅 Dev 四季，严禁 26/27 进入选参）。"""
    t0 = time.perf_counter()
    addon_arms = ("B1", "A1_LOGIT_C01", "A2_LGBM_3CLS", "A3_XGB_3CLS", "A4_BLEND_LIN_LGBM")

    # 1) WW & JC
    raw = pl.read_parquet(JC_PARQUET)
    norm_s = [_norm_season(s, d) for s, d in zip(raw["season"].to_list(), raw["decision_date"].cast(pl.String).to_list())]
    df = raw.with_columns(
        pl.Series("norm_season", norm_s),
        pl.col("main_fixture_id").cast(pl.Int64, strict=False).alias("fid"),
        pl.col("decision_date").cast(pl.String).str.slice(0, 10).alias("sales_day"),
        pl.col("decision_date").cast(pl.String).str.slice(0, 7).alias("ym"),
    ).filter(
        pl.col("norm_season").is_in(list(DEV_SEASONS))
        & pl.col("fid").is_not_null()
        & pl.col("home_goals").is_not_null() & pl.col("away_goals").is_not_null()
        & (pl.col("is_cancel").fill_null(0) == 0)
        & pl.col("ww_h").is_finite() & (pl.col("ww_h") > 1.0)
        & pl.col("ww_d").is_finite() & (pl.col("ww_d") > 1.0)
        & pl.col("ww_a").is_finite() & (pl.col("ww_a") > 1.0)
    ).sort(["sales_day", "fid"])

    x_all = _build_match_features(df)
    hg = df["home_goals"].to_numpy().astype(np.int64)
    ag = df["away_goals"].to_numpy().astype(np.int64)
    y3 = np.where(hg > ag, 0, np.where(hg == ag, 1, 2)).astype(np.int64)
    ym_arr = np.array(df["ym"].to_list())
    days = df["sales_day"].to_list()
    seasons = df["norm_season"].to_list()
    fids = df["fid"].to_numpy().astype(np.int64)
    domains = df["domain"].fill_null("other").to_list()
    league_names = df["league_name"].fill_null("").to_list()
    ww_h = df["ww_h"].to_numpy().astype(np.float64)
    ww_d = df["ww_d"].to_numpy().astype(np.float64)
    ww_a = df["ww_a"].to_numpy().astype(np.float64)
    jc_h = df["cutoff_had_h"].cast(pl.Float64, strict=False).to_numpy()
    jc_a = df["cutoff_had_a"].cast(pl.Float64, strict=False).to_numpy()

    dev_yms = sorted(set(ym_arr.tolist()))
    ww_rows: list[dict[str, Any]] = []
    jc_rows: list[dict[str, Any]] = []

    for arm_id in addon_arms:
        ta = time.perf_counter()
        oof = np.full((df.height, 3), np.nan, dtype=np.float64)
        for ym in dev_yms:
            val_idx = np.flatnonzero(ym_arr == ym)
            tr_idx = np.flatnonzero(ym_arr < ym)
            if len(tr_idx) < 300 or len(val_idx) == 0:
                continue
            oof[val_idx] = _fit_predict_multiclass_arm(x_all[tr_idx], y3[tr_idx], x_all[val_idx], arm_id, seed=37)
        valid_mask = np.isfinite(oof[:, 0])
        # 多分类 log_loss（纯预测质量）
        vp = np.clip(oof[valid_mask], 1e-6, 1.0 - 1e-6)
        vy = y3[valid_mask]
        mll = float(-np.mean(np.log(vp[np.arange(len(vy)), vy])))

        # WW 评估卡
        ww_opps = []
        for i in np.flatnonzero(valid_mask):
            ph, pd, pa = oof[i]
            cand = None
            if ph >= pa and ph >= 0.62 and ww_h[i] >= 1.35:
                cand = ("win", float(ph), float(ww_h[i]), bool(y3[i] == 0))
            elif pa > ph and pa >= 0.62 and ww_a[i] >= 1.35:
                cand = ("win", float(pa), float(ww_a[i]), bool(y3[i] == 2))
            elif pd >= 0.34 and ww_d[i] >= 2.80:
                cand = ("double_draw", float(pd), float(ww_d[i]), bool(y3[i] == 1))
            sel = cand is not None
            outcome = cand[3] if sel else bool(y3[i] == int(np.argmax(oof[i])))
            ev = cand[0] if sel else ("double_draw" if int(np.argmax(oof[i])) == 1 else "win")
            payoff = (cand[2] - 1.0 if cand[3] else -1.0) if sel else None
            arm_d = {"selected": sel, "payoff": payoff, "score": float(max(ph, pd, pa))}
            ww_opps.append({
                "unit_id": int(fids[i]), "opportunity_id": f"ww_{int(fids[i])}_{i}",
                "sales_day": days[i], "season": seasons[i],
                "domain": "big5" if domains[i] == "M1" else "non_big5",
                "competition": "cup" if any(k in league_names[i] for k in ("杯", "欧冠", "欧联", "欧协")) else "league",
                "event": ev, "outcome": outcome, "baseline": arm_d, "candidate": arm_d,
            })
        ww_tot = build_eval_card("ww_win_dd", ww_opps)["dev"]["total"]["candidate"]
        ww_rows.append({"arm_id": arm_id, "multiclass_log_loss": round(mll, 5), "wall_s": round(time.perf_counter() - ta, 2), **ww_tot})

        # JC 2x1 评估卡（主尺 returns -> stability）
        day_legs: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for i in np.flatnonzero(valid_mask):
            if domains[i] != "M1":
                continue
            if not (np.isfinite(jc_h[i]) and jc_h[i] > 1.0 and np.isfinite(jc_a[i]) and jc_a[i] > 1.0):
                continue
            ph, pd, pa = oof[i]
            best_p, best_o, best_h = (float(ph), float(jc_h[i]), bool(y3[i] == 0)) if ph >= pa else (float(pa), float(jc_a[i]), bool(y3[i] == 2))
            day_legs[days[i]].append({"fid": int(fids[i]), "season": seasons[i], "p": best_p, "odds": best_o, "hit": best_h})
        jc_opps = []
        tid = 1
        for d in sorted(day_legs):
            legs = sorted(day_legs[d], key=lambda x: (-x["p"], x["fid"]))
            if len(legs) < 2:
                continue
            l1, l2 = legs[0], legs[1]
            cp, co = l1["p"] * l2["p"], l1["odds"] * l2["odds"]
            sel = (cp >= 0.38) and (co >= 2.0)
            hit = bool(l1["hit"] and l2["hit"])
            payoff = (1000.0 * (co - 1.0) if hit else -1000.0) if sel else None
            arm_d = {"selected": sel, "payoff": payoff, "stake": 1000.0 if sel else None, "score": cp}
            jc_opps.append({
                "unit_id": int(l1["fid"] * 10 + (tid % 9)), "opportunity_id": f"jc_{d}_{l1['fid']}_{l2['fid']}",
                "sales_day": d, "season": l1["season"], "domain": "big5", "competition": "league",
                "outcome": hit, "baseline": arm_d, "candidate": arm_d,
            })
            tid += 1
        jc_tot = build_eval_card("jc_big5_2x1", jc_opps)["dev"]["total"]["candidate"]
        jc_rows.append({"arm_id": arm_id, "multiclass_log_loss": round(mll, 5), "wall_s": round(time.perf_counter() - ta, 2), **jc_tot})

    # 2) ZC (RJ9 / SFC14，仅 Dev 四季，严禁未来滚存)
    raw_z = pl.read_parquet(ZC_PARQUET)
    norm_z = [_norm_season(s, d) for s, d in zip(raw_z["season"].to_list(), raw_z["decision_date"].cast(pl.String).to_list())]
    dfz = raw_z.with_columns(
        pl.Series("norm_season", norm_z),
        pl.col("decision_date").cast(pl.String).str.slice(0, 10).alias("sales_day"),
        pl.col("decision_date").cast(pl.String).str.slice(0, 7).alias("ym"),
    ).filter(
        pl.col("norm_season").is_in(list(DEV_SEASONS))
        & pl.col("draw_num").is_not_null()
        & pl.col("home_goals").is_not_null() & pl.col("away_goals").is_not_null()
        & pl.col("ww_h").is_finite() & (pl.col("ww_h") > 1.0)
        & pl.col("ww_d").is_finite() & (pl.col("ww_d") > 1.0)
        & pl.col("ww_a").is_finite() & (pl.col("ww_a") > 1.0)
    )
    full_draws = set(dfz.group_by("draw_num").len().filter(pl.col("len") == 14)["draw_num"].to_list())
    dfz = dfz.filter(pl.col("draw_num").is_in(list(full_draws))).sort(["sales_day", "draw_num", "match_num"])
    xz = _build_match_features(dfz)
    hgz, agz = dfz["home_goals"].to_numpy().astype(np.int64), dfz["away_goals"].to_numpy().astype(np.int64)
    y3z = np.where(hgz > agz, 0, np.where(hgz == agz, 1, 2)).astype(np.int64)
    ymz = np.array(dfz["ym"].to_list())
    draws_z, days_z, seasons_z = dfz["draw_num"].to_list(), dfz["sales_day"].to_list(), dfz["norm_season"].to_list()
    z_yms = sorted(set(ymz.tolist()))

    zc_rj9_rows, zc_sfc_rows = [], []
    for arm_id in addon_arms:
        ta = time.perf_counter()
        oofz = np.full((dfz.height, 3), np.nan, dtype=np.float64)
        for ym in z_yms:
            val_idx = np.flatnonzero(ymz == ym)
            tr_idx = np.flatnonzero(ymz < ym)
            if len(tr_idx) < 280 or len(val_idx) == 0:
                continue
            oofz[val_idx] = _fit_predict_multiclass_arm(xz[tr_idx], y3z[tr_idx], xz[val_idx], arm_id, seed=37)
        vm = np.isfinite(oofz[:, 0])
        vp = np.clip(oofz[vm], 1e-6, 1.0 - 1e-6)
        vy = y3z[vm]
        mllz = float(-np.mean(np.log(vp[np.arange(len(vy)), vy])))

        by_draw: dict[str, list[int]] = defaultdict(list)
        for i, d in enumerate(draws_z):
            if np.isfinite(oofz[i, 0]):
                by_draw[str(d)].append(i)
        rj9_opps, sfc_opps = [], []
        for dn in sorted(by_draw):
            idxs = by_draw[dn]
            if len(idxs) != 14:
                continue
            pm, yv = oofz[idxs], y3z[idxs]
            t1p, t1c = pm.max(axis=1), pm.argmax(axis=1)
            t2c = np.argsort(-pm, axis=1)[:, :2]
            o9 = np.argsort(-t1p)[:9]
            d3 = set(o9[-3:].tolist())
            r9_hit = all((yv[j] in t2c[j]) if j in d3 else (yv[j] == t1c[j]) for j in o9)
            g9 = bool(float(t1p[o9].mean()) >= 0.56)
            r9_arm = {"selected": g9, "payoff": (200.0 - 16.0 if r9_hit else -16.0) if g9 else None, "stake": 16.0 if g9 else None, "score": float(t1p[o9].mean())}
            uid = max(1, int(dn)) if dn.isdigit() else max(1, abs(hash(dn)) % (10**9))
            rj9_opps.append({"unit_id": uid, "opportunity_id": f"rj9_{dn}", "sales_day": days_z[idxs[0]], "season": seasons_z[idxs[0]], "domain": "non_big5", "competition": "league", "zc_game": "rj9", "outcome": bool(r9_hit), "golden_issue": g9, "baseline": r9_arm, "candidate": r9_arm})

            d5 = set(np.argsort(t1p)[:5].tolist())
            s_hits = sum((yv[j] in t2c[j]) if j in d5 else (yv[j] == t1c[j]) for j in range(14))
            s_win = bool(s_hits >= 13)
            gs = bool(float(t1p.mean()) >= 0.52)
            s_arm = {"selected": gs, "payoff": (1000.0 - 64.0 if s_win else -64.0) if gs else None, "stake": 64.0 if gs else None, "score": float(t1p.mean())}
            sfc_opps.append({"unit_id": uid, "opportunity_id": f"sfc14_{dn}", "sales_day": days_z[idxs[0]], "season": seasons_z[idxs[0]], "domain": "non_big5", "competition": "league", "zc_game": "sfc14", "outcome": s_win, "golden_issue": gs, "baseline": s_arm, "candidate": s_arm})

        r9_tot = build_eval_card("zc_leadgen", rj9_opps, zc_game="rj9")["dev"]["total"]["candidate"]
        s_tot = build_eval_card("zc_leadgen", sfc_opps, zc_game="sfc14")["dev"]["total"]["candidate"]
        dt = round(time.perf_counter() - ta, 2)
        zc_rj9_rows.append({"arm_id": arm_id, "multiclass_log_loss": round(mllz, 5), "wall_s": dt, **r9_tot})
        zc_sfc_rows.append({"arm_id": arm_id, "multiclass_log_loss": round(mllz, 5), "wall_s": dt, **s_tot})

    return {
        "wall_s": round(time.perf_counter() - t0, 2),
        "ww_win_dd": ww_rows,
        "jc_big5_2x1": jc_rows,
        "zc_leadgen_rj9": zc_rj9_rows,
        "zc_leadgen_sfc14": zc_sfc_rows,
    }


def _run_big5_finalist(protocol_sha: str, locked: dict[str, Any], arm_ids: list[str], workers: int) -> dict[str, Any]:
    """对前 1–2 名优胜架构 + B1 在全量 41 Dev 窗 + 5 个 26/27 压测窗跑双 seed（37, 101）复核。"""
    if "B1" not in arm_ids:
        arm_ids = ["B1", *arm_ids]
    seeds = (37, 101)
    out: dict[str, Any] = {}
    for spec in TRACK_SPECS:
        product = spec["product"]
        t_track = time.perf_counter()
        raw = read_frozen_parquet(spec["parquet"])
        admitted = admit_legal_quotes(raw, features=_flatten_feature_set(spec["feature_set"]), product=product)
        yms_df = admitted.rows.select(
            pl.col("kickoff_utc").str.slice(0, 7).alias("ym"),
            pl.col("season"),
        ).unique().sort("ym")
        dev_yms = [r[0] for r in yms_df.filter(pl.col("season").is_in(list(DEV_SEASONS))).iter_rows()]
        stress_yms = [r[0] for r in yms_df.filter(pl.col("season") == STRESS_SEASON).iter_rows()]

        seed_summaries: dict[str, Any] = {}
        for sd in seeds:
            print(f"\n=== [{product}] Finalist 全量双 seed 复核 (seed={sd}, arms={arm_ids}, Dev {len(dev_yms)} 窗 + Stress {len(stress_yms)} 窗) ===", flush=True)
            tasks = (
                [{"ym": ym, "role": "dev", "seed": sd, "arm_ids": arm_ids} for ym in dev_yms]
                + [{"ym": ym, "role": "stress", "seed": sd, "arm_ids": arm_ids} for ym in stress_yms]
            )
            res_all: list[dict[str, Any]] = []
            t_sd = time.perf_counter()
            with ProcessPoolExecutor(
                max_workers=min(workers, len(tasks)),
                initializer=_init_big5_worker,
                initargs=(str(spec["parquet"]), product, spec["feature_set"], protocol_sha),
            ) as ex:
                futs = {ex.submit(_run_big5_window_arms, t): t["ym"] for t in tasks}
                done_cnt = 0
                for fut in as_completed(futs):
                    r = fut.result()
                    res_all.append(r)
                    done_cnt += 1
                    if done_cnt % 10 == 0 or done_cnt == len(tasks):
                        el = time.perf_counter() - t_sd
                        eta = el / done_cnt * (len(tasks) - done_cnt)
                        print(f"[{product} seed={sd}] [{done_cnt}/{len(tasks)}] 累计 {el:.1f}s, 预计剩余 {eta:.1f}s", flush=True)
            dev_res = sorted([r for r in res_all if r["role"] == "dev"], key=lambda x: x["ym"])
            stress_res = sorted([r for r in res_all if r["role"] == "stress"], key=lambda x: x["ym"])
            seed_summaries[str(sd)] = {
                "dev": _evaluate_big5_group(product, f"FINALIST_DEV_SEED_{sd}", arm_ids, dev_res, locked[product]),
                "stress_2627_readonly": _evaluate_big5_group(product, f"FINALIST_STRESS_SEED_{sd}", arm_ids, stress_res, locked[product]),
            }

        # 双 seed 平均汇总（禁止挑最优 seed）
        avg_dev: list[dict[str, Any]] = []
        avg_stress: list[dict[str, Any]] = []
        for idx, a in enumerate(arm_ids):
            d37 = seed_summaries["37"]["dev"]["arms"][idx]
            d101 = seed_summaries["101"]["dev"]["arms"][idx]
            s37 = seed_summaries["37"]["stress_2627_readonly"]["arms"][idx]
            s101 = seed_summaries["101"]["stress_2627_readonly"]["arms"][idx]
            avg_dev.append({
                "arm_id": a,
                "label": ARM_REGISTRY[a]["label"],
                "mean_top25_unb": round(0.5 * (d37["top_k_25pct_unbeaten_rate"] + d101["top_k_25pct_unbeaten_rate"]), 4),
                "mean_log_loss": round(0.5 * (d37["log_loss"] + d101["log_loss"]), 5),
                "mean_ic": round(0.5 * (d37["ic"] + d101["ic"]), 5),
                "mean_top25_units": round(0.5 * (d37["top_k_25pct_units"] + d101["top_k_25pct_units"]), 2),
                "mean_top25_dd": round(0.5 * (d37["top_k_25pct_daily_dd"] + d101["top_k_25pct_daily_dd"]), 2),
                "both_seeds_pass": (d37["gate_verdict"] == "PASS_NONINF" and d101["gate_verdict"] == "PASS_NONINF") if a != "B1" else True,
            })
            avg_stress.append({
                "arm_id": a,
                "mean_stress_top25_unb": round(0.5 * (s37["top_k_25pct_unbeaten_rate"] + s101["top_k_25pct_unbeaten_rate"]), 4),
                "mean_stress_log_loss": round(0.5 * (s37["log_loss"] + s101["log_loss"]), 5),
                "mean_stress_ic": round(0.5 * (s37["ic"] + s101["ic"]), 5),
            })

        out[product] = {
            "wall_s": round(time.perf_counter() - t_track, 2),
            "seeds": list(seeds),
            "two_seed_mean_dev": avg_dev,
            "two_seed_mean_stress_2627_readonly": avg_stress,
            "by_seed": seed_summaries,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="M3.02 架构价值初筛与双 seed 全量复核")
    parser.add_argument("--mode", choices=("screen", "finalist"), required=True)
    parser.add_argument("--arms", type=str, default="", help="finalist 模式逗号分隔的优胜臂（自动附带 B1）")
    parser.add_argument("--out", type=str, default="", help="可选自定义输出文件名（位于 output/v4/m3_02_arch/）")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    protocol = load_protocol()
    protocol_sha = protocol_semantic_sha256(protocol)
    locked = protocol["protocol"]["decision"]["final_threshold_lock"]["values"]
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    if args.mode == "screen":
        print("[1/2] 开始三条副线（WW / JC / ZC）5 臂架构初筛 ...", flush=True)
        addons = _run_addons_screen(locked)
        print(f"[1/2] 三条副线初筛完成 ({addons['wall_s']}s)", flush=True)
        print("[2/2] 开始五大主线 12 代表窗架构初筛（Group A 6 臂 + Group B 5 臂）...", flush=True)
        big5 = _run_big5_screen(protocol_sha, locked, workers=args.workers)
        payload = {
            "mode": "screen",
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "protocol_sha256": protocol_sha,
            "total_wall_s": round(time.perf_counter() - t_all, 2),
            "big5": big5,
            "addons": addons,
        }
        out_path = OUT_ROOT / "m3_02_screen_summary.json"
    else:
        arms = [x.strip() for x in args.arms.split(",") if x.strip()]
        if not arms:
            raise SystemExit("finalist 模式必须传入 --arms")
        big5_fin = _run_big5_finalist(protocol_sha, locked, arms, workers=args.workers)
        payload = {
            "mode": "finalist",
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "protocol_sha256": protocol_sha,
            "total_wall_s": round(time.perf_counter() - t_all, 2),
            "big5_finalist": big5_fin,
        }
        out_path = OUT_ROOT / (args.out if args.out else "m3_02_finalist_summary.json")

    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== M3.02 ({args.mode}) 全部完成！总耗时 {payload['total_wall_s']}s | 汇总：{out_path} ===", flush=True)


if __name__ == "__main__":
    main()
