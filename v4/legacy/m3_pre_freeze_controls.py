"""V4 冻结前轻量受控对照：TGT 目标函数、老特征回检、扩池三强掩码/联赛编码。"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v4.legacy.m3_02_arch_runner import _month_bounds, _sigmoid_arr
from v4.legacy.m3_03_ablation_runner import FAMILIES_EARLY, FAMILIES_LIVE
from v4.legacy.m3_04_window_runner import HISTORY_START
from v4.legacy.m3_05_expanded_and_history_runner import (
    DEV_SEASONS, EARLY_PATH, GROUPS, LIVE_PATH, STRESS,
    _blocks, _dump, _evaluate_predictions, _features, _gate_detail, _metrics,
    _paired_ci_rows, _set_env, _windows,
)
from v4.legacy.m3_b1_big5_runner import EARLY_PARQUET, LIVE_PARQUET, _set_below_normal_priority
from v4.legacy.m3_schedule_utils import retrain_schedule
from v4.prediction.model_adapters import LightGBMAdapter, LogisticAdapter, XGBoostAdapter

OUT_DIR = ROOT / "output/v4/pre_freeze_controls"
SLIM_EARLY = (*FAMILIES_EARLY["F_ODDS_XM"], *FAMILIES_EARLY["F_FUND_EV11"], *FAMILIES_EARLY["F_TABLE_MOTIV"])
SLIM_LIVE = (*FAMILIES_LIVE["F_ODDS_XM"], *FAMILIES_LIVE["F_FUND_EV11"], *FAMILIES_LIVE["F_TABLE_MOTIV"], *FAMILIES_LIVE["F_LIVE_XI"])
EXPANDED_TIER1 = ("non_big5_secondary", "cup", "uefa")
_W: dict[str, Any] = {}


def _unit_to_3cls(unit: np.ndarray) -> np.ndarray:
    """0=输(<0), 1=走盘(==0), 2=赢(>0)。"""
    return np.where(unit > 0.0, 2, np.where(unit < 0.0, 0, 1)).astype(np.int64)


def _unit_to_5cls(unit: np.ndarray) -> np.ndarray:
    """0=全输(-1), 1=半输(-0.5), 2=走盘(0), 3=半赢(+0.5), 4=全赢(+1)。"""
    bins = np.array([-0.75, -0.25, 0.25, 0.75], dtype=np.float64)
    return np.digitize(unit, bins).astype(np.int64)


def _init_unified(path: str, features: tuple[str, ...]) -> None:
    _set_env()
    _set_below_normal_priority()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    keep = ("match_id", "domain", "league", "season", "kickoff_utc", "label_ready_at",
            "is_stress_2627", "market", "market_category", "direction", "line", "hk_odds", "y", "unit", *features)
    df = pl.read_parquet(path, columns=list(keep)).with_columns(
        pl.col("match_id").cast(pl.Int64),
        pl.col("kickoff_utc").str.to_datetime(time_zone="UTC", strict=True).alias("_ko"),
        pl.col("label_ready_at").str.to_datetime(time_zone="UTC", strict=True).alias("_ready"),
    ).filter((pl.col("market") != "1x2") & pl.col("y").is_not_null() & pl.col("y").is_finite()
             & pl.col("unit").is_not_null() & pl.col("unit").is_finite())
    _W.clear()
    _W.update({
        "df": df, "features": features,
        "x": df.select(features).to_numpy().astype(np.float64),
        "ko": df["_ko"].dt.epoch("ns").to_numpy().astype(np.int64),
        "ready": df["_ready"].dt.epoch("ns").to_numpy().astype(np.int64),
        "mid": df["match_id"].to_numpy().astype(np.int64),
        "y_unb": (df["unit"].to_numpy().astype(np.float64) >= 0.0).astype(np.int64),
        "y_win": (df["unit"].to_numpy().astype(np.float64) > 0.0).astype(np.int64),
        "unit": df["unit"].to_numpy().astype(np.float64),
        "stress": df["is_stress_2627"].to_numpy().astype(bool),
        "season": np.asarray(df["season"].to_list()),
        "domain": np.asarray(df["domain"].to_list()),
        "league": np.asarray(df["league"].to_list()),
        "market_category": np.asarray(df["market_category"].to_list()),
        "market": np.asarray(df["market"].to_list()),
        "kickoff": np.asarray(df["kickoff_utc"].to_list()),
    })


def _init_frozen(path: str, features: tuple[str, ...]) -> None:
    """加载 M3.03 冻结五大 Parquet，用于老特征小回检。"""
    _set_env()
    _set_below_normal_priority()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    schema = pl.scan_parquet(path).collect_schema().names()
    time_col = "kickoff_utc" if "kickoff_utc" in schema else "match_time"
    unit_col = "unit" if "unit" in schema else "net_unit"
    mcat_col = "market_category" if "market_category" in schema else "mcat"
    keep = [c for c in ("match_id", "league", "season", time_col, "market", mcat_col,
                        "price_origin", "hk_odds", "line", unit_col, *features) if c in schema]
    df = pl.read_parquet(path, columns=keep)
    if "price_origin" in df.columns:
        df = df.filter(~pl.col("price_origin").cast(pl.Utf8).str.to_lowercase().is_in(
            ("synthetic", "derived", "model_derived", "合成", "推导")))
    ko_expr = (pl.col(time_col).cast(pl.Datetime("us", "UTC")) if df.schema[time_col].is_temporal()
               else pl.col(time_col).str.to_datetime(time_zone="UTC", strict=False))
    df = df.with_columns(
        pl.col("match_id").cast(pl.Int64),
        ko_expr.alias("_ko"),
    ).with_columns(
        (pl.col("_ko") + pl.duration(minutes=150)).alias("_ready"),
    ).filter(pl.col("_ko").is_not_null() & pl.col(unit_col).is_not_null() & pl.col(unit_col).is_finite())
    mcat_raw = df[mcat_col].to_list() if mcat_col in df.columns else ["goal"] * len(df)
    _W.clear()
    _W.update({
        "df": df, "features": features,
        "x": df.select(list(features)).to_numpy().astype(np.float64),
        "ko": df["_ko"].dt.epoch("ns").to_numpy().astype(np.int64),
        "ready": df["_ready"].dt.epoch("ns").to_numpy().astype(np.int64),
        "mid": df["match_id"].to_numpy().astype(np.int64),
        "y_unb": (df[unit_col].to_numpy().astype(np.float64) >= 0.0).astype(np.int64),
        "unit": df[unit_col].to_numpy().astype(np.float64),
        "stress": np.asarray(df["season"].to_list()) == STRESS,
        "season": np.asarray(df["season"].to_list()),
        "domain": np.full(len(df), "big5"),
        "league": np.asarray(df["league"].to_list()),
        "market_category": np.asarray([str(m).lower() for m in mcat_raw]),
        "kickoff": np.asarray(df["_ko"].dt.strftime("%Y-%m-%dT%H:%M:%SZ").to_list()),
    })


def _fold_indices(mask: np.ndarray, ym: str, role: str, hist_months: int | None) -> tuple[np.ndarray, np.ndarray]:
    start_ns = int(_month_bounds(ym)[0].timestamp() * 1e9)
    end_ns = int(_month_bounds(ym)[1].timestamp() * 1e9)
    val_mask = mask & (_W["ko"] >= start_ns) & (_W["ko"] < end_ns)
    if role == "stress":
        val_mask &= (_W["season"] == STRESS) & _W["stress"]
        cutoff = int(datetime(2026, 8, 1, tzinfo=timezone.utc).timestamp() * 1e9)
    else:
        val_mask &= np.isin(_W["season"], DEV_SEASONS)
        cutoff = start_ns
    eligible = mask & (_W["ready"] < cutoff) & (_W["ko"] < cutoff) & (_W["season"] != STRESS) & ~_W["stress"]
    if hist_months is not None:
        eval_start, eval_end = _month_bounds(ym)
        hstart_dt = retrain_schedule(eval_start, eval_end, history_start=HISTORY_START,
                                     cadence_months=1, history_months=hist_months)[0].train_start
        eligible &= _W["ko"] >= int(hstart_dt.timestamp() * 1e9)
    train_idx = np.flatnonzero(eligible)
    ordered = train_idx[np.argsort(_W["ko"][train_idx], kind="mergesort")]
    n_cal = max(100, int(round(len(ordered) * 0.2))) if len(ordered) >= 500 else 0
    fit_idx = ordered[:-n_cal] if n_cal else ordered
    return fit_idx, np.flatnonzero(val_mask)


def _prep_xy(x_all: np.ndarray, fit_idx: np.ndarray, val_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xf, xv = x_all[fit_idx], x_all[val_idx]
    keep = np.isfinite(xf).any(axis=0)
    xf, xv = xf[:, keep], xv[:, keep]
    mu = np.nanmean(xf, axis=0)
    sd = np.nanstd(xf, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
    tr_std = np.ascontiguousarray(np.where(np.isfinite(xf), (xf - mu) / sd, 0.0))
    va_std = np.ascontiguousarray(np.where(np.isfinite(xv), (xv - mu) / sd, 0.0))
    tr_raw = np.where(np.isfinite(xf), xf, 0.0)
    va_raw = np.where(np.isfinite(xv), xv, 0.0)
    return tr_std, va_std, tr_raw, va_raw


def _fit_binary_a4(tr_std: np.ndarray, va_std: np.ndarray, tr_raw: np.ndarray, va_raw: np.ndarray,
                   y_fit: np.ndarray, seed: int) -> np.ndarray:
    w = np.ones(len(y_fit), dtype=np.float64)
    p1 = np.clip(_sigmoid_arr(LogisticAdapter().fit(tr_std, y_fit, w, seed=seed)(va_std).ravel()), 1e-6, 1 - 1e-6)
    p2 = np.clip(LightGBMAdapter().fit(tr_raw, y_fit, w, seed=seed)(va_raw).ravel(), 1e-6, 1 - 1e-6)
    p3 = np.clip(XGBoostAdapter().fit(tr_raw, y_fit, w, seed=seed)(va_raw).ravel(), 1e-6, 1 - 1e-6)
    return (p1 + p2 + p3) / 3.0


def _fit_multiclass_a4(tr_std: np.ndarray, va_std: np.ndarray, tr_raw: np.ndarray, va_raw: np.ndarray,
                       y_cls: np.ndarray, n_classes: int, seed: int) -> np.ndarray:
    """三头等权多分类（Logit + LGBM + XGB），保证类数齐全后按列对齐。"""
    present = np.unique(y_cls)
    remap = {int(c): i for i, c in enumerate(present)}
    y_mapped = np.array([remap[int(c)] for c in y_cls], dtype=np.int64)
    k = len(present)
    lr = LogisticRegression(C=0.5, max_iter=400, random_state=seed)
    lr.fit(tr_std, y_mapped)
    p_lr = lr.predict_proba(va_std)
    lgbm = lgb.LGBMClassifier(
        objective="multiclass", num_class=k, n_estimators=200, learning_rate=0.03,
        num_leaves=31, subsample_for_bin=50000, colsample_bytree=0.8, subsample=0.8,
        min_child_samples=40, random_state=seed, n_jobs=1, verbosity=-1,
    )
    lgbm.fit(tr_raw, y_mapped)
    p_lgb = lgbm.predict_proba(va_raw)
    xgbc = xgb.XGBClassifier(
        objective="multi:softprob", num_class=k, n_estimators=200, learning_rate=0.03,
        max_depth=5, subsample=0.8, colsample_bytree=0.8, min_child_weight=10,
        random_state=seed, n_jobs=1, verbosity=0, eval_metric="mlogloss",
    )
    xgbc.fit(tr_raw, y_mapped)
    p_xgb = xgbc.predict_proba(va_raw)
    avg_k = (p_lr + p_lgb + p_xgb) / 3.0
    full = np.full((len(va_raw), n_classes), 1e-6, dtype=np.float64)
    for col_i, orig_c in enumerate(present):
        full[:, int(orig_c)] = avg_k[:, col_i]
    full /= full.sum(axis=1, keepdims=True)
    return full


def _pack_rows(val_idx: np.ndarray, scores: np.ndarray, role: str, seed: int, arm_id: str) -> list[dict[str, Any]]:
    rows = []
    for j, ix in enumerate(val_idx):
        rows.append({
            "match_id": int(_W["mid"][ix]), "season": str(_W["season"][ix]),
            "market_category": str(_W["market_category"][ix]),
            "kickoff_utc": str(_W["kickoff"][ix]),
            "y": int(_W["y_unb"][ix]), "unit": float(_W["unit"][ix]),
            "prob_a4": float(scores[j]), "role": role, "seed": seed, "arm_id": arm_id,
        })
    return rows


def _worker_tgt(task: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    ym, role, seed = task["ym"], task["role"], task["seed"]
    mask = _W["domain"] == "big5"
    fit_idx, val_idx = _fold_indices(mask, ym, role, hist_months=36)
    if not len(val_idx) or len(fit_idx) < 100:
        return {"rows_by_arm": {}, "elapsed": time.perf_counter() - t0}
    tr_std, va_std, tr_raw, va_raw = _prep_xy(_W["x"], fit_idx, val_idx)
    p_unb = _fit_binary_a4(tr_std, va_std, tr_raw, va_raw, _W["y_unb"][fit_idx], seed)
    p_win = _fit_binary_a4(tr_std, va_std, tr_raw, va_raw, _W["y_win"][fit_idx], seed)
    p3 = _fit_multiclass_a4(tr_std, va_std, tr_raw, va_raw, _unit_to_3cls(_W["unit"][fit_idx]), 3, seed)
    p5 = _fit_multiclass_a4(tr_std, va_std, tr_raw, va_raw, _unit_to_5cls(_W["unit"][fit_idx]), 5, seed)
    # 将期望 unit（[-1, +1]）线性映射到 (0, 1) 便于统一计算排序与指标。
    eu3 = np.clip((p3[:, 2] - p3[:, 0] + 1.0) * 0.5, 1e-6, 1 - 1e-6)
    eu5_raw = p5[:, 4] + 0.5 * p5[:, 3] - 0.5 * p5[:, 1] - p5[:, 0]
    eu5 = np.clip((eu5_raw + 1.0) * 0.5, 1e-6, 1 - 1e-6)
    arms = {
        "TGT_UNB": p_unb,
        "TGT_WIN": p_win,
        "TGT_3CLS_UNB": np.clip(p3[:, 1] + p3[:, 2], 1e-6, 1 - 1e-6),
        "TGT_3CLS_EU": eu3,
        "TGT_5CLS_UNB": np.clip(p5[:, 2] + p5[:, 3] + p5[:, 4], 1e-6, 1 - 1e-6),
        "TGT_5CLS_EU": eu5,
    }
    return {"rows_by_arm": {k: _pack_rows(val_idx, sc, role, seed, k) for k, sc in arms.items()},
            "elapsed": time.perf_counter() - t0}


def _worker_old_feat(task: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    ym, role, seed, col_indices, arm_id = task["ym"], task["role"], task["seed"], task["col_indices"], task["arm_id"]
    mask = np.ones(len(_W["y_unb"]), dtype=bool)
    fit_idx, val_idx = _fold_indices(mask, ym, role, hist_months=task["hist_months"])
    if not len(val_idx) or len(fit_idx) < 100:
        return {"rows": [], "elapsed": time.perf_counter() - t0}
    tr_std, va_std, tr_raw, va_raw = _prep_xy(_W["x"][:, col_indices], fit_idx, val_idx)
    p = _fit_binary_a4(tr_std, va_std, tr_raw, va_raw, _W["y_unb"][fit_idx], seed)
    return {"rows": _pack_rows(val_idx, p, role, seed, arm_id), "elapsed": time.perf_counter() - t0}


def _worker_expanded(task: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    ym, role, seed, group_id = task["ym"], task["role"], task["seed"], task["group_id"]
    spec = GROUPS[group_id]
    mask = np.ones(len(_W["y_unb"]), dtype=bool)
    for col, allowed in spec.items():
        mask &= np.isin(_W[col], list(allowed))
    fit_idx, val_idx = _fold_indices(mask, ym, role, hist_months=36)
    if not len(val_idx) or len(fit_idx) < 100:
        return {"rows_by_arm": {}, "elapsed": time.perf_counter() - t0}
    x_base = _W["x"]
    x_mask = np.isnan(x_base).astype(np.float64)
    leagues = sorted(set(_W["league"][fit_idx].tolist()))
    x_lg = np.column_stack([(_W["league"] == lg).astype(np.float64) for lg in leagues]) if len(leagues) > 1 else np.empty((len(x_base), 0))
    variants = {
        "BASE": x_base,
        "ADD_MISSING_MASK": np.hstack([x_base, x_mask]),
        "ADD_MASK_PLUS_LEAGUE_OH": np.hstack([x_base, x_mask, x_lg]) if x_lg.shape[1] else np.hstack([x_base, x_mask]),
    }
    out = {}
    for arm_id, x_mat in variants.items():
        tr_std, va_std, tr_raw, va_raw = _prep_xy(x_mat, fit_idx, val_idx)
        p = _fit_binary_a4(tr_std, va_std, tr_raw, va_raw, _W["y_unb"][fit_idx], seed)
        out[arm_id] = _pack_rows(val_idx, p, role, seed, arm_id)
    return {"rows_by_arm": out, "elapsed": time.perf_counter() - t0}


def _run_pool(fn, tasks: list[dict[str, Any]], init_fn, init_args: tuple, workers: int, label: str) -> list[dict[str, Any]]:
    results, t0 = [], time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=init_fn, initargs=init_args) as pool:
        futs = [pool.submit(fn, t) for t in tasks]
        for n, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            results.append(res)
            el = time.perf_counter() - t0
            eta = el / n * (len(tasks) - n)
            if n == len(tasks) or n % max(1, len(tasks) // 4) == 0:
                print(f"[{n}/{len(tasks)}] {label} 本步 {res['elapsed']:.1f}s，累计 {el:.1f}s，ETA {eta:.1f}s", flush=True)
    return results


def run_tgt(workers: int) -> None:
    doc: dict[str, Any] = {"seeds": [37, 101], "history": "H_36M_NONE_1M", "tracks": {}}
    for track, path in (("early", EARLY_PATH), ("live", LIVE_PATH)):
        features = _features(path)
        dev, stress = _windows(path, features)
        tasks = [{"ym": ym, "role": role, "seed": seed}
                 for seed in (37, 101) for role, ms in (("dev", dev), ("stress", stress)) for ym in ms]
        res = _run_pool(_worker_tgt, tasks, _init_unified, (str(path), features), workers, f"TGT {track}")
        arm_rows: dict[str, list[dict[str, Any]]] = {}
        for r in res:
            for k, rows in r["rows_by_arm"].items():
                arm_rows.setdefault(k, []).extend(rows)
        product = "big5_early" if track == "early" else "big5_live"
        base_by_seed = {s: [x for x in arm_rows["TGT_UNB"] if x["role"] == "dev" and x["seed"] == s] for s in (37, 101)}
        track_doc: dict[str, Any] = {"arms": {}}
        for arm_id, rows in arm_rows.items():
            per_seed = {str(s): {
                "dev": _evaluate_predictions([x for x in rows if x["role"] == "dev" and x["seed"] == s]),
                "stress": _evaluate_predictions([x for x in rows if x["role"] == "stress" and x["seed"] == s]),
            } for s in (37, 101)}
            gates = {}
            if arm_id != "TGT_UNB":
                for s in (37, 101):
                    cand = [x for x in rows if x["role"] == "dev" and x["seed"] == s]
                    gates[str(s)] = _gate_detail(_metrics(base_by_seed[s]), _metrics(cand),
                                                 _paired_ci_rows(base_by_seed[s], cand), product)
            mean_dev = {k: float(np.mean([per_seed[str(s)]["dev"]["overall"][k] for s in (37, 101)]))
                        for k in ("top25_unbeaten_rate", "log_loss", "ic", "pure_units", "daily_max_drawdown")}
            track_doc["arms"][arm_id] = {"mean_dev": mean_dev, "per_seed": per_seed, "gate_by_seed_vs_UNB": gates}
        doc["tracks"][track] = track_doc
    _dump(OUT_DIR / "check1_tgt_summary.json", doc)


def run_old_feat(workers: int) -> None:
    doc: dict[str, Any] = {"seed": 37, "history": "H_36M_NONE_1M", "tracks": {}}
    for track, fpath, upath in (("early", EARLY_PARQUET, EARLY_PATH), ("live", LIVE_PARQUET, LIVE_PATH)):
        fams = FAMILIES_EARLY if track == "early" else FAMILIES_LIVE
        slim = SLIM_EARLY if track == "early" else SLIM_LIVE
        all_cols = tuple(dict.fromkeys((*slim, *fams["F_HIST_LINE"], *fams["F_REF_CARD"])))
        idx_map = {c: i for i, c in enumerate(all_cols)}
        arm_specs = {
            "SLIM_LOCKED": [idx_map[c] for c in slim],
            "SLIM_PLUS_HIST_LINE": [idx_map[c] for c in (*slim, *fams["F_HIST_LINE"])],
            "SLIM_PLUS_REF_CARD": [idx_map[c] for c in (*slim, *fams["F_REF_CARD"])],
            "SLIM_PLUS_BOTH": [idx_map[c] for c in all_cols],
        }
        dev, stress = _windows(upath, ())
        product = "big5_early" if track == "early" else "big5_live"
        track_doc: dict[str, Any] = {"arms": {}}
        base_dev: list[dict[str, Any]] = []
        for arm_id, col_idx in arm_specs.items():
            tasks = [{"ym": ym, "role": role, "seed": 37, "col_indices": col_idx, "arm_id": arm_id, "hist_months": 36}
                     for role, ms in (("dev", dev), ("stress", stress)) for ym in ms]
            res = _run_pool(_worker_old_feat, tasks, _init_frozen, (str(fpath), all_cols), workers, f"old_feat {track}/{arm_id}")
            rows = [x for r in res for x in r["rows"]]
            dev_rows = [x for x in rows if x["role"] == "dev"]
            stress_rows = [x for x in rows if x["role"] == "stress"]
            if arm_id == "SLIM_LOCKED":
                base_dev = dev_rows
                gate = None
            else:
                gate = _gate_detail(_metrics(base_dev), _metrics(dev_rows), _paired_ci_rows(base_dev, dev_rows), product)
            track_doc["arms"][arm_id] = {"dev": _evaluate_predictions(dev_rows),
                                         "stress": _evaluate_predictions(stress_rows), "gate_vs_SLIM": gate}
        doc["tracks"][track] = track_doc
    _dump(OUT_DIR / "check2_old_feat_summary.json", doc)


def run_expanded_ctrl(workers: int) -> None:
    doc: dict[str, Any] = {"seed": 37, "history": "H_36M_NONE_1M", "groups": {}}
    for track, path in (("early", EARLY_PATH), ("live", LIVE_PATH)):
        features = _features(path)
        dev, stress = _windows(path, features)
        product = "big5_early" if track == "early" else "big5_live"
        for group_id in EXPANDED_TIER1:
            tasks = [{"ym": ym, "role": role, "seed": 37, "group_id": group_id}
                     for role, ms in (("dev", dev), ("stress", stress)) for ym in ms]
            res = _run_pool(_worker_expanded, tasks, _init_unified, (str(path), features), workers, f"exp_ctrl {track}/{group_id}")
            arm_rows: dict[str, list[dict[str, Any]]] = {}
            for r in res:
                for k, rows in r["rows_by_arm"].items():
                    arm_rows.setdefault(k, []).extend(rows)
            base_dev = [x for x in arm_rows.get("BASE", []) if x["role"] == "dev"]
            gdoc: dict[str, Any] = {"arms": {}}
            for arm_id in ("BASE", "ADD_MISSING_MASK", "ADD_MASK_PLUS_LEAGUE_OH"):
                rows = arm_rows.get(arm_id, [])
                dev_rows = [x for x in rows if x["role"] == "dev"]
                stress_rows = [x for x in rows if x["role"] == "stress"]
                gate = None if arm_id == "BASE" or not base_dev else _gate_detail(
                    _metrics(base_dev), _metrics(dev_rows), _paired_ci_rows(base_dev, dev_rows), product)
                gdoc["arms"][arm_id] = {"dev": _evaluate_predictions(dev_rows),
                                        "stress": _evaluate_predictions(stress_rows), "gate_vs_BASE": gate}
            doc["groups"][f"{track}/{group_id}"] = gdoc
    _dump(OUT_DIR / "check4_expanded_ctrl_summary.json", doc)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("tgt", "old_feat", "expanded_ctrl", "all"), required=True)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    _set_env()
    _set_below_normal_priority()
    if args.mode in ("tgt", "all"):
        run_tgt(args.workers)
    if args.mode in ("old_feat", "all"):
        run_old_feat(args.workers)
    if args.mode in ("expanded_ctrl", "all"):
        run_expanded_ctrl(args.workers)


if __name__ == "__main__":
    main()
