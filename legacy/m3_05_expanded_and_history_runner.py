"""M3.05 扩池独立基线与 Big5 历史长度/衰减/周期实验。"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.exceptions import ConvergenceWarning

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from infrastructure.fast_bootstrap import paired_cluster_bootstrap
from legacy.m3_02_arch_runner import _month_bounds, _sigmoid_arr
from legacy.m3_04_window_runner import HISTORY_START
from legacy.m3_schedule_utils import effective_sample_size, exponential_weights, retrain_schedule
from legacy.m3_b1_big5_runner import _set_below_normal_priority
from legacy.m3_protocol import load_protocol
from prediction.model_adapters import LightGBMAdapter, LogisticAdapter, XGBoostAdapter

EARLY_PATH = ROOT / "output/nextgen/unified_features/unified_early1900_slim17.parquet"
LIVE_PATH = ROOT / "output/nextgen/unified_features/unified_live_slim30.parquet"
EXPANDED_OUT = ROOT / "output/nextgen/expanded_baselines/expanded_baselines_summary.json"
SCREEN_OUT = ROOT / "output/nextgen/m3_05_history/m3_05_screen_summary.json"
FINAL_OUT = ROOT / "output/nextgen/m3_05_history/m3_05_finalist_summary.json"
RAW_DIR = ROOT / "output/nextgen/m3_05_history/raw_oof"
DEV_SEASONS = ("2022-23", "2023-24", "2024-25", "2025-26")
STRESS = "2026-27"
SCREEN_WINDOWS = ("2022-10", "2023-01", "2023-04", "2023-10", "2024-01", "2024-04",
                  "2024-10", "2025-01", "2025-04", "2025-10", "2026-01", "2026-04")
ARMS = {
    "H_24M_NONE_1M": (24, None, 1), "H_36M_NONE_1M": (36, None, 1),
    "H_48M_NONE_1M": (48, None, 1), "H_ALL_NONE_1M": (None, None, 1),
    "H_ALL_HL180_1M": (None, 180, 1), "H_ALL_HL365_1M": (None, 365, 1),
    "H_ALL_HL730_1M": (None, 730, 1), "H_ALL_NONE_2M": (None, None, 2),
    "H_ALL_NONE_3M": (None, None, 3),
}
GROUPS = {
    "non_big5_secondary": {"league": {"英冠", "西乙", "意乙", "德乙", "法乙"}},
    "portugal_eredivisie": {"league": {"葡超", "荷甲"}},
    "uefa": {"domain": {"uefa"}}, "cup": {"domain": {"cup"}},
    "national": {"domain": {"national"}},
    "ctrl_big5_plus_nonbig5_eval_big5": {"domain": {"big5", "non_big5"}},
}
_S: dict[str, Any] = {}


def _set_env() -> None:
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"


def _features(path: Path) -> tuple[str, ...]:
    schema = pl.scan_parquet(path).collect_schema()
    meta = {"match_id", "league_id", "domain", "league", "season", "kickoff_utc", "cutoff_utc",
            "label_ready_at", "label_ready_source", "is_stress_2627", "market", "market_category",
            "direction", "line", "hk_odds", "quote_source", "quote_ts", "y", "unit"}
    return tuple(name for name, dtype in schema.items() if name not in meta and dtype.is_numeric())


def _init_worker(path: str, feature_cols: tuple[str, ...]) -> None:
    """每个 worker 仅按需投影该轨字段，绝不经任务参数传递数据表。"""
    _set_env()
    _set_below_normal_priority()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    keep = ("match_id", "domain", "league", "season", "kickoff_utc", "label_ready_at",
            "is_stress_2627", "market", "market_category", "direction", "line", "hk_odds", "y", "unit", *feature_cols)
    df = pl.read_parquet(path, columns=list(keep)).with_columns(
        pl.col("match_id").cast(pl.Int64),
        pl.col("kickoff_utc").str.to_datetime(time_zone="UTC", strict=True).alias("_ko"),
        pl.col("label_ready_at").str.to_datetime(time_zone="UTC", strict=True).alias("_ready"),
        pl.col("kickoff_utc").str.slice(0, 10).alias("_day"),
    ).filter((pl.col("market") != "1x2") & pl.col("y").is_not_null() & pl.col("y").is_finite()
             & pl.col("unit").is_not_null() & pl.col("unit").is_finite())
    _S.clear()
    _S.update({"df": df, "features": feature_cols,
               "ko": df["_ko"].dt.epoch("ns").to_numpy().astype(np.int64),
               "ready": df["_ready"].dt.epoch("ns").to_numpy().astype(np.int64),
               "mid": df["match_id"].to_numpy().astype(np.int64),
               # 与 M3.01-M3.03 统一采用不败率口径 y_unb（unit >= 0，含赢/半赢/走盘），避免与纯赢率 y_win 混淆。
               "y": (df["unit"].to_numpy().astype(np.float64) >= 0.0).astype(np.int64),
               "unit": df["unit"].to_numpy().astype(np.float64),
               "stress": df["is_stress_2627"].to_numpy().astype(bool),
               "season": np.asarray(df["season"].to_list()), "domain": np.asarray(df["domain"].to_list()),
               "league": np.asarray(df["league"].to_list()), "market_category": np.asarray(df["market_category"].to_list()),
               "market": np.asarray(df["market"].to_list()), "direction": np.asarray(df["direction"].to_list()),
               "line": df["line"].to_numpy(), "odds": df["hk_odds"].to_numpy(),
               "kickoff": np.asarray(df["kickoff_utc"].to_list()), "days": np.asarray(df["_day"].to_list())})


def _group_mask(group_id: str) -> np.ndarray:
    spec = {"domain": {"big5"}} if group_id == "big5" else GROUPS[group_id]
    mask = np.ones(len(_S["y"]), dtype=bool)
    for col, allowed in spec.items():
        mask &= np.isin(_S[col], list(allowed))
    return mask


def _fit_heads(fit_idx: np.ndarray, val_idx: np.ndarray, seed: int, weights: np.ndarray | None = None) -> dict[str, np.ndarray]:
    x = _S["df"].select(_S["features"]).to_numpy().astype(np.float64)
    xf, xv = x[fit_idx], x[val_idx]
    # 折内剔除训练折完全无观测特征；其余缺失只在剩余列上按模型既定零填入口径处理。
    keep = np.isfinite(xf).any(axis=0)
    xf, xv = xf[:, keep], xv[:, keep]
    if xf.shape[1] == 0 or len(np.unique(_S["y"][fit_idx])) < 2:
        raise ValueError("拟合折无可用特征或标签单类")
    w = np.ones(len(fit_idx), dtype=np.float64) if weights is None else weights
    mu = np.nanmean(xf, axis=0)
    sd = np.nanstd(xf, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
    train = np.where(np.isfinite(xf), (xf - mu) / sd, 0.0)
    valid = np.where(np.isfinite(xv), (xv - mu) / sd, 0.0)
    logit = LogisticAdapter().fit(np.ascontiguousarray(train), _S["y"][fit_idx], w, seed=seed)
    lgb = LightGBMAdapter().fit(np.where(np.isfinite(xf), xf, 0.0), _S["y"][fit_idx], w, seed=seed)
    xgb = XGBoostAdapter().fit(np.where(np.isfinite(xf), xf, 0.0), _S["y"][fit_idx], w, seed=seed)
    return {"prob_logit": np.clip(_sigmoid_arr(logit(np.ascontiguousarray(valid)).ravel()), 1e-6, 1-1e-6),
            "prob_lgbm": np.clip(lgb(np.where(np.isfinite(xv), xv, 0.0)).ravel(), 1e-6, 1-1e-6),
            "prob_xgb": np.clip(xgb(np.where(np.isfinite(xv), xv, 0.0)).ravel(), 1e-6, 1-1e-6)}


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"rows": 0, "matches": 0}
    y = np.asarray([r["y"] for r in rows], dtype=np.int64)
    p = np.asarray([r["prob_a4"] for r in rows], dtype=np.float64)
    mids = np.asarray([r["match_id"] for r in rows], dtype=np.int64)
    best = {}
    for i, mid in enumerate(mids):
        if mid not in best or p[i] > p[best[mid]]:
            best[mid] = i
    chosen = sorted(best.values(), key=lambda i: (-p[i], int(mids[i])))[:max(1, round(len(best) * .25))]
    byday: dict[str, float] = {}
    for i in chosen:
        byday[rows[i]["kickoff_utc"][:10]] = byday.get(rows[i]["kickoff_utc"][:10], 0.) + float(rows[i]["unit"])
    equity = np.r_[0., np.cumsum([byday[d] for d in sorted(byday)])]
    return {"rows": len(rows), "matches": len(best), "top25_unbeaten_rate": float(y[chosen].mean()),
            "log_loss": float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p))),
            "ic": float(np.corrcoef(p, y)[0, 1]) if np.std(p) and np.std(y) else 0.,
            "pure_units": float(sum(rows[i]["unit"] for i in chosen)),
            "daily_max_drawdown": float(np.max(np.maximum.accumulate(equity)-equity))}


def _predict_block(task: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    role, seed = task["role"], task["seed"]
    group_id = task.get("group_id")
    mask = _group_mask(group_id) if group_id else np.ones(len(_S["y"]), dtype=bool)
    months = task["months"]
    first, last = months[0], months[-1]
    start_ns = int(_month_bounds(first)[0].timestamp()*1e9)
    end_ns = int(_month_bounds(last)[1].timestamp()*1e9)
    val_mask = mask & ( _S["ko"] >= start_ns) & (_S["ko"] < end_ns)
    if task.get("eval_domain"):
        val_mask &= np.isin(_S["domain"], task["eval_domain"])
    if role == "stress":
        val_mask &= (_S["season"] == STRESS) & _S["df"]["is_stress_2627"].to_numpy()
        cutoff = int(datetime(2026, 8, 1, tzinfo=timezone.utc).timestamp()*1e9)
    else:
        cutoff = start_ns
        val_mask &= np.isin(_S["season"], DEV_SEASONS)
    val_idx = np.flatnonzero(val_mask)
    eligible = mask & (_S["ready"] < cutoff) & (_S["ko"] < cutoff) & (_S["season"] != STRESS) & ~_S["stress"]
    hist_months, half_life, _ = task.get("arm", (None, None, 1))
    if hist_months is not None:
        eval_start, eval_end = _month_bounds(first)
        hstart_dt = retrain_schedule(eval_start, eval_end, history_start=HISTORY_START,
                                     cadence_months=1, history_months=hist_months)[0].train_start
        hstart = int(hstart_dt.timestamp() * 1e9)
        eligible &= _S["ko"] >= hstart
    train_idx = np.flatnonzero(eligible)
    # 与 M3.03 对齐：近期 20% 作为隔离 cal_tail，不进入本轮参数拟合。
    ordered = train_idx[np.argsort(_S["ko"][train_idx], kind="mergesort")]
    n_cal = max(100, int(round(len(ordered) * .2))) if len(ordered) >= 500 else 0
    fit_idx = ordered[:-n_cal] if n_cal else ordered
    cal_idx = ordered[-n_cal:] if n_cal else np.empty(0, dtype=np.int64)
    if not len(val_idx):
        return {"status": "EMPTY", "predictions": [], "fit_calls": 0, "elapsed": time.perf_counter()-started}
    if len(fit_idx) < 100:
        return {"status": "INSUFFICIENT", "predictions": [], "fit_calls": 0, "elapsed": time.perf_counter()-started}
    weights = None
    ess = float(len(fit_idx))
    if half_life:
        ages = (cutoff-_S["ko"][fit_idx])/86400e9
        weights = exponential_weights(ages, half_life)
        ess = effective_sample_size(weights)
    emit_cal = bool(task.get("emit_cal_tail", False)) and len(cal_idx) > 0
    pred_idx = np.concatenate([val_idx, cal_idx]) if emit_cal else val_idx
    heads = _fit_heads(fit_idx, pred_idx, seed, weights)
    heads["prob_a4"] = np.mean(np.column_stack(tuple(heads.values())), axis=1)
    rows = []
    n_val = len(val_idx)
    for j, ix in enumerate(pred_idx):
        rows.append({"match_id": int(_S["mid"][ix]), "season": str(_S["season"][ix]), "domain": str(_S["domain"][ix]),
                     "league": str(_S["league"][ix]), "market": str(_S["market"][ix]),
                     "market_category": str(_S["market_category"][ix]), "direction": str(_S["direction"][ix]),
                     "line": None if not np.isfinite(_S["line"][ix]) else float(_S["line"][ix]),
                     "hk_odds": None if not np.isfinite(_S["odds"][ix]) else float(_S["odds"][ix]),
                     "kickoff_utc": str(_S["kickoff"][ix]), "y": int(_S["y"][ix]), "unit": float(_S["unit"][ix]),
                     "seed": seed, "arm_id": task.get("arm_id", "EXPANDED"), "role": role,
                     "eval_window": first,
                     "prob_logit": float(heads["prob_logit"][j]), "prob_lgbm": float(heads["prob_lgbm"][j]),
                     "prob_xgb": float(heads["prob_xgb"][j]), "prob_a4": float(heads["prob_a4"][j]),
                     "cal_tail": bool(j >= n_val)})
    return {"status": "DONE", "predictions": rows, "fit_calls": 1, "fit_rows": len(fit_idx), "cal_tail_rows": n_cal,
            "ess": ess, "elapsed": time.perf_counter()-started}


def _run_tasks(tasks: list[dict[str, Any]], path: Path, features: tuple[str, ...], workers: int, label: str) -> list[dict[str, Any]]:
    results = []
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(path), features)) as pool:
        futures = [pool.submit(_predict_block, task) for task in tasks]
        for n, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            elapsed = time.perf_counter()-started
            eta = elapsed/n*(len(tasks)-n)
            print(f"[{n}/{len(tasks)}] {label} 本步 {results[-1]['elapsed']:.1f}s，累计 {elapsed:.1f}s，ETA {eta:.1f}s", flush=True)
    return results


def _windows(path: Path, feature_cols: tuple[str, ...]) -> tuple[list[str], list[str]]:
    # 复用 M3.01 已验收的有效窗；不把休赛月或未完成窗计入分母。
    track = "big5_early" if "early" in path.name else "big5_live"
    summary = ROOT / "output/nextgen/m3_01_b1/big5" / track / "b1_summary.json"
    receipt = json.loads(summary.read_text(encoding="utf-8"))["receipts"]
    dev = [r["ym"] for r in receipt if r["role"] == "dev" and r["status"] == "DONE"]
    stress = [r["ym"] for r in receipt if r["role"] == "stress" and r["status"] == "DONE"]
    return dev, stress


def _blocks(windows: list[str], cadence: int) -> list[list[str]]:
    """自然月差小于周期时复用模型；跨休赛间隔在新窗期初重训。"""
    if not windows:
        return []
    groups, current = [], [windows[0]]
    anchor = int(windows[0][:4]) * 12 + int(windows[0][5:7])
    for ym in windows[1:]:
        month = int(ym[:4]) * 12 + int(ym[5:7])
        if month - anchor >= cadence:
            groups.append(current)
            current = [ym]
            anchor = month
        else:
            current.append(ym)
    groups.append(current)
    return groups


def _evaluate_predictions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = {"overall": _metrics(rows), "markets": {}}
    for category in ("goal", "corner", "card"):
        subset = [r for r in rows if r["market_category"] == category]
        if subset:
            result["markets"][category] = _metrics(subset)
    return result


def _paired_ci_rows(base_rows: list[dict[str, Any]], cand_rows: list[dict[str, Any]]) -> dict[str, Any]:
    def selected(rows: list[dict[str, Any]]) -> dict[int, int]:
        best: dict[int, dict[str, Any]] = {}
        for row in rows:
            mid = int(row["match_id"])
            if mid not in best or row["prob_a4"] > best[mid]["prob_a4"]:
                best[mid] = row
        ranked = sorted(best.values(), key=lambda row: (-row["prob_a4"], int(row["match_id"])))
        k = max(1, round(len(ranked) * .25))
        return {int(row["match_id"]): int(row["y"]) for row in ranked[:k]}
    left, right = selected(base_rows), selected(cand_rows)
    mids = np.asarray(sorted(set(left) | set(right)), dtype=np.int64)
    nums = np.zeros((len(mids), 2), dtype=np.float64)
    dens = np.zeros((len(mids), 2), dtype=np.float64)
    for i, mid in enumerate(mids):
        for col, choices in enumerate((left, right)):
            if int(mid) in choices:
                dens[i, col] = 1.
                nums[i, col] = choices[int(mid)]
    result = paired_cluster_bootstrap(mids, nums, dens, n_resamples=2000, seed=42, zero_denominator="report")
    return {key: result[key] for key in ("difference", "ci_low", "ci_high", "status")}


def _gate_detail(base: dict[str, Any], cand: dict[str, Any], ci: dict[str, Any], product: str) -> dict[str, Any]:
    lock = load_protocol()["protocol"]["decision"]["final_threshold_lock"]["values"][product]
    delta = cand["top25_unbeaten_rate"] - base["top25_unbeaten_rate"]
    detail = {"top25_delta": delta, "paired_ci95": ci,
              "log_loss_delta": cand["log_loss"] - base["log_loss"],
              "ic_delta": cand["ic"] - base["ic"],
              "pure_units_delta": cand["pure_units"] - base["pure_units"],
              "drawdown_ratio": cand["daily_max_drawdown"] / base["daily_max_drawdown"] if base["daily_max_drawdown"] else None,
              "coverage_ratio": cand["matches"] / base["matches"] if base["matches"] else None}
    detail["pass"] = bool(ci["ci_low"] is not None
        and ci["ci_low"] >= lock["top_k_25pct_ci95_low_min_delta"]
        and delta >= lock["top_k_25pct_point_min_delta"]
        and detail["log_loss_delta"] <= lock["log_loss_max_delta"]
        and detail["ic_delta"] >= lock["ic_min_delta"]
        and detail["drawdown_ratio"] is not None and detail["drawdown_ratio"] <= lock["drawdown_max_ratio"]
        and detail["coverage_ratio"] is not None and detail["coverage_ratio"] >= lock["coverage_total_min_ratio"])
    return detail


def _screen_arm(path: Path, features: tuple[str, ...], track: str, arm_id: str,
                config: tuple[int | None, int | None, int], workers: int) -> dict[str, Any]:
    # M3.05 历史权重周期仅在纯血五大（domain=big5）上评估，严禁混入非五大/国家队赛事。
    tasks = [{"role": "dev", "seed": 37, "months": block, "arm": config, "arm_id": arm_id,
              "group_id": "big5", "eval_domain": ["big5"]}
             for block in _blocks(list(SCREEN_WINDOWS), config[2])]
    receipts = _run_tasks(tasks, path, features, workers, f"screen {track}/{arm_id}")
    rows = [row for receipt in receipts for row in receipt["predictions"]]
    return {"metrics": _evaluate_predictions(rows), "predictions": rows,
            "fits": sum(r["fit_calls"] for r in receipts), "fit_seconds": round(sum(r["elapsed"] for r in receipts), 2),
            "mean_ess": float(np.mean([r["ess"] for r in receipts if r.get("ess") is not None])) if receipts else 0.}


def _run_screen(workers: int) -> dict[str, Any]:
    docs: dict[str, Any] = {"windows": list(SCREEN_WINDOWS), "seed": 37, "tracks": {}}
    for track, path in (("early", EARLY_PATH), ("live", LIVE_PATH)):
        features = _features(path)
        arms = {arm_id: _screen_arm(path, features, track, arm_id, config, workers)
                for arm_id, config in ARMS.items()}
        baseline = arms["H_36M_NONE_1M"]["metrics"]["overall"]
        docs["tracks"][track] = {
            arm_id: {"metrics": value["metrics"], "fits": value["fits"], "fit_seconds": value["fit_seconds"],
                     "mean_ess": value["mean_ess"],
                     "delta_top25_vs_B1": value["metrics"]["overall"].get("top25_unbeaten_rate", 0.)
                     - baseline.get("top25_unbeaten_rate", 0.),
                     "paired_ci95_vs_B1": None if arm_id == "H_36M_NONE_1M" else _paired_ci_rows(
                         arms["H_36M_NONE_1M"]["predictions"], value["predictions"])}
            for arm_id, value in arms.items()}
    _dump(SCREEN_OUT, docs)
    return docs


def _select_finalists(screen: dict[str, Any], track: str) -> list[str]:
    entries = screen["tracks"][track]
    candidates = [arm for arm in ARMS if arm != "H_36M_NONE_1M"]
    def rank(arm: str) -> tuple[float, float, float]:
        metrics = entries[arm]["metrics"]["overall"]
        return (metrics.get("top25_unbeaten_rate", 0.), -metrics.get("log_loss", 1.),
                -metrics.get("daily_max_drawdown", 1e9))
    return ["H_36M_NONE_1M", *sorted(candidates, key=rank, reverse=True)[:3]]


def _run_finalist(workers: int) -> None:
    screen = json.loads(SCREEN_OUT.read_text(encoding="utf-8")) if SCREEN_OUT.exists() else _run_screen(workers)
    final: dict[str, Any] = {"seeds": [37, 101], "tracks": {}}
    for track, path in (("early", EARLY_PATH), ("live", LIVE_PATH)):
        features = _features(path)
        dev, stress = _windows(path, features)
        if len(dev) != 41 or len(stress) != 5:
            raise ValueError(f"窗口合同错误 {track}: Dev={len(dev)}, stress={len(stress)}")
        arm_ids = _select_finalists(screen, track)
        track_doc: dict[str, Any] = {"arms": {}, "windows_dev": len(dev), "windows_stress": len(stress)}
        raw_rows = []
        seed_rows_by_arm: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for arm_id in arm_ids:
            config = ARMS[arm_id]
            arm_rows, receipts = [], []
            for seed in (37, 101):
                for role, windows in (("dev", dev), ("stress", stress)):
                    tasks = [{"role": role, "seed": seed, "months": block, "arm": config, "arm_id": arm_id,
                              "group_id": "big5", "eval_domain": ["big5"]}
                             for block in _blocks(windows, config[2])]
                    done = _run_tasks(tasks, path, features, workers, f"finalist {track}/{arm_id}/{seed}/{role}")
                    receipts.extend(done)
                    arm_rows.extend(row for receipt in done for row in receipt["predictions"])
            dev_rows = [r for r in arm_rows if r["role"] == "dev"]
            seed_rows = {seed: [r for r in dev_rows if r["seed"] == seed] for seed in (37, 101)}
            per_seed = {str(seed): {
                "dev": _evaluate_predictions(seed_rows[seed]),
                "stress": _evaluate_predictions([r for r in arm_rows if r["seed"] == seed and r["role"] == "stress"]),
            } for seed in (37, 101)}
            gate_by_seed = {}
            baseline_seed_rows = seed_rows_by_arm.get("H_36M_NONE_1M", {})
            for seed in (37, 101):
                if arm_id == "H_36M_NONE_1M":
                    continue
                base_metric = _metrics(baseline_seed_rows[str(seed)])
                candidate_metric = _metrics(seed_rows[seed])
                gate_by_seed[str(seed)] = _gate_detail(base_metric, candidate_metric,
                                                       _paired_ci_rows(baseline_seed_rows[str(seed)], seed_rows[seed]),
                                                       "big5_early" if track == "early" else "big5_live")
            scalar_keys = ("top25_unbeaten_rate", "log_loss", "ic", "pure_units", "daily_max_drawdown")
            mean = {key: float(np.mean([per_seed[str(seed)]["dev"]["overall"][key] for seed in (37, 101)]))
                    for key in scalar_keys}
            track_doc["arms"][arm_id] = {
                "dev": _evaluate_predictions(dev_rows),
                "stress": _evaluate_predictions([r for r in arm_rows if r["role"] == "stress"]),
                "per_seed": per_seed, "mean": mean, "gate_by_seed_vs_B1": gate_by_seed,
                "fits": sum(r["fit_calls"] for r in receipts),
                "fit_seconds": round(sum(r["elapsed"] for r in receipts), 2),
            }
            seed_rows_by_arm[arm_id] = {str(seed): seed_rows[seed] for seed in (37, 101)}
            raw_rows.extend(arm_rows)
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        target = RAW_DIR / f"big5_{track}_finalist_oof.parquet"
        pl.DataFrame(raw_rows).with_columns(pl.col("match_id").cast(pl.Int64)).write_parquet(target, compression="zstd")
        track_doc["raw_oof"] = {"path": str(target.relative_to(ROOT)), "rows": len(raw_rows), "bytes": target.stat().st_size}
        final["tracks"][track] = track_doc
    _dump(FINAL_OUT, final)


def _dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _run_expanded(workers: int) -> None:
    docs = {"seed": 37, "model": "A4_STD_LGBM_XGB", "groups": {}}
    for track, path in (("early", EARLY_PATH), ("live", LIVE_PATH)):
        features = _features(path)
        dev, stress = _windows(path, features)
        if len(dev) != 41 or len(stress) != 5:
            raise ValueError(f"窗口合同错误 {track}: Dev={len(dev)}, stress={len(stress)}")
        for group_id in GROUPS:
            train_groups = ("ctrl_big5_plus_nonbig5_eval_big5",) if group_id == "ctrl_big5_plus_nonbig5_eval_big5" else (group_id,)
            eval_domain = ["big5"] if group_id == "ctrl_big5_plus_nonbig5_eval_big5" else None
            tasks = [{"role": "dev", "seed": 37, "months": [m], "group_id": train_groups[0], "eval_domain": eval_domain} for m in dev]
            tasks += [{"role": "stress", "seed": 37, "months": [m], "group_id": train_groups[0], "eval_domain": eval_domain} for m in stress]
            result = _run_tasks(tasks, path, features, workers, f"expanded {track}/{group_id}")
            predictions = [row for receipt in result for row in receipt["predictions"]]
            doc = {role: _evaluate_predictions([r for r in predictions if r["role"] == role]) for role in ("dev", "stress")}
            doc.update({"windows_dev": len(dev), "windows_stress": len(stress), "fits": sum(r["fit_calls"] for r in result),
                        "fit_seconds": round(sum(r["elapsed"] for r in result), 2)})
            docs["groups"][f"{track}/{group_id}"] = doc
            if group_id == "ctrl_big5_plus_nonbig5_eval_big5":
                baseline_tasks = [{"role": role, "seed": 37, "months": [m], "group_id": "big5", "eval_domain": ["big5"]}
                                  for role, months in (("dev", dev), ("stress", stress)) for m in months]
                baseline_receipts = _run_tasks(baseline_tasks, path, features, workers, f"expanded {track}/pure_big5_baseline")
                baseline_rows = [row for receipt in baseline_receipts for row in receipt["predictions"]]
                base_metrics = {role: _evaluate_predictions([r for r in baseline_rows if r["role"] == role]) for role in ("dev", "stress")}
                doc["pure_big5_baseline"] = base_metrics
                doc["vs_pure_big5"] = {role: {
                    "top25_delta": doc[role]["overall"].get("top25_unbeaten_rate", 0.) - base_metrics[role]["overall"].get("top25_unbeaten_rate", 0.),
                    "log_loss_delta": doc[role]["overall"].get("log_loss", 0.) - base_metrics[role]["overall"].get("log_loss", 0.),
                    "ic_delta": doc[role]["overall"].get("ic", 0.) - base_metrics[role]["overall"].get("ic", 0.),
                    "pure_units_delta": doc[role]["overall"].get("pure_units", 0.) - base_metrics[role]["overall"].get("pure_units", 0.),
                } for role in ("dev", "stress")}
    _dump(EXPANDED_OUT, docs)


def _run_cadence_and_cal(workers: int) -> None:
    """连续 41 窗 1M/2M/3M 重训对照（固定 36M 无衰减）+ 锁定臂双 seed 含 cal_tail 完整落盘。"""
    cadence_arms = {"H_36M_NONE_1M": (36, None, 1), "H_36M_NONE_2M": (36, None, 2), "H_36M_NONE_3M": (36, None, 3)}
    locked_arms = {"early": ("H_36M_NONE_1M",), "live": ("H_36M_NONE_1M", "H_24M_NONE_1M")}
    cadence_doc: dict[str, Any] = {"seed": 37, "tracks": {}}
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for track, path in (("early", EARLY_PATH), ("live", LIVE_PATH)):
        features = _features(path)
        dev, stress = _windows(path, features)
        track_cadence: dict[str, Any] = {"arms": {}}
        base_dev_rows: list[dict[str, Any]] = []
        for arm_id, config in cadence_arms.items():
            tasks = [{"role": role, "seed": 37, "months": block, "arm": config, "arm_id": arm_id,
                      "group_id": "big5", "eval_domain": ["big5"], "emit_cal_tail": False}
                     for role, months in (("dev", dev), ("stress", stress))
                     for block in _blocks(months, config[2])]
            done = _run_tasks(tasks, path, features, workers, f"cadence {track}/{arm_id}")
            rows = [r for d in done for r in d["predictions"] if not r["cal_tail"]]
            dev_rows = [r for r in rows if r["role"] == "dev"]
            stress_rows = [r for r in rows if r["role"] == "stress"]
            if arm_id == "H_36M_NONE_1M":
                base_dev_rows = dev_rows
                gate = None
            else:
                gate = _gate_detail(_metrics(base_dev_rows), _metrics(dev_rows),
                                    _paired_ci_rows(base_dev_rows, dev_rows),
                                    "big5_early" if track == "early" else "big5_live")
            track_cadence["arms"][arm_id] = {
                "dev": _evaluate_predictions(dev_rows),
                "stress": _evaluate_predictions(stress_rows),
                "gate_vs_1M": gate,
                "fits": sum(d["fit_calls"] for d in done),
                "fit_seconds": round(sum(d["elapsed"] for d in done), 2),
            }
        cadence_doc["tracks"][track] = track_cadence
        # 锁定臂双 seed 含 cal_tail 落盘，供 M3.07 零重训校准直接消费。
        cal_rows = []
        for arm_id in locked_arms[track]:
            config = ARMS[arm_id]
            for seed in (37, 101):
                tasks = [{"role": role, "seed": seed, "months": block, "arm": config, "arm_id": arm_id,
                          "group_id": "big5", "eval_domain": ["big5"], "emit_cal_tail": True}
                         for role, months in (("dev", dev), ("stress", stress))
                         for block in _blocks(months, config[2])]
                done = _run_tasks(tasks, path, features, workers, f"locked_cal {track}/{arm_id}/s{seed}")
                cal_rows.extend(r for d in done for r in d["predictions"])
        target = RAW_DIR / f"big5_{track}_locked_with_cal.parquet"
        pl.DataFrame(cal_rows).with_columns(pl.col("match_id").cast(pl.Int64)).write_parquet(target, compression="zstd")
        track_cadence["locked_with_cal"] = {
            "path": str(target.relative_to(ROOT)), "rows": len(cal_rows),
            "cal_tail_rows": sum(1 for r in cal_rows if r["cal_tail"]),
            "eval_rows": sum(1 for r in cal_rows if not r["cal_tail"]),
            "bytes": target.stat().st_size,
        }
    _dump(ROOT / "output/nextgen/m3_05_history/m3_05_cadence_36m_summary.json", cadence_doc)


def _append_live_3m_cal(workers: int) -> None:
    """将 Live H_36M_NONE_3M 双 seed 含 cal_tail 追加进 locked_with_cal.parquet。"""
    target = RAW_DIR / "big5_live_locked_with_cal.parquet"
    existing = pl.read_parquet(target)
    if "H_36M_NONE_3M" in set(existing["arm_id"].unique().to_list()):
        print("H_36M_NONE_3M 已存在，跳过", flush=True)
        return
    features = _features(LIVE_PATH)
    dev, stress = _windows(LIVE_PATH, features)
    new_rows = []
    for seed in (37, 101):
        tasks = [{"role": role, "seed": seed, "months": block, "arm": (36, None, 3), "arm_id": "H_36M_NONE_3M",
                  "group_id": "big5", "eval_domain": ["big5"], "emit_cal_tail": True}
                 for role, months in (("dev", dev), ("stress", stress))
                 for block in _blocks(months, 3)]
        done = _run_tasks(tasks, LIVE_PATH, features, workers, f"append live/H_36M_NONE_3M/s{seed}")
        new_rows.extend(r for d in done for r in d["predictions"])
    add_df = pl.DataFrame(new_rows).with_columns(pl.col("match_id").cast(pl.Int64))
    merged = pl.concat([existing, add_df.select(existing.columns)], how="vertical")
    merged.write_parquet(target, compression="zstd")
    print(f"已追加 H_36M_NONE_3M，总行数={merged.height}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("expanded", "m305_screen", "m305_finalist", "cadence_and_cal", "append_live_3m", "all"), required=True)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    _set_env()
    _set_below_normal_priority()
    if not 1 <= args.workers <= 10:
        raise ValueError("workers 必须在 1..10")
    if args.mode in ("expanded", "all"):
        _run_expanded(args.workers)
    if args.mode in ("m305_screen", "all"):
        _run_screen(args.workers)
    if args.mode in ("m305_finalist", "all"):
        _run_finalist(args.workers)
    if args.mode == "cadence_and_cal":
        _run_cadence_and_cal(args.workers)
    if args.mode == "append_live_3m":
        _append_live_3m_cal(args.workers)


if __name__ == "__main__":
    main()
