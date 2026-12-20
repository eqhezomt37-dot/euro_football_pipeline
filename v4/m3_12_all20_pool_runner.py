"""步骤 2｜只定池子：在冻结 all_20（含 Real_Asian / Derived_Star / BTTS）底表上运行 V4 锁定模型（A4_STD_LGBM_XGB），
不加 zpen、不加分市场排序、不加策略插件，输出四本独立基础账本并落盘 OOF 供步骤 4 零重训重放。"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from sklearn.exceptions import ConvergenceWarning

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v4.m3_02_arch_runner import _month_bounds, _sigmoid_arr
from v4.m3_03_ablation_runner import FAMILIES_EARLY, FAMILIES_LIVE
from v4.m3_04_window_runner import HISTORY_START
from v4.m3_05_expanded_and_history_runner import _dump, _set_env
from v4.m3_b1_big5_runner import (
    EARLY_PARQUET, LIVE_PARQUET, MIN_CAL_ROWS, MIN_FIT_ROWS,
    _flatten_feature_set, _set_below_normal_priority,
)
from v4.m3_schedule_utils import retrain_schedule
from v4.model_adapters import LightGBMAdapter, LogisticAdapter, XGBoostAdapter

UTC = timezone.utc
OUT_DIR = ROOT / "output" / "v4" / "m3_12_all20_pool"
DEV_3S = ("2023-24", "2024-25", "2025-26")
DEV_4S = ("2022-23", "2023-24", "2024-25", "2025-26")
STRESS = "2026-27"
DROP_SLIM = ("F_SCHED_FIFA", "F_COACH", "F_HIST_LINE", "F_REF_CARD")
_STATE: dict[str, Any] = {}


def _slim_features(track: str) -> tuple[str, ...]:
    """返回 M3.03 锁定的 SLIM_NO_SCHED_COACH_HIST_REF 特征列表。"""
    fams = FAMILIES_EARLY if track == "early" else FAMILIES_LIVE
    return tuple(col for fam, cols in fams.items() if fam not in DROP_SLIM for col in cols)


def _full_features(track: str) -> tuple[str, ...]:
    """返回现役 V3_3_CLEAN 全量特征列表（供对照）。"""
    return _flatten_feature_set("V3_3_EARLY_CLEAN" if track == "early" else "V3_3_LIVE_CLEAN")


def _pool_bucket(kind: np.ndarray, is_star: np.ndarray, price_origin: np.ndarray,
                 mcat: np.ndarray, is_half: np.ndarray) -> np.ndarray:
    """严格对齐 model/core/pools.py 的四池归属：Real_Asian / Derived_Star / BTTS / OTHER。"""
    n = len(kind)
    out = np.full(n, "OTHER", dtype=object)
    btts = kind == "btts"
    derived = kind == "team_total"
    observed = price_origin != "model_derived"
    real_asian = (~btts) & (~derived) & (((is_star == 0) & observed) | ((mcat == "corner") & (kind == "hcap") & (is_half == 1)))
    out[real_asian] = "Real_Asian"
    out[derived] = "Derived_Star"
    out[btts] = "BTTS"
    return out


def _init_worker(parquet_path: str, track: str, feat_slim: tuple[str, ...], feat_full: tuple[str, ...]) -> None:
    _set_env()
    _set_below_normal_priority()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    all_feats = tuple(dict.fromkeys((*feat_slim, *feat_full)))
    meta_cols = [
        "match_id", "season", "league", "kickoff_utc", "season_round", "pool_tag",
        "mcat", "kind", "is_half", "is_star", "price_origin",
        "market", "market_key", "side_tag", "line", "hk_odds", "y_unb", "unit",
    ]
    df = pl.read_parquet(parquet_path, columns=meta_cols + list(all_feats)).with_columns(
        pl.col("match_id").cast(pl.Int64),
        pl.col("kickoff_utc").str.to_datetime(time_zone="UTC", strict=True).alias("_ko"),
    ).with_columns(
        (pl.col("_ko") + pl.duration(minutes=150)).alias("_ready"),
        # 销售日按北京时间 12:00 切日（等价于 UTC - 4h 的日期）。
        (pl.col("_ko") - pl.duration(hours=4)).dt.strftime("%Y-%m-%d").alias("sales_day"),
    ).filter(
        pl.col("y_unb").is_not_null() & pl.col("unit").is_not_null() & pl.col("unit").is_finite()
    )

    x_mat = np.ascontiguousarray(
        df.select([pl.col(c).cast(pl.Float64).fill_nan(0.0).fill_null(0.0) for c in all_feats]).to_numpy(),
        dtype=np.float64,
    )
    col_map = {c: i for i, c in enumerate(all_feats)}
    kind = np.asarray(df["kind"].fill_null("").to_list(), dtype=object)
    is_star = df["is_star"].fill_null(0).to_numpy().astype(np.int64)
    price_origin = np.asarray(df["price_origin"].fill_null("observed").to_list(), dtype=object)
    mcat = np.asarray(df["mcat"].fill_null("").to_list(), dtype=object)
    is_half = df["is_half"].fill_null(0).to_numpy().astype(np.int64)
    bucket = _pool_bucket(kind, is_star, price_origin, mcat, is_half)

    _STATE.clear()
    _STATE.update({
        "track": track,
        "x_all": x_mat,
        "slim_idx": np.array([col_map[c] for c in feat_slim], dtype=np.int64),
        "full_idx": np.array([col_map[c] for c in feat_full], dtype=np.int64),
        "ko": df["_ko"].dt.epoch("ns").to_numpy().astype(np.int64),
        "ready": df["_ready"].dt.epoch("ns").to_numpy().astype(np.int64),
        "mid": df["match_id"].to_numpy().astype(np.int64),
        "season": np.asarray(df["season"].to_list(), dtype=object),
        "league": np.asarray(df["league"].to_list(), dtype=object),
        "kickoff": np.asarray(df["kickoff_utc"].to_list(), dtype=object),
        "sales_day": np.asarray(df["sales_day"].fill_null("").to_list(), dtype=object),
        "round_no": df["season_round"].fill_null(0).to_numpy().astype(np.int64),
        "mcat": mcat,
        "kind": kind,
        "is_half": is_half,
        "is_star": is_star,
        "price_origin": price_origin,
        "market": np.asarray(df["market"].fill_null("").to_list(), dtype=object),
        "market_key": np.asarray(df["market_key"].fill_null("").to_list(), dtype=object),
        "side_tag": np.asarray(df["side_tag"].fill_null("").to_list(), dtype=object),
        "line": df["line"].fill_null(np.nan).to_numpy().astype(np.float64),
        "hk_odds": df["hk_odds"].fill_null(np.nan).to_numpy().astype(np.float64),
        "y": (df["y_unb"].cast(pl.Float64).to_numpy() > 0.5).astype(np.int64),
        "unit": df["unit"].cast(pl.Float64).to_numpy().astype(np.float64),
        "bucket": bucket,
    })


def _fit_predict_a4(xf: np.ndarray, y_fit: np.ndarray, xv: np.ndarray, seed: int) -> np.ndarray:
    """锁定三族 A4_STD_LGBM_XGB 等权平均。"""
    mu = np.mean(xf, axis=0)
    sd = np.std(xf, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
    tr_s = np.ascontiguousarray((xf - mu) / sd)
    va_s = np.ascontiguousarray((xv - mu) / sd)
    w = np.ones(len(y_fit), dtype=np.float64)
    p1 = np.clip(_sigmoid_arr(LogisticAdapter().fit(tr_s, y_fit, w, seed=seed)(va_s).ravel()), 1e-6, 1.0 - 1e-6)
    p2 = np.clip(LightGBMAdapter().fit(xf, y_fit, w, seed=seed)(xv).ravel(), 1e-6, 1.0 - 1e-6)
    p3 = np.clip(XGBoostAdapter().fit(xf, y_fit, w, seed=seed)(xv).ravel(), 1e-6, 1.0 - 1e-6)
    return (p1 + p2 + p3) / 3.0


def _worker_window(task: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    ym, role, seed = task["ym"], task["role"], task["seed"]
    start_ns = int(_month_bounds(ym)[0].timestamp() * 1e9)
    end_ns = int(_month_bounds(ym)[1].timestamp() * 1e9)
    val_mask = (_STATE["ko"] >= start_ns) & (_STATE["ko"] < end_ns)
    if role == "stress":
        val_mask &= _STATE["season"] == STRESS
        cutoff = int(datetime(2026, 8, 1, tzinfo=UTC).timestamp() * 1e9)
    else:
        val_mask &= np.isin(_STATE["season"], DEV_4S)
        cutoff = start_ns
    val_idx = np.flatnonzero(val_mask)
    if not len(val_idx):
        return {"rows": [], "elapsed": time.perf_counter() - t0}

    eval_start, eval_end = _month_bounds(ym)
    hstart_dt = retrain_schedule(
        eval_start, eval_end, history_start=HISTORY_START, cadence_months=1, history_months=36
    )[0].train_start
    eligible = (
        (_STATE["ready"] < cutoff)
        & (_STATE["ko"] < cutoff)
        & (_STATE["season"] != STRESS)
        & (_STATE["ko"] >= int(hstart_dt.timestamp() * 1e9))
    )
    train_all_idx = np.flatnonzero(eligible)
    if len(train_all_idx) < MIN_FIT_ROWS:
        return {"rows": [], "elapsed": time.perf_counter() - t0}

    # 按时间排序并切出末尾 20% 校准尾（与 M3.05 保持完全一致的拟合切分）。
    ordered_all = train_all_idx[np.argsort(_STATE["ko"][train_all_idx], kind="mergesort")]
    n_cal_all = max(MIN_CAL_ROWS, int(round(len(ordered_all) * 0.2))) if len(ordered_all) >= 500 else 0
    fit_all = ordered_all[:-n_cal_all] if n_cal_all else ordered_all

    # 同步跑纯 Real_Asian 训练对照，检验补入 Derived_Star/BTTS 到训练集对 Real_Asian 本身是否稀释或增益。
    train_ra_idx = train_all_idx[_STATE["bucket"][train_all_idx] == "Real_Asian"]
    ordered_ra = train_ra_idx[np.argsort(_STATE["ko"][train_ra_idx], kind="mergesort")]
    n_cal_ra = max(MIN_CAL_ROWS, int(round(len(ordered_ra) * 0.2))) if len(ordered_ra) >= 500 else 0
    fit_ra = ordered_ra[:-n_cal_ra] if n_cal_ra else ordered_ra

    x_all = _STATE["x_all"]
    slim_cols = _STATE["slim_idx"]
    full_cols = _STATE["full_idx"]

    p_slim_all = _fit_predict_a4(x_all[fit_all][:, slim_cols], _STATE["y"][fit_all], x_all[val_idx][:, slim_cols], seed)
    p_full_all = _fit_predict_a4(x_all[fit_all][:, full_cols], _STATE["y"][fit_all], x_all[val_idx][:, full_cols], seed)
    p_slim_ra = (
        _fit_predict_a4(x_all[fit_ra][:, slim_cols], _STATE["y"][fit_ra], x_all[val_idx][:, slim_cols], seed)
        if len(fit_ra) >= MIN_FIT_ROWS else np.full(len(val_idx), np.nan)
    )

    rows = []
    for j, ix in enumerate(val_idx):
        rows.append({
            "match_id": int(_STATE["mid"][ix]),
            "season": str(_STATE["season"][ix]),
            "league": str(_STATE["league"][ix]),
            "kickoff_utc": str(_STATE["kickoff"][ix]),
            "sales_day": str(_STATE["sales_day"][ix]),
            "round_no": int(_STATE["round_no"][ix]),
            "mcat": str(_STATE["mcat"][ix]),
            "kind": str(_STATE["kind"][ix]),
            "is_half": int(_STATE["is_half"][ix]),
            "is_star": int(_STATE["is_star"][ix]),
            "price_origin": str(_STATE["price_origin"][ix]),
            "bucket": str(_STATE["bucket"][ix]),
            "market": str(_STATE["market"][ix]),
            "market_key": str(_STATE["market_key"][ix]),
            "side_tag": str(_STATE["side_tag"][ix]),
            "line": float(_STATE["line"][ix]),
            "hk_odds": float(_STATE["hk_odds"][ix]),
            "y": int(_STATE["y"][ix]),
            "unit": float(_STATE["unit"][ix]),
            "prob_slim_all": float(p_slim_all[j]),
            "prob_full_all": float(p_full_all[j]),
            "prob_slim_ra_train": float(p_slim_ra[j]),
            "role": role,
            "seed": seed,
            "ym": ym,
        })
    return {"rows": rows, "elapsed": time.perf_counter() - t0}


def _real_water_pnl(unit: np.ndarray, hk: np.ndarray) -> np.ndarray:
    """标准实水收益：赢/半赢按 unit * hk，输/半输按 unit（负值），走水为 0。"""
    return np.where(unit > 0.0, unit * hk, unit)


def _eval_ledger(df: pd.DataFrame, prob_col: str) -> dict[str, Any]:
    """基础账本评估：纯预测指标 + 裸 Top-25%（每场 1 单，不加 zpen、不加分市场排序）。"""
    if df.empty:
        return {"rows": 0}
    y = df["y"].to_numpy(dtype=np.float64)
    p = np.clip(df[prob_col].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
    unit = df["unit"].to_numpy(dtype=np.float64)
    hk = df["hk_odds"].to_numpy(dtype=np.float64)

    ll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    brier = float(np.mean((p - y) ** 2))
    ic = float(np.corrcoef(p, unit)[0, 1]) if np.std(p) > 1e-12 and np.std(unit) > 1e-12 else 0.0

    # 裸 Top-25%：每场按 prob 降序取 Top-1，再取场次前 25%（不加水门、不加 zpen）。
    ranked = df.sort_values([prob_col, "match_id", "market_key", "side_tag"], ascending=[False, True, True, True])
    top1 = ranked.drop_duplicates(subset=["match_id"], keep="first")
    k = max(1, int(round(len(top1) * 0.25)))
    sel = top1.iloc[:k]
    sel_u = sel["unit"].to_numpy(dtype=np.float64)
    sel_hk = sel["hk_odds"].to_numpy(dtype=np.float64)
    sel_w = _real_water_pnl(sel_u, sel_hk)
    dec = sel_u != 0.0
    unb = float(np.mean(sel_u >= 0.0))
    win_ex_push = float(np.mean(sel_u[dec] > 0.0)) if dec.any() else 0.0

    # 附报：仅过滤基础可买水门 hk>=0.76 后的裸 Top-25%（仍不加 zpen、不加分市场排序）。
    buyable = df[df["hk_odds"] >= 0.76]
    if not buyable.empty:
        top1_b = buyable.sort_values(
            [prob_col, "match_id", "market_key", "side_tag"], ascending=[False, True, True, True]
        ).drop_duplicates(subset=["match_id"], keep="first")
        kb = max(1, int(round(len(top1_b) * 0.25)))
        sel_b = top1_b.iloc[:kb]
        ub = sel_b["unit"].to_numpy(dtype=np.float64)
        hkb = sel_b["hk_odds"].to_numpy(dtype=np.float64)
        wb = _real_water_pnl(ub, hkb)
        hk76_info = {
            "bets": int(len(sel_b)),
            "unbeaten_rate": round(float(np.mean(ub >= 0.0)), 4),
            "pure_unit": round(float(np.sum(ub)), 2),
            "real_water_pnl": round(float(np.sum(wb)), 2),
            "real_water_roi": round(float(np.sum(wb) / len(sel_b)), 4),
            "avg_hk": round(float(np.mean(hkb)), 4),
        }
    else:
        hk76_info = {"bets": 0}

    return {
        "rows": int(len(df)),
        "matches": int(df["match_id"].nunique()),
        "logloss": round(ll, 6),
        "brier": round(brier, 6),
        "ic": round(ic, 5),
        "raw_top25": {
            "bets": int(len(sel)),
            "unbeaten_rate": round(unb, 4),
            "win_ex_push": round(win_ex_push, 4),
            "pure_unit": round(float(np.sum(sel_u)), 2),
            "real_water_pnl": round(float(np.sum(sel_w)), 2),
            "real_water_roi": round(float(np.sum(sel_w) / len(sel)), 4),
            "avg_hk": round(float(np.mean(sel_hk)), 4),
        },
        "hk76_top25_ref": hk76_info,
    }


def _evaluate_track(oof_df: pd.DataFrame) -> dict[str, Any]:
    """对双 seed 平均后的 OOF 输出四池独立账本（Real_Asian / Derived_Star / BTTS / ALL_20 / ALL_21）。"""
    key_cols = [
        "match_id", "season", "league", "kickoff_utc", "sales_day", "round_no",
        "mcat", "kind", "is_half", "is_star", "price_origin", "bucket",
        "market", "market_key", "side_tag", "line", "hk_odds", "y", "unit", "role", "ym",
    ]
    avg = (
        oof_df.groupby(key_cols, as_index=False, sort=False)[["prob_slim_all", "prob_full_all", "prob_slim_ra_train"]]
        .mean()
    )
    out: dict[str, Any] = {}
    for split_name, mask in (
        ("dev_36w_23_26", avg["season"].isin(DEV_3S)),
        ("dev_4s_22_26", avg["season"].isin(DEV_4S)),
        ("stress_26_27", avg["season"] == STRESS),
    ):
        sub = avg.loc[mask]
        ledgers: dict[str, Any] = {}
        for pool_name, pmask in (
            ("Real_Asian", sub["bucket"] == "Real_Asian"),
            ("Derived_Star", sub["bucket"] == "Derived_Star"),
            ("BTTS", sub["bucket"] == "BTTS"),
            ("ALL_20", sub["bucket"].isin(["Real_Asian", "Derived_Star"])),
            ("ALL_21_WITH_BTTS", sub["bucket"].isin(["Real_Asian", "Derived_Star", "BTTS"])),
        ):
            p_df = sub.loc[pmask]
            ledgers[pool_name] = {
                "a4_slim_all_train": _eval_ledger(p_df, "prob_slim_all"),
                "a4_full_all_train": _eval_ledger(p_df, "prob_full_all"),
            }
            if pool_name == "Real_Asian":
                ra_valid = p_df[p_df["prob_slim_ra_train"].notna()]
                ledgers[pool_name]["a4_slim_ra_only_train"] = _eval_ledger(ra_valid, "prob_slim_ra_train")
        out[split_name] = ledgers
    return out


def run_track(track: str, workers: int, seeds: tuple[int, ...] = (37, 101)) -> dict[str, Any]:
    t0 = time.perf_counter()
    parquet_path = EARLY_PARQUET if track == "early" else LIVE_PARQUET
    feat_slim = _slim_features(track)
    feat_full = _full_features(track)

    meta = pl.read_parquet(parquet_path, columns=["season", "kickoff_utc"]).with_columns(
        pl.col("kickoff_utc").str.slice(0, 7).alias("ym")
    )
    dev_yms = sorted(meta.filter(pl.col("season").is_in(list(DEV_4S)))["ym"].unique().to_list())
    stress_yms = sorted(meta.filter(pl.col("season") == STRESS)["ym"].unique().to_list())
    tasks = [
        {"ym": ym, "role": role, "seed": sd}
        for sd in seeds
        for role, yms in (("dev", dev_yms), ("stress", stress_yms))
        for ym in yms
    ]
    print(f"[{track}] 启动步骤 2 全池基础账本（{len(tasks)} 任务，slim={len(feat_slim)}f / full={len(feat_full)}f）...", flush=True)
    all_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(str(parquet_path), track, feat_slim, feat_full),
    ) as pool:
        futs = [pool.submit(_worker_window, t) for t in tasks]
        for n_done, fut in enumerate(as_completed(futs), 1):
            all_rows.extend(fut.result()["rows"])
            if n_done == len(tasks) or n_done % 20 == 0:
                elapsed = time.perf_counter() - t0
                eta = elapsed * (len(tasks) / n_done - 1.0)
                print(f"[{track}] [{n_done}/{len(tasks)}] 完成，累计 {elapsed:.1f}s，预计剩余 {max(eta, 0):.1f}s", flush=True)

    oof_df = pd.DataFrame(all_rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    oof_path = OUT_DIR / f"oof_{track}_all20.parquet"
    pl.from_pandas(oof_df).write_parquet(oof_path)
    summary = _evaluate_track(oof_df)
    summary["meta"] = {
        "track": track,
        "parquet": str(parquet_path.relative_to(ROOT)),
        "seeds": list(seeds),
        "slim_feature_count": len(feat_slim),
        "full_feature_count": len(feat_full),
        "oof_rows": int(len(oof_df)),
        "oof_path": str(oof_path.relative_to(ROOT)),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(f"[{track}] 步骤 2 完成，OOF 已写入 {oof_path}，耗时 {time.perf_counter()-t0:.1f}s", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    _set_env()
    _set_below_normal_priority()
    t0 = time.perf_counter()
    doc = {
        "generated_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "protocol": "Step 2 pool-only baseline: A4_STD_LGBM_XGB on frozen all_20 (+BTTS), NO zpen, NO market-specific sort, NO policy plugins",
        "early": run_track("early", args.workers),
        "live": run_track("live", args.workers),
        "total_elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out_json = OUT_DIR / "m3_12_all20_pool_summary.json"
    _dump(out_json, doc)
    print(f"全部完成，汇总写入 {out_json}，总耗时 {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
