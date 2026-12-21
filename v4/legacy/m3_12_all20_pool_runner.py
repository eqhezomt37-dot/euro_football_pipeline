"""步骤 2｜只定池子（P0 全修复版）：在冻结 all_20（含 BTTS）底表上运行 V4 锁定模型（A4_STD_LGBM_XGB），
严格遵守：
1. 盘名与报价来源身份分开：仅 price_origin=='observed' & is_star==0 入 real_observed 并计算真实实水；
   派生单队盘与估算半场主让角单列模拟水（sim_water_pnl），缺来源行显式标 missing_origin 绝不默认 observed。
2. 固定按场次 match_id 切 fit/cal（同场 0 跨切），并一次导出逐族分数（logit/lgbm/xgb/a4）+ 校准尾 cal_tail + 报价身份。
3. 双 seed 严格逐键对齐校验（不齐即报错，绝不静默均值）。
4. 显式双报 ic_vs_y_unb（对齐 M3.05/M3.07）与 ic_vs_unit；不加 zpen、不加分市场排序、不加策略插件。
"""
from __future__ import annotations

import argparse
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v4.legacy.m3_02_arch_runner import _month_bounds, _sigmoid_arr
from v4.legacy.m3_03_ablation_runner import FAMILIES_EARLY, FAMILIES_LIVE
from v4.legacy.m3_04_window_runner import HISTORY_START
from v4.legacy.m3_05_expanded_and_history_runner import _dump, _set_env
from v4.legacy.m3_b1_big5_runner import (
    EARLY_PARQUET, LIVE_PARQUET, MIN_FIT_ROWS,
    _flatten_feature_set, _set_below_normal_priority,
)
from v4.legacy.m3_schedule_utils import retrain_schedule
from v4.prediction.model_adapters import LightGBMAdapter, LogisticAdapter, XGBoostAdapter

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


def classify_quote_origin(price_origin: np.ndarray, is_star: np.ndarray) -> np.ndarray:
    """严格区分报价来源身份：real_observed / model_derived_sim / missing_origin，绝不把缺来源默认成 observed。"""
    n = len(price_origin)
    out = np.full(n, "missing_origin", dtype=object)
    po = np.array(["" if v is None else str(v).strip() for v in price_origin], dtype=object)
    star = np.asarray(is_star, dtype=np.int64) == 1
    is_derived = (po == "model_derived") | star
    is_obs = (po == "observed") & (~star)
    out[is_obs] = "real_observed"
    out[is_derived] = "model_derived_sim"
    return out


def classify_pool_bucket(
    kind: np.ndarray,
    mcat: np.ndarray,
    is_half: np.ndarray,
    origin_class: np.ndarray,
) -> np.ndarray:
    """将盘名与报价来源严格分离为 5 个互斥桶：
    - Real_Executable_9：9 个原生真报价亚洲盘（real_observed & kind != 'btts'）
    - Real_BTTS_1：1 个真报价双方进球（real_observed & kind == 'btts'）
    - Derived_Half_Corner_Hcap_1：估算半场主让角*（旧 Real_Asian 中唯一的非真报价盘）
    - Derived_Star_10：10 个派生单队盘（kind == 'team_total'）
    - Missing_Origin：缺来源行（显式隔离，不计入实水）
    """
    n = len(kind)
    out = np.full(n, "Missing_Origin", dtype=object)
    is_real = origin_class == "real_observed"
    is_btts = kind == "btts"
    is_tt = kind == "team_total"
    is_half_cor_hcap = (mcat == "corner") & (kind == "hcap") & (is_half == 1)

    out[is_real & (~is_btts)] = "Real_Executable_9"
    out[is_real & is_btts] = "Real_BTTS_1"
    out[(~is_real) & is_half_cor_hcap & (origin_class == "model_derived_sim")] = "Derived_Half_Corner_Hcap_1"
    out[is_tt & (origin_class != "missing_origin")] = "Derived_Star_10"
    return out


def split_fit_cal_by_match(
    train_idx: np.ndarray,
    match_ids: np.ndarray,
    kickoff_ns: np.ndarray,
    *,
    cal_frac: float = 0.2,
    min_cal_matches: int = 25,
) -> tuple[np.ndarray, np.ndarray]:
    """按场次 match_id 严格切分 fit/cal，保证同一场比赛所有盘口绝不跨 fit 与 cal。"""
    if len(train_idx) == 0:
        return train_idx, np.array([], dtype=np.int64)
    mids = match_ids[train_idx]
    kos = kickoff_ns[train_idx]
    # 取每场最小开球时间并按 (kickoff_ns, match_id) 稳定排序。
    df_m = pd.DataFrame({"mid": mids, "ko": kos}).groupby("mid", as_index=False)["ko"].min()
    df_m = df_m.sort_values(["ko", "mid"], kind="mergesort")
    uniq_mids = df_m["mid"].to_numpy(dtype=np.int64)
    if len(uniq_mids) < max(50, min_cal_matches * 2):
        return train_idx, np.array([], dtype=np.int64)
    n_cal_m = max(min_cal_matches, int(round(len(uniq_mids) * cal_frac)))
    cal_mids = set(int(x) for x in uniq_mids[-n_cal_m:])
    is_cal = np.array([int(m) in cal_mids for m in mids], dtype=bool)
    fit_idx = train_idx[~is_cal]
    cal_idx = train_idx[is_cal]
    return fit_idx, cal_idx


def merge_dual_seeds_strict(
    oof_df: pd.DataFrame,
    seeds: tuple[int, ...],
    key_cols: list[str],
    prob_cols: list[str],
) -> pd.DataFrame:
    """严格校验多 seed 行键 100% 对齐后再取均值，缺任意 seed 或行键不齐直接报错。"""
    present = sorted(int(s) for s in oof_df["seed"].unique())
    expected = sorted(int(s) for s in seeds)
    if present != expected:
        raise ValueError(f"seed 集合不齐：expected={expected}, actual={present}")
    per_seed_keys: list[pd.MultiIndex] = []
    for sd in expected:
        sub = oof_df[oof_df["seed"] == sd]
        idx = pd.MultiIndex.from_frame(sub[key_cols])
        if idx.has_duplicates:
            raise ValueError(f"seed={sd} 存在重复主键行")
        per_seed_keys.append(idx.sort_values())
    ref = per_seed_keys[0]
    for sd, idx in zip(expected[1:], per_seed_keys[1:]):
        if len(idx) != len(ref) or not idx.equals(ref):
            raise ValueError(f"seed={sd} 与 seed={expected[0]} 的行键不对齐（{len(idx)} vs {len(ref)}）")
    return oof_df.groupby(key_cols, as_index=False, sort=False)[prob_cols].mean()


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
    # 严禁将缺失 price_origin 默认为 observed！
    price_origin_raw = np.asarray(df["price_origin"].to_list(), dtype=object)
    mcat = np.asarray(df["mcat"].fill_null("").to_list(), dtype=object)
    is_half = df["is_half"].fill_null(0).to_numpy().astype(np.int64)
    origin_class = classify_quote_origin(price_origin_raw, is_star)
    bucket = classify_pool_bucket(kind, mcat, is_half, origin_class)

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
        "price_origin": np.asarray(["" if v is None else str(v) for v in price_origin_raw], dtype=object),
        "origin_class": origin_class,
        "bucket": bucket,
        "market": np.asarray(df["market"].fill_null("").to_list(), dtype=object),
        "market_key": np.asarray(df["market_key"].fill_null("").to_list(), dtype=object),
        "side_tag": np.asarray(df["side_tag"].fill_null("").to_list(), dtype=object),
        "line": df["line"].fill_null(np.nan).to_numpy().astype(np.float64),
        "hk_odds": df["hk_odds"].fill_null(np.nan).to_numpy().astype(np.float64),
        "y": (df["y_unb"].cast(pl.Float64).to_numpy() > 0.5).astype(np.int64),
        "unit": df["unit"].cast(pl.Float64).to_numpy().astype(np.float64),
    })


def _fit_predict_families(
    xf: np.ndarray, y_fit: np.ndarray, xv: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """拟合锁定三族并返回逐族预测 (logit, lgbm, xgb, a4_equal)。"""
    mu = np.mean(xf, axis=0)
    sd = np.std(xf, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
    tr_s = np.ascontiguousarray((xf - mu) / sd)
    va_s = np.ascontiguousarray((xv - mu) / sd)
    w = np.ones(len(y_fit), dtype=np.float64)
    p1 = np.clip(_sigmoid_arr(LogisticAdapter().fit(tr_s, y_fit, w, seed=seed)(va_s).ravel()), 1e-6, 1.0 - 1e-6)
    p2 = np.clip(LightGBMAdapter().fit(xf, y_fit, w, seed=seed)(xv).ravel(), 1e-6, 1.0 - 1e-6)
    p3 = np.clip(XGBoostAdapter().fit(xf, y_fit, w, seed=seed)(xv).ravel(), 1e-6, 1.0 - 1e-6)
    return p1, p2, p3, (p1 + p2 + p3) / 3.0


def _emit_rows(
    idx: np.ndarray,
    slim_preds: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    full_preds: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    *,
    role: str,
    row_role: str,
    seed: int,
    ym: str,
) -> list[dict[str, Any]]:
    s_l, s_g, s_x, s_a4 = slim_preds
    f_l, f_g, f_x, f_a4 = full_preds
    rows = []
    for j, ix in enumerate(idx):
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
            "origin_class": str(_STATE["origin_class"][ix]),
            "bucket": str(_STATE["bucket"][ix]),
            "market": str(_STATE["market"][ix]),
            "market_key": str(_STATE["market_key"][ix]),
            "side_tag": str(_STATE["side_tag"][ix]),
            "line": float(_STATE["line"][ix]),
            "hk_odds": float(_STATE["hk_odds"][ix]),
            "y": int(_STATE["y"][ix]),
            "unit": float(_STATE["unit"][ix]),
            "slim_logit": float(s_l[j]), "slim_lgbm": float(s_g[j]), "slim_xgb": float(s_x[j]), "slim_a4": float(s_a4[j]),
            "full_logit": float(f_l[j]), "full_lgbm": float(f_g[j]), "full_xgb": float(f_x[j]), "full_a4": float(f_a4[j]),
            "role": role,
            "row_role": row_role,
            "seed": seed,
            "ym": ym,
        })
    return rows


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
    # 训练集只收具备明确报价来源的行（排除 missing_origin），严格时间成熟截断。
    eligible = (
        (_STATE["ready"] < cutoff)
        & (_STATE["ko"] < cutoff)
        & (_STATE["season"] != STRESS)
        & (_STATE["ko"] >= int(hstart_dt.timestamp() * 1e9))
        & (_STATE["origin_class"] != "missing_origin")
    )
    train_idx = np.flatnonzero(eligible)
    if len(train_idx) < MIN_FIT_ROWS:
        return {"rows": [], "elapsed": time.perf_counter() - t0}

    # 严格按场次 match_id 切分 fit/cal，杜绝同场不同盘口跨切。
    fit_idx, cal_idx = split_fit_cal_by_match(train_idx, _STATE["mid"], _STATE["ko"])
    if len(fit_idx) < MIN_FIT_ROWS:
        return {"rows": [], "elapsed": time.perf_counter() - t0}

    x_all = _STATE["x_all"]
    slim_cols = _STATE["slim_idx"]
    full_cols = _STATE["full_idx"]

    # 一次合并预测 val_idx（和 dev 窗的 cal_idx），零额外拟合开销导出校准尾。
    emit_cal = role == "dev" and len(cal_idx) > 0
    pred_idx = np.concatenate([val_idx, cal_idx]) if emit_cal else val_idx
    n_val = len(val_idx)

    slim_all = _fit_predict_families(x_all[fit_idx][:, slim_cols], _STATE["y"][fit_idx], x_all[pred_idx][:, slim_cols], seed)
    full_all = _fit_predict_families(x_all[fit_idx][:, full_cols], _STATE["y"][fit_idx], x_all[pred_idx][:, full_cols], seed)

    rows = _emit_rows(
        val_idx,
        tuple(a[:n_val] for a in slim_all),
        tuple(a[:n_val] for a in full_all),
        role=role, row_role="eval", seed=seed, ym=ym,
    )
    if emit_cal:
        rows.extend(_emit_rows(
            cal_idx,
            tuple(a[n_val:] for a in slim_all),
            tuple(a[n_val:] for a in full_all),
            role=role, row_role="cal_tail", seed=seed, ym=ym,
        ))
    return {"rows": rows, "elapsed": time.perf_counter() - t0}


def _water_pnl(unit: np.ndarray, hk: np.ndarray) -> np.ndarray:
    """标准港水收益：赢/半赢按 unit * hk，输/半输按 unit（负值），走水为 0。"""
    return np.where(unit > 0.0, unit * hk, unit)


def _eval_ledger(df: pd.DataFrame, prob_col: str, *, water_label: str) -> dict[str, Any]:
    """基础账本评估：显式双报 ic_vs_y_unb 与 ic_vs_unit，严禁将模拟水冒充真实实水。"""
    if df.empty:
        return {"rows": 0}
    y = df["y"].to_numpy(dtype=np.float64)
    p = np.clip(df[prob_col].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
    unit = df["unit"].to_numpy(dtype=np.float64)

    ll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    brier = float(np.mean((p - y) ** 2))
    ic_y = float(np.corrcoef(p, y)[0, 1]) if np.std(p) > 1e-12 and np.std(y) > 1e-12 else 0.0
    ic_u = float(np.corrcoef(p, unit)[0, 1]) if np.std(p) > 1e-12 and np.std(unit) > 1e-12 else 0.0

    def _top25_block(sub: pd.DataFrame) -> dict[str, Any]:
        if sub.empty:
            return {"bets": 0}
        ranked = sub.sort_values([prob_col, "match_id", "market_key", "side_tag"], ascending=[False, True, True, True])
        top1 = ranked.drop_duplicates(subset=["match_id"], keep="first")
        k = max(1, int(round(len(top1) * 0.25)))
        sel = top1.iloc[:k]
        u = sel["unit"].to_numpy(dtype=np.float64)
        hk = sel["hk_odds"].to_numpy(dtype=np.float64)
        valid_hk = np.isfinite(hk) & (hk > 0.0)
        is_real = (sel["origin_class"] == "real_observed").to_numpy(dtype=bool) & valid_hk
        is_sim = (sel["origin_class"] == "model_derived_sim").to_numpy(dtype=bool) & valid_hk
        w = _water_pnl(u, np.where(valid_hk, hk, 0.0))
        dec = u != 0.0
        out = {
            "bets": int(len(sel)),
            "real_observed_bets": int(is_real.sum()),
            "model_derived_sim_bets": int(is_sim.sum()),
            "unbeaten_rate": round(float(np.mean(u >= 0.0)), 4),
            "win_ex_push": round(float(np.mean(u[dec] > 0.0)), 4) if dec.any() else 0.0,
            "pure_unit": round(float(np.sum(u)), 2),
            "avg_hk": round(float(np.nanmean(hk[valid_hk])), 4) if valid_hk.any() else None,
        }
        # 严格分离：仅 real_observed 记 real_water_pnl，派生单列 sim_water_pnl。
        if water_label == "real_only":
            out["real_water_pnl"] = round(float(np.sum(w[is_real])), 2)
            out["real_water_roi"] = round(float(np.sum(w[is_real]) / max(1, int(is_real.sum()))), 4)
        elif water_label == "sim_only":
            out["sim_water_pnl"] = round(float(np.sum(w[is_sim])), 2)
            out["sim_water_roi"] = round(float(np.sum(w[is_sim]) / max(1, int(is_sim.sum()))), 4)
        else:
            valid_mask = (is_real | is_sim)
            out["combined_water_pnl"] = round(float(np.sum(w[valid_mask])), 2) if valid_mask.any() else 0.0
            out["combined_water_roi"] = round(float(np.sum(w[valid_mask]) / max(1, int(valid_mask.sum()))), 4) if valid_mask.any() else 0.0
            out["real_observed_water_pnl"] = round(float(np.sum(w[is_real])), 2) if is_real.any() else 0.0
            out["model_derived_sim_water_pnl"] = round(float(np.sum(w[is_sim])), 2) if is_sim.any() else 0.0
        return out

    return {
        "rows": int(len(df)),
        "matches": int(df["match_id"].nunique()),
        "logloss": round(ll, 6),
        "brier": round(brier, 6),
        "ic_vs_y_unb": round(ic_y, 5),
        "ic_vs_unit": round(ic_u, 5),
        "raw_top25": _top25_block(df),
        "hk76_top25_ref": _top25_block(df[df["hk_odds"] >= 0.76]),
    }


def _evaluate_track(oof_df: pd.DataFrame, seeds: tuple[int, ...]) -> dict[str, Any]:
    """对严格双 seed 对齐后的 eval OOF 输出分来源身份与分池独立账本。"""
    eval_df = oof_df[oof_df["row_role"] == "eval"].copy()
    key_cols = [
        "match_id", "season", "league", "kickoff_utc", "sales_day", "round_no",
        "mcat", "kind", "is_half", "is_star", "price_origin", "origin_class", "bucket",
        "market", "market_key", "side_tag", "line", "hk_odds", "y", "unit", "role", "ym",
    ]
    prob_cols = ["slim_logit", "slim_lgbm", "slim_xgb", "slim_a4", "full_logit", "full_lgbm", "full_xgb", "full_a4"]
    avg = merge_dual_seeds_strict(eval_df, seeds, key_cols, prob_cols)

    out: dict[str, Any] = {
        "origin_counts_eval": avg.groupby("origin_class").size().to_dict(),
        "bucket_counts_eval": avg.groupby("bucket").size().to_dict(),
    }
    for split_name, mask in (
        ("dev_36w_23_26", avg["season"].isin(DEV_3S)),
        ("dev_4s_22_26", avg["season"].isin(DEV_4S)),
        ("stress_26_27", avg["season"] == STRESS),
    ):
        sub = avg.loc[mask]
        ledgers: dict[str, Any] = {}
        pool_specs = (
            ("Real_Executable_9", sub["bucket"] == "Real_Executable_9", "real_only"),
            ("Real_BTTS_1", sub["bucket"] == "Real_BTTS_1", "real_only"),
            ("Derived_Half_Corner_Hcap_1", sub["bucket"] == "Derived_Half_Corner_Hcap_1", "sim_only"),
            ("Derived_Star_10", sub["bucket"] == "Derived_Star_10", "sim_only"),
            ("ALL_20_SPLIT_WATER", sub["bucket"].isin(["Real_Executable_9", "Derived_Half_Corner_Hcap_1", "Derived_Star_10"]), "split"),
            ("Missing_Origin", sub["bucket"] == "Missing_Origin", "split"),
        )
        for pool_name, pmask, w_label in pool_specs:
            p_df = sub.loc[pmask]
            ledgers[pool_name] = {
                "a4_slim": _eval_ledger(p_df, "slim_a4", water_label=w_label),
                "a4_full": _eval_ledger(p_df, "full_a4", water_label=w_label),
            }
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
    print(f"[{track}] 启动步骤 2（P0 修复版：来源分离 + 同场切窗 + 逐族+cal_tail OOF，{len(tasks)} 任务）...", flush=True)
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
    oof_path = OUT_DIR / f"oof_{track}_all20_families_with_cal.parquet"
    pl.from_pandas(oof_df).write_parquet(oof_path)
    summary = _evaluate_track(oof_df, seeds)
    summary["meta"] = {
        "track": track,
        "parquet": str(parquet_path.relative_to(ROOT)),
        "seeds": list(seeds),
        "slim_feature_count": len(feat_slim),
        "full_feature_count": len(feat_full),
        "oof_total_rows": int(len(oof_df)),
        "oof_eval_rows": int((oof_df["row_role"] == "eval").sum()),
        "oof_cal_tail_rows": int((oof_df["row_role"] == "cal_tail").sum()),
        "oof_path": str(oof_path.relative_to(ROOT)),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(f"[{track}] 步骤 2 修复版完成，OOF 写入 {oof_path}，耗时 {time.perf_counter()-t0:.1f}s", flush=True)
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
        "protocol": "Step 2 P0-fixed: origin-separated real vs simulated water, match-grouped fit/cal split, per-family + cal_tail OOF, strict dual-seed key alignment, dual IC (y_unb & unit), NO zpen / NO policy plugins",
        "early": run_track("early", args.workers),
        "live": run_track("live", args.workers),
        "total_elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out_json = OUT_DIR / "m3_12_all20_pool_summary.json"
    _dump(out_json, doc)
    print(f"全部完成，汇总写入 {out_json}，总耗时 {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
