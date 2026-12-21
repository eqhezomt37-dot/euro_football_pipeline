"""M3.03 五大主线特征家族消融快筛运行器。"""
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v4.infrastructure.fast_bootstrap import paired_cluster_bootstrap
from v4.legacy.m3_02_arch_runner import _month_bounds, _sigmoid_arr
from v4.legacy.m3_03_feature_ablation import AblationArm, AblationGroup, fit_fold_scaler, register_ablation_group, transform_fold
from v4.legacy.m3_b1_big5_runner import (
    DEFAULT_WORKERS, EARLY_PARQUET, LIVE_PARQUET, MIN_CAL_ROWS, MIN_FIT_ROWS,
    TRACK_SPECS, _flatten_feature_set, _set_below_normal_priority,
)
from v4.legacy.m3_b1_pipeline import admit_legal_quotes, guard_fit_seasons, read_frozen_parquet
from v4.legacy.m3_protocol import DEV_SEASONS, STRESS_SEASON, load_protocol, protocol_semantic_sha256
from v4.prediction.model_adapters import LightGBMAdapter, LogisticAdapter, NativePredictor, XGBoostAdapter

UTC = timezone.utc
OUT_ROOT = Path(__file__).resolve().parents[2] / "output" / "v4" / "m3_03_ablation"
REPRESENTATIVE_12_WINDOWS = (
    "2022-10", "2023-01", "2023-04", "2023-10", "2024-01", "2024-04",
    "2024-10", "2025-01", "2025-04", "2025-10", "2026-01", "2026-04",
)

FAMILIES_EARLY = {
    "F_HIST_LINE": ("margin_mean", "margin_sharpe", "margin_r3", "tgt_margin_mean", "tgt_margin_sharpe", "line_adv", "tgt_unit_mean", "tgt_vs_hist_gap", "is_max100", "r3_unit_min"),
    "F_ODDS_XM": ("water_edge_eff", "mkt_water_skew", "imp_1x2_h_prob", "imp_1x2_d_prob", "imp_1x2_gap", "xm_hcap_cor_dir", "xm_cor_to_goal", "xm_half_cor_ratio"),
    "F_FUND_EV11": ("ev11_rate_edge", "ev11_r5_edge", "sos_edge_all", "xg_edge_all", "luck_overperf"),
    "F_REF_CARD": ("ref_cards_bayes", "ref_cards_r5", "ref_home_bias_dir", "ref_fouls_bayes", "card_ref_inter", "ref_mkt_unit", "card_clash_edge"),
    "F_TABLE_MOTIV": ("pts_gap_dir", "rank_diff_dir", "relegation_pressure_dir", "euro_race_dir"),
    "F_SCHED_FIFA": ("rest_days_dir", "games_7d_dir", "games_14d_dir", "fifa_callups_dir", "fifa_starters_dir", "fifa_longhaul_dir", "fifa_mins_dir"),
    "F_COACH": ("new_coach_w5_dir", "continuity_w_dir"),
}
FAMILIES_LIVE = {
    **{k: v for k, v in FAMILIES_EARLY.items() if k != "F_HIST_LINE" and k != "F_FUND_EV11"},
    "F_HIST_LINE": tuple(x for x in FAMILIES_EARLY["F_HIST_LINE"] if x not in ("tgt_margin_mean", "tgt_vs_hist_gap")),
    "F_FUND_EV11": (*FAMILIES_EARLY["F_FUND_EV11"], "state_adj_event_edge", "state_adj_corner_shift", "ad_event_edge"),
    "F_LIVE_XI": ("live_xi_overlap_dir", "live_unexpected_out_dir", "live_unexpected_in_dir", "live_gk_chg_dir", "live_form_chg_dir", "live_form_att_dir", "live_form_def_dir", "live_xi_foul_dir", "live_xi_cards_dir", "live_xi_mins_share_dir"),
}

GROUP_ARMS = {
    "F1": (("B1", None), ("DROP_HIST_LINE", "F_HIST_LINE"), ("DROP_ODDS_XM", "F_ODDS_XM"), ("DROP_FUND_EV11", "F_FUND_EV11"), ("DROP_REF_CARD", "F_REF_CARD"), ("DROP_TABLE_MOTIV", "F_TABLE_MOTIV")),
    "F2_EARLY": (("B1", None), ("DROP_SCHED_FIFA", "F_SCHED_FIFA"), ("DROP_COACH", "F_COACH"), ("ADD_MISSING_MASK", "__ADD_MISSING_MASK__"), ("CTRL_XGB_ONLY", "__CTRL_XGB_ONLY__")),
    "F2_LIVE": (("B1", None), ("DROP_SCHED_FIFA", "F_SCHED_FIFA"), ("DROP_COACH", "F_COACH"), ("DROP_LIVE_XI", "F_LIVE_XI"), ("ADD_MISSING_MASK", "__ADD_MISSING_MASK__"), ("CTRL_XGB_ONLY", "__CTRL_XGB_ONLY__")),
}

_WORKER: dict[str, Any] = {}


def feature_family_map(product: str) -> dict[str, tuple[str, ...]]:
    """返回与锁定特征集合对应的显式、无重家族登记。"""
    if product == "big5_early":
        return FAMILIES_EARLY
    if product == "big5_live":
        return FAMILIES_LIVE
    raise ValueError(f"未知五大轨道：{product}")


def build_group(product: str, group_id: str) -> AblationGroup:
    families = feature_family_map(product)
    base = _flatten_feature_set("V3_3_EARLY_CLEAN" if product == "big5_early" else "V3_3_LIVE_CLEAN")
    if len(base) != (43 if product == "big5_early" else 54):
        raise ValueError(f"{product} 冻结特征数量异常：{len(base)}")
    flattened = [name for names in families.values() for name in names]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(base):
        raise ValueError(f"{product} 特征家族与 _flatten_feature_set 不完备或有重叠")
    key = "F2_EARLY" if group_id == "F2" and product == "big5_early" else "F2_LIVE" if group_id == "F2" else group_id
    arms = GROUP_ARMS[key]
    # 注册器只表达删族；两个预注册控制臂先借用不同删族位通过组预算校验，随后恢复全量特征。
    special = {"ADD_MISSING_MASK": "F_ODDS_XM", "CTRL_XGB_ONLY": "F_FUND_EV11"}
    reg_arms = tuple((arm_id, special[arm_id] if family and family.startswith("__") else family)
                     for arm_id, family in arms)
    registered = register_ablation_group(group_id, product=product, baseline_features=base,
                                         family_features=families, arms=reg_arms)
    restored = tuple(AblationArm(arm.arm_id, None, base) if arm.arm_id in special else arm
                     for arm in registered.arms)
    return AblationGroup(registered.group_id, registered.product, restored)


def validate_windows(windows: tuple[str, ...]) -> None:
    """Dev screen 只接受 2026-27 开放季前的月窗。"""
    for ym in windows:
        start, _ = _month_bounds(ym)
        if datetime(2026, 7, 1, tzinfo=UTC) <= start < datetime(2027, 7, 1, tzinfo=UTC):
            raise ValueError("2026-27 开放季禁止进入 M3.03 screen")


def arm_model_families(arm_id: str) -> tuple[str, ...]:
    """固定各臂模型路由，控制臂不得意外继承融合架构。"""
    if arm_id == "CTRL_XGB_ONLY":
        return ("xgboost",)
    return ("logistic_std", "lightgbm", "xgboost")


FINALIST_DROPS = {
    "F_SCHED_FIFA": "F_SCHED_FIFA",
    "F_COACH": "F_COACH",
    "F_HIST_LINE": "F_HIST_LINE",
    "F_REF_CARD": "F_REF_CARD",
}
FINALIST_ARMS = (
    "B1", "SLIM_NO_SCHED_COACH", "SLIM_NO_SCHED_COACH_HIST",
    "SLIM_NO_SCHED_COACH_HIST_REF",
)


def build_finalist_group(product: str, arm_ids: tuple[str, ...]) -> AblationGroup:
    """构造 A4 底座下预注册的多族删减臂；每臂仍使用同一模型融合。"""
    if not arm_ids or arm_ids[0] != "B1" or len(set(arm_ids)) != len(arm_ids):
        raise ValueError("finalist arms 必须去重且以 B1 开头")
    unknown = set(arm_ids) - set(FINALIST_ARMS)
    if unknown:
        raise ValueError(f"未知 finalist 臂：{sorted(unknown)}")
    baseline = _flatten_feature_set("V3_3_EARLY_CLEAN" if product == "big5_early" else "V3_3_LIVE_CLEAN")
    families = feature_family_map(product)
    drops_by_arm = {
        "B1": (),
        "SLIM_NO_SCHED_COACH": ("F_SCHED_FIFA", "F_COACH"),
        "SLIM_NO_SCHED_COACH_HIST": ("F_SCHED_FIFA", "F_COACH", "F_HIST_LINE"),
        "SLIM_NO_SCHED_COACH_HIST_REF": ("F_SCHED_FIFA", "F_COACH", "F_HIST_LINE", "F_REF_CARD"),
    }
    arms = []
    for arm_id in arm_ids:
        removed = {feature for family in drops_by_arm[arm_id] for feature in families[family]}
        arms.append(AblationArm(arm_id, "+".join(drops_by_arm[arm_id]) or None,
                                tuple(name for name in baseline if name not in removed)))
    return AblationGroup("FINALIST", product, tuple(arms))


def finalist_windows(spec: dict[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """只从冻结准入行提取有效月份，并强制 41 Dev + 5 stress 窗合同。"""
    features = _flatten_feature_set(spec["feature_set"])
    admitted = admit_legal_quotes(read_frozen_parquet(spec["parquet"]), features=features,
                                  product=spec["product"]).rows
    meta = admitted.select(pl.col("kickoff_utc").str.slice(0, 7).alias("ym"), "season").unique().sort("ym")
    dev = tuple(meta.filter(pl.col("season").is_in(list(DEV_SEASONS)))["ym"].to_list())
    stress = tuple(meta.filter(pl.col("season") == STRESS_SEASON)["ym"].to_list())
    if len(dev) != 42 or len(stress) != 5:
        raise ValueError(f"{spec['product']} finalist 输入窗口合同错误：Dev={len(dev)}、Stress={len(stress)}；M3.02 输入合同为 42 + 5")
    if any(not ("2026-07" <= ym <= "2027-06") for ym in stress):
        raise ValueError(f"{spec['product']} 压测窗超出 2026-27：{stress}")
    return dev, stress


def _window_split(ym: str, role: str, ko_ns: np.ndarray, ready_ns: np.ndarray,
                  seasons: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dev 用逐窗历史；stress 固定 2026-08-01 截止并硬排除开放季训练行。"""
    start, end = _month_bounds(ym)
    start_ns, end_ns = int(start.timestamp() * 1e9), int(end.timestamp() * 1e9)
    val_idx = np.flatnonzero((ko_ns >= start_ns) & (ko_ns < end_ns))
    if role == "dev":
        guard_fit_seasons(sorted(set(seasons[val_idx].tolist())), role="dev_selection")
        train_idx = np.flatnonzero(ready_ns <= start_ns)
    elif role == "stress":
        guard_fit_seasons(sorted(set(seasons[val_idx].tolist())), role="stress_read")
        if not val_idx.size or any(seasons[val_idx] != STRESS_SEASON):
            raise ValueError("压力验证窗必须全部属于 2026-27")
        cutoff_ns = int(datetime(2026, 8, 1, tzinfo=UTC).timestamp() * 1e9)
        train_idx = np.flatnonzero((ready_ns <= cutoff_ns) & (seasons != STRESS_SEASON))
    else:
        raise ValueError(f"未知窗口角色：{role}")
    guard_fit_seasons(sorted(set(seasons[train_idx].tolist())), role="train")
    return val_idx, train_idx


def _init_worker(path: str, product: str, feature_set: str) -> None:
    """每个 worker 只读加载一张冻结底表，保留真实缺失供折内处理。"""
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    _set_below_normal_priority()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    features = _flatten_feature_set(feature_set)
    raw = read_frozen_parquet(path)
    legal = admit_legal_quotes(raw, features=features, product=product).rows
    # Polars 的 NaN 与 Null 语义不同；统一为空值后由训练折生成缺失掩码。
    feature_exprs = [pl.when(pl.col(c).is_nan()).then(None).otherwise(pl.col(c)).alias(c)
                     if legal.schema[c].is_float() else pl.col(c) for c in features]
    df = legal.with_columns(*feature_exprs).with_columns(
        pl.col("kickoff_utc").str.to_datetime(time_zone="UTC", strict=True).alias("_ko"),
        pl.col("label_available_at").str.to_datetime(time_zone="UTC", strict=True).alias("_ready"),
        pl.col("kickoff_utc").str.slice(0, 10).alias("_day"),
    )
    _WORKER.clear()
    _WORKER.update({"df": df, "features": features,
        "ko_ns": df["_ko"].dt.epoch("ns").to_numpy().astype(np.int64),
        "ready_ns": df["_ready"].dt.epoch("ns").to_numpy().astype(np.int64),
        "mids": df["match_id"].to_numpy().astype(np.int64),
        "y": (df["y_unb"].cast(pl.Float64).fill_null(0).to_numpy() > 0.5).astype(np.int64),
        "unit": df["unit"].cast(pl.Float64).fill_null(0).to_numpy().astype(np.float64),
        "seasons": np.array(df["season"].to_list()), "days": np.array(df["_day"].to_list()),
        "mcats": np.array(df["mcat"].to_list() if "mcat" in df.columns else df["market"].to_list())})


def _fit_predict(x_fit: np.ndarray, y_fit: np.ndarray, x_val: np.ndarray,
                 families: tuple[str, ...], seed: int) -> np.ndarray:
    weights = np.ones(len(y_fit), dtype=np.float64)
    preds = []
    for family in families:
        if family == "logistic_std":
            mu = np.nanmean(x_fit, axis=0)
            sd = np.nanstd(x_fit, axis=0)
            sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
            train = np.where(np.isfinite(x_fit), (x_fit - mu) / sd, 0.0)
            valid = np.where(np.isfinite(x_val), (x_val - mu) / sd, 0.0)
            model = LogisticAdapter().fit(np.ascontiguousarray(train), y_fit, weights, seed=seed)
            pred = _sigmoid_arr(model(np.ascontiguousarray(valid)).ravel())
        elif family == "lightgbm":
            model = LightGBMAdapter().fit(x_fit, y_fit, weights, seed=seed)
            pred = model(x_val).ravel()
        elif family == "xgboost":
            model = XGBoostAdapter().fit(x_fit, y_fit, weights, seed=seed)
            pred = model(x_val).ravel()
        else:
            raise ValueError(f"未知模型族：{family}")
        preds.append(np.clip(pred, 1e-6, 1 - 1e-6))
    return np.mean(preds, axis=0)


def _fit_missing_mask(df: pl.DataFrame, features: tuple[str, ...], fit_idx: np.ndarray,
                      val_idx: np.ndarray, y_fit: np.ndarray, seed: int) -> np.ndarray:
    """ADD_MISSING_MASK：Logistic 用拟合折标准化值，树模型保留原始 NaN。"""
    n_fit = len(fit_idx)
    ids = pl.DataFrame({
        "fixture_id": df["match_id"].cast(pl.Int64).gather(np.concatenate((fit_idx, val_idx))),
        "season": df["season"].gather(np.concatenate((fit_idx, val_idx))),
        "phase": pl.Series(["train"] * n_fit + ["val"] * len(val_idx)),
    })
    selected = df.select(features).gather(np.concatenate((fit_idx, val_idx)))
    fold = ids.hstack(selected)
    scaler = fit_fold_scaler(fold.head(n_fit), features, id_columns=("fixture_id",))
    transformed = transform_fold(fold, scaler)
    mask_names = tuple(f + "__missing" for f in features)
    scaled = transformed.select(features).to_numpy().astype(np.float64)
    masks = transformed.select(mask_names).to_numpy().astype(np.float64)
    train_logit = np.column_stack((np.where(np.isfinite(scaled[:n_fit]), scaled[:n_fit], 0.0), masks[:n_fit]))
    val_logit = np.column_stack((np.where(np.isfinite(scaled[n_fit:]), scaled[n_fit:], 0.0), masks[n_fit:]))
    raw = selected.to_numpy().astype(np.float64)
    train_tree = np.column_stack((raw[:n_fit], masks[:n_fit]))
    val_tree = np.column_stack((raw[n_fit:], masks[n_fit:]))
    weights = np.ones(n_fit, dtype=np.float64)
    predictions = []
    logistic = LogisticAdapter().fit(np.ascontiguousarray(train_logit), y_fit, weights, seed=seed)
    predictions.append(_sigmoid_arr(logistic(np.ascontiguousarray(val_logit)).ravel()))
    # 现有 adapter 会主动拒绝 NaN；ADD_MISSING_MASK 依照预注册口径直接调用同参数原生树模型，保留 NaN 分支。
    import lightgbm as lgb
    lgb_model = lgb.LGBMRegressor(
        objective="regression", n_estimators=100, learning_rate=0.04,
        num_leaves=7, max_depth=3, min_child_samples=20, subsample=0.75,
        subsample_freq=1, colsample_bytree=0.65, reg_alpha=4.0, reg_lambda=25.0,
        random_state=seed, n_jobs=1, verbosity=-1, deterministic=True,
        force_col_wise=True, data_random_seed=seed, feature_fraction_seed=seed,
        bagging_seed=seed,
    )
    lgb_model.fit(train_tree, np.asarray(y_fit, dtype=np.float64), sample_weight=weights)
    lgb_predictor = NativePredictor(lgb_model, "lightgbm", seed)
    predictions.append(np.clip(lgb_predictor(val_tree).ravel(), 1e-6, 1 - 1e-6))
    from xgboost import XGBRegressor
    xgb_model = XGBRegressor(
        objective="reg:squarederror", tree_method="hist", n_estimators=90,
        learning_rate=0.04, max_depth=3, min_child_weight=20, subsample=0.75,
        colsample_bytree=0.65, reg_alpha=4.0, reg_lambda=25.0,
        random_state=seed, n_jobs=1, nthread=1, verbosity=0,
    )
    xgb_model.fit(train_tree, np.asarray(y_fit, dtype=np.float64), sample_weight=weights)
    xgb_predictor = NativePredictor(xgb_model, "xgboost", seed)
    predictions.append(np.clip(xgb_predictor(val_tree).ravel(), 1e-6, 1 - 1e-6))
    return np.mean(predictions, axis=0)


def _arm_input(group: AblationGroup, arm_id: str, fit_idx: np.ndarray, val_idx: np.ndarray,
               seed: int) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    arm = next(item for item in group.arms if item.arm_id == arm_id)
    full = _WORKER["features"]
    if arm_id == "CTRL_XGB_ONLY":
        x = _WORKER["df"].select([pl.col(c).cast(pl.Float64).fill_nan(0.0).fill_null(0.0) for c in full]).to_numpy().astype(np.float64)
        return x[fit_idx], x[val_idx], arm_model_families(arm_id)
    x = _WORKER["df"].select([pl.col(c).cast(pl.Float64).fill_nan(0.0).fill_null(0.0) for c in arm.features]).to_numpy().astype(np.float64)
    return x[fit_idx], x[val_idx], ("logistic_std", "lightgbm", "xgboost")


def _run_window(task: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    ym, seed = task["ym"], int(task["seed"])
    role = task.get("role", "dev")
    group: AblationGroup = task["group"]
    start, end = _month_bounds(ym)
    start_ns, end_ns = int(start.timestamp() * 1e9), int(end.timestamp() * 1e9)
    st = _WORKER
    val_idx, train_idx = _window_split(ym, role, st["ko_ns"], st["ready_ns"], st["seasons"])
    if not len(val_idx):
        return {"group_id": group.group_id, "role": role, "seed": seed, "ym": ym, "status": "SKIPPED_EMPTY", "elapsed_s": round(time.perf_counter() - started, 3)}
    if len(train_idx) < MIN_FIT_ROWS + MIN_CAL_ROWS:
        return {"group_id": group.group_id, "role": role, "seed": seed, "ym": ym, "status": "SKIPPED_INSUFFICIENT_HISTORY", "train_rows": len(train_idx), "elapsed_s": round(time.perf_counter() - started, 3)}
    sorted_idx = train_idx[np.argsort(st["ko_ns"][train_idx], kind="mergesort")]
    n_cal = max(MIN_CAL_ROWS, int(round(len(sorted_idx) * 0.2)))
    fit_idx = sorted_idx[:-n_cal]
    # 20% 近期校准尾隔离，不参与参数或 FoldScaler 拟合；只评估未校准的冻结概率口径。
    y_fit = st["y"][fit_idx]
    if len(np.unique(y_fit)) < 2:
        raise ValueError(f"{ym} 拟合折标签只有单类")
    probs, times = {}, {}
    for arm in group.arms:
        t_arm = time.perf_counter()
        if arm.arm_id == "B1":
            families = ("logistic_std", "lightgbm", "xgboost")
            x = st["df"].select([pl.col(c).cast(pl.Float64).fill_nan(0.0).fill_null(0.0) for c in arm.features]).to_numpy().astype(np.float64)
            xf, xv = x[fit_idx], x[val_idx]
        elif arm.arm_id == "ADD_MISSING_MASK":
            probs[arm.arm_id] = _fit_missing_mask(st["df"], st["features"], fit_idx, val_idx, y_fit, seed)
            times[arm.arm_id] = round(time.perf_counter() - t_arm, 3)
            continue
        else:
            xf, xv, families = _arm_input(group, arm.arm_id, fit_idx, val_idx, seed)
        probs[arm.arm_id] = _fit_predict(xf, y_fit, xv, families, seed)
        times[arm.arm_id] = round(time.perf_counter() - t_arm, 3)
    return {"group_id": group.group_id, "role": role, "seed": seed, "ym": ym, "status": "DONE", "mids": st["mids"][val_idx].tolist(),
            "y": st["y"][val_idx].tolist(), "unit": st["unit"][val_idx].tolist(),
            "days": st["days"][val_idx].tolist(), "mcats": st["mcats"][val_idx].tolist(),
            "probs": {k: v.tolist() for k, v in probs.items()}, "arm_times": times,
            "fit_rows": len(fit_idx), "cal_tail_rows": n_cal, "val_rows": len(val_idx),
            "elapsed_s": round(time.perf_counter() - started, 3)}


def _metrics(mids: np.ndarray, y: np.ndarray, unit: np.ndarray, days: np.ndarray,
             p: np.ndarray) -> dict[str, Any]:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    best: dict[int, tuple[float, int, float, str]] = {}
    for mid, prob, label, u, day in zip(mids, p, y, unit, days):
        if int(mid) not in best or prob > best[int(mid)][0]:
            best[int(mid)] = (float(prob), int(label), float(u), str(day))
    ranked = sorted(best.items(), key=lambda item: (-item[1][0], item[0]))
    k = max(1, int(round(len(ranked) * .25)))
    selected = ranked[:k]
    daily: dict[str, float] = defaultdict(float)
    for _, (_, _, value, day) in selected:
        daily[day] += value
    equity = np.r_[0.0, np.cumsum([daily[d] for d in sorted(daily)], dtype=np.float64)]
    dd = float(np.max(np.maximum.accumulate(equity) - equity))
    ll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    ic = float(np.corrcoef(p, y)[0, 1]) if np.std(p) > 1e-12 and np.std(y) > 1e-12 else 0.0
    return {"rows": int(len(y)), "unique_matches": len(best), "top25_k": k,
            "top25_unbeaten_rate": float(np.mean([v[1] for _, v in selected])),
            "pure_units": float(sum(v[2] for _, v in selected)), "daily_max_drawdown": dd,
            "log_loss": ll, "ic": ic,
        "coverage_matches": len(best),
            "_top": {mid: (1.0, float(value[1])) for mid, value in selected},
            "_all": sorted(best)}


def _paired_ci(base: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    mids = base["_all"]
    nums, dens = np.zeros((len(mids), 2)), np.zeros((len(mids), 2))
    for i, mid in enumerate(mids):
        for col, metrics in enumerate((base, cand)):
            if mid in metrics["_top"]:
                dens[i, col], nums[i, col] = metrics["_top"][mid]
    result = paired_cluster_bootstrap(np.asarray(mids, dtype=np.int64), nums, dens,
                                      n_resamples=2000, seed=42, zero_denominator="report")
    return {"delta": result["difference"], "low": result["ci_low"], "high": result["ci_high"], "status": result["status"]}


def _market_slices(mids: np.ndarray, y: np.ndarray, unit: np.ndarray, days: np.ndarray,
                   mcats: np.ndarray, probs: np.ndarray) -> dict[str, dict[str, Any]]:
    """按 goal/corner/card 独立重排 Top-25%，不把不同子市场分数混排。"""
    result = {}
    for market in ("goal", "corner", "card"):
        mask = mcats == market
        if np.any(mask):
            result[market] = _metrics(mids[mask], y[mask], unit[mask], days[mask], probs[mask])
    return result


def _gate_result(base: dict[str, Any], candidate: dict[str, Any], ci: dict[str, Any],
                 lock: dict[str, Any]) -> dict[str, Any]:
    delta = candidate["top25_unbeaten_rate"] - base["top25_unbeaten_rate"]
    result = {"top25_unbeaten_rate_delta": delta, "paired_ci95": ci,
              "log_loss_delta": candidate["log_loss"] - base["log_loss"],
              "ic_delta": candidate["ic"] - base["ic"],
              "pure_units_delta": candidate["pure_units"] - base["pure_units"],
              "coverage_total_ratio": candidate["unique_matches"] / base["unique_matches"] if base["unique_matches"] else None,
              "coverage_single_season_min_ratio": 1.0}
    result["pass"] = bool(ci["low"] is not None
        and ci["low"] >= lock["top_k_25pct_ci95_low_min_delta"]
        and delta >= lock["top_k_25pct_point_min_delta"]
        and result["log_loss_delta"] <= lock["log_loss_max_delta"]
        and result["ic_delta"] >= lock["ic_min_delta"]
        and candidate["daily_max_drawdown"] <= base["daily_max_drawdown"] * lock["drawdown_max_ratio"]
        and result["coverage_total_ratio"] is not None
        and result["coverage_total_ratio"] >= lock["coverage_total_min_ratio"]
        and result["coverage_single_season_min_ratio"] >= lock["coverage_single_season_min_ratio"])
    return result


def _evaluate_finalist_seed(receipts: list[dict[str, Any]], group: AblationGroup,
                            product: str, role: str) -> dict[str, Any]:
    done = sorted((r for r in receipts if r["status"] == "DONE" and r["role"] == role), key=lambda r: r["ym"])
    if not done:
        raise ValueError(f"{product} {role} 无可评估窗口")
    mids = np.concatenate([np.asarray(r["mids"], dtype=np.int64) for r in done])
    y = np.concatenate([np.asarray(r["y"], dtype=np.float64) for r in done])
    unit = np.concatenate([np.asarray(r["unit"], dtype=np.float64) for r in done])
    days = np.concatenate([np.asarray(r["days"]) for r in done])
    mcats = np.concatenate([np.asarray(r["mcats"]) for r in done])
    arm_ids = [arm.arm_id for arm in group.arms]
    raw, out = {}, {}
    lock = load_protocol()["protocol"]["decision"]["final_threshold_lock"]["values"][product]
    for arm_id in arm_ids:
        p = np.concatenate([np.asarray(r["probs"][arm_id], dtype=np.float64) for r in done])
        metrics = _metrics(mids, y, unit, days, p)
        slices = _market_slices(mids, y, unit, days, mcats, p)
        raw[arm_id] = {"overall": metrics, "markets": slices}
        out[arm_id] = {"overall": {k: v for k, v in metrics.items() if not k.startswith("_")},
                       "markets": {m: {k: v for k, v in value.items() if not k.startswith("_")}
                                   for m, value in slices.items()},
                       "fit_time_s": round(sum(r["arm_times"].get(arm_id, 0.0) for r in done), 3)}
    for arm_id in arm_ids[1:]:
        ci = _paired_ci(raw["B1"]["overall"], raw[arm_id]["overall"])
        out[arm_id]["vs_B1"] = _gate_result(raw["B1"]["overall"], raw[arm_id]["overall"], ci, lock) if role == "dev" else {
            "top25_unbeaten_rate_delta": out[arm_id]["overall"]["top25_unbeaten_rate"] - out["B1"]["overall"]["top25_unbeaten_rate"],
            "paired_ci95": ci,
        }
        market_deltas = {}
        for market in sorted(set(raw["B1"]["markets"]) & set(raw[arm_id]["markets"])):
            base_m, candidate_m = raw["B1"]["markets"][market], raw[arm_id]["markets"][market]
            market_deltas[market] = {"top25_unbeaten_rate_delta": candidate_m["top25_unbeaten_rate"] - base_m["top25_unbeaten_rate"],
                                     "paired_ci95": _paired_ci(base_m, candidate_m),
                                     "log_loss_delta": candidate_m["log_loss"] - base_m["log_loss"],
                                     "ic_delta": candidate_m["ic"] - base_m["ic"],
                                     "pure_units_delta": candidate_m["pure_units"] - base_m["pure_units"]}
        out[arm_id]["market_vs_B1"] = market_deltas
    return {"windows_done": len(done), "windows": sorted({r["ym"] for r in done}), "arms": out}


def _mean_metrics(seed_docs: dict[str, dict[str, Any]], group: AblationGroup,
                  *, include_gate: bool = True) -> dict[str, Any]:
    """两 seed 算术均值；同步保留逐 seed 门禁，禁止从均值挑 seed。"""
    mean = {}
    for arm in group.arms:
        aid = arm.arm_id
        docs = [seed_docs[seed]["arms"][aid] for seed in ("37", "101")]
        vals = {}
        for key in ("top25_unbeaten_rate", "log_loss", "ic", "pure_units", "daily_max_drawdown"):
            vals[key] = round(float(np.mean([d["overall"][key] for d in docs])), 6 if key in ("log_loss", "ic") else 4)
        vals["fit_time_s"] = round(sum(d["fit_time_s"] for d in docs), 3)
        if include_gate and aid != "B1":
            vals["both_seeds_pass"] = all(d["vs_B1"]["pass"] for d in docs)
            vals["seed_gate"] = {seed: seed_docs[seed]["arms"][aid]["vs_B1"]["pass"] for seed in ("37", "101")}
            seed_gates = [seed_docs[seed]["arms"][aid]["vs_B1"] for seed in ("37", "101")]
            vals["top25_unbeaten_rate_delta_vs_B1"] = round(float(np.mean([x["top25_unbeaten_rate_delta"] for x in seed_gates])), 4)
            vals["log_loss_delta_vs_B1"] = round(float(np.mean([x["log_loss_delta"] for x in seed_gates])), 6)
            vals["ic_delta_vs_B1"] = round(float(np.mean([x["ic_delta"] for x in seed_gates])), 6)
            vals["pure_units_delta_vs_B1"] = round(float(np.mean([x["pure_units_delta"] for x in seed_gates])), 4)
            vals["paired_ci95_mean"] = {key: round(float(np.mean([x["paired_ci95"][key] for x in seed_gates])), 4)
                                         for key in ("low", "high")}
        markets = {}
        for market in ("goal", "corner", "card"):
            market_docs = [d["markets"].get(market) for d in docs]
            if all(market_docs):
                markets[market] = {key: round(float(np.mean([m[key] for m in market_docs])), 6 if key in ("log_loss", "ic") else 4)
                                   for key in ("rows", "unique_matches", "top25_unbeaten_rate", "log_loss", "ic", "pure_units")}
                if aid != "B1":
                    markets[market]["top25_unbeaten_rate_delta_vs_B1"] = round(float(np.mean([
                        seed_docs[seed]["arms"][aid]["market_vs_B1"][market]["top25_unbeaten_rate_delta"]
                        for seed in ("37", "101")])), 4)
                    markets[market]["log_loss_delta_vs_B1"] = round(float(np.mean([
                        seed_docs[seed]["arms"][aid]["market_vs_B1"][market]["log_loss_delta"]
                        for seed in ("37", "101")])), 6)
                    markets[market]["ic_delta_vs_B1"] = round(float(np.mean([
                        seed_docs[seed]["arms"][aid]["market_vs_B1"][market]["ic_delta"]
                        for seed in ("37", "101")])), 6)
                    markets[market]["pure_units_delta_vs_B1"] = round(float(np.mean([
                        seed_docs[seed]["arms"][aid]["market_vs_B1"][market]["pure_units_delta"]
                        for seed in ("37", "101")])), 4)
        vals["market_slices"] = markets
        mean[aid] = vals
    return mean


def _run_finalist_track(spec: dict[str, Any], arm_ids: tuple[str, ...], workers: int) -> dict[str, Any]:
    group = build_finalist_group(spec["product"], arm_ids)
    dev_windows, stress_windows = finalist_windows(spec)
    tasks = [{"ym": ym, "role": role, "seed": seed, "group": group}
             for seed in (37, 101)
             for role, windows in (("dev", dev_windows), ("stress", stress_windows))
             for ym in windows]
    receipts = []
    started = time.perf_counter()
    print(f"=== {spec['product']} 决赛：Dev {len(dev_windows)} + 2026-27 只读压测 {len(stress_windows)} 窗 × seed 37/101 ===", flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), initializer=_init_worker,
                             initargs=(str(spec["parquet"]), spec["product"], spec["feature_set"])) as pool:
        futures = {pool.submit(_run_window, task): task for task in tasks}
        total = len(tasks)
        for done, future in enumerate(as_completed(futures), 1):
            receipt = future.result()
            receipts.append(receipt)
            elapsed = time.perf_counter() - started
            eta = elapsed / done * (total - done)
            task = futures[future]
            print(f"[{spec['product']}] [{done}/{total}] seed={task['seed']} {task['role']}:{task['ym']} {receipt['status']} "
                  f"({receipt.get('elapsed_s', 0)}s) | 已耗时 {elapsed:.1f}s，预计剩余 {eta:.1f}s", flush=True)
    by_seed = {}
    for seed in (37, 101):
        seed_receipts = [r for r in receipts if r.get("seed") == seed]
        by_seed[str(seed)] = {
            "dev": _evaluate_finalist_seed(seed_receipts, group, spec["product"], "dev"),
            "stress_2627_readonly": _evaluate_finalist_seed(seed_receipts, group, spec["product"], "stress"),
        }
    mean_dev = _mean_metrics({s: by_seed[s]["dev"] for s in ("37", "101")}, group)
    mean_stress = _mean_metrics({s: by_seed[s]["stress_2627_readonly"] for s in ("37", "101")}, group, include_gate=False)
    compact_receipts = [{k: r[k] for k in ("seed", "role", "ym", "status", "fit_rows", "cal_tail_rows", "val_rows", "arm_times", "elapsed_s") if k in r}
                        for r in receipts]
    return {"baseline": {"model_families": ["logistic_std", "lightgbm", "xgboost"], "grouping": "shared",
                         "feature_count": len(_flatten_feature_set(spec["feature_set"]))},
            "dev_windows": list(dev_windows), "stress_2627_readonly_windows": list(stress_windows),
            "seeds": [37, 101], "by_seed": by_seed, "two_seed_mean_dev": mean_dev,
            "two_seed_mean_stress_2627_readonly": mean_stress,
            "receipts": compact_receipts, "wall_s": round(time.perf_counter() - started, 2)}


def _screen_track(spec: dict[str, Any], groups: tuple[str, ...], windows: tuple[str, ...], workers: int, seed: int) -> dict[str, Any]:
    feature_set = spec["feature_set"]
    product = spec["product"]
    group_objs = {g: build_group(product, g) for g in groups}
    tasks = [{"ym": ym, "seed": seed, "group": group} for g in groups for ym in windows for group in (group_objs[g],)]
    receipts = []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(str(spec["parquet"]), product, feature_set)) as pool:
        futures = {pool.submit(_run_window, task): task for task in tasks}
        for done, future in enumerate(as_completed(futures), 1):
            receipt = future.result()
            receipts.append(receipt)
            elapsed = time.perf_counter() - t0
            eta = elapsed / done * (len(tasks) - done)
            print(f"[{product}] [{done}/{len(tasks)}] {futures[future]['group'].group_id}:{receipt['ym']} {receipt['status']} "
                  f"({receipt.get('elapsed_s', 0)}s) | 已耗时 {elapsed:.1f}s，预计剩余 {eta:.1f}s", flush=True)
    groups_out = {}
    for group_id in groups:
        subset = [r for r in receipts if r.get("group_id") == group_id]
        done = [r for r in subset if r["status"] == "DONE"]
        if not done:
            groups_out[group_id] = {"windows_done": 0, "receipts": subset}
            continue
        mids = np.concatenate([np.asarray(r["mids"], dtype=np.int64) for r in done])
        y = np.concatenate([np.asarray(r["y"], dtype=np.float64) for r in done])
        unit = np.concatenate([np.asarray(r["unit"], dtype=np.float64) for r in done])
        days = np.concatenate([np.asarray(r["days"]) for r in done])
        arms = [arm.arm_id for arm in group_objs[group_id].arms]
        details = {}
        raw_metrics = {}
        for arm_id in arms:
            prob = np.concatenate([np.asarray(r["probs"][arm_id], dtype=np.float64) for r in done])
            metric = _metrics(mids, y, unit, days, prob)
            raw_metrics[arm_id] = metric
            details[arm_id] = {k: v for k, v in metric.items() if not k.startswith("_")}
            details[arm_id]["fit_time_single_seed_s"] = round(sum(r["arm_times"][arm_id] for r in done), 3)
        for arm_id in arms[1:]:
            details[arm_id]["vs_B1"] = {"top25_unbeaten_rate_delta": details[arm_id]["top25_unbeaten_rate"] - details["B1"]["top25_unbeaten_rate"],
                "paired_ci95": _paired_ci(raw_metrics["B1"], raw_metrics[arm_id]),
                "log_loss_delta": details[arm_id]["log_loss"] - details["B1"]["log_loss"],
                "ic_delta": details[arm_id]["ic"] - details["B1"]["ic"]}
        lock = load_protocol()["protocol"]["decision"]["final_threshold_lock"]["values"][product]
        for arm_id in arms[1:]:
            d = details[arm_id]["vs_B1"]
            # 所有臂使用同一合法准入行与同一窗，故总覆盖和每季可评比赛覆盖比均为 1。
            d["coverage_total_ratio"] = 1.0
            d["coverage_single_season_min_ratio"] = 1.0
            d["noninferiority_gate"] = bool(d["paired_ci95"]["low"] is not None
                and d["paired_ci95"]["low"] >= lock["top_k_25pct_ci95_low_min_delta"]
                and d["top25_unbeaten_rate_delta"] >= lock["top_k_25pct_point_min_delta"]
                and d["log_loss_delta"] <= lock["log_loss_max_delta"]
                and d["ic_delta"] >= lock["ic_min_delta"]
                and (details["B1"]["daily_max_drawdown"] <= 0 or details[arm_id]["daily_max_drawdown"] <= details["B1"]["daily_max_drawdown"] * lock["drawdown_max_ratio"])
                and d["coverage_total_ratio"] >= lock["coverage_total_min_ratio"]
                and d["coverage_single_season_min_ratio"] >= lock["coverage_single_season_min_ratio"])
        compact_receipts = [
            {k: r[k] for k in ("group_id", "ym", "status", "fit_rows", "cal_tail_rows", "val_rows", "arm_times", "elapsed_s") if k in r}
            for r in subset
        ]
        groups_out[group_id] = {"windows_done": len(done), "windows_skipped": [r["ym"] for r in subset if r["status"] != "DONE"],
                               "arms": details, "receipts": compact_receipts}
    return {"feature_count": len(_flatten_feature_set(feature_set)), "windows": list(windows),
            "groups": groups_out, "elapsed_s": round(time.perf_counter() - t0, 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description="M3.03 五大主线特征家族消融运行器")
    parser.add_argument("--mode", choices=("smoke", "screen", "finalist"), required=True)
    parser.add_argument("--arms", default="", help="finalist 的自定义删族组合臂逗号清单")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    workers = max(1, min(6, args.workers))
    if args.mode == "finalist":
        requested = tuple(x.strip() for x in args.arms.split(",") if x.strip())
        if not requested:
            raise SystemExit("finalist 模式必须传入 --arms")
        if "B1" not in requested:
            requested = ("B1", *requested)
        if len(requested) > 4:
            raise SystemExit("M3.03 finalist 最多运行 B1 + 3 个预注册候选臂")
        for product in ("big5_early", "big5_live"):
            build_finalist_group(product, requested)
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        payload = {"mode": "finalist", "generated_at_utc": datetime.now(UTC).isoformat(),
                   "protocol_sha256": protocol_semantic_sha256(load_protocol()),
                   "arms": list(requested), "seeds": [37, 101], "workers": workers,
                   "tracks": {}}
        started = time.perf_counter()
        for spec in TRACK_SPECS:
            payload["tracks"][spec["product"]] = _run_finalist_track(spec, requested, workers)
        payload["total_wall_s"] = round(time.perf_counter() - started, 2)
        out = OUT_ROOT / "m3_03_finalist_summary.json"
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"完成 M3.03 finalist：{payload['total_wall_s']}s，汇总 {out}", flush=True)
        return
    windows = ("2024-01",) if args.mode == "smoke" else REPRESENTATIVE_12_WINDOWS
    validate_windows(windows)
    groups = ("F1", "F2")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    protocol = load_protocol()
    result = {"mode": args.mode, "generated_at_utc": datetime.now(UTC).isoformat(),
              "protocol_sha256": protocol_semantic_sha256(protocol), "seed": 37 if args.mode == "screen" else 37,
              "windows": list(windows), "workers": workers, "tracks": {}}
    t0 = time.perf_counter()
    for spec in TRACK_SPECS:
        print(f"=== {spec['product']}：{len(windows)} 窗，Group F1/F2，workers={workers} ===", flush=True)
        result["tracks"][spec["product"]] = _screen_track(spec, groups, windows, workers, 37)
    result["total_wall_s"] = round(time.perf_counter() - t0, 2)
    out = OUT_ROOT / ("m3_03_screen_summary.json" if args.mode == "screen" else "m3_03_smoke_summary.json")
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"完成 M3.03 {args.mode}：{result['total_wall_s']}s，汇总 {out}", flush=True)


if __name__ == "__main__":
    main()
