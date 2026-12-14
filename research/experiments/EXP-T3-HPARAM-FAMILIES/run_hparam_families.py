"""Luna-4：内层前向调参、36 窗候选 RawOOFStore 和公平插件评估。"""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import ctypes
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil
from catboost import CatBoostRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from model.core.antisym import add_dual_arr, add_view_group_columns, compute_time_weights, make_pair_diff
from model.core.canonical_center import CANONICAL_CENTER_COLS, CanonicalPrefixCenterer
from model.core.v2_engine import _ref_scale_split, apply_antisym_skew_jitter
from model.core.feature_sets import get_feature_set
from model.core.raw_oof_store import RawOOFStore

DATASET = ROOT / "model/artifacts/datasets/big5_v32_live_t20_train_clean.parquet"
BASE_RAW = ROOT / "research/experiments/EXP-V33-F2-F5-L3-PK/V33_F2_F5_d991/raw_oof"
BASE_ARM = "V33_F2_F5_d991_live"
OUT_RAW = HERE / "raw_oof"
CHECKPOINTS = HERE / "checkpoints"
REPORT_JSON = HERE / "stage2_metrics.json"
REPORT_MD = HERE / "report.md"
METRICS_CSV = HERE / "metrics.csv"
DEV_SEASONS = ("2023-24", "2024-25", "2025-26")
SEEDS = (42, 2024)
VIEWS = ("L3c",)
TREE_N_JOBS = 4
GROUP_WORKERS = 2
INNER_ROUNDS = 12
ZPEN_VARIANTS = ("B0_bare", "+watchlist_6", "+zpen_0.15", "+zpen_0.30")
BASE_FAMILIES = ("lin_reg", "cls_bt", "krr_nys", "lgb_reg", "xgb_reg", "lgb_cls")

# 只保留结构先验明确的轻量候选；default 档用于同口径复核。
CANDIDATES: dict[str, dict[str, Any]] = {
    "lgb_v33_default": {"num_leaves": 7, "max_depth": 3, "learning_rate": 0.04,
                         "reg_alpha": 4.0, "reg_lambda": 25.0, "num_boost_round": 100},
    "lgb_strong_reg": {"num_leaves": 5, "max_depth": 2, "learning_rate": 0.035,
                       "reg_alpha": 8.0, "reg_lambda": 40.0, "num_boost_round": 100},
    "lgb_depth4_reg": {"num_leaves": 11, "max_depth": 4, "learning_rate": 0.035,
                       "reg_alpha": 4.0, "reg_lambda": 25.0, "num_boost_round": 100},
    "catboost_reg": {"depth": 4, "learning_rate": 0.04, "iterations": 140, "l2_leaf_reg": 8.0},
}
ALL_ARMS = (*CANDIDATES, "cat_inner_tuned", "baseline_l3c",
            "add7_catboost_reg", "add7_cat_inner_tuned",
            "replace_lgb_catboost_reg", "replace_lgb_cat_inner_tuned")


def _set_below_normal() -> None:
    """Windows 后台任务降到 BelowNormal。"""
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
        except (AttributeError, OSError):
            pass


def inner_split(train: pd.DataFrame, n_rounds: int = INNER_ROUNDS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按历史轮次尾段构造扩展前向验证，拒绝任何时间倒置。"""
    rounds = np.sort(pd.to_numeric(train["rel_round"], errors="coerce").dropna().unique())
    if len(rounds) <= n_rounds:
        raise ValueError(f"历史轮次不足以留出 {n_rounds} 轮内层验证")
    first_valid = rounds[-n_rounds]
    fit = train.loc[pd.to_numeric(train["rel_round"], errors="coerce").lt(first_valid)]
    valid = train.loc[pd.to_numeric(train["rel_round"], errors="coerce").ge(first_valid)]
    if "_label_ready_utc" in fit:
        decision = (pd.to_datetime(valid["decision_as_of_utc"], utc=True, errors="coerce").min()
                    if "decision_as_of_utc" in valid else
                    pd.to_datetime(valid["kickoff_utc"], utc=True, errors="coerce").min())
        fit = fit.loc[pd.to_datetime(fit["_label_ready_utc"], utc=True).le(decision)]
        if "kickoff_utc" in fit and pd.to_datetime(fit["kickoff_utc"], utc=True, errors="coerce").max() >= decision:
            raise AssertionError("内层训练比赛时间越过验证窗决策时间")
    if fit.empty or valid.empty or fit["rel_round"].max() >= valid["rel_round"].min():
        raise AssertionError("内层验证必须严格晚于内层拟合前缀")
    return fit, valid


def _prepare(train: pd.DataFrame, targets: dict[str, pd.DataFrame], cols: list[str], ref_round: float):
    """同一类别/折只构造一次 pair-diff、StandardScaler 与目标矩阵。"""
    X = make_pair_diff(train, cols).astype(np.float32, copy=False)
    # 树模型消费未标准化差分；仍共享同一个 StandardScaler 拟合状态，供本实验线性候选扩展复用，避免复制大型标准化矩阵。
    scaler = StandardScaler().fit(X)
    target_arrays = {}
    for name, frame in targets.items():
        target_X = make_pair_diff(frame, cols).astype(np.float32, copy=False)
        target_arrays[name] = (frame, target_X, scaler)
    y = pd.to_numeric(train["unit"], errors="raise").to_numpy(dtype=np.float32)
    weights = compute_time_weights(train["rel_round"].to_numpy(), ref_round=ref_round, decay=0.991)
    # 标准化底表供候选共享；两类树族依照生产口径在未标准化对偶差分上拟合。
    return X, scaler, y, weights, target_arrays


def _fit_profiles(X: np.ndarray, y: np.ndarray, weights: np.ndarray, seed: int,
                  targets: dict[str, tuple[pd.DataFrame, np.ndarray, np.ndarray]]) -> dict[str, dict[str, np.ndarray]]:
    """缓存同一训练矩阵的 LightGBM 原生 Dataset bins，并一次拟合候选档位。"""
    dataset = lgb.Dataset(X, label=y, weight=weights, free_raw_data=False)
    dataset.construct()
    output: dict[str, dict[str, np.ndarray]] = {}
    for name, params in CANDIDATES.items():
        if name == "catboost_reg":
            model = CatBoostRegressor(
                depth=params["depth"], learning_rate=params["learning_rate"],
                iterations=params["iterations"], l2_leaf_reg=params["l2_leaf_reg"],
                random_seed=seed, thread_count=TREE_N_JOBS, verbose=0,
                allow_writing_files=False, loss_function="RMSE",
            ).fit(X, y, sample_weight=weights)
            predict = lambda matrix: model.predict(matrix)
        else:
            dataset.set_label(y)
            dataset.set_weight(weights)
            model = lgb.train({
                "objective": "regression", "metric": "None", "verbosity": -1,
                "num_leaves": params["num_leaves"], "max_depth": params["max_depth"],
                "learning_rate": params["learning_rate"], "min_child_samples": max(45, len(X) // 45),
                "feature_fraction": 0.65, "bagging_fraction": 0.75, "bagging_freq": 1,
                "lambda_l1": params["reg_alpha"], "lambda_l2": params["reg_lambda"],
                "seed": seed, "num_threads": TREE_N_JOBS,
            }, dataset, num_boost_round=params["num_boost_round"])
            predict = lambda matrix: model.predict(matrix)
        output[name] = {
            target_name: add_dual_arr(frame, predict(Xraw))
            for target_name, (frame, Xraw, _Xsraw) in targets.items()
        }
    return output


def _row_keys(frame: pd.DataFrame) -> pd.Series:
    return (frame["match_id"].astype(str) + "|" + frame["pair_id"].astype(str) + "|"
            + frame["market_key"].astype(str) + "|" + frame["side_tag"].astype(str) + "|"
            + pd.to_numeric(frame["line"], errors="coerce").round(4).astype(str))


def _valid_rows(data: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """按基线窗口 match_id 缩小后使用完整合同键恢复现役行顺序。"""
    mids = pd.to_numeric(reference["match_id"], errors="raise").astype(np.int64).unique()
    subset = data.loc[data["match_id"].isin(mids)]
    positions = dict(zip(_row_keys(subset).to_numpy(), subset.index.to_numpy()))
    ordered = [positions[key] for key in _row_keys(reference).to_numpy()]
    result = data.loc[ordered].reset_index(drop=True)
    if not _row_keys(result).reset_index(drop=True).equals(_row_keys(reference).reset_index(drop=True)):
        raise AssertionError("候选验证行与现役 RawOOFStore 行键/行序不一致")
    return result


def _load_dataset(feature_cols: list[str] | None = None) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """单次载入现役 clean T-20 训练底表，并预计算成熟时间掩码。"""
    selected_features = list(feature_cols or get_feature_set("V3_3_LIVE_CLEAN")[0])
    needed = set(selected_features) | set(CANONICAL_CENTER_COLS)
    needed.update(("match_id", "pair_id", "season", "league", "kickoff_utc", "decision_as_of_utc",
                   "label_available_at", "rel_round", "mcat", "kind", "is_half", "side_tag", "unit",
                   "y_win", "y_unb", "y_push", "market_key", "line"))
    frame = pd.read_parquet(DATASET, columns=sorted(needed), use_threads=False)
    frame["match_id"] = pd.to_numeric(frame["match_id"], errors="raise").astype(np.int64)
    if "luck_overperf" in frame:
        frame.loc[frame["mcat"].astype(str).ne("goal"), "luck_overperf"] = 0.0
    kickoff = pd.to_datetime(frame["kickoff_utc"], utc=True, format="mixed")
    ready = kickoff + pd.Timedelta(minutes=150)
    if "label_available_at" in frame:
        available = pd.to_datetime(frame["label_available_at"], utc=True, format="mixed", errors="coerce")
        ready = pd.Series(np.where(available.notna() & available.gt(ready), available, ready), index=frame.index)
        ready = pd.to_datetime(ready, utc=True)
    label_ok = frame[["unit", "y_win", "y_unb", "y_push"]].notna().all(axis=1).to_numpy()
    frame["_label_ready_utc"] = pd.to_datetime(ready, utc=True).to_numpy()
    return frame, kickoff.astype("int64").to_numpy(), ready.astype("int64").to_numpy(), label_ok


def _save_arm(store: RawOOFStore, name: str, window: str, valid: pd.DataFrame,
              valid_components: list[dict], cal: pd.DataFrame, cal_components: list[dict],
              component_names: list[str], weights: list[float], family_weights: dict[str, float],
              metadata: dict[str, Any]) -> None:
    """按 RawOOFStore schema 保存多 seed 成分与运行血缘。"""
    components = [{"name": component_names[i], "weight": weights[i], "views": list(VIEWS),
                   "family_weights": dict(family_weights), "zpen_gamma": 0.30, "mkt_zcal": False}
                  for i in range(len(component_names))]
    store.save_window_raw(name, window, valid, valid_components, cal, cal_components,
                          {**metadata, "views": list(VIEWS), "components": components})


def _window_candidates(window: str, frame: pd.DataFrame, ko_ns: np.ndarray, ready_ns: np.ndarray,
                       label_ok: np.ndarray, feature_cols: list[str], store: RawOOFStore,
                       out_store: RawOOFStore, *, write: bool = True) -> dict[str, Any]:
    """单个外层窗口：前向选档，再以 full-train 预测 valid、head-train 预测 cal。"""
    base_data = store.load_window_raw(BASE_ARM, window)
    base_meta, base_valid = base_data["metadata"], base_data["valid_raw"]
    cutoff = pd.Timestamp(base_meta["train_cutoff_utc"])
    cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
    cutoff_ns = cutoff.value
    train = frame.loc[label_ok & (ko_ns < cutoff_ns) & (ready_ns <= cutoff_ns)].reset_index(drop=True)
    valid_meta = base_valid.loc[:, [c for c in base_valid if not c.startswith("comp__")]].reset_index(drop=True)
    valid = _valid_rows(frame, valid_meta)
    if not base_meta.get("data_snapshot_sha") or not base_meta.get("protocol_sha"):
        raise ValueError(f"{window} 现役基线缺少数据/协议血缘")

    # 内层中心化只用内层拟合前缀；不得以外层训练全量变换参数泄漏到内层验证。
    inner_fit, inner_valid = inner_split(train)
    inner_valid = inner_valid.reset_index(drop=True)
    inner_fit = inner_fit.reset_index(drop=True)
    inner_ref = float(inner_fit["rel_round"].max()) + 1.0
    inner_center = CanonicalPrefixCenterer().fit(inner_fit)
    inner_fit = inner_center.transform(inner_fit)
    inner_valid = inner_center.transform(inner_valid)
    inner_fit = apply_antisym_skew_jitter(inner_fit, sigma=0.008, seed=42)
    inner_scores: dict[str, dict[str, float]] = {m: {} for m in ("goal", "corner", "card")}
    for category in ("goal", "corner", "card"):
        print(f"[{window}/inner] 评估 {category} 的 4 个候选档位", flush=True)
        tr_cat = inner_fit.loc[inner_fit["mcat"].eq(category)].reset_index(drop=True)
        va_cat = inner_valid.loc[inner_valid["mcat"].eq(category)].reset_index(drop=True)
        if tr_cat.empty or va_cat.empty:
            raise ValueError(f"{window} 内层折 {category} 训练或验证样本为空")
        X, _Xs, y, weights, targets = _prepare(tr_cat, {"inner": va_cat}, feature_cols, inner_ref)
        predictions = _fit_profiles(X, y, weights, 42, targets)
        truth = pd.to_numeric(va_cat["unit"], errors="raise").to_numpy(dtype=float)
        for candidate, values in predictions.items():
            inner_scores[category][candidate] = float(np.mean(np.abs(truth - values["inner"])))
    selected = {m: min(scores, key=scores.get) for m, scores in inner_scores.items()}

    # CanonicalPrefixCenterer 使用完整的、截止时已成熟历史；训练期 skew 抖动按 42/2024 seed 独立生成。
    centerer = CanonicalPrefixCenterer().fit(train)
    train = centerer.transform(train)
    valid = centerer.transform(valid)
    head, cal_train, _rounds, _cal_cut = _ref_scale_split(train)
    if cal_train.empty:
        raise ValueError(f"{window} 不能构造生产比例的校准尾段")
    cal_meta = base_data["cal_tail_raw"].loc[:, [c for c in base_data["cal_tail_raw"]
                                                if not c.startswith("comp__")]].reset_index(drop=True)
    local_cal_keys, stored_cal_keys = set(_row_keys(cal_train)), set(_row_keys(cal_meta))
    if local_cal_keys != stored_cal_keys or len(local_cal_keys) != len(cal_train):
        raise AssertionError(f"{window} 候选 cal 与现役 RawOOFStore 行键集合不同")
    cal = _valid_rows(frame, cal_meta)

    candidate_valid: dict[str, list[dict]] = {name: [] for name in CANDIDATES}
    candidate_cal: dict[str, list[dict]] = {name: [] for name in CANDIDATES}
    timings: dict[str, float] = {}
    for seed in SEEDS:
        tr_full = apply_antisym_skew_jitter(train, sigma=0.008, seed=seed)
        tr_head = tr_full.loc[head.index].reset_index(drop=True)
        valid_seed: dict[str, dict] = {name: {} for name in CANDIDATES}
        cal_seed: dict[str, dict] = {name: {} for name in CANDIDATES}
        for category in ("goal", "corner", "card"):
            print(f"[{window}/seed={seed}] 拟合 {category} 的 full→valid 与 head→cal", flush=True)
            va_idx = np.flatnonzero(valid["mcat"].eq(category).to_numpy())
            ca_idx = np.flatnonzero(cal["mcat"].eq(category).to_numpy())
            va_cat, ca_cat = valid.iloc[va_idx].reset_index(drop=True), cal.iloc[ca_idx].reset_index(drop=True)
            full_cat = tr_full.loc[tr_full["mcat"].eq(category)].reset_index(drop=True)
            head_cat = tr_head.loc[tr_head["mcat"].eq(category)].reset_index(drop=True)
            if va_cat.empty or ca_cat.empty or full_cat.empty or head_cat.empty:
                raise ValueError(f"{window}/{category} 外层 train/valid/cal 切片为空")
            full_ref, head_ref = float(train["rel_round"].max()) + 1.0, float(head["rel_round"].max()) + 1.0
            full_X, _full_Xs, full_y, full_sw, valid_targets = _prepare(full_cat, {"valid": va_cat}, feature_cols, full_ref)
            started = time.perf_counter()
            full_predictions = _fit_profiles(full_X, full_y, full_sw, seed, valid_targets)
            timings[f"{seed}:{category}:full_to_valid"] = time.perf_counter() - started
            head_X, _head_Xs, head_y, head_sw, cal_targets = _prepare(head_cat, {"cal": ca_cat}, feature_cols, head_ref)
            started = time.perf_counter()
            cal_predictions = _fit_profiles(head_X, head_y, head_sw, seed, cal_targets)
            timings[f"{seed}:{category}:head_to_cal"] = time.perf_counter() - started
            for candidate in CANDIDATES:
                va_arr = np.zeros(len(valid), dtype=np.float64)
                ca_arr = np.zeros(len(cal), dtype=np.float64)
                va_arr[va_idx] = full_predictions[candidate]["valid"]
                ca_arr[ca_idx] = cal_predictions[candidate]["cal"]
                valid_seed[candidate][("L3c", candidate)] = va_arr
                cal_seed[candidate][("L3c", candidate)] = ca_arr
        for candidate in CANDIDATES:
            candidate_valid[candidate].append(valid_seed[candidate])
            candidate_cal[candidate].append(cal_seed[candidate])

    # 内层胜出档只是在每个类别选择已训练候选的 full-train 输出，不二次拟合。
    tuned_valid, tuned_cal = [], []
    for seed_idx in range(len(SEEDS)):
        va = np.zeros(len(valid), dtype=np.float64)
        ca = np.zeros(len(cal), dtype=np.float64)
        for category, winner in selected.items():
            va_mask = valid["mcat"].eq(category).to_numpy()
            ca_mask = cal["mcat"].eq(category).to_numpy()
            va[va_mask] = candidate_valid[winner][seed_idx][("L3c", winner)][va_mask]
            ca[ca_mask] = candidate_cal[winner][seed_idx][("L3c", winner)][ca_mask]
        tuned_valid.append({("L3c", "cat_inner_tuned"): va})
        tuned_cal.append({("L3c", "cat_inner_tuned"): ca})

    cal_rounds = sorted(float(x) for x in cal_meta["rel_round"].unique())
    metadata = {
        "cal_rounds": cal_rounds, "data_snapshot_sha": base_meta["data_snapshot_sha"],
        "protocol_sha": base_meta["protocol_sha"], "train_cutoff_utc": base_meta["train_cutoff_utc"],
        "fit_count": int(len(train)), "feature_set": "V3_3_LIVE_CLEAN",
        "training_dataset": str(DATASET.relative_to(ROOT)), "decay": 0.991, "seeds": list(SEEDS),
        "skew_jitter_sigma": 0.008, "selection": selected, "inner_scores_mae": inner_scores,
        "resource": {"tree_n_jobs": TREE_N_JOBS, "group_workers": GROUP_WORKERS, "blas_threads": 1},
    }
    if write:
        for candidate in CANDIDATES:
            _save_arm(out_store, candidate, window, valid_meta, candidate_valid[candidate], cal_meta,
                      candidate_cal[candidate], [f"T3_{candidate}_seed{s}" for s in SEEDS],
                      [0.5, 0.5], {candidate: 1.0}, metadata)
        _save_arm(out_store, "cat_inner_tuned", window, valid_meta, tuned_valid, cal_meta, tuned_cal,
                  [f"T3_cat_inner_tuned_seed{s}" for s in SEEDS], [0.5, 0.5],
                  {"cat_inner_tuned": 1.0}, metadata)
        _save_hybrids(window, base_meta, base_valid, base_data["cal_tail_raw"], valid_meta, cal_meta,
                      candidate_valid, candidate_cal, tuned_valid, tuned_cal, metadata, out_store)
    return {"window_id": window, "train_rows": len(train), "head_rows": len(head),
            "cal_rows": len(cal), "valid_rows": len(valid), "train_cutoff_utc": base_meta["train_cutoff_utc"],
            "selected": selected, "inner_scores_mae": inner_scores, "timings_sec": timings,
            "peak_rss_mb": round(psutil.Process().memory_info().peak_wset / (1024 ** 2), 1)
            if hasattr(psutil.Process().memory_info(), "peak_wset") else round(psutil.Process().memory_info().rss / (1024 ** 2), 1)}


def _save_hybrids(window: str, base_meta: dict, base_valid: pd.DataFrame, base_cal: pd.DataFrame,
                  valid: pd.DataFrame, cal: pd.DataFrame, candidate_valid: dict[str, list[dict]],
                  candidate_cal: dict[str, list[dict]], tuned_valid: list[dict], tuned_cal: list[dict],
                  metadata: dict[str, Any], out_store: RawOOFStore) -> None:
    """把候选同名对偶分数嫁接到现役 6 族 L3c 视角，生成加第 7 族与替换 lgb_reg 两种臂。"""
    base_components = base_meta["components"]
    if len(base_components) != 2 or len(candidate_valid["catboost_reg"]) != 2:
        raise ValueError(f"{window} 现役与候选均须提供 seed=42/2024 两成分")
    base_valid_plain = base_valid.loc[:, [c for c in base_valid if not c.startswith("comp__")]].reset_index(drop=True)
    base_cal_plain = base_cal.loc[:, [c for c in base_cal if not c.startswith("comp__")]].reset_index(drop=True)
    if not _row_keys(base_valid_plain).equals(_row_keys(valid)) or not _row_keys(base_cal_plain).equals(_row_keys(cal)):
        raise AssertionError(f"{window} 嫁接 raw 行键未对齐")

    family_names = list(BASE_FAMILIES)
    component_names = [str(c["name"]) for c in base_components]
    component_weights = [float(c["weight"]) for c in base_components]
    baseline_valid, baseline_cal = [], []
    for idx, component in enumerate(base_components):
        baseline_valid.append({(view, fam): base_valid[f"comp__{idx}__{view}__{fam}"].to_numpy(float)
                               for view in VIEWS for fam in family_names})
        baseline_cal.append({(view, fam): base_cal[f"comp__{idx}__{view}__{fam}"].to_numpy(float)
                             for view in VIEWS for fam in family_names})
    _save_arm(out_store, "baseline_l3c", window, valid, baseline_valid, cal, baseline_cal,
              component_names, component_weights, {fam: 1.0 for fam in family_names}, metadata)

    for candidate in ("catboost_reg", "cat_inner_tuned"):
        va_parts = candidate_valid[candidate] if candidate != "cat_inner_tuned" else tuned_valid
        ca_parts = candidate_cal[candidate] if candidate != "cat_inner_tuned" else tuned_cal
        new_family = candidate
        plus_valid, plus_cal, replace_valid, replace_cal = [], [], [], []
        for idx in range(2):
            va_base, ca_base = dict(baseline_valid[idx]), dict(baseline_cal[idx])
            va_new = va_parts[idx][("L3c", new_family)]
            ca_new = ca_parts[idx][("L3c", new_family)]
            va_plus, ca_plus = dict(va_base), dict(ca_base)
            va_plus[("L3c", new_family)] = va_new
            ca_plus[("L3c", new_family)] = ca_new
            plus_valid.append(va_plus)
            plus_cal.append(ca_plus)
            va_replace, ca_replace = dict(va_base), dict(ca_base)
            va_replace[("L3c", "lgb_reg")] = va_new
            ca_replace[("L3c", "lgb_reg")] = ca_new
            replace_valid.append(va_replace)
            replace_cal.append(ca_replace)
        _save_arm(out_store, f"add7_{candidate}", window, valid, plus_valid, cal, plus_cal,
                  component_names, component_weights,
                  {**{fam: 1.0 for fam in family_names}, new_family: 1.0}, metadata)
        _save_arm(out_store, f"replace_lgb_{candidate}", window, valid, replace_valid, cal, replace_cal,
                  component_names, component_weights, {fam: 1.0 for fam in family_names}, metadata)


def _metrics_report(out_store: RawOOFStore, windows: list[str]) -> None:
    """使用 eval_benchmark 原函数口径评估裸模、插件、类别和分季，并对比生产基线。"""
    from scripts import eval_benchmark as evaluator

    active = json.loads(evaluator.ACTIVE_PATH.read_text(encoding="utf-8-sig"))
    variants = [
        ("B0_bare", "score_zpen_0", frozenset()),
        ("+watchlist_6", "score_zpen_0", frozenset(active.get("watchlist_only_markets") or [])),
        ("+zpen_0.15", "score_zpen_015", frozenset(active.get("watchlist_only_markets") or [])),
        ("+zpen_0.30", "score_zpen_030", frozenset(active.get("watchlist_only_markets") or [])),
    ]
    arms = ["V3.3_live_prod_baseline", "baseline_l3c", "add7_catboost_reg", "add7_cat_inner_tuned",
            "replace_lgb_catboost_reg", "replace_lgb_cat_inner_tuned"]
    frames: dict[str, pd.DataFrame] = {}
    picks: dict[str, dict[str, pd.DataFrame]] = {}
    for arm in arms:
        root, name = (BASE_RAW, BASE_ARM) if arm == "V3.3_live_prod_baseline" else (OUT_RAW, arm)
        frame = evaluator.replay_oof(root, name, DATASET, "live")
        frames[arm] = frame
        picks[arm] = evaluator._select_variants(frame, active, variants)

    rows: list[dict[str, Any]] = []
    groups = [("all", None, None)]
    groups.extend((category, "mcat", category) for category in ("goal", "corner", "card"))
    groups.extend((f"season:{season}", "season", season) for season in (*DEV_SEASONS, "2026-27"))
    for arm in arms:
        for variant, _, _ in variants:
            for group_name, column, value in groups:
                selected = picks[arm][variant]
                if column is None:
                    scoped = selected.loc[selected["season"].astype(str).isin(DEV_SEASONS)]
                elif column == "season":
                    scoped = selected.loc[selected["season"].astype(str).eq(value)]
                else:
                    scoped = selected.loc[selected[column].astype(str).eq(value)
                                          & selected["season"].astype(str).isin(DEV_SEASONS)]
                metric = evaluator.risk_metrics(scoped)
                ref_metric = evaluator.risk_metrics(
                    picks["V3.3_live_prod_baseline"][variant].loc[
                        (picks["V3.3_live_prod_baseline"][variant]["season"].astype(str).eq(value)
                         if column == "season" else
                         picks["V3.3_live_prod_baseline"][variant]["season"].astype(str).isin(DEV_SEASONS))
                        & (picks["V3.3_live_prod_baseline"][variant][column].astype(str).eq(value)
                           if column == "mcat" else True)
                    ]
                )
                rows.append({"arm": arm, "variant": variant, "scope": group_name, **metric,
                             "delta_pnl_u": round(float(metric["pnl_u"]) - float(ref_metric["pnl_u"]), 3),
                             "delta_roi_pct": round(float(metric["roi_pct"]) - float(ref_metric["roi_pct"]), 2),
                             "delta_dd_u": round(float(metric["max_dd_u"]) - float(ref_metric["max_dd_u"]), 3)})
    pd.DataFrame(rows).to_csv(METRICS_CSV, index=False, encoding="utf-8-sig")
    REPORT_JSON.write_text(json.dumps({"windows": windows, "metrics": rows}, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# Luna-4 全量 36 窗评估", "",
             "生产基线对照使用 `scripts/eval_benchmark.py` 的 RawOOFStore 回放、active.json 阈值/池/单场限选与实水 PnL 算法。",
             "新增候选采用单一 `L3c` 视角；加第 7 族臂将现役 L3c 六族与候选按等权族配方重放，替换臂以候选 raw 替代 L3c 的 `lgb_reg`。",
             "训练底表为 `big5_v32_live_t20_train_clean.parquet`，因为它的 `2025-26_2025-10` 截止训练和 42,508 行 cal key 与现役 RawOOFStore 完全吻合。V33 ModelSpec/train 默认 `dataset_filename` 为 `big5_v32_dataset.parquet`；该表同窗 cal tail 有 42,508 行但与现役仅重合 37,010 行（新表多 7,906、缺 5,498），不能与现役 raw 在同一校准行集内嫁接。按 V3.3 `skew_jitter_sigma=0.008` 对每个 seed 的训练前缀施加反对称抖动，使用 seed 42 / 2024。", "",
             "## Dev 三季全量及类别", "",
             "指标列为注数、PnL、ROI、最大回撤及相对 `V3.3_live_prod_baseline` 的 ΔPnL / ΔROI / ΔDD。", "",
             "| 候选臂 | 口径 | 范围 | 注数 | PnL (u) | ROI (%) | DD (u) | ΔPnL | ΔROI | ΔDD |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        if row["scope"] == "season:2026-27":
            continue
        lines.append(f"| {row['arm']} | {row['variant']} | {row['scope']} | {row['picks']} | {row['pnl_u']:+.3f} | {row['roi_pct']:+.2f} | {row['max_dd_u']:.3f} | {row['delta_pnl_u']:+.3f} | {row['delta_roi_pct']:+.2f} | {row['delta_dd_u']:+.3f} |")
    lines.extend(["", "## 2026-27 开放参考季", "",
                  "此季单独展示，不并入 Dev 三季胜负判断。", "",
                  "| 候选臂 | 口径 | 注数 | PnL (u) | ROI (%) | DD (u) | ΔPnL | ΔROI | ΔDD |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for row in rows:
        if row["scope"] == "season:2026-27":
            lines.append(f"| {row['arm']} | {row['variant']} | {row['picks']} | {row['pnl_u']:+.3f} | {row['roi_pct']:+.2f} | {row['max_dd_u']:.3f} | {row['delta_pnl_u']:+.3f} | {row['delta_roi_pct']:+.2f} | {row['delta_dd_u']:+.3f} |")
    lines.extend(["", f"逐项数据：`{METRICS_CSV.name}`；机器可读结果：`{REPORT_JSON.name}`。"])
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_all(window_ids: list[str] | None = None) -> list[dict[str, Any]]:
    """一次载入 Parquet，按窗口续跑并实时报告耗时与 ETA。"""
    _set_below_normal()
    baseline = RawOOFStore(BASE_RAW)
    out_store = RawOOFStore(OUT_RAW)
    frame, ko_ns, ready_ns, label_ok = _load_dataset()
    feature_cols, _ = get_feature_set("V3_3_LIVE_CLEAN")
    windows = sorted(window_ids if window_ids is not None else baseline.list_windows(BASE_ARM))
    if len(windows) != 36:
        raise ValueError(f"阶段 2 必须严格为 36 窗，基线实际提供 {len(windows)} 窗")
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    started = previous = time.perf_counter()
    results = []
    print(f"[0/{len(windows)}] 数据已读入；开始 36 窗原生树候选与 seed 42/2024 拟合", flush=True)
    for index, window in enumerate(windows, 1):
        complete = all(window in set(out_store.list_windows(arm)) for arm in ALL_ARMS)
        if complete:
            result = {"window_id": window, "resumed": True, "elapsed_sec": 0.0}
        else:
            result = _window_candidates(window, frame, ko_ns, ready_ns, label_ok, feature_cols,
                                        baseline, out_store)
            result["resumed"] = False
            CHECKPOINTS.joinpath(f"{window}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        results.append(result)
        now = time.perf_counter()
        elapsed = now - started
        eta = elapsed * (len(windows) - index) / max(index, 1)
        print(f"[{index}/{len(windows)}] {window} 完成，本步 {now-previous:.1f}s，累计 {elapsed:.1f}s，预计剩余 {eta:.1f}s，内存 {psutil.Process().memory_info().rss / 1024**2:.0f} MB", flush=True)
        previous = now
        gc.collect()
    if all(len(out_store.list_windows(arm)) == 36 for arm in ALL_ARMS):
        _metrics_report(out_store, windows)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Luna-4 分品类超参/模型族 36 窗 OOF")
    parser.add_argument("--window", help="只运行一个月窗，供阶段 1/单窗复核")
    args = parser.parse_args()
    if args.window:
        frame, ko_ns, ready_ns, label_ok = _load_dataset()
        feature_cols, _ = get_feature_set("V3_3_LIVE_CLEAN")
        report = _window_candidates(args.window, frame, ko_ns, ready_ns, label_ok, feature_cols,
                                    RawOOFStore(BASE_RAW), RawOOFStore(OUT_RAW))
        print(json.dumps(report, ensure_ascii=False), flush=True)
    else:
        run_all()


if __name__ == "__main__":
    main()


