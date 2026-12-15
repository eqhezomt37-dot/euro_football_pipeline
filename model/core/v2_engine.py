"""模型 v2 大样本低占用极速训练与打分引擎（v2.4 无损加速版）。

设计原则（效果第一、速度第二，绝不删减模型/特征/样本/视图/种子/历史）：
  1. 单进程运行 + 强制单线程 BLAS + 资源模式（eco / balanced / max）可控并发；
  2. float32 矩阵 + 闭式 Ridge + LBFGS LogReg + Nyström RBF 核 + 直方图 LGBM/XGB；
  3. 内存窗口缓存（ctx_cache）+ Nyström 核映射跨衰减复用 + 可选磁盘内容寻址缓存（CacheStore）跨实验共享节点；
  4. 单线程 CPU 族（lin_reg / cls_bin / cls_bt / krr_nys）按组线程池并发拟合，树族保持内部多线程顺序拟合，结果严格确定。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import threading
import time

for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

import warnings
from typing import Any, Mapping
from dataclasses import replace

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.linalg import solve as scipy_solve
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
from xgboost import XGBRegressor

from model.core.antisym import (
    add_dual_arr,
    add_view_group_columns,
    compute_time_weights,
    make_pair_diff,
    norm_wz,
    soft_tanh_clip,
)
from model.core.cache_store import CacheStore, compute_df_fingerprint, compute_runtime_env_fingerprint
from model.core.node_identity import (
    ExecutionContext, _hash_payload, array_content_sha256, build_family_fit_key,
    effective_seed_for_family, engine_code_fingerprint, frame_slice_identity,
)
from model.core.resource_scheduler import (
    GlobalResourceBudget, ScheduledTask, estimate_task_ram_mb, normalize_resource_mode,
    resolve_global_budget, run_scheduled_tasks, set_process_priority_windows,
)
from model.core.postprocess import apply_zpen
from model.core.feature_sets import get_feature_set
from model.configs import get_component_recipe
from model.core.raw_oof_store import compute_ref_scales_from_duals, combine_view_family_duals, combine_spec_component_scores

warnings.filterwarnings("ignore")

_LINEAR_FAMS: frozenset[str] = frozenset({"lin_reg", "cls_bin", "cls_bt", "krr_nys"})
_TREE_FAMS: frozenset[str] = frozenset({"lgb_reg", "xgb_reg", "lgb_cls"})
_NATIVE_TREE_LOCK = threading.RLock()


class _WeightedRidge:
    """保存闭式加权 Ridge 系数，接口与 sklearn Ridge 的 predict 保持一致。"""

    def __init__(self, coef: np.ndarray, intercept: float) -> None:
        self.coef_ = np.asarray(coef, dtype=np.float64)
        self.intercept_ = float(intercept)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X @ self.coef_ + self.intercept_).ravel()


def _weighted_ridge_models(X: np.ndarray, y: np.ndarray, sw: np.ndarray, alphas: tuple[float, ...]) -> list[_WeightedRidge]:
    """复用一次加权中心化的 Gram 矩阵，求解多个 Ridge 正则强度。"""
    x64, y64, w64 = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64), np.asarray(sw, dtype=np.float64)
    x_mean = np.average(x64, axis=0, weights=w64)
    y_mean = float(np.average(y64, weights=w64))
    xc, yc = x64 - x_mean, y64 - y_mean
    gram = (xc * w64[:, None]).T @ xc
    target = (xc * w64[:, None]).T @ yc
    models = []
    for alpha in alphas:
        system = gram.copy()
        system.flat[:: system.shape[0] + 1] += float(alpha)
        try:
            coef = scipy_solve(system, target, assume_a="pos", check_finite=False)
        except (np.linalg.LinAlgError, ValueError):
            coef = np.linalg.lstsq(system, target, rcond=None)[0]
        models.append(_WeightedRidge(coef, y_mean - float(x_mean @ coef)))
    return models


def resolve_resource_profile(
    resource_mode: str | None = None,
    n_jobs: int | None = None,
    group_workers: int | None = None,
    budget: GlobalResourceBudget | None = None,
) -> dict[str, Any]:
    """解析 Eco / Balanced / Max 三档资源配置（不改变任何模型配方与随机种子）。"""
    mode = normalize_resource_mode((resource_mode or os.environ.get("V2_RESOURCE_MODE", "balanced")).strip().lower())
    if budget is not None:
        budget_mode = normalize_resource_mode(budget.resource_mode)
        set_process_priority_windows(budget_mode != "max")
        return {"mode": budget_mode, "tree_n_jobs": budget.inner_threads,
                "group_workers": budget.outer_workers, "cpu_budget": budget.cpu_budget,
                "ram_budget_gb": budget.ram_budget_gb,
                "low_priority": budget_mode != "max"}
    cpu = os.cpu_count() or 4
    if mode == "eco":
        prof = {"mode": "eco", "tree_n_jobs": 2, "group_workers": 2, "low_priority": True}
    elif mode == "max":
        prof = {
            "mode": "max",
            "tree_n_jobs": max(2, cpu - 2),
            "group_workers": min(8, max(2, cpu // 2)),
            "low_priority": False,
        }
    else:
        prof = {
            "mode": "balanced",
            "tree_n_jobs": min(8, max(2, cpu // 2)),
            "group_workers": min(6, max(2, cpu // 2)),
            "low_priority": True,
        }
    if n_jobs is not None and int(n_jobs) >= 1:
        prof["tree_n_jobs"] = int(n_jobs)
    else:
        env_val = os.environ.get("V2_N_JOBS", "").strip()
        if env_val.isdigit() and int(env_val) >= 1:
            prof["tree_n_jobs"] = int(env_val)
    if group_workers is not None and int(group_workers) >= 1:
        prof["group_workers"] = int(group_workers)
    set_process_priority_windows(bool(prof["low_priority"]))
    return prof


VIEW_GROUPS: dict[str, tuple[str, bool]] = {
    "L6d": ("_grp6", True),
    "L6c": ("_grp6", False),
    "L3c": ("mcat", False),
    "L7d": ("_grp7", True),
    "Lfh": ("_grp_fh", True),
    "L1c": ("_grp1", False),
}

DEFAULT_FAMILY_WEIGHTS: dict[str, float] = {
    "lin_reg": 0.25,
    "cls_bin": 0.20,
    "lgb_reg": 0.20,
    "xgb_reg": 0.15,
    "lgb_cls": 0.20,
}


def _frame_identity_cols(df: pd.DataFrame, feature_cols: list[str], dom_dict: Mapping[str, list[str]] | None = None) -> list[str]:
    """用模型消费字段绑定上下文，保留列次序并包含分组、标签和轮次输入。"""
    cols = list(dict.fromkeys([*feature_cols, *(c for values in (dom_dict or {}).values() for c in values),
                               "pair_id", "mcat", "kind", "is_half", "is_star", "y_win", "y_unb", "y_push", "unit", "rel_round"]))
    return [col for col in cols if col in df.columns]


def _ctx_state(ctx: ExecutionContext | dict | None, df: pd.DataFrame, cols: list[str], roles: set[str]) -> dict | None:
    """兼容旧 dict；ExecutionContext 必须精确匹配消费切片与允许角色。"""
    if ctx is None:
        return None
    if isinstance(ctx, ExecutionContext):
        if ctx.role not in roles:
            raise ValueError(f"ExecutionContext 角色不适用于当前操作: {ctx.role}")
        identity = frame_slice_identity(df, cols, role=ctx.role)
        accepted = getattr(ctx, "_accepted_identities", {ctx.input_identity})
        if identity not in accepted:
            raise ValueError("ExecutionContext 角色或输入切片身份不匹配")
        if identity == ctx.input_identity:
            ctx.assert_matches(ctx.role, identity)
        return ctx.__dict__
    if not isinstance(ctx, dict):
        raise TypeError("ctx_cache 必须是 ExecutionContext、dict 或 None")
    return ctx


def _fit_bt_soft_logreg(
    X_s: np.ndarray,
    y_unit: np.ndarray,
    sw: np.ndarray,
    c_val: float,
) -> LogisticRegression | None:
    """复现 V1 Bradley-Terry 五级亚盘软标签最大似然逻辑回归，保留半赢/走盘/半输梯度。"""
    n = len(X_s)
    if n < 60:
        return None
    p_soft = np.clip(0.5 * (y_unit + 1.0), 0.0, 1.0)
    X_dup = np.vstack([X_s, X_s])
    y_dup = np.concatenate([np.ones(n, dtype=int), np.zeros(n, dtype=int)])
    w_dup = np.concatenate([sw * p_soft, sw * (1.0 - p_soft)])
    mask = w_dup > 1e-9
    if mask.sum() < 40:
        return None
    w_use = w_dup[mask]
    w_use = w_use * (n / float(np.sum(w_use)))
    return LogisticRegression(C=float(c_val), solver="lbfgs", max_iter=80).fit(
        X_dup[mask], y_dup[mask], sample_weight=w_use
    )


def _prepare_group_arrays(
    tr_g: pd.DataFrame,
    cols: list[str],
    use_tanh: bool,
    prep_cache: dict | None = None,
    cache_key: tuple | None = None,
) -> tuple[np.ndarray, np.ndarray, StandardScaler, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """构建或复用组级训练差分矩阵、标准化器与标签数组。"""
    cached = prep_cache.get(cache_key) if (prep_cache is not None and cache_key is not None) else None
    if cached is not None:
        return cached
    X_tr = make_pair_diff(tr_g, cols).astype(np.float32, copy=False)
    y_tr = tr_g["unit"].values.astype(np.float32)
    y_win = tr_g["y_win"].values.astype(int)
    y_unb = tr_g["y_unb"].values.astype(int)
    dec_mask = tr_g["y_push"].values == 0
    rel_rounds = tr_g["rel_round"].values
    sc = StandardScaler()
    X_s = sc.fit_transform(X_tr).astype(np.float32, copy=False)
    if use_tanh:
        X_s = soft_tanh_clip(X_s, scale=3.0).astype(np.float32, copy=False)
    res = (X_tr, X_s, sc, y_tr, y_win, y_unb, dec_mask, rel_rounds)
    if prep_cache is not None and cache_key is not None:
        prep_cache[cache_key] = res
    return res


def _get_or_fit_nystroem(
    X_s: np.ndarray,
    seed: int,
    nys_cache: dict | None = None,
    nys_key: tuple | None = None,
) -> tuple[Nystroem | None, np.ndarray | None]:
    """构建或复用 Nyström RBF 核映射（完全独立于 decay 与 ref_round，可跨衰减 100% 共享）。"""
    n_rows = len(X_s)
    n_comp = min(240, max(40, n_rows // 4))
    if n_rows < 80 or n_comp >= n_rows:
        return None, None
    if nys_cache is not None and nys_key is not None and nys_key in nys_cache:
        return nys_cache[nys_key]
    nys = Nystroem(
        kernel="rbf",
        gamma=0.15 / max(1, X_s.shape[1]),
        n_components=n_comp,
        random_state=seed,
    )
    X_nys = nys.fit_transform(X_s).astype(np.float32, copy=False)
    res = (nys, X_nys)
    if nys_cache is not None and nys_key is not None:
        nys_cache[nys_key] = res
    return res


def _add_dual_cached(values: np.ndarray, pair_map: tuple[bool, tuple[tuple[int, int], ...]]) -> np.ndarray:
    """使用预计算的恰好双行 pair 映射执行与 add_dual_arr 相同的逐对运算。"""
    values = np.asarray(values, dtype=float)
    fast, pairs = pair_map
    if fast:
        out = np.empty(len(values), dtype=float)
        half_diff = 0.5 * (values[0::2] - values[1::2])
        out[0::2], out[1::2] = half_diff, -half_diff
        return out
    out = values.copy()
    for first, second in pairs:
        pair_sum = values[first] + values[second]
        out[first] = values[first] - 0.5 * pair_sum
        out[second] = values[second] - 0.5 * pair_sum
    return out


def _fit_single_family(
    fam: str,
    X_tr: np.ndarray,
    X_s: np.ndarray,
    y_tr: np.ndarray,
    y_win: np.ndarray,
    y_unb: np.ndarray,
    dec_mask: np.ndarray,
    sw: np.ndarray,
    ratio: float,
    seed: int,
    tree_n_jobs: int,
    nys_cache: dict | None = None,
    nys_key: tuple | None = None,
    tree_cache: dict | None = None,
    tree_key: tuple | None = None,
    tree_backend: str = "sklearn",
) -> dict[str, Any]:
    """拟合单个模型族，返回该族的可序列化模型对象字典。"""
    n_rows = len(X_tr)
    if fam == "lin_reg":
        ridge_lo, ridge_hi = _weighted_ridge_models(
            X_s, y_tr, sw, (800.0 * ratio, 2500.0 * ratio)
        )
        return {
            "ridge_lo": ridge_lo,
            "ridge_hi": ridge_hi,
        }
    if fam == "cls_bin":
        if dec_mask.sum() >= 60 and len(np.unique(y_win[dec_mask])) == 2:
            m = LogisticRegression(C=0.015 / ratio, solver="lbfgs", max_iter=80).fit(
                X_s[dec_mask], y_win[dec_mask], sample_weight=sw[dec_mask]
            )
        else:
            m = None
        return {"logreg": m}
    if fam == "cls_bt":
        bt = _fit_bt_soft_logreg(X_s, y_tr, sw, 0.012 / ratio)
        unb = (
            LogisticRegression(C=0.012 / ratio, solver="lbfgs", max_iter=80).fit(X_s, y_unb, sample_weight=sw)
            if (n_rows >= 60 and len(np.unique(y_unb)) == 2)
            else None
        )
        return {"logreg_bt": bt, "logreg_unb": unb}
    if fam == "krr_nys":
        nys, X_nys = _get_or_fit_nystroem(X_s, seed=seed, nys_cache=nys_cache, nys_key=nys_key)
        if nys is not None and X_nys is not None:
            nr = _weighted_ridge_models(X_nys, y_tr, sw, (120.0 * ratio,))[0]
            return {"nys": nys, "nys_ridge": nr}
        return {"nys": None, "nys_ridge": None}
    min_ch = max(45, n_rows // 45)
    if fam == "lgb_reg":
        native_data = tree_cache.get((tree_key, fam)) if tree_cache is not None and tree_key is not None else None
        if native_data is None and tree_backend == "native":
            native_data = lgb.Dataset(X_tr, label=y_tr, weight=sw, free_raw_data=False)
            native_data.construct()
        if native_data is not None:
            with _NATIVE_TREE_LOCK:
                native_data.set_label(y_tr)
                native_data.set_weight(sw)
                model = lgb.train({
                    "objective": "regression", "metric": "None", "verbosity": -1,
                    "num_leaves": 7, "max_depth": 3, "learning_rate": 0.04,
                    "min_child_samples": min_ch, "feature_fraction": 0.65,
                    "bagging_fraction": 0.75, "bagging_freq": 1,
                    "lambda_l1": 4.0, "lambda_l2": 25.0,
                    "seed": seed, "num_threads": tree_n_jobs,
                }, native_data, num_boost_round=100)
            return {"lgb_reg": model}
        m = lgb.LGBMRegressor(
            n_estimators=100, learning_rate=0.04, num_leaves=7, max_depth=3,
            min_child_samples=min_ch, subsample=0.75, subsample_freq=1, colsample_bytree=0.65,
            reg_alpha=4.0, reg_lambda=25.0, random_state=seed, verbose=-1, n_jobs=tree_n_jobs,
        ).fit(X_tr, y_tr, sample_weight=sw)
        return {"lgb_reg": m}
    if fam == "xgb_reg":
        native_data = tree_cache.get((tree_key, fam)) if tree_cache is not None and tree_key is not None else None
        if native_data is None and tree_backend == "native":
            native_data = xgb.DMatrix(X_tr, label=y_tr, weight=sw)
        if native_data is not None:
            with _NATIVE_TREE_LOCK:
                native_data.set_label(y_tr)
                native_data.set_weight(sw)
                model = xgb.train({
                    "objective": "reg:squarederror", "tree_method": "hist",
                    "max_depth": 3, "min_child_weight": max(35, n_rows // 45),
                    "learning_rate": 0.04, "subsample": 0.75, "colsample_bytree": 0.65,
                    "reg_alpha": 4.0, "reg_lambda": 25.0, "seed": seed,
                    "verbosity": 0, "nthread": tree_n_jobs,
                }, native_data, num_boost_round=90)
            return {"xgb_reg": model}
        m = XGBRegressor(
            tree_method="hist", n_estimators=90, learning_rate=0.04, max_depth=3,
            min_child_weight=max(35, n_rows // 45), subsample=0.75, colsample_bytree=0.65,
            reg_alpha=4.0, reg_lambda=25.0, random_state=seed, verbosity=0, n_jobs=tree_n_jobs,
        ).fit(X_tr, y_tr, sample_weight=sw)
        return {"xgb_reg": m}
    if fam == "lgb_cls":
        if dec_mask.sum() >= 80 and len(np.unique(y_win[dec_mask])) == 2:
            native_data = tree_cache.get((tree_key, fam)) if tree_cache is not None and tree_key is not None else None
            if native_data is None and tree_backend == "native":
                native_data = lgb.Dataset(X_tr[dec_mask], label=y_win[dec_mask], weight=sw[dec_mask], free_raw_data=False)
                native_data.construct()
            if native_data is not None:
                y_cls = y_win[dec_mask]
                sw_cls = sw[dec_mask]
                with _NATIVE_TREE_LOCK:
                    native_data.set_label(y_cls)
                    native_data.set_weight(sw_cls)
                    model = lgb.train({
                        "objective": "binary", "metric": "None", "verbosity": -1,
                        "num_leaves": 7, "max_depth": 3, "learning_rate": 0.04,
                        "min_child_samples": max(40, int(dec_mask.sum()) // 45),
                        "feature_fraction": 0.65, "bagging_fraction": 0.75,
                        "bagging_freq": 1, "lambda_l1": 4.0, "lambda_l2": 25.0,
                        "seed": seed, "num_threads": tree_n_jobs,
                    }, native_data, num_boost_round=100)
                return {"lgb_cls": model}
            m = lgb.LGBMClassifier(
                n_estimators=100, learning_rate=0.04, num_leaves=7, max_depth=3,
                min_child_samples=max(40, int(dec_mask.sum()) // 45), subsample=0.75, subsample_freq=1,
                colsample_bytree=0.65, reg_alpha=4.0, reg_lambda=25.0, random_state=seed, verbose=-1, n_jobs=tree_n_jobs,
            ).fit(X_tr[dec_mask], y_win[dec_mask], sample_weight=sw[dec_mask])
        else:
            m = None
        return {"lgb_cls": m}
    raise ValueError(f"未知模型族: {fam}")


def _predict_group_fast(
    bundle: dict,
    va_g: pd.DataFrame,
    va_cache: dict | None = None,
    va_key: tuple | None = None,
) -> dict[str, np.ndarray]:
    cols = bundle["cols"]
    X_cache_key = ("X_va", va_key) if va_key is not None else None
    X_va = va_cache.get(X_cache_key) if (va_cache is not None and X_cache_key is not None) else None
    if X_va is None:
        X_va = make_pair_diff(va_g, cols).astype(np.float32, copy=False)
        if va_cache is not None and va_key is not None:
            va_cache[X_cache_key] = X_va
    scaler_key = ("X_s", va_key, id(bundle["scaler"]), bool(bundle["use_tanh"])) if va_key is not None else None
    X_s = va_cache.get(scaler_key) if (va_cache is not None and scaler_key is not None) else None
    if X_s is None:
        X_s = bundle["scaler"].transform(X_va).astype(np.float32, copy=False)
        if bundle["use_tanh"]:
            X_s = soft_tanh_clip(X_s, scale=3.0).astype(np.float32, copy=False)
        if va_cache is not None and scaler_key is not None:
            va_cache[scaler_key] = X_s

    fams = set(bundle["fams"])
    out: dict[str, np.ndarray] = {}
    if "lin_reg" in fams:
        out["lin_reg"] = 0.5 * (bundle["ridge_lo"].predict(X_s) + bundle["ridge_hi"].predict(X_s))
    if "cls_bin" in fams:
        out["cls_bin"] = (
            bundle["logreg"].decision_function(X_s)
            if bundle.get("logreg") is not None
            else np.zeros(len(va_g), dtype=float)
        )
    if "cls_bt" in fams:
        bt_s = bundle["logreg_bt"].decision_function(X_s) if bundle.get("logreg_bt") is not None else np.zeros(len(va_g), dtype=float)
        unb_s = bundle["logreg_unb"].decision_function(X_s) if bundle.get("logreg_unb") is not None else np.zeros(len(va_g), dtype=float)
        out["cls_bt"] = 0.5 * (bt_s + unb_s)
    if "krr_nys" in fams:
        if bundle.get("nys") is not None and bundle.get("nys_ridge") is not None:
            nys_key = ("X_nys", va_key, id(bundle["nys"])) if va_key is not None else None
            X_nys_va = va_cache.get(nys_key) if (va_cache is not None and nys_key is not None) else None
            if X_nys_va is None:
                X_nys_va = bundle["nys"].transform(X_s).astype(np.float32, copy=False)
                if va_cache is not None and nys_key is not None:
                    va_cache[nys_key] = X_nys_va
            out["krr_nys"] = bundle["nys_ridge"].predict(X_nys_va)
        else:
            out["krr_nys"] = np.zeros(len(va_g), dtype=float)
    if "lgb_reg" in fams:
        out["lgb_reg"] = bundle["lgb_reg"].predict(X_va)
    if "xgb_reg" in fams:
        model = bundle["xgb_reg"]
        out["xgb_reg"] = model.predict(xgb.DMatrix(X_va)) if isinstance(model, xgb.Booster) else model.predict(X_va)
    if "lgb_cls" in fams:
        if bundle.get("lgb_cls") is not None:
            model = bundle["lgb_cls"]
            probs = model.predict(X_va) if isinstance(model, lgb.Booster) else model.predict_proba(X_va)[:, 1]
            p = np.clip(probs, 1e-4, 1.0 - 1e-4)
            out["lgb_cls"] = logit(p)
        else:
            out["lgb_cls"] = np.zeros(len(va_g), dtype=float)
    return out


def _predict_view_family_duals(
    v2_bundle: Mapping[str, Any],
    va_df: pd.DataFrame,
    ctx_cache: ExecutionContext | dict | None = None,
) -> tuple[pd.DataFrame, dict[tuple[str, str], np.ndarray]]:
    """返回各视角/模型族未经标准化的原始对偶分数，供标尺拟合和正式打分共用。"""
    # 全验证帧统一拒绝一个 pair_id 对应三行以上，避免冷启动分组跳过时漏过坏配对。
    if "pair_id" in va_df.columns:
        repeated = va_df["pair_id"].value_counts(dropna=True)
        repeated = repeated[repeated > 2]
        if not repeated.empty:
            pid = repeated.index[0]
            raise ValueError(f"pair_id {pid!r} 出现 {int(repeated.iloc[0])} 行，最多允许 2 行")
    model_cols = list(dict.fromkeys(col for group in [*v2_bundle["view_models"].values(), *v2_bundle["fallback_models"].values()]
                                    for gb in group.values() for col in gb["cols"]))
    ctx_cols = list(dict.fromkeys([*model_cols, *(c for c in ("match_id", "pair_id", "side_tag", "mcat", "kind", "is_half", "is_star", "market_key", "market", "target_team") if c in va_df.columns)]))
    state = _ctx_state(ctx_cache, va_df, ctx_cols, {"valid", "cal_tail"})
    if state is not None:
        if not isinstance(state.get("va"), pd.DataFrame):
            state["va"] = add_view_group_columns(va_df).reset_index(drop=True)
        va = state["va"]
        va_groups_map = state.setdefault("va_groups", {})
        va_prep_cache = state.setdefault("va_prep", {})
        if "dual_pairs" not in state:
            pair_ids = va["pair_id"].to_numpy()
            fast_pairs = (
                len(va) >= 2 and len(va) % 2 == 0
                and pd.notna(pair_ids).all()
                and np.all(pair_ids[0::2] == pair_ids[1::2])
                and len(pd.unique(pair_ids[0::2])) == len(pair_ids) // 2
            )
            # 快路径要求每个 pair_id 恰好占据唯一相邻行对；重复 ID 交由分组路径处理。
            pairs = (tuple((i, i + 1) for i in range(0, len(va), 2)) if fast_pairs else
                     tuple((int(indices[0]), int(indices[1]))
                           for indices in va.groupby("pair_id", sort=False).indices.values() if len(indices) == 2))
            state["dual_pairs"] = (bool(fast_pairs), pairs)
        dual_pairs = state["dual_pairs"]
    else:
        va = add_view_group_columns(va_df).reset_index(drop=True)
        va_groups_map = {}
        va_prep_cache = None
        dual_pairs = None

    fw = v2_bundle["family_weights"]
    enabled_fams = set(fw.keys())
    view_models = v2_bundle["view_models"]
    fallback_models = v2_bundle["fallback_models"]
    duals: dict[tuple[str, str], np.ndarray] = {}

    for vtag in v2_bundle["views"]:
        grp_col, _ = VIEW_GROUPS[vtag]
        if grp_col not in va_groups_map:
            va_groups_map[grp_col] = list(va.groupby(grp_col, sort=False))
        models_v = view_models[vtag]
        fb_v = fallback_models[vtag]
        raw: dict[str, np.ndarray] = {f: np.zeros(len(va), dtype=float) for f in enabled_fams}

        for gname, va_g in va_groups_map[grp_col]:
            gb = models_v.get(gname)
            if gb is None:
                mc = str(va_g["mcat"].iloc[0])
                gb = fb_v.get(mc)
            if gb is None:
                # 训练集尚未出现该市场类别（例如冷启动首季未覆盖牌数盘）时，安全输出中性 0 分。
                continue
            pair_index = tuple(int(i) for i in va_g.index)
            vkey = (pair_index, tuple(gb["cols"]), id(gb["scaler"]), bool(gb["use_tanh"])) if va_prep_cache is not None else None
            pred = _predict_group_fast(gb, va_g, va_cache=va_prep_cache, va_key=vkey)
            loc = va_g.index.values
            for fam, arr in pred.items():
                raw[fam][loc] = arr

        # 固定尺度必须基于模型原始输出；此处只做双边对偶去噪，不执行批次标准化。
        for fam in fw:
            duals[(vtag, fam)] = _add_dual_cached(raw[fam], dual_pairs) if dual_pairs is not None else add_dual_arr(va, raw[fam])
    return va, duals


def _ref_scale_split(tr_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, float]:
    """按轮次留出校准尾段，并剔除尾段时间点前尚未完赛成熟的 head 样本。"""
    rounds = np.sort(tr_df["rel_round"].dropna().unique())
    cut = rounds[max(0, int(len(rounds) * 0.8) - 1)]
    head, tail = tr_df[tr_df["rel_round"] <= cut], tr_df[tr_df["rel_round"] > cut]
    if "kickoff_utc" in tr_df:
        head_kickoffs = pd.to_datetime(head["kickoff_utc"], utc=True, errors="coerce")
        tail_kickoffs = pd.to_datetime(tail["kickoff_utc"], utc=True, errors="coerce")
        if tail_kickoffs.notna().any():
            tail_times = pd.DataFrame({"kickoff": tail_kickoffs})
            if "decision_as_of_utc" in tail:
                tail_times["decision"] = pd.to_datetime(tail["decision_as_of_utc"], utc=True, errors="coerce")
            tail_earliest = tail_times.min(axis=1).min()
            if pd.notna(tail_earliest):
                # 统一成熟时间下限：max(kickoff + 150m, available_at, actual_end_at, label_available_at)
                head_ready = head_kickoffs + pd.Timedelta(minutes=150)
                for col in ("available_at", "actual_end_at", "label_available_at"):
                    if col in head.columns:
                        parsed = pd.to_datetime(head[col], utc=True, errors="coerce")
                        head_ready = head_ready.where(parsed.isna() | (parsed <= head_ready), parsed)
                head = head.loc[head_kickoffs.notna() & (head_ready <= tail_earliest)]
    return head, tail, rounds, cut


def fit_v2_bundle(
    tr_df: pd.DataFrame,
    feature_cols: list[str],
    dom_dict: Mapping[str, list[str]] | None = None,
    views: tuple[str, ...] = ("L6d", "L3c", "L6c"),
    family_weights: Mapping[str, float] | None = None,
    ref_round: float | None = None,
    decay: float = 0.988,
    si_pow: float = 0.50,
    use_tanh: bool = True,
    zpen_gamma: float = 0.30,
    mkt_zcal: bool = False,
    seed: int = 42,
    n_jobs: int | None = None,
    resource_mode: str | None = None,
    group_workers: int | None = None,
    ctx_cache: ExecutionContext | dict | None = None,
    disk_cache: CacheStore | None = None,
    data_fp: Mapping[str, Any] | None = None,
    cutoff_round: float | None = None,
    include_fallback: bool = False,
    needed_groups: Mapping[str, set[Any]] | None = None,
    fit_ref_scales: bool = False,
    budget: GlobalResourceBudget | None = None,
    tree_backend: str = "sklearn",
    matrix_cache: bool = True,
    native_bin_cache: bool = False,
    return_cal_artifacts: bool = False,
    cal_ctx_cache: ExecutionContext | dict | None = None,
    category_decay: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """训练完整 V2 多视角模型包，支持内存/磁盘复用与单线程族组级并发。"""
    if tree_backend not in {"sklearn", "native"}:
        raise ValueError("tree_backend 仅允许 'sklearn' 或 'native'")
    prof = resolve_resource_profile(resource_mode=resource_mode, n_jobs=n_jobs, group_workers=group_workers, budget=budget)
    tree_jobs = int(prof["tree_n_jobs"])
    group_workers = int(prof["group_workers"])

    ctx_cols = _frame_identity_cols(tr_df, feature_cols, dom_dict)
    state = _ctx_state(ctx_cache, tr_df, ctx_cols, {"main_train", "cal_head"})
    if state is not None:
        if not isinstance(state.get("tr"), pd.DataFrame):
            state["tr"] = add_view_group_columns(tr_df).reset_index(drop=True)
        tr = state["tr"]
        tr_groups_map = state.setdefault("tr_groups", {})
        tr_subset_cache = state.setdefault("tr_subsets", {})
        tr_prep_cache = state.setdefault("tr_prep", {}) if matrix_cache else {}
        nys_cache = state.setdefault("nys_cache", {})
        fit_cache = state.setdefault("fit_cache", {})
        if "tr_fp" not in state and data_fp is None and disk_cache is not None and disk_cache.enabled:
            state["tr_fp"] = compute_df_fingerprint(tr)
        eff_fp = data_fp if data_fp is not None else state.get("tr_fp")
    else:
        tr = add_view_group_columns(tr_df).reset_index(drop=True)
        tr_groups_map = {}
        tr_subset_cache = {}
        tr_prep_cache = {}
        nys_cache = {}
        fit_cache = {}
        eff_fp = data_fp if data_fp is not None else (compute_df_fingerprint(tr) if (disk_cache is not None and disk_cache.enabled) else None)

    fw = dict(family_weights) if family_weights is not None else dict(DEFAULT_FAMILY_WEIGHTS)
    enabled_fams = set(fw.keys())
    if ref_round is None:
        ref_round = float(tr["rel_round"].max()) + 1.0
    eff_cutoff = float(cutoff_round) if cutoff_round is not None else float(ref_round)

    # 先按唯一组键收集需要准备的矩阵，再并发跑单线程线性/核族，树族保持内部多线程顺序跑
    linear_fams = sorted(enabled_fams & _LINEAR_FAMS)
    tree_fams = sorted(enabled_fams & _TREE_FAMS)

    view_models: dict[str, dict[str, dict]] = {}
    fallback_models: dict[str, dict[str, dict]] = {}

    # 收集所有需要的唯一 (grp_col, eff_key, tr_use, cols)
    unique_tasks: dict[tuple, tuple[pd.DataFrame, list[str]]] = {}
    view_group_specs: dict[str, list[tuple[Any, tuple]]] = {}
    fallback_specs: dict[str, list[tuple[str, tuple]]] = {}

    for vtag in views:
        grp_col, use_dom = VIEW_GROUPS[vtag]
        if grp_col not in tr_groups_map:
            tr_groups_map[grp_col] = list(tr.groupby(grp_col, sort=False))
        specs: list[tuple[Any, tuple]] = []
        seen_gnames: set[Any] = set()
        for gname, tr_g in tr_groups_map[grp_col]:
            seen_gnames.add(gname)
            mc = tr_g["mcat"].iloc[0]
            use_full_mc = len(tr_g) < 80
            if use_full_mc:
                # 小分组回退到同盘口类别全集；跨 decay 复用这份筛选结果，避免重复切片复制。
                subset_key = (str(mc),)
                if subset_key not in tr_subset_cache:
                    tr_subset_cache[subset_key] = tr[tr["mcat"] == mc]
                tr_use = tr_subset_cache[subset_key]
            else:
                tr_use = tr_g
            cols = list(dom_dict[mc] if (use_dom and dom_dict and mc in dom_dict) else feature_cols)
            # 视角仅是消费者别名；只有完全相同的原始行序与有序列才能共用预处理矩阵。
            row_key = tuple(int(i) for i in tr_use.index) if matrix_cache else (vtag, gname, "main")
            ckey = (row_key, tuple(cols), bool(use_tanh))
            if ckey not in unique_tasks:
                unique_tasks[ckey] = (tr_use, cols)
            specs.append((gname, ckey))
        view_group_specs[vtag] = specs

        # 仅当显式要求全量回退（部署打包）或验证集确实存在未见组时，才加入回退 mcat 训练
        need_fb_mcs: set[str] = set()
        if include_fallback:
            need_fb_mcs = {str(mc) for mc in tr["mcat"].unique()}
        elif needed_groups is not None and vtag in needed_groups:
            for g_va, mc_va in needed_groups[vtag]:
                if g_va not in seen_gnames:
                    need_fb_mcs.add(str(mc_va))
        fb_list: list[tuple[str, tuple]] = []
        for mc_s in sorted(need_fb_mcs):
            subset_key = (mc_s,)
            if subset_key not in tr_subset_cache:
                tr_subset_cache[subset_key] = tr[tr["mcat"] == mc_s]
            if len(tr_subset_cache[subset_key]) == 0:
                # 训练窗口内尚未出现该市场类别时跳过空回退，推理阶段自然输出中性 0 分。
                continue
            cols = list(dom_dict[mc_s] if (use_dom and dom_dict and mc_s in dom_dict) else feature_cols)
            row_key = tuple(int(i) for i in tr_subset_cache[subset_key].index) if matrix_cache else (vtag, mc_s, "fallback")
            ckey_fb = (row_key, tuple(cols), bool(use_tanh))
            if ckey_fb not in unique_tasks:
                unique_tasks[ckey_fb] = (tr_subset_cache[subset_key], cols)
            fb_list.append((mc_s, ckey_fb))
        fallback_specs[vtag] = fb_list

    # 2. 按唯一组逐个准备矩阵、拟合全部模型族并释放；避免所有组矩阵同时驻留。
    node_results: dict[tuple[tuple, str], dict[str, Any]] = {}
    node_keys: dict[tuple[tuple, str], str] = {}
    cache_hits = nodes_fitted = 0
    family_timings: dict[str, float] = {**{fam: 0.0 for fam in enabled_fams}, "fit_ref_scales": 0.0}
    scaler_cache: dict[tuple, StandardScaler] = state.setdefault("scalers", {}) if state is not None and matrix_cache else {}
    use_disk_cache = bool(disk_cache is not None and disk_cache.enabled)
    # 仅在跨调用可复用（启用磁盘缓存或传入持久化 ctx_cache 且开启 matrix_cache）时计算大矩阵内容哈希。
    use_fit_cache = bool(use_disk_cache or (matrix_cache and state is not None))
    runtime_hash = compute_runtime_env_fingerprint() if use_fit_cache else ""
    code_hash = engine_code_fingerprint() if use_fit_cache else ""
    tree_cache = state.setdefault("tree_data", {}) if state is not None and tree_backend == "native" and native_bin_cache else None
    group_arr_hashes: dict[tuple, dict[str, Any]] = {}

    def _calc_sw(ckey: tuple, rel_rounds: np.ndarray) -> np.ndarray:
        if not category_decay:
            return compute_time_weights(rel_rounds, ref_round=ref_round, decay=decay).astype(np.float32)
        tr_u = unique_tasks[ckey][0]
        mcats = tr_u["mcat"].astype(str).to_numpy()
        dec_arr = np.fromiter((float(category_decay.get(m, decay)) for m in mcats), dtype=float, count=len(mcats))
        age = np.maximum(1.0, float(ref_round) - np.asarray(rel_rounds, dtype=float))
        sw_arr = np.power(dec_arr, age - 1.0)
        return (sw_arr / float(np.mean(sw_arr))).astype(np.float32)

    def _family_key(ckey: tuple, fam: str) -> str:
        # 同一组内 6 个模型族共享训练矩阵与标签，数组级 SHA-256 仅计算一次，与 build_family_fit_key 字节等价。
        base_hash = group_arr_hashes.get(ckey)
        if base_hash is None:
            X_tr, X_s, _, y_tr, y_win, y_unb, dec_mask, rel_rounds = tr_prep_cache[ckey]
            sw = _calc_sw(ckey, rel_rounds)
            ratio = max(0.45, (float(len(X_tr)) / 2000.0) ** si_pow) if si_pow > 0 else 1.0
            base_hash = {
                "X_tr": array_content_sha256(X_tr),
                "X_s": array_content_sha256(X_s),
                "labels": {k: (array_content_sha256(v) if v is not None else None) for k, v in
                           (("y_tr", y_tr), ("y_win", y_win), ("y_unb", y_unb), ("dec_mask", dec_mask), ("sw", sw))},
                "ratio": ratio,
            }
            group_arr_hashes[ckey] = base_hash
        return _hash_payload({
            **base_hash,
            "fam": fam,
            "effective_seed": effective_seed_for_family(fam, seed),
            "backend": tree_backend,
            "hyperparams": {"decay": float(decay), "si_pow": float(si_pow), "tree_n_jobs": tree_jobs if fam in _TREE_FAMS else 1},
            "code_hash": code_hash,
            "runtime_hash": runtime_hash,
        })

    def _cache_hit(ckey: tuple, fam: str) -> dict | None:
        nonlocal cache_hits
        if not use_fit_cache:
            return None
        key = _family_key(ckey, fam)
        node_keys[(ckey, fam)] = key
        if matrix_cache and key in fit_cache:
            cache_hits += 1
            return fit_cache[key]
        if use_disk_cache:
            hit = disk_cache.get("v2_fam_v2", {"fit_key": key})
            if hit is not None:
                if matrix_cache:
                    fit_cache[key] = hit
                cache_hits += 1
                return hit
        return None

    def _run_family(ckey: tuple, fam: str, dk_payload: dict | None) -> tuple[tuple, str, dict[str, Any], float]:
        nonlocal nodes_fitted
        X_tr, X_s, _, y_tr, y_win, y_unb, dec_mask, rel_rounds = tr_prep_cache[ckey]
        sw = _calc_sw(ckey, rel_rounds)
        ratio = max(0.45, (float(len(X_tr)) / 2000.0) ** si_pow) if si_pow > 0 else 1.0
        started = time.monotonic()
        def compute():
            nonlocal nodes_fitted
            nodes_fitted += 1
            return _fit_single_family(
                fam, X_tr, X_s, y_tr, y_win, y_unb, dec_mask, sw, ratio, seed,
                tree_jobs if fam in _TREE_FAMS else 1,
                nys_cache=nys_cache, nys_key=(ckey, seed),
                tree_cache=tree_cache, tree_key=ckey, tree_backend=tree_backend,
            )
        res = (disk_cache.get_or_compute("v2_fam_v2", dk_payload, compute)
               if dk_payload is not None and disk_cache is not None and disk_cache.enabled else compute())
        return ckey, fam, res, time.monotonic() - started

    for ckey, (tr_use, cols) in unique_tasks.items():
        _prepare_group_arrays(tr_use, cols, use_tanh=use_tanh, prep_cache=tr_prep_cache, cache_key=ckey)
        # 同上下文跨组件复用轻量 StandardScaler 对象，但不保留大训练矩阵。
        if ckey not in scaler_cache:
            scaler_cache[ckey] = tr_prep_cache[ckey][2]
        if tree_cache is not None:
            X_tr, _, _, _, _, _, dec_mask, _ = tr_prep_cache[ckey]
            for fam in tree_fams:
                cache_key = (ckey, fam)
                if cache_key not in tree_cache:
                    if fam == "lgb_reg":
                        dataset = lgb.Dataset(X_tr, free_raw_data=False)
                        dataset.construct()
                    elif fam == "lgb_cls":
                        dataset = lgb.Dataset(X_tr[dec_mask], free_raw_data=False)
                        dataset.construct()
                    else:
                        dataset = xgb.DMatrix(X_tr)
                    tree_cache[cache_key] = dataset
        pending = []
        for fam in (*linear_fams, *tree_fams):
            hit = _cache_hit(ckey, fam)
            if hit is not None:
                node_results[(ckey, fam)] = hit
            else:
                payload = {"fit_key": node_keys[(ckey, fam)]} if use_disk_cache else None
                pending.append((fam, payload))
        # Nyström 建图仅在当前组需要时执行，避免映射矩阵跨越其他组常驻。
        if any(fam == "krr_nys" for fam, _ in pending):
            _get_or_fit_nystroem(tr_prep_cache[ckey][1], seed=seed, nys_cache=nys_cache, nys_key=(ckey, seed))
        linear_pending = [(fam, payload) for fam, payload in pending if fam in linear_fams]
        if group_workers > 1 and len(linear_pending) > 1:
            with ThreadPoolExecutor(max_workers=min(group_workers, len(linear_pending))) as pool:
                fitted = list(pool.map(lambda item: _run_family(ckey, item[0], item[1]), linear_pending))
        else:
            fitted = [_run_family(ckey, fam, payload) for fam, payload in linear_pending]
        tree_pending = [(fam, payload) for fam, payload in pending if fam in tree_fams]
        if budget is not None and len(tree_pending) > 1:
            X_tr = tr_prep_cache[ckey][0]
            tasks = [ScheduledTask(
                fn=lambda fam=fam, payload=payload: _run_family(ckey, fam, payload),
                cpu_tokens=tree_jobs,
                ram_mb=estimate_task_ram_mb(len(X_tr), X_tr.shape[1], fam),
                name=f"{fam}:{len(node_results)}",
            ) for fam, payload in tree_pending]
            fitted.extend(entry["result"] for entry in run_scheduled_tasks(tasks, budget))
        else:
            fitted.extend(_run_family(ckey, fam, payload) for fam, payload in tree_pending)
        for _, fam, res, elapsed in fitted:
            node_results[(ckey, fam)] = res
            family_timings[fam] += elapsed
            if use_fit_cache and matrix_cache:
                fit_cache[node_keys[(ckey, fam)]] = res
        # 释放拟合输入与 Nyström 矩阵；调用方显式启用 native_bin_cache 时保留 tree_data 跨调用复用。
        tr_prep_cache.pop(ckey, None)
        group_arr_hashes.pop(ckey, None)
        nys_cache.pop((ckey, seed), None)

    # 3. 组装各视角模型字典（以及按需训练的回退模型）
    fams_sorted = sorted(enabled_fams)
    for vtag in views:
        models_v: dict[Any, dict] = {}
        for gname, ckey in view_group_specs[vtag]:
            sc = scaler_cache[ckey]
            _, cols = unique_tasks[ckey]
            gb: dict[str, Any] = {"cols": cols, "scaler": sc, "use_tanh": use_tanh, "fams": fams_sorted}
            for fam in fams_sorted:
                gb.update(node_results[(ckey, fam)])
            models_v[gname] = gb
        view_models[vtag] = models_v

        fb_v: dict[str, dict] = {}
        for mc_s, ckey_fb in fallback_specs[vtag]:
            sc = scaler_cache[ckey_fb]
            _, cols = unique_tasks[ckey_fb]
            gb_fb: dict[str, Any] = {"cols": cols, "scaler": sc, "use_tanh": use_tanh, "fams": fams_sorted}
            for fam in fams_sorted:
                gb_fb.update(node_results[(ckey_fb, fam)])
            fb_v[mc_s] = gb_fb
        fallback_models[vtag] = fb_v

    result = {
        "views": tuple(views),
        "family_weights": fw,
        "decay": float(decay),
        "zpen_gamma": float(zpen_gamma),
        "mkt_zcal": bool(mkt_zcal),
        "view_models": view_models,
        "fallback_models": fallback_models,
    }
    result["_exec_stats"] = {
        "nodes_total": sum(len(specs) for specs in view_group_specs.values()) * len(enabled_fams)
                        + sum(len(specs) for specs in fallback_specs.values()) * len(enabled_fams),
        "nodes_unique": len(set(node_keys.values())), "nodes_fitted": nodes_fitted,
        "cache_hits": cache_hits, "tree_backend": tree_backend,
    }
    result["meta"] = {"family_timings_sec": family_timings}
    result["train_max_rel_round"] = float(tr["rel_round"].max()) if len(tr) else None
    result["train_max_kickoff_utc"] = str(tr["kickoff_utc"].max()) if "kickoff_utc" in tr and len(tr) else None

    # 校准用原始输入切片即可；清除主训练组帧和缓存，避免与 80% head 矩阵重叠。
    tr_groups_map.clear()
    tr_subset_cache.clear()
    tr_prep_cache.clear()
    nys_cache.clear()
    if state is not None:
        for cache_name in ("tr", "tr_groups", "tr_subsets", "tr_prep", "nys_cache"):
            state.pop(cache_name, None)
    del tr, unique_tasks, view_group_specs, fallback_specs, node_results, scaler_cache

    if fit_ref_scales and len(tr_df) >= 20 and tr_df["rel_round"].nunique() >= 2:
        ref_started = time.monotonic()
        # 以末尾轮次作时间留出：先拟合较早数据，再仅用留出段估计固定尺度。
        head, tail, rounds, cut = _ref_scale_split(tr_df)
        if len(head) >= 20 and len(tail) >= 2:
            tail_groups = add_view_group_columns(tail).reset_index(drop=True)
            needed_cal_groups: dict[str, set[Any]] = {}
            head_groups = add_view_group_columns(head)
            for vtag in views:
                grp_col, _ = VIEW_GROUPS[vtag]
                seen = set(head_groups[grp_col].dropna().unique())
                needed_cal_groups[vtag] = {
                    (gname, str(group["mcat"].iloc[0]))
                    for gname, group in tail_groups.groupby(grp_col, sort=False)
                    if gname not in seen
                }
            cal_state = _ctx_state(cal_ctx_cache, head, ctx_cols, {"cal_head"})
            if cal_state is None:
                cal_state = {"fit_cache": {}}
                cal_ctx_cache = ExecutionContext("cal_head", frame_slice_identity(head, ctx_cols, role="cal_head"), **{
                    key: value for key, value in cal_state.items() if key in ExecutionContext.__dataclass_fields__
                })
            cal_state["fit_cache"] = fit_cache
            calibrator = fit_v2_bundle(
                head, feature_cols, dom_dict, views, fw, ref_round=float(head["rel_round"].max()) + 1,
                decay=decay, si_pow=si_pow, use_tanh=use_tanh, zpen_gamma=0.0,
                mkt_zcal=False, seed=seed, n_jobs=n_jobs, resource_mode=resource_mode,
                group_workers=group_workers, ctx_cache=cal_ctx_cache, cal_ctx_cache=cal_ctx_cache,
                disk_cache=disk_cache, budget=budget, tree_backend=tree_backend, matrix_cache=matrix_cache,
                native_bin_cache=native_bin_cache, include_fallback=False, needed_groups=needed_cal_groups,
                fit_ref_scales=False, category_decay=category_decay,
            )
            cal_model_cols = list(dict.fromkeys(col for group in [*calibrator["view_models"].values(), *calibrator["fallback_models"].values()]
                                                for gb in group.values() for col in gb["cols"]))
            tail_cols = list(dict.fromkeys([*cal_model_cols, *(c for c in ("match_id", "pair_id", "side_tag", "mcat", "kind", "is_half", "is_star", "market_key", "market", "target_team") if c in tail.columns)]))
            cal_tail_ctx = ExecutionContext("cal_tail", frame_slice_identity(tail, tail_cols, role="cal_tail"))
            tail_prepared, raw_duals = _predict_view_family_duals(calibrator, tail, ctx_cache=cal_tail_ctx)
            result["ref_scales"] = compute_ref_scales_from_duals(
                tail_prepared, raw_duals, views, fw, cal_rounds=rounds[rounds > cut]
            )
            if return_cal_artifacts:
                result["_cal_tail_df"] = tail.reset_index(drop=True)
                result["_cal_tail_raw_duals"] = raw_duals
            for key in ("nodes_total", "nodes_unique", "nodes_fitted", "cache_hits"):
                result["_exec_stats"][key] += calibrator["_exec_stats"][key]
        family_timings["fit_ref_scales"] = time.monotonic() - ref_started
    if fit_ref_scales and "ref_scales" not in result:
        # 显式要求冻结标尺但样本/留出不足时，写入中性冻结标尺，杜绝预测期静默退回 va_self 跨批归一化。
        result["ref_scales"] = {
            "view_family_sd": {f"{v}|{f}": 1.0 for v in views for f in fw},
            "zpen_grp_sd": {},
            "zpen_sd": 1.0,
            "mkt_zcal_stats": {},
            "scale_basis": "cold_start_identity",
            "cal_rounds": [],
            "cal_rows": 0,
        }
    return result


def predict_v2_bundle(
    v2_bundle: Mapping[str, Any],
    va_df: pd.DataFrame,
    ctx_cache: ExecutionContext | dict | None = None,
    *, return_bundle: bool = False,
) -> np.ndarray | dict[str, np.ndarray]:
    """使用已训练的 V2 多视角模型包打分，融合直接消费原始对偶输出。"""
    if len(va_df) == 0:
        if return_bundle:
            out = {key: np.array([], dtype=float) for key in (
                "score_raw_odd", "peer_score_scaled", "peer_conflict_penalty", "score_post_odd",
                "penalty_even", "family_std", "score_policy",
            )}
            out["zpen_skip_reason"] = np.array([], dtype=object)
            return out
        return np.array([], dtype=float)
    va, duals = _predict_view_family_duals(v2_bundle, va_df, ctx_cache=ctx_cache)
    return combine_view_family_duals(
        va, duals, v2_bundle["views"], v2_bundle["family_weights"],
        ref_scales=v2_bundle.get("ref_scales"), zpen_gamma=float(v2_bundle.get("zpen_gamma", 0.30)),
        mkt_zcal=bool(v2_bundle.get("mkt_zcal", False)), return_bundle=return_bundle,
    )


def apply_antisym_skew_jitter(
    df: pd.DataFrame, *, sigma: float, seed: int,
) -> pd.DataFrame:
    """对训练集 mkt_water_skew 按 pair_id 成对施加严格反对称正态抖动，模拟 T-20 至终盘小幅水位漂移。"""
    if sigma <= 0.0 or "mkt_water_skew" not in df.columns or "pair_id" not in df.columns:
        return df
    out = df.copy()
    skew = pd.to_numeric(out["mkt_water_skew"], errors="coerce").to_numpy(dtype=np.float64, copy=True)
    finite = np.isfinite(skew)
    if not finite.any():
        return out
    pair_ids = out["pair_id"].to_numpy()
    _, inv = np.unique(pair_ids, return_inverse=True)
    order = np.argsort(inv, kind="mergesort")
    sorted_inv = inv[order]
    is_second = np.zeros(len(out), dtype=bool)
    is_second[order[1:]] = sorted_inv[1:] == sorted_inv[:-1]
    rng = np.random.default_rng(int(seed) * 1_000_003 + 20261214)
    pair_eps = rng.normal(0.0, float(sigma), size=int(inv.max()) + 1)
    signed_eps = np.where(is_second, -pair_eps[inv], pair_eps[inv])
    skew[finite] = np.clip(skew[finite] + signed_eps[finite], -0.49, 0.49)
    out["mkt_water_skew"] = skew
    return out


def fit_v2_spec_bundle(
    tr_df: pd.DataFrame, spec: Any, fit_ref_scales: bool = True, *, ctx_cache=None, disk_cache=None,
    budget: GlobalResourceBudget | None = None, tree_backend: str = "sklearn", matrix_cache: bool = True,
    native_bin_cache: bool = False, return_cal_artifacts: bool = False, **kwargs: Any,
) -> dict[str, Any]:
    """按注册配方训练 V2 子包；显式 components 配置优先于 seeds 等权融合。"""
    feature_cols, dom_dict = get_feature_set(spec.feature_set)
    if spec.components:
        component_defs = []
        for (name, weight), seed in zip(spec.components, spec.seeds, strict=True):
            recipe = get_component_recipe(name)
            component_defs.append((name, weight, seed, recipe["family_weights"], recipe["decay"]))
    else:
        component_defs = [
            (f"{spec.name}_seed{seed}", 1.0 / len(spec.seeds), seed, spec.family_weights, spec.decay)
            for seed in spec.seeds
        ]
    main_cols = _frame_identity_cols(tr_df, feature_cols, dom_dict)
    if ctx_cache is None:
        ctx_cache = ExecutionContext("main_train", frame_slice_identity(tr_df, main_cols, role="main_train"))
    main_state = _ctx_state(ctx_cache, tr_df, main_cols, {"main_train"})
    if main_state is not None:
        main_state.setdefault("fit_cache", {})
    if "cal_ctx_cache" not in kwargs:
        rounds = np.sort(tr_df["rel_round"].dropna().unique()) if "rel_round" in tr_df else []
        cal_ctx_cache = None
        if fit_ref_scales and len(tr_df) >= 20 and len(rounds) >= 2:
            head, _, _, _ = _ref_scale_split(tr_df)
            if len(head) >= 20:
                cal_ctx_cache = ExecutionContext("cal_head", frame_slice_identity(head, main_cols, role="cal_head"))
        if cal_ctx_cache is not None:
            _ctx_state(cal_ctx_cache, head, main_cols, {"cal_head"})["fit_cache"] = main_state["fit_cache"]
        kwargs["cal_ctx_cache"] = cal_ctx_cache
    elif kwargs["cal_ctx_cache"] is not None:
        cal_head, _, _, _ = _ref_scale_split(tr_df)
        cal_state = _ctx_state(kwargs["cal_ctx_cache"], cal_head, main_cols, {"cal_head"})
        cal_state["fit_cache"] = main_state["fit_cache"]
    skew_sigma = float(getattr(spec, "skew_jitter_sigma", 0.0) or 0.0)
    bundles = []
    all_stats = {"nodes_total": 0, "nodes_unique": 0, "nodes_fitted": 0, "cache_hits": 0, "tree_backend": tree_backend}
    all_family_timings: dict[str, float] = {}
    cal_artifacts = []
    for name, weight, seed, family_weights, decay in component_defs:
        # 启用训练期反对称水位抖动时，每个 seed 使用独立抖动副本并禁用跨 seed 矩阵复用，避免特征串用。
        if skew_sigma > 0.0:
            comp_df = apply_antisym_skew_jitter(tr_df, sigma=skew_sigma, seed=seed)
            comp_kwargs = dict(kwargs)
            comp_kwargs["cal_ctx_cache"] = None
            comp_ctx = None
        else:
            comp_df = tr_df
            comp_kwargs = kwargs
            comp_ctx = ctx_cache
        bundle = fit_v2_bundle(
            comp_df, feature_cols, dom_dict=dom_dict, views=spec.views,
            family_weights=family_weights, decay=decay, si_pow=spec.si_pow,
            use_tanh=spec.use_tanh, zpen_gamma=spec.zpen_gamma, seed=seed,
            fit_ref_scales=fit_ref_scales, ctx_cache=comp_ctx, disk_cache=disk_cache, budget=budget,
            tree_backend=tree_backend, matrix_cache=matrix_cache, native_bin_cache=native_bin_cache,
            return_cal_artifacts=return_cal_artifacts, **comp_kwargs,
        )
        bundles.append({"name": name, "weight": float(weight), "bundle": bundle})
        stats = bundle.get("_exec_stats", {})
        for fam, elapsed in bundle.get("meta", {}).get("family_timings_sec", {}).items():
            all_family_timings[fam] = all_family_timings.get(fam, 0.0) + float(elapsed)
        for key in ("nodes_total", "nodes_unique", "nodes_fitted", "cache_hits"):
            all_stats[key] += int(stats.get(key, 0))
        if return_cal_artifacts and "_cal_tail_df" in bundle:
            cal_artifacts.append({"name": name, "df": bundle["_cal_tail_df"], "raw_duals": bundle["_cal_tail_raw_duals"]})
    result = {"engine": "v2", "spec_name": spec.name, "components": bundles,
              "train_max_rel_round": float(tr_df["rel_round"].max()) if len(tr_df) else None,
              "train_max_kickoff_utc": str(tr_df["kickoff_utc"].max()) if "kickoff_utc" in tr_df and len(tr_df) else None,
              "_exec_stats": all_stats, "meta": {"family_timings_sec": all_family_timings}}
    if return_cal_artifacts:
        result["_cal_artifacts"] = cal_artifacts
    if main_state is not None:
        result["_exec_stats"]["nodes_unique"] = len(main_state["fit_cache"])
    return result


def predict_v2_spec_bundle_with_raw(
    bundle: Mapping[str, Any], va_df: pd.DataFrame, *, va_ctx: ExecutionContext | dict | None = None,
    return_bundle: bool = False,
) -> tuple[np.ndarray, list[dict[tuple[str, str], np.ndarray]]] | tuple[dict[str, np.ndarray], list[dict[tuple[str, str], np.ndarray]]]:
    """共享验证切片与变换，一次返回 spec 终分和每个组件的原始对偶输出。"""
    components = bundle.get("components")
    if components is None:
        components = [{"weight": 1.0, "bundle": bundle}]
    all_cols = list(dict.fromkeys(col for component in components
                                  for group in [*component["bundle"]["view_models"].values(), *component["bundle"]["fallback_models"].values()]
                                  for gb in group.values() for col in gb["cols"]))
    identity_cols = list(dict.fromkeys([*all_cols, *(c for c in ("match_id", "pair_id", "side_tag", "mcat", "kind", "is_half", "is_star", "market_key", "market", "target_team") if c in va_df.columns)]))
    if va_ctx is None:
        va_ctx = ExecutionContext("valid", frame_slice_identity(va_df, identity_cols, role="valid"))
    if isinstance(va_ctx, ExecutionContext):
        va_ctx.assert_matches("valid", frame_slice_identity(va_df, identity_cols, role="valid"))
        component_cols = [[col for group in [*c["bundle"]["view_models"].values(), *c["bundle"]["fallback_models"].values()]
                           for gb in group.values() for col in gb["cols"]] for c in components]
        va_ctx._accepted_identities = {
            frame_slice_identity(va_df, list(dict.fromkeys([*cols, *(c for c in ("match_id", "pair_id", "side_tag", "mcat", "kind", "is_half", "is_star", "market_key", "market", "target_team") if c in va_df.columns)])), role="valid")
            for cols in [all_cols, *component_cols]
        }
    scores = []
    raw_components = []
    for component in components:
        model = component["bundle"]
        va, raw = _predict_view_family_duals(model, va_df, ctx_cache=va_ctx)
        raw_components.append(raw)
        score = combine_view_family_duals(va, raw, model["views"], model["family_weights"],
                                          model.get("ref_scales"), float(model.get("zpen_gamma", .30)),
                                          bool(model.get("mkt_zcal", False)), return_bundle=return_bundle)
        scores.append((float(component["weight"]), score))
    if not return_bundle:
        return combine_spec_component_scores(scores), raw_components
    weight_sum = sum(float(component["weight"]) for component in components)
    bundle_scores = [score for _, score in scores]
    keys = bundle_scores[0].keys()
    combined: dict[str, np.ndarray] = {}
    for key in keys:
        if key == "zpen_skip_reason":
            # 跳过原因是字符串数组，按行取首个非空组件原因，避免对字符串做加权乘法。
            merged = np.full(len(bundle_scores[0][key]), "", dtype=object)
            for score in bundle_scores:
                reasons = np.asarray(score[key], dtype=object)
                fill = (merged == "") & (reasons != "")
                merged[fill] = reasons[fill]
            combined[key] = merged
        else:
            combined[key] = (
                sum(float(component["weight"]) * score[key] for component, score in zip(components, bundle_scores))
                / weight_sum
            )
    return combined, raw_components


def predict_v2_spec_bundle(bundle: Mapping[str, Any], va_df: pd.DataFrame, *, return_bundle: bool = False) -> np.ndarray | dict[str, np.ndarray]:
    """对单包或多个加权子包分别打分后融合。"""
    return predict_v2_spec_bundle_with_raw(bundle, va_df, return_bundle=return_bundle)[0]


def legacy_fit_and_score_spec(tr_df, va_df, spec, *, fit_ref_scales=True, ref_round=None, resource_mode="balanced"):
    """关闭跨视角、跨 seed 与磁盘共享的 E0 对照入口。"""
    feature_cols, dom_dict = get_feature_set(spec.feature_set)
    definitions = (spec.expanded_components() if hasattr(spec, "expanded_components") else
                   [{"name": name, "weight": weight, "seed": seed, **get_component_recipe(name)}
                    for ((name, weight), seed) in zip(spec.components, spec.seeds, strict=True)] if spec.components else
                   [{"name": f"{spec.name}_seed{seed}", "weight": 1.0 / len(spec.seeds), "seed": seed,
                     "family_weights": spec.family_weights, "decay": spec.decay} for seed in spec.seeds])
    components = []
    for recipe in definitions:
        bundle = fit_v2_bundle(
            tr_df, feature_cols, dom_dict=dom_dict, views=spec.views,
            family_weights=recipe["family_weights"], ref_round=ref_round, decay=recipe["decay"],
            si_pow=spec.si_pow, use_tanh=spec.use_tanh, zpen_gamma=spec.zpen_gamma, seed=recipe["seed"],
            resource_mode=resource_mode, matrix_cache=False, disk_cache=None, fit_ref_scales=fit_ref_scales,
        )
        components.append({"name": recipe["name"], "weight": recipe["weight"], "bundle": bundle})
    fitted = {"engine": "v2", "spec_name": spec.name, "components": components}
    return predict_v2_spec_bundle(fitted, va_df)


def fit_and_score_v2(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    feature_cols: list[str],
    dom_dict: Mapping[str, list[str]] | None = None,
    views: tuple[str, ...] = ("L6d", "L3c", "L6c"),
    family_weights: Mapping[str, float] | None = None,
    ref_round: float | None = None,
    decay: float = 0.988,
    si_pow: float = 0.50,
    use_tanh: bool = True,
    zpen_gamma: float = 0.30,
    mkt_zcal: bool = False,
    seed: int = 42,
    n_jobs: int | None = None,
    ctx_cache: ExecutionContext | dict | None = None,
    resource_mode: str | None = None,
    group_workers: int | None = None,
    disk_cache: CacheStore | None = None,
    data_fp: Mapping[str, Any] | None = None,
    cutoff_round: float | None = None,
    fit_ref_scales: bool = True,
) -> np.ndarray:
    """可控并行训练并打分，返回严格反对称终分数组；支持内存 ctx_cache 与磁盘 CacheStore。"""
    if len(va_df) == 0:
        return np.array([], dtype=float)
    if isinstance(ctx_cache, ExecutionContext):
        train_ctx = ctx_cache
        va_ctx = None
        va_state = {}
    elif ctx_cache is not None:
        train_ctx = ctx_cache
        va_state = ctx_cache
        va_ctx = ctx_cache
    else:
        train_ctx = None
        va_ctx = None
        va_state = None
    if va_state is not None:
        if not isinstance(va_state.get("va"), pd.DataFrame):
            va_state["va"] = add_view_group_columns(va_df).reset_index(drop=True)
        va_prep = va_state["va"]
        va_groups_map = va_state.setdefault("va_groups", {})
    else:
        va_prep = add_view_group_columns(va_df).reset_index(drop=True)
        va_groups_map = {}

    needed_groups: dict[str, set[Any]] = {}
    for vtag in views:
        grp_col, _ = VIEW_GROUPS[vtag]
        if grp_col not in va_groups_map:
            va_groups_map[grp_col] = list(va_prep.groupby(grp_col, sort=False))
        needed_groups[vtag] = {(gname, str(va_g["mcat"].iloc[0])) for gname, va_g in va_groups_map[grp_col]}

    v2_bundle = fit_v2_bundle(
        tr_df=tr_df,
        feature_cols=feature_cols,
        dom_dict=dom_dict,
        views=views,
        family_weights=family_weights,
        ref_round=ref_round,
        decay=decay,
        si_pow=si_pow,
        use_tanh=use_tanh,
        zpen_gamma=zpen_gamma,
        mkt_zcal=mkt_zcal,
        seed=seed,
        n_jobs=n_jobs,
        resource_mode=resource_mode,
        group_workers=group_workers,
        ctx_cache=train_ctx,
        disk_cache=disk_cache,
        data_fp=data_fp,
        cutoff_round=cutoff_round,
        include_fallback=False,
        needed_groups=needed_groups,
        fit_ref_scales=fit_ref_scales,
    )
    if isinstance(train_ctx, ExecutionContext):
        model_cols = list(dict.fromkeys(col for group in [*v2_bundle["view_models"].values(), *v2_bundle["fallback_models"].values()]
                                        for gb in group.values() for col in gb["cols"]))
        valid_cols = list(dict.fromkeys([*model_cols, *(c for c in ("match_id", "pair_id", "side_tag", "mcat", "kind", "is_half", "is_star", "market_key", "market", "target_team") if c in va_df.columns)]))
        va_ctx = ExecutionContext("valid", frame_slice_identity(va_df, valid_cols, role="valid"))
    return predict_v2_bundle(v2_bundle, va_df, ctx_cache=va_ctx)


# ---- V3.5 窗口级多进程并行（workers<=6, inner_threads=1）与单 seed 早停 ----
_WINDOW_WORKER_STATE: dict[str, Any] = {}


def _init_window_worker(dataset_path: str | None) -> None:
    """多进程 worker 初始化：锁单线程防线程爆炸、设 Windows BelowNormal、按需加载一次底表。"""
    for env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[env_key] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    set_process_priority_windows(True)
    _WINDOW_WORKER_STATE.clear()
    if dataset_path:
        _WINDOW_WORKER_STATE["df"] = pd.read_parquet(dataset_path)


def _run_single_window_task(task: dict[str, Any]) -> dict[str, Any]:
    """在单进程内按 inner_threads=1 执行单个窗口×单个 seed 的训练与验证打分。"""
    df = task.get("df")
    if df is None:
        df = _WINDOW_WORKER_STATE["df"]
    tr_idx = np.asarray(task["tr_idx"], dtype=np.int64)
    va_idx = np.asarray(task["va_idx"], dtype=np.int64)
    tr_df = df.iloc[tr_idx].copy()
    va_df = df.iloc[va_idx].copy()
    spec = task["spec"]
    fit_ref_scales = bool(task.get("fit_ref_scales", True))
    bundle = fit_v2_spec_bundle(
        tr_df,
        spec=spec,
        fit_ref_scales=fit_ref_scales,
        n_jobs=1,
        group_workers=1,
        native_bin_cache=False,
    )
    scores = np.asarray(predict_v2_spec_bundle(bundle, va_df), dtype=float)
    return {
        "window_id": str(task["window_id"]),
        "va_idx": va_idx,
        "scores": scores,
    }


def _clone_spec_for_seed(spec: Any, seed: int) -> Any:
    """派生单 seed 子配方，用于单 seed=42 早停与多 seed 独立窗口并行。"""
    from dataclasses import is_dataclass, replace

    if is_dataclass(spec):
        kwargs: dict[str, Any] = {"seeds": (int(seed),)}
        if getattr(spec, "components", None):
            # 多组件规格下保留首个对应 seed 的组件或全量组件对齐单 seed
            orig_seeds = tuple(getattr(spec, "seeds", (seed,)))
            if int(seed) in orig_seeds and len(spec.components) == len(orig_seeds):
                idx = orig_seeds.index(int(seed))
                name, _ = spec.components[idx]
                kwargs["components"] = ((name, 1.0),)
            else:
                kwargs["seeds"] = tuple(int(seed) for _ in spec.components)
        return replace(spec, **kwargs)
    return spec


def run_windows_parallel_v2(
    *,
    windows: Sequence[Mapping[str, Any]],
    spec: Any,
    df: pd.DataFrame | None = None,
    dataset_path: str | Path | None = None,
    workers: int = 6,
    fit_ref_scales: bool = True,
    early_stop_gate: Any | None = None,
) -> dict[str, Any]:
    """窗口级多进程并行评估（硬限 workers<=6, inner_threads=1, native_bin_cache=False）并支持首 seed 早停。

    每个窗口条目需含 ``window_id``、``tr_idx``（训练行号）、``va_idx``（验证行号）。
    当传入 ``dataset_path`` 时由 worker ``initializer`` 按需只读加载，避免跨进程重复序列化大表。
    当 ``spec.seeds`` 含多个 seed 且提供 ``early_stop_gate(first_seed_scores_by_idx)`` 时，
    先跑首 seed（默认 42）；若门禁返回 False 则直接早停不再跑其余 seed。
    """
    from concurrent.futures import ProcessPoolExecutor

    if df is None and dataset_path is None:
        raise ValueError("df 与 dataset_path 至少提供一个")
    n_workers = min(max(1, int(workers)), 6)
    seeds = tuple(int(s) for s in (getattr(spec, "seeds", (42,)) or (42,)))
    ds_str = str(dataset_path) if dataset_path is not None else None

    def _exec_seed(seed_val: int) -> dict[np.int64, float]:
        seed_spec = _clone_spec_for_seed(spec, seed_val)
        tasks = [
            {
                "window_id": str(w["window_id"]),
                "tr_idx": np.asarray(w["tr_idx"], dtype=np.int64),
                "va_idx": np.asarray(w["va_idx"], dtype=np.int64),
                "spec": seed_spec,
                "fit_ref_scales": fit_ref_scales,
                "df": None if ds_str else df,
            }
            for w in windows
        ]
        if n_workers == 1 or len(tasks) <= 1:
            for env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                os.environ[env_key] = "1"
            if ds_str and df is None:
                loaded_df = pd.read_parquet(ds_str)
                for t in tasks:
                    t["df"] = loaded_df
            results = [_run_single_window_task(t) for t in tasks]
        else:
            with ProcessPoolExecutor(
                max_workers=min(n_workers, len(tasks)),
                initializer=_init_window_worker,
                initargs=(ds_str,),
            ) as pool:
                results = list(pool.map(_run_single_window_task, tasks))

        score_map: dict[np.int64, float] = {}
        for item in results:
            for idx_val, sc in zip(item["va_idx"], item["scores"]):
                score_map[np.int64(idx_val)] = float(sc)
        return score_map

    per_seed_maps: dict[int, dict[np.int64, float]] = {}
    executed_seeds: list[int] = []
    stopped_early = False

    first_seed = seeds[0]
    first_map = _exec_seed(first_seed)
    per_seed_maps[first_seed] = first_map
    executed_seeds.append(first_seed)

    if len(seeds) > 1 and early_stop_gate is not None:
        if not bool(early_stop_gate(first_map)):
            stopped_early = True

    if not stopped_early:
        for extra_seed in seeds[1:]:
            per_seed_maps[extra_seed] = _exec_seed(extra_seed)
            executed_seeds.append(extra_seed)

    ordered_idx = sorted(first_map.keys())
    fused_scores = np.array(
        [float(np.mean([per_seed_maps[s][i] for s in executed_seeds])) for i in ordered_idx],
        dtype=float,
    )
    return {
        "va_idx": np.asarray(ordered_idx, dtype=np.int64),
        "scores": fused_scores,
        "seeds_executed": tuple(executed_seeds),
        "stopped_after_first_seed": stopped_early,
        "workers_used": n_workers,
    }
