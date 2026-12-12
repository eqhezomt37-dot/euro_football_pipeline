"""V3.3 通宵离线实验总流水线（严格不改生产代码、不动主库、不动线上部署）。

执行链路（宽进严出漏斗 + 文件级断点续跑）：
  Stage 0: 公共基线 V32_BASE（早盘 43 维不衰减 + 临场 54 维 d=0.991，4 窗真 6 族）
  Stage 1: E1 比赛级训练样本权重归一化（1/sqrt(n_match_rows), 1/n_match_rows）
  Stage 2: E2 异构第 7 族小权重残差融合（CatBoost has_time=True + 强正则 MLP，零重训扫 alpha）
  Stage 3: E3 方向信号与比赛背景双通道解耦 g(x_o, c) = [f(x_o, c) - f(-x_o, c)] / 2
  Stage 4: E4 现役 6 族系统小网格 HPO（线性/逻辑正则倍率 + 树深度/L2/比赛级叶阈值）
  Stage 4.5: COMBO 优胜单项强强联合 4 窗复核
  Stage 5: L3 36 窗月度真实滚动 PK（优胜方案 vs V3.2 基线，含现役 S2 策略双轨联动）
  Stage 6: 自动生成 14 列单行固定模板总成绩单 v33_overnight_report.md

用法：
  python -u -B run_v33_overnight.py --smoke   # 轻量单窗冒烟 + 与生产引擎数值等价校验
  python -u -B run_v33_overnight.py           # 完整通宵自动执行全部阶段
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
import gc
import json
import os
from pathlib import Path
import pickle
import sys
import time
from typing import Any, Mapping
from uuid import uuid4

# 多进程启动前强制锁死 BLAS 线程数，防止线程风暴与卡机
for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env_k] = "1"

_PROJ = Path(r"D:\euro_football_pipeline")
if str(_PROJ) not in sys.path:
    sys.path.insert(0, str(_PROJ))

import warnings
warnings.filterwarnings("ignore")

from catboost import CatBoostRegressor
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.linalg import solve as scipy_solve
from scipy.special import logit
from scipy.stats import spearmanr
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from model.core.antisym import (
    add_dual_arr,
    add_view_group_columns,
    compute_time_weights,
    make_pair_diff,
    soft_tanh_clip,
)
from model.core.feature_sets import (
    V3_1_CLEAN_DOM,
    V3_1_EARLY_CLEAN_CORE,
    V3_2_LIVE_CLEAN_CORE,
    V3_2_LIVE_CLEAN_DOM,
)
from model.core.pools import filter_pool
from model.core.raw_oof_store import (
    combine_spec_component_scores,
    combine_view_family_duals,
    compute_ref_scales_from_duals,
)
from model.core.v2_engine import _ref_scale_split, fit_v2_bundle, predict_v2_bundle
from model.experiments import run_v31_b0_eval as b0_eval
from model.experiments import run_v31_wave4_pk as wave4
from model.features.v31_ablation_features import KEY
from model.pipelines.paths import DATASETS_DIR

# ---------------------------------------------------------------------------
# 全局常量与固定评估口径（与生产 V3.2 及评估规范 100% 对齐）
# ---------------------------------------------------------------------------
OUT_DIR = _PROJ / "research" / "experiments" / "EXP-V33-OVERNIGHT"
CKPT_L2_DIR = OUT_DIR / "ckpt_l2"
CKPT_L3_DIR = OUT_DIR / "ckpt_l3"
REPORT_PATH = OUT_DIR / "v33_overnight_report.md"
SUMMARY_JSON = OUT_DIR / "v33_overnight_summary.json"

EQUAL_6FAM: dict[str, float] = {
    "lin_reg": 1.0 / 6.0,
    "cls_bt": 1.0 / 6.0,
    "krr_nys": 1.0 / 6.0,
    "lgb_reg": 1.0 / 6.0,
    "xgb_reg": 1.0 / 6.0,
    "lgb_cls": 1.0 / 6.0,
}
VIEWS: tuple[str, ...] = ("L6d", "L6c", "L3c", "L7d", "Lfh", "L1c")
VIEW_GROUPS: dict[str, tuple[str, bool]] = {
    "L6d": ("_grp6", True),
    "L6c": ("_grp6", False),
    "L3c": ("mcat", False),
    "L7d": ("_grp7", True),
    "Lfh": ("_grp_fh", True),
    "L1c": ("_grp1", False),
}
SEEDS: tuple[int, ...] = (42, 2024)
DEV_SEASONS: tuple[str, ...] = tuple(b0_eval.DEV_SEASONS)
REF_SEASON: str = str(b0_eval.REF_SEASON)
TEST_SEASONS: tuple[str, ...] = (*DEV_SEASONS, REF_SEASON)
S_TIER_NEW: tuple[str, ...] = ("state_adj_event_edge", "state_adj_corner_shift", "ad_event_edge")
BUFFER = pd.Timedelta(minutes=150)

# E3 纯偶共享背景特征（严格满足同一 pair_id 双行完全相等）
BG_DIRECT_COLS: tuple[str, ...] = (
    "team_played_min",
    "is_half",
    "is_star",
    "is_int_line",
    "is_quarter_line",
)
BG_ABS_COLS: tuple[str, ...] = (
    "line",
    "ref_cards_bayes",
    "ref_fouls_bayes",
    "imp_1x2_d_prob",
    "imp_1x2_gap",
)

# 各阶段候选配方定义（每条配方都是结构化字典，既可进 L2 也可无缝进 L3 36 窗）
E1_CONFIGS: dict[str, dict[str, Any]] = {
    "E1_mw_sqrt": {"match_weight_mode": "sqrt"},
    "E1_mw_inv": {"match_weight_mode": "inv"},
}

E2_NEWFAMS: dict[str, dict[str, Any]] = {
    "E2_cb_d3_l25": {
        "new_fam": "catboost",
        "hpo": {"cb_depth": 3, "cb_l2": 25.0, "cb_lr": 0.04, "cb_iter": 140},
    },
    "E2_cb_d4_l50": {
        "new_fam": "catboost",
        "hpo": {"cb_depth": 4, "cb_l2": 50.0, "cb_lr": 0.035, "cb_iter": 140},
    },
    "E2_mlp_reg": {
        "new_fam": "mlp",
        "hpo": {"mlp_hidden": (64, 32), "mlp_alpha": 2.0, "mlp_iter": 45},
    },
}
E2_ALPHAS: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.25)

E3_CONFIGS: dict[str, dict[str, Any]] = {
    "E3_bg_tree": {"bg_mode": "tree_only"},
    "E3_bg_tree_krr": {"bg_mode": "tree_krr"},
}

E4_CONFIGS: dict[str, dict[str, Any]] = {
    "E4_lin_strong": {"hpo": {"lin_reg_mult": 2.0}},
    "E4_lin_weak": {"hpo": {"lin_reg_mult": 0.5}},
    "E4_tree_d2_l25": {
        "hpo": {"tree_depth": 2, "tree_leaves": 4, "tree_l2": 25.0, "tree_l1": 4.0, "tree_lr": 0.04, "tree_n_est": 120}
    },
    "E4_tree_d3_l60": {
        "hpo": {"tree_depth": 3, "tree_leaves": 7, "tree_l2": 60.0, "tree_l1": 6.0, "tree_lr": 0.035, "tree_n_est": 110}
    },
    "E4_tree_d4_l50": {
        "hpo": {"tree_depth": 4, "tree_leaves": 12, "tree_l2": 50.0, "tree_l1": 6.0, "tree_lr": 0.03, "tree_n_est": 120}
    },
    "E4_tree_match_leaf": {
        "hpo": {"tree_depth": 3, "tree_leaves": 7, "tree_l2": 35.0, "tree_l1": 4.0, "tree_lr": 0.04, "tree_n_est": 100, "leaf_match_min": 18}
    },
}

_W: dict[str, Any] = {}


def _set_below_normal() -> None:
    """Windows 下将进程优先级设为 BelowNormal，保证前台与外部任务流畅。"""
    if os.name == "nt":
        try:
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            k32.SetPriorityClass.restype = ctypes.c_int
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)
        except Exception:
            pass


def _atomic_parquet(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{uuid4().hex}.tmp.parquet")
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{uuid4().hex}.tmp.npz")
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{uuid4().hex}.tmp.json")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8-sig")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_pkl(path: Path, payload: Any) -> None:
    """原子落盘内部标尺字典，原样保留 tuple 键。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{uuid4().hex}.tmp.pkl")
    try:
        with tmp.open("wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _load_pkl(path: Path) -> Any:
    with path.open("rb") as fh:
        return pickle.load(fh)


# ---------------------------------------------------------------------------
# 离线可扩展 V3.3 训练与打分引擎（不改动生产 v2_engine.py，默认与生产严格等价）
# ---------------------------------------------------------------------------
class _WeightedRidge:
    def __init__(self, coef: np.ndarray, intercept: float) -> None:
        self.coef_ = np.asarray(coef, dtype=np.float64)
        self.intercept_ = float(intercept)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X @ self.coef_ + self.intercept_).ravel()


def _weighted_ridge_models(X: np.ndarray, y: np.ndarray, sw: np.ndarray, alphas: tuple[float, ...]) -> list[_WeightedRidge]:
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


def _fit_bt_soft_logreg(X_s: np.ndarray, y_unit: np.ndarray, sw: np.ndarray, c_val: float) -> LogisticRegression | None:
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


def _build_even_bg_matrix(df_sub: pd.DataFrame) -> np.ndarray:
    """构造严格双边相等（c_A == c_B）的共享比赛背景矩阵 C，用于 E3 交互调节。"""
    n = len(df_sub)
    parts: list[np.ndarray] = []
    for col in BG_DIRECT_COLS:
        if col in df_sub.columns:
            v = np.nan_to_num(df_sub[col].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        else:
            v = np.zeros(n, dtype=np.float64)
        parts.append(v)
    for col in BG_ABS_COLS:
        if col in df_sub.columns:
            v = np.abs(np.nan_to_num(df_sub[col].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0))
        else:
            v = np.zeros(n, dtype=np.float64)
        parts.append(v)
    # 同场有效盘口行数对数（纯赛前盘口结构背景）
    if "_match_rows_log" in df_sub.columns:
        m_log = np.nan_to_num(df_sub["_match_rows_log"].to_numpy(dtype=np.float64), nan=0.0)
    else:
        m_cnt = df_sub.groupby("match_id")["match_id"].transform("count").to_numpy(dtype=np.float64)
        m_log = np.log1p(m_cnt)
    parts.append(m_log)
    C = np.column_stack(parts)

    # 强制按 pair_id 取双边平均，确保数学上严格满足 c(A) == c(B)
    pids = df_sub["pair_id"].to_numpy()
    if n >= 2 and (n % 2 == 0) and np.all(pids[0::2] == pids[1::2]):
        avg = 0.5 * (C[0::2] + C[1::2])
        C[0::2] = avg
        C[1::2] = avg
    else:
        tmp = pd.DataFrame(C, index=df_sub.index)
        C = tmp.groupby(df_sub["pair_id"]).transform("mean").to_numpy(dtype=np.float64)
    return C.astype(np.float32, copy=False)


def _compute_sample_weights(
    tr_g: pd.DataFrame,
    rel_rounds: np.ndarray,
    ref_round: float,
    decay: float,
    match_weight_mode: str = "none",
) -> np.ndarray:
    """计算时间衰减权重，并按需叠加比赛级样本权重归一化（同组内严格无泄露）。"""
    sw = compute_time_weights(rel_rounds, ref_round=ref_round, decay=decay).astype(np.float64)
    if match_weight_mode == "none":
        return sw.astype(np.float32)
    m_cnt = tr_g.groupby("match_id")["match_id"].transform("count").to_numpy(dtype=np.float64)
    m_cnt = np.maximum(1.0, m_cnt)
    if match_weight_mode == "inv":
        sw = sw / m_cnt
    elif match_weight_mode == "sqrt":
        sw = sw / np.sqrt(m_cnt)
    else:
        raise ValueError(f"未知 match_weight_mode: {match_weight_mode}")
    mean_w = float(np.mean(sw))
    if mean_w > 1e-12:
        sw = sw / mean_w
    return sw.astype(np.float32)


def _fit_v33_family(
    fam: str,
    X_odd: np.ndarray,
    X_odd_s: np.ndarray,
    X_bg: np.ndarray | None,
    X_bg_s: np.ndarray | None,
    y_tr: np.ndarray,
    y_win: np.ndarray,
    y_unb: np.ndarray,
    dec_mask: np.ndarray,
    sw: np.ndarray,
    ratio: float,
    n_matches: int,
    time_order: np.ndarray,
    seed: int,
    bg_mode: str,
    hpo: Mapping[str, Any],
) -> dict[str, Any]:
    """拟合单个模型族（支持现役 6 族参数化 HPO、E3 背景交互及 E2 CatBoost/MLP）。"""
    n_rows = len(X_odd)
    lin_mult = float(hpo.get("lin_reg_mult", 1.0))

    # 决定当前族是否拼接偶背景通道 C
    use_bg_tree = (bg_mode in ("tree_only", "tree_krr")) and (X_bg is not None)
    use_bg_krr = (bg_mode == "tree_krr") and (X_bg_s is not None)
    X_tree = np.hstack([X_odd, X_bg]) if use_bg_tree else X_odd
    X_krr_in = np.hstack([X_odd_s, X_bg_s]) if use_bg_krr else X_odd_s

    if fam == "lin_reg":
        ridge_lo, ridge_hi = _weighted_ridge_models(
            X_odd_s, y_tr, sw, (800.0 * ratio * lin_mult, 2500.0 * ratio * lin_mult)
        )
        return {"ridge_lo": ridge_lo, "ridge_hi": ridge_hi}

    if fam == "cls_bt":
        c_val = 0.012 / (ratio * lin_mult)
        bt = _fit_bt_soft_logreg(X_odd_s, y_tr, sw, c_val)
        unb = (
            LogisticRegression(C=c_val, solver="lbfgs", max_iter=80).fit(X_odd_s, y_unb, sample_weight=sw)
            if (n_rows >= 60 and len(np.unique(y_unb)) == 2)
            else None
        )
        return {"logreg_bt": bt, "logreg_unb": unb}

    if fam == "krr_nys":
        n_comp = min(240, max(40, n_rows // 4))
        if n_rows < 80 or n_comp >= n_rows:
            return {"nys": None, "nys_ridge": None, "nys_use_bg": use_bg_krr}
        nys = Nystroem(
            kernel="rbf",
            gamma=0.15 / max(1, X_krr_in.shape[1]),
            n_components=n_comp,
            random_state=seed,
        )
        X_nys = nys.fit_transform(X_krr_in).astype(np.float32, copy=False)
        nr = _weighted_ridge_models(X_nys, y_tr, sw, (120.0 * ratio * lin_mult,))[0]
        return {"nys": nys, "nys_ridge": nr, "nys_use_bg": use_bg_krr}

    # 树族公共超参
    tree_depth = int(hpo.get("tree_depth", 3))
    tree_leaves = int(hpo.get("tree_leaves", 7))
    tree_l1 = float(hpo.get("tree_l1", 4.0))
    tree_l2 = float(hpo.get("tree_l2", 25.0))
    tree_lr = float(hpo.get("tree_lr", 0.04))
    tree_n_est = int(hpo.get("tree_n_est", 100))
    xgb_n_est = int(hpo.get("xgb_n_est", 90 if "tree_n_est" not in hpo else max(60, int(tree_n_est * 0.9))))
    leaf_match_min = hpo.get("leaf_match_min")
    if leaf_match_min is not None:
        rows_per_match = n_rows / max(1, n_matches)
        min_ch = max(45, int(round(rows_per_match * float(leaf_match_min))))
        min_ch_cls = max(40, int(round((int(dec_mask.sum()) / max(1, n_matches)) * float(leaf_match_min))))
        min_cw = max(35, int(round(rows_per_match * float(leaf_match_min) * 0.8)))
    else:
        min_ch = max(45, n_rows // 45)
        min_ch_cls = max(40, int(dec_mask.sum()) // 45)
        min_cw = max(35, n_rows // 45)

    if fam == "lgb_reg":
        dset = lgb.Dataset(X_tree, label=y_tr, weight=sw, free_raw_data=False)
        dset.construct()
        model = lgb.train(
            {
                "objective": "regression", "metric": "None", "verbosity": -1,
                "num_leaves": tree_leaves, "max_depth": tree_depth, "learning_rate": tree_lr,
                "min_child_samples": min_ch, "feature_fraction": 0.65,
                "bagging_fraction": 0.75, "bagging_freq": 1,
                "lambda_l1": tree_l1, "lambda_l2": tree_l2,
                "seed": seed, "num_threads": 1,
            },
            dset,
            num_boost_round=tree_n_est,
        )
        return {"lgb_reg": model, "tree_use_bg": use_bg_tree}

    if fam == "xgb_reg":
        dmat = xgb.DMatrix(X_tree, label=y_tr, weight=sw)
        model = xgb.train(
            {
                "objective": "reg:squarederror", "tree_method": "hist",
                "max_depth": tree_depth, "min_child_weight": min_cw,
                "learning_rate": tree_lr, "subsample": 0.75, "colsample_bytree": 0.65,
                "reg_alpha": tree_l1, "reg_lambda": tree_l2, "seed": seed,
                "verbosity": 0, "nthread": 1,
            },
            dmat,
            num_boost_round=xgb_n_est,
        )
        return {"xgb_reg": model, "tree_use_bg": use_bg_tree}

    if fam == "lgb_cls":
        if dec_mask.sum() >= 80 and len(np.unique(y_win[dec_mask])) == 2:
            dset = lgb.Dataset(X_tree[dec_mask], label=y_win[dec_mask], weight=sw[dec_mask], free_raw_data=False)
            dset.construct()
            model = lgb.train(
                {
                    "objective": "binary", "metric": "None", "verbosity": -1,
                    "num_leaves": tree_leaves, "max_depth": tree_depth, "learning_rate": tree_lr,
                    "min_child_samples": min_ch_cls, "feature_fraction": 0.65,
                    "bagging_fraction": 0.75, "bagging_freq": 1,
                    "lambda_l1": tree_l1, "lambda_l2": tree_l2,
                    "seed": seed, "num_threads": 1,
                },
                dset,
                num_boost_round=tree_n_est,
            )
            return {"lgb_cls": model, "tree_use_bg": use_bg_tree}
        return {"lgb_cls": None, "tree_use_bg": use_bg_tree}

    if fam == "catboost":
        if n_rows < 80:
            return {"catboost": None, "cb_use_bg": use_bg_tree}
        # 严格按时间顺序排列 + has_time=True（Ordered Boosting，绝不打乱未来样本）
        ord_idx = time_order
        cb = CatBoostRegressor(
            iterations=int(hpo.get("cb_iter", 140)),
            depth=int(hpo.get("cb_depth", 3)),
            learning_rate=float(hpo.get("cb_lr", 0.04)),
            l2_leaf_reg=float(hpo.get("cb_l2", 25.0)),
            subsample=0.75,
            rsm=0.65,
            has_time=True,
            random_seed=seed,
            thread_count=1,
            allow_writing_files=False,
            verbose=0,
        )
        cb.fit(X_tree[ord_idx], y_tr[ord_idx], sample_weight=sw[ord_idx])
        return {"catboost": cb, "cb_use_bg": use_bg_tree}

    if fam == "mlp":
        if n_rows < 120:
            return {"mlp": None, "mlp_use_bg": use_bg_krr}
        X_in = X_krr_in
        y_in = y_tr
        # 当存在非均匀样本权重时，用确定性重要性重采样让 MLP 严格吸收时间/比赛权重
        if float(np.std(sw)) > 1e-4:
            rng = np.random.default_rng(seed)
            p = sw.astype(np.float64)
            p = p / p.sum()
            idx = rng.choice(n_rows, size=n_rows, replace=True, p=p)
            X_in = X_in[idx]
            y_in = y_in[idx]
        mlp = MLPRegressor(
            hidden_layer_sizes=tuple(hpo.get("mlp_hidden", (64, 32))),
            activation="relu",
            solver="adam",
            alpha=float(hpo.get("mlp_alpha", 2.0)),
            batch_size=min(256, max(32, n_rows // 8)),
            learning_rate_init=1e-3,
            max_iter=int(hpo.get("mlp_iter", 45)),
            early_stopping=False,
            random_state=seed,
        )
        mlp.fit(X_in, y_in)
        return {"mlp": mlp, "mlp_use_bg": use_bg_krr}

    raise ValueError(f"未知模型族: {fam}")


def _predict_v33_group(gb: dict[str, Any], va_g: pd.DataFrame) -> dict[str, np.ndarray]:
    cols = gb["cols"]
    X_odd = make_pair_diff(va_g, cols).astype(np.float32, copy=False)
    X_odd_s = gb["scaler"].transform(X_odd).astype(np.float32, copy=False)
    if gb["use_tanh"]:
        X_odd_s = soft_tanh_clip(X_odd_s, scale=3.0).astype(np.float32, copy=False)

    bg_mode = gb.get("bg_mode", "none")
    X_bg = _build_even_bg_matrix(va_g) if bg_mode != "none" else None
    X_bg_s = None
    if bg_mode == "tree_krr" and gb.get("bg_scaler") is not None and X_bg is not None:
        X_bg_s = gb["bg_scaler"].transform(X_bg).astype(np.float32, copy=False)
        if gb["use_tanh"]:
            X_bg_s = soft_tanh_clip(X_bg_s, scale=3.0).astype(np.float32, copy=False)

    X_tree = np.hstack([X_odd, X_bg]) if (bg_mode in ("tree_only", "tree_krr") and X_bg is not None) else X_odd
    X_krr_in = np.hstack([X_odd_s, X_bg_s]) if (bg_mode == "tree_krr" and X_bg_s is not None) else X_odd_s

    fams = set(gb["fams"])
    out: dict[str, np.ndarray] = {}
    if "lin_reg" in fams:
        out["lin_reg"] = 0.5 * (gb["ridge_lo"].predict(X_odd_s) + gb["ridge_hi"].predict(X_odd_s))
    if "cls_bt" in fams:
        bt_s = gb["logreg_bt"].decision_function(X_odd_s) if gb.get("logreg_bt") is not None else np.zeros(len(va_g))
        unb_s = gb["logreg_unb"].decision_function(X_odd_s) if gb.get("logreg_unb") is not None else np.zeros(len(va_g))
        out["cls_bt"] = 0.5 * (bt_s + unb_s)
    if "krr_nys" in fams:
        if gb.get("nys") is not None and gb.get("nys_ridge") is not None:
            X_nys = gb["nys"].transform(X_krr_in).astype(np.float32, copy=False)
            out["krr_nys"] = gb["nys_ridge"].predict(X_nys)
        else:
            out["krr_nys"] = np.zeros(len(va_g))
    if "lgb_reg" in fams:
        out["lgb_reg"] = gb["lgb_reg"].predict(X_tree)
    if "xgb_reg" in fams:
        out["xgb_reg"] = gb["xgb_reg"].predict(xgb.DMatrix(X_tree))
    if "lgb_cls" in fams:
        if gb.get("lgb_cls") is not None:
            p = np.clip(gb["lgb_cls"].predict(X_tree), 1e-4, 1.0 - 1e-4)
            out["lgb_cls"] = logit(p)
        else:
            out["lgb_cls"] = np.zeros(len(va_g))
    if "catboost" in fams:
        out["catboost"] = gb["catboost"].predict(X_tree) if gb.get("catboost") is not None else np.zeros(len(va_g))
    if "mlp" in fams:
        out["mlp"] = gb["mlp"].predict(X_krr_in) if gb.get("mlp") is not None else np.zeros(len(va_g))
    return out


def _predict_v33_duals(bundle: Mapping[str, Any], va_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[tuple[str, str], np.ndarray]]:
    va = add_view_group_columns(va_df).reset_index(drop=True)
    fw = bundle["family_weights"]
    enabled_fams = set(fw.keys())
    duals: dict[tuple[str, str], np.ndarray] = {}
    for vtag in bundle["views"]:
        grp_col, _ = VIEW_GROUPS[vtag]
        models_v = bundle["view_models"][vtag]
        fb_v = bundle["fallback_models"][vtag]
        raw = {f: np.zeros(len(va), dtype=float) for f in enabled_fams}
        for gname, va_g in va.groupby(grp_col, sort=False):
            gb = models_v.get(gname)
            if gb is None:
                gb = fb_v.get(str(va_g["mcat"].iloc[0]))
            if gb is None:
                continue
            pred = _predict_v33_group(gb, va_g)
            loc = va_g.index.values
            for fam, arr in pred.items():
                raw[fam][loc] = arr
        # 严格反对称对偶去噪：g(x_o, c) = [f(x_o, c) - f(-x_o, c)] / 2
        for fam in fw:
            duals[(vtag, fam)] = add_dual_arr(va, raw[fam])
    return va, duals


def fit_v33_bundle(
    tr_df: pd.DataFrame,
    feature_cols: list[str],
    dom_dict: Mapping[str, list[str]],
    *,
    views: tuple[str, ...] = VIEWS,
    family_weights: Mapping[str, float] = EQUAL_6FAM,
    ref_round: float | None = None,
    decay: float = 1.0,
    si_pow: float = 0.50,
    use_tanh: bool = True,
    zpen_gamma: float = 0.30,
    seed: int = 42,
    match_weight_mode: str = "none",
    bg_mode: str = "none",
    hpo: Mapping[str, Any] | None = None,
    fit_ref_scales: bool = True,
    needed_groups: Mapping[str, set[Any]] | None = None,
    return_cal_duals: bool = False,
    det_cache: dict[tuple, dict[str, Any]] | None = None,
    cache_scope: str = "main",
) -> dict[str, Any]:
    """训练单个 V3.3 扩展模型包，保持与生产 fit_v2_bundle 完全一致的多视角与冻结标尺逻辑。"""
    hpo_dict = dict(hpo or {})
    tr = add_view_group_columns(tr_df).reset_index(drop=True)
    fw = {k: float(v) for k, v in family_weights.items() if float(v) > 0}
    fams_sorted = sorted(fw.keys())
    if ref_round is None:
        ref_round = float(tr["rel_round"].max()) + 1.0

    # 收集去重训练组任务
    unique_tasks: dict[tuple, tuple[pd.DataFrame, list[str]]] = {}
    view_specs: dict[str, list[tuple[Any, tuple]]] = {}
    fb_specs: dict[str, list[tuple[str, tuple]]] = {}
    mc_cache: dict[str, pd.DataFrame] = {}

    for vtag in views:
        grp_col, use_dom = VIEW_GROUPS[vtag]
        specs: list[tuple[Any, tuple]] = []
        seen: set[Any] = set()
        for gname, tr_g in tr.groupby(grp_col, sort=False):
            seen.add(gname)
            mc = str(tr_g["mcat"].iloc[0])
            if len(tr_g) < 80:
                if mc not in mc_cache:
                    mc_cache[mc] = tr[tr["mcat"] == mc]
                tr_use = mc_cache[mc]
            else:
                tr_use = tr_g
            cols = list(dom_dict[mc] if (use_dom and mc in dom_dict) else feature_cols)
            ckey = (tuple(int(i) for i in tr_use.index), tuple(cols))
            if ckey not in unique_tasks:
                unique_tasks[ckey] = (tr_use, cols)
            specs.append((gname, ckey))
        view_specs[vtag] = specs

        need_fb: set[str] = set()
        if needed_groups is not None and vtag in needed_groups:
            for g_va, mc_va in needed_groups[vtag]:
                if g_va not in seen:
                    need_fb.add(str(mc_va))
        fb_list: list[tuple[str, tuple]] = []
        for mc_s in sorted(need_fb):
            if mc_s not in mc_cache:
                mc_cache[mc_s] = tr[tr["mcat"] == mc_s]
            if len(mc_cache[mc_s]) == 0:
                continue
            cols = list(dom_dict[mc_s] if (use_dom and mc_s in dom_dict) else feature_cols)
            ckey = (tuple(int(i) for i in mc_cache[mc_s].index), tuple(cols))
            if ckey not in unique_tasks:
                unique_tasks[ckey] = (mc_cache[mc_s], cols)
            fb_list.append((mc_s, ckey))
        fb_specs[vtag] = fb_list

    # 逐唯一组准备特征并拟合模型族（随用随释，极低内存峰值）
    fitted_groups: dict[tuple, dict[str, Any]] = {}
    for ckey, (tr_use, cols) in unique_tasks.items():
        X_odd = make_pair_diff(tr_use, cols).astype(np.float32, copy=False)
        y_tr = tr_use["unit"].to_numpy(dtype=np.float32)
        y_win = tr_use["y_win"].to_numpy(dtype=int)
        y_unb = tr_use["y_unb"].to_numpy(dtype=int)
        dec_mask = tr_use["y_push"].to_numpy() == 0
        rel_rounds = tr_use["rel_round"].to_numpy()

        sc = StandardScaler()
        X_odd_s = sc.fit_transform(X_odd).astype(np.float32, copy=False)
        if use_tanh:
            X_odd_s = soft_tanh_clip(X_odd_s, scale=3.0).astype(np.float32, copy=False)

        X_bg = _build_even_bg_matrix(tr_use) if bg_mode != "none" else None
        bg_sc = None
        X_bg_s = None
        if bg_mode == "tree_krr" and X_bg is not None:
            bg_sc = StandardScaler()
            X_bg_s = bg_sc.fit_transform(X_bg).astype(np.float32, copy=False)
            if use_tanh:
                X_bg_s = soft_tanh_clip(X_bg_s, scale=3.0).astype(np.float32, copy=False)

        sw = _compute_sample_weights(tr_use, rel_rounds, ref_round, decay, match_weight_mode)
        ratio = max(0.45, (float(len(X_odd)) / 2000.0) ** si_pow) if si_pow > 0 else 1.0
        n_matches = int(tr_use["match_id"].nunique())
        # 时间升序索引（供 CatBoost has_time=True 使用）
        if "catboost" in fw:
            time_order = np.lexsort((tr_use["match_id"].to_numpy(dtype=np.int64), rel_rounds))
        else:
            time_order = np.empty(0, dtype=np.int64)

        gb: dict[str, Any] = {
            "cols": cols, "scaler": sc, "bg_scaler": bg_sc,
            "use_tanh": use_tanh, "bg_mode": bg_mode, "fams": fams_sorted,
        }
        for fam in fams_sorted:
            # lin_reg / cls_bt 完全不依赖随机种子，同窗双 seed 直接复用以提速约 25-30%
            dkey = (cache_scope, ckey, fam) if (det_cache is not None and fam in ("lin_reg", "cls_bt")) else None
            if dkey is not None and dkey in det_cache:
                gb.update(det_cache[dkey])
            else:
                fitted_fam = _fit_v33_family(
                    fam, X_odd, X_odd_s, X_bg, X_bg_s,
                    y_tr, y_win, y_unb, dec_mask, sw, ratio, n_matches,
                    time_order, seed, bg_mode, hpo_dict,
                )
                if dkey is not None:
                    det_cache[dkey] = fitted_fam
                gb.update(fitted_fam)
        fitted_groups[ckey] = gb

    view_models = {vtag: {gname: fitted_groups[ckey] for gname, ckey in view_specs[vtag]} for vtag in views}
    fallback_models = {vtag: {mc_s: fitted_groups[ckey] for mc_s, ckey in fb_specs[vtag]} for vtag in views}
    result: dict[str, Any] = {
        "views": tuple(views),
        "family_weights": fw,
        "decay": float(decay),
        "zpen_gamma": float(zpen_gamma),
        "mkt_zcal": False,
        "view_models": view_models,
        "fallback_models": fallback_models,
    }
    del tr, unique_tasks, mc_cache, fitted_groups

    if fit_ref_scales and len(tr_df) >= 20 and tr_df["rel_round"].nunique() >= 2:
        head, tail, rounds, cut = _ref_scale_split(tr_df)
        if len(head) >= 20 and len(tail) >= 2:
            tail_g = add_view_group_columns(tail).reset_index(drop=True)
            head_g = add_view_group_columns(head)
            cal_needed: dict[str, set[Any]] = {}
            for vtag in views:
                grp_col, _ = VIEW_GROUPS[vtag]
                seen = set(head_g[grp_col].dropna().unique())
                cal_needed[vtag] = {
                    (gname, str(grp["mcat"].iloc[0]))
                    for gname, grp in tail_g.groupby(grp_col, sort=False)
                    if gname not in seen
                }
            calibrator = fit_v33_bundle(
                head, feature_cols, dom_dict,
                views=views, family_weights=fw, ref_round=float(head["rel_round"].max()) + 1.0,
                decay=decay, si_pow=si_pow, use_tanh=use_tanh, zpen_gamma=0.0,
                seed=seed, match_weight_mode=match_weight_mode, bg_mode=bg_mode,
                hpo=hpo_dict, fit_ref_scales=False, needed_groups=cal_needed,
                det_cache=det_cache, cache_scope=f"{cache_scope}_cal",
            )
            tail_prep, raw_duals = _predict_v33_duals(calibrator, tail)
            result["ref_scales"] = compute_ref_scales_from_duals(
                tail_prep, raw_duals, views, fw, cal_rounds=rounds[rounds > cut]
            )
            if return_cal_duals:
                result["_cal_tail_df"] = tail_prep
                result["_cal_tail_duals"] = raw_duals
            del calibrator
    if fit_ref_scales and "ref_scales" not in result:
        result["ref_scales"] = {
            "view_family_sd": {f"{v}|{f}": 1.0 for v in views for f in fw},
            "zpen_grp_sd": {}, "zpen_sd": 1.0, "mkt_zcal_stats": {},
            "scale_basis": "cold_start_identity", "cal_rounds": [], "cal_rows": 0,
        }
    return result


def predict_v33_bundle(
    bundle: Mapping[str, Any],
    va_df: pd.DataFrame,
    *,
    return_duals: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[tuple[str, str], np.ndarray]]:
    va, duals = _predict_v33_duals(bundle, va_df)
    scores = combine_view_family_duals(
        va, duals, bundle["views"], bundle["family_weights"],
        ref_scales=bundle.get("ref_scales"),
        zpen_gamma=float(bundle.get("zpen_gamma", 0.30)),
        mkt_zcal=False,
        return_bundle=False,
    )
    if return_duals:
        return scores, duals
    return scores


# ---------------------------------------------------------------------------
# 数据加载（严格对齐生产口径：opening_covered=True + all_20 + float32 瘦身）
# ---------------------------------------------------------------------------
def _load_track_dataset(track: str) -> tuple[pd.DataFrame, list[str], dict[str, list[str]], float]:
    meta_cols = [
        *KEY, "pair_id", "season", "league", "kickoff_utc", "rel_round",
        "mcat", "kind", "market", "is_half", "is_star", "hk_odds", "unit",
        "y_win", "y_unb", "y_push", "pool_tag", "opening_covered",
        "cutoff_1900_utc", "live_cutoff_utc", "available_at", "actual_end_at",
        "label_available_at", "team_played_min", "season_round",
        *BG_DIRECT_COLS, *BG_ABS_COLS,
    ]
    if track == "early":
        fcols = list(V3_1_EARLY_CLEAN_CORE)
        dom = {k: list(v) for k, v in V3_1_CLEAN_DOM.items()}
        decay = 1.0
        p_path = DATASETS_DIR / "big5_v32_early1900_dataset.parquet"
        schema = set(pq.read_schema(p_path).names)
        need = sorted(set(meta_cols) | set(fcols) | {c for v in dom.values() for c in v})
        df = pd.read_parquet(p_path, columns=[c for c in need if c in schema], use_threads=False)
    else:
        fcols = list(V3_2_LIVE_CLEAN_CORE)
        dom = {k: list(v) for k, v in V3_2_LIVE_CLEAN_DOM.items()}
        decay = 0.991
        p_path = DATASETS_DIR / "big5_v32_live_t20_dataset.parquet"
        schema = set(pq.read_schema(p_path).names)
        base_fcols = [c for c in fcols if c in schema]
        dom_base = [c for v in dom.values() for c in v if c in schema]
        need = sorted(set(meta_cols) | set(base_fcols) | set(dom_base))
        df = pd.read_parquet(p_path, columns=[c for c in need if c in schema], use_threads=False)
        st = pd.read_parquet(
            DATASETS_DIR / "big5_v32_s_tier_live_cols.parquet",
            columns=[*KEY, *S_TIER_NEW],
            use_threads=False,
        )
        df["match_id"] = pd.to_numeric(df["match_id"], errors="raise").astype(np.int64)
        st["match_id"] = pd.to_numeric(st["match_id"], errors="raise").astype(np.int64)
        st = st.loc[st["line"].notna()].drop_duplicates(list(KEY))
        df = df.merge(st, on=list(KEY), how="left", sort=False, validate="one_to_one")
        for col in S_TIER_NEW:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        del st

    if "opening_covered" in df.columns:
        df = df.loc[df["opening_covered"].eq(True)].copy()
    df = filter_pool(df, "all_20").reset_index(drop=True)
    df["match_id"] = pd.to_numeric(df["match_id"], errors="raise").astype(np.int64)
    df["season"] = df["season"].astype(str)

    # 严格赛前时间列（与 run_v32_l3_pk.py 一字不差）
    ko = pd.to_datetime(df["kickoff_utc"], format="mixed", utc=True, errors="coerce")
    if track == "early" and "cutoff_1900_utc" in df.columns:
        dec = pd.to_datetime(df["cutoff_1900_utc"], format="mixed", utc=True, errors="coerce")
    else:
        dec = ko - pd.Timedelta(minutes=20)
        if "live_cutoff_utc" in df.columns:
            exp = pd.to_datetime(df["live_cutoff_utc"], format="mixed", utc=True, errors="coerce")
            dec = exp.where(exp.notna(), dec)
    df["decision_as_of_utc"] = dec.fillna(ko - pd.Timedelta(minutes=20))
    df["window_month"] = ko.dt.strftime("%Y-%m")

    mature = ko + BUFFER
    for col in ("available_at", "actual_end_at", "label_available_at"):
        if col in df.columns:
            exp = pd.to_datetime(df[col], format="mixed", utc=True, errors="coerce")
            mature = mature.where(exp.isna() | mature.ge(exp), exp)
    df["label_available_at"] = mature

    # 预计算同场盘口数对数（纯盘口目录结构，不涉赛果）
    m_cnt = df.groupby("match_id")["match_id"].transform("count").to_numpy(dtype=np.float32)
    df["_match_rows_log"] = np.log1p(m_cnt)

    # float64 -> float32 瘦身，防止多进程内存溢出
    for col in df.select_dtypes(include=["float64"]).columns:
        if col not in ("line", "hk_odds", "unit", "rel_round"):
            df[col] = df[col].astype(np.float32)
    gc.collect()
    return df, fcols, dom, decay


def _init_worker(track: str) -> None:
    _set_below_normal()
    df, fcols, dom, decay = _load_track_dataset(track)
    _W.clear()
    _W["df"] = df
    _W["fcols"] = fcols
    _W["dom"] = dom
    _W["decay"] = decay
    _W["track"] = track
    _W["labelled"] = df[["unit", "y_win", "y_unb", "y_push", "rel_round"]].notna().all(axis=1)


# ---------------------------------------------------------------------------
# L2（4 窗）与 L3（36 窗）Worker 执行单元（全部自带文件级断点续跑）
# ---------------------------------------------------------------------------
def _extract_meta_out(va: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in (
        "match_id", "season", "league", "kickoff_utc", "window_month",
        "mcat", "kind", "market_key", "market", "side_tag", "is_star", "is_half",
        "pool_tag", "line", "hk_odds", "unit", "y_win", "y_unb", "y_push",
        "pair_id", "team_played_min",
    ) if c in va.columns]
    return va[cols].copy()


def _needed_groups_map(va: pd.DataFrame) -> dict[str, set[Any]]:
    va_g = add_view_group_columns(va)
    out: dict[str, set[Any]] = {}
    for vtag in VIEWS:
        grp_col, _ = VIEW_GROUPS[vtag]
        out[vtag] = {(gname, str(grp["mcat"].iloc[0])) for gname, grp in va_g.groupby(grp_col, sort=False)}
    return out


def _run_l2_standard_task(task: tuple[str, str, dict[str, Any], bool]) -> tuple[str, str, float, bool]:
    """运行单个 L2（整季验证）6 族任务；当 save_duals=True 时额外落盘 6 族 raw_duals 供 E2 零重训复用。"""
    season, cfg_name, cfg, save_duals = task
    track = _W["track"]
    ckpt_oof = CKPT_L2_DIR / track / cfg_name / f"{season}.parquet"
    ckpt_duals = CKPT_L2_DIR / track / cfg_name / f"{season}_duals.npz"
    ckpt_scales = CKPT_L2_DIR / track / cfg_name / f"{season}_scales.pkl"
    if ckpt_oof.is_file() and (not save_duals or (ckpt_duals.is_file() and ckpt_scales.is_file())):
        return season, cfg_name, 0.0, True

    t0 = time.monotonic()
    df: pd.DataFrame = _W["df"]
    fcols: list[str] = _W["fcols"]
    dom: dict[str, list[str]] = _W["dom"]
    decay: float = _W["decay"]

    va_mask = df["season"].eq(season)
    va = df.loc[va_mask].reset_index(drop=True)
    cutoff = va["decision_as_of_utc"].min()
    tr = df.loc[df["label_available_at"].le(cutoff) & _W["labelled"]].reset_index(drop=True)

    ref_round = float(va["rel_round"].min()) if len(va) else float(tr["rel_round"].max()) + 1.0
    needed = _needed_groups_map(va)
    mw_mode = str(cfg.get("match_weight_mode", "none"))
    bg_mode = str(cfg.get("bg_mode", "none"))
    hpo = dict(cfg.get("hpo", {}))
    # 支持把 E2 获胜新族组合进标准多族（供 COMBO / L3 使用）
    fw = dict(cfg.get("family_weights", EQUAL_6FAM))

    preds = []
    duals_save: dict[str, np.ndarray] = {}
    scales_save: dict[str, Any] = {}
    det_cache: dict[tuple, dict[str, Any]] = {}
    for seed in SEEDS:
        bundle = fit_v33_bundle(
            tr, fcols, dom, views=VIEWS, family_weights=fw,
            ref_round=ref_round, decay=decay, seed=seed,
            match_weight_mode=mw_mode, bg_mode=bg_mode, hpo=hpo,
            fit_ref_scales=True, needed_groups=needed, det_cache=det_cache,
        )
        if save_duals:
            sc, duals = predict_v33_bundle(bundle, va, return_duals=True)
            preds.append(sc)
            for (vtag, fam), arr in duals.items():
                duals_save[f"s{seed}__{vtag}__{fam}"] = arr.astype(np.float32)
            scales_save[str(seed)] = {
                "view_family_sd": bundle["ref_scales"]["view_family_sd"],
                "zpen_grp_sd": bundle["ref_scales"].get("zpen_grp_sd", {}),
                "zpen_sd": bundle["ref_scales"].get("zpen_sd", 1.0),
            }
        else:
            preds.append(predict_v33_bundle(bundle, va))
        del bundle
    det_cache.clear()

    out = _extract_meta_out(va)
    out["score"] = np.mean(preds, axis=0)
    _atomic_parquet(ckpt_oof, out)
    if save_duals:
        _atomic_npz(ckpt_duals, duals_save)
        _atomic_pkl(ckpt_scales, scales_save)
    del tr, va, out, preds
    gc.collect()
    return season, cfg_name, time.monotonic() - t0, False


def _run_l2_newfam_task(task: tuple[str, str, dict[str, Any]]) -> tuple[str, str, float, bool]:
    """运行 E2 单新族（CatBoost / MLP）4 窗拟合，保存该新族的 raw_duals 与冻结标尺，供零重训扫描 alpha。"""
    season, cfg_name, cfg = task
    track = _W["track"]
    ckpt_duals = CKPT_L2_DIR / track / cfg_name / f"{season}_duals.npz"
    ckpt_scales = CKPT_L2_DIR / track / cfg_name / f"{season}_scales.pkl"
    if ckpt_duals.is_file() and ckpt_scales.is_file():
        return season, cfg_name, 0.0, True

    t0 = time.monotonic()
    df: pd.DataFrame = _W["df"]
    fcols: list[str] = _W["fcols"]
    dom: dict[str, list[str]] = _W["dom"]
    decay: float = _W["decay"]

    va = df.loc[df["season"].eq(season)].reset_index(drop=True)
    cutoff = va["decision_as_of_utc"].min()
    tr = df.loc[df["label_available_at"].le(cutoff) & _W["labelled"]].reset_index(drop=True)
    ref_round = float(va["rel_round"].min()) if len(va) else float(tr["rel_round"].max()) + 1.0
    needed = _needed_groups_map(va)
    new_fam = str(cfg["new_fam"])
    hpo = dict(cfg.get("hpo", {}))

    duals_save: dict[str, np.ndarray] = {}
    scales_save: dict[str, Any] = {}
    for seed in SEEDS:
        bundle = fit_v33_bundle(
            tr, fcols, dom, views=VIEWS, family_weights={new_fam: 1.0},
            ref_round=ref_round, decay=decay, seed=seed,
            match_weight_mode="none", bg_mode="none", hpo=hpo,
            fit_ref_scales=True, needed_groups=needed,
        )
        _, duals = predict_v33_bundle(bundle, va, return_duals=True)
        for (vtag, fam), arr in duals.items():
            duals_save[f"s{seed}__{vtag}__{fam}"] = arr.astype(np.float32)
        scales_save[str(seed)] = {
            "view_family_sd": bundle["ref_scales"]["view_family_sd"],
        }
        del bundle

    _atomic_npz(ckpt_duals, duals_save)
    _atomic_pkl(ckpt_scales, scales_save)
    del tr, va
    gc.collect()
    return season, cfg_name, time.monotonic() - t0, False


def _run_l3_month_task(task: tuple[str, str, str, dict[str, Any]]) -> tuple[str, str, str, float, bool]:
    """运行单个 L3（36 窗月度滚动）子任务，支持断点续跑。"""
    season, month, cfg_name, cfg = task
    track = _W["track"]
    ckpt_path = CKPT_L3_DIR / track / cfg_name / f"{season}_{month}.parquet"
    if ckpt_path.is_file():
        return season, month, cfg_name, 0.0, True

    t0 = time.monotonic()
    df: pd.DataFrame = _W["df"]
    fcols: list[str] = _W["fcols"]
    dom: dict[str, list[str]] = _W["dom"]
    decay: float = _W["decay"]

    va_mask = df["season"].eq(season) & df["window_month"].eq(month)
    va = df.loc[va_mask].reset_index(drop=True)
    if va.empty:
        return season, month, cfg_name, 0.0, False
    cutoff = va["decision_as_of_utc"].min()
    tr = df.loc[df["label_available_at"].le(cutoff) & _W["labelled"]].reset_index(drop=True)
    if tr.empty:
        return season, month, cfg_name, 0.0, False

    ref_round = float(va["rel_round"].min())
    needed = _needed_groups_map(va)
    mw_mode = str(cfg.get("match_weight_mode", "none"))
    bg_mode = str(cfg.get("bg_mode", "none"))
    hpo = dict(cfg.get("hpo", {}))
    fw = dict(cfg.get("family_weights", EQUAL_6FAM))

    preds = []
    det_cache: dict[tuple, dict[str, Any]] = {}
    for seed in SEEDS:
        bundle = fit_v33_bundle(
            tr, fcols, dom, views=VIEWS, family_weights=fw,
            ref_round=ref_round, decay=decay, seed=seed,
            match_weight_mode=mw_mode, bg_mode=bg_mode, hpo=hpo,
            fit_ref_scales=True, needed_groups=needed, det_cache=det_cache,
        )
        preds.append(predict_v33_bundle(bundle, va))
        del bundle
    det_cache.clear()

    out = _extract_meta_out(va)
    out["score"] = np.mean(preds, axis=0)
    _atomic_parquet(ckpt_path, out)
    del tr, va, out, preds
    gc.collect()
    return season, month, cfg_name, time.monotonic() - t0, False


# ---------------------------------------------------------------------------
# E2 零重训融合重放（与生产 combine_view_family_duals 数学完全一致）
# ---------------------------------------------------------------------------
def _replay_e2_blend(track: str, newfam_cfg_name: str, new_fam: str, alpha: float) -> pd.DataFrame:
    """将 V32_BASE 6 族 raw_duals 与新族 raw_duals 按权重 (1-alpha)/6 与 alpha 融合并重算分数。"""
    fw = {k: (1.0 - alpha) / 6.0 for k in EQUAL_6FAM}
    fw[new_fam] = alpha
    dfs = []
    for season in TEST_SEASONS:
        base_oof = pd.read_parquet(CKPT_L2_DIR / track / "V32_BASE" / f"{season}.parquet", use_threads=False)
        base_npz = np.load(CKPT_L2_DIR / track / "V32_BASE" / f"{season}_duals.npz")
        base_sc = _load_pkl(CKPT_L2_DIR / track / "V32_BASE" / f"{season}_scales.pkl")
        new_npz = np.load(CKPT_L2_DIR / track / newfam_cfg_name / f"{season}_duals.npz")
        new_sc = _load_pkl(CKPT_L2_DIR / track / newfam_cfg_name / f"{season}_scales.pkl")

        va_prep = add_view_group_columns(base_oof).reset_index(drop=True)
        preds = []
        for seed in SEEDS:
            duals: dict[tuple[str, str], np.ndarray] = {}
            for vtag in VIEWS:
                for fam in EQUAL_6FAM:
                    duals[(vtag, fam)] = base_npz[f"s{seed}__{vtag}__{fam}"].astype(np.float64)
                duals[(vtag, new_fam)] = new_npz[f"s{seed}__{vtag}__{new_fam}"].astype(np.float64)
            merged_sd = dict(base_sc[str(seed)]["view_family_sd"])
            merged_sd.update(new_sc[str(seed)]["view_family_sd"])
            ref_scales = {
                "view_family_sd": merged_sd,
                "zpen_grp_sd": base_sc[str(seed)]["zpen_grp_sd"],
                "zpen_sd": base_sc[str(seed)]["zpen_sd"],
                "mkt_zcal_stats": {},
            }
            sc = combine_view_family_duals(
                va_prep, duals, VIEWS, fw,
                ref_scales=ref_scales, zpen_gamma=0.30, mkt_zcal=False, return_bundle=False,
            )
            preds.append(sc)
        out = base_oof.copy()
        out["score"] = np.mean(preds, axis=0)
        dfs.append(out)
    return pd.concat(dfs, ignore_index=True)


def _replay_e2_dual_newfam(track: str, cb_cfg_name: str, mlp_cfg_name: str, alpha_cb: float, alpha_mlp: float) -> pd.DataFrame:
    """零重训同时融合 CatBoost + MLP 两大异构新族。"""
    rem = 1.0 - alpha_cb - alpha_mlp
    fw = {k: rem / 6.0 for k in EQUAL_6FAM}
    fw["catboost"] = alpha_cb
    fw["mlp"] = alpha_mlp
    dfs = []
    for season in TEST_SEASONS:
        base_oof = pd.read_parquet(CKPT_L2_DIR / track / "V32_BASE" / f"{season}.parquet", use_threads=False)
        base_npz = np.load(CKPT_L2_DIR / track / "V32_BASE" / f"{season}_duals.npz")
        base_sc = _load_pkl(CKPT_L2_DIR / track / "V32_BASE" / f"{season}_scales.pkl")
        cb_npz = np.load(CKPT_L2_DIR / track / cb_cfg_name / f"{season}_duals.npz")
        cb_sc = _load_pkl(CKPT_L2_DIR / track / cb_cfg_name / f"{season}_scales.pkl")
        mlp_npz = np.load(CKPT_L2_DIR / track / mlp_cfg_name / f"{season}_duals.npz")
        mlp_sc = _load_pkl(CKPT_L2_DIR / track / mlp_cfg_name / f"{season}_scales.pkl")

        va_prep = add_view_group_columns(base_oof).reset_index(drop=True)
        preds = []
        for seed in SEEDS:
            duals: dict[tuple[str, str], np.ndarray] = {}
            for vtag in VIEWS:
                for fam in EQUAL_6FAM:
                    duals[(vtag, fam)] = base_npz[f"s{seed}__{vtag}__{fam}"].astype(np.float64)
                duals[(vtag, "catboost")] = cb_npz[f"s{seed}__{vtag}__catboost"].astype(np.float64)
                duals[(vtag, "mlp")] = mlp_npz[f"s{seed}__{vtag}__mlp"].astype(np.float64)
            merged_sd = dict(base_sc[str(seed)]["view_family_sd"])
            merged_sd.update(cb_sc[str(seed)]["view_family_sd"])
            merged_sd.update(mlp_sc[str(seed)]["view_family_sd"])
            ref_scales = {
                "view_family_sd": merged_sd,
                "zpen_grp_sd": base_sc[str(seed)]["zpen_grp_sd"],
                "zpen_sd": base_sc[str(seed)]["zpen_sd"],
                "mkt_zcal_stats": {},
            }
            sc = combine_view_family_duals(
                va_prep, duals, VIEWS, fw,
                ref_scales=ref_scales, zpen_gamma=0.30, mkt_zcal=False, return_bundle=False,
            )
            preds.append(sc)
        out = base_oof.copy()
        out["score"] = np.mean(preds, axis=0)
        dfs.append(out)
    return pd.concat(dfs, ignore_index=True)


# ---------------------------------------------------------------------------
# 14 列单行固定模板评估器 + Real_Asian + 分品类 + 低方差 IC + S2 双轨策略
# ---------------------------------------------------------------------------
def _active_weeks(df: pd.DataFrame) -> int:
    sday = pd.to_datetime(wave4._sale_day(df))
    iso = sday.dt.isocalendar()
    return max(1, int(iso[["year", "week"]].drop_duplicates().shape[0]))


def _mcat_mix(picks: pd.DataFrame) -> str:
    n = len(picks)
    if n == 0:
        return "0.0% / 0.0% / 0.0%"
    vc = picks["mcat"].astype(str).value_counts()
    return f"{vc.get('goal', 0)/n*100:.1f}% / {vc.get('corner', 0)/n*100:.1f}% / {vc.get('card', 0)/n*100:.1f}%"


def _eval_oof_full(oof: pd.DataFrame, name: str) -> dict[str, Any]:
    """按 14 列单行固定模板（18 池 + 前 4 轮停推）及辅助指标（Real_Asian/分品类/IC）评估 OOF。"""
    df = oof.copy()
    df["round_no"] = pd.to_numeric(df["team_played_min"], errors="coerce") + 1
    p18 = b0_eval._pool_rows(df, "excl_corner_hcap")
    dev_weeks = _active_weeks(p18.loc[p18["season"].isin(DEV_SEASONS)])

    pk18 = b0_eval._choose(p18, 1.8, min_hk=0.76)
    pk18_r5 = pk18.loc[pk18["round_no"].ge(5)]
    dev_pk = pk18_r5.loc[pk18_r5["season"].isin(DEV_SEASONS)]
    ref_pk = pk18_r5.loc[pk18_r5["season"].eq(REF_SEASON)]

    md = wave4._pk_metrics(dev_pk)
    mr = wave4._pk_metrics(ref_pk)

    # 分品类实水 PnL（校验是否拖累罚牌或真补强角/球）
    mcat_pnl = {}
    for mc in ("card", "corner", "goal"):
        sub = dev_pk.loc[dev_pk["mcat"].astype(str).eq(mc)]
        mcat_pnl[mc] = float(wave4._pk_metrics(sub)["pnl_sum"]) if len(sub) else 0.0

    # Real_Asian（10 真实亚盘）R5+ 辅助核验
    pra = b0_eval._pool_rows(df, "Real_Asian")
    pkra = b0_eval._choose(pra, 1.8, min_hk=0.76)
    pkra_dev = pkra.loc[pkra["round_no"].ge(5) & pkra["season"].isin(DEV_SEASONS)]
    mra = wave4._pk_metrics(pkra_dev)

    # 低方差预测排序指标：Dev 18 池 R5+ 全量正分行的 Spearman IC（抗厚噪声 PnL 过拟合）
    p18_dev_r5 = p18.loc[p18["season"].isin(DEV_SEASONS) & p18["round_no"].ge(5) & p18["unit"].notna()]
    pos_sub = p18_dev_r5.loc[p18_dev_r5["score"] > 0]
    ic_val = float(spearmanr(pos_sub["score"], pos_sub["unit"]).statistic) if len(pos_sub) > 20 else 0.0
    if not np.isfinite(ic_val):
        ic_val = 0.0

    # 三季单季实水（检验稳定性）
    season_pnls = {}
    for s in DEV_SEASONS:
        season_pnls[s] = round(float(wave4._pk_metrics(dev_pk.loc[dev_pk["season"].eq(s)])["pnl_sum"]), 2)

    return {
        "name": name,
        "bets": int(md["bets"]),
        "wpw": round(float(md["bets"]) / dev_weeks, 2),
        "mix": _mcat_mix(dev_pk),
        "unbeaten_pct": round(float(md["unbeaten_pct"]), 2),
        "win_dec_pct": round(float(md["win_dec_pct"]), 2),
        "unit_sum": round(float(md["unit_sum"]), 1),
        "unit_dd": round(float(md["sale_day_unit_dd"]), 1),
        "pnl_sum": round(float(md["pnl_sum"]), 2),
        "pnl_dd": round(float(md["sale_day_pnl_dd"]), 2),
        "roi_pct": round(float(md["roi_pct"]), 2),
        "bet_streak": int(md["longest_losing_bet_streak"]),
        "day_streak": int(md["longest_losing_sale_days"]),
        "ref_unit": round(float(mr["unit_sum"]), 1),
        "ref_pnl": round(float(mr["pnl_sum"]), 2),
        "ra_pnl": round(float(mra["pnl_sum"]), 2),
        "ra_roi": round(float(mra["roi_pct"]), 2),
        "ra_dd": round(float(mra["sale_day_pnl_dd"]), 2),
        "card_pnl": round(mcat_pnl["card"], 2),
        "corner_pnl": round(mcat_pnl["corner"], 2),
        "goal_pnl": round(mcat_pnl["goal"], 2),
        "pos_ic": round(ic_val, 4),
        "season_pnls": season_pnls,
    }


def _eval_s2_combined(early_oof: pd.DataFrame, live_oof: pd.DataFrame, name: str) -> dict[str, Any]:
    """按线上现役 S2 策略评估双轨联合表现（前 4 轮停推 + 剔除临场纯新晋，保留双轮确认与同场换盘）。"""
    e = early_oof.copy()
    l = live_oof.copy()
    e["round_no"] = pd.to_numeric(e["team_played_min"], errors="coerce") + 1
    l["round_no"] = pd.to_numeric(l["team_played_min"], errors="coerce") + 1
    p18_e = b0_eval._pool_rows(e, "excl_corner_hcap")
    p18_l = b0_eval._pool_rows(l, "excl_corner_hcap")
    dev_weeks = _active_weeks(p18_l.loc[p18_l["season"].isin(DEV_SEASONS)])

    pk_e = b0_eval._choose(p18_e, 1.8, min_hk=0.76)
    pk_e = pk_e.loc[pk_e["round_no"].ge(5)]
    pk_l = b0_eval._choose(p18_l, 1.8, min_hk=0.76)
    pk_l = pk_l.loc[pk_l["round_no"].ge(5)]

    # S2 规则：只打早盘已入选比赛在临场仍入选的单（双轮确认 + 同场换盘），剔除临场纯新晋
    early_matches = set(pk_e["match_id"].astype(np.int64).unique())
    pk_s2 = pk_l.loc[pk_l["match_id"].astype(np.int64).isin(early_matches)].copy()

    dev_pk = pk_s2.loc[pk_s2["season"].isin(DEV_SEASONS)]
    ref_pk = pk_s2.loc[pk_s2["season"].eq(REF_SEASON)]
    md = wave4._pk_metrics(dev_pk)
    mr = wave4._pk_metrics(ref_pk)
    return {
        "name": name,
        "bets": int(md["bets"]),
        "wpw": round(float(md["bets"]) / dev_weeks, 2),
        "mix": _mcat_mix(dev_pk),
        "unbeaten_pct": round(float(md["unbeaten_pct"]), 2),
        "win_dec_pct": round(float(md["win_dec_pct"]), 2),
        "unit_sum": round(float(md["unit_sum"]), 1),
        "unit_dd": round(float(md["sale_day_unit_dd"]), 1),
        "pnl_sum": round(float(md["pnl_sum"]), 2),
        "pnl_dd": round(float(md["sale_day_pnl_dd"]), 2),
        "roi_pct": round(float(md["roi_pct"]), 2),
        "bet_streak": int(md["longest_losing_bet_streak"]),
        "day_streak": int(md["longest_losing_sale_days"]),
        "ref_unit": round(float(mr["unit_sum"]), 1),
        "ref_pnl": round(float(mr["pnl_sum"]), 2),
    }


def _fmt_console_row(m: dict[str, Any]) -> str:
    return (
        f"  {m['name']:24s} | bets={m['bets']:4d} wpw={m['wpw']:5.2f} mix={m['mix']:20s} "
        f"| unb={m['unbeaten_pct']:5.2f}% win={m['win_dec_pct']:5.2f}% "
        f"unit={m['unit_sum']:+6.1f} u_dd={m['unit_dd']:4.1f} "
        f"pnl={m['pnl_sum']:+6.2f} p_dd={m['pnl_dd']:5.2f} roi={m['roi_pct']:+5.2f}% "
        f"b_s={m['bet_streak']:2d} d_s={m['day_streak']:2d} | 26-27_u={m['ref_unit']:+5.1f} "
        f"| RA={m.get('ra_pnl', 0):+6.2f} IC={m.get('pos_ic', 0):.4f} "
        f"(牌{m.get('card_pnl', 0):+.1f}/角{m.get('corner_pnl', 0):+.1f}/球{m.get('goal_pnl', 0):+.1f})"
    )


def _format_14col_md_table(rows: list[dict[str, Any]]) -> str:
    """严格按 14 列单行固定模板输出 Markdown 表格（零括号混排、零假设返水、最佳亮点加粗）。"""
    header = (
        "| 方案 / 版本 | 注数 | 周均单数 | 球 / 角 / 牌占比 | 不败率 | 去走胜率 | 纯 unit | 纯 unit 回撤 "
        "| 实水 PnL | 实水回撤 | 实际 ROI | 最长连黑单 | 最长连亏日 | 2026-27 纯 unit |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    if not rows:
        return header
    best_unb = max(r["unbeaten_pct"] for r in rows)
    best_win = max(r["win_dec_pct"] for r in rows)
    best_u = max(r["unit_sum"] for r in rows)
    best_udd = min(r["unit_dd"] for r in rows)
    best_pnl = max(r["pnl_sum"] for r in rows)
    best_pdd = min(r["pnl_dd"] for r in rows)
    best_roi = max(r["roi_pct"] for r in rows)
    best_bs = min(r["bet_streak"] for r in rows)
    best_ds = min(r["day_streak"] for r in rows)
    best_ref = max(r["ref_unit"] for r in rows)

    def _b(val_str: str, is_best: bool) -> str:
        return f"**{val_str}**" if is_best else val_str

    lines = [header]
    for r in rows:
        name_cell = f"**{r['name']}**" if r["pnl_sum"] == best_pnl else r["name"]
        s_unb = f"{r['unbeaten_pct']:.2f}%"
        s_win = f"{r['win_dec_pct']:.2f}%"
        s_u = f"{r['unit_sum']:+.1f}"
        s_udd = f"{r['unit_dd']:.1f}"
        s_pnl = f"{r['pnl_sum']:+.2f}u"
        s_pdd = f"{r['pnl_dd']:.2f}u"
        s_roi = f"{r['roi_pct']:.2f}%"
        s_bs = str(r["bet_streak"])
        s_ds = str(r["day_streak"])
        s_ref = f"{r['ref_unit']:+.1f}"
        lines.append(
            f"| {name_cell} | {r['bets']} | {r['wpw']:.2f} | {r['mix']} "
            f"| {_b(s_unb, r['unbeaten_pct'] == best_unb)} "
            f"| {_b(s_win, r['win_dec_pct'] == best_win)} "
            f"| {_b(s_u, r['unit_sum'] == best_u)} "
            f"| {_b(s_udd, r['unit_dd'] == best_udd)} "
            f"| {_b(s_pnl, r['pnl_sum'] == best_pnl)} "
            f"| {_b(s_pdd, r['pnl_dd'] == best_pdd)} "
            f"| {_b(s_roi, r['roi_pct'] == best_roi)} "
            f"| {_b(s_bs, r['bet_streak'] == best_bs)} "
            f"| {_b(s_ds, r['day_streak'] == best_ds)} "
            f"| {_b(s_ref, r['ref_unit'] == best_ref)} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 阶段 0：轻量单窗冒烟与数值等价门禁（写完即测，过闸后才放行全量）
# ---------------------------------------------------------------------------
def run_smoke_check() -> None:
    print(">>> 启动轻量冒烟自检（含与生产 v2_engine 数值等价校验 + E1/E2/E3/E4 全路径打通）...", flush=True)
    t0 = time.monotonic()
    df, fcols, dom, decay = _load_track_dataset("live")
    # 抽最近赛季小窗口（2026-27 单月）做快速真实验证
    va = df.loc[df["season"].eq("2026-27")].head(1200).reset_index(drop=True)
    # 保证偶数成对完整
    va = va.loc[va.groupby("pair_id")["pair_id"].transform("count") == 2].reset_index(drop=True)
    cutoff = va["decision_as_of_utc"].min()
    labelled = df[["unit", "y_win", "y_unb", "y_push", "rel_round"]].notna().all(axis=1)
    tr = df.loc[df["label_available_at"].le(cutoff) & labelled].tail(12000).reset_index(drop=True)
    tr = tr.loc[tr.groupby("pair_id")["pair_id"].transform("count") == 2].reset_index(drop=True)
    ref_round = float(va["rel_round"].min())
    needed = _needed_groups_map(va)

    # 1. 与生产 fit_v2_bundle 严格数值等价校验
    b_prod = fit_v2_bundle(
        tr, fcols, dom_dict=dom, views=VIEWS, family_weights=EQUAL_6FAM,
        ref_round=ref_round, decay=decay, si_pow=0.50, use_tanh=True,
        zpen_gamma=0.30, seed=42, n_jobs=1, group_workers=1,
        disk_cache=None, tree_backend="native", native_bin_cache=False,
        fit_ref_scales=True, needed_groups=needed,
    )
    p_prod = predict_v2_bundle(b_prod, va)

    b_v33 = fit_v33_bundle(
        tr, fcols, dom, views=VIEWS, family_weights=EQUAL_6FAM,
        ref_round=ref_round, decay=decay, seed=42,
        match_weight_mode="none", bg_mode="none", hpo=None,
        fit_ref_scales=True, needed_groups=needed,
    )
    p_v33 = predict_v33_bundle(b_v33, va)
    max_diff = float(np.max(np.abs(p_prod - p_v33)))
    print(f"  [1/5] 默认引擎 vs 生产 v2_engine 最大绝对误差 = {max_diff:.3e}", flush=True)
    assert max_diff < 1e-6, f"数值不等价！max_diff={max_diff}"

    # 2. E1 比赛级样本权重
    b_e1 = fit_v33_bundle(
        tr, fcols, dom, views=VIEWS, family_weights=EQUAL_6FAM,
        ref_round=ref_round, decay=decay, seed=42,
        match_weight_mode="inv", fit_ref_scales=True, needed_groups=needed,
    )
    p_e1 = predict_v33_bundle(b_e1, va)
    e1_diff = float(np.mean(np.abs(p_e1 - p_v33)))
    print(f"  [2/5] E1 match_weight_mode='inv' 生效校验：mean|diff|={e1_diff:.4f}", flush=True)
    assert e1_diff > 1e-4

    # 3. E2 CatBoost + MLP 单族
    b_cb = fit_v33_bundle(
        tr, fcols, dom, views=VIEWS, family_weights={"catboost": 1.0},
        ref_round=ref_round, decay=decay, seed=42,
        hpo={"cb_depth": 3, "cb_l2": 25.0, "cb_lr": 0.04, "cb_iter": 60},
        fit_ref_scales=True, needed_groups=needed,
    )
    p_cb = predict_v33_bundle(b_cb, va)
    b_mlp = fit_v33_bundle(
        tr, fcols, dom, views=VIEWS, family_weights={"mlp": 1.0},
        ref_round=ref_round, decay=decay, seed=42,
        hpo={"mlp_hidden": (64, 32), "mlp_alpha": 2.0, "mlp_iter": 25},
        fit_ref_scales=True, needed_groups=needed,
    )
    p_mlp = predict_v33_bundle(b_mlp, va)
    print(f"  [3/5] E2 CatBoost std={p_cb.std():.4f}, MLP std={p_mlp.std():.4f}", flush=True)
    assert p_cb.std() > 0.1 and p_mlp.std() > 0.1

    # 4. E3 方向信号与比赛背景双通道解耦 + 严格双边反对称不变量校验
    C_bg = _build_even_bg_matrix(va)
    bg_sym_err = float(np.max(np.abs(C_bg[0::2] - C_bg[1::2])))
    b_e3 = fit_v33_bundle(
        tr, fcols, dom, views=VIEWS, family_weights=EQUAL_6FAM,
        ref_round=ref_round, decay=decay, seed=42,
        bg_mode="tree_krr", fit_ref_scales=True, needed_groups=needed,
    )
    _, duals_e3 = predict_v33_bundle(b_e3, va, return_duals=True)
    p_e3 = predict_v33_bundle(b_e3, va)
    antisym_err = max(float(np.max(np.abs(arr[0::2] + arr[1::2]))) for arr in duals_e3.values())
    e3_diff = float(np.mean(np.abs(p_e3 - p_v33)))
    print(f"  [4/5] E3 背景对称误差={bg_sym_err:.1e}, 预测反对称误差={antisym_err:.1e}, mean|diff|={e3_diff:.4f}", flush=True)
    assert bg_sym_err < 1e-12 and antisym_err < 1e-12 and e3_diff > 1e-4

    # 5. E4 HPO 参数化生效校验
    b_e4 = fit_v33_bundle(
        tr, fcols, dom, views=VIEWS, family_weights=EQUAL_6FAM,
        ref_round=ref_round, decay=decay, seed=42,
        hpo={"lin_reg_mult": 2.0, "tree_depth": 4, "tree_leaves": 12, "tree_l2": 50.0, "leaf_match_min": 18},
        fit_ref_scales=True, needed_groups=needed,
    )
    p_e4 = predict_v33_bundle(b_e4, va)
    e4_diff = float(np.mean(np.abs(p_e4 - p_v33)))
    print(f"  [5/5] E4 HPO 生效校验：mean|diff|={e4_diff:.4f}", flush=True)
    assert e4_diff > 1e-4

    print(f">>> 冒烟自检 5/5 全部通过！（总耗时 {time.monotonic()-t0:.1f}s，确认零 catboost_info 残留）", flush=True)


# ---------------------------------------------------------------------------
# 完整通宵主流程（L2 四站 -> COMBO -> L3 36 窗大决赛 -> 14 列报告）
# ---------------------------------------------------------------------------
def _load_l2_oof(track: str, cfg_name: str) -> pd.DataFrame:
    parts = [pd.read_parquet(CKPT_L2_DIR / track / cfg_name / f"{s}.parquet", use_threads=False) for s in TEST_SEASONS]
    return pd.concat(parts, ignore_index=True)


def _run_l2_batch(
    track: str,
    stage_title: str,
    std_tasks: list[tuple[str, str, dict[str, Any], bool]],
    newfam_tasks: list[tuple[str, str, dict[str, Any]]],
    workers: int = 8,
) -> None:
    total = len(std_tasks) + len(newfam_tasks)
    if total == 0:
        return
    print(f"\n>>> [{stage_title}] 启动 {track.upper()} 轨（{total} 子任务，{workers} 进程瘦身并发）...", flush=True)
    t0 = time.monotonic()
    done = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(track,)) as ex:
        futs = [ex.submit(_run_l2_standard_task, t) for t in std_tasks]
        futs += [ex.submit(_run_l2_newfam_task, t) for t in newfam_tasks]
        for fut in as_completed(futs):
            season, cname, dt, cached = fut.result()
            done += 1
            elapsed = time.monotonic() - t0
            eta = elapsed / done * (total - done)
            tag = "续跑命中" if cached else f"{dt:5.1f}s"
            print(
                f"  [{done:2d}/{total}] {track:5s} {season} {cname:20s} ({tag}) | "
                f"阶段已耗时 {elapsed:6.1f}s 预计剩 {eta:5.0f}s",
                flush=True,
            )


def _discover_l3_windows(track: str) -> list[tuple[str, str]]:
    p_path = DATASETS_DIR / ("big5_v32_early1900_dataset.parquet" if track == "early" else "big5_v32_live_t20_dataset.parquet")
    schema = set(pq.read_schema(p_path).names)
    cols = ["season", "kickoff_utc"] + (["opening_covered"] if "opening_covered" in schema else [])
    df = pd.read_parquet(p_path, columns=cols, use_threads=False)
    if "opening_covered" in df.columns:
        df = df.loc[df["opening_covered"].eq(True)]
    df["season"] = df["season"].astype(str)
    df = df.loc[df["season"].isin(TEST_SEASONS)].copy()
    df["window_month"] = pd.to_datetime(df["kickoff_utc"], format="mixed", utc=True).dt.strftime("%Y-%m")
    pairs = sorted(set(zip(df["season"], df["window_month"])))
    return pairs


def _run_l3_candidate(track: str, cfg_name: str, cfg: dict[str, Any], windows: list[tuple[str, str]], workers: int = 6) -> pd.DataFrame:
    total = len(windows)
    print(f"\n>>> [L3 36窗大决赛] 启动 {track.upper()} 轨 `{cfg_name}`（{total} 月窗，{workers} 进程并发）...", flush=True)
    t0 = time.monotonic()
    tasks = [(s, m, cfg_name, cfg) for s, m in windows]
    done = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(track,)) as ex:
        futs = [ex.submit(_run_l3_month_task, t) for t in tasks]
        for fut in as_completed(futs):
            season, month, cname, dt, cached = fut.result()
            done += 1
            elapsed = time.monotonic() - t0
            eta = elapsed / done * (total - done)
            tag = "续跑命中" if cached else f"{dt:5.1f}s"
            print(
                f"  [L3 {done:2d}/{total}] {track:5s} {cname:22s} {season}_{month} ({tag}) | "
                f"已耗时 {elapsed:6.1f}s 预计剩 {eta:5.0f}s",
                flush=True,
            )
    parts = []
    for s, m in windows:
        p = CKPT_L3_DIR / track / cfg_name / f"{s}_{m}.parquet"
        if p.is_file():
            parts.append(pd.read_parquet(p, use_threads=False))
    oof = pd.concat(parts, ignore_index=True)
    _atomic_parquet(CKPT_L3_DIR / track / f"{cfg_name}_oof.parquet", oof)
    return oof


def _build_combo_for_track(
    track: str,
    base_m: dict[str, Any],
    e1_res: dict[str, dict[str, Any]],
    e2_best_info: dict[str, Any] | None,
    e3_res: dict[str, dict[str, Any]],
    e4_res: dict[str, dict[str, Any]],
) -> tuple[str | None, dict[str, Any] | None]:
    """根据 E1-E4 客观胜出项自动拼装至多 1 套强强联合 COMBO 配方。"""
    winners: list[tuple[str, str, dict[str, Any]]] = []

    def _is_win(m: dict[str, Any]) -> bool:
        return (
            m["pnl_sum"] >= base_m["pnl_sum"] + 1.5
            and m["pnl_dd"] <= base_m["pnl_dd"] + 1.5
            and m["card_pnl"] >= base_m["card_pnl"] - 3.0
        )

    # E1 最佳
    e1_cand = [k for k, m in e1_res.items() if _is_win(m)]
    if e1_cand:
        best_e1 = max(e1_cand, key=lambda k: e1_res[k]["pnl_sum"] - 0.3 * e1_res[k]["pnl_dd"])
        winners.append(("E1", best_e1, E1_CONFIGS[best_e1]))
    # E2 最佳
    if e2_best_info is not None and _is_win(e2_best_info["metrics"]):
        winners.append(("E2", e2_best_info["name"], e2_best_info["cfg"]))
    # E3 最佳
    e3_cand = [k for k, m in e3_res.items() if _is_win(m)]
    if e3_cand:
        best_e3 = max(e3_cand, key=lambda k: e3_res[k]["pnl_sum"] - 0.3 * e3_res[k]["pnl_dd"])
        winners.append(("E3", best_e3, E3_CONFIGS[best_e3]))
    # E4 最佳
    e4_cand = [k for k, m in e4_res.items() if _is_win(m)]
    if e4_cand:
        best_e4 = max(e4_cand, key=lambda k: e4_res[k]["pnl_sum"] - 0.3 * e4_res[k]["pnl_dd"])
        winners.append(("E4", best_e4, E4_CONFIGS[best_e4]))

    if len(winners) < 2:
        return None, None

    merged: dict[str, Any] = {"hpo": {}}
    tags = []
    for tag, wname, wcfg in winners:
        tags.append(tag)
        for k, v in wcfg.items():
            if k == "hpo":
                merged["hpo"].update(v)
            else:
                merged[k] = v
    combo_name = "COMBO_" + "_".join(tags)
    return combo_name, merged


def _pick_l3_finalists(
    base_m: dict[str, Any],
    all_l2_metrics: dict[str, dict[str, Any]],
    all_l2_cfgs: dict[str, dict[str, Any]],
) -> list[tuple[str, dict[str, Any], str]]:
    """客观筛选晋级 L3 36 窗月度大决赛的优胜候选（每轨最多 2 个，保底至少复核综合第 1 名）。"""
    # 综合评分：实水 PnL 增益 - 0.35 * 回撤增量 + 0.15 * Real_Asian 增量
    def _rank_score(m: dict[str, Any]) -> float:
        return (
            (m["pnl_sum"] - base_m["pnl_sum"])
            - 0.35 * (m["pnl_dd"] - base_m["pnl_dd"])
            + 0.15 * (m.get("ra_pnl", 0.0) - base_m.get("ra_pnl", 0.0))
        )

    cands = [(k, m, _rank_score(m)) for k, m in all_l2_metrics.items() if k != "V32_BASE" and k in all_l2_cfgs]
    cands.sort(key=lambda x: x[2], reverse=True)

    selected: list[tuple[str, dict[str, Any], str]] = []
    for k, m, rscore in cands:
        strict_pass = (
            m["pnl_sum"] >= base_m["pnl_sum"] + 2.0
            and m["pnl_dd"] <= base_m["pnl_dd"] + 1.5
            and m["card_pnl"] >= base_m["card_pnl"] - 3.0
        )
        if strict_pass and len(selected) < 2:
            selected.append((k, all_l2_cfgs[k], "达标晋级"))
    if not selected and cands:
        top_k, _, _ = cands[0]
        selected.append((top_k, all_l2_cfgs[top_k], "保底复核(L2第1)"))
    return selected


def _write_markdown_report(summary: dict[str, Any], total_sec: float) -> None:
    """自动生成符合项目 14 列固定模板规范的早安总成绩单。"""
    lines: list[str] = [
        "# V3.3 通宵离线实验总成绩单（EXP-V33-OVERNIGHT）",
        "",
        f"- 完工时间：{time.strftime('%Y-%m-%d %H:%M:%S')}（北京时间），总耗时 `{total_sec / 60.0:.1f}` 分钟。",
        "- 评估口径：严格遵守 [模型评估与实验规范](../../../docs/模型评估与实验规范.md) 的 **14 列单行固定模板**（`excl_corner_hcap` 18 池、阈值 `1.8`、水门 `0.76`、**每季前 4 轮停推 `round_no >= 5`**、零括号混排、零假设返水、Dev 3 季汇总为主体、`2026-27` 收敛至最右单列）。",
        "- 生产隔离：全程纯离线，未修改任何生产代码、主数据库、回滚包或云端线上配置。",
        "",
        "## 一、核心裁决摘要（一眼看结果）",
        "",
    ]

    # 自动生成结论摘要
    for track_label, track in (("临场轨（LIVE，现役 V3.2 54 维 d=0.991）", "live"), ("早盘轨（EARLY，现役 V3.2 43 维不衰减）", "early")):
        l3_rows = summary["l3"][track]
        if not l3_rows:
            continue
        base_r = next(r for r in l3_rows if r["name"].startswith("V32_BASE"))
        best_other = max([r for r in l3_rows if not r["name"].startswith("V32_BASE")], key=lambda x: x["pnl_sum"], default=None)
        if best_other is None:
            lines.append(f"- **{track_label}**：无候选晋级 36 窗，现役 `V3.2` 继续领跑。")
        else:
            dpnl = best_other["pnl_sum"] - base_r["pnl_sum"]
            ddd = best_other["pnl_dd"] - base_r["pnl_dd"]
            dra = best_other.get("ra_pnl", 0.0) - base_r.get("ra_pnl", 0.0)
            if dpnl >= 3.0 and ddd <= 1.5 and dra >= -3.0:
                verdict = f"🟢 **建议纳入 V3.3 候选**：`{best_other['name']}` 36 窗实水 **{dpnl:+.2f}u**（回撤 `{ddd:+.2f}u`，`Real_Asian {dra:+.2f}u`）"
            elif dpnl > 0.0:
                verdict = f"🟡 **微弱领先/暂观察**：`{best_other['name']}` 36 窗实水 `{dpnl:+.2f}u`（回撤 `{ddd:+.2f}u`，`Real_Asian {dra:+.2f}u`），性价比偏薄"
            else:
                verdict = f"🔴 **证伪淘汰**：最强挑战者 `{best_other['name']}` 在 36 窗实水 `{dpnl:+.2f}u`（回撤 `{ddd:+.2f}u`），不敌现役 `V3.2`"
            lines.append(f"- **{track_label}**：{verdict}。")

    if summary.get("s2_l3"):
        lines.append("")
        lines.append("### 36 窗大决赛 · 现役 `S2` 策略双轨联动对照（前 4 轮停推 + 剔除临场纯新晋）")
        lines.append("")
        lines.append(_format_14col_md_table(summary["s2_l3"]))

    lines.extend([
        "",
        "## 二、L3 36 窗月度真实大决赛总表（同分母终极裁决）",
        "",
    ])
    for title, track in (("### 2.1 临场轨 36 窗 PK", "live"), ("### 2.2 早盘轨 36 窗 PK", "early")):
        lines.append(title)
        lines.append("")
        lines.append(_format_14col_md_table(summary["l3"][track]))
        lines.append("")
        lines.append("辅助稳定性核验（`Real_Asian` / 分品类实水 / 正分行 Spearman IC / 分季实水）：")
        lines.append("")
        for r in summary["l3"][track]:
            sp = r.get("season_pnls", {})
            sp_str = " / ".join(f"{k}:{v:+.1f}u" for k, v in sp.items())
            lines.append(
                f"- `{r['name']}`：`Real_Asian` `{r['ra_pnl']:+.2f}u`（ROI `{r['ra_roi']:.2f}%`，DD `{r['ra_dd']:.2f}u`），"
                f"牌 `{r['card_pnl']:+.1f}u` / 角 `{r['corner_pnl']:+.1f}u` / 球 `{r['goal_pnl']:+.1f}u`，"
                f"IC `{r['pos_ic']:.4f}`，分季 {sp_str}。"
            )
        lines.append("")

    lines.extend([
        "## 三、L2 四窗全量实验明细（E1 比赛级权重 / E2 异构新族 / E3 方向背景解耦 / E4 六族 HPO / COMBO）",
        "",
    ])
    for title, track in (("### 3.1 临场轨 L2 全景对比", "live"), ("### 3.2 早盘轨 L2 全景对比", "early")):
        lines.append(title)
        lines.append("")
        lines.append(_format_14col_md_table(summary["l2"][track]))
        lines.append("")
        lines.append("L2 辅助核验（`Real_Asian` 与分品类实水）：")
        lines.append("")
        for r in summary["l2"][track]:
            lines.append(
                f"- `{r['name']}`：`Real_Asian` `{r['ra_pnl']:+.2f}u`（DD `{r['ra_dd']:.2f}u`），"
                f"牌 `{r['card_pnl']:+.1f}u` / 角 `{r['corner_pnl']:+.1f}u` / 球 `{r['goal_pnl']:+.1f}u`，IC `{r['pos_ic']:.4f}`。"
            )
        lines.append("")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n>>> 早安 14 列总成绩单已生成：{REPORT_PATH}", flush=True)


def run_full_overnight() -> None:
    _set_below_normal()
    t_grand = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"l2": {}, "l3": {}, "s2_l3": [], "finalists": {}}

    # =========================================================================
    # 第一大段：早临双轨跑完 L2（Stage 0 基线 + E1 + E2 + E3 + E4 + COMBO）
    # =========================================================================
    l2_all_cfgs: dict[str, dict[str, dict[str, Any]]] = {"early": {}, "live": {}}
    l2_all_metrics: dict[str, dict[str, dict[str, Any]]] = {"early": {}, "live": {}}

    for track in ("live", "early"):
        print(f"\n==================== 开始 {track.upper()} 轨 L2 四站全量筛选 ====================", flush=True)
        # Stage 0: V32_BASE（保存 raw_duals 供 E2 零重训复用）
        _run_l2_batch(
            track, "Stage 0 · V32_BASE 基线",
            [(s, "V32_BASE", {}, True) for s in TEST_SEASONS], [], workers=4,
        )
        base_m = _eval_oof_full(_load_l2_oof(track, "V32_BASE"), "V32_BASE")
        l2_all_metrics[track]["V32_BASE"] = base_m
        l2_all_cfgs[track]["V32_BASE"] = {}
        print(_fmt_console_row(base_m), flush=True)

        # Stage 1: E1 比赛级样本权重
        _run_l2_batch(
            track, "Stage 1 · E1 比赛级权重",
            [(s, cname, cfg, False) for s in TEST_SEASONS for cname, cfg in E1_CONFIGS.items()],
            [], workers=8,
        )
        e1_res = {}
        print(f"--- {track.upper()} E1 汇总 ---", flush=True)
        for cname, cfg in E1_CONFIGS.items():
            m = _eval_oof_full(_load_l2_oof(track, cname), cname)
            e1_res[cname] = m
            l2_all_metrics[track][cname] = m
            l2_all_cfgs[track][cname] = cfg
            print(_fmt_console_row(m), flush=True)

        # Stage 2: E2 异构第 7 族（CatBoost + MLP）单族拟合 + 零重训全 alpha 扫描
        _run_l2_batch(
            track, "Stage 2 · E2 异构新族单族拟合",
            [],
            [(s, cname, cfg) for s in TEST_SEASONS for cname, cfg in E2_NEWFAMS.items()],
            workers=8,
        )
        print(f"--- {track.upper()} E2 零重训融合 alpha 扫描汇总 ---", flush=True)
        e2_candidates: list[dict[str, Any]] = []
        best_cb_name_for_dual = "E2_cb_d3_l25"
        best_cb_pnl = -1e9
        for cname, ncfg in E2_NEWFAMS.items():
            nfam = str(ncfg["new_fam"])
            best_for_nf: tuple[float, dict[str, Any], float] | None = None
            for alpha in E2_ALPHAS:
                blend_oof = _replay_e2_blend(track, cname, nfam, alpha)
                bname = f"{cname}_a{int(round(alpha * 100)):02d}"
                m = _eval_oof_full(blend_oof, bname)
                print(_fmt_console_row(m), flush=True)
                score_key = m["pnl_sum"] - 0.35 * m["pnl_dd"]
                if best_for_nf is None or score_key > best_for_nf[0]:
                    best_for_nf = (score_key, m, alpha)
            assert best_for_nf is not None
            _, bm, ba = best_for_nf
            fw_blend = {k: (1.0 - ba) / 6.0 for k in EQUAL_6FAM}
            fw_blend[nfam] = ba
            full_cfg = {"family_weights": fw_blend, "hpo": dict(ncfg["hpo"])}
            l2_all_metrics[track][bm["name"]] = bm
            l2_all_cfgs[track][bm["name"]] = full_cfg
            e2_candidates.append({"name": bm["name"], "metrics": bm, "cfg": full_cfg})
            if nfam == "catboost" and bm["pnl_sum"] > best_cb_pnl:
                best_cb_pnl = bm["pnl_sum"]
                best_cb_name_for_dual = cname

        # 顺手零重训测一组 CatBoost(0.10) + MLP(0.10) 双新族融合
        dual_oof = _replay_e2_dual_newfam(track, best_cb_name_for_dual, "E2_mlp_reg", 0.10, 0.10)
        dual_name = "E2_cb10_mlp10"
        m_dual = _eval_oof_full(dual_oof, dual_name)
        print(_fmt_console_row(m_dual), flush=True)
        fw_dual = {k: 0.80 / 6.0 for k in EQUAL_6FAM}
        fw_dual["catboost"] = 0.10
        fw_dual["mlp"] = 0.10
        dual_hpo = {**E2_NEWFAMS[best_cb_name_for_dual]["hpo"], **E2_NEWFAMS["E2_mlp_reg"]["hpo"]}
        dual_cfg = {"family_weights": fw_dual, "hpo": dual_hpo}
        l2_all_metrics[track][dual_name] = m_dual
        l2_all_cfgs[track][dual_name] = dual_cfg
        e2_candidates.append({"name": dual_name, "metrics": m_dual, "cfg": dual_cfg})
        e2_best_info = max(e2_candidates, key=lambda x: x["metrics"]["pnl_sum"] - 0.35 * x["metrics"]["pnl_dd"])

        # Stage 3: E3 方向信号与比赛背景双通道解耦
        _run_l2_batch(
            track, "Stage 3 · E3 方向与背景双通道解耦",
            [(s, cname, cfg, False) for s in TEST_SEASONS for cname, cfg in E3_CONFIGS.items()],
            [], workers=8,
        )
        e3_res = {}
        print(f"--- {track.upper()} E3 汇总 ---", flush=True)
        for cname, cfg in E3_CONFIGS.items():
            m = _eval_oof_full(_load_l2_oof(track, cname), cname)
            e3_res[cname] = m
            l2_all_metrics[track][cname] = m
            l2_all_cfgs[track][cname] = cfg
            print(_fmt_console_row(m), flush=True)

        # Stage 4: E4 现役 6 族系统小网格 HPO
        _run_l2_batch(
            track, "Stage 4 · E4 六族系统小网格 HPO",
            [(s, cname, cfg, False) for s in TEST_SEASONS for cname, cfg in E4_CONFIGS.items()],
            [], workers=8,
        )
        e4_res = {}
        print(f"--- {track.upper()} E4 汇总 ---", flush=True)
        for cname, cfg in E4_CONFIGS.items():
            m = _eval_oof_full(_load_l2_oof(track, cname), cname)
            e4_res[cname] = m
            l2_all_metrics[track][cname] = m
            l2_all_cfgs[track][cname] = cfg
            print(_fmt_console_row(m), flush=True)

        # Stage 4.5: 自动 COMBO 强强联合 4 窗验证
        combo_name, combo_cfg = _build_combo_for_track(track, base_m, e1_res, e2_best_info, e3_res, e4_res)
        if combo_name and combo_cfg:
            _run_l2_batch(
                track, f"Stage 4.5 · 自动强强联合 {combo_name}",
                [(s, combo_name, combo_cfg, False) for s in TEST_SEASONS], [], workers=4,
            )
            m_combo = _eval_oof_full(_load_l2_oof(track, combo_name), combo_name)
            l2_all_metrics[track][combo_name] = m_combo
            l2_all_cfgs[track][combo_name] = combo_cfg
            print(f"--- {track.upper()} COMBO 汇总 ---", flush=True)
            print(_fmt_console_row(m_combo), flush=True)

        # 按固定顺序存 L2 表（基线第一，其余按实水降序）
        ordered = [l2_all_metrics[track]["V32_BASE"]] + sorted(
            [v for k, v in l2_all_metrics[track].items() if k != "V32_BASE"],
            key=lambda x: x["pnl_sum"],
            reverse=True,
        )
        summary["l2"][track] = ordered
        _atomic_json(SUMMARY_JSON, summary)

    # =========================================================================
    # 第二大段：Stage 5 自动晋级 L3 36 窗月度真实大决赛
    # =========================================================================
    l3_oofs: dict[str, dict[str, pd.DataFrame]] = {"live": {}, "early": {}}
    for track in ("live", "early"):
        windows = _discover_l3_windows(track)
        # 始终同代码跑 V32_BASE 36 窗（带断点续跑），确保与候选方案 100% 同月窗同分母零偏差
        base_l3_oof = _run_l3_candidate(track, "V32_BASE", {}, windows, workers=6)
        l3_oofs[track]["V32_BASE"] = base_l3_oof
        l3_rows = [_eval_oof_full(base_l3_oof, "V32_BASE (36窗现役)")]
        print(f"--- {track.upper()} L3 基线 ---\n{_fmt_console_row(l3_rows[0])}", flush=True)

        finalists = _pick_l3_finalists(l2_all_metrics[track]["V32_BASE"], l2_all_metrics[track], l2_all_cfgs[track])
        summary["finalists"][track] = [{"name": n, "reason": r, "cfg": c} for n, c, r in finalists]
        for fname, fcfg, reason in finalists:
            oof = _run_l3_candidate(track, fname, fcfg, windows, workers=6)
            l3_oofs[track][fname] = oof
            m_l3 = _eval_oof_full(oof, f"{fname} ({reason})")
            l3_rows.append(m_l3)
            print(_fmt_console_row(m_l3), flush=True)

        summary["l3"][track] = l3_rows
        _atomic_json(SUMMARY_JSON, summary)

    # 计算 36 窗大决赛下现役 S2 双轨联合策略表现
    s2_rows = [
        _eval_s2_combined(l3_oofs["early"]["V32_BASE"], l3_oofs["live"]["V32_BASE"], "V3.2 双轨现役 + S2")
    ]
    best_e_name = max(
        l3_oofs["early"].keys(),
        key=lambda k: _eval_oof_full(l3_oofs["early"][k], k)["pnl_sum"],
    )
    best_l_name = max(
        l3_oofs["live"].keys(),
        key=lambda k: _eval_oof_full(l3_oofs["live"][k], k)["pnl_sum"],
    )
    if best_l_name != "V32_BASE":
        s2_rows.append(
            _eval_s2_combined(
                l3_oofs["early"]["V32_BASE"],
                l3_oofs["live"][best_l_name],
                f"早盘V3.2 + 临场{best_l_name} + S2",
            )
        )
    if best_e_name != "V32_BASE" or best_l_name != "V32_BASE":
        if best_e_name != "V32_BASE":
            s2_rows.append(
                _eval_s2_combined(
                    l3_oofs["early"][best_e_name],
                    l3_oofs["live"][best_l_name],
                    f"早盘{best_e_name} + 临场{best_l_name} + S2",
                )
            )
    summary["s2_l3"] = s2_rows
    _atomic_json(SUMMARY_JSON, summary)

    # =========================================================================
    # 第三大段：Stage 6 自动生成 14 列早安总成绩单
    # =========================================================================
    _write_markdown_report(summary, time.monotonic() - t_grand)
    print(f"\n>>> EXP-V33-OVERNIGHT 全流程顺利完工！总耗时 {(time.monotonic() - t_grand) / 60.0:.1f} 分钟。", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="V3.3 通宵离线实验总流水线")
    parser.add_argument("--smoke", action="store_true", help="仅跑轻量单窗冒烟自检与生产数值等价校验")
    args = parser.parse_args()
    if args.smoke:
        run_smoke_check()
    else:
        run_full_overnight()


if __name__ == "__main__":
    main()
