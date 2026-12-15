"""7 档净胜球共享纯数学原语与单包独立契约校验（JC / WW 解耦公共层）。

本模块不依赖任何具体模型包、CatBoost 或 LightGBM，保证 JC 与 WW 可各自独立加载与打分。
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.special import softmax

DIR_VEC = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], dtype=float) / 3.0
DRAW_VEC = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=float)
SPREAD_VEC = np.array([1.0, 0.35, -0.45, -0.80, -0.45, 0.35, 1.0], dtype=float)

# 55 项纯 19:00 早盘特征清单（2026-12-14 EXP-V34-ADDON-DENOISE 冻结口径；严禁含临场首发）
WW_55_COLS: list[str] = [
    "line", "hk_odds", "opp_hk_odds", "water_edge_eff", "mkt_water_skew",
    "imp_1x2_h_prob", "imp_1x2_d_prob", "imp_1x2_gap",
    "season_win_bayes", "ha_win_bayes", "ewm_unit_mean", "r3_unit_mean", "r5_unit_mean",
    "trend_unit", "margin_mean", "margin_sharpe", "sos_edge_all",
    "xg_edge_all", "xg_edge_r5", "luck_overperf", "ppda_edge", "field_tilt_edge",
    "box_touches_edge", "ev11_rate_edge", "ev11_r5_edge",
    "pts_gap_dir", "rank_diff_dir", "relegation_pressure_dir", "euro_race_dir",
    "rest_days_dir", "games_7d_dir", "games_14d_dir", "sandwich_euro_dir",
    "fifa_callups_dir", "new_coach_w5_dir", "continuity_w_dir",
    "tm_injury_lag1d_dir", "tm_fresh_injury_lag1d_dir", "tm_susp_lag1d_dir",
    "gl_line", "gl_hk_odds",
    "luck_overperf_goal", "xga_edge_all", "xg_xga_matchup", "sos_edge_loo",
    "line_move_24h", "hk_move_24h", "line_move_6h", "hk_move_6h",
    "elo_mean", "elo_diff_dir", "elo_win_prob_gap",
    "ad_attack_diff", "ad_defense_allow_edge", "state_adj_event_edge",
]


def blend_log_probs(prob_list: Sequence[np.ndarray]) -> np.ndarray:
    """对多路 7 档概率做对数几何平均（数值稳定）。"""
    log_avg = sum(np.log(np.clip(p, 1e-12, 1.0)) for p in prob_list) / len(prob_list)
    return softmax(log_avg, axis=1)


def apply_standardizer(X: np.ndarray, med: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """用冻结中位数与均值方差标准化特征矩阵并裁剪至 [-5, 5]。"""
    filled = np.where(np.isfinite(X), X, med)
    return np.clip((filled - mu) / sd, -5.0, 5.0)


def predict_structured_linear(logp: np.ndarray, X_std: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """7 档结构化对数先验线性残差前向推理。"""
    p = X_std.shape[1]
    logits = (
        theta[0] * logp
        + theta[1] * DRAW_VEC
        + (X_std @ theta[2 : 2 + p])[:, None] * DIR_VEC
        + (X_std @ theta[2 + p : 2 + 2 * p])[:, None] * DRAW_VEC
        + (X_std @ theta[2 + 2 * p : 2 + 3 * p])[:, None] * SPREAD_VEC
    )
    return softmax(logits, axis=1)


def extract_addon_matrix(
    frame: pd.DataFrame,
    bundle: Mapping[str, Any],
    *,
    expected_cols: Sequence[str] = WW_55_COLS,
) -> np.ndarray:
    """单包独立校验 55 列特征顺序与已赛场次合法性，提取 float32 特征矩阵。

    仅校验当前单个模型包，不强迫 JC 与 WW 包同时存在；允许单格 NaN，但禁止缺列或错序。
    """
    cols = list(expected_cols)
    if list(bundle.get("feature_cols") or []) != cols:
        raise ValueError("扩展冻结包特征顺序与生产合同不一致")
    missing = sorted(set(cols + ["team_played_min"]) - set(frame.columns))
    if missing:
        raise ValueError(f"早盘缺少必要字段：{missing}")
    played = pd.to_numeric(frame["team_played_min"], errors="coerce")
    if not (played.ge(0) & played.mod(1).eq(0)).all():
        raise ValueError("双方已赛场次数量异常")
    return frame[cols].to_numpy(dtype=np.float32, na_value=np.nan)


def build_single_bundle_prior(
    b36_odds: np.ndarray,
    pin_odds: np.ndarray,
    crn_odds: np.ndarray,
    ah_line: np.ndarray,
    ah_h_dec: np.ndarray,
    ah_a_dec: np.ndarray,
    gl_line: np.ndarray,
    gl_o_dec: np.ndarray,
    gl_u_dec: np.ndarray,
    bundle: Mapping[str, Any],
    *,
    prior_fn: Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按单个冻结包自身声明的 prior_uses_multi_1x2 独立构建 7 档市场先验。"""
    use_multi_1x2 = bool(bundle.get("prior_uses_multi_1x2"))
    if use_multi_1x2:
        prior_pin, prior_crn = pin_odds, crn_odds
    else:
        prior_pin = np.full_like(b36_odds, np.nan, dtype=float)
        prior_crn = np.full_like(b36_odds, np.nan, dtype=float)
    return prior_fn(
        b36_odds, prior_pin, prior_crn, ah_line, ah_h_dec, ah_a_dec,
        gl_line, gl_o_dec, gl_u_dec,
    )
