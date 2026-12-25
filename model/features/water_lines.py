"""水位感知等效连续盘口线、单队档位反推与理论港水估算模块（模型 v2）。

核心能力：
  1. 去水隐含概率与各市场校准斜率下的连续等效线 L_eff / H_eff。
  2. 双独立泊松联合反解进球主客期望 (lambda_H, lambda_A)，避免弱主队受让高水被硬抬档。
  3. 泊松（球）与负二项（角/牌）分布反推单队 0.25 步长档位与大/小理论港水。
  4. 基于全场让角水位与 5 季半全场角球差斜率推算「半场主让角*」及其近似港水。
  5. 真实亚洲盘向安全方向退 0.25 档后的近似港水估算（服务执行层 >=0.76 过滤）。
"""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
import hashlib
import json
import math
from typing import Mapping

import numpy as np
from scipy.optimize import brentq, least_squares

# κ 的 profile 元数据供模型清单记录：默认与 V31 为已冻结的全局先验，fold_causal 由折内历史标签拟合。
# 定义：
#   大小盘: actual - line ~ +kappa_m * (p_over - 0.5)  => L_eff = L + kappa_m * (p_over - 0.5)
#   让盘 (H<0 主让客): (home - away) + H ~ +kappa_m * (p_home - 0.5) => H_eff = H - kappa_m * (p_home - 0.5)
DEFAULT_WATER_KAPPAS: dict[str, float] = {
    "asian_handicap": 2.61,
    "goal_line": 2.12,
    "asian_handicap_half": 1.33,
    "goal_line_half": 1.68,
    "corner_asian": 7.47,
    "corner_line": 11.23,
    "corner_line_half": 5.33,
    "corner_asian_half": 3.50,
    "card_asian": 4.32,
    "card_line": 7.31,
}

# 仅用 2022-23 ~ 2025-26 的 7,066 场比赛标定，对 2026-27 零泄露。
V31_WATER_KAPPAS: dict[str, float] = {
    "asian_handicap": 2.74,
    "goal_line": 2.42,
    "asian_handicap_half": 1.50,
    "goal_line_half": 1.51,
    "corner_asian": 8.92,
    "corner_line": 10.41,
    "corner_line_half": 4.99,
    "corner_asian_half": 3.77,
    "card_asian": 4.30,
    "card_line": 7.32,
}

KAPPA_PROFILE_METADATA = {
    "default": {"source": "frozen_global_empirical_prior", "fit_boundary": "2022-23..2026-27; frozen profile"},
    "v31": {"source": "frozen_global_empirical_prior", "fit_boundary": "2022-23..2025-26; frozen before 2026-27"},
    "v32_expanding": {"source": "expanding_season_causal_shrunk", "fit_boundary": "strictly prior completed seasons before target season with Bayesian shrinkage to prior"},
    "poisson": {"source": "zero_kappa_poisson_inversion", "fit_boundary": "parameter_free_per_match_poisson_inversion"},
    "fold_causal": {"source": "historical_training_subset", "fit_boundary": "strictly before fold origin; labels available by origin"},
}

# V3.2 方案 A：累计过往赛季 + 轻度收缩到先验，兼顾跨季适应与抑制单季冷启动噪声。
V32_KAPPA_PRIOR_WEIGHT: float = 600.0


def fit_expanding_season_kappas(
    history,
    target_season: str,
    *,
    fallback: Mapping[str, float] = V31_WATER_KAPPAS,
    season_col: str = "season",
    min_samples: int = 80,
    prior_weight: float = 0.0,
) -> dict[str, float]:
    """按赛季严格因果拟合 κ：仅使用早于 target_season 的已完赛历史，支持轻度收缩到先验。"""
    import pandas as pd

    result = {str(k): float(v) for k, v in fallback.items()}
    if history is None or len(history) == 0:
        return result
    frame = history.loc[history[season_col].astype(str) < str(target_season)].copy()
    if frame.empty:
        return result
    pw = max(0.0, float(prior_weight))
    for key, group in frame.groupby("kappa_key", sort=True):
        x = pd.to_numeric(group["probability_minus_half"], errors="coerce").to_numpy(float)
        y = pd.to_numeric(group["actual_minus_line"], errors="coerce").to_numpy(float)
        valid = np.isfinite(x) & np.isfinite(y) & (np.abs(x) > 1e-12)
        n_valid = int(valid.sum())
        if n_valid >= int(min_samples):
            ols = float(np.dot(x[valid], y[valid]) / np.dot(x[valid], x[valid]))
            prior = float(result.get(str(key), 2.5))
            if pw > 0.0:
                # 方案 A：先将单段 OLS 钳位在先验合理倍域，再按样本量平滑收缩。
                ols_clamped = float(np.clip(ols, 0.25 * prior, 2.5 * prior)) if np.isfinite(ols) else prior
                val = (n_valid * ols_clamped + pw * prior) / (n_valid + pw)
                result[str(key)] = round(float(val), 4)
            elif np.isfinite(ols) and ols > 0.1:
                result[str(key)] = round(ols, 4)
    return result


def fit_v32_causal_kappas(
    history,
    target_season: str,
    *,
    fallback: Mapping[str, float] = V31_WATER_KAPPAS,
    season_col: str = "season",
    min_samples: int = 80,
    prior_weight: float = V32_KAPPA_PRIOR_WEIGHT,
) -> dict[str, float]:
    """V3.2 因果收缩 κ 入口：严格过往赛季累计 + 轻度贝叶斯收缩（默认先验排除 2026-27）。"""
    return fit_expanding_season_kappas(
        history,
        target_season,
        fallback=fallback,
        season_col=season_col,
        min_samples=min_samples,
        prior_weight=prior_weight,
    )


# 2026-12-01 抽查英超/西甲 9 场 Pinnacle 赛前真盘，多档盘口中心斜率为 0.4865；
# 6/6 整数全场让角盘精确按 ÷2，且主水差仅 0.000 ~ +0.035，1xBet、Marathonbet、皇冠一致。
# 因此用庄家实盘开盘斜率 0.50 替代五季历史赛果拟合斜率 0.4536。
DEFAULT_HALF_CORNER_DIFF_ALPHA: float = 0.50

# 2026-12-05 同源外围实盘校验（英超/德甲/意甲 6 支球队）：
# 外围庄家拆分单队角球与单队罚牌底层与单队进球一致，均遵循泊松分布（原负二项 r=4~6 系统压低 1.0~1.5pt）；
# 将 _NB_R 设为 None 表示统一使用泊松分布（若调用方显式覆写正实数 r 仍兼容负二项）。
_NB_R: dict[tuple[str, int], float | None] = {
    ("corner", 0): None,
    ("corner", 1): None,
    ("card", 0): None,
    ("card", 1): None,
}

_K_MAX = 14
_TAIL_EPS = 1e-6
_GRID_CAP = 120


def _grid_k_max(mu: float, *, r: float | None = None) -> int:
    """返回原始 PMF 尾部小于 1e-6 的最小上限，最大限制为 120。"""
    mean = max(0.0, float(mu))
    if r is None:
        prob = math.exp(-mean)
        cumulative = prob
        for k in range(1, _GRID_CAP + 1):
            prob *= mean / k
            cumulative += prob
            if 1.0 - cumulative < _TAIL_EPS:
                return k
    else:
        shape = float(r)
        p = shape / (shape + mean) if mean else 1.0
        prob = p ** shape
        cumulative = prob
        for k in range(1, _GRID_CAP + 1):
            prob *= (k - 1 + shape) / k * (1.0 - p)
            cumulative += prob
            if 1.0 - cumulative < _TAIL_EPS:
                return k
    return _GRID_CAP


@lru_cache(maxsize=65536)
def _cached_asian_matrices(k_max: int, is_hcap: bool, line: float) -> tuple[np.ndarray, np.ndarray]:
    """缓存固定计数矩阵上的亚盘结算单位矩阵与非走盘权重矩阵。"""
    grid = np.arange(k_max + 1, dtype=int)
    gh, ga = np.meshgrid(grid, grid, indexing="ij")
    val_matrix = (gh - ga) if is_hcap else (gh + ga)
    frac = round(abs(line) - math.floor(abs(line)), 4)
    sub_lines = (line - 0.25, line + 0.25) if abs(frac - 0.25) < 1e-3 or abs(frac - 0.75) < 1e-3 else (line,)
    u = np.zeros_like(val_matrix, dtype=float)
    dec = np.zeros_like(val_matrix, dtype=float)
    for sl in sub_lines:
        delta = val_matrix + sl if is_hcap else val_matrix - sl
        u += np.where(delta > 1e-9, 1.0, np.where(delta < -1e-9, -1.0, 0.0))
        dec += np.where(np.abs(delta) > 1e-9, 1.0, 0.0)
    n_sub = float(len(sub_lines))
    return (u / n_sub, dec / n_sub)


def _poisson_pmf(k_max: int, mu: float) -> np.ndarray:
    """用相邻项递推生成泊松概率，避免逐项进入 scipy 分布包装层。"""
    pmf = np.empty(k_max + 1, dtype=float)
    pmf[0] = math.exp(-mu)
    for k in range(1, k_max + 1):
        pmf[k] = pmf[k - 1] * mu / k
    return pmf


def _nbinom_pmf(k_max: int, r: float, p: float) -> np.ndarray:
    """用相邻项递推生成负二项概率，保持 scipy 的 nbinom 参数化。"""
    pmf = np.empty(k_max + 1, dtype=float)
    pmf[0] = p ** r
    for k in range(1, k_max + 1):
        pmf[k] = pmf[k - 1] * (k - 1 + r) / k * (1.0 - p)
    return pmf


def to_dec_odds(val: float | None, is_hk: bool = False) -> float | None:
    """将欧赔或港水统一转换为有效欧赔 (> 1.0)；无效返回 None。"""
    if val is None:
        return None
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(v) or math.isinf(v):
        return None
    if is_hk:
        v += 1.0
    return v if v > 1.0 else None


def to_hk(dec_odds: float | None) -> float | None:
    """将欧赔转为港式水位 (dec - 1.0)。"""
    d = to_dec_odds(dec_odds, is_hk=False)
    return round(d - 1.0, 4) if d is not None else None


def de_vig_prob(o1: float | None, o2: float | None, is_hk: bool = False) -> float | None:
    """按比例去水计算主方向（大/主）隐含公平胜率 p1。"""
    d1 = to_dec_odds(o1, is_hk=is_hk)
    d2 = to_dec_odds(o2, is_hk=is_hk)
    if d1 is None or d2 is None:
        return None
    inv1, inv2 = 1.0 / d1, 1.0 / d2
    tot = inv1 + inv2
    return (inv1 / tot) if tot > 0 else None


def effective_line(
    line: float | None,
    o1: float | None,
    o2: float | None,
    market: str,
    kappas: Mapping[str, float] | None = None,
    is_hk: bool = False,
) -> float | None:
    """结合双边水位计算去水连续等效盘口线。

    大小盘: o1=大, o2=小, L_eff = L + kappa * (p_over - 0.5)
    让盘 (H<0 主让客): o1=主, o2=客, H_eff = H - kappa * (p_home - 0.5)
    """
    if line is None:
        return None
    try:
        ln = float(line)
    except (TypeError, ValueError):
        return None
    if math.isnan(ln):
        return None
    p1 = de_vig_prob(o1, o2, is_hk=is_hk)
    if p1 is None:
        return ln
    km = (DEFAULT_WATER_KAPPAS if kappas is None else kappas).get(market, 0.0)
    is_hcap = "handicap" in market or "asian" in market
    return (ln - km * (p1 - 0.5)) if is_hcap else (ln + km * (p1 - 0.5))


def _kappas_cache_key(kappas: Mapping[str, float] | None) -> tuple[tuple[str, float], ...] | None:
    """将 kappas 规范化为可哈希缓存键；空 dict（如 V3.2 poisson）也命中 LRU 缓存，避免 100% 穿透。"""
    if kappas is None:
        return None
    return tuple(sorted((str(k), float(v)) for k, v in kappas.items()))


def solve_goal_lambdas(
    total_line: float | None,
    o_over: float | None,
    o_under: float | None,
    ah_line: float | None,
    o_home: float | None,
    o_away: float | None,
    is_half: bool = False,
    kappas: Mapping[str, float] | None = None,
) -> tuple[float, float] | None:
    """用双独立泊松联合反解主客队进球期望 (lambda_H, lambda_A)。

    例如弱主队受让高水 (+0.25 主2.05/客1.75) + 半场总球 1 (1.90/1.90)，
    能精准还原主队期望 ~0.31、客队 ~0.69，而非把主客都硬抬成 0.50。
    """
    try:
        vals = tuple(None if v is None or math.isnan(float(v)) else float(v)
                     for v in (total_line, o_over, o_under, ah_line, o_home, o_away))
        k_key = _kappas_cache_key(kappas)
    except (TypeError, ValueError):
        return _solve_goal_lambdas_impl(total_line, o_over, o_under, ah_line, o_home, o_away, is_half, kappas)
    return _solve_goal_lambdas_cached(*vals, bool(is_half), k_key)


@lru_cache(maxsize=65536)
def _solve_goal_lambdas_cached(
    total_line: float | None, o_over: float | None, o_under: float | None,
    ah_line: float | None, o_home: float | None, o_away: float | None,
    is_half: bool, kappas_key: tuple[tuple[str, float], ...] | None,
) -> tuple[float, float] | None:
    kappas = None if kappas_key is None else dict(kappas_key)
    return _solve_goal_lambdas_impl(total_line, o_over, o_under, ah_line, o_home, o_away, is_half, kappas)


def _solve_goal_lambdas_impl(
    total_line: float | None, o_over: float | None, o_under: float | None,
    ah_line: float | None, o_home: float | None, o_away: float | None,
    is_half: bool, kappas: Mapping[str, float] | None,
) -> tuple[float, float] | None:
    t_mkt = "goal_line_half" if is_half else "goal_line"
    h_mkt = "asian_handicap_half" if is_half else "asian_handicap"
    t_eff = effective_line(total_line, o_over, o_under, t_mkt, kappas=kappas)
    h_eff = effective_line(ah_line, o_home, o_away, h_mkt, kappas=kappas)
    if t_eff is None or h_eff is None:
        return None

    # 初值必须严格落在 bounds=(0.05, 6.0) 内，避免极端深盘触发 least_squares ValueError 中断整批。
    mu_h0 = float(np.clip(0.5 * (t_eff - h_eff), 0.08, 5.90))
    mu_a0 = float(np.clip(0.5 * (t_eff + h_eff), 0.08, 5.90))

    p_over = de_vig_prob(o_over, o_under)
    p_home = de_vig_prob(o_home, o_away)
    if p_over is None or p_home is None:
        return None

    t_ln, h_ln = round(float(total_line), 6), round(float(ah_line), 6)
    # 求解边界允许 lambda 到 6，因此按边界预留覆盖全部残差评估的动态网格。
    k_max = _grid_k_max(6.0)
    u_tot_mat, dec_tot_mat = _cached_asian_matrices(k_max, False, t_ln)
    u_ah_mat, dec_ah_mat = _cached_asian_matrices(k_max, True, h_ln)
    target_u_tot = 2.0 * p_over - 1.0
    target_u_ah = 2.0 * p_home - 1.0

    def _resid(params: np.ndarray) -> np.ndarray:
        lh, la = float(params[0]), float(params[1])
        ph = _poisson_pmf(k_max, lh)
        pa = _poisson_pmf(k_max, la)
        # 归一化截断尾部，并按非走盘口径 (P(赢)-P(输))/(P(赢)+P(输)) 严格对齐去水概率。
        ph_n = ph / ph.sum()
        pa_n = pa / pa.sum()
        e_tot = float(ph_n @ (u_tot_mat @ pa_n)) / max(1e-9, float(ph_n @ (dec_tot_mat @ pa_n)))
        e_ah = float(ph_n @ (u_ah_mat @ pa_n)) / max(1e-9, float(ph_n @ (dec_ah_mat @ pa_n)))
        return np.array([e_tot - target_u_tot, e_ah - target_u_ah], dtype=float)

    try:
        res = least_squares(
            _resid,
            x0=np.array([mu_h0, mu_a0], dtype=float),
            bounds=(0.05, 6.0),
            xtol=1e-4,
            ftol=1e-4,
            max_nfev=30,
        )
    except ValueError:
        return None
    # 只接受数值有限且方程残差足够小的联合解，失败时交由上层按缺失处理。
    if (res.success and np.all(np.isfinite(res.x)) and np.all(np.isfinite(res.fun))
            and float(np.max(np.abs(res.fun))) < 1e-3):
        return (float(res.x[0]), float(res.x[1]))
    return None


def solve_nb_means(
    total_line: float | None,
    o_over: float | None,
    o_under: float | None,
    ah_line: float | None,
    o_home: float | None,
    o_away: float | None,
    mcat: str,
    is_half: bool = False,
    kappas: Mapping[str, float] | None = None,
) -> tuple[float, float] | None:
    """用双独立负二项分布联合反解角球/牌数主客真实期望均值 (mu_H, mu_A)。

    避免直接将右偏总盘口中位数等效线当成期望均值，从而消除单队角球/牌数派生盘
    被二次中位数压缩下压约 0.25~0.50 档的结构性偏差。
    """
    try:
        vals = tuple(None if v is None or math.isnan(float(v)) else float(v)
                     for v in (total_line, o_over, o_under, ah_line, o_home, o_away))
        k_key = _kappas_cache_key(kappas)
    except (TypeError, ValueError):
        return _solve_nb_means_impl(total_line, o_over, o_under, ah_line, o_home, o_away, mcat, is_half, kappas)
    return _solve_nb_means_cached(*vals, str(mcat), bool(is_half), k_key)


@lru_cache(maxsize=65536)
def _solve_nb_means_cached(
    total_line: float | None, o_over: float | None, o_under: float | None,
    ah_line: float | None, o_home: float | None, o_away: float | None,
    mcat: str, is_half: bool, kappas_key: tuple[tuple[str, float], ...] | None,
) -> tuple[float, float] | None:
    kappas = None if kappas_key is None else dict(kappas_key)
    return _solve_nb_means_impl(total_line, o_over, o_under, ah_line, o_home, o_away, mcat, is_half, kappas)


def _solve_nb_means_impl(
    total_line: float | None, o_over: float | None, o_under: float | None,
    ah_line: float | None, o_home: float | None, o_away: float | None,
    mcat: str, is_half: bool, kappas: Mapping[str, float] | None,
) -> tuple[float, float] | None:
    if mcat == "corner":
        t_mkt = "corner_line_half" if is_half else "corner_line"
        h_mkt = "corner_asian_half" if is_half else "corner_asian"
    elif mcat == "card":
        t_mkt, h_mkt = "card_line", "card_asian"
    else:
        raise ValueError(f"Unsupported mcat for solve_nb_means: {mcat}")

    t_eff = effective_line(total_line, o_over, o_under, t_mkt, kappas=kappas)
    h_eff = effective_line(ah_line, o_home, o_away, h_mkt, kappas=kappas)
    if t_eff is None or h_eff is None:
        return None

    # 初值严格钳位在求解边界 [0.08, 18.0] 内，单条极端盘口不中断整批。
    mu_h0 = float(np.clip(0.5 * (t_eff - h_eff) + 0.1, 0.12, 17.90))
    mu_a0 = float(np.clip(0.5 * (t_eff + h_eff) + 0.1, 0.12, 17.90))

    p_over = de_vig_prob(o_over, o_under)
    p_home = de_vig_prob(o_home, o_away)
    if p_over is None or p_home is None:
        return None

    r_nb = _NB_R.get((mcat, 1 if is_half else 0), None)
    # 求解边界允许均值到 18，使用同一截断误差预算避免优化过程中尾部跳变。
    k_max = _grid_k_max(18.0, r=r_nb)
    t_ln, h_ln = round(float(total_line), 6), round(float(ah_line), 6)
    u_tot_mat, dec_tot_mat = _cached_asian_matrices(k_max, False, t_ln)
    u_ah_mat, dec_ah_mat = _cached_asian_matrices(k_max, True, h_ln)
    target_u_tot = 2.0 * p_over - 1.0
    target_u_ah = 2.0 * p_home - 1.0

    def _resid(params: np.ndarray) -> np.ndarray:
        mh, ma = float(params[0]), float(params[1])
        if r_nb is None:
            ph = _poisson_pmf(k_max, mh)
            pa = _poisson_pmf(k_max, ma)
        else:
            ph = _nbinom_pmf(k_max, r_nb, r_nb / (r_nb + mh))
            pa = _nbinom_pmf(k_max, r_nb, r_nb / (r_nb + ma))
        ph_n = ph / ph.sum()
        pa_n = pa / pa.sum()
        e_tot = float(ph_n @ (u_tot_mat @ pa_n)) / max(1e-9, float(ph_n @ (dec_tot_mat @ pa_n)))
        e_ah = float(ph_n @ (u_ah_mat @ pa_n)) / max(1e-9, float(ph_n @ (dec_ah_mat @ pa_n)))
        return np.array([e_tot - target_u_tot, e_ah - target_u_ah], dtype=float)

    try:
        res = least_squares(
            _resid,
            x0=np.array([mu_h0, mu_a0], dtype=float),
            bounds=(0.08, 18.0),
            xtol=1e-5,
            ftol=1e-5,
            max_nfev=40,
        )
    except ValueError:
        return None
    # 不回退到等效线拆半近似，避免在求解失败时重新引入固定偏差。
    if (res.success and np.all(np.isfinite(res.x)) and np.all(np.isfinite(res.fun))
            and float(np.max(np.abs(res.fun))) < 1e-3):
        return (float(res.x[0]), float(res.x[1]))
    return None


def _single_team_pmf(mu: float, mcat: str, is_half: bool) -> np.ndarray:
    """生成单队计数的离散概率质量向量 (0..k_max)。"""
    mu_c = max(0.05, float(mu))
    r = None if mcat == "goal" else _NB_R.get((mcat, 1 if is_half else 0), None)
    if r is None:
        k_max = _grid_k_max(mu_c)
        pmf = _poisson_pmf(k_max, mu_c)
    else:
        k_max = _grid_k_max(mu_c, r=r)
        p_nb = r / (r + mu_c)
        pmf = _nbinom_pmf(k_max, r, p_nb)
    return pmf


def _asian_over_win_given_dec(pmf: np.ndarray, line: float) -> float:
    """计算在非走盘口径下的公平大方向胜率 (用于匹配港水报价)。"""
    frac = round(abs(line) - math.floor(abs(line)), 4)
    sub_lines = (line - 0.25, line + 0.25) if (abs(frac - 0.25) < 1e-3 or abs(frac - 0.75) < 1e-3) else (line,)
    # 在有效分盘上按赢盘概率 / (赢盘 + 输盘) 计算去水胜率
    e_unit = 0.0
    p_dec = 0.0
    for sl in sub_lines:
        w = l = 0.0
        for k, prob in enumerate(pmf):
            if k > sl + 1e-9:
                w += float(prob)
            elif k < sl - 1e-9:
                l += float(prob)
        e_unit += (w - l)
        p_dec += (w + l)
    e_unit /= len(sub_lines)
    p_dec /= len(sub_lines)
    if p_dec <= 1e-6:
        return 0.5
    return float(np.clip(0.5 + 0.5 * (e_unit / p_dec), 0.05, 0.95))


def team_line_and_hk(
    mu: float | None,
    mcat: str,
    is_half: bool = False,
    overround: float = 1.055,
) -> tuple[Decimal | None, float | None, float | None]:
    """给定单队期望均值 mu，反推最接近公平 50/50 的 0.25 档位及大/小理论港水。"""
    if mu is None or (isinstance(mu, float) and math.isnan(mu)):
        return (None, None, None)
    mu_f = max(0.05, float(mu))
    pmf = _single_team_pmf(mu_f, mcat=mcat, is_half=is_half)

    # 在中心附近生成合法 0.25 步长候选档位（单队盘最低 0.25）
    center_q = max(1, int(round(mu_f * 4.0)))
    first_q = max(1, center_q - 4)
    last_q = center_q + 4
    best_ln = first_q * 0.25
    best_p = 0.5
    best_err = 999.0
    for quarter in range(first_q, last_q + 1):
        ln = quarter * 0.25
        p_o = _asian_over_win_given_dec(pmf, ln)
        err = abs(p_o - 0.5)
        if err < best_err - 1e-9 or (abs(err - best_err) <= 1e-9 and ln < best_ln):
            best_err = err
            best_ln = ln
            best_p = p_o

    hk_over = round(max(0.05, 1.0 / (best_p * overround) - 1.0), 3)
    hk_under = round(max(0.05, 1.0 / ((1.0 - best_p) * overround) - 1.0), 3)
    line_dec = Decimal(str(best_ln)).quantize(Decimal("0.00"))
    return (line_dec, hk_over, hk_under)


def derive_team_totals(
    quotes: Mapping[str, tuple[float, float, float]],
    *,
    include_half_corner: bool = False,
    kappas: Mapping[str, float] | None = None,
) -> dict[str, tuple[float, float, float, float]] | None:
    """由标准市场报价统一反推单队派生盘，键为 home/away_{market}_{ft|h1}。

    报价格式为 {market_key: (line, over_or_home_decimal_odds, under_or_away_decimal_odds)}。
    无完整双边赔率、求解失败或盘口无效时跳过该派生盘，不使用拆半近似回退。
    """
    def valid_quote(key: str) -> tuple[float, float, float] | None:
        value = quotes.get(key)
        if not isinstance(value, (tuple, list)) or len(value) != 3:
            return None
        try:
            line, first, second = (float(v) for v in value)
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in (line, first, second)) or first <= 1 or second <= 1:
            return None
        return line, first, second

    derived: dict[str, tuple[float, float, float, float]] = {}
    market_pairs = (
        ("goal", "ft", "goal_line", "asian_handicap", False),
        ("goal", "h1", "goal_line_half", "asian_handicap_half", True),
        ("corner", "ft", "corner_line", "corner_asian", False),
        ("corner", "h1", "corner_line_half", "corner_asian_half", True),
        ("card", "ft", "card_line", "card_asian", False),
    )
    for mcat, suffix, total_key, handicap_key, is_half in market_pairs:
        total_q, handicap_q = valid_quote(total_key), valid_quote(handicap_key)
        if mcat == "corner" and is_half and handicap_q is None and include_half_corner:
            full_ah = valid_quote("corner_asian")
            if full_ah is not None:
                half_line, home_hk, away_hk = estimate_half_corner_hcap(*full_ah, kappas=kappas)
                if half_line is not None and home_hk is not None and away_hk is not None:
                    handicap_q = (float(half_line), home_hk + 1.0, away_hk + 1.0)
        if total_q is None or handicap_q is None:
            continue
        # 派生只消费有效总盘；拒绝后仍保留独立的让盘和其他品类。
        if total_q[0] < 0:
            continue
        if mcat == "goal":
            means = solve_goal_lambdas(*total_q, *handicap_q, is_half=is_half, kappas=kappas)
        else:
            means = solve_nb_means(*total_q, *handicap_q, mcat=mcat, is_half=is_half, kappas=kappas)
        if means is None or not all(math.isfinite(float(mu)) for mu in means):
            continue
        for side, mu in (("home", means[0]), ("away", means[1])):
            line, over_hk, under_hk = team_line_and_hk(mu, mcat, is_half=is_half)
            if line is not None and over_hk is not None and under_hk is not None:
                derived[f"{side}_{mcat}_{suffix}"] = (
                    float(line), float(mu), float(over_hk), float(under_hk)
                )
    return derived or None


# 孤立让盘缺总盘时的品类基准总均值（仅用于 1D 无参双泊松兜底，不涉及历史赛果回归）
_TYPICAL_TOTAL_MEAN: dict[str, float] = {
    "asian_handicap": 2.65,
    "asian_handicap_half": 1.20,
    "corner_asian": 10.0,
    "corner_asian_half": 4.70,
    "card_asian": 4.30,
}


@lru_cache(maxsize=65536)
def _solve_poisson_total_mean_cached(line_q: float, p_over_q: float) -> float | None:
    """给定标准化总盘线与去水大方向胜率，一维泊松精确反解唯一连续总均值 μ。"""
    lo = 0.05
    hi = max(24.0, line_q + 14.0)

    def _f(mu: float) -> float:
        pmf = _poisson_pmf(_grid_k_max(mu), mu)
        return _asian_over_win_given_dec(pmf, line_q) - p_over_q

    f_lo, f_hi = _f(lo), _f(hi)
    if f_lo >= 0.0:
        return lo
    if f_hi <= 0.0:
        return hi
    try:
        return float(brentq(_f, lo, hi, xtol=1e-5, maxiter=60))
    except ValueError:
        return None


def solve_poisson_total_mean(
    total_line: float | None,
    o_over: float | None,
    o_under: float | None,
    *,
    is_hk: bool = False,
) -> float | None:
    """无参一维泊松反解总大小盘连续预期均值 μ（完全不依赖 κ）。"""
    if total_line is None:
        return None
    try:
        ln = float(total_line)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(ln):
        return None
    p_over = de_vig_prob(o_over, o_under, is_hk=is_hk)
    if p_over is None:
        return ln
    return _solve_poisson_total_mean_cached(round(ln, 4), round(float(p_over), 5))


@lru_cache(maxsize=65536)
def _solve_poisson_hcap_eff_cached(line_q: float, p_home_q: float, total_q: float) -> float | None:
    """给定让盘线、去水主胜率与总均值，一维双泊松反解等效让球线 -(μ_h - μ_a)。"""
    tot = max(0.4, float(total_q))
    target_u = 2.0 * p_home_q - 1.0
    k_max = _grid_k_max(tot)
    u_mat, dec_mat = _cached_asian_matrices(k_max, True, line_q)
    bound = tot - 0.12

    def _f(diff: float) -> float:
        mh = 0.5 * (tot + diff)
        ma = 0.5 * (tot - diff)
        ph = _poisson_pmf(k_max, mh)
        pa = _poisson_pmf(k_max, ma)
        pm = np.outer(ph / ph.sum(), pa / pa.sum())
        e_u = float(np.sum(pm * u_mat)) / max(1e-9, float(np.sum(pm * dec_mat)))
        return e_u - target_u

    f_lo, f_hi = _f(-bound), _f(bound)
    if f_lo >= 0.0:
        return float(bound)
    if f_hi <= 0.0:
        return float(-bound)
    try:
        diff_sol = float(brentq(_f, -bound, bound, xtol=1e-5, maxiter=60))
        # 亚盘让球惯例：主强 (diff > 0) 对应负盘口 eff_line = -diff。
        return -diff_sol
    except ValueError:
        return None


def solve_poisson_hcap_eff(
    ah_line: float | None,
    o_home: float | None,
    o_away: float | None,
    market: str = "asian_handicap",
    *,
    total_mean: float | None = None,
    is_hk: bool = False,
) -> float | None:
    """无参一维双泊松反解孤立让盘等效线 -(μ_h - μ_a)（完全不依赖 κ）。"""
    if ah_line is None:
        return None
    try:
        ln = float(ah_line)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(ln):
        return None
    p_home = de_vig_prob(o_home, o_away, is_hk=is_hk)
    if p_home is None:
        return ln
    tot = float(total_mean) if (total_mean is not None and math.isfinite(float(total_mean)) and float(total_mean) > 0.4) else _TYPICAL_TOTAL_MEAN.get(market, 2.65)
    return _solve_poisson_hcap_eff_cached(round(ln, 4), round(float(p_home), 5), round(tot, 2))


def derive_market_eff_lines(
    quotes: Mapping[str, tuple[float, float, float]],
    *,
    include_half_corner: bool = True,
) -> dict[str, float]:
    """V3.2 零 κ 统一入口：由双泊松联合反解与 1D 泊松反解输出全部主盘连续等效线 eff_line。

    - 总盘与让盘成对存在时共享同一组双泊松 (μ_h, μ_a)：
      total eff = μ_h + μ_a；hcap eff = -(μ_h - μ_a)。
    - 仅存单盘时退回 1D 无参泊松反解，全程不依赖任何历史拟合 κ。
    """
    def _valid(key: str) -> tuple[float, float, float] | None:
        val = quotes.get(key)
        if not isinstance(val, (tuple, list)) or len(val) != 3:
            return None
        try:
            ln, o1, o2 = (float(v) for v in val)
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in (ln, o1, o2)) or o1 <= 1.0 or o2 <= 1.0:
            return None
        return (ln, o1, o2)

    eff: dict[str, float] = {}
    pairs = (
        ("goal", "goal_line", "asian_handicap", False),
        ("goal", "goal_line_half", "asian_handicap_half", True),
        ("corner", "corner_line", "corner_asian", False),
        ("corner", "corner_line_half", "corner_asian_half", True),
        ("card", "card_line", "card_asian", False),
    )
    for mcat, tot_k, ah_k, is_half in pairs:
        tot_q, ah_q = _valid(tot_k), _valid(ah_k)
        solved = None
        if tot_q is not None and ah_q is not None:
            if mcat == "goal":
                solved = solve_goal_lambdas(*tot_q, *ah_q, is_half=is_half)
            else:
                solved = solve_nb_means(*tot_q, *ah_q, mcat=mcat, is_half=is_half)
        if solved is not None and all(math.isfinite(float(x)) for x in solved):
            mh, ma = float(solved[0]), float(solved[1])
            eff[tot_k] = mh + ma
            eff[ah_k] = -(mh - ma)
        else:
            if tot_q is not None:
                mu_tot = solve_poisson_total_mean(*tot_q)
                if mu_tot is not None:
                    eff[tot_k] = float(mu_tot)
            if ah_q is not None:
                h_eff = solve_poisson_hcap_eff(*ah_q, market=ah_k, total_mean=eff.get(tot_k))
                if h_eff is not None:
                    eff[ah_k] = float(h_eff)
    if include_half_corner and "corner_asian_half" not in eff and "corner_asian" in eff:
        eff["corner_asian_half"] = float(DEFAULT_HALF_CORNER_DIFF_ALPHA) * float(eff["corner_asian"])
    return eff


def estimate_half_corner_hcap(
    ft_ah: float | None,
    o_home: float | None,
    o_away: float | None,
    alpha_diff: float = DEFAULT_HALF_CORNER_DIFF_ALPHA,
    kappas: Mapping[str, float] | None = None,
    overround: float = 1.055,
    *,
    h_eff_override: float | None = None,
    total_h1_mean: float | None = None,
) -> tuple[Decimal | None, float | None, float | None]:
    """结合全场让角与双边水位推算「半场主让角*」档位及主/客理论港水。

    传入 h_eff_override（由零 κ 泊松反解得到的全场让角连续等效线）时，
    档位与双边港水均走无参双泊松分布计算，不依赖任何历史拟合 κ。
    """
    if h_eff_override is not None and math.isfinite(float(h_eff_override)):
        h_eff = float(h_eff_override)
    else:
        h_eff = effective_line(ft_ah, o_home, o_away, "corner_asian", kappas=kappas)
    if h_eff is None:
        return (None, None, None)
    h1_cont = float(alpha_diff) * h_eff
    step = Decimal("0.25")
    h1_steps = (Decimal(str(h1_cont)) / step).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    h1_dec = (h1_steps * step).quantize(Decimal("0.00"))

    if h_eff_override is not None and math.isfinite(float(h_eff_override)):
        # 无参双泊松计算半场让角档位对应的公平主胜率
        tot_h1 = float(total_h1_mean) if (total_h1_mean is not None and math.isfinite(float(total_h1_mean)) and float(total_h1_mean) > 0.6) else _TYPICAL_TOTAL_MEAN["corner_asian_half"]
        diff_h1 = float(np.clip(-h1_cont, -(tot_h1 - 0.16), tot_h1 - 0.16))
        mh = max(0.08, 0.5 * (tot_h1 + diff_h1))
        ma = max(0.08, 0.5 * (tot_h1 - diff_h1))
        k_max = _grid_k_max(max(mh, ma))
        u_mat, dec_mat = _cached_asian_matrices(k_max, True, round(float(h1_dec), 6))
        ph = _poisson_pmf(k_max, mh)
        pa = _poisson_pmf(k_max, ma)
        pm = np.outer(ph / ph.sum(), pa / pa.sum())
        e_u = float(np.sum(pm * u_mat)) / max(1e-9, float(np.sum(pm * dec_mat)))
        p_home = float(np.clip(0.5 + 0.5 * e_u, 0.20, 0.80))
    else:
        # 盘口档位四舍五入残差转化为去水主胜概率：H1 - H1_cont > 0 说明主队多拿了让步，主胜率更高
        km_h1 = (DEFAULT_WATER_KAPPAS if kappas is None else kappas).get("corner_asian_half", 3.50)
        delta = float(h1_dec) - h1_cont
        p_home = float(np.clip(0.5 + delta / max(1.0, km_h1), 0.25, 0.75))
    hk_home = round(max(0.05, 1.0 / (p_home * overround) - 1.0), 3)
    hk_away = round(max(0.05, 1.0 / ((1.0 - p_home) * overround) - 1.0), 3)
    return (h1_dec, hk_home, hk_away)


def estimate_shifted_hk(
    hk_main: float | None,
    market: str,
    kappas: Mapping[str, float] | None = None,
    overround: float = 1.055,
) -> float | None:
    """估算真实亚洲盘向安全方向退 0.25 档后的近似港水（仅用于执行层过滤参考）。"""
    if hk_main is None or (isinstance(hk_main, float) and math.isnan(hk_main)):
        return None
    dec_main = to_dec_odds(hk_main, is_hk=True)
    if dec_main is None:
        return None
    km = max(0.8, float((DEFAULT_WATER_KAPPAS if kappas is None else kappas).get(market, 2.5)))
    # 从当前港水反推公平胜率（扣除约半边抽水）
    p_main = float(np.clip(1.0 / (dec_main * overround), 0.08, 0.90))
    # 安全方向退 0.25 档带来 +0.25 / kappa_m 的去水胜率增益
    p_safe = float(np.clip(p_main + 0.25 / km, 0.08, 0.92))
    return round(max(0.05, 1.0 / (p_safe * overround) - 1.0), 3)
