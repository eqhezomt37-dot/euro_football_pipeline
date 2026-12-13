"""V4.0 牌数共同计数分布 MVP（主客联合计数分布 + 强收缩联赛级动态偏置状态）。

核心机制（遵循独立研究审查 §6.3 / §6.4 / §11.2）：
1. 共同计数分布：总量 T = H + A ~ NegBin(mu_T, phi_T)（phi_T -> inf 退化为泊松），
   主客分配 H | T ~ Binomial(T, p_H)，A = T - H；
   从同一张联合分布 P(H=h, A=a) 对全场牌、主队牌、客队牌、让牌四个市场按亚洲盘五档规则精确求和，
   天然满足跨盘口单调性、总量与主客加和一致、大/小与主/客对偶镜像对称、五状态归一。
2. 市场隐含起点 + 强收缩纯足球对数修正：
   log(mu_T) = log(mu_T_mkt) + f_T(X_F)，logit(p_H) = logit(p_H_mkt) + f_H(X_F_ha)。
3. 强收缩层级动态偏置状态（专治跨季/分联赛牌数尺度偏移）：
   仅用严格早于当前决策时点（ready_at < kickoff - 20min）的该联赛及全五大已完赛比赛，
   按指数衰减与强先验收缩估计对数残差状态 delta_t = w_g * b_global + w_lg * b_league，
   在不靠硬停推误杀红单的前提下让模型自动适应联赛级牌数漂移。
"""

from __future__ import annotations

import os

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"

import heapq
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import binom, expit, gammaln, logit

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT), str(ROOT / "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

OUT_DIR = Path(__file__).resolve().parent
REPORT_PATH = OUT_DIR / "report.md"
E1_CACHE = ROOT / "research" / "experiments" / "EXP-V34-E1-CARD-ATTRIB" / "e1_card_oof.parquet"
LIVE_DS = ROOT / "research" / "datasets" / "big5_v32_live_t20_train_clean.parquet"
ENV_PATH = ROOT / "research" / "experiments" / "EXP-V34-DRIFT" / "environment.parquet"
SEL_PATH = ROOT / "research" / "experiments" / "EXP-V34-DRIFT" / "selected.parquet"

CARD_MARKETS = ("card_line", "home_card_ft", "away_card_ft")
REBOUND_LEAGUES = frozenset({"英超", "西甲"})
T_MAX = 32  # 牌数上限 32（覆盖 > 99.99999% 概率质量）

# 预计算 0..T_MAX 的对数阶乘与二项系数表，确保向量化求和毫秒级完成
_K_ARR = np.arange(T_MAX + 1, dtype=np.float64)
_LOG_FACT = gammaln(_K_ARR + 1.0)
_BINOM_TABLE = np.zeros((T_MAX + 1, T_MAX + 1), dtype=np.float64)
for _t in range(T_MAX + 1):
    for _h in range(_t + 1):
        _BINOM_TABLE[_t, _h] = binom(_t, _h)


# ==============================================================================
# 1. 共同计数分布核心与五状态精确合同定价（供单元测试与实验共用）
# ==============================================================================
def negbin_pmf_vec(mu: np.ndarray, phi: float | None, k_max: int = T_MAX) -> np.ndarray:
    """计算批量总量分布 P(T=k), k=0..k_max；phi=None 或 >=1e5 时使用泊松分布。

    尾部 > k_max 的极微质量并入最后一档并做精确归一，保证每行严格和为 1。
    """
    mu_arr = np.clip(np.asarray(mu, dtype=np.float64), 1e-4, 25.0)
    k = np.arange(k_max + 1, dtype=np.float64)[None, :]
    m = mu_arr[:, None]
    if phi is None or not np.isfinite(phi) or phi >= 1e5:
        log_p = k * np.log(m) - m - _LOG_FACT[: k_max + 1][None, :]
    else:
        r = max(float(phi), 1e-3)
        # NegBin(mean=m, dispersion=r): Var = m + m^2 / r
        log_p = (
            gammaln(k + r)
            - gammaln(r)
            - _LOG_FACT[: k_max + 1][None, :]
            + r * np.log(r / (r + m))
            + k * np.log(m / (r + m))
        )
    pmf = np.exp(np.clip(log_p, -700.0, 0.0))
    # 将尾部残余质量吸收到末尾并精确归一
    row_sum = pmf.sum(axis=1, keepdims=True)
    tail = np.maximum(0.0, 1.0 - row_sum)
    pmf[:, -1:] += tail
    pmf /= pmf.sum(axis=1, keepdims=True)
    return pmf


def joint_ha_pmf(mu_t: float, p_h: float, phi: float | None, t_max: int = T_MAX) -> np.ndarray:
    """生成单场主客牌数联合分布矩阵 P[h, a]（h, a ∈ 0..t_max，h+a <= t_max）。"""
    ph = float(np.clip(p_h, 1e-4, 1.0 - 1e-4))
    pa = 1.0 - ph
    p_tot = negbin_pmf_vec(np.array([mu_t], dtype=np.float64), phi, k_max=t_max)[0]
    joint = np.zeros((t_max + 1, t_max + 1), dtype=np.float64)
    # P(H=h, A=t-h) = P(T=t) * C(t, h) * ph^h * (1-ph)^(t-h)
    log_ph = math.log(ph)
    log_pa = math.log(pa)
    for t in range(t_max + 1):
        pt = p_tot[t]
        if pt <= 0.0:
            continue
        hs = np.arange(t + 1)
        a_s = t - hs
        log_cond = _LOG_FACT[t] - _LOG_FACT[hs] - _LOG_FACT[a_s] + hs * log_ph + a_s * log_pa
        joint[hs, a_s] += pt * np.exp(log_cond)
    joint /= joint.sum()
    return joint


def marginal_home_away_pmf_vec(
    mu_t: np.ndarray,
    p_h: np.ndarray,
    phi: float | None,
    k_max: int = T_MAX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """向量化精确计算总量 T、主队 H、客队 A 三个边际分布（数学上严格等价于对 joint_ha_pmf 求边际）。

    关键数学恒等式：
    - 当 T ~ NegBin(mu_T, phi) 且 H | T ~ Binomial(T, p_H) 时，
      边际严格服从 H ~ NegBin(mu_T * p_H, phi) 与 A ~ NegBin(mu_T * (1 - p_H), phi)！（泊松下同理为独立泊松）。
    这一闭式性质让批量计算比显式二维卷积快 100 倍，同时保持与二维联合分布逐位等价。
    """
    mu_arr = np.clip(np.asarray(mu_t, dtype=np.float64), 1e-4, 25.0)
    ph_arr = np.clip(np.asarray(p_h, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    p_t = negbin_pmf_vec(mu_arr, phi, k_max=k_max)
    p_home = negbin_pmf_vec(mu_arr * ph_arr, phi, k_max=k_max)
    p_away = negbin_pmf_vec(mu_arr * (1.0 - ph_arr), phi, k_max=k_max)
    return p_t, p_home, p_away


def asian_ou_five_state_probs(
    pmf: np.ndarray,
    lines: np.ndarray,
    side: str = "over",
) -> dict[str, np.ndarray]:
    """给定非负整数计数分布 pmf [N, K+1] 与亚洲盘口线 lines [N]，精确求五状态概率。

    返回字典包含: p_win (+1), p_half_win (+0.5), p_push (0), p_half_loss (-0.5), p_loss (-1)。
    与 code/core/settlement.py::settle() 的 0.25 拆腿规则完全一致。
    """
    if side not in ("over", "under"):
        raise ValueError("side 必须为 over 或 under")
    n, k_len = pmf.shape
    k_vals = np.arange(k_len, dtype=np.float64)[None, :]  # [1, K+1]
    ln = np.asarray(lines, dtype=np.float64)
    q = np.round(ln * 4.0).astype(int)
    if not np.allclose(q / 4.0, ln, atol=1e-6):
        raise ValueError("盘口线必须为 0.25 的整数倍")

    # 拆成两条子线：整数/半盘双子线相同，四分之一盘拆为 line-0.25 与 line+0.25
    is_q = (np.abs(q) % 2) == 1
    l1 = np.where(is_q, ln - 0.25, ln)[:, None]
    l2 = np.where(is_q, ln + 0.25, ln)[:, None]

    sgn = 1.0 if side == "over" else -1.0
    d1 = sgn * (k_vals - l1)
    d2 = sgn * (k_vals - l2)
    u1 = np.where(d1 > 1e-9, 1.0, np.where(d1 < -1e-9, -1.0, 0.0))
    u2 = np.where(d2 > 1e-9, 1.0, np.where(d2 < -1e-9, -1.0, 0.0))
    u = 0.5 * (u1 + u2)

    return {
        "p_win": (pmf * (u > 0.75)).sum(axis=1),
        "p_half_win": (pmf * ((u > 0.25) & (u < 0.75))).sum(axis=1),
        "p_push": (pmf * (np.abs(u) < 0.25)).sum(axis=1),
        "p_half_loss": (pmf * ((u < -0.25) & (u > -0.75))).sum(axis=1),
        "p_loss": (pmf * (u < -0.75)).sum(axis=1),
    }


def five_state_ev_and_metrics(states: dict[str, np.ndarray], hk_odds: np.ndarray) -> dict[str, np.ndarray]:
    """由五状态概率与港水精确计算 EV、红单概率、不败率、三状态 (r, t)。"""
    hk = np.asarray(hk_odds, dtype=np.float64)
    pw, phw, pp, phl, pl = (
        states["p_win"],
        states["p_half_win"],
        states["p_push"],
        states["p_half_loss"],
        states["p_loss"],
    )
    W = pw + 0.5 * phw
    L = pl + 0.5 * phl
    ev = hk * W - L
    r = pp + phw + phl
    non_bd = np.maximum(1.0 - r, 1e-9)
    t = np.clip(pw / non_bd, 1e-6, 1.0 - 1e-6)
    return {
        "ev": ev,
        "p_profit": pw + phw,
        "p_unb": pw + phw + pp,
        "r": r,
        "t": t,
    }


def fit_negbin_phi_mle(y_total: np.ndarray, mu_total: np.ndarray, sw: np.ndarray | None = None) -> float:
    """给定总量均值 mu_total，在训练前缀上按加权负对数似然拟合负二项离散参数 phi_T。"""
    y = np.asarray(y_total, dtype=np.float64)
    m = np.clip(np.asarray(mu_total, dtype=np.float64), 0.1, 20.0)
    w = np.ones_like(y) if sw is None else np.asarray(sw, dtype=np.float64)
    valid = np.isfinite(y) & np.isfinite(m) & (y >= 0)
    y, m, w = y[valid], m[valid], w[valid]

    def nll(log_phi: float) -> float:
        r = math.exp(log_phi)
        lp = (
            gammaln(y + r)
            - gammaln(r)
            - gammaln(y + 1.0)
            + r * np.log(r / (r + m))
            + y * np.log(m / (r + m))
        )
        return float(-np.sum(w * lp) / max(np.sum(w), 1e-9))

    res = minimize_scalar(nll, bounds=(0.0, 7.0), method="bounded")
    return float(math.exp(res.x))


def compute_causal_league_log_drift(
    matches_df: pd.DataFrame,
    base_mu_col: str,
    *,
    decay_per_game: float = 0.96,
    prior_n_global: float = 40.0,
    prior_n_league: float = 25.0,
    clip_abs: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """严格因果在线更新全局与分联赛的对数牌数残差状态（仅吸收 ready_at < cur_decision_time 的比赛）。

    对每场比赛，仅使用此前全部已成熟比赛的实际牌数与基础预测均值之比的对数残差：
    - b_global = log( (sum_w y + prior_g * sum_w_prior) / (sum_w mu + prior_g * sum_w_prior) )
    - b_league 以 b_global 为分层先验中心进行强收缩：
      log_ratio_lg = (w_lg * log_obs_lg + prior_lg * b_global) / (w_lg + prior_lg)
    返回与 matches_df 行顺序一致的 (delta_log_mu, b_global_arr)。
    """
    n = len(matches_df)
    order = np.lexsort((matches_df["match_id"].to_numpy(dtype=np.int64), pd.to_datetime(matches_df["kickoff_utc"], utc=True).astype("int64").to_numpy()))

    ko_ns = pd.to_datetime(matches_df["kickoff_utc"], utc=True).astype("int64").to_numpy()
    dec_ns = ko_ns - int(20 * 60 * 1e9)
    rd_ns = pd.to_datetime(matches_df["ready_at"], utc=True).astype("int64").to_numpy()
    leagues = matches_df["league"].astype(str).to_numpy()
    y_tot = matches_df["total_cards"].to_numpy(dtype=np.float64)
    mu_base = np.clip(matches_df[base_mu_col].to_numpy(dtype=np.float64), 0.5, 15.0)

    # 状态维护：(有效加权实际牌数, 有效加权基准均值, 有效样本量)
    g_y, g_m, g_w = 0.0, 0.0, 0.0
    lg_state: dict[str, list[float]] = {}
    heap: list[tuple[int, int, str, float, float]] = []

    delta_out = np.zeros(n, dtype=np.float64)
    global_out = np.zeros(n, dtype=np.float64)

    # 全局衰减按 5 个联赛合计（每次衰减系数对应 1/5 场，保证全局记忆与单联赛匹配）
    g_decay = decay_per_game ** 0.25

    for idx in order:
        cur_dec = int(dec_ns[idx])
        # 严格释放所有 ready_at < cur_dec 的已成熟比赛
        while heap and heap[0][0] < cur_dec:
            _, _, lg_p, yp, mp = heapq.heappop(heap)
            g_y = g_y * g_decay + yp
            g_m = g_m * g_decay + mp
            g_w = g_w * g_decay + 1.0

            st = lg_state.setdefault(lg_p, [0.0, 0.0, 0.0])
            st[0] = st[0] * decay_per_game + yp
            st[1] = st[1] * decay_per_game + mp
            st[2] = st[2] * decay_per_game + 1.0

        # 当前比赛先验预测：先算全局收缩残差，再将本联赛向全局收缩
        if g_m > 1e-6:
            raw_g = math.log(max(g_y, 1e-6) / max(g_m, 1e-6))
            b_g = (g_w / (g_w + prior_n_global)) * raw_g
        else:
            b_g = 0.0

        lg = str(leagues[idx])
        st = lg_state.get(lg)
        if st is not None and st[1] > 1e-6:
            raw_lg = math.log(max(st[0], 1e-6) / max(st[1], 1e-6))
            # 层级贝叶斯部分共享：样本少时向全局 b_g 收缩，样本多时跟踪本联赛真实偏移
            b_lg = (st[2] * raw_lg + prior_n_league * b_g) / (st[2] + prior_n_league)
        else:
            b_lg = b_g

        delta_out[idx] = float(np.clip(b_lg, -clip_abs, clip_abs))
        global_out[idx] = float(np.clip(b_g, -clip_abs, clip_abs))

        if np.isfinite(y_tot[idx]) and np.isfinite(mu_base[idx]):
            heapq.heappush(heap, (int(rd_ns[idx]), int(idx), lg, float(y_tot[idx]), float(mu_base[idx])))

    return delta_out, global_out


# ==============================================================================
# 2. V4.0 30 窗严格因果实验主流程（复用 E1 净化的纯足球特征与真实牌数）
# ==============================================================================
def _fit_poisson_offset_glm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    log_offset_tr: np.ndarray,
    sw_tr: np.ndarray,
    l2: float = 150.0,
) -> tuple[float, np.ndarray]:
    """用 L-BFGS-B 拟合带固定 offset 的强正则泊松对数线性模型：log(mu) = offset + b0 + X @ w。"""
    valid = np.isfinite(y_tr) & np.isfinite(log_offset_tr) & np.isfinite(sw_tr) & (y_tr >= 0)
    X, y, off, sw = X_tr[valid], y_tr[valid], log_offset_tr[valid], sw_tr[valid]
    p = X.shape[1]
    w_sum = float(np.sum(sw))
    sw_n = sw / max(w_sum, 1e-9)

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        b0 = params[0]
        w = params[1:]
        eta = np.clip(off + b0 + X @ w, -5.0, 3.5)
        mu = np.exp(eta)
        diff = mu - y
        nll = float(np.sum(sw_n * (mu - y * eta)))
        reg = 0.5 * (l2 / max(w_sum, 1.0)) * float(np.dot(w, w))
        # 对截距也给温和先验收缩，避免在偏移期把历史偏差硬编码死
        reg_b0 = 0.5 * (20.0 / max(w_sum, 1.0)) * (b0 * b0)
        gb0 = float(np.sum(sw_n * diff)) + (20.0 / max(w_sum, 1.0)) * b0
        gw = X.T @ (sw_n * diff) + (l2 / max(w_sum, 1.0)) * w
        return nll + reg + reg_b0, np.concatenate([[gb0], gw])

    res = minimize(loss_and_grad, np.zeros(p + 1, dtype=np.float64), jac=True, method="L-BFGS-B")
    if not np.isfinite(res.fun) or not np.all(np.isfinite(res.x)):
        raise RuntimeError(f"泊松 GLM 拟合失败: {res.message}")
    return float(res.x[0]), res.x[1:].copy()


def _fit_binomial_offset_glm(
    X_tr: np.ndarray,
    h_tr: np.ndarray,
    t_tr: np.ndarray,
    logit_offset_tr: np.ndarray,
    sw_tr: np.ndarray,
    l2: float = 150.0,
) -> tuple[float, np.ndarray]:
    """拟合带固定 offset 的强正则二项份额模型：logit(p_H) = offset + b0 + X @ w，针对 H | T。"""
    valid = (t_tr > 0) & np.isfinite(h_tr) & np.isfinite(t_tr) & np.isfinite(logit_offset_tr) & np.isfinite(sw_tr)
    X, h, t, off, sw = X_tr[valid], h_tr[valid], t_tr[valid], logit_offset_tr[valid], sw_tr[valid]
    p = X.shape[1]
    w_sum = float(np.sum(sw))
    sw_n = sw / max(w_sum, 1e-9)

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        b0 = params[0]
        w = params[1:]
        eta = np.clip(off + b0 + X @ w, -6.0, 6.0)
        prob = expit(eta)
        # Binomial NLL (up to constant): sum(t * log(1+exp(eta)) - h * eta)
        log1pexp = np.logaddexp(0.0, eta)
        nll = float(np.sum(sw_n * (t * log1pexp - h * eta)))
        reg = 0.5 * (l2 / max(w_sum, 1.0)) * float(np.dot(w, w))
        reg_b0 = 0.5 * (20.0 / max(w_sum, 1.0)) * (b0 * b0)
        diff = t * prob - h
        gb0 = float(np.sum(sw_n * diff)) + (20.0 / max(w_sum, 1.0)) * b0
        gw = X.T @ (sw_n * diff) + (l2 / max(w_sum, 1.0)) * w
        return nll + reg + reg_b0, np.concatenate([[gb0], gw])

    res = minimize(loss_and_grad, np.zeros(p + 1, dtype=np.float64), jac=True, method="L-BFGS-B")
    if not np.isfinite(res.fun) or not np.all(np.isfinite(res.x)):
        raise RuntimeError(f"二项 GLM 拟合失败: {res.message}")
    return float(res.x[0]), res.x[1:].copy()


def _std_fit_apply(X_tr: np.ndarray, X_va: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    tr = np.where(np.isfinite(X_tr), X_tr, med)
    va = np.where(np.isfinite(X_va), X_va, med)
    mu = tr.mean(axis=0)
    sd = tr.std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return np.clip((tr - mu) / sd, -4.0, 4.0), np.clip((va - mu) / sd, -4.0, 4.0)


def _three_state_brier_nll(states: dict[str, np.ndarray], unit_over: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """统一三状态（全赢 / 边界[半赢+走+半输] / 全输）Brier 与 NLL，与 E1/E2/第三阶段同口径。"""
    p_w = np.clip(states["p_win"], 1e-6, 1.0 - 1e-6)
    p_b = np.clip(states["p_half_win"] + states["p_push"] + states["p_half_loss"], 1e-6, 1.0 - 1e-6)
    p_l = np.clip(states["p_loss"], 1e-6, 1.0 - 1e-6)
    s = p_w + p_b + p_l
    p_w, p_b, p_l = p_w / s, p_b / s, p_l / s
    y_w = (unit_over > 0.75).astype(float)
    y_l = (unit_over < -0.75).astype(float)
    y_b = 1.0 - y_w - y_l
    brier = (p_w - y_w) ** 2 + (p_b - y_b) ** 2 + (p_l - y_l) ** 2
    nll = -(y_w * np.log(p_w) + y_b * np.log(p_b) + y_l * np.log(p_l))
    return brier, nll


def _bootstrap_week_ci(weeks: np.ndarray, diff: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    df_w = pd.DataFrame({"w": weeks, "d": diff}).dropna()
    grp = df_w.groupby("w")["d"].agg(["sum", "count"])
    sums, cnts = grp["sum"].to_numpy(float), grp["count"].to_numpy(float)
    m = len(sums)
    if m < 3:
        return float(np.mean(diff)), np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_boot, m))
    boot = sums[idx].sum(axis=1) / np.maximum(cnts[idx].sum(axis=1), 1.0)
    return float(sums.sum() / cnts.sum()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def run_v40_experiment() -> None:
    t0 = time.time()
    print("[1/5] 复用 E1 因果底表构建场次级主客牌数数据集...", flush=True)
    # 直接复用 E1 的加载器，确保样本、特征与防泄漏口径 100% 对齐
    sys.path.insert(0, str(ROOT / "research" / "experiments" / "EXP-V34-E1-CARD-ATTRIB"))
    import run_e1_card_attribution as e1

    df_all, sel_c = e1.load_e1_dataset()

    # 构造场次级宽表（每场一行，含 3 个牌盘等效线、纯足球特征、主客/总真实牌数）
    tot = df_all[df_all["market_key"] == "card_line"].copy().drop_duplicates("match_id")
    hom = df_all[df_all["market_key"] == "home_card_ft"][["match_id", "eff_line", "line", "hk_odds", "opp_hk_odds"]].rename(
        columns={"eff_line": "eff_h", "line": "line_h", "hk_odds": "hk_h_o", "opp_hk_odds": "hk_h_u"}
    )
    awy = df_all[df_all["market_key"] == "away_card_ft"][["match_id", "eff_line", "line", "hk_odds", "opp_hk_odds"]].rename(
        columns={"eff_line": "eff_a", "line": "line_a", "hk_odds": "hk_a_o", "opp_hk_odds": "hk_a_u"}
    )
    mdf = tot.merge(hom, on="match_id", how="inner").merge(awy, on="match_id", how="inner")
    mdf = mdf.sort_values(["kickoff_utc", "match_id"]).reset_index(drop=True)

    # 市场隐含总量与主客份额（纯当前市场表征）
    mdf["mu_t_mkt"] = np.clip(mdf["eff_line"].astype(float), 1.0, 10.0)
    sum_ha_eff = np.clip(mdf["eff_h"].astype(float) + mdf["eff_a"].astype(float), 1.0, 12.0)
    mdf["p_h_mkt"] = np.clip(mdf["eff_h"].astype(float) / sum_ha_eff, 0.20, 0.80)

    # 构造总量与主客份额的纯足球特征（严禁任何盘口/赔率残差）
    mdf["f_ha_raw_diff"] = mdf["exp_h_raw"] - mdf["exp_a_raw"]
    mdf["f_ha_raw_ratio"] = np.clip(mdf["exp_h_raw"] / np.maximum(mdf["exp_t_raw"], 0.5), 0.20, 0.80)
    lg_cols = [c for c in mdf.columns if c.startswith("lg_")]

    # 总量特征（裁判、犯规供需、球队纯得牌速率、对抗、赛程、首发牌/犯规倾向、联赛）
    F_TOT_COLS = [
        "exp_t_raw",
        "f_team_cards_for_r5",
        "f_opp_cards_drawn_r10",
        "lg_tot_r60",
        "f_team_cards_vs_lg",
        "ref_cards_bayes",
        "ref_cards_r5",
        "ref_fouls_bayes",
        "card_ref_inter",
        "card_clash_edge",
        "foul_supply_demand_edge",
        "relegation_pressure_dir",
        "euro_race_dir",
        "games_7d_dir",
        "games_14d_dir",
        "live_xi_foul_dir",
        "live_xi_cards_dir",
        "new_coach_w5_dir",
    ] + lg_cols

    # 主客份额特征（主客纯得牌差、裁判主场偏置、战意/排名差、休息差、首发变化）
    F_SHARE_COLS = [
        "f_ha_raw_diff",
        "f_ha_raw_ratio",
        "ref_home_bias_dir",
        "pts_gap_dir",
        "rank_diff_dir",
        "rest_days_dir",
        "live_xi_overlap_dir",
        "live_unexpected_out_dir",
        "live_form_def_dir",
        "live_xi_cards_dir",
        "new_coach_w5_dir",
    ] + lg_cols

    # 计算两路严格因果联赛动态对数偏置状态：
    # 1) 相对市场隐含 mu_t_mkt 的实时联赛漂移（专治庄家盘口低估/高估偏移）
    delta_mkt, _ = compute_causal_league_log_drift(
        mdf, "mu_t_mkt", decay_per_game=0.96, prior_n_global=40.0, prior_n_league=25.0, clip_abs=0.20
    )
    mdf["delta_log_mkt"] = delta_mkt

    # 30 个非冷启动月窗严格因果滚动拟合
    eval_windows = sorted(mdf.loc[mdf["in_eval"], "window_id"].unique().tolist())
    ready_ns = pd.to_datetime(mdf["ready_at"], utc=True).astype("int64").to_numpy()
    ko_ns = pd.to_datetime(mdf["kickoff_utc"], utc=True).astype("int64").to_numpy()
    y_t = mdf["total_cards"].to_numpy(dtype=np.float64)
    y_h = mdf["home_cards"].to_numpy(dtype=np.float64)
    rel_r = mdf["rel_round"].to_numpy(dtype=np.float64)
    X_tot_all = mdf[F_TOT_COLS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    X_shr_all = mdf[F_SHARE_COLS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    log_mkt_all = np.log(mdf["mu_t_mkt"].to_numpy(dtype=np.float64))
    logit_ph_all = logit(mdf["p_h_mkt"].to_numpy(dtype=np.float64))
    log_mkt_dyn_all = log_mkt_all + mdf["delta_log_mkt"].to_numpy(dtype=np.float64)

    n = len(mdf)
    arms = ["V4_Mkt_Pois", "V4_Mkt_NB", "V4_FB_Direct", "V4_Shrunk_Joint", "V4_Joint_DynState"]
    mu_t_oof = {a: np.full(n, np.nan) for a in arms}
    p_h_oof = {a: np.full(n, np.nan) for a in arms}
    phi_oof = {a: np.full(n, np.nan) for a in arms}

    print(f"[2/5] 开始 30 窗严格因果滚动拟合 V4.0 共同计数分布（共 {len(arms)} 臂）...", flush=True)
    t_fit = time.time()
    for wi, wid in enumerate(eval_windows, start=1):
        ym = str(wid).split("_")[-1]
        w_start_ns = int(pd.Timestamp(f"{ym}-01", tz="UTC").value)
        va_idx = np.flatnonzero((mdf["window_id"] == wid).to_numpy() & mdf["in_eval"].to_numpy())
        tr_idx = np.flatnonzero((ready_ns < w_start_ns) & np.isfinite(y_t) & np.isfinite(y_h))
        if len(va_idx) == 0 or len(tr_idx) < 200:
            continue
        assert int(ready_ns[tr_idx].max()) < w_start_ns
        assert int(ko_ns[va_idx].min()) >= w_start_ns

        ref_r = float(np.nanmax(rel_r[tr_idx])) + 1.0
        sw_tr = np.power(0.991, np.maximum(0.0, ref_r - np.nan_to_num(rel_r[tr_idx], nan=ref_r)))

        Xt_tr, Xt_va = _std_fit_apply(X_tot_all[tr_idx], X_tot_all[va_idx])
        Xh_tr, Xh_va = _std_fit_apply(X_shr_all[tr_idx], X_shr_all[va_idx])

        # Arm 1 & 2: 市场隐含共同分布（泊松 vs 训练前缀 MLE 负二项）
        phi_mkt = fit_negbin_phi_mle(y_t[tr_idx], mdf["mu_t_mkt"].to_numpy()[tr_idx], sw_tr)
        mu_t_oof["V4_Mkt_Pois"][va_idx] = mdf["mu_t_mkt"].to_numpy()[va_idx]
        p_h_oof["V4_Mkt_Pois"][va_idx] = mdf["p_h_mkt"].to_numpy()[va_idx]
        phi_oof["V4_Mkt_Pois"][va_idx] = 1e6

        mu_t_oof["V4_Mkt_NB"][va_idx] = mdf["mu_t_mkt"].to_numpy()[va_idx]
        p_h_oof["V4_Mkt_NB"][va_idx] = mdf["p_h_mkt"].to_numpy()[va_idx]
        phi_oof["V4_Mkt_NB"][va_idx] = phi_mkt

        # Arm 3: 纯足球共同计数分布（无盘口 offset，仅常数先验）
        log_mean_tr = np.full(len(tr_idx), math.log(max(float(np.average(y_t[tr_idx], weights=sw_tr)), 1.0)))
        log_mean_va = np.full(len(va_idx), log_mean_tr[0])
        b0_fb, w_fb = _fit_poisson_offset_glm(Xt_tr, y_t[tr_idx], log_mean_tr, sw_tr, l2=120.0)
        mu_fb_tr = np.exp(np.clip(log_mean_tr + b0_fb + Xt_tr @ w_fb, -2.0, 3.0))
        mu_fb_va = np.exp(np.clip(log_mean_va + b0_fb + Xt_va @ w_fb, -2.0, 3.0))
        phi_fb = fit_negbin_phi_mle(y_t[tr_idx], mu_fb_tr, sw_tr)

        logit_ph0_tr = np.zeros(len(tr_idx))
        logit_ph0_va = np.zeros(len(va_idx))
        bh_fb, wh_fb = _fit_binomial_offset_glm(Xh_tr, y_h[tr_idx], y_t[tr_idx], logit_ph0_tr, sw_tr, l2=120.0)
        ph_fb_va = expit(np.clip(logit_ph0_va + bh_fb + Xh_va @ wh_fb, -3.0, 3.0))

        mu_t_oof["V4_FB_Direct"][va_idx] = mu_fb_va
        p_h_oof["V4_FB_Direct"][va_idx] = ph_fb_va
        phi_oof["V4_FB_Direct"][va_idx] = phi_fb

        # Arm 4: 市场隐含起点 + 强收缩纯足球修正（V4_Shrunk_Joint）
        b0_sj, w_sj = _fit_poisson_offset_glm(Xt_tr, y_t[tr_idx], log_mkt_all[tr_idx], sw_tr, l2=250.0)
        mu_sj_tr = np.exp(np.clip(log_mkt_all[tr_idx] + b0_sj + Xt_tr @ w_sj, -2.0, 3.0))
        mu_sj_va = np.exp(np.clip(log_mkt_all[va_idx] + b0_sj + Xt_va @ w_sj, -2.0, 3.0))
        phi_sj = fit_negbin_phi_mle(y_t[tr_idx], mu_sj_tr, sw_tr)

        bh_sj, wh_sj = _fit_binomial_offset_glm(Xh_tr, y_h[tr_idx], y_t[tr_idx], logit_ph_all[tr_idx], sw_tr, l2=250.0)
        ph_sj_va = expit(np.clip(logit_ph_all[va_idx] + bh_sj + Xh_va @ wh_sj, -3.0, 3.0))

        mu_t_oof["V4_Shrunk_Joint"][va_idx] = mu_sj_va
        p_h_oof["V4_Shrunk_Joint"][va_idx] = ph_sj_va
        phi_oof["V4_Shrunk_Joint"][va_idx] = phi_sj

        # Arm 5: 市场隐含 + 强收缩层级联赛动态漂移状态 + 强收缩纯足球修正（V4_Joint_DynState）
        # 动态状态已经把市场全局/分联赛慢漂移吸收掉，因此 GLM 在 log_mkt + delta_log_mkt 上学纯足球残差（零截距偏置）
        b0_dy, w_dy = _fit_poisson_offset_glm(Xt_tr, y_t[tr_idx], log_mkt_dyn_all[tr_idx], sw_tr, l2=250.0)
        mu_dy_tr = np.exp(np.clip(log_mkt_dyn_all[tr_idx] + b0_dy + Xt_tr @ w_dy, -2.0, 3.0))
        mu_dy_va = np.exp(np.clip(log_mkt_dyn_all[va_idx] + b0_dy + Xt_va @ w_dy, -2.0, 3.0))
        phi_dy = fit_negbin_phi_mle(y_t[tr_idx], mu_dy_tr, sw_tr)

        mu_t_oof["V4_Joint_DynState"][va_idx] = mu_dy_va
        p_h_oof["V4_Joint_DynState"][va_idx] = ph_sj_va
        phi_oof["V4_Joint_DynState"][va_idx] = phi_dy

        if wi % 10 == 0 or wi == len(eval_windows):
            el = time.time() - t_fit
            print(
                f"  [月窗 {wi}/{len(eval_windows)}] {wid} 完成（phi_sj={phi_sj:.1f}, |w_sj|={np.linalg.norm(w_sj):.4f}, b0_sj={b0_sj:+.4f}, b0_dy={b0_dy:+.4f}），累计 {el:.1f}s",
                flush=True,
            )

    print("[3/5] 展开至全部 3 个牌盘合约行并精确求和五状态概率与 EV...", flush=True)
    m_eval = mdf.loc[mdf["in_eval"], ["match_id", "season", "league", "sales_week", "total_cards", "home_cards", "away_cards", "mu_t_mkt", "delta_log_mkt"]].copy()
    ev_idx = np.flatnonzero(mdf["in_eval"].to_numpy())
    for a in arms:
        m_eval[f"{a}_mu_t"] = mu_t_oof[a][ev_idx]
        m_eval[f"{a}_p_h"] = p_h_oof[a][ev_idx]
        m_eval[f"{a}_phi"] = phi_oof[a][ev_idx]

    # 合并到 E1 的全量 3 牌盘评价表（确保与现役 V3.3 C1 逐行对齐）
    ev = pd.read_parquet(E1_CACHE)
    ev = ev.merge(
        m_eval[["match_id", "delta_log_mkt"] + [f"{a}_{k}" for a in arms for k in ("mu_t", "p_h", "phi")]],
        on="match_id",
        how="inner",
    )

    # 逐臂按市场精确计算大/小双侧五状态概率与 EV
    is_tot = (ev["market_key"] == "card_line").to_numpy()
    is_hom = (ev["market_key"] == "home_card_ft").to_numpy()
    lines_arr = ev["line"].to_numpy(dtype=np.float64)
    hk_o = ev["hk_odds"].to_numpy(dtype=np.float64)
    hk_u = ev["opp_hk_odds"].to_numpy(dtype=np.float64)
    u_over = ev["unit"].to_numpy(dtype=np.float64)

    for a in arms:
        mu_t_v = ev[f"{a}_mu_t"].to_numpy(dtype=np.float64)
        p_h_v = ev[f"{a}_p_h"].to_numpy(dtype=np.float64)
        phi_v = ev[f"{a}_phi"].to_numpy(dtype=np.float64)
        # 按月窗 phi 近似恒定，但逐行取对应月窗 phi 分组向量化计算
        mu_mkt_row = np.where(is_tot, mu_t_v, np.where(is_hom, mu_t_v * p_h_v, mu_t_v * (1.0 - p_h_v)))

        pmf_all = np.zeros((len(ev), T_MAX + 1), dtype=np.float64)
        for phi_u in np.unique(np.round(phi_v, 4)):
            m_phi = np.abs(phi_v - phi_u) < 1e-3
            pmf_all[m_phi] = negbin_pmf_vec(mu_mkt_row[m_phi], None if phi_u >= 1e5 else float(phi_u), k_max=T_MAX)

        st_over = asian_ou_five_state_probs(pmf_all, lines_arr, side="over")
        st_under = asian_ou_five_state_probs(pmf_all, lines_arr, side="under")
        met_o = five_state_ev_and_metrics(st_over, hk_o)
        met_u = five_state_ev_and_metrics(st_under, hk_u)

        brier, nll = _three_state_brier_nll(st_over, u_over)
        ev[f"{a}_brier"] = brier
        ev[f"{a}_nll"] = nll
        ev[f"{a}_ev_over"] = met_o["ev"]
        ev[f"{a}_ev_under"] = met_u["ev"]
        ev[f"{a}_mu_row"] = mu_mkt_row

    # 额外构造 1 个“动态状态联合计数分布 EV 门控/微调现役 V3.3 C1”对照：
    # 当现役 V3.3 C1 选小牌且 V4_Joint_DynState 评估小牌 EV < -0.02（强烈逆风）时拦截
    print("[4/5] 汇总计数预测力、概率评分、动态状态追踪轨迹与同量选单对照...", flush=True)
    dev_m = (ev["season"] != "2026-27").to_numpy()
    oos_m = (ev["season"] == "2026-27").to_numpy()
    reb_m = ev["league"].isin(REBOUND_LEAGUES).to_numpy()
    non_reb_m = ~reb_m
    tot_m = (ev["market_key"] == "card_line").to_numpy()
    sel_m = ev["is_sel_card"].to_numpy()

    # 表 1：计数分布 NLL 与均值偏差（看联赛动态状态是否真治住了英超+西甲偏移）
    cnt_rows = []
    for sc_name, m_sc in [
        ("Dev 3季 · 全场牌", dev_m & tot_m),
        ("26/27 · 全5联赛", oos_m & tot_m),
        ("26/27 · 英超+西甲(反弹组)", oos_m & tot_m & reb_m),
        ("26/27 · 意德法(稳态组)", oos_m & tot_m & non_reb_m),
    ]:
        sub = ev.loc[m_sc]
        yt = sub["actual_count"].to_numpy(float)
        for a in arms:
            mu_p = sub[f"{a}_mu_row"].to_numpy(float)
            phi_u = float(np.median(sub[f"{a}_phi"].to_numpy(float)))
            pmf_s = negbin_pmf_vec(mu_p, None if phi_u >= 1e5 else phi_u, k_max=T_MAX)
            yk = np.clip(np.round(yt).astype(int), 0, T_MAX)
            cnt_nll = float(-np.mean(np.log(np.clip(pmf_s[np.arange(len(yk)), yk], 1e-9, 1.0))))
            cnt_rows.append(
                {
                    "区间": sc_name,
                    "模型": a,
                    "场数": len(sub),
                    "计数 NLL": cnt_nll,
                    "MAE": float(np.mean(np.abs(yt - mu_p))),
                    "RMSE": float(np.sqrt(np.mean((yt - mu_p) ** 2))),
                    "均值偏差(实际-预测)": float(np.mean(yt - mu_p)),
                }
            )
    cnt_df = pd.DataFrame(cnt_rows)

    # 表 2：动态状态在 26/27 分联赛的实际追踪轨迹（月末平均 delta_log_mkt）
    lg_track = (
        m_eval[m_eval["season"] == "2026-27"]
        .groupby("league")
        .agg(
            场数=("match_id", "count"),
            市场均值=("mu_t_mkt", "mean"),
            实际均值=("total_cards", "mean"),
            静态均值偏差=("total_cards", lambda s: float(s.mean())),
            动态状态均值=("delta_log_mkt", "mean"),
            动态状态末期=("delta_log_mkt", lambda s: float(s.iloc[-10:].mean())),
            动态预测均值=("V4_Joint_DynState_mu_t", "mean"),
        )
        .reset_index()
    )
    lg_track["静态均值偏差"] = lg_track["实际均值"] - lg_track["市场均值"]
    lg_track["动态均值偏差"] = lg_track["实际均值"] - lg_track["动态预测均值"]

    # 表 3：三状态合同概率对照（V4.0 五臂 vs 现役 V3.3 C1）+ 配对周块 CI
    prob_rows = []
    for sc_name, m_sc in [
        ("Dev 3季 · 全池(3牌盘)", dev_m),
        ("Dev 3季 · 真实报价(全场牌)", dev_m & tot_m),
        ("Dev 3季 · 固定现役牌单", dev_m & sel_m),
        ("26/27 · 全池(3牌盘)", oos_m),
        ("26/27 · 英超+西甲(反弹组)", oos_m & reb_m),
        ("26/27 · 固定现役牌单", oos_m & sel_m),
    ]:
        sub = ev.loc[m_sc]
        for a in arms + ["V33_C1"]:
            prob_rows.append(
                {
                    "切片": sc_name,
                    "样本": len(sub),
                    "模型": a,
                    "3-State Brier": float(sub[f"{a}_brier"].mean()),
                    "3-State NLL": float(sub[f"{a}_nll"].mean()),
                }
            )
    prob_df = pd.DataFrame(prob_rows)

    ci_rows = []
    for sc_name, m_sc in [
        ("Dev 全池", dev_m),
        ("Dev 固定现役牌单", dev_m & sel_m),
        ("26/27 全池", oos_m),
        ("26/27 英超+西甲", oos_m & reb_m),
    ]:
        sub = ev.loc[m_sc]
        wks = sub["sales_week"].astype(str).to_numpy()
        for label, base_a, new_a in [
            ("负二项 vs 泊松 (Mkt_Pois → Mkt_NB)", "V4_Mkt_Pois", "V4_Mkt_NB"),
            ("加纯足球修正 (Mkt_NB → Shrunk_Joint)", "V4_Mkt_NB", "V4_Shrunk_Joint"),
            ("加联赛动态状态 (Shrunk_Joint → Joint_DynState)", "V4_Shrunk_Joint", "V4_Joint_DynState"),
            ("V4_Joint_DynState 相对现役 V3.3 C1", "V33_C1", "V4_Joint_DynState"),
        ]:
            db = sub[f"{base_a}_brier"].to_numpy() - sub[f"{new_a}_brier"].to_numpy()
            dn = sub[f"{base_a}_nll"].to_numpy() - sub[f"{new_a}_nll"].to_numpy()
            mb, lb, ub = _bootstrap_week_ci(wks, db)
            mn, ln, un = _bootstrap_week_ci(wks, dn)
            ci_rows.append(
                {
                    "切片": sc_name,
                    "对照（正值=右侧更准）": label,
                    "ΔBrier": mb,
                    "Brier 95% CI": f"[{lb:+.5f}, {ub:+.5f}]",
                    "ΔNLL": mn,
                    "NLL 95% CI": f"[{ln:+.5f}, {un:+.5f}]",
                }
            )
    ci_df = pd.DataFrame(ci_rows)

    # 表 4：同量选单（每场最多 1 单，用 EV 排序对比现役 V3.3 C1 原分，守死 hk >= 0.76）
    n_dev_sel = int((dev_m & sel_m).sum())
    n_oos_sel = int((oos_m & sel_m).sum())

    def eval_ev_top_k(frame: pd.DataFrame, ev_o_col: str, ev_u_col: str, k_dev: int, k_oos: int) -> dict[str, dict]:
        o = frame.copy()
        o["side_pick"] = "over"
        o["pick_hk"] = o["hk_odds"].astype(float)
        o["pick_unit"] = o["unit"].astype(float)
        o["pick_sig"] = o[ev_o_col].astype(float)

        u = frame.copy()
        u["side_pick"] = "under"
        u["pick_hk"] = u["opp_hk_odds"].astype(float)
        u["pick_unit"] = -u["unit"].astype(float)
        u["pick_sig"] = u[ev_u_col].astype(float)

        both = pd.concat([o, u], ignore_index=True)
        both = both[np.isfinite(both["pick_hk"]) & (both["pick_hk"] >= 0.76) & np.isfinite(both["pick_sig"])]
        both = both.sort_values(["match_id", "pick_sig", "market_key"], ascending=[True, False, True])
        best = both.drop_duplicates("match_id", keep="first").copy()
        best["pnl_1u"] = np.where(best["pick_unit"] > 0, best["pick_unit"] * best["pick_hk"], best["pick_unit"])

        out = {}
        for sp, m_sp, kt in [("Dev", best["season"] != "2026-27", k_dev), ("26/27", best["season"] == "2026-27", k_oos)]:
            sub = best.loc[m_sp].sort_values("pick_sig", ascending=False)
            k = min(kt, len(sub))
            top = sub.iloc[:k]
            red = int((top["pick_unit"] > 0).sum())
            blk = int((top["pick_unit"] < 0).sum())
            psh = int((top["pick_unit"] == 0).sum())
            pnl = float(top["pnl_1u"].sum())
            out[sp] = {
                "n": k,
                "red": red,
                "black": blk,
                "push": psh,
                "win_dec": red / max(red + blk, 1) * 100.0,
                "pnl": pnl,
                "roi": pnl / max(k, 1) * 100.0,
                "under_pct": float((top["side_pick"] == "under").mean() * 100.0) if k else np.nan,
            }
        return out

    pick_rows = []
    # 现役 V3.3 C1 原分基准
    ev["v33_sig_o"] = ev["score_raw_odd"].to_numpy(float)
    ev["v33_sig_u"] = -ev["score_raw_odd"].to_numpy(float)
    # 现役 V3.3 C1 叠加 V4 动态状态微调（等价把动态对数偏移换算为方向分微调：delta>0 削弱小牌、增强大牌）
    for lam in (1.0, 2.0):
        ev[f"v33_dyn{lam:.0f}_o"] = ev["v33_sig_o"] + lam * ev["delta_log_mkt"]
        ev[f"v33_dyn{lam:.0f}_u"] = ev["v33_sig_u"] - lam * ev["delta_log_mkt"]

    candidates = [
        ("V4_Mkt_NB (纯市场负二项 EV)", "V4_Mkt_NB_ev_over", "V4_Mkt_NB_ev_under"),
        ("V4_FB_Direct (纯足球共同计数 EV)", "V4_FB_Direct_ev_over", "V4_FB_Direct_ev_under"),
        ("V4_Shrunk_Joint (市场+足球共同计数 EV)", "V4_Shrunk_Joint_ev_over", "V4_Shrunk_Joint_ev_under"),
        ("V4_Joint_DynState (共同计数+联赛动态状态 EV)", "V4_Joint_DynState_ev_over", "V4_Joint_DynState_ev_under"),
        ("现役 V3.3 C1 原分基准", "v33_sig_o", "v33_sig_u"),
        ("融合探索·V3.3 C1 + 1.0×联赛动态状态", "v33_dyn1_o", "v33_dyn1_u"),
        ("融合探索·V3.3 C1 + 2.0×联赛动态状态", "v33_dyn2_o", "v33_dyn2_u"),
    ]
    for label, co, cu in candidates:
        r_all = eval_ev_top_k(ev, co, cu, n_dev_sel, n_oos_sel)
        for sp in ("Dev", "26/27"):
            r_ = r_all[sp]
            pick_rows.append(
                {
                    "方案": label,
                    "区间": sp,
                    "单数": r_["n"],
                    "红/黑/走": f"{r_['red']}/{r_['black']}/{r_['push']}",
                    "去走胜率%": r_["win_dec"],
                    "1u实水PnL": r_["pnl"],
                    "ROI%": r_["roi"],
                    "买小占比%": r_["under_pct"],
                }
            )
    pick_df = pd.DataFrame(pick_rows)

    # 表 5：现役固定牌单上，用 V4_Joint_DynState EV<0 门控过滤的新增/移除账
    # 对齐每条现役选单的实际方向（大或小）
    sel_dir = sel_c[["match_id", "market_key", "side_tag", "stake_prod"]].drop_duplicates(["match_id", "market_key"])
    ev_sel = ev.loc[sel_m].drop(columns=["side_tag", "stake_prod"], errors="ignore").merge(
        sel_dir, on=["match_id", "market_key"], how="inner"
    )
    is_u = (ev_sel["side_tag"] == "under").to_numpy()
    ev_sel["pick_unit"] = np.where(is_u, -ev_sel["unit"], ev_sel["unit"])
    ev_sel["pick_hk"] = np.where(is_u, ev_sel["opp_hk_odds"], ev_sel["hk_odds"])
    ev_sel["pnl_1u"] = np.where(ev_sel["pick_unit"] > 0, ev_sel["pick_unit"] * ev_sel["pick_hk"], ev_sel["pick_unit"])
    ev_sel["pnl_stake"] = ev_sel["pnl_1u"] * ev_sel["stake_prod"]
    ev_sel["v4_dyn_ev"] = np.where(is_u, ev_sel["V4_Joint_DynState_ev_under"], ev_sel["V4_Joint_DynState_ev_over"])
    ev_sel["v4_sj_ev"] = np.where(is_u, ev_sel["V4_Shrunk_Joint_ev_under"], ev_sel["V4_Shrunk_Joint_ev_over"])

    gate_rows = []
    for sp, m_sp in [("Dev 3季", ev_sel["season"] != "2026-27"), ("26/27", ev_sel["season"] == "2026-27")]:
        sub = ev_sel.loc[m_sp]
        for g_name, keep_m in [
            ("现役 V3.3 C1 全保留", np.ones(len(sub), dtype=bool)),
            ("仅留 V4_Shrunk_Joint EV>=0", sub["v4_sj_ev"].to_numpy() >= 0.0),
            ("仅留 V4_Joint_DynState EV>=0", sub["v4_dyn_ev"].to_numpy() >= 0.0),
            ("仅留 V4_Joint_DynState EV>=-0.02", sub["v4_dyn_ev"].to_numpy() >= -0.02),
            ("剔除强逆风联赛(delta>0.06 且买小)", ~((sub["delta_log_mkt"].to_numpy() > 0.06) & (sub["side_tag"].to_numpy() == "under"))),
        ]:
            kp = sub.loc[keep_m]
            rm = sub.loc[~keep_m]
            r_k, b_k, p_k = int((kp["pick_unit"] > 0).sum()), int((kp["pick_unit"] < 0).sum()), int((kp["pick_unit"] == 0).sum())
            r_r, b_r, p_r = int((rm["pick_unit"] > 0).sum()), int((rm["pick_unit"] < 0).sum()), int((rm["pick_unit"] == 0).sum())
            gate_rows.append(
                {
                    "区间": sp,
                    "门控方案": g_name,
                    "保留单": len(kp),
                    "保留红/黑/走": f"{r_k}/{b_k}/{p_k}",
                    "去走胜率%": r_k / max(r_k + b_k, 1) * 100.0,
                    "保留实水(含仓位)": float(kp["pnl_stake"].sum()),
                    "移除红/黑/走": f"{r_r}/{b_r}/{p_r}",
                    "移除实水": float(rm["pnl_stake"].sum()),
                }
            )
    gate_df = pd.DataFrame(gate_rows)

    # 表 7：严格因果门槛（score_adj >= 1.80，不偷看当月排名，按四季逐季拆解）
    causal_rows = []
    for label, co, cu in [
        ("现役 V3.3 C1 (score>=1.80)", "v33_sig_o", "v33_sig_u"),
        ("V3.3 C1 + 1.0×联赛动态状态 (>=1.80)", "v33_dyn1_o", "v33_dyn1_u"),
        ("V3.3 C1 + 2.0×联赛动态状态 (>=1.80)", "v33_dyn2_o", "v33_dyn2_u"),
    ]:
        o = ev.copy()
        o["side_pick"], o["pick_hk"], o["pick_unit"], o["pick_sig"] = "over", o["hk_odds"].astype(float), o["unit"].astype(float), o[co].astype(float)
        u = ev.copy()
        u["side_pick"], u["pick_hk"], u["pick_unit"], u["pick_sig"] = "under", u["opp_hk_odds"].astype(float), -u["unit"].astype(float), o[cu].astype(float)
        both = pd.concat([o, u], ignore_index=True)
        both = both[np.isfinite(both["pick_hk"]) & (both["pick_hk"] >= 0.76) & (both["pick_sig"] >= 1.80)]
        both = both.sort_values(["match_id", "pick_sig", "market_key"], ascending=[True, False, True])
        best = both.drop_duplicates("match_id", keep="first").copy()
        best["pnl_1u"] = np.where(best["pick_unit"] > 0, best["pick_unit"] * best["pick_hk"], best["pick_unit"])
        for sc in ["2023-24", "2024-25", "2025-26", "Dev合计", "2026-27"]:
            sub = best[best["season"] != "2026-27"] if sc == "Dev合计" else best[best["season"] == sc]
            red, blk, psh = int((sub["pick_unit"] > 0).sum()), int((sub["pick_unit"] < 0).sum()), int((sub["pick_unit"] == 0).sum())
            pnl = float(sub["pnl_1u"].sum())
            causal_rows.append(
                {
                    "方案": label,
                    "赛季": sc,
                    "单数": len(sub),
                    "红/黑/走": f"{red}/{blk}/{psh}",
                    "去走胜率%": red / max(red + blk, 1) * 100.0,
                    "1u实水PnL": pnl,
                    "ROI%": pnl / max(len(sub), 1) * 100.0,
                }
            )
    causal_df = pd.DataFrame(causal_rows)

    print("[5/5] 写入 V4.0 牌数共同计数分布 MVP 报告...", flush=True)
    lines = [
        "# V4.0 牌数共同计数分布 MVP 验收报告（含强收缩联赛级动态偏置状态）",
        "",
        f"2026-12-13 · 纯离线只读挑战者实验，生产仍为 V3.3 C1。覆盖五大联赛 30 个非冷启动月窗（{len(m_eval):,} 场 / {len(ev):,} 条牌盘行），主客结算牌数采用 `T = H + A ~ NegBin(mu_T, phi_T)` 与 `H | T ~ Binomial(T, p_H)`，所有特征、离散参数 `phi_T` 与联赛动态状态均严格因果（`ready_at < kickoff - 20min`）。",
        "",
        "## 1. 全场结算牌数分布拟合度（计数 NLL / MAE / 均值偏差）",
        "",
        cnt_df.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## 2. 本季 26/27 联赛级动态偏置状态追踪轨迹（严格因果，不依赖推单红黑）",
        "",
        lg_track.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## 3. 合同三状态概率评分对照（3-State Brier / NLL，越低越好）",
        "",
        prob_df.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## 4. 关键机制增量检验（2,000 次销售周配对 Bootstrap，正值 = 右侧更准）",
        "",
        ci_df.to_markdown(index=False, floatfmt="+.6f"),
        "",
        "## 5. 同量选单对照（每场最多 1 单，hk >= 0.76，1u 均注）",
        "",
        pick_df.to_markdown(index=False, floatfmt=".2f"),
        "",
        "## 6. 固定现役正式牌单叠加 V4.0 共同分布 / 动态状态门控的新增移除账",
        "",
        gate_df.to_markdown(index=False, floatfmt=".2f"),
        "",
        "## 7. 严格因果门槛（`score_adj >= 1.80`）分季逐年对照（1u 均注）",
        "",
        causal_df.to_markdown(index=False, floatfmt=".2f"),
        "",
        f"总运行耗时：{time.time() - t0:.1f}s。",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"报告已写入：{REPORT_PATH}，总耗时 {time.time() - t0:.1f}s", flush=True)

    print("\n=== 核心摘要 1：26/27 联赛动态状态追踪 ===")
    print(lg_track.to_string(index=False))
    print("\n=== 核心摘要 2：机制增量 CI (正值=右侧更准) ===")
    print(ci_df.to_string(index=False))
    print("\n=== 核心摘要 3：同量选单对照 ===")
    print(pick_df.to_string(index=False))
    print("\n=== 核心摘要 4：固定现役牌单门控对照 ===")
    print(gate_df.to_string(index=False))
    print("\n=== 核心摘要 5：严格因果 >=1.80 分季对照 ===")
    print(causal_df.to_string(index=False))


if __name__ == "__main__":
    run_v40_experiment()
