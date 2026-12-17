"""首波三大新增产品线生产化训练、推理与动态结算统一入口。

覆盖 3 条独立业务线（严格只读主库 data/europe_football.sqlite3，体彩隔离于 data/jingcai_lottery.sqlite3）：
1. 竞彩 JC-V3.3 纯五大 2 串 1（lin_avg_06_12_20，规则 B：R5+、cap=1、腿>=1.25、总赔[2.00,2.70]、无单平）
2. 外盘 ww 胜平负 / 双平稳胆池（V2_ens_l2_120 改良 2，纯 Bet365、55 列去跨庄噪列、胜单不去重五大早盘、双平按 365 实盘/校准展示与折价护栏）
3. 传统足彩 任 9 / 任 14 高命中引流基线（9/15~5/10 黄金季、全生态 5 特征温度底座、任 9 1296/最多 4 票、任 14 6144/1 票、因果 Top50%、热门场 5 类展示红灯、官方开奖奖金自动核算）
"""
from __future__ import annotations

import os
for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env, "1")

import argparse
from datetime import date, datetime, time, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, gammaln, ndtri, softmax
from scipy.stats import skellam

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
for _p in (str(ROOT), str(CODE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.common import (
    BIG5_LEAGUES,
    Client,
    FIVEDOLLAR_CUPS,
    FIVEDOLLAR_INTL,
    FIVEDOLLAR_LEAGUES,
    SEASON_5D,
    fivedollar_min_interval,
    load_keys,
    normalize_fixture_id,
    odds_block,
    open_readonly_db,
)
from app.cloud_scheduler import SCORE_MINUTES, zc_score_due
from core.zc_elo import pull_elo
from core.zc_history import zc_history
from core.team_lookup import loose_key, name_key, translate_name
from model.core.antisym import compute_time_weights
from model.heads import (
    DIR_VEC,
    DRAW_VEC,
    SPREAD_VEC,
    WW_55_COLS,
    apply_standardizer,
    blend_log_probs,
    build_single_bundle_prior,
    extract_addon_matrix,
    predict_structured_linear,
    score_jc_probs,
    score_ww_probs,
)

BJT = timezone(timedelta(hours=8))
DEFAULT_MAIN_DB = ROOT / "data" / "europe_football.sqlite3"
DEFAULT_LOTTERY_DB = ROOT / "data" / "jingcai_lottery.sqlite3"
DEFAULT_ACTIVE_JSON = ROOT / "model" / "registry" / "deployments" / "active.json"
DEFAULT_ADDONS_DIR = ROOT / "model" / "artifacts" / "addons"
DEFAULT_SNAPSHOTS_DIR = ROOT / "output" / "studio_feed" / "snapshots"
DEFAULT_JC_ONSALE_JSON = ROOT / "data" / "runtime" / "sporttery_onsale_latest.json"

# ---------------- 模型结构常量（与已验收实验 100% 一致；55 列及方向向量真源位于 model/heads/goal_margin.py） ----------------
DECAY = 0.991

# 仅保留球队对照表暂无标准中文名的次级联赛兜底；其余简称统一走 data/reference/球队别名.csv
CN_NAME_PATCH = {
    "萨勒尼塔纳": "Salernitana",
    "萨勒尼塔": "Salernitana",
    "阿雅克肖": "ACAjaccio",
    "AcademicoViseu": "维塞乌",
    "FCArouca": "阿罗卡",
    "Arouca": "阿罗卡",
}

ZC_LEAGUE_ALIAS_TO_5D: dict[str, int] = {
    **FIVEDOLLAR_LEAGUES,
    **FIVEDOLLAR_CUPS,
    **FIVEDOLLAR_INTL,
    "欧罗巴": FIVEDOLLAR_CUPS["欧联"],
    "欧协": FIVEDOLLAR_CUPS["欧协联"],
    "足总杯": FIVEDOLLAR_CUPS["英足总杯"],
    "英联杯": FIVEDOLLAR_CUPS["英联赛杯"],
    "联赛杯": FIVEDOLLAR_CUPS["英联赛杯"],
    "西国王杯": FIVEDOLLAR_CUPS["国王杯"],
    "世预赛": FIVEDOLLAR_INTL["欧洲区世预赛"],
    "欧预赛": FIVEDOLLAR_INTL["欧洲杯2024预选赛"],
    "友谊赛": FIVEDOLLAR_INTL["国际友谊赛"],
}

ZC_OPTS = ("3", "1", "0")
ZC_POW3 = np.array([3**i for i in range(9)], dtype=np.int32)
ZC_DIGITS_9 = (np.arange(19683, dtype=np.int32)[:, None] // ZC_POW3[None, :]) % 3


# ==============================================================================
# 1. 数学与市场先验基础函数（向量化、零泄漏）
# ==============================================================================
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def devig_1x2_power(odds: np.ndarray) -> np.ndarray:
    """向量化 3 项 Power 去水，输入 shape=(N, 3)。"""
    arr = np.asarray(odds, dtype=float)
    out = np.full(arr.shape, np.nan, dtype=float)
    valid = (np.isfinite(arr) & (arr > 1.0)).all(axis=1)
    if not valid.any():
        return out
    raw = 1.0 / arr[valid]
    lo = np.zeros(len(raw), dtype=float)
    hi = np.full(len(raw), 32.0, dtype=float)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        above = np.power(raw, mid[:, None]).sum(axis=1) > 1.0
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)
    k = 0.5 * (lo + hi)
    q = np.power(raw, k[:, None])
    out[valid] = q / q.sum(axis=1, keepdims=True)
    return out


def devig_2way_power(o1: np.ndarray, o2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """向量化 2 项幂去水（亚盘 / 大小球小数赔率）。"""
    o1 = np.asarray(o1, dtype=float)
    o2 = np.asarray(o2, dtype=float)
    valid = np.isfinite(o1) & np.isfinite(o2) & (o1 > 1.0) & (o2 > 1.0)
    p1 = np.full(len(o1), np.nan, dtype=float)
    p2 = np.full(len(o2), np.nan, dtype=float)
    if not valid.any():
        return p1, p2
    r1, r2 = 1.0 / o1[valid], 1.0 / o2[valid]
    lo, hi = np.full(len(r1), 0.2), np.full(len(r1), 8.0)
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        above = (np.power(r1, mid) + np.power(r2, mid)) > 1.0
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)
    k = 0.5 * (lo + hi)
    q1, q2 = np.power(r1, k), np.power(r2, k)
    s = q1 + q2
    p1[valid] = q1 / s
    p2[valid] = q2 / s
    return p1, p2


def skellam_7probs(lh: np.ndarray, la: np.ndarray) -> np.ndarray:
    middle = skellam.pmf(np.arange(-2, 3)[None, :], lh[:, None], la[:, None])
    probs = np.column_stack([skellam.cdf(-3, lh, la), middle, skellam.sf(2, lh, la)])
    probs = np.maximum(probs, 1e-12)
    return probs / probs.sum(axis=1, keepdims=True)


def price_anchor_7(probs_1x2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """1X2 概率反解 Skellam 泊松强度 (lh, la) 与 7 档净胜球分布。"""
    arr = np.asarray(probs_1x2, dtype=float)
    valid = np.isfinite(arr).all(axis=1)
    result = np.full((len(arr), 7), np.nan, dtype=float)
    lambdas = np.full((len(arr), 2), np.nan, dtype=float)
    if not valid.any():
        return result, lambdas
    h, d, a = arr[valid].T
    total = np.clip(0.159 / np.maximum(d, 0.03) ** 2, 0.2, 25.0)
    diff = np.sqrt(total) * ndtri(np.clip(h + 0.5 * d, 1e-4, 1.0 - 1e-4))
    lh = np.clip(0.5 * (total + diff), 0.005, 20.0)
    la = np.clip(0.5 * (total - diff), 0.005, 20.0)
    for _ in range(26):
        eh = h - skellam.sf(0, lh, la)
        ea = a - skellam.cdf(-1, lh, la)
        minus, zero, plus = skellam.pmf(np.arange(-1, 2)[:, None], lh, la)
        det = np.maximum(zero**2 - minus * plus, 1e-9)
        dh = (zero * eh + plus * ea) / det
        da = (minus * eh + zero * ea) / det
        lh = np.clip(lh + np.clip(dh, -0.45 * lh, 1.0), 0.005, 20.0)
        la = np.clip(la + np.clip(da, -0.45 * la, 1.0), 0.005, 20.0)
        if np.max(np.abs(np.r_[eh, ea]), initial=0.0) < 1e-8:
            break
    result[valid] = skellam_7probs(lh, la)
    lambdas[valid] = np.column_stack([lh, la])
    return result, lambdas


def _poisson_pmf_matrix(lam: np.ndarray, max_g: int = 11) -> np.ndarray:
    k = np.arange(max_g + 1, dtype=float)[None, :]
    lam_c = np.clip(lam, 1e-6, 15.0)[:, None]
    return np.exp(k * np.log(lam_c) - lam_c - gammaln(k + 1.0))


def _gl_over_exp(tot_lam: np.ndarray, gl_line: np.ndarray) -> np.ndarray:
    pmf = _poisson_pmf_matrix(tot_lam, max_g=14)
    k = np.arange(15, dtype=float)[None, :]

    def single_p(line_v: np.ndarray) -> np.ndarray:
        lv = line_v[:, None]
        p_win = (pmf * (k > lv + 1e-9)).sum(axis=1)
        p_push = (pmf * (np.abs(k - lv) <= 1e-9)).sum(axis=1)
        return p_win + 0.5 * p_push

    frac = np.abs(gl_line * 4.0 - np.round(gl_line * 4.0)) < 1e-6
    is_q = frac & (np.abs((gl_line * 2.0) - np.round(gl_line * 2.0)) > 1e-6)
    return np.where(is_q, 0.5 * (single_p(gl_line - 0.25) + single_p(gl_line + 0.25)), single_p(gl_line))


def _ah_home_exp(lh: np.ndarray, la: np.ndarray, ah_line: np.ndarray) -> np.ndarray:
    # 亚盘 home_line 口径：主让 0.5 记为 -0.5，主队赢盘条件为 (home_goals - away_goals) + ah_line > 0
    d_vals = np.arange(-12, 13, dtype=float)[None, :]
    pmf_d = skellam.pmf(d_vals, lh[:, None], la[:, None])

    def single_p(line_v: np.ndarray) -> np.ndarray:
        eff = d_vals + line_v[:, None]
        p_win = (pmf_d * (eff > 1e-9)).sum(axis=1)
        p_push = (pmf_d * (np.abs(eff) <= 1e-9)).sum(axis=1)
        return p_win + 0.5 * p_push

    frac = np.abs(ah_line * 4.0 - np.round(ah_line * 4.0)) < 1e-6
    is_q = frac & (np.abs((ah_line * 2.0) - np.round(ah_line * 2.0)) > 1e-6)
    return np.where(is_q, 0.5 * (single_p(ah_line - 0.25) + single_p(ah_line + 0.25)), single_p(ah_line))


def solve_ah_gl_lambdas_arrays(
    ah_line: np.ndarray,
    ah_home_dec: np.ndarray,
    ah_away_dec: np.ndarray,
    gl_line: np.ndarray,
    gl_over_dec: np.ndarray,
    gl_under_dec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """用亚盘与大小球双边小数赔率精确反解泊松期望进球 (lh, la)。"""
    n = len(ah_line)
    p_ah, _ = devig_2way_power(ah_home_dec, ah_away_dec)
    p_gl, _ = devig_2way_power(gl_over_dec, gl_under_dec)
    valid = np.isfinite(ah_line) & np.isfinite(gl_line) & np.isfinite(p_ah) & np.isfinite(p_gl)
    lh_out = np.full(n, np.nan, dtype=float)
    la_out = np.full(n, np.nan, dtype=float)
    if not valid.any():
        return lh_out, la_out

    ah_v, gl_v, pah_v, pgl_v = ah_line[valid], gl_line[valid], p_ah[valid], p_gl[valid]
    lo_t, hi_t = np.full(len(ah_v), 0.4), np.full(len(ah_v), 6.5)
    for _ in range(28):
        mid_t = 0.5 * (lo_t + hi_t)
        gt = _gl_over_exp(mid_t, gl_v) > pgl_v
        hi_t = np.where(gt, mid_t, hi_t)
        lo_t = np.where(gt, lo_t, mid_t)
    tot_v = 0.5 * (lo_t + hi_t)

    lo_s, hi_s = np.full(len(ah_v), 0.05), np.full(len(ah_v), 0.95)
    for _ in range(28):
        mid_s = 0.5 * (lo_s + hi_s)
        gt = _ah_home_exp(tot_v * mid_s, tot_v * (1.0 - mid_s), ah_v) > pah_v
        hi_s = np.where(gt, mid_s, hi_s)
        lo_s = np.where(gt, lo_s, mid_s)
    sh = 0.5 * (lo_s + hi_s)
    lh_out[valid] = tot_v * sh
    la_out[valid] = tot_v * (1.0 - sh)
    return lh_out, la_out


def lambdas_to_7probs(lh: np.ndarray, la: np.ndarray, rho: float = 0.0) -> np.ndarray:
    """将 (lh, la) 转为 7 档净胜球分布（支持 Dixon-Coles 低比分修正）。"""
    lh = np.asarray(lh, dtype=float)
    la = np.asarray(la, dtype=float)
    n = len(lh)
    out = np.full((n, 7), np.nan, dtype=float)
    valid = np.isfinite(lh) & np.isfinite(la) & (lh > 0) & (la > 0)
    if not valid.any():
        return out
    lh_v, la_v = lh[valid], la[valid]
    max_g = 11
    ph = _poisson_pmf_matrix(lh_v, max_g=max_g)
    pa = _poisson_pmf_matrix(la_v, max_g=max_g)
    mat = ph[:, :, None] * pa[:, None, :]
    if abs(rho) > 1e-9:
        mat[:, 0, 0] *= np.maximum(0.0, 1.0 - lh_v * la_v * rho)
        mat[:, 1, 0] *= np.maximum(0.0, 1.0 + la_v * rho)
        mat[:, 0, 1] *= np.maximum(0.0, 1.0 + lh_v * rho)
        mat[:, 1, 1] *= np.maximum(0.0, 1.0 - rho)
        mat /= np.maximum(mat.sum(axis=(1, 2), keepdims=True), 1e-12)
    p7 = np.zeros((len(lh_v), 7), dtype=float)
    for d in range(-max_g, max_g + 1):
        val = np.diagonal(mat, offset=-d, axis1=1, axis2=2).sum(axis=1)
        idx = int(np.clip(d, -3, 3)) + 3
        p7[:, idx] += val
    p7 = np.maximum(p7, 1e-12)
    p7 /= p7.sum(axis=1, keepdims=True)
    out[valid] = p7
    return out


def build_prior_v2(
    b36_odds: np.ndarray,
    pin_odds: np.ndarray | None,
    crn_odds: np.ndarray | None,
    ah_line: np.ndarray,
    ah_h_dec: np.ndarray,
    ah_a_dec: np.ndarray,
    gl_line: np.ndarray,
    gl_o_dec: np.ndarray,
    gl_u_dec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """构建升级版 7 档市场先验 Prior_V2（AH+GL 双泊松 DC + 多庄 1X2 共识对数融合）。"""
    n = len(b36_odds)
    p_sum = np.zeros((n, 3), dtype=float)
    w_sum = np.zeros((n, 1), dtype=float)
    sources = [(b36_odds, 0.25)]
    if pin_odds is not None:
        sources.append((pin_odds, 0.50))
    if crn_odds is not None:
        sources.append((crn_odds, 0.25))
    for odds, w in sources:
        p = devig_1x2_power(odds)
        ok = np.isfinite(p).all(axis=1)
        p_sum[ok] += w * p[ok]
        w_sum[ok, 0] += w
    p_cons = np.where(w_sum > 1e-9, p_sum / np.maximum(w_sum, 1e-9), np.nan)
    p7_cons, _ = price_anchor_7(p_cons)

    lh_mkt, la_mkt = solve_ah_gl_lambdas_arrays(ah_line, ah_h_dec, ah_a_dec, gl_line, gl_o_dec, gl_u_dec)
    p7_dc = lambdas_to_7probs(lh_mkt, la_mkt, rho=-0.05)

    # 双路齐全时对数等权融合；若某场缺大小球/亚盘，退回多庄 1X2 共识不崩溃。
    both_ok = np.isfinite(p7_dc).all(axis=1) & np.isfinite(p7_cons).all(axis=1)
    prior7 = np.where(np.isfinite(p7_cons), p7_cons, p7_dc)
    if both_ok.any():
        prior7[both_ok] = blend_log_probs([p7_dc[both_ok], p7_cons[both_ok]])
    return prior7, lh_mkt, la_mkt


def _build_bundle_prior(
    b36_odds: np.ndarray,
    pin_odds: np.ndarray,
    crn_odds: np.ndarray,
    ah_line: np.ndarray,
    ah_h_dec: np.ndarray,
    ah_a_dec: np.ndarray,
    gl_line: np.ndarray,
    gl_o_dec: np.ndarray,
    gl_u_dec: np.ndarray,
    jc_bundle: dict,
    ww_bundle: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按冻结包声明的训练口径构建先验，未声明多庄时强制使用 Bet365 单庄。"""
    use_multi_1x2 = bool(
        jc_bundle.get("prior_uses_multi_1x2") and ww_bundle.get("prior_uses_multi_1x2")
    )
    if use_multi_1x2:
        prior_pin, prior_crn = pin_odds, crn_odds
    else:
        # 现役冻结包训练底表的 Pinnacle/Crown 19:00 赔率覆盖为零，训练先验实际仅用 Bet365。
        # 只有两套模型包都明确声明已用多庄赔率训练（补齐历史并重训后）才开放线上多庄先验。
        # 原始 pin_odds/crn_odds 由调用方保留，供审计留痕；这里只隔离先验输入。
        prior_pin = np.full_like(b36_odds, np.nan, dtype=float)
        prior_crn = np.full_like(b36_odds, np.nan, dtype=float)
    return build_prior_v2(
        b36_odds, prior_pin, prior_crn, ah_line, ah_h_dec, ah_a_dec,
        gl_line, gl_o_dec, gl_u_dec,
    )


# ==============================================================================
# 2. 轻量模型拟合与推理（结构化线性 / 树残差 / 传足温度校准）
# ==============================================================================
def fit_standardizer(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    filled = np.where(np.isfinite(X), X, med)
    mu = filled.mean(axis=0)
    sd = filled.std(axis=0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    return med.astype(float), mu.astype(float), sd.astype(float)


def fit_structured_linear_theta(
    logp_tr: np.ndarray,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sw: np.ndarray,
    l2: float,
) -> np.ndarray:
    """拟合 7 档结构化对数先验线性残差模型，返回冻结参数向量 theta。"""
    n, p = X_tr.shape
    w_norm = sw / np.maximum(sw.sum(), 1e-12)
    rows = np.arange(n)

    def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        tau = theta[0]
        b_draw = theta[1]
        w_dir = theta[2 : 2 + p]
        w_drw = theta[2 + p : 2 + 2 * p]
        w_spr = theta[2 + 2 * p : 2 + 3 * p]
        logits = (
            tau * logp_tr
            + b_draw * DRAW_VEC
            + (X_tr @ w_dir)[:, None] * DIR_VEC
            + (X_tr @ w_drw)[:, None] * DRAW_VEC
            + (X_tr @ w_spr)[:, None] * SPREAD_VEC
        )
        probs = softmax(logits, axis=1)
        nll = -np.sum(w_norm * np.log(np.clip(probs[rows, y_tr], 1e-12, 1.0)))
        reg = 0.5 * l2 * (np.dot(w_dir, w_dir) + np.dot(w_drw, w_drw) + np.dot(w_spr, w_spr))
        reg += 0.5 * 0.05 * ((tau - 1.0) ** 2 + b_draw**2)
        diff = probs.copy()
        diff[rows, y_tr] -= 1.0
        wdiff = diff * w_norm[:, None]
        g_tau = np.sum(wdiff * logp_tr) + 0.05 * (tau - 1.0)
        g_bdraw = np.sum(wdiff[:, 3]) + 0.05 * b_draw
        g_wdir = X_tr.T @ (wdiff @ DIR_VEC) + l2 * w_dir
        g_wdrw = X_tr.T @ wdiff[:, 3] + l2 * w_drw
        g_wspr = X_tr.T @ (wdiff @ SPREAD_VEC) + l2 * w_spr
        return float(nll + reg), np.concatenate(([g_tau, g_bdraw], g_wdir, g_wdrw, g_wspr))

    x0 = np.zeros(2 + 3 * p, dtype=float)
    x0[0] = 1.0
    bounds = [(0.6, 1.5), (-0.5, 0.5)] + [(-1.0, 1.0)] * (3 * p)
    res = minimize(loss_and_grad, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 120})
    return res.x.astype(float)


def fit_temp_cal_1x2_theta(
    logp_tr: np.ndarray,
    y_tr: np.ndarray,
    X_tr: np.ndarray,
    l2: float = 400.0,
) -> np.ndarray:
    """拟合传统足彩非五大 1X2 温度缩放 + 5 特征强正则残差参数。"""
    n, d = X_tr.shape
    rows = np.arange(n)

    def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        tau = theta[0]
        b = theta[1:4]
        W = theta[4:].reshape(d, 3)
        logits = tau * logp_tr + b[None, :] + X_tr @ W
        probs = softmax(logits, axis=1)
        nll = -np.mean(np.log(np.clip(probs[rows, y_tr], 1e-12, 1.0)))
        reg = 0.5 * (l2 / max(n, 1)) * (np.sum(W * W) + 0.2 * np.sum(b * b)) + 0.05 * (tau - 1.0) ** 2
        diff = probs.copy()
        diff[rows, y_tr] -= 1.0
        diff /= max(n, 1)
        g_tau = float(np.sum(diff * logp_tr) + 0.10 * (tau - 1.0))
        g_b = diff.sum(axis=0) + (l2 / max(n, 1)) * 0.2 * b
        g_W = X_tr.T @ diff + (l2 / max(n, 1)) * W
        return float(nll + reg), np.concatenate(([g_tau], g_b, g_W.ravel()))

    x0 = np.zeros(4 + 3 * d, dtype=float)
    x0[0] = 1.05
    bounds = [(0.7, 1.6)] + [(-0.5, 0.5)] * 3 + [(-0.5, 0.5)] * (3 * d)
    res = minimize(loss_and_grad, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 120})
    return res.x.astype(float)


def predict_temp_cal_1x2(logp: np.ndarray, X_std: np.ndarray, theta: np.ndarray) -> np.ndarray:
    d = X_std.shape[1]
    tau = theta[0]
    b = theta[1:4]
    W = theta[4:].reshape(d, 3)
    return softmax(tau * logp + b[None, :] + X_std @ W, axis=1)


# ==============================================================================
# 3. 业务规则引擎（2 串 1 规则 B / 胜负双平改良 2 / 传足 4 票任 9 & 1 票任 14）
# ==============================================================================
def build_jc_parlays_rule_b(
    candidates: list[dict],
    *,
    leg_min_odds: float = 1.25,
    ticket_min_odds: float = 2.00,
    ticket_max_odds: float = 2.70,
    p_min: float = 0.35,
    ev_min: float = -0.08,
    cap: int = 1,
) -> list[dict]:
    """按已拍板规则 B 构建主任纯五大 2 串 1：彻底剔单平、零复场 cap=1、按 p_hit 降序。"""
    legs: list[dict] = []
    for m in candidates:
        if int(m.get("round_no") or 0) < 5:
            continue
        p7 = np.asarray(m["p7"], dtype=float)
        if p7.shape != (7,) or not np.isfinite(p7).all():
            continue
        ph = float(p7[4:].sum())
        pd_ = float(p7[3])
        pa = float(p7[:3].sum())
        had_h, had_d, had_a = m.get("had_h"), m.get("had_d"), m.get("had_a")
        hhad_h, hhad_d, hhad_a = m.get("hhad_h"), m.get("hhad_d"), m.get("hhad_a")
        gl = m.get("hhad_goal_line")
        try:
            gl_int = int(round(float(gl))) if gl not in (None, "") else None
        except (TypeError, ValueError):
            gl_int = None

        options: list[tuple[str, str, float, float, dict]] = []
        if had_h and float(had_h) >= leg_min_odds:
            options.append(("had_h", "主胜", ph, float(had_h), {}))
        if had_a and float(had_a) >= leg_min_odds:
            options.append(("had_a", "客胜", pa, float(had_a), {}))
        if gl_int is not None and abs(gl_int) == 1:
            if gl_int == -1:
                p_hh_h = float(p7[5:].sum())
                p_hh_a = float(p7[:4].sum())
                p_dd = float(p7[3] + p7[4])
                dd_label = "主双平(平/让平)"
            else:
                p_hh_h = float(p7[3:].sum())
                p_hh_a = float(p7[:2].sum())
                p_dd = float(p7[3] + p7[2])
                dd_label = "客双平(平/让平)"
            if hhad_h and float(hhad_h) >= leg_min_odds:
                options.append(("hhad_h", f"让胜({gl_int:+d})", p_hh_h, float(hhad_h), {"goal_line": gl_int}))
            if hhad_a and float(hhad_a) >= leg_min_odds:
                options.append(("hhad_a", f"让负({gl_int:+d})", p_hh_a, float(hhad_a), {"goal_line": gl_int}))
            if had_d and hhad_d and float(had_d) > 1.0 and float(hhad_d) > 1.0:
                o_dd = 1.0 / (1.0 / float(had_d) + 1.0 / float(hhad_d))
                if o_dd >= leg_min_odds:
                    w_draw = o_dd / float(had_d)
                    options.append(
                        (
                            "double_draw",
                            dd_label,
                            p_dd,
                            o_dd,
                            {
                                "goal_line": gl_int,
                                "had_d": float(had_d),
                                "hhad_d": float(hhad_d),
                                "split_draw_pct": round(w_draw * 100.0, 1),
                                "split_hdraw_pct": round((1.0 - w_draw) * 100.0, 1),
                            },
                        )
                    )
        for opt_code, label, prob, odds, extra in options:
            legs.append(
                {
                    "match_id": str(m["match_id"]),
                    "jc_match_num": str(m.get("match_num_str") or ""),
                    "league": str(m.get("league") or ""),
                    "kickoff_bjt": str(m.get("kickoff_bjt") or ""),
                    "kickoff_utc": str(m.get("kickoff_utc") or ""),
                    "home_team": str(m.get("home_team") or ""),
                    "away_team": str(m.get("away_team") or ""),
                    "option": opt_code,
                    "label": label,
                    "prob": round(prob, 4),
                    "odds": round(odds, 3),
                    "ev": round(prob * odds - 1.0, 4),
                    **extra,
                }
            )

    pairs: list[dict] = []
    n = len(legs)
    for i in range(n):
        a = legs[i]
        for j in range(i + 1, n):
            b = legs[j]
            if a["match_id"] == b["match_id"]:
                continue
            tot_odds = a["odds"] * b["odds"]
            if not (ticket_min_odds <= tot_odds <= ticket_max_odds):
                continue
            p_hit = a["prob"] * b["prob"]
            ev = p_hit * tot_odds - 1.0
            if p_hit < p_min or ev < ev_min:
                continue
            pairs.append(
                {
                    "pair_id": f"{a['match_id']}:{a['option']}+{b['match_id']}:{b['option']}",
                    "legs": [a, b],
                    "combined_odds": round(tot_odds, 3),
                    "p_hit": round(p_hit, 4),
                    "ev": round(ev, 4),
                    "result": "pending",
                    "pnl_u": None,
                }
            )
    pairs.sort(key=lambda x: (-x["p_hit"], -x["ev"], x["pair_id"]))
    chosen: list[dict] = []
    used: dict[str, int] = {}
    for p in pairs:
        m1, m2 = p["legs"][0]["match_id"], p["legs"][1]["match_id"]
        if used.get(m1, 0) >= cap or used.get(m2, 0) >= cap:
            continue
        chosen.append(p)
        used[m1] = used.get(m1, 0) + 1
        used[m2] = used.get(m2, 0) + 1
    return chosen


def select_ww_win_dd_v2(
    candidates: list[dict],
    *,
    v33_early_main_ids: set[str] | None = None,
    p_win_min: float = 0.66,
    ev_win_min: float = -0.04,
    odds_win_min: float = 1.40,
    odds_win_max: float = 1.95,
    p_dd_min: float = 0.58,
    ev_dd_est_min: float = 0.00,
    odds_dd_min: float = 1.45,
    odds_dd_max: float = 2.20,
    dd_max_haircut: float = -0.06,
) -> list[dict]:
    """按定稿「改良 2」挑选外盘 ww 胜平负 / 双平稳胆池。

    硬护栏：
    - R5+（前 4 轮停推）；
    - 2026-12-14 起胜单默认不再与五大早盘硬去重（传非空 v33_early_main_ids 仅用于历史旧快照复算）；
    - 双平用 R_eh_cons (R_1x2 - 2.5%) 算 EV_est >= 0.00 触发，对外展示严格用 Bet365 实盘或 R_eh_b365 (R_1x2 - 4.5%)，
      并加实盘折价闸门（展示赔率 >= 1.45 且相对估算折价不超过 -0.06）。
    """
    picks: list[dict] = []
    for m in candidates:
        if int(m.get("round_no") or 0) < 5:
            continue
        mid = str(m["match_id"])
        p7 = np.asarray(m["p7"], dtype=float)
        if p7.shape != (7,) or not np.isfinite(p7).all():
            continue
        oh, od, oa = m.get("b365_h"), m.get("b365_d"), m.get("b365_a")
        ah_line = m.get("ah_line")
        if None in (oh, od, oa, ah_line):
            continue
        oh, od, oa, ah_line = float(oh), float(od), float(oa), float(ah_line)
        if min(oh, od, oa) <= 1.0:
            continue
        ah_abs = abs(ah_line)
        ph, pd_, pa = float(p7[4:].sum()), float(p7[3]), float(p7[:3].sum())

        best_cand: dict | None = None

        # 1) 胜负稳胆（|AH| >= 1.00；线上默认不去重五大早盘，显式传入集合时仅服务历史快照复算）
        if ah_abs >= 1.0 - 1e-6 and (not v33_early_main_ids or mid not in v33_early_main_ids):
            for side_code, label, prob, odds in (
                ("win_home", "主胜", ph, oh),
                ("win_away", "客胜", pa, oa),
            ):
                ev = prob * odds - 1.0
                if odds_win_min <= odds <= odds_win_max and prob >= p_win_min and ev >= ev_win_min:
                    cand = {
                        "match_id": mid,
                        "league": str(m.get("league") or ""),
                        "kickoff_bjt": str(m.get("kickoff_bjt") or ""),
                        "kickoff_utc": str(m.get("kickoff_utc") or ""),
                        "home_team": str(m.get("home_team") or ""),
                        "away_team": str(m.get("away_team") or ""),
                        "ah_line": ah_line,
                        "option": side_code,
                        "kind": "胜负",
                        "label": label,
                        "prob": round(prob, 4),
                        "display_odds": round(odds, 3),
                        "est_odds": round(odds, 3),
                        "odds_source": "bet365_1x2",
                        "ev_trigger": round(ev, 4),
                        "result": "pending",
                        "pnl_u": None,
                    }
                    if best_cand is None or cand["ev_trigger"] > best_cand["ev_trigger"]:
                        best_cand = cand

        # 2) 双平线（|AH| <= 1.25，平手盘双方向择优）
        lh_mkt, la_mkt = m.get("lh_mkt"), m.get("la_mkt")
        if ah_abs <= 1.25 + 1e-6 and lh_mkt is not None and la_mkt is not None:
            p7_mkt = lambdas_to_7probs(np.array([float(lh_mkt)]), np.array([float(la_mkt)]), rho=0.0)[0]
            r_b36 = 1.0 / (1.0 / oh + 1.0 / od + 1.0 / oa)
            r_eh_cons = float(np.clip(r_b36 - 0.025, 0.89, 0.945))
            r_eh_b365 = float(np.clip(r_b36 - 0.045, 0.89, 0.925))

            is_ah0 = ah_abs < 1e-6
            dd_dirs: list[tuple[str, str, float, float, float | None]] = []
            if ah_line < -1e-6 or is_ah0:
                lbl = "[平手] 主双平" if is_ah0 else "主双平"
                dd_dirs.append(("dd_home", lbl, float(p7[3] + p7[4]), float(np.clip(p7_mkt[4], 0.05, 0.45)), m.get("b365_eh_h1_draw")))
            if ah_line > 1e-6 or is_ah0:
                lbl = "[平手] 客双平" if is_ah0 else "客双平"
                dd_dirs.append(("dd_away", lbl, float(p7[3] + p7[2]), float(np.clip(p7_mkt[2], 0.05, 0.45)), m.get("b365_eh_a1_draw")))

            for opt_code, lbl, p_dd, p_mkt_w1, real_eh_d in dd_dirs:
                o_eh_cons = r_eh_cons / p_mkt_w1
                o_dd_est = 1.0 / (1.0 / od + 1.0 / o_eh_cons)
                ev_est = p_dd * o_dd_est - 1.0
                if not (odds_dd_min <= o_dd_est <= odds_dd_max and p_dd >= p_dd_min and ev_est >= ev_dd_est_min):
                    continue
                if real_eh_d is not None and float(real_eh_d) > 1.0:
                    o_eh_disp = float(real_eh_d)
                    odds_src = "bet365_eh_live"
                else:
                    o_eh_disp = r_eh_b365 / p_mkt_w1
                    odds_src = "bet365_eh_calibrated"
                o_dd_disp = 1.0 / (1.0 / od + 1.0 / o_eh_disp)
                # 实盘折价保护闸门
                if o_dd_disp < odds_dd_min or (o_dd_disp - o_dd_est) < dd_max_haircut:
                    continue
                w_draw = o_dd_disp / od
                cand = {
                    "match_id": mid,
                    "league": str(m.get("league") or ""),
                    "kickoff_bjt": str(m.get("kickoff_bjt") or ""),
                    "kickoff_utc": str(m.get("kickoff_utc") or ""),
                    "home_team": str(m.get("home_team") or ""),
                    "away_team": str(m.get("away_team") or ""),
                    "ah_line": ah_line,
                    "option": opt_code,
                    "kind": "双平",
                    "label": lbl,
                    "prob": round(p_dd, 4),
                    "display_odds": round(o_dd_disp, 3),
                    "est_odds": round(o_dd_est, 3),
                    "draw_odds": round(od, 3),
                    "eh_draw_odds": round(o_eh_disp, 3),
                    "split_draw_pct": round(w_draw * 100.0, 1),
                    "split_hdraw_pct": round((1.0 - w_draw) * 100.0, 1),
                    "odds_source": odds_src,
                    "ev_trigger": round(ev_est, 4),
                    "result": "pending",
                    "pnl_u": None,
                }
                if best_cand is None or cand["ev_trigger"] > best_cand["ev_trigger"]:
                    best_cand = cand

        if best_cand is not None:
            picks.append(best_cand)
    picks.sort(key=lambda x: (x["kickoff_bjt"], -x["prob"], x["match_id"]))
    return picks


# ---------------- 传统足彩：黄金窗口、排雷红灯、4 票任 9 & 1 票任 14 ----------------
def in_zc_golden_window(dt_bjt: datetime | date) -> bool:
    """严格守死黄金季 9 月 15 日 ~ 次年 5 月 10 日。"""
    md = (dt_bjt.month, dt_bjt.day)
    return md >= (9, 15) or md <= (5, 10)


def zc_features(zc_df: pd.DataFrame):
    """共用同一套外盘融合、开盘变化和 Elo 特征，缺项的中性值在标准化前处理。"""
    p_ww_z = devig_1x2_power(zc_df[["ww_h", "ww_d", "ww_a"]].to_numpy(dtype=float))
    p_ww_open_z = devig_1x2_power(zc_df[["ww_open_h", "ww_open_d", "ww_open_a"]].to_numpy(dtype=float))
    lh_z, la_z = solve_ah_gl_lambdas_arrays(
        zc_df["ww_ah_line"].to_numpy(float), zc_df["ww_ah_h"].to_numpy(float), zc_df["ww_ah_a"].to_numpy(float),
        zc_df["ww_total_line"].to_numpy(float), zc_df["ww_total_o"].to_numpy(float), zc_df["ww_total_u"].to_numpy(float),
    )
    p7_ahgl_z = lambdas_to_7probs(lh_z, la_z, rho=-0.05)
    p_ahgl_z = np.column_stack([p7_ahgl_z[:, 4:].sum(axis=1), p7_ahgl_z[:, 3], p7_ahgl_z[:, :3].sum(axis=1)])
    lh_zo, la_zo = solve_ah_gl_lambdas_arrays(
        zc_df["ww_open_ah_line"].to_numpy(float), zc_df["ww_open_ah_h"].to_numpy(float), zc_df["ww_open_ah_a"].to_numpy(float),
        zc_df["ww_open_total_line"].to_numpy(float), zc_df["ww_open_total_o"].to_numpy(float), zc_df["ww_open_total_u"].to_numpy(float),
    )
    p7_ahglo = lambdas_to_7probs(lh_zo, la_zo, rho=-0.05)
    p_ahgl_open_z = np.column_stack([p7_ahglo[:, 4:].sum(axis=1), p7_ahglo[:, 3], p7_ahglo[:, :3].sum(axis=1)])

    p_base_z = np.where(np.isfinite(p_ww_z) & np.isfinite(p_ahgl_z), np.sqrt(np.clip(p_ww_z * p_ahgl_z, 1e-12, 1.0)), np.where(np.isfinite(p_ww_z), p_ww_z, p_ahgl_z))
    ok_z = np.isfinite(p_base_z).all(axis=1) & (p_base_z.sum(axis=1) > 0)
    p_base_z[ok_z] /= p_base_z[ok_z].sum(axis=1, keepdims=True)

    tot_z = zc_df["ww_total_line"].to_numpy(float)
    elo_z = np.where(np.isfinite(zc_df["club_elo_diff"].to_numpy(float)), zc_df["club_elo_diff"].to_numpy(float), zc_df["national_elo_diff"].to_numpy(float))
    X_z = np.column_stack(
        [
            np.nan_to_num(2.65 - tot_z, nan=0.0),
            np.where(np.isfinite(elo_z), p_base_z[:, 0] - expit(elo_z / 180.0 - 0.15), 0.0),
            np.nan_to_num(0.5 * (p_ww_open_z[:, 0] - p_ww_z[:, 0]) + 0.5 * (p_ahgl_open_z[:, 0] - p_ahgl_z[:, 0]), nan=0.0),
            np.nan_to_num(p_ww_z[:, 1] - p_ww_open_z[:, 1], nan=0.0),
            np.nan_to_num(p_ww_z[:, 0] - p_ahgl_z[:, 0], nan=0.0),
        ]
    )
    return p_base_z, X_z, ok_z, p_ww_z, p_ww_open_z, p_ahgl_z, elo_z


def zc_calibrate(base, features, bundle):
    """线上与按季回放均使用各自训练期冻结的统计量。"""
    filled = np.where(np.isfinite(features), features, bundle["med"])
    scaled = np.clip((filled - bundle["mu"]) / bundle["sd"], -3.5, 3.5)
    return predict_temp_cal_1x2(np.log(np.clip(base, 1e-6, 1.0)), scaled, bundle["theta"])


def compute_zc_red_flags(
    probs_1x2: tuple[float, float, float],
    *,
    tot_line: float | None = None,
    elo_diff: float | None = None,
    p_ww: tuple[float, float, float] | None = None,
    p_ww_open: tuple[float, float, float] | None = None,
    p_ahgl: tuple[float, float, float] | None = None,
) -> list[str]:
    """仅对热门场 (p_fav >= 55%) 计算 5 条跨 4 年实证红灯标签（严禁用于改动算票概率）。"""
    fi = 2 if probs_1x2[2] > probs_1x2[0] else 0
    pf = probs_1x2[fi]
    if pf < 0.55:
        return []
    flags: list[str] = []
    if tot_line is not None and math.isfinite(tot_line) and tot_line <= 2.25:
        flags.append("低大小球闷战(<=2.25)")
    if elo_diff is not None and math.isfinite(elo_diff):
        ed = elo_diff if fi == 0 else -elo_diff
        if float(expit(ed / 180.0 - 0.15)) - pf < -0.08:
            flags.append("Elo实力偏虚")
    if p_ww is not None and p_ww_open is not None:
        if (p_ww[fi] - p_ww_open[fi]) < -0.025:
            flags.append("热门欧赔退热")
        if (p_ww[1] - p_ww_open[1]) > 0.010:
            flags.append("平赔悄然压低")
    if p_ahgl is not None and p_ww is not None:
        if (p_ahgl[fi] - p_ww[fi]) < -0.015:
            flags.append("欧亚盘口倒挂")
    return flags


def _to_float_probs14(
    probs14: list[tuple[float, float, float] | None],
) -> list[tuple[float, float, float] | None]:
    """统一将 14 场概率转为纯 Python float 元组，消除 NumPy 标量与 Python float 求和差异。"""
    return [None if p is None else (float(p[0]), float(p[1]), float(p[2])) for p in probs14]


def _ranked_opts(probs: tuple[float, float, float]) -> list[tuple[int, float]]:
    return sorted([(0, float(probs[0])), (1, float(probs[1])), (2, float(probs[2]))], key=lambda x: (-x[1], x[0]))


def solve_rj9_rect1(probs14: list[tuple[float, float, float] | None], budget_yuan: int = 1296) -> dict | None:
    """精确 DP 选出 9 场最优单票矩形（预算单位人民币元，2 元/注）。"""
    # 入口统一转纯 Python float，避免 Python 3.12+ sum() 对 float 启用 Neumaier 补偿求和而对 np.float64 走普通加法。
    norm_probs = _to_float_probs14(probs14)
    max_bets = budget_yuan // 2
    avail = [(i, p) for i, p in enumerate(norm_probs) if p is not None]
    if len(avail) < 9 or max_bets < 1:
        return None
    tie_tol = 1e-12
    states: dict[tuple[int, int], tuple[float, list[tuple[int, int]]]] = {(0, 1): (0.0, [])}
    for orig_i, p in avail:
        nxt = dict(states)
        ranked = _ranked_opts(p)
        # k=3 全包三项概率和数学上恒为 1.0，对数固定按 0.0 处理，杜绝 ±1e-16 舍入差打破平局选场顺序。
        logs = [
            math.log(max(ranked[0][1], 1e-300)),
            math.log(max(ranked[0][1] + ranked[1][1], 1e-300)),
            0.0,
        ]
        for (cnt, cost), (sc, picks) in states.items():
            if cnt >= 9:
                continue
            for k in (1, 2, 3):
                nc = cost * k
                if nc > max_bets:
                    continue
                key = (cnt + 1, nc)
                val = sc + logs[k - 1]
                cand_picks = picks + [(orig_i, k)]
                if key not in nxt:
                    nxt[key] = (val, cand_picks)
                else:
                    prev_val, prev_picks = nxt[key]
                    # 固化平局破冰顺序：分值差超出容差取高者，并列时取场次索引与选数序列字典序更小者。
                    if val > prev_val + tie_tol or (abs(val - prev_val) <= tie_tol and cand_picks < prev_picks):
                        nxt[key] = (val, cand_picks)
        states = nxt
    feas = [(k, v) for k, v in states.items() if k[0] == 9]
    if not feas:
        return None
    # 跨注数并列时优先低注数，再按场次序列字典序稳定破冰。
    best_sc = max(v[0] for _, v in feas)
    near_best = [(k, v) for k, v in feas if best_sc - v[0] <= tie_tol]
    (_, cost), (sc, picks) = min(near_best, key=lambda x: (x[0][1], x[1][1]))
    picks.sort(key=lambda x: x[0])
    sel_idx = [i for i, _ in picks]
    sels = [tuple(o for o, _ in _ranked_opts(norm_probs[i])[:k]) for i, k in picks]  # type: ignore[arg-type]
    return {"selected_indices": sel_idx, "masks": sels, "bets": int(cost), "stake_yuan": int(cost) * 2, "h0": float(math.exp(sc))}


def solve_rj9_multi_rects(
    probs14: list[tuple[float, float, float] | None],
    budget_yuan: int = 1296,
    max_slips: int = 4,
) -> dict | None:
    """任 9 最多 4 票标准复式贪心高密度拼图（整套去重、总注数 <= budget_yuan//2，保证不低于单票 Rect9）。"""
    norm_probs = _to_float_probs14(probs14)
    r1 = solve_rj9_rect1(norm_probs, budget_yuan)
    if r1 is None:
        return None
    sel_idx = r1["selected_indices"]
    sub_p = [norm_probs[i] for i in sel_idx]
    p_arr = np.asarray(sub_p, dtype=np.float64)
    combo_p = np.ones(19683, dtype=np.float64)
    for j in range(9):
        combo_p *= p_arr[j, ZC_DIGITS_9[:, j]]

    rem_bets = budget_yuan // 2
    covered = np.zeros(19683, dtype=bool)
    slips: list[dict] = []

    for slip_no in range(max_slips):
        if rem_bets < 1:
            break
        uncov_p = np.where(covered, -1.0, combo_p)
        seed = int(np.argmax(uncov_p))
        if uncov_p[seed] <= 0.0:
            break
        sets = [{int(ZC_DIGITS_9[seed, j])} for j in range(9)]
        mask = np.ones(19683, dtype=bool)
        for j in range(9):
            mask &= ZC_DIGITS_9[:, j] == int(ZC_DIGITS_9[seed, j])
        cur_bets = 1
        while True:
            best_ratio = 0.0
            best_act = None
            for j in range(9):
                if len(sets[j]) >= 3:
                    continue
                k_cur = len(sets[j])
                new_bets = (cur_bets // k_cur) * (k_cur + 1)
                add_bets = new_bets - cur_bets
                if new_bets > rem_bets:
                    continue
                for opt in (0, 1, 2):
                    if opt in sets[j]:
                        continue
                    sl_mask = np.ones(19683, dtype=bool)
                    for jj in range(9):
                        if jj == j:
                            sl_mask &= ZC_DIGITS_9[:, jj] == opt
                        elif len(sets[jj]) == 1:
                            sl_mask &= ZC_DIGITS_9[:, jj] == next(iter(sets[jj]))
                        elif len(sets[jj]) == 2:
                            o1, o2 = sets[jj]
                            sl_mask &= (ZC_DIGITS_9[:, jj] == o1) | (ZC_DIGITS_9[:, jj] == o2)
                    gain = float(combo_p[sl_mask & (~covered)].sum())
                    ratio = gain / add_bets
                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_act = (j, opt, new_bets, sl_mask)
            if best_act is None:
                break
            j, opt, new_bets, sl_mask = best_act
            if slip_no < max_slips - 1 and cur_bets >= 64:
                next_seed_p = float(np.max(np.where(covered | mask, -1.0, combo_p)))
                if best_ratio < next_seed_p * 0.85:
                    break
            sets[j].add(opt)
            mask |= sl_mask
            cur_bets = new_bets
        covered |= mask
        rem_bets -= cur_bets
        slips.append(
            {
                # 单票统计本票覆盖的所有组合，跨票重合只在整套 covered 中去重。
                "p_pred": round(float(combo_p[mask].sum()), 4),
                "bets": int(cur_bets),
                "stake_yuan": int(cur_bets) * 2,
                "selections": [[ZC_OPTS[o] for o in sorted(s)] for s in sets],
            }
        )

    p_multi = float(combo_p[covered].sum())
    if r1["h0"] >= p_multi:
        slips = [
            {
                "p_pred": round(r1["h0"], 4),
                "bets": r1["bets"],
                "stake_yuan": r1["stake_yuan"],
                "selections": [[ZC_OPTS[o] for o in sorted(m)] for m in r1["masks"]],
            }
        ]
        p_multi = r1["h0"]
    tot_bets = sum(s["bets"] for s in slips)
    return {
        "selected_indices": sel_idx,
        "slips": slips,
        "slip_count": len(slips),
        "total_bets": tot_bets,
        "stake_yuan": tot_bets * 2,
        "p_pred": round(p_multi, 4),
    }


def solve_sfc14_rect1(probs14: list[tuple[float, float, float] | None], budget_yuan: int = 6144) -> dict | None:
    """任 14（胜负彩）单票标准复式精确 DP（预算 6,144 元 = 3,072 注）。"""
    if len(probs14) != 14 or any(p is None for p in probs14):
        return None
    norm_probs = _to_float_probs14(probs14)
    max_bets = budget_yuan // 2
    tie_tol = 1e-12
    states: dict[int, tuple[float, list[int]]] = {1: (0.0, [])}
    for p in norm_probs:
        assert p is not None
        ranked = _ranked_opts(p)
        # k=3 全包三项概率和数学上恒为 1.0，对数固定为 0.0。
        logs = [
            math.log(max(ranked[0][1], 1e-300)),
            math.log(max(ranked[0][1] + ranked[1][1], 1e-300)),
            0.0,
        ]
        nxt: dict[int, tuple[float, list[int]]] = {}
        for cost, (sc, ks) in states.items():
            for k in (1, 2, 3):
                nc = cost * k
                if nc > max_bets:
                    continue
                val = sc + logs[k - 1]
                cand_ks = ks + [k]
                if nc not in nxt:
                    nxt[nc] = (val, cand_ks)
                else:
                    prev_val, prev_ks = nxt[nc]
                    if val > prev_val + tie_tol or (abs(val - prev_val) <= tie_tol and cand_ks < prev_ks):
                        nxt[nc] = (val, cand_ks)
        states = nxt
    best_sc = max(v[0] for v in states.values())
    near_best = [(cost, v) for cost, v in states.items() if best_sc - v[0] <= tie_tol]
    best_bets, (best_sc, best_ks) = min(near_best, key=lambda x: (x[0], x[1][1]))
    selections = [
        [ZC_OPTS[o] for o in sorted(x[0] for x in _ranked_opts(norm_probs[i])[:k])]  # type: ignore[arg-type]
        for i, k in enumerate(best_ks)
    ]
    return {
        "bets": int(best_bets),
        "stake_yuan": int(best_bets) * 2,
        "p_pred": round(float(math.exp(best_sc)), 5),
        "selections": selections,
    }


def zc_references(probs, plan, flags, rule):
    """轮空时提供精选 3 场双选；A 还原旧首票，仅供复核历史策略。"""
    refs = [[] for _ in probs]
    if rule == "A":
        if plan and plan.get("slips"):
            for i, opts in zip(plan["selected_indices"], plan["slips"][0]["selections"]):
                if len(opts) in (1, 2):
                    refs[i] = list(opts)
        return refs
    if rule == "2x3":
        ranked = []
        for i, p in enumerate(probs):
            if p is None:
                continue
            top = _ranked_opts(p)[:2]
            # 概率并列时稳定沿用胜、平、负顺序，与离线评估一致。
            ranked.append((sum(prob for _, prob in top), i, [ZC_OPTS[o] for o, _ in top]))
        ranked.sort(reverse=True)
        for _, i, options in ranked[:3]:
            refs[i] = options
        return refs
    for i, p in enumerate(probs):
        if p is None or (rule in ("E", "F") and flags[i]):
            continue
        first, second, _ = _ranked_opts(p)
        if first[1] >= (0.65 if rule in ("C", "F") else 0.60):
            refs[i] = [ZC_OPTS[first[0]]]
        elif rule in ("D", "E", "F") and first[1] + second[1] >= (0.90 if rule == "F" else 0.85):
            refs[i] = [ZC_OPTS[first[0]], ZC_OPTS[second[0]]]
    return refs


def evaluate_zc_hits(
    res14: list[str],
    rj9_plan: dict | None,
    sfc14_plan: dict | None,
    *,
    rj9_amount: float | None = None,
    sfc_first_amount: float | None = None,
    sfc_second_amount: float | None = None,
) -> dict:
    """按体彩法定规则核算任 9（最多 4 票复式）与任 14（1 票复式）命中注数、奖级与实付金额。"""
    out: dict[str, Any] = {
        "settled_matches": sum(1 for r in res14 if r in ("3", "1", "0", "*")),
        "all_finished": len(res14) == 14 and all(r in ("3", "1", "0", "*") for r in res14),
        "rj9_hits": 0,
        "rj9_max_hits": None,
        "rj9_prize_yuan": None,
        "sfc14_match_hits": None,
        "sfc_first_prize_yuan": None,
        "sfc_second_prize_yuan": None,
        "rj9_payout_yuan": None,
        "sfc_first_hits": 0,
        "sfc_second_hits": 0,
        "sfc_payout_yuan": None,
        "prize_tier_label": "待开赛",
    }
    if not out["all_finished"]:
        if out["settled_matches"] > 0:
            out["prize_tier_label"] = f"进行中 ({out['settled_matches']}/14)"
        return out

    if rj9_amount is not None:
        out["rj9_prize_yuan"] = round(float(rj9_amount), 2)
    if sfc_first_amount is not None:
        out["sfc_first_prize_yuan"] = round(float(sfc_first_amount), 2)
    if sfc_second_amount is not None:
        out["sfc_second_prize_yuan"] = round(float(sfc_second_amount), 2)

    if rj9_plan and rj9_plan.get("slips"):
        sel_idx = rj9_plan["selected_indices"]
        sub_res = [res14[i] for i in sel_idx]
        total_r9_hits = 0
        best_r9_matches = 0
        for slip in rj9_plan["slips"]:
            slip_matches = 0
            hit_mult = 1
            for pos, opts in enumerate(slip["selections"]):
                r = sub_res[pos]
                if r == "*":
                    hit_mult *= len(opts)
                    slip_matches += 1
                elif r in opts:
                    slip_matches += 1
                else:
                    hit_mult = 0
                    continue
                    break
            if slip_matches > best_r9_matches:
                best_r9_matches = slip_matches
            total_r9_hits += hit_mult
        out["rj9_hits"] = int(total_r9_hits)
        out["rj9_max_hits"] = int(best_r9_matches)
        if rj9_amount is not None:
            out["rj9_payout_yuan"] = round(total_r9_hits * float(rj9_amount), 2)

    if sfc14_plan and sfc14_plan.get("selections"):
        sels = sfc14_plan["selections"]
        miss_indices = [i for i in range(14) if res14[i] != "*" and res14[i] not in sels[i]]
        out["sfc14_match_hits"] = int(14 - len(miss_indices))
        # 取消场按全算中（乘该场复式选项数）
        star_mult = 1
        for i in range(14):
            if res14[i] == "*":
                star_mult *= len(sels[i])
        if len(miss_indices) == 0:
            out["sfc_first_hits"] = int(star_mult)
            # 复式猜全中 14 场同时附带每场多选产生的二等奖注数
            sec = 0
            for i in range(14):
                if res14[i] != "*" and len(sels[i]) > 1:
                    sec += star_mult * (len(sels[i]) - 1)
            out["sfc_second_hits"] = int(sec)
        elif len(miss_indices) == 1:
            m_idx = miss_indices[0]
            out["sfc_second_hits"] = int(star_mult * len(sels[m_idx]))
        # 只要命中的任一奖级还没公布，就不能把缺失金额折算成零。
        if ((sfc_first_amount is not None or sfc_second_amount is not None)
                and (not out["sfc_first_hits"] or sfc_first_amount is not None)
                and (not out["sfc_second_hits"] or sfc_second_amount is not None)):
            f_amt = float(sfc_first_amount or 0.0)
            s_amt = float(sfc_second_amount or 0.0)
            out["sfc_payout_yuan"] = round(out["sfc_first_hits"] * f_amt + out["sfc_second_hits"] * s_amt, 2)

    if not rj9_plan and not sfc14_plan:
        out["prize_tier_label"] = "本期轮空"
        return out
    tags = []
    if out["rj9_hits"] > 0:
        tags.append(f"中任9×{out['rj9_hits']}" + (f" ({out['rj9_payout_yuan']:,.0f}元)" if out["rj9_payout_yuan"] is not None else " (待官宣奖金)"))
    if out["sfc_first_hits"] > 0:
        tags.append(f"中一等×{out['sfc_first_hits']}")
    if out["sfc_second_hits"] > 0:
        tags.append(f"中二等×{out['sfc_second_hits']}")
    if tags:
        out["prize_tier_label"] = " / ".join(tags)
    else:
        out["prize_tier_label"] = "未中奖"
    return out


# ==============================================================================
# 4. 冻结模型训练（本机执行，ECS 严禁训练）
# ==============================================================================
def train_all_addon_bundles(
    *,
    addons_dir: Path = DEFAULT_ADDONS_DIR,
    active_json: Path = DEFAULT_ACTIVE_JSON,
    refresh_inputs: bool = False,
) -> dict[str, Any]:
    """在本机全量拟合三大新增模块冻结模型包并登记到 active.json 的 addons 节点。"""
    import lightgbm as lgb
    from catboost import CatBoostClassifier, Pool

    from time import monotonic
    started = monotonic()
    def progress(step, label):
        elapsed = monotonic() - started
        print(f"[{step}/5] {label}，耗时 {elapsed:.1f}s，预计剩余 {max(0, 5-step)*20}s", flush=True)

    progress(0, "加载训练底表")
    addons_dir.mkdir(parents=True, exist_ok=True)
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # --- A. 训练 JC-V3.3 (lin_avg_06_12_20) 与 ww 胜/双平 (V2_ens_l2_120) ---
    jc_exp_dir = ROOT / "research" / "experiments" / "EXP-JC-V33-BIG5"
    if str(jc_exp_dir) not in sys.path:
        sys.path.insert(0, str(jc_exp_dir))
    import run_jc_v33_ww_explore as ww_exp  # type: ignore

    df, ww_cols = ww_exp.load_or_build_explore_base(refresh=refresh_inputs)
    zc_parquet = ROOT / "research" / "experiments" / "EXP-JC-v32-FULL-ECO" / "input" / "zc.parquet"
    if refresh_inputs:
        # 月训先验证两份源表确有新增样本，避免新时间戳掩盖旧底表。
        zc_dates = pd.read_parquet(zc_parquet, columns=["sale_end_time"])
        limits = {"jc_big5_lin_avg.joblib": ("max_kickoff_utc", pd.to_datetime(df.kickoff_utc, utc=True).max()),
                  "zc_leadgen_base.joblib": ("max_sale_end", pd.to_datetime(zc_dates.sale_end_time).max())}
        for name, (field, latest) in limits.items():
            if (addons_dir / name).is_file():
                previous = joblib.load(addons_dir / name).get(field)
                if not previous and field == "max_sale_end" and active_json.is_file():
                    manifest = json.loads(active_json.read_text(encoding="utf-8"))
                    previous = manifest["addons"]["zc_leadgen"].get(field)
                if previous and latest <= pd.Timestamp(previous):
                    raise ValueError(f"{name} 训练底表未更新，最新时间 {latest}")
    if not set(WW_55_COLS).issubset(set(ww_cols)) or not df.match_id.is_unique:
        raise ValueError("五大训练字段缺失或场次唯一性异常")
    ww_cols = list(WW_55_COLS)
    progress(1, "五大训练输入校验通过")
    # 按开球时间过滤成熟样本（开球满 150 分钟）
    now_ns = int(pd.Timestamp.now(tz="UTC").value)
    tr_mask = (df["ready_ns"].to_numpy(dtype=np.int64) < now_ns) & df["label7"].notna().to_numpy()
    df_tr = df.loc[tr_mask].reset_index(drop=True)

    b36 = df_tr[["b365_1900_h", "b365_1900_d", "b365_1900_a"]].to_numpy(dtype=float)
    pin = df_tr[["pin_1900_h", "pin_1900_d", "pin_1900_a"]].to_numpy(dtype=float)
    crn = df_tr[["crn_1900_h", "crn_1900_d", "crn_1900_a"]].to_numpy(dtype=float)
    multi_1x2_coverage = (
        np.isfinite(devig_1x2_power(pin)).all(axis=1)
        | np.isfinite(devig_1x2_power(crn)).all(axis=1)
    )
    ah_line = df_tr["line"].to_numpy(dtype=float)
    ah_h_dec = df_tr["hk_odds"].to_numpy(dtype=float) + 1.0
    ah_a_dec = df_tr["opp_hk_odds"].to_numpy(dtype=float) + 1.0
    gl_line = df_tr["gl_line"].to_numpy(dtype=float)
    gl_o_dec = df_tr["gl_hk_odds"].to_numpy(dtype=float) + 1.0
    gl_u_dec = df_tr["gl_opp_hk_odds"].to_numpy(dtype=float) + 1.0

    prior7, _, _ = build_prior_v2(b36, pin, crn, ah_line, ah_h_dec, ah_a_dec, gl_line, gl_o_dec, gl_u_dec)
    valid = np.isfinite(prior7).all(axis=1)
    # 仅当进入实际训练样本的先验确实用到有效 Pinnacle/Crown 赔率时，冻结包才声明多庄口径。
    prior_uses_multi_1x2 = bool(multi_1x2_coverage[valid].any())
    df_tr = df_tr.loc[valid].reset_index(drop=True)
    logp_tr = np.log(np.clip(prior7[valid], 1e-12, 1.0))
    y_tr = df_tr["label7"].to_numpy(dtype=int)
    rel_round = df_tr["rel_round"].to_numpy(dtype=float)
    sw = compute_time_weights(rel_round, ref_round=float(rel_round.max()) + 1.0, decay=DECAY)

    X_raw = df_tr[ww_cols].to_numpy(dtype=np.float32)
    med, mu, sd = fit_standardizer(X_raw)
    X_std = apply_standardizer(X_raw, med, mu, sd)

    thetas = {
        "0.6": fit_structured_linear_theta(logp_tr, X_std, y_tr, sw, l2=0.60),
        "1.2": fit_structured_linear_theta(logp_tr, X_std, y_tr, sw, l2=1.20),
        "2.0": fit_structured_linear_theta(logp_tr, X_std, y_tr, sw, l2=2.00),
    }

    jc_path = addons_dir / "jc_big5_lin_avg.joblib"
    joblib.dump(
        {
            "schema_version": "1.0",
            "model_name": "jc_big5_v34_lin_avg_55f",
            "trained_at_utc": now_iso,
            "train_matches": int(len(df_tr)),
            "prior_uses_multi_1x2": prior_uses_multi_1x2,
            "max_kickoff_utc": str(df_tr["kickoff_utc"].max()),
            "feature_cols": list(ww_cols),
            "med": med,
            "mu": mu,
            "sd": sd,
            "thetas": thetas,
            "rule": {"min_season_round": 5, "leg_min_odds": 1.25, "ticket_min_odds": 2.00, "ticket_max_odds": 2.70, "p_min": 0.35, "ev_min": -0.08, "cap": 1},
        },
        jc_path,
        compress=3,
    )

    # 浅树正则 LightGBM + CatBoost（与 EXP-JC-V33-BIG5 改良 2 完全同超参）
    dtrain = lgb.Dataset(X_raw, label=y_tr, weight=sw, init_score=logp_tr.ravel(order="F"), free_raw_data=False)
    lgb_model = lgb.train(
        {
            "objective": "multiclass", "num_class": 7, "learning_rate": 0.03,
            "max_depth": 3, "num_leaves": 7, "min_child_samples": 100,
            "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.7,
            "reg_lambda": 50.0, "reg_alpha": 4.0, "seed": 42, "num_threads": 1, "verbose": -1,
        },
        dtrain,
        num_boost_round=70,
    )
    cat_model = CatBoostClassifier(
        loss_function="MultiClass", iterations=100, depth=3, learning_rate=0.04,
        l2_leaf_reg=60.0, random_seed=42, thread_count=1, verbose=False, allow_writing_files=False,
    )
    cat_model.fit(Pool(X_raw, label=y_tr, weight=sw, baseline=logp_tr))

    ww_path = addons_dir / "ww_win_dd_ens.joblib"
    joblib.dump(
        {
            "schema_version": "1.0",
            "model_name": "ww_win_dd_v34_ens_55f",
            "trained_at_utc": now_iso,
            "train_matches": int(len(df_tr)),
            "prior_uses_multi_1x2": prior_uses_multi_1x2,
            "max_kickoff_utc": str(df_tr["kickoff_utc"].max()),
            "feature_cols": list(ww_cols),
            "med": med,
            "mu": mu,
            "sd": sd,
            "theta_l2_120": thetas["1.2"],
            "lgb_model_str": lgb_model.model_to_string(),
            "cat_model": cat_model,
            "rule": {
                "min_season_round": 5, "p_win_min": 0.66, "ev_win_min": -0.04,
                "odds_win_min": 1.40, "odds_win_max": 1.95, "dedup_early_win": False,
                "p_dd_min": 0.58, "ev_dd_est_min": 0.00, "odds_dd_min": 1.45,
                "odds_dd_max": 2.20, "dd_max_haircut": -0.06,
            },
        },
        ww_path,
        compress=3,
    )

    progress(2, "五大冻结完成")
    # --- B. 复用独立传足训练入口，仅在此统一写回 active.json ---
    zc_summary = train_zc_addon_bundle(
        addons_dir=addons_dir,
        active_json=active_json,
        refresh_inputs=False,
        now_iso=now_iso,
        update_active=False,
    )
    progress(4, "传足冻结包已生成")

    # 登记到 active.json 的独立 addons 节点（绝不改动 prod / prod_live / rollback_target）
    summary = {
        "jc_big5_2x1": {
            "model_name": "jc_big5_v34_lin_avg_55f",
            "package_path": str(jc_path.relative_to(ROOT).as_posix()),
            "package_sha256": sha256_file(jc_path),
            "trained_at_utc": now_iso,
            "train_matches": int(len(df_tr)),
        },
        "ww_win_dd": {
            "model_name": "ww_win_dd_v34_ens_55f",
            "package_path": str(ww_path.relative_to(ROOT).as_posix()),
            "package_sha256": sha256_file(ww_path),
            "trained_at_utc": now_iso,
            "train_matches": int(len(df_tr)),
        },
        "zc_leadgen": zc_summary,
    }
    if active_json.is_file():
        active = json.loads(active_json.read_text(encoding="utf-8"))
        active["addons"] = summary
        active_json.write_text(json.dumps(active, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    progress(5, "冻结包与清单已生成")
    return summary


def train_zc_addon_bundle(
    *,
    addons_dir: Path = DEFAULT_ADDONS_DIR,
    active_json: Path = DEFAULT_ACTIVE_JSON,
    refresh_inputs: bool = False,
    rj9_budget: int = 1296,
    rj9_max_slips: int = 4,
    sfc14_budget: int = 6144,
    now_iso: str | None = None,
    update_active: bool = True,
) -> dict[str, Any]:
    """仅重训传足冻结包 zc_leadgen_base.joblib，并只刷新 active.json 的 addons.zc_leadgen 节点。"""
    from time import monotonic
    started = monotonic()

    def progress(step: int, label: str) -> None:
        elapsed = monotonic() - started
        print(f"[{step}/4] {label}，耗时 {elapsed:.1f}s", flush=True)

    addons_dir.mkdir(parents=True, exist_ok=True)
    now_iso = now_iso or datetime.now(timezone.utc).isoformat(timespec="seconds")
    zc_parquet = ROOT / "research" / "experiments" / "EXP-JC-v32-FULL-ECO" / "input" / "zc.parquet"
    zc_path = addons_dir / "zc_leadgen_base.joblib"
    if refresh_inputs:
        zc_dates = pd.read_parquet(zc_parquet, columns=["sale_end_time"])
        latest = pd.to_datetime(zc_dates.sale_end_time).max()
        if zc_path.is_file():
            previous = joblib.load(zc_path).get("max_sale_end")
            if not previous and active_json.is_file():
                manifest = json.loads(active_json.read_text(encoding="utf-8"))
                previous = (manifest.get("addons") or {}).get("zc_leadgen", {}).get("max_sale_end")
            if previous and latest <= pd.Timestamp(previous):
                raise ValueError(f"zc_leadgen_base.joblib 训练底表未更新，最新时间 {latest}")

    progress(0, "加载传足训练底表 zc.parquet")
    zc_df = pd.read_parquet(
        zc_parquet,
        columns=["draw_num", "match_num", "main_fixture_id", "sale_end_time",
                 "kickoff_utc", "main_home", "main_away", "domain"],
    )
    with open_readonly_db(DEFAULT_MAIN_DB) as main:
        zc_df = zc_history(main, zc_df)
    progress(1, f"传足历史报价按定稿窗口重取完成（{len(zc_df)} 场）")

    with open_readonly_db(DEFAULT_LOTTERY_DB) as lconn:
        m_res = {
            (str(r[0]), int(r[1])): str(r[2] or "")
            for r in lconn.execute("SELECT draw_num, match_num, result FROM zc_issue_matches").fetchall()
        }
        draw_times = {
            str(r[0]): str(r[1] or "")
            for r in lconn.execute("SELECT draw_num, draw_time FROM zc_issues").fetchall()
        }
    res_map = {"3": 0, "1": 1, "0": 2}
    y_zc = np.array([res_map.get(m_res.get((str(d), int(mn)), ""), -1) for d, mn in zip(zc_df["draw_num"], zc_df["match_num"])], dtype=int)
    p_base_z, X_z, ok_z, *_ = zc_features(zc_df)
    fit_m = ok_z & (y_zc >= 0)
    z_med, z_mu, z_sd = fit_standardizer(X_z[fit_m])
    X_z_std = np.clip((np.where(np.isfinite(X_z[fit_m]), X_z[fit_m], z_med) - z_mu) / z_sd, -3.5, 3.5)
    z_theta = fit_temp_cal_1x2_theta(np.log(np.clip(p_base_z[fit_m], 1e-6, 1.0)), y_zc[fit_m], X_z_std, l2=400.0)

    # 按赛季严格因果滚动估算黄金季 OOF 票面概率分布，作为在线 Top 50% 稳期门禁锚点（避免样本内校准泄漏）。
    zc_df = zc_df.assign(sale_dt=pd.to_datetime(zc_df["sale_end_time"], errors="coerce"))
    draw_known_dt = pd.to_datetime(
        zc_df["draw_num"].astype(str).map(draw_times), errors="coerce"
    ) + pd.Timedelta(days=1)
    progress(2, f"传足校准完成，按因果 OOF 口径计算多票门槛（任9={rj9_budget}/{rj9_max_slips}票，任14={sfc14_budget}）")
    hist_rj9_multi, hist_sfc14_h0 = compute_zc_oof_thresholds(
        zc_df,
        p_base_z,
        X_z,
        ok_z,
        y_zc,
        draw_known_dt=draw_known_dt,
        rj9_budget=rj9_budget,
        rj9_max_slips=rj9_max_slips,
        sfc14_budget=sfc14_budget,
    )

    if not hist_rj9_multi or not hist_sfc14_h0:
        raise ValueError("传足历史有效门槛样本为空")
    rule = {
        "rj9_budget": int(rj9_budget),
        "rj9_max_slips": int(rj9_max_slips),
        "sfc14_budget": int(sfc14_budget),
        "top_frac": 0.50,
    }
    r9_thr = float(np.median(hist_rj9_multi))
    r14_thr = float(np.median(hist_sfc14_h0))
    joblib.dump(
        {
            "schema_version": "1.0",
            "model_name": "zc_leadgen_v34_5feat_oof",
            "trained_at_utc": now_iso,
            "train_matches": int(fit_m.sum()),
            "max_sale_end": str(zc_df.sale_dt.max()),
            "tau": float(z_theta[0]),
            "theta": z_theta,
            "med": z_med,
            "mu": z_mu,
            "sd": z_sd,
            "rj9_top50_threshold": r9_thr,
            "sfc14_top50_threshold": r14_thr,
            "hist_rj9_multi": hist_rj9_multi[-200:],
            "hist_sfc14_h0": hist_sfc14_h0[-200:],
            "window": {"start_md": [9, 15], "end_md": [5, 10]},
            "rule": rule,
        },
        zc_path,
        compress=3,
    )
    progress(3, f"传足冻结包已写入（任9门槛={r9_thr:.5f}，任14门槛={r14_thr:.5f}）")

    zc_summary = {
        "model_name": "zc_leadgen_v34_5feat_oof",
        "package_path": str(zc_path.relative_to(ROOT).as_posix()),
        "package_sha256": sha256_file(zc_path),
        "trained_at_utc": now_iso,
        "train_matches": int(fit_m.sum()),
        "max_sale_end": str(zc_df.sale_dt.max()),
        "rj9_top50_threshold": r9_thr,
        "sfc14_top50_threshold": r14_thr,
        "rule": rule,
    }
    if update_active and active_json.is_file():
        active = json.loads(active_json.read_text(encoding="utf-8"))
        # 仅刷新 addons.zc_leadgen，严禁改动 prod / prod_live / rollback_target / jc_big5_2x1 / ww_win_dd。
        active.setdefault("addons", {})["zc_leadgen"] = zc_summary
        active_json.write_text(json.dumps(active, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    progress(4, "传足冻结包与清单更新完成")
    return zc_summary


def compute_zc_oof_thresholds(
    zc_df: pd.DataFrame,
    p_base_z: np.ndarray,
    X_z: np.ndarray,
    ok_z: np.ndarray,
    y_zc: np.ndarray,
    *,
    draw_known_dt: pd.Series | None = None,
    rj9_budget: int = 1296,
    rj9_max_slips: int = 4,
    sfc14_budget: int = 6144,
    l2: float = 400.0,
    min_train: int = 30,
) -> tuple[list[float], list[float]]:
    """按赛季严格因果滚动估算黄金季 OOF 票面概率分布，杜绝样本内校准与未来期次泄漏。

    对每个赛季 year，仅使用 season_year < year 且开奖已知时点早于该季 7 月 1 日的样本
    拟合标准化器与温度校准参数，再生成当季样本外校准概率并汇总黄金季有效期的票面概率。
    """
    sale_dt = pd.to_datetime(zc_df["sale_end_time"], errors="coerce")
    if getattr(sale_dt.dt, "tz", None) is not None:
        sale_dt = sale_dt.dt.tz_localize(None)
    if draw_known_dt is not None:
        known_dt = pd.to_datetime(draw_known_dt, errors="coerce")
    elif "known_dt" in zc_df.columns:
        known_dt = pd.to_datetime(zc_df["known_dt"], errors="coerce")
    else:
        # 兜底仅用于无 draw_time 的合成输入：假设开奖在截售后 1 天已知。
        known_dt = sale_dt + pd.Timedelta(days=1)
    if getattr(known_dt.dt, "tz", None) is not None:
        known_dt = known_dt.dt.tz_localize(None)

    season_year = (sale_dt.dt.year - (sale_dt.dt.month < 7).astype(int)).to_numpy(dtype=np.float64)
    valid_years = sorted({int(v) for v in season_year if np.isfinite(v)})
    fit_base = ok_z & (y_zc >= 0)

    hist_rj9_multi: list[float] = []
    hist_sfc14_h0: list[float] = []
    work_df = zc_df.loc[:, ["draw_num", "match_num"]].copy()
    work_df["sale_dt"] = sale_dt.to_numpy()
    work_df["season_year"] = season_year

    for year in valid_years:
        split = pd.Timestamp(year=year, month=7, day=1)
        # 严格因果训练窗：仅允许更早赛季且已在当季 7 月 1 日前开奖的样本参与校准拟合。
        train_m = (season_year < year) & (known_dt < split).to_numpy() & fit_base
        if int(train_m.sum()) < min_train or len(np.unique(y_zc[train_m])) < 3:
            continue
        med, mu, sd = fit_standardizer(X_z[train_m])
        X_tr_std = np.clip((np.where(np.isfinite(X_z[train_m]), X_z[train_m], med) - mu) / sd, -3.5, 3.5)
        theta = fit_temp_cal_1x2_theta(np.log(np.clip(p_base_z[train_m], 1e-6, 1.0)), y_zc[train_m], X_tr_std, l2=l2)
        bundle = {"med": med, "mu": mu, "sd": sd, "theta": theta}

        val_season_m = season_year == year
        val_ok_m = val_season_m & ok_z
        if not np.any(val_ok_m):
            continue
        p_oof = np.full((len(zc_df), 3), np.nan, dtype=np.float64)
        p_oof[val_ok_m] = zc_calibrate(p_base_z[val_ok_m], X_z[val_ok_m], bundle)

        sub = work_df.loc[val_season_m].copy()
        sub["cal_p3"] = p_oof[val_season_m, 0]
        sub["cal_p1"] = p_oof[val_season_m, 1]
        sub["cal_p0"] = p_oof[val_season_m, 2]
        for _, grp in sub.groupby("draw_num", sort=True):
            dt_v = grp["sale_dt"].iloc[0]
            if pd.isna(dt_v) or not in_zc_golden_window(pd.Timestamp(dt_v).to_pydatetime()):
                continue
            grp = grp.sort_values("match_num")
            probs14 = [
                (float(r.cal_p3), float(r.cal_p1), float(r.cal_p0))
                if (math.isfinite(r.cal_p3) and math.isfinite(r.cal_p1) and math.isfinite(r.cal_p0))
                else None
                for r in grp.itertuples(index=False)
            ]
            if len(probs14) == 14:
                r9 = solve_rj9_multi_rects(probs14, rj9_budget, max_slips=rj9_max_slips)
                if r9 is not None:
                    hist_rj9_multi.append(r9["p_pred"])
                r14 = solve_sfc14_rect1(probs14, sfc14_budget)
                if r14 is not None:
                    hist_sfc14_h0.append(round(r14["p_pred"], 6))
    return hist_rj9_multi, hist_sfc14_h0


# ==============================================================================
# 5. 在线推理与动态结算（ECS 2C2G 秒级执行，主库严格只读）
# ==============================================================================
def _norm_cn_team(name: str, league: str | None = None) -> str:
    """将队名按统一球队别名表归一化；传 league 时优先按赛事上下文精确消歧。"""
    raw = str(name or "").strip()
    if not raw:
        return ""
    cn = translate_name(raw, league=league) or raw
    clean = "".join(str(cn).split())
    clean = CN_NAME_PATCH.get(clean, clean)
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", clean.lower())


def _is_unique_prefix_match(short_key: str, full_key: str) -> bool:
    """仅判断长度至少 2 的严格前缀关系；精确名由前置阶段处理。"""
    if len(short_key) < 2 or len(full_key) < 2:
        return False
    return short_key != full_key and (full_key.startswith(short_key) or short_key.startswith(full_key))


def _load_onsale_batch(target_day: date, as_of: datetime, lottery_db: Path, latest_json: Path) -> list[dict]:
    """按销售日读取 18:55–19:00 原始批次，晚盘 latest 不参与早盘复算。"""
    earliest = datetime.combine(target_day, time(18, 55), BJT)
    window_end = datetime.combine(target_day, time(19), BJT)
    as_of_bjt = as_of.astimezone(BJT)
    frozen_json = latest_json.with_name(f"sporttery_onsale_early_{target_day.isoformat()}.json")
    if frozen_json.is_file():
        frozen = json.loads(frozen_json.read_text(encoding="utf-8"))
        stamp = str(frozen.get("snapshot_time_bjt") or "")[:19].replace("T", " ")
        if (earliest.strftime("%Y-%m-%d %H:%M:%S") <= stamp < window_end.strftime("%Y-%m-%d %H:%M:%S")
                and stamp <= as_of_bjt.strftime("%Y-%m-%d %H:%M:%S")):
            return frozen.get("matches") or []
    if lottery_db.is_file():
        # 按采集写入的本地时间字符串取窗口内首个非空批次，后续重试沿用冻结文件。
        try:
            with sqlite3.connect(f"{lottery_db.resolve().as_uri()}?mode=ro", uri=True) as conn:
                batch = conn.execute(
                    "SELECT snapshot_time_bjt FROM jc_onsale_snapshots "
                    "WHERE snapshot_time_bjt >= ? AND snapshot_time_bjt < ? AND snapshot_time_bjt <= ? "
                    "GROUP BY snapshot_time_bjt ORDER BY snapshot_time_bjt ASC LIMIT 1",
                    (earliest.strftime("%Y-%m-%d %H:%M:%S"), window_end.strftime("%Y-%m-%d %H:%M:%S"),
                     as_of_bjt.strftime("%Y-%m-%d %H:%M:%S")),
                ).fetchone()
                if batch:
                    conn.row_factory = sqlite3.Row
                    records = [dict(row) for row in conn.execute(
                        "SELECT * FROM jc_onsale_snapshots WHERE snapshot_time_bjt=?",
                        (batch[0],),
                    )]
                    if not frozen_json.exists():
                        _atomic_write_json(frozen_json, {"snapshot_time_bjt": batch[0], "matches": records})
                    return records
        except sqlite3.OperationalError as exc:
            if "no such table: jc_onsale_snapshots" not in str(exc).lower():
                raise
            # 兼容尚未初始化的隔离库；除此之外的数据库错误必须暴露给调度层。

    # 旧部署或离线调用可用 latest，但绝不把 19:00 后被覆盖的晚盘拿来补早盘。
    if latest_json.is_file():
        payload = json.loads(latest_json.read_text(encoding="utf-8"))
        stamp = str(payload.get("snapshot_time_bjt") or "")[:19].replace("T", " ")
        if (earliest.strftime("%Y-%m-%d %H:%M:%S") <= stamp < window_end.strftime("%Y-%m-%d %H:%M:%S")
                and stamp <= as_of_bjt.strftime("%Y-%m-%d %H:%M:%S")):
            if not frozen_json.exists():
                _atomic_write_json(frozen_json, payload)
            return payload.get("matches") or []
    return []


def _match_onsale_rows(rows: list[dict], onsale: list[dict], target_day: date, as_of: datetime) -> tuple[dict[int, dict], list[dict]]:
    """五大赛事按联赛、比赛日及主客队双向唯一匹配，歧义场次全部留空。"""
    row_keys = []
    for row in rows:
        league = str(row.get("league") or "").strip()
        row_keys.append((league, row["kickoff_bjt"][:10],
                         _norm_cn_team(row.get("home_team", ""), league=league or None),
                         _norm_cn_team(row.get("away_team", ""), league=league or None)))

    eligible = []
    earliest = datetime.combine(target_day, time(18, 55), BJT).strftime("%Y-%m-%d %H:%M:%S")
    window_end = datetime.combine(target_day, time(19), BJT).strftime("%Y-%m-%d %H:%M:%S")
    as_of_stamp = as_of.astimezone(BJT).strftime("%Y-%m-%d %H:%M:%S")
    for match in onsale:
        league = str(match.get("league_abbr") or "").strip()
        stamp = str(match.get("snapshot_time_bjt") or "")[:19].replace("T", " ")
        if (league not in BIG5_LEAGUES or str(match.get("sell_status")) != "1"
                or not earliest <= stamp < window_end or stamp > as_of_stamp):
            continue
        eligible.append((match, league, match.get("match_date", ""),
                         _norm_cn_team(match.get("home_team_all", ""), league=league),
                         _norm_cn_team(match.get("away_team_all", ""), league=league),
                         _norm_cn_team(match.get("home_team", ""), league=league),
                         _norm_cn_team(match.get("away_team", ""), league=league)))

    resolved: dict[int, dict] = {}
    resolved_onsale: set[int] = set()
    blocked_rows: set[int] = set()
    blocked_onsale: set[int] = set()

    # 完整双名精确、简称精确、前缀兜底分阶段执行；低优先级候选不能推翻高优先级命中。
    for stage in ("full", "short", "prefix"):
        row_edges: dict[int, set[int]] = {}
        onsale_edges: dict[int, set[int]] = {}
        for ri, (league, day, home, away) in enumerate(row_keys):
            if league not in BIG5_LEAGUES or ri in resolved or ri in blocked_rows:
                continue
            for oi, (_, on_league, on_day, full_home, full_away, short_home, short_away) in enumerate(eligible):
                if oi in resolved_onsale or oi in blocked_onsale or on_league != league or on_day != day:
                    continue
                if stage == "full":
                    matched = bool(home and away and home == full_home and away == full_away)
                elif stage == "short":
                    matched = bool(home and away and home == short_home and away == short_away)
                else:
                    home_keys = {key for key in (full_home, short_home) if key}
                    away_keys = {key for key in (full_away, short_away) if key}
                    matched = (any(_is_unique_prefix_match(home, key) for key in home_keys)
                               and any(_is_unique_prefix_match(away, key) for key in away_keys))
                if matched:
                    row_edges.setdefault(ri, set()).add(oi)
                    onsale_edges.setdefault(oi, set()).add(ri)

        for ri, matches in row_edges.items():
            if len(matches) == 1:
                oi = next(iter(matches))
                if len(onsale_edges[oi]) == 1:
                    resolved[ri] = eligible[oi][0]
                    resolved_onsale.add(oi)
        # 有高优先级候选但无法双向唯一的端点禁止降级到前缀阶段。
        blocked_rows.update(ri for ri in row_edges if ri not in resolved)
        blocked_onsale.update(oi for oi in onsale_edges if oi not in resolved_onsale)

    matched_ids = {id(match) for match in resolved.values()}
    unmatched = [item[0] for item in eligible if id(item[0]) not in matched_ids]
    return resolved, unmatched


def _unwrap_odds_phase(node: Any, prefer: tuple[str, ...] = ("closing", "opening")) -> Any:
    """兼容 5Dollar 嵌套结构（{opening, closing, inplay}）与平铺结构。"""
    if isinstance(node, dict):
        for k in prefer:
            sub = node.get(k)
            if isinstance(sub, (dict, list)) and sub:
                return sub
    return node


def _extract_1x2_open_from_odds_json(raw_json: str) -> tuple[float | None, float | None, float | None]:
    """提取 5Dollar 嵌套结构里的 1X2 初盘（opening）赔率，用于传足排雷红灯。"""
    try:
        obj = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
    except Exception:
        return None, None, None
    if not isinstance(obj, dict):
        return None, None, None
    m1x2 = obj.get("1x2") or obj.get("match_winner") or obj.get("fulltime_result") or {}
    if not isinstance(m1x2, dict):
        return None, None, None
    sub = m1x2.get("opening")
    if not isinstance(sub, dict):
        return None, None, None
    h = sub.get("home") or sub.get("1")
    d = sub.get("draw") or sub.get("X") or sub.get("x")
    a = sub.get("away") or sub.get("2")
    try:
        fh = float(h) if h is not None and float(h) > 1.0 else None
        fd = float(d) if d is not None and float(d) > 1.0 else None
        fa = float(a) if a is not None and float(a) > 1.0 else None
        return fh, fd, fa
    except (TypeError, ValueError):
        return None, None, None


def _extract_1x2_from_odds_json(raw_json: str) -> tuple[float | None, float | None, float | None, float | None, float | None]:
    """从 odds_snapshots / fixture_odds_multi 的 JSON 提取 1X2 与可选 Bet365 欧让平赔。"""
    try:
        obj = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
    except Exception:
        return None, None, None, None, None
    if not isinstance(obj, dict):
        return None, None, None, None, None
    m1x2_raw = obj.get("1x2") or obj.get("match_winner") or obj.get("fulltime_result") or {}
    m1x2 = _unwrap_odds_phase(m1x2_raw, ("closing", "opening"))
    if not isinstance(m1x2, dict):
        m1x2 = {}
    h = m1x2.get("home") or m1x2.get("1")
    d = m1x2.get("draw") or m1x2.get("X") or m1x2.get("x")
    a = m1x2.get("away") or m1x2.get("2")
    try:
        fh = float(h) if h is not None and float(h) > 1.0 else None
        fd = float(d) if d is not None and float(d) > 1.0 else None
        fa = float(a) if a is not None and float(a) > 1.0 else None
    except (TypeError, ValueError):
        fh = fd = fa = None
    # 可选：若未来报文内含 european_handicap (-1/+1 draw)，自动读取实盘欧让平
    eh_h1_d = eh_a1_d = None
    eh = obj.get("european_handicap") or obj.get("handicap_result")
    if isinstance(eh, list):
        for item in eh:
            if not isinstance(item, dict):
                continue
            lv = item.get("line") or item.get("handicap")
            dv = item.get("draw") or item.get("X")
            try:
                if lv is not None and dv is not None and float(dv) > 1.0:
                    if abs(float(lv) - (-1.0)) < 1e-6:
                        eh_h1_d = float(dv)
                    elif abs(float(lv) - 1.0) < 1e-6:
                        eh_a1_d = float(dv)
            except (TypeError, ValueError):
                continue
    return fh, fd, fa, eh_h1_d, eh_a1_d


def _extract_ah_gl_from_odds_json(raw_json: str, *, opening: bool = False) -> tuple[float | None, float | None, float | None, float | None, float | None, float | None]:
    """从 odds_snapshots 的 JSON 提取亚盘主/客欧赔与大小球大/小欧赔（用于传足排雷红灯）。"""
    try:
        obj = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
    except Exception:
        return None, None, None, None, None, None
    if not isinstance(obj, dict):
        return None, None, None, None, None, None

    def _pick_main(key: str, s1: str, s2: str) -> tuple[float | None, float | None, float | None]:
        market = obj.get(key)
        # 不能把当前盘伪装成开盘。无嵌套初盘时，调用方再用最早采集值。
        if opening:
            market = market.get("opening") if isinstance(market, dict) else None
        node = _unwrap_odds_phase(market, ("closing", "opening"))
        if isinstance(node, list) and node:
            best = None
            for it in node:
                if not isinstance(it, dict):
                    continue
                try:
                    lv = float(it.get("line"))
                    v1 = float(it.get(s1))
                    v2 = float(it.get(s2))
                except (TypeError, ValueError):
                    continue
                if v1 > 1.0 and v2 > 1.0:
                    gap = abs(v1 - v2)
                    if best is None or gap < best[0]:
                        best = (gap, lv, v1, v2)
            if best is not None:
                return best[1], best[2], best[3]
        elif isinstance(node, dict):
            try:
                lv = float(node.get("line"))
                v1 = float(node.get(s1))
                v2 = float(node.get(s2))
                if v1 > 1.0 and v2 > 1.0:
                    return lv, v1, v2
            except (TypeError, ValueError):
                pass
        return None, None, None

    ah_l, ah_h, ah_a = _pick_main("asian_handicap", "home", "away")
    gl_l, gl_o, gl_u = _pick_main("goal_line", "over", "under")
    return ah_l, ah_h, ah_a, gl_l, gl_o, gl_u


def _load_latest_presnap_1x2(db_path: Path, fids: list[str], as_of_utc: str, *, since: datetime | None = None) -> dict[str, dict]:
    """只读读取开球前最新 Bet365 / Pinnacle / Crown 1X2 与欧让平赔。"""
    out: dict[str, dict] = {str(fid): {} for fid in fids}
    if not fids or not db_path.is_file():
        return out
    with open_readonly_db(db_path) as conn:
        ph = ",".join("?" for _ in fids)
        for fid, bm, raw, stamp in conn.execute(
            f"SELECT fixture_id, lower(bookmaker), odds_json, collected_at FROM odds_snapshots "
            f"WHERE fixture_id IN ({ph}) AND collected_at <= ? ORDER BY collected_at ASC",
            [*fids, as_of_utc],
        ).fetchall():
            fh, fd, fa, eh_h1, eh_a1 = _extract_1x2_from_odds_json(raw)
            fresh = since is None or datetime.fromisoformat(stamp) >= since
            if fresh and fh and fd and fa:
                key = "b365" if "bet365" in bm else ("pin" if "pinnacle" in bm else ("crn" if "crown" in bm else bm))
                out[str(fid)][key] = (fh, fd, fa)
            if bm != "bet365":
                continue
            # 旧轨迹只使用截止点之前的真实主线，不用最新价冒充历史。
            quote = out[str(fid)]
            line, home, _ = _extract_ah_gl_from_odds_json(raw)[:3]
            if line is not None and home is not None:
                for hours in (6, 24):
                    if datetime.fromisoformat(stamp) <= datetime.fromisoformat(as_of_utc) - timedelta(hours=hours):
                        quote[hours] = (line, home - 1.)
            if fresh and eh_h1:
                out[str(fid)]["b365_eh_h1_draw"] = eh_h1
            if fresh and eh_a1:
                out[str(fid)]["b365_eh_a1_draw"] = eh_a1
        int_fids = [int(f) for f in fids if str(f).isdigit()]
        if int_fids:
            ph2 = ",".join("?" for _ in int_fids)
            for fid, bm, raw, stamp in conn.execute(
                f"SELECT fixture_id, lower(bookmaker), odds_json, fetched_at FROM fixture_odds_multi "
                f"WHERE fixture_id IN ({ph2}) AND fetched_at <= ?",
                [*int_fids, as_of_utc],
            ).fetchall():
                if since is not None and datetime.fromisoformat(stamp) < since:
                    continue
                fh, fd, fa, eh_h1, eh_a1 = _extract_1x2_from_odds_json(raw)
                sfid = str(fid)
                if fh and fd and fa:
                    key = "b365" if "bet365" in bm else ("pin" if "pinnacle" in bm else ("crn" if "crown" in bm else bm))
                    out.setdefault(sfid, {}).setdefault(key, (fh, fd, fa))
                if bm != "bet365":
                    continue
                if eh_h1:
                    out.setdefault(sfid, {}).setdefault("b365_eh_h1_draw", eh_h1)
                if eh_a1:
                    out.setdefault(sfid, {}).setdefault("b365_eh_a1_draw", eh_a1)
    return out


def load_addon(path: Path, key: str):
    """正式推理必须与部署清单中的包逐字节一致，候选回放由复算脚本单独验签。"""
    if path.parent == DEFAULT_ADDONS_DIR:
        registered = json.loads(DEFAULT_ACTIVE_JSON.read_text(encoding="utf-8"))["addons"][key]
        if ROOT / registered["package_path"] != path or sha256_file(path) != registered["package_sha256"]:
            raise ValueError(f"{key} 冻结包与部署清单不一致")
    return joblib.load(path)


def addon_matrix(frame, jc_bundle, ww_bundle):
    """向后兼容双包入口：逐包委托给 model.heads.extract_addon_matrix，保持严校验。"""
    X_jc = extract_addon_matrix(frame, jc_bundle)
    extract_addon_matrix(frame, ww_bundle)
    return X_jc


def predict_addon_probs(prior7, X_raw, jc_bundle, ww_bundle):
    """向后兼容双包概率入口：底层分别委托纯 JC 头与纯 WW 头。"""
    p7_jc = score_jc_probs(prior7, X_raw, jc_bundle)
    p7_ww = score_ww_probs(prior7, X_raw, ww_bundle)
    return p7_jc, p7_ww


def _prepare_big5_early_state(
    target_day: date,
    *,
    db_path: Path,
    as_of: datetime,
    since: datetime | None = None,
) -> dict[str, Any] | None:
    """构建当日五大早盘 55 列客观状态快照（零模型包依赖，WW 与 JC 共享此输入但不互绑）。"""
    from model.core.pools import paired_hk_odds
    from model.features.v2_prematch import build_v2_prematch_rows, evaluate_match_preflight_gate
    from model.pipelines.predict_daily import _discover_v2_sales_day_matches, load_v2_history_state

    v2_state = load_v2_history_state(ROOT)
    all_matches = _discover_v2_sales_day_matches(
        target_day, v2_state, db_path=db_path, as_of_utc=as_of,
    )
    window_start = datetime.combine(target_day, time(19), BJT)
    window_end = datetime.combine(target_day + timedelta(days=1), time(12), BJT)
    big5_matches = [
        m for m in all_matches
        if m.get("league") in BIG5_LEAGUES
        and m.get("kickoff_utc")
        and window_start <= datetime.fromisoformat(str(m["kickoff_utc"]).replace("Z", "+00:00")).astimezone(BJT) < window_end
    ]
    if not big5_matches:
        return None
    playable, _ = evaluate_match_preflight_gate(big5_matches, as_of_utc=as_of, track="early")
    if since is not None:
        playable = [m for m in playable if m.get("odds_collected_at")
                    and datetime.fromisoformat(m["odds_collected_at"]) >= since]
    if not playable:
        raise ValueError("五大赛程存在，但没有通过赛前数据检查的场次")
    df_feat = build_v2_prematch_rows(
        playable, db_path=db_path, as_of_utc=as_of, track="early",
        feature_version="v3", include_event_edges=True, kappa_profile="poisson", addon_features=True,
    )
    if df_feat.empty:
        raise ValueError("五大赛前特征为空")
    df_feat = df_feat.copy()
    df_feat["opp_hk_odds"] = paired_hk_odds(df_feat)

    ah = df_feat[(df_feat["market_key"] == "asian_handicap") & (df_feat["side_tag"] == "home")].drop_duplicates("match_id").copy()
    if ah.empty:
        raise ValueError("缺少真实让球主盘")
    gl = df_feat[(df_feat["market_key"] == "goal_line") & (df_feat["side_tag"] == "over")][
        ["match_id", "line", "hk_odds", "opp_hk_odds"]
    ].drop_duplicates("match_id").rename(
        columns={"line": "gl_line", "hk_odds": "gl_hk_odds", "opp_hk_odds": "gl_opp_hk_odds"}
    )
    ah = ah.merge(gl, on="match_id", how="left")
    fids = [str(normalize_fixture_id(x)) for x in ah["fixture_id"].tolist()]
    quotes = _load_latest_presnap_1x2(db_path, fids, as_of.astimezone(timezone.utc).isoformat(), since=since)

    b36_arr = np.full((len(ah), 3), np.nan, dtype=float)
    pin_arr = np.full((len(ah), 3), np.nan, dtype=float)
    crn_arr = np.full((len(ah), 3), np.nan, dtype=float)
    for i, fid in enumerate(fids):
        q = quotes.get(fid, {})
        if "b365" in q:
            b36_arr[i] = q["b365"]
        if "pin" in q:
            pin_arr[i] = q["pin"]
        if "crn" in q:
            crn_arr[i] = q["crn"]

    for hours in (6, 24):
        prior = np.array([quotes[fid].get(hours, (np.nan, np.nan)) for fid in fids])
        ah[f"line_move_{hours}h"] = (ah.line - prior[:, 0]).fillna(0.)
        ah[f"hk_move_{hours}h"] = (ah.hk_odds - prior[:, 1]).fillna(0.)

    return {
        "ah": ah,
        "fids": fids,
        "quotes": quotes,
        "playable": playable,
        "b36_arr": b36_arr,
        "pin_arr": pin_arr,
        "crn_arr": crn_arr,
        "ah_line": pd.to_numeric(ah["line"], errors="coerce").to_numpy(dtype=float),
        "ah_h_dec": pd.to_numeric(ah["hk_odds"], errors="coerce").to_numpy(dtype=float) + 1.0,
        "ah_a_dec": pd.to_numeric(ah.get("opp_hk_odds"), errors="coerce").to_numpy(dtype=float) + 1.0,
        "gl_line": pd.to_numeric(ah.get("gl_line"), errors="coerce").to_numpy(dtype=float),
        "gl_o_dec": pd.to_numeric(ah.get("gl_hk_odds"), errors="coerce").to_numpy(dtype=float) + 1.0,
        "gl_u_dec": pd.to_numeric(ah.get("gl_opp_hk_odds"), errors="coerce").to_numpy(dtype=float) + 1.0,
    }


def _score_single_early_lane(
    state: dict[str, Any] | None,
    bundle: dict[str, Any],
    lane: str,
) -> list[dict]:
    """按单条早盘扩展线（ww_win_dd 或 jc_big5_2x1）独立算先验与 7 档概率。"""
    if state is None:
        return []
    ah = state["ah"]
    fids = list(state["fids"])
    quotes = state["quotes"]
    playable = state["playable"]
    b36_arr = state["b36_arr"]
    ah_line = state["ah_line"]

    prior7, lh_mkt, la_mkt = build_single_bundle_prior(
        b36_arr, state["pin_arr"], state["crn_arr"],
        ah_line, state["ah_h_dec"], state["ah_a_dec"],
        state["gl_line"], state["gl_o_dec"], state["gl_u_dec"],
        bundle, prior_fn=build_prior_v2,
    )
    valid_mask = np.isfinite(prior7).all(axis=1) & np.isfinite(b36_arr).all(axis=1)
    # CatBoost 与线性头均剔除缺基础盘口场次，保证单线行为与原双包路径逐键等价。
    if valid_mask.any() and not valid_mask.all():
        ah = ah.loc[valid_mask].reset_index(drop=True)
        fids = [fid for fid, ok in zip(fids, valid_mask) if ok]
        prior7, lh_mkt, la_mkt, b36_arr, ah_line = (
            a[valid_mask] for a in (prior7, lh_mkt, la_mkt, b36_arr, ah_line)
        )
        valid_mask = valid_mask[valid_mask]
    if not valid_mask.any():
        raise ValueError("没有可用的早盘基础概率")

    X_raw = extract_addon_matrix(ah, bundle)
    if lane == "jc_big5_2x1":
        p7 = score_jc_probs(prior7, X_raw, bundle)
        prob_key = "p7_jc"
    elif lane == "ww_win_dd":
        p7 = score_ww_probs(prior7, X_raw, bundle)
        prob_key = "p7_ww"
    else:
        raise ValueError(f"不支持的早盘扩展线：{lane}")

    meta_by_mid = {str(normalize_fixture_id(m["fixture_id"])): m for m in playable}
    results: list[dict] = []
    for i, row in enumerate(ah.itertuples(index=False)):
        fid = fids[i]
        m_meta = meta_by_mid.get(fid, {})
        q = quotes.get(fid, {})
        ko_utc = str(getattr(row, "kickoff_utc", "") or m_meta.get("kickoff_utc", ""))
        ko_bj = ""
        if ko_utc:
            ko_bj = datetime.fromisoformat(ko_utc.replace("Z", "+00:00")).astimezone(BJT).isoformat(timespec="minutes")
        p7_list = p7[i].tolist()
        results.append(
            {
                "match_id": fid,
                "league": str(getattr(row, "league", "") or m_meta.get("league", "")),
                "round_no": int(row.team_played_min) + 1,
                "kickoff_utc": ko_utc,
                "kickoff_bjt": ko_bj,
                "home_team": str(getattr(row, "home_team", "") or m_meta.get("home_team", "") or m_meta.get("home", "")),
                "away_team": str(getattr(row, "away_team", "") or m_meta.get("away_team", "") or m_meta.get("away", "")),
                "ah_line": float(ah_line[i]) if math.isfinite(ah_line[i]) else None,
                "lh_mkt": float(lh_mkt[i]) if math.isfinite(lh_mkt[i]) else None,
                "la_mkt": float(la_mkt[i]) if math.isfinite(la_mkt[i]) else None,
                "b365_h": float(b36_arr[i, 0]) if math.isfinite(b36_arr[i, 0]) else None,
                "b365_d": float(b36_arr[i, 1]) if math.isfinite(b36_arr[i, 1]) else None,
                "b365_a": float(b36_arr[i, 2]) if math.isfinite(b36_arr[i, 2]) else None,
                "b365_eh_h1_draw": q.get("b365_eh_h1_draw"),
                "b365_eh_a1_draw": q.get("b365_eh_a1_draw"),
                "odds_collected_at": m_meta.get("odds_collected_at"),
                "features": [float(v) if np.isfinite(v) else None for v in X_raw[i]],
                "prior7": prior7[i].tolist(),
                "p7": p7_list,
                prob_key: p7_list,
            }
        )
    return results


def _predict_big5_probs_for_day(
    target_day: date,
    *,
    db_path: Path,
    jc_bundle: dict,
    ww_bundle: dict,
    as_of: datetime,
    since: datetime | None = None,
) -> list[dict]:
    """向后兼容旧双包调用入口：共用一次 state 构建，内部走单线独立打分后按 match_id 合并。"""
    state = _prepare_big5_early_state(target_day, db_path=db_path, as_of=as_of, since=since)
    if state is None:
        return []
    jc_rows = _score_single_early_lane(state, jc_bundle, "jc_big5_2x1")
    ww_rows = _score_single_early_lane(state, ww_bundle, "ww_win_dd")
    ww_by_id = {r["match_id"]: r["p7_ww"] for r in ww_rows}
    merged: list[dict] = []
    for r in jc_rows:
        p7_ww = ww_by_id.get(r["match_id"])
        if p7_ww is None:
            continue
        item = {k: v for k, v in r.items() if k != "p7"}
        item["p7_ww"] = p7_ww
        merged.append(item)
    return merged


def _atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run_early_addons(
    target_day: date,
    *,
    db_path: Path = DEFAULT_MAIN_DB,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    addons_dir: Path = DEFAULT_ADDONS_DIR,
    jc_onsale_json: Path = DEFAULT_JC_ONSALE_JSON,
    lottery_db: Path = DEFAULT_LOTTERY_DB,
    as_of: datetime | None = None,
    lanes: tuple[str, ...] = ("ww_win_dd", "jc_big5_2x1"),
) -> dict[str, Any]:
    """每日 18:55 早盘主线完成后独立运行 ww 胜/双平与竞彩 JC 2 串 1（单线故障互不连坐）。"""
    req_lanes = tuple(lanes)
    invalid_lanes = [ln for ln in req_lanes if ln not in ("ww_win_dd", "jc_big5_2x1")]
    if invalid_lanes:
        raise ValueError(f"不支持的早盘扩展线：{invalid_lanes}")

    since = datetime.combine(target_day, time(18, 55), BJT) if as_of is None else None
    # 主轨较慢时允许复用定稿前的数据，不把之后采到的盘口带入早盘。
    as_of = min(as_of or datetime.now(BJT), datetime.combine(target_day, time(19), BJT))

    # 当日赛前 55 列客观状态仅构建一次，不依赖任何模型包。
    state = _prepare_big5_early_state(target_day, db_path=db_path, as_of=as_of, since=since)

    lane_results: dict[str, dict[str, Any]] = {}
    ww_out: dict[str, Any] | None = None
    jc_out: dict[str, Any] | None = None
    ww_rows: list[dict] = []
    jc_rows: list[dict] = []
    jc_matched: list[dict] = []
    hashes: dict[str, str] = {}

    # 1) 外盘 ww 胜负 / 双平（完全独立加载、打分、落盘；JC 缺包或异常绝不连坐 WW）
    if "ww_win_dd" in req_lanes:
        ww_bundle_path = addons_dir / "ww_win_dd_ens.joblib"
        try:
            if not ww_bundle_path.is_file():
                raise FileNotFoundError(f"缺少 WW 冻结模型包：{ww_bundle_path}")
            ww_bundle = load_addon(ww_bundle_path, "ww_win_dd")
            ww_rows = _score_single_early_lane(state, ww_bundle, "ww_win_dd")
            ww_picks = select_ww_win_dd_v2(ww_rows)
            ww_out = {
                "sales_date": target_day.isoformat(),
                "updated_at_bjt": as_of.astimezone(BJT).isoformat(timespec="seconds"),
                "model_name": ww_bundle.get("model_name", "ww_win_dd_v34_ens_55f"),
                "scanned_matches": len(ww_rows),
                "picks": ww_picks,
            }
            hashes[ww_bundle_path.name] = sha256_file(ww_bundle_path)
            _atomic_write_json(snapshots_dir / "audit" / f"early_ww_{target_day}.json", {
                "as_of": as_of.isoformat(), "feature_cols": WW_55_COLS,
                "rows": ww_rows, "ww": ww_out, "hash": hashes[ww_bundle_path.name],
            })
            _atomic_write_json(snapshots_dir / f"ww_win_dd_{target_day.isoformat()}.json", ww_out)
            lane_results["ww_win_dd"] = {"status": "ok", "count": len(ww_picks)}
        except Exception as exc:
            lane_results["ww_win_dd"] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            print(f"[addons-early][ERROR] ww_win_dd 独立失败（不影响其他线）：{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    # 2) 竞彩 JC-V3.4 纯五大 2 串 1（完全独立加载、打分、落盘；WW 缺包或缺 CatBoost 绝不连坐 JC）
    if "jc_big5_2x1" in req_lanes:
        jc_bundle_path = addons_dir / "jc_big5_lin_avg.joblib"
        try:
            if not jc_bundle_path.is_file():
                raise FileNotFoundError(f"缺少 JC 冻结模型包：{jc_bundle_path}")
            jc_bundle = load_addon(jc_bundle_path, "jc_big5_2x1")
            jc_rows = _score_single_early_lane(state, jc_bundle, "jc_big5_2x1")
            onsale = _load_onsale_batch(target_day, as_of, lottery_db, jc_onsale_json)
            matched_rows, unmatched_matches = _match_onsale_rows(jc_rows, onsale, target_day, as_of)
            for row_idx, r in enumerate(jc_rows):
                jm = matched_rows.get(row_idx)
                if jm is None:
                    continue
                if (_norm_cn_team(jm.get("home_team_all") or jm.get("home_team", "")) != _norm_cn_team(r["home_team"])
                        or _norm_cn_team(jm.get("away_team_all") or jm.get("away_team", "")) != _norm_cn_team(r["away_team"])):
                    print(f"[addons-early][INFO] 唯一前缀兜底对齐: {jm.get('match_num_str', '')} {jm.get('home_team')} vs {jm.get('away_team')} -> {r['home_team']} vs {r['away_team']}", flush=True)
                jc_matched.append(
                    {
                        **r,
                        "p7": r["p7_jc"],
                        "match_num_str": jm.get("match_num_str", ""),
                        "had_h": jm.get("had_h"),
                        "had_d": jm.get("had_d"),
                        "had_a": jm.get("had_a"),
                        "hhad_goal_line": jm.get("hhad_goal_line"),
                        "hhad_h": jm.get("hhad_h"),
                        "hhad_d": jm.get("hhad_d"),
                        "hhad_a": jm.get("hhad_a"),
                    }
                )
            parlays = build_jc_parlays_rule_b(jc_matched)
            row_days = {r["kickoff_bjt"][:10] for r in jc_rows}
            unmatched_big5_onsale = [
                f"{m.get('match_num_str', '')} {m.get('league_abbr', '')} {m.get('home_team', '')} vs {m.get('away_team', '')}".strip()
                for m in unmatched_matches if m.get("match_date") in row_days
            ]
            if unmatched_big5_onsale:
                print(f"[addons-early][WARN] 五大联赛在售竞彩未匹配或匹配歧义 ({len(unmatched_big5_onsale)} 场): {unmatched_big5_onsale}", flush=True)
            if jc_rows and not jc_matched:
                print(f"[addons-early][WARN] {target_day} 未取得可用的早盘体彩批次，竞彩扩展标记 missing_data", flush=True)
            jc_out = {
                "sales_date": target_day.isoformat(),
                "updated_at_bjt": as_of.astimezone(BJT).isoformat(timespec="seconds"),
                "model_name": jc_bundle.get("model_name", "jc_big5_v34_lin_avg_55f"),
                "status": "missing_data" if jc_rows and not jc_matched else "ok",
                "matched_onsale_matches": len(jc_matched),
                "unmatched_big5_onsale": unmatched_big5_onsale,
                "parlays": parlays,
            }
            hashes[jc_bundle_path.name] = sha256_file(jc_bundle_path)
            _atomic_write_json(snapshots_dir / "audit" / f"early_jc_{target_day}.json", {
                "as_of": as_of.isoformat(), "feature_cols": WW_55_COLS,
                "rows": jc_rows, "jc_inputs": jc_matched, "jc": jc_out, "hash": hashes[jc_bundle_path.name],
            })
            _atomic_write_json(snapshots_dir / f"jc_parlay_{target_day.isoformat()}.json", jc_out)
            lane_results["jc_big5_2x1"] = {"status": jc_out["status"], "count": len(parlays)}
        except Exception as exc:
            lane_results["jc_big5_2x1"] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            print(f"[addons-early][ERROR] jc_big5_2x1 独立失败（不影响其他线）：{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    # 双线均成功时继续写兼容联合审计文件，保证既有下游零回归。
    if ww_out is not None and jc_out is not None:
        ww_by_id = {r["match_id"]: r["p7_ww"] for r in ww_rows}
        merged_rows = [{**{k: v for k, v in r.items() if k != "p7"}, "p7_ww": ww_by_id.get(r["match_id"])} for r in jc_rows]
        _atomic_write_json(snapshots_dir / "audit" / f"early_{target_day}.json", {
            "as_of": as_of.isoformat(), "feature_cols": WW_55_COLS, "rows": merged_rows, "jc_inputs": jc_matched,
            "main_ids": [], "ww": ww_out, "jc": jc_out, "hashes": hashes,
        })

    ok_lanes = [ln for ln, info in lane_results.items() if info.get("status") != "failed"]
    failed_lanes = [ln for ln, info in lane_results.items() if info.get("status") == "failed"]
    if not ok_lanes:
        err_msg = "; ".join(f"{ln}: {lane_results[ln].get('error')}" for ln in failed_lanes)
        raise RuntimeError(f"早盘扩展全部目标线失败：{err_msg}")

    ww_cnt = int(lane_results.get("ww_win_dd", {}).get("count", 0))
    jc_cnt = int(lane_results.get("jc_big5_2x1", {}).get("count", 0))
    overall = "partial_failed" if failed_lanes else "ok"
    print(f"[addons-early] {target_day} 完成({overall})：ww={ww_cnt} 单, jc={jc_cnt} 注, failed={failed_lanes}", flush=True)
    return {"status": overall, "ww_count": ww_cnt, "jc_count": jc_cnt, "lanes": lane_results}


def bind_zc_fixtures(matches: list[dict], fixtures: list[tuple]) -> None:
    """按联赛、北京时间比赛日和主客队双向核对。多条不同 ID 不猜测。"""
    index = {}
    for league, fid, kickoff, home, away in fixtures:
        ko = datetime.fromisoformat(kickoff.replace("Z", "+00:00")).astimezone(BJT)
        key = (league, ko.date().isoformat(), _norm_cn_team(home), _norm_cn_team(away))
        index.setdefault(key, set()).add((str(fid), ko.isoformat()))
    for m in matches:
        m.pop("fixture_id", None)
        m.pop("kickoff_bjt", None)
        candidates = set()
        for suffix in ("_all", ""):
            key = (m["match_name"], m["start_time"][:10], _norm_cn_team(m["home_team" + suffix]),
                   _norm_cn_team(m["away_team" + suffix]))
            candidates.update(index.get(key, ()))
        if len(candidates) == 1:
            m["fixture_id"], m["kickoff_bjt"] = candidates.pop()


def fetch_zc_extra_odds(
    matches14: list[dict],
    *,
    already_have: set[tuple[str, str]] | None = None,
    fixtures: list[tuple] | None = None,
    timeout: int = 15,
) -> dict[tuple[str, str], dict]:
    """按需补抓传足 14 场里主库 odds_snapshots 尚未命中的 5Dollar 实时赔率。

    只针对当期主库缺失场次对应的联赛拉取 scheduled 列表，并仅对命中的缺失场次调用
    `/fixtures/{id}/odds`（遵循 FIVEDOLLAR_MIN_INTERVAL）；任何网络或权限异常均静默降级。
    """
    load_keys()
    api_key = os.getenv("FIVEDOLLAR_API_KEY", "").strip()
    if not api_key:
        return {}
    have = already_have or set()
    needed_lids: dict[str, int] = {}
    wanted_pairs: set[tuple[str, str]] = set()
    for m in matches14:
        k_all = (_norm_cn_team(m.get("home_team_all") or m.get("home_team", "")), _norm_cn_team(m.get("away_team_all") or m.get("away_team", "")))
        k_short = (_norm_cn_team(m.get("home_team", "")), _norm_cn_team(m.get("away_team", "")))
        if k_all in have or k_short in have:
            continue
        lg = str(m.get("match_name") or "").strip()
        lid = ZC_LEAGUE_ALIAS_TO_5D.get(lg)
        if lid is not None:
            needed_lids[lg] = lid
            if k_all[0] and k_all[1]:
                wanted_pairs.add(k_all)
            if k_short[0] and k_short[1]:
                wanted_pairs.add(k_short)
    if not needed_lids or not wanted_pairs:
        return {}

    client = Client(api_key, min_interval=fivedollar_min_interval(), retry_429=True)
    # 计算当期传足 UTC 日期窗口，供不支持 ?season= 的国内杯赛（如英联赛杯/意大利杯）按日期兜底查询
    parsed_dts: list[datetime] = []
    for m in matches14:
        st_raw = str(m.get("start_time") or "").strip()
        if len(st_raw) >= 10:
            try:
                dt = datetime.strptime(st_raw[:19], "%Y-%m-%d %H:%M:%S" if len(st_raw) >= 19 else "%Y-%m-%d").replace(tzinfo=BJT)
                parsed_dts.append(dt.astimezone(timezone.utc))
            except ValueError:
                pass
    now_utc = datetime.now(timezone.utc)
    win_start = int(((min(parsed_dts) - timedelta(days=2)) if parsed_dts else (now_utc - timedelta(days=1))).timestamp())
    win_end = int(((max(parsed_dts) + timedelta(days=2)) if parsed_dts else (now_utc + timedelta(days=7))).timestamp())

    def _get_league_fixtures(path: str, **params):
        try:
            return client.get(path, **params)
        except Exception as exc:
            err_txt = str(exc)
            if "season" in params and ("season_not_found" in err_txt or "addressed by date" in err_txt or "HTTP 404" in err_txt):
                fb_params = {k: v for k, v in params.items() if k != "season"}
                fb_params.update(start_time=win_start, end_time=win_end)
                return client.get(path, **fb_params)
            raise

    out: dict[tuple[str, str], dict] = {}
    for lg, lid in needed_lids.items():
        try:
            res = _get_league_fixtures(
                f"/leagues/{lid}/fixtures",
                season=SEASON_5D,
                status="scheduled",
                order="asc",
                per_page=50,
                page=1,
            )
            for fx in res.get("data") or []:
                home = (fx.get("teams") or {}).get("home", {}).get("name", "")
                away = (fx.get("teams") or {}).get("away", {}).get("name", "")
                kh, ka = _norm_cn_team(home), _norm_cn_team(away)
                if not (kh and ka) or (kh, ka) not in wanted_pairs:
                    continue
                fid = fx.get("id")
                if not fid:
                    continue
                if fixtures is not None and fx.get("kickoff_utc"):
                    fixtures.append((lg, fid, fx["kickoff_utc"], home, away))
                try:
                    try:
                        # 训练外盘只取 Bet365；去掉 5Dollar 已下线的 sbobet（及 Pro 不含的 pinnacle），避免无谓 400
                        payload = client.get(f"/fixtures/{fid}/odds", bookmakers="bet365")
                    except Exception:
                        payload = client.get(f"/fixtures/{fid}/odds")
                    if str((payload.get("data") or {}).get("fixture_id")) != str(fid):
                        continue
                    od = odds_block(payload)
                    # 训练外盘只取 Bet365，不能把其他庄家的价格当作同一市场。
                    if od:
                        fh, fd, fa, _, _ = _extract_1x2_from_odds_json(od)
                        if fh and fd and fa:
                            out[(kh, ka)] = {"fixture_id": str(fid), "raw": od}
                except Exception as exc:
                    print(f"[zc-extra-odds][WARN] 场次 {home} vs {away} ({fid}) 赔率拉取跳过：{type(exc).__name__}: {exc}", flush=True)
        except Exception as exc:
            print(f"[zc-extra-odds][WARN] 按需补抓 {lg}({lid}) 跳过：{type(exc).__name__}: {exc}", flush=True)
    return out


def run_zc_issue(
    draw_num: str | None = None,
    *,
    main_db: Path = DEFAULT_MAIN_DB,
    lottery_db: Path = DEFAULT_LOTTERY_DB,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    addons_dir: Path = DEFAULT_ADDONS_DIR,
    jc_onsale_json: Path = DEFAULT_JC_ONSALE_JSON,
    fetch_extra: bool = True,
    as_of: datetime | None = None,
) -> dict[str, Any]:
    """按期执行传统足彩任 9 / 任 14 高命中引流计算（截售前 3 小时 5 分钟启动，截售前 3 小时定稿）。"""
    # 显式指定历史时点时，禁止使用当前网络报价。
    fetch_extra = fetch_extra and as_of is None
    now_bjt = (as_of or datetime.now(BJT)).astimezone(BJT)
    zc_bundle_path = addons_dir / "zc_leadgen_base.joblib"
    if not zc_bundle_path.is_file():
        raise FileNotFoundError("缺少传足冻结包")
    zc_bundle = load_addon(zc_bundle_path, "zc_leadgen")

    with open_readonly_db(lottery_db) as lconn:
        if draw_num:
            iss = lconn.execute(
                "SELECT draw_num, sale_begin_time, sale_end_time, estimate_draw_time, fetched_at FROM zc_onsale_issues WHERE draw_num=?",
                (str(draw_num),),
            ).fetchone()
        else:
            iss = lconn.execute(
                "SELECT draw_num, sale_begin_time, sale_end_time, estimate_draw_time, fetched_at "
                "FROM zc_onsale_issues WHERE sale_end_time >= ? ORDER BY sale_end_time ASC LIMIT 1",
                (now_bjt.strftime("%Y-%m-%d %H:%M:%S"),),
            ).fetchone()
        if iss is None:
            raise ValueError("找不到指定在售期次")
        dn, sale_begin, sale_end, est_draw = str(iss[0]), str(iss[1] or ""), str(iss[2] or ""), str(iss[3] or "")
        ms_rows = lconn.execute(
            "SELECT match_num, match_name, start_time, home_team, home_team_all, away_team, away_team_all, ref_h, ref_d, ref_a "
            "FROM zc_onsale_matches WHERE draw_num=? ORDER BY match_num ASC",
            (dn,),
        ).fetchall()

    matches14 = [
        {
            "match_num": int(r[0]), "match_name": str(r[1] or ""), "start_time": str(r[2] or ""),
            "home_team": str(r[3] or ""), "home_team_all": str(r[4] or r[3] or ""),
            "away_team": str(r[5] or ""), "away_team_all": str(r[6] or r[5] or ""),
            "ref_h": r[7], "ref_d": r[8], "ref_a": r[9],
        }
        for r in ms_rows
    ]
    se_dt = datetime.strptime(sale_end[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=BJT) if len(sale_end) >= 19 else now_bjt
    deadline = se_dt - timedelta(hours=3)
    batch_start = deadline - timedelta(minutes=5)
    if as_of is None:
        frozen = snapshots_dir / f"zc_issue_{dn}.json"
        if frozen.is_file():
            # 定稿后只读取期号匹配、结构完整的冻结结果；不重新采集，也不改写冻结快照。
            frozen_doc = json.loads(frozen.read_text(encoding="utf-8"))
            if (not isinstance(frozen_doc, dict) or str(frozen_doc.get("draw_num") or "") != dn
                    or frozen_doc.get("status") not in {"recommended", "skipped_chaotic", "off_season"}
                    or not isinstance(frozen_doc.get("matches"), list) or len(frozen_doc["matches"]) != 14):
                raise ValueError(f"传足冻结文件 {frozen.name} 期号或结构不合规，禁止重发")
            return frozen_doc
        if not batch_start <= now_bjt < deadline:
            raise ValueError("传足定稿窗口已失效且无合规冻结结果，禁止使用其他时点的报价")
    if not in_zc_golden_window(se_dt):
        doc = {
            "draw_num": dn, "sale_end_time": sale_end, "updated_at_bjt": now_bjt.isoformat(timespec="seconds"),
            "status": "off_season", "message": "非黄金季（9/15~5/10 之外），按策略休赛停更。",
            "matches": matches14, "rj9": None, "sfc14": None, "settlement": None,
        }
        _atomic_write_json(snapshots_dir / f"zc_issue_{dn}.json", doc)
        _atomic_write_json(snapshots_dir / "zc_latest.json", doc)
        return doc

    if [m["match_num"] for m in matches14] != list(range(1, 15)):
        raise ValueError(f"第 {dn} 期对阵缺失或场次编号异常")
    cutoff = now_bjt.strftime("%Y-%m-%d %H:%M:%S")
    ref_stamp = str(iss[4] or "")[:19].replace("T", " ")
    earliest = batch_start.strftime("%Y-%m-%d %H:%M:%S") if as_of is None else ""
    ref_available = bool(ref_stamp) and earliest <= ref_stamp <= cutoff
    # 加载竞彩同场 HAD 赔率索引
    jc_had_idx = {}
    if jc_onsale_json.is_file():
        for jm in (json.loads(jc_onsale_json.read_text(encoding="utf-8")).get("matches") or []):
            kh, ka = _norm_cn_team(jm.get("home_team", "")), _norm_cn_team(jm.get("away_team", ""))
            if kh and ka and jm.get("had_h") and jm.get("had_d") and jm.get("had_a"):
                if jm.get("snapshot_time_bjt") and earliest <= str(jm["snapshot_time_bjt"])[:19].replace("T", " ") <= cutoff:
                    jc_had_idx[(jm.get("match_date"), kh, ka)] = (float(jm["had_h"]), float(jm["had_d"]), float(jm["had_a"]))

    # 绑定真实场次 ID 后再读初盘与现盘，避免相同队名的其他比赛串入。
    # 同一快照可能缺少部分市场。按市场独立保留首末有效报价，与训练取数一致。
    latest, first = {}, {}
    def record_prices(fid, raw, fresh=True):
        current = _extract_1x2_from_odds_json(raw)[:3] + _extract_ah_gl_from_odds_json(raw)
        opening = _extract_1x2_open_from_odds_json(raw) + _extract_ah_gl_from_odds_json(raw, opening=True)
        for pos in (0, 3, 6):
            key = (fid, pos)
            op, quote = opening[pos:pos+3], current[pos:pos+3]
            if None not in op:
                first[key] = op
            if None not in quote:
                first.setdefault(key, quote)
                if fresh:
                    latest[key] = quote

    fixtures = []
    if main_db.is_file():
        with open_readonly_db(main_db) as mconn:
            fixtures = mconn.execute(
                "SELECT league, fixture_id, kickoff_utc, home_team, away_team FROM upcoming_fixtures "
                "WHERE kickoff_utc >= ? AND kickoff_utc < ?",
                ((se_dt - timedelta(days=1)).astimezone(timezone.utc).isoformat(),
                 (se_dt + timedelta(days=5)).astimezone(timezone.utc).isoformat()),
            ).fetchall()
            for fid, raw, stamp in mconn.execute(
                "SELECT fixture_id, odds_json, collected_at FROM odds_snapshots WHERE lower(bookmaker)='bet365' "
                "AND kickoff_utc > ? AND kickoff_utc < ? AND collected_at <= ? ORDER BY collected_at",
                (now_bjt.astimezone(timezone.utc).isoformat(),
                 (se_dt + timedelta(days=5)).astimezone(timezone.utc).isoformat(),
                 now_bjt.astimezone(timezone.utc).isoformat()),
            ):
                # 旧盘仅作初盘。显式历史回放用当时已知的最后报价，不联网。
                record_prices(str(fid), raw, as_of is not None or datetime.fromisoformat(stamp) >= batch_start)

    bind_zc_fixtures(matches14, fixtures)
    have = {(_norm_cn_team(m["home_team_all"]), _norm_cn_team(m["away_team_all"]))
            for m in matches14 if (m.get("fixture_id"), 0) in latest}
    if fetch_extra:
        extra = fetch_zc_extra_odds(matches14, already_have=have, fixtures=fixtures)
        if datetime.now(BJT) >= deadline:
            raise RuntimeError("传足补抓超过定稿时刻，禁止纳入晚盘")
        for item in extra.values():
            record_prices(item["fixture_id"], item["raw"])
        bind_zc_fixtures(matches14, fixtures)

    # 训练和推理均以胜平负和让球、大小球反推概率融合。仅外盘缺失才走体彩兜底。
    fixture_names = {str(fid): (home, away) for _, fid, _, home, away in fixtures}
    rows = []
    for m in matches14:
        fid = m.get("fixture_id")
        home, away = fixture_names.get(fid, ("", ""))
        lid = ZC_LEAGUE_ALIAS_TO_5D.get(m["match_name"])
        row = dict(main_fixture_id=fid, main_home=home, main_away=away,
                   domain="M4" if lid in FIVEDOLLAR_INTL.values() else "M1",
                   kickoff_utc=m.get("kickoff_bjt"), cutoff_utc=now_bjt)
        for prefix, markets in (("ww_", latest), ("ww_open_", first)):
            values = [v for pos in (0, 3, 6) for v in markets.get((fid, pos), (None,)*3)]
            row.update(zip((prefix+k for k in ("h","d","a","ah_line","ah_h","ah_a","total_line","total_o","total_u")), values))
        rows.append(row)
    frame = pd.DataFrame(rows)
    for col in ("kickoff_utc", "cutoff_utc"):
        frame[col] = pd.to_datetime(frame[col], utc=True)
    if main_db.is_file() and frame.main_fixture_id.notna().any():
        with open_readonly_db(main_db) as conn:
            ratings = pull_elo(conn, frame)
        frame = frame.merge(ratings, on=["main_fixture_id", "cutoff_utc"], how="left", validate="many_to_one")
    else:
        frame["club_elo_diff"] = frame["national_elo_diff"] = np.nan
    base, features, valid, ww, op, ah, elo = zc_features(frame)
    for i, m in enumerate(matches14):
        if valid[i]:
            continue
        for suffix in ("_all", ""):
            key = (m["start_time"][:10], _norm_cn_team(m["home_team"+suffix]), _norm_cn_team(m["away_team"+suffix]))
            if key in jc_had_idx:
                break
        fallback = jc_had_idx.get(key, (m["ref_h"], m["ref_d"], m["ref_a"]) if ref_available else (None,)*3)
        base[i] = devig_1x2_power(np.array([fallback], dtype=float))[0]
    calibrated = zc_calibrate(base, features, zc_bundle)
    probs14, match_views = [], []
    for i, m in enumerate(matches14):
        prob = tuple(calibrated[i]) if np.isfinite(calibrated[i]).all() else None
        probs14.append(prob)
        flags = compute_zc_red_flags(prob, tot_line=frame.ww_total_line.iloc[i], elo_diff=elo[i],
                                     p_ww=ww[i], p_ww_open=op[i], p_ahgl=ah[i]) if prob else []
        match_views.append({**m, "probs": [round(x, 4) for x in prob] if prob else None,
                            "red_flags": flags, "result": "", "full_score": ""})

    # 优先读取冻结包内 rule，使推理预算与训练 OOF 门槛成对绑定（缺失时默认 1296 / 4 / 6144）。
    zc_rule = zc_bundle.get("rule") or {}
    rj9_budget = int(zc_rule.get("rj9_budget", 1296))
    rj9_max_slips = int(zc_rule.get("rj9_max_slips", 4))
    sfc14_budget = int(zc_rule.get("sfc14_budget", 6144))
    rj9 = solve_rj9_multi_rects(probs14, budget_yuan=rj9_budget, max_slips=rj9_max_slips)
    sfc14 = solve_sfc14_rect1(probs14, budget_yuan=sfc14_budget)
    r9_thr = float(zc_bundle.get("rj9_top50_threshold", 0.34))
    r14_thr = float(zc_bundle.get("sfc14_top50_threshold", 0.035))
    # 门槛与训练时的组票算法成对使用，冻结单票包只按单票打分，实际组票预算不变。
    gate9 = rj9["p_pred"] if rj9 else None
    if rj9 and "hist_rj9_h0" in zc_bundle:
        gate9 = solve_rj9_rect1(probs14, rj9_budget)["h0"]
    r9_pass = gate9 is not None and gate9 >= r9_thr
    r14_pass = bool(sfc14 and sfc14["p_pred"] >= r14_thr)

    # 轮空单场参考功能暂未完善，当前关闭输出；旧期历史快照不回写。
    ref_selections = None

    doc = {
        "draw_num": dn,
        "sale_begin_time": sale_begin,
        "sale_end_time": sale_end,
        "estimate_draw_time": est_draw,
        "updated_at_bjt": now_bjt.isoformat(timespec="seconds"),
        "status": "recommended" if (r9_pass or r14_pass) else "skipped_chaotic",
        "rj9_reason": "issued" if r9_pass else "below_threshold" if rj9 else "missing_data",
        "sfc14_reason": "issued" if r14_pass else "below_threshold" if sfc14 else "missing_data",
        "rj9_recommended": r9_pass,
        "sfc14_recommended": r14_pass,
        "reference_strategy": None,
        "rj9_threshold": round(r9_thr, 4),
        "sfc14_threshold": round(r14_thr, 5),
        "matches": match_views,
        "rj9": rj9 if r9_pass else None,
        "sfc14": sfc14 if r14_pass else None,
        "ref_selections": ref_selections,
        "settlement": None,
    }
    _atomic_write_json(snapshots_dir / "audit" / f"zc_{dn}.json", {
        "as_of": now_bjt.isoformat(), "hashes": {zc_bundle_path.name: sha256_file(zc_bundle_path)},
        "quotes": json.loads(frame.to_json(orient="records", date_format="iso", double_precision=15)),
        "features": np.where(np.isfinite(features), features, None).tolist(),
        "base": np.where(np.isfinite(base), base, None).tolist(), "probs": probs14,
        "gate9": gate9, "threshold9": r9_thr, "threshold14": r14_thr, "decision": doc,
    })
    _atomic_write_json(snapshots_dir / f"zc_issue_{dn}.json", doc)
    _atomic_write_json(snapshots_dir / "zc_latest.json", doc)
    print(f"[addons-zc] 第 {dn} 期计算完成：status={doc['status']} (任9={r9_pass}, 任14={r14_pass})", flush=True)
    return doc


def update_zc_score(match: dict, fixture: dict) -> None:
    """只接受已绑定场次的常规完赛比分。延期、腰斩、加时和点球均等官方判定。"""
    if str(fixture.get("id")) != str(match["fixture_id"]):
        return
    status = str(fixture.get("status") or "").lower()
    match["match_status"] = status
    if status not in {"finished", "ft", "complete", "completed"}:
        return
    goals = fixture.get("goals") or {}
    h, a = goals.get("home"), goals.get("away")
    if not all(str(v).isdigit() for v in (h, a)):
        return
    h, a = int(h), int(a)
    match["full_score"] = f"{h}:{a}"
    match["result"] = "3" if h > a else "0" if h < a else "1"


def settle_addons(
    *,
    main_db: Path = DEFAULT_MAIN_DB,
    lottery_db: Path = DEFAULT_LOTTERY_DB,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    lookback_days: int = 7,
    check_zc: bool = False,
) -> dict[str, int]:
    """动态结算近 7 天竞彩 2 串 1、ww 胜/双平与近 5 期传统足彩（含赛果对错 + 官方奖金）。"""
    # 传足独立补查绝不重算其他产品，避免空比分表把已结算组合退回待定。
    scores_map: dict[str, tuple[int, int]] = {}
    if main_db.is_file():
        with open_readonly_db(main_db) as mconn:
            for fid, hg, ag, status in mconn.execute(
                "SELECT fixture_id, home_goals, away_goals, status FROM fixtures "
                "WHERE home_goals IS NOT NULL AND away_goals IS NOT NULL"
            ).fetchall():
                if str(status or "").lower() in ("finished", "ft", "complete", "completed", ""):
                    scores_map[str(normalize_fixture_id(fid))] = (int(hg), int(ag))

    if check_zc:
        return {"updated_zc": settle_zc(lottery_db, snapshots_dir, check_zc=True, scores=scores_map)}

    updated_ww = updated_jc = 0
    cutoff_day = (datetime.now(BJT).date() - timedelta(days=lookback_days)).isoformat()

    # 1) 结算 ww 胜负 / 双平
    for path in sorted(snapshots_dir.glob("ww_win_dd_*.json")):
        if path.stem.removeprefix("ww_win_dd_") < cutoff_day:
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        changed = False
        for p in doc.get("picks") or []:
            sc = scores_map.get(str(p.get("match_id") or ""))
            if sc is None:
                continue
            gd = sc[0] - sc[1]
            opt = p.get("option")
            won = (
                (opt == "win_home" and gd > 0)
                or (opt == "win_away" and gd < 0)
                or (opt == "dd_home" and gd in (0, 1))
                or (opt == "dd_away" and gd in (0, -1))
            )
            new_res = "won" if won else "lost"
            new_pnl = round(float(p["display_odds"]) - 1.0, 3) if won else -1.0
            score_txt = f"{sc[0]}:{sc[1]}"
            if p.get("result") != new_res or p.get("full_score") != score_txt:
                p["result"] = new_res
                p["pnl_u"] = new_pnl
                p["full_score"] = score_txt
                changed = True
        if changed:
            _atomic_write_json(path, doc)
            updated_ww += 1

    # 2) 结算竞彩 2 串 1
    for path in sorted(snapshots_dir.glob("jc_parlay_*.json")):
        if path.stem.removeprefix("jc_parlay_") < cutoff_day:
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        changed = False
        for pr in doc.get("parlays") or []:
            leg_results = []
            for leg in pr.get("legs") or []:
                sc = scores_map.get(str(leg.get("match_id") or ""))
                if sc is None:
                    leg_results.append("pending")
                    continue
                gd = sc[0] - sc[1]
                opt = leg.get("option")
                gl = int(leg.get("goal_line") or 0)
                won = (
                    (opt == "had_h" and gd > 0)
                    or (opt == "had_a" and gd < 0)
                    or (opt == "hhad_h" and (gd + gl) > 0)
                    or (opt == "hhad_a" and (gd + gl) < 0)
                    or (opt == "double_draw" and (gd == 0 or (gd + gl) == 0))
                )
                lr = "won" if won else "lost"
                leg_results.append(lr)
                score_txt = f"{sc[0]}:{sc[1]}"
                if leg.get("result") != lr or leg.get("full_score") != score_txt:
                    leg["result"] = lr
                    leg["full_score"] = score_txt
                    changed = True
            if "lost" in leg_results:
                res_all, pnl = "lost", -1.0
            elif leg_results and all(x == "won" for x in leg_results):
                res_all, pnl = "won", round(float(pr["combined_odds"]) - 1.0, 3)
            else:
                res_all, pnl = "pending", None
            if pr.get("result") != res_all or pr.get("pnl_u") != pnl:
                pr["result"] = res_all
                pr["pnl_u"] = pnl
                changed = True
        if changed:
            _atomic_write_json(path, doc)
            updated_jc += 1

    return {"updated_ww": updated_ww, "updated_jc": updated_jc, "updated_zc": settle_zc(lottery_db, snapshots_dir, scores=scores_map)}


def _refresh_zc_match(match, now, client, fetched, shared_ids, scores):
    """先复用主库终场比分，传足独有场次按 ID 补查，跨期共用同一份响应。"""
    fid = str(match.get("fixture_id") or "")
    if fid in scores:
        home, away = scores[fid]
        update_zc_score(match, {"id": fid, "status": "finished", "goals": {"home": home, "away": away}})
        return
    if not client or not zc_score_due(match, now):
        return
    match["checked_at_bjt"] = now.isoformat(timespec="seconds")
    if fid in shared_ids and match.get("kickoff_bjt"):
        return
    if fid not in fetched:
        fetched[fid] = client.get(f"/fixtures/{fid}").get("data") or {}
    fixture = fetched[fid]
    if str(fixture.get("id")) != fid:
        return
    # 旧期只补过 ID 时先核对比赛日。错过常规回查窗口的完赛场次同时补比分。
    if not match.get("kickoff_bjt") and fixture.get("kickoff_utc"):
        kickoff = datetime.fromisoformat(fixture["kickoff_utc"].replace("Z", "+00:00")).astimezone(BJT)
        if match.get("start_time") and match["start_time"][:10] != kickoff.date().isoformat():
            return
        match["kickoff_bjt"] = kickoff.isoformat()
    if match.get("kickoff_bjt"):
        kickoff = datetime.fromisoformat(match["kickoff_bjt"])
        if now >= kickoff + timedelta(minutes=SCORE_MINUTES[0]):
            update_zc_score(match, fixture)


def settle_zc(lottery_db: Path, snapshots_dir: Path, *, check_zc: bool = False,
              scores: dict[str, tuple[int, int]] | None = None) -> int:
    """两步动态结算传统足彩（单场 3/1/0 赛果 + 官方开奖奖金）。"""
    updated_zc = 0
    scores = scores or {}
    shared_ids = set(os.getenv("CLOUD_SHARED_IDS", "").split(","))
    # 同一轮跨期复用单场查询，五大已排程场次由主库同步提供比分。
    fetched = {}
    now = datetime.now(BJT)
    client = None
    if check_zc:
        load_keys()
        client = Client(os.getenv("FIVEDOLLAR_API_KEY"), min_interval=fivedollar_min_interval())
    if lottery_db.is_file():
        with open_readonly_db(lottery_db) as lconn:
            zc_paths = sorted(snapshots_dir.glob("zc_issue_*.json"))[-5:]
            for path in zc_paths:
                doc = json.loads(path.read_text(encoding="utf-8"))
                dn = str(doc.get("draw_num") or "")
                if not dn:
                    continue
                iss_row = lconn.execute(
                    "SELECT draw_result, sfc_first_amount, sfc_second_amount, rj9_amount "
                    "FROM zc_issues WHERE draw_num=?",
                    (dn,),
                ).fetchone()
                m_rows = {
                    int(r[0]): (str(r[1] or ""), str(r[2] or ""))
                    for r in lconn.execute(
                        "SELECT match_num, result, full_score FROM zc_issue_matches WHERE draw_num=?",
                        (dn,),
                    ).fetchall()
                }
                matches = doc.get("matches") or []
                if len(matches) != 14 or doc.get("status") == "off_season":
                    continue
                # 先用独立的比赛源补齐单场；官方逐场结果具有最终优先权。
                previous = json.dumps([matches, doc.get("settlement")], sort_keys=True)
                official = all(m_rows.get(i, ("", ""))[0] in (*ZC_OPTS, "*") for i in range(1, 15))
                if not m_rows and not any(str(m.get("fixture_id")) in scores or
                                          (check_zc and zc_score_due(m, now)) for m in matches):
                    continue
                res14: list[str] = []
                for mv in doc.get("matches") or []:
                    mn = int(mv["match_num"])
                    r_val, sc_val = m_rows.get(mn, ("", ""))
                    if r_val in (*ZC_OPTS, "*"):
                        mv["result"] = r_val
                        mv["full_score"] = sc_val
                    else:
                        try:
                            _refresh_zc_match(mv, now, client, fetched, shared_ids, scores)
                        except Exception as exc:
                            print(f"[zc-score] {dn} 第 {mn} 场待补查：{type(exc).__name__}", flush=True)
                    res14.append(str(mv.get("result") or ""))
                f_amt = iss_row[1] if iss_row else None
                s_amt = iss_row[2] if iss_row else None
                r9_amt = iss_row[3] if iss_row else None
                doc["settlement"] = evaluate_zc_hits(
                    res14, doc.get("rj9"), doc.get("sfc14"),
                    rj9_amount=r9_amt, sfc_first_amount=f_amt, sfc_second_amount=s_amt,
                )
                st = doc["settlement"]
                st["official"] = official
                if not official and st["all_finished"] and doc.get("status") == "recommended":
                    st.update(prize_tier_label="待官方开奖", rj9_payout_yuan=None, sfc_payout_yuan=None, rj9_prize_yuan=None, sfc_first_prize_yuan=None, sfc_second_prize_yuan=None)
                if previous != json.dumps([matches, st], sort_keys=True):
                    doc["score_updated_at_bjt"] = now.isoformat(timespec="seconds")
                    _atomic_write_json(path, doc)
                    updated_zc += 1

    return updated_zc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="首波三模块生产训练、推理与结算入口")
    ap.add_argument("--refresh-inputs", action="store_true", help="月训重建五大缓存并检查源表水位")
    ap.add_argument("--train-all", action="store_true", help="在本机全量重训 3 套新增冻结模型包并写入 active.json")
    ap.add_argument("--train-zc-only", action="store_true", help="仅在本机重训传足冻结包并刷新 active.json 的 addons.zc_leadgen 节点")
    ap.add_argument("--early-date", type=date.fromisoformat, help="为指定销售日执行 19:00 早盘竞彩 2 串 1 与 ww 胜/双平推理")
    ap.add_argument("--early-lane", choices=("all", "ww", "jc"), default="all", help="早盘扩展执行范围（默认 all；可独立运行 ww 或 jc 防跨线连坐）")
    ap.add_argument("--zc-issue", type=str, nargs="?", const="AUTO", help="为指定或最新在售传足期次执行任 9 / 任 14 计算")
    ap.add_argument("--no-extra-fetch", action="store_true", help="传足推理时不外网补抓非五大 5Dollar 赔率")
    ap.add_argument("--zc-scores", action="store_true", help="按实际开球时间补查传足单场完赛比分")
    ap.add_argument("--settle", action="store_true", help="动态结算近期竞彩 2 串 1、ww 胜/双平与传足赛果奖金")
    args = ap.parse_args(argv)

    if args.train_all:
        res = train_all_addon_bundles(refresh_inputs=args.refresh_inputs)
        print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    elif args.train_zc_only:
        res = train_zc_addon_bundle(refresh_inputs=args.refresh_inputs)
        print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    if args.early_date:
        lane_map = {"all": ("ww_win_dd", "jc_big5_2x1"), "ww": ("ww_win_dd",), "jc": ("jc_big5_2x1",)}
        run_early_addons(args.early_date, lanes=lane_map[args.early_lane])
    if args.zc_issue is not None:
        dn = None if args.zc_issue == "AUTO" else args.zc_issue
        run_zc_issue(dn, fetch_extra=not args.no_extra_fetch)
    if args.settle or args.zc_scores:
        s = settle_addons(check_zc=args.zc_scores)
        print(f"[addons-settle] {s}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
