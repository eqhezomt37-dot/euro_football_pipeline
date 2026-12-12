"""EXP-JC-V33-TTG：五大联赛主任总进球数(0~7+球) 19:00 真早盘零泄漏摸底评估。

严格隔离只读主库与体彩隔离库，验证：
1. 主任 TTG 19:00 早盘覆盖率与真实返还率分布；
2. 三组概率引擎（M0 主任去水 / M1 外盘大小球精确泊松 / M2-M3 36 窗月度因果残差）8 档 LogLoss 与 Brier；
3. 三大实盘玩法（单关单选 / 单关复选 2 球等额回款 Dutching / 总进球 2 串 1 cap=1）在 Dev(23/24-25/26) 与 盲测 26/27 的完整账本。
"""
from __future__ import annotations

import os
for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"

from pathlib import Path
import sqlite3
import time

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import gammaln, softmax

ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = Path(__file__).resolve().parent
BASE_CACHE = ROOT / "research" / "experiments" / "EXP-JC-V33-BIG5" / "big5_jc_base_cache.parquet"
LOTTERY_DB = ROOT / "data" / "jingcai_lottery.sqlite3"
REPORT_PATH = EXP_DIR / "JC_V33_ttg_report.md"

DEV_SEASONS = ("23/24", "24/25", "25/26")
REF_SEASON = "26/27"
DECAY = 0.991
MATURITY_MIN = 150
TTG_COLS = [f"s{k}" for k in range(8)]

# 8 档总进球结构基底（0, 1, 2, 3, 4, 5, 6, 7+）
K_VEC = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.5], dtype=float)
MEAN_BASIS = (K_VEC - 2.75) / 2.0
DISP_BASIS = ((K_VEC - 2.75) ** 2 - 3.0) / 5.0
ZERO_BASIS = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
LOG_FACT = gammaln(np.arange(7, dtype=float) + 1.0)


def poisson_ttg_probs(lam: float) -> np.ndarray:
    """给定总进球均值 lam > 0，返回 0,1,2,3,4,5,6,7+ 精确泊松概率向量。"""
    lam = float(np.clip(lam, 0.25, 8.0))
    ks = np.arange(7, dtype=float)
    p06 = np.exp(-lam + ks * np.log(lam) - LOG_FACT)
    p7 = max(1e-9, 1.0 - float(p06.sum()))
    out = np.empty(8, dtype=float)
    out[:7] = p06
    out[7] = p7
    return out / out.sum()


def _asian_over_expected_win_prob(lam: float, line: float) -> float:
    """给定总进球泊松均值 lam 与亚盘大小球盘口 line（含 0.25/0.75/0.5/整数），返回 Over 等效无水胜率。"""
    p = poisson_ttg_probs(lam)
    # 用精确泊松分布算到 20 球，避免 7+ 截断误差
    ks = np.arange(21, dtype=float)
    pk = np.exp(-lam + ks * np.log(lam) - gammaln(ks + 1.0))
    pk = pk / pk.sum()

    frac = round((line * 4) % 4)
    if frac == 0:  # 整数盘如 2.0, 3.0
        n = int(round(line))
        p_win = float(pk[ks > n].sum())
        p_push = float(pk[ks == n].sum())
        return p_win / max(1.0 - p_push, 1e-9)
    if frac == 2:  # 半球盘如 2.5, 3.5
        n = int(np.floor(line))
        return float(pk[ks > n].sum())
    # 0.25 或 0.75 盘：拆成两个半盘的等权预期回款（无水公平概率 p_fair 满足 E[pnl]=0）
    l1 = line - 0.25
    l2 = line + 0.25
    # 对单盘 l，在公平港水 h_fair = (1-q)/q 下，实际更直接：算 E[unit_win_over] / (E[unit_win_over] + E[unit_loss_over])
    def _half_win_loss(lv: float) -> tuple[float, float]:
        if round((lv * 4) % 4) == 0:
            n = int(round(lv))
            return float(pk[ks > n].sum()), float(pk[ks < n].sum())
        n = int(np.floor(lv))
        return float(pk[ks > n].sum()), float(pk[ks <= n].sum())

    w1, ls1 = _half_win_loss(l1)
    w2, ls2 = _half_win_loss(l2)
    w = 0.5 * (w1 + w2)
    ls = 0.5 * (ls1 + ls2)
    return w / max(w + ls, 1e-9)


def solve_lambda_from_gl(line: float, hk_over: float, hk_under: float | None = None) -> float:
    """由外盘 19:00 大小球盘口与港水反解无参数泊松总进球均值 lam。"""
    if not (np.isfinite(line) and np.isfinite(hk_over) and hk_over > 0.1):
        return 2.70
    if hk_under is not None and np.isfinite(hk_under) and hk_under > 0.1:
        # 双向去水公平概率
        imp_o = 1.0 / (1.0 + hk_over)
        imp_u = 1.0 / (1.0 + hk_under)
        target_p = imp_o / (imp_o + imp_u)
    else:
        # 仅有单边 Over 港水时，按常规 5% 抽水近似去水（1 + hk_over + 0.05）
        imp_o = 1.0 / (1.0 + hk_over)
        target_p = float(np.clip(imp_o / 1.05, 0.10, 0.90))

    target_p = float(np.clip(target_p, 0.05, 0.95))
    try:
        return float(brentq(lambda x: _asian_over_expected_win_prob(x, line) - target_p, 0.35, 7.5, xtol=1e-4))
    except ValueError:
        return float(np.clip(line, 1.5, 4.5))


def dutching_pair_odds(o1: float, o2: float) -> float:
    """复选两项等额回款（Dutching）等效赔率：1 / (1/o1 + 1/o2)。"""
    if not (o1 > 1.0 and o2 > 1.0):
        return 0.0
    return 1.0 / (1.0 / o1 + 1.0 / o2)


def _norm_season(s: str) -> str:
    s = str(s).strip()
    if len(s) == 7 and "-" in s:
        return f"{s[2:4]}/{s[5:7]}"
    return s


def load_aligned_ttg_dataset() -> pd.DataFrame:
    """严格只读加载五大 19:00 早盘缓存并对齐隔离库 jc_ttg_history（<= cutoff_1900_bjt）。"""
    base = pd.read_parquet(BASE_CACHE)
    base["match_id"] = base["match_id"].astype(np.int64)
    base["season_short"] = base["season"].map(_norm_season)

    # 将 cutoff_1900_utc 转为 BJT 字符串 YYYY-MM-DD HH:MM:SS 用于零泄漏截断
    c_utc = pd.to_datetime(base["cutoff_1900_utc"], utc=True, errors="coerce")
    base["cutoff_1900_bjt"] = c_utc.dt.tz_convert("Asia/Shanghai").dt.strftime("%Y-%m-%d %H:%M:%S")
    base["sales_date"] = c_utc.dt.tz_convert("Asia/Shanghai").dt.strftime("%Y-%m-%d")
    base["kickoff_ts"] = pd.to_datetime(base["kickoff_utc"], utc=True, errors="coerce")
    base["ym"] = base["kickoff_ts"].dt.strftime("%Y-%m")

    conn = sqlite3.connect(f"file:{LOTTERY_DB.as_posix()}?mode=ro", uri=True)
    try:
        bridge = pd.read_sql_query(
            """
            SELECT CAST(b.source_key AS INTEGER) AS jc_match_id,
                   CAST(b.main_fixture_id AS INTEGER) AS match_id,
                   m.home_goals AS jc_hg,
                   m.away_goals AS jc_ag,
                   m.match_date AS jc_match_date,
                   m.league_abbr AS jc_league
            FROM lottery_fixture_bridge b
            JOIN jc_matches m ON m.match_id = CAST(b.source_key AS INTEGER)
            WHERE b.source_type = 'jc' AND b.score_verified = 1
            """,
            conn,
        )
        ttg = pd.read_sql_query(
            """
            SELECT match_id AS jc_match_id, update_time_bjt, seq_idx,
                   s0, s1, s2, s3, s4, s5, s6, s7
            FROM jc_ttg_history
            ORDER BY match_id, update_time_bjt, seq_idx
            """,
            conn,
        )
    finally:
        conn.close()

    bridge["match_id"] = bridge["match_id"].astype(np.int64)
    bridge = bridge.drop_duplicates("match_id")

    df = base.merge(bridge, on="match_id", how="inner")

    # 严格截断：每场只取 update_time_bjt <= cutoff_1900_bjt 的最后一条完整 8 项报价
    ttg_valid = ttg.dropna(subset=TTG_COLS).copy()
    for c in TTG_COLS:
        ttg_valid = ttg_valid[ttg_valid[c] > 1.0]

    sub_cut = df[["jc_match_id", "cutoff_1900_bjt"]].dropna()
    merged_t = ttg_valid.merge(sub_cut, on="jc_match_id", how="inner")
    merged_t = merged_t[merged_t["update_time_bjt"] <= merged_t["cutoff_1900_bjt"]]
    early_ttg = (
        merged_t.sort_values(["jc_match_id", "update_time_bjt", "seq_idx"])
        .groupby("jc_match_id", as_index=False)
        .last()
    )

    df = df.merge(early_ttg[["jc_match_id", "update_time_bjt"] + TTG_COLS], on="jc_match_id", how="inner")
    # 真实 90 分钟总进球（严格使用已校验 90 分钟比分）
    hg = df["jc_hg"].fillna(df.get("home_goals"))
    ag = df["jc_ag"].fillna(df.get("away_goals"))
    df = df[hg.notna() & ag.notna()].copy()
    df["total_goals"] = (hg.loc[df.index].astype(int) + ag.loc[df.index].astype(int)).astype(int)
    df["y_ttg"] = np.minimum(df["total_goals"].values, 7).astype(int)

    # 计算主任返还率与去水概率
    odds_arr = df[TTG_COLS].to_numpy(dtype=float)
    inv_sum = (1.0 / odds_arr).sum(axis=1)
    df["jc_ttg_return"] = 1.0 / inv_sum
    p_jc = (1.0 / odds_arr) / inv_sum[:, None]
    for k in range(8):
        df[f"p_jc_{k}"] = p_jc[:, k]

    # 计算外盘 19:00 大小球精确泊松先验
    gl_line = df["gl_line"].to_numpy(dtype=float) if "gl_line" in df.columns else np.full(len(df), 2.75)
    gl_hk = df["gl_hk_odds"].to_numpy(dtype=float) if "gl_hk_odds" in df.columns else np.full(len(df), 0.90)
    gl_opp = df["gl_opp_hk_odds"].to_numpy(dtype=float) if "gl_opp_hk_odds" in df.columns else np.full(len(df), np.nan)
    lams = np.array([solve_lambda_from_gl(gl_line[i], gl_hk[i], gl_opp[i]) for i in range(len(df))], dtype=float)
    df["ww_lam"] = lams
    p_ww = np.vstack([poisson_ttg_probs(l) for l in lams])
    for k in range(8):
        df[f"p_ww_{k}"] = p_ww[:, k]

    # 派生无方向总进球特征
    df["abs_ah_line"] = np.abs(df["line"].astype(float)) if "line" in df.columns else 0.0
    df["abs_1x2_gap"] = np.abs(df["imp_1x2_gap"].astype(float)) if "imp_1x2_gap" in df.columns else 0.0
    df["abs_elo_diff"] = np.abs(df["elo_diff_dir"].astype(float)) if "elo_diff_dir" in df.columns else 0.0
    # 外盘泊松与主任的预期总球差（核心定价错配信号！）
    jc_exp_g = (p_jc * K_VEC[None, :]).sum(axis=1)
    ww_exp_g = (p_ww * K_VEC[None, :]).sum(axis=1)
    df["ww_minus_jc_exp_g"] = ww_exp_g - jc_exp_g
    df["ww_minus_jc_p0"] = p_ww[:, 0] - p_jc[:, 0]
    df["ww_minus_jc_p23"] = (p_ww[:, 2] + p_ww[:, 3]) - (p_jc[:, 2] + p_jc[:, 3])

    return df.sort_values(["kickoff_ts", "match_id"]).reset_index(drop=True)


def fit_lowrank_ttg_residual(
    X_tr: np.ndarray,
    log_p_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    l2: float,
) -> np.ndarray:
    """8 档总进球低秩结构残差模型（截距 8 + MEAN/DISP/ZERO 3 基底 × p 维特征）。"""
    n, p = X_tr.shape
    w_norm = w_tr / max(float(w_tr.sum()), 1e-9)

    def obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        b = theta[:8]
        W = theta[8:].reshape(3, p)
        s = X_tr @ W.T  # (n, 3)
        logits = (
            log_p_tr
            + b[None, :]
            + s[:, 0:1] * MEAN_BASIS[None, :]
            + s[:, 1:2] * DISP_BASIS[None, :]
            + s[:, 2:3] * ZERO_BASIS[None, :]
        )
        probs = softmax(logits, axis=1)
        p_y = np.clip(probs[np.arange(n), y_tr], 1e-12, 1.0)
        nll = -float(np.sum(w_norm * np.log(p_y)))
        reg = 0.5 * (l2 / n) * float(np.sum(W * W) + 0.25 * np.sum(b * b))

        diff = probs.copy()
        diff[np.arange(n), y_tr] -= 1.0
        diff *= w_norm[:, None]

        g_b = diff.sum(axis=0) + (l2 / n) * 0.25 * b
        g_s0 = diff @ MEAN_BASIS
        g_s1 = diff @ DISP_BASIS
        g_s2 = diff @ ZERO_BASIS
        g_W = np.vstack([g_s0 @ X_tr, g_s1 @ X_tr, g_s2 @ X_tr]) + (l2 / n) * W
        return nll + reg, np.concatenate([g_b, g_W.ravel()])

    res = minimize(obj_and_grad, np.zeros(8 + 3 * p), jac=True, method="L-BFGS-B", options={"maxiter": 120})
    return res.x


def predict_lowrank_ttg(theta: np.ndarray, X: np.ndarray, log_p: np.ndarray) -> np.ndarray:
    p = X.shape[1]
    b = theta[:8]
    W = theta[8:].reshape(3, p)
    s = X @ W.T
    logits = (
        log_p
        + b[None, :]
        + s[:, 0:1] * MEAN_BASIS[None, :]
        + s[:, 1:2] * DISP_BASIS[None, :]
        + s[:, 2:3] * ZERO_BASIS[None, :]
    )
    return softmax(logits, axis=1)


def run_rolling_oof(df: pd.DataFrame, prior_prefix: str, feat_cols: list[str], l2: float) -> np.ndarray:
    """严格按自然月因果滚动 36 窗生成 OOF 8 档概率（训练仅用 < month 完赛样本）。"""
    n = len(df)
    p_prior = df[[f"{prior_prefix}_{k}" for k in range(8)]].to_numpy(dtype=float)
    log_p = np.log(np.clip(p_prior, 1e-9, 1.0))
    y = df["y_ttg"].to_numpy(dtype=int)
    X_raw = df[feat_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    dates = (df["kickoff_ts"].astype("int64") // 10**9).to_numpy(dtype=float)
    yms = df["ym"].to_numpy()

    oof = p_prior.copy()
    uniq_yms = sorted(df.loc[df["season_short"].isin((*DEV_SEASONS, REF_SEASON)), "ym"].unique())
    for ym in uniq_yms:
        te_mask = yms == ym
        if not te_mask.any():
            continue
        te_min_ts = dates[te_mask].min()
        tr_mask = dates < te_min_ts
        if int(tr_mask.sum()) < MATURITY_MIN:
            continue

        # 仅在训练集上统计均值/标准差与填补中位数（零泄漏）
        X_tr = X_raw[tr_mask].copy()
        X_te = X_raw[te_mask].copy()
        med = np.nanmedian(X_tr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        inds_tr = np.where(~np.isfinite(X_tr))
        X_tr[inds_tr] = np.take(med, inds_tr[1])
        inds_te = np.where(~np.isfinite(X_te))
        X_te[inds_te] = np.take(med, inds_te[1])

        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0)
        sd = np.where(sd > 1e-6, sd, 1.0)
        X_tr = np.clip((X_tr - mu) / sd, -4.0, 4.0)
        X_te = np.clip((X_te - mu) / sd, -4.0, 4.0)

        # 时间指数衰减权重（按天数）
        age_days = (te_min_ts - dates[tr_mask]) / 86400.0
        w_tr = np.power(DECAY, np.maximum(age_days, 0.0))

        theta = fit_lowrank_ttg_residual(X_tr, log_p[tr_mask], y[tr_mask], w_tr, l2=l2)
        oof[te_mask] = predict_lowrank_ttg(theta, X_te, log_p[te_mask])
    return oof


def prob_metrics(probs: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    p_y = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    ll = float(-np.mean(np.log(p_y)))
    oh = np.zeros_like(probs)
    oh[np.arange(len(y)), y] = 1.0
    brier = float(np.mean(np.sum((probs - oh) ** 2, axis=1)))
    return ll, brier


def summarize_bets(bets: pd.DataFrame, n_weeks: float) -> dict:
    if len(bets) == 0:
        return {"n": 0, "pw": 0.0, "hit": 0.0, "odds": 0.0, "pnl": 0.0, "roi": 0.0, "dd": 0.0, "ls": 0}
    pnl = bets["pnl"].to_numpy(dtype=float)
    cum = np.cumsum(pnl)
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    dd = float(np.max(peak - cum))
    # 最长连黑
    ls = cur = 0
    for h in bets["hit"].to_numpy(dtype=int):
        if h == 0:
            cur += 1
            ls = max(ls, cur)
        else:
            cur = 0
    return {
        "n": int(len(bets)),
        "pw": len(bets) / max(n_weeks, 1.0),
        "hit": float(bets["hit"].mean()),
        "odds": float(bets["odds"].mean()),
        "pnl": float(pnl.sum()),
        "roi": float(pnl.sum() / len(bets)),
        "dd": dd,
        "ls": int(ls),
    }


def eval_single_1(df: pd.DataFrame, probs: np.ndarray, ev_thr: float, min_odds: float = 1.0, max_odds: float = 99.0) -> pd.DataFrame:
    odds = df[TTG_COLS].to_numpy(dtype=float)
    y = df["y_ttg"].to_numpy(dtype=int)
    rows = []
    for i in range(len(df)):
        best_ev = -999.0
        best_k = -1
        for k in range(8):
            o = odds[i, k]
            if not (min_odds <= o <= max_odds):
                continue
            ev = probs[i, k] * o - 1.0
            if ev > best_ev:
                best_ev = ev
                best_k = k
        if best_k >= 0 and best_ev >= ev_thr:
            hit = int(y[i] == best_k)
            o = odds[i, best_k]
            rows.append({
                "sales_date": df["sales_date"].iloc[i],
                "season": df["season_short"].iloc[i],
                "k": best_k,
                "odds": o,
                "p": probs[i, best_k],
                "ev": best_ev,
                "hit": hit,
                "pnl": (o - 1.0) if hit else -1.0,
            })
    return pd.DataFrame(rows)


def eval_single_2_dutch(
    df: pd.DataFrame,
    probs: np.ndarray,
    ev_thr: float,
    adjacent_only: bool = True,
    min_odds: float = 1.50,
) -> pd.DataFrame:
    odds = df[TTG_COLS].to_numpy(dtype=float)
    y = df["y_ttg"].to_numpy(dtype=int)
    pairs = [(k, k + 1) for k in range(7)] if adjacent_only else [(a, b) for a in range(8) for b in range(a + 1, 8)]
    rows = []
    for i in range(len(df)):
        best_ev = -999.0
        best_pair = None
        best_o = 0.0
        best_p = 0.0
        for a, b in pairs:
            o_eff = dutching_pair_odds(odds[i, a], odds[i, b])
            if o_eff < min_odds:
                continue
            p_eff = probs[i, a] + probs[i, b]
            ev = p_eff * o_eff - 1.0
            if ev > best_ev:
                best_ev = ev
                best_pair = (a, b)
                best_o = o_eff
                best_p = p_eff
        if best_pair is not None and best_ev >= ev_thr:
            hit = int(y[i] in best_pair)
            rows.append({
                "sales_date": df["sales_date"].iloc[i],
                "season": df["season_short"].iloc[i],
                "pair": f"{best_pair[0]}/{best_pair[1]}",
                "odds": best_o,
                "p": best_p,
                "ev": best_ev,
                "hit": hit,
                "pnl": (best_o - 1.0) if hit else -1.0,
            })
    return pd.DataFrame(rows)


def eval_parlay_2x1(
    df: pd.DataFrame,
    probs: np.ndarray,
    ev_thr: float,
    mode: str = "single1",
    min_leg_odds: float = 2.50,
    max_leg_odds: float = 6.50,
) -> pd.DataFrame:
    """同销售日总进球 2 串 1（严守 cap=1 零复场，按 EV 降序贪心两两配对）。"""
    if mode == "single1":
        legs = eval_single_1(df, probs, ev_thr=-0.10, min_odds=min_leg_odds, max_odds=max_leg_odds)
    else:
        legs = eval_single_2_dutch(df, probs, ev_thr=-0.10, adjacent_only=True, min_odds=1.55)
    if len(legs) == 0:
        return pd.DataFrame()
    tickets = []
    for sdate, grp in legs.groupby("sales_date", sort=True):
        if len(grp) < 2:
            continue
        g = grp.sort_values("ev", ascending=False).reset_index(drop=True)
        used = set()
        for i in range(len(g)):
            if i in used:
                continue
            for j in range(i + 1, len(g)):
                if j in used:
                    continue
                p_tot = float(g.loc[i, "p"] * g.loc[j, "p"])
                o_tot = float(g.loc[i, "odds"] * g.loc[j, "odds"])
                ev_tot = p_tot * o_tot - 1.0
                if ev_tot >= ev_thr:
                    hit = int(g.loc[i, "hit"] == 1 and g.loc[j, "hit"] == 1)
                    tickets.append({
                        "sales_date": sdate,
                        "season": g.loc[i, "season"],
                        "odds": o_tot,
                        "p": p_tot,
                        "ev": ev_tot,
                        "hit": hit,
                        "pnl": (o_tot - 1.0) if hit else -1.0,
                    })
                    used.add(i)
                    used.add(j)
                    break
    return pd.DataFrame(tickets)


def main() -> None:
    t0 = time.monotonic()
    df = load_aligned_ttg_dataset()
    if "team_played_min" in df.columns:
        r5_idx = (pd.to_numeric(df["team_played_min"], errors="coerce") + 1 >= 5).to_numpy()
    elif "season_round" in df.columns:
        r5_idx = (pd.to_numeric(df["season_round"], errors="coerce") >= 5).to_numpy()
    else:
        r5_idx = np.ones(len(df), dtype=bool)
    r5 = df.loc[r5_idx].copy().reset_index(drop=True)

    dev_mask = r5["season_short"].isin(DEV_SEASONS).to_numpy()
    ref_mask = (r5["season_short"] == REF_SEASON).to_numpy()

    # 选定高覆盖、无方向总进球特征
    cand_feats = [
        "gl_line", "gl_hk_odds", "abs_ah_line", "imp_1x2_d_prob", "abs_1x2_gap",
        "elo_mean", "abs_elo_diff", "ww_lam", "ww_minus_jc_exp_g", "ww_minus_jc_p0",
        "ww_minus_jc_p23", "jc_ttg_return", "open_bm_spread", "open_line_shift_abs",
        "xg_edge_all", "xga_edge_all", "ad_attack_diff", "ad_defense_allow_edge",
    ]
    feat_cols = [c for c in cand_feats if c in df.columns]

    # 生成全量 OOF（在 df 全量上跑滚动，评估切片取 R5+）
    p_m0_all = df[[f"p_jc_{k}" for k in range(8)]].to_numpy(dtype=float)
    p_m1_all = df[[f"p_ww_{k}" for k in range(8)]].to_numpy(dtype=float)
    # 构造 50/50 对数混合先验
    p_blend_raw = np.sqrt(np.clip(p_m0_all, 1e-9, 1.0) * np.clip(p_m1_all, 1e-9, 1.0))
    p_blend_raw /= p_blend_raw.sum(axis=1, keepdims=True)
    for k in range(8):
        df[f"p_bl_{k}"] = p_blend_raw[:, k]

    p_m2_l50 = run_rolling_oof(df, "p_ww", feat_cols, l2=50.0)
    p_m2_l150 = run_rolling_oof(df, "p_ww", feat_cols, l2=150.0)
    p_m3_l150 = run_rolling_oof(df, "p_bl", feat_cols, l2=150.0)
    p_m4_jc_l150 = run_rolling_oof(df, "p_jc", feat_cols, l2=150.0)

    models = {
        "M0_JC_Prior": p_m0_all[r5_idx],
        "M1_WW_Poisson": p_m1_all[r5_idx],
        "M2_WW_Resid_L50": p_m2_l50[r5_idx],
        "M2_WW_Resid_L150": p_m2_l150[r5_idx],
        "M3_Blend_Resid_L150": p_m3_l150[r5_idx],
        "M4_JC_Resid_L150": p_m4_jc_l150[r5_idx],
    }

    y_r5 = r5["y_ttg"].to_numpy(dtype=int)
    dev_weeks = max(1.0, (r5.loc[dev_mask, "kickoff_ts"].max() - r5.loc[dev_mask, "kickoff_ts"].min()).days / 7.0)
    ref_weeks = max(1.0, (r5.loc[ref_mask, "kickoff_ts"].max() - r5.loc[ref_mask, "kickoff_ts"].min()).days / 7.0)

    lines = [
        "# EXP-JC-V33-TTG：五大联赛主任总进球数（0~7+球）19:00 早盘摸底报告",
        "",
        f"- 总耗时：`{time.monotonic() - t0:.1f}s`；严格 `update_time_bjt <= cutoff_1900_bjt` 零泄漏切片。",
        f"- 样本覆盖：全量对齐 `{len(df)}` 场，R5+ Dev (`23/24–25/26`) `{int(dev_mask.sum())}` 场，盲测 `26/27` `{int(ref_mask.sum())}` 场。",
        f"- 主任 `19:00` 总进球数真实返还率：均值 **`{r5['jc_ttg_return'].mean()*100:.2f}%`**，中位数 **`{r5['jc_ttg_return'].median()*100:.2f}%`**（P10 `{r5['jc_ttg_return'].quantile(0.1)*100:.2f}%` ~ P90 `{r5['jc_ttg_return'].quantile(0.9)*100:.2f}%`）。",
        f"- 特征数：`{len(feat_cols)}` 项（无方向大小球/泊松/Elo/xG/主任-外盘预期差）。",
        "",
        "## 一、8 档总进球概率精度打擂（R5+）",
        "",
        "| 模型 | Dev LogLoss | Dev Brier | 26/27 LogLoss | 26/27 Brier |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    best_model_name = None
    best_dev_ll = 999.0
    for name, pr in models.items():
        dll, dbr = prob_metrics(pr[dev_mask], y_r5[dev_mask])
        rll, rbr = prob_metrics(pr[ref_mask], y_r5[ref_mask])
        lines.append(f"| {name} | {dll:.5f} | {dbr:.5f} | {rll:.5f} | {rbr:.5f} |")
        if dll < best_dev_ll:
            best_dev_ll = dll
            best_model_name = name

    # 重点评估 M1_WW_Poisson、M2_WW_Resid_L150、M3_Blend_Resid_L150、M4_JC_Resid_L150
    eval_names = ["M1_WW_Poisson", "M2_WW_Resid_L150", "M3_Blend_Resid_L150", "M4_JC_Resid_L150"]
    dev_df = r5.loc[dev_mask].reset_index(drop=True)
    ref_df = r5.loc[ref_mask].reset_index(drop=True)

    lines += [
        "",
        "## 二、玩法 1：单关单选（每场最多 1 项，全赔率 vs 中赔 `2.5–6.0`）",
        "",
        "| 模型 | 档位 | Dev 注数(周均) | Dev 命中 | Dev 均赔 | Dev 净利 | Dev ROI | Dev DD | 26/27 注数 | 26/27 净利 | 26/27 ROI |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in eval_names:
        pr_d = models[name][dev_mask]
        pr_r = models[name][ref_mask]
        for label, thr, lo, hi in [
            ("EV>=0.00 全赔", 0.00, 1.0, 99.0),
            ("EV>=0.05 全赔", 0.05, 1.0, 99.0),
            ("EV>=0.00 中赔2.5-6", 0.00, 2.5, 6.0),
            ("EV>=0.03 中赔2.5-6", 0.03, 2.5, 6.0),
        ]:
            bd = summarize_bets(eval_single_1(dev_df, pr_d, thr, lo, hi), dev_weeks)
            br = summarize_bets(eval_single_1(ref_df, pr_r, thr, lo, hi), ref_weeks)
            lines.append(
                f"| {name} | {label} | {bd['n']} ({bd['pw']:.1f}) | {bd['hit']*100:.1f}% | {bd['odds']:.2f} | "
                f"{bd['pnl']:+.2f}u | {bd['roi']*100:+.2f}% | {bd['dd']:.1f}u | {br['n']} | {br['pnl']:+.2f}u | {br['roi']*100:+.2f}% |"
            )

    lines += [
        "",
        "## 三、玩法 2：单关复选 2 球（等额回款 Dutching，如 2/3 球、1/2 球）",
        "",
        "| 模型 | 档位 | Dev 注数(周均) | Dev 命中 | Dev 均赔 | Dev 净利 | Dev ROI | Dev DD | 26/27 注数 | 26/27 净利 | 26/27 ROI |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in eval_names:
        pr_d = models[name][dev_mask]
        pr_r = models[name][ref_mask]
        for label, thr, adj, mo in [
            ("相邻双选 EV>=0.00 O>=1.50", 0.00, True, 1.50),
            ("相邻双选 EV>=0.02 O>=1.65", 0.02, True, 1.65),
            ("相邻双选 EV>=-0.05 O>=1.65", -0.05, True, 1.65),
            ("任意双选 EV>=0.00 O>=1.50", 0.00, False, 1.50),
        ]:
            bd = summarize_bets(eval_single_2_dutch(dev_df, pr_d, thr, adj, mo), dev_weeks)
            br = summarize_bets(eval_single_2_dutch(ref_df, pr_r, thr, adj, mo), ref_weeks)
            lines.append(
                f"| {name} | {label} | {bd['n']} ({bd['pw']:.1f}) | {bd['hit']*100:.1f}% | {bd['odds']:.2f} | "
                f"{bd['pnl']:+.2f}u | {bd['roi']*100:+.2f}% | {bd['dd']:.1f}u | {br['n']} | {br['pnl']:+.2f}u | {br['roi']*100:+.2f}% |"
            )

    lines += [
        "",
        "## 四、玩法 3：总进球 2 串 1（严格 cap=1 零复场）",
        "",
        "| 模型 | 档位 | Dev 注数(周均) | Dev 命中 | Dev 均赔 | Dev 净利 | Dev ROI | Dev DD | 26/27 注数 | 26/27 净利 | 26/27 ROI |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in eval_names:
        pr_d = models[name][dev_mask]
        pr_r = models[name][ref_mask]
        for label, mode, thr in [
            ("单选2串1 (腿2.5-6.5) EV>=0.00", "single1", 0.00),
            ("单选2串1 (腿2.5-6.5) EV>=0.05", "single1", 0.05),
            ("双选2串1 (腿>=1.55) EV>=0.00", "dutch2", 0.00),
            ("双选2串1 (腿>=1.55) EV>=-0.05", "dutch2", -0.05),
        ]:
            bd = summarize_bets(eval_parlay_2x1(dev_df, pr_d, thr, mode=mode), dev_weeks)
            br = summarize_bets(eval_parlay_2x1(ref_df, pr_r, thr, mode=mode), ref_weeks)
            lines.append(
                f"| {name} | {label} | {bd['n']} ({bd['pw']:.1f}) | {bd['hit']*100:.1f}% | {bd['odds']:.2f} | "
                f"{bd['pnl']:+.2f}u | {bd['roi']*100:+.2f}% | {bd['dd']:.1f}u | {br['n']} | {br['pnl']:+.2f}u | {br['roi']*100:+.2f}% |"
            )

    # 附：各球数 0..7+ 的外盘泊松均值 vs 实际命中率 vs 主任均赔诊断
    lines += [
        "",
        "## 五、分球数（0~7+）真实频率 vs 主任隐含概率 vs 外盘泊松（Dev R5+）",
        "",
        "| 总球数 | 实际频率 | 主任去水均值 | 外盘泊松均值 | 主任均赔 | 盲买 ROI |",
        "| :---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    odds_dev = dev_df[TTG_COLS].to_numpy(dtype=float)
    y_dev = dev_df["y_ttg"].to_numpy(dtype=int)
    p_jc_dev = models["M0_JC_Prior"][dev_mask]
    p_ww_dev = models["M1_WW_Poisson"][dev_mask]
    for k in range(8):
        lbl = "7+" if k == 7 else f"{k}球"
        emp = float((y_dev == k).mean())
        jc_m = float(p_jc_dev[:, k].mean())
        ww_m = float(p_ww_dev[:, k].mean())
        o_m = float(odds_dev[:, k].mean())
        blind_roi = float(((y_dev == k) * odds_dev[:, k] - 1.0).mean())
        lines.append(f"| {lbl} | {emp*100:.2f}% | {jc_m*100:.2f}% | {ww_m*100:.2f}% | {o_m:.2f} | {blind_roi*100:+.2f}% |")

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[TTG-EVAL] DONE in {time.monotonic() - t0:.1f}s -> {REPORT_PATH.name} (best_dev_ll={best_model_name}:{best_dev_ll:.5f})")


if __name__ == "__main__":
    main()
