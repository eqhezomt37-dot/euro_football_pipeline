"""M3 Batch 4 零重训综合分析：A01-A05 复核与 Pareto、B01 五态非法概率审计、D01-D04 校准与科学决策。

严格只读消费 Batch 1-3 已落盘 OOF 与冻结 Research Base v1 开发包；不重训模型，不碰 2026-27 压测季。
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from scipy.stats import ks_2samp, spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from infrastructure.eval_protocol import paired_block_bootstrap
from model.core.evaluation import drawdown_curve
from products.settlement import settle, settlement_pnl

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
PACK_DIR = ROOT / "output/v4/kaggle_research_pack"
B3_DIR = ARTIFACTS / "m3_batch3_v1/kaggle_run/m3_batch3_p0"
B3_EVAL_DIR = ARTIFACTS / "m3_batch3_eval"
SIX_DIR = ARTIFACTS / "m3_six_cell_v1"
OUT_DIR = ARTIFACTS / "m3_batch4_zero_retrain"

P5 = ["p_loss", "p_half_loss", "p_push", "p_half_win", "p_win"]
UNITS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float64)
UNIT_TO_IDX = {-1.0: 0, -0.5: 1, 0.0: 2, 0.5: 3, 1.0: 4}
KEY_COLS = ["window_id", "match_id", "market_key", "side_tag", "line"]


def log(msg: str) -> None:
    print(msg, flush=True)


def legal_state_mask_for_rows(df: pd.DataFrame) -> np.ndarray:
    """按唯一结算器 products.settlement.settle 的精确语义生成每行 5 态合法布尔掩码 [FL, HL, P, HW, FW]。"""
    lines = df["line"].to_numpy(dtype=np.float64)
    sides = df["side_tag"].astype(str).to_numpy()
    kinds = df["kind"].astype(str).to_numpy() if "kind" in df else np.full(len(df), "total")
    # 盘口类型只由小数部分与方向唯一决定；缓存每个 (frac_q, side_group) 并由 settle() 现场校验。
    mask = np.zeros((len(df), 5), dtype=bool)
    frac_q = np.round(np.abs(lines) * 4.0).astype(np.int64) % 4
    # 验证 settle() 枚举一致性（仅在标准四分之一格点上）
    cache: dict[tuple[int, str], np.ndarray] = {}
    label_to_idx = {"全输": 0, "半输": 1, "走盘": 2, "半赢": 3, "全赢": 4}
    for fq in (0, 1, 2, 3):
        test_line = 2.0 + fq * 0.25
        for side_norm in ("over", "under"):
            legal = np.zeros(5, dtype=bool)
            for val in (0, 1, 2, 3, 4, 5):
                lbl = settle(val, test_line, side=side_norm)
                legal[label_to_idx[lbl]] = True
            cache[(fq, side_norm)] = legal

    # 注意让球/让角盘：side_tag == 'home' 等价于 (home - away) > -line (over -line)；
    # 当 line 为 -0.25 时，-line = +0.25 -> over 0.25 -> 0 分差时半输 (HL)；
    # 当 line 为 +0.25 时，-line = -0.25 -> over -0.25 -> 0 分差时半赢 (HW)。
    # 因此对 handicap 盘，精确按 (-line, 'over') / (+line, 'over') 的小数部分确定！
    is_hcap = np.isin(kinds, ["handicap", "asian_handicap", "corner_asian", "card_asian"])
    for i in range(len(df)):
        ln = lines[i]
        sd = sides[i]
        if is_hcap[i] or sd in ("home", "away"):
            # settle_corner_handicap / asian handicap: home -> settle(diff, -line, 'over'), away -> settle(-diff, line, 'over')
            eff_ln = -ln if sd == "home" else ln
            # 取 eff_ln 相对整数的小数部分 [0, 1)
            rem = round((eff_ln - math.floor(eff_ln)) * 4) % 4
            mask[i] = cache[(rem, "over")]
        else:
            rem = round((ln - math.floor(ln)) * 4) % 4
            side_norm = "under" if sd == "under" else "over"
            mask[i] = cache[(rem, side_norm)]
    return mask


def line_grid_labels(df: pd.DataFrame) -> np.ndarray:
    """将盘口分为 half / integer / quarter。"""
    q = np.round(np.abs(df["line"].to_numpy(dtype=np.float64)) * 4.0).astype(np.int64) % 4
    out = np.full(len(df), "quarter", dtype=object)
    out[q == 0] = "integer"
    out[q == 2] = "half"
    return out


def ordered_rps(probs5: np.ndarray, unit_vals: np.ndarray) -> np.ndarray:
    """五态有序 Ranked Probability Score (FL < HL < P < HW < FW)，范围 [0, 1]，越小越好。"""
    y_idx = np.vectorize(UNIT_TO_IDX.get)(np.round(unit_vals * 2.0) / 2.0)
    cdf_p = np.cumsum(probs5, axis=1)[:, :4]
    cdf_y = (np.arange(4)[None, :] >= y_idx[:, None]).astype(np.float64)
    return np.mean((cdf_p - cdf_y) ** 2, axis=1)


def calibration_slope_intercept(prob: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Logistic 校准截距与斜率（在 logit(p) 上拟合逻辑回归）。"""
    p = np.clip(prob, 1e-6, 1.0 - 1e-6)
    logit = np.log(p / (1.0 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e9, solver="lbfgs", max_iter=500)
    lr.fit(logit, y.astype(int))
    return float(lr.intercept_[0]), float(lr.coef_[0][0])


def ks_statistic(prob: np.ndarray, y: np.ndarray) -> float:
    pos = prob[y == 1]
    neg = prob[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(ks_2samp(pos, neg).statistic)


def compute_ece(prob: np.ndarray, y: np.ndarray, bins: int = 10) -> tuple[float, list[dict[str, Any]]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(prob, edges[1:-1], right=False), 0, bins - 1)
    ece = 0.0
    rel = []
    n = len(prob)
    for b in range(bins):
        m = idx == b
        cnt = int(m.sum())
        if cnt > 0:
            mp = float(prob[m].mean())
            my = float(y[m].mean())
            ece += (cnt / n) * abs(mp - my)
            rel.append({"bin": b, "lo": float(edges[b]), "hi": float(edges[b + 1]), "n": cnt, "pred": mp, "actual": my})
    return float(ece), rel


def quality_quantity_decomp(n0: int, u0: float, n1: int, u1: float) -> dict[str, float]:
    """统一量质拆解公式：ΔU = (N1 - N0) * q0 + N1 * (q1 - q0)。"""
    q0 = u0 / n0 if n0 > 0 else 0.0
    q1 = u1 / n1 if n1 > 0 else 0.0
    du = u1 - u0
    qty_part = (n1 - n0) * q0
    qual_part = n1 * (q1 - q0)
    return {
        "n0": int(n0), "u0": float(u0), "q0": float(q0),
        "n1": int(n1), "u1": float(u1), "q1": float(q1),
        "delta_u": float(du), "qty_contrib": float(qty_part), "qual_contrib": float(qual_part),
    }


def load_dev_meta(lane: str) -> pd.DataFrame:
    """读取冻结开发包元数据并补充双边 opp_hk_odds。"""
    df = pd.read_parquet(PACK_DIR / f"{lane}_dev.parquet")
    df["match_id"] = df["match_id"].astype(np.int64)
    # 若缺少 opp_hk_odds，在完整双边 pair_id 上向量化补齐
    if "opp_hk_odds" not in df.columns or df["opp_hk_odds"].isna().mean() > 0.5:
        pair_sum = df.groupby(["match_id", "pair_id"], sort=False)["hk_odds"].transform("sum")
        pair_cnt = df.groupby(["match_id", "pair_id"], sort=False)["hk_odds"].transform("count")
        df["opp_hk_odds"] = np.where(pair_cnt == 2, pair_sum - df["hk_odds"], np.nan)
    return df


def build_market_baselines(oof_ref: pd.DataFrame, dev_meta: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """构造 4 种市场基准（原始隐含、去水概率、盘口理论五态先验、因果历史频率基准）。"""
    # 对齐 opp_hk_odds
    meta_sub = dev_meta[["match_id", "market_key", "side_tag", "line", "opp_hk_odds", "eff_line", "kind"]].drop_duplicates(
        subset=["match_id", "market_key", "side_tag", "line"]
    )
    m = oof_ref.merge(meta_sub, on=["match_id", "market_key", "side_tag", "line"], how="left", suffixes=("", "_meta"))
    if "kind_meta" in m.columns and "kind" not in oof_ref.columns:
        m["kind"] = m["kind_meta"]
    hk = m["hk_odds"].to_numpy(dtype=np.float64)
    opp = m["opp_hk_odds"].to_numpy(dtype=np.float64)
    y_unb = m["y_unb"].to_numpy(dtype=np.int8)
    unit = m["unit"].to_numpy(dtype=np.float64)
    y_idx = np.vectorize(UNIT_TO_IDX.get)(np.round(unit * 2.0) / 2.0)

    # 1) 原始隐含概率 1 / (1 + hk)
    p_raw = np.clip(1.0 / (1.0 + hk), 1e-6, 1.0 - 1e-6)
    # 2) 双边去水隐含概率
    p_opp = 1.0 / (1.0 + np.where(np.isfinite(opp) & (opp > 0), opp, hk))
    p_novig = np.clip(p_raw / (p_raw + p_opp), 1e-6, 1.0 - 1e-6)

    # 3) 因果历史频率基准（按 window_id 严格用历史窗、按盘口格点估算五态先验）
    grids = line_grid_labels(m)
    legal_mask = legal_state_mask_for_rows(m)
    windows = sorted(m["window_id"].unique())
    p5_hist = np.full((len(m), 5), np.nan, dtype=np.float64)
    # 统一先验兜底（首窗用合法状态均匀分布）
    for wi, w in enumerate(windows):
        cur = m["window_id"].eq(w).to_numpy()
        if wi == 0:
            lm = legal_mask[cur].astype(np.float64)
            p5_hist[cur] = lm / lm.sum(axis=1, keepdims=True)
            continue
        prev = m["window_id"].isin(windows[:wi]).to_numpy()
        for g in ("half", "integer", "quarter"):
            # 按 (grid, legal_pattern) 精确估计合法五态频率
            c_idx = np.flatnonzero(cur & (grids == g))
            if len(c_idx) == 0:
                continue
            p_idx = np.flatnonzero(prev & (grids == g))
            # 按不同合法掩码模式（区分 quarter HW vs HL）分组
            patterns = {}
            for row_i in c_idx:
                pat = tuple(legal_mask[row_i].tolist())
                patterns.setdefault(pat, []).append(row_i)
            for pat, rlist in patterns.items():
                pat_arr = np.array(pat, dtype=bool)
                # 历史相同合法掩码的样本
                same_pat = p_idx[np.all(legal_mask[p_idx] == pat_arr, axis=1)]
                if len(same_pat) >= 50:
                    counts = np.bincount(y_idx[same_pat], minlength=5).astype(np.float64)
                    counts = np.where(pat_arr, counts + 1.0, 0.0)
                    dist = counts / counts.sum()
                else:
                    dist = pat_arr.astype(np.float64) / pat_arr.sum()
                p5_hist[rlist] = dist

    # 4) 合法五态市场先验：用 p_novig 结合盘口合法状态走水/半赢输历史比例构造
    # 若去水胜率 p_novig 对应条件非走水胜率，则在允许走水/半赢输的盘口上按因果历史比例分配质量
    p5_mkt = np.zeros((len(m), 5), dtype=np.float64)
    for i in range(len(m)):
        lm = legal_mask[i]
        base_dist = p5_hist[i]
        # 保留历史走水/半赢/半输占比，用 p_novig 调整主胜/主负比例
        p_mid = base_dist[1] + base_dist[2] + base_dist[3]
        rem_mass = max(1e-6, 1.0 - p_mid)
        p5_mkt[i] = base_dist.copy()
        p5_mkt[i, 4] = rem_mass * p_novig[i]
        p5_mkt[i, 0] = rem_mass * (1.0 - p_novig[i])
        p5_mkt[i] = np.where(lm, p5_mkt[i], 0.0)
        p5_mkt[i] /= p5_mkt[i].sum()

    def _eval_prob(name: str, p_unb: np.ndarray, p5: np.ndarray | None = None) -> dict[str, Any]:
        ece, _ = compute_ece(p_unb, y_unb)
        ic_slope = calibration_slope_intercept(p_unb, y_unb)
        res = {
            "name": name,
            "log_loss_unb": float(log_loss(y_unb, np.clip(p_unb, 1e-15, 1 - 1e-15))),
            "brier_unb": float(brier_score_loss(y_unb, p_unb)),
            "ece_unb": ece,
            "cal_intercept": ic_slope[0],
            "cal_slope": ic_slope[1],
            "auc_unb": float(roc_auc_score(y_unb, p_unb)),
            "gini_unb": float(2.0 * roc_auc_score(y_unb, p_unb) - 1.0),
            "ks_unb": ks_statistic(p_unb, y_unb),
            "rank_ic_unit": float(spearmanr(p_unb, unit).statistic),
        }
        if p5 is not None:
            ev_u = p5 @ UNITS
            res["rps_5state"] = float(ordered_rps(p5, unit).mean())
            res["log_loss_5state"] = float(log_loss(y_idx, np.clip(p5, 1e-15, 1.0), labels=[0, 1, 2, 3, 4]))
            res["ev_rmse"] = float(np.sqrt(np.mean((ev_u - unit) ** 2)))
            res["ev_mae"] = float(np.mean(np.abs(ev_u - unit)))
            res["rank_ic_ev"] = float(spearmanr(ev_u, unit).statistic)
        return res

    return {
        "raw_implied": _eval_prob("raw_implied", p_raw),
        "novig_implied": _eval_prob("novig_implied", p_novig),
        "causal_hist_freq_5state": _eval_prob("causal_hist_freq_5state", p5_hist[:, 2:].sum(axis=1), p5_hist),
        "legal_market_prior_5state": _eval_prob("legal_market_prior_5state", p5_mkt[:, 2:].sum(axis=1), p5_mkt),
    }


def eval_picks_ledger(picks: pd.DataFrame, all_days: int) -> dict[str, Any]:
    """完整 L2/L5 账本（含双分母胜率、全合法日/活跃日双口径盈利日率、逐手/日级回撤）。"""
    n = len(picks)
    if n == 0:
        return {
            "n": 0, "pure_unit": 0.0, "unit_per_pick": 0.0, "water_pnl": 0.0, "roi": 0.0,
            "unbeaten_rate": 0.0, "win_rate_all": 0.0, "win_rate_ex_push": 0.0, "push_rate": 0.0,
            "daily_max_dd": 0.0, "pick_max_dd": 0.0, "max_losing_streak": 0,
            "active_days": 0, "total_days": int(all_days), "blank_day_rate": 1.0,
            "profit_day_rate_all": 0.0, "profit_day_rate_active": 0.0,
            "by_season_unit": {}, "by_mcat_unit": {}, "mean_hk": 0.0,
        }
    u = picks["unit"].to_numpy(dtype=np.float64)
    hk = picks["hk_odds"].to_numpy(dtype=np.float64)
    wpnl = settlement_pnl(u, hk)
    ordered = picks.sort_values(["kickoff_utc", "match_id"], kind="stable")
    uo = ordered["unit"].to_numpy(dtype=np.float64)
    breaks = np.flatnonzero(np.r_[True, uo >= 0.0, True])
    max_streak = int(np.diff(breaks).max(initial=1) - 1)
    by_day = picks.groupby("sales_day", sort=True)["unit"].sum()
    active_days = int(len(by_day))
    prof_days = int((by_day > 0).sum())
    non_push = int((u != 0).sum())
    pos_cnt = int((u > 0).sum())
    return {
        "n": int(n),
        "pure_unit": float(u.sum()),
        "unit_per_pick": float(u.mean()),
        "water_pnl": float(wpnl.sum()),
        "roi": float(wpnl.sum() / n),
        "unbeaten_rate": float((u >= 0).mean()),
        "win_rate_all": float(pos_cnt / n),
        "win_rate_ex_push": float(pos_cnt / non_push) if non_push > 0 else 0.0,
        "push_rate": float((u == 0).mean()),
        "daily_max_dd": float(drawdown_curve(by_day.to_numpy()).max(initial=0.0)),
        "pick_max_dd": float(drawdown_curve(uo).max(initial=0.0)),
        "max_losing_streak": max_streak,
        "active_days": active_days,
        "total_days": int(all_days),
        "blank_day_rate": float(1.0 - active_days / all_days) if all_days > 0 else 0.0,
        "profit_day_rate_all": float(prof_days / all_days) if all_days > 0 else 0.0,
        "profit_day_rate_active": float(prof_days / active_days) if active_days > 0 else 0.0,
        "by_season_unit": {str(k): float(v) for k, v in picks.groupby("season", observed=True)["unit"].sum().items()},
        "by_mcat_unit": {str(k): float(v) for k, v in picks.groupby("mcat", observed=True)["unit"].sum().items()},
        "mean_hk": float(hk.mean()),
    }


def select_match_top1_and_cap(
    df: pd.DataFrame, score_col: str, *, min_hk: float = 0.0,
    min_score: float | np.ndarray | None = None,
    cap: int | None = None, is_live: bool = False,
) -> pd.DataFrame:
    """单场限 1 单 + 可选水门 + 可选因果阈值 + 每日容量（Live 严格按 decision_at 先到先取）。"""
    sub = df
    if min_hk > 0:
        sub = sub.loc[sub["hk_odds"] >= min_hk]
    if min_score is not None:
        if isinstance(min_score, np.ndarray):
            # 对齐索引
            thr = pd.Series(min_score, index=df.index).loc[sub.index]
            sub = sub.loc[sub[score_col] >= thr]
        else:
            sub = sub.loc[sub[score_col] >= float(min_score)]
    if sub.empty:
        return sub
    # 同场只取最高分 1 单
    top1 = sub.sort_values([score_col, "match_id", "market_key", "side_tag"], ascending=[False, True, True, True], kind="mergesort")
    top1 = top1.drop_duplicates(subset=["match_id"], keep="first")
    if cap is not None:
        if is_live and "decision_at" in top1.columns:
            top1 = top1.sort_values(["sales_day", "decision_at", score_col], ascending=[True, True, False], kind="mergesort")
        else:
            top1 = top1.sort_values(["sales_day", score_col, "match_id"], ascending=[True, False, True], kind="mergesort")
        top1 = top1.groupby("sales_day", sort=False).head(int(cap))
    return top1


def select_top_pct(df: pd.DataFrame, score_col: str, pct: float = 0.25, min_hk: float = 0.0) -> pd.DataFrame:
    """等量每场取最优 1 单后，全局取 Top pct（离线排序诊断）。"""
    sub = df.loc[df["hk_odds"] >= min_hk] if min_hk > 0 else df
    top1 = sub.sort_values([score_col, "match_id", "market_key", "side_tag"], ascending=[False, True, True, True], kind="mergesort")
    top1 = top1.drop_duplicates(subset=["match_id"], keep="first")
    k = max(1, int(round(len(top1) * pct)))
    return top1.nlargest(k, score_col, keep="first")


def compute_icir(df: pd.DataFrame, score_col: str) -> float:
    ics = []
    for _, grp in df.groupby("sales_day", sort=False):
        if len(grp) >= 10 and grp[score_col].nunique() > 1 and grp["unit"].nunique() > 1:
            r = spearmanr(grp[score_col].to_numpy(), grp["unit"].to_numpy()).statistic
            if np.isfinite(r):
                ics.append(float(r))
    if len(ics) < 2:
        return float("nan")
    arr = np.array(ics)
    return float(arr.mean() / (arr.std(ddof=1) + 1e-12))


def compute_lift_gains(df: pd.DataFrame, score_col: str, bins: int = 10) -> list[dict[str, Any]]:
    """按每场最高分 1 单分 10 档计算 Lift / Gains 曲线。"""
    top1 = df.sort_values([score_col, "match_id"], ascending=[False, True], kind="mergesort").drop_duplicates("match_id", keep="first")
    top1 = top1.reset_index(drop=True)
    n = len(top1)
    base_u = float(top1["unit"].mean())
    base_unb = float(top1["y_unb"].mean())
    out = []
    for d in range(bins):
        lo = int(d * n / bins)
        hi = int((d + 1) * n / bins)
        seg = top1.iloc[lo:hi]
        cum = top1.iloc[:hi]
        out.append({
            "decile": d + 1,
            "n": len(seg),
            "mean_score": float(seg[score_col].mean()),
            "unit_per_pick": float(seg["unit"].mean()),
            "cum_unit": float(cum["unit"].sum()),
            "cum_unit_per_pick": float(cum["unit"].mean()),
            "unb_rate": float(seg["y_unb"].mean()),
            "lift_unb": float(seg["y_unb"].mean() / base_unb) if base_unb > 0 else 1.0,
            "water_pnl_per_pick": float(settlement_pnl(seg["unit"].to_numpy(), seg["hk_odds"].to_numpy()).mean()),
            "base_unit_per_pick": base_u,
        })
    return out


def audit_illegal_5state(df: pd.DataFrame, lane: str, model_name: str) -> dict[str, Any]:
    """B01 五态非法概率深度审计。"""
    p5 = df[P5].to_numpy(dtype=np.float64)
    legal = legal_state_mask_for_rows(df)
    illegal_mass = np.where(~legal, p5, 0.0).sum(axis=1)
    grids = line_grid_labels(df)
    top25_idx = set(select_top_pct(df, "ev_unit", 0.25, 0.0).index.tolist())

    def _stats(arr: np.ndarray) -> dict[str, float]:
        if len(arr) == 0:
            return {"n": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "gt_1pct_rate": 0.0, "gt_5pct_rate": 0.0}
        return {
            "n": int(len(arr)),
            "mean": float(arr.mean()),
            "p50": float(np.median(arr)),
            "p95": float(np.quantile(arr, 0.95)),
            "gt_1pct_rate": float((arr > 0.01).mean()),
            "gt_5pct_rate": float((arr > 0.05).mean()),
        }

    by_grid = {g: _stats(illegal_mass[grids == g]) for g in ("half", "integer", "quarter")}
    by_mcat = {str(k): _stats(illegal_mass[df["mcat"].eq(k).to_numpy()]) for k in sorted(df["mcat"].dropna().unique())}
    by_season = {str(k): _stats(illegal_mass[df["season"].eq(k).to_numpy()]) for k in sorted(df["season"].dropna().unique())}
    by_origin = {str(k): _stats(illegal_mass[df["price_origin"].eq(k).to_numpy()]) for k in sorted(df["price_origin"].dropna().unique())}
    # 按 EV_unit 分位区间
    q_edges = np.quantile(df["ev_unit"].to_numpy(), [0.0, 0.25, 0.5, 0.75, 0.9, 1.0])
    by_ev_q = {}
    ev_vals = df["ev_unit"].to_numpy()
    labels = ["Q1(0-25%)", "Q2(25-50%)", "Q3(50-75%)", "Q4(75-90%)", "Top10%"]
    for i, lbl in enumerate(labels):
        m = (ev_vals >= q_edges[i]) & (ev_vals <= q_edges[i + 1] if i == len(labels) - 1 else ev_vals < q_edges[i + 1])
        by_ev_q[lbl] = _stats(illegal_mass[m])

    # 事后掩码并重归一化对照
    masked_p5 = np.where(legal, p5, 0.0)
    row_sums = masked_p5.sum(axis=1, keepdims=True)
    masked_p5 = np.where(row_sums > 0, masked_p5 / np.maximum(row_sums, 1e-12), legal / legal.sum(axis=1, keepdims=True))
    masked_ev = masked_p5 @ UNITS
    y_idx = np.vectorize(UNIT_TO_IDX.get)(np.round(df["unit"].to_numpy() * 2.0) / 2.0)

    df_m = df.copy()
    df_m["ev_unit_masked"] = masked_ev
    p_orig_top25 = select_top_pct(df, "ev_unit", 0.25, 0.0)
    p_mask_top25 = select_top_pct(df_m, "ev_unit_masked", 0.25, 0.0)

    return {
        "lane": lane,
        "model": model_name,
        "overall": _stats(illegal_mass),
        "top25_ev": _stats(illegal_mass[df.index.isin(top25_idx)]),
        "by_grid": by_grid,
        "by_mcat": by_mcat,
        "by_season": by_season,
        "by_origin": by_origin,
        "by_ev_quantile": by_ev_q,
        "post_mask_compare": {
            "orig_rps": float(ordered_rps(p5, df["unit"].to_numpy()).mean()),
            "masked_rps": float(ordered_rps(masked_p5, df["unit"].to_numpy()).mean()),
            "orig_ll5": float(log_loss(y_idx, np.clip(p5, 1e-15, 1.0), labels=[0, 1, 2, 3, 4])),
            "masked_ll5": float(log_loss(y_idx, np.clip(masked_p5, 1e-15, 1.0), labels=[0, 1, 2, 3, 4])),
            "orig_top25_unit": float(p_orig_top25["unit"].sum()),
            "masked_top25_unit": float(p_mask_top25["unit"].sum()),
            "orig_top25_water": float(settlement_pnl(p_orig_top25["unit"].to_numpy(), p_orig_top25["hk_odds"].to_numpy()).sum()),
            "masked_top25_water": float(settlement_pnl(p_mask_top25["unit"].to_numpy(), p_mask_top25["hk_odds"].to_numpy()).sum()),
        },
    }


def run_causal_calibration(df: pd.DataFrame, lane: str, model_name: str) -> dict[str, Any]:
    """D01 严格因果滚动概率与 EV_unit 校准（只使用早于当前窗的已成熟 OOF）。"""
    windows = sorted(df["window_id"].unique())
    p_unb = df["prob_unb"].to_numpy(dtype=np.float64)
    p5 = df[P5].to_numpy(dtype=np.float64)
    ev_raw = df["ev_unit"].to_numpy(dtype=np.float64)
    y_unb = df["y_unb"].to_numpy(dtype=np.int8)
    unit = df["unit"].to_numpy(dtype=np.float64)
    y_idx = np.vectorize(UNIT_TO_IDX.get)(np.round(unit * 2.0) / 2.0)
    legal = legal_state_mask_for_rows(df)

    p_platt = p_unb.copy()
    p_iso = p_unb.copy()
    p5_temp = p5.copy()
    p5_mask_temp = p5.copy()
    ev_iso = ev_raw.copy()

    log_p5 = np.log(np.clip(p5, 1e-12, 1.0))
    # 留出前 3 个窗口作为校准冷启动，只评价第 4..31 窗（严格因果）
    eval_mask = np.zeros(len(df), dtype=bool)
    for wi in range(3, len(windows)):
        w = windows[wi]
        cur = df["window_id"].eq(w).to_numpy()
        prev = df["window_id"].isin(windows[:wi]).to_numpy()
        eval_mask |= cur

        # 1) Platt (Logistic)
        lp_prev = np.log(np.clip(p_unb[prev], 1e-6, 1 - 1e-6) / (1.0 - np.clip(p_unb[prev], 1e-6, 1 - 1e-6))).reshape(-1, 1)
        lp_cur = np.log(np.clip(p_unb[cur], 1e-6, 1 - 1e-6) / (1.0 - np.clip(p_unb[cur], 1e-6, 1 - 1e-6))).reshape(-1, 1)
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=300)
        lr.fit(lp_prev, y_unb[prev])
        p_platt[cur] = lr.predict_proba(lp_cur)[:, 1]

        # 2) Isotonic
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(p_unb[prev], y_unb[prev])
        p_iso[cur] = np.clip(iso.predict(p_unb[cur]), 1e-6, 1 - 1e-6)

        # 3) Temperature Scaling on 5STATE logits
        lp5_prev = log_p5[prev]
        yi_prev = y_idx[prev]
        def _nll(t: float) -> float:
            pr = softmax(lp5_prev / t, axis=1)
            return float(-np.log(np.clip(pr[np.arange(len(yi_prev)), yi_prev], 1e-15, 1.0)).mean())
        t_opt = float(minimize_scalar(_nll, bounds=(0.5, 2.5), method="bounded").x)
        p5_temp[cur] = softmax(log_p5[cur] / t_opt, axis=1)

        # 4) Masked + Temperature Scaling (合法五态温度校准)
        lp5_m_prev = np.where(legal[prev], lp5_prev, -1e9)
        def _nll_m(t: float) -> float:
            pr = softmax(lp5_m_prev / t, axis=1)
            return float(-np.log(np.clip(pr[np.arange(len(yi_prev)), yi_prev], 1e-15, 1.0)).mean())
        tm_opt = float(minimize_scalar(_nll_m, bounds=(0.5, 2.5), method="bounded").x)
        p5_mask_temp[cur] = softmax(np.where(legal[cur], log_p5[cur], -1e9) / tm_opt, axis=1)

        # 5) EV_unit Isotonic Value Calibration
        iso_ev = IsotonicRegression(out_of_bounds="clip")
        iso_ev.fit(ev_raw[prev], unit[prev])
        ev_iso[cur] = iso_ev.predict(ev_raw[cur])

    sub = df.loc[eval_mask].copy()
    sub_y = y_unb[eval_mask]
    sub_u = unit[eval_mask]
    sub_yi = y_idx[eval_mask]

    def _summarize_unb(name: str, pr: np.ndarray) -> dict[str, Any]:
        ece, rel = compute_ece(pr, sub_y)
        ci, cs = calibration_slope_intercept(pr, sub_y)
        return {
            "method": name,
            "log_loss": float(log_loss(sub_y, np.clip(pr, 1e-15, 1 - 1e-15))),
            "brier": float(brier_score_loss(sub_y, pr)),
            "ece": ece, "cal_intercept": ci, "cal_slope": cs,
            "reliability": rel,
        }

    def _summarize_5state(name: str, pr5: np.ndarray) -> dict[str, Any]:
        ev_c = pr5 @ UNITS
        tmp = sub.assign(_ev=ev_c)
        top25 = select_top_pct(tmp, "_ev", 0.25, 0.0)
        # 分 5 个状态的可靠性图数据
        state_cal = {}
        for si, sname in enumerate(P5):
            ece_s, rel_s = compute_ece(pr5[:, si], (sub_yi == si).astype(int), bins=8)
            state_cal[sname] = {"ece": ece_s, "bins": rel_s}
        return {
            "method": name,
            "rps": float(ordered_rps(pr5, sub_u).mean()),
            "log_loss_5state": float(log_loss(sub_yi, np.clip(pr5, 1e-15, 1.0), labels=[0, 1, 2, 3, 4])),
            "unb_log_loss": float(log_loss(sub_y, np.clip(pr5[:, 2:].sum(axis=1), 1e-15, 1 - 1e-15))),
            "ev_rmse": float(np.sqrt(np.mean((ev_c - sub_u) ** 2))),
            "top25_unit": float(top25["unit"].sum()),
            "top25_water": float(settlement_pnl(top25["unit"].to_numpy(), top25["hk_odds"].to_numpy()).sum()),
            "state_calibration": state_cal,
        }

    # EV_unit 预测与实际收益 10 分位分箱
    q_bins = pd.qcut(ev_raw[eval_mask], q=10, labels=False, duplicates="drop")
    ev_bins = []
    for b in sorted(np.unique(q_bins)):
        m = q_bins == b
        ev_bins.append({
            "bin": int(b + 1), "n": int(m.sum()),
            "pred_ev_raw": float(ev_raw[eval_mask][m].mean()),
            "pred_ev_iso": float(ev_iso[eval_mask][m].mean()),
            "actual_unit": float(sub_u[m].mean()),
        })

    return {
        "lane": lane, "model": model_name, "eval_windows": len(windows) - 3, "eval_rows": int(eval_mask.sum()),
        "unb_methods": [
            _summarize_unb("raw", p_unb[eval_mask]),
            _summarize_unb("platt", p_platt[eval_mask]),
            _summarize_unb("isotonic", p_iso[eval_mask]),
        ],
        "five_state_methods": [
            _summarize_5state("raw_5state", p5[eval_mask]),
            _summarize_5state("temp_scaled_5state", p5_temp[eval_mask]),
            _summarize_5state("masked_temp_5state", p5_mask_temp[eval_mask]),
        ],
        "ev_value_calibration": {
            "raw_rmse": float(np.sqrt(np.mean((ev_raw[eval_mask] - sub_u) ** 2))),
            "iso_rmse": float(np.sqrt(np.mean((ev_iso[eval_mask] - sub_u) ** 2))),
            "raw_bias": float(np.mean(ev_raw[eval_mask] - sub_u)),
            "iso_bias": float(np.mean(ev_iso[eval_mask] - sub_u)),
            "bins": ev_bins,
        },
    }


def run_decision_policies(df: pd.DataFrame, lane: str, model_name: str, score_col: str) -> dict[str, Any]:
    """D02 阈值差异化 + D03 水门与柔性惩罚 + D04 每日容量（严格因果前向历史分位）。"""
    is_live = lane == "big5_live"
    all_days = int(df["sales_day"].nunique())
    windows = sorted(df["window_id"].unique())

    # 预先计算严格因果历史分位阈值（每个窗口 t 用 <t 窗口的每场最高分分布估算分位）
    def _causal_quantile_thresholds(frame: pd.DataFrame, col: str, q_keep: float, *, by_mcat: bool = False, shrink_n: float = 0.0) -> np.ndarray:
        thr = np.full(len(frame), np.inf, dtype=np.float64)
        # 每场最高分作为分布基准
        top1_all = frame.sort_values([col, "match_id"], ascending=[False, True], kind="mergesort").drop_duplicates("match_id", keep="first")
        for wi, w in enumerate(windows):
            cur_mask = frame["window_id"].eq(w).to_numpy()
            if wi == 0:
                # 首窗不前视，设为 +inf 或跳过（仅评价 2..31 窗，或在首窗用安全固定 0.05 避免泄漏）
                thr[cur_mask] = 0.05
                continue
            prev_top1 = top1_all.loc[top1_all["window_id"].isin(windows[:wi])]
            g_thr = float(np.quantile(prev_top1[col].to_numpy(), 1.0 - q_keep))
            if not by_mcat:
                thr[cur_mask] = g_thr
            else:
                for mc in ("goal", "corner", "card"):
                    mc_mask = cur_mask & frame["mcat"].eq(mc).to_numpy()
                    prev_mc = prev_top1.loc[prev_top1["mcat"].eq(mc), col].to_numpy()
                    if len(prev_mc) < 30:
                        thr[mc_mask] = g_thr
                    else:
                        m_thr = float(np.quantile(prev_mc, 1.0 - q_keep))
                        if shrink_n > 0:
                            w_m = len(prev_mc) / (len(prev_mc) + shrink_n)
                            thr[mc_mask] = w_m * m_thr + (1.0 - w_m) * g_thr
                        else:
                            thr[mc_mask] = m_thr
        return thr

    # D02 阈值对比（统一固定 min_hk=0.60, cap=5 公平比较）
    d02_results = {}
    for name, cfg in [
        ("D02_B_unified_q25", dict(kind="q", q=0.25, by_mcat=False, shrink=0.0, min_hk=0.60, cap=5)),
        ("D02_C_q20", dict(kind="q", q=0.20, by_mcat=False, shrink=0.0, min_hk=0.60, cap=5)),
        ("D02_C_q30", dict(kind="q", q=0.30, by_mcat=False, shrink=0.0, min_hk=0.60, cap=5)),
        ("D02_D_mcat_q25", dict(kind="q", q=0.25, by_mcat=True, shrink=0.0, min_hk=0.60, cap=5)),
        ("D02_F_mcat_shrunk_q25", dict(kind="q", q=0.25, by_mcat=True, shrink=300.0, min_hk=0.60, cap=5)),
        ("D02_G_abs_ev_003", dict(kind="abs", thr=0.03, min_hk=0.60, cap=5)),
        ("D02_G_abs_ev_005", dict(kind="abs", thr=0.05, min_hk=0.60, cap=5)),
        ("D02_G_abs_ev_008", dict(kind="abs", thr=0.08, min_hk=0.60, cap=5)),
    ]:
        sub_base = df.loc[df["hk_odds"] >= cfg["min_hk"]]
        if cfg["kind"] == "q":
            thr = _causal_quantile_thresholds(sub_base, score_col, cfg["q"], by_mcat=cfg["by_mcat"], shrink_n=cfg["shrink"])
            picks = select_match_top1_and_cap(sub_base, score_col, min_hk=0.0, min_score=thr, cap=cfg["cap"], is_live=is_live)
        else:
            picks = select_match_top1_and_cap(sub_base, score_col, min_hk=0.0, min_score=cfg["thr"], cap=cfg["cap"], is_live=is_live)
        d02_results[name] = eval_picks_ledger(picks, all_days)

    # D03 水门与柔性惩罚（固定因果 q25, cap=5）
    d03_results = {}
    base_076 = None
    for hk_floor in (0.0, 0.55, 0.60, 0.65, 0.70, 0.76, 0.80):
        sub_base = df.loc[df["hk_odds"] >= hk_floor]
        thr = _causal_quantile_thresholds(sub_base, score_col, 0.25)
        picks = select_match_top1_and_cap(sub_base, score_col, min_hk=0.0, min_score=thr, cap=5, is_live=is_live)
        led = eval_picks_ledger(picks, all_days)
        d03_results[f"hard_hk_{hk_floor:.2f}"] = led
        if hk_floor == 0.76:
            base_076 = led
    # 柔性水门过渡区（无硬砍或 0.50 兜底，对 <0.76 施加重度线性惩罚）
    for pen in (0.05, 0.10, 0.20):
        df_soft = df.copy()
        df_soft["_soft_score"] = df_soft[score_col] - pen * np.maximum(0.0, 0.76 - df_soft["hk_odds"])
        thr = _causal_quantile_thresholds(df_soft, "_soft_score", 0.25)
        picks = select_match_top1_and_cap(df_soft, "_soft_score", min_hk=0.0, min_score=thr, cap=5, is_live=is_live)
        d03_results[f"soft_pen_{pen:.2f}"] = eval_picks_ledger(picks, all_days)

    # 量质拆解（相对 hard_hk_0.76）
    d03_decomp = {}
    if base_076 is not None:
        for k, led in d03_results.items():
            d03_decomp[k] = quality_quantity_decomp(base_076["n"], base_076["pure_unit"], led["n"], led["pure_unit"])

    # D04 每日容量（固定 min_hk=0.60, 因果 q25 与固定 >0.05 双轨，加事后固定 TopN 参照）
    d04_results = {"causal_q25_hk060": {}, "causal_abs005_hk060": {}, "oracle_daily_topN_hk060": {}}
    sub60 = df.loc[df["hk_odds"] >= 0.60]
    thr_q25 = _causal_quantile_thresholds(sub60, score_col, 0.25)
    for cap in (1, 2, 3, 5, 10, None):
        lbl = "unlimited" if cap is None else f"cap_{cap}"
        p_q = select_match_top1_and_cap(sub60, score_col, min_hk=0.0, min_score=thr_q25, cap=cap, is_live=is_live)
        p_a = select_match_top1_and_cap(sub60, score_col, min_hk=0.0, min_score=0.05, cap=cap, is_live=is_live)
        d04_results["causal_q25_hk060"][lbl] = eval_picks_ledger(p_q, all_days)
        d04_results["causal_abs005_hk060"][lbl] = eval_picks_ledger(p_a, all_days)
        if cap is not None:
            # 事后固定每日 TopN（明确标注非实时策略）
            top1_day = sub60.sort_values([score_col, "match_id"], ascending=[False, True], kind="mergesort").drop_duplicates("match_id", keep="first")
            top1_day = top1_day.sort_values(["sales_day", score_col], ascending=[True, False], kind="mergesort").groupby("sales_day", sort=False).head(cap)
            d04_results["oracle_daily_topN_hk060"][lbl] = eval_picks_ledger(top1_day, all_days)

    return {
        "lane": lane, "model": model_name, "score_col": score_col,
        "d02_thresholds": d02_results,
        "d03_water_gates": d03_results,
        "d03_decomp_vs_076": d03_decomp,
        "d04_daily_capacity": d04_results,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "lanes": {}}

    # 候选清单：(id, path_template, target_type, score_col, n_models, n_seeds, n_features_early, n_features_live)
    candidates = [
        ("B1_01_lgbm_UNB", B3_DIR / "{lane}_B1_01_lgbm_UNB.parquet", "UNB", "prob_unb", 1, 5, 43, 54),
        ("B1_02_lgbm_UNIT", B3_DIR / "{lane}_B1_02_lgbm_UNIT.parquet", "UNIT", "pred_unit", 1, 5, 43, 54),
        ("B1_03_lgbm_5STATE", B3_DIR / "{lane}_B1_03_lgbm_5STATE.parquet", "5STATE", "ev_unit", 1, 5, 43, 54),
        ("B1_04_xgb_UNB", B3_DIR / "{lane}_B1_04_xgb_UNB.parquet", "UNB", "prob_unb", 1, 5, 43, 54),
        ("B1_05_xgb_UNIT", B3_DIR / "{lane}_B1_05_xgb_UNIT.parquet", "UNIT", "pred_unit", 1, 5, 43, 54),
        ("B1_06_xgb_5STATE", B3_DIR / "{lane}_B1_06_xgb_5STATE.parquet", "5STATE", "ev_unit", 1, 5, 43, 54),
        ("ENS_LGBM_XGB_5STATE_EV", B3_EVAL_DIR / "{lane}_ENS_LGBM_XGB_5STATE_EV.parquet", "5STATE", "ev_unit", 2, 5, 43, 54),
        ("ENS_LGBM_XGB_UNIT", B3_EVAL_DIR / "{lane}_ENS_LGBM_XGB_UNIT.parquet", "UNIT", "pred_unit", 2, 5, 43, 54),
        ("ENS_LGBM_UNIT_5STATE", B3_EVAL_DIR / "{lane}_ENS_LGBM_UNIT_5STATE.parquet", "UNIT", "ev_unit", 2, 5, 43, 54),
        ("ENS_QUAD_PURE_UNIT", B3_EVAL_DIR / "{lane}_ENS_QUAD_PURE_UNIT.parquet", "UNIT", "ev_unit", 4, 5, 43, 54),
        ("B2_01_mcat_UNB", B3_DIR / "{lane}_B2_01_mcat_UNB.parquet", "UNB", "prob_unb", 3, 2, 43, 54),
        ("B2_03_mcat_5STATE", B3_DIR / "{lane}_B2_03_mcat_5STATE.parquet", "5STATE", "ev_unit", 3, 2, 43, 54),
    ]

    for li, lane in enumerate(("big5_early", "big5_live"), start=1):
        t_lane = time.perf_counter()
        log(f"[{li}/2] 开始零重训深度分析: {lane} ...")
        dev_meta = load_dev_meta(lane)
        lane_out: dict[str, Any] = {"candidates": {}, "market_baselines": {}, "b01_illegal_audit": {}, "d01_calibration": {}, "d02_d04_policies": {}}

        ref_df = None
        for candidate_idx, (cid, tmpl, ttype, scol, n_mod, n_seed, nf_e, nf_l) in enumerate(candidates, start=1):
            p = Path(str(tmpl).format(lane=lane))
            if not p.is_file():
                log(f"  [SKIP] 缺失文件: {p.name}")
                continue
            log(f"  [{candidate_idx}/{len(candidates)}] 分析候选 {cid} ...")
            df = pd.read_parquet(p)
            df["match_id"] = df["match_id"].astype(np.int64)
            if "sales_day" not in df.columns:
                # 按北京时间 12:00 切日 (UTC 04:00)
                ko = pd.to_datetime(df["kickoff_utc"], utc=True)
                df["sales_day"] = (ko - pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%d")
            # 按候选合同选择评分列；融合表可能只保留 pred_unit 或 ranking_score。
            score_candidates = [scol, "raw_score", "pred_unit", "ev_unit", "ranking_score", "prob_unb"]
            actual_scol = next((name for name in score_candidates if name in df.columns), None)
            if actual_scol is None:
                raise KeyError(f"{p.name} 缺少可用评分列，实际列为：{list(df.columns)}")
            if ref_df is None and cid == "B1_03_lgbm_5STATE":
                ref_df = df

            all_days = int(df["sales_day"].nunique())
            y_unb = df["y_unb"].to_numpy(dtype=np.int8)
            unit = df["unit"].to_numpy(dtype=np.float64)
            score_arr = df[actual_scol].to_numpy(dtype=np.float64)

            # L1 预测层
            l1: dict[str, Any] = {"rank_ic_unit": float(spearmanr(score_arr, unit).statistic), "icir_unit": compute_icir(df, actual_scol)}
            if "prob_unb" in df.columns:
                pr = df["prob_unb"].to_numpy(dtype=np.float64)
                ece, rel = compute_ece(pr, y_unb)
                ci, cs = calibration_slope_intercept(pr, y_unb)
                auc = float(roc_auc_score(y_unb, pr))
                l1.update({
                    "log_loss_unb": float(log_loss(y_unb, np.clip(pr, 1e-15, 1 - 1e-15))),
                    "brier_unb": float(brier_score_loss(y_unb, pr)),
                    "ece_unb": ece, "cal_intercept": ci, "cal_slope": cs,
                    "auc_unb": auc, "gini_unb": 2.0 * auc - 1.0, "ks_unb": ks_statistic(pr, y_unb),
                    "reliability_unb": rel,
                })
            if all(c in df.columns for c in P5):
                p5 = df[P5].to_numpy(dtype=np.float64)
                y_idx = np.vectorize(UNIT_TO_IDX.get)(np.round(unit * 2.0) / 2.0)
                l1["rps_5state"] = float(ordered_rps(p5, unit).mean())
                l1["log_loss_5state"] = float(log_loss(y_idx, np.clip(p5, 1e-15, 1.0), labels=[0, 1, 2, 3, 4]))
            if ttype in ("UNIT", "5STATE"):
                l1["ev_rmse"] = float(np.sqrt(np.mean((score_arr - unit) ** 2)))
                l1["ev_mae"] = float(np.mean(np.abs(score_arr - unit)))

            # L2 排序与同量产品层
            top25_00 = eval_picks_ledger(select_top_pct(df, actual_scol, 0.25, 0.0), all_days)
            top25_60 = eval_picks_ledger(select_top_pct(df, actual_scol, 0.25, 0.60), all_days)
            top25_76 = eval_picks_ledger(select_top_pct(df, actual_scol, 0.25, 0.76), all_days)
            lift = compute_lift_gains(df, actual_scol, bins=10)

            lane_out["candidates"][cid] = {
                "target": ttype, "score_col": actual_scol,
                "complexity": {"models": n_mod, "seeds": n_seed, "total_fits_per_window": n_mod * n_seed, "features": nf_e if lane == "big5_early" else nf_l},
                "rows": int(len(df)), "fixtures": int(df["match_id"].nunique()),
                "l1_prediction": l1,
                "l2_top25_no_water": top25_00,
                "l2_top25_hk060": top25_60,
                "l2_top25_hk076": top25_76,
                "l2_lift_gains": lift,
            }

            # B01 五态非法概率审计
            if cid in ("B1_03_lgbm_5STATE", "B1_06_xgb_5STATE", "ENS_LGBM_XGB_5STATE_EV") and all(c in df.columns for c in P5):
                lane_out["b01_illegal_audit"][cid] = audit_illegal_5state(df, lane, cid)

            # D01 严格因果校准
            if cid in ("B1_03_lgbm_5STATE", "B1_06_xgb_5STATE", "ENS_LGBM_XGB_5STATE_EV") and all(c in df.columns for c in P5):
                lane_out["d01_calibration"][cid] = run_causal_calibration(df, lane, cid)

            # D02-D04 科学决策策略
            if cid in ("B1_03_lgbm_5STATE", "B1_06_xgb_5STATE", "ENS_LGBM_XGB_5STATE_EV", "ENS_QUAD_PURE_UNIT"):
                lane_out["d02_d04_policies"][cid] = run_decision_policies(df, lane, cid, actual_scol)
            log(f"  [{candidate_idx}/{len(candidates)}] 完成候选 {cid}（{len(df):,} 行）")

        # 市场概率基准
        if ref_df is not None:
            lane_out["market_baselines"] = build_market_baselines(ref_df, dev_meta)

        # 水位分箱与量质审计（基于 B1_03_lgbm_5STATE 与 B1_01_lgbm_UNB）
        if ref_df is not None:
            bins_hk = [0.0, 0.50, 0.60, 0.65, 0.70, 0.76, 0.85, 0.95, 1.05, 10.0]
            bin_lbls = ["<0.50", "0.50-0.60", "0.60-0.65", "0.65-0.70", "0.70-0.76", "0.76-0.85", "0.85-0.95", "0.95-1.05", ">=1.05"]
            cut = pd.cut(ref_df["hk_odds"], bins=bins_hk, labels=bin_lbls, right=False)
            water_bins = []
            for lbl in bin_lbls:
                seg = ref_df.loc[cut == lbl]
                if len(seg) == 0:
                    continue
                u = seg["unit"].to_numpy()
                wp = settlement_pnl(u, seg["hk_odds"].to_numpy())
                water_bins.append({
                    "bin": lbl, "n": int(len(seg)), "share": float(len(seg) / len(ref_df)),
                    "unit_per_pick": float(u.mean()), "water_pnl_per_pick": float(wp.mean()),
                    "push_rate": float((u == 0).mean()), "hw_rate": float((u == 0.5).mean()),
                    "hl_rate": float((u == -0.5).mean()), "mean_ev_unit": float(seg["ev_unit"].mean()),
                    "derived_star_share": float(seg["is_star"].mean()) if "is_star" in seg else 0.0,
                })
            lane_out["a05_water_bins"] = water_bins

        summary["lanes"][lane] = lane_out
        log(f"[{li}/2] 完成 {lane}（耗时 {time.perf_counter() - t_lane:.1f}s）")

    out_json = OUT_DIR / "batch4_zero_retrain_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8-sig")
    log(f"全部完成，结果已落盘至 {out_json}（总耗时 {time.perf_counter() - t0:.1f}s）")


if __name__ == "__main__":
    main()
