"""Stage 4: 补齐 H02.2 公平 2x2 交叉、H04 C类五关拦截拆解、H05 跨市场偏差与 H11 五维终表（0-fit）。

运行方式（无 sys.path.insert）：
  $env:PYTHONPATH='D:\\euro_football_pipeline_v34_h2h;D:\\euro_football_pipeline_v34_h2h\\code'
  python -B -u research/experiments/EXP-V4-V34-H2H/s4_gap_closure_and_verify.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import ctypes
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from model.core.selector import SelectorPolicy, select_official_picks
from products.policy import is_derived_corner_mask
from products.settlement import settlement_pnl

MAIN_ROOT = Path(r"D:\euro_football_pipeline")
WT_ROOT = Path(__file__).resolve().parents[3]
CACHE = WT_ROOT / "artifacts" / "m3_v34_h2h" / "cache"
OUT = WT_ROOT / "artifacts" / "m3_v34_h2h" / "p0"
P1_OUT = WT_ROOT / "artifacts" / "m3_v34_h2h" / "p1"
BOOT_B = 2000
BOOT_SEED = 20261226
CONTRACT_KEY = ["match_id", "market_key", "side_tag", "line", "is_half", "is_star"]
P5_COLS = ["p_loss", "p_half_loss", "p_push", "p_half_win", "p_win"]


def set_below_normal() -> None:
    if os.name == "nt":
        try:
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            k32.SetPriorityClass.restype = ctypes.c_int
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)
        except Exception:
            pass


def max_dd(daily_vals: np.ndarray) -> float:
    if not len(daily_vals):
        return 0.0
    cum = np.r_[0.0, np.cumsum(daily_vals, dtype=float)]
    return float(np.max(np.maximum.accumulate(cum) - cum))


def longest_neg_streak(vals: np.ndarray) -> int:
    best = cur = 0
    for v in vals:
        if v < 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def block_boot_delta(a: pd.DataFrame, b: pd.DataFrame, col: str = "unit") -> list[float]:
    da = a.groupby("sales_day")[col].sum()
    db = b.groupby("sales_day")[col].sum()
    days = sorted(set(da.index) | set(db.index))
    if not days:
        return [0.0, 0.0]
    diff = np.array([float(da.get(d, 0.0)) - float(db.get(d, 0.0)) for d in days], dtype=float)
    n = len(diff)
    rng = np.random.default_rng(BOOT_SEED)
    n_blocks = int(np.ceil(n / 7))
    starts = rng.integers(0, n, size=(BOOT_B, n_blocks))
    offs = np.arange(7)
    idx = (starts[:, :, None] + offs[None, None, :]) % n
    totals = diff[idx.reshape(BOOT_B, -1)[:, :n]].sum(axis=1)
    lo, hi = np.quantile(totals, [0.025, 0.975])
    return [round(float(lo), 3), round(float(hi), 3)]


def risk_coloss(df: pd.DataFrame) -> dict[str, float | None]:
    if df.empty:
        return {"same_day_coloss_lift": None, "same_league_day_coloss_lift": None, "same_market_day_coloss_lift": None}
    x = df.assign(is_loss=(df["unit"] < 0).astype(np.int8))
    p = float(x["is_loss"].mean())
    res: dict[str, float | None] = {}
    for name, keys in [
        ("same_day_coloss_lift", ["sales_day"]),
        ("same_league_day_coloss_lift", ["sales_day", "league"]),
        ("same_market_day_coloss_lift", ["sales_day", "market_key"]),
    ]:
        pairs = joint = 0
        for _, g in x.groupby(keys, sort=False):
            m = len(g)
            if m < 2:
                continue
            ls = int(g["is_loss"].sum())
            pairs += m * (m - 1) // 2
            joint += ls * (ls - 1) // 2
        res[name] = round(float((joint / pairs) / (p * p)), 4) if pairs and p > 0 else None
    return res


def full_metrics(df: pd.DataFrame, total_sales_days: int, total_matches: int) -> dict[str, Any]:
    if df.empty:
        return {"n": 0, "unit_total": 0.0, "water_total": 0.0}
    x = df.sort_values(["sales_day", "kickoff_utc", "match_id"], kind="mergesort").copy()
    u = x["unit"].to_numpy(float)
    w = x["water"].to_numpy(float)
    day_g = x.groupby("sales_day", sort=True)[["unit", "water"]].sum()
    du = day_g["unit"].to_numpy(float)
    dw = day_g["water"].to_numpy(float)
    day_cnt = x.groupby("sales_day").size()

    # 按自然日历连续无推单天数（不含休赛期6-7月，按有合法比赛的销售日序列计算）
    active_days = set(day_g.index)
    u_dd = max_dd(du)
    w_dd = max_dd(dw)

    # 逐季与逐月胜率
    s_u = x.groupby("season")["unit"].sum()
    s_w = x.groupby("season")["water"].sum()
    ym = x["sales_day"].str.slice(0, 7)
    m_u = x.groupby(ym)["unit"].sum()
    m_w = x.groupby(ym)["water"].sum()
    lg_u = x.groupby("league")["unit"].sum()

    # 工作日 vs 周末
    wd = pd.to_datetime(x["sales_day"]).dt.dayofweek
    is_wknd = wd >= 5
    wd_u = float(x.loc[~is_wknd, "unit"].mean()) if (~is_wknd).any() else np.nan
    wk_u = float(x.loc[is_wknd, "unit"].mean()) if is_wknd.any() else np.nan

    mc = x["mcat"].astype(str).str.lower()
    out: dict[str, Any] = {
        "n": int(len(x)),
        "unbeaten_rate": round(float(x["y_unb"].mean()), 4),
        "black_rate": round(float(np.isclose(u, -1.0).mean()), 4),
        "state_fl_rate": round(float(np.isclose(u, -1.0).mean()), 4),
        "state_hl_rate": round(float(np.isclose(u, -0.5).mean()), 4),
        "state_push_rate": round(float(np.isclose(u, 0.0).mean()), 4),
        "state_hw_rate": round(float(np.isclose(u, 0.5).mean()), 4),
        "state_fw_rate": round(float(np.isclose(u, 1.0).mean()), 4),
        "unit_total": round(float(u.sum()), 2),
        "unit_per_pick": round(float(u.mean()), 4),
        "water_total": round(float(w.sum()), 3),
        "water_per_pick": round(float(w.mean()), 4),
        "max_dd_unit": round(u_dd, 2),
        "max_dd_water": round(w_dd, 3),
        "unit_over_maxdd": round(float(u.sum() / u_dd), 2) if u_dd > 0 else None,
        "water_over_maxdd_water": round(float(w.sum() / w_dd), 2) if w_dd > 0 else None,
        "max_daily_loss_unit": round(float(max(0.0, -du.min())), 2),
        "max_daily_loss_water": round(float(max(0.0, -dw.min())), 3),
        "p95_daily_loss_unit": round(float(np.quantile(np.maximum(0.0, -du), 0.95)), 2),
        "longest_black_streak": int(longest_neg_streak(u)),
        "longest_losing_sales_days": int(longest_neg_streak(du)),
        "pos_seasons_unit": f"{int((s_u > 0).sum())}/{len(s_u)}",
        "pos_seasons_water": f"{int((s_w > 0).sum())}/{len(s_w)}",
        "pos_month_share_unit": round(float((m_u > 0).mean()), 4),
        "worst_month_unit": round(float(m_u.min()), 2),
        "worst_month_water": round(float(m_w.min()), 3),
        "pos_leagues_unit": f"{int((lg_u > 0).sum())}/{len(lg_u)}",
        "unique_matches": int(x["match_id"].nunique()),
        "match_coverage_rate": round(float(x["match_id"].nunique() / max(1, total_matches)), 4),
        "active_sales_days": int(len(active_days)),
        "active_sales_day_share": round(float(len(active_days) / max(1, total_sales_days)), 4),
        "picks_per_day_p50": round(float(day_cnt.quantile(0.5)), 2),
        "picks_per_day_p90": round(float(day_cnt.quantile(0.9)), 2),
        "picks_per_day_max": int(day_cnt.max()),
        "workday_unit_per_pick": round(wd_u, 4) if np.isfinite(wd_u) else None,
        "weekend_unit_per_pick": round(wk_u, 4) if np.isfinite(wk_u) else None,
        "mean_hk_odds": round(float(x["hk_odds"].mean()), 4),
        "goal_share": round(float(mc.eq("goal").mean()), 4),
        "corner_share": round(float(mc.eq("corner").mean()), 4),
        "card_share": round(float(mc.eq("card").mean()), 4),
    }
    out.update(risk_coloss(x))
    return out


def active_no_pick_streaks(all_sales_days: list[str], picked_days: set[str]) -> tuple[int, float]:
    """在有合法比赛的销售日序列上统计连续无推单销售日长度（排除休赛期空白）。"""
    streaks: list[int] = []
    cur = 0
    for d in sorted(all_sales_days):
        if d in picked_days:
            if cur > 0:
                streaks.append(cur)
                cur = 0
        else:
            cur += 1
    if cur > 0:
        streaks.append(cur)
    return (max(streaks) if streaks else 0, round(float(np.mean(streaks)), 2) if streaks else 0.0)


def select_v4_causal(
    df: pd.DataFrame,
    gate: float,
    cap: int | None,
    use_q25: bool,
    causal_live: bool,
    score_col: str = "ev_unit",
    floor: float = 0.02,
    return_trace: bool = False,
) -> tuple[pd.DataFrame, dict[Any, float]] | pd.DataFrame:
    """权威 Track S / Final Val 对齐因果选单（修复单键 tuple bug，Early 按 sales_day、Live 按逐波）。"""
    sub = df.copy()
    if "legal_mask" in sub.columns:
        sub = sub.loc[sub["legal_mask"] > 0]
    sub = sub.loc[sub["hk_odds"] >= gate].copy()
    wave_keys = ["sales_day", "kickoff_utc"] if causal_live else ["sales_day"]

    # 波内先按评分降序同场去重
    sub = sub.sort_values(
        [*wave_keys, score_col, "match_id", "market_key", "side_tag"],
        ascending=[*([True] * len(wave_keys)), False, True, True, True],
        kind="mergesort",
    )
    best = sub.drop_duplicates([*wave_keys, "match_id"], keep="first").copy()

    # 构建所有波次键（按时间顺序）
    all_waves = (
        df[wave_keys].drop_duplicates().sort_values(wave_keys, kind="mergesort")
        .itertuples(index=False, name=None)
    )
    best_groups: dict[Any, pd.DataFrame] = {}
    for k, g in best.groupby(wave_keys, sort=False):
        kk = k if len(wave_keys) > 1 else (k[0] if isinstance(k, tuple) else k)
        best_groups[kk] = g

    hist: list[float] = []
    q_trace: dict[Any, float] = {}
    picked_parts: list[pd.DataFrame] = []
    day_used: dict[str, int] = {}

    for wk in all_waves:
        key = wk if len(wave_keys) > 1 else wk[0]
        day = wk[0]
        if use_q25 and hist:
            thresh = max(floor, float(np.quantile(hist, 0.25)))
        else:
            thresh = floor
        q_trace[key] = thresh

        g = best_groups.get(key)
        if g is not None and not g.empty:
            cand = g.loc[g[score_col] > thresh]
            if not cand.empty:
                cand = cand.sort_values(
                    [score_col, "match_id", "market_key", "side_tag"],
                    ascending=[False, True, True, True],
                    kind="mergesort",
                )
                if cap is None:
                    take = cand
                else:
                    rem = max(0, cap - day_used.get(day, 0))
                    take = cand.head(rem)
                    day_used[day] = day_used.get(day, 0) + len(take)
                if not take.empty:
                    picked_parts.append(take)
            # 严格把本波所有大于 floor 的每场最高分追加进历史池（未受 q25 截断污染）
            pos = g.loc[g[score_col] > floor, score_col].to_numpy(dtype=float)
            if len(pos):
                hist.extend(pos.tolist())

    res = pd.concat(picked_parts, ignore_index=True) if picked_parts else best.iloc[:0].copy()
    return (res, q_trace) if return_trace else res


def select_v34_official(df: pd.DataFrame, active: dict[str, Any], lane: str) -> pd.DataFrame:
    work = df.copy()
    if lane == "early":
        work = work.loc[~is_derived_corner_mask(work)].copy()
        pol = SelectorPolicy(
            regular_threshold=1.85,
            min_season_round=5,
            min_hk=0.76,
            pool="all_20",
            watchlist=frozenset(active["watchlist_only_markets"]),
        )
    else:
        pol = SelectorPolicy(
            regular_threshold=1.82,
            min_season_round=5,
            min_hk=0.76,
            pool="all_20",
            watchlist=frozenset(active["watchlist_only_markets"]),
            market_regular_thresholds=dict(active["live_market_regular_thresholds"]),
        )
    return select_official_picks(work, score_col="v34_score_zpen", policy=pol)


def run_h02_fair_factorial(
    e34: pd.DataFrame,
    e4: pd.DataFrame,
    l34: pd.DataFrame,
    lj4: pd.DataFrame,
    active: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """H02.2 公平同尺度因果适配 2x2 交叉实验（Early 19:00 与 Live J1 共同报价时点）。"""
    rows: list[dict[str, Any]] = []
    effects: dict[str, Any] = {}
    wl = frozenset(active["watchlist_only_markets"])

    specs = [
        ("EARLY_1900_COMMON_POOL", e34, e4, True, 0.70, 5),
        ("LIVE_J1_COMMON_CLOCK", l34, lj4, False, 0.60, 5),
    ]
    for track_name, d34, d4, is_early, v4_gate, cap in specs:
        # 严格对齐共同合约键
        common_k = d4[CONTRACT_KEY].merge(d34[CONTRACT_KEY].drop_duplicates(), on=CONTRACT_KEY, how="inner")
        m34 = d34.merge(common_k, on=CONTRACT_KEY, how="inner", validate="one_to_one")
        m4 = d4.merge(common_k, on=CONTRACT_KEY, how="inner", validate="one_to_one")
        # 补齐 round_no 列名一致
        if "round_no" not in m4.columns:
            m4["round_no"] = pd.to_numeric(m4["season_round"], errors="coerce")
        total_days = int(m4["sales_day"].nunique())
        total_matches = int(m4["match_id"].nunique())

        # === 单元 A: V3.4 模型 + V3.4 现役策略 ===
        picks_A = select_v34_official(m34, active, "early" if is_early else "live")

        # === 单元 D: V4 模型 + V4 因果策略（Early 批量 / Live 严格逐波因果）===
        picks_D = select_v4_causal(m4, gate=v4_gate, cap=cap, use_q25=True, causal_live=(not is_early))

        # === 单元 B: V3.4 模型 + V4 同尺度公平因果策略 ===
        # 公平同尺度适配：在 V4 同水门池内，仅用此前历史已发生波次/日每场最高分，
        # 先映射出与 V4 历史 `ev > 0.02` 覆盖率等价的因果正期望基底 `floor_t`（避免把 0.02 硬套给 V3.4 标准化分），
        # 再在达基底的 V3.4 历史每场最高分中按完全相同的 25% 分位算 `q25_t` + Cap 5（Live 严格逐波因果）！
        wave_keys = ["sales_day"] if is_early else ["sales_day", "kickoff_utc"]
        sub4_g = m4.loc[(m4["legal_mask"] > 0) & (m4["hk_odds"] >= v4_gate)].sort_values(
            [*wave_keys, "ev_unit", "match_id", "market_key", "side_tag"],
            ascending=[*([True] * len(wave_keys)), False, True, True, True],
            kind="mergesort",
        ).drop_duplicates([*wave_keys, "match_id"], keep="first")
        sub34_g = m34.loc[m34["hk_odds"] >= v4_gate].sort_values(
            [*wave_keys, "v34_score_zpen", "match_id", "market_key", "side_tag"],
            ascending=[*([True] * len(wave_keys)), False, True, True, True],
            kind="mergesort",
        ).drop_duplicates([*wave_keys, "match_id"], keep="first")

        g4_map = {(k if len(wave_keys) > 1 else (k[0] if isinstance(k, tuple) else k)): g for k, g in sub4_g.groupby(wave_keys, sort=False)}
        g34_map = {(k if len(wave_keys) > 1 else (k[0] if isinstance(k, tuple) else k)): g for k, g in sub34_g.groupby(wave_keys, sort=False)}
        waves_all = list(m4[wave_keys].drop_duplicates().sort_values(wave_keys, kind="mergesort").itertuples(index=False, name=None))

        hist_v4_n = 0
        hist_v4_pos_n = 0
        hist_v34_all: list[float] = []
        hist_v34_pos: list[float] = []
        b_parts: list[pd.DataFrame] = []
        day_used_b: dict[str, int] = {}
        for wk in waves_all:
            key = wk if len(wave_keys) > 1 else wk[0]
            day = wk[0]
            # 因果基底：按历史上 V4 `ev > 0.02` 占全部每场最高分的比例 p_pos，映射 V3.4 历史对应分位
            if hist_v4_n >= 30 and len(hist_v34_all) >= 30:
                p_pos = min(0.99, max(0.05, hist_v4_pos_n / hist_v4_n))
                floor_v34 = float(np.quantile(hist_v34_all, 1.0 - p_pos))
            else:
                floor_v34 = 0.0
            thresh_b = max(floor_v34, float(np.quantile(hist_v34_pos, 0.25))) if len(hist_v34_pos) >= 20 else floor_v34
            g34 = g34_map.get(key)
            if g34 is not None and not g34.empty:
                cand = g34.loc[g34["v34_score_zpen"] > thresh_b].sort_values(
                    ["v34_score_zpen", "match_id", "market_key", "side_tag"],
                    ascending=[False, True, True, True],
                    kind="mergesort",
                )
                rem = max(0, cap - day_used_b.get(day, 0))
                take = cand.head(rem)
                if not take.empty:
                    b_parts.append(take)
                    day_used_b[day] = day_used_b.get(day, 0) + len(take)
                scores_now = g34["v34_score_zpen"].to_numpy(float)
                hist_v34_all.extend(scores_now.tolist())
                pos_now = scores_now[scores_now > floor_v34]
                if len(pos_now):
                    hist_v34_pos.extend(pos_now.tolist())
            g4 = g4_map.get(key)
            if g4 is not None and not g4.empty:
                hist_v4_n += len(g4)
                hist_v4_pos_n += int((g4["ev_unit"] > 0.02).sum())
        picks_B = pd.concat(b_parts, ignore_index=True) if b_parts else sub34_g.iloc[:0].copy()

        # === 单元 C: V4 模型 + V3.4 同尺度公平因果策略 ===
        # 在完全相同的 V3.4 资格池内（R5+、hk>=0.76、剔除 6 观察玩法、Early 停推算角、无日 Cap），
        # 按严格前向因果历史选单率（此前所有已发生销售日中 V3.4 现役选单占合规场次的比例），映射 V4 当日每场最高分的因果门槛！
        def v34_elig(df_in: pd.DataFrame) -> pd.DataFrame:
            e = df_in.loc[df_in["round_no"].ge(5) & df_in["hk_odds"].ge(0.76)].copy()
            e = e.loc[~e["market"].astype(str).isin(wl)]
            if is_early:
                e = e.loc[~is_derived_corner_mask(e)]
            return e

        e4_elig = v34_elig(m4)
        e4_best = e4_elig.sort_values(
            ["sales_day", "ev_unit", "match_id", "market_key", "side_tag"],
            ascending=[True, False, True, True, True],
            kind="mergesort",
        ).drop_duplicates(["sales_day", "match_id"], keep="first")
        e34_elig_matches = v34_elig(m34).groupby("sales_day")["match_id"].nunique().to_dict()
        a_day_cnt = picks_A.groupby("sales_day").size().to_dict()

        hist_v4_elig_scores: list[float] = []
        hist_a_picks = 0
        hist_elig_matches = 0
        c_parts: list[pd.DataFrame] = []
        # 按销售日严格因果滚动标定（首 30 场冷启动使用默认覆盖率 0.15/0.25 或前向累积）
        default_rate = 0.15 if is_early else 0.28
        for day, g4d in e4_best.groupby("sales_day", sort=True):
            if hist_elig_matches >= 100 and len(hist_v4_elig_scores) >= 100:
                rate = min(0.85, max(0.03, hist_a_picks / hist_elig_matches))
                cut = float(np.quantile(hist_v4_elig_scores, 1.0 - rate))
            elif len(hist_v4_elig_scores) >= 30:
                cut = float(np.quantile(hist_v4_elig_scores, 1.0 - default_rate))
            else:
                cut = 0.12 if is_early else 0.09
            take = g4d.loc[g4d["ev_unit"] >= cut]
            if not take.empty:
                c_parts.append(take)
            hist_v4_elig_scores.extend(g4d["ev_unit"].to_numpy(float).tolist())
            hist_a_picks += int(a_day_cnt.get(day, 0))
            hist_elig_matches += int(e34_elig_matches.get(day, 0))
        picks_C = pd.concat(c_parts, ignore_index=True) if c_parts else e4_best.iloc[:0].copy()

        cells = {
            "A": ("V34", "V34_official_policy", picks_A),
            "B": ("V34", "V4_causal_q25_cap5_same_scale", picks_B),
            "C": ("V4_DUAL_eq", "V34_elig_causal_rate_matched", picks_C),
            "D": ("V4_DUAL_eq", "V4_causal_q25_cap5", picks_D),
        }
        cell_stats: dict[str, dict[str, Any]] = {}
        for cid, (mod, pol, df_p) in cells.items():
            st = full_metrics(df_p, total_days, total_matches)
            cell_stats[cid] = st
            rows.append({
                "track": track_name,
                "cell": cid,
                "model": mod,
                "policy": pol,
                "comparison_status": "FAIR_CAUSAL_SAME_SCALE_SAME_CLOCK",
                **st,
            })

        # 因子分解 + 7 日块 Bootstrap 95% CI
        def pair_eff(df1: pd.DataFrame, df2: pd.DataFrame) -> dict[str, Any]:
            return {
                "delta_n": int(len(df1) - len(df2)),
                "delta_unit": round(float(df1["unit"].sum() - df2["unit"].sum()), 2),
                "delta_unit_ci95": block_boot_delta(df1, df2, "unit"),
                "delta_water": round(float(df1["water"].sum() - df2["water"].sum()), 3),
                "delta_water_ci95": block_boot_delta(df1, df2, "water"),
                "delta_unit_per_pick": round(float(df1["unit"].mean() - df2["unit"].mean()), 4),
                "delta_water_per_pick": round(float(df1["water"].mean() - df2["water"].mean()), 4),
            }

        # 交互项 D - C - B + A 按日聚合做块 Bootstrap
        days_all = sorted(set(picks_A["sales_day"]) | set(picks_B["sales_day"]) | set(picks_C["sales_day"]) | set(picks_D["sales_day"]))
        def inter_ci(col: str) -> tuple[float, list[float]]:
            s = [p.groupby("sales_day")[col].sum() for p in (picks_D, picks_C, picks_B, picks_A)]
            vec = np.array([float(s[0].get(d, 0.0) - s[1].get(d, 0.0) - s[2].get(d, 0.0) + s[3].get(d, 0.0)) for d in days_all])
            n = len(vec)
            rng = np.random.default_rng(BOOT_SEED)
            nb = int(np.ceil(n / 7))
            idx = ((rng.integers(0, n, size=(BOOT_B, nb))[:, :, None] + np.arange(7)[None, None, :]) % n).reshape(BOOT_B, -1)[:, :n]
            tot = vec[idx].sum(axis=1)
            return round(float(vec.sum()), 3), [round(float(np.quantile(tot, 0.025)), 3), round(float(np.quantile(tot, 0.975)), 3)]

        iu, iu_ci = inter_ci("unit")
        iw, iw_ci = inter_ci("water")
        effects[track_name] = {
            "B_minus_A_policy_effect_on_v34": pair_eff(picks_B, picks_A),
            "C_minus_A_model_effect_on_v34_policy": pair_eff(picks_C, picks_A),
            "D_minus_C_policy_effect_on_v4": pair_eff(picks_D, picks_C),
            "D_minus_B_model_effect_on_v4_policy": pair_eff(picks_D, picks_B),
            "D_minus_A_total_system_diff": pair_eff(picks_D, picks_A),
            "interaction_D_minus_C_minus_B_plus_A": {
                "unit": iu, "unit_ci95": iu_ci, "water": iw, "water_ci95": iw_ci,
            },
        }
    effects["LIVE_STRICT_T20_2X2"] = {"status": "BLOCKED", "reason": "缺失 V3.4 31 窗逐窗冻结权重，严禁用现役单套包回推历史 Dev"}
    return pd.DataFrame(rows), effects


def run_h04_c_rejection_gates(
    e34: pd.DataFrame,
    e4: pd.DataFrame,
    l34: pd.DataFrame,
    lj4: pd.DataFrame,
    t204: pd.DataFrame,
    active: dict[str, Any],
) -> dict[str, Any]:
    """H04 C 类（仅 V3.4 选中、V4 未选的场次）逐单精确 5 关拦截归因。"""
    results: dict[str, Any] = {}
    configs = [
        ("early_P19_g0.70", e34, e4, "early", 0.70, 5, False),
        ("early_P11_g0.65", e34, e4, "early", 0.65, 3, False),
        ("live_j1_P19_g0.60", l34, lj4, "live", 0.60, 5, True),
        ("live_t20_P19_g0.60_cross_clock", l34, t204, "live", 0.60, 5, True),
        ("live_t20_P11_g0.60_cross_clock", l34, t204, "live", 0.60, 3, True),
        ("live_t20_P19_g0.76_cross_clock", l34, t204, "live", 0.76, 5, True),
    ]
    for name, d34, d4, lane, gate, cap, causal_live in configs:
        p34 = select_v34_official(d34, active, lane)
        p4, q_trace = select_v4_causal(d4, gate=gate, cap=cap, use_q25=True, causal_live=causal_live, return_trace=True)
        m4_picked = set(p4["match_id"].unique())
        c_rows = p34.loc[~p34["match_id"].isin(m4_picked)].copy()

        # 按 V4 选单流程，为每一场 C 类判断它停在哪一关
        d4_by_match = {int(mid): g for mid, g in d4.groupby("match_id", sort=False)}
        # 每日/每波前已用 Cap（用于区分波次耗尽 vs 同波排名超 Cap）
        p4_day_wave_cnt = p4.groupby(["sales_day", "kickoff_utc"]).size().to_dict() if causal_live else {}
        p4_day_cnt = p4.groupby("sales_day").size().to_dict()
        # 计算当日各波之前已消耗的 cap
        day_waves_sorted: dict[str, list[Any]] = {}
        if causal_live:
            for day, g in p4.groupby("sales_day"):
                day_waves_sorted[day] = sorted(g["kickoff_utc"].unique())

        reasons: list[str] = []
        for r in c_rows.itertuples(index=False):
            mid = int(r.match_id)
            g = d4_by_match.get(mid)
            if g is None or g.empty or not (g["legal_mask"] > 0).any():
                reasons.append("1_absent_or_illegal_in_v4_pool")
                continue
            g_leg = g.loc[g["legal_mask"] > 0]
            g_hk = g_leg.loc[g_leg["hk_odds"] >= gate]
            if g_hk.empty:
                reasons.append("2_blocked_by_water_gate")
                continue
            best_ev = float(g_hk["ev_unit"].max())
            if best_ev <= 0.02:
                reasons.append("3a_blocked_by_ev_le_0.02")
                continue
            day = str(g_hk["sales_day"].iloc[0])
            ko = g_hk["kickoff_utc"].iloc[0]
            q_key = (day, ko) if causal_live else day
            q_val = q_trace.get(q_key, 0.02)
            if best_ev <= q_val:
                reasons.append("3b_blocked_by_q25_threshold")
                continue
            # 通过了水门和 q25 却没进 p4 -> 必然被 Cap 截断；区分早波耗尽 vs 同波/同日排名不足
            if causal_live:
                used_before = sum(
                    cnt for (d_k, ko_k), cnt in p4_day_wave_cnt.items()
                    if d_k == day and ko_k < ko
                )
                if used_before >= cap:
                    reasons.append("4a_blocked_by_earlier_wave_cap_exhausted")
                else:
                    reasons.append("4b_blocked_by_same_wave_rank_cap")
            else:
                reasons.append("4_blocked_by_daily_cap_rank")

        c_rows["v4_reject_gate"] = reasons
        breakdown = {}
        for gate_name, grp in c_rows.groupby("v4_reject_gate"):
            breakdown[gate_name] = {
                "n": int(len(grp)),
                "share": round(float(len(grp) / max(1, len(c_rows))), 4),
                "v34_unit_total": round(float(grp["unit"].sum()), 2),
                "v34_unit_per_pick": round(float(grp["unit"].mean()), 4),
                "v34_water_total": round(float(grp["water"].sum()), 3),
                "v34_water_per_pick": round(float(grp["water"].mean()), 4),
                "v34_unbeaten_rate": round(float(grp["y_unb"].mean()), 4),
                "card_share": round(float(grp["mcat"].astype(str).str.lower().eq("card").mean()), 4),
            }
        results[name] = {
            "c_total_n": int(len(c_rows)),
            "c_total_v34_unit": round(float(c_rows["unit"].sum()), 2),
            "c_total_v34_water": round(float(c_rows["water"].sum()), 3),
            "gates": breakdown,
        }
    return results


def run_h11_clean_scorecard(
    e34: pd.DataFrame,
    e4: pd.DataFrame,
    l34: pd.DataFrame,
    t204: pd.DataFrame,
    active: dict[str, Any],
) -> pd.DataFrame:
    """修复 Early 批量口径并补齐五维完整产品竞争力计分卡。"""
    p_e34 = select_v34_official(e34, active, "early")
    p_e4_p11 = select_v4_causal(e4, gate=0.65, cap=3, use_q25=True, causal_live=False)
    p_e4_p19 = select_v4_causal(e4, gate=0.70, cap=5, use_q25=True, causal_live=False)

    p_l34 = select_v34_official(l34, active, "live")
    p_l4_p11 = select_v4_causal(t204, gate=0.60, cap=3, use_q25=True, causal_live=True)
    p_l4_p19_60 = select_v4_causal(t204, gate=0.60, cap=5, use_q25=True, causal_live=True)
    p_l4_p19_76 = select_v4_causal(t204, gate=0.76, cap=5, use_q25=True, causal_live=True)

    # 硬锚点自校验
    assert len(p_e34) == 714 and abs(p_e34["unit"].sum() - 166.0) < 1e-6
    assert len(p_l34) == 1382 and abs(p_l34["unit"].sum() - 287.5) < 1e-6
    assert len(p_e4_p19) == 1841 and abs(p_e4_p19["unit"].sum() - 353.0) < 1e-6
    assert len(p_l4_p19_60) == 1848 and abs(p_l4_p19_60["unit"].sum() - 328.0) < 1e-6

    # 计算早临重复推荐比例（对 Live 方案计算与同代 Early 方案的同场/同合约重合率）
    def early_live_overlap(early_df: pd.DataFrame, live_df: pd.DataFrame) -> tuple[float, float]:
        em = set(early_df["match_id"].unique())
        lm = set(live_df["match_id"].unique())
        same_m = len(em & lm) / max(1, len(lm))
        ek = set(zip(early_df["match_id"], early_df["market_key"], early_df["side_tag"]))
        lk = set(zip(live_df["match_id"], live_df["market_key"], live_df["side_tag"]))
        same_c = len(ek & lk) / max(1, len(lk))
        return round(same_m, 4), round(same_c, 4)

    e34_l34_ov = early_live_overlap(p_e34, p_l34)
    e4_l4_p19_ov = early_live_overlap(p_e4_p19, p_l4_p19_60)
    e4_l4_p11_ov = early_live_overlap(p_e4_p11, p_l4_p11)
    e4_l4_p76_ov = early_live_overlap(p_e4_p19, p_l4_p19_76)

    e_days = sorted(e4["sales_day"].unique())
    l_days = sorted(t204["sales_day"].unique())
    e_matches = int(e4["match_id"].nunique())
    l_matches = int(t204["match_id"].nunique())

    items = [
        ("Early", "V3.4_Early_Active", p_e34, e_days, e_matches, (None, None), "19:00批量/无Cap"),
        ("Early", "V4_Early_P11_g0.65", p_e4_p11, e_days, e_matches, (None, None), "19:00批量/Cap3+q25"),
        ("Early", "V4_Early_P19_g0.70", p_e4_p19, e_days, e_matches, (None, None), "19:00批量/Cap5+q25"),
        ("Live", "V3.4_Live_J1_Proxy", p_l34, l_days, l_matches, e34_l34_ov, "J1代理/无Cap"),
        ("Live", "V4_Live_T20_P11_g0.60", p_l4_p11, l_days, l_matches, e4_l4_p11_ov, "严格T-20逐波因果/Cap3+q25"),
        ("Live", "V4_Live_T20_P19_g0.60", p_l4_p19_60, l_days, l_matches, e4_l4_p19_ov, "严格T-20逐波因果/Cap5+q25"),
        ("Live", "V4_Live_T20_P19_g0.76", p_l4_p19_76, l_days, l_matches, e4_l4_p76_ov, "严格T-20逐波因果/Cap5+q25"),
    ]
    rows = []
    for lane, name, df_p, all_days, tot_m, (ov_m, ov_c), clock_note in items:
        st = full_metrics(df_p, len(all_days), tot_m)
        max_np, mean_np = active_no_pick_streaks(all_days, set(df_p["sales_day"].unique()))
        st.update({
            "lane": lane,
            "product": name,
            "clock_and_policy": clock_note,
            "max_no_pick_sales_days": max_np,
            "mean_no_pick_sales_days": mean_np,
            "early_live_same_match_overlap": ov_m,
            "early_live_same_contract_overlap": ov_c,
        })
        rows.append(st)
    return pd.DataFrame(rows)


def run_h05_cross_market_gap(e4: pd.DataFrame, t204: pd.DataFrame) -> dict[str, Any]:
    """H05.1 定量测量相同高 EV 区间内三大市场（goal/corner/card）的真实期望极差与截距偏差。"""
    out: dict[str, Any] = {}
    for label, df in [("early_v4", e4), ("live_t20_v4", t204)]:
        bands = [(0.05, 0.10), (0.10, 0.15), (0.15, 1.0)]
        b_res = {}
        for lo, hi in bands:
            sub = df.loc[(df["ev_unit"] >= lo) & (df["ev_unit"] < hi)]
            m_stats = {}
            for mcat in ("goal", "corner", "card"):
                g = sub.loc[sub["mcat"].astype(str).str.lower().eq(mcat)]
                if len(g):
                    m_stats[mcat] = {
                        "n": int(len(g)),
                        "pred_ev": round(float(g["ev_unit"].mean()), 4),
                        "actual_unit": round(float(g["unit"].mean()), 4),
                        "bias": round(float(g["unit"].mean() - g["ev_unit"].mean()), 4),
                        "actual_water": round(float(g["water"].mean()), 4),
                        "unbeaten": round(float(g["y_unb"].mean()), 4),
                    }
            if len(m_stats) == 3:
                vals = [v["actual_unit"] for v in m_stats.values()]
                m_stats["cross_market_actual_unit_spread"] = round(float(max(vals) - min(vals)), 4)
            b_res[f"[{lo:.2f},{hi:.2f})"] = m_stats
        out[label] = b_res
    return out


def main() -> None:
    set_below_normal()
    t0 = time.perf_counter()
    print("[0/4] 开始 Stage 4：补齐 H02.2 公平2x2交叉 / H04 C类五关拆解 / H05 跨市场偏差 / H11 五维终表", flush=True)
    active = json.loads((MAIN_ROOT / "model/registry/deployments/active.json").read_text(encoding="utf-8-sig"))
    e34 = pd.read_parquet(CACHE / "v34_early_full_oof.parquet")
    l34 = pd.read_parquet(CACHE / "v34_live_j1_full_oof.parquet")
    e4 = pd.read_parquet(CACHE / "v4_early_dual_oof.parquet")
    lj4 = pd.read_parquet(CACHE / "v4_live_j1_dual_oof.parquet")
    t204 = pd.read_parquet(CACHE / "v4_live_t20_dual_oof.parquet")
    for d in (e34, l34, e4, lj4, t204):
        d["match_id"] = pd.to_numeric(d["match_id"], errors="raise").astype(np.int64)
        d["kickoff_utc"] = pd.to_datetime(d["kickoff_utc"], utc=True, format="mixed")

    h02_df, h02_eff = run_h02_fair_factorial(e34, e4, l34, lj4, active)
    h02_df.to_csv(OUT / "h02_fair_factorial_2x2.csv", index=False, encoding="utf-8-sig")
    (OUT / "h02_fair_factorial_effects.json").write_text(json.dumps(h02_eff, ensure_ascii=False, indent=2), encoding="utf-8-sig")
    print(f"[1/4] H02.2 公平 2x2 交叉完成 ({time.perf_counter()-t0:.1f}s)", flush=True)

    h04_gates = run_h04_c_rejection_gates(e34, e4, l34, lj4, t204, active)
    (OUT / "h04_c_rejection_gates.json").write_text(json.dumps(h04_gates, ensure_ascii=False, indent=2), encoding="utf-8-sig")
    print(f"[2/4] H04 C类五关拦截拆解完成 ({time.perf_counter()-t0:.1f}s)", flush=True)

    h11_df = run_h11_clean_scorecard(e34, e4, l34, t204, active)
    h11_df.to_csv(OUT / "h11_five_dim_scorecard_clean.csv", index=False, encoding="utf-8-sig")
    print(f"[3/4] H11 精确五维计分卡完成 ({time.perf_counter()-t0:.1f}s)", flush=True)

    h05_gap = run_h05_cross_market_gap(e4, t204)
    (P1_OUT / "h05_cross_market_spread.json").write_text(json.dumps(h05_gap, ensure_ascii=False, indent=2), encoding="utf-8-sig")
    print(f"[4/4] H05 跨市场偏差与全部补口完成！总耗时 {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
