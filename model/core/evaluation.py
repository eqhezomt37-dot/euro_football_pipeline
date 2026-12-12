"""统一命中率三口径、分位单调性与 10,000 次蒙特卡洛置换检验评估模块。"""
from __future__ import annotations

import math
import hashlib
import json
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr


def build_candidate_id(df: pd.DataFrame) -> pd.Series:
    """按比赛、盘口、方向与报价口径生成稳定候选键，并拒绝无法区分的重复候选。"""
    match_col = "fixture_id" if "fixture_id" in df else "match_id" if "match_id" in df else None
    if match_col is None:
        raise ValueError("候选键至少需要 fixture_id 或 match_id")
    if df[match_col].isna().any() or df[match_col].astype(str).str.strip().eq("").any():
        raise ValueError(f"{match_col} 存在空值，无法生成候选键")
    market_col = "market_key" if "market_key" in df else "market" if "market" in df else None
    if market_col is None and not {"mcat", "kind"}.issubset(df.columns):
        raise ValueError("候选键至少需要 market_key、market 或 mcat+kind")
    side_col = next((c for c in ("side_tag", "side", "option") if c in df), None)
    if side_col is None and df.duplicated([match_col, "pair_id"] if "pair_id" in df else [match_col]).any():
        raise ValueError("缺少 side_tag/side/option，且同场同 pair_id 存在重复行，无法唯一识别候选")
    identities = [c for c in ("fixture_id", "match_id") if c in df]
    if market_col:
        identities.append(market_col)
    elif {"mcat", "kind"}.issubset(df.columns):
        identities.extend(("mcat", "kind"))
    identities.extend(c for c in ("is_half", "period", side_col, "line", "pair_id") if c and c in df)
    for c in ("timing_basis", "quote_basis"):
        if c in df:
            identities.append(c)

    def normalize(value):
        if pd.isna(value):
            return None
        if isinstance(value, (np.integer, np.floating)):
            return value.item()
        if isinstance(value, pd.Timestamp):
            return value.isoformat()
        return str(value)

    key_values = df[identities].copy()
    # 优先字段的单元格为空时，按约定的旧字段别名补齐该身份维度。
    for canonical, aliases in ((market_col, ("market_key", "market")), (side_col, ("side_tag", "side", "option"))):
        if canonical:
            available = [c for c in aliases if c in df]
            if len(available) > 1:
                key_values[canonical] = df[available].bfill(axis=1).iloc[:, 0]
            if canonical == market_col and {"mcat", "kind"}.issubset(df.columns):
                fallback_market = df["mcat"].astype("string").str.cat(df["kind"].astype("string"), sep="|")
                key_values[canonical] = key_values[canonical].where(key_values[canonical].notna(), fallback_market)
    packed = key_values.apply(lambda row: json.dumps([normalize(v) for v in row], ensure_ascii=False,
                                                        separators=(",", ":")), axis=1)
    result = packed.map(lambda value: "cand_" + hashlib.sha256(value.encode("utf-8")).hexdigest())
    if result.duplicated().any():
        raise ValueError("候选身份字段无法区分重复行，candidate_id 不唯一")
    return result


def merge_paired_candidates(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    *,
    left_score_col: str,
    right_score_col: str,
    right_score_name: str | None = None,
) -> pd.DataFrame:
    """按唯一候选键一对一合并，并校验方向、盘口、报价与结算合同一致。"""
    left, right = left_df.copy(), right_df.copy()
    for frame in (left, right):
        if "candidate_id" not in frame:
            frame["candidate_id"] = build_candidate_id(frame)
        if frame["candidate_id"].isna().any() or frame["candidate_id"].duplicated().any():
            raise ValueError("candidate_id 存在空值或重复值，不能执行一对一配对")
    contracts = [c for c in ("fixture_id", "match_id", "market_key", "market", "mcat", "kind", "is_half",
                              "period", "target_team", "side_tag", "side", "option", "line", "exec_line",
                              "hk_odds", "exec_hk", "price_origin", "pair_id", "quote_id",
                              "quote_time", "quote_basis", "timing_basis", "y_unb", "y_win", "unit")
                 if c in left and c in right]
    right_name = right_score_name or (f"{right_score_col}_right" if right_score_col == left_score_col else right_score_col)
    right_part = right[["candidate_id", right_score_col, *contracts]].rename(
        columns={right_score_col: right_name, **{c: f"__right_{c}" for c in contracts}}
    )
    merged = pd.merge(left, right_part, on="candidate_id", how="inner", validate="one_to_one")
    for col in contracts:
        a, b = merged[col], merged[f"__right_{col}"]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            equal = pd.Series(np.isclose(a.to_numpy(float), b.to_numpy(float), atol=1e-9, rtol=0.0, equal_nan=True), index=merged.index)
        else:
            equal = a.eq(b) | (a.isna() & b.isna())
        if not bool(equal.all()):
            raise ValueError(f"候选 {col} 合同不一致，拒绝配对合并")
        merged = merged.drop(columns=f"__right_{col}")
    return merged


def hit_stats(p: pd.DataFrame) -> tuple[int, float, float, float]:
    """返回 (样本数, 不败率%, 去走胜率%, 纯赢盘率%)。"""
    if len(p) == 0:
        return (0, 0.0, 0.0, 0.0)
    unb = float(p["y_unb"].mean() * 100.0)
    win = float(p["y_win"].mean() * 100.0)
    dec = p[p["y_push"] == 0]
    w_dec = float(dec["y_win"].mean() * 100.0) if len(dec) > 0 else 0.0
    return (int(len(p)), unb, w_dec, win)


def evaluate_scores(
    df: pd.DataFrame,
    score_col: str = "score",
    ks: tuple[int, ...] = (3, 5, 8, 12),
    round_col: str = "rel_round",
) -> dict:
    """计算全盘口 Spearman rho、每轮 R@K（含最差单轮不败率 m 与走盘率）以及 Top20%/Top10%。"""
    if len(df) == 0:
        return {"n_rows": 0, "n_matches": 0, "spearman_rho": 0.0, "by_k": {}, "by_pct": {}}
    rho = float(spearmanr(df[score_col], df["unit"]).statistic)
    res: dict = {
        "n_rows": int(len(df)),
        "n_matches": int(df["match_id"].nunique()),
        "spearman_rho": rho if np.isfinite(rho) else 0.0,
        "by_k": {},
        "by_pct": {},
    }

    for k in ks:
        picks, r_unb = [], []
        for _, g in sorted(df.groupby(round_col)):
            best = (
                g.sort_values(score_col, ascending=False)
                .drop_duplicates("match_id", keep="first")
                .head(k)
            )
            if len(best) > 0:
                picks.append(best)
                r_unb.append(float(best["y_unb"].mean() * 100.0))
        cat = pd.concat(picks, ignore_index=True) if picks else df.iloc[0:0]
        n, unb, w_dec, win = hit_stats(cat)
        res["by_k"][f"R@{k}"] = {
            "n": n,
            "n_rounds": len(picks),
            "unb_pct": unb,
            "w_dec_pct": w_dec,
            "win_pct": win,
            "push_pct": float(cat["y_push"].mean() * 100.0) if n > 0 else 0.0,
            "avg_unit": float(cat["unit"].mean()) if n > 0 else 0.0,
            "min_round_unb_pct": min(r_unb) if r_unb else 0.0,
        }

    m_best = df.sort_values(score_col, ascending=False).drop_duplicates("match_id", keep="first")
    n_m = len(m_best)
    for pct, lbl in ((0.20, "Top20%"), (0.10, "Top10%")):
        k_top = max(1, int(round(n_m * pct)))
        n, unb, w_dec, win = hit_stats(m_best.head(k_top))
        res["by_pct"][lbl] = {
            "n": n,
            "unb_pct": unb,
            "w_dec_pct": w_dec,
            "win_pct": win,
            "push_pct": float(m_best.head(k_top)["y_push"].mean() * 100.0) if n > 0 else 0.0,
            "avg_unit": float(m_best.head(k_top)["unit"].mean()) if n > 0 else 0.0,
        }
    return res


def mc_permutation_test(
    df: pd.DataFrame,
    score_col: str,
    k_per_round: int,
    n_sim: int = 10000,
    seed: int = 42,
    round_col: str = "rel_round",
) -> dict:
    """向量化严格蒙特卡洛随机抽签置换检验（每轮每场随机选 1 盘、随机抽 k_per_round 场）。"""
    rng = np.random.default_rng(seed)
    # 观测均值与随机模拟统一在已结算有效样本上计算，防止 NaN 污染模拟统计量压低 p 值。
    valid_df = df.dropna(subset=[c for c in (score_col, "y_unb", "y_win", "unit") if c in df.columns])
    obs_picks = []
    round_packed: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for _, g in sorted(valid_df.groupby(round_col)):
        best = (
            g.sort_values(score_col, ascending=False)
            .drop_duplicates("match_id", keep="first")
            .head(k_per_round)
        )
        obs_picks.append(best)

        # 按 match_id 编码后打包为一维连续数组，供 NumPy 向量化抽样
        _, m_idx = np.unique(g["match_id"].to_numpy(), return_inverse=True)
        order = np.argsort(m_idx, kind="stable")
        m_sorted = m_idx[order]
        u_flat = g["y_unb"].to_numpy(dtype=np.float64)[order]
        w_flat = g["y_win"].to_numpy(dtype=np.float64)[order]
        ut_flat = g["unit"].to_numpy(dtype=np.float64)[order]
        _, starts, counts = np.unique(m_sorted, return_index=True, return_counts=True)
        k_use = min(int(k_per_round), len(counts))
        if k_use > 0:
            round_packed.append((k_use, starts, counts, u_flat, w_flat, ut_flat))

    obs_df = pd.concat(obs_picks, ignore_index=True) if obs_picks else df.iloc[0:0]
    obs_unb = float(obs_df["y_unb"].mean()) if len(obs_df) > 0 else 0.0
    obs_win = float(obs_df["y_win"].mean()) if len(obs_df) > 0 else 0.0
    obs_unit = float(obs_df["unit"].mean()) if len(obs_df) > 0 else 0.0

    tot_k = sum(item[0] for item in round_packed)
    if tot_k == 0 or n_sim <= 0:
        return {
            "k_per_round": k_per_round, "n_picks": 0,
            "obs_unb_pct": 0.0, "obs_win_pct": 0.0, "obs_unit": 0.0,
            "p_unb": 1.0, "p_win": 1.0, "p_unit": 1.0,
        }

    u_sum = np.zeros(n_sim, dtype=np.float64)
    w_sum = np.zeros(n_sim, dtype=np.float64)
    ut_sum = np.zeros(n_sim, dtype=np.float64)
    for k_use, starts, counts, u_flat, w_flat, ut_flat in round_packed:
        n_m = len(counts)
        if k_use == n_m:
            chosen_m = np.broadcast_to(np.arange(n_m), (n_sim, n_m))
        else:
            # 每行生成随机键并用 argpartition 无放回抽取 k_use 场
            rand_keys = rng.random((n_sim, n_m))
            chosen_m = np.argpartition(rand_keys, k_use - 1, axis=1)[:, :k_use]
        c_sel = counts[chosen_m]
        s_sel = starts[chosen_m]
        offset = (rng.random((n_sim, k_use)) * c_sel).astype(np.int64)
        flat_idx = s_sel + np.minimum(offset, c_sel - 1)
        u_sum += u_flat[flat_idx].sum(axis=1)
        w_sum += w_flat[flat_idx].sum(axis=1)
        ut_sum += ut_flat[flat_idx].sum(axis=1)

    sim_unb = u_sum / tot_k
    sim_win = w_sum / tot_k
    sim_unit = ut_sum / tot_k

    return {
        "k_per_round": k_per_round,
        "n_picks": tot_k,
        "obs_unb_pct": obs_unb * 100.0,
        "obs_win_pct": obs_win * 100.0,
        "obs_unit": obs_unit,
        "p_unb": float((np.sum(sim_unb >= obs_unb - 1e-12) + 1) / (n_sim + 1)),
        "p_win": float((np.sum(sim_win >= obs_win - 1e-12) + 1) / (n_sim + 1)),
        "p_unit": float((np.sum(sim_unit >= obs_unit - 1e-12) + 1) / (n_sim + 1)),
    }


def format_eval_summary(label: str, ev: dict) -> str:
    """将 evaluate_scores 结果格式化为简洁单行表格文本。"""
    parts = [f"{label:24s} | rho={ev['spearman_rho']:+.4f}"]
    for k_lbl, item in ev["by_k"].items():
        parts.append(
            f"{k_lbl}:{item['unb_pct']:4.1f}/{item['w_dec_pct']:4.1f}/{item['win_pct']:4.1f}(m{item['min_round_unb_pct']:2.0f})"
        )
    if "Top20%" in ev.get("by_pct", {}):
        t20 = ev["by_pct"]["Top20%"]
        parts.append(f"Top20%:{t20['unb_pct']:4.1f}/{t20['w_dec_pct']:4.1f}/{t20['win_pct']:4.1f}")
    return " | ".join(parts)


def evaluate_dynamic_threshold(
    df: pd.DataFrame,
    score_col: str = "score",
    thresholds: tuple[float, ...] = (1.0, 1.25, 1.5, 1.75, 2.0),
    max_per_round: int = 8,
    round_col: str = "season_round",
) -> dict[float, dict]:
    """置信度阈值动态出单评估：每场最多 1 单、每轮最多 max_per_round 单、差轮允许 0 单空仓。"""
    if len(df) == 0:
        return {}
    total_rounds = int(df[round_col].nunique())
    # 每场先取最高分盘口，再按阈值过滤
    match_best = df.sort_values(score_col, ascending=False).drop_duplicates("match_id", keep="first")
    res: dict[float, dict] = {}
    for thr in thresholds:
        sub = match_best[match_best[score_col] >= float(thr)]
        picks = []
        active_rounds = 0
        for _, g in sorted(sub.groupby(round_col)):
            top_g = g.sort_values(score_col, ascending=False).head(int(max_per_round))
            if len(top_g) > 0:
                picks.append(top_g)
                active_rounds += 1
        cat = pd.concat(picks, ignore_index=True) if picks else df.iloc[0:0]
        n, unb, w_dec, win = hit_stats(cat)
        res[float(thr)] = {
            "n": n,
            "active_rounds": active_rounds,
            "total_rounds": total_rounds,
            "empty_rounds": total_rounds - active_rounds,
            "unb_pct": unb,
            "w_dec_pct": w_dec,
            "win_pct": win,
            "push_pct": float(cat["y_push"].mean() * 100.0) if n > 0 else 0.0,
        }
    return res


def evaluate_cold_start_by_round(
    df: pd.DataFrame,
    score_col: str = "score",
    top_k: int = 5,
    round_col: str = "season_round",
    bins: tuple[tuple[int, int], ...] = ((0, 1), (2, 3), (4, 5), (6, 9), (10, 38)),
) -> pd.DataFrame:
    """按当季已赛轮次 (team_played_min) 与跨季延续度拆分冷启动命中率曲线。"""
    if len(df) == 0 or "team_played_min" not in df.columns:
        return pd.DataFrame()
    rows: list[dict] = []
    cont_col = "min_continuity_w" if "min_continuity_w" in df.columns else None
    groups = [("ALL", df)]
    if cont_col:
        groups.append(("延续队(cont>=0.5)", df[df[cont_col] >= 0.5]))
        groups.append(("换帅/升班(cont<0.5)", df[df[cont_col] < 0.5]))

    for grp_lbl, gdf in groups:
        for lo, hi in bins:
            sub = gdf[(gdf["team_played_min"] >= lo) & (gdf["team_played_min"] <= hi)]
            if len(sub) == 0:
                continue
            ev = evaluate_scores(sub, score_col=score_col, ks=(top_k,), round_col=round_col)
            rk = ev["by_k"].get(f"R@{top_k}", {})
            rows.append(
                {
                    "cohort": grp_lbl,
                    "played_bin": f"{lo}-{hi}",
                    "n_matches": ev["n_matches"],
                    "rho": round(ev["spearman_rho"], 4),
                    f"R@{top_k}_n": rk.get("n", 0),
                    f"R@{top_k}_win%": round(rk.get("win_pct", 0.0), 1),
                    f"R@{top_k}_wdec%": round(rk.get("w_dec_pct", 0.0), 1),
                    f"R@{top_k}_unb%": round(rk.get("unb_pct", 0.0), 1),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 严谨统计评价扩展：Wilson CI、分块 Bootstrap、配对检验与完整五档结算
# ---------------------------------------------------------------------------

def wilson_ci(k: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    """计算二项比例的 Wilson 95% 置信区间（返回百分比 [lo%, hi%]）。"""
    if n <= 0:
        return (0.0, 0.0)
    p = max(0.0, min(1.0, float(k) / float(n)))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0))


def settlement_pnl(unit, hk) -> np.ndarray:
    """按单注五档结算换算盈亏，只有盈利乘港水。"""
    return np.where(unit > 0.0, unit * hk, unit)


def drawdown_curve(pnl: np.ndarray) -> np.ndarray:
    """按调用方提供的结算顺序计算每注后的回撤，初始累计收益为 0。"""
    equity = np.cumsum(pnl)
    return np.maximum.accumulate(np.r_[0.0, equity])[1:] - equity


def settlement_breakdown(df: pd.DataFrame) -> dict[str, float | int]:
    """完整五档亚盘结算统计（全赢/半赢/走盘/半输/全输、等权 net unit、实盘港水 ROI）。"""
    n = int(len(df))
    if n == 0:
        return {
            "n": 0, "full_win": 0, "half_win": 0, "push": 0, "half_loss": 0, "full_loss": 0,
            "full_win_pct": 0.0, "half_win_pct": 0.0, "push_pct": 0.0, "half_loss_pct": 0.0, "full_loss_pct": 0.0,
            "unb_pct": 0.0, "win_pct": 0.0, "w_dec_pct": 0.0, "avg_unit": 0.0, "hk_roi_pct": float("nan"),
            "strict_full_win_rate": 0.0, "any_profit_rate": 0.0, "unbeaten_rate": 0.0,
        }
    u = df["unit"].to_numpy(dtype=np.float64)
    fw = int(np.sum(u >= 0.75))
    hw = int(np.sum((u >= 0.25) & (u < 0.75)))
    ps = int(np.sum((u > -0.25) & (u < 0.25)))
    hl = int(np.sum((u <= -0.25) & (u > -0.75)))
    fl = int(np.sum(u <= -0.75))
    dec_n = n - ps
    hk_roi = float("nan")
    hk_col = "exec_hk" if "exec_hk" in df.columns else ("hk_odds" if "hk_odds" in df.columns else None)
    if hk_col is not None:
        hk = df[hk_col].to_numpy(dtype=np.float64)
        valid = np.isfinite(hk) & (hk > 0.0)
        if valid.any():
            pnl = settlement_pnl(u[valid], hk[valid])
            hk_roi = float(np.mean(pnl) * 100.0)
    return {
        "n": n,
        "full_win": fw, "half_win": hw, "push": ps, "half_loss": hl, "full_loss": fl,
        "full_win_pct": fw * 100.0 / n,
        "half_win_pct": hw * 100.0 / n,
        "push_pct": ps * 100.0 / n,
        "half_loss_pct": hl * 100.0 / n,
        "full_loss_pct": fl * 100.0 / n,
        "unb_pct": (fw + hw + ps) * 100.0 / n,
        "win_pct": (fw + hw) * 100.0 / n,
        "strict_full_win_rate": fw / n,
        "any_profit_rate": (fw + hw) / n,
        "unbeaten_rate": (fw + hw + ps) / n,
        "w_dec_pct": ((fw + hw) * 100.0 / dec_n) if dec_n > 0 else 0.0,
        "avg_unit": float(np.mean(u)),
        "hk_roi_pct": hk_roi,
    }


def _risk_summary(df: pd.DataFrame, stake: pd.Series) -> dict:
    """用五档结算单位与港水计算权益、回撤和连亏。"""
    if len(df) == 0:
        return {"n": 0, "cumulative_net_profit": 0.0, "roi_per_unit": 0.0,
                "max_drawdown_units": 0.0, "max_drawdown_duration": 0,
                "longest_losing_streak": 0, "worst_week_net_profit": 0.0,
                "worst_month_net_profit": 0.0}
    unit_values = pd.to_numeric(df["unit"], errors="coerce").to_numpy(dtype=float)
    allowed_units = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    if not np.isfinite(unit_values).all() or not np.isin(unit_values, allowed_units).all():
        bad = df.index[~np.isfinite(unit_values) | ~np.isin(unit_values, allowed_units)].tolist()
        raise ValueError(f"离线风险评估包含未知或非法结算 unit，拒绝计入收益分母；行索引: {bad[:10]}")
    unit = df["unit"].astype(float)
    odds = df.get("exec_hk", df.get("hk_odds", pd.Series(float("nan"), index=df.index))).astype(float)
    pnl = settlement_pnl(unit, odds) * stake.reindex(df.index).to_numpy(float)
    time_col = next((c for c in ("kickoff_utc", "settled_at", "date") if c in df), None)
    ordered = df.copy()
    ordered["_risk_pnl"] = pnl
    ordered["_risk_time"] = pd.to_datetime(ordered[time_col], utc=True, errors="coerce") if time_col else np.arange(len(df))
    sort_cols = ["_risk_time"] + (["match_id"] if "match_id" in ordered else [])
    ordered = ordered.sort_values(sort_cols, kind="stable", na_position="last")
    # 同一 UTC 时点的盈亏先合并，避免同时开球比赛的任意行序改变曲线。
    curve = ordered.groupby("_risk_time", sort=True, dropna=False)["_risk_pnl"].sum()
    pnl = curve.to_numpy(float)
    drawdown = drawdown_curve(pnl)
    duration = 0
    max_duration = 0
    for value in drawdown:
        duration = duration + 1 if value > 1e-12 else 0
        max_duration = max(max_duration, duration)
    # 逐单最长连黑按既定口径统计：跳过全走（abs(unit) < 1e-9），不被同刻开球一赢一输互相抵消。
    ordered_units = pd.to_numeric(ordered["unit"], errors="coerce").to_numpy(float)
    streak = longest = 0
    for u_val in ordered_units:
        if not np.isfinite(u_val) or abs(u_val) < 1e-9:
            continue
        streak = streak + 1 if u_val < 0 else 0
        longest = max(longest, streak)
    date_col = time_col
    worst_week = worst_month = 0.0
    if date_col:
        dates = pd.to_datetime(pd.Index(curve.index), utc=True, errors="coerce")
        dated = pd.DataFrame({"pnl": pnl, "date": dates}).dropna()
        if len(dated):
            worst_week = float(dated.groupby(dated["date"].dt.to_period("W"))["pnl"].sum().min())
            worst_month = float(dated.groupby(dated["date"].dt.to_period("M"))["pnl"].sum().min())
    risk = {"n": len(df), "cumulative_net_profit": float(pnl.sum()),
            "roi_per_unit": float(pnl.sum() / max(float(stake.sum()), 1e-12)),
            "max_drawdown_units": float(drawdown.max(initial=0.0)),
            "max_drawdown_duration": max_duration, "longest_losing_streak": longest,
            "worst_week_net_profit": worst_week, "worst_month_net_profit": worst_month}
    return risk


def evaluate_equity_and_risk(
    df: pd.DataFrame, *, score_col: str = "score", high_thresh: float = 2.0,
    high_stake: float = 1.5, regular_stake: float = 1.0,
) -> dict:
    """返回每单固定 1 单位及高分 1.5、普通分 1 单位的双资金曲线风控摘要。"""
    required = {"unit"}
    if not required.issubset(df.columns):
        raise ValueError("df 必须包含五档结算列 unit")
    all_units = pd.to_numeric(df["unit"], errors="coerce").to_numpy(dtype=float)
    allowed_units = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    invalid_units = ~np.isfinite(all_units) | ~np.isin(all_units, allowed_units)
    if invalid_units.any():
        raise ValueError(f"离线风险评估包含未知或非法结算 unit，拒绝把它计为零收益；行索引: {df.index[invalid_units].tolist()[:10]}")
    quote_col = "exec_hk" if "exec_hk" in df else "hk_odds" if "hk_odds" in df else None
    odds = pd.to_numeric(df[quote_col], errors="coerce") if quote_col else pd.Series(float("nan"), index=df.index)
    valid_mask = np.isfinite(odds) & (odds > 0)
    risk_df = df.loc[valid_mask].copy()
    weighted = pd.Series(regular_stake, index=risk_df.index, dtype=float)
    if score_col in risk_df:
        weighted.loc[risk_df[score_col] >= high_thresh] = high_stake
    valid = int(valid_mask.sum())
    weighted_risk = _risk_summary(risk_df, weighted)
    weighted_risk["weighted_stake_units"] = float(weighted.sum())
    return {"fixed_1u": _risk_summary(risk_df, pd.Series(1.0, index=risk_df.index)),
            "score_weighted": weighted_risk,
            "n_valid_odds": valid, "n": int(len(df)),
            "valid_quote_coverage": valid / len(df) if len(df) else 0.0,
            "high_thresh": high_thresh, "high_stake": high_stake, "regular_stake": regular_stake}


def evaluate_strategy_benchmarks(
    df: pd.DataFrame, *, score_col: str = "score", probability_col: str = "probability",
    min_score: float = 1.5, top_k: int | None = None,
) -> dict:
    """比较市场基准、每场最高分、阈值空仓、概率报价比选及跨维度双选。"""
    def choose(frame: pd.DataFrame, sort_col: str, per_match: int, ascending: bool = False) -> pd.DataFrame:
        ordered = frame.sort_values(sort_col, ascending=ascending, kind="stable")
        selected = ordered.groupby("match_id", sort=False).head(per_match) if "match_id" in ordered else ordered
        return selected.head(top_k) if top_k is not None else selected

    work = df.copy()
    quote = work.get("hk_odds", work.get("exec_hk", pd.Series(float("nan"), index=work.index))).astype(float)
    prob = work[probability_col].astype(float) if probability_col in work else pd.Series(0.5, index=work.index)
    work["_expected_value"] = prob * quote - (1 - prob)
    if {"match_id", "mcat"}.issubset(work.columns):
        cross_top2 = (work.sort_values(score_col, ascending=False, kind="stable")
                      .drop_duplicates(["match_id", "mcat"], keep="first")
                      .groupby("match_id", sort=False).head(2))
        if top_k is not None:
            cross_top2 = cross_top2.head(top_k)
    else:
        cross_top2 = choose(work, score_col, 2)
    strategies = {
        "S0-market-benchmark": work,
        "S1-fixed-topk": choose(work, score_col, 1),
        "S2-selective": choose(work[work[score_col] >= min_score], score_col, 1),
        "S3-probability-quote": choose(work, "_expected_value", 1),
        "cross_dimension_top2": cross_top2,
    }
    output = {}
    for name, selected in strategies.items():
        metrics = evaluate_equity_and_risk(selected, score_col=score_col)
        metrics["any_profit_rate"] = float((selected["unit"] > 0).mean()) if len(selected) else 0.0
        output[name] = metrics
    return output


def block_bootstrap_diff(
    df: pd.DataFrame, value_a: str, value_b: str, *, block_col: str = "match_id",
    week_col: str = "week", n_boot: int = 2000, seed: int = 42,
) -> dict:
    """按比赛或周聚合后对配对差值重抽样，返回均值、区间及双侧 p 值。"""
    paired = df[[value_a, value_b]].copy()
    paired["_diff"] = paired[value_a].astype(float) - paired[value_b].astype(float)
    group_col = block_col if block_col in df else week_col if week_col in df else None
    blocks = paired.groupby(df[group_col], dropna=False)["_diff"].mean().to_numpy() if group_col else paired["_diff"].to_numpy()
    if len(blocks) == 0:
        return {"n_blocks": 0, "mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_two_sided": 1.0}
    rng = np.random.default_rng(seed)
    samples = blocks[rng.integers(0, len(blocks), size=(max(1, n_boot), len(blocks)))].mean(axis=1)
    mean = float(blocks.mean())
    return {"n_blocks": int(len(blocks)), "mean_diff": mean,
            "ci_low": float(np.quantile(samples, .025)), "ci_high": float(np.quantile(samples, .975)),
            "p_two_sided": float(min(1.0, 2 * min((samples <= 0).mean(), (samples >= 0).mean())))}


def block_bootstrap_roi_diff(
    df: pd.DataFrame, pnl_a: str, pnl_b: str, *, stake_a: str, stake_b: str,
    block_col: str = "week", n_boot: int = 2000, seed: int = 42,
) -> dict:
    """按块重抽后分别汇总净盈亏与仓位，再比较两策略整体 ROI。"""
    values = df[[pnl_a, pnl_b, stake_a, stake_b]].astype(float).copy()
    values["_block"] = df[block_col] if block_col in df else np.arange(len(df))
    blocks = values.groupby("_block", dropna=False)[[pnl_a, pnl_b, stake_a, stake_b]].sum().to_numpy(float)
    if len(blocks) == 0:
        return {"n_blocks": 0, "mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_two_sided": 1.0}

    def roi_diff(sample):
        sums = sample.sum(axis=0)
        roi_a = sums[0] / sums[2] if sums[2] else 0.0
        roi_b = sums[1] / sums[3] if sums[3] else 0.0
        return roi_a - roi_b

    rng = np.random.default_rng(seed)
    samples = np.empty(max(1, n_boot), dtype=float)
    for i in range(len(samples)):
        samples[i] = roi_diff(blocks[rng.integers(0, len(blocks), size=len(blocks))])
    mean = roi_diff(blocks)
    return {"n_blocks": int(len(blocks)), "mean_diff": float(mean),
            "ci_low": float(np.quantile(samples, .025)), "ci_high": float(np.quantile(samples, .975)),
            "p_two_sided": float(min(1.0, 2 * min((samples <= 0).mean(), (samples >= 0).mean())))}


def paired_model_test(
    df: pd.DataFrame,
    score_a: str,
    score_b: str,
    k_per_round: int = 5,
    round_col: str = "season_round_key",
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, float | int]:
    """同轮/同场配对统计检验（A vs B）：轮次分块配对 Bootstrap 95% CI + 双侧 p 值 + McNemar 精确检验。"""
    if len(df) == 0:
        return {
            "n_rounds": 0, "n_picks": 0,
            "delta_unb_pct": 0.0, "unb_ci_lo": 0.0, "unb_ci_hi": 0.0, "p_unb_boot": 1.0,
            "delta_win_pct": 0.0, "delta_unit": 0.0, "unit_ci_lo": 0.0, "unit_ci_hi": 0.0, "p_unit_boot": 1.0,
            "mcnemar_b01": 0, "mcnemar_b10": 0, "p_mcnemar": 1.0,
        }
    d_unb_r, d_win_r, d_unit_r = [], [], []
    picks_a, picks_b = [], []
    for _, g in sorted(df.groupby(round_col)):
        ba = g.sort_values(score_a, ascending=False).drop_duplicates("match_id", keep="first").head(k_per_round)
        bb = g.sort_values(score_b, ascending=False).drop_duplicates("match_id", keep="first").head(k_per_round)
        if len(ba) == 0 or len(bb) == 0:
            continue
        picks_a.append(ba)
        picks_b.append(bb)
        d_unb_r.append((float(ba["y_unb"].mean()) - float(bb["y_unb"].mean())) * 100.0)
        d_win_r.append((float(ba["y_win"].mean()) - float(bb["y_win"].mean())) * 100.0)
        d_unit_r.append(float(ba["unit"].mean()) - float(bb["unit"].mean()))

    n_rounds = len(d_unb_r)
    if n_rounds == 0:
        return {
            "n_rounds": 0, "n_picks": 0,
            "delta_unb_pct": 0.0, "unb_ci_lo": 0.0, "unb_ci_hi": 0.0, "p_unb_boot": 1.0,
            "delta_win_pct": 0.0, "delta_unit": 0.0, "unit_ci_lo": 0.0, "unit_ci_hi": 0.0, "p_unit_boot": 1.0,
            "mcnemar_b01": 0, "mcnemar_b10": 0, "p_mcnemar": 1.0,
        }

    arr_u = np.asarray(d_unb_r, dtype=np.float64)
    arr_w = np.asarray(d_win_r, dtype=np.float64)
    arr_ut = np.asarray(d_unit_r, dtype=np.float64)
    rng = np.random.default_rng(seed)
    b_idx = rng.integers(0, n_rounds, size=(int(n_boot), n_rounds))
    boot_u = arr_u[b_idx].mean(axis=1)
    boot_ut = arr_ut[b_idx].mean(axis=1)

    p_unb_boot = float(2.0 * min(np.mean(boot_u <= 0.0), np.mean(boot_u >= 0.0)))
    p_unit_boot = float(2.0 * min(np.mean(boot_ut <= 0.0), np.mean(boot_ut >= 0.0)))
    p_unb_boot = min(1.0, max(p_unb_boot, 1.0 / (n_boot + 1)))
    p_unit_boot = min(1.0, max(p_unit_boot, 1.0 / (n_boot + 1)))

    # McNemar 精确检验：在每场最高分各自取 1 单时的不败分歧配对，或按轮次入选重叠场次
    cat_a = pd.concat(picks_a, ignore_index=True)[["match_id", "y_unb"]].rename(columns={"y_unb": "ua"})
    cat_b = pd.concat(picks_b, ignore_index=True)[["match_id", "y_unb"]].rename(columns={"y_unb": "ub"})
    mrg = cat_a.merge(cat_b, on="match_id", how="inner")
    b10 = int(((mrg["ua"] == 1) & (mrg["ub"] == 0)).sum())
    b01 = int(((mrg["ua"] == 0) & (mrg["ub"] == 1)).sum())
    p_mc = float(binomtest(min(b10, b01), n=b10 + b01, p=0.5, alternative="two-sided").pvalue) if (b10 + b01) > 0 else 1.0
    candidate_pair = None
    if "candidate_id" in df:
        pa = pd.concat(picks_a, ignore_index=True)
        pb = pd.concat(picks_b, ignore_index=True)
        opportunities = df.drop_duplicates("candidate_id").copy()
        selected_a = set(pa.candidate_id)
        selected_b = set(pb.candidate_id)
        opportunities["unit_a"] = np.where(opportunities.candidate_id.isin(selected_a), opportunities.unit, 0.0)
        opportunities["unit_b"] = np.where(opportunities.candidate_id.isin(selected_b), opportunities.unit, 0.0)
        candidate_block = next((c for c in ("week", round_col, "match_id") if c in opportunities), None)
        if candidate_block:
            per_block = opportunities.groupby(candidate_block, dropna=False)[["unit_a", "unit_b"]].sum().reset_index()
            candidate_pair = block_bootstrap_diff(per_block, "unit_a", "unit_b", block_col=candidate_block,
                                                  n_boot=n_boot, seed=seed)
        else:
            candidate_pair = block_bootstrap_diff(opportunities, "unit_a", "unit_b", block_col="candidate_id",
                                                  n_boot=n_boot, seed=seed)
        candidate_pair["n_paired_candidates"] = int(len(selected_a & selected_b))
        candidate_pair["n_common_selected"] = int(len(selected_a & selected_b))
        candidate_pair["n_opportunity_candidates"] = int(len(opportunities))
    ranked_a = df.sort_values(score_a, ascending=False).drop_duplicates("match_id", keep="first")
    ranked_b = df.sort_values(score_b, ascending=False).drop_duplicates("match_id", keep="first")
    per_match = ranked_a[["match_id", "unit", "y_unb"]].merge(
        ranked_b[["match_id", "unit", "y_unb"]], on="match_id", suffixes=("_a", "_b")
    )
    match_boot = block_bootstrap_diff(per_match, "unit_a", "unit_b", block_col="match_id",
                                      n_boot=n_boot, seed=seed)
    if "week" in df:
        match_weeks = ranked_a[["match_id", "week"]].drop_duplicates("match_id")
        per_match = per_match.merge(match_weeks, on="match_id", how="left")
        week_boot = block_bootstrap_diff(per_match, "unit_a", "unit_b", block_col="week",
                                         n_boot=n_boot, seed=seed)
    else:
        week_boot = block_bootstrap_diff(
            pd.DataFrame({"week": np.arange(n_rounds), "a": arr_ut, "b": np.zeros(n_rounds)}),
            "a", "b", block_col="week", n_boot=n_boot, seed=seed,
        )

    return {
        "n_rounds": n_rounds,
        "n_picks": int(sum(len(x) for x in picks_a)),
        "delta_unb_pct": float(np.mean(arr_u)),
        "unb_ci_lo": float(np.quantile(boot_u, 0.025)),
        "unb_ci_hi": float(np.quantile(boot_u, 0.975)),
        "p_unb_boot": p_unb_boot,
        "delta_win_pct": float(np.mean(arr_w)),
        "delta_unit": float(np.mean(arr_ut)),
        "unit_ci_lo": float(np.quantile(boot_ut, 0.025)),
        "unit_ci_hi": float(np.quantile(boot_ut, 0.975)),
        "p_unit_boot": p_unit_boot,
        "mcnemar_b10": b10,
        "mcnemar_b01": b01,
        "p_mcnemar": p_mc,
        "block_bootstrap_diff": block_bootstrap_diff(
            pd.DataFrame({"round": np.arange(n_rounds), "a": arr_u, "b": np.zeros(n_rounds)}),
            "a", "b", block_col="round", n_boot=n_boot, seed=seed,
        ),
        "block_bootstrap_by_match": match_boot,
        "block_bootstrap_by_week": week_boot,
        "candidate_id_paired": candidate_pair,
    }
