"""统一的配对时间块统计评估器；可由路径加载，不修改 sys.path。"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def sales_day(frame: pd.DataFrame, time_col: str = "kickoff_utc") -> np.ndarray:
    """按北京时间 12:00 切销售日；窗口内部再补齐没有比赛的日历日。"""
    return (pd.to_datetime(frame[time_col], utc=True)
            .dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
            .sub(pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d").to_numpy())


def circular_day_indices(days: int, block_days: int = 7, rng: np.random.Generator | None = None) -> np.ndarray:
    """抽 ceil(D/L) 个循环块并截到恰好 D；短窗用 L=D。"""
    if days < 0 or block_days < 1:
        raise ValueError("days 不能为负数，block_days 必须为正数")
    if days == 0:
        return np.empty(0, dtype=np.int64)
    rng = rng or np.random.default_rng()
    length = min(block_days, days)
    starts = rng.integers(days, size=math.ceil(days / length))
    return ((starts[:, None] + np.arange(length)) % days).reshape(-1)[:days].astype(np.int64)


def _select_metric_rows(frame: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Bare Top-25% 先按原定义锁定选单，之后按日块重抽已选记录。"""
    if metric != "bare_top25_water_per_pick":
        return frame.reset_index(drop=True)
    z = frame.sort_values(["ev_unit", "match_id", "market", "side", "line"],
                          ascending=[False, True, True, True, True], kind="mergesort")
    return z.drop_duplicates("match_id").head(math.ceil(frame.match_id.nunique() * .25)).reset_index(drop=True)


def _row_values(frame: pd.DataFrame, metric: str) -> np.ndarray:
    """生成与点估计和每次重采样共用的一行一值指标向量。"""
    if metric == "full_ic":
        return frame[["ev_unit", "unit"]].to_numpy(float)
    if metric in ("five_state_ll", "five_state_rps"):
        probs = frame[["p_loss", "p_half_loss", "p_push", "p_half_win", "p_win"]].to_numpy(float)
        states = np.array([-1., -.5, 0., .5, 1.])
        yi = np.argmin(np.abs(frame.unit.to_numpy(float)[:, None] - states[None, :]), axis=1)
        if metric == "five_state_ll":
            return -np.log(np.clip(probs[np.arange(len(frame)), yi], 1e-15, 1.))
        cdf = np.cumsum(probs, axis=1)[:, :4]
        actual = np.cumsum(np.eye(5)[yi], axis=1)[:, :4]
        return np.sum((cdf - actual) ** 2, axis=1) / 4.
    if metric in ("bare_top25_water_per_pick", "online_policy_water_per_pick"):
        unit, odds = frame.unit.to_numpy(float), frame.hk_odds.to_numpy(float)
        return np.where(unit > 0, unit * odds, unit)
    if metric == "water_total":
        return frame.water_unit.to_numpy(float)
    if metric == "unit_per_pick":
        return frame.unit.to_numpy(float)
    raise ValueError(f"未知指标：{metric}")


def _reduce(values: np.ndarray, metric: str) -> float:
    if metric == "full_ic":
        x, y = values[:, 0], values[:, 1]
        return float(spearmanr(x, y).statistic) if len(x) > 2 and np.ptp(x) and np.ptp(y) else 0.0
    if metric == "water_total":
        return float(np.sum(values))
    return float(np.mean(values)) if len(values) else 0.0


def paired_bootstrap(
    a: pd.DataFrame, b: pd.DataFrame, metric: str, *, B: int = 2000, seed: int = 42,
    window_col: str = "window_id", time_col: str = "kickoff_utc", block_days: int = 7,
) -> dict:
    """B−A 配对 Circular Block Bootstrap；两臂每窗共用同一日历抽样索引。

    窗内日历轴从最早到最晚销售日逐日连续，空比赛日留在轴上；不同窗口独立抽样，
    不把一个窗口尾部与另一个窗口开头拼成连续块。D<7 时 L=D，仍抽样且截断到 D 天。
    """
    if B < 1:
        raise ValueError("B 必须为正数")
    aa = _select_metric_rows(a.copy(), metric); bb = _select_metric_rows(b.copy(), metric)
    aa["_day"] = sales_day(aa, time_col); bb["_day"] = sales_day(bb, time_col)
    va, vb = _row_values(aa, metric), _row_values(bb, metric)
    obs = _reduce(vb, metric) - _reduce(va, metric)
    windows = sorted(set(aa[window_col].astype(str)) | set(bb[window_col].astype(str)))
    plans = []
    for win in windows:
        ga = aa[aa[window_col].astype(str).eq(win)]
        gb = bb[bb[window_col].astype(str).eq(win)]
        all_days = pd.concat([ga["_day"], gb["_day"]], ignore_index=True)
        if all_days.empty:
            continue
        first, last = pd.to_datetime(all_days).min().normalize(), pd.to_datetime(all_days).max().normalize()
        axis = pd.date_range(first, last, freq="D").strftime("%Y-%m-%d").to_numpy()
        apos = {d: g.index.to_numpy(dtype=np.int64) for d, g in ga.groupby("_day", sort=False)}
        bpos = {d: g.index.to_numpy(dtype=np.int64) for d, g in gb.groupby("_day", sort=False)}
        am, bm = [apos.get(d, np.empty(0, dtype=np.int64)) for d in axis], [bpos.get(d, np.empty(0, dtype=np.int64)) for d in axis]
        plans.append((win, axis, am, bm))
    rng = np.random.default_rng(seed)
    draws = np.empty(B, dtype=float)
    for rep in range(B):
        apos, bpos = [], []
        for _, axis, am, bm in plans:
            sampled = circular_day_indices(len(axis), block_days, rng)
            apos.extend(am[i] for i in sampled if len(am[i]))
            bpos.extend(bm[i] for i in sampled if len(bm[i]))
        ia = np.concatenate(apos) if apos else np.empty(0, dtype=np.int64)
        ib = np.concatenate(bpos) if bpos else np.empty(0, dtype=np.int64)
        draws[rep] = _reduce(vb[ib], metric) - _reduce(va[ia], metric)
    low, high = np.quantile(draws, [.025, .975])
    centered = draws - draws.mean()
    p = min(1., 2 * min((1 + np.sum(centered <= -abs(obs))) / (B + 1),
                        (1 + np.sum(centered >= abs(obs))) / (B + 1)))
    win_diag = []
    for win, axis, am, bm in plans:
        nonempty = sum(bool(len(x) or len(y)) for x, y in zip(am, bm))
        win_diag.append({"window": win, "calendar_days": int(len(axis)),
                         "days_with_any_rows": int(nonempty), "empty_calendar_days": int(len(axis) - nonempty),
                         "block_length": int(min(block_days, len(axis))), "draw_days_per_replicate": int(len(axis))})
    return {
        "delta_b_minus_a": float(obs), "ci95_low": float(low), "ci95_high": float(high), "p_two_sided": float(p),
        "point_vs_ci_diagnostic": {"inside": bool(low <= obs <= high),
                                    "relation": "inside" if low <= obs <= high else ("below" if obs < low else "above")},
        "sampling": {"method": "paired_circular_block_bootstrap", "block_days": int(block_days),
                     "windows": win_diag, "shared_indices_across_arms": True,
                     "window_boundary_rule": "每窗独立抽样，不跨窗拼接",
                     "natural_sample_sizes": {"a": int(len(aa)), "b": int(len(bb)),
                                               "difference_b_minus_a": int(len(bb) - len(aa))}},
    }


def adjust_pvalues(rows: list[dict], method: str) -> None:
    """原地添加 Holm 或 BH 校正值。"""
    if method not in {"holm", "bh"}:
        raise ValueError("method 必须为 holm 或 bh")
    p = np.asarray([r["p_two_sided"] for r in rows], dtype=float)
    order = np.argsort(p); n = len(p); adjusted = np.empty(n)
    if method == "holm":
        adjusted[order] = np.minimum(1., np.maximum.accumulate((n - np.arange(n)) * p[order]))
    else:
        ranked = p[order] * n / (np.arange(n) + 1)
        adjusted[order] = np.minimum(1., np.minimum.accumulate(ranked[::-1])[::-1])
    for row, value in zip(rows, adjusted):
        row[f"p_{method}_adjusted"] = float(value)


def daily_mean_bootstrap(
    daily: pd.DataFrame, *, B: int = 2000, seed: int = 42, block_days: int = 7,
    window_col: str = "window", day_col: str = "day", value_col: str = "value", weight_col: str = "weight",
) -> dict:
    """对已按日配对的差值做窗口内循环块加权均值检验（如 P4 的日差表）。"""
    if B < 1:
        raise ValueError("B 必须为正数")
    z = daily[[window_col, day_col, value_col, weight_col]].copy()
    z[day_col] = pd.to_datetime(z[day_col]).dt.strftime("%Y-%m-%d")
    if z.duplicated([window_col, day_col]).any():
        raise ValueError("daily 必须每窗每天一行")
    plans = []
    for win, g in z.groupby(window_col, sort=True):
        first, last = pd.to_datetime(g[day_col]).min().normalize(), pd.to_datetime(g[day_col]).max().normalize()
        axis = pd.date_range(first, last, freq="D").strftime("%Y-%m-%d")
        indexed = g.set_index(day_col)
        values = indexed[value_col].reindex(axis, fill_value=0.).to_numpy(float)
        weights = indexed[weight_col].reindex(axis, fill_value=0.).to_numpy(float)
        plans.append((str(win), axis, values * weights, weights))
    total_num = sum(float(x.sum()) for _, _, x, _ in plans)
    total_den = sum(float(w.sum()) for _, _, _, w in plans)
    observed = total_num / total_den if total_den else 0.
    rng = np.random.default_rng(seed); draws = np.empty(B)
    for rep in range(B):
        numerator = denominator = 0.
        for _, axis, products, weights in plans:
            ix = circular_day_indices(len(axis), block_days, rng)
            numerator += float(products[ix].sum()); denominator += float(weights[ix].sum())
        draws[rep] = numerator / denominator if denominator else 0.
    low, high = np.quantile(draws, [.025, .975]); centered = draws - draws.mean()
    p = min(1., 2 * min((1 + np.sum(centered <= -abs(observed))) / (B + 1),
                        (1 + np.sum(centered >= abs(observed))) / (B + 1)))
    return {"delta_b_minus_a": float(observed), "ci95_low": float(low), "ci95_high": float(high),
            "p_two_sided": float(p),
            "point_vs_ci_diagnostic": {"inside": bool(low <= observed <= high),
                                        "relation": "inside" if low <= observed <= high else ("below" if observed < low else "above")},
            "sampling": {"method": "paired_daily_difference_circular_block_bootstrap", "block_days": block_days,
                         "windows": [{"window": w, "calendar_days": len(axis),
                                      "days_with_any_rows": int(np.count_nonzero(weights)),
                                      "empty_calendar_days": int(len(axis) - np.count_nonzero(weights)),
                                      "block_length": min(block_days, len(axis)),
                                      "draw_days_per_replicate": len(axis)} for w, axis, _, weights in plans],
                         "window_boundary_rule": "每窗独立抽样，不跨窗拼接"}}
