"""V4 评估协议及冻结 OOF 回放共用的纯计算。"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime
from decimal import Decimal
import hashlib
import json
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from model.core.pools import POOL_ALIASES, filter_pool
from model.core.raw_oof_store import (
    combine_spec_component_scores,
    combine_view_family_duals,
    compute_ref_scales_from_duals,
)


PROTOCOL_PATH = Path(__file__).resolve().parents[1] / "configs" / "eval_protocol.yaml"

FAMILY_WEIGHTS = {name: 1.0 for name in ("lin_reg", "cls_bt", "krr_nys", "lgb_reg", "xgb_reg", "lgb_cls")}
ZPEN_MAX_ABS_ERROR: dict[str, float] = {"live_j1": 0.0, "live": 0.0, "early": 0.0}
DEV_SEASONS = ("2023-24", "2024-25", "2025-26")
REFERENCE_SEASON = "2026-27"


def load_protocol(path: str | Path = PROTOCOL_PATH) -> dict[str, Any]:
    """用 safe_load 读取协议，并拒绝空值或非映射根节点。"""
    with Path(path).open("r", encoding="utf-8") as stream:
        protocol = yaml.safe_load(stream)
    if not isinstance(protocol, dict) or not isinstance(protocol.get("protocol"), dict):
        raise ValueError("评估协议必须包含 protocol 映射")
    return protocol


def protocol_semantic_sha256(protocol: dict[str, Any] | None = None) -> str:
    """忽略 YAML 排版与键顺序，按规范 JSON 对语义内容计算 SHA-256。"""
    value = protocol if protocol is not None else load_protocol()
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _numeric_float_array(series: pd.Series) -> np.ndarray:
    """将列转为零缺失 float64 数组；已是数值列时走零拷贝快路径。"""
    if pd.api.types.is_numeric_dtype(series.dtype):
        arr = series.to_numpy(dtype=float, copy=False)
        return np.nan_to_num(arr, nan=0.0) if np.isnan(arr).any() else arr
    return pd.to_numeric(series, errors="coerce").fillna(0).to_numpy(dtype=float)


def _pnl_values(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    unit = _numeric_float_array(frame["unit"])
    hk = _numeric_float_array(frame["hk_odds"])
    return unit, np.where(unit > 0, unit * hk, unit)


def _max_drawdown(values: np.ndarray) -> float:
    cumulative = np.r_[0.0, np.cumsum(values, dtype=float)]
    return float(np.max(np.maximum.accumulate(cumulative) - cumulative)) if len(values) else 0.0


def _max_true_run(mask: np.ndarray) -> int:
    """计算布尔数组中连续 True 的最长游程长度。"""
    if not mask.size or not mask.any():
        return 0
    changes = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts, ends = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
    return int((ends - starts).max()) if len(starts) else 0


def _stable_kickoff_order(frame: pd.DataFrame) -> np.ndarray:
    """按 (kickoff_utc, match_id) 计算稳定排序下标，避免复制整张宽表。"""
    ko = frame["kickoff_utc"]
    mid = frame["match_id"]
    if (
        (pd.api.types.is_datetime64_any_dtype(ko.dtype) or pd.api.types.is_numeric_dtype(ko.dtype))
        and pd.api.types.is_numeric_dtype(mid.dtype)
        and not ko.isna().any()
        and not mid.isna().any()
    ):
        ko_vals = ko.astype("int64").to_numpy() if pd.api.types.is_datetime64_any_dtype(ko.dtype) else ko.to_numpy()
        mid_vals = mid.to_numpy()
        return np.lexsort((mid_vals, ko_vals))
    key_df = pd.DataFrame(
        {"kickoff_utc": ko.to_numpy(), "match_id": mid.to_numpy()},
        index=np.arange(len(frame), dtype=np.int64),
    )
    return key_df.sort_values(["kickoff_utc", "match_id"], kind="mergesort").index.to_numpy()


def risk_metrics(frame: pd.DataFrame, active_weeks: int = 0) -> dict[str, Any]:
    """按北极星计算 1u 平注双口径指标，销售日回撤以北京时间 12:00 切日。"""
    empty = {"picks": 0, "weekly_picks": 0.0, "mcat_mix": "球 0.0% / 角 0.0% / 牌 0.0%",
             "wins": 0, "losses": 0, "pushes": 0, "unbeaten_rate": 0.0, "win_rate_no_push": 0.0,
             "pure_unit": 0.0, "pure_unit_dd": 0.0, "pnl_u": 0.0, "max_dd_u": 0.0,
             "roi_pct": 0.0, "max_losing_streak": 0, "max_losing_days": 0, "water_max_losing_days": 0}
    if frame.empty:
        return empty
    order = _stable_kickoff_order(frame)
    unit_raw, pnl_raw = _pnl_values(frame)
    unit = unit_raw[order]
    pnl = pnl_raw[order]
    red = unit > 1e-12
    black = unit < -1e-12
    push = ~(red | black)
    decisive = red | black
    # 单次 np.unique + bincount 同步聚合日纯 unit 与日实水，数值等价于 sort=True 的 groupby.sum()。
    days = frame["sales_day"].astype(str).to_numpy()[order]
    _, day_inv = np.unique(days, return_inverse=True)
    daily_unit = np.bincount(day_inv, weights=unit)
    daily_pnl = np.bincount(day_inv, weights=pnl)
    streak = _max_true_run(black)
    # 最长连亏日统一按纯 unit 日净负计算（与纯 unit / 连黑单口径一致），另留实水连亏日作副护栏字段。
    losing_days = _max_true_run(daily_unit < -1e-12)
    water_losing_days = _max_true_run(daily_pnl < -1e-12)
    n = len(unit)
    if "mcat" in frame.columns:
        mcat_arr = frame["mcat"].astype(str).to_numpy()
        goal_pct = np.count_nonzero(mcat_arr == "goal") / n * 100.0
        corner_pct = np.count_nonzero(mcat_arr == "corner") / n * 100.0
        card_pct = np.count_nonzero(mcat_arr == "card") / n * 100.0
    else:
        goal_pct = corner_pct = card_pct = 0.0
    wins = int(red.sum())
    losses = int(black.sum())
    pushes = int(push.sum())
    decisive_cnt = int(decisive.sum())
    pure_sum = float(unit.sum())
    pnl_sum = float(pnl.sum())
    return {
        "picks": n, "weekly_picks": round(n / max(1, active_weeks), 2),
        "mcat_mix": f"球 {goal_pct:.1f}% / 角 {corner_pct:.1f}% / 牌 {card_pct:.1f}%",
        "wins": wins, "losses": losses, "pushes": pushes,
        "unbeaten_rate": round(float((unit >= -1e-12).mean() * 100.0), 2),
        "win_rate_no_push": round(float(wins / decisive_cnt * 100.0), 2) if decisive_cnt else 0.0,
        "pure_unit": round(pure_sum, 3), "pure_unit_dd": round(_max_drawdown(daily_unit), 3),
        "pnl_u": round(pnl_sum, 3), "max_dd_u": round(_max_drawdown(daily_pnl), 3),
        "roi_pct": round(float(pnl_sum / n * 100.0), 2),
        "max_losing_streak": streak, "max_losing_days": losing_days, "water_max_losing_days": water_losing_days,
    }


def evaluate(picks: pd.DataFrame, active_weeks: int = 0,
             season_weeks: dict[str, int] | None = None) -> dict[str, Any]:
    dev = picks.loc[picks["season"].astype(str).isin(DEV_SEASONS)]
    result: dict[str, Any] = risk_metrics(dev, active_weeks)
    seasons = (*DEV_SEASONS, REFERENCE_SEASON)
    week_counts = season_weeks or {}
    result["season_metrics"] = {
        season: risk_metrics(picks.loc[picks["season"].astype(str).eq(season)], week_counts.get(season, active_weeks))
        for season in seasons
    }
    dev_seasons = result["season_metrics"]
    result["season_pnl_u"] = {season: dev_seasons[season]["pnl_u"] for season in DEV_SEASONS}
    result["seasons_all_pos"] = all(float(dev_seasons[season]["pnl_u"]) > 0 for season in DEV_SEASONS)
    result["guard_pass"] = all(
        float(dev_seasons[season]["pnl_u"]) > 0
        and float(dev_seasons[season]["unbeaten_rate"]) >= 55.0
        and float(dev_seasons[season]["pnl_u"]) >= -10.0
        for season in DEV_SEASONS
    )
    result["reference_26_27"] = dev_seasons[REFERENCE_SEASON]
    return result

def evaluate_15col_bridge(picks, active_weeks: int = 0,
                          season_weeks: dict[str, int] | None = None) -> dict[str, Any]:
    """沿用统一的现役 evaluate，保持 15 列指标口径一致。"""

    return evaluate(picks, active_weeks=active_weeks, season_weeks=season_weeks)


def _aligned(first, *others):
    return first.ndim == 1 and first.size > 0 and all(item.shape == first.shape for item in others)


def score_diagnostics(scores: Sequence[float], outcomes: Sequence[float],
                      top_ks: Sequence[int] = (10, 25, 50)) -> dict[str, Any]:
    """对任意实数分数计算 Spearman Rank IC 和稳定排序的等量 Top-K 均值。"""
    score = np.asarray(scores, dtype=float)
    target = np.asarray(outcomes, dtype=float)
    if not _aligned(score, target):
        raise ValueError("scores 与 outcomes 必须为等长非空一维数组")
    if not np.isfinite(score).all() or not np.isfinite(target).all():
        raise ValueError("scores 与 outcomes 必须是有限数值")
    ic = float(spearmanr(score, target).statistic) if len(score) > 1 else float("nan")
    order = np.argsort(-score, kind="mergesort")
    top_k = {}
    for k in top_ks:
        if not isinstance(k, (int, np.integer)) or k < 1 or k > len(score):
            raise ValueError(f"Top-K 必须在 1 到样本数范围内：{k}")
        top_k[int(k)] = float(target[order[:k]].mean())
    return {"spearman_rank_ic": ic, "top_k_mean": top_k}


def binary_log_loss_rows(probabilities, outcomes):
    """按 M3 配对评估口径裁剪端点，逐行计算二元损失；分母由调用方决定。"""
    prob = np.clip(probabilities, 1e-15, 1 - 1e-15)
    return -(outcomes * np.log(prob) + (1 - outcomes) * np.log1p(-prob))


def probability_diagnostics(probabilities: Sequence[float], outcomes: Sequence[int],
                            *, bins: int = 10) -> dict[str, float]:
    """只接收二元真概率；分数需先经合法概率模型校准后才能传入。"""
    prob = np.asarray(probabilities, dtype=float)
    truth = np.asarray(outcomes)
    if not _aligned(prob, truth):
        raise ValueError("probabilities 与 outcomes 必须为等长非空一维数组")
    if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
        raise ValueError("真概率必须为 [0, 1] 内的有限值；任意分数不能作为概率输入")
    if not np.isin(truth, (0, 1)).all():
        raise ValueError("本工具只接受 0/1 二元结果")
    if bins < 1:
        raise ValueError("bins 必须为正整数")
    truth = truth.astype(np.int8)
    clipped = np.clip(prob, 1e-15, 1 - 1e-15)
    bucket = np.minimum((prob * bins).astype(np.int64), bins - 1)
    ece = 0.0
    for idx in range(bins):
        mask = bucket == idx
        if mask.any():
            ece += float(mask.mean()) * abs(float(prob[mask].mean()) - float(truth[mask].mean()))
    return {
        "brier": float(np.mean((prob - truth) ** 2)),
        "log_loss": float(-np.mean(truth * np.log(clipped) + (1 - truth) * np.log(1 - clipped))),
        "ece": ece,
    }


def paired_block_bootstrap(sales_day: Sequence[Any], baseline: Sequence[float],
                           candidate: Sequence[float], *, n_resamples: int = 2000,
                           seed: int = 42, confidence_level: float = 0.95) -> dict[str, float | int]:
    """按销售日有放回抽取配对区块，返回候选减基准的均值与百分位置信区间。"""
    days = sales_day.to_numpy() if isinstance(sales_day, pd.Series) else np.asarray(sales_day)
    base = np.asarray(baseline, dtype=float)
    cand = np.asarray(candidate, dtype=float)
    if not _aligned(days, base, cand):
        raise ValueError("sales_day、baseline、candidate 必须等长且非空")
    has_missing_day = any(value is None for value in days) if days.dtype == object else False
    if has_missing_day or not np.isfinite(base).all() or not np.isfinite(cand).all():
        raise ValueError("销售日不得缺失，配对指标必须为有限数值")
    if n_resamples < 1 or not 0 < confidence_level < 1:
        raise ValueError("重抽样次数须为正数，置信水平须在 (0, 1) 内")
    # 延用 np.unique 的排序和同一 RNG 流；日块被抽中时，分子和分母一起重复。
    unique_days, codes, day_cnt = np.unique(days, return_inverse=True, return_counts=True)
    n_days = len(unique_days)
    difference = cand - base
    rng = np.random.default_rng(seed)
    draws = np.empty(n_resamples, dtype=float)
    # 按行分批，避免一次分配重抽样数 × 全部销售日的大矩阵。
    batch = max(1, 1_000_000 // n_days)
    # 极端尺度下浮点加法不可结合。保守估算三次成对求和的误差预算，
    # 可能超出 1e-12 时保留旧逐行算术；常规路径优先用 np.bincount 跳过 argsort/split，
    # 若单日样本极多（顺序累加误差上界可能超 1e-13）则回退成对求和防均值漂移。
    max_day_cnt = int(day_cnt.max())
    max_abs_diff = float(np.max(np.abs(difference)))
    eps = np.finfo(float).eps
    sum_depth = 16 + (n_days * max_day_cnt).bit_length()
    use_blocks = 3 * eps * sum_depth * max_abs_diff > 1e-12
    if use_blocks:
        blocks = np.split(np.argsort(codes, kind="stable"), np.cumsum(day_cnt[:-1]))
    elif max_day_cnt * eps * max_abs_diff <= 1e-13:
        day_sum = np.bincount(codes, weights=difference, minlength=n_days)
    elif n_days == 1:
        day_sum = np.array([difference.sum()], dtype=float)
    else:
        blocks = np.split(np.argsort(codes, kind="stable"), np.cumsum(day_cnt[:-1]))
        day_sum = np.array([difference[block].sum() for block in blocks], dtype=float)
    for start in range(0, n_resamples, batch):
        part = draws[start:start + batch]
        sampled = rng.integers(0, n_days, size=(len(part), n_days))
        if use_blocks:
            for i, sample in enumerate(sampled):
                part[i] = difference[np.concatenate([blocks[j] for j in sample])].mean()
        else:
            part[:] = day_sum[sampled].sum(axis=1) / day_cnt[sampled].sum(axis=1)
    tail = (1 - confidence_level) / 2
    low, high = np.quantile(draws, (tail, 1 - tail))
    return {
        "difference_mean": float(difference.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "confidence_level": float(confidence_level),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
    }


# 基础层不能反向导入 dataprep 的 ALL20；测试用权威市场集合逐个核对此表。
_PAIR_SIDES = {
    **dict.fromkeys(("asian_handicap", "asian_handicap_half", "corner_asian",
                     "corner_asian_half", "card_asian"), ("home", "away")),
    **dict.fromkeys(("goal_line", "goal_line_half", "corner_line", "corner_line_half",
                     "card_line"), ("over", "under")),
    **{f"{team}_{suffix}": ("over", "under")
       for team in ("home", "away")
       for suffix in ("goal_ft", "goal_h1", "corner_ft", "corner_h1", "card_ft")},
    "btts": ("yes", "no"),
}
_PAIR_FIELDS = ("fixture_id", "clock", "decision_at", "market", "period", "side", "line", "price_origin")


def canonical_pair_key(fixture_id, clock, decision_at, market, period, side, line, price_origin) -> tuple:
    """方向行 → 七段双边键。line 是该侧的原始盘口，不是宽报价的共同主队线或四分刻度。

    调用方先投影冻结的单一报价版本；不从 pair_id、收盘价或近邻浮点猜键。
    decision_at 需有显式时区，返回 UTC。BTTS 无线为 None，真正的平手盘为 int64(0)。
    """
    if isinstance(fixture_id, bool) or not isinstance(fixture_id, Integral) or not 0 < int(fixture_id) < 2**63:
        raise ValueError("fixture_id 必须是正 int64")
    if not isinstance(clock, str) or not clock or clock.strip() != clock:
        raise ValueError("clock 必须是明确的时钟身份")
    if market not in _PAIR_SIDES or side not in _PAIR_SIDES[market]:
        raise ValueError("未知双边市场或方向不匹配")
    if period != ("half" if market.endswith(("_half", "_h1")) else "full"):
        raise ValueError("period 与市场不匹配")
    if price_origin not in ("observed", "model_derived"):
        raise ValueError("price_origin 须为 observed 或 model_derived")
    stamp = pd.Timestamp(decision_at)
    if pd.isna(stamp) or stamp.tzinfo is None or stamp.nanosecond:
        raise ValueError("decision_at 需要显式时区、至多微秒精度")
    ticks = None
    if market == "btts":
        if not pd.isna(line):
            raise ValueError("btts 只接受无盘口，不接受 0 或占位线")
    else:
        if isinstance(line, bool) or not isinstance(line, (Real, Decimal)):
            raise ValueError("line 需要有限四分之一盘口")
        try:
            num, den = (int(line), 1) if isinstance(line, Integral) else line.as_integer_ratio()
        except (OverflowError, ValueError) as exc:
            raise ValueError("line 需要有限四分之一盘口") from exc
        # 用整数比精确比较绝对容差 1e-9，高位 int64 不途经浮点，负侧变号前后均查溢出。
        q, rem = divmod(4 * num, den)
        if 10**9 * min(rem, den - rem) > den:
            raise ValueError("line 不在四分之一刻度")
        q += 2 * rem > den
        home_q = -q if side == "away" else q
        if not (-(2**63) <= q < 2**63 and -(2**63) <= home_q < 2**63):
            raise ValueError("盘口刻度超出 int64")
        if side in ("over", "under") and q < 0:
            raise ValueError("大小盘不能为负")
        ticks = np.int64(home_q)
    return (np.int64(fixture_id), clock, stamp.tz_convert("UTC"), market, period, ticks, price_origin)


def validate_canonical_pairs(frame: pd.DataFrame) -> dict[tuple, tuple[int, int]]:
    """逐键严格配对，返回 (home,away)/(over,under)/(yes,no) 的原表位置（不是 index 标签）。"""
    missing = set(_PAIR_FIELDS) - set(frame.columns)
    if missing or frame.empty or not frame.columns.is_unique:
        raise ValueError(f"需非空且列名唯一的方向表；缺列 {sorted(missing)}")
    pairs = {}
    for pos, fields in enumerate(frame.loc[:, list(_PAIR_FIELDS)].itertuples(index=False, name=None)):
        key = canonical_pair_key(*fields)
        sides = pairs.setdefault(key, {})
        side = fields[5]
        if side in sides:
            raise ValueError(f"同一双边键出现重复方向 {side}: {key}")
        sides[side] = pos
    result = {}
    for key, sides in pairs.items():
        if len(sides) != 2:
            raise ValueError(f"同键必须有两个互补方向（含 price_origin 与定向盘口）: {key}")
        # 方向若是让盘，同键即两个已经逐行校验的有符号刻度之和恰为 0。
        first, second = _PAIR_SIDES[key[3]]
        result[key] = (sides[first], sides[second])
    return result


def _sales_ordinal(value) -> int:
    """输入是调用方按北京时间正午切好的自然日标签，不把时刻或整数自动猜成日期。"""
    if isinstance(value, str):
        day = date.fromisoformat(value)
        if day.isoformat() == value:
            return day.toordinal()
    if isinstance(value, (datetime, np.datetime64)):
        stamp = pd.Timestamp(value)
        if pd.notna(stamp) and stamp.tzinfo is None and stamp == stamp.normalize():
            return stamp.toordinal()
    elif isinstance(value, date):
        return value.toordinal()
    raise ValueError("销售日与窗界须为不含时刻的 YYYY-MM-DD 日期")


def window_calendar_block_bootstrap(window, sales_day, numerators, denominators=None, *,
                                    window_bounds: Mapping[str, tuple], block_days: int = 7,
                                    n_boot: int = 2000, seed: int = 42) -> dict:
    """按冻结窗界（含首末日）分层，窗内抽连续非环绕日块；同一块同时抽两臂。

    列顺序为基准、候选，差值为候选减基准。传分母比较各自的全样本分率
    （每行 1 即逐行均值），不传则比较总量。每个窗可无单，但缺数不可当空日；
    调用方须先确认数据完整。只有抽样最后的余块可以短于 block_days。
    报告双侧 95% 百分位区间及经验反号尾频（含零）；它不是零假设检验的精确 p。
    p_upper_bound 是零穿越时约定的有限模拟分辨率，不是真实尾概率的置信上界。
    """
    if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, Integral)
           for x in (block_days, n_boot, seed)) or not (0 < block_days < 28 and n_boot >= 2 and seed >= 0):
        raise ValueError("需要 1..27 天块、n_boot >= 2、非负整数 seed")
    win = np.asarray(window, dtype=object)
    if win.ndim != 1 or not len(win) or len(sales_day) != len(win):
        raise ValueError("window 与 sales_day 须等长且非空")
    if not window_bounds or not all(isinstance(k, str) and k for k in window_bounds):
        raise ValueError("必须提供真实窗界，不可用已出单日期反推窗界")
    if not set(win).issubset(window_bounds):
        raise ValueError("观察行包含未知窗口")
    codes, labels = pd.factorize(np.asarray(sales_day))
    if (codes < 0).any():
        raise ValueError("缺失销售日")
    ordinals = np.asarray([_sales_ordinal(day) for day in labels], dtype=np.int64)[codes]

    # 直接在原始两列上锁定全样本点估计，不用日均值、分窗均值或 bootstrap 均值代替。
    num = np.asarray(numerators, dtype=np.float64)
    den = None if denominators is None else np.asarray(denominators, dtype=np.float64)
    if num.shape != (len(win), 2) or not np.isfinite(num).all():
        raise ValueError("两臂分子必须是有限 (N, 2) 数组")
    if den is not None and (den.shape != num.shape or not np.isfinite(den).all()
                            or (den < 0).any() or ((den == 0) & (num != 0)).any()):
        raise ValueError("两臂分母非法；无出单的分子分母须同时为 0")
    point = np.array([num[:, arm].sum() for arm in (0, 1)])
    if den is not None:
        count = np.array([den[:, arm].sum() for arm in (0, 1)])
        if (count == 0).any():
            raise ValueError("全样本分母为 0")
        point /= count
    point_estimate = float(point[1] - point[0])

    values = num if den is None else np.column_stack((num, den))
    draws = np.zeros((n_boot, values.shape[1]), dtype=np.float64)
    rng = np.random.default_rng(seed)
    calendars = {}
    for name in sorted(window_bounds):
        first, last = map(_sales_ordinal, window_bounds[name])
        n_days = last - first + 1
        if n_days <= block_days:
            raise ValueError(f"{name}: 窗口须长于日块，不可用整窗假造零方差")
        mask = win == name
        offsets = ordinals[mask] - first
        if np.any((offsets < 0) | (offsets >= n_days)):
            raise ValueError(f"{name}: 观察行在冻结窗界外")
        daily = np.zeros((n_days, values.shape[1]), dtype=np.float64)
        np.add.at(daily, offsets, values[mask])
        calendars[name] = {"calendar_days": n_days, "empty_days": n_days - int(np.unique(offsets).size)}
        # 非环绕移动块；最后不足一整块时也在全窗均匀抽一个合法短块。
        prefix = np.vstack((np.zeros(values.shape[1]), daily.cumsum(axis=0)))
        full, remainder = divmod(n_days, block_days)
        for length, number in ((block_days, full), (remainder, int(remainder > 0))):
            if not number:
                continue
            starts = rng.integers(0, n_days - length + 1, size=(n_boot, number))
            draws += (prefix[starts + length] - prefix[starts]).sum(axis=1)
    if not np.isfinite(point_estimate) or not np.isfinite(draws).all():
        raise ValueError("点估计或抽样结果非有限")
    undefined = 0 if den is None else int((draws[:, 2:] <= 0).any(axis=1).sum())
    report = {"point_estimate": point_estimate, "block_days": int(block_days), "n_boot": int(n_boot),
              "seed": int(seed), "windows": calendars, "draws_undefined": undefined}
    if undefined:
        # 不给空样本补 0，也不静默丢弃空分母抽样后报告条件区间。
        return dict(report, status="INSUFFICIENT_EVIDENCE", se=None, ci_low=None, ci_high=None,
                    p_value=None, p_upper_bound=None)
    scores = draws[:, :2] if den is None else draws[:, :2] / draws[:, 2:]
    delta = scores[:, 1] - scores[:, 0]
    if not np.isfinite(delta).all():
        raise ValueError("抽样差值非有限")
    low, high = np.quantile(delta, (0.025, 0.975))
    crossings = np.count_nonzero(np.sign(point_estimate) * delta <= 0)
    return dict(report, status="OK", se=float(delta.std(ddof=1)), ci_low=float(low), ci_high=float(high),
                p_value=float(crossings / n_boot) if crossings else None,
                p_upper_bound=None if crossings else 1 / n_boot)


def paired_common_fixture_day_bootstrap(frame, reference, candidate, columns, *, n_resamples=2000):
    """共同机会池中的每场占一行，未入选的一侧补零，按销售日抽块。"""
    days = frame.drop_duplicates("match_id").set_index("match_id").sales_day
    if days.index.dtype != np.dtype("int64"):
        raise ValueError("Bootstrap 比赛 ID 必须是 int64")
    ref, cand = (book.set_index("match_id", verify_integrity=True) for book in (reference, candidate))
    if not ref.index.isin(days.index).all() or not cand.index.isin(days.index).all():
        raise ValueError("配对选单包含共同机会池之外的比赛")
    paired = {}
    for col in columns:
        a, b = (book[col].reindex(days.index, fill_value=0) for book in (ref, cand))
        paired[col] = (a, b, paired_block_bootstrap(days, a, b, n_resamples=n_resamples, seed=42))
    return days, paired


def count_distribution_metrics(mass: Sequence[Sequence[float]],
                               outcomes: Sequence[int]) -> dict[str, float]:
    """对固定整数支撑 0..K 的结果分布计算 NLL/MAE/Bias/离散 CRPS。

    MAE 和 Bias 使用期望值，Bias 为预测减实绩；NLL 沿用二元诊断的
    1e-15 数值下限。输入必须是已归一的概率，不自动修正或补齐尾部。
    """
    prob = np.asarray(mass, dtype=float)
    truth = np.asarray(outcomes, dtype=float)
    if prob.ndim != 2 or truth.ndim != 1 or not len(truth) or prob.shape[0] != len(truth) or not prob.shape[1]:
        raise ValueError("需要非空的逐场分布与等长实绩")
    if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)) or not np.allclose(
        prob.sum(axis=1), 1, rtol=0, atol=1e-8
    ):
        raise ValueError("每场必须提供完整归一的概率质量")
    width = prob.shape[1]
    if not np.isfinite(truth).all() or np.any((truth < 0) | (truth >= width) | (truth != np.floor(truth))):
        raise ValueError("实绩必须落在整数分布的支撑内")
    support = np.arange(width)
    error = prob @ support - truth
    observed = prob[np.arange(len(truth)), truth.astype(np.int64)]
    cdf_error = np.cumsum(prob, axis=1)[:, :-1] - (support[:-1] >= truth[:, None])
    return {
        "nll": float(-np.log(np.maximum(observed, 1e-15)).mean()),
        "mae": float(np.abs(error).mean()),
        "bias": float(error.mean()),
        "crps": float(np.square(cdf_error).sum(axis=1).mean()),
    }


def coverage_funnel(eligible_keys: set, stages: dict[str, set]) -> dict[str, Any]:
    """每百个合法机会的漏斗；集合必须逐关收窄，不用行数代替场次。"""
    if not eligible_keys:
        if any(stages.values()):
            raise ValueError("没有合法机会时，后续阶段不得出现机会")
        return {"status": "INSUFFICIENT_EVIDENCE", "eligible": 0, "stages": {}}
    n = len(eligible_keys)
    previous = eligible_keys
    result = {}
    for name, keys in stages.items():
        if not keys <= previous:
            raise ValueError(f"阶段 {name} 包含上游不存在的机会")
        result[name] = {"count": len(keys), "per_100_eligible": 100 * len(keys) / n}
        previous = keys
    return {"status": "OK", "eligible": n, "stages": result}


def _evaluation_keys(rows):
    """同一产品、时钟、来源内比较；盘口是已冻结的键，不按赔率或邻近盘口模糊配对。"""
    from numbers import Integral, Real

    fields = ("match_id", "market", "line_key", "side")
    values = (rows.loc[:, list(fields)].itertuples(index=False, name=None)
              if hasattr(rows, "itertuples") else (tuple(row[key] for key in fields) for row in rows))
    result = {}
    for index, (mid, market, line, side) in enumerate(values):
        if isinstance(mid, bool) or not isinstance(mid, Integral) or not 0 < int(mid) < 2**63:
            raise ValueError("match_id must fit positive int64")
        if not all(isinstance(s, str) and s and s == s.strip() for s in (market, side)):
            raise ValueError("invalid market/side")
        # 字符串键保留字面身份，数值键用精确分数，禁止浮点舍入后对上不同线。
        if isinstance(line, str) and line and line == line.strip():
            token = ("text", line)
        elif not isinstance(line, bool) and isinstance(line, Real) and np.isfinite(line):
            n, d = (int(line), 1) if isinstance(line, Integral) else line.as_integer_ratio()
            token = ("number", n, d)
        else:
            raise ValueError("line_key must be explicit and finite")
        key = (int(np.int64(mid)), market, token, side)
        if key in result:
            raise ValueError("duplicate exact key")
        result[key] = index
    if not result:
        raise ValueError("empty comparison denominator")
    return result


def align_exact_keys(baseline, candidate, *, eligible=None, min_coverage=1.0,
                     allow_low_coverage: bool = False) -> dict[str, Any]:
    """返回共同有序行索引、身份及相对合法池的覆盖；任何两臂间的键差异均拒绝。"""
    from infrastructure.contracts import digest_json

    if (type(allow_low_coverage) is not bool or isinstance(min_coverage, bool)
            or not isinstance(min_coverage, (int, float)) or not 0 <= min_coverage <= 1):
        raise ValueError("invalid coverage controls")
    left, right = _evaluation_keys(baseline), _evaluation_keys(candidate)
    if left.keys() != right.keys():
        raise ValueError(f"exact key sets differ: baseline_only={len(left.keys()-right.keys())}, "
                         f"candidate_only={len(right.keys()-left.keys())}")
    universe = _evaluation_keys(eligible) if eligible is not None else left
    if not left.keys() <= universe.keys():
        raise ValueError("comparison contains ineligible keys")
    ordered = sorted(left)
    coverage = len(ordered) / len(universe)
    if coverage < min_coverage and not allow_low_coverage:
        raise ValueError("coverage below required minimum")
    return {"key_set_hash": digest_json(ordered), "paired_rows": len(ordered),
            "eligible_rows": len(universe), "coverage": coverage,
            "dropped_rows": len(universe) - len(ordered),
            "baseline_indices": np.asarray([left[k] for k in ordered], dtype=np.int64),
            "candidate_indices": np.asarray([right[k] for k in ordered], dtype=np.int64)}


def ww_day_stability(settled_tickets) -> dict[str, Any]:
    """每张已结算 WW 票一行；sales_day 是调用方按北京时间正午切好的销售日，不是 UTC 日。"""
    from datetime import date
    from decimal import Decimal
    from numbers import Real

    days = {}
    for ticket in settled_tickets:
        day, hit, pnl = ticket["sales_day"], ticket["hit"], ticket["net_pnl"]
        if not isinstance(day, str) or date.fromisoformat(day).isoformat() != day:
            raise ValueError("sales_day must be YYYY-MM-DD")
        if not isinstance(hit, (bool, np.bool_)) or isinstance(pnl, bool) or not isinstance(pnl, (Real, Decimal)):
            raise ValueError("WW requires settled hit and net_pnl in one consistent unit")
        # 十进制现金加总：平本日不能被二进制浮点误差变成净盈利日。
        amount = Decimal(str(pnl))
        if not amount.is_finite():
            raise ValueError("WW net_pnl must be finite")
        any_hit, total = days.get(day, (False, Decimal(0)))
        days[day] = (any_hit or bool(hit), total + amount)
    if not days:
        raise ValueError("WW needs at least one settled sales day")
    return {"active_days": len(days), "primary_metric": "net_profitable_day_rate",
            "hit_day_rate": sum(hit for hit, _ in days.values()) / len(days),
            "net_profitable_day_rate": sum(pnl > 0 for _, pnl in days.values()) / len(days)}


def _zpen_parts(valid: pd.DataFrame, cal: pd.DataFrame, metadata: dict[str, Any], track: str) -> tuple[np.ndarray, np.ndarray]:
    """同窗算一次冻结标尺、原始底分和单位 zpen 扣分。"""
    raw_parts: list[tuple[float, np.ndarray]] = []
    penalty_parts: list[tuple[float, np.ndarray]] = []
    direct_parts: list[tuple[float, np.ndarray]] = []
    for idx, component in enumerate(metadata["components"]):
        views = list(component["views"])
        weight = float(component["weight"])
        family_weights = {str(key): float(value) for key, value in component.get("family_weights", FAMILY_WEIGHTS).items()}
        va_duals = {(view, fam): valid[f"comp__{idx}__{view}__{fam}"].to_numpy(dtype=float)
                    for view in views for fam in family_weights}
        cal_duals = {(view, fam): cal[f"comp__{idx}__{view}__{fam}"].to_numpy(dtype=float)
                     for view in views for fam in family_weights}
        scales = compute_ref_scales_from_duals(cal, cal_duals, views, family_weights,
                                                cal_rounds=metadata.get("cal_rounds"))
        # zpen 对 gamma 线性；gamma=1 提取原始分数与单位扣分供各档共用。
        bundle = combine_view_family_duals(valid, va_duals, views, family_weights, scales,
                                            zpen_gamma=1.0, mkt_zcal=False, return_bundle=True)
        direct = combine_view_family_duals(valid, va_duals, views, family_weights, scales,
                                            zpen_gamma=0.30, mkt_zcal=False, return_bundle=True)
        raw_parts.append((weight, bundle["score_raw_odd"]))
        penalty_parts.append((weight, bundle["peer_conflict_penalty"]))
        direct_parts.append((weight, direct["score_policy"]))
    raw = combine_spec_component_scores(raw_parts)
    penalty = combine_spec_component_scores(penalty_parts)
    cached = raw - 0.30 * penalty
    direct = combine_spec_component_scores(direct_parts)
    error = float(np.max(np.abs(cached - direct))) if len(cached) else 0.0
    ZPEN_MAX_ABS_ERROR[track] = max(ZPEN_MAX_ABS_ERROR[track], error)
    if error > 1e-12:
        raise AssertionError(f"{track} 轨 zpen 线性缓存与现役重放误差超过 1e-12：{error:.3g}")
    return raw, penalty


def _r5_pool(oof: pd.DataFrame, active: dict[str, Any]) -> pd.DataFrame:
    pool = POOL_ALIASES.get(str(active.get("pool", "all_20")), str(active.get("pool", "all_20")))
    frame = filter_pool(oof, pool)
    return frame.loc[pd.to_numeric(frame["round_no"], errors="coerce").ge(int(active.get("min_season_round", 5)))].copy()


def _week_context(base: pd.DataFrame) -> tuple[int, dict[str, int], dict[str, int]]:
    matches = base.drop_duplicates(["season", "match_id"])
    dev = matches.loc[matches["season"].astype(str).isin(DEV_SEASONS)]
    season_weeks = {season: int(dev.loc[dev["season"].astype(str).eq(season), "sales_week"].nunique()) for season in DEV_SEASONS}
    season_weeks[REFERENCE_SEASON] = int(matches.loc[matches["season"].astype(str).eq(REFERENCE_SEASON), "sales_week"].nunique())
    return int(dev["sales_week"].nunique()), season_weeks, {
        season: int(matches.loc[matches["season"].astype(str).eq(season), "match_id"].nunique())
        for season in (*DEV_SEASONS, REFERENCE_SEASON)
    }


def _track_market_regular_thresholds(track: str, active: dict[str, Any]) -> dict[str, float] | None:
    """仅临场轨道返回指定玩法降档门槛，早盘始终为 None。"""
    if track == "early":
        return None
    raw = active.get("live_market_regular_thresholds")
    if not isinstance(raw, dict) or not raw:
        return None
    return {str(k): float(v) for k, v in raw.items()}


def _track_baseline_config(track: str, active: dict[str, Any]) -> tuple[float, str]:
    """按轨道解析现役正式门槛与基准 zpen 变体（临场对齐 live_j1 zpen=0.15@1.82，早盘对齐 zpen=0.30@1.85）。"""
    track_key = "early" if track == "early" else "live"
    base_reg = float((active.get("thresholds") or {}).get("regular", 1.8))
    track_cfg = (active.get("track_thresholds") or {}).get(track_key) or {}
    regular = float(track_cfg.get("regular", base_reg))
    baseline_variant = "+zpen_0.30" if track == "early" else "+zpen_0.15"
    return regular, baseline_variant
