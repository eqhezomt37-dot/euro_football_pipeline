"""EXP-ZC-V33 主线 C 核心引擎：零泄漏体彩自稀释账本、任 9 非矩形票池 (T3/T4) 与因果 B0 避火锅定档。

严格沿用 EXP-ZC-v2 已验收数学口径，全程只读数据库，不依赖任何已清理的历史模块。
"""
from __future__ import annotations

import os
for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"

from datetime import date, datetime, timedelta, timezone
import json
import math
from operator import index
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BJT = timezone(timedelta(hours=8))
OPTIONS = ("3", "1", "0")
_DIGITS = np.arange(14)
_POW3 = (3 ** _DIGITS).astype(np.int32)
_RESULT_CODES = {opt: i for i, opt in enumerate((*OPTIONS, "*"))}
_SPLIT_PERCENTS = (50, 67, 75)
_POST_PROMO_DATE = date(2025, 11, 1)
_TICKET_CAP_YUAN = 5_000_000.0
_TIERS = (("sfc_first", "sfc", 0.448), ("sfc_second", "sfc", 0.192), ("rj9", "rj9", 0.64))
_TOP_COUNTS = (1, 2, 5)
_PAIR_BLOCK_SIZE = 5
CAP_YUAN = 50_000.0


# ── 基础解析与只读连接 ─────────────────────────────────────────
def open_ro_sqlite(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{Path(db_path).resolve().as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def parse_float(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    if isinstance(value, (int, float, np.number)):
        f = float(value)
        return f if math.isfinite(f) else None
    text = str(value).strip().replace(",", "").replace("元", "")
    if not text or text in ("-", "--", "None", "nan", "NaN"):
        return None
    try:
        f = float(text)
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def parse_int(value: Any) -> int | None:
    f = parse_float(value)
    return int(round(f)) if f is not None else None


def _prize_name(row: dict) -> str:
    return str(row.get("prizeLevel") or row.get("prizeName") or row.get("name") or "")


def _dt(value: str | datetime | pd.Timestamp | None, default_tz: timezone = BJT) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return None
        value = value.to_pydatetime()
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if value.tzinfo is None:
        return value.replace(tzinfo=default_tz)
    return value


def _bjt_date(value: Any) -> date | None:
    ts = _dt(value or None)
    return ts.astimezone(BJT).date() if ts is not None else None


def issue_sort_key(value: object) -> tuple[int, int | str]:
    text = str(value)
    return (0, int(text)) if text.isdigit() else (1, text)


def devig_1x2(h: Any, d: Any, a: Any) -> tuple[float, float, float] | None:
    fh, fd, fa = parse_float(h), parse_float(d), parse_float(a)
    if fh is None or fd is None or fa is None:
        return None
    if fh <= 1.0 or fd <= 1.0 or fa <= 1.0:
        return None
    inv = np.array([1.0 / fh, 1.0 / fd, 1.0 / fa], dtype=float)
    p = inv / inv.sum()
    return (float(p[0]), float(p[1]), float(p[2]))


def consensus_devig_1x2(quotes: list[tuple[Any, Any, Any]]) -> tuple[float, float, float] | None:
    """多庄（WW / Crown / Pinnacle）对数几何均值去水，严格单调保序。"""
    valid = [p for h, d, a in quotes if (p := devig_1x2(h, d, a)) is not None]
    if not valid:
        return None
    arr = np.asarray(valid, dtype=float)
    log_mean = np.mean(np.log(np.clip(arr, 1e-12, 1.0)), axis=0)
    log_mean -= log_mean.max()
    p = np.exp(log_mean)
    p /= p.sum()
    return (float(p[0]), float(p[1]), float(p[2]))


# ── EXP-ZC-v2 制度核算、派奖拆账与自稀释双账本 ───────────────────
def _json_value(value: Any, empty: Any) -> Any:
    if isinstance(value, (str, bytes)):
        try:
            value = json.loads(value)
        except ValueError:
            return empty
    return value if isinstance(value, type(empty)) else empty


def _prize_amount(row: dict) -> float | None:
    amount = parse_float(row.get("stakeAmount"))
    return amount if amount is not None else parse_float(row.get("stakeAmountFormat"))


def build_known_rollover_map(issues: list[dict]) -> dict[str, dict]:
    """按期号严格回溯至开奖日早于本期截售日的最近一期，零未来滚存泄漏。"""
    ordered = sorted(map(dict, issues), key=lambda x: issue_sort_key(x["draw_num"]))
    draw_dates = [_bjt_date(x.get("draw_time")) for x in ordered]
    issue_keys = [issue_sort_key(x["draw_num"]) for x in ordered]
    known: dict[str, dict] = {}
    for idx, curr in enumerate(ordered):
        sale_date = _bjt_date(curr.get("sale_end_time"))
        source = None
        if sale_date is not None:
            source = next(
                (
                    k
                    for k in range(idx - 1, -1, -1)
                    if draw_dates[k] is not None
                    and draw_dates[k] < sale_date
                    and issue_keys[k] < issue_keys[idx]
                ),
                None,
            )
        prev = ordered[source] if source is not None else {}
        lag = idx - source if source is not None else 0
        known[str(curr["draw_num"])] = {
            "known_pool_yuan": float(prev.get("sfc_pool_balance") or 0.0),
            "source_draw_num": str(prev["draw_num"]) if prev else None,
            "is_immediate_prev_known": lag == 1,
            "lag_issues": lag,
        }
    return known


def parse_issue_promotion(issue: dict) -> dict:
    """拆出基础与派奖单注金额，默认主表仅使用不含派奖的基础奖金。"""
    issue = dict(issue)
    raw = _json_value(_json_value(issue.get("raw_json"), {}).get("value"), {})
    rows = _json_value(issue.get("prize_list_json"), []) or _json_value(raw.get("prizeLevelList"), [])
    tier_by_group = {"10": "sfc_first", "20": "sfc_second", "1010": "rj9"}
    base_rows: dict[str, dict] = {}
    promo_rows: dict[str, list[dict]] = {}
    for row in rows:
        name = _prize_name(row)
        tier = tier_by_group.get(str(row.get("group")))
        if tier is None:
            if "一等" in name:
                tier = "sfc_first"
            elif "二等" in name:
                tier = "sfc_second"
            elif "任" in name:
                tier = "rj9"
            else:
                continue
        if str(row.get("awardType")) == "1" or "派奖" in name or "派奖" in str(row.get("prizeLevel")):
            promo_rows.setdefault(tier, []).append(row)
        else:
            base_rows[tier] = row

    sfc_promo = str(raw.get("lotteryPromotionFlag")).lower() in ("1", "true") or "sfc_first" in promo_rows or "sfc_second" in promo_rows
    rj9_promo = str(raw.get("lotteryPromotionFlagRj")).lower() in ("1", "true") or "rj9" in promo_rows
    draw_date = _bjt_date(issue.get("draw_time"))
    result: dict[str, Any] = {
        "is_promo_sfc": sfc_promo,
        "is_promo_rj9": rj9_promo,
        "is_promo_any": sfc_promo or rj9_promo,
        "is_post_2025_11": draw_date is not None and draw_date >= _POST_PROMO_DATE,
    }
    for tier, _, _ in _TIERS:
        base_row = base_rows.get(tier, {})
        promo = promo_rows.get(tier, [])
        base = _prize_amount(base_row)
        count = parse_int(base_row.get("stakeCount"))
        if count is None:
            count = parse_int(issue.get(f"{tier}_count"))
        if base is None and not promo:
            base = parse_float(issue.get(f"{tier}_amount"))
        promo_amount = promo_pool = 0.0
        for row in promo:
            amount = _prize_amount(row) or 0.0
            promo_count = parse_int(row.get("stakeCount"))
            total = parse_float(row.get("totalPrizeamount"))
            promo_amount += amount
            if total is None:
                total = amount * ((count or 0) if promo_count is None else promo_count)
            promo_pool += total
        result.update({
            f"{tier}_base_yuan": base or 0.0,
            f"{tier}_base_count": count,
            f"{tier}_promo_yuan": promo_amount,
            f"{tier}_total_yuan": (base or 0.0) + promo_amount,
            f"{tier}_promo_pool_yuan": promo_pool,
        })
    return result


def settle_dual_ledger_issue(
    issue: dict,
    stake_yuan: float,
    *,
    first_hits: int = 0,
    second_hits: int = 0,
    rj9_hits: int = 0,
    prev_known_pool: float = 0.0,
    include_promo: bool = False,
) -> dict:
    """同时计算 Shadow 公告回款与自稀释 J/(L+n) 机构回款。"""
    prizes = parse_issue_promotion(issue)
    hits = (first_hits, second_hits, rj9_hits)
    stake_yuan = float(stake_yuan)
    if not np.isfinite(stake_yuan) or stake_yuan < 0:
        raise ValueError("stake_yuan 必须是非负有限金额")
    if any(hit < 0 or int(hit) != hit for hit in hits):
        raise ValueError("中奖注数必须是非负整数")

    shadow = diluted = shadow_promo = diluted_promo = 0.0
    for (tier, game, rate), hit in zip(_TIERS, hits):
        if not hit:
            continue
        count = prizes[f"{tier}_base_count"] or 0
        amount = prizes[f"{tier}_base_yuan"]
        if count:
            shadow += hit * amount
            pool = count * amount
        else:
            pool = rate * float(issue.get(f"{game}_sale_amount") or 0.0)
            if tier == "sfc_first":
                pool = max(float(issue.get("sfc_pool_balance") or 0.0), pool + prev_known_pool)
        diluted += hit * min(_TICKET_CAP_YUAN, pool / (count + hit))
        if include_promo:
            if count:
                shadow_promo += hit * prizes[f"{tier}_promo_yuan"]
            diluted_promo += hit * prizes[f"{tier}_promo_pool_yuan"] / (count + hit)
    shadow += shadow_promo
    diluted += diluted_promo
    return {
        "draw_num": str(issue["draw_num"]),
        "stake_yuan": stake_yuan,
        "first_hits": int(first_hits),
        "second_hits": int(second_hits),
        "rj9_hits": int(rj9_hits),
        "is_promo": bool(prizes["is_promo_any"]),
        "shadow_payout_yuan": float(shadow),
        "shadow_net_yuan": float(shadow - stake_yuan),
        "diluted_payout_yuan": float(diluted),
        "diluted_net_yuan": float(diluted - stake_yuan),
    }


def _roi(stake: float, payout: float) -> float | None:
    return float((payout - stake) / stake) if stake > 0 else None


def summarize_ledger_diagnostics(
    ledger: list[dict],
    payout_key: str = "diluted_payout_yuan",
    cap_yuan: float = CAP_YUAN,
) -> dict:
    indexed: dict[str, dict] = {}
    for row in ledger:
        k = str(row["draw_num"])
        if k in indexed:
            raise ValueError(f"账本期号重复: {k}")
        indexed[k] = row
    rows = [indexed[k] for k in sorted(indexed, key=issue_sort_key)]
    stake = np.asarray([r["stake_yuan"] for r in rows], dtype=float)
    payout = np.asarray([r[payout_key] for r in rows], dtype=float)
    stake_sum, payout_sum = float(stake.sum()), float(payout.sum())
    capped_sum = float(np.minimum(payout, cap_yuan).sum())
    net = payout - stake
    equity = np.r_[0.0, np.cumsum(net)] if len(rows) else np.array([0.0])
    losing = np.flatnonzero(np.diff(np.r_[False, net < 0, False])) if len(rows) else np.array([], dtype=int)
    losing_runs = losing[1::2] - losing[::2] if len(losing) else np.array([], dtype=int)
    conc = float(np.dot(payout, payout)) if len(rows) else 0.0
    top_order = np.argsort(-payout, kind="stable") if len(rows) else np.array([], dtype=int)
    first = np.asarray([bool(r.get("first_hits") or r.get("rj9_hits")) for r in rows], dtype=bool)
    res: dict[str, Any] = {
        "issues": len(rows),
        "stake_yuan": stake_sum,
        "payout_yuan": payout_sum,
        "net_profit_yuan": float(payout_sum - stake_sum),
        "roi": _roi(stake_sum, payout_sum),
        "first_hit_rate": float(np.mean(first)) if rows else None,
        "max_drawdown_yuan": float(np.max(np.maximum.accumulate(equity) - equity)),
        "longest_losing_periods": int(losing_runs.max(initial=0)),
        "capped_payout_yuan": capped_sum,
        "capped_roi": _roi(stake_sum, capped_sum),
        "n_conc": float(payout_sum ** 2 / conc) if conc > 0 else 0.0,
    }
    for cnt in _TOP_COUNTS:
        keep = top_order[cnt:]
        res[f"ex_top{cnt}_roi"] = _roi(float(stake[keep].sum()), float(payout[keep].sum()))
    return res


def _paired_t_stat(diffs: np.ndarray, block_size: int) -> float | None:
    starts = np.arange(0, diffs.size, block_size)
    if starts.size < 2 or diffs.min() == diffs.max():
        return None
    centered = np.add.reduceat(diffs - diffs.mean(), starts)
    stderr_sum = float(np.sqrt((starts.size / (starts.size - 1)) * np.dot(centered, centered)))
    return float(diffs.sum() / stderr_sum) if stderr_sum > 0 else None


def compare_paired_ledgers(
    baseline_ledger: list[dict],
    candidate_ledger: list[dict],
    payout_key: str = "diluted_payout_yuan",
    cap_yuan: float = CAP_YUAN,
) -> dict:
    base_map = {str(r["draw_num"]): r for r in baseline_ledger}
    cand_map = {str(r["draw_num"]): r for r in candidate_ledger}
    draws = sorted(base_map.keys() & cand_map.keys(), key=issue_sort_key)
    if not draws:
        return {"issues": 0, "total_net_diff_yuan": 0.0, "capped_net_diff_yuan": 0.0, "roi_diff": None, "block_t_stat": None}
    b_s = np.asarray([base_map[d]["stake_yuan"] for d in draws], dtype=float)
    b_p = np.asarray([base_map[d][payout_key] for d in draws], dtype=float)
    c_s = np.asarray([cand_map[d]["stake_yuan"] for d in draws], dtype=float)
    c_p = np.asarray([cand_map[d][payout_key] for d in draws], dtype=float)
    diffs = (c_p - c_s) - (b_p - b_s)
    capped_diffs = (np.minimum(c_p, cap_yuan) - c_s) - (np.minimum(b_p, cap_yuan) - b_s)
    top_order = np.argsort(-np.maximum(b_p, c_p), kind="stable")
    roi_diffs: dict[str, float | None] = {}
    for cnt in (0, *_TOP_COUNTS):
        keep = top_order[cnt:]
        br = _roi(float(b_s[keep].sum()), float(b_p[keep].sum()))
        cr = _roi(float(c_s[keep].sum()), float(c_p[keep].sum()))
        key = f"ex_top{cnt}_roi_diff" if cnt else "roi_diff"
        roi_diffs[key] = (cr - br) if (br is not None and cr is not None) else None
    return {
        "issues": len(draws),
        "total_net_diff_yuan": float(diffs.sum()),
        "capped_net_diff_yuan": float(capped_diffs.sum()),
        "win_rate": float(np.mean(diffs > 0)),
        "block_t_stat": _paired_t_stat(diffs, _PAIR_BLOCK_SIZE),
        **roi_diffs,
    }


# ── 任 9 精确 DP / 非矩形 T3 / 双组 T4 ─────────────────────────
def _ranked(probabilities: tuple[float, float, float]) -> list[tuple[str, float]]:
    by_opt = dict(zip(OPTIONS, probabilities))
    return sorted(by_opt.items(), key=lambda x: (-x[1], OPTIONS.index(x[0])))


def solve9_rect(matches: list[dict], budget_yuan: int) -> dict | None:
    """矩形任 9 精确 DP（budget_yuan 为人民币元，2 元/注）。"""
    budget = index(budget_yuan) // 2
    available = [(i, m) for i, m in enumerate(matches) if m.get("probabilities") is not None]
    if len(available) < 9 or budget < 1:
        return None
    states: dict[tuple[int, int], tuple[float, list[tuple[int, int]]]] = {(0, 1): (0.0, [])}
    for orig_idx, match in available:
        next_states = dict(states)
        ranked = _ranked(match["probabilities"])
        cums = [sum(p for _, p in ranked[:k]) for k in (1, 2, 3)]
        logs = [math.log(max(c, 1e-300)) for c in cums]
        for (cnt, cost), (score, picks) in states.items():
            if cnt >= 9:
                continue
            for k in (1, 2, 3):
                nc = cost * k
                if nc > budget:
                    continue
                key = (cnt + 1, nc)
                val = score + logs[k - 1]
                if key not in next_states or val > next_states[key][0]:
                    next_states[key] = (val, picks + [(orig_idx, k)])
        states = next_states
    feasible = [(k, v) for k, v in states.items() if k[0] == 9]
    if not feasible:
        return None
    (_, cost), (score, picks) = max(feasible, key=lambda x: x[1][0])
    picks_sorted = sorted(picks, key=lambda x: x[0])
    selected_indices = [i for i, _ in picks_sorted]
    ks = [k for _, k in picks_sorted]
    selections = [[o for o, _ in _ranked(matches[i]["probabilities"])[:k]] for i, k in picks_sorted]
    return {
        "selected_indices": selected_indices,
        "ks": ks,
        "selections": selections,
        "tickets_count": int(cost),
        "stake_yuan": int(cost) * 2,
        "h0": float(math.exp(score)),
    }


def count9(results: list[str], selections: list[list[str]]) -> tuple[int, int]:
    mult = [len(ch) if res == "*" else (1 if res in ch else 0) for res, ch in zip(results, selections)]
    miss = sum(v == 0 for v in mult)
    return (math.prod(mult) if miss == 0 else 0), miss


def _all_products(probs: np.ndarray) -> np.ndarray:
    products = probs[0]
    for row in probs[1:]:
        products = (row[:, None] * products).ravel()
    return products


def _decode(codes: np.ndarray, width: int) -> np.ndarray:
    return (codes[:, None] // _POW3[:width] % 3).astype(np.uint8)


def solve9_top_m(
    matches: list[dict],
    budget_yuan: int,
    selected_indices: list[int] | None = None,
    target_tickets: int | None = None,
) -> dict | None:
    """T3：在基线选定的 9 场内做 3^9 全枚举 Top-M 单式票。"""
    max_t = index(budget_yuan) // 2
    count = min(max_t, 3**9) if target_tickets is None else index(target_tickets)
    if count <= 0:
        return None
    if selected_indices is None:
        base = solve9_rect(matches, budget_yuan)
        if base is None:
            return None
        selected_indices = base["selected_indices"]
    selected = sorted(index(i) for i in selected_indices)
    probs = np.asarray([matches[i]["probabilities"] for i in selected], dtype=float)
    products = _all_products(probs)
    partition = np.argpartition(-products, count - 1)
    cutoff = products[partition[count - 1]]
    better = partition[:count][products[partition[:count]] > cutoff]
    codes = np.concatenate((better, np.flatnonzero(products == cutoff)[: count - len(better)]))
    codes = codes[np.lexsort((codes, -products[codes]))]
    return {
        "selected_indices": selected,
        "tickets": _decode(codes, 9),
        "tickets_count": int(count),
        "stake_yuan": int(count) * 2,
        "h0": float(products[codes].sum()),
    }


def settle_rj9_tickets(results_9: list[str], tickets: np.ndarray) -> int:
    res = np.array([_RESULT_CODES.get(item, 99) for item in results_9], dtype=np.uint8)
    misses = np.count_nonzero((tickets != res) & (res != 3), axis=1)
    return int(np.count_nonzero(misses == 0))


def _solve_fixed9_rect(covers: np.ndarray, budgets: np.ndarray):
    n = len(covers)
    scores = np.full((3, n, 10, 10), -1.0)
    paths = np.zeros(scores.shape, dtype=np.int32)
    scores[0, :, 0, 0] = 1.0
    best = scores[0].copy()
    path = paths[0].copy()
    group = np.arange(n)[:, None, None]
    axis = np.arange(10)
    for j in range(9):
        scores[0] = np.where(best >= 0, best * covers[:, j, 0, None, None], -1.0)
        scores[1, :, 1:] = np.where(best[:, :-1] >= 0, best[:, :-1] * covers[:, j, 1, None, None], -1.0)
        scores[2, :, :, 1:] = np.where(best[:, :, :-1] >= 0, best[:, :, :-1] * covers[:, j, 2, None, None], -1.0)
        paths[0] = path + (1 << (2 * j))
        paths[1, :, 1:] = path[:, :-1] + (2 << (2 * j))
        paths[2, :, :, 1:] = path[:, :, :-1] + (3 << (2 * j))
        winner = scores.argmax(axis=0)
        best = scores[winner, group, axis[:, None], axis]
        path = paths[winner, group, axis[:, None], axis]
    costs = ((2 ** axis[:, None]) * (3 ** axis)).ravel()
    feasible = np.where(costs <= budgets[:, :, None], best.reshape(n, 1, -1), -1.0)
    winner = feasible.argmax(axis=2)
    packed = np.take_along_axis(path.reshape(n, -1), winner, axis=1)
    ks = (packed[:, :, None] >> (2 * _DIGITS[:9])) & 3
    return ks, costs[winner], np.take_along_axis(feasible, winner[:, :, None], axis=2)[:, :, 0]


def _rect_plan(indices: np.ndarray, ks: np.ndarray, order: np.ndarray, tickets: int, h0: float) -> dict:
    selections = [[OPTIONS[k] for k in order[i, : int(cnt)]] for i, cnt in zip(indices, ks)]
    return {
        "selected_indices": list(map(int, indices)),
        "selections": selections,
        "tickets_count": int(tickets),
        "stake_yuan": int(tickets) * 2,
        "h0": float(h0),
    }


def solve9_two_group_swap(matches: list[dict], budget_yuan: int) -> dict | None:
    """T4：枚举一场替换组，按精确容斥选择双组矩形或单组基线。"""
    count = index(budget_yuan) // 2
    base = solve9_rect(matches, budget_yuan)
    if base is None:
        return None
    available = np.array([i for i, m in enumerate(matches) if m.get("probabilities") is not None], dtype=int)
    s0 = np.array(base["selected_indices"], dtype=int)
    probs = np.array(
        [m["probabilities"] if m.get("probabilities") is not None else (0.0, 0.0, 0.0) for m in matches],
        dtype=float,
    )
    order = np.argsort(-probs, axis=1, kind="stable")
    covers = np.cumsum(np.take_along_axis(probs, order, axis=1), axis=1)
    b_ks = np.array(base["ks"], dtype=int)
    r0 = _rect_plan(s0, b_ks, order, base["tickets_count"], float(covers[s0, b_ks - 1].prod()))
    r1, union = None, r0["h0"]
    others = np.setdiff1d(available, s0)
    if len(others) and count >= 2:
        removed = np.repeat(np.arange(9), len(others))
        s1 = np.broadcast_to(s0, (len(removed), 9)).copy()
        s1[np.arange(len(s1)), removed] = np.tile(others, 9)
        left = np.clip(count * np.array(_SPLIT_PERCENTS) // 100, 1, count - 1)
        budgets = np.vstack((left, np.broadcast_to(count - left, (len(s1), len(left)))))
        ks, costs, h0 = _solve_fixed9_rect(covers[np.vstack((s0, s1))], budgets)
        shared = covers[s0, np.minimum(ks[0], ks[1:]) - 1]
        row_i, split_i = np.arange(len(s1))[:, None], np.arange(len(left))
        shared[row_i, split_i, removed[:, None]] = (
            covers[s0[removed, None], ks[0, split_i, removed[:, None]] - 1]
            * covers[s1[row_i, removed[:, None]], ks[1:][row_i, split_i, removed[:, None]] - 1]
        )
        overlaps = shared.prod(axis=2)
        unions = h0[0] + h0[1:] - overlaps
        cand, ch = np.unravel_index(unions.argmax(), unions.shape)
        if unions[cand, ch] > union:
            r0 = _rect_plan(s0, ks[0, ch], order, int(costs[0, ch]), float(h0[0, ch]))
            s_ord = np.argsort(s1[cand])
            r1 = _rect_plan(s1[cand, s_ord], ks[cand + 1, ch, s_ord], order, int(costs[cand + 1, ch]), float(h0[cand + 1, ch]))
            union = float(unions[cand, ch])
    stake = r0["stake_yuan"] + (r1["stake_yuan"] if r1 is not None else 0)
    return {
        "r0": r0,
        "r1": r1,
        "used_two_group": r1 is not None,
        "tickets_count": stake // 2,
        "stake_yuan": stake,
        "h0": union,
    }


def settle_rj9_two_group(results_all: list[str], plan: dict) -> int:
    total = 0
    for rect in (plan["r0"], plan["r1"]):
        if rect is not None:
            total += count9([results_all[i] for i in rect["selected_indices"]], rect["selections"])[0]
    return total


# ── 零泄漏因果 B0 火锅预警模型（仅用开奖日严格早于截售日的历史期）───
def build_b0_features(matches: list[dict], known_pool_yuan: float) -> list[float]:
    pmax = [max(m["probabilities"]) for m in matches if m.get("probabilities") is not None]
    entropy = [
        -sum(p * math.log(max(p, 1e-15)) for p in m["probabilities"])
        for m in matches
        if m.get("probabilities") is not None
    ]
    return [
        float(np.mean(pmax)) if pmax else 0.0,
        float(min(pmax)) if pmax else 0.0,
        float(sum(-math.log(max(p, 1e-15)) for p in pmax)),
        float(np.mean(entropy)) if entropy else 0.0,
        float(sum(p >= 0.65 for p in pmax)),
        float(sum(p < 0.45 for p in pmax)),
        float(len(pmax)),
        float(known_pool_yuan or 0.0),
    ]


def b0_predict_rj9_hotpot(
    issues: list[dict],
    by_draw: dict[str, list[dict]],
    known_rollover: dict[str, dict],
    min_history: int = 60,
    min_thresh_history: int = 20,
) -> tuple[dict[str, dict], dict[str, float | int | None]]:
    """严格因果拟合 B0 任 9 火锅（基础奖金 < 1000 元）概率与滚动中位数阈值。"""
    ordered = sorted(issues, key=lambda x: issue_sort_key(x["draw_num"]))
    feats_map = {
        str(i["draw_num"]): build_b0_features(
            by_draw.get(str(i["draw_num"]), []),
            known_rollover[str(i["draw_num"])]["known_pool_yuan"],
        )
        for i in ordered
    }
    base_rj9_map = {
        str(i["draw_num"]): float(parse_issue_promotion(i)["rj9_base_yuan"])
        for i in ordered
    }
    draw_dates = {str(i["draw_num"]): _bjt_date(i.get("draw_time")) for i in ordered}
    sale_dates = {str(i["draw_num"]): _bjt_date(i.get("sale_end_time")) for i in ordered}

    preds: dict[str, dict] = {}
    history_probs: list[float] = []
    settled_pool: list[str] = []
    y_eval, p_eval = [], []

    for curr in ordered:
        d = str(curr["draw_num"])
        sdate = sale_dates[d]
        # 只允许使用开奖日严格早于本期截售日的历史期（彻底消除跨期重叠泄漏）
        past = [
            pd_num
            for pd_num in settled_pool
            if sdate is not None and draw_dates[pd_num] is not None and draw_dates[pd_num] < sdate
        ]
        ready = len(past) >= min_history
        p_hot = None
        if ready:
            X_tr = np.asarray([feats_map[k] for k in past], dtype=float)
            y_tr = np.asarray([int(base_rj9_map[k] < 1000.0) for k in past], dtype=int)
            X_cur = np.asarray(feats_map[d], dtype=float).reshape(1, -1)
            if len(np.unique(y_tr)) == 1:
                p_hot = float(y_tr[0])
            else:
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=200))
                clf.fit(X_tr, y_tr)
                p_hot = float(clf.predict_proba(X_cur)[0, 1])
            y_eval.append(int(base_rj9_map[d] < 1000.0))
            p_eval.append(p_hot)

        thresh_ready = ready and len(history_probs) >= min_thresh_history
        med = float(np.median(history_probs)) if thresh_ready else None
        preds[d] = {
            "b0_ready": ready,
            "causal_thresh_ready": thresh_ready,
            "p_hotpot_rj9": p_hot,
            "causal_hotpot_med": med,
            "is_hotpot_pred": bool(thresh_ready and p_hot is not None and med is not None and p_hot >= med),
            "rj9_base_yuan": base_rj9_map[d],
        }
        if ready and p_hot is not None:
            history_probs.append(p_hot)
        settled_pool.append(d)

    auc = float(roc_auc_score(y_eval, p_eval)) if len(set(y_eval)) > 1 else None
    brier = float(brier_score_loss(y_eval, p_eval)) if y_eval else None
    return preds, {"count": len(y_eval), "roc_auc": auc, "brier": brier}
