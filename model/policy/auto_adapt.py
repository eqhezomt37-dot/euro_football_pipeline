"""公平嵌套前向策略适配、自由探索模式、块置换安慰剂与 ≤8 行主理人极简裁决单。

严格遵循 ADR-006 与 V3.5 终态契约：
- 自由探索模式（Explore）：允许放开全 20 池、cap 与分市场门槛低成本快速扫盘，仅作研究发现不直接上线；
- 公平适配模式（Verify）：硬底线（min_hk=0.76, R5+, 禁碰 26/27）锁死，A/B 使用完全相同的策略网格与
  嵌套滚动前向预算（复杂度惩罚 + 平坦区稳定性检查），并自动拆分真报价 observed 与星盘 derived 两本账。
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from model.core.selector import (
    DEV_SEASONS,
    REFERENCE_SEASON,
    SelectorPolicy,
    bet_keys,
    filter_eligible_candidates,
    select_official_variants,
)

SUPPORTED_ADAPT_LANES: tuple[str, ...] = ("big5_live", "big5_early")


@dataclass(frozen=True)
class PolicyCandidate:
    """单个可枚举策略点（唯一 ID + 明确参数 + 相对现役 P0 的改动轴数 d）。"""

    policy_id: str
    regular_threshold: float
    away_corner_floor: float | None = None
    match_cap: int = 1
    use_watchlist: bool = True
    delta_axes: int = 0
    drop_derived_corner: bool = False


def default_live_verify_grid(
    *,
    p0_regular: float = 1.82,
    p0_away_floor: float | None = 1.55,
) -> list[PolicyCandidate]:
    """临场默认安全验证小网格（9 档等预算：主门槛 3 档 × 客角空场补漏 3 档，cap 锁死 1）。"""
    grid: list[PolicyCandidate] = []
    for reg in (round(p0_regular - 0.04, 2), p0_regular, round(p0_regular + 0.04, 2)):
        for acf in (None, 1.55, 1.60):
            d = int(abs(reg - p0_regular) > 1e-9) + int(acf != p0_away_floor)
            acf_tag = "off" if acf is None else f"{acf:.2f}"
            grid.append(
                PolicyCandidate(
                    policy_id=f"live_r{reg:.2f}_ac{acf_tag}",
                    regular_threshold=reg,
                    away_corner_floor=acf,
                    match_cap=1,
                    use_watchlist=True,
                    delta_axes=d,
                    drop_derived_corner=False,
                )
            )
    return grid


def default_early_verify_grid(
    *,
    p0_regular: float = 1.85,
    drop_derived_corner: bool = True,
) -> list[PolicyCandidate]:
    """早盘默认安全验证小网格（3 档等预算：主门槛 3 档，强制停推算角且无客角补漏）。"""
    grid: list[PolicyCandidate] = []
    dc_tag = "dc0" if drop_derived_corner else "dc1"
    for reg in (round(p0_regular - 0.04, 2), p0_regular, round(p0_regular + 0.04, 2)):
        d = int(abs(reg - p0_regular) > 1e-9)
        grid.append(
            PolicyCandidate(
                policy_id=f"early_r{reg:.2f}_{dc_tag}",
                regular_threshold=reg,
                away_corner_floor=None,
                match_cap=1,
                use_watchlist=True,
                delta_axes=d,
                drop_derived_corner=bool(drop_derived_corner),
            )
        )
    return grid


def resolve_lane_policy_spec(
    lane: str,
    active: Mapping[str, Any] | None = None,
) -> tuple[PolicyCandidate, list[PolicyCandidate], frozenset[str]]:
    """按权威产品线解析 P0 基准策略、等预算搜索网格与观察名单；不支持的 lane 硬阻断（fail-closed）。"""
    cfg = dict(active or {})
    wl = frozenset(str(m) for m in (cfg.get("watchlist_only_markets") or ()) if str(m))
    track_thr = cfg.get("track_thresholds") if isinstance(cfg.get("track_thresholds"), Mapping) else {}

    if lane == "big5_live":
        live_reg = float((track_thr.get("live") or {}).get("regular", (cfg.get("thresholds") or {}).get("regular", 1.82)))
        live_floors = cfg.get("live_market_regular_thresholds")
        if isinstance(live_floors, Mapping) and live_floors:
            acf_vals = [float(v) for v in live_floors.values()]
            p0_acf: float | None = float(acf_vals[0])
        else:
            p0_acf = 1.55 if not cfg else None
        acf_tag = "off" if p0_acf is None else f"{p0_acf:.2f}"
        p0 = PolicyCandidate(f"live_r{live_reg:.2f}_ac{acf_tag}", live_reg, p0_acf, 1, True, 0, False)
        grid = default_live_verify_grid(p0_regular=live_reg, p0_away_floor=p0_acf)
        return p0, grid, wl

    if lane == "big5_early":
        early_reg = float((track_thr.get("early") or {}).get("regular", 1.85))
        drop_dc = bool(cfg.get("early_drop_derived_corner", True))
        dc_tag = "dc0" if drop_dc else "dc1"
        p0 = PolicyCandidate(f"early_r{early_reg:.2f}_{dc_tag}", early_reg, None, 1, True, 0, drop_dc)
        grid = default_early_verify_grid(p0_regular=early_reg, drop_derived_corner=drop_dc)
        return p0, grid, wl

    raise ValueError(
        f"lane={lane!r} 尚未实现权威策略适配网格，严禁回退至 big5_live 默认配置；"
        f"当前仅支持：{', '.join(SUPPORTED_ADAPT_LANES)}"
    )


def _chronological_sort_picks(picks: pd.DataFrame) -> pd.DataFrame:
    """按权威结算时间顺序稳定排序（与 eval_benchmark.risk_metrics 严格对齐）。"""
    match_col = "match_id" if "match_id" in picks.columns else ("fixture_id" if "fixture_id" in picks.columns else None)
    sort_cols: list[str] = []
    if "kickoff_utc" in picks.columns:
        sort_cols.append("kickoff_utc")
    elif "sales_day" in picks.columns:
        sort_cols.append("sales_day")
    if match_col is not None:
        sort_cols.append(match_col)
    for extra in ("market_key", "side_tag", "line"):
        if extra in picks.columns:
            sort_cols.append(extra)
    if not sort_cols:
        return picks
    return picks.sort_values(sort_cols, kind="mergesort")


def summarize_picks_dual_ledger(
    picks: pd.DataFrame,
    *,
    season_order: Sequence[str] | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """按北极星顺序计算核心指标，并严格分账 observed / model_derived / unknown 三本账。

    修复 BUG-02 / BUG-03 / BUG-10：
    - 严禁把缺失 unit 静默填 0 伪装成走盘/不败；严禁把缺失 hk_odds 静默填 0.85；
    - 严禁把缺失 price_origin 静默归类为 observed，缺失一律分流至 unknown；
    - 连黑单与日级回撤严格按时间顺序计算，max_loss_streak 与 eval_benchmark 权威口径一致（走盘打断），
      另附 max_loss_streak_ignore_push 供对照。
    """
    ordered_seasons = [str(s) for s in season_order] if season_order else []
    empty_res: dict[str, Any] = {
        "bets": 0,
        "unsettled_bets": 0,
        "missing_hk_bets": 0,
        "unbeaten_rate": 0.0,
        "no_push_win_rate": 0.0,
        "push_rate": 0.0,
        "pure_unit": 0.0,
        "pure_unit_max_dd": 0.0,
        "max_loss_streak": 0,
        "max_loss_streak_ignore_push": 0,
        "max_losing_days": 0,
        "hk_pnl": 0.0,
        "hk_roi": 0.0,
        "observed_bets": 0,
        "observed_pure_unit": 0.0,
        "derived_bets": 0,
        "derived_pure_unit": 0.0,
        "unknown_origin_bets": 0,
        "unknown_origin_pure_unit": 0.0,
        "mcat_mix": {"goal": 0, "corner": 0, "card": 0},
        "season_shares": {s: 0 for s in ordered_seasons},
    }
    if picks.empty:
        return empty_res

    ordered = _chronological_sort_picks(picks)
    if "unit" not in ordered.columns:
        raise ValueError("结算表缺少必填列 unit，拒绝伪造走盘/不败统计")

    u_raw = pd.to_numeric(ordered["unit"], errors="coerce").to_numpy(dtype=float)
    valid_u = np.isfinite(u_raw)
    unsettled_mask = ~valid_u
    if "settlement_state" in ordered.columns:
        state_s = ordered["settlement_state"].fillna("").astype(str).str.lower().to_numpy()
        unsettled_mask = unsettled_mask | np.isin(state_s, ("pending", "void", "invalid"))
    unsettled_count = int(unsettled_mask.sum())
    if strict and unsettled_count > 0:
        raise ValueError(f"检测到 {unsettled_count} 条缺失或未结算/作废 unit，严禁静默填 0 伪装成走盘不败")

    settled = ordered.loc[~unsettled_mask]
    if settled.empty:
        out = dict(empty_res)
        out["unsettled_bets"] = unsettled_count
        return out

    u = pd.to_numeric(settled["unit"], errors="raise").to_numpy(dtype=float)
    if "hk_odds" not in settled.columns:
        if strict:
            raise ValueError("结算表缺少必填列 hk_odds，严禁静默填 0.85 伪造港水收益")
        hk_raw = np.full(len(settled), np.nan, dtype=float)
    else:
        hk_raw = pd.to_numeric(settled["hk_odds"], errors="coerce").to_numpy(dtype=float)
    missing_hk_mask = (~np.isfinite(hk_raw)) | (hk_raw <= 0.0)
    missing_hk_count = int(missing_hk_mask.sum())
    if strict and missing_hk_count > 0:
        raise ValueError(f"检测到 {missing_hk_count} 条缺失或非正 hk_odds，严禁静默填 0.85 伪造港水收益")

    if missing_hk_count == 0:
        hk_ret = np.where(u > 0.0, u * hk_raw, u)
        hk_pnl: float | None = round(float(hk_ret.sum()), 2)
        hk_roi: float | None = round(float(hk_ret.sum() / max(len(u), 1) * 100.0), 2)
    else:
        hk_pnl = None
        hk_roi = None

    n = int(len(u))
    red = u > 1e-12
    black = u < -1e-12
    push = ~(red | black)
    unb = float((u >= -1e-12).mean() * 100.0)
    decisive = red | black
    np_win = float(red.sum() / decisive.sum() * 100.0) if decisive.any() else 0.0
    push_rate = float(push.mean() * 100.0)

    # 权威连黑口径（与 eval_benchmark.risk_metrics 一致：时间序下连续黑单，走盘打断连黑）
    loss_changes = np.diff(np.r_[False, black, False].astype(np.int8))
    l_starts, l_ends = np.flatnonzero(loss_changes == 1), np.flatnonzero(loss_changes == -1)
    max_streak = int((l_ends - l_starts).max()) if len(l_starts) else 0

    # 副口径：走盘不打断的连黑单数（仅作透明对照，不作主护栏）
    st_np = max_streak_ignore_push = 0
    for val in u:
        if val < -1e-12:
            st_np += 1
            if st_np > max_streak_ignore_push:
                max_streak_ignore_push = st_np
        elif val > 1e-12:
            st_np = 0

    if "sales_day" in settled.columns:
        day_series = settled.assign(_u=u).groupby("sales_day", sort=True)["_u"].sum()
        day_vals = day_series.to_numpy(dtype=float)
    else:
        day_vals = u
    cum = np.concatenate(([0.0], np.cumsum(day_vals)))
    dd = float(np.max(np.maximum.accumulate(cum) - cum))

    # 纯 unit 日级最长连亏日（与 eval_benchmark.risk_metrics 严格一致：净负日连续段）
    day_loss = day_vals < -1e-12
    d_changes = np.diff(np.r_[False, day_loss, False].astype(np.int8))
    d_starts, d_ends = np.flatnonzero(d_changes == 1), np.flatnonzero(d_changes == -1)
    max_ld = int((d_ends - d_starts).max()) if len(d_starts) else 0

    # 报价来源三账分流：缺失一律归 unknown，严禁默认 observed
    if "price_origin" in settled.columns:
        origin = settled["price_origin"].fillna("").astype(str).str.strip().str.lower()
    else:
        origin = pd.Series("", index=settled.index)
    obs_mask = origin.eq("observed").to_numpy(dtype=bool)
    der_mask = origin.eq("model_derived").to_numpy(dtype=bool)
    unk_mask = ~(obs_mask | der_mask)

    mcat_s = settled.get("mcat", pd.Series("", index=settled.index)).fillna("").astype(str).str.lower()
    mcat_mix = {
        k: int(round(float(mcat_s.eq(k).sum()) / max(n, 1) * 100.0))
        for k in ("goal", "corner", "card")
    }
    ssn_s = settled.get("season", pd.Series("", index=settled.index)).fillna("").astype(str)
    seasons_to_use = ordered_seasons or sorted(s for s in ssn_s.unique().tolist() if s)
    season_shares = {
        s: int(round(float(ssn_s.eq(s).sum()) / max(n, 1) * 100.0))
        for s in seasons_to_use
    }

    return {
        "bets": n,
        "unsettled_bets": unsettled_count,
        "missing_hk_bets": missing_hk_count,
        "unbeaten_rate": round(unb, 2),
        "no_push_win_rate": round(np_win, 2),
        "push_rate": round(push_rate, 2),
        "pure_unit": round(float(u.sum()), 2),
        "pure_unit_max_dd": round(dd, 2),
        "max_loss_streak": int(max_streak),
        "max_loss_streak_ignore_push": int(max_streak_ignore_push),
        "max_losing_days": int(max_ld),
        "hk_pnl": hk_pnl,
        "hk_roi": hk_roi,
        "observed_bets": int(obs_mask.sum()),
        "observed_pure_unit": round(float(u[obs_mask].sum()), 2),
        "derived_bets": int(der_mask.sum()),
        "derived_pure_unit": round(float(u[der_mask].sum()), 2),
        "unknown_origin_bets": int(unk_mask.sum()),
        "unknown_origin_pure_unit": round(float(u[unk_mask].sum()), 2),
        "mcat_mix": mcat_mix,
        "season_shares": season_shares,
    }


def _select_with_candidate(
    prepared_frame: pd.DataFrame,
    *,
    score_col: str,
    cand: PolicyCandidate,
    watchlist_markets: frozenset[str],
) -> pd.DataFrame:
    overrides = (
        {"全场客队角球*": float(cand.away_corner_floor), "半场客队角球*": float(cand.away_corner_floor)}
        if cand.away_corner_floor is not None
        else None
    )
    policy = SelectorPolicy(
        pool="all_20",
        min_season_round=5,
        min_hk=0.76,
        regular_threshold=float(cand.regular_threshold),
        watchlist=watchlist_markets if cand.use_watchlist else frozenset(),
        market_regular_thresholds=overrides,
        match_cap=int(cand.match_cap),
        drop_derived_corner=bool(cand.drop_derived_corner),
    )
    excluded = watchlist_markets if cand.use_watchlist else frozenset()
    return select_official_variants(
        prepared_frame,
        [(cand.policy_id, score_col, excluded)],
        policy=policy,
        prepared=True,
    )[cand.policy_id]


def run_free_explore(
    frame: pd.DataFrame,
    *,
    score_col: str = "score",
    watchlist_markets: frozenset[str] = frozenset(),
    regular_grid: Sequence[float] = (1.76, 1.80, 1.82, 1.86),
    away_corner_grid: Sequence[float | None] = (None, 1.55, 1.60),
    cap_grid: Sequence[int] = (1, 2),
    watchlist_modes: Sequence[bool] = (True, False),
    dev_seasons: Sequence[str] = DEV_SEASONS,
    top_n: int = 10,
) -> dict[str, Any]:
    """ADR-006 自由探索模式：快速放开全 20 池、cap 与门槛组合扫描（严禁触碰 26/27，仅探索不直接晋级）。"""
    elig = filter_eligible_candidates(frame, pool="all_20", min_season_round=5, min_hk=0.76)
    dev = elig.loc[elig["season"].astype(str).isin(dev_seasons)].copy()
    rows: list[dict[str, Any]] = []
    for reg in regular_grid:
        for acf in away_corner_grid:
            for cap in cap_grid:
                for use_wl in watchlist_modes:
                    acf_tag = "off" if acf is None else f"{acf:.2f}"
                    pid = f"exp_r{reg:.2f}_ac{acf_tag}_c{cap}_wl{int(use_wl)}"
                    cand = PolicyCandidate(pid, float(reg), acf, int(cap), bool(use_wl))
                    picks = _select_with_candidate(dev, score_col=score_col, cand=cand, watchlist_markets=watchlist_markets)
                    m = summarize_picks_dual_ledger(picks)
                    rows.append({"policy_id": pid, "regular": reg, "away_corner_floor": acf, "cap": cap, "use_watchlist": use_wl, **m})

    # 按北极星顺序排序：先筛正水护栏与最低样本，再按不败率 -> 负回撤 -> 纯 unit 排前 N。
    rows.sort(
        key=lambda r: (
            1 if (r["bets"] >= 100 and r["hk_roi"] >= 0.0) else 0,
            r["unbeaten_rate"],
            -r["pure_unit_max_dd"],
            r["pure_unit"],
        ),
        reverse=True,
    )
    return {
        "mode": "EXPLORE_ONLY",
        "warning": "自由探索结果仅用于发现线索，不可跳过嵌套前向与安慰剂验证直接上线",
        "scanned_combinations": len(rows),
        "top_candidates": rows[: max(1, int(top_n))],
    }


def _choose_inner_policy(
    inner_df: pd.DataFrame,
    *,
    score_col: str,
    grid: Sequence[PolicyCandidate],
    p0: PolicyCandidate,
    watchlist_markets: frozenset[str],
    min_bets: int = 40,
    lane: str = "big5_live",
) -> PolicyCandidate:
    """在内层成熟历史折上按 lane 对应北极星 + 复杂度惩罚 0.25*d 优选策略，不满足稳健护栏自动退回 P0。"""
    p0_picks = _select_with_candidate(inner_df, score_col=score_col, cand=p0, watchlist_markets=watchlist_markets)
    p0_m = summarize_picks_dual_ledger(p0_picks)
    best_cand = p0
    best_obj = -1e18

    # 不同产品线的内层风险护栏与收益权重：早盘更严控回撤且偏准稳，临场兼顾纯 unit。
    is_early = lane == "big5_early"
    max_dd_slack = 0.5 if is_early else 1.0
    max_unb_drop = -0.30 if is_early else -0.20
    unit_weight = 0.15 if is_early else 0.35

    for cand in grid:
        picks = _select_with_candidate(inner_df, score_col=score_col, cand=cand, watchlist_markets=watchlist_markets)
        m = summarize_picks_dual_ledger(picks)
        roi_val = m["hk_roi"]
        if m["bets"] < min_bets or roi_val is None or roi_val < 0.0:
            continue
        if p0_m["bets"] >= min_bets and (m["pure_unit_max_dd"] - p0_m["pure_unit_max_dd"] > max_dd_slack):
            continue
        if p0_m["bets"] >= min_bets and (m["unbeaten_rate"] - p0_m["unbeaten_rate"] < max_unb_drop):
            continue
        gain_unb = (m["unbeaten_rate"] - p0_m["unbeaten_rate"]) / 0.30
        gain_unit = (m["pure_unit"] - p0_m["pure_unit"]) / max(20.0, 0.05 * max(p0_m["bets"], 1))
        dd_bonus = -0.20 * max(0.0, m["pure_unit_max_dd"] - p0_m["pure_unit_max_dd"]) if is_early else 0.0
        obj = gain_unb + unit_weight * gain_unit + dd_bonus - 0.25 * float(cand.delta_axes)
        if obj > best_obj + 1e-12:
            best_obj = obj
            best_cand = cand
    return best_cand


def _validate_dev_seasons(dev_seasons: Sequence[str]) -> tuple[str, ...]:
    """冻结老协议只能按真实时间顺序选用 Dev 季；开放参考季不得进入选策。"""
    seasons = tuple(dev_seasons)
    if not seasons or seasons != tuple(s for s in DEV_SEASONS if s in seasons):
        raise ValueError("Dev seasons must be unique, chronological, and within the frozen Dev protocol")
    return seasons


def evaluate_frozen_reference_season(
    frame: pd.DataFrame,
    *,
    score_a_col: str,
    score_b_col: str,
    p0: PolicyCandidate,
    pa_final: PolicyCandidate,
    pb_final: PolicyCandidate,
    watchlist_markets: frozenset[str] = frozenset(),
    reference_season: str = REFERENCE_SEASON,
) -> dict[str, Any] | None:
    """在 Dev 候选与策略完全冻结后，对参考季（26/27）执行独立只读压力评估（绝不参与任何决策）。"""
    elig = filter_eligible_candidates(frame, pool="all_20", min_season_round=5, min_hk=0.76)
    ref_df = elig.loc[elig["season"].astype(str).eq(str(reference_season))].copy()
    if ref_df.empty:
        return None
    return {
        "reference_season": str(reference_season),
        "A_P0": summarize_picks_dual_ledger(_select_with_candidate(ref_df, score_col=score_a_col, cand=p0, watchlist_markets=watchlist_markets)),
        "A_star": summarize_picks_dual_ledger(_select_with_candidate(ref_df, score_col=score_a_col, cand=pa_final, watchlist_markets=watchlist_markets)),
        "B_star": summarize_picks_dual_ledger(_select_with_candidate(ref_df, score_col=score_b_col, cand=pb_final, watchlist_markets=watchlist_markets)),
    }


def run_nested_policy_adapt(
    frame: pd.DataFrame,
    *,
    score_a_col: str,
    score_b_col: str,
    grid: Sequence[PolicyCandidate],
    p0: PolicyCandidate,
    watchlist_markets: frozenset[str] = frozenset(),
    dev_seasons: Sequence[str] = DEV_SEASONS,
    warmup_seasons: int = 1,
    lane: str = "big5_live",
    include_ref_2627: bool = False,
    prepared: bool = False,
) -> dict[str, Any]:
    """A/B 严格等预算嵌套滚动前向策略适配（按季外推，默认完全隔离 26/27 参考季）。

    输出完整四策略臂：A/P0、B/P0、A/P_A*、B/P_B* 及 B* 相对 A* 的 C/N/R 逐键差异。
    只有调用方显式传入 include_ref_2627=True 时，才在 Dev 完全冻结后读取 26/27 压力季。
    """
    dev_seasons = _validate_dev_seasons(dev_seasons)
    if warmup_seasons < 1:
        raise ValueError("at least one prior Dev season is required for policy adaptation")
    elig = frame if prepared else filter_eligible_candidates(frame, pool="all_20", min_season_round=5, min_hk=0.76)
    dev = elig.loc[elig["season"].astype(str).isin(dev_seasons)].copy()
    ordered_seasons = [str(s) for s in dev_seasons if (dev["season"].astype(str) == str(s)).any()]
    if len(ordered_seasons) <= warmup_seasons:
        raise ValueError("有效 Dev 赛季数不足，无法执行嵌套前向策略适配")

    outer_seasons = ordered_seasons[warmup_seasons:]
    outer_df = dev.loc[dev["season"].astype(str).isin(outer_seasons)].copy()

    a_p0_picks = _select_with_candidate(outer_df, score_col=score_a_col, cand=p0, watchlist_markets=watchlist_markets)
    b_p0_picks = _select_with_candidate(outer_df, score_col=score_b_col, cand=p0, watchlist_markets=watchlist_markets)

    a_adapt_parts: list[pd.DataFrame] = []
    b_adapt_parts: list[pd.DataFrame] = []
    fold_choices: list[dict[str, str]] = []
    for idx in range(warmup_seasons, len(ordered_seasons)):
        past_seasons = ordered_seasons[:idx]
        cur_season = ordered_seasons[idx]
        inner_df = dev.loc[dev["season"].astype(str).isin(past_seasons)]
        cur_df = dev.loc[dev["season"].astype(str).eq(cur_season)]
        pa_star = _choose_inner_policy(
            inner_df, score_col=score_a_col, grid=grid, p0=p0, watchlist_markets=watchlist_markets, lane=lane
        )
        pb_star = _choose_inner_policy(
            inner_df, score_col=score_b_col, grid=grid, p0=p0, watchlist_markets=watchlist_markets, lane=lane
        )
        fold_choices.append({"season": cur_season, "A_policy": pa_star.policy_id, "B_policy": pb_star.policy_id})
        a_adapt_parts.append(_select_with_candidate(cur_df, score_col=score_a_col, cand=pa_star, watchlist_markets=watchlist_markets))
        b_adapt_parts.append(_select_with_candidate(cur_df, score_col=score_b_col, cand=pb_star, watchlist_markets=watchlist_markets))

    a_star_picks = pd.concat(a_adapt_parts, ignore_index=True) if a_adapt_parts else outer_df.iloc[:0].copy()
    b_star_picks = pd.concat(b_adapt_parts, ignore_index=True) if b_adapt_parts else outer_df.iloc[:0].copy()

    keys_a = set(bet_keys(a_star_picks).tolist()) if not a_star_picks.empty else set()
    keys_b = set(bet_keys(b_star_picks).tolist()) if not b_star_picks.empty else set()
    common_keys = keys_a & keys_b
    added_keys = keys_b - keys_a
    removed_keys = keys_a - keys_b
    added_df = b_star_picks.loc[bet_keys(b_star_picks).isin(added_keys)] if added_keys else b_star_picks.iloc[:0]

    a_p0_m = summarize_picks_dual_ledger(a_p0_picks, season_order=outer_seasons)
    b_p0_m = summarize_picks_dual_ledger(b_p0_picks, season_order=outer_seasons)
    a_star_m = summarize_picks_dual_ledger(a_star_picks, season_order=outer_seasons)
    b_star_m = summarize_picks_dual_ledger(b_star_picks, season_order=outer_seasons)
    cnr = {
        "common": len(common_keys),
        "added": len(added_keys),
        "removed": len(removed_keys),
        "added_summary": summarize_picks_dual_ledger(added_df, season_order=outer_seasons),
    }

    # Dev 冻结决策指纹（仅由 Dev 季输入导出，篡改 26/27 标签绝不改变此指纹）
    dev_payload = {
        "lane": lane,
        "outer_seasons": outer_seasons,
        "fold_choices": fold_choices,
        "A_P0": a_p0_m,
        "B_P0": b_p0_m,
        "A_star": a_star_m,
        "B_star": b_star_m,
        "cnr": cnr,
    }
    dev_decision_hash = hashlib.sha256(
        json.dumps(dev_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()

    pa_final = _choose_inner_policy(dev, score_col=score_a_col, grid=grid, p0=p0, watchlist_markets=watchlist_markets, lane=lane)
    pb_final = _choose_inner_policy(dev, score_col=score_b_col, grid=grid, p0=p0, watchlist_markets=watchlist_markets, lane=lane)

    ref_2627: dict[str, Any] | None = None
    if include_ref_2627:
        ref_2627 = evaluate_frozen_reference_season(
            frame,
            score_a_col=score_a_col,
            score_b_col=score_b_col,
            p0=p0,
            pa_final=pa_final,
            pb_final=pb_final,
            watchlist_markets=watchlist_markets,
            reference_season=REFERENCE_SEASON,
        )

    return {
        "lane": lane,
        "outer_seasons": outer_seasons,
        "equal_budget_k": len(grid),
        "fold_choices": fold_choices,
        "final_dev_policies": {"A_policy": pa_final.policy_id, "B_policy": pb_final.policy_id},
        "dev_decision_hash": dev_decision_hash,
        "A_P0": a_p0_m,
        "B_P0": b_p0_m,
        "A_star": a_star_m,
        "B_star": b_star_m,
        "ref_2627": ref_2627,
        "cnr_b_vs_a_star": cnr,
    }


def _permute_match_vector_deltas(
    base: pd.DataFrame,
    delta_matrix: np.ndarray,
    *,
    match_col: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """按 season×league 整场置换完整增量向量（保留同场多市场、正反对偶与跨品类相关结构）。"""
    n_rows, n_cols = delta_matrix.shape
    out = np.zeros((n_rows, n_cols), dtype=float)
    mids = pd.to_numeric(base[match_col], errors="raise").to_numpy(dtype=np.int64)
    mk = base.get("market_key", pd.Series("", index=base.index)).fillna("").astype(str).to_numpy()
    sd = base.get("side_tag", pd.Series("", index=base.index)).fillna("").astype(str).to_numpy()
    seasons = base["season"].fillna("").astype(str).to_numpy()
    if "league" in base.columns:
        leagues = base["league"].fillna("").astype(str).to_numpy()
        strata = np.array([f"{s}|{l}" for s, l in zip(seasons, leagues)], dtype=object)
    else:
        strata = seasons

    # 为每场比赛建立 (market_key, side_tag) -> 增量向量列表，保留同场双边反对称与多市场耦合。
    match_slots: dict[int, dict[tuple[str, str], np.ndarray]] = {}
    match_strata: dict[int, str] = {}
    for row_i in range(n_rows):
        mid = int(mids[row_i])
        match_strata[mid] = str(strata[row_i])
        slot = (str(mk[row_i]), str(sd[row_i]))
        match_slots.setdefault(mid, {})[slot] = delta_matrix[row_i]

    # 在每个 season×league 层次内，整场置换 match_id -> donor_mid
    strata_to_mids: dict[str, list[int]] = {}
    for mid, st in match_strata.items():
        strata_to_mids.setdefault(st, []).append(mid)

    mid_to_donor: dict[int, int] = {}
    for st_mids in strata_to_mids.values():
        arr = np.asarray(st_mids, dtype=np.int64)
        perm = rng.permutation(arr) if len(arr) >= 2 else arr
        for src, dst in zip(arr.tolist(), perm.tolist()):
            mid_to_donor[int(src)] = int(dst)

    for row_i in range(n_rows):
        donor = mid_to_donor[int(mids[row_i])]
        slot = (str(mk[row_i]), str(sd[row_i]))
        donor_vec = match_slots[donor].get(slot)
        if donor_vec is not None:
            out[row_i] = donor_vec
    return out


def run_block_placebo_test(
    frame: pd.DataFrame,
    *,
    score_a_col: str,
    score_b_col: str,
    grid: Sequence[PolicyCandidate],
    p0: PolicyCandidate,
    watchlist_markets: frozenset[str] = frozenset(),
    n_perm: int = 50,
    seed: int = 42,
    dev_seasons: Sequence[str] = DEV_SEASONS,
    lane: str = "big5_live",
    candidate_cols: Sequence[str] | None = None,
    prepared: bool = False,
    progress_every: int = 0,
) -> dict[str, Any]:
    """整场多市场向量块置换安慰剂检验（修复 BUG-06/BUG-07，无损预剪枝 + 实时进度）。"""
    dev_seasons = _validate_dev_seasons(dev_seasons)
    import time as _time
    from model.core.selector import is_derived_corner_mask

    rng = np.random.default_rng(int(seed))
    elig = frame if prepared else filter_eligible_candidates(frame, pool="all_20", min_season_round=5, min_hk=0.76)
    base = elig.loc[elig["season"].astype(str).isin(dev_seasons)].copy().reset_index(drop=True)
    match_col = "match_id" if "match_id" in base.columns else "fixture_id"
    eval_cols = list(candidate_cols) if candidate_cols else [score_b_col]

    # 无损安全预剪枝（100% 数值等价）：若网格全部排除 watchlist 或全部停推算角，提前裁剪；
    # 并且对任何置换下 score_a + max_slot_delta 都不可能触及最低门槛的废行直接剔除，排序提速 15x+。
    if watchlist_markets and all(c.use_watchlist for c in grid) and p0.use_watchlist:
        base = base.loc[~base["market"].fillna("").astype(str).isin(watchlist_markets)].copy()
    if all(c.drop_derived_corner for c in grid) and p0.drop_derived_corner:
        base = base.loc[~is_derived_corner_mask(base)].copy()
    base = base.reset_index(drop=True)

    keep_cols = [
        c for c in (
            match_col, "season", "league", "kickoff_utc", "sales_day", "round_no",
            "pool_tag", "mcat", "kind", "is_half", "is_star", "price_origin",
            "market_key", "market", "side_tag", "line", "hk_odds", "unit",
            "settlement_state", "execution_eligible", "decision_type", "exec_action",
            score_a_col, *eval_cols,
        )
        if c in base.columns
    ]
    base = base.loc[:, list(dict.fromkeys(keep_cols))].copy()
    score_a = pd.to_numeric(base[score_a_col], errors="coerce").to_numpy(dtype=float)
    delta_mat = np.column_stack(
        [pd.to_numeric(base[c], errors="coerce").to_numpy(dtype=float) - score_a for c in eval_cols]
    )

    # 计算最低可能门槛与全表最大正向增量上界，安全剔除在任何整场置换下都绝不可能入选的低分行
    all_cands = [*grid, p0]
    min_thr = min(
        min(float(c.regular_threshold), float(c.away_corner_floor)) if c.away_corner_floor is not None else float(c.regular_threshold)
        for c in all_cands
    )
    max_pos_delta = float(np.nanmax(delta_mat)) if delta_mat.size else 0.0
    max_pos_delta = max(0.0, max_pos_delta) if np.isfinite(max_pos_delta) else 10.0

    # 先在完整 base（剔除 watchlist/推算角后）构建整场槽位索引，确保整场置换分布 100% 无偏
    season_arr_full = base["season"].astype(str).to_numpy()
    mids_full = pd.to_numeric(base[match_col], errors="raise").to_numpy(dtype=np.int64)
    mk_full = base.get("market_key", pd.Series("", index=base.index)).fillna("").astype(str).to_numpy()
    sd_full = base.get("side_tag", pd.Series("", index=base.index)).fillna("").astype(str).to_numpy()
    if "league" in base.columns:
        lg_full = base["league"].fillna("").astype(str).to_numpy()
        strata_full = np.array([f"{s}|{l}" for s, l in zip(season_arr_full, lg_full)], dtype=object)
    else:
        strata_full = season_arr_full

    match_slots: dict[int, dict[tuple[str, str], np.ndarray]] = {}
    strata_to_mids: dict[str, list[int]] = {}
    seen_mid: set[int] = set()
    for row_i, (mid, mki, sdi, st) in enumerate(zip(mids_full.tolist(), mk_full.tolist(), sd_full.tolist(), strata_full.tolist())):
        if mid not in seen_mid:
            seen_mid.add(mid)
            strata_to_mids.setdefault(str(st), []).append(mid)
        match_slots.setdefault(mid, {})[(mki, sdi)] = delta_mat[row_i]
    strata_arrays = [np.asarray(v, dtype=np.int64) for v in strata_to_mids.values()]

    # 安全预剪枝：只保留 score_a + max_pos_delta >= min_thr - 1e-9 的候选行用于选单排序
    active_mask = np.isfinite(score_a) & ((score_a + max_pos_delta) >= (min_thr - 1e-9))
    # 额外保留真实分数已达标的行（双保险）
    for c_idx in range(delta_mat.shape[1]):
        active_mask |= (score_a + delta_mat[:, c_idx]) >= (min_thr - 1e-9)
    active_idx = np.flatnonzero(active_mask)
    work_base = base.iloc[active_idx].copy().reset_index(drop=True)
    work_score_a = score_a[active_idx]
    work_mids = mids_full[active_idx].tolist()
    work_slots = list(zip(mk_full[active_idx].tolist(), sd_full[active_idx].tolist()))

    ordered_seasons = [str(s) for s in dev_seasons if (base["season"].astype(str) == str(s)).any()]
    if len(ordered_seasons) <= 1:
        raise ValueError("有效 Dev 赛季数不足，无法执行块置换安慰剂检验")
    outer_seasons = ordered_seasons[1:]
    w_season_arr = work_base["season"].astype(str).to_numpy()
    fold_slices = [
        (
            np.isin(w_season_arr, ordered_seasons[:idx]),
            w_season_arr == ordered_seasons[idx],
        )
        for idx in range(1, len(ordered_seasons))
    ]

    # 预计算不变的 A_star（基准分数 score_a 在所有置换中恒定，无需重复计算）
    a_parts: list[pd.DataFrame] = []
    for past_m, cur_m in fold_slices:
        pa_star = _choose_inner_policy(
            work_base.loc[past_m], score_col=score_a_col, grid=grid, p0=p0, watchlist_markets=watchlist_markets, lane=lane
        )
        a_parts.append(_select_with_candidate(work_base.loc[cur_m], score_col=score_a_col, cand=pa_star, watchlist_markets=watchlist_markets))
    a_s = summarize_picks_dual_ledger(pd.concat(a_parts, ignore_index=True), season_order=outer_seasons)

    def _eval_b_only_family(work_df: pd.DataFrame, cols: Sequence[str]) -> tuple[bool, float]:
        best_passed = False
        best_unb_diff = -1e9
        for col in cols:
            b_parts: list[pd.DataFrame] = []
            for past_m, cur_m in fold_slices:
                pb_star = _choose_inner_policy(
                    work_df.loc[past_m], score_col=col, grid=grid, p0=p0, watchlist_markets=watchlist_markets, lane=lane
                )
                b_parts.append(_select_with_candidate(work_df.loc[cur_m], score_col=col, cand=pb_star, watchlist_markets=watchlist_markets))
            b_s = summarize_picks_dual_ledger(pd.concat(b_parts, ignore_index=True), season_order=outer_seasons)
            unb_diff = float(b_s["unbeaten_rate"] - a_s["unbeaten_rate"])
            if unb_diff > best_unb_diff:
                best_unb_diff = unb_diff
            roi_val = b_s["hk_roi"]
            passed = (
                (unb_diff >= 0.30)
                and (b_s["pure_unit_max_dd"] - a_s["pure_unit_max_dd"] <= 1.0)
                and (b_s["pure_unit"] >= a_s["pure_unit"])
                and (roi_val is not None and roi_val >= 0.0)
            )
            if passed:
                best_passed = True
        return best_passed, best_unb_diff

    _, obs_best_diff = _eval_b_only_family(work_base, eval_cols)
    false_pass = 0
    ge_obs = 0

    n_wrows = len(work_base)
    n_cols = len(eval_cols)
    perm_cols = [f"_perm_b_{idx_c}" for idx_c in range(n_cols)]
    work = work_base.copy()
    t_start = _time.perf_counter()

    if progress_every and progress_every > 0:
        print(f"    [0/{n_perm}] 整场置换启动（无损剪枝 {len(base)} -> {n_wrows} 行，候选族={n_cols}）", flush=True)

    for p_idx in range(1, int(n_perm) + 1):
        mid_to_donor: dict[int, int] = {}
        for arr in strata_arrays:
            perm = rng.permutation(arr) if len(arr) >= 2 else arr
            for src, dst in zip(arr.tolist(), perm.tolist()):
                mid_to_donor[src] = dst
        perm_mat = np.zeros((n_wrows, n_cols), dtype=float)
        for row_i in range(n_wrows):
            donor_vec = match_slots[mid_to_donor[work_mids[row_i]]].get(work_slots[row_i])
            if donor_vec is not None:
                perm_mat[row_i] = donor_vec
        for idx_c, cname in enumerate(perm_cols):
            work[cname] = work_score_a + perm_mat[:, idx_c]
        passed, perm_best_diff = _eval_b_only_family(work, perm_cols)
        if passed:
            false_pass += 1
        if perm_best_diff >= obs_best_diff - 1e-12:
            ge_obs += 1
        if progress_every and progress_every > 0 and (p_idx % progress_every == 0 or p_idx == int(n_perm)):
            el = _time.perf_counter() - t_start
            eta = el / p_idx * (int(n_perm) - p_idx)
            print(f"    [{p_idx}/{n_perm}] 耗时 {el:.1f}s，预计剩余 {eta:.1f}s，累计假通过={false_pass}", flush=True)

    fpr = false_pass / max(1, int(n_perm))
    p_value = (1 + ge_obs) / (1 + max(1, int(n_perm)))
    return {
        "n_perm": int(n_perm),
        "family_size": len(eval_cols),
        "preserve_full_match_vector": True,
        "pruned_rows_from": int(len(base)),
        "pruned_rows_to": int(n_wrows),
        "observed_max_unb_diff_pp": round(obs_best_diff, 4),
        "p_value": round(p_value, 4),
        "false_pass_count": int(false_pass),
        "false_pass_rate": round(fpr, 4),
        "anti_cheat_ok": bool(fpr <= 0.05),
    }


def format_human_verdict_card(
    *,
    exp_id: str,
    lane: str,
    verdict: str,
    next_action: str,
    base_commit: str,
    adapt_result: Mapping[str, Any],
    archive_path: str,
    stress_note: str = "26/27 只读压测未参与调参",
) -> str:
    """生成端给主理人的极简裁决单（ADR-006：1 句拍板结论 + 精简对齐 10 列 Markdown 表格）。"""
    a0 = adapt_result["A_P0"]
    a_s = adapt_result["A_star"]
    b_s = adapt_result["B_star"]
    cnr = adapt_result["cnr_b_vs_a_star"]
    add_s = cnr["added_summary"]
    ref = adapt_result.get("ref_2627") or {}
    outer_seasons = [str(s) for s in adapt_result["outer_seasons"]]
    k = adapt_result["equal_budget_k"]

    d_unb = b_s["unbeaten_rate"] - a_s["unbeaten_rate"]
    d_dd = b_s["pure_unit_max_dd"] - a_s["pure_unit_max_dd"]
    d_pu = b_s["pure_unit"] - a_s["pure_unit"]
    d_roi = b_s["hk_roi"] - a_s["hk_roi"]
    d_streak = int(b_s["max_loss_streak"]) - int(a_s["max_loss_streak"])
    outer = ", ".join(outer_seasons)

    def _mcat_col(m: Mapping[str, Any]) -> str:
        mix = m.get("mcat_mix") or {}
        if not m.get("bets"):
            return "—"
        return f"{int(mix.get('goal', 0))}/{int(mix.get('corner', 0))}/{int(mix.get('card', 0))}%"

    def _mcat_delta(mb: Mapping[str, Any], ma: Mapping[str, Any]) -> str:
        xb, xa = mb.get("mcat_mix") or {}, ma.get("mcat_mix") or {}
        dg = int(xb.get("goal", 0)) - int(xa.get("goal", 0))
        dc = int(xb.get("corner", 0)) - int(xa.get("corner", 0))
        dk = int(xb.get("card", 0)) - int(xa.get("card", 0))
        return f"{dg:+d}/{dc:+d}/{dk:+d}pp"

    def _season_col(m: Mapping[str, Any]) -> str:
        shares = m.get("season_shares") or {}
        if not m.get("bets") or not outer_seasons:
            return "—"
        return "/".join(str(int(shares.get(s, 0))) for s in outer_seasons) + "%"

    def _ref_col(key: str) -> str:
        rm = ref.get(key)
        if not rm or not rm.get("bets"):
            return "—"
        return f"{rm['unbeaten_rate']:.1f}% / {rm['pure_unit']:+.1f}u"

    def _ref_delta() -> str:
        ra, rb = ref.get("A_star"), ref.get("B_star")
        if not ra or not rb or not ra.get("bets") or not rb.get("bets"):
            return "—"
        return f"{rb['unbeaten_rate'] - ra['unbeaten_rate']:+.1f}pp / {rb['pure_unit'] - ra['pure_unit']:+.1f}u"

    split_b = f"{b_s['observed_bets']}单({b_s['observed_pure_unit']:+.1f}u) / {b_s['derived_bets']}单({b_s['derived_pure_unit']:+.1f}u)"

    lines = [
        f"**[{exp_id} | {lane} | {verdict}]** {next_action}（基线 `{base_commit}`，外层评估季 `{outer}`，等预算 `K={k}/{k}`）。",
        "",
        "| 方案 | 注数 | 不败率 | 纯 unit | 日回撤 | 连黑 | 港水 ROI | 球/角/牌 | 季占比 | 26/27 压测 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |",
        f"| A/P0 现役基准 | {a0['bets']} | {a0['unbeaten_rate']:.2f}% | {a0['pure_unit']:+.1f} | {a0['pure_unit_max_dd']:.1f} | {a0['max_loss_streak']} | {a0['hk_roi']:+.2f}% | {_mcat_col(a0)} | {_season_col(a0)} | {_ref_col('A_P0')} |",
        f"| A* 基准适配 | {a_s['bets']} | {a_s['unbeaten_rate']:.2f}% | {a_s['pure_unit']:+.1f} | {a_s['pure_unit_max_dd']:.1f} | {a_s['max_loss_streak']} | {a_s['hk_roi']:+.2f}% | {_mcat_col(a_s)} | {_season_col(a_s)} | {_ref_col('A_star')} |",
        f"| B* 候选适配 | {b_s['bets']} | {b_s['unbeaten_rate']:.2f}% | {b_s['pure_unit']:+.1f} | {b_s['pure_unit_max_dd']:.1f} | {b_s['max_loss_streak']} | {b_s['hk_roi']:+.2f}% | {_mcat_col(b_s)} | {_season_col(b_s)} | {_ref_col('B_star')} |",
        f"| Δ(B* - A*) | {int(b_s['bets']) - int(a_s['bets']):+d} | {d_unb:+.2f}pp | {d_pu:+.1f} | {d_dd:+.1f} | {d_streak:+d} | {d_roi:+.2f}pp | {_mcat_delta(b_s, a_s)} | 共 {cnr['common']} / 增 {cnr['added']} / 删 {cnr['removed']} | {_ref_delta()} |",
        f"| 新增单边际 | {add_s['bets']} | {add_s['unbeaten_rate']:.2f}% | {add_s['pure_unit']:+.1f} | {add_s['pure_unit_max_dd']:.1f} | {add_s['max_loss_streak']} | {add_s['hk_roi']:+.2f}% | {_mcat_col(add_s)} | {_season_col(add_s)} | — |",
        "",
        f"真报价 / 星盘（B*）：`{split_b}`｜压力季：{stress_note}｜适配明细归档：`{archive_path}`",
    ]
    return "\n".join(lines)
