"""公平嵌套前向策略适配、自由探索模式、块置换安慰剂与 ≤8 行主理人极简裁决单。

严格遵循 ADR-006 与 V3.5 终态契约：
- 自由探索模式（Explore）：允许放开全 20 池、cap 与分市场门槛低成本快速扫盘，仅作研究发现不直接上线；
- 公平适配模式（Verify）：硬底线（min_hk=0.76, R5+, 禁碰 26/27）锁死，A/B 使用完全相同的策略网格与
  嵌套滚动前向预算（复杂度惩罚 + 平坦区稳定性检查），并自动拆分真报价 observed 与星盘 derived 两本账。
"""
from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True)
class PolicyCandidate:
    """单个可枚举策略点（唯一 ID + 明确参数 + 相对现役 P0 的改动轴数 d）。"""

    policy_id: str
    regular_threshold: float
    away_corner_floor: float | None = None
    match_cap: int = 1
    use_watchlist: bool = True
    delta_axes: int = 0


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
                )
            )
    return grid


def summarize_picks_dual_ledger(
    picks: pd.DataFrame,
    *,
    season_order: Sequence[str] | None = None,
) -> dict[str, Any]:
    """按北极星顺序计算核心指标，并自动分账真报价 observed、星盘 derived、球/角/牌与逐季占比。"""
    ordered_seasons = [str(s) for s in season_order] if season_order else []
    if picks.empty:
        return {
            "bets": 0,
            "unbeaten_rate": 0.0,
            "no_push_win_rate": 0.0,
            "pure_unit": 0.0,
            "pure_unit_max_dd": 0.0,
            "max_loss_streak": 0,
            "max_losing_days": 0,
            "hk_pnl": 0.0,
            "hk_roi": 0.0,
            "observed_bets": 0,
            "observed_pure_unit": 0.0,
            "derived_bets": 0,
            "derived_pure_unit": 0.0,
            "mcat_mix": {"goal": 0, "corner": 0, "card": 0},
            "season_shares": {s: 0 for s in ordered_seasons},
        }

    u = pd.to_numeric(picks["unit"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    hk = pd.to_numeric(picks.get("hk_odds", pd.Series(0.85, index=picks.index)), errors="coerce").fillna(0.85).to_numpy(dtype=float)
    hk_ret = np.where(u > 0.0, u * hk, u)

    n = int(len(u))
    unb = float((u >= -1e-12).mean() * 100.0)
    non_push = np.abs(u) > 1e-12
    np_win = float((u[non_push] > 0.0).mean() * 100.0) if non_push.any() else 0.0

    # 逐单最长连黑与按北京时间销售日聚合日级纯 unit 回撤 / 最长连亏日
    streak = max_streak = 0
    for val in u:
        if val < -1e-12:
            streak += 1
            if streak > max_streak:
                max_streak = streak
        elif val > 1e-12:
            streak = 0

    if "sales_day" in picks:
        day_series = picks.assign(_u=u).groupby("sales_day", sort=True)["_u"].sum()
        day_vals = day_series.to_numpy(dtype=float)
    else:
        day_vals = u
    cum = np.concatenate(([0.0], np.cumsum(day_vals)))
    dd = float(np.max(np.maximum.accumulate(cum) - cum))

    ld = max_ld = 0
    for dv in day_vals:
        if dv < -1e-12:
            ld += 1
            if ld > max_ld:
                max_ld = ld
        elif dv > 1e-12:
            ld = 0

    origin = picks.get("price_origin", pd.Series("observed", index=picks.index)).astype(str)
    obs_mask = origin.eq("observed").to_numpy(dtype=bool)
    der_mask = ~obs_mask

    # 球/角/牌整数百分比（无 mcat 列时全 0）
    mcat_s = picks.get("mcat", pd.Series("", index=picks.index)).astype(str).str.lower()
    mcat_mix = {
        k: int(round(float(mcat_s.eq(k).sum()) / max(n, 1) * 100.0))
        for k in ("goal", "corner", "card")
    }
    # 逐季整数百分比（按指定赛季顺序；未指定时按出现赛季升序）
    ssn_s = picks.get("season", pd.Series("", index=picks.index)).astype(str)
    seasons_to_use = ordered_seasons or sorted(s for s in ssn_s.unique().tolist() if s)
    season_shares = {
        s: int(round(float(ssn_s.eq(s).sum()) / max(n, 1) * 100.0))
        for s in seasons_to_use
    }

    return {
        "bets": n,
        "unbeaten_rate": round(unb, 2),
        "no_push_win_rate": round(np_win, 2),
        "pure_unit": round(float(u.sum()), 2),
        "pure_unit_max_dd": round(dd, 2),
        "max_loss_streak": int(max_streak),
        "max_losing_days": int(max_ld),
        "hk_pnl": round(float(hk_ret.sum()), 2),
        "hk_roi": round(float(hk_ret.sum() / max(n, 1) * 100.0), 2),
        "observed_bets": int(obs_mask.sum()),
        "observed_pure_unit": round(float(u[obs_mask].sum()), 2),
        "derived_bets": int(der_mask.sum()),
        "derived_pure_unit": round(float(u[der_mask].sum()), 2),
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
) -> PolicyCandidate:
    """在内层成熟历史折上按北极星 + 复杂度惩罚 0.25*d 优选策略，不满足稳健护栏自动退回 P0。"""
    p0_picks = _select_with_candidate(inner_df, score_col=score_col, cand=p0, watchlist_markets=watchlist_markets)
    p0_m = summarize_picks_dual_ledger(p0_picks)
    best_cand = p0
    best_obj = -1e18

    for cand in grid:
        picks = _select_with_candidate(inner_df, score_col=score_col, cand=cand, watchlist_markets=watchlist_markets)
        m = summarize_picks_dual_ledger(picks)
        # 硬护栏：样本达底线、实水 ROI 非负、日回撤相对 P0 不恶化超过 1.0u
        if m["bets"] < min_bets or m["hk_roi"] < 0.0:
            continue
        if p0_m["bets"] >= min_bets and (m["pure_unit_max_dd"] - p0_m["pure_unit_max_dd"] > 1.0):
            continue
        if p0_m["bets"] >= min_bets and (m["unbeaten_rate"] - p0_m["unbeaten_rate"] < -0.20):
            continue
        # 以北极星最小感知步长 δ=0.30pp 标准化，叠加自由度惩罚 0.25*d(η)
        gain_unb = (m["unbeaten_rate"] - p0_m["unbeaten_rate"]) / 0.30
        gain_unit = (m["pure_unit"] - p0_m["pure_unit"]) / max(20.0, 0.05 * max(p0_m["bets"], 1))
        obj = gain_unb + 0.35 * gain_unit - 0.25 * float(cand.delta_axes)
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
) -> dict[str, Any]:
    """A/B 严格等预算嵌套滚动前向策略适配（按季外推，禁止 26/27 参与）。

    输出完整四策略臂：A/P0、B/P0、A/P_A*、B/P_B* 及 B* 相对 A* 的 C/N/R 逐键差异。
    """
    dev_seasons = _validate_dev_seasons(dev_seasons)
    if warmup_seasons < 1:
        raise ValueError("at least one prior Dev season is required for policy adaptation")
    elig = filter_eligible_candidates(frame, pool="all_20", min_season_round=5, min_hk=0.76)
    dev = elig.loc[elig["season"].astype(str).isin(dev_seasons)].copy()
    ordered_seasons = [str(s) for s in dev_seasons if (dev["season"].astype(str) == str(s)).any()]
    if len(ordered_seasons) <= warmup_seasons:
        raise ValueError("有效 Dev 赛季数不足，无法执行嵌套前向策略适配")

    outer_seasons = ordered_seasons[warmup_seasons:]
    outer_df = dev.loc[dev["season"].astype(str).isin(outer_seasons)].copy()

    # 1) 固定 P0 在相同外层评估季的表现
    a_p0_picks = _select_with_candidate(outer_df, score_col=score_a_col, cand=p0, watchlist_markets=watchlist_markets)
    b_p0_picks = _select_with_candidate(outer_df, score_col=score_b_col, cand=p0, watchlist_markets=watchlist_markets)

    # 2) 两臂完全相同预算的严格因果嵌套前向适配（外季仅读取严格更早的历史季选策）
    a_adapt_parts: list[pd.DataFrame] = []
    b_adapt_parts: list[pd.DataFrame] = []
    fold_choices: list[dict[str, str]] = []
    for idx in range(warmup_seasons, len(ordered_seasons)):
        past_seasons = ordered_seasons[:idx]
        cur_season = ordered_seasons[idx]
        inner_df = dev.loc[dev["season"].astype(str).isin(past_seasons)]
        cur_df = dev.loc[dev["season"].astype(str).eq(cur_season)]
        pa_star = _choose_inner_policy(
            inner_df, score_col=score_a_col, grid=grid, p0=p0, watchlist_markets=watchlist_markets
        )
        pb_star = _choose_inner_policy(
            inner_df, score_col=score_b_col, grid=grid, p0=p0, watchlist_markets=watchlist_markets
        )
        fold_choices.append({"season": cur_season, "A_policy": pa_star.policy_id, "B_policy": pb_star.policy_id})
        a_adapt_parts.append(_select_with_candidate(cur_df, score_col=score_a_col, cand=pa_star, watchlist_markets=watchlist_markets))
        b_adapt_parts.append(_select_with_candidate(cur_df, score_col=score_b_col, cand=pb_star, watchlist_markets=watchlist_markets))

    a_star_picks = pd.concat(a_adapt_parts, ignore_index=True) if a_adapt_parts else outer_df.iloc[:0].copy()
    b_star_picks = pd.concat(b_adapt_parts, ignore_index=True) if b_adapt_parts else outer_df.iloc[:0].copy()

    # 3) C / N / R 逐键拆账（B* 相对 A*）
    keys_a = set(bet_keys(a_star_picks).tolist()) if not a_star_picks.empty else set()
    keys_b = set(bet_keys(b_star_picks).tolist()) if not b_star_picks.empty else set()
    common_keys = keys_a & keys_b
    added_keys = keys_b - keys_a
    removed_keys = keys_a - keys_b
    added_df = b_star_picks.loc[bet_keys(b_star_picks).isin(added_keys)] if added_keys else b_star_picks.iloc[:0]

    # 4) 26/27 开放季纯只读压测汇总（仅用严格 Dev 末折策略向前评估，绝不参与任何调参）
    ref_df = elig.loc[elig["season"].astype(str).eq(REFERENCE_SEASON)].copy()
    ref_2627: dict[str, Any] | None = None
    if not ref_df.empty:
        pa_final = _choose_inner_policy(dev, score_col=score_a_col, grid=grid, p0=p0, watchlist_markets=watchlist_markets)
        pb_final = _choose_inner_policy(dev, score_col=score_b_col, grid=grid, p0=p0, watchlist_markets=watchlist_markets)
        ref_2627 = {
            "A_P0": summarize_picks_dual_ledger(_select_with_candidate(ref_df, score_col=score_a_col, cand=p0, watchlist_markets=watchlist_markets)),
            "A_star": summarize_picks_dual_ledger(_select_with_candidate(ref_df, score_col=score_a_col, cand=pa_final, watchlist_markets=watchlist_markets)),
            "B_star": summarize_picks_dual_ledger(_select_with_candidate(ref_df, score_col=score_b_col, cand=pb_final, watchlist_markets=watchlist_markets)),
        }

    return {
        "outer_seasons": outer_seasons,
        "equal_budget_k": len(grid),
        "fold_choices": fold_choices,
        "A_P0": summarize_picks_dual_ledger(a_p0_picks, season_order=outer_seasons),
        "B_P0": summarize_picks_dual_ledger(b_p0_picks, season_order=outer_seasons),
        "A_star": summarize_picks_dual_ledger(a_star_picks, season_order=outer_seasons),
        "B_star": summarize_picks_dual_ledger(b_star_picks, season_order=outer_seasons),
        "ref_2627": ref_2627,
        "cnr_b_vs_a_star": {
            "common": len(common_keys),
            "added": len(added_keys),
            "removed": len(removed_keys),
            "added_summary": summarize_picks_dual_ledger(added_df, season_order=outer_seasons),
        },
    }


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
) -> dict[str, Any]:
    """按比赛块在同 season×market_key 内置换 B 相对 A 的增量信号，检验自动适配防作弊误报率。"""
    dev_seasons = _validate_dev_seasons(dev_seasons)
    rng = np.random.default_rng(int(seed))
    base = frame.copy()
    delta = pd.to_numeric(base[score_b_col], errors="coerce") - pd.to_numeric(base[score_a_col], errors="coerce")
    match_col = "match_id" if "match_id" in base else "fixture_id"
    false_pass = 0

    # 按 season×market_key 对 match_id 级增量做整场块置换，保持同场结构不被行级打碎。
    group_keys = base["season"].astype(str) + "|" + base.get("market_key", pd.Series("", index=base.index)).astype(str)
    for _ in range(int(n_perm)):
        perm_delta = delta.to_numpy(dtype=float).copy()
        for _, idxs in base.groupby(group_keys, sort=False).indices.items():
            if len(idxs) < 4:
                continue
            mids = base[match_col].iloc[idxs].to_numpy()
            uniq_mids = pd.unique(mids)
            if len(uniq_mids) < 2:
                continue
            shuffled_mids = rng.permutation(uniq_mids)
            mid_map = dict(zip(uniq_mids, shuffled_mids))
            # 将置换后对应比赛的首个增量块映射回去，保持零真实信号
            first_delta = {m: float(perm_delta[i]) for m, i in zip(mids, idxs)}
            for i, m in zip(idxs, mids):
                perm_delta[i] = first_delta[mid_map[m]]
        work = base.copy()
        work["_perm_b"] = pd.to_numeric(work[score_a_col], errors="coerce").to_numpy(dtype=float) + perm_delta
        res = run_nested_policy_adapt(
            work,
            score_a_col=score_a_col,
            score_b_col="_perm_b",
            grid=grid,
            p0=p0,
            watchlist_markets=watchlist_markets,
            dev_seasons=dev_seasons,
        )
        a_s, b_s = res["A_star"], res["B_star"]
        # 严格按北极星优势门禁判定假通过：不败 >= +0.30pp 且回撤不增超过 1u 且纯 unit 不降
        passed = (
            (b_s["unbeaten_rate"] - a_s["unbeaten_rate"] >= 0.30)
            and (b_s["pure_unit_max_dd"] - a_s["pure_unit_max_dd"] <= 1.0)
            and (b_s["pure_unit"] >= a_s["pure_unit"])
            and (b_s["hk_roi"] >= 0.0)
        )
        if passed:
            false_pass += 1

    fpr = false_pass / max(1, int(n_perm))
    return {
        "n_perm": int(n_perm),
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
