"""V4 策略公共算子与五条相互隔离的产品编排。"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date, datetime
from math import isclose, isfinite
import warnings
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from products.settlement import settle_contract_unit
from model.core.selector import (
    SelectorPolicy,
    filter_eligible_candidates,
    select_official_picks,
    split_tiers_by_policy,
)


@dataclass(frozen=True)
class Big5EarlyPolicy:
    """早盘独立规则：R5+、1.85、停推算角、无客角补漏、zpen 0.30。"""
    threshold: float = 1.85
    min_hk: float = 0.76
    zpen_gamma: float = 0.30
    watchlist_markets: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class Big5LivePolicy:
    """临场独立规则：1.82 主门槛，客角 1.55 仅空场补漏，zpen 0.15。"""
    threshold: float = 1.82
    min_hk: float = 0.76
    zpen_gamma: float = 0.15
    away_corner_floor: float = 1.55
    watchlist_markets: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class WWPolicy:
    """WW 复用现役胜/双平选择规则。"""
    options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class JCPolicy:
    """JC 复用现役规则 B 及 2 串 1 预算规则。"""
    options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ZCPolicy:
    """任9/任14 各自预算及因果 Top50% 门槛。"""
    rj9_budget: int = 1296
    rj9_max_slips: int = 4
    sfc14_budget: int = 6144
    rj9_top50_threshold: float = 0.34
    sfc14_top50_threshold: float = 0.035
    rj9_gate: str = "multi_ticket"


def strict_policy_config(product: str, thresholds: Mapping[str, Any]):
    """新研究入口：每一条可调门槛均由调用者显式传入；旧产品编排仍可读原配方。"""
    from numbers import Integral, Real

    required = {
        "big5_early": {"threshold", "min_hk", "zpen_gamma"},
        "big5_live": {"threshold", "min_hk", "zpen_gamma", "away_corner_floor"},
        "ww_win_dd": {"p_win_min", "ev_win_min", "odds_win_min", "odds_win_max",
                      "p_dd_min", "ev_dd_est_min", "odds_dd_min", "odds_dd_max", "dd_max_haircut"},
        "jc_big5_2x1": {"leg_min_odds", "ticket_min_odds", "ticket_max_odds", "p_min", "ev_min", "cap"},
        "zc_leadgen": {"rj9_budget", "rj9_max_slips", "sfc14_budget", "rj9_top50_threshold",
                       "sfc14_top50_threshold", "rj9_gate"},
    }
    if (product not in required or not isinstance(thresholds, Mapping)
            or set(thresholds) != required[product]):
        raise ValueError(f"{product}: missing or unexpected explicit threshold")
    values = dict(thresholds)
    for key, value in values.items():
        if key == "rj9_gate":
            if value not in ("multi_ticket", "single_ticket_h0"):
                raise ValueError("unknown rj9_gate")
            continue
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
            raise ValueError(f"non-finite or non-numeric threshold: {key}")
        if key.startswith("p_") or key.endswith("_top50_threshold"):
            if not 0 <= value <= 1:
                raise ValueError(f"probability threshold outside [0,1]: {key}")
        if key in {"rj9_budget", "sfc14_budget", "rj9_max_slips", "cap"}:
            if not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"expected positive integer: {key}")
        if key in {"min_hk", "zpen_gamma"} and value < 0 or "odds" in key and value < 1:
            raise ValueError(f"invalid threshold: {key}")
    # 顺序关系无法用单个数值范围检出，例如倒置的票面赔率区间。
    for lower, upper in (("away_corner_floor", "threshold"), ("odds_win_min", "odds_win_max"),
                         ("odds_dd_min", "odds_dd_max"), ("ticket_min_odds", "ticket_max_odds")):
        if lower in values and values[lower] > values[upper]:
            raise ValueError(f"{lower} exceeds {upper}")
    if product == "ww_win_dd":
        return WWPolicy(options=values)
    if product == "jc_big5_2x1":
        return JCPolicy(options=values)
    return {"big5_early": Big5EarlyPolicy, "big5_live": Big5LivePolicy,
            "zc_leadgen": ZCPolicy}[product](**values)


def is_derived_corner_mask(frame: pd.DataFrame) -> pd.Series:
    """对齐原索引；重排/稀疏索引不能误用作位置，星标与来源任一成立即可。"""
    empty = pd.Series("", index=frame.index)
    derived = frame.get("price_origin", empty).astype(str).eq("model_derived")
    if "is_star" in frame:
        derived |= pd.to_numeric(frame["is_star"], errors="coerce").eq(1)
    mcat = frame.get("mcat", empty).fillna("").astype(str).str.casefold()
    key = frame.get("market_key", empty).fillna("").astype(str).str.casefold()
    name = frame.get("market", empty).fillna("").astype(str)
    # selector 原先以位置数组检查布尔值；不可判定的 nullable 星标不能静默跳过。
    corner = mcat.eq("corner") | key.str.contains("corner", regex=False) | name.str.contains("角", regex=False)
    return pd.Series(derived.to_numpy(dtype=bool) & corner.to_numpy(dtype=bool), index=frame.index)


def apply_eligibility_filter(
    frame: pd.DataFrame,
    *,
    min_season_round: int = 5,
    min_hk: float = 0.76,
    pool: str = "all_20",
    watchlist_markets: Sequence[str] | None = None,
    early_drop_derived_corner: bool = False,
) -> pd.DataFrame:
    """复用现役池/R5+/港水过滤，再移出观察玩法与早盘推算角。"""
    eligible = filter_eligible_candidates(
        frame, pool=pool, min_season_round=min_season_round, min_hk=min_hk
    )
    if watchlist_markets:
        eligible = eligible.loc[~eligible["market"].astype(str).isin(watchlist_markets)]
    if early_drop_derived_corner:
        eligible = eligible.loc[~is_derived_corner_mask(eligible)]
    return eligible.copy()


def apply_zpen(frame: pd.DataFrame, score_col: str = "score", gamma: float = 0.30) -> pd.DataFrame:
    """全批先按玩法/时段缩放，再按同场同向的另一时段扣罚，不改调用者的表。"""
    out = frame.copy()
    scores = frame[score_col].to_numpy(dtype=float, copy=True)
    if gamma <= 0.0 or not len(frame):
        out[score_col] = scores
        return out

    half = frame["is_half"].to_numpy(dtype=np.int64)
    groups = pd.Series(list(zip(frame["mcat"], frame["kind"], half)), index=frame.index)
    scale = (pd.Series(scores, index=frame.index).groupby(groups)
             .transform(lambda x: max(float(np.std(x)), 1e-6)).to_numpy())
    team = pd.Series("", index=frame.index, dtype=object)
    single = frame["kind"].eq("team_total")
    # 列的优先级保持与现役单队盘解析一致；主、客身份不明时不能互认 peer。
    if "target_team" in frame:
        team.loc[single] = frame.loc[single, "target_team"].fillna("").astype(str)
    if "market_key" in frame:
        key = frame["market_key"].fillna("").astype(str)
        team.loc[single & key.str.startswith("home_")] = "home"
        team.loc[single & key.str.startswith("away_")] = "away"
    if "market" in frame:
        market = frame["market"].fillna("").astype(str)
        team.loc[single & market.str.contains("主队", regex=False)] = "home"
        team.loc[single & market.str.contains("客队", regex=False)] = "away"
    valid = ~single.to_numpy() | team.ne("").to_numpy()
    work = pd.DataFrame({
        "match_id": frame["match_id"].to_numpy(), "mcat": frame["mcat"].to_numpy(),
        "kind": frame["kind"].to_numpy(), "target_team": team.to_numpy(),
        "side_tag": frame["side_tag"].to_numpy(), "is_half": half, "z": scores / scale,
    })
    work.loc[~valid, "target_team"] = [f"__unresolved_{i}" for i in np.flatnonzero(~valid)]
    identity = ["match_id", "mcat", "kind", "target_team", "side_tag"]
    means = work.groupby([*identity, "is_half"], sort=False)["z"].mean()
    peer = pd.MultiIndex.from_arrays([*(work[k] for k in identity), 1 - half])
    peer_z = means.reindex(peer).to_numpy(dtype=float)
    if (~valid).any():
        warnings.warn(f"zpen 跳过 {int((~valid).sum())} 行缺少主客身份的 team_total，避免主客混组。",
                      RuntimeWarning, stacklevel=2)
    penalty = float(gamma) * np.maximum(0.0, scores - peer_z * scale)
    penalty[~valid | np.isnan(peer_z)] = 0.0
    out[score_col] = scores - penalty
    return out


def split_daily_tiers(
    df: pd.DataFrame, *, score_col: str = "score", thresholds: Mapping[str, float] | None = None,
    watchlist_top_n: int = 2, match_cap: int = 1,
    market_regular_thresholds: Mapping[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """只在未显式传阈值时读取现役默认；分档与同场竞争共用冻结 selector，不复制规则。"""
    if not thresholds:
        from model.registry.deployment import get_active_thresholds

        thresholds = get_active_thresholds()
    return split_tiers_by_policy(
        df, score_col=score_col, thresholds=thresholds, watchlist_top_n=watchlist_top_n,
        match_cap=match_cap, market_regular_thresholds=market_regular_thresholds,
    )


def select_big5_picks(
    frame: pd.DataFrame,
    *,
    score_col: str = "score",
    policy: SelectorPolicy | None = None,
    away_corner_floor: float | None = None,
    prepared: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """现役正式选单与三档拆分；市场降门槛先过滤再同场竞争，保证补漏不抢主单。"""
    selected_policy = policy or SelectorPolicy()
    floors = None
    if away_corner_floor is not None:
        floors = {
            # split_daily_tiers 按冻结配置中的 market 中文字段匹配玩法门槛。
            "全场客队角球*": away_corner_floor,
            "半场客队角球*": away_corner_floor,
        }
    picks = select_official_picks(
        frame, score_col=score_col,
        policy=replace(selected_policy, market_regular_thresholds=floors),
        prepared=prepared,
    )
    tiers = split_daily_tiers(
        frame if prepared else filter_eligible_candidates(
            frame, pool=selected_policy.pool,
            min_season_round=selected_policy.min_season_round,
            min_hk=selected_policy.min_hk,
        ),
        score_col=score_col,
        thresholds={"regular": selected_policy.regular_threshold},
        match_cap=selected_policy.match_cap,
        market_regular_thresholds=floors,
    )
    # 选单主合同直接取 selector 输出；分档保留现役兼容入口对参考/观察单的处理。
    return picks.reset_index(drop=True), tiers[1], tiers[2]


def settle_market_rows(
    rows: Sequence[Mapping[str, Any]],
    results: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """按现役 90 分钟合同结算函数逐条结算，缺赛果时保持 unit=None。"""
    settled = []
    for row in rows:
        item = dict(row)
        result = results.get(str(item.get("match_id", "")))
        if result is None:
            item["unit"] = None
        else:
            unit, metric, home, away = settle_contract_unit(result, item, item)
            item.update(unit=unit, actual_metric_value=metric, actual_home_score=home, actual_away_score=away)
        settled.append(item)
    return settled


def _run_big5_policy(frame, score_col, cfg, *, drop_derived_corner, away_corner_floor):
    # 必须先在完整批次上扣罚；serving 的 score_policy 已处理过，不能扣第二遍。
    scored = frame if score_col == "score_policy" else apply_zpen(frame, score_col, cfg.zpen_gamma)
    eligible = apply_eligibility_filter(
        scored, min_season_round=5, min_hk=cfg.min_hk,
        watchlist_markets=cfg.watchlist_markets, early_drop_derived_corner=drop_derived_corner,
    )
    policy = SelectorPolicy(min_season_round=5, min_hk=cfg.min_hk, regular_threshold=cfg.threshold,
                            watchlist=frozenset(cfg.watchlist_markets))
    official, reference, watch = select_big5_picks(
        eligible, score_col=score_col, policy=policy, away_corner_floor=away_corner_floor, prepared=True,
    )
    return {"eligible": eligible, "official": official, "reference": reference, "watchlist": watch}


def run_big5_early_policy(
    frame: pd.DataFrame, *, score_col: str = "score", config: Big5EarlyPolicy | None = None
) -> dict[str, pd.DataFrame]:
    """早盘停推算角属于硬规则，不提供切换开关或客角补漏。"""
    return _run_big5_policy(frame, score_col, config or Big5EarlyPolicy(),
                            drop_derived_corner=True, away_corner_floor=None)


def run_big5_live_policy(
    frame: pd.DataFrame, *, score_col: str = "score", config: Big5LivePolicy | None = None
) -> dict[str, pd.DataFrame]:
    """临场不剔除推算角；客角仅用本线的补漏门槛。"""
    cfg = config or Big5LivePolicy()
    return _run_big5_policy(frame, score_col, cfg, drop_derived_corner=False,
                            away_corner_floor=cfg.away_corner_floor)


def run_ww_policy(candidates: list[dict], *, config: WWPolicy | None = None) -> list[dict]:
    """调用现役 WW 胜/双平规则。"""
    from model.pipelines.predict_addons import select_ww_win_dd_v2

    return select_ww_win_dd_v2(candidates, **dict((config or WWPolicy()).options))


def settle_ww_pick(pick: Mapping[str, Any], score: tuple[int, int]) -> dict[str, Any]:
    """按现役 90 分钟胜/双平分类与 unit 结算规则返回单票结果。"""
    home, away = map(int, score)
    gd = home - away
    option = pick["option"]
    won = (option == "win_home" and gd > 0) or (option == "win_away" and gd < 0) or (
        option == "dd_home" and gd in (0, 1)
    ) or (option == "dd_away" and gd in (0, -1))
    return {**dict(pick), "result": "won" if won else "lost", "pnl_u": round(float(pick["display_odds"]) - 1, 3) if won else -1.0}


def run_jc_policy(candidates: list[dict], *, config: JCPolicy | None = None) -> list[dict]:
    """调用现役 JC 规则 B 生成独立 2 串 1 票面。"""
    from model.pipelines.predict_addons import build_jc_parlays_rule_b

    return build_jc_parlays_rule_b(candidates, **dict((config or JCPolicy()).options))


def settle_jc_ticket(ticket: Mapping[str, Any], scores: Mapping[str, tuple[int, int]]) -> dict[str, Any]:
    """按现役规则结算 JC 两腿；全中派彩组合赔率，否则 -1 unit。"""
    legs = []
    for leg in ticket.get("legs", []):
        mid = str(leg["match_id"])
        if mid not in scores:
            legs.append({**dict(leg), "result": "pending"})
            continue
        home, away = map(int, scores[mid])
        gd, goal_line, option = home - away, int(leg.get("goal_line") or 0), leg["option"]
        won = (option == "had_h" and gd > 0) or (option == "had_a" and gd < 0) or (
            option == "hhad_h" and gd + goal_line > 0
        ) or (option == "hhad_a" and gd + goal_line < 0) or (
            option == "double_draw" and (gd == 0 or gd + goal_line == 0)
        )
        legs.append({**dict(leg), "result": "won" if won else "lost", "full_score": f"{home}:{away}"})
    states = [leg["result"] for leg in legs]
    result = "lost" if "lost" in states else "won" if states and all(s == "won" for s in states) else "pending"
    pnl = -1.0 if result == "lost" else round(float(ticket["combined_odds"]) - 1, 3) if result == "won" else None
    return {**dict(ticket), "legs": legs, "result": result, "pnl_u": pnl}


def run_zc_policy(
    probs14: Sequence[tuple[float, float, float] | None], *,
    config: ZCPolicy | None = None,
    as_of_bjt: datetime | date | None = None,
) -> dict[str, Any]:
    """按 ZC 期次完整性、黄金季、预算和因果 Top50 门槛生成任9/任14。"""
    from model.pipelines.predict_addons import (
        in_zc_golden_window, solve_rj9_multi_rects, solve_rj9_rect1, solve_sfc14_rect1,
    )

    cfg = config or ZCPolicy()
    if as_of_bjt is not None and not in_zc_golden_window(as_of_bjt):
        return {"status": "off_season", "rj9": None, "sfc14": None}
    if len(probs14) != 14:
        raise ValueError("ZC 必须保留 14 个原始场次位置")
    if cfg.rj9_gate not in {"multi_ticket", "single_ticket_h0"}:
        raise ValueError("未知任9门槛口径")
    if any(p is not None and (len(p) != 3 or not all(isfinite(x) and 0 <= x <= 1 for x in p)
                              or not isclose(sum(p), 1.0, abs_tol=1e-8)) for p in probs14):
        raise ValueError("非空场次必须提供合法的胜平负概率")
    # 期次完整不等于概率完整：任9与任14各用现役求解器判断可选范围。
    probs = list(probs14)
    rj9 = solve_rj9_multi_rects(probs, cfg.rj9_budget, cfg.rj9_max_slips)
    sfc14 = solve_sfc14_rect1(probs, cfg.sfc14_budget)
    gate9 = rj9["p_pred"] if rj9 else None
    if rj9 and cfg.rj9_gate == "single_ticket_h0":
        gate9 = solve_rj9_rect1(probs, cfg.rj9_budget)["h0"]
    rj9_pass = gate9 is not None and gate9 >= cfg.rj9_top50_threshold
    sfc14_pass = bool(sfc14 and sfc14["p_pred"] >= cfg.sfc14_top50_threshold)
    return {
        "status": "ready",
        "rj9": rj9 if rj9_pass else None,
        "sfc14": sfc14 if sfc14_pass else None,
        "rj9_pass": rj9_pass,
        "sfc14_pass": sfc14_pass,
        "rj9_reason": "issued" if rj9_pass else "below_threshold" if rj9 else "missing_data",
        "sfc14_reason": "issued" if sfc14_pass else "below_threshold" if sfc14 else "missing_data",
        "rj9_gate_type": cfg.rj9_gate,
        "rj9_gate_value": gate9,
    }


def settle_zc_issue(
    official_results: Sequence[str | None],
    rj9: dict | None,
    sfc14: dict | None,
    *,
    rj9_amount: float | None = None,
    sfc_first_amount: float | None = None,
    sfc_second_amount: float | None = None,
) -> dict[str, Any]:
    """复用现役整期结算；官方取消位保留 *，未公布位保留为空。"""
    from model.pipelines.predict_addons import evaluate_zc_hits

    if len(official_results) != 14 or any(r not in {"3", "1", "0", "*", "", None} for r in official_results):
        raise ValueError("ZC 结算需要 14 个原始位置及合法官方赛果")
    settled = evaluate_zc_hits(
        [r or "" for r in official_results], rj9, sfc14,
        rj9_amount=rj9_amount, sfc_first_amount=sfc_first_amount,
        sfc_second_amount=sfc_second_amount,
    )
    return {**settled, "official": settled["all_finished"]}


def settle_zc_match(match: Mapping[str, Any], official_result: str) -> dict[str, Any]:
    """按官方传足单场 3/1/0 赛果结算。"""
    if official_result not in {"3", "1", "0"}:
        raise ValueError("官方 ZC 结果必须为 3、1 或 0")
    selected = tuple(match.get("selected", ()))
    return {**dict(match), "result": official_result, "hit": official_result in selected}


def validate_no_open_season_leak(seasons: Sequence[str], dev_seasons: Sequence[str]) -> tuple[str, ...]:
    """桥接现役 auto_adapt 的冻结 Dev 校验，拒绝开放季进入任何产品调参。"""
    from model.policy.auto_adapt import _validate_dev_seasons

    requested = tuple(str(season) for season in seasons)
    allowed_dev = _validate_dev_seasons(tuple(str(season) for season in dev_seasons))
    if any(season in {"2026-27", "26/27"} for season in requested):
        raise ValueError("开放季 2026-27 已暴露，禁止用于五产品策略调参")
    if any(season not in allowed_dev for season in requested):
        raise ValueError("策略调参季必须属于冻结 Dev seasons")
    return requested



