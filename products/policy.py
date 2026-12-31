"""V4 策略公共算子与五条相互隔离的产品编排。"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from functools import cached_property
from math import isclose, isfinite
import warnings
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from dataprep.clock import fixture_int64, planned_cutoff, utc_time
from infrastructure.contracts import DEV
from prediction.model_adapters import lambdas_to_7probs
from products.settlement import evaluate_zc_hits, settle_contract_unit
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
    factory = {"ww_win_dd": WWPolicy, "jc_big5_2x1": JCPolicy, "big5_early": Big5EarlyPolicy,
               "big5_live": Big5LivePolicy, "zc_leadgen": ZCPolicy}[product]
    return factory(options=values) if factory in (WWPolicy, JCPolicy) else factory(**values)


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
    df: pd.DataFrame, *, thresholds: Mapping[str, float], score_col: str = "score",
    watchlist_top_n: int = 2, match_cap: int = 1,
    market_regular_thresholds: Mapping[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """按调用方提供的阈值分档，跟同场竞争共用冻结 selector。"""
    if not thresholds:
        raise ValueError("分档需要显式提供非空阈值")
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
    # selector 使用现役中文市场名；空场补漏不改主单门槛。
    floors = (dict.fromkeys(("全场客队角球*", "半场客队角球*"), away_corner_floor)
              if away_corner_floor is not None else None)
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


# 冻结附加产品票面算法共用线上与离线入口。
def build_jc_parlays_rule_b(
    candidates: list[dict],
    *,
    leg_min_odds: float = 1.25,
    ticket_min_odds: float = 2.00,
    ticket_max_odds: float = 2.70,
    p_min: float = 0.35,
    ev_min: float = -0.08,
    cap: int = 1,
) -> list[dict]:
    """按已拍板规则 B 构建主任纯五大 2 串 1：彻底剔单平、零复场 cap=1、按 p_hit 降序。"""
    legs: list[dict] = []
    for m in candidates:
        if int(m.get("round_no") or 0) < 5:
            continue
        p7 = np.asarray(m["p7"], dtype=float)
        if p7.shape != (7,) or not np.isfinite(p7).all():
            continue
        ph = float(p7[4:].sum())
        pd_ = float(p7[3])
        pa = float(p7[:3].sum())
        had_h, had_d, had_a = m.get("had_h"), m.get("had_d"), m.get("had_a")
        hhad_h, hhad_d, hhad_a = m.get("hhad_h"), m.get("hhad_d"), m.get("hhad_a")
        gl = m.get("hhad_goal_line")
        try:
            gl_int = int(round(float(gl))) if gl not in (None, "") else None
        except (TypeError, ValueError):
            gl_int = None

        options: list[tuple[str, str, float, float, dict]] = []
        if had_h and float(had_h) >= leg_min_odds:
            options.append(("had_h", "主胜", ph, float(had_h), {}))
        if had_a and float(had_a) >= leg_min_odds:
            options.append(("had_a", "客胜", pa, float(had_a), {}))
        if gl_int is not None and abs(gl_int) == 1:
            if gl_int == -1:
                p_hh_h = float(p7[5:].sum())
                p_hh_a = float(p7[:4].sum())
                p_dd = float(p7[3] + p7[4])
                dd_label = "主双平(平/让平)"
            else:
                p_hh_h = float(p7[3:].sum())
                p_hh_a = float(p7[:2].sum())
                p_dd = float(p7[3] + p7[2])
                dd_label = "客双平(平/让平)"
            if hhad_h and float(hhad_h) >= leg_min_odds:
                options.append(("hhad_h", f"让胜({gl_int:+d})", p_hh_h, float(hhad_h), {"goal_line": gl_int}))
            if hhad_a and float(hhad_a) >= leg_min_odds:
                options.append(("hhad_a", f"让负({gl_int:+d})", p_hh_a, float(hhad_a), {"goal_line": gl_int}))
            if had_d and hhad_d and float(had_d) > 1.0 and float(hhad_d) > 1.0:
                o_dd = 1.0 / (1.0 / float(had_d) + 1.0 / float(hhad_d))
                if o_dd >= leg_min_odds:
                    w_draw = o_dd / float(had_d)
                    options.append(
                        (
                            "double_draw",
                            dd_label,
                            p_dd,
                            o_dd,
                            {
                                "goal_line": gl_int,
                                "had_d": float(had_d),
                                "hhad_d": float(hhad_d),
                                "split_draw_pct": round(w_draw * 100.0, 1),
                                "split_hdraw_pct": round((1.0 - w_draw) * 100.0, 1),
                            },
                        )
                    )
        for opt_code, label, prob, odds, extra in options:
            legs.append(
                {
                    "match_id": str(m["match_id"]),
                    "jc_match_num": str(m.get("match_num_str") or ""),
                    "league": str(m.get("league") or ""),
                    "kickoff_bjt": str(m.get("kickoff_bjt") or ""),
                    "kickoff_utc": str(m.get("kickoff_utc") or ""),
                    "home_team": str(m.get("home_team") or ""),
                    "away_team": str(m.get("away_team") or ""),
                    "option": opt_code,
                    "label": label,
                    "prob": round(prob, 4),
                    "odds": round(odds, 3),
                    "ev": round(prob * odds - 1.0, 4),
                    **extra,
                }
            )

    pairs: list[dict] = []
    n = len(legs)
    for i in range(n):
        a = legs[i]
        for j in range(i + 1, n):
            b = legs[j]
            if a["match_id"] == b["match_id"]:
                continue
            tot_odds = a["odds"] * b["odds"]
            if not (ticket_min_odds <= tot_odds <= ticket_max_odds):
                continue
            p_hit = a["prob"] * b["prob"]
            ev = p_hit * tot_odds - 1.0
            if p_hit < p_min or ev < ev_min:
                continue
            pairs.append(
                {
                    "pair_id": f"{a['match_id']}:{a['option']}+{b['match_id']}:{b['option']}",
                    "legs": [a, b],
                    "combined_odds": round(tot_odds, 3),
                    "p_hit": round(p_hit, 4),
                    "ev": round(ev, 4),
                    "result": "pending",
                    "pnl_u": None,
                }
            )
    pairs.sort(key=lambda x: (-x["p_hit"], -x["ev"], x["pair_id"]))
    chosen: list[dict] = []
    used: dict[str, int] = {}
    for p in pairs:
        m1, m2 = p["legs"][0]["match_id"], p["legs"][1]["match_id"]
        if used.get(m1, 0) >= cap or used.get(m2, 0) >= cap:
            continue
        chosen.append(p)
        used[m1] = used.get(m1, 0) + 1
        used[m2] = used.get(m2, 0) + 1
    return chosen

def select_ww_win_dd_v2(
    candidates: list[dict],
    *,
    v33_early_main_ids: set[str] | None = None,
    p_win_min: float = 0.66,
    ev_win_min: float = -0.04,
    odds_win_min: float = 1.40,
    odds_win_max: float = 1.95,
    p_dd_min: float = 0.58,
    ev_dd_est_min: float = 0.00,
    odds_dd_min: float = 1.45,
    odds_dd_max: float = 2.20,
    dd_max_haircut: float = -0.06,
) -> list[dict]:
    """按定稿「改良 2」挑选外盘 ww 胜平负 / 双平稳胆池。

    硬护栏：
    - R5+（前 4 轮停推）；
    - 2026-12-14 起胜单默认不再与五大早盘硬去重（传非空 v33_early_main_ids 仅用于历史旧快照复算）；
    - 双平用 R_eh_cons (R_1x2 - 2.5%) 算 EV_est >= 0.00 触发，对外展示严格用 Bet365 实盘或 R_eh_b365 (R_1x2 - 4.5%)，
      并加实盘折价闸门（展示赔率 >= 1.45 且相对估算折价不超过 -0.06）。
    """
    picks: list[dict] = []
    for m in candidates:
        if int(m.get("round_no") or 0) < 5:
            continue
        mid = str(m["match_id"])
        p7 = np.asarray(m["p7"], dtype=float)
        if p7.shape != (7,) or not np.isfinite(p7).all():
            continue
        oh, od, oa = m.get("b365_h"), m.get("b365_d"), m.get("b365_a")
        ah_line = m.get("ah_line")
        if None in (oh, od, oa, ah_line):
            continue
        oh, od, oa, ah_line = float(oh), float(od), float(oa), float(ah_line)
        if min(oh, od, oa) <= 1.0:
            continue
        ah_abs = abs(ah_line)
        ph, pd_, pa = float(p7[4:].sum()), float(p7[3]), float(p7[:3].sum())

        best_cand: dict | None = None

        # 1) 胜负稳胆（|AH| >= 1.00；线上默认不去重五大早盘，显式传入集合时仅服务历史快照复算）
        if ah_abs >= 1.0 - 1e-6 and (not v33_early_main_ids or mid not in v33_early_main_ids):
            for side_code, label, prob, odds in (
                ("win_home", "主胜", ph, oh),
                ("win_away", "客胜", pa, oa),
            ):
                ev = prob * odds - 1.0
                if odds_win_min <= odds <= odds_win_max and prob >= p_win_min and ev >= ev_win_min:
                    cand = {
                        "match_id": mid,
                        "league": str(m.get("league") or ""),
                        "kickoff_bjt": str(m.get("kickoff_bjt") or ""),
                        "kickoff_utc": str(m.get("kickoff_utc") or ""),
                        "home_team": str(m.get("home_team") or ""),
                        "away_team": str(m.get("away_team") or ""),
                        "ah_line": ah_line,
                        "option": side_code,
                        "kind": "胜负",
                        "label": label,
                        "prob": round(prob, 4),
                        "display_odds": round(odds, 3),
                        "est_odds": round(odds, 3),
                        "odds_source": "bet365_1x2",
                        "ev_trigger": round(ev, 4),
                        "result": "pending",
                        "pnl_u": None,
                    }
                    if best_cand is None or cand["ev_trigger"] > best_cand["ev_trigger"]:
                        best_cand = cand

        # 2) 双平线（|AH| <= 1.25，平手盘双方向择优）
        lh_mkt, la_mkt = m.get("lh_mkt"), m.get("la_mkt")
        if ah_abs <= 1.25 + 1e-6 and lh_mkt is not None and la_mkt is not None:
            p7_mkt = lambdas_to_7probs(np.array([float(lh_mkt)]), np.array([float(la_mkt)]), rho=0.0)[0]
            r_b36 = 1.0 / (1.0 / oh + 1.0 / od + 1.0 / oa)
            r_eh_cons = float(np.clip(r_b36 - 0.025, 0.89, 0.945))
            r_eh_b365 = float(np.clip(r_b36 - 0.045, 0.89, 0.925))

            is_ah0 = ah_abs < 1e-6
            dd_dirs: list[tuple[str, str, float, float, float | None]] = []
            if ah_line < -1e-6 or is_ah0:
                lbl = "[平手] 主双平" if is_ah0 else "主双平"
                dd_dirs.append(("dd_home", lbl, float(p7[3] + p7[4]), float(np.clip(p7_mkt[4], 0.05, 0.45)), m.get("b365_eh_h1_draw")))
            if ah_line > 1e-6 or is_ah0:
                lbl = "[平手] 客双平" if is_ah0 else "客双平"
                dd_dirs.append(("dd_away", lbl, float(p7[3] + p7[2]), float(np.clip(p7_mkt[2], 0.05, 0.45)), m.get("b365_eh_a1_draw")))

            for opt_code, lbl, p_dd, p_mkt_w1, real_eh_d in dd_dirs:
                o_eh_cons = r_eh_cons / p_mkt_w1
                o_dd_est = 1.0 / (1.0 / od + 1.0 / o_eh_cons)
                ev_est = p_dd * o_dd_est - 1.0
                if not (odds_dd_min <= o_dd_est <= odds_dd_max and p_dd >= p_dd_min and ev_est >= ev_dd_est_min):
                    continue
                if real_eh_d is not None and float(real_eh_d) > 1.0:
                    o_eh_disp = float(real_eh_d)
                    odds_src = "bet365_eh_live"
                else:
                    o_eh_disp = r_eh_b365 / p_mkt_w1
                    odds_src = "bet365_eh_calibrated"
                o_dd_disp = 1.0 / (1.0 / od + 1.0 / o_eh_disp)
                # 实盘折价保护闸门
                if o_dd_disp < odds_dd_min or (o_dd_disp - o_dd_est) < dd_max_haircut:
                    continue
                w_draw = o_dd_disp / od
                cand = {
                    "match_id": mid,
                    "league": str(m.get("league") or ""),
                    "kickoff_bjt": str(m.get("kickoff_bjt") or ""),
                    "kickoff_utc": str(m.get("kickoff_utc") or ""),
                    "home_team": str(m.get("home_team") or ""),
                    "away_team": str(m.get("away_team") or ""),
                    "ah_line": ah_line,
                    "option": opt_code,
                    "kind": "双平",
                    "label": lbl,
                    "prob": round(p_dd, 4),
                    "display_odds": round(o_dd_disp, 3),
                    "est_odds": round(o_dd_est, 3),
                    "draw_odds": round(od, 3),
                    "eh_draw_odds": round(o_eh_disp, 3),
                    "split_draw_pct": round(w_draw * 100.0, 1),
                    "split_hdraw_pct": round((1.0 - w_draw) * 100.0, 1),
                    "odds_source": odds_src,
                    "ev_trigger": round(ev_est, 4),
                    "result": "pending",
                    "pnl_u": None,
                }
                if best_cand is None or cand["ev_trigger"] > best_cand["ev_trigger"]:
                    best_cand = cand

        if best_cand is not None:
            picks.append(best_cand)
    picks.sort(key=lambda x: (x["kickoff_bjt"], -x["prob"], x["match_id"]))
    return picks


ZC_OPTS = ("3", "1", "0")
ZC_POW3 = np.array([3**i for i in range(9)], dtype=np.int32)
ZC_DIGITS_9 = (np.arange(19683, dtype=np.int32)[:, None] // ZC_POW3[None, :]) % 3


def in_zc_golden_window(dt_bjt: datetime | date) -> bool:
    """严格守死黄金季 9 月 15 日 ~ 次年 5 月 10 日。"""
    md = (dt_bjt.month, dt_bjt.day)
    return md >= (9, 15) or md <= (5, 10)

def _to_float_probs14(
    probs14: list[tuple[float, float, float] | None],
) -> list[tuple[float, float, float] | None]:
    """统一将 14 场概率转为纯 Python float 元组，消除 NumPy 标量与 Python float 求和差异。"""
    return [None if p is None else (float(p[0]), float(p[1]), float(p[2])) for p in probs14]

def _ranked_opts(probs: tuple[float, float, float]) -> list[tuple[int, float]]:
    return sorted([(0, float(probs[0])), (1, float(probs[1])), (2, float(probs[2]))], key=lambda x: (-x[1], x[0]))

def solve_rj9_rect1(probs14: list[tuple[float, float, float] | None], budget_yuan: int = 1296) -> dict | None:
    """精确 DP 选出 9 场最优单票矩形（预算单位人民币元，2 元/注）。"""
    # 入口统一转纯 Python float，避免 Python 3.12+ sum() 对 float 启用 Neumaier 补偿求和而对 np.float64 走普通加法。
    norm_probs = _to_float_probs14(probs14)
    max_bets = budget_yuan // 2
    avail = [(i, p) for i, p in enumerate(norm_probs) if p is not None]
    if len(avail) < 9 or max_bets < 1:
        return None
    tie_tol = 1e-12
    states: dict[tuple[int, int], tuple[float, list[tuple[int, int]]]] = {(0, 1): (0.0, [])}
    for orig_i, p in avail:
        nxt = dict(states)
        ranked = _ranked_opts(p)
        # k=3 全包三项概率和数学上恒为 1.0，对数固定按 0.0 处理，杜绝 ±1e-16 舍入差打破平局选场顺序。
        logs = [
            math.log(max(ranked[0][1], 1e-300)),
            math.log(max(ranked[0][1] + ranked[1][1], 1e-300)),
            0.0,
        ]
        for (cnt, cost), (sc, picks) in states.items():
            if cnt >= 9:
                continue
            for k in (1, 2, 3):
                nc = cost * k
                if nc > max_bets:
                    continue
                key = (cnt + 1, nc)
                val = sc + logs[k - 1]
                cand_picks = picks + [(orig_i, k)]
                if key not in nxt:
                    nxt[key] = (val, cand_picks)
                else:
                    prev_val, prev_picks = nxt[key]
                    # 固化平局破冰顺序：分值差超出容差取高者，并列时取场次索引与选数序列字典序更小者。
                    if val > prev_val + tie_tol or (abs(val - prev_val) <= tie_tol and cand_picks < prev_picks):
                        nxt[key] = (val, cand_picks)
        states = nxt
    feas = [(k, v) for k, v in states.items() if k[0] == 9]
    if not feas:
        return None
    # 跨注数并列时优先低注数，再按场次序列字典序稳定破冰。
    best_sc = max(v[0] for _, v in feas)
    near_best = [(k, v) for k, v in feas if best_sc - v[0] <= tie_tol]
    (_, cost), (sc, picks) = min(near_best, key=lambda x: (x[0][1], x[1][1]))
    picks.sort(key=lambda x: x[0])
    sel_idx = [i for i, _ in picks]
    sels = [tuple(o for o, _ in _ranked_opts(norm_probs[i])[:k]) for i, k in picks]  # type: ignore[arg-type]
    return {"selected_indices": sel_idx, "masks": sels, "bets": int(cost), "stake_yuan": int(cost) * 2, "h0": float(math.exp(sc))}

def solve_rj9_multi_rects(
    probs14: list[tuple[float, float, float] | None],
    budget_yuan: int = 1296,
    max_slips: int = 4,
) -> dict | None:
    """任 9 最多 4 票标准复式贪心高密度拼图（整套去重、总注数 <= budget_yuan//2，保证不低于单票 Rect9）。"""
    norm_probs = _to_float_probs14(probs14)
    r1 = solve_rj9_rect1(norm_probs, budget_yuan)
    if r1 is None:
        return None
    sel_idx = r1["selected_indices"]
    sub_p = [norm_probs[i] for i in sel_idx]
    p_arr = np.asarray(sub_p, dtype=np.float64)
    combo_p = np.ones(19683, dtype=np.float64)
    for j in range(9):
        combo_p *= p_arr[j, ZC_DIGITS_9[:, j]]

    rem_bets = budget_yuan // 2
    covered = np.zeros(19683, dtype=bool)
    slips: list[dict] = []

    for slip_no in range(max_slips):
        if rem_bets < 1:
            break
        uncov_p = np.where(covered, -1.0, combo_p)
        seed = int(np.argmax(uncov_p))
        if uncov_p[seed] <= 0.0:
            break
        sets = [{int(ZC_DIGITS_9[seed, j])} for j in range(9)]
        mask = np.ones(19683, dtype=bool)
        for j in range(9):
            mask &= ZC_DIGITS_9[:, j] == int(ZC_DIGITS_9[seed, j])
        cur_bets = 1
        while True:
            best_ratio = 0.0
            best_act = None
            for j in range(9):
                if len(sets[j]) >= 3:
                    continue
                k_cur = len(sets[j])
                new_bets = (cur_bets // k_cur) * (k_cur + 1)
                add_bets = new_bets - cur_bets
                if new_bets > rem_bets:
                    continue
                for opt in (0, 1, 2):
                    if opt in sets[j]:
                        continue
                    sl_mask = np.ones(19683, dtype=bool)
                    for jj in range(9):
                        if jj == j:
                            sl_mask &= ZC_DIGITS_9[:, jj] == opt
                        elif len(sets[jj]) == 1:
                            sl_mask &= ZC_DIGITS_9[:, jj] == next(iter(sets[jj]))
                        elif len(sets[jj]) == 2:
                            o1, o2 = sets[jj]
                            sl_mask &= (ZC_DIGITS_9[:, jj] == o1) | (ZC_DIGITS_9[:, jj] == o2)
                    gain = float(combo_p[sl_mask & (~covered)].sum())
                    ratio = gain / add_bets
                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_act = (j, opt, new_bets, sl_mask)
            if best_act is None:
                break
            j, opt, new_bets, sl_mask = best_act
            if slip_no < max_slips - 1 and cur_bets >= 64:
                next_seed_p = float(np.max(np.where(covered | mask, -1.0, combo_p)))
                if best_ratio < next_seed_p * 0.85:
                    break
            sets[j].add(opt)
            mask |= sl_mask
            cur_bets = new_bets
        covered |= mask
        rem_bets -= cur_bets
        slips.append(
            {
                # 单票统计本票覆盖的所有组合，跨票重合只在整套 covered 中去重。
                "p_pred": round(float(combo_p[mask].sum()), 4),
                "bets": int(cur_bets),
                "stake_yuan": int(cur_bets) * 2,
                "selections": [[ZC_OPTS[o] for o in sorted(s)] for s in sets],
            }
        )

    p_multi = float(combo_p[covered].sum())
    if r1["h0"] >= p_multi:
        slips = [
            {
                "p_pred": round(r1["h0"], 4),
                "bets": r1["bets"],
                "stake_yuan": r1["stake_yuan"],
                "selections": [[ZC_OPTS[o] for o in sorted(m)] for m in r1["masks"]],
            }
        ]
        p_multi = r1["h0"]
    tot_bets = sum(s["bets"] for s in slips)
    return {
        "selected_indices": sel_idx,
        "slips": slips,
        "slip_count": len(slips),
        "total_bets": tot_bets,
        "stake_yuan": tot_bets * 2,
        "p_pred": round(p_multi, 4),
    }

def solve_sfc14_rect1(probs14: list[tuple[float, float, float] | None], budget_yuan: int = 6144) -> dict | None:
    """任 14（胜负彩）单票标准复式精确 DP（预算 6,144 元 = 3,072 注）。"""
    if len(probs14) != 14 or any(p is None for p in probs14):
        return None
    norm_probs = _to_float_probs14(probs14)
    max_bets = budget_yuan // 2
    tie_tol = 1e-12
    states: dict[int, tuple[float, list[int]]] = {1: (0.0, [])}
    for p in norm_probs:
        assert p is not None
        ranked = _ranked_opts(p)
        # k=3 全包三项概率和数学上恒为 1.0，对数固定为 0.0。
        logs = [
            math.log(max(ranked[0][1], 1e-300)),
            math.log(max(ranked[0][1] + ranked[1][1], 1e-300)),
            0.0,
        ]
        nxt: dict[int, tuple[float, list[int]]] = {}
        for cost, (sc, ks) in states.items():
            for k in (1, 2, 3):
                nc = cost * k
                if nc > max_bets:
                    continue
                val = sc + logs[k - 1]
                cand_ks = ks + [k]
                if nc not in nxt:
                    nxt[nc] = (val, cand_ks)
                else:
                    prev_val, prev_ks = nxt[nc]
                    if val > prev_val + tie_tol or (abs(val - prev_val) <= tie_tol and cand_ks < prev_ks):
                        nxt[nc] = (val, cand_ks)
        states = nxt
    best_sc = max(v[0] for v in states.values())
    near_best = [(cost, v) for cost, v in states.items() if best_sc - v[0] <= tie_tol]
    best_bets, (best_sc, best_ks) = min(near_best, key=lambda x: (x[0], x[1][1]))
    selections = [
        [ZC_OPTS[o] for o in sorted(x[0] for x in _ranked_opts(norm_probs[i])[:k])]  # type: ignore[arg-type]
        for i, k in enumerate(best_ks)
    ]
    return {
        "bets": int(best_bets),
        "stake_yuan": int(best_bets) * 2,
        "p_pred": round(float(math.exp(best_sc)), 5),
        "selections": selections,
    }

def zc_references(probs, plan, flags, rule):
    """轮空时提供精选 3 场双选；A 还原旧首票，仅供复核历史策略。"""
    refs = [[] for _ in probs]
    if rule == "A":
        if plan and plan.get("slips"):
            for i, opts in zip(plan["selected_indices"], plan["slips"][0]["selections"]):
                if len(opts) in (1, 2):
                    refs[i] = list(opts)
        return refs
    if rule == "2x3":
        ranked = []
        for i, p in enumerate(probs):
            if p is None:
                continue
            top = _ranked_opts(p)[:2]
            # 概率并列时稳定沿用胜、平、负顺序，与离线评估一致。
            ranked.append((sum(prob for _, prob in top), i, [ZC_OPTS[o] for o, _ in top]))
        ranked.sort(reverse=True)
        for _, i, options in ranked[:3]:
            refs[i] = options
        return refs
    for i, p in enumerate(probs):
        if p is None or (rule in ("E", "F") and flags[i]):
            continue
        first, second, _ = _ranked_opts(p)
        if first[1] >= (0.65 if rule in ("C", "F") else 0.60):
            refs[i] = [ZC_OPTS[first[0]]]
        elif rule in ("D", "E", "F") and first[1] + second[1] >= (0.90 if rule == "F" else 0.85):
            refs[i] = [ZC_OPTS[first[0]], ZC_OPTS[second[0]]]
    return refs


def run_ww_policy(candidates: list[dict], *, config: WWPolicy | None = None) -> list[dict]:
    """调用现役 WW 胜/双平规则。"""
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
        hhad = gd + goal_line
        won = {"had_h": gd > 0, "had_a": gd < 0, "hhad_h": hhad > 0, "hhad_a": hhad < 0,
               "double_draw": gd == 0 or hhad == 0}.get(option, False)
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
    """调参只允许按原顺序选取冻结 Dev 季，暴露季不能进入候选。"""
    requested = tuple(str(season) for season in seasons)
    allowed_dev = tuple(str(season) for season in dev_seasons)
    if not allowed_dev or allowed_dev != tuple(season for season in DEV if season in allowed_dev):
        raise ValueError("Dev seasons must be unique, chronological, and within the frozen Dev protocol")
    if any(season in {"2026-27", "26/27"} for season in requested):
        raise ValueError("开放季 2026-27 已暴露，禁止用于五产品策略调参")
    if any(season not in allowed_dev for season in requested):
        raise ValueError("策略调参季必须属于冻结 Dev seasons")
    return requested


def _wave_utc(value):
    return pd.Timestamp(utc_time(pd.Timestamp(value)))


def _sales_day(at):
    # 北京不使用夏令时，12:00 切日即 UTC 04:00。
    return (at - pd.Timedelta(hours=4)).date().isoformat()


def _online_pool(frame, mode, *, mirror_sym=False, duplicate_error="conflicting duplicate opportunity"):
    """输入为单产品的时点快照，而不是包含赛后修订的最新全量状态。"""
    out = frame.copy().reset_index(drop=True)
    if not out.empty:
        if "eligible" in out:
            if not out.eligible.dropna().map(lambda x: isinstance(x, (bool, np.bool_))).all():
                raise ValueError("eligible must be boolean")
            out = out.loc[out.eligible.eq(True)]
        if "status" in out:
            # 未知状态、未定新赛程的延期及取消，均不是可发机会。
            out = out.loc[out.status.fillna("scheduled").isin(("scheduled", "confirmed", "active", "rescheduled"))]
    if out.empty:
        return out.assign(match_id=pd.Series(dtype="int64"), decision_at=pd.Series(dtype="datetime64[ns, UTC]"),
                          sales_day=pd.Series(dtype=str))
    out = out.copy()
    if pd.api.types.is_integer_dtype(out.match_id.dtype):
        if (out.match_id.le(0).any() or (pd.api.types.is_unsigned_integer_dtype(out.match_id.dtype)
                                        and out.match_id.gt(np.iinfo(np.int64).max).any())):
            raise ValueError("fixture_id must be a positive Int64")
        out["match_id"] = out.match_id.astype("int64")
    else:
        out["match_id"] = out.match_id.map(fixture_int64).astype("int64")
    if not out.opportunity_key.map(lambda k: isinstance(k, str) and bool(k.strip())).all():
        raise ValueError("opportunity_key must be a non-empty string")
    def utc_column(values):
        # 已规范 UTC 的列走矢量路径；混合/对象输入仍逐项验证时区，不接受 naive 时间。
        if isinstance(values.dtype, pd.DatetimeTZDtype):
            return values.dt.tz_convert("UTC").astype("datetime64[ns, UTC]")
        if values.isna().all():
            return pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns, UTC]")
        parsed = values.map(lambda t: pd.NaT if pd.isna(t) else _wave_utc(t))
        return pd.to_datetime(parsed, utc=True).astype("datetime64[ns, UTC]")

    out["kickoff_utc"] = utc_column(out.kickoff_utc)
    if mode == "early_batch":
        days = (out.kickoff_utc - pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%d")
        if "sales_day" in out and not out.sales_day.map(str).eq(days).all():
            raise ValueError("Early sales_day must match frozen kickoff")
        planned = pd.to_datetime(days + "T19:00:00", utc=True) - pd.Timedelta(hours=8)
    else:
        planned = out.kickoff_utc - pd.Timedelta(minutes=20)
    if "decision_at" in out:
        explicit = utc_column(out.decision_at)
        out["decision_at"] = explicit.where(explicit.notna(), planned)
    else:
        out["decision_at"] = planned
    # 改期只消费已知的新赛程；临场实际迟到不能扩大计划截点。
    legal = out.decision_at.lt(out.kickoff_utc) & (
        out.decision_at.le(planned))
    if "available_at" in out:
        available = utc_column(out.available_at)
        legal &= available.le(out.decision_at)
    actual_days = (out.decision_at - pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%d")
    if mode == "early_batch":
        # 18:55 可提前消费，但不能把当日 19:00 批次记入前一个销售日。
        if (legal & actual_days.ne(days)).any():
            raise ValueError("Early decision_at is outside the planned sales_day")
        out["batch_id"] = planned
    out["sales_day"] = actual_days
    out = out.loc[legal].copy()
    out["ev_unit"] = pd.to_numeric(out.ev_unit, errors="raise").astype("float64")
    out = out.loc[np.isfinite(out.ev_unit)].copy()
    ready = out.get("label_available_at", pd.Series(pd.NaT, index=out.index))
    out["label_available_at"] = utc_column(ready)
    keys = ["decision_at", "match_id", "opportunity_key"]
    # 重复投递不占两手、也不重复进入历史分布；同身份的矛盾证据不能按输入行序裁决。
    evidence = keys + ["ev_unit", "label_available_at", "kickoff_utc"]
    if mirror_sym:
        evidence += [c for c in _MIRROR_EVIDENCE if c in out and c not in evidence]
    out = out.drop_duplicates(evidence)
    if out.duplicated(keys).any():
        raise ValueError(duplicate_error)
    return out


def _validate_q_quantile(q_quantile):
    if not isinstance(q_quantile, (float, np.floating)) or not isfinite(q_quantile) or not 0 < q_quantile < 1:
        raise ValueError("q_quantile must be a finite float between 0 and 1")


def prior_positive_ev_q25(history, decision_at, *, q_quantile: float = 0.25,
                          history_maturity="mature_only", history_days=None,
                          history_unit="opportunity_row", history_ev_floor=0.0,
                          history_water_min=None):
    """历史 EV 分位；旧调用逐机会行，新合同可显式使用逐波逐场 Top1。"""
    _validate_q_quantile(q_quantile)
    return _prior_ev_quantiles(history, _wave_utc(decision_at), history_maturity, history_days,
                               q_quantile, history_unit=history_unit,
                               history_ev_floor=history_ev_floor,
                               history_water_min=history_water_min)[1]


def _prior_ev_quantiles(history, at, maturity, days, quantile, *,
                        history_unit="opportunity_row", history_ev_floor=0.0,
                        history_water_min=None):
    values = _history_rows(history, at, maturity, days, history_ev_floor, history_water_min)
    if history_unit == "wave_fixture_best" and not values.empty:
        values = values.sort_values(["ev_unit", "match_id", "opportunity_key"],
                                    ascending=[False, True, True]).drop_duplicates(["decision_at", "match_id"])
    elif history_unit != "opportunity_row":
        raise ValueError("unknown history_unit")
    scores = values.ev_unit if not values.empty else pd.Series(dtype="float64")
    if scores.empty:
        return None, None
    q25 = float(scores.quantile(.25))
    return q25, q25 if quantile == .25 else float(scores.quantile(quantile))


def _history_rows(history, at, maturity, days, ev_floor, water_min, *, filter_ev=True):
    """按历史合同筛选；执行水门由在线算子在独立候选副本上处理。"""
    if (isinstance(ev_floor, bool) or not isinstance(ev_floor, (int, float, np.number))
            or not isfinite(float(ev_floor))):
        raise ValueError("history_ev_floor must be finite")
    if water_min is not None and (isinstance(water_min, bool)
                                  or not isinstance(water_min, (int, float, np.number))
                                  or not isfinite(float(water_min)) or water_min < 0):
        raise ValueError("history_water_min must be finite and non-negative")
    if history.empty:
        return history.copy()
    out = history.copy()
    keep = out.ev_unit.map(lambda x: isinstance(x, (int, float, np.number)) and isfinite(float(x)))
    if "eligible" in out:
        keep &= out.eligible.eq(True)
    if "status" in out:
        keep &= out.status.fillna("scheduled").isin(("scheduled", "confirmed", "active", "rescheduled"))
    for column in ("legal_mask", "legal_mask_b", "legal_mask_c"):
        if column in out:
            keep &= pd.to_numeric(out[column], errors="coerce").gt(0)
    if water_min is not None:
        if "hk_odds" not in out or out.empty:
            raise ValueError("history_water_min requires finite non-empty hk_odds")
        water = pd.to_numeric(out.hk_odds, errors="coerce")
        if water.isna().any() or not np.isfinite(water).all():
            raise ValueError("hk_odds must be finite")
        keep &= water.ge(water_min)
    out = out.loc[keep].copy()
    if out.empty:
        return out
    for column in ("kickoff_utc", "label_available_at"):
        if column in out:
            counts = out.groupby(["decision_at", "match_id"], dropna=False)[column].nunique(dropna=False)
            if counts.gt(1).any():
                raise ValueError("conflicting history clocks")
    keep = out.decision_at.lt(at)
    if days is not None:
        keep &= out.decision_at.ge(at - pd.Timedelta(days=int(days)))
    if maturity == "mature_only":
        if "label_available_at" not in out or "kickoff_utc" not in out:
            return out.iloc[:0]
        keep &= (out.label_available_at.notna() & out.label_available_at.lt(at)
                 & out.label_available_at.ge(out.kickoff_utc)
                 & out.kickoff_utc.add(pd.Timedelta(minutes=150)).lt(at))
    elif maturity != "prior_waves":
        raise ValueError("unknown history_maturity")
    return out.loc[keep & out.ev_unit.gt(ev_floor) if filter_ev else keep].copy()


def _prior_positive_scores(history, at, maturity, days):
    if maturity not in {"mature_only", "prior_waves"}:
        raise ValueError("unknown history_maturity")
    if days is not None and (isinstance(days, bool) or not isinstance(days, (int, np.integer)) or days < 1):
        raise ValueError("history_days must be positive, or None for expanding")
    if history.empty:
        return pd.Series(dtype="float64")
    keep = history.decision_at.lt(at) & history.ev_unit.gt(0) & np.isfinite(history.ev_unit)
    if "eligible" in history:
        keep &= history.eligible.eq(True)
    if days is not None:
        keep &= history.decision_at.ge(at - pd.Timedelta(days=int(days)))
    if maturity == "mature_only":
        if "label_available_at" not in history:
            return pd.Series(dtype="float64")
        keep &= history.label_available_at.lt(at)
        if "kickoff_utc" in history:
            # 未知到达绝不以代理时间冒充；已知到达亦须同时过 150 分钟下界。
            keep &= (history.label_available_at.ge(history.kickoff_utc)
                     & history.kickoff_utc.add(pd.Timedelta(minutes=150)).lt(at))
    return history.loc[keep, "ev_unit"]


_FIVE_P = ("p_loss", "p_half_loss", "p_push", "p_half_win", "p_win")
_MIRROR_EVIDENCE = (*_FIVE_P, "market_key", "kind", "side_tag", "line", "is_star", "is_half",
                    "price_origin", "hk_odds", "legal_mask", "pair_id", "pool_tag", "snapshot_id",
                    "quote_bookmaker", "bookmaker", "source_bookmaker", "quote_timestamp",
                    "quote_time", "quote_timing", "model_id", "model_recipe_id")


def mirror_five_state(frame):
    """同一冻结报价身份下互补双边的无参数五态投影；缺对侧不编造机会。"""
    if frame.empty:
        return frame.copy()
    from products.settlement import five_state_geometry
    keys = ["match_id", "market_key", "kind", "is_star", "price_origin", "decision_at", "kickoff_utc"]
    required = set(keys + ["line", "side_tag", "legal_mask", "ev_unit", *_FIVE_P])
    if not required <= set(frame) or not frame.columns.is_unique:
        raise ValueError("mirror requires explicit five-state identity, line and mask")
    out = frame.copy()
    valid = pd.to_numeric(out.legal_mask, errors="raise").gt(0).to_numpy()
    part = out.iloc[np.flatnonzero(valid)].reset_index(drop=True)
    if part.empty:
        return out
    if part.match_id.dtype != np.int64 or part.match_id.le(0).any():
        raise ValueError("mirror fixture_id must be positive int64")
    if part[keys + ["line","side_tag"]].isna().any().any():
        raise ValueError("missing mirror identity")
    if not part.price_origin.isin(("observed", "model_derived")).all():
        raise ValueError("unknown price_origin")
    # 让球是本侧定向盘口；派生阈值可能是非1/4线，保留精确原线，绝不近邻归并。
    geometry = five_state_geometry(part.assign(side=part.side_tag))[2]
    if not np.array_equal(geometry, part.legal_mask.to_numpy()):
        raise ValueError("mirror geometry does not match legal_mask")
    p = part.loc[:, list(_FIVE_P)].to_numpy(np.float64, copy=True)
    legal = (geometry[:, None] & (1 << np.arange(5))) != 0
    if not np.isfinite(p).all() or (p < 0).any() or p[~legal].any() or not np.allclose(p.sum(1), 1, atol=1e-12, rtol=0):
        raise ValueError("invalid mirror five-state probability")
    hcap = part.kind.isin(("hcap", "handicap"))
    first = part.side_tag.isin(("home", "over")).to_numpy()
    k = part[keys].copy()
    for col in ("is_half", "pool_tag", "pair_id", "snapshot_id", "quote_bookmaker",
                "bookmaker", "source_bookmaker", "quote_timestamp", "quote_time", "quote_timing", "model_id", "model_recipe_id"):
        if col in part:
            k[col] = part[col]
    k["_line"] = np.where(hcap & part.side_tag.eq("away"), -part.line.astype(np.float64), part.line.astype(np.float64))
    k["_first"] = first
    index = pd.MultiIndex.from_frame(k)
    if not index.is_unique:
        raise ValueError("ambiguous mirror pair direction")
    # 若明确 pair_id 下只有两个反方向但定向线不同，就是错配而非缺对偶。
    if "pair_id" in k:
        explicit = k.loc[k.pair_id.notna()]
        base_key = [col for col in k if col not in ("_line", "_first")]
        if len(explicit):
            grouped = explicit.groupby(base_key, dropna=False, sort=False).agg(
                n=("_first","size"), sides=("_first","nunique"), lines=("_line","nunique"))
            if ((grouped.n == 2) & (grouped.sides == 2) & (grouped.lines != 1)).any():
                raise ValueError("explicit mirror pair has conflicting lines")
    reverse = k.copy()
    reverse["_first"] = ~first
    peer = pd.Series(np.arange(len(part), dtype=np.int64), index=index).reindex(pd.MultiIndex.from_frame(reverse))
    left = np.flatnonzero(first & peer.notna().to_numpy())
    if not len(left):
        return out
    right = peer.iloc[left].to_numpy(np.int64)
    if not np.array_equal(legal[left], legal[right, ::-1]):
        raise ValueError("mirror masks are not complementary")
    # 只计算一次再反序写回，对称逐位成立；原来缺对侧的行和分数均逐位保留。
    sym = .5 * (p[left] + p[right, ::-1])
    p[left], p[right] = sym, sym[:, ::-1]
    positions = np.flatnonzero(valid)[np.r_[left, right]]
    changed = np.r_[left, right]
    out.iloc[positions, out.columns.get_indexer(_FIVE_P)] = p[changed]
    out.iloc[positions, out.columns.get_loc("ev_unit")] = p[changed] @ np.array([-1., -.5, 0., .5, 1.])
    return out


def _validate_new_history(history_days, history_fixtures, maturity="mature_only", scope="expanding"):
    if history_fixtures is not None:
        if (isinstance(history_fixtures, (bool, np.bool_)) or not isinstance(history_fixtures, (int, np.integer))
                or history_fixtures < 1 or history_days is not None or maturity != "mature_only" or scope != "expanding"):
            raise ValueError("history_fixtures requires positive N, mature_only and no competing history window")


def _fixture_clock(history_source, water_min):
    # N场先计成熟可用比赛，后在窗口内筛正边际；负分比赛也占N场。
    recent = _history_rows(history_source, pd.Timestamp.max.tz_localize("UTC"), "mature_only",
                           None, 0., water_min, filter_ev=False)
    if recent.empty:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    ids = recent.match_id.to_numpy(np.int64)
    ready = np.maximum(recent.label_available_at.astype("datetime64[ns, UTC]").array.asi8,
                       (recent.kickoff_utc + pd.Timedelta(minutes=150)).astype("datetime64[ns, UTC]").array.asi8)
    order = np.lexsort((ids, ready))
    return ids[order], ready[order]


def _recent_fixture_ids(clock, end, n):
    """clock 已按成熟时刻/ID升序，取最后N个不同比赛（同刻ID大的在后）。"""
    reverse = clock[0][:end][::-1]
    if len(reverse) <= n:
        return reverse
    _, first = np.unique(reverse, return_index=True)
    return reverse[np.sort(first)[:n]]


def _bounded_cap(*caps):
    known = [c for c in caps if c is not None]
    return min(known) if known else math.inf


def _validate_capacity(cap_mode, ratio, cap, hard_cap):
    if cap_mode not in ("fixed", "ratio"):
        raise ValueError("unknown cap_mode")
    if cap_mode == "ratio":
        if (isinstance(ratio, (bool, np.bool_)) or not isinstance(ratio, (int, float, np.number))
                or not isfinite(float(ratio)) or not 0 < ratio <= 1):
            raise ValueError("cap_ratio must be finite in (0, 1]")
    elif ratio is not None:
        raise ValueError("cap_ratio requires ratio cap_mode")
    for c in (cap, hard_cap):
        if c is not None and (isinstance(c, (bool, np.bool_)) or not isinstance(c, (int, np.integer)) or c < 0):
            raise ValueError("capacity must be non-negative int or None")


def _visible_schedule(eligible):
    # 只统计截至当前决策波已出现的合法机会所证明的不同比赛。不读全日未来场数、赛果或水位。
    if eligible.empty:
        return {}
    first = eligible.groupby(["sales_day", "match_id"], sort=False).decision_at.min().reset_index()
    return {day: np.sort(group.decision_at.astype("datetime64[ns, UTC]").array.asi8)
            for day, group in first.groupby("sales_day", sort=False)}


def _ratio_capacity(schedule, day, at, ratio, hard_cap):
    n = int(np.searchsorted(schedule.get(day, ()), at, side="right"))
    return _bounded_cap(max(2, math.ceil(n * ratio)), hard_cap), n


def _reconcile_maturity(frame, mirror_sym):
    """One immutable opportunity; only its unknown maturity may subsequently be supplied."""
    keys = ["decision_at", "match_id", "opportunity_key"]
    if frame.empty:
        return frame
    overlaps = frame.duplicated(keys, keep=False)
    if not overlaps.any():
        return frame
    both = frame.loc[overlaps]
    evidence = [*keys, "ev_unit", "kickoff_utc"]
    if mirror_sym:
        evidence += [c for c in _MIRROR_EVIDENCE if c in both and c not in evidence]
    nonnull = both.loc[both.label_available_at.notna()]
    if (both.drop_duplicates(evidence).duplicated(keys).any()
            or nonnull.drop_duplicates(keys + ["label_available_at"]).duplicated(keys).any()
            or nonnull.label_available_at.lt(nonnull.kickoff_utc + pd.Timedelta(minutes=150)).any()):
        raise ValueError("conflicting opportunity history")
    # Preserve the first original row and its order. Enrich history only, never the published pool.
    matured = both.groupby(keys, sort=False)["label_available_at"].transform("max")
    frame = frame.copy()
    frame.loc[overlaps, "label_available_at"] = matured
    return frame.drop_duplicates(keys)


def _prepare_online(candidates, history, mode, history_maturity, history_unit,
                    history_ev_floor, history_water_min, exec_water_min, mirror_sym=False, *, check_replay_water=False):
    """共享候选排序、历史成熟边界和逐波同场去重；不含分位数/滚动窗/容量。"""
    order = ["ev_unit", "match_id", "opportunity_key"]
    raw_pool = _online_pool(candidates, mode, mirror_sym=mirror_sym)
    if check_replay_water and not raw_pool.empty and ("hk_odds" not in raw_pool or
            not np.isfinite(pd.to_numeric(raw_pool.hk_odds, errors="coerce")).all()):
        raise ValueError("invalid replay water")
    before_mirror = raw_pool
    if mirror_sym:
        raw_pool = mirror_five_state(raw_pool)
    eligible_pool = raw_pool.copy()
    for column in ("legal_mask", "legal_mask_b", "legal_mask_c"):
        if column in eligible_pool:
            eligible_pool = eligible_pool.loc[pd.to_numeric(eligible_pool[column], errors="coerce").gt(0)].copy()
    pool = eligible_pool.copy()
    if exec_water_min is not None and not pool.empty:
        pool = pool.loc[pd.to_numeric(pool.hk_odds, errors="coerce").ge(exec_water_min)].copy()
    order = ["ev_unit", "match_id", "opportunity_key"]
    if not pool.empty:
        pool = pool.sort_values(["decision_at", *order], ascending=[True, False, True, True]).reset_index(drop=True)
    history_input = (_online_pool(history, mode, mirror_sym=mirror_sym, duplicate_error="conflicting opportunity history")
                     if history is not None else raw_pool.iloc[:0].copy())
    if mirror_sym and not history_input.empty:
        # Projection can average away unequal inputs; reject contradictory raw evidence first.
        if not before_mirror.empty:
            _reconcile_maturity(pd.concat([history_input, before_mirror], ignore_index=True), True)
        history_input = mirror_five_state(history_input)
    history_source = pd.concat([history_input, raw_pool], ignore_index=True)
    # 空历史池与非空候选拼接时 pandas 可能把全 NaT 时间列降为 naive/object；恢复统一 UTC dtype。
    for column in ("decision_at", "kickoff_utc", "label_available_at"):
        if column in history_source:
            history_source[column] = pd.to_datetime(history_source[column], utc=True, errors="coerce")
    if mode == "early_batch" and not history_source.empty:
        # 同一计划批次只有一个实际截点；先合看历史与候选，防止拆成两波抢占日容量。
        if history_source.groupby("batch_id")["decision_at"].nunique().gt(1).any():
            raise ValueError("Early batch must have exactly one decision_at per planned sales_day")
    history_source = _reconcile_maturity(history_source, mirror_sym)
    if not history_source.empty:
        history_rows = _history_rows(history_source, pd.Timestamp.max.tz_localize("UTC"), history_maturity,
                                     None, history_ev_floor, history_water_min)
        if history_unit == "wave_fixture_best" and not history_rows.empty:
            # 同一决策波/比赛时钟冲突已在上方拒收，故成熟后 Top1 可安全预先确定。
            history_rows = history_rows.sort_values(order, ascending=[False, True, True]).drop_duplicates(
                ["decision_at", "match_id"])
        if not history_rows.empty:
            if history_maturity == "mature_only":
                history_rows["_history_ready_at"] = np.maximum(
                    history_rows.label_available_at.astype("datetime64[ns, UTC]").array.asi8,
                    (history_rows.kickoff_utc + pd.Timedelta(minutes=150)).astype("datetime64[ns, UTC]").array.asi8)
                history_rows["_history_ready_at"] = pd.to_datetime(
                    history_rows["_history_ready_at"], utc=True
                ).astype("datetime64[ns, UTC]")
            else:
                history_rows["_history_ready_at"] = pd.to_datetime(
                    history_rows.decision_at, utc=True
                ).astype("datetime64[ns, UTC]")
            history_rows = history_rows.sort_values("_history_ready_at").reset_index(drop=True)
            ready_ns = history_rows["_history_ready_at"].astype("datetime64[ns, UTC]").array.asi8
        else:
            ready_ns = np.array([], dtype="int64")
    else:
        history_rows = history_source.copy()
        ready_ns = np.array([], dtype="int64")
    return raw_pool, eligible_pool, pool, history_source, history_rows, ready_ns


def _fast_waves(pool, history_rows, ready_ns):
    dec = pool.decision_at.astype("datetime64[ns, UTC]").array.asi8
    days = pool.sales_day.to_numpy(copy=False)
    changes = np.flatnonzero((dec[1:] != dec[:-1]) | (days[1:] != days[:-1])) + 1
    starts = np.r_[0, changes, len(pool)] if len(pool) else np.array([0], dtype=np.int64)
    hist_ev = history_rows.ev_unit.to_numpy(np.float64, copy=False)
    hist_dec = history_rows.decision_at.astype("datetime64[ns, UTC]").array.asi8
    return (starts, days, dec, pool.ev_unit.to_numpy(np.float64, copy=False),
            pool.match_id.to_numpy(np.int64, copy=False), hist_ev, hist_dec, ready_ns,
            history_rows.match_id.to_numpy(np.int64, copy=False))


def _fast_thresholds(prepared, quantiles, history_days, enabled, history_fixtures=None, fixture_clock=None):
    starts, _, dec, _, _, hist_ev, hist_dec, ready_ns, hist_ids = prepared
    at = dec[starts[:-1]]
    if not enabled or not len(at):
        return [(None,) * len(at) for _ in quantiles]
    # 批量定位所有波次的严格成熟右边界：恰在当前时刻成熟的行仍不可见。
    ends = np.searchsorted(ready_ns, at, side="left")
    left = np.zeros(len(at), dtype=np.int64)
    floors = cuts = fixture_ends = None
    if history_days is not None:
        span = pd.Timedelta(days=int(history_days)).value
        floors = np.maximum(at, np.iinfo(np.int64).min + span) - span
        # 成熟次序不一定等于决策次序；前缀最大值只排除肯定过期的前缀，不能直接二分乱序列。
        left = np.searchsorted(np.maximum.accumulate(hist_dec), floors)
        if np.all(hist_dec[:-1] <= hist_dec[1:]):
            floors = None
    if history_fixtures is not None:
        ids, times = fixture_clock
        # 同场同刻多个盘口只占一个名额；同刻按ID排序，与独立慢参考相同。
        keep = np.r_[True, (ids[1:] != ids[:-1]) | (times[1:] != times[:-1])] if len(ids) else slice(None)
        ids, times = ids[keep], times[keep]
        fixture_ends = np.searchsorted(times, at, side="left")
        if len(ids) and len(np.unique(ids)) == len(ids):
            cuts = np.maximum(fixture_ends - history_fixtures, 0)
            left = np.searchsorted(ready_ns, times[cuts])
    cache = {}
    rows = []
    for i, end in enumerate(ends):
        lo = left[i]
        floor = None if floors is None else floors[i]
        cut = None if cuts is None else cuts[i]
        fend = None if fixture_ends is None else fixture_ends[i]
        key = (lo, end, floor, cut, fend)
        if key not in cache:
            values = hist_ev[lo:end]
            if floor is not None:
                values = values[hist_dec[lo:end] >= floor]
            elif cut is not None:
                if cut and times[cut] == times[cut-1]:
                    values = values[(ready_ns[lo:end] > times[cut]) | (hist_ids[lo:end] >= ids[cut])]
            elif fend is not None:
                # 改期/迟报导致同场多次成熟时，已入选场次的较早行也必须保留。
                selected = _recent_fixture_ids((ids, times), fend, history_fixtures)
                values = values[np.isin(hist_ids[lo:end], selected)]
            cache[key] = (tuple(float(v) for v in np.quantile(values, quantiles))
                          if len(values) else (None,) * len(quantiles))
        rows.append(cache[key])
    return list(zip(*rows))


def _fast_pick(prepared, thresholds, capacity, ev_min, comparison, enabled, warmup,
               visible=None, cap_ratio=None, hard_cap=None):
    starts, days, dec, ev, ids, *_ = prepared
    issued = set()
    chosen = []
    current = None
    remaining = capacity
    used = 0
    for wi, (w0, w1) in enumerate(zip(starts[:-1], starts[1:])):
        day = days[w0]
        if day != current:
            current, remaining, used = day, capacity, 0
        if visible is not None:
            cap_at, _ = _ratio_capacity(visible, day, int(dec[w0]), cap_ratio, hard_cap)
            remaining = max(0, cap_at - used)
        if remaining <= 0:
            continue
        q = thresholds[wi]
        threshold = (float("inf") if q is None and enabled and warmup == "no_action"
                     else max(ev_min, q) if q is not None else ev_min)
        w_ev = ev[w0:w1]
        pass_q = w_ev >= threshold if comparison == ">=" else w_ev > threshold
        for pos in np.flatnonzero(pass_q & (w_ev > ev_min)):
            mid = int(ids[w0 + pos])
            if mid not in issued:
                chosen.append(int(w0 + pos))
                issued.add(mid)
                used += 1
                remaining -= 1
                if remaining <= 0:
                    break
    return chosen


class _LiveReplay:
    """单个模型/报价池/镜像合同的私有上下文；不跨来源缓存或改变在线选择器。"""

    def __init__(self, candidates, *, ev_floor, water_min, mirror_sym=False):
        if not isinstance(mirror_sym, bool):
            raise ValueError("mirror_sym must be bool")
        _history_rows(pd.DataFrame(), None, "mature_only", None, ev_floor, water_min)
        _, self.eligible, self.pool, self.source, history, ready = _prepare_online(
            candidates, None, "live_wave", "mature_only", "wave_fixture_best",
            ev_floor, water_min, water_min, mirror_sym, check_replay_water=True)
        self.ev_floor, self.water_min = ev_floor, water_min
        self.waves = None if self.pool.empty else _fast_waves(self.pool, history, ready)
        self._quantiles = {}

    @cached_property
    def visible(self):
        return _visible_schedule(self.eligible)

    @cached_property
    def clock(self):
        return _fixture_clock(self.source, self.water_min)

    def thresholds(self, days, n, qs):
        by_q = self._quantiles.setdefault((days, n), {})
        missing = tuple(q for q in dict.fromkeys(qs) if q not in by_q)
        if missing:
            by_q.update(zip(missing, _fast_thresholds(self.waves, missing, days, True, n,
                                                       self.clock if n is not None else None)))
        return by_q

    def run(self, cells, *, history_fixtures=None, cap_mode="fixed", cap_ratio=None):
        for days, q, cap in cells:
            _validate_new_history(days, history_fixtures)
            _validate_q_quantile(q)
            _validate_capacity(cap_mode, cap_ratio, cap, cap)
            if days is not None and (isinstance(days, bool) or not isinstance(days, (int, np.integer)) or days < 1):
                raise ValueError("invalid history days")
        if self.pool.empty:
            return {k: (self.pool.copy(), None) for k in cells}
        result = {}
        for days in dict.fromkeys(k[0] for k in cells):
            group = [k for k in cells if k[0] == days]
            thresholds = self.thresholds(days, history_fixtures, (k[1] for k in group))
            for key in group:
                _, q, cap = key
                th = thresholds[q]
                idx = _fast_pick(self.waves, th, _bounded_cap(cap), self.ev_floor, ">=", True, "ev_only",
                                 self.visible if cap_mode == "ratio" else None, cap_ratio, cap)
                result[key] = self.pool.iloc[idx].reset_index(drop=True), th[-1] if th else None
        return result


def _batch_live_replay(candidates, *, ev_floor, water_min, cells, history_fixtures=None,
                       cap_mode="fixed", cap_ratio=None, mirror_sym=False):
    """旧批量入口保持不变；同源多窗口/容量扫描可直接持有一个 _LiveReplay。"""
    return _LiveReplay(candidates, ev_floor=ev_floor, water_min=water_min, mirror_sym=mirror_sym).run(
        cells, history_fixtures=history_fixtures, cap_mode=cap_mode, cap_ratio=cap_ratio)


def season_round_pool(frame, minimum):
    """Filter both current and historical opportunities *before* mirror, q and capacity."""
    if minimum is None:
        return frame
    if isinstance(minimum, (bool, np.bool_)) or not isinstance(minimum, (int, np.integer)) or minimum < 1:
        raise ValueError("invalid min_season_round")
    if frame is None or frame.empty:
        return frame
    if "team_played_min" not in frame:
        raise ValueError("min_season_round needs causal team_played_min")
    played = pd.to_numeric(frame.team_played_min, errors="coerce")
    valid = played.notna() & np.isfinite(played) & played.ge(0) & played.mod(1).eq(0)
    complete = valid.groupby(frame.match_id).transform("all")
    consistent = played.groupby(frame.match_id).transform("nunique").eq(1)
    if not (complete & consistent).all():
        raise ValueError("unknown or inconsistent pre-match team games played")
    return frame.loc[played.ge(minimum - 1)].copy()


def select_v4_online(candidates, *, mode, cap=5, hard_cap=5, ev_min=.02,
                     q25_mode="prior_positive_ev_q25", q_quantile: float = 0.25, history_maturity="mature_only",
                     history_days=None, history=None, schedule=None, density_per_slot=None,
                     dynamic_quality=False, oracle_hindsight=False,
                     history_scope="expanding", history_lookback_windows=None,
                     history_unit="wave_fixture_best", history_ev_floor=0.02,
                     q_comparison=">=", pool_rule_id="ALL20_LEGAL",
                     history_water_min=None, exec_water_min=None, model_id=None,
                     history_model_id=None, warmup_action="ev_only",
                     include_wave_receipts: bool = True, history_fixtures=None,
                     cap_mode="fixed", cap_ratio=None, mirror_sym=False, min_season_round=None):
    """V4 唯一在线选择器；历史池与当前执行池始终从独立输入副本构造。"""
    candidates = season_round_pool(candidates, min_season_round)
    history = season_round_pool(history, min_season_round)
    _validate_q_quantile(q_quantile)
    _validate_new_history(history_days, history_fixtures, history_maturity, history_scope)
    _validate_capacity(cap_mode, cap_ratio, cap, hard_cap)
    if not isinstance(mirror_sym, bool):
        raise ValueError("mirror_sym must be bool")
    if cap_mode == "ratio" and (density_per_slot is not None or dynamic_quality or oracle_hindsight):
        raise ValueError("causal ratio cannot combine with full schedule or oracle modes")
    if mode not in {"early_batch", "live_wave"} or q25_mode not in {"disabled", "prior_positive_ev_q25"}:
        raise ValueError("unknown mode or q25_mode")
    if history_scope not in {"expanding", "prior_mature_windows"}:
        raise ValueError("unknown history_scope")
    if ((history_scope == "expanding" and history_lookback_windows is not None)
            or (history_scope == "prior_mature_windows" and
                (isinstance(history_lookback_windows, bool) or not isinstance(history_lookback_windows, (int, np.integer))
                 or history_lookback_windows < 1))):
        raise ValueError("invalid history_lookback_windows")
    if history_unit not in {"wave_fixture_best", "opportunity_row"} or q_comparison not in {">=", ">"}:
        raise ValueError("unknown history_unit or q_comparison")
    if pool_rule_id != "ALL20_LEGAL" or warmup_action not in {"ev_only", "no_action"}:
        raise ValueError("unknown pool_rule_id or warmup_action")
    for name, value in (("history_water_min", history_water_min), ("exec_water_min", exec_water_min)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float, np.number))
                                  or not isfinite(float(value)) or value < 0):
            raise ValueError(f"invalid {name}")
        if value is not None:
            source = candidates if name == "exec_water_min" else (history if history is not None else candidates)
            # 状态与资格过滤先行；冷启动、空休赛日或全部无效的原始行不构成水门样本。
            water_pool = _online_pool(source, mode)
            if water_pool.empty:
                continue
            if "hk_odds" not in water_pool:
                raise ValueError(f"{name} requires finite non-empty hk_odds")
            water_values = pd.to_numeric(water_pool.hk_odds, errors="coerce")
            if water_values.isna().any() or not np.isfinite(water_values).all():
                raise ValueError(f"{name} requires finite non-empty hk_odds")
    if history is not None and not history.empty:
        # 调用方传入的是期望身份；逐行观测必须来自独立历史，不能靠两个相等的参数自证。
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("external history requires an expected model_id")
        if history_model_id is not None and (not isinstance(history_model_id, str) or history_model_id != model_id):
            raise ValueError("model_id and history_model_id differ")
        columns = [name for name in ("model_id", "model_recipe_id") if name in history]
        if not columns:
            raise ValueError("external history requires a model_id or model_recipe_id column")
        for column in columns:
            if not history[column].eq(model_id).fillna(False).all():
                raise ValueError(f"history {column} does not match model_id")
    if history_scope == "prior_mature_windows" and not ({"window_id", "window_idx"} & set(candidates.columns)):
        raise ValueError("prior_mature_windows requires window_id or window_idx")
    for name, x, minimum in (("cap", cap, 0), ("hard_cap", hard_cap, 0), ("density_per_slot", density_per_slot, 1)):
        if x is not None and (
                isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < minimum):
            raise ValueError(f"invalid {name}")
    if (isinstance(ev_min, bool) or not isinstance(ev_min, (int, float, np.number)) or not isfinite(float(ev_min))
            or not isinstance(oracle_hindsight, bool) or not isinstance(dynamic_quality, bool)):
        raise ValueError("invalid threshold or diagnostic flag")
    if (density_per_slot is not None or dynamic_quality) and schedule is None:
        raise ValueError("dynamic policy requires a frozen schedule")
    if oracle_hindsight and dynamic_quality:
        raise ValueError("oracle must not claim an online remaining-capacity quality threshold")
    _history_rows(pd.DataFrame(), None, history_maturity, history_days, history_ev_floor, history_water_min)
    order = ["ev_unit", "match_id", "opportunity_key"]
    raw_pool, eligible_pool, pool, history_source, history_rows, ready_ns = _prepare_online(
        candidates, history, mode, history_maturity, history_unit, history_ev_floor,
        history_water_min, exec_water_min, mirror_sym)
    window_ready = {}
    if history_scope == "prior_mature_windows" and not history_source.empty:
        window_col = "window_id" if "window_id" in history_source else "window_idx"
        window_base = history_source.copy()
        window_keep = window_base.ev_unit.map(lambda x: isinstance(x, (int, float, np.number)) and isfinite(float(x)))
        if "eligible" in window_base:
            window_keep &= window_base.eligible.eq(True)
        if "status" in window_base:
            window_keep &= window_base.status.fillna("scheduled").isin(("scheduled", "confirmed", "active", "rescheduled"))
        for column in ("legal_mask", "legal_mask_b", "legal_mask_c"):
            if column in window_base:
                window_keep &= pd.to_numeric(window_base[column], errors="coerce").gt(0)
        if history_water_min is not None:
            window_keep &= pd.to_numeric(window_base.hk_odds, errors="coerce").ge(history_water_min)
        window_base = window_base.loc[window_keep].copy()
        if not window_base.empty:
            ready = window_base.label_available_at.notna() & window_base.label_available_at.ge(window_base.kickoff_utc)
            window_base["_ready_valid"] = ready
            window_base["_ready_at"] = pd.concat(
                [window_base.label_available_at,
                 window_base.kickoff_utc + pd.Timedelta(minutes=150)], axis=1).max(axis=1).where(ready)
            grouped = window_base.groupby(window_col, dropna=True).agg(
                complete=("_ready_valid", "all"), ready_at=("_ready_at", "max"))
            window_ready = {key: value for key, (complete, value) in grouped.iterrows()
                            if bool(complete) and pd.notna(value)}
    meta = {"mode": mode, "is_hindsight_oracle": oracle_hindsight, "history_maturity": history_maturity,
            "history_scope": history_scope, "history_unit": history_unit, "q25_mode": q25_mode,
            "ev_min": ev_min, "hard_cap": hard_cap, "history_days": history_days,
            "q_quantile": float(q_quantile), "q_threshold": None,
            "density_per_slot": density_per_slot, "dynamic_quality": dynamic_quality, "waves": []}
    if min_season_round is not None:
        meta["min_season_round"] = min_season_round
    if history_fixtures is not None:
        meta["history_fixtures"] = int(history_fixtures)
    if mirror_sym:
        meta["mirror_sym"] = True
    if cap_mode == "ratio":
        meta.update(cap_mode=cap_mode, cap_ratio=float(cap_ratio), capacity_basis="visible_eligible_fixtures")
    if pool.empty:
        return pool.reset_index(drop=True), meta
    visible = _visible_schedule(eligible_pool) if cap_mode == "ratio" else None
    fixture_clock = _fixture_clock(history_source,history_water_min) if history_fixtures is not None else None
    # 批量离线回放快速通道：跳过逐波全量历史排序与 SHA256 字符串拼接，纯 NumPy 切片保持逐单严格等价。
    if (not include_wave_receipts and not oracle_hindsight and not dynamic_quality
            and density_per_slot is None and history_scope == "expanding"):
        prepared = _fast_waves(pool, history_rows, ready_ns)
        enabled = q25_mode != "disabled"
        thresholds = _fast_thresholds(prepared, (q_quantile,), history_days, enabled, history_fixtures, fixture_clock)[0]
        indices = _fast_pick(prepared, thresholds, _bounded_cap(hard_cap, cap), ev_min, q_comparison,
                             enabled, warmup_action, visible, cap_ratio, hard_cap)
        meta["q_threshold"] = thresholds[-1] if thresholds else None
        meta["waves"] = [{"sales_day": prepared[1][i], "decision_at_ns": int(prepared[2][i])}
                         for i in prepared[0][:-1]]
        if visible is not None:
            for wave in meta["waves"]:
                cv, n = _ratio_capacity(visible, wave["sales_day"], wave["decision_at_ns"], cap_ratio, hard_cap)
                wave.update(cap=cv, visible_fixtures=n)
        return pool.iloc[indices].reset_index(drop=True), meta
    def best(frame):
        return frame.sort_values(order, ascending=[False, True, True]).drop_duplicates("match_id")

    issued, parts = set(), []
    history_receipts = {}
    raw_counts = raw_pool.groupby(["sales_day", "decision_at"], sort=False).size().to_dict()
    eligible_counts = eligible_pool.groupby(["sales_day", "decision_at"], sort=False).size().to_dict()
    for day, day_pool in pool.groupby("sales_day", sort=True):
        times = []
        if density_per_slot is not None or dynamic_quality:
            if day not in schedule:
                raise ValueError(f"missing frozen schedule for {day}")
            times = sorted(_wave_utc(t) for t in schedule[day])
            if any(_sales_day(t) != day for t in times):
                raise ValueError("schedule timestamp outside sales day")
        capacity = _bounded_cap(hard_cap, cap if density_per_slot is None else math.ceil(len(times) / density_per_slot))
        remaining, hindsight = capacity, []
        used = 0
        by_at = {}
        for at, wave in day_pool.groupby("decision_at", sort=True):
            if visible is not None:
                capacity, visible_n = _ratio_capacity(visible, day, at.value, cap_ratio, hard_cap)
                remaining = max(0, capacity - used)
            history_end = int(np.searchsorted(ready_ns, at.value, side="left"))
            past = history_rows.iloc[:history_end]
            day_floor = None
            if history_days is not None and not past.empty:
                day_floor = at - pd.Timedelta(days=int(history_days))
                past = past.loc[past.decision_at.ge(day_floor)]
            fixture_end = None
            if history_fixtures is not None:
                fixture_end = int(np.searchsorted(fixture_clock[1], at.value, side="left"))
                ids = _recent_fixture_ids(fixture_clock, fixture_end, history_fixtures)
                past = past.loc[past.match_id.isin(ids)]
            window_key = None
            if history_scope == "prior_mature_windows" and not past.empty:
                window_col = "window_id" if "window_id" in past else "window_idx"
                current = wave[window_col].min()
                prior_windows = sorted(key for key, ready_at in window_ready.items()
                                       if key < current and ready_at < at)[-history_lookback_windows:]
                window_key = tuple(prior_windows)
                past = past.loc[past[window_col].isin(prior_windows)]
            cache_key = (history_end, window_key, None if day_floor is None else day_floor.value, fixture_end)
            cached = history_receipts.get(cache_key)
            if cached is None:
                if q25_mode != "disabled" and not past.empty:
                    cached_q25 = float(past.ev_unit.quantile(.25))
                    cached_q = cached_q25 if q_quantile == .25 else float(past.ev_unit.quantile(q_quantile))
                else:
                    cached_q25 = cached_q = None
                ordered_past = past.sort_values(["decision_at", "match_id", "opportunity_key"])
                decision_ns = ordered_past.decision_at.array.asi8
                decision_iso = {int(value): pd.Timestamp(int(value), tz="UTC").isoformat()
                                for value in np.unique(decision_ns)}
                match_values = ordered_past.match_id.to_numpy(dtype="int64", copy=False)
                opportunity_values = ordered_past.opportunity_key.to_numpy(dtype=object, copy=False)
                keys_text = "\n".join(f"{decision_iso[int(decision)]}|{int(match_id)}|{opportunity_key}"
                                       for decision, match_id, opportunity_key
                                       in zip(decision_ns, match_values, opportunity_values))
                cached = (len(past), int(past.match_id.nunique()) if not past.empty else 0,
                          __import__("hashlib").sha256(keys_text.encode("utf-8")).hexdigest(),
                          cached_q25, cached_q)
                history_receipts[cache_key] = cached
            history_n, history_unique, history_sha, q25, q_threshold = cached
            if q_threshold is None and q25_mode != "disabled" and warmup_action == "no_action":
                threshold = float("inf")
            else:
                threshold = max(ev_min, q_threshold) if q_threshold is not None else ev_min
            meta["q_threshold"] = q_threshold
            if dynamic_quality:
                opportunities = sum(t >= at for t in times)
                if not past.empty and opportunities:
                    threshold = max(threshold, float(past.ev_unit.quantile(max(0., 1 - remaining / opportunities))))
            raw_n = int(raw_counts.get((day, at), 0))
            eligible_n = int(eligible_counts.get((day, at), 0))
            receipt = {"sales_day": day, "decision_at": at, "raw_candidates_n": raw_n,
                       "eligible_candidates_n": eligible_n, "rejected_counts": {},
                       "history_n": history_n, "history_unique_matches": history_unique,
                       "history_keys_sha256": history_sha,
                       "q_quantile": float(q_quantile), "q_threshold": q_threshold, "q25": q25,
                       "threshold": threshold, "cap": None if math.isinf(capacity) else capacity,
                       "remaining_before": None if oracle_hindsight or math.isinf(remaining) else remaining,
                       "remaining_after": None, "selected_keys": []}
            if visible is not None:
                receipt["visible_fixtures"] = visible_n
            if mode == "early_batch":
                receipt["batch_id"] = wave["batch_id"].iat[0]
            else:
                receipt["contains_pre_t20"] = bool((wave.kickoff_utc.array.asi8 >
                                                      at.value + pd.Timedelta(minutes=20).value).any())
            meta["waves"].append(receipt)
            by_at[at] = receipt
            wave_ev = wave.ev_unit.to_numpy(dtype="float64", copy=False)
            wave_ids = wave.match_id.to_numpy(dtype="int64", copy=False)
            pass_q = wave_ev >= threshold if q_comparison == ">=" else wave_ev > threshold
            above_ev = wave_ev > ev_min
            passing = pass_q & above_ev
            already = np.fromiter((int(match_id) in issued for match_id in wave_ids), dtype=bool, count=len(wave_ids))
            option_positions = np.flatnonzero(passing & ~already)
            chosen_positions, seen_matches = [], set()
            same_match_rejected = cap_rejected = 0
            for position in option_positions:
                match_id = int(wave_ids[position])
                if match_id in seen_matches:
                    same_match_rejected += 1
                elif len(chosen_positions) < remaining:
                    chosen_positions.append(position)
                    seen_matches.add(match_id)
                else:
                    cap_rejected += 1
            selected = wave.iloc[chosen_positions]
            receipt["rejected_counts"] = {"illegal": raw_n - eligible_n,
                                           "water": eligible_n - len(wave),
                                           "ev_min": int((~above_ev).sum()),
                                           "q_threshold": int((above_ev & ~pass_q).sum()),
                                           "already_issued": int((passing & already).sum()),
                                           "same_match": same_match_rejected, "cap": cap_rejected}
            if oracle_hindsight:
                hindsight.append(wave.loc[passing & ~already])
                continue
            issued.update(selected.match_id)
            remaining -= len(selected)
            used += len(selected)
            receipt["selected_keys"] = list(zip(selected.match_id, selected.opportunity_key))
            receipt["remaining_after"] = None if math.isinf(remaining) else remaining
            parts.append(selected)
        if oracle_hindsight:
            candidates_for_oracle = pd.concat(hindsight) if hindsight else pool.iloc[:0]
            selected = best(candidates_for_oracle).head(capacity if not math.isinf(capacity) else len(candidates_for_oracle))
            for at, group in selected.groupby("decision_at"):
                by_at[at]["selected_keys"] = list(zip(group.match_id, group.opportunity_key))
            issued.update(selected.match_id)
            parts.append(selected)
    return (pd.concat(parts, ignore_index=True) if parts else pool.iloc[:0].copy()), meta
