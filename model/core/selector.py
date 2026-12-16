"""唯一纯选单契约：统一合法候选过滤、分市场门槛、确定性排序与纯诊断 Top-K。

本模块不隐式读取可变 active.json，也不修改输入 DataFrame，供 eval_benchmark、
scripts/exp.py 裁决与离线回放共享同一套选单语义，消除规则双副本。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from model.core.pools import POOL_ALIASES, filter_pool

DEV_SEASONS: tuple[str, ...] = ("2023-24", "2024-25", "2025-26")
REFERENCE_SEASON: str = "2026-27"


@dataclass(frozen=True)
class SelectorPolicy:
    """不可变选单规则快照（所有参数由调用方显式传入）。"""

    pool: str = "all_20"
    min_season_round: int = 5
    min_hk: float = 0.76
    regular_threshold: float = 1.80
    watchlist: frozenset[str] = field(default_factory=frozenset)
    market_regular_thresholds: Mapping[str, float] | None = None
    match_cap: int = 1
    card_drift_breaker_threshold: float | None = None
    drop_derived_corner: bool = False

    @classmethod
    def from_config(
        cls,
        cfg: Mapping[str, Any],
        *,
        watchlist: Sequence[str] | set[str] | frozenset[str] | None = None,
        market_regular_thresholds: Mapping[str, float] | None = None,
        regular_threshold: float | None = None,
        track: str | None = None,
        drop_derived_corner: bool | None = None,
    ) -> "SelectorPolicy":
        """从冻结配置字典构造选单策略；未传覆盖项时使用配置内声明字段。"""
        thresholds = cfg.get("thresholds") if isinstance(cfg.get("thresholds"), Mapping) else {}
        track_thresholds = cfg.get("track_thresholds") if isinstance(cfg.get("track_thresholds"), Mapping) else {}
        track_key = str(track).strip().lower() if track else None
        if regular_threshold is not None:
            reg = float(regular_threshold)
        elif track_key and isinstance(track_thresholds.get(track_key), Mapping) and "regular" in track_thresholds[track_key]:
            reg = float(track_thresholds[track_key]["regular"])
        else:
            reg = float(thresholds.get("regular", 1.80))
        watch_raw = cfg.get("watchlist_only_markets") or () if watchlist is None else watchlist
        watch = frozenset(str(m) for m in watch_raw if str(m))
        if market_regular_thresholds is not None:
            overrides = (
                {str(k): float(v) for k, v in market_regular_thresholds.items()}
                if market_regular_thresholds
                else None
            )
        elif track_key == "live" and isinstance(cfg.get("live_market_regular_thresholds"), Mapping):
            raw_ov = cfg.get("live_market_regular_thresholds") or {}
            overrides = {str(k): float(v) for k, v in raw_ov.items()} if raw_ov else None
        else:
            overrides = None
        if drop_derived_corner is not None:
            drop_dc = bool(drop_derived_corner)
        elif track_key == "early":
            drop_dc = bool(cfg.get("early_drop_derived_corner", False))
        else:
            drop_dc = False
        raw_pool = str(cfg.get("pool", "all_20"))
        pool = POOL_ALIASES.get(raw_pool, raw_pool)
        breaker = cfg.get("card_drift_breaker_threshold")
        return cls(
            pool=pool,
            min_season_round=int(cfg.get("min_season_round", 5)),
            min_hk=float(cfg.get("min_hk", 0.76)),
            regular_threshold=reg,
            watchlist=watch,
            market_regular_thresholds=overrides,
            match_cap=max(1, int(cfg.get("max_picks_per_match", 1))),
            card_drift_breaker_threshold=None if breaker is None else float(breaker),
            drop_derived_corner=drop_dc,
        )


def bet_keys(frame: pd.DataFrame) -> pd.Series:
    """生成稳定合同键：match_id|market_key|side_tag|line(.3f)。"""
    match_col = "match_id" if "match_id" in frame else "fixture_id"
    ids = pd.to_numeric(frame[match_col], errors="raise").astype(np.int64).astype(str)
    line_values = pd.to_numeric(
        frame.get("line", pd.Series(np.nan, index=frame.index)), errors="coerce"
    ).round(3).to_numpy(dtype=float)
    line = pd.Series(np.char.mod("%.3f", line_values), index=frame.index)
    market_key = frame.get("market_key", pd.Series("", index=frame.index)).astype(str)
    side = frame.get("side_tag", pd.Series("", index=frame.index)).astype(str)
    return ids + "|" + market_key + "|" + side + "|" + line


def filter_eligible_candidates(
    frame: pd.DataFrame,
    *,
    pool: str = "all_20",
    min_season_round: int = 5,
    min_hk: float = 0.76,
) -> pd.DataFrame:
    """统一基础合法候选过滤：池子、R5+、港水门禁与 sales_week 派生。"""
    resolved_pool = POOL_ALIASES.get(str(pool), str(pool))
    out = filter_pool(frame, resolved_pool)
    mask = pd.to_numeric(out["round_no"], errors="coerce").ge(int(min_season_round))
    mask &= pd.to_numeric(out["hk_odds"], errors="coerce").ge(float(min_hk))
    out = out.loc[mask].copy()
    if "sales_week" not in out and "sales_day" in out:
        sale_day = pd.to_datetime(out["sales_day"], errors="coerce")
        iso = sale_day.dt.isocalendar()
        out["sales_week"] = iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)
    return out


def is_derived_mask(frame: pd.DataFrame) -> np.ndarray:
    """识别模型派生/星标盘口行，与 predict_daily._derived_mask 严格同口径。"""
    mask = frame.get("price_origin", pd.Series("", index=frame.index)).astype(str).eq("model_derived")
    if "is_star" in frame:
        mask = mask | pd.to_numeric(frame["is_star"], errors="coerce").eq(1)
    return mask.to_numpy(dtype=bool)


def is_derived_corner_mask(frame: pd.DataFrame) -> np.ndarray:
    """识别模型推算角球行（早盘 A 档停推算角，在同场正式竞争前分流至研究观察）。"""
    mcat = frame.get("mcat", pd.Series("", index=frame.index)).fillna("").astype(str).str.casefold()
    market_key = frame.get("market_key", pd.Series("", index=frame.index)).fillna("").astype(str).str.casefold()
    market_cn = frame.get("market", pd.Series("", index=frame.index)).fillna("").astype(str)
    is_corner = (
        mcat.eq("corner")
        | market_key.str.contains("corner", regex=False)
        | market_cn.str.contains("角", regex=False)
    ).to_numpy(dtype=bool)
    return is_derived_mask(frame) & is_corner


def _demoted_mask(frame: pd.DataFrame) -> np.ndarray:
    """与 split_daily_tiers 同口径：识别被执行门禁降级的候选行。"""
    demoted = np.zeros(len(frame), dtype=bool)
    if "execution_eligible" in frame:
        demoted |= frame["execution_eligible"].eq(False).to_numpy(dtype=bool)
    if "decision_type" in frame:
        demoted |= frame["decision_type"].astype(str).eq("watchlist_only").to_numpy(dtype=bool)
    if "exec_action" in frame:
        demoted |= frame["exec_action"].astype(str).isin(("watchlist_only", "blocked", "rejected")).to_numpy(dtype=bool)
    return demoted


def select_official_variants(
    frame: pd.DataFrame,
    variants: Sequence[tuple[str, str, frozenset[str]]],
    *,
    policy: SelectorPolicy,
    prepared: bool = False,
    topk_dev_ref: Mapping[str, int] | None = None,
    topk_by_season: Mapping[str, int] | None = None,
    dev_seasons: Sequence[str] = DEV_SEASONS,
    reference_season: str = REFERENCE_SEASON,
) -> dict[str, pd.DataFrame]:
    """按唯一选单契约批量执行同场限单与可选纯诊断 Top-K。

    说明：
    - 与 production `split_daily_tiers` 逐键等价：先按玩法各自有效门槛筛出达标候选，
      再按 `(score DESC, match_id, market_key, market, side_tag, line ASC)` 稳定排序并同场取 Top-cap。
    - `topk_dev_ref` / `topk_by_season` 仅作纯排序诊断，不应用于线上配额。
    """
    if policy.card_drift_breaker_threshold is not None:
        raise ValueError("配置启用了牌类熔断，但纯 selector 不在无因果漂移快照下静默放行")

    base = (
        frame
        if prepared
        else filter_eligible_candidates(
            frame,
            pool=policy.pool,
            min_season_round=policy.min_season_round,
            min_hk=policy.min_hk,
        )
    )
    if base.empty:
        return {label: base.iloc[:0].copy() for label, _, _ in variants}

    match_col = "match_id" if "match_id" in base else "fixture_id"
    if match_col not in base:
        raise ValueError("候选表缺少 match_id 或 fixture_id，无法按场去重")

    is_topk_diag = topk_dev_ref is not None or topk_by_season is not None
    markets = base.get("market", pd.Series("", index=base.index)).fillna("").astype(str).to_numpy()
    match_ids = pd.to_numeric(base[match_col], errors="raise").to_numpy(dtype=np.int64)
    not_demoted = ~_demoted_mask(base)
    if policy.drop_derived_corner:
        # 早盘 A 档现役口径：推算角球在同场正式竞争前剔除（研究观察池保留，不占用正式名额）。
        not_demoted = not_demoted & (~is_derived_corner_mask(base))

    # 与 split_daily_tiers 保持完全一致的稳定次级排序键。
    tie_cols = (
        [col for col in (match_col, "pair_id") if col in base]
        if topk_dev_ref is not None
        else [col for col in (match_col, "market_key", "market", "side_tag", "line") if col in base]
    )
    tie_arrays = [
        pd.to_numeric(base[col], errors="coerce").fillna(-np.inf).to_numpy(dtype=float)
        if col == "line"
        else base[col].fillna("").astype(str).to_numpy()
        if col != match_col
        else match_ids
        for col in tie_cols
    ]

    reg_default = float(policy.regular_threshold)
    overrides = policy.market_regular_thresholds
    eff_regular = (
        np.array([float(overrides.get(m, reg_default)) for m in markets], dtype=float)
        if overrides and not is_topk_diag
        else None
    )
    cap = max(1, int(policy.match_cap))

    result: dict[str, pd.DataFrame] = {}
    for label, score_col, excluded in variants:
        allowed = (
            ~np.isin(markets, np.asarray(sorted(excluded), dtype=object))
            if excluded
            else np.ones(len(base), dtype=bool)
        )
        scores = pd.to_numeric(base[score_col], errors="coerce").to_numpy(dtype=float)
        valid = allowed & not_demoted & np.isfinite(scores)
        if eff_regular is not None:
            # 客角 >= 1.55 等玩法级降档：先按各自有效门槛筛出达标正式候选，再同场按原分取 Top-cap。
            valid = valid & (scores >= eff_regular)

        candidate_idx = np.flatnonzero(valid)
        if not len(candidate_idx):
            result[label] = base.iloc[:0].copy()
            continue

        keys = [values[candidate_idx] for values in tie_arrays]
        order = candidate_idx[np.lexsort(tuple(reversed(keys)) + (-scores[candidate_idx],))]
        if cap == 1:
            _, first = np.unique(match_ids[order], return_index=True)
            selected = order[np.sort(first)]
        else:
            seen_counts: dict[int, int] = {}
            picked_list: list[int] = []
            for row_i in order:
                mid = int(match_ids[row_i])
                cnt = seen_counts.get(mid, 0)
                if cnt < cap:
                    seen_counts[mid] = cnt + 1
                    picked_list.append(int(row_i))
            selected = np.asarray(picked_list, dtype=np.int64)

        picks = base.iloc[selected].copy()
        picks["score"] = scores[selected]

        if not is_topk_diag:
            if eff_regular is None:
                picks = picks.loc[picks["score"].ge(reg_default)].copy()
        elif topk_by_season is not None:
            parts: list[pd.DataFrame] = []
            seasons_series = picks["season"].astype(str)
            tie_fallback = [c for c in (match_col, "market_key", "market", "side_tag", "line") if c in picks]
            for sname, k_val in topk_by_season.items():
                grp = picks.loc[seasons_series.eq(str(sname))]
                parts.append(
                    grp.sort_values(
                        ["score", *tie_fallback],
                        ascending=[False, *([True] * len(tie_fallback))],
                        kind="mergesort",
                    ).head(max(0, int(k_val)))
                )
            picks = pd.concat(parts, ignore_index=True) if parts else picks.iloc[:0].copy()
        elif topk_dev_ref is not None:
            parts = []
            seasons_series = picks["season"].astype(str)
            for key, season_mask in (
                ("dev", seasons_series.isin(dev_seasons)),
                ("ref", seasons_series.eq(reference_season)),
            ):
                grp = picks.loc[season_mask]
                tie = "pair_id" if "pair_id" in grp else match_col
                parts.append(
                    grp.sort_values(["score", tie], ascending=[False, True], kind="mergesort").head(
                        max(0, int(topk_dev_ref.get(key, 0)))
                    )
                )
            picks = pd.concat(parts, ignore_index=True) if parts else picks.iloc[:0].copy()

        result[label] = picks.reset_index(drop=True)
    return result


def classify_tier_from_thresholds(score: float, thresholds: Mapping[str, float]) -> str:
    """纯函数信号分档映射（与 picks_common.classify_signal_tier 口径 100% 一致）。"""
    if score >= float(thresholds.get("super_signal", 2.2)):
        return "超级强信号"
    if score >= float(thresholds.get("high_confidence", 2.0)):
        return "高强度信号"
    if score >= float(thresholds.get("regular", 1.8)):
        return "常规精选"
    if score >= float(thresholds.get("reference", thresholds.get("regular", 1.8))):
        return "稳健参考"
    return "焦点观察"


def split_tiers_by_policy(
    df: pd.DataFrame,
    *,
    score_col: str = "score",
    thresholds: Mapping[str, float],
    watchlist_top_n: int = 2,
    match_cap: int = 1,
    market_regular_thresholds: Mapping[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """唯一生产/离线三档分流纯契约：拆分正式精选、稳健参考与焦点观察。

    规则与现役 split_daily_tiers 逐键等价：
    - 降级行（execution_eligible=False / watchlist_only / blocked / rejected）先隔离，不占用同场正式名额；
    - 启用 market_regular_thresholds 时先按玩法各自有效门槛筛出达标正式候选再同场取 Top-cap，
      确保客角 >= 1.55 仅作空场补漏而不抢占原正式单；
    - 稳定次级排序键 `(score DESC, match_id, market_key, market, side_tag, line ASC)`。
    """
    if score_col not in df:
        raise ValueError(f"候选表缺少评分列：{score_col}")
    match_col = "match_id" if "match_id" in df else "fixture_id" if "fixture_id" in df else None
    if match_col is None:
        raise ValueError("候选表缺少 match_id 或 fixture_id，无法按场去重")

    ranked = df.copy()
    ranked[score_col] = pd.to_numeric(ranked[score_col], errors="coerce")
    tie_cols = [c for c in (match_col, "market_key", "market", "side_tag", "line") if c in ranked.columns]
    ranked = ranked.dropna(subset=[score_col]).sort_values(
        [score_col, *tie_cols], ascending=[False, *([True] * len(tie_cols))], kind="mergesort"
    )
    demoted = pd.Series(_demoted_mask(ranked), index=ranked.index)

    cap = max(1, int(match_cap))
    reg_default = float(thresholds["regular"])
    ref_limit = float(thresholds.get("reference", reg_default))
    overrides = {str(k): float(v) for k, v in (market_regular_thresholds or {}).items()}

    if overrides and "market" in ranked.columns:
        eff_regular = ranked["market"].astype(str).map(overrides).fillna(reg_default)
        eligible_pool = ranked.loc[~demoted]
        passed_pool = eligible_pool.loc[eligible_pool[score_col] >= eff_regular.loc[eligible_pool.index]]
        core = passed_pool.groupby(match_col, sort=False, group_keys=False).head(cap).copy()
        core_matches = set(core[match_col].tolist())
        rem_pool = eligible_pool.loc[~eligible_pool[match_col].isin(core_matches)]
        rem_ranked = rem_pool.groupby(match_col, sort=False, group_keys=False).head(cap)
        refs = rem_ranked[rem_ranked[score_col] >= ref_limit].copy()
        score_watch = rem_ranked[rem_ranked[score_col] < ref_limit].head(max(0, int(watchlist_top_n))).copy()
    else:
        eff_regular = pd.Series(reg_default, index=ranked.index, dtype=float)
        eligible_ranked = ranked.loc[~demoted].groupby(match_col, sort=False, group_keys=False).head(cap)
        core = eligible_ranked[eligible_ranked[score_col] >= reg_default].copy()
        refs = eligible_ranked[
            (eligible_ranked[score_col] >= ref_limit) & (eligible_ranked[score_col] < reg_default)
        ].copy()
        score_watch = eligible_ranked[eligible_ranked[score_col] < ref_limit].head(max(0, int(watchlist_top_n))).copy()

    demoted_watch = ranked.loc[demoted].groupby(match_col, sort=False, group_keys=False).head(cap).copy()
    watch = pd.concat([demoted_watch, score_watch], ignore_index=True) if not demoted_watch.empty else score_watch

    if overrides and not core.empty:
        core_eff = eff_regular.loc[core.index]
        core["signal_tier"] = [
            classify_tier_from_thresholds(score, {**thresholds, "regular": float(reg)})
            for score, reg in zip(core[score_col].tolist(), core_eff.tolist())
        ]
    else:
        core["signal_tier"] = core[score_col].map(lambda score: classify_tier_from_thresholds(score, thresholds))
    for frame in (refs, watch):
        frame["signal_tier"] = frame[score_col].map(lambda score: classify_tier_from_thresholds(score, thresholds))

    core["decision_type"] = "official_pick"
    core["stake_units"] = 1.0
    refs["decision_type"] = "reference_pick"
    refs["stake_units"] = 0.5
    watch["signal_tier"] = "焦点观察"
    watch["decision_type"] = "watchlist_only"
    watch["stake_units"] = 0.0
    return tuple(frame.reset_index(drop=True) for frame in (core, refs, watch))


def select_official_picks(
    frame: pd.DataFrame,
    *,
    score_col: str,
    policy: SelectorPolicy,
    prepared: bool = False,
) -> pd.DataFrame:
    """单方案正式选单入口（直接复用 select_official_variants，保证唯一规则源）。"""
    return select_official_variants(
        frame,
        [("official", score_col, policy.watchlist)],
        policy=policy,
        prepared=prepared,
    )["official"]
