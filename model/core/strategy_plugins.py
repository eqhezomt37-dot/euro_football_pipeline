"""轻量策略插件开关层：线上推理与离线 14 列消融共用同一份纯函数口径。"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping


@dataclass(frozen=True)
class StrategyPlugins:
    """所有交易策略开关的扁平只读视图（值为 False/None 即关闭该插件）。"""

    min_season_round: int | None = 5
    min_hk: float = 0.76
    watchlist_only_markets: frozenset[str] = frozenset()
    score_threshold: float = 1.8
    max_picks_per_match: int = 1
    live_confirm_policy: str = "route_b_layered"
    use_prob_head_vip: bool = True
    live_steam_veto_threshold: float | None = -0.035
    corner_ext_vip_threshold: float | None = None
    enable_corner_solo: bool = False
    corner_solo_threshold: float = 1.50

    @classmethod
    def from_active(cls, active: Mapping[str, Any] | None) -> "StrategyPlugins":
        """从 active.json（兼容顶层旧键与可选 strategy_plugins 嵌套块）解析全部插件开关。"""
        cfg = dict(active or {})
        nested = cfg.get("strategy_plugins")
        if isinstance(nested, Mapping):
            # 嵌套块仅作可选分组视图，缺省时沿用顶层现役键。
            cfg = {**cfg, **nested}
        thresholds = cfg.get("thresholds") if isinstance(cfg.get("thresholds"), Mapping) else {}
        min_round_raw = cfg.get("min_season_round", 5)
        min_round = int(min_round_raw) if min_round_raw is not None else None
        steam_raw = cfg.get("live_steam_veto_threshold", None)
        ext_raw = cfg.get("corner_ext_vip_threshold", None)
        return cls(
            min_season_round=min_round if (min_round is not None and min_round > 1) else None,
            min_hk=float(cfg.get("min_hk", 0.76)),
            watchlist_only_markets=frozenset(str(m) for m in (cfg.get("watchlist_only_markets") or ())),
            score_threshold=float(thresholds.get("regular", cfg.get("score_threshold", 1.8))),
            max_picks_per_match=max(1, int(cfg.get("max_picks_per_match", 1))),
            live_confirm_policy=str(cfg.get("live_confirm_policy") or "route_b_layered"),
            use_prob_head_vip=bool(cfg.get("use_prob_head_vip", True)),
            live_steam_veto_threshold=float(steam_raw) if steam_raw is not None else None,
            corner_ext_vip_threshold=float(ext_raw) if ext_raw is not None else None,
            enable_corner_solo=bool(cfg.get("enable_corner_solo", False)),
            corner_solo_threshold=float(cfg.get("corner_solo_threshold", 1.50)),
        )


def is_corner_ext_candidate(
    *,
    signal_track: str,
    mcat: str = "",
    market_key: str = "",
    enable_corner_solo: bool = False,
) -> bool:
    """判断单条候选是否命中跨庄角球开盘强挺插件作用域。

    现役关停独立角球副赛道后，插件作用于主推池角球（signal_track=='main' 且为角球类）；
    若显式启用 enable_corner_solo=True，亦兼容独立角球副赛道。
    """
    trk = str(signal_track or "main").strip().lower()
    cat = str(mcat or "").strip().lower()
    mk = str(market_key or "").strip().lower()
    is_corner = (cat == "corner") or ("corner" in mk)
    if trk == "main":
        return is_corner
    return bool(enable_corner_solo and trk == "corner_solo" and is_corner)


def apply_corner_ext_vip_decision(
    *,
    is_vip: bool,
    board_score: float,
    cold_start: bool,
    ev: float,
    ext_edge: float,
    threshold: float | None,
    signal_track: str = "main",
    mcat: str = "",
    market_key: str = "",
    enable_corner_solo: bool = False,
) -> tuple[bool, float, bool]:
    """跨庄角球开盘强挺升重点纯函数；返回 (is_vip, board_score, boosted_by_ext)。

    严守三道边界：非冷启动、ev >= 0、外庄开盘价差严格高于阈值，并保持 90+ <=> VIP 硬契约。
    """
    if (
        is_vip
        or threshold is None
        or not is_corner_ext_candidate(
            signal_track=signal_track,
            mcat=mcat,
            market_key=market_key,
            enable_corner_solo=enable_corner_solo,
        )
        or bool(cold_start)
        or not (math.isfinite(float(ev)) and float(ev) >= 0.0)
        or not (math.isfinite(float(ext_edge)) and float(ext_edge) > float(threshold))
    ):
        return bool(is_vip), float(board_score), False
    return True, max(float(board_score), 90.0), True


def resolve_stake_units(
    *,
    is_vip: bool,
    is_s2_core: bool,
    live_confirm_policy: str,
    use_prob_head_vip: bool = True,
    boosted_by_ext: bool = False,
    ext_bypass_layered_cap: bool = True,
) -> float:
    """统一计算单注仓位（1.0u 或 1.5u），供离线 14 列消融与规则校验共用。"""
    if boosted_by_ext and ext_bypass_layered_cap:
        return 1.5
    if not use_prob_head_vip:
        return 1.0
    if live_confirm_policy == "route_b_layered":
        return 1.5 if (is_vip and is_s2_core) else 1.0
    return 1.5 if is_vip else 1.0
