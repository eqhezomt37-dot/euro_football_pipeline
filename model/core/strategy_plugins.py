"""轻量策略插件开关层：线上推理与离线 14 列消融共用同一份纯函数口径。"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

# 2026-12-13 决策出处：EXP-V40-CARD-COUNT（五大 Dev/26-27 + M2 双阈值四战场零调参全胜，A8-30 正式弃用）。
# 下周复盘点（2026-12-20 前后）：核对私有快照中 league_card_drift_delta 与熔断状态落盘、有无误触发/漏触发。
CARD_DRIFT_LEVEL_MARKETS = frozenset({"card_line", "home_card_ft", "away_card_ft"})
CARD_DRIFT_DECAY = 0.96
CARD_DRIFT_PRIOR_GLOBAL = 40.0
CARD_DRIFT_PRIOR_LEAGUE = 25.0
CARD_DRIFT_CLIP_ABS = 0.20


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
    card_drift_breaker_threshold: float | None = None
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
        card_drift_raw = cfg.get("card_drift_breaker_threshold", None)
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
            card_drift_breaker_threshold=float(card_drift_raw) if card_drift_raw is not None else None,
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


def compute_league_card_drift_states(
    history_rows: Sequence[tuple[str, float, float]],
    *,
    leagues: Sequence[str] = (),
    decay_per_game: float = CARD_DRIFT_DECAY,
    prior_n_global: float = CARD_DRIFT_PRIOR_GLOBAL,
    prior_n_league: float = CARD_DRIFT_PRIOR_LEAGUE,
    clip_abs: float = CARD_DRIFT_CLIP_ABS,
) -> dict[str, float]:
    """按严格因果分层指数衰减计算各联赛发牌对数漂移状态 delta_log_mkt。

    调用方必须保证 history_rows 仅包含已通过 150 分钟成熟门禁的完赛记录，且按
    (kickoff_utc, fixture_id) 升序排列，每项为 (league, actual_total_cards, expected_cards)。
    正值表示联赛近期实际发牌明显高于庄家牌盘泊松预期均值（小牌逆风）。
    """
    g_y = g_m = g_w = 0.0
    lg_state: dict[str, list[float]] = {}
    g_decay = float(decay_per_game) ** 0.25

    for league, actual_cards, expected_cards in history_rows:
        y = float(actual_cards)
        m = float(expected_cards)
        if not (math.isfinite(y) and math.isfinite(m) and y >= 0.0 and m > 1e-6):
            continue
        m_clamped = min(max(m, 0.5), 15.0)
        g_y = g_y * g_decay + y
        g_m = g_m * g_decay + m_clamped
        g_w = g_w * g_decay + 1.0

        lg = str(league)
        st = lg_state.setdefault(lg, [0.0, 0.0, 0.0])
        st[0] = st[0] * decay_per_game + y
        st[1] = st[1] * decay_per_game + m_clamped
        st[2] = st[2] * decay_per_game + 1.0

    if g_m > 1e-6:
        raw_g = math.log(max(g_y, 1e-6) / max(g_m, 1e-6))
        b_g = (g_w / (g_w + prior_n_global)) * raw_g
    else:
        b_g = 0.0

    target_leagues = list(dict.fromkeys([*(str(lg) for lg in leagues), *lg_state.keys()]))
    deltas: dict[str, float] = {}
    for lg in target_leagues:
        st = lg_state.get(lg)
        if st is not None and st[1] > 1e-6:
            raw_lg = math.log(max(st[0], 1e-6) / max(st[1], 1e-6))
            b_lg = (st[2] * raw_lg + prior_n_league * b_g) / (st[2] + prior_n_league)
        else:
            b_lg = b_g
        deltas[lg] = float(max(-clip_abs, min(clip_abs, b_lg)))
    return deltas


def evaluate_card_drift_breaker(
    *,
    mcat: str = "",
    market_key: str = "",
    side_tag: str = "",
    league_delta: float | None = None,
    threshold: float | None = None,
) -> tuple[bool, str, str]:
    """评估单条候选是否触发联赛发牌强上漂硬熔断；返回 (blocked, status_text, reason_text)。

    仅作用于全场大小牌及单队牌的小牌（card_line / home_card_ft / away_card_ft + under），
    绝不触碰进球、角球、让牌（card_asian）与大牌（over）。
    """
    cat = str(mcat or "").strip().lower()
    mk = str(market_key or "").strip().lower()
    side = str(side_tag or "").strip().lower()
    is_card_under = (
        side == "under"
        and mk in CARD_DRIFT_LEVEL_MARKETS
        and (not cat or cat == "card")
    )
    has_delta = league_delta is not None and math.isfinite(float(league_delta))
    delta_val = float(league_delta) if has_delta else None

    if not is_card_under:
        return False, "不适用(非小牌)", ""
    if threshold is None:
        if delta_val is not None:
            return False, f"已关闭(delta={delta_val:+.4f})", ""
        return False, "已关闭(缺漂移)", ""

    thr = float(threshold)
    if delta_val is None:
        return False, f"未触发(缺漂移,门槛>{thr:+.3f})", ""
    if delta_val > thr:
        return (
            True,
            f"已熔断(delta={delta_val:+.4f}>{thr:+.3f},跳过小牌)",
            f"联赛近期实际发牌明显高于盘口(delta={delta_val:+.4f} > {thr:+.3f})，触发强上漂硬熔断跳过小牌",
        )
    return False, f"未触发(delta={delta_val:+.4f}<={thr:+.3f})", ""
