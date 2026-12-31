"""V2 未开赛数据的逐场准入门禁与同源赛前特征生成器。"""
from __future__ import annotations

import copy
import csv
import hashlib
import math
import os
import pickle
import warnings
from collections import defaultdict, deque
from contextlib import closing
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd

from core.common import BIG5_LEAGUES, DB, FIVEDOLLAR_LEAGUES, normalize_season
from core.team_lookup import loose_key, translate_name
from core.settlement import REV_OUTCOME, SCORE_UNIT
from model.features.build_big5_v2 import (DEFAULT_CKPT_DIR, FIFA_CSV, UNB_SET, WIN_SET,
    _bayes_h1_ratio, _ha_history, _hcap_edges, _hcap_history_views, _team_prior_values,
    load_checkpoint_dict)
from model.features.v3_common import (
    build_market_side_features,
    compute_live_xi_features,
    compute_live_xi_sides,
    compute_schedule_load,
    project_live_xi_features,
    project_team_total_features as _project_team_total_features,
    rollover_previous_season,
)
from model.features.context_align import align_tm_espn_players, compute_absence_decay, compute_match_referee_features
from model.features.history_buffer import HistoryEventBuffer
from model.features.match_spine import build_match_spine, open_readonly_db
from model.features.multi_season_state import build_multi_season_state
from model.features.v2_loaders import (
    _strict_utc, coach_cutoff_day, coach_projection, fifa_window_features, fifa_window_row, select_active_coach_asof, target_market_stats, recent_total_history,
    _db_stat_fingerprint, _id_batches,
    _bayes,
    _ewm_unit,
    _fast_loads,
    _match_11v11,
    _parse_iso_dt,
    _py_mean,
    _py_std,
    _quarter_settle,
    _select_tm_market_value,
    _sf,
)
from model.features.water_lines import (
    de_vig_prob, effective_line, estimate_half_corner_hcap,
    derive_market_eff_lines, derive_team_totals, to_hk as dec_to_hk,
    DEFAULT_WATER_KAPPAS, V31_WATER_KAPPAS,
)

# 与 build_big5_v2.py 完全一致的 9 个 Real_Asian 真盘主市场定义
REAL_ASIAN_MARKETS: tuple[tuple[str, str, str, str, int], ...] = (
    ("goal", "hcap", "asian_handicap", "全场让球", 0),
    ("goal", "total", "goal_line", "全场大小球", 0),
    ("goal", "hcap", "asian_handicap_half", "半场让球", 1),
    ("goal", "total", "goal_line_half", "半场大小球", 1),
    ("corner", "hcap", "corner_asian", "全场让角", 0),
    ("corner", "total", "corner_line", "全场大小角", 0),
    ("corner", "total", "corner_line_half", "半场大小角", 1),
    ("card", "hcap", "card_asian", "全场让牌", 0),
    ("card", "total", "card_line", "全场大小牌", 0),
)


def valid_v4_quote(kind, line, first, second, *, is_star=False):
    """冻结训练使用的原盘口合法性。先隔离无效盘口，避免一个坏总盘影响整场推算。"""
    try:
        value=float(line)
        if not math.isfinite(value) or (kind in ("total","team_total") and value<=0):
            return False
        return all(v is not None and math.isfinite(float(v)) and float(v)>1 for v in (first,second)) and (
            is_star or abs(value*4-round(value*4))<=1e-8)
    except (TypeError, ValueError, OverflowError):
        return False


def v4_clean_odds(odds_json):
    out=dict(odds_json)
    for _,kind,key,_,_ in REAL_ASIAN_MARKETS:
        if key in out and not valid_v4_quote(kind,*_extract_market_quote(out,key)):
            out.pop(key,None)
    return out


def _v3_market_specs(odds_json: dict[str, Any], kappa_profile: Mapping[str, float] | str | None = None) -> list[tuple]:
    """按离线构表公式生成 V3 合成盘口的报价与元信息。"""
    use_poisson_kappa = kappa_profile == "poisson"
    kappa_profile = {} if use_poisson_kappa else DEFAULT_WATER_KAPPAS if kappa_profile is None else kappa_profile

    specs = []
    quotes = {key: _extract_market_quote(odds_json, key) for key in (
        "goal_line", "asian_handicap", "goal_line_half", "asian_handicap_half",
        "corner_line", "corner_asian", "corner_line_half", "card_line", "card_asian",
    )}
    poisson_eff = derive_market_eff_lines(quotes, include_half_corner=True) if use_poisson_kappa else {}
    corner_ah = quotes["corner_asian"]
    half_corner, half_hk_h, half_hk_a = estimate_half_corner_hcap(
        *corner_ah, alpha_diff=0.50, kappas=kappa_profile,
        h_eff_override=poisson_eff.get("corner_asian") if use_poisson_kappa else None,
        total_h1_mean=poisson_eff.get("corner_line_half") if use_poisson_kappa else None,
    )
    if half_corner is not None:
        half_eff = (poisson_eff.get("corner_asian_half") if use_poisson_kappa else
                    effective_line(float(half_corner), 1 + half_hk_h, 1 + half_hk_a, "corner_asian_half", kappas=kappa_profile))
        specs.append(("corner", "hcap", "corner_asian_half", "半场主让角*", 1,
                      float(half_corner), 1 + half_hk_h, 1 + half_hk_a, half_eff, 1, "Real_Asian"))
        if use_poisson_kappa:
            quotes["corner_asian_half"] = (float(half_corner), 1 + half_hk_h, 1 + half_hk_a)
    derived = derive_team_totals(quotes, include_half_corner=True, kappas=kappa_profile) or {}
    labels = {"goal_ft": ("goal", 0, "全场", "进球"), "goal_h1": ("goal", 1, "半场", "进球"),
              "corner_ft": ("corner", 0, "全场", "角球"), "corner_h1": ("corner", 1, "半场", "角球"),
              "card_ft": ("card", 0, "全场", "牌数")}
    for key, (line, mu, over_hk, under_hk) in derived.items():
        side, mcat, suffix = key.split("_")
        _, is_half, period, market_label = labels[f"{mcat}_{suffix}"]
        team = "主队" if side == "home" else "客队"
        specs.append((mcat, "team_total", key, f"{period}{team}{market_label}*", is_half,
                      line, 1 + over_hk, 1 + under_hk, mu, 1, "Derived_Star"))
    return specs


def _utc(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        dt = value
    elif value:
        try:
            dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _quote_hk(value: Any) -> float | None:
    if isinstance(value, dict):
        value = value.get("hk_odds", value.get("hk", value.get("odds")))
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _quote_metadata(match: dict[str, Any]) -> dict[str, str | None]:
    """仅从快照字段提取报价公司与采集时间，不以推理时点代替采集时点。"""
    bookmaker = match.get("bookmaker")
    if not bookmaker:
        source = str(match.get("odds_source") or "")
        if "bet365" in source.lower():
            bookmaker = "Bet365"
        elif "5dollar" in source.lower():
            bookmaker = "5Dollar"
    return {"bookmaker": bookmaker or None, "quote_time": match.get("odds_collected_at") or None}


def _extract_market_quote(odds_json: dict[str, Any], market_key: str) -> tuple[float | None, float | None, float | None]:
    """从 Bet365 赛前快照读取盘口线与双边欧赔，优先 closing，缺失时回退 opening。"""
    blk = odds_json.get(market_key) if isinstance(odds_json, dict) else None
    if not isinstance(blk, dict):
        return (None, None, None)
    cl = blk.get("closing") if isinstance(blk.get("closing"), dict) else blk.get("opening")
    if not isinstance(cl, dict):
        return (None, None, None)
    ln = _sf(cl.get("line"))
    if ln is None:
        return (None, None, None)
    is_hcap = ("handicap" in market_key) or ("asian" in market_key)
    o1 = _sf(cl.get("home") if is_hcap else cl.get("over"))
    o2 = _sf(cl.get("away") if is_hcap else cl.get("under"))
    return (ln, o1, o2)


def _has_valid_odds_json_hk(odds_json: dict[str, Any], min_hk: float, max_hk: float) -> bool:
    """检查真实 Bet365 赛前快照中是否至少存在一条有效港水盘口。"""
    for _, _, m_key, _, _ in REAL_ASIAN_MARKETS:
        ln, o1, o2 = _extract_market_quote(odds_json, m_key)
        if ln is None:
            continue
        for dec_o in (o1, o2):
            hk = dec_to_hk(dec_o) if dec_o is not None else None
            if hk is not None and min_hk <= hk <= max_hk:
                return True
    return False


def _has_pair_quotes(home_hk: float | None, away_hk: float | None) -> bool:
    """V3 对偶模型只接收两侧都存在的有效港水报价。"""
    return all(value is not None and math.isfinite(float(value)) and float(value) > 0.0
               for value in (home_hk, away_hk))


def _normalize_xi_input(players, explicit_gk=None) -> tuple[list[str], str]:
    """拆开赛程快照的球员 ID 和门将标记，保留原顺序及重复项。"""
    starters: list[str] = []
    gk = str(explicit_gk).strip() if explicit_gk is not None else ""
    if not isinstance(players, (list, tuple, set)):
        return starters, gk
    for player in players:
        is_gk = False
        if isinstance(player, (tuple, list)):
            if len(player) != 2:
                continue
            player, is_gk = player
        pid = str(player).strip() if player is not None else ""
        if pid:
            starters.append(pid)
            if is_gk and not gk:
                gk = pid
    return starters, gk


def _has_confirmed_xi(match: dict[str, Any], *, allow_predicted: bool = False) -> bool:
    """校验首发名单结构完整；默认仅放行官方首发，按需放行 11/11 预测首发。"""
    status = str(match.get("lineup_status") or "").strip().lower()
    source = str(match.get("lineup_source") or "").strip().lower()
    allowed_statuses = {"confirmed", "predicted"} if allow_predicted else {"confirmed"}
    if status and status not in allowed_statuses:
        return False
    blocked_tags = ("formation", "fallback", "回退", "阵型", "历史")
    if not allow_predicted:
        blocked_tags = ("predict", "预测", *blocked_tags)
    if any(tag in source for tag in blocked_tags):
        return False
    for side in ("home", "away"):
        starters, _ = _normalize_xi_input(match.get(f"{side}_xi"), match.get(f"{side}_gk"))
        if len(set(starters)) < 11:
            return False
    return True


def evaluate_match_preflight_gate(
    matches: list[dict[str, Any]],
    *,
    as_of_utc: datetime,
    track: str = "early",
    max_odds_age_hours: float = 36.0,
    min_hk: float = 0.76,
    max_hk: float = 1.50,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按单场检查开球、盘口采集时效、港水范围和阵容轨道要求。"""
    as_of = _utc(as_of_utc)
    passed: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for source in matches:
        match = dict(source)
        reasons: list[str] = []
        kickoff = _utc(match.get("kickoff_utc"))
        if kickoff is None:
            reasons.append("开球时间无效")
        elif kickoff <= as_of:
            reasons.append("已开球或开球时间不晚于 as_of_utc")

        odds_json = match.get("odds_json")
        plines = match.get("plines")
        has_any_odds = (isinstance(odds_json, dict) and bool(odds_json)) or (isinstance(plines, dict) and bool(plines))
        if not has_any_odds:
            reasons.append("缺少赛前盘口")
        else:
            collected = _utc(match.get("odds_collected_at")) if match.get("odds_collected_at") else None
            if collected is None:
                reasons.append("缺少盘口采集时间" if not match.get("odds_collected_at") else "盘口采集时间无效")
            else:
                if collected > as_of:
                    reasons.append("盘口采集时间晚于 as_of_utc")
                if kickoff is not None and collected >= kickoff:
                    reasons.append("盘口采集时间不早于开球")
                if (as_of - collected).total_seconds() > max_odds_age_hours * 3600:
                    reasons.append("盘口快照超过允许时效")
            # 优先对真实 Bet365 odds_json 按欧赔换算港水检查，避免把 plines 的盘口线误当港水过滤。
            if isinstance(odds_json, dict) and odds_json:
                if not _has_valid_odds_json_hk(odds_json, min_hk, max_hk):
                    reasons.append("盘口均无有效港水")
            elif isinstance(plines, dict) and plines:
                # 兼容仅含 plines 的单测结构：value 为 dict 时校验港水，标量盘口线直接保留。
                has_dict_quotes = any(isinstance(v, dict) for v in plines.values())
                if has_dict_quotes:
                    valid_lines = {}
                    for market, lines in plines.items():
                        if isinstance(lines, dict):
                            kept = {}
                            for side, quote in lines.items():
                                hk = _quote_hk(quote)
                                if hk is not None and min_hk <= hk <= max_hk:
                                    kept[side] = quote
                            if kept:
                                valid_lines[market] = kept
                        else:
                            hk = _quote_hk(lines)
                            if hk is not None and min_hk <= hk <= max_hk:
                                valid_lines[market] = lines
                    if not valid_lines:
                        reasons.append("盘口均无有效港水")
                    else:
                        match["plines"] = valid_lines

        has_confirmed_lineup = _has_confirmed_xi(match)
        has_live_lineup = has_confirmed_lineup or _has_confirmed_xi(match, allow_predicted=True)
        if track == "live" and not has_live_lineup:
            match["lineup_fallback"] = "missing_lineup_live_skip"
            reasons.append("临场轨缺少赛前阵容")
        elif track == "live" and not has_confirmed_lineup:
            # 数据源在 T-20 尚未标为官方确认时，放行 11/11 完整预测首发，避免整波漏单。
            match["lineup_fallback"] = "predicted_lineup_live_ok"
            match.setdefault("preflight_risk_notes", []).append("临场轨未获官方确认首发，降级使用 11/11 预测首发")
        elif not has_confirmed_lineup:
            match["lineup_fallback"] = "no_lineup_early_ok"
            match.setdefault("preflight_risk_notes", []).append("缺少赛前阵容快照，早盘轨使用中性阵容回退")
        else:
            match["lineup_fallback"] = "lineup_snapshot"

        if reasons:
            skipped.append({
                "match_id": match.get("match_id"),
                "matchup": match.get("matchup") or f"{match.get('home', '')} vs {match.get('away', '')}",
                "league": match.get("league"),
                "kickoff_bj": match.get("kickoff_bj", ""),
                "skip_reasons": reasons,
            })
        else:
            passed.append(match)
    return passed, skipped


def _infer_season_norm(kickoff_dt: datetime) -> str:
    year = kickoff_dt.year if kickoff_dt.month >= 7 else kickoff_dt.year - 1
    return f"{year}-{str(year + 1)[-2:]}"


def _fmt_option_cn(kind: str, market_cn: str, home: str, away: str, side_tag: str, ln: float) -> str:
    line_str = f"{ln:g}" if kind != "hcap" else (f"+{ln:g}" if ln > 0 else f"{ln:g}")
    if kind == "hcap":
        team = home if side_tag == "home" else away
        return f"{team}{market_cn} {line_str}"
    side_cn = "大" if side_tag == "over" else "小"
    return f"{market_cn}{side_cn} {line_str}"


def _load_tm_absences(cur, feature_version: str, as_of_utc: datetime | None) -> dict[str, list[tuple[str, str, str]]]:
    """V3 优先取决策时点前已抓取的实时伤停；无有效快照时沿用历史表回退。"""
    if feature_version == "v3":
        has_snapshot = cur.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='tm_absences_snapshot'"
        ).fetchone()
        has_history = cur.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='tm_player_absences_history'"
        ).fetchone()
        cutoff = _utc(as_of_utc or datetime.now(timezone.utc))
        if has_snapshot and cutoff:
            cutoff_date = cutoff.date().isoformat()
            snap_cols = {r[1] for r in cur.execute("PRAGMA table_info(tm_absences_snapshot)")}
            has_league_col = "league" in snap_cols
            snapshot_dates = cur.execute(
                "SELECT DISTINCT snapshot_date FROM tm_absences_snapshot "
                "WHERE snapshot_date<=? ORDER BY snapshot_date DESC",
                (cutoff_date,),
            ).fetchall()
            expected_leagues = (
                {
                    str(lg) for (lg,) in cur.execute(
                        "SELECT DISTINCT league FROM tm_absences_snapshot WHERE snapshot_date<=? AND league IS NOT NULL AND league!=''",
                        (cutoff_date,),
                    ).fetchall()
                }
                if has_league_col else set()
            )
            snapshot_date = None
            rows = []
            covered_leagues: set[str] = set()
            for (candidate_date,) in snapshot_dates:
                if has_league_col:
                    candidates = cur.execute(
                        "SELECT tm_player_id, absence_type, until_date, fetched_at, league "
                        "FROM tm_absences_snapshot WHERE snapshot_date=? AND fetched_at IS NOT NULL "
                        "AND tm_player_id IS NOT NULL",
                        (candidate_date,),
                    ).fetchall()
                    valid = [
                        (fetched, tmid, atype, until_date, str(lg or ""))
                        for tmid, atype, until_date, stamp, lg in candidates
                        if (fetched := _utc(stamp)) is not None and fetched <= cutoff
                    ]
                    if not valid:
                        continue
                    if snapshot_date is None:
                        snapshot_date = str(candidate_date)[:10]
                    # 含联赛字段时按联赛各自保留最新有效快照日，避免单日部分联赛抓数失败清空其他联赛。
                    if expected_leagues:
                        new_leagues = set()
                        for fetched, tmid, atype, until_date, lg in valid:
                            if lg and lg in covered_leagues:
                                continue
                            rows.append((fetched, tmid, atype, until_date))
                            if lg:
                                new_leagues.add(lg)
                        covered_leagues.update(new_leagues)
                        if covered_leagues >= expected_leagues:
                            break
                    else:
                        rows = [(fetched, tmid, atype, until_date) for fetched, tmid, atype, until_date, _ in valid]
                        break
                else:
                    candidates = cur.execute(
                        "SELECT tm_player_id, absence_type, until_date, fetched_at "
                        "FROM tm_absences_snapshot WHERE snapshot_date=? AND fetched_at IS NOT NULL "
                        "AND tm_player_id IS NOT NULL",
                        (candidate_date,),
                    ).fetchall()
                    rows = [(fetched, tmid, atype, until_date)
                            for tmid, atype, until_date, stamp in candidates
                            if (fetched := _utc(stamp)) is not None and fetched <= cutoff]
                    if rows:
                        snapshot_date = str(candidate_date)[:10]
                        break
            # 快照过期只提示运维；不改变已有的快照选取、历史回退或返回值口径。
            if snapshot_date:
                snapshot_age_days = (cutoff.date() - date.fromisoformat(snapshot_date)).days
                if snapshot_age_days > 7:
                    warnings.warn(
                        f"Transfermarkt 伤停快照已过期 {snapshot_age_days} 天（快照日期 {snapshot_date}）",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            if rows:
                # 同日不同球队可以分时抓取；按球员与伤停类型保留截止时点前最新记录。
                selected: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
                latest_by_type = {}
                for fetched, tmid, atype, until_date in sorted(rows, key=lambda row: row[0], reverse=True):
                    key = (str(tmid), str(atype or "").lower())
                    latest_by_type.setdefault(key, (tmid, atype, until_date))

                player_ids = sorted({str(tmid) for tmid, _, _ in latest_by_type.values()})
                history_rows = {}
                history_by_player = {}
                earliest_dates = {}
                if has_history:
                    for offset in range(0, len(player_ids), 800):
                        batch = player_ids[offset:offset + 800]
                        marks = ",".join("?" for _ in batch)
                        for tmid, atype, from_date, until_date in cur.execute(
                            "SELECT tm_player_id, absence_type, from_date, until_date "
                            f"FROM tm_player_absences_history WHERE tm_player_id IN ({marks}) "
                            "AND from_date IS NOT NULL AND from_date<=? "
                            "AND (until_date IS NULL OR until_date='' OR until_date>=?) "
                            "ORDER BY from_date DESC",
                            (*batch, snapshot_date, snapshot_date),
                        ):
                            key = (str(tmid), str(atype or "").lower())
                            history_rows.setdefault(key, str(from_date)[:10])
                            history_by_player.setdefault(str(tmid), str(from_date)[:10])
                # 历史缺席起点不可用时，保留原有最早快照日期回退口径。
                for offset in range(0, len(player_ids), 800):
                    batch = player_ids[offset:offset + 800]
                    marks = ",".join("?" for _ in batch)
                    for tmid, earliest in cur.execute(
                        "SELECT tm_player_id, MIN(snapshot_date) FROM tm_absences_snapshot "
                        f"WHERE tm_player_id IN ({marks}) AND snapshot_date<=? GROUP BY tm_player_id",
                        (*batch, snapshot_date),
                    ):
                        earliest_dates[str(tmid)] = earliest
                for tmid, atype, until_date in latest_by_type.values():
                    tmid_s = str(tmid)
                    start = (history_rows.get((tmid_s, str(atype or "").lower())) or history_by_player.get(tmid_s)
                             or earliest_dates.get(tmid_s) or snapshot_date)
                    category = "susp" if (atype or "").lower() == "suspension" else "inj"
                    selected[tmid_s].append((str(start)[:10], str(until_date or "")[:10], category))
                return selected

    # V2 保持全量历史口径；V3 仅在没有决策时点有效快照时回退到历史表，并按截止日期防未来伤停泄露。
    history: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    if cur.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='tm_player_absences_history'").fetchone():
        cutoff_date = cutoff.date().isoformat() if (feature_version == "v3" and cutoff is not None) else None
        if cutoff_date:
            hist_rows = cur.execute(
                "SELECT tm_player_id, absence_type, from_date, until_date FROM tm_player_absences_history "
                "WHERE from_date IS NOT NULL AND from_date <= ?",
                (cutoff_date,),
            ).fetchall()
        else:
            hist_rows = cur.execute(
                "SELECT tm_player_id, absence_type, from_date, until_date FROM tm_player_absences_history "
                "WHERE from_date IS NOT NULL"
            ).fetchall()
        for tmid, atype, from_date, until_date in hist_rows:
            if tmid:
                category = "susp" if (atype or "").lower() == "suspension" else "inj"
                history[str(tmid)].append((str(from_date)[:10], str(until_date or "")[:10], category))
    return history

def _restore_and_flush_state(ckpt_state: dict[str, Any], target_min_ko_iso: str) -> dict[str, Any]:
    """在内存副本中恢复 V2 滚动状态，并将早于目标赛前 150 分钟的尾部完赛事件安全刷入。"""
    history_state = ckpt_state.get("history_buffer")
    if history_state is not None:
        # 已冲刷的滚动状态无法倒带。水位等于截止时间时允许恢复，兼容缺少水位的旧检查点。
        watermark = pd.to_datetime(history_state.get("watermark"), utc=True, errors="coerce")
        cutoff = pd.to_datetime(target_min_ko_iso, utc=True, errors="coerce")
        if pd.notna(watermark) and pd.notna(cutoff) and watermark > cutoff:
            raise ValueError(f"checkpoint 历史水位 watermark {watermark.isoformat()} 晚于目标截止时点 "
                             f"{cutoff.isoformat()}，无法安全回放")

    team_played_ssn: dict[tuple[str, str, str], int] = defaultdict(int, ckpt_state.get("team_played_ssn", {}))
    mkt_hist_ssn: dict[tuple[str, str, str, str], list] = defaultdict(list)
    for k, v in ckpt_state.get("mkt_hist_ssn", {}).items():
        mkt_hist_ssn[k] = list(v)
    ev11_hist_ssn: dict[tuple[str, str, str], deque] = defaultdict(lambda: deque(maxlen=15))
    for k, v in ckpt_state.get("ev11_hist_ssn", {}).items():
        ev11_hist_ssn[k] = deque(v, maxlen=15)
    h1_ratio_state = defaultdict(lambda: [0.0, 0.0], ckpt_state.get("h1_ratio_state", {}))
    team_concede_ssn: dict[tuple[str, str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for k, v in ckpt_state.get("team_concede_ssn", {}).items():
        for km, vl in v.items():
            team_concede_ssn[k][km] = list(vl)
    pitch_hist_ssn: dict[tuple[str, str, str], deque] = defaultdict(lambda: deque(maxlen=15))
    for k, v in ckpt_state.get("pitch_hist_ssn", {}).items():
        pitch_hist_ssn[k] = deque(v, maxlen=15)
    team_prev_ssn_style = copy.deepcopy(ckpt_state.get("team_prev_ssn_style", {}))
    team_prev_ssn_unit = dict(ckpt_state.get("team_prev_ssn_unit", {}))
    team_recent_xi: dict[tuple[str, str], deque] = defaultdict(lambda: deque(maxlen=5))
    for k, v in ckpt_state.get("team_recent_xi", {}).items():
        team_recent_xi[k] = deque(v, maxlen=5)
    team_season_xi_counts: dict[tuple[str, str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for k, v in ckpt_state.get("team_season_xi_counts", {}).items():
        team_season_xi_counts[k].update(v)
    team_prev_core_xi = copy.deepcopy(ckpt_state.get("team_prev_core_xi", {}))
    team_last_gk = dict(ckpt_state.get("team_last_gk", {}))
    team_last_form = dict(ckpt_state.get("team_last_form", {}))
    player_hist_stats: dict[str, deque] = defaultdict(lambda: deque(maxlen=10))
    for k, v in ckpt_state.get("player_hist_stats", {}).items():
        player_hist_stats[k] = deque(v, maxlen=10)
    team_last_coach_end_prev = dict(ckpt_state.get("team_last_coach_end_prev", {}))
    coach_games_cnt: dict[tuple[str, str, str], int] = defaultdict(int, ckpt_state.get("coach_games_cnt", {}))
    ref_mkt_hist: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for k, v in ckpt_state.get("ref_mkt_hist", {}).items():
        ref_mkt_hist[k] = list(v)

    # 只刷入满足 kickoff + 150min <= target_min_ko_iso 的完赛缓冲事件，严格零泄露。
    if history_state is not None:
        buf = HistoryEventBuffer()
        buf.restore_state(history_state)
        for event in buf.drain_ready(target_min_ko_iso, force=False):
            u = event["payload"]
            lg, ssn, ht, at = u["league"], u["season_norm"], u["norm_home"], u["norm_away"]
            team_played_ssn[(lg, ssn, ht)] += 1
            team_played_ssn[(lg, ssn, at)] += 1
            for side, opp_t, tname in (("home", at, ht), ("away", ht, at)):
                s_c = "h" if side == "home" else "a"
                o_c = "a" if side == "home" else "h"
                if u["ev11"]["has_ev11"] > 0.5:
                    ev11_hist_ssn[(lg, ssn, tname)].append((
                        u["ev11"][f"{s_c}_g90"], u["ev11"][f"{s_c}_c90"],
                        u["ev11"][f"{s_c}_k90"], u["ev11"][f"{s_c}_late_cor"],
                        u["h1_ratios"][f"{s_c}_g"], u["h1_ratios"][f"{s_c}_c"],
                        opp_t,
                    ))
                for cat in ("goal", "corner", "card"):
                    half_v = u.get("half_act", {}).get(f"{s_c}_{ {'goal':'g','corner':'c','card':'k'}[cat] }")
                    full_v = u["raw_act"].get(f"{s_c}_{ {'goal':'g','corner':'c','card':'k'}[cat] }")
                    if half_v is not None and full_v is not None and not pd.isna(half_v) and not pd.isna(full_v) and 0 <= half_v <= full_v:
                        totals = h1_ratio_state[(lg, ssn, tname, cat)]
                        totals[0] += float(half_v)
                        totals[1] += float(full_v)
                for k_m, v_c in (("goal", u["raw_act"][f"{o_c}_g"]), ("corner", u["raw_act"][f"{o_c}_c"]), ("card", u["raw_act"][f"{o_c}_k"])):
                    if v_c is not None:
                        team_concede_ssn[(lg, ssn, tname)][k_m].append(float(v_c))
                if u["pitch_ex"] is not None:
                    ft_v = u["pitch_ex"][0 if side == "home" else 1]
                    bx_v = u["pitch_ex"][2 if side == "home" else 3]
                    pitch_hist_ssn[(lg, ssn, tname)].append((ft_v, bx_v))
                if u["coach_ids"][side]:
                    coach_id = u["coach_ids"][side]
                    coach_games_cnt[(lg, tname, coach_id)] += 1
                    team_last_coach_end_prev[(lg, tname)] = coach_id
                xi_info = u["xi"].get(side)
                if xi_info:
                    st_set = set(xi_info["starters"])
                    team_recent_xi[(lg, tname)].append(st_set)
                    p_stats = xi_info.get("p_stats") or {}
                    for eid in st_set:
                        # 每场对同一球员只计一次首发，和离线冲刷口径一致。
                        team_season_xi_counts[(lg, ssn, tname)][eid] += 1
                        if eid in p_stats:
                            player_hist_stats[eid].append(p_stats[eid])
                    if xi_info.get("gk"):
                        team_last_gk[(lg, tname)] = xi_info["gk"]
                    if xi_info.get("formation"):
                        team_last_form[(lg, tname)] = xi_info["formation"]
            for (t_key, m_key), tup in u["mkt_updates"]:
                mkt_hist_ssn[(lg, ssn, t_key, m_key)].append(tup)
            for rk_m, rv_u in u.get("ref_mkt_updates", []):
                ref_mkt_hist[rk_m].append(rv_u)

    return {
        "team_played_ssn": team_played_ssn,
        "mkt_hist_ssn": mkt_hist_ssn,
        "ev11_hist_ssn": ev11_hist_ssn,
        "h1_ratio_state": h1_ratio_state,
        "team_concede_ssn": team_concede_ssn,
        "pitch_hist_ssn": pitch_hist_ssn,
        "team_prev_ssn_style": team_prev_ssn_style,
        "team_prev_ssn_unit": team_prev_ssn_unit,
        "team_recent_xi": team_recent_xi,
        "team_season_xi_counts": team_season_xi_counts,
        "team_prev_core_xi": team_prev_core_xi,
        "team_last_gk": team_last_gk,
        "team_last_form": team_last_form,
        "player_hist_stats": player_hist_stats,
        "team_last_coach_end_prev": team_last_coach_end_prev,
        "coach_games_cnt": coach_games_cnt,
        "ref_mkt_hist": ref_mkt_hist,
    }


def _context_code_fingerprint() -> str:
    digest = hashlib.sha256()
    for path in (
        Path(__file__).with_name("context_align.py"),
        Path(__file__).with_name("multi_season_state.py"),
        Path(__file__).with_name("v3_common.py"),
        Path(__file__),
    ):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _context_db_fingerprint(conn, *, include_payload_len: bool = True) -> dict[str, tuple]:
    """表摘要用于快速排除不同代际；同长度修订由主库/WAL 及完整前缀校验兜底。"""
    result = {}
    fixture_weights = {
        "home_goals": 31, "away_goals": 131, "home_corners": 257, "away_corners": 521,
        "home_yellows": 1031, "away_yellows": 2053, "home_reds": 4099, "away_reds": 8209,
    }
    for table in ("fixtures", "context_raw", "source_raw", "pitch_raw", "fixture_events"):
        columns = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        if not columns:
            result[table] = ("missing",)
            continue
        latest = next((key for key in ("updated_at", "fetched_at", "collected_at", "created_at") if key in columns), None)
        fields = ["COUNT(*)", "MAX(rowid)", f"MAX({latest})" if latest else "NULL"]
        where = ""
        if table == "fixtures":
            if "kickoff_utc" in columns:
                fields.append("MAX(kickoff_utc)")
            if "status" in columns:
                where = "WHERE status IN ('finished','complete','completed','FT','完赛')"
            # 主客不同权重；交换主客比分必须改变摘要。按 rowid 分桶限制 SQLite 整数总和。
            terms = [f"COALESCE({key},0)*{weight}" for key, weight in fixture_weights.items() if key in columns]
            if terms:
                fields.append(f"SUM((rowid % 65521 + 1) * ({'+'.join(terms)}))")
        if include_payload_len:
            for key in ("raw_json", "payload", "events_json"):
                if key in columns:
                    fields.append(f"SUM(COALESCE(LENGTH({key}),0))")
        result[table] = tuple(conn.execute(f"SELECT {', '.join(fields)} FROM {table} {where}").fetchone())
    return result


def _finished_prefix_signature(conn, spine: pd.DataFrame) -> str:
    """用比赛结果轻字段与原始表 SQLite 聚合摘要快速验证历史前缀。"""
    digest = hashlib.sha256()
    fid_values = [str(int(v)) for v in spine.get("fixture_id", ())]
    pitch_ids = sorted({str(v) for v in spine.get("pitch_id", ()) if pd.notna(v) and str(v)})
    espn_ids = sorted({str(v) for v in spine.get("espn_event_id", ()) if pd.notna(v) and str(v)})
    if fid_values and conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='fixtures'").fetchone():
        columns = {r[1] for r in conn.execute("PRAGMA table_info(fixtures)")}
        light_cols = (
            "fixture_id", "status", "home_goals", "away_goals", "home_corners", "away_corners",
            "home_yellows", "away_yellows", "home_reds", "away_reds",
        )
        selected = [f'"{name}"' if name in columns else f'NULL AS "{name}"' for name in light_cols]
        selected.extend([f'"raw_json"' if "raw_json" in columns else "NULL AS raw_json"])
        for start in range(0, len(fid_values), 800):
            batch = fid_values[start:start + 800]
            marks = ",".join("?" for _ in batch)
            sql = f"SELECT {', '.join(selected)} FROM fixtures WHERE fixture_id IN ({marks}) ORDER BY fixture_id"
            for row in conn.execute(sql, batch):
                digest.update(repr(tuple(row)).encode("utf-8", "replace"))
    for ids, table, key, value, qualifiers, where in (
        (pitch_ids + espn_ids, "context_raw", "match_id", "payload", ("source", "kind"), "1=1"),
        (fid_values, "source_raw", "source_id", "payload", ("source",), "source='5Dollar'"),
        (pitch_ids, "pitch_raw", "pitch_id", "payload", ("kind",), "1=1"),
        (fid_values, "fixture_events", "fixture_id", "events_json", (), "1=1"),
    ):
        columns = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")} if ids else set()
        if not {key, value}.issubset(columns):
            continue
        selected = ", ".join(("rowid", key, *(name for name in qualifiers if name in columns), value))
        for batch in _id_batches(sorted(set(ids))):
            marks = ",".join("?" for _ in batch)
            for row in conn.execute(
                f"SELECT {selected} FROM {table} WHERE {where} AND {key} IN ({marks}) ORDER BY rowid", batch,
            ):
                digest.update(repr(tuple(row)).encode("utf-8", "replace"))
    return digest.hexdigest()


def _save_context_cache(path: Path, cache: dict) -> None:
    tmp_path = path.with_name(path.name + ".tmp")
    joblib.dump(cache, tmp_path)
    os.replace(tmp_path, path)


def _try_fast_context_hit(db_path: Path | str, ckpt_file: Path, decision_cutoff: datetime):
    """毫秒级快路径：历史完赛表指纹与决策切点匹配时，直接复用磁盘中的 finished_spine + ref/multi_state。"""
    cache_path = ckpt_file.with_name("v2_prematch_context_state.joblib")
    if not cache_path.is_file():
        return None
    try:
        cached = joblib.load(cache_path)
    except Exception:
        return None
    if (not isinstance(cached, dict) or cached.get("schema_ver") != 2
            or cached.get("code_sha256") != _context_code_fingerprint()):
        return None
    cached_spine = cached.get("finished_spine")
    if not isinstance(cached_spine, pd.DataFrame):
        return None
    db_path = Path(db_path)
    db_stat = _db_stat_fingerprint(db_path.resolve())
    db_size = db_stat[0][1] if db_stat else 0
    is_small_db = db_size < 10 * 1024 * 1024
    # 小库严格要求文件代际不变；生产大库允许在写赛前赔率/阵容表后改核对 5 张历史表轻量指纹 tables_fp，
    # 避免每次 sync_presnap 写赔率表导致热缓存 100% 穿透并白扫 800MB 原始 JSON。
    if is_small_db and cached.get("db_file_stat") != db_stat:
        return None
    with closing(open_readonly_db(db_path)) as conn:
        if is_small_db:
            if cached.get("db_tables_fp") != _context_db_fingerprint(conn, include_payload_len=True):
                return None
        elif cached.get("db_file_stat") != db_stat:
            if cached.get("db_tables_fp") != _context_db_fingerprint(conn, include_payload_len=False):
                return None
        # 确认没有位于 (cached_max_ko, decision_cutoff - 150m] 之间新成熟的历史完赛场次（先宽窗再按 UTC 精确比较，防 Z/+00:00 字典序漏检）。
        cutoff_ko_dt = decision_cutoff - pd.Timedelta(minutes=150)
        cutoff_ko = cutoff_ko_dt.isoformat()
        cached_ko_limit = cached.get("cutoff_ko_iso")
        cached_ko_dt = _utc(cached_ko_limit) if cached_ko_limit else None
        if cached_ko_dt is None or cached_ko_dt != cutoff_ko_dt:
            exists_fix = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='fixtures'").fetchone()
            if exists_fix:
                cols = {r[1] for r in conn.execute("PRAGMA table_info(fixtures)")}
                if {"status", "kickoff_utc"}.issubset(cols):
                    if cached_ko_dt is None:
                        return None
                    lo_dt, hi_dt = sorted([cached_ko_dt, cutoff_ko_dt])
                    lo_day = (lo_dt - pd.Timedelta(days=1)).date().isoformat()
                    hi_day = (hi_dt + pd.Timedelta(days=2)).date().isoformat()
                    candidates = conn.execute(
                        "SELECT kickoff_utc FROM fixtures WHERE status IN ('finished','complete','completed','FT','完赛') "
                        "AND kickoff_utc >= ? AND kickoff_utc <= ?",
                        (lo_day, hi_day),
                    ).fetchall()
                    if any((dt := _utc(k)) is not None and lo_dt < dt <= hi_dt for (k,) in candidates):
                        return None
        # 对小库（如单测临时库 < 10MB）额外校验完整前缀签名，保障同长度原地修订 100% 失效。
        if is_small_db:
            if cached.get("prefix_signature") != _finished_prefix_signature(conn, cached_spine):
                return None
    if db_stat != _db_stat_fingerprint(db_path.resolve()):
        return None
    return cached_spine.copy(), cached["ref_state"], cached["multi_state"]


def _load_context_states(finished_spine: pd.DataFrame, db_path: Path | str, ckpt_file: Path,
                         decision_cutoff: datetime | None = None):
    """仅在启用旁车缓存时读写；签名失配则安全全量重建，并缓存 finished_spine 供后续波次秒读。"""
    cache_path = ckpt_file.with_name("v2_prematch_context_state.joblib")
    code_fp = _context_code_fingerprint()
    db_path = Path(db_path)
    db_stat = _db_stat_fingerprint(db_path.resolve())
    db_size = db_stat[0][1] if db_stat else 0
    is_small_db = db_size < 10 * 1024 * 1024
    with closing(open_readonly_db(db_path)) as conn:
        tables_fp = _context_db_fingerprint(conn, include_payload_len=is_small_db)
        current_fids = [int(v) for v in finished_spine["fixture_id"].tolist()]
        # 大库仅在非精确命中或小库模式下计算重量级逐行 JSON 签名。
        cached = None
        if cache_path.is_file():
            try:
                cached = joblib.load(cache_path)
            except Exception:
                pass
        exact = False
        ref_state = multi_state = None
        prefix_fp = None
        if cached and cached.get("schema_ver") == 2 and cached.get("code_sha256") == code_fp:
            old_fids = cached.get("finished_fids", [])
            cached_spine = cached.get("finished_spine")
            same_prefix = (
                isinstance(cached_spine, pd.DataFrame)
                and current_fids[:len(old_fids)] == old_fids
                and cached_spine.reset_index(drop=True).equals(finished_spine.iloc[:len(old_fids)].reset_index(drop=True))
            )
            if same_prefix:
                if not is_small_db:
                    # 生产大库：finished_spine 前缀已逐列比对完赛比分/角牌/ID，直接放行增量或复用，
                    # 彻底跳过 800MB 全表 JSON 签名扫描（每日 04:00 夜间会全量重建对账）。
                    prefix_ok = True
                elif cached.get("db_file_stat") == db_stat:
                    prefix_ok = True
                else:
                    old_prefix_fp = _finished_prefix_signature(conn, finished_spine.iloc[:len(old_fids)])
                    prefix_ok = cached.get("prefix_signature") == old_prefix_fp
                if prefix_ok and len(old_fids) == len(current_fids):
                    exact = (cached.get("db_file_stat") == db_stat) if is_small_db else (cached.get("db_tables_fp") == tables_fp)
                    prefix_fp = cached.get("prefix_signature")
                    ref_state, multi_state = cached["ref_state"], cached["multi_state"]
                elif prefix_ok:
                    delta = finished_spine.iloc[len(old_fids):].reset_index(drop=True)
                    _, ref_state = compute_match_referee_features(
                        delta, db_path=db_path, init_state=cached["ref_state"], return_state=True
                    )
                    _, multi_state = build_multi_season_state(
                        delta, db_path=db_path, init_state=cached["multi_state"], return_state=True
                    )
        if ref_state is None or multi_state is None:
            _, ref_state = compute_match_referee_features(finished_spine, db_path=db_path, return_state=True)
            _, multi_state = build_multi_season_state(finished_spine, db_path=db_path, return_state=True)
        if not exact:
            if prefix_fp is None:
                # 仅小库（<10MB，如单测合成库）计算全量 JSON 前缀签名；生产大库由 tables_fp + 04:00 全量重建保障。
                prefix_fp = _finished_prefix_signature(conn, finished_spine) if is_small_db else ""
            if db_stat != _db_stat_fingerprint(db_path.resolve()):
                raise RuntimeError("读取历史期间 SQLite 数据代际发生变化，请重试")
            cutoff_ko_iso = (decision_cutoff - pd.Timedelta(minutes=150)).isoformat() if decision_cutoff is not None else None
            _save_context_cache(cache_path, {
                "schema_ver": 2, "code_sha256": code_fp, "db_tables_fp": tables_fp,
                "db_file_stat": db_stat,
                "finished_fids": current_fids, "finished_spine": finished_spine,
                "cutoff_ko_iso": cutoff_ko_iso,
                "max_kickoff_utc": max((str(v) for v in finished_spine["kickoff_utc"]), default=None),
                "prefix_signature": prefix_fp, "ref_state": ref_state, "multi_state": multi_state,
            })
    return ref_state, multi_state


def _build_finished_spine(db_path: Path | str, decision_cutoff: datetime) -> pd.DataFrame:
    """构建截至 decision_cutoff 已成熟的五大联赛完赛脊柱（在线推理与夜间预热唯一共用）。"""
    finished_spine = build_match_spine(db_path=db_path, leagues=BIG5_LEAGUES)
    finished_spine = finished_spine[finished_spine["status"] == "finished"].sort_values(
        ["kickoff_utc", "fixture_id"], kind="stable"
    ).reset_index(drop=True)
    # 每个有效时间都须已成熟。向量化保留原来的 UTC、缺值与 150 分钟边界。
    kickoff = pd.to_datetime(finished_spine["kickoff_utc"], utc=True, errors="coerce", format="mixed")
    ready = kickoff + pd.Timedelta(minutes=150) <= decision_cutoff
    for col in ("actual_end_at", "available_at"):
        if col in finished_spine:
            stamp = pd.to_datetime(finished_spine[col], utc=True, errors="coerce", format="mixed")
            ready &= stamp.isna() | stamp.le(decision_cutoff)
    finished_spine = finished_spine.loc[ready].reset_index(drop=True)
    finished_spine["season_norm"] = finished_spine["season"].map(normalize_season)
    return finished_spine


def refresh_context_state_cache(
    db_path: Path | str,
    ckpt_path: Path | str,
    *,
    as_of_utc: datetime | None = None,
) -> Path:
    """每日 04:00 低峰全量对账并预热上下文缓存，保障日间 18:55 早盘与各波临场秒级热命中。"""
    db_p = Path(db_path)
    ckpt_p = Path(ckpt_path)
    cache_path = ckpt_p.with_name("v2_prematch_context_state.joblib")
    cache_path.unlink(missing_ok=True)
    cutoff = _utc(as_of_utc) if as_of_utc is not None else datetime.now(timezone.utc)
    finished_spine = _build_finished_spine(db_p, cutoff)
    _load_context_states(finished_spine, db_p, ckpt_p, decision_cutoff=cutoff)
    return cache_path


def _load_schedule_window(
    cur,
    target_teams: set[str],
    min_ko_dt,
    max_ko_dt,
    target_cn_names: set[str] | None = None,
):
    schedule: dict[str, list[tuple[datetime, str]]] = defaultdict(list)
    # 放宽回看窗口至 45 天以覆盖冬歇期/国际比赛日，并与离线 build_big5_v2.py 对齐排除取消/延期场次。
    start = (min_ko_dt - pd.Timedelta(days=45)).isoformat()
    end = (max_ko_dt + pd.Timedelta(days=10)).isoformat()
    seen_events: set[tuple[str, datetime]] = set()
    league_ids = set(FIVEDOLLAR_LEAGUES.values())
    cn_targets = target_cn_names or set()

    def _collect(rows, is_league_fn) -> None:
        for lg_val, kutc, hname, aname in rows:
            dt_obj = _parse_iso_dt(kutc)
            if dt_obj is None:
                continue
            tag = "league" if is_league_fn(lg_val) else "cup"
            for name in (hname, aname):
                if not name:
                    continue
                canonical = translate_name(name) or name
                name_lk = loose_key(name)
                if (name_lk and name_lk in target_teams) or (canonical in cn_targets) or (name in cn_targets):
                    if (canonical, dt_obj) in seen_events:
                        continue
                    seen_events.add((canonical, dt_obj))
                    schedule[name].append((dt_obj, tag))
                    if canonical != name:
                        schedule[canonical].append((dt_obj, tag))

    _collect(
        cur.execute(
            "SELECT league_id, kickoff_utc, home_team, away_team FROM fixtures "
            "WHERE kickoff_utc >= ? AND kickoff_utc <= ? "
            "AND lower(COALESCE(status,'')) NOT IN ('canceled','cancelled','postponed','abandoned')",
            (start, end),
        ),
        lambda lg_id: int(lg_id) in league_ids,
    )
    # 合并尚未转入 fixtures 的近期赛程（upcoming_fixtures），避免赛程密度特征漏算。
    if cur.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='upcoming_fixtures'").fetchone():
        _collect(
            cur.execute(
                "SELECT league, kickoff_utc, home_team, away_team FROM upcoming_fixtures WHERE kickoff_utc >= ? AND kickoff_utc <= ?",
                (start, end),
            ),
            lambda lg_name: str(lg_name) in FIVEDOLLAR_LEAGUES,
        )
    for rows in schedule.values():
        rows.sort(key=lambda item: item[0])
    return schedule


def _load_checkpoint(path: Path | str) -> dict[str, Any]:
    """读取标准 pickle 检查点，并兼容 joblib 压缩格式（统一委托 build_big5_v2）。"""
    return load_checkpoint_dict(path)


def _load_fifa_windows(
    target_teams: set[str], target_cn_names: set[str], csv_path: Path | str = FIFA_CSV, *, calendar=None,
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """按中文队名与规范化赛季加载目标球队 FIFA 窗口，保持与训练端的键一致。"""
    fifa_by_team_ssn: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    path = Path(csv_path)
    if not path.is_file():
        return fifa_by_team_ssn
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            end_dt = _parse_iso_dt(row.get("窗口结束日期"))
            team_raw = str(row.get("球队") or "").strip()
            if end_dt is None or not team_raw:
                continue
            if calendar is not None:
                calendar[normalize_season(row.get("赛季"))].add(end_dt)
            team_lk = loose_key(team_raw)
            translated_team = str(translate_name(team_raw) or team_raw).strip()
            # 纯中文名的 loose_key 会变成空串；空键不能当成匹配项。
            is_target = (
                team_raw in target_cn_names
                or translated_team in target_cn_names
                or bool(team_lk and team_lk in target_teams)
            )
            if not is_target:
                continue
            # 训练底表以标准中文队名建键；兼容可翻译的英文输入时也归一到同一中文键。
            team_key = team_raw if team_raw in target_cn_names else translated_team
            fifa_by_team_ssn[(team_key, normalize_season(row.get("赛季")))].append(fifa_window_row(row, end_dt))
    return fifa_by_team_ssn


def _fifa_window_features(
    fifa_by_team_ssn: Mapping[tuple[str, str], list[dict[str, Any]]],
    team_name: str,
    season: str,
    kickoff_dt: datetime,
    decision_cutoff_utc=None, *, season_window_ends=(),
) -> tuple[float, float, float, float]:
    """保留旧入口；显式传入截点时才启用成熟性拒收。"""
    return fifa_window_features(fifa_by_team_ssn.get((team_name, season), ()), kickoff_dt, decision_cutoff_utc,
                                season_window_ends=season_window_ends)


def build_v2_prematch_rows(
    matches: list[dict[str, Any]],
    *,
    db_path: Path | str = DB,
    ckpt_path: Path | str | None = None,
    as_of_utc: datetime | None = None,
    track: str = "early",
    feature_version: str = "v2",
    use_context_cache: bool = True,
    kappa_profile: Mapping[str, float] | str | None = None,
    include_event_edges: bool = True,
    addon_features: bool = False,
    strict_early_1900: bool = False,
    frozen_f14_bytes: bytes | None = None,
    s_tier_dtype: str = "float32",
    strict_v4_quotes: bool = False,
    feature_missing_contract=None,
) -> pd.DataFrame:
    """基于滚动状态和赛前快照构表；显式 profile 会贯穿所有等效线与派生线计算。"""
    native_live = feature_missing_contract is not None and track == "live"
    if feature_missing_contract is not None:
        from model.features.v4_missing_contract import require_generation
        require_generation(feature_missing_contract)
        if native_live and len({str(m["match_id"]) for m in matches}) != len(matches):
            raise ValueError("duplicate native lineup match_id in one batch")
    if s_tier_dtype not in ("float32", "float64"):
        raise ValueError("s_tier_dtype must be float32 or float64")
    if frozen_f14_bytes is not None and (not include_event_edges or strict_early_1900):
        raise ValueError("frozen F14 requires active S-tier projection; zero fallback forbidden")
    if not matches:
        return pd.DataFrame()
    if frozen_f14_bytes is not None and (as_of_utc is None or pd.isna(pd.Timestamp(as_of_utc))
                                         or pd.Timestamp(as_of_utc).tzinfo is None):
        raise ValueError("explicit timezone-aware as-of required for frozen F14")
    if feature_version not in {"v2", "v3"}:
        raise ValueError("feature_version 仅支持 'v2' 或 'v3'")
    if kappa_profile is None:
        kappas = DEFAULT_WATER_KAPPAS
    elif isinstance(kappa_profile, str):
        profiles = {"default": DEFAULT_WATER_KAPPAS, "v31": V31_WATER_KAPPAS, "poisson": {}}
        if kappa_profile not in profiles:
            raise ValueError(f"在线盘口 profile 未知: {kappa_profile}")
        kappas = profiles[kappa_profile]
    else:
        kappas = {str(key): float(value) for key, value in kappa_profile.items()}
    ckpt_file = Path(ckpt_path) if ckpt_path is not None else (DEFAULT_CKPT_DIR / f"big5_{feature_version}_dataset_state.joblib")
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"找不到 V2 滚动状态检查点：{ckpt_file}，请先运行 build_big5_v2.py 构建底表。")

    if strict_early_1900 and (track != "early" or as_of_utc is None):
        raise ValueError("严格 Early 模式要求显式提供 Early 决策截点")
    if strict_early_1900:
        decision = _strict_utc(as_of_utc)
        for match in matches:
            ko = _strict_utc(match["kickoff_utc"])
            sale_start = (ko - pd.Timedelta(hours=4)).floor("D") + pd.Timedelta(hours=4)
            planned = sale_start + pd.Timedelta(hours=7)
            if not sale_start <= decision <= planned <= ko:
                raise ValueError("严格 Early 仅允许同一销售日已知、未过 19:00 的赛前截点")
    if strict_early_1900 and not FIFA_CSV.is_file():
        raise FileNotFoundError(FIFA_CSV)
    raw_ckpt = _load_checkpoint(ckpt_file)
    if bool(raw_ckpt.get("strict_early_1900", False)) != strict_early_1900:
        raise ValueError("Early 43F 严格教练/历史合同与滚动检查点不匹配")
    min_ko_dt = min(_utc(m.get("kickoff_utc")) for m in matches if _utc(m.get("kickoff_utc")) is not None)
    decision_cutoff = min(_utc(as_of_utc) or min_ko_dt, min_ko_dt)
    state = _restore_and_flush_state(raw_ckpt, decision_cutoff.isoformat())

    # 1. 加载完赛脊柱（启用缓存时先尝试毫秒级快路径直接复用 finished_spine + ref/multi_state）。
    fast_hit = _try_fast_context_hit(db_path, ckpt_file, decision_cutoff) if use_context_cache else None
    ref_state = multi_state = None
    if fast_hit is not None:
        finished_spine, ref_state, multi_state = fast_hit
    else:
        finished_spine = _build_finished_spine(db_path, decision_cutoff)
    first_dt = _parse_iso_dt(str(finished_spine["kickoff_utc"].iloc[0])) if not finished_spine.empty else min_ko_dt
    season_start_dt = {
        ssn: _parse_iso_dt(str(g["kickoff_utc"].iloc[0]))
        for ssn, g in finished_spine.groupby("season_norm")
    }

    upcoming_records = []
    synthetic_fid_map: dict[str, int] = {}
    next_synth_id = 9_900_000_000
    for m in matches:
        fid_str = str(m.get("fixture_id") or "").strip()
        if fid_str.isdigit():
            fid_int = int(fid_str)
        else:
            fid_int = next_synth_id
            next_synth_id += 1
        synthetic_fid_map[str(m["match_id"])] = fid_int
        k_dt = _utc(m.get("kickoff_utc")) or min_ko_dt
        ssn_norm = _infer_season_norm(k_dt)
        lg = str(m["league"])
        ht = translate_name(str(m["home"]), league=lg) or str(m["home"])
        at = translate_name(str(m["away"]), league=lg) or str(m["away"])
        upcoming_records.append({
            "fixture_id": fid_int,
            "league_id": FIVEDOLLAR_LEAGUES.get(lg, 0),
            "league": lg,
            "season": ssn_norm,
            "season_norm": ssn_norm,
            "kickoff_utc": str(m["kickoff_utc"]),
            "decision_as_of_utc": decision_cutoff.isoformat(),
            "kickoff_date": str(m["kickoff_utc"])[:10],
            "status": "scheduled",
            "home_team": str(m["home"]),
            "away_team": str(m["away"]),
            "norm_home": ht,
            "norm_away": at,
            "home_goals": np.nan,
            "away_goals": np.nan,
            "home_corners": np.nan,
            "away_corners": np.nan,
            "home_yellows": np.nan,
            "away_yellows": np.nan,
            "home_reds": np.nan,
            "away_reds": np.nan,
            "referee": m.get("referee") or m.get("ref_name") or None,
            "pitch_id": None,
            "espn_event_id": None,
            "has_pitch_stats": False,
            "has_pitch_adv": False,
        })
    upcoming_spine = pd.DataFrame(upcoming_records)
    # 避免待预测场次 ID 与历史表撞车（若历史表已完赛则不重复拼入）
    existing_fids = set(finished_spine["fixture_id"].astype("int64").tolist())
    combined_spine = pd.concat(
        [finished_spine, upcoming_spine[~upcoming_spine["fixture_id"].isin(existing_fids)]],
        ignore_index=True,
    )
    if use_context_cache and (ref_state is None or multi_state is None):
        ref_state, multi_state = _load_context_states(finished_spine, db_path, ckpt_file, decision_cutoff=decision_cutoff)
    # 用只读 SQLite 补齐 TM 伤停、主帅、赛程与缺失的 odds_json 快照
    conn = open_readonly_db(db_path)
    try:
        cur = conn.cursor()
        # 补全 odds_json（若调用方未挂载）
        snap_ids = [int(m["snapshot_id"]) for m in matches if m.get("snapshot_id") and not m.get("odds_json")]
        snap_odds_map: dict[int, dict] = {}
        if snap_ids:
            marks = ",".join("?" for _ in snap_ids)
            for sid, oj in cur.execute(f"SELECT id, odds_json FROM odds_snapshots WHERE id IN ({marks})", snap_ids):
                if oj:
                    try:
                        snap_odds_map[int(sid)] = _fast_loads(oj)
                    except (TypeError, ValueError):
                        pass

        # 只为本批参赛队建立俱乐部与教练映射（按规范中文队名与英文 loose_key 双口径对齐，与离线 build_big5_v2 同源）。
        target_teams = set()
        target_cn_teams = set()
        for match in matches:
            league = str(match["league"])
            for raw_team in (str(match["home"]), str(match["away"])):
                cn_team = translate_name(raw_team, league=league) or raw_team
                target_cn_teams.add((league, cn_team))
                raw_lk = loose_key(raw_team)
                if raw_lk:
                    target_teams.add(raw_lk)
                cn_lk = loose_key(cn_team)
                if cn_lk:
                    target_teams.add(cn_lk)
        tm_club_by_lg_team: dict[tuple[str, str], str] = {}
        tm_club_by_loose: dict[str, str] = {}
        for cid, cname, lgs_str in cur.execute("SELECT tm_club_id, club_name, leagues FROM tm_clubs").fetchall():
            cid_s = str(cid)
            raw_cname = str(cname or "")
            lk = loose_key(raw_cname)
            matched = bool(lk and lk in target_teams)
            translated_pairs: list[tuple[str, str]] = []
            for lg_c in BIG5_LEAGUES:
                if not lgs_str or lg_c in str(lgs_str):
                    cn = translate_name(raw_cname, league=lg_c)
                    if cn and (lg_c, cn) in target_cn_teams:
                        matched = True
                    translated_pairs.append((lg_c, cn or ""))
            if not matched:
                continue
            if lk:
                tm_club_by_loose.setdefault(lk, cid_s)
            for lg_c, cn in translated_pairs:
                if cn:
                    tm_club_by_lg_team[(lg_c, cn)] = cid_s
                if lk:
                    tm_club_by_lg_team.setdefault((lg_c, lk), cid_s)

        coach_tenures: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
        target_clubs = sorted(set(tm_club_by_loose.values()) | set(tm_club_by_lg_team.values()))
        for start in range(0, len(target_clubs), 800):
            club_batch = target_clubs[start:start + 800]
            marks = ",".join("?" for _ in club_batch)
            for cid, coid, coname, sd, ed in cur.execute(
                f"SELECT tm_club_id, coach_id, coach_name, start_date, end_date FROM tm_coach_tenures WHERE tm_club_id IN ({marks})",
                club_batch,
            ):
                coach_tenures[str(cid)].append((str(coid), str(coname or ""), str(sd or ""), str(ed or "9999-12-31")))

        # 只读取本批比赛前 25 天到后 10 天的赛程，覆盖体能与欧战夹赛窗口。
        max_ko_dt = max((_utc(m.get("kickoff_utc")) for m in matches if _utc(m.get("kickoff_utc"))), default=min_ko_dt)
        target_cn_names = {cn for _, cn in target_cn_teams}
        all_schedule = _load_schedule_window(cur, target_teams, min_ko_dt, max_ko_dt, target_cn_names=target_cn_names)
        all_schedule_dates = {nm: [d for d, _ in rows] for nm, rows in all_schedule.items()}

        # TM 身价与伤停
        if native_live:
            from model.features.v2_schedule_reader import db_match_xi
            verified_xi = {id(m) for m in matches if db_match_xi(conn, m, decision_cutoff)}
        tm_abs_by_pid = _load_tm_absences(cur, feature_version, as_of_utc or datetime.now(timezone.utc))
        tm_val_season_map: dict[tuple[str, int], float] = {}
        if tm_abs_by_pid:
            for tmid, season_value, mv in cur.execute(
                "SELECT tm_player_id, season, market_value_eur FROM tm_player_roster "
                "WHERE tm_player_id IS NOT NULL AND season IS NOT NULL AND market_value_eur IS NOT NULL"
            ):
                try:
                    key = (str(tmid), int(str(normalize_season(season_value))[:4]))
                    tm_val_season_map[key] = max(tm_val_season_map.get(key, float("-inf")), float(mv))
                except (TypeError, ValueError):
                    continue
    finally:
        conn.close()

    if use_context_cache:
        ref_df = compute_match_referee_features(
            upcoming_spine, db_path=db_path, init_state=ref_state
        ).set_index("fixture_id")
        state_df = build_multi_season_state(
            upcoming_spine, db_path=db_path, init_state=multi_state
        ).set_index("fixture_id")
    else:
        ref_df = compute_match_referee_features(combined_spine, db_path=db_path).set_index("fixture_id")
        state_df = build_multi_season_state(combined_spine, db_path=db_path).set_index("fixture_id")

    links_df = align_tm_espn_players(db_path=db_path) if tm_abs_by_pid else pd.DataFrame()
    espn_to_tm = {
        str(r.espn_athlete_id): str(r.tm_player_id)
        for r in links_df.itertuples(index=False)
        if r.espn_athlete_id and r.tm_player_id
    } if not links_df.empty else {}

    fifa_calendar = defaultdict(set)
    fifa_by_team_ssn = _load_fifa_windows(target_teams, target_cn_names, FIFA_CSV, calendar=fifa_calendar)

    tm_val_by_player: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for (pid, year), value in tm_val_season_map.items():
        tm_val_by_player[pid].append((str(year), value))
    for values in tm_val_by_player.values():
        values.sort(key=lambda x: x[0])
    def _tm_market_value(player_id: str, season_value: str) -> float:
        return _select_tm_market_value(tm_val_by_player.get(player_id, ()), season_value)

    team_played_ssn = state["team_played_ssn"]
    mkt_hist_ssn = state["mkt_hist_ssn"]
    ev11_hist_ssn = state["ev11_hist_ssn"]
    h1_ratio_state = state.get("h1_ratio_state", {})
    team_concede_ssn = state["team_concede_ssn"]
    pitch_hist_ssn = state["pitch_hist_ssn"]
    team_prev_ssn_style = state["team_prev_ssn_style"]
    team_prev_ssn_unit = state["team_prev_ssn_unit"]
    team_recent_xi = state["team_recent_xi"]
    team_season_xi_counts = state["team_season_xi_counts"]
    team_prev_core_xi = state["team_prev_core_xi"]
    team_last_gk = state["team_last_gk"]
    team_last_form = state["team_last_form"]
    player_hist_stats = state["player_hist_stats"]
    team_last_coach_end_prev = state["team_last_coach_end_prev"]
    coach_games_cnt = state["coach_games_cnt"]
    ref_mkt_hist = state["ref_mkt_hist"]
    last_season_by_lg = dict(raw_ckpt.get("last_season_by_lg", {}))
    if not last_season_by_lg:
        for league, season, _team in state["team_played_ssn"]:
            last_season_by_lg[league] = max(season, last_season_by_lg.get(league, season))

    rows_out: list[dict[str, Any]] = []
    for m in matches:
        mid = m["match_id"]
        fid = synthetic_fid_map[str(mid)]
        lg = str(m["league"])
        k_utc = str(m["kickoff_utc"])
        k_dt = _parse_iso_dt(k_utc)
        if k_dt is None:
            continue
        ssn = _infer_season_norm(k_dt)
        previous_season = last_season_by_lg.get(lg)
        if previous_season and ssn > previous_season:
            # 归档上季至少首发 8 次的球员；没有达标球员时沿用已有核心名单。
            for (team_lg, team_season, team), counts in team_season_xi_counts.items():
                if team_lg == lg and team_season == previous_season:
                    core = {pid for pid, count in counts.items() if count >= 8}
                    if core:
                        team_prev_core_xi[(lg, team)] = core
            team_prev_ssn_style, team_prev_ssn_unit = rollover_previous_season(
                lg, ssn, previous_season, team_prev_ssn_style, team_prev_ssn_unit,
                ev11_hist_ssn=ev11_hist_ssn, mkt_hist_ssn=mkt_hist_ssn,
            )
            last_season_by_lg[lg] = ssn
        ht = translate_name(str(m["home"]), league=lg) or str(m["home"])
        at = translate_name(str(m["away"]), league=lg) or str(m["away"])
        xi_match = None
        # 临场门禁已放行 11/11 预测首发时同步消费该首发，避免 10 维首发特征被静默归零。
        valid_xi = (id(m) in verified_xi if native_live else _has_confirmed_xi(m, allow_predicted=(track == "live")))
        if valid_xi:
            xi_match = {}
            for side in ("home", "away"):
                starters, gk = _normalize_xi_input(m[f"{side}_xi"], m.get(f"{side}_gk"))
                xi_match[side] = {"starters": starters, "gk": gk, "formation": m.get(f"{side}_formation", "")}
        matchup = f"{ht} vs {at}"
        rel_round = int((k_dt - first_dt).days // 7) if first_dt else 0
        ssn_round = int((k_dt - season_start_dt[ssn]).days // 7) + 1 if ssn in season_start_dt else 1
        k_date_str = k_utc[:10]
        strict_clock = decision_cutoff if strict_early_1900 else None

        odds_json = m.get("odds_json") or snap_odds_map.get(int(m["snapshot_id"])) if m.get("snapshot_id") else m.get("odds_json")
        if not isinstance(odds_json, dict) or not odds_json:
            continue
        if strict_v4_quotes:
            odds_json=v4_clean_odds(odds_json)

        ref_values = ref_df.loc[fid].to_dict() if fid in ref_df.index else {}
        if isinstance(ref_df.loc[fid], pd.DataFrame) if fid in ref_df.index else False:
            ref_values = ref_df.loc[fid].iloc[-1].to_dict()
        ref_norm = str(ref_values["referee_norm"]) if pd.notna(ref_values.get("referee_norm")) else ""
        # 过滤第三方常见的空白占位；裁判名字有效性作为逐场标记向推理与告警输出传递。
        referee_valid = bool(ref_norm.strip() and ref_norm.strip().casefold() not in {"unknown", "unk", "none", "null", "n/a", "na", "tbd", "待定", "未知", "无"})
        if fid in state_df.index:
            st_obj = state_df.loc[fid]
            state_values = (st_obj.iloc[-1] if isinstance(st_obj, pd.DataFrame) else st_obj).to_dict()
            has_st = True
        else:
            state_values = {}
            has_st = False

        # 主帅与阵容连续性
        cont_w = {"home": 0.0, "away": 0.0}
        new_coach_w5 = {"home": 0.0, "away": 0.0}
        for side, raw_nm, tname in (("home", str(m["home"]), ht), ("away", str(m["away"]), at)):
            cid_tm = (
                tm_club_by_lg_team.get((lg, tname))
                or tm_club_by_lg_team.get((lg, loose_key(raw_nm)))
                or tm_club_by_loose.get(loose_key(raw_nm), "")
            )
            c_id = ""
            if strict_clock is not None:
                day = coach_cutoff_day(k_dt, strict_clock, lg)
                c_id = select_active_coach_asof(coach_tenures.get(cid_tm, ()), day)
            elif cid_tm and cid_tm in coach_tenures:
                for coid, _, sd, ed in coach_tenures[cid_tm]:
                    if sd <= k_date_str <= ed:
                        c_id = coid
                        break
            prev_core = team_prev_core_xi.get((lg, tname), set())
            recent_pool = set().union(*team_recent_xi[(lg, tname)]) if team_recent_xi[(lg, tname)] else set()
            ret_ratio = (len(prev_core & recent_pool) / len(prev_core)) if (prev_core and recent_pool) else (0.65 if prev_core else 0.0)
            prev_c = team_last_coach_end_prev.get((lg, tname), "")
            same_c = 1.0 if (c_id and prev_c and c_id == prev_c) else 0.35
            cont_w[side] = same_c * ret_ratio if prev_core else 0.0
            if c_id:
                new_coach_w5[side] = 1.0 if coach_games_cnt.get((lg, tname, c_id), 0) < 5 else 0.0
            elif strict_clock is not None:
                cont_w[side] = new_coach_w5[side] = np.nan

        # TM 伤停折损
        tm_inj = {"home": 0.0, "away": 0.0}
        tm_fresh = {"home": 0.0, "away": 0.0}
        tm_susp = {"home": 0.0, "away": 0.0}
        lag_inj, lag_fresh, lag_susp = ({"home": 0., "away": 0.} for _ in range(3))
        missing_eids: set[str] = set()
        for side, tname in (("home", ht), ("away", at)):
            recent_xi_list = list(team_recent_xi.get((lg, tname), ()))
            if not recent_xi_list:
                continue
            for p_eid in set().union(*recent_xi_list):
                tm_pid = espn_to_tm.get(p_eid)
                if not tm_pid:
                    continue
                is_abs = is_susp = False
                d_abs = 14.0
                for fd_s, ud_s, cat in tm_abs_by_pid.get(tm_pid, ()):
                    eff_ud = ud_s if ud_s else "9999-12-31"
                    if fd_s <= k_date_str <= eff_ud:
                        if ud_s or (_parse_iso_dt(k_date_str) - _parse_iso_dt(fd_s)).days <= 28:
                            is_abs = True
                            is_susp = (cat == "susp")
                            d_abs = max(0.0, float((_parse_iso_dt(k_date_str) - _parse_iso_dt(fd_s)).days))
                            break
                if is_abs:
                    missing_eids.add(p_eid)
                    apps_r = sum(1 for s_xi in recent_xi_list if p_eid in s_xi)
                    dec = compute_absence_decay(d_abs, appearances=apps_r)
                    mv_w = min(2.5, math.log1p(_tm_market_value(tm_pid, ssn) / 1e6) * 0.4)
                    w = dec["cold_start_weight"] * max(0.4, mv_w)
                    if is_susp:
                        tm_susp[side] += w
                    else:
                        tm_inj[side] += w
                        if dec["injury_stage"] == "fresh":
                            tm_fresh[side] += w
                    # 与训练底表相同，剔除比赛当日才开始的伤停。
                    if addon_features and fd_s < k_date_str:
                        if is_susp:
                            lag_susp[side] += w
                        else:
                            lag_inj[side] += w
                            if dec["injury_stage"] == "fresh":
                                lag_fresh[side] += w

        # 在收集完已知伤停球员 ID 后，与离线共用同一套历史状态与算子计算临场首发特征（保留主客原值）。
        live_sides = compute_live_xi_sides(
            xi_match, team_recent_xi, team_last_gk, team_last_form, player_hist_stats,
            unavailable_player_ids=None if native_live else missing_eids, native_missing=native_live,
            league=lg, home_team=ht, away_team=at,
        )
        live_xi_missing = not bool(live_sides.get("has_live_xi_mask"))

        # 赛程间隔与 FIFA 损耗
        sched_f = {"home": (7.0, 1.0, 2.0, 0.0), "away": (7.0, 1.0, 2.0, 0.0)}
        schedule_history_missing = True
        fifa_f = {"home": (0.0, 0.0, 0.0, 0.0), "away": (0.0, 0.0, 0.0, 0.0)}
        for side, raw_nm, tname in (("home", str(m["home"]), ht), ("away", str(m["away"]), at)):
            sched_list = all_schedule.get(tname) or all_schedule.get(raw_nm) or ()
            sched_key = tname if all_schedule.get(tname) else raw_nm
            sched_dates = all_schedule_dates.get(sched_key, ())
            schedule_cutoff = decision_cutoff - pd.Timedelta(minutes=150)
            if any(d < k_dt and d <= schedule_cutoff for d in sched_dates):
                schedule_history_missing = False
            # 在线历史赛程需开球满 150 分钟，避免把尚未成熟的比赛计入负荷。
            sched_f[side] = compute_schedule_load(
                sched_list, sched_dates, k_dt, schedule_cutoff
            )
            fifa_f[side] = _fifa_window_features(fifa_by_team_ssn, tname, ssn, k_dt, strict_clock,
                                                 season_window_ends=fifa_calendar[ssn])

        # 1x2 隐含概率与跨市场等效线
        cl_1x2 = (odds_json.get("1x2") or {}).get("closing") or (odds_json.get("1x2") or {}).get("opening") or {}
        o1x2_h, o1x2_d, o1x2_a = _sf(cl_1x2.get("home")), _sf(cl_1x2.get("draw")), _sf(cl_1x2.get("away"))
        if o1x2_h and o1x2_d and o1x2_a and min(o1x2_h, o1x2_d, o1x2_a) > 1.0:
            inv_s = 1.0 / o1x2_h + 1.0 / o1x2_d + 1.0 / o1x2_a
            imp_1x2_h = (1.0 / o1x2_h) / inv_s
            imp_1x2_d = (1.0 / o1x2_d) / inv_s
            imp_1x2_gap = imp_1x2_h - ((1.0 / o1x2_a) / inv_s)
        else:
            imp_1x2_h, imp_1x2_d, imp_1x2_gap = 0.44, 0.27, 0.15
        missing_1x2 = not (o1x2_h and o1x2_d and o1x2_a and min(o1x2_h, o1x2_d, o1x2_a) > 1.0)

        m_ah = _extract_market_quote(odds_json, "asian_handicap")
        m_gl = _extract_market_quote(odds_json, "goal_line")
        m_ca = _extract_market_quote(odds_json, "corner_asian")
        m_cl = _extract_market_quote(odds_json, "corner_line")
        m_clh = _extract_market_quote(odds_json, "corner_line_half")
        poisson_eff = derive_market_eff_lines({
            key: _extract_market_quote(odds_json, key) for key in (
                "goal_line", "asian_handicap", "goal_line_half", "asian_handicap_half",
                "corner_line", "corner_asian", "corner_line_half", "card_line", "card_asian",
            )
        }, include_half_corner=True) if kappa_profile == "poisson" else {}
        ah_eff = poisson_eff.get("asian_handicap") if kappa_profile == "poisson" else effective_line(m_ah[0], m_ah[1], m_ah[2], "asian_handicap", kappas=kappas)
        ca_eff = poisson_eff.get("corner_asian") if kappa_profile == "poisson" else effective_line(m_ca[0], m_ca[1], m_ca[2], "corner_asian", kappas=kappas)
        gl_eff = poisson_eff.get("goal_line") if kappa_profile == "poisson" else effective_line(m_gl[0], m_gl[1], m_gl[2], "goal_line", kappas=kappas)
        cl_eff = poisson_eff.get("corner_line") if kappa_profile == "poisson" else effective_line(m_cl[0], m_cl[1], m_cl[2], "corner_line", kappas=kappas)
        clh_eff = poisson_eff.get("corner_line_half") if kappa_profile == "poisson" else effective_line(m_clh[0], m_clh[1], m_clh[2], "corner_line_half", kappas=kappas)
        xm_hcap_cor = (ca_eff - ah_eff * 2.0) if (ca_eff is not None and ah_eff is not None) else 0.0
        xm_cor_goal = (cl_eff / max(0.5, gl_eff)) if (cl_eff is not None and gl_eff is not None) else 3.8
        xm_half_cor = (clh_eff / max(1.0, cl_eff)) if (clh_eff is not None and cl_eff is not None) else 0.47
        missing_xm_hcap_cor = ca_eff is None or ah_eff is None
        missing_xm_cor_goal = cl_eff is None or gl_eff is None
        missing_xm_half_cor = clh_eff is None or cl_eff is None

        # 预聚合 11v11 历史与 SOS
        match_history = _match_11v11(
            lg, ssn, ht, at, ev11_hist_ssn, team_prev_ssn_style, team_concede_ssn,
        )

        p_h = list(pitch_hist_ssn[(lg, ssn, ht)])
        p_a = list(pitch_hist_ssn[(lg, ssn, at)])
        ft_h = float(_py_mean([x[0] for x in p_h if x[0] is not None and not math.isnan(x[0])])) if p_h else np.nan
        ft_a = float(_py_mean([x[0] for x in p_a if x[0] is not None and not math.isnan(x[0])])) if p_a else np.nan
        bx_h = float(_py_mean([x[1] for x in p_h if x[1] is not None and not math.isnan(x[1])])) if p_h else np.nan
        bx_a = float(_py_mean([x[1] for x in p_a if x[1] is not None and not math.isnan(x[1])])) if p_a else np.nan
        played_min = min(team_played_ssn[(lg, ssn, ht)], team_played_ssn[(lg, ssn, at)])
        if native_live:
            from model.features.v4_missing_contract import mature_season_round
            ssn_round = mature_season_round(played_min)

        xg_h = float(state_values["home_slow_xg"]) if pd.notna(state_values.get("home_slow_xg")) else np.nan
        xg_a = float(state_values["away_slow_xg"]) if pd.notna(state_values.get("away_slow_xg")) else np.nan
        xg_r5_h = float(state_values["home_fast_r5_xg"]) if pd.notna(state_values.get("home_fast_r5_xg")) else np.nan
        xg_r5_a = float(state_values["away_fast_r5_xg"]) if pd.notna(state_values.get("away_fast_r5_xg")) else np.nan
        ppda_h = float(state_values["home_fast_r5_ppda"]) if pd.notna(state_values.get("home_fast_r5_ppda")) else np.nan
        ppda_a = float(state_values["away_fast_r5_ppda"]) if pd.notna(state_values.get("away_fast_r5_ppda")) else np.nan
        has_ref_cards = referee_valid and pd.notna(ref_values.get("ref_eff_cards_bayes"))
        has_ref_r5 = referee_valid and (pd.notna(ref_values.get("ref_cards_r5")) or pd.notna(ref_values.get("ref_eff_cards_bayes")))
        has_ref_fouls = referee_valid and pd.notna(ref_values.get("ref_fouls_bayes"))
        ref_cb = float(ref_values["ref_eff_cards_bayes"]) if has_ref_cards else 4.0
        ref_r5 = float(ref_values["ref_cards_r5"]) if pd.notna(ref_values.get("ref_cards_r5")) else ref_cb
        ref_hb = float(ref_values["ref_home_card_bias"]) if pd.notna(ref_values.get("ref_home_card_bias")) else 0.0
        ref_fb = float(ref_values["ref_fouls_bayes"]) if has_ref_fouls else 23.0
        pts_gap = (float(state_values["home_pts"]) - float(state_values["away_pts"])) if has_st else 0.0
        rk_diff = float(state_values["rank_diff"]) if has_st and pd.notna(state_values.get("rank_diff")) else 0.0
        rel_p = (abs(float(state_values["home_gap_rel"])) - abs(float(state_values["away_gap_rel"]))) if has_st else 0.0
        eu_p = (abs(float(state_values["home_gap_euro"])) - abs(float(state_values["away_gap_euro"]))) if has_st else 0.0

        # V2 仍只处理原有 9 项；V3 追加同公式生成的半场主让角与单队派生盘。
        market_specs = [
            (*market, *_extract_market_quote(odds_json, market[2]), None, 0,
             "Real_Asian" if feature_version == "v3" else "Real_Executable")
            for market in REAL_ASIAN_MARKETS
        ]
        if feature_version == "v3":
            market_specs.extend(
                (mcat, kind, m_key, m_cn, is_half, line, o1, o2, eff, is_star, pool_tag)
                for mcat, kind, m_key, m_cn, is_half, line, o1, o2, eff, is_star, pool_tag
                in _v3_market_specs(odds_json, "poisson" if kappa_profile == "poisson" else kappas)
            )
        for mcat, kind, m_key, m_cn, is_half, forced_line, forced_o1, forced_o2, forced_eff, is_star, pool_tag in market_specs:
            ln_raw, o1, o2 = ((forced_line, forced_o1, forced_o2) if forced_line is not None
                              else _extract_market_quote(odds_json, m_key))
            if ln_raw is None:
                continue
            if strict_v4_quotes and not valid_v4_quote(kind,ln_raw,o1,o2,is_star=bool(is_star)):
                continue
            ln_dec = Decimal(str(round(float(ln_raw) * 4.0) / 4.0)).quantize(Decimal("0.00"))
            hk1 = dec_to_hk(o1) if o1 is not None else None
            hk2 = dec_to_hk(o2) if o2 is not None else None
            if strict_v4_quotes and kind in ("total","team_total") and ln_dec<=0:
                continue
            eff_val = (forced_eff if forced_eff is not None else poisson_eff.get(m_key)
                       if kappa_profile == "poisson" else effective_line(float(ln_dec), o1, o2, m_key, kappas=kappas))

            if kind == "hcap":
                side_1, side_2 = "home", "away"
                ln_1, ln_2 = float(ln_dec), -float(ln_dec)
                eff_1 = float(eff_val) if eff_val is not None else ln_1
                eff_2 = -eff_1
                h1_raw, h2_raw = _hcap_history_views(
                    mkt_hist_ssn[(lg, ssn, ht, m_key)], mkt_hist_ssn[(lg, ssn, at, m_key)], feature_version
                )
                h1, h2 = h1_raw, h2_raw
                h2_a = h2_b = []
            else:
                side_1, side_2 = "over", "under"
                ln_1 = ln_2 = float(ln_dec)
                eff_1 = eff_2 = float(eff_val) if eff_val is not None else ln_1
                if kind == "team_total":
                    is_home_tt = m_key.startswith("home_")
                    t_focus = ht if is_home_tt else at
                    m_hist_key = f"{mcat}_{'h1' if is_half else 'ft'}_tt"
                    h1_raw = list(mkt_hist_ssn[(lg, ssn, t_focus, m_hist_key)])
                    h1 = h1_raw
                    h2 = [(REV_OUTCOME[x[0]], *x[1:]) for x in h1_raw]
                    h2_a = h2_b = h2
                else:
                    h1_raw = mkt_hist_ssn[(lg, ssn, ht, f"{m_key}:{side_1}")]
                    h2_raw = mkt_hist_ssn[(lg, ssn, at, f"{m_key}:{side_1}")]
                    h1 = h1_raw + h2_raw
                    if feature_version == "v3":
                        h1 = recent_total_history(h1_raw, h2_raw)
                    h2_a = mkt_hist_ssn[(lg, ssn, ht, f"{m_key}:{side_2}")]
                    h2_b = mkt_hist_ssn[(lg, ssn, at, f"{m_key}:{side_2}")]
                    h2 = h2_a + h2_b
                    if feature_version == "v3":
                        h2 = recent_total_history(h2_a, h2_b)

            (ev_h_all, ev_a_all, ev_h_r5, ev_a_r5, late_h, late_a,
             h1_rat_h, h1_rat_a, sos_h, sos_a, has_ev_hist) = match_history[mcat]
            ratio_cat = "goal" if mcat == "goal" else ("corner" if mcat == "corner" else "card")
            def _ratio(team_name: str) -> float:
                h_sum, ft_sum = h1_ratio_state.get((lg, ssn, team_name, ratio_cat), (0.0, 0.0))
                prior = 0.40 if ratio_cat == "card" else 0.45
                return _bayes_h1_ratio(h_sum, ft_sum, prior, 8.0)
            home_h1_ratio, away_h1_ratio = _ratio(ht), _ratio(at)
            pair_id = f"{fid}_{m_key}"
            p_main_dv = de_vig_prob(o1, o2)

            if feature_version == "v3" and not _has_pair_quotes(hk1, hk2):
                # V3 只把报价齐全的一对候选交给对偶模型，水位门槛留到评分后执行。
                continue
            for idx_s, (s_tag, ln_s, eff_s, hk_s, hist_s) in enumerate((
                (side_1, ln_1, eff_1, hk1, h1),
                (side_2, ln_2, eff_2, hk2, h2),
            )):
                if hk_s is None or (feature_version == "v2" and hk_s < 0.76):
                    continue
                sgn = 1.0 if idx_s == 0 else -1.0
                seq = [x[0] for x in hist_s]
                n_s = len(seq)
                unb_b = _bayes(sum(1 for r in seq if r in UNB_SET), n_s, 0.55, 6.0)
                win_b = _bayes(sum(1 for r in seq if r in WIN_SET), n_s, 0.48, 6.0)
                ewm_u = _ewm_unit(seq, 4.0)
                r3_u = float(_py_mean([SCORE_UNIT[r] for r in seq[-3:]])) if seq[-3:] else 0.0
                r5_u = float(_py_mean([SCORE_UNIT[r] for r in seq[-5:]])) if seq[-5:] else 0.0
                if kind == "hcap":
                    is_max100_v = 1.0 if (n_s >= 4 and all(r in UNB_SET for r in seq)) else 0.0
                    r3_min_v = r3_u
                elif kind == "team_total":
                    is_max100_v = 1.0 if (n_s >= 4 and all(r in UNB_SET for r in seq)) else 0.0
                    r3_min_v = r3_u
                else:
                    s_ha = h1_raw if idx_s == 0 else h2_a
                    s_hb = h2_raw if idx_s == 0 else h2_b
                    is_max100_v = 1.0 if ((len(s_ha) >= 4 and all(x[0] in UNB_SET for x in s_ha)) or (len(s_hb) >= 4 and all(x[0] in UNB_SET for x in s_hb))) else 0.0
                    r3_a_v = float(_py_mean([SCORE_UNIT[x[0]] for x in s_ha[-3:]])) if s_ha else 0.0
                    r3_b_v = float(_py_mean([SCORE_UNIT[x[0]] for x in s_hb[-3:]])) if s_hb else 0.0
                    r3_min_v = min(r3_a_v, r3_b_v) if (s_ha and s_hb) else r3_u
                ha_seq = [x[0] for x in _ha_history(hist_s, kind, m_key, idx_s)]
                ha_w = _bayes(sum(1 for r in ha_seq if r in WIN_SET), len(ha_seq), 0.48, 4.0)
                ha_u = _bayes(sum(1 for r in ha_seq if r in UNB_SET), len(ha_seq), 0.55, 4.0)

                ms_hist = [(x[2] + x[1]) if kind == "hcap" else ((1.0 if s_tag == "over" else -1.0) * (x[2] - x[1])) for x in hist_s]
                m_mean = float(_py_mean(ms_hist)) if ms_hist else 0.0
                m_std = float(_py_std(ms_hist)) if ms_hist else 1.0
                hl_avg = float(_py_mean([x[1] for x in hist_s])) if hist_s else ln_s
                line_adv = (ln_s - hl_avg) if kind == "hcap" else (sgn * (hl_avg - ln_s))

                tgt = target_market_stats(hist_s, kind, s_tag, ln_s, hist_mean=m_mean,
                                          fallback_unit=ewm_u, settle_btts=True)

                mkt_water_skew = ((p_main_dv - 0.5) if idx_s == 0 else (0.5 - p_main_dv)) if p_main_dv is not None else 0.0
                if kind == "hcap":
                    extra = (home_h1_ratio if is_half else 1.0, away_h1_ratio if is_half else 1.0) if feature_version == "v3" else ()
                    exp_raw, exp_r5, sos_exp, water_edge, ev_edge = _hcap_edges(
                        ev_h_all, ev_a_all, ev_h_r5, ev_a_r5, sos_h, sos_a,
                        ln_s, eff_s, idx_s, bool(is_half), feature_version, *extra,
                    )
                    ev_r5_edge = exp_r5 + ln_s
                elif kind == "team_total":
                    is_home_tt = m_key.startswith("home_")
                    base_ev = ev_h_all if is_home_tt else ev_a_all
                    base_r5 = ev_h_r5 if is_home_tt else ev_a_r5
                    ratio = (home_h1_ratio if is_home_tt else away_h1_ratio) if is_half else 1.0
                    exp_raw, exp_r5 = base_ev * ratio, base_r5 * ratio
                    sos_team = sos_h if is_home_tt else sos_a
                    sos_exp = sgn * (sos_team * ratio - ln_s)
                    water_edge = sgn * (exp_raw - eff_s)
                    ev_edge = sgn * (exp_raw - ln_s)
                    ev_r5_edge = sgn * (exp_r5 - ln_s)
                else:
                    ratio_h = ((home_h1_ratio if feature_version == "v3" else 0.45) if is_half else 1.0)
                    ratio_a = ((away_h1_ratio if feature_version == "v3" else 0.45) if is_half else 1.0)
                    exp_raw = ev_h_all * ratio_h + ev_a_all * ratio_a
                    exp_r5 = ev_h_r5 * ratio_h + ev_a_r5 * ratio_a
                    sos_exp = sgn * (sos_h * ratio_h + sos_a * ratio_a - ln_s)
                    water_edge = sgn * (exp_raw - eff_s)
                    ev_edge = sgn * (exp_raw - ln_s)
                    ev_r5_edge = sgn * (exp_r5 - ln_s)

                dir_sign = sgn if kind != "hcap" else (1.0 if idx_s == 0 else -1.0)
                side_features = build_market_side_features(kind, m_key, dir_sign, {
                        "xg_h": xg_h, "xg_a": xg_a,
                        "xg_r5_h": xg_r5_h, "xg_r5_a": xg_r5_a,
                        "ev_h": ev_h_all, "ev_a": ev_a_all,
                        "expected_goals": match_history["goal"] if native_live else None,
                        "ppda_h": ppda_h, "ppda_a": ppda_a,
                        "field_tilt_h": ft_h, "field_tilt_a": ft_a,
                        "box_h": bx_h, "box_a": bx_a,
                    })
                h_sign, a_sign = side_features["h_sign"], side_features["a_sign"]
                if strict_early_1900 or native_live:
                    new_coach = coach_projection(new_coach_w5["home"], new_coach_w5["away"], h_sign, a_sign)
                    continuity = coach_projection(cont_w["home"], cont_w["away"], h_sign, a_sign)
                is_h_tt = kind == "team_total" and m_key.startswith("home_")
                team_dir = dir_sign if is_h_tt else -dir_sign
                prev_u_h, prev_u_a = _team_prior_values(
                    team_prev_ssn_unit, lg, ht, at, m_key, m_hist_key if kind == "team_total" else m_key,
                )
                cond_prior = (
                    ((cont_w["home"] * prev_u_h if is_h_tt else cont_w["away"] * prev_u_a) * dir_sign)
                    if kind == "team_total"
                    else ((cont_w["home"] * prev_u_h + cont_w["away"] * prev_u_a) * 0.5 * dir_sign
                          if kind != "hcap"
                          else (cont_w["home"] * prev_u_h - cont_w["away"] * prev_u_a) * dir_sign)
                )

                live_side = project_live_xi_features(live_sides, kind, m_key, dir_sign, sgn)
                rows_out.append({
                    "match_id": mid,
                    "fixture_id": fid,
                    "pair_id": pair_id,
                    "season": ssn,
                    "league": lg,
                    "home_team": ht,
                    "away_team": at,
                    "matchup": matchup,
                    "kickoff_utc": k_utc,
                    "kickoff_bj": m.get("kickoff_bj", ""),
                    "season_round": ssn_round,
                    "rel_round": rel_round,
                    "team_played_min": played_min,
                    "pool_tag": pool_tag,
                    "mode": "orig_main",
                    "mcat": mcat,
                    "kind": kind,
                    "market": m_cn,
                    "market_key": m_key,
                    "side_tag": s_tag,
                    "option": _fmt_option_cn(kind, m_cn, ht, at, s_tag, ln_s),
                    "is_half": is_half,
                    "is_star": is_star,
                    "price_origin": "model_derived" if int(is_star or 0) == 1 else "observed",
                    "line": ln_s,
                    "hist_n": int(n_s),
                    "cur_line": ln_s,
                    "eff_line": round(eff_s, 4),
                    # 新事件特征沿用未舍入等效线；公开盘口列保持原有 4 位精度。
                    "_s_tier_eff_line_raw": float(eff_s),
                    "hk_odds": round(float(hk_s), 4),
                    "hk": round(float(hk_s), 4),
                    "bookmaker": _quote_metadata(m)["bookmaker"],
                    "quote_time": _quote_metadata(m)["quote_time"],
                    "odds_source": m.get("odds_source", ""),
                    "snapshot_id": m.get("snapshot_id"),
                    "odds_collected_at": m.get("odds_collected_at", ""),
                    "lineup_source": m.get("lineup_source", ""),
                    "lineup_fallback": m.get("lineup_fallback", ""),
                    # --- V2_4_EARLY_CLEAN 完整 65 个特征 ---
                    "season_unb_bayes": unb_b,
                    "season_win_bayes": win_b,
                    "ewm_unit_mean": ewm_u,
                    "r3_unit_mean": r3_u,
                    "r5_unit_mean": r5_u,
                    "trend_unit": r3_u - ewm_u,
                    "ha_win_bayes": ha_w,
                    "ha_unb_bayes": ha_u,
                    "cond_unit_prior": cond_prior,
                    "margin_mean": m_mean,
                    "margin_sharpe": m_mean / (m_std + 0.5),
                    "margin_r3": float(_py_mean(ms_hist[-3:])) if ms_hist[-3:] else 0.0,
                    "tgt_margin_mean": tgt["tgt_margin_mean"],
                    "tgt_margin_sharpe": tgt["tgt_margin_sharpe"],
                    "line_adv": line_adv,
                    "tgt_unit_mean": tgt["tgt_unit_mean"],
                    "tgt_vs_hist_gap": tgt["tgt_vs_hist_gap"],
                    "water_edge_eff": water_edge,
                    "mkt_water_skew": mkt_water_skew,
                    "imp_1x2_h_prob": np.nan if missing_1x2 else dir_sign * imp_1x2_h,
                    "imp_1x2_d_prob": np.nan if missing_1x2 else dir_sign * imp_1x2_d,
                    "imp_1x2_gap": np.nan if missing_1x2 else dir_sign * imp_1x2_gap,
                    "xm_hcap_cor_dir": np.nan if missing_xm_hcap_cor else dir_sign * xm_hcap_cor,
                    "xm_cor_to_goal": np.nan if missing_xm_cor_goal else dir_sign * xm_cor_goal,
                    "xm_half_cor_ratio": np.nan if missing_xm_half_cor else dir_sign * xm_half_cor,
                    "ev11_rate_edge": ev_edge,
                    "ev11_r5_edge": ev_r5_edge,
                    "sos_edge_all": sos_exp,
                    "ev11_h1_ratio_edge": (dir_sign * (h1_rat_h if is_h_tt else h1_rat_a)) if kind == "team_total" else dir_sign * (0.5 * (h1_rat_h + h1_rat_a) if kind != "hcap" else (h1_rat_h - h1_rat_a)),
                    "ev11_late_push_edge": (dir_sign * (late_h if is_h_tt else late_a)) if kind == "team_total" else dir_sign * (late_h + late_a if kind != "hcap" else late_h - late_a),
                    "cond_style_edge": (cont_w["home"] - cont_w["away"]) * team_dir if kind == "team_total" else (cont_w["home"] - cont_w["away"]) * dir_sign,
                    "xg_edge_all": side_features["xg_edge_all"],
                    "xg_edge_r5": side_features["xg_edge_r5"],
                    "luck_overperf": side_features["luck_overperf"],
                    "ppda_edge": side_features["ppda_edge"],
                    "field_tilt_edge": side_features["field_tilt_edge"],
                    "box_touches_edge": side_features["box_touches_edge"],
                    # 签名 V4 Dev 底表在真实缺首发 mask=0 时这十列为中性 0；不向其它缺测特征推广。
                    **{name: (0.0 if strict_v4_quotes and not native_live and live_xi_missing and not name.startswith("has_")
                              else np.nan if live_xi_missing and not name.startswith("has_") else value)
                       for name, value in live_side.items()},
                    "has_pitch_mask": 1.0 if not math.isnan(side_features["xg_edge_all"]) else 0.0,
                    "has_ev11_mask": 1.0 if has_ev_hist else 0.0,
                    "pts_gap_dir": team_dir * pts_gap if kind == "team_total" else dir_sign * pts_gap,
                    "rank_diff_dir": team_dir * rk_diff if kind == "team_total" else dir_sign * rk_diff,
                    "relegation_pressure_dir": team_dir * rel_p if kind == "team_total" else dir_sign * rel_p,
                    "euro_race_dir": team_dir * eu_p if kind == "team_total" else dir_sign * eu_p,
                    "rest_days_dir": np.nan if schedule_history_missing else h_sign * sched_f["home"][0] + a_sign * sched_f["away"][0],
                    "games_7d_dir": np.nan if schedule_history_missing else h_sign * sched_f["home"][1] + a_sign * sched_f["away"][1],
                    "games_14d_dir": np.nan if schedule_history_missing else h_sign * sched_f["home"][2] + a_sign * sched_f["away"][2],
                    "fifa_callups_dir": h_sign * fifa_f["home"][0] + a_sign * fifa_f["away"][0],
                    "fifa_starters_dir": h_sign * fifa_f["home"][1] + a_sign * fifa_f["away"][1],
                    "fifa_longhaul_dir": h_sign * fifa_f["home"][2] + a_sign * fifa_f["away"][2],
                    "fifa_mins_dir": h_sign * fifa_f["home"][3] + a_sign * fifa_f["away"][3],
                    "referee_valid": "1" if referee_valid else "0",
                    "ref_cards_bayes": dir_sign * ref_cb if has_ref_cards else np.nan,
                    "ref_cards_r5": dir_sign * ref_r5 if has_ref_r5 else np.nan,
                    "ref_home_bias_dir": team_dir * ref_hb if kind == "team_total" else dir_sign * ref_hb,
                    "ref_fouls_bayes": dir_sign * ref_fb if has_ref_fouls else np.nan,
                    "card_ref_inter": (dir_sign * (ref_cb - 4.0)) if mcat == "card" and has_ref_cards else (np.nan if mcat == "card" else 0.0),
                    "new_coach_w5_dir": new_coach if (strict_early_1900 or native_live) else h_sign * new_coach_w5["home"] + a_sign * new_coach_w5["away"],
                    "continuity_w_dir": (continuity if (strict_early_1900 or native_live) else h_sign * cont_w["home"] + a_sign * cont_w["away"])
                    if team_prev_core_xi.get((lg, ht)) or team_prev_core_xi.get((lg, at)) else np.nan,
                    "tm_injury_loss_dir": h_sign * tm_inj["home"] + a_sign * tm_inj["away"],
                    "tm_fresh_injury_dir": h_sign * tm_fresh["home"] + a_sign * tm_fresh["away"],
                    "tm_susp_loss_dir": h_sign * tm_susp["home"] + a_sign * tm_susp["away"],
                    "is_bookmaker_crown": 0.0,
                    "is_max100": is_max100_v,
                    "r3_unit_min": r3_min_v,
                    "card_clash_edge": (dir_sign * (ev_h_all + ev_a_all - 4.0) * (ref_cb / 4.0)) if mcat == "card" and has_ref_cards else (np.nan if mcat == "card" else 0.0),
                    "ref_mkt_unit": (sgn * sum(ref_mkt_hist[(ref_norm, mcat, kind)]) / (len(ref_mkt_hist[(ref_norm, mcat, kind)]) + 8.0)) if (ref_norm and ref_mkt_hist.get((ref_norm, mcat, kind))) else 0.0,
                })
                if addon_features and m_key == "asian_handicap" and s_tag == "home":
                    rows_out[-1].update(
                        sandwich_euro_dir=h_sign * sched_f["home"][3] + a_sign * sched_f["away"][3],
                        tm_injury_lag1d_dir=h_sign * lag_inj["home"] + a_sign * lag_inj["away"],
                        tm_fresh_injury_lag1d_dir=h_sign * lag_fresh["home"] + a_sign * lag_fresh["away"],
                        tm_susp_lag1d_dir=h_sign * lag_susp["home"] + a_sign * lag_susp["away"],
                    )
    rows_df = pd.DataFrame(rows_out)
    if not rows_df.empty:
        event_features = ("state_adj_event_edge", "state_adj_corner_shift", "ad_event_edge")
        if include_event_edges and not strict_early_1900:
            # V3.2 F09/F14 只从 mode=ro 主库读取成熟历史，并复用离线旁路表计算入口。
            from model.features.v32_new_features import build_s_tier_features, compute_event_edge_features

            event_input = rows_df.copy()
            event_input["eff_line"] = event_input["_s_tier_eff_line_raw"]
            if "fixture_id" in event_input.columns:
                # 在线临时 match_id 与主库历史按 fixture_id 对齐。
                event_input["match_id"] = event_input["fixture_id"]
            # 仅早盘扩展需要完整攻防与开盘分歧，不增加临场主模型计算量。
            if addon_features:
                event_features += ("ad_attack_diff", "ad_defense_allow_edge", "pin_vs_b365_prob_diff", "pin_vs_b365_line_diff")
            edge_options = (dict(frozen_f14_bytes=frozen_f14_bytes, s_tier_dtype=s_tier_dtype)
                            if frozen_f14_bytes is not None or s_tier_dtype != "float32" else {})
            if native_live:
                edge_options["strict_event_stream"] = True
            if addon_features:
                s_tier_rows = build_s_tier_features(
                    event_input, db_path=Path(db_path), as_of_utc=decision_cutoff,
                    event_edge_only=True, addon_features=True, **edge_options,
                )
            else:
                s_tier_rows = compute_event_edge_features(
                    event_input, db_path=Path(db_path), as_of_utc=decision_cutoff, **edge_options,
                )
            if frozen_f14_bytes is not None and (
                len(s_tier_rows) != len(rows_df) or not set(event_features).issubset(s_tier_rows.columns)
                or not np.isfinite(s_tier_rows[list(event_features[:3])].to_numpy()).all()
            ):
                raise ValueError("missing or non-finite frozen S-tier output")
            for feature in event_features:
                dtype = s_tier_dtype if feature in event_features[:3] else np.float32
                rows_df[feature] = s_tier_rows[feature].to_numpy(dtype=dtype)
        else:
            rows_df[list(event_features)] = 0.0
    rows_df = rows_df.drop(columns=["_s_tier_eff_line_raw"], errors="ignore")
    if addon_features and not rows_df.empty:
        from model.features.addon_features import attach_history
        attach_history(rows_df, finished_spine, db_path, decision_cutoff)
    return rows_df
