"""V4 五域统一特征表构建入口。

所有数据库连接均使用只读 URI。盘口行只从 5Dollar 历史轨迹抽取；Titan
角球补充表不进入决策报价，相关排除事实写入 manifest。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import sys

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))
from dataprep.clock import DecisionContext, ScheduleVersion, fixture_int64, planned_cutoff
from dataprep.expanded_domain_contract import classify_domain
from dataprep.odds_expand import _decimal, _stamp, _unpack, market_semantics
from core.common import BIG5_LEAGUES
from core.settlement import effective_cards
from model.features.water_lines import V31_WATER_KAPPAS, effective_line

HCAP_MARKETS = ("asian_handicap", "asian_handicap_half", "corner_asian", "card_asian")

DB_PATH = ROOT / "data" / "europe_football.sqlite3"
OUT_DIR = ROOT / "artifacts" / "unified_features"
FROZEN_DIR = ROOT / "model" / "artifacts" / "datasets"
SEASONS = tuple(f"{year}-{(year + 1) % 100:02d}" for year in range(2019, 2027))
SMOKE_SEASONS = ("2023-24", "2024-25")
MARKETS = {
    "1x2": ("goal", "1x2"), "asian": ("goal", "asian_handicap"),
    "goalline": ("goal", "goal_line"), "corner": ("corner", "corner_line"),
    "corner_asian": ("corner", "corner_asian"), "cards": ("card", "card_line"),
    "cards_asian": ("card", "card_asian"), "asian_half": ("goal", "asian_handicap_half"),
    "goalline_half": ("goal", "goal_line_half"), "corner_half": ("corner", "corner_line_half"),
}
MARKET_CATEGORY = {market: category for category, market in MARKETS.values()}
LEAGUE_ID_TO_CANONICAL = {
    38370197: "中北美世预赛", 51996766: "欧协联", 62484285: "世界杯2022",
    80636319: "欧国联A", 104905891: "亚洲杯", 137325260: "荷甲",
    367052296: "德国杯", 426261457: "中北美欧国联", 568775569: "美洲杯",
    650171110: "葡超", 686337048: "德甲", 881488710: "非洲杯",
    997232971: "欧国联C", 1161691669: "英冠", 1533388495: "国王杯",
    1614730220: "国际友谊赛", 1640978983: "世预赛附加赛", 1777644924: "欧洲杯预选赛",
    1796163392: "欧协联", 1857290146: "南美世预赛", 1992465581: "英联赛杯",
    2003453852: "法国杯", 2020098592: "欧国联", 2095840468: "欧国联D",
    2098117182: "意乙", 2127451752: "世界杯2026", 2187079931: "欧冠",
    2272692175: "欧国联B", 2354864595: "欧洲区世预赛", 2408766419: "德乙",
    2629778952: "欧联", 2810922035: "非洲杯预选赛", 2812866878: "欧洲杯",
    3019278554: "法乙", 3059168045: "意大利杯", 3405541143: "意甲",
    3453063339: "亚洲世预赛", 3614399544: "法甲", 3685896960: "西乙",
    3990594575: "非洲世预赛", 4160026622: "英超", 4212821298: "西甲",
    4270478511: "英足总杯",
}
EARLY_FEATURES = (
    "water_edge_eff", "mkt_water_skew", "imp_1x2_h_prob", "imp_1x2_d_prob", "imp_1x2_gap",
    "xm_hcap_cor_dir", "xm_cor_to_goal", "xm_half_cor_ratio", "ev11_rate_edge", "ev11_r5_edge",
    "sos_edge_all", "xg_edge_all", "luck_overperf", "pts_gap_dir", "rank_diff_dir",
    "relegation_pressure_dir", "euro_race_dir",
)
LIVE_XI_FEATURES = (
    "live_xi_overlap_dir", "live_unexpected_out_dir", "live_unexpected_in_dir", "live_gk_chg_dir",
    "live_form_chg_dir", "live_form_att_dir", "live_form_def_dir", "live_xi_foul_dir",
    "live_xi_cards_dir", "live_xi_mins_share_dir",
)
LIVE_EDGE_FEATURES = ("state_adj_event_edge", "state_adj_corner_shift", "ad_event_edge")
PERMANENT_GAPS = ({
    "source": "titan_corner_overlay_20261220_nonbig5",
    "scope": "overlay rows, all listed competitions and seasons",
    "reason": "manifest decision_snapshot_eligible=false; market_phase-only timing cannot prove a decision-time quote",
},)
FEATURES = {"early": EARLY_FEATURES, "live": EARLY_FEATURES + LIVE_XI_FEATURES + LIVE_EDGE_FEATURES}
META = (
    "match_id", "league_id", "domain", "league", "season", "kickoff_utc", "cutoff_utc",
    "label_ready_at", "label_ready_source", "is_stress_2627", "market", "market_category",
    "direction", "line", "hk_odds", "quote_source", "quote_ts", "y", "unit",
)


def _iso_utc(value: Any) -> str | None:
    if not value:
        return None
    stamp = pd.Timestamp(value)
    stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    return stamp.isoformat().replace("+00:00", "Z")


def _canonical(league_id: int) -> tuple[str, str]:
    """由本地事实表的 43 个赛事 ID 映射到契约内已有规范赛事名。"""
    league = LEAGUE_ID_TO_CANONICAL.get(int(league_id))
    if league is None:
        raise ValueError(f"unmapped league_id: {league_id}")
    return league, classify_domain(league)


def _int64_ids(values: Any) -> np.ndarray:
    """ID 统一映射到显式 int64，保留 Windows 上大于 2^31 的 fixture_id。"""
    return pd.to_numeric(pd.Series(values), errors="raise").to_numpy(dtype=np.int64)


def _load_matches(conn: sqlite3.Connection) -> pd.DataFrame:
    rows = conn.execute(
        "SELECT fixture_id, league_id, kickoff_utc, season, home_team, away_team, "
        "home_goals, away_goals, home_corners, away_corners, home_yellows, away_yellows, "
        "home_reds, away_reds, raw_json FROM fixtures WHERE status='finished' "
        "AND season IN ('19/20','20/21','21/22','22/23','23/24','24/25','25/26','26/27') "
        "ORDER BY kickoff_utc, fixture_id"
    ).fetchall()
    matches = pd.DataFrame.from_records(rows, columns=(
        "match_id", "league_id", "kickoff_utc", "season_db", "home_team", "away_team", "hg", "ag",
        "hc", "ac", "hy", "ay", "hr", "ar", "raw_json",
    ))
    matches["match_id"] = pd.to_numeric(matches["match_id"], errors="raise").astype(np.int64)
    matches["league_id"] = pd.to_numeric(matches["league_id"], errors="raise").astype(np.int64)
    found = set(matches["league_id"].unique().tolist())
    absent = sorted(found - set(LEAGUE_ID_TO_CANONICAL))
    if absent:
        raise ValueError(f"unmapped finished league_id values: {absent}")
    canonical = matches["league_id"].map(lambda value: _canonical(value)[0])
    matches["league"] = canonical
    matches["domain"] = matches["league"].map(classify_domain)
    matches["season"] = matches["season_db"].map(lambda value: f"20{value[:2]}-{value[3:]}")
    matches["kickoff_utc"] = matches["kickoff_utc"].map(_iso_utc)
    matches["label_ready_at"] = matches["kickoff_utc"].map(
        lambda value: _iso_utc(pd.Timestamp(value) + pd.Timedelta(minutes=150))
    )
    matches["is_stress_2627"] = matches["season"].eq("2026-27")
    matches["cutoff_utc"] = matches["kickoff_utc"].map(
        lambda value: _iso_utc((pd.Timestamp(value) - pd.Timedelta(hours=4)).floor("D") + pd.Timedelta(hours=11))
    )
    matches["cutoff_utc"] = matches["cutoff_utc"].where(
        pd.to_datetime(matches["kickoff_utc"], utc=True) >= pd.to_datetime(matches["cutoff_utc"], utc=True)
    )
    return matches


def _sides(market):
    if market == "1x2":
        return ("home", "draw", "away")
    return ("home", "away") if MARKETS[market][1] in HCAP_MARKETS else ("over", "under")


def _quotes(conn: sqlite3.Connection, matches: pd.DataFrame, track: str) -> pd.DataFrame:
    """历史复刻入口；recorded_at 不是 available_at，禁止从这里生成真实 T-20。"""
    if track not in ("early", "live"):
        raise ValueError("strict T-20 requires a frozen source snapshot")
    deadlines = matches.set_index("match_id")["cutoff_utc" if track == "early" else "kickoff_utc"]
    ids = matches["match_id"].tolist()
    output = []
    rejected = []
    for start in range(0, len(ids), 500):
        batch = ids[start:start + 500]
        marks = ",".join("?" for _ in batch)
        latest = {}
        half_peers = set()
        for fid, market, bookmaker, raw in conn.execute(
            f"SELECT fixture_id, market, bookmaker, ticks_json FROM fixture_odds_history "
            f"WHERE is_complete=1 AND fixture_id IN ({marks})", batch,
        ):
            if market not in MARKETS or pd.isna(deadlines.at[fid]):
                continue
            cutoff = pd.Timestamp(deadlines.at[fid])
            ticks, meta, error = _unpack(raw)
            if error:
                continue
            for tick in ticks:
                if not isinstance(tick, dict) or tick.get("minute") is not None:
                    continue
                stamp = _stamp(tick.get("recorded_at"))
                if stamp is None or stamp > cutoff:
                    continue
                line = None if market == "1x2" else _decimal(tick.get("line"))
                prices = tuple(_decimal(tick.get(side)) for side in _sides(market))
                if any(value is not None and not value.is_finite() for value in (line, *prices)):
                    continue
                source = (str(tick.get("bookmaker", meta.get("bookmaker", bookmaker))).casefold(),
                          tick.get("price_source", meta.get("price_source", "observed")))
                if market == "asian_half" and line is not None and 0 <= line <= .25 and all(
                    price is not None and price > 1 for price in prices
                ):
                    half_peers.add((fid, stamp, source, line, prices))
                key = (fid, market)
                if key not in latest or latest[key][0] < stamp:
                    latest[key] = (stamp, set())
                if latest[key][0] == stamp:
                    # 保全同刻全部盘口与水位身份；无主盘证据时不按包序取第一条。
                    latest[key][1].add((source, line, prices))
        for (fid, market), (stamp, identities) in latest.items():
            accepted = []
            for source, line, prices in identities:
                peers = ("asian_handicap_half",) if (fid, stamp, source, line, prices) in half_peers else ()
                status, reason = market_semantics(market, line, prices, peers=peers if market == "goalline_half" else ())
                if status == "INVALID":
                    rejected.append({"match_id": np.int64(fid), "market_raw": market,
                                     "quote_ts": _iso_utc(stamp), "reason": reason})
                else:
                    accepted.append((line, prices))
            # 拒绝的末笔不得回退到陈旧报价，也不阻塞无依赖市场。
            if not accepted:
                continue
            if len(accepted) != 1:
                raise ValueError(f"ambiguous main line/price: {fid}/{market} at {stamp}, {len(accepted)} identities")
            line, prices = accepted[0]
            for side, price in zip(_sides(market), prices, strict=True):
                if price is not None and np.isfinite(float(price)) and float(price) > 1.0:
                    output.append({"match_id": np.int64(fid), "market_raw": market, "direction": side,
                                   "line": None if line is None else float(line), "hk_odds": float(price) - 1, "quote_ts": _iso_utc(stamp),
                                   "quote_source": "5d_history_1900" if track == "early" else "5d_closing_j1_proxy"})
    quotes = pd.DataFrame.from_records(output, columns=("match_id", "market_raw", "direction", "line", "hk_odds", "quote_ts", "quote_source"))
    quotes.attrs["quote_semantic_rejections"] = rejected
    return quotes


def _labels(matches: pd.DataFrame, quotes: pd.DataFrame,
            events_by_id: dict[np.int64, list[dict[str, Any]]] | None = None) -> pd.DataFrame:
    """按 90 分钟全场实绩结算；半场市场没有源实绩时保持空值。"""
    if quotes.empty:
        return quotes
    rows = quotes.merge(matches[["match_id", "hg", "ag", "hc", "ac", "hy", "ay", "hr", "ar", "raw_json"]],
                        on="match_id", how="left", validate="many_to_one")
    def _pick_events(mid: Any, raw_val: Any) -> list[dict[str, Any]]:
        if events_by_id:
            ev = events_by_id.get(np.int64(mid))
            if ev:
                return ev
        return json.loads(raw_val).get("events", []) if isinstance(raw_val, str) else []
    cards = [_pick_events(mid, raw_val) for mid, raw_val in zip(rows["match_id"], rows["raw_json"], strict=True)]
    rows["hcards"] = [effective_cards(y, red, events=events, team="home") if pd.notna(y) else np.nan
                       for y, red, events in zip(rows.hy, rows.hr, cards, strict=True)]
    rows["acards"] = [effective_cards(y, red, events=events, team="away") if pd.notna(y) else np.nan
                       for y, red, events in zip(rows.ay, rows.ar, cards, strict=True)]
    full_time = ~rows["market_raw"].isin(("asian_half", "goalline_half", "corner_half"))
    is_1x2 = rows["market_raw"].eq("1x2")
    hcap = rows["market_raw"].isin(("asian", "corner_asian", "cards_asian"))
    home_value = rows["hg"].where(rows["market_raw"].isin(("asian", "1x2")))
    away_value = rows["ag"].where(rows["market_raw"].isin(("asian", "1x2")))
    home_value = home_value.where(~rows["market_raw"].isin(("corner_asian", "corner")), rows["hc"])
    away_value = away_value.where(~rows["market_raw"].isin(("corner_asian", "corner")), rows["ac"])
    home_value = home_value.where(~rows["market_raw"].isin(("cards_asian", "cards")), rows["hcards"])
    away_value = away_value.where(~rows["market_raw"].isin(("cards_asian", "cards")), rows["acards"])
    total_value = rows["hg"] + rows["ag"]
    total_value = total_value.where(~rows["market_raw"].isin(("corner", "corner_half")), rows["hc"] + rows["ac"])
    total_value = total_value.where(~rows["market_raw"].isin(("cards",)), rows["hcards"] + rows["acards"])
    sign = rows["direction"].map({"home": 1.0, "away": -1.0, "over": 1.0, "under": -1.0})
    raw_margin = (home_value - away_value + rows["line"]) * sign
    raw_margin = raw_margin.where(hcap, (total_value - rows["line"]) * sign)
    # 1X2 无走盘：主/客胜仅在净胜 > 0 时赢，平局仅在 hg == ag 时赢，其余均为输 (-1)。
    score_valid = rows["hg"].notna() & rows["ag"].notna()
    draw = is_1x2 & rows["direction"].eq("draw")
    non_draw_1x2 = is_1x2 & ~draw
    non_draw_win = ((rows["hg"] - rows["ag"]) * sign > 0).astype(float) * 2.0 - 1.0
    draw_win = (rows["hg"] == rows["ag"]).astype(float) * 2.0 - 1.0
    raw_margin = raw_margin.where(~non_draw_1x2, non_draw_win.where(score_valid))
    raw_margin = raw_margin.where(~draw, draw_win.where(score_valid))
    frac = rows["line"].abs() % 1
    quarter = (~is_1x2) & frac.isin((0.25, 0.75))
    first, second = raw_margin + np.where(quarter, 0.25, 0.0), raw_margin - np.where(quarter, 0.25, 0.0)
    unit = np.where(quarter, (np.sign(first) + np.sign(second)) / 2, np.sign(raw_margin))
    unit = pd.Series(unit, index=rows.index).where(full_time & raw_margin.notna())
    rows["y"] = (unit > 0).astype(float).where(unit.notna())
    rows["unit"] = unit.astype(float)
    return rows.drop(columns=["hg", "ag", "hc", "ac", "hy", "ay", "hr", "ar", "raw_json", "hcards", "acards"])


def _ev11_asof(conn: sqlite3.Connection, spine: pd.DataFrame, matches: pd.DataFrame,
               track: str) -> dict[np.int64, dict[str, tuple]]:
    """用现役 11v11 清洗与球队/SOS 聚合函数，按 ready_at <= 每场 cutoff 增量回放。"""
    from collections import defaultdict, deque
    from model.features.v2_loaders import _extract_11v11_metrics, _match_11v11, _py_nanmean

    events = {np.int64(fid): json.loads(payload) for fid, payload in conn.execute(
        "SELECT fixture_id, events_json FROM fixture_events") if payload}
    hist = spine.loc[spine.status.eq("finished")].copy()
    hist["ready_at"] = pd.to_datetime(hist["kickoff_utc"], utc=True) + pd.Timedelta(minutes=150)
    hist = hist.sort_values(["ready_at", "fixture_id"], kind="stable")
    team_hist = defaultdict(lambda: deque(maxlen=15))
    concede = defaultdict(lambda: defaultdict(list))
    prior_style: dict[tuple[str, str], dict[str, float]] = {}
    last_season: dict[str, str] = {}
    target_cutoff = matches.set_index("match_id")["cutoff_utc" if track == "early" else "kickoff_utc"]
    targets = spine.loc[spine.fixture_id.isin(target_cutoff.index)].sort_values(
        ["fixture_id"], kind="stable").copy()
    targets["decision_at"] = targets.fixture_id.map(target_cutoff)
    targets = targets.loc[targets["decision_at"].notna()]
    targets = targets.sort_values(["decision_at", "fixture_id"], kind="stable")
    result = {}
    cursor = 0
    for target in targets.itertuples(index=False):
        decision = pd.Timestamp(target.decision_at)
        league, season = str(target.league), str(target.season)
        while cursor < len(hist) and hist.iloc[cursor].ready_at <= decision:
            past = hist.iloc[cursor]
            cursor += 1
            fid = np.int64(past.fixture_id)
            hec = effective_cards(past.home_yellows, past.home_reds)
            aec = effective_cards(past.away_yellows, past.away_reds)
            met = _extract_11v11_metrics(events.get(fid), past.home_goals, past.away_goals,
                                         past.home_corners, past.away_corners, hec, aec)
            if met["has_ev11"] > 0.5:
                team_hist[(str(past.league), str(past.season), str(past.norm_home))].append(
                    (met["h_g90"], met["h_c90"], met["h_k90"], met["h_late_cor"], 0.45, 0.45, str(past.norm_away)))
                team_hist[(str(past.league), str(past.season), str(past.norm_away))].append(
                    (met["a_g90"], met["a_c90"], met["a_k90"], met["a_late_cor"], 0.45, 0.45, str(past.norm_home)))
            for team, goals, corners, cards in (
                (str(past.norm_home), past.away_goals, past.away_corners, aec),
                (str(past.norm_away), past.home_goals, past.home_corners, hec),
            ):
                for cat, value in (("goal", goals), ("corner", corners), ("card", cards)):
                    if pd.notna(value):
                        concede[(str(past.league), str(past.season), team)][cat].append(float(value))
        previous = last_season.get(league)
        if previous and previous != season:
            for (lg, ssn, team), rows in team_hist.items():
                if lg == league and ssn == previous and len(rows) >= 5:
                    prior_style[(lg, team)] = {
                        "g90": float(_py_nanmean([x[0] for x in rows])),
                        "c90": float(_py_nanmean([x[1] for x in rows])),
                        "k90": float(_py_nanmean([x[2] for x in rows])),
                        "late_c": float(_py_nanmean([x[3] for x in rows])),
                    }
        last_season[league] = season
        result[np.int64(target.fixture_id)] = _match_11v11(
            league, season, str(target.norm_home), str(target.norm_away),
            team_hist, prior_style, concede,
        )
    return result


def _base_table(conn: sqlite3.Connection, track: str, matches: pd.DataFrame) -> pd.DataFrame:
    parsed = _quotes(conn, matches, track)
    rejected = parsed.attrs["quote_semantic_rejections"]
    quotes = _labels(matches, parsed)
    if quotes.empty:
        result = pd.DataFrame(columns=[*META, *FEATURES[track]])
        result.attrs["quote_semantic_rejections"] = rejected
        return result
    quotes = quotes.merge(matches[["match_id", "league_id", "domain", "league", "season", "kickoff_utc",
                                   "cutoff_utc", "label_ready_at", "is_stress_2627"]],
                          on="match_id", how="left", validate="many_to_one")
    mapped = quotes["market_raw"].map(MARKETS)
    quotes["market_category"] = mapped.map(lambda item: item[0])
    quotes["market"] = mapped.map(lambda item: item[1])
    quotes["label_ready_source"] = "floor_150min_proxy"
    for name in FEATURES[track]:
        quotes[name] = np.nan
    result = quotes[[*META, *FEATURES[track]]].copy()
    result["match_id"] = result["match_id"].astype(np.int64)
    result["league_id"] = result["league_id"].astype(np.int64)
    result.attrs["quote_semantic_rejections"] = rejected
    if track == "live":
        # 历史代理确有多个输入时钟，不能用 cutoff_utc 冒充统一决策时点。
        result["clock_mode"] = "historical_j1_proxy"
        result["history_cutoff_utc"] = result["cutoff_utc"]
        result["quote_state_xi_cutoff_utc"] = result["kickoff_utc"]
    return result


def _strict_live_table(matches, snapshots):
    """逐候选读取冻结 T-20 JSONL 收据；绝不从 J1/现存 XI 反推真实可用时间。"""
    rows, schedule_by_id = [], {}
    rejected = []

    def timestamp(value, name):
        ts = pd.Timestamp(value)
        if pd.isna(ts) or ts.tzinfo is None:
            raise ValueError(f"strict T-20 missing timezone/availability: {name}")
        return ts.tz_convert("UTC")

    def identity(value):
        if not isinstance(value, str) or not value or value.strip() != value:
            raise ValueError("strict T-20 missing source identity")
        return value

    for record in snapshots:
        fid = fixture_int64(record["match_id"])
        sched = record["schedule"]
        version = ScheduleVersion(fid, sched["schedule_id"], timestamp(sched["kickoff_at"], "kickoff_at"),
                                  timestamp(sched["source_at"], "schedule source_at"),
                                  timestamp(sched["available_at"], "schedule available_at"))
        cutoff = planned_cutoff("live_t20", kickoff_at=version.kickoff_at)
        quote_id = identity(record["quote_id"])
        DecisionContext("big5_live", "live_t20", fid, cutoff, quote_id, version)
        if version != schedule_by_id.setdefault(fid, version):
            raise ValueError("strict T-20 inconsistent frozen schedule")
        received = timestamp(record["available_at"], "quote available_at")
        stamp = timestamp(record["recorded_at"], "quote recorded_at")
        market, line, side = record["market_raw"], record["line"], record["direction"]
        valid_line = line is None if market == "1x2" else (
            isinstance(line, (float, int)) and not isinstance(line, bool) and np.isfinite(line)
            and line * 4 % 1 == 0)
        if (record["price_source"] != "real_quote" or not stamp <= received <= cutoff
                or market not in MARKETS or side not in _sides(market)
                or not np.isfinite(record["hk_odds"]) or record["hk_odds"] <= 0
                or not valid_line):
            raise ValueError("strict T-20 invalid quote identity, price or availability")
        status, reason = market_semantics(market, line)
        if status == "INVALID":
            rejected.append({"match_id": int(fid), "market_raw": market, "quote_ts": _iso_utc(stamp), "reason": reason})
            continue
        feature_evidence = record["features"]
        if set(feature_evidence) != set(FEATURES["live"]):
            raise ValueError("strict T-20 missing per-feature source evidence")
        row = {"clock_mode": "live_t20", "match_id": fid, "market_raw": market, "market": MARKETS[market][1],
               "market_category": MARKETS[market][0], "direction": side, "line": line, "hk_odds": record["hk_odds"],
               "schedule_id": version.schedule_id, "kickoff_utc": _iso_utc(version.kickoff_at),
               "cutoff_utc": _iso_utc(cutoff), "quote_ts": _iso_utc(stamp), "quote_available_at": _iso_utc(received),
               "quote_source": "real_t20", "bookmaker": identity(record["bookmaker"]), "quote_id": quote_id}
        for feature, obs in feature_evidence.items():
            identity(obs["source_id"])
            if timestamp(obs["available_at"], feature) > cutoff:
                raise ValueError(f"strict T-20 future feature evidence: {feature}")
            if obs["value"] is not None and not np.isfinite(obs["value"]):
                raise ValueError(f"strict T-20 nonfinite feature: {feature}")
            row[feature] = np.nan if obs["value"] is None else obs["value"]
        row["frozen_receipt_sha256"] = hashlib.sha256(
            json.dumps({**record, "match_id": int(fid)}, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
        rows.append(row)
    if not rows:
        raise ValueError("strict T-20 BLOCKED: missing frozen candidate snapshots")
    quotes = pd.DataFrame(rows)
    if quotes.duplicated(["match_id", "market", "line", "direction", "bookmaker"]).any():
        raise ValueError("strict T-20 duplicate frozen candidate")
    if not quotes.match_id.isin(matches.match_id).all():
        raise ValueError("strict T-20 unknown fixture in frozen snapshot")
    # 单边收据只有凑齐同庄同刻的两边，才能作为跨市场串线证据。
    slots = ["match_id", "bookmaker", "quote_ts", "line"]
    half = quotes.loc[quotes.market_raw.isin(("asian_half", "goalline_half"))]
    pairs = half.pivot(index=slots, columns=["market_raw", "direction"], values="hk_odds")
    columns = [("goalline_half", "over"), ("goalline_half", "under"),
               ("asian_half", "home"), ("asian_half", "away")]
    paired = pairs.reindex(columns=pd.MultiIndex.from_tuples(columns)).dropna()
    exact = paired.loc[paired[columns[0]].eq(paired[columns[2]]) &
                       paired[columns[1]].eq(paired[columns[3]])].index
    invalid = [slot for slot in exact if market_semantics(
        "goalline_half", slot[-1], peers=("asian_handicap_half",))[0] == "INVALID"]
    mask = quotes.market_raw.eq("goalline_half") & pd.MultiIndex.from_frame(quotes[slots]).isin(invalid)
    dropped = quotes.loc[mask, ["match_id", "market_raw", "quote_ts"]].drop_duplicates()
    rejected.extend(dropped.assign(reason="half_goal_handicap_crosstalk").to_dict("records"))
    quotes = quotes.loc[~mask].copy()
    # 完赛事实仅用于事后标签；不为任何预测特征提供输入。
    quotes["line"] = pd.to_numeric(quotes.line, errors="raise")
    meta = ["match_id", "league_id", "domain", "league", "season", "label_ready_at", "is_stress_2627"]
    result = (_labels(matches, quotes).merge(matches[meta], on="match_id", validate="many_to_one")
              .assign(label_ready_source="floor_150min_proxy"))
    result.attrs["quote_semantic_rejections"] = rejected
    return result


def _compare_frozen(table: pd.DataFrame, track: str, fixture_ids: pd.Series, *,
                    feature_tolerances: dict[str, float] | None = None) -> dict[str, Any]:
    """按预先声明的两季、五大和市场核对；绝不用已产出的键来缩小冻结分母。"""
    file = FROZEN_DIR / ("big5_v32_early1900_dataset.parquet" if track == "early" else "big5_v32_dataset.parquet")
    features = list(FEATURES[track])
    frozen = pd.read_parquet(file, columns=["season", "league", "match_id", "market_key", "side_tag",
                                            "line", *features, "y_win", "unit"])
    frozen = frozen.loc[frozen.season.isin(SMOKE_SEASONS) & frozen.league.isin(BIG5_LEAGUES)].copy()
    frozen["match_id"] = _int64_ids(frozen.match_id)
    # 没有赛程或冻结档缺该场，不能把缺资料当成“本场没有机会”。
    if fixture_ids.empty or not fixture_ids.isin(frozen.match_id).all():
        raise ValueError("missing fixture scope or frozen fixture evidence")
    if frozen.market_key.isna().any():
        raise ValueError("missing frozen market identity")
    frozen = frozen.loc[frozen.market_key.isin(MARKET_CATEGORY)].rename(
        columns={"market_key": "market", "side_tag": "direction"})
    if table.empty and frozen.empty:
        return {"status": "NO_OPPORTUNITY", "matched_rows": 0, "scope_fixtures": int(fixture_ids.nunique())}
    keys = ["match_id", "market", "direction", "line"]
    table = table.copy()
    for source, frame in (("actual", table), ("frozen", frozen)):
        frame["match_id"] = _int64_ids(frame.match_id)
        frame["line"] = pd.to_numeric(frame.line, errors="raise").astype(np.float64)
        if frame[keys[:3]].isna().any().any() or (frame.line.isna() & frame.market.ne("1x2")).any():
            raise ValueError(f"{source}: missing candidate key")
        if frame.duplicated(keys).any():
            raise ValueError(f"{source}: duplicate candidate key")
    paired = table.merge(frozen[keys + features + ["y_win", "unit"]], on=keys, how="outer",
                         suffixes=("", "_frozen"), indicator=True, validate="one_to_one")
    left_only, right_only = (int(paired._merge.eq(side).sum()) for side in ("left_only", "right_only"))
    if left_only or right_only:
        raise ValueError(f"candidate key mismatch: actual_only={left_only}, frozen_only={right_only}")
    if paired[["y", "y_win", "unit", "unit_frozen"]].isna().any().any():
        raise ValueError("missing paired settlement evidence")
    if feature_tolerances is not None and (set(feature_tolerances) != set(features)
            or any(isinstance(t, bool) or not isinstance(t, (int, float)) or not np.isfinite(t) or t < 0
                   for t in feature_tolerances.values())):
        raise ValueError("feature tolerances must be explicit, finite and nonnegative for every column")
    compare = {"status": "LABEL_KEY_PASS", "matched_rows": len(paired), "label_pairs": len(paired),
               "y_agreement": float(paired.y.eq(paired.y_win).mean()),
               "unit_agreement": float(np.isclose(paired.unit, paired.unit_frozen).mean()), "features": {}}
    matched_mask = pd.Series(False, index=paired.index)
    for feature in features:
        left, right = paired[feature], paired[f"{feature}_frozen"]
        valid = left.notna() & right.notna()
        if not valid.any():
            raise ValueError(f"no paired feature evidence: {feature}")
        matched_mask |= valid
        mask_diff = int((left.isna() != right.isna()).sum())
        left, right = left[valid], right[valid]
        error = (left - right).abs()
        if feature_tolerances is not None and (mask_diff or not np.isfinite(error).all()
                                                or error.max() > feature_tolerances[feature]):
            raise ValueError(f"feature parity failed: {feature}, mask_diff={mask_diff}, max_abs_diff={error.max()}")
        corr = float(left.corr(right)) if len(left) > 1 and left.nunique() > 1 and right.nunique() > 1 else (1.0 if len(left) and left.equals(right) else None)
        compare["features"][feature] = {"pairs": len(left), "corr": corr,
                                        "max_abs_diff": float(error.max()), "mask_diff": mask_diff, "median_abs_diff": float(error.median())}
    if not matched_mask.all():
        raise ValueError("candidate has all-null/unpaired feature mask")
    if compare["y_agreement"] < 0.995 or compare["unit_agreement"] < 0.995:
        raise ValueError(f"y/unit agreement below 99.5%: {compare['y_agreement']}/{compare['unit_agreement']}")
    if feature_tolerances is not None:
        compare["status"] = "FEATURE_PARITY"
    return compare


def _history_means(home, away):
    """按场、按决策时点固定原始行序；不做跨场近似增量累加。"""
    if home and away:
        return tuple(np.mean(rows, axis=0) for rows in (home, away, home[-5:], away[-5:]))
    return None


def _coverage_counts(table, domains):
    """仅扫表一次，补回原枚举顺序和没有候选的零桶。"""
    counts = table.groupby(["domain", "season", "market"], observed=True, sort=False).size().to_dict()
    return {domain: {season: {market: int(counts.get((domain, season, market), 0))
                              for market in MARKET_CATEGORY} for season in SEASONS} for domain in domains}


def _compute_features(conn: sqlite3.Connection, table: pd.DataFrame, matches: pd.DataFrame, track: str,
                      *, use_reference_states: bool = True) -> pd.DataFrame:
    """从主库比赛与当前报价独立计算特征；历史结果只在成熟时间到达后入状态。"""
    if table.empty:
        return table
    if use_reference_states:
        from model.features.match_spine import build_match_spine
        from model.features.multi_season_state import build_multi_season_state
        # 复用现役只读 match spine / table-state 实现，按该轨道决策时点重放全部可映射联赛。
        state_started = time.perf_counter()
        spine = build_match_spine(DB_PATH)
        decision_col = "cutoff_utc" if track == "early" else "kickoff_utc"
        decision_by_id = matches.set_index("match_id")[decision_col]
        spine["decision_as_of_utc"] = spine["fixture_id"].map(decision_by_id)
        state_frame = build_multi_season_state(spine, db_path=DB_PATH)
        state_dict = {np.int64(k): v for k, v in state_frame.set_index("fixture_id", drop=False).to_dict("index").items()}
        ev11_by_id = _ev11_asof(conn, spine, matches, track)
        print(f"[1/1] {track} 现役滚动积分榜/xG 状态完成，{len(state_frame):,} 场，耗时 {time.perf_counter()-state_started:.1f}s", flush=True)
    else:
        state_dict = {}
        ev11_by_id = {}
    # 当前比赛的盘口横截面，全部来自同一条真实 5Dollar tick。
    quote_groups = {}
    for mid, group in table.groupby("match_id", sort=False):
        quote_groups[np.int64(mid)] = group
    feature_by_id = {}
    histories: dict[tuple[str, str], list[tuple[float, float, float]]] = {}
    table_state: dict[tuple[int, int, str], dict[str, float]] = {}
    # 事件 JSON 只读一次；若无详细事件，使用 fixtures 中 90 分钟合计字段。
    # 事件表由后续状态特征逻辑按需取用；这里不预读完整 payload。
    order = matches.sort_values(["cutoff_utc", "match_id"], kind="stable")
    history_rows = matches.copy()
    history_rows["history_ready_at"] = pd.to_datetime(history_rows["kickoff_utc"], utc=True) + pd.Timedelta(minutes=150)
    history_rows = history_rows.sort_values(["history_ready_at", "match_id"], kind="stable")
    cursor = 0
    started = time.perf_counter()
    total = len(order)
    for current in order.itertuples(index=False):
        mid = np.int64(current.match_id)
        cutoff = pd.Timestamp(current.cutoff_utc)
        while cursor < len(history_rows) and history_rows.iloc[cursor].history_ready_at <= cutoff:
            past = history_rows.iloc[cursor]
            cursor += 1
            for side, team, opponent, gf, ga, corners, cards in (
                ("h", past.home_team, past.away_team, past.hg, past.ag,
                 past.hc, (past.hy or 0) + (past.hr or 0)),
                ("a", past.away_team, past.home_team, past.ag, past.hg,
                 past.ac, (past.ay or 0) + (past.ar or 0)),
            ):
                if pd.isna(gf) or pd.isna(corners):
                    continue
                key = (str(past.league_id), str(team))
                histories.setdefault(key, []).append((float(gf), float(corners), float(cards or 0)))
            if current.domain in ("big5", "non_big5"):
                for team, gf, ga, pts in ((past.home_team, past.hg, past.ag, 3 if past.hg > past.ag else 1 if past.hg == past.ag else 0),
                                          (past.away_team, past.ag, past.hg, 3 if past.ag > past.hg else 1 if past.hg == past.ag else 0)):
                    key = (int(past.league_id), int(str(past.season_db)[:2]), str(team))
                    state = table_state.setdefault(key, {"pts": 0.0, "gd": 0.0})
                    if pd.notna(gf) and pd.notna(ga):
                        state["pts"] += pts
                        state["gd"] += float(gf - ga)
        if mid not in quote_groups:
            continue
        home_hist = histories.get((str(current.league_id), str(current.home_team)), [])
        away_hist = histories.get((str(current.league_id), str(current.away_team)), [])
        h_key = (int(current.league_id), int(str(current.season_db)[:2]), str(current.home_team))
        a_key = (int(current.league_id), int(str(current.season_db)[:2]), str(current.away_team))
        # 只存当时的均值，后续盘口投影不复制/重扫完整队史。
        feature_by_id[mid] = (_history_means(home_hist, away_hist), min(len(home_hist), len(away_hist)),
                              dict(table_state[h_key]) if h_key in table_state else None,
                              dict(table_state[a_key]) if a_key in table_state else None)
        done = len(feature_by_id)
        interval = max(250, total // 10)
        if done % interval == 0 or done == total:
            elapsed = time.perf_counter() - started
            eta = elapsed * (total / max(done, 1) - 1)
            print(f"[{done}/{total}] {track} 因果特征扫描完成，耗时 {elapsed:.1f}s，预计剩余 {max(eta, 0):.1f}s", flush=True)
    # 每个报价侧使用现役公式的方向投影；同场主/客、大小方向不能共用一个值。
    quote_cache = {}
    for mid, quote_group in quote_groups.items():
        pair_odds = {}
        for (market, line), pair in quote_group.groupby(["market", "line"], dropna=False, sort=False):
            pair_odds[(market, None if pd.isna(line) else float(line))] = dict(zip(pair.direction, pair.hk_odds + 1.0))
        eff_lines = {}
        for market, pair in quote_group.groupby("market", sort=False):
            first = pair.iloc[0]
            raw_line = first.line
            hcap_pair = market in HCAP_MARKETS
            sides = ("home", "away") if hcap_pair else ("over", "under")
            odds = pair_odds.get((market, None if pd.isna(raw_line) else float(raw_line)), {})
            if pd.notna(raw_line) and all(side in odds for side in sides):
                eff_lines[market] = effective_line(raw_line, odds[sides[0]], odds[sides[1]], market,
                                                   kappas=V31_WATER_KAPPAS)
        quote_cache[mid] = {"pairs": pair_odds, "eff": eff_lines,
                            "1x2": pair_odds.get(("1x2", None), {})}
    projected = []
    projection_started = time.perf_counter()
    projection_total = len(table)
    projection_interval = max(10_000, projection_total // 10)
    for projection_done, row in enumerate(table.itertuples(index=False), start=1):
        means, history_length, home_table, away_table = feature_by_id[np.int64(row.match_id)]
        values = dict.fromkeys(FEATURES[track], np.nan)
        market = row.market
        side = row.direction
        hcap = market in HCAP_MARKETS
        total = market in ("goal_line", "corner_line", "card_line", "goal_line_half", "corner_line_half")
        sign = (1.0 if side == "home" else -1.0) if hcap else (1.0 if side in ("over", "home") else -1.0)
        cached_quotes = quote_cache[np.int64(row.match_id)]
        line_key = None if pd.isna(row.line) else float(row.line)
        odds = cached_quotes["pairs"].get((market, line_key), {})
        odds_1x2 = cached_quotes["1x2"]
        if all(key in odds_1x2 and odds_1x2[key] > 1.0 for key in ("home", "draw", "away")):
            raw_1x2 = np.array([1 / odds_1x2[key] for key in ("home", "draw", "away")], dtype=float)
            probs_1x2 = raw_1x2 / raw_1x2.sum()
            values["imp_1x2_h_prob"] = sign * probs_1x2[0]
            values["imp_1x2_d_prob"] = sign * probs_1x2[1]
            values["imp_1x2_gap"] = sign * (probs_1x2[0] - probs_1x2[2])
        if market == "1x2":
            if all(key in odds and odds[key] > 1.0 for key in ("home", "draw", "away")):
                raw = np.array([1 / odds[key] for key in ("home", "draw", "away")], dtype=float)
                probs = raw / raw.sum()
                sgn = {"home": 1.0, "draw": 1.0, "away": -1.0}[side]
                values["imp_1x2_h_prob"] = sgn * probs[0]
                values["imp_1x2_d_prob"] = sgn * probs[1]
                values["imp_1x2_gap"] = sgn * (probs[0] - probs[2])
        else:
            opposite = {"home": "away", "away": "home", "over": "under", "under": "over"}.get(side)
            if opposite in odds and side in odds:
                p = 1.0 / odds[side]
                po = 1.0 / odds[opposite]
                p_dv = p / (p + po)
                values["mkt_water_skew"] = p_dv - 0.5
                eff = cached_quotes["eff"].get(market, float(row.line) if pd.notna(row.line) else 0.0)
                if means is not None:
                    h, a, h5, a5 = means
                    col = {"asian_handicap": 0, "goal_line": 0, "corner_asian": 1, "corner_line": 1,
                           "card_asian": 2, "card_line": 2, "goal_line_half": 0, "corner_line_half": 1}.get(market)
                    if col is not None and (hcap or total):
                        if hcap:
                            raw, recent = sign * (h[col] - a[col]), sign * (h5[col] - a5[col])
                            values["ev11_rate_edge"] = raw + eff
                            values["ev11_r5_edge"] = recent + eff
                            values["sos_edge_all"] = raw + eff
                            values["water_edge_eff"] = raw + eff
                        else:
                            raw, recent = h[col] + a[col], h5[col] + a5[col]
                            values["ev11_rate_edge"] = sign * (raw - eff)
                            values["ev11_r5_edge"] = sign * (recent - eff)
                            values["sos_edge_all"] = sign * (raw - eff)
                            values["water_edge_eff"] = sign * (raw - eff)
            eff_lines = cached_quotes["eff"]
            if "asian_handicap" in eff_lines and "corner_asian" in eff_lines:
                values["xm_hcap_cor_dir"] = sign * (float(eff_lines["corner_asian"]) - 2.0 * float(eff_lines["asian_handicap"]))
            if "corner_line" in eff_lines and "goal_line" in eff_lines:
                values["xm_cor_to_goal"] = sign * float(eff_lines["corner_line"]) / max(0.5, float(eff_lines["goal_line"]))
            if "corner_line_half" in eff_lines and "corner_line" in eff_lines:
                values["xm_half_cor_ratio"] = sign * float(eff_lines["corner_line_half"]) / max(1.0, float(eff_lines["corner_line"]))
        state = state_dict.get(np.int64(row.match_id))
        if state is not None:
            values["pts_gap_dir"] = sign * (float(state["home_pts"]) - float(state["away_pts"]))
            values["rank_diff_dir"] = sign * float(state["rank_diff"]) if pd.notna(state.get("rank_diff")) else np.nan
            values["relegation_pressure_dir"] = sign * (abs(float(state["home_gap_rel"])) - abs(float(state["away_gap_rel"])))
            values["euro_race_dir"] = sign * (abs(float(state["home_gap_euro"])) - abs(float(state["away_gap_euro"])))
            xg_h, xg_a = state.get("home_slow_xg", np.nan), state.get("away_slow_xg", np.nan)
            if pd.notna(xg_h) and pd.notna(xg_a):
                h_sign, a_sign = ((1.0, -1.0) if sign > 0 else (-1.0, 1.0)) if hcap else (sign, sign)
                values["xg_edge_all"] = h_sign * float(xg_h) + a_sign * float(xg_a)
        elif home_table and away_table:
            values["pts_gap_dir"] = sign * (float(home_table["pts"]) - float(away_table["pts"]))
            values["rank_diff_dir"] = sign * (float(home_table["gd"]) - float(away_table["gd"]))
        if track == "live" and history_length >= 5:
            h, a, _, _ = means
            values["state_adj_event_edge"] = sign * (h[0] - a[0])
            values["state_adj_corner_shift"] = sign * (h[1] - a[1])
            values["ad_event_edge"] = sign * (h[0] - a[0])
        current_history = ev11_by_id.get(np.int64(row.match_id), {}).get(MARKET_CATEGORY.get(row.market))
        if current_history is not None:
            ev_h, ev_a, ev_r5_h, ev_r5_a, _, _, h1_h, h1_a, sos_h, sos_a, has_history = current_history
            is_half = str(row.market).endswith("_half")
            ratio_h = h1_h if is_half else 1.0
            ratio_a = h1_a if is_half else 1.0
            line = float(row.line) if pd.notna(row.line) else 0.0
            eff_line = cached_quotes["eff"].get(row.market, line)
            if hcap:
                raw = sign * (float(ev_h) * ratio_h - float(ev_a) * ratio_a)
                recent = sign * (float(ev_r5_h) * ratio_h - float(ev_r5_a) * ratio_a)
                oriented_line = sign * line
                oriented_eff = sign * float(eff_line)
                sos = sign * (float(sos_h) * ratio_h - float(sos_a) * ratio_a) + oriented_line
                values["water_edge_eff"] = raw + oriented_eff
                values["ev11_rate_edge"] = raw + oriented_line
                values["ev11_r5_edge"] = recent + oriented_line
                values["sos_edge_all"] = sos
            elif total:
                raw = float(ev_h) * ratio_h + float(ev_a) * ratio_a
                recent = float(ev_r5_h) * ratio_h + float(ev_r5_a) * ratio_a
                sos = sign * (float(sos_h) * ratio_h + float(sos_a) * ratio_a - line)
                values["water_edge_eff"] = sign * (raw - float(eff_line))
                values["ev11_rate_edge"] = sign * (raw - line)
                values["ev11_r5_edge"] = sign * (recent - line)
                values["sos_edge_all"] = sos
            if state is not None:
                xg_h, xg_a = state.get("home_slow_xg", np.nan), state.get("away_slow_xg", np.nan)
                if pd.notna(xg_h) and pd.notna(xg_a):
                    h_sign, a_sign = ((1.0, -1.0) if sign > 0 else (-1.0, 1.0)) if hcap else (sign, sign)
                    values["luck_overperf"] = (float(xg_h) - float(ev_h)) * h_sign + (float(xg_a) - float(ev_a)) * a_sign
        projected.append(values)
        if projection_done % projection_interval == 0 or projection_done == projection_total:
            elapsed = time.perf_counter() - projection_started
            eta = elapsed * (projection_total / projection_done - 1)
            print(f"[{projection_done}/{projection_total}] {track} 盘口方向投影完成，耗时 {elapsed:.1f}s，预计剩余 {max(eta, 0):.1f}s", flush=True)
    for name in FEATURES[track]:
        table[name] = [row[name] for row in projected]
    if track == "live" and use_reference_states:
        # 历史 J1 复刻保留冻结版的开球代理，不得当作真实 T-20。
        from model.features.v32_new_features import build_s_tier_features
        event_rows = table[["match_id", "market", "direction", "line", "imp_1x2_h_prob",
                            "imp_1x2_d_prob", "imp_1x2_gap"]].copy()
        event_rows["league"] = event_rows["match_id"].map(matches.set_index("match_id")["league"])
        event_rows["kickoff_utc"] = event_rows["match_id"].map(matches.set_index("match_id")["kickoff_utc"])
        event_rows["mcat"] = event_rows["market"].map(MARKET_CATEGORY)
        event_rows = event_rows.rename(columns={"market": "market_key", "direction": "side_tag"})
        event_rows["kind"] = np.where(event_rows["market_key"].isin(HCAP_MARKETS), "hcap", "total")
        event_rows["is_half"] = event_rows["market_key"].astype(str).str.endswith("_half")
        event_rows["eff_line"] = [
            quote_cache[np.int64(mid)]["eff"].get(market, line if pd.notna(line) else np.nan)
            * (-1.0 if market in HCAP_MARKETS and side == "away" else 1.0)
            for mid, market, line, side in zip(event_rows["match_id"], event_rows["market_key"], event_rows["line"], event_rows["side_tag"], strict=True)
        ]
        as_of = matches.set_index("match_id")["kickoff_utc"].to_dict()
        event_features = build_s_tier_features(
            event_rows, None, db_path=DB_PATH, include_live_xi=True,
            as_of_utc={np.int64(mid): value for mid, value in as_of.items()},
            event_edge_only=False, _use_edge_cache=False,
        )
        for feature in (*LIVE_EDGE_FEATURES, *LIVE_XI_FEATURES):
            if feature in event_features.columns:
                table[feature] = event_features[feature].to_numpy(dtype=np.float64)
    return table


def _write_table(table: pd.DataFrame, track: str, path: Path) -> dict[str, Any]:
    table.to_parquet(path, index=False, engine="pyarrow")
    counts = table[list(FEATURES[track])].isna().mean().to_dict()
    return {"rows": len(table), "matches": int(table["match_id"].nunique()), "missing_rate": counts,
            "quote_semantic_rejections": table.attrs.get("quote_semantic_rejections", []),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}


def run(mode: str, track: str, *, strict_snapshots: Path | None = None,
        feature_tolerances: Path | None = None) -> None:
    started = time.perf_counter()
    tracks = ("early", "live") if track == "both" else (track,)
    tolerance_hash, thresholds = None, {}
    if feature_tolerances is not None:
        raw = feature_tolerances.read_bytes()
        thresholds = json.loads(raw)
        if mode != "smoke" or set(thresholds) != set(tracks) or any(not isinstance(x, dict) for x in thresholds.values()):
            raise ValueError("frozen feature tolerances must name exactly the requested smoke tracks")
        tolerance_hash = hashlib.sha256(raw).hexdigest()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    try:
        matches = _load_matches(conn)
        print(f"[0/{len(matches)}] 已验证 {len(matches):,} 场、{matches.league_id.nunique()} 个 league_id；开始 {mode}/{track}", flush=True)
        if track == "live_t20":
            if strict_snapshots is None or mode != "build":
                raise ValueError("strict T-20 requires --mode build and --strict-snapshots; cannot compare to J1")
            with strict_snapshots.open(encoding="utf-8") as source:
                strict = _strict_live_table(matches, (json.loads(line) for line in source))
            receipt = _write_table(strict, "live", OUT_DIR / "unified_live_t20_slim30.parquet")
            print(json.dumps({"clock": "live_t20", "source": str(strict_snapshots), **receipt,
                              "scope": "supplied_frozen_candidates", "training_acceptance": "NOT_VERIFIED",
                              "label_maturity": "floor_150min_proxy"}), flush=True)
            return
        if strict_snapshots is not None:
            raise ValueError("--strict-snapshots only applies to live_t20")
        if mode == "smoke":
            matches = matches.loc[(matches["domain"] == "big5") & matches["season"].isin(SMOKE_SEASONS)].copy()
            if set(matches.season) != set(SMOKE_SEASONS):
                raise RuntimeError("smoke BLOCKED: missing declared fixture season")
        tables, summaries, comparisons = {}, {}, {}
        for one_track in tracks:
            table = _base_table(conn, one_track, matches)
            rejected = table.attrs.get("quote_semantic_rejections", [])
            if not table.empty:
                table = _compute_features(conn, table, matches, one_track)
            table.attrs["quote_semantic_rejections"] = [
                {**item, "match_id": int(item["match_id"])} for item in rejected
            ]
            if mode == "smoke":
                try:
                    comparisons[one_track] = _compare_frozen(table, one_track, matches.match_id,
                                                              feature_tolerances=thresholds.get(one_track))
                except (OSError, ValueError, KeyError) as exc:
                    comparisons[one_track] = {"status": "BLOCKED", "reason": str(exc)}
            tables[one_track] = table
            if mode == "build":
                name = "unified_early1900_slim17.parquet" if one_track == "early" else "unified_live_slim30.parquet"  # 历史 J1 原路径不覆盖真实 T-20 表
                summaries[one_track] = {**_write_table(table, one_track, OUT_DIR / name),
                                        "clock": "early_1900" if one_track == "early" else "historical_j1_proxy"}
            else:
                summaries[one_track] = {"rows": len(table), "matches": int(table.match_id.nunique()) if len(table) else 0}
        if mode == "smoke":
            print(json.dumps({"smoke": summaries, "comparison": comparisons, "feature_tolerances_sha256": tolerance_hash}, ensure_ascii=False, indent=2), flush=True)
            reasons = [f"{key}: {item.get('reason', item['status'])}" for key, item in comparisons.items()
                       if item["status"] not in ("LABEL_KEY_PASS", "FEATURE_PARITY")]
            if reasons:
                raise RuntimeError("smoke BLOCKED: " + "; ".join(reasons))
        else:
            domains = {domain: int((matches.domain == domain).sum()) for domain in ("big5", "non_big5", "cup", "uefa", "national")}
            coverage = {key: _coverage_counts(table, domains) for key, table in tables.items()}
            league_coverage = {str(league_id): {"league": _canonical(league_id)[0], "domain": _canonical(league_id)[1],
                                                "matches": int((matches["league_id"] == league_id).sum())}
                               for league_id in sorted(LEAGUE_ID_TO_CANONICAL)}
            missing_by_domain = {one_track: {domain: table.loc[table.domain.eq(domain), list(FEATURES[one_track])].isna().mean().to_dict()
                                             for domain in domains} for one_track, table in tables.items()}
            quoted_matches = {one_track: int(table.match_id.nunique()) for one_track, table in tables.items()}
            manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "scope": {"matches": len(matches), "league_ids": int(matches.league_id.nunique()),
                         "season_distribution": matches.groupby("season").size().to_dict(), "domain_matches": domains},
                        "acceptance_status": "BLOCKED_FEATURE_COVERAGE",
                        "feature_computation_status": {
                            "all_domains": "Computed from read-only SQLite fixtures and current quote rows with a cutoff-ordered mature-history scan; xG and lineup source gaps remain null.",
                        },
                        "league_id_domain_coverage": league_coverage,
                        "unquoted_match_counts": {one_track: int(len(matches) - count) for one_track, count in quoted_matches.items()},
                        "tables": summaries, "coverage_domain_season_market_rows": coverage,
                        "feature_missing_rate_by_domain": missing_by_domain,
                        "big5_frozen_reconciliation": comparisons,
                        "permanent_gaps": list(PERMANENT_GAPS),
                        "excluded_quotes": [{"source": "titan_corner_overlay_20261220_nonbig5", "decision_snapshot_eligible": False,
                                             "reason": "仅 market_phase 证据，非可验证决策时点快照；严禁作为早盘或临场报价"}],
                        "environment": {"python": os.sys.version, "pandas": pd.__version__, "numpy": np.__version__},
                        "elapsed_seconds": time.perf_counter() - started}
            (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8-sig")
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "build"), required=True)
    parser.add_argument("--track", choices=("early", "live", "both", "live_t20"), default="both")
    parser.add_argument("--strict-snapshots", type=Path, help="冻结赛程/报价/逐特征可用时间的 JSONL")
    parser.add_argument("--feature-tolerances", type=Path, help="冻结 JSON：每轨逐列绝对误差上限，缺失掩码必须完全相同")
    args = parser.parse_args(argv)
    run(args.mode, args.track, strict_snapshots=args.strict_snapshots, feature_tolerances=args.feature_tolerances)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
