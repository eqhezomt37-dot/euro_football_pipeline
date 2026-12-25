"""M3-D0 全量只读审计、冻结候选隔离和既有 OOF 回放。由仓库根目录运行。"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import closing
from decimal import Decimal
import hashlib
from itertools import groupby
import json
from math import isfinite
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl

from dataprep.odds_expand import TOTAL_DEPENDENTS, TOTAL_MARKETS, _MARKETS, _decimal, _stamp, market_semantics
from products.settlement import settlement_pnl

PACK = Path("output/v4/kaggle_research_pack")
CONFIG = Path("configs/research_base_v1.yaml")
OUT = Path("artifacts/m3_d0_clean")
TRACKS = ("big5_early", "big5_live")
MARKETS = {value[0]: value[2] for key, value in _MARKETS.items() if key != "btts"}
RAW_KEYS = {key: value[0] for key, value in _MARKETS.items() if key != "btts"}
HCAP_TOTAL = dict(zip(
    ("asian_handicap", "asian_handicap_half", "corner_asian", "corner_asian_half", "card_asian"),
    ("goal_line", "goal_line_half", "corner_line", "corner_line_half", "card_line"), strict=True,
))
IDENTITY = ["match_id", "pair_id", "market_key", "side_tag", "line", "hk_odds"]
START = perf_counter()


def progress(step, detail, eta="待测"):
    print(f"[{step}] {detail} | 耗时 {perf_counter() - START:.1f}s | 预计剩余 {eta}", flush=True)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def quote_values(market, tick):
    # 保留源市场的方向顺序，绝不排序双边价格或改变盘口符号。
    line = tick.get("line") if market != "1x2" else None
    line = _decimal(line) if isinstance(line, str) else line
    prices = tuple(tick.get(side) for side in MARKETS[market])
    prices = tuple(_decimal(price) if isinstance(price, str) else price for price in prices)
    if not all(isinstance(price, (int, Decimal)) and not isinstance(price, bool) for price in prices):
        prices = ()
    return (line if isinstance(line, (int, Decimal)) and not isinstance(line, bool) and isfinite(line)
            else None), prices


def audit_slots(quotes, table, fid, season, groups, affected, evidence, observed, issues):
    """一个槽只含同一比赛、庄家、时间及阶段的报价。"""
    signatures = defaultdict(set)
    for source, slot, market, line, prices, temporal in quotes:
        if len(prices) == 2 and line is not None and isfinite(line) and all(isfinite(p) and p > 1 for p in prices):
            signatures[source, slot, line, prices].add(market)
    for source, slot, market, line, prices, temporal in quotes:
        malformed = not prices or (market != "1x2" and (line is None or not isfinite(line))) or any(
            not isfinite(p) or p <= 1 for p in prices
        )
        if malformed:
            issues[table, "malformed_line_or_decimal_price"] += 1
        peers = signatures.get((source, slot, line, prices), set()) - {market}
        # fixture_odds 的开盘/终盘阶段本身不能证明同刻，阶段重复只能作为线索。
        status, reason = market_semantics(market, line, prices, peers=peers if temporal else ())
        if malformed and status != "INVALID":
            status, reason = "INVALID", "malformed_line_or_decimal_price"
        if (market == "goal_line_half" and line == Decimal("0.25") and "asian_handicap_half" in peers
                and status == "PASS" and not temporal):
            status, reason = "SUSPECT", "half_goal_025_peer_match_phase_only"
        key = (table, source, season, market)
        groups[key]["quotes"] += 1
        groups[key][status] += 1
        if market in TOTAL_MARKETS and line is not None and line <= 0:
            groups[key][f"total_line_{line:g}"] += 1
        for peer in peers:
            groups[key][("same_time:" if temporal else "same_phase:") + peer] += 1
        if reason:
            groups[key][reason] += 1
        if status != "PASS":
            affected[(*key, status)].add(fid)
        if (fid, market) in observed and market != "1x2" and line is not None and len(prices) == 2:
            # 只留能与冻结原报价对接的非正常证据。Live 终盘由 fixture_odds closing 提供。
            sig = (fid, market, float(line), *(round(float(p) - 1., 12) for p in prices))
            half_probe = market in ("goal_line_half", "asian_handicap_half") and 0 <= line <= .25
            if sig in observed[fid, market] and (status != "PASS" or half_probe):
                evidence[sig].add((table, source, slot, status, reason))
        if status == "INVALID":
            affected["invalid_details"].add((table, source, season, market, fid, str(slot),
                                             float(line) if line is not None else None, reason))


def scan_odds(conn, observed):
    groups, affected, evidence, issues = defaultdict(Counter), defaultdict(set), defaultdict(set), Counter()
    total = conn.execute("SELECT count(*) FROM fixture_odds_history").fetchone()[0]
    cursor = conn.execute("""
        SELECT h.fixture_id, h.market, h.bookmaker, h.ticks_json, f.season, h.tick_count, h.is_complete
        FROM fixture_odds_history h LEFT JOIN fixtures f USING (fixture_id)
        ORDER BY h.fixture_id, h.market, h.bookmaker
    """)
    started, scanned = perf_counter(), 0
    for fid, records in groupby(cursor, key=lambda row: row[0]):
        quotes = []
        for _, raw_market, bookmaker, raw, season, tick_count, complete in records:
            scanned += 1
            if scanned % 40000 == 0:
                progress("1/5", f"历史轨迹 {scanned:,}/{total:,}", f"{(perf_counter()-started)*(total-scanned)/scanned:.0f}s")
            if raw_market not in RAW_KEYS:
                continue
            market = RAW_KEYS[raw_market]
            try:
                ticks = json.loads(raw, parse_float=Decimal)
                if isinstance(ticks, dict):
                    ticks = ticks.get("data", ticks).get("ticks")
            except (TypeError, ValueError, AttributeError):
                ticks = None
            if not isinstance(ticks, list):
                issues["fixture_odds_history", "malformed_payload"] += 1
                continue
            if tick_count != len(ticks):
                issues["fixture_odds_history", "declared_tick_count_mismatch"] += 1
            if not complete:
                issues["fixture_odds_history", "incomplete_trajectory"] += 1
            for tick in ticks:
                if not isinstance(tick, dict):
                    issues["fixture_odds_history", "malformed_tick"] += 1
                    continue
                at = _stamp(tick.get("recorded_at"))
                if at is None:
                    issues["fixture_odds_history", "unverifiable_tick_time"] += 1
                line, prices = quote_values(market, tick)
                source = str(tick.get("bookmaker") or bookmaker).casefold()
                # 无时钟 tick 逐行独立，避免缺时间互相制造精确重复。
                slot = at.isoformat() if at is not None else f"unknown:{len(quotes)}"
                quotes.append((source, slot, market, line, prices, at is not None))
        audit_slots(quotes, "fixture_odds_history", fid, season or "unknown", groups, affected, evidence, observed, issues)

    for table, sql in (
        ("fixture_odds", "SELECT o.fixture_id, f.season, '5Dollar/Bet365', NULL, o.bet365_json FROM fixture_odds o LEFT JOIN fixtures f USING (fixture_id)"),
        ("odds_snapshots", "SELECT fixture_id, season, source || '/' || bookmaker, collected_at, odds_json FROM odds_snapshots"),
    ):
        for fid, season, source, at, raw in conn.execute(sql):
            try:
                odds = json.loads(raw, parse_float=Decimal)
            except (TypeError, ValueError):
                odds = None
            if not isinstance(odds, dict):
                issues[table, "malformed_payload"] += 1
                continue
            quotes = []
            for market, phases in odds.items():
                if market not in MARKETS or not isinstance(phases, dict):
                    continue
                for phase, tick in phases.items():
                    if isinstance(tick, dict):
                        line, prices = quote_values(market, tick)
                        # collected_at 证明采集时点，但不能证明各市场源报价同刻。
                        stamp = _stamp(tick.get("recorded_at") or tick.get("opened_at"))
                        slot = (f"{phase}:{stamp.isoformat()}" if stamp else phase)
                        quotes.append((source, slot, market, line, prices, stamp is not None))
            audit_slots(quotes, table, np.int64(fid), season or "unknown", groups, affected, evidence, observed, issues)
    invalid = affected.pop("invalid_details", set())
    return {
        "by_market_season_source": [
            dict(table=t, source=src, season=s, market_key=m, **stats,
                 invalid_matches=len(affected[t, src, s, m, "INVALID"]),
                 suspect_matches=len(affected[t, src, s, m, "SUSPECT"]))
            for (t, src, s, m), stats in sorted(groups.items())
        ],
        "structural_diagnostics": {f"{t}.{k}": v for (t, k), v in sorted(issues.items())},
        "invalid_matches": {t: len({row[4] for row in invalid if row[0] == t})
                            for t in ("fixture_odds_history", "fixture_odds", "odds_snapshots")},
        "confirmed_semantic_matches": {t: len({row[4] for row in invalid if row[0] == t and
                                              row[-1] != "malformed_line_or_decimal_price"})
                                       for t in ("fixture_odds_history", "fixture_odds", "odds_snapshots")},
        "invalid_quote_slots": [dict(zip(
            ("table", "source", "season", "market_key", "match_id", "slot", "line", "reason"),
            (*row[:4], int(row[4]), *row[5:]), strict=True)) for row in sorted(invalid, key=str)],
    }, evidence


def profile(conn, table, *, groups=(), **checks):
    keys = ", ".join(groups)
    prefix = f"{keys}, " if keys else ""
    metrics = ", ".join(f"count(CASE WHEN {expr} THEN 1 END) AS {name}" for name, expr in checks.items())
    suffix = f" GROUP BY {keys} ORDER BY {keys}" if keys else ""
    cursor = conn.execute(f"SELECT {prefix}count(*) AS rows{', ' + metrics if metrics else ''} FROM {table}{suffix}")
    return [dict(zip((col[0] for col in cursor.description), row, strict=True)) for row in cursor]


def quality_matrix(conn, lottery, odds):
    """缺失、代理与规则错误分别计数，极端值用于复核。"""
    stats = {}
    fields = [f"{side}_{metric}" for metric in ("goals", "corners", "yellows", "reds") for side in ("home", "away")]
    half = {f"{side}_{metric}": f"CASE WHEN json_valid(raw_json) THEN json_extract(raw_json,'$.{metric}.half_{side}') END"
            for metric in ("goals", "corners") for side in ("home", "away")}
    stats["D01"] = {"fixtures": profile(conn, "fixtures", groups=("season", "status"), **{
        **{f"missing_{c}": f"{c} IS NULL" for c in fields},
        **{f"invalid_{c}": f"{c} < 0 OR {c} != cast({c} as integer)" for c in fields},
        **{f"missing_half_{c}": f"({expr}) IS NULL" for c, expr in half.items()},
        **{f"suspect_half_{c}": f"({expr}) < 0 OR ({expr}) > {c}" for c, expr in half.items()},
        "score_0_0": "home_goals=0 AND away_goals=0", "high_goals_suspect": "home_goals+away_goals>=10",
        "high_corners_suspect": "home_corners+away_corners>=25", "high_cards_suspect": "home_yellows+away_yellows+home_reds+away_reds>=12",
        "invalid_team_identity": "home_id=away_id OR fixture_id<=0", "invalid_kickoff": "julianday(kickoff_utc) IS NULL",
    }), "scope": "90-minute columns; missing finished stats are coverage gaps; high counts require corroboration"}
    stats["D02"] = {"fixture_odds": profile(conn, "fixture_odds o LEFT JOIN fixtures f USING (fixture_id)",
        groups=("f.season",), orphan_fixture="f.fixture_id IS NULL", missing="bet365_json IS NULL",
        malformed="bet365_json IS NOT NULL AND NOT json_valid(bet365_json)"),
        "scope": "Bet365 archive phases are historical proxies; sampled time is not source quote time"}
    stats["D03"] = {"fixture_odds_history": profile(conn, "fixture_odds_history h LEFT JOIN fixtures f USING (fixture_id)",
        groups=("f.season", "h.market", "h.bookmaker"), orphan_fixture="f.fixture_id IS NULL",
        incomplete="is_complete!=1 OR is_complete IS NULL", empty_track="tick_count=0",
        after_kickoff_max="julianday(max_recorded_at)>=julianday(kickoff_utc)",
        inverted_range="julianday(max_recorded_at)<julianday(min_recorded_at)"),
        "scope": "post-kickoff timestamps require phase separation; recorded_at is not availability"}
    stats["D04"] = {"odds_snapshots": profile(conn, "odds_snapshots", groups=("season", "source", "bookmaker"),
        malformed="odds_json IS NULL OR NOT json_valid(odds_json)",
        invalid_clock="julianday(collected_at) IS NULL OR julianday(kickoff_utc) IS NULL",
        post_kickoff="julianday(collected_at)>=julianday(kickoff_utc)",
        available_at_t20="julianday(collected_at)<=julianday(kickoff_utc, '-20 minutes')"),
        "scope": "real capture coverage by season; Late capture is ineligible at T-20"}
    stats["D05"] = {"lineup_snapshots": profile(conn, "lineup_snapshots", groups=("season", "source"),
        malformed="payload IS NULL OR NOT json_valid(payload)",
        confirmed_both="CASE WHEN json_valid(payload) THEN json_extract(payload,'$.home.confirmed')=1 AND json_extract(payload,'$.away.confirmed')=1 END",
        non_eleven_starters_suspect="CASE WHEN json_valid(payload) THEN json_array_length(payload,'$.home.starters')!=11 OR json_array_length(payload,'$.away.starters')!=11 END",
        invalid_clock="julianday(collected_at) IS NULL OR julianday(kickoff_utc) IS NULL",
        available_at_t20="julianday(collected_at)<=julianday(kickoff_utc, '-20 minutes')",
        post_kickoff="julianday(collected_at)>=julianday(kickoff_utc)"),
        "scope": "missing lineup coverage and availability are separate"}
    stats["D06"] = {"tm_coach_tenures": profile(conn, "tm_coach_tenures",
        missing_start="start_date IS NULL OR start_date=''", open_end="end_date IS NULL OR end_date=''",
        inverted_dates="julianday(end_date)<julianday(start_date)", negative_matches="matches<0",
        invalid_ppg="ppg<0 OR ppg>3", missing_ppg="ppg IS NULL"),
        "overlap_pairs_suspect": conn.execute("""SELECT count(*) FROM tm_coach_tenures a JOIN tm_coach_tenures b
            ON a.tm_club_id=b.tm_club_id AND a.rowid<b.rowid AND a.coach_id!=b.coach_id
            AND julianday(a.start_date)<julianday(coalesce(nullif(b.end_date,''),'9999-12-31'))
            AND julianday(b.start_date)<julianday(coalesce(nullif(a.end_date,''),'9999-12-31'))""").fetchone()[0],
        "scope": "overlaps may be interim or co-coaching and require review"}
    stats["D07"] = {"fd_matches": profile(conn, "fd_matches", groups=("season", "league"),
        missing_half="hthg IS NULL OR htag IS NULL", missing_ft="fthg IS NULL OR ftag IS NULL",
        invalid_score="min(hthg,htag,fthg,ftag)<0 OR hthg>fthg OR htag>ftag",
        missing_corners="hc IS NULL OR ac IS NULL", missing_cards="hy IS NULL OR ay IS NULL OR hr IS NULL OR ar IS NULL",
        missing_closing="b365ch IS NULL OR b365cd IS NULL OR b365ca IS NULL",
        invalid_closing="b365ch<=1 OR b365cd<=1 OR b365ca<=1"),
        "scope": "football-data results and archive prices; no inferred quote availability"}
    stats["D08"] = {
        "elo_national_teams": profile(conn, "elo_national_teams", missing="current_elo IS NULL", invalid="current_rank<=0"),
        "elo_national_matches": profile(conn, "elo_national_matches", groups=("year",),
            missing_pre="team1_elo_pre IS NULL OR team2_elo_pre IS NULL",
            invalid="team1_code=team2_code OR score1<0 OR score2<0"),
        "elo_club_ratings": profile(conn, "elo_club_ratings", groups=("source",),
            missing="elo IS NULL", invalid_date="julianday(snapshot_date) IS NULL", invalid_rank="rank<=0"),
        "scope": "historical Elo snapshot dates and lottery capture times have different availability semantics",
    }
    lottery_checks = {
        "jc_matches": {"cancelled": "is_cancel=1", "missing_score": "home_goals IS NULL OR away_goals IS NULL", "invalid_score": "home_goals<0 OR away_goals<0"},
        "jc_odds_history": {"invalid_decimal": "h<=1 OR d<=1 OR a<=1", "missing_time": "update_time_bjt IS NULL"},
        "jc_onsale_snapshots": {"missing_time": "snapshot_time_bjt IS NULL", "missing_had": "had_h IS NULL OR had_d IS NULL OR had_a IS NULL"},
        "zc_issues": {"invalid_result_length": "draw_result IS NOT NULL AND length(replace(trim(draw_result),' ',''))!=14",
                      "cancelled_or_wildcard_slots": "instr(draw_result,'*')>0", "missing_result": "draw_result IS NULL"},
        "zc_issue_matches": {"invalid_slot": "match_num<1 OR match_num>14", "invalid_score": "home_goals<0 OR away_goals<0", "missing_score": "home_goals IS NULL OR away_goals IS NULL"},
        "zc_onsale_issues": {"inverted_sale": "julianday(sale_begin_time)>julianday(sale_end_time)"},
        "zc_onsale_matches": {"invalid_slot": "match_num<1 OR match_num>14"},
        "lottery_fixture_bridge": {"unverified_score": "score_verified IS NOT 1", "invalid_fixture_id": "main_fixture_id<=0"},
        "jc_ttg_history": {"missing_time": "update_time_bjt IS NULL"},
        "jc_extra_odds_raw": {"invalid_json": "NOT json_valid(ttg_list_json) OR NOT json_valid(hafu_list_json) OR NOT json_valid(crs_list_json)"},
    }
    stats["D08"]["lottery"] = {t: profile(lottery, t, **checks) for t, checks in lottery_checks.items()}
    for contract, table in (("D02", "fixture_odds"), ("D03", "fixture_odds_history"), ("D04", "odds_snapshots")):
        stats[contract]["confirmed_invalid_matches"] = odds["invalid_matches"][table]
        stats[contract]["market_quality_breakdown"] = "odds.by_market_season_source"
    return stats

def pair_quotes(frame):
    """冻结包的客队让盘是选边盘口，统一用主队侧与双边赔率回连。"""
    columns = ["match_id", "pair_id", "market_key", "side_tag", "line", "hk_odds", "quote_bookmaker", "quote_timing"]
    if "quote_time" in frame.columns:
        columns.append("quote_time")
    selected = frame.filter(pl.col("market_key").is_in(MARKETS.keys())).select(columns).sort("pair_id", maintain_order=True)
    for _, records in groupby(selected.iter_rows(named=True), key=lambda r: r["pair_id"]):
        rows = {r["side_tag"]: r for r in records}
        name = next(iter(rows.values()))["market_key"]
        sides = MARKETS[name]
        if len(sides) != 2 or not all(s in rows for s in sides):
            continue
        a, b = (rows[s] for s in sides)
        if a["line"] is not None and a["hk_odds"] is not None and b["hk_odds"] is not None:
            key = (a["match_id"], name, a["line"], round(a["hk_odds"], 12), round(b["hk_odds"], 12))
            yield key, a


def clean_pack(track, frame, evidence):
    roots, lineage = {}, {}
    stats = Counter()
    pairs = dict(pair_quotes(frame))
    totals = {(fid, market): (line, row) for (fid, market, line, _, _), row in pairs.items()
              if market in TOTAL_MARKETS}
    hcaps = {(fid, market): line for (fid, market, line, _, _) in pairs if market == "asian_handicap_half"}
    for key, row in pairs.items():
        fid, market, line, first, second = key
        clock = row.get("quote_time")
        source = str(row["quote_bookmaker"]).casefold()
        proof = []
        for table, bm, slot, status, reason in sorted(evidence.get(key, ()), key=str):
            if clock is not None:
                applies = table == "fixture_odds_history" and source == bm and slot == clock.isoformat()
            else:
                applies = (track == "big5_live" and table == "fixture_odds"
                           and bm.casefold().endswith("/" + source) and slot.split(":")[0] == "closing")
            if applies and status != "PASS":
                proof.append((status, reason, f"{table}/{bm}/{slot}"))
        if proof:
            chosen = min(proof)
            roots[(fid, market)] = chosen
        if market in HCAP_TOTAL:
            companion = totals.get((fid, HCAP_TOTAL[market]))
            same_slot = companion is not None and (
                companion[1].get("quote_time") or companion[1]["quote_timing"]) == (clock or row["quote_timing"])
            if not same_slot:
                stats[f"{market}:missing_paired_snapshot_total"] += 1
            elif clock is None:
                stats[f"{market}:same_phase_only_total"] += 1
            if companion is not None and companion[0] == 0:
                stats[f"{market}:zero_total_at_selected_phase"] += 1
    for (fid, market), (half_line, half_row) in totals.items():
        if market != "goal_line_half" or half_line is None or half_line <= 0:
            continue
        full_total = totals.get((fid, "goal_line"))
        hcap_half = hcaps.get((fid, "asian_handicap_half"))
        src_tag = f"frozen/{half_row['quote_timing']}/{half_row['quote_bookmaker']}"
        if full_total is not None and full_total[0] is not None and full_total[0] >= 1.5 and half_line <= 0.25:
            roots[(fid, market)] = ("INVALID", "impossible_half_goal_vs_full_total", src_tag)
        elif hcap_half is not None and half_line < abs(hcap_half):
            roots[(fid, market)] = ("INVALID", "half_goal_below_handicap_magnitude", src_tag)

    columns = [*IDENTITY, "season", "kind", "unit", "price_origin", "quote_timing", "quote_bookmaker"]
    if "source_quote_ids" in frame.columns:
        columns.extend(["source_quote_ids", "quote_time"])
    records = []
    for index, row in enumerate(frame.select(columns).iter_rows(named=True)):
        fid, market, line, hk = (row[k] for k in ("match_id", "market_key", "line", "hk_odds"))
        status, reason = market_semantics(market, line, (hk,), kind=row["kind"], price_floor=0.)
        source = f"frozen/{row['quote_timing']}/{row['quote_bookmaker']}"
        root = roots.get((fid, market))
        if status == "INVALID":
            roots[(fid, market)] = (status, reason, root[2] if root else source)
        if root is not None and (status != "INVALID" or root[0] == "INVALID"):
            status, reason, source = root
        if status != "PASS":
            records.append((index, status, reason, source))

    # 传播只沿实际选中的源报价；早盘须有源 ID，Live 终盘由冻结构建器以同场 closing 输入推导。
    for (fid, total), (status, reason, source) in roots.items():
        if total in TOTAL_DEPENDENTS and reason != "extreme_low_water":
            for child in TOTAL_DEPENDENTS[total]:
                lineage[fid, child] = (status, reason, source, total)

    if lineage:
        children = frame.with_row_index("_row").filter(pl.col("market_key").is_in(
            [k for values in TOTAL_DEPENDENTS.values() for k in values]
        ) & pl.col("line").is_not_null() & pl.col("price_origin").eq("model_derived"))
        for row in children.select("_row", *columns).iter_rows(named=True):
            parent = lineage.get((row["match_id"], row["market_key"]))
            if parent is None:
                continue
            status, reason, source, total = parent
            if track == "big5_early":
                companion = totals.get((row["match_id"], total))
                stamp = companion[1].get("quote_time") if companion else None
                proven = stamp is not None and f"{row['match_id']}:{total}:{stamp.isoformat()}" in (row.get("source_quote_ids") or [])
            else:
                proven = row["quote_timing"] == "closing_proxy"
            if proven:
                records.append((row["_row"], status, "direct_dependency:" + reason, f"{total}/{source}"))
                stats[f"{status}:{total}->{row['market_key']}"] += 1
    # 同一行可同时命中低水与传播。优先确定污染，其次保留根因更明确的血缘。
    tags = (pl.DataFrame(records, schema={"_row": pl.UInt32, "status": pl.String, "reason": pl.String,
                                        "upstream_root_cause": pl.String}, orient="row")
            .with_columns(pl.col("reason").str.starts_with("direct_dependency:").alias("_propagated"))
            .sort(["_row", "status", "_propagated"], descending=[False, False, True])
            .unique("_row", keep="first", maintain_order=True).drop("_propagated"))
    ordered = frame.with_row_index("_row")
    invalid = tags.filter(pl.col("status") == "INVALID").select("_row")
    clean = ordered.join(invalid, on="_row", how="anti", maintain_order="left").drop("_row")
    ledger = ordered.select("_row", *columns).join(tags, on="_row", how="inner", maintain_order="left")
    pnl = settlement_pnl(ledger["unit"].to_numpy(), ledger["hk_odds"].to_numpy())
    ledger = ledger.drop("_row").with_columns(pl.lit(track).alias("track"),
        pl.Series("water_pnl", pnl, nan_to_null=True))
    return clean, ledger, dict(sorted(stats.items()))


def descriptive(frame):
    features = ["line", "hk_odds", "eff_line", "unit", "line_adv", "water_edge_eff", "mkt_water_skew", "xm_cor_to_goal", "xm_half_cor_ratio"]
    base = {"rows": frame.height, "matches": frame["match_id"].n_unique(),
            "quoted_rows": frame.filter(pl.col("hk_odds").is_not_null()).height,
            "quote_coverage": frame["hk_odds"].is_not_null().mean()}
    if "opening_covered" in frame.columns:
        base["opening_coverage"] = frame["opening_covered"].mean()
    base["features"] = {key: frame.select(
        pl.col(key).filter(pl.col(key).is_finite()).len().alias("finite"),
        pl.col(key).filter(pl.col(key).is_finite()).mean().alias("mean"),
        *[pl.col(key).filter(pl.col(key).is_finite()).quantile(q).alias(label)
          for q, label in ((.01, "p01"), (.5, "p50"), (.99, "p99"))]
    ).row(0, named=True) for key in features}
    return base


def oof_comparison(track, clean, original):
    from sklearn.metrics import log_loss
    from scripts import eval_m3_batch3 as batch
    from scripts.eval_m3_batch4 import ordered_rps

    keys = ["match_id", "market_key", "side_tag", "line"]
    watch = frozenset(batch.ev.read_json(batch.ev.ACTIVE)["watchlist_only_markets"])
    clean_keys = clean.select(keys).drop_nulls().to_pandas()
    original_keys = original.select(keys).drop_nulls().to_pandas()
    names = ("C1", "B1_03_lgbm_5STATE", "ENS_LGBM_XGB_5STATE_EV")
    result = {}
    for name in names:
        if name == names[-1]:
            members = [batch.load_experiment(batch.DEFAULT_B3, batch.DEFAULT_BATCH1, batch.DEFAULT_SIX, track, member)
                       for member in batch.ENSEMBLES[name]]
            left, right = batch.ev._aligned(members[0][0], members[1][0])
            frame = left.copy()
            frame[batch.ev.MASS] = (left[batch.ev.MASS] + right[batch.ev.MASS]) / 2.
            frame["ev_unit"] = frame[batch.ev.MASS].to_numpy() @ batch.ev.STATES
            frame["prob_unb"] = frame[batch.ev.MASS[2:]].sum(axis=1)
            source = [receipt for _, receipt in members]
            published = Path("artifacts/m3_batch3_eval") / f"{track}_{name}.parquet"
            published_keys = ["window_id", *keys]
            reference = pl.read_parquet(published, columns=[*published_keys, "ev_unit", "prob_unb"]).to_pandas()
            aligned = frame.merge(reference, on=published_keys, how="outer", validate="one_to_one", suffixes=("", "_published"))
            for score_col in ("ev_unit", "prob_unb"):
                batch.close_scores(aligned[score_col], aligned[f"{score_col}_published"], score_col)
            source.append({"path": str(published), "sha256": sha(published), "verified_published_scores": True})
        else:
            frame, source = batch.load_experiment(batch.DEFAULT_B3, batch.DEFAULT_BATCH1, batch.DEFAULT_SIX, track, name)
        for ids in (original_keys, clean_keys):
            if ids.duplicated(keys).any():
                raise ValueError("冻结包候选键重复")
        joined = frame.merge(original_keys.assign(in_original=True), on=keys, how="left", validate="many_to_one")
        if not joined["in_original"].eq(True).all():
            raise ValueError(f"{track}/{name} OOF 含冻结包外候选")
        kept = frame.merge(clean_keys.assign(retained=True), on=keys, how="left", validate="many_to_one").retained.eq(True)
        score = "prob_unb" if name == "C1" else "ev_unit"
        row = {"source": source, "removed_oof_rows": int((~kept).sum())}
        for label, pool in (("before", frame), ("after", frame.loc[kept].copy())):
            metrics, _ = batch.score_books(pool, track, score, watch)
            metrics["prediction"]["unb_log_loss"] = log_loss(pool.y_unb, pool.prob_unb, labels=[0, 1])
            if score == "ev_unit":
                p = pool[batch.ev.MASS].to_numpy(dtype=np.float64)
                y = np.searchsorted(batch.ev.STATES, pool.unit.to_numpy())
                metrics["prediction"]["five_state_log_loss"] = log_loss(y, p, labels=list(range(5)))
                metrics["prediction"]["five_state_rps"] = ordered_rps(p, pool.unit.to_numpy())
            else:
                metrics["prediction"]["binary_rps"] = float(((pool.prob_unb - pool.y_unb)**2).mean())
                metrics["prediction"]["five_state_rps"] = None
            row[label] = metrics
        delta = {}
        for category, metrics in (
            ("prediction", ("unb_log_loss", "binary_rps", "five_state_log_loss", "five_state_rps")),
            ("top25", ("units", "water_pnl")), ("causal", ("unit_max_daily_drawdown",)),
        ):
            before, after = (row[side]["prediction"] if category == "prediction" else
                             row[side]["selection"][category] for side in ("before", "after"))
            delta[category] = {k: after[k] - before[k] for k in metrics
                               if after.get(k) is not None and before.get(k) is not None}
        row["delta_after_minus_before"] = delta
        result[name] = row
        progress("4/5", f"{track} {name} 已回放")
    return result


def main():
    import yaml

    files = {track: PACK / f"{track}_dev.parquet" for track in TRACKS}
    original_sha = {str(p): sha(p) for p in (*files.values(), CONFIG)}
    with CONFIG.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    for track, path in files.items():
        if original_sha[str(path)] != config["tracks"][track]["data_sha256"]:
            raise ValueError(f"{track} SHA256 与 RB v1 冻结配置不一致")
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "rb_v1_clean"
    dest.mkdir(exist_ok=True)
    progress("0/5", "冻结指纹已确认，开始全量只读扫描")
    frames = {track: pl.read_parquet(path) for track, path in files.items()}
    observed = defaultdict(set)
    for frame in frames.values():
        assert frame.schema["match_id"] == pl.Int64
        for key, _ in pair_quotes(frame):
            observed[key[:2]].add(key)
    with closing(sqlite3.connect("file:data/europe_football.sqlite3?mode=ro", uri=True)) as conn:
        odds, evidence = scan_odds(conn, observed)
        with closing(sqlite3.connect("file:data/jingcai_lottery.sqlite3?mode=ro", uri=True)) as lottery:
            matrix = quality_matrix(conn, lottery, odds)
    report = {"quality_matrix": matrix, "odds": odds,
              "quality_contract_scope": "M3-D0 D01-D08 table audit, independent of archived V4 decision numbering",
              "source_databases": ["file:data/europe_football.sqlite3?mode=ro", "file:data/jingcai_lottery.sqlite3?mode=ro"],
              "historic_live_clock": "closing/J1 historical proxy; no true T-20 claim",
              "downstream_dependency_ledger": {}}
    write_json(OUT / "d0_global_quality_audit.json", report)
    progress("1/5", "原始数据库质量矩阵已落盘")

    outputs, comparison, manifest = {}, {}, {"original_sha256": original_sha, "tracks": {}}
    with TemporaryDirectory(dir=dest) as temporary:
        for track, frame in frames.items():
            cleaned, ledger, diagnosis = clean_pack(track, frame, evidence)
            repeated, repeated_ledger, _ = clean_pack(track, frame, evidence)
            fixed_point, _, _ = clean_pack(track, cleaned, evidence)
            assert cleaned.equals(fixed_point)
            outputs[track] = (cleaned, ledger, repeated_ledger)
            name = f"{track}_dev_clean.parquet"
            for data, path in ((cleaned, dest / name), (repeated, Path(temporary) / name)):
                data.write_parquet(path)
            digest = sha(dest / name)
            assert digest == sha(Path(temporary) / name)
            counts = (ledger.group_by("status", "reason", "market_key", "season", "quote_bookmaker")
                      .agg(pl.len().alias("rows"), pl.col("match_id").n_unique().alias("matches"))
                      .sort("status", "reason", "market_key", "season", "quote_bookmaker").to_dicts())
            manifest["tracks"][track] = {
                "file": name, "sha256": digest, "before_rows": frame.height, "after_rows": cleaned.height,
                "affected_matches": ledger.group_by("status").agg(pl.col("match_id").n_unique().alias("matches")).sort("status").to_dicts(),
                "quarantine_by_market_season_source": counts, "dependency_diagnostics": diagnosis,
            }
            salts = ["season", "market_key"]
            invalid = ledger.filter(pl.col("status") == "INVALID").group_by(salts).len(name="removed")
            rates = (frame.group_by(salts).len(name="before").join(invalid, on=salts, how="left")
                     .with_columns(pl.col("removed").fill_null(0)).with_columns(
                         (pl.col("removed") / pl.col("before")).alias("isolation_rate")).sort(salts).to_dicts())
            low_probe = ledger.filter(pl.col("market_key").is_in(["home_goal_h1", "away_goal_h1"]) & pl.col("hk_odds").eq(.08))
            probe_sources = []
            probe_ids = low_probe["match_id"].unique()
            for sig, _ in pair_quotes(frame.filter(pl.col("match_id").is_in(probe_ids.implode()) &
                                                   pl.col("market_key").is_in(("goal_line_half", "asian_handicap_half")))):
                probe_sources.append({"match_id": sig[0], "market_key": sig[1], "line": sig[2],
                                      "ordered_hk_prices": list(sig[3:]),
                                      "upstream_evidence": sorted(evidence.get(sig, ()), key=str)})
            report["downstream_dependency_ledger"][track] = {
                "direct_dependencies": TOTAL_DEPENDENTS, "counts": diagnosis,
                "low_008_probe": low_probe.select(*IDENTITY, "status", "reason", "upstream_root_cause").to_dicts(),
                "low_008_upstream_clock_evidence": probe_sources,
                "rows": counts,
            }
            report["downstream_dependency_ledger"][track]["frozen_total_distribution"] = (
                frame.filter(pl.col("kind").is_in(("total", "team_total")))
                .group_by("kind", "market_key", "season", "quote_bookmaker")
                .agg(pl.len().alias("rows"), (pl.col("line") < 0).sum().alias("negative"),
                     (pl.col("line") == 0).sum().alias("zero"), pl.col("line").null_count().alias("missing"))
                .sort("kind", "market_key", "season", "quote_bookmaker").to_dicts())
            comparison[track] = {"before": descriptive(frame), "after": descriptive(cleaned), "by_market_season": rates}
            progress("2/5", f"{track} 已清洗，隔离 {frame.height - cleaned.height:,} 行")
        ledger_name = "quarantine_ledger.parquet"
        for i, directory in ((1, dest), (2, Path(temporary))):
            pl.concat([result[i] for result in outputs.values()], how="diagonal_relaxed").write_parquet(directory / ledger_name)
        ledger_sha = sha(dest / ledger_name)
        assert ledger_sha == sha(Path(temporary) / ledger_name)
    assert original_sha == {str(p): sha(p) for p in (*files.values(), CONFIG)}
    manifest.update(idempotent_verified=True, quarantine_ledger_sha256=ledger_sha,
                    original_sha256_after={str(p): sha(p) for p in (*files.values(), CONFIG)})
    write_json(dest / "manifest.json", manifest)
    write_json(OUT / "d0_global_quality_audit.json", report)
    progress("3/5", "清洗资产、隔离账本及两次 SHA256 已核验")

    for track, frame in frames.items():
        comparison[track]["oof"] = oof_comparison(track, outputs[track][0], frame)
    write_json(OUT / "before_after_comparison.json", comparison)
    progress("5/5", "全量复核完成", "0s")


if __name__ == "__main__":
    main()

