"""Read-only provider last-tick historical replay. Never treats backfill as a live capture."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from core.unified_quotes import (CORNER_AH_FULL_BACKFILL, CORNER_AH_STRICT_5D, MARKETS, NATIVE, T20,
                                 read_quotes as _read_quotes, read_early_anchor_quotes as _read_early,
                                 stable, tick, utc)
from app.v4_raw_wave import EXPECTED, markets

assert set(MARKETS.values()) - {"1x2"} == set(NATIVE) and len(NATIVE) == 9 and len(EXPECTED) == 20
COHORT = ("2022-23","2023-24","2024-25","2025-26")
COHORT_7S = ("2019-20","2020-21","2021-22",*COHORT)
DEV = COHORT[1:]
STRESS = "2026-27"
MISSING = "UNKNOWN"


def parents(key, q):
    if key in NATIVE:return (key,)
    if key=="corner_asian_half":return tuple(p for p in ("corner_asian","corner_line","corner_line_half") if p in q)
    if key not in EXPECTED:raise ValueError("unknown market "+key)
    _,family,half=key.split("_")
    if family=="goal":return ("goal_line_half","asian_handicap_half") if half=="h1" else ("goal_line","asian_handicap")
    if family=="card":return ("card_line","card_asian")
    if half=="ft":return ("corner_line","corner_asian")
    return tuple(p for p in ("corner_line_half","corner_asian","corner_line") if p in q)


def read_quotes_v3(db, cuts, *, corner_ah_policy=CORNER_AH_STRICT_5D):
    quotes, counters, audit = _read_quotes(db, cuts, mode=T20, corner_ah_policy=corner_ah_policy)
    return {fid: {key: (quote.recorded_at, quote.values, quote.bookmaker, quote.price_kind)
                  for key, quote in rows.items()} for fid, rows in quotes.items()}, counters, audit


def read_quotes(db, cuts, *, corner_ah_policy=CORNER_AH_STRICT_5D):
    """兼容旧二元报价结构；来源感知调用方使用 read_quotes_v3。"""
    quotes, counters, audit = _read_quotes(db, cuts, mode=T20, corner_ah_policy=corner_ah_policy)
    legacy = {fid: {key: (quote.recorded_at, quote.values) for key, quote in rows.items()}
              for fid, rows in quotes.items()}
    return legacy, counters, audit


def read_early_quotes(db, cuts):
    return _read_early(db, cuts)


def quote_map(q):
    # Repository quote extractor calls this slot "closing"; the injected value is ONLY the cutoff-filtered tick.
    return {k:{"closing":v[1]} for k,v in q.items()}


def universe(fid,q,*,early_quotes=None,decision_at=None):
    rows=[]
    for r in markets(quote_map(q)):
        k=r["market_key"];ps=parents(k,q)
        if not ps or any(p not in q for p in ps):raise ValueError("untraceable parent of "+k)
        if NATIVE.get(k,"team_total")!="hcap" and k!="corner_asian_half" and r["line"]<=0:continue
        proxy=any(len(q[p])>3 and q[p][3]=="titan_close_backfill" for p in ps)
        stamps={p:(q[p][0].isoformat() if q[p][0] is not None else None) for p in ps};hashes={p:stable(q[p][1]) for p in ps}
        native_parent = ps[0]
        info = q[native_parent]
        bookmaker = (info[2] if len(info) > 2 else "Bet365") if r["price_origin"] == "observed" else "model_derived"
        kind = (("observed_tick" if len(info) <= 3 or info[3] == "observed" else info[3])
                if r["price_origin"] == "observed" else "model_derived")
        parent = q.get("corner_asian")
        crown = bool("corner_asian" in ps and parent and len(parent) > 2 and parent[2] == "Titan_Crown")
        early = (early_quotes or {}).get(fid, {}).get(native_parent)
        early_values = early.values if hasattr(early, "values") else (early[1] if early is not None else None)
        age = np.nan
        line_delta = water_delta = np.nan
        if decision_at is not None and kind == "observed_tick":
            age = (pd.Timestamp(decision_at) - pd.Timestamp(info[0])).total_seconds() / 60.0
        if early_values is not None and kind == "observed_tick":
            ev = early_values
            if "line" in ev and "line" in info[1] and np.isfinite(ev["line"]):
                line_delta = (float(info[1]["line"]) - float(ev["line"])) * (1 if r["side"] in ("home", "over") else -1)
            # 对称化隐含概率差，确保同一市场两侧严格反号。
            first_key, second_key = (("home", "away") if "home" in ev else ("over", "under"))
            first, second = ev.get(first_key), ev.get(second_key)
            now_first = info[1].get(first_key); now_second = info[1].get(second_key)
            if all(x is not None and float(x) > 1 for x in (first, second, now_first, now_second)):
                early_gap = 1 / float(first) - 1 / float(second)
                now_gap = 1 / float(now_first) - 1 / float(now_second)
                direction = 1 if r["side"] in ("home", "over") else -1
                water_delta = direction * (now_gap - early_gap) / 2
        row = dict(match_id=fid,market_key=k,side_tag=r["side"],line=r["line"],hk_odds=r["hk_odds"],
                  price_origin=r["price_origin"],quote_time=None if proxy else max(stamps.values()),provider_parents=json.dumps(stamps,sort_keys=True),
                  parent_values_sha256=stable(hashes),market_first_seen_utc=MISSING)
        if len(info) > 2 or decision_at is not None:
            row.update(has_titan_close_parent=proxy,quote_bookmaker=bookmaker,quote_price_kind=kind,has_crown_parent=crown,quote_age_min=age,
                       early_to_t20_line_delta=line_delta,early_to_t20_water_delta=water_delta)
        rows.append(row)
    return rows
