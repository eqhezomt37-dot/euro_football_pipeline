"""Read-only provider last-tick historical replay. Never treats backfill as a live capture."""
from __future__ import annotations

import json

from core.unified_quotes import MARKETS, NATIVE, T20, read_quotes as _read_quotes, stable, tick, utc
from app.v4_raw_wave import EXPECTED, markets

assert set(MARKETS.values()) - {"1x2"} == set(NATIVE) and len(NATIVE) == 9 and len(EXPECTED) == 20
COHORT = ("2022-23","2023-24","2024-25","2025-26")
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


def read_quotes(db, cuts):
    quotes, counters, audit = _read_quotes(db, cuts, mode=T20)
    return {fid: {key: (quote.recorded_at, quote.values) for key, quote in markets.items()}
            for fid, markets in quotes.items()}, counters, audit


def quote_map(q):
    # Repository quote extractor calls this slot "closing"; the injected value is ONLY the cutoff-filtered tick.
    return {k:{"closing":v} for k,(_,v) in q.items()}


def universe(fid,q):
    rows=[]
    for r in markets(quote_map(q)):
        k=r["market_key"];ps=parents(k,q)
        if not ps or any(p not in q for p in ps):raise ValueError("untraceable parent of "+k)
        if NATIVE.get(k,"team_total")!="hcap" and k!="corner_asian_half" and r["line"]<=0:continue
        stamps={p:q[p][0].isoformat() for p in ps};hashes={p:stable(q[p][1]) for p in ps}
        rows.append(dict(match_id=fid,market_key=k,side_tag=r["side"],line=r["line"],hk_odds=r["hk_odds"],
                  price_origin=r["price_origin"],quote_time=max(stamps.values()),provider_parents=json.dumps(stamps,sort_keys=True),
                  parent_values_sha256=stable(hashes),market_first_seen_utc=MISSING))
    return rows
