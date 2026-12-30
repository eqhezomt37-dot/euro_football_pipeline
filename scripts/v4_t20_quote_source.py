"""Read-only provider last-tick historical replay. Never treats backfill as a live capture."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import math

from model.features.v2_prematch import REAL_ASIAN_MARKETS, valid_v4_quote
from app.v4_raw_wave import EXPECTED, markets

MARKETS = dict(asian="asian_handicap", asian_half="asian_handicap_half", goalline="goal_line",
               goalline_half="goal_line_half", corner="corner_line", corner_half="corner_line_half",
               corner_asian="corner_asian", cards="card_line", cards_asian="card_asian")
MARKETS["1x2"] = "1x2"
NATIVE = {r[2]:r[1] for r in REAL_ASIAN_MARKETS}
assert set(MARKETS.values()) - {"1x2"} == set(NATIVE) and len(NATIVE) == 9 and len(EXPECTED) == 20
COHORT = ("2022-23","2023-24","2024-25","2025-26")
DEV = COHORT[1:]
STRESS = "2026-27"
MISSING = "UNKNOWN"


def utc(v):
    try:
        t = datetime.fromisoformat(str(v).replace("Z","+00:00"))
        return t.astimezone(timezone.utc) if t.tzinfo and t.utcoffset() is not None else None
    except (ValueError, TypeError, OverflowError):
        return None


def stable(value):
    return sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def tick(blob, key, cutoff):
    """Last pregame record, not last good price. An invalid/closed or conflicting final tick is quarantined."""
    if cutoff.tzinfo is None:
        raise ValueError("unknown cutoff timezone")
    names = (("home","draw","away") if key=="1x2" else
             ("line","home","away") if NATIVE[key]=="hcap" else ("line","over","under"))
    best = None
    values = set()
    for x in json.loads(blob):
        if not isinstance(x,dict) or x.get("minute") is not None or str(x.get("bookmaker") or "bet365").casefold()!="bet365":
            continue
        sc = x.get("score")
        if sc is not None and (not isinstance(sc,dict) or any(v is not None for v in sc.values())):
            continue
        t=utc(x.get("recorded_at"))
        if t is None or t>cutoff or (best and t<best):
            continue
        if best is None or t>best:
            best=t;values.clear()
        try:
            v=tuple(float(x[n]) for n in names)
            ok=(all(math.isfinite(y) and y>1 for y in v) if key=="1x2" else valid_v4_quote(NATIVE[key],*v))
            if any(isinstance(x[n],bool) for n in names) or any(x.get(n) in (True,1,"1") for n in ("suspended","is_suspended","closed","is_closed")):
                ok=False
            values.add(v if ok else None)
        except (KeyError,ValueError,TypeError,OverflowError):
            values.add(None)
    if best is None:return None,"no_eligible_record"
    if len(values)!=1:return None,"conflicting_last_timestamp"
    v=next(iter(values))
    if v is None:return None,"invalid_or_closed_last_tick"
    return (best, dict(zip(names,v))),"ok"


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
    ids=list(cuts)
    out={i:{} for i in ids}; counters=Counter(); audit={}
    for start in range(0,len(ids),300):
        batch=ids[start:start+300];p=",".join("?" for _ in batch)
        for fid,m,book,blob,complete,fetched in db.execute(
            f"SELECT fixture_id,market,bookmaker,ticks_json,is_complete,fetched_at FROM fixture_odds_history WHERE fixture_id IN ({p}) AND lower(bookmaker)='bet365'",batch):
            if m not in MARKETS:continue
            if complete!=1:counters["incomplete_history"]+=1;continue
            k=MARKETS[m]; value,reason=tick(blob,k,cuts[fid]);counters[reason]+=1
            if value is None:continue
            if k in out[fid]:raise ValueError("ambiguous duplicate source row")
            t,b=value
            # Independent max-reduction on timestamps, without early-quote loader or tick() ordering.
            ts=[utc(r.get("recorded_at")) for r in json.loads(blob) if isinstance(r,dict)
                and r.get("minute") is None and str(r.get("bookmaker") or "bet365").casefold()=="bet365"
                and (r.get("score") is None or isinstance(r["score"],dict) and all(v is None for v in r["score"].values()))]
            source_last=max(ti for ti in ts if ti is not None and ti <= cuts[fid])
            sale_day=(cuts[fid]-timedelta(hours=4)).date()
            early=datetime.combine(sale_day,datetime.min.time(),tzinfo=timezone.utc)+timedelta(hours=11)
            counters["audited_endpoints"]+=1
            counters["later_than_early_cutoff"]+=int(source_last>early)
            counters["erroneous_early_locks"]+=int(t<=early<source_last)
            if t!=source_last:raise ValueError("last tick disagrees with independently rescanned raw source")
            out[fid][k]=(t,b)
            audit[fid,k]=(t.isoformat(),stable(b),fetched)
    return out,dict(counters),audit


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
