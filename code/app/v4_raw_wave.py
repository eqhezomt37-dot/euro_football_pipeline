"""Capture every scheduled raw T-20 wave, including fixtures subsequently rejected by selectors."""
from contextlib import closing
from datetime import timezone, timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import sys

from dataprep.clock import fixture_int64
from model.features.v2_prematch import REAL_ASIAN_MARKETS, _extract_market_quote, _v3_market_specs
from model.features.v2_schedule_reader import _extract_referee_name
from verification.m06_candidate_archiver import append_archive_event

NATIVE = {v[2]:v[1] for v in REAL_ASIAN_MARKETS}
EXPECTED = set(NATIVE) | {"corner_asian_half"} | {
    f"{side}_{period}" for period in ("goal_ft","goal_h1","corner_ft","corner_h1","card_ft")
    for side in ("home","away")}


def markets(raw):
    """Keep individual missing sides, original prices and synthetic lineage separate."""
    rows = []
    for k, kind in NATIVE.items():
        ln, a, b = _extract_market_quote(raw, k)
        if ln is not None:
            rows.append((k, kind, ln, a, b, "observed"))
    for _, kind, k, _, _, ln, a, b, *_ in _v3_market_specs(raw, "poisson"):
        rows.append((k, kind, ln, a, b, "model_derived"))
    results = []
    for k, kind, ln, a, b, source in rows:
        h = kind == "hcap"
        for side, price in zip(("home","away") if h else ("over","under"), (a,b)):
            if price is not None and price > 1.:
                results.append(dict(market_key=k,side=side,line=-ln if h and side=="away" else ln,
                                    decimal_price=price,hk_odds=price-1.,price_origin=source))
    return results


def _utc(s):
    from datetime import datetime
    dt = datetime.fromisoformat(str(s).replace("Z","+00:00"))
    if dt.tzinfo is None:
        raise ValueError("unknown time zone")
    return dt.astimezone(timezone.utc)


def _rows(db, table, item, at):
    fields = ("id,source,fixture_id,league,kickoff_utc,collected_at,bookmaker,odds_json"
              if table=="odds_snapshots" else "id,source,fixture_id,league,kickoff_utc,collected_at,payload")
    # Use league+fixture identity; never cross namespaces just because numeric source IDs match.
    # For XI where provider IDs differ, use exact league, kickoff and canonicalized teams instead.
    if table == "odds_snapshots":
        q = f"SELECT {fields} FROM odds_snapshots WHERE league=? AND fixture_id=?"
        args = (item["league"],str(item["fixture_id"]))
    else:
        q = f"SELECT {fields} FROM lineup_snapshots WHERE league=? AND julianday(kickoff_utc)=julianday(?)"
        args = (item["league"],item["kickoff"].isoformat())
    out = []
    for r in map(dict, db.execute(q,args)):
        if _utc(r["kickoff_utc"]) != _utc(item["kickoff"]) or _utc(r["collected_at"]) > at:
            continue
        raw = r.pop("odds_json" if table=="odds_snapshots" else "payload")
        if table == "lineup_snapshots":
            from model.features.v2_schedule_reader import translate_name
            obj = json.loads(raw)
            names = [translate_name((obj.get(s+"_team") or {}).get("name","")) for s in ("home","away")]
            if any(not name for name in names) or names != [item["home"],item["away"]]:
                continue
            r["xi"] = {}
            for side in ("home","away"):
                info = obj.get(side)
                starters = info.get("starters") if isinstance(info,dict) else None
                r["xi"][side] = {"reported_starters":len(starters) if isinstance(starters,list) else None,
                                  "source_confirmed":info.get("confirmed") if isinstance(info,dict) else None}
            r["referee_raw"] = obj.get("referee")
            r["referee_name"] = _extract_referee_name(obj) or "UNKNOWN"
        r["source_fixture_identifier"] = str(r.pop("fixture_id"))
        r["raw_payload"] = raw
        r["source_first_seen_utc"] = "UNKNOWN"  # collected_at is this capture, not first-ever visibility
        out.append(r)
    # Preserve the latest actual pre-cutoff payload *per* source/book, with stable ID for time ties.
    latest = {}
    for r in sorted(out,key=lambda r:(_utc(r["collected_at"]),r["id"])):
        latest[(r["source"],r.get("bookmaker"),r["source_fixture_identifier"])] = r
    return list(latest.values())


def capture(db_path, job):
    root = os.getenv("V4_M06_ARCHIVE_ROOT")
    if not root or job.get("kind") != "live":
        return None
    try:
        payload = {"schema":"live_raw_inputs_v1", "fixtures":[], "scheduled_job":job["job_key"]}
        with closing(sqlite3.connect(Path(db_path).resolve().as_uri()+"?mode=ro",uri=True,timeout=.3)) as db:
            db.row_factory = sqlite3.Row
            for item in job["fixtures"]:
                at = _utc(item["kickoff"]) - timedelta(minutes=20)
                entry = {"fixture_id":int(fixture_int64(int(item["fixture_id"]) if isinstance(item["fixture_id"],str) and item["fixture_id"].isdecimal() else item["fixture_id"])),"cutoff_utc":at.isoformat(),
                         "quotes":[],"lineups":[],"errors":[]}
                for table, dest in (("odds_snapshots","quotes"),("lineup_snapshots","lineups")):
                    try:
                        entry[dest] = _rows(db,table,item,at)
                    except (OSError,sqlite3.Error,ValueError,TypeError,KeyError) as exc:
                        entry["errors"].append(f"{table}: {exc}")
                for q in entry["quotes"]:
                    try:
                        sides = markets(json.loads(q["raw_payload"]))
                        q["sides"] = sides
                        q["missing_or_one_sided_markets"] = sorted(EXPECTED - {
                            k for k in EXPECTED if sum(s["market_key"]==k for s in sides)==2})
                    except Exception as exc:
                        q["decode_error"]=str(exc)
                payload["fixtures"].append(entry)
        digest = sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
        result = append_archive_event(root,os.getenv("V4_M06_ARCHIVE_SPOOL") or root+".spool",
            run_id="big5_live:raw:"+job["job_key"], input_snapshot=digest, event="raw_inputs", payload=payload)
        if result["storage"] != "ARCHIVED":
            print("[M0.06] raw wave:",result["storage"],result.get("reason",""),file=sys.stderr)
        return result
    except Exception as exc:
        print(f"[M0.06] raw wave UNKNOWN: {exc}",file=sys.stderr)
        return {"status":"ARCHIVE_FAILED","reason":str(exc)}


if __name__ == "__main__":
    payload = json.loads(sys.stdin.buffer.read())
    for f in payload["fixtures"]:
        f["kickoff"] = _utc(f["kickoff"])
    result = capture(Path(sys.argv[1]),payload)
    if result is not None and result.get("status") == "ARCHIVE_FAILED":
        sys.exit(1)
