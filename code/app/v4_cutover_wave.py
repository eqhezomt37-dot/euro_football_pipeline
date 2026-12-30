"""Live-only adapter called inside the local refresh worker. Never uploads or mutates the registry."""
from io import BytesIO
from pathlib import Path
import json
import os
import pandas as pd

from verification.live_cutover import assets, decide, score_wave, _time, _verified, EARLY_PREFIX
from dataprep.clock import fixture_int64


def _packet(folder, stamp, ids, release):
    """Ready contains the content digest of an immutable recorder manifest, not a directory mtime."""
    at = _time(stamp)
    path = Path(folder) / str(at.value)
    sha = (path/"packet.ready").read_text(encoding="ascii").strip()
    doc = json.loads(_verified(path/"packet.json",sha))
    if not (doc.get("schema")=="cutover_wave_v1" and doc.get("release")==release
            and _time(doc["decision_at"])==at and doc.get("prior_day_prefix_complete") is True
            and doc.get("quote_pool")=="ALL20_LEGAL" and doc.get("history_inventory_complete") is True):
        raise ValueError("missing or stale upstream contract")
    if set(doc["fixtures"]) != {str(int(fixture_int64(int(i) if isinstance(i,str) and i.isdecimal() else i))) for i in ids}:
        raise ValueError("scheduled fixture roster mismatch")
    if not set(doc["fixtures"].values()) <= {"available","confirmed_empty"}:
        raise ValueError("unknown collection is not an empty pool")
    def read(name):
        return _verified(path/name, doc["files"][name])
    current, prev, hist = [pd.read_parquet(BytesIO(read(n))) for n in ("current.parquet","day_prefix.parquet","mature_history.parquet")]
    present = set() if current.empty else set(current.match_id.map(str))
    if present != {k for k,v in doc["fixtures"].items() if v=="available"}:
        raise ValueError("current opportunities disagree with the roster")
    matches = json.loads(read("matches.json"))
    if not isinstance(matches,list) or {str(m["fixture_id"]) for m in matches} != present or len(matches)!=len(present):
        raise ValueError("frozen raw fixtures do not cover the observed opportunities")
    return current,prev,hist,json.loads(read("proof.json")),matches,doc,sha


def confirm_built(current, matches, bundle, stamp, db_path, ckpt):
    """Independently rebuild 54F using signed F14, not a path reopened after verification."""
    if current.empty:
        return
    from model.features.v2_prematch import build_v2_prematch_rows
    from pandas.testing import assert_frame_equal
    from verification.live_cutover import _validate_built_frame
    early=bundle["cfg"]["selection"]["mode"]=="early_batch"
    raw = build_v2_prematch_rows(matches, db_path=db_path, ckpt_path=ckpt, as_of_utc=_time(stamp),
                               track="early" if early else "live",feature_version="v3",kappa_profile="poisson",use_context_cache=False,
                               strict_early_1900=early, include_event_edges=not early,
                               frozen_f14_bytes=bundle["f14"],s_tier_dtype="float64")
    if raw.empty:
        raise ValueError("raw builder produced no independently matched candidates")
    keys = ["fixture_id","market_key","side_tag","line","price_origin","hk_odds"]
    # The legacy builder's display match id is not the source's 64-bit fixture id.
    for frame in (current,raw):
        if frame.duplicated(keys).any(): raise ValueError("ambiguous built opportunity")
    if not current.match_id.eq(current.fixture_id).all():
        raise ValueError("fixture_id/match_id identity mismatch")
    target = current.set_index(keys).sort_index()
    actual = raw.set_index(keys).sort_index()
    cols=bundle["columns"]
    _validate_built_frame(bundle["schema"],actual[cols])
    assert_frame_equal(actual[cols],target[cols],check_dtype=True,check_exact=True)
    if bundle["cfg"]["selection"].get("min_season_round") is not None:
        assert_frame_equal(actual[["team_played_min"]],target[["team_played_min"]],check_dtype=False,check_exact=True)


def run(release, target_day, output, as_of, *, db_path):
    if not output:
        raise ValueError("live cutover requires a staged CSV destination")
    early=release.startswith(EARLY_PREFIX)
    lane="early" if early else "live"
    base="V4_"+lane.upper()
    scheduled = _time(os.environ["CLOUD_SCHEDULED_AT_UTC"])
    executed = _time(as_of)
    if early:
        planned=pd.Timestamp(target_day,tz="UTC")+pd.Timedelta(hours=11)
        if scheduled != planned-pd.Timedelta(minutes=5) or not scheduled<=executed<=planned:
            raise ValueError("Early frozen input must be from this 18:55-19:00 batch")
        at=executed  # as_of is the immutable presnap freeze, not wall-clock publication
    else:
        at=scheduled
        if not at<=executed<at+pd.Timedelta(minutes=20):
            raise ValueError("outside current pre-kickoff wave")
    stamp=at.isoformat()
    if (at-pd.Timedelta(hours=4)).date() != target_day:
        raise ValueError("wave/sales day mismatch")
    ids = json.loads(os.environ[base+"_WAVE_FIXTURES"])
    if not isinstance(ids,list) or len(ids)!=len(set(ids)) or (not early and not ids):
        raise ValueError("explicit unique scheduled fixture roster required")
    rows,prev,hist,proof,matches,doc,sha = _packet(os.environ[base+"_INPUT_ROOT"], stamp, ids, release)
    bundle = assets(os.environ[base+"_ASSETS_ROOT"],release)
    if doc.get("f14_sha256") != bundle["cfg"]["f14_sha256"]:
        raise ValueError("missing frozen F14 identity")
    confirm_built(rows,matches,bundle,stamp,db_path,os.environ[base+"_CHECKPOINT"])
    scored = score_wave(rows, proof, bundle, stamp)
    picks,meta = decide(scored,prev,hist,doc["issued"],bundle,stamp)
    from app.publish_to_modelscope import project_pick
    public = []
    if picks.empty:
        picks = pd.DataFrame(columns=["match_id","kickoff_utc","market_key","side_tag","line","hk_odds"])
    else:
        picks = picks.assign(decision_type="official_pick",signal_track="main",score=picks.ev_unit,stake_units=1.0)
        for row in picks.to_dict("records"):
            item = project_pick(row,target_day,lane,"big5")
            if item is None:
                raise ValueError("publisher cannot project one or more selected candidates")
            public.append([item[0][k] for k in ("pick_id","line","hk_odds","stake_units")])
    path = Path(output)
    path.parent.mkdir(parents=True,exist_ok=True)
    picks.to_csv(path,index=False,encoding="utf-8-sig")
    if scored.empty:
        scored=pd.DataFrame(columns=["match_id","kickoff_utc","market_key","side_tag","line"])
    scored.to_csv(path.with_name(path.stem+"_scores.csv"),index=False,encoding="utf-8-sig")
    path.with_suffix(".cutover.json").write_text(json.dumps(
        {"release":release,"input_snapshot":sha,"decision_at":stamp,"executed_at":executed.isoformat(),
         "picks":len(picks),"candidates":len(scored),"receipts":meta},default=str),encoding="utf-8")
    if os.getenv("V4_M06_ARCHIVE_ROOT"):
        # Bind published/settled records to the SAME prediction snapshot. Raw archive has its own source digest.
        try:
            ctx = {"run_id":"big5_"+lane+":cutover:"+sha,"input_snapshot":sha,"slot":lane,"day":str(target_day),
                   "scheduled_at":scheduled.isoformat(),"executed_at":pd.Timestamp.now(tz="UTC").isoformat(),"data_asof":executed.isoformat(),
                   "decision_cutoff":at.isoformat(),"expected_picks":public,"recipe_id":release,
                   "scheduled_job":os.getenv(base+"_WAVE_JOB_KEY", "UNKNOWN")}
            path.with_suffix(".m06.json").write_text(json.dumps(ctx,ensure_ascii=False),encoding="utf-8")
        except (OSError,ValueError,TypeError) as exc:
            import sys
            print(f"[M0.06] cutover prediction handoff pending: {exc}",file=sys.stderr,flush=True)
    return picks
