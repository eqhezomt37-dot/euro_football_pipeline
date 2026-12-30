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
    if not set(doc["fixtures"].values()) <= {"available","confirmed_empty","unavailable"}:
        raise ValueError("unknown collection is not an empty pool")
    unavailable={k for k,v in doc["fixtures"].items() if v=="unavailable"}
    if unavailable and (set(doc.get("issues",{}))!=unavailable or not doc.get("capture_sha256")):
        raise ValueError("missing receipt for partial source failure")
    def read(name):
        return _verified(path/name, doc["files"][name])
    current, prev, hist = [pd.read_parquet(BytesIO(read(n))) for n in ("current.parquet","day_prefix.parquet","mature_history.parquet")]
    present = set() if current.empty else set(current.match_id.map(str))
    if present != {k for k,v in doc["fixtures"].items() if v=="available"}:
        raise ValueError("current opportunities disagree with the roster")
    if unavailable and not present:
        raise ValueError("not a confirmed empty packet")
    empty=[k for k,v in doc["fixtures"].items() if v=="confirmed_empty"]
    if empty and not release.startswith(EARLY_PREFIX):
        if not doc.get("capture_sha256"):
            raise ValueError("Live empty fixture lacks independent fresh raw snapshot")
        from app.v4_cutover_input import check_live_quote
        source=json.loads(read("raw.json"))
        for k in empty:
            q=(source.get(k) or {}).get("quote") or {}
            if str(q.get("source_fixture_identifier"))!=k:
                raise ValueError("Live empty snapshot belongs to another fixture")
            check_live_quote(q,at)
    if doc.get("capture_sha256"):
        read("raw.json")
        led=json.loads(read("ledger.json"))
        if led["issued"]!=doc["issued"] or led["release"]!=release:
            raise ValueError("bound ledger differs from packet")
    matches = json.loads(read("matches.json"))
    if not isinstance(matches,list) or {str(m["fixture_id"]) for m in matches} != present or len(matches)!=len(present):
        raise ValueError("frozen raw fixtures do not cover the observed opportunities")
    return current,prev,hist,json.loads(read("proof.json")),matches,doc,sha


def confirm_built(current, matches, bundle, stamp, db_path, ckpt):
    """Independently rebuild 54F using signed F14, not a path reopened after verification."""
    if current.empty:
        return
    from pandas.testing import assert_frame_equal
    from verification.live_cutover import _validate_built_frame
    from app.v4_cutover_input import _frame, _require_source
    if bundle["cfg"]["selection"]["mode"] != "early_batch":
        # Also recheck previously staged packets: a valid file hash alone does not prove freshness.
        for m in matches:
            _require_source(db_path, m, _time(stamp), live=True)
    raw=_frame(matches,bundle,_time(stamp),db_path,ckpt)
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
    metadata=["mcat","kind","is_star","referee_valid"]
    if bundle["cfg"]["selection"].get("min_season_round") is not None:
        metadata.append("team_played_min")
    assert_frame_equal(actual[metadata],target[metadata],check_dtype=False,check_exact=True)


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
    bundle = assets(os.environ[base+"_ASSETS_ROOT"],release)
    packet_root=os.environ[base+"_INPUT_ROOT"]
    if not (Path(packet_root)/str(at.value)/"packet.ready").is_file():
        # 同一预测入口在 presnap 完成后、真正打分前，从独立采集交接生产不可变 packet。
        from app.v4_cutover_input import produce
        produce(os.environ[base+"_CAPTURE_ROOT"],packet_root,at,ids,bundle,db_path,os.environ[base+"_CHECKPOINT"])
    rows,prev,hist,proof,matches,doc,sha = _packet(packet_root, stamp, ids, release)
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
         "picks":len(picks),"candidates":len(scored),"receipts":meta,"fixture_status":doc["fixtures"],
         "capture_sha256":doc.get("capture_sha256"),"source_issues":doc.get("issues",{})},default=str),encoding="utf-8")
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
