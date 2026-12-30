import json
import sqlite3
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import pytest
from app import v4_cutover_input as live
from app import v4_cutover_wave as wave
from scripts import v4_t20_quote_source as sq
from scripts import v4_true_t20_rebuild as r

T=datetime(2024,1,1,14,tzinfo=timezone.utc)
FID=3000000001
def row(minutes=0, **kw):
    return dict({"recorded_at":(T+timedelta(minutes=minutes)).isoformat(),"line":2.5,"over":1.9,"under":1.8},**kw)
def last(*rows):
    return sq.tick(json.dumps(rows),"goal_line",T)
def test_latest_tick_not_early_filtered_or_future():
    assert last(row(-190),row(-2,line=3),row(0,line=3.5),row(1,line=4),row(0,minute=0),row(0,score={"h":0,"a":0}))[0][1]["line"]==3.5
    assert last(row(0,bookmaker="other"),row(-1))[0][0]==T-timedelta(minutes=1)
def test_integrity_and_ties_permutation():
    a,b=row(-1),row(0)
    assert last(a,b,b)==last(b,a,b)
    for alter in [dict(over=1.7),dict(closed=True)]:
        bad=dict(b,**alter)
        assert last(a,b,bad)==(None,"conflicting_last_timestamp") and last(bad,b,a)==last(a,b,bad)
@pytest.mark.parametrize("attrs",[{"suspended":True},{"over":1.},{"over":True},{"line":2.56},{"over":"nan"}])
def test_invalid_latest_does_not_fall_back(attrs):
    assert last(row(-1),row(0,**attrs))==(None,"invalid_or_closed_last_tick")
def test_ambiguous_time_and_future_not_selected():
    assert last(row(1),row(0,recorded_at="2024-01-01 12:00:00"))==(None,"no_eligible_record")
    with pytest.raises(ValueError,match="timezone"):sq.tick("[]","goal_line",T.replace(tzinfo=None))
def test_rescan_for_1900_lock_not_just_boolean():
    con=sqlite3.connect(":memory:")
    con.execute("create table fixture_odds_history(fixture_id integer,market text,bookmaker text,ticks_json text,is_complete int,fetched_at text)")
    def ins(m,book,blob,done):con.execute("insert into fixture_odds_history values(?,?,?,?,?,?)",(FID,m,book,json.dumps(blob),done,"2026-12-30T01:00:00Z"))
    ins("goalline","Bet365",[row(-190),row(-3,line=3),row(2)],1)
    ins("goalline_half","Bet365",[row(0)],0);ins("goalline","Other",[row(0,line=7)],1)
    q,a,p=sq.read_quotes(con,{FID:T})
    assert q[FID]["goal_line"][1]["line"]==3 and a["audited_endpoints"]==a["later_than_early_cutoff"]==1
    assert a["erroneous_early_locks"]==0 and len(p)==1 and a["incomplete_history"]==1
def test_full_20_and_derived_provenance():
    q={k:(T-timedelta(minutes=i),dict(line=(-.5 if v=="hcap" else (9.5 if "corner" in k else 2.5)),
            **({"home":1.9,"away":1.9} if v=="hcap" else {"over":1.9,"under":1.9}))) for i,(k,v) in enumerate(sq.NATIVE.items())}
    z=pd.DataFrame(sq.universe(FID,q))
    assert z[z.price_origin.eq("observed")].market_key.nunique()==9 and z[z.price_origin.eq("model_derived")].market_key.nunique()==11
    assert z.groupby("market_key").size().eq(2).all() and z.market_first_seen_utc.eq("UNKNOWN").all()
    h=z[z.market_key.eq("corner_asian_half")].iloc[0]
    assert set(json.loads(h.provider_parents))=={"corner_asian","corner_line","corner_line_half"}
def test_one_x_two_outcome_is_not_neglected():
    j={"recorded_at":T.isoformat(),"home":2.1,"away":3.1,"draw":3.0}
    assert sq.tick(json.dumps([j]),"1x2",T)[0][1]=={"home":2.1,"draw":3.0,"away":3.1}
def test_role_roster_and_no_pressure_training():
    f=pd.DataFrame(dict(fixture_id=[FID,FID+1,FID+2],season=["23/24","26/27","26/27"],status=["finished","finished","scheduled"],
                        kickoff_utc=["2023-10-01T15:00Z","2026-10-01T15:00Z","2026-10-02T15:00Z"]))
    d=r.Replay("dev");t=d.spine(f);assert t.fixture_id.tolist()==[FID] and t.iloc[0].effective_as_of_utc==pd.Timestamp("2023-10-01T14:40Z")
    s=r.Replay("stress");t=s.spine(f);assert len(t)==2 and s.roster_counts=={"finished":1,"scheduled":1}
def test_referee_must_be_independently_confirmed():
    rep=r.Replay("dev");assert not rep.referee_known(FID,"Smith")
    rep.referee[FID]="smith";assert rep.referee_known(FID,"Smith") and not rep.referee_known(FID,"Jones")
def test_quote_difference_never_reuses_old_settlement():
    old=pd.DataFrame(dict(match_id=[FID],market_key=["goal_line"],side_tag=["over"],price_origin=["observed"],line=[2.5],hk_odds=[1.0],unit=[1.0]))
    diff=r.compare(old,old.assign(line=3.,hk_odds=.8,unit=0.))
    assert diff["changed_line"]==diff["changed_settlement"]==1 and diff["same_line_different_settlement"]==0
    with pytest.raises(pd.errors.MergeError):r.compare(pd.concat([old,old]),old)
@pytest.mark.parametrize("age,book,src,ok",[(300,"BET365","5Dollar",True),(0,"Bet365","5Dollar",True),(301,"Bet365","5Dollar",False),(-1,"Bet365","5Dollar",False),(2,"Other","5Dollar",False),(2,"Bet365","Titan",False)])
def test_live_capture_ttl(age,book,src,ok):
    q=dict(source=src,bookmaker=book,collected_at=(T-timedelta(seconds=age)).isoformat())
    if ok:live.check_live_quote(q,T)
    else:
        with pytest.raises(ValueError):live.check_live_quote(q,T)
def test_stale_sql_source_rejected_live_not_early(tmp_path):
    db=tmp_path/"snap.sqlite"
    con=sqlite3.connect(db);con.executescript("create table odds_snapshots (id,source,fixture_id,league,kickoff_utc,collected_at,bookmaker,odds_json); create table lineup_snapshots(id,source,fixture_id,league,kickoff_utc,collected_at,payload);")
    ko=(T+timedelta(minutes=20)).isoformat();ts=(T-timedelta(minutes=130)).isoformat()
    con.execute("insert into odds_snapshots values(?,?,?,?,?,?,?,?)",(17,"5Dollar",str(FID),"PL",ko,ts,"Bet365","{}"));con.commit();con.close()
    m=dict(fixture_id=str(FID),league="PL",home="A",away="B",kickoff_utc=ko,snapshot_id=17,odds_collected_at=ts,odds_json={})
    assert live._require_source(db,m,pd.Timestamp(T))["quote"]["id"]==17
    with pytest.raises(ValueError,match="fresh"):live._require_source(db,m,pd.Timestamp(T),live=True)
def test_cached_nonempty_packet_must_recheck_before_frame(monkeypatch):
    def reject(*a,**kw):assert kw["live"];raise ValueError("stale-source")
    monkeypatch.setattr(live,"_require_source",reject)
    monkeypatch.setattr(live,"_frame",lambda *a:pytest.fail("must not build stale packet"))
    with pytest.raises(ValueError,match="stale-source"):
        wave.confirm_built(pd.DataFrame({"x":[1]}),[{}],{"cfg":{"selection":{"mode":"live"}}},T,None,None)
def test_six_slots_and_guarded_missing_history(tmp_path):
    from scripts import v4_true_t20_six as f
    from scripts import v4_true_t20_eval as e
    assert len(f.SIX)==6 and len(f.SEEDS)==5 and len(f.DROP)==3 and len(r.features())==54
    assert 6*(2*len(f.SEEDS)+4)==84
    with pytest.raises(ValueError,match="signed clean"):e.history(None,None,{})
    unsafe=tmp_path/"fake.json";unsafe.write_text('{"identity":{"source":"old"},"partitions":{}}')
    with pytest.raises(ValueError,match="wrong history"):e.history(unsafe,r.sha(unsafe),{"source":"new"})
def test_legacy_benchmark_is_reference_only(monkeypatch):
    from scripts import v4_true_t20_eval as e
    monkeypatch.setattr(e,"reference",lambda:[{"a":1},{"b":2}])
    ans=e.evaluate(None,None);assert ans[0] is None and "历史" in ans[1] and len(ans[2])==2

def test_clean_oof_alignment_checks_price_and_legal_states():
    from scripts import v4_true_t20_eval as e
    from products.policy import _FIVE_P
    frame=pd.DataFrame(dict(match_id=np.array([FID],dtype=np.int64),market_key=["goal_line"],side_tag=["over"],
        line=[2.5],is_star=[0],price_origin=["observed"],unit=[1.0],hk_odds=[.87],decision_at=[T],label_available_at=[T+timedelta(hours=4)],
        kickoff_utc=[T+timedelta(minutes=20)],legal_mask=[17],season=["2023-24"],kind=["total"],mcat=["goal"],pool_tag=["Real_Asian"]))
    pred=frame.assign(window_id="2023-24_2023-11");pred[list(_FIVE_P)]=[[.45,0.,0.,0.,.55]]
    np.testing.assert_equal(e.aligned(frame,pred,"2023-24_2023-11"),[[.45,0.,0.,0.,.55]])
    with pytest.raises(ValueError,match="metadata"):e.aligned(frame,pred.assign(hk_odds=.88),"2023-24_2023-11")
    pred[list(_FIVE_P)]=[[0.,.45,0.,0.,.55]]
    with pytest.raises(ValueError,match="illegal"):e.aligned(frame,pred,"2023-24_2023-11")

def test_cached_empty_live_needs_fresh_source(tmp_path):
    import hashlib
    from io import BytesIO
    folder=tmp_path/str(pd.Timestamp(T).value);folder.mkdir()
    files={}
    def put(name,data):
        (folder/name).write_bytes(data);files[name]=hashlib.sha256(data).hexdigest()
    buf=BytesIO();pd.DataFrame().to_parquet(buf,index=False)
    for n in ("current","day_prefix","mature_history"):put(n+".parquet",buf.getvalue())
    put("ledger.json",b'{"issued":[],"release":"live-test"}');put("matches.json",b"[]");put("proof.json",b"{}")
    payload={"schema":"cutover_wave_v1","release":"live-test","decision_at":T.isoformat(),"prior_day_prefix_complete":True,
             "quote_pool":"ALL20_LEGAL","history_inventory_complete":True,"fixtures":{str(FID):"confirmed_empty"},
             "capture_sha256":"a"*64,"files":files,"issued":[]}
    def stage(age):
        quote=dict(source_fixture_identifier=str(FID),source="5Dollar",bookmaker="Bet365",collected_at=(T-timedelta(seconds=age)).isoformat())
        put("raw.json",json.dumps({str(FID):{"quote":quote}}).encode())
        doc=json.dumps(payload).encode();(folder/"packet.json").write_bytes(doc)
        (folder/"packet.ready").write_text(hashlib.sha256(doc).hexdigest(),encoding="ascii")
    stage(301)
    with pytest.raises(ValueError,match="fresh"):wave._packet(tmp_path,T,[FID],"live-test")
    stage(300);assert wave._packet(tmp_path,T,[FID],"live-test")[0].empty
