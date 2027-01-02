"""No network, no fits, no production config. Exercise the new opt-in path and raw sidecar."""
import json
from datetime import date
from hashlib import sha256
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import pytest

from app import v4_raw_wave as raw, v4_cutover_wave as adapter
from model.pipelines import predict_daily as daily
from scripts import v4_live_cutover as ctl
from verification import live_cutover as v
from verification.m06_candidate_archiver import replay_archive_spool

AT="2026-11-05T12:00:00+00:00"
KO="2026-11-05T12:20:00+00:00"
ID=3_000_000_001


def candidates(n=1):
    arr=[]
    for i in range(n):
        for side,ev in (("over",.50),("under",-.50)):
            market=("goal_line","corner_line","card_line")[i%3]
            arr.append(dict(match_id=np.int64(ID+i),fixture_id=np.int64(ID+i),market_key=market,
                 opportunity_key=market+"/"+side,mcat=("goal","corner","card")[i%3],market="全场大小球",matchup="A vs B",
                 kind="total",is_star=0,side_tag=side,price_origin="observed",line=2.5,hk_odds=.9,team_played_min=4,referee_valid="1",
                 decision_at=AT,kickoff_utc=KO,legal_mask=17,model_recipe_id=v.recipe()[0],ev_unit=ev,
                 **dict(zip(v._FIVE_P,[(1-ev)/2,0.,0.,0.,(1+ev)/2]))))
    return pd.DataFrame(arr)


def contract():
    rid,c=v.recipe()
    return dict(release=rid,cfg=c)


def test_capacity_no_inherited_five_and_mirror():
    p,receipt=v.decide(candidates(20),pd.DataFrame(),pd.DataFrame(),[],contract(),AT)
    assert len(p)==6 and p.match_id.nunique()==6 and receipt["waves"][0]["cap"]==6
    assert receipt["history_days"]==60 and receipt["q_quantile"]==.70 and receipt["hard_cap"] is None
    assert p.ev_unit.eq(.50).all()


def test_no_reconsideration_and_empty():
    c=candidates(5)
    assert v.decide(c.iloc[0:0],pd.DataFrame(),pd.DataFrame(),[],contract(),AT)[0].empty
    p,_=v.decide(c,pd.DataFrame(),pd.DataFrame(),[],contract(),AT)
    later=(pd.Timestamp(AT)+pd.Timedelta(hours=1)).isoformat()
    ids=[[int(r.match_id),r.opportunity_key] for r in p.itertuples()]
    assert v.decide(pd.DataFrame(),c,pd.DataFrame(),ids,contract(),later)[0].empty
    with pytest.raises(ValueError,match="prefix"):
        v.decide(pd.DataFrame(),c,pd.DataFrame(),[],contract(),later)



def test_same_day_published_prefix_when_history_matures():
    # 穿透正式 cutover 决策入口，不能用私有历史合并函数的单测替代。
    at=pd.Timestamp(AT)
    bundle=contract()
    prefix=candidates(3).assign(label_available_at=pd.NaT)
    empty=pd.DataFrame()
    first,_=v.decide(prefix,empty,empty,[],bundle,at)
    issued=[[int(r.match_id),r.opportunity_key] for r in first.itertuples()]
    assert len(issued)==2
    mature_at=at+pd.Timedelta(minutes=170)
    # 保留原始日内前缀，历史同键仅补成熟时间；重复比赛候选仍不能重发。
    mature=prefix.assign(label_available_at=mature_at)
    for late,history,n,q in (
        (at+pd.Timedelta(hours=1),empty,0,None),
        (mature_at+pd.Timedelta(seconds=1),mature,3,.5),
    ):
        current=candidates(12).assign(decision_at=late,kickoff_utc=late+pd.Timedelta(minutes=20))
        picks,meta=v.decide(current,prefix,history,issued,bundle,late)
        prior,last=meta["waves"]
        assert prior["history_n"]==0 and prior["selected_keys"]==[tuple(k) for k in issued]
        assert last["history_n"]==n and last["q_threshold"]==q
        assert last["cap"]==4 and last["remaining_before"]==2 and len(picks)==2
        assert set(picks.match_id).isdisjoint({k[0] for k in issued})
        assert picks.match_id.is_unique and prefix.label_available_at.isna().all()
    corrupt=mature.copy()
    corrupt.loc[0,"ev_unit"]+=.001
    with pytest.raises(ValueError,match="conflicting opportunity history"):
        v.decide(current,prefix,corrupt,issued,bundle,late)

def test_missing_quote_and_wrong_history():
    f=candidates()
    thin=f.copy();thin.hk_odds=.699
    assert v.decide(thin,pd.DataFrame(),pd.DataFrame(),[],contract(),AT)[0].empty
    with pytest.raises(ValueError,match="different scorer"):
        v.decide(f,pd.DataFrame(),f.assign(model_recipe_id="wrong"),[],contract(),AT)


def test_strict_ev_inclusive_q():
    f=candidates().iloc[:1].copy()
    f["ev_unit"]=.06
    assert v.decide(f,pd.DataFrame(),pd.DataFrame(),[],contract(),AT)[0].empty
    h=f.copy()
    h["decision_at"]="2026-11-02T12:00:00Z";h["kickoff_utc"]="2026-11-02T12:20:00Z"
    h["label_available_at"]="2026-11-02T16:00:00Z";h["ev_unit"]=.25
    p,meta=v.decide(f.assign(ev_unit=.25,hk_odds=.70),pd.DataFrame(),h,[],contract(),AT)
    assert len(p)==1 and meta["q_threshold"]==.25


def quote_doc():
    return {key:{"closing":dict(line=-.5,home=1.9,away=1.9) if kind=="hcap" else
                            dict(line=2.5 if "goal" in key else 8.5 if "corner" in key else 4.5,over=1.9,under=1.9)}
            for key,kind in raw.NATIVE.items()}


def test_raw_all20_exact_time_sources_spool(tmp_path,monkeypatch):
    db=tmp_path/"sample.sqlite"
    c=sqlite3.connect(db)
    c.execute("create table odds_snapshots(id,source,fixture_id,league,kickoff_utc,collected_at,bookmaker,odds_json)")
    c.execute("create table lineup_snapshots(id,source,fixture_id,league,kickoff_utc,collected_at,payload)")
    for id,t in ((1,AT),(2,"2026-11-05T12:00:01Z")):
        c.execute("insert into odds_snapshots values(?,?,?,?,?,?,?,?)",(id,"5Dollar",str(ID),"PL",KO,t,"Bet365",json.dumps(quote_doc())))
        c.execute("insert into lineup_snapshots values(?,?,?,?,?,?,?)",(id,"ESPN","espn/123","PL",KO,t,
            json.dumps({"home_team":{"name":"A"},"away_team":{"name":"B"},"home":{"starters":list(range(11))},
                        "referee":{"name":"R"}})))
    c.commit();c.close()
    broken=tmp_path/"bad";broken.write_text("not a directory")
    spool=tmp_path/"spool"; archive=tmp_path/"good"
    monkeypatch.setenv("V4_M06_ARCHIVE_ROOT",str(broken));monkeypatch.setenv("V4_M06_ARCHIVE_SPOOL",str(spool))
    job=dict(kind="live",job_key="fake-wave",fixtures=[dict(fixture_id=str(ID),league="PL",home="A",away="B",kickoff=raw._utc(KO))])
    assert raw.capture(db,job)["storage"]=="SPOOLED"
    assert replay_archive_spool(archive,spool)[0]["storage"]=="ARCHIVED"
    monkeypatch.setenv("V4_M06_ARCHIVE_ROOT",str(archive));assert raw.capture(db,job)["storage"]=="ARCHIVED"
    paths=list(archive.rglob("raw_inputs/*.json"));assert len(paths)==1
    fix=json.loads(paths[0].read_bytes().decode("utf-8-sig"))["record"]["payload"]["fixtures"][0]
    assert len(fix["quotes"])==len(fix["lineups"])==1 and fix["fixture_id"]==ID
    q=fix["quotes"][0]
    assert q["id"]==1 and q["source_first_seen_utc"]=="UNKNOWN" and not q["missing_or_one_sided_markets"]
    assert len(q["sides"])==40 and {s["price_origin"] for s in q["sides"]}=={"observed","model_derived"}
    assert fix["lineups"][0]["xi"]["home"]["reported_starters"]==11 and fix["lineups"][0]["xi"]["away"]["reported_starters"] is None
    assert fix["lineups"][0]["referee_raw"]=={"name":"R"} and json.loads(fix["lineups"][0]["raw_payload"])["home"]["starters"]==list(range(11))


def test_raw_off_empty_or_missing():
    got=raw.markets({"goal_line":{"closing":{"line":2.5,"over":1.8}}})
    assert len(got)==1 and got[0]["side"]=="over"
    assert not raw.markets({})
    assert raw.capture(Path("never-open"),{"kind":"early"}) is None


def test_wrong_or_incomplete_packet_rejected(tmp_path):
    at=pd.Timestamp(AT)
    path=tmp_path/str(at.value);path.mkdir()
    (path/"packet.ready").write_text("0"*64)
    (path/"packet.json").write_text("{}")
    with pytest.raises(ValueError,match="mismatch"):
        adapter._packet(tmp_path,AT,[str(ID)],v.recipe()[0])
    doc=dict(schema="cutover_wave_v1",release=v.recipe()[0],decision_at=AT,prior_day_prefix_complete=True,
             history_inventory_complete=True,quote_pool="ALL20_LEGAL",fixtures={str(ID):"unknown"})
    data=json.dumps(doc).encode();(path/"packet.json").write_bytes(data);(path/"packet.ready").write_text(sha256(data).hexdigest())
    with pytest.raises(ValueError,match="empty pool"):
        adapter._packet(tmp_path,AT,[str(ID)],v.recipe()[0])


def test_only_live_opt_in_and_no_legacy_on_v4_error(monkeypatch,tmp_path):
    monkeypatch.setattr(daily,"load_active_deployment",lambda p:{"prod_live":v.recipe()[0]})
    seen=[]
    def fail(*a,**kw): seen.append(a[0]);raise ValueError("not ready")
    monkeypatch.setattr(adapter,"run",fail)
    monkeypatch.setattr(daily,"_select_track_deployment",lambda a,t: (_ for _ in ()).throw(RuntimeError("legacy")))
    with pytest.raises(ValueError,match="not ready"):
        daily.run_daily_v2(date(2026,11,5),track="live",csv_out=tmp_path/"x",no_report=True)
    with pytest.raises(RuntimeError,match="legacy"):
        daily.run_daily_v2(date(2026,11,5),track="early",no_report=True)
    assert seen==[v.recipe()[0]] and not list(tmp_path.iterdir())


def test_switch_rollback_exact_bytes(tmp_path,monkeypatch):
    p,b=tmp_path/"active.json",tmp_path/"previous.bin"
    original=b'{"prod":"A","prod_live":"big5.closing_proxy_live.multi.v34_clean-v3.4.0","ww":"B","jc":"C","zc":"D"}\r\n'
    p.write_bytes(original)
    monkeypatch.setattr(ctl,"assets",lambda *_: {})
    before=sha256(original).hexdigest();after=ctl.change(p,b,before,tmp_path)
    assert json.loads(p.read_bytes())==dict(json.loads(original),prod_live=v.recipe()[0])
    with pytest.raises(ValueError): ctl.change(p,b,before,tmp_path,True,before)
    with pytest.raises(ValueError): ctl.change(p,b,after,tmp_path,True,"0"*64)
    ctl.change(p,b,after,tmp_path,True,before)
    assert p.read_bytes()==original and b.read_bytes()==original


@pytest.mark.parametrize("early_mode",[False,True])
def test_synthetic_packet_through_selected_csv_and_handoff(tmp_path,monkeypatch,early_mode):
    """Only input recorder and learned scorer are fixtures. Real packet SHA, checks, ranking and export remain."""
    bundle = contract() | {"columns":["x"],"schema":{"feature_schema":[["x","float64"]],"missing_and_cold_start":{"missing":"native_nan"}},
                           "f14":b"fixture","dual":{},"card":{}}
    lane="early" if early_mode else "live"
    at="2026-11-05T10:58:00+00:00" if early_mode else AT
    scheduled="2026-11-05T10:55:00+00:00" if early_mode else AT
    c=candidates(1).assign(x=np.float64(1.5))
    if early_mode:
        bundle.update(release=v.recipe("early","b"*64)[0],cfg=v.early_config(),f14=None)
        c=c.assign(decision_at=at,kickoff_utc="2026-11-05T14:00:00+00:00",model_recipe_id=bundle["release"])
    for k,w in zip(v.PRIOR,(.5,0.,0.,0.,.5)): c[k]=w
    def source(row):
        return {n:{"value":row[n],"source_id":"isolated-fixture-provider","available_at":at}
                for n in ("x",*v.PRIOR,"line","hk_odds","market_key","mcat","kind","side_tag","is_star","price_origin","kickoff_utc","decision_at","team_played_min","referee_valid")}
    proof={str(r["match_id"])+"/"+r["opportunity_key"]:source(r) for r in c.to_dict("records")}
    path=tmp_path/str(pd.Timestamp(at).value);path.mkdir()
    c.to_parquet(path/"current.parquet")
    for n in ("day_prefix","mature_history"): pd.DataFrame().to_parquet(path/(n+".parquet"))
    (path/"matches.json").write_text(json.dumps([{"fixture_id":int(ID)}]))
    (path/"proof.json").write_text(json.dumps(proof))
    names=("current.parquet","day_prefix.parquet","mature_history.parquet","matches.json","proof.json")
    doc=dict(schema="cutover_wave_v1",release=bundle["release"],decision_at=at,prior_day_prefix_complete=True,
             history_inventory_complete=True,quote_pool="ALL20_LEGAL",fixtures={str(ID):"available"},issued=[],
             f14_sha256=bundle["cfg"]["f14_sha256"],files={n:sha256((path/n).read_bytes()).hexdigest() for n in names})
    data=json.dumps(doc).encode();(path/"packet.json").write_bytes(data);(path/"packet.ready").write_text(sha256(data).hexdigest())
    for name,val in dict(CLOUD_SCHEDULED_AT_UTC=scheduled,V4_LIVE_WAVE_FIXTURES=json.dumps([str(ID)]),V4_LIVE_INPUT_ROOT=str(tmp_path),
                         V4_LIVE_ASSETS_ROOT="fixture",V4_LIVE_CHECKPOINT="fixture",V4_M06_ARCHIVE_ROOT=str(tmp_path/"archive")).items():
        if early_mode: name=name.replace("V4_LIVE_", "V4_EARLY_")
        monkeypatch.setenv(name,val)
    monkeypatch.setattr(adapter,"assets",lambda *_: bundle)
    monkeypatch.setattr(adapter,"confirm_built",lambda *_: None)
    monkeypatch.setattr(v,"predict",lambda frame,*args: frame[list(v._FIVE_P)].to_numpy())
    out=tmp_path/"selected.csv"
    picks=adapter.run(bundle["release"],date(2026,11,5),out,at,db_path="fixture")
    assert len(picks)==len(pd.read_csv(out))==1 and picks.iloc[0].side_tag=="over"
    assert len(pd.read_csv(tmp_path/"selected_scores.csv"))==2
    m06=json.loads(out.with_suffix(".m06.json").read_bytes())
    assert len(m06["expected_picks"])==1 and m06["input_snapshot"]==sha256(data).hexdigest()
    assert m06["slot"]==lane
    k=next(iter(proof));proof[k]["x"]["available_at"]=(pd.Timestamp(at)+pd.Timedelta(seconds=1)).isoformat()
    with pytest.raises(ValueError,match="post-cutoff"): v.score_wave(c,proof,bundle,at)


def test_preflight_rejects_fake_ecs_and_wrong_release(tmp_path):
    p=tmp_path/"acceptance.json"; seq="e"*64
    good=dict(schema="live_cutover_acceptance_v1",release="id",pointer_before="old",environment="isolated_linux_2c2g",
              sequence_sha256=seq,**dict.fromkeys(("strict_t20_raw","reconciled_prefix","actual_publish_readback",
                                                  "normal_empty_missing","rollback_readback","resource_pass"),True))
    for field,value in (("environment","local_windows_no_ram_limit"),("release","different"),("strict_t20_raw",False)):
        blob=json.dumps(good|{field:value}).encode();p.write_bytes(blob)
        with pytest.raises(ValueError,match="isolated cutover"): ctl.qualified_evidence(p,sha256(blob).hexdigest(),"id","old")
    blob=json.dumps(good).encode();p.write_bytes(blob)
    ctl.qualified_evidence(p,sha256(blob).hexdigest(),"id","old")

def test_season_round_pre_filter_history_and_capacity():
    from products.policy import select_v4_online
    f=candidates(20)
    f.loc[f.match_id.lt(ID+10),"team_played_min"]=3
    # Ten high score prior fixtures from first four rounds must not raise threshold.
    old=candidates(10).assign(team_played_min=2,decision_at="2026-11-01T12:00:00Z",
                              kickoff_utc="2026-11-01T12:20:00Z",label_available_at="2026-11-01T15:00:00Z")
    old["match_id"]+=200
    for p in v._FIVE_P:old[p]=0.
    old.loc[old.side_tag.eq("over"),v._FIVE_P[-1]]=1.
    old.loc[old.side_tag.eq("under"),v._FIVE_P[0]]=1.
    old["ev_unit"]=np.where(old.side_tag.eq("over"),1.,-1.)
    selection=contract()["cfg"]["selection"]
    z,meta=select_v4_online(f,history=old,model_id=v.recipe()[0],**selection)
    assert len(z)==3 and z.team_played_min.eq(4).all() and meta["waves"][0]["cap"]==3
    assert meta["waves"][0]["q_threshold"] is None
    with pytest.raises(ValueError,match="team games"):
        select_v4_online(f.assign(team_played_min=np.nan),**selection)


def test_early_clock_one_batch_and_no_prior_repicks():
    cfg=v.early_config()
    rid=v.recipe("early","a"*64)[0]
    bundle=dict(cfg=cfg,release=rid)
    early_at="2026-11-05T10:58:00+00:00"
    f=candidates(10).assign(model_recipe_id=rid,decision_at=early_at,kickoff_utc="2026-11-05T14:00:00+00:00")
    z,meta=v.decide(f,pd.DataFrame(),pd.DataFrame(),[],bundle,early_at)
    assert len(z)==3 and meta["waves"][0]["cap"]==3
    assert meta["min_season_round"]==5
    with pytest.raises(ValueError,match="single batch"):
        v.decide(f,pd.DataFrame(),pd.DataFrame(),[[int(ID),"anything"]],bundle,early_at)


def test_switch_two_lanes_preserve_all_bytes_arbitrary_rollback_order(tmp_path,monkeypatch):
    p=tmp_path/"active.json"; live=tmp_path/"live.backup"; early=tmp_path/"early.backup"
    blob=b'\xef\xbb\xbf{\r\n  "prod":"big5.closing_proxy_early.multi.v34_clean-v3.4.0", "ww":"W",\r\n   "prod_live": "big5.closing_proxy_live.multi.v34_clean-v3.4.0", "jc": 2, "zc": "Z"\r\n}\r\n'
    p.write_bytes(blob)
    monkeypatch.setattr(ctl,"assets",lambda *_:{})
    rid=v.recipe("early","a"*64)[0];lv=v.recipe()[0]
    root=sha256(blob).hexdigest()
    a=ctl.change(p,live,root,tmp_path,lane="live",release=lv)
    b=ctl.change(p,early,a,tmp_path,lane="early",release=rid)
    assert json.loads(p.read_bytes())["prod"]==rid
    c=ctl.change(p,live,b,tmp_path,True,root,lane="live",release=lv)
    assert json.loads(p.read_bytes())["prod"]==rid
    ctl.change(p,early,c,tmp_path,True,a,lane="early",release=rid)
    assert p.read_bytes()==blob


def test_early_manifest_pin_and_smoke_production_mismatch(tmp_path):
    m=tmp_path/"MANIFEST.json"; payload=json.dumps(dict(schema="early43f_frozen_v1",smoke=True)).encode()
    m.write_bytes(payload)
    rid=v.recipe("early",sha256(payload).hexdigest())[0]
    with pytest.raises(ValueError,match="invalid Early"):
        v.early_assets(tmp_path,rid)
    m.write_bytes(b"{}")
    with pytest.raises(ValueError,match="mismatch"):
        v.early_assets(tmp_path,rid)


def test_early_route_is_opt_in_and_legacy_live_remains(monkeypatch,tmp_path):
    rid=v.recipe("early","b"*64)[0]
    monkeypatch.setattr(daily,"load_active_deployment",lambda p:{"prod":rid,"prod_live":"legacy"})
    sentinel=object()
    monkeypatch.setattr(adapter,"run",lambda *args,**kw: sentinel)
    monkeypatch.setattr(daily,"_select_track_deployment",lambda a,t: (_ for _ in ()).throw(RuntimeError("legacy")))
    assert daily.run_daily_v2(date(2026,11,5),track="early",csv_out=tmp_path/"x",no_report=True,record=True) is sentinel
    with pytest.raises(RuntimeError,match="legacy"):
        daily.run_daily_v2(date(2026,11,5),track="live",no_report=True)
