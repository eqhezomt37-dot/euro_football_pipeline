"""研究扇出与科学护栏：真时钟、只读压力、五态、同场与水位隔离。"""
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest
from core import unified_quotes as quotes
from scripts import v4_clean_rebuild_6w as r
from scripts import v4_true_t20_rebuild as replay
from scripts.v4_t20_quote_source import universe

def test_all_arms_and_signature_windows():
    assert len(set(r.ARMS))==8 and len(r.SIX)==6
    assert r.SIX[0]=="2023-24_2023-11" and r.SIX[-1]=="2025-26_2026-03"
    assert r.plan(r.ARMS[0])==((("goal","corner"),48),(("card",),36))
    for arm in r.ARMS[1:]:assert [n for _,n in r.plan(arm)]==[60,60,36]
    cols=r.columns(r.ARMS[-1],r.LIVE+list(r.DYNAMIC)+["ref_red_rate"])
    assert len(cols)==55 and len(cols)==len(set(cols))
    with pytest.raises(ValueError):r.columns(r.ARMS[-1],r.LIVE)
    for v in ("x","A0_51f_v3_base,A0_51f_v3_base",""):
        with pytest.raises(ValueError):r.parse_subset(v,r.ARMS)

def test_close_without_clock_is_not_observed_and_crown_propagates(monkeypatch):
    from scripts import v4_t20_quote_source as src
    stamp=pd.Timestamp("2025-01-01T11:00Z")
    q={"corner_asian":(None,{"line":-.25,"home":1.9,"away":2.1},"Titan_Crown","titan_close_backfill"),
       "corner_line":(stamp,{"line":10.5,"over":1.9,"under":2.0},"Bet365","observed")}
    monkeypatch.setattr(src,"markets",lambda *_:[
        dict(market_key="corner_asian",side="home",line=-.25,hk_odds=.9,price_origin="observed"),
        dict(market_key="home_corner_ft",side="over",line=4.5,hk_odds=.9,price_origin="model_derived")])
    z=universe(1,q,decision_at=stamp)
    assert len(z)==2 and all(x["quote_time"] is None and x["has_crown_parent"] and x["has_titan_close_parent"] for x in z)
    assert all(json.loads(x["provider_parents"])["corner_asian"] is None for x in z)
    assert all(np.isnan(x["quote_age_min"]) for x in z)

def test_early_bad_or_conflicting_last_tick_never_falls_back():
    con=sqlite3.connect(":memory:")
    con.execute("create table fixture_odds_history(fixture_id integer,market text,bookmaker text,is_complete integer,ticks_json text,fetched_at text)")
    ts=pd.Timestamp("2025-02-06T11:00Z")
    valid=dict(recorded_at="2025-02-06T10:00:00Z",line=2.,home=1.8,away=2.0)
    bad=dict(valid,recorded_at=ts.isoformat(),closed=True)
    for fid,last in [(1,[bad]),(2,[dict(bad,closed=False),dict(bad,closed=False,line=1.)])]:
        con.execute("insert into fixture_odds_history values(?,?,?,?,?,?)",(fid,"corner_asian","bet365",1,json.dumps([valid,*last]),None))
    got=quotes.read_early_anchor_quotes(con,{1:ts,2:ts})
    assert got[1]=={} and got[2]=={}
    con.close()

def test_coverage_nan_and_missing_are_not_passes():
    for val in ({},{"2025-26":np.nan},{"2025-26":1.01}):
        with pytest.raises(ValueError):replay.validate_corner_coverage(val)

def test_dev_maturity_boundary_includes_equal_excludes_late_and_pressure():
    cut=pd.Timestamp("2025-01-01",tz="UTC")
    f=pd.DataFrame(dict(season=["2024-25","2024-25","2026-27","2024-25"],mcat=["goal"]*4,
        kickoff_utc=[cut-pd.Timedelta(days=1)]*4,_decision=[cut-pd.Timedelta(days=1)]*4,
        _ready=[cut,cut+pd.Timedelta(seconds=1),cut,cut-pd.DateOffset(months=61)]))
    assert r.split_history(f,cut,60,["goal"]).index.tolist()==[0]

def test_water_interventions_do_not_change_execution_price_or_line():
    f=pd.DataFrame(dict(water_edge_eff=[.074,np.nan],mkt_water_skew=[-.076,np.nan],eff_line=[-.25,.25],hk_odds=[.74,.99]))
    original=f.copy();cols=list(f)
    a=r.model_x(f,cols,r.ARMS[5]);b=r.model_x(f,cols,r.ARMS[6])
    assert a[0,0]==pytest.approx(.05) and a[0,1]==pytest.approx(-.10) and np.isnan(a[1,0])
    assert (b[:,1]==0).all() and b[0,0]==.074 and b[0,2]==-.25
    pd.testing.assert_frame_equal(original,f)

def test_legal_prior_fallback_and_prior_free():
    mask=np.array([17,31],np.int64);f=pd.DataFrame(np.nan,index=[0,1],columns=r.b4.MP)
    p=np.exp(r.prior(r.ARMS[0],f,mask,{}))
    assert p[0,0]==pytest.approx(.5) and p[0,-1]==pytest.approx(.5)
    assert r.prior(r.ARMS[4],f,mask,{}) is None
    h=np.exp(r.prior(r.ARMS[3],f,mask,{"17":[.2,0,0,0,.8]}))
    assert h[0,-1]==pytest.approx(.8) and h[1,1]==pytest.approx(.2)
    with pytest.raises(ValueError):r.legality(np.ones((2,5))*.2,mask)
    assert r.legality(r.bits(mask)/r.bits(mask).sum(1)[:,None],mask).shape==(2,5)

def test_same_match_and_opposite_swaps_are_not_identical():
    q=pd.DataFrame(dict(match_id=np.array([2**31+42,2**31+42,2**31+43],np.int64),
        market_key=["goal_line"]*3,side_tag=["over","under","over"],line=[2.5]*3,price_origin=["observed"]*3))
    a=r.top(q,[.8,.9,.5]);b=r.top(q,[.91,.9,.5]);o=r.paired_overlap(a,b)
    assert o["jaccard"]==0 and o["turnover"]==1 and len(a)==1

def test_weekly_cap_does_not_peek_at_later_stronger_score():
    d=pd.date_range("2025-02-03",periods=3,tz="UTC");f=pd.DataFrame(dict(decision_at=d,sales_day=d.astype(str),
        risk_or_ev=[.12,.13,10.],match_id=np.arange(3,dtype=np.int64)+1,market_key="goal_line",side_tag="over",line=2.5,price_origin="observed"))
    assert r.daycap(f,2).match_id.tolist()==[1,2]


def test_future_1900_has_no_early_anchor_or_fake_delta():
    utc=lambda x:pd.Timestamp("2025-03-01 "+x,tz="UTC")
    assert replay.preceding_early(utc("11:15"),utc("10:55")) is None
    assert replay.preceding_early(utc("11:20"),utc("11:00"))==utc("11:00")


def test_pressure_features_keep_history_but_train_spine_never_contains_pressure():
    f=pd.DataFrame(dict(season=["2025-26","2026-27"],fixture_id=np.array([1,2],np.int64),
        kickoff_utc=pd.to_datetime(["2025-11-01","2026-11-01"],utc=True),status=["finished"]*2))
    for role,expected in (("dev",[1]),("stress",[1,2])):
        q=replay.Replay(role,None,generation_schema=replay.STRICT7,seasons="7s")
        assert q.spine(f).fixture_id.tolist()==expected
        assert q.roster_counts=={"finished":1}


def test_formal_history_requires_explicit_fit_budget(tmp_path):
    with pytest.raises(ValueError,match="前置拟合未获预算"):
        r.main(["--arms",r.ARMS[0],"--windows",r.SIX[0],"--out-root",str(r.ROOT.parent/"not-created"/tmp_path.name)])


def test_true_observed_excludes_close_proxy():
    df = pd.DataFrame(dict(
        price_origin=["observed", "observed", "observed", "model_derived"],
        fixture_uses_close_proxy=[False, True, False, False],
        quote_price_kind=["observed_tick", "titan_close_backfill", "titan_close_backfill", "model_derived"],
    ))
    assert r.is_true_observed(df).tolist() == [True, False, False, False]
