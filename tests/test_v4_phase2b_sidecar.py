"""只做零拟合的 Phase2B 点时、真零、签名及单列配方回归。"""
import json

import numpy as np
import pandas as pd
import pytest

from scripts import v4_phase2b_sidecar as s, v4_recipes as r


def sample():
    times=pd.date_range("2026-05-01",periods=20,freq="D",tz="UTC").astype("datetime64[ns, UTC]")
    h=pd.DataFrame([dict(match_id=2**32+i,league="英超",team=team,side=side,
          ko=t,ready=t+pd.Timedelta(minutes=150),g=1.,sot=2.,accur=0.,cross=2.,
          foul=2.,draw=3.) for i,t in enumerate(times) for side,team in (("home",1),("away",2))])
    q=pd.DataFrame(dict(match_id=[2**32+50]*2,league=["英超"]*2,team=[1,2],side=["home","away"],
        decision_at=pd.to_datetime(["2026-06-01T00:00Z"]*2,utc=True).astype("datetime64[ns, UTC]")))
    return h,q


def test_no_future_and_real_zero():
    h,q=sample()
    values=s.fixture_values(h,q)
    assert values[s.FEATURES[0]].iloc[0]==12.0
    assert values[s.FEATURES[1]].iloc[0]==0.0
    assert values[s.FEATURES[2]].iloc[0]==0.0
    future=h.tail(2).assign(match_id=q.match_id.iloc[0],
        ko=q.decision_at.iloc[0]+pd.Timedelta(minutes=20),
        ready=q.decision_at.iloc[0]+pd.Timedelta(minutes=170),foul=1000.,g=999.)
    pd.testing.assert_frame_equal(values,s.fixture_values(pd.concat([h,future]),q))


def test_exact_maturity_and_window():
    h,q=sample()
    now=q.decision_at.iloc[0]
    h=h.tail(10).copy()  # 5 completed games
    h.loc[h.index[-2:],"ready"]=now
    v=s.fixture_values(h,q)
    assert v[s.FEATURES[0]].notna().all() and v[s.FEATURES[1]].eq(0).all()
    h.loc[h.index[-2:],"ready"]=now+pd.Timedelta(seconds=1)
    v=s.fixture_values(h,q)
    assert v[s.FEATURES[0]].notna().all() and v[s.FEATURES[1]].isna().all()
    h.loc[h.index[-4:],"ready"]=now+pd.Timedelta(seconds=1)
    assert s.fixture_values(h,q)[s.FEATURES[0]].isna().all()


def test_pressure_rate_is_frozen():
    h,q=sample()
    q["decision_at"]=pd.to_datetime(["2026-08-01T00:00Z"]*2,utc=True).astype("datetime64[ns, UTC]")
    expected=s.conversion(h,q,True)
    extra=h.tail(2).assign(ready=pd.Timestamp("2026-07-12",tz="UTC"),g=999.)
    pd.testing.assert_series_equal(expected,s.conversion(pd.concat([h,extra]),q,True))
    assert expected.eq(.5).all()


def example_rows():
    h,q=sample()
    v=s.fixture_values(h,q)
    n=8
    x=pd.DataFrame(dict(match_id=np.full(n,q.match_id.iloc[0],dtype=np.int64),
        market_key=["g"]*2+["co"]*2+["ca"]*2+["ah"]*2,
        side_tag=["over","under"]*3+["home","away"],line=[2.5]*n,
        price_origin=["observed"]*n,season=["2025-26"]*n,league=["英超"]*n,
        decision_at=[q.decision_at.iloc[0]]*n,kickoff_utc=[q.decision_at.iloc[0]+pd.Timedelta(minutes=20)]*n,
        quote_time=[q.decision_at.iloc[0]]*n,mcat=["goal"]*2+["corner"]*2+["card"]*4))
    return x,s.row_values(x,v)


def test_direction_and_masks():
    x,y=example_rows()
    s.validate_rows(x,y)
    for k,m,idx in zip(s.FEATURES,s.MASKS,[4,2,0]):
        assert y[m].sum()==2
        assert y[k].iloc[idx]==-y[k].iloc[idx+1] and y[k].iloc[idx]>=0
        assert y[k].iloc[-2:].isna().all()
    assert y[s.FEATURES[1]].iloc[2]==0. and y[s.MASKS[1]].iloc[2]


@pytest.mark.parametrize("mutation",["wrong_line","wrong_clock","wrong_mask","duplicate","missing"])
def test_alignment_fail_closed(mutation):
    x,y=example_rows()
    if mutation=="wrong_line":y.loc[0,"line"]=999.
    if mutation=="wrong_clock":y.loc[0,"decision_at"]+=pd.Timedelta(seconds=1)
    if mutation=="wrong_mask":y.loc[0,s.MASKS[0]]=True
    if mutation=="duplicate":y=pd.concat([y.iloc[:1],y.iloc[:-1]],ignore_index=True)
    if mutation=="missing":y=y.iloc[:-1]
    with pytest.raises(ValueError):s.validate_rows(x,y)


def test_signed_input_and_probe_denied(tmp_path):
    x,y=example_rows()
    d=tmp_path/"dev";d.mkdir()
    p=d/"sidecar.parquet";y.to_parquet(p,index=False)
    rec=dict(schema="v4_phase2b_features_v1",role="dev",probe=False,source_rows_sha256="x",
             code_sha256=s.sha(s.__file__),parquet_sha256=s.sha(p),rows=len(y))
    f=d/"receipt.json";f.write_text(json.dumps(rec))
    z,sig=s.attach(x,tmp_path,"dev","x")
    assert len(z)==len(x) and sig==s.sha(p)
    with pytest.raises(ValueError):s.attach(x,tmp_path,"dev","wrong")
    rec["probe"]=True;f.write_text(json.dumps(rec))
    with pytest.raises(ValueError):s.attach(x,tmp_path,"dev","x")
    rec["probe"]=False;f.write_text(json.dumps(rec))
    p.write_bytes(b"mutated")
    with pytest.raises(ValueError):s.attach(x,tmp_path,"dev","x")


def test_source_quarantine():
    summary={"boxscore":{"teams":[{"homeAway":si,"statistics":[dict(name=k,displayValue="0") for k in s.ZERO]}
                                for si in ("home","away")]}}
    assert all(np.isnan(v) for d in s.facts(summary,{}).values() for v in d.values())
    for side in summary["boxscore"]["teams"]:
        for v in side["statistics"]:
            if v["name"]=="totalCrosses":v["displayValue"]="3"
    assert s.facts(summary,{})["home"]["accur"]==0
    assert np.isnan(s.facts(summary,{})["home"]["foul"])


def test_all_arms_are_single_changes():
    base=r.SLIM39
    assert len(base["features"])==39 and len(r.PHASE2B_ARMS)==4
    for n,arm in r.PHASE2B_ARMS.items():
        assert {k:v for k,v in arm.items() if k not in ("features","name")}=={k:v for k,v in base.items() if k not in ("features","name")}
        old,new=set(base["features"]),set(arm["features"])
        assert len(old^new)==1 and not set(s.MASKS)&new
        if n.endswith("no_ev11_rate"):assert old-new=={"ev11_rate_edge"}
        else:assert new-old=={n.removeprefix("Slim39F_add_")}

def test_runner_signature_bound_to_new_column_only():
    from scripts import v4_clean_rebuild_6w as runner
    rec=dict(files={"rows.parquet":"a"*64},schema=runner.STRICT)
    arm="Slim39F_add_cross_accuracy8"
    available=runner.LIVE+list(r.PHASE2B_ADDS)
    with pytest.raises(ValueError):
        runner.identity(arm,runner.SIX[0],False,True,rec,available,seeds=[42,2024])
    ids=[]
    for sig in ("b"*64,"c"*64):
        rec["phase2b_sha256"]=sig
        ids.append(runner.identity(arm,runner.SIX[0],False,True,rec,available,seeds=[42,2024]))
    assert ids[0]["phase2b_sha256"]!="c"*64 and ids[0]!=ids[1]
    assert ids[0]["columns"]==r.SLIM_FEATURES+["cross_accuracy8"]
    assert "phase2b_sha256" not in runner.identity("Slim39F_no_ev11_rate",runner.SIX[0],False,True,rec,available)

def test_historical_compact_rosters_derive_side_from_explicit_team_refs():
    # 2019–24 实包同结构：event仅ID、boxscore仅homeAway，阵容仅team.id。
    def player(i):
        return {"starter":True,"athlete":{"id":str(i)},
                "stats":[{"name":"foulsCommitted","value":0 if i%11==0 else 1},
                         {"name":"foulsSuffered","value":2}]}
    teams=[{"homeAway":si,"statistics":[{"name":"totalCrosses","displayValue":"5"},
                                     {"name":"accurateCrosses","displayValue":"0"}]}
           for si in ("home","away")]
    # 逆序排列阵容，禁止用位置猜主客。
    roster=[{"team":{"id":tid},"roster":[player(i) for i in range(start,start+11)]}
            for tid,start in (("362",100),("371",0))]
    odds={"homeTeamOdds":{"team":{"$ref":"https://example.invalid/teams/371?lang=en"}},
          "awayTeamOdds":{"team":{"$ref":"https://example.invalid/teams/362?lang=en"}}}
    source={"boxscore":{"teams":teams},"rosters":roster,"odds":[odds]}
    out=s.facts(source,{"id":"old"})
    assert out["home"]["foul"]==10 and out["away"]["foul"]==10
    assert out["home"]["draw"]==22 and out["away"]["draw"]==22
    roster[1]["roster"][0]["stats"]=[{"name":"foulsCommitted","value":0}]
    out=s.facts(source,{"id":"old"})
    assert out["home"]["foul"]==10 and np.isnan(out["home"]["draw"])
    source["odds"].append({"homeTeamOdds":{"team":{"id":"conflicting"}}})
    out=s.facts(source,{"id":"old"})
    assert all(np.isnan(v["foul"]) and np.isnan(v["draw"]) for v in out.values())
    assert out["home"]["accur"]==0


def test_only_signed_alias_is_excluded_before_roll():
    ko=pd.Timestamp("2026-08-17T19:00Z")
    rows=pd.DataFrame([dict(match_id=2716010485,ko=ko,lid=4212821298,home=2308376387,away=2684475408),
                       dict(match_id=3308019339,ko=ko,lid=4212821298,home=2308376387,away=2684475408)])
    # 真实碰撞的两条ID都大于Windows int32，明确主ID保留。
    assert rows.match_id.dtype==np.int64
    keep,proof=s.canonical_history(rows,{2716010485:3308019339})
    assert keep.match_id.tolist()==[3308019339] and proof==[{"alias":2716010485,"canonical":3308019339}]
    with pytest.raises(ValueError,match="未登记"):
        s.canonical_history(rows,{})
    with pytest.raises(ValueError,match="缺主ID"):
        s.canonical_history(rows.iloc[:1],{2716010485:3308019339})
    changed=rows.copy();changed.loc[0,"away"]=999
    with pytest.raises(ValueError,match="球队或时钟"):
        s.canonical_history(changed,{2716010485:3308019339})
