from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pytest

from scripts import v4_push65_goal_corner as m


def test_proper_scores_and_illegal_mass():
    p = np.array([[.1,0,0,0,.9],[.3,0,.5,0,.2]])
    r=m.evaluate_probs(p,[17,21],[1,0])
    assert r["log_loss"]==pytest.approx(-np.log([.9,.5]).mean())
    assert r["brier"]==pytest.approx((.02+.38)/2)
    p[0]=[.05,.05,0,0,.9]
    with pytest.raises(ValueError,match="nonlegal"):
        m.evaluate_probs(p,[17,21],[1,0])
    with pytest.raises(ValueError,match="impossible"):
        m.evaluate_probs([[.5,0,0,0,.5]],[17],[0])


def fixture(i,decision,ready):
    return pd.DataFrame({"match_id":np.array([i],dtype=np.int64),"_decision":pd.to_datetime([decision],utc=True),
                         "_ready":pd.to_datetime([ready],utc=True),"kickoff_utc":pd.to_datetime([decision],utc=True)+pd.Timedelta("20m"),
                         "season":["2023-24"]})


def test_outer_timing_excludes_boundary_and_overlapping_fixture():
    train=fixture(1,"2023-10-01","2023-10-02");valid=fixture(2,"2023-11-09","2023-11-10")
    cut=m.causal(train,valid,"2023-24_2023-11")
    assert cut==pd.Timestamp("2023-11-01",tz="UTC")
    with pytest.raises(ValueError):m.causal(train.assign(_ready=cut),valid,"2023-24_2023-11")
    with pytest.raises(ValueError):m.causal(train,valid.assign(match_id=np.int64(1)),"2023-24_2023-11")


def cohort():
    q=pd.DataFrame({"match_id":np.array([17,19],dtype=np.int64),"market_key":["FT_Goal"]*2,
        "line":[.5,.5],"is_star":[0,0],"side_tag":["over","under"],"price_origin":["observed"]*2,
        "season":["2023-24"]*2,"kickoff_utc":pd.to_datetime(["2023-11-09"]*2,utc=True),
        "decision_at":pd.to_datetime(["2023-11-08"]*2,utc=True),"label_available_at":pd.to_datetime(["2023-11-10"]*2,utc=True),
        "hk_odds":[.8,.9],"unit":[1.,-1.],"legal_mask":[17,17]})
    q[m.a.P5]=np.array([[.4,0,0,0,.6],[.2,0,0,0,.8]])
    return q


@pytest.mark.parametrize("col,val",[("hk_odds",.89),("legal_mask",31),("unit",0),("line",1.5),("price_origin","derived"),("decision_at",pd.Timestamp("2023-11-09",tz="UTC"))])
def test_exact_comparison_rejects_wrong_source(col,val):
    q=cohort(); z=q.copy();z.loc[0,col]=val
    with pytest.raises(ValueError,match="mother pool"):m.paired(q,z)


def test_alignment_reorders_and_respects_window_contract():
    q=cohort();assert np.array_equal(m.paired(q,q.iloc[::-1]),q[m.a.P5])
    assert len(m.SIX)==len(set(m.SIX))==6 and tuple(m.SIX)[-1]=="2025-26_2026-03"


def test_hybrid_changes_only_trial_window_and_market(monkeypatch):
    orig=cohort()
    trial=orig.copy(); trial[m.a.P5]=np.array([[.55,0,0,0,.45],[.55,0,0,0,.45]])
    target=orig.assign(mcat="goal",window_id="2023-24_2023-11")
    other=pd.concat([target.assign(match_id=target.match_id+50,window_id="2023-24_2024-03"),
                     target.assign(match_id=target.match_id+100,mcat="corner")])
    base=pd.concat([target,other],ignore_index=True)
    for n in m.a.P5:base[m.a.X+"_"+n]=base[n]
    monkeypatch.setattr(m,"checked",lambda *args:{"prediction_sha256":"test","rows":2})
    monkeypatch.setattr(m.pd,"read_parquet",lambda *args:trial.iloc[::-1])
    out,_,rows=m.replace(base,["2023-24_2023-11"],["goal"],Path("."),{})
    assert np.array_equal(out[:2],trial[m.a.P5]) and np.array_equal(out[2:],base[m.a.P5].iloc[2:])
    assert all(x["n"]==2 for x in rows)


def test_two_source_pools_and_history_before_selection(monkeypatch):
    x=cohort()
    subset=x.assign(window_id="2023-24_2023-11")
    g=pd.concat([subset,subset.assign(match_id=subset.match_id+10,window_id="2023-24_2023-09")],ignore_index=True)
    g.loc[1,"price_origin"]="derived"
    monkeypatch.setattr(m.deep,"_input_fields",lambda x:["match_id","price_origin","window_id"])
    seen=[]
    def replay(frame,**kw):
        seen.append((frame.copy(),kw))
        return {kw["cells"][0]:(frame,None)}
    monkeypatch.setattr(m,"_batch_live_replay",replay)
    all_=m.pick(g,g[m.a.P5].to_numpy(),["2023-24_2023-11"],"all")
    obs=m.pick(g,g[m.a.P5].to_numpy(),["2023-24_2023-11"],"observed_only")
    assert len(all_)==2 and len(obs)==1 and list(map(lambda v:len(v[0]),seen))==[4,3]
    assert set(seen[1][0].price_origin)=={"observed"} and len(seen[1][0].window_id.unique())==2
    assert all(k==dict(ev_floor=.06,water_min=.70,cells=[(60,.70,None)],cap_mode="ratio",cap_ratio=.30,mirror_sym=True) for _,k in seen)
