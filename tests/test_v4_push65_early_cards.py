"""Early transfer: explicit five-state scoring and clock, no invented probabilities."""
import importlib
import numpy as np
import pandas as pd
import pytest

m = importlib.import_module("scripts.v4_push65_early_cards")


def sample():
    return pd.DataFrame({"match_id":np.array([50,51],dtype=np.int64),"market_key":["a","b"],
         "side_tag":["home","away"],"line":[-.5,.5],"price_origin":["observed"]*2,
         "hk_odds":[.76,.87],"unit":[1.,-1.],"legal_mask":[17,17],
         "decision_at":pd.to_datetime(["2024-05-11T11:00Z"]*2),
         "kickoff_utc":pd.to_datetime(["2024-05-11T16:00Z"]*2),
         "label_available_at":pd.to_datetime(["2024-05-11T18:30Z"]*2)})


def test_match_and_fail_closed():
    s=sample()
    assert np.array_equal(m.match_rows(s.iloc[::-1],s).match_id,s.match_id)
    for q in [pd.concat([s.iloc[:1],s.iloc[:1]]),s.assign(hk_odds=[.76,.88]),s.assign(label_available_at=s.decision_at)]:
        with pytest.raises(ValueError):m.match_rows(q,s)


def test_probability_scale_and_legal_support():
    f=sample()
    p=np.array([[.4,0,0,0,.6],[.7,0,0,0,.3]])
    q=m.scores(f,p)
    assert np.isclose(q["ll"],-np.log([.6,.7]).mean())
    assert np.isclose(q["brier5_sum"], .25)
    with pytest.raises(ValueError):m.scores(f,p[:,::-1]*.9)


def test_early_inside_twenty_minutes_does_not_take_live_path(monkeypatch):
    s=sample().assign(eligible=True,opportunity_key=["one","two"],kind="hcap",is_half=0,is_star=0,
                      pool_tag="a",ev_unit=.1)
    s.loc[0,"kickoff_utc"]=s.loc[0,"decision_at"]+pd.Timedelta(minutes=10)
    s[m.P5]=np.array([[.4,0,0,0,.6]]*2)
    calls=[]
    def choose(g,**kwargs):
        calls.append(kwargs);return g.iloc[:1], {}
    monkeypatch.setattr(m.policy,"select_v4_online",choose)
    assert len(m.replay(s))==1
    assert calls[0]["mode"]=="early_batch" and calls[0]["history_days"]==60 and calls[0]["cap_ratio"]==.30


def test_six_from_three_dev_seasons_not_31_or_live_features():
    assert len(m.SIX)==6 and len(set(w[:7] for w in m.SIX))==3
    assert set(m.SIX)<set(m.early.WINDOWS)
