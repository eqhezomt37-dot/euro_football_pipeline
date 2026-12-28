"""用独立手算波次验时点、容量、真假报价和强键，不用训练数据。"""
import numpy as np
import pandas as pd
from scripts import v4_fullmarket_online_replay as r


def frame():
    at=pd.to_datetime(["2024-02-01 20:00Z","2024-02-02 20:00Z","2024-02-02 20:00Z","2024-02-02 21:00Z"])
    ko=at+pd.Timedelta(minutes=20)
    return pd.DataFrame(dict(match_id=np.array([3000000001,3000000002,3000000002,3000000003],dtype="int64"),
        opportunity_key=["old","real","derived","late"],kickoff_utc=ko,decision_at=at,
        label_available_at=ko+pd.Timedelta(minutes=150),eligible=True,legal_mask=31,hk_odds=.8,
        sales_day=(at-pd.Timedelta(hours=4)).strftime("%Y-%m-%d"),price_origin=["observed","observed","model_derived","observed"],
        pure_unit=[0,1,-1,1],**{r.D:[.20,.30,.35,.9]}))


def test_frozen_waves_dedupe_cap_source_and_hidden_outcomes():
    g=frame()
    z,_=r.replay(g,r.D,.60,1)
    assert list(z.opportunity_key)==["old","derived"]
    assert list(r.replay(g[g.price_origin=="observed"],r.D,.60,1)[0].opportunity_key)==["old","real"]
    shorter=g.iloc[:3].assign(pure_unit=[-1,-1,1])
    assert list(r.replay(shorter,r.D,.60,1)[0].opportunity_key)==list(z.opportunity_key)


def test_maturity_not_future_and_no_filling_unknown():
    g=frame();g.loc[0,r.D]=.8
    z,_=r.replay(g,r.D,.60,1)
    assert list(z.opportunity_key)==["old","late"]
    for value in (pd.NaT,g.iloc[1].decision_at):
        g.loc[0,"label_available_at"]=value
        assert list(r.replay(g,r.D,.60,1)[0].opportunity_key)==["old","derived"]
