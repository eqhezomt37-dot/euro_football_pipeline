"""不读取生产库、不拟合的六窗四臂边界单测。"""
import numpy as np
import pandas as pd
import pytest
from scripts import v4_t20_jitter_close_6w as m


def toy():
    ko=pd.to_datetime(["2023-11-12T12:00:00Z"]*2+["2023-10-01T12:00:00Z"]*2,utc=True)
    rows=pd.DataFrame({"match_id":np.repeat(np.array([3650000001,3650000002],dtype=np.int64),2),
        "market_key":"goal_line","side_tag":["over","under"]*2,"price_origin":"observed","quote_bookmaker":"Bet365",
        "provider_parents":'{"goal_line":"2020-01-01T00:00:00Z"}',"season":"2023-24","kickoff_utc":ko,
        "_decision":ko-pd.Timedelta(minutes=20),"_ready":ko+pd.Timedelta(minutes=150),
        "team_played_min":7,"line":2.5,"unit":[1.,-1.,-1.,1.],"hk_odds":.9,"mkt_water_skew":[.03,-.03,.02,-.02]})
    for c in m.replay.features():
        if c not in rows:rows[c]=np.nan
    return rows


def test_jitter_antisym_and_stable_rows():
    f=toy()
    j=m.jitter(f,.008,42)
    assert not j.mkt_water_skew.equals(f.mkt_water_skew)
    pd.testing.assert_frame_equal(j.drop(columns="mkt_water_skew"),f.drop(columns="mkt_water_skew"))
    assert np.allclose(j.groupby(m.PAIR).mkt_water_skew.sum(),0,rtol=0,atol=1e-12)
    pd.testing.assert_frame_equal(m.jitter(f,0,42),f)
    pd.testing.assert_series_equal(m.jitter(f.sample(frac=1,random_state=1),.008,42).sort_index().mkt_water_skew,j.mkt_water_skew)
    with pytest.raises(ValueError):m.jitter(f.iloc[:-1],.008,42)


def test_paired_reprice_and_no_spurious_state_change():
    a=toy();c=a.copy()
    c.loc[:1,"line"]=3.
    c.loc[:1,"unit"]=[0.,0.]
    c["hk_odds"]=.95
    x,y=m.paired(a,c)
    assert len(x)==len(y)==4
    assert not x.line.equals(y.line)
    c=a.copy()
    c.loc[0,"unit"]=-1.
    with pytest.raises(ValueError,match="same-line"):m.paired(a,c)
    c=a.copy();c.loc[0,"new_coach_w5_dir"]=1.
    with pytest.raises(ValueError,match="shared state"):m.paired(a,c)


def test_pairs_reject_wrong_parent_and_keep_valid_universe():
    a=toy();b=a.copy();b.loc[0,"provider_parents"]='{"asian_handicap":"2020-01-01T00:00:00Z"}'
    x,y=m.paired(a,b);assert len(x)==2 and len(y)==2
    # Should be the full original T−20 validation universe, not condition on future close survival.
    a=toy();b=a.iloc[:2].copy()
    tr,va,cut=m.split(a,a,"2023-24_2023-11")
    assert len(tr)==2 and len(va)==2 and tr._ready.max()<cut
    a.loc[a.match_id.eq(3650000002),"_ready"]=cut
    with pytest.raises(ValueError,match="split contamination"):m.split(a,a,"2023-24_2023-11")


def test_fixed_top_is_unique_and_overlap():
    f=toy();p=np.tile([.2,0,0,0,.8],(len(f),1))
    a=m.top(f,p,2);assert len(a)==2 and not a.match_id.duplicated().any()
    b=f.copy();b["hk_odds"]=.69
    d=m.overlap(a,m.top(b,p,2))
    assert d["retention"]==0 and d["jaccard"]==0
    assert m.overlap(a,a)["jaccard"]==1


def test_effect_and_joint_block():
    d=np.tile(np.array([[5,10],[7,10],[6,10],[8,10]],float),(31,1,1))
    z=m.bootstrap({"win":d},B=40)
    assert len(z)==4
    assert all(x["point_pp"]==pytest.approx(20 if x["effect"]=="jitter" else 10) for x in z)
    assert all(x["p_holm"]<=1 for x in z)
    with pytest.raises(ValueError,match="few calendar"):m.bootstrap({"win":d[:5]},B=5)
