"""刻度只从严格月初前已成熟的预测对计算；无赛果列即可运行。"""
import numpy as np
import pandas as pd
import pytest
from scripts import v4_cards_scale_align as a


def sample():
    # 1月首行：在2月前已成熟，唯一合法历史配对，旧/新幅度比为 1/2。
    ko=pd.to_datetime(["2024-01-01T20:00Z","2024-01-29T20:00Z","2024-01-31T23:00Z",
                       "2024-02-02T19:00Z","2024-02-02T19:00Z","2024-02-02T19:00Z",
                       "2024-02-04T19:00Z","2024-03-02T20:00Z"],utc=True)
    g=pd.DataFrame({"match_id":np.arange(3_000_000_000,3_000_000_008,dtype=np.int64),
        "mcat":["card","card","card","card","card","corner","card","card"],"kickoff_utc":ko,
        "decision_at":ko-pd.Timedelta(minutes=20),"label_available_at":ko+pd.Timedelta(minutes=150),
        "price_origin":["observed"]*6+["model_derived","observed"],
        a.D:[.2,.9,.8,.3,-.3,.45,.8,.2],a.X:[.4,.01,.02,.8,-.8,.45,.1,.4]})
    g.loc[1,"label_available_at"]=pd.Timestamp("2024-02-01T00:00Z") # 相等不通过。
    g.loc[2,"label_available_at"]=ko[2]+pd.Timedelta(minutes=5) # 虽有标签，150分钟下限未到。
    return g


def test_mature_only_and_strict_boundary():
    g=sample(); before=g.copy(deep=True)
    s,meta=a.aligned_scores(g)
    assert meta[0]["cold_or_degenerate"] and meta[1]["n"]==1
    assert meta[1]["scale"]==.5 and meta[1]["latest_ready"]<meta[1]["month_start"]
    np.testing.assert_array_equal(s.iloc[:3],g[a.X].iloc[:3])
    np.testing.assert_allclose(s.iloc[3:7],[.4,-.4,.45,.05])
    pd.testing.assert_frame_equal(g,before)


def test_future_unmatured_and_unknown_cannot_rewrite_scores():
    g=sample()
    s,_=a.aligned_scores(g)
    g.loc[[1,2,7],a.X]=[.99,-.98,-.97]
    g.loc[1,"label_available_at"]=pd.NaT
    g["pure_unit"]=-1; g["pnl_w"]=-999
    np.testing.assert_array_equal(a.aligned_scores(g)[0].iloc[3:7],s.iloc[3:7])
    np.testing.assert_array_equal(a.aligned_scores(g.iloc[:7])[0].iloc[3:7],s.iloc[3:7])


def test_positive_common_ratio_preserves_mirror_and_order():
    g=sample().sample(frac=1,random_state=17)
    s,_=a.aligned_scores(g)
    assert s[3]==-s[4] and s[4]<s[6]<s[3] and s[5]==g.loc[5,a.D]
    z,_=a.aligned_scores(g.sort_index())
    pd.testing.assert_series_equal(s.sort_index(),z)


def test_observed_pool_has_its_own_history():
    g=sample(); obs=g.price_origin.eq("observed")
    so,meta=a.aligned_scores(g.loc[obs]); sf,full=a.aligned_scores(g)
    assert meta[-1]["n"]+1==full[-1]["n"] and so.loc[7]!=sf.loc[7]
    g.loc[~obs,a.X]=-.99
    pd.testing.assert_series_equal(a.aligned_scores(g.loc[obs])[0],so)


def test_no_maturity_or_zero_spread_falls_back_without_drop():
    g=sample(); g.loc[:2,"label_available_at"]=pd.NaT
    assert a.aligned_scores(g)[1][1]["scale"]==1
    g=sample();g.loc[:2,a.X]=0.
    assert a.aligned_scores(g)[1][1]["cold_or_degenerate"]
    g.loc[0,a.X]=np.nan
    with pytest.raises(ValueError): a.aligned_scores(g)


def test_false_change_outside_card_rejected():
    g=sample();g.loc[5,a.X]=.8
    with pytest.raises(ValueError): a.aligned_scores(g)
