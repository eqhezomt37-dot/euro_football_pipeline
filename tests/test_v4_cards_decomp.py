"""牌市场诊断：合成小样不消耗历史窗口预算，不允许将单域假设伪装成等价性。"""
import numpy as np
import pandas as pd
import pytest

from scripts import v4_cards_decomp as m


def fixture(fid, month):
    ko=pd.Timestamp(month+"-05T12:00:00Z")
    return pd.DataFrame({"match_id":pd.Series([fid],dtype="int64"),"season":["2024-25"],
                         "kickoff_utc":[ko],"mcat":["card"],"_decision":[ko-pd.Timedelta(minutes=20)],
                         "_ready":[ko+pd.Timedelta(minutes=150)]})


@pytest.mark.parametrize("change",["late","overlap","wrong_id","clock","early_maturity","exposure"])
def test_fit_boundary_fails_closed(change):
    tr=fixture(2147483666,"2024-10"); va=fixture(2147483667,"2024-11")
    assert m.fit_boundary(tr,va,"2024-25_2024-11")==pd.Timestamp("2024-11-01",tz="UTC")
    if change=="late":tr["_ready"]=pd.Timestamp("2024-11-01",tz="UTC")
    if change=="overlap":va.match_id=tr.match_id
    if change=="wrong_id":tr.match_id=tr.match_id.astype("float64")
    if change=="clock":va["_decision"]=va.kickoff_utc
    if change=="early_maturity":tr["_ready"]=tr.kickoff_utc
    if change=="exposure":tr["season"]="2026-27"
    with pytest.raises(ValueError):m.fit_boundary(tr,va,"2024-25_2024-11")


def test_family_trace_exact_order_and_policy_separation():
    spec=m.t.SPEC
    raw={(v,f):np.array([-.15*(j+1),.2*(j+1),4.])+i*.01
         for i,v in enumerate(spec.views) for j,f in enumerate(spec.family_weights)}
    scales={"view_family_sd":{v+"|"+f:1.1 for v,f in raw}}
    sub=m.family_scores(raw,scales)
    from model.core.raw_oof_store import combine_view_family_duals
    expected=combine_view_family_duals(pd.DataFrame({"match_id":pd.Series([1,2,3],dtype="int64")}),raw,
               spec.views,spec.family_weights,scales,0.,False)
    np.testing.assert_allclose(sub["All"],expected,atol=2e-15,rtol=0)
    np.testing.assert_allclose((sub["Tree"]+sub["NonTree"])/2,expected,atol=2e-15,rtol=0)
    m.exact_gate(expected,expected)
    bad=expected.copy();bad[0]=np.nextafter(bad[0],np.inf)
    with pytest.raises(ValueError,match="BLOCKED"):m.exact_gate(bad,expected)
    del raw[next(iter(raw))]
    with pytest.raises(ValueError):m.family_scores(raw,scales)


def test_candidate_alignment_order_and_nonnegotiable_identity():
    va=pd.concat([fixture(2147483666,"2024-11"),fixture(2147483667,"2024-11")],ignore_index=True)
    va=va.assign(market="card_asian",side="home",line=-.5,hk_odds=.88,unit=1.,price_origin="observed")
    w="2024-25_2024-11"
    x=va.assign(window_id=w,market_key=va.market,side_tag=va.side,pure_unit=va.unit,
                decision_at=va._decision).iloc[::-1].reset_index(drop=True)
    np.testing.assert_array_equal(m.align_candidate(va,x,w),[1,0])
    for key,val in (("hk_odds",.95),("line",-.25),("pure_unit",-.5),("side_tag","over")):
        bad=x.copy();bad.loc[0,key]=val
        with pytest.raises(ValueError):m.align_candidate(va,bad,w)


def test_prior_fallback_mask_and_directional_model_uses_no_validation_labels(monkeypatch):
    bits=np.array([17,21,17,21],dtype=np.int64)
    monkeypatch.setattr(m.b4,"geometry",lambda f:(None,None,bits[:len(f)]))
    df=pd.DataFrame([[.5,0,0,0,.5],[np.nan]*5,[.6,0,0,0,.4],[.4,0,.1,0,.5]],columns=m.b4.MP)
    df["x"]=[-1.,np.nan,1.,2.];df["unit"]=[-1.,0.,1.,-1.]
    _,legal,missing=m.log_prior(df)
    p,proof=m.smooth(df,df,["x"])
    altered,_=m.smooth(df,df.assign(unit=999.),["x"])
    assert missing==1 and proof["physical_head_fits"]==1
    assert (p[~legal]==0).all()
    np.testing.assert_allclose(p.sum(1),1,rtol=0,atol=1e-12)
    np.testing.assert_array_equal(p,altered)
    with pytest.raises(ValueError):m.smooth(df.assign(unit=.5),df,["x"])



def test_pooled_and_per_window_denominators_do_not_get_mixed(tmp_path,monkeypatch):
    from pathlib import Path
    monkeypatch.setattr(m,"OUT",tmp_path)
    root=tmp_path/"synthetic"/"smooth"; windows=("2023-24_2023-11","2024-25_2024-11")
    for i,w in enumerate(windows):
        frame=pd.DataFrame({"match_id":np.arange(2**32+i*3,2**32+(i+1)*3,dtype=np.int64).repeat(2),
              "window_id":w,"market_key":"card_asian","side_tag":["home","away"]*3,
              "line":.5,"price_origin":"observed","pure_unit":[1.,-1.]*3,"pnl_w":[.8,-1.]*3,
              "unbeaten":[1,0]*3,"hit":[1,0]*3,"sales_day":"2024-01-01"})
        for j,key in enumerate((m.L,m.D,m.S,m.F)):frame[key]=np.arange(6)/(j+1)
        d=root/w;d.mkdir(parents=True);f=d/"predictions.parquet";frame.to_parquet(f,index=False)
        for csv in ("metrics.csv","correlations.csv"):(d/csv).write_text("synthetic\n",encoding="utf-8")
        m.t.json_write(d/"complete.json",dict(route="smooth",window=w,contract_sha256=m.CERT,
                     script_sha256=m.t.sha_file(Path(m.__file__)),status="DIAGNOSTIC_ONLY",
                     wall_seconds=.1,peak_rss_mib=8.,
                     outputs={k:m.t.sha_file(d/k) for k in (f.name,"metrics.csv","correlations.csv")}))
        # 若误走训练路径，会因为假数据不匹配而失败；有效回执必须在任何 fit 前直接复用。
        assert m.run_one((w,"smooth","synthetic"))==(.1,8.)
    m.summarize("synthetic","smooth",windows)
    result=pd.read_csv(root/"summary_2w"/"metrics.csv")
    ks=result.groupby("coverage_rule").top_k.first().to_dict()
    assert ks=={"per_window_ceil_10pct_retrospective":2,"pooled_ceil_10pct_retrospective":1}
    m.summarize("synthetic","smooth",windows)
    (root/windows[0]/"metrics.csv").write_text("altered",encoding="utf-8")
    with pytest.raises(ValueError,match="cached output changed"):m.run_one((windows[0],"smooth","synthetic"))
