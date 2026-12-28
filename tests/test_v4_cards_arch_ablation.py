"""纯预测消融：折内非线性、候选身份、合法概率与日历分母。"""
import numpy as np
import pandas as pd
import pytest

from scripts import v4_cards_arch_ablation as a


def refs(r,s):
    r,s=np.asarray(r),np.asarray(s)
    return pd.DataFrame({"ref_cards_bayes":s*r,"card_ref_inter":s*(r-4.)})


def test_shapes_keep_mirrors_and_no_validation_fit():
    r=np.repeat(np.linspace(1.,9.,31),2);s=np.tile([1.,-1.],31)
    tr=refs(r,s);va=refs([25.,25.,np.nan],[1.,-1.,1.])
    train,val,state=a.spline_frames(tr,va)
    _,_,other=a.spline_frames(tr,tr.iloc[:3])
    np.testing.assert_array_equal(val.ref_spline1,[val.ref_spline1[0],-val.ref_spline1[0],0.])
    assert state==other and (train.ref_spline1[::2].to_numpy()==-train.ref_spline1[1::2].to_numpy()).all()
    assert abs(np.mean(train.ref_spline1*s*r))<1e-10
    for bad in (refs([1,2,3],[1,1,1]).assign(card_ref_inter=9.),
                refs([1,2,3],[1,1,1]).assign(ref_cards_bayes=np.nan)):
        with pytest.raises(ValueError): a.spline_frames(tr,bad)
    with pytest.raises(ValueError): a.spline_frames(refs([4.]*4,[1.]*4),va)
    z=a.TanhScaler().fit(np.array([[-1.],[1.]]))
    np.testing.assert_allclose(z.transform(np.array([[1.]])),3*np.tanh(1./3.))
    assert z.transform(np.array([[1e6]]))[0,0] == 3.


def test_identity_and_illegal_rows_fail_closed():
    d=pd.DataFrame(dict(window_id=["x"]*2,match_id=np.array([2**31+9,2**31+18],dtype=np.int64),
                   market_key=["m"]*2,side_tag=["x"]*2,price_origin=["observed"]*2,prob=[.3,.7]))
    assert a.align_keys(d.iloc[::-1],d).prob.tolist()==[.3,.7]
    for bad in (d.iloc[:1],pd.concat([d,d]),d.assign(match_id=d.match_id.astype("float64"))):
        with pytest.raises(ValueError): a.align_keys(bad,d)
    p=np.array([[.3,0.,.1,0.,.6]])
    a.check_probs(p,p>0,np.array([0.]))
    with pytest.raises(ValueError): a.check_probs(p,p>0,np.array([.5]))
    with pytest.raises(ValueError): a.check_probs(p+1e-13,p>0,np.array([0.]))


def test_block_family_matches_definition_with_empty_days():
    frame=pd.DataFrame(dict(window_id=["old"]*5,sales_day=["2023-08-31","2023-09-04","2023-09-04",
        "2023-09-19","2023-09-30"],brier_S=[.1,.3,.5,.3,.7],brier_A=[.6,.1,.4,.9,.2]))
    # 在足够分母的对照上复核95%分位，再取三候选的家族界。稀疏到空分母时不能报有限区间。
    bounds={"old":("2023-08-31","2023-09-30")}
    days=pd.date_range("2023-08-31",periods=31).strftime("%Y-%m-%d").to_list()
    frame=pd.concat([frame,pd.DataFrame(dict(window_id="old",sales_day=days[::2],brier_S=.4,brier_A=.5))])
    v=frame[["brier_S","brier_A"]].to_numpy()
    ref=a.bootstrap(frame.window_id,frame.sales_day,v,np.ones_like(v),window_bounds=bounds)
    lo,hi=a.family_interval(frame,bounds,"S","A",ref)
    assert lo<=ref["ci_low"]<=ref["ci_high"]<=hi and ref["windows"]["old"]["empty_days"]>0
