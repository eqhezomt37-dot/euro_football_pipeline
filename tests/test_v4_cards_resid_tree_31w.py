import numpy as np
import pandas as pd
import pytest

from scripts import v4_cards_resid_tree_31w as rr


def test_forward_folds_never_include_late_labels_or_shared_fixture():
    t = pd.date_range("2023-01-01", periods=9, tz="UTC")
    tr = pd.DataFrame(dict(_decision=t, kickoff_utc=t, _ready=t+pd.Timedelta(hours=3),
                           match_id=np.arange(9,dtype=np.int64)))
    tr.loc[0,"_ready"] = t[-1]
    folds = list(rr.forward_pairs(tr))
    assert [h.index.tolist() for _,h in folds] == [[3,4,5],[6,7,8]]
    for learn, hold in folds:
        assert 0 not in learn.index and learn._ready.max() < hold._decision.min()
        assert set(learn.match_id).isdisjoint(hold.match_id)
    tr.loc[4,"match_id"] = tr.match_id.iloc[0]
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        list(rr.forward_pairs(tr))


def test_reg_changes_only_frozen_tree_package():
    cfg = {"models":{"lightgbm":{"max_depth":6,"reg_lambda":5,"n_estimators":400}}}
    assert rr.recipe(cfg,rr.RAW) is cfg
    reg = rr.recipe(cfg,rr.REG)
    assert reg["models"]["lightgbm"] == {**cfg["models"]["lightgbm"],**rr.REGULARIZED}
    assert cfg["models"]["lightgbm"]["reg_lambda"] == 5


def test_exp04_invalid_probabilities_cannot_pass_golden():
    a = pd.DataFrame({k:[1,2] for k in rr.aa.KEY})
    with pytest.raises((ValueError, RuntimeError, AssertionError),match="exp04"):
        rr.raw_reference(rr.fc.WINDOWS[0],a,np.full((2,5),.2))


def test_xgb_uses_one_base_margin_and_frozen_config():
    cfg = {"models":{"lightgbm":{}, "xgboost":{"max_depth":6}}}
    recipe = rr.recipe(cfg,rr.XGB)
    assert recipe["models"]["xgboost"] == rr.XGB_REG
    assert cfg["models"]["xgboost"] == {"max_depth":6}
    # No effective split/update: the returned posterior must reproduce the input
    # prior, not a uniform posterior or softmax(2*log(prior)).
    tr = pd.DataFrame({"feature":[0.]*10})
    va = tr.iloc[:2].copy()
    prior = np.array([.10,.15,.3,.25,.20])
    pred, count = rr.cd.b4._fit(tr,np.tile(np.arange(5),2),["feature"],"xgboost",recipe,42,None,
                                "cpu","B04_B_5state_init_score",5,
                                prior=lambda f,mask=None: np.tile(prior,(len(f),1)))
    assert count == 1
    np.testing.assert_allclose(pred(va),np.tile(prior,(len(va),1)),atol=1e-6)


def test_corner_fold_filters_market_and_fails_at_outer_cut(monkeypatch):
    dates=pd.to_datetime(["2023-06-01","2023-07-01","2023-09-04","2023-09-05"],utc=True)
    f=pd.DataFrame(dict(kickoff_utc=dates,_decision=dates-pd.Timedelta(minutes=20),
                        _ready=dates+pd.Timedelta(minutes=150),season=["2023-24"]*4,
                        match_id=np.arange(10,14,dtype=np.int64),mcat=["corner","card","corner","card"]))
    w="2023-24_2023-09"
    cfg={"tracks":{"big5_live":{"full_features":[str(i) for i in range(54)]}}}
    monkeypatch.setattr(rr.cd.b4,"_track_plan",lambda *args:(f,[(w,[0,1],[2,3])]))
    monkeypatch.setattr(rr.cd.b4,"contract_quotes",lambda group:group)
    calls=[]
    def enrich(group,arm):
        calls.append((arm,tuple(group.match_id)))
        return group
    monkeypatch.setattr(rr.cd.b4,"enrich",enrich)
    tr,va,cols,cut=rr.corner_pack(None,cfg,w)
    assert calls==[("B04_B_5state_init_score",(10,)),("B04_B_5state_init_score",(12,))]
    assert len(cols)==54 and tr._ready.max()<cut<va._decision.min()
    f.loc[0,"_ready"]=cut
    with pytest.raises((ValueError,RuntimeError),match="maturity"):
        rr.corner_pack(None,cfg,w)


def test_replacement_requires_exact_observation_and_only_changes_card():
    from scripts import v4_fullmarket_resid_archive as ar
    f=pd.DataFrame(dict(window_id=["w"]*4,match_id=np.array([9,3,15,12],dtype=np.int64),
         market_key=["g","c","b1","b2"],side_tag=["over"]*4,price_origin=["observed"]*4,
         mcat=["goal","corner","card","card"],line=[1.5]*4,hk_odds=[.83]*4,
         pure_unit=[1.]*4,pnl_w=[.83]*4,season=["2023-24"]*4,kickoff_utc=["k"]*4,
         decision_at=["t"]*4,sales_day=["d"]*4))
    f[ar.L]=[1.2,1.1,.9,.8]
    f[ar.D]=[.4,.3,.2,.1]
    a=f[f.mcat.eq("card")].iloc[::-1].copy()
    for arm in (ar.X,ar.MIX):
        p=np.array([[.2,0.,0.,0.,.8],[.7,0.,0.,0.,.3]])
        a[[arm+"_"+k for k in rr.aa.PROB]]=p
        a[arm]=p@rr.cd.t.UNIT
    z=ar.replace_card(f,a)
    np.testing.assert_array_equal(z.loc[z.mcat.ne("card"),ar.X],f.loc[f.mcat.ne("card"),ar.D])
    np.testing.assert_allclose(z.loc[z.mcat.eq("card"),ar.X],[-.4,.6])
    for bad in (a.iloc[:1],pd.concat([a,a.iloc[:1]]),a.assign(hk_odds=.8)):
        with pytest.raises((ValueError,RuntimeError,AssertionError)):
            ar.replace_card(f,bad)


def test_risk_and_week_denominators_are_not_sample_denominators():
    from scripts import v4_fullmarket_resid_archive as ar
    z=pd.DataFrame(dict(match_id=np.arange(4,dtype=np.int64),kickoff_utc=pd.date_range("2023-11-01",periods=4),
                        sales_day=["2023-11-01","2023-11-01","2023-11-02","2023-11-03"],
                        pure_unit=[1,-1,0,-.5],pnl_w=[.7,-1,0,-.5],mcat=["goal"]*4,season=["2023-24"]*4))
    z=z.assign(hit=z.pure_unit.gt(0),unbeaten=z.pure_unit.ge(0))
    s=ar.stats(z,weeks=8)
    assert (s["per_week"],s["nonpush_hit"],s["longest_losing_days"])==(.5,1/3,1)
    assert s["max_daily_dd_pure_unit"]==.5 and s["max_daily_dd_pnl_w"]==.8
