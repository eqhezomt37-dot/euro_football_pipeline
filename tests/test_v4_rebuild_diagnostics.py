"""离线小样本：来源并集、因果波次、独立市场与训练/压力隔离。"""
import numpy as np
import pandas as pd
import pytest
from scripts import v4_rebuild_diagnostics as d


def frame(n=12):
    rows=[]
    for j in range(n):
        ts=pd.Timestamp("2024-11-04T10:00Z")+pd.Timedelta(hours=j)
        for k,m in enumerate(d.MARKETS):
            z=dict(match_id=np.int64(j+1),market_key=m,kickoff_utc=ts+pd.Timedelta(minutes=20),
                   decision_at=ts,sales_day=ts.strftime("%Y-%m-%d"),side_tag="home",line=0.,
                   price_origin="observed",eligible=True,unit=[1.,0.,-1.][k],hk_odds=.8,
                   mcat=m,quote_bookmaker="Titan_Crown" if k==2 else "Bet365",
                   has_crown_parent=k==2)
            z.update(zip(d.P, ([.23,0,.11,0,.66],[.15,0,.33,0,.52],[.1,0,.15,0,.75])[k]))
            rows.append(z)
    return pd.DataFrame(rows).astype({"match_id":"int64"})


def test_crown_union_not_double():
    f=frame(10);sel=f[f.mcat.eq("card")].copy()
    out=d.audit_crown_tail(f,sel);pool,decile,selected=out["layers"]
    assert (pool["rows"],pool["direct"],pool["with_parent"],pool["direct_or_parent"])==(30,10,10,10)
    assert decile["rows"]==3 and decile["share"]==1 and selected["share"]==1
    delta=out["selected_deletion_only"][0];assert delta["before"]["pure_u"]==-10 and delta["delta"]["pure_u"]==10
    assert delta["excluding"]["unbeaten"] is None and delta["delta"]["roi"] is None


def test_parent_only_unknown_and_selection_integrity():
    f=frame(2);f.loc[0,["quote_bookmaker","has_crown_parent"]]=["model_derived",True]
    assert d.crown(f).sum()==3
    with pytest.raises(ValueError):
        d.crown(f.assign(has_crown_parent="unknown"))
    with pytest.raises(ValueError,match="正式单重复"):
        d.audit_crown_tail(f,f.iloc[:2])
    with pytest.raises(ValueError,match="不在同一母池"):
        d.audit_crown_tail(f,f.iloc[:1].assign(match_id=np.int64(101)))


def test_rank_layers_and_ties():
    f=frame(10);s=f[f.mcat.eq("goal")]
    out=d.diagnose_cross_market_competition(f,s)
    assert [r["unbeaten"] for r in out["ranks"]]==[0.,1.,1.]
    assert [r["rows"] for r in out["ranks"]]==[10]*3
    assert sum(r["rows"] for r in out["gap_slices"])==10 and out["gap_slices"][0]["rows"]==10
    res=next(r for r in out["calibration"] if r["market"]=="goal" and r["layer"]=="selected")
    assert res["predicted_unbeaten"]==pytest.approx(.77) and res["predicted_minus_actual"]==pytest.approx(-.23)
    pd.testing.assert_frame_equal(d.rank(d.scores(f),"ev_unit").reset_index(drop=True),
                                  d.rank(d.scores(f.sample(frac=1,random_state=2)),"ev_unit").reset_index(drop=True))


def test_signed_rank_accepts_explicit_mark():
    f=frame(2);f["is_selected"]=f.mcat.eq("goal")
    assert len(d.diagnose_cross_market_competition(f)["calibration"])==6
    with pytest.raises(ValueError,match="显式"):
        d.diagnose_cross_market_competition(f.drop(columns="is_selected"))


def test_pnb_week_is_causal_and_floor_water_are_hard():
    f=frame(12)
    # 原始 card 分数大但实际与选单无关；若低水先拒绝，再按不败概率优先。
    f.loc[f.mcat.eq("card"),"hk_odds"]=.69
    frozen=d.select_constrained_pnb(f,.10,6)
    assert len(frozen)==6 and list(frozen.match_id)==list(range(1,7)) and set(frozen.mcat)=={"corner"}
    later=f.copy();later.loc[later.match_id.gt(6),d.P]=[0,0,0,0,1.]
    pd.testing.assert_frame_equal(d.select_constrained_pnb(later,.10,6),frozen)
    changed_units=f.assign(unit=-f.unit)
    assert list(d.select_constrained_pnb(changed_units,.10,6).match_id)==list(frozen.match_id)
    with pytest.raises(ValueError):
        d.select_constrained_pnb(f,.12,10)
    f.loc[:2,d.P]=[.6,0,0,0,.4]
    assert 1 not in d.select_constrained_pnb(f,.06,6).match_id.values


def test_weights_not_applied_to_holdout_or_native_rows():
    f=frame(1);f.loc[[1,2],"price_origin"]="model_derived";f["has_crown_parent"]=True
    np.testing.assert_allclose(d.training_weights(f,.5,False),[.5,.5,.5])
    np.testing.assert_allclose(d.training_weights(f,.5,True),[.5,.25,.25])
    np.testing.assert_allclose(d.training_weights(f,0.,True),[0,0,0])
    assert f.unit.tolist()==[1.,0.,-1.] and len(f)==3


def test_market_only_has_no_team_or_ref_or_postmatch_features():
    f=frame(2)
    for c in d.MARKET_X:
        if c not in f:f[c]=.1
    f=f.assign(kind="hcap",ref_cards_bayes=999.,has_live_xi_mask=1,water_edge_eff=0.42)
    x=d.market_features(f)
    assert {"line","hk_odds","mcat_corner","early_to_t20_line_delta"}<=set(x)
    assert not {"unit","match_id","ref_cards_bayes","has_live_xi_mask","water_edge_eff"} & set(x)
    pd.testing.assert_frame_equal(
        x, d.market_features(f.assign(unit=999.,ref_cards_bayes=-999.,water_edge_eff=-9.9))
    )


@pytest.mark.parametrize("arm",d.ARMS)
def test_same_48_48_36_plan(arm):
    assert d.config_arm(arm)==(("goal",48),("corner",48),("card",36))


def test_mature_only_no_pressure_and_no_future():
    t=pd.Timestamp("2025-03-01",tz="UTC");f=frame(2)
    f=f.assign(season="2024-25",_ready=t-pd.Timedelta(days=2),_decision=t-pd.Timedelta(days=2))
    f.loc[f.match_id.eq(2),"_ready"]=t+pd.Timedelta(minutes=1)
    assert list(d.split_rows(f,t,48,("goal",)).match_id)==[1]
    with pytest.raises(ValueError,match="压力季"):
        d.split_rows(f.assign(season="2026-27"),t,48,("goal",))


def test_receipt_stops_fake_t20_and_non_smoke():
    r=dict(role="dev",probe=False,science_fits=0,market_count=20,features=d.base.features(),
           feature_missing_contract="v4.native_missing.v1",schema=d.PROXY)
    assert d.validate_source(r,"dev","proxy",True)=="legacy_proxy_smoke"
    for ledger,smoke in (("strict",True),("strict",False),("proxy",False)):
        with pytest.raises(ValueError):
            d.validate_source(r,"dev",ledger,smoke)
    assert d.validate_source(dict(r,schema=d.STRICT,clock_provenance_version=2),"dev","strict",False)=="strict"


def test_no_fake_probabilities_decimal_ids():
    f=frame(1)
    with pytest.raises(ValueError):
        d.scores(f.assign(match_id=f.match_id.astype(np.float64)))
    with pytest.raises(ValueError,match="五态"):
        d.scores(f.assign(p_win=2.))
    with pytest.raises(ValueError,match="非法格点"):
        d.scores(f.assign(legal_mask=np.int64(1)))
    with pytest.raises(ValueError,match="强键"):
        d.scores(pd.concat([f,f]))


def test_weight_factorial_and_loss_guard():
    got=d.configs(d.ARMS,d.WEIGHTS,True)
    assert len(got)==10 and len({d.tag(s) for s in got})==10
    assert len(d.SIX)==6 and "2024-25_2024-11" in d.SIX

def test_selected_must_match_clock_and_quote():
    f=frame(3)
    with pytest.raises(ValueError,match="不一致"):
        d.audit_crown_tail(f,f.iloc[:1].assign(hk_odds=1.9))


def test_ev_rank_twin_uses_identical_capacity_and_opportunities():
    f=frame(12)
    f.loc[f.mcat.eq("card"),"eligible"]=False
    p=d.select_constrained_pnb(f,.1,6)
    e=d._constrained(f,.1,6,"ev_unit")
    assert list(p.match_id)==list(e.match_id) and len(p)==6
    assert set(p.mcat)=={"corner"} and set(e.mcat)=={"goal"}
