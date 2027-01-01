"""Single-factor research contracts. No physical fits or access to pressure data here."""
import json

import numpy as np
import pandas as pd
import pytest

from scripts import v4_clean_rebuild_6w as r


def setup_cases():
    cut=pd.Timestamp("2024-06-01T00:00:00Z")
    ready=pd.DatetimeIndex([cut-pd.Timedelta(days=d) for d in (90,90,60,30,0,-1)])
    f=pd.DataFrame({"match_id":np.array([11,11,22,33,44,55],np.int64),"league":["A","A","B","B","A","A"],
        "season":"2023-24","mcat":"card","referee_valid":["1","1","1","0","1","1"],"kind":"total",
        "side_tag":["over","under","over","over","over","over"],"ref_cards_bayes":[5.,-5.,5.,5.,5.,5.],
        "kickoff_utc":ready-pd.Timedelta(minutes=150),"_ready":ready,"_decision":ready-pd.Timedelta(minutes=170)})
    counts=f[["match_id","league","season","kickoff_utc","_ready"]].drop_duplicates().rename(columns={"_ready":"actual_ready_at"})
    counts["effective_cards"]=[1.,8.,70.,5.,99.]
    return cut,f,counts


def test_registry_and_direction_without_centering():
    def cfg(arm):return {k:v for k,v in r.V4_REBUILD_6W[arm].items() if k!="name"}
    base=cfg("Slim39F"); assert base==cfg("Slim38F") and len(base["features"])==39 and len(set(base["features"]))==39
    assert base["margin_sharpe_clip"]==[-3.,3.] and set(r.recipes.SLIM39_ARMS)<=r.SHOCK
    for new,old in [("center","F_center"),("D1_bin05","Slim38F_D1_bin05"),("D2_zero_water","Slim38F_D2_zero_water")]:
        assert cfg("Slim39F_"+new)==cfg(old)
    for arm,changed in [("WmatchNorm","train_weight"),("TimeDecay","train_weight"),("RefRelative","ref_relative"),("is_over","features")]:
        c=cfg("Slim39F_"+arm)
        assert {k for k in c if c[k]!=base.get(k)}=={changed} and base.keys()<=c.keys()
    baseline=cfg("Slim39F_is_over"); c=cfg("Slim39F_center");assert set(c)-set(baseline)=={"center_by_kind"}
    assert all(baseline[k]==c[k] for k in baseline)
    f=pd.DataFrame({c:[-5.,np.nan,5.] for c in base["features"]})
    f=f.assign(kind=["hcap","total","team_total"],side_tag=["away","over","under"])
    allcols=r.columns("Slim39F_is_over",f.columns); a=r.model_x(f,base["features"],"Slim38F")
    b=r.model_x(f,allcols,"Slim39F_is_over")
    np.testing.assert_array_equal(a,b[:,:-1]);np.testing.assert_array_equal(b[:,-1],[0.,1.,-1.])


def test_weights_prior_decoupled_and_legacy_weighting_unchanged():
    cut,f,_=setup_cases(); f=f.iloc[:5].copy()
    y=np.array([0,0,2,4,4]);m=np.full(5,31); expected=r.history_table(y,m)
    for mode,arm in [("match_norm","WmatchNorm"),("time_decay","TimeDecay")]:
        weight=r.fit_weights(f,mode,cut)
        assert abs(weight.mean()-1)<1e-12 and abs(weight.sum()-len(f))<1e-12
        assert r.fold_hist(f,y,m,weight,"Slim39F_"+arm,cut)==expected
        assert r.history_table(y,m,weight)!=expected
        if mode=="match_norm":
            assert weight[0]==weight[1] and weight[0]*2==weight[2]
            np.testing.assert_allclose(pd.Series(weight).groupby(f.match_id).sum().values,1.25)
        else:
            assert np.all(np.diff(weight)>=0) and weight[0]<weight[-1]
            for market,h in [("card",18.),("corner",24.),("goal",24.)]:
                got=r.fit_weights(f.assign(mcat=market),mode,cut)
                assert got[-1]/got[0]==pytest.approx(2**(90/(365.2425/12)/h))
    legacy=r.fit_weights(f,"match")
    assert legacy.mean()!=1 and r.fold_hist(f,y,m,legacy,"W1_match",cut)==r.history_table(y,m,legacy)
    with pytest.raises(ValueError):r.fit_weights(f,"time_decay",None)


def test_ref_actual_asof_signed_and_structural_zero(tmp_path):
    cut,f,counts=setup_cases();p=tmp_path/"actual.parquet";counts.to_parquet(p,index=False)
    source=r.load_ref_counts(p,r.sha(p));means=r.ref_fold_means(f,source,cut)
    assert means["league"]=={"A":3.,"B":8.} and means["global"]==pytest.approx(14/3)
    assert means["matched"]==means["eligible_fixtures"]==3
    later=source.copy();later.loc[later.actual_ready_at.gt(cut),"effective_cards"]=10000.
    assert r.ref_fold_means(f,later,cut)==means
    # A retrospectively revised count has its own publication clock. Its old match alone does not admit it.
    delayed=source.assign(actual_ready_at=source.actual_ready_at.where(source.match_id.ne(44),cut+pd.Timedelta(1,"s")))
    assert r.ref_fold_means(f,delayed,cut)["league"]["A"]==1.
    pr=f.iloc[[0,1,2,3,4,5]].copy();pr.loc[4,"mcat"]="goal";pr.loc[5,"league"]="new_league"
    pr["card_ref_inter"]=55.;pr["margin_sharpe"]=0.
    cols=["ref_cards_bayes","card_ref_inter","margin_sharpe"]
    from prediction.feature_transforms import matrix
    x=r.model_x(pr,cols,"Slim39F_RefRelative",ref_means=means)
    # Frozen runtime passes feature_transforms as a spec; it must not estimate anything on prediction rows.
    y=matrix(pr,cols,{"ref_relative":True,"ref_league_means":json.loads(json.dumps(means))})
    np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(x[:,0],pr.ref_cards_bayes.to_numpy())
    np.testing.assert_allclose(x[:,1],[2.,-2.,-3.,np.nan,0.,5-14/3],equal_nan=True)
    assert r.ref_fold_means(pr.assign(mcat="corner"),None,cut) is None
    np.testing.assert_array_equal(r.model_x(pr.assign(mcat="corner",referee_valid=0),cols,"Slim39F_RefRelative")[:,1],np.zeros(len(pr)))
    with pytest.raises(ValueError,match="provenance"):r.ref_fold_means(f.assign(referee_valid="maybe"),source,cut)
    with pytest.raises(ValueError):r.ref_fold_means(f,None,cut)
    with pytest.raises(ValueError):r.model_x(pr,cols,"Slim39F_RefRelative")
    with pytest.raises(ValueError):r.load_ref_counts(p,"0"*64)
    oldsha=r.sha(p); pd.concat([counts,counts.iloc[:1]]).to_parquet(p,index=False)
    assert r.sha(p)!=oldsha
    with pytest.raises(ValueError):r.load_ref_counts(p,r.sha(p))


def test_split_head_metadata_accepts_only_float_roundoff(tmp_path):
    # Empty seed list exercises the real metadata gate without fitting or loading trees.
    priors = {"lightgbm": "theory", "xgboost": "empirical"}
    ident = {"arm": "A", "columns": ["x"], "seeds": [], "priors": priors}
    meta = {"arm": "A", "cols": ["x"], "seeds": [], "families": list(priors), "priors": priors,
            "hist": {"n": 1, "state": [0, 1]}, "center_means": {"x": [0.25, 0.0]}}
    def save(fam, value):
        (tmp_path / f"head_{fam}.json").write_text(json.dumps(value), encoding="utf-8")
    save("lightgbm", meta)
    save("xgboost", {**meta, "center_means": {"x": [0.25 + 1e-14, 1e-14]}})
    assert r.load_families(tmp_path, ident, 1)[1]["center_means"] == meta["center_means"]
    for change in ({"center_means": {"x": [0.26, 0.0]}}, {"center_means": {"x": [0.25]}},
                   {"hist": {"n": True, "state": [0, 1]}}, {"hist": {"n": 1.0, "state": [0, 1]}},
                   {"hist": {"n": 1, "state": [1, 0]}}, {"arm": "B"}, {"extra": 0}):
        save("xgboost", {**meta, **change})
        with pytest.raises(ValueError, match="元数据不一致"):
            r.load_families(tmp_path, ident, 1)
