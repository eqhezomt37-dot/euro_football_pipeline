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

def test_p2_single_variable_recipes_and_identity():
    def spec(a):return {k:v for k,v in r.V4_REBUILD_6W[a].items() if k!="name"}
    base=spec("Slim39F"); assert len(base["features"])==39
    config=dict(files={"rows.parquet":"a"*64},schema=r.STRICT)
    def ident(arm,extra=None):
        return r.identity(arm,r.SIX[0],False,True,config,r.LIVE+list(r.DYNAMIC),[42,2024],extra_sha=extra)
    for suffix,col in (("WaterDelta","early_to_t20_water_delta"),("LineDelta","early_to_t20_line_delta")):
        a="Slim39F_"+suffix; c=spec(a)
        assert c==dict(base,features=base["features"]+[col])
        assert len(ident(a)["columns"])==40 and "extra_train_dev_sha256" not in ident(a,"b"*64)
    for suffix,w in (("w1",1.),("w05",.5)):
        a="Slim39F_Titan365_"+suffix; assert spec(a)==dict(base,extra_train_weight=w)
        key=ident(a,"b"*64);assert key["extra_train_weight"]==w and len(key["columns"])==39
        assert key["extra_train_dev_sha256"]=="b"*64 and key!=ident(a,"c"*64)
        with pytest.raises(ValueError,match="SHA"):ident(a)
    assert ident("Slim39F")==ident("Slim39F","b"*64)
    assert not set(r.ARMS)&{"Slim39F_WaterDelta","Slim39F_LineDelta","Slim39F_Titan365_w1","Slim39F_Titan365_w05"}


def p2_rows(fi,kick,season,market="goal_line",crown=False):
    kickoff=pd.Timestamp(kick,tz="UTC");cut=kickoff-pd.Timedelta(minutes=20);ready=kickoff+pd.Timedelta(minutes=150)
    ah=market=="corner_asian"
    sides=["home","away"] if ah else ["over","under"]
    return [dict(match_id=np.int64(fi),season=season,market_key=market,side=side,side_tag=side,
                 kind="hcap" if ah else "total",mcat="corner" if ah else "goal",line=0. if ah else 2.5,
                 hk_odds=.9,unit=y,y_unb=int(y>=0),kickoff_utc=kickoff,_decision=cut,decision_at=cut,_ready=ready,
                 label_available_at=ready,price_origin="observed",
                 quote_price_kind="titan_close_backfill" if ah else "observed_tick",
                 quote_bookmaker=("Titan_Crown" if crown else "Titan_365") if ah else "Bet365",
                 source_bookmaker=("Titan_Crown" if crown else "Titan_365") if ah else "Bet365",
                 quote_time=pd.NaT if ah else cut,has_crown_parent=crown,has_titan_close_parent=ah,
                 fixture_uses_close_proxy=ah,provider_parents=json.dumps({"corner_asian":None} if ah else {"goal_line":cut.isoformat()}))
            for side,y in zip(sides,(-1.,1.))]


def test_365_source_crown_antijoin_validation_and_weights():
    rows=[]
    for y in range(2019,2026):
        rows+=p2_rows(3000000000+y,f"{y}-10-15",f"{y}-{str(y+1)[-2:]}")
    # Same fixture IDs, different market keys; one future within/beyond the validation window.
    fixtures=[(4000000001,"2023-10-30","2023-24"),(4000000002,"2023-11-01 01:00","2023-24"),
              (4000000003,"2023-12-01","2023-24"),(4000000004,"2023-10-28","2023-24")]
    for i,k,season in fixtures:rows+=p2_rows(i,k,season)
    strict=pd.DataFrame(rows); assert strict.match_id.dtype==np.int64
    proxy=pd.concat([strict,pd.DataFrame([r0 for i,k,season in fixtures for r0 in p2_rows(i,k,season,"corner_asian",i==4000000004)])],ignore_index=True)
    extra_keys,proof=r.extract_extra_keys(strict,proxy)
    assert proof["excluded_crown_rows"]==2 and proof["added_rows"]==6
    extra=proxy.loc[pd.MultiIndex.from_frame(proxy[r.EXTRA_KEY]).isin(pd.MultiIndex.from_frame(extra_keys))].copy()
    assert not extra.has_crown_parent.any() and not extra.duplicated(r.EXTRA_KEY).any()
    # Raw proxy may contain an explicit, quarantined Crown; it must never reach append.
    with pytest.raises(ValueError,match="皇冠"):r.check_extra_rows(proxy.loc[proxy.has_crown_parent])
    broken=proxy.copy();broken.loc[broken.has_crown_parent,"has_crown_parent"]=False
    with pytest.raises(ValueError,match="来源|皇冠"):r.extract_extra_keys(strict,broken)
    with pytest.raises(ValueError,match="重复"):r.extract_extra_keys(strict,pd.concat([proxy,proxy.iloc[:1]]))
    bad=proxy.copy();bad.loc[bad.quote_bookmaker.eq("Titan_365"),"quote_bookmaker"]="Unknown"
    with pytest.raises(ValueError,match="来源"):r.extract_extra_keys(strict,bad)
    bad=extra.copy();bad.loc[bad.index[0],"_ready"]=bad["_decision"].iat[0]
    with pytest.raises(ValueError,match="时钟"):r.check_extra_rows(bad)
    bad=extra.copy();bad.loc[bad.index[0],"season"]="2026-27"
    with pytest.raises(ValueError,match="压力"):r.check_extra_rows(bad)
    cut,valid=r.target_window(strict,"2023-24_2023-11",None);v0=valid.copy(deep=True)
    base=r.split_history(strict,cut,48,("goal","corner"))
    key0=strict[r.EXTRA_KEY].copy()
    for suffix,w in (("w1",1.),("w05",.5)):
        arm="Slim39F_Titan365_"+suffix
        tr=r.append_extra_train(base,extra,valid,cut,48,("goal","corner"),arm)
        ext=tr.loc[tr._extra_training]
        assert len(ext)==2 and ext.match_id.tolist()==[4000000001]*2 and ext._ready.le(cut).all()
        assert not tr.duplicated(r.EXTRA_KEY).any() and not set(tr.match_id)&set(valid.match_id)
        y=np.searchsorted(r.U,tr.unit.to_numpy());mask=np.full(len(tr),31,dtype=np.int64)
        weights,h=r.head_weights_hist(tr,y,mask,arm,cut)
        np.testing.assert_array_equal(weights,np.r_[np.ones(len(base)),w,w])
        assert h==r.fold_hist(base,y[:len(base)],mask[:len(base)],None,"Slim39F",cut)
        assert "_extra_training" not in valid and "_extra_training" not in base
        pd.testing.assert_frame_equal(valid,v0)
        pd.testing.assert_frame_equal(key0,strict[r.EXTRA_KEY])
    # An existing strict business identity may never be inserted a second time, even with a different line.
    strict_with=base.copy()
    strict_with=pd.concat([strict_with,extra.loc[extra.match_id.eq(4000000001)].assign(line=1.)],ignore_index=True)
    with pytest.raises(ValueError,match="重复"):r.append_extra_train(strict_with,extra,valid,cut,48,("goal","corner"),"Slim39F_Titan365_w1")


def test_old_arm_extra_path_is_rejected(tmp_path,monkeypatch):
    def no_load(*a,**k):pytest.fail("old arm unexpectedly loads/signs extra source")
    monkeypatch.setattr(r,"extra_source_receipt",no_load)
    with pytest.raises(ValueError,match="必须匹配"):
        r.main(["--arms","Slim39F","--windows",r.SIX[0],"--out-root",str(tmp_path),
                "--eval-only","--train-extra-dev",str(tmp_path/"missing.parquet")])


def assert_none(x):
    assert x is None

def test_extra_derived_parent_and_clock_contract():
    rows=[r0 for y in range(2019,2026) for r0 in p2_rows(5000000000+y,f"{y}-10-15",f"{y}-{str(y+1)[-2:]}")]
    strict=pd.DataFrame(rows)
    native=pd.DataFrame(p2_rows(5000002023,"2023-10-15","2023-24","corner_asian"))
    d=native.assign(market_key="corner_asian_half",price_origin="model_derived",
                    quote_bookmaker="model_derived",source_bookmaker="model_derived",quote_price_kind="model_derived")
    proxy=pd.concat([strict,native,d],ignore_index=True)
    keys,report=r.extract_extra_keys(strict,proxy)
    assert report["native_rows"]==2 and report["derived_rows"]==2 and len(keys)==4
    no_parent=proxy.loc[proxy.market_key.ne("corner_asian")]
    with pytest.raises(ValueError,match="父盘"):r.extract_extra_keys(strict,no_parent)
    wrong_parent=proxy.copy()
    wrong_parent.loc[wrong_parent.market_key.eq("corner_asian_half"),"provider_parents"]=json.dumps({"corner_asian":None,"corner_line":"2027-01-01T00:00:00Z"})
    with pytest.raises(ValueError,match="父报价"):r.extract_extra_keys(strict,wrong_parent)

def close_case():
    rows=[]
    for fid,kick in ((6000000101,"2023-10-10"),(6000000102,"2023-11-01 01:00"),(6000000103,"2023-12-10")):
        for key in (*r.recipes.CORNER_CLOSE_ALL,"goal_line","card_line"):
            ah="asian" in key; half=key.endswith(("half","h1"))
            rr=p2_rows(fid,kick,"2023-24","corner_asian" if ah else "goal_line")
            for item in rr:
                item.update(market_key=key,mcat="goal" if key=="goal_line" else "card" if key=="card_line" else "corner",
                            kind="hcap" if ah else "team_total" if key.startswith(("home_","away_")) else "total",
                            is_half=int(half),is_star=int(key in r.recipes.CORNER_CLOSE_AH and key!="corner_asian"),
                            quote_time=item["_decision"],quote_timing="provider_last_tick_reconstruction",price_origin="observed",
                            quote_bookmaker="Bet365",source_bookmaker="Bet365",has_titan_close_parent=False,
                            fixture_uses_close_proxy=False,quote_price_kind="observed_tick")
            rows+=rr
    strict=pd.DataFrame(rows);strict["legal_mask"]=r.b4.geometry(strict)[2]
    # Parent sources supplement raw verification; train and validation share identical columns after loading.
    strict["parent_sources"]="{}"
    close=strict.loc[strict.mcat.eq("corner")].copy()
    def parents(k):
        keys=([k] if k in r.CLOSE_NATIVE else list(r.CLOSE_NATIVE) if k=="corner_asian_half" or k.endswith("_h1")
              else ["corner_asian","corner_line"])
        return json.dumps({k:"Bet365_closing" for k in keys})
    close["parent_sources"]=close.market_key.map(parents)
    native=close.market_key.isin(r.CLOSE_NATIVE)
    close["source_bookmaker"]=np.where(native,"Bet365_closing","model_derived")
    close["quote_bookmaker"]=close.source_bookmaker
    close["price_origin"]=np.where(native,"observed","model_derived")
    close["quote_timing"]="untimed_close_training_only";close["quote_time"]=close.quote_time.where(False if close.empty else close.quote_time.isna())
    close["fixture_uses_close_proxy"]=True
    close["hk_odds"]=close.hk_odds+0.1
    close["unit"]=-close.unit
    close["y_unb"]=(close.unit>=0).astype(strict.y_unb.dtype)
    return strict,close


def test_close_six_vs_eight_train_only():
    strict,close=close_case();r.check_corner_close_rows(close,strict)
    cut,z=r.target_window(strict,"2023-24_2023-11",None);z0=z.copy(deep=True)
    tr=r.split_history(strict,cut,48,("goal","corner","card"));tr0=tr.copy(deep=True)
    for arm,n in (("Slim39F_CornerAH_AllClose",6),("Slim39F_AllCorner_AllClose",8)):
        spec=r.V4_REBUILD_6W[arm];assert len(spec["features"])==39 and len(spec["corner_close_markets"])==n
        assert {k:v for k,v in spec.items() if k not in ("name","corner_close_markets")}=={k:v for k,v in r.V4_REBUILD_6W["Slim39F"].items() if k!="name"}
        out=r.replace_corner_train(tr,close,z,cut,48,("goal","corner","card"),arm)
        change=out.market_key.isin(spec["corner_close_markets"])
        assert int(change.sum())==2*n and out.loc[change,"quote_time"].isna().all()
        assert out.loc[change,"match_id"].eq(np.int64(6000000101)).all()
        pd.testing.assert_frame_equal(out.loc[~change].reset_index(drop=True),tr.loc[~tr.market_key.isin(spec["corner_close_markets"])].reset_index(drop=True),check_exact=True)
        pd.testing.assert_frame_equal(z,z0);pd.testing.assert_frame_equal(tr,tr0)
        assert not set(out.match_id)&set(z.match_id)
    bad=close.copy();bad.loc[bad.index[0],"has_crown_parent"]=True
    with pytest.raises(ValueError,match="皇冠"):r.check_corner_close_rows(bad,strict)
    bad=close.assign(season="2026-27")
    with pytest.raises(ValueError,match="压力"):r.check_corner_close_rows(bad,strict)
    bad=close.assign(match_id=close.match_id+100)
    with pytest.raises(ValueError,match="身份|场次|时钟"):r.check_corner_close_rows(bad,strict)
    bad=close.copy();bad.loc[bad.index[0],"quote_time"]=bad._decision.iat[0]
    with pytest.raises(ValueError,match="时钟"):r.check_corner_close_rows(bad,strict)
    with pytest.raises(ValueError,match="重复"):r.check_corner_close_rows(pd.concat([close,close.iloc[:1]]),strict)
    bad=close.copy();ix=bad.index[bad.market_key.eq("away_corner_ft")][0]
    bad.loc[ix,"parent_sources"]=json.dumps({"corner_asian":"Titan_Crown","corner_line":"Bet365_closing"})
    with pytest.raises(ValueError,match="皇冠"):r.check_corner_close_rows(bad,strict)


def test_close_identity_and_audit_input_fail_closed(tmp_path):
    rec={"schema":r.STRICT,"rows":1,"files":{"rows.parquet":"a"*64}}
    a="Slim39F_CornerAH_AllClose"
    ids=lambda arm,sha:r.identity(arm,r.SIX[0],False,True,rec,r.LIVE,close_sha=sha)
    assert ids(a,"b"*64)["corner_close_dev_sha256"]=="b"*64 and ids(a,"b"*64)!=ids(a,"c"*64)
    assert ids("Slim39F",None)==ids("Slim39F","b"*64)
    with pytest.raises(ValueError,match="SHA"):ids(a,None)
    audit=tmp_path/"close_contract_audit.parquet"
    with pytest.raises(ValueError,match="报价审计"):r.corner_close_receipt(audit,rec)
    p=tmp_path/"corner_close_dev.parquet";p.write_bytes(b"not a feature table")
    (tmp_path/"receipt.json").write_text(json.dumps({"status":"AUDIT_ONLY","training_ready":False}),encoding="utf-8")
    with pytest.raises(ValueError,match="BLOCKED"):r.corner_close_receipt(p,rec)


def test_closing_source_units_sign_and_new_line_settlement():
    from scripts.v4_build_corner_close_train import close_values,rows_at
    assert close_values("corner_asian",1.5,.9,.8,True)=={"line":-1.5,"home":1.9,"away":1.8}
    assert close_values("corner_line",9.5,.9,.8,True)=={"line":9.5,"over":1.9,"under":1.8}
    assert close_values("corner_line",9.5,1.,2.) is None
    # Loader uses authoritative actual corner facts, not previous row label.
    fact={"主队全场角球":5,"客队全场角球":4}
    ko=pd.Timestamp("2023-10-10T12:00:00Z");cut=ko-pd.Timedelta(minutes=20);ready=ko+pd.Timedelta(minutes=150)
    make=lambda ln:{"corner_line":(None,{"line":ln,"over":1.9,"under":1.9},"Bet365_closing","untimed_close")}
    a=rows_at(np.int64(6000000001),make(8.5),ko,cut,ready,fact,True)
    b=rows_at(np.int64(6000000001),make(9.5),ko,cut,ready,fact,True)
    assert [x["unit"] for x in a]==[1.,-1.] and [x["unit"] for x in b]==[-1.,1.]
    assert all(x["quote_time"] is None and not x["has_crown_parent"] for x in b)

def test_scoped_sql_fails_closed_and_projected_schedule():
    import sqlite3
    from collections import Counter
    from scripts.v4_build_corner_close_train import ScopedSQL
    g=ScopedSQL.__new__(ScopedSQL)
    g.roster={6000000001};g.history={6000000001};g.team=["A"]
    g.calls=Counter();g.scope={"schedule_limit":"2026-06-01T00:00:00Z"}
    # In-memory synthetic database only: scope must exclude pressure result
    # while permitting named club schedule metadata without a result column.
    with sqlite3.connect(":memory:") as c:
        c.execute("CREATE TABLE fixtures(fixture_id INTEGER,league_id INTEGER,kickoff_utc TEXT,home_team TEXT,away_team TEXT,status TEXT,score TEXT)")
        c.executemany("INSERT INTO fixtures VALUES (?,?,?,?,?,?,?)",[
            (6000000001,1,"2025-05-01T10:00:00Z","A","B","finished","3-1"),
            (6000000002,2,"2025-05-03T10:00:00Z","A","C","finished","4-0"),
            (6000000003,1,"2026-09-01T10:00:00Z","A","B","finished","8-0")])
        sql,args=g.rewrite("SELECT fixture_id,score FROM fixtures")
        assert c.execute(sql,args).fetchall()==[(6000000001,"3-1")]
        sql,args=g.rewrite("SELECT league_id,kickoff_utc,home_team,away_team FROM fixtures WHERE status='finished'")
        assert len(c.execute(sql,args).fetchall())==2
        assert "score" not in sql
    for q in ("DELETE FROM fixtures","SELECT score FROM main.fixtures","SELECT * FROM shadow_labels"):
        with pytest.raises(ValueError):g.rewrite(q)


def test_pitch_scope_accepts_full_year_pair_and_rejects_unrelated_identity():
    import sqlite3
    from scripts.v4_build_corner_close_train import pitch_scope_map
    from model.features.match_spine import LEAGUE_BY_ID
    lg="法甲";lid=next(k for k,v in LEAGUE_BY_ID.items() if v==lg)
    meta=[(6000000001,lid,"21/22","2021-08-13T19:00:00Z","Lorient","Monaco")]
    payload=lambda pid,h="Lorient",a="Monaco":json.dumps(dict(id=pid,date="2021-08-13",
                                                           home_team={"name":h},away_team={"name":a}))
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE context_raw(source,competition,season,match_id,kind,payload)")
        db.executemany("INSERT INTO context_raw VALUES ('PitchAPI',?,?,?,?,?)", [
            (lg,"2021/2022","p1","fixture",payload("p1")),
            (lg,"2021/2022","other","fixture",payload("other",a="PSG")),
            (lg,"2026/2027","pressure","fixture",payload("pressure")),
        ])
        ids,coverage=pitch_scope_map(db,meta)
        assert ids==[(6000000001,"p1")] and coverage["2021-22"]==1 and coverage["2019-20"]==0
        db.execute("INSERT INTO context_raw VALUES ('PitchAPI',?,?,?,?,?)",
                   (lg,"2021/2022","duplicate","fixture",payload("duplicate")))
        with pytest.raises(ValueError,match="ambiguous Pitch"):
            pitch_scope_map(db,meta)


def test_aa_rejects_sub_tolerance_drift_and_strata_preserve_missingness():
    from scripts.v4_build_corner_close_train import aa_feature_stats,stratified_aa
    ss=sorted(r.DEV_SEASONS)
    meta=[];rows=[]
    for i,season in enumerate(ss):
        for j in range(43):
            fid=6_000_000_000+i*100+j
            meta.append(dict(match_id=fid,season=season,kickoff=f"{season[:4]}-08-{j//2+1:02d}"))
            # Only final five seasons have sources and positive sentinels at index 1
            vals={c:(.5 if i>=2 and j==1 else np.nan) for c in r.LIVE}
            rows.append({"match_id":fid,"_merge":"both","unit_old":1.,"unit_new":1.,"hk_odds_old":.8,"hk_odds_new":.8,
                         **{c+"_old":v for c,v in vals.items()},**{c+"_new":v for c,v in vals.items()}})
    x=pd.DataFrame(rows)
    strata=stratified_aa(x,meta)
    assert set(strata)==set(ss) and all(v["fixtures"]>=40 and v["exact"] for v in strata.values())
    assert strata[ss[0]]["features"]["xg_edge_all"]["common"]==0
    assert all(strata[s]["features"]["xg_edge_all"]["common"]==1 for s in ss[2:])
    ix=x.xg_edge_all_old.notna()
    x.loc[ix,"xg_edge_all_new"]=.5+1e-13
    assert not aa_feature_stats(x)["xg_edge_all"]["exact"]
    x.loc[ix,"xg_edge_all_new"]=np.nan
    assert aa_feature_stats(x)["xg_edge_all"]["nan_diff"]==5


def test_integrated_identity_no_optional_field_drift():
    # Identity records live source hashes, so edited code must not masquerade as a prior commit.
    # Same provenance and recipe must serialize identically regardless of inactive optional inputs.
    rec={"schema":r.STRICT,"files":{"rows.parquet":"a"*64}}
    args=("Slim39F",r.SIX[0],False,True,rec,r.LIVE,[42,2024])
    canonical=lambda x:json.dumps(x,sort_keys=True,separators=(",",":")).encode()
    base=r.identity(*args)
    supplied=r.identity(*args,ref_sha="b"*64,extra_sha="c"*64,close_sha="d"*64)
    rec["phase2b_sha256"]="e"*64
    assert canonical(base)==canonical(supplied)==canonical(r.identity(*args))
    assert set(base)=={"version","arm","window","smoke","policy_memory","dev","recipe","priors","heads",
                      "source_schema","code","cfg","columns","seeds","freeze","dependencies"}
    assert base["code"]==r.dual.code_sha(r.__file__)
    assert base["dependencies"]["v4_recipes.py"]==r.dual.code_sha(r.recipes.__file__)
    assert base["recipe"]==r.recipes.SLIM39 and len(base["columns"])==39
    assert not set(r.ARMS)&set(r.recipes.PHASE2B_ARMS)


@pytest.mark.parametrize("arm,flag,route",[
    ("Slim39F_Titan365_w1","--train-extra-dev","extra"),
    ("Slim39F_AllCorner_AllClose","--train-corner-close-dev","close"),
    ("Slim39F_add_cross_accuracy8","--phase2b-sidecar","sidecar"),
])
def test_integrated_three_route_explicit_binding(tmp_path,monkeypatch,arm,flag,route):
    import inspect
    src=tmp_path/"source"; (src/"dev").mkdir(parents=True); (src/"stress").mkdir()
    for role in ("dev","stress"):
        (src/role/"receipt.json").write_text(json.dumps(
            {"role":role,"schema":r.STRICT,"files":{"rows.parquet":"a"*64}}))
    asset=tmp_path/"assets"/"path"
    # Simulate signed inputs only at boundary; individual source signatures tested on real fixture files.
    marker={"extra":"b"*64,"close":"c"*64,"sidecar":"d"*64}
    seen=[]
    def hit(which,value):
        seen.append(which)
        return value
    monkeypatch.setattr(r,"extra_source_receipt",lambda *_:hit("extra",{"files":{"rows.parquet":marker["extra"]}}))
    monkeypatch.setattr(r,"corner_close_receipt",lambda *_:hit("close",{"files":{"corner_close_dev.parquet":marker["close"]}}))
    monkeypatch.setattr(r.phase2b,"receipt",lambda _asset,role,_sha:hit("sidecar",{"parquet_sha256":marker["sidecar"] if role=="dev" else "e"*64}))
    monkeypatch.setattr(r,"ROOT",tmp_path/"repo")
    expected=inspect.signature(r.worker)
    bound=[]
    monkeypatch.setattr(r,"worker",lambda *a:bound.append(expected.bind(*a).arguments))
    monkeypatch.setattr(r,"fit_cell",lambda a,w,*_:{"identity":{"arm":a,"window":w}})
    cmd=["--arms",arm,"--windows",r.SIX[0]+",freeze","--source",str(src),
         "--out-root",str(tmp_path/"output"),"--workers","1","--continuous-oof"]
    # Extra protected path uses parent.parent; choose sibling folder so output remains separate.
    r.main(cmd+[flag,str(asset/"dev"/"rows.parquet" if route=="extra" else asset)])
    assert len(bound)==1 and seen==([route,route] if route=="sidecar" else [route])
    kw=bound[0]
    for k,sha_key in (("extra_path","expected_extra_sha"),("close_path","expected_close_sha"),("sidecar","expected_sidecar_sha")):
        if k=={"extra":"extra_path","close":"close_path","sidecar":"sidecar"}[route]:
            assert kw[k] is not None and kw[sha_key]==marker[route]
        else:
            assert kw[k] is None and kw[sha_key] is None
    assert kw["expected_pressure_sidecar_sha"]==("e"*64 if route=="sidecar" else None)
    with pytest.raises(ValueError,match="必须匹配"):r.main(cmd)
    wrong=cmd.copy();wrong[1]="Slim39F"
    with pytest.raises(ValueError,match="必须匹配"):r.main(wrong+[flag,str(asset)])
    invalid=cmd.copy();invalid[1]=arm+","+("Slim39F_Titan365_w1" if route!="extra" else "Slim39F_AllCorner_AllClose")
    with pytest.raises(ValueError,match="互斥"):r.main(invalid+[flag,str(asset)])
    broken=cmd+[flag,str(asset)]
    # Fail in source validation, not after worker startup.
    if route=="extra":
        monkeypatch.setattr(r,"extra_source_receipt",lambda *_:(_ for _ in ()).throw(ValueError("坏签名")))
    elif route=="close":
        monkeypatch.setattr(r,"corner_close_receipt",lambda *_:(_ for _ in ()).throw(ValueError("坏签名")))
    else:
        monkeypatch.setattr(r.phase2b,"receipt",lambda *_:(_ for _ in ()).throw(ValueError("坏签名")))
    with pytest.raises(ValueError,match="坏签名"):r.main(broken)
    assert len(bound)==1


def test_integrated_phase2b_sha_fail_closed():
    rec={"schema":r.STRICT,"files":{"rows.parquet":"a"*64}}
    arm="Slim39F_add_cross_accuracy8"
    args=(arm,r.SIX[0],False,True,rec,r.LIVE+list(r.recipes.PHASE2B_ADDS))
    for bad in (None,"","x"*64,"a"*63):
        rec["phase2b_sha256"]=bad
        with pytest.raises(ValueError,match="SHA"):r.identity(*args)
    rec["phase2b_sha256"]="b"*64;rec["schema"]=r.PROXY
    with pytest.raises(ValueError,match="SHA"):r.identity(*args)
