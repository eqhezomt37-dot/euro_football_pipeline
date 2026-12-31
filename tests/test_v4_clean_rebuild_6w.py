"""研究扇出与科学护栏：真时钟、只读压力、五态、同场与水位隔离。"""
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest
from core import unified_quotes as quotes
from scripts import v4_clean_rebuild_6w as r
from scripts import v4_true_t20_rebuild as replay
from scripts.v4_t20_quote_source import universe

def test_all_arms_and_signature_windows():
    assert len(set(r.ARMS))==8 and len(r.SIX)==6
    assert r.SIX[0]=="2023-24_2023-11" and r.SIX[-1]=="2025-26_2026-03"
    assert r.plan(r.ARMS[0])==((("goal","corner"),48),(("card",),36))
    for arm in r.ARMS[1:]:assert [n for _,n in r.plan(arm)]==[60,60,36]
    cols=r.columns(r.ARMS[-1],r.LIVE+list(r.DYNAMIC)+["ref_red_rate"])
    assert len(cols)==55 and len(cols)==len(set(cols))
    with pytest.raises(ValueError):r.columns(r.ARMS[-1],r.LIVE)
    for v in ("x","A0_51f_v3_base,A0_51f_v3_base",""):
        with pytest.raises(ValueError):r.parse_subset(v,r.ARMS)

def test_close_without_clock_is_not_observed_and_crown_propagates(monkeypatch):
    from scripts import v4_t20_quote_source as src
    stamp=pd.Timestamp("2025-01-01T11:00Z")
    q={"corner_asian":(None,{"line":-.25,"home":1.9,"away":2.1},"Titan_Crown","titan_close_backfill"),
       "corner_line":(stamp,{"line":10.5,"over":1.9,"under":2.0},"Bet365","observed")}
    monkeypatch.setattr(src,"markets",lambda *_:[
        dict(market_key="corner_asian",side="home",line=-.25,hk_odds=.9,price_origin="observed"),
        dict(market_key="home_corner_ft",side="over",line=4.5,hk_odds=.9,price_origin="model_derived")])
    z=universe(1,q,decision_at=stamp)
    assert len(z)==2 and all(x["quote_time"] is None and x["has_crown_parent"] and x["has_titan_close_parent"] for x in z)
    assert all(json.loads(x["provider_parents"])["corner_asian"] is None for x in z)
    assert all(np.isnan(x["quote_age_min"]) for x in z)

def test_early_bad_or_conflicting_last_tick_never_falls_back():
    con=sqlite3.connect(":memory:")
    con.execute("create table fixture_odds_history(fixture_id integer,market text,bookmaker text,is_complete integer,ticks_json text,fetched_at text)")
    ts=pd.Timestamp("2025-02-06T11:00Z")
    valid=dict(recorded_at="2025-02-06T10:00:00Z",line=2.,home=1.8,away=2.0)
    bad=dict(valid,recorded_at=ts.isoformat(),closed=True)
    for fid,last in [(1,[bad]),(2,[dict(bad,closed=False),dict(bad,closed=False,line=1.)])]:
        con.execute("insert into fixture_odds_history values(?,?,?,?,?,?)",(fid,"corner_asian","bet365",1,json.dumps([valid,*last]),None))
    got=quotes.read_early_anchor_quotes(con,{1:ts,2:ts})
    assert got[1]=={} and got[2]=={}
    con.close()

def test_coverage_nan_and_missing_are_not_passes():
    for val in ({},{"2025-26":np.nan},{"2025-26":1.01}):
        with pytest.raises(ValueError):replay.validate_corner_coverage(val)

def test_dev_maturity_boundary_includes_equal_excludes_late_and_pressure():
    cut=pd.Timestamp("2025-01-01",tz="UTC")
    f=pd.DataFrame(dict(season=["2024-25","2024-25","2026-27","2024-25"],mcat=["goal"]*4,
        kickoff_utc=[cut-pd.Timedelta(days=1)]*4,_decision=[cut-pd.Timedelta(days=1)]*4,
        _ready=[cut,cut+pd.Timedelta(seconds=1),cut,cut-pd.DateOffset(months=61)]))
    assert r.split_history(f,cut,60,["goal"]).index.tolist()==[0]

def test_water_interventions_do_not_change_execution_price_or_line():
    f=pd.DataFrame(dict(water_edge_eff=[.074,np.nan],mkt_water_skew=[-.076,np.nan],eff_line=[-.25,.25],hk_odds=[.74,.99]))
    original=f.copy();cols=list(f)
    a=r.model_x(f,cols,r.ARMS[5]);b=r.model_x(f,cols,r.ARMS[6])
    assert a[0,0]==pytest.approx(.05) and a[0,1]==pytest.approx(-.10) and np.isnan(a[1,0])
    assert (b[:,1]==0).all() and b[0,0]==.074 and b[0,2]==-.25
    pd.testing.assert_frame_equal(original,f)

def test_legal_prior_fallback_and_prior_free():
    mask=np.array([17,31],np.int64);f=pd.DataFrame(np.nan,index=[0,1],columns=r.b4.MP)
    p=np.exp(r.prior(r.THEORY,f,mask,{}))
    assert p[0,0]==pytest.approx(.5) and p[0,-1]==pytest.approx(.5)
    assert r.prior("none",f,mask,{}) is None
    h=np.exp(r.prior(r.EMPIRICAL,f,mask,{"17":[.2,0,0,0,.8]}))
    assert h[0,-1]==pytest.approx(.8) and h[1,1]==pytest.approx(.2)
    with pytest.raises(ValueError):r.legality(np.ones((2,5))*.2,mask)
    assert r.legality(r.bits(mask)/r.bits(mask).sum(1)[:,None],mask).shape==(2,5)

def test_same_match_and_opposite_swaps_are_not_identical():
    q=pd.DataFrame(dict(match_id=np.array([2**31+42,2**31+42,2**31+43],np.int64),
        market_key=["goal_line"]*3,side_tag=["over","under","over"],line=[2.5]*3,price_origin=["observed"]*3))
    a=r.top(q,[.8,.9,.5]);b=r.top(q,[.91,.9,.5]);o=r.paired_overlap(a,b)
    assert o["jaccard"]==0 and o["turnover"]==1 and len(a)==1

def test_weekly_cap_does_not_peek_at_later_stronger_score():
    d=pd.date_range("2025-02-03",periods=3,tz="UTC");f=pd.DataFrame(dict(decision_at=d,sales_day=d.astype(str),
        risk_or_ev=[.12,.13,10.],match_id=np.arange(3,dtype=np.int64)+1,market_key="goal_line",side_tag="over",line=2.5,price_origin="observed"))
    assert r.daycap(f,2).match_id.tolist()==[1,2]


def test_future_1900_has_no_early_anchor_or_fake_delta():
    utc=lambda x:pd.Timestamp("2025-03-01 "+x,tz="UTC")
    assert replay.preceding_early(utc("11:15"),utc("10:55")) is None
    assert replay.preceding_early(utc("11:20"),utc("11:00"))==utc("11:00")


def test_pressure_features_keep_history_but_train_spine_never_contains_pressure():
    f=pd.DataFrame(dict(season=["2025-26","2026-27"],fixture_id=np.array([1,2],np.int64),
        kickoff_utc=pd.to_datetime(["2025-11-01","2026-11-01"],utc=True),status=["finished"]*2))
    for role,expected in (("dev",[1]),("stress",[1,2])):
        q=replay.Replay(role,None,generation_schema=replay.STRICT7,seasons="7s")
        assert q.spine(f).fixture_id.tolist()==expected
        assert q.roster_counts=={"finished":1}


def test_formal_history_requires_explicit_fit_budget(tmp_path):
    with pytest.raises(ValueError,match="前置拟合未获预算"):
        r.main(["--arms",r.ARMS[0],"--windows",r.SIX[0],"--out-root",str(r.ROOT.parent/"not-created"/tmp_path.name)])


def test_true_observed_excludes_close_proxy():
    df = pd.DataFrame(dict(
        price_origin=["observed", "observed", "observed", "model_derived"],
        fixture_uses_close_proxy=[False, True, False, False],
        quote_price_kind=["observed_tick", "titan_close_backfill", "titan_close_backfill", "model_derived"],
    ))
    assert r.is_true_observed(df).tolist() == [True, False, False, False]


def test_feature_ladder_contracts():
    rc=r.recipes
    raw=set(rc.FEATURES_51)|set(rc.MARKET_X)|set(rc.PLUS_READY)|{"kind","mcat","side_tag"}
    wanted={
        "R0_market_only": rc.R0_FEATURES,
        "Core26F": [c for c in rc.FEATURES_51 if c in (
            "margin_mean","margin_sharpe","line_adv","tgt_unit_mean","mkt_water_skew",
            "imp_1x2_h_prob","imp_1x2_d_prob","xm_hcap_cor_dir","xm_cor_to_goal","xm_half_cor_ratio",
            "sos_edge_all","luck_overperf","rank_diff_dir","games_14d_dir","ref_cards_bayes",
            "ref_home_bias_dir","card_ref_inter","ref_mkt_unit","new_coach_w5_dir","live_xi_overlap_dir",
            "live_xi_foul_dir","live_xi_cards_dir","live_xi_mins_share_dir","state_adj_event_edge",
            "state_adj_corner_shift","ad_event_edge")],
        "Slim38F": [c for c in rc.FEATURES_51 if c not in (
            "live_unexpected_out_dir","live_unexpected_in_dir","is_max100","water_edge_eff",
            "imp_1x2_gap","fifa_callups_dir","fifa_starters_dir","fifa_mins_dir","pts_gap_dir",
            "relegation_pressure_dir","tgt_margin_sharpe","games_7d_dir")],
    }
    wanted["F_center"]=wanted["Slim38F"]+["is_over"]
    wanted["F_plus_ready"]=wanted["Slim38F"]+[
        "early_to_t20_water_delta","ppda_edge","box_touches_edge","field_tilt_edge",
        "is_half","is_star","is_int_line","season_round"]
    for (arm,cols),n in zip(wanted.items(),(27,26,39,40,47)):
        assert r.columns(arm,raw)==cols and len(cols)==n
        assert arm not in r.ARMS and r.plan(arm)==r.plan(r.ARMS[0])
        assert r.prior_recipe(arm)==rc.DUAL and rc.EXTRA_REBUILD[arm]["seeds"]==rc.SEEDS
        assert "water_edge_eff" not in cols
    with pytest.raises(ValueError):
        r.columns("F_plus_ready", raw-{"season_round"})
    for c in ("tm_injury_test","tm_fresh_injury_test","tm_susp_test"):
        with pytest.raises(ValueError):
            r.model_x(None,[c],"F_plus_ready")


@pytest.mark.parametrize("arm",("Core26F","Slim38F","F_plus_ready"))
def test_ladder_margin_clip_without_input_mutation(arm):
    cols=r.recipes.EXTRA_REBUILD[arm]["features"]
    f=pd.DataFrame({c:[-5.,np.nan,4.] for c in cols})
    old=f.copy(deep=True)
    x=r.model_x(f,cols,arm)
    np.testing.assert_equal(x[:,cols.index("margin_sharpe")],[-3.,np.nan,3.])
    assert x.shape==(3,len(cols))
    pd.testing.assert_frame_equal(f,old)


def test_market_one_hot_is_fixed_and_fails_closed():
    rc=r.recipes
    f=pd.DataFrame({c:[1.,2.,3.] for c in rc.MARKET_X})
    f["kind"]=["hcap","total","team_total"]
    f["side_tag"]=["away","over","under"]
    f["mcat"]=["goal","corner","card"]
    old=f.copy(deep=True)
    x=r.model_x(f,rc.R0_FEATURES,"R0_market_only")
    assert x.shape==(3,27)
    np.testing.assert_equal(x[:,:17],f[list(rc.MARKET_X)].to_numpy())
    np.testing.assert_equal(x[:,17:],[[1,0,0,1,0,0,0,1,0,0],
        [0,1,0,0,1,0,0,0,1,0],[0,0,1,0,0,1,0,0,0,1]])
    pd.testing.assert_frame_equal(f,old)
    for col,val in (("kind","unknown"),("kind",pd.NA),("side_tag","home"),("side_tag",None),("mcat","unknown")):
        bad=f.copy()
        bad.loc[1,col]=val
        with pytest.raises(ValueError):
            r.model_x(bad,rc.R0_FEATURES,"R0_market_only")


def test_center_mature_frozen_kind_buckets_and_mirror(tmp_path):
    rc=r.recipes
    cols=rc.SLIM_FEATURES+["is_over"]
    cut=pd.Timestamp("2025-03-01",tz="UTC")
    meta=dict(kind=["total"]*4+["team_total"]*4+["hcap"]*2,
        side_tag=["over","under"]*4+["home","away"],season="2024-25",
        _ready=cut-pd.Timedelta(days=1),_decision=cut-pd.Timedelta(days=2))
    tr=pd.DataFrame({c:[4.,-4.,8.,-8.,2.,-2.,4.,-4.,10.,-10.] for c in rc.SLIM_FEATURES}).assign(**meta)
    tr["continuity_w_dir"]=np.nan
    orig=tr.copy(deep=True)
    means=r.fit_center_means(tr,"F_center",cut)
    assert set(means)=={"total","team_total","hcap"}
    assert set(means["total"])==set(rc.CENTER_15) and len(means["total"])==15
    assert set(means["hcap"])==set(rc.CENTER_HCAP_MATCH_7) and len(means["hcap"])==7
    assert means["total"]["xg_edge_all"]==6 and means["team_total"]["xg_edge_all"]==3
    assert means["total"]["continuity_w_dir"]==0.
    p=tmp_path/"head.json"
    r.write(p,{"center_means":means})
    frozen=json.loads(p.read_bytes())["center_means"]
    x=r.model_x(tr,cols,"F_center",frozen)
    np.testing.assert_equal(x[:,cols.index("is_over")],[1.,-1.]*4+[0.,0.])
    np.testing.assert_equal(x[:,cols.index("margin_sharpe")],[3.,-3.,3.,-3.,2.,-2.,3.,-3.,3.,-3.])
    for c in rc.CENTER_15:
        j=cols.index(c)
        np.testing.assert_equal(x[0:8:2,j],-x[1:8:2,j])
        if c not in rc.CENTER_HCAP_MATCH_7:
            np.testing.assert_equal(x[-2:,j],tr[c].to_numpy()[-2:])
        else:
            np.testing.assert_equal(x[-2:,j],[0.,0.])
    np.testing.assert_equal(x[:,cols.index("xg_edge_all")],[-2.,2.,2.,-2.,-1.,1.,1.,-1.,10.,-10.])
    pd.testing.assert_frame_equal(tr,orig)
    va=tr.copy(deep=True)
    va["xg_edge_all"]+=100
    y=r.model_x(va,cols,"F_center",frozen)
    np.testing.assert_equal(y[:,cols.index("xg_edge_all")],x[:,cols.index("xg_edge_all")]+100)
    assert r.fit_center_means(tr,"F_center",cut)==frozen
    for bad in (tr.assign(_ready=cut+pd.Timedelta(seconds=1)),tr.assign(season="2026-27"),tr.assign(_decision=cut)):
        with pytest.raises(ValueError):
            r.fit_center_means(bad,"F_center",cut)
    for bad in (tr.assign(kind="other"),tr.assign(kind=pd.NA),tr.assign(side_tag="away")):
        with pytest.raises(ValueError):
            r.model_x(bad,cols,"F_center",frozen)
    with pytest.raises(ValueError):
        r.model_x(tr,cols,"F_center")


def test_slim_source_receipt_preserves_identity_and_rejects_bad_sha():
    orig_sha = "a" * 64
    slim_sha = "b" * 64
    base_rec = dict(files={"rows.parquet": orig_sha}, schema=r.STRICT)
    slim_rec = dict(files={"rows.parquet": slim_sha}, slim_from_rows_sha256=orig_sha, schema=r.STRICT)
    raw = set(r.recipes.FEATURES_51) | set(r.recipes.MARKET_X) | set(r.recipes.PLUS_READY) | {"kind", "mcat", "side_tag"}
    assert r.source_rows_sha(base_rec) == orig_sha
    assert r.source_rows_sha(slim_rec) == orig_sha
    assert r.identity("Slim38F", r.SIX[0], False, True, base_rec, raw) == r.identity("Slim38F", r.SIX[0], False, True, slim_rec, raw)
    with pytest.raises(ValueError, match="slim_from_rows_sha256"):
        r.source_rows_sha(dict(files={"rows.parquet": slim_sha}, slim_from_rows_sha256="not-a-sha"))


@pytest.mark.parametrize("sample_limit", [200000, 113])
def test_train_head_reuse_matches_each_fresh_seed(tmp_path, monkeypatch, sample_limit):
    import lightgbm as lgb
    import xgboost as xgb

    rng=np.random.default_rng(130)
    cols=["a","b","c","d","e","f"]
    x=rng.normal(size=(1400,len(cols)))
    labels=np.digitize(x[:,0]+x[:,1]*0.4+rng.normal(size=len(x)),[-1.2,-.35,.35,1.2])
    x[::9,2]=np.nan
    frame=pd.DataFrame(x,columns=cols).assign(unit=r.U[labels])
    weights=rng.uniform(.5,1.5,len(x))
    margin=rng.normal(scale=.15,size=(len(x),5))
    valid=rng.normal(size=(113,len(cols))); valid[::7,1]=np.nan
    cfg=r.tree_config.load_config(r.ROOT/"configs/research_base_v1.yaml")
    cfg["models"]["lightgbm"]["bin_construct_sample_cnt"]=sample_limit
    monkeypatch.setitem(r.STATE,"cfg",cfg)
    monkeypatch.setattr(r,"fit_weights",lambda *_:weights)
    monkeypatch.setattr(r,"prior",lambda *_:margin)
    monkeypatch.setattr(r.b4,"geometry",lambda f:(None,None,np.full(len(f),31)))
    old_lgb,old_xgb=lgb.train,xgb.train
    used_lgb=[];used_xgb=[];used_cat=[];bin_constructions=[]
    old_init=lgb.Dataset._lazy_init
    def count_bins(ds,*args,**kwargs):
        bin_constructions.append(ds)
        return old_init(ds,*args,**kwargs)
    monkeypatch.setattr(lgb.Dataset,"_lazy_init",count_bins)
    def train_lgb(pars,ds,num_boost_round):
        used_lgb.append(ds)
        got=old_lgb(pars,ds,num_boost_round=num_boost_round)
        want=old_lgb(pars,lgb.Dataset(x,label=labels,weight=weights,init_score=margin,
                                     feature_name=cols),num_boost_round=num_boost_round)
        a=got.predict(valid,raw_score=True,num_threads=1);b=want.predict(valid,raw_score=True,num_threads=1)
        assert np.ptp(b[:,0])>0 and np.max(np.abs(a-b))<=1e-12
        print("LightGBM",sample_limit,pars["seed"],"max_abs",np.max(np.abs(a-b)))
        return got
    def train_xgb(pars,dm,num_boost_round):
        used_xgb.append(dm)
        got=old_xgb(pars,dm,num_boost_round=num_boost_round)
        fresh=xgb.DMatrix(x,label=labels,weight=weights,base_margin=margin,feature_names=cols,nthread=1)
        want=old_xgb(pars,fresh,num_boost_round=num_boost_round)
        v=xgb.DMatrix(valid,feature_names=cols,nthread=1)
        a=got.predict(v,output_margin=True);b=want.predict(v,output_margin=True)
        assert np.ptp(b[:,0])>0 and np.max(np.abs(a-b))<=1e-12
        print("XGBoost",sample_limit,pars["seed"],"max_abs",np.max(np.abs(a-b)))
        return got
    monkeypatch.setattr(lgb,"train",train_lgb);monkeypatch.setattr(xgb,"train",train_xgb)
    arm=r.ARMS[0]
    if sample_limit>=len(x):
        import catboost as cat
        arm=r.ARMS[2]
        old_fit=cat.CatBoostClassifier.fit
        def fit_cat(model,pool):
            used_cat.append(pool)
            got=old_fit(model,pool)
            want=old_fit(cat.CatBoostClassifier(**model.get_params()),
                         cat.Pool(x,label=labels,weight=weights,baseline=margin))
            a=got.predict(valid,prediction_type="RawFormulaVal",thread_count=1)
            b=want.predict(valid,prediction_type="RawFormulaVal",thread_count=1)
            assert np.ptp(b[:,0])>0 and np.max(np.abs(a-b))<=1e-12
            print("CatBoost",model.get_params()["random_seed"],"max_abs",np.max(np.abs(a-b)))
            return got
        monkeypatch.setattr(cat.CatBoostClassifier,"fit",fit_cat)
    r.train_head(frame,cols,arm,[42,2024],tmp_path,True,1,"cpu",lambda _:None)
    if used_cat:assert len(used_cat)==2 and used_cat[0] is used_cat[1]
    assert sum(any(item is ds for ds in used_lgb) for item in bin_constructions)==(1 if sample_limit>=len(x) else 2)
    assert len(used_lgb)==len(used_xgb)==2 and used_xgb[0] is used_xgb[1]
    assert (used_lgb[0] is used_lgb[1])==(sample_limit>=len(x))


def test_seed_override_identity_and_validation():
    rec=dict(files={"rows.parquet":"a"*64},schema=r.STRICT)
    args=(r.ARMS[0],r.SIX[0],False,True,rec,r.LIVE)
    base=r.identity(*args); pair=r.identity(*args,seeds=r.parse_seeds("42,2024"))
    assert base["seeds"]==[42,2024,7,100,2025] and pair["seeds"]==[42,2024]
    assert base!=pair and r.run_seeds(r.ARMS[0],True)==[42]
    for invalid in ("","42,","42,042","-1","3.0","2147483648","true","42, 7"):
        with pytest.raises(ValueError):r.parse_seeds(invalid)


def test_watchdog_percent_help():
    import subprocess
    import sys
    result=subprocess.run([sys.executable,"-B",str(r.ROOT/"scripts/local_task_watchdog.py"),"--help"],
                          capture_output=True)
    assert result.returncode==0 and b"88%" in result.stdout and b"88%%" not in result.stdout


def split_fixture_rows():
    rng=np.random.default_rng(419)
    start=pd.Timestamp("2023-11-01",tz="UTC")
    pair=0;records=[]
    for fid in range(400):
        # June/July trains both folds; October and November are disjoint forward packets.
        when=(start+pd.Timedelta(days=(-115+fid%27 if fid<344 else -27+fid%23 if fid<372 else 1+fid%23),
                                 hours=fid%12))
        for m in range(1+fid%3):
            market=r.SECTORS[(fid+m)%3]
            line=2+rng.integers(4)/4;pair+=1
            for j,side in enumerate(("over","under")):
                records.append((np.int64(2**31+fid+1),when,market,str(pair),side,line,j))
    f=pd.DataFrame(records,columns=["match_id","kickoff_utc","mcat","pair_id","side","line","j"])
    f=f.assign(market_key=f.mcat+"_total",kind="total",market=f.mcat+"_total",season="2023-24",
        side_tag=f.side,hk_odds=.72+rng.random(len(f))*.4,is_star=0,is_half=0,eligible=True,
        referee_valid=True,league="synthetic",price_origin="observed",quote_bookmaker="Bet365",
        has_crown_parent=False,fixture_uses_close_proxy=False,quote_price_kind="observed_tick",
        pool_tag="Real_Asian",opportunity_key=f.pair_id+"_"+f.side,
        decision_at=f.kickoff_utc-pd.Timedelta(minutes=20),label_available_at=f.kickoff_utc+pd.Timedelta(minutes=150))
    f=f.assign(_decision=f.decision_at,_ready=f.label_available_at,sales_day=f.kickoff_utc.dt.date,
               legal_mask=r.b4.geometry(f)[2])
    pb=r.bits(f.legal_mask);ev=r.U[np.argmax(np.where(pb[::2],rng.random((len(f)//2,5)),-1),axis=1)]
    f["unit"]=np.column_stack([ev,-ev]).ravel()
    f=f.assign(shift_unit=f.unit,shift_line=f.line+.25,shift_hk=f.hk_odds,pure_unit=f.unit,
               pnl_w=r.settlement_pnl(f.unit,f.hk_odds),unbeaten=f.unit.ge(0),hit=f.unit.gt(0),y_unb=f.unit.ge(0))
    for c in r.LIVE:f[c]=rng.normal(size=len(f))
    f.loc[::7,"tgt_unit_mean"]=np.nan
    for c in r.b4.MP:f[c]=rng.uniform(.02,.98,len(f))
    assert all(set(group.unit)==set(r.U) for _,group in f.groupby("mcat"))
    assert np.ptp(r.fit_weights(f,"match"))>0 and f.tgt_unit_mean.isna().any()
    assert np.ptp(r.prior(r.THEORY,f,f.legal_mask.to_numpy(),{})[pb])>.1
    return f


@pytest.mark.parametrize("arm",["F_center",r.ARMS[2]])
def test_family_split_cli_roundtrip(tmp_path_factory,monkeypatch,arm):
    import shutil
    tmp_path=tmp_path_factory.mktemp("split")  # CLI forbids outputs under repo, including its custom tmp_path fixture
    f=split_fixture_rows();w=r.SIX[0];source=tmp_path/"src";(source/"dev").mkdir(parents=True)
    f.to_parquet(source/"dev/rows.parquet",index=False)
    rec={"schema":r.STRICT,"files":{"rows.parquet":r.sha(source/"dev/rows.parquet")}}
    r.write(source/"dev/receipt.json",rec)
    cfg=r.tree_config.load_config(r.ROOT/"configs/research_base_v1.yaml")
    monkeypatch.setattr(r,"STATE",dict(dev=f,receipt=rec,cfg=cfg,threads=1,device="cpu"))
    monkeypatch.setattr(r,"worker",lambda *_:None)  # only replace ingestion: same signed synthetic frame for every run
    monkeypatch.setitem(r.V4_REBUILD_6W,arm,{**r.V4_REBUILD_6W[arm],"train_weight":"match"})
    def run(out,*flags):
        r.main(["--source",str(source),"--out-root",str(out),"--arms",arm,"--windows",w,
                "--smoke","--workers","1","--threads","1","--xgb-device","cpu","--seeds","42,2024",*flags])
    def cell(out):return out/arm/w
    full=tmp_path/"single";merged=tmp_path/"merged";families=list(r.prior_recipe(arm))
    for invalid in ("lightgbm,lightgbm","", "unsupported"):
        with pytest.raises(ValueError):run(merged,"--families",invalid)
    run(full)
    assert not list(cell(full).glob("family_*")) and not (cell(full)/"oof.parquet").exists()
    for fam in reversed(families):  # deliberately transfer in another order
        host=tmp_path/fam;run(host,"--families",fam)
        with monkeypatch.context() as m:
            m.setattr(r,"train_head",lambda *a,**k:pytest.fail("signed shard retrained"))
            run(host,"--families",fam)
        assert not list(cell(host).rglob("head.json")) and not (cell(host)/"receipt.json").exists()
        assert {p.name for p in cell(host).glob("family_*.receipt.json")}=={f"family_{fam}.receipt.json"}
        shard=json.loads((cell(host)/f"family_{fam}.receipt.json").read_bytes())
        assert set(shard["files"])==r.family_files(shard["identity"],fam)
        shutil.copytree(cell(host),cell(merged),dirs_exist_ok=True)
        if fam!=families[0]:
            with pytest.raises(ValueError,match="缺少"):run(merged,"--merge-families")
            assert not (cell(merged)/"receipt.json").exists()
    monkeypatch.setattr(r,"train_head",lambda *a,**k:pytest.fail("merge retrained"))
    receipt=cell(merged)/"family_lightgbm.receipt.json";orig=receipt.read_bytes()
    altered=json.loads(orig);altered["identity"]["seeds"]=[11];r.write(receipt,altered)
    with pytest.raises(ValueError,match="不匹配"):run(merged,"--merge-families")
    receipt.write_bytes(orig)
    model=next(cell(merged).rglob("lgb-42.txt"));raw=model.read_bytes();model.write_bytes(raw+b"!")
    with pytest.raises(ValueError,match="不匹配"):run(merged,"--merge-families")
    model.write_bytes(raw)
    # A valid shard digest still cannot waive cross-family frozen metadata agreement.
    meta=next(cell(merged).rglob("head_lightgbm.json"));raw=meta.read_bytes()
    r.write(meta,{**json.loads(raw),"effective_weight":-1})
    altered=json.loads(orig);altered["files"][meta.relative_to(cell(merged)).as_posix()]=r.sha(meta);r.write(receipt,altered)
    with pytest.raises(ValueError,match="元数据不一致"):run(merged,"--merge-families")
    meta.write_bytes(raw);receipt.write_bytes(orig)
    assert not (cell(merged)/"receipt.json").exists()
    run(merged,"--merge-families"); run(merged,"--merge-families")
    expected=pd.read_parquet(cell(full)/"predictions.parquet")
    actual=pd.read_parquet(cell(merged)/"predictions.parquet")
    pd.testing.assert_frame_equal(expected,actual,rtol=0,atol=1e-12)
    for part,name in (("evaluation","oof"),("history","history_oof")):
        want=expected.loc[expected.partition.eq(part)].reset_index(drop=True)
        got=pd.read_parquet(cell(merged)/(name+".parquet"))
        pd.testing.assert_frame_equal(want,got,rtol=0,atol=1e-12)
        cols=["base_"+c for c in r.P];delta=np.abs(want[cols].to_numpy()-got[cols].to_numpy()).max()
        assert len(got)>0 and got[cols].nunique().max()>1 and delta<=1e-12
        print("split",arm,part,"rows",len(got),"max_abs",delta)
    ident=r.identity(arm,w,True,True,rec,f.columns,[42,2024])
    merged_rec=r.verify_cell(cell(merged),ident)
    assert merged_rec["physical_fits"]==r.verify_cell(cell(full),ident)["physical_fits"] and merged_rec["merge_fits"]==0
    print("merged",arm,"seconds",merged_rec["seconds"],"all original fits",merged_rec["physical_fits"])
    run(merged,"--eval-only","--policy-grid")
    assert (merged/"evaluation_grid/receipt.json").is_file()
