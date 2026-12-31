"""深审研究线回归。只用合成盘口/成熟标签，绝不碰真实库、训练或压力季选型。"""
import json

import numpy as np
import pandas as pd
import pytest

from scripts import kaggle_m3_batch4_runner as b4, v4_clean_rebuild_6w as r
from scripts import v4_rebuild_diagnostics as d, v4_recipes as recipes


@pytest.mark.parametrize("bad",["tm_injury_lag1d_dir","tm_fresh_injury_new","tm_susp_any"])
def test_injury_rejected_at_both_model_boundaries(bad,monkeypatch,tmp_path):
    assert not any(x.startswith(("tm_injury_","tm_fresh_injury_","tm_susp_")) for x in recipes.DORMANT)
    with pytest.raises(ValueError,match="伤停"):
        r.train_head(None,[bad],r.ARMS[0],[],tmp_path,True,1,"cpu",None)
    arm=d.ARMS[1]
    monkeypatch.setitem(d.ST,"threads",1);monkeypatch.setitem(d.ST,"smoke",True)
    monkeypatch.setitem(d.V4_DIAGNOSTICS,arm,dict(d.V4_DIAGNOSTICS[arm],features=[bad]))
    with pytest.raises(ValueError,match="伤停"):
        d.train_predict(None,None,arm,1.,False,None,tmp_path)


def test_feature_arms_opt_in_and_one_change():
    assert set(r.ARMS).isdisjoint(recipes.EXTRA_REBUILD)
    for arm,removed in {"X49_no_xi_discipline":{"live_xi_cards_dir","live_xi_foul_dir"},
                        "X50_no_xi_out":{"live_unexpected_out_dir"}}.items():
        cols=r.columns(arm,r.LIVE)
        assert cols==[c for c in recipes.FEATURES_51 if c not in removed]
        assert r.plan(arm)==r.plan(r.ARMS[0]) and r.prior_recipe(arm)==recipes.DUAL
    assert r.prior_recipe("P3_bucket_b04c")==dict(recipes.DUAL,xgboost=recipes.BUCKET_PRIOR)


def test_half_fallback_requires_exact_full_goal_identity():
    # 两个时钟、两个市场；中文展示名故意冲突，闸门以精确市场身份为准。
    ts=pd.Timestamp("2025-02-01",tz="UTC")
    def row(market,key,kind,mcat,half,line,t=ts):
        return dict(match_id=np.int64(2**31+2),market=market,market_key=key,kind=kind,mcat=mcat,
                    is_half=half,is_star=False,side="home" if kind=="hcap" else "over",line=line,
                    hk_odds=1.,opp_hk_odds=1.,price_origin="observed",_decision=t)
    f=pd.DataFrame([row("全场大小","goal_line","total","goal",0,2.5),
                    row("goal_line","corner_line","total","corner",0,10.5),
                    row("半场主让","asian_handicap_half","hcap","goal",1,-.25),
                    row("半场主让","asian_handicap_half","hcap","goal",1,-.25,t=ts+pd.Timedelta(days=1))])
    exact=b4.contract_quotes(f)
    expected=b4._invert(f.iloc[:1])[0][0]*.5
    assert exact.market_total_mean.iloc[2]==pytest.approx(expected) and np.isnan(exact.market_total_mean.iloc[3])
    # 合成旧表仅有 market 时允许原字段；有 market_key 但空/错不能降级命中展示名。
    legacy=f.assign(market=f.market_key).drop(columns="market_key")
    assert b4.contract_quotes(legacy).market_total_mean.iloc[2]==pytest.approx(expected)
    bad=f.copy();bad.loc[0,["market","market_key"]]=["goal_line",None]
    assert np.isnan(b4.contract_quotes(bad).market_total_mean.iloc[2])


def training_frame():
    cut=pd.Timestamp("2025-02-01",tz="UTC")
    f=pd.DataFrame(dict(match_id=np.array([2**31]*4+[2**31+1]*2,np.int64),
        mcat=["goal"]*3+["corner"]*3,is_half=[0]*6,margin_mean=np.arange(6.),
        kind="total",side="over",line=2.5,is_star=False,unit=[1.]*3+[-1.]*3,
        season="2024-25",_decision=cut-pd.Timedelta(days=5),_ready=cut-pd.Timedelta(days=1)))
    for c,v in zip(b4.MP,[.6,0.,0.,0.,.4]):f[c]=v
    return f,cut


def test_mature_bucket_shrinks_to_geometry_and_never_reads_validation_labels():
    f,cut=training_frame();mask=b4.geometry(f)[2];ys=np.searchsorted(r.U,f.unit.to_numpy())
    kind=recipes.BUCKET_PRIOR
    hist=r.train_hist(f,ys,mask,None,[kind],cut)
    va=pd.DataFrame(dict(mcat=["goal","corner","card","goal","goal"],is_half=[0,0,0,1,0],unit=np.nan))
    vm=np.array([17,17,17,17,21])
    p=np.exp(r.prior(kind,va,vm,json.loads(json.dumps(hist))))
    np.testing.assert_allclose(p[:,4],[(3+6)/15,6/15,.5,.5,1/3])
    np.testing.assert_array_equal(p,np.exp(r.prior(kind,va.assign(unit=100.),vm,hist)))
    w=np.array([0.,0.,0.,1.,1.,1.]); weighted=r.train_hist(f,ys,mask,w,[kind],cut)
    assert "goal:0:17" not in weighted["by_market_half"] and weighted["17"][4]==pytest.approx(.2)
    for changed in (f.assign(_ready=cut+pd.Timedelta(seconds=1)),f.assign(_decision=cut),f.assign(season="2026-27")):
        with pytest.raises(ValueError,match="未成熟/压力"):r.train_hist(changed,ys,mask,None,[kind],cut)


@pytest.mark.parametrize("arm,mode,expected", [
    ("W1_match","match",[.25,.25,.25,.25,.5,.5]),
    ("W2_match_market","match_market",[1/6,1/6,1/6,.5,.5,.5])])
def test_weights_reach_each_learner_and_empirical_prior(arm,mode,expected,monkeypatch,tmp_path):
    import lightgbm as lgb
    import xgboost as xgb
    f,cut=training_frame()
    w=r.fit_weights(f,mode)
    np.testing.assert_allclose(w,expected)
    weighted=f.assign(w=w)
    assert np.allclose(weighted.groupby("match_id").w.sum(),1)
    if mode=="match_market":
        shares=weighted.groupby(["match_id","mcat"]).w.sum()
        np.testing.assert_allclose(shares,[.5,.5,1.])
    seen={}
    class Echo:
        def save_model(self,*_):pass
    def ltrain(_,ds,**kw):
        seen["lightgbm"]=ds.weight;return Echo()
    def xtrain(_,dm,**kw):
        seen["xgboost"]=dm.get_weight();return Echo()
    monkeypatch.setattr(lgb,"train",ltrain);monkeypatch.setattr(xgb,"train",xtrain)
    monkeypatch.setattr(r,"STATE",dict(cfg={"models":{k:{"n_estimators":1} for k in recipes.DUAL}}))
    _,hist=r.train_head(f,["margin_mean"],arm,[42],tmp_path,True,1,"cpu",lambda _:None,cut)
    for family in recipes.DUAL:np.testing.assert_allclose(seen[family],w)
    assert hist["17"][4]==pytest.approx((1+w[:3].sum())/(2+w.sum()))
    proof=json.loads((tmp_path/"head.json").read_bytes())
    assert proof["effective_weight"]==pytest.approx(w.sum()) and proof["train_weight"]==mode


def packets():
    # 首日一场 EV=.30 成熟历史；次日同波有10场，价低/分低不应先裁掉改变动态容量。
    t=pd.Timestamp("2025-02-03T12:00Z")
    probs=[[.35,0,0,0,.65],[.275,0,0,0,.725],[0,0,.60,0,.40],[0,0,.64,0,.36],
           [0,0,.67,0,.33],[0,0,.85,0,.15]]+[[.48,0,0,0,.52]]*5
    rows=[]
    for i,p in enumerate(probs):
        at=t if not i else t+pd.Timedelta(days=1);fid=np.int64(3_000_000_000+i)
        rows.append(dict(match_id=fid,market_key="goal_line",kind="total",side_tag="over",
            line=2.,mcat="goal",is_star=False,is_half=False,opportunity_key="goal|over",legal_mask=21,
            price_origin="observed",quote_bookmaker="Bet365",fixture_uses_close_proxy=False,
            quote_price_kind="observed_tick",eligible=True,decision_at=at,kickoff_utc=at+pd.Timedelta(minutes=20),
            label_available_at=at+pd.Timedelta(hours=4),hk_odds=.8,base_hk=.8,sales_day=at.strftime("%Y-%m-%d"),
            unit=1.,pure_unit=1.,hit=True,unbeaten=True,pnl_w=.8,season="2024-25",
            partition="history" if not i else "evaluation",**dict(zip(["base_"+c for c in r.P],p))))
    return pd.DataFrame(rows)


def test_risk_only_reranks_no_dropped_capacity_and_raw_ev_quantile():
    q=packets()
    normal=r.policy_packet(q)["all"];risk=r.policy_packet(q,risk=True)["all"]
    start=np.int64(3_000_000_000)
    assert normal.match_id.tolist()==[start+i for i in (1,2,3)]
    assert risk.match_id.tolist()==[start+i for i in (2,3,4)]  # EV=.15 的高不败样本绝不混过 q=.30。
    # 即使给 EV 大却不可售的行极高分，也不可绕过水门/资格。
    blocked=q.copy();blocked.loc[2,"eligible"]=False;blocked.loc[3,"base_hk"]=.69
    assert set(r.policy_packet(blocked,risk=True)["all"].match_id)=={start+1,start+4}


def test_grid_offline_20_rules_15_columns_and_independent_true_pool():
    q=packets();q.loc[2,"fixture_uses_close_proxy"]=True
    p=q[["base_"+c for c in r.P]].to_numpy();bag={}
    r.collect_grid(q,p,bag)
    assert len(bag)==40 and (np.int64(3_000_000_002) not in bag["observed_only",.1,"p_nb"][0].match_id.values)
    mirror=r.gates.replay_frame(q,p)
    # 每个原 EV 排名均必须和独立权威入口逐单相等，而非仅数量大致一样。
    for floor in recipes.EV_FLOORS:
        g=(floor,r.BASEGATE[1],r.BASEGATE[2])
        ids=r.gates.pick_gates(mirror,[g])[g]
        want=q.loc[ids];want=want[want.partition.eq("evaluation")]
        assert bag["all",floor,"ev"][0].match_id.tolist()==want.match_id.tolist()
    rows=r.grid_rows(bag,"测试",{"all":1,"observed_only":1},False)
    assert all(len(item)==20 and all(list(z)==list(r.stress_cards.NEW) for z in item) for item in rows.values())
    assert all(z[r.stress_cards.NEW[-1]]=="未运行 freeze" for z in rows["all"])


def test_saleable_ranking_promotes_lower_rank_in_same_match_and_attributes():
    q=packets().iloc[1:6].copy().reset_index(drop=True)
    q["match_id"]=np.int64(3_000_000_000);q["market_key"]=["a","b","c","d","e"]
    q["mcat"]=["card","corner","goal","corner","card"]
    q[d.P]=q[["base_"+c for c in r.P]].to_numpy()
    q.loc[0,"eligible"]=False;q.loc[1,"hk_odds"]=.69
    info=d.diagnose_cross_market_competition(q,q.iloc[2:3])
    assert info["all_predictions"]["rows"]==5 and info["saleable"]["rows"]==3
    for group,want in [("all_predictions",["card","corner","goal"]),("saleable",["goal","corner","card"])]:
        data=info[group]
        assert [v["market"] for v in data["by_market"] if v["rows"]]==want
        assert [r["rows"] for r in data["ranks"]]==[1,1,1]
    nothing=d.diagnose_cross_market_competition(q.assign(eligible=False),q.iloc[:0])
    assert [r["rows"] for r in nothing["saleable"]["ranks"]]==[0,0,0]


@pytest.mark.parametrize("runner",["clean","diag"])
def test_eval_only_writes_signed_grid_without_fits_or_overwriting_base(tmp_path,runner):
    from types import SimpleNamespace
    source=tmp_path/"source";sd=source/"dev";sd.mkdir(parents=True)
    # 分片身份、输入与输出哈希照真实入口校验；所有金额纯属合成测试，不是模型成绩。
    f,cut=training_frame()
    for col in r.LIVE:
        if col not in f:f[col]=0.
    f.to_parquet(sd/"rows.parquet",index=False)
    rec=dict(files={"rows.parquet":r.sha(sd/"rows.parquet")},role="dev",probe=False,science_fits=0,
             market_count=20,schema=r.STRICT,features=r.LIVE,feature_missing_contract=recipes.COMMON["missing"],
             clock_provenance_version=2)
    (sd/"receipt.json").write_text(json.dumps(rec),encoding="utf-8")
    win=r.SIX[3];q=packets()
    q["has_crown_parent"]=False;q["shift_unit"]=np.nan;q["shift_line"]=np.nan;q["shift_hk"]=np.nan
    out=tmp_path/"out"
    if runner=="clean":
        arm="X49_no_xi_discipline";ident=r.identity(arm,win,True,True,rec,f.columns)
    else:
        arm=d.ARMS[1];ident=d.identity(arm,1.,False,win,rec,"strict",True)
        q[d.P]=q[["base_"+c for c in d.P]].to_numpy()
    folder=out/arm/win;folder.mkdir(parents=True)
    q.to_parquet(folder/"predictions.parquet",index=False)
    receipt=dict(identity=ident,valid_rows=int(q.partition.eq("evaluation").sum()),illegal_mass=0,
                 files={"predictions.parquet":r.sha(folder/"predictions.parquet")})
    (folder/"receipt.json").write_text(json.dumps(receipt),encoding="utf-8")
    if runner=="clean":
        r.evaluation(SimpleNamespace(source=source,out_root=out,smoke=True,cold_diagnostic=False,policy_grid=True),[arm],[win])
    else:d.results(out,[(arm,1.,False)],[win],source,"strict",True,True)
    p=out/"evaluation_grid";manifest=json.loads((p/"receipt.json").read_bytes())
    assert not (out/"evaluation").exists()
    for name in ("grid_all15.csv","grid_observed15.csv"):
        rows=pd.read_csv(p/name)
        assert list(rows.columns)==list(r.stress_cards.NEW) and len(rows)==20
        assert rows[r.stress_cards.NEW[1]].gt(0).all()
        assert manifest["files"][name]==r.sha(p/name)
