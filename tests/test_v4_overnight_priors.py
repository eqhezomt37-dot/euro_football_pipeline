"""零真实拟合：截获两研究入口实际送进学习器/推理器的 margin 与选单母池。"""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scripts import v4_clean_rebuild_6w as r, v4_rebuild_diagnostics as d


def toy():
    f=pd.DataFrame({c:np.arange(4,dtype=np.float64) for c in r.LIVE})
    f=f.assign(kind="total",side="over",line=2.5,is_star=False,unit=[-1.,1.,1.,1.],
               season="2024-25",_ready=pd.Timestamp("2024-12-01",tz="UTC"),
               quote_bookmaker=["Titan_Crown","Bet365","Bet365","Bet365"],has_crown_parent=False,price_origin="observed")
    for c,v in zip(r.b4.MP,[.8,0.,0.,0.,.2]):f[c]=v
    return f


def test_registered_family_priors_and_legal_fallback():
    official={family:exp for exp,family in r.old.d.MEMBERS}
    for idx in (0,1,2,5,6,7):
        expected=dict(official)
        if idx==2:expected["catboost"]=r.THEORY
        assert r.prior_recipe(r.ARMS[idx])==expected
    assert set(r.prior_recipe(r.ARMS[3]).values())=={r.EMPIRICAL}
    assert r.prior_recipe(r.ARMS[4])==dict.fromkeys(("lightgbm","xgboost","catboost"),"none")
    f=toy();m=r.b4.geometry(f)[2];y=np.searchsorted(r.U,f.unit.to_numpy())
    hist=r.history_table(y,m)
    np.testing.assert_allclose(hist["17"],r.b4.causal_hist_freq_prior_fn(y,m)(f,m)[0],rtol=0,atol=0)
    valid=f.iloc[:1].copy();valid["unit"]=np.nan
    np.testing.assert_allclose(np.exp(r.prior(r.EMPIRICAL,valid,np.array([21]),hist))[0,[0,2,4]],1/3)
    r.legality(r.b4._restrict(np.exp(r.prior(r.EMPIRICAL,f,m,hist)),m),m)


@pytest.mark.parametrize("runner,weighted", [("clean",False),("diag",False),("diag",True)])
def test_train_and_infer_receive_separate_priors(monkeypatch,tmp_path,runner,weighted):
    # 真实 Dataset/DMatrix，训练函数替身只回传零残差；无权重拟合、无验证标签参与先验。
    import lightgbm as lgb
    import xgboost as xgb
    f=toy();valid=f.iloc[:2].copy();valid["unit"]=np.nan
    seen={}
    class Echo:
        def save_model(self,*a):pass
        def predict(self,x,**kw):
            if isinstance(x,xgb.DMatrix):
                seen["x_valid"]=x.get_base_margin().reshape(-1,5)
                return seen["x_valid"]
            return np.zeros((len(x),5))
    def lgb_train(params,data,**kw):
        seen["l_train"]=np.asarray(data.init_score)
        return Echo()
    def xgb_train(params,data,**kw):
        seen["x_train"]=data.get_base_margin().reshape(-1,5)
        return Echo()
    monkeypatch.setattr(lgb,"train",lgb_train);monkeypatch.setattr(xgb,"train",xgb_train)
    cfg={"models":{fam:{"n_estimators":2} for fam in ("lightgbm","xgboost")}}
    if runner=="clean":
        monkeypatch.setattr(r,"STATE",{"cfg":cfg})
        models,hist=r.train_head(f,["margin_mean"],r.ARMS[0],[42],tmp_path,True,1,"cpu",lambda _:None)
        out=r.infer(models,hist,valid,r.ARMS[0],["margin_mean"],1)
        sealed=json.loads((tmp_path/"head.json").read_bytes())
        assert sealed["priors"]==r.prior_recipe(r.ARMS[0]) and sealed["hist"]==hist
    else:
        monkeypatch.setattr(d,"ST",dict(cfg=cfg,smoke=True,threads=1,device="cpu"))
        out,proof=d.train_predict(f,valid,d.ARMS[2] if weighted else d.ARMS[1],0. if weighted else 1.,
                                  False,lambda _:None,tmp_path)
        assert proof["positive_weight_rows"]==(3 if weighted else 4)
        assert proof["priors"]==r.prior_recipe(r.ARMS[0]) and "17" in proof["hist"]
    # 去掉皇冠负例后分母必须跟着变；全权 2:4，零皇冠 1:4。
    empirical=np.array([1/5,4/5]) if weighted else np.array([1/3,2/3])
    for key,expect in [("l_train",[.8,.2]),("x_train",empirical),("x_valid",empirical)]:
        got=np.exp(seen[key][:,[0,4]])
        np.testing.assert_allclose(got,np.tile(expect,(len(got),1)),atol=1e-7,rtol=0)
    mix=(empirical+np.array([.8,.2]))/2
    np.testing.assert_allclose(out[:,[0,4]],np.tile(mix,(len(out),1)),atol=1e-7,rtol=0)
    assert not out[:,1:4].any()


def test_both_replays_keep_proxy_out_of_observed_pool_after_projection(monkeypatch):
    f=toy().assign(match_id=np.arange(2**31,2**31+4,dtype=np.int64),market_key="goal_line",side_tag="over",
                   hk_odds=.9,base_hk=.9,partition="evaluation",
                   quote_price_kind=["observed_tick","titan_close_backfill","observed_tick","model_derived"],
                   fixture_uses_close_proxy=[False,True,True,False],mcat="goal")
    f.loc[3,"price_origin"]="model_derived"
    for name,val in zip(r.P,[.2,0.,0.,0.,.8]):f[name]=f["base_"+name]=val
    # 权威 replay_frame 精简来源列但保留原行身份；让测试只观察实际交给选单器的候选集合。
    def mirror(z,p):
        return pd.DataFrame(p,index=z.index,columns=r.P).assign(ev_unit=p@r.U)
    monkeypatch.setattr(r.gates,"replay_frame",mirror)
    monkeypatch.setattr(r.gates,"pick_gates",lambda z,gs:{g:z.index.to_numpy(np.int64) for g in gs})
    assert r.policy_packet(f)["observed_only"].match_id.tolist()==[2**31]
    for scope,expected in [("all",4),("observed_only",1)]:
        z,s=d.replay(f,scope)
        assert len(z)==len(s)==expected and s.match_id.iloc[0]==2**31
    assert not r.is_true_observed(f.drop(columns="fixture_uses_close_proxy")).any()
    assert not r.is_true_observed(f.assign(fixture_uses_close_proxy=pd.NA)).any()


def test_eval_only_rejects_stale_dependency_without_fitting(tmp_path):
    src=tmp_path/"source";(src/"dev").mkdir(parents=True)
    rows=src/"dev/rows.parquet";toy().to_parquet(rows,index=False)
    rec=dict(files={"rows.parquet":r.sha(rows)},schema=r.STRICT)
    (src/"dev/receipt.json").write_text(json.dumps(rec),encoding="utf-8")
    arm,win=r.ARMS[0],r.SIX[0]
    ident=r.identity(arm,win,True,True,rec,toy().columns)
    ident["dependencies"]["policy.py"]="old-code"
    dest=tmp_path/arm/win;dest.mkdir(parents=True)
    (dest/"receipt.json").write_text(json.dumps(dict(identity=ident,files={},illegal_mass=0)),encoding="utf-8")
    with pytest.raises(ValueError,match="分片签名冲突"):
        r.evaluation(SimpleNamespace(source=src,out_root=tmp_path,smoke=True,cold_diagnostic=False),[arm],[win])


def test_formal_builder_rejects_stale_feature_hash_and_freeze(tmp_path,monkeypatch):
    files=["scripts/v4_true_t20_rebuild.py","scripts/v4_t20_quote_source.py","code/core/unified_quotes.py",
           "model/features/build_big5_v2.py","model/features/v2_prematch.py","model/features/v4_missing_contract.py"]
    from scripts.v4_true_t20_rebuild import BUILDER_FEATURE_SOURCES
    files = list(dict.fromkeys([*BUILDER_FEATURE_SOURCES, *files]))
    monkeypatch.setattr(r,"ROOT",tmp_path)
    for n in files:
        p=tmp_path/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b"current")
    hashes={n:r.sha(tmp_path/n) for n in files}
    rec=dict(role="stress",schema=r.PROXY,code_sha256=hashes,clock_provenance_version=2,wrong_1900_lock_count=0,
             f14_frozen_sha256=r.F14_SHA)
    r.validate_builder(rec,"stress")
    with pytest.raises(ValueError,match="压力冻结"):r.validate_builder(dict(rec,f14_frozen_sha256="old"),"stress")
    with pytest.raises(ValueError,match="源码签名"):
        r.validate_builder(dict(rec,code_sha256={k:v for k,v in hashes.items() if k!=files[-1]}),"stress")
    (tmp_path/files[-2]).write_bytes(b"updated")
    with pytest.raises(ValueError,match="源码签名"):r.validate_builder(rec,"stress")
