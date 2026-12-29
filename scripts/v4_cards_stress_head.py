"""只在已签名开发季包上产生一个法律五态牌模型；不接收 2026-27 数据路径。"""
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import softmax

from scripts import v4_cards_resid_tree_31w as original
from scripts.v4_cards_076_evidence import check, sha

cd, b4 = original.cd, original.cd.b4
CUTOFF = pd.Timestamp("2026-07-01", tz="UTC")
MODEL_ID = "ed9d32191043b758ff4095827ec6e4bae999a5fd1f71060aa7ec16f84d291040"
D_DIR = cd.t.ROOT / "artifacts/m3_strategy_conv/track_f/candidate_live"
PACK = cd.PACK / "big5_live_dev_clean.parquet"
SLOTS = [42, 2024, 7, 100, 2025]


def frozen_d():
    from verification.v4_inference_bundle import _verified_model_assets
    rec = json.loads((D_DIR/"candidate_live_receipt.json").read_bytes())
    check(rec["model_asset_id"] == MODEL_ID and rec["source_data_sha256"] == cd.PACK_SHA
          and rec["used_exposure_for_fit"] is False and pd.Timestamp(rec["max_ready_utc"])
          < pd.Timestamp(rec["fit_cutoff_utc"]) < CUTOFF, "D 模型或成熟边界不符")
    # 这是分离 model / recipe 的候选格式。只调用权威静态验签内核，不编造 Release 运行态快照。
    path=D_DIR/"model_manifest.json"
    check(sha(path)==MODEL_ID,"D 模型清单 SHA 不符")
    manifest=json.loads(path.read_bytes());check(manifest["lane"]=="live","非临场候选")
    spec,blobs=_verified_model_assets(path,manifest["frozen_learned_assets"],rec["code_commit"],cd.PACK_SHA)
    return {"model":spec,"verified_bytes":blobs,"model_asset_id":MODEL_ID}


def predict_prior(f, cols, state):
    x = b4._extract_f64(f, cols)
    check(not np.isinf(x).any(), "牌特征含无穷值")
    x = (np.where(np.isfinite(x), x, state["fill"]) - state["mean"]) / state["scale"]
    raw = np.column_stack((x,np.ones(len(x)))) @ state["coef"] + cd.log_prior(f)[0]
    return b4._restrict(softmax(raw, axis=1), b4.geometry(f)[2])


def predict_card(f, cols, state, booster):
    import xgboost as xgb
    prior = predict_prior(f, cols, state)
    dm = xgb.DMatrix(b4._extract_f64(f,cols), feature_names=cols,
                     base_margin=np.log(np.maximum(prior,1e-35)), nthread=1)
    return b4._restrict(softmax(booster.predict(dm, output_margin=True).astype("float64"),axis=1),
                        b4.geometry(f)[2])


def freeze_card(out, *, authorized_frame=None, source_sha=None):
    """调用原实现，捕获同一次拟合的系数和 Booster，不复制训练器或重跑 31 窗。"""
    # 包括重复触发在内，任何已有权重目录一律在读取训练包之前停住。
    check(not out.exists(),f"已有牌头目录，禁止重复拟合或覆写：{out}")
    import xgboost as xgb
    start=last=time.perf_counter()
    def progress(step,label):
        nonlocal last
        now=time.perf_counter()
        print(f"[{step}/6] {label} | 本步 {now-last:.1f}s | 预计剩余 {(now-start)*(6-step)/step:.1f}s",flush=True)
        last=now
    pack = PACK
    if authorized_frame is None:
        check(pack.is_file() and sha(pack) == cd.PACK_SHA, f"缺指定开发季包或 SHA 不符：{pack} (期望 {cd.PACK_SHA})")
        source_sha=cd.PACK_SHA
    else:
        check(isinstance(source_sha,str) and len(source_sha)==64,"新授权训练切片必须带真实指纹")
    cfgfile = cd.PACK/"research_base_v1.yaml"
    if not cfgfile.exists():
        cfgfile = cd.t.ROOT/"configs/research_base_v1.yaml"
    cfg = b4.base.load_config(cfgfile)
    check(b4.base.semantic(cfg) == cd.CFG_SHA, "训练配置签名不符")
    if authorized_frame is None:
        g, _ = b4._track_plan(pack, cd.PACK_SHA, "big5_live", json.dumps(cfg), True, 0, True)
    else:
        g=authorized_frame
    check(g.season.isin(cd.t.DEV if authorized_frame is None else (*cd.t.DEV,"2022-23")).all() and g.match_id.dtype == np.int64
          and g._decision.eq(g.kickoff_utc-pd.Timedelta(minutes=20)).all()
          and g.kickoff_utc.lt(CUTOFF).all() and g._ready.lt(CUTOFF).all()
          and g._ready.ge(g.kickoff_utc+pd.Timedelta(minutes=150)).all(), "开发季或成熟边界错误")
    f = b4.enrich(b4.contract_quotes(g.loc[g.mcat.eq("card")].copy()), "B04_B_5state_init_score")
    cols = list(cfg["tracks"]["big5_live"]["full_features"])
    check(len(cols)==len(set(cols))==54 and f.unit.isin(cd.t.UNIT).all(), "特征或标签错误")
    # 调原 CardSmooth，冻结线上先验的均值/尺度/截距。其余两次前向拟合只供训练 OOF。
    progress(1,"已签名开发季，牌盘样本就绪")
    state = {}
    def capture_scale(*a,**k):
        s=scale_cls(*a,**k); state["scaler"]=s; return s
    def capture_min(*a,**k):
        sol=solver(*a,**k); state["coef"]=sol.x.reshape(len(cols)+1,5); return sol
    solver,scale_cls = cd.minimize,cd.StandardScaler
    tiny=f.iloc[:min(128,len(f))].copy()
    with patch.object(cd,"StandardScaler",side_effect=capture_scale), patch.object(cd,"minimize",side_effect=capture_min):
        golden,_=cd.smooth(f,tiny,cols)
    # np.nansum / n 非缺失才是权威填补均值；StandardScaler.mean_ 是填补后均值（末位可能不同）。
    x=b4._extract_f64(f,cols); state["fill"]=np.nansum(x,axis=0)/np.maximum(1,np.isfinite(x).sum(0))
    scaler=state.pop("scaler"); state["mean"]=scaler.mean_;state["scale"]=scaler.scale_
    check(np.allclose(predict_prior(tiny,cols,state),golden,rtol=0,atol=1e-14),"部署先验未复现")
    progress(2,"部署平滑先验已拟合并对齐")
    cached={}; train=xgb.train; smooth=cd.smooth; completed=0
    def log_fold(*args,**kwargs):
        nonlocal completed
        fit=smooth(*args,**kwargs);completed+=1
        progress(2+completed,"按时间前向的训练内先验")
        return fit
    def capture_booster(*a,**k):
        check("booster" not in cached, "试图拟合第二个残差头")
        cached["booster"]=train(*a,**k);return cached["booster"]
    with patch.object(xgb,"train",side_effect=capture_booster), patch.object(cd,"smooth",side_effect=log_fold):
        result,folds=original.predict_pair(f,tiny,cols,cfg,golden,arms=(original.XGB,))
    check(len(folds)==completed==2,"前向先验折数变化")
    progress(5,"唯一残差树已拟合")
    expected=result[original.XGB]
    p=predict_card(tiny,cols,state,cached["booster"])
    check(np.allclose(p,expected,rtol=0,atol=1e-14),"重载路径与原训练器投影不符")
    import tempfile
    out.parent.mkdir(parents=True,exist_ok=True)
    manifest=dict(arm=original.XGB,dev_sha=source_sha,config_sha=cd.CFG_SHA,fit_cutoff_exclusive=CUTOFF.isoformat(),
        max_ready=f._ready.max().isoformat(),seasons=sorted(f.season.unique()),features=cols,card_rows=len(f),
        physical_fits={"forward_prior":len(folds),"deployment_prior":1,"residual_xgb":1},folds=folds,
        exposure_rows=0,calibration_fits=0,illegal_mass_dev_smoke=float(np.max(np.where(
            (b4.geometry(tiny)[2][:,None] & (1<<np.arange(5)))==0,p,0.))),
        sha256={})
    with tempfile.TemporaryDirectory(prefix=".card-stage-",dir=out.parent) as tmp:
        stage=Path(tmp)
        np.savez(stage/"prior.npz",**state);cached["booster"].save_model(stage/"xgb.json")
        manifest["sha256"]={n:sha(stage/n) for n in ("prior.npz","xgb.json")}
        (stage/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),"utf-8")
        stored,fitted=load_card(stage,cols,source_sha)
        check(np.allclose(predict_card(tiny,cols,stored,fitted),p,rtol=0,atol=1e-14),"落盘重载概率不符")
        stage.rename(out)
    progress(6,"权重已重新加载比对并原子冻结")
    return manifest


def load_card(directory, cols, expected_sha=cd.PACK_SHA):
    import xgboost as xgb
    m=json.loads((directory/"manifest.json").read_bytes())
    check(m["arm"]==original.XGB and m["dev_sha"]==expected_sha and m["config_sha"]==cd.CFG_SHA
          and m["features"]==cols and m["exposure_rows"]==0 and pd.Timestamp(m["max_ready"])<CUTOFF
          and set(m["seasons"])<=set(cd.t.DEV if expected_sha==cd.PACK_SHA else (*cd.t.DEV,"2022-23")) and m["physical_fits"]["residual_xgb"]==1
          and set(m["sha256"])=={"prior.npz","xgb.json"} and all(sha(directory/n)==h for n,h in m["sha256"].items()),"冻结牌头验签失败")
    with np.load(directory/"prior.npz",allow_pickle=False) as z: params=dict(z)
    b=xgb.Booster(params={"nthread":1});b.load_model(directory/"xgb.json")
    return params,b


def predict_dual(f,cols,static):
    import lightgbm as lgb
    import xgboost as xgb
    assets=static["verified_bytes"]; mask=b4.geometry(f)[2]
    prior=json.loads(assets["learned_prior"])["legal_mask_priors"]
    # 与签名模型的打包器 _margin_hist_prior 一致：新盘型只用合法状态均匀先验，不看暴露季标签。
    hist=np.empty((len(mask),5),dtype=np.float64)
    for m in np.unique(mask):
        bits=((int(m)&(1<<np.arange(5)))>0).astype(np.float64)
        check(bits.any(),"空合法掩码")
        hist[mask==m]=prior.get(str(int(m)),bits/bits.sum())
    hist=np.log(np.maximum(hist,1e-35))
    theory=cd.log_prior(f)[0]
    x=b4._extract_f64(f,cols); dm=xgb.DMatrix(x,feature_names=cols,base_margin=hist,nthread=1)
    bsum=np.zeros((len(f),5)); csum=np.zeros_like(bsum)
    for seed in SLOTS:
        b=lgb.Booster(model_str=assets["model_weights"][f"b04b_lgbm_seed_{seed}"].decode())
        c=xgb.Booster(params={"nthread":1}); c.load_model(bytearray(assets["model_weights"][f"b04c_xgb_seed_{seed}"]))
        bsum+=b4._restrict(softmax(b.predict(x,raw_score=True,num_threads=1)+theory,axis=1),mask)
        csum+=b4._restrict(softmax(c.predict(dm,output_margin=True).astype("float64"),axis=1),mask)
    return .5*(bsum+csum)/len(SLOTS)
