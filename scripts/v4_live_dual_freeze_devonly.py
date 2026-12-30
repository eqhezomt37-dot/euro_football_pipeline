"""同新开发源冻结D的外层权重，只供已封开发合同的历史压力研究。"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
if __name__=="__main__":
    os.environ.setdefault("V4_RESEARCH_ROOT","D:/euro_football_pipeline")
import json
import time
import tempfile
from unittest.mock import patch
import numpy as np
import pandas as pd
from scripts import v4_live_dual_devonly as d
a,c,b4=d.a,d.c,d.b4
DEST=d.DEST/"frozen_d"

def manifest():
    rec=json.loads((DEST/"manifest.json").read_bytes())
    expected={"b04b_lgbm_seed_"+str(seed) for seed in d.SEEDS}|{"b04c_xgb_seed_"+str(seed) for seed in d.SEEDS}|{"prior.json"}
    a.check(rec["identity"]==d.identity() and rec["freeze_script_sha"]==d.code_sha(__file__) and rec["fit_count"]==10 and rec["exposure_rows"]==0
        and pd.Timestamp(rec["max_ready"])<c.t.h.CUTOFF and rec["fit_cutoff"]==c.t.h.CUTOFF.isoformat()
        and set(rec["sha256"])==expected and all(a.sha(DEST/p)==h for p,h in rec["sha256"].items()),"冻结新D验签失败")
    return rec

def static():
    return static_from(DEST,manifest())

def static_from(folder,rec):
    # 复用已验签的冻结F14及54列schema；新权重由独立manifest而非旧模型ID验证。
    previous=c.t.h.frozen_d();out=dict(previous)
    out["verified_bytes"]=dict(previous["verified_bytes"])
    out["verified_bytes"]["model_weights"]={n:(folder/n).read_bytes() for n in rec["sha256"] if n!="prior.json"}
    out["verified_bytes"]["learned_prior"]=(folder/"prior.json").read_bytes()
    out["model_asset_id"]=a.sha(folder/"manifest.json")
    return out

def main():
    a.check(not DEST.exists(),"新D已冻结，不重复拟合")
    f,_,cols,cfg,_,_=c.load()
    end=c.t.h.CUTOFF;start=end-pd.DateOffset(months=36)
    tr=f.loc[f._ready.ge(start)&f._ready.lt(end)].copy()
    tr,dropped_neg=d.drop_negative_total_rows(tr)
    a.check(len(tr) and tr._decision.lt(end).all() and tr.season.isin(c.t.TRAIN).all(),"冻结窗口非法")
    train=b4.enrich(b4.contract_quotes(tr),"B04_B_5state_init_score")
    mask=b4.geometry(train)[2];y=np.searchsorted(a.UNIT,train.unit.to_numpy())
    prior=b4.causal_hist_freq_prior_fn(y,mask)
    unique,idx=np.unique(mask,return_index=True)
    values=prior(train.iloc[idx],unique)
    table={str(int(m)):list(v) for m,v in zip(unique,values)}
    import lightgbm as lgb
    import xgboost as xgb
    DEST.parent.mkdir(parents=True,exist_ok=True);begin=time.monotonic();n=0
    with tempfile.TemporaryDirectory(dir=DEST.parent,prefix=".frozen-d-") as tmp:
        from pathlib import Path
        stage=Path(tmp)/"ready";stage.mkdir()
        sample=train.iloc[:16]; expected=[]
        (stage/"prior.json").write_text(json.dumps({"legal_mask_priors":table}),"utf-8")
        for (exp,family),prefix in zip(d.MEMBERS,("b04b_lgbm_seed_","b04c_xgb_seed_")):
            cache={}
            for seed in d.SEEDS:
                mod=lgb if family=="lightgbm" else xgb;real=mod.train
                captured=[]
                def save(*args,**kw):
                    fit=real(*args,**kw);captured.append(fit);return fit
                with d.tree_threads(6), patch.object(mod,"train",side_effect=save):
                    fn,count=b4.fit_seed(tr,exp,cols,cfg,seed,family,"cpu",train,_train_cache=cache)
                expected.append(fn(sample))
                a.check(count==1 and len(captured)==1,"冻结拟合次数异常")
                booster=captured[0];name=prefix+str(seed)
                if family=="lightgbm":(stage/name).write_bytes(booster.model_to_string().encode("utf-8"))
                else:(stage/name).write_bytes(bytes(booster.save_raw(raw_format="ubj")))
                n+=1;elapsed=time.monotonic()-begin
                print(f"[{n}/10] 冻结同源D | 已用 {elapsed:.1f}s | 预计剩余 {elapsed*(10-n)/n:.0f}s",flush=True)
        rec=dict(identity=d.identity(),freeze_script_sha=d.code_sha(__file__),fit_count=n,exposure_rows=0,fit_cutoff=end.isoformat(),max_ready=tr._ready.max().isoformat(),
                 rows=len(tr),dropped_negative_total_rows=dropped_neg,features=cols,sha256={p.name:a.sha(p) for p in stage.iterdir()})
        (stage/"manifest.json").write_text(json.dumps(rec,ensure_ascii=False,indent=2),"utf-8")
        got=c.t.h.predict_dual(sample,cols,static_from(stage,rec))
        want=np.mean(np.stack(expected),axis=0)
        a.check(np.allclose(got,want,atol=1e-12,rtol=0),"新权重重载预测不一致")
        stage.rename(DEST)
    manifest()
if __name__=="__main__":main()
