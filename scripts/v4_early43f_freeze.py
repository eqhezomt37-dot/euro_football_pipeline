"""Pin Early 43F, reuse the exact signed 31-window recipes, never read exposure during fit."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import os
import time

from scripts import v4_early_dual_devonly as early
import numpy as np
import pandas as pd
import psutil
from prediction.frozen_live_heads import predict
from verification.live_cutover import recipe, early_assets, early_config, CUTOFF


def file_sha(path):
    h=sha256()
    with path.open("rb") as f:
        for blob in iter(lambda:f.read(1024*1024),b""):
            h.update(blob)
    return h.hexdigest()


def report(n,total,step,started,step_start):
    elapsed=time.monotonic()-started
    print(f"[{time.strftime('%H:%M:%S')}] [{n}/{total}] {step} | 本步 {time.monotonic()-step_start:.1f}s | 预计剩余 {elapsed*(total-n)/max(n,1):.0f}s",flush=True)


def freeze(out, threads, smoke=False):
    # Never overwrite immutable release, even under an identical output name.
    out=Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(out)
    if threads<1 or threads>max(1,int((os.cpu_count() or 1)*.75)):
        raise ValueError("CPU budget exceeded")
    started=time.monotonic()
    print(f"[{time.strftime('%H:%M:%S')}] 启动 {'单种子烟测' if smoke else '正式10成员冻结'} | {threads}线程，源={early.PIN}",flush=True)
    f,_,cols,cfg=early.load()
    contract=early_config()
    early.check(cols==contract["features"] and early.b4.base.semantic(cfg)==contract["research_config"],"43F recipe differs from signed OOF")
    b4=early.b4
    start=CUTOFF-pd.DateOffset(months=36)
    tr=f.loc[f._ready.ge(start)&f._ready.lt(CUTOFF)].copy()
    early.check(len(tr)>0 and tr._decision.lt(CUTOFF).all() and tr.season.isin(early.DEV).all() and tr.quote_time.le(tr.decision_at).all(),"strict Dev freeze boundary")
    total_rows=len(tr)
    seeds=(42,) if smoke else early.SEEDS
    if smoke:
        # Full fixtures, not arbitrary sides; this diagnostic pack is never accepted in production.
        tr=tr.loc[tr.match_id.isin(tr.match_id.drop_duplicates().iloc[:96])].copy()
    train=b4.enrich(b4.contract_quotes(tr),early.MEMBERS[0][0])
    mask=b4.geometry(train)[2]
    y=np.searchsorted(early.U,train.unit.to_numpy())
    prior=b4.causal_hist_freq_prior_fn(y,mask)
    unique,idx=np.unique(mask,return_index=True)
    table={str(int(m)):list(v) for m,v in zip(unique,prior(train.iloc[idx],unique))}
    sample=train.iloc[:64].copy()
    import lightgbm as lgb
    import xgboost as xgb
    expected=[]
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent,prefix=".early-freeze-") as tmp:
        stage=Path(tmp)/"ready"; dual=stage/"dual"; dual.mkdir(parents=True)
        (dual/"prior.json").write_text(json.dumps({"legal_mask_priors":table}),encoding="utf-8")
        n=0
        for (exp,family),prefix in zip(early.MEMBERS,("b04b_lgbm_seed_","b04c_xgb_seed_")):
            cache={}
            for seed in seeds:
                t=time.monotonic(); mod=lgb if family=="lightgbm" else xgb; captured=[]
                with early.tree_threads(threads):
                    real=mod.train
                    def save(*args,**kw):
                        fit=real(*args,**kw);captured.append(fit);return fit
                    with patch.object(mod,"train",side_effect=save):
                        fn,count=b4.fit_seed(tr,exp,cols,cfg,seed,family,"cpu",train,_train_cache=cache)
                    expected.append(fn(sample))
                early.check(count==1 and len(captured)==1,"physical fit count differs")
                booster=captured[0]
                name=prefix+str(seed)
                data=booster.model_to_string().encode() if family=="lightgbm" else bytes(booster.save_raw(raw_format="ubj"))
                (dual/name).write_bytes(data)
                n+=1;report(n,2*len(seeds),name,started,t)
        weights={p.name:p.read_bytes() for p in dual.iterdir()}
        prob=predict(sample,cols,weights,None,b4.geometry(sample)[2],seeds=seeds)
        err=float(np.max(np.abs(prob-np.mean(np.stack(expected),axis=0))))
        early.validate_probs(prob,b4.geometry(sample)[2],sample.unit.to_numpy())
        early.check(err<=1e-12,"serialized Early prediction parity")
        mi=psutil.Process().memory_info()
        rec=dict(schema="early43f_frozen_v1",smoke=smoke,data_sha256=early.PIN,features=cols,
                 research_config=contract["research_config"],fit_cutoff=CUTOFF.isoformat(),
                 train_start=start.isoformat(),max_ready=tr._ready.max().isoformat(),
                 rows=len(tr),full_dev_rows=total_rows,exposure_rows=0,seeds=list(seeds),fit_count=n,
                 identity=early.identity(cfg,cols,seeds),illegal_mass=0,parity_max_abs=err,
                 elapsed_sec=time.monotonic()-started,peak_rss_mib=getattr(mi,"peak_wset",mi.rss)/2**20,
                 sha256={p.name:file_sha(p) for p in dual.iterdir()})
        m=stage/"MANIFEST.json";m.write_text(json.dumps(rec,indent=2,ensure_ascii=False),encoding="utf-8")
        rid=recipe("early",file_sha(m))[0]
        early_assets(stage,rid,smoke=smoke)
        # Complete pack on same filesystem; an existing empty reservation may be atomically replaced.
        if out.exists():
            out.rmdir()
        stage.rename(out)
    print(json.dumps(dict(release_id=rid,manifest_sha256=file_sha(out/"MANIFEST.json"),**rec),ensure_ascii=False),flush=True)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--threads",type=int,default=6)
    a.add_argument("--smoke",action="store_true")
    args=a.parse_args()
    freeze(args.out,args.threads,args.smoke)
