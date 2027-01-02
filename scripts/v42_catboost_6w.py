"""V4.2 Missing-only + ARM2: one fit per (window, head, family, seed), seven real quote scenarios."""
from __future__ import annotations
import argparse, importlib.metadata, time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scripts import v42_missing_only_6w as m, v42_smooth_water_31w as smooth
from scripts import v4_clean_rebuild_6w as r, v4_sameenv_gc as gc, v4_sameenv_anchor as a

FAMILIES=("lightgbm","xgboost","catboost")
ARMS={"LGB+XGB":FAMILIES[:2],"LGB+CAT":FAMILIES[::2],"XGB+CAT":FAMILIES[1:],"LGB+XGB+CAT":FAMILIES,"CAT_ONLY":("catboost",)}
MODEL={"lightgbm":"lgb-{}.txt","xgboost":"xgb-{}.ubj","catboost":"cat-{}.cbm"}
SCEN=m.s.SCEN
SEEDS=m.SEEDS
PLAN_SHA="f987ce948059e0a842398282fa69e1e7db7245a0a281cd7615dbac3bd5a73976"
SIDECAR_SHA="cc79bd986897da5e07d59568dbcf79e8b7866fd23fbd7d15240da1be4919442d"
TAG="v42_catboost"
need=a.need
read=a.read
sha=a.sha
write=r.write
clock=time.perf_counter

def load_plan(path):
    need(sha(path)==PLAN_SHA,"not the signed seven-window Missing-only plan")
    doc=read(path)
    need(set(doc)==set([*r.SIX,"freeze"]),"window registry drift")
    return doc

def init(source,close,missing):
    need(sha(missing/"receipt.json")==SIDECAR_SHA,"wrong formal Missing-only sidecar")
    m.init(source,close,missing,4,False)
    smooth.register()

def expected_files(seeds):
    return {"metadata.parquet"} | {f"{'-'.join(mk)}/{fam}/"+MODEL[fam].format(seed)
        for mk in m.HEADS for fam in FAMILIES for seed in seeds} | {
        f"{fam}-{seed}.npy" for fam in FAMILIES for seed in seeds}

def verify(folder,proof):
    rec=read(folder/"cat.receipt.json")
    need(all(rec.get(k)==v for k,v in proof.items()),"cell scope mismatch")
    need(set(rec["files"])==expected_files(rec["seeds"]) and
         all(sha(folder/k)==v for k,v in rec["files"].items()),"wrong/tampered payload")
    return rec

def share_lgb(rows,params):
    # The established LightGBM recipe samples <=200k rows to choose bins. Above that,
    # distinct seeds can create distinct cuts. Never replace seed 2024's bins with seed 42's.
    return rows<=params.get("bin_construct_sample_cnt",params.get("subsample_for_bin",200000)) or any(k in params for k in ("data_random_seed","data_seed"))

def fit_family(fam,x,y,margin,xv,mv,mask,cols,seeds,dst,rounds,announce):
    import lightgbm as lgb
    import xgboost as xgb
    from catboost import Pool,CatBoostClassifier
    cfg=dict(r.STATE["cfg"]["models"].get(fam,{})); cfg.pop("n_estimators",None)
    prepared={};data_info=[];out=[];nthreads=4;native_prior_mode=None
    if fam=="lightgbm":
        cfg.update(num_threads=nthreads,objective="multiclass",num_class=5,verbosity=-1,force_col_wise=True)
    elif fam=="xgboost":
        cfg.update(nthread=nthreads,objective="multi:softprob",num_class=5,device="cpu",tree_method="hist")
        valid=xgb.DMatrix(xv,base_margin=mv,nthread=nthreads,feature_names=cols)
    def dataset(seed):
        key=seed if fam=="lightgbm" and not share_lgb(len(y),cfg) else 0
        if key not in prepared:
            t=clock()
            if fam=="lightgbm":
                d=lgb.Dataset(x,label=y,init_score=margin,feature_name=cols,
                    params=dict(cfg,seed=seed),free_raw_data=False).construct()
            elif fam=="xgboost":
                d=xgb.QuantileDMatrix(x,label=y,base_margin=margin,nthread=nthreads,
                                     max_bin=cfg.get("max_bin",256),feature_names=cols)
            else:
                d=Pool(x,label=y,baseline=margin,feature_names=cols,thread_count=nthreads)
                # Explicitly share the native training cuts (not just a Python wrapper).
                d.quantize(border_count=254,nan_mode="Min",random_seed=42,task_type="CPU")
            prepared[key]=d;data_info.append(dict(key=key,build_seconds=clock()-t))
        return prepared[key]
    for seed in seeds:
        d=dataset(seed)
        t=clock();need(dataset(seed) is d,"cache identity"); lookup=clock()-t
        model_path=dst/MODEL[fam].format(seed)
        if fam=="lightgbm":
            model=lgb.train(dict(cfg,seed=seed),d,num_boost_round=rounds)
            model.save_model(str(model_path));raw=model.predict(xv,raw_score=True,num_threads=nthreads)+mv
        elif fam=="xgboost":
            model=xgb.train(dict(cfg,seed=seed),d,num_boost_round=rounds)
            model.save_model(model_path);raw=model.predict(valid,output_margin=True)
        else:
            model=CatBoostClassifier(iterations=rounds,depth=6,learning_rate=.03,l2_leaf_reg=5.,
                classes_count=5,loss_function="MultiClass",grow_policy="SymmetricTree",nan_mode="Min",task_type="CPU",
                thread_count=nthreads,random_seed=seed,verbose=False,allow_writing_files=False,border_count=254)
            model.fit(d);model.save_model(str(model_path))
            # Prediction on float32 FEATURES ONLY returns the learned residual. Market margin added once.
            residual=model.predict(xv,prediction_type="RawFormulaVal",thread_count=nthreads)
            raw=np.asarray(residual,dtype=np.float64)+mv
            need(model.get_all_params()["task_type"]=="CPU" and model.classes_.tolist()==list(range(5)),"CAT device/classes")
            # Verify baseline accounting against native Pool prediction, not model self-report.
            probe=Pool(xv[:32],baseline=mv[:32],feature_names=cols,thread_count=nthreads)
            native=model.predict(probe,prediction_type="RawFormulaVal",thread_count=nthreads)
            if np.allclose(native,raw[:32],rtol=0,atol=1e-5):native_prior_mode="pool_adds_baseline"
            elif np.allclose(native,residual[:32],rtol=0,atol=1e-5):native_prior_mode="pool_ignores_baseline"
            else:raise ValueError("CatBoost prediction incompatible with explicit baseline-once contract")
        dev="cpu" if fam=="catboost" else gc.actual_device(fam,model,model_path)
        prob=r.b4._restrict(r.softmax(np.asarray(raw,dtype=np.float64),axis=1),mask)
        out.append(r.legality(prob,mask));announce(fam,seed)
    return out,dict(native_pool_mode=native_prior_mode,dataset_builds=data_info,repeat_lookup_seconds=lookup,models=len(seeds),
        avoided_builds=len(seeds)-len(prepared),shared=len(prepared)==1,cpu_env=gc.env_record(fam,{dev},nthreads,"cpu"))

def run(source,plan,w,out,smoke=False):
    seeds=[42] if smoke else SEEDS; rounds=2 if smoke else 400; t0=clock()
    need(w in plan and (not smoke or w!="freeze"),"illegal window/smoke")
    if w=="freeze":
        pr=read(source/"stress/receipt.json");need(r.source_rows_sha(pr)==a.STRESS and pr["schema"]==r.STRICT,"unsigned stress")
        r.STATE["stress"],_=r.load_role(source,"stress",False)
    cut,z=r.target_window(r.STATE["dev"],w,r.STATE.get("stress"));z=z.reset_index(drop=True)
    ts,st,counts=m.folds(cut,z); fold=m.identity(ts,st,counts,cut)
    need(plan[w]==fold,"calendar/causal training row support changed")
    train=ts[m.UNIFIED];del ts,st
    z["window_id"],z["partition"]=w,"evaluation";a.keycheck(z)
    cols=r.columns(smooth.ARM,z.columns);need(len(cols)==38 and "mkt_water_skew" not in cols,"ARM2 feature drift")
    proof=dict(schema="v42.catboost.v1",window=w,source=a.DEV,stress_sha=a.STRESS if w=="freeze" else None,
        fold=fold,missing_receipt=SIDECAR_SHA,plan_sha=PLAN_SHA,seeds=seeds,rounds=rounds,smoke=smoke,
        physical_fits=6*len(seeds),columns=cols,scenarios=SCEN,priors=dict.fromkeys(FAMILIES,r.THEORY),
        trainer_code=r.dual.code_sha(__file__),recipe_sha=r.tree_config.semantic(r.STATE["cfg"]),val_sha=gc.digest_rows(z,a.K))
    return train_prepared(z,train,out,proof,TAG)


def train_prepared(z,train,out,proof,tag):
    """Run the unchanged native fit kernel against an independently sealed fold."""
    w,seeds,rounds,cols=(proof[k] for k in ("window","seeds","rounds","columns"))
    t0=clock()
    dst=out/tag/w
    if dst.exists():
        rec=verify(dst,proof)
        for detail in rec["audit"]:
            for f,meta in detail["families"].items():
                need(meta["cpu_env"]==gc.env_record(f,{"cpu"},4,"cpu"),"resume environment drift")
        return
    dst.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dst.parent) as tmp,ExitStack() as ctx:
        folder=Path(tmp)/"stage";folder.mkdir()
        ctx.enter_context(r.threadpool_limits(limits=1,user_api="blas"))
        ctx.enter_context(r.threadpool_limits(limits=4,user_api="openmp"))
        scenes=[m.s.perturb(z,v) for v in SCEN.values()]
        packet=z[list(dict.fromkeys([*[c for c in r.META if c in z],*a.K]))].copy()
        for name,frame in zip(SCEN,scenes):packet[name+"_hk"]=frame.hk_odds.to_numpy()
        packet.to_parquet(folder/"metadata.parquet",index=False)
        result={(f,seed):np.empty((len(SCEN),len(z),5),np.float64) for f in FAMILIES for seed in seeds}
        elapsed=[];audit=[]
        def announce(f,seed):
            elapsed.append(clock()-t0);i=len(elapsed);cnt=proof["physical_fits"]
            print(f"[{r.now()}] [{i}/{cnt}] {w} {f} seed={seed} | 预计剩余 {elapsed[-1]*(cnt-i)/i:.0f}s",flush=True)
        for mk,tr in zip(m.HEADS,train):
            ix=z.mcat.isin(mk).to_numpy();block=pd.concat([v.loc[ix] for v in scenes],ignore_index=True)
            xv=np.ascontiguousarray(r.model_x(block,cols,smooth.ARM),dtype=np.float32)
            # All seven scenarios are real repricings; water enters B04_B, never the 38 tree columns.
            tensors=xv.reshape(len(SCEN),int(ix.sum()),-1)
            need(all(np.array_equal(q,tensors[0],equal_nan=True) for q in tensors[1:]),"shock changed 38F matrix")
            tv=clock();x=np.ascontiguousarray(r.model_x(tr,cols,smooth.ARM),dtype=np.float32);build=clock()-tv
            mask=r.b4.geometry(tr)[2];vm=r.b4.geometry(block)[2];y=np.searchsorted(r.U,tr.unit.to_numpy())
            need(np.isin(tr.unit,r.U).all() and r.bits(mask)[np.arange(len(y)),y].all(),"invalid training labels")
            margin=r.prior(r.THEORY,tr,mask,{});mv=r.prior(r.THEORY,block,vm,{})
            detail=dict(head="-".join(mk),rows=len(tr),latest_ready=tr._ready.max().isoformat(),
                train_seasons=sorted(tr.season.unique()),rows_sha=gc.digest_rows(tr,r.EXTRA_KEY),features_dtype=str(x.dtype),
                matrix_bytes=x.nbytes,float64_equivalent_bytes=x.size*8,feature_seconds=build,
                train_margin_sha=a.bh(margin),prediction_margin_sha=a.bh(mv),prior_fallback_rows=int((~np.isfinite(tr[r.b4.MP]).all(axis=1)).sum()),families={})
            for fam in ("catboost","lightgbm","xgboost"):
                fd=folder/detail["head"]/fam;fd.mkdir(parents=True)
                pp,perf=fit_family(fam,x,y,margin,xv,mv,vm,cols,seeds,fd,rounds,announce)
                detail["families"][fam]=perf
                for seed,p in zip(seeds,pp):result[fam,seed][:,ix,:]=p.reshape(len(SCEN),-1,5)
            audit.append(detail)
        for (fam,seed),tensor in result.items():
            for p in tensor:a.legal(p,z.legal_mask)
            np.save(folder/f"{fam}-{seed}.npy",tensor,allow_pickle=False)
        mem=r.psutil.Process().memory_info()
        rec=dict(**proof,audit=audit,seconds=clock()-t0,peak_mib=getattr(mem,"peak_wset",mem.rss)/2**20,
            files={p.relative_to(folder).as_posix():sha(p) for p in folder.rglob("*") if p.is_file()})
        need(len(elapsed)==proof["physical_fits"],"fit counter mismatch")
        write(folder/"cat.receipt.json",rec);verify(folder,proof);folder.rename(dst)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","close","missing","plan","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--windows",required=True);p.add_argument("--threads",type=int,choices=[4],default=4);p.add_argument("--smoke",action="store_true")
    x=p.parse_args();doc=load_plan(x.plan);ws=r.parse_subset(x.windows,list(doc))
    need(not x.smoke or len(ws)==1 and ws[0]!="freeze","smoke = one Dev window")
    need(not any(x.out.resolve().is_relative_to(v.resolve()) for v in (x.source,x.close.parent,x.missing,m.BASE,r.MAIN)),"protected output")
    init(x.source,x.close,x.missing)
    for w in ws:run(x.source,doc,w,x.out,x.smoke)
if __name__=="__main__":main()

