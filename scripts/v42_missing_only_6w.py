"""Strict paired 39F dual-48m missing-only versus AllCorner CPU screening."""
from __future__ import annotations
import argparse,time
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import ExitStack
import numpy as np
import pandas as pd
from scripts import v42_missing_only_features as feat,v42_smooth_water as s,v4_clean_rebuild_6w as r,v4_sameenv_gc as gc,v4_sameenv_anchor as a

SPLIT,UNIFIED="ARM_SPLIT","ARM_UNIFIED_MISSING_ONLY"
ARMS=(SPLIT,UNIFIED); SEEDS=[42,2024]; F=a.FAM; HEADS=(("goal","corner"),("card",))
BASE=s.BASE;need=a.need;read=a.read;sha=a.sha
STATE={}


def register():
    old=r.V4_REBUILD_6W["Slim39F_AllCorner_AllClose"]
    for arm in ARMS:
        r.V4_REBUILD_6W[arm]=dict(old,name=arm,heads=[[list(mk),48] for mk in HEADS])
        need(len(old["features"])==39 and r.prior_recipe(arm)==r.recipes.DUAL,"baseline recipe drift")


def init(source,close,missing,threads,smoke=False,create_smoke=False):
    register();gc.source_guard(source,close);gc.init(source,close,threads,"cpu")
    if create_smoke:feat.smoke_extra(source,missing,r.STATE["dev"],r.STATE["close"])
    extra,digest=feat.load_extra(missing,r.STATE["dev"],smoke)
    STATE.update(extra=extra,sha=digest,smoke=smoke)


def windows(source):return s.registered_windows(source)


def folds(cut,z):
    st=r.STATE;strict=[r.split_history(st["dev"],cut,48,mk) for mk in HEADS]
    split=[r.replace_corner_train(strict[0],st["close"],z,cut,48,HEADS[0],SPLIT),strict[1]]
    unified=[];counts=[]
    for mk,base in zip(HEADS,strict):
        x=STATE["extra"];x=x.loc[x._ready.between(cut-pd.DateOffset(months=48),cut)&x._decision.lt(cut)&x.mcat.isin(mk)&~x.match_id.isin(z.match_id)]
        t=feat.verify_appended(base,x);unified.append(t);counts.append(feat.counts(x))
    sort=lambda f:f.sort_values(r.EXTRA_KEY,kind="stable").reset_index(drop=True)
    for t in split+unified:
        need(t._ready.le(cut).all() and t._decision.lt(cut).all() and not t.match_id.isin(z.match_id).any() and not t.season.eq("2026-27").any(),"causal fit violation")
    return {SPLIT:[sort(x) for x in split],UNIFIED:[sort(x) for x in unified]},[sort(x) for x in strict],counts


def identity(arms,strict,counts,cut):
    return dict(cutoff=cut.isoformat(),source=a.DEV,missing_sha=STATE["sha"],overwrites=0,
        arm_rows={k:[len(x) for x in v] for k,v in arms.items()},arm_sha={k:[gc.digest_rows(x,r.EXTRA_KEY) for x in v] for k,v in arms.items()},
        strict_prior_sha=[gc.digest_rows(x,r.EXTRA_KEY) for x in strict],fallback=counts)


def plan(source):
    d={};dev=r.STATE["dev"]
    for i,w in enumerate(windows(source),1):
        cut,z=(r.FREEZE,dev.iloc[:0]) if w=="freeze" else r.target_window(dev,w,None)
        ts,st,cs=folds(cut,z);d[w]=identity(ts,st,cs,cut)
        print(f"[{r.now()}] [{i}/7] {w} {d[w]['arm_rows']}",flush=True)
    return d


def files(seeds):
    result={"predictions.parquet"}
    for mk in HEADS:
        for f in F:
            head="-".join(mk)+"/"+f
            result.add(head+f"/head_{f}.json")
            result.update(head+"/"+r.MODEL_FILE[f].format(s) for s in seeds)
    return result


def verify(path,expected):
    rec=read(path/"missing.receipt.json")
    need(all(rec.get(k)==v for k,v in expected.items()),"wrong receipt identity")
    need(set(rec["files"])==files(rec["seeds"]) and all(sha(path/k)==v for k,v in rec["files"].items()),"missing/tampered payload")
    return rec


def run(source,doc,w,out,seeds,smoke,threads):
    st=r.STATE
    if w=="freeze":
        need(not smoke,"stress not for smoke")
        pr=read(source/"stress/receipt.json");need(r.source_rows_sha(pr)==a.STRESS and pr["schema"]==r.STRICT,"wrong freeze");st["stress"],_=r.load_role(source,"stress",False)
    cut,z=r.target_window(st["dev"],w,st.get("stress"))
    trs,strict,counts=folds(cut,z);fold=identity(trs,strict,counts,cut)
    if doc is not None:need(fold==doc[w],"signed fold drift")
    z=z.copy().reset_index(drop=True);z["window_id"],z["partition"]=w,"evaluation";a.keycheck(z)
    view=z[[k for k in r.META if k in z]].copy();view["base_hk"]=z.hk_odds
    envs={};counter=0;t0=time.monotonic();total=len(ARMS)*len(HEADS)*len(F)*len(seeds)
    def prog(label):
        nonlocal counter
        counter+=1;dt=time.monotonic()-t0
        print(f"[{r.now()}] [{counter}/{total}] {w} · {label} | 预计剩余 {dt*(total-counter)/counter:.0f}s",flush=True)
    for arm in ARMS:
        dest=out/arm/w;cols=r.columns(arm,z.columns)
        proof=dict(schema="v42.missing.v1",arm=arm,window=w,seeds=seeds,smoke=smoke,rounds=2 if smoke else 400,
                   source=a.DEV,stress_sha=a.STRESS if w=="freeze" else None,close_sha=a.CLOSE,fold=fold,columns=cols,
                   priors=r.prior_recipe(arm),physical_fits=4*len(seeds),code=r.dual.code_sha(__file__),val_sha=gc.digest_rows(z,a.K))
        if dest.exists():
            rec=verify(dest,proof)
            for fam,e in rec["audit_env"].items():
                need(e==gc.env_record(fam,{"cpu"},threads,"cpu"),"resume env mismatch");need(fam not in envs or envs[fam]==e,"different arm environment");envs[fam]=e
            for _ in range(proof["physical_fits"]):prog("verified "+arm)
            continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as td,ExitStack() as ctx:
            tmp=Path(td)/"stage";tmp.mkdir();ctx.enter_context(r.threadpool_limits(limits=1,user_api="blas"));ctx.enter_context(r.threadpool_limits(limits=threads,user_api="openmp"))
            pred=np.empty((len(z),5));proofs=[];armenv={}
            for i,mk in enumerate(HEADS):
                ix=z.mcat.isin(mk);head=z.loc[ix];mats=[]
                for fam in F:
                    folder=tmp/"-".join(mk)/fam;folder.mkdir(parents=True)
                    mods,hist=r.train_head(trs[arm][i],cols,arm,seeds,folder,smoke,threads,"cpu",lambda s:prog(arm+" "+s),cut,only_family=fam,strict_prior=strict[i])
                    e=gc.env_record(fam,{gc.actual_device(f,model,folder/r.MODEL_FILE[f].format(seed)) for seed,(f,model) in zip(seeds,mods)},threads,"cpu")
                    need(fam not in envs or envs[fam]==e,"same window different environment");envs[fam]=e;armenv[fam]=e
                    mats.append(r.infer(mods,hist,head,arm,cols,threads))
                pred[ix]=(mats[0]+mats[1])*.5
                proofs.append(dict(head=list(mk),latest_ready=trs[arm][i]._ready.max().isoformat(),train_seasons=sorted(trs[arm][i].season.unique())))
            a.legal(pred,z.legal_mask);view[a.P]=pred;view.to_parquet(tmp/"predictions.parquet",index=False)
            mem=r.psutil.Process().memory_info();rec=dict(**proof,audit_env=armenv,proofs=proofs,
                  peak_mib=getattr(mem,"peak_wset",mem.rss)/2**20,seconds=time.monotonic()-t0,
                  files={p.relative_to(tmp).as_posix():sha(p) for p in tmp.rglob("*") if p.is_file()})
            r.write(tmp/"missing.receipt.json",rec);tmp.rename(dest)
    need(counter==total,"fit count mismatch")


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=["plan","fit"])
    for k in ("source","close","missing"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--plan",type=Path);p.add_argument("--out",type=Path);p.add_argument("--window");p.add_argument("--threads",type=int,default=4);p.add_argument("--smoke",action="store_true")
    x=p.parse_args();need(0<x.threads<=6,"thread budget")
    if x.action=="plan":
        need(not x.smoke and x.plan is not None and not x.plan.exists(),"formal plan output")
    else:need(x.out is not None and (not x.smoke or x.window and x.window!="freeze"),"output/smoke scope")
    init(x.source,x.close,x.missing,x.threads,x.smoke,create_smoke=x.smoke and not x.missing.exists())
    if x.action=="plan":r.write(x.plan,plan(x.source));return
    ws=[x.window] if x.window else windows(x.source);need(set(ws)<=set(windows(x.source)),"wrong window")
    doc=None if x.smoke else read(x.plan);seeds=[42] if x.smoke else SEEDS
    for w in ws:run(x.source,doc,w,x.out,seeds,x.smoke,x.threads)


if __name__=="__main__":main()

