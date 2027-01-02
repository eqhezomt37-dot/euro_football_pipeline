"""V4.2 three-arm same-CPU water perturbation experiment, signed by window."""
from __future__ import annotations
import argparse, json, time, hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import ExitStack
import numpy as np
import pandas as pd
from scripts import v4_clean_rebuild_6w as r, v4_sameenv_gc as gc, v4_sameenv_anchor as a

ARM0, ARM1, ARM2 = ("ARM0_ORIG","ARM1_NOSKEW","ARM2_B04B_NOSKEW")
ARMS=(ARM0,ARM1,ARM2)
SEEDS=[42,2024]
F=a.FAM
SECTORS=(("goal","corner"),("card",))
SCEN={"base":0.,"m01":-.01,"p01":.01,"m02":-.02,"p02":.02,"m05":-.05,"p05":.05}
BASE=Path(__file__).resolve().parents[1]
need=a.need;read=a.read;sha=a.sha


def register():
    # Only this process sees the three new recipes; no modification of old registry or production.
    original=r.V4_REBUILD_6W["Slim39F_AllCorner_AllClose"]
    for arm in ARMS:
        cols=list(original["features"])
        if arm!=ARM0:cols.remove("mkt_water_skew")
        priors=dict(original["priors"])
        if arm==ARM2:priors["xgboost"]=r.THEORY
        r.V4_REBUILD_6W[arm]=dict(original,name=arm,features=cols,priors=priors)
        need(len(cols)==(39 if arm==ARM0 else 38) and r.plan(arm)==((SECTORS[0],48),(SECTORS[1],36)),"unexpected base recipe")


def registered_windows(source):
    w=r.parse_windows(",".join([*r.SIX,"freeze"]),source)
    need(len(w)==7 and w[-1]=="freeze","six window registry drift")
    return w


def init(source,close,threads):
    register()
    gc.source_guard(source,close);gc.init(source,close,threads,"cpu")


def perturb(f,delta):
    # Counterfactual conditional on identical line+other market context, both sides of every quoted opportunity.
    if delta==0:return f.copy()
    y=f.copy()
    sign=np.where(f.side.isin(["home","over"]),1.,-1.)
    y["hk_odds"]=f.hk_odds.to_numpy()+sign*delta
    y["opp_hk_odds"]=f.opp_hk_odds.to_numpy()-sign*delta
    need(y[["hk_odds","opp_hk_odds"]].gt(0).to_numpy().all(),"not valid positive HK water")
    skew=lambda g:(1+g.opp_hk_odds)/(2+g.hk_odds+g.opp_hk_odds)-.5
    y["mkt_water_skew"]=f.mkt_water_skew+skew(y)-skew(f)
    # Contract quotes recomputes the same-period totals first, then Asian fair probabilities.
    y=r.b4.enrich(r.b4.contract_quotes(y),r.THEORY)
    need(y.index.equals(f.index) and y[list(r.KEY)].equals(f[list(r.KEY)]) and y.unit.equals(f.unit),"shock identity changed")
    need(np.allclose(y.opp_hk_odds,f.opp_hk_odds.to_numpy()-sign*delta,rtol=0,atol=1e-12),"opposite water mismatch")
    return y


def train_set(dev,close,z,cut):
    original=[r.split_history(dev,cut,n,m) for m,n in [(SECTORS[0],48),(SECTORS[1],36)]]
    out=[r.replace_corner_train(original[0],close,z,cut,48,SECTORS[0],"ARM0_ORIG"),original[1]]
    for tr in out:
        need(tr._ready.le(cut).all() and tr._decision.lt(cut).all() and not tr.season.eq("2026-27").any()
             and not tr.match_id.isin(z.match_id).any(),"fit crossed cutoff or heldout keys")
    # Same canonical opportunity order in every arm, independent of input order.
    sort=lambda f:f.sort_values(r.EXTRA_KEY,kind="stable").reset_index(drop=True)
    return [sort(f) for f in out],[sort(f) for f in original]


def window_plan(source,close,threads):
    init(source,close,threads);state=r.STATE;plan={}
    for w in registered_windows(source):
        if w=="freeze":
            cut=r.FREEZE; z=state["dev"].iloc[:0]
        else:cut,z=r.target_window(state["dev"],w,None)
        train,strict=train_set(state["dev"],state["close"],z,cut)
        plan[w]=dict(cutoff=cut.isoformat(),train_rows=[len(x) for x in train],
                     train_sha=[gc.digest_rows(x,r.EXTRA_KEY) for x in train],
                     strict_prior_sha=[gc.digest_rows(x,r.EXTRA_KEY) for x in strict])
        print(w,plan[w]["train_rows"],flush=True)
    return plan


def verify(folder,expected):
    rec=read(folder/"smooth.receipt.json")
    need(all(rec.get(k)==v for k,v in expected.items()),"wrong smooth receipt")
    names={"predictions.parquet"}
    for h in ("goal-corner","card"):
        for fam in F:
            names.add(f"{h}/{fam}/head_{fam}.json")
            names.update(f"{h}/{fam}/"+r.MODEL_FILE[fam].format(s) for s in rec["seeds"])
    need(set(rec["files"])==names and all(sha(folder/k)==h for k,h in rec["files"].items()),"bad smooth artifact set")
    return rec


def run(source,plan,w,out,seeds,smoke,threads):
    state=r.STATE
    if w=="freeze":
        need(not smoke,"no stress smoke")
        pr=read(source/"stress/receipt.json");need(r.source_rows_sha(pr)==a.STRESS and pr["schema"]==r.STRICT,"wrong stress")
        state["stress"],_=r.load_role(source,"stress",False)
    cut,z=r.target_window(state["dev"],w,state.get("stress"))
    tr,strict=train_set(state["dev"],state["close"],z,cut)
    ident=plan[w]
    need(ident==dict(cutoff=cut.isoformat(),train_rows=[len(x) for x in tr],train_sha=[gc.digest_rows(x,r.EXTRA_KEY) for x in tr],
                     strict_prior_sha=[gc.digest_rows(x,r.EXTRA_KEY) for x in strict]),"training support drift")
    z=z.reset_index(drop=True);z["partition"],z["window_id"]="evaluation",w
    a.keycheck(z);scenes={k:perturb(z,v) for k,v in SCEN.items()}
    keys=z[[c for c in r.META if c in z]].copy()
    for s,f in scenes.items():keys[s+"_hk"]=f.hk_odds.to_numpy()
    counter=0;t0=time.monotonic();total=len(ARMS)*2*len(F)*len(seeds);envs={}
    def prog(label):
        nonlocal counter
        counter+=1;seconds=time.monotonic()-t0
        print(f"[{r.now()}] [{counter}/{total}] {w} · {label} | 预计剩余 {seconds*(total-counter)/counter:.0f}s",flush=True)
    for arm in ARMS:
        folder=out/arm/w;cols=r.columns(arm,z.columns)
        priors=r.prior_recipe(arm)
        proof=dict(schema="v42.smooth.v1",arm=arm,window=w,source=a.DEV,close_sha=a.CLOSE,stress_sha=a.STRESS if w=="freeze" else None,
                   code=r.dual.code_sha(__file__),recipe_sha=r.tree_config.semantic(state["cfg"]),columns=cols,priors=priors,
                   fold=ident,seeds=seeds,smoke=smoke,physical_fits=2*len(F)*len(seeds),rounds=2 if smoke else 400,
                   val_sha=gc.digest_rows(z,a.K),scenarios=SCEN)
        if folder.exists():
            rec=verify(folder,proof)
            for fam in F:
                need(rec["audit_env"][fam]==gc.env_record(fam,{"cpu"},threads,"cpu"),"resume environment drift")
                need(fam not in envs or envs[fam]==rec["audit_env"][fam],"same-window environment mismatch")
                envs[fam]=rec["audit_env"][fam]
            for _ in range(proof["physical_fits"]):prog(arm+" verified")
            continue
        folder.parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=folder.parent) as temp,ExitStack() as ctx:
            stage=Path(temp)/"stage";stage.mkdir()
            ctx.enter_context(r.threadpool_limits(limits=1,user_api="blas"))
            ctx.enter_context(r.threadpool_limits(limits=threads,user_api="openmp"))
            pred={s:np.empty((len(z),5),dtype=np.float64) for s in SCEN}; audit=[]; arm_env={}
            for j,markets in enumerate(SECTORS):
                ix=z.mcat.isin(markets).to_numpy();n=int(ix.sum()); block=pd.concat([scenes[s].loc[ix] for s in SCEN],ignore_index=True)
                # Explicitly compare remaining runtime feature matrices, not just column names.
                mx=r.model_x(block,cols,arm).reshape(len(SCEN),n,len(cols))
                changes={s:[c for k,c in enumerate(cols) if not np.array_equal(mx[si,:,k],mx[0,:,k],equal_nan=True)] for si,s in enumerate(SCEN)}
                mask=r.b4.geometry(block)[2];fallback=~np.isfinite(block[r.b4.MP].to_numpy(float)).all(1)
                detail=dict(head="-".join(markets),latest_ready=tr[j]._ready.max().isoformat(),train_seasons=sorted(tr[j].season.unique()),
                    changed_tree_columns=changes,theory_fallback={s:int(v.sum()) for s,v in zip(SCEN,np.split(fallback,len(SCEN)))})
                tensors=[];prior_sig={}
                for fam in F:
                    dst=stage/"-".join(markets)/fam;dst.mkdir(parents=True)
                    mods,hist=r.train_head(tr[j],cols,arm,seeds,dst,smoke,threads,"cpu",lambda s:prog(arm+" · "+s),
                                           cut,only_family=fam,strict_prior=strict[j])
                    prior_sig[fam]=a.bh(r.prior(priors[fam],block,mask,hist))
                    actual={gc.actual_device(f,model,dst/r.MODEL_FILE[f].format(seed)) for seed,(f,model) in zip(seeds,mods)}
                    env=gc.env_record(fam,actual,threads,"cpu")
                    need(fam not in envs or envs[fam]==env,"same-window CPU environment differs");envs[fam]=env;arm_env[fam]=env
                    # Combined scenario block shares actual trained models, predicts all rows for each variant.
                    tensors.append(r.infer(mods,hist,block,arm,cols,threads).reshape(len(SCEN),n,5))
                merged=(tensors[0]+tensors[1])*.5
                detail["prior_margin_sha"]=prior_sig; audit.append(detail)
                for si,s in enumerate(SCEN):pred[s][ix]=merged[si]
            for s,p in pred.items():
                a.legal(p,z.legal_mask)
                for i,n in enumerate(r.P):keys[s+"_"+n]=p[:,i]
            keys.to_parquet(stage/"predictions.parquet",index=False)
            mem=r.psutil.Process().memory_info()
            rec=dict(**proof,audit_env=arm_env,audit= audit,seconds=time.monotonic()-t0,peak_mib=getattr(mem,"peak_wset",mem.rss)/2**20,
                     files={x.relative_to(stage).as_posix():sha(x) for x in stage.rglob("*") if x.is_file()})
            r.write(stage/"smooth.receipt.json",rec);stage.rename(folder)
    need(counter==total,"physical count mismatch")


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("plan","fit"))
    for n in ("source","close","plan"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--out",type=Path);p.add_argument("--windows");p.add_argument("--seeds",type=r.parse_seeds,default=SEEDS);p.add_argument("--threads",type=int,default=4);p.add_argument("--smoke",action="store_true")
    x=p.parse_args();x.source=x.source.resolve();x.close=x.close.resolve();x.plan=x.plan.resolve()
    need(0<x.threads<=6,"thread budget")
    protected=(x.source,x.close.parent,BASE,r.MAIN)
    if x.action=="plan":
        need(not x.plan.exists() and not any(x.plan.is_relative_to(y.resolve()) for y in protected),"fresh plan")
        x.plan.parent.mkdir(parents=True,exist_ok=True);r.write(x.plan,window_plan(x.source,x.close,x.threads));return
    need(x.out is not None and not any(x.out.resolve().is_relative_to(y.resolve()) for y in protected),"fresh out")
    allw=registered_windows(x.source);ws=r.parse_subset(x.windows,allw) if x.windows else allw
    need((not x.smoke and x.seeds==SEEDS) or (x.smoke and len(ws)==len(x.seeds)==1 and ws[0]!="freeze" and x.seeds[0] in SEEDS),"invalid scope")
    plan=read(x.plan);need(list(plan)==allw,"plan window drift")
    init(x.source,x.close,x.threads)
    for i,w in enumerate(ws,1):run(x.source,plan,w,x.out.resolve(),x.seeds,x.smoke,x.threads);print(f"[{r.now()}] [{i}/{len(ws)}] {w} done",flush=True)


if __name__=="__main__":main()

