"""31-window ARM2-only CPU fits; original immutable prediction artifacts are never retrained."""
from __future__ import annotations
import argparse, time
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import ExitStack
import numpy as np
import pandas as pd
from scripts import v42_smooth_water as s, v4_clean_rebuild_6w as r, v4_sameenv_gc as gc, v4_sameenv_anchor as a
from scripts.v4_sameenv_jobs import windows

ARM=s.ARM2; SEEDS=list(a.SEEDS); F=a.FAM; SCEN=s.SCEN; HEADS=(("goal","corner"),("card",))
BASE=s.BASE; need=a.need;read=a.read;sha=a.sha


def register():
    s.register()
    spec=dict(r.V4_REBUILD_6W[ARM],heads=[[list(markets),48] for markets in HEADS])
    r.V4_REBUILD_6W[ARM]=spec
    need(r.plan(ARM)==tuple((mk,48) for mk in HEADS) and len(spec["features"])==38 and "mkt_water_skew" not in spec["features"] and r.prior_recipe(ARM)==dict.fromkeys(F,r.THEORY),"ARM2 contract")


def init(source,close,threads):
    s.init(source,close,threads);register()


def train_set(dev,close,z,cut):
    strict=[r.split_history(dev,cut,48,m) for m in HEADS]
    train=[r.replace_corner_train(strict[0],close,z,cut,48,HEADS[0],ARM),strict[1]]
    sort=lambda f:f.sort_values(r.EXTRA_KEY,kind="stable").reset_index(drop=True)
    for f in train:
        need(f._ready.le(cut).all() and f._decision.lt(cut).all() and not f.season.eq("2026-27").any() and not f.match_id.isin(z.match_id).any(),"future/stress in train")
    return [sort(f) for f in train],[sort(f) for f in strict]


def identify(train,strict,cut):
    return dict(cutoff=cut.isoformat(),train_rows=[len(x) for x in train],
                train_sha=[gc.digest_rows(x,r.EXTRA_KEY) for x in train],
                strict_prior_sha=[gc.digest_rows(x,r.EXTRA_KEY) for x in strict])


def plan(source,close,threads):
    init(source,close,threads);st=r.STATE;result={}
    for i,w in enumerate(windows(source),1):
        cut,z=(r.FREEZE,st["dev"].iloc[:0]) if w=="freeze" else r.target_window(st["dev"],w,None)
        tr,strict=train_set(st["dev"],st["close"],z,cut)
        result[w]=identify(tr,strict,cut)
        print(f"[{r.now()}] [{i}/29] {w} {result[w]['train_rows']}",flush=True)
    return result


def files(seeds):
    names={"predictions.parquet"}
    for mk in HEADS:
        head="-".join(mk)
        for fam in F:
            names.add(f"{head}/{fam}/head_{fam}.json")
            for seed in seeds:names.update([f"{head}/{fam}/"+r.MODEL_FILE[fam].format(seed),f"{head}/{fam}/seed_{seed}.parquet"])
    return names


def verify(folder,expected):
    rec=read(folder/"smooth31.receipt.json")
    need(all(rec.get(k)==v for k,v in expected.items()),"wrong smooth31 identity")
    need(set(rec["files"])==files(rec["seeds"]) and all(sha(folder/k)==h for k,h in rec["files"].items()),"missing or changed payload")
    return rec


def run(source,doc,w,out,seeds,smoke,threads):
    st=r.STATE
    if w=="freeze":
        need(not smoke,"no stress smoke")
        pr=read(source/"stress/receipt.json");need(r.source_rows_sha(pr)==a.STRESS and pr["schema"]==r.STRICT,"wrong pressure source")
        st["stress"],_=r.load_role(source,"stress",False)
    cut,z=r.target_window(st["dev"],w,st.get("stress"))
    tr,strict=train_set(st["dev"],st["close"],z,cut);fold=identify(tr,strict,cut);need(doc[w]==fold,"frozen training support drift")
    z=z.reset_index(drop=True);z["partition"],z["window_id"]="evaluation",w
    a.keycheck(z);cols=r.columns(ARM,z.columns);priors=r.prior_recipe(ARM)
    proof=dict(schema="v42.smooth31.v1",arm=ARM,window=w,source=a.DEV,close_sha=a.CLOSE,stress_sha=a.STRESS if w=="freeze" else None,
               seeds=seeds,smoke=smoke,rounds=2 if smoke else 400,physical_fits=4*len(seeds),original_fits=0,fold=fold,
               code=r.dual.code_sha(__file__),recipe_sha=r.tree_config.semantic(st["cfg"]),columns=cols,priors=priors,
               val_sha=gc.digest_rows(z,a.K),scenarios=SCEN)
    dest=out/ARM/w
    if dest.exists():
        rec=verify(dest,proof)
        for f,e in rec["audit_env"].items():need(e==gc.env_record(f,{"cpu"},threads,"cpu"),"resume environment drift")
        return
    scenes={k:s.perturb(z,v) for k,v in SCEN.items()}
    packet=z[[c for c in r.META if c in z]].copy()
    for k,f in scenes.items():packet[k+"_hk"]=f.hk_odds.to_numpy()
    t0=time.monotonic();counter=0;total=proof["physical_fits"];envs={};audit=[]
    def progress(label):
        nonlocal counter
        counter+=1;dt=time.monotonic()-t0
        print(f"[{r.now()}] [{counter}/{total}] {w} · {label} | 预计剩余 {dt*(total-counter)/counter:.0f}s",flush=True)
    dest.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=dest.parent) as temp,ExitStack() as ctx:
        stage=Path(temp)/"stage";stage.mkdir()
        ctx.enter_context(r.threadpool_limits(limits=1,user_api="blas"));ctx.enter_context(r.threadpool_limits(limits=threads,user_api="openmp"))
        pred={k:np.empty((len(z),5),float) for k in SCEN}
        for i,mk in enumerate(HEADS):
            ix=z.mcat.isin(mk).to_numpy();n=int(ix.sum());block=pd.concat([v.loc[ix] for v in scenes.values()],ignore_index=True)
            mx=r.model_x(block,cols,ARM).reshape(len(SCEN),n,len(cols));mask=r.b4.geometry(block)[2]
            changed={k:[c for j,c in enumerate(cols) if not np.array_equal(mx[t,:,j],mx[0,:,j],equal_nan=True)] for t,k in enumerate(SCEN)}
            fallback=~np.isfinite(block[r.b4.MP].to_numpy(float)).all(1)
            margin=r.prior(r.THEORY,block,mask,{})
            mats=[]
            for fam in F:
                folder=stage/"-".join(mk)/fam;folder.mkdir(parents=True)
                models,hist=r.train_head(tr[i],cols,ARM,seeds,folder,smoke,threads,"cpu",progress,cut,only_family=fam,strict_prior=strict[i])
                e=gc.env_record(fam,{gc.actual_device(f,model,folder/r.MODEL_FILE[f].format(seed)) for seed,(f,model) in zip(seeds,models)},threads,"cpu")
                need(fam not in envs or envs[fam]==e,"head env mismatch");envs[fam]=e
                for seed,(f,model) in zip(seeds,models):
                    v=r.infer([(fam,model)],hist,block,ARM,cols,threads).reshape(len(SCEN),n,5)
                    ff=z.loc[ix,a.K].copy();ff[a.P]=v[0];ff.to_parquet(folder/f"seed_{seed}.parquet",index=False)
                    mats.append(v)
            mean=np.mean(np.stack(mats),axis=0)
            need(np.max(abs(mean-(np.mean(mats[:len(seeds)],axis=0)+np.mean(mats[len(seeds):],axis=0))*.5))<=1e-12,"family mean")
            for j,k in enumerate(SCEN):pred[k][ix]=mean[j]
            audit.append(dict(head="-".join(mk),latest_ready=tr[i]._ready.max().isoformat(),train_seasons=sorted(tr[i].season.unique()),
                changed_tree_columns=changed,theory_fallback={k:int(x.sum()) for k,x in zip(SCEN,np.split(fallback,len(SCEN)))},shared_theory_margin_sha=a.bh(margin)))
        for k,p in pred.items():
            a.legal(p,z.legal_mask)
            for j,c in enumerate(r.P):packet[k+"_"+c]=p[:,j]
        packet.to_parquet(stage/"predictions.parquet",index=False)
        mem=r.psutil.Process().memory_info();need(counter==total,"fit count")
        rec=dict(**proof,audit_env=envs,audit=audit,seconds=time.monotonic()-t0,peak_mib=getattr(mem,"peak_wset",mem.rss)/2**20,
                 files={f.relative_to(stage).as_posix():sha(f) for f in stage.rglob("*") if f.is_file()})
        r.write(stage/"smooth31.receipt.json",rec);stage.rename(dest)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("plan","fit"))
    for k in ("source","close","plan"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--out",type=Path);p.add_argument("--windows");p.add_argument("--threads",type=int,default=4);p.add_argument("--smoke",action="store_true")
    q=p.parse_args();source=q.source.resolve();close=q.close.resolve();path=q.plan.resolve();need(0<q.threads<=6,"bad thread budget")
    protected=(source,close.parent,BASE,r.MAIN)
    if q.action=="plan":
        need(not path.exists() and not any(path.is_relative_to(x.resolve()) for x in protected),"fresh plan");path.parent.mkdir(parents=True,exist_ok=True);r.write(path,plan(source,close,q.threads));return
    need(q.out is not None and not any(q.out.resolve().is_relative_to(x.resolve()) for x in protected),"protected output")
    doc=read(path);allowed=windows(source);need(list(doc)==allowed,"wrong calendar")
    ws=r.parse_subset(q.windows,allowed) if q.windows else allowed;seeds=[42] if q.smoke else SEEDS
    need(not q.smoke or len(ws)==1 and ws[0]!="freeze","smoke scope")
    init(source,close,q.threads)
    for i,w in enumerate(ws,1):run(source,doc,w,q.out.resolve(),seeds,q.smoke,q.threads);print(f"[{r.now()}] [{i}/{len(ws)}] {w} 完成",flush=True)


if __name__=="__main__":main()

