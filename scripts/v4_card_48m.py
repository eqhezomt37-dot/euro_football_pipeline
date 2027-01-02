"""V4.2 牌头窗长单变量：只训练严格T20牌，完整逐种子归档。"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import ExitStack
import numpy as np
import pandas as pd
from scripts import v4_clean_rebuild_6w as r, v4_sameenv_gc as gc, v4_sameenv_anchor as a
from scripts.v4_sameenv_jobs import windows

ARMS=("Card_36m","Card_48m")
SHARED="Card_shared"
SEEDS=list(a.SEEDS)
K=a.K; P=a.P; F=a.FAM
need=a.need; read=a.read; sha=a.sha
BASE=Path(__file__).resolve().parents[1]
DIGEST_COLS=tuple(["match_id","market_key","side","line","price_origin","unit","legal_mask"])


def folds(dev, win):
    # Freeze never reads stress here. The original maturity/decision window applies independently to each arm.
    cut= r.FREEZE if win=="freeze" else r.target_window(dev,win,None)[0]
    tr=[r.split_history(dev,cut,n,("card",)).sort_values(r.EXTRA_KEY,kind="stable").reset_index(drop=True) for n in (36,48)]
    for z in tr:
        r.check_extra_key(z)
        need(z.mcat.eq("card").all() and z._decision.lt(cut).all() and z._ready.le(cut).all()
             and not z.season.eq("2026-27").any(),"noncard/future/pressure fit")
    return cut,tr


def fold_sig(z,cut,cols):
    x=r.model_x(z,cols,"Slim39F");mask=r.b4.geometry(z)[2];y=np.searchsorted(r.U,z.unit.to_numpy())
    weights,hist=r.head_weights_hist(z,y,mask,"Slim39F",cut)
    need(weights is None and np.isin(z.unit,r.U).all(),"weight or target drift")
    # Include raw IEEE bytes (including missing values), exact key order, target, both family priors and prior metadata.
    return dict(rows=len(z),fixtures=int(z.match_id.nunique()),keys=gc.digest_rows(z,list(DIGEST_COLS)),
        x=a.bh(x),mask=a.bh(mask),y=a.bh(y),hist=__import__("hashlib").sha256(a.jb(hist)).hexdigest(),
        theory=a.bh(r.prior(r.THEORY,z,mask,hist)),empirical=a.bh(r.prior(r.EMPIRICAL,z,mask,hist)),
        latest_ready=z._ready.max().isoformat(),seasons=sorted(z.season.unique()))


def init(source,threads):
    r.worker(str(source),False,threads,"cpu")
    need(r.source_rows_sha(r.STATE["receipt"])==a.DEV and r.STATE["receipt"]["schema"]==r.STRICT,"wrong dev")


def census(dev,wins):
    cols=r.columns("Slim39F",dev.columns)
    need(len(cols)==39 and (("card",),36) in r.plan("Slim39F"),"card recipe changed")
    out={}
    for w in wins:
        cut,trs=folds(dev,w); signatures=[fold_sig(z,cut,cols) for z in trs]
        same=signatures[0]==signatures[1]
        # Nested history; equality of signed rows, feature matrix, labels, weights, priors, metadata is required.
        need(not same or trs[0].equals(trs[1]),"same hashes but non-identical training folds")
        out[w]=dict(cutoff=cut.isoformat(),arms=dict(zip(ARMS,signatures)),shared=same,
                    cells=[SHARED] if same else list(ARMS))
        print(f"{w}: {signatures[0]['rows']} / {signatures[1]['rows']} rows; shared={same}",flush=True)
    return out


def paths(seeds,fam):
    return {f"card_seed_{s}.parquet" for s in seeds}|{r.MODEL_FILE[fam].format(s) for s in seeds}|{f"head_{fam}.json"}


def verify(folder,expected):
    rec=read(folder/"card.receipt.json")
    need(all(rec.get(k)==v for k,v in expected.items()),"card receipt identity conflict")
    need(set(rec["files"])==paths(rec["seeds"],rec["family"]) and all(sha(folder/k)==v for k,v in rec["files"].items()),"bad card payload")
    return rec


def run(source,plan,win,out,seeds,smoke,threads):
    need(set(seeds)<=set(SEEDS) and len(set(seeds))==len(seeds),"unregistered seeds")
    state=r.STATE; dev=state["dev"]; cut,trs=folds(dev,win)
    cols=r.columns("Slim39F",dev.columns)
    sigs=[fold_sig(z,cut,cols) for z in trs]
    record=plan[win]
    need(record["shared"]==(sigs[0]==sigs[1]) and (not record["shared"] or trs[0].equals(trs[1])),
         "same-host matrix/label/prior equality invalid")
    # Across hosts, do not force identical floating reductions or NaN payload encodings.
    # Both arms still use the same local runtime and identical shared fold bytes.
    for arm, sig in zip(ARMS,sigs):
        need(all(record["arms"][arm][k]==sig[k] for k in ("rows","fixtures","keys","seasons","latest_ready")),
             "signed training opportunity drift")
    if win=="freeze":
        need(not smoke,"no stress smoke")
        sr=read(source/"stress/receipt.json")
        need(r.source_rows_sha(sr)==a.STRESS and sr["schema"]==r.STRICT,"wrong pressure asset")
        state["stress"],_=r.load_role(source,"stress",False)
    bound,valid=r.target_window(dev,win,state.get("stress"));need(bound==cut,"cutoff differs")
    z=valid.loc[valid.mcat.eq("card")].copy();z["window_id"],z["partition"]=win,"evaluation"
    need(not z.empty and all(not t.match_id.isin(valid.match_id).any() for t in trs),"train/val overlap")
    a.keycheck(z); total=len(record["cells"])*len(F)*len(seeds); count=0; t0=time.monotonic()
    def progress(s):
        nonlocal count
        count+=1; dt=time.monotonic()-t0
        print(f"[{r.now()}] [{count}/{total}] {win} · {s} | 预计剩余 {dt*(total-count)/count:.0f}s",flush=True)
    with ExitStack() as ctx:
        ctx.enter_context(r.threadpool_limits(limits=1,user_api="blas"));ctx.enter_context(r.threadpool_limits(limits=threads,user_api="openmp"))
        for cell in record["cells"]:
            idx=0 if cell in (ARMS[0],SHARED) else 1
            tr=trs[idx]
            for fam in F:
                folder=out/cell/win/fam
                ident=dict(schema="v42.card.v1",cell=cell,window=win,family=fam,seeds=seeds,cutoff=cut.isoformat(),source=a.DEV,
                           stress_sha=a.STRESS if win=="freeze" else None,recipe_sha=r.tree_config.semantic(state["cfg"]),
                           code=r.dual.code_sha(__file__),fold=sigs[idx],shared=record["shared"],smoke=smoke,
                           rows=len(tr),eval_rows=len(z),physical_fits=len(seeds),gc_fits=0,rounds=2 if smoke else state["cfg"]["models"][fam]["n_estimators"])
                if folder.exists():
                    rr=verify(folder,ident);need(rr["audit_env"]==gc.env_record(fam,{"cpu"},threads,"cpu"),"resume env drift")
                    for s in seeds:progress("复用 "+fam+str(s))
                    continue
                folder.parent.mkdir(parents=True,exist_ok=True)
                with TemporaryDirectory(dir=folder.parent) as td:
                    stage=Path(td)/"stage";stage.mkdir()
                    start=time.monotonic()
                    models,hist=r.train_head(tr,cols,"Slim39F",seeds,stage,smoke,threads,"cpu",progress,cut,only_family=fam)
                    devices=set()
                    for s,(f,model) in zip(seeds,models):
                        devices.add(gc.actual_device(f,model,stage/r.MODEL_FILE[f].format(s)))
                        pp=r.infer([(f,model)],hist,z,"Slim39F",cols,threads)
                        a.legal(pp,z.legal_mask); ff=z[K].copy();ff[P]=pp
                        ff.to_parquet(stage/f"card_seed_{s}.parquet",index=False)
                    env=gc.env_record(fam,devices,threads,"cpu");mem=r.psutil.Process().memory_info()
                    rec=dict(**ident,audit_env=env,seconds=time.monotonic()-start,rss_mib=mem.rss/2**20,
                             peak_mib=getattr(mem,"peak_wset",mem.rss)/2**20,
                             files={p.name:sha(p) for p in stage.iterdir()})
                    r.write(stage/"card.receipt.json",rec);stage.rename(folder)
    need(count==total,"fit count")


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("census","fit"))
    p.add_argument("--source",required=True,type=Path);p.add_argument("--plan",required=True,type=Path)
    p.add_argument("--windows",default="all31,freeze");p.add_argument("--out",type=Path)
    p.add_argument("--seeds",default=SEEDS,type=r.parse_seeds);p.add_argument("--threads",default=4,type=int)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args(argv);source=args.source.resolve();plan=args.plan.resolve()
    need(args.threads>0 and args.threads<=6,"illegal thread budget")
    protected=(source,BASE,r.MAIN)
    if args.action=="census":need(not any(plan.is_relative_to(x.resolve()) for x in protected),"protected plan")
    wins=r.parse_windows(args.windows,source)
    init(source,args.threads)
    if args.action=="census":
        need(wins==windows(source),"must census 29 registered cells")
        doc=census(r.STATE["dev"],wins);need(not plan.exists(),"fresh census")
        plan.parent.mkdir(parents=True,exist_ok=True);r.write(plan,doc);return
    need(args.out is not None and not any(args.out.resolve().is_relative_to(x.resolve()) for x in protected),"protected out")
    need(not args.smoke or len(wins)==len(args.seeds)==1 and wins[0]!="freeze","smoke scope")
    doc=read(plan);need(list(doc)==windows(source),"wrong full census calendar")
    for j,w in enumerate(wins,1):
        t=time.monotonic();run(source,doc,w,args.out.resolve(),args.seeds,args.smoke,args.threads)
        print(f"[{r.now()}] [{j}/{len(wins)}] {w} 完成 | {time.monotonic()-t:.0f}s",flush=True)


if __name__=="__main__":main()

