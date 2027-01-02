"""Card 48m Close only; immutable T20 card and GC anchor, fixed strict empirical prior."""
from __future__ import annotations
import argparse,time,json,hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import ExitStack
import numpy as np
import pandas as pd
from scripts import v4_card_48m as c,v4_card_48m_score as score,v4_clean_rebuild_6w as r,v4_sameenv_anchor as a,v4_sameenv_gc as gc
from scripts import v4_build_card_close_train as b
from scripts.v4_sameenv_score import packet
from scripts.v4_sameenv_jobs import windows

BASE="Card_48m_T20";CLOSE="Card_48m_AllClose";ARMS=(BASE,CLOSE)
F=c.F;SEEDS=c.SEEDS;need=a.need;sha=a.sha;read=a.read
CHALLENGER="Slim39F_AllCorner_AllClose"
ROOT=Path(__file__).resolve().parents[1]

def env_sig(e):return {k:v for k,v in e.items() if k!="host"}

def verify_base(folder,plan,w,f):
    p=plan[w];cell=c.SHARED if p["shared"] else c.ARMS[1];path=folder/cell/w/f
    rec=c.verify(path,dict(schema="v42.card.v1",cell=cell,window=w,family=f,seeds=list(SEEDS),cutoff=p["cutoff"],
        source=a.DEV,stress_sha=a.STRESS if w=="freeze" else None,shared=p["shared"],smoke=False,physical_fits=5,gc_fits=0,rounds=400))
    sig=p["arms"][c.ARMS[1]]
    need(all(rec["fold"][k]==sig[k] for k in ("rows","fixtures","keys","seasons","latest_ready"))
         and rec["fold"]["latest_ready"]<=p["cutoff"] and "2026-27" not in rec["fold"]["seasons"]
         and rec["audit_env"]["actual_device"]=="cpu" and rec["audit_env"]["threads"]==4,"invalid frozen Card48m")
    return path,rec,sha(path/"card.receipt.json")

def inspect_base(root,card,old_plan,gcroot):
    plan=read(old_plan);wins=windows(root);need(list(plan)==wins,"wrong control census")
    envs={};out={}
    for w in wins:
        rr={}
        for f in F:
            folder,rec,digest=verify_base(card,plan,w,f)
            sig=env_sig(rec["audit_env"])
            need(f not in envs or envs[f]==sig,"control card runtime differs across windows")
            envs[f]=sig
            rr[f]=dict(receipt= digest,seconds=rec["seconds"],rows=rec["rows"],eval_rows=rec["eval_rows"],cell=rec["cell"],env=sig,fold=rec["fold"])
        pair=gcroot/"pairs"/a.ALL/w
        pr=read(pair/"pair.receipt.json")
        need(pr["schema"]=="sameenv.gc-pair.v1" and pr["arm"]==a.ALL and pr["window"]==w and pr["seeds"]==list(SEEDS) and not pr["smoke"]
             and sha(pair/"predictions.parquet")==pr["files"]["predictions.parquet"],"frozen GC pair invalid")
        g={}
        for f in F:
            gp=gcroot/"cells"/a.ALL/w/f/"gc.receipt.json";g0=read(gp)
            need(sha(gp)==pr["gc_receipt_sha"][a.ALL][f] and g0["audit_env"]["actual_device"]=="cpu" and g0["seeds"]==list(SEEDS)
                 and not g0["card_fits"] and g0["full_fit"],"frozen GC receipt mismatch")
            g[f]=dict(receipt=sha(gp),env=g0["audit_env"])
        out[w]=dict(card=rr,gc=g,gc_pair=sha(pair/"pair.receipt.json"))
    return dict(anchor_sha=sha(old_plan),card_env=envs,windows=out,baseline_fits=0,gc_fits=0)

def init(source,close,threads,smoke=False):
    c.init(source,threads);dev=r.STATE["dev"];z,rec=b.load_asset(close,dev,source,r.STATE["receipt"],smoke and close.name=="card_close_smoke.parquet")
    r.STATE.update(card_close=z,card_close_receipt=rec,card_close_sha=sha(close))
    cols=r.columns("Slim39F",dev.columns)
    need(cols==r.columns(CHALLENGER,dev.columns) and len(cols)==39 and r.prior_recipe("Slim39F")==r.prior_recipe(CHALLENGER)
        and not r.V4_REBUILD_6W[CHALLENGER].get("train_weight") and not r.V4_REBUILD_6W["Slim39F"].get("train_weight"),"recipe drift")

def folds(win):
    dev=r.STATE["dev"];close=r.STATE["card_close"];cut,tr=c.folds(dev,win);strict=tr[1].copy()
    ext=r.split_history(close,cut,48,("card",)).sort_values(r.EXTRA_KEY,kind="stable").reset_index(drop=True)
    if r.STATE["card_close_receipt"]["smoke"]:
        # Real chronological sampled fixture replay; untouched remainder stays T20. Never publishes a formal fold.
        ids=r.STATE["card_close_receipt"]["smoke_ids"]
        ext=pd.concat([strict.loc[~strict.match_id.isin(ids)],ext],ignore_index=True).sort_values(r.EXTRA_KEY,kind="stable").reset_index(drop=True)
    need(not ext.empty and set(ext)==set(strict) and ext.dtypes.equals(strict.dtypes),"close training schema")
    r.check_extra_key(ext);need(ext._ready.le(cut).all() and ext._decision.lt(cut).all()
         and ext.season.isin(r.DEV_SEASONS).all() and ext.mcat.eq("card").all(),"training time scope")
    return cut,strict,ext

def signatures(strict,close,cut):
    cols=r.columns("Slim39F",strict.columns)
    t=c.fold_sig(strict,cut,cols);x=r.model_x(close,cols,"Slim39F");mask=r.b4.geometry(close)[2];y=np.searchsorted(r.U,close.unit.to_numpy())
    h=r.fold_hist(strict,np.searchsorted(r.U,strict.unit.to_numpy()),r.b4.geometry(strict)[2],None,"Slim39F",cut)
    proof=dict(rows=len(close),fixtures=int(close.match_id.nunique()),keys=gc.digest_rows(close,list(c.DIGEST_COLS)),
       x=a.bh(x),mask=a.bh(mask),y=a.bh(y),hist=hashlib.sha256(a.jb(h)).hexdigest(),
       theory=a.bh(r.prior(r.THEORY,close,mask,h)),empirical=a.bh(r.prior(r.EMPIRICAL,close,mask,h)),
       latest_ready=close._ready.max().isoformat(),seasons=sorted(close.season.unique()))
    # Training matrix equality, exact keys, outcome, weights (unweighted), both priors and frozen hist hash.
    need(t["hist"]==proof["hist"],"empirical prior changed")
    equal=t==proof
    if equal:
        need(np.array_equal(r.model_x(strict,cols,"Slim39F"),x,equal_nan=True) and strict[list(c.DIGEST_COLS)].equals(close[list(c.DIGEST_COLS)]),"false hash equality")
    return t,proof,equal

def census(source,close,anchors,winlist,smoke=False):
    out={};start=time.monotonic()
    for i,w in enumerate(winlist,1):
        cut,s,z=folds(w);t,p,eq=signatures(s,z,cut)
        if not smoke:
            for f in F:
                b0=anchors["windows"][w]["card"][f]["fold"]
                # Across hosts digests of some derived floats can differ at 1ulp; exact within-host dedup above.
                need(all(t[k]==b0[k] for k in ("rows","fixtures","keys","seasons","latest_ready")),"anchored T20 fold changed")
        out[w]=dict(cutoff=cut.isoformat(),strict=t,close=p,shared=eq,
                   cells=[] if eq else [CLOSE],baseline=anchors["windows"][w],close_sha=sha(close),
                   row_cost=p["rows"],smoke=smoke)
        sec=time.monotonic()-start;print(f"[{r.now()}] [{i}/{len(winlist)}] {w} · {t['rows']}/{p['rows']} rows shared={eq} | 预计剩余 {sec*(len(winlist)-i)/i:.0f}s",flush=True)
    return out

def verify_close(folder,expected):
    rec=read(folder/"card.receipt.json")
    need(all(rec.get(k)==v for k,v in expected.items()),"close identity conflict")
    need(set(rec["files"])==c.paths(rec["seeds"],rec["family"]) and all(sha(folder/k)==v for k,v in rec["files"].items()),"close payload invalid")
    return rec

def run(source,doc,win,out,seeds,smoke,threads):
    record=doc[win];need(record["smoke"] is smoke and record["close_sha"]==r.STATE["card_close_sha"],"wrong asset/plan role")
    cut,s,tr=folds(win);t,p,eq=signatures(s,tr,cut)
    need(eq==record["shared"] and record["cutoff"]==cut.isoformat() and all(record[k][q]==v[q] for k,v in (("strict",t),("close",p)) for q in ("keys","rows","fixtures","seasons","latest_ready")),"remote training matrix identity drift")
    if eq:return
    if not smoke:
        for f in F:
            env=gc.env_record(f,{"cpu"},threads,"cpu");need(env_sig(env)==record["baseline"]["card"][f]["env"],f+" Kaggle environment mismatch before fit")
    dev=r.STATE["dev"]
    if win=="freeze":
        need(not smoke,"pressure smoke forbidden")
        sr=read(source/"stress/receipt.json");need(r.source_rows_sha(sr)==a.STRESS and sr["schema"]==r.STRICT,"wrong freeze")
        r.STATE["stress"],_=r.load_role(source,"stress",False)
    bound,valid=r.target_window(dev,win,r.STATE.get("stress"));need(bound==cut,"cutoff differs")
    z=valid[valid.mcat.eq("card")].copy();z["window_id"],z["partition"]=win,"evaluation"
    a.keycheck(z);need(not tr.match_id.isin(valid.match_id).any() and not s.match_id.isin(valid.match_id).any(),"train/eval overlap")
    cols=r.columns("Slim39F",dev.columns);count=0;total=len(F)*len(seeds);start=time.monotonic()
    def progress(s):
        nonlocal count
        count+=1;dt=time.monotonic()-start;print(f"[{r.now()}] [{count}/{total}] {win} · {s} | 预计剩余 {dt*(total-count)/count:.0f}s",flush=True)
    with ExitStack() as ctx:
        ctx.enter_context(r.threadpool_limits(limits=1,user_api="blas"));ctx.enter_context(r.threadpool_limits(limits=threads,user_api="openmp"))
        for f in F:
            folder=out/CLOSE/win/f
            ident=dict(schema="v42.card-close.v1",cell=CLOSE,window=win,family=f,seeds=list(seeds),cutoff=cut.isoformat(),
                source=a.DEV,stress_sha=a.STRESS if win=="freeze" else None,recipe_sha=r.tree_config.semantic(r.STATE["cfg"]),
                code=r.dual.code_sha(__file__),close_sha=record["close_sha"],fold=p,strict_fold=t,shared=False,smoke=smoke,rows=len(tr),
                eval_rows=len(z),physical_fits=len(seeds),gc_fits=0,control_fits=0,rounds=2 if smoke else r.STATE["cfg"]["models"][f]["n_estimators"])
            if folder.exists():
                old=verify_close(folder,ident);need(old["audit_env"]==gc.env_record(f,{"cpu"},threads,"cpu"),"resume env differs")
                for sd in seeds:progress(f"复用 {f} {sd}")
                continue
            folder.parent.mkdir(parents=True,exist_ok=True)
            with TemporaryDirectory(dir=folder.parent) as td:
                stage=Path(td)/"stage";stage.mkdir();begin=time.monotonic()
                # Same T20 strict empirical prior as the GC close study; only challenger training quote/feature/labels vary.
                models,hist=r.train_head(tr,cols,CHALLENGER,seeds,stage,smoke,threads,"cpu",progress,cut,only_family=f,strict_prior=s)
                need(hashlib.sha256(a.jb(hist)).hexdigest()==t["hist"],"strict prior drift")
                ds=set()
                for sd,(fam,model) in zip(seeds,models):
                    ds.add(gc.actual_device(fam,model,stage/r.MODEL_FILE[f].format(sd)))
                    pp=r.infer([(fam,model)],hist,z,CHALLENGER,cols,threads);a.legal(pp,z.legal_mask)
                    pred=z[a.K].copy();pred[a.P]=pp;pred.to_parquet(stage/f"card_seed_{sd}.parquet",index=False)
                env=gc.env_record(f,ds,threads,"cpu")
                if not smoke:need(env_sig(env)==record["baseline"]["card"][f]["env"],"actual env mismatch")
                rec=dict(**ident,audit_env=env,seconds=time.monotonic()-begin,files={p.name:sha(p) for p in stage.iterdir()})
                r.write(stage/"card.receipt.json",rec);stage.rename(folder)
    need(count==total,"physical fit count")

def loader(card,old_plan):
    def paired(cells,gcroot,plan,w,seeds,smoke):
        q=packet(gcroot/"pairs",a.ALL,w).reset_index(drop=True);pair=gcroot/"pairs"/a.ALL/w/"pair.receipt.json";record=plan[w];anchor=record["baseline"]
        need(sha(pair)==anchor["gc_pair"],"frozen GC pair changed")
        cardmask=q.mcat.eq("card");gq=q.loc[~cardmask];cq=q.loc[cardmask];gm=[]
        for f in F:
            rec,ms,hh=a.fold(gcroot/"cells"/a.ALL/w/f,a.ALL,w,f,a.SEEDS,False,gq)
            need(hh==anchor["gc"][f]["receipt"] and rec["audit_env"]["actual_device"]=="cpu","frozen GC identity");gm+=ms
        need(np.max(abs(np.mean(np.stack(gm),axis=0)-a.probs(gq)))<=1e-12,"GC sum changed")
        out=[];envs={};sigs={}
        for arm in ARMS:
            mats=[];ds={}
            for f in F:
                base,rec,digest=verify_base(card,old_plan,w,f)
                need(digest==anchor["card"][f]["receipt"],"card control changed")
                if arm==BASE or record["shared"]:path=base
                else:
                    path=cells/CLOSE/w/f
                    rr=verify_close(path,dict(schema="v42.card-close.v1",cell=CLOSE,window=w,family=f,seeds=list(seeds),cutoff=record["cutoff"],
                        source=a.DEV,stress_sha=a.STRESS if w=="freeze" else None,close_sha=record["close_sha"],smoke=smoke,eval_rows=len(cq),physical_fits=len(seeds),
                        gc_fits=0,control_fits=0,rounds=2 if smoke else 400))
                    need(all(rr["fold"][k]==record["close"][k] for k in ("keys","rows","fixtures","seasons","latest_ready")) and rr["strict_fold"]["hist"]==rr["fold"]["hist"] and rr["fold"]["latest_ready"]<=record["cutoff"],"close fold drift")
                    if not smoke:need(env_sig(rr["audit_env"])==env_sig(rec["audit_env"]),"card actual environment mismatch; HOLD")
                    need(rr["audit_env"]["actual_device"]=="cpu","unexpected close device")
                    ds[f]=sha(path/"card.receipt.json")
                envs[f]=rec["audit_env"];mats.append([a.align(cq,pd.read_parquet(path/f"card_seed_{sd}.parquet")) for sd in seeds])
                ds.setdefault(f,digest)
            pred=np.mean(np.stack(mats[0]+mats[1]),axis=0);a.legal(pred,cq.legal_mask)
            z=q.copy();z.loc[cardmask,a.P]=pred;z["hk_odds"]=z.base_hk;z["card_sd"]=np.nan
            if len(seeds)>1:
                ss=[]
                for x,y in zip(*mats):
                    p=a.probs(q).copy();p[cardmask.to_numpy()]=(x+y)*.5;f=r.gates.replay_frame(z,p);ss.append(f.loc[cardmask,"ev_unit"].to_numpy())
                z.loc[cardmask,"card_sd"]=np.std(np.stack(ss),axis=0,ddof=1)
            need(a.bh(a.probs(z.loc[~cardmask]))==a.bh(a.probs(gq)),"frozen GC changed")
            out.append(z);sigs[arm]=ds
        if record["shared"]:need(np.array_equal(a.probs(out[0]),a.probs(out[1])),"shared window changed")
        return out,dict(window=w,env=envs,shared=record["shared"],gc=anchor["gc"],card=sigs)
    return paired

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("census","fit","score","smoke"))
    for n in ("source","close","card","old-plan","gc","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--plan",type=Path);p.add_argument("--window");p.add_argument("--threads",type=int,default=4)
    x=p.parse_args(argv);smoke=x.action=="smoke";need(x.threads in (2,4),"CPU threads")
    need(not any(x.out.resolve().is_relative_to(v.resolve()) for v in (r.ROOT,r.MAIN,x.source,x.card,x.gc)),"protected output")
    old=read(x.old_plan)
    if x.action=="score":
        doc=read(x.plan);need(list(doc)==windows(x.source) and not any(w["smoke"] for w in doc.values()),"only formal score")
        score.evaluate(x.out/"cells",x.gc,doc,x.out/"score",list(doc),SEEDS,False,packet_loader=loader(x.card,old),arms=ARMS);return
    init(x.source,x.close,x.threads,smoke)
    if x.action=="fit":
        doc=read(x.plan);need(x.window in doc,"missing window");run(x.source,doc,x.window,x.out,SEEDS,False,x.threads);return
    if smoke:
        need(x.window is not None and x.window!="freeze","smoke active window")
        # Only this window anchor payload, no redundant 29-window hash read.
        w=x.window;env={};rr={}
        for f in F:
            path,rec,h=verify_base(x.card,old,w,f);rr[f]=dict(receipt=h,fold=rec["fold"],env=env_sig(rec["audit_env"]))
        pair=x.gc/"pairs"/a.ALL/w/"pair.receipt.json";gcproof={f:dict(receipt=sha(x.gc/"cells"/a.ALL/w/f/"gc.receipt.json")) for f in F}
        anchor=dict(windows={w:dict(card=rr,gc=gcproof,gc_pair=sha(pair))})
        doc=census(x.source,x.close,anchor,[w],True);need(not doc[w]["shared"],"smoke must have actual changed matrix")
        x.out.mkdir(parents=True,exist_ok=True);r.write(x.out/"smoke_plan.json",doc)
        run(x.source,doc,w,x.out/"cells",[42],True,x.threads)
        score.evaluate(x.out/"cells",x.gc,doc,x.out/"score",[w],[42],True,packet_loader=loader(x.card,old),arms=ARMS);return
    need(not x.out.exists(),"fresh census");anchors=inspect_base(x.source,x.card,x.old_plan,x.gc);doc=census(x.source,x.close,anchors,windows(x.source))
    x.out.mkdir(parents=True);r.write(x.out/"census.json",doc);r.write(x.out/"anchor.json",anchors)
    print("physical new fits:",sum(not z["shared"] for z in doc.values())*len(F)*len(SEEDS),flush=True)

if __name__=="__main__":main()
