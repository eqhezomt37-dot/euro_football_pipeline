"""Same-source, signed, six-window Live comparison. Does not load any legacy frozen predictions."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

os.environ.setdefault("V4_RESEARCH_ROOT","D:/euro_football_pipeline")
import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits
from scripts.v4_true_t20_rebuild import OUT,ROOT,features,need,sha,write
from scripts.v4_t20_quote_source import COHORT
from scripts import v4_live_dual_devonly as d
from scripts import v4_push65_goal_corner as access
from scripts.v34_phase1a_train import WINDOWS as SIX

rt=d.c.rt
DROP=("live_form_chg_dir","live_form_att_dir","live_form_def_dir")
SEEDS=(42,2024,7,100,2025)
ROLES=("full54","drop3")
STATE=None
DEST=OUT/"six"
def acquire(role):
    need(role in ROLES,"missing arm")
    r=json.loads((OUT/"dev"/"receipt.json").read_bytes())
    need(r.get("schema")=="v4_t20_replay_v2" and r["role"]=="dev" and r["probe"] is False and
         r["wrong_1900_lock_count"]==0 and r["market_count"]==20 and r["features"]==features(),"source is not full unexposed final generation")
    cols=features()
    if role=="drop3":cols=[c for c in cols if c not in DROP]
    need(len(cols)==(54 if role=="full54" else 51) and set(DROP)<=set(features()),"feature contract changed")
    need(sha(OUT/"dev"/"rows.parquet")==r["files"]["rows.parquet"] and tuple(d.SEEDS)==SEEDS,"wrong source/config")
    need(all(sha(ROOT/k)==v for k,v in r["code_sha256"].items()),"builder code changed since generation")
    cfg=d.b4.base.load_config(ROOT/"configs/research_base_v1.yaml")
    need(d.b4.base.semantic(cfg)==rt.cd.CFG_SHA,"frozen config changed")
    return dict(schema="t20_six_v1",arm=role,source=r["files"]["rows.parquet"],dev_receipt=sha(OUT/"dev"/"receipt.json"),
                columns=cols,config=rt.cd.CFG_SHA,seeds=list(SEEDS),card_seed=42,windows=list(SIX),
                code={Path(m.__file__).name:d.code_sha(m.__file__) for m in (d,d.c,rt,rt.cd,d.b4,d.b4.base,d.b4.b3,access)}
                |{"v4_true_t20_six.py":d.code_sha(__file__)},
                libraries={k:version(k) for k in ("numpy","pandas","lightgbm","xgboost","scipy","scikit-learn","pyarrow")}),cfg
def worker(role,threads):
    global STATE
    identity,cfg=acquire(role)
    f=pd.read_parquet(OUT/"dev"/"rows.parquet")
    d.c.valid_source(f);f=d.b4.base.prepare(f,"big5_live",cfg,allow_m008_floor_proxy=True)
    need(set(f.season)==set(COHORT),"missing warmup or exposed season")
    plan={w:(tr,va) for w,tr,va in d.b4.base.windows(f,cfg,0)}
    need(list(plan)==list(d.WINDOWS) and set(SIX)<=set(plan),"not 31 planned Dev windows")
    STATE=f,cfg,plan,identity,threads
def one(win,mode):
    f,cfg,plan,ident,threads=STATE
    ti,vi=plan[win];train,valid=f.loc[ti],f.loc[vi];role=ident["arm"]
    boundary=access.causal(train,valid,win)
    diag=dict(window=win,arm=role,cutoff=boundary.isoformat(),max_train_ready=train._ready.max().isoformat(),
              train_rows=len(train),valid_rows=len(valid),train_xi=int(train.loc[train.confirmed_xi_at_cutoff,"match_id"].nunique()),
              valid_xi=int(valid.loc[valid.confirmed_xi_at_cutoff,"match_id"].nunique()),
              train_unique={k:int(train[k].nunique(dropna=False)) for k in DROP},
              valid_unique={k:int(valid[k].nunique(dropna=False)) for k in DROP})
    diag["meaningful"]=diag["train_xi"]>0 and diag["valid_xi"]>0 and any(v>1 for v in diag["train_unique"].values()) and any(v>1 for v in diag["valid_unique"].values())
    if mode=="preflight":return diag
    begin=time.monotonic()
    if role=="drop3":train=train.drop(columns=list(DROP));valid=valid.drop(columns=list(DROP))
    tr,_=d.drop_negative_total_rows(train);va,_=d.drop_negative_total_rows(valid)
    tc,vc=(s.loc[s.mcat.eq("card")].copy() for s in (train,valid))
    rt.cd.fit_boundary(tc,vc,win)
    cols=ident["columns"]
    with ExitStack() as stack:
        stack.enter_context(threadpool_limits(limits=1,user_api="blas"));stack.enter_context(threadpool_limits(limits=threads,user_api="openmp"))
        probs,mask,n=d.prepare(tr,va,cols,cfg,SEEDS,threads=threads,window_label=win)
        full=d.validate_members(probs,mask,va.unit.to_numpy())
        enrich=lambda x:d.b4.enrich(d.b4.contract_quotes(x),"B04_B_5state_init_score")
        tc,vc=enrich(tc),enrich(vc)
        with d.tree_threads(threads):
            prior,lin=rt.cd.smooth(tc,vc,cols)
            pred,folds=rt.predict_pair(tc,vc,cols,cfg,prior,(rt.XGB,))
    need(n==10 and lin["physical_head_fits"]==1 and len(folds)==2 and
         all(pd.Timestamp(v["max_ready"])<pd.Timestamp(v["first_held"]) for v in folds),"invalid card/dual fits")
    card=va.mcat.eq("card").to_numpy()
    need(va.index[card].equals(vc.index),"card rows misaligned")
    full[card]=pred[rt.XGB]
    rt.aa.check_probs(full,(mask[:,None]&(1<<np.arange(5)))!=0,va.unit.to_numpy())
    metadata=list(dict.fromkeys(d.META+["quote_time","quote_timing","bookmaker","source_bookmaker","quote_timestamp"]))
    q=va[metadata].assign(window_id=win,legal_mask=mask);q[d.a.P5]=full
    dest=DEST/role;dest.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest,prefix=".six-") as t:
        stage=Path(t)/"generation";stage.mkdir();q.to_parquet(stage/"oof.parquet",index=False)
        diag.update(identity=ident,physical_fits=14,illegal_mass=0,inner_card_folds=folds,
                    prediction_sha256=sha(stage/"oof.parquet"),seconds=round(time.monotonic()-begin,2),
                    peak_mib=round(getattr(psutil.Process().memory_info(),"peak_wset",psutil.Process().memory_info().rss)/1048576,1))
        write(stage/"receipt.json",diag);stage.rename(dest/win)
    return diag
def verified(directory,win,ident):
    r=json.loads((directory/win/"receipt.json").read_bytes())
    need(r["identity"]==ident and r["window"]==win and r["physical_fits"]==14 and r["illegal_mass"]==0 and
         sha(directory/win/"oof.parquet")==r["prediction_sha256"] and pd.Timestamp(r["max_train_ready"])<pd.Timestamp(r["cutoff"]),"bad resume/unsupported OOF")
    return r
def dispatch(role,wins,mode,workers,threads):
    results={};start=time.monotonic()
    if not wins:return results
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn"),initializer=worker,initargs=(role,threads)) as ex:
        jobs={ex.submit(one,w,mode):w for w in wins}
        for job in as_completed(jobs):
            r=job.result();results[r["window"]]=r;n=len(results)
            print(f"[{time.strftime('%H:%M:%S')}] [{n}/{len(wins)}] {role} {mode} {r['window']} ETA {(time.monotonic()-start)*(len(wins)-n)/n:.0f}s",flush=True)
    return results
def run(mode,role,workers,threads,budget,history_file=None,history_digest=None):
    need(workers==2 and threads==6 and workers*threads<=max(1,int((os.cpu_count() or 1)*.75)),"only the 2x6 CPU budget is approved")
    ident,_=acquire(role)
    out=DEST/role;out.mkdir(parents=True,exist_ok=True)
    checks=dispatch(role,SIX,"preflight",workers,threads)
    if not any(r["meaningful"] for r in checks.values()):
        write(out/"preflight.json",dict(status="BLOCKED_NO_IDENTIFIABLE_FORM_CONTRAST",windows=checks,physical_fits=0))
        if mode=="fit":raise ValueError("BLOCKED_NO_IDENTIFIABLE_FORM_CONTRAST: no time-proven varying formation data in paired train/valid windows")
        return
    write(out/"preflight.json",dict(status="READY",windows=checks,identity=ident,physical_fits=0))
    if mode=="preflight":return
    if role=="drop3":
        base_ident,_=acquire("full54")
        if history_file is None:
            for w in SIX:
                need((DEST/"full54"/w/"receipt.json").is_file(),"BLOCKED: no signed same-source 54F; will not spend 84 fits on an unpaired candidate")
                verified(DEST/"full54",w,base_ident)
        else:
            from scripts.v4_true_t20_eval import history
            hd,parts=history(history_file,history_digest,base_ident)
            for w in SIX:
                need(sha(hd/w/"receipt.json")==parts[w],"unsigned clean 54F anchor")
                verified(hd,w,base_ident)
    seen={w:verified(out,w,ident) for w in SIX if (out/w).exists()}
    missing=[w for w in SIX if w not in seen]
    need(budget==84 and len(missing)*14<=budget,"requires explicit per-arm 84 fits and signed clean anchor")
    # No previous mixed-price anchor is accepted; an operator may request the second 84 only separately.
    seen.update(dispatch(role,missing,"fit",workers,threads))
    write(out/"summary.json",dict(identity=ident,partitions={w:sha(out/w/"receipt.json") for w in SIX},
                                 fits_this_invocation=14*len(missing),fits_complete=sum(v["physical_fits"] for v in seen.values())))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--arm",choices=ROLES,required=True);p.add_argument("--mode",choices=("preflight","fit"),default="preflight")
    p.add_argument("--workers",type=int,default=2);p.add_argument("--threads",type=int,default=6);p.add_argument("--approved-arm-fits",type=int,default=0)
    p.add_argument("--clean-history-summary",type=Path);p.add_argument("--history-sha256")
    a=p.parse_args();run(a.mode,a.arm,a.workers,a.threads,a.approved_arm_fits,a.clean_history_summary,a.history_sha256)
