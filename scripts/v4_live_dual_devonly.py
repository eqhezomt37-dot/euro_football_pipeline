"""新授权开发表的完整 D 双树五种子重算，独立新模型身份。"""
import os
THREADS=max(1,int(os.environ.get("V4_DUAL_THREADS","1")))
os.environ["OMP_NUM_THREADS"]=str(THREADS)
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
if __name__=="__main__":
    os.environ.setdefault("V4_RESEARCH_ROOT","D:/euro_football_pipeline")
import argparse
from contextlib import contextmanager
import hashlib
import json
import time
import tempfile
import subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from unittest.mock import patch
import numpy as np
import pandas as pd
import psutil
from scripts import v4_live_devonly_oof as c

a,s,cd=c.a,c.s,c.cd
b4=cd.b4
DEST=a.BASE/"dual_31w_devonly_v2"
MEMBERS=(("B04_B_5state_init_score","lightgbm"),("B04_C_hist_freq_prior_resid_xgb","xgboost"))
SEEDS=tuple(b4.b3.B1_SEEDS)
WINDOWS=c.WINDOWS
CODE_ROOT=c.CODE_ROOT
BASE="6de7e342f2c372baac259842fabe98f4b6eb6217"
META=list(dict.fromkeys(s.KEY+["season","kind","mcat","market","is_half","kickoff_utc","decision_at","label_available_at",
                              "hk_odds","unit","y_unb","league","team_played_min","pool_tag"]))
def code_sha(p):return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def drop_negative_total_rows(df):
    """按 M3-D0 合同剔除非正总盘脏行（total/team_total 且 line <= 0），不触碰让球/让牌盘（含 ah 0.0 平手盘）。"""
    bad=df["kind"].isin(("total","team_total"))&df["line"].le(0)
    dropped=int(bad.sum())
    return (df.loc[~bad].copy() if dropped else df),dropped

def identity():
    return dict(version="dual_devonly_v2",dev_sha=c.DEV_SHA,config_sha=cd.CFG_SHA,windows=list(WINDOWS),
        seeds=list(SEEDS),members=[list(x) for x in MEMBERS],history_months=36,exposure_rows=0,
        drop_negative_total_lines=True,
        source_sha={Path(p).name:code_sha(p) for p in (Path(__file__),Path(b4.__file__),Path(c.__file__),
                        Path(b4.b3.__file__),Path(b4.base.__file__))})

def read_card_v2():
    """上一工作包正在生成的C不改签。核验原git源文件与全部归档（允许Windows换行字节）。"""
    r=json.loads((c.DEST/"summary.json").read_bytes());v=r["contract"]
    a.check(v["version"]=="devonly_v2" and v["dev_sha"]==c.DEV_SHA and v["config_sha"]==cd.CFG_SHA
        and v["windows"]==list(WINDOWS) and v["stress_rows"]==0 and v["xgb_reg"]==c.rt.XGB_REG
        and set(r["partitions"])==set(WINDOWS),"新C归档身份不符")
    files={p.name:str(p.relative_to(CODE_ROOT)).replace("\\","/") for p in [Path(c.__file__),Path(c.rt.__file__),Path(cd.__file__),Path(b4.__file__)]}
    a.check(set(v["trainer_sha"])==set(files),"C源码清单不符")
    for name,file in files.items():
        raw=subprocess.check_output(["git","-c","safe.directory="+CODE_ROOT.as_posix(),"show",BASE+":"+file])
        lf=raw.replace(b"\r\n",b"\n")
        a.check(v["trainer_sha"][name] in {hashlib.sha256(x).hexdigest() for x in (raw,lf,lf.replace(b"\n",b"\r\n"))},"C源码版本变化")
    parts=[]
    for w,d in r["partitions"].items():
        folder=c.DEST/w;rec=a.signed(folder/"receipt.json",d);p=folder/"predictions.parquet"
        a.check(rec["contract"]==v and rec["window"]==w and rec["illegal_mass"]==0 and a.sha(p)==rec["prediction_sha256"],"C分片验签失败")
        f=pd.read_parquet(p);a.check(f.window_id.eq(w).all() and len(f)==rec["rows"],"C分片窗口或行数变化");parts.append(f)
    return pd.concat(parts,ignore_index=True)

@contextmanager
def tree_threads(n):
    """运行期无侵入放开 LightGBM/XGBoost 线程数，不修改冻结的 b4 训练脚本。"""
    n=max(1,int(n))
    if n<=1:
        yield;return
    import lightgbm as lgb
    import xgboost as xgb
    real_lgb,real_xgb,real_dm=lgb.train,xgb.train,xgb.DMatrix
    def lgb_train(params,*args,**kw):
        p=dict(params);p["num_threads"]=n;return real_lgb(p,*args,**kw)
    def xgb_train(params,*args,**kw):
        p=dict(params);p["nthread"]=n;return real_xgb(p,*args,**kw)
    def xgb_dmatrix(*args,**kw):
        kw=dict(kw);kw["nthread"]=n;return real_dm(*args,**kw)
    with patch.object(lgb,"train",side_effect=lgb_train),patch.object(xgb,"train",side_effect=xgb_train),patch.object(xgb,"DMatrix",side_effect=xgb_dmatrix):
        yield

def prepare(tr,va,cols,cfg,seeds,threads=None,window_label=""):
    # 原权威 Batch-4 实现：每族独立同折矩阵缓存，先验按当前训练折。
    t=THREADS if threads is None else max(1,int(threads))
    train=b4.enrich(b4.contract_quotes(tr),"B04_B_5state_init_score")
    valid=b4.enrich(b4.contract_quotes(va),"B04_B_5state_init_score")
    mask=b4.geometry(valid)[2];probs=[];fits=0
    with tree_threads(t):
        for exp,family in MEMBERS:
            f0=time.monotonic()
            cache={};ev=b4._make_eval_ctx(valid,cols)
            predictions={}
            for seed in seeds:
                fn,n=b4.fit_seed(tr,exp,cols,cfg,seed,family,"cpu",train,_train_cache=cache)
                prediction=fn(valid,_ctx=ev)
                c.rt.aa.check_probs(prediction,(mask[:,None]&(1<<np.arange(5)))!=0,valid.unit.to_numpy())
                predictions[seed]=prediction;fits+=n
            scores=b4.b3.score_frame(predictions,seeds,"5STATE",valid.index)
            probs.append(scores[a.P5].to_numpy())
            if window_label:
                print(f"[{time.strftime('%H:%M:%S')}] {window_label} | {family} {len(seeds)}/{len(seeds)} 完成 ({time.monotonic()-f0:.1f}s)",flush=True)
    a.check(fits==len(seeds)*2,"双树拟合物理数量变化")
    return probs,mask,fits

def validate_members(probs,mask,unit):
    legal=(mask[:,None]&(1<<np.arange(5)))!=0
    both=.5*(probs[0]+probs[1])
    c.rt.aa.check_probs(both,legal,unit)
    a.check(not both[~legal].any(),"非法概率非零")
    return both

def verified(w,folder):
    x=json.loads((folder/"receipt.json").read_bytes())
    a.check(x["identity"]==identity() and x["window"]==w and x["illegal_mass"]==0 and x["physical_fits"]==10
          and a.sha(folder/"predictions.parquet")==x["prediction_sha256"],"新D分片签名不符")
    return x

def run_window(w,smoke=False):
    start=time.monotonic();directory=DEST/"smoke_seed42" if smoke else DEST
    folder=directory/w
    if not smoke and folder.exists():return verified(w,folder)
    a.check(not folder.exists(),"单种子Smoke已存在，不重复")
    f,plan,cols,cfg,_,_=c.load();ti,vi=plan[w];tr,va=f.loc[ti].copy(),f.loc[vi].copy()
    tr,dropped_tr=drop_negative_total_rows(tr);va,dropped_va=drop_negative_total_rows(va)
    cut=min(pd.Timestamp(w[-7:]+"-01",tz="UTC"),va._decision.min())
    a.check(tr._ready.lt(cut).all() and tr._decision.lt(cut).all() and not set(tr.match_id)&set(va.match_id)
        and va.season.eq(w[:7]).all() and va.kickoff_utc.dt.strftime("%Y-%m").eq(w[-7:]).all(),"训练窗口/成熟边界")
    seeds=(42,) if smoke else SEEDS
    probs,mask,n=prepare(tr,va,cols,cfg,seeds,window_label=w);both=validate_members(probs,mask,va.unit.to_numpy())
    out=va[META].copy();out["window_id"]=w;out["legal_mask"]=mask
    for suffix,p in zip(("lgbm","xgb"),probs):
        out["ev_unit_"+suffix]=p@a.UNIT;out[[k+"_"+suffix for k in a.P5]]=p
    out["ev_unit"]=.5*(out.ev_unit_lgbm+out.ev_unit_xgb);out[a.P5]=both
    a.check(np.allclose(out.ev_unit,both@a.UNIT,atol=2e-15,rtol=0),"双树期望投影不符")
    q=out.loc[out.mcat.eq("card")].copy()
    # 同源相同月份C若已出现，仅核对强键/报价/标签，绝不拿旧母池填新缺口。
    p=c.DEST/w/"predictions.parquet"
    if p.is_file():
        rec=json.loads((p.parent/"receipt.json").read_bytes());a.check(a.sha(p)==rec["prediction_sha256"],"同源C分片损坏")
        proof=c.agreement(q,pd.read_parquet(p));a.check(proof["exact"],"新D和新C仍不是同一母池")
    else:proof={"exact":None,"reason":"C分片尚未完成；full31联合再核"}
    rec=dict(identity=identity(),window=w,seeds=list(seeds),threads=THREADS,diagnostic_only=smoke,physical_fits=n,rows=len(out),train_rows=len(tr),
        dropped_negative_total_train=dropped_tr,dropped_negative_total_valid=dropped_va,
        cutoff=cut.isoformat(),max_ready=tr._ready.max().isoformat(),illegal_mass=0.,card_comparison=proof,
        seconds=time.monotonic()-start,peak_worker_mib=cd.t.strict_peak_mib(psutil.Process()))
    directory.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory,prefix=".dual-") as temp:
        stage=Path(temp)/"ready";stage.mkdir();out.to_parquet(stage/"predictions.parquet",index=False)
        rec["prediction_sha256"]=a.sha(stage/"predictions.parquet");(stage/"receipt.json").write_text(json.dumps(rec,ensure_ascii=False,indent=2),"utf-8");stage.rename(folder)
    return rec

def get_full():
    r=json.loads((DEST/"summary.json").read_bytes());a.check(r["identity"]==identity() and set(r["partitions"])==set(WINDOWS),"新D未完成31窗")
    fs=[]
    for w,d in r["partitions"].items():
        folder=DEST/w;a.check(a.sha(folder/"receipt.json")==d,"新D分片回执变化");proof=verified(w,folder)
        f=pd.read_parquet(folder/"predictions.parquet");a.check(len(f)==proof["rows"] and f.window_id.eq(w).all(),"新D分片不完整");fs.append(f)
    x=s.prepare(pd.concat(fs,ignore_index=True));x[a.D]=.5*(x.ev_unit_lgbm+x.ev_unit_xgb)
    a.check(x.decision_at.lt(c.t.h.CUTOFF).all() and x.label_available_at.lt(c.t.h.CUTOFF).all() and set(x.season)==set(s.DEV),"新D读到跨季行");return x

def main():
    global THREADS
    q=argparse.ArgumentParser(__doc__);q.add_argument("--mode",choices=["smoke","full31"],required=True);q.add_argument("--workers",type=int,choices=range(1,7),default=1);q.add_argument("--threads",type=int,choices=range(1,9),default=THREADS);args=q.parse_args()
    THREADS=args.threads;os.environ["V4_DUAL_THREADS"]=str(THREADS);os.environ["OMP_NUM_THREADS"]=str(THREADS)
    windows=WINDOWS[:1] if args.mode=="smoke" else WINDOWS;start=time.monotonic();records={}
    def done(v):
        records[v["window"]]=v;n=len(records)
        print(f"[{time.strftime('%H:%M:%S')}] [{n}/{len(windows)}] {v['window']} | 本步 {v['seconds']:.1f}s | 预计剩余 {(time.monotonic()-start)*(len(windows)-n)/n:.0f}s",flush=True)
    print(f"[{time.strftime('%H:%M:%S')}] 启动新双树 {args.mode} | 共 {len(windows)} 窗 | workers={args.workers} threads={THREADS}",flush=True)
    if args.workers==1 or args.mode=="smoke":
        for w in windows:done(run_window(w,args.mode=="smoke"))
    else:
        ex=ProcessPoolExecutor(max_workers=args.workers)
        try:
            jobs=[]
            for i,w in enumerate(windows):
                if i and i<args.workers:time.sleep(1)
                jobs.append(ex.submit(run_window,w))
            for f in as_completed(jobs):done(f.result())
        except Exception:
            ex.shutdown(wait=False,cancel_futures=True)
            raise
        else:
            ex.shutdown(wait=True)
    if args.mode=="full31":
        from scripts.v4_live_policy_tighten import write_json
        p=DEST/"summary.json";r=dict(identity=identity(),threads=THREADS,partitions={w:a.sha(DEST/w/"receipt.json") for w in WINDOWS},
             rows=sum(x["rows"] for x in records.values()),
             dropped_negative_total_valid_total=sum(int(x.get("dropped_negative_total_valid",0)) for x in records.values()),
             physical_fits_total=sum(x["physical_fits"] for x in records.values()),illegal_mass=0.)
        if p.exists():a.check(json.loads(p.read_bytes())==r,"新D已存在不同汇总")
        else:write_json(p,r,exclusive=True)
if __name__=="__main__":main()
