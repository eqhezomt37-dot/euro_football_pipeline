"""开发切片 v2 牌模型。独立来源独立分片；并非旧 OOF 的字节复原。"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
if __name__=="__main__":
    os.environ.setdefault("V4_RESEARCH_ROOT","D:/euro_football_pipeline")

import argparse
import json
import time
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits
from scripts import v4_cards_full_template as t
from scripts import v4_cards_resid_tree_31w as rt

s,a,cd=t.s,t.a,rt.cd
DEST=a.BASE/"resid_xgb_31w_devonly_v2"
PACK=t.OUT/"dev_only.parquet"
DEV_SHA="12a9c9f25ad33ea858d79a422749d9d540e0cd841fb06917f768d78c80ccaf3b"
CODE_ROOT=Path(__file__).resolve().parents[1]
WINDOWS=tuple(cd.c.WINDOWS)
PROB=[a.X+"_"+c for c in a.P5]
FIELDS=["season","kickoff_utc","decision_at","label_available_at","hk_odds","unit","legal_mask"]

def contract():
    return dict(version="devonly_v2",dev_sha=DEV_SHA,dual_sha=a.DUAL,config_sha=cd.CFG_SHA,
                trainer_sha={p.name:a.sha(p) for p in [Path(__file__),Path(rt.__file__),Path(cd.__file__),
                  Path(cd.b4.__file__)]},windows=list(WINDOWS),stress_rows=0,
                xgb_reg=rt.XGB_REG,seed=42,kind="new source; not the archived v1 OOF")

def valid_source(f):
    a.check(f.match_id.dtype==np.int64 and f.match_id.gt(0).all() and f.season.isin(t.TRAIN).all()
        and not f.duplicated(s.KEY).any(),"非法开发季/强键")
    for k in ("kickoff_utc","decision_at","_decision","_ready","quote_time","label_available_at"):
        f[k]=s.utc(f[k])
        a.check(f[k].notna().all() and f[k].lt(t.h.CUTOFF).all(),"未知或跨季截止："+k)
    a.check(f._decision.eq(f.kickoff_utc-pd.Timedelta(minutes=20)).all()
       and f.decision_at.eq(f._decision).all() and f.quote_time.le(f._decision).all()
       and s.utc(f.decision_as_of_utc).eq(f._decision).all() and s.utc(f.live_cutoff_utc).eq(f._decision).all()
       and f._ready.eq(f.label_available_at).all() and f._ready.ge(f.kickoff_utc+pd.Timedelta(minutes=150)).all()
       and f.unit.isin(a.UNIT).all(),"T-20 或成熟下界错误")
    a.check(f.price_origin.eq("observed").eq(f.is_star.eq(0)).all(),"报价来源错误")

def agreement(new, old):
    """只做诊断：原母池完整保留，绝不以交集训练/选单。"""
    x=new.set_index(s.KEY,verify_integrity=True);y=old.set_index(s.KEY,verify_integrity=True)
    shared=x.index.intersection(y.index)
    left=x.index.difference(y.index);right=y.index.difference(x.index)
    x,y=x.loc[shared],y.loc[shared]
    differences={}
    for c in FIELDS:
        p,q=x[c],y[c]
        if c in ("kickoff_utc","decision_at","label_available_at"):p,q=s.utc(p),s.utc(q)
        differences[c]=int(p.ne(q).sum())
    def origin(idx):return idx.to_frame(index=False).price_origin.value_counts().to_dict()
    exact=len(left)+len(right)+sum(differences.values())==0
    return dict(new_rows=len(new),old_rows=len(old),same_keys=len(shared),new_only=origin(left),old_only=origin(right),
                field_differences=differences,exact=exact)

@lru_cache(maxsize=1)
def load():
    # 同一已签名文件，只读开发源；该底表包含冷启动季供原36月窗口训练。
    a.check(a.sha(PACK)==DEV_SHA,"授权开发切片字节变了")
    f,rec=t.verified_dev(t.OUT);a.check(rec["dev_sha"]==DEV_SHA,"切片身份不符")
    valid_source(f)
    cfg=cd.b4.base.load_config(CODE_ROOT/"configs/research_base_v1.yaml")
    a.check(cd.b4.base.semantic(cfg)==cd.CFG_SHA,"冻结配方签名变化")
    cols=list(cfg["tracks"]["big5_live"]["full_features"])
    a.check(len(cols)==len(set(cols))==54,"特征顺序不符")
    f=cd.b4.base.prepare(f,"big5_live",cfg,allow_m008_floor_proxy=True)
    plan=cd.b4.base.windows(f,cfg,0)
    a.check(tuple(w for w,*_ in plan)==WINDOWS,"31窗定义改变")
    a.check(a.sha(s.CACHE)==a.DUAL,"旧双树签名改变")
    ref=s.prepare(pd.read_parquet(s.CACHE))
    old=ref.loc[ref.mcat.eq("card")].copy()
    new=f.loc[f.season.isin(s.DEV)&f.mcat.eq("card")].copy()
    new["legal_mask"]=cd.b4.geometry(new)[2]
    proof=agreement(new,old)
    return f,dict((w,(ti,vi)) for w,ti,vi in plan),cols,cfg,old,proof

def verify_window(w,folder):
    path=folder/"receipt.json"; rec=json.loads(path.read_bytes())
    a.check(rec["contract"]==contract() and rec["window"]==w and rec["illegal_mass"]==0
            and a.sha(folder/"predictions.parquet")==rec["prediction_sha256"],"旧分片不等于本版合同")
    return rec

def fit_window(w, dest=DEST):
    start=time.perf_counter()
    folder=dest/w
    if folder.exists():return verify_window(w,folder)
    f,plan,cols,cfg,old,_=load();ti,vi=plan[w]
    tr,va=(f.loc[idx].loc[lambda x:x.mcat.eq("card")].copy() for idx in (ti,vi))
    cut=cd.fit_boundary(tr,va,w)
    a.check(tr._decision.lt(cut).all() and tr._ready.lt(cut).all(),"外层未来信息")
    def enrich(x):return cd.b4.enrich(cd.b4.contract_quotes(x),"B04_B_5state_init_score")
    tr,va=enrich(tr),enrich(va)
    with threadpool_limits(limits=1):
        prior,outer=cd.smooth(tr,va,cols)
        pred,folds=rt.predict_pair(tr,va,cols,cfg,prior,(rt.XGB,))
    p=pred[rt.XGB]
    mask=cd.b4.geometry(va)[2];legal=(mask[:,None]&(1<<np.arange(5)))!=0
    rt.aa.check_probs(p,legal,va.unit.to_numpy())
    a.check(not p[~legal].any(),"非法概率")
    # 既有旧双树价格/成熟差异单独持久化；新源全量，不伪造旧概率。
    q=va[s.KEY+[k for k in FIELDS if k!="legal_mask"]].copy()
    q["legal_mask"]=mask;q["window_id"]=w;q["pure_unit"]=q.unit
    q[a.X]=p@a.UNIT;q[PROB]=p
    old_w=old.loc[old.kickoff_utc.dt.strftime("%Y-%m").eq(w[-7:])]
    rec=dict(contract=contract(),window=w,rows=len(q),train_rows=len(tr),max_train_ready=tr._ready.max().isoformat(),
        cut=cut.isoformat(),first_prediction=va._decision.min().isoformat(),feature_order=cols,physical_fits=4,
        inner=folds,comparison=agreement(q,old_w),illegal_mass=0.,
        peak_mib=cd.t.strict_peak_mib(psutil.Process()),seconds=time.perf_counter()-start)
    with tempfile.TemporaryDirectory(dir=dest,prefix=".oof-") as tmp:
        stage=Path(tmp)/"ready";stage.mkdir()
        q.to_parquet(stage/"predictions.parquet",index=False)
        rec["prediction_sha256"]=a.sha(stage/"predictions.parquet")
        (stage/"receipt.json").write_text(json.dumps(rec,ensure_ascii=False,indent=2),"utf-8")
        stage.rename(folder)
    return rec

def get_verified(dest=DEST):
    q=json.loads((dest/"summary.json").read_bytes())
    a.check(q["contract"]==contract() and set(q["partitions"])==set(WINDOWS),"不是31窗 v2完整归档")
    for w,d in q["partitions"].items():
        a.check(a.sha(dest/w/"receipt.json")==d,"分片回执变化");verify_window(w,dest/w)
    a.check(q["comparison"]["exact"],"新旧母池、报价或合法几何未100%对齐；不得把新C嫁接旧D")
    return q

def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument("--mode",choices=["audit","smoke","full31"],required=True)
    p.add_argument("--workers",type=int,choices=range(1,7),default=1);args=p.parse_args()
    a.check(a.ROOT==Path(os.environ.get("V4_RESEARCH_ROOT",a.ROOT)).resolve(),"主仓资产路径不明")
    _,_,_,_,_,proof=load();print(json.dumps(proof,ensure_ascii=False),flush=True)
    if args.mode=="audit":return
    DEST.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    windows=WINDOWS[:1] if args.mode=="smoke" else WINDOWS
    rec={}
    def done(v):
        rec[v["window"]]=v
        n=len(rec);elapsed=time.monotonic()-start
        print(f"[{n}/{len(windows)}] {v['window']} | 本步 {v['seconds']:.1f}s | 预计剩余 {elapsed*(len(windows)-n)/n:.0f}s",flush=True)
    if args.workers==1:
        for w in windows:done(fit_window(w))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            jobs=[]
            for i,w in enumerate(windows):
                if i and i<args.workers:time.sleep(1)
                jobs.append(ex.submit(fit_window,w))
            for f in as_completed(jobs):done(f.result())
    if args.mode=="full31":
        from scripts.v4_live_policy_tighten import write_json
        path=DEST/"summary.json";q=dict(contract=contract(),comparison=proof,physical_fits_total=sum(v["physical_fits"] for v in rec.values()),
             illegal_mass=0.,partitions={w:a.sha(DEST/w/"receipt.json") for w in WINDOWS},rows=sum(x["rows"] for x in rec.values()))
        if path.exists():a.check(json.loads(path.read_bytes())==q,"既有汇总不同")
        else:write_json(path,q,exclusive=True)

if __name__=="__main__":main()
