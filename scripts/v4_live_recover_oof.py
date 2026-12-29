"""按原 31 个 SHA 恢复历史牌模型明细，不重新生成带运行时间的旧 summary。"""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"

import argparse
import hashlib
import json
import shutil
import time
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts import v4_cards_resid_tree_31w as rt
from scripts import v4_cards_076_evidence as a

cd=rt.cd
DEST=a.BASE/"resid_dual_31w_v1"
REF=a.BUS/"v4_fullmarket_resid_catchup_20261229_01/archive_final/summary.json"
REF_SHA="e6da7b38ee863481fc961955732b900f33af83568e0e93f10fbb416c41fdca4b"
CARD_SHA="51642950153f0744a515822f39249f6e83269966a15f7af476e016a006bc6851"
FALLBACK=REF.parent.parent/"card_no_refit"
OUT=a.BASE/"live_policy_tighten_v1"
def golden():
    r=a.signed(REF,REF_SHA)
    a.check(r["signed_card_summary_sha256"]==CARD_SHA and set(r["window_hashes"])==set(cd.c.WINDOWS),"旧逐窗签名链变化")
    return {w:r["window_hashes"][w]["card"] for w in cd.c.WINDOWS}

def publish_exact(src,dest,digest):
    """相同字节幂等，非相同拒收；不覆盖任何既有分片。"""
    a.check(a.sha(src)==digest,"分片字节不符："+str(src))
    if dest.is_file():
        a.check(a.sha(dest)==digest,"既有分片不同，禁止覆盖："+str(dest))
        return
    with tempfile.NamedTemporaryFile(dir=dest.parent,suffix=".tmp",delete=False) as initial:tmp=Path(initial.name)
    try:
        with src.open("rb") as f,tmp.open("wb") as out:shutil.copyfileobj(f,out)
        a.check(a.sha(tmp)==digest,"复制验签失败")
        os.link(tmp,dest)  # 同卷落在不可覆盖的最终路径；随后清理自己的临时链接。
    finally:
        tmp.unlink(missing_ok=True)

def rebuild_table(raw_and_reg,x,legal):
    data=raw_and_reg.drop(columns=[k for k in raw_and_reg if k==rt.RAW or k.startswith(rt.RAW+"_")])
    reg=data[[rt.REG+"_"+c for c in rt.aa.PROB]].to_numpy()
    for arm,p in ((rt.XGB,x),(rt.DUAL,.5*reg+.5*x)):
        y=rt.aa.check_probs(p,legal,data.pure_unit.to_numpy())
        data[arm]=p@cd.t.UNIT;data[arm+"_brier"]=((p-y)**2).sum(1);data[arm+"_p0"]=(p[:,2]-y[:,2])**2
        data[[arm+"_"+c for c in rt.aa.PROB]]=p
    return data

def signed_anchor(anchor,w):
    # 数据必须逐字节一致。Git 在 Windows 将同一源码签出为 CRLF；只对指定的源文件还原 LF 原件签名。
    rec=json.loads((anchor/"complete.json").read_bytes())
    source=Path(cd.__file__).read_bytes()
    source_digest=hashlib.sha256(source.replace(b"\r\n",b"\n")).hexdigest()
    a.check(source_digest==rec["script_sha256"]=="e40dacfd3b94d4ff6297b534d132215a6d122357be89e440aee8381ed803041f"
      and rec["window"]==w and rec["route"]=="smooth" and rec["status"]=="DIAGNOSTIC_ONLY"
      and rec["contract_sha256"]==cd.CERT and set(rec["outputs"])=={"predictions.parquet","metrics.csv","correlations.csv"},
      "历史单窗平滑锚点或源码不符")
    for filename,digest in rec["outputs"].items():a.check(a.sha(anchor/filename)==digest,"历史输入原件已更动："+filename)
    return rec

def rebuild(w,pack,digest):
    # 原牌平滑和正则 LGBM 已保存，不重训正则 LGBM、旧六族或双树；只重做内折和 XGB。
    start=time.monotonic()
    cfg=cd.b4.base.load_config(a.ROOT/"configs/research_base_v1.yaml")
    a.check(cd.b4.base.semantic(cfg)==cd.CFG_SHA,"配置签名变化")
    tr,va,cols,_=cd.read_pack(pack,cfg,w)  # 函数先验全包字节，再取法定 Dev 窗，严禁使用新切片代替原包。
    anchor=cd.OUT/"agy_smooth_v1/smooth"/w
    signed=signed_anchor(anchor,w)
    z=pd.read_parquet(anchor/"predictions.parquet")
    prior=z[rt.fc.SM].to_numpy(np.float64); order=cd.align_candidate(va,z,w)
    a.check(signed["evidence"]["pack_sha256"]==cd.PACK_SHA and signed["evidence"]["feature_order"]==cols and not signed["exposure_rows"],"平滑锚点来源错误")
    val=np.empty_like(prior);val[order]=prior
    old=cd.OUT/"resid_tree_31w_v1"; report=json.loads((old/(w+".json")).read_bytes())
    src=old/(w+".parquet");a.check(a.sha(src)==report["prediction_sha256"] and report["anchor_sha256"]==signed["outputs"]["predictions.parquet"],"正则树归档身份不符")
    data=pd.read_parquet(src);a.check(data[rt.aa.KEY].equals(z[rt.aa.KEY]),"旧逐行顺序不符")
    legal=cd.log_prior(va)[1][order]
    with threadpool_limits(limits=1):result,folds=rt.predict_pair(tr,va,cols,cfg,val,(rt.XGB,))
    data=rebuild_table(data,result[rt.XGB][order],legal)
    tmp=OUT/(w+f".{os.getpid()}.candidate.parquet")
    a.check(not tmp.exists(),"未清理的私有候选分片")
    try:
        data.to_parquet(tmp,index=False)
        publish_exact(tmp,DEST/(w+".parquet"),digest)
    finally:tmp.unlink(missing_ok=True)
    return dict(w=w,physical_fits=len(folds)+1,seconds=time.monotonic()-start,peak_mib=cd.t.strict_peak_mib(rt.psutil.Process()))

def run(pack,backups,workers,do_fit):
    OUT.mkdir(parents=True,exist_ok=True); DEST.mkdir(parents=True,exist_ok=True)
    sig=golden();missing=[];reused=[]; fits=[];start=time.monotonic()
    for w,digest in sig.items():
        dst=DEST/(w+".parquet")
        if dst.exists():
            a.check(a.sha(dst)==digest,"已有归档坏字节，拒绝覆盖")
        else:
            for f in [p/(w+".parquet") for p in [*backups,FALLBACK]]:
                if f.is_file() and a.sha(f)==digest:
                    publish_exact(f,dst,digest);break
        (reused if dst.exists() else missing).append(w)
    rec=dict(manifest_sha256=REF_SHA,old_summary_sha256=CARD_SHA,reused_windows=reused,missing_windows=missing.copy(),
             pack=str(pack),required_pack_sha256=cd.PACK_SHA,pack_present=pack.is_file(),physical_fits_this_run=0,
             status="BLOCKED_MISSING_PARTITIONS" if missing else "31_GOLDEN_PARTITIONS",fits=[])
    receipt=OUT/"restore.json"
    def save():
        q=receipt.with_suffix(".json.tmp");q.write_text(json.dumps(rec,ensure_ascii=False,indent=2),"utf-8");q.replace(receipt)
    save();print(f"[{len(reused)}/31] 字节已验签，缺 {len(missing)} 窗 | 本步 {time.monotonic()-start:.1f}s | 预计剩余待测",flush=True)
    if do_fit and missing:
        a.check(pack.is_file() and a.sha(pack)==cd.PACK_SHA,"缺原始严格开发包或 SHA 不符；不使用近似表，不启动任何训练")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs={pool.submit(rebuild,w,pack,sig[w]):w for w in missing}
            for j in as_completed(jobs):
                v=j.result(); fits.append(v);n=len(fits)
                rec["missing_windows"].remove(v["w"]);rec["fits"]=fits.copy();rec["physical_fits_this_run"]=sum(x["physical_fits"] for x in fits);save()
                print(f"[{n}/{len(missing)}] {v['w']} 原件一致 | 本步 {v['seconds']:.1f}s | 预计剩余 {(time.monotonic()-start)*(len(missing)-n)/n:.0f}s",flush=True)
        rec["status"]="31_GOLDEN_PARTITIONS";save()
    if rec["missing_windows"]:return 2
    return 0

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--fit-missing",action="store_true")
    p.add_argument("--pack",type=Path,default=cd.PACK/"big5_live_dev_clean.parquet");p.add_argument("--backup",type=Path,action="append",default=[])
    p.add_argument("--workers",type=int,choices=range(1,9),default=6); args=p.parse_args()
    raise SystemExit(run(args.pack,args.backup,args.workers,args.fit_missing))
