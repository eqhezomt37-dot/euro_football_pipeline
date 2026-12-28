"""Phase 1B local research handoff: preflight, resumed 25-window training, then separate full evaluation."""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import time

from scripts.v34_phase1b_contract import (t,native,np,pd,OUT,DATA,OLD,REFERENCE,BASE,WINDOWS,PENDING,
    ARMS,GROUPS,RECEIPT,preflight,read,fingerprint,verify_window)
from scripts.v34_phase1a_control import RAM_CAP_MIB, FREE_FLOOR_MIB, WALL_PER_WINDOW, MIB
import psutil


def admitted(out):
    r=read(out/RECEIPT)
    sig=r.pop("contract_sha256",None)
    t.check(sig==fingerprint(r) and r.get("status")=="PASS" and not r["errors"] and r["source_baseline"]==BASE and
            r.get("fit_count")==0 and r["windows"]==list(WINDOWS) and r["pending_windows"]==list(PENDING) and
            set(r["reused"])==set(t.WINDOWS) and set(r["records"])==set(WINDOWS),
            "missing/stale/BLOCKED 31-window contract; no fit or evaluation")
    r["contract_sha256"]=sig
    return r


def output_map(out,old,receipt,*,complete=False):
    """The six accepted windows are never owned by a Phase 1B worker."""
    files={}; done=[]; queued=[]
    for w in WINDOWS:
        if w in t.WINDOWS:
            z=verify_window(old/w,w)
            t.check(z==receipt["reused"][w], f"{w}: frozen Phase 1A changed")
            files[w]=old/w/"predictions.parquet"
        else:
            rec=out/w/"train_receipt.json"
            if rec.exists() and read(rec).get("status")=="PASS":
                verify_window(out/w,w,receipt["contract_sha256"])
                done.append(w);files[w]=out/w/"predictions.parquet"
            else:
                for label in GROUPS:
                    path,ar,claim=t.arm_paths(out/w,label)
                    exists=[path.exists(),ar.exists(),claim.exists()]
                    t.check(not path.with_suffix(".tmp").exists() and not ar.with_suffix(".tmp").exists()
                            and (not any(exists) or exists==[True,True,label!="D"]),
                            f"{w}/{label}: interrupted/unverified transaction; do not spend another fit")
                    if ar.exists():
                        doc=read(ar)
                        t.check(doc.get("status")=="PASS" and doc["identity"].get("phase1b_contract")==receipt["contract_sha256"]
                                and doc["sha256"]==t.sha_file(path),f"{w}/{label}: incomplete window has corrupt group")
                queued.append(w)
    t.check(not complete or (not queued and set(files)==set(WINDOWS)), "8D evaluation requires 31 complete verified windows")
    return files,done,queued


def selected_windows(csv,shard):
    t.check(not(csv and shard),"choose --windows OR --shard")
    if csv:
        seq=tuple(csv.split(","))
        t.check(seq and len(set(seq))==len(seq) and set(seq)<=set(PENDING),"invalid window subset")
        return tuple(w for w in PENDING if w in seq)
    if shard:
        i,n=map(int,shard.split("/"))
        t.check(1<=i<=n<=len(PENDING),"shard is 1-based i/N")
        return PENDING[i-1::n]
    return PENDING


def strict_out(out):
    return out/"tt_s_only"


def strict_verified(w,root,r):
    wd=root/w;data,rec,claim=t.arm_paths(wd,"TT-S")
    present=[p.exists() for p in (data,rec,claim)]
    t.check(not data.with_suffix(".tmp").exists() and not rec.with_suffix(".tmp").exists(),
            f"{w}: interrupted TT-S transaction")
    if not any(present): return False
    t.check(all(present),f"{w}: previously spent TT-S is incomplete, do not rerun")
    doc=read(rec);prior=read(claim);train=read(wd/"train_receipt.json")
    ident=doc["identity"]
    t.check(doc["status"]=="PASS" and train["status"]=="PASS" and doc["label"]=="TT-S" and
            ident["window_id"]==w and ident["phase1b_contract"]==r["contract_sha256"] and ident["mode"]=="TT-S" and
            ident["strict_sha"]==r["t_source_sha256"] and ident["model_recipe_sha"]==__import__("hashlib").sha256(repr(t.SPEC).encode()).hexdigest() and ident["runner_sha"]==t.sha_file(t.ROOT/"scripts/v34_phase1a_train.py") and
            train["source_identity"]==prior["identity"]==ident and prior["budget_cost"]==1 and prior["label"]=="TT-S" and
            doc["sha256"]==train["prediction_sha256"]==t.sha_file(data) and
            train["physical_group_fits"]==doc["physical_group_fits"]>0 and
            doc["rows_by_arm"]=={"L-TT-S":r["records"][w]["t20_rows"]},
            f"{w}: corrupted or mixed TT-S generation")
    return True


def strict_parity(r, out):
    # 旧窗独立整模型复验，只允许 AGY 后台；不混入25窗正式训练，不改旧窗。
    w=t.SMOKE;root=out/"tt_s_parity";dst=root/w
    anchor=OLD/w/"TT-S.parquet";z=verify_window(OLD/w,w)
    t.check(z==r["reused"][w],"frozen parity anchor changed")
    if not strict_verified(w,root,r):
        t.strict_worker(w,DATA,root,r,parity_anchor=anchor)
    return parity_gate(r,out)


def parity_gate(r,out,*,cross_platform=False):
    w=t.SMOKE;root=out/"tt_s_parity"
    t.check(strict_verified(w,root,r),"run full old-window parity first")
    rec=read(root/w/"train_receipt.json")
    diffs=rec.get("old_window_parity_max_abs") or {}
    if cross_platform:
        t.check(rec.get("parity_status") in {"EXACT","TOLERANT"} and rec.get("parity_anchor_sha")==r["reused"][w]["group_sha256"]["TT-S"] and
                set(diffs)=={"score","score_raw"} and all(0.<=float(v)<=1e-4 for v in diffs.values()),
                f"cross-platform parity failed (>1e-4): {diffs}")
    else:
        t.check(rec.get("parity_status")=="EXACT" and rec.get("parity_anchor_sha")==r["reused"][w]["group_sha256"]["TT-S"] and
                diffs=={"score":0.,"score_raw":0.},
                "exact full-window parity not established")
    return rec


def collect_strict(r, source, shard=None, windows_csv=None):
    from pathlib import Path
    import shutil,uuid
    expected=selected_windows(windows_csv,shard)
    incoming=source/"tt_s_only"; output=strict_out(OUT)
    # 收菜只认事前分片/窗名单，远端整窗守卫及完整的同平台独立A/A（跨平台允许<=1e-4容差）；不覆盖、不拼半包。
    parity=parity_gate(r,source,cross_platform=True)
    found={d.name for d in incoming.iterdir() if d.is_dir() and d.name in PENDING}
    t.check(found==set(expected),"shard contains missing or out-of-scope windows")
    for w in expected:
        t.check(strict_verified(w,incoming,r),f"{w}: invalid remote receipt")
        t.check(read(incoming/w/"train_receipt.json")["environment"]==parity["environment"],
                f"{w}: environment differs from its platform smoke")
        t.check(not (output/w).exists() or strict_verified(w,output,r),f"{w}: local partial result")
        if (output/w).exists():
            t.check(t.sha_file(output/w/"TT-S.parquet")==t.sha_file(incoming/w/"TT-S.parquet"),
                    f"{w}: overlapping shard data differs")
    output.mkdir(parents=True,exist_ok=True)
    staging=output/"harvest-staging"
    staging.mkdir(exist_ok=True)
    for w in expected:
        if (output/w).exists(): continue
        # 先复制4个完整事务文件；验签后同文件系统原子rename。
        temp=staging/uuid.uuid4().hex
        d=temp/w;d.mkdir(parents=True)
        for name in ("TT-S.parquet","TT-S.receipt.json","TT-S.started.json","train_receipt.json"):
            shutil.copyfile(incoming/w/name,d/name)
        t.check(strict_verified(w,temp,r),"copied shard bytes failed verification")
        d.rename(output/w)
        temp.rmdir()
    print("verified shard collected",shard,expected,flush=True)


def strict_eval(r):
    from scripts.v34_phase1a_evaluate import evaluate
    output=strict_out(OUT)
    portal=output/"full_31w_evaluation"
    final=portal/"complete.json"
    if final.exists():
        cert=read(final)
        t.check(cert["status"]=="PASS" and cert["contract_sha256"]==r["contract_sha256"] and
                all(t.sha_file(portal/k)==v for k,v in cert["outputs"].items()),"prior evaluation changed")
        return
    frames=[]
    parity_gate(r,OUT)
    # 所有31窗先验身份均来自冻结回执。没有J1臂，不伪造J1 A/A或逐钟桥。
    for w in WINDOWS:
        if w in t.WINDOWS:
            t.check(verify_window(OLD/w,w)==r["reused"][w],f"{w}: old receipt changed")
            f=pd.read_parquet(OLD/w/"predictions.parquet")
            frame=f.loc[f.arm.isin(["L-TT-S","D-Live"])].reset_index(drop=True)
        else:
            t.check(strict_verified(w,output,r),f"{w}: missing TT-S")
            v=t.strict_source(DATA,w,r)[1]
            l=pd.read_parquet(output/w/"TT-S.parquet")
            t.verify_rows(l,t.strict_expected(w,(None,v)))
            d=t.d_pred(v,w,DATA)
            frame=pd.concat([l,d],ignore_index=True)
        t.check(set(frame.arm)=={"L-TT-S","D-Live"} and len(frame)==2*r["records"][w]["t20_rows"],
                f"{w}: missing or unequal arm")
        frames.append(frame)
    nd=native.run(DATA,REFERENCE,windows=WINDOWS,out=output)
    t.check(nd["full_windows"]==31 and nd["full_summary"]==nd["selected_summary"] and
            t.sha_file(output/"d_native_selected.parquet")==nd["sha256"],"D-Live full native replay invalid")
    evaluate(frames,portal,read(t.ROOT/"model/registry/deployments/active.json"),
             pd.read_parquet(output/"d_native_selected.parquet"),DATA,arm_names=("L-TT-S","D-Live"))
    met=pd.read_csv(portal/"metrics.csv");base=met.loc[met.comparison.eq("within_clock") & met.scope.eq("all")]
    t.check(len(base)==62 and set(zip(base.window_id,base.arm))=={(w,a) for w in WINDOWS for a in ("L-TT-S","D-Live")},
            "two-arm 31-window coverage incomplete")
    t.json_write(portal/"complete.json",dict(status="PASS",contract_sha256=r["contract_sha256"],windows=31,
        arms=["L-TT-S","D-Live"],fit_count=0,not_applicable=["J1 A/A","inference-clock bridge","train-clock isolation","C1 contrast"],
        outputs={p.name:t.sha_file(p) for p in sorted(portal.iterdir()) if p.is_file() and p.name!="complete.json"}))


def supervise(r, parallel, *, windows=PENDING, arms="all", output=None, data=DATA, provision_override=None):
    t.check(1<=parallel<=25, "max-parallel must be 1..25")
    output=OUT if output is None else output
    output.mkdir(parents=True,exist_ok=True)
    if arms=="all":
        _,done,queue=output_map(OUT,OLD,r)
        done=[w for w in done if w in windows];queue=[w for w in queue if w in windows]
    else:
        done=[w for w in windows if strict_verified(w,output,r)]
        queue=[w for w in windows if w not in done]
    active={}; start=time.monotonic()
    history=[v["wall_seconds"] for v in r["reused"].values()]
    provision=math.ceil(max(v["peak_rss_mib"] for v in r["reused"].values())*1.12)
    if arms=="TT-S":
        parity=read(OUT/"tt_s_parity"/t.SMOKE/"train_receipt.json")
        history=[parity["wall_seconds"]]
        # TT-S 仅加载单张 T20 表（实测稳态 ~1.3 GiB / 峰值 ~2.1 GiB），按自身实测峰值 1.10x 预留，不套用老 5 臂峰值卡死多核并发。
        provision=math.ceil(parity["peak_rss_mib"]*1.10)
    if provision_override is not None:
        t.check(provision_override>=provision,"provision overrides may only increase reserves")
        provision=provision_override
    initial=list(done); peaks={}
    def progress(state,reason=None):
        elapsed=time.monotonic()-start
        # An estimate based on six accepted windows, not a completion promise.
        eta=(len(queue)+len(active))*float(np.median(history))/parallel
        stages={}
        for w,(p,h,at) in active.items():
            rec=output/w/"train_receipt.json"
            g=read(rec).get("current","准备数据") if rec.exists() else "准备数据"
            stages[w]=dict(pid=p.pid,group=g,elapsed_s=round(time.monotonic()-at,1))
        print(f"[{len(done)}/{len(windows)}] {state} current={stages} elapsed={elapsed/60:.1f}m ETA~{eta/60:.1f}m"+
              (f" {reason}" if reason else ""),flush=True)
        t.json_write(output/"control_receipt.json",dict(status=state,contract_sha256=r["contract_sha256"],
            frozen_reused=6,resumed_complete=initial,done=done,remaining=queue,active=stages,reason=reason,
            max_parallel=parallel,threads_per_worker=1,logical_budget=75 if arms=="all" else len(windows),process_peak_mib=peaks,
            provision_per_worker_mib=provision,elapsed_s=elapsed,estimated_remaining_s=eta))
    try:
        progress("RUNNING")
        while queue or active:
            for w,(p,log,at) in list(active.items()):
                code=p.poll()
                if code is None:
                    try:
                        child=psutil.Process(p.pid); mem=child.memory_info()
                        peak=getattr(mem,"peak_wset",mem.rss)/MIB
                        peaks[w]=round(max(peak,peaks.get(w,0)),1)
                        t.check(peak<=RAM_CAP_MIB and psutil.virtual_memory().available/MIB>=FREE_FLOOR_MIB
                                and time.monotonic()-at<=WALL_PER_WINDOW,f"{w}: memory/wall envelope")
                    except psutil.NoSuchProcess:
                        pass
                    continue
                log.close();del active[w]
                t.check(code==0,f"{w}: exit {code}; inspect {w}.log, no automatic retry")
                if arms=="all":
                    z=verify_window(output/w,w,r["contract_sha256"])
                else:
                    t.check(strict_verified(w,output,r), f"{w}: missing successful TT-S receipt")
                    z=read(output/w/"train_receipt.json")
                history.append(z["wall_seconds"]);done.append(w)
            reason=None
            if queue and len(active)<parallel:
                reserved=0.
                for p,_,_ in active.values():
                    try: reserved+=max(0,provision-psutil.Process(p.pid).memory_info().rss/MIB)
                    except psutil.NoSuchProcess: pass
                if psutil.virtual_memory().available/MIB>=1536+provision+reserved:
                    w=queue.pop(0);log=(output/(w+".log")).open("a",encoding="utf-8")
                    args=[sys.executable,"-u","-B","-m","scripts.v34_phase1b","worker","--window",w,"--arms",arms,
                          "--data-root",str(data)]
                    if data.resolve()!=DATA.resolve(): args.append("--bundle")
                    try:
                        p=subprocess.Popen(args, cwd=t.ROOT,stdout=log,stderr=subprocess.STDOUT,
                           creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 0)
                    except BaseException:
                        log.close();raise
                    active[w]=(p,log,time.monotonic())
                else:
                    reason="available RAM insufficient; no new process"
            progress("RUNNING",reason)
            if queue or active: time.sleep(10)
        progress("DONE")
    except BaseException as exc:
        for p,_,_ in active.values():
            if p.poll() is None: p.terminate()
        for p,log,_ in active.values():
            p.wait();log.close()
        progress("BLOCKED",str(exc));raise


def evaluate31(r):
    from scripts.v34_phase1a_evaluate import evaluate
    from scripts.v34_phase1a_charts import plot
    files,_,_=output_map(OUT,OLD,r,complete=True)
    ev=OUT/"full_31w_evaluation"; final=ev/"complete.json"
    if final.exists():
        certified=read(final)
        t.check(certified.get("status")=="PASS" and certified.get("contract_sha256")==r["contract_sha256"]
                and all(t.sha_file(ev/k)==v for k,v in certified["outputs"].items()),
                "prior evaluation changed; do not overwrite certified outputs")
        return
    nd=native.run(DATA,REFERENCE,windows=WINDOWS,out=OUT)
    t.check(nd["status"]=="PASS" and nd["full_windows"]==31 and nd["full_summary"]==nd["selected_summary"]
            and len(nd["selected_windows"])==31 and t.sha_file(OUT/"d_native_selected.parquet")==nd["sha256"],
            "P19 full-ledger signature")
    evaluate([files[w] for w in WINDOWS],ev,read(t.ROOT/"model/registry/deployments/active.json"),
             pd.read_parquet(OUT/"d_native_selected.parquet"),DATA)
    aa=pd.read_csv(ev/"native_j1_parity.csv");met=pd.read_csv(ev/"metrics.csv")
    t.check(len(aa)==31 and set(aa.window_id)==set(WINDOWS) and aa.unmatched_keys.eq(0).all()
            and aa.max_score_gap.between(0,1e-6).all(),"incomplete J1 native A/A")
    base=met.loc[met.comparison.eq("within_clock") & met.scope.eq("all")]
    t.check(set(zip(base.window_id,base.arm))=={(w,a) for w in WINDOWS for a in ARMS} and len(base)==155,
            "incomplete 31-window/five-arm results")
    plot(ev,OUT/"charts",window_count=31)
    t.json_write(ev/"complete.json",dict(status="PASS",contract_sha256=r["contract_sha256"],windows=31,
                  arms=sorted(ARMS),fit_count=0,units=["pure_unit","pnl_w"],ci="7-day paired within-window calendar",
                  outputs={p.name:t.sha_file(p) for p in sorted(ev.iterdir()) if p.is_file() and p.name!="complete.json"}))


def main(argv=None):
    from pathlib import Path
    ap=argparse.ArgumentParser(description=__doc__); sub=ap.add_subparsers(dest="command",required=True)
    sub.add_parser("preflight");sc=sub.add_parser("train");sc.add_argument("--max-parallel",type=int,default=4)
    co=sub.add_parser("collect");co.add_argument("--from-root",type=Path,required=True);co.add_argument("--shard");co.add_argument("--windows")
    sc.add_argument("--windows");sc.add_argument("--shard")
    wk=sub.add_parser("worker");wk.add_argument("--window",required=True,choices=PENDING)
    ev=sub.add_parser("evaluate");pa=sub.add_parser("parity")
    for parser in (sc,wk,ev,pa):
        parser.add_argument("--arms",choices=("all","TT-S"),default="all" if parser is not pa else "TT-S")
        parser.add_argument("--data-root",type=Path,default=DATA)
        parser.add_argument("--bundle",action="store_true",help="portable TT-S only; own local parity required")
    args=ap.parse_args(argv)
    t.check(t.ROOT.resolve()!=DATA.resolve() and OUT.parent.parent==t.ROOT,"research outputs are not isolated")
    if os.name=="nt": psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    OUT.mkdir(parents=True,exist_ok=True)
    if args.command=="preflight":
        with t.window_lock(OUT/"phase1b.controller.lock"): preflight(DATA,OLD,OUT)
        return
    r=admitted(OUT)
    if args.command=="collect":
        with t.window_lock(OUT/"phase1b.controller.lock"):collect_strict(r,args.from_root,shard=args.shard,windows_csv=args.windows)
        return
    arms=args.arms
    output=strict_out(OUT) if arms=="TT-S" else OUT
    data=args.data_root
    t.check(not args.bundle or arms=="TT-S","portable mode only supports TT-S")
    if arms=="TT-S" and not args.bundle and data.resolve()==DATA.resolve():
        t.check(not any(t.arm_paths(OUT/w,"TT-S")[2].exists() for w in PENDING),
                "old full-five-arm run already spent a TT-S group; reconcile before switching")
    if arms=="all" and args.command in {"train","worker"}:
        t.check(not any(t.arm_paths(strict_out(OUT)/w,"TT-S")[2].exists() for w in PENDING),
                "TT-S-only study already consumed pending-window fits; reconcile before expanding")
    if args.bundle:
        # 跨平台云端使用预装科学计算库（不硬锁本机旧 pip 版本），仅严格校验源码与只读数据字节 SHA256
        manifest=read(data/"bundle_manifest.json")
        t.check(manifest["contract"]==r["contract_sha256"] and manifest["source_sha256"]==r["t_source_sha256"] and
                all(t.sha_file(t.ROOT/k)==h for k,h in manifest["files"].items()),
                "portable code/data bytes differ from frozen bundle")
    if args.command=="worker":
        if arms=="TT-S":
            parity_gate(r,OUT,cross_platform=args.bundle)
            t.strict_worker(args.window,data,output,r)
        else:
            t.main(args.window,data,phase1b=r)
        return
    with t.window_lock(OUT/"phase1b.controller.lock"):
        if args.command=="parity":
            t.check(arms=="TT-S","parity applies to TT-S")
            if args.bundle:
                anchor=data/"phase1b_anchor/TT-S.parquet"
                t.check(t.sha_file(anchor)==r["reused"][t.SMOKE]["group_sha256"]["TT-S"],"anchor digest mismatch")
                proot=OUT/"tt_s_parity"; wd=proot/t.SMOKE
                if not strict_verified(t.SMOKE,proot,r):
                    r_parity={**r,"pending_windows":list(r["pending_windows"])+[t.SMOKE]}
                    t.strict_worker(t.SMOKE,data,proot,r_parity,parity_anchor=None)
                res=pd.read_parquet(wd/"TT-S.parquet"); base_df=pd.read_parquet(anchor)
                pd.testing.assert_frame_equal(res[t.META_OUTPUT],base_df[t.META_OUTPUT],check_exact=True)
                pd.testing.assert_frame_equal(res[list(t.PROBS)],base_df[list(t.PROBS)],check_exact=False,atol=1e-4,rtol=0.0)
                diffs={k:float(np.max(abs(res[k]-base_df[k]))) for k in ("score","score_raw")}
                rec=read(wd/"train_receipt.json")
                rec["old_window_parity_max_abs"]=diffs; rec["parity_anchor_sha"]=t.sha_file(anchor)
                rec["parity_status"]="EXACT" if all(v==0. for v in diffs.values()) else ("TOLERANT" if all(0.<=v<=1e-4 for v in diffs.values()) else "FAILED")
                t.json_write(wd/"train_receipt.json",rec)
                parity_gate(r,OUT,cross_platform=True)
            else: strict_parity(r,OUT)
        elif args.command=="train":
            windows=selected_windows(args.windows,args.shard)
            if arms=="all":
                newer=preflight(DATA,OLD,OUT,receipt_name="pretrain_recheck.json")
                t.check(newer["contract_sha256"]==r["contract_sha256"],"31w preflight generation changed")
            else:
                parity_gate(r,OUT,cross_platform=args.bundle)
            supervise(r,args.max_parallel,windows=windows,arms=arms,output=output,data=data)
        elif args.command=="evaluate":
            t.check(not args.bundle,"collect verified shards locally first")
            strict_eval(r) if arms=="TT-S" else evaluate31(r)


if __name__=="__main__":
    main()
