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


def supervise(r, parallel):
    t.check(1<=parallel<=25, "max-parallel must be 1..25")
    _,done,queue=output_map(OUT,OLD,r)
    active={}; start=time.monotonic()
    history=[v["wall_seconds"] for v in r["reused"].values()]
    provision=math.ceil(max(v["peak_rss_mib"] for v in r["reused"].values())*1.12)
    initial=list(done); peaks={}
    def progress(state,reason=None):
        elapsed=time.monotonic()-start
        # An estimate based on six accepted windows, not a completion promise.
        eta=(len(queue)+len(active))*float(np.median(history))/parallel
        stages={}
        for w,(p,h,at) in active.items():
            rec=OUT/w/"train_receipt.json"
            g=read(rec).get("current","准备数据") if rec.exists() else "准备数据"
            stages[w]=dict(pid=p.pid,group=g,elapsed_s=round(time.monotonic()-at,1))
        print(f"[{len(done)}/25] {state} current={stages} elapsed={elapsed/60:.1f}m ETA~{eta/60:.1f}m"+
              (f" {reason}" if reason else ""),flush=True)
        t.json_write(OUT/"control_receipt.json",dict(status=state,contract_sha256=r["contract_sha256"],
            frozen_reused=6,resumed_complete=initial,done=done,remaining=queue,active=stages,reason=reason,
            max_parallel=parallel,threads_per_worker=1,logical_budget=75,process_peak_mib=peaks,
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
                z=verify_window(OUT/w,w,r["contract_sha256"]);history.append(z["wall_seconds"]);done.append(w)
            reason=None
            if queue and len(active)<parallel:
                reserved=0.
                for p,_,_ in active.values():
                    try: reserved+=max(0,provision-psutil.Process(p.pid).memory_info().rss/MIB)
                    except psutil.NoSuchProcess: pass
                if psutil.virtual_memory().available/MIB>=1536+provision+reserved:
                    w=queue.pop(0);log=(OUT/(w+".log")).open("a",encoding="utf-8")
                    args=[sys.executable,"-u","-B","-m","scripts.v34_phase1b","worker","--window",w]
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
    ap=argparse.ArgumentParser(description=__doc__); sub=ap.add_subparsers(dest="command",required=True)
    sub.add_parser("preflight");sc=sub.add_parser("train");sc.add_argument("--max-parallel",type=int,default=4)
    wk=sub.add_parser("worker");wk.add_argument("--window",required=True,choices=PENDING)
    sub.add_parser("evaluate");args=ap.parse_args(argv)
    t.check(t.ROOT.resolve()!=DATA.resolve() and OUT.parent.parent==t.ROOT,"research outputs are not isolated")
    if os.name=="nt": psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    OUT.mkdir(parents=True,exist_ok=True)
    if args.command=="worker":
        r=admitted(OUT)
        t.main(args.window,DATA,phase1b=r)
        return
    with t.window_lock(OUT/"phase1b.controller.lock"):
        if args.command=="preflight":
            preflight(DATA,OLD,OUT)
        else:
            r=admitted(OUT)
            if args.command=="train":
                # Verify current inputs, historical anchor and the same immutable contract before admitting a child.
                newer=preflight(DATA,OLD,OUT,receipt_name="pretrain_recheck.json")
                t.check(newer["contract_sha256"]==r["contract_sha256"],"31w preflight generation changed; inspect before training")
                supervise(r,args.max_parallel)
            else:
                evaluate31(r)


if __name__=="__main__":
    main()
