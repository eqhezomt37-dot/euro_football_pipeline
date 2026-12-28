"""监督限定六窗：不重试、不篡改已启动窗口；完成烟窗后才允许开其他窗。"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from scripts.v34_phase1a_train import OUT, ROOT, SMOKE, WINDOWS, D_FILES, DEV, check, restrict_dev, utc, json_write
import pandas as pd
import psutil

RAM_CAP_MIB=6144
FREE_FLOOR_MIB=1024
WALL_PER_WINDOW=7200
MIB=2**20


def read(path):
    return json.loads(path.read_text("utf-8-sig"))


def verify_cutoffs(root):
    t=restrict_dev(root/"artifacts/m3_t2_poc/live_t20_strict_rebuilt_4season.parquet",
        ["season","kickoff_utc","label_available_at","pool_tag","unit","y_win","y_unb","y_push","hk_odds","match_id"])
    t=t.loc[t.pool_tag.isin(["Real_Asian","Derived_Star"]) & t[["unit","y_win","y_unb","y_push","hk_odds"]].notna().all(axis=1)]
    ko=utc(t.kickoff_utc); at=utc(t.label_available_at); floor=ko+pd.Timedelta(minutes=150)
    avail=floor.where(at.isna()|(at<=floor),at)
    ds=[restrict_dev(root/f,["season","window_id","window_cutoff_utc"]) for f in D_FILES]
    records=[]
    for w in WINDOWS:
        jdir=root/"research/experiments/EXP-V33-ODDS-SHIFT/raw_oof_j1/J1_CLOSING_on_CLOSING"/w
        j=pd.Timestamp(read(jdir/"metadata.json")["train_cutoff_utc"])
        cuts=[utc(f.loc[f.window_id.eq(w),"window_cutoff_utc"]).drop_duplicates().tolist() for f in ds]
        check(len(cuts[0])==1 and cuts[0]==cuts[1], f"{w} D cutoff missing/inconsistent")
        d=cuts[0][0]; contrast=((ko<j)&(avail<=j))^((ko<d)&(avail<=d))
        records.append(dict(window_id=w,j1_cutoff=str(j),d_cutoff=str(d),mature_train_row_delta=int(contrast.sum()),
                            fixtures=int(t.loc[contrast,"match_id"].nunique())))
    json_write(OUT/"six_window_cutoff_check.json",records)
    check(not any(x["mature_train_row_delta"] for x in records),"pre-registered T-20 training rows differ between J1 and D cutoff; see six_window_cutoff_check.json")


def supervise(root,handoff=False):
    own=psutil.Process()
    if os.name=="nt": own.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    start=time.perf_counter()
    check((OUT/"prefit_contract_probe/schema_probe_receipt.json").exists()
          and read(OUT/"prefit_contract_probe/schema_probe_receipt.json")["real_source_windows"]==6,
          "six-window real source route preflight missing")
    check(all(read(OUT/"schema_probe"/w/"schema_probe_receipt.json")["status"]=="PASS" for w in WINDOWS),
          "real source schema roundtrips missing")
    check((OUT/SMOKE/"train_receipt_attempt1_blocked.json").exists() and read(OUT/SMOKE/"train_receipt_attempt1_blocked.json")["logical_train_windows_started"]==3,
          "missing attempt1 accounting")
    children={}; logs={}; adopted=set(); old_controller=None
    smoke_child=None; smoke_log=None
    if handoff:
        from copy import deepcopy
        transfer=read(OUT/"controller_handoff_005.json")
        check(transfer["status"]=="OLD_CONTROLLER_SUSPENDED","missing validated handoff")
        old_controller=psutil.Process(transfer["old_pid"])
        check(old_controller.create_time()==transfer["old_create_time"],"old controller identity changed")
        check(read(OUT/"smoke_gate.json")["status"]=="PASS","handoff cannot bypass smoke")
        # Old controller is suspended, not cancelled (which would kill old live workers through its owning shell).
        check((OUT/"controller.claim").read_text()==str(old_controller.pid),"mismatched old controller claim")
        (OUT/"controller.claim").replace(OUT/"controller_before_005.claim")
        (OUT/"control_receipt.json").replace(OUT/"control_receipt_before_005.json")
        with (OUT/"controller.claim").open("x",encoding="utf-8") as h: h.write(str(os.getpid()))
        snapshot=deepcopy(transfer["old_receipt"])
        snapshot.update(controller_pid=os.getpid(),previous_controller_pid=old_controller.pid,handoff="005_owner_steer_while_preserving_workers",
                        status="RUNNING_REMAINDER")
        snapshot["limits"].update(max_parallel=5,min_system_free_mib=FREE_FLOOR_MIB,admission_reserve_mib=1536,expected_peak_mib=1800,stagger_seconds=12)
        snapshot["new_worker_pids"]=transfer["assigned"]
        for w,entry in transfer["live_workers"].items():
            pid=entry["pid"]
            try:
                c=psutil.Process(pid)
                check(c.create_time()==entry["created"] and w in c.cmdline() and "scripts.v34_phase1a_train" in c.cmdline(),
                      "adopted worker identity mismatch")
                children[w]=c;adopted.add(w)
            except psutil.NoSuchProcess:
                # An already-finished adopted process is checked by verify() below.
                pass
    else:
        with (OUT/"controller.claim").open("x",encoding="utf-8") as h: h.write(str(os.getpid()))
        smoke_log=(OUT/"smoke_stdout_attempt2.log").open("x",encoding="utf-8")
        smoke_child=subprocess.Popen([sys.executable,"-B","-u","-m","scripts.v34_phase1a_train","--window",SMOKE,"--data-root",str(root)],
            cwd=ROOT,stdout=smoke_log,stderr=subprocess.STDOUT,
            creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 0)
        smoke=psutil.Process(smoke_child.pid);pid=smoke_child.pid
        snapshot={"attempt":2,"prior_spent_windows":3,"task":"v34_phase1a_live6w_20261228","status":"SMOKE_RUNNING","controller_pid":os.getpid(),
                  "smoke_pid":pid,"new_worker_pids":{},"completed":[],"total":6,"observed_peak_rss_mib":{},"limits":{
                  "process_ram_mib":RAM_CAP_MIB,"min_system_free_mib":FREE_FLOOR_MIB,"per_window_seconds":WALL_PER_WINDOW,
                  "max_parallel":5,"threads_per_worker":1,"priority":"BelowNormal","max_train_windows":21,
                  "admission_reserve_mib":1536,"expected_peak_mib":1800,"stagger_seconds":12}}
    def record():
        receipts=[read(OUT/w/"train_receipt.json") for w in WINDOWS if (OUT/w/"train_receipt.json").exists()]
        attempt1=read(OUT/SMOKE/"train_receipt_attempt1_blocked.json")
        snapshot["logical_train_windows_started_including_attempt1"]=attempt1["logical_train_windows_started"]+sum(r["logical_train_windows_started"] for r in receipts)
        snapshot["logical_train_windows_finished_including_attempt1"]=attempt1["logical_train_windows_done"]+sum(r["logical_train_windows_done"] for r in receipts)
        snapshot["physical_group_fit_calls_confirmed"]=attempt1["physical_group_fits"]+sum(r["physical_group_fits"] for r in receipts)
        if snapshot["status"]!="CHECKPOINT":
            check(snapshot["logical_train_windows_started_including_attempt1"]<=21,"STOP: fit budget exceeded")
        snapshot["elapsed_seconds"]=round(time.perf_counter()-start,2)
        snapshot["updated_utc"]=pd.Timestamp.now(tz="UTC").isoformat()
        json_write(OUT/"control_receipt.json",snapshot)
    def live(w,proc):
        return proc.is_running() if w in adopted else proc.poll() is None
    def guard(w,proc):
        if not proc.is_running(): return
        ram=proc.memory_info()
        peak=getattr(ram,"peak_wset",ram.rss)/MIB
        snapshot["observed_peak_rss_mib"][w]=round(max(peak,snapshot["observed_peak_rss_mib"].get(w,0)),1)
        check(peak<=RAM_CAP_MIB and psutil.virtual_memory().available>=FREE_FLOOR_MIB*MIB,"STOP: memory envelope exceeded")
        check(time.time()-proc.create_time()<=WALL_PER_WINDOW,"STOP: window exceeded 120min")
        check(os.name!="nt" or proc.nice()==psutil.BELOW_NORMAL_PRIORITY_CLASS,"STOP: unexpected priority")
    def run_eval(windows,folder):
        files=[str(OUT/w/"predictions.parquet") for w in windows]
        run=subprocess.run([sys.executable,"-B","-u","-m","scripts.v34_phase1a_evaluate",*files,
              "--data-root",str(root),"--d-native",str(OUT/"d_native_selected.parquet"),"--out",str(OUT/folder)],
              cwd=ROOT,capture_output=True,text=True)
        (OUT/f"{folder}.log").write_text(run.stdout+run.stderr,encoding="utf-8")
        check(run.returncode==0, f"8D evaluation failed: {folder}.log")
        aa=pd.read_csv(OUT/folder/"native_j1_parity.csv")
        check(len(aa)==len(windows) and aa.unmatched_keys.eq(0).all() and aa.max_score_gap.le(1e-6).all(),
              f"J1 native A/A failure: {folder}/native_j1_parity.csv")
    def verify(w):
        r=read(OUT/w/"train_receipt.json")
        check(r["status"]=="PASS" and r["logical_train_windows_started"]==r["logical_train_windows_done"]==3,
              f"{w}: rejected train receipt {r.get('error',r['status'])}")
        check(all(d["max_abs_diff"] is not None and d["max_abs_diff"]<=1e-6 for d in r["J1_layers"].values())
              and set(r["rows_by_arm"])=={"L-JJ","L-JT","L-TT-H","L-TT-S","D-Live"}
              and r["peak_rss_mib"]<RAM_CAP_MIB and r["wall_seconds"]<WALL_PER_WINDOW,
              f"{w}: A/A or resources failed")
    try:
        record()
        if not handoff:
            while (not (OUT/SMOKE/"train_receipt.json").exists() or read(OUT/SMOKE/"train_receipt.json").get("status")=="RUNNING"):
                check(smoke_child.poll() is None,"smoke exited without complete receipt")
                guard(SMOKE,smoke);record();time.sleep(10)
            check(smoke_child.wait(timeout=60)==0,"smoke exit nonzero")
            verify(SMOKE)
            check(read(OUT/"prefit_contract_probe/schema_probe_receipt.json")["real_source_windows"]==6,"missing successful 6-window evaluator route preflight")
            check(read(OUT/"d_native_receipt.json")["full_windows"]==31,"missing D-Live native 31w anchor")
            run_eval([SMOKE],"smoke_evaluation")
            verify_cutoffs(root)
            snapshot["completed"].append(SMOKE)
            json_write(OUT/"smoke_gate.json",{"status":"PASS","window_id":SMOKE,"attempt":2,"resources":snapshot["observed_peak_rss_mib"],
                "J1_native":"smoke_evaluation/native_j1_parity.csv","cutoff_identity":"six_window_cutoff_check.json"})
            snapshot["status"]="RUNNING_REMAINDER"
        else:
            for w in snapshot["new_worker_pids"]:
                if w not in children and w not in snapshot["completed"]:
                    verify(w);snapshot["completed"].append(w)
        waiting=[w for w in sorted(WINDOWS,reverse=True) if w!=SMOKE and w not in snapshot["new_worker_pids"]]
        while waiting or children:
            for w,child in list(children.items()):
                if live(w,child):
                    guard(w,child if w in adopted else psutil.Process(child.pid))
                else:
                    if w not in adopted:
                        logs.pop(w).close()
                        check(child.returncode==0,f"{w}: worker exit {child.returncode}; inspect train_receipt.json and {w}.log")
                    verify(w);snapshot["completed"].append(w);del children[w]
            # Reserve 4GiB for the owner; do not assume all research windows fit peak smoke memory.
            while waiting and len(children)<5:
                provision=1800
                # Reserve eventual peak above each worker's current resident set before admitting another.
                reserved=sum(max(0,provision-psutil.Process(p.pid).memory_info().rss/MIB)
                    for w,p in children.items() if live(w,p))
                if psutil.virtual_memory().available/MIB<1536+provision+reserved:
                    snapshot["waiting_reason"]="available RAM below 1536 MiB reserve + 1800 MiB projected per-worker peak";break
                w=waiting.pop(0);logs[w]=(OUT/(w+".log")).open("x",encoding="utf-8")
                child=subprocess.Popen([sys.executable,"-B","-u","-m","scripts.v34_phase1a_train","--window",w,"--data-root",str(root)],
                    cwd=ROOT,stdout=logs[w],stderr=subprocess.STDOUT,
                    creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 0)
                children[w]=child;snapshot["new_worker_pids"][w]=child.pid
                snapshot.pop("waiting_reason",None);record();time.sleep(12)
            record()
            if waiting or children: time.sleep(10)
        if old_controller is not None and old_controller.is_running():
            check(not old_controller.children(),"old control still owns active worker")
            old_controller.terminate()
            snapshot["previous_controller_released"]=True
        snapshot["status"]="SIX_WINDOW_EVALUATION";record()
        run_eval(WINDOWS,"six_window_evaluation")
        snapshot["status"]="COMPLETE";record()
    except BaseException as exc:
        if smoke_child is not None and smoke_child.poll() is None:
            try: smoke.terminate()
            except psutil.NoSuchProcess: pass
        for w,proc in children.items():
            if live(w,proc): proc.terminate()
        snapshot["status"]="CHECKPOINT";snapshot["error"]=f"{type(exc).__name__}: {exc}"
        record();print(traceback.format_exc(),flush=True);raise
    finally:
        if smoke_log is not None: smoke_log.close()
        for f in logs.values(): f.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",required=True,type=Path)
    parser.add_argument("--handoff-005",action="store_true")
    a=parser.parse_args();supervise(a.data_root,a.handoff_005)

