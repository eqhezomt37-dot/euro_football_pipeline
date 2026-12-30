"""AGY background job only; no network, no push, no implicit training and never overwrites signed data."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from scripts.v4_true_t20_rebuild import OUT,ROOT,sha,need
BUS=OUT/"logs"
def generation(role):
    base=OUT/role
    if not base.exists():return False
    r=json.loads((base/"receipt.json").read_bytes())
    need(r["schema"]=="v4_t20_replay_v2" and r["role"]==role and r["probe"] is False and r["wrong_1900_lock_count"]==0,"stale/partial data generation; do not overwrite")
    need(all(sha(ROOT/name)==digest for name,digest in r["code_sha256"].items()) and
         all(sha(base/name)==digest for name,digest in r["files"].items()),"generation identity failed")
    return True
def call(name,args):
    target=[sys.executable,"-u","-B","-m",name,*args]
    print(subprocess.list2cmdline(target),flush=True)
    stamp=time.strftime("%Y%m%d-%H%M%S")
    BUS.mkdir(parents=True,exist_ok=True)
    log=BUS/("agy-"+name.rsplit(".",1)[-1]+"-"+stamp+".log")
    with log.open("ab") as dest:
        job=subprocess.Popen(target,cwd=ROOT,env=os.environ.copy(),stdout=dest,stderr=subprocess.STDOUT)
        watcher=None
        try:
            with (BUS/"agy-watchdog.log").open("ab") as alarms:
                watcher=subprocess.Popen([sys.executable,"-u","-B",str(ROOT/"scripts/local_task_watchdog.py"),
                    "--match","-m "+name,"--log-file",str(log),"--poll-sec","15","--strikes","2",
                    "--under-sys-cpu","0" if name.endswith("rebuild") else "45"],
                    cwd=ROOT,stdout=alarms,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                with log.open("rb") as read:
                    while True:
                        piece=read.read()
                        if piece:print(piece.decode("utf-8","replace"),end="",flush=True)
                        if job.poll() is not None:break
                        if watcher.poll() not in (None,0):raise RuntimeError("watchdog suspension: see "+str(BUS/"agy-watchdog.log"))
                        time.sleep(.5)
                if job.returncode:raise RuntimeError(f"worker exited {job.returncode}: see {log}")
        finally:
            if job.poll() is None:
                import psutil
                own=psutil.Process(job.pid)
                for proc in reversed(own.children(recursive=True)):
                    try:proc.terminate()
                    except psutil.NoSuchProcess:pass
                job.terminate();job.wait(20)
            if watcher is not None and watcher.poll() is None:watcher.terminate();watcher.wait(20)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--stage",choices=("all","rebuild","preflight","full54","drop3","report"),default="all")
    ap.add_argument("--approved-arm-fits",type=int,choices=(0,84),default=0)
    ap.add_argument("--clean-history-summary",type=Path);ap.add_argument("--history-sha256")
    args=ap.parse_args()
    os.environ.update(PYTHONPATH=os.pathsep.join([str(ROOT/"code"),str(ROOT)]),PYTHONDONTWRITEBYTECODE="1",PYTHONUTF8="1",
                      V4_RESEARCH_ROOT="D:/euro_football_pipeline",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    proof=[] if not args.clean_history_summary else ["--clean-history-summary",str(args.clean_history_summary),"--history-sha256",args.history_sha256 or ""]
    if args.stage in ("all","rebuild"):
        for role in ("dev","stress"):
            if not generation(role):call("scripts.v4_true_t20_rebuild",["--role",role])
            need(generation(role),"published result failed readback")
    if args.stage in ("all","preflight","drop3","full54"):
        need(generation("dev"),"full unexposed source not ready")
        role=args.stage if args.stage in ("drop3","full54") else "drop3"
        do_fit=args.stage in ("drop3","full54") or (args.stage=="all" and args.approved_arm_fits==84)
        if do_fit:need(args.approved_arm_fits==84,"explicit per-arm authorization required")
        if args.stage=="all" and do_fit:need(bool(proof),"no signed same-source baseline/history; do not spend 84 candidate fits")
        call("scripts.v4_true_t20_six",["--arm",role,"--mode","fit" if do_fit else "preflight","--workers","2","--threads","6",
              "--approved-arm-fits",str(args.approved_arm_fits),*proof])
    if args.stage in ("report","all"):
        label="official" if proof else "preflight"
        p=OUT/("evaluation-"+label)
        if p.exists():
            rec=json.loads((p/"receipt.json").read_bytes())
            need(all(sha(p/n)==h for n,h in rec["files"].items()) and rec["frozen_history"]==args.history_sha256,"existing report differs")
            print(rec["status"],rec.get("reason") or "",flush=True)
        else:call("scripts.v4_true_t20_eval",["--label",label,*proof])
if __name__=="__main__":main()
