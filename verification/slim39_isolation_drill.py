"""Offline, fail-closed M4 Linux drill. No registration, live process or deployment writes."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

# These exercise shared collection/clock/rollback behavior in pytest's private temporary tree.
GUARDS=(
    "tests/test_v4_true_t20_rebuild.py::test_cached_empty_live_needs_fresh_source",
    "tests/test_v4_ecs_live_cutover.py::test_wrong_or_incomplete_packet_rejected",
    "tests/test_v4_cutover_source_packet.py::test_raw_sql_to_atomic_packet_to_selection_and_csv[False-301]",
    "tests/test_v4_ecs_live_cutover.py::test_switch_rollback_exact_bytes",
)


def envelope(cpu,memory):
    # An undersized laptop/container is not evidence for the target either.
    if not (1.98<=cpu<=2.0 and 1.5*2**30<=memory<=2**31):
        raise ValueError(f"not a 2-vCPU/2-GiB envelope: cpu={cpu}, bytes={memory}")


def limits(base,leaf,affinity,mem_total):
    cpu=float(affinity); ram=int(mem_total)
    if not leaf.is_relative_to(base) or not (leaf/"cgroup.procs").is_file():
        raise ValueError("cannot identify this process's cgroup")
    cur=leaf
    while True:
        cp=cur/"cpu.max"; mem=cur/"memory.max"
        if cp.exists():
            n,d=cp.read_text().split()
            if n!="max":cpu=min(cpu,int(n)/int(d))
        if mem.exists():
            val=mem.read_text().strip()
            if val!="max":ram=min(ram,int(val))
        if cur==base:break
        cur=cur.parent
    envelope(cpu,ram)
    return {"effective_vcpu":cpu,"effective_memory_bytes":ram}


def host():
    if platform.system()!="Linux":
        raise ValueError("real Linux cgroup-v2 is required for the acceptance drill")
    cg=next((l.split("::",1)[1] for l in Path("/proc/self/cgroup").read_text().splitlines() if l.startswith("0::")),None)
    if not cg:raise ValueError("no cgroup-v2 membership")
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        left,_,right=line.partition(" - ")
        if not right.startswith("cgroup2 "):continue
        fsroot,mount=map(Path,left.split()[3:5]); path=Path(cg)
        opts=[mount/path.relative_to(fsroot)] if path.is_relative_to(fsroot) else []
        if path==Path("/"):opts.append(mount)
        for leaf in opts:
            try:
                # Avoid treating the unlimited ancestor of the actual process as its effective limits.
                if str(os.getpid()) not in (leaf/"cgroup.procs").read_text().split():continue
                cap=limits(mount,leaf,len(os.sched_getaffinity(0)),os.sysconf("SC_PHYS_PAGES")*os.sysconf("SC_PAGE_SIZE"))
            except OSError:continue
            return cap,leaf
    raise ValueError("effective cgroup path not observed; do not infer it from Docker flags")


def run(a):
    from hashlib import sha256
    repo=Path(__file__).resolve().parents[1];out=Path(a.scratch).resolve()
    if out.is_relative_to(repo):raise ValueError("scratch must be outside repo")
    cap,leaf=host()
    out.mkdir(parents=False,exist_ok=False)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",
             MKL_NUM_THREADS="1",PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",TMPDIR=str(out))
    env["PYTHONPATH"]=os.pathsep.join([str(repo),str(repo/"code")])
    py=[sys.executable,"-u","-B","-m"]
    r={"schema":"slim39_isolation_v1","status":"FAILED","host":cap,"steps":[],
       "release_sha256":a.release_sha256,"packet_sha256":a.packet_sha256,"expected_sha256":a.expected_sha256}
    def events():
        return {k:int(v) for k,v in (row.split() for row in (leaf/"memory.events").read_text().splitlines())}
    def call(name,cmd):
        start=time.monotonic()
        with (out/(name+".log")).open("xb") as log:
            try:
                p=subprocess.run(py+cmd,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,check=False,timeout=120)
            except subprocess.TimeoutExpired:
                r["steps"].append(dict(name=name,rc="TIMEOUT",elapsed_seconds=round(time.monotonic()-start,3)))
                raise
        r["steps"].append(dict(name=name,rc=p.returncode,elapsed_seconds=round(time.monotonic()-start,3)))
        if p.returncode:raise RuntimeError(f"{name} failed; see {out/(name+'.log')}")
    try:
        prior=events()
        common=["--packet-sha256",a.packet_sha256,"--release-sha256",a.release_sha256]
        result=str(out/"candidate.parquet")
        call("candidate",["verification.slim39_wave_candidate","--packet",str(Path(a.packet).resolve()),
             "--package",str(Path(a.package).resolve()),"--fifa-dir",str(Path(a.fifa_dir).resolve()),"--out",result,*common])
        r["candidate_sha256"]=sha256(Path(result).read_bytes()).hexdigest()
        call("parity",["verification.slim39_wave_parity","--expected",str(Path(a.expected).resolve()),
             "--actual",result,"--expected-sha256",a.expected_sha256,*common])
        call("guard_controls",["pytest","-q","-o","addopts=","-p","xdist.plugin","-n","0","-p","no:cacheprovider","--basetemp",str(out/"tests"),*GUARDS])
        r["guard_cases"]=["confirmed-empty fresh same-clock vs stale","incomplete receipt refused",
                          "301s refusal before output","scratch rollback byte-for-byte"]
        peak=int((leaf/"memory.peak").read_text())
        after=events()
        r.update(cgroup_peak_bytes=peak,oom_delta={k:after[k]-prior[k] for k in ("oom","oom_kill")})
        if peak<=0 or peak>cap["effective_memory_bytes"] or any(r["oom_delta"].values()):
            raise ValueError("2C2G memory guard failed")
        r["status"]="ISOLATED_WAVE_AND_FIXTURE_CONTROLS_PASS"
    finally:
        (out/"drill.json").write_text(json.dumps(r,indent=2)+"\n",encoding="utf-8")
    return r


def main():
    c=argparse.ArgumentParser(description=__doc__)
    for n in ("package","release-sha256","packet","packet-sha256","fifa-dir","expected","expected-sha256","scratch"):
        c.add_argument("--"+n,required=True)
    print(json.dumps(run(c.parse_args()),indent=2))


if __name__=="__main__":
    main()
