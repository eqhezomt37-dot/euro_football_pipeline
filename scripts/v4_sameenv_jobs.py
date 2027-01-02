"""Generate sibling-arm shards; never submit jobs. Local and heterogeneous plans are alternatives."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ARMS = ("Slim39F_GC_sameenv", "AllCorner_GC_sameenv")
SEEDS = (42, 2024, 7, 100, 2025)
FAMILIES = ("lightgbm", "xgboost")


def need(x, msg):
    if not x:
        raise ValueError(msg)


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def windows(source):
    from scripts.v4_clean_rebuild_6w import parse_windows
    wins = parse_windows("all31,freeze", source)
    need(len(wins) == len(set(wins)) == 29 and wins[-1] == "freeze", "calendar drift")
    return wins


def grid(wins, f):
    return [f"{a}/{w}/{f}/gc.receipt.json" for w in wins for a in ARMS]


def cmd(source, close, out, wins, f, workers, threads, device):
    return [sys.executable, "-u", "-B", "-m", "scripts.v4_sameenv_gc",
            "--source", str(source), "--train-corner-close-dev", str(close), "--out-root", str(out),
            "--windows", ",".join(wins), "--seeds", ",".join(map(str, SEEDS)),
            "--families", f, "--workers", str(workers), "--threads", str(threads), "--xgb-device", device]


def chunks(wins):
    # A whole (window,family,seed) comparison stays on one host. No CPU substitution for a T4 shard.
    return [("loc-lgb", FAMILIES[0], wins[0::3]), ("kg1-lgb", FAMILIES[0], wins[1::3]),
            ("kg2-lgb", FAMILIES[0], wins[2::3]), ("c1-xgb", FAMILIES[1], wins[0::2]),
            ("c2-xgb", FAMILIES[1], wins[1::2])]


def local_cfg(directory, repo, source, close, wins, fam, workers, threads):
    cells = directory / "cells"
    return dict(hardware="CPU", cmd=cmd(source, close, cells, wins, fam, workers, threads, "cpu"),
                cwd=str(repo), env={"PYTHONDONTWRITEBYTECODE":"1","PYTHONUTF8":"1","OPENBLAS_NUM_THREADS":"1",
                    "MKL_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1",
                    "PYTHONPATH":os.pathsep.join(map(str,(repo,repo/"code",repo/"model")))},
                local_dir=str(cells), match=str(cells), expected_files=grid(wins, fam),
                log_file=str(directory / (fam+".log")))


def prepare(dest, source, close):
    from scripts.v4_clean_rebuild_6w import corner_close_receipt
    repo = Path(__file__).resolve().parents[1]
    wins = windows(source)
    corner_close_receipt(close, json.loads((source/"dev"/"receipt.json").read_bytes()))
    need(not dest.exists(), "use a new attempt directory; no stale receipts")
    dest.mkdir(parents=True)
    allcpu = dest / "allcpu"; hybrid = dest / "hybrid"
    allcpu.mkdir(); hybrid.mkdir()
    # Local-only explicitly separate from the cloud plan, maximum 12 training threads.
    base = {"poll_seconds":10,"max_transient_errors":4,"ram_limit_pct":88,
            "local_jobs":{}, "kaggle_jobs":{}, "colab_jobs":{}}
    write(allcpu/"watch.json", dict(base, local_jobs={
        "CPU-LGB":local_cfg(allcpu,repo,source,close,wins,"lightgbm",1,6),
        "CPU-XGB":local_cfg(allcpu,repo,source,close,wins,"xgboost",1,6)}))
    from uuid import uuid4
    run_id = "gc-"+uuid4().hex[:12]
    plan = {"run_id":run_id,"seeds":SEEDS,"windows":wins,"arms":ARMS,"shards":{}}
    for name, fam, ws in chunks(wins):
        cells = grid(ws, fam)
        ct = dict(run_id=run_id, shard=name, parts={
            f"p{i//4+1:02}":cells[i:i+4] for i in range(0,len(cells),4)})
        write(hybrid/(name+".contract.json"), ct)
        plan["shards"][name]=dict(family=fam, windows=ws, device="cuda" if fam=="xgboost" else "cpu", contract=name+".contract.json")
    write(hybrid/"plan.json", plan)
    write(hybrid/"local-watch-fragment.json", dict(base,local_jobs={
        "Loc-LGB":local_cfg(hybrid,repo,source,close,wins[0::3],"lightgbm",2,6)}))
    print(f"0 fits. 28 Dev active + freeze (Dev-only fitting); {len(wins)*len(SEEDS)*2*2} physical GC fits planned; 0 card fits.")
    print(allcpu/"watch.json"); print(hybrid/"plan.json")


def payload_names(fam):
    need(fam in FAMILIES,"unknown family")
    pattern = "lgb-{}.txt" if fam=="lightgbm" else "xgb-{}.ubj"
    return {f"gc_seed_{s}.parquet" for s in SEEDS}|{pattern.format(s) for s in SEEDS}|{f"head_{fam}.json"}


def check_contract(ct, family, wins):
    paths = [m for x in ct["parts"].values() for m in x]
    need(len(paths)==len(set(paths)) and set(paths)==set(grid(wins,family)), "shard grid mismatch")


def remote(a):
    # Run only on a prepared Kaggle/Colab runner. No accounts, credentials or provisioning in this script.
    import cloud_transfer_guard as g
    plan=json.loads((a.plan/"plan.json").read_bytes())
    part=plan["shards"][a.shard]
    ct=json.loads((a.plan/part["contract"]).read_bytes())
    need(ct["run_id"]==plan["run_id"] and ct["shard"]==a.shard and not a.dest.exists(), "new unique output only")
    check_contract(ct,part["family"],part["windows"]); g.harvest_contract(ct)
    a.dest.mkdir(parents=True)
    (a.dest/"run_id.txt").write_text(ct["run_id"], encoding="ascii")
    with tempfile.TemporaryDirectory() as td:
        temp=Path(td); cells=temp/"cells"
        for i,(pid,receipts) in enumerate(ct["parts"].items(),1):
            ws=list(dict.fromkeys(r.split("/")[1] for r in receipts))
            subprocess.run(cmd(a.source,a.close,cells,ws,part["family"],1,4 if part["family"]=="lightgbm" else 2,part["device"]), check=True)
            with zipfile.ZipFile(temp/"part.zip","w",zipfile.ZIP_DEFLATED) as z:
                for name in receipts:
                    p=cells/name
                    rec=json.loads(p.read_bytes()); signed=rec["files"]
                    need(set(signed)==payload_names(part["family"]), "unrecognized output set")
                    files=[p]+[p.parent/n for n in signed]
                    need(all(hashlib.sha256((p.parent/n).read_bytes()).hexdigest()==h for n,h in signed.items()), "payload hash mismatch")
                    for fp in files:
                        z.write(fp,fp.relative_to(cells).as_posix())
            g.seal_part(temp/"part.zip",a.dest,ct,pid)
            print(f"[{i}/{len(ct['parts'])}] sealed {pid}",flush=True)
        g.seal_summary(a.dest,ct)
        need(g.verify_harvest(a.dest,ct)==len(ct["parts"]), "unsealed shard")


def export_kaggle(root, cfg, working):
    """Publish only verified current-run files to Kaggle's download root, summary last."""
    import cloud_transfer_guard as g
    g.verify_harvest(root,cfg)
    names=[]
    for pid in cfg["parts"]:
        name=cfg["shard"]+"_"+pid
        names.extend([name+".zip",name+".receipt.json"])
    names.append("summary_"+cfg["shard"]+".json")
    need(working.is_dir() and root.resolve()!=working.resolve(), "separate Kaggle scratch and working root required")
    for n in names:
        dest=working/n; src=root/n
        if dest.exists():
            need(g.digest(src)==g.digest(dest),"existing Kaggle output conflicts")
            continue
        with tempfile.NamedTemporaryFile(dir=working,delete=False) as tmp:
            with src.open("rb") as fd: shutil.copyfileobj(fd,tmp)
        stage=Path(tmp.name)
        try:
            need(g.digest(src)==g.digest(stage),"copy digest changed")
            stage.replace(dest)
        finally:
            stage.unlink(missing_ok=True)
    g.verify_harvest(working,cfg)


def unpack(a):
    import cloud_transfer_guard as g
    ct=json.loads(a.contract.read_bytes())
    need(g.verify_harvest(a.harvest,ct)==len(ct["parts"]), "missing verified shard")
    for pid,receipts in ct["parts"].items():
        with zipfile.ZipFile(a.harvest/f"{ct['shard']}_{pid}.zip") as z:
            allowed=set(receipts)
            for name in receipts:
                doc=json.loads(z.read(name)); names=doc["files"]
                need(set(names)==payload_names(doc["family"]), "unexpected payload filenames")
                for n,h in names.items():
                    member=(Path(name).parent/n).as_posix()
                    need(hashlib.sha256(z.read(member)).hexdigest()==h, "payload hash mismatch")
                    allowed.add(member)
            need(set(z.namelist())==allowed, "unexpected or missing files")
            for name in sorted(allowed, key=lambda n:n.endswith("receipt.json")):
                blob=z.read(name); dest=a.dest/name
                need(dest.resolve().is_relative_to(a.dest.resolve()),"invalid path")
                dest.parent.mkdir(parents=True,exist_ok=True)
                if dest.exists():
                    need(hashlib.sha256(dest.read_bytes()).digest()==hashlib.sha256(blob).digest(),"conflicting shard")
                    continue
                with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
                    tmp.write(blob)
                Path(tmp.name).replace(dest)


def main():
    p=argparse.ArgumentParser(description=__doc__); cmdp=p.add_subparsers(dest="action",required=True)
    for name in ("prepare","remote-shard","import-shard"):
        q=cmdp.add_parser(name); q.add_argument("--dest",type=Path,required=True)
        if name!="import-shard":
            q.add_argument("--source",type=Path,required=True); q.add_argument("--close",type=Path,required=True)
        if name=="remote-shard":
            q.add_argument("--plan",type=Path,required=True); q.add_argument("--shard",required=True); q.add_argument("--kaggle-working-root", type=Path)
        if name=="import-shard":
            q.add_argument("--contract",type=Path,required=True); q.add_argument("--harvest",type=Path,required=True)
    a=p.parse_args()
    if a.action=="prepare":
        prepare(a.dest.resolve(),a.source.resolve(),a.close.resolve())
    elif a.action=="remote-shard":
        remote(a)
        if a.kaggle_working_root:
            ct=json.loads((a.plan/(a.shard+".contract.json")).read_bytes())
            export_kaggle(a.dest,ct,a.kaggle_working_root)
    else:
        unpack(a)

if __name__=="__main__":
    main()
