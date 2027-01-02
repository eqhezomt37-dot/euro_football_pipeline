"""Prepare, launch (AGY only), harvest and finish five balanced Kaggle CPU card shards."""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
from scripts import v4_card_48m as c, v4_sameenv_anchor as a
from scripts.v4_sameenv_jobs import export_kaggle

need=a.need; sha=a.sha; read=a.read
OWNER="xiao1129695"
DATASET=OWNER+"/v4-strict7-v7-slim"
RAW={"dev":a.DEV,"stress":a.STRESS}
SLIM={"dev":"f7d7e5123ebd9a2435afb85de29de14586a8bc756e9fa2c3aefd604a0be50ffe",
      "stress":"1e6ccd561bc408feb517b96b46785db38e34233a29cfc50f47aeb7f294ddb873"}
SEEDS=c.SEEDS


def write(path, doc):
    tmp=path.with_suffix(path.suffix+".tmp");tmp.write_bytes(a.jb(doc));tmp.replace(path)


def split(plan):
    # Cost from real row counts × arms × families × seeds. A window never splits its two arms or families.
    work={w:sum(plan[w]["arms"][ar]["rows"] for ar in ([c.ARMS[0]] if plan[w]["shared"] else c.ARMS)) for w in plan}
    bins=[[] for _ in range(5)];cost=[0]*5
    for w,n in sorted(work.items(),key=lambda x:(-x[1],x[0])):
        i=min(range(5),key=lambda k:(cost[k],k));bins[i].append(w);cost[i]+=n
    return [(sorted(xs),n) for xs,n in zip(bins,cost)]


def expected(plan,w):
    return [f"{cell}/{w}/{fam}/card.receipt.json" for cell in plan[w]["cells"] for fam in c.F]


def validate_plan(plan):
    need(len(plan)==29 and list(plan)[-1]=="freeze" and sum(p["shared"] for p in plan.values())==21,
         "unexpected census identity or dedup count")
    need(all(p["cells"]==([c.SHARED] if p["shared"] else list(c.ARMS)) and p["shared"]==(p["arms"][c.ARMS[0]]==p["arms"][c.ARMS[1]]) for p in plan.values()),"dedup proof mismatch")
    need(sum(len(expected(plan,w))*len(SEEDS) for w in plan)==370,"unexpected cost")


def cmd(src, plan, out, wins):
    return [sys.executable,"-u","-B","-m","scripts.v4_card_48m","fit","--source",str(src),"--plan",str(plan),
            "--out",str(out),"--windows",",".join(wins),"--seeds",",".join(map(str,SEEDS)),"--threads","4"]


def remote(src, plan, contract, dest, working):
    import cloud_transfer_guard as guard
    ct=read(contract); doc=read(plan); validate_plan(doc)
    need(not dest.exists(),"fresh remote sealed directory")
    guard.harvest_contract(ct);dest.mkdir(parents=True);(dest/"run_id.txt").write_text(ct["run_id"],encoding="ascii")
    root=dest.parent/"cells"
    # One process init per shard (only four CPU threads), ordered windows and cached datasets.
    wins=list(dict.fromkeys(n.split("/")[1] for ns in ct["parts"].values() for n in ns))
    need(set(sum(ct["parts"].values(),[]))==set(n for w in wins for n in expected(doc,w)),"shard grid mismatch")
    c.init(src,4)
    # One window per part, seal immediately, no enormous single ZIP.
    for j,(part,rs) in enumerate(ct["parts"].items(),1):
        ws=list(dict.fromkeys(n.split("/")[1] for n in rs));need(len(ws)==1,"window split")
        c.run(src,doc,ws[0],root,SEEDS,False,4)
        zpath=dest.parent/(part+".zip")
        with zipfile.ZipFile(zpath,"w",zipfile.ZIP_DEFLATED) as z:
            for name in rs:
                path=root/name; rec=read(path)
                need(rec["files"].keys()==c.paths(SEEDS,rec["family"]),"receipt files")
                c.verify(path.parent,{"smoke":False,"seeds":SEEDS})
                for fp in [path]+[path.parent/n for n in rec["files"]]:
                    z.write(fp,fp.relative_to(root).as_posix())
        guard.seal_part(zpath,dest,ct,part)
        print(f"[{time.strftime('%H:%M:%S')}] [{j}/{len(ct['parts'])}] sealed {part} {ws[0]}",flush=True)
    guard.seal_summary(dest,ct)
    export_kaggle(dest,ct,working)


RUNNER='''import os,sys,json,hashlib,zipfile,subprocess
from pathlib import Path
def need(v,s):
    if not v: raise ValueError(s)
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def extract(p,d):
    need(p.is_file(),"missing archive")
    with zipfile.ZipFile(p) as z:
        need(z.testzip() is None,"archive CRC")
        need(all((d/n).resolve().is_relative_to(d.resolve()) for n in z.namelist()),"archive traversal")
        z.extractall(d)
i=Path("/kaggle/input")
bb=list(i.rglob(BUNDLE_NAME));need(len(bb)==1,"code bundle ambiguity")
b=bb[0].parent
for name,h in BUNDLE_FILES.items():
    p=b/name;need(sha(p)==h,"bundle signature "+name)
    need((b/("sha256_"+h+".txt")).read_text().strip()==h,"missing archive sign")
root=Path("/kaggle/temp")/(RUN_ID+"-"+SHARD);root.mkdir(parents=True,exist_ok=True)
repo=root/"repo";extract(b/BUNDLE_NAME,repo)
pl=root/"plan";extract(b/"cardplan.zbin",pl)
ds=list(i.rglob("v4_strict7_v7_slim.zip"))
if ds:
    need(len(ds)==1,"data archives ambiguous");extract(ds[0],root/"data");base=root/"data/v4_true_t20_native_strict7_v7"
else:
    ds=[p.parent.parent for p in i.rglob("receipt.json") if p.parent.name=="dev" and (p.parent/"rows.parquet").is_file()]
    need(len(ds)==1,"data mount ambiguity");base=ds[0]
for role in ("dev","stress"):
    z=base/role; rec=json.loads((z/"receipt.json").read_bytes())
    need(rec["role"]==role and rec["slim_from_rows_sha256"]==RAW[role] and rec["files"]["rows.parquet"]==SLIM[role] and sha(z/"rows.parquet")==SLIM[role],"bad dataset role/hash")
env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PYTHONUTF8="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",OMP_NUM_THREADS="4",V4_RESEARCH_ROOT=str(repo),PYTHONPATH=os.pathsep.join(map(str,(repo,repo/"code",repo/"model",pl))))
subprocess.run([sys.executable,"-u","-B","-m","scripts.v4_card_48m_jobs","remote","--source",str(base),"--plan",str(pl/"census.json"),"--contract",str(pl/(SHARD+".json")),"--dest",str(root/"sealed"),"--working","/kaggle/working"],cwd=repo,env=env,check=True)
'''


def prepare(plan, out, toolroot):
    from cloud_pack_and_push import pack_code_zip,write_kaggle_kernel_metadata
    doc=read(plan);validate_plan(doc);need(not out.exists(),"new attempt only")
    out.mkdir(parents=True);bundle=out/"bundle";bundle.mkdir();contracts=out/"plan";contracts.mkdir()
    runid="card48-"+uuid4().hex[:12]
    shutil.copy2(plan,contracts/"census.json")
    shutil.copy2(toolroot/"cloud_transfer_guard.py",contracts/"cloud_transfer_guard.py")
    watch=dict(poll_seconds=45,max_transient_errors=4,ram_limit_pct=88,local_jobs={},colab_jobs={},kaggle_jobs={})
    plan_summary=dict(run_id=runid,fit_count=370,shards={})
    for j,(ws,cost) in enumerate(split(doc),1):
        name=f"kg{j}-card";ct=dict(run_id=runid,shard=name,parts={f"p{i+1:02}":expected(doc,w) for i,w in enumerate(ws)})
        write(contracts/(name+".json"),ct)
        paths=sum(ct["parts"].values(),[])
        watch["kaggle_jobs"][name]=dict(**ct,acc="acc2",slug=f"{OWNER}/{runid}-{name}",hardware="4C CPU",local_dir=str(out/"harvest"/name),expected_total=len(ct["parts"]))
        plan_summary["shards"][name]=dict(windows=ws,row_cost=cost,physical_fits=len(paths)*5)
    write(out/"plan_summary.json",plan_summary);write(out/"watch.json",watch)
    write(out/"watch_probe.json",dict(watch,kaggle_jobs={"kg1-card":watch["kaggle_jobs"]["kg1-card"]}))
    # Repo code only from the staged tracked files; the existing private, independently signed data is mounted separately.
    code=bundle/"cardcode.zbin";pack_code_zip(c.BASE,code,verify_import="scripts.v4_card_48m")
    with zipfile.ZipFile(bundle/"cardplan.zbin","w",zipfile.ZIP_DEFLATED) as z:
        for fp in contracts.iterdir():z.write(fp,fp.name)
    bf={x.name:sha(x) for x in bundle.iterdir()}
    for h in bf.values():(bundle/("sha256_"+h+".txt")).write_text(h,encoding="ascii")
    write(bundle/"dataset-metadata.json",dict(id=OWNER+"/"+runid,title=runid,licenses=[{"name":"other"}],isPrivate=True))
    for name in plan_summary["shards"]:
        kd=out/name
        write_kaggle_kernel_metadata(kd,owner=OWNER,title=runid+"-"+name,code_file="runner.py",dataset_sources=[OWNER+"/"+runid,DATASET])
        vals=dict(RUN_ID=runid,SHARD=name,BUNDLE_NAME="cardcode.zbin",BUNDLE_FILES=bf,RAW=RAW,SLIM=SLIM)
        text="\n".join(k+"="+repr(v) for k,v in vals.items())+"\n"+RUNNER
        compile(text,"runner.py","exec");(kd/"runner.py").write_text(text,encoding="utf8")
    print("PREPARED ONLY -- no Kaggle calls.",out,flush=True)


def start(out, phase):
    # Entry is explicitly operator-controlled. Never auto-submit/duplicate after unknown network result.
    from cloud_pack_and_push import kaggle_env,wait_kaggle_dataset_ready
    plan=read(out/"plan_summary.json");rid=plan["run_id"];env=kaggle_env("acc2")
    statefile=out/"submit.json"
    if phase=="probe":
        need(not statefile.exists(),"submission already attempted; inspect actual cloud state")
        state=dict(run_id=rid,pending="dataset",done=[]);write(statefile,state)
        subprocess.run(["kaggle","datasets","create","-p",str(out/"bundle")],env=env,check=True)
        wait_kaggle_dataset_ready(OWNER+"/"+rid,acc="acc2",timeout_sec=300)
        state["pending"]=None;write(statefile,state);names=["kg1-card"]
    else:
        state=read(statefile);need(state["done"]==["kg1-card"] and state["pending"] is None,"must confirm successful first lane")
        names=list(plan["shards"])[1:]
    for name in names:
        state["pending"]=name;write(statefile,state)
        subprocess.run(["kaggle","kernels","push","-p",str(out/name)],env=env,check=True)
        state["done"].append(name);state["pending"]=None;write(statefile,state)
    print("Use watcher immediately:",out/("watch_probe.json" if phase=="probe" else "watch.json"),flush=True)


def finish(out,gc):
    import cloud_transfer_guard as guard
    from scripts import v4_card_48m_score as score
    plan=read(out/"plan/census.json"); summary=read(out/"plan_summary.json"); root=out/"cells";root.mkdir(exist_ok=True)
    # Validate all five signed harvest grids before exposing any new score.
    for name in summary["shards"]:
        ct=read(out/"plan"/(name+".json"));hd=out/"harvest"/name
        need(guard.verify_harvest(hd,ct)==len(ct["parts"]),"incomplete harvest")
        for pid,rs in ct["parts"].items():
            with zipfile.ZipFile(hd/f"{name}_{pid}.zip") as z:
                allowed=set(rs)
                for member in rs:
                    rec=json.loads(z.read(member));need(set(rec["files"])==c.paths(SEEDS,rec["family"]),"bad payload names")
                    for fp,h in rec["files"].items():
                        n=(Path(member).parent/fp).as_posix();need(hashlib.sha256(z.read(n)).hexdigest()==h,"zip payload SHA");allowed.add(n)
                need(set(z.namelist())==allowed,"zip undeclared file")
                for n in sorted(allowed,key=lambda k:k.endswith("receipt.json")):
                    dst=root/n;need(dst.resolve().is_relative_to(root.resolve()),"unsafe path");dst.parent.mkdir(parents=True,exist_ok=True)
                    blob=z.read(n)
                    if dst.exists():need(dst.read_bytes()==blob,"different duplicate")
                    else:tmp=dst.with_suffix(dst.suffix+".tmp");tmp.write_bytes(blob);tmp.replace(dst)
    score.evaluate(root,gc,plan,out/"score",list(plan),SEEDS,False)


def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest="action",required=True)
    q=sub.add_parser("prepare");q.add_argument("--plan",type=Path,required=True);q.add_argument("--out",type=Path,required=True);q.add_argument("--tools",type=Path,required=True)
    q=sub.add_parser("remote")
    for k in ("source","plan","contract","dest","working"):q.add_argument("--"+k,type=Path,required=True)
    q=sub.add_parser("start");q.add_argument("--out",type=Path,required=True);q.add_argument("--phase",choices=("probe","confirmed"),required=True);q.add_argument("--authorize-370-fits-private-upload",action="store_true")
    q=sub.add_parser("finish");q.add_argument("--out",type=Path,required=True);q.add_argument("--gc",type=Path,required=True)
    x=ap.parse_args()
    if x.action=="prepare":prepare(x.plan,x.out,x.tools)
    elif x.action=="remote":remote(x.source,x.plan,x.contract,x.dest,x.working)
    elif x.action=="start":
        need(x.authorize_370_fits_private_upload,"AGY explicit cloud authorization required");start(x.out,x.phase)
    else:finish(x.out,x.gc)


if __name__=="__main__": main()

