"""Prepare only by default: one seven-window CPU grid (84 fits) or a local-only alternative."""
from __future__ import annotations
import argparse, hashlib, importlib.metadata as im, json, os, shutil, subprocess, sys, tempfile, time, zipfile
from pathlib import Path
from uuid import uuid4
from scripts import v42_catboost_6w as t,v42_catboost_6w_score as score,v42_missing_only_6w_jobs as prev
from scripts import v42_smooth_water_jobs as old,v4_card_48m_jobs as c
from scripts.v4_sameenv_jobs import export_kaggle

BLOBS={"close.zbin":"2b1166f5325e3f45a81ee235a96d2da8d78d2fa4ec19847b3d7bc39d6b71bce7",
       "missing.zbin":"f8588e12cf5703cddb05299f45aaa092bd5c977516f26473cf47d7ecc83b489c"}
ENTRY="scripts.v42_catboost_6w_jobs"
CODE=("scripts/v42_catboost_6w.py","scripts/v42_catboost_6w_score.py","scripts/v42_catboost_6w_jobs.py")
def expected(w):return [f"{t.TAG}/{w}/cat.receipt.json"]
def plancheck(doc):
    prev.exact_plan(doc)
    return old.split({w:dict(train_rows=v["arm_rows"][t.m.UNIFIED]) for w,v in doc.items()})
def make_watch(out,rid,doc):
    bins=plancheck(doc)
    if "freeze" in bins[0][0]:
        j=next(k for k,b in enumerate(bins) if "freeze" not in b[0]);bins[0],bins[j]=bins[j],bins[0]
    watch=dict(poll_seconds=45,max_transient_errors=4,ram_limit_pct=88,local_jobs={},colab_jobs={},kaggle_jobs={})
    summary=dict(run_id=rid,fit_count=84,shards={})
    for i,(ws,n) in enumerate(bins,1):
        name=f"kg{i}-card";ct=dict(run_id=rid,shard=name,parts={f"p{j+1:02}":expected(w) for j,w in enumerate(ws)})
        c.write(out/"plan"/(name+".json"),ct)
        watch["kaggle_jobs"][name]=dict(**ct,acc="acc2",slug=f"{c.OWNER}/{rid}-{name}",hardware="4C CPU",local_dir=str(out/"harvest"/name),expected_total=len(ws))
        summary["shards"][name]=dict(windows=ws,physical_fits=12*len(ws),row_cost=n)
    t.need(sum(v["physical_fits"] for v in summary["shards"].values())==84 and sorted(w for v in summary["shards"].values() for w in v["windows"])==sorted(doc),"wrong compute grid")
    c.write(out/"plan_summary.json",summary);c.write(out/"watch.json",watch)
    c.write(out/"watch_probe.json",dict(watch,kaggle_jobs={"kg1-card":watch["kaggle_jobs"]["kg1-card"]}))
    return summary

def runner(vals):
    x=prev.runner(vals).replace('"scripts.v42_missing_only_6w_jobs"','"'+ENTRY+'"')
    t.need(ENTRY in x and "pip install" not in x and 'root.mkdir(parents=True,exist_ok=True)' in x,"unexpected runner")
    compile(x,"runner.py","exec");return x

def archive_import(blob,repo):
    # Fresh extraction, not the working copy. Allow only installed package directories in extra import search paths.
    with tempfile.TemporaryDirectory() as d,zipfile.ZipFile(blob) as z:
        t.need(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),"bad code archive")
        for k in CODE:t.need(z.read(k)==(repo/k).read_bytes(),"packed source drift "+k)
        t.need(not any(k.lower().endswith((".parquet",".sqlite",".sqlite3",".db",".pkl")) for k in z.namelist()),"raw data in code")
        z.extractall(d);dd=Path(d)
        deps=[p for p in os.environ.get("PYTHONPATH","").split(os.pathsep) if Path(p).name=="site-packages"]
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PYTHONPATH=os.pathsep.join([str(dd),str(dd/"code"),str(dd/"model"),*deps]))
        cmd=f"import {ENTRY} as m; from pathlib import Path; assert Path(m.__file__).resolve().is_relative_to(Path.cwd().resolve())"
        subprocess.run([sys.executable,"-B","-c",cmd],env=env,cwd=d,check=True,timeout=60)
def prepare(out,oldlaunch,tools):
    from cloud_pack_and_push import pack_code_zip,write_kaggle_kernel_metadata
    oldrec=t.read(oldlaunch/"launch.ready");doc=t.load_plan(oldlaunch/"plan/plan.json")
    t.need(all(oldrec["files"].get(k)==v and t.sha(oldlaunch/"bundle"/k)==v for k,v in BLOBS.items()) and oldrec["sidecar"]==t.SIDECAR_SHA,"unsigned data asset")
    t.need(not out.exists(),"fresh offline launch required");out.mkdir(parents=True)
    b=out/"bundle";p=out/"plan";b.mkdir();p.mkdir();rid="cat42-"+uuid4().hex[:12]
    shutil.copy2(oldlaunch/"plan"/"plan.json",p/"plan.json")
    shutil.copy2(tools/"cloud_transfer_guard.py",p/"cloud_transfer_guard.py")
    sm=make_watch(out,rid,doc)
    for k in BLOBS:
        src=oldlaunch/"bundle"/k;shutil.copy2(src,b/k)
        with zipfile.ZipFile(b/k) as z:t.need(z.testzip() is None and t.sha(b/k)==BLOBS[k],"bundle CRC/SHA")
    pack_code_zip(t.m.BASE,b/"smoothcode.zbin");archive_import(b/"smoothcode.zbin",t.m.BASE)
    with zipfile.ZipFile(b/"smoothplan.zbin","w",zipfile.ZIP_DEFLATED) as z:
        for f in sorted(p.iterdir()):z.write(f,f.name)
    bf={f.name:t.sha(f) for f in b.iterdir()}
    for h in bf.values():(b/("sha256_"+h+".txt")).write_text(h,encoding="ascii")
    c.write(b/"dataset-metadata.json",dict(id=c.OWNER+"/"+rid,title=rid,licenses=[{"name":"other"}],isPrivate=True))
    for name in sm["shards"]:
        kd=out/name;write_kaggle_kernel_metadata(kd,owner=c.OWNER,title=rid+"-"+name,code_file="runner.py",dataset_sources=[c.OWNER+"/"+rid,c.DATASET])
        (kd/"runner.py").write_text(runner(dict(RUN_ID=rid,SHARD=name,BUNDLE_NAME="smoothcode.zbin",BUNDLE_FILES=bf,RAW=c.RAW,SLIM=c.SLIM)),encoding="utf8")
    c.write(out/"launch.ready",dict(run_id=rid,plan=t.PLAN_SHA,files=bf,sidecar=t.SIDECAR_SHA,fit_count=84))
    print("OFFLINE PREPARED: 5 acc2 CPU lanes; 84 planned fits, 0 submissions",flush=True)
def check_launch(out):
    rr=t.read(out/"launch.ready");t.need(rr["fit_count"]==84 and rr["sidecar"]==t.SIDECAR_SHA and
        all(t.sha(out/"bundle"/k)==v for k,v in rr["files"].items()),"bad launch signature")
    return t.load_plan(out/"plan/plan.json")
def remote(src,close,missing,plan,contract,dest,working):
    import cloud_transfer_guard as g
    doc=t.load_plan(plan);ct=t.read(contract);g.harvest_contract(ct);t.need(not dest.exists(),"fresh remote")
    dest.mkdir(parents=True);(dest/"run_id.txt").write_text(ct["run_id"],encoding="ascii")
    root=dest.parent/"cells";t.init(src,close,missing)
    for j,(pid,names) in enumerate(ct["parts"].items(),1):
        w=names[0].split("/")[1];t.need(names==expected(w) and w in doc,"bad shard window")
        t.run(src,doc,w,root)
        path=root/names[0];rec=t.verify(path.parent,dict(window=w,smoke=False,seeds=t.SEEDS,physical_fits=12,fold=doc[w]))
        zp=dest.parent/(pid+".zip")
        with zipfile.ZipFile(zp,"w",zipfile.ZIP_DEFLATED,allowZip64=True) as z:
            for f in [path,*[path.parent/k for k in rec["files"]]]:z.write(f,f.relative_to(root).as_posix())
        g.seal_part(zp,dest,ct,pid);print(f"[{time.strftime('%H:%M:%S')}] [{j}/{len(ct['parts'])}] sealed {w}",flush=True)
    g.seal_summary(dest,ct);export_kaggle(dest,ct,working)
def finish(out):
    import cloud_transfer_guard as g
    doc=check_launch(out);root=out/"cells";root.mkdir(exist_ok=True)
    for name in t.read(out/"plan_summary.json")["shards"]:
        ct=t.read(out/"plan"/(name+".json"));h=out/"harvest"/name
        t.need(g.verify_harvest(h,ct)==len(ct["parts"]),"unverified harvest")
        for pid,rs in ct["parts"].items():
            member=rs[0];w=member.split("/")[1];t.need(rs==expected(w) and w in doc,"bad receipt")
            with zipfile.ZipFile(h/f"{name}_{pid}.zip") as z:
                rec=json.loads(z.read(member));files=rec["files"]
                t.need(not rec["smoke"] and rec["seeds"]==t.SEEDS and rec["fold"]==doc[w] and set(files)==t.expected_files(t.SEEDS),"wrong grid")
                hashes={(Path(member).parent/k).as_posix():v for k,v in files.items()}
                t.need(sorted(z.namelist())==sorted([member,*hashes]),"non-unique/undeclared members")
                for n in [*hashes,member]:
                    data=z.read(n);dst=root/n;t.need(dst.resolve().is_relative_to(root.resolve()),"unsafe archive")
                    if n!=member:t.need(hashlib.sha256(data).hexdigest()==hashes[n],"hash mismatch")
                    if dst.exists():t.need(dst.read_bytes()==data,"conflicting harvest")
                    else:
                        dst.parent.mkdir(parents=True,exist_ok=True);tmp=dst.with_suffix(".tmp");tmp.write_bytes(data);tmp.replace(dst)
    score.score(root,doc,out/"score",list(doc),t.SEEDS,False)
def local(out,src,close,missing):
    doc=check_launch(out)
    t.need(im.version("lightgbm")=="4.6.0" and im.version("xgboost")=="3.4.1","local CPU versions differ")
    t.need(not (out/"submit.json").exists(),"choose local OR cloud; never duplicate")
    (out/"local-run").mkdir(exist_ok=True);root=out/"local-run"/"cells";t.init(src,close,missing)
    for j,w in enumerate(doc,1):
        t.run(src,doc,w,root);print(f"[{j}/7] local sealed {w}",flush=True)
    score.score(root,doc,out/"local-run"/"score",list(doc),t.SEEDS,False)
def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="action",required=True)
    def paths(label,names):
        q=sub.add_parser(label)
        for k in names:q.add_argument("--"+k,type=Path,required=True)
        return q
    paths("prepare",["out","oldlaunch","tools"]);paths("remote",["source","close","missing","plan","contract","dest","working"])
    paths("finish",["out"]);paths("local",["out","source","close","missing"]).add_argument("--authorize-84-local-fits",action="store_true")
    q=paths("start",["out"]);q.add_argument("--phase",choices=["probe","confirmed"],required=True);q.add_argument("--authorize-84-fits-private-upload",action="store_true")
    x=p.parse_args()
    if x.action=="prepare":prepare(x.out,x.oldlaunch,x.tools)
    elif x.action=="remote":remote(x.source,x.close,x.missing,x.plan,x.contract,x.dest,x.working)
    elif x.action=="finish":finish(x.out)
    elif x.action=="local":
        t.need(x.authorize_84_local_fits,"local training not authorized");local(x.out,x.source,x.close,x.missing)
    else:
        t.need(x.authorize_84_fits_private_upload and not (x.out/"local-run").exists(),"no authorization or grid already local")
        check_launch(x.out);c.start(x.out,x.phase)
if __name__=="__main__":main()

