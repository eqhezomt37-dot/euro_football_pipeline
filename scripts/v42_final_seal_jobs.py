"""Offline-first, Dev-only 840-fit launch. Explicit operator action required for each cloud phase."""
import argparse, hashlib, json, shutil, tempfile, time, zipfile
from pathlib import Path
from uuid import uuid4
from scripts import v42_final_seal as s, v42_final_seal_score as score
from scripts import v42_catboost_6w_jobs as old, v42_catboost_6w as b
from scripts import v42_smooth_water_jobs as lb, v4_card_48m_jobs as util
from scripts.v4_sameenv_jobs import export_kaggle

ENTRY="scripts.v42_final_seal_jobs"
CODE=(*old.CODE,"scripts/v42_final_seal.py","scripts/v42_final_seal_score.py","scripts/v42_final_seal_jobs.py","scripts/v4_card_48m_score.py","scripts/v42_final_seal_maturity.py")
def expected(w):return [f"{s.TAG}/{w}/cat.receipt.json"]
def active(doc):return {w:v for w,v in doc["dev"].items() if v["planned_fits"]}
def shards(doc):
    wins=active(doc);boxes=lb.split(wins);flat=[x for ws,_ in boxes for x in ws]
    s.need(len(boxes)==5 and len(flat)==len(set(flat))==28 and set(flat)==set(wins) and doc['dev_fits']==840 and doc['stress_fits']==0,"shard ledger")
    return boxes
def runner(vals):
    z=old.runner(vals).replace("scripts.v42_catboost_6w_jobs",ENTRY).replace('for role in ("dev","stress"):','for role in ("dev",):')
    # Only Dev bytes are ever extracted/read by formal Dev workers; the separately census-signed stress never enters training.
    z=z.replace('if ds:\n    need(len(ds)==1,"data archives ambiguous");extract(ds[0],root/"data");base=root/"data/v4_true_t20_native_strict7_v7"',
        'if ds:\n    need(len(ds)==1,"data archives ambiguous")\n    with zipfile.ZipFile(ds[0]) as zz:\n        ns=[k for k in zz.namelist() if k.startswith("v4_true_t20_native_strict7_v7/dev/")]\n        need(ns and all((root/"data"/n).resolve().is_relative_to((root/"data").resolve()) for n in ns),"invalid Dev role archive")\n        for n in ns:zz.extract(n,root/"data")\n    base=root/"data/v4_true_t20_native_strict7_v7"')
    s.need('zz.extract(n,root/"data")' in z and ENTRY in z and 'for role in ("dev",):' in z and "pip install" not in z,"runner source drift")
    compile(z,"runner.py","exec");return z
def write_references(folder,reference):
    folder.mkdir(); inv=reference.parent/"codex_v42_final_convergence_20270103"/"inventory.csv" if not reference.is_dir() else reference/"inventory.csv"
    import pandas as pd
    rows=pd.read_csv(inv);facts={}
    for key,name in [("all15","all15.csv"),("observed6","observed6.csv")]:
        m=rows[rows.file.str.contains("prep_v42_smooth_water_31w_") & rows.file.map(lambda x:Path(x).name==name)]
        s.need(len(m)==1,"missing unambiguous historical reference");e=m.iloc[0];p=Path(e.file)
        s.need(s.sha(p)==e.sha256,"historical reference signature");shutil.copy2(p,folder/name);facts[name]=e.sha256
    for nm in facts:
        df=pd.read_csv(folder/nm);s.need(df.iloc[:,0].astype(str).str.contains('ARM2_B04B_NOSKEW / S7a',regex=False).sum()==1 and
                                          df.iloc[:,0].astype(str).str.contains('ORIG / S7a',regex=False).sum()==1,"historical 15/6 rows unavailable")
    # Fixed V4.0 is a different branch from ORIG (do not relabel ORIG as Slim39F).
    anchor=Path("D:/v4_local_runs/overnight_20270101/wave_b/cells/evaluation_grid")
    shas={"all15.csv":"97dde2a3f5d3a4911cff5220d0a187d5244b89e79944b1767855e23880401f6c",
          "observed6.csv":"ba6928845af4d2f131c8fcb88ae5ff3b5cc132a5b0d03df66bf29f3b0ea9ce13"}
    fixed={}
    for k,v in shas.items():
        s.need(s.sha(anchor/k)==v,"fixed V4.0 signed grid drift")
        shutil.copy2(anchor/k,folder/("fixed-"+k));fixed["fixed-"+k]=v
    tags=dict(fixed_slim39=("Slim39F · 供应商T−20七季",fixed),old_ARM2_S7a=("ARM2_B04B_NOSKEW / S7a",facts),
              old_ORIG=("ORIG / S7a",facts))
    for row,files in tags.values():
        for k in files:
            frame=pd.read_csv(folder/k);s.need(frame.iloc[:,0].eq(row).sum()==1,"wrong historical row/identity: "+row)
    s.write(folder/"reference.json",{k:dict(state="HISTORICAL_NOT_SAME_CLOCK_PROMOTION",row=row,files=f) for k,(row,f) in tags.items()})
def prepare(out,plan,oldlaunch,tools,reference):
    from cloud_pack_and_push import pack_code_zip,write_kaggle_kernel_metadata
    s.need(not out.exists(),"new offline launch only");doc=s.verified_plan(plan);boxes=shards(doc)
    oldrec=s.read(oldlaunch/"launch.ready")
    s.need(all(oldrec["files"][k]==v and s.sha(oldlaunch/"bundle"/k)==v for k,v in old.BLOBS.items()) and
           oldrec["sidecar"]==b.SIDECAR_SHA,"old data package changed")
    # Tree registered in git's index; never upload Git history, private datasets or credentials.
    repo=Path(__file__).resolve().parents[1];out.mkdir(parents=True);d=out/"bundle";d.mkdir();p=out/"plan";p.mkdir()
    for src,dst in [(plan,"plan.json"),(plan.with_suffix(".signed.json"),"plan.signed.json"),(tools/"cloud_transfer_guard.py","cloud_transfer_guard.py")]:
        shutil.copy2(src,p/dst)
    write_references(out/"reference",reference)
    rid="v42seal-"+uuid4().hex[:12];sm=dict(run_id=rid,dev_fits=840,stress_fits=0,total_fits=840,seeds=s.SEEDS,shards={})
    watch=dict(poll_seconds=45,max_transient_errors=4,ram_limit_pct=88,local_jobs={},colab_jobs={},kaggle_jobs={})
    for i,(ws,cost) in enumerate(boxes,1):
        n=f"kg{i}-card";ct=dict(run_id=rid,shard=n,parts={f"p{j:02}":expected(w) for j,w in enumerate(ws,1)})
        s.write(p/(n+".json"),ct);sm["shards"][n]=dict(windows=ws,row_cost=int(cost),planned_fits=len(ws)*30)
        watch["kaggle_jobs"][n]=dict(**ct,acc="acc2",slug=util.OWNER+"/"+rid+"-"+n,hardware="4C CPU",local_dir=str(out/"harvest"/n),expected_total=len(ws))
    for k,h in old.BLOBS.items():
        shutil.copy2(oldlaunch/"bundle"/k,d/k)
        with zipfile.ZipFile(d/k) as z:s.need(z.testzip() is None and s.sha(d/k)==h,"data CRC/SHA")
    pack_code_zip(repo,d/"v42sealcode.zbin")
    # Retain the existing archive import verifier and check every changed module, as packed.
    with zipfile.ZipFile(d/"v42sealcode.zbin") as z:
        s.need(z.testzip() is None and len(z.namelist())==len(set(z.namelist())) and
               all(z.read(k)==(repo/k).read_bytes() for k in CODE) and
               not any(k.endswith((".parquet",".db",".sqlite",".sqlite3",".pkl")) for k in z.namelist()),"data leakage or packed code mismatch")
        with tempfile.TemporaryDirectory() as tmp:
            import os,sys,subprocess
            z.extractall(tmp);dd=Path(tmp);deps=[p for p in os.environ.get("PYTHONPATH","").split(os.pathsep) if Path(p).name=="site-packages"]
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PYTHONPATH=os.pathsep.join([str(dd),str(dd/"code"),str(dd/"model"),*deps]))
            subprocess.run([sys.executable,"-B","-c",f"import {ENTRY} as m;from pathlib import Path;assert Path(m.__file__).resolve().is_relative_to(Path.cwd())"],cwd=tmp,env=env,timeout=60,check=True)
    with zipfile.ZipFile(d/"smoothplan.zbin","w",zipfile.ZIP_DEFLATED) as z:
        for f in sorted(p.iterdir()):z.write(f,f.name)
    bf={f.name:s.sha(f) for f in d.iterdir()}
    for v in bf.values():(d/("sha256_"+v+".txt")).write_text(v,encoding="ascii")
    s.write(d/"dataset-metadata.json",dict(id=util.OWNER+"/"+rid,title=rid,licenses=[{"name":"other"}],isPrivate=True))
    for name in sm["shards"]:
        kd=out/name;write_kaggle_kernel_metadata(kd,owner=util.OWNER,title=rid+"-"+name,code_file="runner.py",dataset_sources=[util.OWNER+"/"+rid,util.DATASET])
        (kd/"runner.py").write_text(runner(dict(RUN_ID=rid,SHARD=name,BUNDLE_NAME="v42sealcode.zbin",BUNDLE_FILES=bf,RAW=util.RAW,SLIM=util.SLIM)),encoding="utf8")
    s.write(out/"plan_summary.json",sm);s.write(out/"watch.json",watch);s.write(out/"watch_probe.json",dict(watch,kaggle_jobs={"kg1-card":watch["kaggle_jobs"]["kg1-card"]}))
    signed={p.relative_to(out).as_posix():s.sha(p) for p in out.rglob("*") if p.is_file()}
    s.write(out/"launch.ready",dict(run_id=rid,plan=s.sha(plan),all_files=signed,bundles=bf,dev=840,stress=0,cloud_calls=0))
    check(out);print("Ready: 840 development fits in 5 CPU lanes, no stress fits admitted, no submissions.")
def check(out):
    rr=s.read(out/"launch.ready");doc=s.verified_plan(out/"plan/plan.json")
    s.need(rr["dev"]==840 and rr["stress"]==0 and rr["plan"]==s.sha(out/"plan/plan.json") and
           all((out/n).resolve().is_relative_to(out.resolve()) and s.sha(out/n)==v for n,v in rr["all_files"].items()),"launch contract drift")
    sm=s.read(out/"plan_summary.json");ws=[w for v in sm["shards"].values() for w in v["windows"]]
    s.need(len(sm["shards"])==5 and len(ws)==28 and set(ws)==set(active(doc)) and sm["run_id"]==rr["run_id"],"wrong dispatch grid")
    return doc
def remote(src,close,missing,plan,contract,dest,working):
    import cloud_transfer_guard as guard
    doc=s.verified_plan(plan);ct=s.read(contract);guard.harvest_contract(ct);s.environment(True)
    s.need(not dest.exists(),"no duplicate remote launch");dest.mkdir(parents=True);(dest/"run_id.txt").write_text(ct["run_id"],encoding="ascii")
    root=dest.parent/"cells";b.init(src,close,missing);print(ct["run_id"],"READY: mounted verified Dev source; CPU dependencies, device and 38F gate",flush=True)
    for i,(pid,names) in enumerate(ct["parts"].items(),1):
        w=names[0].split("/")[1];s.need(names==expected(w) and w in active(doc),"invalid cell")
        s.run(w,doc,root)
        path=root/names[0];rec=b.verify(path.parent,dict(window=w,schema=s.SCHEMA,seeds=s.SEEDS,physical_fits=30,smoke=False))
        zp=dest.parent/(pid+".zip")
        with zipfile.ZipFile(zp,"w",zipfile.ZIP_DEFLATED,allowZip64=True) as z:
            for f in [path,*[path.parent/k for k in rec["files"]]]:z.write(f,f.relative_to(root).as_posix())
        guard.seal_part(zp,dest,ct,pid);print(f"[{time.strftime('%H:%M:%S')}] [{i}/{len(ct['parts'])}] sealed {w}",flush=True)
    guard.seal_summary(dest,ct);export_kaggle(dest,ct,working)
def finish(out):
    import cloud_transfer_guard as guard
    doc=check(out);root=out/"cells";root.mkdir(exist_ok=True)
    for name in s.read(out/"plan_summary.json")["shards"]:
        ct=s.read(out/"plan"/(name+".json"));h=out/"harvest"/name;s.need(guard.verify_harvest(h,ct)==len(ct["parts"]),"incomplete shard")
        for pid,names in ct["parts"].items():
            m=names[0];w=m.split("/")[1];s.need(names==expected(w) and w in active(doc),"invalid member")
            with zipfile.ZipFile(h/f"{name}_{pid}.zip") as z:
                rec=json.loads(z.read(m));s.need(rec["schema"]==s.SCHEMA and rec["seeds"]==s.SEEDS and not rec["smoke"] and rec["physical_fits"]==30 and
                     set(rec["files"])==b.expected_files(s.SEEDS),"incomplete fit")
                fs={(Path(m).parent/k).as_posix():v for k,v in rec["files"].items()};exp=set(fs)|{m}
                s.need(len(z.namelist())==len(exp) and set(z.namelist())==exp and z.testzip() is None,"archive manifest error")
                for n in [*fs,m]:
                    blob=z.read(n);dst=root/n;s.need(dst.resolve().is_relative_to(root.resolve()),"unsafe path")
                    if n!=m:s.need(hashlib.sha256(blob).hexdigest()==fs[n],"member SHA mismatch")
                    if dst.exists():s.need(dst.read_bytes()==blob,"conflicting existing member")
                    else:
                        dst.parent.mkdir(parents=True,exist_ok=True);tmp=dst.with_suffix(dst.suffix+".tmp");tmp.write_bytes(blob);tmp.replace(dst)
    score.score(root,doc,out/"score",baseline_dir=out/"reference")
def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="act",required=True)
    def paths(action,names):
        q=sub.add_parser(action)
        for n in names:q.add_argument("--"+n,type=Path,required=True)
        return q
    paths("prepare",["out","plan","oldlaunch","tools","reference"]);paths("verify",["out"]);paths("finish",["out"])
    paths("remote",["source","close","missing","plan","contract","dest","working"])
    z=paths("start",["out"]);z.add_argument("--phase",choices=["probe","confirmed"],required=True);z.add_argument("--authorize-840-dev-fits-private-upload",action="store_true")
    z.add_argument("--reviewed-probe-log",type=Path)
    x=p.parse_args()
    if x.act=="prepare":prepare(x.out,x.plan,x.oldlaunch,x.tools,x.reference)
    elif x.act=="verify":check(x.out);print("all immutable launch files, parameters and slice contracts verified")
    elif x.act=="remote":remote(x.source,x.close,x.missing,x.plan,x.contract,x.dest,x.working)
    elif x.act=="finish":finish(x.out)
    else:
        check(x.out);s.need(x.authorize_840_dev_fits_private_upload,"formal run not authorized")
        if x.phase=="confirmed":
            import re
            st=s.read(x.out/"submit.json")
            s.need(x.reviewed_probe_log is not None and x.reviewed_probe_log.is_file(),"need actual operator-verified probe log")
            txt=x.reviewed_probe_log.read_text(encoding="utf-8-sig")
            s.need(st["run_id"] in txt and "READY: mounted verified Dev source" in txt and
                   bool(re.search(r"\[1/30\].*seed=42",txt)),"first shard actual mount/fit evidence missing or wrong run")
        util.start(x.out,x.phase)
if __name__=="__main__":main()
