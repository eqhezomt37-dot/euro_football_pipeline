"""Offline prepare and signed five-lane CPU launch for 580 new ARM2 fits only."""
import argparse, json, hashlib, shutil, sys, time, zipfile
from pathlib import Path
from uuid import uuid4
from scripts import v42_smooth_water_31w as m, v42_smooth_water_31w_score as score
from scripts import v42_smooth_water_jobs as old, v4_card_48m_jobs as c
from scripts.v4_sameenv_jobs import export_kaggle

need=c.need;sha=c.sha;read=c.read;write=c.write


def plan_check(doc):
    need(len(doc)==29 and list(doc)[-1]=="freeze" and all(len(x["train_rows"])==2 for x in doc.values()),"bad 29-window plan")


def expected(w):
    return [f"{m.ARM}/{w}/smooth31.receipt.json"]


def remote(src,close,plan,contract,dest,working):
    import cloud_transfer_guard as g
    doc=read(plan);plan_check(doc);ct=read(contract);g.harvest_contract(ct)
    need(not dest.exists(),"fresh sealed output")
    dest.mkdir(parents=True);(dest/"run_id.txt").write_text(ct["run_id"],encoding="ascii")
    root=dest.parent/"cells";m.init(src,close,4)
    for j,(part,rs) in enumerate(ct["parts"].items(),1):
        need(len(rs)==1,"one signed window per part");w=rs[0].split("/")[1];need(rs==expected(w),"wrong arm")
        m.run(src,doc,w,root,m.SEEDS,False,4)
        p=root/rs[0];rec=m.verify(p.parent,dict(window=w,smoke=False,seeds=m.SEEDS,original_fits=0))
        with zipfile.ZipFile(dest.parent/(part+".zip"),"w",zipfile.ZIP_DEFLATED) as z:
            for f in [p]+[p.parent/n for n in rec["files"]]:z.write(f,f.relative_to(root).as_posix())
        g.seal_part(dest.parent/(part+".zip"),dest,ct,part)
        print(f"[{time.strftime('%H:%M:%S')}] [{j}/{len(ct['parts'])}] sealed {part} {w}",flush=True)
    g.seal_summary(dest,ct);export_kaggle(dest,ct,working)


def runner(vals):
    text=old.runner_text(vals).replace("scripts.v42_smooth_water_jobs","scripts.v42_smooth_water_31w_jobs")
    need("scripts.v42_smooth_water_31w_jobs" in text and "root.mkdir(parents=True,exist_ok=True)" in text,"template drift")
    compile(text,"runner.py","exec");return text


def prepare(plan,close,out,tools):
    from cloud_pack_and_push import pack_code_zip,write_kaggle_kernel_metadata
    doc=read(plan);plan_check(doc);need(not out.exists(),"fresh launch")
    need(sha(close)==m.gc.CLOSE and sha(close.parent/"receipt.json")==m.gc.CLOSE_REC,"wrong close")
    out.mkdir(parents=True);bundle=out/"bundle";bundle.mkdir();contracts=out/"plan";contracts.mkdir()
    rid="smooth31-"+uuid4().hex[:12]
    shutil.copy2(plan,contracts/"plan.json");shutil.copy2(tools/"cloud_transfer_guard.py",contracts/"cloud_transfer_guard.py")
    watch=dict(poll_seconds=45,max_transient_errors=4,ram_limit_pct=88,local_jobs={},colab_jobs={},kaggle_jobs={})
    summary=dict(run_id=rid,fit_count=580,orig_fits=0,shards={})
    for i,(ws,cost) in enumerate(old.split(doc),1):
        name=f"kg{i}-card";ct=dict(run_id=rid,shard=name,parts={f"p{j+1:02}":expected(w) for j,w in enumerate(ws)})
        write(contracts/(name+".json"),ct)
        watch["kaggle_jobs"][name]=dict(**ct,acc="acc2",slug=f"{c.OWNER}/{rid}-{name}",hardware="4C CPU",
                                    local_dir=str(out/"harvest"/name),expected_total=len(ws))
        summary["shards"][name]=dict(windows=ws,physical_fits=len(ws)*20,row_cost=cost)
    need(sum(x["physical_fits"] for x in summary["shards"].values())==580,"fit ledger")
    write(out/"plan_summary.json",summary);write(out/"watch.json",watch)
    write(out/"watch_probe.json",dict(watch,kaggle_jobs={"kg1-card":watch["kaggle_jobs"]["kg1-card"]}))
    pack_code_zip(m.BASE,bundle/"smoothcode.zbin",verify_import="scripts.v42_smooth_water_31w")
    with zipfile.ZipFile(bundle/"smoothplan.zbin","w",zipfile.ZIP_DEFLATED) as z:
        for p in contracts.iterdir():z.write(p,p.name)
    with zipfile.ZipFile(bundle/"close.zbin","w",zipfile.ZIP_DEFLATED) as z:
        z.write(close,close.name);z.write(close.parent/"receipt.json","receipt.json")
    bf={p.name:sha(p) for p in bundle.iterdir()}
    for h in bf.values():(bundle/("sha256_"+h+".txt")).write_text(h,encoding="ascii")
    write(bundle/"dataset-metadata.json",dict(id=c.OWNER+"/"+rid,title=rid,licenses=[{"name":"other"}],isPrivate=True))
    for name in summary["shards"]:
        kd=out/name
        write_kaggle_kernel_metadata(kd,owner=c.OWNER,title=rid+"-"+name,code_file="runner.py",dataset_sources=[c.OWNER+"/"+rid,c.DATASET])
        (kd/"runner.py").write_text(runner(dict(RUN_ID=rid,SHARD=name,BUNDLE_NAME="smoothcode.zbin",BUNDLE_FILES=bf,RAW=c.RAW,SLIM=c.SLIM)),encoding="utf8")
    print("OFFLINE ONLY 580 new fits, 0 originals, 0 submitted",flush=True)


def finish(out):
    import cloud_transfer_guard as g
    plan=read(out/"plan/plan.json");summary=read(out/"plan_summary.json");root=out/"cells";root.mkdir(exist_ok=True)
    for name in summary["shards"]:
        ct=read(out/"plan"/(name+".json"));h=out/"harvest"/name
        need(g.verify_harvest(h,ct)==len(ct["parts"]),"unverified harvest")
        for pid,rs in ct["parts"].items():
            with zipfile.ZipFile(h/f"{name}_{pid}.zip") as z:
                allowed=set(rs)
                for member in rs:
                    rec=json.loads(z.read(member));need(not rec["smoke"] and rec["seeds"]==m.SEEDS and rec["original_fits"]==0 and set(rec["files"])==m.files(m.SEEDS),"wrong payload scope")
                    for p,hh in rec["files"].items():
                        n=(Path(member).parent/p).as_posix();need(hashlib.sha256(z.read(n)).hexdigest()==hh,"payload hash");allowed.add(n)
                need(set(z.namelist())==allowed,"ZIP member mismatch")
                for n in sorted(allowed,key=lambda k:k.endswith("receipt.json")):
                    dst=root/n;need(dst.resolve().is_relative_to(root.resolve()),"unsafe path");dst.parent.mkdir(exist_ok=True,parents=True)
                    blob=z.read(n)
                    if dst.exists():need(dst.read_bytes()==blob,"conflicting shard")
                    else:tmp=dst.with_suffix(dst.suffix+".tmp");tmp.write_bytes(blob);tmp.replace(dst)
    score.score(root,plan,out/"score",list(plan),m.SEEDS,False)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="action",required=True)
    q=sub.add_parser("prepare")
    for k in ("plan","close","out","tools"):q.add_argument("--"+k,type=Path,required=True)
    q=sub.add_parser("remote")
    for k in ("source","close","plan","contract","dest","working"):q.add_argument("--"+k,type=Path,required=True)
    q=sub.add_parser("start");q.add_argument("--out",type=Path,required=True);q.add_argument("--phase",choices=["probe","confirmed"],required=True);q.add_argument("--authorize-580-fits-private-upload",action="store_true")
    q=sub.add_parser("finish");q.add_argument("--out",type=Path,required=True)
    x=p.parse_args()
    if x.action=="prepare":prepare(x.plan,x.close,x.out,x.tools)
    elif x.action=="remote":remote(x.source,x.close,x.plan,x.contract,x.dest,x.working)
    elif x.action=="finish":finish(x.out)
    else:
        need(x.authorize_580_fits_private_upload,"AGY explicit authorized launch only");c.start(x.out,x.phase)


if __name__=="__main__":main()

