"""Offline prepare / explicit AGY launch / verified harvest of card Close-only cells."""
import argparse,hashlib,json,os,shutil,subprocess,sys,time,zipfile
from pathlib import Path
from uuid import uuid4
from scripts import v4_card_close_48m as c,v4_card_48m_jobs as old
from scripts.v4_sameenv_jobs import export_kaggle
need=c.need;read=c.read;sha=c.sha;write=old.write
OWNER=old.OWNER;DATASET=old.DATASET;SEEDS=c.SEEDS

def split(plan):
    changed=[w for w in plan if not plan[w]["shared"]];bins=[[] for _ in range(min(5,len(changed)))];cost=[0]*len(bins)
    for w in sorted(changed,key=lambda w:(-plan[w]["row_cost"],w)):
        i=min(range(len(bins)),key=lambda i:(cost[i],i));bins[i].append(w);cost[i]+=plan[w]["row_cost"]
    return [(sorted(x),n) for x,n in zip(bins,cost)]

def expected(w):return [f"{c.CLOSE}/{w}/{f}/card.receipt.json" for f in c.F]

def validate_plan(p):
    need(len(p)==29 and list(p)[-1]=="freeze" and all(not z["smoke"] and z["shared"]==(z["strict"]==z["close"])
        and z["cells"]==([] if z["shared"] else [c.CLOSE]) and z["strict"]["hist"]==z["close"]["hist"] for z in p.values()),"bad formal census")
    need(len(set(z["close_sha"] for z in p.values()))==1,"sidecar identity changed")
    need(all(set(z["baseline"]["card"])==set(c.F) for z in p.values()),"control missing")

def remote(source,plan,contract,dest,working):
    import cloud_transfer_guard as guard
    ct=read(contract);doc=read(plan);validate_plan(doc);guard.harvest_contract(ct)
    need(not dest.exists(),"fresh remote sealed directory");dest.mkdir(parents=True)
    (dest/"run_id.txt").write_text(ct["run_id"],encoding="ascii")
    root=dest.parent/"cells";root.mkdir(parents=True,exist_ok=True)
    wins=[n for n in dict.fromkeys(x.split("/")[1] for ns in ct["parts"].values() for x in ns)]
    need(all(w in doc and not doc[w]["shared"] for w in wins) and set(sum(ct["parts"].values(),[]))==set(k for w in wins for k in expected(w)),"shard grid mismatch")
    c.init(source,plan.parent/"card_close_dev.parquet",4,False)
    for i,(part,rs) in enumerate(ct["parts"].items(),1):
        w=list(set(x.split("/")[1] for x in rs));need(len(w)==1,"split window");c.run(source,doc,w[0],root,SEEDS,False,4)
        zpath=dest.parent/(part+".zip")
        with zipfile.ZipFile(zpath,"w",zipfile.ZIP_DEFLATED) as z:
            for member in rs:
                p=root/member;rec=c.verify_close(p.parent,{"smoke":False,"seeds":list(SEEDS),"close_sha":doc[w[0]]["close_sha"]})
                for fp in [p]+[p.parent/n for n in rec["files"]]:z.write(fp,fp.relative_to(root).as_posix())
        guard.seal_part(zpath,dest,ct,part)
        print(f"[{time.strftime('%H:%M:%S')}] [{i}/{len(ct['parts'])}] sealed {part} {w[0]}",flush=True)
    guard.seal_summary(dest,ct);export_kaggle(dest,ct,working)

# Same validated mount/unpack/root.mkdir protocol as Card48m. Never upload the old baseline card/GC models.
RUNNER=old.RUNNER.replace("cardplan.zbin","ccplan.zbin").replace("scripts.v4_card_48m_jobs","scripts.v4_card_close_48m_jobs")

def prepare(plan,close,out,tools,smoke_plan=None,smoke_score=None):
    from cloud_pack_and_push import pack_code_zip,write_kaggle_kernel_metadata
    p=read(plan);validate_plan(p);rec=read(close.parent/"receipt.json");digest=sha(close)
    need(rec["training_ready"] and not rec["smoke"] and rec["role"]=="dev" and rec["strict_dev_sha256"]==c.a.DEV and rec["files"]=={close.name:digest} and all(z["close_sha"]==digest for z in p.values()),"wrong sidecar")
    if any(not z["shared"] for z in p.values()):
        need(smoke_plan is not None and smoke_score is not None,"complete-feature smoke proof required")
        sp=read(smoke_plan);sr=read(smoke_score/"receipt.json");need(len(sp)==1 and len(sr["windows"])==1,"bad smoke scope")
        w=sr["windows"][0];need(w!="freeze" and w in p and not p[w]["shared"] and sp[w]["smoke"] and not sp[w]["shared"] and sp[w]["close_sha"]==digest
            and sr["smoke"] and sr["seeds"]==[42] and all(sha(smoke_score/k)==h for k,h in sr["files"].items()),"unverified full-sidecar smoke")
    need(not out.exists(),"fresh attempt");out.mkdir(parents=True)
    const=out/"plan";const.mkdir()
    bundle=out/"bundle";bundle.mkdir()
    runid="cc48-"+uuid4().hex[:12];shutil.copy2(plan,const/"census.json");shutil.copy2(tools/"cloud_transfer_guard.py",const/"cloud_transfer_guard.py")
    watch=dict(poll_seconds=45,max_transient_errors=4,ram_limit_pct=88,local_jobs={},colab_jobs={},kaggle_jobs={})
    shards={};physical=0
    for j,(ws,cost) in enumerate(split(p),1):
        name=f"kg{j}-card";ct=dict(run_id=runid,shard=name,parts={f"p{i+1:02}":expected(w) for i,w in enumerate(ws)})
        write(const/(name+".json"),ct)
        fits=len(ws)*2*len(SEEDS);physical+=fits
        secs=sum(sum(p[w]["baseline"]["card"][f]["seconds"]*p[w]["close"]["rows"]/p[w]["strict"]["rows"] for f in c.F) for w in ws)
        shards[name]=dict(windows=ws,row_cost=cost,physical_fits=fits,est_fit_seconds=round(secs,1))
        watch["kaggle_jobs"][name]=dict(**ct,acc="acc2",slug=f"{OWNER}/{runid}-{name}",hardware="4C CPU",local_dir=str(out/"harvest"/name),expected_total=len(ct["parts"]))
    summary=dict(run_id=runid,fit_count=physical,reused_t20_prediction_windows=sum(z["shared"] for z in p.values()),control_fits=0,gc_fits=0,shards=shards,close_sha=digest)
    write(out/"plan_summary.json",summary);write(out/"watch.json",watch)
    if not shards:
        print("ZERO FIT: all folds identical; directly finish/score; no cloud.");return
    write(out/"watch_probe.json",dict(watch,kaggle_jobs={"kg1-card":watch["kaggle_jobs"]["kg1-card"]}))
    pack_code_zip(c.ROOT,bundle/"cccode.zbin",verify_import="scripts.v4_card_close_48m_jobs")
    # Only signed small card sidecar + receipts and plan. Full strict7_v7 data are independently mounted from existing private dataset.
    with zipfile.ZipFile(bundle/"ccplan.zbin","w",zipfile.ZIP_DEFLATED) as z:
        for fp in const.iterdir():z.write(fp,fp.name)
        z.write(close,"card_close_dev.parquet");z.write(close.parent/"receipt.json","receipt.json")
    bf={x.name:sha(x) for x in bundle.iterdir()}
    for h in bf.values():(bundle/("sha256_"+h+".txt")).write_text(h,encoding="ascii")
    write(bundle/"dataset-metadata.json",dict(id=OWNER+"/"+runid,title=runid,licenses=[{"name":"other"}],isPrivate=True))
    for name in shards:
        kd=out/name;write_kaggle_kernel_metadata(kd,owner=OWNER,title=runid+"-"+name,code_file="runner.py",dataset_sources=[OWNER+"/"+runid,DATASET])
        vals=dict(RUN_ID=runid,SHARD=name,BUNDLE_NAME="cccode.zbin",BUNDLE_FILES=bf,RAW=old.RAW,SLIM=old.SLIM)
        t="\n".join(k+"="+repr(v) for k,v in vals.items())+"\n"+RUNNER
        compile(t,"runner.py","exec");(kd/"runner.py").write_text(t,encoding="utf8")
    print(f"OFFLINE PREPARED {physical} fits; {len(shards)} lanes. No cloud call; size {sum(x.stat().st_size for x in bundle.iterdir())/2**20:.1f} MiB.",flush=True)

def finish(out,card,old_plan,gcroot):
    import cloud_transfer_guard as guard
    plan=read(out/"plan/census.json");summary=read(out/"plan_summary.json");validate_plan(plan)
    need(summary["fit_count"]==sum(not x["shared"] for x in plan.values())*2*len(SEEDS),"changed budget")
    root=out/"cells";root.mkdir(exist_ok=True)
    for name in summary["shards"]:
        ct=read(out/"plan"/(name+".json"));hd=out/"harvest"/name
        need(guard.verify_harvest(hd,ct)==len(ct["parts"]),"incomplete harvest")
        for pid,rs in ct["parts"].items():
            with zipfile.ZipFile(hd/f"{name}_{pid}.zip") as z:
                allowed=set(rs)
                for member in rs:
                    rec=json.loads(z.read(member));need(rec["schema"]=="v42.card-close.v1" and rec["close_sha"]==summary["close_sha"] and set(rec["files"])==c.c.paths(SEEDS,rec["family"]),"wrong payload")
                    for fp,h in rec["files"].items():
                        n=(Path(member).parent/fp).as_posix();need(hashlib.sha256(z.read(n)).hexdigest()==h,"ZIP SHA");allowed.add(n)
                need(set(z.namelist())==allowed,"undeclared member")
                for n in sorted(allowed,key=lambda k:k.endswith("receipt.json")):
                    p=root/n;need(p.resolve().is_relative_to(root.resolve()),"path traversal");p.parent.mkdir(parents=True,exist_ok=True)
                    blob=z.read(n)
                    if p.exists():need(p.read_bytes()==blob,"different duplicate")
                    else:tmp=p.with_suffix(p.suffix+".tmp");tmp.write_bytes(blob);tmp.replace(p)
    c.score.evaluate(root,gcroot,plan,out/"score",list(plan),SEEDS,False,packet_loader=c.loader(card,read(old_plan)),arms=c.ARMS)

def main(argv=None):
    q=argparse.ArgumentParser(description=__doc__);sp=q.add_subparsers(dest="action",required=True)
    p=sp.add_parser("prepare")
    for k in ("plan","close","out","tools"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--smoke-plan",type=Path);p.add_argument("--smoke-score",type=Path)
    p=sp.add_parser("remote")
    for k in ("source","plan","contract","dest","working"):p.add_argument("--"+k,type=Path,required=True)
    p=sp.add_parser("start");p.add_argument("--out",type=Path,required=True);p.add_argument("--phase",choices=("probe","confirmed"),required=True);p.add_argument("--authorize-close-fits-private-upload",action="store_true")
    p=sp.add_parser("finish")
    for k in ("out","card","old-plan","gc"):p.add_argument("--"+k,type=Path,required=True)
    x=q.parse_args(argv)
    if x.action=="prepare":prepare(x.plan,x.close,x.out,x.tools,x.smoke_plan,x.smoke_score)
    elif x.action=="remote":remote(x.source,x.plan,x.contract,x.dest,x.working)
    elif x.action=="start":
        need(x.authorize_close_fits_private_upload,"requires AGY explicit launch");old.start(x.out,x.phase)
    else:finish(x.out,x.card,x.old_plan,x.gc)
if __name__=="__main__":main()
