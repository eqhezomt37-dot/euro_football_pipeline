"""Offline-only template; full signed mixed-only sidecar must bind before any cloud launch."""
import argparse,json,hashlib,shutil,time,zipfile
from pathlib import Path
from uuid import uuid4
from scripts import v42_missing_only_6w as m,v42_missing_only_features as feat,v42_missing_only_6w_score as score
from scripts import v42_smooth_water_jobs as old,v4_card_48m_jobs as c
from scripts.v4_sameenv_jobs import export_kaggle

need=c.need;sha=c.sha;read=c.read;write=c.write


def expected(w):return [f"{arm}/{w}/missing.receipt.json" for arm in m.ARMS]


def windows_plan(source,approx):
    ws=m.windows(source);other=read(approx)
    return {w:dict(train_rows=other[w]["train_rows"]) for w in ws}


def exact_plan(doc):
    need(len(doc)==7 and list(doc)[-1]=="freeze" and all(v["overwrites"]==0 and set(v["arm_rows"])==set(m.ARMS) for v in doc.values()),"bad formal plan")


def template(out,source,close,approx,tools):
    from cloud_pack_and_push import pack_code_zip
    need(not out.exists(),"fresh template");need(sha(close)==m.gc.CLOSE and sha(close.parent/"receipt.json")==m.gc.CLOSE_REC,"close source")
    out.mkdir(parents=True);bundle=out/"bundle";bundle.mkdir();plan=out/"plan";plan.mkdir()
    rid="miss42-"+uuid4().hex[:12]
    pack_code_zip(m.BASE,bundle/"smoothcode.zbin",verify_import="scripts.v42_missing_only_6w")
    with zipfile.ZipFile(bundle/"close.zbin","w",zipfile.ZIP_DEFLATED) as z:
        z.write(close,close.name);z.write(close.parent/"receipt.json","receipt.json")
    shutil.copy2(tools/"cloud_transfer_guard.py",plan/"cloud_transfer_guard.py")
    write(out/"template.json",dict(run_id=rid,state="WAITING_FOR_FULL_MIXED_DEV_SIDECAR",fit_count=112,orig_fits_included=True))
    make_watch(out,rid,windows_plan(source,approx),False)
    print("TEMPLATE ONLY; no launch until signed full mixed replay and bind",flush=True)


def make_watch(out,rid,doc,bound):
    watch=dict(poll_seconds=45,max_transient_errors=4,ram_limit_pct=88,local_jobs={},colab_jobs={},kaggle_jobs={})
    summary=dict(run_id=rid,fit_count=112,bound=bound,shards={})
    cost={w:dict(train_rows=[sum(v["arm_rows"][a]) for a in m.ARMS] if bound else v["train_rows"]) for w,v in doc.items()}
    bins=old.split(cost)
    if "freeze" in bins[0][0]:
        k=next(i for i,b in enumerate(bins) if "freeze" not in b[0]);bins[0],bins[k]=bins[k],bins[0]
    for i,(ws,n) in enumerate(bins,1):
        name=f"kg{i}-card";ct=dict(run_id=rid,shard=name,parts={f"p{j+1:02}":expected(w) for j,w in enumerate(ws)})
        write(out/"plan"/(name+".json"),ct)
        watch["kaggle_jobs"][name]=dict(**ct,acc="acc2",slug=f"{c.OWNER}/{rid}-{name}",hardware="4C CPU",
                local_dir=str(out/"harvest"/name),expected_total=len(ws))
        summary["shards"][name]=dict(windows=ws,physical_fits=len(ws)*16,row_cost=n)
    need(sum(x["physical_fits"] for x in summary["shards"].values())==112,"fit ledger")
    write(out/"plan_summary.json",summary);write(out/"watch.json",watch)
    write(out/"watch_probe.json",dict(watch,kaggle_jobs={"kg1-card":watch["kaggle_jobs"]["kg1-card"]}))
    # A single replacement rail, not an extra duplicated sixth job. ACL on acc2 dataset remains unverified.
    backup=dict(watch["kaggle_jobs"]["kg5-card"],acc="acc1",slug=f"caliyritwagner/{rid}-kg5-card")
    write(out/"watch_acc1.json",dict(watch,kaggle_jobs={"kg5-card":backup}))
    write(out/"watch_mixed.json",dict(watch,kaggle_jobs={**watch["kaggle_jobs"],"kg5-card":backup}))


def runner(vals):
    x=old.runner_text(vals).replace("scripts.v42_smooth_water_jobs","scripts.v42_missing_only_6w_jobs")
    x=x.replace('close=root/"close";extract(b/"close.zbin",close)','close=root/"close";extract(b/"close.zbin",close)\nmissing=root/"missing";extract(b/"missing.zbin",missing)')
    x=x.replace('"--close",str(close/"corner_close_dev.parquet"),','"--close",str(close/"corner_close_dev.parquet"),"--missing",str(missing),')
    need("missing.zbin" in x and '"--missing",str(missing)' in x and "root.mkdir(parents=True,exist_ok=True)" in x,"template drift")
    compile(x,"runner.py","exec");return x


def bind(out,source,close,missing,tools):
    from cloud_pack_and_push import pack_code_zip,write_kaggle_kernel_metadata
    t=read(out/"template.json");need(t["state"]=="WAITING_FOR_FULL_MIXED_DEV_SIDECAR" and not (out/"launch.ready").exists() and not (out/"submit.json").exists(),"already bound/started")
    m.init(source,close,missing,4,False);doc=m.plan(source);exact_plan(doc)
    rid=t["run_id"];write(out/"plan/plan.json",doc);make_watch(out,rid,doc,True)
    plan=out/"plan";bundle=out/"bundle"
    pack_code_zip(m.BASE,bundle/"smoothcode.zbin",verify_import="scripts.v42_missing_only_6w")
    with zipfile.ZipFile(bundle/"smoothplan.zbin","w",zipfile.ZIP_DEFLATED) as z:
        for p in plan.iterdir():z.write(p,p.name)
    rec=read(missing/"receipt.json")
    with zipfile.ZipFile(bundle/"missing.zbin","w",zipfile.ZIP_DEFLATED) as z:
        for name in ["receipt.json",*rec["files"]]:z.write(missing/name,name)
    bf={p.name:sha(p) for p in bundle.iterdir() if p.suffix==".zbin"}
    for h in bf.values():(bundle/("sha256_"+h+".txt")).write_text(h,encoding="ascii")
    write(bundle/"dataset-metadata.json",dict(id=c.OWNER+"/"+rid,title=rid,licenses=[{"name":"other"}],isPrivate=True))
    for name in read(out/"plan_summary.json")["shards"]:
        kd=out/name
        write_kaggle_kernel_metadata(kd,owner=c.OWNER,title=rid+"-"+name,code_file="runner.py",dataset_sources=[c.OWNER+"/"+rid,c.DATASET])
        (kd/"runner.py").write_text(runner(dict(RUN_ID=rid,SHARD=name,BUNDLE_NAME="smoothcode.zbin",BUNDLE_FILES=bf,RAW=c.RAW,SLIM=c.SLIM)),encoding="utf8")
    # Acc1 is a manual replacement option only; check ACL/explicit upload permission before using.
    alt=out/"acc1-kg5-card";write_kaggle_kernel_metadata(alt,owner="caliyritwagner",title=rid+"-kg5-card",code_file="runner.py",
        dataset_sources=["caliyritwagner/"+rid,c.DATASET])
    shutil.copy2(out/"kg5-card/runner.py",alt/"runner.py")
    write(out/"launch.ready",dict(run_id=rid,files=bf,missing_sha=rec["files"][feat.FULL],sidecar=sha(missing/"receipt.json")))
    print("BOUND offline; 112 planned, 0 executed",flush=True)


def remote(src,close,missing,plan,contract,dest,working):
    import cloud_transfer_guard as g
    doc=read(plan);exact_plan(doc);ct=read(contract);g.harvest_contract(ct);need(not dest.exists(),"fresh output")
    dest.mkdir(parents=True);(dest/"run_id.txt").write_text(ct["run_id"],encoding="ascii")
    root=dest.parent/"cells";m.init(src,close,missing,4,False)
    for j,(pid,rs) in enumerate(ct["parts"].items(),1):
        ws={r.split("/")[1] for r in rs};need(len(ws)==1 and rs==expected(next(iter(ws))),"bad paired window")
        w=next(iter(ws));m.run(src,doc,w,root,m.SEEDS,False,4)
        with zipfile.ZipFile(dest.parent/(pid+".zip"),"w",zipfile.ZIP_DEFLATED) as z:
            for name in rs:
                p=root/name;rec=m.verify(p.parent,dict(window=w,smoke=False,seeds=m.SEEDS))
                for q in [p]+[p.parent/n for n in rec["files"]]:z.write(q,q.relative_to(root).as_posix())
        g.seal_part(dest.parent/(pid+".zip"),dest,ct,pid)
        print(f"[{time.strftime('%H:%M:%S')}] [{j}/{len(ct['parts'])}] sealed {pid} {w}",flush=True)
    g.seal_summary(dest,ct);export_kaggle(dest,ct,working)


def finish(out):
    import cloud_transfer_guard as g
    need((out/"launch.ready").is_file(),"not bound");doc=read(out/"plan/plan.json");summary=read(out/"plan_summary.json")
    root=out/"cells";root.mkdir(exist_ok=True)
    for name in summary["shards"]:
        ct=read(out/"plan"/(name+".json"));h=out/"harvest"/name
        need(g.verify_harvest(h,ct)==len(ct["parts"]),"unverified harvest")
        for pid,rs in ct["parts"].items():
            with zipfile.ZipFile(h/f"{name}_{pid}.zip") as z:
                allowed=set(rs)
                for member in rs:
                    rec=json.loads(z.read(member));need(not rec["smoke"] and rec["seeds"]==m.SEEDS and set(rec["files"])==m.files(m.SEEDS),"wrong grid")
                    for k,hh in rec["files"].items():
                        n=(Path(member).parent/k).as_posix();need(hashlib.sha256(z.read(n)).hexdigest()==hh,"payload SHA");allowed.add(n)
                need(set(z.namelist())==allowed,"unexpected blobs")
                for n in sorted(allowed,key=lambda k:k.endswith("receipt.json")):
                    dst=root/n;need(dst.resolve().is_relative_to(root.resolve()),"unsafe path");dst.parent.mkdir(exist_ok=True,parents=True)
                    blob=z.read(n)
                    if dst.exists():need(dst.read_bytes()==blob,"conflicting cell")
                    else:tmp=dst.with_suffix(dst.suffix+".tmp");tmp.write_bytes(blob);tmp.replace(dst)
    score.score(root,doc,list(doc),out/"score",m.SEEDS,False)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="action",required=True)
    q=sub.add_parser("template")
    for k in ("out","source","close","approx","tools"):q.add_argument("--"+k,type=Path,required=True)
    q=sub.add_parser("bind")
    for k in ("out","source","close","missing","tools"):q.add_argument("--"+k,type=Path,required=True)
    q=sub.add_parser("remote")
    for k in ("source","close","missing","plan","contract","dest","working"):q.add_argument("--"+k,type=Path,required=True)
    q=sub.add_parser("start");q.add_argument("--out",type=Path,required=True);q.add_argument("--phase",choices=["probe","confirmed"],required=True);q.add_argument("--authorize-112-fits-private-upload",action="store_true")
    q=sub.add_parser("finish");q.add_argument("--out",type=Path,required=True)
    x=p.parse_args()
    if x.action=="template":template(x.out,x.source,x.close,x.approx,x.tools)
    elif x.action=="bind":bind(x.out,x.source,x.close,x.missing,x.tools)
    elif x.action=="remote":remote(x.source,x.close,x.missing,x.plan,x.contract,x.dest,x.working)
    elif x.action=="finish":finish(x.out)
    else:
        need(x.authorize_112_fits_private_upload and (x.out/"launch.ready").is_file(),"BLOCKED: full mixed sidecar and explicit launch authorization required")
        c.start(x.out,x.phase)


if __name__=="__main__":main()

