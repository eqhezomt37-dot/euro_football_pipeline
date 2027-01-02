"""Offline prepare / owner-operated start / signed harvest for the seven-cell smooth-water test."""
import argparse, json, hashlib, shutil, sys, time, zipfile
from pathlib import Path
from uuid import uuid4
from scripts import v42_smooth_water as s, v42_smooth_water_score as score
from scripts import v4_card_48m_jobs as c
from scripts.v4_sameenv_jobs import export_kaggle

need=c.need;sha=c.sha;read=c.read;write=c.write


def plan_check(doc):
    need(len(doc)==7 and list(doc)[-1]=="freeze" and all(len(x["train_rows"])==2 for x in doc.values()),"bad seven-window plan")


def split(doc):
    # All arms and both model families for a window are indivisible.
    bins=[[] for _ in range(5)];cost=[0]*5
    for w,v in sorted(doc.items(),key=lambda x:(-sum(x[1]["train_rows"]),x[0])):
        i=min(range(5),key=lambda j:(cost[j],j));bins[i].append(w);cost[i]+=sum(v["train_rows"])
    return [(sorted(x),n) for x,n in zip(bins,cost)]


def expected(w):
    return [f"{arm}/{w}/smooth.receipt.json" for arm in s.ARMS]


def remote(src,close,plan,contract,dest,working):
    import cloud_transfer_guard as g
    doc=read(plan);plan_check(doc);ct=read(contract);g.harvest_contract(ct)
    need(not dest.exists(),"fresh sealed output")
    dest.mkdir(parents=True);(dest/"run_id.txt").write_text(ct["run_id"],encoding="ascii")
    root=dest.parent/"cells"; s.init(src,close,4)
    for j,(part,rs) in enumerate(ct["parts"].items(),1):
        ws={n.split("/")[1] for n in rs}
        need(len(ws)==1 and rs==expected(next(iter(ws))),"window/arms split")
        w=next(iter(ws)); s.run(src,doc,w,root,s.SEEDS,False,4)
        zpath=dest.parent/(part+".zip")
        with zipfile.ZipFile(zpath,"w",zipfile.ZIP_DEFLATED) as z:
            for name in rs:
                path=root/name;rec=s.verify(path.parent,{"window":w,"smoke":False,"seeds":s.SEEDS})
                for fp in [path]+[path.parent/n for n in rec["files"]]:
                    z.write(fp,fp.relative_to(root).as_posix())
        g.seal_part(zpath,dest,ct,part)
        print(f"[{time.strftime('%H:%M:%S')}] [{j}/{len(ct['parts'])}] sealed {part} {w}",flush=True)
    g.seal_summary(dest,ct);export_kaggle(dest,ct,working)


def runner_text(vals):
    # Reuse signed data mount and /kaggle/temp safeguards from the already validated card48 launcher.
    text=c.RUNNER
    text=text.replace('pl=root/"plan";extract(b/"cardplan.zbin",pl)',
                      'pl=root/"plan";extract(b/"smoothplan.zbin",pl)\nclose=root/"close";extract(b/"close.zbin",close)')
    text=text.replace('"scripts.v4_card_48m_jobs","remote","--source",str(base),',
                      '"scripts.v42_smooth_water_jobs","remote","--source",str(base),"--close",str(close/"corner_close_dev.parquet"),')
    text=text.replace('pl/"census.json"','pl/"plan.json"')
    need('"scripts.v42_smooth_water_jobs"' in text and 'smoothplan.zbin' in text and 'corner_close_dev.parquet' in text,"upstream launcher template changed")
    text="\n".join(k+"="+repr(v) for k,v in vals.items())+"\n"+text
    compile(text,"runner.py","exec");return text


def prepare(plan,close,out,tools):
    from cloud_pack_and_push import pack_code_zip,write_kaggle_kernel_metadata
    doc=read(plan);plan_check(doc);need(not out.exists(),"fresh launch")
    need(sha(close)==s.gc.CLOSE and sha(close.parent/"receipt.json")==s.gc.CLOSE_REC,"wrong close archive")
    out.mkdir(parents=True);bundle=out/"bundle";bundle.mkdir();contracts=out/"plan";contracts.mkdir()
    rid="smooth42-"+uuid4().hex[:12]
    shutil.copy2(plan,contracts/"plan.json");shutil.copy2(tools/"cloud_transfer_guard.py",contracts/"cloud_transfer_guard.py")
    watch=dict(poll_seconds=45,max_transient_errors=4,ram_limit_pct=88,local_jobs={},colab_jobs={},kaggle_jobs={})
    summary=dict(run_id=rid,fit_count=168,shards={})
    for i,(ws,cost) in enumerate(split(doc),1):
        name=f"kg{i}-card"  # shared start protocol expects first slug kg1-card; names are technical only
        ct=dict(run_id=rid,shard=name,parts={f"p{j+1:02}":expected(w) for j,w in enumerate(ws)})
        write(contracts/(name+".json"),ct)
        watch["kaggle_jobs"][name]=dict(**ct,acc="acc2",slug=f"{c.OWNER}/{rid}-{name}",hardware="4C CPU",
                                    local_dir=str(out/"harvest"/name),expected_total=len(ws))
        summary["shards"][name]=dict(windows=ws,physical_fits=len(ws)*24,row_cost=cost)
    need(sum(x["physical_fits"] for x in summary["shards"].values())==168,"fit ledger")
    write(out/"plan_summary.json",summary);write(out/"watch.json",watch)
    write(out/"watch_probe.json",dict(watch,kaggle_jobs={"kg1-card":watch["kaggle_jobs"]["kg1-card"]}))
    pack_code_zip(s.BASE,bundle/"smoothcode.zbin",verify_import="scripts.v42_smooth_water")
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
        (kd/"runner.py").write_text(runner_text(dict(RUN_ID=rid,SHARD=name,BUNDLE_NAME="smoothcode.zbin",BUNDLE_FILES=bf,RAW=c.RAW,SLIM=c.SLIM)),encoding="utf8")
    print("OFFLINE ONLY 168 planned fits, 0 submitted",flush=True)


def finish(out):
    import cloud_transfer_guard as g
    plan=read(out/"plan/plan.json");summary=read(out/"plan_summary.json");root=out/"cells";root.mkdir(exist_ok=True)
    # First all five summaries must be valid; then import only exact declared ZIP member set.
    for name in summary["shards"]:
        ct=read(out/"plan"/(name+".json"));h=out/"harvest"/name
        need(g.verify_harvest(h,ct)==len(ct["parts"]),"unverified harvest")
        for pid,rs in ct["parts"].items():
            with zipfile.ZipFile(h/f"{name}_{pid}.zip") as z:
                allowed=set(rs)
                for member in rs:
                    rec=json.loads(z.read(member));need(rec["smoke"] is False and rec["seeds"]==s.SEEDS,"wrong scope")
                    for p,hh in rec["files"].items():
                        n=(Path(member).parent/p).as_posix();need(hashlib.sha256(z.read(n)).hexdigest()==hh,"payload hash");allowed.add(n)
                need(set(z.namelist())==allowed,"archive member mismatch")
                for n in sorted(allowed,key=lambda k:k.endswith("receipt.json")):
                    dst=root/n;need(dst.resolve().is_relative_to(root.resolve()),"archive traversal")
                    dst.parent.mkdir(exist_ok=True,parents=True);blob=z.read(n)
                    if dst.exists():need(dst.read_bytes()==blob,"stale/different shard")
                    else:tmp=dst.with_suffix(dst.suffix+".tmp");tmp.write_bytes(blob);tmp.replace(dst)
    score.score(root,plan,out/"score",list(plan),s.SEEDS,False)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="action",required=True)
    q=sub.add_parser("prepare")
    for k in ("plan","close","out","tools"):q.add_argument("--"+k,type=Path,required=True)
    q=sub.add_parser("remote")
    for k in ("source","close","plan","contract","dest","working"):q.add_argument("--"+k,type=Path,required=True)
    q=sub.add_parser("start");q.add_argument("--out",type=Path,required=True);q.add_argument("--phase",choices=["probe","confirmed"],required=True);q.add_argument("--authorize-168-fits-private-upload",action="store_true")
    q=sub.add_parser("finish");q.add_argument("--out",type=Path,required=True)
    v=p.parse_args()
    if v.action=="prepare":prepare(v.plan,v.close,v.out,v.tools)
    elif v.action=="remote":remote(v.source,v.close,v.plan,v.contract,v.dest,v.working)
    elif v.action=="finish":finish(v.out)
    else:
        need(v.authorize_168_fits_private_upload,"AGY explicit authorized launch only")
        c.start(v.out,v.phase)


if __name__=="__main__":main()

