"""Same-environment paired GC fit. This module never fits a card head or chooses a policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from datetime import datetime, timezone
from importlib.metadata import version
import hashlib
import json
import os
from pathlib import Path
import platform
import re
from tempfile import TemporaryDirectory
import time

from scripts import v4_clean_rebuild_6w as r

np, pd = r.np, r.pd
BASE, ALL, MT, MC, FC = ("Slim39F_GC_sameenv", "AllCorner_GC_sameenv", "MatchedT20_GC_sameenv",
                         "MatchedClose_GC_sameenv", "MatchedFixtureClose_GC_sameenv")
ARMS = (BASE, ALL, MT, MC, FC)
FAMILIES = ("lightgbm", "xgboost")
DEV = "d592d54916e7e7ff1f107bb90a45d8fb7aec31588f24bec328b8deb91f11109f"
STRESS = "4fc857878eff0d773b1ee08fe368b7b154c97f3215bba080af50239c8444e3c8"
CLOSE = "a4ffb7508bec9764378a98ebeafa1797524c8a8019781586bddf82740864d2ef"
CLOSE_REC = "64a96b4cabbc6b948e630ec5116da98350779322b1f207ede54b7375ea720122"
GC = ("goal", "corner")
CK = list(r.EXTRA_KEY)             # Stable opportunity: the number of the line is allowed to change.
KEY = [*r.KEY, "window_id", "partition"]
P = ["base_"+c for c in r.P]
ANCHOR = "Slim39F"
CHALLENGER = "Slim39F_AllCorner_AllClose"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def rb(path):
    return json.loads(Path(path).read_bytes())


def source_guard(root, close):
    src = rb(root/"dev/receipt.json")
    need(r.source_rows_sha(src) == DEV and src["schema"] == r.STRICT, "unexpected strict7_v7 dev")
    need(r.sha(close.parent/"receipt.json") == CLOSE_REC and r.corner_close_receipt(close, src)["files"][close.name] == CLOSE,
         "wrong signed independent Close source")


def init(root, close, threads, device):
    # Full, signed native Dev and full Close features in *all* runs. No Stress loaded here.
    r.worker(str(root), False, threads, device, close_path=str(close), expected_close_sha=CLOSE)
    need(r.source_rows_sha(r.STATE["receipt"]) == DEV, "dev changed during startup")


def digest_rows(frame, cols):
    """Stable row-identity audit, not a credential or a fingerprint of model quality."""
    h = pd.util.hash_pandas_object(frame[cols], index=False).to_numpy(dtype="<u8")
    return hashlib.sha256(h.tobytes()).hexdigest()


def arm_rows(strict, close, scope, arm):
    """Intervene in *training* row support, not in validation. Common = fixture + market + side, not line."""
    need(arm in ARMS and set(strict.mcat) <= set(GC) and not close.empty
         and close.mcat.eq("corner").all() and close.market_key.isin(scope).all(),
         "unexpected GC/Close training family")
    r.check_extra_key(strict)
    r.check_extra_key(close)
    c = strict.loc[strict.market_key.isin(scope)]
    need(c.mcat.eq("corner").all(), "non-corner in replacement scope")
    other = strict.loc[~strict.market_key.isin(scope)]
    a = pd.MultiIndex.from_frame(c[CK])
    b = pd.MultiIndex.from_frame(close[CK])
    ina, inb = a.isin(b), b.isin(a)
    t_ids, c_ids = set(c.match_id.unique()), set(close.match_id.unique())
    common_ids = t_ids & c_ids
    shared_fixture = close.match_id.isin(common_ids)
    # The matched controls have identical keys/ordering, even if line, labels, water, priors and features change.
    side = {BASE: c, ALL: close, MT: c.loc[ina], MC: close.loc[inb], FC: close.loc[shared_fixture]}[arm]
    if arm in (MT, MC):
        need(len(side) == int(ina.sum()) == int(inb.sum()), "paired support diverged")
    # Ordering itself influences histogram/bagged training; neutralize it with the same rule for EVERY arm.
    z = pd.concat([other, side[strict.columns]], ignore_index=True).sort_values(CK, kind="stable").reset_index(drop=True)
    r.check_extra_key(z)
    count = dict(strict_corner=len(c), close_corner=len(close), common_keys=int(ina.sum()),
                 t20_only_keys=int((~ina).sum()), close_only_keys=int((~inb).sum()),
                 common_fixtures=len(common_ids), t20_only_fixtures=len(t_ids-c_ids), close_only_fixtures=len(c_ids-t_ids),
                 extra_keys_on_shared_fixtures=int((~inb & shared_fixture.to_numpy()).sum()),
                 corner_keys_on_new_fixtures=int((~shared_fixture).sum()), unaffected_rows=len(other),
                 strict_prior_rows=len(strict), selected_corner_rows=len(side), train_rows=len(z),
                 training_key_sha=digest_rows(z,CK))
    return z, count


def actual_device(family, model, model_path):
    if family == "xgboost":
        return json.loads(model.save_config())["learner"]["generic_param"]["device"]
    # LightGBM's saved serialized training parameters report the effective native device_type.
    with model_path.open("r",encoding="utf-8") as fd:
        for line in fd:
            if match := re.fullmatch(r"\[device_type: ([^\]]+)\]", line.strip()):
                return match.group(1)
    raise ValueError("missing effective LightGBM device in native serialized model")


def env_record(family, devices, threads, device):
    need(len(devices) == 1, "seed devices differ")
    d = next(iter(devices))
    need((d.split(":")[0] == device if family == "xgboost" else d == "cpu"), "silent device fallback")
    return dict(library=version(family),actual_device=d,threads=threads,python=platform.python_version(),
                numpy=version("numpy"),pandas=version("pandas"),pyarrow=version("pyarrow"),platform=platform.platform(),
                machine=platform.machine(),host=platform.node())


def verify(dest, identity):
    rec=rb(dest/"gc.receipt.json")
    need(all(rec.get(k)==v for k,v in identity.items()), "existing shard conflicts with requested identity")
    expected={f"gc_seed_{s}.parquet" for s in identity["seeds"]}|{r.MODEL_FILE[identity["family"]].format(s) for s in identity["seeds"]}|{f"head_{identity['family']}.json"}
    need(set(rec.get("files",{}))==expected and all((dest/n).is_file() and r.sha(dest/n)==rec["files"][n] for n in expected),
         "existing GC shard incomplete/modified")
    return rec


def fit_window(win, arms, families, seeds, out, smoke):
    state=r.STATE
    if win=="freeze" and "stress" not in state:
        sr=rb(Path(state["source"])/"stress/receipt.json")
        need(r.source_rows_sha(sr)==STRESS and sr["schema"]==r.STRICT and sr["role"]=="stress","wrong frozen Stress source")
        state["stress"],_=r.load_role(state["source"],"stress",False)
    cut,val=r.target_window(state["dev"],win,state.get("stress"))
    z=val.loc[val.mcat.isin(GC)].copy()
    need(not z.empty and set(z.mcat)==set(GC),"missing evaluation GC sector")
    z["window_id"], z["partition"] = win,"evaluation"
    strict = r.split_history(state["dev"],cut,48,GC)
    need(not strict.match_id.isin(val.match_id).any() and not strict.season.eq("2026-27").any(),"strict train/val overlap")
    x=state["close"]
    close=x.loc[x._ready.between(cut-pd.DateOffset(months=48),cut)&x._decision.lt(cut)&~x.match_id.isin(val.match_id)]
    need(not close.empty and close._ready.max()<=cut and close.season.isin(r.DEV_SEASONS).all() and close.kickoff_utc.lt(r.FREEZE).all(),"invalid Close train time")
    need(set(strict)==set(close) and close[strict.columns].dtypes.equals(strict.dtypes),"strict/close schema drift")
    c=r.columns(ANCHOR, strict.columns)
    need(c==r.columns(CHALLENGER,strict.columns) and len(c)==39 and r.plan(ANCHOR)==r.plan(CHALLENGER)
         and (GC,48) in r.plan(ANCHOR) and r.prior_recipe(ANCHOR)==r.prior_recipe(CHALLENGER), "original recipe changed")
    threads,device=state["threads"],state["device"]
    keymeta=z[KEY].copy()
    need(keymeta.match_id.dtype==np.int64 and not keymeta[KEY].isna().any().any() and not keymeta.duplicated().any(),"invalid target prediction keys")
    envs={}; count=0; start=time.monotonic(); budget=len(arms)*len(families)*len(seeds)
    recipe=r.tree_config.semantic(state["cfg"])
    code={n:r.dual.code_sha(f) for n,f in [("entry",__file__),("runner",r.__file__),("recipe",r.recipes.__file__)]}
    def progress(label):
        nonlocal count
        count+=1
        sec=time.monotonic()-start
        print(f"[{r.now()}] [{count}/{budget}] {win} · {label} | 预计剩余 {int(sec*(budget-count)/count)}s",flush=True)
    with ExitStack() as ctx:
        ctx.enter_context(r.threadpool_limits(limits=1,user_api="blas"))
        ctx.enter_context(r.threadpool_limits(limits=threads,user_api="openmp"))
        for arm in arms:
            tr, audit=arm_rows(strict,close,r.recipes.CORNER_CLOSE_ALL,arm)
            for fam in families:
                dest=out/arm/win/fam
                # Same strict empirical prior in both arms. All fits share original recipes, no card model path.
                ident=dict(schema="sameenv.gc.v1",arm=arm,window=win,seeds=seeds,family=fam,source=DEV,
                           close_sha=CLOSE,stress_sha=STRESS if win=="freeze" else None,cutoff=cut.isoformat(),
                           full_fit=not smoke,actual_rounds=2 if smoke else state["cfg"]["models"][fam]["n_estimators"],
                           canonical_order=CK,training_key_sha=audit["training_key_sha"],valid_key_sha=digest_rows(z,KEY),
                           recipe_sha=recipe,code=code,requested_backend=device if fam=="xgboost" else "cpu",requested_threads=threads)
                if dest.exists():
                    rec=verify(dest,ident)
                    # Never mix an existing arm trained in a different installed library or on another host with a new arm.
                    need(rec["audit_env"]==env_record(fam,{rec["audit_env"]["actual_device"]},threads,device),"existing shard environment mismatch")
                    for seed in seeds: progress(f"{arm} · {fam} 已验签复用 {seed}")
                else:
                    dest.parent.mkdir(exist_ok=True,parents=True)
                    with TemporaryDirectory(dir=dest.parent,prefix=".partial-gc-") as temp:
                        stage=Path(temp)/"stage";stage.mkdir()
                        lib_recipe=ANCHOR if arm==BASE else CHALLENGER
                        before=time.monotonic(); k0=count
                        models,hist=r.train_head(tr,c,lib_recipe,seeds,stage,smoke,threads,device,
                            lambda s:progress(arm+" · "+s),cut,only_family=fam,strict_prior=strict)
                        training_sec=time.monotonic()-before
                        need(count-k0==len(seeds) and len(models)==len(seeds),"physical fit count mismatch")
                        devices=set();infer_t=time.monotonic()
                        for seed,(family,model) in zip(seeds,models):
                            need(family==fam,"wrong family in GC artifact")
                            devices.add(actual_device(fam,model,stage/r.MODEL_FILE[fam].format(seed)))
                            p=r.infer([(fam,model)],hist,z,lib_recipe,c,threads)
                            output=keymeta.copy()
                            for j,n in enumerate(P):output[n]=p[:,j]
                            output.to_parquet(stage/f"gc_seed_{seed}.parquet",index=False)
                        env=env_record(fam,devices,threads,device)
                        mem=r.psutil.Process().memory_info()
                        rec=dict(**ident,audit_env=env,physical_fits=len(models),card_fits=0,
                            created_utc=datetime.now(timezone.utc).isoformat(),seasons=sorted(tr.season.unique()),
                            training_latest_ready=tr._ready.max().isoformat(),rows=len(tr),eval_rows=len(z),counts=audit,
                            fit_seconds=round(training_sec,3),infer_seconds=round(time.monotonic()-infer_t,3),
                            process_rss_mib=round(mem.rss/2**20),process_peak_mib=round(mem.peak_wset/2**20) if hasattr(mem,"peak_wset") else None,
                            files={p.name:r.sha(p) for p in sorted(stage.iterdir())})
                        r.write(stage/"gc.receipt.json",rec)
                        stage.rename(dest)  # Same-volume, complete payload first, no moving partial files into public namespace.
                need(fam not in envs or envs[fam]==rec["audit_env"],"two GC arms did not use same environment")
                envs[fam]=rec["audit_env"]
            del tr
    return win,count,time.monotonic()-start


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--train-corner-close-dev",type=Path,required=True)
    p.add_argument("--out-root",type=Path,required=True);p.add_argument("--arms",default=f"{BASE},{ALL}")
    p.add_argument("--windows",required=True);p.add_argument("--seeds",type=r.parse_seeds,required=True)
    p.add_argument("--families",required=True);p.add_argument("--workers",type=int,default=2);p.add_argument("--threads",type=int,default=6)
    p.add_argument("--xgb-device",choices=("auto","cpu","cuda"),default="auto")
    p.add_argument("--smoke",action="store_true",help="real full-fold train/val, 2 boosting rounds; 1 window/seed, never formal evidence")
    a=p.parse_args(argv);root=a.source.resolve();close=a.train_corner_close_dev.resolve();out=a.out_root.resolve()
    families=r.parse_subset(a.families,FAMILIES,"family");arms=r.parse_subset(a.arms,ARMS,"arm")
    need(a.workers>0 and a.threads>0 and not any(out.is_relative_to(x.resolve()) for x in (root,close.parent,r.ROOT,r.MAIN,Path(__file__).parent)),
         "invalid workers/threads or output inside protected path")
    source_guard(root,close)
    wins=r.parse_windows(a.windows,root)
    if not wins:
        print("0 eligible windows; 0 fits",flush=True);return
    need(not a.smoke or len(wins)==len(a.seeds)==1 and len(arms)<=2,"smoke is one window/one seed only")
    total=len(arms)*len(wins)*len(families)*len(a.seeds)
    print(f"GC planned grid {total}; card fits=0; formal={not a.smoke}; windows={wins}; arms={arms}",flush=True)
    args=(root,close,a.threads,a.xgb_device)
    jobs=[(w,arms,families,a.seeds,out,a.smoke) for w in wins]
    begin=time.monotonic()
    def done(i,v):
        sec=time.monotonic()-begin
        print(f"[{r.now()}] [{i}/{len(jobs)}] {v[0]} · 窗双臂已验签 | 已用 {sec:.0f}s | 预计剩余 {sec*(len(jobs)-i)/i:.0f}s",flush=True)
    if a.workers==1:
        init(*args)
        for i,j in enumerate(jobs,1):done(i,fit_window(*j))
    else:
        ex=ProcessPoolExecutor(a.workers,initializer=init,initargs=args)
        try:
            for i,f in enumerate(as_completed([ex.submit(fit_window,*j) for j in jobs]),1):done(i,f.result())
        except BaseException:
            if hasattr(ex,"terminate_workers"):ex.terminate_workers()
            else:
                for proc in list(ex._processes.values()):proc.terminate()
                ex.shutdown(wait=True,cancel_futures=True)
            raise
        else:ex.shutdown(wait=True)


if __name__=="__main__":main()
