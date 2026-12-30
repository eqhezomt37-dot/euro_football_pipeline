"""Windowed historical Dev-only goal/corner specialists; same model as the frozen card head."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits

from products.policy import _batch_live_replay
from scripts import v4_cards_stress_head as head
from scripts import v4_live_dual_devonly as d
from scripts import v4_live_policy_deepdive as deep
from scripts.v34_phase1a_train import WINDOWS as SIX

c, a, s, rt = d.c, d.a, d.s, head.original
p, b4 = deep.p, d.b4
MARKETS = ("goal", "corner")


def require(cond, message):
    if not cond:
        raise ValueError(message)


def fingerprint():
    files = [Path(x.__file__) for x in (rt, rt.cd, b4, d, c)]
    return dict(dev_sha=c.DEV_SHA, config=rt.cd.CFG_SHA, seed=42, recipe=rt.XGB_REG,
                trainer={x.name:d.code_sha(x) for x in files}, runner=d.code_sha(__file__))


def dev(windows):
    f, rec = c.t.verified_dev(c.t.OUT)
    require(rec["dev_sha"] == c.DEV_SHA, "unexpected training source")
    c.valid_source(f)
    cfg = b4.base.load_config(c.CODE_ROOT/"configs/research_base_v1.yaml")
    require(b4.base.semantic(cfg) == rt.cd.CFG_SHA, "config changed")
    cols = list(cfg["tracks"]["big5_live"]["full_features"])
    require(len(cols) == len(set(cols)) == 54, "feature identity changed")
    f = b4.base.prepare(f, "big5_live", cfg, allow_m008_floor_proxy=True)
    plan = {w:(ti, vi) for w,ti,vi in b4.base.windows(f, cfg, 0)}
    require(tuple(plan) == d.WINDOWS and set(windows) <= set(plan), "unknown windows")
    f, _ = d.drop_negative_total_rows(f)
    return f, plan, cols, cfg


def evaluate_probs(prob, mask, u):
    prob=np.asarray(prob, dtype=np.float64); u=np.asarray(u)
    legal=(np.asarray(mask, dtype=np.int64)[:,None] & (1 << np.arange(5))) != 0
    require(len(u) and prob.shape == legal.shape and np.isin(u,a.UNIT).all() and
            np.isfinite(prob).all() and (prob>=0).all() and not prob[~legal].any()
            and np.allclose(prob.sum(1),1,rtol=0,atol=1e-12), "nonlegal or unnormalized")
    y=np.searchsorted(a.UNIT,u)
    require(legal[np.arange(len(y)),y].all(), "impossible outcome")
    return dict(n=len(y), log_loss=float(-np.log(np.clip(prob[np.arange(len(y)),y],1e-15,1)).mean()),
                brier=float(((prob-np.eye(5)[y])**2).sum(1).mean()))


def causal(tr, va, w):
    cut=min(pd.Timestamp(w[-7:]+"-01",tz="UTC"),va._decision.min())
    require(len(tr)>0 and len(va)>0 and tr._ready.lt(cut).all() and
            tr._decision.lt(cut).all() and not set(tr.match_id).intersection(va.match_id)
            and va.season.eq(w[:7]).all() and va._decision.ge(cut).all()
            and va.kickoff_utc.dt.strftime("%Y-%m").eq(w[-7:]).all(), "not causal")
    return cut


def partition(out, market, w):
    return out/"partitions"/market/w


def checked(path, ident, market, w):
    rec=json.loads((path/"receipt.json").read_bytes())
    require(rec["identity"]==ident and rec["window"]==w and rec["market"]==market and
            rec["physical_fits"]==4 and rec["illegal_mass"]==0 and
            a.sha(path/"predictions.parquet")==rec["prediction_sha256"], "stale/corrupt trial")
    return rec


def fit_market(market,windows,src,plan,cols,cfg,out,ident,threads):
    missing=[]
    for w in windows:
        dest=partition(out,market,w)
        if dest.exists(): checked(dest,ident,market,w)
        else: missing.append(w)
    if not missing: return
    ix=np.unique(np.concatenate([v for w in missing for v in plan[w]]))
    raw=src.loc[src.index.isin(ix)&src.mcat.eq(market)]
    # Input-only quote pairing & market geometry are local to fixture + decision, no labels/fitted transform.
    start=time.perf_counter()
    g=b4.enrich(b4.contract_quotes(raw),"B04_B_5state_init_score")
    require(g.index.equals(raw.index),"row index drift in quote construction")
    print(f"{market} shared quote features {len(g)} rows {time.perf_counter()-start:.1f}s",flush=True)
    for i,w in enumerate(missing,1):
        t=time.perf_counter(); ti,vi=plan[w]
        tr,va=(g.loc[idx[idx.isin(g.index)]] for idx in (pd.Index(ti),pd.Index(vi)))
        cut=causal(tr,va,w)
        with threadpool_limits(limits=1,user_api="blas"), threadpool_limits(limits=threads,user_api="openmp"), d.tree_threads(threads):
            prior,_=rt.cd.smooth(tr,va,cols)
            pred,folds=rt.predict_pair(tr,va,cols,cfg,prior,(rt.XGB,))
        require(len(folds)==2 and all(pd.Timestamp(f["max_ready"])<pd.Timestamp(f["first_held"]) for f in folds),"inner fold leak")
        prob=pred[rt.XGB]; mask=b4.geometry(va)[2]; evaluate_probs(prob,mask,va.unit)
        q=va[s.KEY+[k for k in c.FIELDS if k!="legal_mask"]].copy()
        q["window_id"]=w;q["legal_mask"]=mask;q[a.P5]=prob
        rec=dict(identity=ident,window=w,market=market,physical_fits=4,maturity_folds=folds,
                 validation_cutoff_utc=cut.isoformat(),max_train_ready_utc=tr._ready.max().isoformat(),
                 rows=len(va),train_rows=len(tr),feature_order=cols,threads=threads,illegal_mass=0,
                 seconds=time.perf_counter()-t,peak_mib=rt.cd.t.strict_peak_mib(psutil.Process()))
        dest=partition(out,market,w);dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stage=Path(tmp)/"complete";stage.mkdir(); q.to_parquet(stage/"predictions.parquet",index=False)
            rec["prediction_sha256"]=a.sha(stage/"predictions.parquet")
            (stage/"receipt.json").write_text(json.dumps(rec,indent=2),"utf-8");stage.rename(dest)
        print(f"[{i}/{len(missing)}] {market} {w} n={len(va)} fit=4 {rec['seconds']:.1f}s ETA={(time.perf_counter()-start)*(len(missing)-i)/i:.0f}s",flush=True)


def paired(source,trial):
    require(c.agreement(trial,source)["exact"], "mother pool, clock, odds, labels or geometry differ")
    return trial.set_index(s.KEY,verify_integrity=True).reindex(pd.MultiIndex.from_frame(source[s.KEY]))[a.P5].to_numpy()


def replace(base,windows,markets,out,ident):
    prob=base[[a.X+"_"+n for n in a.P5]].to_numpy(copy=True)
    ids={}; rows=[]
    for m in markets:
        slices=[]
        for w in windows:
            dest=partition(out,m,w); rec=checked(dest,ident,m,w);ids[m+"/"+w]=rec["prediction_sha256"]
            trial=pd.read_parquet(dest/"predictions.parquet"); mask=(base.window_id.eq(w)&base.mcat.eq(m)).to_numpy()
            x=base.loc[mask]; new=paired(x,trial); prob[mask]=new
            require(len(x)==rec["rows"],"partition row count")
            slices.append((x,new))
        for window,parts in [(w,[v]) for w,v in zip(windows,slices)]+[("TOTAL",slices)]:
            x=pd.concat([v[0] for v in parts]);new=np.concatenate([v[1] for v in parts])
            for scope,valid in [("all",np.ones(len(x),bool)),("observed_only", x.price_origin.eq("observed").to_numpy())]:
                for arm,matrix in [("signed_dual",x[a.P5].to_numpy()),("residual",new)]:
                    if valid.any():rows.append(dict(market=m,window=window,scope=scope,arm=arm,**evaluate_probs(matrix[valid],x.legal_mask[valid],x.unit[valid])))
    return prob,ids,rows


def pick(g,prob,windows,scope):
    take=np.ones(len(g),bool) if scope=="all" else g.price_origin.eq("observed").to_numpy()
    x=g.loc[take]; v=prob[take]; frame=x[deep._input_fields(x)].assign(ev_unit=v@a.UNIT,rowid=x.index.to_numpy(np.int64))
    frame[a.P5]=v
    cell=(60,.70,None)
    z=_batch_live_replay(frame,ev_floor=.06,water_min=.70,cells=[cell],cap_mode="ratio",cap_ratio=.30,mirror_sym=True)[cell][0]
    z=g.loc[z.rowid.to_numpy(np.int64)]
    require(not z.match_id.duplicated().any() and (scope=="all" or z.price_origin.eq("observed").all()),"invalid policy cohort")
    return z[z.window_id.isin(windows)]


def tables_from_partitions(g,windows,markets,partdir,ident,legacy,out):
    ids={};metrics=[]; policy=[];seasons=[]
    alternatives=[()]+[(m,) for m in markets]+([tuple(markets)] if len(markets)>1 else [])
    for subset in alternatives:
        prob,sub,hits=replace(g,windows,subset,partdir,ident)
        ids.update(sub)
        if len(subset)==1:metrics+=hits
        arm="card+mirror"+("+"+"+".join(subset) if subset else "")
        for scope in ("all","observed_only"):
            z=pick(g,prob,windows,scope);summary=p.stats(z)
            # Weekly denominator: distinct calendar (ISO year,week) in the opportunity universe.
            universe=g.loc[g.window_id.isin(windows)]
            if scope=="observed_only":universe=universe.loc[universe.price_origin.eq("observed")]
            weeks=len(pd.to_datetime(universe.sales_day).dt.isocalendar()[["year","week"]].drop_duplicates())
            by=p.periods(z,s.DEV)
            def mix(vals):
                return " / ".join(f"{100*n/len(z):.1f}%" if len(z) else "0%" for n in vals)
            vec=[arm,len(z),len(z)/weeks,mix(x["n"] for x in by.values()),
                 " / ".join(f"{x['pure']:+.1f}" for x in by.values()),mix(summary["market"]),summary["odds"],
                 100*summary["unb"],100*summary["hit"] if summary["hit"] is not None else None,
                 summary["pure"],summary["dd"],summary["w"],100*summary["roi"],f"{summary['loss']} / {summary['days']}","未测：专头未冻结"]
            policy.append((scope,vec))
            for season,val in by.items():seasons.append(dict(arm=arm,scope=scope,season=season,**val))
    out.mkdir(exist_ok=True,parents=True)
    names=["方案","单数","周均","分季占比","分季纯单位","球角牌占比","均水","不败率%","去走胜率%","纯单位","纯单位回撤","实水净收益","实水ROI%","连黑/连亏日","26-27"]
    for scope in ["all","observed_only"]:
        vals=[v for k,v in policy if k==scope]
        if legacy is not None and tuple(windows)==tuple(SIX):
            file=legacy/("h2h_6w_all.csv" if scope=="all" else "h2h_6w_obs.csv")
            ref=pd.read_csv(file,encoding="utf-8-sig").iloc[0].tolist()
            require(len(ref)==15 and "V3.4" in str(ref[0]),"wrong V34 reference")
            ref[0]=str(ref[0])+" | 原生规则时钟、非共同选单";vals.insert(0,ref);ids["historical_"+scope]=a.sha(file)
        tab=pd.DataFrame(vals, columns=names)
        if scope=="observed_only":
            tab=tab[["方案","单数","不败率%","纯单位","实水净收益","实水ROI%"]]
        tab.to_csv(out/(scope+".csv"),index=False,encoding="utf-8-sig")
    pd.DataFrame(metrics).to_csv(out/"probability_metrics.csv",index=False)
    pd.DataFrame(seasons).to_csv(out/"seasons.csv",index=False)
    return ids


def main(argv=None):
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument("--output",type=Path,required=True);ap.add_argument("--legacy-dir",type=Path)
    ap.add_argument("--mode",choices=["fit","report","both"],default="both")
    ap.add_argument("--windows",choices=["smoke","six","31"],default="six")
    ap.add_argument("--market",choices=[*MARKETS,"both"],default="both")
    ap.add_argument("--threads",type=int,choices=range(1,4),default=3)
    args=ap.parse_args(argv);start=time.perf_counter(); out=args.output.resolve()
    protected=[(a.BASE).resolve(), c.CODE_ROOT.resolve()]
    require(not any(out==p0 or out.is_relative_to(p0) for p0 in protected),"write outside input/worktree only")
    windows=list({"smoke":SIX[:1],"six":SIX,"31":d.WINDOWS}[args.windows])
    markets=list(MARKETS) if args.market=="both" else [args.market]
    ident=fingerprint();missing=[(m,w) for m in markets for w in windows if not partition(out,m,w).exists()]
    if args.mode!="report" and missing:
        print(f"[0/{len(missing)}] 读取已签开发包；单市场固定配方，不调参",flush=True)
        f,plan,cols,cfg=dev(windows)
        for m in markets:fit_market(m,windows,f,plan,cols,cfg,out,ident,args.threads)
        del f
    if args.mode!="fit":
        g,_,refs=deep.authorized_source("aligned_v2")
        rep=out/("report_"+args.windows+"_"+args.market);rep.mkdir(exist_ok=True,parents=True)
        ids=tables_from_partitions(g,windows,markets,out,ident,args.legacy_dir,rep)
        manifest=d.DEST/"frozen_d/manifest.json"
        meta=dict(windows=windows,markets=markets,physical_fits_archived=len(markets)*len(windows)*4,
                  new_completed_fits=0 if args.mode=="report" else len(missing)*4,
                  elapsed_seconds=time.perf_counter()-start,peak_mib=rt.cd.t.strict_peak_mib(psutil.Process()),
                  identity=ident,comparison=refs,hashes=ids,exposure_for_fit_or_selection=0,
                  frozen_general_manifest_present=manifest.is_file(),
                  stress="candidate specialists not frozen; no comparable frozen specialist stress results",
                  history="full31 baseline outside trial windows; genuine mature history, hybrid counterfactual when six windows")
        (rep/"receipt.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False),"utf-8")
        print(f"完成报告 {rep} | {meta['elapsed_seconds']:.1f}s",flush=True)


if __name__=="__main__":
    main()
