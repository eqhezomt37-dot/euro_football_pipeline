"""Zero-fit decision packet, two independently calibrated arms on identical keyed model tensors."""
from __future__ import annotations
import argparse, hashlib, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from scripts import v42_final_seal as s,v42_catboost_6w as b,v42_smooth_water_31w_score as rails
from scripts import v42_smooth_water_score as diag,v4_card_48m_score as cal
from scripts import v4_clean_rebuild_6w as r,v4_sameenv_anchor as a

MIX={"dual":b.FAMILIES[:2],"triple":b.FAMILIES}
LABEL={"A_EB":"S4"}
POOLS=("all","observed_only")
need=a.need
def cell(path,w,doc,smoke):
    seeds=[42] if smoke else s.SEEDS;spec=doc["dev"][w]
    need(spec["planned_fits"]==30,"unexpected cell")
    proof=dict(schema=s.SCHEMA,window=w,source=a.DEV,stress_sha=None,seeds=seeds,smoke=smoke,
               rounds=2 if smoke else 400,physical_fits=6*len(seeds),columns=s.COLS,recipe_sha=s.RECIPE,
               missing_receipt=b.SIDECAR_SHA,plan_sha=s.digest(doc["dev"]),scenarios=b.SCEN,
               trainer_code=r.dual.code_sha(b.__file__),seal_code=r.dual.code_sha(s.__file__),priors=dict.fromkeys(b.FAMILIES,r.THEORY))
    rec=b.verify(path,proof)
    need(all(rec["fold"].get(k)==v for k,v in spec.items()) and rec["fold"]["overwrites"]==0,"fold signature changed")
    for head,i in zip(rec["audit"],range(2)):
        need(head["rows_sha"]==rec["fold"]["train_key_sha"][i] and head["rows"]==spec["train_rows"][i] and
             set(head["train_seasons"])<=r.DEV_SEASONS and pd.Timestamp(head["latest_ready"])<=pd.Timestamp(spec["cutoff"]),"train scope")
        for fam in b.FAMILIES:
            env=head["families"][fam]["cpu_env"];need(env["actual_device"]=="cpu" and env["threads"]==4,"wrong runtime")
    q=pd.read_parquet(path/"metadata.parquet");a.keycheck(q)
    need(b.gc.digest_rows(q,a.K)==rec["val_sha"] and q.window_id.eq(w).all() and q.partition.eq("evaluation").all() and
         q.quote_time.le(q.decision_at).all() and q.decision_at.eq(q.kickoff_utc-pd.Timedelta(minutes=20)).all() and
         q.season.eq(w[:7]).all() and q.decision_at.ge(pd.Timestamp(spec["cutoff"])).all(),"same key/clock failed")
    means={}
    for fam in b.FAMILIES:
        pieces=[]
        for seed in seeds:
            arr=np.load(path/f"{fam}-{seed}.npy",allow_pickle=False)
            need(arr.dtype==np.float64 and arr.shape==(7,len(q),5),"invalid native probabilities")
            for p in arr:a.legal(p,q.legal_mask)
            pieces.append(arr)
        means[fam]=np.mean(pieces,axis=0)
    return q,means,rec

def score_values(q,mode):
    if mode=="nb":return q.pnb
    if mode=="S7a":return q.E_NB+.5*q.E_U
    return q.ev_unit
def stats(q):
    n=len(q);win=int(q.unit.gt(0).sum());loss=int(q.unit.lt(0).sum());push=n-win-loss
    return dict(n=n,red=win,black=loss,push=push,U=float(q.unit.sum()),W=float(q.pnl_w.sum()),
                unbeaten=(win+push)/n if n else np.nan,win_no_push=win/(win+loss) if win+loss else np.nan)
def strict_top(q,pool):
    z=q if pool=="all" else q[q.true_observed]
    for mode in ("ev_unit","nb","S7a"):
        f=z.assign(_score=score_values(z,mode)).sort_values(["_score","match_id","opportunity_key"],
                ascending=[False,True,True],kind="stable").drop_duplicates("match_id")
        for season,g in f.groupby("season"):
            for frac in (.1,.3,1.):
                k=int(len(g)*frac);yield dict(pool=pool,mode=mode,season=season,frac=frac,universe=len(g),k=k,**stats(g.head(k)))
def swap_tables(old,new):
    i=pd.MultiIndex.from_frame(old[a.K]);j=pd.MultiIndex.from_frame(new[a.K])
    return {"exit":stats(old[~i.isin(j)]),"enter":stats(new[~j.isin(i)]),"both":stats(old[i.isin(j)])}
def locked(q,h):
    need(len(q)==len(h) and q.match_id.nunique()==len(q),"invalid locked list")
    h=np.asarray(h,dtype=float);yes=np.isfinite(h)&(h>=.70)
    out=q.loc[yes].copy();out["pnl_w"]=r.settlement_pnl(out.unit,h[yes])
    return out,int((~yes).sum())
def jitter_cuts(q,raw,scene,history,rail):
    x=raw.copy()
    x[r.P]=x[[scene+"_"+p for p in r.P]].to_numpy()
    x[a.P]=x[r.P].to_numpy();x['base_hk']=x[scene+"_hk"]
    x,f=rails.raw(x);x,co=cal.apply(x,f,history,"dev",month_cutoff=s.cut)
    return x,f,co
def selections(x,f,pool,rail):
    cx,_,_,_=rails.ctx(x,f,pool,rail)
    return rails.pick(x,f,pool,rail)[0] if cx.waves is not None else x.iloc[:0].copy()
def strata(q):
    rr=[]
    for market in ("goal","corner","card"):
        z=q[q.mcat.eq(market)]
        for origin,sub in (("all",z),("observed",z[z.true_observed]),("derived",z[~z.true_observed])):
            rr.append(dict(market=market,origin=origin,**stats(sub)))
    return rr
def per_rail(args):
    root,rail=map(str,args);root=Path(root);dest=root/rail;dest.mkdir()
    orders={};res={n:[] for n in ("all15","observed6","proper","topk","jitter","exec_locked","nine_slices","periods","swaps","paired_week_ci","curvature","proper_ci","drift")}
    probs={};books=[];coefs=[];cal_hash={}
    for arm in MIX:
        raw=pd.read_parquet(root/(arm+".parquet")).reset_index(drop=True);a.keycheck(raw)
        need(set(raw.season)<=r.DEV_SEASONS and not raw.window_id.eq("freeze").any(),"stress forbidden in Dev scoring")
        q,f=rails.raw(raw);hist,_,_=cal.priors(q,f)
        need(hist.decision_at.lt(hist.kickoff_utc).all(),"in-sample history clock")
        q,co=cal.apply(q,f,hist,"dev",month_cutoff=s.cut);coefs.append(co.assign(arm=arm));cal_hash[arm]=b.gc.digest_rows(co,list(co))
        dates=pd.to_datetime(q.sales_day).dt.to_period("W-SUN")
        if rail=="S7a":
            res["proper"] += list(diag.probability(q,f,arm,"dev"))
            res["curvature"] += list(diag.curvature_rows(raw,f,arm,"dev"))
            y=np.eye(5)[np.searchsorted(r.U,q.unit)];p=f[r.P].to_numpy()
            probs[arm]=(q[a.K].reset_index(drop=True),dates,((p-y)**2).sum(1),((p.cumsum(1)[:,:4]-y.cumsum(1)[:,:4])**2).mean(1))
        for pool in POOLS:
            pp=selections(q,f,pool,rail); orders[arm,pool]=pp
            books.append(pp.assign(arm=arm,pool=pool))
            subset=q if pool=="all" else q[q.true_observed]
            weeks=pd.PeriodIndex(pd.to_datetime(subset.sales_day).dt.to_period("W-SUN").unique()).sort_values()
            row=r.guard.row15(arm+" / "+LABEL.get(rail,rail),pp,len(weeks),"HOLD：压力成熟/版本证据不足")
            if pool=="all":res["all15"].append(row)
            else:res["observed6"].append(dict(zip(r.report.OBS,[row[k] for k in ("方案 / 版本","注数","不败率","纯 unit","实水 PnL","实际 ROI")])))
            meta=dict(arm=arm,pool=pool)
            for sk,col in (("season","season"),("month","window_id")):
                for label,g in pp.groupby(col):
                    res["periods"].append(dict(**meta,period_kind=sk,period=label,**stats(g)))
            res["nine_slices"] += [dict(**meta,**v) for v in strata(pp)]
            if rail=="S7a":
                res["topk"] += [dict(arm=arm,**v) for v in strict_top(q,pool)]
                for dim in ("league","mcat","market_key","price_origin","side_tag","season"):
                    for key,g in pp.groupby(["season",dim] if dim!="season" else ["season"],observed=True):
                        res["drift"].append(dict(**meta,dimension=dim,level=str(key),**stats(g)))
            if arm=="triple":
                base=orders["dual",pool];draw=np.random.default_rng(42).integers(0,len(weeks),(5000,len(weeks)))
                res["paired_week_ci"] += [dict(pool=pool,**rr) for rr in cal.ci_pair(base,pp,weeks,draw)]
                res["swaps"] += [dict(pool=pool,direction=k,**rr) for k,rr in swap_tables(base,pp).items()]
        for sc in b.SCEN:
            if sc=="base":sx,sf=q,f
            else:sx,sf,_=jitter_cuts(q,raw,sc,hist,rail)
            for pool in POOLS:
                pp=orders[arm,pool]
                post=pp if sc=="base" else selections(sx,sf,pool,rail)
                changes=swap_tables(pp,post);filt,refusals=locked(pp,pp[sc+"_hk"])
                res["jitter"].append(dict(arm=arm,pool=pool,scenario=sc,base_n=len(pp),new_n=len(post),entered=changes["enter"]["n"],
                    lost=changes["exit"]["n"],replacement_rate=changes["exit"]["n"]/len(pp) if len(pp) else np.nan))
                res["exec_locked"].append(dict(arm=arm,pool=pool,scenario=sc,rejected=refusals,substitutions=0,
                    quote_kind="signed counterfactual price shock; NOT actual fill",**stats(filt)))
    if rail=="S7a":
        x,y=probs['dual'],probs['triple'];need(x[0].equals(y[0]) and x[1].equals(y[1]),"proper-score pairs differ")
        for metric,i in [('brier',2),('rps',3)]:
            g=pd.DataFrame(dict(w=x[1],v=y[i]-x[i])).groupby('w').v.agg(['sum','count']).to_numpy()
            dr=np.random.default_rng(42).integers(0,len(g),(5000,len(g)));v=g[dr].sum(1)
            lo,hi=np.quantile(v[:,0]/v[:,1],[.025,.975]);res['proper_ci'].append(dict(metric=metric,n=len(x[0]),delta=float(g[:,0].sum()/g[:,1].sum()),lo95=lo,hi95=hi,B=5000))
        k=pd.DataFrame(res["topk"]).pivot(index=["pool","mode","season","frac"],columns="arm",values="k")
        need(k.dual.equals(k.triple),"unequal Top-K")
    pd.concat(books,ignore_index=True).to_parquet(dest/"picks.parquet",index=False)
    pd.concat(coefs,ignore_index=True).to_csv(dest/"eb_coefficients.csv",index=False)
    for name,vals in res.items():
        if vals:pd.DataFrame(vals).to_csv(dest/(name+".csv"),index=False,encoding="utf-8-sig")
    s.write(dest/"receipt.json",dict(rail=LABEL.get(rail,rail),EB=cal_hash,files={p.name:a.sha(p) for p in dest.iterdir()}))
    return rail
def score(cells,doc,out,smoke_window=None,baseline_dir=None,parallel_smoke=False):
    need(not out.exists(),"score needs fresh output");out.parent.mkdir(exist_ok=True,parents=True)
    ws=[smoke_window] if smoke_window else [k for k,v in doc["dev"].items() if v["planned_fits"]]
    with TemporaryDirectory(dir=out.parent) as temp:
        d=Path(temp)/"evaluation";d.mkdir();chunks={k:[] for k in MIX};sign=[];env=None
        for w in ws:
            path=cells/s.TAG/w;q,means,rec=cell(path,w,doc,bool(smoke_window))
            sig=rec["environment"];need(env is None or env==sig,"shards have different environments");env=sig
            sign.append(dict(window=w,cell_receipt_sha=a.sha(path/"cat.receipt.json"),val_key_sha=rec["val_sha"]))
            for arm,fam in MIX.items():
                m=np.mean([means[f] for f in fam],axis=0);z=q.copy()
                for i,sc in enumerate(b.SCEN):a.legal(m[i],z.legal_mask);z[[sc+"_"+p for p in r.P]]=m[i]
                z[r.P]=z[a.P].to_numpy();z["hk_odds"]=z.base_hk;chunks[arm].append(z)
        for arm,ls in chunks.items():pd.concat(ls,ignore_index=True).to_parquet(d/(arm+".parquet"),index=False)
        del chunks
        jobs=[(d,rail) for rail in rails.RAILS]
        if smoke_window and not parallel_smoke:
            for job in jobs:per_rail(job)
        else:
            with ProcessPoolExecutor(max_workers=5) as ex:
                futures=[ex.submit(per_rail,j) for j in jobs]
                for i,future in enumerate(as_completed(futures),1):print(f"[{time.strftime('%H:%M:%S')}] [{i}/5] {future.result()}",flush=True)
        for arm in MIX:(d/(arm+".parquet")).unlink()
        for n in ("all15","observed6","periods","swaps","jitter","exec_locked","nine_slices","paired_week_ci"):
            rows=[pd.read_csv(d/rail/(n+".csv")).assign(rail=LABEL.get(rail,rail)) for rail in rails.RAILS]
            joined=pd.concat(rows,ignore_index=True)
            if n in ("all15","observed6"):joined=joined.drop(columns="rail")
            joined.to_csv(d/(n+".csv"),index=False,encoding="utf-8-sig")
        refs=read_references(baseline_dir)
        if not smoke_window or baseline_dir is not None:
            for table,width in (("all15",15),("observed6",6)):
                cur=pd.read_csv(d/(table+".csv"));cols=cur.columns.tolist();need(len(cols)==width,"comparison schema")
                keep=cur.loc[cur.iloc[:,0].isin(["dual / S7a","triple / S7a"])]
                need(len(keep)==2,"two distinct same-cell candidates required")
                if smoke_window:keep=keep.copy();keep.iloc[:,0]=keep.iloc[:,0]+" [仅烟测；不可与历史对比]"
                historic=[]
                for lab,rr in refs.items():
                    if not rr.get("files"):
                        historic.append({cols[0]:lab+" [缺同窗签名；不补数]"});continue
                    fname=next(k for k in rr["files"] if k.endswith(table+".csv"))
                    ref=pd.read_csv(baseline_dir/fname);need(ref.columns.tolist()==cols,"historical schema differs")
                    sel=ref[ref.iloc[:,0].eq(rr["row"])];need(len(sel)==1,"nonunique anchor row")
                    value=sel.iloc[0].to_dict();value[cols[0]]=lab+" [历史锚，非同批消融]"
                    if width==15:value[cols[-1]]="不填：旧冻结非新版月滚"
                    historic.append(value)
                pd.concat([pd.DataFrame(historic,columns=cols),keep],ignore_index=True).to_csv(d/("primary_"+table+".csv"),index=False,encoding="utf-8-sig")
        s.write(d/"receipt.json",dict(schema="v42.final.score.v1",physical_fits=0,smoke=bool(smoke_window),windows=ws,
                dev_fits_read=6*(1 if smoke_window else 5)*len(ws),stress_fits=0,stress=doc["stress"],
                main="triple vs same-cell dual / S7a only",diagnostic_rails=["A_BASE","S4","S5","S7b"],
                environment=env,seed_tensor_signatures=sign,reference=refs,production_promotion=False,
                asof_note="Dev-only scoring. No real execution ledger; scenario acceptance/rejections are not fills.",
                files={p.relative_to(d).as_posix():a.sha(p) for p in d.rglob("*") if p.is_file()}))
        d.rename(out)
def read_references(path):
    labels=["live_j1","fixed_slim39","old_ARM2_S7a","old_ORIG"]
    rr=s.read(path/"reference.json") if path is not None and (path/"reference.json").is_file() else {}
    for name,v in rr.items():
        need(name in labels and v["state"]=="HISTORICAL_NOT_SAME_CLOCK_PROMOTION" and
             all(a.sha(path/k)==h for k,h in v["files"].items()),"unverified reference provenance")
    return {k:rr.get(k,dict(state="HOLD_MISSING_SIGNED_SAME_WINDOW_CHAIN")) for k in labels}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cells",type=Path,required=True);p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--baseline-dir",type=Path);p.add_argument("--smoke-window");p.add_argument("--parallel-smoke",action="store_true")
    x=p.parse_args();score(x.cells,s.verified_plan(x.plan),x.out,x.smoke_window,x.baseline_dir,x.parallel_smoke)
