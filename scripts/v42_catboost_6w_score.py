"""Read signed single-family probabilities once; combine equally over seeds and families, score with no fits."""
import argparse, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from scripts import v42_catboost_6w as t, v42_smooth_water_31w_score as rails
from scripts import v42_smooth_water_score as diag, v4_clean_rebuild_6w as r, v4_sameenv_anchor as a
from scripts import v4_card_48m_score as cal

def mix(means,name):
    return np.mean(np.stack([means[f] for f in t.ARMS[name]]),axis=0)

def cell(path,plan,w,seeds,smoke,env):
    t.smooth.register()
    rec=t.verify(path,dict(schema="v42.catboost.v1",window=w,source=a.DEV,stress_sha=a.STRESS if w=="freeze" else None,
        fold=plan[w],missing_receipt=t.SIDECAR_SHA,plan_sha=t.PLAN_SHA,seeds=seeds,rounds=2 if smoke else 400,
        smoke=smoke,physical_fits=6*len(seeds),columns=r.columns(t.smooth.ARM,r.LIVE),scenarios=t.SCEN,
        priors=dict.fromkeys(t.FAMILIES,r.THEORY),trainer_code=r.dual.code_sha(t.__file__)))
    for fact in rec["audit"]:
        a.need("2026-27" not in fact["train_seasons"] and pd.Timestamp(fact["latest_ready"])<=pd.Timestamp(plan[w]["cutoff"]),"future training")
        for fam,meta in fact["families"].items():
            e=meta["cpu_env"];a.need(e["actual_device"]=="cpu" and e["threads"]==4,"not 4-thread CPU")
            sig={k:v for k,v in e.items() if k!="host"}
            a.need(env.setdefault(fam,sig)==sig,"mixed software versions")
    q=pd.read_parquet(path/"metadata.parquet");a.keycheck(q)
    a.need(t.gc.digest_rows(q,a.K)==rec["val_sha"] and q.window_id.eq(w).all() and q.partition.eq("evaluation").all(),"OOF scope")
    a.need(q.quote_time.le(q.decision_at).all() and q.decision_at.eq(q.kickoff_utc-pd.Timedelta(minutes=20)).all() and
           q.season.eq("2026-27").eq(w=="freeze").all(),"quote clock or holdout drift")
    means={}
    for fam in t.FAMILIES:
        acc=[]
        for seed in seeds:
            vec=np.load(path/f"{fam}-{seed}.npy",allow_pickle=False)
            a.need(vec.shape==(len(t.SCEN),len(q),5) and vec.dtype==np.float64,"tensor dimensions/precision")
            for p in vec:a.legal(p,q.legal_mask)
            acc.append(vec)
        means[fam]=np.mean(acc,axis=0)
    return q,means,dict(window=w,receipt_sha=a.sha(path/"cat.receipt.json"),rows=len(q),key_sha=rec["val_sha"])

def assemble(cells,name):
    parts={"dev":[],"stress":[]}
    for w,(q,means) in cells.items():
        z=q.copy();mat=mix(means,name)
        for i,sc in enumerate(t.SCEN):
            a.legal(mat[i],z.legal_mask);z[[sc+"_"+p for p in r.P]]=mat[i]
        z[r.P]=z[a.P].to_numpy();z["hk_odds"]=z.base_hk
        parts["stress" if w=="freeze" else "dev"].append(z)
    return {k:pd.concat(v,ignore_index=True) for k,v in parts.items() if v}

def replay(parts,scene="base",hist=None,fixed=None):
    picks={};frames={};fr={};coeff=[]
    for phase,z in parts.items():
        # Copy current scenario to both aliases, so old EV and old NB cannot mix.
        z=z.copy()
        z[r.P]=z[[scene+"_"+p for p in r.P]].to_numpy()
        q,f=rails.raw(z,scene)
        if hist is None:
            a.need(phase=="dev","cannot learn from freeze");hist,_,_=cal.priors(q,f)
        q,co=cal.apply(q,f,hist,phase);frames[phase]=(q,f);coeff.append(co.assign(phase=phase))
        for pool in ("all","observed_only"):
            for rail in rails.RAILS:
                cx,_,_,floor=rails.ctx(q,f,pool,rail)
                freeze=(fixed if fixed is not None else fr).get((pool,rail)) if phase=="stress" else None
                if cx.waves is None:pp=q.iloc[:0].copy();fp=floor
                else:pp,fp=rails.pick(q,f,pool,rail,freeze)
                if phase=="dev":fr[pool,rail]=fp
                picks[phase,pool,rail]=pp
    return picks,frames,hist,fr,coeff

def title(rail):return "S4" if rail=="A_EB" else rail

def _eval_arm(task):
    name,parts=task
    base,frames,h,fr,cc=replay(parts)
    coeff=[c.assign(arm=name) for c in cc]
    proper=[];curve=[];weeks={};jit=[]
    for phase,(q,f) in frames.items():
        proper.extend(diag.probability(q,f,name,phase));curve.extend(diag.curvature_rows(parts[phase],f,name,phase))
        for pool in ("all","observed_only"):
            ss=q if pool=="all" else q[q.true_observed]
            weeks[phase,pool]=pd.PeriodIndex(pd.to_datetime(ss.sales_day).dt.to_period("W-SUN").unique()).sort_values()
    for sc,dh in t.SCEN.items():
        if sc=="base":continue
        ps,*_=replay(parts,sc,h,fr)
        for k,pp in ps.items():
            zz=base[k];ix=pd.MultiIndex.from_frame(zz[a.K]);iy=pd.MultiIndex.from_frame(pp[a.K]);lost=int((~ix.isin(iy)).sum())
            jit.append(dict(arm=name,phase=k[0],pool=k[1],rail=title(k[2]),scene=sc,delta_hk=dh,base_n=len(ix),
                shock_n=len(iy),lost=lost,added=int((~iy.isin(ix)).sum()),replacement_pct=100*lost/len(ix) if len(ix) else np.nan))
    return name,base,proper,curve,weeks,jit,coeff

def score(root,plan,out,ws,seeds,smoke):
    a.need(not out.exists(),"score target must be fresh")
    cache={};env={};proof=[]
    for w in ws:
        q,mm,pp=cell(root/t.TAG/w,plan,w,seeds,smoke,env);cache[w]=(q,mm);proof.append(pp)
    proper=[];jit=[];curve=[];picks={};weeks={};all15=[];obs6=[];ci=[];orders=[];coeff=[]
    tasks=[(name,assemble(cache,name)) for name in t.ARMS]
    if smoke or len(tasks)==1:
        results=[_eval_arm(x) for x in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(5,len(tasks))) as ex:
            results=[]
            for i,res in enumerate(ex.map(_eval_arm,tasks),1):
                print(f"[{time.strftime('%H:%M:%S')}] [{i}/{len(tasks)}] scored arm {res[0]}",flush=True)
                results.append(res)
    for name,base,pr,cu,wk_map,jj,cc in results:
        coeff.extend(cc);proper.extend(pr);curve.extend(cu);jit.extend(jj)
        for k,v in base.items():picks[name,*k]=v
        for k,wk in wk_map.items():a.need(weeks.setdefault(k,wk).equals(wk),"different replay calendar")
    for pool in ("all","observed_only"):
        wk=weeks["dev",pool];draw=np.random.default_rng(42).integers(0,len(wk),(5000,len(wk)))
        for rail in rails.RAILS:
            b=picks["LGB+XGB","dev",pool,rail]
            for name in t.ARMS:
                q=picks[name,"dev",pool,rail];st=picks.get((name,"stress",pool,rail))
                p=r.policy.stats(st) if st is not None else None
                s=f"{p['n']}单 · {100*p['unb']:.2f}% · {p['pure']:+g}U / {p['w']:+.2f}W" if p and p["n"] else "未跑压力/无单"
                row=r.guard.row15(name+" / "+title(rail),q,len(wk),s)
                if pool=="all":all15.append(row)
                else:obs6.append(dict(zip(r.report.OBS,[row[k] for k in ["方案 / 版本","注数","不败率","纯 unit","实水 PnL","实际 ROI"]])))
                if name!="LGB+XGB":ci.extend(dict(arm=name,pool=pool,rail=title(rail),**v) for v in cal.ci_pair(b,q,wk,draw))
                for ph in ("dev","stress"):
                    if (name,ph,pool,rail) in picks:orders.append(picks[name,ph,pool,rail].assign(arm=name,pool=pool,rail=title(rail),phase=ph))
    out.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=out.parent) as tem:
        d=Path(tem)/"score";d.mkdir()
        for n,items in [("all15",all15),("observed6",obs6),("proper_scores",proper),("paired_week_ci",ci),("jitter_replay",jit),("curvature",curve)]:
            pd.DataFrame(items).to_csv(d/(n+".csv"),index=False,encoding="utf-8-sig")
        pd.concat(orders,ignore_index=True).to_parquet(d/"picks.parquet",index=False)
        pd.concat(coeff,ignore_index=True).to_csv(d/"coefficients.csv",index=False,encoding="utf-8-sig")
        r.write(d/"receipt.json",dict(smoke=smoke,physical_fits=0,seed_fits_read=sum(6*len(seeds) for _ in ws),windows=ws,
            seeds=seeds,scenarios=t.SCEN,arms=t.ARMS,rails=list(map(title,rails.RAILS)),paired_week_draws=5000,signed_cells=proof,
            versions=env,history="Only matured available Dev OOF months; missing months not fabricated; clean Dev EB frozen across shocks and into stress.",
            files={p.name:a.sha(p) for p in d.iterdir()}));d.rename(out)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cells","plan","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--smoke-window");v=p.parse_args();doc=t.load_plan(v.plan)
    a.need(v.smoke_window is None or v.smoke_window in r.SIX,"smoke Dev windows only")
    score(v.cells,doc,v.out,[v.smoke_window] if v.smoke_window else list(doc),[42] if v.smoke_window else t.SEEDS,bool(v.smoke_window))
if __name__=="__main__":main()

