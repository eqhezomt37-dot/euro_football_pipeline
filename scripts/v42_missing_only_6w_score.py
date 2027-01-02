"""Five fair rails with one signed five-state source; no history drift or pressure fitting."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scripts import v42_missing_only_6w as m,v42_smooth_water_31w_score as rails,v42_smooth_water_score as s6
from scripts import v4_clean_rebuild_6w as r,v4_sameenv_anchor as a,v4_card_48m_score as cal

need=a.need


def replay_empty_safe(parts):
    d,f=rails.raw(parts["dev"]);hist,_,_=cal.priors(d,f)
    picks={};frames={};fr={};coeff=[]
    for phase,z in parts.items():
        q,f=rails.raw(z);q,co=cal.apply(q,f,hist,phase);coeff.append(co.assign(phase=phase))
        frames[phase]=(q,f)
        for pool in ("all","observed_only"):
            for rail in rails.RAILS:
                c,_,_,floor=rails.ctx(q,f,pool,rail)
                if c.waves is None:
                    # A strict positive EV gate may legitimately yield no qualified candidates.
                    pp=q.iloc[:0].copy();fp=floor
                else:pp,fp=rails.pick(q,f,pool,rail,fr[pool,rail] if phase=="stress" else None)
                if phase=="dev":fr[pool,rail]=fp
                picks[phase,pool,rail]=pp
    return picks,frames,coeff

def score(cells,plan,ws,out,seeds,smoke):
    need(not out.exists(),"fresh score output");out.mkdir(parents=True)
    datas={arm:{} for arm in m.ARMS};proof=[];envs={};coverage=[]
    for w in ws:
        first=None;env=None;firstfold=None
        for arm in m.ARMS:
            p=cells/arm/w; rec=m.verify(p,dict(schema="v42.missing.v1",arm=arm,window=w,seeds=seeds,smoke=smoke,rounds=2 if smoke else 400,
                source=a.DEV,stress_sha=a.STRESS if w=="freeze" else None,close_sha=a.CLOSE,physical_fits=4*len(seeds),
                columns=r.recipes.SLIM_FEATURES,priors=r.recipes.DUAL))
            fold=rec["fold"];need(fold["overwrites"]==0 and (plan is None or fold==plan[w]),"bad overwrite/fold")
            if firstfold is None:firstfold=fold
            else:need(firstfold==fold,"paired fold mismatch")
            if env is not None:need(env==rec["audit_env"],"paired version/device/host/threads differ")
            env=rec["audit_env"]
            for f,e in env.items():
                need(e["actual_device"]=="cpu","CPU-only")
                v={k:x for k,x in e.items() if k!="host"}
                if f in envs:need(envs[f]==v,"cross-shard software stack differs")
                else:envs[f]=v
            for x in rec["proofs"]:need("2026-27" not in x["train_seasons"] and pd.Timestamp(x["latest_ready"])<=pd.Timestamp(fold["cutoff"]),"future training")
            q=pd.read_parquet(p/"predictions.parquet");a.keycheck(q);a.legal(a.probs(q),q.legal_mask)
            key=[*a.K,"unit","legal_mask","base_hk","mcat","decision_at","label_available_at","quote_time","eligible","opportunity_key"]
            if first is None:first=q[key]
            else:need(first.equals(q[key]),"validation support/price/clock changed")
            need(q.quote_time.le(q.decision_at).all() and q.season.eq("2026-27").eq(w=="freeze").all(),"validation clock/role")
            datas[arm][w]=q;proof.append(dict(arm=arm,window=w,sha=a.sha(p/"missing.receipt.json"),env=env))
        for head,x in enumerate(firstfold["fallback"]):
            for market,v in x.items():
                if market not in m.HEADS[head]:continue
                coverage.append(dict(window=w,market=market,overwrites=0,**v))
    all15=[];obs6=[];proper=[];picks={};weeks={};coeff=[];ci=[];orders=[]
    for arm,ds in datas.items():
        parts={"dev":pd.concat([q for w,q in ds.items() if w!="freeze"],ignore_index=True)}
        if "freeze" in ds:parts["stress"]=ds["freeze"]
        rr,frames,cc=replay_empty_safe(parts);coeff+= [z.assign(arm=arm) for z in cc]
        for k,v in rr.items():picks[arm,*k]=v
        for phase,(q,f) in frames.items():
            proper.extend(s6.probability(q,f,arm,phase))
            for pool in ("all","observed_only"):
                z=q if pool=="all" else q[q.true_observed];w=pd.PeriodIndex(pd.to_datetime(z.sales_day).dt.to_period("W-SUN").unique()).sort_values()
                if (phase,pool) in weeks:need(weeks[phase,pool].equals(w),"calendar")
                else:weeks[phase,pool]=w
    for pool in ("all","observed_only"):
        wk=weeks["dev",pool];draw=np.random.default_rng(42).integers(0,len(wk),(5000,len(wk)))
        for rail in rails.RAILS:
            base=picks[m.SPLIT,"dev",pool,rail]
            for arm in m.ARMS:
                q=picks[arm,"dev",pool,rail];st=picks.get((arm,"stress",pool,rail));p=r.policy.stats(st) if st is not None else None
                show=f"{p['n']}单 · {100*p['unb']:.2f}% · {p['pure']:+g}U / {p['w']:+.2f}W" if p and p["n"] else "未跑压力/无单"
                row=r.guard.row15(arm+" / "+("S4" if rail=="A_EB" else rail),q,len(wk),show)
                if pool=="all":all15.append(row)
                else:obs6.append(dict(zip(r.report.OBS,[row[k] for k in ["方案 / 版本","注数","不败率","纯 unit","实水 PnL","实际 ROI"]])))
                if arm!=m.SPLIT:ci.extend(dict(arm=arm,pool=pool,rail=rail,**x) for x in cal.ci_pair(base,q,wk,draw))
                orders.append(q.assign(arm=arm,pool=pool,rail=rail,phase="dev"))
                if st is not None:orders.append(st.assign(arm=arm,pool=pool,rail=rail,phase="stress"))
    for k,v in [("all15",all15),("observed6",obs6),("proper_scores",proper),("fallback_rows",coverage),("paired_week_ci",ci)]:
        pd.DataFrame(v).to_csv(out/(k+".csv"),index=False,encoding="utf-8-sig")
    pd.concat(orders,ignore_index=True).to_parquet(out/"picks.parquet",index=False);pd.concat(coeff,ignore_index=True).to_csv(out/"coefficients.csv",index=False,encoding="utf-8-sig")
    r.write(out/"receipt.json",dict(smoke=smoke,seeds=seeds,windows=ws,physical_fits=0,proof=proof,overwrites=0,
        history="strict 6 observed Dev months only; freeze Q & EB from matured Dev",files={p.name:a.sha(p) for p in out.iterdir()}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cells",type=Path,required=True);p.add_argument("--plan",type=Path);p.add_argument("--out",type=Path,required=True);p.add_argument("--smoke-window")
    x=p.parse_args();doc=None if x.smoke_window else a.read(x.plan);ws=[x.smoke_window] if x.smoke_window else list(doc)
    score(x.cells,doc,ws,x.out,[42] if x.smoke_window else m.SEEDS,bool(x.smoke_window))


if __name__=="__main__":main()

