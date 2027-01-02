"""Compare all three real model arms; counterfactual price scenarios never enter fitted/calibration histories."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scripts import v42_smooth_water as s, v4_sameenv_anchor as a, v4_clean_rebuild_6w as r
from scripts.v4_card_48m_score import raw_frame, priors, eval_packet, ci_pair

need=a.need


def load_windows(cells,plan,ws,seeds,smoke):
    frames={arm:{} for arm in s.ARMS};proof=[];environment={}
    for w in ws:
        anchor=None;env=None
        for arm in s.ARMS:
            root=cells/arm/w
            rec=s.verify(root,dict(schema="v42.smooth.v1",arm=arm,window=w,source=a.DEV,close_sha=a.CLOSE,
               stress_sha=a.STRESS if w=="freeze" else None,fold=plan[w],seeds=seeds,smoke=smoke,
               physical_fits=4*len(seeds),scenarios=s.SCEN,rounds=2 if smoke else 400))
            s.register()
            need(rec["priors"]==r.prior_recipe(arm) and rec["columns"]==r.columns(arm,r.LIVE),"recipe drift")
            for fact in rec["audit"]:
                need("2026-27" not in fact["train_seasons"] and pd.Timestamp(fact["latest_ready"])<=pd.Timestamp(plan[w]["cutoff"]),"future fitted")
            for fam,e in rec["audit_env"].items():
                need(e["actual_device"]=="cpu","non-CPU")
                v={k:x for k,x in e.items() if k!="host"}
                if fam in environment:need(environment[fam]==v,"cross-shard software stack changed")
                else:environment[fam]=v
            if env is not None:need(env==rec["audit_env"],"paired env drift")
            env=rec["audit_env"]
            q=pd.read_parquet(root/"predictions.parquet")
            a.keycheck(q)
            need(q.window_id.eq(w).all() and q.partition.eq("evaluation").all() and (q.season.eq("2026-27")== (w=="freeze")).all(),"scope")
            for scene in s.SCEN:a.legal(q[[scene+"_"+p for p in r.P]].to_numpy(),q.legal_mask)
            fields=[*a.K,"unit","legal_mask","mcat","decision_at","sales_day","label_available_at","quote_price_kind","fixture_uses_close_proxy"]+[k+"_hk" for k in s.SCEN]
            if anchor is None:anchor=q[fields]
            else:need(anchor.equals(q[fields]),"different quote/settlement/clock support")
            frames[arm][w]=q
            proof.append(dict(arm=arm,window=w,sha=a.sha(root/"smooth.receipt.json"),rows=len(q),audit=rec["audit"]))
    return frames,proof


def scene_frame(q,scene):
    out=q.copy()
    out[a.P]=out[[scene+"_"+x for x in r.P]].to_numpy()
    out["base_hk"]=q[scene+"_hk"];out["hk_odds"]=out.base_hk
    return out


def probability(q,f,arm,phase):
    y=np.eye(5)[np.searchsorted(r.U,q.unit.to_numpy())]
    p=f[r.P].to_numpy();b=((p-y)**2).sum(1);c=((np.cumsum(p,axis=1)[:,:-1]-np.cumsum(y,axis=1)[:,:-1])**2).sum(1)/4
    for market in ("ALL","goal","corner","card"):
        base=np.ones(len(q),bool) if market=="ALL" else q.mcat.eq(market).to_numpy()
        for pool in ("all","observed_only"):
            ix=base if pool=="all" else base&q.true_observed.to_numpy()
            if ix.any():yield dict(arm=arm,phase=phase,market=market,pool=pool,n=int(ix.sum()),brier=float(b[ix].mean()),rps=float(c[ix].mean()))


def curvature_rows(raw, anchor, arm, phase):
    # Symmetric second difference is an independent nonlinearity diagnostic.
    # A smooth but steeper mapping may increase mean |delta U| while reducing this residual.
    base=anchor.ev_unit.to_numpy()
    for k,d in (("01",.01),("02",.02),("05",.05)):
        lo=raw_frame(scene_frame(raw,"m"+k)).ev_unit.to_numpy()
        hi=raw_frame(scene_frame(raw,"p"+k)).ev_unit.to_numpy()
        residual=np.abs(lo+hi-2*base)
        for m in ("ALL","goal","corner","card"):
            ix=np.ones(len(base),bool) if m=="ALL" else raw.mcat.eq(m).to_numpy()
            if ix.any():yield dict(arm=arm,phase=phase,market=m,delta_hk=d,rows=int(ix.sum()),
                mean_abs_second_difference=float(residual[ix].mean()),p95_abs_second_difference=float(np.quantile(residual[ix],.95)))


def keyset(q):
    return pd.MultiIndex.from_frame(q[a.K])


def score(cells,plan,out,ws,seeds,smoke):
    need(not out.exists(),"fresh score output");out.mkdir(parents=True)
    data,proof=load_windows(cells,plan,ws,seeds,smoke)
    picks={};proper=[];sensitivity=[];changes=[];curvature=[];coeff=[];weeks={}
    for arm,parts in data.items():
        dev=pd.concat([q for w,q in parts.items() if w!="freeze"],ignore_index=True)
        base=scene_frame(dev,"base");f0=raw_frame(base);hist,_,_=priors(base,f0)
        groups={"dev":dev}
        if "freeze" in parts:groups["stress"]=parts["freeze"]
        for phase,raw in groups.items():
            # Fixed clean-score mature Dev history; each counterfactual changes scores+water, never refits EB on counterfactual or stress.
            start=scene_frame(raw,"base");baseline_frame=raw_frame(start)
            proper.extend(probability(start,baseline_frame,arm,phase))
            curvature.extend(curvature_rows(raw,baseline_frame,arm,phase))
            base_picks,_=eval_packet(start,hist,arm,phase)
            for pool in ("all","observed_only"):
                sub=start if pool=="all" else start[start.true_observed]
                w=pd.PeriodIndex(pd.to_datetime(sub.sales_day).dt.to_period("W-SUN").unique()).sort_values()
                if (phase,pool) in weeks:need(weeks[phase,pool].equals(w),"calendar support drift")
                else:weeks[phase,pool]=w
            for scene,d in s.SCEN.items():
                q=scene_frame(raw,scene);f=raw_frame(q)
                # Delta is on the mirrored five-state expectation. Preserve fixed support for both scenarios.
                dv=np.abs(f.ev_unit.to_numpy()-baseline_frame.ev_unit.to_numpy())
                for m in ("ALL","goal","corner","card"):
                    ix=np.ones(len(q),bool) if m=="ALL" else q.mcat.eq(m).to_numpy()
                    if ix.any():sensitivity.append(dict(arm=arm,phase=phase,scene=scene,delta_hk=d,market=m,rows=int(ix.sum()),mean_abs_delta_u=float(dv[ix].mean()),p95_abs_delta_u=float(np.quantile(dv[ix],.95))))
                pp,co=eval_packet(q,hist,arm,phase)
                if scene=="base":
                    co["arm"]=arm;co["phase"]=phase;coeff.append(co)
                    for (pool,policy),z in pp.items():picks[arm,phase,pool,policy]=z
                for (pool,policy),z in pp.items():
                    b=base_picks[pool,policy]; old=keyset(b); new=keyset(z)
                    aa=r.policy.stats(b);ab=r.policy.stats(z)
                    lost=int((~old.isin(new)).sum())
                    pct0=100*aa["unb"] if aa["unb"] is not None else np.nan
                    pct1=100*ab["unb"] if ab["unb"] is not None else np.nan
                    changes.append(dict(arm=arm,phase=phase,pool=pool,policy=policy,scene=scene,delta_hk=d,
                       base_n=len(b),shock_n=len(z),dropped=lost,replacement_pct=100*lost/len(b) if len(b) else np.nan,
                       new=int((~new.isin(old)).sum()),base_unb_pct=pct0,shock_unb_pct=pct1,
                       drop_unb_pp=pct0-pct1,base_u=aa["pure"],shock_u=ab["pure"],
                       base_w=aa["w"],shock_w_at_hypothetical_quote=ab["w"]))
    all15=[];obs6=[];ci=[]
    for pool in ("all","observed_only"):
        w=weeks["dev",pool]; draws=np.random.default_rng(42).integers(0,len(w),(5000,len(w)))
        for policy in ("A_BASE","A_EB"):
            base=picks[s.ARM0,"dev",pool,policy]
            for arm in s.ARMS:
                z=picks[arm,"dev",pool,policy]
                stress=picks.get((arm,"stress",pool,policy))
                st=r.policy.stats(stress) if stress is not None else None
                expose=f"{st['n']}单 · {100*st['unb']:.2f}% · {st['pure']:+g}U / {st['w']:+.2f}W" if st and st["n"] else "未跑压力/无单"
                row=r.guard.row15(arm+" / "+policy,z,len(w),expose)
                if pool=="all":all15.append(row)
                else:obs6.append(dict(zip(r.report.OBS,[row[k] for k in ["方案 / 版本","注数","不败率","纯 unit","实水 PnL","实际 ROI"]])))
                if arm!=s.ARM0:ci.extend(dict(arm=arm,pool=pool,policy=policy,**x) for x in ci_pair(base,z,w,draws))
    if not smoke:
        all15.insert(0,{"方案 / 版本":"active.json 现役（无严格同窗签名）"})
        obs6.insert(0,{"方案":"active.json 现役（无严格同窗签名）"})
    for k,v in [("all15",all15),("observed6",obs6),("proper_scores",proper),("sensitivity",sensitivity),("curvature",curvature),("jitter_replay",changes),("paired_week_ci",ci)]:
        pd.DataFrame(v).to_csv(out/(k+".csv"),index=False,encoding="utf-8-sig")
    pd.concat(coeff,ignore_index=True).to_csv(out/"eb_coefficients.csv",index=False,encoding="utf-8-sig")
    pd.concat(picks.values(),ignore_index=True).to_parquet(out/"picks.parquet",index=False)
    r.write(out/"receipt.json",dict(source=a.DEV,close_sha=a.CLOSE,windows=ws,seeds=seeds,smoke=smoke,physical_fits=0,
        history="observed registered 6 Dev OOF months only, missing months not fabricated; clean EB history fixed across perturbations; freeze isolated",
        scenarios=s.SCEN,proof=proof,files={p.name:a.sha(p) for p in out.iterdir()}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cells","plan","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--smoke-window");x=p.parse_args();plan=a.read(x.plan);ws=[x.smoke_window] if x.smoke_window else list(plan)
    for root in (x.cells,s.BASE,r.MAIN):need(not x.out.resolve().is_relative_to(root.resolve()),"protected output")
    score(x.cells,plan,x.out,ws,[42] if x.smoke_window else s.SEEDS,bool(x.smoke_window))


if __name__=="__main__":main()

