"""Five frozen policy rails on immutable ORIG vs ARM2; exact A/A against signed historical orders."""
from __future__ import annotations
import argparse, time
from pathlib import Path
import numpy as np
import pandas as pd
from products.policy import _LiveReplay, _ratio_capacity, _fast_pick
from scripts import v42_smooth_water_31w as m, v42_smooth_water_score as s6
from scripts import v4_card_48m as card, v4_card_48m_score as cal, v4_sameenv_anchor as a, v4_clean_rebuild_6w as r

RAILS=("A_BASE","A_EB","S5","S7a","S7b")
ORIG="ORIG"; ARMS=(ORIG,m.ARM)
KEY=["decision_at","match_id","opportunity_key"]
GC=Path("D:/v4_local_runs/sameenv_gc_31w_5s/gc-cpu-16f20c0eb2c7")
CARD=Path("D:/dot_bus/prep_v42_card_48m_kagcpu_20270102/outputs/launch")
RANK=Path("D:/dot_bus/v42_ranking_s0_s6_and_exec_iso_20270102/outputs")
S7=Path("D:/dot_bus/v42_s7_constrained_ranking_0fit_20270102/outputs")
RANK_SHA="dafd7ae4ec6d54ecd676c78c44407ac5bdaf84a6945f0d3e3edef3d62efc0375"
S7_SHA="951f8443a7329d65e6e26249c05a2c424b3aea9a9bc92a89437fa2aa3a9d5be1"
need=a.need


def sealed(root,name,manifest):
    path=root/name;need(a.sha(path)==manifest["files"][name],"signed reference changed "+name);return path


def controls(ws,smoke):
    need(a.sha(RANK/"manifest.json")==RANK_SHA and a.sha(S7/"manifest.json")==S7_SHA,"signed control manifests differ")
    rank_manifest=a.read(RANK/"manifest.json");s7_manifest=a.read(S7/"manifest.json")
    score_receipt=CARD/"score/receipt.json"; score=a.read(score_receipt);plan=card.read(CARD/"plan/census.json")
    need(not score["smoke"] and score["seeds"]==m.SEEDS and len(plan)==29 and set(score["windows"])==set(plan),"control grid wrong")
    proof={v["window"]:v for v in score["anchor_gc"]};out={};signed=[]
    for phase in ("dev","stress"):
        selected=[w for w in ws if (w=="freeze")==(phase=="stress")]
        if not selected:continue
        re=a.read(sealed(RANK,"prepare_"+phase+".json",rank_manifest))
        need(re["score_receipt_sha"]==a.sha(score_receipt) and re["plan_sha"]==a.sha(CARD/"plan/census.json"),"control receipt SHA")
        q=pd.read_parquet(sealed(RANK,"packet_"+phase+".parquet",rank_manifest))
        q=q[q.window_id.isin(selected)].reset_index(drop=True);a.keycheck(q)
        need(q.quote_time.le(q.decision_at).all() and q.decision_at.eq(q.kickoff_utc-pd.Timedelta(minutes=20)).all(),"strict clock")
        # Recompute frozen ensemble across all 10 family/seed columns. Verify per-cell receipt bytes against prior signed score.
        for w,g in q.groupby("window_id",sort=False):
            v=plan[w]; cell=card.SHARED if v["shared"] else "Card_48m"
            for head,mask,root,arm in [("gc",g.mcat.ne("card"),GC/"cells",a.ALL),("card",g.mcat.eq("card"),CARD/"cells",cell)]:
                z=g.loc[mask];mats=[]
                for fam in m.F:
                    folder=root/arm/w/fam
                    if head=="gc":
                        rec,mm,h=a.fold(folder,arm,w,fam,m.SEEDS,False,z)
                        need(h==proof[w]["gc"][fam],"frozen GC receipt drift")
                    else:
                        rec=card.verify(folder,dict(schema="v42.card.v1",cell=cell,window=w,family=fam,seeds=m.SEEDS,cutoff=v["cutoff"],source=a.DEV,stress_sha=a.STRESS if w=="freeze" else None,shared=v["shared"],smoke=False,eval_rows=len(z),physical_fits=5,gc_fits=0,rounds=400))
                        h=a.sha(folder/"card.receipt.json");need(h==proof[w]["card"]["Card_48m"][fam],"frozen card receipt drift")
                        need(rec["fold"]["keys"]==v["arms"]["Card_48m"]["keys"] and rec["fold"]["seasons"]==v["arms"]["Card_48m"]["seasons"] and "2026-27" not in rec["fold"]["seasons"],"frozen card fold drift")
                        mm=[a.align(z,pd.read_parquet(folder/f"card_seed_{seed}.parquet")) for seed in m.SEEDS]
                    need(rec["audit_env"]["actual_device"]=="cpu","control not CPU")
                    mats.extend(mm);signed.append(dict(window=w,head=head,family=fam,sha=h,env=rec["audit_env"],folder=str(folder)))
                need(np.max(abs(np.mean(np.stack(mats),axis=0)-z[r.P].to_numpy()))<=1e-12,"signed original ensemble differs")
        # Historical packet preserved stale base_p_* for the old card head; p_* is the actual newly signed Card48 ensemble.
        q[a.P]=q[r.P].to_numpy(copy=True)
        out[phase]=q
    return out,signed,rank_manifest,s7_manifest


def candidate(cells,plan,ws,seeds,smoke,orig):
    data={"dev":[],"stress":[]};proof=[];env={}
    for w in ws:
        phase="stress" if w=="freeze" else "dev";folder=cells/m.ARM/w
        m.register()
        rec=m.verify(folder,dict(schema="v42.smooth31.v1",arm=m.ARM,window=w,source=a.DEV,close_sha=a.CLOSE,
            stress_sha=a.STRESS if phase=="stress" else None,seeds=seeds,smoke=smoke,rounds=2 if smoke else 400,
            physical_fits=4*len(seeds),original_fits=0,fold=plan[w],columns=r.columns(m.ARM,r.LIVE),
            priors=dict.fromkeys(m.F,r.THEORY),scenarios=m.SCEN))
        for x in rec["audit"]:need("2026-27" not in x["train_seasons"] and pd.Timestamp(x["latest_ready"])<=pd.Timestamp(plan[w]["cutoff"]),"future fit")
        for fam,e in rec["audit_env"].items():
            need(e["actual_device"]=="cpu","non-CPU");v={k:x for k,x in e.items() if k!="host"}
            if fam in env:need(env[fam]==v,"candidate shards differ")
            else:env[fam]=v
        q=pd.read_parquet(folder/"predictions.parquet");a.keycheck(q)
        ref=orig[phase][orig[phase].window_id.eq(w)]
        ix=pd.MultiIndex.from_frame(q[a.K]).get_indexer(pd.MultiIndex.from_frame(ref[a.K]))
        need(len(ix)==len(q) and (ix>=0).all(),"candidate support drift");q=q.iloc[ix].reset_index(drop=True)
        columns=list(dict.fromkeys([*a.K,"opportunity_key","unit","legal_mask","base_hk","mcat","decision_at","sales_day","quote_time","label_available_at","eligible"]))
        need(q[columns].equals(ref[columns].reset_index(drop=True)),"quote/settlement metadata drift")
        for sc in m.SCEN:a.legal(q[[sc+"_"+x for x in r.P]].to_numpy(),q.legal_mask)
        for mk in m.HEADS:
            mask=q.mcat.isin(mk);z=q[mask];mats=[]
            for fam in m.F:
                p=folder/"-".join(mk)/fam
                mats.extend(a.align(z,pd.read_parquet(p/f"seed_{seed}.parquet")) for seed in seeds)
            need(np.max(abs(np.mean(np.stack(mats),axis=0)-a.probs(z)))<=1e-12,"candidate seed ensemble mismatch")
        data[phase].append(q);proof.append(dict(window=w,sha=a.sha(folder/"smooth31.receipt.json"),rows=len(q),audit=rec["audit"],env=rec["audit_env"]))
    return {k:pd.concat(v,ignore_index=True) for k,v in data.items() if v},proof


def raw(q,scene="base",legacy=False):
    x=q.copy()
    if scene!="base":
        x[a.P]=q[[scene+"_"+p for p in r.P]].to_numpy()
        x["base_hk"]=q[scene+"_hk"]
    x["hk_odds"]=x.base_hk
    if legacy:
        need(scene=="base","legacy only")
        # Exact archival replay: signed Card48 raw EV, but old base_p_* was consumed for NB. Not a scientific comparator.
        return x,r.gates.replay_frame(x,a.probs(x))
    f=cal.raw_frame(x)
    return x,f


def ctx(q,f,pool,rail):
    subset=f if pool=="all" else f.loc[q.true_observed]
    cap=_LiveReplay(subset.assign(ev_unit=q.loc[subset.index,"ev_unit"].to_numpy()),ev_floor=.10,water_min=.70)
    if rail=="A_BASE":return cap,cap,"ev_unit",.10
    if rail in ("A_EB","S5"):
        c=_LiveReplay(subset.assign(ev_unit=q.loc[subset.index,"E_U"].to_numpy()),ev_floor=.10,water_min=.70)
        return c,c,"E_U" if rail=="A_EB" else "E_NB",.10
    lam=.5 if rail=="S7a" else 1.
    ok=q.ev_unit.gt(.1)&q.E_U.gt(0)
    g=subset.loc[ok.reindex(subset.index)]
    c=_LiveReplay(g.assign(ev_unit=(q.loc[g.index,"E_NB"]+lam*q.loc[g.index,"E_U"]).to_numpy()),ev_floor=0.,water_min=.70)
    return c,cap,None,0.


def frozen_q(c,floor):
    cut=pd.Timestamp("2026-07-01",tz="UTC").value
    _,_,_,_,_,ev,dec,ready,_=c.waves
    z=ev[(ready<cut)&(dec>=cut-pd.Timedelta(days=60).value)&(dec<cut)]
    return max(floor,float(np.quantile(z,.70))) if len(z) else floor


def pick(q,f,pool,rail,freeze=None):
    c,cap,rank,floor=ctx(q,f,pool,rail)
    th=c.thresholds(60,None,(.7,))[.7] if freeze is None else [freeze]*(len(c.waves[0])-1)
    p=c.pool[["decision_at","sales_day","match_id","opportunity_key","rowid","ev_unit"]].copy()
    p["Q70"]=np.repeat(np.asarray(th,float),np.diff(c.waves[0]))
    if floor:
        p=p[p.ev_unit.gt(floor)&p.ev_unit.ge(p.Q70.fillna(floor).clip(lower=floor))].copy()
    else:p=p[p.ev_unit.ge(p.Q70.fillna(0.))].copy()
    p["rank_score"]=p.ev_unit if rank is None else q.loc[p.rowid,rank].to_numpy()
    x=p.sort_values(["decision_at","rank_score","match_id","opportunity_key"],ascending=[True,False,True,True],kind="stable").drop_duplicates(["decision_at","match_id"])
    issued=set();used={};ids=[]
    for (at,day),g in x.groupby(["decision_at","sales_day"],sort=False):
        quota,_=_ratio_capacity(cap.visible,day,int(at.value),.3,None);avail=max(0,quota-used.get(day,0));n=0
        for row in g.itertuples():
            if n>=avail:break
            if row.match_id not in issued:ids.append(row.rowid);issued.add(row.match_id);n+=1
        used[day]=used.get(day,0)+n
    idx=np.asarray(ids,dtype=np.int64)
    if rail in ("A_BASE","A_EB"):
        want=c.pool.rowid.to_numpy(np.int64)[np.asarray(_fast_pick(c.waves,th,np.inf,.10,">=",True,"ev_only",c.visible,.30,None),dtype=np.int64)]
        need(np.array_equal(idx,want),"native rail selection drift")
    z=q.loc[idx].copy()
    need(z.match_id.nunique()==len(z) and z.ev_unit.gt(.10).all() and (pool!="observed_only" or z.true_observed.all()),"rail gate")
    return z,frozen_q(c,floor)


def replay(parts,scene="base",hist=None,freeze=None,legacy=False):
    d,f=raw(parts["dev"],scene,legacy=legacy)
    if hist is None:hist,_,_=cal.priors(d,f)
    results={};coeff=[];frames={};fr={}
    for phase,q0 in parts.items():
        q,f=raw(q0,scene,legacy=legacy);q,co=cal.apply(q,f,hist,phase);coeff.append(co.assign(phase=phase))
        frames[phase]=(q,f)
        for pool in ("all","observed_only"):
            for rail in RAILS:
                val=freeze[pool,rail] if freeze is not None else fr.get((pool,rail)) if phase=="stress" else None
                z,fr0=pick(q,f,pool,rail,val if phase=="stress" else None)
                if phase=="dev":fr[pool,rail]=fr0
                results[phase,pool,rail]=z
    return results,frames,hist,fr,coeff


def baseline_aa(orig,rank_manifest,s7_manifest,corrected_path=None):
    picked,frames,_,_,_=replay(orig,legacy=True);evidence=[]
    s7gold=pd.read_parquet(sealed(S7,"orders.parquet",s7_manifest))
    for phase in orig:
        gold=pd.read_parquet(sealed(RANK,"rank_picks_"+phase+".parquet",rank_manifest))
        for pool in ("all","observed_only"):
            for rail,old in [("A_BASE","S0"),("A_EB","S4"),("S5","S5"),("S7a","S7a"),("S7b","S7b")]:
                ref=(gold[gold.arm.eq(old)&gold.pool.eq(pool)&gold.volume.eq("natural")] if old not in ("S7a","S7b") else
                     s7gold[s7gold.S7_arm.eq(old)&s7gold["mode"].eq("natural")&s7gold.partition.eq(phase)&s7gold.pool.eq(pool)])
                x=picked[phase,pool,rail].sort_values(KEY).reset_index(drop=True);y=ref.sort_values(KEY).reset_index(drop=True)
                need(x[KEY].equals(y[KEY]) and np.array_equal(x[["unit","pnl_w"]].to_numpy(),y[["unit","pnl_w"]].to_numpy()),"ORIG signed five-rail A/A failed: "+phase+" "+pool+" "+rail)
                evidence.append(dict(phase=phase,pool=pool,rail=rail,n=len(x),keys_exact=True,unit_W_exact=True))
    if corrected_path is not None:
        corrected={phase:q.assign(**{bp:q[p].to_numpy(copy=True) for bp,p in zip(a.P,r.P)}) for phase,q in orig.items()}
        clean,_,_,_,_=replay(corrected)
        changes=[]
        for k,old in picked.items():
            new=clean[k];phase,pool,rail=k
            b=r.policy.stats(old);n=r.policy.stats(new)
            oi=pd.MultiIndex.from_frame(old[KEY]);ni=pd.MultiIndex.from_frame(new[KEY])
            changes.append(dict(phase=phase,pool=pool,rail=rail,legacy_n=len(old),corrected_n=len(new),
                legacy_unb=b["unb"],corrected_unb=n["unb"],legacy_U=b["pure"],corrected_U=n["pure"],
                legacy_W=b["w"],corrected_W=n["w"],legacy_DD=b["dd"],corrected_DD=n["dd"],
                removed=int((~oi.isin(ni)).sum()),added=int((~ni.isin(oi)).sum())))
        pd.DataFrame(changes).to_csv(corrected_path,index=False,encoding="utf-8-sig")
    return evidence


def score(cells,plan,out,ws,seeds,smoke):
    need(not out.exists(),"fresh score output");out.mkdir(parents=True)
    orig,signed,rm,sm=controls(ws,smoke)
    candidate_data,proof=candidate(cells,plan,ws,seeds,smoke,orig)
    aa=[] if smoke else baseline_aa({phase:pd.read_parquet(sealed(RANK,"packet_"+phase+".parquet",rm)) for phase in orig},rm,sm,out/"baseline_corrected_vs_legacy.csv")
    env=[]
    lookup={x["window"]:x["env"] for x in proof}
    for row in signed:
        e=lookup[row["window"]][row["family"]];old=row["env"];cols=sorted(set(e)&set(old)-{"host"})
        drift=[k for k in cols if e[k]!=old[k]]
        env.append(dict(window=row["window"],head=row["head"],family=row["family"],original_library=old["library"],candidate_library=e["library"],
                        original_threads=old["threads"],candidate_threads=e["threads"],same_library=e["library"]==old["library"],numerical_env_exact=not drift,drift=",".join(drift)))
    pd.DataFrame(env).to_csv(out/"environment_compare.csv",index=False,encoding="utf-8-sig")
    picked={};proper=[];jit=[];nonlin=[];sens=[];weeks={};coeff=[]
    for arm,parts in [(ORIG,orig),(m.ARM,candidate_data)]:
        baseline,frames,h,fr,cc=replay(parts)
        coeff.extend(x.assign(arm=arm) for x in cc)
        for phase,(q,f) in frames.items():
            proper.extend(s6.probability(q,f,arm,phase))
            for pool in ("all","observed_only"):
                subset=q if pool=="all" else q[q.true_observed]
                w=pd.PeriodIndex(pd.to_datetime(subset.sales_day).dt.to_period("W-SUN").unique()).sort_values()
                if (phase,pool) in weeks:need(weeks[phase,pool].equals(w),"calendar drift")
                else:weeks[phase,pool]=w
        for k,v in baseline.items():picked[arm,*k]=v
        # ORIG is sealed historical control. ARM2 actual model scenes are saved; do not fabricate legacy control jitter.
        if arm==ORIG:continue
        for phase,raw_q in parts.items():
            q,f=raw(raw_q);nonlin.extend(s6.curvature_rows(raw_q,f,arm,phase))
        for scene,d in m.SCEN.items():
            if scene=="base":continue
            pp,changed,_,_,_=replay(parts,scene,h,fr)
            for phase,(q,f) in changed.items():
                dv=np.abs(f.ev_unit.to_numpy()-frames[phase][1].ev_unit.to_numpy())
                for market in ("ALL","goal","corner","card"):
                    ix=np.ones(len(q),bool) if market=="ALL" else q.mcat.eq(market).to_numpy()
                    if ix.any():sens.append(dict(arm=arm,phase=phase,scene=scene,market=market,delta_hk=d,n=int(ix.sum()),mean_abs_delta_u=float(dv[ix].mean()),p95_abs_delta_u=float(np.quantile(dv[ix],.95))))
            for k,z in pp.items():
                b=baseline[k];phase,pool,rail=k;old=pd.MultiIndex.from_frame(b[a.K]);new=pd.MultiIndex.from_frame(z[a.K])
                lost=int((~old.isin(new)).sum());aa0=r.policy.stats(b);bb=r.policy.stats(z)
                p0=100*aa0["unb"] if aa0["unb"] is not None else np.nan;p1=100*bb["unb"] if bb["unb"] is not None else np.nan
                jit.append(dict(arm=arm,phase=phase,pool=pool,rail=rail,scene=scene,delta_hk=d,base_n=len(b),shock_n=len(z),lost=lost,
                    replacement_pct=100*lost/len(b) if len(b) else np.nan,base_unb=p0,shock_unb=p1,drop_unb_pp=p0-p1))
    all15=[];obs=[];ci=[];season=[];orders=[]
    for pool in ("all","observed_only"):
        wk=weeks["dev",pool];draw=np.random.default_rng(42).integers(0,len(wk),(5000,len(wk)))
        for rail in RAILS:
            base=picked[ORIG,"dev",pool,rail]
            for arm in ARMS:
                z=picked[arm,"dev",pool,rail];st=picked.get((arm,"stress",pool,rail))
                p=r.policy.stats(st) if st is not None else None
                expose=f"{p['n']}单 · {100*p['unb']:.2f}% · {p['pure']:+g}U / {p['w']:+.2f}W" if p and p["n"] else "未跑压力/无单"
                row=r.guard.row15(arm+" / "+rail,z,len(wk),expose)
                if pool=="all":all15.append(row)
                else:obs.append(dict(zip(r.report.OBS,[row[k] for k in ["方案 / 版本","注数","不败率","纯 unit","实水 PnL","实际 ROI"]])))
                if arm!=ORIG:ci.extend(dict(arm=arm,pool=pool,rail=rail,**v) for v in cal.ci_pair(base,z,wk,draw))
                for phase in ("dev","stress"):
                    ss=picked.get((arm,phase,pool,rail))
                    if ss is None:continue
                    orders.append(ss.assign(arm=arm,phase=phase,pool=pool,rail=rail))
                    for yr,y in ss.groupby("season"):
                        counts=y.mcat.value_counts()
                        season.append(dict(arm=arm,pool=pool,rail=rail,phase=phase,season=yr,goal=int(counts.get("goal",0)),corner=int(counts.get("corner",0)),card=int(counts.get("card",0)),n=len(y),card_pct=100*counts.get("card",0)/len(y)))
    if not smoke:
        all15.insert(0,{"方案 / 版本":"active.json 现役（同窗签名未提供）"});obs.insert(0,{"方案":"active.json 现役（同窗签名未提供）"})
    for name,items in [("all15",all15),("observed6",obs),("proper_scores",proper),("paired_week_ci",ci),("market_season",season),("jitter_replay",jit),("curvature",nonlin),("sensitivity",sens),("baseline_AA",aa)]:
        pd.DataFrame(items).to_csv(out/(name+".csv"),index=False,encoding="utf-8-sig")
    pd.concat(coeff,ignore_index=True).to_csv(out/"eb_coefficients.csv",index=False,encoding="utf-8-sig")
    pd.concat(orders,ignore_index=True).to_parquet(out/"picks.parquet",index=False)
    r.write(out/"receipt.json",dict(smoke=smoke,windows=ws,seeds=seeds,orig_seeds=m.SEEDS,physical_fits=0,orig_fits=0,baseline_aa=aa,
          orig_signed=signed,candidate=proof,orig_jitter="NOT_OBSERVED; model artifacts retained; no substitution of old unequal-card baseline",
          original_semantics="Corrected: signed Card48 p_* copied to base_p_*; legacy archival five-rail A/A separately uses old pnb and does not certify control validity.",
          files={p.name:a.sha(p) for p in out.iterdir()}))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("score","baseline-aa"))
    p.add_argument("--cells",type=Path);p.add_argument("--plan",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--smoke-window")
    v=p.parse_args();doc=a.read(v.plan);ws=[v.smoke_window] if v.smoke_window else list(doc)
    if v.action=="baseline-aa":
        # Independent zero-fit full historical A/A on pre-signed immutable ensemble, not refitting originals.
        need(not v.out.exists() and not v.smoke_window,"full original A/A")
        need(a.sha(RANK/"manifest.json")==RANK_SHA and a.sha(S7/"manifest.json")==S7_SHA,"reference manifest")
        rm=a.read(RANK/"manifest.json");sm=a.read(S7/"manifest.json")
        orig={phase:pd.read_parquet(sealed(RANK,"packet_"+phase+".parquet",rm)) for phase in ("dev","stress")}
        result=baseline_aa(orig,rm,sm,v.out.with_name("baseline_corrected_vs_legacy.csv"))
        v.out.parent.mkdir(exist_ok=True,parents=True);pd.DataFrame(result).to_csv(v.out,index=False,encoding="utf-8-sig")
        print("ORIG 20 cells exact",flush=True)
    else:
        need(v.cells is not None,"cells missing")
        score(v.cells,doc,v.out,ws,[42] if v.smoke_window else m.SEEDS,bool(v.smoke_window))


if __name__=="__main__":main()

