"""Score the paired card experiment with bit-identical frozen GC probabilities."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scripts import v4_card_48m as c, v4_sameenv_anchor as a, v4_clean_rebuild_6w as r
from scripts.v4_sameenv_score import packet
from products.policy import _LiveReplay,_fast_pick

P=r.P; U=r.U; M=["goal","corner","card"]; S=["observed","model_derived"]; KSH=100
chk=a.need


def paired_packet(cells, gc, plan, w, seeds, smoke):
    gd=gc/"pairs"/a.ALL/w
    q=packet(gc/"pairs",a.ALL,w).reset_index(drop=True)
    p=a.read(gd/"pair.receipt.json"); card=q.mcat.eq("card"); gq=q.loc[~card]; cq=q.loc[card]
    # Recompute the immutable GC ensemble from its independently signed family-seed files.
    gm=[]; gsig={}
    for fam in a.FAM:
        path=gc/"cells"/a.ALL/w/fam
        rec,ms,hh=a.fold(path,a.ALL,w,fam,a.SEEDS,False,gq)
        chk(rec["audit_env"]["actual_device"]=="cpu" and hh==p["gc_receipt_sha"][a.ALL][fam],"frozen GC not signed CPU")
        gm+=ms;gsig[fam]=hh
    frozen=np.mean(np.stack(gm),axis=0)
    chk(np.max(abs(frozen-a.probs(gq)))<=1e-12,"GC ensemble mismatch")
    record=plan[w]; matrices=[]; envs={}; signatures={}
    for arm in c.ARMS:
        cell=c.SHARED if record["shared"] else arm
        mats=[]; races={}
        for f in c.F:
            path=cells/cell/w/f
            rr=c.verify(path,dict(schema="v42.card.v1",cell=cell,window=w,family=f,seeds=seeds,
                     cutoff=record["cutoff"],source=a.DEV,stress_sha=a.STRESS if w=="freeze" else None,shared=record["shared"],
                     smoke=smoke,eval_rows=len(cq),physical_fits=len(seeds),gc_fits=0,rounds=2 if smoke else 400))
            chk(rr["fold"]["seasons"]==record["arms"][arm]["seasons"] and rr["fold"]["latest_ready"]<=record["cutoff"] and "2026-27" not in rr["fold"]["seasons"],"card fit scope")
            chk(rr["audit_env"]["actual_device"]=="cpu","non CPU card fit")
            chk(rr["rows"]==record["arms"][arm]["rows"] and rr["fold"]["keys"]==record["arms"][arm]["keys"],"card training key mismatch")
            # Formal windows share identical backend build; within a window both arms must additionally share the exact host and threads.
            if f in envs: chk(envs[f]==rr["audit_env"],"paired environment differs")
            else:envs[f]=rr["audit_env"]
            races[f]=a.sha(path/"card.receipt.json")
            mats.append([a.align(cq,pd.read_parquet(path/f"card_seed_{s}.parquet")) for s in seeds])
        pred=np.mean(np.stack(mats[0]+mats[1]),axis=0)
        chk(np.max(abs(pred-(np.mean(mats[0],axis=0)+np.mean(mats[1],axis=0))*.5))<=1e-12,"family merge")
        a.legal(pred,cq.legal_mask)
        z=q.copy();z.loc[card,a.P]=pred
        chk(a.bh(a.probs(z.loc[~card]))==a.bh(a.probs(gq)),"GC changed")
        # SD on mirrored seed pairs, not raw single-sided probabilities. Smoke has no measurable sample SD.
        z["card_sd"]=np.nan
        if len(seeds)>1:
            ss=[]
            for x,y in zip(*mats):
                raw=a.probs(q).copy();raw[card.to_numpy()]=(x+y)*.5
                pp=r.gates.replay_frame(z.assign(hk_odds=z.base_hk),raw)
                ss.append(pp.loc[card,"ev_unit"].to_numpy())
            z.loc[card,"card_sd"]=np.std(np.stack(ss),axis=0,ddof=1)
        z["hk_odds"]=z.base_hk
        matrices.append(z);signatures[arm]=races
    if record["shared"]:chk(np.array_equal(a.probs(matrices[0]),a.probs(matrices[1])),"shared cell changed")
    return matrices,dict(window=w,gc=gsig,card=signatures,env=envs,shared=record["shared"])


def raw_frame(q):
    f=r.gates.replay_frame(q.assign(hk_odds=q.base_hk),a.probs(q))
    chk(f.index.equals(q.index),"mirror mapping changed")
    q["ev_unit"]=f.ev_unit.to_numpy();q["true_observed"]=r.is_true_observed(q)
    q["pnl_w"]=r.settlement_pnl(q.unit,q.base_hk)
    return f


def pick(f):
    ctx=_LiveReplay(f,ev_floor=.10,water_min=.70)
    qt=ctx.thresholds(60,None,(.7,))[.7]
    ii=_fast_pick(ctx.waves,qt,np.inf,.10,">=",True,"ev_only",ctx.visible,.30,None)
    return ctx.pool.rowid.to_numpy(np.int64)[np.asarray(ii,dtype=np.int64)]


def eval_packet(q, history, arm, phase):
    f=raw_frame(q)
    q,co=apply(q,f,history,phase)
    result={}
    for scope in ("all","observed_only"):
        z=f if scope=="all" else f.loc[q.true_observed]
        for policy,value in [("A_BASE","ev_unit"),("A_EB","E_U")]:
            zz=z.copy();zz["ev_unit"]=q.loc[zz.index,value].to_numpy();idx=pick(zz)
            s=q.loc[idx].copy();chk(s.match_id.nunique()==len(s) and s.ev_unit.gt(.10).all(),"pick contract")
            result[scope,policy]=s.assign(model=arm,policy=policy,pool=scope,phase=phase)
    return result,co


def ci_pair(a0,a1,weeks,draw):
    # Pair resample complete BJT sales weeks, including zero-pick weeks, and preserve in-week order.
    def parts(z):
        d=z.assign(week=pd.to_datetime(z.sales_day).dt.to_period("W-SUN"))
        g=d.groupby("week");rr=g.agg(n=("unit","size"),unb=("unit",lambda x:(x>=0).sum()),pure=("unit","sum"),water=("pnl_w","sum"),
                                    win=("unit",lambda x:(x>0).sum()),played=("unit",lambda x:(x!=0).sum()))
        v=rr.reindex(weeks,fill_value=0).to_numpy(float)
        return v
    def metrics(v):
        n,u,p,w,win,nz=np.moveaxis(v,-1,0)
        return np.stack([n,np.divide(u,n,where=n>0,out=np.full_like(u,np.nan))*100,p,w,
                         np.divide(w,n,where=n>0,out=np.full_like(w,np.nan))*100,
                         np.divide(win,nz,where=nz>0,out=np.full_like(win,np.nan))*100],axis=-1)
    x,y=parts(a0),parts(a1)
    vals=metrics(y[draw].sum(axis=1))-metrics(x[draw].sum(axis=1))
    point=metrics(y.sum(axis=0))-metrics(x.sum(axis=0))
    # Day-level drawdown reconstructed from the resampled calendar, not averages of individual weekly DD.
    def sampled_dd(z, value):
        day=pd.to_datetime(z.sales_day)
        ww=day.dt.to_period("W-SUN")
        dd=z.assign(week=ww,dow=day.dt.dayofweek).groupby(["week","dow"])[value].sum()
        mat=dd.reindex(pd.MultiIndex.from_product([weeks,range(7)]),fill_value=0).to_numpy(float).reshape(-1,7)
        def dd_path(x):
            p=np.cumsum(x,axis=-1)
            return (np.maximum.accumulate(np.maximum(p,0.),axis=-1)-p).max(axis=-1)
        return dd_path(mat.reshape(-1)),dd_path(mat[draw].reshape(len(draw),-1))
    extra=[]
    for name,value in [("daily_DD_U","unit"),("daily_DD_W","pnl_w")]:
        p0,b0=sampled_dd(a0,value);p1,b1=sampled_dd(a1,value)
        extra.append(dict(metric=name,delta=float(p1-p0),lo95=float(np.quantile(b1-b0,.025)),hi95=float(np.quantile(b1-b0,.975)),B=len(draw)))
    return extra+[dict(metric=k,delta=float(v),lo95=float(np.nanquantile(vals[:,i],.025)),hi95=float(np.nanquantile(vals[:,i],.975)),B=len(draw))
            for i,(k,v) in enumerate(zip(["n","unbeaten_pp","U","W","ROI_pp","win_expush_pp"],point))]


def evaluate(cells,gc,plan,out,wins,seeds,smoke,*,packet_loader=paired_packet,arms=c.ARMS):
    chk(not out.exists(),"fresh score output")
    out.mkdir(parents=True);data={a:{"dev":[],"stress":[]} for a in arms};proof=[];bm=[]
    shadow_env={}
    for w in wins:
        arr,p=packet_loader(cells,gc,plan,w,seeds,smoke);proof.append(p)
        for f,e in p["env"].items():
            # Same installed numerical stack on every Kaggle shard; host is the only intentionally different value.
            comparable={k:v for k,v in e.items() if k!="host"}
            if f in shadow_env:chk(shadow_env[f]==comparable,"cross-shard environment drift")
            else:shadow_env[f]=comparable
        for arm,z in zip(arms,arr):
            phase="stress" if w=="freeze" else "dev"
            f=raw_frame(z); mask=z.mcat.eq("card")
            for pool in ["all","observed_only"]:
                ix=mask if pool=="all" else mask&z.true_observed
                y=np.eye(5)[np.searchsorted(U,z.loc[ix,"unit"].to_numpy())];pr=f.loc[ix,P].to_numpy()
                bm.append(dict(arm=arm,window=w,phase=phase,pool=pool,n=len(y),
                               brier=float(((pr-y)**2).sum(1).mean()),
                               rps=float(((np.cumsum(pr,axis=1)[:,:-1]-np.cumsum(y,axis=1)[:,:-1])**2).sum(1).mean()/4),
                               seed_sd=float(z.loc[ix,"card_sd"].mean()) if len(seeds)>1 else None))
            data[arm][phase].append(z)
    picked={};coeffs=[];calendars={}
    for arm,parts in data.items():
        d=pd.concat(parts["dev"],ignore_index=True);f=raw_frame(d);h,_,_=priors(d,f)
        for phase,src in parts.items():
            if not src:continue
            q=pd.concat(src,ignore_index=True);result,co=eval_packet(q,h,arm,phase)
            picked.update({(arm,phase,*k):v for k,v in result.items()})
            co["arm"]=arm;co["phase"]=phase;coeffs.append(co)
            for scope in ["all","observed_only"]:
                z=q if scope=="all" else q[q.true_observed]
                weeks=pd.PeriodIndex(pd.to_datetime(z.sales_day).dt.to_period("W-SUN").unique()).sort_values()
                if (phase,scope) in calendars:chk(calendars[phase,scope].equals(weeks),"week calendar drift")
                else:calendars[phase,scope]=weeks
    t15=[];obs=[];ci=[]
    for scope in ("all","observed_only"):
        wk=calendars["dev",scope]; draws=np.random.default_rng(42).integers(0,len(wk),(5000,len(wk)))
        for policy in ["A_BASE","A_EB"]:
            x,y=[picked[arm,"dev",scope,policy] for arm in arms]
            ci+= [dict(pool=scope,policy=policy,**m) for m in ci_pair(x,y,wk,draws)]
            for arm,z in zip(arms,(x,y)):
                st=r.policy.stats(picked[arm,"stress",scope,policy]) if (arm,"stress",scope,policy) in picked else None
                expose=f"{st['n']}单 · {100*st['unb']:.2f}% · {st['pure']:+g}U / {st['w']:+.2f}W" if st and st["n"] else "未跑压力"
                row=r.guard.row15(arm+" / "+policy,z,len(wk),expose)
                (t15 if scope=="all" else obs).append(row if scope=="all" else dict(zip(r.report.OBS,[row[k] for k in ["方案 / 版本","注数","不败率","纯 unit","实水 PnL","实际 ROI"]])))
    if not smoke:
        # active.json is the authority, but neither a config pointer nor unmatched historic receipts are a same-window evaluation.
        t15.insert(0,{"方案 / 版本":"active.json 现役（同窗签名未提供）"})
        obs.insert(0,{"方案":"active.json 现役（同窗签名未提供）"})
    for file,rows in [("all15",t15),("observed6",obs),("card_proper_scores",bm),("paired_week_ci",ci)]:
        pd.DataFrame(rows).to_csv(out/(file+".csv"),index=False,encoding="utf-8-sig")
    pd.concat(coeffs,ignore_index=True).to_csv(out/"coefficients.csv",index=False,encoding="utf-8-sig")
    pd.concat(picked.values(),ignore_index=True).to_parquet(out/"picks.parquet",index=False)
    r.write(out/"receipt.json",dict(smoke=smoke,source=a.DEV,seeds=seeds,windows=wins,anchor_gc=proof,gc_fits=0,
                                  pressure_calibration=False,physical_fits=0,files={p.name:a.sha(p) for p in out.iterdir()}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("cells","gc","plan","out"):p.add_argument("--"+n,required=True,type=Path)
    p.add_argument("--smoke-window");p.add_argument("--seed",type=int,default=42)
    v=p.parse_args();doc=a.read(v.plan);wins=[v.smoke_window] if v.smoke_window else list(doc)
    for base in (v.cells,v.gc,c.BASE,r.MAIN):chk(not v.out.resolve().is_relative_to(base.resolve()),"protected output")
    evaluate(v.cells,v.gc,doc,v.out,wins,[v.seed] if v.smoke_window else c.SEEDS,bool(v.smoke_window))

# 原 A_EB 零训练校准器（原函数原样抽取，避免改实验晶格）
def ns(a):return pd.to_datetime(a,utc=True).astype('datetime64[ns, UTC]').astype('int64').to_numpy()
def priors(q,f):
    c=_LiveReplay(f,ev_floor=.10,water_min=.70)
    q['pnb']=f[P[2:]].sum(axis=1).to_numpy();q['y_nb']=q.unit.ge(0).astype(np.int8)
    p=q.iloc[c.pool.rowid.to_numpy(np.int64)].copy()
    p=p[p.ev_unit.gt(.10)].sort_values(['decision_at','ev_unit','match_id','opportunity_key'],ascending=[True,False,True,True],kind='stable')
    z=p.drop_duplicates(['decision_at','match_id','mcat','price_origin']).copy()
    z['ready_ns']=np.maximum(ns(z.label_available_at),ns(z.kickoff_utc+pd.Timedelta(minutes=150)))
    z['label_ok']=z.label_available_at.notna()&(z.label_available_at>=z.kickoff_utc)&z.unit.isin(U)
    chk(q.true_observed.equals(q.price_origin.eq('observed')),'non-true observed source in strict pool')
    chk(q.mcat.isin(M).all() and q.price_origin.isin(S).all(),'unregistered group')
    return z,p,c
def affine(z,xc,yc,prior,weighted):
    """Nonnegative slope, closed-form weighted least squares. n is independent fixture count.
    Same k=100 at all levels, no tuning; sparse estimates shrink to parent; empty returns parent exactly."""
    n=z.match_id.nunique()
    if not n:return np.array(prior,float),np.array(prior,float),0,0.,False
    xx=z[xc].to_numpy(float);yy=z[yc].to_numpy(float)
    w=(1/z.groupby('match_id')[xc].transform('size')).to_numpy(float) if weighted else np.ones(len(z))
    mx=np.average(xx,weights=w);my=np.average(yy,weights=w);vx=np.average((xx-mx)**2,weights=w)
    if vx<=1e-12:
        # No identified slope: retain parent slope, update level only by mean residual.
        sl=float(prior[1])
    else:sl=max(0.,float(np.average((xx-mx)*(yy-my),weights=w)/vx))
    est=np.array([my-sl*mx,sl]);sh=n/(n+KSH)
    applied=sh*est+(1-sh)*np.array(prior)
    return applied,est,n,float(sh),True
def coefficients(z,cut,month):
    # Use only previous validation months, strict label knowability, no current wave labels.
    cap=pd.Timestamp(cut);mask=(z.decision_at<cap)&(z.kickoff_utc<cap)&z.label_ok&(z.ready_ns<cap.value)&z.season.ne('2026-27')
    a=z.loc[mask].copy();chk(a.season.ne('2026-27').all() and (a.ready_ns<cap.value).all(),'future/pressure in calibration')
    r=[];coeff={}
    for target,xc,yc in [('U','ev_unit','unit'),('NB','pnb','y_nb')]:
        # Top group per fixture; global weights sum to 1 per fixture.
        g,g0,n,sh,est=affine(a,xc,yc,[0,1],True)
        coeff['global',target]=g
        r.append(dict(window_id=month,cutoff=cap.isoformat(),scope='global',mcat='ALL',source='ALL',target=target,n_fixtures=n,n_rows=len(a),weight=sh,intercept=g[0],slope=g[1],local_intercept=g0[0],local_slope=g0[1],estimated=est,last_ready_ns=int(a.ready_ns.max()) if len(a) else -1,last_fixture_ns=int(ns(a.kickoff_utc).max()) if len(a) else -1))
        for m in M:
            for s in S:
                b=a[a.mcat.eq(m)&a.price_origin.eq(s)]
                h,h0,n0,w,estimated=affine(b,xc,yc,g,False)
                coeff[m,s,target]=h
                r.append(dict(window_id=month,cutoff=cap.isoformat(),scope='group',mcat=m,source=s,target=target,n_fixtures=n0,n_rows=len(b),weight=w,intercept=h[0],slope=h[1],local_intercept=h0[0],local_slope=h0[1],estimated=estimated,last_ready_ns=int(b.ready_ns.max()) if len(b) else -1,last_fixture_ns=int(ns(b.kickoff_utc).max()) if len(b) else -1))
    return coeff,r
def apply(q,f,z,part,*,month_cutoff=None):
    q['pnb']=f[P[2:]].sum(axis=1).to_numpy();q['y_nb']=q.unit.ge(0).astype(np.int8)
    # Only calibrated inside the predeclared predictive positive tail. Outside keep raw EV <= 0.10. Never make
    # an extrapolated negative/opposite raw score an eligible award. A calibration score is not a new five-state output.
    for a in ['G','E']:
        q[a+'_U']=q.ev_unit.copy();q[a+'_NB']=q.pnb.copy()
    rows=[];q['fit_cutoff']=''
    legal=(q.legal_mask.to_numpy(np.int64)[:,None] & (1<<np.arange(5)))!=0
    l=np.min(np.where(legal,U,np.inf),axis=1);h=np.max(np.where(legal,U,-np.inf),axis=1);nblo=(~legal[:,:2].any(1)).astype(float);nbhi=legal[:,2:].any(1).astype(float)
    for win,x in q.groupby('window_id',sort=True):
        if win=='freeze':
            cut=pd.Timestamp('2026-07-01',tz='UTC')
        else:
            # Fixed conservative month boundary minus known T-20; no use of current month outcomes.
            cut=pd.Timestamp(win[-7:]+'-01',tz='UTC')-pd.Timedelta(minutes=20)
        if month_cutoff is not None:
            chk(win!='freeze','monthly scorer cannot use frozen stress')
            cut=month_cutoff(win[-7:])
        chk((x.decision_at>=cut).all(),'calibration cutoff after decision')
        coeff,r=coefficients(z,cut,win);rows+=r
        q.loc[x.index,'fit_cutoff']=cut.isoformat()
        tail=x[x.ev_unit.gt(.10)];ix=tail.index.to_numpy(np.int64)
        for prefix,target,xc in [('G','U','ev_unit'),('G','NB','pnb')]:
            aa,bb=coeff['global',target]
            y=aa+bb*tail[xc].to_numpy()
            lo,hi=(l[ix],h[ix]) if target=='U' else (nblo[ix],nbhi[ix])
            q.loc[ix,prefix+'_'+target]=np.clip(y,lo,hi)
        for (m,s),g in tail.groupby(['mcat','price_origin'],sort=False):
            ix=g.index.to_numpy(np.int64)
            for target,xc in [('U','ev_unit'),('NB','pnb')]:
                a,b=coeff[m,s,target]
                lo,hi=(l[ix],h[ix]) if target=='U' else (nblo[ix],nbhi[ix])
                q.loc[ix,'E_'+target]=np.clip(a+b*g[xc].to_numpy(),lo,hi)
    for c in ['G_U','E_U','G_NB','E_NB']:chk(np.isfinite(q[c]).all(),c+' invalid')
    return q,pd.DataFrame(rows)

if __name__=="__main__":main()
