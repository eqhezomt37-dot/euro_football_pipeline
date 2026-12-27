"""Stage-5B Z1: same-fixture contract utility audit using frozen predictions."""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "receipts/stage5b_min_mech"
MAIN = Path(r"D:\euro_football_pipeline")
KEY = ["match_id", "market_key", "side_tag", "line", "is_half", "is_star"]
P5 = ["p_loss", "p_half_loss", "p_push", "p_half_win", "p_win"]
ARMS = ("Z1-A", "Z1-B", "Z1-C")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _pick(df, score, clock, policy, s4):
    if "window_id" not in df:
        df = df.assign(window_id=df.season.astype(str) + "_" + df.kickoff_utc.dt.strftime("%Y-%m"))
    picked = s4.policy_picks(df, score, clock, policy, "dual_eq")
    return picked.drop_duplicates(KEY).copy()


def _utility(frame):
    p = frame[P5].to_numpy(dtype=np.float64)
    frame = frame.copy()
    frame["EV_unit_calc"] = (p[:, 4] - p[:, 0]) + .5 * (p[:, 3] - p[:, 1])
    frame["EW"] = frame.hk_odds.to_numpy(dtype=np.float64) * (p[:, 4] + .5*p[:, 3]) - (p[:, 0] + .5*p[:, 1])
    frame["P_win"] = p[:, 4] + p[:, 3]
    frame["P_unb"] = p[:, 2] + p[:, 3] + p[:, 4]
    return frame


def select_contracts(candidates, original):
    """注册的 Z1-B/C 池内选约；主账不在水门失败后补位，fallback 另行返回。"""
    bpool=candidates.loc[candidates.EW.ge(0)]
    b=(bpool.sort_values(["EW","EV_unit_calc",*KEY],ascending=[False,False]+[True]*len(KEY),kind="stable").iloc[0]
       if not bpool.empty else None)
    cpool=candidates.loc[candidates.EW.ge(0)&candidates.P_win.ge(original.P_win)]
    c=(cpool.sort_values(["P_unb","EW",*KEY],ascending=[False,False]+[True]*len(KEY),kind="stable").iloc[0]
       if not cpool.empty else None)
    return b,c,(original if c is None else c)


def _outcome(frame):
    unit = frame.unit.to_numpy(dtype=np.float64)
    return dict(unbeaten_rate=float(np.mean(unit >= 0)), win_rate=float(np.mean(unit > 0)),
                push_rate=float(np.mean(unit == 0)), unit_total=float(unit.sum()),
                water_total=float(frame.water.sum()), water_per_pick=float(frame.water.mean()))


def _dd(frame, field):
    z = frame.sort_values(["kickoff_utc", *KEY], kind="stable")
    vals = z[field].to_numpy(dtype=np.float64)
    curve = np.r_[0., vals.cumsum()]
    return float((np.maximum.accumulate(curve) - curve).max())


def _metrics(frame):
    m = _outcome(frame)
    z = frame.sort_values(["kickoff_utc", *KEY], kind="stable")
    bad = z.unit.to_numpy(dtype=np.float64) < 0
    max_run = run = 0
    by_day = z.assign(_loss=bad).groupby("sales_day", sort=True)._loss.sum()
    for v in bad:
        run = run + 1 if v else 0
        max_run = max(max_run, run)
    daily=z.groupby("sales_day",sort=True).water.sum().to_numpy(dtype=np.float64)
    daily_curve=np.r_[0.,daily.cumsum()]
    m.update(n=int(len(z)), daily_maxdd_w=float((np.maximum.accumulate(daily_curve)-daily_curve).max()),
             pick_maxdd_w=_dd(z, "water"), longest_loss=int(max_run),
             goal_share=float(z.mcat.eq("goal").mean()), corner_share=float(z.mcat.eq("corner").mean()),
             card_share=float(z.mcat.eq("card").mean()))
    return m


def _block_boot(a, b, block_days, rng, B=2000):
    days=np.array(sorted(a.sales_day.unique()),dtype=object)
    if not len(days): raise ValueError("paired bootstrap has no original pick dates")
    blocks=[np.arange(i,min(i+block_days,len(days)),dtype=np.int64) for i in range(0,len(days),block_days)]
    def daily(frame):
        z=frame.assign(_ub=frame.unit.ge(0).astype(np.int64),_win=frame.unit.gt(0).astype(np.int64),_push=frame.unit.eq(0).astype(np.int64))
        g=z.groupby("sales_day",sort=True).agg(n=("unit","size"),ub=("_ub","sum"),win=("_win","sum"),push=("_push","sum"),water=("water","sum"))
        g=g.reindex(days,fill_value=0)
        return g[["n","ub","win","push","water"]].to_numpy(dtype=np.float64)
    ad=daily(a); bd=daily(b)
    def values(sum_a,sum_b):
        na,nb=sum_a[:,0],sum_b[:,0]
        return {"unbeaten_rate":np.divide(sum_b[:,1],nb,out=np.zeros_like(nb),where=nb>0)-np.divide(sum_a[:,1],na,out=np.zeros_like(na),where=na>0),
                "win_rate":np.divide(sum_b[:,2],nb,out=np.zeros_like(nb),where=nb>0)-np.divide(sum_a[:,2],na,out=np.zeros_like(na),where=na>0),
                "push_rate":np.divide(sum_b[:,3],nb,out=np.zeros_like(nb),where=nb>0)-np.divide(sum_a[:,3],na,out=np.zeros_like(na),where=na>0),
                "water_total":sum_b[:,4]-sum_a[:,4],
                "water_per_pick":np.divide(sum_b[:,4],nb,out=np.zeros_like(nb),where=nb>0)-np.divide(sum_a[:,4],na,out=np.zeros_like(na),where=na>0),
                "ub_per_orig_fixture":np.divide(sum_b[:,1]-sum_a[:,1],na,out=np.zeros_like(na),where=na>0),
                "retain_rate":np.divide(nb-na,na,out=np.zeros_like(na),where=na>0)}
    point=values(ad.sum(0,keepdims=True),bd.sum(0,keepdims=True))
    picks=rng.integers(0,len(blocks),size=(B,len(blocks)),dtype=np.int64)
    sims={key:np.empty(B,dtype=np.float64) for key in point}
    block_sums_a=np.stack([ad[ix].sum(0) for ix in blocks]); block_sums_b=np.stack([bd[ix].sum(0) for ix in blocks])
    for j,choice in enumerate(picks):
        sa=block_sums_a[choice].sum(0,keepdims=True); sb=block_sums_b[choice].sum(0,keepdims=True)
        for key,val in values(sa,sb).items(): sims[key][j]=val
    rows=[]
    for metric in point:
        samples=sims[metric]; rows.append(dict(metric=metric,point=float(point[metric][0]),ci95_low=float(np.quantile(samples,.025)),ci95_high=float(np.quantile(samples,.975)),
                         p_two_sided=float(min(1.,2*min(np.mean(samples<=0),np.mean(samples>=0)))),block_days=block_days))
    return rows


def run():
    started=time.perf_counter(); OUT.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(MAIN))
    policy=_load("s5b_authoritative_policy", MAIN/"products/policy.py")
    s4=_load("s5b_s4", HERE/"s4_champion_attribution.py")
    summaries=[]; boot=[]; comp=[]; causal=[]; full={}
    for ci,(clock,path) in enumerate((("Early",ROOT/"artifacts/m3_v34_h2h/cache/v4_early_dual_oof.parquet"),("T20",ROOT/"artifacts/m3_v34_h2h/cache/v4_live_t20_dual_oof.parquet")),1):
        d=pd.read_parquet(path)
        if d.match_id.dtype != np.dtype("int64") or d.season.eq("2026-27").sum()!=0: raise ValueError("Z1 ID or exposure season boundary failed")
        d["water"]=np.where(d.unit.gt(0),d.unit*d.hk_odds,d.unit)
        d=_utility(d)
        gate=.70 if clock=="Early" else .60
        pA=_pick(d,d.ev_unit.to_numpy(dtype=np.float64),clock,policy,s4)
        # The official selector returns its execution schema; attach frozen prediction/settlement fields by exact contract key.
        keep=[*KEY,"season","league","mcat","kind","market","price_origin","hk_odds","kickoff_utc","sales_day","unit","water",*P5,"EV_unit_calc","EW","P_win","P_unb"]
        pA=pA.merge(d[keep],on=KEY,how="left",validate="one_to_one",suffixes=("","_frozen"))
        expected=1841 if clock=="Early" else 1849
        if len(pA)!=expected: raise ValueError(f"{clock} authoritative pick count {len(pA)} != {expected}")
        r5=pd.read_csv(HERE/"receipts/stage4_champion_attrib/r5_mirror.csv",encoding="utf-8-sig")
        reference=r5.loc[r5.clock.eq(clock)&r5.model.eq("DUAL_eq")&r5.variant.eq("original")]
        if len(reference)!=1 or int(reference.picks.iloc[0])!=len(pA) or not np.isclose(float(reference.unit.iloc[0]),pA.unit.sum()) or not np.isclose(float(reference.water.iloc[0]),pA.water.sum()):
            raise ValueError(f"{clock}: official selector output differs from Stage-4 DUAL_eq original receipt")
        chosen={"Z1-A":pA}
        for origin in ("observed","model_derived","all"):
            pool=d.loc[d.price_origin.eq(origin)] if origin!="all" else d
            if origin=="all": base=pA
            else: base=pA.loc[pA.price_origin.eq(origin)]
            # One chosen contract per selected fixture, with original provenance held fixed in the main ledgers.
            rows=[]
            for orig in base.to_dict("records"):
                orig=pd.Series(orig)
                cand=pool.loc[pool.match_id.eq(orig.match_id)&pool.hk_odds.ge(gate)&pool.legal_mask.gt(0)].copy()
                if origin!="all": cand=cand.loc[cand.price_origin.eq(orig.price_origin)]
                original_present=(cand[KEY].eq(orig[KEY]).all(axis=1).any() if not cand.empty else False)
                if not original_present:
                    cand=pd.concat([cand,orig.to_frame().T],ignore_index=True).drop_duplicates(KEY)
                cand["_fixed"] = np.arange(len(cand),dtype=np.int64)
                cand=cand.sort_values(["EV_unit_calc",*KEY],ascending=[False]+[True]*len(KEY),kind="stable")
                arow=cand.loc[cand[KEY].eq(orig[KEY]).all(axis=1)]
                if arow.empty: raise ValueError("original contract missing from legal same-origin candidate pool")
                rows.append((orig,cand,arow.iloc[0]))
            b_rows=[]; c_rows=[]; cf_rows=[]; b_reject=0; c_reject=0
            for orig,cand,arow in rows:
                b,c,cf=select_contracts(cand,arow)
                if c is None: c_reject+=1
                if b is None: b_reject+=1
                else: b_rows.append(b)
                if c is not None: c_rows.append(c)
                cf_rows.append(cf)
            for arm,arr in (("Z1-A",[x[0] for x in rows]),("Z1-B",b_rows),("Z1-C",c_rows),("Z1-C_fallback",cf_rows)):
                f=pd.DataFrame(arr).reset_index(drop=True)
                if arm in ("Z1-A","Z1-C_fallback") and len(f)!=len(base): raise ValueError("equal-coverage Z1 comparison changed fixture count")
                selected_by_match={int(row["match_id"]):row for row in arr}
                replaced=int(sum(tuple(orig[KEY]) != tuple(selected_by_match[int(orig.match_id)][KEY])
                                 for orig,_,_ in rows if int(orig.match_id) in selected_by_match)) if arm in ("Z1-B","Z1-C","Z1-C_fallback") else 0
                m=_metrics(f) if len(f) else {k:np.nan for k in ("unbeaten_rate","win_rate","push_rate","unit_total","water_total","water_per_pick","daily_maxdd_w","pick_maxdd_w","longest_loss","goal_share","corner_share","card_share")}
                m.update(ub_per_orig_fixture=float(f.unit.ge(0).sum()/len(base)) if len(base) else np.nan,
                         retain_rate=float(len(f)/len(base)) if len(base) else np.nan,orig_n=int(len(base)),
                         rejected_n=(b_reject if arm=="Z1-B" else c_reject if arm=="Z1-C" else 0))
                summaries.append(dict(clock=clock,price_origin=origin,arm=arm,replaced_n=replaced,replace_rate=replaced/max(len(f),1),fallback_n=c_reject if arm in ("Z1-C","Z1-C_fallback") else 0,**m))
                if len(f):
                    for mc,g in f.groupby("mcat",sort=True): comp.append(dict(clock=clock,price_origin=origin,arm=arm,mcat=mc,n=len(g),share=len(g)/len(f)))
                    for season,g in f.groupby("season",sort=True):
                        sm=_metrics(g); sm.update(ub_per_orig_fixture=float(g.unit.ge(0).sum()/max(int(base.season.eq(season).sum()),1)),retain_rate=float(len(g)/max(int(base.season.eq(season).sum()),1)),orig_n=int(base.season.eq(season).sum()))
                        summaries.append(dict(clock=clock,price_origin=origin,arm=arm,season=season,replaced_n=0,replace_rate=0.,fallback_n=0,**sm))
                full[(clock,origin,arm)]=f
            ew_reject=int(sum(not bool(cand.EW.ge(0).any()) for _,cand,_ in rows))
            summaries.append(dict(clock=clock,price_origin=origin,arm="Z1-C_ew_gate_diag",n=0,orig_n=len(base),rejected_n=ew_reject,
                                   ub_per_orig_fixture=0.,unbeaten_rate=np.nan,retain_rate=0.,replace_rate=np.nan,fallback_n=ew_reject,
                                   win_rate=np.nan,push_rate=np.nan,unit_total=0.,water_total=0.,water_per_pick=np.nan,daily_maxdd_w=0.,pick_maxdd_w=0.,longest_loss=0,
                                   goal_share=np.nan,corner_share=np.nan,card_share=np.nan,replaced_n=0))
            for arm in ("Z1-B","Z1-C","Z1-C_fallback"):
                aa=full[(clock,origin,"Z1-A")]; bb=full[(clock,origin,arm)]
                for block in (7,28):
                    for row in _block_boot(aa,bb,block,np.random.default_rng(42),2000): boot.append(dict(clock=clock,price_origin=origin,contrast=f"{arm}-Z1-A",**row))
            if origin=="observed":
                for arm in ("Z1-B","Z1-C"):
                    aa=full[(clock,origin,"Z1-A")]; bb=full[(clock,origin,arm)]
                    du=float(bb.unit.ge(0).sum()/len(aa)-aa.unit.ge(0).sum()/len(aa)); dw=float(bb.water.sum()-aa.water.sum())
                    if du>0 and dw>=0: causal.append(dict(clock=clock,arm=arm,triggered=True,delta_unbeaten=du,delta_water_total=dw,method="official selector wave replay required"))
        print(f"[{ci}/2] {clock} authoritative selection and utility done | elapsed={time.perf_counter()-started:.1f}s",flush=True)
    summary_frame=pd.DataFrame(summaries)
    summary_frame["retain_95_guardrail_pass"]=summary_frame.retain_rate.ge(.95)
    pd.DataFrame(summary_frame).to_csv(OUT/"z1_contract_utility_summary.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(boot).to_csv(OUT/"z1_paired_bootstrap.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(comp).to_csv(OUT/"z1_market_composition.csv",index=False,encoding="utf-8-sig")
    if not causal:
        (OUT/"z1_causal_replay.json").write_text(json.dumps({"causal_replay_triggered":False,"reason":"No observed-origin arm met delta_unbeaten > 0 and delta_water_total >= 0."},indent=2),encoding="utf-8-sig")
    else:
        raise RuntimeError("Positive trigger detected; full authoritative wave replay must run before acceptance")
    print(f"[2/2] Z1 receipts written | elapsed={time.perf_counter()-started:.1f}s",flush=True)


if __name__=="__main__": run()
