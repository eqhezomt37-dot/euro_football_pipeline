"""Stage-5B capacity-1: frozen six-window shallow-tree experiment (hard cap: six fits)."""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import ctypes
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.special import softmax

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[2]
MAIN=Path(r"D:\euro_football_pipeline")
SOURCE=Path(r"D:\euro_football_pipeline\artifacts\m3_final_val\t20_pack\big5_live_dev_clean.parquet")
ANCHOR=Path(r"D:\euro_football_pipeline\artifacts\m3_final_val\local_t20_lgbm\big5_live_B04_B_5state_init_score.parquet")
EXPECTED_SOURCE="223d317e728d4551851249e07a0e1328c95b62e7b371f3ddd8c32e26ad1c4b36"
EXPECTED_ANCHOR="2c2e47a68b4fabae39e57aa53e958481eb1339cac526787ae070ea01a975a1fb"
WINDOWS=["2023-24_2023-09","2023-24_2023-11","2024-25_2025-02","2024-25_2025-03","2025-26_2025-10","2025-26_2025-11"]
OUT=HERE/"receipts/stage5b_min_mech"; MODELS=ROOT/"artifacts/m4_pred_arch/s5b_capacity1_runs"
UNITS=np.asarray([-1.,-.5,0.,.5,1.],dtype=np.float64)
MP=["pFL_mkt","pHL_mkt","pP_mkt","pHW_mkt","pFW_mkt"]
P5=["p_loss_seed_42","p_half_loss_seed_42","p_push_seed_42","p_half_win_seed_42","p_win_seed_42"]
KEYS=["window_id","match_id","market","side","line"]
MAX_FITS=6
CAPACITY_PARAMS={"objective":"multiclass","num_class":5,"learning_rate":.03,"max_depth":3,"num_leaves":7,
                 "min_child_samples":100,"subsample":.8,"subsample_freq":1,"colsample_bytree":.8,
                 "reg_alpha":1.,"reg_lambda":25.,"deterministic":True,"seed":42,"num_threads":1,
                 "verbosity":-1,"force_col_wise":True}


def sha_file(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()


def atomic_json(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8-sig"); os.replace(tmp,path)


def below_normal():
    if os.name=="nt":
        k=ctypes.windll.kernel32; k.GetCurrentProcess.restype=ctypes.c_void_p
        k.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint32]
        if not k.SetPriorityClass(k.GetCurrentProcess(),0x4000): raise OSError("BelowNormal priority failed")


def row_prior(prior,mask):
    bits=((np.asarray(mask,dtype=np.int64)[:,None]>>np.arange(5))&1).astype(bool)
    p=np.asarray(prior,dtype=np.float64).copy(); p[~bits]=0.; sums=p.sum(1)
    bad=~np.isfinite(sums)|(sums<=0); p[bad]=bits[bad]/bits[bad].sum(1,keepdims=True); p/=p.sum(1,keepdims=True)
    return p


def fit(X,y,mask,prior,features):
    import lightgbm as lgb
    params=dict(CAPACITY_PARAMS)
    ds=lgb.Dataset(np.asarray(X,dtype=np.float64),label=np.asarray(y,dtype=np.int64),weight=np.ones(len(y),dtype=np.float64),
                   init_score=np.log(np.maximum(row_prior(prior,mask),1e-35)),feature_name=list(features))
    t=time.perf_counter(); model=lgb.train(params,ds,num_boost_round=400); return model,time.perf_counter()-t,params


def predict(model,X,mask,prior):
    legal=((np.asarray(mask,dtype=np.int64)[:,None]>>np.arange(5))&1).astype(bool)
    raw=model.predict(np.asarray(X,dtype=np.float64),raw_score=True,num_threads=1)+np.log(np.maximum(row_prior(prior,mask),1e-35))
    p=softmax(raw,axis=1); p[~legal]=0.; p/=p.sum(1,keepdims=True)
    illegal=float(np.max(np.abs(p[~legal]),initial=0.)); return p,illegal


def eval_metrics(frame,prob):
    prob=np.asarray(prob,dtype=np.float64)
    ordered=frame.assign(_eval_pos=np.arange(len(frame),dtype=np.int64)).sort_values(["kickoff_utc",*KEYS],kind="stable")
    prob=prob[ordered._eval_pos.to_numpy(dtype=np.int64)]; frame=ordered
    unit=frame.unit.to_numpy(dtype=np.float64); odds=frame.hk_odds.to_numpy(dtype=np.float64)
    water=np.where(unit>0,unit*odds,unit); cls=np.searchsorted(UNITS,unit); chosen=prob[np.arange(len(prob)),cls]
    rps=((np.cumsum(prob,axis=1)[:,:4]-np.cumsum(np.eye(5)[cls],axis=1)[:,:4])**2).mean(axis=1)
    pred_unb=prob[:,2:].sum(axis=1); bins=np.minimum(np.floor(10*pred_unb).astype(np.int64),9)
    ece=float(np.abs(np.bincount(bins,weights=(unit>=0).astype(np.float64)-pred_unb,minlength=10)).sum()/len(unit)) if len(unit) else np.nan
    curve=np.r_[0.,water.cumsum()]; daily=frame.assign(_water=water).groupby("sales_day",sort=True)._water.sum().to_numpy(dtype=np.float64) if "sales_day" in frame else water
    daily_curve=np.r_[0.,daily.cumsum()]; loss=unit<0; longest=run=0
    for is_loss in loss:
        run=run+1 if is_loss else 0; longest=max(longest,run)
    return {"n":int(len(frame)),"mean_ev":float((prob@UNITS).mean()) if len(frame) else np.nan,"avg_unit":float(unit.mean()) if len(frame) else np.nan,
            "overconfidence_gap":float((prob@UNITS).mean()-unit.mean()) if len(frame) else np.nan,"win_rate":float((unit>0).mean()) if len(frame) else np.nan,
            "push_rate":float((unit==0).mean()) if len(frame) else np.nan,"unbeaten_rate":float((unit>=0).mean()) if len(frame) else np.nan,
            "water_total":float(water.sum()),"water_per_pick":float(water.mean()) if len(frame) else np.nan,
            "maxdd_w":float((np.maximum.accumulate(curve)-curve).max()),"daily_maxdd_w":float((np.maximum.accumulate(daily_curve)-daily_curve).max()),"longest_loss":int(longest),"ll":float(-np.log(np.clip(chosen,1e-15,1.)).mean()) if len(frame) else np.nan,
            "rps":float(rps.mean()) if len(frame) else np.nan,"ece":ece,"ic":float(pd.Series(prob@UNITS).corr(pd.Series(unit),method="spearman")) if len(frame)>1 else np.nan}


def choose_top(frame,prob,gate=None):
    z=frame.copy(); p=np.asarray(prob,dtype=np.float64); z["_ev"]=p@UNITS
    if gate is not None: z=z.loc[z.hk_odds.ge(gate)].copy()
    z=z.sort_values(["_ev",*KEYS],ascending=[False]+[True]*len(KEYS),kind="stable").drop_duplicates("match_id")
    return z


def paired_bootstrap(a,b,block_days,seed=42,B=2000):
    days=np.array(sorted(set(a.sales_day)|set(b.sales_day)),dtype=object)
    if not len(days): raise ValueError("capacity bootstrap has no paired dates")
    blocks=[np.arange(i,min(i+block_days,len(days)),dtype=np.int64) for i in range(0,len(days),block_days)]
    def daily(z):
        g=z.assign(_ub=z.unit.ge(0).astype(np.int64),_win=z.unit.gt(0).astype(np.int64),_push=z.unit.eq(0).astype(np.int64))
        return g.groupby("sales_day",sort=True).agg(n=("unit","size"),ub=("_ub","sum"),win=("_win","sum"),push=("_push","sum"),water=("water","sum")).reindex(days,fill_value=0).to_numpy(dtype=np.float64)
    da,db=daily(a),daily(b); choices=np.random.default_rng(seed).integers(0,len(blocks),size=(B,len(blocks)),dtype=np.int64)
    names=("unbeaten_rate","win_rate","push_rate","water_total","water_per_pick"); samples={n:np.empty(B,dtype=np.float64) for n in names}
    ba=np.stack([da[x].sum(0) for x in blocks]); bb=np.stack([db[x].sum(0) for x in blocks])
    def values(x,y):
        return {"unbeaten_rate":y[1]/y[0]-x[1]/x[0],"win_rate":y[2]/y[0]-x[2]/x[0],"push_rate":y[3]/y[0]-x[3]/x[0],"water_total":y[4]-x[4],"water_per_pick":y[4]/y[0]-x[4]/x[0]}
    point=values(da.sum(0),db.sum(0))
    for i,row in enumerate(choices):
        x=ba[row].sum(0); y=bb[row].sum(0)
        for metric,val in values(x,y).items(): samples[metric][i]=val
    return [{"metric":m,"point":float(point[m]),"ci95_low":float(np.quantile(samples[m],.025)),"ci95_high":float(np.quantile(samples[m],.975)),
             "p_two_sided":float(min(1.,2*min(np.mean(samples[m]<=0),np.mean(samples[m]>=0)))),"block_days":block_days} for m in names]


def pair_hit_bootstrap(a,b,block_days,seed=42,B=2000):
    days=np.array(sorted(set(a.sales_day)|set(b.sales_day)),dtype=object); blocks=[np.arange(i,min(i+block_days,len(days)),dtype=np.int64) for i in range(0,len(days),block_days)]
    aa=a.groupby("sales_day",sort=True)._hit.agg(["sum","count"]).reindex(days,fill_value=0).to_numpy(dtype=np.float64)
    bb=b.groupby("sales_day",sort=True)._hit.agg(["sum","count"]).reindex(days,fill_value=0).to_numpy(dtype=np.float64)
    ba=np.stack([aa[x].sum(0) for x in blocks]); bc=np.stack([bb[x].sum(0) for x in blocks]); rng=np.random.default_rng(seed)
    draws=rng.integers(0,len(blocks),size=(B,len(blocks)),dtype=np.int64); sims=np.empty(B,dtype=np.float64)
    for i,ch in enumerate(draws):
        x=ba[ch].sum(0); y=bc[ch].sum(0); sims[i]=y[0]/y[1]-x[0]/x[1]
    point=float(b._hit.mean()-a._hit.mean())
    return dict(metric="l1_direction_hit_rate",point=point,ci95_low=float(np.quantile(sims,.025)),ci95_high=float(np.quantile(sims,.975)),
                p_two_sided=float(min(1.,2*min(np.mean(sims<=0),np.mean(sims>=0)))),block_days=block_days)


def main():
    start=time.perf_counter(); OUT.mkdir(parents=True,exist_ok=True); below_normal()
    # 0-fit hard gate; no training statement occurs before every check is complete.
    if sha_file(SOURCE)!=EXPECTED_SOURCE: raise ValueError("frozen input SHA mismatch")
    if sha_file(ANCHOR)!=EXPECTED_ANCHOR: raise ValueError("frozen A_seed42 SHA mismatch")
    with pq.ParquetFile(SOURCE) as pf:
        if pf.schema_arrow.field("match_id").type!=pa.int64(): raise ValueError("training match_id physical dtype is not int64")
    src=pd.read_parquet(SOURCE); a=pd.read_parquet(ANCHOR)
    if src.match_id.dtype!=np.dtype("int64") or src.season.eq("2026-27").sum()!=0: raise ValueError("source ID or 2026-27 check failed")
    if a.match_id.dtype!=np.dtype("int64") or a.season.eq("2026-27").sum()!=0 or any(c not in a for c in P5): raise ValueError("anchor schema/season check failed")
    sys_path=str(MAIN)
    import sys; sys.path.insert(0,sys_path)
    from products.settlement import five_state_geometry
    from scripts import kaggle_m3_batch4_runner as b4
    from scripts import kaggle_m3_six_cell_map as base
    from eval_stats_unified import sales_day
    cfg=base.load_config(); features=list(cfg["tracks"]["big5_live"]["full_features"])
    if len(features)!=54: raise ValueError(f"frozen B04_B feature count changed: {len(features)}")
    src=base.prepare(src,"big5_live",cfg,allow_m008_floor_proxy=True); src=b4.enrich(b4.contract_quotes(src),"B04_B")
    src=src.loc[~src.season.astype(str).eq("2026-27")].copy()
    folds={}
    for name,tr_idx,va_idx in base.windows(src,cfg,0):
        tr=src.loc[tr_idx].reset_index(drop=True); va=src.loc[va_idx].assign(window_id=name).reset_index(drop=True)
        _,_,valid_mask=five_state_geometry(va); va["legal_mask"]=valid_mask.astype(np.int64); va["sales_day"]=sales_day(va)
        folds[name]=(tr,va)
    ref=json.loads((HERE/"receipts/p6_s31w_precheck.json").read_text(encoding="utf-8-sig")); refrows={x["window_id"]:x for x in ref["windows"]}
    for w in WINDOWS:
        tr,va=folds[w]; _,_,mt=five_state_geometry(tr); _,_,mv=five_state_geometry(va)
        pt=row_prior(tr[MP].to_numpy(dtype=np.float64),mt); pv=row_prior(va[MP].to_numpy(dtype=np.float64),mv)
        rr=refrows[w]
        if len(tr)!=rr["train_rows"] or len(va)!=rr["val_rows"]: raise ValueError(f"{w}: row count mismatch")
        if hashlib.sha256(pt.tobytes()).hexdigest()!=rr["train_prior_sha256"] or hashlib.sha256(pv.tobytes()).hexdigest()!=rr["val_prior_sha256"]: raise ValueError(f"{w}: prior fingerprint mismatch")
        keys=va[KEYS].copy(); keys.match_id=keys.match_id.to_numpy(dtype=np.int64); keys.line=pd.to_numeric(keys.line).round(6)
        right=a.loc[a.window_id.eq(w),KEYS+P5].copy(); right.match_id=right.match_id.to_numpy(dtype=np.int64); right.line=pd.to_numeric(right.line).round(6)
        anchor_view=a.loc[a.window_id.eq(w),KEYS+P5+["legal_mask"]].copy()
        anchor_view["_anchor_ix"]=np.arange(len(anchor_view),dtype=np.int64)
        anchor_view.match_id=anchor_view.match_id.to_numpy(dtype=np.int64); anchor_view.line=pd.to_numeric(anchor_view.line).round(6)
        join=keys.assign(_row=np.arange(len(keys),dtype=np.int64)).merge(anchor_view,on=KEYS,how="left",indicator=True,validate="one_to_one",sort=False)
        if not join._merge.eq("both").all(): raise ValueError(f"{w}: anchor coverage incomplete")
        aligned=anchor_view.iloc[join.sort_values("_row",kind="stable")._anchor_ix.to_numpy(dtype=np.int64)]
        ap=aligned[P5].to_numpy(dtype=np.float64)
        legal=((mv[:,None]>>np.arange(5))&1).astype(bool)
        if not np.array_equal(aligned.legal_mask.to_numpy(dtype=np.int64),mv): raise ValueError(f"{w}: anchor legal mask mismatch")
        if not np.isfinite(ap).all() or not np.allclose(ap.sum(1),1.,atol=1e-12,rtol=0) or np.max(np.abs(ap[~legal]),initial=0.)!=0.: raise ValueError(f"{w}: invalid A_seed42 probability mass")
    selected_rows=sum(len(folds[w][1]) for w in WINDOWS)
    if selected_rows!=37376: raise ValueError(f"6-window validation rows unexpected: {selected_rows}")
    window_fixtures=pd.Index(np.concatenate([folds[w][1].match_id.to_numpy(dtype=np.int64) for w in WINDOWS])).nunique()
    if window_fixtures!=1045: raise ValueError(f"6-window unique fixtures unexpected: {window_fixtures}")
    pre={"status":"PASS","source_sha256":EXPECTED_SOURCE,"anchor_sha256":EXPECTED_ANCHOR,"match_id_dtype":"int64","season_2026_27_rows":0,
         "window_ids":WINDOWS,"window_checks":[{"window_id":w,"train_rows":len(folds[w][0]),"val_rows":len(folds[w][1]),"train_prior_sha256":refrows[w]["train_prior_sha256"],"val_prior_sha256":refrows[w]["val_prior_sha256"]} for w in WINDOWS],
         "A_seed42_covered_rows":selected_rows,"invalid_probability_mass":0.0}
    atomic_json(OUT/"s5b_anchor_precheck.json",pre)
    print(f"[0/6] anchor precheck PASS ({time.perf_counter()-start:.1f}s); exact six-fit budget frozen",flush=True)
    MODELS.mkdir(parents=True,exist_ok=True)
    ledger_path=OUT/"s5b_capacity1_fit_ledger.json"
    ledger=json.loads(ledger_path.read_text(encoding="utf-8-sig"))["windows"] if ledger_path.exists() else []
    if len(ledger)>MAX_FITS or any(x.get("window_id") not in WINDOWS[:len(ledger)] for x in ledger): raise RuntimeError("persisted capacity ledger is invalid; refusing any refit")
    if any(MODELS.glob("*.lgb.txt")) and not ledger: raise RuntimeError("unledgered capacity model exists; refusing any fit")
    if ledger and not all((MODELS/f"{w}.lgb.txt").is_file() for w in WINDOWS[:len(ledger)]): raise RuntimeError("a counted physical fit lacks its model checkpoint; refusing refit")
    cap=[]
    for i,w in enumerate(WINDOWS,1):
        tr,va=folds[w]; _,_,mt=five_state_geometry(tr); _,_,mv=five_state_geometry(va)
        y=np.searchsorted(UNITS,tr.unit.to_numpy(dtype=np.float64)).astype(np.int64)
        import lightgbm as lgb
        modelpath=MODELS/f"{w}.lgb.txt"; recovered=bool(modelpath.is_file())
        prior_record=next((item for item in ledger if item.get("window_id")==w),{})
        if recovered:
            # Reuse an already-counted checkpoint after a prior cold-load API error; never refit that window.
            model=lgb.Booster(model_str=modelpath.read_text(encoding="utf-8")); sec=prior_record.get("fit_seconds"); params=prior_record.get("params",{"checkpoint_reused":True})
        else:
            if len(ledger)>=MAX_FITS: raise RuntimeError("hard six-fit budget reached before remaining windows")
            ledger.append({"window_id":w,"fit_count":1,"state":"FIT_STARTED"})
            atomic_json(ledger_path,{"actual_physical_fits":len(ledger),"max_allowed":MAX_FITS,"windows":ledger})
            model,sec,params=fit(tr.loc[:,features].to_numpy(dtype=np.float64),y,mt,tr[MP].to_numpy(dtype=np.float64),features)
            tmp=modelpath.with_suffix(".tmp"); tmp.write_text(model.model_to_string(),encoding="utf-8"); os.replace(tmp,modelpath)
        inf=time.perf_counter(); warm,il1=predict(model,va.loc[:,features].to_numpy(dtype=np.float64),mv,va[MP].to_numpy(dtype=np.float64)); infer=time.perf_counter()-inf
        cold_model=lgb.Booster(model_str=modelpath.read_text(encoding="utf-8")); cold,il2=predict(cold_model,va.loc[:,features].to_numpy(dtype=np.float64),mv,va[MP].to_numpy(dtype=np.float64))
        err=float(np.max(np.abs(warm-cold),initial=0.)); illegal=max(il1,il2)
        if err!=0.0 or illegal!=0.0: raise ValueError(f"{w}: cold lifecycle failed max_diff={err} illegal={illegal}")
        record={"window_id":w,"fit_count":1,"state":"VERIFIED","fit_seconds":sec,
                "fit_seconds_note":prior_record.get("fit_seconds_note") if sec is None else None,
                "checkpoint_reused":bool(prior_record.get("checkpoint_reused",False)) if recovered else False,"infer_seconds":infer,"model_bytes":modelpath.stat().st_size,
                "total_leaves":int(sum(t["num_leaves"] for t in model.dump_model()["tree_info"])),"max_warm_cold":err,"max_illegal":illegal,"model_path":str(modelpath),"params":params}
        if recovered:
            prior_index=next(i for i,item in enumerate(ledger) if item.get("window_id")==w)
            ledger[prior_index]=record
        else: ledger[-1]=record
        atomic_json(ledger_path,{"actual_physical_fits":len(ledger),"max_allowed":MAX_FITS,"windows":ledger})
        out_cols=[*KEYS,"season","mcat","price_origin","hk_odds","kickoff_utc","sales_day","unit","legal_mask"]
        out_cols.extend(c for c in ("is_star","is_half") if c in va and c not in out_cols)
        out=va[out_cols].copy()
        pcols=["p_loss_seed_42","p_half_loss_seed_42","p_push_seed_42","p_half_win_seed_42","p_win_seed_42"]
        ar=a.loc[a.window_id.eq(w),KEYS+pcols].copy(); out["_ix"]=np.arange(len(out),dtype=np.int64)
        keys=out[KEYS].copy(); keys.match_id=keys.match_id.to_numpy(dtype=np.int64); keys.line=pd.to_numeric(keys.line).round(6)
        ar.match_id=ar.match_id.to_numpy(dtype=np.int64); ar.line=pd.to_numeric(ar.line).round(6)
        ar["_anchor_ix"]=np.arange(len(ar),dtype=np.int64)
        j=keys.assign(_ix=np.arange(len(keys),dtype=np.int64)).merge(ar,on=KEYS,how="left",indicator=True,validate="one_to_one",sort=False)
        if not j._merge.eq("both").all(): raise ValueError(f"{w}: missing anchor keys after cold fit")
        # Reorder model output to the exact validation key order after a keyed join.
        order=j.sort_values("_ix",kind="stable")._anchor_ix.to_numpy(dtype=np.int64)
        if (order<0).any() or (order>=len(ar)).any(): raise ValueError(f"{w}: missing A anchor after cold fit")
        ap=ar.iloc[order][pcols].to_numpy(dtype=np.float64)
        out["p_capacity"]=list(cold); out["p_anchor"]=list(ap); cap.append(out)
        elapsed=time.perf_counter()-start; eta=max(0.,elapsed/i*(6-i))
        fit_text=(f"{sec:.1f}s" if sec is not None else "missing_for_recovered_fit")
        print(f"[{i}/6] {w} fit={fit_text} infer={infer:.1f}s bytes={modelpath.stat().st_size} cold_diff={err} elapsed={elapsed:.1f}s eta={eta:.1f}s",flush=True)
    # All scores below use frozen five-state forecasts; settlements enter only after contracts are selected.
    rows=pd.concat(cap,ignore_index=True); rows["water"]=np.where(rows.unit.gt(0),rows.unit*rows.hk_odds,rows.unit)
    records=[]; boot=[]; slice_rows=[]; all_top={}; l1_selected={}
    model_specs=(("p_capacity","CAPACITY1"),("p_anchor","A_seed42"))
    for model_col,arm in model_specs:
        pp=np.asarray(rows[model_col].tolist(),dtype=np.float64)
        for gate in (None,.60):
            eligible=rows if gate is None else rows.loc[rows.hk_odds.ge(gate)].copy()
            if eligible.empty: raise ValueError(f"empty candidate pool at gate={gate}")
            z=choose_top(eligible,np.asarray(eligible[model_col].tolist(),dtype=np.float64))
            z=z.assign(water=np.where(z.unit.gt(0),z.unit*z.hk_odds,z.unit))
            if gate is None:
                records.append({"endpoint":"L5_full_pool_quality","odds_gate":None,"top_pct":100,"arm":arm,
                                **eval_metrics(eligible,np.asarray(eligible[model_col].tolist(),dtype=np.float64))})
            for pct in (1,5,10,20):
                take=max(1,int(np.ceil(len(z)*pct/100))); top=z.head(take); ptop=np.asarray(top[model_col].tolist(),dtype=np.float64)
                records.append({"endpoint":"top_tail_diagnostic","odds_gate":gate,"top_pct":pct,"arm":arm,**eval_metrics(top,ptop)})
            if gate==.60:
                all_top[arm]=z
                l3n=max(1,int(np.ceil(len(z)*.10))); l3=z.head(l3n).copy(); all_top[arm+"_L3"]=l3
                records.append({"endpoint":"L2_same_match_top1_gate060","odds_gate":.60,"top_pct":100,"arm":arm,**eval_metrics(z,np.asarray(z[model_col].tolist(),dtype=np.float64))})
                records.append({"endpoint":"L3_fixed_top10_gate060","odds_gate":.60,"top_pct":10,"arm":arm,**eval_metrics(l3,np.asarray(l3[model_col].tolist(),dtype=np.float64))})
                obs=l3.loc[l3.price_origin.eq("observed")].copy()
                if len(obs): records.append({"endpoint":"L3_observed_guardrail","odds_gate":.60,"top_pct":10,"arm":arm,**eval_metrics(obs,np.asarray(obs[model_col].tolist(),dtype=np.float64))})
                for dim in ("price_origin","mcat","window_id","season"):
                    for val,group in eligible.groupby(dim,sort=True,dropna=False):
                        top_slice=choose_top(group,np.asarray(group[model_col].tolist(),dtype=np.float64))
                        top_slice=top_slice.assign(water=np.where(top_slice.unit.gt(0),top_slice.unit*top_slice.hk_odds,top_slice.unit))
                        sm=eval_metrics(top_slice,np.asarray(top_slice[model_col].tolist(),dtype=np.float64))
                        slice_rows.append({"dimension":dim,"value":val,"arm":arm,"odds_gate":.60,**sm})
                        if dim in ("window_id","season"):
                            records.append({"endpoint":f"L5_stability_{dim}","slice_value":val,"odds_gate":.60,"top_pct":100,"arm":arm,**sm})
    # L1: only observed, non-push two-sided rows at the exact same market/line; choose direction by forecast EV.
    obs=rows.loc[rows.price_origin.eq("observed")&rows.unit.ne(0)].copy()
    pair_keys=["match_id","market","line"]+[c for c in ("is_star","is_half") if c in obs]
    for model_col,arm in model_specs:
        obs["_ev"]=np.asarray(obs[model_col].tolist(),dtype=np.float64)@UNITS
        candidates=obs.sort_values(["_ev",*KEYS],ascending=[False]+[True]*len(KEYS),kind="stable")
        candidates=candidates.groupby(pair_keys,sort=False,dropna=False).filter(lambda x:len(x)==2 and x.side.nunique()==2)
        chosen=candidates.drop_duplicates(pair_keys).copy(); chosen["_hit"]=chosen.unit.gt(0).astype(np.int64)
        l1_selected[arm]=chosen
        records.append({"endpoint":"L1_observed_nonpush_two_sided_direction","odds_gate":None,"top_pct":None,"arm":arm,
                        "n":len(chosen),"unbeaten_rate":float(chosen._hit.mean()) if len(chosen) else np.nan,"win_rate":float(chosen._hit.mean()) if len(chosen) else np.nan,
                        "push_rate":0.,"water_total":float(chosen.water.sum()) if "water" in chosen else float(np.where(chosen.unit.gt(0),chosen.unit*chosen.hk_odds,chosen.unit).sum()),
                        "water_per_pick":float(np.where(chosen.unit.gt(0),chosen.unit*chosen.hk_odds,chosen.unit).mean()) if len(chosen) else np.nan})
    common=l1_selected["CAPACITY1"].merge(l1_selected["A_seed42"],on=pair_keys+ ["sales_day"],suffixes=("_cap","_a"),validate="one_to_one")
    l1_delta=float(common._hit_cap.mean()-common._hit_a.mean()) if len(common) else np.nan
    for block in (7,28):
        if len(common): boot.append({"endpoint":"L1_observed_nonpush_two_sided_direction",**pair_hit_bootstrap(common[["sales_day","_hit_a"]].rename(columns={"_hit_a":"_hit"}),common[["sales_day","_hit_cap"]].rename(columns={"_hit_cap":"_hit"}),block)})
    # L3 paired block bootstrap on identical fixed-budget top-10% picks.
    a3=all_top["A_seed42_L3"]; b3=all_top["CAPACITY1_L3"]
    for block in (7,28):
        for stat in paired_bootstrap(a3,b3,block,seed=42,B=2000): boot.append({"endpoint":"L3_fixed_top10_gate060","contrast":"CAPACITY1-A_seed42",**stat})
    # L2 paired effect is also retained for the full gated same-match Top1 strategy.
    for block in (7,28):
        for stat in paired_bootstrap(all_top["A_seed42"],all_top["CAPACITY1"],block,seed=42,B=2000): boot.append({"endpoint":"L2_same_match_top1_gate060","contrast":"CAPACITY1-A_seed42",**stat})
    pd.DataFrame(records).to_csv(OUT/"s5b_capacity1_eval.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(boot).to_csv(OUT/"s5b_capacity1_bootstrap.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(slice_rows).to_csv(OUT/"s5b_capacity1_slices.csv",index=False,encoding="utf-8-sig")
    atomic_json(ledger_path,{"actual_physical_fits":len(ledger),"max_allowed":MAX_FITS,"windows":ledger})
    l3_cap=eval_metrics(b3,np.asarray(b3.p_capacity.tolist(),dtype=np.float64)); l3_a=eval_metrics(a3,np.asarray(a3.p_anchor.tolist(),dtype=np.float64))
    delta_ub=l3_cap["unbeaten_rate"]-l3_a["unbeaten_rate"]; delta_wpp=l3_cap["water_per_pick"]-l3_a["water_per_pick"]
    obs_a=a3.loc[a3.price_origin.eq("observed")].copy(); obs_b=b3.loc[b3.price_origin.eq("observed")].copy()
    obs_comp={"CAPACITY1":eval_metrics(obs_b,np.asarray(obs_b.p_capacity.tolist(),dtype=np.float64)),
              "A_seed42":eval_metrics(obs_a,np.asarray(obs_a.p_anchor.tolist(),dtype=np.float64))}
    season_deltas=[]
    for season in sorted(rows.season.unique()):
        ss=rows.loc[rows.season.eq(season)&rows.hk_odds.ge(.60)]
        st_cap=choose_top(ss,np.asarray(ss.p_capacity.tolist(),dtype=np.float64)); st_a=choose_top(ss,np.asarray(ss.p_anchor.tolist(),dtype=np.float64))
        st_cap=st_cap.head(max(1,int(np.ceil(len(st_cap)*.1)))); st_a=st_a.head(max(1,int(np.ceil(len(st_a)*.1))))
        season_deltas.append((season,eval_metrics(st_cap,np.asarray(st_cap.p_capacity.tolist(),dtype=np.float64)),eval_metrics(st_a,np.asarray(st_a.p_anchor.tolist(),dtype=np.float64))))
    worst_season_water_delta=min((x[1]["water_per_pick"]-x[2]["water_per_pick"] for x in season_deltas),default=np.nan)
    worst_season_unbeaten_delta=min((x[1]["unbeaten_rate"]-x[2]["unbeaten_rate"] for x in season_deltas),default=np.nan)
    maxdd_delta=l3_cap["maxdd_w"]-l3_a["maxdd_w"]
    observed_delta=obs_comp["CAPACITY1"]["unbeaten_rate"]-obs_comp["A_seed42"]["unbeaten_rate"] if len(obs_a) and len(obs_b) else np.nan
    guardrails_pass=bool(delta_ub>=.01 and delta_wpp>=-.01 and maxdd_delta<=0. and worst_season_water_delta>=0. and worst_season_unbeaten_delta>=0. and observed_delta>=0.)
    summary={"status":"PASS" if len(ledger)==MAX_FITS and guardrails_pass else "REVIEW","anchor_precheck":"PASS","actual_physical_fits":len(ledger),"fits_within_budget":len(ledger)<=MAX_FITS,
             "cold_load_all_exact":all(x["max_warm_cold"]==0. for x in ledger),"invalid_probability_mass_max":max(x["max_illegal"] for x in ledger),
             "L1_observed_nonpush_two_sided_direction_delta":l1_delta,"L2_gate060_top1_unbeaten_delta":eval_metrics(all_top["CAPACITY1"],np.asarray(all_top["CAPACITY1"].p_capacity.tolist(),dtype=np.float64))["unbeaten_rate"]-eval_metrics(all_top["A_seed42"],np.asarray(all_top["A_seed42"].p_anchor.tolist(),dtype=np.float64))["unbeaten_rate"],
             "L3_top10_gate060_unbeaten_delta":delta_ub,"L3_top10_gate060_water_per_pick_delta":delta_wpp,"L3_practical_gain_pass":bool(delta_ub>=.01),"all_L3_guardrails_pass":guardrails_pass,
             "L3_water_guardrail_pass":bool(delta_wpp>=-.01),"L3_maxdd_delta":maxdd_delta,"L3_maxdd_guardrail_pass":bool(maxdd_delta<=0.),
             "L3_worst_season_water_per_pick_delta":worst_season_water_delta,"L3_worst_season_guardrail_pass":bool(worst_season_water_delta>=0.),
             "L3_worst_season_unbeaten_delta":worst_season_unbeaten_delta,"L3_worst_season_unbeaten_guardrail_pass":bool(worst_season_unbeaten_delta>=0.),
             "observed_L3_unbeaten_delta":observed_delta,"observed_L3_guardrail_pass":bool(observed_delta>=0.) if np.isfinite(observed_delta) else False,
             "window_ids":WINDOWS,"input_sha256":{"source":EXPECTED_SOURCE,"anchor":EXPECTED_ANCHOR},"evaluation_rows":len(records),"slice_rows":len(slice_rows)}
    atomic_json(OUT/"s5b_summary.json",summary)


if __name__=="__main__": main()
