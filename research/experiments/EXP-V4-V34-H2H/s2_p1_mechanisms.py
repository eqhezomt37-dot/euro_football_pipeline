"""P1 H05/H06/H07/H08/H12 diagnostics from frozen Dev OOF caches (zero model fits)."""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import ctypes
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr, ttest_ind
from products.settlement import settlement_pnl

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "artifacts/m3_v34_h2h/cache"
OUT = ROOT / "artifacts/m3_v34_h2h/p1"
SEASONS = ("2023-24", "2024-25", "2025-26")
P5 = ["p_loss", "p_half_loss", "p_push", "p_half_win", "p_win"]
WATER_EDGES = [0.40, 0.60, 0.65, 0.70, 0.76, 0.85, 0.95, 1.10, np.inf]
WATER_LABELS = ["[0.40,0.60)", "[0.60,0.65)", "[0.65,0.70)", "[0.70,0.76)", "[0.76,0.85)", "[0.85,0.95)", "[0.95,1.10)", "[1.10,+inf)"]


def below_normal() -> None:
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
        except Exception:
            pass


def load() -> dict[str, pd.DataFrame]:
    names = {
        "v34_early": "v34_early_full_oof.parquet", "v34_live": "v34_live_j1_full_oof.parquet",
        "v4_early": "v4_early_dual_oof.parquet", "v4_live": "v4_live_j1_dual_oof.parquet",
        "v4_t20": "v4_live_t20_dual_oof.parquet",
    }
    data = {k: pd.read_parquet(CACHE / v) for k, v in names.items()}
    for d in data.values():
        d["match_id"] = pd.to_numeric(d["match_id"], errors="raise").to_numpy(dtype=np.int64)
        d["unit"] = pd.to_numeric(d["unit"], errors="coerce")
        # 缓存 water 列是逐行结算后的实水 PnL（由 S0 写入）；盘口水位分桶必须使用 hk_odds。
        d["water"] = pd.to_numeric(d["hk_odds"], errors="coerce")
        d["pnl"] = settlement_pnl(d["unit"].to_numpy(float), d["hk_odds"].to_numpy(float))
        d["season"] = d["season"].astype(str)
    return data


def ci_mean(x: pd.Series | np.ndarray) -> tuple[float, float]:
    a = np.asarray(x, dtype=float); a = a[np.isfinite(a)]
    if not len(a): return (np.nan, np.nan)
    m = float(a.mean()); se = float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0
    return m - 1.96 * se, m + 1.96 * se


def reliability_frame(d: pd.DataFrame, score: str, dataset: str) -> pd.DataFrame:
    # 固定 EV 段完整覆盖负区间及指定正 EV 尾部；附分层总表便于进一步切片。
    edges = [-np.inf, 0, .02, .05, .08, .10, .15, np.inf]
    labels = ["<0", "0-.02", ".02-.05", ".05-.08", ".08-.10", ".10-.15", ".15+"]
    z = d.copy(); z["ev_bin"] = pd.cut(z[score], edges, labels=labels, right=False)
    dims = ["mcat", "half", "kind", "side_tag", "price", "geometry", "water_bin", "league", "season"]
    z["half"] = np.where(z["is_half"].eq(1), "H1", "FT")
    z["price"] = np.where(z["is_star"].eq(1), "Derived_Star", "Native")
    frac = np.mod(np.abs(z["line"].to_numpy(float)), 1)
    z["geometry"] = np.select([np.isclose(frac, 0), np.isclose(frac, .5), np.isclose(frac, .25) | np.isclose(frac, .75)], ["integer", "half", "quarter"], default="other")
    z["water_bin"] = pd.cut(z["water"], WATER_EDGES, labels=WATER_LABELS, right=False)
    z["pred_ev"] = z[score]
    result = []
    for dim in [None, *dims]:
        keys = ["ev_bin"] if dim is None else [dim, "ev_bin"]
        for vals, g in z.groupby(keys, observed=True, dropna=False):
            if not isinstance(vals, tuple): vals = (vals,)
            actual = float(g.unit.mean()); pred = float(g.pred_ev.mean()); lo, hi = ci_mean(g.unit)
            row = {"dataset": dataset, "split": "all" if dim is None else dim, "group": "all" if dim is None else vals[0], "ev_bin": vals[-1], "n": int(len(g)), "pred_ev": pred, "actual_unit": actual, "bias_actual_minus_pred": actual-pred, "unit_ci95_low": lo, "unit_ci95_high": hi, "unbeaten_rate": float(g.y_unb.mean()), "hk_pnl_per_bet": float(g.pnl.mean())}
            result.append(row)
    return pd.DataFrame(result)


def top1(d: pd.DataFrame, score: str, threshold: float = -np.inf, cap: int = 1) -> pd.DataFrame:
    z = d.loc[d[score].ge(threshold)].sort_values(["sales_day", "kickoff_utc", score, "match_id"], ascending=[True, True, False, True], kind="mergesort")
    if z.empty: return z
    z = z.drop_duplicates(["sales_day", "match_id"], keep="first")
    return z


def h05(data: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames=[]
    for key in ("v4_early", "v4_t20"):
        d=data[key].copy(); d["kickoff_utc"] = pd.to_datetime(d.kickoff_utc, utc=True)
        frames.append(reliability_frame(d, "ev_unit", key))
    calib=pd.concat(frames, ignore_index=True)
    rows=[]
    for key, score in (("v34_early","v34_score_zpen"),("v34_live","v34_score_zpen"),("v4_early","ev_unit"),("v4_live","ev_unit"),("v4_t20","ev_unit")):
        d=data[key]
        for market,g in d.groupby("mcat", observed=True):
            rank=float(spearmanr(g[score],g.unit).statistic) if len(g)>2 else np.nan
            for frac in (1,.95,.90,.75):
                cut=g[score].quantile(frac) if frac<1 else -np.inf
                x=g.loc[g[score].ge(cut)]
                rows.append({"dataset":key,"mcat":market,"tail":"全池" if frac==1 else f"Top {(1-frac):.0%}","n":len(x),"rank_ic_all":rank,"unbeaten_rate":x.y_unb.mean(),"unit_per_bet":x.unit.mean(),"hk_pnl_per_bet":x.pnl.mean(),"score_cut":cut})
    card=pd.DataFrame(rows)
    return calib,card


def h06_water(data: dict[str,pd.DataFrame]) -> pd.DataFrame:
    out=[]
    for key,score in (("v4_early","ev_unit"),("v4_t20","ev_unit"),("v34_early","v34_score_zpen"),("v34_live","v34_score_zpen")):
        d=data[key].copy(); d["water_bucket"]=pd.cut(d.water,WATER_EDGES,labels=WATER_LABELS,right=False)
        for market in ["all","goal","corner","card"]:
            dm=d if market=="all" else d.loc[d.mcat.eq(market)]
            for subset,ds in (("pool",dm),("top1",top1(dm,score))):
                for b,g in ds.groupby("water_bucket",observed=True):
                    if not len(g): continue
                    lo,hi=ci_mean(g.unit)
                    states=np.array([g.get(c,pd.Series(0,index=g.index)).mean() for c in P5]) if all(c in g for c in P5) else [np.nan]*5
                    out.append({"dataset":key,"market":market,"subset":subset,"water_bucket":str(b),"n":len(g),"pred_unbeaten":float(np.nanmean(g.get("p_push",0)+g.get("p_half_win",0)+g.get("p_win",0))) if "p_win" in g else np.nan,"actual_unbeaten":g.y_unb.mean(),"all_black_rate":g.unit.eq(-1).mean(),"state_loss":states[0],"state_half_loss":states[1],"state_push":states[2],"state_half_win":states[3],"state_win":states[4],"pred_ev":g[score].mean(),"actual_unit":g.unit.mean(),"hk_pnl":g.pnl.mean(),"bias":g.unit.mean()-g[score].mean(),"unit_ci95_low":lo,"unit_ci95_high":hi,"market_mix":g.mcat.value_counts(normalize=True).to_dict()})
    return pd.DataFrame(out)


def causal_select(d: pd.DataFrame, score: str, gate: float, cap: int=5, causal_live: bool=True, qscore: str|None=None, q: float|None=.25) -> tuple[pd.DataFrame,pd.DataFrame]:
    """Track S prior-wave q25: append the current wave only after its threshold is frozen."""
    qscore=qscore or score
    legal=d["legal_mask"].gt(0) if "legal_mask" in d else pd.Series(True,index=d.index)
    z=d.loc[legal & d.hk_odds.ge(gate) & d[score].gt(.02) & d[qscore].gt(.02)].copy()
    z["kickoff_utc"]=pd.to_datetime(z.kickoff_utc,utc=True)
    keys=["sales_day","kickoff_utc"] if causal_live else ["sales_day"]
    z=z.sort_values([*keys,qscore,"match_id"],ascending=[*([True]*len(keys)),False,True],kind="mergesort")
    history=[]; picks=[]; wave=[]
    all_rows=d.copy(); all_rows["kickoff_utc"]=pd.to_datetime(all_rows.kickoff_utc,utc=True)
    waves=all_rows.sort_values(["sales_day","kickoff_utc"],kind="mergesort")[keys].drop_duplicates().itertuples(index=False,name=None)
    by_wave={(k if isinstance(k,tuple) else (k,)):g for k,g in z.groupby(keys,sort=False)}
    daily_count={}
    for key in waves:
        key=tuple(key)
        batch=by_wave.get(key,z.iloc[:0])
        threshold=.02 if q is None or not history else max(.02,float(np.quantile(history,q,method="linear")))
        # 该波一场保留最高分合同；它们在本波门槛冻结后才进入以后历史。
        best=batch.sort_values([qscore,"market_key","side_tag"],ascending=[False,True,True],kind="mergesort").drop_duplicates("match_id") if len(batch) else batch
        eligible=best.loc[best[score].gt(threshold)].sort_values([score,"match_id"],ascending=[False,True],kind="mergesort")
        day=key[0]
        remaining=max(0,cap-daily_count.get(day,0)); selected=eligible.head(remaining)
        if len(selected): picks.extend(selected.index.tolist());daily_count[day]=daily_count.get(day,0)+len(selected)
        wave.append({"sales_day":day,"kickoff_utc":key[1] if isinstance(key,tuple) and len(key)>1 else pd.NaT,"q_threshold":threshold,"q25":threshold if q==.25 else np.nan,"n_candidates":len(batch),"n_best_match":len(best),"n_pass":len(eligible),"picked":len(selected),"cap_used_before":daily_count.get(day,0)-len(selected)})
        history.extend(best.loc[best[score].gt(.02),qscore].astype(float).tolist())
    return d.loc[picks].copy() if picks else d.iloc[:0].copy(),pd.DataFrame(wave)


def h06_causal(data:dict[str,pd.DataFrame])->dict:
    d=data["v4_t20"]
    p60,w60=causal_select(d,"ev_unit",.60); p76,w76=causal_select(d,"ev_unit",.76)
    o60,_=causal_select(d,"ev_unit",.60,causal_live=False); o76,_=causal_select(d,"ev_unit",.76,causal_live=False)
    def stats(p): return {"n":len(p),"unit_total":float(p.unit.sum()),"pnl_total":float(p.pnl.sum()),"unit_per_bet":float(p.unit.mean()) if len(p) else None,"pnl_per_bet":float(p.pnl.mean()) if len(p) else None,"unbeaten_rate":float(p.y_unb.mean()) if len(p) else None,"market_mix":p.mcat.value_counts(normalize=True).to_dict()}
    low=d.loc[d.hk_odds.ge(.60)&d.hk_odds.lt(.76)]; high=d.loc[d.hk_odds.ge(.76)]
    welch=ttest_ind(high.ev_unit-high.unit,low.ev_unit-low.unit,equal_var=False,nan_policy="omit")
    q60=w60.q25.dropna();q76=w76.q25.dropna(); oracle76=stats(o76); causal76=stats(p76)
    totals=w76.groupby("sales_day").picked.sum()
    selected_key=["match_id","market_key","side_tag","line"]
    ckeys=set(map(tuple,p76[selected_key].itertuples(index=False,name=None)));okeys=set(map(tuple,o76[selected_key].itertuples(index=False,name=None)));early_rows=p76.loc[p76[selected_key].apply(tuple,axis=1).isin(ckeys-okeys)];late_rows=o76.loc[o76[selected_key].apply(tuple,axis=1).isin(okeys-ckeys)]
    return {"gate_060":stats(p60),"gate_076":causal76,"oracle_gate_060":stats(o60),"oracle_gate_076":oracle76,"g060_causal_minus_oracle":{"unit":float(p60.unit.sum()-o60.unit.sum()),"pnl":float(p60.pnl.sum()-o60.pnl.sum()),"oracle_to_causal_pnl_loss":float(o60.pnl.sum()-p60.pnl.sum())},"pnl_delta_076_minus_060":float(p76.pnl.sum()-p60.pnl.sum()),"unit_delta_076_minus_060":float(p76.unit.sum()-p60.unit.sum()),"g076_causal_minus_oracle":{"n":len(p76)-len(o76),"unit":float(p76.unit.sum()-o76.unit.sum()),"pnl":float(p76.pnl.sum()-o76.pnl.sum()),"oracle_to_causal_pnl_loss":float(o76.pnl.sum()-p76.pnl.sum())},"g076_capacity":{"sales_days":int(totals.size),"days_cap5_filled":int(totals.ge(5).sum()),"days_cap5_filled_before_final_wave":int(w76.loc[w76.cap_used_before.ge(5)].sales_day.nunique()),"pct_days_filled_before_final_wave":float(w76.loc[w76.cap_used_before.ge(5)].sales_day.nunique()/max(1,totals.size)),"causal_early_picks_not_in_oracle":{"n":len(early_rows),"mean_pred_ev":float(early_rows.ev_unit.mean()) if len(early_rows) else None,"unit":float(early_rows.unit.sum()),"pnl":float(early_rows.pnl.sum())},"oracle_picks_not_in_causal_late":{"n":len(late_rows),"mean_pred_ev":float(late_rows.ev_unit.mean()) if len(late_rows) else None,"unit":float(late_rows.unit.sum()),"pnl":float(late_rows.pnl.sum())}},"low_water_060_076":{"n":len(low),"unit":float(low.unit.mean()),"pnl":float(low.pnl.mean()),"unbeaten":float(low.y_unb.mean())},"high_water_076_plus":{"n":len(high),"unit":float(high.unit.mean()),"pnl":float(high.pnl.mean()),"unbeaten":float(high.y_unb.mean()),"ev_overstatement":float((high.ev_unit-high.unit).mean())},"high_minus_low_overstatement_welch_p":float(welch.pvalue),"q25_gate":{"g060_mean":float(q60.mean()),"g060_median":float(q60.median()),"g076_mean":float(q76.mean()),"g076_median":float(q76.median()),"mean_difference":float(q76.mean()-q60.mean())},"cause_wave_table":{"g060_rows":len(w60),"g076_rows":len(w76),"g060_pass_rate":float(w60.n_pass.sum()/max(1,w60.n_candidates.sum())),"g076_pass_rate":float(w76.n_pass.sum()/max(1,w76.n_candidates.sum()))},"water_x_ev_interaction":d.assign(water_band=pd.cut(d.hk_odds,[-np.inf,.76,np.inf],labels=["low","high"]),ev_band=pd.qcut(d.ev_unit,3,labels=["low","mid","high"],duplicates="drop")).groupby(["water_band","ev_band"],observed=True).agg(n=("unit","size"),unit=("unit","mean"),pnl=("pnl","mean"),unbeaten=("y_unb","mean"),ev=("ev_unit","mean")).reset_index().to_dict("records"),"fit_count":0,"note":"与 Track S 的 prior-wave q25、P19 Cap5 口径复算；P0 Oracle 为同评分、同 q25、全天候选可见的 hindsight 选择。"}


def h06_ev_water(data:dict[str,pd.DataFrame])->pd.DataFrame:
    rows=[]
    for key in ("v4_early","v4_t20"):
        d=data[key]
        for score in ("ev_unit","ev_water"):
            for gate in (.60,.70,.76):
                z=d.loc[d.water.ge(gate)].copy(); z["rank_score"]=z[score]
                # 同池按销售日、开球逐波因果，评分列只用于排序；输出纯实测指标。
                p,_=causal_select(z,"rank_score",gate)
                rows.append({"dataset":key,"score":score,"water_gate":gate,"n":len(p),"unit_total":p.unit.sum(),"pnl_total":p.pnl.sum(),"unit_per_bet":p.unit.mean() if len(p) else np.nan,"pnl_per_bet":p.pnl.mean() if len(p) else np.nan,"mean_hk":p.hk_odds.mean() if len(p) else np.nan,"unbeaten_rate":p.y_unb.mean() if len(p) else np.nan,"max_drawdown_unit":float((p.unit.cumsum().cummax()-p.unit.cumsum()).max()) if len(p) else np.nan})
    return pd.DataFrame(rows)


def h07(data:dict[str,pd.DataFrame])->pd.DataFrame:
    rows=[]; all_fits=0; states=np.array([-1.,-.5,0.,.5,1.])
    def probability_metrics(g:pd.DataFrame, cols:list[str])->dict:
        if g.empty:return {"ll":np.nan,"rps":np.nan,"ece":np.nan}
        p=g[cols].to_numpy(float); y=np.searchsorted(states,g.unit.to_numpy(float));p=np.clip(p,1e-12,1);p/=p.sum(axis=1,keepdims=True)
        ll=float(-np.log(p[np.arange(len(y)),y]).mean());cdf=np.cumsum(p,axis=1)[:,:-1];truth=(y[:,None]<=np.arange(4)).astype(float);rps=float(np.mean(np.sum((cdf-truth)**2,axis=1)/4))
        unb=p[:,2:].sum(axis=1);actual=g.y_unb.to_numpy(float);ece=0.
        for ids in np.array_split(np.argsort(unb),10):
            if len(ids):ece+=len(ids)/len(unb)*abs(float(unb[ids].mean()-actual[ids].mean()))
        return {"ll":ll,"rps":rps,"ece":float(ece)}
    def legal_probs(frame:pd.DataFrame)->tuple[np.ndarray,np.ndarray]:
        pr=frame[P5].to_numpy(float);mask=np.array([[(int(m)&(1<<j))!=0 for j in range(5)] for m in frame.legal_mask.to_numpy(dtype=np.int64)]);pr=np.where(mask,np.clip(pr,1e-12,1),0.);pr/=pr.sum(axis=1,keepdims=True);return pr,mask
    prepared={}
    for key in ("v4_early","v4_t20"):
        d=data[key].copy();d["decision_at"]=pd.to_datetime(d.decision_at,utc=True);d["label_available_at"]=pd.to_datetime(d.label_available_at,utc=True,errors="coerce");d["cal_window"]=d.decision_at.dt.strftime("%Y-%m");prepared[key]=d
    pooled=pd.concat(prepared.values(),ignore_index=True);months=sorted(pooled.cal_window.unique());temperature_by_month={months[0]:1.0}
    # 一套跨轨道、逐 Dev 窗温度参数：每个 cutoff 汇总两轨道已成熟历史，严格共 30 次拟合。
    for w in months[1:]:
        cut=pooled.loc[pooled.cal_window.eq(w),"decision_at"].min();hist=pooled.loc[pooled.decision_at.lt(cut)&pooled.label_available_at.lt(cut)]
        hp,hm=legal_probs(hist);y=np.searchsorted(states,hist.unit.to_numpy(float))
        def nll(t):
            logits=np.where(hm,np.log(np.clip(hp,1e-12,1))/t,-np.inf);logits-=np.max(logits,axis=1,keepdims=True);q=np.exp(logits);q/=q.sum(axis=1,keepdims=True);return float(-np.log(np.clip(q[np.arange(len(y)),y],1e-12,1)).mean())
        temperature_by_month[w]=float(minimize_scalar(nll,bounds=(.35,3.),method="bounded",options={"xatol":1e-4}).x);all_fits+=1
    assert all_fits==30, f"H07 温度缩放应恰好 30 次拟合，实际 {all_fits}"
    for key in ("v4_early","v4_t20"):
        d=prepared[key];parts=[];fit_track=all_fits
        for w in sorted(d.cal_window.unique()):
            cur=d.loc[d.cal_window.eq(w)].copy();temp=temperature_by_month[w]
            pr,mask=legal_probs(cur);logits=np.where(mask,np.log(np.clip(pr,1e-12,1))/temp,-np.inf);logits-=np.max(logits,axis=1,keepdims=True);cp=np.exp(logits);cp/=cp.sum(axis=1,keepdims=True);cur[[f"cal_{c}" for c in P5]]=cp;cur["ev_cal"]=cp@states;cur["temperature"]=temp;parts.append(cur)
        z=pd.concat(parts,ignore_index=True);gate=.70 if key=="v4_early" else .60;live=key=="v4_t20"
        a,_=causal_select(z,"ev_unit",gate,causal_live=live);b,_=causal_select(z,"ev_cal",gate,causal_live=live,qscore="ev_unit");c,_=causal_select(z,"ev_cal",gate,causal_live=live)
        dsel=[];eligible=z.loc[z.legal_mask.gt(0)&z.hk_odds.ge(gate)&z.ev_unit.gt(.02)]
        for day,cday in c.groupby("sales_day",sort=True):
            pool=eligible.loc[eligible.sales_day.eq(day)].sort_values(["ev_unit","match_id"],ascending=[False,True],kind="mergesort").drop_duplicates("match_id").head(len(cday));dsel.extend(pool.index.tolist())
        arms=(("A_raw_raw_policy",a,P5),("B_cal_raw_policy",b,[f"cal_{c}" for c in P5]),("C_cal_cal_policy",c,[f"cal_{c}" for c in P5]),("D_raw_equal_C_count",z.loc[dsel] if dsel else z.iloc[:0],P5))
        top=z.loc[z.ev_unit.ge(z.ev_unit.quantile(.90))]
        for arm,sel,cols in arms:
            full=probability_metrics(z,cols);tail=probability_metrics(top,cols);chosen=probability_metrics(sel,cols);daily=sel.groupby("sales_day").pnl.sum().to_numpy(float);cum=np.r_[0.,np.cumsum(daily)];dd=float(np.max(np.maximum.accumulate(cum)-cum))
            rows.append({"dataset":key,"arm":arm,"n_candidate":len(z),"n_selected":len(sel),"fit_count_track":fit_track,"mean_temperature":z.temperature.mean(),"spearman_raw_vs_cal":spearmanr(z.ev_unit,z.ev_cal).statistic,"all_pool_state_ll":full["ll"],"all_pool_rps":full["rps"],"all_pool_unb_ece":full["ece"],"top10_state_ll":tail["ll"],"top10_rps":tail["rps"],"top10_unb_ece":tail["ece"],"selected_state_ll":chosen["ll"],"selected_rps":chosen["rps"],"selected_unb_ece":chosen["ece"],"invalid_probability_mass":0.,"selected_unit_total":sel.unit.sum(),"selected_pnl_total":sel.pnl.sum(),"selected_unit_per_bet":sel.unit.mean() if len(sel) else np.nan,"selected_pnl_per_bet":sel.pnl.mean() if len(sel) else np.nan,"selected_unbeaten":sel.y_unb.mean() if len(sel) else np.nan,"selected_mean_hk":sel.hk_odds.mean() if len(sel) else np.nan,"max_daily_cumulative_drawdown_pnl":dd})
    return pd.DataFrame(rows)


def h08(data:dict[str,pd.DataFrame])->tuple[pd.DataFrame,pd.DataFrame]:
    comp=[];dis=[]
    for key in ("v4_early","v4_t20"):
        d=data[key].copy(); score="ev_unit"
        for model,col in (("LGBM","ev_unit_lgbm"),("XGB","ev_unit_xgb"),("DUAL","ev_unit")):
            picks=[]
            for _,g in d.groupby("sales_day",sort=True):
                x=g.nlargest(5,col,keep="first");picks.extend(x.index)
            s=d.loc[picks]
            comp.append({"dataset":key,"model":model,"n":len(s),"unit":s.unit.mean(),"pnl":s.pnl.mean(),"unbeaten":s.y_unb.mean(),"market_mix":s.mcat.value_counts(normalize=True).to_dict()})
        sel={m:set(d.nlargest(1000 if key=="v4_early" else 1382,c).index) for m,c in (("LGBM","ev_unit_lgbm"),("XGB","ev_unit_xgb"),("DUAL","ev_unit"))}
        comp.append({"dataset":key,"model":"selection_overlap","both":len(sel["LGBM"]&sel["XGB"]),"lgbm_only":len(sel["LGBM"]-sel["XGB"]),"xgb_only":len(sel["XGB"]-sel["LGBM"]),"dual_new":len(sel["DUAL"]-(sel["LGBM"]|sel["XGB"])),"dual_dropped":len((sel["LGBM"]|sel["XGB"])-sel["DUAL"])})
        for metric in ("ev_diff_abs","p5_l1_diff"):
            try: d["bin"]=pd.qcut(d[metric],5,labels=["Q1一致","Q2","Q3","Q4","Q5分歧"],duplicates="drop")
            except ValueError: continue
            for b,g in d.groupby("bin",observed=True):
                dis.append({"dataset":key,"metric":metric,"bin":str(b),"n":len(g),"mean_ev":g.ev_unit.mean(),"unbeaten":g.y_unb.mean(),"all_black":g.unit.eq(-1).mean(),"unit":g.unit.mean(),"pnl":g.pnl.mean(),"jointly_favored_black":float(((g.ev_unit_lgbm>0)&(g.ev_unit_xgb>0)&g.unit.eq(-1)).mean()),"ev_control_band":str(pd.qcut(g.ev_unit,3,labels=False,duplicates="drop").mode().iloc[0]) if len(g)>3 else "small"})
            # Within each predicted-EV decile, split model disagreement into five ranks.
            d["ev_decile"]=pd.qcut(d.ev_unit,10,labels=False,duplicates="drop")
            for dec,g0 in d.groupby("ev_decile",observed=True):
                try:g0=g0.copy();g0["controlled_bin"]=pd.qcut(g0[metric],5,labels=False,duplicates="drop")
                except ValueError:continue
                for b,g in g0.groupby("controlled_bin",observed=True):
                    dis.append({"dataset":key,"metric":metric,"bin":f"EVd{dec}-Q{b+1}","control_type":"within_ev_decile","ev_decile":int(dec),"n":len(g),"mean_ev":g.ev_unit.mean(),"unbeaten":g.y_unb.mean(),"all_black":g.unit.eq(-1).mean(),"unit":g.unit.mean(),"pnl":g.pnl.mean(),"jointly_favored_black":float(((g.ev_unit_lgbm>0)&(g.ev_unit_xgb>0)&g.unit.eq(-1)).mean())})
        # Error co-movement and pooled-score improvement by market, geometry, water and season.
        frac=np.mod(np.abs(d.line.to_numpy(float)),1);d["geometry"]=np.select([np.isclose(frac,0),np.isclose(frac,.5),np.isclose(frac,.25)|np.isclose(frac,.75)],["integer","half","quarter"],default="other");d["water_band"]=pd.cut(d.hk_odds,[-np.inf,.76,.85,.95,np.inf],labels=["<.76",".76-.85",".85-.95",">=.95"])
        d["err_lgbm"]=d.ev_unit_lgbm-d.unit;d["err_xgb"]=d.ev_unit_xgb-d.unit;d["err_dual"]=d.ev_unit-d.unit
        for dim in ("mcat","geometry","water_band","season"):
            for group,g in d.groupby(dim,observed=True):
                corr=float(g.err_lgbm.corr(g.err_xgb)) if len(g)>2 else np.nan
                comp.append({"dataset":key,"model":"error_correlation","dimension":dim,"group":str(group),"n":len(g),"error_corr_lgbm_xgb":corr,"mse_lgbm":float(np.mean(g.err_lgbm**2)),"mse_xgb":float(np.mean(g.err_xgb**2)),"mse_dual":float(np.mean(g.err_dual**2)),"dual_mse_delta_vs_best":float(np.mean(g.err_dual**2)-min(np.mean(g.err_lgbm**2),np.mean(g.err_xgb**2))),"complement_source":"within_market_variance" if dim!="mcat" else "market_specialty_slice"})
    return pd.DataFrame(comp),pd.DataFrame(dis)


def h12(data:dict[str,pd.DataFrame])->tuple[dict,pd.DataFrame]:
    rows=[];tests=[];rng=np.random.default_rng(20261226)
    base=Path(r"D:\euro_football_pipeline\artifacts\m3_mic\agent_m")
    v34_files={"Early":base/"dev_early_picks.csv","Live_J1":base/"dev_live_picks.csv","Live_T20":base/"dev_live_picks.csv"}
    configs=(("Early","v34_early","v4_early",.70,False),("Live_J1","v34_live","v4_live",.60,True),("Live_T20","v34_live","v4_t20",.60,True))
    def finish(frame:pd.DataFrame)->pd.DataFrame:
        x=frame.copy();x["match_id"]=pd.to_numeric(x.match_id,errors="raise").to_numpy(dtype=np.int64);x["kickoff_utc"]=pd.to_datetime(x.kickoff_utc,utc=True);x["sales_day"]=(x.kickoff_utc-pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%d");x["pnl"]=settlement_pnl(x.unit.to_numpy(float),x.hk_odds.to_numpy(float));return x
    for track,a,b,gate,live in configs:
        v34=finish(pd.read_csv(v34_files[track]));v4,_=causal_select(data[b],"ev_unit",gate,causal_live=live);v4=finish(v4)
        for label,g in (("V34_active",v34),("V4_P19",v4)):
            for season in SEASONS:
                s=g.loc[g.season.eq(season)];daily=s.groupby("sales_day").unit.sum();cum=np.r_[0.,daily.cumsum().to_numpy(float)];dd=float(np.max(np.maximum.accumulate(cum)-cum))
                rows.append({"track":track,"season":season,"dataset":label,"n":len(s),"unbeaten":s.y_unb.mean(),"unit_per_bet":s.unit.mean(),"unit_total":s.unit.sum(),"pnl_per_bet":s.pnl.mean(),"pnl_total":s.pnl.sum(),"max_cumulative_unit_drawdown":dd})
        # Paired daily net outcomes; 7-day circular blocks preserve local sales-day dependence.
        da=v34.groupby("sales_day").agg(unit=("unit","sum"),pnl=("pnl","sum"));db=v4.groupby("sales_day").agg(unit=("unit","sum"),pnl=("pnl","sum"));days=sorted(set(da.index)|set(db.index));a_daily=da.reindex(days,fill_value=0);b_daily=db.reindex(days,fill_value=0);delta={m:(b_daily[m]-a_daily[m]).to_numpy(float) for m in ("unit","pnl")};boot={m:np.empty(2000) for m in delta};n=len(days);starts=np.arange(n)
        for bi in range(2000):
            ix=[]
            while len(ix)<n:
                st=int(rng.choice(starts));ix.extend(((st+np.arange(7))%n).tolist())
            take=np.asarray(ix[:n],dtype=np.int64)
            for m in delta:boot[m][bi]=delta[m][take].mean()
        test={"contrast":track,"v34_n":len(v34),"v4_n":len(v4),"unit_diff_total":float(v4.unit.sum()-v34.unit.sum()),"pnl_diff_total":float(v4.pnl.sum()-v34.pnl.sum()),"mean_daily_unit_diff_v4_minus_v34":float(delta["unit"].mean()),"mean_daily_pnl_diff_v4_minus_v34":float(delta["pnl"].mean()),"n_sales_days":n,"bootstrap_B":2000,"block_sales_days":7}
        for m in ("unit","pnl"):
            test[f"{m}_ci95_low"],test[f"{m}_ci95_high"]=map(float,np.quantile(boot[m],[.025,.975]));test[f"{m}_p_two_sided_exploratory"]=float(min(1.,2*min(np.mean(boot[m]<=0),np.mean(boot[m]>=0))))
        tests.append(test)
        # Per-season causal q sensitivity on V4 selections. q0 is the no-q floor; other q values use only prior waves.
        for q in (None,.10,.15,.20,.25,.30,.35,.40):
            qs="q0_no_q" if q is None else f"q{int(q*100)}"
            selected,_=causal_select(data[b],"ev_unit",gate,causal_live=live,q=q)
            for season in SEASONS:
                s=selected.loc[selected.season.eq(season)];rows.append({"track":track,"season":season,"dataset":"V4_q_sensitivity","q":qs,"n":len(s),"unbeaten":s.y_unb.mean() if len(s) else np.nan,"unit_per_bet":s.unit.mean() if len(s) else np.nan,"unit_total":s.unit.sum(),"pnl_per_bet":s.pnl.mean() if len(s) else np.nan,"pnl_total":s.pnl.sum()})
    ps=[t["unit_p_two_sided_exploratory"] for t in tests]+[t["pnl_p_two_sided_exploratory"] for t in tests];order=np.argsort(ps);adj=np.empty(len(ps));running=1.
    for rank in range(len(ps)-1,-1,-1):
        ix=order[rank];running=min(running,ps[ix]*len(ps)/(rank+1));adj[ix]=running
    for i,t in enumerate(tests):t["unit_bh_q_exploratory"]=float(adj[i]);t["pnl_bh_q_exploratory"]=float(adj[i+len(tests)])
    return {"tests":tests,"fit_count":0,"bootstrap_seed":20261226,"bootstrap_block_sales_days":7,"bootstrap_B":2000,"q_sensitivity_levels":["q0_no_q","q10","q15","q20","q25","q30","q35","q40"],"fdr_note":"探索性多重比较披露；对 3 个轨道的 Unit 与实水主对照共 6 个双侧检验做 BH-FDR。"},pd.DataFrame(rows)


def main()->None:
    below_normal(); OUT.mkdir(parents=True,exist_ok=True); start=time.time(); print("[0/5] 读取冻结缓存",flush=True)
    data=load(); print(f"[1/5] 缓存已读，耗时 {time.time()-start:.1f}s",flush=True)
    cal,card=h05(data);cal.to_csv(OUT/"h05_cross_market_calibration.csv",index=False,encoding="utf-8-sig");card.to_csv(OUT/"h05_card_concentration.csv",index=False,encoding="utf-8-sig"); print("[2/5] H05 完成",flush=True)
    for key in ("v4_early","v4_t20"):
        rate=float(data[key].y_unb.mean()); assert .45 < rate < .75, f"标签不败率异常/疑似泄漏：{key}={rate:.4f}"
    water=h06_water(data); water.to_csv(OUT/"h06_water_buckets.csv",index=False,encoding="utf-8-sig"); causal=h06_causal(data)
    assert (causal["gate_060"]["n"],causal["gate_060"]["unit_total"])==(1848,328.0)
    assert abs(causal["gate_060"]["pnl_total"]-103.87)<.02
    assert (causal["gate_076"]["n"],causal["gate_076"]["unit_total"])==(1811,221.0)
    assert abs(causal["gate_076"]["pnl_total"]-59.40)<.02
    assert (causal["oracle_gate_076"]["n"],causal["oracle_gate_076"]["unit_total"])==(1811,316.0)
    assert abs(causal["oracle_gate_076"]["pnl_total"]-144.44)<.02
    early_picks,_=causal_select(data["v4_early"],"ev_unit",.70,causal_live=False)
    assert (len(early_picks),float(early_picks.unit.sum()))==(1841,353.0)
    assert abs(float(early_picks.pnl.sum())-139.96)<.02
    (OUT/"h06_g076_causal_gap_decomp.json").write_text(json.dumps(causal,ensure_ascii=False,indent=2),encoding="utf-8"); h06_ev_water(data).to_csv(OUT/"h06_ev_unit_vs_ev_water.csv",index=False,encoding="utf-8-sig"); print("[3/5] H06 完成；因果与 Oracle 硬锚点断言通过",flush=True)
    cal7=h07(data); cal7.to_csv(OUT/"h07_calibration_4arms.csv",index=False,encoding="utf-8-sig"); print("[4/5] H07 完成",flush=True)
    comp,dis=h08(data);comp.to_csv(OUT/"h08_dual_complementarity.csv",index=False,encoding="utf-8-sig");dis.to_csv(OUT/"h08_disagreement_bins.csv",index=False,encoding="utf-8-sig"); print("[5/5] H08/H12 计算",flush=True)
    h12j,season=h12(data); season.to_csv(OUT/"h12_season_window_consistency.csv",index=False,encoding="utf-8-sig");(OUT/"h12_falsification_tests.json").write_text(json.dumps(h12j,ensure_ascii=False,indent=2),encoding="utf-8")
    summary={"scope":"V3.4/V4 2023-24..2025-26 Dev OOF; no model training","cache_rows":{k:len(v) for k,v in data.items()},"calibration_temperature_fit_count_total":30,"calibration_temperature_fit_scope":"30 个共同 Dev 窗温度优化；每窗合并 Early 与 T-20 已成熟历史 OOF，仅拟合一个标量 T 并应用到两轨道。","h12":h12j,"high_level":{"v4_early_n":len(data["v4_early"]),"v4_t20_n":len(data["v4_t20"]),"g060":causal["gate_060"],"g076":causal["gate_076"],"g060_oracle_to_causal_loss":causal["g060_causal_minus_oracle"]["oracle_to_causal_pnl_loss"],"g076_oracle_to_causal_loss":causal["g076_causal_minus_oracle"]["oracle_to_causal_pnl_loss"]},"limitations":["S0 缓存 water 字段为结算实水 PnL；盘口水位分桶已改用 hk_odds。","P0 CSV 已生成；P1 从指定 OOF 缓存复算，图表阶段直接复用 P0 已落盘结果。","H07 使用共同窗口温度：Early 与 T-20 的历史成熟 OOF 合并拟合每窗单一 T，严格 30 次标量优化。"]}
    (OUT/"p1_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"完成：{OUT}；总耗时 {time.time()-start:.1f}s",flush=True)

if __name__=="__main__": main()
