"""V34-H2H Stage 2B: cross-market diagnostics, causal calibration, charts and receipts.

仅处理 Dev 31 窗冻结 OOF；不训练预测模型。温度/EV 标量仅按前序成熟窗滚动拟合。
"""
from __future__ import annotations

import os
import shutil
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import ctypes
import gc
import hashlib
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from products.settlement import settlement_pnl

ROOT = Path(__file__).resolve().parents[3]
ART = ROOT / "artifacts/m3_v34_h2h"
CACHE = ART / "cache"
OUT = ART / "phase2"
CHARTS = ART / "charts"
RECEIPTS = ROOT / "research/experiments/EXP-V4-V34-H2H/receipts"
MAIN = Path(r"D:\euro_football_pipeline")
V34_E = MAIN / "artifacts/m3_mic/agent_m/dev_early_picks.csv"
V34_L = MAIN / "artifacts/m3_mic/agent_m/dev_live_picks.csv"
SEASONS = ("2023-24", "2024-25", "2025-26")
P5 = ["p_loss", "p_half_loss", "p_push", "p_half_win", "p_win"]
STATE_UNIT = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
MARKETS = ("goal", "corner", "card")
SEED = 20261226
BOOT_B = 400
plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"], "axes.unicode_minus": False, "figure.facecolor": "white"})


def set_below_normal() -> None:
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
        except Exception:
            pass


def load_data() -> dict[str, pd.DataFrame]:
    names = {"v34_early": "v34_early_full_oof.parquet", "v34_live_j1": "v34_live_j1_full_oof.parquet", "v4_early": "v4_early_dual_oof.parquet", "v4_live_j1": "v4_live_j1_dual_oof.parquet", "v4_live_t20": "v4_live_t20_dual_oof.parquet"}
    result = {}
    for key, name in names.items():
        d = pd.read_parquet(CACHE / name)
        d["match_id"] = pd.to_numeric(d["match_id"], errors="raise").to_numpy(dtype=np.int64)
        d["unit"] = pd.to_numeric(d["unit"], errors="raise").astype(float)
        d["hk_odds"] = pd.to_numeric(d["hk_odds"], errors="raise").astype(float)
        d["pnl"] = settlement_pnl(d.unit.to_numpy(float), d.hk_odds.to_numpy(float))
        # S0 的 water 是实水 PnL；任何盘口水位判断只能读 hk_odds。
        if "mcat" in d: d["mcat"] = d.mcat.astype(str).str.lower()
        if "season" in d: d["season"] = d.season.astype(str)
        if key.startswith("v4_"):
            d["kickoff_utc"] = pd.to_datetime(d.kickoff_utc, utc=True)
            d["window_id"] = d.season.astype(str) + "_" + pd.to_datetime(d.decision_at, utc=True).dt.strftime("%Y-%m")
        result[key] = d
    return result


def cluster_ci(frame: pd.DataFrame, col: str) -> tuple[float, float]:
    """7 日连续销售日移动簇 bootstrap mean CI，保留日内相关性。"""
    x = frame[["sales_day", col]].dropna().copy()
    if x.empty: return np.nan, np.nan
    days = sorted(x.sales_day.astype(str).unique())
    daily = x.groupby("sales_day", sort=True)[col].agg(["sum", "count"]).reindex(days, fill_value=0)
    vals = daily["sum"].to_numpy(float); counts = daily["count"].to_numpy(float); n = counts.sum()
    if n <= 1: return float(vals.sum()/max(n, 1)), float(vals.sum()/max(n, 1))
    rng = np.random.default_rng(SEED + len(x) + len(days))
    blocks = int(np.ceil(len(days) / 7)); starts = rng.integers(0, len(days), size=(BOOT_B, blocks))
    idx = (starts[:, :, None] + np.arange(7)[None, None, :]) % len(days)
    ix = idx.reshape(BOOT_B, -1)[:, :len(days)]
    means = vals[ix].sum(axis=1) / np.maximum(counts[ix].sum(axis=1), 1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def cluster_diff_ci(a: pd.DataFrame, b: pd.DataFrame, col: str) -> tuple[float, float, float]:
    """同一销售日日历上成对重采样两组均值差的 7 日块 CI。"""
    days=sorted(set(a.sales_day.astype(str))|set(b.sales_day.astype(str)))
    if not days:return np.nan,np.nan,np.nan
    aa=a.groupby("sales_day")[col].agg(["sum","count"]).reindex(days,fill_value=0)
    bb=b.groupby("sales_day")[col].agg(["sum","count"]).reindex(days,fill_value=0)
    av=aa["sum"].to_numpy(float);ac=aa["count"].to_numpy(float);bv=bb["sum"].to_numpy(float);bc=bb["count"].to_numpy(float)
    point=float(av.sum()/max(ac.sum(),1)-bv.sum()/max(bc.sum(),1))
    rng=np.random.default_rng(SEED+len(a)+3*len(b));blocks=int(np.ceil(len(days)/7));starts=rng.integers(0,len(days),size=(BOOT_B,blocks));idx=((starts[:,:,None]+np.arange(7)[None,None,:])%len(days)).reshape(BOOT_B,-1)[:,:len(days)]
    dif=av[idx].sum(axis=1)/np.maximum(ac[idx].sum(axis=1),1)-bv[idx].sum(axis=1)/np.maximum(bc[idx].sum(axis=1),1)
    lo,hi=np.quantile(dif,[.025,.975]);return point,float(lo),float(hi)


def stats_row(g: pd.DataFrame, dataset: str, layer: str, **dims) -> dict:
    pred = g["_pred"].to_numpy(float) if "_pred" in g else np.full(len(g), np.nan)
    actual = g.unit.to_numpy(float)
    unit_lo, unit_hi = cluster_ci(g.assign(_value=g.unit), "_value")
    if np.isfinite(pred).any():
        bias_frame = g.assign(_bias=g.unit.to_numpy(float) - pred)
        bias_lo, bias_hi = cluster_ci(bias_frame, "_bias")
    else:
        bias_lo = bias_hi = np.nan
    return {"dataset": dataset, "layer": layer, **dims, "n": len(g), "pred_ev_mean": float(np.nanmean(pred)) if np.isfinite(pred).any() else np.nan, "actual_unit_mean": float(np.mean(actual)), "bias_actual_minus_pred": float(np.mean(actual-pred)) if np.isfinite(pred).any() else np.nan, "actual_water_mean": float(g.pnl.mean()), "unbeaten_rate": float(g.y_unb.mean()) if "y_unb" in g else np.nan, "unit_ci95_low": unit_lo, "unit_ci95_high": unit_hi, "bias_ci95_low": bias_lo, "bias_ci95_high": bias_hi}


def line_type(line: pd.Series) -> pd.Series:
    frac = np.mod(np.abs(pd.to_numeric(line, errors="coerce").to_numpy(float)), 1)
    return pd.Series(np.select([np.isclose(frac, 0), np.isclose(frac, .5), np.isclose(frac, .25) | np.isclose(frac, .75)], ["whole", "half", "quarter"], default="other"), index=line.index)


def b1(data: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rows = []
    v4_keys = ("v4_early", "v4_live_j1", "v4_live_t20")
    ev_edges = [-np.inf, 0, .05, .10, .15, np.inf]; ev_labels = ("<0", "0-0.05", "0.05-0.10", "0.10-0.15", "0.15+")
    water_edges = [-np.inf, .60, .70, .76, .85, .95, np.inf]; water_labels = ("<0.60", "0.60-0.70", "0.70-0.76", "0.76-0.85", "0.85-0.95", "0.95+")
    for key in v4_keys:
        d = data[key].copy(); d["_pred"] = d.ev_unit.to_numpy(float)
        d["ev_bin"] = pd.cut(d._pred, ev_edges, labels=ev_labels, right=False, include_lowest=True)
        d["line_type"] = line_type(d.line)
        d["water_bucket"] = pd.cut(d.hk_odds, water_edges, labels=water_labels, right=False, include_lowest=True)
        for season in ("all", *SEASONS):
            ds = d if season == "all" else d.loc[d.season.eq(season)]
            for market in MARKETS:
                dm = ds.loc[ds.mcat.eq(market)]
                for ev in ev_labels:
                    g = dm.loc[dm.ev_bin.eq(ev)]
                    if len(g): rows.append(stats_row(g,key,"season_market_ev",season=season,market=market,ev_bin=ev))
        for market in MARKETS:
            dm = d.loc[d.mcat.eq(market)]
            for lt in ("whole","half","quarter"):
                gl = dm.loc[dm.line_type.eq(lt)]
                for tail, mask in (("all",np.ones(len(gl),bool)),(">=0.10",gl.ev_unit.ge(.10).to_numpy()),(">=0.15",gl.ev_unit.ge(.15).to_numpy())):
                    g=gl.loc[mask]
                    if len(g): rows.append(stats_row(g,key,"line_ev_tail",market=market,line_type=lt,ev_tail=tail))
            for water in water_labels:
                gw=dm.loc[dm.water_bucket.eq(water)]
                for tail, mask in (("all",np.ones(len(gw),bool)),(">=0.10",gw.ev_unit.ge(.10).to_numpy())):
                    g=gw.loc[mask]
                    if len(g): rows.append(stats_row(g,key,"water_ev_tail",market=market,water_bucket=water,ev_tail=tail))
    # V3.4 分数不是 EV；保留市场及全季 Unit/实水对照，预测偏差字段留空以免混淆量纲。
    for key in ("v34_early","v34_live_j1"):
        d=data[key].copy(); d["pnl"]=settlement_pnl(d.unit.to_numpy(float),d.hk_odds.to_numpy(float)); d["_pred"]=np.nan
        for market in MARKETS:
            g=d.loc[d.mcat.astype(str).str.lower().eq(market)]
            if len(g): rows.append(stats_row(g,key,"v34_market_reference",season="all",market=market,ev_bin="not_applicable"))
    detail=pd.DataFrame(rows)
    # 重点诊断：goal EV>=.15 相对 corner/card 偏差，按季及 line type 展开。
    diag=[]
    for key in v4_keys:
        d=data[key].copy(); d["bias"]=d.unit-d.ev_unit; d["line_type"]=line_type(d.line)
        for season in SEASONS:
            for market in MARKETS:
                g=d.loc[d.season.eq(season)&d.mcat.eq(market)&d.ev_unit.ge(.15)]
                lo,hi=cluster_ci(g.assign(_b=g.bias),"_b") if len(g) else (np.nan,np.nan)
                diag.append({"dataset":key,"season":season,"market":market,"n":len(g),"pred_ev_mean":float(g.ev_unit.mean()) if len(g) else np.nan,"actual_unit_mean":float(g.unit.mean()) if len(g) else np.nan,"bias":float(g.bias.mean()) if len(g) else np.nan,"bias_ci95_low":lo,"bias_ci95_high":hi})
        for lt in ("whole","half","quarter"):
            g=d.loc[d.mcat.eq("goal")&d.ev_unit.ge(.15)&d.line_type.eq(lt)]
            lo,hi=cluster_ci(g.assign(_b=g.bias),"_b") if len(g) else (np.nan,np.nan)
            diag.append({"dataset":key,"season":"all","market":f"goal_{lt}","n":len(g),"pred_ev_mean":float(g.ev_unit.mean()) if len(g) else np.nan,"actual_unit_mean":float(g.unit.mean()) if len(g) else np.nan,"bias":float(g.bias.mean()) if len(g) else np.nan,"bias_ci95_low":lo,"bias_ci95_high":hi})
    stability=pd.DataFrame(diag)
    question={}
    for key in ("v4_early","v4_live_t20"):
        sub=stability.loc[(stability.dataset.eq(key))&stability.market.isin(MARKETS)]
        goal=sub.loc[sub.market.eq("goal")].set_index("season")
        others=sub.loc[sub.market.isin(["corner","card"])].groupby("season").agg(bias=("bias","mean"),lo=("bias_ci95_low","min"),hi=("bias_ci95_high","max"))
        seasons=[]
        for s in SEASONS:
            if s not in goal.index or s not in others.index: continue
            src=data[key];src=src.loc[src.season.eq(s)].copy();src["_bias"]=src.unit-src.ev_unit
            gg=src.loc[src.mcat.eq("goal")&src.ev_unit.ge(.15)];oo=src.loc[src.mcat.isin(["corner","card"])&src.ev_unit.ge(.15)]
            diff,lo,hi=cluster_diff_ci(gg,oo,"_bias")
            seasons.append({"season":s,"goal_bias":float(gg._bias.mean()),"corner_card_mean_bias":float(oo._bias.mean()),"goal_minus_others":diff,"diff_ci95_low":lo,"diff_ci95_high":hi,"significant_negative":bool(hi<0)})
        question[key]={"seasons":seasons,"direction_consistent_3_of_3":bool(len(seasons)==3 and all(x["goal_minus_others"]<0 for x in seasons)),"significant_3_of_3":bool(len(seasons)==3 and all(x["significant_negative"] for x in seasons)),"note":"goal 与 corner/card 合并组在同一销售日序列上做配对 7 日移动块 bootstrap；CI 直接覆盖 bias 均值差。"}
    summary={"scope":"V4 Early/Live J1/Live T-20 Dev 31-window OOF; V3.4 market reference rows have no EV-scale score","high_ev_goal_vs_corner_card":question,"hk_odds_column":"hk_odds","bootstrap":{"method":"moving 7-sales-day block bootstrap","B":BOOT_B,"seed":SEED}}
    return detail,stability,summary


def temperature(p: np.ndarray, t: float) -> np.ndarray:
    p=np.clip(p,1e-15,1.0); z=np.power(p,1.0/t); return z/z.sum(axis=1,keepdims=True)


def target_state(unit: np.ndarray) -> np.ndarray:
    return np.argmin(np.abs(unit[:,None]-STATE_UNIT[None,:]),axis=1)


def fit_temp(p: np.ndarray, y: np.ndarray) -> float:
    target=target_state(y)
    def loss(t):
        q=temperature(p,t); return float(-np.log(np.clip(q[np.arange(len(y)),target],1e-15,1)).mean())
    return float(minimize_scalar(loss,bounds=(.7,2.0),method="bounded",options={"xatol":1e-4}).x)


def calc_ev(p: np.ndarray, hk: np.ndarray) -> np.ndarray:
    return -p[:,0]-0.5*p[:,1]+0.5*p[:,3]+p[:,4]*hk


def select_track(d: pd.DataFrame, score: np.ndarray, gate: float, live: bool) -> pd.DataFrame:
    z=d.copy(); z["_score"]=score; z=z.loc[(z.legal_mask>0)&z.hk_odds.ge(gate)&z._score.gt(.02)].copy()
    wavecols=["sales_day","kickoff_utc"] if live else ["sales_day"]
    allwaves=d[wavecols].drop_duplicates().sort_values(wavecols,kind="mergesort").itertuples(index=False,name=None)
    z=z.sort_values([*wavecols,"_score","match_id","market_key","side_tag"],ascending=[*([True]*len(wavecols)),False,True,True,True],kind="mergesort")
    best=z.drop_duplicates([*wavecols,"match_id"],keep="first")
    groups={tuple(k) if isinstance(k,tuple) else (k,):g for k,g in best.groupby(wavecols,sort=False)}
    hist=[]; picked=[]; used={}
    for rawkey in allwaves:
        key=tuple(rawkey); day=str(key[0]); threshold=max(.02,float(np.quantile(hist,.25))) if hist else .02
        g=groups.get(key)
        if g is not None:
            q=g.loc[g._score.gt(threshold)].sort_values(["_score","match_id"],ascending=[False,True],kind="mergesort")
            chosen=q.head(max(0,5-used.get(day,0)))
            picked.extend(chosen.index.tolist()); used[day]=used.get(day,0)+len(chosen)
            hist.extend(g.loc[g._score.gt(.02),"_score"].astype(float).tolist())
    out=d.loc[picked].copy(); out["score_cal"] = score[np.asarray(picked,dtype=np.int64)] if False else np.nan
    if len(out): out["pnl"]=settlement_pnl(out.unit.to_numpy(float),out.hk_odds.to_numpy(float))
    return out


def calibration_track(d: pd.DataFrame, track: str) -> tuple[pd.DataFrame,pd.DataFrame,dict]:
    started=time.perf_counter(); x=d.copy().reset_index(drop=True)
    windows=sorted(x.window_id.unique()); x["window_idx"]=pd.Categorical(x.window_id,categories=windows,ordered=True).codes
    p=x[P5].to_numpy(float); y=x.unit.to_numpy(float); markets=x.mcat.to_numpy(str); hk=x.hk_odds.to_numpy(float)
    # 不对非法态赋质量；五态缓存中的零概率会一直为零。
    p=np.clip(p,0,1); p=p/np.maximum(p.sum(axis=1,keepdims=True),1e-15)
    raw_ev=x.ev_unit.to_numpy(float)
    arm_scores={name:np.empty(len(x),dtype=float) for name in ("Arm0_Raw","Arm1_GlobalTemp","Arm2_MarketTemp","Arm3_MarketShrinkageEV")}
    arm_probs={name:np.empty_like(p) for name in ("Arm0_Raw","Arm1_GlobalTemp","Arm2_MarketTemp")}
    fit_counts={name:0 for name in arm_scores}; fit_params={name:0 for name in arm_scores}
    for wi,w in enumerate(windows):
        cur=np.flatnonzero(x.window_idx.to_numpy()==wi); hist=np.flatnonzero(x.window_idx.to_numpy()<wi)
        arm_scores["Arm0_Raw"][cur]=raw_ev[cur]
        arm_probs["Arm0_Raw"][cur]=p[cur]
        if wi==0:
            arm_scores["Arm1_GlobalTemp"][cur]=arm_scores["Arm0_Raw"][cur]
            arm_scores["Arm2_MarketTemp"][cur]=arm_scores["Arm0_Raw"][cur]
            arm_scores["Arm3_MarketShrinkageEV"][cur]=arm_scores["Arm0_Raw"][cur]
            arm_probs["Arm1_GlobalTemp"][cur]=p[cur]
            arm_probs["Arm2_MarketTemp"][cur]=p[cur]
            continue
        t=fit_temp(p[hist],y[hist]); fit_counts["Arm1_GlobalTemp"]+=1;fit_params["Arm1_GlobalTemp"]+=1
        gp=temperature(p[cur],t); arm_probs["Arm1_GlobalTemp"][cur]=gp
        # Keep the frozen DUAL_eq EV baseline and apply only the probability-calibration delta.
        arm_scores["Arm1_GlobalTemp"][cur]=raw_ev[cur]+calc_ev(gp,hk[cur])-calc_ev(p[cur],hk[cur])
        for market in MARKETS:
            hm=hist[markets[hist]==market]; cm=cur[markets[cur]==market]
            tm=fit_temp(p[hm],y[hm]) if len(hm) else 1.0; fit_counts["Arm2_MarketTemp"]+=1;fit_params["Arm2_MarketTemp"]+=1
            if len(cm):
                mp=temperature(p[cm],tm); arm_probs["Arm2_MarketTemp"][cm]=mp
                arm_scores["Arm2_MarketTemp"][cm]=raw_ev[cm]+calc_ev(mp,hk[cm])-calc_ev(p[cm],hk[cm])
            # 收缩斜率通过历史 EV 与结算 Unit 的 ridge MSE 拟合，惩罚项向 a=1 收缩。
            raw=calc_ev(p[hm],hk[hm]) if len(hm) else np.array([0.0]); target=y[hm] if len(hm) else np.array([0.0])
            def objective(a): return float(np.mean((a*raw-target)**2)+0.05*(a-1.0)**2)
            a=float(minimize_scalar(objective,bounds=(.3,1.2),method="bounded",options={"xatol":1e-4}).x);fit_counts["Arm3_MarketShrinkageEV"]+=1;fit_params["Arm3_MarketShrinkageEV"]+=1
            if len(cm):arm_scores["Arm3_MarketShrinkageEV"][cm]=a*calc_ev(p[cm],hk[cm])
        # Null/unknown market values retain raw EV explicitly.
        for arm in ("Arm2_MarketTemp","Arm3_MarketShrinkageEV"):
            missing=cur[~np.isin(markets[cur],MARKETS)];arm_scores[arm][missing]=arm_scores["Arm0_Raw"][missing]
            if arm=="Arm2_MarketTemp":arm_probs[arm][missing]=p[missing]
    rows=[]; seasonrows=[]
    live=track=="v4_live_t20"; gate=.70 if track=="v4_early" else .60
    raw_metric=[]
    for arm,score in arm_scores.items():
        picks=select_track(x,score,gate,live)
        # pick table score used for q25 selection is set at source rows for auditability.
        if len(picks):
            picks["_score"] = score[picks.index.to_numpy(dtype=np.int64)]
            picks["pnl"]=settlement_pnl(picks.unit.to_numpy(float),picks.hk_odds.to_numpy(float))
        seasons=("all",*SEASONS)
        for season in seasons:
            g=picks if season=="all" else picks.loc[picks.season.eq(season)]
            daily=g.groupby("sales_day",sort=True)[["unit","pnl"]].sum() if len(g) else pd.DataFrame(columns=["unit","pnl"])
            def dd(col):
                a=daily[col].to_numpy(float); c=np.r_[0,np.cumsum(a)]; return float(np.max(np.maximum.accumulate(c)-c)) if len(a) else 0.0
            high=x.loc[x.mcat.eq("goal")&x.ev_unit.ge(.15)] if arm=="Arm0_Raw" else x.loc[x.mcat.eq("goal")&pd.Series(score,index=x.index).ge(.15)]
            bias=float((high.unit-score[high.index.to_numpy(dtype=np.int64)]).mean()) if len(high) else np.nan
            metric={"track":track,"arm":arm,"season":season,"n":len(g),"unbeaten_rate":float(g.y_unb.mean()) if len(g) else np.nan,"unit_total":float(g.unit.sum()) if len(g) else 0.0,"water_total":float(g.pnl.sum()) if len(g) else 0.0,"unit_drawdown":dd("unit"),"water_drawdown":dd("pnl"),"goal_ev15_bias":bias,"logloss":np.nan,"rps":np.nan,"ece":np.nan,"fit_count_total":fit_counts[arm],"parameter_count_total":fit_params[arm],"elapsed_seconds":None}
            if arm in arm_probs:
                mask=np.ones(len(x),bool) if season=="all" else x.season.eq(season).to_numpy()
                probs=np.clip(arm_probs[arm][mask],1e-12,1); probs=probs/probs.sum(axis=1,keepdims=True)
                yy=target_state(y[mask]); metric["logloss"]=float(-np.log(probs[np.arange(len(yy)),yy]).mean())
                cdf=np.cumsum(probs,axis=1)[:,:4]; obs=(yy[:,None]<=np.arange(4)).astype(float);metric["rps"]=float(np.mean(np.sum((cdf-obs)**2,axis=1)/4))
                conf=probs.max(axis=1); correct=probs.argmax(axis=1)==yy; ece=0.0
                for left in np.linspace(0,1,11)[:-1]:
                    inside=(conf>=left)&(conf<(left+.1 if left<.9 else 1.000001))
                    if inside.any():ece+=float(inside.mean()*abs(correct[inside].mean()-conf[inside].mean()))
                metric["ece"]=ece
            rows.append(metric)
            if season!="all":seasonrows.append(metric.copy())
    elapsed=time.perf_counter()-started
    for r in rows:r["elapsed_seconds"]=elapsed
    budget={"track":track,"windows":len(windows),"window_mapping":"season + decision_at calendar month, chronological; window 0 unfit","arms":{k:{"fits":fit_counts[k],"scalar_parameters_fitted":fit_params[k],"expected_fits":(0 if k=="Arm0_Raw" else (len(windows)-1)*(1 if k=="Arm1_GlobalTemp" else 3))} for k in arm_scores},"elapsed_seconds":elapsed,"p5_temperature_bounds":[.7,2.0],"market_shrinkage_bounds":[.3,1.2],"ridge_lambda":.05}
    return pd.DataFrame(rows),pd.DataFrame(seasonrows),budget


def early_decomp(data: dict[str,pd.DataFrame]) -> tuple[pd.DataFrame,pd.DataFrame,dict]:
    d=data["v4_early"]
    # Main anchor selection across the full OOF timeline.
    allp=select_track(d,d.ev_unit.to_numpy(float),.70,False)
    season_rows=[]; market_rows=[]
    season_picks={s:allp.loc[allp.season.eq(s)].sort_values("ev_unit",ascending=False,kind="mergesort") for s in SEASONS}
    equal_n=min((len(g) for g in season_picks.values()),default=0)
    for season in SEASONS:
        g=allp.loc[allp.season.eq(season)]
        eq=season_picks[season].head(equal_n)
        season_rows.append({"season":season,"n":len(g),"unit_total":float(g.unit.sum()),"water_total":float(settlement_pnl(g.unit.to_numpy(float),g.hk_odds.to_numpy(float)).sum()) if len(g) else 0.0,"equal_n":equal_n,"equal_n_unit_total":float(eq.unit.sum()),"equal_n_water_total":float(settlement_pnl(eq.unit.to_numpy(float),eq.hk_odds.to_numpy(float)).sum()) if len(eq) else 0.0,"mean_hk_odds":float(g.hk_odds.mean()) if len(g) else np.nan,"mean_ic":float(g.p5_l1_diff.mean()) if len(g) and "p5_l1_diff" in g else np.nan})
        for m in MARKETS:
            gm=g.loc[g.mcat.eq(m)];market_rows.append({"season":season,"market":m,"n":len(gm),"unit_total":float(gm.unit.sum()),"water_total":float(settlement_pnl(gm.unit.to_numpy(float),gm.hk_odds.to_numpy(float)).sum()) if len(gm) else 0.0})
    # g0.76 causal counterfactual anchor; P19-style within-day cap and mature q25 selection.
    g76=select_track(data["v4_live_t20"],data["v4_live_t20"].ev_unit.to_numpy(float),.76,True)
    g076={"n":len(g76),"unit_total":float(g76.unit.sum()),"water_total":float(settlement_pnl(g76.unit.to_numpy(float),g76.hk_odds.to_numpy(float)).sum()) if len(g76) else 0.0}
    return pd.DataFrame(season_rows),pd.DataFrame(market_rows),{"early_seasonal":season_rows,"g076_counterfactual":g076}


def chart_reliability(data,detail):
    fig,axs=plt.subplots(1,2,figsize=(13,5))
    for ax,key,title in ((axs[0],"v4_early","Early"),(axs[1],"v4_live_t20","Live T-20")):
        sub=detail.loc[(detail.dataset.eq(key))&detail.layer.eq("season_market_ev")&detail.season.isin(SEASONS)&detail.ev_bin.notna()]
        for market,color in zip(MARKETS,("#c44e52","#4c72b0","#55a868")):
            g=sub.loc[sub.market.eq(market)].groupby("ev_bin",observed=True).apply(lambda z:pd.Series({"n":z.n.sum(),"pred":np.average(z.pred_ev_mean,weights=z.n),"actual":np.average(z.actual_unit_mean,weights=z.n),"lo":np.average(z.unit_ci95_low,weights=z.n),"hi":np.average(z.unit_ci95_high,weights=z.n)}),include_groups=False).reset_index()
            if len(g):ax.errorbar(g.pred,g.actual,yerr=[np.maximum(0,g.actual-g.lo),np.maximum(0,g.hi-g.actual)],marker="o",color=color,label=market,capsize=3);ax.scatter(g.pred,g.actual,s=np.clip(np.sqrt(g.n)*4,18,150),color=color)
        ax.plot([-.15,.3],[-.15,.3],"k:",lw=1);ax.set_title(f"{title} · 三市场 EV 可靠性");ax.set_xlabel("预测 EV / 单");ax.set_ylabel("实际 Unit / 单");ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(CHARTS/"12_cross_market_seasonal_reliability.png",dpi=300,bbox_inches="tight");plt.close(fig)


def chart_decay(seasonal,markets):
    fig,axs=plt.subplots(1,3,figsize=(14,4.7)); seasons=list(SEASONS); x=np.arange(3)
    axs[0].bar(x,seasonal.unit_total,color="#4c72b0",label="Unit");axs[0].bar(x,seasonal.water_total,color="#dd8452",alpha=.8,label="实水");axs[0].set_xticks(x,seasons);axs[0].set_title("Early 分季收益");axs[0].legend()
    axs[0].plot(x,seasonal.equal_n_unit_total,color="#17365d",marker="o",linestyle="--",label=f"等量 Unit (N={int(seasonal.equal_n.iloc[0])})");axs[0].plot(x,seasonal.equal_n_water_total,color="#8b4513",marker="s",linestyle="--",label="等量实水");axs[0].legend(fontsize=8)
    for m,c in zip(MARKETS,("#c44e52","#4c72b0","#55a868")):
        z=markets.loc[markets.market.eq(m)].set_index("season").reindex(seasons);axs[1].plot(x,z.water_total,marker="o",label=m,color=c)
    axs[1].set_xticks(x,seasons);axs[1].set_title("实水市场贡献拆解");axs[1].legend()
    axs[2].plot(x,seasonal.mean_hk_odds,marker="o",label="平均港水");axs[2].plot(x,seasonal.mean_ic,marker="s",label="双模型分歧 L1");axs[2].set_xticks(x,seasons);axs[2].set_title("港水与 IC 变化");axs[2].legend();[a.grid(alpha=.2) for a in axs]
    fig.tight_layout();fig.savefig(CHARTS/"11_early_seasonal_decay_decomp.png",dpi=300,bbox_inches="tight");plt.close(fig)


def chart_calib(calib):
    fig,axs=plt.subplots(1,3,figsize=(15.5,4.8))
    arms=["Arm0_Raw","Arm1_GlobalTemp","Arm2_MarketTemp","Arm3_MarketShrinkageEV"]
    labels=["Raw","Global T","Market T","Market slope"]
    colors=["#777777","#4c72b0","#55a868","#c44e52"]
    for ax,track,title in zip(axs[:2],("v4_early","v4_live_t20"),("Early","Live T-20")):
        z=calib.loc[calib.track.eq(track)&calib.season.eq("all")].set_index("arm")
        ax.bar(np.arange(4),[z.loc[a,"goal_ev15_bias"] for a in arms],color=colors);ax.set_xticks(np.arange(4),labels,rotation=18);ax.axhline(0,color="k",lw=.8);ax.set_title(f"{title} · Goal EV≥0.15 偏差");ax.set_ylabel("实际 Unit − 预测 EV");ax.grid(alpha=.2)
    ax2=axs[2]
    for track,marker,prefix in (("v4_early","o","Early "),("v4_live_t20","s","T-20 ")):
        z=calib.loc[calib.track.eq(track)&calib.season.eq("all")].set_index("arm")
        for a,lb,c in zip(arms,labels,colors):
            x=float(z.loc[a,"water_drawdown"]); y=float(z.loc[a,"water_total"])
            ax2.scatter(x,y,s=70,marker=marker,color=c,label=f"{prefix}{lb}")
            ax2.annotate(f"{prefix}{lb}",(x,y),fontsize=7,xytext=(4,3),textcoords="offset points")
    ax2.set_title("4 臂实水收益 vs 最大回撤");ax2.set_xlabel("最大累计实水回撤 (w)");ax2.set_ylabel("总实水收益 (w)");ax2.grid(alpha=.2)
    fig.tight_layout();fig.savefig(CHARTS/"13_cross_market_causal_calib_compare.png",dpi=300,bbox_inches="tight");plt.close(fig)


def chart_g076_cf():
    p=OUT/"a2_g076_counterfactual_2x2x2.json"
    if not p.exists(): return None
    j=json.loads(p.read_text(encoding="utf-8"))
    arms=j["arms"]; eff=j["effects_water"]
    fig,axs=plt.subplots(1,2,figsize=(14,5))
    keys=["g0.60_self_q25_Cap5","g0.76_locked_g060_q25_Cap5","g0.76_self_q25_Cap5","g0.60_self_q25_NoCap","g0.76_locked_g060_q25_NoCap","g0.76_self_q25_NoCap"]
    lbs=["g0.60\nCap5","g0.76+锁q25\nCap5","g0.76+自q25\nCap5","g0.60\nNoCap","g0.76+锁q25\nNoCap","g0.76+自q25\nNoCap"]
    vals=[arms[k]["water"] for k in keys]
    cols=["#4c72b0","#55a868","#c44e52","#7aa6d8","#88c999","#e07b7e"]
    axs[0].bar(np.arange(len(keys)),vals,color=cols);axs[0].set_xticks(np.arange(len(keys)),lbs,fontsize=8)
    for i,v in enumerate(vals): axs[0].text(i,v+2.5,f"{v:+.1f}w",ha="center",fontsize=8)
    axs[0].set_title("Live T-20 g0.76 2×2×2 反事实总实水");axs[0].set_ylabel("总实水 PnL (w)");axs[0].grid(alpha=.2)
    ek=["纯水门直筛\n(锁q25+NoCap)","q25阈值下移\n(NoCap纯漂移)","水门×容量\nDiD交互","三阶耦合\n(漂移×容量)","净总差\n(g0.76−g0.60)"]
    ev=[eff["direct_gate_g076_minus_g060_locked_no_cap"],eff["q25_drift_g076_self_minus_locked_no_cap"],eff["gate_by_capacity_interaction_difference_in_differences"],eff["q25_drift_x_capacity_coupling"],arms["g0.76_self_q25_Cap5"]["water"]-arms["g0.60_self_q25_Cap5"]["water"]]
    ec=["#55a868" if v>=0 else "#c44e52" for v in ev[:-1]]+["#4c72b0"]
    axs[1].bar(np.arange(len(ek)),ev,color=ec);axs[1].axhline(0,color="k",lw=.8);axs[1].set_xticks(np.arange(len(ek)),ek,fontsize=8)
    for i,v in enumerate(ev): axs[1].text(i,v+(2.5 if v>=0 else -5.5),f"{v:+.2f}w",ha="center",fontsize=8)
    axs[1].set_title("正交因果拆解（打破“100%容量挤出”会计归因）");axs[1].set_ylabel("实水增量 (w)");axs[1].grid(alpha=.2)
    fig.tight_layout();outp=CHARTS/"15_g076_counterfactual_2x2x2.png";fig.savefig(outp,dpi=300,bbox_inches="tight");plt.close(fig)
    return outp


def chart_scatter(data):
    fig,axs=plt.subplots(1,3,figsize=(15,4.8))
    d=data["v4_live_t20"]
    for ax,m in zip(axs,MARKETS):
        g=d.loc[d.mcat.eq(m)]; ax.scatter(g.ev_unit,g.unit,s=5,alpha=.14,label="实际 Unit"); ax.scatter(g.ev_unit,g.pnl,s=5,alpha=.12,label="实水")
        tail=g.loc[g.ev_unit.ge(.15)]; lo,hi=cluster_ci(tail.assign(_u=tail.unit),"_u") if len(tail) else (np.nan,np.nan)
        ax.axvline(.15,color="#c44e52",linestyle=":");ax.set_title(f"{m} · 尾部 N={len(tail):,}, Unit CI [{lo:.3f}, {hi:.3f}]");ax.set_xlabel("预测 EV / 单");ax.set_ylabel("结算收益 / 单");ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(CHARTS/"14_market_ev_scatter_and_tail_ci.png",dpi=300,bbox_inches="tight");plt.close(fig)


def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
    return h.hexdigest()


def write_receipts(data,summary,budgets,charts):
    RECEIPTS.mkdir(parents=True,exist_ok=True); cdir=RECEIPTS/"chart_data";cdir.mkdir(parents=True,exist_ok=True)
    command_prefix="$env:PYTHONPATH='D:\\euro_football_pipeline_v34_h2h;D:\\euro_football_pipeline_v34_h2h\\code'; python -B -u"
    stage1=[f"{command_prefix} research/experiments/EXP-V4-V34-H2H/{name}" for name in ("s0_build_unified_cache.py","s1_p0_core_h2h.py","s2_p1_mechanisms.py","s3_plot_charts.py","s4_gap_closure_and_verify.py")]
    stage2=[f"{command_prefix} research/experiments/EXP-V4-V34-H2H/{name}" for name in ("s5_phase2_audit_and_early_decay.py","s6_phase2_cross_market_and_charts.py")]
    run={"script":"research/experiments/EXP-V4-V34-H2H/s6_phase2_cross_market_and_charts.py","command":stage2[-1],"phase1_commands":stage1,"phase2_commands":stage2,"seed":SEED,"scope":"Dev 31 windows; 2023-24 through 2025-26 only","new_prediction_model_training":0,"causal_calibration":budgets,"anchor_definitions":{"early":"P19 g0.70 Cap5+q25 strict batch; n=1841, unit=353.0, water=139.96","live_t20":"P19 g0.60 Cap5+q25 strict wave; n=1848, unit=328.0, water=103.87","water_filter":"hk_odds","settlement":"products.settlement.settlement_pnl"},"window_mapping":"V4 caches lack window_idx; season + decision_at YYYY-MM sorted chronologically (31 windows).","phase1_summary":"artifacts/m3_v34_h2h/p0/p0_summary.json and p1/p1_summary.json"}
    (RECEIPTS/"run_params.json").write_text(json.dumps(run,ensure_ascii=False,indent=2),encoding="utf-8")
    files=[]
    targets=list(CACHE.glob("*.parquet"))+[V34_E,V34_L]+list((ART/"charts").glob("*.png"))+charts
    for p in targets:
        if not p.exists():continue
        rec={"path":str(p.resolve()),"bytes":p.stat().st_size,"sha256":sha256(p)}
        if p.suffix==".parquet":rec["rows"]=len(pd.read_parquet(p,columns=["match_id"]))
        elif p.suffix==".csv":rec["rows"]=sum(1 for _ in p.open("r",encoding="utf-8-sig"))-1
        files.append(rec)
    (RECEIPTS/"asset_sha256_manifest.json").write_text(json.dumps(files,ensure_ascii=False,indent=2),encoding="utf-8")
    (RECEIPTS/"summary_metrics_phase1_phase2.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,default=lambda o:None),encoding="utf-8")
    extra_p2=[OUT/n for n in ("a1_feature_parity_check.csv","a2_g076_counterfactual_2x2x2.csv","a3_factorial_seasonal_and_fwer.csv","a4_early_controlled_controls.csv","a4_early_seasonal_decay_decomp.csv","b1_cross_market_deep_diag.csv","b1_cross_market_seasonal_stability.csv","b2_causal_calib_diagnostics.csv","b2_causal_calib_seasonal.csv")]
    extra_p1=[ART/"p0/h01_v34_view_decomposition.csv",ART/"p0/h02_fair_factorial_2x2.csv",ART/"p0/h11_five_dim_scorecard_clean.csv",ART/"p1/h05_cross_market_calibration.csv",ART/"p1/h06_water_buckets.csv",ART/"p1/h12_season_window_consistency.csv"]
    for p in extra_p2+extra_p1:
        if not p.exists(): continue
        q=cdir/p.name
        if p.stat().st_size<50_000:shutil.copy2(p,q)
        else:
            z=pd.read_csv(p,encoding="utf-8-sig");z.head(150).to_csv(q,index=False,encoding="utf-8-sig")


def main() -> None:
    set_below_normal();OUT.mkdir(parents=True,exist_ok=True);CHARTS.mkdir(parents=True,exist_ok=True)
    t0=time.perf_counter();print("[0/6] 读取 5 份冻结缓存",flush=True);data=load_data();print(f"[1/6] 读取完成 {time.perf_counter()-t0:.1f}s",flush=True)
    # 实水实现逐行等价校验。
    for key,d in data.items():
        calc=np.where(d.unit.to_numpy(float)>0,d.unit.to_numpy(float)*d.hk_odds.to_numpy(float),d.unit.to_numpy(float))
        if not np.allclose(d.pnl.to_numpy(float),calc,atol=0,rtol=0):raise AssertionError(f"实水实现不一致：{key}")
    detail,stability,b1summary=b1(data)
    detail.to_csv(OUT/"b1_cross_market_deep_diag.csv",index=False,encoding="utf-8-sig");stability.to_csv(OUT/"b1_cross_market_seasonal_stability.csv",index=False,encoding="utf-8-sig")
    (OUT/"b1_cross_market_summary.json").write_text(json.dumps(b1summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"[2/6] B1 完成 rows={len(detail):,}/{len(stability):,}",flush=True)
    calib_frames=[];season_frames=[];budgets=[]
    for i,key in enumerate(("v4_early","v4_live_t20"),1):
        a,s,b=calibration_track(data[key],key);calib_frames.append(a);season_frames.append(s);budgets.append(b);print(f"[B2 {i}/2] {key} 完成；fits={sum(x['fits'] for x in b['arms'].values())}",flush=True)
    calib=pd.concat(calib_frames,ignore_index=True);seasonal=pd.concat(season_frames,ignore_index=True)
    calib.to_csv(OUT/"b2_causal_calib_diagnostics.csv",index=False,encoding="utf-8-sig");seasonal.to_csv(OUT/"b2_causal_calib_seasonal.csv",index=False,encoding="utf-8-sig")
    (OUT/"b2_causal_calib_budget.json").write_text(json.dumps({"tracks":budgets,"total_fits":sum(a["fits"] for b in budgets for a in b["arms"].values()),"prediction_model_fits":0,"fit_protocol":"window w uses only window_idx < w; window 0 raw; temperature fits minimize legal 5-state NLL; market EV shrinkage ridge slope to 1"},ensure_ascii=False,indent=2),encoding="utf-8")
    del calib_frames,season_frames
    gc.collect()
    print("[3/6] B2 CSV 与拟合预算落盘",flush=True)
    e_season,e_market,decomp=early_decomp(data);e_season.to_csv(OUT/"early_seasonal_summary.csv",index=False,encoding="utf-8-sig");e_market.to_csv(OUT/"early_seasonal_market_contribution.csv",index=False,encoding="utf-8-sig")
    chart_decay(e_season,e_market);chart_reliability(data,detail);chart_calib(calib);chart_scatter(data);cf_chart=chart_g076_cf()
    charts=[CHARTS/n for n in ("11_early_seasonal_decay_decomp.png","12_cross_market_seasonal_reliability.png","13_cross_market_causal_calib_compare.png","14_market_ev_scatter_and_tail_ci.png")]
    if cf_chart is not None: charts.append(cf_chart)
    for p in charts:
        if not p.exists() or p.stat().st_size<50_000:raise AssertionError(f"图表缺失或体积异常：{p}")
    print("[4/6] 4 张 300 DPI 图生成",flush=True)
    # 三个策略锚点使用权威 s2 selector 独立复算；g0.76 同时记录本脚本所用选法。
    from importlib.util import spec_from_file_location,module_from_spec
    spec=spec_from_file_location("h2h_s2",ROOT/"research/experiments/EXP-V4-V34-H2H/s2_p1_mechanisms.py");mod=module_from_spec(spec);spec.loader.exec_module(mod)
    ep,_=mod.causal_select(data["v4_early"],"ev_unit",.70,cap=5,causal_live=False)
    lp,_=mod.causal_select(data["v4_live_t20"],"ev_unit",.60,cap=5,causal_live=True)
    if (len(ep),round(float(ep.unit.sum()),1))!=(1841,353.0) or not np.isclose(ep.pnl.sum(),139.96,atol=.02):raise AssertionError("Early P19 g0.70 锚点失败")
    if (len(lp),round(float(lp.unit.sum()),1))!=(1848,328.0) or not np.isclose(lp.pnl.sum(),103.87,atol=.02):raise AssertionError("Live T-20 P19 g0.60 锚点失败")
    if "g076_counterfactual" in decomp: print(f"g0.76 counterfactual={decomp['g076_counterfactual']}",flush=True)
    summary={"scope":"V34-H2H Phase 2B; Dev 31 windows only; no 2026-27","prediction_model_fits":0,"anchors":{"early":{"n":len(ep),"unit":float(ep.unit.sum()),"water":float(ep.pnl.sum()),"status":"PASS"},"live_t20":{"n":len(lp),"unit":float(lp.unit.sum()),"water":float(lp.pnl.sum()),"status":"PASS"}},"b1":b1summary,"b2":{"budgets":budgets,"headline":calib.loc[calib.season.eq("all")].to_dict("records")},"early_decomposition":decomp,"chart_files":[str(p.relative_to(ROOT)) for p in charts],"elapsed_seconds":time.perf_counter()-t0}
    # Phase 1 summaries are folded into the receipt without editing existing artifacts.
    for name,path in (("phase1_p0",ART/"p0/p0_summary.json"),("phase1_p1",ART/"p1/p1_summary.json")):
        if path.exists():summary[name]=json.loads(path.read_text(encoding="utf-8-sig"))
    write_receipts(data,summary,budgets,charts)
    (OUT/"b1_cross_market_summary.json").write_text(json.dumps(b1summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"[5/6] 锚点 PASS；回执总量 {sum(p.stat().st_size for p in RECEIPTS.rglob('*') if p.is_file()):,} bytes",flush=True)
    print(f"[6/6] 完成，总耗时 {time.perf_counter()-t0:.1f}s；{OUT}",flush=True)


if __name__=="__main__":main()
