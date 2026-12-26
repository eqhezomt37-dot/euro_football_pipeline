"""Live 六窗 P4–P5 评价与 P10 科研图表；只读 P3 OOF/回执，不触发训练。"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from products.settlement import settlement_pnl, five_state_geometry

ROOT = Path(__file__).resolve().parents[3]
LIVE = Path(r"D:\euro_football_pipeline\artifacts\m4_pred_arch\p3_runs\big5_live")
CHARTS = Path(r"D:\euro_football_pipeline\artifacts\m4_pred_arch\charts_live")
RECEIPT = ROOT / "research/experiments/EXP-V4-PRED-ARCH/receipts/live_p4_p5_summary.json"
CSV_DIR = ROOT / "research/experiments/EXP-V4-PRED-ARCH/receipts/live_chart_data"
WINDOWS = ("2023-24_2023-09", "2023-24_2023-11", "2024-25_2025-02", "2024-25_2025-03", "2025-26_2025-10", "2025-26_2025-11")
ARMS = ("A", "N", "D", "C", "S_replace", "S_blend50", "L", "A+L_eq", "N+L_eq", "DC")
COLORS = {"A": "#1F77B4", "N": "#9467BD", "D": "#7570B3", "C": "#B07AA1", "DC": "#2CA02C", "L": "#1B9E77", "A+L_eq": "#2CA02C", "N+L_eq": "#1B9E77", "S_replace": "#9467BD", "S_blend50": "#7570B3", "V3.4 J1-proxy ref, not strict T-20": "#7F7F7F"}
P5 = ("N vs A", "D vs N", "C vs N", "DC vs N", "DC vs D", "DC vs C", "DC_interaction", "S_replace vs A", "S_blend50 vs A", "L vs N", "A+L_eq vs A", "N+L_eq vs N", "N+L_eq vs A", "A+L_eq vs N")
np.random.seed(42)
plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False, "figure.dpi": 120})


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def safe(v):
    if isinstance(v, dict): return {str(k): safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [safe(x) for x in v]
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating, float)): return float(v) if np.isfinite(v) else None
    if isinstance(v, (np.bool_,)): return bool(v)
    return v


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(safe(obj), ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def ic(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    return float(spearmanr(x[ok], y[ok]).statistic) if ok.sum() > 2 and np.nanstd(x[ok]) and np.nanstd(y[ok]) else None


def logloss_binary(p, y):
    p = np.clip(np.asarray(p, float), 1e-15, 1-1e-15); y = np.asarray(y, int)
    return float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p)))


def ece(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, int); edges = np.linspace(0, 1, bins+1); out = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & ((p < edges[i+1]) if i < bins-1 else (p <= edges[i+1]))
        if m.any(): out += m.mean()*abs(p[m].mean()-y[m].mean())
    return float(out)


def daily_path(frame):
    if frame.empty: return {"n": 0, "unit_total": 0.0, "water_total": 0.0, "maxdd_w": 0.0, "p95_daily_loss": 0.0, "p99_daily_loss": 0.0, "longest_losing_streak": 0}
    x = frame.copy(); x["day"] = pd.to_datetime(x.kickoff_utc, utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).sub(pd.Timedelta(hours=12)).dt.date
    x = x.sort_values(["kickoff_utc", "match_id", "market", "side", "line"], kind="mergesort")
    daily = x.groupby("day", sort=True).agg(unit=("unit", "sum"), water=("water", "sum"))
    cum = daily.water.cumsum(); dd = cum-cum.cummax(); losses = (-daily.water).clip(lower=0)
    streak = best = 0
    for v in x.unit.to_numpy():
        streak = streak+1 if v < 0 else 0; best=max(best, streak)
    return {"n": int(len(x)), "unit_total": float(x.unit.sum()), "unit_per_pick": float(x.unit.mean()), "water_total": float(x.water.sum()), "water_per_pick": float(x.water.mean()), "maxdd_w": float(-dd.min()), "p95_daily_loss": float(losses.quantile(.95)), "p99_daily_loss": float(losses.quantile(.99)), "longest_losing_streak": int(best), "nonloss_rate": float((x.unit >= 0).mean()), "hit_rate": float((x.unit > 0).mean()), "market_exposure": x.market.value_counts(normalize=True).to_dict(), "league_exposure": x.league.value_counts(normalize=True).to_dict()}


def top_picks(frame, pct=0.25, water_gate=False, natural=False):
    x = frame.copy()
    # 自然单量严格先对各臂逐行应用冻结门槛，再做同场去重和销售日 cap。
    if natural: x = x[(x["ev_unit"] >= .04) & (x["hk_odds"] >= .76)].copy()
    if water_gate: x = x[x.hk_odds >= .76]
    x = x.sort_values(["match_id", "ev_unit", "market", "side", "line"], ascending=[True, False, True, True, True], kind="mergesort").drop_duplicates("match_id")
    if natural:
        x["sale_day"] = pd.to_datetime(x.kickoff_utc, utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).sub(pd.Timedelta(hours=12)).dt.date
        x = x.sort_values(["sale_day", "ev_unit", "match_id", "market", "side", "line"], ascending=[True, False, True, True, True, True], kind="mergesort").groupby("sale_day", sort=True).head(5)
    else:
        n = int(math.ceil(frame.match_id.nunique()*pct)); x=x.sort_values(["ev_unit", "match_id", "market", "side", "line"], ascending=[False, True, True, True, True], kind="mergesort").head(n)
    return x.sort_values(["kickoff_utc", "match_id", "market", "side", "line"], kind="mergesort").copy()


def metrics(frame):
    probs=frame[["p_loss","p_half_loss","p_push","p_half_win","p_win"]].to_numpy(float); y=frame.unit.to_numpy(float)
    # 五态按实际结算 unit 顺序编码；几何 bitmask 检验不可能态质量。
    state=np.array([-1.,-.5,0.,.5,1.]); yi=np.argmin(np.abs(y[:,None]-state[None,:]),axis=1)
    loss5=float(-np.log(np.clip(probs[np.arange(len(y)),yi],1e-15,1)).mean())
    cdf=np.cumsum(probs,axis=1)[:,:4]; cy=np.cumsum(np.eye(5)[yi],axis=1)[:,:4]
    rps=float(np.mean(np.sum((cdf-cy)**2,axis=1))/4.0)
    _,_,mask=five_state_geometry(frame[["kind","side","line","is_star"]].copy())
    legal=np.column_stack([((mask >> i)&1).astype(bool) for i in range(5)])
    illegal=float(np.max(np.sum(np.where(legal,0,probs),axis=1))) if len(frame) else 0.0
    return {"five_state_logloss":loss5,"five_state_rps":rps,"prob_unb_logloss":logloss_binary(frame.prob_unb,frame.y_unb),"prob_unb_brier":float(np.mean((frame.prob_unb-frame.y_unb)**2)),"prob_unb_ece_10":ece(frame.prob_unb,frame.y_unb),"max_illegal_mass":illegal,"max_sum_err":float(np.max(np.abs(probs.sum(axis=1)-1))),"ic_ev_unit":ic(frame.ev_unit.to_numpy(float),frame.unit.to_numpy(float)),"ic_unb":ic(frame.prob_unb.to_numpy(float),frame.y_unb.to_numpy(float))}


def holm(p):
    p=np.asarray(p,float); order=np.argsort(p); out=np.empty(len(p)); running=0
    for rank,ix in enumerate(order): running=max(running,(len(p)-rank)*p[ix]); out[ix]=min(1.,running)
    return out


def bh(p):
    p=np.asarray(p,float); order=np.argsort(p); out=np.empty(len(p)); running=1.
    for rank in range(len(p)-1,-1,-1): ix=order[rank]; running=min(running,p[ix]*len(p)/(rank+1)); out[ix]=running
    return out


def row_score_table(frame):
    probs=frame[["p_loss","p_half_loss","p_push","p_half_win","p_win"]].to_numpy(float)
    states=np.array([-1.,-.5,0.,.5,1.]); yi=np.argmin(np.abs(frame.unit.to_numpy(float)[:,None]-states[None,:]),axis=1)
    ll=-np.log(np.clip(probs[np.arange(len(frame)),yi],1e-15,1))
    cdf=np.cumsum(probs,axis=1)[:,:4]; cy=np.cumsum(np.eye(5)[yi],axis=1)[:,:4]
    rps=np.sum((cdf-cy)**2,axis=1)/4.0
    brier=(frame.prob_unb.to_numpy(float)-frame.y_unb.to_numpy(float))**2
    day=pd.to_datetime(frame.kickoff_utc,utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).sub(pd.Timedelta(hours=12)).dt.date
    return pd.DataFrame({"match_id":frame.match_id.to_numpy(np.int64),"market":frame.market.to_numpy(),"side":frame.side.to_numpy(),"line":frame.line.to_numpy(float),"day":day.to_numpy(),"ll":ll,"rps":rps,"brier":brier})


def block_ci(day_values, weights, seed=42, B=2000):
    """按窗口内连续七个日历日重采样，指标按日样本量加权。"""
    d=day_values.copy(); d["weight"]=np.asarray(weights,float)
    d=d.sort_values(["window","day"]).reset_index(drop=True); blocks=[]
    for _,g in d.groupby("window",sort=False):
        dates=pd.to_datetime(g.day.astype(str)); pos={date.date():ix for ix,date in enumerate(dates)}
        offset=int(g.index.min())
        for i,date in enumerate(dates):
            ids=[pos.get((date+pd.Timedelta(days=k)).date()) for k in range(7)]
            ids=[offset+x for x in ids if x is not None]
            if ids: blocks.append(np.asarray(ids,dtype=np.int64))
    if not blocks: return {"ci95_low":None,"ci95_high":None,"p_two_sided":None}
    values=d.value.to_numpy(float); weight=d.weight.to_numpy(float)
    observed=float(np.average(values,weights=weight)) if weight.sum()>0 else 0.0
    rng=np.random.default_rng(seed); boots=np.empty(B)
    block_count=max(1,int(math.ceil(len(d)/7)))
    for i in range(B):
        ix=np.concatenate([blocks[int(rng.integers(len(blocks)))] for _ in range(block_count)])
        boots[i]=float(np.average(values[ix],weights=weight[ix])) if weight[ix].sum()>0 else 0.0
    lo,hi=np.quantile(boots,[.025,.975]); null=boots-boots.mean()
    p=min(1.,2*min((1+(null<=-abs(observed)).sum())/(B+1),(1+(null>=abs(observed)).sum())/(B+1)))
    return {"ci95_low":float(lo),"ci95_high":float(hi),"p_two_sided":float(p)}


def main():
    start=time.perf_counter(); print("[0/6] 验证 36 fits 与六窗 OOF",flush=True)
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    ledger=read_json(LIVE/"fit_ledger.json")
    if ledger.get("total_new_fits") != 36: raise RuntimeError(f"expected 36 fits, got {ledger.get('total_new_fits')}")
    pieces={}; receipts={}; pert=[]; pert_unavailable=[]; miss=[]; nrows=0
    for wi,w in enumerate(WINDOWS,1):
        pieces[w]={}; folder=LIVE/w
        for arm in ARMS:
            f=folder/f"{arm}.parquet"
            if not f.is_file(): raise FileNotFoundError(f)
            d=pd.read_parquet(f); d["match_id"]=pd.to_numeric(d.match_id,errors="raise").to_numpy(dtype=np.int64)
            d["water"]=settlement_pnl(d.unit.to_numpy(float),d.hk_odds.to_numpy(float))
            d["arm"]=arm; pieces[w][arm]=d; nrows+=len(d)
            receipts[(w,arm)]=read_json(folder/f"{arm}.receipt.json")
        for f in folder.glob("perturb_*.json"):
            if f.name=="perturb_A_5seed_ref.json":
                if w==WINDOWS[0]: pert.extend([{**r,"arm":"A","reused_5seed_ref":True} for r in read_json(f).get("records",[])])
            else:
                arm=f.stem.removeprefix("perturb_")
                perturb_doc=read_json(f); records=perturb_doc.get("records",[])
                if not records: pert_unavailable.append({"window":w,"arm":arm,"status":perturb_doc.get("status","no records")})
                pert.extend([{**r,**(r.get("metrics") or {}),"arm":arm,"reused_5seed_ref":False} for r in records])
        mf=folder/"missing_sensitivity.json"
        if mf.exists(): miss.append({"window":w,"data":read_json(mf)})
        print(f"[{wi}/6] {w} OOF 已加载 | rows={sum(len(x) for x in pieces[w].values())}",flush=True)
    combined={a:pd.concat([pieces[w][a] for w in WINDOWS],ignore_index=True) for a in ARMS}
    for a,d in combined.items(): d["water"]=settlement_pnl(d.unit.to_numpy(float),d.hk_odds.to_numpy(float))
    v34_path=ROOT/"artifacts/m3_v34_h2h/cache/v34_live_j1_full_oof.parquet"
    v34=None
    if v34_path.is_file():
        raw=pd.read_parquet(v34_path)
        if {"match_id","window_id","unit","water","v34_score_zpen","mcat","season","hk_odds","kickoff_utc","market_key","side_tag","line"}.issubset(raw.columns):
            raw["match_id"]=pd.to_numeric(raw.match_id,errors="raise").to_numpy(dtype=np.int64)
            v34=raw[raw.window_id.isin(WINDOWS)].copy()
            v34=v34.drop(columns=["market"]).rename(columns={"market_key":"market","side_tag":"side","v34_score_zpen":"ev_unit"})
            v34_before_alignment=len(v34)
            v34=v34.merge(combined["A"][["match_id","market","side","line"]].drop_duplicates(),on=["match_id","market","side","line"],how="inner")
            v34["prob_unb"]=np.nan; v34["y_unb"]=(v34.unit>=0).astype(int)
            v34["water"]=pd.to_numeric(v34.water,errors="coerce")
    else: v34_path=None
    print(f"[2/6] 样本拼接完成 | {nrows} rows | {time.perf_counter()-start:.1f}s",flush=True)
    summary={"protocol":{"windows":list(WINDOWS),"seasons":["2023-24","2024-25","2025-26"],"arms":list(ARMS),"n_rows_per_arm":{a:int(len(d)) for a,d in combined.items()},"non_contiguous_six_windows":True,"no_old_q25":True,"no_future_window_initialization":True,"not_continuous_31_window_history":True,"no_armwise_parameter_search":True,"perturb_windows_covered":"5/6 (3/3 seasons)","perturb_missing_first_window":"2023-24_2023-09 has only reused A 5-seed reference; no refits performed","selection_policy":"common equal Top-K, fixed ev_unit >= 0.04 and hk_odds >= 0.76; no 31-window q25 history pool"},"L1":{},"L2":{},"L3":{},"L4_L5":{},"L6":{},"P5":{},"candidate_recommendations":[],"v34_reference":{"status":"loaded" if v34 is not None else "missing_or_schema_mismatch","label":"V3.4 (J1-proxy ref, not strict T-20)","source":str(v34_path) if v34_path else None,"rows_before_same_opportunity_alignment":v34_before_alignment if v34 is not None else None}}
    # L1/L2 full pool and equal-budget frontiers.
    chart_rows=[]; frontier=[]; top_by={}; quality=[]
    for arm,df in combined.items():
        met=metrics(df); bymarket={}
        for m in ("goal","corner","card"):
            z=df[df.mcat.eq(m)]; tail=z.sort_values("ev_unit",ascending=False).head(max(1,math.ceil(len(z)*.05)))
            bymarket[m]={"n":len(z),"ic_full":ic(z.ev_unit.to_numpy(float),z.unit.to_numpy(float)),"ic_top5_internal":ic(tail.ev_unit.to_numpy(float),tail.unit.to_numpy(float))}
        domain={}
        for key,mask in {"goal_half":df.mcat.eq("goal")&df.is_half.astype(bool),"corner_derived":df.mcat.eq("corner")&df.is_star.astype(bool),"card_all":df.mcat.eq("card")}.items():
            z=df[mask]; domain[key]={"n":len(z),"ic":ic(z.ev_unit.to_numpy(float),z.unit.to_numpy(float))}
        tail=df.nlargest(max(1,math.ceil(len(df)*.05)),"ev_unit")
        met.update({"top5_internal_ic_ev_unit":ic(tail.ev_unit.to_numpy(float),tail.unit.to_numpy(float)),"by_market":bymarket,"subdomains":domain})
        summary["L1"][arm]={k:v for k,v in met.items() if k not in ("ic_ev_unit","ic_unb","by_market","subdomains","top5_internal_ic_ev_unit")}
        summary["L2"][arm]={"ic_ev_unit":met["ic_ev_unit"],"ic_unb":met["ic_unb"],"top5_internal_ic_ev_unit":met["top5_internal_ic_ev_unit"],"by_market":bymarket,"subdomains":domain}
        quality.append({"arm":arm,"logloss":met["five_state_logloss"],"ic":met["ic_ev_unit"]})
        one=top_picks(df,1.0); summary["L2"].setdefault("all_match_best",{})[arm]=daily_path(one)
        top_by[arm]={}; rows=[]
        for pct in (.05,.10,.15,.20,.25,.30,.40,.50):
            chosen=top_picks(df,pct); stat=daily_path(chosen); stat.update({"arm":arm,"top_pct":pct}); rows.append(stat); frontier.append(stat); top_by[arm][pct]=chosen
        top_by[arm][.25]=top_by[arm][.25]
        summary["L2"].setdefault("frontier",{})[arm]=rows
        summary["L2"].setdefault("cross_market_calibration",{})[arm]={m:{"full_ev_mean":float(z.ev_unit.mean()) if len(z) else None,"full_unit_mean":float(z.unit.mean()) if len(z) else None,"top5_ev_mean":float(z.nlargest(max(1,math.ceil(len(z)*.05)),"ev_unit").ev_unit.mean()) if len(z) else None,"top5_unit_mean":float(z.nlargest(max(1,math.ceil(len(z)*.05)),"ev_unit").unit.mean()) if len(z) else None} for m,z in df.groupby("mcat")}
        for pct,chosen in top_by[arm].items():
            chart_rows.extend(chosen.assign(arm=arm,top_pct=pct).to_dict("records"))
    pd.DataFrame(frontier).to_csv(CSV_DIR/"quality_quantity_frontier.csv",index=False,encoding="utf-8-sig")
    print("[3/6] L1/L2 概率、排序、Top-K 与前沿已计算",flush=True)
    # L3 seasons, residual correlation, perturbation/missing, L4/L5 decision styles.
    season_rows=[]
    for arm,df in combined.items():
        summary["L3"].setdefault("season_metrics",{})[arm]={}
        for season,z in df.groupby("season"):
            mm=metrics(z); pick=top_picks(z,.25); pp=daily_path(pick)
            summary["L3"]["season_metrics"][arm][str(season)]={"n":len(z),"logloss":mm["five_state_logloss"],"rps":mm["five_state_rps"],"ic":mm["ic_ev_unit"],"top25_unit_per_pick":pp.get("unit_per_pick"),"top25_water_per_pick":pp.get("water_per_pick")}
            season_rows.append({"arm":arm,"season":str(season),"ic":mm["ic_ev_unit"],"top25_unit":pp.get("unit_per_pick")})
        summary["L3"].setdefault("worst_season",{})[arm]=min(summary["L3"]["season_metrics"][arm].items(),key=lambda kv:kv[1]["top25_unit_per_pick"] if kv[1]["top25_unit_per_pick"] is not None else float("inf"))[0]
        for mode in ("bare","water_gate","natural"):
            picks=top_picks(df,.25,water_gate=mode=="water_gate",natural=mode=="natural")
            result=daily_path(picks)
            if mode=="natural":
                eligible=df[(df.ev_unit>=.04)&(df.hk_odds>=.76)].copy()
                eligible["sale_day"]=pd.to_datetime(eligible.kickoff_utc,utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).sub(pd.Timedelta(hours=12)).dt.date
                result.update({"eligible_rows_before_same_match_and_daily_cap":int(len(eligible)),"eligible_matches":int(eligible.match_id.nunique()),"eligible_sale_days":int(eligible.sale_day.nunique()),"daily_cap":5,"cap_saturated_days":int((eligible.groupby("sale_day").match_id.nunique()>=5).sum())})
            summary["L4_L5"].setdefault(mode,{})[arm]=result
    if v34 is not None:
        for season,z in v34.groupby("season"):
            if z.window_id.isin(WINDOWS).any(): season_rows.append({"arm":"V3.4 (J1-proxy ref, not strict T-20)","season":str(season),"ic":ic(z.ev_unit.to_numpy(float),z.unit.to_numpy(float)),"top25_unit":daily_path(top_picks(z,.25)).get("unit_per_pick")})
    pd.DataFrame(season_rows).to_csv(CSV_DIR/"season_metrics.csv",index=False,encoding="utf-8-sig")
    keys=["match_id","market","side","line"]
    pred_ev=pd.concat([combined[a].set_index(keys).ev_unit.rename(a) for a in ARMS],axis=1,join="inner")
    pred_unb=pd.concat([combined[a].set_index(keys).prob_unb.rename(a) for a in ARMS],axis=1,join="inner")
    residual=pd.concat([(combined[a].set_index(keys).ev_unit-combined[a].set_index(keys).unit).rename(a) for a in ARMS],axis=1,join="inner")
    residual_unb=pd.concat([(combined[a].set_index(keys).prob_unb-combined[a].set_index(keys).y_unb).rename(a) for a in ARMS],axis=1,join="inner")
    summary["L3"]["residual_ev_corr"]=residual.corr().to_dict()
    summary["L3"]["residual_ev_corr_note"]="Residual correlation is strongly influenced by shared realized unit labels and their high variance; use prediction-only matrices for complementarity."
    summary["L3"]["residual_unb_corr"]=residual_unb.corr().to_dict()
    summary["L3"]["pred_ev_corr"]=pred_ev.corr(method="pearson").to_dict()
    summary["L3"]["pred_prob_unb_corr"]=pred_unb.corr(method="pearson").to_dict()
    summary["L3"]["pred_ev_rank_corr"]=pred_ev.corr(method="spearman").to_dict()
    dif=[]
    for w in WINDOWS:
        L,N=pieces[w]["L"],pieces[w]["N"]
        join=L[["match_id","market","side","line","ev_unit"]].merge(N[["match_id","market","side","line","ev_unit"]],on=["match_id","market","side","line"],suffixes=("_L","_N"))
        join["gap"]=abs(join.ev_unit_L-join.ev_unit_N); join["q"]=pd.qcut(join.gap.rank(method="first"),4,labels=False)
        truth=L[["match_id","market","side","line","unit","y_unb"]]; join=join.merge(truth,on=["match_id","market","side","line"])
        dif.extend(join.groupby("q").agg(n=("unit","size"),unit=("unit","mean"),nonloss=("y_unb","mean"),gap=("gap","mean")).reset_index().assign(window=w).to_dict("records"))
    summary["L3"]["L_vs_N_disagreement"]=dif
    join=pred_ev[["L","N"]].reset_index().merge(combined["L"][keys+["unit","y_unb"]],on=keys,how="inner")
    join["gap"]=abs(join.L-join.N); join["q"]=pd.qcut(join.gap.rank(method="first"),4,labels=False)
    direction=[]
    for label,mask in (("same_direction",np.sign(join.L)==np.sign(join.N)),("opposite_direction",np.sign(join.L)!=np.sign(join.N))):
        z=join[mask]; direction.append({"group":label,"n":len(z),"unit_mean":float(z.unit.mean()) if len(z) else None,"nonloss_rate":float(z.y_unb.mean()) if len(z) else None})
    summary["L3"]["L_N_direction_split"]=direction
    summary["L3"]["perturbation"]={"covered_windows":"5/6 (3/3 seasons)","record_count":len(pert),"A_5seed_reused_reference":True,"unavailable_files":pert_unavailable}
    # 紧凑扰动折线源：分别按 arm × |delta| 和 arm × mode 汇总，不把原始记录塞入 JSON。
    pframe=pd.DataFrame(pert); pframe["abs_delta"]=pframe.delta.abs()
    pcurve=pframe.groupby(["arm","abs_delta"],as_index=False).agg(prob_mad=("prob_mad","mean"),ev_unit_drift=("ev_unit_drift","mean"),spearman=("spearman","mean"),candidate_jaccard=("candidate_jaccard","mean"),top25_overlap=("top25_overlap","mean"),selection_flip_rate=("selection_flip_rate","mean"),n=("prob_mad","size"))
    pmode=pframe.groupby(["arm","mode"],as_index=False).agg(prob_mad=("prob_mad","mean"),ev_unit_drift=("ev_unit_drift","mean"),spearman=("spearman","mean"),candidate_jaccard=("candidate_jaccard","mean"),top25_overlap=("top25_overlap","mean"),selection_flip_rate=("selection_flip_rate","mean"),n=("prob_mad","size")); pcurve["level"]="abs_delta"; pmode["level"]="mode"; pd.concat([pcurve,pmode],ignore_index=True).to_csv(CSV_DIR/"perturb_curves.csv",index=False,encoding="utf-8-sig")
    missing_rows=[]
    for item in miss:
        for arm,val in item["data"].items():
            if isinstance(val,dict) and "prob_mad" in val: missing_rows.append({"window":item["window"],"arm":arm,**val})
    missing_df=pd.DataFrame(missing_rows); missing_df.to_csv(CSV_DIR/"missing_sensitivity.csv",index=False,encoding="utf-8-sig")
    summary["L3"]["missing_sensitivity"]={"covered_windows":len(miss),"windows":"5/6 representative windows; 3/3 seasons; 2023-24_2023-09 skipped to honor no-refit cap","by_arm":missing_df.groupby("arm")[ [c for c in ("prob_mad","ev_unit_drift","spearman") if c in missing_df] ].mean().to_dict() if len(missing_df) else {}}
    # V3.4 仅以已缓存 J1 OOF 做灰色机会参照，概率评分列不存在时明确不计算。
    v34_rows=[]
    if v34 is not None:
        for w in WINDOWS:
            z=v34[v34.window_id.eq(w)].copy()
            if z.empty: continue
            pick=top_picks(z,.25); v34_rows.append({"window":w,"n":len(z),"nonloss_rate":float((pick.unit>=0).mean()) if len(pick) else None,"top25_unit_per_pick":float(pick.unit.mean()) if len(pick) else None,"top25_water_per_pick":float(pick.water.mean()) if len(pick) else None})
        v34_top=pd.concat([top_picks(v34[v34.window_id.eq(w)].copy(),.25) for w in WINDOWS if not v34[v34.window_id.eq(w)].empty],ignore_index=True)
        v34_scope=v34[v34.window_id.isin(WINDOWS)]
        summary["v34_reference"].update({"n_rows":len(v34_scope),"metrics":"comparable ranking, unit and water only; no five-state probability columns","bare_top25":daily_path(v34_top),"per_window":v34_rows,"market_ic":{str(m):ic(z.ev_unit.to_numpy(float),z.unit.to_numpy(float)) for m,z in v34_scope.groupby("mcat")},"season_metrics":{str(s):{"n":len(z),"nonloss_rate":float((z.unit>=0).mean()),"unit_mean":float(z.unit.mean()),"water_mean":float(z.water.mean())} for s,z in v34_scope.groupby("season")}})
    else: summary["v34_reference"]["note"]="V3.4 cache missing or required keys differ; no proxy values generated."
    # Long-form daily curves keep repeated date-level values out of the JSON receipt.
    daily_rows=[]
    for arm,df in combined.items():
        x=df.copy(); x["sale_day"]=pd.to_datetime(x.kickoff_utc,utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).sub(pd.Timedelta(hours=12)).dt.date
        daily_rows.extend(x.groupby(["window_id","sale_day"],as_index=False).agg(unit=("unit","sum"),water=("water","sum"),n=("unit","size")).assign(arm=arm).to_dict("records"))
    if v34 is not None:
        x=v34.copy(); x["sale_day"]=pd.to_datetime(x.kickoff_utc,utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).sub(pd.Timedelta(hours=12)).dt.date
        daily_rows.extend(x.groupby(["window_id","sale_day"],as_index=False).agg(unit=("unit","sum"),water=("water","sum"),n=("unit","size")).assign(arm="V3.4 (J1-proxy ref, not strict T-20)").to_dict("records"))
    pd.DataFrame(daily_rows).to_csv(CSV_DIR/"daily_curves.csv",index=False,encoding="utf-8-sig")
    # P5：五项指标分别按同场/同日配对，七日连续日历块重采样。
    comparisons=[]
    pairs={"N vs A":("N","A"),"D vs N":("D","N"),"C vs N":("C","N"),"DC vs N":("DC","N"),"DC vs D":("DC","D"),"DC vs C":("DC","C"),"S_replace vs A":("S_replace","A"),"S_blend50 vs A":("S_blend50","A"),"L vs N":("L","N"),"A+L_eq vs A":("A+L_eq","A"),"N+L_eq vs N":("N+L_eq","N"),"N+L_eq vs A":("N+L_eq","A"),"A+L_eq vs N":("A+L_eq","N")}
    metric_keys=("five_state_logloss","five_state_rps","prob_unb_brier","bare_top25_water_per_pick","gate76_top25_water_per_pick")
    score_cache={(w,a):row_score_table(pieces[w][a]) for w in WINDOWS for a in ARMS}
    for ci,name in enumerate(P5):
        triple=("DC","D","C","N") if name=="DC_interaction" else None
        aa,bb=(None,None) if triple else pairs[name]
        per_metric={}
        for metric in metric_keys:
            daily=[]; row_values=[]; by_window={}
            for w in WINDOWS:
                if metric in metric_keys[:3]:
                    key=["match_id","market","side","line"]
                    tabs={a:score_cache[(w,a)] for a in (ARMS if triple else (aa,bb))}
                    cols={"five_state_logloss":"ll","five_state_rps":"rps","prob_unb_brier":"brier"}
                    if triple:
                        # rename through independent tables to keep each arm's score/day explicit.
                        pieces_by_arm=[]
                        for arm in triple:
                            t=tabs[arm][key+[cols[metric],"day"]].rename(columns={cols[metric]:arm,"day":arm+"_day"}); pieces_by_arm.append(t)
                        joined=pieces_by_arm[0]
                        for t in pieces_by_arm[1:]: joined=joined.merge(t,on=key,how="inner")
                        joined["value"]=((joined["DC"]-joined["D"])-(joined["C"]-joined["N"])); joined["day"]=joined["DC_day"]
                    else:
                        x=tabs[aa][key+[cols[metric],"day"]].rename(columns={cols[metric]:"x","day":"day_x"}); y=tabs[bb][key+[cols[metric],"day"]].rename(columns={cols[metric]:"y","day":"day_y"})
                        joined=x.merge(y,on=key,how="inner"); joined["value"]=joined.x-joined.y; joined["day"]=joined.day_x
                    row_values.extend(joined.value.to_numpy(float).tolist()); joined["window"]=w
                    by_window[w]=float(joined.value.mean()) if len(joined) else None
                    daily.extend(joined.groupby("day",as_index=False).agg(value=("value","mean"),weight=("value","size")).assign(window=w).to_dict("records"))
                else:
                    arms=(triple if triple else (aa,bb)); chosen={}
                    pct=.25; gate=metric.startswith("gate")
                    for arm in arms: chosen[arm]=top_picks(pieces[w][arm],pct,water_gate=gate)
                    daytables=[]
                    for arm in arms:
                        z=chosen[arm].copy(); z["day"]=pd.to_datetime(z.kickoff_utc,utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).sub(pd.Timedelta(hours=12)).dt.date
                        daytables.append(z.groupby("day").agg(**{arm:("water","sum"),arm+"_n":("water","size")}))
                    merged=pd.concat(daytables,axis=1).fillna(0).reset_index(); counts=np.maximum(1,np.mean([merged[arm+"_n"].to_numpy(float) for arm in arms],axis=0))
                    if triple: merged["value"]=((merged["DC"]/np.maximum(1,merged["DC_n"])-merged["D"]/np.maximum(1,merged["D_n"]))-(merged["C"]/np.maximum(1,merged["C_n"])-merged["N"]/np.maximum(1,merged["N_n"])))
                    else: merged["value"]=merged[aa]/np.maximum(1,merged[aa+"_n"])-merged[bb]/np.maximum(1,merged[bb+"_n"])
                    merged["weight"]=counts; merged["window"]=w; merged["day"]=merged.day
                    daily.extend(merged[["day","value","weight","window"]].to_dict("records")); row_values.extend(merged.value.to_numpy(float).tolist()); by_window[w]=float(np.average(merged.value,weights=merged.weight)) if len(merged) else None
            daydf=pd.DataFrame(daily); boot=block_ci(daydf,daydf.weight.to_numpy(float),seed=42+ci*13+metric_keys.index(metric),B=2000) if len(daydf) else {"ci95_low":None,"ci95_high":None,"p_two_sided":None}
            diff=float(np.average(daydf.value,weights=daydf.weight)) if len(daydf) else None
            season={s:float(np.mean([by_window[w] for w in WINDOWS if w.startswith(s) and by_window[w] is not None])) for s in ("2023-24","2024-25","2025-26")}
            sd=float(np.std(row_values,ddof=1)) if len(row_values)>1 else 0.0
            per_metric[metric]={"diff":diff,**boot,"cohen_d":float(diff/(sd+1e-12)) if diff is not None else None,"by_window":by_window,"by_season":season}
        comparisons.append({"comparison":name,"metrics":per_metric})
    for metric in metric_keys:
        ps=[x["metrics"][metric]["p_two_sided"] if x["metrics"][metric]["p_two_sided"] is not None else 1.0 for x in comparisons]
        hp=holm(ps); fp=bh(ps)
        for i in range(len(comparisons)):
            comparisons[i]["metrics"][metric]["p_holm"]=float(hp[i]); comparisons[i]["metrics"][metric]["p_bh"]=float(fp[i])
    summary["P5"]={"paired_tests":comparisons,"metrics":list(metric_keys),"method":"same-opportunity score pairing and same-sales-day water-per-pick pairing; seven-calendar-day block bootstrap B=2000 seed 42; Holm and BH applied independently within each metric"}
    pd.DataFrame([{"comparison":x["comparison"],**{k:v["diff"] for k,v in x["metrics"].items()},**{k+"_ci_low":v["ci95_low"] for k,v in x["metrics"].items()},**{k+"_ci_high":v["ci95_high"] for k,v in x["metrics"].items()},**{k+"_p_holm":v["p_holm"] for k,v in x["metrics"].items()},**{k+"_p_bh":v["p_bh"] for k,v in x["metrics"].items()}} for x in comparisons]).to_csv(CSV_DIR/"p5_paired_tests.csv",index=False,encoding="utf-8-sig")
    # L6 ledger/receipts; complexity and engineering columns remain separate.
    complexity={}
    for a in ARMS:
        rs=[receipts[(w,a)] for w in WINDOWS]; ledger_rows=[ledger["windows"][w][a] for w in WINDOWS]
        complexity[a]={"new_fits":sum(int(x.get("new_fits",0)) for x in ledger_rows),"reused_fits":sum(int(x.get("reused_fits",0)) for x in ledger_rows),"mean_fit_seconds":float(np.mean([x.get("fit_seconds",0) for x in rs])),"mean_infer_ms":float(np.mean([x.get("infer_seconds",0) or 0 for x in rs])*1000),"parameter_info_available":any(bool(x.get("model_params_info")) for x in rs),"model_size_mb_max":max([x.get("model_bytes") or 0 for x in rs],default=0)/1048576,"peak_rss_mb_max":max([x.get("peak_rss_mb") for x in rs if x.get("peak_rss_mb") is not None],default=None),"rss_null_windows_skipped":sum(x.get("peak_rss_mb") is None for x in rs),"engineering_cost":{"new_modules":0,"preprocessing_transforms":"receipt/model-specific; no common count field"}}
    summary["L6"]={"complexity_by_arm":complexity,"fit_ledger_total_new_fits":ledger["total_new_fits"]}
    # 角色候选严格按观测到的概率、分域、稳健性和互补性指标生成。
    corr_a=summary["L3"]["pred_ev_corr"].get("A",{}); candidates=[]
    candidates.append({"arm":"A","role":"固定基准","decision":"保留","evidence":"预注册比较锚点；不因六窗结果替换。"})
    a_brier=summary["L1"]["A"]["prob_unb_brier"]
    al_brier=summary["L1"]["A+L_eq"]["prob_unb_brier"]
    if al_brier<a_brier and corr_a.get("A+L_eq",1)<.995:
        candidates.append({"arm":"A+L_eq","role":"概率校准与异构互补","decision":"角色候选","evidence":f"不败 Brier {al_brier:.6f} vs A {a_brier:.6f}；预测 EV Pearson 与 A={corr_a.get('A+L_eq'):.4f}，具备可观异构度。"})
    else: candidates.append({"arm":None,"role":"概率校准与异构互补","decision":"留空","evidence":f"A+L_eq Brier={al_brier:.6f}、预测 EV Pearson(A)={corr_a.get('A+L_eq')}，未同时满足预设净增条件。"})
    perturb_a=float(pcurve.loc[pcurve.arm.eq("A"),"prob_mad"].mean()); perturb_bl=float(pcurve.loc[pcurve.arm.eq("S_blend50"),"prob_mad"].mean())
    draw_a=summary["L4_L5"]["bare"]["A"]["maxdd_w"]; draw_bl=summary["L4_L5"]["bare"]["S_blend50"]["maxdd_w"]
    if perturb_bl<perturb_a and draw_bl<=draw_a:
        candidates.append({"arm":"S_blend50","role":"抗扰动精准候选","decision":"角色候选","evidence":f"平均扰动 prob MAD {perturb_bl:.6f} vs A {perturb_a:.6f}；裸 Top25 最大实水回撤 {draw_bl:.3f} vs A {draw_a:.3f}；牌域 IC={summary['L2']['S_blend50']['by_market']['card']['ic_full']}。"})
    else: candidates.append({"arm":None,"role":"抗扰动精准候选","decision":"留空","evidence":f"S_blend50 prob MAD={perturb_bl:.6f} vs A={perturb_a:.6f}，MaxDD_W={draw_bl:.3f} vs A={draw_a:.3f}，未同时满足预设条件。"})
    d_tail=summary["L2"]["D"]["top5_internal_ic_ev_unit"]; n_tail=summary["L2"]["N"]["top5_internal_ic_ev_unit"]
    d_corner=summary["L2"]["D"]["by_market"]["corner"]["ic_full"]; n_corner=summary["L2"]["N"]["by_market"]["corner"]["ic_full"]
    if d_tail is not None and n_tail is not None and d_corner is not None and n_corner is not None and d_tail>n_tail and d_corner>n_corner:
        candidates.append({"arm":"D","role":"树模型结构增量","decision":"待拆解验证","evidence":f"相对 N 尖端 IC {d_tail:.4f} vs {n_tail:.4f}、角球 IC {d_corner:.4f} vs {n_corner:.4f} 均提升；D 仍受前置 N 候选截断影响，须单独剥离验证。"})
    else: candidates.append({"arm":None,"role":"树模型结构增量","decision":"留空","evidence":f"D/N 尖端 IC={d_tail}/{n_tail}，角球 IC={d_corner}/{n_corner}，未满足两个预设净增条件。"})
    selected={x["arm"] for x in candidates if x.get("arm")}
    neg={}
    for a in ARMS:
        if a in selected: continue
        neg[a]=f"未入选：Brier={summary['L1'][a]['prob_unb_brier']:.5f}，Top25 unit/手={summary['L4_L5']['bare'][a].get('unit_per_pick')}, 实水/手={summary['L4_L5']['bare'][a].get('water_per_pick')}；没有同时满足三类角色的预设证据条件。"
    summary["candidate_recommendations"]={"baseline":"A","role_candidates":candidates[1:],"negative_evidence_by_arm":neg,"rule":"最多三类角色分别按概率净增 + 预测异构度、扰动与回撤、尖端及角球 IC 两项同时改善筛选；不按单一收益排名。"}
    write_json(RECEIPT,summary)
    # Save plot-ready compact data.
    pd.DataFrame(quality).to_csv(CSV_DIR/"quality_complexity.csv",index=False,encoding="utf-8-sig")
    print("[4/6] P5 / L3-L6 收据已写入，开始绘图",flush=True)
    plot_all(summary,combined,frontier,season_rows,comparisons,pert,dif,complexity,missing_df,v34)
    print(f"[6/6] 12 张 300 DPI 图表写入 {CHARTS} | total {time.perf_counter()-start:.1f}s",flush=True)


def savefig(name):
    plt.tight_layout(); plt.savefig(CHARTS/name,dpi=300,bbox_inches="tight"); plt.close()


def plot_all(s,dfs,frontier,seasons,comps,pert,dif,complexity,missing_df,v34):
    CHARTS.mkdir(parents=True,exist_ok=True); CSV_DIR.mkdir(parents=True,exist_ok=True)
    subtitle=f"样本量：每臂 {len(dfs['A']):,} 行；六个非连续代表窗，非连续窗不代表 31 窗历史；扰动覆盖 5/6 窗（3/3 季）。"
    # 01 quantity-quality
    plt.figure(figsize=(8,5))
    for a in ARMS:
        z=[r for r in frontier if r["arm"]==a]; plt.plot([x["n"] for x in z],[x["nonloss_rate"] for x in z],marker="o",label=a,color=COLORS[a])
    if v34 is not None:
        z=top_picks(v34,.25); plt.scatter([len(z)],[float((z.unit>=0).mean())],marker="X",s=90,color="#7F7F7F",label="V3.4 (J1-proxy ref, not strict T-20)")
    plt.xlabel(" picks"); plt.ylabel("不败率"); plt.title("质量—数量前沿\n"+subtitle); plt.legend(ncol=2,fontsize=8); savefig("01_quality_vs_quantity_scatter.png")
    # 02 Pareto
    plt.figure(figsize=(8,5))
    for a in ARMS:
        z=[r for r in frontier if r["arm"]==a and r["top_pct"]==.25];
        if z: plt.scatter(z[0]["water_per_pick"],z[0]["water_total"],label=a,color=COLORS[a])
    if v34 is not None:
        vz=top_picks(v34,.25); plt.scatter(vz.water.mean(),vz.water.sum(),marker="X",s=110,color="#7F7F7F",label="V3.4 (J1-proxy ref, not strict T-20)")
    plt.xlabel("每手实水"); plt.ylabel("累计实水"); plt.title("每手质量—累计收益 Pareto\n"+subtitle); plt.legend(ncol=2); savefig("02_per_pick_vs_cum_return_pareto.png")
    # 03 predictive vs complexity
    plt.figure(figsize=(8,5));
    for a in ARMS: plt.scatter(complexity[a]["mean_fit_seconds"],s["L1"][a]["five_state_logloss"],label=a,color=COLORS[a])
    plt.xlabel("单窗平均拟合秒"); plt.ylabel("五态 LogLoss"); plt.title("预测能力—模型复杂度\n"+subtitle); plt.legend(ncol=2); savefig("03_predictive_power_vs_complexity_pareto.png")
    # 04 both proper-score and equal-budget product-value increments.
    fig,ax=plt.subplots(1,2,figsize=(13,7),sharey=True)
    for axis,key,title in ((ax[0],"five_state_logloss","五态 LogLoss 差（越低越好）"),(ax[1],"bare_top25_water_per_pick","裸 Top25 实水/手差")):
        vals=np.array([x["metrics"][key]["diff"] for x in comps],float); lo=np.array([x["metrics"][key]["ci95_low"] for x in comps],float); hi=np.array([x["metrics"][key]["ci95_high"] for x in comps],float); yy=np.arange(len(comps)); axis.errorbar(vals,yy,xerr=[np.maximum(vals-lo,0),np.maximum(hi-vals,0)],fmt="o",color="#2CA02C"); axis.axvline(0,color="black",lw=.8); axis.set_title(title); axis.set_yticks(yy,[x["comparison"] for x in comps]);
    fig.suptitle("配对增量：七日块 Bootstrap 95% CI；Holm/BH 见回执\n"+subtitle); savefig("04_paired_delta_vs_baseline.png")
    # 05 season heatmap
    heat_arms=ARMS+("V3.4 (J1-proxy ref, not strict T-20)",) if v34 is not None else ARMS
    tab=pd.DataFrame(seasons).pivot(index="arm",columns="season",values="ic").reindex(heat_arms); plt.figure(figsize=(7,5)); plt.imshow(tab,aspect="auto",cmap="RdYlGn",vmin=-.2,vmax=.2); plt.colorbar(label="EV-Unit IC"); plt.xticks(range(len(tab.columns)),tab.columns); plt.yticks(range(len(heat_arms)),heat_arms); plt.title("分季稳定性（IC）\n"+subtitle); savefig("05_seasonal_stability_heatmap.png")
    # 06 full vs tail market IC
    fig,ax=plt.subplots(1,2,figsize=(10,5),sharey=True)
    for i,key in enumerate(("ic_full","ic_top5_internal")):
        for a in ARMS: ax[i].plot([s["L2"][a]["by_market"][m][key] for m in ("goal","corner","card")],marker="o",label=a,color=COLORS[a])
        if v34 is not None and i==0: ax[i].plot([ic(v34.loc[v34.mcat.eq(m),"ev_unit"].to_numpy(float),v34.loc[v34.mcat.eq(m),"unit"].to_numpy(float)) for m in ("goal","corner","card")],marker="X",color="#7F7F7F",label="V3.4 (J1-proxy ref, not strict T-20)")
        ax[i].set_xticks(range(3),("goal","corner","card")); ax[i].set_title("全池 IC" if i==0 else "Top-5% 尖端内部 IC")
    ax[0].legend(fontsize=7); fig.suptitle("分市场全池与尖端排序能力\n"+subtitle); savefig("06_market_full_vs_tail_ic.png")
    # 07 reliability and calibration
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for a in ARMS:
        d=dfs[a]; bins=pd.cut(d.prob_unb,np.linspace(0,1,11),include_lowest=True); g=d.groupby(bins,observed=True).agg(p=("prob_unb","mean"),y=("y_unb","mean")); ax[0].plot(g.p,g.y,marker=".",label=a,color=COLORS[a])
        z=d.groupby("mcat").agg(ev=("ev_unit","mean"),unit=("unit","mean")); ax[1].scatter(z.ev,z.unit,color=COLORS[a],s=16)
    ax[0].plot([0,1],[0,1],"k--"); ax[0].set_title("不败可靠性"); ax[1].axline((0,0),slope=1,color="k",ls="--"); ax[1].set_title("跨市场 EV—Unit 校准"); ax[0].legend(fontsize=6,ncol=2); fig.suptitle("概率可靠性与市场校准\n"+subtitle); savefig("07_five_state_reliability_curves.png")
    # 08 prediction-only complementarity and pooled L/N disagreement.
    fig,ax=plt.subplots(1,2,figsize=(13,6)); corr=pd.DataFrame(s["L3"]["pred_ev_corr"]).reindex(index=ARMS,columns=ARMS).to_numpy(float); im=ax[0].imshow(corr,vmin=-1,vmax=1,cmap="coolwarm"); ax[0].set_xticks(range(10),ARMS,rotation=90); ax[0].set_yticks(range(10),ARMS); fig.colorbar(im,ax=ax[0]);
    for i in range(10):
        for j in range(10): ax[0].text(j,i,f"{corr[i,j]:.2f}",ha="center",va="center",fontsize=6,color="black")
    q=pd.DataFrame(dif).groupby("q").agg(unit=("unit","mean"),nonloss=("nonloss","mean")); ax[1].plot(q.index,q.unit,marker="o",label="真实 Unit"); ax[1].plot(q.index,q.nonloss,marker="s",label="不败率")
    for direction in s["L3"]["L_N_direction_split"]: ax[1].text(.04,.96-(.08 if direction["group"]=="opposite_direction" else 0),f"{direction['group']}: n={direction['n']}, Unit={direction['unit_mean']:.3f}, 不败={direction['nonloss_rate']:.3f}",transform=ax[1].transAxes,va="top",fontsize=8)
    ax[1].set_title("全六窗 |EV_L−EV_N| 四分位与方向分歧"); ax[1].legend(); fig.suptitle("预测误差相关与异构互补性\n"+subtitle); savefig("08_error_correlation_and_complementarity.png")
    # 09 48-route perturbation curves and measured missing sensitivity.
    fig,ax=plt.subplots(1,3,figsize=(16,5)); pp=pd.DataFrame(pert); requested=[.005,.01,.02,.03,.05,.10]
    for arm,g in pp.groupby("arm"):
        z=g[~g.reused_5seed_ref].groupby(g.loc[~g.reused_5seed_ref,"delta"].abs()).prob_mad.mean().reindex(requested)
        if z.notna().any(): ax[0].plot(requested,z,marker="o",label=arm,color=COLORS.get(arm,"#9467BD"))
        z2=g[~g.reused_5seed_ref].groupby(g.loc[~g.reused_5seed_ref,"delta"].abs()).candidate_jaccard.mean().reindex(requested)
        if z2.notna().any(): ax[1].plot(requested,z2,marker="o",label=arm,color=COLORS.get(arm,"#9467BD"))
    ref=pp[pp.reused_5seed_ref].groupby(pp.loc[pp.reused_5seed_ref,"delta"].abs()).prob_mad.mean().reindex(requested); ax[0].plot(requested,ref,"k--",lw=2,label="A reused 5-seed ref")
    ax[0].set_title("Prob MAD（四 modes 均值）"); ax[1].set_title("Candidate Jaccard（四 modes 均值）")
    if len(missing_df):
        m=missing_df.groupby("arm")[[c for c in ("prob_mad","spearman") if c in missing_df]].mean().reindex(ARMS); x=np.arange(len(ARMS)); width=.38
        if "prob_mad" in m: ax[2].bar(x-width/2,m.prob_mad,width,label="prob MAD")
        if "spearman" in m: ax[2].bar(x+width/2,m.spearman,width,label="Spearman")
        ax[2].set_xticks(x,ARMS,rotation=60); ax[2].legend(fontsize=7)
    ax[2].set_title("5% 缺失敏感性：5/6 窗、3/3 季\n2023-24_2023-09 零重训跳过")
    for a in ax[:2]: a.set_xlabel("|delta|"); a.legend(fontsize=6,ncol=2)
    fig.suptitle("盘口微扰 48 路与特征缺失敏感性\n"+subtitle); savefig("09_perturbation_and_missing_robustness.png")
    # 10 cumulative water
    plt.figure(figsize=(10,5))
    for a in ARMS:
        d=dfs[a].sort_values(["kickoff_utc","match_id","market","side","line"],kind="mergesort"); plt.plot(np.arange(len(d)),np.cumsum(d.water),label=a,color=COLORS[a],lw=1)
    if v34 is not None:
        d=v34.sort_values(["kickoff_utc","match_id","market","side","line"],kind="mergesort"); plt.plot(np.arange(len(d)),np.cumsum(d.water),label="V3.4 (J1-proxy ref, not strict T-20)",color="#7F7F7F",lw=1.5)
    for ix in np.cumsum([len(dfs["A"][dfs["A"].window_id.eq(w)]) for w in WINDOWS])[:-1]: plt.axvline(ix,color="gray",ls="--",lw=.7)
    plt.title("累计实水曲线与回撤观察\n"+("灰线：V3.4 (J1-proxy ref, not strict T-20)；" if v34 is not None else "")+subtitle); plt.xlabel("按六窗拼接排序的机会序号（虚线为窗口边界）"); plt.ylabel("累计实水"); plt.legend(ncol=2,fontsize=7); savefig("10_cum_return_and_drawdown_curves.png")
    # 11 compute
    fig,ax=plt.subplots(2,2,figsize=(10,7));
    for axis,key,label in ((ax[0,0],"mean_fit_seconds","训练秒"),(ax[0,1],"mean_infer_ms","推理毫秒"),(ax[1,0],"model_size_mb_max","模型 MB"),(ax[1,1],"peak_rss_mb_max","峰值 RSS MB")):
        vals=[complexity[a][key] or 0 for a in ARMS]; axis.bar(ARMS,vals,color=[COLORS[a] for a in ARMS]); axis.set_title(label); axis.tick_params(axis="x",rotation=45)
    fig.suptitle("训练、推理与资源复杂度\n"+subtitle); savefig("11_compute_time_infer_and_memory.png")
    # 12 dashboard
    fig,ax=plt.subplots(figsize=(12,6)); ax.axis("off"); lines=["P4–P5 / P10 科研证据与候选看板",subtitle,"36 fits 完成；六窗 OOF 完整；首窗扰动只复用 A 的 5-seed 参考。","A 固定保留为基准。候选仅作角色筛选，不因收益单指标自动晋级。","候选观察：N 概率能力；L 异构互补；其余角色需由配对检验、稳定性与产品风险共同支持。",""]
    lines += [f"{a}: LL={s['L1'][a]['five_state_logloss']:.4f}; RPS={s['L1'][a]['five_state_rps']:.4f}; Top25 Unit/手={s['L4_L5']['bare'][a].get('unit_per_pick',0):.4f}; Top25 实水/手={s['L4_L5']['bare'][a].get('water_per_pick',0):.4f}" for a in ARMS]
    ax.text(.02,.97,"\n".join(lines),va="top",family="sans-serif",fontsize=10); savefig("12_evidence_and_candidate_dashboard.png")


if __name__ == "__main__":
    main()
