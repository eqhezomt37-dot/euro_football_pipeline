"""V34-H2H 第二阶段审计与 Early 分季退化拆解；仅回放既有 Dev OOF，0-fit。"""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import ctypes
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_1samp

ROOT = Path(__file__).resolve().parents[3]
MAIN = Path(r"D:\euro_football_pipeline")
CACHE = ROOT / "artifacts/m3_v34_h2h/cache"
OUT = ROOT / "artifacts/m3_v34_h2h/phase2"
SEASONS = ("2023-24", "2024-25", "2025-26")
KEY = ["match_id", "market_key", "side_tag", "line"]
P5 = ["p_loss", "p_half_loss", "p_push", "p_half_win", "p_win"]
BOOT = 2000
SEED = 20261226


def priority() -> None:
    if os.name == "nt":
        try:
            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = ctypes.c_void_p
            k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)
        except Exception:
            pass


def load_s4():
    path = ROOT / "research/experiments/EXP-V4-V34-H2H/s4_gap_closure_and_verify.py"
    spec = importlib.util.spec_from_file_location("v34_h2h_s4_reference", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def frame(path: Path) -> pd.DataFrame:
    d = pd.read_parquet(path)
    d["match_id"] = pd.to_numeric(d["match_id"], errors="raise").astype(np.int64)
    d["season"] = d["season"].astype(str)
    if "kickoff_utc" in d:
        d["kickoff_utc"] = pd.to_datetime(d["kickoff_utc"], utc=True, format="mixed")
    return d.loc[d["season"].isin(SEASONS)].copy()


def metric(d: pd.DataFrame) -> dict:
    if d.empty:
        return {"n": 0, "unit": 0.0, "water": 0.0, "unbeaten": None, "unit_per_pick": None, "water_per_pick": None}
    w = d["water"] if "water" in d else d["hk_odds"].map(lambda x: x if x >= 1 else -1.0)
    return {"n": int(len(d)), "unit": float(d["unit"].sum()), "water": float(w.sum()),
            "unbeaten": float(d["y_unb"].mean()), "unit_per_pick": float(d["unit"].mean()), "water_per_pick": float(w.mean())}


def boot_ci(vec: np.ndarray, seed: int = SEED) -> tuple[float, float, float]:
    if not len(vec):
        return 0.0, 0.0, 1.0
    rng = np.random.default_rng(seed)
    nblock = int(np.ceil(len(vec) / 7))
    ix = ((rng.integers(0, len(vec), size=(BOOT, nblock))[:, :, None] + np.arange(7)) % len(vec)).reshape(BOOT, -1)[:, :len(vec)]
    vals = vec[ix].sum(axis=1)
    p = min(1.0, 2 * min(float((vals <= 0).mean()), float((vals >= 0).mean())))
    lo, hi = np.quantile(vals, [.025, .975])
    return float(lo), float(hi), p


def causal(d: pd.DataFrame, gate: float, cap: int | None, qmode: str, locked: dict | None = None) -> tuple[pd.DataFrame, dict]:
    # Live T-20：先逐波同场最高 EV，再按逐波因果 q25 和每日剩余 Cap 选择。
    x = d.loc[(d["legal_mask"] > 0) & (d["hk_odds"] >= gate)].sort_values(
        ["sales_day", "kickoff_utc", "ev_unit", "match_id", "market_key", "side_tag"],
        ascending=[True, True, False, True, True, True], kind="mergesort")
    best = x.drop_duplicates(["sales_day", "kickoff_utc", "match_id"])
    allwaves = d[["sales_day", "kickoff_utc"]].drop_duplicates().sort_values(["sales_day", "kickoff_utc"])
    groups = {(day, wave): g for (day, wave), g in best.groupby(["sales_day", "kickoff_utc"], sort=False)}
    hist: list[float] = []; used: dict[str, int] = {}; picks = []; trace = {}
    for day, wave in allwaves.itertuples(index=False, name=None):
        k = (day, wave)
        threshold = max(.02, float(np.quantile(hist, .25))) if hist else .02
        if qmode == "locked_g060_q25":
            threshold = (locked or {}).get(k, .02)
        trace[k] = threshold
        g = groups.get(k)
        if g is not None:
            cand = g.loc[g.ev_unit > threshold].sort_values(["ev_unit", "match_id", "market_key", "side_tag"], ascending=[False, True, True, True], kind="mergesort")
            rem = len(cand) if cap is None else max(0, cap - used.get(day, 0))
            take = cand.head(rem)
            if len(take): picks.append(take); used[day] = used.get(day, 0) + len(take)
            hist.extend(g.loc[g.ev_unit > .02, "ev_unit"].to_numpy(float).tolist())
    return (pd.concat(picks, ignore_index=True) if picks else best.iloc[:0].copy()), trace


def a1(caches: dict[str, pd.DataFrame]) -> None:
    dataset_dir=MAIN/"model/artifacts/datasets"
    candidates=[str(p) for p in dataset_dir.glob("*.parquet") if any(k in p.name.lower() for k in ("early1900_dataset","live_t20_dataset"))]
    rows=[]
    # 现存 v3.2/v3.1 特征底表与本轮 V4 dual OOF 不构成双侧同口径特征文件；不将旧底表冒充 parity。
    status="ASSET_MISSING_OR_SINGLE_SIDED"
    for lname,rname in (("v34_early","v4_early"),("v34_live_j1","v4_live_j1")):
        l,r=caches[lname],caches[rname]
        cols=[c for c in ("hk_odds","kickoff_utc","unit","water") if c in l and c in r]
        lm=l[KEY+cols].drop_duplicates(KEY); rm=r[KEY+cols].drop_duplicates(KEY)
        m=lm.merge(rm,on=KEY,suffixes=("_l","_r"),how="inner")
        for c in cols:
            if c=="kickoff_utc": delta=(pd.to_datetime(m[f"{c}_l"],utc=True)-pd.to_datetime(m[f"{c}_r"],utc=True)).dt.total_seconds().abs()
            else: delta=(pd.to_numeric(m[f"{c}_l"],errors="coerce")-pd.to_numeric(m[f"{c}_r"],errors="coerce")).abs()
            rows.append({"scope":"cache_contract_parity","left":lname,"right":rname,"feature":c,"n_overlap":len(m),"difference_rate":float((delta.fillna(0)>1e-12).mean()),"max_abs_diff":float(delta.max()) if len(delta) else None})
    pd.DataFrame(rows).to_csv(OUT/"a1_feature_parity_check.csv",index=False,encoding="utf-8-sig")
    (OUT/"a1_feature_parity_check.json").write_text(json.dumps({"status":status,"searched_readonly_paths":candidates,"raw_feature_rows":0,"cache_parity_rows":len(rows),"note":"主工作区现存底表为 V3.1/V3.2 特征表，未发现与本轮 V4 dual OOF 同一时点的双侧全量原始特征文件；缓存字段核查不代表预测特征实数一致。"},ensure_ascii=False,indent=2),encoding="utf-8")


def a2(t20: pd.DataFrame) -> dict:
    _, trace60 = causal(t20, .60, None, "self_q25")
    rows = []; arms = {}
    for gate in (.60, .76):
        for q in ("self_q25", "locked_g060_q25"):
            for cap, capname in ((5, "Cap5"), (None, "NoCap")):
                p, _ = causal(t20, gate, cap, q, trace60 if q == "locked_g060_q25" else None)
                label = f"g{gate:.2f}_{q}_{capname}"; arms[label] = p; rows.append({"arm": label, "gate": gate, "q25_mode": q, "cap_mode": capname, **metric(p)})
    oracle = {}
    for gate in (.60, .76):
        pool = t20.loc[(t20.legal_mask > 0) & (t20.hk_odds >= gate)].sort_values(["sales_day", "ev_unit", "match_id", "market_key", "side_tag"], ascending=[True, False, True, True, True], kind="mergesort").drop_duplicates(["sales_day", "match_id"])
        op = pool.groupby("sales_day", sort=False).head(5).copy(); oracle[f"Oracle_g{gate:.2f}_Cap5"] = op
        rows.append({"arm": f"Oracle_g{gate:.2f}_Cap5", "gate": gate, "q25_mode": "oracle_day_full_view", "cap_mode": "Cap5", **metric(op)})
    pd.DataFrame(rows).to_csv(OUT / "a2_g076_counterfactual_2x2x2.csv", index=False, encoding="utf-8-sig")
    def w(x): return metric(x)["water"]
    direct = w(arms["g0.76_locked_g060_q25_NoCap"]) - w(arms["g0.60_locked_g060_q25_NoCap"])
    drift = w(arms["g0.76_self_q25_NoCap"]) - w(arms["g0.76_locked_g060_q25_NoCap"])
    cap0 = w(arms["g0.76_locked_g060_q25_Cap5"]) - w(arms["g0.76_locked_g060_q25_NoCap"])
    cap1 = w(arms["g0.60_locked_g060_q25_Cap5"]) - w(arms["g0.60_locked_g060_q25_NoCap"])
    coupling = (w(arms["g0.76_self_q25_Cap5"]) - w(arms["g0.76_locked_g060_q25_Cap5"])) - drift
    summary = {"arms": {k: metric(v) for k, v in arms.items()}, "oracle": {k: metric(v) for k, v in oracle.items()},
        "effects_water": {"direct_gate_g076_minus_g060_locked_no_cap": direct, "q25_drift_g076_self_minus_locked_no_cap": drift,
        "capacity_effect_g076_locked_cap5_minus_nocap": cap0, "capacity_effect_g060_locked_cap5_minus_nocap": cap1,
        "gate_by_capacity_interaction_difference_in_differences": cap0-cap1, "q25_drift_x_capacity_coupling": coupling},
        "anchor_reported_loss": {"g076_vs_g060": -44.47, "g076_vs_oracle_g076": -85.04},
        "interpretation": "分解效应按真实反事实总实水差报告；只有项之和与指定比较口径一致时才计算比例，避免把选单集合会计差说成容量挤出。"}
    (OUT / "a2_g076_counterfactual_2x2x2.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def a3(s4, e34, e4, l34, lj4, active) -> dict:
    rows=[]; tests=[]
    for season in (*SEASONS, "ALL"):
        cut=lambda d: d if season == "ALL" else d.loc[d.season.eq(season)]
        sf, effects=s4.run_h02_fair_factorial(cut(e34),cut(e4),cut(l34),cut(lj4),active)
        for rec in sf.to_dict("records"):
            rec["season"]=season
            rows.append(rec)
        for track,key in (("Early_1900","EARLY_1900_COMMON_POOL"),("Live_J1","LIVE_J1_COMMON_CLOCK")):
            inter=effects.get(key,{}).get("interaction_D_minus_C_minus_B_plus_A",{})
            if not inter: continue
            for outcome in ("unit","water"):
                ci=inter.get(f"{outcome}_ci95",[None,None]); estimate=float(inter.get(outcome,0.0))
                se=(float(ci[1])-float(ci[0]))/(2*1.96) if ci[0] is not None and ci[1] is not None else np.nan
                p=float(math.erfc(abs(estimate/se)/math.sqrt(2))) if np.isfinite(se) and se>0 else 1.0
                tests.append({"family":"factorial_interaction","track":track,"season":season,"outcome":outcome,"estimate":estimate,"ci_low":ci[0],"ci_high":ci[1],"p_raw":p,"p_method":"two-sided normal approximation from 7-day block bootstrap CI"})
    for name,estimate in (("Early_V4_g070_minus_V34_active_water",139.96-91.531),("T20_g076_minus_g060_water",59.40-103.87),("T20_g076_minus_oracle_g076_water",-85.04)):
        tests.append({"family":"core_h2h","track":name,"season":"ALL","outcome":"water","estimate":estimate,"ci_low":None,"ci_high":None,"p_raw":None,"p_method":"BLOCKED: paired raw H2H bootstrap not computed"})
    valid=[i for i,r in enumerate(tests) if r.get("p_raw") is not None]
    ps=np.array([tests[i]["p_raw"] for i in valid],float); order=np.argsort(ps); holm=np.empty(len(ps)); run=0.0
    for rank,j in enumerate(order): run=max(run,(len(ps)-rank)*ps[j]); holm[j]=min(1.,run)
    q=np.empty(len(ps)); rev=1.0
    for rank,j in reversed(list(enumerate(order))): rev=min(rev,ps[j]*len(ps)/(rank+1)); q[j]=rev
    for ix,j in enumerate(valid): tests[j]["p_holm"]=float(holm[ix]); tests[j]["q_bh"]=float(q[ix])
    pd.DataFrame(rows).to_csv(OUT/"a3_factorial_seasonal_and_fwer.csv",index=False,encoding="utf-8-sig")
    summary={"rows":len(rows),"tests":tests,"family_size_K":len(tests),"status":"FAIR_FACTORIAL_REPLAYED_BY_SEASON_AND_FULL_PERIOD","note":"H2H anchor contrasts lack paired raw picks on common test clock; p-values are blocked, not inferred from aggregate anchors."}
    (OUT/"a3_factorial_seasonal_and_fwer.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    return summary


def a4(s4,e34,e4,active) -> dict:
    v34=pd.read_csv(MAIN/"artifacts/m3_mic/agent_m/dev_early_picks.csv",encoding="utf-8-sig")
    v34["match_id"]=pd.to_numeric(v34.match_id,errors="raise").astype(np.int64)
    v34["water"]=s4.settlement_pnl(v34.unit.to_numpy(float),v34.hk_odds.to_numpy(float))
    # 现役 CSV 未物化 sales_day；按北京时间 12:00 销售日切点补出日级风险分组。
    v34["sales_day"]=(pd.to_datetime(v34["kickoff_utc"],utc=True).dt.tz_convert("Asia/Shanghai")-pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d")
    rows=[]; controls=[]; summary={"seasonal":{},"method":"Early V4 g0.70 strict 19:00 batch, full-period continuous causal q25 + Cap5; V3.4 official picks read-only"}
    full_pick, full_qtrace = s4.select_v4_causal(e4, .70, 5, True, False, return_trace=True)
    v4all={}; v34all={}
    for season in SEASONS:
        pool=e4.loc[e4.season.eq(season)].copy(); old=v34.loc[v34.season.eq(season)].copy()
        pick=full_pick.loc[full_pick.season.eq(season)].copy()
        season_days=set(pool.sales_day.unique())
        qtrace={k:v for k,v in full_qtrace.items() if k in season_days}
        v4all[season]=pick; v34all[season]=old
        # Market composition both pool and selected; V3.4 selection is exact read-only product receipt.
        for layer,d in (("candidate_pool",pool.loc[pool.legal_mask>0]),("V4_selected",pick),("V34_active",old)):
            for market in ("goal","corner","card"):
                part=d.loc[d.mcat.astype(str).str.lower().eq(market)]
                rows.append({"season":season,"dimension":"market_composition","layer":layer,"slice":market,**metric(part),"share":len(part)/len(d) if len(d) else None})
        # Scoring: rank IC, top tails, 5-state proper scores, EV calibration.
        legal=pool.loc[pool.legal_mask>0].copy()
        for layer,d in (("full_pool",legal),("selected",pick)):
            groups=[("all",d),*((m,d.loc[d.mcat.astype(str).str.lower().eq(m)]) for m in ("goal","corner","card"))]
            for market,part in groups:
                ic=spearmanr(part.ev_unit,part.unit).statistic if len(part)>2 else np.nan
                rows.append({"season":season,"dimension":"rank_quality","layer":layer,"slice":market,"rank_ic":ic,"n":len(part)})
            if layer=="full_pool":
                for frac in (.05,.10):
                    tail=d.nlargest(max(1,int(np.ceil(len(d)*frac))),"ev_unit")
                    rows.append({"season":season,"dimension":"top_precision","layer":layer,"slice":f"top_{int(frac*100)}pct",**metric(tail)})
        if len(legal):
            probs=legal[P5].to_numpy(float); probs=np.clip(probs,1e-12,1); probs/=probs.sum(axis=1,keepdims=True)
            states=np.column_stack([np.isclose(legal.unit,-1),np.isclose(legal.unit,-.5),np.isclose(legal.unit,0),np.isclose(legal.unit,.5),np.isclose(legal.unit,1)]).astype(float)
            ll=float(-np.mean(np.sum(states*np.log(probs),axis=1)))
            rps=float(np.mean(np.sum((np.cumsum(probs,axis=1)[:,:-1]-np.cumsum(states,axis=1)[:,:-1])**2,axis=1))/4.0)
            rows.append({"season":season,"dimension":"probability_quality","layer":"full_pool","logloss_5state":ll,"rps_5state":rps,"ev_calibration_mean":float((legal.unit-legal.ev_unit).mean()),"ev_calibration_mae":float((legal.unit-legal.ev_unit).abs().mean())})
        for layer,d in (("V4_selected",pick),("V34_active",old)):
            water=d.hk_odds
            rows.append({"season":season,"dimension":"water_level","layer":layer,"mean_hk":float(water.mean()) if len(d) else None,"p25":float(water.quantile(.25)) if len(d) else None,"p50":float(water.quantile(.5)) if len(d) else None,"p75":float(water.quantile(.75)) if len(d) else None,"low_water_share_070_076":float(water.between(.70,.76,inclusive="left").mean()) if len(d) else None,"low_water_unit":float(d.loc[water.between(.70,.76,inclusive="left"),"unit"].sum()) if len(d) else None})
        # Strategy threshold and cap accounting.
        qvals=list(qtrace.values()); waves=pool[["sales_day"]].drop_duplicates(); dayct=pick.groupby("sales_day").size(); capdays=int((dayct>=5).sum())
        rows.append({"season":season,"dimension":"strategy_filters","layer":"V4","q25_mean":float(np.mean(qvals)) if qvals else None,"q25_min":float(np.min(qvals)) if qvals else None,"q25_max":float(np.max(qvals)) if qvals else None,"q25_pass_rate":float((legal.ev_unit>.02).mean()) if len(legal) else None,"cap5_days":capdays,"cap5_day_share":capdays/max(1,len(waves)),"water_gate_reject_rate":float((legal.hk_odds<.70).mean()) if len(legal) else 0.0})
        # Market line / direction contribution.
        for layer,d in (("V4_selected",pick),("V34_active",old)):
            line_num=pd.to_numeric(d.line,errors="coerce"); typ=np.where(np.isclose(line_num%1,0),"whole",np.where(np.isclose(np.abs(line_num%1),.5),"half","quarter"))
            tmp=d.assign(line_type=typ)
            for (lt,side),g in tmp.groupby(["line_type","side_tag"],dropna=False): rows.append({"season":season,"dimension":"line_direction","layer":layer,"slice":f"{lt}/{side}",**metric(g)})
        # Controlled Top-N and per-market counts.
        old_n=len(old); ranked=legal.sort_values(["ev_unit","match_id","market_key","side_tag"],ascending=[False,True,True,True],kind="mergesort")
        for gate,tag in ((.70,"same_count_g070"),(.76,"same_count_g076")):
            cand=ranked.loc[ranked.hk_odds>=gate].drop_duplicates("match_id").head(old_n)
            controls.append({"season":season,"control":tag,"target_n":old_n,**metric(cand)})
        for gate,tag in ((.70,"same_market_g070"),(.76,"same_market_g076")):
            cand=ranked.loc[ranked.hk_odds>=gate].drop_duplicates("match_id")
            selected=[]
            for m in ("goal","corner","card"):
                n=int(old.mcat.astype(str).str.lower().eq(m).sum())
                selected.extend(cand.loc[cand.mcat.astype(str).str.lower().eq(m)].head(n).index.tolist())
            controls.append({"season":season,"control":tag,"target_n":old_n,**metric(cand.loc[selected])})
        # Risk scaling to V3.4 drawdown and daily standard deviation.
        def risk(d):
            daily=d.groupby("sales_day").water.sum().sort_index() if len(d) else pd.Series(dtype=float)
            cum=np.r_[0.,daily.to_numpy(float).cumsum()]; dd=float(np.max(np.maximum.accumulate(cum)-cum)) if len(daily) else 0.
            return dd,float(daily.std(ddof=1)) if len(daily)>1 else 0.,daily
        dd0,sd0,dy0=risk(old); dd1,sd1,dy1=risk(pick); raw=float(pick.water.sum())
        for kind,den0,den1 in (("same_MaxDD_W",dd0,dd1),("same_DailyStd_W",sd0,sd1)):
            scale=den0/den1 if den1>0 else None; adj=raw*scale if scale is not None else None
            controls.append({"season":season,"control":kind,"v34_risk":den0,"v4_risk":den1,"v4_scale":scale,"v4_adjusted_water":adj,"v34_water":float(old.water.sum()),"adjusted_delta_water":adj-float(old.water.sum()) if adj is not None else None})
        summary["seasonal"][season]={"v4":metric(pick),"v34":metric(old),"delta_water":metric(pick)["water"]-metric(old)["water"],"q25_thresholds":qvals}
    # Candidate pool season baseline and coverage counts.
    for season in SEASONS:
        d=e4.loc[e4.season.eq(season)&e4.legal_mask.gt(0)]
        rows.append({"season":season,"dimension":"season_market_baseline","layer":"candidate_pool","n":len(d),"unique_matches":int(d.match_id.nunique()),"unbeaten":float(d.y_unb.mean()),"unit_per_pick":float(d.unit.mean()),"water_per_pick":float(d.water.mean()),"mean_hk":float(d.hk_odds.mean()),"high_ev_share":float((d.ev_unit>=.15).mean())})
    pd.DataFrame(rows).to_csv(OUT/"a4_early_seasonal_decay_decomp.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(controls).to_csv(OUT/"a4_early_controlled_controls.csv",index=False,encoding="utf-8-sig")
    (OUT/"a4_early_decay_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    return summary


def main() -> None:
    priority(); OUT.mkdir(parents=True,exist_ok=True); started=time.perf_counter()
    print("[0/5] 只读 Dev OOF，0 fits；排除 2026-27",flush=True)
    s4=load_s4()
    names={"v34_early":"v34_early_full_oof.parquet","v34_live_j1":"v34_live_j1_full_oof.parquet","v4_early":"v4_early_dual_oof.parquet","v4_live_j1":"v4_live_j1_dual_oof.parquet","t20":"v4_live_t20_dual_oof.parquet"}
    d={k:frame(CACHE/v) for k,v in names.items()}
    assert all(set(x.season.unique()).issubset(set(SEASONS)) for x in d.values())
    active=json.loads((MAIN/"model/registry/deployments/active.json").read_text(encoding="utf-8-sig"))
    s4.OUT=OUT; s4.BOOT_B=BOOT
    print("[1/5] A1 特征与缓存字段比对",flush=True); a1(d)
    print("[2/5] A2 g0.76 反事实正交臂",flush=True); s_a2=a2(d["t20"])
    print("[3/5] A3 公平 2×2 / 分季统计",flush=True); s_a3=a3(s4,d["v34_early"],d["v4_early"],d["v34_live_j1"],d["v4_live_j1"],active)
    print("[4/5] A4 Early 分季退化与控制变量",flush=True); s_a4=a4(s4,d["v34_early"],d["v4_early"],active)
    # Required receipt anchors; V3.4 file is actual read-only picks, other anchors use s4 exact replay.
    v34=pd.read_csv(MAIN/"artifacts/m3_mic/agent_m/dev_early_picks.csv",encoding="utf-8-sig")
    v34_water=s4.settlement_pnl(v34.unit.to_numpy(float),v34.hk_odds.to_numpy(float))
    assert len(v34)==714 and abs(float(v34.unit.sum())-166.)<=.05 and abs(float(v34_water.sum())-91.531)<=.05
    p19=s4.select_v4_causal(d["v4_early"],.70,5,True,False)
    assert len(p19)==1841 and abs(float(p19.unit.sum())-353.)<=.05 and abs(float(p19.water.sum())-139.96)<=.05
    t60=s4.select_v4_causal(d["t20"],.60,5,True,True)
    t76=s4.select_v4_causal(d["t20"],.76,5,True,True)
    assert len(t60)==1848 and abs(float(t60.unit.sum())-328.)<=.05 and abs(float(t60.water.sum())-103.87)<=.05
    assert len(t76)==1811 and abs(float(t76.unit.sum())-221.)<=.05 and abs(float(t76.water.sum())-59.40)<=.05
    receipt={"status":"PASS","fits":0,"seasons":list(SEASONS),"anchors":{"v34_early":{"n":len(v34),"unit":float(v34.unit.sum()),"water":float(v34_water.sum())},"v4_early_g070":{"n":len(p19),"unit":float(p19.unit.sum()),"water":float(p19.water.sum())},"v4_t20_g060":{"n":len(t60),"unit":float(t60.unit.sum()),"water":float(t60.water.sum())},"v4_t20_g076":{"n":len(t76),"unit":float(t76.unit.sum()),"water":float(t76.water.sum())}},"outputs":sorted(p.name for p in OUT.iterdir()),"elapsed_seconds":round(time.perf_counter()-started,2)}
    (OUT/"phase2_receipt.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(receipt,ensure_ascii=False),flush=True)


if __name__=="__main__": main()
