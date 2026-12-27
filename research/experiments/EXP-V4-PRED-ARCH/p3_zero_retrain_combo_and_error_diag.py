"""P3 六个 Live 窗的零训练固定组合、互补性和在线选择器诊断。"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
MAIN = Path(r"D:\euro_football_pipeline")
LIVE = MAIN / "artifacts/m4_pred_arch/p3_runs/big5_live"
CHARTS = MAIN / "artifacts/m4_pred_arch/charts_live_v2"
CSV = ROOT / "research/experiments/EXP-V4-PRED-ARCH/receipts/live_chart_data_v2"
OUT = ROOT / "research/experiments/EXP-V4-PRED-ARCH/receipts/p3_live_zero_retrain_combo_summary.json"
WINDOWS = ("2023-24_2023-09", "2023-24_2023-11", "2024-25_2025-02", "2024-25_2025-03", "2025-26_2025-10", "2025-26_2025-11")
ARMS = ("A", "A+L_eq", "A80+L20", "S_blend50", "S_blend50_L20_all", "Dom_A80L20_S50")
REFS = ("DUAL_eq_ref", "V3.4_J1_ref")
P = ("p_loss", "p_half_loss", "p_push", "p_half_win", "p_win")
STATES = np.array([-1., -.5, 0., .5, 1.])
COLORS = ["#245B8F", "#E07A2D", "#4C956C", "#7A68A6", "#D1495B", "#2A9D8F", "#606060"]
plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False, "figure.dpi": 120})


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def safe(v):
    if isinstance(v, dict): return {str(k): safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [safe(x) for x in v]
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating, float)): return float(v) if np.isfinite(v) else None
    if isinstance(v, (np.bool_,)): return bool(v)
    if isinstance(v, pd.Timestamp): return v.isoformat()
    return v


def ic(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    return float(spearmanr(x[ok], y[ok]).statistic) if ok.sum() > 2 and np.std(x[ok]) and np.std(y[ok]) else None


def corr(x, y, kind="pearson"):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0: return None
    return float((pearsonr if kind == "pearson" else spearmanr)(x[ok], y[ok]).statistic)


def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1); out = 0.
    for i in range(bins):
        m = (p >= edges[i]) & ((p < edges[i + 1]) if i < bins - 1 else (p <= edges[i + 1]))
        if m.any(): out += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(out)


def water(unit, odds):
    return np.where(unit > 0, unit * odds, unit)


def day_col(df):
    return pd.to_datetime(df.kickoff_utc, utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).sub(pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d")


def top(df, pct=.25, gate=None):
    x = df.copy()
    if gate is not None: x = x[x.hk_odds >= gate]
    x = x.sort_values(["ev_unit", "match_id", "market", "side", "line"], ascending=[False, True, True, True, True], kind="mergesort").drop_duplicates("match_id")
    n = int(math.ceil(df.match_id.nunique() * pct))
    return x.head(n).copy()


def path_metrics(x):
    x = x.sort_values(["kickoff_utc", "match_id", "market", "side", "line"], kind="mergesort").copy()
    d = x.assign(day=day_col(x)).groupby("day", sort=True).water.sum()
    cum = d.cumsum(); dd = cum - cum.cummax(); streak = best = 0
    for z in x.unit.to_numpy(float):
        streak = streak + 1 if z < 0 else 0; best = max(best, streak)
    return {"n": int(len(x)), "nonloss_rate": float((x.unit >= 0).mean()) if len(x) else 0., "hit_rate": float((x.unit > 0).mean()) if len(x) else 0., "unit_total": float(x.unit.sum()), "unit_per_pick": float(x.unit.mean()) if len(x) else 0., "water_per_pick": float(x.water.mean()) if len(x) else 0., "water_total": float(x.water.sum()), "maxdd_w": float(-dd.min()) if len(dd) else 0., "longest_losing_streak": int(best), "p95_daily_loss": float((-d).clip(lower=0).quantile(.95)) if len(d) else 0., "p99_daily_loss": float((-d).clip(lower=0).quantile(.99)) if len(d) else 0.}


def legal_mask(df):
    return df[[f"_legal_{i}" for i in range(5)]].to_numpy(bool)


def metrics(df):
    q = df[list(P)].to_numpy(float); unit = df.unit.to_numpy(float); yi = np.argmin(abs(unit[:, None] - STATES[None, :]), axis=1)
    y = df.y_unb.to_numpy(int); pu = df.prob_unb.to_numpy(float)
    ll = -np.log(np.clip(q[np.arange(len(q)), yi], 1e-15, 1)).mean()
    cdf = np.cumsum(q, axis=1)[:, :4]; cy = np.cumsum(np.eye(5)[yi], axis=1)[:, :4]
    illegal = float(np.max(np.where(legal_mask(df), 0., q), initial=0.))
    return {"five_state_logloss": float(ll), "five_state_rps": float(np.mean(np.sum((cdf-cy)**2, axis=1))/4), "nonloss_logloss": float(-np.mean(y*np.log(np.clip(pu, 1e-15, 1))+(1-y)*np.log(np.clip(1-pu, 1e-15, 1)))), "nonloss_brier": float(np.mean((pu-y)**2)), "nonloss_ece_10": ece(pu, y), "max_illegal_mass": illegal, "max_sum_err": float(np.max(abs(q.sum(axis=1)-1))), "ic": ic(df.ev_unit, unit)}


def bootstrap_delta(a, b, metric, pct=.25, B=2000, seed=42):
    # 按每窗连续销售日的 7 日块抽样，返回 b-a 的区间与双侧符号检验概率。
    cols=["window_id", "match_id", "kickoff_utc", "unit", "hk_odds", "water", "ev_unit", "market", "side", "line", *P]
    x = a[cols].copy(); z = b[cols].copy()
    if metric == "water": x=top(x,pct); z=top(z,pct)
    for frame,arm in ((x,"a"),(z,"b")):
        if metric == "ll":
            q=frame[list(P)].to_numpy(float); yi=np.argmin(abs(frame.unit.to_numpy()[:,None]-STATES[None,:]),axis=1); frame["value"]=-np.log(np.clip(q[np.arange(len(q)),yi],1e-15,1))
        else: frame["value"]=frame.water.to_numpy(float)
        frame["arm"]=arm; frame["day"]=day_col(frame)
    d=pd.concat([x,z],ignore_index=True)
    rng=np.random.default_rng(seed); blocks=[]
    for _,g in d.groupby("window_id",sort=False):
        days=sorted(g.day.unique())
        for i in range(max(1,len(days)-6)):
            use=set(days[i:i+7]); blocks.append(g[g.day.isin(use)].groupby("arm").value.agg(["sum","count"]))
    # 抽取同一组窗块配对；只重采样预先计算的七日块充分统计量。
    vals=np.empty(B)
    for i in range(B):
        totals={"a":[0.,0.],"b":[0.,0.]}
        for block in (blocks[int(rng.integers(len(blocks)))] for _ in range(max(1,math.ceil(len(blocks)/2)))):
            for arm,row in block.iterrows(): totals[arm][0]+=row["sum"]; totals[arm][1]+=row["count"]
        va=totals["a"][0]/max(1,totals["a"][1]); vb=totals["b"][0]/max(1,totals["b"][1]); vals[i]=vb-va
    obs=float(z.value.mean()-x.value.mean()); lo,hi=np.quantile(vals,[.025,.975]); null=vals-vals.mean(); p=float(min(1.,2*min((1+(null<=-abs(obs)).sum())/(B+1),(1+(null>=abs(obs)).sum())/(B+1))))
    return {"delta_b_minus_a":obs,"ci95_low":float(lo),"ci95_high":float(hi),"p_two_sided":p}


def main():
    start=time.perf_counter(); print("[0/6] 固定输入与零训练约束",flush=True)
    # 依赖 PYTHONPATH 包含只读主仓路径，避免脚本内修改 sys.path 触发架构棘轮。
    from scripts import kaggle_m3_batch4_runner as b4
    from scripts import kaggle_m3_six_cell_map as base_runner
    from products.settlement import five_state_geometry
    p3dir=ROOT/"research/experiments/EXP-V4-PRED-ARCH"; receipt={"protocol":{"windows":list(WINDOWS),"n_rows_expected":37376,"zero_new_fits":True,"fixed_combinations":list(ARMS),"no_2026_27":True,"non_contiguous_six_window_caveat":"只覆盖指定的六个非连续代表窗；选择器成熟历史仅在这些窗内逐波积累，不代表 31 窗自然单量。"}}
    pieces={}; loaded=0
    for i,w in enumerate(WINDOWS,1):
        pieces[w]={}
        for arm in ("A","N","D","C","S_replace","S_blend50","L"):
            d=pd.read_parquet(LIVE/w/f"{arm}.parquet"); d["match_id"]=pd.to_numeric(d.match_id,errors="raise").to_numpy(dtype=np.int64); d["window_id"]=w
            pieces[w][arm]=d; loaded+=len(d)
        print(f"[{i}/6] {w} 已读 A/L/S OOF，{len(pieces[w]['A'])} 行 | {time.perf_counter()-start:.1f}s",flush=True)
    base=pd.concat([pieces[w]["A"] for w in WINDOWS],ignore_index=True)
    if len(base)!=37376: raise ValueError(f"6-window rows mismatch: {len(base)}")
    # 融合仅按固定权重；每臂各行非法态严格置零并归一化。
    _,_,base_bits=five_state_geometry(base[["kind","side","line","is_star"]].copy())
    base_mask=np.column_stack([((base_bits>>j)&1).astype(bool) for j in range(5)])
    for j in range(5): base[f"_legal_{j}"]=base_mask[:,j]
    frames={}
    for arm in ("A","N","D","C","S_replace","S_blend50","L"):
        frames[arm]=pd.concat([pieces[w][arm] for w in WINDOWS],ignore_index=True)
        for j in range(5): frames[arm][f"_legal_{j}"]=base_mask[:,j]
    for name, spec in {"A+L_eq":("A","L",.5),"A80+L20":("A","L",.8),"S_blend50_L20_all":("S_blend50","L",.8)}.items():
        l,r,w=spec; df=frames[l].copy(); a=frames[l][list(P)].to_numpy(float); b=frames[r][list(P)].to_numpy(float); mask=(a>0)|(b>0); q=w*a+(1-w)*b; q[~mask]=0.; q/=q.sum(axis=1,keepdims=True); df.loc[:,list(P)]=q; df["prob_unb"]=q[:,2:].sum(axis=1); df["ev_unit"]=q@STATES; frames[name]=df
    dom=frames["A"].copy(); aa=frames["A"][list(P)].to_numpy(float); ll=frames["L"][list(P)].to_numpy(float); ss=frames["S_blend50"][list(P)].to_numpy(float); card=dom.mcat.eq("card").to_numpy(); q=.8*aa+.2*ll; q[~((aa>0)|(ll>0)|(ss>0))]=0.; q[~card]/=q[~card].sum(axis=1,keepdims=True); q[card]=ss[card]; dom.loc[:,list(P)]=q; dom["prob_unb"]=q[:,2:].sum(axis=1); dom["ev_unit"]=q@STATES; frames["Dom_A80L20_S50"]=dom
    dom_card_diff=float(np.max(np.abs(q[card]-ss[card]),initial=0.))
    if dom_card_diff != 0.0: raise ValueError(f"Dom card probabilities must equal S_blend50 exactly: {dom_card_diff}")
    # 由 54F 训练底表精确重建 B04_B 理论先验并按 opportunity 键对齐。
    raw=pd.read_parquet(MAIN/"artifacts/m3_final_val/t20_pack/big5_live_dev_clean.parquet"); raw["match_id"]=pd.to_numeric(raw.match_id,errors="raise").to_numpy(dtype=np.int64)
    prepared=base_runner.prepare(raw,"big5_live",base_runner.load_config(),allow_m008_floor_proxy=True)
    prior_frame=b4.enrich(b4.contract_quotes(prepared),"B04_B")
    mp=list(b4.MP); prior_keys=[c for c in ("match_id","market","side","line") if c in prior_frame]
    if not set(["match_id","market","side","line",*mp]).issubset(prior_frame.columns): raise ValueError("B04_B prior source schema mismatch")
    pr=prior_frame[["match_id","market","side","line",*mp]].copy(); pr["line"]=pd.to_numeric(pr.line).round(6); pr["match_id"]=pr.match_id.to_numpy(dtype=np.int64)
    basekeys=base[["match_id","market","side","line"]].copy(); basekeys["line"]=basekeys.line.round(6)
    matched=basekeys.merge(pr,on=["match_id","market","side","line"],how="left",validate="one_to_one")
    if matched[mp].isna().any().any(): raise ValueError(f"unmatched theoretical prior rows: {int(matched[mp].isna().any(axis=1).sum())}")
    prior=matched[mp].to_numpy(float); masks=base_mask
    prior[~masks]=0.; prior/=prior.sum(axis=1,keepdims=True)
    for alpha in (.05,.10,.15,.20,.30):
        q=(1-alpha)*frames["A"][list(P)].to_numpy(float)+alpha*prior; q[~masks]=0.; q/=q.sum(axis=1,keepdims=True); df=frames["A"].copy(); df.loc[:,list(P)]=q; df["prob_unb"]=q[:,2:].sum(axis=1); df["ev_unit"]=q@STATES; frames[f"prior_alpha_{alpha:.2f}"]=df
    print(f"[2/6] 固定组合与先验收缩完成，base={len(base)}，训练调用=0 | {time.perf_counter()-start:.1f}s",flush=True)
    # 结果指标、市场能力与裸 Top-K。
    result={"protocol":receipt["protocol"],"metrics":{},"by_market":{},"prior_shrinkage":{},"paired_tests":{},"policy":{},"complementarity":{},"overlap":{},"zero_fit_ledger":{"new_fits":0,"used_precomputed_arms":["A","L","S_blend50"]},"Dom_A80L20_S50_card_max_abs_diff":dom_card_diff}
    for arm,df in frames.items():
        df=df.copy(); df["water"]=water(df.unit.to_numpy(float),df.hk_odds.to_numpy(float)); frames[arm]=df
        if arm.startswith("prior_alpha_"): continue
        met=metrics(df)
        if met["max_illegal_mass"]!=0. or met["max_sum_err"]>=1e-12: raise ValueError(f"legal five-state blend contract failed: {arm} {met}")
        met["top25"]=path_metrics(top(df)); result["metrics"][arm]=met
        result["by_market"][arm]={}
        for m in ("goal","corner","card"):
            z=df[df.mcat.eq(m)].copy(); result["by_market"][arm][m]={**metrics(z),"top5_ic":ic(z.nlargest(max(1,math.ceil(len(z)*.05)),"ev_unit").ev_unit,z.nlargest(max(1,math.ceil(len(z)*.05)),"ev_unit").unit)}
    for a in (.05,.10,.15,.20,.30):
        arm=f"prior_alpha_{a:.2f}"; df=frames[arm]; sm=metrics(df)
        if sm["max_illegal_mass"]!=0. or sm["max_sum_err"]>=1e-12: raise ValueError(f"prior shrink illegal mass: {arm}")
        result["prior_shrinkage"][f"{a:.2f}"]={**sm,"top25":path_metrics(top(df))}
    # 由已落盘局部专家等价反解并回算，验证 S_blend50 的精确固定平均。
    sA=frames["A"][list(P)].to_numpy(float); sBlend=frames["S_blend50"][list(P)].to_numpy(float); sExpert=frames["S_replace"][list(P)].to_numpy(float); sCard=frames["A"].mcat.eq("card").to_numpy(); expert=sExpert[sCard]
    parity=.5*sA[sCard]+.5*expert; parity/=parity.sum(axis=1,keepdims=True)
    result["S_blend50_max_abs_reconstruction_diff"]=float(np.max(np.abs(parity-sBlend[sCard]),initial=0.))
    # selectors loaded from authoritative main-repo file, without source edits/copies.
    policy_path=MAIN/"products/policy.py"; spec=importlib.util.spec_from_file_location("v4_policy_authoritative_readonly",policy_path); policy=importlib.util.module_from_spec(spec); sys.modules[spec.name]=policy; spec.loader.exec_module(policy)
    result["policy_py_sha256"]=hashlib.sha256(policy_path.read_bytes()).hexdigest()
    policy_selected={}
    dualpath=ROOT/"artifacts/m3_v34_h2h/cache/v4_live_t20_dual_oof.parquet"; dual=pd.read_parquet(dualpath); dual["match_id"]=pd.to_numeric(dual.match_id,errors="raise").to_numpy(dtype=np.int64); dual=dual[dual.season.isin(["2023-24","2024-25","2025-26"])].copy()
    if "market" not in dual and "market_key" in dual: dual=dual.rename(columns={"market_key":"market"})
    if "side" not in dual and "side_tag" in dual: dual=dual.rename(columns={"side_tag":"side"})
    keys=["match_id","market","side","line"]; dual["line"]=dual.line.round(6); basekey=base[keys].copy(); basekey["line"]=basekey.line.round(6); dual=dual.merge(basekey.assign(_in=True),on=keys,how="inner",validate="one_to_one"); dual["window_id"]=dual.season.astype(str)+"_"+pd.to_datetime(dual.kickoff_utc,utc=True).dt.strftime("%Y-%m")
    # Exact row alignment by keys against selected six-window base.
    sel=base[keys+["window_id"]].copy(); sel["line"]=sel.line.round(6); dual=dual.merge(sel,on=keys,how="inner",suffixes=("","_live"),validate="one_to_one"); dual["window_id"]=dual.window_id_live; dual=dual.drop(columns=["window_id_live"])
    if len(dual)!=37376: raise ValueError(f"DUAL exact 6-window alignment failed: {len(dual)}")
    dual["prob_unb"]=dual[["p_push","p_half_win","p_win"]].sum(axis=1)
    _,_,dual_bits=five_state_geometry(dual[["kind","side","line","is_star"]].copy())
    dual_mask=np.column_stack([((dual_bits>>j)&1).astype(bool) for j in range(5)])
    for j in range(5): dual[f"_legal_{j}"]=dual_mask[:,j]
    # V3.4 external ref aligns independently and carries ranking only.
    vpath=ROOT/"artifacts/m3_v34_h2h/cache/v34_live_j1_full_oof.parquet"; v34=pd.read_parquet(vpath); v34["match_id"]=pd.to_numeric(v34.match_id,errors="raise").to_numpy(dtype=np.int64); v34=v34[v34.season.isin(["2023-24","2024-25","2025-26"])].copy(); v34=v34.drop(columns=["market"]) if "market" in v34 else v34; v34=v34.rename(columns={"market_key":"market","side_tag":"side","v34_score_zpen":"ev_unit"}); v34["line"]=v34.line.round(6); v34=v34.merge(sel,on=keys,how="inner",suffixes=("","_live"),validate="one_to_one"); v34["window_id"]=v34.window_id_live; v34=v34.drop(columns=["window_id_live"]); v34["water"]=v34.water if "water" in v34 else water(v34.unit,v34.hk_odds)
    # p4 rows top and season stats, all chosen N=ceil(unique matches*25%)=262.
    for arm in (*ARMS,"N","D","C","S_replace","L"):
        frames[arm]["water"]=water(frames[arm].unit,frames[arm].hk_odds)
    result["external_refs"]={"DUAL_eq_ref":{"label":"5-seed LGBM+XGB V4 研究产品基准","metrics":metrics(dual.rename(columns={"p_loss":"p_loss","p_half_loss":"p_half_loss","p_push":"p_push","p_half_win":"p_half_win","p_win":"p_win"}))},"V3.4_J1_ref":{"label":"J1-proxy, not strict T-20","metrics":{"ranking_ic":ic(v34.ev_unit,v34.unit),"top25":path_metrics(top(v34))}}}
    for pct in (.25,.15,.10):
        for arm in ARMS:
            result.setdefault("equal_budget",{}).setdefault(f"top{int(pct*100)}",{})[arm]=path_metrics(top(frames[arm],pct))
    for gate in (.76,.60):
        for arm in ARMS: result.setdefault("equal_budget",{}).setdefault(f"gate{int(gate*100)}_top25",{})[arm]=path_metrics(top(frames[arm],.25,gate))
    # 市场域内外部排序与概率指标，selector 按两套独立固定合同逐臂执行。
    dual["ev_unit"]=dual.ev_unit.astype(float); dual["water"]=dual.water.astype(float)
    timing=dual[keys+["decision_at","label_available_at","legal_mask"]].copy(); timing["line"]=timing.line.round(6)
    for arm in (*ARMS,"DUAL_eq_ref"):
        source=dual if arm=="DUAL_eq_ref" else frames[arm]
        cand=source.copy()
        if arm!="DUAL_eq_ref":
            cand["line"]=cand.line.round(6); cand=cand.merge(timing,on=keys,how="left",validate="one_to_one",suffixes=("","_timing"))
        cand["opportunity_key"]=(cand.match_id.astype("int64").astype(str)+"|"+cand.market.astype(str)+"|"+cand.side.astype(str)+"|"+cand.line.map(lambda v:f"{float(v):.4f}"))
        cand["eligible"]=True; cand["status"]="scheduled"; cand["legal_mask"]=True
        if "sales_day" not in cand: cand["sales_day"]=day_col(cand)
        if "decision_at" not in cand: raise ValueError("aligned DUAL lacks decision_at")
        if "label_available_at" not in cand: raise ValueError("aligned DUAL lacks label_available_at")
        for mode_name,params in (("mature_only",dict(mode="live_wave",history_maturity="mature_only",history_scope="expanding",history_unit="wave_fixture_best",history_ev_floor=.02,ev_min=.02,q25_mode="prior_positive_ev_q25",q_quantile=.25,history_water_min=.60,exec_water_min=.60,cap=5,hard_cap=5,warmup_action="ev_only")),("fixed_gate",dict(mode="live_wave",q25_mode="disabled",ev_min=.04,exec_water_min=.76,cap=5,hard_cap=5))):
            selected,meta=policy.select_v4_online(cand.copy(),history=None,model_id=arm,**params)
            selected=selected.copy(); selected["water"]=water(selected.unit.to_numpy(float),selected.hk_odds.to_numpy(float)); stat=path_metrics(selected)
            policy_selected[(mode_name,arm)]=selected
            first=pd.DataFrame(meta.get("waves",[]));
            if len(first):
                first=first.sort_values("decision_at").groupby("sales_day",sort=True).head(1); stat["first_wave_exhaustion_rate"]=float(first.remaining_after.eq(0).mean())
            else: stat["first_wave_exhaustion_rate"]=0.
            stat["market_share"]=selected.market.value_counts(normalize=True).to_dict() if len(selected) else {}
            result["policy"].setdefault(mode_name,{})[arm]={"metrics":stat,"waves":safe(meta.get("waves",[]))}
    # 固定组合对 A 的 Bootstrap；探索性五组校正按指标各自 Holm/BH。
    tests=[]
    for arm in ARMS[1:]:
        for metric in ("ll","water"):
            stat=bootstrap_delta(frames["A"],frames[arm],metric); tests.append({"comparison":f"{arm} vs A","metric":metric,**stat})
    for left,right in (("Dom_A80L20_S50","S_blend50"),("S_blend50_L20_all","S_blend50"),("A80+L20","A+L_eq")):
        for metric in ("ll","water"): tests.append({"comparison":f"{left} vs {right}","metric":metric,**bootstrap_delta(frames[right],frames[left],metric)})
    for metric in ("ll","water"):
        group=[i for i,x in enumerate(tests) if x["metric"]==metric]; ps=np.array([tests[i]["p_two_sided"] for i in group]); order=np.argsort(ps); h=np.empty(len(ps)); running=0.
        for rank,idx in enumerate(order): running=max(running,(len(ps)-rank)*ps[idx]); h[idx]=min(1.,running)
        bo=np.argsort(ps); bhv=np.minimum.accumulate((ps[bo]*len(ps)/np.arange(1,len(ps)+1))[::-1])[::-1]; bh=np.empty(len(ps)); bh[bo]=np.minimum(1.,bhv)
        for j,ix in enumerate(group): tests[ix]["p_holm"]=float(h[j]); tests[ix]["p_bh"]=float(bh[j])
    result["paired_tests"]=tests
    result["prior_shrinkage_paired_vs_blends"]={}
    for alpha in (.05,.10,.15,.20,.30):
        arm=f"prior_alpha_{alpha:.2f}"; result["prior_shrinkage_paired_vs_blends"][f"{alpha:.2f}"]={}
        for blend in ("A+L_eq","A80+L20"):
            result["prior_shrinkage_paired_vs_blends"][f"{alpha:.2f}"][blend]={"five_state_logloss":bootstrap_delta(frames[blend],frames[arm],"ll"),"bare_top25_water_per_pick":bootstrap_delta(frames[blend],frames[arm],"water")}
    # 互补残差、独立增量回归和尖端重叠。
    A=frames["A"]; L=frames["L"]; S=frames["S_blend50"]; y=A.unit.to_numpy(float); yb=A.y_unb.to_numpy(float)
    def resid(d): return d[list(P)].to_numpy(float)-np.eye(5)[np.argmin(abs(y[:,None]-STATES[None,:]),axis=1)]
    result["complementarity"]={"probability_residual_pearson":{"L_vs_A":corr(resid(L).ravel(),resid(A).ravel()),"S_vs_A":corr(resid(S).ravel(),resid(A).ravel())},"cross_entropy_contribution_pearson":{"L_vs_A":corr(-np.log(np.clip(L[list(P)].to_numpy()[np.arange(len(y)),np.argmin(abs(y[:,None]-STATES[None,:]),axis=1)],1e-15,1)),-np.log(np.clip(A[list(P)].to_numpy()[np.arange(len(y)),np.argmin(abs(y[:,None]-STATES[None,:]),axis=1)],1e-15,1)))},"unb_residual_pearson":{"L_vs_A":corr(L.prob_unb-yb,A.prob_unb-yb)},"incremental":{}}
    deltaL=L.ev_unit.to_numpy()-A.ev_unit.to_numpy(); deltaS=S.ev_unit.to_numpy()-A.ev_unit.to_numpy(); trueerr=y-A.ev_unit.to_numpy(); dpu=L.prob_unb.to_numpy()-A.prob_unb.to_numpy(); true_unb=yb-A.prob_unb.to_numpy()
    for key,mask in {"all":np.ones(len(A),bool),"goal":A.mcat.eq("goal").to_numpy(),"corner":A.mcat.eq("corner").to_numpy(),"card":A.mcat.eq("card").to_numpy(),"top25":A.index.isin(top(A).index)}.items():
        x=deltaS if key=="card" else deltaL; m=mask if key!="card" else mask
        result["complementarity"]["incremental"][key]={"EV_delta_vs_true_error_pearson":corr(x[m],trueerr[m]),"EV_delta_vs_true_error_spearman":corr(x[m],trueerr[m],"spearman"),"slope":float(np.polyfit(x[m],trueerr[m],1)[0]) if m.sum()>2 and np.std(x[m]) else None,"unb_delta_vs_true_error_pearson":corr(dpu[m],true_unb[m])}
    yi=np.argmin(abs(y[:,None]-STATES[None,:]),axis=1)
    result["complementarity"]["cross_entropy_contribution_pearson"]["S_vs_A_card"]=corr(-np.log(np.clip(S[list(P)].to_numpy()[np.arange(len(y)),yi],1e-15,1))[A.mcat.eq("card")],-np.log(np.clip(A[list(P)].to_numpy()[np.arange(len(y)),yi],1e-15,1))[A.mcat.eq("card")])
    result["complementarity"]["residual_by_market"]={}
    for m in ("goal","corner","card"):
        mask=A.mcat.eq(m).to_numpy(); result["complementarity"]["residual_by_market"][m]={"L1_vector_corr":corr(resid(L)[mask].ravel(),resid(A)[mask].ravel()),"L2_vector_corr":corr(resid(L)[mask,2:].ravel(),resid(A)[mask,2:].ravel()),"nonloss_residual_corr":corr((L.prob_unb-yb)[mask],(A.prob_unb-yb)[mask])}
    result["tail_deciles"]={}
    for arm in ("A","A+L_eq","S_blend50","Dom_A80L20_S50","DUAL_eq_ref"):
        d=(dual if arm=="DUAL_eq_ref" else frames[arm]).copy(); d["decile"]=pd.qcut(d.ev_unit.rank(method="first"),10,labels=False)
        result["tail_deciles"][arm]=[{"decile":int(k)+1,"mean_unit":float(g.unit.mean()),"nonloss_rate":float((g.unit>=0).mean()),"water_per_pick":float(g.water.mean())} for k,g in d.groupby("decile",sort=True)]
    for gate_name,gate in (("bare",None),("gate76",.76)):
        for left,right in (("A","L"),("A","S_blend50"),("A","D"),("A","Dom_A80L20_S50"),("S_blend50","Dom_A80L20_S50")):
            aa=top(frames[left],.25,gate); bb=top(frames[right],.25,gate)
            ka=set(zip(aa.match_id,aa.market,aa.side,aa.line.round(4))); kb=set(zip(bb.match_id,bb.market,bb.side,bb.line.round(4))); common=ka&kb; onlya=ka-kb; onlyb=kb-ka
            def subset(keys,frame): return frame[[tuple(r) in keys for r in zip(frame.match_id,frame.market,frame.side,frame.line.round(4))]]
            ca=subset(common,aa); oa=subset(onlya,aa); ob=subset(onlyb,bb)
            result["overlap"][f"{gate_name}_{left}_vs_{right}"]={"jaccard":len(common)/len(ka|kb) if ka|kb else None,"common":path_metrics(ca),"only_A":path_metrics(oa),"only_B":path_metrics(ob),"common_wrong":int((ca.unit<0).sum()),"A_wrong_B_right":int((oa.unit<0).sum()),"B_wrong_A_right":int((ob.unit<0).sum())}
    # Compact CSV source data for the 12 fixed plots.
    CSV.mkdir(parents=True,exist_ok=True); rows=[]
    for arm,df in frames.items():
        df=df.copy(); df["water"]=water(df.unit,df.hk_odds)
        for m in ("all","goal","corner","card"):
            z=df if m=="all" else df[df.mcat.eq(m)]
            rows.append({"arm":arm,"market":m,"n":len(z),"ll":metrics(z)["five_state_logloss"],"rps":metrics(z)["five_state_rps"],"ic":ic(z.ev_unit,z.unit),"top25_water_per_pick":top(z).water.mean() if len(z) else None,"nonloss_rate":float((z.unit>=0).mean()),"water_total":float(z.water.sum())})
    pd.DataFrame(rows).to_csv(CSV/"combo_metrics.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(tests).to_csv(CSV/"paired_bootstrap.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame([{"alpha":float(a),**v} for a,v in result["prior_shrinkage"].items()]).to_csv(CSV/"prior_shrinkage.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame([{"arm":a,**row} for a,items in result["tail_deciles"].items() for row in items]).to_csv(CSV/"tail_deciles.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame([{"alpha":a,"blend":b,"metric":m,**stat} for a,items in result["prior_shrinkage_paired_vs_blends"].items() for b,metrics0 in items.items() for m,stat in metrics0.items()]).to_csv(CSV/"prior_blend_bootstrap.csv",index=False,encoding="utf-8-sig")
    # Twelve figure files: each is generated from measured OOF, selector receipt or existing P4 sensitivity sources.
    CHARTS.mkdir(parents=True,exist_ok=True)
    def save(num,title,draw):
        fig,ax=plt.subplots(figsize=(10,6)); draw(fig,ax); fig.suptitle(title+"\n实测数据 | 6 非连续窗边界",fontsize=13); fig.tight_layout(rect=(0,0,1,.92)); fig.savefig(CHARTS/(f"{num:02d}_"+names[num-1]+".png"),dpi=300,bbox_inches="tight"); plt.close(fig)
    names=["prob_quality_vs_tail_ranking_pareto","nonloss_volume_risk_pareto","paired_delta_forest_combos","market_capability_heatmap","seasonal_stability_3seasons","error_corr_and_orthogonal_complementarity","top25_overlap_and_complementarity_sources","reliability_and_prior_shrinkage","tail_decile_monotonicity","cum_water_and_drawdown_fixed","perturb_missing_robustness_v2","capability_vs_complexity_and_roadmap"]
    labels=[*ARMS,"DUAL_eq_ref"]
    def scatter(fig,ax):
        for a in labels:
            d=dual if a=="DUAL_eq_ref" else frames[a]; ax.scatter(metrics(d)["five_state_logloss"],top(d).water.mean(),s=60,label=a)
        for alpha,d in [(k,frames[f"prior_alpha_{float(k):.2f}"]) for k in result["prior_shrinkage"]]: ax.scatter(metrics(d)["five_state_logloss"],top(d).water.mean(),marker="x",c="black"); ax.annotate("α="+alpha,(metrics(d)["five_state_logloss"],top(d).water.mean()))
        ax.set_xlabel("5-State LogLoss ↓"); ax.set_ylabel("Bare Top-25% 实水/手 ↑"); ax.legend(fontsize=7)
    save(1,"概率质量与尖端排序 Pareto",scatter)
    def bubbles(fig,ax):
        allarms=[*ARMS,"DUAL_eq_ref","V3.4_J1_ref"]
        for a in allarms:
            d=v34 if a=="V3.4_J1_ref" else dual if a=="DUAL_eq_ref" else frames[a]; t=top(d); s=path_metrics(t); ax.scatter(len(d),s["nonloss_rate"],s=max(25,s["maxdd_w"]*25),label=a)
        ax.set_xlabel("候选行数"); ax.set_ylabel("Top-25% 不败率"); ax.legend(fontsize=7)
    save(2,"不败率—出单量—回撤 Pareto",bubbles)
    def forest(fig,ax):
        ax.remove(); left,right=fig.subplots(1,2)
        for target,metric,label in ((left,"ll","5-State LL 增量"),(right,"water","Top-25% 实水/手增量")):
            ts=[x for x in tests if x["comparison"].endswith("vs A") and x["metric"]==metric]
            for i,x in enumerate(ts): target.plot([x["ci95_low"],x["ci95_high"]],[i,i],lw=3); target.scatter(x["delta_b_minus_a"],i); target.text(x["ci95_high"],i,f" pH={x['p_holm']:.3f}",fontsize=8)
            target.axvline(0,c="black",lw=1); target.set_yticks(range(len(ts)),[x["comparison"] for x in ts]); target.set_xlabel(label)
    save(3,"固定组合配对增量森林图",forest)
    def heat(fig,ax):
        arr=np.array([[result["by_market"][a][m]["five_state_logloss"]-result["by_market"]["A"][m]["five_state_logloss"],result["by_market"][a][m]["ic"],result["by_market"][a][m]["top5_ic"]] for a in ARMS for m in ("goal","corner","card")]).reshape(len(ARMS),3,3).transpose(1,0,2).reshape(9,len(ARMS)); ax.imshow(arr,aspect="auto",cmap="coolwarm"); ax.set_xticks(range(len(ARMS)),ARMS,rotation=45,ha="right"); ax.set_yticks(range(9),[f"{m} {met}" for m in ("goal","corner","card") for met in ("LL delta vs A","IC","Top5 IC")])
    save(4,"分市场能力热力图",heat)
    def season(fig,ax):
        ax.remove(); axs=fig.subplots(1,3)
        for a in ARMS:
            d=frames[a]; ics=[]; unb=[]; waters=[]
            for season in ("2023-24","2024-25","2025-26"):
                z=d[d.season.eq(season)]; ics.append(ic(z.ev_unit,z.unit)); t=top(z); unb.append((t.unit>=0).mean()); waters.append(t.water.mean())
            axs[0].plot(["23-24","24-25","25-26"],ics,marker="o",label=a); axs[1].plot(["23-24","24-25","25-26"],unb,marker="o",label=a); axs[2].plot(["23-24","24-25","25-26"],waters,marker="o",label=a)
        for a,title in zip(axs,("全池 IC","Bare Top-25% 不败率","Bare Top-25% 实水/手")): a.set_title(title); a.tick_params(axis="x",rotation=30)
        axs[-1].legend(fontsize=6)
    save(5,"分季 IC 稳定性",season)
    def corrplot(fig,ax):
        keys=["all","goal","corner","card","top25"]; vals=[result["complementarity"]["incremental"][k]["EV_delta_vs_true_error_pearson"] or 0 for k in keys]; ax.bar(keys,vals); ax.axhline(0,c="black",lw=1); ax.set_ylabel("增量 EV 与真实误差 Pearson")
        ax.text(.02,.98,f"A/L EV Pearson={corr(A.ev_unit,L.ev_unit):.3f}\nA/L 不败残差 Pearson={corr(A.prob_unb-A.y_unb,L.prob_unb-L.y_unb):.3f}",transform=ax.transAxes,va="top",fontsize=9)
    save(6,"误差相关与正交互补",corrplot)
    def overlapplot(fig,ax):
        keys=list(result["overlap"]); ax.bar(keys,[result["overlap"][k]["common"]["water_per_pick"] for k in keys],label="共同选单"); ax.bar(keys,[result["overlap"][k]["only_B"]["water_per_pick"] for k in keys],alpha=.7,label="仅 B"); ax.tick_params(axis="x",rotation=35); ax.legend()
    save(7,"Top-25 重叠与互补来源",overlapplot)
    def reliability(fig,ax):
        ax.remove(); left,right=fig.subplots(1,2)
        for a in ("A","A+L_eq","A80+L20"):
            d=frames[a]; bins=np.linspace(0,1,11); px=[]; py=[]
            for lo,hi in zip(bins[:-1],bins[1:]):
                z=d[(d.prob_unb>=lo)&(d.prob_unb<hi)];
                if len(z): px.append(z.prob_unb.mean()); py.append(z.y_unb.mean())
            left.plot(px,py,marker="o",label=f"{a} ECE={metrics(d)['nonloss_ece_10']:.3f}")
        left.plot([0,1],[0,1],"--",c="gray"); left.legend(fontsize=7); left.set_title("不败可靠性")
        alphas=[0.]+[float(x) for x in result["prior_shrinkage"]]
        lls=[result["metrics"]["A"]["five_state_logloss"]]+[result["prior_shrinkage"][f"{a:.2f}"]["five_state_logloss"] for a in alphas[1:]]
        waters=[result["metrics"]["A"]["top25"]["water_per_pick"]]+[result["prior_shrinkage"][f"{a:.2f}"]["top25"]["water_per_pick"] for a in alphas[1:]]
        right.plot(alphas,lls,marker="o",label="A→先验 LL"); right.axhline(result["metrics"]["A+L_eq"]["five_state_logloss"],ls="--",label="A+L_eq"); right.axhline(result["metrics"]["A80+L20"]["five_state_logloss"],ls=":",label="A80+L20"); right.set_ylabel("5-State LL"); right.legend(fontsize=7)
    save(8,"可靠性与先验收缩",reliability)
    def decile(fig,ax):
        for a in ("A","A+L_eq","S_blend50","Dom_A80L20_S50","DUAL_eq_ref"):
            z=result["tail_deciles"][a]; xx=[r["decile"] for r in z]; ax.plot(xx,[r["mean_unit"] for r in z],marker="o",label=f"{a} Unit"); ax.plot(xx,[r["nonloss_rate"] for r in z],ls=":",alpha=.6,label=f"{a} 不败"); ax.plot(xx,[r["water_per_pick"] for r in z],ls="--",alpha=.55,label=f"{a} 实水")
        ax.set_xlabel("EV 十分位（低→高）"); ax.set_ylabel("真实 Unit / 不败率"); ax.legend(fontsize=6,ncol=2)
    save(9,"EV 十分位单调性",decile)
    def curves(fig,ax):
        ax.remove(); ax,online=fig.subplots(1,2)
        for a in ARMS:
            t=top(frames[a]); d=t.assign(day=day_col(t)).groupby("day").water.sum().cumsum(); ax.plot(range(len(d)),d.values,label=a)
        ax.set_ylabel("累计实水"); ax.legend(fontsize=7)
        daily=t.assign(day=day_col(t)).groupby("day").water.sum().cumsum(); ax.fill_between(range(len(daily)),daily.cummax().to_numpy()-daily.to_numpy(),0,color="#d66",alpha=.14)
        for a in ("A","A+L_eq","S_blend50","Dom_A80L20_S50","DUAL_eq_ref"):
            t=policy_selected[("fixed_gate",a)]; d=t.assign(day=day_col(t)).groupby("day").water.sum().cumsum(); online.plot(range(len(d)),d.values,linestyle="--",label=a)
        online.set_ylabel("逐波累计实水"); online.legend(fontsize=7)
    save(10,"Bare Top-25% 累计实水与回撤",curves)
    def perturb(fig,ax):
        ax.remove(); left,right=fig.subplots(1,2); pfile=p3dir/"receipts/live_chart_data/perturb_curves.csv"; f=pd.read_csv(pfile) if pfile.exists() else pd.DataFrame()
        if len(f):
            for arm,g in f.groupby("arm"): left.plot(g.abs_delta,g.prob_mad,marker="o",label=arm)
        left.set_xlabel("盘口扰动幅度"); left.set_ylabel("概率 MAD"); left.legend(fontsize=6)
        mf=pd.read_csv(p3dir/"receipts/live_chart_data/missing_sensitivity.csv")
        if len(mf):
            for arm,g in mf.groupby("arm"): right.scatter(g.ev_unit_drift,g.prob_mad,label=arm,s=20)
        right.set_xlabel("5% 缺失 EV 漂移"); right.set_ylabel("概率 MAD"); right.legend(fontsize=6); right.set_title("S 仅 card 22% 局部受扰")
    save(11,"盘口微扰与缺失稳健性",perturb)
    def roadmap(fig,ax):
        ax.axis("off"); best=sorted(((a,result["metrics"][a]["five_state_logloss"],top(frames[a]).water.mean()) for a in ARMS),key=lambda z:z[1]); ax.text(.04,.88,"实测候选角色（6 窗，不作晋级结论）",fontsize=12,weight="bold"); ax.text(.05,.68,"\n".join(f"{a}: LL={ll:.4f}；Top25 实水/手={w:.3f}" for a,ll,w in best),fontsize=10); ax.text(.05,.08,"复杂度沿用已有 P3 receipt；本轮新增拟合 = 0",fontsize=10)
    save(12,"能力与复杂度路线看板",roadmap)
    # Add selector result tables and per-window policy outputs to chart sources.
    rows=[]
    for contract,models in result["policy"].items():
        for arm,doc in models.items(): rows.append({"contract":contract,"arm":arm,**doc["metrics"]})
    pd.DataFrame(rows).to_csv(CSV/"policy_diagnostics.csv",index=False,encoding="utf-8-sig")
    wave_path=LIVE/"p3_online_policy_waves.json"
    wave_doc={}; wave_counts={}
    for contract,arms in result["policy"].items():
        wave_doc[contract]={}
        for arm,entry in arms.items():
            wave_doc[contract][arm]=entry.pop("waves")
            wave_counts[(contract,arm)]=len(wave_doc[contract][arm])
    wave_bytes=json.dumps(safe(wave_doc),ensure_ascii=False,indent=2,allow_nan=False).encode("utf-8")
    wave_path.write_bytes(wave_bytes); wave_sha=hashlib.sha256(wave_bytes).hexdigest()
    for contract,arms in result["policy"].items():
        for arm,entry in arms.items():
            entry["waves_count"]=wave_counts[(contract,arm)]
            entry["waves_file_path"]=str(wave_path); entry["waves_file_sha256"]=wave_sha
    receipt={**result,"summary":{"A_logloss":result["metrics"]["A"]["five_state_logloss"],"A_plus_L_equal_logloss":result["metrics"]["A+L_eq"]["five_state_logloss"],"A80L20_logloss":result["metrics"]["A80+L20"]["five_state_logloss"],"A_top25_water_per_pick":result["metrics"]["A"]["top25"]["water_per_pick"],"S_blend50_top25_water_per_pick":result["metrics"]["S_blend50"]["top25"]["water_per_pick"],"policy_sha256":result["policy_py_sha256"]}}
    write(OUT,safe(receipt))
    print(f"[6/6] 回执、CSV 与 12 张 300 DPI 图完成 | {time.perf_counter()-start:.1f}s",flush=True)


if __name__ == "__main__":
    main()
