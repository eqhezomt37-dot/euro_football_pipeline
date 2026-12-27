"""RA0–RA6 regime drift audit; reads frozen OOF only and never fits a predictor."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
MAIN = Path(r"D:\euro_football_pipeline")
DATA = MAIN / "artifacts/m3_final_val/local_t20_lgbm/big5_live_B04_B_5state_init_score.parquet"
CLEAN = MAIN / "artifacts/m3_final_val/t20_pack/big5_live_dev_clean.parquet"
OUT = ROOT / "research/experiments/EXP-V4-PRED-ARCH/receipts"
CACHE = MAIN / "artifacts/m4_pred_arch/ra_cache"
CHARTS = MAIN / "artifacts/m4_pred_arch/charts_ra"
P = ["p_loss", "p_half_loss", "p_push", "p_half_win", "p_win"]
P42 = [f"p_{s}_seed_42" for s in ("loss", "half_loss", "push", "half_win", "win")]
P5 = [[f"p_{s}_seed_{seed}" for s in ("loss", "half_loss", "push", "half_win", "win")] for seed in (42, 2024, 7, 100, 2025)]
UNITS = np.array([-1., -.5, 0., .5, 1.])
plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False})


def safe(x):
    if isinstance(x, dict): return {str(k): safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [safe(v) for v in x]
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating, float)): return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.bool_,)): return bool(x)
    if isinstance(x, pd.Timestamp): return x.isoformat()
    return x


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(safe(obj), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""): h.update(block)
    return h.hexdigest()


def ece(p, y, bins=10):
    out = 0.
    for edges in np.linspace(0, 1, bins + 1)[:-1]:
        pass
    cuts = np.linspace(0, 1, bins + 1)
    for i in range(bins):
        m = (p >= cuts[i]) & ((p < cuts[i + 1]) if i < bins - 1 else (p <= cuts[i + 1]))
        if m.any(): out += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(out)


def score(d, cols):
    q = d[cols].to_numpy(float); yidx = np.argmin(np.abs(d.unit.to_numpy(float)[:, None] - UNITS), axis=1)
    q = np.clip(q, 1e-15, 1.)
    one = np.eye(5)[yidx]
    cdf, cy = np.cumsum(q, axis=1)[:, :4], np.cumsum(one, axis=1)[:, :4]
    pu, yu = q[:, 2:].sum(axis=1), (d.y_unb.to_numpy(float) > .5).astype(float)
    return {"n": len(d), "five_state_logloss": float(-np.log(q[np.arange(len(q)), yidx]).mean()),
            "rps": float(np.mean(np.sum((cdf-cy)**2, axis=1)/4)), "brier_unb": float(np.mean((pu-yu)**2)),
            "ece_unb_10": ece(pu, yu), "mean_actual_unit": float(d.unit.mean()),
            "mean_ev_unit": float((q @ UNITS).mean()), "mean_actual_minus_ev": float(d.unit.mean()-(q @ UNITS).mean())}


def score_probabilities(d, probabilities):
    """统一评估各臂最终（含 mirror）五态概率的四项质量指标。"""
    q = np.clip(np.asarray(probabilities, dtype=float), 1e-15, 1.)
    yidx = np.argmin(np.abs(d.unit.to_numpy(float)[:, None] - UNITS), axis=1)
    one = np.eye(5)[yidx]
    cdf, cy = np.cumsum(q, axis=1)[:, :4], np.cumsum(one, axis=1)[:, :4]
    p_unb = q[:, 2:].sum(axis=1)
    y_unb = d.y_unb.to_numpy(float)
    return {"five_state_logloss": float(-np.log(q[np.arange(len(q)), yidx]).mean()),
            "rps": float(np.mean(np.sum((cdf - cy) ** 2, axis=1) / 4)),
            "brier_unb": float(np.mean((p_unb - y_unb) ** 2)),
            "ece_unb_10": ece(p_unb, y_unb)}


def mature_history(history: pd.DataFrame, decision_at) -> pd.DataFrame:
    """保守的时点过滤：标签成熟时刻不晚于当前决策时钟。"""
    at = pd.to_datetime(decision_at, utc=True)
    ready = pd.to_datetime(history["label_available_at"], utc=True, errors="coerce")
    return history.loc[ready.notna() & ready.le(at)].copy()


def legal_probs(probabilities, legal_mask):
    """投影至合法五态并归一化；冷启动由调用方传入原始基线概率。"""
    q = np.asarray(probabilities, dtype=float).copy(); mask = np.asarray(legal_mask, dtype=bool)
    if q.shape != mask.shape or q.ndim != 2 or q.shape[1] != 5 or np.any(~np.isfinite(q)):
        raise ValueError("five-state probabilities and mask must be finite matching matrices")
    q = np.maximum(q, 0.0)
    q[~mask] = 0.
    sums = np.fromiter((math.fsum(row) for row in q), dtype=float, count=len(q))
    if np.any(sums <= 0): raise ValueError("each row needs positive legal probability mass")
    q /= sums[:, None]
    return q


def prequential_adjustments(frame):
    """按成熟时间流式更新少量固定 shrinkage 状态，返回 RA2-C/RA2-D 五态概率。"""
    base = frame[P42].to_numpy(float)
    market_prior = frame[["pFL_mkt", "pHL_mkt", "pP_mkt", "pHW_mkt", "pFW_mkt"]].to_numpy(float)
    mask = np.column_stack([((frame.legal_mask.to_numpy(dtype=np.int64) >> j) & 1).astype(bool) for j in range(5)])
    base = legal_probs(base, mask)
    missing_prior = ~np.isfinite(market_prior).all(axis=1)
    market_prior[missing_prior] = base[missing_prior]
    market_prior = legal_probs(market_prior, mask)
    states = np.argmin(np.abs(frame.unit.to_numpy(float)[:, None]-UNITS[None, :]), axis=1)
    hist = frame[["match_id", "mcat", "direction", "kickoff_utc", "label_available_at"]].copy()
    hist["ready_at"] = pd.concat([hist.label_available_at, hist.kickoff_utc+pd.Timedelta(minutes=150)], axis=1).max(axis=1)
    hist["state"] = states; hist["_row_idx"] = np.arange(len(hist), dtype=np.int64)
    hist = hist.sort_values("ready_at").drop_duplicates(["match_id", "mcat", "direction"], keep="first").reset_index(drop=True)
    # 固定类别层级；每次只把当前决策时刻前成熟的批次累入，不回看未来标签。
    stats = {}; pos = 0; c_out = np.empty_like(base); d_out = np.empty_like(base); fits = 0
    decision = frame.decision_at.array.asi8
    ready = hist.ready_at.array.asi8
    order = np.argsort(decision, kind="stable")
    for i in order:
        at = decision[i]
        end = int(np.searchsorted(ready, at, side="left"))
        if end > pos:
            batch = hist.iloc[pos:end]
            for (cat, direction), g in batch.groupby(["mcat", "direction"], dropna=False, sort=False):
                key = (str(cat), str(direction)); entry = stats.setdefault(key, {"n":0,"obs":np.zeros(5),"pred":np.zeros(5)})
                ids = g["_row_idx"].to_numpy(dtype=np.int64)
                # OOF seed probabilities aligned by original frame row index.
                entry["n"] += len(g); entry["obs"] += np.bincount(g.state.to_numpy(dtype=np.int64), minlength=5)
                entry["pred"] += base[ids].sum(axis=0); fits += 1
            pos = end
        key = (str(frame.iloc[i].mcat), str(frame.iloc[i].direction))
        entry = stats.get(key)
        if entry is None:
            c_out[i] = base[i]; d_out[i] = base[i]; continue
        n = entry["n"]; prior = market_prior[i]
        empirical = (entry["obs"] + 200. * prior) / (n + 200.)
        c_out[i] = legal_probs((.8*base[i]+.2*empirical)[None,:], mask[i:i+1])[0]
        # L2 锚定零偏差的轻量概率残差校准；每组至少 200 个 fixture 等效强收缩。
        residual = (entry["obs"]-entry["pred"]) / max(1, n+200.)
        d_out[i] = legal_probs((base[i]+residual)[None,:], mask[i:i+1])[0]
    return base, market_prior, c_out, d_out, fits


def enforce_mirror(frame, probabilities):
    """对同 fixture/市场/盘口的 over-under 或 home-away 成对行施加五态反转一致。"""
    q=np.asarray(probabilities,dtype=float).copy(); keys=["match_id","market","line","is_star","kind","is_half"]
    paired=0
    for _, idx in frame.groupby(keys,dropna=False,sort=False).indices.items():
        if len(idx)!=2: continue
        i,j=map(int,idx); a=str(frame.iloc[i].side).lower(); b=str(frame.iloc[j].side).lower()
        opposite=({a,b} in ({"over","under"},{"home","away"}))
        if not opposite: continue
        q[i]=(q[i]+q[j,::-1])/2.; q[j]=q[i,::-1]; paired+=1
    masks=np.column_stack([((frame.legal_mask.to_numpy(dtype=np.int64)>>j)&1).astype(bool) for j in range(5)])
    q=legal_probs(q,masks)
    return q,paired


def policy_replay(frame, probs, policy):
    x = frame[["match_id","season","market","side","line","is_star","mcat","kind","is_half","direction","hk_odds","unit","y_unb","kickoff_utc","decision_at","label_available_at","sales_day","legal_mask","window_id"]].copy()
    x["match_id"] = x.match_id.to_numpy(dtype=np.int64)
    x["opportunity_key"] = (x.market.astype(str)+"|"+x.side.astype(str)+"|"+x.line.astype(str)+"|"+x.is_star.astype(str))
    x["ev_unit"] = probs @ UNITS
    x = x.loc[np.isfinite(x.ev_unit)].copy()
    selected, meta = policy.select_v4_online(x, mode="live_wave", cap=5, hard_cap=5, ev_min=.02,
        q25_mode="prior_positive_ev_q25", q_quantile=.25, history_maturity="mature_only",
        history_unit="wave_fixture_best", history_scope="expanding", warmup_action="ev_only",
        history_water_min=0.60, exec_water_min=0.60)
    selected = selected.copy()
    selected["water_unit"] = np.where(selected.unit.gt(0), selected.unit*selected.hk_odds, selected.unit)
    return selected, meta


def product_metrics(selected):
    if selected.empty: return {"n":0,"nonloss_rate":None,"unit":0.,"water_unit":0.,"max_drawdown":0.,"max_drawdown_unit":0.,"max_drawdown_water":0.,"longest_losing_streak":0}
    s=selected.sort_values(["decision_at","match_id"],kind="stable").copy()
    unit_cum=s.unit.to_numpy(float).cumsum(); water_cum=s.water_unit.to_numpy(float).cumsum()
    unit_peak=np.maximum.accumulate(np.r_[0.,unit_cum]); water_peak=np.maximum.accumulate(np.r_[0.,water_cum])
    max_drawdown_unit=float(np.max(unit_peak[1:]-unit_cum))
    max_drawdown_water=float(np.max(water_peak[1:]-water_cum)); streak=best=0
    for v in s.unit.to_numpy(float): streak=streak+1 if v<0 else 0; best=max(best,streak)
    return {"n":len(s),"nonloss_rate":float(s.unit.ge(0).mean()),"unit":float(s.unit.sum()),"water_unit":float(s.water_unit.sum()),"water_per_pick":float(s.water_unit.mean()),"max_drawdown":max_drawdown_water,"max_drawdown_unit":max_drawdown_unit,"max_drawdown_water":max_drawdown_water,"longest_losing_streak":int(best),"seasons":s.groupby("season").agg(n=("unit","size"),unit=("unit","sum"),water_unit=("water_unit","sum"),nonloss_rate=("unit",lambda z:z.ge(0).mean())).reset_index().to_dict("records"),"market_share":(s.mcat.value_counts(normalize=True).to_dict()),"same_direction_share":float(s.direction.value_counts(normalize=True).max())}


def block_ci(a, b, B=2000, seed=42):
    """统一评估器下逐窗配对循环七日块，统计水收益总额差。"""
    spec=importlib.util.spec_from_file_location("eval_stats_unified_ra",Path(__file__).with_name("eval_stats_unified.py"))
    stats=importlib.util.module_from_spec(spec); spec.loader.exec_module(stats)
    def prepare(frame):
        z=frame.copy()
        # sales_day 已按项目口径切好；构造北京时间正午锚点供共享统计器复用。
        z["kickoff_utc"]=(pd.to_datetime(z.sales_day).dt.tz_localize("Asia/Shanghai")
                           .add(pd.Timedelta(hours=12)).dt.tz_convert("UTC"))
        if "window_id" not in z: z["window_id"]="all"
        return z
    out=stats.paired_bootstrap(prepare(a),prepare(b),"water_total",B=B,seed=seed)
    return {"delta_water_unit":out["delta_b_minus_a"],"ci95":[out["ci95_low"],out["ci95_high"]],
            "B":B,"block_days":7,"seed":seed,"point_vs_ci_diagnostic":out["point_vs_ci_diagnostic"],
            "sampling":out["sampling"]}


def comparison_plots(ra2):
    """从真实 Dev 31 窗策略回执重绘概率质量与增量复杂度两图。"""
    names=["RA2_A","A_prior15","A_prior30","RA2_C","RA2_D"]
    vals=[ra2["arms"][n]["probability"]["five_state_logloss"] for n in names]
    water=[ra2["arms"][n]["policy"]["water_unit"] for n in names]
    errs=[]
    for n in names:
        if n=="RA2_A": errs.append([0.,0.]); continue
        lo,hi=ra2["paired_7day_block_bootstrap"][n]["ci95"]
        delta=water[names.index(n)]-water[names.index("RA2_A")]
        errs.append([max(0.,delta-lo),max(0.,hi-delta)])
    def quality(fig,ax):
        ax.bar(names,vals,color=["#245B8F","#4C956C","#2A9D8F","#E07A2D","#7A68A6"]); ax.set_ylabel("五态 LogLoss ↓"); ax.tick_params(axis="x",rotation=18)
        axr=ax.twinx(); axr.errorbar(names,water,yerr=np.asarray(errs).T,fmt="o",color="#D1495B",capsize=4,label="实水 Unit，7 日块 95% CI"); axr.set_ylabel("策略实水 Unit")
    plot(CHARTS/"RA_07_fixed_vs_adaptive_prob_quality.png","固定与因果自适应概率质量及策略差异","[REAL DATA]",quality)
    def complexity(fig,ax):
        fits=[0,0,0,ra2["protocol"]["lightweight_calibration_fits"],ra2["protocol"]["lightweight_calibration_fits"]]
        ax.scatter(fits,water,c=vals,cmap="viridis",s=[80,90,100,120,120]);
        for x,y,n in zip(fits,water,names): ax.annotate(n,(x,y),xytext=(4,4),textcoords="offset points",fontsize=8)
        ax.set_xlabel("预测模型拟合数（0）；校准参数更新单独计数"); ax.set_ylabel("Dev 策略实水 Unit"); ax.text(.02,.96,f"轻量校准更新：{fits[-1]:,}",transform=ax.transAxes,va="top")
    plot(CHARTS/"RA_11_complexity_vs_incremental_gain.png","复杂度与策略增量（描述性；CI 跨零）","[REAL DATA / EXPLORATORY]",complexity)


def identify_line_events(monthly):
    """固定规则：只用 native 盘口月均值相对前缀 z>=2 的变化触发；结算残差仅作事后响应量化。"""
    events=[]; threshold=2.0; lookback=12; cooldown_until=-1
    native=monthly.loc[monthly.origin_group.eq("native")]
    for cat,g in native.groupby("mcat",dropna=False):
        z=g.groupby("month",sort=True).apply(lambda x: pd.Series({"line":float(np.average(x.line_mean,weights=x.rows)),"residual":float(np.average(x.residual,weights=x.rows))}),include_groups=False).reset_index()
        for i in range(6,len(z)):
            prior=z.iloc[max(0,i-lookback):i].line.to_numpy(float); sd=float(np.std(prior,ddof=1)) if len(prior)>1 else 0.
            score=(float(z.iloc[i].line)-float(np.mean(prior)))/sd if sd>0 else 0.
            if abs(score)<threshold or i<=cooldown_until or i+3>=len(z): continue
            # 检出发生于该月数据闭合后，故将其后一个月定义为首个响应月。
            windows={"pre":z.iloc[max(0,i-2):i].residual.mean(),"onset":z.iloc[i+1].residual,"post":z.iloc[i+2:i+4].residual.mean()}
            events.append({"mcat":str(cat),"detected_month":str(z.iloc[i].month),"onset_month":str(z.iloc[i+1].month),"line_mean":float(z.iloc[i].line),"prefix_z":score,"threshold":threshold,"detection_delay_months":1,"model_A_residual_actual_minus_ev":{"pre":float(windows["pre"]),"onset":float(windows["onset"]),"post":float(windows["post"])},"selection_signal":"native line mean only; current/future unit and residual excluded"})
            cooldown_until=i+3
    return {"method":"monthly native-line expanding-prefix z-score; min 6 prior months; threshold |z|>=2; 12-month max lookback; 3-month refractory; event detection is at month close; response starts next month.","events":events,"event_count":len(events),"causal_boundary":"event selection uses line values only; residuals are read only after event dates are fixed","monthly_retraining":"not evaluated; frozen OOF table has no monthly refit predictions or weights"}


def event_response_plots(ra1):
    monthly=pd.DataFrame(ra1["monthly_sample"])
    events=ra1["causal_line_events"]["events"]
    def trend(fig,ax):
        z=monthly.groupby("month").apply(lambda g: np.average(g.residual,weights=g.rows),include_groups=False); ax.plot(z.index,z.values,color="#245B8F",marker="."); ax.axhline(0,color="black",lw=.8)
        for e in events: ax.axvline(e["detected_month"],color="#D1495B",alpha=.7,ls="--")
        ax.tick_params(axis="x",rotation=75); ax.set_ylabel("A actual_unit - EV；红线为仅按盘口识别的事件")
    plot(CHARTS/"RA_05_drift_events_model_response.png","因果盘口漂移事件与冻结 A 响应","[REAL DATA]",trend)
    def response(fig,ax):
        labels=[]; vals=[]
        for e in events:
            for phase in ("pre","onset","post"):
                labels.append(f"{e['mcat']} {e['onset_month']} {phase}"); vals.append(e["model_A_residual_actual_minus_ev"][phase])
        ax.bar(labels,vals,color=["#777777" if x.endswith("pre") else "#E07A2D" if x.endswith("onset") else "#4C956C" for x in labels]); ax.axhline(0,color="black",lw=.8); ax.tick_params(axis="x",rotation=55); ax.set_ylabel("actual_unit - EV")
    plot(CHARTS/"RA_08_pre_post_drift_recovery.png","盘口事件前 / 初期 / 后续预测残差","[REAL DATA]",response)


def plot(path, title, badge, draw):
    fig, ax = plt.subplots(figsize=(12, 6.5)); draw(fig, ax)
    ax.set_title(f"{badge}  {title}", loc="left", fontsize=13, fontweight="bold")
    fig.tight_layout(); fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)


def main():
    started = time.perf_counter(); print("[0/5] 读入冻结 31 窗 OOF 与原生明细", flush=True)
    d = pd.read_parquet(DATA); clean = pd.read_parquet(CLEAN)
    d["match_id"] = pd.to_numeric(d.match_id, errors="raise").to_numpy(dtype=np.int64)
    clean["match_id"] = pd.to_numeric(clean.match_id, errors="raise").to_numpy(dtype=np.int64)
    d["decision_at"] = pd.to_datetime(d.decision_at, utc=True, errors="coerce")
    d["label_available_at"] = pd.to_datetime(d.label_available_at, utc=True, errors="coerce")
    d["kickoff_utc"] = pd.to_datetime(d.kickoff_utc, utc=True, errors="coerce")
    d["month"] = d.kickoff_utc.dt.strftime("%Y-%m")
    d["direction"] = np.where(d.side.astype(str).str.lower().str.contains("under|away|客|小"), "under_away", "over_home")
    d["origin_group"] = np.where(d.price_origin.astype(str).str.lower().str.contains("derived|model"), "derived", "native")
    d["pA42_unb"] = d[P42[2:]].sum(axis=1)
    d["p5_unb"] = np.mean(np.stack([d[x[2:]].sum(axis=1).to_numpy() for x in P5]), axis=0)
    rows_2627 = int(d.season.astype(str).str.contains("2026-27|26/27|2026_27").sum())
    if rows_2627: raise ValueError(f"2026-27 contamination: {rows_2627}")
    print(f"[1/5] 输入校验 {len(d):,} 行，{d.match_id.nunique():,} fixture，2026-27={rows_2627} | {time.perf_counter()-started:.1f}s", flush=True)

    season = d.groupby("season", sort=True).agg(rows=("match_id", "size"), fixtures=("match_id", "nunique"), unit=("unit", "mean"), ev=("ev_unit_seed_42", "mean"), line_mean=("line", "mean"), odds_mean=("hk_odds", "mean")).reset_index()
    monthly = d.groupby(["month", "mcat", "origin_group"], dropna=False).agg(rows=("match_id", "size"), fixtures=("match_id", "nunique"), line_mean=("line", "mean"), line_p10=("line", lambda x:x.quantile(.1)), line_p25=("line", lambda x:x.quantile(.25)), line_p50=("line", "median"), line_p75=("line", lambda x:x.quantile(.75)), line_p90=("line", lambda x:x.quantile(.9)), odds_mean=("hk_odds", "mean"), odds_coverage=("hk_odds", lambda x:x.notna().mean()), unit_mean=("unit", "mean"), ev_mean=("ev_unit_seed_42", "mean")).reset_index()
    monthly["residual"] = monthly.unit_mean-monthly.ev_mean
    market_metric = {}
    for mcat, g in d.groupby("mcat", dropna=False):
        market_metric[str(mcat)] = {"n": len(g), "fixtures": int(g.match_id.nunique()), "A_seed_42": score(g, P42), "A_5seed": score(g, [f"p_{s}" for s in ("loss", "half_loss", "push", "half_win", "win")]), "line_q": safe(g.line.quantile([.1,.25,.5,.75,.9]).to_dict()), "season": g.groupby("season").agg(rows=("match_id","size"),fixtures=("match_id","nunique"),unit=("unit","mean"),ev=("ev_unit_seed_42","mean")).reset_index().to_dict("records")}
    CACHE.mkdir(parents=True, exist_ok=True); CHARTS.mkdir(parents=True, exist_ok=True)
    detail_path=CACHE/"ra1_monthly_market_origin.csv"; monthly.to_csv(detail_path,index=False,encoding="utf-8-sig")
    ra1={"protocol":{"source":str(DATA),"pool_rule_id":"ALL20_LEGAL","rows":len(d),"unique_fixtures":int(d.match_id.nunique()),"window_count":int(d.window_id.nunique()),"2026_27_rows":rows_2627,"seasons":season.season.astype(str).tolist(),"note":"A 5-seed OOF and seed_42 are frozen predictions; native/derived classification follows price_origin only; fixture counts are distinct match_id."},"season_summary":season.to_dict("records"),"market_summary":market_metric,"monthly_detail":{"path":str(detail_path),"sha256":digest(detail_path),"rows":len(monthly)},"monthly_sample":monthly.to_dict("records")}
    ra1["causal_line_events"]=identify_line_events(monthly)
    ra1["isolated_prod_readonly_diag"]={"2026-27_used_for_learning_or_selection":False,"source":"docs/nextgen/evidence/engineering/20261226_prod_v34_performance_and_cards_rca.md and artifacts/m3_mic/agent_m/prod_rca_metrics.json","values":{"line_mean_before":4.311,"line_mean_after":3.913,"cards_per_match_before":4.299,"cards_per_match_after":4.123,"small_card_unit_before":0.085,"small_card_unit_after":-0.011,"v34_live_single_bets":13,"v34_live_card_bets":10,"v34_live_card_direction":"under"},"dev_line_percentile_reference":{"line_mean_before_vs_all_candidate_line_cdf":float((d.line<=4.311).mean()),"line_mean_after_vs_all_candidate_line_cdf":float((d.line<=3.913).mean()),"line_mean_before_vs_card_line_cdf":float((d.loc[d.mcat.eq('card'),'line']<=4.311).mean()),"line_mean_after_vs_card_line_cdf":float((d.loc[d.mcat.eq('card'),'line']<=3.913).mean())},"interpretation":"isolated diagnostic only; it does not alter Dev event thresholds, prior strength, calibration or mechanism selection"}
    dump(OUT/"ra1_drift_map_summary.json",ra1)
    print(f"[2/5] RA1 月/市场/来源漂移摘要完成 | {time.perf_counter()-started:.1f}s",flush=True)

    matrix=[
      ("近期状态 37F/43F/54F","PARTIAL","历史 OOF 对照、并非通用在线状态适应","研究证据 docs/nextgen/evidence/research/20261224_m3_batch2_history_and_zero_retrain.md; M3 Batch4 报告"),
      ("球队近期攻防/F14/滚动统计","IMPLEMENTED_UNVERIFIED","clean parquet 中可见 r3/r5/ewm 与 14D 资产证据；本任务未重算特征因果可用性","docs/nextgen/evidence/research/20261226_m3_mic_supplement_and_h2h_14d.md; t20_pack parquet"),
      ("市场盘口与水位变化","IMPLEMENTED_VERIFIED","31 窗 OOF 中盘口、赔率、来源可观测；环境监测不是预测自适应","ra1_drift_map_summary.json"),
      ("理论/历史/市场专用先验","IMPLEMENTED_VERIFIED","B04_B 五态市场先验已进入冻结 A OOF","docs/nextgen/evidence/research/20261226_m3_batch4_34arm_evaluation.md"),
      ("月度滚动 36M 训练窗","IMPLEMENTED_VERIFIED","A 长记忆基线冻结；本专项不重训","docs/nextgen/evidence/research/20261224_m3_batch2_history_and_zero_retrain.md"),
      ("历史衰减实验","HISTORICALLY_FALSIFIED","仅已测特定短窗/全局指数衰减配方被否；不外推全部短期适应","docs/nextgen/evidence/research/20261224_m3_batch2_history_and_zero_retrain.md"),
      ("概率校准机制","PARTIAL","R4 温度校准降 LL 但降产品实水；不构成通用可晋级校准","docs/nextgen/HANDOFF.md; docs/nextgen/evidence/research/20261226_m3_batch4_34arm_evaluation.md"),
      ("动态 q25 资格阈值/历史分位数","IMPLEMENTED_VERIFIED","现有策略中按历史正 EV 分位筛选；它影响选择不改预测","D:\\euro_football_pipeline\\products\\policy.py:select_v4_online"),
      ("V3.4 watchlist/Zpen/风险监控","IMPLEMENTED_UNVERIFIED","风险监控存在；Zpen 已在独立策略收敛中 RETIRE","docs/nextgen/HANDOFF.md; docs/nextgen/evidence/research/20261226_m3_mic_supplement_and_h2h_14d.md"),
      ("V4 合法五态模型实际响应","IMPLEMENTED_VERIFIED","冻结 A 输出合法五态，预测概率已含先验残差；没有针对漂移的在线状态改写","docs/nextgen/evidence/research/20261226_m3_batch4_34arm_evaluation.md; OOF parquet"),
    ]
    ra0={"six_drift_sources":["A_team_state","B_league_market_regime","C_bookmaker_pricing","D_model_prob_bias","E_cross_market_exposure","F_data_clock_vendor"],"capabilities":[{"mechanism":a,"status":b,"assessment":c,"evidence":e} for a,b,c,e in matrix],"boundary":"历史 36M 胜出仅否定已测的特定短窗口/全局指数衰减配方，不得外推为所有短期适应机制无效；历史结论直接继承，不重复训练。","zero_retrain":{"new_pred_model_fits":0,"lightweight_calibration_fits":0}}
    dump(OUT/"ra0_capability_matrix.json",ra0)

    policy_path=MAIN/"products/policy.py"; policy_spec=importlib.util.spec_from_file_location("ra_authoritative_policy",policy_path); policy=importlib.util.module_from_spec(policy_spec); sys.modules[policy_spec.name]=policy; policy_spec.loader.exec_module(policy)
    base, prior, c_probs, d_probs, calibration_updates=prequential_adjustments(d)
    prior15=legal_probs(.85*base+.15*prior,np.column_stack([((d.legal_mask.to_numpy(dtype=np.int64)>>j)&1).astype(bool) for j in range(5)]))
    prior30=legal_probs(.70*base+.30*prior,np.column_stack([((d.legal_mask.to_numpy(dtype=np.int64)>>j)&1).astype(bool) for j in range(5)]))
    arms={"RA2_A":base,"A_prior15":prior15,"A_prior30":prior30,"RA2_C":c_probs,"RA2_D":d_probs}
    mirror_pairs={}
    for name in tuple(arms): arms[name],mirror_pairs[name]=enforce_mirror(d,arms[name])
    replay={}; selected={}; policy_metas={}
    for name,q in arms.items():
        selected[name],policy_metas[name]=policy_replay(d,q,policy)
        selected[name]["sales_day"]=selected[name].decision_at.sub(pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%d")
        replay[name]={"probability":score_probabilities(d,q),"policy":product_metrics(selected[name]),"policy_waves":len(policy_metas[name]["waves"])}
    paired_ci={name:block_ci(selected["RA2_A"],selected[name]) for name in arms if name!="RA2_A"}
    ra2={"protocol":{"evaluation":"Dev 31-window OOF policy replay","rows":len(d),"unique_fixtures":int(d.match_id.nunique()),"windows":int(d.window_id.nunique()),"2026_27_rows":rows_2627,"prediction_model_fits":0,"lightweight_calibration_fits":int(calibration_updates),"decision_waves":int(d.decision_at.nunique()),"paired_contracts_mirrored_per_arm":mirror_pairs,"maturity":"select_v4_online mature_only; ready=max(label_available_at,kickoff+150m); history is strictly before decision_at","selector":{"function":"select_v4_online","mode":"live_wave","cap":5,"hard_cap":5,"ev_min":0.02,"q25_mode":"prior_positive_ev_q25","history_unit":"wave_fixture_best","history_scope":"expanding","history_maturity":"mature_only","history_water_min":0.60,"exec_water_min":0.60},"policy_sha256":digest(policy_path),"static_prior":"market prior from frozen pFL_mkt..pFW_mkt; fixed convex weights 0.15 and 0.30","dynamic_prior":"fixture-deduplicated mcat x direction empirical five-state prior, Dirichlet-like 200-fixture shrink toward market prior, then 20% fusion into A","calibration":"fixture-deduplicated mcat x direction online probability residual correction, L2 anchor 200, legal-mask projection; calibration update count is separate from predictor fits"},"reference_metrics":{"A_5seed_probability":score(d,P),"policy_replay":"not separately run; 5-seed frozen probability shown as reference only"},"arms":replay,"paired_7day_block_bootstrap":paired_ci,"architecture_verdict":{"RA2_A":"KEEP as frozen reference","A_prior15":"CONDITIONAL static baseline","A_prior30":"CONDITIONAL static baseline","RA2_C":"HOLD pending external confirmation","RA2_D":"HOLD pending robustness and external confirmation","RA2_E":"CONDITIONAL read-only monitoring only"},"limitations":["RA2_B independent fixture-clustered residual increment regression and detector false-alarm study remain HOLD.","Dynamic C/D corrections are research-only and not production recommendations.","A/B/C/D policy comparison uses the same complete frozen OOF pool; it is not M0.06 production-wave evidence."]}
    dump(OUT/"ra2_adaptation_eval_summary.json",ra2)

    m006={"status":"PARTIAL","source_files":["D:/euro_football_pipeline/verification/m06_candidate_archiver.py","D:/euro_football_pipeline/code/app/publish_to_modelscope.py","D:/euro_football_pipeline/code/app/local_auto_refresh.py","docs/nextgen/evidence/engineering/20261219_m06_production_aa.md","docs/nextgen/evidence/engineering/20261226_m4_release_readiness_audit.md"],"items":[
      {"item":"完整合法候选池","status":"PARTIAL","location":"verification/m06_candidate_archiver.py candidate_receipt + candidates stage; 20261219_m06_production_aa.md:82-88","gap":"机制支持原始候选清册，但五大 Early/Live 实际同波次全候选缺档。","priority":"P0","acceptance":"每轨至少固定一个销售日/决策波次，原始候选清册签名与阶段输入快照一致。"},
      {"item":"原始及最终五态概率","status":"PARTIAL","location":"verification/m06_candidate_archiver.py:_FIELDS; 20261226_m4_release_readiness_audit.md L5","gap":"允许 raw_probability，但五态原始/最终概率与对应阶段的字段合同未证明完整覆盖。","priority":"P1","acceptance":"同候选键保存两组五态向量、合法掩码、版本及概率和不变量。"},
      {"item":"原始及最终 EV","status":"PARTIAL","location":"verification/m06_candidate_archiver.py:_FIELDS; code/app/publish_to_modelscope.py","gap":"归档字段 raw_score 存在，原始/最终 ev_unit 双字段完整链未核验。","priority":"P1","acceptance":"逐候选保存原始/最终 EV，并由概率与五态单位回算一致。"},
      {"item":"市场/盘口/方向/赔率与报价来源","status":"PRESENT","location":"verification/m06_candidate_archiver.py:_FIELDS market,direction,line,water,line_source,line_at,price_source,price_at","gap":"字段可采集，但真实来源缺失会标 UNKNOWN，需实波次验收。","priority":"P1","acceptance":"报价与盘口 source、available_at 均不晚于 decision_at。"},
      {"item":"模型/先验/校准及策略版本","status":"PARTIAL","location":"verification/m06_candidate_archiver.py identities model/feature/config/strategy SHA","gap":"冻结身份哈希存在；先验和校准子版本未见独立标识。","priority":"P1","acceptance":"每个概率阶段记录模型、先验、校准 recipe 与策略 SHA。"},
      {"item":"决策时钟 decision_at","status":"PRESENT","location":"verification/m06_candidate_archiver.py scope.decision_at; verification/production_aa_verifier.py","gap":"合同字段存在；五线实际全量覆盖仍需实波次证明。","priority":"P0","acceptance":"每波次 UTC 决策时刻与输入快照固定，并拒绝未来报价。"},
      {"item":"真实结果及成熟时间 label_available_at","status":"PARTIAL","location":"code/app/local_auto_refresh.py:138-193; verification/m06_candidate_archiver.py settlement stage","gap":"结算回流路径存在；完整候选逐键成熟标签与准确成熟时间覆盖不完整。","priority":"P0","acceptance":"按候选键归档 90 分钟结算及真实 label_available_at，并证明因果筛选。"},
      {"item":"入选与拒绝原因","status":"PRESENT","location":"verification/m06_candidate_archiver.py eligible decisions reject_reason + ranking/selected stages","gap":"采集器合同支持；五大缺全候选波次造成拒因不完整。","priority":"P0","acceptance":"eligible decisions 精确覆盖候选清册，拒绝候选每条具理由。"},
      {"item":"实际发布及结算状态","status":"PARTIAL","location":"code/app/publish_to_modelscope.py:2106-2232; code/app/local_auto_refresh.py:138-193","gap":"发布读回与结算旁路存在，主报告仍将五阶段 M0.06 生产 A/A 标记阻塞。","priority":"P0","acceptance":"同一 run 选单远端读回键、release/payload SHA 和成熟结算逐键闭环。"},
      {"item":"裁判/关键源版本标识","status":"PARTIAL","location":"verification/m06_candidate_archiver.py:_FIELDS referee_id/referee_version/referee_role","gap":"字段允许采集，但 referee role/version 的真实覆盖会产生 UNKNOWN，且上游报价/事件源版本合同未齐。","priority":"P2","acceptance":"登记裁判实体、版本、角色及关键上游 source snapshot/version，并核验完整率。"}
    ]}
    dump(OUT/"ra_m006_contract_gap.json",m006)

    # Compact real-data visuals. Unsupported goals/corners/cards aggregate totals are explicitly omitted.
    xs=season.season.astype(str).tolist()
    def line_dist(fig,ax):
        for origin,g in d.groupby("origin_group"):
            ax.plot(g.groupby("season").line.median().reindex(xs),marker="o",label=origin)
        ax.set_xticks(range(len(xs)),xs,rotation=20); ax.set_ylabel("盘口中位数"); ax.legend(); ax.text(.99,.02,"2026-27：隔离只读，不进入 Dev",transform=ax.transAxes,ha="right")
    plot(CHARTS/"RA_01_cross_season_line_distribution.png","跨赛季盘口分布（原生 / 派生）","[REAL DATA]",line_dist)
    def actual_line(fig,ax):
        for cat,g in d.groupby("mcat"):
            z=g.groupby("month").agg(line=("line","mean"),actual=("unit","count")); ax.plot(z.index,z.line,marker=".",label=f"{cat} 盘口均值")
        ax.set_ylabel("盘口均值"); ax.tick_params(axis="x",rotation=70); ax.legend(ncol=3,fontsize=8)
    plot(CHARTS/"RA_02_actual_vs_line_shift.png","盘口时序；真实总进球/角球/牌数量列未提供","[REAL DATA]",actual_line)
    def heat(fig,ax):
        pv=monthly.pivot_table(index="mcat",columns="month",values="residual",aggfunc="mean"); im=ax.imshow(pv,aspect="auto",cmap="coolwarm",vmin=-.25,vmax=.25); ax.set_yticks(range(len(pv.index)),pv.index); ax.set_xticks(range(len(pv.columns)),pv.columns,rotation=80); fig.colorbar(im,ax=ax,label="actual_unit - EV")
    plot(CHARTS/"RA_03_market_residual_heatmap.png","市场月度结算残差","[REAL DATA]",heat)
    def calib(fig,ax):
        z=d.groupby("month").apply(lambda g: pd.Series({"brier":np.mean((g.pA42_unb-g.y_unb)**2),"ll":-np.mean(g.y_unb*np.log(np.clip(g.pA42_unb,1e-12,1))+(1-g.y_unb)*np.log(np.clip(1-g.pA42_unb,1e-12,1))),"bias":np.mean(g.pA42_unb-g.y_unb)}),include_groups=False); z.plot(ax=ax); ax.tick_params(axis="x",rotation=75); ax.legend()
    plot(CHARTS/"RA_04_rolling_calibration_quality.png","月度不败校准质量","[REAL DATA]",calib)
    def event(fig,ax):
        z=monthly.groupby("month").residual.mean(); ax.plot(z.index,z.values,marker="o"); ax.axhline(0,color="black",lw=.8); ax.set_ylabel("A 残差；探索性时序，不是因果事件裁定"); ax.tick_params(axis="x",rotation=75)
    plot(CHARTS/"RA_05_drift_events_model_response.png","候选环境漂移与 A 响应（未宣称因果事件）","[EXPLORATORY]",event)
    def concentration(fig,ax):
        z=d.groupby(["month","mcat","direction"]).size().unstack(["mcat","direction"],fill_value=0); (z.div(z.sum(axis=1),axis=0)).plot(ax=ax); ax.tick_params(axis="x",rotation=75); ax.legend(fontsize=7,ncol=3)
    plot(CHARTS/"RA_06_market_direction_concentration.png","候选池市场与方向构成","[REAL DATA]",concentration)
    def quality(fig,ax):
        ss=[score(d,P42),score(d,[f"p_{s}_seed_42" for s in ("loss","half_loss","push","half_win","win")])]; ax.bar(["A seed_42","A 5-seed"],[x["five_state_logloss"] for x in ss]); ax.set_ylabel("五态 LogLoss"); ax.text(.5,.7,"自适应候选未评估：缺严格波次回放合同",transform=ax.transAxes,ha="center")
    plot(CHARTS/"RA_07_fixed_vs_adaptive_prob_quality.png","固定基线与自适应候选","[REAL DATA]",quality)
    plot(CHARTS/"RA_08_pre_post_drift_recovery.png","漂移前后恢复速度","[EXPLORATORY]",event)
    def seasonperf(fig,ax):
        ss=d.groupby("season").agg(unit=("unit","mean"),ev=("ev_unit_seed_42","mean")); ss.plot(kind="bar",ax=ax); ax.set_ylabel("每候选均值")
    plot(CHARTS/"RA_09_season_and_worst_season_perf.png","分赛季预测 EV 与实际 unit","[REAL DATA]",seasonperf)
    def risk(fig,ax):
        z=d.sort_values(["decision_at","match_id"]).copy(); z["cum_unit"]=z.unit.cumsum(); z["dd"]=z.cum_unit-z.cum_unit.cummax(); ax.plot(np.arange(len(z)),z.cum_unit,label="累计 unit"); ax.plot(np.arange(len(z)),z.dd,label="回撤"); ax.legend()
    plot(CHARTS/"RA_10_rolling_pnl_drawdown_streak.png","OOF 候选池累计 unit 与回撤（非产品选单）","[REAL DATA]",risk)
    def complexity(fig,ax):
        ax.scatter([0,1,1,2],[0,0,0,0]); ax.set_xticks([0,1,2],["冻结 A","轻量校准","动态先验"]); ax.set_ylabel("可确认增量（未评估记 0）"); ax.text(.5,.75,"校准/先验机制 HOLD；未作候选因果拟合",transform=ax.transAxes,ha="center")
    plot(CHARTS/"RA_11_complexity_vs_incremental_gain.png","复杂度与已确认增量","[EXPLORATORY]",complexity)
    def arch(fig,ax):
        ax.axis("off"); ax.text(.04,.8,"冻结模型 A + 合法五态先验",fontsize=14); ax.text(.25,.6,"→ 从概率重算 EV → select_v4_online",fontsize=13); ax.text(.1,.36,"漂移六类：球队 / 联赛市场 / 庄家定价 / 概率偏差 / 跨市场暴露 / 数据时钟供应商",wrap=True); ax.text(.1,.12,"审计能力矩阵详见 ra0_capability_matrix.json",fontsize=11)
    plot(CHARTS/"RA_12_final_arch_and_capability_matrix.png","V4 预测架构与能力边界","[MECHANISM DIAGRAM + REAL AUDIT]",arch)
    comparison_plots(ra2)
    event_response_plots(ra1)
    ledger={"new_pred_model_fits":0,"lightweight_calibration_fits":int(calibration_updates),"adaptive_calibration_updates":int(calibration_updates),"source_rows":len(d),"unique_fixtures":int(d.match_id.nunique()),"2026_27_rows":rows_2627,"compute":"read-only OOF aggregation, prequential prior/calibration updates and chart generation","elapsed_seconds":time.perf_counter()-started}
    dump(OUT/"ra_compute_ledger.json",ledger)
    print(f"[5/5] RA0/RA1/RA2/M0.06、12 图和账本写出 | {time.perf_counter()-started:.1f}s",flush=True)


if __name__ == "__main__": main()
