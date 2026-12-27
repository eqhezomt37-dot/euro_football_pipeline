"""P4 两臂 6 窗零重训评价、48 路径扰动与专用图表。"""
from __future__ import annotations

import hashlib
import importlib.util
import json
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
plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False})
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import spearmanr

from products.settlement import five_state_geometry, settlement_pnl
from p3_preprocessing import pair_indices
from p4_noclip_and_raw_antisym_ablation import (
    ASSET_ROOT, P, RECEIPTS, WINDOWS, _asset_hashes, _clean, _sha,
    audit_matrices, load_windows,
)

MAIN = Path(r"D:\euro_football_pipeline")
CHARTS = MAIN / "artifacts/m4_pred_arch/charts_stage2"
LEDGER_PATH = RECEIPTS / "p4_12fit_ledger.json"
SUMMARY_PATH = RECEIPTS / "p4_12fit_ablation_summary.json"
ARMS = ("D_noclip", "A_antisym_raw")
PRED = list(P)
UNITS = np.asarray([-1., -.5, 0., .5, 1.], dtype=np.float64)


def _atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_clean(value), ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def _metric(p, y, frame):
    state_ix = np.argmin(np.abs(y[:, None] - UNITS[None, :]), axis=1)
    one_hot = np.eye(5, dtype=np.float64)[state_ix]
    cdf = np.cumsum(p, axis=1)[:, :4]
    rps = float(np.mean(np.sum((cdf - np.cumsum(one_hot, axis=1)[:, :4]) ** 2, axis=1)) / 4.)
    pu = p[:, 2:].sum(axis=1); yu = (y >= 0).astype(np.float64)
    prob_unb_ll = float(-np.mean(yu * np.log(np.clip(pu, 1e-15, 1)) + (1-yu) * np.log(np.clip(1-pu, 1e-15, 1))))
    pred_ev = p @ UNITS
    result = {
        "n": int(len(y)), "five_state_logloss": float(-np.log(np.clip(p[np.arange(len(y)), state_ix], 1e-15, 1)).mean()),
        "five_state_rps": rps, "five_state_brier": float(np.mean(np.sum((p-one_hot)**2, axis=1))),
        "unbeaten_logloss": prob_unb_ll, "unbeaten_brier": float(np.mean((pu-yu)**2)),
        "ic_ev_unit": float(spearmanr(pred_ev, y).statistic) if np.ptp(pred_ev) and np.ptp(y) else None,
        "top5_internal_ic": None,
    }
    top = np.argsort(-pred_ev, kind="stable")[:max(1, int(np.ceil(len(y)*.05)))]
    result["top5_internal_ic"] = float(spearmanr(pred_ev[top], y[top]).statistic) if len(top) > 2 and np.ptp(pred_ev[top]) and np.ptp(y[top]) else None
    return result


def _select_metrics(picks):
    if picks.empty:
        return {"n":0,"nonloss_rate":None,"unit_per_pick":None,"water_per_pick":None,"water_total":0.,"maxdd_water":0.,"market_mix":{}}
    x = picks.copy(); x["water"] = settlement_pnl(x.unit.to_numpy(float), x.hk_odds.to_numpy(float))
    day = pd.to_datetime(x.kickoff_utc, utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).sub(pd.Timedelta(hours=12)).dt.date
    daily = x.assign(_day=day).groupby("_day", sort=True).water.sum()
    drawdown = daily.cumsum() - daily.cumsum().cummax()
    return {"n":int(len(x)),"nonloss_rate":float((x.unit>=0).mean()),"hit_rate":float((x.unit>0).mean()),
            "unit_per_pick":float(x.unit.mean()),"unit_total":float(x.unit.sum()),"water_per_pick":float(x.water.mean()),
            "water_total":float(x.water.sum()),"maxdd_water":float(-drawdown.min()),"market_mix":x.mcat.value_counts(normalize=True).to_dict()}


def _policy_pick(frame, probabilities, policy, model_id):
    cand = frame.copy().reset_index(drop=True)
    for j, col in enumerate(PRED): cand[col] = probabilities[:, j]
    cand["ev_unit"] = probabilities @ UNITS
    cand["prob_unb"] = probabilities[:, 2:].sum(axis=1)
    cand["decision_at"] = pd.to_datetime(cand.kickoff_utc, utc=True) - pd.Timedelta(minutes=20)
    cand["sales_day"] = pd.to_datetime(cand.kickoff_utc, utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).sub(pd.Timedelta(hours=12)).dt.date
    cand["opportunity_key"] = cand.match_id.astype("int64").astype(str) + "|" + cand.market.astype(str) + "|" + cand.side.astype(str) + "|" + cand.line.map(lambda x: f"{float(x):.4f}")
    cand["eligible"] = True; cand["status"] = "scheduled"; cand["legal_mask"] = True
    picks, meta = policy.select_v4_online(
        cand, history=None, model_id=model_id, mode="live_wave", history_maturity="mature_only",
        history_scope="expanding", history_unit="wave_fixture_best", history_ev_floor=.02,
        ev_min=.02, q25_mode="prior_positive_ev_q25", q_quantile=.25,
        history_water_min=.60, exec_water_min=.60, cap=5, hard_cap=5, warmup_action="ev_only",
    )
    return picks, meta


def _probabilities(model, x, mask, prior):
    raw = model.predict(x, raw_score=True, num_threads=1) + np.log(np.maximum(prior, 1e-35))
    prob = __import__("scripts.kaggle_m3_batch4_runner", fromlist=["_restrict"])._restrict(softmax(raw, axis=1), mask)
    return prob


def _perturb(frame, model, arm, cols, pre, dec, prior_base, base_prob, b4):
    original = b4.market_features(frame, preserve_eff=False)
    records = []
    cases = [(mode, float(delta)) for mode in b4.MODES for delta in b4.DELTAS if delta != 0.]
    for route, (mode, delta) in enumerate(cases, 1):
        changed, theory = b4.shock(frame, mode, delta, seed=42, original_theory=original, return_features=True)
        _, _, mask = five_state_geometry(changed[["kind", "side", "line", "is_star"]])
        prior = theory[b4.MP].to_numpy(dtype=np.float64)
        if arm == "D_noclip": x = dec.transform(changed, pre.transform(changed))
        else: x = dec.transform(changed, changed.loc[:, cols].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64))
        changed_prob = _probabilities(model, x, mask, prior)
        pm = b4.perturb_metrics(frame, changed, base_prob, changed_prob)
        records.append({"mode":mode,"delta":delta,"route_index":route,"prob_mad":pm.get("prob_mad"),
                        "ev_unit_drift":pm.get("ev_unit_drift"),"spearman":pm.get("spearman"),
                        "candidate_jaccard":pm.get("candidate_jaccard"),"top25_overlap":pm.get("top25_overlap"),
                        "selection_flip_rate":pm.get("selection_flip_rate")})
    return records


def _save_charts(summary):
    CHARTS.mkdir(parents=True, exist_ok=True)
    colors = {ARMS[0]:"#2878B5", ARMS[1]:"#D17C00"}
    windows = list(WINDOWS)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, metric, title in zip(axes.ravel(), ("five_state_logloss","five_state_rps","five_state_brier","ic_ev_unit"),
                                 ("五态 LogLoss（越低越好）","五态 RPS（越低越好）","五态 Brier（越低越好）","EV 对 Unit 排序 IC")):
        x = np.arange(len(windows)); width = .36
        for offset, arm in enumerate(ARMS):
            vals = [summary["metrics_by_window"][w][arm][metric] for w in windows]
            ax.bar(x+(offset-.5)*width, vals, width, label=arm, color=colors[arm])
        ax.set_title(title); ax.set_xticks(x, [w.split("_")[-1] for w in windows], rotation=35); ax.grid(axis="y", alpha=.2)
    axes[0,0].legend(); fig.suptitle("P4 六窗严格配对：去 clip 与原始反对称输入")
    fig.tight_layout(); fig.savefig(CHARTS/"P4_01_noclip_and_raw_antisym_ablation.png", dpi=300, bbox_inches="tight"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    x = np.arange(len(windows)); width=.36
    for offset, arm in enumerate(ARMS):
        vals = [summary["invariants_by_window"][w][arm]["mirror_probability_max_abs_diff"] for w in windows]
        axes[0].bar(x+(offset-.5)*width, vals, width, label=arm, color=colors[arm])
        ev = [summary["invariants_by_window"][w][arm]["opposite_ev_abs_mean"] for w in windows]
        axes[1].bar(x+(offset-.5)*width, ev, width, label=arm, color=colors[arm])
    axes[0].set_title("镜像概率最大绝对差"); axes[1].set_title("对立面 EV 绝对值均值")
    for ax in axes:
        ax.set_xticks(x, [w.split("_")[-1] for w in windows], rotation=35); ax.grid(axis="y", alpha=.2); ax.legend()
    fig.suptitle("概率镜像与对立面 EV 不变量")
    fig.tight_layout(); fig.savefig(CHARTS/"P4_02_antisym_mirror_and_ev_invariants.png", dpi=300, bbox_inches="tight"); plt.close(fig)


def main():
    started = time.perf_counter(); ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    if (ledger.get("authorized_budget_fits"), ledger.get("actual_executed_fits"), ledger.get("failed_fits"), ledger.get("successful_model_assets_saved"), ledger.get("budget_deducted_fits")) != (13,13,1,12,13):
        raise RuntimeError("P4 fit ledger does not match approved 13-fit receipt")
    print("[0/6] 检查 12 份资产 SHA 与六窗 OOF", flush=True)
    plan, cols, windows = load_windows()
    _, roles56, role_audit, fitted = audit_matrices(plan, cols, windows)
    root = ASSET_ROOT
    for window in WINDOWS:
        for arm in ARMS:
            folder = root/window; model_path=folder/f"{arm}.lgb.txt"; prep_path=folder/f"{arm}.preprocessor.json"; oof_path=folder/f"{arm}.parquet"
            manifest=json.loads((folder/f"{arm}.window_manifest.json").read_text(encoding="utf-8"))
            hashes=_asset_hashes(model_path,prep_path,oof_path)
            receipt=next((r for r in ledger["fits"] if r.get("window")==window and r.get("arm")==arm and r.get("status")=="complete"),None)
            if not receipt or manifest.get("state")!="COMPLETE" or any(receipt.get(k)!=v or manifest.get(k)!=v for k,v in hashes.items()):
                raise RuntimeError(f"asset SHA/manifest verification failed: {window} {arm}")
    print("[1/6] 12/12 资产验签通过；载入权威 selector 与扰动算子", flush=True)
    policy_path = MAIN / "products/policy.py"
    spec = importlib.util.spec_from_file_location("v4_policy_authoritative_p4_readonly", policy_path)
    policy_module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = policy_module
    spec.loader.exec_module(policy_module)
    policy_sha=hashlib.sha256(Path(policy_module.__file__).read_bytes()).hexdigest()
    from scripts import kaggle_m3_batch4_runner as b4
    summary={"protocol":{"windows":list(WINDOWS),"arms":list(ARMS),"non_contiguous_six_windows":True,"new_fits":10,"authorized_budget_fits":13,"selector":"products.policy.select_v4_online","selector_sha256":policy_sha,"paired_bootstrap":"未计算 Bootstrap；配对点估计按全量逐行差直接报告。","fit_scope":"D_noclip 与 A_antisym_raw 各 6 窗，2026-27 不进入本样本。"},
             "metrics_by_window":{},"paired_comparison":{},"invariants_by_window":{},"policy_by_window":{},"complexity":{},"perturbation":{"routes_per_window_per_arm":48,"records":[]},
             "static_role_vs_clip_isolation":json.loads((RECEIPTS/"p4_static_role_pretrain_audit.json").read_text(encoding="utf-8"))["D_noclip_vs_D_diagnostic"]}
    combined={a:[] for a in ARMS}; all_pert=[]; role_sym=[]
    for wi,window in enumerate(WINDOWS,1):
        tr,va=windows[window]; pre,dec56,dec54=fitted[window]
        opp=pair_indices(va); summary["metrics_by_window"][window]={}; summary["invariants_by_window"][window]={}; summary["policy_by_window"][window]={}
        _,_,mask=five_state_geometry(va[["kind","side","line","is_star"]]); y=va.unit.to_numpy(dtype=np.float64)
        model_outputs={}
        for arm in ARMS:
            folder=root/window; oof=pd.read_parquet(folder/f"{arm}.parquet"); probs=oof[PRED].to_numpy(dtype=np.float64)
            if len(oof)!=len(va) or not np.array_equal(oof.match_id.to_numpy(dtype=np.int64),va.match_id.to_numpy(dtype=np.int64)):
                raise ValueError(f"OOF/validation row alignment mismatch: {window} {arm}")
            frame=va.copy().reset_index(drop=True)
            frame.loc[:,PRED]=probs; frame["ev_unit"]=probs@UNITS; frame["prob_unb"]=probs[:,2:].sum(axis=1)
            summary["metrics_by_window"][window][arm]=_metric(probs,y,frame)
            mirror=np.abs(probs-probs[opp][:,::-1])
            ev=probs@UNITS
            summary["invariants_by_window"][window][arm]={"mirror_probability_max_abs_diff":float(np.max(mirror,initial=0.)),"mirror_probability_mean_abs_diff":float(np.mean(mirror)),
                "opposite_ev_abs_mean":float(np.mean(np.abs(ev+ev[opp]))),"opposite_ev_max_abs":float(np.max(np.abs(ev+ev[opp]),initial=0.)),
                "probability_max_sum_error":float(np.max(np.abs(probs.sum(axis=1)-1.),initial=0.)),"max_illegal_mass":float(np.max(np.sum(np.where(np.column_stack([((mask>>i)&1).astype(bool) for i in range(5)]),0.,probs),axis=1),initial=0.))}
            picks,meta=_policy_pick(frame,probs,policy_module,f"P4_{arm}")
            summary["policy_by_window"][window][arm]={"metrics":_select_metrics(picks),"waves":len(meta.get("waves",[])),"selector_status":meta.get("status")}
            combined[arm].append(frame)
            model=__import__("lightgbm").Booster(model_file=str(folder/f"{arm}.lgb.txt"))
            if arm=="D_noclip": preproc,dec=pre,dec56
            else: preproc,dec=None,dec54
            prior=va[b4.MP].to_numpy(dtype=np.float64)
            routes=_perturb(va,model,arm,cols,preproc,dec,prior,probs,b4)
            all_pert.extend({"window":window,"arm":arm,**r} for r in routes)
            print(f"[2/6] {wi}/6 {window} {arm}: 48 路扰动完成",flush=True)
        role_sym.append(role_audit[window]["matrix"])
    summary["perturbation"]["records"]=all_pert
    for arm in ARMS:
        pool=pd.concat(combined[arm],ignore_index=True); p=pool[PRED].to_numpy(dtype=np.float64); y=pool.unit.to_numpy(dtype=np.float64)
        top_rank=np.argsort(-pool.ev_unit.to_numpy(dtype=float),kind="stable")[:max(1,int(np.ceil(pool.match_id.nunique()*.25)))]
        selected=pool.iloc[top_rank]
        summary["complexity"][arm]={"input_dim":64 if arm=="D_noclip" else 62,"output_feature_dim":64 if arm=="D_noclip" else 62,
            "fit_seconds_total":float(sum(r.get("fit_seconds") or 0. for r in ledger["fits"] if r.get("arm")==arm)),
            "model_size_bytes_max":max((r.get("model_bytes") or 0 for r in ledger["fits"] if r.get("arm")==arm),default=0),
            "max_peak_rss_mb":max((r.get("peak_rss_mb") or 0. for r in ledger["fits"] if r.get("arm")==arm),default=0),
            "top25":{"n":int(len(selected)),"nonloss_rate":float((selected.unit>=0).mean()),"unit_per_pick":float(selected.unit.mean()),"water_per_pick":float(settlement_pnl(selected.unit.to_numpy(float),selected.hk_odds.to_numpy(float)).mean())}}
    pool_metrics={}
    for arm in ARMS:
        frame=pd.concat(combined[arm],ignore_index=True)
        pool_metrics[arm]=_metric(frame[PRED].to_numpy(dtype=np.float64),frame.unit.to_numpy(dtype=np.float64),frame)
    for metric in ("five_state_logloss","five_state_rps","five_state_brier","unbeaten_brier","ic_ev_unit","top5_internal_ic"):
        by_window=[]
        for w in WINDOWS:
            d=summary["metrics_by_window"][w]["D_noclip"][metric]; a=summary["metrics_by_window"][w]["A_antisym_raw"][metric]
            by_window.append({"window":w,"D_noclip_minus_A_antisym_raw":None if d is None or a is None else float(d-a)})
        summary["paired_comparison"][metric]={"D_noclip_full_sample":pool_metrics["D_noclip"][metric],
            "A_antisym_raw_full_sample":pool_metrics["A_antisym_raw"][metric],
            "paired_full_sample_diff_D_minus_A":None if pool_metrics["D_noclip"][metric] is None or pool_metrics["A_antisym_raw"][metric] is None else float(pool_metrics["D_noclip"][metric]-pool_metrics["A_antisym_raw"][metric]),
            "by_window":by_window,"method":"全量逐行真实值配对后计算评分；IC 分别在全量预测与标签上重算。未用 rank(pct=True) 均值差。"}
    summary["paired_comparison"]["ev_ic_full_pool"]={"D_noclip":summary["metrics_by_window"][WINDOWS[0]][ARMS[0]]["ic_ev_unit"],"note":"逐窗全量指标已在 metrics_by_window；未用 rank(pct=True) 均值差。"}
    pool_a=pd.concat(combined[ARMS[0]],ignore_index=True); pool_b=pd.concat(combined[ARMS[1]],ignore_index=True)
    ic_a=float(spearmanr(pool_a.ev_unit.to_numpy(float),pool_a.unit.to_numpy(float)).statistic)
    ic_b=float(spearmanr(pool_b.ev_unit.to_numpy(float),pool_b.unit.to_numpy(float)).statistic)
    summary["paired_comparison"]["ev_ic_full_pool"]={"D_noclip_ic":ic_a,"A_antisym_raw_ic":ic_b,"ic_b_minus_ic_a":ic_b-ic_a,
        "method":"分别计算全量 IC 后直接相减；未使用 rank(pct=True) 排名均值差。"}
    summary["select_v4_online_pooled"]={}
    for arm in ARMS:
        rows=[summary["policy_by_window"][w][arm]["metrics"] for w in WINDOWS]
        n=sum(x["n"] for x in rows); nonloss=sum((x["nonloss_rate"] or 0.)*x["n"] for x in rows)
        unit_total=sum(x.get("unit_total",0.) for x in rows); water_total=sum(x.get("water_total",0.) for x in rows)
        summary["select_v4_online_pooled"][arm]={"n":n,"nonloss_rate":nonloss/n if n else None,
            "unit_total":unit_total,"unit_per_pick":unit_total/n if n else None,"water_total":water_total,
            "water_per_pick":water_total/n if n else None,"scope":"各非连续代表窗分别重置成熟历史，再合并已选单统计。"}
    summary["D_noclip_recommendation"]={"verdict":"CONDITIONAL",
        "reason":"六个非连续代表窗中四窗同时改变 clip 与静态角色，不能归因为纯 clip；两窗可单独观察 clip，但不足以支持跨 31 窗结论。候选保留为 P4 消融结论，不晋级生产。",
        "accuracy_stability_priority":"综合逐窗五态评分、Top-5 IC、统一策略不败率/单位收益与最大回撤；不得按收益单项晋级。"}
    _atomic_json(SUMMARY_PATH,summary)
    if SUMMARY_PATH.stat().st_size >= 250*1024: raise RuntimeError(f"summary exceeds 250 KB: {SUMMARY_PATH.stat().st_size}")
    _save_charts(summary)
    print(f"[6/6] 摘要 {SUMMARY_PATH.stat().st_size} bytes；2 张 300 DPI 图已写入 {CHARTS}；总耗时 {time.perf_counter()-started:.1f}s",flush=True)


if __name__ == "__main__": main()
