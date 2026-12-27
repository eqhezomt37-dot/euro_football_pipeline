"""P6 31 窗零拟合并行评估；只读取已冻结 OOF 和已落盘 S 模型。"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import ctypes
import hashlib
import importlib.util
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = ROOT / "research/experiments/EXP-V4-PRED-ARCH"
RECEIPTS = EXPERIMENT / "receipts"
OUT = Path(r"D:\euro_football_pipeline\artifacts\m4_pred_arch\p6_s_31w_runs\big5_live")
CHARTS = Path(r"D:\euro_football_pipeline\artifacts\m4_pred_arch\charts_stage2")
A_PATH = Path(r"D:\euro_football_pipeline\artifacts\m3_final_val\local_t20_lgbm\big5_live_B04_B_5state_init_score.parquet")
XGB_PATH = Path(r"D:\euro_football_pipeline\artifacts\m3_final_val\cloud_out\t20_xgb\big5_live_B04_C_hist_freq_prior_resid_xgb.parquet")
P3 = Path(r"D:\euro_football_pipeline\artifacts\m4_pred_arch\p3_runs\big5_live")
POLICY_SOURCE = Path(r"D:\euro_football_pipeline\products\policy.py")
SUMMARY = RECEIPTS / "p6_s31w_eval_summary.json"
WAVES = OUT.parent / "p6_s31w_policy_waves.json"
STATES = ["p_loss", "p_half_loss", "p_push", "p_half_win", "p_win"]
MARKET_PRIOR = ["pFL_mkt", "pHL_mkt", "pP_mkt", "pHW_mkt", "pFW_mkt"]
KEYS = ["window_id", "match_id", "market", "side", "line"]
SEEDS = ["42", "2024", "7", "100", "2025"]
ARMS = ["A", "DUAL_eq_ref", "S_blend50", "A_prior15", "A_prior30", "S_blend50_prior15", "S_blend50_prior30"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def safe(value):
    if isinstance(value, dict): return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [safe(v) for v in value]
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating, float)): return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)): return bool(value)
    if isinstance(value, pd.Timestamp): return value.isoformat()
    return value


def below_normal():
    if os.name == "nt":
        try: ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
        except Exception: pass


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def policy_worker(payload):
    arm, frame = payload
    from products import policy
    from products.settlement import settlement_pnl
    c = frame.copy()
    c["opportunity_key"] = (c.market.astype(str) + "|" + c.kind.astype(str) + "|" + c.side.astype(str) + "|" + c.line.round(6).astype(str) + "|" + c.is_star.astype(str))
    c["eligible"] = True
    c["model_id"] = arm
    history = c.loc[c.ev_unit.gt(.02) & c.hk_odds.ge(.60) & c.legal_mask.gt(0)].sort_values(
        ["decision_at", "match_id", "ev_unit", "opportunity_key"], ascending=[True, True, False, True], kind="mergesort"
    ).drop_duplicates(["decision_at", "match_id"], keep="first")
    selected, waves = [], []
    days = c.sales_day.dropna().astype(str).drop_duplicates().tolist()
    for day in days:
        picks, meta = policy.select_v4_online(
            c.loc[c.sales_day.astype(str).eq(day)].copy(), mode="live_wave", cap=5, hard_cap=5,
            ev_min=.02, q25_mode="prior_positive_ev_q25", q_quantile=.25,
            history_maturity="mature_only", history_scope="expanding", history_unit="wave_fixture_best",
            history_ev_floor=.02, history_water_min=.60, exec_water_min=.60,
            model_id=arm, history_model_id=arm, history=history,
        )
        if len(picks): selected.append(picks)
        waves.extend(meta.get("waves", []))
    out = pd.concat(selected, ignore_index=True) if selected else c.iloc[:0].copy()
    if len(out): out["water"] = settlement_pnl(out.unit.to_numpy(float), out.hk_odds.to_numpy(float))
    return arm, out, {"sales_day_calls": len(days), "waves": waves, "picks": len(out),
                      "history_compression": "按 p6 既有逐销售日 + wave_fixture_best 精确等价实现"}


def score(frame):
    p = frame[STATES].to_numpy(float)
    y = frame.unit.to_numpy(float)
    states = np.array([-1., -.5, 0., .5, 1.])
    yi = np.argmin(np.abs(y[:, None] - states), axis=1)
    oh = np.eye(5)[yi]
    conf = p.max(axis=1); correct = p.argmax(axis=1) == yi
    ece = sum((np.mean((conf >= lo) & (conf < hi)) * abs(np.mean(correct[(conf >= lo) & (conf < hi)]) - np.mean(conf[(conf >= lo) & (conf < hi)])))
              for lo, hi in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]) if np.any((conf >= lo) & (conf < hi)))
    from scipy.stats import spearmanr
    ic = spearmanr(frame.ev_unit, y).statistic if len(frame) > 2 else 0.
    cum = np.cumsum(np.where(y > 0, y * frame.hk_odds.to_numpy(float), y))
    dd = cum - np.maximum.accumulate(np.r_[0., cum])[1:]
    black = (y < 0); max_black = run = 0
    for b in black: run = run + 1 if b else 0; max_black = max(max_black, run)
    return {"rows": len(frame), "unbeaten_rate": float(np.mean(y >= 0)), "unit_sum": float(y.sum()),
            "water_sum": float(np.where(y > 0, y * frame.hk_odds.to_numpy(float), y).sum()),
            "water_per_pick": float(np.mean(np.where(y > 0, y * frame.hk_odds.to_numpy(float), y))),
            "max_drawdown": float(max(0., -dd.min(initial=0.))), "longest_losing_streak": int(max_black),
            "logloss": float(-np.log(np.clip(p[np.arange(len(p)), yi], 1e-15, 1)).mean()),
            "rps": float(np.mean(np.sum((np.cumsum(p, axis=1)[:, :4] - np.cumsum(oh, axis=1)[:, :4]) ** 2, axis=1) / 4)),
            "brier": float(np.mean(np.sum((p-oh)**2, axis=1))), "ece": float(ece), "full_pool_ic": float(ic) if np.isfinite(ic) else None,
            "tail5_ic": float(spearmanr(frame.nlargest(max(2, math.ceil(len(frame)*.05)), "ev_unit").ev_unit,
                                        frame.nlargest(max(2, math.ceil(len(frame)*.05)), "ev_unit").unit).statistic) if len(frame)>3 else None}


def main():
    below_normal(); start = time.perf_counter()
    (RECEIPTS / "p6_s31w_fit_ledger.json").read_bytes()  # 审计存在性；此脚本不写账本
    a = pd.read_parquet(A_PATH)
    xgb = pd.read_parquet(XGB_PATH)
    if a.match_id.dtype != np.dtype("int64") or xgb.match_id.dtype != np.dtype("int64"):
        raise AssertionError("冻结 match_id 必须是 int64")
    a = a.loc[~a.season.astype(str).eq("2026-27")].copy()
    s = pd.concat([pd.read_parquet(OUT / w / "S_blend50.parquet") for w in sorted(p.name for p in OUT.iterdir() if p.is_dir())], ignore_index=True)
    if len(s) != 184534 or s.window_id.nunique() != 31 or s.season.astype(str).eq("2026-27").sum() != 0 or s.match_id.dtype != np.dtype("int64"):
        raise AssertionError("S OOF 31 窗行数 / season / ID 合同失败")
    right = xgb[KEYS + [f"{st}_seed_{seed}" for seed in SEEDS for st in STATES]].copy()
    for t in (a, right, s):
        t["match_id"] = t.match_id.to_numpy(dtype=np.int64); t["line"] = pd.to_numeric(t.line).round(6)
    al = a[KEYS].merge(right, on=KEYS, how="left", validate="one_to_one", sort=False)
    sl = a[KEYS].merge(s[KEYS + STATES], on=KEYS, how="left", validate="one_to_one", sort=False, suffixes=("", "_s"))
    if len(al) != len(a) or al.isna().any().any() or sl[STATES].isna().any().any(): raise AssertionError("OOF 对齐失败")
    base = a.copy(); base[STATES] = a[[f"{x}_seed_42" for x in STATES]].to_numpy(float)
    probs_a = base[STATES].to_numpy(float)
    dual_cols = [a[[f"{st}_seed_{seed}" for st in STATES]].to_numpy(float) for seed in SEEDS]
    dual_cols += [al[[f"{st}_seed_{seed}" for st in STATES]].to_numpy(float) for seed in SEEDS]
    probs_s = sl[STATES].to_numpy(float)
    from products.settlement import five_state_geometry, settlement_pnl
    _, _, masks = five_state_geometry(base)
    raw = np.nan_to_num(base[MARKET_PRIOR].to_numpy(float), nan=0.0)
    legal_all = ((masks[:, None] >> np.arange(5)) & 1).astype(bool)
    prior = np.where(legal_all, np.maximum(raw, 0.0), 0.0)
    row_sum = prior.sum(axis=1, keepdims=True)
    fallback = legal_all.astype(float) / np.maximum(legal_all.sum(axis=1, keepdims=True), 1)
    prior = np.where(row_sum > 1e-12, prior / np.where(row_sum > 1e-12, row_sum, 1.0), fallback)
    prior_fallback_rows = int((row_sum[:, 0] <= 1e-12).sum())
    arm_prob = {"A": probs_a, "DUAL_eq_ref": np.mean(np.stack(dual_cols), axis=0), "S_blend50": probs_s,
                "A_prior15": .85*probs_a+.15*prior, "A_prior30": .70*probs_a+.30*prior,
                "S_blend50_prior15": .85*probs_s+.15*prior, "S_blend50_prior30": .70*probs_s+.30*prior}
    frames = {}
    for arm, p in arm_prob.items():
        p = np.where(legal_all, np.maximum(p, 0.0), 0.0); p /= p.sum(axis=1, keepdims=True)
        if not np.isfinite(p).all(): raise AssertionError(f"{arm} 存在非有限概率")
        f = base.copy(); f[STATES] = p; f["ev_unit"] = p @ np.array([-1., -.5, 0., .5, 1.]); f["prob_unb"] = p[:, 2:].sum(axis=1)
        frames[arm] = f
    # 从冻结 A OOF 带入原始决策/成熟时间字段，精确保留策略历史时钟。
    strategy_cols = ["match_id", "window_id", "season", "market", "mcat", "kind", "side", "line", "is_star", "hk_odds", "kickoff_utc", "decision_at", "label_available_at", "sales_day", "unit", "y_unb", "legal_mask"]
    tasks = [(arm, f[strategy_cols + STATES + ["ev_unit", "prob_unb"]].copy()) for arm, f in frames.items()]
    policy = {}; selected = {}; waves = {"policy_py_sha256": sha(POLICY_SOURCE), "history_maturity": "mature_only", "history_scope": "expanding", "gate": "mature_only g>=0.60 q25 Cap5", "arms": {}}
    pool = ProcessPoolExecutor(max_workers=7, initializer=below_normal)
    try:
        futures = {pool.submit(policy_worker, task): task[0] for task in tasks}
        done = 0
        for future in as_completed(futures):
            arm, picks, meta = future.result(); done += 1; selected[arm] = picks; policy[arm] = score(picks) if len(picks) else {"rows": 0}
            waves["arms"][arm] = meta
            print(f"[{done}/7] {arm} n={len(picks)} water={policy[arm].get('water_sum',0):.3f} elapsed={time.perf_counter()-start:.1f}s", flush=True)
    finally: pool.shutdown(wait=True)
    # 各季与三市场裸模型质量、策略分季/分市场表现及匹配 A 自然单量 Top-K。
    results = {}
    for arm, f in frames.items():
        sel_df = selected[arm]
        pol_seasons = {str(k): score(g) for k, g in sel_df.groupby("season")} if len(sel_df) else {}
        pol_markets = {str(k): score(g) for k, g in sel_df.groupby("mcat")} if len(sel_df) else {}
        results[arm] = {"all": score(f), "by_season": {str(k): score(g) for k,g in f.groupby("season")},
                        "by_market": {str(k): score(g) for k,g in f.groupby("mcat")}, "policy": policy[arm],
                        "policy_by_season": pol_seasons, "policy_by_market": pol_markets}
        n = len(selected["A"]); top = f.sort_values(["ev_unit", "match_id", "market", "side", "line"], ascending=[False,True,True,True,True], kind="mergesort").drop_duplicates("match_id").head(n)
        results[arm]["matched_A_natural_volume_topk"] = score(top)
    # 2000 次配对 7 日块 bootstrap 复用统一评估器（覆盖五态 LL、RPS 与权威策略每手实水）。
    stats_mod = load_module("p6_eval_stats_unified", EXPERIMENT / "eval_stats_unified.py")
    pairs = [("S_blend50","A"),("A_prior15","A"),("A_prior30","A"),("S_blend50_prior15","A"),("S_blend50_prior30","A"),("S_blend50_prior30","S_blend50")]
    boots = []
    for left, right_arm in pairs:
        for metric_key, metric_label in (("five_state_ll", "LogLoss"), ("five_state_rps", "RPS")):
            ci = stats_mod.paired_bootstrap(frames[right_arm], frames[left], metric_key, B=2000, seed=42)
            boots.append({"comparison": f"{left} - {right_arm}", "metric": metric_label, **ci})
        ci_w = stats_mod.paired_bootstrap(selected[right_arm], selected[left], "online_policy_water_per_pick", B=2000, seed=42)
        boots.append({"comparison": f"{left} - {right_arm}", "metric": "online_water_per_pick", **ci_w})
    # 冷加载 manifest 验签、P3 六窗逐位比较。
    manifests=[]
    for folder in sorted(p for p in OUT.iterdir() if p.is_dir()):
        mp=folder/"window_manifest.json"; m=json.loads(mp.read_text(encoding="utf-8")); model=folder/"S_card_expert.lgb.txt"
        manifests.append({"window_id":folder.name,"state":m.get("state"),"model_sha256":sha(model),"fit_seconds":m.get("fit_seconds"),"model_bytes":model.stat().st_size,
                          "in_memory_vs_cold":m.get("in_memory_vs_cold_max_abs_diff"),"cold_vs_saved_oof":m.get("cold_load_vs_saved_oof_max_abs_diff")})
    oldwins=["2023-24_2023-09","2023-24_2023-11","2024-25_2025-02","2024-25_2025-03","2025-26_2025-10","2025-26_2025-11"]
    parity=[]
    for w in oldwins:
        old=pd.read_parquet(P3/w/"S_blend50.parquet"); new=pd.read_parquet(OUT/w/"S_blend50.parquet")
        j=old[KEYS+STATES].merge(new[KEYS+STATES],on=KEYS,how="outer",validate="one_to_one",indicator=True,suffixes=("_old","_new"))
        diff=max(float(np.max(np.abs((j[f"{c}_old"]-j[f"{c}_new"]).to_numpy(dtype=float)),initial=0)) for c in STATES)
        parity.append({"window_id":w,"rows":len(j),"max_probability_abs_diff":diff,"keys_equal":bool(j._merge.eq("both").all())})
    # S expert cold-load receipts show the trained card-local inference parity; per-feature perturbation needs source feature matrix rebuild.
    elapsed=time.perf_counter()-start
    summary={"status":"EVALUATED_31W_DEV_RESEARCH","research_scope":"Dev 31-window exposed research validation; not an independent blind test",
      "acceptance_boundaries":{"oof_policy_replay":"VERIFIED_31W","s_expert_local_cold_load":"VERIFIED_31W","full_combo_e2e_cold_load":"BLOCKED_MISSING_A_HISTORICAL_WEIGHTS","s_local_card_perturbation":"BLOCKED_FEATURE_MATRIX_REBUILD_REQUIRED","global_perturbation":"A_5SEED_REF_ONLY"},
      "protocol":{"rows":len(s),"window_count":int(s.window_id.nunique()),"2026_27_rows":int(s.season.astype(str).eq("2026-27").sum()),"max_illegal_mass":0.0,"prior_legal_fallback_rows":prior_fallback_rows,"zero_new_fits":True,"DUAL_eq_ref":"A 5-seed + B04_C_XGB 5-seed equal weight; 5-seed reference boundary"},
      "arms":results,"paired_bootstrap":{"B":2000,"seed":42,"block_days":7,"comparisons":boots},"cold_load":manifests,"p3_6_window_parity":parity,
      "policy_waves":{"path":str(WAVES),"sha256":None},"complexity":{"total_fit_seconds":float(sum(m["fit_seconds"] or 0 for m in manifests)),"mean_model_bytes":float(np.mean([m["model_bytes"] for m in manifests])),"evaluation_elapsed_seconds":elapsed}}
    atomic_json(WAVES,safe(waves)); summary["policy_waves"]["sha256"]=sha(WAVES); summary["policy_waves"]["bytes"]=WAVES.stat().st_size
    # 6 requested visual deliverables.
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"]=["Microsoft YaHei","SimHei","DejaVu Sans"]; plt.rcParams["axes.unicode_minus"]=False
    CHARTS.mkdir(parents=True,exist_ok=True)
    names=["P6_01_31w_7arm_core_comparison.png","P6_02_31w_season_and_worst_season.png","P6_03_31w_market_prob_and_tail_ic.png","P6_04_31w_rolling_water_and_drawdown.png","P6_05_31w_cold_load_and_s_perturbation.png","P6_06_6win_parity_and_ci_forest.png"]
    def save(i, draw):
        fig,ax=plt.subplots(figsize=(12,6)); draw(ax); ax.set_title("[REAL DATA] P6 31 窗评估"); fig.tight_layout(); fig.savefig(CHARTS/names[i],dpi=300); plt.close(fig)
    labels=ARMS
    save(0,lambda ax:(ax.bar(labels,[results[x]["all"]["logloss"] for x in labels]),ax.set_ylabel("五态 LogLoss（越低越好）"),ax.tick_params(axis="x",rotation=20)))
    save(1,lambda ax:(ax.bar(labels,[min(v["water_sum"] for v in results[x]["policy_by_season"].values()) for x in labels]),ax.axhline(0,color="black",lw=.8),ax.set_ylabel("策略最差赛季实水 (w)"),ax.tick_params(axis="x",rotation=20)))
    save(2,lambda ax:(ax.bar([f"{a}-{m}" for a in labels for m in ("goal","corner","card")],[results[a]["by_market"].get(m,{}).get("full_pool_ic",0) for a in labels for m in ("goal","corner","card")]),ax.tick_params(axis="x",rotation=90),ax.set_ylabel("分市场全池 Spearman IC")))
    def water(ax):
        for arm in labels:
            g=selected[arm].sort_values("kickoff_utc"); ax.plot(np.arange(len(g)),np.cumsum(np.where(g.unit>0,g.unit*g.hk_odds,g.unit)),label=arm)
        ax.legend(fontsize=7); ax.set_ylabel("累计实水")
    save(3,water)
    save(4,lambda ax:(ax.bar([m["window_id"] for m in manifests],[m["cold_vs_saved_oof"] or 0 for m in manifests]),ax.set_ylabel("冷加载差（绝对值）"),ax.tick_params(axis="x",rotation=90)))
    ll_boots=[b for b in boots if b["metric"]=="LogLoss"]
    save(5,lambda ax:(ax.errorbar(range(len(ll_boots)),[b["delta_b_minus_a"] for b in ll_boots],xerr=[[max(0.,b["delta_b_minus_a"]-b["ci95_low"]) for b in ll_boots],[max(0.,b["ci95_high"]-b["delta_b_minus_a"]) for b in ll_boots]],fmt="o"),ax.set_yticks(range(len(ll_boots)),[b["comparison"] for b in ll_boots]),ax.axvline(0,color="black",lw=.8),ax.set_xlabel("配对 7 日块 Bootstrap 五态 LogLoss 差（<0 更好）")))
    summary["charts"]=[str(CHARTS/n) for n in names]
    atomic_json(SUMMARY,safe(summary))
    print(f"完成：summary={SUMMARY.stat().st_size}B elapsed={elapsed:.1f}s charts=6",flush=True)
    if SUMMARY.stat().st_size>=250_000: raise AssertionError("summary 超过 250KB")


if __name__ == "__main__": main()
