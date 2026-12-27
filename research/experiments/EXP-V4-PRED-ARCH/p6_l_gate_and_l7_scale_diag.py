"""P6：0-fit L31 前置门禁与 L7 跨市场统一标尺诊断。"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
MAIN = Path(r"D:\euro_football_pipeline")
LIVE = MAIN / "artifacts/m4_pred_arch/p3_runs/big5_live"
DUAL_PATH = ROOT / "artifacts/m3_v34_h2h/cache/v4_live_t20_dual_oof.parquet"
RAW_PATH = MAIN / "artifacts/m3_final_val/t20_pack/big5_live_dev_clean.parquet"
OUT = ROOT / "research/experiments/EXP-V4-PRED-ARCH/receipts"
CHARTS = MAIN / "artifacts/m4_pred_arch/charts_stage2"
WINDOWS = ("2023-24_2023-09", "2023-24_2023-11", "2024-25_2025-02", "2024-25_2025-03", "2025-26_2025-10", "2025-26_2025-11")
P = ["p_loss", "p_half_loss", "p_push", "p_half_win", "p_win"]
STATES = np.array([-1., -.5, 0., .5, 1.])
ARMS = ["A", "A_prior15", "A_prior30", "A80+L20", "A+L_eq", "S_blend50", "S_blend50_prior15", "S_blend50_prior30", "S_blend50_L20_all", "Dom_A80L20_S50", "DUAL_eq_ref"]
COLORS = {"goal": "#245B8F", "corner": "#E07A2D", "card": "#4C956C"}
plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False})


def read_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def finite(v):
    if isinstance(v, dict): return {str(k): finite(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [finite(x) for x in v]
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating, float)): return float(v) if np.isfinite(v) else None
    if isinstance(v, (np.bool_,)): return bool(v)
    if isinstance(v, pd.Timestamp): return v.isoformat()
    return v


def water(unit, odds):
    return np.where(unit > 0, unit * odds, unit)


def ic(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    return float(spearmanr(x[ok], y[ok]).statistic) if ok.sum() > 2 and np.std(x[ok]) and np.std(y[ok]) else None


def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1); out = 0.
    for i in range(bins):
        mask = (p >= edges[i]) & ((p < edges[i + 1]) if i < bins - 1 else (p <= edges[i + 1]))
        if mask.any(): out += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(out)


def day_col(df):
    return pd.to_datetime(df.kickoff_utc, utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).sub(pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d")


def top(df, pct=.25, gate=None):
    x = df if gate is None else df[df.hk_odds >= gate]
    x = x.sort_values(["ev_unit", "match_id", "market", "side", "line"], ascending=[False, True, True, True, True], kind="mergesort").drop_duplicates("match_id")
    return x.head(math.ceil(df.match_id.nunique() * pct)).copy()


def five_metrics(df):
    q = df[P].to_numpy(float); u = df.unit.to_numpy(float)
    yi = np.argmin(abs(u[:, None] - STATES[None, :]), axis=1)
    ll = -np.log(np.clip(q[np.arange(len(q)), yi], 1e-15, 1)).mean()
    cdf = np.cumsum(q, axis=1)[:, :4]; actual = np.cumsum(np.eye(5)[yi], axis=1)[:, :4]
    rps = np.mean(np.sum((cdf - actual) ** 2, axis=1)) / 4
    return float(ll), float(rps)


def path_stats(df):
    if df.empty: return {"n": 0, "unit_per_pick": 0., "water_per_pick": 0., "water_total": 0., "maxdd_w": 0., "longest_losing_streak": 0}
    x = df.sort_values(["kickoff_utc", "match_id", "market", "side", "line"], kind="mergesort").copy()
    x["sales_day"] = day_col(x); daily = x.groupby("sales_day").water.sum(); dd = daily.cumsum() - daily.cumsum().cummax()
    streak = best = 0
    for z in x.unit.to_numpy(float): streak = streak + 1 if z < 0 else 0; best = max(best, streak)
    return {"n": int(len(x)), "nonloss_rate": float((x.unit >= 0).mean()), "unit_per_pick": float(x.unit.mean()), "water_per_pick": float(x.water.mean()), "water_total": float(x.water.sum()), "maxdd_w": float(-dd.min()), "longest_losing_streak": int(best)}


def arm_metrics(df):
    ll, rps = five_metrics(df)
    bare = top(df)
    return {"five_state_ll": ll, "five_state_rps": rps, "full_ic": ic(df.ev_unit, df.unit), "bare_top25_water_per_pick": float(water(bare.unit, bare.hk_odds).mean()), "bare_top25_unit_per_pick": float(bare.unit.mean())}


def main():
    started = time.perf_counter(); print("[0/6] 固定 6 窗输入，0 fits", flush=True)
    from scripts import kaggle_m3_batch4_runner as b4
    from scripts import kaggle_m3_six_cell_map as base_runner
    from products.settlement import five_state_geometry
    p3 = read_module(ROOT / "research/experiments/EXP-V4-PRED-ARCH/p3_zero_retrain_combo_and_error_diag.py", "p3_helpers_readonly")
    stats = read_module(Path(__file__).with_name("eval_stats_unified.py"), "eval_stats_unified")
    pieces = {w: {} for w in WINDOWS}
    for i, w in enumerate(WINDOWS, 1):
        for name in ("A", "L", "S_blend50", "S_replace"):
            d = pd.read_parquet(LIVE / w / f"{name}.parquet"); d["match_id"] = pd.to_numeric(d.match_id, errors="raise").to_numpy(dtype=np.int64); d["window_id"] = w
            pieces[w][name] = d
        base_keys=pieces[w]["A"][["match_id","market","side","line"]].copy(); base_keys["line"]=base_keys.line.round(6)
        if base_keys.duplicated().any(): raise ValueError(f"{w} A OOF 存在重复机会键")
        for name in ("L","S_blend50","S_replace"):
            other=pieces[w][name][["match_id","market","side","line"]].copy(); other["line"]=other.line.round(6)
            if len(other)!=len(base_keys) or not other.reset_index(drop=True).equals(base_keys.reset_index(drop=True)):
                raise ValueError(f"{w} {name} OOF 未与 A 按机会键及顺序精确对齐")
        print(f"[{i}/6] 已读 {w} | {time.perf_counter()-started:.1f}s", flush=True)
    base = pd.concat([pieces[w]["A"] for w in WINDOWS], ignore_index=True)
    if len(base) != 37376 or base.match_id.nunique() != 1045: raise ValueError("六窗基线行数/场次数不匹配")
    _, _, bits = five_state_geometry(base[["kind", "side", "line", "is_star"]].copy())
    legal = np.column_stack([((bits >> j) & 1).astype(bool) for j in range(5)])
    frames = {n: pd.concat([pieces[w][n] for w in WINDOWS], ignore_index=True) for n in ("A", "L", "S_blend50", "S_replace")}
    for df in frames.values(): df["match_id"] = df.match_id.to_numpy(dtype=np.int64)
    s_a=frames["A"][P].to_numpy(float); s_mix=frames["S_blend50"][P].to_numpy(float); s_expert=frames["S_replace"][P].to_numpy(float); s_card=frames["A"].mcat.eq("card").to_numpy()
    s_parity=.5*s_a[s_card]+.5*s_expert[s_card]; s_parity/=s_parity.sum(axis=1,keepdims=True)
    s_card_diff=float(np.max(abs(s_parity-s_mix[s_card]),initial=0.)); s_other_diff=float(np.max(abs(s_mix[~s_card]-s_a[~s_card]),initial=0.))
    if s_card_diff>1e-12 or s_other_diff>1e-12: raise ValueError(f"S_blend50 固定定义校验失败: card={s_card_diff}, other={s_other_diff}")
    frames["S_card_expert"] = frames["S_replace"]
    for name, left, right, weight in (("A80+L20", "A", "L", .8), ("A+L_eq", "A", "L", .5), ("S_blend50_L20_all", "S_blend50", "L", .8)):
        q = weight * frames[left][P].to_numpy(float) + (1-weight) * frames[right][P].to_numpy(float); q[~legal] = 0.; q /= q.sum(axis=1, keepdims=True)
        z = frames[left].copy(); z[P] = q; z["ev_unit"] = q @ STATES; z["prob_unb"] = q[:, 2:].sum(axis=1); frames[name] = z
    raw = pd.read_parquet(RAW_PATH); raw["match_id"] = pd.to_numeric(raw.match_id, errors="raise").to_numpy(dtype=np.int64)
    prepared = base_runner.prepare(raw, "big5_live", base_runner.load_config(), allow_m008_floor_proxy=True)
    prior_frame = b4.enrich(b4.contract_quotes(prepared), "B04_B"); mp = list(b4.MP)
    pr = prior_frame[["match_id", "market", "side", "line", *mp]].copy(); pr["match_id"] = pr.match_id.to_numpy(dtype=np.int64); pr["line"] = pd.to_numeric(pr.line).round(6)
    keys = base[["match_id", "market", "side", "line"]].copy(); keys["line"] = keys.line.round(6)
    matched = keys.merge(pr, on=["match_id", "market", "side", "line"], how="left", validate="one_to_one")
    if matched[mp].isna().any().any(): raise ValueError("B04_B 理论先验对六窗未完整键对齐")
    prior = matched[mp].to_numpy(float); prior[~legal] = 0.; prior /= prior.sum(axis=1, keepdims=True)
    prior_contract={"max_illegal_mass":float(np.max(np.where(legal,0.,prior),initial=0.)),"max_sum_err":float(np.max(abs(prior.sum(axis=1)-1)))}
    if prior_contract["max_illegal_mass"]!=0. or prior_contract["max_sum_err"]>=1e-12: raise ValueError(f"B04_B 合法五态先验不满足约束: {prior_contract}")
    del raw, prepared, prior_frame, pr, matched
    for alpha, suffix in ((.15, "15"), (.30, "30")):
        for base_name, out_name in (("A", f"A_prior{suffix}"), ("S_blend50", f"S_blend50_prior{suffix}")):
            q = (1-alpha) * frames[base_name][P].to_numpy(float) + alpha * prior; q[~legal] = 0.; q /= q.sum(axis=1, keepdims=True)
            z = frames[base_name].copy(); z[P] = q; z["ev_unit"] = q @ STATES; z["prob_unb"] = q[:, 2:].sum(axis=1); frames[out_name] = z
    dom = frames["A"].copy(); mask = dom.mcat.eq("card").to_numpy(); q = .8 * frames["A"][P].to_numpy(float) + .2 * frames["L"][P].to_numpy(float); q[mask] = frames["S_blend50"][P].to_numpy(float)[mask]; q[~mask] *= legal[~mask]; q[~mask] /= q[~mask].sum(axis=1, keepdims=True); dom[P] = q; dom["ev_unit"] = q @ STATES; dom["prob_unb"] = q[:, 2:].sum(axis=1); frames["Dom_A80L20_S50"] = dom
    if float(np.max(abs(dom.loc[mask, P].to_numpy(float)-frames["S_blend50"].loc[mask, P].to_numpy(float)))) != 0.: raise ValueError("Dom card 与 S_blend50 不完全相同")
    for arm, df in frames.items():
        df["water"] = water(df.unit.to_numpy(float), df.hk_odds.to_numpy(float)); df["match_id"] = df.match_id.to_numpy(dtype=np.int64)
    # DUAL 严格按六窗的完整机会键 1:1 合并。
    dual = pd.read_parquet(DUAL_PATH); dual["match_id"] = pd.to_numeric(dual.match_id, errors="raise").to_numpy(dtype=np.int64)
    if "market" not in dual: dual = dual.rename(columns={"market_key": "market"})
    if "side" not in dual: dual = dual.rename(columns={"side_tag": "side"})
    dual["line"] = pd.to_numeric(dual.line).round(6); keys = ["match_id", "market", "side", "line"]
    sel = base[keys + ["window_id"]].copy(); sel["line"] = sel.line.round(6)
    dual = dual.merge(sel, on=keys, how="inner", validate="one_to_one")
    if len(dual) != len(base): raise ValueError(f"DUAL 非 1:1 六窗覆盖：{len(dual)}")
    dual["ev_unit"] = dual[P].to_numpy(float) @ STATES; dual["prob_unb"] = dual[P[2:]].sum(axis=1); dual["water"] = water(dual.unit.to_numpy(float), dual.hk_odds.to_numpy(float)); frames["DUAL_eq_ref"] = dual
    print(f"[2/6] 固定组合与 B04_B 先验完成，{len(base)} 行 | {time.perf_counter()-started:.1f}s", flush=True)
    # 机会级合法态与归一化断言，覆盖全部新组合。
    for arm in ARMS[:-1]:
        q = frames[arm][P].to_numpy(float)
        illegal = float(np.max(np.where(legal, 0., q), initial=0.))
        if illegal != 0. or float(np.max(abs(q.sum(axis=1)-1))) >= 1e-12: raise ValueError(f"五态先验/组合非法概率：{arm}")
    policy_path = MAIN / "products/policy.py"
    policy = read_module(policy_path, "v4_policy_authoritative_readonly_p6")
    policy_sha = hashlib.sha256(policy_path.read_bytes()).hexdigest()
    timing = dual[["match_id", "market", "side", "line", "decision_at", "label_available_at"]].copy(); timing["line"] = timing.line.round(6)
    selected = {}; policy_results = {}
    for arm, source in frames.items():
        cand = source.copy(); cand["line"] = cand.line.round(6)
        if arm != "DUAL_eq_ref": cand = cand.merge(timing, on=keys, how="left", validate="one_to_one", suffixes=("", "_dual"))
        if cand[["decision_at", "label_available_at"]].isna().any().any(): raise ValueError(f"{arm} policy timing 缺失")
        cand["opportunity_key"] = cand.match_id.astype("int64").astype(str) + "|" + cand.market.astype(str) + "|" + cand.side.astype(str) + "|" + cand.line.map(lambda v: f"{float(v):.4f}")
        cand["eligible"] = True; cand["status"] = "scheduled"; cand["legal_mask"] = True; cand["sales_day"] = day_col(cand)
        picks, meta = policy.select_v4_online(cand, history=None, model_id=arm, mode="live_wave", history_maturity="mature_only", history_scope="expanding", history_unit="wave_fixture_best", history_ev_floor=.02, ev_min=.02, q25_mode="prior_positive_ev_q25", q_quantile=.25, history_water_min=.60, exec_water_min=.60, cap=5, hard_cap=5, warmup_action="ev_only")
        picks = picks.copy(); picks["water"] = water(picks.unit.to_numpy(float), picks.hk_odds.to_numpy(float)); selected[arm] = picks
        waves = pd.DataFrame(meta.get("waves", [])); qcol = next((c for c in ("q25_threshold", "q25", "threshold") if c in waves), None)
        qvals = pd.to_numeric(waves[qcol], errors="coerce").dropna() if qcol else pd.Series(dtype=float)
        all_days = pd.Index(cand.sales_day.unique())
        days = picks.assign(sales_day=day_col(picks)).groupby("sales_day").size().reindex(all_days,fill_value=0) if len(picks) else pd.Series(0,index=all_days,dtype=int)
        st = path_stats(picks); st["market_share"] = picks.mcat.value_counts(normalize=True).to_dict() if len(picks) else {}
        st["q25_threshold"] = {"mean": float(qvals.mean()) if len(qvals) else None, "median": float(qvals.median()) if len(qvals) else None, "p90": float(qvals.quantile(.9)) if len(qvals) else None}
        st["cap5_daily"] = {"days": int(len(days)), "cap5_touch_share": float(days.ge(5).mean()) if len(days) else 0., "daily_pick_p50": float(days.median()) if len(days) else 0., "daily_pick_p90": float(days.quantile(.9)) if len(days) else 0.}
        st["by_market"] = {m: {"n": int(len(z)), "share": float(len(z)/len(picks)) if len(picks) else 0., "nonloss_rate": float((z.unit>=0).mean()) if len(z) else None, "water_per_pick": float(z.water.mean()) if len(z) else None, "water_total": float(z.water.sum()) if len(z) else 0.} for m, z in picks.groupby("mcat")}
        policy_results[arm] = st
    print(f"[3/6] 权威选择器完成，SHA={policy_sha[:12]} | {time.perf_counter()-started:.1f}s", flush=True)
    result = {"protocol": {"windows": list(WINDOWS), "n_rows": int(len(base)), "n_matches": int(base.match_id.nunique()), "zero_new_fits": True, "zero_calibration_fits": True, "zero_strategy_search": True, "no_2026_27": True, "S_blend50_max_abs_reconstruction_diff_card":s_card_diff,"S_blend50_max_abs_diff_noncard_vs_A":s_other_diff,"B04_B_prior_contract":prior_contract,"non_contiguous_six_window_caveat": "六个非连续代表窗不等同 31 窗自然单量；仅作 0-fit 前置门禁。", "policy_py_sha256": policy_sha}, "preregistered_min_increment_criteria": {"M1": "S_blend50_L20_all 在 5 态 LogLoss 上同时优于 S_blend50_prior15 与 S_blend50_prior30 至少 -0.0005（且两项 7 日块 Bootstrap 95% CI 上界 < 0），或 A+L_eq 优于 A_prior30 至少 -0.0005 且 95% CI 上界 < 0。", "M2": "S_blend50_L20_all 对 prior15/30 同时满足以下至少 2 项：(a) Bare Top-25% 每手实水 >= +0.015；(b) mature_only g0.60 q25 Cap5 每手实水 >= +0.015 且 MaxDD 不恶化；(c) 全池 IC >= +0.0020 且 Top-25% 多元回归控制 EV_prior 后 L 正交残差斜率 >= +0.15。", "p_value_note": "p 值不显著不代表等价。", "bootstrap": {"block_days": 7, "B": 2000, "seed": 42, "corrections": ["Holm", "BH"]}}, "arms": {}, "l_gate": {}, "l7": {"competition": {}, "scale_counterfactual": {}, "policy": policy_results}, "zero_fit_ledger": {"new_fits": 0, "calibration_fits": 0, "strategy_searches": 0}}
    for arm in ARMS:
        df = frames[arm]; st = {"rows": int(len(df)), "matches": int(df.match_id.nunique()), "five_state_ll_rps": dict(zip(("ll", "rps"), five_metrics(df))), "full_ic": ic(df.ev_unit, df.unit), "bare_top25": path_stats(top(df))}
        st["market"] = {}
        for m in ("goal", "corner", "card"):
            z = df[df.mcat.eq(m)].copy(); own = top(z); t5 = z.nlargest(max(1, math.ceil(len(z)*.05)), "ev_unit")
            mu = z.ev_unit.to_numpy(float); std = float(np.std(mu)); quant = np.quantile(mu, [.5,.75,.9,.95,.99])
            ll, rps = five_metrics(z); tail = top(z)
            st["market"][m] = {"n": int(len(z)), "ic": ic(z.ev_unit,z.unit), "top5_ic": ic(t5.ev_unit,t5.unit), "own_top25": {"n":int(len(own)),"nonloss_rate":float((own.unit>=0).mean()),"unit_per_pick":float(own.unit.mean()),"water_per_pick":float(own.water.mean())}, "ev_unit": {"mean":float(mu.mean()),"std":std,"p50":float(quant[0]),"p75":float(quant[1]),"p90":float(quant[2]),"p95":float(quant[3]),"p99":float(quant[4]),"positive_share":float((mu>0).mean()),"ge_002_share":float((mu>=.02).mean())}, "calibration": {"five_state_ll":ll,"five_state_rps":rps,"nonloss_ece_10":ece(z.prob_unb.to_numpy(float), z.y_unb.to_numpy(float)), "ev_calib_bias_full":float((z.ev_unit-z.unit).mean()), "ev_calib_bias_top25":float((tail.ev_unit-tail.unit).mean())}}
        gm, cm, card = st["market"]["goal"], st["market"]["corner"], st["market"]["card"]
        st["cross_market_scale_ratios"] = {"card_q90_goal_q90": card["ev_unit"]["p90"]/gm["ev_unit"]["p90"] if gm["ev_unit"]["p90"] else None, "card_q95_goal_q95": card["ev_unit"]["p95"]/gm["ev_unit"]["p95"] if gm["ev_unit"]["p95"] else None, "card_std_goal_std": card["ev_unit"]["std"]/gm["ev_unit"]["std"] if gm["ev_unit"]["std"] else None, "corner_std_goal_std": cm["ev_unit"]["std"]/gm["ev_unit"]["std"] if gm["ev_unit"]["std"] else None}
        result["arms"][arm] = st
    print(f"[4/6] 市场内排序、尺度与校准完成 | {time.perf_counter()-started:.1f}s", flush=True)
    def winner_rows(df, gate=None):
        z = df if gate is None else df[df.hk_odds.ge(gate)]
        return z.sort_values(["match_id", "ev_unit", "mcat", "market", "side", "line"], ascending=[True, False, True, True, True, True], kind="mergesort").drop_duplicates("match_id").set_index("match_id")
    def winners(df, gate=None):
        return winner_rows(df,gate).mcat
    comp = {}
    for arm, df in frames.items():
        comp[arm] = {}
        for label, gate in (("bare", None), ("hk_ge_060", .60)):
            win = winners(df, gate); counts = win.value_counts(normalize=True).to_dict()
            comp[arm][label] = {"n_matches": int(len(win)), "winner_market_share": {m: float(counts.get(m, 0.)) for m in ("goal", "corner", "card")}}
    flip = {}
    for arm in ("S_blend50", "S_blend50_prior15", "S_blend50_prior30", "S_blend50_L20_all", "Dom_A80L20_S50"):
        wa, wb = winner_rows(frames["A"]), winner_rows(frames[arm]); ids=wa.index.intersection(wb.index); a,b=wa.loc[ids],wb.loc[ids]
        changed=ids[a.mcat.to_numpy()!=b.mcat.to_numpy()]
        flip[arm] = {"flipped_matches": int(len(changed)), "share": float(len(changed)/len(ids)), "from_market": a.loc[changed].mcat.value_counts().to_dict(), "to_market": b.loc[changed].mcat.value_counts().to_dict(), "winner_nonloss_rate_delta":float((b.unit>=0).mean()-(a.unit>=0).mean()), "winner_water_per_pick_delta":float(b.water.mean()-a.water.mean()), "winner_water_total_delta":float(b.water.sum()-a.water.sum())}
    result["l7"]["competition"] = {"market_winner_shares": comp, "versus_A_flips": flip}
    # 纯尺度反事实：各市场内 EV 做 A 的均值/标准差仿射映射，保持排序完全不变。
    scale_cf = {}
    for arm in ("Dom_A80L20_S50", "S_blend50_L20_all", "S_blend50_prior15", "S_blend50_prior30"):
        z = frames[arm].copy(); transformed = z.ev_unit.to_numpy(float).copy()
        for m in ("goal", "corner", "card"):
            ix = z.mcat.eq(m).to_numpy(); src = transformed[ix]; ref = frames["A"].loc[ix, "ev_unit"].to_numpy(float)
            sd = np.std(src); transformed[ix] = (src - np.mean(src)) * (np.std(ref)/sd if sd else 0.) + np.mean(ref)
        raw_w, cf_w = winners(z), winners(z.assign(ev_unit=transformed))
        pure={m:float(cf_w.value_counts(normalize=True).get(m,0.)) for m in ("goal","corner","card")}
        total={m:float(raw_w.value_counts(normalize=True).get(m,0.)-winners(frames["A"]).value_counts(normalize=True).get(m,0.)) for m in ("goal","corner","card")}
        drift={m:float(pure[m]-raw_w.value_counts(normalize=True).get(m,0.)) for m in ("goal","corner","card")}
        scale_cf[arm] = {"raw_share": comp[arm]["bare"]["winner_market_share"], "pure_scale_share": pure, "market_share_change_vs_A":total,"scale_only_share_delta":drift,"rank_change_residual_share_delta":{m:float(total[m]-drift[m]) for m in ("goal","corner","card")},"market_rank_preserved": True}
    result["l7"]["scale_counterfactual"] = scale_cf
    # M2(c): Top 25% 中用多元 OLS 的闭式残差化斜率，控制 prior EV 增量。
    regressions = {}
    for prior_arm in ("S_blend50_prior15", "S_blend50_prior30"):
        a = frames["S_blend50"]; l = frames["S_blend50_L20_all"]; pr = frames[prior_arm]
        selidx = top(l).index
        y = l.loc[selidx, "unit"].to_numpy(float)-a.loc[selidx,"ev_unit"].to_numpy(float)
        xl = l.loc[selidx,"ev_unit"].to_numpy(float)-a.loc[selidx,"ev_unit"].to_numpy(float)
        xp = pr.loc[selidx,"ev_unit"].to_numpy(float)-a.loc[selidx,"ev_unit"].to_numpy(float)
        X = np.column_stack([np.ones(len(y)), xl, xp]); beta = np.linalg.lstsq(X,y,rcond=None)[0]
        regressions[prior_arm] = {"top25_n":int(len(y)),"L_net_slope_control_prior":float(beta[1]),"prior_slope_control_L":float(beta[2]),"interpretation":"OLS coefficient; descriptive, not causal."}
    # 固定 9 组关键配对 × 5 指标；每个比较族按 metric 各自校正 Holm/BH。
    comparisons = [("S_blend50_prior15","S_blend50_L20_all"),("S_blend50_prior30","S_blend50_L20_all"),("S_blend50","S_blend50_L20_all"),("A_prior30","A+L_eq"),("A_prior15","A80+L20"),("S_blend50","S_blend50_prior15"),("S_blend50","S_blend50_prior30")]
    # policy pick water 重采样保留原始挑选集合；其值按同窗七日块配对估计。
    tests = []
    stats_total = len(comparisons) * 5; stats_done = 0; stats_started = time.perf_counter()
    for left, right in comparisons:
        for metric in ("five_state_ll","five_state_rps","full_ic","bare_top25_water_per_pick","online_policy_water_per_pick"):
            if metric == "online_policy_water_per_pick":
                a = selected[left].copy(); b = selected[right].copy()
                # 按完整场次标记到各自窗，再交给统一的 7 日块重采样。
                for df in (a,b):
                    df["window_id"] = df.match_id.map(base.drop_duplicates("match_id").set_index("match_id").window_id)
            else: a,b = frames[left],frames[right]
            stat = stats.paired_bootstrap(a,b,metric,B=2000,seed=42)
            tests.append({"comparison":f"{right} - {left}","metric":metric,**stat})
            stats_done += 1
            elapsed = time.perf_counter() - stats_started
            eta = elapsed / stats_done * (stats_total - stats_done)
            print(f"[统计 {stats_done}/{stats_total}] {right} - {left} | {metric} | 本段 {elapsed:.1f}s，预计剩余 {eta:.1f}s", flush=True)
    # 区间与点估计的相对位置只作诊断；统计结果不得为强制覆盖而改写。
    for row in tests:
        delta=row["delta_b_minus_a"]
        if row["metric"]=="full_ic":
            right,left=row["comparison"].split(" - ",1)
            expected=float(ic(frames[right].ev_unit,frames[right].unit)-ic(frames[left].ev_unit,frames[left].unit))
            assert math.isclose(delta,expected,rel_tol=0.,abs_tol=1e-12), f"full_ic 点估计不匹配真实 Spearman 差：{row['comparison']}"
    for metric in ("five_state_ll","five_state_rps","full_ic","bare_top25_water_per_pick","online_policy_water_per_pick"):
        group=[x for x in tests if x["metric"]==metric]; stats.adjust_pvalues(group,"holm"); stats.adjust_pvalues(group,"bh")
    result["l_gate"]={"paired_bootstrap":tests,"top25_orthogonal_regression":regressions,"bootstrap_self_checks":{"point_vs_ci_is_diagnostic_only":True,"full_ic_uses_true_spearman_delta":True}}
    # M1 requires material delta and a CI wholly below zero.
    bycomp={x["comparison"]:x for x in tests if x["metric"]=="five_state_ll"}
    def llsig(name): return bycomp[name]["delta_b_minus_a"] <= -.0005 and bycomp[name]["ci95_high"] < 0
    m1 = (llsig("S_blend50_L20_all - S_blend50_prior15") and llsig("S_blend50_L20_all - S_blend50_prior30")) or llsig("A+L_eq - A_prior30")
    m2_detail={}
    for prior_arm in ("S_blend50_prior15","S_blend50_prior30"):
        def stat(compname, metric): return next(x for x in tests if x["comparison"]==compname and x["metric"]==metric)
        bare = stat(f"S_blend50_L20_all - {prior_arm}","bare_top25_water_per_pick")["delta_b_minus_a"]
        on = stat(f"S_blend50_L20_all - {prior_arm}","online_policy_water_per_pick")["delta_b_minus_a"]
        dd = policy_results["S_blend50_L20_all"]["maxdd_w"]-policy_results[prior_arm]["maxdd_w"]
        idelta = stat(f"S_blend50_L20_all - {prior_arm}","full_ic")["delta_b_minus_a"]
        slope=regressions[prior_arm]["L_net_slope_control_prior"]
        pass_count=sum((bare>=.015,on>=.015 and dd<=0,idelta>=.002 and slope>=.15))
        m2_detail[prior_arm]={"bare_water_delta":bare,"online_water_delta":on,"online_maxdd_delta":dd,"full_ic_delta":idelta,"L_net_slope_control_prior":slope,"criteria_passed":int(pass_count)}
    m2 = all(x["criteria_passed"]>=2 for x in m2_detail.values())
    result["l_gate"]["criteria_measurements"]={"M1_pass":bool(m1),"M2_pass":bool(m2),"M2_by_prior":m2_detail,"recommended_l_31w_action":"RELEASE_L_31W" if m1 and m2 else "HOLD_OR_SKIP_L_31W","decision_rule":"Release only when both preregistered M1 and M2 pass; this is a six-window pre-gate, not a 31-window fit authorization."}
    print(f"[5/6] Bootstrap 与程序化门禁完成，M1={m1} M2={m2} | {time.perf_counter()-started:.1f}s", flush=True)
    # CSV 汇总及三张 300 DPI 科研图。
    rows=[]
    for arm in ARMS:
        for market in ("goal","corner","card"):
            x=result["arms"][arm]["market"][market]
            rows.append({"arm":arm,"market":market,"n":x["n"],"ic":x["ic"],"top5_ic":x["top5_ic"],"ev_mean":x["ev_unit"]["mean"],"ev_std":x["ev_unit"]["std"],"ev_p90":x["ev_unit"]["p90"],"ev_p95":x["ev_unit"]["p95"],"bias_full":x["calibration"]["ev_calib_bias_full"],"bias_top25":x["calibration"]["ev_calib_bias_top25"],"independent_top25_nonloss":x["own_top25"]["nonloss_rate"],"independent_top25_water":x["own_top25"]["water_per_pick"]})
    summary=pd.DataFrame(rows); OUT.mkdir(parents=True,exist_ok=True); CHARTS.mkdir(parents=True,exist_ok=True)
    summary.to_csv(OUT/"l7_market_scale_summary.csv",index=False,encoding="utf-8-sig")
    # Figure 1: prior/L frontier with block-bootstrap CIs.
    fig, axes=plt.subplots(1,3,figsize=(17,5)); pairs=[("A_prior15","A80+L20"),("A_prior30","A+L_eq"),("S_blend50_prior15","S_blend50_L20_all"),("S_blend50_prior30","S_blend50_L20_all")]
    labels=["A: L20 − prior15","A: L50 − prior30","S: L20 − prior15","S: L20 − prior30"]
    llmeans=[]; llerr=[]; bare=[]; bareerr=[]; online=[]; onlineerr=[]; dd=[]
    for left,right in pairs:
        def paired(metric): return next(x for x in tests if x["comparison"]==f"{right} - {left}" and x["metric"]==metric)
        ll=paired("five_state_ll"); bw=paired("bare_top25_water_per_pick"); ow=paired("online_policy_water_per_pick")
        llmeans.append(ll["delta_b_minus_a"]); llerr.append([max(0.,ll["delta_b_minus_a"]-ll["ci95_low"]),max(0.,ll["ci95_high"]-ll["delta_b_minus_a"])])
        bare.append(bw["delta_b_minus_a"]); bareerr.append([max(0.,bw["delta_b_minus_a"]-bw["ci95_low"]),max(0.,bw["ci95_high"]-bw["delta_b_minus_a"])])
        online.append(ow["delta_b_minus_a"]); onlineerr.append([max(0.,ow["delta_b_minus_a"]-ow["ci95_low"]),max(0.,ow["ci95_high"]-ow["delta_b_minus_a"])])
        dd.append(policy_results[right]["maxdd_w"]-policy_results[left]["maxdd_w"])
    colors=["#8798aa","#8798aa","#2a9d8f","#2a9d8f"]
    axes[0].bar(labels,llmeans,color=colors,yerr=np.array(llerr).T,capsize=3); axes[0].axhline(0,color="black",lw=.7); axes[0].set_title("5-state LogLoss delta"); axes[0].tick_params(axis="x",rotation=25)
    axes[1].bar(labels,bare,color=colors,yerr=np.array(bareerr).T,capsize=3); axes[1].axhline(0,color="black",lw=.7); axes[1].set_title("Bare Top-25% water delta"); axes[1].tick_params(axis="x",rotation=25)
    axes[2].bar(labels,online,color=colors,yerr=np.array(onlineerr).T,capsize=3); axes[2].axhline(0,color="black",lw=.7); axes[2].set_title("Online water delta"); axes[2].tick_params(axis="x",rotation=25); ax2=axes[2].twinx(); ax2.plot(range(4),dd,color="#c44e52",marker="o"); ax2.set_ylabel("MaxDD delta (w)")
    fig.tight_layout(); fig.savefig(CHARTS/"L7_01_prior_vs_L_frontier.png",dpi=300); plt.close(fig)
    # Figure 2: EV tails/std, full-vs-tail bias, market-internal IC.
    fig,axes=plt.subplots(1,3,figsize=(15,4.5)); chosen=["A","S_blend50","S_blend50_prior15","S_blend50_prior30","S_blend50_L20_all","Dom_A80L20_S50"]
    xx=np.arange(len(chosen)); width=.23
    for j,m in enumerate(("goal","corner","card")):
        vals=[result["arms"][a]["market"][m]["ev_unit"]["p90"] for a in chosen]; axes[0].bar(xx+(j-1)*width,vals,width,label=m,color=COLORS[m])
    axes[0].set_xticks(xx,chosen,rotation=30,ha="right"); axes[0].set_title("Cross-market EV P90"); axes[0].legend()
    for j,m in enumerate(("goal","corner","card")):
        full=[result["arms"][a]["market"][m]["calibration"]["ev_calib_bias_full"] for a in chosen]; tail=[result["arms"][a]["market"][m]["calibration"]["ev_calib_bias_top25"] for a in chosen]
        axes[1].plot(xx,np.array(tail)-np.array(full),marker="o",label=m,color=COLORS[m])
    axes[1].axhline(0,color="black",lw=.7); axes[1].set_xticks(xx,chosen,rotation=30,ha="right"); axes[1].set_title("EV bias: Top-25% minus full"); axes[1].legend()
    for j,m in enumerate(("goal","corner","card")):
        axes[2].plot(xx,[result["arms"][a]["market"][m]["ic"] for a in chosen],marker="o",label=m,color=COLORS[m])
    axes[2].set_xticks(xx,chosen,rotation=30,ha="right"); axes[2].set_title("Market-internal full-pool IC"); axes[2].legend()
    fig.tight_layout(); fig.savefig(CHARTS/"L7_02_cross_market_ev_scale_and_calib.png",dpi=300); plt.close(fig)
    # Figure 3: winner mix, scale-only shift, policy market share / contribution.
    fig,axes=plt.subplots(1,3,figsize=(15,4.5)); cand=["A","S_blend50","S_blend50_prior15","S_blend50_prior30","S_blend50_L20_all","Dom_A80L20_S50"]
    x=np.arange(len(cand)); width=.25
    for j,m in enumerate(("goal","corner","card")): axes[0].bar(x+(j-1)*width,[comp[a]["bare"]["winner_market_share"][m] for a in cand],width,label=m,color=COLORS[m])
    axes[0].set_xticks(x,cand,rotation=30,ha="right"); axes[0].set_title("Same-match winning market"); axes[0].legend()
    for j,m in enumerate(("goal","corner","card")): axes[1].bar(x+(j-1)*width,[scale_cf.get(a,{}).get("scale_only_share_delta",{}).get(m,0.) for a in cand],width,label=m,color=COLORS[m])
    axes[1].axhline(0,color="black",lw=.7); axes[1].set_xticks(x,cand,rotation=30,ha="right"); axes[1].set_title("Pure scale drift share change")
    for j,m in enumerate(("goal","corner","card")):
        axes[2].bar(x+(j-1)*width,[policy_results[a]["by_market"].get(m,{}).get("water_total",0.) for a in cand],width,label=f"{m} water",color=COLORS[m])
    axes[2].set_xticks(x,cand,rotation=30,ha="right"); axes[2].set_title("Online policy share and water")
    share_ax=axes[2].twinx()
    for m in ("goal","corner","card"):
        share_ax.plot(x,[policy_results[a]["by_market"].get(m,{}).get("share",0.) for a in cand],color=COLORS[m],marker=".",linestyle="--",label=f"{m} share")
    share_ax.set_ylabel("Market share"); handles,labels=axes[2].get_legend_handles_labels(); h2,l2=share_ax.get_legend_handles_labels(); axes[2].legend(handles+h2,labels+l2,fontsize=7,ncol=2)
    fig.tight_layout(); fig.savefig(CHARTS/"L7_03_same_match_competition_and_q25.png",dpi=300); plt.close(fig)
    # 仅序列化摘要，严禁波次明细；有限数值由 allow_nan=False 双重约束。
    for name,df in frames.items():
        result["l7"]["competition"]["market_winner_shares"][name]["n_matches"]=int(base.match_id.nunique())
    (OUT/"l_gate_6win_vs_prior.json").write_text(json.dumps(finite(result["l_gate"] | {"protocol":result["protocol"],"criteria":result["preregistered_min_increment_criteria"],"recommended_l_31w_action":result["l_gate"]["criteria_measurements"]["recommended_l_31w_action"]}),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    (OUT/"l7_cross_market_scale_diag.json").write_text(json.dumps(finite({k:v for k,v in result.items() if k!="l_gate"} | {"criteria":result["preregistered_min_increment_criteria"]}),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(f"[6/6] 结果与 300 DPI 图已写入 | {time.perf_counter()-started:.1f}s",flush=True)


if __name__ == "__main__":
    main()
