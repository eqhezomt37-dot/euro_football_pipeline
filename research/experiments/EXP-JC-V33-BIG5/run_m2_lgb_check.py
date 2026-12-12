"""M2 四联赛（英冠/葡超/荷甲/德乙）LightGBM 浅树 7 档残差与 Lin+LGB 集成快速复核脚本。

直接复用 m2_4leagues_fullfeat_cache.parquet（零重造），严格因果 36 窗并行训练：
- M2_lgb_full28_std / M2_lgb_full28_reg（28 项全特征，标准正则 vs 强正则）
- M2_lgb_slim16_std / M2_lgb_slim16_reg（16 项精简特征，标准正则 vs 强正则）
- M2_ens_lin_lgb（最优线性 + 最优浅树 50/50 对数概率融合）
"""
from __future__ import annotations

import os
for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
ECO_DIR = ROOT / "research/experiments/EXP-JC-v32-FULL-ECO"
for _p in (str(EXP_DIR), str(ECO_DIR), str(ROOT), str(ROOT / "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_jc_v33_big5 as base
import run_jc_v33_ablation as abl
import run_jc_v33_ww_explore as exp
import run_m1_m2_jc_v33 as m12
import run_m2_fullfeat_jc_v33 as m2f
import margin_model as mm
from model.core.antisym import compute_time_weights

MAX_WORKERS = 8
_WDATA: dict = {}


def init_worker(payload: dict) -> None:
    abl.set_below_normal_priority()
    _WDATA.clear()
    _WDATA.update(payload)


def fit_lgb_custom(
    logp_tr: np.ndarray, X_tr: np.ndarray, y_tr: np.ndarray, sw: np.ndarray,
    logp_va: np.ndarray, X_va: np.ndarray,
    min_child: int, reg_lambda: float, num_rounds: int, seed: int = 42,
) -> np.ndarray:
    """单线程浅树正则 LightGBM 7 档残差（init_score = 市场对数先验）。"""
    dtrain = lgb.Dataset(
        X_tr, label=y_tr, weight=sw, init_score=logp_tr.ravel(order="F"), free_raw_data=False
    )
    params = {
        "objective": "multiclass", "num_class": 7, "learning_rate": 0.03,
        "max_depth": 3, "num_leaves": 7, "min_child_samples": min_child,
        "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.7,
        "reg_lambda": reg_lambda, "reg_alpha": 2.0, "seed": seed,
        "num_threads": 1, "verbose": -1,
    }
    bst = lgb.train(params, dtrain, num_boost_round=num_rounds)
    raw_va = bst.predict(X_va, raw_score=True)
    return abl.fast_softmax(logp_va + raw_va)


def solve_window(wid: str) -> tuple[str, np.ndarray, dict[str, np.ndarray]]:
    d = _WDATA
    start_ns = d["win_start"][wid]
    va_idx = d["win_indices"][wid]
    tr_idx = np.flatnonzero(d["ready_ns"] < start_ns)
    if len(va_idx) == 0 or len(tr_idx) < 200:
        return wid, va_idx, {}
    assert int(d["ready_ns"][tr_idx].max()) < start_ns
    assert int(d["ko_ns"][va_idx].min()) >= start_ns

    ref_r = float(d["rel_round"][tr_idx].max()) + 1.0
    sw = compute_time_weights(d["rel_round"][tr_idx], ref_round=ref_r, decay=m2f.DECAY)
    lp_tr, lp_va = d["logp"][tr_idx], d["logp"][va_idx]
    y_tr = d["y"][tr_idx]

    out = {}
    for sname in ("full28", "slim16"):
        X_tr, X_va = d[f"X_{sname}"][tr_idx], d[f"X_{sname}"][va_idx]
        out[f"M2_lgb_{sname}_std"] = fit_lgb_custom(lp_tr, X_tr, y_tr, sw, lp_va, X_va, 60, 25.0, 70)
        out[f"M2_lgb_{sname}_reg"] = fit_lgb_custom(lp_tr, X_tr, y_tr, sw, lp_va, X_va, 100, 50.0, 50)
    return wid, va_idx, out


def main() -> None:
    t0 = time.perf_counter()
    m2 = pd.read_parquet(m2f.CACHE_PATH)
    oof_lin = pd.read_parquet(m2f.OOF_PATH)

    ko_ts = pd.to_datetime(m2["kickoff_utc"], format="mixed", utc=True)
    ko_ns = ko_ts.astype("int64").to_numpy()
    ready_ns = (ko_ts + pd.Timedelta(minutes=m2f.MATURITY_MIN)).astype("int64").to_numpy()
    window = pd.to_datetime(m2["decision_date"]).dt.strftime("%Y-%m").to_numpy()
    y = (m2["home_goals"] - m2["away_goals"]).astype(int).clip(-3, 3).to_numpy() + 3
    prior_v2 = np.stack(m2["Prior_V2"].to_numpy())
    logp = np.log(np.clip(prior_v2, 1e-12, 1.0))
    rel_round = (ko_ns - ko_ns.min()) / (7.0 * 86400.0 * 1e9)

    eval_mask = m2["season"].isin((*m2f.DEV_SEASONS, m2f.REF_SEASON)).to_numpy()
    windows = sorted(np.unique(window[eval_mask]).tolist())
    win_start = {w: int(pd.Timestamp(f"{w}-01", tz="UTC").value) for w in windows}
    win_indices = {w: np.flatnonzero(window == w) for w in windows}

    payload = {
        "logp": logp, "y": y, "ready_ns": ready_ns, "ko_ns": ko_ns,
        "rel_round": rel_round, "win_start": win_start, "win_indices": win_indices,
        "X_full28": m2[m2f.FULL_FEAT_COLS].to_numpy(dtype=np.float32),
        "X_slim16": m2[m2f.SLIM_FEAT_COLS].to_numpy(dtype=np.float32),
    }
    lgb_names = ("M2_lgb_full28_std", "M2_lgb_full28_reg", "M2_lgb_slim16_std", "M2_lgb_slim16_reg")
    store = {k: prior_v2.copy() for k in lgb_names}

    ordered = sorted(windows, key=lambda w: int((ready_ns < win_start[w]).sum()), reverse=True)
    t_fit = time.perf_counter()
    with ProcessPoolExecutor(max_workers=MAX_WORKERS, initializer=init_worker, initargs=(payload,)) as ex:
        futs = [ex.submit(solve_window, w) for w in ordered]
        for fut in as_completed(futs):
            wid, va_idx, res = fut.result()
            for k, arr in res.items():
                store[k][va_idx] = arr
    fit_sec = time.perf_counter() - t_fit
    print(f"[LightGBM 36窗并行完成] 4 组模型，耗时 {fit_sec:.2f}s", flush=True)

    for k, arr in store.items():
        m2[k] = list(arr)

    m2_eval = m2[m2["season"].isin((*m2f.DEV_SEASONS, m2f.REF_SEASON))].copy().reset_index(drop=True)
    m2_eval = m2_eval.merge(oof_lin[["main_fixture_id", "M2F_slim16_l2_200"]], on="main_fixture_id", how="left")
    y_ev = (m2_eval["home_goals"] - m2_eval["away_goals"]).astype(int).clip(-3, 3).to_numpy() + 3
    s_ev = m2_eval["season"].to_numpy()
    dev_m = np.isin(s_ev, m2f.DEV_SEASONS)
    oos_m = s_ev == m2f.REF_SEASON

    # 选 Dev LogLoss 最优 LGB 并做 50/50 线树融合
    best_lgb = min(lgb_names, key=lambda k: m12.ll7(np.stack(m2_eval[k].to_numpy())[dev_m], y_ev[dev_m]))
    p_lin = np.stack(m2_eval["M2F_slim16_l2_200"].to_numpy())
    p_lgb = np.stack(m2_eval[best_lgb].to_numpy())
    m2_eval["M2_ens_lin_lgb"] = list(base.blend_log_probs([p_lin, p_lgb]))

    all_models = ("Prior_V2", "M2F_slim16_l2_200", *lgb_names, "M2_ens_lin_lgb")
    print("\n=== 一、M2 四联赛 LightGBM 7 档 LogLoss 分季对比 ===")
    print("| 模型 | 23/24 | 24/25 | 25/26 | Dev 汇总 | 26/27 |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for mc in all_models:
        p7 = np.stack(m2_eval[mc].to_numpy())
        s_lls = [f"{m12.ll7(p7[s_ev == s], y_ev[s_ev == s]):.5f}" for s in m2f.DEV_SEASONS]
        print(f"| {mc} | {' | '.join(s_lls)} | {m12.ll7(p7[dev_m], y_ev[dev_m]):.5f} | {m12.ll7(p7[oos_m], y_ev[oos_m]):.5f} |")

    # 拼合 M1 评估主任 2 串 1（R5+, cap=1）
    jc_raw = pd.read_parquet(ECO_DIR / "input/jc.parquet")
    m1_elig = (
        jc_raw.main_fixture_id.notna() & (jc_raw.domain == "M1")
        & jc_raw.season.isin((*m2f.DEV_SEASONS, m2f.REF_SEASON))
        & ~jc_raw.early_excluded.fillna(True) & ~jc_raw.sale_weekday_mismatch
        & ~jc_raw.bridge_duplicate & ~jc_raw.official_score_conflict
        & jc_raw.is_cancel.fillna(0).eq(0)
        & jc_raw[["home_goals", "away_goals"]].notna().all(axis=1)
        & (mm.quotes(jc_raw, "ww") > 1).all(axis=1)
        & ((mm.quotes(jc_raw, "cutoff_had") > 1).all(axis=1) | (mm.quotes(jc_raw, "cutoff_hhad") > 1).all(axis=1))
    )
    m1_jc = jc_raw.loc[m1_elig].copy()
    m1_jc["main_fixture_id"] = m1_jc["main_fixture_id"].astype(np.int64)
    m1_jc["match_id"] = m1_jc["match_id"].astype(np.int64)
    m1_jc = m1_jc.merge(m12.load_team_played_min_all_leagues(), on="main_fixture_id", how="left")

    df_m1, _ = exp.load_or_build_explore_base()
    oof_m1 = pd.read_parquet(exp.OOF_OUT_PATH)
    m1_map = df_m1[["match_id", "prior_lh", "prior_la"]].merge(
        oof_m1[["match_id", "V2_lin_l2_120"]], on="match_id", how="inner"
    ).rename(columns={"match_id": "main_fixture_id", "prior_lh": "v2_lh", "prior_la": "v2_la", "V2_lin_l2_120": "p7_v2"})
    m1_part = m1_jc.merge(m1_map, on="main_fixture_id", how="inner")

    keep_cols = [
        "match_id", "main_fixture_id", "season", "domain", "league_name", "decision_date",
        "home_goals", "away_goals", "goal_line", "team_played_min",
        "cutoff_had_h", "cutoff_had_d", "cutoff_had_a",
        "cutoff_hhad_h", "cutoff_hhad_d", "cutoff_hhad_a",
        "v2_lh", "v2_la", "p7_v2",
    ]
    days_all = pd.concat([m1_part[["decision_date", "season"]], m2_eval[["decision_date", "season"]]]).drop_duplicates().copy()
    iso = pd.to_datetime(days_all["decision_date"]).dt.isocalendar()
    days_all["week"] = iso.year.astype(str) + "-" + iso.week.astype(str).str.zfill(2)

    rule_steady = {"p_min": 0.35, "ev_min": -0.08, "ticket_odds_min": 2.00, "ticket_odds_max": 2.70, "cap": 1, "ranking": "p_hit", "max_daily": None}

    print("\n=== 二、主任 2 串 1 稳胆配价值（R5+, cap=1, 腿>=1.15, [2.00,2.70]）===")
    print("| 方案 | Dev 注数 | Dev 周均 | Dev 命中 | Dev 均赔 | Dev 实盘 PnL | Dev 日回撤 | Dev ROI | 连黑单 | 连亏日 | 26/27 注数 | 26/27 命中 | 26/27 实盘 PnL |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    m1_r5 = abl.apply_round_guard(m1_part[keep_cols], 5).reset_index(drop=True)
    res_m1, _ = m12.eval_with_breakdown(
        m12.pair_days_with_domain(m12.build_legs_with_domain(m1_r5, "p7_v2", "v2_lh", "v2_la", 1.15), 1.80),
        rule_steady, days_all,
    )
    print(m2f.format_standard_row("M1 单独 (基准)", res_m1))

    for mc in (*lgb_names, "M2_ens_lin_lgb"):
        m2_cur = m2_eval.copy()
        m2_cur["p7_v2"] = m2_cur[mc]
        m2_r5 = abl.apply_round_guard(m2_cur[keep_cols], 5).reset_index(drop=True)
        res_solo, _ = m12.eval_with_breakdown(
            m12.pair_days_with_domain(m12.build_legs_with_domain(m2_r5, "p7_v2", "v2_lh", "v2_la", 1.15), 1.80),
            rule_steady, days_all,
        )
        print(m2f.format_standard_row(f"M2 单独 ({mc})", res_solo))

        if mc in (best_lgb, "M2_ens_lin_lgb"):
            joint_r5 = pd.concat([m1_r5, m2_r5], ignore_index=True)
            res_j, led_j = m12.eval_with_breakdown(
                m12.pair_days_with_domain(m12.build_legs_with_domain(joint_r5, "p7_v2", "v2_lh", "v2_la", 1.15), 1.80),
                rule_steady, days_all,
            )
            print(m2f.format_standard_row(f"M1+M2 联合 ({mc})", res_j))
            dev_l = led_j[led_j["season"].isin(m2f.DEV_SEASONS)]
            oos_l = led_j[led_j["season"] == m2f.REF_SEASON]
            parts = []
            for cb in ("M1+M1", "M1+M2", "M2+M2"):
                g, go = dev_l[dev_l["combo"] == cb], oos_l[oos_l["combo"] == cb]
                parts.append(f"{cb}: Dev {len(g)}注/{g['profit'].sum():+.2f}u | 26/27 {len(go)}注/{go['profit'].sum():+.2f}u")
            print("  结构拆解 -> " + "  ||  ".join(parts))

    print(f"\n[全流程完成] 总耗时 {time.perf_counter()-t0:.2f}s (best_lgb={best_lgb})", flush=True)


if __name__ == "__main__":
    main()
