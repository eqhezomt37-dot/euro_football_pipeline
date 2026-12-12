"""EXP-JC-V33-TTG-SOTA：五大联赛主任总进球数强模型终极验真。

架构升级（全部严格 19:00 早盘零泄漏 + 36 窗月度因果滚动）：
1. 专属大小球全特征底表：直接从 big5_v32_early1900_dataset (+ ablation + s_tier) 提取 total_goals
   市场真早盘双向港水、24h/6h 大小球变盘、Pinnacle vs Bet365 跨庄大小球分歧、xG/PPDA/进攻防守强度与 Elo；
2. 统计先验升级：双变量泊松 (lam_H, lam_A) + 因果滚动 Dixon-Coles 低比分相关性修正 (rho)；
3. 强非线性残差：LightGBM 浅树残差 (init_score=log_p_dc) + CatBoost 浅树残差 (baseline=log_p_dc) + 集成；
4. 全面评估：8 档 LogLoss/Brier、单关单选、单关任意双选 (Dutching) 与 4 季逐季拆解。
"""
from __future__ import annotations

import os
for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"

from pathlib import Path
import sqlite3
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, softmax
import lightgbm as lgb

try:
    from catboost import CatBoostClassifier, Pool
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

from run_jc_v33_ttg import (
    DEV_SEASONS,
    REF_SEASON,
    TTG_COLS,
    DECAY,
    MATURITY_MIN,
    dutching_pair_odds,
    eval_single_1,
    eval_single_2_dutch,
    load_aligned_ttg_dataset,
    poisson_ttg_probs,
    prob_metrics,
    solve_lambda_from_gl,
    summarize_bets,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT / "model" / "artifacts" / "datasets"
EARLY_DS = DATA_DIR / "big5_v32_early1900_dataset.parquet"
EARLY_AB = DATA_DIR / "big5_v32_early1900_ablation_cols.parquet"
EARLY_ST = DATA_DIR / "big5_v32_s_tier_early_cols.parquet"
REPORT_PATH = EXP_DIR / "JC_V33_ttg_sota_report.md"

K_GRID = np.arange(11, dtype=float)
LOG_FACT_11 = gammaln(K_GRID + 1.0)


def dixon_coles_ttg_probs(lam_h: float, lam_a: float, rho: float) -> np.ndarray:
    """给定主客进球期望 (lam_h, lam_a) 与 Dixon-Coles 低比分相关系数 rho，返回 0~7+ 总进球概率。"""
    lh = float(np.clip(lam_h, 0.15, 5.0))
    la = float(np.clip(lam_a, 0.15, 5.0))
    ph = np.exp(-lh + K_GRID * np.log(lh) - LOG_FACT_11)
    pa = np.exp(-la + K_GRID * np.log(la) - LOG_FACT_11)
    mat = np.outer(ph, pa)

    # Dixon-Coles 修正 0-0, 1-0, 0-1, 1-1
    r = float(np.clip(rho, -0.25, 0.25))
    mat[0, 0] *= max(0.05, 1.0 - lh * la * r)
    mat[0, 1] *= max(0.05, 1.0 + lh * r)
    mat[1, 0] *= max(0.05, 1.0 + la * r)
    mat[1, 1] *= max(0.05, 1.0 - r)
    mat = np.clip(mat, 1e-12, None)
    mat /= mat.sum()

    out = np.zeros(8, dtype=float)
    for i in range(11):
        for j in range(11):
            k = min(i + j, 7)
            out[k] += mat[i, j]
    return out / out.sum()


def split_lambda_ha(lam_t: float, p_h: float, p_a: float) -> tuple[float, float]:
    """用 19:00 1X2 胜负占比平滑拆分总进球期望 lam_t 为 (lam_h, lam_a)。"""
    ph = float(p_h) if np.isfinite(p_h) and p_h > 0.02 else 0.44
    pa = float(p_a) if np.isfinite(p_a) and p_a > 0.02 else 0.30
    # 主客实力比温和映射（避免极端强弱盘把弱队压到 0）
    ratio = np.clip(ph / max(ph + pa, 1e-6), 0.18, 0.82)
    share_h = 0.5 + 0.72 * (ratio - 0.5)
    return lam_t * share_h, lam_t * (1.0 - share_h)


def load_sota_ttg_dataset() -> tuple[pd.DataFrame, list[str]]:
    """对齐 jc_ttg_history + total_goals 专属 19:00 全特征（含跨庄大小球分歧与 24h 变盘）。"""
    df = load_aligned_ttg_dataset()

    # 从 V3.2 early1900 全特征表提取 goal_line (side_tag='over') 专属行，按 match_id 精确对齐
    ds = pd.read_parquet(EARLY_DS)
    ab = pd.read_parquet(EARLY_AB)
    st = pd.read_parquet(EARLY_ST)

    tg_base_cols = [
        c for c in [
            "match_id", "line", "hk_odds", "opp_hk_odds", "water_edge_eff", "mkt_water_skew",
            "open_bm_spread", "open_line_shift_abs", "season_win_bayes", "ha_win_bayes",
            "ewm_unit_mean", "r3_unit_mean", "r5_unit_mean", "trend_unit",
            "margin_mean", "margin_sharpe", "sos_edge_all",
            "xg_edge_all", "xg_edge_r5", "luck_overperf", "ppda_edge",
            "field_tilt_edge", "box_touches_edge", "ev11_rate_edge", "ev11_r5_edge",
            "rest_days_dir", "games_7d_dir", "games_14d_dir", "sandwich_euro_dir",
            "new_coach_w5_dir", "continuity_w_dir", "tm_injury_lag1d_dir",
        ] if c in ds.columns
    ]
    tg_ab_cols = [
        c for c in [
            "match_id", "luck_overperf_goal", "xga_edge_all", "xg_xga_matchup", "sos_edge_loo",
            "line_move_24h", "hk_move_24h", "line_move_6h", "hk_move_6h",
            "elo_mean", "elo_diff_dir",
        ] if c in ab.columns
    ]
    tg_st_cols = [
        c for c in [
            "match_id", "pin_vs_b365_prob_diff", "pin_vs_b365_line_diff",
            "ad_attack_diff", "ad_defense_allow_edge", "state_adj_event_edge",
        ] if c in st.columns
    ]

    ds_gl = ds[(ds["market_key"] == "goal_line") & (ds["side_tag"] == "over")][tg_base_cols].drop_duplicates("match_id")
    ab_gl = ab[(ab["market_key"] == "goal_line") & (ab["side_tag"] == "over")][tg_ab_cols].drop_duplicates("match_id")
    st_gl = st[(st["market_key"] == "goal_line") & (st["side_tag"] == "over")][tg_st_cols].drop_duplicates("match_id")

    tg_df = ds_gl.merge(ab_gl, on="match_id", how="left").merge(st_gl, on="match_id", how="left")
    tg_df["match_id"] = tg_df["match_id"].astype(np.int64)
    rename_map = {c: f"tg_{c}" for c in tg_df.columns if c != "match_id"}
    tg_df = tg_df.rename(columns=rename_map)

    df = df.merge(tg_df, on="match_id", how="left")

    # 用精确双向港水 (tg_line, tg_hk_odds, tg_opp_hk_odds) 重算更干净的外盘总球期望 + Pinnacle 跨庄修正
    lams_2side = np.empty(len(df), dtype=float)
    lams_pin = np.empty(len(df), dtype=float)
    lam_h_arr = np.empty(len(df), dtype=float)
    lam_a_arr = np.empty(len(df), dtype=float)

    tg_line = df["tg_line"].to_numpy(dtype=float) if "tg_line" in df.columns else df["gl_line"].to_numpy(dtype=float)
    tg_hk = df["tg_hk_odds"].to_numpy(dtype=float) if "tg_hk_odds" in df.columns else df["gl_hk_odds"].to_numpy(dtype=float)
    tg_opp = df["tg_opp_hk_odds"].to_numpy(dtype=float) if "tg_opp_hk_odds" in df.columns else np.full(len(df), np.nan)
    pin_ld = df["tg_pin_vs_b365_line_diff"].to_numpy(dtype=float) if "tg_pin_vs_b365_line_diff" in df.columns else np.zeros(len(df))
    imp_h = df["imp_1x2_h_prob"].to_numpy(dtype=float) if "imp_1x2_h_prob" in df.columns else np.full(len(df), 0.44)
    imp_d = df["imp_1x2_d_prob"].to_numpy(dtype=float) if "imp_1x2_d_prob" in df.columns else np.full(len(df), 0.26)
    imp_a = np.clip(1.0 - imp_h - imp_d, 0.05, 0.90)

    for i in range(len(df)):
        lam_b = solve_lambda_from_gl(tg_line[i], tg_hk[i], tg_opp[i])
        # Pinnacle 与 Bet365 大小球跨庄价差（半权融合，仅在非空时生效）
        adj = 0.5 * pin_ld[i] if np.isfinite(pin_ld[i]) and abs(pin_ld[i]) <= 0.5 else 0.0
        lam_c = float(np.clip(lam_b + adj, 0.5, 6.5))
        lams_2side[i] = lam_b
        lams_pin[i] = lam_c
        lh, la = split_lambda_ha(lam_c, imp_h[i], imp_a[i])
        lam_h_arr[i] = lh
        lam_a_arr[i] = la

    df["lam_2side"] = lams_2side
    df["lam_pin_cons"] = lams_pin
    df["lam_h"] = lam_h_arr
    df["lam_a"] = lam_a_arr

    # 精确双向外盘泊松概率
    p_ww2 = np.vstack([poisson_ttg_probs(l) for l in lams_pin])
    for k in range(8):
        df[f"p_ww2_{k}"] = p_ww2[:, k]
        # 逐档主任 vs 外盘对数概率差（核心套利/定价偏差特征）
        df[f"log_ratio_ww_jc_{k}"] = np.log(np.clip(p_ww2[:, k], 1e-6, 1.0) / np.clip(df[f"p_jc_{k}"].to_numpy(dtype=float), 1e-6, 1.0))

    # 汇总全量 SOTA 特征列（去重、纯数值、100% 19:00 早盘零泄漏）
    sota_feats = [
        # 大小球专属盘口、双向水位、24h/6h 变盘、Pinnacle 跨庄分歧
        "tg_line", "tg_hk_odds", "tg_opp_hk_odds", "tg_water_edge_eff", "tg_mkt_water_skew",
        "tg_open_bm_spread", "tg_open_line_shift_abs",
        "tg_line_move_24h", "tg_hk_move_24h", "tg_line_move_6h", "tg_hk_move_6h",
        "tg_pin_vs_b365_prob_diff", "tg_pin_vs_b365_line_diff",
        # 大小球历史走势、进攻防守强度、xG/xGA/PPDA/节奏
        "tg_season_win_bayes", "tg_ha_win_bayes", "tg_ewm_unit_mean", "tg_r5_unit_mean",
        "tg_margin_mean", "tg_margin_sharpe", "tg_sos_edge_all",
        "tg_xg_edge_all", "tg_xg_edge_r5", "tg_xga_edge_all", "tg_xg_xga_matchup",
        "tg_luck_overperf_goal", "tg_ppda_edge", "tg_field_tilt_edge", "tg_box_touches_edge",
        "tg_ev11_rate_edge", "tg_ev11_r5_edge",
        "tg_ad_attack_diff", "tg_ad_defense_allow_edge", "tg_state_adj_event_edge",
        # 赛程/主帅/Elo/胜负强弱不对称度
        "abs_ah_line", "imp_1x2_d_prob", "abs_1x2_gap", "elo_mean", "abs_elo_diff",
        "tg_rest_days_dir", "tg_games_7d_dir", "tg_sandwich_euro_dir", "tg_new_coach_w5_dir",
        # 外盘泊松与主任 8 档定价偏差特征
        "lam_2side", "lam_pin_cons", "lam_h", "lam_a", "jc_ttg_return",
        "ww_minus_jc_exp_g", "ww_minus_jc_p0", "ww_minus_jc_p23",
        *[f"log_ratio_ww_jc_{k}" for k in range(8)],
    ]
    feat_cols = [c for c in dict.fromkeys(sota_feats) if c in df.columns]
    return df, feat_cols


def run_sota_rolling_oof(df: pd.DataFrame, feat_cols: list[str]) -> dict[str, np.ndarray]:
    """严格 36 窗月度因果滚动：Dixon-Coles 先验 + LightGBM 残差 + CatBoost 残差 + 集成。"""
    n = len(df)
    y = df["y_ttg"].to_numpy(dtype=int)
    lh = df["lam_h"].to_numpy(dtype=float)
    la = df["lam_a"].to_numpy(dtype=float)
    X_raw = df[feat_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    dates = (df["kickoff_ts"].astype("int64") // 10**9).to_numpy(dtype=float)
    yms = df["ym"].to_numpy()

    p_dc = df[[f"p_ww2_{k}" for k in range(8)]].to_numpy(dtype=float).copy()
    p_lgb = p_dc.copy()
    p_cat = p_dc.copy()

    uniq_yms = sorted(df.loc[df["season_short"].isin((*DEV_SEASONS, REF_SEASON)), "ym"].unique())
    rhos = []

    for ym in uniq_yms:
        te_mask = yms == ym
        if not te_mask.any():
            continue
        te_min_ts = dates[te_mask].min()
        tr_mask = dates < te_min_ts
        n_tr = int(tr_mask.sum())
        if n_tr < MATURITY_MIN:
            continue

        age_days = (te_min_ts - dates[tr_mask]) / 86400.0
        w_tr = np.power(DECAY, np.maximum(age_days, 0.0))
        w_tr = w_tr / w_tr.mean()

        # 1) 因果拟合 Dixon-Coles 低比分相关性 rho（仅用训练集）
        lh_tr, la_tr, y_tr = lh[tr_mask], la[tr_mask], y[tr_mask]

        def dc_nll(rho_val: float) -> float:
            tot = 0.0
            for idx in range(n_tr):
                pr = dixon_coles_ttg_probs(lh_tr[idx], la_tr[idx], rho_val)
                tot -= w_tr[idx] * np.log(max(pr[y_tr[idx]], 1e-9))
            return tot / n_tr

        res_rho = minimize_scalar(dc_nll, bounds=(-0.18, 0.18), method="bounded", options={"xatol": 1e-2, "maxiter": 15})
        rho_hat = float(res_rho.x)
        rhos.append(rho_hat)

        p_dc_tr = np.vstack([dixon_coles_ttg_probs(lh_tr[i], la_tr[i], rho_hat) for i in range(n_tr)])
        p_dc_te = np.vstack([dixon_coles_ttg_probs(lh[i], la[i], rho_hat) for i in np.where(te_mask)[0]])
        p_dc[te_mask] = p_dc_te

        log_dc_tr = np.log(np.clip(p_dc_tr, 1e-6, 1.0))
        log_dc_te = np.log(np.clip(p_dc_te, 1e-6, 1.0))

        # 2) LightGBM 浅树残差（直接以 log_dc 为 init_score，防过拟合强正则）
        dtrain = lgb.Dataset(X_raw[tr_mask], label=y_tr, weight=w_tr, init_score=log_dc_tr.ravel(order="F"))
        params = {
            "objective": "multiclass",
            "num_class": 8,
            "learning_rate": 0.025,
            "max_depth": 3,
            "num_leaves": 6,
            "min_child_samples": 80,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.6,
            "reg_lambda": 40.0,
            "reg_alpha": 2.0,
            "n_jobs": 4,
            "verbose": -1,
            "seed": 42,
        }
        bst = lgb.train(params, dtrain, num_boost_round=60)
        raw_te = bst.predict(X_raw[te_mask], raw_score=True)
        p_lgb[te_mask] = softmax(log_dc_te + raw_te, axis=1)

        # 3) CatBoost 浅树残差（直接以 log_dc 为 baseline，对称树防过拟合）
        if HAS_CATBOOST:
            tr_pool = Pool(X_raw[tr_mask], label=y_tr, weight=w_tr, baseline=log_dc_tr)
            te_pool = Pool(X_raw[te_mask], baseline=log_dc_te)
            cb = CatBoostClassifier(
                loss_function="MultiClass",
                iterations=90,
                depth=3,
                learning_rate=0.03,
                l2_leaf_reg=40.0,
                random_seed=42,
                thread_count=4,
                verbose=False,
            )
            cb.fit(tr_pool)
            p_cat[te_mask] = cb.predict_proba(te_pool)
        else:
            p_cat[te_mask] = p_lgb[te_mask]

    # 对数概率集成
    def geo_blend(arrs: list[np.ndarray], weights: list[float]) -> np.ndarray:
        log_sum = np.zeros_like(arrs[0])
        for a, w in zip(arrs, weights):
            log_sum += w * np.log(np.clip(a, 1e-9, 1.0))
        return softmax(log_sum, axis=1)

    p_ens_trees = geo_blend([p_lgb, p_cat], [0.5, 0.5])
    p_ens_sota = geo_blend([p_dc, p_lgb, p_cat], [0.5, 0.25, 0.25])

    print(f"[SOTA] 36窗完成 | mean_rho={np.mean(rhos):+.4f} (min={np.min(rhos):+.4f}, max={np.max(rhos):+.4f}) | catboost={HAS_CATBOOST}", flush=True)
    return {
        "S0_DC_Bivar_Pin": p_dc,
        "S1_LGBM_Resid": p_lgb,
        "S2_CatBoost_Resid": p_cat,
        "S3_Trees_Blend": p_ens_trees,
        "S4_SOTA_Ens": p_ens_sota,
    }


def main() -> None:
    t0 = time.monotonic()
    df, feat_cols = load_sota_ttg_dataset()
    sota_oof = run_sota_rolling_oof(df, feat_cols)

    r5_idx = (pd.to_numeric(df["team_played_min"], errors="coerce") + 1 >= 5).to_numpy()
    r5 = df.loc[r5_idx].reset_index(drop=True)
    dev_mask = r5["season_short"].isin(DEV_SEASONS).to_numpy()
    ref_mask = (r5["season_short"] == REF_SEASON).to_numpy()
    y_r5 = r5["y_ttg"].to_numpy(dtype=int)

    all_models = {
        "M0_JC_Prior": df[[f"p_jc_{k}" for k in range(8)]].to_numpy(dtype=float)[r5_idx],
        "M1_WW_Poisson_1side": df[[f"p_ww_{k}" for k in range(8)]].to_numpy(dtype=float)[r5_idx],
        "M1b_WW_Pin_2side": df[[f"p_ww2_{k}" for k in range(8)]].to_numpy(dtype=float)[r5_idx],
        **{k: v[r5_idx] for k, v in sota_oof.items()},
    }

    dev_df = r5.loc[dev_mask].reset_index(drop=True)
    ref_df = r5.loc[ref_mask].reset_index(drop=True)
    dev_weeks = max(1.0, (dev_df["kickoff_ts"].max() - dev_df["kickoff_ts"].min()).days / 7.0)
    ref_weeks = max(1.0, (ref_df["kickoff_ts"].max() - ref_df["kickoff_ts"].min()).days / 7.0)

    lines = [
        "# EXP-JC-V33-TTG-SOTA：五大联赛主任总进球数强模型终极验真报告",
        "",
        f"- 总耗时：`{time.monotonic() - t0:.1f}s`；特征数：`{len(feat_cols)}` 项（含 `total_goals` 专属双向港水、24h/6h 大小球变盘、Pinnacle 跨庄分歧、xG/PPDA/进攻防守强度与主任-外盘 8 档对数价差）。",
        f"- 样本覆盖：R5+ Dev (`23/24–25/26`) `{int(dev_mask.sum())}` 场，盲测 `26/27` `{int(ref_mask.sum())}` 场；CatBoost 启用：`{HAS_CATBOOST}`。",
        "",
        "## 一、8 档总进球概率精度终极打擂（R5+）",
        "",
        "| 模型 | Dev LogLoss | Dev Brier | 26/27 LogLoss | 26/27 Brier |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for name, pr in all_models.items():
        dll, dbr = prob_metrics(pr[dev_mask], y_r5[dev_mask])
        rll, rbr = prob_metrics(pr[ref_mask], y_r5[ref_mask])
        lines.append(f"| {name} | {dll:.5f} | {dbr:.5f} | {rll:.5f} | {rbr:.5f} |")

    eval_names = ["S0_DC_Bivar_Pin", "S1_LGBM_Resid", "S2_CatBoost_Resid", "S4_SOTA_Ens"]

    lines += [
        "",
        "## 二、单关单选（全赔 vs 中赔 `2.5–6.0`）",
        "",
        "| 模型 | 档位 | Dev 注数(周均) | Dev 命中 | Dev 均赔 | Dev 净利 | Dev ROI | Dev DD | 26/27 注数 | 26/27 净利 | 26/27 ROI |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in eval_names:
        pr_d, pr_r = all_models[name][dev_mask], all_models[name][ref_mask]
        for label, thr, lo, hi in [
            ("EV>=0.00 全赔", 0.00, 1.0, 99.0),
            ("EV>=0.03 全赔", 0.03, 1.0, 99.0),
            ("EV>=0.00 中赔2.5-6", 0.00, 2.5, 6.0),
            ("EV>=-0.03 中赔2.5-6", -0.03, 2.5, 6.0),
        ]:
            bd = summarize_bets(eval_single_1(dev_df, pr_d, thr, lo, hi), dev_weeks)
            br = summarize_bets(eval_single_1(ref_df, pr_r, thr, lo, hi), ref_weeks)
            lines.append(
                f"| {name} | {label} | {bd['n']} ({bd['pw']:.1f}) | {bd['hit']*100:.1f}% | {bd['odds']:.2f} | "
                f"{bd['pnl']:+.2f}u | {bd['roi']*100:+.2f}% | {bd['dd']:.1f}u | {br['n']} | {br['pnl']:+.2f}u | {br['roi']*100:+.2f}% |"
            )

    lines += [
        "",
        "## 三、单关任意双选（Any 2-Outcome Dutching，不限相邻）",
        "",
        "| 模型 | 档位 | Dev 注数(周均) | Dev 命中 | Dev 均赔 | Dev 净利 | Dev ROI | Dev DD | 26/27 注数 | 26/27 净利 | 26/27 ROI |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in eval_names:
        pr_d, pr_r = all_models[name][dev_mask], all_models[name][ref_mask]
        for label, thr, mo in [
            ("任意双选 EV>=0.00 O>=1.50", 0.00, 1.50),
            ("任意双选 EV>=0.02 O>=1.50", 0.02, 1.50),
            ("任意双选 EV>=-0.03 O>=1.65", -0.03, 1.65),
            ("任意双选 EV>=-0.05 O>=1.65", -0.05, 1.65),
        ]:
            bd = summarize_bets(eval_single_2_dutch(dev_df, pr_d, thr, adjacent_only=False, min_odds=mo), dev_weeks)
            br = summarize_bets(eval_single_2_dutch(ref_df, pr_r, thr, adjacent_only=False, min_odds=mo), ref_weeks)
            lines.append(
                f"| {name} | {label} | {bd['n']} ({bd['pw']:.1f}) | {bd['hit']*100:.1f}% | {bd['odds']:.2f} | "
                f"{bd['pnl']:+.2f}u | {bd['roi']*100:+.2f}% | {bd['dd']:.1f}u | {br['n']} | {br['pnl']:+.2f}u | {br['roi']*100:+.2f}% |"
            )

    # 逐季拆解 S0_DC_Bivar_Pin 与 S4_SOTA_Ens 的中赔单选 EV>=0 与任意双选 EV>=0
    lines += [
        "",
        "## 四、核心档位 4 季逐季拆解（23/24、24/25、25/26、26/27）",
        "",
        "| 模型 | 策略 | 赛季 | 注数 | 命中率 | 均赔 | 净利 | ROI |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ["S0_DC_Bivar_Pin", "S4_SOTA_Ens"]:
        pr_all = all_models[name]
        b1 = eval_single_1(r5, pr_all, 0.00, 2.5, 6.0)
        b2 = eval_single_2_dutch(r5, pr_all, 0.00, adjacent_only=False, min_odds=1.50)
        for slbl, bdf in [("单关中赔2.5-6 EV>=0", b1), ("任意双选 EV>=0 O>=1.5", b2)]:
            for ssn in (*DEV_SEASONS, REF_SEASON):
                sub = bdf[bdf["season"] == ssn] if len(bdf) else bdf
                if len(sub) == 0:
                    lines.append(f"| {name} | {slbl} | {ssn} | 0 | - | - | +0.00u | +0.00% |")
                else:
                    lines.append(
                        f"| {name} | {slbl} | {ssn} | {len(sub)} | {sub['hit'].mean()*100:.1f}% | "
                        f"{sub['odds'].mean():.2f} | {sub['pnl'].sum():+.2f}u | {sub['pnl'].mean()*100:+.2f}% |"
                    )

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[TTG-SOTA] DONE in {time.monotonic() - t0:.1f}s -> {REPORT_PATH.name}", flush=True)


if __name__ == "__main__":
    main()
