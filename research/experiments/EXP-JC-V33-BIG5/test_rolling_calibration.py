"""严格无穿越的滚动概率校准实验：检验能否缓解双平偏移并稳住 26/27 单量与胜率。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit, softmax

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
CODE_DIR = ROOT / "code"
for _p in (str(EXP_DIR), str(ROOT), str(CODE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_jc_v33_big5 as base
import run_jc_v33_ablation as abl
import run_jc_v33_ww_explore as exp
import scan_unified_pool as sup


def rolling_temp_scale_7(df: pd.DataFrame, p7_raw: np.ndarray, lookback_days: int | None = None) -> np.ndarray:
    """严格因果滚动 7 档温度缩放：每月窗仅用开赛前已完赛的历史 OOF 拟合标量温度 T。"""
    logp = np.log(np.clip(p7_raw, 1e-12, 1.0))
    y = df["label7"].to_numpy(dtype=int)
    ready_ns = df["ready_ns"].to_numpy(dtype=np.int64)
    windows = sorted(df["window"].unique().tolist())
    out = p7_raw.copy()

    for w in windows:
        w_start = int(pd.Timestamp(f"{w}-01", tz="UTC").value)
        va = (df["window"] == w).to_numpy()
        tr = ready_ns < w_start
        if lookback_days is not None:
            tr &= ready_ns >= (w_start - int(lookback_days * 86400 * 1e9))
        if tr.sum() < 200:
            continue
        lp_tr = logp[tr]
        y_tr = y[tr]

        def nll(T: float) -> float:
            q = softmax(lp_tr / T, axis=1)
            return float(-np.mean(np.log(np.clip(q[np.arange(len(y_tr)), y_tr], 1e-12, 1.0))))

        res = minimize_scalar(nll, bounds=(0.75, 1.50), method="bounded")
        T_opt = float(res.x)
        out[va] = softmax(logp[va] / T_opt, axis=1)
    return out


def rolling_dd_bias_calibrate(
    df: pd.DataFrame,
    cand: dict[str, np.ndarray],
    lookback_days: int | None = 365,
    fit_slope: bool = False,
) -> np.ndarray:
    """严格因果滚动双平 Logit 校准（单参数截距漂移 或 截距+斜率 Platt），返回校准后的 c_prob 副本。"""
    c_prob_cal = cand["c_prob"].copy()
    ready_ns = df["ready_ns"].to_numpy(dtype=np.int64)
    windows = sorted(df["window"].unique().tolist())

    # 收集历史双平样本（按主/客合法方向）
    allow_h = cand["allow_dd_h"]
    allow_a = cand["allow_dd_a"]
    p_h, y_h = cand["c_prob"][:, 4], cand["c_won"][:, 4].astype(float)
    p_a, y_a = cand["c_prob"][:, 5], cand["c_won"][:, 5].astype(float)

    for w in windows:
        w_start = int(pd.Timestamp(f"{w}-01", tz="UTC").value)
        va = (df["window"] == w).to_numpy()
        tr = ready_ns < w_start
        if lookback_days is not None:
            tr &= ready_ns >= (w_start - int(lookback_days * 86400 * 1e9))
        if tr.sum() < 150:
            continue

        # 拼出训练期所有合法双平样本
        ps = np.concatenate([p_h[tr & allow_h], p_a[tr & allow_a]])
        ys = np.concatenate([y_h[tr & allow_h], y_a[tr & allow_a]])
        z = logit(np.clip(ps, 1e-5, 1.0 - 1e-5))

        if not fit_slope:
            def loss_1(a: float) -> float:
                q = expit(z + a)
                return float(-np.mean(ys * np.log(np.clip(q, 1e-9, 1.0)) + (1 - ys) * np.log(np.clip(1 - q, 1e-9, 1.0)))) + 0.005 * a * a
            res = minimize_scalar(loss_1, bounds=(-0.4, 0.4), method="bounded")
            a_opt, b_opt = float(res.x), 1.0
        else:
            def loss_2(params: np.ndarray) -> float:
                a, b = params
                q = expit(a + b * z)
                return float(-np.mean(ys * np.log(np.clip(q, 1e-9, 1.0)) + (1 - ys) * np.log(np.clip(1 - q, 1e-9, 1.0)))) + 0.01 * (a * a + (b - 1.0) ** 2)
            res = minimize(loss_2, x0=[0.0, 1.0], bounds=[(-0.4, 0.4), (0.6, 1.4)])
            a_opt, b_opt = float(res.x[0]), float(res.x[1])

        c_prob_cal[va, 4] = expit(a_opt + b_opt * logit(np.clip(cand["c_prob"][va, 4], 1e-5, 1.0 - 1e-5)))
        c_prob_cal[va, 5] = expit(a_opt + b_opt * logit(np.clip(cand["c_prob"][va, 5], 1e-5, 1.0 - 1e-5)))
    return c_prob_cal


def main() -> None:
    df, _ = exp.load_or_build_explore_base()
    oof = pd.read_parquet(exp.OOF_OUT_PATH)
    ww_eval = df.merge(oof, on="match_id", how="inner")

    # 重新构造 Prior_V2（与主实验完全一致）
    lh_mkt, la_mkt = exp.solve_ah_gl_lambdas(ww_eval)
    p7_ahgl_dc = exp.lambdas_to_7probs(lh_mkt, la_mkt, rho=-0.05)
    p7_cons, _ = exp.build_multi_1x2_consensus(ww_eval)
    ww_eval["Prior_V2"] = list(base.blend_log_probs([p7_ahgl_dc, p7_cons]))

    ww_r5 = abl.apply_round_guard(ww_eval, 5).reset_index(drop=True)
    bjt_all = pd.to_datetime(ww_eval["kickoff_utc"], utc=True) + pd.Timedelta(hours=8)
    sdate_all = bjt_all - pd.Timedelta(hours=12)
    iso_ww = sdate_all.dt.isocalendar()
    ww_week = iso_ww.year.astype(str) + "-" + iso_ww.week.astype(str).str.zfill(2)
    weeks_map = {
        "Dev": int(ww_week[ww_eval["season_short"].isin(base.DEV_SEASONS)].nunique()),
        base.REF_SEASON: int(ww_week[ww_eval["season_short"].eq(base.REF_SEASON)].nunique()),
    }

    bjt = pd.to_datetime(ww_r5["kickoff_utc"], utc=True) + pd.Timedelta(hours=8)
    sales_date = (bjt - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d").to_numpy()
    seasons = ww_r5["season_short"].to_numpy()
    dev_mask = np.isin(seasons, base.DEV_SEASONS)
    oos_mask = seasons == base.REF_SEASON

    p7_raw = np.stack(ww_r5["V2_ens_l2_120"].to_numpy())
    p7_prior = np.stack(ww_r5["Prior_V2"].to_numpy())
    p7_lin = np.stack(ww_r5["V2_lin_l2_120"].to_numpy())

    # 构造 5 种方案的候选集
    variants: list[tuple[str, dict[str, np.ndarray], np.ndarray]] = []

    # 0. 基线
    cand_base = sup.build_candidates(ww_r5, "V2_ens_l2_120", ah0_mode="both")
    variants.append(("0_基线_V2_ens", cand_base, p7_raw))

    # 1. 滚动7档温度缩放 (近18个月)
    p7_ts18 = rolling_temp_scale_7(ww_r5, p7_raw, lookback_days=540)
    ww_r5["_tmp"] = list(p7_ts18)
    variants.append(("1_滚动7档温度缩放(18m)", sup.build_candidates(ww_r5, "_tmp", ah0_mode="both"), p7_ts18))

    # 2. 滚动双平截距漂移校准 (近12个月, 1参数)
    cand_dd1 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in cand_base.items()}
    cand_dd1["c_prob"] = rolling_dd_bias_calibrate(ww_r5, cand_base, lookback_days=365, fit_slope=False)
    variants.append(("2_双平滚动截距校准(12m)", cand_dd1, p7_raw))

    # 3. 滚动双平 Platt 校准 (近18个月, 截距+斜率)
    cand_dd2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in cand_base.items()}
    cand_dd2["c_prob"] = rolling_dd_bias_calibrate(ww_r5, cand_base, lookback_days=540, fit_slope=True)
    variants.append(("3_双平滚动Platt(18m)", cand_dd2, p7_raw))

    # 4. 市场锚定收缩 (0.65*V2_ens + 0.35*Prior_V2)
    p7_shr = base.blend_log_probs([p7_raw, p7_raw, p7_prior])
    ww_r5["_tmp"] = list(p7_shr)
    variants.append(("4_锚定收缩(2:1 Prior_V2)", sup.build_candidates(ww_r5, "_tmp", ah0_mode="both"), p7_shr))

    # 5. 纯线性分支 V2_lin_l2_120
    variants.append(("5_纯线性_V2_lin_l2_120", sup.build_candidates(ww_r5, "V2_lin_l2_120", ah0_mode="both"), p7_lin))

    print("=== 一、7 档概率精度对比 (R5+ 全量五大) ===")
    for name, _, p7 in variants:
        dm = base.eval_prob_metrics(p7[dev_mask], ww_r5.loc[dev_mask, "gd"].to_numpy())
        om = base.eval_prob_metrics(p7[oos_mask], ww_r5.loc[oos_mask, "gd"].to_numpy())
        print(f"  {name:24s} | Dev LL7={dm['ll7']:.5f} LL3={dm['ll3']:.5f} | 26/27 LL7={om['ll7']:.5f} LL3={om['ll3']:.5f}")

    for tag, p_dd, p_wdc in (
        ("精筛档 (p双平>=0.58 | p胜负>=0.66 | O>=1.35)", 0.58, 0.66),
        ("中档 (p双平>=0.565 | p胜负>=0.66 | O>=1.35)", 0.565, 0.66),
        ("扩量档 (p双平>=0.55 | p胜负>=0.66 | O>=1.35)", 0.55, 0.66),
    ):
        print(f"\n=== 二、{tag} ===")
        rows = []
        for name, c, _ in variants:
            r = sup.eval_pool(
                c, dev_mask, oos_mask, sales_date, weeks_map,
                dd_ah_max=1.25, wdc_ah_min=1.0,
                o_min_wdc=1.35, o_min_dd=1.45,
                p_min_wdc=p_wdc, p_min_dd=p_dd,
                edge_min_wdc=0.00, edge_min_dd=0.00, ev_min=0.00,
            )
            rows.append({
                "方案": name,
                "Dev单": r["dev_bets"], "周均": round(r["dev_bpw"], 2),
                "Dev胜率": f"{r['dev_hit']*100:.1f}%" if np.isfinite(r["dev_hit"]) else "N/A",
                "均赔": round(r["dev_odds"], 2) if np.isfinite(r["dev_odds"]) else np.nan,
                "DevPnL": round(r["dev_pnl"], 2),
                "DevROI": f"{r['dev_roi']*100:+.2f}%" if np.isfinite(r["dev_roi"]) else "N/A",
                "回撤": round(r["dev_dd"], 2),
                "26/27单": r["oos_bets"],
                "26/27胜率": f"{r['oos_hit']*100:.1f}%" if np.isfinite(r["oos_hit"]) else "N/A",
                "26/27PnL": round(r["oos_pnl"], 2),
            })
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
