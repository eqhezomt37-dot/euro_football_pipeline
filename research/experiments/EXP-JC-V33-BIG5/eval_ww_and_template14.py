"""按标准 14 列模板输出：1) 胜负双平池各校准方案对比；2) ww 19:00 亚盘主线各校准方案对比。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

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
import test_rolling_calibration as cal
from model.core.evaluation import drawdown_curve


def longest_losing_days(daily_pnl: np.ndarray) -> int:
    best = cur = 0
    for v in daily_pnl:
        if v < 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return int(best)


def summarize_14col(
    sel: np.ndarray,
    pnl_vec: np.ndarray,
    won_bool: np.ndarray,
    odds_vec: np.ndarray,
    sales_date: np.ndarray,
    dev_mask: np.ndarray,
    oos_mask: np.ndarray,
    weeks_dev: int,
) -> dict:
    dm = sel & dev_mask
    om = sel & oos_mask
    n_d = int(dm.sum())
    n_o = int(om.sum())
    if n_d == 0:
        return {
            "dev_bets": 0, "dev_bpw": 0.0, "dev_hit": np.nan, "dev_odds": np.nan,
            "dev_pnl": 0.0, "dev_dd": 0.0, "dev_roi": np.nan, "dev_lsb": 0, "dev_lsd": 0,
            "oos_bets": n_o, "oos_pnl": float(pnl_vec[om].sum()) if n_o else 0.0,
        }
    p_d = pnl_vec[dm]
    d_df = pd.DataFrame({"d": sales_date[dm], "p": p_d}).groupby("d", sort=True)["p"].sum()
    daily_p = d_df.to_numpy(dtype=float)
    return {
        "dev_bets": n_d,
        "dev_bpw": n_d / max(weeks_dev, 1),
        "dev_hit": float(won_bool[dm].mean()),
        "dev_odds": float(odds_vec[dm].mean()),
        "dev_pnl": float(p_d.sum()),
        "dev_dd": float(drawdown_curve(daily_p).max(initial=0.0)),
        "dev_roi": float(p_d.mean()),
        "dev_lsb": abl.longest_losing_bets(won_bool[dm]),
        "dev_lsd": longest_losing_days(daily_p),
        "oos_bets": n_o,
        "oos_pnl": float(pnl_vec[om].sum()) if n_o else 0.0,
    }


def eval_ah_main_14col(
    df_r5: pd.DataFrame,
    p7: np.ndarray,
    dev_mask: np.ndarray,
    oos_mask: np.ndarray,
    sales_date: np.ndarray,
    weeks_dev: int,
    ev_min: float = 0.02,
    edge_min: float = 0.02,
) -> dict:
    """用 p7 的亚盘期望胜率评估 ww 19:00 亚盘主线（含走盘/半赢/半输精确结算）。"""
    gd = df_r5["gd"].to_numpy(dtype=float)
    ah_line = df_r5["line"].to_numpy(dtype=float)
    o_h = 1.0 + df_r5["hk_odds"].to_numpy(dtype=float)
    o_a = 1.0 + df_r5["opp_hk_odds"].to_numpy(dtype=float)

    # 由 p7 映射亚盘主队期望得分（半赢按0.5、全赢按1.0、走盘剔除条件胜率）
    # 直接用 7 档净胜球分布 [-3,-2,-1,0,1,2,3] 计算主队亚盘净期望
    d_vals = np.array([-3, -2, -1, 0, 1, 2, 3], dtype=float)[None, :]
    hcap = d_vals + ah_line[:, None]
    # 亚盘结算系数: >=0.5 -> +1, +0.25 -> +0.5, 0 -> 0, -0.25 -> -0.5, <=-0.5 -> -1
    coeff_h = np.where(hcap >= 0.49, 1.0, np.where(hcap >= 0.24, 0.5, np.where(hcap <= -0.49, -1.0, np.where(hcap <= -0.24, -0.5, 0.0))))
    # 期望收益率 E[return] = sum(p7 * where(coeff>0, coeff*(o_h-1), coeff))
    ev_h = (p7 * np.where(coeff_h > 0, coeff_h * (o_h[:, None] - 1.0), coeff_h)).sum(axis=1)
    ev_a = (p7 * np.where(coeff_h < 0, (-coeff_h) * (o_a[:, None] - 1.0), -coeff_h)).sum(axis=1)

    # 市场去水隐含期望
    p_mkt_h, p_mkt_a = exp.devig_2way_power_vec(o_h, o_a)
    # 简明主/客等价胜率（把净期望映射到 [0,1] 便于和 edge 比较）
    p_mod_h = (p7 * (0.5 + 0.5 * coeff_h)).sum(axis=1)
    p_mod_a = 1.0 - p_mod_h

    take_h = ev_h >= ev_a
    ev_sel = np.where(take_h, ev_h, ev_a)
    edge_sel = np.where(take_h, p_mod_h - p_mkt_h, p_mod_a - p_mkt_a)
    o_sel = np.where(take_h, o_h, o_a)

    # 真实结算 PnL
    hcap_real = gd + ah_line
    c_real_h = np.where(hcap_real >= 0.49, 1.0, np.where(hcap_real >= 0.24, 0.5, np.where(hcap_real <= -0.49, -1.0, np.where(hcap_real <= -0.24, -0.5, 0.0))))
    c_real = np.where(take_h, c_real_h, -c_real_h)
    pnl_vec = np.where(c_real > 0, c_real * (o_sel - 1.0), c_real)
    won_bool = c_real > 0

    sel = np.isfinite(o_sel) & (o_sel >= 1.70) & (o_sel <= 2.25) & (ev_sel >= ev_min) & (edge_sel >= edge_min)
    return summarize_14col(sel, pnl_vec, won_bool, o_sel, sales_date, dev_mask, oos_mask, weeks_dev)


def eval_pool_14col(
    cand: dict[str, np.ndarray],
    dev_mask: np.ndarray,
    oos_mask: np.ndarray,
    sales_date: np.ndarray,
    weeks_dev: int,
    p_dd: float = 0.58,
    p_wdc: float = 0.66,
    o_wdc: float = 1.35,
) -> dict:
    ah_abs = cand["ah_abs"]
    c_odds, c_prob, c_mkt_p, c_won = cand["c_odds"], cand["c_prob"], cand["c_mkt_p"], cand["c_won"]
    ev_mat = c_prob * c_odds - 1.0
    edge_mat = c_prob - c_mkt_p
    ok = np.zeros_like(c_odds, dtype=bool)
    for j in range(4):
        ok[:, j] = (ah_abs >= 1.0 - 1e-6) & np.isfinite(c_odds[:, j]) & (c_odds[:, j] >= o_wdc) & (c_odds[:, j] <= 1.95) & (c_prob[:, j] >= p_wdc) & (ev_mat[:, j] >= 0.0) & (edge_mat[:, j] >= 0.0) & (ev_mat[:, j] > cand["ev_ah_best"])
    for j, allow in ((4, cand["allow_dd_h"]), (5, cand["allow_dd_a"])):
        ok[:, j] = (ah_abs <= 1.25 + 1e-6) & allow & np.isfinite(c_odds[:, j]) & (c_odds[:, j] >= 1.45) & (c_odds[:, j] <= 2.20) & (c_prob[:, j] >= p_dd) & (ev_mat[:, j] >= 0.0) & (edge_mat[:, j] >= 0.0)

    masked = np.where(ok, ev_mat, -999.0)
    best_k = np.argmax(masked, axis=1)
    idx = np.arange(len(ah_abs))
    sel = masked[idx, best_k] > -900.0
    osel = c_odds[idx, best_k]
    won = c_won[idx, best_k]
    pnl_vec = np.where(won, osel - 1.0, -1.0)
    return summarize_14col(sel, pnl_vec, won, osel, sales_date, dev_mask, oos_mask, weeks_dev)


def main() -> None:
    df, _ = exp.load_or_build_explore_base()
    oof = pd.read_parquet(exp.OOF_OUT_PATH)
    ww_eval = df.merge(oof, on="match_id", how="inner")

    lh_mkt, la_mkt = exp.solve_ah_gl_lambdas(ww_eval)
    p7_ahgl_dc = exp.lambdas_to_7probs(lh_mkt, la_mkt, rho=-0.05)
    p7_cons, _ = exp.build_multi_1x2_consensus(ww_eval)
    ww_eval["Prior_V2"] = list(base.blend_log_probs([p7_ahgl_dc, p7_cons]))

    ww_r5 = abl.apply_round_guard(ww_eval, 5).reset_index(drop=True)
    bjt_all = pd.to_datetime(ww_eval["kickoff_utc"], utc=True) + pd.Timedelta(hours=8)
    sdate_all = bjt_all - pd.Timedelta(hours=12)
    iso_ww = sdate_all.dt.isocalendar()
    ww_week = iso_ww.year.astype(str) + "-" + iso_ww.week.astype(str).str.zfill(2)
    weeks_dev = int(ww_week[ww_eval["season_short"].isin(base.DEV_SEASONS)].nunique())

    bjt = pd.to_datetime(ww_r5["kickoff_utc"], utc=True) + pd.Timedelta(hours=8)
    sales_date = (bjt - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d").to_numpy()
    seasons = ww_r5["season_short"].to_numpy()
    dev_mask = np.isin(seasons, base.DEV_SEASONS)
    oos_mask = seasons == base.REF_SEASON

    p7_raw = np.stack(ww_r5["V2_ens_l2_120"].to_numpy())
    p7_prior = np.stack(ww_r5["Prior_V2"].to_numpy())
    p7_lin = np.stack(ww_r5["V2_lin_l2_120"].to_numpy())
    p7_ts18 = cal.rolling_temp_scale_7(ww_r5, p7_raw, lookback_days=540)
    p7_shr = base.blend_log_probs([p7_raw, p7_raw, p7_prior])

    cand_base = sup.build_candidates(ww_r5, "V2_ens_l2_120", ah0_mode="both")
    ww_r5["_ts"] = list(p7_ts18)
    cand_ts = sup.build_candidates(ww_r5, "_ts", ah0_mode="both")
    cand_dd1 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in cand_base.items()}
    cand_dd1["c_prob"] = cal.rolling_dd_bias_calibrate(ww_r5, cand_base, lookback_days=365, fit_slope=False)
    cand_dd2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in cand_base.items()}
    cand_dd2["c_prob"] = cal.rolling_dd_bias_calibrate(ww_r5, cand_base, lookback_days=540, fit_slope=True)
    ww_r5["_shr"] = list(p7_shr)
    cand_shr = sup.build_candidates(ww_r5, "_shr", ah0_mode="both")
    cand_lin = sup.build_candidates(ww_r5, "V2_lin_l2_120", ah0_mode="both")

    print("=== 表1：胜负双平池（14列标准模板）===")
    for name, c in (
        ("0_基线_V2_ens", cand_base),
        ("1_滚动7档温度缩放(18m)", cand_ts),
        ("2_双平滚动截距校准(12m)", cand_dd1),
        ("3_双平滚动Platt(18m)", cand_dd2),
        ("4_锚定收缩(2:1 Prior_V2)", cand_shr),
        ("5_纯线性_V2_lin_l2_120", cand_lin),
    ):
        r = eval_pool_14col(c, dev_mask, oos_mask, sales_date, weeks_dev)
        print(f"{name} | R5+ | p双平>=0.58,p胜>=0.66 | {r['dev_bets']} | {r['dev_bpw']:.2f} | {r['dev_hit']*100:.1f}% | {r['dev_odds']:.2f} | {r['dev_pnl']:+.2f} | {r['dev_dd']:.2f} | {r['dev_roi']*100:+.2f}% | {r['dev_lsb']} | {r['dev_lsd']} | {r['oos_bets']} | {r['oos_pnl']:+.2f}")

    print("\n=== 表2：ww 19:00 亚盘主线各校准方案对比（14列标准模板, EV>=0.02 & Edge>=0.02）===")
    for name, p7 in (
        ("0_基线_V2_ens", p7_raw),
        ("1_滚动7档温度缩放(18m)", p7_ts18),
        ("4_锚定收缩(2:1 Prior_V2)", p7_shr),
        ("5_纯线性_V2_lin_l2_120", p7_lin),
        ("Prior_V2(纯市场底座)", p7_prior),
    ):
        r = eval_ah_main_14col(ww_r5, p7, dev_mask, oos_mask, sales_date, weeks_dev, ev_min=0.02, edge_min=0.02)
        print(f"{name} | R5+ | 亚盘主线(EV>=2%,Edge>=2%) | {r['dev_bets']} | {r['dev_bpw']:.2f} | {r['dev_hit']*100:.1f}% | {r['dev_odds']:.2f} | {r['dev_pnl']:+.2f} | {r['dev_dd']:.2f} | {r['dev_roi']*100:+.2f}% | {r['dev_lsb']} | {r['dev_lsd']} | {r['oos_bets']} | {r['oos_pnl']:+.2f}")


if __name__ == "__main__":
    main()
