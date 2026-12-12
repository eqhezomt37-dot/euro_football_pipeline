"""固定高胜率门槛 (p双平>=0.58, p胜负>=0.65/0.66)，扫描放宽 EV 下限（含负EV）的效果（14列模板）。"""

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
import eval_ww_and_template14 as t14


def eval_ev_relax(
    cand: dict[str, np.ndarray],
    dev_mask: np.ndarray,
    oos_mask: np.ndarray,
    sales_date: np.ndarray,
    weeks_dev: int,
    *,
    p_dd: float,
    p_wdc: float,
    ev_min_dd: float,
    ev_min_wdc: float,
    edge_min: float = -0.10,
    o_wdc: float = 1.35,
    o_dd: float = 1.45,
) -> dict:
    ah_abs = cand["ah_abs"]
    c_odds, c_prob, c_mkt_p, c_won = cand["c_odds"], cand["c_prob"], cand["c_mkt_p"], cand["c_won"]
    ev_mat = c_prob * c_odds - 1.0
    edge_mat = c_prob - c_mkt_p
    ok = np.zeros_like(c_odds, dtype=bool)

    for j in range(4):
        ok[:, j] = (
            (ah_abs >= 1.0 - 1e-6)
            & np.isfinite(c_odds[:, j])
            & (c_odds[:, j] >= o_wdc) & (c_odds[:, j] <= 1.95)
            & (c_prob[:, j] >= p_wdc)
            & (ev_mat[:, j] >= ev_min_wdc)
            & (edge_mat[:, j] >= edge_min)
            & (ev_mat[:, j] > cand["ev_ah_best"])
        )
    for j, allow in ((4, cand["allow_dd_h"]), (5, cand["allow_dd_a"])):
        ok[:, j] = (
            (ah_abs <= 1.25 + 1e-6)
            & allow
            & np.isfinite(c_odds[:, j])
            & (c_odds[:, j] >= o_dd) & (c_odds[:, j] <= 2.20)
            & (c_prob[:, j] >= p_dd)
            & (ev_mat[:, j] >= ev_min_dd)
            & (edge_mat[:, j] >= edge_min)
        )

    masked = np.where(ok, ev_mat, -999.0)
    best_k = np.argmax(masked, axis=1)
    idx = np.arange(len(ah_abs))
    sel = masked[idx, best_k] > -900.0
    osel = c_odds[idx, best_k]
    won = c_won[idx, best_k]
    pnl_vec = np.where(won, osel - 1.0, -1.0)
    res = t14.summarize_14col(sel, pnl_vec, won, osel, sales_date, dev_mask, oos_mask, weeks_dev)
    res["dd_cnt"] = int((sel & dev_mask & (best_k >= 4)).sum())
    res["wdc_cnt"] = int((sel & dev_mask & (best_k < 4)).sum())
    return res


def main() -> None:
    df, _ = exp.load_or_build_explore_base()
    oof = pd.read_parquet(exp.OOF_OUT_PATH)
    ww_eval = df.merge(oof, on="match_id", how="inner")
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

    cand = sup.build_candidates(ww_r5, "V2_ens_l2_120", ah0_mode="both")

    print("=== 一、统一放宽 EV 下限 (p双平>=0.580, p胜负>=0.660, O胜>=1.35, O双平>=1.45, 放开Edge限制) ===")
    for ev_min in (0.00, -0.01, -0.015, -0.02, -0.03, -0.04, -0.05):
        r = eval_ev_relax(cand, dev_mask, oos_mask, sales_date, weeks_dev, p_dd=0.580, p_wdc=0.660, ev_min_dd=ev_min, ev_min_wdc=ev_min)
        print(f"V2_ens | R5+ | EV>={ev_min:+.3f} (双平{r['dd_cnt']}/胜负{r['wdc_cnt']}) | {r['dev_bets']} | {r['dev_bpw']:.2f} | {r['dev_hit']*100:.1f}% | {r['dev_odds']:.2f} | {r['dev_pnl']:+.2f} | {r['dev_dd']:.2f} | {r['dev_roi']*100:+.2f}% | {r['dev_lsb']} | {r['dev_lsd']} | {r['oos_bets']} | {r['oos_pnl']:+.2f}")

    print("\n=== 二、只放宽双平 EV (抵消92.5%保守压水)，胜负保持 EV>=0.00 (p双平>=0.580, p胜负>=0.660) ===")
    for ev_dd in (0.00, -0.01, -0.015, -0.02, -0.03, -0.04, -0.05):
        r = eval_ev_relax(cand, dev_mask, oos_mask, sales_date, weeks_dev, p_dd=0.580, p_wdc=0.660, ev_min_dd=ev_dd, ev_min_wdc=0.00)
        print(f"V2_ens | R5+ | 双平EV>={ev_dd:+.3f},胜负>=0 (双平{r['dd_cnt']}/胜负{r['wdc_cnt']}) | {r['dev_bets']} | {r['dev_bpw']:.2f} | {r['dev_hit']*100:.1f}% | {r['dev_odds']:.2f} | {r['dev_pnl']:+.2f} | {r['dev_dd']:.2f} | {r['dev_roi']*100:+.2f}% | {r['dev_lsb']} | {r['dev_lsd']} | {r['oos_bets']} | {r['oos_pnl']:+.2f}")

    print("\n=== 三、叠加略放宽 O双平>=1.40 & p胜负>=0.65 (双平EV>=-0.02/-0.03) ===")
    for p_dd, p_wdc, o_dd, ev_dd, ev_w in (
        (0.580, 0.660, 1.40, -0.02, 0.00),
        (0.580, 0.660, 1.40, -0.03, 0.00),
        (0.580, 0.650, 1.40, -0.02, -0.01),
        (0.575, 0.660, 1.45, -0.02, 0.00),
        (0.570, 0.660, 1.45, -0.02, 0.00),
    ):
        r = eval_ev_relax(cand, dev_mask, oos_mask, sales_date, weeks_dev, p_dd=p_dd, p_wdc=p_wdc, ev_min_dd=ev_dd, ev_min_wdc=ev_w, o_dd=o_dd)
        print(f"V2_ens | R5+ | pDD>={p_dd:.3f}(O>={o_dd:.2f},EV>={ev_dd:+.2f}),pW>={p_wdc:.2f}(EV>={ev_w:+.2f}) | {r['dev_bets']} | {r['dev_bpw']:.2f} | {r['dev_hit']*100:.1f}% | {r['dev_odds']:.2f} | {r['dev_pnl']:+.2f} | {r['dev_dd']:.2f} | {r['dev_roi']*100:+.2f}% | {r['dev_lsb']} | {r['dev_lsd']} | {r['oos_bets']} | {r['oos_pnl']:+.2f}")


if __name__ == "__main__":
    main()
