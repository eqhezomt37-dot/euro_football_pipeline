"""固定 p双平>=0.580，精细扫描 p胜负 阶梯与完整出单结构/周均单数明细。"""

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


def detailed_eval(
    cand: dict[str, np.ndarray],
    dev_mask: np.ndarray,
    oos_mask: np.ndarray,
    sales_date: np.ndarray,
    weeks_map: dict[str, int],
    p_wdc: float,
    o_min_wdc: float = 1.35,
    p_dd: float = 0.580,
    o_min_dd: float = 1.45,
) -> dict:
    ah_abs = cand["ah_abs"]
    ah_line = cand["ah_line"]
    c_odds = cand["c_odds"]
    c_prob = cand["c_prob"]
    c_mkt_p = cand["c_mkt_p"]
    c_won = cand["c_won"]
    ev_mat = c_prob * c_odds - 1.0
    edge_mat = c_prob - c_mkt_p

    n = len(ah_abs)
    ok = np.zeros((n, 6), dtype=bool)
    wdc_zone = ah_abs >= 1.0 - 1e-6
    for j in range(4):
        ok[:, j] = (
            wdc_zone
            & np.isfinite(c_odds[:, j])
            & (c_odds[:, j] >= o_min_wdc) & (c_odds[:, j] <= 1.95)
            & (c_prob[:, j] >= p_wdc)
            & (ev_mat[:, j] >= 0.0)
            & (edge_mat[:, j] >= 0.0)
            & (ev_mat[:, j] > cand["ev_ah_best"])
        )
    dd_zone = ah_abs <= 1.25 + 1e-6
    for j, allow in ((4, cand["allow_dd_h"]), (5, cand["allow_dd_a"])):
        ok[:, j] = (
            dd_zone
            & allow
            & np.isfinite(c_odds[:, j])
            & (c_odds[:, j] >= o_min_dd) & (c_odds[:, j] <= 2.20)
            & (c_prob[:, j] >= p_dd)
            & (ev_mat[:, j] >= 0.0)
            & (edge_mat[:, j] >= 0.0)
        )

    masked = np.where(ok, ev_mat, -999.0)
    best_k = np.argmax(masked, axis=1)
    idx = np.arange(n)
    sel = masked[idx, best_k] > -900.0
    osel = c_odds[idx, best_k]
    won = c_won[idx, best_k]

    d_sel = sel & dev_mask
    o_sel = sel & oos_mask
    d_m = exp._summarize_bets(d_sel, won, osel, sales_date, weeks_map["Dev"])
    o_m = exp._summarize_bets(o_sel, won, osel, sales_date, weeks_map[base.REF_SEASON])

    dd_cnt = int((d_sel & (best_k >= 4)).sum())
    wdc_cnt = int((d_sel & (best_k < 4)).sum())
    ah0_dd_cnt = int((d_sel & (best_k >= 4) & (np.abs(ah_line) < 1e-6)).sum())

    # 细分玩法计数 (Dev)
    names = ["主胜", "客胜", "1X不败", "X2不败", "主双平", "客双平"]
    breakdown = {nm: int((d_sel & (best_k == j)).sum()) for j, nm in enumerate(names)}

    return {
        "p_wdc": p_wdc, "o_min_wdc": o_min_wdc,
        "dev_bets": d_m["bets"], "dev_bpw": d_m["bpw"],
        "dd_cnt": dd_cnt, "wdc_cnt": wdc_cnt, "ah0_dd_cnt": ah0_dd_cnt,
        "dev_hit": d_m["hit_rate"], "dev_odds": d_m["avg_odds"],
        "dev_pnl": d_m["pnl_sum"], "dev_roi": d_m["roi"],
        "dev_dd": d_m["pnl_dd"], "dev_ls": d_m["max_ls"],
        "oos_bets": o_m["bets"], "oos_bpw": o_m["bpw"],
        "oos_hit": o_m["hit_rate"], "oos_odds": o_m["avg_odds"],
        "oos_pnl": o_m["pnl_sum"], "oos_roi": o_m["roi"],
        **breakdown,
    }


def main() -> None:
    df, _ = exp.load_or_build_explore_base()
    oof = pd.read_parquet(exp.OOF_OUT_PATH)
    ww_eval = df.merge(oof, on="match_id", how="inner")
    ww_r5 = abl.apply_round_guard(ww_eval, 5).reset_index(drop=True)

    bjt_all = pd.to_datetime(ww_eval["kickoff_utc"], utc=True) + pd.Timedelta(hours=8)
    sdate_all = bjt_all - pd.Timedelta(hours=12)
    iso_ww = sdate_all.dt.isocalendar()
    ww_week = iso_ww.year.astype(str) + "-" + iso_ww.week.astype(str).str.zfill(2)
    weeks_map = {
        "Dev": int(ww_week[ww_eval["season_short"].isin(base.DEV_SEASONS)].nunique()),
        base.REF_SEASON: int(ww_week[ww_eval["season_short"].eq(base.REF_SEASON)].nunique()),
    }
    print(f"有效周数: Dev={weeks_map['Dev']}周, 26/27={weeks_map[base.REF_SEASON]}周")

    bjt = pd.to_datetime(ww_r5["kickoff_utc"], utc=True) + pd.Timedelta(hours=8)
    sales_date = (bjt - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d").to_numpy()
    seasons = ww_r5["season_short"].to_numpy()
    dev_mask = np.isin(seasons, base.DEV_SEASONS)
    oos_mask = seasons == base.REF_SEASON

    cand = sup.build_candidates(ww_r5, "V2_ens_l2_120", ah0_mode="both")

    print("\n=== 固定 p双平>=0.580 (O>=1.45), 扫描 p胜负 (O>=1.35) ===")
    rows = [detailed_eval(cand, dev_mask, oos_mask, sales_date, weeks_map, p_wdc=p) for p in (0.62, 0.63, 0.64, 0.65, 0.66, 0.67, 0.68, 0.69, 0.70)]
    rdf = pd.DataFrame(rows)
    cols = ["p_wdc", "dev_bets", "dev_bpw", "dd_cnt", "wdc_cnt", "dev_hit", "dev_odds", "dev_pnl", "dev_roi", "dev_dd", "dev_ls", "oos_bets", "oos_bpw", "oos_hit", "oos_pnl"]
    print(rdf[cols].to_string(index=False))

    print("\n=== 玩法出单构成明细 (Dev, 固定 p双平>=0.580) ===")
    bcols = ["p_wdc", "dev_bets", "主双平", "客双平", "ah0_dd_cnt", "主胜", "客胜", "1X不败", "X2不败"]
    print(rdf[bcols].to_string(index=False))

    print("\n=== 赔率下限敏感度检查 (p胜负=0.65/0.66/0.67 x O_min_wdc=1.30/1.35/1.40) ===")
    srows = []
    for p in (0.65, 0.66, 0.67):
        for o in (1.30, 1.35, 1.40):
            srows.append(detailed_eval(cand, dev_mask, oos_mask, sales_date, weeks_map, p_wdc=p, o_min_wdc=o))
    sdf = pd.DataFrame(srows)
    print(sdf[["p_wdc", "o_min_wdc", "dev_bets", "dev_bpw", "wdc_cnt", "dev_hit", "dev_odds", "dev_pnl", "dev_roi", "dev_dd", "oos_bets", "oos_hit", "oos_pnl"]].to_string(index=False))


if __name__ == "__main__":
    main()
