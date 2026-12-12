"""从胜负双平池中筛选高胜率、低回撤、四季全正的 VIP 档位。"""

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
import scan_ev_relax as evr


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
    s_masks = {s: (seasons == s) for s in (*base.DEV_SEASONS, base.REF_SEASON)}

    cand = sup.build_candidates(ww_r5, "V2_ens_l2_120", ah0_mode="both")

    rows = []
    for p_dd in (0.58, 0.59, 0.60, 0.61, 0.62):
        for p_wdc in (0.66, 0.68, 0.69, 0.70, 0.72):
            for ev_min in (0.00, -0.02, -0.03, -0.04):
                for o_wdc in (1.35, 1.40):
                    r = evr.eval_ev_relax(
                        cand, dev_mask, oos_mask, sales_date, weeks_dev,
                        p_dd=p_dd, p_wdc=p_wdc, ev_min_dd=ev_min, ev_min_wdc=ev_min,
                        o_wdc=o_wdc, o_dd=1.45,
                    )
                    if r["dev_bets"] < 35 or r["oos_bets"] < 2:
                        continue
                    # 逐季计算 PnL 与命中率
                    s_pnls = {}
                    s_hits = {}
                    s_bets = {}
                    for s, sm in s_masks.items():
                        sr = evr.eval_ev_relax(
                            cand, sm, oos_mask, sales_date, 1,
                            p_dd=p_dd, p_wdc=p_wdc, ev_min_dd=ev_min, ev_min_wdc=ev_min,
                            o_wdc=o_wdc, o_dd=1.45,
                        )
                        s_pnls[s] = sr["dev_pnl"]
                        s_hits[s] = sr["dev_hit"]
                        s_bets[s] = sr["dev_bets"]
                    min_s_pnl = min(s_pnls.values())
                    if min_s_pnl > 0 and r["dev_hit"] >= 0.68 and r["dev_roi"] > 0.05:
                        rows.append({
                            "rule": f"p双>={p_dd:.2f},p胜>={p_wdc:.2f},EV>={ev_min:+.2f},O胜>={o_wdc:.2f}",
                            "dd_cnt": r["dd_cnt"], "wdc_cnt": r["wdc_cnt"],
                            "dev_bets": r["dev_bets"], "dev_bpw": r["dev_bpw"],
                            "dev_hit": r["dev_hit"], "dev_odds": r["dev_odds"],
                            "dev_pnl": r["dev_pnl"], "dev_dd": r["dev_dd"],
                            "dev_roi": r["dev_roi"], "dev_lsb": r["dev_lsb"], "dev_lsd": r["dev_lsd"],
                            "oos_bets": r["oos_bets"], "oos_pnl": r["oos_pnl"],
                            "min_s_pnl": min_s_pnl,
                            "s23": f"{s_bets['23/24']}注/{s_pnls['23/24']:+.2f}",
                            "s24": f"{s_bets['24/25']}注/{s_pnls['24/25']:+.2f}",
                            "s25": f"{s_bets['25/26']}注/{s_pnls['25/26']:+.2f}",
                            "s26": f"{s_bets['26/27']}注/{s_pnls['26/27']:+.2f}",
                        })

    rdf = pd.DataFrame(rows)
    print(f"=== 满足【四季全正 + Dev胜率>=68% + ROI>5% + Dev>=35注】共 {len(rdf)} 组 ===")
    if len(rdf):
        top = rdf.sort_values(["dev_hit", "dev_roi", "dev_bets"], ascending=[False, False, False]).head(15)
        for _, r in top.iterrows():
            print(
                f"V2_ens | R5+ | {r['rule']} ({r['dd_cnt']}/{r['wdc_cnt']}) | "
                f"{r['dev_bets']} | {r['dev_bpw']:.2f} | {r['dev_hit']*100:.1f}% | {r['dev_odds']:.2f} | "
                f"{r['dev_pnl']:+.2f} | {r['dev_dd']:.2f} | {r['dev_roi']*100:+.2f}% | "
                f"{r['dev_lsb']} | {r['dev_lsd']} | {r['oos_bets']} | {r['oos_pnl']:+.2f} "
                f"|| 四季: {r['s23']} | {r['s24']} | {r['s25']} | {r['s26']}"
            )


if __name__ == "__main__":
    main()
