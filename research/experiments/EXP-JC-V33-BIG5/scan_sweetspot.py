"""精细扫描胜负双平池 p双平 in [0.55, 0.585] x p胜负 in [0.65, 0.68] 中间甜点档。"""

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

    bjt = pd.to_datetime(ww_r5["kickoff_utc"], utc=True) + pd.Timedelta(hours=8)
    sales_date = (bjt - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d").to_numpy()
    seasons = ww_r5["season_short"].to_numpy()
    dev_mask = np.isin(seasons, base.DEV_SEASONS)
    oos_mask = seasons == base.REF_SEASON

    cand = sup.build_candidates(ww_r5, "V2_ens_l2_120", ah0_mode="both")

    rows = []
    for p_dd in (0.55, 0.555, 0.56, 0.565, 0.57, 0.575, 0.58):
        for p_wdc in (0.65, 0.66, 0.67, 0.68):
            for ev_min in (0.00, 0.01):
                r = sup.eval_pool(
                    cand, dev_mask, oos_mask, sales_date, weeks_map,
                    dd_ah_max=1.25, wdc_ah_min=1.0,
                    o_min_wdc=1.35, o_min_dd=1.45,
                    p_min_wdc=p_wdc, p_min_dd=p_dd,
                    edge_min_wdc=0.00, edge_min_dd=0.00, ev_min=ev_min,
                )
                r["p_dd"] = p_dd
                r["p_wdc"] = p_wdc
                r["ev_min"] = ev_min
                rows.append(r)

    res = pd.DataFrame(rows)
    # 展示 EV>=0.00 下 p_wdc=0.66 的完整阶梯（看 p_dd 从 0.55 到 0.58 的平滑过渡）
    print("=== 阶梯对比（固定 p胜负>=0.66, EV>=0.00，看 p双平 0.55 -> 0.58 过渡）===")
    sub = res[(res["p_wdc"] == 0.66) & (res["ev_min"] == 0.00)].sort_values("p_dd", ascending=False)
    print(sub[
        ["p_dd", "p_wdc", "dev_bets", "dev_bpw", "dev_hit", "dev_odds", "dev_pnl", "dev_roi", "dev_dd", "dev_ls", "dd_share", "oos_bets", "oos_hit", "oos_pnl"]
    ].to_string(index=False))

    # 展示 EV>=0.01 的最优 Top 10（按 Dev 胜率降序，且 Dev ROI > 0.05）
    print("\n=== EV>=0.01 精筛 Top 10（按 Dev 胜率降序）===")
    sub2 = res[(res["ev_min"] == 0.01) & (res["dev_roi"] > 0.05)].sort_values(["dev_hit", "dev_roi"], ascending=False).head(10)
    print(sub2[
        ["p_dd", "p_wdc", "dev_bets", "dev_bpw", "dev_hit", "dev_odds", "dev_pnl", "dev_roi", "dev_dd", "dev_ls", "dd_share", "oos_bets", "oos_hit", "oos_pnl"]
    ].to_string(index=False))

    # 额外检查按赛季分年稳健性（针对 p_dd=0.57, 0.575, 0.58 搭配 p_wdc=0.66, EV>=0.00）
    print("\n=== 三个核心甜点档的分赛季明细 ===")
    for p_dd in (0.565, 0.57, 0.575, 0.58):
        print(f"-- pDD>={p_dd:.3f} | pW>=0.66 | EV>=0.00 --")
        for s in (*base.DEV_SEASONS, base.REF_SEASON):
            sm = seasons == s
            r = sup.eval_pool(
                cand, sm, oos_mask, sales_date, {"Dev": 1, base.REF_SEASON: 1},
                dd_ah_max=1.25, wdc_ah_min=1.0,
                o_min_wdc=1.35, o_min_dd=1.45,
                p_min_wdc=0.66, p_min_dd=p_dd,
                edge_min_wdc=0.00, edge_min_dd=0.00, ev_min=0.00,
            )
            hr = f"{r['dev_hit']*100:.1f}%" if np.isfinite(r["dev_hit"]) else "N/A"
            roi = f"{r['dev_roi']*100:+.2f}%" if np.isfinite(r["dev_roi"]) else "N/A"
            print(f"  {s}: bets={r['dev_bets']:2d} | hit={hr:>6s} | odds={r['dev_odds']:.2f} | pnl={r['dev_pnl']:+6.2f} | roi={roi:>7s}")


if __name__ == "__main__":
    main()
