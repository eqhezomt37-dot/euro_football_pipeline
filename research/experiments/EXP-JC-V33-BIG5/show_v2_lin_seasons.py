"""只读查看 V2_lin_l2_120 主任 2 串 1 (R5+) Dev 优选偏稳与高赔两档的分赛季逐年明细。"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
for _p in (str(EXP_DIR), str(ROOT), str(ROOT / "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_jc_v33_big5 as base
import run_jc_v33_ablation as abl
import run_jc_v33_ww_explore as exp


def main() -> None:
    df, _ = exp.load_or_build_explore_base()
    oof = pd.read_parquet(exp.OOF_OUT_PATH)
    v31 = pd.read_parquet(base.V31_OOF_PATH).copy()
    v31["match_id"] = pd.to_numeric(v31["main_fixture_id"], errors="coerce").astype("Int64")
    v31 = v31.dropna(subset=["match_id"]).copy()
    v31["match_id"] = v31["match_id"].astype(np.int64)
    v31 = v31.drop_duplicates("match_id")

    jc = v31.merge(df[["match_id", "team_played_min", "prior_lh", "prior_la"]], on="match_id", how="inner").merge(
        oof[["match_id", "V2_lin_l2_120"]], on="match_id", how="inner"
    )
    jc_r5 = abl.apply_round_guard(jc, 5).reset_index(drop=True)
    days_all = jc[["decision_date", "season"]].drop_duplicates().copy()
    iso = pd.to_datetime(days_all["decision_date"]).dt.isocalendar()
    days_all["week"] = iso.year.astype(str) + "-" + iso.week.astype(str).str.zfill(2)

    rows = abl.eval_parlay_model(jc_r5, "V2_lin_l2_120", "prior_lh", "prior_la", days_all, "R5+")
    for r in rows:
        if r["tier"].startswith("Dev优选"):
            print(
                f"{r['tier']} | {r['scope']:5s} | {r['bets']:3d}注 | {r['bets_per_week']:.2f}/周 | "
                f"命中{r['hit_rate']*100:5.1f}% | 均赔{r['average_odds']:.2f} | "
                f"PnL {r['profit']:+6.2f} | ROI {r['roi']*100:+6.2f}% | "
                f"DD {r['max_daily_drawdown']:5.2f} | 连黑{r['longest_losing_bets']}/{r['longest_losing_days']}"
            )


if __name__ == "__main__":
    main()
