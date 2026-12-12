"""不推臭水(O>=1.44)：放开胜负盘口到 |AH|>=0.75 / 0.50 + 双平宽p扫描（纯Bet365 + V3.3去重，只按Dev看）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
CODE_DIR = ROOT / "code"
V33_DIR = ROOT / "research" / "experiments" / "EXP-V33-C0-C1"
for _p in (str(EXP_DIR), str(ROOT), str(CODE_DIR), str(V33_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_jc_v33_big5 as base
import run_jc_v33_ablation as abl
import run_jc_v33_ww_explore as exp
import eval_ww_and_template14 as t14
import run_clean_b365_dedup as clean


def eval_custom(
    cand: dict[str, np.ndarray],
    dev_mask: np.ndarray,
    oos_mask: np.ndarray,
    sales_date: np.ndarray,
    weeks_dev: int,
    *,
    ah_min_w: float,
    p_wdc: float,
    ev_wdc: float,
    o_wdc: float,
    p_dd: float,
    ev_dd: float,
    o_dd: float = 1.45,
    enable_wdc: bool = True,
    enable_dd: bool = True,
    exclude_wdc_mids: set[int] | None = None,
) -> dict:
    ah_abs = cand["ah_abs"]
    mids = cand["match_id"]
    c_odds, c_prob, c_won = cand["c_odds"], cand["c_prob"], cand["c_won"]
    ev_mat = c_prob * c_odds - 1.0
    ok = np.zeros_like(c_odds, dtype=bool)
    wdc_blk = np.array([int(m) in exclude_wdc_mids for m in mids], dtype=bool) if exclude_wdc_mids else np.zeros(len(mids), dtype=bool)

    if enable_wdc:
        for j in range(4):
            ok[:, j] = (
                (~wdc_blk)
                & (ah_abs >= ah_min_w - 1e-6)
                & np.isfinite(c_odds[:, j])
                & (c_odds[:, j] >= o_wdc) & (c_odds[:, j] <= 2.10)
                & (c_prob[:, j] >= p_wdc)
                & (ev_mat[:, j] >= ev_wdc)
            )
    if enable_dd:
        for j, allow in ((4, cand["allow_dd_h"]), (5, cand["allow_dd_a"])):
            ok[:, j] = (
                (ah_abs <= 1.25 + 1e-6)
                & allow
                & np.isfinite(c_odds[:, j])
                & (c_odds[:, j] >= o_dd) & (c_odds[:, j] <= 2.25)
                & (c_prob[:, j] >= p_dd)
                & (ev_mat[:, j] >= ev_dd)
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
    res["sel_mask"] = sel
    res["osel"] = osel
    res["won"] = won
    res["pnl_vec"] = pnl_vec
    return res


def main() -> None:
    v33_all_mids, _ = clean.load_v33_early_main_picks()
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

    cand = clean.build_b365_candidates(ww_r5, "V2_ens_l2_120")

    def show_row(tag: str, r: dict, kw: dict) -> None:
        s_str = []
        for s in (*base.DEV_SEASONS, base.REF_SEASON):
            sr = eval_custom(cand, s_masks[s], oos_mask, sales_date, 1, exclude_wdc_mids=v33_all_mids, **kw)
            s_str.append(f"{s}:{sr['dev_bets']}注/{sr['dev_pnl']:+.2f}")
        print(
            f"{tag} ({r['dd_cnt']}双/{r['wdc_cnt']}胜) | {r['dev_bets']} | {r['dev_bpw']:.2f} | "
            f"{r['dev_hit']*100:.1f}% | {r['dev_odds']:.2f} | {r['dev_pnl']:+.2f} | {r['dev_dd']:.2f} | "
            f"{r['dev_roi']*100:+.2f}% | {r['dev_lsb']} | {r['dev_lsd']} | {r['oos_bets']} | {r['oos_pnl']:+.2f} || {' | '.join(s_str)}"
        )

    print("\n=== 一、纯「胜负单」放开半一/半球盘 + 砍掉 <1.44 臭水（纯Bet365 + V3.3去重）===")
    for ah_m, pw, evw, ow in (
        (0.75, 0.62, 0.00, 1.44),
        (0.75, 0.60, 0.00, 1.44),
        (0.75, 0.58, 0.00, 1.44),
        (0.75, 0.60, -0.02, 1.44),
        (0.75, 0.62, -0.02, 1.44),
        (0.75, 0.62, -0.04, 1.44),
        (0.50, 0.58, 0.00, 1.44),
        (0.50, 0.55, 0.00, 1.44),
        (0.50, 0.55, 0.02, 1.44),
        (0.50, 0.60, -0.02, 1.44),
    ):
        kw = dict(ah_min_w=ah_m, p_wdc=pw, ev_wdc=evw, o_wdc=ow, p_dd=0.99, ev_dd=9.0, enable_wdc=True, enable_dd=False)
        r = eval_custom(cand, dev_mask, oos_mask, sales_date, weeks_dev, exclude_wdc_mids=v33_all_mids, **kw)
        show_row(f"仅胜负 |AH|>={ah_m:.2f}, p>={pw:.2f}, EV>={evw:+.2f}, O>={ow:.2f}", r, kw)

    print("\n=== 二、纯「双平单」放宽 p 双平扫描（均赔天然 1.65~1.80）===")
    for pd_, evd in (
        (0.54, 0.00),
        (0.55, 0.00),
        (0.56, 0.00),
        (0.57, 0.00),
        (0.58, 0.00),
        (0.58, 0.02),
        (0.59, 0.00),
        (0.55, 0.02),
        (0.56, 0.02),
        (0.56, 0.03),
    ):
        kw = dict(ah_min_w=9.0, p_wdc=0.99, ev_wdc=9.0, o_wdc=1.44, p_dd=pd_, ev_dd=evd, enable_wdc=False, enable_dd=True)
        r = eval_custom(cand, dev_mask, oos_mask, sales_date, weeks_dev, exclude_wdc_mids=v33_all_mids, **kw)
        show_row(f"仅双平 p双>={pd_:.2f}, EV>={evd:+.2f}, O>=1.45", r, kw)

    print("\n=== 三、高均赔(O>=1.44) 合并主推池候选 + VIP 区分度对比 ===")
    combos = [
        ("主推C1: |AH|>=0.50, p胜>=0.58, EV胜>=0.00, p双>=0.56, EV双>=0.00", dict(ah_min_w=0.50, p_wdc=0.58, ev_wdc=0.00, o_wdc=1.44, p_dd=0.56, ev_dd=0.00)),
        ("主推C2: |AH|>=0.50, p胜>=0.55, EV胜>=0.00, p双>=0.55, EV双>=0.00", dict(ah_min_w=0.50, p_wdc=0.55, ev_wdc=0.00, o_wdc=1.44, p_dd=0.55, ev_dd=0.00)),
        ("主推C3: |AH|>=0.75, p胜>=0.60, EV胜>=-0.02, p双>=0.56, EV双>=0.00", dict(ah_min_w=0.75, p_wdc=0.60, ev_wdc=-0.02, o_wdc=1.44, p_dd=0.56, ev_dd=0.00)),
        ("主推C4: |AH|>=0.75, p胜>=0.60, EV胜>=0.00, p双>=0.56, EV双>=0.00", dict(ah_min_w=0.75, p_wdc=0.60, ev_wdc=0.00, o_wdc=1.44, p_dd=0.56, ev_dd=0.00)),
        ("主推C5: |AH|>=0.75, p胜>=0.60, EV胜>=-0.02, p双>=0.58, EV双>=0.00", dict(ah_min_w=0.75, p_wdc=0.60, ev_wdc=-0.02, o_wdc=1.44, p_dd=0.58, ev_dd=0.00)),
        ("VIP-H1: |AH|>=0.75, p胜>=0.62, EV胜>=0.02, p双>=0.58, EV双>=0.00", dict(ah_min_w=0.75, p_wdc=0.62, ev_wdc=0.02, o_wdc=1.44, p_dd=0.58, ev_dd=0.00)),
        ("VIP-H2: |AH|>=0.50, p胜>=0.58, EV胜>=0.02, p双>=0.58, EV双>=0.02", dict(ah_min_w=0.50, p_wdc=0.58, ev_wdc=0.02, o_wdc=1.44, p_dd=0.58, ev_dd=0.02)),
        ("VIP-H3: 纯高EV双平+胜(p胜>=0.62, EV胜>=0.01, p双>=0.58, EV双>=0.01)", dict(ah_min_w=0.75, p_wdc=0.62, ev_wdc=0.01, o_wdc=1.44, p_dd=0.58, ev_dd=0.01)),
    ]
    for tag, kw in combos:
        r = eval_custom(cand, dev_mask, oos_mask, sales_date, weeks_dev, exclude_wdc_mids=v33_all_mids, **kw)
        show_row(tag, r, kw)


if __name__ == "__main__":
    main()
