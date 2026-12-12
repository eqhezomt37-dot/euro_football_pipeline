"""测试 胜负EV放宽 + 双平守正EV + 抬高胜负最低赔率(O胜) 扫档，并附带检查「隐藏VIP后剩余池」表现。"""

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


def eval_split_ev(
    cand: dict[str, np.ndarray],
    dev_mask: np.ndarray,
    oos_mask: np.ndarray,
    sales_date: np.ndarray,
    weeks_dev: int,
    *,
    p_dd: float,
    p_wdc: float,
    ev_dd: float,
    ev_wdc: float,
    o_wdc: float,
    o_dd: float = 1.45,
    exclude_wdc_mids: set[int] | None = None,
) -> dict:
    ah_abs = cand["ah_abs"]
    mids = cand["match_id"]
    c_odds, c_prob, c_won = cand["c_odds"], cand["c_prob"], cand["c_won"]
    ev_mat = c_prob * c_odds - 1.0
    ok = np.zeros_like(c_odds, dtype=bool)
    wdc_blk = np.array([int(m) in exclude_wdc_mids for m in mids], dtype=bool) if exclude_wdc_mids else np.zeros(len(mids), dtype=bool)

    for j in range(4):
        ok[:, j] = (
            (~wdc_blk)
            & (ah_abs >= 1.0 - 1e-6)
            & np.isfinite(c_odds[:, j])
            & (c_odds[:, j] >= o_wdc) & (c_odds[:, j] <= 1.95)
            & (c_prob[:, j] >= p_wdc)
            & (ev_mat[:, j] >= ev_wdc)
        )
    for j, allow in ((4, cand["allow_dd_h"]), (5, cand["allow_dd_a"])):
        ok[:, j] = (
            (ah_abs <= 1.25 + 1e-6)
            & allow
            & np.isfinite(c_odds[:, j])
            & (c_odds[:, j] >= o_dd) & (c_odds[:, j] <= 2.20)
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
    res["best_k"] = best_k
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

    print("\n=== 一、胜负放宽 + 双平守正EV + 抬高胜负最低赔率 O胜 对比（纯Bet365 + V3.3去重，14列模板）===")
    configs = [
        ("原Tier2对照: 胜EV>=-0.04, 双EV>=-0.04, O胜>=1.35", 0.58, 0.66, -0.04, -0.04, 1.35, 1.45),
        ("改良1: 胜EV>=-0.04, 双EV>=0.00, O胜>=1.35", 0.58, 0.66, 0.00, -0.04, 1.35, 1.45),
        ("改良2: 胜EV>=-0.04, 双EV>=0.00, O胜>=1.40", 0.58, 0.66, 0.00, -0.04, 1.40, 1.45),
        ("改良3: 胜EV>=-0.04, 双EV>=0.00, O胜>=1.45", 0.58, 0.66, 0.00, -0.04, 1.45, 1.45),
        ("改良4: 胜EV>=-0.04, 双EV>=0.00, O胜>=1.50", 0.58, 0.66, 0.00, -0.04, 1.50, 1.45),
        ("改良5: 胜EV>=-0.03, 双EV>=0.00, O胜>=1.40", 0.58, 0.66, 0.00, -0.03, 1.40, 1.45),
        ("改良6: 胜EV>=-0.02, 双EV>=0.00, O胜>=1.40", 0.58, 0.66, 0.00, -0.02, 1.40, 1.45),
        ("VIP-B: 胜EV>=0.00, 双EV>=0.00, p双>=0.59, p胜>=0.68, O胜>=1.35", 0.59, 0.68, 0.00, 0.00, 1.35, 1.45),
        ("VIP-B2: 胜EV>=0.00, 双EV>=0.00, p双>=0.59, p胜>=0.68, O胜>=1.40", 0.59, 0.68, 0.00, 0.00, 1.40, 1.45),
    ]
    saved = {}
    for tag, p_dd, p_wdc, ev_dd, ev_wdc, o_wdc, o_dd in configs:
        r = eval_split_ev(
            cand, dev_mask, oos_mask, sales_date, weeks_dev,
            p_dd=p_dd, p_wdc=p_wdc, ev_dd=ev_dd, ev_wdc=ev_wdc, o_wdc=o_wdc, o_dd=o_dd,
            exclude_wdc_mids=v33_all_mids,
        )
        saved[tag] = r
        s_str = []
        for s in (*base.DEV_SEASONS, base.REF_SEASON):
            sr = eval_split_ev(
                cand, s_masks[s], oos_mask, sales_date, 1,
                p_dd=p_dd, p_wdc=p_wdc, ev_dd=ev_dd, ev_wdc=ev_wdc, o_wdc=o_wdc, o_dd=o_dd,
                exclude_wdc_mids=v33_all_mids,
            )
            s_str.append(f"{s}:{sr['dev_bets']}注/{sr['dev_pnl']:+.2f}")
        print(
            f"V2_ens(B365) | R5+ | {tag} ({r['dd_cnt']}双/{r['wdc_cnt']}胜) | "
            f"{r['dev_bets']} | {r['dev_bpw']:.2f} | {r['dev_hit']*100:.1f}% | {r['dev_odds']:.2f} | "
            f"{r['dev_pnl']:+.2f} | {r['dev_dd']:.2f} | {r['dev_roi']*100:+.2f}% | "
            f"{r['dev_lsb']} | {r['dev_lsd']} | {r['oos_bets']} | {r['oos_pnl']:+.2f} || {' | '.join(s_str)}"
        )

    # 二、如果「非VIP看不到VIP单」，剩余池（主推 - VIP）长什么样？
    print("\n=== 二、如果隐藏 VIP 单，剩余「纯非VIP单」表现对比 ===")
    vip_sel = saved["VIP-B2: 胜EV>=0.00, 双EV>=0.00, p双>=0.59, p胜>=0.68, O胜>=1.40"]["sel_mask"]
    for main_tag in (
        "改良1: 胜EV>=-0.04, 双EV>=0.00, O胜>=1.35",
        "改良2: 胜EV>=-0.04, 双EV>=0.00, O胜>=1.40",
        "改良3: 胜EV>=-0.04, 双EV>=0.00, O胜>=1.45",
    ):
        rm = saved[main_tag]
        rem_sel = rm["sel_mask"] & (~vip_sel)
        rem_res = t14.summarize_14col(
            rem_sel, rm["pnl_vec"], rm["won"], rm["osel"], sales_date, dev_mask, oos_mask, weeks_dev
        )
        print(
            f"扣除VIP-B2后的剩余池 ({main_tag[:3]}) | {rem_res['dev_bets']}注 | "
            f"胜率={rem_res['dev_hit']*100:.1f}% | 均赔={rem_res['dev_odds']:.2f} | "
            f"PnL={rem_res['dev_pnl']:+.2f} | ROI={rem_res['dev_roi']*100:+.2f}% | "
            f"回撤={rem_res['dev_dd']:.2f} | 26/27={rem_res['oos_bets']}注/{rem_res['oos_pnl']:+.2f}"
        )


if __name__ == "__main__":
    main()
