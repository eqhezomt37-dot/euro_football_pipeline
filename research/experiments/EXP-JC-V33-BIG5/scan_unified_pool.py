"""胜负双平池统一门槛与平手盘双平探索脚本（复用 ww_explore_oof.parquet，仅只读评估）。"""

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


def build_candidates(frame: pd.DataFrame, model_col: str, ah0_mode: str = "both") -> dict[str, np.ndarray]:
    """构造 6 项候选（主胜/客胜/1X/X2/主双平0:1/客双平1:0）的赔率、模型概率、市场概率与命中标记。"""
    p7 = np.stack(frame[model_col].to_numpy())
    gd = frame["gd"].to_numpy(dtype=int)
    ah_line = frame["line"].to_numpy(dtype=float)
    ah_abs = np.abs(ah_line)

    # 1X2 最优外盘报价（Pinnacle / Bet365 取高）
    b36 = frame[["b365_1900_h", "b365_1900_d", "b365_1900_a"]].to_numpy(dtype=float)
    pin = frame[["pin_1900_h", "pin_1900_d", "pin_1900_a"]].to_numpy(dtype=float)
    pin_ok = np.isfinite(pin).all(axis=1) & (pin > 1.0).all(axis=1)
    best_1x2 = np.where(pin_ok[:, None], np.maximum(b36, pin), b36)
    oh, od, oa = best_1x2[:, 0], best_1x2[:, 1], best_1x2[:, 2]
    o_1x = 1.0 / (1.0 / oh + 1.0 / od)
    o_x2 = 1.0 / (1.0 / oa + 1.0 / od)

    # 纯市场 AH+GL 泊松计算主/客两侧 1 球胜概率与保守档双平赔率
    lh_mkt, la_mkt = exp.solve_ah_gl_lambdas(frame)
    p7_mkt = exp.lambdas_to_7probs(lh_mkt, la_mkt, rho=0.0)
    r_b36 = 1.0 / np.sum(1.0 / b36, axis=1)
    r_pin = np.where(pin_ok, 1.0 / np.sum(1.0 / np.where(pin_ok[:, None], pin, 2.0), axis=1), r_b36)
    r_1x2 = np.maximum(r_b36, r_pin)
    r_eh_cons = np.clip(r_1x2 - 0.025, 0.89, 0.945)

    p_mkt_d0 = p7_mkt[:, 3]
    p_mkt_h1 = np.clip(p7_mkt[:, 4], 0.05, 0.45)
    p_mkt_a1 = np.clip(p7_mkt[:, 2], 0.05, 0.45)

    o_eh_h1 = r_eh_cons / p_mkt_h1
    o_eh_a1 = r_eh_cons / p_mkt_a1
    o_dd_h = 1.0 / (1.0 / od + 1.0 / o_eh_h1)
    o_dd_a = 1.0 / (1.0 / od + 1.0 / o_eh_a1)

    # 模型概率
    ph = p7[:, 4:].sum(axis=1)
    pd_ = p7[:, 3]
    pa = p7[:, :3].sum(axis=1)
    p_1x = ph + pd_
    p_x2 = pa + pd_
    p_dd_h = pd_ + p7[:, 4]
    p_dd_a = pd_ + p7[:, 2]

    # 市场隐含概率
    p_pin = base.mm.devig(pin, power=True)
    p_b36 = base.mm.devig(b36, power=True)
    p_mkt_1x2 = np.where(np.isfinite(p_pin), p_pin, p_b36)

    # 同场 19:00 亚盘最佳 EV（防换壳重复）
    o_ah_h = 1.0 + frame["hk_odds"].to_numpy(dtype=float)
    o_ah_a = 1.0 + frame["opp_hk_odds"].to_numpy(dtype=float)
    p_ah_h_mod = exp._ah_home_expectation(
        frame["prior_lh"].to_numpy(dtype=float), frame["prior_la"].to_numpy(dtype=float), ah_line
    )
    ev_ah_h = np.where(np.isfinite(o_ah_h) & (o_ah_h > 1.0), p_ah_h_mod * o_ah_h - 1.0, -9.0)
    ev_ah_a = np.where(np.isfinite(o_ah_a) & (o_ah_a > 1.0), (1.0 - p_ah_h_mod) * o_ah_a - 1.0, -9.0)
    ev_ah_best = np.maximum(ev_ah_h, ev_ah_a)

    # 双平方向合法性掩码：
    # 主让 (ah_line < 0) -> 主双平(0:1); 客让 (ah_line > 0) -> 客双平(1:0)
    # 平手盘 (ah_line == 0):
    #   "both": 主双平和客双平均允许候选（择优）
    #   "fav":  按 1X2 低水方决定
    #   "old":  旧代码逻辑（强制客双平）
    is_ah0 = np.abs(ah_line) < 1e-6
    if ah0_mode == "both":
        allow_dd_h = (ah_line < -1e-6) | is_ah0
        allow_dd_a = (ah_line > 1e-6) | is_ah0
    elif ah0_mode == "fav":
        home_fav = oh <= oa
        allow_dd_h = (ah_line < -1e-6) | (is_ah0 & home_fav)
        allow_dd_a = (ah_line > 1e-6) | (is_ah0 & (~home_fav))
    else:
        allow_dd_h = ah_line < -1e-6
        allow_dd_a = ah_line >= -1e-6

    c_odds = np.column_stack([oh, oa, o_1x, o_x2, o_dd_h, o_dd_a])
    c_prob = np.column_stack([ph, pa, p_1x, p_x2, p_dd_h, p_dd_a])
    c_mkt_p = np.column_stack([
        p_mkt_1x2[:, 0], p_mkt_1x2[:, 2],
        p_mkt_1x2[:, 0] + p_mkt_1x2[:, 1], p_mkt_1x2[:, 2] + p_mkt_1x2[:, 1],
        p_mkt_d0 + p_mkt_h1, p_mkt_d0 + p_mkt_a1,
    ])
    c_won = np.column_stack([
        gd > 0, gd < 0, gd >= 0, gd <= 0,
        (gd == 0) | (gd == 1), (gd == 0) | (gd == -1),
    ])

    return {
        "ah_line": ah_line,
        "ah_abs": ah_abs,
        "c_odds": c_odds,
        "c_prob": c_prob,
        "c_mkt_p": c_mkt_p,
        "c_won": c_won,
        "ev_ah_best": ev_ah_best,
        "allow_dd_h": allow_dd_h,
        "allow_dd_a": allow_dd_a,
    }


def eval_pool(
    cand: dict[str, np.ndarray],
    dev_mask: np.ndarray,
    oos_mask: np.ndarray,
    sales_date: np.ndarray,
    weeks_map: dict[str, int],
    *,
    dd_ah_max: float,
    wdc_ah_min: float,
    o_min_wdc: float,
    o_min_dd: float,
    p_min_wdc: float,
    p_min_dd: float,
    edge_min_wdc: float,
    edge_min_dd: float,
    ev_min: float,
    dom_check: bool = True,
    rank_by: str = "ev",
) -> dict:
    ah_abs = cand["ah_abs"]
    c_odds = cand["c_odds"]
    c_prob = cand["c_prob"]
    c_mkt_p = cand["c_mkt_p"]
    c_won = cand["c_won"]
    ev_mat = c_prob * c_odds - 1.0
    edge_mat = c_prob - c_mkt_p

    n = len(ah_abs)
    ok = np.zeros((n, 6), dtype=bool)

    # 胜/负/1X/X2 (cols 0..3)
    wdc_zone = ah_abs >= wdc_ah_min - 1e-6
    for j in range(4):
        m = (
            wdc_zone
            & np.isfinite(c_odds[:, j])
            & (c_odds[:, j] >= o_min_wdc) & (c_odds[:, j] <= 1.95)
            & (c_prob[:, j] >= p_min_wdc)
            & (ev_mat[:, j] >= ev_min)
            & (edge_mat[:, j] >= edge_min_wdc)
        )
        if dom_check:
            m &= ev_mat[:, j] > cand["ev_ah_best"]
        ok[:, j] = m

    # 双平 (cols 4, 5)
    dd_zone = ah_abs <= dd_ah_max + 1e-6
    for j, allow in ((4, cand["allow_dd_h"]), (5, cand["allow_dd_a"])):
        m = (
            dd_zone
            & allow
            & np.isfinite(c_odds[:, j])
            & (c_odds[:, j] >= o_min_dd) & (c_odds[:, j] <= 2.20)
            & (c_prob[:, j] >= p_min_dd)
            & (ev_mat[:, j] >= ev_min)
            & (edge_mat[:, j] >= edge_min_dd)
        )
        ok[:, j] = m

    score = ev_mat if rank_by == "ev" else c_prob
    masked = np.where(ok, score, -999.0)
    best_k = np.argmax(masked, axis=1)
    idx = np.arange(n)
    sel = masked[idx, best_k] > -900.0
    osel = c_odds[idx, best_k]
    won = c_won[idx, best_k]
    is_dd = best_k >= 4

    d_m = exp._summarize_bets(sel & dev_mask, won, osel, sales_date, weeks_map["Dev"])
    o_m = exp._summarize_bets(sel & oos_mask, won, osel, sales_date, weeks_map[base.REF_SEASON])
    dd_share = float(is_dd[sel & dev_mask].mean()) if d_m["bets"] > 0 else np.nan
    return {
        "dev_bets": d_m["bets"], "dev_bpw": d_m["bpw"], "dev_hit": d_m["hit_rate"],
        "dev_odds": d_m["avg_odds"], "dev_pnl": d_m["pnl_sum"], "dev_dd": d_m["pnl_dd"],
        "dev_roi": d_m["roi"], "dev_ls": d_m["max_ls"], "dd_share": dd_share,
        "oos_bets": o_m["bets"], "oos_hit": o_m["hit_rate"], "oos_odds": o_m["avg_odds"],
        "oos_pnl": o_m["pnl_sum"], "oos_roi": o_m["roi"],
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

    bjt = pd.to_datetime(ww_r5["kickoff_utc"], utc=True) + pd.Timedelta(hours=8)
    sales_date = (bjt - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d").to_numpy()
    seasons = ww_r5["season_short"].to_numpy()
    dev_mask = np.isin(seasons, base.DEV_SEASONS)
    oos_mask = seasons == base.REF_SEASON

    # 1. 先检查平手盘 (AH == 0) 样本分布与三种处理方式对比（以双平 p>=0.55 为例）
    ah0_cnt = int((np.abs(ww_r5["line"].to_numpy()) < 1e-6).sum())
    print(f"=== R5+ 总场次: {len(ww_r5)}, 其中平手盘(AH=0)场次: {ah0_cnt} ===")
    for mode in ("old", "fav", "both"):
        c = build_candidates(ww_r5, "V2_ens_l2_120", ah0_mode=mode)
        r = eval_pool(
            c, dev_mask, oos_mask, sales_date, weeks_map,
            dd_ah_max=1.25, wdc_ah_min=9.9,
            o_min_wdc=1.40, o_min_dd=1.45,
            p_min_wdc=0.99, p_min_dd=0.55,
            edge_min_wdc=0.0, edge_min_dd=0.0, ev_min=0.0,
        )
        print(f"  AH=0 mode={mode:4s} | Dev={r['dev_bets']:3d} ({r['dev_bpw']:.2f}/wk) hit={r['dev_hit']*100:.1f}% odds={r['dev_odds']:.2f} pnl={r['dev_pnl']:+.2f} roi={r['dev_roi']*100:+.2f}% | 26/27={r['oos_bets']} hit={r['oos_hit']*100 if np.isfinite(r['oos_hit']) else 0:.1f}% pnl={r['oos_pnl']:+.2f}")

    cand = build_candidates(ww_r5, "V2_ens_l2_120", ah0_mode="both")

    # 2. 模式 A：完全统一一套门槛 (O_min, p_min, E_min, EV_min) + 盘口分区 (|AH|<=1.25 双平, |AH|>=1.0 胜负/不败)
    print("\n=== 模式 A：胜负双平池【完全统一一套门槛】(双平|AH|<=1.25, 胜负|AH|>=1.0+亚盘支配, 保留 Dev ROI > 0 & bets >= 60) ===")
    rows_a = []
    for dd_max in (1.0, 1.25):
        for o_min in (1.35, 1.40, 1.45):
            for p_min in (0.53, 0.55, 0.56, 0.58, 0.60, 0.62):
                for edge_min in (-0.01, 0.00, 0.01):
                    for ev_min in (-0.01, 0.00, 0.01, 0.02):
                        r = eval_pool(
                            cand, dev_mask, oos_mask, sales_date, weeks_map,
                            dd_ah_max=dd_max, wdc_ah_min=1.0,
                            o_min_wdc=o_min, o_min_dd=o_min,
                            p_min_wdc=p_min, p_min_dd=p_min,
                            edge_min_wdc=edge_min, edge_min_dd=edge_min, ev_min=ev_min,
                        )
                        if r["dev_bets"] >= 60 and np.isfinite(r["dev_roi"]) and r["dev_roi"] > 0:
                            r["rule"] = f"DD<={dd_max:.2f}|O>={o_min:.2f}|p>={p_min:.2f}|Edge>={edge_min:+.2f}|EV>={ev_min:+.2f}"
                            rows_a.append(r)
    dfa = pd.DataFrame(rows_a)
    if len(dfa):
        # 按 Dev 胜率降序看 Top 12，再按 Dev bets >= 150 且 Dev 胜率降序看 Top 12
        print("-- Top 12 by Dev Hit Rate (bets>=60, ROI>0) --")
        print(dfa.sort_values(["dev_hit", "dev_roi"], ascending=False).head(12)[
            ["rule", "dev_bets", "dev_bpw", "dev_hit", "dev_odds", "dev_pnl", "dev_roi", "dev_dd", "dd_share", "oos_bets", "oos_hit", "oos_pnl"]
        ].to_string(index=False))
        dfa_hi = dfa[dfa["dev_bets"] >= 150]
        if len(dfa_hi):
            print("\n-- Top 12 by Dev Hit Rate (bets>=150 扩量档, ROI>0) --")
            print(dfa_hi.sort_values(["dev_hit", "dev_roi"], ascending=False).head(12)[
                ["rule", "dev_bets", "dev_bpw", "dev_hit", "dev_odds", "dev_pnl", "dev_roi", "dev_dd", "dd_share", "oos_bets", "oos_hit", "oos_pnl"]
            ].to_string(index=False))

    # 3. 模式 B：同池统一算账，双平与胜负仅 p_min 分开（对照组）
    print("\n=== 模式 B：胜负双平池【同池算账，双平/胜负仅 p 分档】(双平|AH|<=1.25, 胜负|AH|>=1.0+亚盘支配, ROI>0) ===")
    rows_b = []
    for p_dd in (0.54, 0.55, 0.56, 0.58):
        for p_wdc in (0.64, 0.65, 0.66, 0.68):
            for ev_min in (0.00, 0.01):
                for edge_min in (-0.01, 0.00, 0.01):
                    r = eval_pool(
                        cand, dev_mask, oos_mask, sales_date, weeks_map,
                        dd_ah_max=1.25, wdc_ah_min=1.0,
                        o_min_wdc=1.35, o_min_dd=1.45,
                        p_min_wdc=p_wdc, p_min_dd=p_dd,
                        edge_min_wdc=edge_min, edge_min_dd=edge_min, ev_min=ev_min,
                    )
                    if r["dev_bets"] >= 80 and np.isfinite(r["dev_roi"]) and r["dev_roi"] > 0:
                        r["rule"] = f"pDD>={p_dd:.2f}|pW>={p_wdc:.2f}|Edge>={edge_min:+.2f}|EV>={ev_min:+.2f}"
                        rows_b.append(r)
    dfb = pd.DataFrame(rows_b)
    if len(dfb):
        print("-- Top 12 by Dev Hit Rate (bets>=80, ROI>0) --")
        print(dfb.sort_values(["dev_hit", "dev_roi"], ascending=False).head(12)[
            ["rule", "dev_bets", "dev_bpw", "dev_hit", "dev_odds", "dev_pnl", "dev_roi", "dev_dd", "dd_share", "oos_bets", "oos_hit", "oos_pnl"]
        ].to_string(index=False))
        dfb_hi = dfb[dfb["dev_bets"] >= 180]
        if len(dfb_hi):
            print("\n-- Top 12 by Dev Hit Rate (bets>=180 扩量档, ROI>0) --")
            print(dfb_hi.sort_values(["dev_hit", "dev_roi"], ascending=False).head(12)[
                ["rule", "dev_bets", "dev_bpw", "dev_hit", "dev_odds", "dev_pnl", "dev_roi", "dev_dd", "dd_share", "oos_bets", "oos_hit", "oos_pnl"]
            ].to_string(index=False))


if __name__ == "__main__":
    main()
