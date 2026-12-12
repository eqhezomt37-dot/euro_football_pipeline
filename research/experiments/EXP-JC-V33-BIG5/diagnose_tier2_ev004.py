"""深度拆解 Tier 2 (纯Bet365 + 真V3.3去重, p双>=0.58, p胜>=0.66, EV>=-0.04) 分赛季/盘口/EV区间/回撤明细。"""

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
import run_clean_b365_dedup as clean


def calc_dd_detail(df_sub: pd.DataFrame) -> tuple[float, str, str, int, int, float, float]:
    """返回 (最大日回撤, 峰值日, 谷底日, 期间注数, 期间命中数, 期间胜负PnL, 期间双平PnL)。"""
    if len(df_sub) == 0:
        return 0.0, "-", "-", 0, 0, 0.0, 0.0
    daily = df_sub.groupby("sales_date", sort=True)["pnl"].sum()
    cum = daily.cumsum()
    peak = cum.cummax()
    dd = peak - cum
    if dd.max() <= 0:
        return 0.0, "-", "-", 0, 0, 0.0, 0.0
    trough_date = str(dd.idxmax())
    max_dd = float(dd.loc[trough_date])
    prior = cum.loc[:trough_date]
    peak_val = float(peak.loc[trough_date])
    peak_dates = prior[prior >= peak_val - 1e-9].index
    peak_date = str(peak_dates[-1]) if len(peak_dates) > 0 else str(prior.index[0])
    # 回撤区间: (peak_date, trough_date]
    if peak_val <= 1e-9 and peak_date == trough_date:
        win_df = df_sub[df_sub["sales_date"] <= trough_date]
    else:
        win_df = df_sub[(df_sub["sales_date"] > peak_date) & (df_sub["sales_date"] <= trough_date)]
    w_pnl = float(win_df.loc[~win_df["is_dd"], "pnl"].sum())
    d_pnl = float(win_df.loc[win_df["is_dd"], "pnl"].sum())
    return max_dd, peak_date, trough_date, len(win_df), int(win_df["won"].sum()), w_pnl, d_pnl


def calc_streaks(df_sub: pd.DataFrame) -> tuple[int, int]:
    if len(df_sub) == 0:
        return 0, 0
    lsb = cur = 0
    for w in df_sub["won"].to_numpy():
        if not w:
            cur += 1
            lsb = max(lsb, cur)
        else:
            cur = 0
    daily = df_sub.groupby("sales_date", sort=True)["pnl"].sum()
    lsd = cur = 0
    for v in daily.to_numpy():
        if v < -1e-9:
            cur += 1
            lsd = max(lsd, cur)
        else:
            cur = 0
    return lsb, lsd


def summarize_row(tag: str, sub: pd.DataFrame) -> str:
    n = len(sub)
    if n == 0:
        return f"{tag} | 0 | - | - | +0.00 | +0.00% | 0.00 | 0 | 0"
    hit = sub["won"].mean() * 100
    odds = sub["odds"].mean()
    pnl = sub["pnl"].sum()
    roi = pnl / n * 100
    dd, _, _, _, _, _, _ = calc_dd_detail(sub)
    lsb, lsd = calc_streaks(sub)
    return f"{tag} | {n} | {hit:.1f}% | {odds:.2f} | {pnl:+.2f} | {roi:+.2f}% | {dd:.2f} | {lsb} | {lsd}"


def main() -> None:
    v33_all_mids, _ = clean.load_v33_early_main_picks()
    df, _ = exp.load_or_build_explore_base()
    oof = pd.read_parquet(exp.OOF_OUT_PATH)
    ww_eval = df.merge(oof, on="match_id", how="inner")
    ww_r5 = abl.apply_round_guard(ww_eval, 5).reset_index(drop=True)

    bjt = pd.to_datetime(ww_r5["kickoff_utc"], utc=True) + pd.Timedelta(hours=8)
    sales_date = (bjt - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d").to_numpy()
    seasons = ww_r5["season_short"].to_numpy()
    dev_mask = np.isin(seasons, base.DEV_SEASONS)
    oos_mask = seasons == base.REF_SEASON

    cand = clean.build_b365_candidates(ww_r5, "V2_ens_l2_120")
    res = clean.eval_clean(
        cand, dev_mask, oos_mask, sales_date, 113,
        p_dd=0.58, p_wdc=0.66, ev_min=-0.04, o_wdc=1.35, o_dd=1.45,
        exclude_wdc_mids=v33_all_mids,
    )

    sel = res["sel_mask"]
    bk = res["best_k"]
    idx = np.where(sel)[0]
    k_sel = bk[idx]
    odds_sel = cand["c_odds"][idx, k_sel]
    prob_sel = cand["c_prob"][idx, k_sel]
    won_sel = cand["c_won"][idx, k_sel]
    ev_sel = prob_sel * odds_sel - 1.0
    pnl_sel = np.where(won_sel, odds_sel - 1.0, -1.0)
    is_dd = k_sel >= 4

    bets = pd.DataFrame({
        "match_id": cand["match_id"][idx],
        "season": seasons[idx],
        "sales_date": sales_date[idx],
        "league": ww_r5["league"].to_numpy()[idx] if "league" in ww_r5.columns else "?",
        "is_dd": is_dd,
        "kind": np.where(is_dd, "双平", "胜负"),
        "odds": odds_sel,
        "prob": prob_sel,
        "ev": ev_sel,
        "won": won_sel,
        "pnl": pnl_sel,
    }).sort_values(["sales_date", "match_id"]).reset_index(drop=True)

    dev_b = bets[bets["season"].isin(base.DEV_SEASONS)].copy()
    oos_b = bets[bets["season"] == base.REF_SEASON].copy()

    print("\n=== 一、Tier 2 (EV>=-0.04) 分赛季总览 ===")
    print("分组 | 注数 | 胜率 | 均赔 | PnL | ROI | 日回撤 | 连黑单 | 连亏日")
    for s in (*base.DEV_SEASONS, "Dev汇总", base.REF_SEASON):
        sub = dev_b if s == "Dev汇总" else bets[bets["season"] == s]
        print(summarize_row(s, sub))

    print("\n=== 二、拆开「胜负单」vs「双平单」分赛季对比 ===")
    print("分组 | 注数 | 胜率 | 均赔 | PnL | ROI | 日回撤 | 连黑单 | 连亏日")
    for kind in ("胜负", "双平"):
        for s in (*base.DEV_SEASONS, "Dev汇总", base.REF_SEASON):
            sub = dev_b[dev_b["kind"] == kind] if s == "Dev汇总" else bets[(bets["season"] == s) & (bets["kind"] == kind)]
            print(summarize_row(f"{kind}-{s}", sub))

    print("\n=== 三、Dev 按 EV 区间切片（全池 & 胜负/双平）===")
    print("分组 | 注数 | 胜率 | 均赔 | PnL | ROI | 日回撤 | 连黑单 | 连亏日")
    for lo, hi, lbl in ((-0.041, -0.02, "EV[-0.04,-0.02)"), (-0.02, 0.0, "EV[-0.02,0.00)"), (0.0, 9.9, "EV[>=0.00]")):
        m = (dev_b["ev"] >= lo) & (dev_b["ev"] < hi)
        print(summarize_row(f"全池 {lbl}", dev_b[m]))
        print(summarize_row(f"  胜负 {lbl}", dev_b[m & (~dev_b["is_dd"])]))
        print(summarize_row(f"  双平 {lbl}", dev_b[m & (dev_b["is_dd"])]))

    print("\n=== 四、Dev 最大日回撤 (14.73) 精确解剖 ===")
    dd_val, p_dt, t_dt, cnt, w_cnt, wp, dp = calc_dd_detail(dev_b)
    print(f"最大日回撤={dd_val:.2f} | 峰值日={p_dt} -> 谷底日={t_dt} | 期间共 {cnt} 单, 命中 {w_cnt} 单 ({w_cnt/max(cnt,1)*100:.1f}%) | 胜负PnL={wp:+.2f}, 双平PnL={dp:+.2f}")
    for s in base.DEV_SEASONS:
        dv, pdt, tdt, c2, wc2, wp2, dp2 = calc_dd_detail(dev_b[dev_b["season"] == s])
        print(f"  {s} 季内最大日回撤={dv:.2f} ({pdt} -> {tdt}, {c2}单命中{wc2}, 胜负{wp2:+.2f}/双平{dp2:+.2f})")

    print("\n=== 五、在 Tier 2 (385单) 内部找「胜率 > 主推(70.1%) 且低回撤」的干净 VIP 子集（只按 Dev 看，右侧 26/27 盲测）===")
    print("规则 | Dev注数 | 胜率 | 均赔 | PnL | ROI | 日回撤 | 23/24 | 24/25 | 25/26 || 26/27注数/胜率/PnL")
    vip_specs = [
        ("高胜概率(p双>=0.60或p胜>=0.72), EV>=-0.04", lambda d: ((d["is_dd"] & (d["prob"] >= 0.60)) | ((~d["is_dd"]) & (d["prob"] >= 0.72)))),
        ("高胜概率(p双>=0.60或p胜>=0.74), EV>=-0.04", lambda d: ((d["is_dd"] & (d["prob"] >= 0.60)) | ((~d["is_dd"]) & (d["prob"] >= 0.74)))),
        ("纯高胜胜负(p胜>=0.72, EV>=-0.04) + 正EV双平(p双>=0.58, EV>=0)", lambda d: ((d["is_dd"] & (d["prob"] >= 0.58) & (d["ev"] >= 0.0)) | ((~d["is_dd"]) & (d["prob"] >= 0.72)))),
        ("纯高胜胜负(p胜>=0.74, EV>=-0.04) + 正EV双平(p双>=0.58, EV>=0)", lambda d: ((d["is_dd"] & (d["prob"] >= 0.58) & (d["ev"] >= 0.0)) | ((~d["is_dd"]) & (d["prob"] >= 0.74)))),
        ("正EV高置信(p双>=0.59, p胜>=0.68, EV>=0)", lambda d: (d["ev"] >= 0.0) & ((d["is_dd"] & (d["prob"] >= 0.59)) | ((~d["is_dd"]) & (d["prob"] >= 0.68)))),
        ("严控EV>=-0.02 + 高胜(p双>=0.59或p胜>=0.72)", lambda d: (d["ev"] >= -0.02) & ((d["is_dd"] & (d["prob"] >= 0.59)) | ((~d["is_dd"]) & (d["prob"] >= 0.72)))),
    ]
    for name, fn in vip_specs:
        vd = dev_b[fn(dev_b)]
        vo = oos_b[fn(oos_b)]
        dd_v, *_ = calc_dd_detail(vd)
        s_pnls = [f"{vd[vd['season']==s]['pnl'].sum():+.2f}" for s in base.DEV_SEASONS]
        o_hit = f"{vo['won'].mean()*100:.1f}%" if len(vo) > 0 else "-"
        print(
            f"{name} | {len(vd)} | {vd['won'].mean()*100:.1f}% | {vd['odds'].mean():.2f} | "
            f"{vd['pnl'].sum():+.2f} | {vd['pnl'].sum()/max(len(vd),1)*100:+.2f}% | {dd_v:.2f} | "
            f"{' | '.join(s_pnls)} || {len(vo)}注/{o_hit}/{vo['pnl'].sum():+.2f}"
        )


if __name__ == "__main__":
    main()
