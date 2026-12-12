"""测试临盘 (kickoff - 15m) 1X2 真盘对胜负双平池【双盘确认 / 临盘风控】的效果（14列模板）。"""

from __future__ import annotations

import json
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

from core.common import open_readonly_db
import run_jc_v33_big5 as base
import run_jc_v33_ablation as abl
import run_jc_v33_ww_explore as exp
import scan_unified_pool as sup
import eval_ww_and_template14 as t14


def extract_closing_1x2(match_ids: np.ndarray, kickoff_utc: pd.Series) -> pd.DataFrame:
    """只读提取开赛前 15 分钟 (临盘) 真实 Pinnacle 与 Bet365 1X2 赔率。"""
    fids = [int(x) for x in np.unique(match_ids)]
    ko_ts = pd.to_datetime(kickoff_utc, utc=True) - pd.Timedelta(minutes=15)
    limit_map = {int(fid): ts.strftime("%Y-%m-%dT%H:%M:%S") for fid, ts in zip(match_ids, ko_ts)}
    out = {
        fid: {
            "pin_cls_h": np.nan, "pin_cls_d": np.nan, "pin_cls_a": np.nan,
            "b36_cls_h": np.nan, "b36_cls_d": np.nan, "b36_cls_a": np.nan,
        }
        for fid in fids
    }
    with open_readonly_db(base.MAIN_DB_PATH) as conn:
        for i in range(0, len(fids), 800):
            chunk = fids[i : i + 800]
            ph = ",".join("?" * len(chunk))
            sql = (
                f"SELECT fixture_id, lower(bookmaker), ticks_json FROM fixture_odds_history "
                f"WHERE market='1x2' AND lower(bookmaker) IN ('pinnacle','bet365') AND fixture_id IN ({ph})"
            )
            for fid, bm, raw in conn.execute(sql, chunk).fetchall():
                if not raw:
                    continue
                lim_s = limit_map.get(int(fid))
                if lim_s is None:
                    continue
                ticks = json.loads(raw)
                best = None
                best_s = ""
                for tk in ticks:
                    if tk.get("minute") is not None:
                        continue
                    rec_str = tk.get("recorded_at")
                    if not rec_str:
                        continue
                    cur_s = rec_str[:19] if (rec_str.endswith("+00:00") or rec_str.endswith("Z")) else pd.Timestamp(rec_str).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S")
                    if cur_s <= lim_s and cur_s >= best_s:
                        h, d, a = tk.get("home"), tk.get("draw"), tk.get("away")
                        if h and d and a and h > 1.0 and d > 1.0 and a > 1.0:
                            best = (float(h), float(d), float(a))
                            best_s = cur_s
                if best is not None:
                    pfx = "pin" if bm == "pinnacle" else "b36"
                    rec = out[int(fid)]
                    rec[f"{pfx}_cls_h"], rec[f"{pfx}_cls_d"], rec[f"{pfx}_cls_a"] = best
    return pd.DataFrame([{"match_id": np.int64(fid), **vals} for fid, vals in out.items()])


def main() -> None:
    df, _ = exp.load_or_build_explore_base()
    oof = pd.read_parquet(exp.OOF_OUT_PATH)
    ww_eval = df.merge(oof, on="match_id", how="inner")
    ww_r5 = abl.apply_round_guard(ww_eval, 5).reset_index(drop=True)

    cls_df = extract_closing_1x2(ww_r5["match_id"].to_numpy(), ww_r5["kickoff_utc"])
    ww_r5 = ww_r5.merge(cls_df, on="match_id", how="left")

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
    ah_abs = cand["ah_abs"]
    c_odds, c_prob, c_won = cand["c_odds"], cand["c_prob"], cand["c_won"]
    ev_mat = c_prob * c_odds - 1.0

    # 临盘 1X2 隐含概率与赔率（优先 Pinnacle 临盘，其次 Bet365 临盘）
    pin_c = ww_r5[["pin_cls_h", "pin_cls_d", "pin_cls_a"]].to_numpy(dtype=float)
    b36_c = ww_r5[["b36_cls_h", "b36_cls_d", "b36_cls_a"]].to_numpy(dtype=float)
    pin_ok = np.isfinite(pin_c).all(axis=1) & (pin_c > 1.0).all(axis=1)
    cls_1x2 = np.where(pin_ok[:, None], np.maximum(pin_c, np.where(np.isfinite(b36_c), b36_c, 0.0)), b36_c)
    p_pin_c = base.mm.devig(pin_c, power=True)
    p_b36_c = base.mm.devig(b36_c, power=True)
    p_cls_1x2 = np.where(np.isfinite(p_pin_c), p_pin_c, p_b36_c)

    # 19:00 1X2 市场隐含概率
    pin_19 = ww_r5[["pin_1900_h", "pin_1900_d", "pin_1900_a"]].to_numpy(dtype=float)
    b36_19 = ww_r5[["b365_1900_h", "b365_1900_d", "b365_1900_a"]].to_numpy(dtype=float)
    p_19_1x2 = np.where(np.isfinite(base.mm.devig(pin_19, power=True)), base.mm.devig(pin_19, power=True), base.mm.devig(b36_19, power=True))

    # 临盘胜负赔率 (cols 0..3) 与平赔 (d)
    oh_c, od_c, oa_c = cls_1x2[:, 0], cls_1x2[:, 1], cls_1x2[:, 2]
    # 临盘方向隐含概率变化（针对胜负: 主/客胜概率变化; 针对双平: 平局概率变化）
    dp_cls_h = p_cls_1x2[:, 0] - p_19_1x2[:, 0]
    dp_cls_a = p_cls_1x2[:, 2] - p_19_1x2[:, 2]
    dp_cls_d = p_cls_1x2[:, 1] - p_19_1x2[:, 1]

    for label, p_dd, p_wdc, ev_min in (
        ("主力扩量池 (p双>=0.58,p胜>=0.66,EV>=-0.04)", 0.58, 0.66, -0.04),
        ("VIP 精选档 (p双>=0.59,p胜>=0.69,EV>=-0.04)", 0.59, 0.69, -0.04),
    ):
        print(f"\n=== {label} ===")
        ok = np.zeros_like(c_odds, dtype=bool)
        for j in range(4):
            ok[:, j] = (ah_abs >= 1.0 - 1e-6) & np.isfinite(c_odds[:, j]) & (c_odds[:, j] >= 1.35) & (c_odds[:, j] <= 1.95) & (c_prob[:, j] >= p_wdc) & (ev_mat[:, j] >= ev_min) & (ev_mat[:, j] > cand["ev_ah_best"])
        for j, allow in ((4, cand["allow_dd_h"]), (5, cand["allow_dd_a"])):
            ok[:, j] = (ah_abs <= 1.25 + 1e-6) & allow & np.isfinite(c_odds[:, j]) & (c_odds[:, j] >= 1.45) & (c_odds[:, j] <= 2.20) & (c_prob[:, j] >= p_dd) & (ev_mat[:, j] >= ev_min)

        masked = np.where(ok, ev_mat, -999.0)
        best_k = np.argmax(masked, axis=1)
        idx = np.arange(len(ah_abs))
        sel_19 = masked[idx, best_k] > -900.0
        osel_19 = c_odds[idx, best_k]
        won = c_won[idx, best_k]
        pnl_19 = np.where(won, osel_19 - 1.0, -1.0)

        # 临盘对应方向赔率替换（胜负直接用临盘实盘赔率，双平按临盘平赔比例近似）
        cls_win_odds = np.column_stack([oh_c, oa_c, 1/(1/oh_c+1/od_c), 1/(1/oa_c+1/od_c)])
        o_cls_sel = osel_19.copy()
        is_wdc = best_k < 4
        valid_cls = np.isfinite(cls_win_odds[idx, np.minimum(best_k, 3)])
        o_cls_sel[is_wdc & valid_cls] = cls_win_odds[idx[is_wdc & valid_cls], best_k[is_wdc & valid_cls]]
        # 双平临盘近似：平赔按临盘平赔/19:00平赔缩放
        od_19 = np.where(np.isfinite(pin_19[:, 1]) & (pin_19[:, 1] > 1.0), np.maximum(b36_19[:, 1], pin_19[:, 1]), b36_19[:, 1])
        dd_scale = np.where(np.isfinite(od_c) & (od_c > 1.0), od_c / od_19, 1.0)
        o_cls_sel[~is_wdc] = osel_19[~is_wdc] * np.clip(dd_scale[~is_wdc], 0.85, 1.15)
        pnl_cls = np.where(won, o_cls_sel - 1.0, -1.0)

        # 临盘顺向过滤条件：
        # 1) 临盘不逆向大跳水（胜负方隐含胜率不暴跌超过2%，双平平局隐含概率不暴跌超过1.5%）
        dp_dir = np.where(best_k == 0, dp_cls_h, np.where(best_k == 1, dp_cls_a, dp_cls_d))
        not_drop = (~np.isfinite(dp_dir)) | (dp_dir >= -0.02)
        # 2) 临盘顺向微升/稳住（市场资金站同边或不动: dp_dir >= -0.005）
        steady_or_up = (~np.isfinite(dp_dir)) | (dp_dir >= -0.005)
        # 3) 临盘纯水位不跌破底线 (胜负临盘 >= 1.33)
        odds_hold = (~is_wdc) | (~np.isfinite(o_cls_sel)) | (o_cls_sel >= 1.33)

        for tag, mask_f, p_vec, o_vec in (
            ("纯19:00早盘(基准)", sel_19, pnl_19, osel_19),
            ("19:00出单+临盘成交价", sel_19, pnl_cls, o_cls_sel),
            ("双盘确认(临盘未逆向跳水>-2% & 水位>=1.33)", sel_19 & not_drop & odds_hold, pnl_cls, o_cls_sel),
            ("双盘强确认(临盘资金稳/站同边>=-0.5%)", sel_19 & steady_or_up & odds_hold, pnl_cls, o_cls_sel),
        ):
            r = t14.summarize_14col(mask_f, p_vec, won, o_vec, sales_date, dev_mask, oos_mask, weeks_dev)
            print(f"V2_ens | R5+ | {tag} | {r['dev_bets']} | {r['dev_bpw']:.2f} | {r['dev_hit']*100:.1f}% | {r['dev_odds']:.2f} | {r['dev_pnl']:+.2f} | {r['dev_dd']:.2f} | {r['dev_roi']*100:+.2f}% | {r['dev_lsb']} | {r['dev_lsd']} | {r['oos_bets']} | {r['oos_pnl']:+.2f}")


if __name__ == "__main__":
    main()
