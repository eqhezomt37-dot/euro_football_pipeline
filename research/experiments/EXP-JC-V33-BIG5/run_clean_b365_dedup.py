"""纯 Bet365 单庄执行赔率 + 真实 V3.3 早盘主线去重 + 零偷看 Dev 选档 & 26/27 盲测验证。"""

from __future__ import annotations

import json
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
import run_c0_c1_experiment as c1exp
from model.core.pools import filter_pool
from model.core.raw_oof_store import RawOOFStore
from model.core.strategy_plugins import StrategyPlugins


def load_v33_early_main_picks() -> tuple[set[int], set[int]]:
    """加载现役 V3.3 C1 双 seed 36 窗早盘主推真实 match_id 集合（全盘口 & 仅亚盘）。"""
    prob_lab = c1exp._load_prob_lab()
    active = json.loads(c1exp.ACTIVE_JSON.read_text(encoding="utf-8-sig"))
    prod_plugins = StrategyPlugins.from_active(active)

    early_base = RawOOFStore(c1exp.EARLY_RAW)
    exp_store = RawOOFStore(c1exp.EXP_RAW_DIR)
    early_wids = early_base.list_windows("B0_early")

    eds_meta = pd.read_parquet(
        c1exp.EARLY_DS,
        columns=[*c1exp.KEY, "team_played_min", "league", "is_half", "label_available_at"],
        use_threads=False,
    )
    eds_meta["match_id"] = pd.to_numeric(eds_meta["match_id"], errors="raise").astype(np.int64)
    eds_meta = eds_meta.drop_duplicates(list(c1exp.KEY))

    raw_early = c1exp._replay_2seed_merged(
        exp_store, "C1_early_s42", "C1_early_s2024", eds_meta, window_ids=early_wids
    )
    ep = filter_pool(raw_early, "excl_corner_hcap")
    ep = ep.loc[pd.to_numeric(ep["round_no"], errors="coerce").ge(prod_plugins.min_season_round or 1)]
    if prod_plugins.watchlist_only_markets and "market" in ep.columns:
        ep = ep.loc[~ep["market"].isin(prod_plugins.watchlist_only_markets)]
    epk = prob_lab._choose_simple(ep, prod_plugins.score_threshold, min_hk=prod_plugins.min_hk)

    all_mids = set(int(x) for x in epk["match_id"].to_numpy(dtype=np.int64))
    ah_mask = epk["market_key"].astype(str).str.contains("asian_handicap|hcap", case=False, regex=True)
    ah_mids = set(int(x) for x in epk.loc[ah_mask, "match_id"].to_numpy(dtype=np.int64))
    print(f"[V3.3 早盘主推加载] 总推单={len(epk)} 场, 唯一 match_id={len(all_mids)}, 其中亚盘={len(ah_mids)}", flush=True)
    return all_mids, ah_mids


def build_b365_candidates(frame: pd.DataFrame, model_col: str) -> dict[str, np.ndarray]:
    """严格纯 Bet365 19:00 单庄执行赔率（绝不跨庄取高）。"""
    p7 = np.stack(frame[model_col].to_numpy())
    gd = frame["gd"].to_numpy(dtype=int)
    ah_line = frame["line"].to_numpy(dtype=float)
    ah_abs = np.abs(ah_line)

    # 纯 Bet365 19:00 1X2 执行赔率
    b36 = frame[["b365_1900_h", "b365_1900_d", "b365_1900_a"]].to_numpy(dtype=float)
    oh, od, oa = b36[:, 0], b36[:, 1], b36[:, 2]
    o_1x = 1.0 / (1.0 / oh + 1.0 / od)
    o_x2 = 1.0 / (1.0 / oa + 1.0 / od)

    # 纯市场 AH+GL 泊松 + Bet365 自身 1X2 返还率减 2.5% 保守档估算双平
    lh_mkt, la_mkt = exp.solve_ah_gl_lambdas(frame)
    p7_mkt = exp.lambdas_to_7probs(lh_mkt, la_mkt, rho=0.0)
    r_b36 = 1.0 / np.sum(1.0 / b36, axis=1)
    r_eh_cons = np.clip(r_b36 - 0.025, 0.89, 0.945)

    p_mkt_d0 = p7_mkt[:, 3]
    p_mkt_h1 = np.clip(p7_mkt[:, 4], 0.05, 0.45)
    p_mkt_a1 = np.clip(p7_mkt[:, 2], 0.05, 0.45)

    o_eh_h1 = r_eh_cons / p_mkt_h1
    o_eh_a1 = r_eh_cons / p_mkt_a1
    o_dd_h = 1.0 / (1.0 / od + 1.0 / o_eh_h1)
    o_dd_a = 1.0 / (1.0 / od + 1.0 / o_eh_a1)

    ph = p7[:, 4:].sum(axis=1)
    pd_ = p7[:, 3]
    pa = p7[:, :3].sum(axis=1)
    p_1x = ph + pd_
    p_x2 = pa + pd_
    p_dd_h = pd_ + p7[:, 4]
    p_dd_a = pd_ + p7[:, 2]

    is_ah0 = np.abs(ah_line) < 1e-6
    allow_dd_h = (ah_line < -1e-6) | is_ah0
    allow_dd_a = (ah_line > 1e-6) | is_ah0

    return {
        "match_id": frame["match_id"].to_numpy(dtype=np.int64),
        "ah_line": ah_line,
        "ah_abs": ah_abs,
        "c_odds": np.column_stack([oh, oa, o_1x, o_x2, o_dd_h, o_dd_a]),
        "c_prob": np.column_stack([ph, pa, p_1x, p_x2, p_dd_h, p_dd_a]),
        "c_won": np.column_stack([
            gd > 0, gd < 0, gd >= 0, gd <= 0,
            (gd == 0) | (gd == 1), (gd == 0) | (gd == -1),
        ]),
        "allow_dd_h": allow_dd_h,
        "allow_dd_a": allow_dd_a,
        "r_b36": r_b36,
        "r_eh_cons": r_eh_cons,
    }


def eval_clean(
    cand: dict[str, np.ndarray],
    dev_mask: np.ndarray,
    oos_mask: np.ndarray,
    sales_date: np.ndarray,
    weeks_dev: int,
    *,
    p_dd: float,
    p_wdc: float,
    ev_min: float,
    o_wdc: float = 1.35,
    o_dd: float = 1.45,
    exclude_wdc_mids: set[int] | None = None,
    exclude_all_mids: set[int] | None = None,
) -> dict:
    ah_abs = cand["ah_abs"]
    mids = cand["match_id"]
    c_odds, c_prob, c_won = cand["c_odds"], cand["c_prob"], cand["c_won"]
    ev_mat = c_prob * c_odds - 1.0
    ok = np.zeros_like(c_odds, dtype=bool)

    wdc_blk = np.array([int(m) in exclude_wdc_mids for m in mids], dtype=bool) if exclude_wdc_mids else np.zeros(len(mids), dtype=bool)
    all_blk = np.array([int(m) in exclude_all_mids for m in mids], dtype=bool) if exclude_all_mids else np.zeros(len(mids), dtype=bool)

    for j in range(4):
        ok[:, j] = (
            (~wdc_blk) & (~all_blk)
            & (ah_abs >= 1.0 - 1e-6)
            & np.isfinite(c_odds[:, j])
            & (c_odds[:, j] >= o_wdc) & (c_odds[:, j] <= 1.95)
            & (c_prob[:, j] >= p_wdc)
            & (ev_mat[:, j] >= ev_min)
        )
    for j, allow in ((4, cand["allow_dd_h"]), (5, cand["allow_dd_a"])):
        ok[:, j] = (
            (~all_blk)
            & (ah_abs <= 1.25 + 1e-6)
            & allow
            & np.isfinite(c_odds[:, j])
            & (c_odds[:, j] >= o_dd) & (c_odds[:, j] <= 2.20)
            & (c_prob[:, j] >= p_dd)
            & (ev_mat[:, j] >= ev_min)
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
    return res


def main() -> None:
    v33_all_mids, v33_ah_mids = load_v33_early_main_picks()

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

    cand = build_b365_candidates(ww_r5, "V2_ens_l2_120")
    print(f"[Bet365 单庄返还率] 1X2 均值={np.nanmean(cand['r_b36'])*100:.2f}%, 欧让保守档均值={np.nanmean(cand['r_eh_cons'])*100:.2f}%")

    # 1. 先查真实撞车率（以基准档 p双>=0.58, p胜>=0.66, EV>=0.00 为例）
    r_raw = eval_clean(cand, dev_mask, oos_mask, sales_date, weeks_dev, p_dd=0.58, p_wdc=0.66, ev_min=0.00)
    sel_d = r_raw["sel_mask"] & dev_mask
    mids_d = cand["match_id"][sel_d]
    is_w_d = r_raw["best_k"][sel_d] < 4
    hit_all = sum(int(m) in v33_all_mids for m in mids_d)
    hit_w_all = sum(int(m) in v33_all_mids for m in mids_d[is_w_d])
    hit_w_ah = sum(int(m) in v33_ah_mids for m in mids_d[is_w_d])
    print(f"\n=== 一、真实 V3.3 早盘主推撞车审计 (Dev {len(mids_d)} 单: 双平{r_raw['dd_cnt']}/胜负{r_raw['wdc_cnt']}) ===")
    print(f"  全池与 V3.3 任意主推同场: {hit_all}/{len(mids_d)} ({hit_all/max(len(mids_d),1)*100:.1f}%)")
    print(f"  其中胜负单与 V3.3 任意主推同场: {hit_w_all}/{r_raw['wdc_cnt']} ({hit_w_all/max(r_raw['wdc_cnt'],1)*100:.1f}%)")
    print(f"  其中胜负单与 V3.3 亚盘主推同场: {hit_w_ah}/{r_raw['wdc_cnt']} ({hit_w_ah/max(r_raw['wdc_cnt'],1)*100:.1f}%)")

    # 2. 对比三种去重口径（均纯 Bet365 单庄，p双>=0.58, p胜>=0.66, EV>=0.00）
    print("\n=== 二、纯 Bet365 单庄 × 三种去重口径对比（14列模板）===")
    for tag, ex_w, ex_a in (
        ("不剔除V3.3(对照)", None, None),
        ("剔除V3.3亚盘同场胜负", v33_ah_mids, None),
        ("剔除V3.3全部主推同场胜负(推荐)", v33_all_mids, None),
        ("全池(含双平)完全错开V3.3主推", None, v33_all_mids),
    ):
        r = eval_clean(cand, dev_mask, oos_mask, sales_date, weeks_dev, p_dd=0.58, p_wdc=0.66, ev_min=0.00, exclude_wdc_mids=ex_w, exclude_all_mids=ex_a)
        print(f"V2_ens(B365) | R5+ | {tag} ({r['dd_cnt']}/{r['wdc_cnt']}) | {r['dev_bets']} | {r['dev_bpw']:.2f} | {r['dev_hit']*100:.1f}% | {r['dev_odds']:.2f} | {r['dev_pnl']:+.2f} | {r['dev_dd']:.2f} | {r['dev_roi']*100:+.2f}% | {r['dev_lsb']} | {r['dev_lsd']} | {r['oos_bets']} | {r['oos_pnl']:+.2f}")

    # 3. 严格只用 Dev 选档（剔除 V3.3 全部主推同场胜负 + 纯 Bet365 单庄，扫平滑网格）
    print("\n=== 三、纯 Bet365 + 真V3.3去重：平滑网格扫描（只按 Dev 选档，右侧 26/27 为纯盲测）===")
    for p_dd, p_wdc, ev_min, o_wdc in (
        (0.58, 0.66, 0.00, 1.35),
        (0.58, 0.65, 0.00, 1.35),
        (0.58, 0.68, 0.00, 1.35),
        (0.58, 0.66, 0.00, 1.40),
        (0.57, 0.66, 0.00, 1.35),
        (0.59, 0.68, 0.00, 1.35),
        (0.58, 0.66, -0.01, 1.35),
        (0.58, 0.66, -0.02, 1.35),
        (0.58, 0.66, -0.03, 1.35),
        (0.58, 0.66, -0.04, 1.35),
    ):
        r = eval_clean(cand, dev_mask, oos_mask, sales_date, weeks_dev, p_dd=p_dd, p_wdc=p_wdc, ev_min=ev_min, o_wdc=o_wdc, exclude_wdc_mids=v33_all_mids)
        # 仅看 Dev 三季明细
        s_str = []
        for s in (*base.DEV_SEASONS, base.REF_SEASON):
            sr = eval_clean(cand, s_masks[s], oos_mask, sales_date, 1, p_dd=p_dd, p_wdc=p_wdc, ev_min=ev_min, o_wdc=o_wdc, exclude_wdc_mids=v33_all_mids)
            s_str.append(f"{s}:{sr['dev_bets']}注/{sr['dev_pnl']:+.2f}")
        print(
            f"V2_ens(B365) | R5+ | p双>={p_dd:.2f},p胜>={p_wdc:.2f},EV>={ev_min:+.2f},O>={o_wdc:.2f} ({r['dd_cnt']}/{r['wdc_cnt']}) | "
            f"{r['dev_bets']} | {r['dev_bpw']:.2f} | {r['dev_hit']*100:.1f}% | {r['dev_odds']:.2f} | "
            f"{r['dev_pnl']:+.2f} | {r['dev_dd']:.2f} | {r['dev_roi']*100:+.2f}% | "
            f"{r['dev_lsb']} | {r['dev_lsd']} | {r['oos_bets']} | {r['oos_pnl']:+.2f} || {' | '.join(s_str)}"
        )


if __name__ == "__main__":
    main()
