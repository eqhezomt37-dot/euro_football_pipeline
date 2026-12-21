"""M3.10 三副线（WW / JC 2x1 / ZC RJ9 & SFC14）真实票规与官方浮动奖金对照运行器。

严格只读：
- research/experiments/EXP-JC-v32-FULL-ECO/input/jc.parquet
- research/experiments/EXP-JC-v32-FULL-ECO/input/zc.parquet
- data/jingcai_lottery.sqlite3 (mode=ro, zc_issues 官方真实浮动开奖奖金)
严守：2026-27 仅只读压测、严禁消费未来滚存、金额统一整数分/元精准结算。
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v4.legacy.m3_05_expanded_and_history_runner import _dump, _set_env
from v4.legacy.m3_b1_addons_runner import JC_PARQUET, ZC_PARQUET, _build_match_features, _norm_season
from v4.legacy.m3_b1_pipeline import guard_fit_seasons
from v4.legacy.m3_protocol import DEV_SEASONS, STRESS_SEASON

LOTTERY_DB = ROOT / "data/jingcai_lottery.sqlite3"
OUT_PATH = ROOT / "output/v4/m3_10_real_tickets/m3_10_real_tickets_summary.json"
SEEDS = (37, 101)
JC_STAKE_YUAN = 1000.0


def _fit_3cls(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, *, arm: str, seed: int) -> np.ndarray:
    """三副线严格因果 3 分类概率预测（0=主胜, 1=平, 2=客胜）。"""
    mu = x_tr.mean(axis=0)
    sd = np.where(x_tr.std(axis=0) > 1e-8, x_tr.std(axis=0), 1.0)
    z_tr, z_te = (x_tr - mu) / sd, (x_te - mu) / sd

    def _lr(c_val: float) -> np.ndarray:
        clf = LogisticRegression(C=c_val, solver="lbfgs", max_iter=500, random_state=seed)
        clf.fit(z_tr, y_tr)
        p = clf.predict_proba(z_te)
        out = np.zeros((len(x_te), 3), dtype=np.float64)
        for i, c in enumerate(clf.classes_):
            out[:, int(c)] = p[:, i]
        return out

    if arm == "B1_LOGIT_C05":
        return _lr(0.5)
    if arm == "A1_LOGIT_C01":
        return _lr(0.1)
    if arm == "A4_BLEND_LIN_LGBM":
        p_lin = _lr(0.5)
        gbm = lgb.LGBMClassifier(
            objective="multiclass", num_class=3, n_estimators=160, learning_rate=0.03,
            num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
            random_state=seed, n_jobs=1, verbosity=-1,
        )
        gbm.fit(x_tr, y_tr)
        p_gb = gbm.predict_proba(x_te)
        out_gb = np.zeros((len(x_te), 3), dtype=np.float64)
        for i, c in enumerate(gbm.classes_):
            out_gb[:, int(c)] = p_gb[:, i]
        return 0.5 * p_lin + 0.5 * out_gb
    raise ValueError(f"未知副线架构：{arm}")


def _rolling_oof(df: pl.DataFrame, x_all: np.ndarray, y3: np.ndarray, *, arm: str, seed: int) -> np.ndarray:
    yms = df["ym"].to_list()
    seasons = df["norm_season"].to_list()
    ym_arr = np.array(yms)
    season_arr = np.array(seasons)
    oof = np.full((df.height, 3), np.nan, dtype=np.float64)
    all_yms = sorted(set(yms))
    dev_yms = [ym for ym in all_yms if any(seasons[i] in DEV_SEASONS for i, m in enumerate(yms) if m == ym)]
    stress_yms = [ym for ym in all_yms if any(seasons[i] == STRESS_SEASON for i, m in enumerate(yms) if m == ym)]
    for role, target_yms in (("dev", dev_yms), ("stress", stress_yms)):
        for ym in target_yms:
            val_idx = np.flatnonzero((ym_arr == ym) & (season_arr == STRESS_SEASON if role == "stress" else np.isin(season_arr, list(DEV_SEASONS))))
            if not len(val_idx):
                continue
            tr_idx = (np.flatnonzero(np.isin(season_arr, list(DEV_SEASONS))) if role == "stress"
                      else np.flatnonzero((ym_arr < ym) & np.isin(season_arr, list(DEV_SEASONS))))
            if len(tr_idx) < 300:
                continue
            guard_fit_seasons(sorted(set(season_arr[tr_idx].tolist())), role="train")
            guard_fit_seasons(sorted(set(season_arr[val_idx].tolist())), role="stress_read" if role == "stress" else "dev_selection")
            oof[val_idx] = _fit_3cls(x_all[tr_idx], y3[tr_idx], x_all[val_idx], arm=arm, seed=seed)
    return oof


def _dd(pnl_seq: list[float]) -> float:
    if not pnl_seq:
        return 0.0
    eq = np.r_[0.0, np.cumsum(pnl_seq)]
    return float(np.max(np.maximum.accumulate(eq) - eq))


def _eval_ww(df: pl.DataFrame, oof: np.ndarray, y3: np.ndarray, role: str) -> dict[str, Any]:
    """WW 外盘早盘胜/双平真实外盘赔率结算。"""
    seasons = df["norm_season"].to_list()
    days = df["sales_day"].to_list()
    ww_h = df["ww_h"].to_numpy().astype(np.float64)
    ww_d = df["ww_d"].to_numpy().astype(np.float64)
    ww_a = df["ww_a"].to_numpy().astype(np.float64)
    allowed_s = {STRESS_SEASON} if role == "stress" else set(DEV_SEASONS)

    by_day_hits: dict[str, list[bool]] = defaultdict(list)
    by_day_pnl: dict[str, float] = defaultdict(float)
    total_hits = 0
    total_n = 0
    for i in range(df.height):
        if seasons[i] not in allowed_s or not np.isfinite(oof[i, 0]):
            continue
        ph, pd, pa = oof[i]
        pick = None
        if ph >= pa and ph >= 0.62 and ww_h[i] >= 1.35:
            pick = (bool(y3[i] == 0), float(ww_h[i]))
        elif pa > ph and pa >= 0.62 and ww_a[i] >= 1.35:
            pick = (bool(y3[i] == 2), float(ww_a[i]))
        elif pd >= 0.34 and ww_d[i] >= 2.80:
            pick = (bool(y3[i] == 1), float(ww_d[i]))
        if pick is None:
            continue
        hit, odds = pick
        total_n += 1
        total_hits += int(hit)
        by_day_hits[days[i]].append(hit)
        by_day_pnl[days[i]] += (odds - 1.0) if hit else -1.0

    active_days = len(by_day_hits)
    win_days = sum(1 for v in by_day_hits.values() if any(v))
    pnl_list = [by_day_pnl[d] for d in sorted(by_day_pnl)]
    return {
        "tickets": total_n,
        "hit_rate": round(total_hits / total_n, 5) if total_n else 0.0,
        "active_days": active_days,
        "winning_active_day_rate": round(win_days / active_days, 5) if active_days else 0.0,
        "net_units": round(float(sum(pnl_list)), 2),
        "daily_max_drawdown": round(_dd(pnl_list), 2),
    }


def _eval_jc_real_2x1(df: pl.DataFrame, oof: np.ndarray, hg: np.ndarray, ag: np.ndarray, role: str) -> dict[str, Any]:
    """JC 五大 2 串 1 真实票规（含 HAD 胜/负 + HHAD 让球胜/负 + 双平，固定 1000 元，严禁同场互串）。"""
    seasons = df["norm_season"].to_list()
    days = df["sales_day"].to_list()
    domains = df["domain"].fill_null("other").to_list()
    fids = df["fid"].to_numpy().astype(np.int64)
    had_h = df["cutoff_had_h"].cast(pl.Float64, strict=False).to_numpy()
    had_d = df["cutoff_had_d"].cast(pl.Float64, strict=False).to_numpy()
    had_a = df["cutoff_had_a"].cast(pl.Float64, strict=False).to_numpy()
    hhad_d = df["cutoff_hhad_d"].cast(pl.Float64, strict=False).to_numpy()
    gline = df["goal_line"].cast(pl.Float64, strict=False).to_numpy()
    allowed_s = {STRESS_SEASON} if role == "stress" else set(DEV_SEASONS)

    day_legs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for i in range(df.height):
        if domains[i] != "M1" or seasons[i] not in allowed_s or not np.isfinite(oof[i, 0]):
            continue
        ph, pd_p, pa = oof[i]
        diff = int(hg[i] - ag[i])
        # HAD 主胜/客胜
        if np.isfinite(had_h[i]) and had_h[i] >= 1.25:
            day_legs[days[i]].append({"fid": int(fids[i]), "opt": "had_h", "p": float(ph), "odds": float(had_h[i]), "hit": diff > 0})
        if np.isfinite(had_a[i]) and had_a[i] >= 1.25:
            day_legs[days[i]].append({"fid": int(fids[i]), "opt": "had_a", "p": float(pa), "odds": float(had_a[i]), "hit": diff < 0})
        # 真实官方双平（|goal_line| == 1，由 had_d 与 hhad_d 等额回报合成赔率 1/(1/o1 + 1/o2)）
        if np.isfinite(gline[i]) and abs(gline[i]) == 1.0 and np.isfinite(had_d[i]) and had_d[i] > 1.0 and np.isfinite(hhad_d[i]) and hhad_d[i] > 1.0:
            dd_odds = 1.0 / (1.0 / float(had_d[i]) + 1.0 / float(hhad_d[i]))
            if dd_odds >= 1.25:
                # 近似双平概率 = P(平) + 0.45 * P(强队赢)（仅作同口径排序）
                p_dd = float(pd_p + 0.45 * (ph if gline[i] == -1.0 else pa))
                hit_dd = (diff == 0) or (diff + int(gline[i]) == 0)
                day_legs[days[i]].append({"fid": int(fids[i]), "opt": "double_draw", "p": min(0.95, p_dd), "odds": dd_odds, "hit": hit_dd})

    day_pnl: dict[str, float] = defaultdict(float)
    tickets = 0
    hits = 0
    for d in sorted(day_legs):
        legs = day_legs[d]
        if len(legs) < 2:
            continue
        cands = []
        for a in range(len(legs)):
            for b in range(a + 1, len(legs)):
                la, lb = legs[a], legs[b]
                if la["fid"] == lb["fid"]:
                    continue
                tot_odds = la["odds"] * lb["odds"]
                p_hit = la["p"] * lb["p"]
                ev = p_hit * tot_odds - 1.0
                if tot_odds >= 1.80 and p_hit >= 0.35 and ev >= -0.06:
                    score = p_hit * (1.0 + max(ev, -0.10))
                    cands.append((score, la["fid"], lb["fid"], tot_odds, la["hit"] and lb["hit"]))
        cands.sort(key=lambda x: -x[0])
        used: set[int] = set()
        for _, f1, f2, tot_odds, hit in cands:
            if f1 in used or f2 in used:
                continue
            used.add(f1); used.add(f2)
            tickets += 1
            hits += int(hit)
            # 整数分精准结算（1000 元 = 100,000 分）
            gross_cents = int(round(100_000 * tot_odds)) if hit else 0
            day_pnl[d] += (gross_cents - 100_000) / 100.0

    pnl_seq = [day_pnl[d] for d in sorted(day_pnl)]
    net_yuan = float(sum(pnl_seq))
    return {
        "tickets": tickets,
        "hit_rate": round(hits / tickets, 5) if tickets else 0.0,
        "net_return_yuan": round(net_yuan, 2),
        "roi": round(net_yuan / (tickets * JC_STAKE_YUAN), 5) if tickets else 0.0,
        "max_drawdown_yuan": round(_dd(pnl_seq), 2),
    }


def _eval_zc_official_prizes(zc_df: pl.DataFrame, oof: np.ndarray, y3: np.ndarray, role: str) -> dict[str, Any]:
    """ZC 14 场期级 RJ9（128 元=64 注）与 SFC14（256 元=128 注）官方真实浮动奖金结算（严禁未来滚存）。"""
    conn = sqlite3.connect(f"file:{LOTTERY_DB.as_posix()}?mode=ro", uri=True)
    prize_map = {
        str(r[0]): {"rj9": float(r[1] or 0.0), "sfc1": float(r[2] or 0.0), "sfc2": float(r[3] or 0.0), "delay": int(r[4] or 0)}
        for r in conn.execute("SELECT draw_num, rj9_amount, sfc_first_amount, sfc_second_amount, is_delay FROM zc_issues").fetchall()
    }
    conn.close()

    allowed_s = {STRESS_SEASON} if role == "stress" else set(DEV_SEASONS)
    seasons = zc_df["norm_season"].to_list()
    draws = zc_df["draw_num"].cast(pl.Utf8).to_list()
    mnums = zc_df["match_num"].to_numpy().astype(np.int64)

    by_draw: dict[str, list[tuple[int, np.ndarray, int]]] = defaultdict(list)
    for i in range(zc_df.height):
        if seasons[i] in allowed_s and np.isfinite(oof[i, 0]):
            by_draw[draws[i]].append((int(mnums[i]), oof[i], int(y3[i])))

    rj9_hits, rj9_cost, rj9_gross, rj9_gross_cap50k = [], 0.0, 0.0, 0.0
    sfc_hits, sfc_cost, sfc_gross, sfc_gross_cap50k = [], 0.0, 0.0, 0.0
    issues_used = 0
    for dn in sorted(by_draw):
        items = by_draw[dn]
        if len(items) != 14 or dn not in prize_map:
            continue
        pz = prize_map[dn]
        issues_used += 1
        # 按最高置信度排 14 场：RJ9 选最稳 9 场（3 单选 + 6 双选 = 64 注 = 128 元）；SFC14 选 7 单选 + 7 双选 = 128 注 = 256 元。
        ranked = sorted(items, key=lambda x: -float(np.max(x[1])))
        # RJ9
        rj9_ok = True
        for idx_m, (_, p, actual) in enumerate(ranked[:9]):
            order = np.argsort(-p)
            picks = {int(order[0])} if idx_m < 3 else {int(order[0]), int(order[1])}
            if actual not in picks:
                rj9_ok = False
                break
        rj9_hits.append(int(rj9_ok))
        rj9_cost += 128.0
        if rj9_ok:
            rj9_gross += pz["rj9"]
            rj9_gross_cap50k += min(pz["rj9"], 50_000.0)
        # SFC14（一等奖全中 14 场；二等奖错 1 场）
        misses = 0
        for idx_m, (_, p, actual) in enumerate(ranked):
            order = np.argsort(-p)
            picks = {int(order[0])} if idx_m < 7 else {int(order[0]), int(order[1])}
            if actual not in picks:
                misses += 1
        sfc_win = int(misses <= 1)
        sfc_hits.append(sfc_win)
        sfc_cost += 256.0
        if misses == 0:
            sfc_gross += pz["sfc1"]
            sfc_gross_cap50k += min(pz["sfc1"], 50_000.0)
        elif misses == 1:
            sfc_gross += pz["sfc2"]
            sfc_gross_cap50k += min(pz["sfc2"], 50_000.0)

    def _max_streak(seq: list[int]) -> int:
        best = cur = 0
        for v in seq:
            cur = 0 if v else cur + 1
            best = max(best, cur)
        return best

    return {
        "issues": issues_used,
        "rj9": {
            "hits": int(sum(rj9_hits)), "hit_rate": round(float(np.mean(rj9_hits)), 5) if rj9_hits else 0.0,
            "longest_no_win_streak": _max_streak(rj9_hits),
            "total_cost_yuan": round(rj9_cost, 2), "official_gross_yuan": round(rj9_gross, 2),
            "net_yuan": round(rj9_gross - rj9_cost, 2),
            "net_cap50k_yuan": round(rj9_gross_cap50k - rj9_cost, 2),
        },
        "sfc14": {
            "hits": int(sum(sfc_hits)), "hit_rate": round(float(np.mean(sfc_hits)), 5) if sfc_hits else 0.0,
            "longest_no_win_streak": _max_streak(sfc_hits),
            "total_cost_yuan": round(sfc_cost, 2), "official_gross_yuan": round(sfc_gross, 2),
            "net_yuan": round(sfc_gross - sfc_cost, 2),
            "net_cap50k_yuan": round(sfc_gross_cap50k - sfc_cost, 2),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    _set_env()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    # 1. 加载 JC/WW 数据
    raw_jc = pl.read_parquet(JC_PARQUET)
    norm_s = [_norm_season(s, d) for s, d in zip(raw_jc["season"].to_list(), raw_jc["decision_date"].cast(pl.String).to_list())]
    jc_df = raw_jc.with_columns(
        pl.Series("norm_season", norm_s),
        pl.col("main_fixture_id").cast(pl.Int64, strict=False).alias("fid"),
        pl.col("decision_date").cast(pl.String).str.slice(0, 10).alias("sales_day"),
        pl.col("decision_date").cast(pl.String).str.slice(0, 7).alias("ym"),
    ).filter(
        pl.col("norm_season").is_not_null() & pl.col("fid").is_not_null()
        & pl.col("home_goals").is_not_null() & pl.col("away_goals").is_not_null()
        & (pl.col("is_cancel").fill_null(0) == 0)
        & pl.col("ww_h").is_finite() & (pl.col("ww_h") > 1.0)
        & pl.col("ww_d").is_finite() & (pl.col("ww_d") > 1.0)
        & pl.col("ww_a").is_finite() & (pl.col("ww_a") > 1.0)
    ).sort(["sales_day", "fid"])
    x_jc = _build_match_features(jc_df)
    hg_jc = jc_df["home_goals"].to_numpy().astype(np.int64)
    ag_jc = jc_df["away_goals"].to_numpy().astype(np.int64)
    y3_jc = np.where(hg_jc > ag_jc, 0, np.where(hg_jc == ag_jc, 1, 2)).astype(np.int64)

    # 2. 加载 ZC 数据
    raw_zc = pl.read_parquet(ZC_PARQUET)
    norm_sz = [_norm_season(s, d) for s, d in zip(raw_zc["season"].to_list(), raw_zc["decision_date"].cast(pl.String).to_list())]
    zc_df = raw_zc.with_columns(
        pl.Series("norm_season", norm_sz),
        pl.col("decision_date").cast(pl.String).str.slice(0, 7).alias("ym"),
    ).filter(
        pl.col("norm_season").is_not_null()
        & pl.col("home_goals").is_not_null() & pl.col("away_goals").is_not_null()
        & pl.col("ww_h").is_finite() & (pl.col("ww_h") > 1.0)
    ).sort(["draw_num", "match_num"])
    x_zc = _build_match_features(zc_df)
    hg_zc = zc_df["home_goals"].to_numpy().astype(np.int64)
    ag_zc = zc_df["away_goals"].to_numpy().astype(np.int64)
    y3_zc = np.where(hg_zc > ag_zc, 0, np.where(hg_zc == ag_zc, 1, 2)).astype(np.int64)

    doc: dict[str, Any] = {"seeds": list(SEEDS), "ww_win_dd": {}, "jc_big5_2x1": {}, "zc_leadgen": {}}
    for arm in ("B1_LOGIT_C05", "A1_LOGIT_C01", "A4_BLEND_LIN_LGBM"):
        ww_s, jc_s, zc_s = {}, {}, {}
        for seed in SEEDS:
            oof_jc = _rolling_oof(jc_df, x_jc, y3_jc, arm=arm, seed=seed)
            oof_zc = _rolling_oof(zc_df, x_zc, y3_zc, arm=arm, seed=seed)
            ww_s[str(seed)] = {"dev": _eval_ww(jc_df, oof_jc, y3_jc, "dev"), "stress": _eval_ww(jc_df, oof_jc, y3_jc, "stress")}
            jc_s[str(seed)] = {"dev": _eval_jc_real_2x1(jc_df, oof_jc, hg_jc, ag_jc, "dev"), "stress": _eval_jc_real_2x1(jc_df, oof_jc, hg_jc, ag_jc, "stress")}
            zc_s[str(seed)] = {"dev": _eval_zc_official_prizes(zc_df, oof_zc, y3_zc, "dev"), "stress": _eval_zc_official_prizes(zc_df, oof_zc, y3_zc, "stress")}
        doc["ww_win_dd"][arm] = ww_s
        doc["jc_big5_2x1"][arm] = jc_s
        doc["zc_leadgen"][arm] = zc_s
        print(f"[M3.10] {arm} 双 seed 真实票规结算完成，累计 {time.perf_counter()-t0:.1f}s", flush=True)

    _dump(OUT_PATH, doc)
    print(f"M3.10 全部落盘：{OUT_PATH}，总耗时 {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
