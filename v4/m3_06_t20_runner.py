"""M3.06 真实 T-20 报价 vs 终盘代理 J0/J1/J2/J3 受控对照运行器。"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.exceptions import ConvergenceWarning

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v4.m3_02_arch_runner import _month_bounds, _sigmoid_arr
from v4.m3_04_window_runner import HISTORY_START
from v4.m3_05_expanded_and_history_runner import (
    DEV_SEASONS, LIVE_PATH, STRESS, _dump, _evaluate_predictions, _features,
    _gate_detail, _metrics, _paired_ci_rows, _set_env, _windows,
)
from v4.m3_06_t20_compare import (
    CLOSING, REAL_T20, Quote, QuoteKey, fit_residuals, pair_quotes,
    paired_differences, training_skews,
)
from v4.m3_b1_big5_runner import _set_below_normal_priority
from v4.m3_schedule_utils import retrain_schedule
from v4.model_adapters import LightGBMAdapter, LogisticAdapter, XGBoostAdapter

DB_PATH = ROOT / "data/europe_football.sqlite3"
OUT_PATH = ROOT / "output/v4/m3_06_t20/m3_06_t20_compare_summary.json"
BIG5_LEAGUES = {4160026622: "英超", 4170031426: "西甲", 4180036230: "德甲", 4190041034: "意甲", 4200045838: "法甲"}
SEASON_MAP = {"19/20": "2019-20", "20/21": "2020-21", "21/22": "2021-22", "22/23": "2022-23",
              "23/24": "2023-24", "24/25": "2024-25", "25/26": "2025-26", "26/27": "2026-27"}
# 与 m3_protocol.MARKETS 对齐的 5Dollar 市场映射（仅保留全场 6 个有效主盘）。
MARKET_MAP = {
    "asian": ("goals", "asian_handicap", "full", ("home", "away")),
    "goalline": ("goals", "goal_line", "full", ("over", "under")),
    "corner_asian": ("corners", "corner_asian", "full", ("home", "away")),
    "corner": ("corners", "corner_line", "full", ("over", "under")),
    "cards_asian": ("cards", "card_asian", "full", ("home", "away")),
    "cards": ("cards", "card_line", "full", ("over", "under")),
}
_T20_STATE: dict[str, Any] = {}


def _parse_utc(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def extract_t20_and_closing_quotes(db_path: Path = DB_PATH) -> tuple[list[Quote], list[Quote], dict[int, datetime], dict[str, Any]]:
    """从主库 fixture_odds_history 只读提取真 T-20 与终盘代理双边报价。"""
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    rows = conn.execute(
        """
        SELECT h.fixture_id, f.league_id, f.season, f.kickoff_utc, h.market, h.bookmaker, h.ticks_json
        FROM fixture_odds_history h
        JOIN fixtures f ON f.fixture_id = h.fixture_id
        WHERE f.league_id IN (4160026622, 4170031426, 4180036230, 4190041034, 4200045838)
          AND h.market IN ('asian', 'goalline', 'corner_asian', 'corner', 'cards_asian', 'cards')
          AND h.tick_count >= 1
        """
    ).fetchall()
    conn.close()

    t20_quotes: list[Quote] = []
    closing_quotes: list[Quote] = []
    label_ready: dict[int, datetime] = {}
    age_by_market: dict[str, list[float]] = {"goals": [], "corners": [], "cards": []}
    seen_t20: set[QuoteKey] = set()
    seen_close: set[QuoteKey] = set()

    for fid_raw, lid, season_db, ko_raw, mkt_raw, bm, ticks_raw in rows:
        season = SEASON_MAP.get(season_db)
        if not season or not ko_raw or not ticks_raw:
            continue
        fid = np.int64(int(fid_raw))
        ko = _parse_utc(ko_raw)
        t20_cut = ko - timedelta(minutes=20)
        label_ready[int(fid)] = ko + timedelta(minutes=150)
        mkt_cat, offer, period, (side_a, side_b) = MARKET_MAP[mkt_raw]
        league = BIG5_LEAGUES[int(lid)]
        bookmaker = str(bm or "bet365").strip() or "bet365"
        try:
            ticks = json.loads(ticks_raw)
        except Exception:
            continue
        best_t20 = None
        best_close = None
        for idx, tk in enumerate(ticks):
            ts_str = tk.get("recorded_at")
            line = tk.get("line")
            pa, pb = tk.get(side_a), tk.get(side_b)
            if not ts_str or line is None or pa is None or pb is None:
                continue
            try:
                ts = _parse_utc(ts_str)
                pa_f, pb_f, line_f = float(pa), float(pb), float(line)
            except Exception:
                continue
            if not (np.isfinite(pa_f) and np.isfinite(pb_f) and np.isfinite(line_f) and pa_f > 1.0 and pb_f > 1.0):
                continue
            if ts >= ko:
                continue
            cand = (ts, idx, int(round(line_f * 4)), pa_f, pb_f)
            if best_close is None or ts > best_close[0]:
                best_close = cand
            if ts <= t20_cut and (best_t20 is None or ts > best_t20[0]):
                best_t20 = cand

        if best_t20 is not None:
            ts, idx, lq, pa_f, pb_f = best_t20
            key = QuoteKey(fid, f"{int(fid)}:{offer}:{lq}:{bookmaker}", league, season,
                           mkt_cat, offer, period, bookmaker, lq, f"sched-{int(fid)}", ko)
            if key not in seen_t20:
                seen_t20.add(key)
                q = Quote(key, f"t20-{int(fid)}-{offer}-{idx}", "5d_odds_history", REAL_T20,
                          "T2", "Q01", ts, ts, pa_f, pb_f)
                t20_quotes.append(q)
                if q.age_seconds is not None:
                    age_by_market[mkt_cat].append(float(q.age_seconds))
        if best_close is not None:
            ts, idx, lq, pa_f, pb_f = best_close
            key = QuoteKey(fid, f"{int(fid)}:{offer}:{lq}:{bookmaker}", league, season,
                           mkt_cat, offer, period, bookmaker, lq, f"sched-{int(fid)}", ko)
            if key not in seen_close:
                seen_close.add(key)
                closing_quotes.append(Quote(key, f"cls-{int(fid)}-{offer}-{idx}", "5d_odds_history", CLOSING,
                                            "T3B", "Q01", ts, ts, pa_f, pb_f))

    age_stats = {}
    for mkt_cat, vals in age_by_market.items():
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            age_stats[mkt_cat] = {
                "count": int(len(arr)),
                "p50_sec": round(float(np.median(arr)), 1),
                "p75_sec": round(float(np.percentile(arr, 75)), 1),
                "p90_sec": round(float(np.percentile(arr, 90)), 1),
                "max_sec": round(float(np.max(arr)), 1),
            }
        else:
            age_stats[mkt_cat] = {"count": 0}
    return t20_quotes, closing_quotes, label_ready, age_stats


def _init_t20_worker(live_path: str, features: tuple[str, ...],
                     t20_skew_map: dict[tuple[int, str, str], float],
                     close_skew_map: dict[tuple[int, str, str], float]) -> None:
    _set_env()
    _set_below_normal_priority()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    keep = ("match_id", "domain", "league", "season", "kickoff_utc", "label_ready_at",
            "is_stress_2627", "market", "market_category", "direction", "line", "hk_odds", "y", "unit", *features)
    df = pl.read_parquet(live_path, columns=list(keep)).with_columns(
        pl.col("match_id").cast(pl.Int64),
        pl.col("kickoff_utc").str.to_datetime(time_zone="UTC", strict=True).alias("_ko"),
        pl.col("label_ready_at").str.to_datetime(time_zone="UTC", strict=True).alias("_ready"),
    ).filter((pl.col("domain") == "big5") & (pl.col("market") != "1x2")
             & pl.col("y").is_not_null() & pl.col("unit").is_not_null() & pl.col("unit").is_finite())
    mids = df["match_id"].to_numpy().astype(np.int64)
    mkts = df["market"].to_list()
    dirs = df["direction"].to_list()
    t20_sk = np.array([t20_skew_map.get((int(m), mk, d), np.nan) for m, mk, d in zip(mids, mkts, dirs)], dtype=np.float64)
    cls_sk = np.array([close_skew_map.get((int(m), mk, d), np.nan) for m, mk, d in zip(mids, mkts, dirs)], dtype=np.float64)
    has_t20 = np.isfinite(t20_sk)
    has_both = has_t20 & np.isfinite(cls_sk)
    _T20_STATE.clear()
    _T20_STATE.update({
        "features": features, "skew_idx": features.index("mkt_water_skew"),
        "x": df.select(list(features)).to_numpy().astype(np.float64),
        "ko": df["_ko"].dt.epoch("ns").to_numpy().astype(np.int64),
        "ready": df["_ready"].dt.epoch("ns").to_numpy().astype(np.int64),
        "mid": mids, "y": (df["unit"].to_numpy().astype(np.float64) >= 0.0).astype(np.int64),
        "unit": df["unit"].to_numpy().astype(np.float64),
        "stress": df["is_stress_2627"].to_numpy().astype(bool),
        "season": np.asarray(df["season"].to_list()),
        "market_category": np.asarray(df["market_category"].to_list()),
        "kickoff": np.asarray(df["kickoff_utc"].to_list()),
        "t20_sk": t20_sk, "cls_sk": cls_sk, "has_t20": has_t20, "has_both": has_both,
    })


def _worker_t20_window(task: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    ym, role, seed = task["ym"], task["role"], task["seed"]
    start_ns = int(_month_bounds(ym)[0].timestamp() * 1e9)
    end_ns = int(_month_bounds(ym)[1].timestamp() * 1e9)
    val_mask = _T20_STATE["has_t20"] & (_T20_STATE["ko"] >= start_ns) & (_T20_STATE["ko"] < end_ns)
    if role == "stress":
        val_mask &= (_T20_STATE["season"] == STRESS) & _T20_STATE["stress"]
        cutoff = int(datetime(2026, 8, 1, tzinfo=timezone.utc).timestamp() * 1e9)
    else:
        val_mask &= np.isin(_T20_STATE["season"], DEV_SEASONS)
        cutoff = start_ns
    val_idx = np.flatnonzero(val_mask)
    if not len(val_idx):
        return {"rows_by_arm": {}, "elapsed": time.perf_counter() - t0}
    eval_start, eval_end = _month_bounds(ym)
    hstart_dt = retrain_schedule(eval_start, eval_end, history_start=HISTORY_START,
                                 cadence_months=1, history_months=36)[0].train_start
    eligible = (_T20_STATE["ready"] < cutoff) & (_T20_STATE["ko"] < cutoff) & (_T20_STATE["season"] != STRESS) & ~_T20_STATE["stress"]
    eligible &= _T20_STATE["ko"] >= int(hstart_dt.timestamp() * 1e9)
    train_idx = np.flatnonzero(eligible)
    ordered = train_idx[np.argsort(_T20_STATE["ko"][train_idx], kind="mergesort")]
    n_cal = max(100, int(round(len(ordered) * 0.2))) if len(ordered) >= 500 else 0
    fit_idx = ordered[:-n_cal] if n_cal else ordered
    if len(fit_idx) < 100:
        return {"rows_by_arm": {}, "elapsed": time.perf_counter() - t0}

    sk_col = _T20_STATE["skew_idx"]
    # 验证集统一锁定使用真实 T-20 skew，绝不泄露终盘水位。
    xv_base = _T20_STATE["x"][val_idx].copy()
    xv_base[:, sk_col] = _T20_STATE["t20_sk"][val_idx]

    # 在训练历史中仅使用具备共同真 T-20 & 终盘的行估计各市场残差（严格防穿越）。
    fit_both = fit_idx[_T20_STATE["has_both"][fit_idx]]
    res_by_mcat: dict[str, np.ndarray] = {}
    for mc in ("goal", "corner", "card"):
        sub = fit_both[_T20_STATE["market_category"][fit_both] == mc]
        if len(sub) >= 10:
            res_by_mcat[mc] = _T20_STATE["t20_sk"][sub] - _T20_STATE["cls_sk"][sub]

    rng = np.random.default_rng(seed * 1_000_003 + int(ym.replace("-", "")))
    out: dict[str, list[dict[str, Any]]] = {}
    for arm in ("real_t20", "j0", "j1", "j2", "j3"):
        xf = _T20_STATE["x"][fit_idx].copy()
        if arm == "real_t20":
            has_t = _T20_STATE["has_t20"][fit_idx]
            xf[has_t, sk_col] = _T20_STATE["t20_sk"][fit_idx[has_t]]
        elif arm == "j1":
            noise = rng.normal(0.0, 0.008, size=len(fit_idx))
            xf[:, sk_col] = np.clip(xf[:, sk_col] + noise, -0.49, 0.49)
        elif arm == "j2":
            for mc, res in res_by_mcat.items():
                sigma = float(np.std(res, ddof=1)) if len(res) >= 2 else 0.008
                sel = _T20_STATE["market_category"][fit_idx] == mc
                xf[sel, sk_col] = np.clip(xf[sel, sk_col] + rng.normal(0.0, sigma, size=int(sel.sum())), -0.49, 0.49)
        elif arm == "j3":
            for mc, res in res_by_mcat.items():
                sel = _T20_STATE["market_category"][fit_idx] == mc
                draws = res[rng.integers(len(res), size=int(sel.sum()))]
                xf[sel, sk_col] = np.clip(xf[sel, sk_col] + draws, -0.49, 0.49)

        keep = np.isfinite(xf).any(axis=0)
        xf_k, xv_k = xf[:, keep], xv_base[:, keep]
        mu = np.nanmean(xf_k, axis=0)
        sd = np.nanstd(xf_k, axis=0)
        sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
        tr_s = np.ascontiguousarray(np.where(np.isfinite(xf_k), (xf_k - mu) / sd, 0.0))
        va_s = np.ascontiguousarray(np.where(np.isfinite(xv_k), (xv_k - mu) / sd, 0.0))
        tr_r = np.where(np.isfinite(xf_k), xf_k, 0.0)
        va_r = np.where(np.isfinite(xv_k), xv_k, 0.0)
        y_fit = _T20_STATE["y"][fit_idx]
        w = np.ones(len(fit_idx), dtype=np.float64)
        p1 = np.clip(_sigmoid_arr(LogisticAdapter().fit(tr_s, y_fit, w, seed=seed)(va_s).ravel()), 1e-6, 1 - 1e-6)
        p2 = np.clip(LightGBMAdapter().fit(tr_r, y_fit, w, seed=seed)(va_r).ravel(), 1e-6, 1 - 1e-6)
        p3 = np.clip(XGBoostAdapter().fit(tr_r, y_fit, w, seed=seed)(va_r).ravel(), 1e-6, 1 - 1e-6)
        p = (p1 + p2 + p3) / 3.0
        out[arm] = [{
            "match_id": int(_T20_STATE["mid"][ix]), "season": str(_T20_STATE["season"][ix]),
            "market_category": str(_T20_STATE["market_category"][ix]),
            "kickoff_utc": str(_T20_STATE["kickoff"][ix]),
            "y": int(_T20_STATE["y"][ix]), "unit": float(_T20_STATE["unit"][ix]),
            "prob_a4": float(p[j]), "role": role, "seed": seed, "arm_id": arm,
        } for j, ix in enumerate(val_idx)]
    return {"rows_by_arm": out, "elapsed": time.perf_counter() - t0}


def run_m306(workers: int) -> None:
    t0 = time.perf_counter()
    print("[1/3] 提取主库 Big5 真 T-20 与终盘双边报价...", flush=True)
    t20_quotes, closing_quotes, label_ready, age_stats = extract_t20_and_closing_quotes()
    paired = pair_quotes(t20_quotes, closing_quotes)

    # 按合同统计 Dev 期共同对的残差与配对覆盖情况。
    dev_pairs = [(r, c) for r, c in paired.pairs if r.key.season in DEV_SEASONS]
    res_summary = {}
    for mkt in ("goals", "corners", "cards"):
        vals = [r.skew - c.skew for r, c in dev_pairs if r.key.market == mkt]
        res_summary[mkt] = {
            "paired_quotes": len(vals),
            "mean_abs_skew_delta": round(float(np.mean(np.abs(vals))), 6) if vals else None,
            "sigma": round(float(np.std(vals, ddof=1)), 6) if len(vals) >= 2 else None,
        }

    # 构造 (match_id, offer, direction) -> skew 映射。
    t20_map: dict[tuple[int, str, str], float] = {}
    cls_map: dict[tuple[int, str, str], float] = {}
    side_pair = {
        "asian_handicap": ("home", "away"), "goal_line": ("over", "under"),
        "corner_asian": ("home", "away"), "corner_line": ("over", "under"),
        "card_asian": ("home", "away"), "card_line": ("over", "under"),
    }
    for q in t20_quotes:
        sa, sb = side_pair[q.key.offer]
        t20_map[(int(q.key.fixture_id), q.key.offer, sa)] = q.skew
        t20_map[(int(q.key.fixture_id), q.key.offer, sb)] = -q.skew
    for q in closing_quotes:
        sa, sb = side_pair[q.key.offer]
        cls_map[(int(q.key.fixture_id), q.key.offer, sa)] = q.skew
        cls_map[(int(q.key.fixture_id), q.key.offer, sb)] = -q.skew

    print(f"[2/3] 配对完成：t20={len(t20_quotes)}, closing={len(closing_quotes)}, paired={len(paired.pairs)}，耗时 {time.perf_counter()-t0:.1f}s", flush=True)
    features = _features(LIVE_PATH)
    dev, stress = _windows(LIVE_PATH, features)
    tasks = [{"ym": ym, "role": role, "seed": 37}
             for role, ms in (("dev", dev), ("stress", stress)) for ym in ms]
    arm_rows: dict[str, list[dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_t20_worker,
                             initargs=(str(LIVE_PATH), features, t20_map, cls_map)) as pool:
        futs = [pool.submit(_worker_t20_window, t) for t in tasks]
        for n, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            for k, rows in r["rows_by_arm"].items():
                arm_rows.setdefault(k, []).extend(rows)
            if n == len(tasks) or n % 10 == 0:
                print(f"[{n}/{len(tasks)}] M3.06 T-20 对照完成，累计 {time.perf_counter()-t0:.1f}s", flush=True)

    base_dev = [x for x in arm_rows.get("j1", []) if x["role"] == "dev"]
    arms_doc: dict[str, Any] = {}
    for arm in ("real_t20", "j0", "j1", "j2", "j3"):
        rows = arm_rows.get(arm, [])
        dev_rows = [x for x in rows if x["role"] == "dev"]
        stress_rows = [x for x in rows if x["role"] == "stress"]
        gate = None if arm == "j1" or not base_dev else _gate_detail(
            _metrics(base_dev), _metrics(dev_rows), _paired_ci_rows(base_dev, dev_rows), "big5_live")
        arms_doc[arm] = {"dev": _evaluate_predictions(dev_rows),
                         "stress": _evaluate_predictions(stress_rows), "gate_vs_j1": gate}

    doc = {
        "seed": 37, "history": "H_36M_NONE_1M",
        "quote_counts": {"t20": len(t20_quotes), "closing": len(closing_quotes),
                         "paired": len(paired.pairs), "missing_closing": len(paired.missing_closing),
                         "missing_t20": len(paired.missing_t20)},
        "age_seconds_by_market": age_stats,
        "dev_skew_residuals_by_market": res_summary,
        "arms": arms_doc,
    }
    _dump(OUT_PATH, doc)
    print(f"[3/3] M3.06 完成，已写入 {OUT_PATH}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    _set_env()
    _set_below_normal_priority()
    run_m306(args.workers)


if __name__ == "__main__":
    main()
