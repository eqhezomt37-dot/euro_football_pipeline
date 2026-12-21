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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.features.water_lines import V31_WATER_KAPPAS, effective_line
from v4.legacy.m3_02_arch_runner import _month_bounds, _sigmoid_arr
from v4.legacy.m3_04_window_runner import HISTORY_START
from v4.legacy.m3_05_expanded_and_history_runner import (
    DEV_SEASONS, LIVE_PATH, STRESS, _dump, _evaluate_predictions, _features,
    _gate_detail, _metrics, _paired_ci_rows, _set_env, _windows,
)
from v4.legacy.m3_06_t20_compare import (
    CLOSING, REAL_T20, Quote, QuoteKey, pair_quotes,
)
from v4.legacy.m3_b1_big5_runner import _set_below_normal_priority
from v4.legacy.m3_schedule_utils import retrain_schedule
from v4.prediction.model_adapters import LightGBMAdapter, LogisticAdapter, XGBoostAdapter
from v4.data.features.unified_feature_builder import LEAGUE_ID_TO_CANONICAL

DB_PATH = ROOT / "data/europe_football.sqlite3"
OUT_PATH = ROOT / "output/v4/m3_06_t20/m3_06_t20_compare_summary.json"
BIG5_NAMES = ("英超", "西甲", "德甲", "意甲", "法甲")
# 与 v4/data/features/unified_feature_builder.py 共用唯一联赛字典，杜绝手写 league_id 错位。
BIG5_LEAGUES = {int(lid): name for lid, name in LEAGUE_ID_TO_CANONICAL.items() if name in BIG5_NAMES}
TARGET_BOOKMAKER = "bet365"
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
HCAP_OFFERS = {"asian_handicap", "corner_asian", "card_asian"}
ARMS_COMPARE = ("real_t20", "j0", "j1", "j3")
_T20_STATE: dict[str, Any] = {}


def _parse_utc(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def extract_t20_and_closing_quotes(
    db_path: Path = DB_PATH,
) -> tuple[list[Quote], list[Quote], dict[int, datetime], dict[str, Any]]:
    """从主库 fixture_odds_history 只读提取真 T-20 与终盘代理双边报价（保留原有返回签名）。"""
    t20_quotes, closing_quotes, label_ready, age_stats, _ = extract_t20_bundle(db_path)
    return t20_quotes, closing_quotes, label_ready, age_stats


def _is_quarter_line(line_f: float) -> bool:
    """严格校验四分之一盘线，非四分线一律拒配。"""
    return bool(np.isfinite(line_f) and abs(line_f * 4.0 - round(line_f * 4.0)) <= 1e-6)


def extract_t20_bundle(
    db_path: Path = DB_PATH,
) -> tuple[list[Quote], list[Quote], dict[int, datetime], dict[str, Any], dict[str, Any]]:
    """从主库 fixture_odds_history 提取主 6 盘 + 1x2 / corner_half 的真 T-20 与终盘完整报价包（严格锁 Bet365 与真实五大联赛 ID）。"""
    lid_csv = ",".join(str(lid) for lid in sorted(BIG5_LEAGUES))
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    rows = conn.execute(
        f"""
        SELECT h.fixture_id, f.league_id, f.season, f.kickoff_utc, h.market, h.bookmaker, h.ticks_json
        FROM fixture_odds_history h
        JOIN fixtures f ON f.fixture_id = h.fixture_id
        WHERE f.league_id IN ({lid_csv})
          AND LOWER(COALESCE(h.bookmaker, '')) = '{TARGET_BOOKMAKER}'
          AND h.market IN ('asian', 'goalline', 'corner_asian', 'corner', 'cards_asian', 'cards', '1x2', 'corner_half')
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
    non_quarter_ticks_dropped = 0

    # 同场跨市场与 1x2 辅助报价（供整套赔率衍生特征同步替换，缺值显式留空不继承终盘）。
    eff_t20: dict[int, dict[str, float]] = {}
    eff_cls: dict[int, dict[str, float]] = {}
    p1x2_t20: dict[int, tuple[float, float, float]] = {}
    p1x2_cls: dict[int, tuple[float, float, float]] = {}

    for fid_raw, lid, season_db, ko_raw, mkt_raw, bm, ticks_raw in rows:
        season = SEASON_MAP.get(season_db)
        if not season or not ko_raw or not ticks_raw:
            continue
        bookmaker = str(bm or "").strip().lower()
        if bookmaker != TARGET_BOOKMAKER:
            continue
        fid = np.int64(int(fid_raw))
        fid_int = int(fid)
        ko = _parse_utc(ko_raw)
        t20_cut = ko - timedelta(minutes=20)
        label_ready[fid_int] = ko + timedelta(minutes=150)
        try:
            ticks = json.loads(ticks_raw)
        except Exception:
            continue

        if mkt_raw == "1x2":
            best_t20_1x2 = None
            best_cls_1x2 = None
            for tk in ticks:
                ts_str = tk.get("recorded_at")
                oh, od, oa = tk.get("home"), tk.get("draw"), tk.get("away")
                if not ts_str or oh is None or od is None or oa is None:
                    continue
                try:
                    ts = _parse_utc(ts_str)
                    oh_f, od_f, oa_f = float(oh), float(od), float(oa)
                except Exception:
                    continue
                if not (np.isfinite(oh_f) and np.isfinite(od_f) and np.isfinite(oa_f) and oh_f > 1.0 and od_f > 1.0 and oa_f > 1.0):
                    continue
                if ts >= ko:
                    continue
                inv_sum = (1.0 / oh_f) + (1.0 / od_f) + (1.0 / oa_f)
                probs = ((1.0 / oh_f) / inv_sum, (1.0 / od_f) / inv_sum, (1.0 / oh_f - 1.0 / oa_f) / inv_sum)
                if best_cls_1x2 is None or ts > best_cls_1x2[0]:
                    best_cls_1x2 = (ts, probs)
                if ts <= t20_cut and (best_t20_1x2 is None or ts > best_t20_1x2[0]):
                    best_t20_1x2 = (ts, probs)
            if best_t20_1x2 is not None:
                p1x2_t20[fid_int] = best_t20_1x2[1]
            if best_cls_1x2 is not None:
                p1x2_cls[fid_int] = best_cls_1x2[1]
            continue

        if mkt_raw == "corner_half":
            best_t20_ch = None
            best_cls_ch = None
            for tk in ticks:
                ts_str, line = tk.get("recorded_at"), tk.get("line")
                pa, pb = tk.get("over"), tk.get("under")
                if not ts_str or line is None or pa is None or pb is None:
                    continue
                try:
                    ts = _parse_utc(ts_str)
                    pa_f, pb_f, line_f = float(pa), float(pb), float(line)
                except Exception:
                    continue
                if not (np.isfinite(pa_f) and np.isfinite(pb_f) and _is_quarter_line(line_f) and pa_f > 1.0 and pb_f > 1.0):
                    non_quarter_ticks_dropped += 1
                    continue
                if ts >= ko:
                    continue
                eff_val = float(effective_line(line_f, pa_f, pb_f, "corner_line_half", kappas=V31_WATER_KAPPAS))
                if best_cls_ch is None or ts > best_cls_ch[0]:
                    best_cls_ch = (ts, eff_val)
                if ts <= t20_cut and (best_t20_ch is None or ts > best_t20_ch[0]):
                    best_t20_ch = (ts, eff_val)
            if best_t20_ch is not None:
                eff_t20.setdefault(fid_int, {})["corner_line_half"] = best_t20_ch[1]
            if best_cls_ch is not None:
                eff_cls.setdefault(fid_int, {})["corner_line_half"] = best_cls_ch[1]
            continue

        mkt_cat, offer, period, (side_a, side_b) = MARKET_MAP[mkt_raw]
        league = BIG5_LEAGUES[int(lid)]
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
            if not _is_quarter_line(line_f):
                non_quarter_ticks_dropped += 1
                continue
            if ts >= ko:
                continue
            cand = (ts, idx, int(round(line_f * 4)), line_f, pa_f, pb_f)
            if best_close is None or ts > best_close[0]:
                best_close = cand
            if ts <= t20_cut and (best_t20 is None or ts > best_t20[0]):
                best_t20 = cand

        if best_t20 is not None:
            ts, idx, lq, line_f, pa_f, pb_f = best_t20
            key = QuoteKey(fid, f"{fid_int}:{offer}:{lq}:{bookmaker}", league, season,
                           mkt_cat, offer, period, bookmaker, lq, f"sched-{fid_int}", ko)
            if key not in seen_t20:
                seen_t20.add(key)
                q = Quote(key, f"t20-{fid_int}-{offer}-{idx}", "5d_odds_history", REAL_T20,
                          "T2", "Q01", ts, ts, pa_f, pb_f)
                t20_quotes.append(q)
                eff_t20.setdefault(fid_int, {})[offer] = float(
                    effective_line(line_f, pa_f, pb_f, offer, kappas=V31_WATER_KAPPAS)
                )
                if q.age_seconds is not None:
                    age_by_market[mkt_cat].append(float(q.age_seconds))
        if best_close is not None:
            ts, idx, lq, line_f, pa_f, pb_f = best_close
            key = QuoteKey(fid, f"{fid_int}:{offer}:{lq}:{bookmaker}", league, season,
                           mkt_cat, offer, period, bookmaker, lq, f"sched-{fid_int}", ko)
            if key not in seen_close:
                seen_close.add(key)
                closing_quotes.append(Quote(key, f"cls-{fid_int}-{offer}-{idx}", "5d_odds_history", CLOSING,
                                            "T3B", "Q01", ts, ts, pa_f, pb_f))
                eff_cls.setdefault(fid_int, {})[offer] = float(
                    effective_line(line_f, pa_f, pb_f, offer, kappas=V31_WATER_KAPPAS)
                )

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
    aux = {
        "eff_t20": eff_t20, "eff_cls": eff_cls,
        "p1x2_t20": p1x2_t20, "p1x2_cls": p1x2_cls,
        "non_quarter_ticks_dropped": int(non_quarter_ticks_dropped),
    }
    return t20_quotes, closing_quotes, label_ready, age_stats, aux


def _apply_quote_snapshot(
    x_mat: np.ndarray,
    idx: np.ndarray,
    skew_arr: np.ndarray,
    xm_arr: np.ndarray,
    p1x2_arr: np.ndarray,
    col_idx: dict[str, int],
    *,
    strict_missing: bool = True,
) -> None:
    """将整套 8 个赔率/水位衍生特征同步替换为目标时刻快照；strict_missing=True 时缺辅助价显式置 NaN，绝不继承终盘旧值。"""
    sk_c = col_idx["mkt_water_skew"]
    we_c = col_idx["water_edge_eff"]
    old_sk = x_mat[:, sk_c].copy()
    new_sk = skew_arr[idx]
    valid_sk = np.isfinite(new_sk)
    if valid_sk.any():
        kappas = _T20_STATE["kappa"][idx]
        # 固定 (mid, market, line) 下，水位移 delta_sk 对 water_edge_eff 的精确增量恒为 -kappa * delta_sk。
        delta_sk = np.where(valid_sk & np.isfinite(old_sk), new_sk - old_sk, 0.0)
        x_mat[valid_sk, sk_c] = new_sk[valid_sk]
        valid_we = valid_sk & np.isfinite(x_mat[:, we_c])
        x_mat[valid_we, we_c] = x_mat[valid_we, we_c] - kappas[valid_we] * delta_sk[valid_we]
    if strict_missing and (~valid_sk).any():
        x_mat[~valid_sk, sk_c] = np.nan
        x_mat[~valid_sk, we_c] = np.nan

    for j, name in enumerate(("xm_hcap_cor_dir", "xm_cor_to_goal", "xm_half_cor_ratio")):
        c = col_idx.get(name)
        if c is not None:
            vals = xm_arr[idx, j]
            if strict_missing:
                x_mat[:, c] = vals
            else:
                # 仅在全历史非 T-20 补齐行上保留原历史值；凡具备精确键的行仍强制覆盖（含 NaN）。
                x_mat[valid_sk, c] = vals[valid_sk]

    for j, name in enumerate(("imp_1x2_h_prob", "imp_1x2_d_prob", "imp_1x2_gap")):
        c = col_idx.get(name)
        if c is not None:
            vals = p1x2_arr[idx, j]
            if strict_missing:
                x_mat[:, c] = vals
            else:
                x_mat[valid_sk, c] = vals[valid_sk]


def _init_t20_worker(
    live_path: str,
    features: tuple[str, ...],
    t20_exact_map: dict[tuple[int, str, int, str, str], float],
    cls_exact_map: dict[tuple[int, str, int, str, str], float],
    aux: dict[str, Any],
) -> None:
    _set_env()
    _set_below_normal_priority()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    keep = ("match_id", "domain", "league", "season", "kickoff_utc", "label_ready_at",
            "is_stress_2627", "market", "market_category", "direction", "line", "hk_odds", "quote_source", "y", "unit", *features)
    df = pl.read_parquet(live_path, columns=list(keep)).with_columns(
        pl.col("match_id").cast(pl.Int64),
        pl.col("kickoff_utc").str.to_datetime(time_zone="UTC", strict=True).alias("_ko"),
        pl.col("label_ready_at").str.to_datetime(time_zone="UTC", strict=True).alias("_ready"),
    ).filter((pl.col("domain") == "big5") & (pl.col("market") != "1x2")
             & pl.col("y").is_not_null() & pl.col("unit").is_not_null() & pl.col("unit").is_finite()
             & pl.col("line").is_not_null() & pl.col("line").is_finite()
             & pl.col("quote_source").is_not_null() & (pl.col("quote_source") != "") & (pl.col("quote_source") != "model_derived"))
    mids = df["match_id"].to_numpy().astype(np.int64)
    mkts = df["market"].to_list()
    dirs = df["direction"].to_list()
    lines = df["line"].to_numpy().astype(np.float64)
    q_ok = np.abs(lines * 4.0 - np.rint(lines * 4.0)) <= 1e-6
    lqs = np.rint(lines * 4.0).astype(np.int64)

    n = len(mids)
    # 严格按全键 (match_id, market, line_quarters, bookmaker='bet365', direction) 精确匹配；非四分线一律拒配。
    t20_sk = np.array([
        t20_exact_map.get((int(m), mk, int(lq), TARGET_BOOKMAKER, d), np.nan) if ok else np.nan
        for m, mk, lq, d, ok in zip(mids, mkts, lqs, dirs, q_ok)
    ], dtype=np.float64)
    cls_sk = np.array([
        cls_exact_map.get((int(m), mk, int(lq), TARGET_BOOKMAKER, d), np.nan) if ok else np.nan
        for m, mk, lq, d, ok in zip(mids, mkts, lqs, dirs, q_ok)
    ], dtype=np.float64)
    has_t20_exact = np.isfinite(t20_sk)
    has_both_exact = has_t20_exact & np.isfinite(cls_sk)

    signs = np.array([
        (1.0 if d == "home" else -1.0) if mk in HCAP_OFFERS else (1.0 if d in ("over", "home") else -1.0)
        for mk, d in zip(mkts, dirs)
    ], dtype=np.float64)
    kappas = np.array([float(V31_WATER_KAPPAS.get(mk, 0.0)) for mk in mkts], dtype=np.float64)

    # 预计算每行在 T-20 与终盘时刻的跨市场特征与 1x2 特征。
    def _build_xm_and_1x2(eff_map: dict[int, dict[str, float]], p1x2_map: dict[int, tuple[float, float, float]]) -> tuple[np.ndarray, np.ndarray]:
        xm = np.full((n, 3), np.nan, dtype=np.float64)
        p1 = np.full((n, 3), np.nan, dtype=np.float64)
        for i in range(n):
            fid_int = int(mids[i])
            sg = signs[i]
            ef = eff_map.get(fid_int)
            if ef:
                if "asian_handicap" in ef and "corner_asian" in ef:
                    xm[i, 0] = sg * (ef["corner_asian"] - 2.0 * ef["asian_handicap"])
                if "corner_line" in ef and "goal_line" in ef:
                    xm[i, 1] = sg * ef["corner_line"] / max(0.5, ef["goal_line"])
                if "corner_line_half" in ef and "corner_line" in ef:
                    xm[i, 2] = sg * ef["corner_line_half"] / max(1.0, ef["corner_line"])
            pr = p1x2_map.get(fid_int)
            if pr is not None:
                p1[i, 0] = sg * pr[0]
                p1[i, 1] = sg * pr[1]
                p1[i, 2] = sg * pr[2]
        return xm, p1

    xm_t20, p1x2_t20 = _build_xm_and_1x2(aux["eff_t20"], aux["p1x2_t20"])
    xm_cls, p1x2_cls = _build_xm_and_1x2(aux["eff_cls"], aux["p1x2_cls"])

    # 为反对称水位抖动构造同盘口配对组 ID：(match_id, market, line_quarter)。
    pair_ids = np.array([f"{int(m)}|{mk}|{int(lq)}" for m, mk, lq in zip(mids, mkts, lqs)], dtype=object)

    _T20_STATE.clear()
    _T20_STATE.update({
        "features": features,
        "col_idx": {name: i for i, name in enumerate(features)},
        "x": df.select(list(features)).to_numpy().astype(np.float64),
        "ko": df["_ko"].dt.epoch("ns").to_numpy().astype(np.int64),
        "ready": df["_ready"].dt.epoch("ns").to_numpy().astype(np.int64),
        "mid": mids, "y": (df["unit"].to_numpy().astype(np.float64) >= 0.0).astype(np.int64),
        "unit": df["unit"].to_numpy().astype(np.float64),
        "hk_odds": df["hk_odds"].to_numpy().astype(np.float64),
        "stress": df["is_stress_2627"].to_numpy().astype(bool),
        "season": np.asarray(df["season"].to_list()),
        "market": np.asarray(mkts, dtype=object),
        "direction": np.asarray(dirs, dtype=object),
        "line": lines,
        "market_category": np.asarray(df["market_category"].to_list()),
        "kickoff": np.asarray(df["kickoff_utc"].to_list()),
        "sign": signs, "kappa": kappas, "pair_id": pair_ids,
        "t20_sk": t20_sk, "cls_sk": cls_sk,
        "xm_t20": xm_t20, "p1x2_t20": p1x2_t20,
        "xm_cls": xm_cls, "p1x2_cls": p1x2_cls,
        "has_t20_exact": has_t20_exact, "has_both_exact": has_both_exact,
    })


def _apply_antisymmetric_jitter(
    xf: np.ndarray,
    fit_idx: np.ndarray,
    eps_by_row: np.ndarray,
    col_idx: dict[str, int],
) -> None:
    """对同盘口双边施加严格反对称水位抖动，并同步联动 water_edge_eff。"""
    sk_c = col_idx["mkt_water_skew"]
    we_c = col_idx["water_edge_eff"]
    old_sk = xf[:, sk_c].copy()
    new_sk = np.clip(old_sk + eps_by_row, -0.49, 0.49)
    delta_sk = np.where(np.isfinite(old_sk), new_sk - old_sk, 0.0)
    xf[:, sk_c] = new_sk
    kappas = _T20_STATE["kappa"][fit_idx]
    valid_we = np.isfinite(xf[:, we_c])
    xf[valid_we, we_c] = xf[valid_we, we_c] - kappas[valid_we] * delta_sk[valid_we]


def _worker_t20_window(task: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    ym, role, seed, cohort = task["ym"], task["role"], task["seed"], task["cohort"]
    start_ns = int(_month_bounds(ym)[0].timestamp() * 1e9)
    end_ns = int(_month_bounds(ym)[1].timestamp() * 1e9)
    # 验证集严格锁在共同合法键 (mid, market, line_quarter) 上，剔除换线硬配。
    val_mask = _T20_STATE["has_both_exact"] & (_T20_STATE["ko"] >= start_ns) & (_T20_STATE["ko"] < end_ns)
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
    if cohort == "common_t20_only":
        # 主账：训练集 100% 限定在共同合法键，绝不混入无 T-20 的终盘底表。
        eligible &= _T20_STATE["has_both_exact"]
    train_idx = np.flatnonzero(eligible)
    ordered = train_idx[np.argsort(_T20_STATE["ko"][train_idx], kind="mergesort")]
    n_cal = max(100, int(round(len(ordered) * 0.2))) if len(ordered) >= 500 else 0
    fit_idx = ordered[:-n_cal] if n_cal else ordered
    if len(fit_idx) < 100:
        return {"rows_by_arm": {}, "elapsed": time.perf_counter() - t0}

    col_idx = _T20_STATE["col_idx"]
    # 验证集统一锁定使用真实 T-20 整套 8 个赔率衍生特征，缺辅助价显式置 NaN，绝不继承终盘旧值。
    xv_base = _T20_STATE["x"][val_idx].copy()
    _apply_quote_snapshot(
        xv_base, val_idx, _T20_STATE["t20_sk"],
        _T20_STATE["xm_t20"], _T20_STATE["p1x2_t20"], col_idx, strict_missing=True,
    )

    # 在训练历史中仅使用具备共同真 T-20 & 同线终盘的行估计各市场残差（严格防穿越）。
    fit_both = fit_idx[_T20_STATE["has_both_exact"][fit_idx]]
    # 只取 sign > 0 的主/大方向残差，避免双边重复计数并保持反对称。
    res_by_mcat: dict[str, np.ndarray] = {}
    for mc in ("goal", "corner", "card"):
        sub = fit_both[(_T20_STATE["market_category"][fit_both] == mc) & (_T20_STATE["sign"][fit_both] > 0)]
        if len(sub) >= 10:
            res_by_mcat[mc] = _T20_STATE["t20_sk"][sub] - _T20_STATE["cls_sk"][sub]

    strict_train = cohort == "common_t20_only"
    # 预构终盘特征底板（严格共同队列下缺辅助价置 NaN，不继承原终盘表旧值）。
    xf_cls_base = _T20_STATE["x"][fit_idx].copy()
    _apply_quote_snapshot(
        xf_cls_base, fit_idx, _T20_STATE["cls_sk"],
        _T20_STATE["xm_cls"], _T20_STATE["p1x2_cls"], col_idx, strict_missing=strict_train,
    )

    # 为同盘口双边生成配对索引，确保 J1/J3 噪声严格反对称（home/over +eps, away/under -eps）。
    pids = _T20_STATE["pair_id"][fit_idx]
    uniq_pids, inv_pids = np.unique(pids, return_inverse=True)
    signs_fit = _T20_STATE["sign"][fit_idx]
    mcats_fit = _T20_STATE["market_category"][fit_idx]
    # 每个唯一盘口取其市场类别
    first_pos = np.empty(len(uniq_pids), dtype=np.int64)
    first_pos[inv_pids] = np.arange(len(fit_idx))
    uniq_mcats = mcats_fit[first_pos]

    rng = np.random.default_rng(seed * 1_000_003 + int(ym.replace("-", "")))
    out: dict[str, list[dict[str, Any]]] = {}
    for arm in ARMS_COMPARE:
        if arm == "real_t20":
            xf = _T20_STATE["x"][fit_idx].copy()
            _apply_quote_snapshot(
                xf, fit_idx, _T20_STATE["t20_sk"],
                _T20_STATE["xm_t20"], _T20_STATE["p1x2_t20"], col_idx, strict_missing=strict_train,
            )
        elif arm == "j0":
            xf = xf_cls_base.copy()
        elif arm == "j1":
            xf = xf_cls_base.copy()
            pair_eps = rng.normal(0.0, 0.008, size=len(uniq_pids))
            row_eps = pair_eps[inv_pids] * signs_fit
            _apply_antisymmetric_jitter(xf, fit_idx, row_eps, col_idx)
        elif arm == "j3":
            xf = xf_cls_base.copy()
            pair_eps = np.zeros(len(uniq_pids), dtype=np.float64)
            for mc, res in res_by_mcat.items():
                sel = uniq_mcats == mc
                if sel.any():
                    pair_eps[sel] = res[rng.integers(len(res), size=int(sel.sum()))]
            row_eps = pair_eps[inv_pids] * signs_fit
            _apply_antisymmetric_jitter(xf, fit_idx, row_eps, col_idx)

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
            "market": str(_T20_STATE["market"][ix]), "direction": str(_T20_STATE["direction"][ix]),
            "line": float(_T20_STATE["line"][ix]),
            "market_category": str(_T20_STATE["market_category"][ix]),
            "kickoff_utc": str(_T20_STATE["kickoff"][ix]),
            "y": int(_T20_STATE["y"][ix]), "unit": float(_T20_STATE["unit"][ix]),
            "prob_a4": float(p[j]), "role": role, "seed": seed, "arm_id": arm, "cohort": cohort,
        } for j, ix in enumerate(val_idx)]
    return {"rows_by_arm": out, "elapsed": time.perf_counter() - t0, "cohort": cohort, "seed": seed}


def _summarize_cohort(arm_rows: dict[str, list[dict[str, Any]]], seeds: tuple[int, ...]) -> dict[str, Any]:
    """按双 seed 聚合纯预测指标与 paired bootstrap 门禁（不动池子、不动策略）。"""
    # 合并双 seed 概率取平均作为主评，同时保留单 seed 检查。
    avg_by_arm: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for arm in ARMS_COMPARE:
        rows = arm_rows.get(arm, [])
        by_role: dict[str, list[dict[str, Any]]] = {"dev": [], "stress": []}
        for role in ("dev", "stress"):
            sub = [r for r in rows if r["role"] == role]
            grouped: dict[tuple[int, str, str, float, str], list[dict[str, Any]]] = {}
            for r in sub:
                k = (r["match_id"], r["market"], r["direction"], round(r["line"], 4), r["kickoff_utc"])
                grouped.setdefault(k, []).append(r)
            for grp in grouped.values():
                base = dict(grp[0])
                base["prob_a4"] = float(np.mean([g["prob_a4"] for g in grp]))
                base["seed"] = 0
                by_role[role].append(base)
        avg_by_arm[arm] = by_role

    base_dev = avg_by_arm["j1"]["dev"]
    arms_doc: dict[str, Any] = {}
    for arm in ARMS_COMPARE:
        dev_rows = avg_by_arm[arm]["dev"]
        stress_rows = avg_by_arm[arm]["stress"]
        gate = None if arm == "j1" or not base_dev else _gate_detail(
            _metrics(base_dev), _metrics(dev_rows), _paired_ci_rows(base_dev, dev_rows), "big5_live"
        )
        per_seed = {}
        for sd in seeds:
            sd_dev = [r for r in arm_rows.get(arm, []) if r["role"] == "dev" and r["seed"] == sd]
            per_seed[str(sd)] = _evaluate_predictions(sd_dev) if sd_dev else {}
        arms_doc[arm] = {
            "dev": _evaluate_predictions(dev_rows),
            "stress": _evaluate_predictions(stress_rows),
            "gate_vs_j1": gate,
            "per_seed_dev": per_seed,
        }
    return arms_doc


def run_m306(workers: int, seeds: tuple[int, ...] = (37, 101), *, audit_only: bool = False) -> None:
    t0 = time.perf_counter()
    print(f"[1/3] 提取主库 Big5（{sorted(BIG5_LEAGUES.items())}，锁 {TARGET_BOOKMAKER}）真 T-20 与终盘完整报价包...", flush=True)
    t20_quotes, closing_quotes, label_ready, age_stats, aux = extract_t20_bundle()
    paired = pair_quotes(t20_quotes, closing_quotes)

    # 按合同统计 Dev 期共同同线对的残差与配对覆盖情况。
    dev_pairs = [(r, c) for r, c in paired.pairs if r.key.season in DEV_SEASONS]
    res_summary = {}
    for mkt in ("goals", "corners", "cards"):
        vals = [r.skew - c.skew for r, c in dev_pairs if r.key.market == mkt]
        res_summary[mkt] = {
            "paired_quotes": len(vals),
            "mean_abs_skew_delta": round(float(np.mean(np.abs(vals))), 6) if vals else None,
            "sigma": round(float(np.std(vals, ddof=1)), 6) if len(vals) >= 2 else None,
        }

    # 构造全键 (match_id, offer, line_quarters, bookmaker, direction) -> skew 映射（严格同线同庄）。
    t20_exact_map: dict[tuple[int, str, int, str, str], float] = {}
    cls_exact_map: dict[tuple[int, str, int, str, str], float] = {}
    side_pair = {
        "asian_handicap": ("home", "away"), "goal_line": ("over", "under"),
        "corner_asian": ("home", "away"), "corner_line": ("over", "under"),
        "card_asian": ("home", "away"), "card_line": ("over", "under"),
    }
    for r_q, c_q in paired.pairs:
        if r_q.key.bookmaker != TARGET_BOOKMAKER or c_q.key.bookmaker != TARGET_BOOKMAKER:
            continue
        sa, sb = side_pair[r_q.key.offer]
        fid_int = int(r_q.key.fixture_id)
        lq = int(r_q.key.line_quarters)
        t20_exact_map[(fid_int, r_q.key.offer, lq, TARGET_BOOKMAKER, sa)] = r_q.skew
        t20_exact_map[(fid_int, r_q.key.offer, lq, TARGET_BOOKMAKER, sb)] = -r_q.skew
        cls_exact_map[(fid_int, c_q.key.offer, lq, TARGET_BOOKMAKER, sa)] = c_q.skew
        cls_exact_map[(fid_int, c_q.key.offer, lq, TARGET_BOOKMAKER, sb)] = -c_q.skew

    # 零重训逐联赛 consumed-key 差集核查。
    dev_df = pl.read_parquet(
        LIVE_PATH,
        columns=["match_id", "league", "domain", "season", "market", "direction", "line", "quote_source", "y", "unit"],
    ).filter(
        (pl.col("domain") == "big5") & (pl.col("market") != "1x2") & pl.col("season").is_in(list(DEV_SEASONS))
        & pl.col("y").is_not_null() & pl.col("unit").is_not_null() & pl.col("unit").is_finite() & pl.col("line").is_not_null()
    )
    t20_mid_mkt = {(int(q.key.fixture_id), q.key.offer) for q in t20_quotes}
    by_league: dict[str, dict[str, int]] = {}
    matched_mid_mkt = 0
    matched_exact = 0
    non_quarter_rows = 0
    missing_source_rows = 0
    for m, lg, mk, ln, qs, d in zip(
        dev_df["match_id"].to_numpy().astype(np.int64),
        dev_df["league"].to_list(),
        dev_df["market"].to_list(),
        dev_df["line"].to_numpy().astype(np.float64),
        dev_df["quote_source"].fill_null("").to_list(),
        dev_df["direction"].to_list(),
    ):
        rec = by_league.setdefault(str(lg), {
            "total_rows": 0, "matched_mid_market": 0, "matched_exact_full_key": 0,
            "line_drifted_or_unpaired": 0, "non_quarter_dropped": 0, "missing_source_dropped": 0,
        })
        rec["total_rows"] += 1
        if not qs or qs == "model_derived":
            missing_source_rows += 1
            rec["missing_source_dropped"] += 1
            continue
        if not _is_quarter_line(float(ln)):
            non_quarter_rows += 1
            rec["non_quarter_dropped"] += 1
            continue
        has_mm = (int(m), mk) in t20_mid_mkt
        has_ex = (int(m), mk, int(round(float(ln) * 4)), TARGET_BOOKMAKER, d) in t20_exact_map
        if has_mm:
            matched_mid_mkt += 1
            rec["matched_mid_market"] += 1
        if has_ex:
            matched_exact += 1
            rec["matched_exact_full_key"] += 1
        elif has_mm:
            rec["line_drifted_or_unpaired"] += 1

    key_audit = {
        "big5_league_ids": {str(k): v for k, v in sorted(BIG5_LEAGUES.items())},
        "bookmaker_locked": TARGET_BOOKMAKER,
        "live_dev_total_rows": int(dev_df.height),
        "matched_mid_market_only": int(matched_mid_mkt),
        "matched_exact_full_key": int(matched_exact),
        "line_drifted_or_unpaired_dropped": int(matched_mid_mkt - matched_exact),
        "non_quarter_rows_dropped": int(non_quarter_rows),
        "missing_source_rows_dropped": int(missing_source_rows),
        "non_quarter_ticks_dropped": int(aux["non_quarter_ticks_dropped"]),
        "aux_1x2_t20_matches": int(len(aux["p1x2_t20"])),
        "aux_corner_half_t20_matches": int(sum(1 for v in aux["eff_t20"].values() if "corner_line_half" in v)),
        "by_league": by_league,
    }

    print(
        f"[2/3] 逐键配对完成：paired={len(paired.pairs)}，Live Dev 全键精确匹配={matched_exact}/{dev_df.height} "
        f"（换线/缺对剔除 {matched_mid_mkt - matched_exact}，非四分线 {non_quarter_rows}，缺来源 {missing_source_rows}），耗时 {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    for lg, rec in sorted(by_league.items()):
        print(
            f"  [{lg}] total={rec['total_rows']} exact={rec['matched_exact_full_key']} "
            f"({rec['matched_exact_full_key']/max(1,rec['total_rows']):.1%}) drift_drop={rec['line_drifted_or_unpaired']}",
            flush=True,
        )
    if audit_only:
        _dump(OUT_PATH.with_name("m3_06_key_audit_only.json"), {
            "key_audit": key_audit,
            "quote_counts": {
                "t20": len(t20_quotes), "closing": len(closing_quotes),
                "paired": len(paired.pairs), "missing_closing": len(paired.missing_closing),
                "missing_t20": len(paired.missing_t20),
            },
            "dev_skew_residuals_by_market": res_summary,
        })
        print(f"[audit-only] 零重训逐联赛 consumed-key 核查完成，耗时 {time.perf_counter()-t0:.1f}s", flush=True)
        return

    features = _features(LIVE_PATH)
    dev, stress = _windows(LIVE_PATH, features)
    cohorts = ("common_t20_only", "full_hist_fallback")
    tasks = [
        {"ym": ym, "role": role, "seed": sd, "cohort": cohort}
        for cohort in cohorts
        for sd in seeds
        for role, ms in (("dev", dev), ("stress", stress))
        for ym in ms
    ]
    rows_by_cohort: dict[str, dict[str, list[dict[str, Any]]]] = {c: {} for c in cohorts}
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_t20_worker,
        initargs=(str(LIVE_PATH), features, t20_exact_map, cls_exact_map, aux),
    ) as pool:
        futs = [pool.submit(_worker_t20_window, t) for t in tasks]
        for n_done, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            coh = r.get("cohort")
            if coh:
                for k, rows in r["rows_by_arm"].items():
                    rows_by_cohort[coh].setdefault(k, []).extend(rows)
            if n_done == len(tasks) or n_done % 20 == 0:
                elapsed = time.perf_counter() - t0
                eta = elapsed * (len(tasks) / n_done - 1.0)
                print(f"[{n_done}/{len(tasks)}] M3.06 逐键对照完成，累计 {elapsed:.1f}s，预计剩余 {max(eta, 0):.1f}s", flush=True)

    cohorts_doc = {coh: _summarize_cohort(rows_by_cohort[coh], seeds) for coh in cohorts}
    doc = {
        "seeds": list(seeds),
        "history": "H_36M_NONE_1M",
        "key_contract": "(match_id, market, line_quarters, bookmaker=bet365, direction) exact same-line paired; all 8 odds-derived features synced; missing aux kept NaN",
        "key_audit": key_audit,
        "quote_counts": {
            "t20": len(t20_quotes), "closing": len(closing_quotes),
            "paired": len(paired.pairs), "missing_closing": len(paired.missing_closing),
            "missing_t20": len(paired.missing_t20),
        },
        "age_seconds_by_market": age_stats,
        "dev_skew_residuals_by_market": res_summary,
        "cohorts": cohorts_doc,
        # 顶层 arms 指向主账 common_t20_only，方便下游脚本直接读取。
        "arms": cohorts_doc["common_t20_only"],
    }
    _dump(OUT_PATH, doc)
    print(f"[3/3] M3.06 逐键修复重跑完成，总耗时 {time.perf_counter()-t0:.1f}s，已写入 {OUT_PATH}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    _set_env()
    _set_below_normal_priority()
    run_m306(args.workers, audit_only=args.audit_only)


if __name__ == "__main__":
    main()
