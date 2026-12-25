"""M3 Batch 4-C (C00-C02) 本地 SQLite 历史 ticks 自然噪声、快照重建与实际水位变化分布审计。

严格只读打开 data/europe_football.sqlite3；仅审计 Dev 3 季（2023-24..2025-26）Big5 完赛比赛，
不接触 2026-27 压测季，不新增外部下载。
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data/europe_football.sqlite3"
PACK_DIR = ROOT / "output/v4/kaggle_research_pack"
OUT_DIR = ROOT / "artifacts/m3_batch4_ticks"

OFFSETS_MIN = (60, 45, 30, 25, 20, 15, 10, 0)  # 0 表示 J1（开球前最后一笔有效 tick）
INTERVALS_MIN = (1, 3, 5, 10)
MARKETS_2WAY = {
    "asian": ("goal", "home", "away"),
    "asian_half": ("goal", "home", "away"),
    "goalline": ("goal", "over", "under"),
    "goalline_half": ("goal", "over", "under"),
    "corner": ("corner", "over", "under"),
    "corner_half": ("corner", "over", "under"),
    "corner_asian": ("corner", "home", "away"),
    "cards": ("card", "over", "under"),
    "cards_asian": ("card", "home", "away"),
}


def log(msg: str) -> None:
    print(msg, flush=True)


def parse_ts_sec(raw: Any) -> float | None:
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def parse_ticks_for_market(ticks_json: str, kickoff_sec: float, side_a: str, side_b: str) -> list[tuple[float, float, float, float]]:
    """解析 5Dollar ticks_json -> [(ts_sec, line, hk_a, hk_b)]，按时间升序过滤开球前合法双边盘口。"""
    if not ticks_json:
        return []
    try:
        raw = json.loads(ticks_json)
    except ValueError:
        return []
    if isinstance(raw, dict):
        raw = raw.get("data", {}).get("ticks", []) if isinstance(raw.get("data"), dict) else raw.get("ticks", [])
    if not isinstance(raw, list):
        return []
    rows = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        ts = parse_ts_sec(item.get("recorded_at") or item.get("timestamp") or item.get("time"))
        if ts is None or ts >= kickoff_sec:
            continue
        ln = item.get("line")
        pa = item.get(side_a)
        pb = item.get(side_b)
        if ln is None or pa is None or pb is None:
            continue
        try:
            ln_f, pa_f, pb_f = float(ln), float(pa), float(pb)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(ln_f) and math.isfinite(pa_f) and math.isfinite(pb_f)):
            continue
        # 5Dollar ticks 为十进制赔率 (>1.0)，转港水 = decimal - 1.0
        if pa_f <= 1.0 or pb_f <= 1.0:
            continue
        rows.append((ts, ln_f, pa_f - 1.0, pb_f - 1.0))
    rows.sort(key=lambda x: x[0])
    return rows


def pct_summary(arr: np.ndarray) -> dict[str, float]:
    if len(arr) == 0:
        return {"n": 0}
    abs_a = np.abs(arr)
    return {
        "n": int(len(arr)),
        "mean_abs": float(abs_a.mean()),
        "p50": float(np.quantile(abs_a, 0.50)),
        "p75": float(np.quantile(abs_a, 0.75)),
        "p90": float(np.quantile(abs_a, 0.90)),
        "p95": float(np.quantile(abs_a, 0.95)),
        "p99": float(np.quantile(abs_a, 0.99)),
        "ge_001": float((abs_a >= 0.01 - 1e-9).mean()),
        "ge_002": float((abs_a >= 0.02 - 1e-9).mean()),
        "ge_003": float((abs_a >= 0.03 - 1e-9).mean()),
        "ge_005": float((abs_a >= 0.05 - 1e-9).mean()),
        "ge_010": float((abs_a >= 0.10 - 1e-9).mean()),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log("[1/4] 读取冻结 Dev 3 季 Big5 比赛列表（不含 2026-27）...")
    dev = pd.read_parquet(PACK_DIR / "big5_live_dev.parquet", columns=["match_id", "season", "league", "kickoff_utc"])
    dev["match_id"] = dev["match_id"].astype(np.int64)
    dev = dev.loc[dev["season"].isin(["2023-24", "2024-25", "2025-26"])].drop_duplicates("match_id").reset_index(drop=True)
    dev["ko_sec"] = pd.to_datetime(dev["kickoff_utc"], utc=True).astype("int64") / 1e9
    fix_map = {int(r.match_id): (float(r.ko_sec), str(r.season), str(r.league)) for r in dev.itertuples(index=False)}
    n_fixtures = len(fix_map)
    log(f"  Dev 3 季 Big5 完赛场次: {n_fixtures:,}")

    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)

    # C00 核查 odds_snapshots 覆盖（真实赛前采集表 vs 5Dollar 历史表）
    log("[2/4] 审计 odds_snapshots 真实赛前采集覆盖与 fixture_odds_history 索引统计...")
    snap_rows = con.execute(
        "SELECT season, COUNT(*), COUNT(DISTINCT fixture_id), MIN(collected_at), MAX(collected_at) "
        "FROM odds_snapshots GROUP BY season ORDER BY season"
    ).fetchall()
    odds_snap_audit = [
        {"season": r[0], "rows": int(r[1]), "fixtures": int(r[2]), "min_collected_at": r[3], "max_collected_at": r[4]}
        for r in snap_rows
    ]

    # 拉取 Dev 3 季 Big5 在 fixture_odds_history 中的记录（分批 IN 查询避免 SQL 过长）
    mids = sorted(fix_map.keys())
    mkt_list = sorted(MARKETS_2WAY.keys())
    hist_rows = []
    batch_size = 500
    for start in range(0, len(mids), batch_size):
        chunk = mids[start:start + batch_size]
        ph = ",".join("?" * len(chunk))
        mph = ",".join("?" * len(mkt_list))
        q = (
            f"SELECT fixture_id, market, bookmaker, ticks_json, tick_count, min_recorded_at, max_recorded_at, is_complete, fetched_at "
            f"FROM fixture_odds_history WHERE fixture_id IN ({ph}) AND market IN ({mph})"
        )
        hist_rows.extend(con.execute(q, (*chunk, *mkt_list)).fetchall())
    con.close()
    log(f"  共读取 Dev 3 季 Big5 历史 ticks 轨迹行: {len(hist_rows):,}（耗时 {time.perf_counter() - t0:.1f}s）")

    # 按 (fixture_id, market) 去重，优先 bet365
    best_rec: dict[tuple[int, str], tuple] = {}
    for row in hist_rows:
        fid, mkt, bm = int(row[0]), str(row[1]), str(row[2] or "").lower()
        key = (fid, mkt)
        if key not in best_rec or (bm == "bet365" and str(best_rec[key][2] or "").lower() != "bet365"):
            best_rec[key] = row

    log(f"[3/4] 解析逐笔 ticks 并重建 T-60..T-10 & J1 快照（唯一场-市场={len(best_rec):,}）...")
    t_parse = time.perf_counter()

    # 统计容器
    j1_lead_min: dict[str, list[float]] = {m: [] for m in mkt_list}  # 最后一笔 tick 距开球分钟数
    tick_counts: dict[str, list[int]] = {m: [] for m in mkt_list}
    parsed_counts: dict[str, int] = {m: 0 for m in mkt_list}
    zero_parsed_counts: dict[str, int] = {m: 0 for m in mkt_list}
    # 快照覆盖与相对 J1 / T-20 的漂移
    snap_cov: dict[int, dict[str, int]] = {off: {m: 0 for m in mkt_list} for off in OFFSETS_MIN}
    drift_vs_j1_same_line: dict[int, dict[str, list[float]]] = {off: {m: [] for m in mkt_list} for off in OFFSETS_MIN if off > 0}
    line_flip_vs_j1: dict[int, dict[str, list[int]]] = {off: {m: [] for m in mkt_list} for off in OFFSETS_MIN if off > 0}
    drift_vs_t20_same_line: dict[int, list[float]] = {off: [] for off in OFFSETS_MIN if off != 20}
    line_flip_vs_t20: dict[int, list[int]] = {off: [] for off in OFFSETS_MIN if off != 20}

    # C02 实际水位变化分布（相邻 tick & 1/3/5/10 分钟）
    adj_same_dhk: dict[str, list[float]] = {"all": [], "goal": [], "corner": [], "card": []}
    adj_same_pair: list[tuple[float, float]] = []  # (dhk_a, dhk_b)
    adj_line_flip = {"total": 0, "flipped": 0}
    interval_dhk: dict[int, dict[str, list[float]]] = {iv: {"all": [], "goal": [], "corner": [], "card": []} for iv in INTERVALS_MIN}
    interval_flip: dict[int, list[int]] = {iv: [] for iv in INTERVALS_MIN}

    # 跨市场 J1 同步时间差（同一场比赛 goal_line vs corner vs cards 最后一笔 tick 差值）
    fixture_j1_ts: dict[int, dict[str, float]] = {}
    # 落盘紧凑快照表（每场主要盘口在 T-60/T-20/T-10/J1 的状态，供后续延迟分析）
    snap_records = []

    processed = 0
    total_pairs = len(best_rec)
    for (fid, mkt), row in best_rec.items():
        processed += 1
        if processed % 10000 == 0:
            elapsed = time.perf_counter() - t_parse
            eta = elapsed / processed * (total_pairs - processed)
            log(f"  [{processed:,}/{total_pairs:,}] 解析进度 {100*processed/total_pairs:.1f}% | 耗时 {elapsed:.1f}s | 预计剩余 {eta:.1f}s")

        ko_sec, season, league = fix_map[fid]
        mcat, sa, sb = MARKETS_2WAY[mkt]
        ticks = parse_ticks_for_market(row[3], ko_sec, sa, sb)
        if not ticks:
            zero_parsed_counts[mkt] += 1
            continue
        parsed_counts[mkt] += 1
        tick_counts[mkt].append(len(ticks))
        j1_ts, j1_ln, j1_ha, j1_hb = ticks[-1]
        j1_lead_min[mkt].append((ko_sec - j1_ts) / 60.0)
        fixture_j1_ts.setdefault(fid, {})[mkt] = j1_ts

        # C01 重建各时点快照（as-of: recorded_at <= ko_sec - off*60）
        ts_arr = np.array([t[0] for t in ticks], dtype=np.float64)
        snaps: dict[int, tuple[float, float, float, float]] = {}
        for off in OFFSETS_MIN:
            cutoff = ko_sec - off * 60.0
            idx = int(np.searchsorted(ts_arr, cutoff, side="right")) - 1
            if idx >= 0:
                snaps[off] = ticks[idx]
                snap_cov[off][mkt] += 1

        # 相对 J1 漂移
        for off in OFFSETS_MIN:
            if off == 0 or off not in snaps:
                continue
            _, ln, ha, hb = snaps[off]
            flipped = int(abs(ln - j1_ln) > 1e-6)
            line_flip_vs_j1[off][mkt].append(flipped)
            if not flipped:
                drift_vs_j1_same_line[off][mkt].append(ha - j1_ha)
                drift_vs_j1_same_line[off][mkt].append(hb - j1_hb)

        # 相对 T-20 漂移
        if 20 in snaps:
            _, t20_ln, t20_ha, t20_hb = snaps[20]
            for off in OFFSETS_MIN:
                if off == 20 or off not in snaps:
                    continue
                _, ln, ha, hb = snaps[off]
                flipped = int(abs(ln - t20_ln) > 1e-6)
                line_flip_vs_t20[off].append(flipped)
                if not flipped:
                    drift_vs_t20_same_line[off].append(ha - t20_ha)
                    drift_vs_t20_same_line[off].append(hb - t20_hb)

        # C02 聚焦赛前 120 分钟内的真实水位波动（贴近实盘临场与早盘末尾）
        pre2h = [t for t in ticks if t[0] >= ko_sec - 7200.0]
        for i in range(1, len(pre2h)):
            adj_line_flip["total"] += 1
            if abs(pre2h[i][1] - pre2h[i - 1][1]) > 1e-6:
                adj_line_flip["flipped"] += 1
            else:
                da = pre2h[i][2] - pre2h[i - 1][2]
                db = pre2h[i][3] - pre2h[i - 1][3]
                if abs(da) > 1e-9 or abs(db) > 1e-9:
                    adj_same_dhk["all"].extend([da, db])
                    adj_same_dhk[mcat].extend([da, db])
                    adj_same_pair.append((da, db))

        # 1/3/5/10 分钟间隔变化（在 T-30..T-5 临场活跃窗口抽样，每场每市场取锚点 T-20 向后/向前）
        if 20 in snaps:
            t20_ts, t20_ln, t20_ha, t20_hb = snaps[20]
            for iv in INTERVALS_MIN:
                target_ts = ko_sec - (20 - iv) * 60.0
                idx_iv = int(np.searchsorted(ts_arr, target_ts, side="right")) - 1
                if idx_iv >= 0:
                    _, ln2, ha2, hb2 = ticks[idx_iv]
                    fl = int(abs(ln2 - t20_ln) > 1e-6)
                    interval_flip[iv].append(fl)
                    if not fl:
                        interval_dhk[iv]["all"].extend([ha2 - t20_ha, hb2 - t20_hb])
                        interval_dhk[iv][mcat].extend([ha2 - t20_ha, hb2 - t20_hb])

        # 保存核心盘口 T-60/T-30/T-20/T-10/J1 快照摘要
        if mkt in ("asian", "goalline", "corner", "cards"):
            rec = {"match_id": fid, "season": season, "league": league, "market": mkt, "mcat": mcat}
            for off in (60, 30, 20, 10, 0):
                lbl = "j1" if off == 0 else f"t{off}"
                if off in snaps:
                    rec[f"{lbl}_line"] = snaps[off][1]
                    rec[f"{lbl}_ha"] = snaps[off][2]
                    rec[f"{lbl}_hb"] = snaps[off][3]
                    rec[f"{lbl}_lead_min"] = (ko_sec - snaps[off][0]) / 60.0
            snap_records.append(rec)

    log(f"[4/4] 汇总统计并落盘结果...")
    # 跨市场 J1 同步时间差（分钟）
    sync_diffs = {"goal_vs_corner_min": [], "goal_vs_card_min": [], "corner_vs_card_min": []}
    for fid, ts_d in fixture_j1_ts.items():
        if "goalline" in ts_d and "corner" in ts_d:
            sync_diffs["goal_vs_corner_min"].append(abs(ts_d["goalline"] - ts_d["corner"]) / 60.0)
        if "goalline" in ts_d and "cards" in ts_d:
            sync_diffs["goal_vs_card_min"].append(abs(ts_d["goalline"] - ts_d["cards"]) / 60.0)
        if "corner" in ts_d and "cards" in ts_d:
            sync_diffs["corner_vs_card_min"].append(abs(ts_d["corner"] - ts_d["cards"]) / 60.0)

    # 双边报价变化相关性
    pair_arr = np.array(adj_same_pair, dtype=np.float64) if adj_same_pair else np.zeros((0, 2))
    two_side_corr = float(np.corrcoef(pair_arr[:, 0], pair_arr[:, 1])[0, 1]) if len(pair_arr) > 10 else float("nan")
    opposite_sign_rate = float(((pair_arr[:, 0] * pair_arr[:, 1]) < 0).mean()) if len(pair_arr) > 0 else float("nan")
    same_sign_rate = float(((pair_arr[:, 0] * pair_arr[:, 1]) > 0).mean()) if len(pair_arr) > 0 else float("nan")
    one_side_only_rate = float((((pair_arr[:, 0] == 0) ^ (pair_arr[:, 1] == 0))).mean()) if len(pair_arr) > 0 else float("nan")

    report = {
        "scope": {
            "seasons": ["2023-24", "2024-25", "2025-26"],
            "n_big5_fixtures": n_fixtures,
            "timing_contract_note": "fixture_odds_history uses source recorded_at (NOT verified available_at); T-20 snapshot reconstruction is PARTIAL_SOURCE_RECORDED_AT_PROXY, not true live collected_at.",
        },
        "c00_natural_noise_and_j1_audit": {
            "tick_parse_coverage": {
                m: {"market_rows": sum(1 for key in best_rec if key[1] == m),
                    "parsed_nonempty_rows": parsed_counts[m], "zero_parsed_rows": zero_parsed_counts[m]}
                for m in mkt_list
            },
            "odds_snapshots_real_collected_at": odds_snap_audit,
            "j1_lead_minutes_before_kickoff": {
                m: {
                    "n": len(v),
                    "p10": float(np.quantile(v, 0.10)) if v else None,
                    "p50": float(np.quantile(v, 0.50)) if v else None,
                    "p90": float(np.quantile(v, 0.90)) if v else None,
                    "mean": float(np.mean(v)) if v else None,
                    "median_tick_count": float(np.median(tick_counts[m])) if tick_counts[m] else None,
                }
                for m, v in j1_lead_min.items()
            },
            "cross_market_j1_sync_diff_min": {
                k: {
                    "n": len(v),
                    "p50": float(np.quantile(v, 0.50)) if v else None,
                    "p90": float(np.quantile(v, 0.90)) if v else None,
                    "p95": float(np.quantile(v, 0.95)) if v else None,
                    "gt_5min_rate": float((np.array(v) > 5.0).mean()) if v else None,
                }
                for k, v in sync_diffs.items()
            },
        },
        "c01_snapshot_reconstruction": {
            "coverage_by_offset_and_market": {
                f"T-{off}" if off > 0 else "J1": {
                    m: {"count": snap_cov[off][m], "rate": round(snap_cov[off][m] / n_fixtures, 4)}
                    for m in mkt_list
                }
                for off in OFFSETS_MIN
            },
            "vs_j1_by_offset": {
                f"T-{off}": {
                    "overall_same_line_drift": pct_summary(np.concatenate([np.array(v) for v in drift_vs_j1_same_line[off].values() if v])),
                    "overall_line_flip_rate": float(np.mean([x for v in line_flip_vs_j1[off].values() for x in v])),
                    "by_market_line_flip_rate": {m: float(np.mean(v)) if v else None for m, v in line_flip_vs_j1[off].items()},
                    "by_market_same_line_p90": {m: float(np.quantile(np.abs(v), 0.90)) if v else None for m, v in drift_vs_j1_same_line[off].items()},
                }
                for off in OFFSETS_MIN if off > 0
            },
            "vs_t20_by_offset": {
                f"T-{off}" if off > 0 else "J1": {
                    "same_line_drift": pct_summary(np.array(drift_vs_t20_same_line[off])),
                    "line_flip_rate": float(np.mean(line_flip_vs_t20[off])) if line_flip_vs_t20[off] else None,
                }
                for off in OFFSETS_MIN if off != 20
            },
        },
        "c02_real_water_change_distribution": {
            "adjacent_ticks_last_2h": {
                "total_transitions": adj_line_flip["total"],
                "line_flip_rate": float(adj_line_flip["flipped"] / max(1, adj_line_flip["total"])),
                "by_mcat": {k: pct_summary(np.array(v)) for k, v in adj_same_dhk.items()},
                "two_side_correlation": two_side_corr,
                "opposite_sign_rate": opposite_sign_rate,
                "same_sign_rate": same_sign_rate,
                "one_side_only_rate": one_side_only_rate,
            },
            "fixed_interval_from_t20": {
                f"{iv}m": {
                    "line_flip_rate": float(np.mean(interval_flip[iv])) if interval_flip[iv] else None,
                    "by_mcat": {k: pct_summary(np.array(v)) for k, v in interval_dhk[iv].items()},
                }
                for iv in INTERVALS_MIN
            },
        },
    }

    (OUT_DIR / "ticks_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8-sig")
    if snap_records:
        pd.DataFrame(snap_records).to_parquet(OUT_DIR / "ticks_snapshots_summary.parquet", index=False)
    log(f"全部完成！结果落盘于 {OUT_DIR}（总耗时 {time.perf_counter() - t0:.1f}s）")


if __name__ == "__main__":
    main()
