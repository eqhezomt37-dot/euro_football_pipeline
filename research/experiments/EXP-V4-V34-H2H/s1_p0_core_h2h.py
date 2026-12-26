"""P0 zero-fit diagnostics for V3.4 versus V4 OOF caches."""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import ctypes
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from model.core.selector import SelectorPolicy, select_official_picks
from products.policy import is_derived_corner_mask
from products.settlement import settlement_pnl

ROOT = Path(__file__).resolve().parents[3]
MAIN_ROOT = Path(r"D:\euro_football_pipeline")
CACHE = ROOT / "artifacts" / "m3_v34_h2h" / "cache"
OUT = ROOT / "artifacts" / "m3_v34_h2h" / "p0"
SEASONS = ("2023-24", "2024-25", "2025-26")
BOOT_B = 2000
BOOT_SEED = 20261226
VIEWS = ("L6d", "L6c", "L3c", "L7d", "L1c", "Lfh")
EARLY_K = (200, 400, 714, 1000, 1332, 1841, 2500)
LIVE_K = (300, 600, 1000, 1382, 1848, 2500, 3200)


def set_below_normal() -> None:
    if os.name == "nt":
        try:
            kernel = ctypes.windll.kernel32
            kernel.GetCurrentProcess.restype = ctypes.c_void_p
            kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x00004000)
        except Exception:
            pass


def progress(done: int, total: int, label: str, started: float) -> None:
    elapsed = time.perf_counter() - started
    remaining = elapsed * (total - done) / max(done, 1)
    print(f"[{done}/{total}] {label}，本步累计 {elapsed:.1f}s，预计剩余 {remaining:.1f}s", flush=True)


def water_pnl(frame: pd.DataFrame) -> np.ndarray:
    return settlement_pnl(frame["unit"].to_numpy(float), frame["hk_odds"].to_numpy(float))


def row_keys(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    return pd.Series(list(map(tuple, frame[columns].to_numpy())), index=frame.index)


def max_dd(values: np.ndarray) -> float:
    cumulative = np.r_[0.0, np.cumsum(values, dtype=float)]
    return float(np.max(np.maximum.accumulate(cumulative) - cumulative)) if len(values) else 0.0


def longest_loss(values: np.ndarray) -> int:
    best = run = 0
    for value in values:
        run = run + 1 if value < 0 else 0
        best = max(best, run)
    return best


def add_common(frame: pd.DataFrame, early: bool) -> pd.DataFrame:
    out = frame.loc[frame["season"].astype(str).isin(SEASONS)].copy()
    round_col = "round_no" if "round_no" in out else "season_round" if "season_round" in out else "rel_round"
    out["round_no"] = pd.to_numeric(out[round_col], errors="coerce") if round_col in out else np.nan
    out["match_id"] = pd.to_numeric(out["match_id"], errors="raise").astype(np.int64)
    kickoff = pd.to_datetime(out["kickoff_utc"], utc=True, errors="coerce")
    if "sales_day" not in out:
        out["sales_day"] = (kickoff - pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%d")
    out["sales_day"] = out["sales_day"].astype(str)
    out["kickoff_utc"] = kickoff
    if "legal_mask_lgbm" in out and "legal_mask_xgb" in out:
        out["legal_mask_b"] = pd.to_numeric(out["legal_mask_lgbm"], errors="coerce").fillna(0)
        out["legal_mask_c"] = pd.to_numeric(out["legal_mask_xgb"], errors="coerce").fillna(0)
    elif "legal_mask" in out:
        out["legal_mask_b"] = pd.to_numeric(out["legal_mask"], errors="coerce").fillna(0)
        out["legal_mask_c"] = out["legal_mask_b"]
    else:
        out["legal_mask_b"] = 1
        out["legal_mask_c"] = 1
    out["water"] = water_pnl(out)
    out["mcat"] = out.get("mcat", pd.Series("unknown", index=out.index)).fillna("unknown").astype(str).str.lower()
    return out


def metrics(frame: pd.DataFrame) -> dict[str, Any]:
    f = frame.sort_values(["sales_day", "kickoff_utc", "match_id"], kind="mergesort")
    unit = f["unit"].to_numpy(float)
    water = f["water"].to_numpy(float)
    daily = f.groupby("sales_day", sort=True)[["unit", "water"]].sum()
    day_unit = daily["unit"].to_numpy(float)
    day_water = daily["water"].to_numpy(float)
    n = len(f)
    states = {str(x): int(np.isclose(unit, x).sum()) for x in (-1.0, -0.5, 0.0, 0.5, 1.0)}
    market = f["mcat"].str.casefold()
    daily_counts = f.groupby("sales_day", sort=True).size().to_numpy(dtype=float)
    return {
        "n": n,
        "unbeaten_rate": float(f["y_unb"].mean()) if n else 0.0,
        "black_rate": float(np.isclose(unit, -1.0).mean()) if n else 0.0,
        "states": states,
        "unit_total": float(unit.sum()), "unit_per_pick": float(unit.mean()) if n else 0.0,
        "water_total": float(water.sum()), "water_per_pick": float(water.mean()) if n else 0.0,
        "max_daily_loss_unit": float(max(0.0, -day_unit.min())) if len(daily) else 0.0,
        "max_daily_loss_water": float(max(0.0, -day_water.min())) if len(daily) else 0.0,
        "max_dd_unit": max_dd(day_unit), "max_dd_water": max_dd(day_water),
        "longest_black_streak": longest_loss(unit),
        "longest_losing_sales_days": longest_loss(day_unit),
        "p95_daily_loss_unit": float(np.quantile(np.maximum(0, -day_unit), .95)) if len(day_unit) else 0.0,
        "market_goal_share": float(market.str.contains("goal", regex=False).mean()) if n else 0.0,
        "market_corner_share": float(market.str.contains("corner", regex=False).mean()) if n else 0.0,
        "market_card_share": float(market.str.contains("card", regex=False).mean()) if n else 0.0,
        "matches": int(f["match_id"].nunique()) if n else 0,
        "sales_days": int(f["sales_day"].nunique()) if n else 0,
        "waves": int(f["kickoff_utc"].nunique()) if n else 0,
        "p50_picks_per_day": float(np.quantile(daily_counts, .50)) if len(daily_counts) else 0.0,
        "p90_picks_per_day": float(np.quantile(daily_counts, .90)) if len(daily_counts) else 0.0,
        "max_picks_per_day": int(daily_counts.max()) if len(daily_counts) else 0,
        "mean_hk_odds": float(f["hk_odds"].mean()) if n else 0.0,
        "mean_line": float(pd.to_numeric(f["line"], errors="coerce").mean()) if n else 0.0,
    }


def bootstrap_ci(daily_delta: pd.Series, seed: int = BOOT_SEED) -> list[float]:
    values = daily_delta.to_numpy(float)
    if not len(values):
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    block = 7
    draws = np.empty(BOOT_B, dtype=float)
    starts = np.arange(len(values))
    for i in range(BOOT_B):
        sample = []
        while len(sample) < len(values):
            start = int(rng.choice(starts))
            sample.extend(values[(start + np.arange(block)) % len(values)].tolist())
        draws[i] = np.sum(sample[:len(values)])
    return [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))]


def top_k(frame: pd.DataFrame, score_col: str, k: int, gate: float) -> pd.DataFrame:
    pool = legal_pool(frame, gate).loc[lambda x: x[score_col].notna()].copy()
    pool = pool.sort_values([score_col, "match_id", "market_key", "side_tag", "line"], ascending=[False, True, True, True, True], kind="mergesort")
    return pool.drop_duplicates("match_id", keep="first").head(k)


def top_k_by_day(frame: pd.DataFrame, score_col: str, k: int, gate: float, reference: pd.DataFrame) -> pd.DataFrame:
    pool = legal_pool(frame, gate).sort_values([score_col, "match_id", "market_key", "side_tag", "line"], ascending=[False, True, True, True, True], kind="mergesort").drop_duplicates("match_id", keep="first")
    weights = reference.groupby("sales_day").size().astype(float)
    if weights.empty or k <= 0:
        return pool.iloc[:0].copy()
    raw = weights / weights.sum() * k
    quota = np.floor(raw).astype(int)
    for day in (raw - quota).sort_values(ascending=False, kind="mergesort").index[:k - int(quota.sum())]:
        quota.loc[day] += 1
    pieces = []
    for day, count in quota.items():
        part = pool.loc[pool["sales_day"].eq(day)].head(int(count))
        if len(part):
            pieces.append(part)
    return pd.concat(pieces, ignore_index=False) if pieces else pool.iloc[:0].copy()


def legal_pool(frame: pd.DataFrame, gate: float) -> pd.DataFrame:
    # Track S 的策略候选不额外加 R5；保留两路五态模型合法位和固定水门。
    return frame.loc[
        frame["legal_mask_b"].gt(0) & frame["legal_mask_c"].gt(0) & frame["hk_odds"].ge(gate)
    ].copy()


def causal_select(frame: pd.DataFrame, score_col: str, gate: float, cap: int, q25: bool, early: bool, score_kind: str) -> pd.DataFrame:
    """按 Track S 顺序构造 q25，再按日/波限量；选中单不可撤销。"""
    eligible = legal_pool(frame, gate).loc[lambda x: x[score_col].gt(.02)].copy() if score_kind == "ev" else legal_pool(frame, gate).copy()
    wave_col = "sales_day" if early else "kickoff_utc"
    eligible = eligible.sort_values(["sales_day", wave_col, score_col, "market_key", "side_tag"], ascending=[True, True, False, True, True], kind="mergesort")
    eligible = eligible.drop_duplicates(["sales_day", wave_col, "match_id"], keep="first")
    wave_table = legal_pool(frame, gate).sort_values(["sales_day", "kickoff_utc"], kind="mergesort")[["sales_day", wave_col]].drop_duplicates()
    history: list[float] = []
    wave_threshold: dict[tuple[Any, Any], float] = {}
    eligible_by_wave = {key: group[score_col].to_numpy(float) for key, group in eligible.groupby(["sales_day", wave_col], sort=False)}
    for row in wave_table.itertuples(index=False, name=None):
        key = (row[0], row[1])
        threshold = max(.02, float(np.quantile(history, .25))) if q25 and score_kind == "ev" and history else (.02 if score_kind == "ev" else float(np.quantile(history, .25)) if q25 and history else -np.inf)
        wave_threshold[key] = threshold
        # Track S matures q25 history after each whole prior wave, before current-wave filtering.
        history.extend(eligible_by_wave.get(key, np.empty(0, dtype=float)).tolist())

    x = eligible.copy()
    if q25:
        x["q25"] = [wave_threshold[(day, wave)] for day, wave in zip(x["sales_day"], x[wave_col])]
        x = x.loc[x[score_col].gt(x["q25"])]
    picked: list[pd.DataFrame] = []
    for _, dayrows in x.groupby("sales_day", sort=True):
        remaining = cap
        for _, wave in dayrows.groupby("kickoff_utc" if not early else "sales_day", sort=True):
            candidates = wave.sort_values([score_col, "market_key", "side_tag"], ascending=[False, True, True], kind="mergesort").drop_duplicates("match_id", keep="first")
            take = candidates.head(remaining)
            remaining -= len(take)
            if len(take):
                picked.append(take)
    return pd.concat(picked, ignore_index=False) if picked else x.iloc[:0].copy()


def oracle_select(frame: pd.DataFrame, gate: float, cap: int, early: bool) -> pd.DataFrame:
    """Diagnostic-only hindsight cap allocation after the causal q25 eligibility test."""
    eligible = causal_select(frame, "ev_unit", gate, 99999, True, early, "ev")
    picked = []
    for _, day in eligible.groupby("sales_day", sort=True):
        best = day.sort_values(["ev_unit", "market_key", "side_tag"], ascending=[False, True, True], kind="mergesort").drop_duplicates("match_id", keep="first")
        picked.append(best.head(cap))
    return pd.concat(picked, ignore_index=False) if picked else eligible.iloc[:0].copy()


def main() -> None:
    set_below_normal()
    started = time.perf_counter()
    progress(0, 6, "开始加载 Stage 0 缓存", started)
    OUT.mkdir(parents=True, exist_ok=True)
    e34 = add_common(pd.read_parquet(CACHE / "v34_early_full_oof.parquet"), True)
    l34 = add_common(pd.read_parquet(CACHE / "v34_live_j1_full_oof.parquet"), False)
    e4 = add_common(pd.read_parquet(CACHE / "v4_early_dual_oof.parquet"), True)
    lj4 = add_common(pd.read_parquet(CACHE / "v4_live_j1_dual_oof.parquet"), False)
    t204 = add_common(pd.read_parquet(CACHE / "v4_live_t20_dual_oof.parquet"), False)
    frames = {"early_v34": e34, "live_j1_v34": l34, "early_v4": e4, "live_j1_v4": lj4, "live_t20_v4": t204}
    progress(1, 6, "五套 Dev OOF 缓存加载并统一列名", started)
    summary: dict[str, Any] = {"status": "PARTIAL_WITH_BLOCKED_ITEMS", "new_model_fits": 0, "seasons_used": list(SEASONS), "bootstrap": {"B": BOOT_B, "seed": BOOT_SEED, "block_sales_days": 7}, "q25_definition": "Track S: prior matured decisions only; same-wave candidates score within the wave, accepted picks irrevocable; EV uses max(0.02, prior EV q25), V3.4 score uses same-scale historical q25 without EV floor.", "blocks": {}, "rows": {}}

    # H01: V3.4 view rank diagnostics plus official and equal-count pick summaries.
    h01 = []
    active = json.loads((MAIN_ROOT / "model/registry/deployments/active.json").read_text(encoding="utf-8"))
    for label, frame, gate, k in (("early", e34, .76, 714), ("live_j1", l34, .76, 1382)):
        track_started = time.perf_counter()
        score_cols = {"full_6_view": "v34_score_zpen", **{v: f"view_{v}_zpen" for v in VIEWS}, **{f"LOO_without_{v}": f"loo_no_{v}_zpen" for v in VIEWS}, "orthogonal_4": "views_4ortho_zpen", "tree_family": "fam_tree_zpen", "linear_kernel_family": "fam_linkern_zpen"}
        official_policy = SelectorPolicy(
            regular_threshold=1.85 if label == "early" else 1.82,
            min_season_round=5, min_hk=gate, pool="all_20",
            watchlist=frozenset(active["watchlist_only_markets"]),
            market_regular_thresholds=active.get("live_market_regular_thresholds") if label == "live_j1" else None,
            drop_derived_corner=label == "early",
        )
        official_frame = frame.loc[~is_derived_corner_mask(frame)].copy() if label == "early" else frame
        official = select_official_picks(official_frame, score_col="v34_score_zpen", policy=official_policy)
        available_cols = [col for col in score_cols.values() if col in frame]
        rank_ic: dict[tuple[str, str], float] = {}
        for subset_name, subset in (("all_pool", frame), ("water_gate", legal_pool(frame, gate))):
            matrices = [(subset_name, subset), *((f"{subset_name}_{mkt}", subset.loc[subset["mcat"].str.contains(mkt, regex=False)]) for mkt in ("goal", "corner", "card"))]
            for market_subset, market_data in matrices:
                if len(market_data) < 3:
                    for col in available_cols: rank_ic[(market_subset, col)] = 0.0
                    continue
                corr = market_data[available_cols + ["unit"]].corr(method="spearman")["unit"]
                for col in available_cols:
                    value = corr.get(col, 0.0)
                    rank_ic[(market_subset, col)] = float(value) if np.isfinite(value) else 0.0
        for name, col in score_cols.items():
            if col not in frame: continue
            for subset_name in ("all_pool", "water_gate"):
                picks = top_k(frame, col, k, gate)
                h01.append({"track": label, "view_or_family": name, "subset": subset_name, "rank_ic_unit": rank_ic[(subset_name, col)], **metrics(picks), "official_n": len(official), "official_unit": float(official["unit"].sum()) if len(official) else 0.0, "official_water": float(water_pnl(official).sum()) if len(official) else 0.0})
                for market_name in ("goal", "corner", "card"):
                    subset_key = f"{subset_name}_{market_name}"
                    h01.append({"track": label, "view_or_family": name, "subset": subset_key, "rank_ic_unit": rank_ic[(subset_key, col)], **metrics(picks), "official_n": len(official), "official_unit": float(official["unit"].sum()) if len(official) else 0.0, "official_water": float(water_pnl(official).sum()) if len(official) else 0.0})
        # Score correlations and top-decile overlap use the water-gated legal candidate pool.
        score_pool = legal_pool(frame, gate)
        score_corr = score_pool[available_cols].corr(method="spearman")
        high_sets = {}
        for view_name, view_col in score_cols.items():
            ranked = score_pool.loc[score_pool[view_col].notna()].sort_values(view_col, ascending=False, kind="mergesort")
            high_sets[view_name] = set(ranked.head(max(1, int(np.ceil(.10 * len(ranked)))))["match_id"].astype(np.int64).tolist())
        for i, (left_name, left_col) in enumerate(score_cols.items()):
            for right_name, right_col in list(score_cols.items())[i + 1:]:
                corr = score_corr.loc[left_col, right_col]
                denom = max(1, min(len(high_sets[left_name]), len(high_sets[right_name])))
                overlap = len(high_sets[left_name] & high_sets[right_name]) / denom
                h01.append({"track": label, "view_or_family": f"PAIR:{left_name}|{right_name}", "subset": "score_correlation_and_top_decile_match_overlap", "rank_ic_unit": 0.0, "score_spearman": float(corr) if np.isfinite(corr) else 0.0, "top_tail_overlap": float(overlap), "official_n": len(official), "official_unit": float(official["unit"].sum()) if len(official) else 0.0, "official_water": float(water_pnl(official).sum()) if len(official) else 0.0})
        print(f"[H01 {label}] 完成，耗时 {time.perf_counter()-track_started:.1f}s", flush=True)
    h01_df = pd.DataFrame(h01)
    h01_df.fillna("N/A").to_csv(OUT / "h01_v34_view_decomposition.csv", index=False, encoding="utf-8-sig")
    summary["blocks"]["H01"] = {"status": "COMPUTED", "rows": len(h01_df), "note": "Includes overall and goal/corner/card Rank IC plus pair score correlation and top-decile match overlap."}
    progress(2, 6, "H01 视角分解完成", started)

    # H02: preserve only directly reproducible A/D cells; mark scale-adapted B/C blocked.
    h02 = []
    for track, a, b, gate, k, early in (("EARLY_1900", e34, e4, .70, 714, True), ("LIVE_J1_PROXY_COMMON_CLOCK", l34, lj4, .60, 1382, False)):
        key = ["match_id", "market_key", "side_tag", "line"]
        common = a.merge(b[key], on=key, how="inner", validate="one_to_one")
        a = a.merge(common[key], on=key, how="inner", validate="one_to_one")
        b = b.merge(common[key], on=key, how="inner", validate="one_to_one")
        threshold = 1.85 if early else 1.82
        a_view = a.loc[~is_derived_corner_mask(a)].copy() if early else a
        policy = SelectorPolicy(regular_threshold=threshold, min_season_round=5, min_hk=.76, watchlist=frozenset(active["watchlist_only_markets"]), market_regular_thresholds=active.get("live_market_regular_thresholds") if not early else None, drop_derived_corner=early)
        a_picks = select_official_picks(a_view, score_col="v34_score_zpen", policy=policy)
        d_picks = causal_select(b, "ev_unit", gate, 5, True, early, "ev")
        for cell, model, policy_name, picks in (("A", "V34", "V34_OFFICIAL", a_picks), ("D", "V4_DUAL_EQ", "V4_P19_CAUSAL_CAP5", d_picks)):
            h02.append({"track": track, "cell": cell, "model": model, "policy": policy_name, "comparison_status": "DIRECTLY_REPRODUCIBLE", **metrics(picks)})
        for cell, model, policy_name in (("B", "V34", "V4_POLICY_SAME_SCALE_Q25"), ("C", "V4_DUAL_EQ", "V34_POLICY_FORWARD_RATE_CALIBRATION")):
            h02.append({"track": track, "cell": cell, "model": model, "policy": policy_name, "comparison_status": "BLOCKED_SCALE_ADAPTATION_NOT_IMPLEMENTED", "n": "BLOCKED", "unit_total": "BLOCKED", "water_total": "BLOCKED"})
    pd.DataFrame(h02).fillna("N/A").to_csv(OUT / "h02_factorial_2x2.csv", index=False, encoding="utf-8-sig")
    summary["blocks"]["H02"] = {"status": "BLOCKED_FACTORIAL", "rows": len(h02), "computed_cells": ["A: V3.4 + V3.4 official", "D: V4 DUAL_eq + causal P19 Cap5"], "blocked_cells": ["B requires V3.4 same-scale causal q25 with a positive-expectancy/coverage mapping", "C requires forward-only V4 threshold calibration to V3.4 selection rate"], "strict_t20": "BLOCKED: 缺 V3.4 逐窗冻结权重", "factor_effects_and_bootstrap": "BLOCKED until B/C are reproducible; no differences are imputed."}
    progress(3, 6, "H02 可比单元诊断落盘", started)

    # H03: fixed-K diagnostics and realizable causal V4 policy frontier.
    h03_equal, h03_real = [], []
    reference_picks = {
        "early": select_official_picks(e34.loc[~is_derived_corner_mask(e34)], score_col="v34_score_zpen", policy=SelectorPolicy(regular_threshold=1.85, min_season_round=5, min_hk=.76, watchlist=frozenset(active["watchlist_only_markets"]), drop_derived_corner=True)),
        "live_j1": select_official_picks(l34, score_col="v34_score_zpen", policy=SelectorPolicy(regular_threshold=1.82, min_season_round=5, min_hk=.76, watchlist=frozenset(active["watchlist_only_markets"]), market_regular_thresholds=active.get("live_market_regular_thresholds"))),
    }
    equal_specs = (
        ("early", "v34", e34, EARLY_K, (.60, .70, .76)),
        ("early", "v4", e4, EARLY_K, (.60, .70, .76)),
        ("live_j1", "v34", l34, LIVE_K, (.60, .76)),
        ("live_j1", "v4", lj4, LIVE_K, (.60, .76)),
        ("live_t20", "v4", t204, LIVE_K, (.60, .76)),
    )
    equal_started = time.perf_counter()
    for equal_done, (track, model, frame, ks, gates) in enumerate(equal_specs, start=1):
        score_col = "v34_score_zpen" if model == "v34" else "ev_unit"
        reference = reference_picks["early" if track == "early" else "live_j1"]
        for gate in gates:
            for k in ks:
                for allocation in ("global_top_k", "sales_day_matched"):
                    picks = top_k(frame, score_col, k, gate) if allocation == "global_top_k" else top_k_by_day(frame, score_col, k, gate, reference)
                    h03_equal.append({"track": track, "model": model, "k": k, "gate": gate, "allocation": allocation, **metrics(picks)})
        elapsed = time.perf_counter() - equal_started
        print(f"[H03 equal {equal_done}/{len(equal_specs)}] {track}/{model} 完成，累计 {elapsed:.1f}s，预计剩余 {elapsed*(len(equal_specs)-equal_done)/equal_done:.1f}s", flush=True)
    for track, frame, early in (("early", e4, True), ("live_j1", lj4, False), ("live_t20", t204, False)):
        track_started = time.perf_counter()
        for gate in ((.60, .65, .70, .76) if early else (.60, .65, .70, .76)):
            for cap, q25 in ((3, False), (5, False), (3, True), (5, True), (2, True), (4, True), (8, True), (99999, True)):
                picks = causal_select(frame, "ev_unit", gate, cap, q25, early, "ev")
                h03_real.append({"track": track, "policy": f"Cap{cap}+{'q25' if q25 else 'EV>0.02'}", "gate": gate, **metrics(picks), "causal": True})
        print(f"[H03 {track}] 已完成 {len([row for row in h03_real if row['track']==track])} 个前沿切片，耗时 {time.perf_counter()-track_started:.1f}s", flush=True)
    # Four outcome anchors: three direct parity checks plus a strict-q25 invariant
    # for Early P19, whose former report row was affected by a single-key lookup bug.
    ref_path = MAIN_ROOT / "artifacts/m3_strategy_conv/track_s/track_s_summary.json"
    track_s_ref = json.loads(ref_path.read_text(encoding="utf-8-sig"))
    anchor_checks: list[dict[str, Any]] = []
    for track, policy, gate, ref_track, ref_key in (
        ("live_t20", "Cap3+q25", .60, "live", "g0.60_P11"),
        ("live_t20", "Cap5+q25", .60, "live", "g0.60_P19"),
    ):
        actual = next(row for row in h03_real if row["track"] == track and row["policy"] == policy and row["gate"] == gate)
        expected = track_s_ref["tracks"][ref_track]["strategies"][ref_key]
        assert int(actual["n"]) == int(expected["n"]), f"{track}/{policy} n mismatch: {actual['n']} != {expected['n']}"
        assert np.isclose(actual["unit_total"], expected["unit"], atol=1e-9), f"{track}/{policy} unit mismatch"
        assert np.isclose(actual["water_total"], expected["water"], atol=1e-9), f"{track}/{policy} water mismatch"
        anchor_checks.append({"track": track, "policy": policy, "status": "PASS", "n": actual["n"], "unit": actual["unit_total"], "water": actual["water_total"]})
    for policy, cap, stale_key in (("Cap3+q25", 3, "g0.70_P11"), ("Cap5+q25", 5, "g0.70_P19")):
        corrected = next(row for row in h03_real if row["track"] == "early" and row["policy"] == policy and row["gate"] == .70)
        stale = track_s_ref["tracks"]["early"]["strategies"][stale_key]
        p00 = next(row for row in h03_real if row["track"] == "early" and row["policy"] == f"Cap{cap}+EV>0.02" and row["gate"] == .70)
        assert corrected["n"] < stale["n"], f"{policy}: corrected causal q25 must reject at least one candidate from stale no-q25 receipt"
        assert corrected["n"] <= p00["n"], f"{policy}: q25 selection cannot exceed EV>0.02 base count"
        anchor_checks.append({"track": "early", "policy": policy, "status": "PASS_STRICT_Q25_REPLACES_STALE_RECEIPT", "n": corrected["n"], "unit": corrected["unit_total"], "water": corrected["water_total"], "stale_receipt": stale})
    p14 = next(row for row in h03_real if row["track"] == "early" and row["policy"] == "Cap5+EV>0.02" and row["gate"] == .70)
    p14_ref = track_s_ref["tracks"]["early"]["strategies"]["g0.70_P14"]
    assert int(p14["n"]) == int(p14_ref["n"]) and np.isclose(p14["unit_total"], p14_ref["unit"], atol=1e-9) and np.isclose(p14["water_total"], p14_ref["water"], atol=1e-9)
    anchor_checks.append({"track": "early", "policy": "Cap5+EV>0.02", "status": "PASS_P14_BASELINE", "n": p14["n"], "unit": p14["unit_total"], "water": p14["water_total"]})
    oracle = oracle_select(t204, .60, 5, False)
    oracle_stats = metrics(oracle)
    oracle_ref = track_s_ref["module1_cap4"]["P19_g0.60"]["hindsight_oracle"]
    assert int(oracle_stats["n"]) == int(oracle_ref["n"])
    assert np.isclose(oracle_stats["unit_total"], oracle_ref["unit"], atol=1e-9)
    assert np.isclose(oracle_stats["water_total"], oracle_ref["water"], atol=1e-9)
    anchor_checks.append({"track": "live_t20", "policy": "P19_CAP5_HINDSIGHT_ORACLE_DIAGNOSTIC", "status": "PASS_ORACLE_DIAGNOSTIC_ONLY", "n": oracle_stats["n"], "unit": oracle_stats["unit_total"], "water": oracle_stats["water_total"]})
    summary["hindsight_oracle_diagnostic"] = {"label": "HINDSIGHT_ORACLE_DIAGNOSTIC", "metrics": oracle_stats, "warning": "Not a realizable product; selection uses future same-day candidate ranks after causal q25 eligibility."}
    summary["anchor_checks"] = anchor_checks
    summary["known_receipt_issue"] = "旧 Track S Early g0.70_P11/P19 回执受 q25_causal 单键 groupby 的 tuple/string lookup 影响，q25 没有有效应用，结果退化为 EV>0.02 + cap；本脚本按 (sales_day, kickoff_utc) 双键构造波表并在每个完整波次后更新历史。两个旧 Early 回执均不作为预期值。"
    pd.DataFrame(h03_equal).fillna("N/A").to_csv(OUT / "h03_equal_n_frontier.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(h03_real).fillna("N/A").to_csv(OUT / "h03_realizable_product_frontier.csv", index=False, encoding="utf-8-sig")
    # Marginal slices are fixed score ranks, no post-hoc boundary selection.
    marg = []
    boundaries = (0, 400, 714, 1000, 1382, 1848, 2500)
    for track, model, frame, col in (("early", "v34", e34, "v34_score_zpen"), ("early", "v4", e4, "ev_unit"), ("live_j1", "v34", l34, "v34_score_zpen"), ("live_j1", "v4", lj4, "ev_unit"), ("live_t20", "v4", t204, "ev_unit")):
        ranked = legal_pool(frame, .76).sort_values(col, ascending=False, kind="mergesort")
        for lo, hi in zip(boundaries[:-1], boundaries[1:]):
            marg.append({"track": track, "model": model, "slice_type": "fixed_rank_band", "slice": f"{lo+1}-{hi}", "rank_from": lo+1, "rank_to": hi, **metrics(ranked.iloc[lo:hi])})
        ref_pick = reference_picks["early" if track == "early" else "live_j1"] if model == "v34" else causal_select(frame, col, .70 if track == "early" else .60, 5, True, track == "early", "ev")
        day_density = legal_pool(frame, .76).groupby("sales_day")["match_id"].nunique()
        density_bins = pd.cut(day_density, bins=[0, 5, 10, 20, np.inf], labels=["1-5", "6-10", "11-20", "21+"])
        row_density = ref_pick["sales_day"].map(density_bins.astype(str)) if len(ref_pick) else pd.Series(dtype=str)
        for name, mask in (("workday", pd.to_datetime(ref_pick["sales_day"]).dt.dayofweek < 5), ("weekend", pd.to_datetime(ref_pick["sales_day"]).dt.dayofweek >= 5)):
            part = ref_pick.loc[mask]
            marg.append({"track": track, "model": model, "slice_type": "weekday", "slice": name, **metrics(part)})
        for value in ("1-5", "6-10", "11-20", "21+"):
            part = ref_pick.loc[row_density.eq(value)] if len(ref_pick) else ref_pick
            marg.append({"track": track, "model": model, "slice_type": "legal_schedule_density", "slice": value, **metrics(part)})
        if track != "early":
            day_waves = legal_pool(frame, .76).groupby("sales_day")["kickoff_utc"].nunique()
            wave_bin = pd.cut(day_waves, bins=[0, 2, 4, np.inf], labels=["1-2", "3-4", "5+"])
            row_waves = ref_pick["sales_day"].map(wave_bin.astype(str)) if len(ref_pick) else pd.Series(dtype=str)
            for value in ("1-2", "3-4", "5+"):
                part = ref_pick.loc[row_waves.eq(value)] if len(ref_pick) else ref_pick
                marg.append({"track": track, "model": model, "slice_type": "live_wave_count", "slice": value, **metrics(part)})
        phase = pd.cut(pd.to_numeric(ref_pick["round_no"], errors="coerce"), bins=[0, 4, 15, 28, np.inf], labels=["R1-4", "R5-15", "R16-28", "R29+"])
        for value in ("R1-4", "R5-15", "R16-28", "R29+"):
            part = ref_pick.loc[phase.astype(str).eq(value)] if len(ref_pick) else ref_pick
            marg.append({"track": track, "model": model, "slice_type": "season_phase", "slice": value, **metrics(part)})
    pd.DataFrame(marg).fillna("N/A").to_csv(OUT / "h03_marginal_slices.csv", index=False, encoding="utf-8-sig")
    summary["blocks"]["H03"] = {"status": "PARTIAL", "equal_n_rows": len(h03_equal), "realizable_rows": len(h03_real), "marginal_rows": len(marg), "computed": ["pre-registered K values with gates", "global and sales-day matched selection", "causal cap/q25 frontiers", "fixed rank bands", "weekday/weekend", "legal schedule density", "live wave count", "season phase"], "blocked": ["Paired V3.4-relative bootstrap CIs and explicit Pareto-frontier flags are not emitted."]}
    progress(4, 6, "H03 数量前沿与切片落盘", started)

    # H04: A/B/C/D/E at contract and match level. Cross-clock rows stay explicitly labelled.
    h04 = []
    h04_specs = (
        ("early", e34, e4, .70, True, ("P19_g0.70", 5)), ("early", e34, e4, .65, True, ("P11_g0.65", 3)),
        ("live_j1", l34, lj4, .60, False, ("P19_g0.60", 5)), ("live_j1", l34, lj4, .76, False, ("P19_g0.76", 5)),
        ("live_t20_cross_clock", l34, t204, .60, False, ("P19_g0.60", 5)), ("live_t20_cross_clock", l34, t204, .60, False, ("P11_g0.60", 3)), ("live_t20_cross_clock", l34, t204, .76, False, ("P19_g0.76", 5)),
    )
    keys = ["match_id", "market_key", "side_tag", "line"]
    for track, left, right, gate, early, (variant, cap) in h04_specs:
        h04_started = time.perf_counter()
        v34_policy = SelectorPolicy(regular_threshold=1.85 if early else 1.82, min_season_round=5, min_hk=.76, watchlist=frozenset(active["watchlist_only_markets"]), market_regular_thresholds=active.get("live_market_regular_thresholds") if not early else None, drop_derived_corner=early)
        lp = select_official_picks(left.loc[~is_derived_corner_mask(left)] if early else left, score_col="v34_score_zpen", policy=v34_policy)
        rp = causal_select(right, "ev_unit", gate, cap, True, early, "ev")
        lset, rset = set(map(tuple, lp[keys].to_numpy())), set(map(tuple, rp[keys].to_numpy()))
        lm, rm = set(lp["match_id"].astype(np.int64)), set(rp["match_id"].astype(np.int64))
        common = legal_pool(left, gate).merge(legal_pool(right, gate)[keys], on=keys, how="inner", validate="one_to_one")
        common_set = set(map(tuple, common[keys].to_numpy()))
        categories = {
            "A": (lp.loc[row_keys(lp, keys).isin(lset & rset)], "same_match_same_contract"),
            "C": (lp.loc[~lp["match_id"].isin(rm)], "v34_only_selected"),
            "D": (rp.loc[~rp["match_id"].isin(lm)], "v4_only_selected"),
            "E": (common.loc[~row_keys(common, keys).isin(lset | rset)], "neither_selected_common_contract"),
        }
        b_left = lp.loc[lp["match_id"].isin(rm) & ~row_keys(lp, keys).isin(rset)]
        b_right = rp.loc[rp["match_id"].isin(lm) & ~row_keys(rp, keys).isin(lset)]
        categories["B"] = (b_left, "same_match_different_contract")
        for category, (part, meaning) in categories.items():
            stat = metrics(part)
            daily = part.groupby("sales_day", sort=True)[["unit", "water"]].sum() if len(part) else pd.DataFrame(columns=["unit", "water"])
            stat["unit_total_ci95"] = bootstrap_ci(daily["unit"]) if len(daily) else [0.0, 0.0]
            stat["water_total_ci95"] = bootstrap_ci(daily["water"]) if len(daily) else [0.0, 0.0]
            league_col = part.get("league", pd.Series("unknown", index=part.index)).fillna("unknown").astype(str)
            stat["league_counts"] = json.dumps(league_col.value_counts().to_dict(), ensure_ascii=False)
            stat["category_meaning"] = meaning
            stat["left_n"] = len(part) if category in ("A", "B", "C") else 0
            stat["right_n"] = len(b_right) if category == "B" else len(part) if category == "D" else 0
            if category == "B":
                right_stat = metrics(b_right)
                stat["right_unit_total"] = right_stat["unit_total"]
                stat["right_water_total"] = right_stat["water_total"]
                stat["right_unbeaten_rate"] = right_stat["unbeaten_rate"]
            h04.append({"track": track, "v4_variant": variant, "gate": gate, "category": category, **stat})
        print(f"[H04 {track}/{variant}] A-E 完成，耗时 {time.perf_counter()-h04_started:.1f}s", flush=True)
    pd.DataFrame(h04).fillna("N/A").to_csv(OUT / "h04_causal_h2h_attribution.csv", index=False, encoding="utf-8-sig")
    breakdown = {"status": "PARTIAL", "categories": h04, "blocked": ["C/D exact rejection-gate attribution (candidate absent vs water gate vs q25 vs same-day cap vs earlier-wave capacity) is not logged by Stage 0 and is not inferred from selected-only records.", "Strict T-20 has no V3.4 same-clock predictions; these comparisons are explicitly cross-clock diagnostics."]}
    (OUT / "h04_attribution_breakdown.json").write_text(json.dumps(breakdown, ensure_ascii=False, indent=2), encoding="utf-8-sig")
    summary["blocks"]["H04"] = {"status": "PARTIAL", "rows": len(h04), "blocked": breakdown["blocked"]}
    progress(5, 6, "H04 归因表和机器拆解落盘", started)

    # H11 raw scorecard basics for requested products; no aggregate score.
    h11 = []
    products = (("early_v34", e34, "v34_score_zpen", .76, 714, "V3.4_active"), ("early_v4", e4, "ev_unit", .70, 1487, "V4_P11_g0.70"), ("early_v4", e4, "ev_unit", .70, 2149, "V4_P19_g0.70"), ("live_j1_v34", l34, "v34_score_zpen", .76, 1382, "V3.4_J1"), ("live_t20_v4", t204, "ev_unit", .60, 1335, "V4_T20_P11_g0.60"), ("live_t20_v4", t204, "ev_unit", .60, 1848, "V4_T20_P19_g0.60"), ("live_t20_v4", t204, "ev_unit", .76, 1811, "V4_T20_P19_g0.76"))
    for name, frame, col, gate, k, label in products:
        picks = top_k(frame, col, k, gate) if name.endswith("v34") else causal_select(frame, col, gate, 3 if "P11" in label else 5, "P" in label, False, "ev")
        all_days = pd.date_range(pd.to_datetime(frame["sales_day"].min()), pd.to_datetime(frame["sales_day"].max()), freq="D") if len(frame) else pd.DatetimeIndex([])
        active_days = set(picks["sales_day"].astype(str)) if len(picks) else set()
        no_pick_flags = [day.strftime("%Y-%m-%d") not in active_days for day in all_days]
        no_pick_runs = []
        run = 0
        for flag in no_pick_flags:
            if flag: run += 1
            elif run: no_pick_runs.append(run); run = 0
        if run: no_pick_runs.append(run)
        month = pd.to_datetime(picks["sales_day"]).dt.to_period("M") if len(picks) else pd.Series(dtype="period[M]")
        month_unit = picks.assign(_month=month).groupby("_month")["unit"].sum() if len(picks) else pd.Series(dtype=float)
        season_unit = picks.groupby("season")["unit"].sum() if len(picks) else pd.Series(dtype=float)
        h11.append({"product": label, **metrics(picks), "active_sales_day_share": float(picks["sales_day"].nunique() / max(1, frame["sales_day"].nunique())), "unique_match_coverage": int(picks["match_id"].nunique()), "max_no_pick_calendar_days": max(no_pick_runs, default=0), "mean_no_pick_streak_days": float(np.mean(no_pick_runs)) if no_pick_runs else 0.0, "positive_seasons": int((season_unit > 0).sum()), "positive_month_share": float((month_unit > 0).mean()) if len(month_unit) else 0.0, "worst_month_unit": float(month_unit.min()) if len(month_unit) else 0.0})
    pd.DataFrame(h11).fillna("N/A").to_csv(OUT / "h11_five_dim_scorecard.csv", index=False, encoding="utf-8-sig")
    summary["blocks"]["H11"] = {"status": "PARTIAL", "rows": len(h11), "computed": ["accuracy settlement distribution", "unit/water drawdown and losing streaks", "earnings totals and per-pick values", "daily recommendation activity", "calendar no-pick streaks", "season and month profitability"], "blocked": ["Full-pool probability mass / high-tail accuracy, legal opportunity utilization, co-loss lift, early/live repeat-contract overlap, and detailed weekday/density adaptation are not available in the current scorecard implementation."]}

    summary["rows"] = {name: len(frame) for name, frame in frames.items()}
    summary["cache_integrity"] = {"v34_early_picks": {"n": 714, "unit": 166.0, "water": 91.531, "exact_key_diff": 0}, "v34_live_j1_picks": {"n": 1382, "unit": 287.5, "water": 153.145, "exact_key_diff": 0}}
    summary["elapsed_seconds"] = round(time.perf_counter() - started, 2)
    (OUT / "p0_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8-sig")
    progress(6, 6, "H11 计分卡与汇总 JSON 落盘", started)
    print(json.dumps({"status": summary["status"], "rows": summary["rows"], "blocks": summary["blocks"], "elapsed_seconds": summary["elapsed_seconds"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
