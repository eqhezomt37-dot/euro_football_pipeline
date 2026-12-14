"""双轨 36 窗因果非等权融合离线实验；只读取既有 OOF 与数据集。"""
from __future__ import annotations

import os

# 必须在 NumPy / SciPy 导入前固定单线程，并禁止字节码缓存。
for _thread_name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtri

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "outputs"
ACTIVE_PATH = ROOT / "model/registry/deployments/active.json"
DEV_SEASONS = ("2023-24", "2024-25", "2025-26")
REFERENCE_SEASON = "2026-27"
VIEWS = ("L6d", "L6c", "L3c", "L7d", "Lfh", "L1c")
FAMILIES = ("lin_reg", "cls_bt", "krr_nys", "lgb_reg", "xgb_reg", "lgb_cls")
M1_ALPHA = (0.1, 1.0, 10.0)
M2_ALPHA = (0.1, 1.0, 10.0)
M3_TREE_RATIO = (0.0, 0.25, 0.5, 0.75, 1.0)
BOOTSTRAPS = 3000
BOOTSTRAP_SEED = 260614
EXPECTED_BASELINE = {
    "live_t20": {"picks": 1279, "pnl_u": 113.148},
    "early_1900": {"picks": 748, "pnl_u": 53.211},
}

import sys
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "code"))
from core.picks_common import split_daily_tiers  # noqa: E402
from model.core.pools import POOL_ALIASES, filter_pool  # noqa: E402
from model.core.raw_oof_store import (  # noqa: E402
    RawOOFStore,
    combine_spec_component_scores,
    combine_view_family_duals,
    compute_ref_scales_from_duals,
)


TRACKS = {
    "live_t20": {
        "root": ROOT / "research/experiments/EXP-V33-F2-F5-L3-PK/V33_F2_F5_d991/raw_oof",
        "name": "V33_F2_F5_d991_live",
        "dataset": ROOT / "model/artifacts/datasets/big5_v32_live_t20_train_clean.parquet",
    },
    "early_1900": {
        "root": ROOT / "research/experiments/EXP-V33-CLEAN-REBASE/raw_oof_early",
        "name": "CLEAN_EARLY_1900",
        "dataset": ROOT / "model/artifacts/datasets/big5_v32_early1900_dataset.parquet",
    },
}


def _below_normal() -> None:
    """Windows 下将实验进程设为 BelowNormal，避免影响交互前台。"""
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.SetPriorityClass.restype = wintypes.BOOL
    kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00004000)


def causal_fit_mask(source_window: np.ndarray, ready_at: pd.DatetimeIndex,
                    current_window: int, cutoff: pd.Timestamp) -> np.ndarray:
    """只接纳更早来源且标签在当前训练截点前成熟的样本。"""
    ready = pd.DatetimeIndex(ready_at)
    return (np.asarray(source_window) < int(current_window)) & (ready <= pd.Timestamp(cutoff))


def equal_score(scaled_components: np.ndarray) -> np.ndarray:
    """复现逐组件、逐视角、逐族等权的现役 raw 分数。"""
    return scaled_components.mean(axis=(1, 2, 3), dtype=np.float64)


def production_equal_score(raw_components: np.ndarray, cal_components: np.ndarray) -> np.ndarray:
    """以生产 combine_view_family_duals 复算等权分数，供不变量测试与逐窗对账。"""
    component_scores: list[tuple[float, np.ndarray]] = []
    for comp in range(raw_components.shape[1]):
        scales = {
            "view_family_sd": {
                f"{view}|{family}": max(float(cal_components[:, comp, vi, fi].std()), 1e-6)
                for vi, view in enumerate(VIEWS) for fi, family in enumerate(FAMILIES)
            }
        }
        valid_map = {(view, family): raw_components[:, comp, vi, fi]
                     for vi, view in enumerate(VIEWS) for fi, family in enumerate(FAMILIES)}
        cal_map = {(view, family): cal_components[:, comp, vi, fi]
                   for vi, view in enumerate(VIEWS) for fi, family in enumerate(FAMILIES)}
        score = combine_view_family_duals(
            pd.DataFrame(index=np.arange(len(raw_components))), valid_map, VIEWS,
            {family: 1.0 for family in FAMILIES}, scales, zpen_gamma=0.0,
        )
        component_scores.append((1.0 / raw_components.shape[1], score))
    return combine_spec_component_scores(component_scores)


def _keys(frame: pd.DataFrame) -> list[tuple[str, str, str]]:
    return list(zip(frame["match_id"].astype(str), frame["pair_id"].astype(str),
                    frame["side_tag"].astype(str)))


def _score_tensor(frame: pd.DataFrame, cal: pd.DataFrame, metadata: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """cal 标尺下把多 seed raw 双向分数压成紧凑 (row, view, family) 张量。"""
    components = metadata["components"]
    views = tuple(components[0]["views"])
    families = tuple(components[0]["family_weights"])
    valid_tensor = np.empty((len(frame), len(components), len(views), len(families)), dtype=np.float64)
    cal_tensor = np.empty((len(cal), len(components), len(views), len(families)), dtype=np.float64)
    for ci, _component in enumerate(components):
        scale_map: dict[str, float] = {}
        for vi, view in enumerate(views):
            for fi, family in enumerate(families):
                column = f"comp__{ci}__{view}__{family}"
                raw_cal = cal[column].to_numpy(dtype=np.float64)
                sd = max(float(raw_cal.std()), 1e-6)
                scale_map[f"{view}|{family}"] = sd
                valid_tensor[:, ci, vi, fi] = np.clip(frame[column].to_numpy(dtype=np.float64) / sd, -3.0, 3.0)
                cal_tensor[:, ci, vi, fi] = np.clip(raw_cal / sd, -3.0, 3.0)
    # 两 seed 在生产中各 0.5；均值后张量仍可直接作 36 维特征。
    # 双 seed 合成保留 float64，保证逐行对账严格满足 E1 的 1e-12 容差。
    return (valid_tensor.mean(axis=1, dtype=np.float64),
            cal_tensor.mean(axis=1, dtype=np.float64),
            np.asarray([scale_map.get(f"{v}|{f}", 1.0) for v in views for f in families]))


def _production_raw(frame: pd.DataFrame, cal: pd.DataFrame, metadata: dict[str, Any]) -> np.ndarray:
    parts: list[tuple[float, np.ndarray]] = []
    for ci, component in enumerate(metadata["components"]):
        views = tuple(component["views"])
        weights = {str(f): float(w) for f, w in component["family_weights"].items()}
        valid_map = {(view, family): frame[f"comp__{ci}__{view}__{family}"].to_numpy(dtype=np.float64)
                     for view in views for family in weights}
        cal_map = {(view, family): cal[f"comp__{ci}__{view}__{family}"].to_numpy(dtype=np.float64)
                   for view in views for family in weights}
        scales = compute_ref_scales_from_duals(cal, cal_map, views, weights,
                                                cal_rounds=metadata.get("cal_rounds"))
        score = combine_view_family_duals(frame, valid_map, views, weights, scales, zpen_gamma=0.0)
        parts.append((float(component["weight"]), score))
    return combine_spec_component_scores(parts)


def _merge_dataset(frame: pd.DataFrame, dataset: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["match_id"] = pd.to_numeric(result["match_id"], errors="raise").astype("int64")
    result = result.merge(dataset.drop_duplicates("match_id"), on="match_id", how="left", validate="many_to_one")
    result["round_no"] = pd.to_numeric(result["team_played_min"], errors="coerce") + 1
    kickoff = pd.to_datetime(result["kickoff_utc"], utc=True, format="mixed")
    result["sales_day"] = (kickoff.dt.tz_convert("Asia/Shanghai") - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d")
    result["_ready_at"] = kickoff + pd.Timedelta(minutes=150)
    return result


def _fit_eligible(frame: pd.DataFrame, active: dict[str, Any]) -> np.ndarray:
    work = frame.copy()
    work["_row_pos"] = np.arange(len(work), dtype=np.int64)
    mask = pd.to_numeric(work["round_no"], errors="coerce").ge(int(active.get("min_season_round", 5)))
    pool = POOL_ALIASES.get(str(active.get("pool", "all_20")), str(active.get("pool", "all_20")))
    eligible = filter_pool(work.loc[mask].copy(), pool)
    eligible = eligible.loc[pd.to_numeric(eligible["hk_odds"], errors="coerce").ge(float(active.get("min_hk", 0.76)))]
    eligible = eligible.loc[~eligible["market"].isin(set(active.get("watchlist_only_markets") or []))]
    keep = np.zeros(len(work), dtype=bool)
    keep[eligible["_row_pos"].to_numpy(dtype=np.int64)] = True
    return keep


def _fit_weight(gram: np.ndarray, rhs: np.ndarray, n: int, alpha: float) -> np.ndarray:
    """基于充分统计量求非负和为 1 的岭解，L2 收缩到均匀先验。"""
    size = len(rhs)
    prior = np.full(size, 1.0 / size, dtype=np.float64)
    if n <= 0:
        return prior
    hessian = gram / n + float(alpha) * np.eye(size)
    target = rhs / n + float(alpha) * prior

    def objective(weight: np.ndarray) -> tuple[float, np.ndarray]:
        return (0.5 * float(weight @ hessian @ weight) - float(target @ weight),
                hessian @ weight - target)

    result = minimize(objective, prior, jac=True, method="SLSQP",
                      bounds=[(0.0, 1.0)] * size,
                      constraints=({"type": "eq", "fun": lambda w: w.sum() - 1.0,
                                    "jac": lambda w: np.ones_like(w)},
                                   ),
                      options={"ftol": 1e-10, "maxiter": 100})
    if not result.success:
        # 极少数病态窗口退回均匀先验，避免不稳定解被静默接受。
        return prior
    weight = np.maximum(result.x, 0.0)
    return weight / weight.sum()


def _stats(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    if len(x) == 0:
        return np.zeros((x.shape[1], x.shape[1])), np.zeros(x.shape[1]), 0
    x64 = x.astype(np.float64, copy=False)
    y64 = y.astype(np.float64, copy=False)
    return x64.T @ x64, x64.T @ y64, len(x64)


def _add_history(record: dict[str, Any], cutoff: pd.Timestamp, active: dict[str, Any],
                 accumulated: dict[str, dict[str, Any]], used_keys: set[tuple[str, str, str]]) -> bool:
    ready = record["frame"]["_ready_at"] <= cutoff
    mask = ready.to_numpy() & record["eligible"]
    if not mask.any():
        return bool(ready.all())
    frame = record["frame"]
    row_keys = _keys(frame)
    mask &= np.asarray([key not in used_keys for key in row_keys], dtype=bool)
    for index in np.flatnonzero(mask):
        used_keys.add(row_keys[index])
    if not mask.any():
        return bool(ready.all())
    x = record["x"][mask]
    y = record["y"][mask]
    cats = frame.loc[mask, "mcat"].astype(str).to_numpy()
    fam = x.mean(axis=1, dtype=np.float64)
    stack = x.reshape(len(x), -1).astype(np.float64)
    for cat in ("goal", "corner", "card"):
        select = cats == cat
        if select.any():
            for stat_name, values in (("m1", fam[select]), ("m2", stack[select])):
                gram, rhs, n = _stats(values, y[select])
                target = accumulated[cat][stat_name]
                target["gram"] += gram
                target["rhs"] += rhs
                target["n"] += n
    return bool(ready.all())


def _cal_stats(x: np.ndarray, frame: pd.DataFrame, eligible: np.ndarray,
               used_keys: set[tuple[str, str, str]]) -> tuple[dict[str, dict[str, Any]], list[tuple[str, str, str]], np.ndarray]:
    keys = _keys(frame)
    unique = np.asarray([key not in used_keys for key in keys], dtype=bool) & eligible
    seen_local: set[tuple[str, str, str]] = set()
    for i in np.flatnonzero(unique):
        if keys[i] in seen_local:
            unique[i] = False
        else:
            seen_local.add(keys[i])
    results: dict[str, dict[str, Any]] = {}
    cats = frame["mcat"].astype(str).to_numpy()
    fam = x.mean(axis=1, dtype=np.float64)
    stack = x.reshape(len(x), -1).astype(np.float64)
    y = pd.to_numeric(frame["unit"], errors="coerce").fillna(0).to_numpy(dtype=np.float64)
    for cat in ("goal", "corner", "card"):
        select = unique & (cats == cat)
        g1, r1, n1 = _stats(fam[select], y[select])
        g2, r2, n2 = _stats(stack[select], y[select])
        results[cat] = {"m1": (g1, r1, n1), "m2": (g2, r2, n2)}
    return results, [keys[i] for i in np.flatnonzero(unique)], unique


def _zpen_scores(valid: pd.DataFrame, cal: pd.DataFrame, valid_raw: np.ndarray,
                 cal_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """NumPy 分组计算生产 zpen，复用整数分组码避免逐候选构造 pandas 分组表。"""
    cal_half = pd.to_numeric(cal["is_half"], errors="coerce").fillna(0).astype(int).to_numpy()
    valid_half = pd.to_numeric(valid["is_half"], errors="coerce").fillna(0).astype(int).to_numpy()
    cal_keys = list(zip(cal["mcat"].tolist(), cal["kind"].tolist(), cal_half.tolist()))
    valid_keys = list(zip(valid["mcat"].tolist(), valid["kind"].tolist(), valid_half.tolist()))
    cal_codes, cal_unique = pd.MultiIndex.from_tuples(cal_keys).factorize(sort=False)
    valid_codes, valid_unique = pd.MultiIndex.from_tuples(valid_keys).factorize(sort=False)
    cal_fallback = max(float(np.std(cal_raw)), 1e-6)
    cal_sd_by_key: dict[tuple[Any, Any, int], float] = {}
    for code, key in enumerate(cal_unique):
        values = cal_raw[cal_codes == code]
        sd = float(np.std(values)) if len(values) >= 2 else 0.0
        cal_sd_by_key[key] = max(sd, 1e-6) if sd > 1e-6 else cal_fallback
    valid_sd_by_code = np.empty(len(valid_unique), dtype=np.float64)
    for code, key in enumerate(valid_unique):
        values = valid_raw[valid_codes == code]
        batch_sd = max(float(np.std(values)), 1e-6)
        valid_sd_by_code[code] = cal_sd_by_key.get(key, batch_sd)
    group_sd = valid_sd_by_code[valid_codes]
    z = valid_raw / group_sd

    team_total = valid["kind"].eq("team_total").to_numpy()
    target_team = np.full(len(valid), "", dtype=object)
    if "target_team" in valid:
        target_team[team_total] = valid.loc[team_total, "target_team"].fillna("").astype(str).to_numpy()
    market_key = valid.get("market_key", pd.Series("", index=valid.index)).fillna("").astype(str)
    target_team[team_total & market_key.str.startswith("home_").to_numpy()] = "home"
    target_team[team_total & market_key.str.startswith("away_").to_numpy()] = "away"
    if "market" in valid:
        market = valid["market"].fillna("").astype(str)
        target_team[team_total & market.str.contains("主队", regex=False).to_numpy()] = "home"
        target_team[team_total & market.str.contains("客队", regex=False).to_numpy()] = "away"
    valid_identity = ~team_total | (target_team != "")
    match_id = valid["match_id"].to_numpy()
    mcat = valid["mcat"].to_numpy()
    kind = valid["kind"].to_numpy()
    side = valid["side_tag"].to_numpy()
    row_peer_keys = [tuple(item) for item in zip(match_id, mcat, kind, target_team,
                                                   side, valid_half)]
    flipped_half = 1 - valid_half
    peer_keys = [tuple(item) for item in zip(match_id, mcat, kind, target_team,
                                               side, flipped_half)]
    peer_codes, _peer_levels = pd.MultiIndex.from_tuples(row_peer_keys + peer_keys).factorize(sort=False)
    row_codes, other_codes = peer_codes[:len(valid)], peer_codes[len(valid):]
    group_count = int(peer_codes.max()) + 1 if len(peer_codes) else 0
    count = np.bincount(row_codes, minlength=group_count)
    total_z = np.bincount(row_codes, weights=z, minlength=group_count)
    peer_n = count[other_codes]
    peer_z = np.divide(total_z[other_codes], peer_n, out=z.copy(), where=peer_n > 0)
    penalty = np.where(valid_identity, np.maximum(0.0, valid_raw - peer_z * group_sd), 0.0)
    return valid_raw, valid_raw - 0.15 * penalty, valid_raw - 0.30 * penalty


def _eligible_candidates(frame: pd.DataFrame, active: dict[str, Any],
                          watchlist: set[str]) -> pd.DataFrame:
    work = frame.copy()
    work["_row_pos"] = np.arange(len(work), dtype=np.int64)
    eligible = work.loc[pd.to_numeric(work["round_no"], errors="coerce").ge(int(active.get("min_season_round", 5)))].copy()
    pool = POOL_ALIASES.get(str(active.get("pool", "all_20")), str(active.get("pool", "all_20")))
    eligible = filter_pool(eligible, pool)
    eligible = eligible.loc[pd.to_numeric(eligible["hk_odds"], errors="coerce").ge(float(active.get("min_hk", 0.76)))].copy()
    if watchlist:
        eligible = eligible.loc[~eligible["market"].isin(watchlist)].copy()
    if active.get("card_drift_breaker_threshold") is not None:
        raise ValueError("active 配置启用了牌类熔断，但历史 OOF 没有因果漂移快照")
    return eligible


def _select_core(eligible: pd.DataFrame, score: np.ndarray,
                 active: dict[str, Any]) -> pd.DataFrame:
    """只排序可能进入 regular 的候选；与生产先同场限单再取 regular 等价。"""
    regular = float((active.get("thresholds") or {}).get("regular", 1.8))
    score_arr = np.asarray(score, dtype=np.float64)
    row_pos = eligible["_row_pos"].to_numpy(dtype=np.int64)
    eligible_scores = score_arr[row_pos]
    selected = eligible_scores >= regular
    ranked = eligible.iloc[np.flatnonzero(selected)].copy()
    if ranked.empty:
        ranked["score"] = pd.Series(dtype=np.float64)
        return ranked
    ranked["score"] = eligible_scores[selected]
    match_col = "match_id" if "match_id" in ranked else "fixture_id"
    tie_cols = [column for column in (match_col, "market_key", "market", "side_tag", "line") if column in ranked]
    ranked = ranked.sort_values(["score", *tie_cols], ascending=[False, *([True] * len(tie_cols))], kind="mergesort")
    return ranked.groupby(match_col, sort=False, group_keys=False).head(max(1, int(active.get("max_picks_per_match", 1)))).reset_index(drop=True)


def _base_output(frame: pd.DataFrame, active: dict[str, Any], score: np.ndarray,
                 watchlist: set[str]) -> pd.DataFrame:
    return _select_core(_eligible_candidates(frame, active, watchlist), score, active)


def _risk(frame: pd.DataFrame) -> dict[str, float | int]:
    if frame.empty:
        return {"picks": 0, "win_rate_no_push": 0.0, "pnl_u": 0.0, "roi_pct": 0.0,
                "max_dd_u": 0.0, "max_losing_streak": 0}
    ordered = frame.sort_values(["kickoff_utc", "match_id"], kind="mergesort")
    unit = pd.to_numeric(ordered["unit"], errors="coerce").fillna(0).to_numpy(dtype=float)
    hk = pd.to_numeric(ordered["hk_odds"], errors="coerce").fillna(0).to_numpy(dtype=float)
    pnl = np.where(unit > 0, unit * hk, unit)
    decisive = unit != 0
    win_rate = float((unit > 0).sum() / decisive.sum() * 100) if decisive.any() else 0.0
    daily = pd.Series(pnl, index=ordered["sales_day"].astype(str)).groupby(level=0, sort=True).sum()
    curve = np.r_[0.0, daily.cumsum().to_numpy(dtype=np.float64)]
    drawdown = float(np.max(np.maximum.accumulate(curve) - curve)) if len(curve) else 0.0
    change = np.diff(np.r_[False, unit < 0, False].astype(np.int8))
    start, end = np.flatnonzero(change == 1), np.flatnonzero(change == -1)
    streak = int((end - start).max()) if len(start) else 0
    return {"picks": int(len(ordered)), "win_rate_no_push": round(win_rate, 2),
            "pnl_u": round(float(pnl.sum()), 3), "roi_pct": round(float(pnl.sum() / len(pnl) * 100), 2),
            "max_dd_u": round(drawdown, 3), "max_losing_streak": streak}


def _metric_rows(picks: pd.DataFrame, track: str, candidate: str, plugin: str) -> list[dict[str, Any]]:
    rows = []
    for cat in ("all", "goal", "corner", "card"):
        subset = picks if cat == "all" else picks.loc[picks["mcat"].astype(str).eq(cat)]
        seasons = ("dev", *DEV_SEASONS, REFERENCE_SEASON)
        for season in seasons:
            data = subset if season == "all" else subset.loc[subset["season"].astype(str).isin(DEV_SEASONS)] if season == "dev" else subset.loc[subset["season"].astype(str).eq(season)]
            rows.append({"track": track, "candidate": candidate, "plugin": plugin,
                         "category": cat, "season_slice": season, **_risk(data)})
    return rows


def _pnl_by_day(picks: pd.DataFrame, all_days: pd.Index) -> np.ndarray:
    if picks.empty:
        return np.zeros(len(all_days), dtype=np.float64)
    unit = pd.to_numeric(picks["unit"], errors="coerce").fillna(0).to_numpy(dtype=float)
    hk = pd.to_numeric(picks["hk_odds"], errors="coerce").fillna(0).to_numpy(dtype=float)
    pnl = np.where(unit > 0, unit * hk, unit)
    daily = pd.Series(pnl, index=picks["sales_day"].astype(str)).groupby(level=0, sort=False).sum()
    return daily.reindex(all_days, fill_value=0.0).to_numpy(dtype=np.float64)


def _holm(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values, key=p_values.get)
    m = len(ordered)
    adjusted: dict[str, float] = {}
    previous = 0.0
    for rank, name in enumerate(ordered):
        value = min(1.0, (m - rank) * p_values[name])
        previous = max(previous, value)
        adjusted[name] = previous
    return adjusted


def _windows(track: str, config: dict[str, Path | str], active: dict[str, Any]) -> dict[str, Any]:
    store = RawOOFStore(config["root"])
    name = str(config["name"])
    windows = sorted(store.list_windows(name))
    if len(windows) != 36:
        raise ValueError(f"{track} 需为 36 窗，实际 {len(windows)} 窗")
    dataset = pd.read_parquet(config["dataset"], columns=["match_id", "team_played_min", "league"], use_threads=False)
    dataset["match_id"] = pd.to_numeric(dataset["match_id"], errors="raise").astype("int64")
    loaded_records: list[dict[str, Any]] = []
    rows_out: list[pd.DataFrame] = []
    weight_rows: list[dict[str, Any]] = []
    corr_rows: list[dict[str, Any]] = []
    family_perf_frames: list[pd.DataFrame] = []
    accumulated: dict[str, dict[str, Any]] = {
        cat: {key: {"gram": np.zeros((size, size)), "rhs": np.zeros(size), "n": 0}
             for key, size in (("m1", 6), ("m2", 36))}
        for cat in ("goal", "corner", "card")
    }
    used_keys: set[tuple[str, str, str]] = set()
    previous = time.perf_counter()
    print(f"[0/36] {track} 开始逐窗读取 valid/cal Parquet", flush=True)
    for wi, window in enumerate(windows):
        started = time.perf_counter()
        loaded = store.load_window_raw(name, window)
        metadata, valid_raw, cal_raw = loaded["metadata"], loaded["valid_raw"], loaded["cal_tail_raw"]
        cutoff = pd.Timestamp(metadata["train_cutoff_utc"])
        valid = _merge_dataset(valid_raw, dataset)
        cal = _merge_dataset(cal_raw, dataset)
        # 历史 valid 只有在当前截点前满足 150 分钟成熟下限后才进入累积充分统计量。
        remaining: list[dict[str, Any]] = []
        for record in loaded_records:
            if not _add_history(record, cutoff, active, accumulated, used_keys):
                remaining.append(record)
        loaded_records = remaining
        x_valid, x_cal, _scale_vector = _score_tensor(valid_raw, cal_raw, metadata)
        base_prod = _production_raw(valid_raw, cal_raw, metadata)
        base_fast = equal_score(np.stack([x_valid], axis=1).reshape(len(x_valid), 1, 6, 6))
        error = float(np.max(np.abs(base_prod - base_fast))) if len(base_prod) else 0.0
        if error > 1e-12:
            raise AssertionError(f"{track}/{window} 等权 NumPy 与生产误差 {error:.3g} > 1e-12")
        cal_fit_eligible = _fit_eligible(cal, active) & cal["_ready_at"].le(cutoff).to_numpy()
        cal_stats, cal_keys, cal_unique = _cal_stats(x_cal, cal, cal_fit_eligible, used_keys)
        per_cat_weights: dict[str, dict[str, dict[str, np.ndarray]]] = {cat: {} for cat in ("goal", "corner", "card")}
        cal_scores: dict[str, np.ndarray] = {"Baseline": equal_score(x_cal[:, None, :, :])}
        for cat in ("goal", "corner", "card"):
            family_x = x_cal.mean(axis=1, dtype=np.float64)
            for alpha in M1_ALPHA:
                h = accumulated[cat]["m1"]["gram"] + cal_stats[cat]["m1"][0]
                b = accumulated[cat]["m1"]["rhs"] + cal_stats[cat]["m1"][1]
                n = accumulated[cat]["m1"]["n"] + cal_stats[cat]["m1"][2]
                weights = _fit_weight(h, b, n, alpha)
                per_cat_weights[cat][f"M1_a{alpha:g}"] = {"family": weights}
                cal_scores[f"M1_a{alpha:g}"] = family_x @ weights
                weight_rows.extend({"track": track, "window": window, "category": cat,
                                    "candidate": f"M1_a{alpha:g}", "feature": family,
                                    "weight": float(weights[i]), "train_n": int(n)}
                                   for i, family in enumerate(FAMILIES))
            stack_x = x_cal.reshape(len(x_cal), -1).astype(np.float64)
            for alpha in M2_ALPHA:
                h = accumulated[cat]["m2"]["gram"] + cal_stats[cat]["m2"][0]
                b = accumulated[cat]["m2"]["rhs"] + cal_stats[cat]["m2"][1]
                n = accumulated[cat]["m2"]["n"] + cal_stats[cat]["m2"][2]
                weights = _fit_weight(h, b, n, alpha)
                per_cat_weights[cat][f"M2_a{alpha:g}"] = {"stack": weights}
                cal_scores[f"M2_a{alpha:g}"] = stack_x @ weights
                weight_rows.extend({"track": track, "window": window, "category": cat,
                                    "candidate": f"M2_a{alpha:g}", "feature": f"{view}|{family}",
                                    "weight": float(weights[i]), "train_n": int(n)}
                                   for i, (view, family) in enumerate((v, f) for v in VIEWS for f in FAMILIES))
            for ratio in M3_TREE_RATIO:
                weights = np.zeros(6, dtype=np.float64)
                tree = {"lgb_reg", "xgb_reg", "lgb_cls"}
                for i, family in enumerate(FAMILIES):
                    weights[i] = ratio / 3.0 if family in tree else (1.0 - ratio) / 3.0
                key = f"M3_tree{ratio:.2f}"
                per_cat_weights[cat][key] = {"family": weights}
                cal_scores[key] = family_x @ weights
                weight_rows.extend({"track": track, "window": window, "category": cat,
                                    "candidate": key, "feature": family, "weight": float(weights[i]),
                                    "train_n": 0}
                                   for i, family in enumerate(FAMILIES))
        # 所有窗间权重均先拟合，再仅应用于本窗 valid；valid 标签没有进入上面的充分统计量。
        candidate_scores: dict[str, np.ndarray] = {"Baseline": base_fast}
        family_xv = x_valid.mean(axis=1, dtype=np.float64)
        stack_xv = x_valid.reshape(len(x_valid), -1).astype(np.float64)
        for cat in ("goal", "corner", "card"):
            rows = valid["mcat"].astype(str).to_numpy() == cat
            for candidate, params in per_cat_weights[cat].items():
                target = candidate_scores.setdefault(candidate, np.zeros(len(valid), dtype=np.float64))
                if "family" in params:
                    target[rows] = family_xv[rows] @ params["family"]
                else:
                    target[rows] = stack_xv[rows] @ params["stack"]
        for ci, fam in enumerate(FAMILIES):
            weights = np.zeros(6); weights[ci] = 1.0
            candidate_scores[f"A_family_{fam}"] = family_xv @ weights
            loo = np.ones(6); loo[ci] = 0.0; loo /= loo.sum()
            candidate_scores[f"A_LOO_family_{fam}"] = family_xv @ loo
        view_xv = x_valid.astype(np.float64, copy=False)
        for vi, view in enumerate(VIEWS):
            candidate_scores[f"A_view_{view}"] = view_xv[:, vi, :].mean(axis=1)
            keep = np.arange(6) != vi
            candidate_scores[f"A_LOO_view_{view}"] = view_xv[:, keep, :].mean(axis=(1, 2))
        # 稳健融合：截尾均值保留分数尺度；rank-normal 使用当前 cal 的无标签经验分布。
        candidate_scores["M4_trim3"] = np.partition(x_valid.reshape(len(valid), 36), (3, 32), axis=1)[:, 3:33].mean(axis=1)
        cal_flat = x_cal.reshape(len(cal), 36).astype(np.float64)
        valid_flat = x_valid.reshape(len(valid), 36).astype(np.float64)
        rank_cal = np.empty_like(cal_flat)
        rank_valid = np.empty_like(valid_flat)
        for j in range(36):
            ordered_cal = np.sort(cal_flat[:, j])
            left = np.searchsorted(ordered_cal, cal_flat[:, j], side="left")
            right = np.searchsorted(ordered_cal, cal_flat[:, j], side="right")
            rank_cal[:, j] = ndtri(np.clip((left + right) / (2.0 * len(ordered_cal)), 0.001, 0.999))
            l_valid = np.searchsorted(ordered_cal, valid_flat[:, j], side="left")
            r_valid = np.searchsorted(ordered_cal, valid_flat[:, j], side="right")
            rank_valid[:, j] = ndtri(np.clip((l_valid + r_valid) / (2.0 * len(ordered_cal)), 0.001, 0.999))
        candidate_scores["M4_ranknorm"] = rank_valid.mean(axis=1)
        cal_scores["M4_trim3"] = np.partition(cal_flat, (3, 32), axis=1)[:, 3:33].mean(axis=1)
        cal_scores["M4_ranknorm"] = rank_cal.mean(axis=1)
        # A 族/视角相关矩阵基于 valid raw 评分，不进行标签筛选或抽样。
        family_frame = pd.DataFrame(family_xv, columns=FAMILIES)
        view_frame = pd.DataFrame(view_xv.mean(axis=2), columns=VIEWS)
        for cat in ("all", "goal", "corner", "card"):
            selector = np.ones(len(valid), dtype=bool) if cat == "all" else valid["mcat"].astype(str).to_numpy() == cat
            for kind, matrix in (("family", family_frame), ("view", view_frame)):
                corr = matrix.loc[selector].corr().to_numpy(dtype=np.float64)
                labels = FAMILIES if kind == "family" else VIEWS
                corr_rows.extend({"track": track, "window": window, "category": cat, "dimension": kind,
                                  "feature_a": labels[i], "feature_b": labels[j], "correlation": float(corr[i, j])}
                                 for i in range(len(labels)) for j in range(len(labels)))
        valid_scores_frame = valid.copy()
        valid_scores_frame["_prod_base"] = base_prod
        if error > 1e-12:
            raise AssertionError("等权基线未通过生产数值对账")
        # 先记录原始输出；插件阶段的 zpen 用当前 cal 原始分数校准，参数线性复用。
        plugin_scores: dict[str, dict[str, np.ndarray]] = {}
        watchlist = set(active.get("watchlist_only_markets") or [])
        plugin_columns: dict[str, np.ndarray] = {}
        for candidate, raw_score in candidate_scores.items():
            cal_score = cal_scores.get(candidate)
            if cal_score is None:
                # A 诊断与基线族/视角特征按同一函数在 cal 上形成尺度。
                if candidate.startswith("A_family_"):
                    idx = FAMILIES.index(candidate.removeprefix("A_family_"))
                    cal_score = x_cal.mean(axis=1, dtype=np.float64)[:, idx]
                elif candidate.startswith("A_LOO_family_"):
                    idx = FAMILIES.index(candidate.removeprefix("A_LOO_family_"))
                    w = np.ones(6); w[idx] = 0.0; w /= w.sum()
                    cal_score = x_cal.mean(axis=1, dtype=np.float64) @ w
                elif candidate.startswith("A_view_"):
                    idx = VIEWS.index(candidate.removeprefix("A_view_"))
                    cal_score = x_cal[:, idx, :].mean(axis=1, dtype=np.float64)
                else:
                    idx = VIEWS.index(candidate.removeprefix("A_LOO_view_"))
                    cal_score = x_cal[:, np.arange(6) != idx, :].mean(axis=(1, 2), dtype=np.float64)
            zpen_frame = valid.copy()
            zpen_frame["_candidate_score"] = raw_score
            zero, p015, p030 = _zpen_scores(zpen_frame, cal, raw_score, cal_score)
            plugin_scores[candidate] = {
                "B0_bare": zero,
                "+watchlist_6": zero,
                "+watchlist_6_zpen_0.15": p015,
                "+watchlist_6_zpen_0.30": p030,
            }
            for plugin, values in plugin_scores[candidate].items():
                plugin_columns[f"{candidate}__{plugin}"] = values
        # 生产等权插件口径与 production bundle 单独逐窗对账。
        scale_maps = []
        for ci, component in enumerate(metadata["components"]):
            vset, fset = tuple(component["views"]), tuple(component["family_weights"])
            cal_map = {(v, f): cal_raw[f"comp__{ci}__{v}__{f}"].to_numpy(dtype=np.float64)
                       for v in vset for f in fset}
            scale_maps.append(compute_ref_scales_from_duals(cal_raw, cal_map, vset, component["family_weights"],
                                                            cal_rounds=metadata.get("cal_rounds")))
        prod_parts = []
        prod_penalty_parts = []
        for ci, component in enumerate(metadata["components"]):
            vset, fset = tuple(component["views"]), tuple(component["family_weights"])
            valid_map = {(v, f): valid_raw[f"comp__{ci}__{v}__{f}"].to_numpy(dtype=np.float64)
                         for v in vset for f in fset}
            bundle = combine_view_family_duals(valid_raw, valid_map, vset, component["family_weights"],
                                               scale_maps[ci], zpen_gamma=1.0, return_bundle=True)
            prod_parts.append((float(component["weight"]), bundle["score_raw_odd"]))
            prod_penalty_parts.append((float(component["weight"]), bundle["peer_conflict_penalty"]))
        prod_raw = combine_spec_component_scores(prod_parts)
        prod_penalty = combine_spec_component_scores(prod_penalty_parts)
        exact_parts = []
        exact_parts_015 = []
        for ci, component in enumerate(metadata["components"]):
            vset, fset = tuple(component["views"]), tuple(component["family_weights"])
            valid_map = {(v, f): valid_raw[f"comp__{ci}__{v}__{f}"].to_numpy(dtype=np.float64)
                         for v in vset for f in fset}
            exact_parts.append((float(component["weight"]), combine_view_family_duals(
                valid_raw, valid_map, vset, component["family_weights"], scale_maps[ci], zpen_gamma=0.30)))
            exact_parts_015.append((float(component["weight"]), combine_view_family_duals(
                valid_raw, valid_map, vset, component["family_weights"], scale_maps[ci], zpen_gamma=0.15)))
        exact_zpen = combine_spec_component_scores(exact_parts)
        exact_zpen_015 = combine_spec_component_scores(exact_parts_015)
        prod_zpen = prod_raw - 0.30 * prod_penalty
        plugin_error = float(np.max(np.abs(exact_zpen - prod_zpen))) if len(prod_zpen) else 0.0
        if plugin_error > 1e-12:
            raise AssertionError(f"{track}/{window} 插件基线与生产误差 {plugin_error:.3g} > 1e-12")
        # 基线 zpen 必须使用生产组件级顺序，避免“先跨 seed 平均再惩罚”造成非线性误差。
        baseline_column = "Baseline__+watchlist_6_zpen_0.30"
        plugin_columns[baseline_column] = exact_zpen
        plugin_columns["Baseline__+watchlist_6_zpen_0.15"] = exact_zpen_015
        valid_scores_frame["season"] = valid_scores_frame["season"].astype(str)
        # 本窗 valid 标签仅在评分完成后进入未来窗口的待成熟队列。
        loaded_records.append({"frame": valid, "x": x_valid,
                              "y": pd.to_numeric(valid["unit"], errors="coerce").fillna(0).to_numpy(dtype=np.float64),
                              "eligible": _fit_eligible(valid, active)})
        # 当前 cal-tail 只在拟合完成后并入历史充分统计量，后续窗口可复用且不会重复计数。
        cal_cats = cal["mcat"].astype(str).to_numpy()
        cal_family_x = x_cal.mean(axis=1, dtype=np.float64)
        cal_stack_x = x_cal.reshape(len(x_cal), -1).astype(np.float64)
        cal_y = pd.to_numeric(cal["unit"], errors="coerce").fillna(0).to_numpy(dtype=np.float64)
        for key in cal_keys:
            used_keys.add(key)
        for cat in ("goal", "corner", "card"):
            cat_rows = cal_unique & (cal_cats == cat)
            if cat_rows.any():
                for stat_name, values in (("m1", cal_family_x[cat_rows]), ("m2", cal_stack_x[cat_rows])):
                    gram, rhs, n = _stats(values, cal_y[cat_rows])
                    target = accumulated[cat][stat_name]
                    target["gram"] += gram
                    target["rhs"] += rhs
                    target["n"] += n
        valid_scores_frame = pd.concat(
            [valid_scores_frame, pd.DataFrame(plugin_columns, index=valid_scores_frame.index)], axis=1
        )
        rows_out.append(valid_scores_frame)
        now = time.perf_counter()
        elapsed = now - started
        total_elapsed = now - previous
        print(f"[{wi + 1}/36] {track} {window} 本步 {elapsed:.1f}s 累计 {total_elapsed:.1f}s 误差 {error:.2g}/{plugin_error:.2g}", flush=True)
    result = pd.concat(rows_out, ignore_index=True)
    return {"frame": result, "weights": weight_rows, "correlations": corr_rows}


def _evaluate_track(track: str, result: dict[str, Any], active: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    frame = result["frame"]
    candidates = sorted({column.split("__", 1)[0] for column in frame.columns if "__" in column and column.split("__", 1)[-1] in {
        "B0_bare", "+watchlist_6", "+watchlist_6_zpen_0.15", "+watchlist_6_zpen_0.30"}})
    # candidate names contain no double underscores; split explicitly from plugin suffix.
    plugin_names = ("B0_bare", "+watchlist_6", "+watchlist_6_zpen_0.15", "+watchlist_6_zpen_0.30")
    score_columns = {}
    for candidate in candidates:
        for plugin in plugin_names:
            col = f"{candidate}__{plugin}"
            if col in frame:
                score_columns[(candidate, plugin)] = col
    watch = set(active.get("watchlist_only_markets") or [])
    eligible_cache = {
        "B0_bare": _eligible_candidates(frame, active, set()),
        "watchlist": _eligible_candidates(frame, active, watch),
    }
    metric_rows: list[dict[str, Any]] = []
    picks_map: dict[tuple[str, str], pd.DataFrame] = {}
    print(f"[0/{len(score_columns)}] {track} 开始生产规则选单及分季指标", flush=True)
    for i, ((candidate, plugin), col) in enumerate(score_columns.items(), 1):
        eligible = eligible_cache["B0_bare" if plugin == "B0_bare" else "watchlist"]
        picks = _select_core(eligible, frame[col].to_numpy(dtype=np.float64), active)
        picks_map[(candidate, plugin)] = picks
        metric_rows.extend(_metric_rows(picks, track, candidate, plugin))
        if i % 10 == 0 or i == len(score_columns):
            print(f"[{i}/{len(score_columns)}] {track} 选单完成", flush=True)
    # 同销售日配对 bootstrap；以全候选 Holm 校正控制扫描带来的假阳性。
    baseline = picks_map[("Baseline", "+watchlist_6_zpen_0.30")]
    baseline_dev = _risk(baseline.loc[baseline["season"].astype(str).isin(DEV_SEASONS)])
    expected = EXPECTED_BASELINE[track]
    if (baseline_dev["picks"] != expected["picks"]
            or abs(float(baseline_dev["pnl_u"]) - expected["pnl_u"]) > 0.002):
        raise AssertionError(
            f"{track} Dev 现役基线与统一总榜不一致："
            f"{baseline_dev['picks']} 注 / {baseline_dev['pnl_u']:+.3f}u，"
            f"预期 {expected['picks']} 注 / {expected['pnl_u']:+.3f}u"
        )
    dev_days = pd.Index(sorted(baseline.loc[baseline["season"].astype(str).isin(DEV_SEASONS), "sales_day"].astype(str).unique()))
    if len(dev_days):
        names = [key for key in picks_map if key[0] != "Baseline"]
        delta = np.column_stack([
            _pnl_by_day(picks_map[key].loc[picks_map[key]["season"].astype(str).isin(DEV_SEASONS)], dev_days)
            - _pnl_by_day(baseline.loc[baseline["season"].astype(str).isin(DEV_SEASONS)], dev_days)
            for key in names
        ])
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        samples = rng.integers(0, len(dev_days), size=(BOOTSTRAPS, len(dev_days)))
        boot_means = delta[samples].mean(axis=1)
        p_raw = {f"{candidate}|{plugin}": float((boot_means[:, i] <= 0.0).mean())
                 for i, (candidate, plugin) in enumerate(names)}
        p_adj = _holm(p_raw)
        boot_ci = np.quantile(boot_means, [0.05, 0.95], axis=0)
        for row in metric_rows:
            if row["category"] == "all" and row["season_slice"] == "dev":
                key = f"{row['candidate']}|{row['plugin']}"
                if key in p_raw:
                    idx = next(i for i, item in enumerate(names) if f"{item[0]}|{item[1]}" == key)
                    row["delta_pnl_vs_baseline_u"] = round(float(delta[:, idx].sum()), 3)
                    row["bootstrap_delta_ci95_low"] = round(float(boot_ci[0, idx] * len(dev_days)), 3)
                    row["bootstrap_delta_ci95_high"] = round(float(boot_ci[1, idx] * len(dev_days)), 3)
                    row["bootstrap_p_holm"] = round(p_adj[key], 6)
                    season_pnl = [float(r["pnl_u"]) for r in metric_rows
                                  if r["candidate"] == row["candidate"] and r["plugin"] == row["plugin"]
                                  and r["category"] == "all" and r["season_slice"] in DEV_SEASONS]
                    row["dev_all_seasons_positive"] = bool(len(season_pnl) == 3 and all(x > 0 for x in season_pnl))
                    row["significantly_beats_baseline"] = bool(p_adj[key] < 0.05 and boot_ci[0, idx] > 0)
    champion = None
    eligible_champs = []
    for row in metric_rows:
        if (row["category"] == "all" and row["season_slice"] == "dev"
                and row.get("dev_all_seasons_positive") and row.get("significantly_beats_baseline")):
            eligible_champs.append(row)
    if eligible_champs:
        champion = max(eligible_champs, key=lambda row: (row["pnl_u"], -row["max_dd_u"]))
    return metric_rows, [{"track": track, "candidate": k[0], "plugin": k[1], **_risk(p)} for k, p in picks_map.items()], {
        "champion": champion, "picks_map": picks_map, "baseline": baseline,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _report(metrics: list[dict[str, Any]], champion_info: dict[str, Any], weights: list[dict[str, Any]]) -> str:
    lines = [
        "# Luna-2 双轨 36 窗因果融合实验",
        "",
        "## 方法与因果边界",
        "",
        "- 逐窗各读取一次 `valid_raw.parquet` 与 `cal_tail_raw.parquet`；cal-tail 标尺复用生产 `std + clip[-3, 3]`，seed 先按生产组件权重平均。",
        "- 每窗拟合只使用成熟历史 valid 与本窗 cal-tail；标签需满足 `kickoff + 150 分钟 <= train_cutoff_utc`。本窗 valid 标签只在评分和选单后进入后续窗口训练队列。",
        "- M1 与 M2 均为无截距、非负、权重和为 1 的岭目标，标签为平注 `unit`；M1 按族拟合并向均匀族权重 L2 收缩，M2 在 36 维视角×族张量上拟合。M3 扫描树族固定比例，M4 比较 3 项截尾均值和 cal 分布 rank-normal 均值。",
        "- 插件选单沿用 active 配置：R5+、`all_20`、港水 `>=0.76`、regular `>=1.80`、同场最多一单、动态低分观察 top 2；同时报告裸模、六项市场 watchlist、zpen 0.15 与现役 zpen 0.30。",
        "- 实水 PnL 按赢单乘港水、亏单按 unit 结算；ROI 分母为注数；最大回撤先按北京时间销售日聚合；最长连黑按逐单输全/输半连续计。",
        "- 基线每窗 NumPy 重放与生产融合逐行误差门槛 `1e-12`；显著性采用销售日配对 bootstrap 3,000 次及候选族 Holm 校正，单侧校正 `p<0.05` 且区间下界大于 0 才标为显著。",
        "- 26-27 是开放参考季，独立列示，不参与候选权重拟合的当前/未来 valid 标签学习。",
        "",
        "## 双轨结论",
        "",
    ]
    for track, info in champion_info.items():
        champion = info.get("champion")
        lines.append(f"### {track}")
        lines.append("")
        if champion:
            lines.append(f"- 达到 Dev 三季全正且 Holm 校正显著跑赢的候选：`{champion['candidate']}` / `{champion['plugin']}`；Dev PnL {champion['pnl_u']:+.3f}u，ROI {champion['roi_pct']:.2f}%，销售日最大回撤 {champion['max_dd_u']:.3f}u。")
            lines.append(f"- 95% 配对 bootstrap PnL 增量区间：[{champion.get('bootstrap_delta_ci95_low', 0):+.3f}, {champion.get('bootstrap_delta_ci95_high', 0):+.3f}]u，Holm 校正 p={champion.get('bootstrap_p_holm')}。")
        else:
            lines.append("- 没有候选同时满足 Dev 三季全正和经 Holm 校正显著跑赢等权基线；不导出冠军评分表。")
        lines.append("")
    lines.extend([
        "## 输出文件",
        "",
        "- `outputs/metrics.csv`：所有候选、插件、品类和赛季切片的实水指标。",
        "- `outputs/correlations.csv`：6 族和 6 视角 raw 分数相关矩阵（逐窗、逐品类）。",
        "- `outputs/weights.csv`：因果训练权重与窗口训练样本数。",
        "- `outputs/summary.csv`：方案全局摘要及 bootstrap 判定。",
        "- `outputs/champion_*.parquet`：仅在符合晋级标准时导出，包含 valid 主键与融合分数。",
        "",
        "## 限制",
        "",
        "这些结果是离线研究结果。候选按 Dev 表现筛选会产生实验选择偏差；Holm 校正降低多重比较风险，但不能替代后续独立留出验证。开放参考季仅作描述，不作为晋级依据。",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    _below_normal()
    OUT.mkdir(parents=True, exist_ok=True)
    active = json.loads(ACTIVE_PATH.read_text(encoding="utf-8-sig"))
    all_metrics: list[dict[str, Any]] = []
    all_summaries: list[dict[str, Any]] = []
    all_weights: list[dict[str, Any]] = []
    all_corr: list[dict[str, Any]] = []
    champions: dict[str, Any] = {}
    for track, config in TRACKS.items():
        result = _windows(track, config, active)
        metrics, summaries, info = _evaluate_track(track, result, active)
        all_metrics.extend(metrics)
        all_summaries.extend(summaries)
        all_weights.extend(result["weights"])
        all_corr.extend(result["correlations"])
        champions[track] = info
        champion = info.get("champion")
        if champion:
            key = (champion["candidate"], champion["plugin"])
            score_col = f"{key[0]}__{key[1]}"
            source = result["frame"]
            scores = source.loc[:, ["match_id", "pair_id", "mcat", "season", "kickoff_utc", score_col]].copy()
            scores = scores.rename(columns={score_col: "score_policy"})
            scores["candidate"] = key[0]
            scores["plugin"] = key[1]
            scores.to_parquet(OUT / f"champion_{track}.parquet", index=False, compression="zstd")
    _write_csv(OUT / "metrics.csv", all_metrics)
    _write_csv(OUT / "summary.csv", all_summaries)
    _write_csv(OUT / "weights.csv", all_weights)
    _write_csv(OUT / "correlations.csv", all_corr)
    (Path(__file__).resolve().parent / "report.md").write_text(_report(all_metrics, champions, all_weights), encoding="utf-8")
    print(f"完成：{OUT}；报告：{Path(__file__).resolve().parent / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
