"""V3 统一 36 窗 OOF 评估入口；只读 OOF 与 active.json，结果写入研究总榜。"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

# 数值库导入前固定单线程，并禁止 Python 字节码缓存。
for _thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_var] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OOF_DIR = ROOT / "research/experiments/EXP-V33-F2-F5-L3-PK/V33_F2_F5_d991/raw_oof"
DEFAULT_NAME = "V33_F2_F5_d991_live"
DEFAULT_RUN_NAME = "V3.3_live_prod_baseline"
J1_RUN_NAME = "V3.3_live_j1_prod_baseline"
EARLY_OOF_DIR = ROOT / "research/experiments/EXP-V33-CLEAN-REBASE/raw_oof_early"
EARLY_NAME = "CLEAN_EARLY_1900"
EARLY_RUN_NAME = "V3.3_early_prod_baseline"
ACTIVE_PATH = ROOT / "model/registry/deployments/active.json"
LIVE_DS = ROOT / "model/artifacts/datasets/big5_v32_live_t20_train_clean.parquet"
EARLY_DS = ROOT / "model/artifacts/datasets/big5_v32_early1900_dataset.parquet"
J1_DS = ROOT / "model/artifacts/datasets/big5_v32_dataset.parquet"
LEADERBOARD_CSV = ROOT / "research/leaderboard.csv"
LEADERBOARD_MD = ROOT / "docs/模型实验冠军总榜.md"
FAMILY_WEIGHTS = {name: 1.0 for name in ("lin_reg", "cls_bt", "krr_nys", "lgb_reg", "xgb_reg", "lgb_cls")}
ZPEN_MAX_ABS_ERROR: dict[str, float] = {"live_j1": 0.0, "live": 0.0, "early": 0.0}
DEV_SEASONS = ("2023-24", "2024-25", "2025-26")
REFERENCE_SEASON = "2026-27"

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
from model.pipelines.train import _DEFAULT_J1_ARM_NAME, _J1_CLOSING_RAW_OOF  # noqa: E402

J1_OOF_DIR = _J1_CLOSING_RAW_OOF
J1_NAME = _DEFAULT_J1_ARM_NAME


def _zpen_parts(valid: pd.DataFrame, cal: pd.DataFrame, metadata: dict[str, Any], track: str) -> tuple[np.ndarray, np.ndarray]:
    """同窗算一次冻结标尺、原始底分和单位 zpen 扣分。"""
    raw_parts: list[tuple[float, np.ndarray]] = []
    penalty_parts: list[tuple[float, np.ndarray]] = []
    direct_parts: list[tuple[float, np.ndarray]] = []
    for idx, component in enumerate(metadata["components"]):
        views = list(component["views"])
        weight = float(component["weight"])
        family_weights = {str(key): float(value) for key, value in component.get("family_weights", FAMILY_WEIGHTS).items()}
        va_duals = {(view, fam): valid[f"comp__{idx}__{view}__{fam}"].to_numpy(dtype=float)
                    for view in views for fam in family_weights}
        cal_duals = {(view, fam): cal[f"comp__{idx}__{view}__{fam}"].to_numpy(dtype=float)
                     for view in views for fam in family_weights}
        scales = compute_ref_scales_from_duals(cal, cal_duals, views, family_weights,
                                                cal_rounds=metadata.get("cal_rounds"))
        # zpen 对 gamma 线性；gamma=1 提取原始分数与单位扣分供各档共用。
        bundle = combine_view_family_duals(valid, va_duals, views, family_weights, scales,
                                            zpen_gamma=1.0, mkt_zcal=False, return_bundle=True)
        direct = combine_view_family_duals(valid, va_duals, views, family_weights, scales,
                                            zpen_gamma=0.30, mkt_zcal=False, return_bundle=True)
        raw_parts.append((weight, bundle["score_raw_odd"]))
        penalty_parts.append((weight, bundle["peer_conflict_penalty"]))
        direct_parts.append((weight, direct["score_policy"]))
    raw = combine_spec_component_scores(raw_parts)
    penalty = combine_spec_component_scores(penalty_parts)
    cached = raw - 0.30 * penalty
    direct = combine_spec_component_scores(direct_parts)
    error = float(np.max(np.abs(cached - direct))) if len(cached) else 0.0
    ZPEN_MAX_ABS_ERROR[track] = max(ZPEN_MAX_ABS_ERROR[track], error)
    if error > 1e-12:
        raise AssertionError(f"{track} 轨 zpen 线性缓存与现役重放误差超过 1e-12：{error:.3g}")
    return raw, penalty


def _derived_half_mask(frame: pd.DataFrame) -> np.ndarray:
    """识别不触发 zpen 的推导半场 team_total 与半场让角。"""
    market_key = frame.get("market_key", pd.Series("", index=frame.index)).fillna("").astype(str)
    is_half = pd.to_numeric(frame.get("is_half", pd.Series(0, index=frame.index)), errors="coerce")
    derived = frame.get("price_origin", pd.Series("", index=frame.index)).eq("model_derived")
    team_h1 = market_key.str.startswith(("home_", "away_")) & market_key.str.endswith("_h1")
    corner_h1 = market_key.eq("corner_asian_half")
    return (derived & is_half.eq(1) & (team_h1 | corner_h1)).to_numpy(dtype=bool)


def replay_oof(oof_dir: Path, name: str, dataset_path: Path, track: str) -> pd.DataFrame:
    """逐窗单次读取 valid/cal Parquet，并缓存不同 zpen 档位分数。"""
    store = RawOOFStore(oof_dir)
    windows = sorted(store.list_windows(name))
    if len(windows) != 36:
        raise ValueError(f"统一基准要求 36 个窗口，实际找到 {len(windows)} 个：{oof_dir / name}")
    frames: list[pd.DataFrame] = []
    started = previous = time.perf_counter()
    print(f"[0/{len(windows)}] 开始逐窗只读一次 OOF，并缓存多档 zpen 分数", flush=True)
    for i, window_id in enumerate(windows, 1):
        stored = store.load_window_raw(name, window_id)
        metadata, valid, cal = stored["metadata"], stored["valid_raw"], stored["cal_tail_raw"]
        raw, unit_penalty = _zpen_parts(valid, cal, metadata, track)
        frame = valid.loc[:, [col for col in valid.columns if not col.startswith("comp__")]].copy()
        frame["match_id"] = pd.to_numeric(frame["match_id"], errors="raise").astype("int64")
        frame["score_raw_odd"] = raw
        frame["score_zpen_0"] = raw
        frame["score_zpen_015"] = raw - 0.15 * unit_penalty
        frame["score_zpen_030"] = raw - 0.30 * unit_penalty
        frame["score_zpen_015_no_derived_half"] = raw - 0.15 * unit_penalty * (~_derived_half_mask(frame))
        frame["score_zpen_030_no_derived_half"] = raw - 0.30 * unit_penalty * (~_derived_half_mask(frame))
        frame["zpen_penalty"] = unit_penalty * 0.30
        frame["window_id"] = window_id
        kickoff = pd.to_datetime(frame["kickoff_utc"], utc=True, format="mixed")
        sale_day = (kickoff.dt.tz_convert("Asia/Shanghai") - pd.Timedelta(hours=12)).dt.normalize()
        frame["sales_day"] = sale_day.dt.strftime("%Y-%m-%d")
        iso_week = sale_day.dt.isocalendar()
        frame["sales_week"] = iso_week["year"].astype(str) + "-W" + iso_week["week"].astype(str).str.zfill(2)
        frames.append(frame)
        now = time.perf_counter()
        elapsed = now - started
        eta = elapsed * (len(windows) - i) / max(i, 1)
        print(f"[{i}/{len(windows)}] {window_id} 本步 {now-previous:.1f}s 累计 {elapsed:.1f}s 预计剩余 {eta:.1f}s", flush=True)
        previous = now
    replayed = pd.concat(frames, ignore_index=True)
    # RawOOFStore 刻意不复制轮次元信息；按 match_id 汇总赛前数据集的稳定比赛元信息。
    ds_cols = ["match_id", "team_played_min", "league"]
    ds = pd.read_parquet(dataset_path, columns=ds_cols, use_threads=False)
    ds["match_id"] = pd.to_numeric(ds["match_id"], errors="raise").astype("int64")
    ds_meta = ds.groupby("match_id", sort=False).agg(
        team_played_min=("team_played_min", "nunique"), league=("league", "nunique"),
        played_value=("team_played_min", "first"), league_value=("league", "first"),
    )
    inconsistent = ds_meta["team_played_min"].ne(1) | ds_meta["league"].ne(1)
    if inconsistent.any():
        raise ValueError(f"{track} 数据集同一 match_id 的轮次或联赛元信息不一致：{int(inconsistent.sum())} 场")
    ds_unique = ds_meta[["played_value", "league_value"]].rename(columns={"played_value": "team_played_min", "league_value": "league"}).reset_index()
    oof_ids = replayed["match_id"].drop_duplicates()
    matched = oof_ids.isin(ds_unique["match_id"])
    if not matched.all():
        raise ValueError(f"{track} OOF 有 {int((~matched).sum())} 个 match_id 未匹配到关联数据集：{dataset_path}")
    replayed = replayed.merge(ds_unique, on="match_id", how="left", validate="many_to_one")
    replayed["round_no"] = pd.to_numeric(replayed["team_played_min"], errors="coerce") + 1
    if replayed["round_no"].isna().any():
        raise ValueError(f"{track} 轮次计算出现缺失值")
    print(f"{track} 轨 match_id 去重后匹配 {len(oof_ids)} 场，无缺失；round_no = team_played_min + 1", flush=True)
    print(f"{track} zpen gamma=0.30 缓存对生产重放最大误差：{ZPEN_MAX_ABS_ERROR[track]:.3g}（目标 ≤1e-15，硬门槛 1e-12）", flush=True)
    return replayed


def select_picks(frame: pd.DataFrame, active: dict[str, Any], *, score_col: str,
                 watchlist: set[str],
                 market_regular_thresholds: dict[str, float] | None = None) -> pd.DataFrame:
    """按现役 R5+、all_20、水门、分数门槛、观察名单和同场单选重放正式池。"""
    eligible = frame.loc[pd.to_numeric(frame["round_no"], errors="coerce").ge(int(active.get("min_season_round", 5)))].copy()
    pool = POOL_ALIASES.get(str(active.get("pool", "all_20")), str(active.get("pool", "all_20")))
    eligible = filter_pool(eligible, pool)
    eligible = eligible.loc[pd.to_numeric(eligible["hk_odds"], errors="coerce").ge(float(active.get("min_hk", 0.76)))].copy()
    eligible["score"] = pd.to_numeric(eligible[score_col], errors="coerce")
    if watchlist:
        market = eligible.get("market", pd.Series("", index=eligible.index))
        eligible = eligible.loc[~market.isin(watchlist)].copy()
    # active.json 当前关闭发牌熔断；没有因果状态快照时不重建历史阈值状态。
    if active.get("card_drift_breaker_threshold") is not None:
        raise ValueError("active.json 启用了牌类熔断，但该 OOF 未包含可复算的因果漂移快照")
    actionable, _, _ = split_daily_tiers(
        eligible, thresholds=active.get("thresholds"),
        watchlist_top_n=int(active.get("daily_watchlist_top_n", 2)),
        match_cap=int(active.get("max_picks_per_match", 1)),
        market_regular_thresholds=market_regular_thresholds,
    )
    return actionable


def _pnl_values(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    unit = pd.to_numeric(frame["unit"], errors="coerce").fillna(0).to_numpy(dtype=float)
    hk = pd.to_numeric(frame["hk_odds"], errors="coerce").fillna(0).to_numpy(dtype=float)
    return unit, np.where(unit > 0, unit * hk, unit)


def _max_drawdown(values: np.ndarray) -> float:
    cumulative = np.r_[0.0, np.cumsum(values, dtype=float)]
    return float(np.max(np.maximum.accumulate(cumulative) - cumulative)) if len(values) else 0.0


def risk_metrics(frame: pd.DataFrame, active_weeks: int = 0) -> dict[str, Any]:
    """按北极星计算 1u 平注双口径指标，销售日回撤以北京时间 12:00 切日。"""
    empty = {"picks": 0, "weekly_picks": 0.0, "mcat_mix": "球 0.0% / 角 0.0% / 牌 0.0%",
             "wins": 0, "losses": 0, "pushes": 0, "unbeaten_rate": 0.0, "win_rate_no_push": 0.0,
             "pure_unit": 0.0, "pure_unit_dd": 0.0, "pnl_u": 0.0, "max_dd_u": 0.0,
             "roi_pct": 0.0, "max_losing_streak": 0, "max_losing_days": 0, "water_max_losing_days": 0}
    if frame.empty:
        return empty
    ordered = frame.sort_values(["kickoff_utc", "match_id"], kind="mergesort")
    unit, pnl = _pnl_values(ordered)
    red = unit > 1e-12
    black = unit < -1e-12
    push = ~(red | black)
    decisive = red | black
    daily_unit = pd.DataFrame({"day": ordered["sales_day"].astype(str).to_numpy(), "value": unit}).groupby("day", sort=True)["value"].sum().to_numpy(dtype=float)
    daily_pnl = pd.DataFrame({"day": ordered["sales_day"].astype(str).to_numpy(), "value": pnl}).groupby("day", sort=True)["value"].sum().to_numpy(dtype=float)
    loss_changes = np.diff(np.r_[False, black, False].astype(np.int8))
    starts, ends = np.flatnonzero(loss_changes == 1), np.flatnonzero(loss_changes == -1)
    streak = int((ends - starts).max()) if len(starts) else 0
    # 最长连亏日统一按纯 unit 日净负计算（与纯 unit / 连黑单口径一致），另留实水连亏日作副护栏字段。
    unit_losing_day = daily_unit < -1e-12
    unit_day_changes = np.diff(np.r_[False, unit_losing_day, False].astype(np.int8))
    unit_day_starts, unit_day_ends = np.flatnonzero(unit_day_changes == 1), np.flatnonzero(unit_day_changes == -1)
    losing_days = int((unit_day_ends - unit_day_starts).max()) if len(unit_day_starts) else 0
    water_losing_day = daily_pnl < -1e-12
    water_day_changes = np.diff(np.r_[False, water_losing_day, False].astype(np.int8))
    water_day_starts, water_day_ends = np.flatnonzero(water_day_changes == 1), np.flatnonzero(water_day_changes == -1)
    water_losing_days = int((water_day_ends - water_day_starts).max()) if len(water_day_starts) else 0
    cats = ordered.get("mcat", pd.Series("", index=ordered.index)).astype(str).value_counts(normalize=True) * 100.0
    n = len(ordered)
    return {
        "picks": n, "weekly_picks": round(n / max(1, active_weeks), 2),
        "mcat_mix": f"球 {cats.get('goal', 0.0):.1f}% / 角 {cats.get('corner', 0.0):.1f}% / 牌 {cats.get('card', 0.0):.1f}%",
        "wins": int(red.sum()), "losses": int(black.sum()), "pushes": int(push.sum()),
        "unbeaten_rate": round(float((unit >= -1e-12).mean() * 100.0), 2),
        "win_rate_no_push": round(float(red.sum() / decisive.sum() * 100.0), 2) if decisive.any() else 0.0,
        "pure_unit": round(float(unit.sum()), 3), "pure_unit_dd": round(_max_drawdown(daily_unit), 3),
        "pnl_u": round(float(pnl.sum()), 3), "max_dd_u": round(_max_drawdown(daily_pnl), 3),
        "roi_pct": round(float(pnl.sum() / n * 100.0), 2),
        "max_losing_streak": streak, "max_losing_days": losing_days, "water_max_losing_days": water_losing_days,
    }


def _bet_keys(frame: pd.DataFrame) -> pd.Series:
    line_values = pd.to_numeric(frame.get("line", pd.Series(np.nan, index=frame.index)), errors="coerce").round(3).to_numpy(dtype=float)
    line = pd.Series(np.char.mod("%.3f", line_values), index=frame.index)
    market_key = frame.get("market_key", pd.Series("", index=frame.index)).astype(str)
    side = frame.get("side_tag", pd.Series("", index=frame.index)).astype(str)
    return frame["match_id"].astype(str) + "|" + market_key + "|" + side + "|" + line


def _rbp(frame: pd.DataFrame) -> tuple[int, int, int]:
    if frame.empty:
        return 0, 0, 0
    unit = pd.to_numeric(frame["unit"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    return int((unit > 1e-12).sum()), int((unit < -1e-12).sum()), int((np.abs(unit) <= 1e-12).sum())


def diff_rbp(base: pd.DataFrame, candidate: pd.DataFrame) -> str:
    """按合同键报告候选相对基准新增与移除的红黑走。"""
    base = base.loc[base["season"].astype(str).isin(DEV_SEASONS)]
    candidate = candidate.loc[candidate["season"].astype(str).isin(DEV_SEASONS)]
    base_keys, candidate_keys = _bet_keys(base), _bet_keys(candidate)
    added = candidate.loc[~candidate_keys.isin(set(base_keys))]
    removed = base.loc[~base_keys.isin(set(candidate_keys))]
    if added.empty and removed.empty:
        return "同单"
    parts = []
    for sign, frame in (("+", added), ("-", removed)):
        red, black, pushes = _rbp(frame)
        if len(frame):
            decided = red + black
            rate = red / decided * 100.0 if decided else 0.0
            parts.append(f"{sign}{red}红/{black}黑/{pushes}走({rate:.1f}%)")
    return " ".join(parts)


def evaluate(picks: pd.DataFrame, active_weeks: int = 0,
             season_weeks: dict[str, int] | None = None) -> dict[str, Any]:
    dev = picks.loc[picks["season"].astype(str).isin(DEV_SEASONS)]
    result: dict[str, Any] = risk_metrics(dev, active_weeks)
    seasons = (*DEV_SEASONS, REFERENCE_SEASON)
    week_counts = season_weeks or {}
    result["season_metrics"] = {
        season: risk_metrics(picks.loc[picks["season"].astype(str).eq(season)], week_counts.get(season, active_weeks))
        for season in seasons
    }
    dev_seasons = result["season_metrics"]
    result["season_pnl_u"] = {season: dev_seasons[season]["pnl_u"] for season in DEV_SEASONS}
    result["seasons_all_pos"] = all(float(dev_seasons[season]["pnl_u"]) > 0 for season in DEV_SEASONS)
    result["guard_pass"] = all(
        float(dev_seasons[season]["pnl_u"]) > 0
        and float(dev_seasons[season]["unbeaten_rate"]) >= 55.0
        and float(dev_seasons[season]["pnl_u"]) >= -10.0
        for season in DEV_SEASONS
    )
    result["reference_26_27"] = dev_seasons[REFERENCE_SEASON]
    return result


def _eligible_pool(oof: pd.DataFrame, active: dict[str, Any]) -> pd.DataFrame:
    """固定池、水门、R5+ 只筛一次，后续各项评测共享这份内存候选。"""
    pool = POOL_ALIASES.get(str(active.get("pool", "all_20")), str(active.get("pool", "all_20")))
    frame = filter_pool(oof, pool)
    mask = pd.to_numeric(frame["round_no"], errors="coerce").ge(int(active.get("min_season_round", 5)))
    mask &= pd.to_numeric(frame["hk_odds"], errors="coerce").ge(float(active.get("min_hk", 0.76)))
    frame = frame.loc[mask].copy()
    if "sales_week" not in frame:
        sale_day = pd.to_datetime(frame["sales_day"], errors="coerce")
        iso = sale_day.dt.isocalendar()
        frame["sales_week"] = iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)
    return frame


def _r5_pool(oof: pd.DataFrame, active: dict[str, Any]) -> pd.DataFrame:
    pool = POOL_ALIASES.get(str(active.get("pool", "all_20")), str(active.get("pool", "all_20")))
    frame = filter_pool(oof, pool)
    return frame.loc[pd.to_numeric(frame["round_no"], errors="coerce").ge(int(active.get("min_season_round", 5)))].copy()


def _week_context(base: pd.DataFrame) -> tuple[int, dict[str, int], dict[str, int]]:
    matches = base.drop_duplicates(["season", "match_id"])
    dev = matches.loc[matches["season"].astype(str).isin(DEV_SEASONS)]
    season_weeks = {season: int(dev.loc[dev["season"].astype(str).eq(season), "sales_week"].nunique()) for season in DEV_SEASONS}
    season_weeks[REFERENCE_SEASON] = int(matches.loc[matches["season"].astype(str).eq(REFERENCE_SEASON), "sales_week"].nunique())
    return int(dev["sales_week"].nunique()), season_weeks, {
        season: int(matches.loc[matches["season"].astype(str).eq(season), "match_id"].nunique())
        for season in (*DEV_SEASONS, REFERENCE_SEASON)
    }


def _variant_specs(active: dict[str, Any]) -> list[tuple[str, str, frozenset[str]]]:
    watch = set(active.get("watchlist_only_markets") or [])
    variants = [
        ("B0_bare", "score_zpen_0", frozenset()),
        ("+watchlist_6", "score_zpen_0", frozenset(watch)),
        ("+zpen_0.15", "score_zpen_015", frozenset(watch)),
        ("+zpen_0.30", "score_zpen_030", frozenset(watch)),
        ("+zpen_0.30_no_derived_half", "score_zpen_030_no_derived_half", frozenset(watch)),
        ("+zpen_0.15_no_derived_half", "score_zpen_015_no_derived_half", frozenset(watch)),
    ]
    variants.extend((f"LOO - {market}", "score_zpen_030", frozenset(watch - {market})) for market in sorted(watch))
    variants.extend((
        ("LOO - zpen", "score_zpen_0", frozenset(watch)),
        ("LOO - card_drift_breaker", "score_zpen_030", frozenset(watch)),
        ("LOO - VIP_stake", "score_zpen_030", frozenset(watch)),
    ))
    return variants


def _report_metrics(picks: pd.DataFrame, active_weeks: int, season_weeks: dict[str, int],
                    baseline: pd.DataFrame | None = None) -> dict[str, Any]:
    result = evaluate(picks, active_weeks, season_weeks)
    result["diff_rbp"] = diff_rbp(baseline, picks) if baseline is not None else "基准"
    return result


def _select_variants(oof: pd.DataFrame, active: dict[str, Any],
                     variants: list[tuple[str, str, frozenset[str]]], *,
                     score_min: float | None = None, topk: dict[str, int] | None = None,
                     prepared: bool = False,
                     market_regular_thresholds: dict[str, float] | None = None) -> dict[str, pd.DataFrame]:
    """共享候选行并用 NumPy 稳定排序，按分数为各方案执行同场单选。"""
    if active.get("card_drift_breaker_threshold") is not None:
        raise ValueError("active.json 启用了牌类熔断，但该 OOF 未包含可复算的因果漂移快照")
    base = oof if prepared else _eligible_pool(oof, active)
    match_col = "match_id" if "match_id" in base else "fixture_id"
    markets = base.get("market", pd.Series("", index=base.index)).fillna("").astype(str).to_numpy()
    match_ids = pd.to_numeric(base[match_col], errors="raise").to_numpy(dtype=np.int64)
    tie_cols = ([col for col in (match_col, "pair_id") if col in base] if topk is not None
                else [col for col in (match_col, "market_key", "market", "side_tag", "line") if col in base])
    tie_arrays = [
        pd.to_numeric(base[col], errors="coerce").fillna(-np.inf).to_numpy(dtype=float)
        if col == "line" else base[col].fillna("").astype(str).to_numpy() if col != match_col else match_ids
        for col in tie_cols
    ]
    result: dict[str, pd.DataFrame] = {}
    regular = float((active.get("thresholds") or {}).get("regular", 1.8)) if score_min is None else score_min
    overrides = {str(k): float(v) for k, v in (market_regular_thresholds or {}).items()}
    if overrides and topk is None:
        eff_regular = np.array([overrides.get(m, regular) for m in markets], dtype=float)
    else:
        eff_regular = None
    for label, score_col, excluded in variants:
        allowed = ~np.isin(markets, np.asarray(sorted(excluded), dtype=object)) if excluded else np.ones(len(base), dtype=bool)
        scores = pd.to_numeric(base[score_col], errors="coerce").to_numpy(dtype=float)
        valid = allowed & np.isfinite(scores)
        if eff_regular is not None:
            # 与 split_daily_tiers 保持逐键一致：先按各玩法有效门槛筛达标候选，再同场按原分取 Top-1。
            valid = valid & (scores >= eff_regular)
        candidate_idx = np.flatnonzero(valid)
        if not len(candidate_idx):
            result[label] = base.iloc[:0].copy()
            continue
        keys = [values[candidate_idx] for values in tie_arrays]
        order = candidate_idx[np.lexsort(tuple(reversed(keys)) + (-scores[candidate_idx],))]
        _, first = np.unique(match_ids[order], return_index=True)
        selected = order[np.sort(first)]
        picks = base.iloc[selected].copy()
        picks["score"] = scores[selected]
        if topk is None:
            if eff_regular is None:
                picks = picks.loc[picks["score"].ge(regular)]
        else:
            parts = []
            for key, season_mask in (("dev", picks["season"].astype(str).isin(DEV_SEASONS)),
                                     ("ref", picks["season"].astype(str).eq(REFERENCE_SEASON))):
                group = picks.loc[season_mask]
                tie = "pair_id" if "pair_id" in group else match_col
                parts.append(group.sort_values(["score", tie], ascending=[False, True], kind="mergesort").head(max(0, int(topk.get(key, 0)))))
            picks = pd.concat(parts, ignore_index=True)
        result[label] = picks
    return result


def _track_market_regular_thresholds(track: str, active: dict[str, Any]) -> dict[str, float] | None:
    """仅临场轨道返回指定玩法降档门槛，早盘始终为 None。"""
    if track == "early":
        return None
    raw = active.get("live_market_regular_thresholds")
    if not isinstance(raw, dict) or not raw:
        return None
    return {str(k): float(v) for k, v in raw.items()}


def _track_baseline_config(track: str, active: dict[str, Any]) -> tuple[float, str]:
    """按轨道解析现役正式门槛与基准 zpen 变体（临场对齐 live_j1 zpen=0.15@1.82，早盘对齐 zpen=0.30@1.85）。"""
    track_key = "early" if track == "early" else "live"
    base_reg = float((active.get("thresholds") or {}).get("regular", 1.8))
    track_cfg = (active.get("track_thresholds") or {}).get(track_key) or {}
    regular = float(track_cfg.get("regular", base_reg))
    baseline_variant = "+zpen_0.30" if track == "early" else "+zpen_0.15"
    return regular, baseline_variant


def plugin_ablation(oof: pd.DataFrame, active: dict[str, Any], *, base: pd.DataFrame | None = None,
                    active_weeks: int = 0, season_weeks: dict[str, int] | None = None,
                    gate_scan: bool = False, score_min: float | None = None,
                    baseline_variant: str = "+zpen_0.30",
                    market_regular_thresholds: dict[str, float] | None = None) -> list[dict[str, Any]]:
    base = base if base is not None else _eligible_pool(oof, active)
    if not active_weeks or season_weeks is None:
        active_weeks, default_season_weeks, _ = _week_context(base)
        season_weeks = season_weeks or default_season_weeks
    variants = _variant_specs(active)
    watch = frozenset(active.get("watchlist_only_markets") or [])
    picks_by_variant = _select_variants(
        base, active, variants, score_min=score_min, prepared=True,
        market_regular_thresholds=market_regular_thresholds,
    )
    base_picks = picks_by_variant[baseline_variant]
    gate_score_col = "score_zpen_015" if baseline_variant == "+zpen_0.15" else "score_zpen_030"
    rows = []
    for label, _, _ in variants:
        status = "现役配置关闭" if label == "LOO - card_drift_breaker" else "1u 平注基准下关闭" if label == "LOO - VIP_stake" else "启用"
        rows.append({"variant": label, "status": status,
                     **_report_metrics(picks_by_variant[label], active_weeks, season_weeks, base_picks)})
    if market_regular_thresholds:
        loo_label = "LOO - live_market_regular_thresholds"
        loo_picks = _select_variants(
            base, active, [(loo_label, gate_score_col, frozenset(watch))],
            score_min=score_min, prepared=True, market_regular_thresholds=None,
        )[loo_label]
        rows.append({"variant": loo_label, "status": "启用",
                     **_report_metrics(loo_picks, active_weeks, season_weeks, base_picks)})
    if gate_scan:
        for gate in (1.6, 1.7, 1.8, 1.9, 2.0):
            label = f"gate >= {gate:.1f}"
            picks = _select_variants(base, active, [(label, gate_score_col, frozenset(watch))],
                                     score_min=gate, prepared=True)[label]
            rows.append({"variant": label, "status": "门槛扫描", **_report_metrics(picks, active_weeks, season_weeks, base_picks)})
    return rows


def topk_report(base: pd.DataFrame, active: dict[str, Any], variants: list[tuple[str, str, frozenset[str]]],
                baseline: pd.DataFrame, active_weeks: int, season_weeks: dict[str, int],
                topk_dev: int | None = None, topk_ref: int | None = None) -> list[dict[str, Any]]:
    """固定同池同水门同场单选后，在 Dev 与参考季分别取严格相同注数。"""
    baseline_dev = int(baseline["season"].astype(str).isin(DEV_SEASONS).sum())
    baseline_ref = int(baseline["season"].astype(str).eq(REFERENCE_SEASON).sum())
    ks = {"dev": baseline_dev if topk_dev is None else int(topk_dev),
          "ref": baseline_ref if topk_ref is None else int(topk_ref)}
    selected = _select_variants(base, active, variants, score_min=-np.inf, topk=ks, prepared=True)
    rows = []
    for label, _, _ in variants:
        picks = selected[label]
        rows.append({"variant": label, "topk_dev": ks["dev"], "topk_ref": ks["ref"],
                     **_report_metrics(picks, active_weeks, season_weeks, baseline)})
    return rows


def slice_report(picks: pd.DataFrame, active_weeks: int,
                 season_weeks: dict[str, int]) -> list[dict[str, Any]]:
    derived = picks.get("price_origin", pd.Series("observed", index=picks.index)).eq("model_derived")
    categories = picks.get("mcat", pd.Series("", index=picks.index)).astype(str)
    reports = []
    for origin, mask_origin in (("observed", ~derived), ("derived", derived), ("all", pd.Series(True, index=picks.index))):
        for mcat in ("goal", "corner", "card"):
            part = picks.loc[mask_origin & categories.eq(mcat)]
            reports.append({"origin": origin, "mcat": mcat,
                            **_report_metrics(part, active_weeks, season_weeks)})
    return reports


def season_drift(r5_pool: pd.DataFrame, picks: pd.DataFrame,
                 season_weeks: dict[str, int]) -> dict[str, Any]:
    """固定 R5+ 赛程分母，报告各季出单率并核查开放季腰斩。"""
    matches = r5_pool.drop_duplicates(["season", "match_id"])
    rows = {}
    dev_rates = []
    for season in (*DEV_SEASONS, REFERENCE_SEASON):
        effective = int(matches.loc[matches["season"].astype(str).eq(season), "match_id"].nunique())
        chosen = picks.loc[picks["season"].astype(str).eq(season)]
        count = int(len(chosen))
        rate = count / effective * 100.0 if effective else 0.0
        metric = risk_metrics(chosen, season_weeks.get(season, 0))
        rows[season] = {"effective_matches_r5_plus": effective, "picks": count,
                        "pick_rate_pct": round(rate, 2), "unbeaten_rate": metric["unbeaten_rate"],
                        "pnl_u": metric["pnl_u"], "pure_unit": metric["pure_unit"]}
        if season in DEV_SEASONS:
            dev_rates.append(rate)
    avg = float(np.mean(dev_rates)) if dev_rates else 0.0
    ref = rows[REFERENCE_SEASON]["pick_rate_pct"]
    drop = (avg - ref) / avg * 100.0 if avg > 0 else 0.0
    return {"seasons": rows, "dev_avg_pick_rate_pct": round(avg, 2),
            "reference_drop_pct": round(drop, 2), "alert": drop > 50.0}


CSV_FIELDS = ("track", "run_name", "note", "oof_dir", "model_name", "picks", "win_rate_no_push", "pnl_u", "roi_pct",
              "max_dd_u", "max_losing_streak", "seasons_all_pos", "season_pnl_u_json", "reference_26_27_json",
              "delta_pnl_u", "delta_roi_pct", "delta_dd_u", "unbeaten_rate", "pure_unit", "pure_unit_dd",
              "max_losing_days", "guard_pass", "ablations_json", "northstar_json")


def _csv_row(track: str, run_name: str, note: str, oof_dir: Path, model_name: str,
             metrics: dict[str, Any], report: dict[str, Any]) -> dict[str, str]:
    try:
        displayed_oof_dir = str(oof_dir.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        displayed_oof_dir = str(oof_dir.resolve())
    return {
        "track": track, "run_name": run_name, "note": note, "oof_dir": displayed_oof_dir,
        "model_name": model_name, "picks": str(metrics["picks"]),
        "win_rate_no_push": str(metrics["win_rate_no_push"]), "pnl_u": str(metrics["pnl_u"]),
        "roi_pct": str(metrics["roi_pct"]), "max_dd_u": str(metrics["max_dd_u"]),
        "max_losing_streak": str(metrics["max_losing_streak"]),
        "seasons_all_pos": str(metrics["seasons_all_pos"]).lower(),
        "season_pnl_u_json": json.dumps(metrics["season_pnl_u"], ensure_ascii=False, sort_keys=True),
        "reference_26_27_json": json.dumps(metrics["reference_26_27"], ensure_ascii=False, sort_keys=True),
        "delta_pnl_u": "0.000", "delta_roi_pct": "0.00", "delta_dd_u": "0.000",
        "unbeaten_rate": str(metrics["unbeaten_rate"]), "pure_unit": str(metrics["pure_unit"]),
        "pure_unit_dd": str(metrics["pure_unit_dd"]), "max_losing_days": str(metrics["max_losing_days"]),
        "guard_pass": str(metrics["guard_pass"]).lower(),
        "ablations_json": json.dumps(report["ablations"], ensure_ascii=False, sort_keys=True),
        "northstar_json": json.dumps(report, ensure_ascii=False, sort_keys=True),
    }


def _row_report(row: dict[str, str]) -> dict[str, Any]:
    try:
        return json.loads(row.get("northstar_json") or "{}")
    except (TypeError, json.JSONDecodeError):
        return {}


def _rank_key(row: dict[str, str]) -> tuple[float, ...]:
    report = _row_report(row).get("metrics", {})
    guard = row.get("guard_pass", report.get("guard_pass", False))
    guard_value = guard if isinstance(guard, bool) else str(guard).lower() == "true"
    return (
        float(guard_value),
        float(report.get("unbeaten_rate", row.get("unbeaten_rate", 0.0) or 0.0)),
        -float(report.get("max_dd_u", row.get("max_dd_u", 0.0) or 0.0)),
        -float(report.get("max_losing_days", row.get("max_losing_days", 0) or 0)),
        float(report.get("pure_unit", row.get("pure_unit", 0.0) or 0.0)),
        float(report.get("pnl_u", row.get("pnl_u", 0.0) or 0.0)),
    )


# 各 Dev 赛季简写标签（如 23/24/25），用于「各季出单占比」列头展示。
_DEV_SEASON_SHORT = "/".join(season.split("-")[0][-2:] for season in DEV_SEASONS)
STD15_HEADERS = (
    "方案 / 版本", "注数", "周均单数", f"各季出单占比 ({_DEV_SEASON_SHORT})",
    "球 / 角 / 牌占比", "不败率", "去走胜率", "纯 unit",
    "纯 unit 回撤", "实水 PnL", "实水回撤", "实际 ROI", "最长连黑单", "最长连亏日", "2026-27 纯 unit",
)


def _season_share_mix(metrics: dict[str, Any]) -> str:
    """计算各完整 Dev 季在该方案 Dev 总注数中的出单占比。"""
    season_metrics = metrics.get("season_metrics") or {}
    if not season_metrics:
        return "-"
    counts = [int((season_metrics.get(season) or {}).get("picks", 0)) for season in DEV_SEASONS]
    total = sum(counts)
    if total <= 0:
        return " / ".join("0.0%" for _ in DEV_SEASONS)
    return " / ".join(f"{count / total * 100.0:.1f}%" for count in counts)


def _std15_values(label: str, metrics: dict[str, Any]) -> list[str]:
    ref = metrics.get("reference_26_27", {})
    return [
        label, str(metrics.get("picks", 0)), f"{metrics.get('weekly_picks', 0):.2f}",
        _season_share_mix(metrics), str(metrics.get("mcat_mix", "-")),
        f"{metrics.get('unbeaten_rate', 0):.2f}%", f"{metrics.get('win_rate_no_push', 0):.2f}%",
        f"{metrics.get('pure_unit', 0):+.3f}", f"{metrics.get('pure_unit_dd', 0):.3f}",
        f"{metrics.get('pnl_u', 0):+.3f}", f"{metrics.get('max_dd_u', 0):.3f}",
        f"{metrics.get('roi_pct', 0):+.2f}%", str(metrics.get("max_losing_streak", 0)),
        str(metrics.get("max_losing_days", 0)), f"{ref.get('pure_unit', 0):+.3f}",
    ]


def _std15_table(rows: list[tuple[str, dict[str, Any]]]) -> list[str]:
    lines = ["| " + " | ".join(STD15_HEADERS) + " |", "| " + " | ".join(["---"] + ["---:"] * 14) + " |"]
    if not rows:
        return lines
    best_columns = {5: ("unbeaten_rate", False), 6: ("win_rate_no_push", False),
                    7: ("pure_unit", False), 8: ("pure_unit_dd", True), 9: ("pnl_u", False),
                    10: ("max_dd_u", True), 11: ("roi_pct", False),
                    12: ("max_losing_streak", True), 13: ("max_losing_days", True)}
    ref_values = [float(metrics.get("reference_26_27", {}).get("pure_unit", 0.0)) for _, metrics in rows]
    if ref_values:
        best_columns[14] = ("reference_26_27.pure_unit", False)
    rendered = [_std15_values(label, metrics) for label, metrics in rows]
    for index, (field, minimize) in best_columns.items():
        if field == "reference_26_27.pure_unit":
            values = ref_values
        else:
            values = [float(metrics.get(field, 0.0)) for _, metrics in rows]
        best = min(values) if minimize else max(values)
        for row_values, value in zip(rendered, values):
            if value == best:
                row_values[index] = f"**{row_values[index]}**"
    lines.extend("| " + " | ".join(values) + " |" for values in rendered)
    return lines


def render_leaderboard(rows: list[dict[str, str]]) -> str:
    lines = [
        "# 模型实验冠军总榜", "",
        "本页按北极星汇报临场现役 J1、真 T-20 与早盘 19:00 三轨 36 窗结果；评估口径见 [模型评估与实验规范](模型评估与实验规范.md)。", "",
        "排序先看上线红线，再依次比较不败率、实水最大回撤、连续亏损日、纯 unit 与实水 PnL。上线红线要求 Dev 三季全正、各季不败率不低于 55%、各季实水 PnL 不低于 -10u。", "",
        "## 北极星总排序", "",
        "| 排名 | 轨道 | Run | 红线通过 | 不败率 | 实水回撤 | 连亏日 | 纯 unit | 实水 PnL |",
        "| ---: | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    ordered_all = sorted(rows, key=_rank_key, reverse=True)
    for rank, row in enumerate(ordered_all, 1):
        report = _row_report(row)
        m = report.get("metrics", {})
        lines.append(f"| {rank} | {row.get('track', 'live')} | {row['run_name']} | {row.get('guard_pass', 'false')} | {m.get('unbeaten_rate', 0):.2f}% | {m.get('max_dd_u', 0):.3f} | {m.get('max_losing_days', 0)} | {m.get('pure_unit', 0):+.3f} | {m.get('pnl_u', 0):+.3f} |")
    lines.extend(["", "## 分轨冠军与标准北极星对照", ""])
    track_titles = {"live_j1": "现役临场 J1", "live": "临场 T-20", "early": "早盘 19:00"}
    anchor_names = {"live_j1": J1_RUN_NAME, "live": DEFAULT_RUN_NAME, "early": EARLY_RUN_NAME}
    for track in ("live_j1", "live", "early"):
        title = track_titles[track]
        track_rows = [row for row in rows if row.get("track", "live") == track]
        if not track_rows:
            continue
        champion = max(track_rows, key=_rank_key)
        champion_metrics = _row_report(champion).get("metrics", {})
        lines.extend([
            f"### {title}", "",
            f"冠军锚点：**{champion['run_name']}**。红线通过：{champion.get('guard_pass', 'false')}；Dev 不败率 {champion_metrics.get('unbeaten_rate', 0):.2f}%，纯 unit {champion_metrics.get('pure_unit', 0):+.3f}，实水 PnL {champion_metrics.get('pnl_u', 0):+.3f}u。",
            f"首发锚点：{anchor_names[track]}。26-27 是开放参考季，不参与 Dev 排名。", "",
            "#### 历史打擂榜", "",
        ])
        history_table = []
        for row in sorted(track_rows, key=_rank_key, reverse=True):
            report = _row_report(row)
            history_table.append((row["run_name"], report.get("metrics", {})))
        lines.extend(_std15_table(history_table))
        for row in sorted(track_rows, key=_rank_key, reverse=True):
            report = _row_report(row)
            lines.append(f"\n{row['run_name']} 相对首发锚点 ΔPnL {row.get('delta_pnl_u', '0')}u / ΔROI {row.get('delta_roi_pct', '0')}pp / ΔDD {row.get('delta_dd_u', '0')}u；新增/移除红黑走：{report.get('metrics', {}).get('diff_rbp', '历史记录未保存')}。")
        report = _row_report(champion)
        if track == "live" and report.get("live_j1_comparison"):
            j1 = report["live_j1_comparison"]
            lines.append(f"\n**现役 J1 对照：**T-20 正式单相对 `V3.3_live_j1_prod_baseline` 的新增/移除红黑走为 {j1['diff_rbp']}；Top-K 参考注数为 Dev {j1['topk_dev']} 单、26-27 {j1['topk_ref']} 单。")
        ablations = report.get("ablations", [])
        lines.extend(["", f"#### {title} 插件逐项体检", ""])
        lines.extend(_std15_table([(item["variant"], item) for item in ablations]))
        lines.extend(["", "#### 等量 Top-K", ""])
        topk_rows = report.get("topk", [])
        lines.extend(_std15_table([(f"{item['variant']} Top-K", item) for item in topk_rows]))
        if topk_rows:
            reference = report.get("live_j1_comparison", {}).get("topk_reference_run", "同轨基准")
            lines.append(f"\nTop-K 固定 Dev {topk_rows[0]['topk_dev']} 单、26-27 {topk_rows[0]['topk_ref']} 单；差异红黑走参考：{reference}。")
        lines.extend(["", f"#### {title} 真盘与推盘 × 球角牌", "",
                      "| 报价来源 | 类别 | 注数 | 红/黑/走 | 不败率 | 去走胜率 | 纯 unit | 纯 unit 回撤 | 实水 PnL | 实水回撤 | ROI | 连黑单 | 连亏日 |",
                      "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for item in report.get("slices", []):
            lines.append(f"| {item['origin']} | {item['mcat']} | {item['picks']} | {item['wins']}/{item['losses']}/{item['pushes']} | {item['unbeaten_rate']:.2f}% | {item['win_rate_no_push']:.2f}% | {item['pure_unit']:+.3f} | {item['pure_unit_dd']:.3f} | {item['pnl_u']:+.3f} | {item['max_dd_u']:.3f} | {item['roi_pct']:+.2f}% | {item['max_losing_streak']} | {item['max_losing_days']} |")
        lines.extend(["", f"#### {title} 分季出单率与兜底", "",
                      "| 赛季 | R5+ 有效场次 | 注数 | 出单率 | 不败率 | 实水 PnL | 纯 unit |",
                      "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        drift = report.get("drift", {})
        for season, item in drift.get("seasons", {}).items():
            lines.append(f"| {season} | {item['effective_matches_r5_plus']} | {item['picks']} | {item['pick_rate_pct']:.2f}% | {item['unbeaten_rate']:.2f}% | {item['pnl_u']:+.3f} | {item['pure_unit']:+.3f} |")
        if drift.get("alert"):
            lines.append(f"\n**告警：26-27 出单率较 Dev 均值下滑 {drift['reference_drop_pct']:.1f}%，超过 50% 门槛。**")
        else:
            lines.append(f"\n26-27 出单率相对 Dev 均值变化：下滑 {drift.get('reference_drop_pct', 0):.1f}%。")
        lines.append("")
    lines.extend(["## 使用命令", "",
                  "设置 OMP_NUM_THREADS、OPENBLAS_NUM_THREADS、MKL_NUM_THREADS、NUMEXPR_NUM_THREADS 与 PYTHONDONTWRITEBYTECODE 为 1。",
                  "运行三轨：python -B -u scripts/eval_benchmark.py --track all --plugin-ablation --append-leaderboard。",
                  "`--gate-scan` 会在内存中额外扫描 regular 门槛 1.6 / 1.7 / 1.8 / 1.9 / 2.0。", ""])
    return "\n".join(lines)


def update_leaderboard(row: dict[str, str], report: dict[str, Any]) -> None:
    """按 (track, run_name) 幂等覆盖，并相对同轨首发锚点计算差值。"""
    LEADERBOARD_CSV.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, str]] = []
    if LEADERBOARD_CSV.exists():
        with LEADERBOARD_CSV.open("r", encoding="utf-8-sig", newline="") as stream:
            existing = list(csv.DictReader(stream))
    by_key: dict[tuple[str, str], dict[str, str]] = {}
    for item in existing:
        item.setdefault("track", "live")
        item.setdefault("ablations_json", "[]")
        item.setdefault("northstar_json", "{}")
        by_key[(item.get("track", "live"), item["run_name"])] = item
    key = (row.get("track", "live"), row["run_name"])
    row.setdefault("track", "live")
    row["ablations_json"] = json.dumps(report["ablations"], ensure_ascii=False, sort_keys=True)
    row["northstar_json"] = json.dumps(report, ensure_ascii=False, sort_keys=True)
    previous = [item for row_key, item in by_key.items() if row_key != key]
    track_rows = [item for item in previous if item.get("track", "live") == row["track"]]
    anchor_name = {"live_j1": J1_RUN_NAME, "live": DEFAULT_RUN_NAME, "early": EARLY_RUN_NAME}.get(row["track"], row["run_name"])
    anchor = next((item for item in track_rows if item["run_name"] == anchor_name), None)
    if row["run_name"] == anchor_name or anchor is None:
        anchor = row
    row["delta_pnl_u"] = f"{float(row['pnl_u']) - float(anchor['pnl_u']):.3f}"
    row["delta_roi_pct"] = f"{float(row['roi_pct']) - float(anchor['roi_pct']):.2f}"
    row["delta_dd_u"] = f"{float(row['max_dd_u']) - float(anchor['max_dd_u']):.3f}"
    updated = previous + [row]
    with LEADERBOARD_CSV.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(updated)
    LEADERBOARD_MD.parent.mkdir(parents=True, exist_ok=True)
    LEADERBOARD_MD.write_text(render_leaderboard(updated), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="V3 统一 36 窗 OOF 评估与插件体检")
    parser.add_argument("--oof-dir", type=Path, default=DEFAULT_OOF_DIR, help="RawOOFStore 根目录")
    parser.add_argument("--name", default=DEFAULT_NAME, help="RawOOFStore 模型臂名称")
    parser.add_argument("--run-name", help="总榜记录名")
    parser.add_argument("--note", help="总榜备注")
    parser.add_argument("--append-leaderboard", action="store_true", help="幂等更新 CSV 并重渲染 Markdown 总榜")
    parser.add_argument("--plugin-ablation", action="store_true", help="生成裸模、插件阶梯与 LOO 对照")
    parser.add_argument("--track", choices=("live_j1", "live", "early", "both", "all"), default="live_j1", help="评测轨道，默认现役临场原生 J1")
    parser.add_argument("--dataset-path", type=Path, help="关联轮次数据集 Parquet 路径")
    parser.add_argument("--topk-dev", type=int, help="严格等量对照的 Dev 参考注数，默认同轨基准注数")
    parser.add_argument("--topk-ref", type=int, help="严格等量对照的 26-27 参考注数，默认同轨基准注数")
    parser.add_argument("--gate-scan", action="store_true", help="在内存中扫描 regular 门槛 1.6 至 2.0")
    args = parser.parse_args()
    active = json.loads(ACTIVE_PATH.read_text(encoding="utf-8-sig"))
    track_sets = {"both": ("live", "early"), "all": ("live_j1", "live", "early")}
    tracks = track_sets.get(args.track, (args.track,))
    j1_baseline: pd.DataFrame | None = None
    for track in tracks:
        defaults = {
            "live_j1": (J1_OOF_DIR, J1_NAME, J1_RUN_NAME, J1_DS, "线上原生 J1 临场 36 窗基线"),
            "live": (DEFAULT_OOF_DIR, DEFAULT_NAME, DEFAULT_RUN_NAME, LIVE_DS, "V3.3 F2/F5 临场 T-20 双 seed 36 窗基线"),
            "early": (EARLY_OOF_DIR, EARLY_NAME, EARLY_RUN_NAME, EARLY_DS, "CLEAN_EARLY_1900 早盘 19:00 36 窗基线"),
        }
        default_oof, default_name, default_run, default_ds, default_note = defaults[track]
        oof_dir, name = default_oof, default_name
        if len(tracks) == 1:
            if args.oof_dir != DEFAULT_OOF_DIR:
                oof_dir = args.oof_dir
            if args.name != DEFAULT_NAME:
                name = args.name
        oof_dir = oof_dir if oof_dir.is_absolute() else ROOT / oof_dir
        dataset_path = args.dataset_path or default_ds
        dataset_path = dataset_path if dataset_path.is_absolute() else ROOT / dataset_path
        run_name = args.run_name or (default_run if name == default_name else name)
        note = args.note or default_note
        print(f"\n开始评估 {track} 轨：{name}，OOF={oof_dir}", flush=True)
        oof = replay_oof(oof_dir, name, dataset_path, track)
        r5_pool = _r5_pool(oof, active)
        active_weeks, season_weeks, effective_matches = _week_context(r5_pool)
        base = r5_pool.loc[pd.to_numeric(r5_pool["hk_odds"], errors="coerce").ge(float(active.get("min_hk", 0.76)))].copy()
        specs = _variant_specs(active)
        track_regular, baseline_variant = _track_baseline_config(track, active)
        market_floors = _track_market_regular_thresholds(track, active)
        ablations = plugin_ablation(oof, active, base=base, active_weeks=active_weeks,
                                    season_weeks=season_weeks, gate_scan=args.gate_scan,
                                    score_min=track_regular, baseline_variant=baseline_variant,
                                    market_regular_thresholds=market_floors)
        selected = _select_variants(base, active, specs, score_min=track_regular, prepared=True,
                                    market_regular_thresholds=market_floors)
        baseline = selected[baseline_variant]
        topk_base = j1_baseline if track == "live" and args.track == "all" and j1_baseline is not None else baseline
        topk = topk_report(base, active, specs, topk_base, active_weeks, season_weeks,
                           args.topk_dev, args.topk_ref)
        metrics = _report_metrics(baseline, active_weeks, season_weeks)
        metrics["season_pnl_u"] = {season: metrics["season_metrics"][season]["pnl_u"] for season in DEV_SEASONS}
        slices = slice_report(baseline, active_weeks, season_weeks)
        drift = season_drift(r5_pool, baseline, season_weeks)
        report: dict[str, Any] = {"metrics": metrics, "ablations": ablations, "topk": topk,
                                  "slices": slices, "drift": drift, "effective_matches": effective_matches}
        if track == "live" and j1_baseline is not None:
            report["live_j1_comparison"] = {
                "diff_rbp": diff_rbp(j1_baseline, baseline),
                "topk_reference_run": J1_RUN_NAME,
                "topk_dev": int(j1_baseline["season"].astype(str).isin(DEV_SEASONS).sum()),
                "topk_ref": int(j1_baseline["season"].astype(str).eq(REFERENCE_SEASON).sum()),
            }
        row = _csv_row(track, run_name, note, oof_dir, name, metrics, report)
        print(f"\n{track} 标准北极星基准：{_std15_values(run_name, metrics)}", flush=True)
        print(f"红线通过={metrics['guard_pass']}，Top-K={topk[0]['topk_dev']}/{topk[0]['topk_ref']}，26-27 出单率变化={drift['reference_drop_pct']:.1f}%", flush=True)
        if drift["alert"]:
            print(f"告警：{track} 轨 26-27 出单率较 Dev 均值下降超过 50%", flush=True)
        if "live_j1_comparison" in report:
            print(f"相对现役 J1：{report['live_j1_comparison']['diff_rbp']}", flush=True)
        for item in ablations:
            print(f"{item['variant']}: 红/黑/走 {item['wins']}/{item['losses']}/{item['pushes']}，不败 {item['unbeaten_rate']}%，纯 unit {item['pure_unit']:+.3f}，实水 PnL {item['pnl_u']:+.3f}，DD {item['max_dd_u']:.3f}，diff {item['diff_rbp']}", flush=True)
        if args.append_leaderboard:
            update_leaderboard(row, report)
        if track == "live_j1":
            j1_baseline = baseline
    if args.append_leaderboard:
        print(f"总榜已更新：{LEADERBOARD_CSV} / {LEADERBOARD_MD}", flush=True)


if __name__ == "__main__":
    main()
