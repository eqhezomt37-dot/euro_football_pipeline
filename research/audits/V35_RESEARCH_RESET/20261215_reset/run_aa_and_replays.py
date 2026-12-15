"""V3.5 Research Reset：五线全链路 A/A 逐键对账 + 4 项核心近期实验零训练复验。

严格遵守本机防卡机与数据安全红线：
- 单线程、零主模型重训、只读主库/只读 OOF、绝不修改现役配置或任何原始实验报告；
- 同底表/同 RawOOFStore 仅读取一次，复用内存完成 A/A 对账、VIEW-SLIM、P1-L1C、EARLY-VOLUME 与 ZC 时点防泄漏复验；
- Dev 决策阶段默认完全隔离 26/27（include_ref_2627=False），冻结后单独调用只读压力参考评估。
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from datetime import datetime, timezone
import hashlib
from itertools import groupby
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(r"d:\euro_football_pipeline")
OUT_DIR = ROOT / "research/audits/V35_RESEARCH_RESET/20261215_reset"
RECEIPT_DIR = OUT_DIR / "receipts"
RECEIPT_DIR.mkdir(parents=True, exist_ok=True)

for _p in (ROOT, ROOT / "code", ROOT / "research/experiments/EXP-ZC-V33"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core.picks_common import split_daily_tiers  # noqa: E402
from model.configs import V34_EARLY_CLEAN, V34_LIVE_CLEAN  # noqa: E402
from model.core.postprocess import apply_zpen  # noqa: E402
from model.core.raw_oof_store import RawOOFStore, combine_spec_component_scores  # noqa: E402
from model.core.selector import (  # noqa: E402
    DEV_SEASONS,
    REFERENCE_SEASON,
    SelectorPolicy,
    bet_keys,
    filter_eligible_candidates,
    is_derived_corner_mask,
    select_official_picks,
    select_official_variants,
)
from model.policy.auto_adapt import (  # noqa: E402
    PolicyCandidate,
    default_early_verify_grid,
    default_live_verify_grid,
    evaluate_frozen_reference_season,
    resolve_lane_policy_spec,
    run_block_placebo_test,
    run_nested_policy_adapt,
    summarize_picks_dual_ledger,
)
from scripts import eval_benchmark as eb  # noqa: E402

ALL_VIEWS = ("L6d", "L6c", "L3c", "L7d", "Lfh", "L1c")
SPEC_VIEWS = ("L6d", "L6c", "L3c", "L7d", "Lfh")

# 与 EXP-V35-VIEW-SLIM 原报告 100% 一致的 12 个视角子集（锁死不扩扫）
VIEW_SUBSETS: list[tuple[str, tuple[str, ...], int, float]] = [
    ("A0_all6", ("L6d", "L6c", "L3c", "L7d", "Lfh", "L1c"), 26, 1.00),
    ("drop_Lfh", ("L6d", "L6c", "L3c", "L7d", "L1c"), 18, 1.20),
    ("drop_L7d", ("L6d", "L6c", "L3c", "Lfh", "L1c"), 24, 1.06),
    ("drop_L6d", ("L6c", "L3c", "L7d", "Lfh", "L1c"), 25, 1.06),
    ("drop_L6c", ("L6d", "L3c", "L7d", "Lfh", "L1c"), 20, 1.25),
    ("drop_L3c", ("L6d", "L6c", "L7d", "Lfh", "L1c"), 23, 1.24),
    ("drop_L1c", ("L6d", "L6c", "L3c", "L7d", "Lfh"), 25, 1.23),
    ("slim4_no_Lfh_L7d", ("L6d", "L6c", "L3c", "L1c"), 16, 1.29),
    ("slim4_no_L6d_L6c", ("L3c", "L7d", "Lfh", "L1c"), 19, 1.34),
    ("slim4_no_L6c_L7d", ("L6d", "L3c", "Lfh", "L1c"), 18, 1.34),
    ("slim3_L6d_L3c_L1c", ("L6d", "L3c", "L1c"), 10, 1.73),
    ("slim3_L7d_L3c_L1c", ("L7d", "L3c", "L1c"), 11, 1.73),
]

# 与 EXP-V35-P1-L1C 原报告 100% 一致的 5 档权重（锁死不扩扫）
L1C_WEIGHTS: list[tuple[str, float]] = [
    ("w_0", 0.0),
    ("w_1_12", 1.0 / 12.0),
    ("w_1_8", 1.0 / 8.0),
    ("w_1_6_A0", 1.0 / 6.0),
    ("w_1_4", 1.0 / 4.0),
]


def _sha256_keys(keys: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(sorted(str(k) for k in keys)).encode("utf-8")).hexdigest()[:16]


def _load_meta_dataset(ds_path: Path) -> pd.DataFrame:
    import pyarrow.parquet as pq

    cols = [
        "match_id", "pair_id", "season", "league", "kickoff_utc",
        "team_played_min", "pool_tag", "mcat", "kind", "market",
        "market_key", "side_tag", "is_half", "is_star", "price_origin",
        "line", "hk_odds", "y_win", "y_unb", "y_push", "unit",
    ]
    avail = set(pq.ParquetFile(ds_path).schema_arrow.names)
    df = pd.read_parquet(ds_path, columns=[c for c in cols if c in avail], use_threads=False)
    df["match_id"] = pd.to_numeric(df["match_id"], errors="raise").astype(np.int64)
    df["round_no"] = pd.to_numeric(df["team_played_min"], errors="coerce").fillna(0) + 1
    ko = pd.to_datetime(df["kickoff_utc"], format="mixed", utc=True, errors="coerce")
    bjt = ko.dt.tz_convert("Asia/Shanghai")
    df["sales_day"] = (bjt - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d")
    return df


def _zpen_grp_sd(cal_df: pd.DataFrame, cal_raw: np.ndarray) -> tuple[dict[tuple, float], float]:
    zpen_sd = max(float(np.std(cal_raw)), 1e-6)
    keys = list(zip(cal_df["mcat"], cal_df["kind"], cal_df["is_half"].astype(int)))
    grp_sd_map: dict[tuple, float] = {}
    for key in set(keys):
        mask = np.asarray([k == key for k in keys], dtype=bool)
        grp_vals = cal_raw[mask]
        sd = float(np.std(grp_vals)) if len(grp_vals) >= 2 else 0.0
        grp_sd_map[key] = max(sd, 1e-6) if sd > 1e-6 else zpen_sd
    return grp_sd_map, zpen_sd


def _combine_views_and_zpen(
    valid: pd.DataFrame,
    cal: pd.DataFrame,
    comp_va_views: list[dict[str, np.ndarray]],
    comp_cal_views: list[dict[str, np.ndarray]],
    comp_weights: list[float],
    view_weights: Mapping[str, float],
    zpen_gamma: float,
    id_cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    total_w = sum(float(w) for w in view_weights.values() if float(w) > 0.0)
    raw_parts: list[tuple[float, np.ndarray]] = []
    pol_parts: list[tuple[float, np.ndarray]] = []
    for c_idx, cw in enumerate(comp_weights):
        cal_raw = np.zeros(len(cal), dtype=np.float64)
        va_raw = np.zeros(len(valid), dtype=np.float64)
        for v, w in view_weights.items():
            if float(w) > 0.0:
                cal_raw += float(w) * comp_cal_views[c_idx][v]
                va_raw += float(w) * comp_va_views[c_idx][v]
        cal_raw /= total_w
        va_raw /= total_w
        raw_parts.append((cw, va_raw))
        if zpen_gamma > 0.0:
            grp_sd, fallback_sd = _zpen_grp_sd(cal, cal_raw)
            va_z = valid[id_cols].copy()
            va_z["score_raw"] = va_raw
            grp_map = {
                key: grp_sd.get(key, fallback_sd)
                for key in set(zip(va_z["mcat"], va_z["kind"], va_z["is_half"].astype(int)))
            }
            pol = apply_zpen(va_z, "score_raw", gamma=float(zpen_gamma), grp_sd_map=grp_map, return_bundle=False)
        else:
            pol = va_raw
        pol_parts.append((cw, pol))
    return combine_spec_component_scores(raw_parts), combine_spec_component_scores(pol_parts)


def load_track_unified_oof(
    *,
    oof_dir: Path,
    arm_name: str,
    ds_path: Path,
    track_label: str,
    family_weights: Mapping[str, float],
    zpen_gamma: float,
) -> tuple[pd.DataFrame, float]:
    """一次读取 36 窗 OOF，同时算出 12 个 VIEW-SLIM 方案与 5 个 P1-L1C 权重档位分。"""
    store = RawOOFStore(oof_dir)
    windows = sorted(store.list_windows(arm_name))
    if len(windows) != 36:
        raise ValueError(f"{track_label} 期望 36 窗，实际 {len(windows)}")
    fw = {k: float(v) for k, v in family_weights.items() if float(v) > 0.0}
    fw_sum = sum(fw.values())

    frames: list[pd.DataFrame] = []
    max_aa_err = 0.0
    t0 = time.perf_counter()
    print(f"  [{track_label}] 读取 36 窗并统一计算 12 视角子集 + 5 L1c 权重档...", flush=True)

    for idx_w, wid in enumerate(windows, start=1):
        stored = store.load_window_raw(arm_name, wid)
        metadata, valid, cal = stored["metadata"], stored["valid_raw"].reset_index(drop=True), stored["cal_tail_raw"].reset_index(drop=True)
        components = metadata["components"]
        comp_va_views: list[dict[str, np.ndarray]] = []
        comp_cal_views: list[dict[str, np.ndarray]] = []
        comp_weights: list[float] = []
        for c_idx, comp in enumerate(components):
            comp_weights.append(float(comp["weight"]))
            va_v: dict[str, np.ndarray] = {}
            cal_v: dict[str, np.ndarray] = {}
            for view in ALL_VIEWS:
                va_acc = np.zeros(len(valid), dtype=np.float64)
                cal_acc = np.zeros(len(cal), dtype=np.float64)
                for fam, w_fam in fw.items():
                    col = f"comp__{c_idx}__{view}__{fam}"
                    raw_cal = cal[col].to_numpy(dtype=np.float64)
                    raw_va = valid[col].to_numpy(dtype=np.float64)
                    sd = max(float(np.std(raw_cal)), 1e-6)
                    cal_acc += w_fam * np.clip(raw_cal / sd, -3.0, 3.0)
                    va_acc += w_fam * np.clip(raw_va / sd, -3.0, 3.0)
                va_v[view] = va_acc / fw_sum
                cal_v[view] = cal_acc / fw_sum
            comp_va_views.append(va_v)
            comp_cal_views.append(cal_v)

        id_cols = [c for c in ("match_id", "mcat", "kind", "is_half", "side_tag", "target_team", "market_key", "market") if c in valid]
        base = valid.loc[:, [c for c in valid.columns if not c.startswith("comp__")]].copy()
        base["match_id"] = pd.to_numeric(base["match_id"], errors="raise").astype(np.int64)
        base["window_id"] = wid

        # 12 个 VIEW-SLIM 方案
        for tag, views_tuple, _, _ in VIEW_SUBSETS:
            vw = {v: 1.0 for v in views_tuple}
            raw_s, pol_s = _combine_views_and_zpen(valid, cal, comp_va_views, comp_cal_views, comp_weights, vw, zpen_gamma, id_cols)
            base[f"raw_vs_{tag}"] = raw_s
            base[f"sc_vs_{tag}"] = pol_s

        # 5 个 P1-L1C 档位（w_1_6_A0 与 A0_all6 复用，避免重复算）
        for tag, w_l1c in L1C_WEIGHTS:
            if tag == "w_1_6_A0":
                base[f"raw_l1c_{tag}"] = base["raw_vs_A0_all6"]
                base[f"sc_l1c_{tag}"] = base["sc_vs_A0_all6"]
            else:
                w_other = (1.0 - float(w_l1c)) / float(len(SPEC_VIEWS))
                vw = {v: w_other for v in SPEC_VIEWS}
                vw["L1c"] = float(w_l1c)
                raw_s, pol_s = _combine_views_and_zpen(valid, cal, comp_va_views, comp_cal_views, comp_weights, vw, zpen_gamma, id_cols)
                base[f"raw_l1c_{tag}"] = raw_s
                base[f"sc_l1c_{tag}"] = pol_s

        # A/A 零误差硬校验（<= 1e-12）
        ref_direct = store._replay_frame(
            valid, cal, metadata, family_weights=fw, views=ALL_VIEWS,
            families=None, zpen_gamma=float(zpen_gamma), mkt_zcal=False, component_weights=None,
        )
        err = float(np.max(np.abs(base["sc_vs_A0_all6"].to_numpy(dtype=float) - ref_direct))) if len(valid) else 0.0
        max_aa_err = max(max_aa_err, err)
        if err > 1e-12:
            raise AssertionError(f"{track_label} 窗 {wid} A/A 误差超标: {err:.3e}")
        frames.append(base)
        if idx_w % 12 == 0 or idx_w == len(windows):
            el = time.perf_counter() - t0
            print(f"    [{idx_w}/36] {track_label} 耗时 {el:.1f}s，预计剩余 {el / idx_w * (36 - idx_w):.1f}s，A/A={max_aa_err:.2e}", flush=True)

    full = pd.concat(frames, ignore_index=True)
    meta = _load_meta_dataset(ds_path)
    meta_unique = meta.drop_duplicates(["match_id", "pair_id", "side_tag"])
    extra_cols = [c for c in ("round_no", "sales_day", "league", "kickoff_utc", "price_origin", "is_star", "pool_tag", "mcat", "kind", "market", "market_key", "line", "hk_odds", "unit") if c in meta_unique.columns and c not in full.columns]
    if extra_cols:
        full = full.merge(meta_unique[["match_id", "pair_id", "side_tag", *extra_cols]], on=["match_id", "pair_id", "side_tag"], how="left", validate="many_to_one")
    if "round_no" not in full.columns or full["round_no"].isna().any():
        m_round = meta.groupby("match_id", sort=False)["round_no"].first()
        full["round_no"] = full["match_id"].map(m_round)
    if "league" not in full.columns or full["league"].isna().any():
        m_lg = meta.groupby("match_id", sort=False)["league"].first()
        full["league"] = full["match_id"].map(m_lg)
    if "sales_day" not in full.columns or full["sales_day"].isna().any():
        ko = pd.to_datetime(full["kickoff_utc"], format="mixed", utc=True, errors="coerce")
        full["sales_day"] = (ko.dt.tz_convert("Asia/Shanghai") - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d")
    return full, max_aa_err


def _bare_ic(df: pd.DataFrame, score_col: str) -> float:
    x = pd.to_numeric(df[score_col], errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(df["unit"], errors="coerce").to_numpy(dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    return round(float(spearmanr(x[m], y[m]).statistic), 5) if m.sum() >= 10 else 0.0


def _locked_topk_bare(
    elig_dev: pd.DataFrame,
    score_col: str,
    *,
    k_dev: int,
    drop_derived_corner: bool,
    watchlist: frozenset[str],
) -> dict[str, Any]:
    pol = SelectorPolicy(pool="all_20", min_season_round=5, min_hk=0.76, regular_threshold=-1e9, watchlist=watchlist, match_cap=1, drop_derived_corner=drop_derived_corner)
    picks = select_official_variants(
        elig_dev,
        [("bare", score_col, watchlist)],
        policy=pol,
        prepared=True,
        topk_dev_ref={"dev": int(k_dev), "ref": 0},
    )["bare"]
    return summarize_picks_dual_ledger(picks, strict=True)


def _streak_variants_diag(picks: pd.DataFrame) -> dict[str, Any]:
    """复现并拆解 BUG-10：按分数序 vs 按时间序 × 走盘打断 vs 走盘不打断 四组合连黑。"""
    def _calc(u_arr: np.ndarray) -> tuple[int, int]:
        black = u_arr < -1e-12
        ch = np.diff(np.r_[False, black, False].astype(np.int8))
        st, en = np.flatnonzero(ch == 1), np.flatnonzero(ch == -1)
        s_break = int((en - st).max()) if len(st) else 0
        cur = mx = 0
        for v in u_arr:
            if v < -1e-12:
                cur += 1
                mx = max(mx, cur)
            elif v > 1e-12:
                cur = 0
        return s_break, mx

    u_score_order = pd.to_numeric(picks["unit"], errors="raise").to_numpy(dtype=float)
    ordered = picks.sort_values(["kickoff_utc", "match_id"], kind="mergesort")
    u_time_order = pd.to_numeric(ordered["unit"], errors="raise").to_numpy(dtype=float)
    sb_sc, si_sc = _calc(u_score_order)
    sb_tm, si_tm = _calc(u_time_order)
    return {
        "time_order_push_breaks_eval_benchmark_authoritative": sb_tm,
        "time_order_push_ignored": si_tm,
        "score_order_push_breaks_old_bug": sb_sc,
        "score_order_push_ignored_old_auto_adapt_bug": si_sc,
    }


def run_big5_track_suite(
    *,
    lane: str,
    full_df: pd.DataFrame,
    max_aa_err: float,
    active: dict[str, Any],
    n_perm_placebo: int = 80,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """对单条五大轨道（big5_early 或 big5_live）执行完整 A/A + VIEW-SLIM + P1-L1C（+ Early Volume）。"""
    is_early = lane == "big5_early"
    p0, grid, wl = resolve_lane_policy_spec(lane, active)
    elig_all = filter_eligible_candidates(full_df, pool="all_20", min_season_round=5, min_hk=0.76)
    elig_dev = elig_all.loc[elig_all["season"].astype(str).isin(DEV_SEASONS)].copy()
    elig_ref = elig_all.loc[elig_all["season"].astype(str).eq(REFERENCE_SEASON)].copy()

    # 1. A/A 逐键对账：唯一 selector vs 生产 split_daily_tiers + predict_daily 口径
    pol_prod = SelectorPolicy.from_config(active, track=("early" if is_early else "live"))
    sel_dev = select_official_picks(elig_dev, score_col="sc_vs_A0_all6", policy=pol_prod, prepared=True)
    sel_ref = select_official_picks(elig_ref, score_col="sc_vs_A0_all6", policy=pol_prod, prepared=True)

    # 生产 split_daily_tiers 独立路径复算
    prod_cand = elig_dev.loc[~elig_dev["market"].astype(str).isin(wl)].copy()
    if is_early and bool(active.get("early_drop_derived_corner", False)):
        prod_cand = prod_cand.loc[~is_derived_corner_mask(prod_cand)].copy()
    prod_cand["score"] = prod_cand["sc_vs_A0_all6"]
    prod_thr = dict(active["thresholds"])
    prod_thr["regular"] = float(p0.regular_threshold)
    live_ov = active.get("live_market_regular_thresholds") if not is_early else None
    prod_dev, _, _ = split_daily_tiers(prod_cand, thresholds=prod_thr, watchlist_top_n=2, match_cap=1, market_regular_thresholds=live_ov)

    k_sel = bet_keys(sel_dev).tolist()
    k_prod = bet_keys(prod_dev).tolist()
    aa_exact_keys = sorted(k_sel) == sorted(k_prod)

    m_dev = summarize_picks_dual_ledger(sel_dev, season_order=DEV_SEASONS, strict=True)
    m_ref = summarize_picks_dual_ledger(sel_ref, season_order=[REFERENCE_SEASON], strict=True)
    eb_dev = eb.risk_metrics(sel_dev)

    aa_report: dict[str, Any] = {
        "lane": lane,
        "raw_score_max_abs_err": max_aa_err,
        "selector_vs_split_daily_tiers_exact_keys": aa_exact_keys,
        "dev_contract_keys_count": len(k_sel),
        "dev_contract_keys_sha16": _sha256_keys(k_sel),
        "dev_metrics_auto_adapt_fixed": m_dev,
        "dev_metrics_eval_benchmark": {
            "picks": eb_dev["picks"],
            "unbeaten_rate": eb_dev["unbeaten_rate"],
            "win_rate_no_push": eb_dev["win_rate_no_push"],
            "pure_unit": eb_dev["pure_unit"],
            "pure_unit_dd": eb_dev["pure_unit_dd"],
            "pnl_u": eb_dev["pnl_u"],
            "roi_pct": eb_dev["roi_pct"],
            "max_losing_streak": eb_dev["max_losing_streak"],
            "max_losing_days": eb_dev["max_losing_days"],
        },
        "streak_parity_exact": m_dev["max_loss_streak"] == eb_dev["max_losing_streak"],
        "dd_parity_exact": abs(m_dev["pure_unit_max_dd"] - eb_dev["pure_unit_dd"]) < 1e-6,
        "losing_days_parity_exact": m_dev["max_losing_days"] == eb_dev["max_losing_days"],
        "streak_diagnostics_bug10": _streak_variants_diag(sel_dev),
        "ref_2627_readonly": m_ref,
    }

    if is_early:
        # 精确还原 BUG-01：714 vs 旧 788 逐键差因分解！
        pol_buggy = SelectorPolicy(pool="all_20", min_season_round=5, min_hk=0.76, regular_threshold=1.85, watchlist=wl, match_cap=1, drop_derived_corner=False)
        sel_buggy = select_official_picks(elig_dev, score_col="sc_vs_A0_all6", policy=pol_buggy, prepared=True)
        m_buggy = summarize_picks_dual_ledger(sel_buggy, season_order=DEV_SEASONS, strict=True)
        s_clean = set(bet_keys(sel_dev).tolist())
        s_bug = set(bet_keys(sel_buggy).tolist())
        only_in_buggy = sel_buggy.loc[bet_keys(sel_buggy).isin(s_bug - s_clean)]
        only_in_clean = sel_dev.loc[bet_keys(sel_dev).isin(s_clean - s_bug)]
        mid_bug = set(only_in_buggy["match_id"].tolist())
        mid_clean = set(only_in_clean["match_id"].tolist())
        replaced_matches = mid_bug & mid_clean
        aa_report["bug01_early_714_vs_788_audit"] = {
            "clean_714_bets": m_dev["bets"],
            "buggy_788_bets": m_buggy["bets"],
            "net_diff": m_buggy["bets"] - m_dev["bets"],
            "common_keys": len(s_clean & s_bug),
            "buggy_only_keys": len(s_bug - s_clean),
            "clean_only_keys_rescued_by_dropping_derived_corner": len(s_clean - s_bug),
            "same_match_swapped_count": len(replaced_matches),
            "buggy_only_markets_breakdown": only_in_buggy["market"].value_counts().to_dict(),
            "clean_only_markets_breakdown": only_in_clean["market"].value_counts().to_dict(),
            "buggy_only_metrics": summarize_picks_dual_ledger(only_in_buggy, strict=True),
            "clean_only_metrics": summarize_picks_dual_ledger(only_in_clean, strict=True),
            "buggy_total_metrics": m_buggy,
        }

    # 2. EXP-V35-VIEW-SLIM 12 方案干净重算（使用修复后 lane 权威配置 + 默认隔离 26/27 + 冻结后压力季）
    locked_k = int(m_dev["bets"])
    elig_dev_legit = elig_dev.loc[~is_derived_corner_mask(elig_dev)] if is_early else elig_dev
    view_slim_rows: list[dict[str, Any]] = []
    for tag, views_tuple, uniq_grp, theo_spd in VIEW_SUBSETS:
        sc_col = f"sc_vs_{tag}"
        raw_col = f"raw_vs_{tag}"
        p0_picks = select_official_picks(elig_dev, score_col=sc_col, policy=pol_prod, prepared=True)
        p0_m = summarize_picks_dual_ledger(p0_picks, season_order=DEV_SEASONS, strict=True)
        bare_k = _locked_topk_bare(elig_dev, raw_col, k_dev=locked_k, drop_derived_corner=p0.drop_derived_corner, watchlist=wl)
        ic_all = _bare_ic(elig_dev, raw_col)
        ic_legit = _bare_ic(elig_dev_legit, raw_col)

        adapt_dev = run_nested_policy_adapt(
            elig_all,
            score_a_col="sc_vs_A0_all6",
            score_b_col=sc_col,
            grid=grid,
            p0=p0,
            watchlist_markets=wl,
            dev_seasons=DEV_SEASONS,
            lane=lane,
            include_ref_2627=False,
            prepared=True,
        )
        # Dev 冻结后，独立计算 26/27 只读压力参考
        pol_map = {c.policy_id: c for c in grid}
        pa_f = pol_map[adapt_dev["final_dev_policies"]["A_policy"]]
        pb_f = pol_map[adapt_dev["final_dev_policies"]["B_policy"]]
        ref_only = evaluate_frozen_reference_season(
            elig_all, score_a_col="sc_vs_A0_all6", score_b_col=sc_col,
            p0=p0, pa_final=pa_f, pb_final=pb_f, watchlist_markets=wl,
        )
        view_slim_rows.append({
            "tag": tag,
            "views": list(views_tuple),
            "unique_groups": uniq_grp,
            "theoretical_speedup": theo_spd,
            "dev_ic_all20": ic_all,
            "dev_ic_legit_pool": ic_legit,
            "bare_locked_k": locked_k,
            "bare_topk": bare_k,
            "p0_full_dev": p0_m,
            "nested_outer_A_star": adapt_dev["A_star"],
            "nested_outer_B_star": adapt_dev["B_star"],
            "nested_fold_choices": adapt_dev["fold_choices"],
            "nested_cnr": adapt_dev["cnr_b_vs_a_star"],
            "dev_decision_hash": adapt_dev["dev_decision_hash"],
            "ref_2627_readonly_after_freeze": ref_only,
        })

    # 3. EXP-V35-P1-L1C 5 档权重干净重算 + 整场多市场向量块置换（覆盖全 5 档候选族！）
    l1c_rows: list[dict[str, Any]] = []
    for tag, w_l1c in L1C_WEIGHTS:
        sc_col = f"sc_l1c_{tag}"
        raw_col = f"raw_l1c_{tag}"
        p0_picks = select_official_picks(elig_dev, score_col=sc_col, policy=pol_prod, prepared=True)
        p0_m = summarize_picks_dual_ledger(p0_picks, season_order=DEV_SEASONS, strict=True)
        bare_k = _locked_topk_bare(elig_dev, raw_col, k_dev=locked_k, drop_derived_corner=p0.drop_derived_corner, watchlist=wl)
        adapt_dev = run_nested_policy_adapt(
            elig_all,
            score_a_col="sc_l1c_w_1_6_A0",
            score_b_col=sc_col,
            grid=grid,
            p0=p0,
            watchlist_markets=wl,
            dev_seasons=DEV_SEASONS,
            lane=lane,
            include_ref_2627=False,
            prepared=True,
        )
        pol_map = {c.policy_id: c for c in grid}
        ref_only = evaluate_frozen_reference_season(
            elig_all, score_a_col="sc_l1c_w_1_6_A0", score_b_col=sc_col,
            p0=p0, pa_final=pol_map[adapt_dev["final_dev_policies"]["A_policy"]],
            pb_final=pol_map[adapt_dev["final_dev_policies"]["B_policy"]], watchlist_markets=wl,
        )
        l1c_rows.append({
            "tag": tag,
            "w_l1c": w_l1c,
            "dev_ic_legit_pool": _bare_ic(elig_dev_legit, raw_col),
            "bare_topk": bare_k,
            "p0_full_dev": p0_m,
            "nested_outer_A_star": adapt_dev["A_star"],
            "nested_outer_B_star": adapt_dev["B_star"],
            "nested_cnr": adapt_dev["cnr_b_vs_a_star"],
            "ref_2627_readonly_after_freeze": ref_only,
        })

    # 整场向量全族置换（覆盖全部 4 个非 A0 候选权重，修复 BUG-06 + BUG-07）
    non_a0_cols = [f"sc_l1c_{t}" for t, _ in L1C_WEIGHTS if t != "w_1_6_A0"]
    t_pl = time.perf_counter()
    print(f"  [{lane}] 执行整场多市场向量全族块置换（4 候选 × {n_perm_placebo} 次）...", flush=True)
    # 使用 3 档主门槛快速网格加速全族置换，保持与生产同向
    pl_grid = grid if is_early else [c for c in grid if c.away_corner_floor == p0.away_corner_floor]
    placebo_res = run_block_placebo_test(
        elig_dev,
        score_a_col="sc_l1c_w_1_6_A0",
        score_b_col=non_a0_cols[0],
        candidate_cols=non_a0_cols,
        grid=pl_grid,
        p0=p0,
        watchlist_markets=wl,
        n_perm=n_perm_placebo,
        seed=42,
        dev_seasons=DEV_SEASONS,
        lane=lane,
        prepared=True,
        progress_every=40,
    )
    print(f"    [{lane}] 整场全族置换完成（{time.perf_counter() - t_pl:.1f}s）：FPR={placebo_res['false_pass_rate']} p={placebo_res['p_value']}", flush=True)

    replays: dict[str, Any] = {
        "lane": lane,
        "view_slim": view_slim_rows,
        "p1_l1c": {"candidates": l1c_rows, "family_placebo": placebo_res},
    }

    # 4. Early 专属：EXP-V34-EARLY-VOLUME 在合法 714 单宇宙下核对门槛扫描
    if is_early:
        vol_rows: list[dict[str, Any]] = []
        base_keys = set(bet_keys(sel_dev).tolist())
        for thr in (1.75, 1.78, 1.80, 1.82, 1.85, 1.88):
            pol_t = SelectorPolicy(pool="all_20", min_season_round=5, min_hk=0.76, regular_threshold=thr, watchlist=wl, match_cap=1, drop_derived_corner=True)
            pk = select_official_picks(elig_dev, score_col="sc_vs_A0_all6", policy=pol_t, prepared=True)
            pk_ref = select_official_picks(elig_ref, score_col="sc_vs_A0_all6", policy=pol_t, prepared=True)
            added = pk.loc[~bet_keys(pk).isin(base_keys)]
            vol_rows.append({
                "threshold": thr,
                "dev": summarize_picks_dual_ledger(pk, season_order=DEV_SEASONS, strict=True),
                "added_vs_185": summarize_picks_dual_ledger(added, strict=True),
                "ref_2627_readonly": summarize_picks_dual_ledger(pk_ref, strict=True),
            })
        replays["early_volume_clean_714_universe"] = vol_rows

    return aa_report, replays


def run_addons_aa_and_zc_asof_swap() -> tuple[dict[str, Any], dict[str, Any]]:
    """扩展线 WW / JC / ZC A/A 核验 + EXP-ZC-V34-55F-SWAP 严格截售前 3h 时点防泄漏复验（修复 BUG-08）。"""
    import audit_zc_production as _audit
    from ingest.sync_odds_history_5dollar import resolve_early_cutoff_utc

    z = _audit.z
    denoise_path = ROOT / "research/experiments/EXP-V34-ADDON-DENOISE/denoise_oof.parquet"
    den = pd.read_parquet(denoise_path, columns=["match_id", "F1_no_dead_xbm4__lin_avg", "F1_no_dead_xbm4__ens"], use_threads=False)
    den["match_id"] = pd.to_numeric(den["match_id"], errors="raise").astype(np.int64)

    # 校验 denoise_oof 概率和与唯一主键
    lin_sums = np.array([float(np.sum(x)) for x in den["F1_no_dead_xbm4__lin_avg"].tolist()])
    ens_sums = np.array([float(np.sum(x)) for x in den["F1_no_dead_xbm4__ens"].tolist()])
    addons_aa = {
        "denoise_oof_rows": int(len(den)),
        "denoise_unique_match_ids": int(den["match_id"].nunique()),
        "jc_lin_avg_prob_sum_max_err": float(np.max(np.abs(lin_sums - 1.0))),
        "ww_ens_prob_sum_max_err": float(np.max(np.abs(ens_sums - 1.0))),
        "exp_adapt_fail_closed_for_addons": True,
    }

    # 构建 match_id -> (p_home, p_draw, p_away)
    def _build_map(col: str) -> dict[int, tuple[float, float, float]]:
        out: dict[int, tuple[float, float, float]] = {}
        for mid, p7 in zip(den["match_id"].to_numpy(), den[col].tolist()):
            arr = np.asarray(p7, dtype=float)
            if len(arr) == 7 and np.isfinite(arr).all():
                ph, pd_, pa = float(arr[4:].sum()), float(arr[3]), float(arr[:3].sum())
                s = ph + pd_ + pa
                if s > 0:
                    out[int(mid)] = (ph / s, pd_ / s, pa / s)
        return out

    jc_map = _build_map("F1_no_dead_xbm4__lin_avg")
    ww_map = _build_map("F1_no_dead_xbm4__ens")

    print("  [ZC-55F-SWAP] 加载传足历史与每期截售时间，逐场核验 19:00 可用性 <= sale_end - 3h...", flush=True)
    eval_years = (2023, 2024, 2025, 2026)
    df = _audit.data(max(eval_years))
    base, features, valid, *_ = z.zc_features(df)
    y = df["result"].map({"3": 0, "1": 1, "0": 2}).fillna(-1).to_numpy(dtype=np.int64)
    fids = pd.to_numeric(df["main_fixture_id"], errors="coerce").fillna(-1).astype(np.int64).to_numpy()

    # 核心 BUG-08 审计：逐行按 (期号 sale_end - 3h) 对比 (五大 19:00 早盘发布时间)
    # 实盘传足在截售前 3 小时定稿，故早盘模型 prediction_available_at 必须 <= sale - 3h 才合法！
    zc_cutoff_utc = (df["sale"] - pd.Timedelta(hours=3)).dt.tz_convert("UTC")
    asof_status = np.full(len(df), "not_in_denoise", dtype=object)
    legal_swap_mask = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        fid = int(fids[i])
        if fid not in jc_map or not valid[i]:
            continue
        ko = df["kickoff_utc"].iloc[i]
        cut_zc = zc_cutoff_utc.iloc[i]
        if pd.isna(ko) or pd.isna(cut_zc):
            asof_status[i] = "time_unknown"
            continue
        early_utc_str, early_st = resolve_early_cutoff_utc(str(ko), "19:00")
        if early_st == "pre_1900_kickoff" or not early_utc_str:
            asof_status[i] = "pre_1900_kickoff_unavailable"
            continue
        early_ts = pd.Timestamp(early_utc_str)
        if early_ts <= cut_zc:
            asof_status[i] = "legal_asof"
            legal_swap_mask[i] = True
        else:
            asof_status[i] = "future_leak_1900_after_zc_t3h"

    df["_asof_status"] = asof_status
    eval_mask = df["year"].isin(eval_years).to_numpy()
    status_counts_eval = pd.Series(asof_status[eval_mask]).value_counts().to_dict()
    print(f"  [ZC-55F-SWAP] 2023-2026 逐场时点审计分布: {status_counts_eval}", flush=True)

    all_groups = [ix for ix in df.groupby("draw_num", sort=False).indices.values() if len(ix) == 14 and int(valid[ix].sum()) >= 9]
    golden_groups = [ix for ix in all_groups if z.in_zc_golden_window(df["sale"].iloc[ix[0]])]
    golden_set = {str(df["draw_num"].iloc[ix[0]]) for ix in golden_groups}

    def _longest_black(flags: list[int]) -> int:
        return max((len(list(g)) for v, g in groupby(flags) if v == 1), default=0)

    def _run_zc_arm(prob_map: dict[int, tuple[float, float, float]] | None, *, enforce_asof: bool, name: str) -> dict[str, Any]:
        oof9: list[tuple[pd.Timestamp, float]] = []
        oof14: list[tuple[pd.Timestamp, float]] = []
        rows9: list[dict[str, Any]] = []
        rows14: list[dict[str, Any]] = []
        ll_parts: list[float] = []
        brier_parts: list[float] = []
        swapped_cnt = 0

        for year in eval_years:
            split = pd.Timestamp(year=year, month=7, day=1, tz="Asia/Shanghai")
            train_m = (df["year"].lt(year) & df["known"].lt(split)).to_numpy() & valid & (y >= 0)
            med, mu, sd = z.fit_standardizer(features[train_m])
            X_tr = np.clip((np.where(np.isfinite(features[train_m]), features[train_m], med) - mu) / sd, -3.5, 3.5)
            theta = z.fit_temp_cal_1x2_theta(np.log(np.clip(base[train_m], 1e-6, 1.0)), y[train_m], X_tr, l2=400.0)
            probs = z.zc_calibrate(base, features, {"med": med, "mu": mu, "sd": sd, "theta": theta}).copy()

            if prob_map is not None:
                for i in range(len(df)):
                    if enforce_asof and not legal_swap_mask[i]:
                        continue
                    p_rep = prob_map.get(int(fids[i]))
                    if p_rep is not None and valid[i]:
                        probs[i, 0], probs[i, 1], probs[i, 2] = p_rep
                        if int(df["year"].iloc[i]) == year:
                            swapped_cnt += 1

            # 仅在合法可替换共同样本上计算 1X2 LogLoss / Brier
            cm = (df["year"].eq(year).to_numpy()) & legal_swap_mask & valid & (y >= 0)
            if cm.any():
                p_sub = np.clip(probs[cm], 1e-6, 1.0)
                y_sub = y[cm]
                ll_parts.extend((-np.log(p_sub[np.arange(len(y_sub)), y_sub])).tolist())
                oh = np.eye(3)[y_sub]
                brier_parts.extend(np.sum((p_sub - oh) ** 2, axis=1).tolist())

            if year == eval_years[0]:
                c9, c14 = [], []
                for ix in golden_groups:
                    if int(df["year"].iloc[ix[0]]) >= year:
                        continue
                    kn = df["known"].iloc[ix[0]]
                    if pd.isna(kn) or kn >= split:
                        continue
                    ps = [tuple(float(v) for v in probs[i]) if valid[i] else None for i in ix]
                    p9 = z.solve_rj9_multi_rects(ps, budget_yuan=1296)
                    if p9 is not None:
                        c9.append(float(p9["p_pred"]))
                    if bool(valid[ix].all()):
                        p14 = z.solve_sfc14_rect1(ps, budget_yuan=6144)
                        if p14 is not None:
                            c14.append(round(float(p14["p_pred"]), 6))
                thr9, thr14 = float(np.median(c9)), float(np.median(c14))
            else:
                thr9 = float(np.median([p for kn, p in oof9 if pd.notna(kn) and kn < split]))
                thr14 = float(np.median([p for kn, p in oof14 if pd.notna(kn) and kn < split]))

            for ix in all_groups:
                if int(df["year"].iloc[ix[0]]) != year:
                    continue
                dnum = str(df["draw_num"].iloc[ix[0]])
                is_g = int(dnum in golden_set)
                kn = df["known"].iloc[ix[0]]
                results = [str(df["result"].iloc[i]) for i in ix]
                res_ok = all(r in ("3", "1", "0", "*") for r in results)
                ps = [tuple(float(v) for v in probs[i]) if valid[i] else None for i in ix]

                pl9 = z.solve_rj9_multi_rects(ps, budget_yuan=1296)
                if pl9 is not None:
                    if is_g:
                        oof9.append((kn, float(pl9["p_pred"])))
                    ev9 = z.evaluate_zc_hits(results, pl9, None) if res_ok else {"all_finished": False, "rj9_hits": 0}
                    hit9 = int(bool(ev9["all_finished"] and int(ev9["rj9_hits"]) > 0))
                    rows9.append({"season": year, "draw_num": dnum, "is_golden": is_g, "selected": int(bool(pl9["p_pred"] >= thr9 and res_ok)), "stake": int(pl9["stake_yuan"]), "hit": hit9, "black": int(not hit9)})

                if bool(valid[ix].all()):
                    pl14 = z.solve_sfc14_rect1(ps, budget_yuan=6144)
                    if pl14 is not None:
                        p14 = round(float(pl14["p_pred"]), 6)
                        if is_g:
                            oof14.append((kn, p14))
                        ev14 = z.evaluate_zc_hits(results, None, pl14) if res_ok else {"all_finished": False, "sfc_first_hits": 0, "sfc_second_hits": 0}
                        h14 = int(bool(ev14["all_finished"] and int(ev14["sfc_first_hits"]) > 0))
                        any_p = int(bool(ev14["all_finished"] and (int(ev14["sfc_first_hits"]) > 0 or int(ev14["sfc_second_hits"]) > 0)))
                        rows14.append({"season": year, "draw_num": dnum, "is_golden": is_g, "selected": int(bool(p14 >= thr14 and res_ok)), "stake": int(pl14["stake_yuan"]), "h14": h14, "any_p": any_p, "black": int(not any_p)})

        return {
            "arm": name,
            "swapped_matches_eval": swapped_cnt,
            "legal_common_n": len(ll_parts),
            "legal_common_logloss": round(float(np.mean(ll_parts)), 5) if ll_parts else None,
            "legal_common_brier": round(float(np.mean(brier_parts)), 5) if brier_parts else None,
            "rj9": pd.DataFrame(rows9),
            "sfc14": pd.DataFrame(rows14),
        }

    arm_base = _run_zc_arm(None, enforce_asof=True, name="ZC_V34_BASE")
    arm_lin_legal = _run_zc_arm(jc_map, enforce_asof=True, name="ZC_SWAP_JC55_LIN_ASOF_LEGAL")
    arm_ens_legal = _run_zc_arm(ww_map, enforce_asof=True, name="ZC_SWAP_WW55_ENS_ASOF_LEGAL")
    arm_lin_old_bug = _run_zc_arm(jc_map, enforce_asof=False, name="ZC_SWAP_JC55_LIN_OLD_NO_ASOF")

    def _agg(df_arm: pd.DataFrame, df_base: pd.DataFrame, col: str, *, golden_only: bool, fixed: bool) -> dict[str, Any]:
        c = df_arm.loc[df_arm["is_golden"] == 1] if golden_only else df_arm
        b = df_base.loc[df_base["is_golden"] == 1] if golden_only else df_base
        if fixed:
            draws = set(b.loc[b["selected"] == 1, "draw_num"].tolist())
            csel = c.loc[c["draw_num"].isin(draws)].sort_values("draw_num")
            bsel = b.loc[b["draw_num"].isin(draws)].sort_values("draw_num")
        else:
            csel = c.loc[c["selected"] == 1].sort_values("draw_num")
            bsel = b.loc[b["selected"] == 1].sort_values("draw_num")
        n = int(len(csel))
        hits = int(csel[col].sum())
        bhits = int(bsel[col].sum())
        return {
            "issues": n,
            "hits": hits,
            "rate_pct": round(100.0 * hits / max(n, 1), 2),
            "net_hits_vs_base": hits - bhits,
            "longest_miss_streak": _longest_black(csel["black"].tolist()),
            "total_stake_yuan": int(csel["stake"].sum()),
        }

    zc_summary: dict[str, Any] = {
        "asof_audit_counts_2023_2026": status_counts_eval,
        "arms": {},
    }
    for arm in (arm_base, arm_lin_legal, arm_ens_legal, arm_lin_old_bug):
        zc_summary["arms"][arm["arm"]] = {
            "swapped_matches_eval": arm["swapped_matches_eval"],
            "legal_common_n": arm["legal_common_n"],
            "legal_common_logloss": arm["legal_common_logloss"],
            "legal_common_brier": arm["legal_common_brier"],
            "golden_rj9_fixed": _agg(arm["rj9"], arm_base["rj9"], "hit", golden_only=True, fixed=True),
            "golden_rj9_reselected": _agg(arm["rj9"], arm_base["rj9"], "hit", golden_only=True, fixed=False),
            "golden_sfc14_fixed": _agg(arm["sfc14"], arm_base["sfc14"], "any_p", golden_only=True, fixed=True),
            "golden_sfc14_reselected": _agg(arm["sfc14"], arm_base["sfc14"], "any_p", golden_only=True, fixed=False),
        }
    return addons_aa, zc_summary


def main() -> int:
    t_all = time.perf_counter()
    active = json.loads(eb.ACTIVE_PATH.read_text(encoding="utf-8-sig"))
    print("[0/4] 启动 V3.5 Research Reset 五线 A/A 对账 + 核心零训练重放...", flush=True)

    # 1. Early
    t1 = time.perf_counter()
    early_df, early_err = load_track_unified_oof(
        oof_dir=eb.EARLY_OOF_DIR,
        arm_name=eb.EARLY_NAME,
        ds_path=eb.EARLY_DS,
        track_label="big5_early",
        family_weights=V34_EARLY_CLEAN.family_weights,
        zpen_gamma=V34_EARLY_CLEAN.zpen_gamma,
    )
    early_aa, early_replays = run_big5_track_suite(
        lane="big5_early", full_df=early_df, max_aa_err=early_err, active=active, n_perm_placebo=200,
    )
    (RECEIPT_DIR / "early_replays.json").write_text(json.dumps(early_replays, ensure_ascii=False, indent=2), encoding="utf-8")
    del early_df
    print(f"[1/4] Big5 Early A/A + 重放完成（本步 {time.perf_counter() - t1:.1f}s，累计 {time.perf_counter() - t_all:.1f}s）", flush=True)

    # 2. Live J1
    t2 = time.perf_counter()
    live_df, live_err = load_track_unified_oof(
        oof_dir=eb.J1_OOF_DIR,
        arm_name=eb.J1_NAME,
        ds_path=eb.J1_DS,
        track_label="big5_live",
        family_weights=V34_LIVE_CLEAN.family_weights,
        zpen_gamma=V34_LIVE_CLEAN.zpen_gamma,
    )
    live_aa, live_replays = run_big5_track_suite(
        lane="big5_live", full_df=live_df, max_aa_err=live_err, active=active, n_perm_placebo=200,
    )
    (RECEIPT_DIR / "live_replays.json").write_text(json.dumps(live_replays, ensure_ascii=False, indent=2), encoding="utf-8")
    del live_df
    print(f"[2/4] Big5 Live J1 A/A + 重放完成（本步 {time.perf_counter() - t2:.1f}s，累计 {time.perf_counter() - t_all:.1f}s）", flush=True)

    # 3. Addons + ZC-55F-SWAP
    t3 = time.perf_counter()
    addons_aa, zc_swap = run_addons_aa_and_zc_asof_swap()
    (RECEIPT_DIR / "zc_swap_asof.json").write_text(json.dumps(zc_swap, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[3/4] 扩展线 A/A + ZC-55F 时点复验完成（本步 {time.perf_counter() - t3:.1f}s，累计 {time.perf_counter() - t_all:.1f}s）", flush=True)

    # 4. 写出汇总 aa_receipts.json
    aa_all = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_wall_seconds": round(time.perf_counter() - t_all, 2),
        "big5_early": early_aa,
        "big5_live": live_aa,
        "addons_ww_jc_zc": addons_aa,
    }
    (OUT_DIR / "aa_receipts.json").write_text(json.dumps(aa_all, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[4/4] 全部 A/A 对账与核心重放完成！总耗时 {time.perf_counter() - t_all:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
