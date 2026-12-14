"""EXP-V33-CLEAN-REBASE：无泄漏早盘 36 窗 OOF 补跑 + 7 项不败率北极星核心复验总控脚本。

分两阶段运行：
  1. `--stage early_oof`：基于全新无泄漏 `big5_v32_early1900_dataset.parquet` 跑完 36 窗双 seed (42, 2024)
     OOF（E0 逐位等价加速：seed=2024 跳过确定性 2 族 lin_reg/cls_bt），合成为标准 RawOOFStore。
  2. `--stage eval`：在原生 36 窗 `J1_CLOSING_on_CLOSING` + 无泄漏 `CLEAN_EARLY_1900` 唯一干净底座上，
     严格按《模型评估与实验规范.md》不败率北极星与标准 14 列模板，一次性完成 7 项核心复验并输出
     `research/experiments/EXP-V33-CLEAN-REBASE/report.md` 及原生 J1 候选概率头。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import gc
import json
import math
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT), str(ROOT / "code"), str(ROOT / "research/experiments/EXP-V33-C0-C1"), str(ROOT / "research/experiments/EXP-V33-ODDS-SHIFT")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from model.configs import get_spec
from model.core.canonical_center import CanonicalPrefixCenterer
from model.core.feature_sets import get_feature_set
from model.core.oof_replay import (
    DEV_SEASONS,
    EQUAL_6FAM,
    attach_decision_and_ready_times,
    calibration_metrics,
    replay_raw_oof_arm,
    run_monthly_prob_head,
)
from model.core.pools import filter_pool
from model.core.raw_oof_store import RawOOFStore
from model.core.resource_scheduler import set_process_priority_windows
from model.core.settlement_probability_head import compute_board_score, is_vip_signal
from model.core.strategy_plugins import (
    StrategyPlugins,
    apply_corner_ext_vip_decision,
    evaluate_card_drift_breaker,
    resolve_stake_units,
)
from model.core.v2_engine import fit_v2_spec_bundle, predict_v2_spec_bundle_with_raw
from model.features.water_lines import de_vig_prob
from model.pipelines.paths import DATASETS_DIR
from model.pipelines.train import _DEFAULT_CLOSING_F2_SIDECAR, _J1_CLOSING_RAW_OOF, _attach_live_f2, _save_live_h0_f2

OUT_DIR = Path(__file__).resolve().parent
EARLY_TMP_DIR = OUT_DIR / "raw_oof_early_tmp"
EARLY_RAW_DIR = OUT_DIR / "raw_oof_early"
EARLY_ARM_NAME = "CLEAN_EARLY_1900"
J1_ARM_NAME = "J1_CLOSING_on_CLOSING"
REPORT_PATH = OUT_DIR / "report.md"
CANDIDATE_PROB_HEAD = ROOT / "model/artifacts/prob_heads/h0_f2_live_v33_closing_j1_native_candidate.joblib"

CLOSING_DS = DATASETS_DIR / "big5_v32_dataset.parquet"
EARLY_DS = DATASETS_DIR / "big5_v32_early1900_dataset.parquet"
DB_PATH = ROOT / "data/europe_football.sqlite3"
ACTIVE_JSON = ROOT / "model/registry/deployments/active.json"
REF_EARLY_RAW = ROOT / "research/experiments/EXP-V32-W1-BASELINE/raw_oof"
OLD_C1_EARLY_RAW = ROOT / "research/experiments/EXP-V33-C0-C1/raw_oof"

EARLY_SPEC_NAME = "big5.closing_proxy_early.multi.v33_clean-v3.3.0"
STOCHASTIC_4FAM = {"krr_nys": 0.25, "lgb_reg": 0.25, "xgb_reg": 0.25, "lgb_cls": 0.25}
DETERMINISTIC_2FAM = ("lin_reg", "cls_bt")
REF_SEASON = "2026-27"
ALL_SEASONS = (*DEV_SEASONS, REF_SEASON)
VALID_POOLS = frozenset({"Real_Asian", "Derived_Star"})

_META_COLS = (
    "match_id", "pair_id", "season", "league", "kickoff_utc", "label_available_at",
    "rel_round", "team_played_min", "pool_tag", "mcat", "kind", "market", "market_key",
    "side_tag", "target_team", "is_half", "is_star", "price_origin", "opening_covered",
    "line", "eff_line", "hk_odds", "y_win", "y_unb", "y_push", "unit", "luck_overperf",
)

_W_EARLY_CTX: dict[str, Any] | None = None
_W_INNER_THREADS: int = 1


def _load_early_dataset(path: Path, feature_cols: tuple[str, ...]) -> dict[str, Any]:
    """按需加载无泄漏早盘底表（仅保留 opening_covered=True 且 all_20 有效行）。"""
    schema_cols = set(pq.ParquetFile(path).schema_arrow.names)
    wanted = list(dict.fromkeys([*_META_COLS, *feature_cols]))
    df = pd.read_parquet(path, columns=[c for c in wanted if c in schema_cols], use_threads=False)
    df = df.loc[df["pool_tag"].astype(str).isin(VALID_POOLS)].copy()
    if "opening_covered" in df.columns:
        df = df.loc[df["opening_covered"].fillna(False).astype(bool)].copy()
    df["match_id"] = pd.to_numeric(df["match_id"], errors="raise").astype(np.int64)
    df["season"] = df["season"].astype(str)
    if "luck_overperf" in df.columns:
        df.loc[df["mcat"].astype(str).ne("goal"), "luck_overperf"] = 0.0
    ko = pd.to_datetime(df["kickoff_utc"], format="mixed", utc=True)
    ready = ko + pd.Timedelta(minutes=150)
    if "label_available_at" in df.columns:
        la = pd.to_datetime(df["label_available_at"], format="mixed", utc=True, errors="coerce")
        ready = pd.to_datetime(np.where(la.notna() & (la > ready), la, ready), utc=True)
    label_ok = (
        pd.to_numeric(df["unit"], errors="coerce").notna()
        & pd.to_numeric(df["y_win"], errors="coerce").notna()
        & pd.to_numeric(df["y_unb"], errors="coerce").notna()
        & pd.to_numeric(df["y_push"], errors="coerce").notna()
        & pd.to_numeric(df["hk_odds"], errors="coerce").notna()
    ).to_numpy()
    df = df.reset_index(drop=True)
    return {
        "df": df,
        "ko_ns": ko.astype("int64").to_numpy(),
        "ready_ns": ready.astype("int64").to_numpy(),
        "label_ok": label_ok,
    }


def _early_worker_init(inner_threads: int) -> None:
    global _W_EARLY_CTX, _W_INNER_THREADS
    set_process_priority_windows(True)
    _W_INNER_THREADS = int(inner_threads)
    os.environ["OMP_NUM_THREADS"] = str(_W_INNER_THREADS)
    _W_EARLY_CTX = None


def _ensure_early_loaded() -> dict[str, Any]:
    global _W_EARLY_CTX
    if _W_EARLY_CTX is None:
        base_spec = get_spec(EARLY_SPEC_NAME)
        fcols, _ = get_feature_set(base_spec.feature_set)
        _W_EARLY_CTX = {
            "early": _load_early_dataset(EARLY_DS, fcols),
            "base_spec": base_spec,
        }
    return _W_EARLY_CTX


def _early_npz(wid: str, seed: int) -> Path:
    return EARLY_TMP_DIR / f"{wid}__s{seed}.npz"


def _run_one_early_task(task: tuple[str, int]) -> tuple[str, int, int, int, float, bool]:
    """训练单个 (wid, seed) 早盘窗口；seed=2024 跳过确定性 2 族实现 E0 逐位等价加速。"""
    wid, seed = task
    out_npz = _early_npz(wid, seed)
    if out_npz.is_file():
        return wid, seed, 0, 0, 0.0, True

    t0 = time.perf_counter()
    ctx = _ensure_early_loaded()
    e = ctx["early"]
    ref_store = RawOOFStore(REF_EARLY_RAW)
    ref_win = ref_store.load_window_raw("B0_early", wid)
    ref_meta = ref_win["metadata"]
    ref_valid = ref_win["valid_raw"]

    cutoff_ts = pd.Timestamp(ref_meta["train_cutoff_utc"])
    if cutoff_ts.tzinfo is None:
        cutoff_ts = cutoff_ts.tz_localize("UTC")
    cutoff_ns = int(cutoff_ts.value)
    va_mids = pd.to_numeric(ref_valid["match_id"], errors="raise").astype(np.int64).unique()

    tr_mask = e["label_ok"] & (e["ko_ns"] < cutoff_ns) & (e["ready_ns"] <= cutoff_ns)
    tr_df = e["df"].loc[tr_mask].reset_index(drop=True)
    va_mask = e["label_ok"] & e["df"]["match_id"].isin(va_mids).to_numpy()
    va_df = e["df"].loc[va_mask].reset_index(drop=True)

    centerer = CanonicalPrefixCenterer().fit(tr_df)
    tr_fit = centerer.transform(tr_df)
    va_fit = centerer.transform(va_df)

    base_spec = ctx["base_spec"]
    fams = STOCHASTIC_4FAM if int(seed) == 2024 else dict(base_spec.family_weights)
    spec = replace(base_spec, seeds=(int(seed),), family_weights=fams)
    fit_res = fit_v2_spec_bundle(
        tr_fit, spec, fit_ref_scales=True,
        n_jobs=_W_INNER_THREADS, group_workers=1,
        tree_backend="native", matrix_cache=True, native_bin_cache=False,
        return_cal_artifacts=True,
    )
    _, va_comps = predict_v2_spec_bundle_with_raw(fit_res, va_fit, return_bundle=False)
    cal_art = fit_res["_cal_artifacts"][0]
    cal_rounds = list((fit_res["components"][0]["bundle"].get("ref_scales") or {}).get("cal_rounds") or [])
    views = tuple(spec.views)

    payload: dict[str, Any] = {
        "fit_count": np.array([len(tr_fit)], dtype=np.int64),
        "cal_rounds": np.array(cal_rounds, dtype=np.int64),
        "cal_rows": np.array([len(cal_art["df"])], dtype=np.int64),
    }
    for v in views:
        for fam in fams:
            payload[f"va__{v}__{fam}"] = np.asarray(va_comps[0][(v, fam)], dtype=np.float32)
            payload[f"cal__{v}__{fam}"] = np.asarray(cal_art["raw_duals"][(v, fam)], dtype=np.float32)

    EARLY_TMP_DIR.mkdir(parents=True, exist_ok=True)
    tmp_file = EARLY_TMP_DIR / f".tmp_{wid}__s{seed}_{os.getpid()}.npz"
    np.savez(tmp_file, **payload)
    os.replace(tmp_file, out_npz)

    del fit_res, tr_fit, va_fit
    gc.collect()
    return wid, seed, len(tr_df), len(va_df), round(time.perf_counter() - t0, 1), False


def _merge_early_to_store(wids: list[str]) -> None:
    """将 36 窗双 seed 早盘 NPZ（复用确定性 2 族）合成为标准 RawOOFStore。"""
    base_spec = get_spec(EARLY_SPEC_NAME)
    fcols, _ = get_feature_set(base_spec.feature_set)
    ctx = _load_early_dataset(EARLY_DS, fcols)
    ref_store = RawOOFStore(REF_EARLY_RAW)
    out_store = RawOOFStore(EARLY_RAW_DIR)
    views = tuple(base_spec.views)
    comp_meta = [{
        "name": f"{base_spec.name}_clean_early_2seed",
        "weight": 1.0,
        "views": list(views),
        "family_weights": dict(EQUAL_6FAM),
        "zpen_gamma": float(base_spec.zpen_gamma),
        "mkt_zcal": False,
    }]

    for wid in wids:
        ref_win = ref_store.load_window_raw("B0_early", wid)
        ref_meta = ref_win["metadata"]
        ref_valid = ref_win["valid_raw"]
        cutoff_ts = pd.Timestamp(ref_meta["train_cutoff_utc"])
        if cutoff_ts.tzinfo is None:
            cutoff_ts = cutoff_ts.tz_localize("UTC")
        cutoff_ns = int(cutoff_ts.value)
        va_mids = pd.to_numeric(ref_valid["match_id"], errors="raise").astype(np.int64).unique()

        tr_mask = ctx["label_ok"] & (ctx["ko_ns"] < cutoff_ns) & (ctx["ready_ns"] <= cutoff_ns)
        tr_df = ctx["df"].loc[tr_mask].reset_index(drop=True)
        va_mask = ctx["label_ok"] & ctx["df"]["match_id"].isin(va_mids).to_numpy()
        va_df = ctx["df"].loc[va_mask].reset_index(drop=True)

        d42 = np.load(_early_npz(wid, 42))
        d24 = np.load(_early_npz(wid, 2024))
        cal_rounds = [int(x) for x in d42["cal_rounds"].tolist()]
        cal_meta_df = tr_df.loc[tr_df["rel_round"].isin(cal_rounds)].reset_index(drop=True)
        assert len(cal_meta_df) == int(d42["cal_rows"][0]), f"{wid} cal_rows mismatch"

        va_merged: dict[tuple[str, str], np.ndarray] = {}
        cal_merged: dict[tuple[str, str], np.ndarray] = {}
        for v in views:
            for fam in EQUAL_6FAM:
                if fam in DETERMINISTIC_2FAM:
                    va_merged[(v, fam)] = d42[f"va__{v}__{fam}"].astype(np.float64)
                    cal_merged[(v, fam)] = d42[f"cal__{v}__{fam}"].astype(np.float64)
                else:
                    va_merged[(v, fam)] = 0.5 * (
                        d42[f"va__{v}__{fam}"].astype(np.float64) + d24[f"va__{v}__{fam}"].astype(np.float64)
                    )
                    cal_merged[(v, fam)] = 0.5 * (
                        d42[f"cal__{v}__{fam}"].astype(np.float64) + d24[f"cal__{v}__{fam}"].astype(np.float64)
                    )
        meta = {
            "window_id": wid,
            "data_snapshot_sha": f"{EARLY_ARM_NAME}_noleak_v1",
            "protocol_sha": ref_meta.get("protocol_sha", "v33_clean_early1900"),
            "train_cutoff_utc": ref_meta["train_cutoff_utc"],
            "valid_start_utc": ref_meta.get("valid_start_utc"),
            "valid_end_utc": ref_meta.get("valid_end_utc"),
            "fit_count": int(d42["fit_count"][0]),
            "cal_rounds": cal_rounds,
            "views": list(views),
            "components": comp_meta,
            "dataset": EARLY_DS.name,
            "seeds": [42, 2024],
            "n_train": int(len(tr_df)),
            "n_valid": int(len(va_df)),
        }
        out_store.save_window_raw(
            EARLY_ARM_NAME, wid, va_df, [va_merged], cal_meta_df, [cal_merged], meta,
        )
    print(f"[EARLY-OOF] 已合并 {len(wids)} 窗双 seed 无泄漏早盘 OOF -> {EARLY_RAW_DIR / EARLY_ARM_NAME}", flush=True)


def run_early_oof_stage(*, workers: int = 6, inner_threads: int = 1, smoke: bool = False) -> None:
    set_process_priority_windows(True)
    ref_store = RawOOFStore(REF_EARLY_RAW)
    wids = sorted(ref_store.list_windows("B0_early"))
    if smoke:
        wids = [wids[-1]]
    # LPT 大窗优先（时间越晚训练样本越多，放前面防长尾）
    tasks = [(wid, seed) for wid in reversed(wids) for seed in (42, 2024)]
    todo = [t for t in tasks if not _early_npz(t[0], t[1]).is_file()]
    print(f"[EARLY-OOF] 总任务 {len(tasks)}，待跑 {len(todo)}（workers={workers}, inner_threads={inner_threads}）", flush=True)
    t0 = time.perf_counter()
    done = len(tasks) - len(todo)
    if todo:
        with ProcessPoolExecutor(max_workers=workers, initializer=_early_worker_init, initargs=(inner_threads,)) as pool:
            futs = []
            for idx, task in enumerate(todo):
                if 0 < idx < workers:
                    time.sleep(1.0)
                futs.append(pool.submit(_run_one_early_task, task))
            for fut in as_completed(futs):
                wid, seed, ntr, nva, dt, skipped = fut.result()
                done += 1
                elapsed = time.perf_counter() - t0
                ran = max(1, done - (len(tasks) - len(todo)))
                rem = len(tasks) - done
                eta = (elapsed / ran) * rem if rem > 0 else 0.0
                print(
                    f"[EARLY-OOF] [{done}/{len(tasks)}] {wid} s{seed} tr={ntr:,} va={nva:,} "
                    f"本步={dt:.1f}s | 累计={elapsed:.0f}s | 预计剩余={eta:.0f}s",
                    flush=True,
                )
    if not smoke:
        _merge_early_to_store(wids)


# ---------------------------------------------------------------------------
# 阶段 4：7 项北极星评估与总报告生成
# ---------------------------------------------------------------------------

def _wl_counts(df: pd.DataFrame) -> tuple[int, int, int]:
    if df.empty:
        return 0, 0, 0
    u = pd.to_numeric(df["unit"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    return int((u > 1e-12).sum()), int((u < -1e-12).sum()), int((np.abs(u) <= 1e-12).sum())


def _bet_keys(df: pd.DataFrame) -> pd.Series:
    return (
        df["match_id"].astype(str) + "|" + df["market_key"].astype(str) + "|"
        + df["side_tag"].astype(str) + "|" + pd.to_numeric(df["line"], errors="coerce").round(3).astype(str)
    )


def _diff_rbp(base_df: pd.DataFrame, cand_df: pd.DataFrame) -> str:
    b_dev = base_df[base_df["season"].isin(DEV_SEASONS)]
    c_dev = cand_df[cand_df["season"].isin(DEV_SEASONS)]
    bk, ck = set(_bet_keys(b_dev)), set(_bet_keys(c_dev))
    added = c_dev[_bet_keys(c_dev).isin(ck - bk)]
    removed = b_dev[_bet_keys(b_dev).isin(bk - ck)]
    ar, ab, ap = _wl_counts(added)
    rr, rb, rp = _wl_counts(removed)
    if (ar + ab + ap == 0) and (rr + rb + rp == 0):
        return "同单"
    parts = []
    if ar + ab + ap > 0:
        parts.append(f"+{ar}红/{ab}黑/{ap}走")
    if rr + rb + rp > 0:
        parts.append(f"-{rr}红/{rb}黑/{rp}走")
    return " ".join(parts)


def _metrics(df: pd.DataFrame, n_weeks: int, stake_col: str | None = "stake_prod") -> dict[str, Any]:
    if df.empty:
        return dict(bets=0, wpw=0.0, mix="-", unb=0.0, win_dec=0.0, u_sum=0.0, u_dd=0.0,
                    pnl=0.0, pnl_dd=0.0, roi=0.0, b_streak=0, d_streak=0, r=0, b=0, p=0)
    d = df.sort_values("kickoff_utc", kind="mergesort")
    u = pd.to_numeric(d["unit"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    hk = pd.to_numeric(d["hk_odds"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    st = pd.to_numeric(d[stake_col], errors="coerce").fillna(1.0).to_numpy(dtype=float) if (stake_col and stake_col in d.columns) else np.ones(len(d))
    pnl = np.where(u > 0.0, u * hk, u) * st
    u_st = u * st
    r, b, p = int((u > 1e-12).sum()), int((u < -1e-12).sum()), int((np.abs(u) <= 1e-12).sum())
    unb = float((u >= -1e-12).mean() * 100.0)
    dec = np.abs(u) > 1e-12
    win_dec = float((u[dec] > 0.0).mean() * 100.0) if dec.any() else 0.0
    vc = d["mcat"].astype(str).value_counts()
    n = len(d)
    mix = f"{vc.get('goal',0)/n*100:.1f}%/{vc.get('corner',0)/n*100:.1f}%/{vc.get('card',0)/n*100:.1f}%"
    cur_s = max_s = 0
    for val in u:
        if val < -1e-12:
            cur_s += 1
            max_s = max(max_s, cur_s)
        elif val > 1e-12:
            cur_s = 0
    day_df = pd.DataFrame({"sday": d["sales_day"].to_numpy(), "u": u_st, "pnl": pnl}).groupby("sday", sort=True).sum()
    u_cum = np.r_[0.0, day_df["u"].cumsum().to_numpy(dtype=float)]
    p_cum = np.r_[0.0, day_df["pnl"].cumsum().to_numpy(dtype=float)]
    u_dd = float(np.max(np.maximum.accumulate(u_cum) - u_cum))
    p_dd = float(np.max(np.maximum.accumulate(p_cum) - p_cum))
    cur_d = max_d = 0
    for dv in day_df["pnl"].to_numpy(dtype=float):
        if dv < -1e-12:
            cur_d += 1
            max_d = max(max_d, cur_d)
        elif dv > 1e-12:
            cur_d = 0
    return dict(
        bets=n, wpw=round(n / max(1, n_weeks), 2), mix=mix,
        unb=round(unb, 2), win_dec=round(win_dec, 2),
        u_sum=round(float(u_st.sum()), 1), u_dd=round(u_dd, 1),
        pnl=round(float(pnl.sum()), 2), pnl_dd=round(p_dd, 2),
        roi=round(float(pnl.sum() / max(st.sum(), 1e-9) * 100.0), 2),
        b_streak=max_s, d_streak=max_d, r=r, b=b, p=p,
    )


def _std14_row(label: str, df: pd.DataFrame, n_dev_w: int, stake_col: str | None = "stake_prod", base_df: pd.DataFrame | None = None) -> str:
    dev = df[df["season"].isin(DEV_SEASONS)]
    ref = df[df["season"].eq(REF_SEASON)]
    md = _metrics(dev, n_dev_w, stake_col)
    mr = _metrics(ref, 1, stake_col)
    diff_s = _diff_rbp(base_df, df) if base_df is not None else "基准"
    return (
        f"| {label} | {md['bets']} | {md['wpw']:.2f} | {md['mix']} | {md['r']}/{md['b']}/{md['p']} | "
        f"**{md['unb']:.2f}%** | {md['win_dec']:.2f}% | {md['u_sum']:+.1f} | {md['u_dd']:.1f} | "
        f"{md['pnl']:+.2f} | {md['pnl_dd']:.2f} | {md['roi']:+.2f}% | {md['b_streak']} | {md['d_streak']} | "
        f"{mr['u_sum']:+.1f} ({mr['unb']:.1f}%, {mr['bets']}单) | {diff_s} |"
    )


def _choose_simple(frame: pd.DataFrame, gate: float, *, min_hk: float = 0.76) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    odds = pd.to_numeric(frame["hk_odds"], errors="coerce")
    score = pd.to_numeric(frame["score"], errors="coerce")
    picked = frame.loc[odds.ge(min_hk) & score.ge(gate)].copy()
    if picked.empty:
        return picked
    return picked.sort_values(["score", "pair_id"], ascending=[False, True], kind="mergesort").drop_duplicates("match_id", keep="first").copy()


def _build_causal_card_drift_map(ds_path: Path) -> dict[int, float]:
    """严格因果计算每场赛前联赛发牌漂移 delta_log_mkt（150 分钟完赛门禁）。"""
    ds = pd.read_parquet(
        ds_path,
        columns=["match_id", "league", "kickoff_utc", "market_key", "side_tag", "eff_line", "label_available_at"],
        use_threads=False,
    )
    ds = ds[(ds["market_key"].astype(str) == "card_line") & (ds["side_tag"].astype(str) == "over")].copy()
    ds["match_id"] = pd.to_numeric(ds["match_id"], errors="coerce").astype("Int64")
    ds = ds.dropna(subset=["match_id", "eff_line"]).drop_duplicates("match_id")
    ds["match_id"] = ds["match_id"].astype(np.int64)

    conn = sqlite3.connect(f"file:{DB_PATH.resolve().as_posix()}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only=ON")
    fids = sorted(ds["match_id"].tolist())
    actual_map: dict[int, float] = {}
    for i in range(0, len(fids), 500):
        ch = fids[i:i + 500]
        ph = ",".join("?" * len(ch))
        for fid, tot in conn.execute(
            f"SELECT fixture_id, COALESCE(home_yellows,0)+COALESCE(away_yellows,0)+COALESCE(home_reds,0)+COALESCE(away_reds,0) "
            f"FROM fixtures WHERE fixture_id IN ({ph}) AND home_yellows IS NOT NULL AND away_yellows IS NOT NULL",
            ch,
        ):
            actual_map[int(fid)] = float(tot)
    conn.close()

    ds["actual_cards"] = ds["match_id"].map(actual_map)
    ds["ko_dt"] = pd.to_datetime(ds["kickoff_utc"], format="mixed", utc=True)
    ready = ds["ko_dt"] + pd.Timedelta(minutes=150)
    if "label_available_at" in ds.columns:
        la = pd.to_datetime(ds["label_available_at"], format="mixed", utc=True, errors="coerce")
        ready = pd.to_datetime(np.where(la.notna() & (la > ready), la, ready), utc=True)
    ds["ready_dt"] = ready
    ds = ds.sort_values(["ko_dt", "match_id"]).reset_index(drop=True)
    fin = ds.dropna(subset=["actual_cards"]).sort_values(["ready_dt", "match_id"]).reset_index(drop=True)
    fin_ready = fin["ready_dt"].astype("int64").to_numpy()
    fin_lg = fin["league"].astype(str).to_numpy()
    fin_y = fin["actual_cards"].to_numpy(dtype=float)
    fin_m = pd.to_numeric(fin["eff_line"], errors="coerce").to_numpy(dtype=float)

    decay, prior_g, prior_l, clip_abs = 0.96, 40.0, 25.0, 0.20
    g_decay = decay ** 0.25
    g_y = g_m = g_w = 0.0
    lg_st: dict[str, list[float]] = {}
    ptr, n_fin = 0, len(fin)
    delta_map: dict[int, float] = {}
    ko_ns = ds["ko_dt"].astype("int64").to_numpy()
    mids = ds["match_id"].to_numpy(dtype=np.int64)
    lgs = ds["league"].astype(str).to_numpy()
    for idx in range(len(ds)):
        cur_ko = ko_ns[idx]
        while ptr < n_fin and fin_ready[ptr] <= cur_ko:
            y, m = fin_y[ptr], fin_m[ptr]
            if math.isfinite(y) and math.isfinite(m) and y >= 0.0 and m > 1e-6:
                mc = min(max(m, 0.5), 15.0)
                g_y = g_y * g_decay + y
                g_m = g_m * g_decay + mc
                g_w = g_w * g_decay + 1.0
                st = lg_st.setdefault(fin_lg[ptr], [0.0, 0.0, 0.0])
                st[0] = st[0] * decay + y
                st[1] = st[1] * decay + mc
                st[2] = st[2] * decay + 1.0
            ptr += 1
        b_g = ((g_w / (g_w + prior_g)) * math.log(max(g_y, 1e-6) / max(g_m, 1e-6))) if g_m > 1e-6 else 0.0
        st = lg_st.get(lgs[idx])
        if st is not None and st[1] > 1e-6:
            raw_lg = math.log(max(st[0], 1e-6) / max(st[1], 1e-6))
            b_lg = (st[2] * raw_lg + prior_l * b_g) / (st[2] + prior_l)
        else:
            b_lg = b_g
        delta_map[int(mids[idx])] = float(max(-clip_abs, min(clip_abs, b_lg)))
    return delta_map


def _paired_week_boot(base_df: pd.DataFrame, cand_df: pd.DataFrame, weeks: list[str], stake_col: str = "stake_prod") -> str:
    def _agg(df: pd.DataFrame):
        d = df.loc[df["season"].isin(DEV_SEASONS)].copy()
        if d.empty:
            return {w: np.zeros(4) for w in weeks}
        u = d["unit"].astype(float).to_numpy()
        hk = d["hk_odds"].astype(float).to_numpy()
        st = d[stake_col].astype(float).to_numpy() if stake_col in d.columns else np.ones(len(d))
        d["_pnl"] = np.where(u > 0.0, u * hk, u) * st
        d["_st"] = st
        d["_unb"] = (u >= -1e-12).astype(float)
        d["_n"] = 1.0
        g = d.groupby("sales_week")[["_pnl", "_st", "_unb", "_n"]].sum()
        return {w: g.loc[w].to_numpy(dtype=float) if w in g.index else np.zeros(4) for w in weeks}
    A = np.array([_agg(base_df)[w] for w in weeks])
    B = np.array([_agg(cand_df)[w] for w in weeks])
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(weeks), size=(3000, len(weeks)))
    SA, SB = A[idx].sum(axis=1), B[idx].sum(axis=1)
    dpnl = SB[:, 0] - SA[:, 0]
    droi = (SB[:, 0] / np.maximum(SB[:, 1], 1e-9) - SA[:, 0] / np.maximum(SA[:, 1], 1e-9)) * 100.0
    dunb = (SB[:, 2] / np.maximum(SB[:, 3], 1e-9) - SA[:, 2] / np.maximum(SA[:, 3], 1e-9)) * 100.0
    pt_p = B[:, 0].sum() - A[:, 0].sum()
    pt_r = (B[:, 0].sum() / max(B[:, 1].sum(), 1e-9) - A[:, 0].sum() / max(A[:, 1].sum(), 1e-9)) * 100.0
    pt_u = (B[:, 2].sum() / max(B[:, 3].sum(), 1e-9) - A[:, 2].sum() / max(A[:, 3].sum(), 1e-9)) * 100.0
    return (
        f"Δ不败 `{pt_u:+.2f}pp` [{np.percentile(dunb, 2.5):+.2f}, {np.percentile(dunb, 97.5):+.2f}] | "
        f"Δ实水 `{pt_p:+.2f}u` [{np.percentile(dpnl, 2.5):+.2f}, {np.percentile(dpnl, 97.5):+.2f}] | "
        f"ΔROI `{pt_r:+.2f}pp` [{np.percentile(droi, 2.5):+.2f}, {np.percentile(droi, 97.5):+.2f}]"
    )


def _eval_plugins(
    prob_df: pd.DataFrame,
    early_mcat_map: dict[int, str],
    delta_map: dict[int, float],
    plugins: StrategyPlugins,
    *,
    extra_filter=None,
    stake_mode: str = "prod",
) -> pd.DataFrame:
    df = prob_df
    if plugins.min_season_round is not None:
        df = df.loc[pd.to_numeric(df["round_no"], errors="coerce").ge(plugins.min_season_round)]
    df = df.loc[pd.to_numeric(df["hk_odds"], errors="coerce").ge(plugins.min_hk)]
    if plugins.watchlist_only_markets and "market" in df.columns:
        df = df.loc[~df["market"].isin(plugins.watchlist_only_markets)]
    if extra_filter is not None:
        df = extra_filter(df)
    if plugins.card_drift_breaker_threshold is not None:
        keep_mask = [
            not evaluate_card_drift_breaker(
                mcat=str(r["mcat"]), market_key=str(r["market_key"]), side_tag=str(r["side_tag"]),
                league_delta=delta_map.get(int(r["match_id"])), threshold=plugins.card_drift_breaker_threshold,
            )[0]
            for r in df[["match_id", "mcat", "market_key", "side_tag"]].to_dict(orient="records")
        ]
        df = df.loc[keep_mask]
    main_df = _choose_simple(df, plugins.score_threshold, min_hk=plugins.min_hk)
    main_df["is_s2_core"] = [early_mcat_map.get(int(mid)) == str(mc) for mid, mc in zip(main_df["match_id"], main_df["mcat"])]
    if plugins.live_confirm_policy == "same_category_swap":
        main_df = main_df.loc[main_df["is_s2_core"]].copy()
    if stake_mode == "pure_1u":
        main_df["stake_prod"] = 1.0
    elif stake_mode == "pure_el_15u":
        main_df["stake_prod"] = np.where(main_df["is_s2_core"], 1.5, 1.0)
    elif stake_mode == "pure_sc210_15u":
        main_df["stake_prod"] = np.where(pd.to_numeric(main_df["score"], errors="coerce") >= 2.10, 1.5, 1.0)
    elif stake_mode == "el_and_sc200_15u":
        main_df["stake_prod"] = np.where(main_df["is_s2_core"] & (pd.to_numeric(main_df["score"], errors="coerce") >= 2.00), 1.5, 1.0)
    else:
        stakes = []
        for row in main_df.to_dict(orient="records"):
            base_vip = bool(row["is_vip_base"]) if plugins.use_prob_head_vip else False
            vip, _, boosted = apply_corner_ext_vip_decision(
                is_vip=base_vip, board_score=float(row["board_score_base"]), cold_start=bool(row["cold_start"]),
                ev=float(row["ev"]) if np.isfinite(row["ev"]) else float("nan"),
                ext_edge=float(row["ext_corner_open_edge"]) if np.isfinite(row["ext_corner_open_edge"]) else float("nan"),
                threshold=plugins.corner_ext_vip_threshold, signal_track="main",
                mcat=str(row["mcat"]), market_key=str(row["market_key"]), enable_corner_solo=False,
            )
            stakes.append(resolve_stake_units(
                is_vip=vip, is_s2_core=bool(row["is_s2_core"]),
                live_confirm_policy=plugins.live_confirm_policy,
                use_prob_head_vip=plugins.use_prob_head_vip,
                boosted_by_ext=boosted, ext_bypass_layered_cap=True,
            ))
        main_df["stake_prod"] = stakes
    return main_df


def _attach_corner_ext_open_edge(df: pd.DataFrame) -> pd.Series:
    """按严格无泄露 opening 报价，为角球行批量计算皇冠/平博 vs Bet365 开盘价差。"""
    edges = np.full(len(df), np.nan)
    corner_mids = sorted(
        int(x) for x in df.loc[df["mcat"].astype(str).eq("corner"), "match_id"].dropna().unique()
    )
    if not corner_mids:
        return pd.Series(edges, index=df.index)
    multi: dict[int, dict[str, dict]] = {}
    conn = sqlite3.connect(f"file:{DB_PATH.resolve().as_posix()}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only=ON")
    try:
        for i in range(0, len(corner_mids), 800):
            chunk = corner_mids[i:i + 800]
            marks = ",".join("?" for _ in chunk)
            for fid, bm, oj in conn.execute(
                f"""SELECT fixture_id, lower(bookmaker), odds_json FROM fixture_odds_multi
                    WHERE lower(bookmaker) IN ('bet365', 'crown', 'pinnacle')
                      AND fixture_id IN ({marks}) AND odds_json IS NOT NULL""",
                chunk,
            ):
                multi.setdefault(int(fid), {})[str(bm)] = json.loads(oj)
    finally:
        conn.close()

    def _parse_lp(quote: dict | None) -> tuple[float | None, float | None]:
        if not isinstance(quote, dict):
            return None, None
        try:
            ln = float(quote["line"]) if quote.get("line") is not None else None
            o1 = float(quote["over"]) if quote.get("over") is not None else None
            o2 = float(quote["under"]) if quote.get("under") is not None else None
        except (TypeError, ValueError):
            return None, None
        if o1 is None or o2 is None or o1 <= 1.0 or o2 <= 1.0:
            return ln, None
        p1 = de_vig_prob(o1, o2)
        return ln, float(p1) if p1 is not None else None

    for idx, row in enumerate(df.to_dict(orient="records")):
        if str(row.get("mcat") or "") != "corner":
            continue
        bms = multi.get(int(row["match_id"]))
        if not bms or "bet365" not in bms:
            continue
        lb, pb = _parse_lp((bms["bet365"].get("corner_line") or {}).get("opening"))
        if pb is None:
            continue
        sgn = 1.0 if str(row.get("side_tag") or "").lower() in ("over", "home") else -1.0
        vals = []
        for ebm in ("pinnacle", "crown"):
            if ebm not in bms:
                continue
            le, pe = _parse_lp((bms[ebm].get("corner_line") or {}).get("opening"))
            if pe is None:
                continue
            ld = (le - lb) if (le is not None and lb is not None) else 0.0
            vals.append(sgn * ((pe - pb) + 0.30 * ld))
        if vals:
            edges[idx] = float(np.mean(vals))
    return pd.Series(edges, index=df.index)


def run_eval_stage() -> None:
    t0 = time.perf_counter()
    md_lines: list[str] = []
    def log(s: str = "") -> None:
        print(s, flush=True)
        md_lines.append(s)

    active = json.loads(ACTIVE_JSON.read_text(encoding="utf-8-sig"))
    watch_7 = StrategyPlugins.from_active(active).watchlist_only_markets

    log("# EXP-V33-CLEAN-REBASE：原生 J1 (σ=0.008) + 无泄漏早盘 19:00 36 窗全量北极星验收总报告\n")
    log(f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}（本机严格只读复验，未改线上主权重）")
    log("- 考核优先级：**1. 红多黑少与不败率 → 2. 最长连黑单 / 连亏日 / 日级回撤 → 3. 纯 `unit` 与实水双口径**；全量保留现役 `card_asian` 口径，并拆列真盘 (`observed`) 与推算盘 (`derived`)。\n")

    print("[1/7] 加载原生 J1 36 窗 OOF、无泄漏早盘 36 窗 OOF 与因果 H0+F2...", flush=True)
    j1_store = RawOOFStore(_J1_CLOSING_RAW_OOF)
    early_store = RawOOFStore(EARLY_RAW_DIR)
    j1_wids = sorted(j1_store.list_windows(J1_ARM_NAME))
    early_wids = sorted(early_store.list_windows(EARLY_ARM_NAME))

    ds_meta = pd.read_parquet(CLOSING_DS, columns=["match_id", "team_played_min", "league", "is_half", "label_available_at"], use_threads=False)
    ds_meta["match_id"] = pd.to_numeric(ds_meta["match_id"], errors="raise").astype(np.int64)
    ds_meta_1 = ds_meta.drop_duplicates("match_id")

    raw_j1 = replay_raw_oof_arm(j1_store, J1_ARM_NAME, j1_wids, ds_meta_1)
    raw_j1 = attach_decision_and_ready_times(raw_j1, decision_lead_minutes=20, settle_buffer_minutes=150)

    eds_meta = pd.read_parquet(EARLY_DS, columns=["match_id", "team_played_min", "league", "is_half", "label_available_at"], use_threads=False)
    eds_meta["match_id"] = pd.to_numeric(eds_meta["match_id"], errors="raise").astype(np.int64)
    eds_meta_1 = eds_meta.drop_duplicates("match_id")
    raw_early_clean = replay_raw_oof_arm(early_store, EARLY_ARM_NAME, early_wids, eds_meta_1)

    # 早盘选单用于真实早临共识 route_b_layered
    ep_clean = filter_pool(raw_early_clean, "excl_corner_hcap")
    ep_clean = ep_clean.loc[pd.to_numeric(ep_clean["round_no"], errors="coerce").ge(5) & ~ep_clean["market"].isin(watch_7)]
    epk_clean = _choose_simple(ep_clean, 1.80, min_hk=0.76)
    early_mcat_map = {int(mid): str(mc) for mid, mc in zip(epk_clean["match_id"].to_numpy(dtype=np.int64), epk_clean["mcat"].astype(str))}

    # 临盘 18 池 + F2 + 因果月度原生 J1 H0+F2
    lp18 = filter_pool(raw_j1, "excl_corner_hcap")
    lp20 = filter_pool(raw_j1, "all_20")
    lf2_all = _attach_live_f2(lp18, _DEFAULT_CLOSING_F2_SIDECAR)
    lf2_r5 = lf2_all.loc[pd.to_numeric(lf2_all["round_no"], errors="coerce").ge(5)].copy()
    prob_r5 = run_monthly_prob_head(lf2_r5, extra_cols=("foul_supply_demand_edge",))
    prob_r5["is_vip_base"] = [is_vip_signal(pu, ev, cs) for pu, ev, cs in zip(prob_r5["p_unb"], prob_r5["ev"], prob_r5["cold_start"])]
    prob_r5["board_score_base"] = [compute_board_score(pu, ev, cs) for pu, ev, cs in zip(prob_r5["p_unb"], prob_r5["ev"], prob_r5["cold_start"])]
    prob_r5["ext_corner_open_edge"] = np.nan
    cm = (prob_r5["mcat"].astype(str) == "corner") & (pd.to_numeric(prob_r5["score"], errors="coerce") >= 1.50)
    if cm.any():
        prob_r5.loc[cm, "ext_corner_open_edge"] = _attach_corner_ext_open_edge(prob_r5.loc[cm])

    prob_all = lf2_all.copy()
    for col, val in (("is_vip_base", False), ("board_score_base", 0.0), ("cold_start", True), ("ev", np.nan), ("ext_corner_open_edge", np.nan)):
        prob_all[col] = val
    prob20_r5 = lp20.loc[pd.to_numeric(lp20["round_no"], errors="coerce").ge(5)].copy()
    for col, val in (("is_vip_base", False), ("board_score_base", 0.0), ("cold_start", True), ("ev", np.nan), ("ext_corner_open_edge", np.nan)):
        prob20_r5[col] = val

    delta_map = _build_causal_card_drift_map(CLOSING_DS)
    dev_weeks = sorted(prob_all.loc[prob_all["season"].isin(DEV_SEASONS), "sales_week"].unique())
    n_dev_w = len(dev_weeks)
    is_obs = lambda d: d["price_origin"].astype(str).eq("observed") if "price_origin" in d.columns else (pd.to_numeric(d["is_star"], errors="coerce").fillna(1) == 0)

    HDR = (
        "| 方案 / 版本 | 注数 | 周均 | 球/角/牌 | 红/黑/走 | **不败率** | 去走WR | 纯unit | unit回撤 | 实水PnL | 实水回撤 | 实际ROI | 连黑单 | 连亏日 | 26-27纯unit(不败/单) | 相对基准红黑走变化 |\n"
        "| :--- | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |"
    )

    # ===== 实验 1：原生 J1 完整 L0->L6 策略插件矩阵与 VIP PK =====
    print(f"[2/7] 实验 1：原生 J1 L0->L6 插件矩阵与 VIP 终极 PK ({time.perf_counter()-t0:.1f}s)...", flush=True)
    p_l2 = StrategyPlugins(min_season_round=5, min_hk=0.76, watchlist_only_markets=watch_7, live_confirm_policy="include_added", use_prob_head_vip=False, corner_ext_vip_threshold=None, card_drift_breaker_threshold=None, enable_corner_solo=False)
    df_l0 = _eval_plugins(prob_all, early_mcat_map, delta_map, StrategyPlugins(min_season_round=None, min_hk=0.76, watchlist_only_markets=frozenset(), live_confirm_policy="include_added", use_prob_head_vip=False, corner_ext_vip_threshold=None, card_drift_breaker_threshold=None, enable_corner_solo=False), stake_mode="pure_1u")
    df_l1 = _eval_plugins(prob_r5, early_mcat_map, delta_map, StrategyPlugins(min_season_round=5, min_hk=0.76, watchlist_only_markets=frozenset(), live_confirm_policy="include_added", use_prob_head_vip=False, corner_ext_vip_threshold=None, card_drift_breaker_threshold=None, enable_corner_solo=False), stake_mode="pure_1u")
    df_l2 = _eval_plugins(prob_r5, early_mcat_map, delta_map, p_l2, stake_mode="pure_1u")
    df_l2_cb = _eval_plugins(prob_r5, early_mcat_map, delta_map, StrategyPlugins(min_season_round=5, min_hk=0.76, watchlist_only_markets=watch_7, live_confirm_policy="include_added", use_prob_head_vip=False, corner_ext_vip_threshold=None, card_drift_breaker_threshold=0.06, enable_corner_solo=False), stake_mode="pure_1u")
    df_l3 = _eval_plugins(prob_r5, early_mcat_map, delta_map, StrategyPlugins(min_season_round=5, min_hk=0.76, watchlist_only_markets=watch_7, live_confirm_policy="include_added", use_prob_head_vip=True, corner_ext_vip_threshold=None, card_drift_breaker_threshold=None, enable_corner_solo=False))
    df_l4 = _eval_plugins(prob_r5, early_mcat_map, delta_map, StrategyPlugins(min_season_round=5, min_hk=0.76, watchlist_only_markets=watch_7, live_confirm_policy="route_b_layered", use_prob_head_vip=True, corner_ext_vip_threshold=None, card_drift_breaker_threshold=None, enable_corner_solo=False))
    df_l4_cb = _eval_plugins(prob_r5, early_mcat_map, delta_map, StrategyPlugins(min_season_round=5, min_hk=0.76, watchlist_only_markets=watch_7, live_confirm_policy="route_b_layered", use_prob_head_vip=True, corner_ext_vip_threshold=None, card_drift_breaker_threshold=0.06, enable_corner_solo=False))
    df_l5b = _eval_plugins(prob_r5, early_mcat_map, delta_map, StrategyPlugins(min_season_round=5, min_hk=0.76, watchlist_only_markets=watch_7, live_confirm_policy="route_b_layered", use_prob_head_vip=True, corner_ext_vip_threshold=0.02, card_drift_breaker_threshold=0.06, enable_corner_solo=False))
    df_sel = _eval_plugins(prob_r5, early_mcat_map, delta_map, p_l2, stake_mode="pure_el_15u")
    df_ssc = _eval_plugins(prob_r5, early_mcat_map, delta_map, p_l2, stake_mode="pure_sc210_15u")
    df_sbo = _eval_plugins(prob_r5, early_mcat_map, delta_map, p_l2, stake_mode="el_and_sc200_15u")

    log(f"## 一、原生 J1 (σ=0.008) 36 窗 L0 → L6 插件矩阵与 VIP 终极 PK（Dev {n_dev_w} 周）\n")
    log(HDR)
    for lbl, d_i, b_i in [
        ("L0 裸基线(全轮+18池+1u)", df_l0, df_l2),
        ("L1 + R5+(停前4轮+1u)", df_l1, df_l2),
        ("L2 + 踢7弱(1u均注)【基准】", df_l2, None),
        ("L2+熔断 (发牌熔断0.06,全1u)", df_l2_cb, df_l2),
        ("L3 + 原生J1 H0+F2全VIP(1.5u)", df_l3, df_l2),
        ("L4 + 无泄漏早临路线B(无跨庄)", df_l4, df_l2),
        ("L4+熔断【现役去跨庄版】", df_l4_cb, df_l2),
        ("L6 + 角球跨庄VIP=0.02(旧现役)", df_l5b, df_l2),
        ("极简1: 纯无泄漏早临共识=1.5u", df_sel, df_l2),
        ("极简2: 纯score>=2.10=1.5u", df_ssc, df_l2),
        ("极简3: 早临共识且sc>=2.00=1.5u", df_sbo, df_l2),
    ]:
        log(_std14_row(lbl, d_i, n_dev_w, "stake_prod", b_i))

    log("\n### 1.1 各重点 `1.5u` 标签纯质核验（剥离仓位按 1.0u 计，看真实不败率）\n")
    log("| 重点单定义 | Dev重点单(占比) | 红/黑/走 | **重点不败率** | 重点去走WR | 重点1u纯unit | 重点1u ROI | 非重点不败率 | 重点-非重点不败差 |")
    log("| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    d_dev_l2 = df_l2[df_l2["season"].isin(DEV_SEASONS)]
    for tag, d_src in [
        ("原生J1 H0+F2 全VIP (L3)", df_l3),
        ("原生J1 路线B 无泄漏早临+H0+F2 (L4)", df_l4),
        ("跨庄角球单独拉升单 (L6-L4熔断)", None),
        ("纯无泄漏早临共识 (极简1)", df_sel),
        ("纯 score >= 2.10 (极简2)", df_ssc),
        ("早临共识且 score >= 2.00 (极简3)", df_sbo),
    ]:
        if d_src is not None:
            dd = d_src[d_src["season"].isin(DEV_SEASONS)].copy()
            dd["st1"] = 1.0
            v = dd[dd["stake_prod"] > 1.0]
            nv = dd[dd["stake_prod"] <= 1.0]
        else:
            d4 = df_l4_cb[df_l4_cb["season"].isin(DEV_SEASONS)].copy()
            d5 = df_l5b[df_l5b["season"].isin(DEV_SEASONS)].copy()
            d5["st1"] = 1.0
            k4 = set(_bet_keys(d4[d4["stake_prod"] > 1.0]))
            k5 = set(_bet_keys(d5[d5["stake_prod"] > 1.0]))
            v = d5[_bet_keys(d5).isin(k5 - k4)]
            nv = d5[~_bet_keys(d5).isin(k5 - k4)]
        mv = _metrics(v, n_dev_w, "st1")
        mnv = _metrics(nv, n_dev_w, "st1")
        pct = mv["bets"] / max(1, len(d_dev_l2)) * 100.0
        log(f"| {tag} | {mv['bets']} ({pct:.1f}%) | {mv['r']}/{mv['b']}/{mv['p']} | **{mv['unb']:.2f}%** | {mv['win_dec']:.2f}% | {mv['u_sum']:+.1f} | {mv['roi']:+.2f}% | {mnv['unb']:.2f}% | {mv['unb']-mnv['unb']:+.2f}pp |")

    log(f"\n- Bootstrap (L4+熔断 vs L2 1u)：{_paired_week_boot(df_l2, df_l4_cb, dev_weeks)}")
    log(f"- Bootstrap (极简2 sc>=2.10 vs L4+熔断)：{_paired_week_boot(df_l4_cb, df_ssc, dev_weeks)}\n")

    # ===== 实验 2：池子、真/推拆账与 7 项观察名单逐项放回 =====
    print(f"[3/7] 实验 2：池子、真盘/推算盘分账与 7 项观察名单逐项放回 ({time.perf_counter()-t0:.1f}s)...", flush=True)
    df_a1_obs = _eval_plugins(prob_r5, early_mcat_map, delta_map, p_l2, extra_filter=lambda d: d[is_obs(d)], stake_mode="pure_1u")
    df_a2_nogoal = _eval_plugins(prob_r5, early_mcat_map, delta_map, p_l2, extra_filter=lambda d: d[d["mcat"].astype(str).ne("goal")], stake_mode="pure_1u")
    df_a3_obs_carddrv = _eval_plugins(prob_r5, early_mcat_map, delta_map, p_l2, extra_filter=lambda d: d[(is_obs(d) | d["mcat"].astype(str).eq("card")) & d["mcat"].astype(str).ne("goal")], stake_mode="pure_1u")
    df_a4_no_ca = _eval_plugins(prob_r5, early_mcat_map, delta_map, p_l2, extra_filter=lambda d: d[d["market_key"].astype(str).ne("card_asian")], stake_mode="pure_1u")
    df_a5_all20 = _eval_plugins(prob20_r5, early_mcat_map, delta_map, StrategyPlugins(min_season_round=5, min_hk=0.76, watchlist_only_markets=frozenset(), live_confirm_policy="include_added", use_prob_head_vip=False, corner_ext_vip_threshold=None, card_drift_breaker_threshold=None, enable_corner_solo=False), stake_mode="pure_1u")
    df_a6_s2 = _eval_plugins(prob_r5, early_mcat_map, delta_map, StrategyPlugins(min_season_round=5, min_hk=0.76, watchlist_only_markets=watch_7, live_confirm_policy="same_category_swap", use_prob_head_vip=False, corner_ext_vip_threshold=None, card_drift_breaker_threshold=None, enable_corner_solo=False), stake_mode="pure_1u")

    log("## 二、原生 J1 池子、真盘 / 推算盘分账与 7 项观察名单逐项放回\n")
    log(HDR)
    for lbl, d_i, b_i in [
        ("A0 现役混合池(真+推,踢7弱)【基准】", df_l2, None),
        ("A1 纯真盘重选(observed-only)", df_a1_obs, df_l2),
        ("A2 仅去进球(角+牌真&推)", df_a2_nogoal, df_l2),
        ("A3 真盘+牌类推算(踢角球推算与球)", df_a3_obs_carddrv, df_l2),
        ("A4 剔除card_asian(ODDS-SHIFT口径)", df_a4_no_ca, df_l2),
        ("A5 20池全含(不踢7弱)", df_a5_all20, df_l2),
        ("A6 严S2无泄漏早临共识(1u)", df_a6_s2, df_l2),
    ]:
        log(_std14_row(lbl, d_i, n_dev_w, "stake_prod", b_i))

    log("\n### 2.1 A0 混合池大类 × 真盘 / 推算盘 9 切片明细（1u）\n")
    log("| 切片 | Dev注数 | 红/黑/走 | **不败率** | 去走WR | 纯unit | unit回撤 | 实水PnL | 实水回撤 | 实际ROI | 连黑单 | 26-27(单/不败/纯unit) |")
    log("| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
    obs_m = is_obs(df_l2)
    for sl_name, mask in [
        ("全部真盘 (observed)", obs_m),
        ("全部推算盘 (derived)", ~obs_m),
        ("牌盘合计 (card)", df_l2["mcat"].eq("card")),
        ("  - 牌盘真盘", df_l2["mcat"].eq("card") & obs_m),
        ("  - 牌盘推算盘*", df_l2["mcat"].eq("card") & ~obs_m),
        ("角球合计 (corner)", df_l2["mcat"].eq("corner")),
        ("  - 角球真盘", df_l2["mcat"].eq("corner") & obs_m),
        ("  - 角球推算盘*", df_l2["mcat"].eq("corner") & ~obs_m),
        ("进球合计 (goal)", df_l2["mcat"].eq("goal")),
    ]:
        md = _metrics(df_l2[mask & df_l2["season"].isin(DEV_SEASONS)], n_dev_w, "stake_prod")
        mr = _metrics(df_l2[mask & df_l2["season"].eq(REF_SEASON)], 1, "stake_prod")
        log(f"| {sl_name} | {md['bets']} | {md['r']}/{md['b']}/{md['p']} | **{md['unb']:.2f}%** | {md['win_dec']:.2f}% | {md['u_sum']:+.1f} | {md['u_dd']:.1f} | {md['pnl']:+.2f} | {md['pnl_dd']:.2f} | {md['roi']:+.2f}% | {md['b_streak']} | {mr['bets']}单 / {mr['unb']:.1f}% / {mr['u_sum']:+.1f} |")

    log("\n### 2.2 7 项观察名单逐项放回验尸（相对 L2 基准）\n")
    log("| 放回玩法 | 净增/变红黑走 | 放回后注数 | 放回后**不败率** | 放回后纯unit | 放回后实水PnL | 放回后实水DD | 结论 |")
    log("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |")
    base_m = _metrics(df_l2[df_l2["season"].isin(DEV_SEASONS)], n_dev_w, "stake_prod")
    for mk in sorted(watch_7):
        w_minus = frozenset(x for x in watch_7 if x != mk)
        plg = StrategyPlugins(min_season_round=5, min_hk=0.76, score_threshold=1.80, watchlist_only_markets=w_minus, live_confirm_policy="include_added", use_prob_head_vip=False, corner_ext_vip_threshold=None, card_drift_breaker_threshold=None, enable_corner_solo=False)
        d_i = _eval_plugins(prob_r5, early_mcat_map, delta_map, plg, stake_mode="pure_1u")
        md = _metrics(d_i[d_i["season"].isin(DEV_SEASONS)], n_dev_w, "stake_prod")
        du, dp, dunb = md["u_sum"] - base_m["u_sum"], md["pnl"] - base_m["pnl"], md["unb"] - base_m["unb"]
        verdict = "坚决踢掉" if (dunb < -0.15 or dp < -2.0) else ("可考虑放回" if (du > 1.0 and dp > 1.0 and dunb >= -0.05) else "影响极小")
        log(f"| {mk} | {_diff_rbp(df_l2, d_i)} | {md['bets']} | {md['unb']:.2f}% ({dunb:+.2f}pp) | {md['u_sum']:+.1f} ({du:+.1f}) | {md['pnl']:+.2f} ({dp:+.2f}) | {md['pnl_dd']:.2f} | {verdict} |")

    # ===== 实验 3：水门 × 门槛全档扫描 =====
    print(f"[4/7] 实验 3：原生 J1 水门 × 门槛扫描 ({time.perf_counter()-t0:.1f}s)...", flush=True)
    log("\n## 三、原生 J1 水门（0.68 ~ 0.85）× 分数门槛（1.60 ~ 2.10）扫描（L2 1u）\n")
    log(HDR)
    for hk_min in (0.68, 0.70, 0.72, 0.76, 0.80, 0.85):
        plg = StrategyPlugins(min_season_round=5, min_hk=hk_min, score_threshold=1.80, watchlist_only_markets=watch_7, live_confirm_policy="include_added", use_prob_head_vip=False, corner_ext_vip_threshold=None, card_drift_breaker_threshold=None, enable_corner_solo=False)
        d_i = _eval_plugins(prob_r5, early_mcat_map, delta_map, plg, stake_mode="pure_1u")
        mark = "【基准】" if abs(hk_min - 0.76) < 1e-9 else ""
        log(_std14_row(f"水门 hk>={hk_min:.2f} (sc>=1.8){mark}", d_i, n_dev_w, "stake_prod", None if mark else df_l2))
    for sc_thr in (1.60, 1.70, 1.80, 1.90, 2.00, 2.10):
        plg = StrategyPlugins(min_season_round=5, min_hk=0.76, score_threshold=sc_thr, watchlist_only_markets=watch_7, live_confirm_policy="include_added", use_prob_head_vip=False, corner_ext_vip_threshold=None, card_drift_breaker_threshold=None, enable_corner_solo=False)
        d_i = _eval_plugins(prob_r5, early_mcat_map, delta_map, plg, stake_mode="pure_1u")
        mark = "【基准】" if abs(sc_thr - 1.80) < 1e-9 else ""
        log(_std14_row(f"门槛 sc>={sc_thr:.2f} (hk>=0.76){mark}", d_i, n_dev_w, "stake_prod", None if mark else df_l2))

    # ===== 实验 4：无泄漏早盘 19:00 独立 36 窗验收与新旧早盘对照 =====
    print(f"[5/7] 实验 4：无泄漏新版早盘 19:00 独立验收与旧污染早盘对照 ({time.perf_counter()-t0:.1f}s)...", flush=True)
    log("\n## 四、无泄漏早盘 19:00 36 窗独立验收（对比旧 1,941 场让角收盘泄漏早盘）\n")
    ec_dev_w = len(sorted(raw_early_clean.loc[raw_early_clean["season"].isin(DEV_SEASONS), "sales_week"].unique()))
    log(HDR)
    ep_base = _choose_simple(ep_clean, 1.80, min_hk=0.76)
    ep_base["stake_prod"] = 1.0
    log(_std14_row("新无泄漏早盘 19:00 (hk>=0.76, sc>=1.8)【基准】", ep_base, ec_dev_w, "stake_prod", None))
    ep_obs_only = _choose_simple(ep_clean[is_obs(ep_clean)], 1.80, min_hk=0.76)
    ep_obs_only["stake_prod"] = 1.0
    log(_std14_row("新无泄漏早盘 纯真盘重选 (hk>=0.76, sc>=1.8)", ep_obs_only, ec_dev_w, "stake_prod", ep_base))
    for hk_m in (0.72, 0.80):
        d_e = _choose_simple(ep_clean, 1.80, min_hk=hk_m)
        d_e["stake_prod"] = 1.0
        log(_std14_row(f"新无泄漏早盘 水门 hk>={hk_m:.2f} (sc>=1.8)", d_e, ec_dev_w, "stake_prod", ep_base))
    for sc_m in (1.60, 1.70, 1.90, 2.00):
        d_e = _choose_simple(ep_clean, sc_m, min_hk=0.76)
        d_e["stake_prod"] = 1.0
        log(_std14_row(f"新无泄漏早盘 门槛 sc>={sc_m:.2f} (hk>=0.76)", d_e, ec_dev_w, "stake_prod", ep_base))
    # 对比旧污染早盘 OOF（若存在，使用其独立原始 valid_raw + 按 match_id 补齐 round_no，不依赖旧早盘 parquet 线对齐）
    if (OLD_C1_EARLY_RAW / "C1_early_s42").is_dir():
        try:
            old_exp_store = RawOOFStore(OLD_C1_EARLY_RAW)
            raw_early_old_42 = replay_raw_oof_arm(old_exp_store, "C1_early_s42", early_wids, eds_meta_1)
            if (OLD_C1_EARLY_RAW / "C1_early_s2024").is_dir():
                raw_early_old_24 = replay_raw_oof_arm(old_exp_store, "C1_early_s2024", early_wids, eds_meta_1)
                old_key = ["match_id", "market_key", "side_tag", "line"]
                m_old = raw_early_old_42.merge(
                    raw_early_old_24[[*old_key, "score", "score_raw_odd"]],
                    on=old_key, how="inner", suffixes=("", "_24"),
                )
                m_old["score"] = 0.5 * (m_old["score"] + m_old["score_24"])
                m_old["score_raw_odd"] = 0.5 * (m_old["score_raw_odd"] + m_old["score_raw_odd_24"])
                raw_early_old = m_old.drop(columns=["score_24", "score_raw_odd_24"])
            else:
                raw_early_old = raw_early_old_42
            eo = filter_pool(raw_early_old, "excl_corner_hcap")
            eo = eo.loc[pd.to_numeric(eo["round_no"], errors="coerce").ge(5) & ~eo["market"].isin(watch_7)]
            eo_pk = _choose_simple(eo, 1.80, min_hk=0.76)
            eo_pk["stake_prod"] = 1.0
            log(_std14_row("对照: 旧污染早盘 C1_early (含1,941场收盘泄漏)", eo_pk, ec_dev_w, "stake_prod", ep_base))
        except Exception as exc:
            log(f"> 注：旧污染早盘对照重放跳过（{exc}）。")

    # ===== 实验 5：模型瘦身挑战者 PK（等量 Top-K 公平对照） =====
    print(f"[6/7] 实验 5：模型瘦身挑战者 PK（原生 J1 36 窗零重训误差直接重放）({time.perf_counter()-t0:.1f}s)...", flush=True)
    log("\n## 五、模型瘦身挑战者 PK（原生 J1 36 窗等量 Top-K 公平对照，锁死 L2 1u 池）\n")
    n_dev_target = int(df_l2["season"].isin(DEV_SEASONS).sum())
    n_ref_target = int(df_l2["season"].eq(REF_SEASON).sum())
    log(f"- 等量控制：所有挑战者按自身最高分在开发季取严格前 `{n_dev_target}` 单、在 `2026-27` 取严格前 `{n_ref_target}` 单，消除尺度漂移干扰。\n")
    log(HDR)
    log(_std14_row("M0 现役6族6视角 (zpen=0.30)【基准】", df_l2, n_dev_w, "stake_prod", None))

    def _eval_challenger(label: str, fam_w: dict[str, float], zpen: float = 0.30, views_override: list[str] | None = None):
        if views_override is None:
            rep = replay_raw_oof_arm(j1_store, J1_ARM_NAME, j1_wids, ds_meta_1, family_weights=fam_w, zpen_gamma=zpen)
        else:
            # 仅取指定视角子集重放
            from model.core.raw_oof_store import combine_spec_component_scores, combine_view_family_duals, compute_ref_scales_from_duals
            parts = []
            for wid in j1_wids:
                win = j1_store.load_window_raw(J1_ARM_NAME, wid)
                meta, valid, cal = win["metadata"], win["valid_raw"], win["cal_tail_raw"]
                p_parts = []
                for idx, comp in enumerate(meta["components"]):
                    va_d = {(v, f): valid[f"comp__{idx}__{v}__{f}"].to_numpy(dtype=float) for v in views_override for f in fam_w}
                    cal_d = {(v, f): cal[f"comp__{idx}__{v}__{f}"].to_numpy(dtype=float) for v in views_override for f in fam_w}
                    sc = compute_ref_scales_from_duals(cal, cal_d, views_override, fam_w, cal_rounds=meta.get("cal_rounds"))
                    b = combine_view_family_duals(valid, va_d, views_override, fam_w, sc, zpen_gamma=zpen, mkt_zcal=False, return_bundle=True)
                    p_parts.append((float(comp["weight"]), b["score_policy"]))
                out_w = valid.loc[:, [c for c in valid.columns if not c.startswith("comp__")]].copy()
                out_w["match_id"] = pd.to_numeric(out_w["match_id"], errors="raise").astype(np.int64)
                out_w["score"] = combine_spec_component_scores(p_parts)
                out_w["window_id"] = str(wid)
                parts.append(out_w)
            rep = pd.concat(parts, ignore_index=True)
            rep = rep.merge(ds_meta_1[["match_id", "team_played_min"]], on="match_id", how="left", validate="many_to_one")
            rep["round_no"] = pd.to_numeric(rep["team_played_min"], errors="coerce") + 1
            ko_bjt = pd.to_datetime(rep["kickoff_utc"], format="mixed", utc=True).dt.tz_convert("Asia/Shanghai")
            sday = (ko_bjt - pd.Timedelta(hours=12)).dt.normalize()
            rep["sales_day"] = sday.dt.strftime("%Y-%m-%d")
            iso = sday.dt.isocalendar()
            rep["sales_week"] = iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)
        pool = filter_pool(rep, "excl_corner_hcap")
        pool = pool.loc[
            pd.to_numeric(pool["round_no"], errors="coerce").ge(5)
            & pd.to_numeric(pool["hk_odds"], errors="coerce").ge(0.76)
            & (~pool["market"].isin(watch_7))
        ].copy()
        per_m = pool.sort_values(["score", "pair_id"], ascending=[False, True], kind="mergesort").drop_duplicates("match_id", keep="first")
        dev_top = per_m[per_m["season"].isin(DEV_SEASONS)].nlargest(n_dev_target, "score")
        ref_top = per_m[per_m["season"].eq(REF_SEASON)].nlargest(n_ref_target, "score")
        comb = pd.concat([dev_top, ref_top], ignore_index=True)
        comb["stake_prod"] = 1.0
        log(_std14_row(label, comb, n_dev_w, "stake_prod", df_l2))

    _eval_challenger("M1 仅 lin_reg (6视角)", {"lin_reg": 1.0})
    _eval_challenger("M2 仅线性双雄 (lin_reg+cls_bt)", {"lin_reg": 0.5, "cls_bt": 0.5})
    _eval_challenger("M3 线性+双树 (lin+lgb_reg+xgb_reg)", {"lin_reg": 1/3, "lgb_reg": 1/3, "xgb_reg": 1/3})
    _eval_challenger("M4 仅树模型 (lgb_reg+xgb_reg+lgb_cls)", {"lgb_reg": 1/3, "xgb_reg": 1/3, "lgb_cls": 1/3})
    _eval_challenger("M5 6族仅 L6d 单视角", EQUAL_6FAM, views_override=["L6d"])
    _eval_challenger("M6 6族去掉半全场冲突惩罚 (zpen=0)", EQUAL_6FAM, zpen=0.0)

    # ===== 实验 6：25/26 -> 26/27 出单率腰斩专项根因诊断 =====
    print(f"[7/7] 实验 6 & 7：出单率漂移根因诊断 + 标定原生 J1 H0+F2 候选概率头 ({time.perf_counter()-t0:.1f}s)...", flush=True)
    log("\n## 六、近季出单率腰斩（25/26 → 26/27）与盘口均线 / 特征分布漂移诊断\n")
    r5_matches_by_sea = prob_r5.groupby("season")["match_id"].nunique().to_dict()
    log("### 6.1 分季单量、出单率与不败率（L2 1u 基线，检查单季不败 >=55% 与缩量 >50% 红线）\n")
    log("| 赛季 | R5+总场次 | 注数(出单率) | 球/角/牌注数 | 红/黑/走 | **不败率** | 去走WR | 纯unit | 实水PnL | 实水回撤 | 实际ROI | 连黑/连亏日 |")
    log("| :--- | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for sea in ALL_SEASONS:
        sub = df_l2[df_l2["season"].eq(sea)]
        tot_m = int(r5_matches_by_sea.get(sea, 0))
        md = _metrics(sub, 1, "stake_prod")
        vc = sub["mcat"].astype(str).value_counts()
        mix_n = f"{vc.get('goal',0)}/{vc.get('corner',0)}/{vc.get('card',0)}"
        log(f"| {sea} | {tot_m} | {md['bets']} ({md['bets']/max(1,tot_m)*100:.1f}%) | {mix_n} | {md['r']}/{md['b']}/{md['p']} | **{md['unb']:.2f}%** | {md['win_dec']:.2f}% | {md['u_sum']:+.1f} | {md['pnl']:+.2f} | {md['pnl_dd']:.2f} | {md['roi']:+.2f}% | {md['b_streak']}/{md['d_streak']} |")

    # 分季最高分分布 + 盘口均值线 vs 实际场均结果
    per_m_l2_all = prob_r5.loc[
        pd.to_numeric(prob_r5["hk_odds"], errors="coerce").ge(0.76) & (~prob_r5["market"].isin(watch_7))
    ].sort_values(["score", "pair_id"], ascending=[False, True], kind="mergesort").drop_duplicates("match_id", keep="first")

    conn = sqlite3.connect(f"file:{DB_PATH.resolve().as_posix()}?mode=ro", uri=True)
    act_df = pd.read_sql_query(
        "SELECT fixture_id AS match_id, home_goals+away_goals AS act_goals, home_corners+away_corners AS act_corners, "
        "COALESCE(home_yellows,0)+COALESCE(away_yellows,0)+COALESCE(home_reds,0)+COALESCE(away_reds,0) AS act_cards "
        "FROM fixtures WHERE home_goals IS NOT NULL",
        conn,
    )
    conn.close()
    act_df["match_id"] = act_df["match_id"].astype(np.int64)
    ds_diag = pd.read_parquet(
        CLOSING_DS,
        columns=["match_id", "season", "team_played_min", "market_key", "side_tag", "line", "eff_line", "mkt_water_skew", "water_edge_eff", "ad_event_edge", "card_clash_edge"],
        use_threads=False,
    )
    ds_diag["match_id"] = pd.to_numeric(ds_diag["match_id"], errors="coerce").astype(np.int64)
    ds_diag = ds_diag.loc[pd.to_numeric(ds_diag["team_played_min"], errors="coerce").ge(4) & ds_diag["season"].isin(ALL_SEASONS)].merge(act_df, on="match_id", how="left")

    log("\n### 6.2 分季每场最高分分布 & 核心盘口均线 vs 实际场均结果\n")
    log("| 赛季 | 每场最高分 P50/P90/P95 | 牌盘均值线 vs 实发牌 | 角球均值线 vs 实发角 | 大小球均值线 vs 实发球 | 牌盘 |skew| P50/P90 | 牌盘 water_edge_eff std | ad_event_edge std |")
    log("| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: |")
    for sea in ALL_SEASONS:
        sc_s = pd.to_numeric(per_m_l2_all.loc[per_m_l2_all["season"].eq(sea), "score"], errors="coerce").dropna()
        p50, p90, p95 = (np.quantile(sc_s, [0.50, 0.90, 0.95]) if len(sc_s) else (0, 0, 0))
        sub = ds_diag[ds_diag["season"].eq(sea)]
        cl = sub[(sub["market_key"] == "card_line") & (sub["side_tag"] == "over")].drop_duplicates("match_id")
        cr = sub[(sub["market_key"] == "corner_line") & (sub["side_tag"] == "over")].drop_duplicates("match_id")
        gl = sub[(sub["market_key"] == "goal_line") & (sub["side_tag"] == "over")].drop_duplicates("match_id")
        sk_abs = pd.to_numeric(cl["mkt_water_skew"], errors="coerce").abs().dropna()
        sk50, sk90 = (np.quantile(sk_abs, [0.50, 0.90]) if len(sk_abs) else (0, 0))
        we_std = float(pd.to_numeric(cl["water_edge_eff"], errors="coerce").std())
        ad_std = float(pd.to_numeric(cl["ad_event_edge"], errors="coerce").std())
        log(
            f"| {sea} | {p50:.2f} / {p90:.2f} / {p95:.2f} | "
            f"{cl['eff_line'].mean():.2f} vs {cl['act_cards'].mean():.2f} | "
            f"{cr['eff_line'].mean():.2f} vs {cr['act_corners'].mean():.2f} | "
            f"{gl['eff_line'].mean():.2f} vs {gl['act_goals'].mean():.2f} | "
            f"{sk50:.4f} / {sk90:.4f} | {we_std:.4f} | {ad_std:.4f} |"
        )

    # ===== 实验 7：原生 J1 36 窗概率头候选件标定与新旧对比 =====
    log("\n## 七、原生 J1 36 窗 H0+F2 概率头候选件标定与现役对照\n")
    cand_path = _save_live_h0_f2(
        target_path=CANDIDATE_PROB_HEAD,
        base_canonical_id="big5.closing_proxy_live.multi.v33_clean-v3.3.0",
        oof_dir=_J1_CLOSING_RAW_OOF,
        arm_name=J1_ARM_NAME,
    )
    import joblib
    old_head_meta = joblib.load(ROOT / active["prob_head_path"]).get("metadata", {})
    new_head_meta = joblib.load(cand_path).get("metadata", {})
    old_cal = old_head_meta.get("causal_oof_validation", {})
    new_cal = new_head_meta.get("causal_oof_validation", {})
    log("| 概率头版本 | 实际训练 OOF 来源 | Dev校验样本 | Brier (y_unb) | LogLoss | StateNLL | mean_p vs 实测不败 |")
    log("| :--- | :--- | ---: | ---: | ---: | ---: | :---: |")
    log(f"| 现役文件 (`h0_f2_live_v33_closing_j1.joblib`) | {old_head_meta.get('source')} | {old_cal.get('n')} | {old_cal.get('brier_unb')} | {old_cal.get('logloss_unb')} | {old_cal.get('state_nll')} | {old_cal.get('mean_p_unb')}% vs {old_cal.get('emp_unb')}% |")
    log(f"| **新候选件** (`{cand_path.name}`) | {new_head_meta.get('source')} | {new_cal.get('n')} | {new_cal.get('brier_unb')} | {new_cal.get('logloss_unb')} | {new_cal.get('state_nll')} | {new_cal.get('mean_p_unb')}% vs {new_cal.get('emp_unb')}% |")
    log(f"\n> 候选件已落盘至 `{cand_path.relative_to(ROOT).as_posix()}`，未覆盖现役 `active.json`，待拍板后切换。\n")
    log(f"总评测耗时：`{time.perf_counter() - t0:.1f}s`。")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[EVAL-DONE] 7 项北极星总报告已落盘：{REPORT_PATH}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("early_oof", "eval", "all"), default="all")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--inner-threads", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    if args.stage in ("early_oof", "all"):
        run_early_oof_stage(workers=args.workers, inner_threads=args.inner_threads, smoke=args.smoke)
    if args.stage in ("eval", "all") and not args.smoke:
        run_eval_stage()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
