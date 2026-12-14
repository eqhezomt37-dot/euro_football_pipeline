"""V3.3 临场盘口分布错配 36 窗双 seed 2x2 严格对照实验。

实验目的：
  验证“假 T-20 稀疏历史流水训练 vs 终盘（匹配线上 81%~95% 真实 T-20）训练”在 36 窗双 seed
  (42 + 2024) 下的完整 2x2 交叉表现，并拆解真实盘 (observed) 与推算盘 (model_derived)。

四组对照臂（同一 36 窗切分、同一 V3.3 C1 6 族配方、同一每场 40 行 all_20 宇宙）：
  1. T20_on_T20         : Train=假T20 -> Eval=假T20（现役回测口径）
  2. T20_on_CLOSING     : Train=假T20 -> Eval=终盘（现役 V3.3 线上真实遭遇）
  3. CLOSING_on_CLOSING : Train=终盘  -> Eval=终盘（终盘训练匹配线上真实 T-20）
  4. CLOSING_on_T20     : Train=终盘  -> Eval=假T20（终盘训练遭遇未更新盘口）

用法：
  python -B -u research/experiments/EXP-V33-ODDS-SHIFT/run_odds_shift_36w.py --smoke
  python -B -u research/experiments/EXP-V33-ODDS-SHIFT/run_odds_shift_36w.py
"""
from __future__ import annotations

import os

# 多进程启动前强制锁死底层 BLAS 线程，避免线程爆炸与系统卡顿
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
from dataclasses import replace
import gc
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

from model.configs import get_spec
from model.core.canonical_center import CanonicalPrefixCenterer
from model.core.feature_sets import get_feature_set
from model.core.raw_oof_store import (
    RawOOFStore,
    combine_spec_component_scores,
    combine_view_family_duals,
    compute_ref_scales_from_duals,
)
from model.core.v2_engine import fit_v2_spec_bundle, predict_v2_spec_bundle_with_raw
from model.pipelines.paths import DATASETS_DIR

# ---------------------------------------------------------------------------
# 固定路径与生产对齐口径
# ---------------------------------------------------------------------------
OUT_DIR = Path(__file__).resolve().parent
RAW_DIR = OUT_DIR / "raw_oof"
REPORT_PATH = OUT_DIR / "odds_shift_36w_report.md"

L0_RAW_DIR = ROOT / "research/experiments/EXP-V33-F2-F5-L3-PK/V32_clean_base/raw_oof"
L0_MODEL_NAME = "V32_clean_base_live"

T20_DS_PATH = DATASETS_DIR / "big5_v32_live_t20_train_clean.parquet"
CLOSING_DS_PATH = DATASETS_DIR / "big5_v32_dataset.parquet"

SPEC_NAME = "big5.closing_proxy_live.multi.v32_clean-v3.2.0"
EQUAL_6FAM = {
    "lin_reg": 1.0,
    "cls_bt": 1.0,
    "krr_nys": 1.0,
    "lgb_reg": 1.0,
    "xgb_reg": 1.0,
    "lgb_cls": 1.0,
}
STOCHASTIC_4FAM = {"krr_nys": 0.25, "lgb_reg": 0.25, "xgb_reg": 0.25, "lgb_cls": 0.25}
DETERMINISTIC_2FAM = ("lin_reg", "cls_bt")

DEV_SEASONS = ("2023-24", "2024-25", "2025-26")
REF_SEASON = "2026-27"
ALL_SEASONS = (*DEV_SEASONS, REF_SEASON)
WATCHLIST_MARKETS = frozenset({"card_asian"})
CORNER_SOLO_MARKETS = frozenset({"corner_line", "away_corner_ft", "away_corner_h1"})
VALID_POOLS = frozenset({"Real_Asian", "Derived_Star"})

# 4 个交叉臂名称（(train_src, eval_src) -> model_name）
ARM_NAMES: dict[tuple[str, str], str] = {
    ("t20", "t20"): "T20_on_T20",
    ("t20", "closing"): "T20_on_CLOSING",
    ("closing", "closing"): "CLOSING_on_CLOSING",
    ("closing", "t20"): "CLOSING_on_T20",
}

# 子进程只读上下文缓存（每进程按当前 train_src 只常驻 1 份完整训练表 + 另一份仅保留评测季子集，防爆内存）
_W_TRAIN_SRC: str | None = None
_W_CTX: dict[str, Any] | None = None
_W_INNER_THREADS: int = 2

_META_REQUIRED_COLS: tuple[str, ...] = (
    "match_id", "pair_id", "season", "league", "kickoff_utc", "label_available_at",
    "rel_round", "team_played_min", "pool_tag", "mcat", "kind", "market", "market_key",
    "side_tag", "target_team", "is_half", "is_star", "price_origin",
    "line", "eff_line", "hk_odds", "y_win", "y_unb", "y_push", "unit", "luck_overperf",
)


def _set_below_normal_priority() -> None:
    """Windows 下将进程设为 BelowNormal，防止后台多进程影响交互流畅度。"""
    if sys.platform != "win32":
        return
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetCurrentProcess()
        kernel32.SetPriorityClass(handle, 0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS
    except Exception:
        pass


def _needed_columns(path: Path, feature_cols: tuple[str, ...]) -> list[str]:
    schema_cols = set(pq.ParquetFile(path).schema_arrow.names)
    wanted = list(dict.fromkeys([*_META_REQUIRED_COLS, *feature_cols]))
    return [c for c in wanted if c in schema_cols]


def _load_clean_dataset(path: Path, feature_cols: tuple[str, ...], *, eval_seasons_only: bool = False) -> dict[str, Any]:
    """按需读列加载单份底表并做 V3.3 C1 统一预处理（all_20 池 + 非进球 luck 归零 + 因果可用时间）。"""
    df = pd.read_parquet(path, columns=_needed_columns(path, feature_cols), use_threads=False)
    df["match_id"] = pd.to_numeric(df["match_id"], errors="raise").astype(np.int64)
    if "pool_tag" in df.columns:
        df = df.loc[df["pool_tag"].astype(str).isin(VALID_POOLS)]
    if eval_seasons_only:
        df = df.loc[df["season"].astype(str).isin(ALL_SEASONS)]
    df = df.reset_index(drop=True)
    # V3.3 C1 P0-01：非进球盘 luck_overperf 严格置 0.0
    if "luck_overperf" in df.columns:
        df.loc[df["mcat"].astype(str).ne("goal"), "luck_overperf"] = 0.0
    ko = pd.to_datetime(df["kickoff_utc"], format="mixed", utc=True)
    ready = ko + pd.Timedelta(minutes=150)
    if "label_available_at" in df.columns:
        la = pd.to_datetime(df["label_available_at"], format="mixed", utc=True, errors="coerce")
        ready = pd.Series(np.where(la.notna() & (la > ready), la, ready), index=df.index)
        ready = pd.to_datetime(ready, utc=True)
    label_ok = (
        pd.to_numeric(df["unit"], errors="coerce").notna()
        & pd.to_numeric(df["y_win"], errors="coerce").notna()
        & pd.to_numeric(df["y_unb"], errors="coerce").notna()
        & pd.to_numeric(df["y_push"], errors="coerce").notna()
        & pd.to_numeric(df["hk_odds"], errors="coerce").notna()
    ).to_numpy()
    return {
        "df": df,
        "ko_ns": ko.astype("int64").to_numpy(),
        "ready_ns": ready.astype("int64").to_numpy(),
        "label_ok": label_ok,
    }


def _worker_init(inner_threads: int) -> None:
    global _W_TRAIN_SRC, _W_CTX, _W_INNER_THREADS
    _set_below_normal_priority()
    _W_INNER_THREADS = int(inner_threads)
    _W_TRAIN_SRC = None
    _W_CTX = None


def _ensure_worker_ctx(train_src: str) -> dict[str, Any]:
    """按当前 train_src 加载完整训练表，另一套盘口仅保留 4 个测试季验证行；切轨前先释放旧内存。"""
    global _W_TRAIN_SRC, _W_CTX
    if _W_TRAIN_SRC == train_src and _W_CTX is not None:
        return _W_CTX
    _W_CTX = None
    _W_TRAIN_SRC = None
    gc.collect()
    base_spec = get_spec(SPEC_NAME)
    feature_cols, _ = get_feature_set(base_spec.feature_set)
    spec_s42 = replace(base_spec, seeds=(42,))
    spec_s2024 = replace(base_spec, seeds=(2024,), family_weights=dict(STOCHASTIC_4FAM))
    _W_CTX = {
        "t20": _load_clean_dataset(T20_DS_PATH, feature_cols, eval_seasons_only=(train_src != "t20")),
        "closing": _load_clean_dataset(CLOSING_DS_PATH, feature_cols, eval_seasons_only=(train_src != "closing")),
        "spec_s42": spec_s42,
        "spec_s2024": spec_s2024,
        "base_spec": base_spec,
    }
    _W_TRAIN_SRC = train_src
    return _W_CTX


def _merge_two_seeds_duals(
    duals_42: dict[tuple[str, str], np.ndarray],
    duals_24: dict[tuple[str, str], np.ndarray],
    views: tuple[str, ...],
) -> dict[tuple[str, str], np.ndarray]:
    """等权合成 seed=42 与 seed=2024 双 seed dual（确定性 2 族直接复用 seed=42，零误差）。"""
    merged: dict[tuple[str, str], np.ndarray] = {}
    for v in views:
        for fam in EQUAL_6FAM:
            key = (v, fam)
            if fam in DETERMINISTIC_2FAM:
                merged[key] = np.asarray(duals_42[key], dtype=np.float64)
            else:
                merged[key] = 0.5 * (
                    np.asarray(duals_42[key], dtype=np.float64)
                    + np.asarray(duals_24[key], dtype=np.float64)
                )
    return merged


def _worker_run_one(task: tuple[str, str]) -> tuple[str, str, int, int, int, float]:
    """完成单个 (train_src, wid) 的双 seed 训练，并同步预测 t20 与 closing 两套验证盘口。"""
    train_src, wid = task
    tw = time.perf_counter()
    ctx = _ensure_worker_ctx(train_src)
    l0_store = RawOOFStore(L0_RAW_DIR)
    out_store = RawOOFStore(RAW_DIR)

    l0_win = l0_store.load_window_raw(L0_MODEL_NAME, wid)
    l0_meta = l0_win["metadata"]
    l0_valid = l0_win["valid_raw"]
    cutoff_ts = pd.Timestamp(l0_meta["train_cutoff_utc"])
    if cutoff_ts.tzinfo is None:
        cutoff_ts = cutoff_ts.tz_localize("UTC")
    cutoff_ns = int(cutoff_ts.value)
    va_mids = pd.to_numeric(l0_valid["match_id"], errors="raise").astype(np.int64).unique()

    tr_ctx = ctx[train_src]
    tr_mask = tr_ctx["label_ok"] & (tr_ctx["ko_ns"] < cutoff_ns) & (tr_ctx["ready_ns"] <= cutoff_ns)
    tr_df = tr_ctx["df"].loc[tr_mask].reset_index(drop=True)

    # 同一批验证场次分别取 T-20 稀疏盘口与终盘动态盘口（均过滤有效标签行）
    va_by_eval: dict[str, pd.DataFrame] = {}
    for eval_src in ("t20", "closing"):
        ec = ctx[eval_src]
        vmask = ec["label_ok"] & ec["df"]["match_id"].isin(va_mids).to_numpy()
        va_by_eval[eval_src] = ec["df"].loc[vmask].reset_index(drop=True)

    # 严格前缀冻结标准化器：仅在 tr_df 拟合，同时变换训练与两套验证集
    centerer = CanonicalPrefixCenterer().fit(tr_df)
    tr_fit = centerer.transform(tr_df)
    va_fit_by_eval = {k: centerer.transform(v) for k, v in va_by_eval.items()}

    # 1) seed=42 全 6 族
    spec_42 = ctx["spec_s42"]
    fit_42 = fit_v2_spec_bundle(
        tr_fit, spec_42, fit_ref_scales=True,
        n_jobs=_W_INNER_THREADS, group_workers=1,
        tree_backend="native", matrix_cache=True, native_bin_cache=False,
        return_cal_artifacts=True,
    )
    cal_art_42 = fit_42["_cal_artifacts"]
    cal_meta_df = cal_art_42[0]["df"]
    cal_rounds = list((fit_42["components"][0]["bundle"].get("ref_scales") or {}).get("cal_rounds") or [])

    va_raw_42: dict[str, list[dict[tuple[str, str], np.ndarray]]] = {}
    for eval_src, va_fit in va_fit_by_eval.items():
        _, comps_42 = predict_v2_spec_bundle_with_raw(fit_42, va_fit, return_bundle=False)
        va_raw_42[eval_src] = comps_42

    comp_meta = [
        {
            "name": comp["name"],
            "weight": float(comp["weight"]),
            "views": list(spec_42.views),
            "family_weights": dict(EQUAL_6FAM),
            "zpen_gamma": float(spec_42.zpen_gamma),
            "mkt_zcal": False,
        }
        for comp in fit_42["components"]
    ]
    # 及时释放 seed=42 模型与矩阵缓存，显著压低多进程峰值内存
    del fit_42
    gc.collect()

    # 2) seed=2024 仅 4 随机族（确定性 lin_reg/cls_bt 复用 seed=42，数值完全等价）
    spec_24 = ctx["spec_s2024"]
    fit_24 = fit_v2_spec_bundle(
        tr_fit, spec_24, fit_ref_scales=True,
        n_jobs=_W_INNER_THREADS, group_workers=1,
        tree_backend="native", matrix_cache=True, native_bin_cache=False,
        return_cal_artifacts=True,
    )
    cal_art_24 = fit_24["_cal_artifacts"]
    views = tuple(spec_42.views)
    merged_cal_comps = [
        _merge_two_seeds_duals(a42["raw_duals"], a24["raw_duals"], views)
        for a42, a24 in zip(cal_art_42, cal_art_24)
    ]

    for eval_src, va_fit in va_fit_by_eval.items():
        _, comps_24 = predict_v2_spec_bundle_with_raw(fit_24, va_fit, return_bundle=False)
        merged_va_comps = [
            _merge_two_seeds_duals(c42, c24, views)
            for c42, c24 in zip(va_raw_42[eval_src], comps_24)
        ]
        arm_name = ARM_NAMES[(train_src, eval_src)]
        out_store.save_window_raw(
            arm_name, wid, va_by_eval[eval_src], merged_va_comps, cal_meta_df, merged_cal_comps,
            {
                "views": list(views),
                "cal_rounds": cal_rounds,
                "data_snapshot_sha": f"{arm_name}_2seed_v1",
                "protocol_sha": l0_meta["protocol_sha"],
                "train_cutoff_utc": l0_meta["train_cutoff_utc"],
                "fit_count": int(len(tr_fit)),
                "components": comp_meta,
            },
        )

    del fit_24
    gc.collect()
    dt = round(time.perf_counter() - tw, 1)
    return train_src, wid, int(len(tr_fit)), int(len(va_by_eval["t20"])), int(len(va_by_eval["closing"])), dt


def _replay_arm(store: RawOOFStore, arm_name: str, wids: list[str], ds_meta: pd.DataFrame) -> pd.DataFrame:
    """将指定臂的 36 窗 raw_oof 按现役 zpen_gamma=0.30 重放为统一评分明细表。"""
    parts: list[pd.DataFrame] = []
    for wid in wids:
        win = store.load_window_raw(arm_name, wid)
        meta = win["metadata"]
        valid = win["valid_raw"]
        cal = win["cal_tail_raw"]
        views = list(meta["views"])
        policy_parts: list[tuple[float, np.ndarray]] = []
        raw_parts: list[tuple[float, np.ndarray]] = []
        for idx, comp in enumerate(meta["components"]):
            w = float(comp["weight"])
            va_duals = {(v, f): valid[f"comp__{idx}__{v}__{f}"].to_numpy(dtype=float) for v in views for f in EQUAL_6FAM}
            cal_duals = {(v, f): cal[f"comp__{idx}__{v}__{f}"].to_numpy(dtype=float) for v in views for f in EQUAL_6FAM}
            scales = compute_ref_scales_from_duals(cal, cal_duals, views, EQUAL_6FAM, cal_rounds=meta.get("cal_rounds"))
            bundle = combine_view_family_duals(
                valid, va_duals, views, EQUAL_6FAM, scales,
                zpen_gamma=0.30, mkt_zcal=False, return_bundle=True,
            )
            policy_parts.append((w, bundle["score_policy"]))
            raw_parts.append((w, bundle["score_raw_odd"]))
        out = valid.loc[:, [c for c in valid.columns if not c.startswith("comp__")]].copy()
        out["match_id"] = pd.to_numeric(out["match_id"], errors="raise").astype(np.int64)
        out["score"] = combine_spec_component_scores(policy_parts)
        out["score_raw_odd"] = combine_spec_component_scores(raw_parts)
        out["window_id"] = str(wid)
        parts.append(out)

    rep = pd.concat(parts, ignore_index=True)
    # 按 match_id 补齐 round_no（team_played_min + 1）
    if "team_played_min" not in rep.columns and "team_played_min" in ds_meta.columns:
        m_round = ds_meta[["match_id", "team_played_min"]].drop_duplicates("match_id")
        rep = rep.merge(m_round, on="match_id", how="left", validate="many_to_one")
    rep["round_no"] = pd.to_numeric(rep.get("team_played_min"), errors="coerce") + 1
    ko_bjt = pd.to_datetime(rep["kickoff_utc"], format="mixed", utc=True).dt.tz_convert("Asia/Shanghai")
    sday = (ko_bjt - pd.Timedelta(hours=12)).dt.normalize()
    rep["sales_day"] = sday.dt.strftime("%Y-%m-%d")
    iso = sday.dt.isocalendar()
    rep["sales_week"] = iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)
    return rep.reset_index(drop=True)


def _select_main_picks(oof: pd.DataFrame, thr: float = 1.80, min_hk: float = 0.76, min_round: int = 5) -> pd.DataFrame:
    """生产主推口径：>=1.80、hk>=0.76、R5+、剔除观察盘 card_asian、每场最高分 1 单。"""
    d = oof.loc[
        (pd.to_numeric(oof["hk_odds"], errors="coerce") >= min_hk)
        & (pd.to_numeric(oof["round_no"], errors="coerce") >= min_round)
        & (~oof["market_key"].astype(str).isin(WATCHLIST_MARKETS))
        & (pd.to_numeric(oof["score"], errors="coerce") >= thr)
    ].copy()
    if d.empty:
        return d
    d = d.sort_values(["match_id", "score", "hk_odds"], ascending=[True, False, False], kind="mergesort")
    return d.drop_duplicates("match_id", keep="first").reset_index(drop=True)


def _select_corner_solo(oof: pd.DataFrame, main_picks: pd.DataFrame, thr: float = 1.65, min_hk: float = 0.76, min_round: int = 5) -> pd.DataFrame:
    """生产独立角球赛道：主推未选中的场次中，角球指定 3 市场 >=1.65 每场最高分 1 单。"""
    used = set(main_picks["match_id"].tolist()) if not main_picks.empty else set()
    d = oof.loc[
        (pd.to_numeric(oof["hk_odds"], errors="coerce") >= min_hk)
        & (pd.to_numeric(oof["round_no"], errors="coerce") >= min_round)
        & (oof["market_key"].astype(str).isin(CORNER_SOLO_MARKETS))
        & (~oof["match_id"].isin(used))
        & (pd.to_numeric(oof["score"], errors="coerce") >= thr)
    ].copy()
    if d.empty:
        return d
    d = d.sort_values(["match_id", "score", "hk_odds"], ascending=[True, False, False], kind="mergesort")
    return d.drop_duplicates("match_id", keep="first").reset_index(drop=True)


def _calc_metrics(df: pd.DataFrame, n_weeks: int = 1) -> dict[str, Any]:
    if df.empty:
        return dict(
            bets=0, wpw=0.0, mix="-", unb=0.0, win_dec=0.0,
            u_sum=0.0, u_dd=0.0, pnl=0.0, pnl_dd=0.0, roi=0.0,
            b_streak=0, d_streak=0,
        )
    d = df.sort_values("kickoff_utc", kind="mergesort")
    u = pd.to_numeric(d["unit"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    hk = pd.to_numeric(d["hk_odds"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    pnl = np.where(u > 0.0, u * hk, u)
    unb = float((u >= -1e-12).mean() * 100.0)
    dec = np.abs(u) > 1e-12
    win_dec = float((u[dec] > 0.0).mean() * 100.0) if dec.any() else 0.0
    vc = d["mcat"].astype(str).value_counts()
    n = len(d)
    mix = f"{vc.get('goal', 0)/n*100:.0f}%/{vc.get('corner', 0)/n*100:.0f}%/{vc.get('card', 0)/n*100:.0f}%"

    cur_s = max_s = 0
    for val in u:
        if val < -1e-12:
            cur_s += 1
            max_s = max(max_s, cur_s)
        elif val > 1e-12:
            cur_s = 0
    day_df = pd.DataFrame({"sday": d["sales_day"].to_numpy(), "u": u, "pnl": pnl}).groupby("sday", sort=True).sum()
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
        u_sum=round(float(u.sum()), 1), u_dd=round(u_dd, 1),
        pnl=round(float(pnl.sum()), 2), pnl_dd=round(p_dd, 2),
        roi=round(float(pnl.sum() / n * 100.0), 2),
        b_streak=max_s, d_streak=max_d,
    )


def _paired_week_boot(base_df: pd.DataFrame, cand_df: pd.DataFrame, weeks: list[str]) -> str:
    def _agg(df: pd.DataFrame) -> np.ndarray:
        d = df.loc[df["season"].isin(DEV_SEASONS)].copy()
        if d.empty:
            return np.zeros((len(weeks), 4), dtype=float)
        u = d["unit"].astype(float).to_numpy()
        hk = d["hk_odds"].astype(float).to_numpy()
        d["_pnl"] = np.where(u > 0.0, u * hk, u)
        d["_st"] = 1.0
        d["_win"] = ((u > 0.0) & (np.abs(u) > 1e-12)).astype(float)
        d["_dec"] = (np.abs(u) > 1e-12).astype(float)
        g = d.groupby("sales_week")[["_pnl", "_st", "_win", "_dec"]].sum()
        return np.array([g.loc[w].to_numpy(dtype=float) if w in g.index else np.zeros(4) for w in weeks])

    A = _agg(base_df)
    B = _agg(cand_df)
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(weeks), size=(2000, len(weeks)))
    SA, SB = A[idx].sum(axis=1), B[idx].sum(axis=1)
    dpnl = SB[:, 0] - SA[:, 0]
    droi = (SB[:, 0] / np.maximum(SB[:, 1], 1e-9) - SA[:, 0] / np.maximum(SA[:, 1], 1e-9)) * 100.0
    dwr = (SB[:, 2] / np.maximum(SB[:, 3], 1e-9) - SA[:, 2] / np.maximum(SA[:, 3], 1e-9)) * 100.0
    pt_p = B[:, 0].sum() - A[:, 0].sum()
    pt_r = (B[:, 0].sum() / max(B[:, 1].sum(), 1e-9) - A[:, 0].sum() / max(A[:, 1].sum(), 1e-9)) * 100.0
    pt_w = (B[:, 2].sum() / max(B[:, 3].sum(), 1e-9) - A[:, 2].sum() / max(A[:, 3].sum(), 1e-9)) * 100.0
    return (
        f"ΔPnL `{pt_p:+.2f}u` [{np.percentile(dpnl, 2.5):+.2f}, {np.percentile(dpnl, 97.5):+.2f}] | "
        f"ΔROI `{pt_r:+.2f}pp` [{np.percentile(droi, 2.5):+.2f}, {np.percentile(droi, 97.5):+.2f}] | "
        f"Δ去走胜率 `{pt_w:+.2f}pp` [{np.percentile(dwr, 2.5):+.2f}, {np.percentile(dwr, 97.5):+.2f}]"
    )


def _is_observed_series(df: pd.DataFrame) -> pd.Series:
    if "price_origin" in df.columns:
        return df["price_origin"].astype(str).eq("observed")
    return pd.to_numeric(df["is_star"], errors="coerce").fillna(1).eq(0)


def _generate_report(
    store: RawOOFStore,
    wids: list[str],
    elapsed_sec: float,
    is_smoke: bool,
    arm_order: list[str] | None = None,
) -> Path:
    ds_meta_t20 = pd.read_parquet(T20_DS_PATH, columns=["match_id", "team_played_min"], use_threads=False)
    ds_meta_cls = pd.read_parquet(CLOSING_DS_PATH, columns=["match_id", "team_played_min"], use_threads=False)

    all_arms = ["T20_on_T20", "T20_on_CLOSING", "CLOSING_on_CLOSING", "CLOSING_on_T20"]
    arm_order = arm_order or [a for a in all_arms if set(wids).issubset(set(store.list_windows(a)))]
    if not arm_order:
        raise RuntimeError("未找到完整覆盖目标窗口的实验臂，无法生成报告")
    arm_labels = {
        "T20_on_T20": "假T20训 -> 假T20测 (现役回测)",
        "T20_on_CLOSING": "假T20训 -> 终盘测 (现役实盘遭遇)",
        "CLOSING_on_CLOSING": "终盘训 -> 终盘测 (匹配线上真T20)",
        "CLOSING_on_T20": "终盘训 -> 假T20测 (跨分布稳健)",
    }
    oofs: dict[str, pd.DataFrame] = {}
    mains: dict[str, pd.DataFrame] = {}
    corners: dict[str, pd.DataFrame] = {}
    for arm in arm_order:
        meta = ds_meta_cls if arm.endswith("_CLOSING") else ds_meta_t20
        oof = _replay_arm(store, arm, wids, meta)
        oofs[arm] = oof
        mains[arm] = _select_main_picks(oof, thr=1.80)
        corners[arm] = _select_corner_solo(oof, mains[arm], thr=1.65)

    ref_arm = "CLOSING_on_CLOSING" if "CLOSING_on_CLOSING" in oofs else arm_order[0]
    dev_weeks = sorted(oofs[ref_arm].loc[
        oofs[ref_arm]["season"].isin(DEV_SEASONS), "sales_week"
    ].dropna().unique().tolist())
    n_dev_weeks = max(1, len(dev_weeks))

    lines: list[str] = []
    title_tag = "单窗冒烟" if is_smoke else f"{len(wids)} 窗双 seed (42+2024)"
    lines.append(f"# V3.3 临场盘口分布错配 {title_tag} 2×2 严格对照报告\n")
    lines.append(f"- 完工时间：{time.strftime('%Y-%m-%d %H:%M:%S')}，总耗时 `{elapsed_sec:.1f}s`。")
    lines.append(f"- 窗口覆盖：`{len(wids)}` 窗（`{wids[0]}` ～ `{wids[-1]}`），Dev 活跃周 `{n_dev_weeks}`。")
    lines.append("- 评测口径：主推 `>=1.80` + `hk>=0.76` + `R5+` + 剔除 `card_asian` + 每场 1 单（1u 固定）；独立角球 `>=1.65`。\n")

    # 表一：主推 Dev + 26/27 总表
    lines.append("## 一、主推 (>=1.80, 1u) Dev 3 季与 26/27 参考季 2×2 主表\n")
    lines.append("| 臂别 | Dev注数 | 周均 | 球/角/牌 | 不败率 | 去走胜率 | 纯unit | unit回撤 | 实水PnL | 实水回撤 | 实际ROI | 连黑单/日 | 26-27参考季 (单/胜率/PnL/ROI) |")
    lines.append("| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |")
    for arm in arm_order:
        m_dev = _calc_metrics(mains[arm].loc[mains[arm]["season"].isin(DEV_SEASONS)], n_dev_weeks)
        m_ref = _calc_metrics(mains[arm].loc[mains[arm]["season"].eq(REF_SEASON)], 1)
        ref_str = f"{m_ref['bets']}单 / {m_ref['win_dec']:.1f}% / {m_ref['pnl']:+.2f}u / {m_ref['roi']:+.1f}%"
        lines.append(
            f"| {arm_labels[arm]} | {m_dev['bets']} | {m_dev['wpw']:.2f} | {m_dev['mix']} | "
            f"{m_dev['unb']:.2f}% | {m_dev['win_dec']:.2f}% | {m_dev['u_sum']:+.1f} | {m_dev['u_dd']:.1f} | "
            f"{m_dev['pnl']:+.2f}u | {m_dev['pnl_dd']:.2f}u | {m_dev['roi']:+.2f}% | "
            f"{m_dev['b_streak']}/{m_dev['d_streak']} | {ref_str} |"
        )

    # 表二：分季拆解（每季单独一行，防止单季掩盖）
    lines.append("\n## 二、主推 (>=1.80) 分季明细\n")
    lines.append("| 臂别 | 2023-24 | 2024-25 | 2025-26 | 2026-27(参考) |")
    lines.append("| :--- | :--- | :--- | :--- | :--- |")
    for arm in arm_order:
        cells = []
        for s in ALL_SEASONS:
            ms = _calc_metrics(mains[arm].loc[mains[arm]["season"].eq(s)], 1)
            cells.append(f"{ms['bets']}单 / WR {ms['win_dec']:.1f}% / {ms['pnl']:+.2f}u ({ms['roi']:+.1f}%)")
        lines.append(f"| {arm_labels[arm]} | " + " | ".join(cells) + " |")

    # 表三：真实盘 vs 推算盘 拆解（全 4 季 + Dev 3 季）
    lines.append("\n## 三、真实盘 (observed) vs 推算盘 (model_derived) 拆解（主推 >=1.80）\n")
    lines.append("| 臂别 | 盘口来源 | Dev注数 | Dev去走胜率 | Dev实水PnL | Dev ROI | Dev回撤 | 26-27注数 | 26-27胜率 | 26-27 ROI |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in arm_order:
        df_m = mains[arm]
        obs_mask = _is_observed_series(df_m)
        for label, mask in (("真实盘 (observed)", obs_mask), ("推算盘 (derived)", ~obs_mask)):
            sub_dev = df_m.loc[mask & df_m["season"].isin(DEV_SEASONS)]
            sub_ref = df_m.loc[mask & df_m["season"].eq(REF_SEASON)]
            md = _calc_metrics(sub_dev, n_dev_weeks)
            mr = _calc_metrics(sub_ref, 1)
            lines.append(
                f"| {arm} | {label} | {md['bets']} | {md['win_dec']:.2f}% | {md['pnl']:+.2f}u | "
                f"{md['roi']:+.2f}% | {md['pnl_dd']:.2f}u | {mr['bets']} | {mr['win_dec']:.1f}% | {mr['roi']:+.1f}% |"
            )

    # 表四：牌盘 / 角球 / 高风险子集（含独立角球 >=1.65）
    lines.append("\n## 四、品类与风险子切片拆解（Dev 3 季，1u）\n")
    lines.append("| 臂别 | 牌盘主推 | 角球主推 | 独立角球(>=1.65) | card_line买小(line>=6.0) | corner_line买大 |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
    for arm in arm_order:
        dm = mains[arm].loc[mains[arm]["season"].isin(DEV_SEASONS)]
        dc = corners[arm].loc[corners[arm]["season"].isin(DEV_SEASONS)]
        s_card = _calc_metrics(dm.loc[dm["mcat"].astype(str).eq("card")], 1)
        s_cor = _calc_metrics(dm.loc[dm["mcat"].astype(str).eq("corner")], 1)
        s_solo = _calc_metrics(dc, 1)
        s_cl6 = _calc_metrics(dm.loc[
            dm["market_key"].astype(str).eq("card_line")
            & dm["side_tag"].astype(str).eq("under")
            & (pd.to_numeric(dm["line"], errors="coerce") >= 6.0)
        ], 1)
        s_cor_ov = _calc_metrics(dm.loc[
            dm["market_key"].astype(str).eq("corner_line")
            & dm["side_tag"].astype(str).eq("over")
        ], 1)
        fmt = lambda x: f"{x['bets']}单 / WR {x['win_dec']:.1f}% / {x['roi']:+.1f}%"
        lines.append(
            f"| {arm} | {fmt(s_card)} | {fmt(s_cor)} | {fmt(s_solo)} | {fmt(s_cl6)} | {fmt(s_cor_ov)} |"
        )

    # 表五：配对周块 Bootstrap（只在 Dev 有多周且对比双臂齐全时计算）
    lines.append("\n## 五、配对销售周块 Bootstrap 检验（Dev 95% CI）\n")
    if len(dev_weeks) >= 5 and {"T20_on_CLOSING", "CLOSING_on_CLOSING"}.issubset(mains):
        lines.append(
            f"- **全部主推 (`CLOSING_on_CLOSING` vs `T20_on_CLOSING`)**："
            f"{_paired_week_boot(mains['T20_on_CLOSING'], mains['CLOSING_on_CLOSING'], dev_weeks)}"
        )
        obs_base = mains["T20_on_CLOSING"].loc[_is_observed_series(mains["T20_on_CLOSING"])]
        obs_cand = mains["CLOSING_on_CLOSING"].loc[_is_observed_series(mains["CLOSING_on_CLOSING"])]
        lines.append(
            f"- **仅真实盘主推 (`CLOSING_on_CLOSING` vs `T20_on_CLOSING`)**："
            f"{_paired_week_boot(obs_base, obs_cand, dev_weeks)}"
        )
    elif len(dev_weeks) >= 5 and {"CLOSING_on_T20", "CLOSING_on_CLOSING"}.issubset(mains):
        lines.append(
            f"- **终盘模型跨盘口稳健性 (`CLOSING_on_CLOSING` vs `CLOSING_on_T20`)**："
            f"{_paired_week_boot(mains['CLOSING_on_T20'], mains['CLOSING_on_CLOSING'], dev_weeks)}"
        )
    else:
        lines.append("- 当前模式未同时具备对比双臂或活跃周不足 5 周，跳过周块 Bootstrap。")

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return REPORT_PATH


def main() -> int:
    parser = argparse.ArgumentParser(description="V3.3 盘口分布错配 36 窗双 seed 2x2 对照实验")
    parser.add_argument("--smoke", action="store_true", help="单窗冒烟（仅跑 1 窗验证全链路与产出格式）")
    parser.add_argument("--workers", type=int, default=4, help="多进程并发数（默认 4，内存友好防卡顿）")
    parser.add_argument("--inner-threads", type=int, default=2, help="单进程树模型内部线程数（默认 2，总线程 4x2=8）")
    parser.add_argument("--train-only", choices=("all", "closing", "t20"), default="all", help="仅运行指定训练源（默认 all）")
    parser.add_argument("--report-only", action="store_true", help="跳过训练，直接基于已落盘 raw_oof 重建报告")
    args = parser.parse_args()

    _set_below_normal_priority()
    t0 = time.perf_counter()
    l0_store = RawOOFStore(L0_RAW_DIR)
    out_store = RawOOFStore(RAW_DIR)
    all_wids = l0_store.list_windows(L0_MODEL_NAME)
    target_wids = [all_wids[-2]] if args.smoke else all_wids  # 冒烟取倒数第 2 窗（样本量足且含完整盘口）
    train_sources = ("closing", "t20") if args.train_only == "all" else (args.train_only,)

    if not args.report_only:
        done_by_arm = {arm: set(out_store.list_windows(arm)) for arm in ARM_NAMES.values()}
        pending: list[tuple[str, str]] = []
        # 按 train_src 分组顺跑（先全跑 closing 再全跑 t20），确保每个子进程最多切换 1 次底表、零反复换页
        for train_src in train_sources:
            a1 = ARM_NAMES[(train_src, "t20")]
            a2 = ARM_NAMES[(train_src, "closing")]
            for wid in reversed(target_wids):
                if wid not in done_by_arm[a1] or wid not in done_by_arm[a2]:
                    pending.append((train_src, wid))

        total_tasks = len(target_wids) * len(train_sources)
        already_done = total_tasks - len(pending)
        n_workers = 1 if args.smoke else max(1, min(int(args.workers), len(pending) or 1, os.cpu_count() or 4))
        inner_th = max(1, int(args.inner_threads))
        print(
            f"[EXP-V33-ODDS-SHIFT] 启动 {'单窗冒烟' if args.smoke else '36窗全量双seed'} | "
            f"总任务={total_tasks} (已缓存={already_done}, 待跑={len(pending)}) | workers={n_workers} inner_threads={inner_th}",
            flush=True,
        )
        if pending:
            t_run = time.perf_counter()
            done_now = 0
            if n_workers == 1:
                _worker_init(inner_th)
                for task in pending:
                    train_src, wid, n_tr, n_t20, n_cls, dt = _worker_run_one(task)
                    done_now += 1
                    wall = time.perf_counter() - t_run
                    eta = (wall / done_now) * (len(pending) - done_now)
                    print(
                        f"[{already_done + done_now}/{total_tasks}] train={train_src:<7s} {wid} 完成 | "
                        f"tr={n_tr} va_t20={n_t20} va_cls={n_cls} | 本步 {dt:.1f}s | 累计 {wall:.1f}s | 预计剩余 {eta:.0f}s",
                        flush=True,
                    )
            else:
                with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init, initargs=(inner_th,)) as pool:
                    futs = []
                    for idx, task in enumerate(pending):
                        if 0 < idx < n_workers:
                            time.sleep(1.0)  # 错峰启动，避免并发读盘尖峰
                        futs.append(pool.submit(_worker_run_one, task))
                    for fut in as_completed(futs):
                        train_src, wid, n_tr, n_t20, n_cls, dt = fut.result()
                        done_now += 1
                        wall = time.perf_counter() - t_run
                        eta = (wall / done_now) * (len(pending) - done_now)
                        print(
                            f"[{already_done + done_now}/{total_tasks}] train={train_src:<7s} {wid} 完成 | "
                            f"tr={n_tr} va_t20={n_t20} va_cls={n_cls} | 本步 {dt:.1f}s | 累计 {wall:.1f}s | 预计剩余 {eta:.0f}s",
                            flush=True,
                        )

    rep_path = _generate_report(out_store, target_wids, time.perf_counter() - t0, is_smoke=args.smoke)
    print(f"[EXP-V33-ODDS-SHIFT] 报告已生成: {rep_path} (总耗时 {time.perf_counter() - t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
