"""第二步受控 36 窗对照实验（多进程 + 原生树后端加速版）：L0 vs C0 vs C1。

严格遵守：
1. 零改动现役生产特征/权重，全程只读；
2. 复用 V32_clean_base 精确 36 窗切分与 train_cutoff_utc，严格按 ready_at <= cutoff 因果训练；
3. C0 聚焦实锤生效的 P0-01（非进球 luck_overperf 置 0，176,646 行）；
4. C1 = C0 + 每折训练前缀冻结 CanonicalPrefixCenterer（向量化查表，零泄露）；
5. 多进程并行跑窗 + tree_backend='native' + native_bin_cache=True + RawOOFStore 断点续跑；
6. 自动串联新版 H1(score_raw_odd + F2) 概率头，输出四表完整验收报告 C0_C1_validation.md。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
from dataclasses import replace
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

from model.configs import get_spec
from model.core.canonical_center import CanonicalPrefixCenterer
from model.core.pools import filter_pool
from model.core.raw_oof_store import (
    RawOOFStore,
    combine_spec_component_scores,
    combine_view_family_duals,
    compute_ref_scales_from_duals,
)
from model.core.settlement_probability_head import is_vip_signal
from model.core.v2_engine import fit_v2_spec_bundle, predict_v2_spec_bundle_with_raw
from model.features.v32_new_features import KEY
from model.pipelines.paths import DATASETS_DIR
from model.pipelines.train import _DEFAULT_LIVE_F2_SIDECAR, _attach_live_f2

ACTIVE_JSON = ROOT / "model/registry/deployments/active.json"
LIVE_DS = DATASETS_DIR / "big5_v32_live_t20_train_clean.parquet"
L0_RAW = ROOT / "research/experiments/EXP-V33-F2-F5-L3-PK/V32_clean_base/raw_oof"
EARLY_RAW = ROOT / "research/experiments/EXP-V32-W1-BASELINE/raw_oof"
EARLY_OOF = ROOT / "research/experiments/EXP-V32-W1-BASELINE/pipeline/B0/oof.parquet"
EARLY_DS = DATASETS_DIR / "big5_v32_early1900_dataset.parquet"

OUT_DIR = Path(__file__).resolve().parent
EXP_RAW_DIR = OUT_DIR / "raw_oof"
SPEC_NAME = "big5.closing_proxy_live.multi.v32_clean-v3.2.0"
EARLY_SPEC_NAME = "big5.closing_proxy_early.multi.v32_clean-v3.2.0"
EQUAL_6FAM = {"lin_reg": 1.0, "cls_bt": 1.0, "krr_nys": 1.0, "lgb_reg": 1.0, "xgb_reg": 1.0, "lgb_cls": 1.0}
STOCHASTIC_4FAM = {"krr_nys": 0.25, "lgb_reg": 0.25, "xgb_reg": 0.25, "lgb_cls": 0.25}
DETERMINISTIC_2FAM = ("lin_reg", "cls_bt")
DEV_SEASONS = ("2023-24", "2024-25", "2025-26")
REF_SEASON = "2026-27"
CORNER_SOLO_MARKETS = frozenset({"corner_line", "away_corner_ft", "away_corner_h1"})

# 子进程全局只读状态（避免每窗重复加载 31 万行 Parquet）
_W_DF_C0: pd.DataFrame | None = None
_W_KO_NS: np.ndarray | None = None
_W_READY_NS: np.ndarray | None = None
_W_LABEL_OK: np.ndarray | None = None
_W_SPEC: Any = None
_W_INNER_THREADS: int = 2
_W_SINGLE_SEED: bool = False
_W_TRACK_NAME: str = "live"
_W_BASE_RAW_DIR: Path = L0_RAW
_W_BASE_MODEL_NAME: str = "V32_clean_base_live"
# 双轨补跑 seed=2024 专用单轨按需缓存（每进程最多常驻 1 份轨数据，切轨时先释放旧轨，防内存堆积）
_W_TRACK_ACTIVE: str | None = None
_W_TRACK_CTX: dict[str, Any] | None = None


def _match_valid_rows(df: pd.DataFrame, ref_valid: pd.DataFrame) -> pd.DataFrame:
    """按验证窗 match_id 先把全表缩到 ~6 千行，再构造局部键字典精确保序对齐，避免预建 31 万条全表字符串字典。"""
    ref_mids = pd.to_numeric(ref_valid["match_id"], errors="coerce").dropna().astype(np.int64).unique()
    sub = df.loc[df["match_id"].isin(ref_mids)]
    sub_pos = sub.index.to_numpy()
    local_k2p = {k: int(p) for k, p in zip(_row_keys_series(sub).to_numpy(), sub_pos)}
    va_keys = _row_keys_series(ref_valid).to_numpy()
    va_pos = [local_k2p[k] for k in va_keys if k in local_k2p]
    return df.iloc[va_pos].reset_index(drop=True)


def _submit_staggered(pool: ProcessPoolExecutor, fn, tasks: list[Any], n_workers: int, stagger_sec: float = 1.0) -> list[Any]:
    """前 n_workers 个任务按固定间隔错峰提交，配合子进程首次任务懒加载，把磁盘与内存尖峰砍成 1/N。"""
    futs = []
    for idx, task in enumerate(tasks):
        if 0 < idx < n_workers and stagger_sec > 0:
            time.sleep(stagger_sec)
        futs.append(pool.submit(fn, task))
    return futs


def _ensure_worker_track_s2024(trk: str) -> dict[str, Any]:
    """按需加载指定轨的只读特征表与 4 随机家族 seed=2024 配方；切轨前先释放旧轨内存。"""
    global _W_TRACK_ACTIVE, _W_TRACK_CTX
    if _W_TRACK_ACTIVE == trk and _W_TRACK_CTX is not None:
        return _W_TRACK_CTX
    _W_TRACK_CTX = None
    _W_TRACK_ACTIVE = None
    if trk == "live":
        sname, ds_path, base_dir, base_mname = SPEC_NAME, LIVE_DS, L0_RAW, "V32_clean_base_live"
    else:
        sname, ds_path, base_dir, base_mname = EARLY_SPEC_NAME, EARLY_DS, EARLY_RAW, "B0_early"
    base_spec = get_spec(sname)
    spec_2024 = replace(base_spec, seeds=(2024,), family_weights=dict(STOCHASTIC_4FAM))
    df = pd.read_parquet(ds_path, use_threads=False)
    df["match_id"] = pd.to_numeric(df["match_id"], errors="raise").astype(np.int64)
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
    ).to_numpy()
    _W_TRACK_CTX = {
        "df": df,
        "ko_ns": ko.astype("int64").to_numpy(),
        "ready_ns": ready.astype("int64").to_numpy(),
        "label_ok": label_ok,
        "spec": spec_2024,
        "base_dir": base_dir,
        "base_mname": base_mname,
    }
    _W_TRACK_ACTIVE = trk
    return _W_TRACK_CTX


def _row_keys_series(frame: pd.DataFrame) -> pd.Series:
    return (
        frame["match_id"].astype(str) + "|" + frame["pair_id"].astype(str) + "|"
        + frame["market_key"].astype(str) + "|" + frame["side_tag"].astype(str) + "|"
        + pd.to_numeric(frame["line"], errors="coerce").round(4).astype(str)
    )


def _worker_init(inner_threads: int, single_seed: bool = False, track: str = "live") -> None:
    """只记录配置参数，推迟到首个任务执行时懒加载 Parquet，确保与主进程 1 秒错峰提交完全配合。"""
    global _W_DF_C0, _W_KO_NS, _W_READY_NS, _W_LABEL_OK, _W_SPEC, _W_INNER_THREADS, _W_SINGLE_SEED, _W_TRACK_NAME
    _W_INNER_THREADS = int(inner_threads)
    _W_SINGLE_SEED = bool(single_seed)
    _W_TRACK_NAME = str(track)
    _W_DF_C0 = None
    _W_KO_NS = None
    _W_READY_NS = None
    _W_LABEL_OK = None
    _W_SPEC = None


def _ensure_worker_loaded() -> None:
    """首次执行任务时按需加载当前轨 Parquet，避免所有子进程在初始化毫秒同时抢盘与涨内存。"""
    global _W_DF_C0, _W_KO_NS, _W_READY_NS, _W_LABEL_OK, _W_SPEC, _W_BASE_RAW_DIR, _W_BASE_MODEL_NAME
    if _W_DF_C0 is not None:
        return
    if _W_TRACK_NAME == "early":
        spec_name, ds_path = EARLY_SPEC_NAME, EARLY_DS
        _W_BASE_RAW_DIR, _W_BASE_MODEL_NAME = EARLY_RAW, "B0_early"
    else:
        spec_name, ds_path = SPEC_NAME, LIVE_DS
        _W_BASE_RAW_DIR, _W_BASE_MODEL_NAME = L0_RAW, "V32_clean_base_live"
    base_spec = get_spec(spec_name)
    _W_SPEC = replace(base_spec, seeds=(42,)) if _W_SINGLE_SEED else base_spec
    df = pd.read_parquet(ds_path, use_threads=False)
    df["match_id"] = pd.to_numeric(df["match_id"], errors="raise").astype(np.int64)
    # C0 核心正确性修正（P0-01）：非进球盘 luck_overperf 严格置 0.0
    if "luck_overperf" in df.columns:
        df.loc[df["mcat"].astype(str).ne("goal"), "luck_overperf"] = 0.0
    ko = pd.to_datetime(df["kickoff_utc"], format="mixed", utc=True)
    ready = ko + pd.Timedelta(minutes=150)
    if "label_available_at" in df.columns:
        la = pd.to_datetime(df["label_available_at"], format="mixed", utc=True, errors="coerce")
        ready = pd.Series(np.where(la.notna() & (la > ready), la, ready), index=df.index)
        ready = pd.to_datetime(ready, utc=True)
    _W_DF_C0 = df
    _W_KO_NS = ko.astype("int64").to_numpy()
    _W_READY_NS = ready.astype("int64").to_numpy()
    _W_LABEL_OK = (
        pd.to_numeric(df["unit"], errors="coerce").notna()
        & pd.to_numeric(df["y_win"], errors="coerce").notna()
        & pd.to_numeric(df["y_unb"], errors="coerce").notna()
        & pd.to_numeric(df["y_push"], errors="coerce").notna()
    ).to_numpy()


def _worker_run_one(task: tuple[str, str, bool]) -> tuple[str, str, int, int, float]:
    """在独立进程中完成单个 (variant, window_id) 训练与原子落盘。"""
    model_name, wid, use_centerer = task
    tw = time.perf_counter()
    _ensure_worker_loaded()
    l0_store = RawOOFStore(_W_BASE_RAW_DIR)
    out_store = RawOOFStore(EXP_RAW_DIR)
    l0_win = l0_store.load_window_raw(_W_BASE_MODEL_NAME, wid)
    l0_meta = l0_win["metadata"]
    l0_valid = l0_win["valid_raw"]
    cutoff_ts = pd.Timestamp(l0_meta["train_cutoff_utc"])
    if cutoff_ts.tzinfo is None:
        cutoff_ts = cutoff_ts.tz_localize("UTC")
    cutoff_ns = int(cutoff_ts.value)

    va_df = _match_valid_rows(_W_DF_C0, l0_valid)
    tr_mask = _W_LABEL_OK & (_W_KO_NS < cutoff_ns) & (_W_READY_NS <= cutoff_ns)
    tr_df = _W_DF_C0.loc[tr_mask].reset_index(drop=True)

    if use_centerer:
        centerer = CanonicalPrefixCenterer().fit(tr_df)
        tr_fit = centerer.transform(tr_df)
        va_fit = centerer.transform(va_df)
    else:
        tr_fit = tr_df
        va_fit = va_df

    # 单 seed 模式下无需跨 seed 保留 tree_data 缓存，关闭 native_bin_cache 省下 65% 内存以支持更高进程并发。
    use_bin_cache = len(_W_SPEC.seeds) > 1
    fitted = fit_v2_spec_bundle(
        tr_fit, _W_SPEC, fit_ref_scales=True,
        n_jobs=_W_INNER_THREADS, group_workers=1,
        tree_backend="native", matrix_cache=True, native_bin_cache=use_bin_cache,
        return_cal_artifacts=True,
    )
    _, valid_raw_components = predict_v2_spec_bundle_with_raw(fitted, va_fit, return_bundle=False)
    cal_artifacts = fitted.get("_cal_artifacts") or []
    cal_meta_df = cal_artifacts[0]["df"]
    cal_raw_components = [art["raw_duals"] for art in cal_artifacts]

    comp_meta = [
        {
            "name": comp["name"], "weight": float(comp["weight"]),
            "views": list(_W_SPEC.views), "family_weights": dict(EQUAL_6FAM),
            "zpen_gamma": float(_W_SPEC.zpen_gamma), "mkt_zcal": False,
        }
        for comp in fitted["components"]
    ]
    cal_rounds = list((fitted["components"][0]["bundle"].get("ref_scales") or {}).get("cal_rounds") or [])
    out_store.save_window_raw(
        model_name, wid, va_df, valid_raw_components, cal_meta_df, cal_raw_components,
        {
            "views": list(_W_SPEC.views),
            "cal_rounds": cal_rounds,
            "data_snapshot_sha": f"{model_name}_v1",
            "protocol_sha": l0_meta["protocol_sha"],
            "train_cutoff_utc": l0_meta["train_cutoff_utc"],
            "fit_count": int(len(tr_fit)),
            "components": comp_meta,
        },
    )
    return model_name, wid, int(len(tr_fit)), int(len(va_fit)), round(time.perf_counter() - tw, 1)


def _worker_init_s2024(inner_threads: int) -> None:
    """初始化 seed=2024 工作进程线程数（数据按需单轨加载，降低常驻内存）。"""
    global _W_INNER_THREADS, _W_TRACK_ACTIVE, _W_TRACK_CTX
    _W_INNER_THREADS = int(inner_threads)
    _W_TRACK_ACTIVE = None
    _W_TRACK_CTX = None


def _worker_run_one_s2024(task: tuple[str, str, str]) -> tuple[str, str, int, int, float]:
    """仅训练 4 个随机家族的 seed=2024，并 0 秒拼回 seed=42 的确定性 lin_reg/cls_bt 列。"""
    trk, model_name, wid = task
    tw = time.perf_counter()
    ctx = _ensure_worker_track_s2024(trk)
    base_store = RawOOFStore(ctx["base_dir"])
    out_store = RawOOFStore(EXP_RAW_DIR)
    l0_win = base_store.load_window_raw(ctx["base_mname"], wid)
    l0_meta = l0_win["metadata"]
    l0_valid = l0_win["valid_raw"]
    cutoff_ts = pd.Timestamp(l0_meta["train_cutoff_utc"])
    if cutoff_ts.tzinfo is None:
        cutoff_ts = cutoff_ts.tz_localize("UTC")
    cutoff_ns = int(cutoff_ts.value)

    va_df = _match_valid_rows(ctx["df"], l0_valid)
    tr_mask = ctx["label_ok"] & (ctx["ko_ns"] < cutoff_ns) & (ctx["ready_ns"] <= cutoff_ns)
    tr_df = ctx["df"].loc[tr_mask].reset_index(drop=True)

    centerer = CanonicalPrefixCenterer().fit(tr_df)
    tr_fit = centerer.transform(tr_df)
    va_fit = centerer.transform(va_df)

    spec_2024 = ctx["spec"]
    fitted = fit_v2_spec_bundle(
        tr_fit, spec_2024, fit_ref_scales=True,
        n_jobs=_W_INNER_THREADS, group_workers=1,
        tree_backend="native", matrix_cache=True, native_bin_cache=False,
        return_cal_artifacts=True,
    )
    _, valid_raw_components = predict_v2_spec_bundle_with_raw(fitted, va_fit, return_bundle=False)
    cal_artifacts = fitted.get("_cal_artifacts") or []
    cal_meta_df = cal_artifacts[0]["df"]
    cal_raw_components = [art["raw_duals"] for art in cal_artifacts]

    # 从已落盘的 seed=42 窗口直接拼回严格确定性的 lin_reg 与 cls_bt 列（零精度损失）
    s42_mname = "C1_live_s42" if trk == "live" else "C1_early_s42"
    if wid in set(out_store.list_windows(s42_mname)):
        s42_win = out_store.load_window_raw(s42_mname, wid)
    else:
        s42_win = out_store.load_window_raw("C1_live", wid)
    s42_va, s42_cal = s42_win["valid_raw"], s42_win["cal_tail_raw"]
    if len(s42_va) != len(va_df) or len(s42_cal) != len(cal_meta_df):
        raise RuntimeError(f"确定性家族复用行长不一致: {trk} {wid} va={len(s42_va)}/{len(va_df)} cal={len(s42_cal)}/{len(cal_meta_df)}")
    for v in spec_2024.views:
        for dfam in DETERMINISTIC_2FAM:
            col = f"comp__0__{v}__{dfam}"
            valid_raw_components[0][(v, dfam)] = s42_va[col].to_numpy(dtype=float)
            cal_raw_components[0][(v, dfam)] = s42_cal[col].to_numpy(dtype=float)

    comp_meta = [
        {
            "name": comp["name"], "weight": float(comp["weight"]),
            "views": list(spec_2024.views), "family_weights": dict(EQUAL_6FAM),
            "zpen_gamma": float(spec_2024.zpen_gamma), "mkt_zcal": False,
        }
        for comp in fitted["components"]
    ]
    cal_rounds = list((fitted["components"][0]["bundle"].get("ref_scales") or {}).get("cal_rounds") or [])
    out_store.save_window_raw(
        model_name, wid, va_df, valid_raw_components, cal_meta_df, cal_raw_components,
        {
            "views": list(spec_2024.views),
            "cal_rounds": cal_rounds,
            "data_snapshot_sha": f"{model_name}_v1",
            "protocol_sha": l0_meta["protocol_sha"],
            "train_cutoff_utc": l0_meta["train_cutoff_utc"],
            "fit_count": int(len(tr_fit)),
            "components": comp_meta,
        },
    )
    return model_name, wid, int(len(tr_fit)), int(len(va_fit)), round(time.perf_counter() - tw, 1)


def _replay_2seed_merged(
    store: RawOOFStore,
    mname_s42: str,
    mname_s2024: str,
    ds_meta: pd.DataFrame,
    *,
    fallback_full_mname: str | None = None,
    window_ids: list[str],
) -> pd.DataFrame:
    """将独立落盘的 seed=42 与 seed=2024 按 0.5+0.5 等权合成（与双 seed 同包严格等价）。"""
    parts = []
    fams = list(EQUAL_6FAM.keys())
    avail_42 = set(store.list_windows(mname_s42))
    avail_24 = set(store.list_windows(mname_s2024))
    avail_fb = set(store.list_windows(fallback_full_mname)) if fallback_full_mname else set()
    for wid in window_ids:
        if wid in avail_42:
            w42, ci42 = store.load_window_raw(mname_s42, wid), 0
        elif fallback_full_mname and wid in avail_fb:
            w42, ci42 = store.load_window_raw(fallback_full_mname, wid), 0
        else:
            raise FileNotFoundError(f"缺少 seed=42 窗口: {mname_s42}/{wid}")
        if wid in avail_24:
            w24, ci24 = store.load_window_raw(mname_s2024, wid), 0
        elif fallback_full_mname and wid in avail_fb:
            w24, ci24 = store.load_window_raw(fallback_full_mname, wid), 1
        else:
            raise FileNotFoundError(f"缺少 seed=2024 窗口: {mname_s2024}/{wid}")

        policy_parts, raw_parts = [], []
        for win, ci in ((w42, ci42), (w24, ci24)):
            meta, valid, cal = win["metadata"], win["valid_raw"], win["cal_tail_raw"]
            views = list(meta["views"])
            prefix = f"comp__{ci}__"
            cal_duals = {(v, f): cal[f"{prefix}{v}__{f}"].to_numpy(dtype=float) for v in views for f in fams}
            va_duals = {(v, f): valid[f"{prefix}{v}__{f}"].to_numpy(dtype=float) for v in views for f in fams}
            scales = compute_ref_scales_from_duals(cal, cal_duals, views, EQUAL_6FAM, cal_rounds=meta.get("cal_rounds"))
            bundle = combine_view_family_duals(valid, va_duals, views, EQUAL_6FAM, scales, zpen_gamma=0.30, mkt_zcal=False, return_bundle=True)
            policy_parts.append((0.5, bundle["score_policy"]))
            raw_parts.append((0.5, bundle["score_raw_odd"]))
        valid0 = w42["valid_raw"]
        out = valid0.loc[:, [c for c in valid0.columns if not c.startswith("comp__")]].copy()
        out["match_id"] = pd.to_numeric(out["match_id"], errors="raise").astype(np.int64)
        out["score"] = combine_spec_component_scores(policy_parts)
        out["score_raw_odd"] = combine_spec_component_scores(raw_parts)
        out["window_id"] = str(wid)
        parts.append(out)
    rep = pd.concat(parts, ignore_index=True).drop_duplicates(list(KEY))
    add_cols = [c for c in ("team_played_min", "league", "is_half", "label_available_at") if c in ds_meta.columns and c not in rep.columns]
    if add_cols:
        rep = rep.merge(ds_meta[[*KEY, *add_cols]].drop_duplicates(list(KEY)), on=list(KEY), how="left", validate="one_to_one")
    rep["round_no"] = pd.to_numeric(rep["team_played_min"], errors="coerce") + 1
    ko = pd.to_datetime(rep["kickoff_utc"], format="mixed", utc=True)
    rep["decision_as_of_utc"] = ko - pd.Timedelta(minutes=20)
    ready = ko + pd.Timedelta(minutes=150)
    if "label_available_at" in rep.columns:
        la = pd.to_datetime(rep["label_available_at"], format="mixed", utc=True, errors="coerce")
        ready = pd.Series(np.where(la.notna() & (la > ready), la, ready), index=rep.index)
        ready = pd.to_datetime(ready, utc=True)
    rep["ready_at"] = ready
    return rep.reset_index(drop=True)


def _load_prob_lab():
    prob_path = ROOT / "research/experiments/EXP-V33-PROB-HEAD/run_v33_prob_lab.py"
    spec = importlib.util.spec_from_file_location("c0_c1_prob_lab", prob_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _replay_store_with_raw_odd(
    store: RawOOFStore,
    model_name: str,
    ds_meta: pd.DataFrame,
    *,
    first_component_only: bool = False,
    fallback_store: tuple[RawOOFStore, str] | None = None,
    window_ids: list[str] | None = None,
) -> pd.DataFrame:
    parts = []
    fams = list(EQUAL_6FAM.keys())
    wids = window_ids if window_ids is not None else store.list_windows(model_name)
    avail_main = set(store.list_windows(model_name))
    for wid in wids:
        if wid in avail_main:
            win = store.load_window_raw(model_name, wid)
        elif fallback_store is not None:
            win = fallback_store[0].load_window_raw(fallback_store[1], wid)
        else:
            continue
        meta, valid, cal = win["metadata"], win["valid_raw"], win["cal_tail_raw"]
        views = list(meta["views"])
        policy_parts, raw_parts = [], []
        comps = meta["components"][:1] if first_component_only else meta["components"]
        for ci, comp in enumerate(comps):
            w = 1.0 if first_component_only else float(comp["weight"])
            prefix = f"comp__{ci}__"
            cal_duals = {(v, f): cal[f"{prefix}{v}__{f}"].to_numpy(dtype=float) for v in views for f in fams}
            va_duals = {(v, f): valid[f"{prefix}{v}__{f}"].to_numpy(dtype=float) for v in views for f in fams}
            scales = compute_ref_scales_from_duals(cal, cal_duals, views, EQUAL_6FAM, cal_rounds=meta.get("cal_rounds"))
            bundle = combine_view_family_duals(valid, va_duals, views, EQUAL_6FAM, scales, zpen_gamma=0.30, mkt_zcal=False, return_bundle=True)
            policy_parts.append((w, bundle["score_policy"]))
            raw_parts.append((w, bundle["score_raw_odd"]))
        out = valid.loc[:, [c for c in valid.columns if not c.startswith("comp__")]].copy()
        out["match_id"] = pd.to_numeric(out["match_id"], errors="raise").astype(np.int64)
        out["score"] = combine_spec_component_scores(policy_parts)
        out["score_raw_odd"] = combine_spec_component_scores(raw_parts)
        out["window_id"] = str(wid)
        parts.append(out)
    rep = pd.concat(parts, ignore_index=True).drop_duplicates(list(KEY))
    add_cols = [c for c in ("team_played_min", "league", "is_half", "target_team", "label_available_at") if c in ds_meta.columns and c not in rep.columns]
    if add_cols:
        rep = rep.merge(ds_meta[[*KEY, *add_cols]].drop_duplicates(list(KEY)), on=list(KEY), how="left", validate="one_to_one")
    rep["round_no"] = pd.to_numeric(rep["team_played_min"], errors="coerce") + 1
    ko = pd.to_datetime(rep["kickoff_utc"], format="mixed", utc=True)
    rep["decision_as_of_utc"] = ko - pd.Timedelta(minutes=20)
    ready = ko + pd.Timedelta(minutes=150)
    if "label_available_at" in rep.columns:
        la = pd.to_datetime(rep["label_available_at"], format="mixed", utc=True, errors="coerce")
        ready = pd.Series(np.where(la.notna() & (la > ready), la, ready), index=rep.index)
        ready = pd.to_datetime(ready, utc=True)
    rep["ready_at"] = ready
    return rep.reset_index(drop=True)


def _add_sday_week(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    ko_bjt = pd.to_datetime(d["kickoff_utc"], format="mixed", utc=True).dt.tz_convert("Asia/Shanghai")
    sday = (ko_bjt - pd.Timedelta(hours=12)).dt.normalize()
    d["sales_day"] = sday.dt.strftime("%Y-%m-%d")
    iso = sday.dt.isocalendar()
    d["sales_week"] = iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)
    return d


def _metrics_full(df: pd.DataFrame, n_weeks: int, stake_col: str | None = None) -> dict[str, Any]:
    if df.empty:
        return dict(bets=0, wpw=0.0, mix="-", unb=0.0, win_dec=0.0, u_sum=0.0, u_dd=0.0,
                    pnl=0.0, pnl_dd=0.0, roi=0.0, b_streak=0, d_streak=0)
    d = df.sort_values("kickoff_utc", kind="mergesort")
    u = pd.to_numeric(d["unit"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    hk = pd.to_numeric(d["hk_odds"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    st = pd.to_numeric(d[stake_col], errors="coerce").fillna(1.0).to_numpy(dtype=float) if stake_col else np.ones(len(d))
    pnl = np.where(u > 0.0, u * hk, u) * st
    u_st = u * st
    unb = float((u >= -1e-12).mean() * 100.0)
    dec = np.abs(u) > 1e-12
    win_dec = float((u[dec] > 0.0).mean() * 100.0) if dec.any() else 0.0
    vc = d["mcat"].astype(str).value_counts()
    n = len(d)
    mix = f"{vc.get('goal',0)/n*100:.1f}%/{vc.get('corner',0)/n*100:.1f}%/{vc.get('card',0)/n*100:.1f}%"
    cur_s = max_s = 0
    for val in u:
        if val < -1e-12:
            cur_s += 1; max_s = max(max_s, cur_s)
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
            cur_d += 1; max_d = max(max_d, cur_d)
        elif dv > 1e-12:
            cur_d = 0
    return dict(
        bets=n, wpw=round(n / max(1, n_weeks), 2), mix=mix,
        unb=round(unb, 2), win_dec=round(win_dec, 2),
        u_sum=round(float(u_st.sum()), 1), u_dd=round(u_dd, 1),
        pnl=round(float(pnl.sum()), 2), pnl_dd=round(p_dd, 2),
        roi=round(float(pnl.sum() / st.sum() * 100.0), 2),
        b_streak=max_s, d_streak=max_d,
    )


def _paired_week_boot(base_df: pd.DataFrame, cand_df: pd.DataFrame, weeks: list[str], stake_col: str | None) -> str:
    def _agg(df: pd.DataFrame):
        d = df.loc[df["season"].isin(DEV_SEASONS)].copy()
        if d.empty:
            return {w: np.zeros(4) for w in weeks}
        u = d["unit"].astype(float).to_numpy()
        hk = d["hk_odds"].astype(float).to_numpy()
        st = d[stake_col].astype(float).to_numpy() if stake_col else np.ones(len(d))
        d["_pnl"] = np.where(u > 0.0, u * hk, u) * st
        d["_st"] = st
        d["_unb"] = (u >= -1e-12).astype(float)
        d["_n"] = 1.0
        g = d.groupby("sales_week")[["_pnl", "_st", "_unb", "_n"]].sum()
        return {w: g.loc[w].to_numpy(dtype=float) if w in g.index else np.zeros(4) for w in weeks}
    A = np.array([_agg(base_df)[w] for w in weeks])
    B = np.array([_agg(cand_df)[w] for w in weeks])
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(weeks), size=(2000, len(weeks)))
    SA, SB = A[idx].sum(axis=1), B[idx].sum(axis=1)
    dpnl = SB[:, 0] - SA[:, 0]
    droi = (SB[:, 0] / np.maximum(SB[:, 1], 1e-9) - SA[:, 0] / np.maximum(SA[:, 1], 1e-9)) * 100.0
    dunb = (SB[:, 2] / np.maximum(SB[:, 3], 1e-9) - SA[:, 2] / np.maximum(SA[:, 3], 1e-9)) * 100.0
    pt_p = B[:, 0].sum() - A[:, 0].sum()
    pt_r = (B[:, 0].sum() / max(B[:, 1].sum(), 1e-9) - A[:, 0].sum() / max(A[:, 1].sum(), 1e-9)) * 100.0
    pt_u = (B[:, 2].sum() / max(B[:, 3].sum(), 1e-9) - A[:, 2].sum() / max(A[:, 3].sum(), 1e-9)) * 100.0
    return (
        f"ΔPnL `{pt_p:+.2f}u` [{np.percentile(dpnl, 2.5):+.2f}, {np.percentile(dpnl, 97.5):+.2f}] | "
        f"ΔROI `{pt_r:+.2f}pp` [{np.percentile(droi, 2.5):+.2f}, {np.percentile(droi, 97.5):+.2f}] | "
        f"Δ不败 `{pt_u:+.2f}pp` [{np.percentile(dunb, 2.5):+.2f}, {np.percentile(dunb, 97.5):+.2f}]"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="C0/C1 36 窗受控对照实验")
    parser.add_argument("--fast-c1-s42", action="store_true", help="极速单 seed=42 通道：仅跑 C1 临场 36 窗并与 L0(seed=42) 同口径对比")
    parser.add_argument("--fast-c1-early-s42", action="store_true", help="极速单 seed=42 早盘配对通道：补跑 C1 早盘 36 窗并与已落盘 C1 临场完整配对 S2 验收")
    parser.add_argument("--finish-c1-2seed", action="store_true", help="无损提速补跑 seed=2024（复用 lin_reg/cls_bt 与已存大窗）并输出双 seed 终极四表报告")
    parser.add_argument("--max-threads", type=int, default=8, help="最大总逻辑线程预算（默认 8，留足余量防卡顿）")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cpu_n = os.cpu_count() or 4
    thread_budget = max(2, min(int(args.max_threads), cpu_n))
    l0_store = RawOOFStore(L0_RAW)
    early_base_store = RawOOFStore(EARLY_RAW)
    exp_store = RawOOFStore(EXP_RAW_DIR)
    wids = l0_store.list_windows("V32_clean_base_live")
    early_wids = early_base_store.list_windows("B0_early")

    if args.finish_c1_2seed:
        # 总线程锁死 <= thread_budget（默认 8 进程 x 1 线程），先顺跑完 live 再顺跑 early，每进程最多只切 1 次轨
        n_workers = thread_budget
        inner_threads = 1
        c1_live_full = set(exp_store.list_windows("C1_live"))
        c1_live_24 = set(exp_store.list_windows("C1_live_s2024"))
        c1_early_24 = set(exp_store.list_windows("C1_early_s2024"))
        pending_24: list[tuple[str, str, str]] = [
            ("live", "C1_live_s2024", wid) for wid in reversed(wids)
            if wid not in c1_live_full and wid not in c1_live_24
        ] + [
            ("early", "C1_early_s2024", wid) for wid in reversed(early_wids)
            if wid not in c1_early_24
        ]
        total_tasks = len(wids) + len(early_wids)
        already_done = total_tasks - len(pending_24)
        print(
            f"[阶段 1/3] 启动无损提速补跑 seed=2024 (skip lin_reg/cls_bt, "
            f"CPU={cpu_n}, thread_budget={thread_budget}, workers={n_workers}, inner_threads={inner_threads}, tree_backend=native) | "
            f"总窗数={total_tasks}, 已缓存={already_done}, 待跑={len(pending_24)}",
            flush=True,
        )
        if pending_24:
            t_fit = time.perf_counter()
            done_now = 0
            with ProcessPoolExecutor(
                max_workers=n_workers, initializer=_worker_init_s2024, initargs=(inner_threads,),
            ) as pool:
                futs = _submit_staggered(pool, _worker_run_one_s2024, pending_24, n_workers, stagger_sec=1.0)
                for fut in as_completed(futs):
                    mname, wid, n_tr, n_va, dt = fut.result()
                    done_now += 1
                    wall = time.perf_counter() - t_fit
                    eta = (wall / done_now) * (len(pending_24) - done_now)
                    print(
                        f"[{already_done + done_now}/{total_tasks}] {mname} {wid} 完成 | tr={n_tr} va={n_va} | "
                        f"单窗 {dt:.1f}s | 累计墙钟 {wall:.1f}s | 预计剩余 {eta:.0f}s",
                        flush=True,
                    )
        return _run_2seed_final_report(t0, l0_store, early_base_store, exp_store, wids, early_wids)

    run_track = "early" if args.fast_c1_early_s42 else "live"
    is_single_seed = bool(args.fast_c1_s42 or args.fast_c1_early_s42)
    if args.fast_c1_early_s42:
        n_workers = thread_budget
        inner_threads = 1
        c1e_done = set(exp_store.list_windows("C1_early_s42"))
        pending = [("C1_early_s42", wid, True) for wid in reversed(early_wids) if wid not in c1e_done]
        total_tasks = len(early_wids)
        mode_lbl = "fast_c1_early_s42"
    elif args.fast_c1_s42:
        # 单 seed 模式下默认遵守 thread_budget（8 进程 x 1 线程），无 bin_cache 冗余，复用已落盘 C1_live(comp__0)
        n_workers = thread_budget
        inner_threads = 1
        c1_full_done = set(exp_store.list_windows("C1_live"))
        c1_s42_done = set(exp_store.list_windows("C1_live_s42"))
        c1_done_any = c1_full_done | c1_s42_done
        pending = [("C1_live_s42", wid, True) for wid in reversed(wids) if wid not in c1_done_any]
        total_tasks = len(wids)
        mode_lbl = "fast_c1_s42"
    else:
        n_workers = max(2, thread_budget // 2)
        inner_threads = max(1, thread_budget // n_workers)
        c0_done = set(exp_store.list_windows("C0_live"))
        c1_done = set(exp_store.list_windows("C1_live"))
        pending = []
        for wid in reversed(wids):
            if wid not in c0_done:
                pending.append(("C0_live", wid, False))
            if wid not in c1_done:
                pending.append(("C1_live", wid, True))
        total_tasks = len(wids) * 2
        mode_lbl = "full_c0_c1"

    already_done = total_tasks - len(pending)
    print(
        f"[阶段 1/3] 启动多进程加速重训 (mode={mode_lbl}, track={run_track}, "
        f"CPU={cpu_n}, workers={n_workers}, inner_threads={inner_threads}, tree_backend=native) | "
        f"总窗数={total_tasks}, 已缓存={already_done}, 待跑={len(pending)}",
        flush=True,
    )
    if pending:
        t_fit = time.perf_counter()
        done_now = 0
        with ProcessPoolExecutor(
            max_workers=n_workers, initializer=_worker_init, initargs=(inner_threads, is_single_seed, run_track),
        ) as pool:
            futs = _submit_staggered(pool, _worker_run_one, pending, n_workers, stagger_sec=1.0)
            for fut in as_completed(futs):
                mname, wid, n_tr, n_va, dt = fut.result()
                done_now += 1
                wall = time.perf_counter() - t_fit
                eta = (wall / done_now) * (len(pending) - done_now)
                print(
                    f"[{already_done + done_now}/{total_tasks}] {mname} {wid} 完成 | tr={n_tr} va={n_va} | "
                    f"单窗 {dt:.1f}s | 累计墙钟 {wall:.1f}s | 预计剩余 {eta:.0f}s",
                    flush=True,
                )

    print(f"[阶段 2/3] 重放并拟合逐月因果 H1(score_raw_odd + F2) 概率头... ({time.perf_counter()-t0:.1f}s)", flush=True)
    prob_lab = _load_prob_lab()
    active = json.loads(ACTIVE_JSON.read_text(encoding="utf-8-sig"))
    watch_markets = set(active.get("watchlist_only_markets") or [])
    min_hk = float(active.get("min_hk", 0.76))

    ds_meta = pd.read_parquet(
        LIVE_DS, columns=[*KEY, "team_played_min", "league", "is_half", "label_available_at"], use_threads=False,
    )
    ds_meta["match_id"] = pd.to_numeric(ds_meta["match_id"], errors="raise").astype(np.int64)
    ds_meta = ds_meta.drop_duplicates(list(KEY))

    def _build_early_mcat(e_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
        ep = filter_pool(e_df, "excl_corner_hcap")
        ep = ep.loc[pd.to_numeric(ep["round_no"], errors="coerce").ge(5)]
        if "market" in ep.columns and watch_markets:
            ep = ep.loc[~ep["market"].isin(watch_markets)]
        epk = prob_lab._choose_simple(ep, 1.8, min_hk=min_hk)
        emcat = epk[["match_id", "mcat"]].rename(columns={"mcat": "e_mcat"}).drop_duplicates("match_id")
        ref_ep = ep.loc[ep["season"].eq(REF_SEASON)]
        ref_pk = epk.loc[epk["season"].eq(REF_SEASON)]
        dev_pk = epk.loc[epk["season"].isin(DEV_SEASONS)]
        diag = {
            "dev_bets": int(len(dev_pk)),
            "ref_r5_m": int(ref_ep["match_id"].nunique()),
            "ref_pass_m": int(ref_pk["match_id"].nunique()),
            "ref_over_pct": round(float(ref_pk["side_tag"].astype(str).eq("over").mean() * 100.0), 1) if not ref_pk.empty else 0.0,
        }
        return emcat, diag

    early_2seed_df = prob_lab._load_track_with_raw_odd(EARLY_RAW, "B0_early", EARLY_OOF, EARLY_DS, "early")
    early_mcat_2seed, early_diag_2seed = _build_early_mcat(early_2seed_df)
    early_diag_map: dict[str, dict[str, Any]] = {"L0_2seed": early_diag_2seed}

    if args.fast_c1_early_s42:
        early_ds_meta = pd.read_parquet(
            EARLY_DS, columns=[*KEY, "team_played_min", "league", "is_half", "label_available_at"], use_threads=False,
        )
        early_ds_meta["match_id"] = pd.to_numeric(early_ds_meta["match_id"], errors="raise").astype(np.int64)
        early_ds_meta = early_ds_meta.drop_duplicates(list(KEY))
        early_l0_s42_df = _replay_store_with_raw_odd(
            early_base_store, "B0_early", early_ds_meta, first_component_only=True, window_ids=early_wids,
        )
        early_c1_s42_df = _replay_store_with_raw_odd(
            exp_store, "C1_early_s42", early_ds_meta, first_component_only=True, window_ids=early_wids,
        )
        early_mcat_l0_s42, early_diag_l0_s42 = _build_early_mcat(early_l0_s42_df)
        early_mcat_c1_s42, early_diag_c1_s42 = _build_early_mcat(early_c1_s42_df)
        early_diag_map["L0_s42"] = early_diag_l0_s42
        early_diag_map["C1_pair_s42"] = early_diag_c1_s42
        early_diag_map["C1_pair_s42_c165"] = early_diag_c1_s42
        # (tag, live_store, live_model, first_only, fb_store, early_mcat, solo_thr)
        run_specs = [
            ("L0_s42", l0_store, "V32_clean_base_live", True, None, early_mcat_l0_s42, 1.50),
            ("L0_2seed", l0_store, "V32_clean_base_live", False, None, early_mcat_2seed, 1.50),
            ("C1_pair_s42", exp_store, "C1_live_s42", True, (exp_store, "C1_live"), early_mcat_c1_s42, 1.50),
            ("C1_pair_s42_c165", exp_store, "C1_live_s42", True, (exp_store, "C1_live"), early_mcat_c1_s42, 1.65),
        ]
        tag_order = ("L0_s42", "L0_2seed", "C1_pair_s42", "C1_pair_s42_c165")
        base_tag, cand_tag = "L0_s42", "C1_pair_s42_c165"
        out_md_name = "C1_early_live_pair_validation.md"
    elif args.fast_c1_s42:
        run_specs = [
            ("L0_s42", l0_store, "V32_clean_base_live", True, None, early_mcat_2seed, 1.50),
            ("L0_2seed", l0_store, "V32_clean_base_live", False, None, early_mcat_2seed, 1.50),
            ("C1_s42", exp_store, "C1_live_s42", True, (exp_store, "C1_live"), early_mcat_2seed, 1.50),
        ]
        tag_order = ("L0_s42", "L0_2seed", "C1_s42")
        base_tag, cand_tag = "L0_s42", "C1_s42"
        out_md_name = "C1_fast_s42_validation.md"
    else:
        run_specs = [
            ("L0", l0_store, "V32_clean_base_live", False, None, early_mcat_2seed, 1.50),
            ("C0", exp_store, "C0_live", False, None, early_mcat_2seed, 1.50),
            ("C1", exp_store, "C1_live", False, None, early_mcat_2seed, 1.50),
        ]
        tag_order = ("L0", "C0", "C1")
        base_tag, cand_tag = "C0", "C1"
        out_md_name = "C0_C1_validation.md"

    # 按 live 模型缓存重放与概率头拟合，避免 C1_pair_s42 与 C1_pair_s42_c165 重复拟合概率头
    live_prob_cache: dict[tuple[str, bool], tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any]]] = {}
    variants: dict[str, dict[str, Any]] = {}
    for tag, st_obj, mname, first_only, fb_st, emcat_df, solo_thr in run_specs:
        ck = (mname, bool(first_only))
        if ck not in live_prob_cache:
            raw_df = _replay_store_with_raw_odd(
                st_obj, mname, ds_meta, first_component_only=first_only, fallback_store=fb_st, window_ids=wids,
            )
            pool_r5 = filter_pool(raw_df, "excl_corner_hcap")
            pool_r5 = pool_r5.loc[pd.to_numeric(pool_r5["round_no"], errors="coerce").ge(5)].copy()
            f2_df = _attach_live_f2(pool_r5, _DEFAULT_LIVE_F2_SIDECAR)
            prob_df = prob_lab.run_monthly_prob_head(f2_df, extra_cols=("foul_supply_demand_edge",))
            prob_df["is_vip"] = [is_vip_signal(p, e, c) for p, e, c in zip(prob_df["p_unb"], prob_df["ev"], prob_df["cold_start"])]
            prob_df["stake_real"] = np.where(prob_df["is_vip"], 1.5, 1.0)
            prob_cal = _add_sday_week(prob_df)
            cal_all = prob_lab._calibration_metrics(prob_df)
            cal_cat = {mc: prob_lab._calibration_metrics(prob_df.loc[prob_df["mcat"].astype(str).eq(mc)]) for mc in ("goal", "corner", "card")}
            live_prob_cache[ck] = (_add_sday_week(raw_df), prob_cal, cal_all, cal_cat)

        raw_cal, prob_cal, cal_all, cal_cat = live_prob_cache[ck]
        d_hk = prob_cal.loc[pd.to_numeric(prob_cal["hk_odds"], errors="coerce").ge(min_hk)].copy()
        d_nowatch = d_hk.loc[~d_hk["market"].isin(watch_markets)] if "market" in d_hk.columns else d_hk
        main_pre = prob_lab._choose_simple(d_nowatch, 1.8, min_hk=min_hk)
        main_pre["signal_track"] = "main"
        m_join = main_pre.merge(emcat_df, on="match_id", how="inner")
        main_s2 = m_join.loc[m_join["mcat"].astype(str) == m_join["e_mcat"].astype(str)].copy()
        main_s2["signal_track"] = "main"

        ckey = lambda x: x["match_id"].astype(str) + "|" + x["market_key"].astype(str) + "|" + x["side_tag"].astype(str) + "|" + x["line"].astype(float).round(3).astype(str)
        excl_keys = set(ckey(main_s2)) if not main_s2.empty else set()
        c_pool = d_hk.loc[d_hk["market_key"].astype(str).isin(CORNER_SOLO_MARKETS) & pd.to_numeric(d_hk["score"], errors="coerce").ge(solo_thr)].copy()
        solo = c_pool.loc[~ckey(c_pool).isin(excl_keys)].sort_values(
            ["score", "market_key", "side_tag", "line"], ascending=[False, True, True, True], kind="mergesort"
        ).drop_duplicates("match_id", keep="first").copy()
        solo["signal_track"] = "corner_solo"
        comb = pd.concat([main_s2, solo], ignore_index=True, sort=False)

        ref_nw = d_nowatch.loc[d_nowatch["season"].eq(REF_SEASON)]
        ref_pre = main_pre.loc[main_pre["season"].eq(REF_SEASON)]
        ref_r5_m = int(ref_nw["match_id"].nunique())
        ref_pass_m = int(ref_pre["match_id"].nunique())
        ref_over_pct = float(ref_pre["side_tag"].astype(str).eq("over").mean() * 100.0) if not ref_pre.empty else 0.0
        dev_pre = main_pre.loc[main_pre["season"].isin(DEV_SEASONS)]
        dev_over_pct = float(dev_pre["side_tag"].astype(str).eq("over").mean() * 100.0) if not dev_pre.empty else 0.0

        variants[tag] = {
            "raw": raw_cal, "prob": prob_cal, "main_pre": main_pre,
            "main_s2": main_s2, "solo": solo, "comb": comb,
            "cal_all": cal_all, "cal_cat": cal_cat,
            "ref_r5_m": ref_r5_m, "ref_pass_m": ref_pass_m,
            "ref_pass_pct": round(ref_pass_m / max(1, ref_r5_m) * 100.0, 2),
            "ref_over_pct": round(ref_over_pct, 1), "dev_over_pct": round(dev_over_pct, 1),
        }

    print(f"[阶段 3/3] 生成四表完整验收报告 {out_md_name}... ({time.perf_counter()-t0:.1f}s)", flush=True)
    all_cal = variants[tag_order[0]]["raw"]
    dev_weeks = sorted(all_cal.loc[all_cal["season"].isin(DEV_SEASONS), "sales_week"].unique())
    n_dev_w = len(dev_weeks)

    md: list[str] = [
        f"# 第二步受控 36 窗对照验收报告：{' vs '.join(tag_order)}",
        "",
        f"- 完工时间：{time.strftime('%Y-%m-%d %H:%M:%S')}，总耗时 `{time.perf_counter() - t0:.1f}s`。",
        "- `C0` 修正：严格修复 P0-01（非进球 `luck_overperf` 置 `0.0`，共 `176,646` 行）；经只读查库确认 5Dollar `fixtures.raw_json / fixture_events / source_raw` 均不含 `card_subtype/player_id`（0 暴露），不人为引入额外公式偏移。",
        "- `C1` 挑战者：`C0` + 每折训练前缀冻结 `CanonicalPrefixCenterer`（31 个非让盘正标量列，按唯一比赛与语义组收缩中心化，严格保持反对称与零泄露）。",
        "- 固定控制项：同 36 月窗与 `train_cutoff_utc`、同 6 族 `equal_6fam`、同 6 视角、`decay=0.991`、`zpen=0.30`、统一新版 `H1(score_raw_odd + F2)` 概率头与路由修复后角球规则。",
        "",
        "## 一、预测层验收（G1）与 26/27 过 1.80 门槛诊断",
        "",
        "| 版本 | 全池 Brier | 全池 LogLoss | 全池 StateNLL | 预测vs实测不败 | 牌盘 StateNLL | 角球 StateNLL | 进球 StateNLL | 26-27 过1.80(场/率) | Dev/26-27 买大占比 |",
        "| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | :---: |",
    ]
    for tag in tag_order:
        v = variants[tag]
        ca, cc = v["cal_all"], v["cal_cat"]
        md.append(
            f"| {tag} | {ca['brier_unb']:.5f} | {ca['logloss_unb']:.5f} | {ca['state_nll']:.5f} "
            f"| {ca['mean_p_unb']:.2f}% vs {ca['emp_unb']:.2f}% "
            f"| {cc['card']['state_nll']:.5f} | {cc['corner']['state_nll']:.5f} | {cc['goal']['state_nll']:.5f} "
            f"| {v['ref_pass_m']}/{v['ref_r5_m']} ({v['ref_pass_pct']:.1f}%) "
            f"| {v['dev_over_pct']:.1f}% / {v['ref_over_pct']:.1f}% |"
        )

    if args.fast_c1_early_s42:
        md.extend(["", "### 早盘自身过 1.80 诊断（B0_early vs C1_early）", ""])
        for etag in ("L0_s42", "L0_2seed", "C1_pair_s42"):
            ed = early_diag_map[etag]
            md.append(
                f"- **{etag} 早盘**：Dev 过 1.80 `{ed['dev_bets']}` 单 | "
                f"26/27 过 1.80 `{ed['ref_pass_m']}/{ed['ref_r5_m']}` ({ed['ref_pass_m']/max(1,ed['ref_r5_m'])*100:.1f}%) | "
                f"26/27 买大 `{ed['ref_over_pct']:.1f}%`"
            )

    md.extend([
        "",
        "## 二、策略层固定 14 列主表（G2，Dev 完整 113 有赛活跃周）",
        "",
        "| 版本 / 赛道 | 注数 | 周均 | 球/角/牌 | 不败率 | 去走胜率 | 纯unit | unit回撤 | 实水PnL | 实水回撤 | 实际ROI | 连黑单 | 连亏日 | 26-27纯unit(单/PnL) |",
        "| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ])
    for key_lbl, slot, scol in (
        ("纯临场主推 Pre-S2 (1u)", "main_pre", None),
        ("S2 主推 (1u固定)", "main_s2", None),
        ("S2 主推 (VIP 1.5u)", "main_s2", "stake_real"),
        ("独立角球 (VIP 1.5u)", "solo", "stake_real"),
        ("合并全产品 (1u固定)", "comb", None),
        ("合并全产品 (VIP 1.5u)", "comb", "stake_real"),
    ):
        for tag in tag_order:
            df_t = variants[tag][slot]
            md_dev = _metrics_full(df_t.loc[df_t["season"].isin(DEV_SEASONS)], n_dev_w, scol)
            md_ref = _metrics_full(df_t.loc[df_t["season"].eq(REF_SEASON)], 1, scol)
            md.append(
                f"| {tag} {key_lbl} | {md_dev['bets']} | {md_dev['wpw']:.2f} | {md_dev['mix']} "
                f"| {md_dev['unb']:.2f}% | {md_dev['win_dec']:.2f}% | {md_dev['u_sum']:+.1f} | {md_dev['u_dd']:.1f} "
                f"| {md_dev['pnl']:+.2f}u | {md_dev['pnl_dd']:.2f}u | {md_dev['roi']:+.2f}% "
                f"| {md_dev['b_streak']} | {md_dev['d_streak']} | {md_ref['u_sum']:+.1f} ({md_ref['bets']}单/{md_ref['pnl']:+.2f}u) |"
            )

    md.extend([
        "",
        "## 三、近期伴随体检表（合并全产品 VIP 1.5u）与新增单独立质量（G3/G4）",
        "",
        "| 版本 | 切片 | 总单(主/角) | 活跃周(0单周%) | 周均 | 不败率 | 1u PnL(ROI) | 1.5u实盘PnL(ROI/DD) |",
        "| :--- | :--- | :---: | :---: | ---: | ---: | :--- | :--- |",
    ])
    all_ts = all_cal.copy()
    all_ts["_ko"] = pd.to_datetime(all_ts["kickoff_utc"], format="mixed", utc=True)
    max_ko = all_ts["_ko"].max()
    for tag in tag_order:
        c_ts = variants[tag]["comb"].copy()
        c_ts["_ko"] = pd.to_datetime(c_ts["kickoff_utc"], format="mixed", utc=True)
        for slbl, ma, mc in (
            ("近 365 天", all_ts["_ko"] > max_ko - pd.Timedelta(days=365), c_ts["_ko"] > max_ko - pd.Timedelta(days=365)),
            ("近 84 天", all_ts["_ko"] > max_ko - pd.Timedelta(days=84), c_ts["_ko"] > max_ko - pd.Timedelta(days=84)),
            ("2026-27(参考季)", all_ts["season"].eq(REF_SEASON), c_ts["season"].eq(REF_SEASON)),
        ):
            aw = sorted(all_ts.loc[ma, "sales_week"].unique())
            ps = c_ts.loc[mc]
            pw = ps.groupby("sales_week").size().to_dict() if not ps.empty else {}
            zpct = sum(1 for w in aw if pw.get(w, 0) == 0) / max(1, len(aw)) * 100.0
            m1 = _metrics_full(ps, len(aw), None)
            ms = _metrics_full(ps, len(aw), "stake_real")
            nm = int((ps["signal_track"] == "main").sum()) if not ps.empty else 0
            ns = int((ps["signal_track"] == "corner_solo").sum()) if not ps.empty else 0
            md.append(
                f"| {tag} | {slbl} | {len(ps)}({nm}/{ns}) | {len(aw)}({zpct:.0f}%) | {m1['wpw']:.2f} "
                f"| {m1['unb']:.2f}% | {m1['pnl']:+.2f}u({m1['roi']:+.2f}%) | {ms['pnl']:+.2f}u({ms['roi']:+.2f}%/{ms['pnl_dd']:.1f}u) |"
            )

    md.extend(["", f"### {cand_tag} 相对 {base_tag} 的新增独有单 / 被删独有单独立表现（1u 基准）", ""])
    ckey_s = lambda x: x["match_id"].astype(str) + "|" + x["market_key"].astype(str) + "|" + x["side_tag"].astype(str) + "|" + x["line"].astype(float).round(3).astype(str)
    for slot_lbl, slot in (("Pre-S2 主推", "main_pre"), ("S2 主推", "main_s2"), ("合并全产品", "comb")):
        for p_lbl, ssns in (("Dev", DEV_SEASONS), ("2026-27", (REF_SEASON,))):
            a_df = variants[base_tag][slot].loc[variants[base_tag][slot]["season"].isin(ssns)]
            b_df = variants[cand_tag][slot].loc[variants[cand_tag][slot]["season"].isin(ssns)]
            ka = set(ckey_s(a_df)) if not a_df.empty else set()
            kb = set(ckey_s(b_df)) if not b_df.empty else set()
            add_df = b_df.loc[ckey_s(b_df).isin(kb - ka)] if not b_df.empty else b_df
            del_df = a_df.loc[ckey_s(a_df).isin(ka - kb)] if not a_df.empty else a_df
            ma_s = _metrics_full(add_df, 1, None)
            md_s = _metrics_full(del_df, 1, None)
            md.append(
                f"- **{slot_lbl} ({p_lbl})**：共同 `{len(ka & kb)}` 单 | "
                f"{cand_tag} 新增独有 `{ma_s['bets']}` 单（不败 `{ma_s['unb']:.2f}%`、1u `{ma_s['pnl']:+.2f}u`、ROI `{ma_s['roi']:+.2f}%`） | "
                f"{cand_tag} 删除独有 `{md_s['bets']}` 单（不败 `{md_s['unb']:.2f}%`、1u `{md_s['pnl']:+.2f}u`、ROI `{md_s['roi']:+.2f}%`）"
            )

    md.extend([
        "",
        f"## 四、同步完整 113 销售周块配对 Bootstrap（Dev 95% CI：{cand_tag} vs {base_tag}）",
        "",
        f"- **纯临场 Pre-S2 (1u)**：{_paired_week_boot(variants[base_tag]['main_pre'], variants[cand_tag]['main_pre'], dev_weeks, None)}",
        f"- **S2 主推 (1u)**：{_paired_week_boot(variants[base_tag]['main_s2'], variants[cand_tag]['main_s2'], dev_weeks, None)}",
        f"- **独立角球 (1.5u)**：{_paired_week_boot(variants[base_tag]['solo'], variants[cand_tag]['solo'], dev_weeks, 'stake_real')}",
        f"- **合并全产品 (1u)**：{_paired_week_boot(variants[base_tag]['comb'], variants[cand_tag]['comb'], dev_weeks, None)}",
        f"- **合并全产品 (VIP 1.5u)**：{_paired_week_boot(variants[base_tag]['comb'], variants[cand_tag]['comb'], dev_weeks, 'stake_real')}",
    ])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUT_DIR / out_md_name
    report_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n全部完成！验收报告已落盘：{report_path}", flush=True)
    return 0


def _run_2seed_final_report(
    t0: float,
    l0_store: RawOOFStore,
    early_base_store: RawOOFStore,
    exp_store: RawOOFStore,
    wids: list[str],
    early_wids: list[str],
) -> int:
    """生成双 seed (42+2024) 终极四表验收报告：现役 L0_2seed vs C1_2seed 路线A/B/B分层。"""
    print(f"[阶段 2/3] 合成双 seed (42+2024) 并拟合逐月因果 H1(score_raw_odd + F2) 概率头... ({time.perf_counter()-t0:.1f}s)", flush=True)
    prob_lab = _load_prob_lab()
    active = json.loads(ACTIVE_JSON.read_text(encoding="utf-8-sig"))
    watch_markets = set(active.get("watchlist_only_markets") or [])
    min_hk = float(active.get("min_hk", 0.76))

    ds_meta = pd.read_parquet(LIVE_DS, columns=[*KEY, "team_played_min", "league", "is_half", "label_available_at"], use_threads=False)
    ds_meta["match_id"] = pd.to_numeric(ds_meta["match_id"], errors="raise").astype(np.int64)
    ds_meta = ds_meta.drop_duplicates(list(KEY))
    eds_meta = pd.read_parquet(EARLY_DS, columns=[*KEY, "team_played_min", "league", "is_half", "label_available_at"], use_threads=False)
    eds_meta["match_id"] = pd.to_numeric(eds_meta["match_id"], errors="raise").astype(np.int64)
    eds_meta = eds_meta.drop_duplicates(list(KEY))

    raw_l0 = _replay_store_with_raw_odd(l0_store, "V32_clean_base_live", ds_meta, first_component_only=False, window_ids=wids)
    raw_c1 = _replay_2seed_merged(exp_store, "C1_live_s42", "C1_live_s2024", ds_meta, fallback_full_mname="C1_live", window_ids=wids)
    raw_e_l0 = prob_lab._load_track_with_raw_odd(EARLY_RAW, "B0_early", EARLY_OOF, EARLY_DS, "early")
    raw_e_c1 = _replay_2seed_merged(exp_store, "C1_early_s42", "C1_early_s2024", eds_meta, window_ids=early_wids)

    def _fit_prob(raw_df: pd.DataFrame):
        p = filter_pool(raw_df, "excl_corner_hcap")
        p = p.loc[pd.to_numeric(p["round_no"], errors="coerce").ge(5)].copy()
        f2 = _attach_live_f2(p, _DEFAULT_LIVE_F2_SIDECAR)
        pdf = prob_lab.run_monthly_prob_head(f2, extra_cols=("foul_supply_demand_edge",))
        pdf["is_vip"] = [is_vip_signal(pu, ev, cs) for pu, ev, cs in zip(pdf["p_unb"], pdf["ev"], pdf["cold_start"])]
        pdf["stake_real"] = np.where(pdf["is_vip"], 1.5, 1.0)
        cal_all = prob_lab._calibration_metrics(pdf)
        cal_cat = {mc: prob_lab._calibration_metrics(pdf.loc[pdf["mcat"].astype(str).eq(mc)]) for mc in ("goal", "corner", "card")}
        return _add_sday_week(raw_df), _add_sday_week(pdf), cal_all, cal_cat

    def _early_mcat_map(e_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
        ep = filter_pool(e_df, "excl_corner_hcap")
        ep = ep.loc[pd.to_numeric(ep["round_no"], errors="coerce").ge(5)]
        if "market" in ep.columns and watch_markets:
            ep = ep.loc[~ep["market"].isin(watch_markets)]
        epk = prob_lab._choose_simple(ep, 1.8, min_hk=min_hk)
        em = epk[["match_id", "mcat"]].rename(columns={"mcat": "e_mcat"}).drop_duplicates("match_id")
        ref_ep = ep.loc[ep["season"].eq(REF_SEASON)]
        ref_pk = epk.loc[epk["season"].eq(REF_SEASON)]
        dev_pk = epk.loc[epk["season"].isin(DEV_SEASONS)]
        return em, {
            "dev_bets": int(len(dev_pk)), "ref_r5_m": int(ref_ep["match_id"].nunique()),
            "ref_pass_m": int(ref_pk["match_id"].nunique()),
            "ref_over_pct": round(float(ref_pk["side_tag"].astype(str).eq("over").mean() * 100.0), 1) if not ref_pk.empty else 0.0,
        }

    raw_l0_c, prob_l0, cal_l0, cat_l0 = _fit_prob(raw_l0)
    raw_c1_c, prob_c1, cal_c1, cat_c1 = _fit_prob(raw_c1)
    em_l0, ed_l0 = _early_mcat_map(raw_e_l0)
    em_c1, ed_c1 = _early_mcat_map(raw_e_c1)

    ckey = lambda x: x["match_id"].astype(str) + "|" + x["market_key"].astype(str) + "|" + x["side_tag"].astype(str) + "|" + x["line"].astype(float).round(3).astype(str)

    def _build_portfolio(prob_cal: pd.DataFrame, em_df: pd.DataFrame, *, route: str, solo_thr: float):
        d_hk = prob_cal.loc[pd.to_numeric(prob_cal["hk_odds"], errors="coerce").ge(min_hk)].copy()
        d_nw = d_hk.loc[~d_hk["market"].isin(watch_markets)] if "market" in d_hk.columns else d_hk
        main_pre = prob_lab._choose_simple(d_nw, 1.8, min_hk=min_hk)
        main_pre["signal_track"] = "main"
        e_map = dict(zip(em_df["match_id"], em_df["e_mcat"].astype(str)))
        main_pre["is_s2_core"] = [e_map.get(mid) == str(mc) for mid, mc in zip(main_pre["match_id"], main_pre["mcat"])]

        if route == "A_s2":
            main_df = main_pre.loc[main_pre["is_s2_core"]].copy()
            main_df["stake_prod"] = np.where(main_df["is_vip"], 1.5, 1.0)
        elif route == "B_full":
            main_df = main_pre.copy()
            main_df["stake_prod"] = np.where(main_df["is_vip"], 1.5, 1.0)
        else:
            # 路线 B + 早临轻重仓分层：早临同大类共识核心允许 1.5u VIP，临场新晋锁 1.0u
            main_df = main_pre.copy()
            main_df["stake_prod"] = np.where(main_df["is_s2_core"] & main_df["is_vip"], 1.5, 1.0)

        excl = set(ckey(main_df)) if not main_df.empty else set()
        cp = d_hk.loc[d_hk["market_key"].astype(str).isin(CORNER_SOLO_MARKETS) & pd.to_numeric(d_hk["score"], errors="coerce").ge(solo_thr)].copy()
        solo = cp.loc[~ckey(cp).isin(excl)].sort_values(
            ["score", "market_key", "side_tag", "line"], ascending=[False, True, True, True], kind="mergesort"
        ).drop_duplicates("match_id", keep="first").copy()
        solo["signal_track"] = "corner_solo"
        solo["stake_prod"] = np.where(solo["is_vip"], 1.5, 1.0)
        comb = pd.concat([main_df, solo], ignore_index=True, sort=False)

        ref_nw = d_nw.loc[d_nw["season"].eq(REF_SEASON)]
        ref_pre = main_pre.loc[main_pre["season"].eq(REF_SEASON)]
        dev_pre = main_pre.loc[main_pre["season"].isin(DEV_SEASONS)]
        return {
            "main_pre": main_pre, "main": main_df, "solo": solo, "comb": comb,
            "ref_r5_m": int(ref_nw["match_id"].nunique()), "ref_pass_m": int(ref_pre["match_id"].nunique()),
            "ref_over_pct": round(float(ref_pre["side_tag"].astype(str).eq("over").mean() * 100.0), 1) if not ref_pre.empty else 0.0,
            "dev_over_pct": round(float(dev_pre["side_tag"].astype(str).eq("over").mean() * 100.0), 1) if not dev_pre.empty else 0.0,
        }

    portfolios = {
        "L0_2seed(现役)": {**_build_portfolio(prob_l0, em_l0, route="A_s2", solo_thr=1.50), "cal_all": cal_l0, "cal_cat": cat_l0},
        "C1_2seed_路线A(严S2+角1.65)": {**_build_portfolio(prob_c1, em_c1, route="A_s2", solo_thr=1.65), "cal_all": cal_c1, "cal_cat": cat_c1},
        "C1_2seed_路线B全VIP(角1.65)": {**_build_portfolio(prob_c1, em_c1, route="B_full", solo_thr=1.65), "cal_all": cal_c1, "cal_cat": cat_c1},
        "C1_2seed_路线B分层(首选)": {**_build_portfolio(prob_c1, em_c1, route="B_layered", solo_thr=1.65), "cal_all": cal_c1, "cal_cat": cat_c1},
    }
    tags = list(portfolios.keys())
    dev_weeks = sorted(raw_l0_c.loc[raw_l0_c["season"].isin(DEV_SEASONS), "sales_week"].unique())
    n_dev_w = len(dev_weeks)

    print(f"[阶段 3/3] 生成双 seed 终极四表验收报告 C1_2seed_final_validation.md... ({time.perf_counter()-t0:.1f}s)", flush=True)
    md: list[str] = [
        "# C1 双 seed (42 + 2024) 终极 36 窗定版验收报告",
        "",
        f"- 完工时间：{time.strftime('%Y-%m-%d %H:%M:%S')}，总耗时 `{time.perf_counter() - t0:.1f}s`。",
        "- 双 seed 合成口径：与现役 `L0_2seed` 完全同构（`seed=42` 与 `seed=2024` 按 `0.5 + 0.5` 等权合成，确定性家族 `lin_reg/cls_bt` 零误差复用）。",
        "- `C1` 改动：非进球 `luck_overperf=0.0` + 训练前缀冻结 `CanonicalPrefixCenterer`（31 个非让盘正标量列，严格保反对称零泄露）。",
        "- 推荐首选方案 `C1_2seed_路线B分层(首选)`：临场 `>=1.80` 全部主推 + 独立角球 `>=1.65`；早盘 `>=1.80` 同大类共识核心允许吃 VIP `1.5u`，临场新晋锁 `1.0u`。",
        "",
        "## 一、预测层验收（G1，全池 154,708 行）与 26/27 过 1.80 恢复",
        "",
        "| 模型 | 全池 Brier | 全池 LogLoss | 全池 StateNLL | 预测vs实测不败 | 牌盘 StateNLL | 角球 StateNLL | 进球 StateNLL | 26-27临场过1.80 | 26-27早盘过1.80 |",
        "| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | :---: |",
    ]
    for lbl, p_key, ed in (("L0_2seed(现役)", "L0_2seed(现役)", ed_l0), ("C1_2seed(新底座)", "C1_2seed_路线B分层(首选)", ed_c1)):
        v = portfolios[p_key]
        ca, cc = v["cal_all"], v["cal_cat"]
        md.append(
            f"| {lbl} | {ca['brier_unb']:.5f} | {ca['logloss_unb']:.5f} | {ca['state_nll']:.5f} "
            f"| {ca['mean_p_unb']:.2f}% vs {ca['emp_unb']:.2f}% "
            f"| {cc['card']['state_nll']:.5f} | {cc['corner']['state_nll']:.5f} | {cc['goal']['state_nll']:.5f} "
            f"| {v['ref_pass_m']}/{v['ref_r5_m']} ({v['ref_pass_m']/max(1,v['ref_r5_m'])*100:.1f}%, 买大{v['ref_over_pct']:.1f}%) "
            f"| {ed['ref_pass_m']}/{ed['ref_r5_m']} ({ed['ref_pass_m']/max(1,ed['ref_r5_m'])*100:.1f}%, 买大{ed['ref_over_pct']:.1f}%) |"
        )

    md.extend([
        "",
        "## 二、策略层固定 14 列主表（G2，Dev 完整 113 有赛活跃周）",
        "",
        "| 方案 / 赛道 | 注数 | 周均 | 球/角/牌 | 不败率 | 去走胜率 | 纯unit | unit回撤 | 实水PnL | 实水回撤 | 实际ROI | 连黑单 | 连亏日 | 26-27纯unit(单/PnL) |",
        "| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ])
    for slbl, slot, scol in (
        ("主推 (1u固定)", "main", None),
        ("主推 (实盘仓位)", "main", "stake_prod"),
        ("独立角球 (VIP 1.5u)", "solo", "stake_prod"),
        ("合并全产品 (1u固定)", "comb", None),
        ("合并全产品 (实盘仓位)", "comb", "stake_prod"),
    ):
        for tag in tags:
            df_t = portfolios[tag][slot]
            md_dev = _metrics_full(df_t.loc[df_t["season"].isin(DEV_SEASONS)], n_dev_w, scol)
            md_ref = _metrics_full(df_t.loc[df_t["season"].eq(REF_SEASON)], 1, scol)
            md.append(
                f"| {tag} {slbl} | {md_dev['bets']} | {md_dev['wpw']:.2f} | {md_dev['mix']} "
                f"| {md_dev['unb']:.2f}% | {md_dev['win_dec']:.2f}% | {md_dev['u_sum']:+.1f} | {md_dev['u_dd']:.1f} "
                f"| {md_dev['pnl']:+.2f}u | {md_dev['pnl_dd']:.2f}u | {md_dev['roi']:+.2f}% "
                f"| {md_dev['b_streak']} | {md_dev['d_streak']} | {md_ref['u_sum']:+.1f} ({md_ref['bets']}单/{md_ref['pnl']:+.2f}u) |"
            )

    md.extend([
        "",
        "## 三、近期伴随体检表（合并全产品实盘仓位）与临场新晋层独立体检（G3/G4）",
        "",
        "| 方案 | 切片 | 总单(主/角) | 活跃周(0单周%) | 周均 | 不败率 | 1u PnL(ROI) | 实盘PnL(ROI/DD) |",
        "| :--- | :--- | :---: | :---: | ---: | ---: | :--- | :--- |",
    ])
    all_ts = raw_l0_c.copy()
    all_ts["_ko"] = pd.to_datetime(all_ts["kickoff_utc"], format="mixed", utc=True)
    max_ko = all_ts["_ko"].max()
    for tag in tags:
        c_ts = portfolios[tag]["comb"].copy()
        c_ts["_ko"] = pd.to_datetime(c_ts["kickoff_utc"], format="mixed", utc=True)
        for slbl, ma, mc in (
            ("近 365 天", all_ts["_ko"] > max_ko - pd.Timedelta(days=365), c_ts["_ko"] > max_ko - pd.Timedelta(days=365)),
            ("近 84 天", all_ts["_ko"] > max_ko - pd.Timedelta(days=84), c_ts["_ko"] > max_ko - pd.Timedelta(days=84)),
            ("2026-27(参考季)", all_ts["season"].eq(REF_SEASON), c_ts["season"].eq(REF_SEASON)),
        ):
            aw = sorted(all_ts.loc[ma, "sales_week"].unique())
            ps = c_ts.loc[mc]
            pw = ps.groupby("sales_week").size().to_dict() if not ps.empty else {}
            zpct = sum(1 for w in aw if pw.get(w, 0) == 0) / max(1, len(aw)) * 100.0
            m1 = _metrics_full(ps, len(aw), None)
            ms = _metrics_full(ps, len(aw), "stake_prod")
            nm = int((ps["signal_track"] == "main").sum()) if not ps.empty else 0
            ns = int((ps["signal_track"] == "corner_solo").sum()) if not ps.empty else 0
            md.append(
                f"| {tag} | {slbl} | {len(ps)}({nm}/{ns}) | {len(aw)}({zpct:.0f}%) | {m1['wpw']:.2f} "
                f"| {m1['unb']:.2f}% | {m1['pnl']:+.2f}u({m1['roi']:+.2f}%) | {ms['pnl']:+.2f}u({ms['roi']:+.2f}%/{ms['pnl_dd']:.1f}u) |"
            )

    c1_b = portfolios["C1_2seed_路线B分层(首选)"]["main"]
    new_dev = _metrics_full(c1_b.loc[(~c1_b["is_s2_core"]) & c1_b["season"].isin(DEV_SEASONS)], n_dev_w, None)
    new_ref = _metrics_full(c1_b.loc[(~c1_b["is_s2_core"]) & c1_b["season"].eq(REF_SEASON)], 14, None)
    core_dev = _metrics_full(c1_b.loc[c1_b["is_s2_core"] & c1_b["season"].isin(DEV_SEASONS)], n_dev_w, "stake_prod")
    core_ref = _metrics_full(c1_b.loc[c1_b["is_s2_core"] & c1_b["season"].eq(REF_SEASON)], 14, "stake_prod")
    md.extend([
        "",
        "### C1_2seed 路线 B 分层拆解",
        "",
        f"- **早临双轨共识核心（VIP 1.5u）**：Dev `{core_dev['bets']}` 单（不败 `{core_dev['unb']:.2f}%`、`{core_dev['pnl']:+.2f}u`、ROI `{core_dev['roi']:+.2f}%`、DD `{core_dev['pnl_dd']:.2f}u`） | 26/27 `{core_ref['bets']}` 单（不败 `{core_ref['unb']:.2f}%`、`{core_ref['pnl']:+.2f}u`、ROI `{core_ref['roi']:+.2f}%`）",
        f"- **临场首发新晋层（固定 1.0u）**：Dev `{new_dev['bets']}` 单（不败 `{new_dev['unb']:.2f}%`、`{new_dev['pnl']:+.2f}u`、ROI `{new_dev['roi']:+.2f}%`、DD `{new_dev['pnl_dd']:.2f}u`、最长连黑 `{new_dev['b_streak']}`） | 26/27 `{new_ref['bets']}` 单（不败 `{new_ref['unb']:.2f}%`、`{new_ref['pnl']:+.2f}u`、ROI `{new_ref['roi']:+.2f}%`、最长连黑 `{new_ref['b_streak']}`）",
        "",
        "## 四、同步完整 113 销售周块配对 Bootstrap（Dev 95% CI：vs 现役 L0_2seed）",
        "",
        f"- **路线 B 分层主推 (1u) vs 现役 S2 主推 (1u)**：{_paired_week_boot(portfolios['L0_2seed(现役)']['main'], portfolios['C1_2seed_路线B分层(首选)']['main'], dev_weeks, None)}",
        f"- **路线 B 分层主推 (实盘仓位) vs 现役 S2 主推 (实盘仓位)**：{_paired_week_boot(portfolios['L0_2seed(现役)']['main'], portfolios['C1_2seed_路线B分层(首选)']['main'], dev_weeks, 'stake_prod')}",
        f"- **路线 B 分层合并全产品 (实盘仓位) vs 现役合并全产品 (实盘仓位)**：{_paired_week_boot(portfolios['L0_2seed(现役)']['comb'], portfolios['C1_2seed_路线B分层(首选)']['comb'], dev_weeks, 'stake_prod')}",
        f"- **路线 A 严 S2 主推 (1u) vs 现役 S2 主推 (1u)**：{_paired_week_boot(portfolios['L0_2seed(现役)']['main'], portfolios['C1_2seed_路线A(严S2+角1.65)']['main'], dev_weeks, None)}",
    ])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUT_DIR / "C1_2seed_final_validation.md"
    report_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n全部完成！双 seed 终极验收报告已落盘：{report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
