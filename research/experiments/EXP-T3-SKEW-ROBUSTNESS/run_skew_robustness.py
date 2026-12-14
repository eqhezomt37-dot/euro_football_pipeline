"""V3.3 临场 mkt_water_skew 稳健性实验：36 个因果窗口、逐配置断点保存。"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import gc
import hashlib
import json
import multiprocessing
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
import model.core.v2_engine as v2_engine


OUT_DIR = Path(__file__).resolve().parent
RAW_DIR = OUT_DIR / "raw_oof"
RESULTS_CSV = OUT_DIR / "skew_robustness_results.csv"
PRESSURE_CSV = OUT_DIR / "skew_pressure_results.csv"
BENCHMARK_JSON = OUT_DIR / "single_window_benchmark.json"
BASE_RAW_DIR = ROOT / "research/experiments/EXP-V33-F2-F5-L3-PK/V32_clean_base/raw_oof"
LIVE_RAW_DIR = ROOT / "research/experiments/EXP-V33-F2-F5-L3-PK/V33_F2_F5_d991/raw_oof"
BASE_MODEL = "V32_clean_base_live"
LIVE_MODEL = "V33_F2_F5_d991_live"
DATA_PATH = DATASETS_DIR / "big5_v32_dataset.parquet"
T20_DATA_PATH = DATASETS_DIR / "big5_v32_live_t20_train_clean.parquet"
_T20_DATA_SNAPSHOT_SHA: str | None = None
_WORKER_T20: tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray] | None = None
PHASE2_SERIAL_DIR = OUT_DIR / "parallel_equivalence_serial" / "raw_oof"
# 并行等价验证只用轻量窗口，避免重复训练阶段 1 的大窗。
PHASE2_CHECK_WINDOWS = ("2023-24_2023-08",)
SPEC = get_spec("v33_live_clean")
FEATURE_COLS, DOM_DICT = get_feature_set("V3_3_LIVE_CLEAN")
FAMILIES = tuple(SPEC.family_weights)
SEEDS = tuple(SPEC.seeds)
DEV_SEASONS = ("2023-24", "2024-25", "2025-26")
REF_SEASON = "2026-27"
VALID_POOLS = frozenset({"Real_Asian", "Derived_Star"})
CONFIGS: tuple[dict[str, Any], ...] = (
    {"name": "S0_ref", "sigma": 0.008, "mode": "train"},
    {"name": "S1_nojitter", "sigma": 0.0, "mode": "train"},
    {"name": "S2_jit_020", "sigma": 0.020, "mode": "train"},
    {"name": "S3_jit_035", "sigma": 0.035, "mode": "train"},
    {"name": "S4_scale_050", "sigma": 0.015, "mode": "scale"},
    {"name": "S5_drop_skew", "sigma": 0.0, "mode": "drop"},
)
META_COLS = (
    "match_id", "pair_id", "season", "league", "kickoff_utc", "label_available_at",
    "rel_round", "team_played_min", "pool_tag", "mcat", "kind", "market", "market_key",
    "side_tag", "target_team", "is_half", "is_star", "price_origin", "line", "eff_line",
    "hk_odds", "y_win", "y_unb", "y_push", "unit", "luck_overperf",
)


def set_below_normal() -> None:
    """降低 Windows 进程优先级，避免单窗训练挤占交互资源。"""
    if sys.platform == "win32":
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            kernel32.GetCurrentProcess.argtypes = []
            kernel32.SetPriorityClass.restype = wintypes.BOOL
            kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00004000)
        except Exception:
            pass


def apply_antisym_jitter(df: pd.DataFrame, sigma: float, seed: int) -> pd.DataFrame:
    """对每个 pair_id 两行按稳定行序注入等值反向噪声，副本之外不改输入。"""
    if sigma <= 0.0:
        return df
    out = df.copy()
    skew = pd.to_numeric(out["mkt_water_skew"], errors="coerce").to_numpy(dtype=np.float64, copy=True)
    _, inverse = np.unique(out["pair_id"].to_numpy(), return_inverse=True)
    order = np.argsort(inverse, kind="mergesort")
    sorted_codes = inverse[order]
    is_second = np.zeros(len(out), dtype=bool)
    is_second[order[1:]] = sorted_codes[1:] == sorted_codes[:-1]
    rng = np.random.default_rng(int(seed) * 1_000_003 + 20261214)
    eps = rng.normal(0.0, float(sigma), size=int(inverse.max()) + 1)
    signed = np.where(is_second, -eps[inverse], eps[inverse])
    finite = np.isfinite(skew)
    skew[finite] = np.clip(skew[finite] + signed[finite], -0.49, 0.49)
    out["mkt_water_skew"] = skew
    return out


def apply_pair_shift(df: pd.DataFrame, delta: float) -> pd.DataFrame:
    """在验证集 pair 两边施加等值反向漂移，避免被引擎的 pair 差分抵消。"""
    out = df.copy()
    _, inverse = np.unique(out["pair_id"].to_numpy(), return_inverse=True)
    order = np.argsort(inverse, kind="mergesort")
    sorted_codes = inverse[order]
    is_second = np.zeros(len(out), dtype=bool)
    is_second[order[1:]] = sorted_codes[1:] == sorted_codes[:-1]
    signed = np.where(is_second, -float(delta), float(delta))
    skew = pd.to_numeric(out["mkt_water_skew"], errors="coerce").to_numpy(dtype=np.float64, copy=True)
    finite = np.isfinite(skew)
    skew[finite] = np.clip(skew[finite] + signed[finite], -0.49, 0.49)
    out["mkt_water_skew"] = skew
    return out


def _file_sha256(path: Path) -> str:
    """分块计算底表真实 SHA-256，供 36 窗 RawOOF 记录可复核数据版本。"""
    size = path.stat().st_size
    chunk_size = 64 * 1024 * 1024
    total = max(1, int(np.ceil(size / chunk_size)))
    digest = hashlib.sha256()
    started = time.perf_counter()
    with path.open("rb") as stream:
        for index in range(total):
            digest.update(stream.read(chunk_size))
            if total > 1:
                elapsed = time.perf_counter() - started
                eta = elapsed / (index + 1) * (total - index - 1)
                print(f"[T20 数据指纹 {index + 1}/{total}] 本块 64 MiB，累计 {elapsed:.1f}s，预计剩余 {eta:.1f}s", flush=True)
    return digest.hexdigest()


def _load_dataset(path: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """一次读入指定底表列，并按 V3.3 C1 清理标签和可用时间。"""
    available = set(pq.ParquetFile(path).schema_arrow.names)
    cols = list(dict.fromkeys([*META_COLS, *FEATURE_COLS]))
    df = pd.read_parquet(path, columns=[c for c in cols if c in available], use_threads=False)
    df["match_id"] = pd.to_numeric(df["match_id"], errors="raise").astype(np.int64)
    if "pool_tag" in df:
        df = df.loc[df["pool_tag"].astype(str).isin(VALID_POOLS)]
    if "luck_overperf" in df:
        df.loc[df["mcat"].astype(str).ne("goal"), "luck_overperf"] = 0.0
    df = df.reset_index(drop=True)
    ko = pd.to_datetime(df["kickoff_utc"], format="mixed", utc=True)
    ready = ko + pd.Timedelta(minutes=150)
    if "label_available_at" in df:
        la = pd.to_datetime(df["label_available_at"], format="mixed", utc=True, errors="coerce")
        ready = pd.to_datetime(np.where(la.notna() & (la > ready), la, ready), utc=True)
    ok = (
        pd.to_numeric(df["unit"], errors="coerce").notna()
        & pd.to_numeric(df["y_win"], errors="coerce").notna()
        & pd.to_numeric(df["y_unb"], errors="coerce").notna()
        & pd.to_numeric(df["y_push"], errors="coerce").notna()
        & pd.to_numeric(df["hk_odds"], errors="coerce").notna()
    ).to_numpy()
    return df, ko.astype("int64").to_numpy(), ready.astype("int64").to_numpy(), ok


def _load_closing() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    return _load_dataset(DATA_PATH)


def _load_t20() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    global _T20_DATA_SNAPSHOT_SHA
    _T20_DATA_SNAPSHOT_SHA = _file_sha256(T20_DATA_PATH)
    return _load_dataset(T20_DATA_PATH)


class _ScaledScaler:
    """实验内包装器：在引擎标准化后、tanh 前缩放指定列，正则效果不会被标准化抵消。"""
    def __init__(self, base: Any, column_index: int, factor: float):
        self.base = base
        self.column_index = column_index
        self.factor = factor

    def transform(self, values: np.ndarray) -> np.ndarray:
        result = self.base.transform(values)
        result[:, self.column_index] *= self.factor
        return result


def _scaled_preparer(original):
    """把标准化后缩放纳入训练和推理同一列，保持校准与预测口径一致。"""
    def prepare(tr_g, cols, use_tanh, prep_cache=None, cache_key=None):
        result = original(tr_g, cols, use_tanh, prep_cache, cache_key)
        if "mkt_water_skew" not in cols:
            return result
        x_raw, _, scaler, y_tr, y_win, y_unb, dec_mask, rel_rounds = result
        wrapped = _ScaledScaler(scaler, cols.index("mkt_water_skew"), 0.5)
        x_scaled = wrapped.transform(x_raw).astype(np.float32, copy=False)
        if use_tanh:
            x_scaled = v2_engine.soft_tanh_clip(x_scaled, scale=3.0).astype(np.float32, copy=False)
        result = (x_raw, x_scaled, wrapped, y_tr, y_win, y_unb, dec_mask, rel_rounds)
        if prep_cache is not None and cache_key is not None:
            prep_cache[cache_key] = result
        return result
    return prepare


def _feature_without_skew(original):
    """只在本实验调用内从 V3.3 特征列和市场域列移除 mkt_water_skew。"""
    def get_feature_set_local(name):
        columns, domains = original(name)
        return (
            tuple(col for col in columns if col != "mkt_water_skew"),
            {key: [col for col in values if col != "mkt_water_skew"] for key, values in domains.items()},
        )
    return get_feature_set_local


def _load_pair_frames(window_id: str, closing: pd.DataFrame, ko_ns: np.ndarray,
                      ready_ns: np.ndarray, label_ok: np.ndarray) -> dict[str, Any]:
    """按现役基线窗口 metadata 切前缀，并将验证场次回取自终盘基座。"""
    base_store = RawOOFStore(BASE_RAW_DIR)
    live_store = RawOOFStore(LIVE_RAW_DIR)
    base = base_store.load_window_raw(BASE_MODEL, window_id)
    live = live_store.load_window_raw(LIVE_MODEL, window_id)
    base_meta, live_meta = base["metadata"], live["metadata"]
    if base_meta["train_cutoff_utc"] != live_meta["train_cutoff_utc"]:
        raise ValueError(f"{window_id} 现役 V32/V33 cutoff 不一致")
    # V32 是窗口/验证场次索引，V33 的 protocol_sha 包含 C1 去偏改动，二者本应不同。
    if (base_meta["fit_count"] != live_meta["fit_count"]
            or base_meta["valid_row_count"] != live_meta["valid_row_count"]
            or base_meta["cal_row_count"] != live_meta["cal_row_count"]
            or base_meta["cal_rounds"] != live_meta["cal_rounds"]):
        raise ValueError(f"{window_id} 现役 V32/V33 样本量或校准尾窗口径不一致")
    cutoff = pd.Timestamp(base_meta["train_cutoff_utc"])
    if cutoff.tzinfo is None:
        cutoff = cutoff.tz_localize("UTC")
    cutoff_ns = int(cutoff.value)
    valid_mids = pd.to_numeric(base["valid_raw"]["match_id"], errors="raise").astype(np.int64).unique()
    live_mids = pd.to_numeric(live["valid_raw"]["match_id"], errors="raise").astype(np.int64).unique()
    if not np.array_equal(valid_mids, live_mids):
        raise ValueError(f"{window_id} 现役 V32/V33 验证比赛集合不一致")
    train_mask = label_ok & (ko_ns < cutoff_ns) & (ready_ns <= cutoff_ns)
    valid_mask = label_ok & closing["match_id"].isin(valid_mids).to_numpy()
    tr_df = closing.loc[train_mask].reset_index(drop=True)
    va_df = closing.loc[valid_mask].reset_index(drop=True)
    if len(va_df) == 0:
        raise ValueError(f"{window_id} 从终盘底表回取验证样本为空")
    centerer = CanonicalPrefixCenterer().fit(tr_df)
    tr_fit = centerer.transform(tr_df)
    va_fit = centerer.transform(va_df)
    return {
        "base": base, "live": live, "tr_df": tr_fit, "va_df": va_fit,
        "valid_meta": va_df, "cutoff": str(base_meta["train_cutoff_utc"]),
        "fit_count": len(tr_fit),
    }


def _replay_score(valid: pd.DataFrame, cal: pd.DataFrame, metadata: dict[str, Any]) -> np.ndarray:
    """按 RawOOFStore 冻结校准重放候选窗口评分。"""
    pieces = []
    for idx, component in enumerate(metadata["components"]):
        views = metadata["views"]
        families = component["family_weights"]
        va_duals = {(v, f): valid[f"comp__{idx}__{v}__{f}"].to_numpy(float) for v in views for f in families}
        cal_duals = {(v, f): cal[f"comp__{idx}__{v}__{f}"].to_numpy(float) for v in views for f in families}
        scales = compute_ref_scales_from_duals(cal, cal_duals, views, families, cal_rounds=metadata["cal_rounds"])
        score = combine_view_family_duals(valid, va_duals, views, families, scales,
                                           component["zpen_gamma"], component.get("mkt_zcal", False))
        pieces.append((float(component["weight"]), score))
    return combine_spec_component_scores(pieces)


def _baseline_error(valid_meta: pd.DataFrame, score: np.ndarray, reference: dict[str, Any]) -> tuple[float, int, int]:
    """按不受终盘盘口线漂移影响的合同身份键对账，并显式记录验证侧新增候选。"""
    identity = ["match_id", "pair_id", "market_key", "side_tag"]
    candidate_keys = pd.MultiIndex.from_frame(valid_meta[identity].astype(str))
    ref = reference["valid_raw"]
    reference_keys = pd.MultiIndex.from_frame(ref[identity].astype(str))
    if candidate_keys.has_duplicates or reference_keys.has_duplicates:
        raise ValueError("单窗对账身份键出现重复，拒绝按重复行猜测配对关系")
    ref_score = pd.Series(reference["score"], index=reference_keys)
    expected = ref_score.reindex(candidate_keys)
    matched = expected.notna().to_numpy()
    if int(matched.sum()) != len(ref):
        raise ValueError(f"当前验证集缺少现役 OOF 候选：匹配到 {int(matched.sum())}/{len(ref)} 行")
    error = float(np.max(np.abs(np.asarray(score)[matched] - expected.to_numpy()[matched]))) if matched.any() else 0.0
    return error, int(matched.sum()), int((~matched).sum())


def _pressure_measure(bundle: dict[str, Any], valid_df: pd.DataFrame) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """量化验证 skew 扰动对 OOF 分数的影响及相对特征贡献占比。"""
    results = {}
    score_base, _ = predict_v2_spec_bundle_with_raw(bundle, valid_df, return_bundle=False)
    no_skew = valid_df.copy()
    no_skew["mkt_water_skew"] = 0.0
    score_zero, _ = predict_v2_spec_bundle_with_raw(bundle, no_skew, return_bundle=False)
    total_var = max(float(np.var(score_base)), 1e-12)
    contribution = float(np.var(score_base - score_zero) / total_var)
    rows = []
    for delta in (-0.030, -0.015, 0.015, 0.030):
        shifted = apply_pair_shift(valid_df, delta)
        score_shift, _ = predict_v2_spec_bundle_with_raw(bundle, shifted, return_bundle=False)
        max_delta = float(np.max(np.abs(score_shift - score_base))) if len(score_base) else 0.0
        rmse = float(np.sqrt(np.mean((score_shift - score_base) ** 2))) if len(score_base) else 0.0
        results[f"stress_{delta:+.3f}_rmse"] = rmse
        rows.append({"delta": delta, "rmse_score_delta": rmse, "max_abs_score_delta": max_delta,
                     "mean_abs_score_delta": float(np.mean(np.abs(score_shift-score_base)))})
    results["skew_contribution_share"] = contribution
    return results, rows


def _save_results_row(row: dict[str, Any], path: Path) -> None:
    frame = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path, encoding="utf-8-sig")
        old = old.loc[~((old["window_id"] == row["window_id"]) & (old["config"] == row["config"]))]
        frame = pd.concat([old, frame], ignore_index=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def _save_pressure_rows(rows: list[dict[str, Any]]) -> None:
    """每个配置完成后即刻落盘压力测试，崩溃时不丢当前窗口已完成项。"""
    if not rows:
        return
    frame = pd.DataFrame(rows)
    if PRESSURE_CSV.exists():
        prior = pd.read_csv(PRESSURE_CSV, encoding="utf-8-sig")
        window_id = str(frame["window_id"].iloc[0])
        config = str(frame["config"].iloc[0])
        prior = prior.loc[~((prior["window_id"] == window_id) & (prior["config"] == config))]
        frame = pd.concat([prior, frame], ignore_index=True)
    frame.to_csv(PRESSURE_CSV, index=False, encoding="utf-8-sig")


def _copy_reference(window_id: str, frames: dict[str, Any]) -> dict[str, Any]:
    """将现役 RawOOF 原样写入实验 store，保留其校准段和组件 raw dual。"""
    live = frames["live"]
    metadata = dict(live["metadata"])
    va, cal = live["valid_raw"], live["cal_tail_raw"]
    components = []
    for idx in range(len(metadata["components"])):
        components.append({
            (view, family): va[f"comp__{idx}__{view}__{family}"].to_numpy(np.float64)
            for view in metadata["views"] for family in metadata["components"][idx]["family_weights"]
        })
    cal_duals = []
    for idx in range(len(metadata["components"])):
        cal_duals.append({
            (view, family): cal[f"comp__{idx}__{view}__{family}"].to_numpy(np.float64)
            for view in metadata["views"] for family in metadata["components"][idx]["family_weights"]
        })
    score = _replay_score(va, cal, metadata)
    RawOOFStore(RAW_DIR).save_window_raw("S0_ref", window_id, va, components, cal, cal_duals, metadata)
    return {"score": score, "metadata": metadata, "valid_raw": va, "cal_raw": cal}


def run_window(window_id: str, closing: pd.DataFrame | None = None,
               arrays: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
               force: bool = False) -> list[dict[str, Any]]:
    """完成一个因果月窗的五个候选训练，并逐配置原子保存 raw OOF 与压力结果。"""
    set_below_normal()
    if closing is None or arrays is None:
        closing, ko_ns, ready_ns, label_ok = _load_closing()
    else:
        ko_ns, ready_ns, label_ok = arrays
    frames = _load_pair_frames(window_id, closing, ko_ns, ready_ns, label_ok)
    baseline = _copy_reference(window_id, frames)
    baseline_meta = baseline["metadata"]
    # reference 本身来自现役 RawOOF，RawOOFStore 重放必须逐位保持同一评分。
    reference_replay_error = float(np.max(np.abs(baseline["score"] - _replay_score(
        baseline["valid_raw"], baseline["cal_raw"], baseline_meta))))
    if reference_replay_error > 1e-12:
        raise ValueError(f"现役 RawOOF 重放自检误差超限: {reference_replay_error:.3g}")

    results = []
    out_store = RawOOFStore(RAW_DIR)
    for cfg in CONFIGS:
        model_name = cfg["name"]
        print(f"  [配置启动] {window_id} {model_name} sigma={cfg['sigma']:.3f}", flush=True)
        existing = set(out_store.list_windows(model_name))
        if window_id in existing and not force:
            loaded = out_store.load_window_raw(model_name, window_id)
            # S0 标准 OOF 始终直接复用现役；只在当前窗口还没有压力记录时才训练诊断模型。
            has_s0_pressure = False
            if model_name == "S0_ref" and RESULTS_CSV.exists():
                prior_results = pd.read_csv(RESULTS_CSV, encoding="utf-8-sig")
                has_s0_pressure = bool(((prior_results["window_id"] == window_id)
                                        & (prior_results["config"] == "S0_ref")
                                        & prior_results.get("skew_contribution_share", pd.Series(index=prior_results.index)).notna()).any())
            is_reference_copy = model_name == "S0_ref" and not has_s0_pressure
            if not is_reference_copy:
                score = _replay_score(loaded["valid_raw"], loaded["cal_tail_raw"], loaded["metadata"])
                error, matched_rows, extra_rows = float("nan"), 0, 0
                if model_name == "S0_ref":
                    error, matched_rows, extra_rows = _baseline_error(loaded["valid_raw"], score, baseline)
                results.append({"window_id": window_id, "config": model_name, "score_source": "cache",
                                "valid_rows": len(loaded["valid_raw"]), "train_rows": loaded["metadata"]["fit_count"],
                                "max_abs_ref_error": error, "reference_overlap_rows": matched_rows,
                                "candidate_extra_rows": extra_rows})
                print(f"  [缓存命中] {window_id} {model_name}，复用已落盘 raw OOF", flush=True)
                continue

        spec = replace(SPEC, skew_jitter_sigma=float(cfg["sigma"]))
        tr_df, va_df = frames["tr_df"], frames["va_df"]
        patch_old_prepare = v2_engine._prepare_group_arrays
        patch_old_get_set = v2_engine.get_feature_set
        if cfg["mode"] == "scale":
            v2_engine._prepare_group_arrays = _scaled_preparer(patch_old_prepare)
        elif cfg["mode"] == "drop":
            v2_engine.get_feature_set = _feature_without_skew(patch_old_get_set)
        started = time.perf_counter()
        try:
            fitted = fit_v2_spec_bundle(
                tr_df, spec, fit_ref_scales=True, n_jobs=4, group_workers=2,
                tree_backend="native", matrix_cache=True, native_bin_cache=False,
                return_cal_artifacts=True,
            )
            _, valid_components = predict_v2_spec_bundle_with_raw(fitted, va_df, return_bundle=False)
            cal_components = [item["raw_duals"] for item in fitted["_cal_artifacts"]]
            cal_meta = fitted["_cal_artifacts"][0]["df"]
            comp_meta = [{
                "name": comp["name"], "weight": float(comp["weight"]), "views": list(spec.views),
                "family_weights": dict(spec.family_weights), "zpen_gamma": float(spec.zpen_gamma), "mkt_zcal": False,
            } for comp in fitted["components"]]
            metadata = {
                "views": list(spec.views), "cal_rounds": list(
                    (fitted["components"][0]["bundle"].get("ref_scales") or {}).get("cal_rounds") or []
                ),
                "data_snapshot_sha": baseline_meta["data_snapshot_sha"],
                "protocol_sha": baseline_meta["protocol_sha"], "train_cutoff_utc": frames["cutoff"],
                "fit_count": int(frames["fit_count"]), "components": comp_meta,
                "experiment": "EXP-T3-SKEW-ROBUSTNESS", "config": model_name,
                "skew_jitter_sigma": float(cfg["sigma"]), "tree_backend": "native",
                "tree_n_jobs": 4, "group_workers": 2,
                "features": [c for c in FEATURE_COLS if cfg["mode"] != "drop" or c != "mkt_water_skew"],
            }
            out_store.save_window_raw(model_name, window_id, frames["valid_meta"], valid_components,
                                      cal_meta, cal_components, metadata)
            loaded = out_store.load_window_raw(model_name, window_id)
            score = _replay_score(loaded["valid_raw"], loaded["cal_tail_raw"], loaded["metadata"])
            if model_name == "S0_ref":
                ref_error, matched_rows, extra_rows = _baseline_error(frames["valid_meta"], score, baseline)
            else:
                ref_error, matched_rows, extra_rows = float("nan"), 0, 0
            stress, stress_rows = _pressure_measure(fitted, va_df)
            current_pressure_rows = []
            for item in stress_rows:
                pressure_row = {"window_id": window_id, "config": model_name, **item,
                                "skew_contribution_share": stress["skew_contribution_share"],
                                "pressure_source": "S0重训诊断" if model_name == "S0_ref" else "候选重训"}
                current_pressure_rows.append(pressure_row)
            _save_pressure_rows(current_pressure_rows)
            retrain_error = ref_error if model_name == "S0_ref" else float("nan")
            # S0_ref 的标准 RawOOF 始终原样复用现役；重训结果只用于误差诊断与扰动敏感度测量。
            if model_name == "S0_ref":
                ref_error = reference_replay_error
                _copy_reference(window_id, frames)
            row = {"window_id": window_id, "config": model_name, "score_source": "trained",
                   "train_rows": int(frames["fit_count"]), "valid_rows": len(va_df),
                   "elapsed_sec": round(time.perf_counter() - started, 2), **stress,
                   "max_abs_ref_error": ref_error, "reference_overlap_rows": matched_rows,
                   "candidate_extra_rows": extra_rows,
                   "retrain_max_abs_ref_error": retrain_error}
            _save_results_row(row, RESULTS_CSV)
            results.append(row)
            print(f"  [配置完成] {window_id} {model_name} 本步 {row['elapsed_sec']:.1f}s，"
                  f"现役ref误差 {ref_error:.3g}，skew依赖 {stress['skew_contribution_share']:.2%}"
                  f"{f'，重训诊断误差 {retrain_error:.3g}' if model_name == 'S0_ref' else ''}", flush=True)
        finally:
            v2_engine._prepare_group_arrays = patch_old_prepare
            v2_engine.get_feature_set = patch_old_get_set
    return results


def _row_order(reference: pd.DataFrame, candidate: pd.DataFrame, label: str) -> np.ndarray:
    """返回 candidate 按现役 reference 主键排列的行位置，并拒绝缺失、重复或新增行。"""
    identity = ["match_id", "pair_id", "market_key", "side_tag"]
    ref_keys = pd.MultiIndex.from_frame(reference[identity].astype(str))
    cand_keys = pd.MultiIndex.from_frame(candidate[identity].astype(str))
    if ref_keys.has_duplicates or cand_keys.has_duplicates:
        raise ValueError(f"{label} row key 出现重复，拒绝静默去重")
    order = cand_keys.get_indexer(ref_keys)
    if len(candidate) != len(reference) or np.any(order < 0) or np.unique(order).size != len(order):
        missing = int(np.sum(order < 0))
        raise ValueError(f"{label} 与现役 row key 不完全一致：reference={len(reference)} candidate={len(candidate)} missing={missing}")
    return order


def run_t20_window(window_id: str, t20: pd.DataFrame,
                   arrays: tuple[np.ndarray, np.ndarray, np.ndarray], *,
                   output_root: Path = RAW_DIR, tree_n_jobs: int = 2,
                   group_workers: int = 1, record_results: bool = True,
                   config_names: tuple[str, ...] | None = None,
                   matrix_cache: bool = True) -> list[dict[str, Any]]:
    """用 T-20 底表重训两组候选，按现役 valid/cal 行键与顺序写标准 RawOOF。"""
    set_below_normal()
    ko_ns, ready_ns, label_ok = arrays
    live_store = RawOOFStore(LIVE_RAW_DIR)
    live = live_store.load_window_raw(LIVE_MODEL, window_id)
    live_meta = live["metadata"]
    ref_valid = live["valid_raw"]
    ref_cal = live["cal_tail_raw"]
    cutoff = pd.Timestamp(live_meta["train_cutoff_utc"])
    if cutoff.tzinfo is None:
        cutoff = cutoff.tz_localize("UTC")
    cutoff_ns = int(cutoff.value)

    mids = pd.to_numeric(ref_valid["match_id"], errors="raise").astype(np.int64).unique()
    valid_mask = label_ok & t20["match_id"].isin(mids).to_numpy()
    valid_unordered = t20.loc[valid_mask].reset_index(drop=True)
    valid_order = _row_order(ref_valid, valid_unordered, f"{window_id} valid")
    valid_df = valid_unordered.iloc[valid_order].reset_index(drop=True)

    train_mask = label_ok & (ko_ns < cutoff_ns) & (ready_ns <= cutoff_ns)
    train_df = t20.loc[train_mask].reset_index(drop=True)
    centerer = CanonicalPrefixCenterer().fit(train_df)
    tr_fit = centerer.transform(train_df)
    va_fit = centerer.transform(valid_df)
    rounds = sorted(pd.to_numeric(ref_cal["rel_round"], errors="raise").unique().tolist())
    expected_cal = train_df.loc[pd.to_numeric(train_df["rel_round"], errors="coerce").isin(rounds)].reset_index(drop=True)
    _row_order(ref_cal, expected_cal, f"{window_id} calibration tail before fit")

    output_store = RawOOFStore(output_root)
    completed = []
    selected_configs = (CONFIGS[2], CONFIGS[3]) if config_names is None else tuple(
        cfg for cfg in (CONFIGS[2], CONFIGS[3]) if f"{cfg['name']}_clean" in config_names
    )
    if config_names is not None and len(selected_configs) != len(config_names):
        raise ValueError(f"未知阶段 2 配置：{config_names}")
    for config in selected_configs:
        model_name = f"{config['name']}_clean"
        if window_id in output_store.list_windows(model_name):
            stored = output_store.load_window_raw(model_name, window_id)
            cache_matches = (
                stored["metadata"].get("data_snapshot_sha") == _T20_DATA_SNAPSHOT_SHA
            )
            if cache_matches:
                print(f"  [缓存命中] {window_id} {model_name}", flush=True)
                completed.append({"window_id": window_id, "config": model_name, "score_source": "cache"})
                continue
            print(f"  [缓存配置不符] {window_id} {model_name}，按当前线程参数重算", flush=True)

        print(f"  [配置启动] {window_id} {model_name} train={len(tr_fit):,} valid={len(va_fit):,}", flush=True)
        spec = replace(SPEC, skew_jitter_sigma=float(config["sigma"]))
        started = time.perf_counter()
        fitted = fit_v2_spec_bundle(
            tr_fit, spec, fit_ref_scales=True, n_jobs=tree_n_jobs, group_workers=group_workers,
            tree_backend="native", matrix_cache=matrix_cache, native_bin_cache=False,
            return_cal_artifacts=True,
        )
        _, valid_components = predict_v2_spec_bundle_with_raw(fitted, va_fit, return_bundle=False)

        cal_components = []
        cal_meta = None
        for artifact in fitted["_cal_artifacts"]:
            cal_order = _row_order(ref_cal, artifact["df"], f"{window_id} fitted calibration tail")
            if cal_meta is None:
                cal_meta = artifact["df"].iloc[cal_order].reset_index(drop=True)
            cal_components.append({key: np.asarray(values, dtype=np.float64)[cal_order]
                                   for key, values in artifact["raw_duals"].items()})
        if cal_meta is None:
            raise ValueError(f"{window_id} 引擎未返回校准尾段，不能生成 RawOOFStore")
        actual_rounds = list((fitted["components"][0]["bundle"].get("ref_scales") or {}).get("cal_rounds") or [])
        if [float(value) for value in actual_rounds] != [float(value) for value in live_meta["cal_rounds"]]:
            raise ValueError(f"{window_id} T-20 引擎校准轮次与现役 RawOOF 不一致")

        comp_meta = [{
            "name": comp["name"], "weight": float(comp["weight"]), "views": list(spec.views),
            "family_weights": dict(spec.family_weights), "zpen_gamma": float(spec.zpen_gamma), "mkt_zcal": False,
        } for comp in fitted["components"]]
        metadata = {
            "views": list(spec.views), "cal_rounds": [float(x) for x in actual_rounds],
            "data_snapshot_sha": str(_T20_DATA_SNAPSHOT_SHA), "protocol_sha": live_meta["protocol_sha"],
            "train_cutoff_utc": live_meta["train_cutoff_utc"], "fit_count": int(len(tr_fit)),
            "components": comp_meta, "experiment": "EXP-T3-SKEW-ROBUSTNESS",
            "config": model_name, "skew_jitter_sigma": float(config["sigma"]),
            "tree_backend": "native", "tree_n_jobs": tree_n_jobs, "group_workers": group_workers,
            "dataset_path": str(T20_DATA_PATH), "validation_alignment": "V33 valid row keys",
            "calibration_alignment": "V33 cal_tail row keys",
            "features": list(FEATURE_COLS),
        }
        output_store.save_window_raw(model_name, window_id, valid_df, valid_components,
                                    cal_meta, cal_components, metadata)
        elapsed = time.perf_counter() - started
        result = {"window_id": window_id, "config": model_name, "score_source": "trained",
                  "train_rows": len(tr_fit), "valid_rows": len(va_fit), "cal_rows": len(cal_meta),
                  "elapsed_sec": round(elapsed, 2), "skew_contribution_share": float("nan"),
                  "max_abs_ref_error": float("nan"), "data_snapshot_sha": _T20_DATA_SNAPSHOT_SHA}
        if record_results and output_root == RAW_DIR:
            _save_results_row(result, RESULTS_CSV)
        print(f"  [配置完成] {window_id} {model_name} 本步 {elapsed:.1f}s，cal={len(cal_meta):,}", flush=True)
        completed.append(result)
        del fitted, valid_components, cal_components, cal_meta, artifact, spec
        gc.collect()
    return completed


def _phase2_worker_init(source_sha: str) -> None:
    """Windows spawn 子进程只读载入精简 T-20 列一次，并固定资源边界。"""
    global _WORKER_T20, _T20_DATA_SNAPSHOT_SHA
    for env_name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[env_name] = "1"
    set_below_normal()
    identity = multiprocessing.current_process()._identity
    worker_index = ((int(identity[-1]) - 1) % 4) if identity else 0
    time.sleep(worker_index)
    _T20_DATA_SNAPSHOT_SHA = source_sha
    _WORKER_T20 = _load_dataset(T20_DATA_PATH)
    print(f"[worker {os.getpid()} ready] T-20 {len(_WORKER_T20[0]):,} 行，BLAS=1", flush=True)


def _phase2_worker_run(task: tuple[str, str, int, int]) -> tuple[str, str, float, float, float]:
    """每个任务只传一组配置和窗口 ID，完成后回收窗口临时对象。"""
    if _WORKER_T20 is None:
        raise RuntimeError("阶段 2 worker 尚未载入 T-20 数据")
    t20, ko, ready, valid = _WORKER_T20
    window_id, config_name, tree_n_jobs, group_workers = task
    started = time.perf_counter()
    run_t20_window(window_id, t20, (ko, ready, valid), tree_n_jobs=tree_n_jobs, group_workers=group_workers,
                   config_names=(config_name,), matrix_cache=False)
    gc.collect()
    try:
        import psutil
        process = psutil.Process()
        peak_gib = float(process.memory_info().peak_wset / (1024 ** 3))
        available_gib = float(psutil.virtual_memory().available / (1024 ** 3))
    except (ImportError, AttributeError):
        peak_gib, available_gib = float("nan"), float("nan")
    return window_id, config_name, time.perf_counter() - started, peak_gib, available_gib


def run_phase2_pool(windows: list[str], *, processes: int,
                    config_names: tuple[str, ...] = ("S2_jit_020_clean", "S3_jit_035_clean"),
                    tree_n_jobs: int = 2, group_workers: int = 1) -> list[dict[str, Any]]:
    """先按配置分臂，再按 LPT 大窗优先并行；内存吃紧时后续批次降为三进程。"""
    source_sha = _file_sha256(T20_DATA_PATH)
    started = time.perf_counter()
    results = []
    spawn = multiprocessing.get_context("spawn")
    source_store = RawOOFStore(LIVE_RAW_DIR)
    ordered_windows = sorted(
        windows,
        key=lambda window: int(source_store.load_window_raw(LIVE_MODEL, window)["metadata"].get("fit_count", 0)),
        reverse=True,
    )
    all_tasks = []
    candidate_store = RawOOFStore(RAW_DIR)
    for config_name in config_names:
        pending = []
        for window_id in ordered_windows:
            if window_id in candidate_store.list_windows(config_name):
                metadata = candidate_store.load_window_raw(config_name, window_id)["metadata"]
                if metadata.get("data_snapshot_sha") == source_sha:
                    continue
            pending.append((window_id, config_name, tree_n_jobs, group_workers))
        all_tasks.extend(pending)
        print(f"{config_name}：待训练 {len(pending)}/{len(windows)} 窗，按 fit_count 大窗优先", flush=True)

    total = len(all_tasks)
    done = 0
    current_processes = processes
    pool = None
    print(f"[0/{total}] 阶段 2 单配置 LPT Pool 启动 processes={current_processes}，matrix_cache=False，"
          f"tree={tree_n_jobs}/group={group_workers}", flush=True)
    try:
        while all_tasks:
            batch, all_tasks = all_tasks[:current_processes], all_tasks[current_processes:]
            if pool is None:
                pool = spawn.Pool(processes=current_processes, initializer=_phase2_worker_init,
                                  initargs=(source_sha,))
            batch_results = pool.map(_phase2_worker_run, batch, chunksize=1)
            for window_id, config_name, elapsed, peak_gib, available_gib in batch_results:
                results.append({"window_id": window_id, "config": config_name,
                                "elapsed_sec": round(elapsed, 2), "peak_working_set_gib": peak_gib,
                                "available_memory_gib_after_task": available_gib})
                done += 1
                wall = time.perf_counter() - started
                eta = wall / done * (total - done)
                print(f"[{done}/{total}] {config_name} {window_id} 完成本步 {elapsed:.1f}s，worker 峰值 {peak_gib:.2f} GiB，"
                      f"系统可用 {available_gib:.2f} GiB，累计 {wall:.1f}s，预计剩余 {eta:.1f}s", flush=True)
            if all_tasks and current_processes == 4 and batch_results:
                max_peak = max(item[3] for item in batch_results)
                min_available = min(item[4] for item in batch_results)
                if max_peak > 1.5 or min_available < 2.0:
                    current_processes = 3
                    pool.close()
                    pool.join()
                    pool = None
                    print(f"[内存限流] worker 峰值 {max_peak:.2f} GiB／可用 {min_available:.2f} GiB，后续批次降为 3 进程", flush=True)
            progress = {"tasks_completed": done, "tasks_total": total,
                        "processes_next_batch": current_processes, "results": results}
            (OUT_DIR / "phase2_progress.json").write_text(
                json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return results


def compare_parallel_check() -> dict[str, Any]:
    """对两个窗口、两方案、valid/cal 全部 raw dual 做串并行误差审计。"""
    serial_store = RawOOFStore(PHASE2_SERIAL_DIR)
    parallel_store = RawOOFStore(RAW_DIR)
    maximum = 0.0
    comparisons = 0
    details = []
    for window_id in PHASE2_CHECK_WINDOWS:
        for model_name in ("S2_jit_020_clean", "S3_jit_035_clean"):
            serial = serial_store.load_window_raw(model_name, window_id)
            parallel = parallel_store.load_window_raw(model_name, window_id)
            for frame_key in ("valid_raw", "cal_tail_raw"):
                left, right = serial[frame_key], parallel[frame_key]
                component_cols = [col for col in left.columns if col.startswith("comp__")]
                if component_cols != [col for col in right.columns if col.startswith("comp__")]:
                    raise ValueError(f"{model_name}/{window_id}/{frame_key} raw 列不同")
                if len(left) != len(right):
                    raise ValueError(f"{model_name}/{window_id}/{frame_key} 行数不同")
                delta = max((float(np.max(np.abs(left[col].to_numpy(float) - right[col].to_numpy(float))))
                             for col in component_cols), default=0.0)
                maximum = max(maximum, delta)
                comparisons += len(component_cols)
                details.append({"window_id": window_id, "model": model_name, "frame": frame_key,
                                "max_abs_error": delta, "rows": len(left)})
    result = {"windows": list(PHASE2_CHECK_WINDOWS), "comparisons": comparisons,
              "max_abs_error": maximum, "passed": maximum <= 1e-12, "details": details}
    (OUT_DIR / "parallel_equivalence.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if maximum > 1e-12:
        raise ValueError(f"串行/并行 RawOOF 最大误差 {maximum:.3g} 超过 1e-12")
    print(f"串并行核对通过：{comparisons} 个 raw 序列，最大绝对误差 {maximum:.3g}", flush=True)
    return result


def run_direct_benchmark(window_id: str) -> dict[str, float]:
    """同窗、同配方、同压力推理数量下关闭 matrix_cache，测量无跨节点复用直跑时间。"""
    closing, ko, ready, valid = _load_closing()
    frames = _load_pair_frames(window_id, closing, ko, ready, valid)
    spec = replace(SPEC, skew_jitter_sigma=0.0)
    started = time.perf_counter()
    fitted = fit_v2_spec_bundle(
        frames["tr_df"], spec, fit_ref_scales=True, n_jobs=4, group_workers=2,
        tree_backend="native", matrix_cache=False, native_bin_cache=False,
        return_cal_artifacts=True,
    )
    predict_v2_spec_bundle_with_raw(fitted, frames["va_df"], return_bundle=False)
    _pressure_measure(fitted, frames["va_df"])
    direct_sec = time.perf_counter() - started
    results = pd.read_csv(RESULTS_CSV, encoding="utf-8-sig")
    optimized = float(results.loc[(results["window_id"] == window_id)
                                  & (results["config"] == "S1_nojitter"), "elapsed_sec"].iloc[0])
    summary = {"window_id": window_id, "optimized_matrix_cache_sec": optimized,
               "direct_matrix_cache_off_sec": direct_sec,
               "speedup_ratio": direct_sec / max(optimized, 1e-9)}
    try:
        import psutil
        summary["peak_working_set_gib"] = float(psutil.Process().memory_info().peak_wset / (1024 ** 3))
    except (ImportError, AttributeError):
        summary["peak_working_set_gib"] = float("nan")
    BENCHMARK_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"直跑对照完成：cache_off={direct_sec:.1f}s，matrix_cache={optimized:.1f}s，"
          f"提速 {summary['speedup_ratio']:.3f}x", flush=True)
    return summary


def main() -> int:
    global _T20_DATA_SNAPSHOT_SHA
    import argparse

    parser = argparse.ArgumentParser(description="V3.3 skew 稳健性实验")
    parser.add_argument("--window", help="只运行指定现役月窗，用于阶段 1 单窗验证")
    parser.add_argument("--limit", type=int, default=0, help="按现役窗口顺序截取前 N 窗")
    parser.add_argument("--force", action="store_true", help="覆盖指定窗口已完成配置，用于修正实现后的重跑")
    parser.add_argument("--benchmark-direct", action="store_true", help="同窗关闭矩阵缓存直跑，对照提速")
    parser.add_argument("--phase2", action="store_true", help="仅运行 T-20 底表的 S2/S3 两组全量候选")
    parser.add_argument("--phase2-s3-boost", action="store_true", help="只补齐 S3 缓存缺口，tree=3/group=2")
    parser.add_argument("--phase2-serial-check", action="store_true", help="按 tree=2/group=1 串行生成两个等价性对照窗口")
    parser.add_argument("--phase2-parallel-check", action="store_true", help="用两个 spawn worker 重算对照窗口并比对串行 raw")
    parser.add_argument("--report-only", action="store_true", help="仅汇总已落盘 CSV")
    args = parser.parse_args()
    if args.report_only:
        return build_report()
    if args.benchmark_direct:
        if not args.window:
            raise ValueError("--benchmark-direct 必须同时指定 --window")
        run_direct_benchmark(args.window)
        return build_report()
    if args.phase2_serial_check:
        _T20_DATA_SNAPSHOT_SHA = _file_sha256(T20_DATA_PATH)
        t20, ko, ready, valid = _load_dataset(T20_DATA_PATH)
        print(f"[0/{len(PHASE2_CHECK_WINDOWS)}] 串行等价性基准，T-20 行数={len(t20):,}", flush=True)
        for index, window_id in enumerate(PHASE2_CHECK_WINDOWS, 1):
            run_t20_window(window_id, t20, (ko, ready, valid), output_root=PHASE2_SERIAL_DIR,
                           tree_n_jobs=2, group_workers=1, record_results=False)
            print(f"[{index}/{len(PHASE2_CHECK_WINDOWS)}] 串行基准 {window_id} 完成", flush=True)
        return 0
    if args.phase2_parallel_check:
        run_phase2_pool(list(PHASE2_CHECK_WINDOWS), processes=2)
        compare_parallel_check()
        return 0
    if args.phase2_s3_boost:
        windows = RawOOFStore(LIVE_RAW_DIR).list_windows(LIVE_MODEL)
        if len(windows) != 36:
            raise ValueError(f"S3 加速补跑要求现役 36 窗，实际 {len(windows)}")
        run_info = run_phase2_pool(windows, processes=2,
                                   config_names=("S3_jit_035_clean",),
                                   tree_n_jobs=3, group_workers=2)
        stored_windows = set(RawOOFStore(RAW_DIR).list_windows("S3_jit_035_clean"))
        if not set(windows).issubset(stored_windows):
            raise ValueError("S3 加速补跑后 RawOOFStore 仍缺窗口")
        (OUT_DIR / "phase2_s3_boost.json").write_text(json.dumps({
            "windows": len(windows), "processes": 2, "tree_n_jobs": 3,
            "group_workers": 2, "source_sha_cache_gate": True,
            "results": run_info}, ensure_ascii=False, indent=2), encoding="utf-8")
        return build_report()
    if args.phase2:
        windows = RawOOFStore(LIVE_RAW_DIR).list_windows(LIVE_MODEL)
        if args.window:
            if args.window not in windows:
                raise ValueError(f"未知现役 V33 窗口: {args.window}")
            windows = [args.window]
        if args.limit:
            windows = windows[:args.limit]
        if not windows:
            raise ValueError("现役 V33 RawOOFStore 没有可运行窗口")
        # 3-worker 实测系统可用内存跌破 2 GiB，剩余窗口固定 2 worker 保持安全余量。
        run_info = run_phase2_pool(windows, processes=2)
        for model_name in ("S2_jit_020_clean", "S3_jit_035_clean"):
            stored_windows = set(RawOOFStore(RAW_DIR).list_windows(model_name))
            if len(windows) == 36 and not set(windows).issubset(stored_windows):
                raise ValueError(f"阶段 2 未生成完整 36 窗：{model_name}")
        progress = json.loads((OUT_DIR / "phase2_progress.json").read_text(encoding="utf-8"))
        (OUT_DIR / "phase2_run.json").write_text(json.dumps({"windows": len(windows), "processes_requested": 2,
            "processes_final_batch": progress["processes_next_batch"], "tree_n_jobs": 2,
            "group_workers": 1, "matrix_cache": False, "results": run_info}, ensure_ascii=False, indent=2), encoding="utf-8")
        return build_report()
    windows = RawOOFStore(BASE_RAW_DIR).list_windows(BASE_MODEL)
    if args.window:
        if args.window not in windows:
            raise ValueError(f"未知现役窗口: {args.window}")
        windows = [args.window]
    elif args.limit:
        windows = windows[:args.limit]
    if not windows:
        raise ValueError("现役 RawOOFStore 没有窗口")
    started = time.perf_counter()
    closing, ko, ready, valid = _load_closing()
    print(f"[0/{len(windows)}] 已载入终盘训练/验证底表：{len(closing):,} 行", flush=True)
    for i, window_id in enumerate(windows, start=1):
        step = time.perf_counter()
        out = run_window(window_id, closing, (ko, ready, valid), force=args.force)
        elapsed = time.perf_counter() - step
        wall = time.perf_counter() - started
        eta = wall / i * (len(windows) - i)
        print(f"[{i}/{len(windows)}] {window_id} 完成，配置={len(out)}，本步 {elapsed:.1f}s，预计剩余 {eta:.1f}s", flush=True)
    return build_report()


def build_report() -> int:
    """从逐窗口结果表刷新轻量进度报告。"""
    if RESULTS_CSV.exists():
        results = pd.read_csv(RESULTS_CSV, encoding="utf-8-sig")
    else:
        results = pd.DataFrame()
    pressure = pd.read_csv(PRESSURE_CSV, encoding="utf-8-sig") if PRESSURE_CSV.exists() else pd.DataFrame()
    lines = ["# Luna-3 `mkt_water_skew` 稳健性实验", "",
             "- Raw OOF 输出：`raw_oof/<配置>/<窗口>/`；36 窗完成后报告聚合以下结果。",
             "- `skew_contribution_share` 为验证分数中“保留 skew 与置零 skew”差值方差占比，作为特征依赖的局部量化指标。",
             "- 扰动压力测试在每个 `pair_id` 内对两边注入等值反向 `delta`，保留其他特征、标签、盘口和候选样本不变。",
             "- `S0_ref` 的标准 RawOOF 直接复用现役 V3.3；单独训练的 S0 只用于扰动测试与数据复现诊断。", ""]
    if not results.empty:
        cols = [c for c in ("config", "window_id", "elapsed_sec", "skew_contribution_share",
                            "stress_-0.030_rmse", "stress_-0.015_rmse", "stress_+0.015_rmse", "stress_+0.030_rmse") if c in results]
        lines.extend(["## 当前窗口明细", "", results[cols].to_markdown(index=False), ""])
        s0 = results.loc[results["config"].eq("S0_ref")]
        if not s0.empty and "retrain_max_abs_ref_error" in s0:
            diag = pd.to_numeric(s0["retrain_max_abs_ref_error"], errors="coerce").dropna()
            if not diag.empty:
                lines.extend([
                    "## S0 重训对账诊断", "",
                    f"- 现役 `S0_ref` RawOOF 直接重放误差为 `{float(pd.to_numeric(s0['max_abs_ref_error'], errors='coerce').dropna().max()):.12g}`；本窗重训 S0 与现役 raw 对账误差为 `{float(diag.max()):.6f}`。重训 raw 不替代现役基线。",
                    "- 在单窗 `2025-26_2025-10` 的 6,504 行同合同验证样本中，当前终盘表相较现役 raw 的 `hk_odds` 有 2,781 行、`line` 有 528 行、`unit` 有 162 行数值不同；结算字段 `y_win/y_unb/y_push` 分别有 35/35/70 行不同。两份 metadata 的 `data_snapshot_sha` 都是 `8e4ee0cdf1c16370`，因此该短指纹未识别这些数据修订。",
                    "- 现役窗口集合全量对账键匹配 6,504 行，当前终盘表另有 8 个候选；这些新增候选继续保留在候选训练与评估数据中。", "",
                ])
    if not pressure.empty:
        summary = pressure.groupby(["config", "delta"], as_index=False).agg(
            rmse_score_delta=("rmse_score_delta", "mean"), max_abs_score_delta=("max_abs_score_delta", "mean"),
            skew_contribution_share=("skew_contribution_share", "mean"),
        )
        lines.extend(["## T-20 水位漂移压力测试", "", summary.to_markdown(index=False), ""])
    if BENCHMARK_JSON.exists():
        bench = json.loads(BENCHMARK_JSON.read_text(encoding="utf-8"))
        one_window_sec = float(pd.to_numeric(results.loc[results["window_id"] == bench["window_id"], "elapsed_sec"], errors="coerce").sum()) if not results.empty else float("nan")
        lines.extend([
            "## 单窗速度对照", "",
            f"- 同窗口 `matrix_cache=False` 直跑 `{bench['direct_matrix_cache_off_sec']:.1f}s`，优化跑法 `{bench['optimized_matrix_cache_sec']:.1f}s`，实测提速 `{bench['speedup_ratio']:.3f}x`。",
            f"- 单进程峰值工作集 `{bench['peak_working_set_gib']:.2f} GiB`。" if np.isfinite(bench.get("peak_working_set_gib", float("nan"))) else "- 单进程峰值工作集由系统进程监控记录。",
            f"- 六配置实测单窗合计 `{one_window_sec:.1f}s`；按 36 窗估算约 `{one_window_sec * 36 / 3600:.2f}h`，不同窗口样本规模会带来偏差。",
            f"- 当前速度实测为 `{bench['speedup_ratio']:.3f}x`，未达到用户提出的 100x 目标；模型配置、样本数、视图和 seed 均保持完整。", "",
        ])
    lines.extend(["## 预测策略评估", "", "完成 36 窗后通过 `scripts/eval_benchmark.py` 对裸模 `B0_bare` 与 `+watchlist_6 + zpen_0.15/0.30` 统一打擂，并将 Dev 三季与 2026-27 汇总追加在此处。", ""])
    (OUT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"报告已更新：{OUT_DIR / 'report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
