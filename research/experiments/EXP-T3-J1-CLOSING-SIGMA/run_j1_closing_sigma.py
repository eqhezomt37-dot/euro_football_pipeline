"""J1 硬终盘水位抖动 sigma 初筛；所有任务按 (sigma, wid, seed) 原子缓存。"""
from __future__ import annotations

import os

# 必须在 numpy/pandas 导入前约束 BLAS/OpenMP，避免 worker 内线程数倍增。
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import gc
import hashlib
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
for _path in (str(ROOT), str(ROOT / "code"), str(Path(__file__).resolve().parent.parent / "EXP-V33-ODDS-SHIFT")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from model.configs import get_spec
from model.core.canonical_center import CanonicalPrefixCenterer
from model.core.feature_sets import get_feature_set
from model.core.raw_oof_store import RawOOFStore
from model.core.v2_engine import fit_v2_spec_bundle, predict_v2_spec_bundle_with_raw
import run_odds_shift_36w as base36

OUT_DIR = Path(__file__).resolve().parent
TMP_DIR = OUT_DIR / "tmp"
RAW_DIR = OUT_DIR / "raw_oof"
BASE_TMP = ROOT / "research/experiments/EXP-V33-ODDS-SHIFT/raw_oof_j1_tmp"
SIGMAS = (0.020, 0.035)
SEEDS_DEFAULT = (42,)
BASE_ARM = "J1_s008_seed42"
VIEWS_FAMILIES = base36.EQUAL_6FAM
_CTX: dict[str, Any] | None = None


def apply_antisym_skew_jitter(df: pd.DataFrame, *, sigma: float, rng: np.random.Generator) -> pd.DataFrame:
    """在每个 pair_id 的对偶行施加 +eps/-eps，保持组内水位和不变。"""
    out = df.copy()
    if sigma <= 0 or "mkt_water_skew" not in out:
        return out
    skew = pd.to_numeric(out["mkt_water_skew"], errors="coerce").to_numpy(dtype=np.float64, copy=True)
    finite = np.isfinite(skew)
    _, inverse = np.unique(out["pair_id"].to_numpy(), return_inverse=True)
    order = np.argsort(inverse, kind="mergesort")
    sorted_inverse = inverse[order]
    second = np.zeros(len(out), dtype=bool)
    second[order[1:]] = sorted_inverse[1:] == sorted_inverse[:-1]
    eps = rng.normal(0.0, sigma, size=int(inverse.max()) + 1)
    signed = np.where(second, -eps[inverse], eps[inverse])
    skew[finite] = np.clip(skew[finite] + signed[finite], -0.49, 0.49)
    out["mkt_water_skew"] = skew
    return out


def seed_for_task(wid: str, seed: int) -> int:
    digest = hashlib.sha256(f"J1_s{seed}_{wid}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def task_path(sigma: float, wid: str, seed: int) -> Path:
    prefix = f"J1_s{int(round(sigma * 1000)):03d}_seed{seed}"
    return TMP_DIR / prefix / f"{wid}__s{seed}.npz"


def task_is_done(sigma: float, wid: str, seed: int) -> bool:
    return task_path(sigma, wid, seed).is_file()


def _init_worker() -> None:
    global _CTX
    base36._set_below_normal_priority()
    # 始终锁死底层 BLAS/OpenMP 单线程，树模型线程数统一由 fit_v2_spec_bundle(n_jobs=...) 精确控制。
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    spec = get_spec(base36.SPEC_NAME)
    columns, _ = get_feature_set(spec.feature_set)
    _CTX = {"closing": base36._load_clean_dataset(base36.CLOSING_DS_PATH, columns, eval_seasons_only=False),
            "spec": spec}


def _load_window(wid: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    assert _CTX is not None
    closing = _CTX["closing"]
    l0 = RawOOFStore(base36.L0_RAW_DIR).load_window_raw(base36.L0_MODEL_NAME, wid)
    valid = l0["valid_raw"]
    cutoff = pd.Timestamp(l0["metadata"]["train_cutoff_utc"])
    if cutoff.tzinfo is None:
        cutoff = cutoff.tz_localize("UTC")
    cutoff_ns = int(cutoff.value)
    mids = pd.to_numeric(valid["match_id"], errors="raise").astype(np.int64).unique()
    tr_mask = closing["label_ok"] & (closing["ko_ns"] < cutoff_ns) & (closing["ready_ns"] <= cutoff_ns)
    va_mask = closing["label_ok"] & closing["df"]["match_id"].isin(mids).to_numpy()
    return closing["df"].loc[tr_mask].reset_index(drop=True), closing["df"].loc[va_mask].reset_index(drop=True), valid


def _run_task(task: tuple[float, str, int, int, int, bool]) -> tuple[float, str, int, int, float, bool]:
    sigma, wid, seed, tree_n_jobs, group_workers, matrix_cache = task
    path = task_path(sigma, wid, seed)
    if path.is_file():
        return sigma, wid, seed, 0, 0.0, True
    started = time.perf_counter()
    assert _CTX is not None
    tr, va, _ = _load_window(wid)
    ntr = len(tr)
    tr_jitter = apply_antisym_skew_jitter(tr, sigma=sigma, rng=np.random.default_rng(seed_for_task(wid, seed)))
    del tr
    centerer = CanonicalPrefixCenterer().fit(tr_jitter)
    tr_fit, va_fit = centerer.transform(tr_jitter), centerer.transform(va)
    del tr_jitter, va, centerer
    gc.collect()
    spec = replace(_CTX["spec"], seeds=(seed,))
    assert float(_CTX["spec"].skew_jitter_sigma) == 0.0, "base spec 必须保持 sigma=0，避免双重注入"
    fitted = fit_v2_spec_bundle(tr_fit, spec, fit_ref_scales=True, n_jobs=tree_n_jobs,
        group_workers=group_workers, tree_backend="native", matrix_cache=matrix_cache, native_bin_cache=False,
        return_cal_artifacts=True)
    _, components = predict_v2_spec_bundle_with_raw(fitted, va_fit, return_bundle=False)
    cal = fitted["_cal_artifacts"][0]
    rounds = list((fitted["components"][0]["bundle"].get("ref_scales") or {}).get("cal_rounds") or [])
    payload: dict[str, Any] = {"fit_count": np.array([len(tr_fit)], dtype=np.int64),
        "cal_rounds": np.array(rounds, dtype=np.int64), "cal_rows": np.array([len(cal["df"])], dtype=np.int64)}
    for view in spec.views:
        for family in VIEWS_FAMILIES:
            payload[f"va__{view}__{family}"] = np.asarray(components[0][(view, family)], dtype=np.float32)
            payload[f"cal__{view}__{family}"] = np.asarray(cal["raw_duals"][(view, family)], dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.stem}_{os.getpid()}.npz")
    np.savez(temp, **payload)
    os.replace(temp, path)
    del fitted, tr_fit, va_fit, components, cal, payload
    gc.collect()
    return sigma, wid, seed, ntr, time.perf_counter() - started, False


def merge_arm(sigma: float, seed: int, wids: list[str]) -> str:
    arm = f"J1_s{int(round(sigma * 1000)):03d}_seed{seed}"
    spec = get_spec(base36.SPEC_NAME)
    cols, _ = get_feature_set(spec.feature_set)
    closing = base36._load_clean_dataset(base36.CLOSING_DS_PATH, cols, eval_seasons_only=False)
    l0_store, out_store = RawOOFStore(base36.L0_RAW_DIR), RawOOFStore(RAW_DIR)
    comp_meta = [{"name": f"{spec.name}_{arm}", "weight": 1.0, "views": list(spec.views),
        "family_weights": dict(VIEWS_FAMILIES), "zpen_gamma": float(spec.zpen_gamma), "mkt_zcal": False}]
    for wid in wids:
        l0 = l0_store.load_window_raw(base36.L0_MODEL_NAME, wid)
        valid = l0["valid_raw"]
        cutoff = pd.Timestamp(l0["metadata"]["train_cutoff_utc"])
        if cutoff.tzinfo is None:
            cutoff = cutoff.tz_localize("UTC")
        mids = pd.to_numeric(valid["match_id"], errors="raise").astype(np.int64).unique()
        tr_mask = closing["label_ok"] & (closing["ko_ns"] < int(cutoff.value)) & (closing["ready_ns"] <= int(cutoff.value))
        tr = closing["df"].loc[tr_mask].reset_index(drop=True)
        va_mask = closing["label_ok"] & closing["df"]["match_id"].isin(mids).to_numpy()
        va = closing["df"].loc[va_mask].reset_index(drop=True)
        with np.load(task_path(sigma, wid, seed)) as payload:
            rounds = [int(x) for x in payload["cal_rounds"].tolist()]
            cal_meta = tr.loc[tr["rel_round"].isin(rounds)].reset_index(drop=True)
            assert len(cal_meta) == int(payload["cal_rows"][0]), f"{wid} 校准尾部行数不匹配"
            component = {(view, family): payload[f"va__{view}__{family}"].astype(np.float64)
                for view in spec.views for family in VIEWS_FAMILIES}
            calibration = {(view, family): payload[f"cal__{view}__{family}"].astype(np.float64)
                for view in spec.views for family in VIEWS_FAMILIES}
            out_store.save_window_raw(arm, wid, va, [component], cal_meta, [calibration], {
                "views": list(spec.views), "cal_rounds": rounds, "data_snapshot_sha": f"{arm}_v1",
                "protocol_sha": l0["metadata"]["protocol_sha"], "train_cutoff_utc": l0["metadata"]["train_cutoff_utc"],
                "fit_count": int(payload["fit_count"][0]), "skew_jitter_sigma": sigma, "components": comp_meta})
    return arm


def benchmark_window(wid: str, seed: int = 42) -> dict[str, Any]:
    """单窗测 cache 开关的耗时、峰值 RSS 和输出等价性。"""
    import psutil
    assert _CTX is not None
    tr, va, _ = _load_window(wid)
    tr_j = apply_antisym_skew_jitter(tr, sigma=0.020, rng=np.random.default_rng(seed_for_task(wid, seed)))
    center = CanonicalPrefixCenterer().fit(tr_j)
    tr_fit, va_fit = center.transform(tr_j), center.transform(va)
    results = {}
    for cache in (False, True):
        proc = psutil.Process()
        rss0 = proc.memory_info().rss
        started = time.perf_counter()
        fitted = fit_v2_spec_bundle(tr_fit, replace(_CTX["spec"], seeds=(seed,)), fit_ref_scales=True,
            n_jobs=1, group_workers=1, tree_backend="native", matrix_cache=cache, native_bin_cache=False,
            return_cal_artifacts=True)
        _, comps = predict_v2_spec_bundle_with_raw(fitted, va_fit, return_bundle=False)
        rss1 = proc.memory_info().rss
        results[str(cache)] = {"seconds": time.perf_counter() - started, "rss_delta_mb": max(0, rss1-rss0)/1048576,
            "components": comps[0]}
        del fitted
        gc.collect()
    diffs = [float(np.max(np.abs(results["False"]["components"][k].astype(np.float64) - results["True"]["components"][k].astype(np.float64))))
        for k in results["False"]["components"]]
    return {"window": wid, "train_rows": len(tr_fit), "matrix_cache_false_seconds": results["False"]["seconds"],
        "matrix_cache_true_seconds": results["True"]["seconds"], "matrix_cache_false_rss_delta_mb": results["False"]["rss_delta_mb"],
        "matrix_cache_true_rss_delta_mb": results["True"]["rss_delta_mb"], "max_abs_diff": max(diffs, default=0.0)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tree-n-jobs", type=int, default=3)
    parser.add_argument("--group-workers", type=int, default=3)
    parser.add_argument("--matrix-cache", action="store_true")
    parser.add_argument("--benchmark-window")
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()
    seeds = tuple(int(x) for x in args.seeds.split(",") if x.strip())
    l0 = RawOOFStore(base36.L0_RAW_DIR)
    wids = sorted(l0.list_windows(base36.L0_MODEL_NAME))
    if len(wids) != 36:
        raise RuntimeError(f"要求 36 个 L0 窗口，实际 {len(wids)}")
    if args.benchmark_window:
        _init_worker()
        result = benchmark_window(args.benchmark_window)
        import json
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        if result["max_abs_diff"] >= 1e-12:
            raise AssertionError("matrix_cache 输出差异超限")
        return 0
    if any(not (BASE_TMP / f"{wid}__s42.npz").is_file() for wid in wids):
        raise FileNotFoundError("现役 σ=0.008 seed=42 的 36 个原子 npz 必须齐全；源目录保持只读")
    if not args.merge_only:
        tasks = [
            (sigma, wid, seed, args.tree_n_jobs, args.group_workers, bool(args.matrix_cache))
            for wid in wids for seed in seeds for sigma in SIGMAS
            if not task_is_done(sigma, wid, seed)
        ]
        # 首轮放 2 个小窗热身以 30s 内校验吞吐，其余全部 LPT 降序避免大窗拖尾。
        _init_worker()
        row_counts = {wid: len(_load_window(wid)[0]) for wid in wids}
        tasks.sort(key=lambda t: row_counts[t[1]], reverse=True)
        if len(tasks) > 4:
            warmup = tasks[-2:]
            tasks = warmup + tasks[:-2]
        # parent 不保留完整底表，worker 各自加载，降低峰值常驻内存。
        global _CTX
        _CTX = None
        gc.collect()
        started = time.perf_counter()
        print(
            f"[0/{len(tasks)}] 启动 sigma={SIGMAS} seeds={seeds} workers={args.workers} "
            f"tree_n_jobs={args.tree_n_jobs} group_workers={args.group_workers} "
            f"matrix_cache={args.matrix_cache}；共 {len(tasks)} 个待训练任务",
            flush=True,
        )
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
            futures = [pool.submit(_run_task, task) for task in tasks]
            for done, future in enumerate(as_completed(futures), 1):
                sigma, wid, seed, ntr, dt, skipped = future.result()
                elapsed = time.perf_counter() - started
                eta = elapsed / done * (len(tasks) - done)
                print(f"[{done}/{len(tasks)}] σ={sigma:.3f} {wid} seed={seed} tr={ntr:,} 用时={dt:.1f}s 累计={elapsed:.1f}s ETA={eta:.0f}s", flush=True)
    for seed in seeds:
        # 同 seed 基准合成：不改写旧原始目录，独立写入本实验 RawOOFStore。
        arm = f"J1_s008_seed{seed}"
        if seed == 42:
            # 从现役原子文件复制为本实验独立任务缓存，保留零训练复用。
            for wid in wids:
                target = task_path(0.008, wid, seed)
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    import shutil
                    shutil.copy2(BASE_TMP / f"{wid}__s{seed}.npz", target)
            _merge_existing_arm(0.008, seed, wids, arm)
        for sigma in SIGMAS:
            merge_arm(sigma, seed, wids)
    print(f"[完成] RawOOFStore 已合成，产物位于 {RAW_DIR}", flush=True)
    return 0


def _merge_existing_arm(sigma: float, seed: int, wids: list[str], arm: str) -> None:
    """复用现役 raw npz，沿用同一原子载荷布局生成标准 RawOOFStore。"""
    spec = get_spec(base36.SPEC_NAME)
    cols, _ = get_feature_set(spec.feature_set)
    closing = base36._load_clean_dataset(base36.CLOSING_DS_PATH, cols, eval_seasons_only=False)
    l0_store, out_store = RawOOFStore(base36.L0_RAW_DIR), RawOOFStore(RAW_DIR)
    comp_meta = [{"name": f"{spec.name}_{arm}", "weight": 1.0, "views": list(spec.views),
        "family_weights": dict(VIEWS_FAMILIES), "zpen_gamma": float(spec.zpen_gamma), "mkt_zcal": False}]
    for wid in wids:
        l0 = l0_store.load_window_raw(base36.L0_MODEL_NAME, wid)
        valid = l0["valid_raw"]
        cutoff = pd.Timestamp(l0["metadata"]["train_cutoff_utc"])
        if cutoff.tzinfo is None: cutoff = cutoff.tz_localize("UTC")
        mids = pd.to_numeric(valid["match_id"], errors="raise").astype(np.int64).unique()
        tr_mask = closing["label_ok"] & (closing["ko_ns"] < int(cutoff.value)) & (closing["ready_ns"] <= int(cutoff.value))
        tr = closing["df"].loc[tr_mask].reset_index(drop=True)
        va_mask = closing["label_ok"] & closing["df"]["match_id"].isin(mids).to_numpy()
        va = closing["df"].loc[va_mask].reset_index(drop=True)
        with np.load(task_path(sigma, wid, seed)) as p:
            rounds = [int(x) for x in p["cal_rounds"].tolist()]
            cal = tr.loc[tr["rel_round"].isin(rounds)].reset_index(drop=True)
            assert len(cal) == int(p["cal_rows"][0])
            va_comp = {(v, f): p[f"va__{v}__{f}"].astype(np.float64) for v in spec.views for f in VIEWS_FAMILIES}
            cal_comp = {(v, f): p[f"cal__{v}__{f}"].astype(np.float64) for v in spec.views for f in VIEWS_FAMILIES}
            out_store.save_window_raw(arm, wid, va, [va_comp], cal, [cal_comp], {
                "views": list(spec.views), "cal_rounds": rounds, "data_snapshot_sha": f"{arm}_reused_v1",
                "protocol_sha": l0["metadata"]["protocol_sha"], "train_cutoff_utc": l0["metadata"]["train_cutoff_utc"],
                "fit_count": int(p["fit_count"][0]), "skew_jitter_sigma": sigma, "components": comp_meta})


if __name__ == "__main__":
    raise SystemExit(main())
