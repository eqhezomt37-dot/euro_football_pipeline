"""P6 Stage 2 Track 3: 31-window card expert, lifecycle receipts and evaluation."""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import ctypes
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import spearmanr

from products.settlement import five_state_geometry
from products import policy as policy_module
from scripts import kaggle_m3_batch4_runner as b4
from scripts import kaggle_m3_six_cell_map as base
from p3_models_and_runner import _model_predict, _row_prior, _peak_rss_mb, fit_b04b_lgbm_5state, validate_probs, blend_legal

ROOT = Path(__file__).resolve().parents[3]
RECEIPTS = ROOT / "research/experiments/EXP-V4-PRED-ARCH/receipts"
SCHEDULE = RECEIPTS / "p2_all_31_windows_schedule.csv"
SOURCE_A = Path(r"D:\euro_football_pipeline\artifacts\m3_final_val\local_t20_lgbm\big5_live_B04_B_5state_init_score.parquet")
SOURCE_XGB = Path(r"D:\euro_football_pipeline\artifacts\m3_final_val\cloud_out\t20_xgb\big5_live_B04_C_hist_freq_prior_resid_xgb.parquet")
SOURCE_TRAIN = Path(r"D:\euro_football_pipeline\artifacts\m3_final_val\t20_pack\big5_live_dev_clean.parquet")
OUT = Path(r"D:\euro_football_pipeline\artifacts\m4_pred_arch\p6_s_31w_runs\big5_live")
CHARTS = Path(r"D:\euro_football_pipeline\artifacts\m4_pred_arch\charts_stage2")
LEDGER = RECEIPTS / "p6_s31w_fit_ledger.json"
PRECHECK = RECEIPTS / "p6_s31w_precheck.json"
SUMMARY = RECEIPTS / "p6_s31w_eval_summary.json"
CHART_DATA = RECEIPTS / "p6_s31w_chart_data"
UNITS = np.asarray(b4.UNITS, dtype=np.float64)
MP = ["pFL_mkt", "pHL_mkt", "pP_mkt", "pHW_mkt", "pFW_mkt"]
PRED_COLS = ["p_loss", "p_half_loss", "p_push", "p_half_win", "p_win"]
A_COLS = [f"{c}_seed_42" for c in PRED_COLS]
KEYS = ["window_id", "match_id", "market", "side", "line"]
SEED_IDS = ["42", "2024", "7", "100", "2025"]


def sha_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha_value(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def set_below_normal():
    if os.name == "nt":
        try:
            import ctypes.wintypes as wt
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wt.HANDLE
            k32.SetPriorityClass.argtypes = [wt.HANDLE, wt.DWORD]
            k32.SetPriorityClass.restype = wt.BOOL
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)
        except Exception:
            pass


def worker_init():
    set_below_normal()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"


def update_manifest(folder, manifest, state, **fields):
    manifest = {**manifest, **fields, "state": state, "updated_at": pd.Timestamp.now(tz="UTC").isoformat()}
    atomic_json(Path(folder) / "window_manifest.json", manifest)
    return manifest


def _model_save(model, path):
    temp = Path(path).with_suffix(".tmp")
    temp.write_text(model.model_to_string(), encoding="utf-8")
    os.replace(temp, path)


def _model_load(path):
    import lightgbm as lgb
    return lgb.Booster(model_str=Path(path).read_text(encoding="utf-8"))


def ensure_model_checkpoint(folder, manifest, fit_fn, feature_cols, metadata, *, fail_after_save=False,
                            save_fn=_model_save, load_fn=_model_load):
    """模型 checkpoint 有效时只冷加载；任何下游失败都不会触发第二次拟合。"""
    folder = Path(folder)
    model_path = folder / "S_card_expert.lgb.txt"
    meta_path = folder / "S_card_expert.meta.json"
    current = json.loads((folder / "window_manifest.json").read_text(encoding="utf-8")) if (folder / "window_manifest.json").is_file() else manifest
    if current.get("state") in {"MODEL_SAVED", "OOF_SAVED", "EVALUATED", "VERIFIED"}:
        if not model_path.is_file() or not meta_path.is_file() or sha_file(model_path) != current.get("model_sha256") or sha_file(meta_path) != current.get("meta_sha256"):
            raise RuntimeError(f"{current.get('window_id')}: saved checkpoint sha mismatch; refusing refit")
        return load_fn(model_path), json.loads(meta_path.read_text(encoding="utf-8")), current, True
    if current.get("state") != "PRECHECKED":
        raise RuntimeError(f"{current.get('window_id')}: cannot fit from state {current.get('state')}")
    current = update_manifest(folder, current, "FIT_STARTED", started_at=pd.Timestamp.now(tz="UTC").isoformat())
    model, fit_seconds, info = fit_fn()
    # 模型保存是 fit 返回后的第一个持久化动作，OOF / eval 均在其后。
    save_fn(model, model_path)
    model_sha = sha_file(model_path)
    meta = {**metadata, **info, "feature_cols": list(feature_cols), "feature_cols_sha256": sha_value(list(feature_cols)),
            "fit_seconds": float(fit_seconds), "model_sha256": model_sha}
    atomic_json(meta_path, meta)
    current = update_manifest(folder, current, "MODEL_SAVED", fit_count=1, model_sha256=model_sha,
                              meta_sha256=sha_file(meta_path), fit_seconds=float(fit_seconds))
    if fail_after_save:
        raise RuntimeError("injected downstream failure after MODEL_SAVED")
    return model, meta, current, False


def _align_a(valid, a):
    if "window_id" not in valid:
        raise ValueError("validation fold missing window_id")
    left = valid[KEYS].copy()
    right = a[KEYS + A_COLS + ["legal_mask"]].copy()
    left["match_id"] = left.match_id.to_numpy(dtype=np.int64)
    right["match_id"] = right.match_id.to_numpy(dtype=np.int64)
    left["line"] = pd.to_numeric(left.line, errors="raise").round(6)
    right["line"] = pd.to_numeric(right.line, errors="raise").round(6)
    joined = left.merge(right, on=KEYS, how="left", validate="one_to_one", indicator=True, sort=False)
    if len(joined) != len(valid) or not joined._merge.eq("both").all() or joined[A_COLS].isna().any().any():
        raise ValueError("A seed42 validation alignment is incomplete or ambiguous")
    out = valid.copy()
    for col in A_COLS + ["legal_mask"]:
        out[col] = joined[col].to_numpy(dtype=np.float64)
    return out


def _a_five_seed(a, xgb):
    values = []
    for table in (a, xgb):
        for seed in SEED_IDS:
            columns = [f"{state}_seed_{seed}" for state in A_COLS]
            values.append(table[columns].to_numpy(dtype=np.float64))
    return np.mean(np.stack(values, axis=0), axis=0)


def load_inputs():
    print("[1/4] loading frozen schedule and A/XGB OOF", flush=True)
    schedule = pd.read_csv(SCHEDULE)
    windows = schedule.window_id.astype(str).tolist()
    if len(windows) != 31 or len(set(windows)) != 31 or any("2026-27" in window for window in windows):
        raise ValueError("schedule must contain exactly 31 Dev windows and exclude 2026-27")
    a = pd.read_parquet(SOURCE_A)
    xgb = pd.read_parquet(SOURCE_XGB)
    for table in (a, xgb):
        if table.match_id.dtype != np.dtype("int64"):
            table["match_id"] = table.match_id.to_numpy(dtype=np.int64)
    cfg = base.load_config()
    features = list(cfg["tracks"]["big5_live"]["full_features"])
    source = pd.read_parquet(SOURCE_TRAIN)
    print(f"[2/4] loaded training source rows={len(source)}; preparing 36M folds", flush=True)
    source = base.prepare(source, "big5_live", cfg, allow_m008_floor_proxy=True)
    source = b4.enrich(b4.contract_quotes(source), "B04_B")
    source = source.loc[~source.season.astype(str).eq("2026-27")].copy()
    if source.match_id.dtype != np.dtype("int64"):
        source["match_id"] = source.match_id.to_numpy(dtype=np.int64)
    fold_defs = {name: (source.loc[tr].reset_index(drop=True), source.loc[val].assign(window_id=name).reset_index(drop=True))
                 for name, tr, val in base.windows(source, cfg, 0)}
    if list(fold_defs) != windows:
        raise ValueError("schedule and rolling fold order differ")
    # A 对齐只做在各窗 validation，训练折完全不附加 A 概率。
    for index, window in enumerate(windows, 1):
        train, valid = fold_defs[window]
        fold_defs[window] = (train, _align_a(valid, a))
        print(f"[3/4 {index}/31] aligned validation A seed42: {window} rows={len(valid)}", flush=True)
    return a, xgb, windows, fold_defs, features


def precheck(a, xgb, windows, folds, features):
    feature_sha = sha_value(features)
    rows, key_parts = [], []
    for index, window in enumerate(windows, 1):
        train, valid = folds[window]
        if len(features) != 54 or any(col not in train or col not in valid for col in features):
            raise ValueError(f"{window}: feature schema mismatch")
        _, _, train_mask = five_state_geometry(train)
        _, _, valid_mask = five_state_geometry(valid)
        y_train = np.searchsorted(UNITS, train.unit.to_numpy(dtype=np.float64)).astype(np.int64)
        if not np.isin(y_train, np.arange(5)).all():
            raise ValueError(f"{window}: label outside five state units")
        prior_tr = train[MP].to_numpy(dtype=np.float64)
        prior_va = valid[MP].to_numpy(dtype=np.float64)
        raw_missing = {}
        for values, masks, label in ((prior_tr, train_mask, "train"), (prior_va, valid_mask, "valid")):
            raw_missing[label] = int((~np.isfinite(values)).any(axis=1).sum())
            normalized = _row_prior(values, masks)
            if not np.isfinite(normalized).all() or np.max(np.abs(normalized.sum(axis=1) - 1.0), initial=0.0) >= 1e-12:
                raise ValueError(f"{window}: invalid {label} theoretical prior")
            if np.max(np.abs(normalized[~(((masks[:, None] >> np.arange(5)) & 1).astype(bool))]), initial=0.0) != 0.0:
                raise ValueError(f"{window}: illegal mass in {label} prior")
        if "legal_mask" not in valid or not np.array_equal(valid.legal_mask.to_numpy(dtype=np.int64), valid_mask):
            raise ValueError(f"{window}: persisted legal_mask differs from geometry")
        key = valid[KEYS].copy()
        key["match_id"] = key.match_id.to_numpy(dtype=np.int64)
        key["line"] = pd.to_numeric(key.line).round(6)
        if key.duplicated(KEYS).any():
            raise ValueError(f"{window}: duplicate opportunity key")
        key_parts.append(key[KEYS])
        a_p = valid[A_COLS].to_numpy(dtype=np.float64)
        if not np.isfinite(a_p).all() or not np.allclose(a_p.sum(axis=1), 1.0, atol=1e-12, rtol=0):
            raise ValueError(f"{window}: invalid A probability coverage")
        rows.append({"window_id": window, "train_rows": len(train), "val_rows": len(valid),
                     "train_card_rows": int(train.mcat.eq("card").sum()), "val_card_rows": int(valid.mcat.eq("card").sum()),
                     "train_label_counts": np.bincount(y_train, minlength=5).tolist(),
                     "train_prior_sha256": hashlib.sha256(_row_prior(prior_tr, train_mask).tobytes()).hexdigest(),
                     "val_prior_sha256": hashlib.sha256(_row_prior(prior_va, valid_mask).tobytes()).hexdigest(),
                     "raw_prior_missing_rows": raw_missing,
                     "A_seed42_covered_rows": int(np.isfinite(a_p).all(axis=1).sum())})
        print(f"[4/4 {index}/31] schema checked: {window}", flush=True)
    all_keys = pd.concat(key_parts, ignore_index=True)
    val_total = sum(row["val_rows"] for row in rows)
    if val_total != 184534 or len(all_keys) != val_total or all_keys.duplicated(KEYS).any():
        raise ValueError("31-window precheck rows or global keys invalid")
    if any("2026-27" in str(v) for _, valid in folds.values() for v in valid.season.unique()):
        raise ValueError("2026-27 found in Dev folds")
    # Seed-averaged LGBM + XGB reference has exact row/key parity before prediction construction.
    seed_keys = ["window_id", "match_id", "market", "side", "line"]
    aa, xx = a[seed_keys].copy(), xgb[seed_keys].copy()
    aa.match_id = aa.match_id.to_numpy(dtype=np.int64); xx.match_id = xx.match_id.to_numpy(dtype=np.int64)
    aa.line = pd.to_numeric(aa.line).round(6); xx.line = pd.to_numeric(xx.line).round(6)
    aligned = aa.merge(xx, on=seed_keys, how="outer", validate="one_to_one", indicator=True)
    if len(aligned) != 184534 or not aligned._merge.eq("both").all():
        raise ValueError("DUAL reference does not align to A")
    timing = a.groupby(["decision_at", "match_id"], sort=False).agg(
        label_n=("label_available_at", "nunique"), kickoff_n=("kickoff_utc", "nunique"),
        label_null=("label_available_at", lambda values: int(values.isna().sum())))
    if timing.label_n.ne(1).any() or timing.kickoff_n.ne(1).any() or timing.label_null.gt(0).any():
        raise ValueError("cannot precompress mature history: decision/match maturity fields differ")
    result = {"status": "PASS", "windows": rows, "window_count": 31, "val_rows": val_total,
              "feature_cols": features, "feature_cols_sha256": feature_sha, "match_id_dtype": "int64",
              "duplicate_keys": 0, "cross_window_mismatch": 0, "season_2026_27_rows": 0,
              "A_seed42_covered_rows": int(sum(row["A_seed42_covered_rows"] for row in rows)),
              "maturity_groups": int(len(timing)), "maturity_timing_mismatch_groups": 0,
              "DUAL_eq_ref": {"B04_B_5seed_plus_B04_C_XGB_5seed": True, "rows": len(aligned), "both": int(aligned._merge.eq("both").sum()),
                              "left_only": int(aligned._merge.eq("left_only").sum()), "right_only": int(aligned._merge.eq("right_only").sum())}}
    if result["A_seed42_covered_rows"] != 184534:
        raise ValueError("A seed42 coverage is not 100 percent")
    atomic_json(PRECHECK, result)
    return result


def prepare_manifests(windows, precheck_result, reset=False):
    OUT.mkdir(parents=True, exist_ok=True)
    files = list(OUT.rglob("*"))
    model_files = [path for path in files if path.is_file() and path.name.endswith(".lgb.txt")]
    if model_files:
        raise RuntimeError("existing S model files found; refusing cleanup or overwrite")
    if any(path.is_file() for path in files):
        raise RuntimeError("old failed output directory contains files; refusing cleanup")
    for path in sorted((item for item in files if item.is_dir()), key=lambda item: len(item.parts), reverse=True):
        path.rmdir()
    for window in windows:
        folder = OUT / window
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "window_manifest.json"
        if reset and path.exists():
            path.unlink()
        if not path.exists():
            info = next(row for row in precheck_result["windows"] if row["window_id"] == window)
            atomic_json(path, {"window_id": window, "state": "PRECHECKED", "fit_count": 0,
                               "precheck_sha256": sha_file(PRECHECK), "val_rows": info["val_rows"],
                               "train_card_rows": info["train_card_rows"], "val_card_rows": info["val_card_rows"]})
        elif json.loads(path.read_text(encoding="utf-8")).get("state") not in {"PRECHECKED", "FIT_STARTED", "MODEL_SAVED", "OOF_SAVED", "EVALUATED", "VERIFIED"}:
            raise ValueError(f"unknown manifest state {window}")


def _save_oof(folder, valid, probabilities, name):
    out = valid[[col for col in ["window_id", "match_id", "season", "market", "kind", "mcat", "side", "line", "is_star", "is_half", "league", "hk_odds", "kickoff_utc", "decision_at", "label_available_at", "sales_day", "unit", "y_unb", "legal_mask", *MP, *A_COLS] if col in valid]].copy()
    out["match_id"] = out.match_id.to_numpy(dtype=np.int64)
    for index, col in enumerate(PRED_COLS):
        out[col] = probabilities[:, index]
    out["ev_unit"] = probabilities @ UNITS
    out["prob_unb"] = probabilities[:, 2:].sum(axis=1)
    dest = Path(folder) / f"{name}.parquet"
    temp = dest.with_suffix(".tmp.parquet")
    out.to_parquet(temp, index=False)
    os.replace(temp, dest)
    return sha_file(dest), out


def _fit_window(payload, inject_after_saved=False, canary=False):
    worker_init()
    window, train, valid, features, source_sha = payload
    folder = OUT / window
    manifest = json.loads((folder / "window_manifest.json").read_text(encoding="utf-8"))
    train_card = train.mcat.eq("card").to_numpy(); valid_card = valid.mcat.eq("card").to_numpy()
    _, _, train_mask = five_state_geometry(train); _, _, valid_mask = five_state_geometry(valid)
    y = np.searchsorted(UNITS, train.unit.to_numpy(dtype=np.float64)).astype(np.int64)
    prior_train = train[MP].to_numpy(dtype=np.float64); prior_valid = valid[MP].to_numpy(dtype=np.float64)
    x_train = train.loc[train_card, features].to_numpy(dtype=np.float64)
    metadata = {"window_id": window, "seed": 42, "data_sha256": source_sha,
                "prior_source": "B04_B_theoretical", "train_card_rows": int(train_card.sum()),
                "val_card_rows": int(valid_card.sum()), "peak_rss_mb": _peak_rss_mb()}
    def fit_fn():
        model, _, elapsed, info = fit_b04b_lgbm_5state(x_train, y[train_card], train_mask[train_card], prior_train[train_card], seed=42, feature_names=features)
        return model, elapsed, info
    model, meta, manifest, cold_resume = ensure_model_checkpoint(folder, manifest, fit_fn, features, metadata, fail_after_save=inject_after_saved)
    x_valid = valid.loc[:, features].to_numpy(dtype=np.float64)
    start = time.perf_counter()
    in_memory = _model_predict(model, x_valid, valid_mask, prior_valid)
    cold = _model_predict(_model_load(folder / "S_card_expert.lgb.txt"), x_valid, valid_mask, prior_valid)
    infer_seconds = time.perf_counter() - start
    memory_diff = float(np.max(np.abs(in_memory - cold), initial=0.0))
    if memory_diff > 1e-12:
        raise AssertionError(f"{window}: in-memory/cold mismatch {memory_diff}")
    a_probs = valid[A_COLS].to_numpy(dtype=np.float64)
    replace = a_probs.copy(); replace[valid_card] = cold[valid_card]
    blend = a_probs.copy(); blend[valid_card] = blend_legal(a_probs[valid_card], cold[valid_card], valid_mask[valid_card], .5)
    validate_probs(replace, valid_mask); validate_probs(blend, valid_mask)
    replace_sha, replace_frame = _save_oof(folder, valid, replace, "S_replace")
    blend_sha, blend_frame = _save_oof(folder, valid, blend, "S_blend50")
    manifest = update_manifest(folder, manifest, "OOF_SAVED", S_replace_sha256=replace_sha,
                               S_blend50_sha256=blend_sha, in_memory_vs_cold_max_abs_diff=memory_diff,
                               infer_seconds=float(infer_seconds))
    # Independent disk reload proves the exact saved probability columns.
    saved_replace = pd.read_parquet(folder / "S_replace.parquet")[PRED_COLS].to_numpy(dtype=np.float64)
    saved_blend = pd.read_parquet(folder / "S_blend50.parquet")[PRED_COLS].to_numpy(dtype=np.float64)
    second_cold = _model_predict(_model_load(folder / "S_card_expert.lgb.txt"), x_valid, valid_mask, prior_valid)
    expected_replace = a_probs.copy(); expected_replace[valid_card] = second_cold[valid_card]
    expected_blend = a_probs.copy(); expected_blend[valid_card] = blend_legal(a_probs[valid_card], second_cold[valid_card], valid_mask[valid_card], .5)
    exact_diff = max(float(np.max(np.abs(saved_replace - expected_replace), initial=0.0)),
                     float(np.max(np.abs(saved_blend - expected_blend), initial=0.0)))
    if exact_diff != 0.0:
        raise AssertionError(f"{window}: cold vs saved OOF diff {exact_diff}")
    meta.update({"infer_seconds": float(infer_seconds), "in_memory_vs_cold_max_abs_diff": memory_diff,
                 "cold_load_vs_saved_oof_max_abs_diff": exact_diff,
                 "S_replace_sha256": replace_sha, "S_blend50_sha256": blend_sha})
    atomic_json(folder / "S_card_expert.meta.json", meta)
    manifest = update_manifest(folder, manifest, "EVALUATED", meta_sha256=sha_file(folder / "S_card_expert.meta.json"),
                               cold_load_vs_saved_oof_max_abs_diff=exact_diff,
                               S_replace_sha256=replace_sha, S_blend50_sha256=blend_sha)
    if canary:
        smoke = replace_frame.copy()
        smoke["opportunity_key"] = (smoke.market.astype(str) + "|" + smoke.side.astype(str) + "|" + smoke.line.astype(str))
        smoke["eligible"] = True
        _, policy_receipt = policy_module.select_v4_online(
            smoke, mode="live_wave", cap=5, hard_cap=5, ev_min=0.02,
            q25_mode="prior_positive_ev_q25", history_maturity="mature_only",
            history_scope="expanding", model_id="P6_S_BLEND50", history_model_id="P6_S_BLEND50")
        if not isinstance(policy_receipt, dict) or "waves" not in policy_receipt:
            raise AssertionError("authoritative selector canary did not return receipt")
        manifest = update_manifest(folder, manifest, "EVALUATED", policy_smoke="PASS",
                                   in_memory_vs_cold_max_abs_diff=memory_diff,
                                   cold_load_vs_saved_oof_max_abs_diff=exact_diff)
    manifest = update_manifest(folder, manifest, "VERIFIED", in_memory_vs_cold_max_abs_diff=memory_diff,
                               cold_load_vs_saved_oof_max_abs_diff=exact_diff,
                               S_replace_sha256=replace_sha, S_blend50_sha256=blend_sha)
    atomic_json(folder / "receipt.json", {"window_id": window, "seed": 42, "fit_count": int(manifest.get("fit_count", 0)),
        "state": "VERIFIED", "model_sha256": manifest["model_sha256"], "meta_sha256": manifest["meta_sha256"],
        "S_replace_sha256": replace_sha, "S_blend50_sha256": blend_sha,
        "in_memory_vs_cold_max_abs_diff": memory_diff, "cold_load_vs_saved_oof_max_abs_diff": exact_diff,
        "fit_seconds": float(meta["fit_seconds"]), "infer_seconds": float(infer_seconds),
        "train_card_rows": int(train_card.sum()), "val_card_rows": int(valid_card.sum())})
    return {"window_id": window, "fit_count": 0 if cold_resume else 1, "state": manifest["state"],
            "fit_seconds": float(meta["fit_seconds"]), "infer_seconds": float(infer_seconds),
            "peak_rss_mb": meta.get("peak_rss_mb"), "model_bytes": meta["model_bytes"],
            "num_trees": meta["num_trees"], "leaves": meta["leaves"],
            "in_memory_vs_cold_max_abs_diff": memory_diff, "cold_load_vs_saved_oof_max_abs_diff": exact_diff}


def _fresh_ledger():
    return {"cumulative_budget_cap_fits": 62,
            "batches": {"batch1_failed_void": {"budget_deducted_fits": 31, "actual_executed_range": [1, 31],
                         "actual_executed_exact": None, "successful_model_assets_saved": 0,
                         "execution_trace_status": "UNTRACEABLE_PARTIAL_BATCH"},
                        "batch2_authorized_rerun": {"authorized_rerun_fits": 31, "total_new_fits": 0,
                            "failed_fit_attempts": 0, "windows": {}, "attempts": [], "status": "PRECHECK_PENDING"}}}


def _read_ledger():
    if not LEDGER.exists():
        return _fresh_ledger()
    old = json.loads(LEDGER.read_text(encoding="utf-8"))
    if "batches" in old:
        return old
    fresh = _fresh_ledger()
    fresh["batches"]["batch1_failed_void"].update({
        "budget_deducted_fits": 31,
        "actual_executed_range": [old.get("fit_attempts_lower_bound", 1), old.get("fit_attempts_upper_bound", 31)],
        "actual_executed_exact": old.get("fit_attempts_exact"),
        "successful_model_assets_saved": old.get("successful_model_assets_saved", 0),
        "execution_trace_status": old.get("execution_trace_status", "UNTRACEABLE_PARTIAL_BATCH"),
    })
    return fresh


def _write_fit_result(ledger, result):
    batch = ledger["batches"]["batch2_authorized_rerun"]
    previous = batch["windows"].get(result["window_id"], {})
    if result["fit_count"] and not previous.get("fit_count"):
        batch["total_new_fits"] += 1
    batch["windows"][result["window_id"]] = result
    batch["attempts"].append({"window_id": result["window_id"], "state": result["state"], "fit_count": result["fit_count"]})
    batch["status"] = "RUNNING"
    atomic_json(LEDGER, ledger)


def run_canary(windows, folds, features, check):
    ledger = _read_ledger()
    batch = ledger["batches"]["batch2_authorized_rerun"]
    first_manifest = OUT / windows[0] / "window_manifest.json"
    if not first_manifest.exists():
        if batch.get("total_new_fits", 0) or batch.get("windows"):
            raise RuntimeError("canary ledger has fits but canary manifest is missing")
        prepare_manifests(windows, check)
        batch["status"] = "PRECHECKED"
    batch["precheck_sha256"] = sha_file(PRECHECK)
    atomic_json(LEDGER, ledger)
    raw_sha = sha_file(SOURCE_TRAIN)
    first = windows[0]
    try:
        canary = _fit_window((first, *folds[first], features, raw_sha), canary=True)
    except Exception as exc:
        ledger = _read_ledger()
        manifest = json.loads(first_manifest.read_text(encoding="utf-8"))
        if manifest.get("fit_count") == 1 and first not in ledger["batches"]["batch2_authorized_rerun"]["windows"]:
            ledger["batches"]["batch2_authorized_rerun"]["total_new_fits"] += 1
        batch = ledger["batches"]["batch2_authorized_rerun"]
        batch["windows"][first] = {"window_id": first, "fit_count": int(manifest.get("fit_count", 0)), "state": manifest.get("state")}
        batch["attempts"].append({"window_id": first, "state": "FAILED_AFTER_FIT" if manifest.get("fit_count") else "FAILED_BEFORE_FIT",
                                  "error": repr(exc), "retry_fit": False})
        batch["status"] = "CANARY_RECOVERY_PENDING" if manifest.get("state") in {"MODEL_SAVED", "OOF_SAVED", "EVALUATED"} else "CANARY_BLOCKED"
        atomic_json(LEDGER, ledger)
        raise
    canary_manifest = json.loads(first_manifest.read_text(encoding="utf-8"))
    if canary_manifest.get("fit_count") == 1 and first not in batch["windows"]:
        # 进程若在 MODEL_SAVED 后掉线，账本由原子 manifest 补记这一次真实 fit。
        canary["fit_count"] = 1
    if canary["state"] != "VERIFIED" or canary["fit_count"] != 1:
        raise RuntimeError("canary window was not verified as exactly one fit")
    _write_fit_result(ledger, canary)
    print("CANARY_VERIFIED " + json.dumps({"canary": first, "state": canary["state"], "fit_count": 1,
          "max_cold_oof_diff": canary["cold_load_vs_saved_oof_max_abs_diff"]}), flush=True)
    return ledger


def run_remaining(windows, folds, features):
    ledger = _read_ledger()
    batch = ledger["batches"]["batch2_authorized_rerun"]
    if batch.get("status") not in {"RUNNING", "REMAINING_RECOVERY_PENDING"} or batch.get("total_new_fits") < 1:
        raise RuntimeError("remaining windows require a started one-fit canary")
    canary_manifest = json.loads((OUT / windows[0] / "window_manifest.json").read_text(encoding="utf-8"))
    if canary_manifest.get("state") != "VERIFIED":
        raise RuntimeError("canary manifest is not VERIFIED")
    raw_sha = sha_file(SOURCE_TRAIN)
    remaining = []
    for window in windows[1:]:
        manifest_path = OUT / window / "window_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
        if manifest and manifest.get("state") == "VERIFIED":
            continue
        if manifest and manifest.get("state") == "FIT_STARTED":
            raise RuntimeError(f"{window} stopped during fit without MODEL_SAVED; refusing any retry")
        remaining.append(window)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=4, initializer=worker_init) as pool:
        futures = {pool.submit(_fit_window, (window, *folds[window], features, raw_sha)): window for window in remaining}
        completed = 1
        for future in as_completed(futures):
            window = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                ledger = _read_ledger()
                b2 = ledger["batches"]["batch2_authorized_rerun"]
                failed_manifest = json.loads((OUT / window / "window_manifest.json").read_text(encoding="utf-8"))
                fit_was_started = failed_manifest.get("state") in {"FIT_STARTED", "MODEL_SAVED", "OOF_SAVED", "EVALUATED", "VERIFIED"}
                b2["total_new_fits"] += int(fit_was_started)
                b2["failed_fit_attempts"] += int(fit_was_started)
                b2["attempts"].append({"window_id": window, "state": "FAILED", "error": repr(exc), "retry": False})
                b2["status"] = "BLOCKED_NO_RETRY"
                atomic_json(LEDGER, ledger)
                raise
            ledger = _read_ledger()
            _write_fit_result(ledger, result)
            completed += 1
            elapsed = time.perf_counter() - started
            eta = elapsed / max(1, completed - 1) * (31 - completed)
            print(f"[{completed}/31] {window} state={result['state']} fit={result['fit_seconds']:.2f}s elapsed={elapsed:.1f}s ETA={eta:.1f}s", flush=True)
    ledger = _read_ledger()
    b2 = ledger["batches"]["batch2_authorized_rerun"]
    if b2["total_new_fits"] != 31 or any(json.loads((OUT / window / "window_manifest.json").read_text(encoding="utf-8")).get("state") != "VERIFIED" for window in windows):
        raise RuntimeError("Batch 2 did not finish at exactly 31 VERIFIED fits")
    b2["status"] = "VERIFIED_31W"
    atomic_json(LEDGER, ledger)


def make_arm_frame(base_frame, probabilities, arm):
    from products.settlement import settlement_pnl
    frame = base_frame.copy()
    for index, column in enumerate(PRED_COLS):
        frame[column] = probabilities[:, index]
    frame["ev_unit"] = probabilities @ UNITS
    frame["prob_unb"] = probabilities[:, 2:].sum(axis=1)
    frame["arm"] = arm
    frame["water"] = settlement_pnl(frame.unit.to_numpy(dtype=np.float64), frame.hk_odds.to_numpy(dtype=np.float64))
    return frame


def _market_prior(frame, masks):
    return _row_prior(frame[MP].to_numpy(dtype=np.float64), masks)


def _score_metrics(frame):
    from p4_eval_and_p10_plots import metrics, ic
    out = metrics(frame)
    probs = frame[PRED_COLS].to_numpy(dtype=np.float64)
    state = np.searchsorted(UNITS, frame.unit.to_numpy(dtype=np.float64)).astype(np.int64)
    out["five_state_brier"] = float(np.mean(np.sum((probs - np.eye(5)[state]) ** 2, axis=1)))
    top = frame.nlargest(max(1, int(math.ceil(len(frame) * .05))), "ev_unit")
    out["top5pct_ic"] = ic(top.ev_unit.to_numpy(dtype=float), top.unit.to_numpy(dtype=float))
    out["ev_calibration_bias"] = float((frame.ev_unit - frame.unit).mean()) if len(frame) else None
    out["ev_calibration_bias_top25"] = float((frame.nlargest(max(1, int(math.ceil(len(frame) * .25))), "ev_unit").ev_unit -
                                                 frame.nlargest(max(1, int(math.ceil(len(frame) * .25))), "ev_unit").unit).mean()) if len(frame) else None
    return out


def _gate_top(frame, pct, floor):
    subset = frame.loc[frame.hk_odds.ge(floor)]
    if subset.empty:
        return subset.copy()
    n = int(math.ceil(frame.match_id.nunique() * pct))
    return subset.sort_values(["ev_unit", "match_id", "market", "side", "line"],
                              ascending=[False, True, True, True, True], kind="mergesort").head(n).copy()


def _wave_table(frame):
    result = frame.copy()
    result["opportunity_key"] = (result.market.astype(str) + "|" + result.kind.astype(str) + "|" +
                                 result.side.astype(str) + "|" + result.line.round(6).astype(str) + "|" +
                                 result.is_star.astype(str))
    result["eligible"] = True
    result["model_id"] = result["arm"].astype(str)
    return result


def _online_run(frame, arm, gate):
    from products.settlement import settlement_pnl
    candidates = _wave_table(frame)
    if gate == "mature_q25_g060":
        water_floor, ev_floor = .60, .02
    else:
        water_floor, ev_floor = .76, .04
    # The policy itself uses wave_fixture_best for its mature history. Preselecting
    # that same best row is exact because kickoff and label maturity are constant
    # within each decision_at/match_id group (verified in the 31-window precheck).
    history = candidates.loc[
        candidates.ev_unit.gt(ev_floor) & candidates.hk_odds.ge(water_floor) &
        pd.to_numeric(candidates.legal_mask, errors="coerce").gt(0)
    ].sort_values(["decision_at", "match_id", "ev_unit", "opportunity_key"],
                  ascending=[True, True, False, True], kind="mergesort").drop_duplicates(
                      ["decision_at", "match_id"], keep="first")
    selected_parts, wave_receipts, last_meta = [], [], {}
    # One sales day per call preserves the selector's within-day shared cap while
    # keeping its raw current pool bounded; history remains continuous and expanding.
    days = list(candidates.sales_day.dropna().astype(str).drop_duplicates())
    for day_index, day in enumerate(days, 1):
        day_candidates = candidates.loc[candidates.sales_day.astype(str).eq(day)].copy()
        if gate == "mature_q25_g060":
            selected, meta = policy_module.select_v4_online(
                day_candidates, mode="live_wave", cap=5, hard_cap=5, ev_min=.02,
                q25_mode="prior_positive_ev_q25", q_quantile=.25, history_maturity="mature_only",
                history_scope="expanding", history_unit="wave_fixture_best", history_ev_floor=.02,
                history_water_min=.60, exec_water_min=.60, model_id=arm, history_model_id=arm, history=history)
        else:
            selected, meta = policy_module.select_v4_online(
                day_candidates, mode="live_wave", cap=5, hard_cap=5, ev_min=.04,
                q25_mode="disabled", history_maturity="mature_only", history_scope="expanding",
                history_unit="wave_fixture_best", history_ev_floor=.04,
                history_water_min=.76, exec_water_min=.76, model_id=arm, history_model_id=arm, history=history)
        if len(selected):
            selected_parts.append(selected)
        wave_receipts.extend(meta.get("waves", []))
        last_meta = meta
        if day_index % 100 == 0:
            print(f"[selector {arm} {gate}] {day_index}/{len(days)} sales days", flush=True)
    selected = pd.concat(selected_parts, ignore_index=True) if selected_parts else candidates.iloc[:0].copy()
    meta = {**last_meta, "waves": wave_receipts, "sales_day_calls": len(days),
            "history_compression": "exact wave_fixture_best after opportunity gate; timing parity verified"}
    selected = selected.copy()
    selected["water"] = settlement_pnl(selected.unit.to_numpy(dtype=np.float64), selected.hk_odds.to_numpy(dtype=np.float64)) if len(selected) else np.asarray([], dtype=float)
    return selected, meta


def _selector_equivalence_check(frame):
    sample = frame.loc[frame.window_id.eq("2023-24_2023-08")].copy()
    candidates = _wave_table(sample)
    direct, direct_meta = policy_module.select_v4_online(
        candidates, mode="live_wave", cap=5, hard_cap=5, ev_min=.02,
        q25_mode="prior_positive_ev_q25", q_quantile=.25, history_maturity="mature_only",
        history_scope="expanding", history_unit="wave_fixture_best", history_ev_floor=.02,
        history_water_min=.60, exec_water_min=.60, model_id="A", history_model_id="A")
    compact, compact_meta = _online_run(sample, "A", "mature_q25_g060")
    key_cols = ["sales_day", "decision_at", "match_id", "opportunity_key"]
    left = direct[key_cols].sort_values(key_cols).reset_index(drop=True)
    right = compact[key_cols].sort_values(key_cols).reset_index(drop=True)
    if not left.equals(right):
        raise AssertionError("sales-day segmented selector differs from full-window authoritative call")
    def wave_map(waves):
        return {(str(item["sales_day"]), str(item["decision_at"])): (item.get("history_n"), item.get("q25"), item.get("threshold"), item.get("selected_keys")) for item in waves}
    if wave_map(direct_meta["waves"]) != wave_map(compact_meta["waves"]):
        raise AssertionError("segmented selector history/threshold receipts differ from direct selector")
    return {"status": "PASS", "window_id": "2023-24_2023-08", "selected_rows": len(left),
            "wave_count": len(direct_meta["waves"]), "history_threshold_and_selection_parity": True}


def _paired_bootstrap(day_rows, B=2000, seed=42):
    """Resample paired consecutive seven-calendar-day blocks inside each Dev window."""
    rng = np.random.default_rng(seed)
    blocks = []
    for window, group in day_rows.groupby("window_id", sort=False):
        group = group.sort_values("day").reset_index(drop=True)
        dates = pd.to_datetime(group.day.astype(str))
        by_day = {stamp.date(): index for index, stamp in enumerate(dates)}
        for start in range(len(group)):
            start_date = dates.iloc[start]
            idx = [by_day.get((start_date + pd.Timedelta(days=offset)).date()) for offset in range(7)]
            idx = [value for value in idx if value is not None]
            if idx:
                blocks.append((window, np.asarray(idx, dtype=np.int64)))
    if not blocks:
        return {"estimate": None, "ci95_low": None, "ci95_high": None, "p_two_sided": None}
    values = day_rows.delta.to_numpy(dtype=np.float64)
    weights = day_rows.weight.to_numpy(dtype=np.float64)
    estimate = float(np.average(values, weights=weights))
    counts = max(1, int(math.ceil(len(day_rows) / 7)))
    boots = np.empty(B, dtype=np.float64)
    for index in range(B):
        sampled = [blocks[int(rng.integers(len(blocks)))][1] for _ in range(counts)]
        positions = np.concatenate(sampled)
        boots[index] = float(np.average(values[positions], weights=weights[positions]))
    low, high = np.quantile(boots, [.025, .975])
    centered = boots - boots.mean()
    p_value = min(1.0, 2 * min((1 + np.count_nonzero(centered <= -abs(estimate))) / (B + 1),
                               (1 + np.count_nonzero(centered >= abs(estimate))) / (B + 1)))
    return {"estimate": estimate, "ci95_low": float(low), "ci95_high": float(high), "p_two_sided": float(p_value)}


def _paired_rows(a_frame, b_frame, metric):
    key = ["window_id", "sales_day"]
    value = {"five_state_ll": "_ll", "five_state_rps": "_rps"}.get(metric, "water")
    l = a_frame.groupby(key, as_index=False).agg(sum_a=(value, "sum"), count_a=(value, "size"))
    r = b_frame.groupby(key, as_index=False).agg(sum_b=(value, "sum"), count_b=(value, "size"))
    merged = l.merge(r, on=key, how="outer", validate="one_to_one").fillna(0)
    merged["value_a"] = merged.sum_a / merged.count_a.clip(lower=1)
    merged["value_b"] = merged.sum_b / merged.count_b.clip(lower=1)
    merged["weight"] = merged[["count_a", "count_b"]].max(axis=1).clip(lower=1)
    merged["delta"] = merged.value_a - merged.value_b
    merged = merged.rename(columns={"sales_day": "day"})
    return merged[["window_id", "day", "delta", "weight"]]


def _make_charts(summary, combined, bootstrap_rows, perturb_rows, complexity, online_selected):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    CHARTS.mkdir(parents=True, exist_ok=True)
    CHART_DATA.mkdir(parents=True, exist_ok=True)
    arms = list(combined)
    colors = plt.cm.tab10(np.linspace(0, 1, len(arms)))
    core = pd.DataFrame([{"arm": arm, "ll": summary["L1"][arm]["all"]["five_state_logloss"],
                          "rps": summary["L1"][arm]["all"]["five_state_rps"],
                          "top25_water_per_pick": summary["L2"][arm]["bare_top25"]["water_per_pick"]} for arm in arms])
    core.to_csv(CHART_DATA / "prob_vs_tail_pareto.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(8, 6))
    for index, row in core.iterrows():
        ax.scatter(row.ll, row.top25_water_per_pick, s=50, color=colors[index]); ax.annotate(row.arm, (row.ll, row.top25_water_per_pick), fontsize=8)
    ax.set_xlabel("5-state LogLoss (lower is better)"); ax.set_ylabel("Bare Top-25% water / pick"); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(CHARTS / "P6_01_31w_prob_vs_tail_pareto.png", dpi=300); plt.close(fig)

    curves = []
    for arm in ("A", "S_blend50", "S_blend50_prior15", "S_blend50_prior30"):
        selected = online_selected[arm]
        daily = selected.assign(day=pd.to_datetime(selected.kickoff_utc, utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).sub(pd.Timedelta(hours=12)).dt.date).groupby("day", as_index=False).water.sum()
        daily["cum_water"] = daily.water.cumsum(); daily["drawdown"] = daily.cum_water - daily.cum_water.cummax(); daily["arm"] = arm; curves.append(daily)
    curve = pd.concat(curves, ignore_index=True); curve.to_csv(CHART_DATA / "online_cum_water_dd.csv", index=False, encoding="utf-8-sig")
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for arm, group in curve.groupby("arm"):
        axes[0].plot(group.day, group.cum_water, label=arm, linewidth=1)
        axes[1].plot(group.day, group.drawdown, label=arm, linewidth=1)
    axes[0].set_ylabel("Cumulative water"); axes[1].set_ylabel("Drawdown"); axes[1].set_xlabel("Sales day"); axes[0].legend(fontsize=8, ncol=2); axes[0].grid(alpha=.2); axes[1].grid(alpha=.2)
    fig.tight_layout(); fig.savefig(CHARTS / "P6_02_31w_online_policy_cum_water_dd.png", dpi=300); plt.close(fig)

    stability = []
    for arm in arms:
        frame = combined[arm]
        for season, group in frame.groupby("season"):
            for market, market_group in group.groupby("mcat"):
                from p4_eval_and_p10_plots import top_picks, daily_path
                picks = top_picks(market_group, .25); stability.append({"arm": arm, "season": season, "market": market,
                                  "layer": "Bare Top-25%", "water_per_pick": daily_path(picks)["water_per_pick"] if len(picks) else None})
        for season, group in online_selected[arm].groupby("season"):
            for market, market_group in group.groupby("mcat"):
                stability.append({"arm": arm, "season": season, "market": market, "layer": "select_v4_online q25",
                                  "water_per_pick": float(market_group.water.mean())})
    stability_df = pd.DataFrame(stability); stability_df.to_csv(CHART_DATA / "seasonal_market_stability.csv", index=False, encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    for axis, layer in zip(axes, ("Bare Top-25%", "select_v4_online q25")):
        plot = stability_df.loc[stability_df.layer.eq(layer)].pivot_table(index=["arm", "season"], columns="market", values="water_per_pick")
        image = axis.imshow(plot.to_numpy(dtype=float), aspect="auto", cmap="RdYlGn", vmin=-.2, vmax=.2)
        axis.set_title(layer); axis.set_yticks(range(len(plot.index)), [f"{a} · {s}" for a, s in plot.index], fontsize=6); axis.set_xticks(range(len(plot.columns)), plot.columns)
        fig.colorbar(image, ax=axis, label="Water / pick")
    fig.tight_layout(); fig.savefig(CHARTS / "P6_03_31w_seasonal_and_market_stability.png", dpi=300); plt.close(fig)

    forest = pd.DataFrame(bootstrap_rows); forest.to_csv(CHART_DATA / "paired_bootstrap_forest.csv", index=False, encoding="utf-8-sig")
    chosen = forest.loc[forest.metric.eq("online_policy_water_per_pick")].copy()
    fig, ax = plt.subplots(figsize=(11, 7)); y = np.arange(len(chosen))
    ax.errorbar(chosen.estimate, y, xerr=[chosen.estimate - chosen.ci95_low, chosen.ci95_high - chosen.estimate], fmt="o", capsize=3)
    ax.axvline(0, color="black", linewidth=.8); ax.set_yticks(y, chosen.comparison, fontsize=8); ax.set_xlabel("Paired delta in water / pick (95% CI)"); ax.grid(axis="x", alpha=.2)
    fig.tight_layout(); fig.savefig(CHARTS / "P6_04_31w_paired_bootstrap_forest.png", dpi=300); plt.close(fig)

    market_scale = pd.DataFrame(summary["cross_market_scale_and_q25"]); market_scale.to_csv(CHART_DATA / "cross_market_scale_q25.csv", index=False, encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5)); arms_m = list(dict.fromkeys(market_scale.arm.tolist()))
    for arm in arms_m:
        group = market_scale.loc[market_scale.arm.eq(arm)]
        axes[0].plot(group.mcat, group.mean_ev, marker="o", label=arm)
        axes[1].plot(group.mcat, group.q25_threshold_mean, marker="o", label=arm)
    axes[0].set_title("Mean predicted EV by market"); axes[1].set_title("Mature-history q25 by market"); axes[0].legend(fontsize=6); axes[0].grid(alpha=.2); axes[1].grid(alpha=.2)
    fig.tight_layout(); fig.savefig(CHARTS / "P6_05_31w_cross_market_scale_and_q25.png", dpi=300); plt.close(fig)

    perturb = pd.DataFrame(perturb_rows); perturb.to_csv(CHART_DATA / "s_local_perturb_and_complexity.csv", index=False, encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    cards = perturb.loc[perturb.scope.eq("local_card_only_perturb")]
    if len(cards):
        grouped = cards.groupby("delta_abs", as_index=False).agg(card_prob_mad=("card_only_prob_mad", "mean"), jaccard=("card_top25_jaccard", "mean"))
        axes[0].plot(grouped.delta_abs, grouped.card_prob_mad, marker="o", label="Card probability MAD")
        axes[0].plot(grouped.delta_abs, 1 - grouped.jaccard, marker="s", label="1 - Card Top-25 Jaccard")
    axes[0].set_xlabel("Absolute quote shock"); axes[0].legend(fontsize=8); axes[0].grid(alpha=.2)
    axes[1].bar(["Total fit sec", "Total model MB"], [complexity["total_fit_seconds"], complexity["total_model_bytes"] / (1024 * 1024)])
    axes[1].set_title("31-window S complexity"); axes[1].grid(axis="y", alpha=.2)
    fig.tight_layout(); fig.savefig(CHARTS / "P6_06_31w_s_local_perturb_and_complexity.png", dpi=300); plt.close(fig)


def _jaccard_top(frame_a, frame_b, pct=.25):
    if not len(frame_a) or not len(frame_b):
        return None
    count = min(int(math.ceil(min(len(frame_a), len(frame_b)) * pct)), len(frame_a), len(frame_b))
    a = set(frame_a.nlargest(count, "ev_unit").match_id.astype("int64"))
    b = set(frame_b.nlargest(count, "ev_unit").match_id.astype("int64"))
    return float(len(a & b) / len(a | b)) if a | b else 1.0


def _perturb_s(folds, combined):
    rows = []
    for wi, window in enumerate(folds, 1):
        folder = OUT / window
        meta = json.loads((folder / "S_card_expert.meta.json").read_text(encoding="utf-8"))
        model = _model_load(folder / "S_card_expert.lgb.txt")
        train, valid = folds[window]
        card = valid.mcat.eq("card").to_numpy()
        _, _, base_mask = five_state_geometry(valid)
        base_prior = _row_prior(valid[MP].to_numpy(dtype=np.float64), base_mask)
        baseline_expert = pd.read_parquet(folder / "S_replace.parquet")[PRED_COLS].to_numpy(dtype=np.float64)
        baseline_blend = pd.read_parquet(folder / "S_blend50.parquet")[PRED_COLS].to_numpy(dtype=np.float64)
        base_a = valid[A_COLS].to_numpy(dtype=np.float64)
        original_theory = b4.market_features(valid, preserve_eff=False)
        cases = [(mode, float(delta)) for mode in b4.MODES for delta in b4.DELTAS if delta != 0]
        for ci, (mode, delta) in enumerate(cases, 1):
            changed, theory = b4.shock(valid, mode, delta, seed=42, original_theory=original_theory, return_features=True)
            _, _, changed_mask = five_state_geometry(changed)
            prior = _row_prior(theory[MP].to_numpy(dtype=np.float64), changed_mask)
            expert = _model_predict(model, changed.loc[:, meta["feature_cols"]].to_numpy(dtype=np.float64), changed_mask, prior)
            replace = base_a.copy(); replace[card] = expert[card]
            blend = base_a.copy(); blend[card] = blend_legal(base_a[card], expert[card], changed_mask[card], .5)
            card_base = pd.DataFrame({"match_id": valid.loc[card, "match_id"].to_numpy(dtype=np.int64),
                                      "ev_unit": baseline_expert[card] @ UNITS})
            card_new = pd.DataFrame({"match_id": valid.loc[card, "match_id"].to_numpy(dtype=np.int64),
                                     "ev_unit": expert[card] @ UNITS})
            full_base = pd.DataFrame({"match_id": valid.match_id.to_numpy(dtype=np.int64), "ev_unit": baseline_blend @ UNITS})
            full_new = pd.DataFrame({"match_id": valid.match_id.to_numpy(dtype=np.int64), "ev_unit": blend @ UNITS})
            rows.append({"window_id": window, "mode": mode, "delta": delta, "delta_abs": abs(delta), "scope": "local_card_only_perturb",
                         "card_only_prob_mad": float(np.abs(expert[card] - baseline_expert[card]).mean()),
                         "full_pool_prob_mad": float(np.abs(blend - baseline_blend).mean()),
                         "card_top25_jaccard": _jaccard_top(card_base, card_new), "mcat": "card",
                         "full_pool_top25_jaccard": _jaccard_top(full_base, full_new),
                         "route_index": ci})
        print(f"[perturb {wi}/31] {window}: 48 routes completed", flush=True)
    return rows


def evaluate_all(a, xgb, windows, folds, features):
    from products.settlement import settlement_pnl
    from p4_eval_and_p10_plots import daily_path, top_picks, metrics
    ledger = _read_ledger()
    batch = ledger["batches"]["batch2_authorized_rerun"]
    if batch.get("status") != "VERIFIED_31W" or batch.get("total_new_fits") != 31:
        raise RuntimeError("evaluation requires exactly 31 Batch 2 fits and VERIFIED manifests")
    if any(json.loads((OUT / window / "window_manifest.json").read_text(encoding="utf-8")).get("state") != "VERIFIED" for window in windows):
        raise RuntimeError("not all window manifests are VERIFIED")
    for window in windows:
        folder = OUT / window
        manifest_path = folder / "window_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        meta_path = folder / "S_card_expert.meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        replace_sha = sha_file(folder / "S_replace.parquet")
        blend_sha = sha_file(folder / "S_blend50.parquet")
        meta.update({"infer_seconds": manifest.get("infer_seconds", meta.get("infer_seconds")),
                     "in_memory_vs_cold_max_abs_diff": manifest["in_memory_vs_cold_max_abs_diff"],
                     "cold_load_vs_saved_oof_max_abs_diff": manifest["cold_load_vs_saved_oof_max_abs_diff"],
                     "S_replace_sha256": replace_sha, "S_blend50_sha256": blend_sha})
        atomic_json(meta_path, meta)
        manifest["meta_sha256"] = sha_file(meta_path)
        atomic_json(manifest_path, manifest)
        atomic_json(folder / "receipt.json", {"window_id": window, "seed": 42, "fit_count": 1,
            "state": "VERIFIED", "model_sha256": manifest["model_sha256"], "meta_sha256": manifest["meta_sha256"],
            "S_replace_sha256": replace_sha, "S_blend50_sha256": blend_sha,
            "in_memory_vs_cold_max_abs_diff": manifest["in_memory_vs_cold_max_abs_diff"],
            "cold_load_vs_saved_oof_max_abs_diff": manifest["cold_load_vs_saved_oof_max_abs_diff"],
            "fit_seconds": meta["fit_seconds"], "infer_seconds": meta["infer_seconds"],
            "train_card_rows": meta["train_card_rows"], "val_card_rows": meta["val_card_rows"]})
    print("[eval 1/7] building seven fixed probability arms", flush=True)
    base_frame = a.copy()
    left = a[KEYS].copy(); right = xgb[KEYS + [f"{state}_seed_{seed}" for seed in SEED_IDS for state in PRED_COLS]].copy()
    left.match_id = left.match_id.to_numpy(dtype=np.int64); right.match_id = right.match_id.to_numpy(dtype=np.int64)
    left.line = pd.to_numeric(left.line).round(6); right.line = pd.to_numeric(right.line).round(6)
    aligned_xgb = left.merge(right, on=KEYS, how="left", validate="one_to_one", sort=False)
    if len(aligned_xgb) != len(a) or aligned_xgb[[f"{state}_seed_{seed}" for seed in SEED_IDS for state in PRED_COLS]].isna().any().any():
        raise ValueError("XGB five-seed OOF failed exact alignment")
    dual = np.mean(np.stack([a[A_COLS].to_numpy(dtype=np.float64)] +
                            [a[[f"{state}_seed_{seed}" for state in PRED_COLS]].to_numpy(dtype=np.float64) for seed in SEED_IDS] +
                            [aligned_xgb[[f"{state}_seed_{seed}" for state in PRED_COLS]].to_numpy(dtype=np.float64) for seed in SEED_IDS], axis=0), axis=0)
    s_parts = [pd.read_parquet(OUT / window / "S_blend50.parquet") for window in windows]
    s_frame = pd.concat(s_parts, ignore_index=True)
    combined_oof_path = OUT / "big5_live_S_31w_seed42_oof.parquet"
    temp_oof_path = combined_oof_path.with_suffix(".tmp.parquet")
    s_frame.to_parquet(temp_oof_path, index=False)
    os.replace(temp_oof_path, combined_oof_path)
    base_keys = a[KEYS].copy(); s_keys = s_frame[KEYS].copy()
    base_keys.match_id = base_keys.match_id.to_numpy(dtype=np.int64); s_keys.match_id = s_keys.match_id.to_numpy(dtype=np.int64)
    base_keys.line = pd.to_numeric(base_keys.line).round(6); s_keys.line = pd.to_numeric(s_keys.line).round(6)
    index_map = base_keys.reset_index(names="_base_order").merge(s_keys, on=KEYS, how="outer", validate="one_to_one", indicator=True)
    if len(index_map) != 184534 or not index_map._merge.eq("both").all():
        raise ValueError("S 31-window OOF failed exact A alignment")
    index_map = index_map.sort_values("_base_order")
    s_probs = s_frame.iloc[index_map._base_order.to_numpy(dtype=np.int64)][PRED_COLS].to_numpy(dtype=np.float64)
    _, _, masks = five_state_geometry(base_frame)
    prior = _row_prior(base_frame[MP].to_numpy(dtype=np.float64), masks)
    a_probs = base_frame[A_COLS].to_numpy(dtype=np.float64)
    arms_p = {"A": a_probs, "DUAL_eq_ref": dual, "S_blend50": s_probs,
              "A_prior15": .85 * a_probs + .15 * prior, "A_prior30": .70 * a_probs + .30 * prior,
              "S_blend50_prior15": .85 * s_probs + .15 * prior,
              "S_blend50_prior30": .70 * s_probs + .30 * prior}
    combined = {}
    for arm, probabilities in arms_p.items():
        probabilities = probabilities.copy()
        probabilities[~(((masks[:, None] >> np.arange(5)) & 1).astype(bool))] = 0.0
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        contract = validate_probs(probabilities, masks)
        frame = make_arm_frame(base_frame, probabilities, arm)
        frame["_state"] = np.searchsorted(UNITS, frame.unit.to_numpy(dtype=np.float64)).astype(np.int64)
        one_hot = np.eye(5)[frame._state.to_numpy(dtype=np.int64)]
        frame["_ll"] = -np.log(np.clip(probabilities[np.arange(len(frame)), frame._state.to_numpy(dtype=np.int64)], 1e-15, 1.0))
        frame["_rps"] = np.sum((np.cumsum(probabilities, axis=1)[:, :4] - np.cumsum(one_hot, axis=1)[:, :4]) ** 2, axis=1) / 4
        frame["max_illegal_mass"] = contract["max_illegal_mass"]
        frame["max_sum_err"] = contract["max_sum_err"]
        combined[arm] = frame
    print("[eval 2/7] L1/L2 probability, market, season and fixed Top-K metrics", flush=True)
    summary = {"status": "EVALUATED_31W_DEV_RESEARCH", "scope": "exposed Dev 31-window research validation; not an independent blind test",
               "acceptance_boundaries": {"oof_policy_replay": "VERIFIED_31W", "s_expert_local_cold_load": "VERIFIED_31W",
                   "full_combo_e2e_cold_load": "BLOCKED_MISSING_A_HISTORICAL_WEIGHTS",
                   "s_local_card_perturbation": "VERIFIED_31W_CARD_ONLY", "global_perturbation": "A_5SEED_REF_ONLY_NOT_SINGLE_SEED_COMBO"},
               "protocol": {"windows": list(windows), "rows": 184534, "season_2026_27_rows": 0, "feature_cols": features,
                            "feature_cols_sha256": sha_value(features), "policy_py_sha256": sha_file(Path(r"D:\euro_football_pipeline\products\policy.py")),
                            "combined_S_oof_path": str(combined_oof_path), "combined_S_oof_sha256": sha_file(combined_oof_path),
                            "arms": list(arms_p), "dual_reference": "equal-weight average of five B04_B and five B04_C_XGB probability vectors"},
               "L1": {}, "L2": {}, "stability": {}, "policy": {}, "cross_market_scale_and_q25": [],
               "representative_p3_overlap": [], "bootstrap": {}, "perturbation": {}, "complexity": {}}
    for arm, frame in combined.items():
        all_stats = _score_metrics(frame)
        market_stats = {market: _score_metrics(group) for market, group in frame.groupby("mcat", sort=True)}
        calibration = {}
        for market, group in [("all", frame), *[(str(m), g) for m, g in frame.groupby("mcat", sort=True)]]:
            tail = group.nlargest(max(1, math.ceil(len(group) * .25)), "ev_unit")
            calibration[market] = {"mean_ev_minus_unit": float((group.ev_unit - group.unit).mean()),
                                   "tail25_mean_ev_minus_unit": float((tail.ev_unit - tail.unit).mean())}
        summary["L1"][arm] = {"all": all_stats, "by_market": market_stats, "ev_calibration_bias": calibration}
        picks = {}
        for pct in (.25, .15, .10):
            selected = top_picks(frame, pct)
            picks[f"bare_top{int(pct*100)}"] = daily_path(selected)
        picks["gate60_top25"] = daily_path(_gate_top(frame, .25, .60).sort_values(["kickoff_utc", "match_id"]))
        picks["gate76_top25"] = daily_path(_gate_top(frame, .25, .76).sort_values(["kickoff_utc", "match_id"]))
        summary["L2"][arm] = {"ic": all_stats["ic_ev_unit"], "top5pct_ic": all_stats["top5pct_ic"], **picks}
        summary["stability"][arm] = {"by_season": {}, "by_market": {}}
        for season, group in frame.groupby("season", sort=True):
            selected = top_picks(group, .25)
            summary["stability"][arm]["by_season"][str(season)] = {"rows": int(len(group)), "metrics": _score_metrics(group), "bare_top25": daily_path(selected)}
        for market, group in frame.groupby("mcat", sort=True):
            summary["stability"][arm]["by_market"][str(market)] = {"rows": int(len(group)), "metrics": _score_metrics(group), "bare_top25": daily_path(top_picks(group, .25))}
        for market, group in frame.groupby("mcat", sort=True):
            summary["cross_market_scale_and_q25"].append({"arm": arm, "mcat": str(market), "mean_ev": float(group.ev_unit.mean()),
                "median_ev": float(group.ev_unit.median()), "p95_ev": float(group.ev_unit.quantile(.95)),
                "q25_threshold_mean": None})
    print("[eval 3/7] authoritative 31-window expanding mature-history selector", flush=True)
    summary["selector_optimized_call_equivalence"] = _selector_equivalence_check(combined["A"])
    policy_waves = {"policy_py_sha256": summary["protocol"]["policy_py_sha256"], "history_scope": "expanding",
                    "history_maturity": "mature_only", "window_count": 31, "arms": {}}
    online_selected = {}
    for arm, frame in combined.items():
        policy_waves["arms"][arm] = {}
        for gate in ("mature_q25_g060", "fixed_gate_g076_ev004"):
            selected, meta = _online_run(frame, arm, gate)
            print(f"[selector {arm} {gate}] sales_days={meta.get('sales_day_calls')} waves={len(meta.get('waves', []))} picks={len(selected)}", flush=True)
            online_selected[(arm, gate)] = selected
            for wave in meta.get("waves", []):
                wave["arm"] = arm; wave["gate"] = gate
            policy_waves["arms"][arm][gate] = meta
            result = daily_path(selected)
            if len(selected):
                result["market_exposure"] = selected.mcat.value_counts(normalize=True).to_dict()
                result["market_water"] = selected.groupby("mcat").water.sum().to_dict()
                result["market_picks"] = selected.mcat.value_counts().to_dict()
            waves = meta.get("waves", [])
            first_by_day = {}
            for wave in waves:
                first_by_day.setdefault(str(wave["sales_day"]), wave)
            result["first_wave_exhaustion_rate"] = float(np.mean([item.get("remaining_after") == 0 for item in first_by_day.values()])) if first_by_day else 0.0
            result["q25_threshold_summary"] = {"n_waves": sum(w.get("q25") is not None for w in waves),
                "mean": float(np.mean([w["q25"] for w in waves if w.get("q25") is not None])) if any(w.get("q25") is not None for w in waves) else None,
                "median": float(np.median([w["q25"] for w in waves if w.get("q25") is not None])) if any(w.get("q25") is not None for w in waves) else None}
            summary["policy"].setdefault(arm, {})[gate] = result
            if gate == "mature_q25_g060":
                q_values = [wave["q25"] for wave in waves if wave.get("q25") is not None]
                for scale_row in summary["cross_market_scale_and_q25"]:
                    if scale_row["arm"] == arm:
                        scale_row["q25_threshold_mean"] = float(np.mean(q_values)) if q_values else None
            for market, group in selected.groupby("mcat", sort=True):
                summary["stability"][arm].setdefault("online_by_market", {}).setdefault(gate, {})[str(market)] = daily_path(group)
            for season, group in selected.groupby("season", sort=True):
                summary["stability"][arm].setdefault("online_by_season", {}).setdefault(gate, {})[str(season)] = daily_path(group)
    wave_path = OUT.parent / "p6_s31w_policy_waves.json"
    atomic_json(wave_path, _safe_json(policy_waves))
    summary["policy_waves"] = {"path": str(wave_path), "sha256": sha_file(wave_path), "bytes": wave_path.stat().st_size}
    print("[eval 4/7] paired seven-day bootstrap B=2000", flush=True)
    pairs = [("S_blend50", "A"), ("S_blend50_prior15", "A"), ("S_blend50_prior30", "A"), ("A_prior15", "A"),
             ("A_prior30", "A"), ("S_blend50_prior15", "S_blend50"), ("S_blend50_prior30", "S_blend50"),
             ("S_blend50", "DUAL_eq_ref"), ("S_blend50_prior15", "DUAL_eq_ref"), ("S_blend50_prior30", "DUAL_eq_ref")]
    bootstrap_rows = []
    for left_arm, right_arm in pairs:
        for metric in ("five_state_ll", "five_state_rps", "bare_top25_water_per_pick", "online_policy_water_per_pick"):
            if metric.startswith("bare"):
                left_frame = top_picks(combined[left_arm], .25); right_frame = top_picks(combined[right_arm], .25)
            elif metric.startswith("online"):
                left_frame = online_selected[(left_arm, "mature_q25_g060")]; right_frame = online_selected[(right_arm, "mature_q25_g060")]
            else:
                left_frame, right_frame = combined[left_arm], combined[right_arm]
            daily = _paired_rows(left_frame, right_frame, metric)
            ci = _paired_bootstrap(daily, B=2000, seed=42)
            bootstrap_rows.append({"comparison": f"{left_arm} vs {right_arm}", "metric": metric, **ci})
    for metric in sorted({row["metric"] for row in bootstrap_rows}):
        indices = [index for index, row in enumerate(bootstrap_rows) if row["metric"] == metric]
        from p4_eval_and_p10_plots import holm, bh
        pvals = [bootstrap_rows[index]["p_two_sided"] or 1.0 for index in indices]
        for index, p_h, p_b in zip(indices, holm(pvals), bh(pvals)):
            bootstrap_rows[index]["p_holm"] = float(p_h); bootstrap_rows[index]["p_bh"] = float(p_b)
    summary["bootstrap"] = {"B": 2000, "seed": 42, "method": "paired 7-calendar-day moving blocks within each Dev window, same sales-day alignment", "comparisons": bootstrap_rows}
    print("[eval 5/7] six-window P3 parity and S card-only 48-route perturbation", flush=True)
    old_windows = ["2023-24_2023-09", "2023-24_2023-11", "2024-25_2025-02", "2024-25_2025-03", "2025-26_2025-10", "2025-26_2025-11"]
    for window in old_windows:
        old_path = Path(r"D:\euro_football_pipeline\artifacts\m4_pred_arch\p3_runs\big5_live") / window / "S_blend50.parquet"
        new_path = OUT / window / "S_blend50.parquet"
        old = pd.read_parquet(old_path); new = pd.read_parquet(new_path)
        keys = ["window_id", "match_id", "market", "side", "line"]
        old["match_id"] = old.match_id.to_numpy(dtype=np.int64); new["match_id"] = new.match_id.to_numpy(dtype=np.int64)
        old["line"] = pd.to_numeric(old.line).round(6); new["line"] = pd.to_numeric(new.line).round(6)
        joined = old[keys + PRED_COLS].merge(new[keys + PRED_COLS], on=keys, how="outer", validate="one_to_one", indicator=True, suffixes=("_old", "_new"))
        if len(joined) != len(old) or not joined._merge.eq("both").all():
            raise ValueError(f"P3 overlap key mismatch {window}")
        diff = max(float(np.max(np.abs(joined[f"{c}_old"] - joined[f"{c}_new"]), initial=0.0)) for c in PRED_COLS)
        summary["representative_p3_overlap"].append({"window_id": window, "rows": len(joined), "max_abs_diff": diff})
    perturb_rows = _perturb_s(folds, combined)
    ref_path = Path(r"D:\euro_football_pipeline\artifacts\m3_final_val\local_t20_lgbm\big5_live_B04_B_5state_init_score_perturb.json")
    summary["perturbation"] = {"scope": "local_card_only_perturb", "routes_per_window": 48, "window_count": 31,
        "reference_A_5seed_path": str(ref_path), "reference_A_5seed_separate_not_mixed": True,
        "by_delta_abs": pd.DataFrame(perturb_rows).groupby("delta_abs").agg(
            card_only_prob_mad=("card_only_prob_mad", "mean"), full_pool_prob_mad=("full_pool_prob_mad", "mean"),
            card_top25_jaccard=("card_top25_jaccard", "mean"), full_pool_top25_jaccard=("full_pool_top25_jaccard", "mean")).reset_index().to_dict("records")}
    print("[eval 6/7] complexity and CSV/PNG export", flush=True)
    metas = [json.loads((OUT / window / "S_card_expert.meta.json").read_text(encoding="utf-8")) for window in windows]
    complexity = {"total_new_fits": batch["total_new_fits"], "total_fit_seconds": float(sum(x["fit_seconds"] for x in metas)),
        "mean_fit_seconds": float(np.mean([x["fit_seconds"] for x in metas])), "mean_infer_seconds": float(np.mean([x["infer_seconds"] for x in metas])),
        "total_model_bytes": int(sum(x["model_bytes"] for x in metas)), "mean_model_bytes": float(np.mean([x["model_bytes"] for x in metas])),
        "peak_rss_mb_max": float(np.nanmax([x["peak_rss_mb"] for x in metas if x["peak_rss_mb"] is not None])) if any(x["peak_rss_mb"] is not None for x in metas) else None}
    summary["complexity"] = complexity
    online_reference = {arm: online_selected[(arm, "mature_q25_g060")] for arm in combined}
    _make_charts(summary, combined, bootstrap_rows, perturb_rows, complexity, online_reference)
    summary["chart_files"] = [str(CHARTS / name) for name in [
        "P6_01_31w_prob_vs_tail_pareto.png", "P6_02_31w_online_policy_cum_water_dd.png",
        "P6_03_31w_seasonal_and_market_stability.png", "P6_04_31w_paired_bootstrap_forest.png",
        "P6_05_31w_cross_market_scale_and_q25.png", "P6_06_31w_s_local_perturb_and_complexity.png"]]
    # Small git receipt; per-wave selector details are kept in the local asset directory.
    safe = _safe_json(summary)
    atomic_json(SUMMARY, safe)
    print(f"[eval 7/7] summary={SUMMARY.stat().st_size} bytes, charts=6, waves={wave_path.stat().st_size} bytes", flush=True)


def _safe_json(value):
    if isinstance(value, dict):
        return {str(key): _safe_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_json(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def main():
    set_below_normal()
    a, xgb, windows, folds, features = load_inputs()
    check = precheck(a, xgb, windows, folds, features)
    print(f"PRECHECK PASS windows={check['window_count']} rows={check['val_rows']} card_coverage={check['A_seed42_covered_rows']} feature_sha={check['feature_cols_sha256']}", flush=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("precheck", "canary", "remaining", "evaluate"), default="precheck")
    phase = parser.parse_args().phase
    if phase == "canary":
        run_canary(windows, folds, features, check)
    elif phase == "remaining":
        run_remaining(windows, folds, features)
    elif phase == "evaluate":
        evaluate_all(a, xgb, windows, folds, features)


if __name__ == "__main__":
    main()
