"""P0 接手核验与 P4 零模型训练输入截断审计（运行需设置 PYTHONPATH 含工作树根目录）。"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "research/experiments/EXP-V4-PRED-ARCH"
LIVE_ROOT = Path(r"D:\euro_football_pipeline\artifacts\m4_pred_arch\p3_runs")
LIVE_DIR = LIVE_ROOT / "big5_live"
DATA_PATH = Path(r"D:\euro_football_pipeline\artifacts\m3_final_val\t20_pack\big5_live_dev_clean.parquet")
BASE_A_PATH = Path(r"D:\euro_football_pipeline\artifacts\m3_final_val\local_t20_lgbm\big5_live_B04_B_5state_init_score.parquet")
WINDOWS = ["2023-24_2023-09", "2023-24_2023-11", "2024-25_2025-02", "2024-25_2025-03", "2025-26_2025-10", "2025-26_2025-11"]
ARMS = ["A", "A+L_eq", "C", "D", "DC", "L", "N", "N+L_eq", "S_blend50", "S_replace"]
P_COLS = ["p_loss", "p_half_loss", "p_push", "p_half_win", "p_win"]
KEYS = ["window_id", "match_id", "market", "side", "line"]
UNITS = np.asarray([-1., -.5, 0., .5, 1.], dtype=np.float64)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def signature_sha(value) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def write_json(path: Path, payload):
    path.write_text(json.dumps(clean_json(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def progress(done, total, label, started):
    elapsed = time.perf_counter() - started
    eta = elapsed / max(done, 1) * max(total - done, 0)
    print(f"[{done}/{total}] {label} | 已用 {elapsed:.1f}s | 预计剩余 {eta:.1f}s", flush=True)


def probs_of(frame):
    return frame.loc[:, P_COLS].to_numpy(dtype=np.float64)


def logloss(frame):
    y = np.searchsorted(UNITS, frame.unit.to_numpy(dtype=np.float64)).astype(np.int64)
    p = np.clip(probs_of(frame), 1e-300, 1.0)
    return float(-np.log(p[np.arange(len(frame)), y]).mean()) if len(frame) else None


def bare_top(frame, fraction=.25):
    n = max(1, int(np.ceil(len(frame) * fraction))) if len(frame) else 0
    z = frame.sort_values(["ev_unit", "match_id"], ascending=[False, True], kind="mergesort").head(n)
    return {"n": int(len(z)), "unit_per_pick": float(z.unit.mean()) if len(z) else None,
            "water_per_pick": float(z.water.mean()) if len(z) and "water" in z else None}


def top_picks(frame, fraction=.25):
    x = frame.sort_values(["match_id", "ev_unit", "market", "side", "line"],
                          ascending=[True, False, True, True, True], kind="mergesort").drop_duplicates("match_id")
    n = int(np.ceil(frame.match_id.nunique() * fraction))
    return x.sort_values(["ev_unit", "match_id", "market", "side", "line"],
                         ascending=[False, True, True, True, True], kind="mergesort").head(n)


def p0_audit(base, plan, feat_cols, data_sha):
    ledger_path = EXP / "receipts/live_fit_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8-sig"))
    ledger_total_ok = int(ledger.get("total_new_fits", -1)) == 36
    code_sha = {
        "preprocessing": sha(EXP / "p3_preprocessing.py"),
        "runner": sha(EXP / "p3_models_and_runner.py"),
    }
    sig_base = {"data_sha256": data_sha, "feature_cols": feat_cols, "code_sha256": code_sha, "track": "big5_live", "seed": 42}
    file_rows, key_sets, merged = [], {}, {}
    prob_rows, a_diffs, d_diagnostics, l_diagnostics = {}, [], {}, {}
    for wi, window in enumerate(WINDOWS, 1):
        folder = LIVE_DIR / window
        per_arm = {}
        for arm in ARMS:
            path = folder / f"{arm}.parquet"
            receipt_path = folder / f"{arm}.receipt.json"
            receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.is_file() else {}
            actual_sha = sha(path) if path.is_file() else None
            frame = pd.read_parquet(path) if path.is_file() else pd.DataFrame()
            if "match_id" in frame:
                frame["match_id"] = pd.to_numeric(frame.match_id, errors="raise").astype("int64")
            keys = frame.loc[:, KEYS].copy() if len(frame) else pd.DataFrame(columns=KEYS)
            if len(keys):
                keys["line"] = pd.to_numeric(keys.line, errors="raise").round(6)
            key_index = pd.MultiIndex.from_frame(keys)
            expected_signature = signature_sha({**sig_base, "window": window, "arm": arm})
            expected_feature_sha = signature_sha(feat_cols)
            ledger_row = ledger.get("windows", {}).get(window, {}).get(arm, {})
            receipt_ok = actual_sha == receipt.get("oof_sha256") == ledger_row.get("oof_sha256")
            signature_ok = receipt.get("signature_sha256") == expected_signature
            data_ok = receipt.get("data_sha256") == data_sha
            feature_ok = receipt.get("feature_cols_sha256") == expected_feature_sha
            file_rows.append({"window": window, "arm": arm, "exists": path.is_file(), "rows": int(len(frame)),
                              "actual_sha256": actual_sha, "receipt_oof_sha256": receipt.get("oof_sha256"),
                              "ledger_oof_sha256": ledger_row.get("oof_sha256"), "sha_byte_match": receipt_ok,
                              "data_sha_match": data_ok, "feature_cols_sha_match": feature_ok,
                              "signature_sha_match": signature_ok,
                              "receipt_data_sha256": receipt.get("data_sha256"),
                              "receipt_feature_cols_sha256": receipt.get("feature_cols_sha256"),
                              "receipt_signature_sha256": receipt.get("signature_sha256"),
                              "expected_signature_sha256": expected_signature})
            per_arm[arm] = frame
            key_sets[(window, arm)] = key_index
        anchor = per_arm["A"]
        merged[window] = per_arm
        if len(anchor):
            from products.settlement import five_state_geometry
            _, _, mask = five_state_geometry(anchor)
            for arm, frame in per_arm.items():
                if not len(frame):
                    continue
                _, _, arm_mask = five_state_geometry(frame)
                p = probs_of(frame)
                legal = ((arm_mask[:, None] >> np.arange(5)) & 1).astype(bool)
                sums = p.sum(axis=1)
                ev_err = float(np.max(np.abs(frame.ev_unit.to_numpy(dtype=np.float64) - p @ UNITS), initial=0.0))
                unb_err = float(np.max(np.abs(frame.prob_unb.to_numpy(dtype=np.float64) - p[:, 2:].sum(axis=1)), initial=0.0))
                prob_rows[f"{window}/{arm}"] = {"n": int(len(frame)), "max_illegal_mass": float(np.max(np.abs(p[~legal]), initial=0.0)),
                    "max_sum_err": float(np.max(np.abs(sums - 1.0), initial=0.0)), "max_ev_err": ev_err, "max_prob_unb_err": unb_err}
            base_a = pd.read_parquet(BASE_A_PATH)
            ref = base_a.loc[base_a.window_id.eq(window)].copy()
            pcols = [f"{c}_seed_42" for c in P_COLS]
            left = anchor.loc[:, KEYS + P_COLS].copy(); right = ref.loc[:, KEYS + pcols].copy()
            left["match_id"] = pd.to_numeric(left.match_id).astype("int64")
            right["match_id"] = pd.to_numeric(right.match_id).astype("int64")
            left["line"] = pd.to_numeric(left.line).round(6); right["line"] = pd.to_numeric(right.line).round(6)
            joined = left.merge(right, on=KEYS, how="outer", validate="one_to_one", indicator=True)
            if joined._merge.eq("both").all():
                a_diffs.append(float(np.max(np.abs(joined[P_COLS].to_numpy(dtype=np.float64) - joined[pcols].to_numpy(dtype=np.float64)), initial=0.0)))
            else:
                a_diffs.append(None)
        if "D" in per_arm and len(per_arm["D"]):
            rec = json.loads((folder / "D.receipt.json").read_text(encoding="utf-8"))
            d_diagnostics[window] = (rec.get("diagnostics") or {})
        if "DC" in per_arm and len(per_arm["DC"]):
            rec = json.loads((folder / "DC.receipt.json").read_text(encoding="utf-8"))
            d_diagnostics[window + "/DC"] = (rec.get("diagnostics") or {})
        if "L" in per_arm and len(per_arm["L"]):
            rec = json.loads((folder / "L.receipt.json").read_text(encoding="utf-8"))
            info = rec.get("model_params_info") or {}
            l_diagnostics[window] = {k: info.get(k) for k in ("success", "nit", "loss_init", "loss_final", "grad_inf_norm", "n_params")}
        progress(wi, len(WINDOWS), f"P0 OOF / receipt 核验 {window}", p0_audit.started)
    # 全窗键与行级边界。
    all_keys = pd.concat([merged[w]["A"].loc[:, KEYS] for w in WINDOWS], ignore_index=True)
    all_keys["match_id"] = pd.to_numeric(all_keys.match_id).astype("int64")
    all_keys["line"] = pd.to_numeric(all_keys.line).round(6)
    keys_unique = not all_keys.duplicated(KEYS).any()
    common_keys = all(set(key_sets[(w, arm)].tolist()) == set(key_sets[(w, "A")].tolist()) for w in WINDOWS for arm in ARMS)
    all_rows = int(len(all_keys)); match_count = int(all_keys.match_id.nunique())
    seasons = pd.concat([merged[w]["A"].season.astype(str) for w in WINDOWS], ignore_index=True) if all_rows else pd.Series(dtype=str)
    ledger_fits = sum(int(v.get("new_fits", 0)) for w in ledger.get("windows", {}).values() for v in w.values())
    # 首窗解析梯度使用真实训练折前 200 行及真实五态几何先验，不拟合模型。
    cfg = base.load_config()
    frame = base.prepare(pd.read_parquet(DATA_PATH), "big5_live", cfg, allow_m008_floor_proxy=True)
    frame = base.b4.enrich(base.b4.contract_quotes(frame), "B04_B")
    window_defs = {name: (frame.loc[tr].reset_index(drop=True), frame.loc[val].assign(window_id=name).reset_index(drop=True))
                   for name, tr, val in base.windows(frame, cfg, 0)}
    tr, _ = window_defs[WINDOWS[0]]
    from products.settlement import five_state_geometry
    from p3_preprocessing import ComboPreprocessor
    _, _, mask = five_state_geometry(tr.iloc[:200])
    y = np.searchsorted(UNITS, tr.unit.iloc[:200].to_numpy(dtype=np.float64)).astype(np.int64)
    gradient_prep = ComboPreprocessor(feat_cols).fit(tr)
    gradient_x = gradient_prep.transform(tr.iloc[:200])
    gradient_error = base.runner.check_analytic_gradient(gradient_x, y, mask,
                                                         tr.iloc[:200].loc[:, base.runner.MP].to_numpy(dtype=np.float64))
    # P6 资产盘点：在整个 p3_runs 下按实际后缀扫描，扩展名不推断资产类型。
    all_files = [p for p in LIVE_ROOT.rglob("*") if p.is_file()]
    ext_counts = {}
    for p in all_files:
        ext_counts[p.suffix.lower()] = ext_counts.get(p.suffix.lower(), 0) + 1
    weight_ext = {".txt", ".pkl", ".joblib", ".npz", ".model", ".booster", ".bin"}
    weight_files = [str(p) for p in all_files if p.suffix.lower() in weight_ext]
    weight_content_hits = [str(p) for p in all_files if p.suffix.lower() in {".json", ".txt", ".pkl", ".joblib", ".npz", ".model", ".booster", ".bin"}
                          and any(token in p.name.lower() for token in ("weight", "booster", "model", "preprocess", "scaler"))]
    # P4/P5 三处前任缺陷的输入事实。
    summary = json.loads((EXP / "receipts/live_p4_p5_summary.json").read_text(encoding="utf-8"))
    chart_dir = EXP / "receipts/live_chart_data"
    perturb = pd.concat([pd.read_csv(p, encoding="utf-8-sig") for p in chart_dir.glob("*.csv") if "perturb" in p.name], ignore_index=True)
    p4_source = (EXP / "p4_eval_and_p10_plots.py").read_text(encoding="utf-8")
    from products.settlement import settlement_pnl
    water_source = pd.concat([window_defs[w][1].loc[:, KEYS + ["unit", "hk_odds"]] for w in WINDOWS], ignore_index=True)
    water_source["match_id"] = pd.to_numeric(water_source.match_id).astype("int64")
    water_source["water"] = settlement_pnl(water_source.unit.to_numpy(dtype=np.float64), water_source.hk_odds.to_numpy(dtype=np.float64))
    water_sums = {}
    for arm in ARMS:
        values = []
        for w in WINDOWS:
            aligned = merged[w][arm].loc[:, KEYS].merge(water_source.loc[water_source.window_id.eq(w)], on=KEYS, how="left", validate="one_to_one")
            values.extend(aligned.water.to_numpy(dtype=np.float64))
        water_sums[arm] = float(np.sum(values))
    perturb_windows = sorted(p.name for p in LIVE_DIR.iterdir() if p.is_dir() and any(
        f.name.startswith("perturb_") and f.name != "perturb_A_5seed_ref.json" for f in p.glob("perturb_*.json")))
    full_pool_rows = int(sum(len(merged[w]["A"]) for w in WINDOWS))
    card_rows = int(sum(merged[w]["A"].mcat.astype(str).eq("card").sum() for w in WINDOWS))
    return {
        "scope": {"main_repo_read_only": True, "training_fits": 0, "excluded_season": "2026-27", "windows": WINDOWS,
                  "data_path": str(DATA_PATH), "baseline_a_path": str(BASE_A_PATH)},
        "ledger": {"total_new_fits": ledger.get("total_new_fits"), "ledger_entry_sum": ledger_fits, "expected": 36,
                   "pass": ledger_total_ok and ledger_fits == 36},
        "oof_integrity": {"expected_parquet_count": 60, "existing_expected_count": sum(r["exists"] for r in file_rows),
                          "rows_per_arm_total": {arm: int(sum(len(merged[w][arm]) for w in WINDOWS)) for arm in ARMS},
                          "all_rows": all_rows, "unique_matches": match_count, "keys_unique": keys_unique,
                          "ten_arm_keys_identical": common_keys, "match_id_min": int(all_keys.match_id.min()),
                          "match_id_max": int(all_keys.match_id.max()), "int64_dtype": str(all_keys.match_id.dtype),
                          "has_above_int32": bool((all_keys.match_id > 2**31).any()),
                          "season_2026_27_rows": int(seasons.str.contains("2026-27|26/27|26-27", regex=True).sum()),
                          "rows_contract_pass": all_rows == 37376 and match_count == 1045 and keys_unique and common_keys},
        "files": file_rows,
        "probability_contract": {"per_window_arm": prob_rows, "pass": all(v["max_illegal_mass"] == 0.0 and v["max_sum_err"] < 1e-12 and v["max_ev_err"] < 1e-12 and v["max_prob_unb_err"] < 1e-12 for v in prob_rows.values())},
        "live_a_reuse": {"window_max_abs_diff": a_diffs, "global_max_abs_diff": max((v for v in a_diffs if v is not None), default=None),
                         "pass": len(a_diffs) == 6 and all(v == 0.0 for v in a_diffs)},
        "signature_checks": {"actual_data_sha256": data_sha, "actual_feature_cols_sha256": signature_sha(feat_cols),
                             "actual_code_sha256": code_sha, "pass_count": sum(r["data_sha_match"] and r["feature_cols_sha_match"] and r["signature_sha_match"] for r in file_rows),
                             "total": len(file_rows), "mismatches": [r for r in file_rows if not (r["data_sha_match"] and r["feature_cols_sha_match"] and r["signature_sha_match"]) ]},
        "L_convergence": l_diagnostics,
        "analytic_gradient": {"sample_rows": 200, "max_abs_error": gradient_error, "pass": gradient_error < 1e-6},
        "D_DC_direction_swap": d_diagnostics,
        "P6_asset_inventory": {"all_file_count": len(all_files), "extension_counts": ext_counts,
                               "parquet_oof_count": ext_counts.get(".parquet", 0), "json_receipt_perturb_count": ext_counts.get(".json", 0),
                               "saved_weight_or_preprocessor_files": weight_files, "model_named_asset_hits": weight_content_hits,
                               "full_weight_persistence_detected": bool(weight_files or weight_content_hits),
                               "OOF_reuse_budget": {"L_fits": 25, "S_seed42_fits": 25, "S_3_seeds_fits": 87, "combined_L_plus_S_3_seeds": 112},
                               "full_weight_persistence_budget": {"L_fits": 31, "S_3_seeds_fits": 93, "combined_L_plus_S_3_seeds": 124, "single_seed_validation_total": 62}},
        "P4_P5_predecessor_checks": {"summary_json_present": (EXP / "receipts/live_p4_p5_summary.json").is_file(),
                                     "chart_csv_files": sorted(p.name for p in chart_dir.glob("*.csv")),
                                     "plot_source_sha256": sha(EXP / "p4_eval_and_p10_plots.py"),
                                     "plot10_water_sum_by_arm": water_sums,
                                     "plot10_identical_water_sums": len(set(water_sums.values())) == 1,
                                     "plot12_legacy_copy_present": "候选观察：N 概率能力" in p4_source,
                                     "perturb_window_count": len(perturb_windows), "perturb_windows": perturb_windows,
                                     "perturb_missing_first_window": WINDOWS[0] not in perturb_windows,
                                     "plot10_code_lines": "d.water" in p4_source and "np.cumsum(d.water)" in p4_source,
                                     "plot12_code_lines": "候选观察：N 概率能力" in p4_source,
                                     "plot_candidate_prob_mad_code": "perturb_bl=float(pcurve.loc[pcurve.arm.eq(\"S_blend50\"),\"prob_mad\"].mean())" in p4_source and "perturb_a=float(pcurve.loc[pcurve.arm.eq(\"A\"),\"prob_mad\"].mean())" in p4_source,
                                     "S_blend50_affected_scope": "card rows only, see blend[card_va] assignment in p3 runner",
                                     "card_rows": card_rows, "full_pool_rows": full_pool_rows,
                                     "card_scope_share": card_rows / full_pool_rows if full_pool_rows else None,
                                     "A_perturb_reference_scope": "global five-seed reference; first window has reused A reference only"},
    }


def p4_audit(base, feat_cols):
    cfg = base.load_config()
    frame = base.prepare(pd.read_parquet(DATA_PATH), "big5_live", cfg, allow_m008_floor_proxy=True)
    frame = base.b4.enrich(base.b4.contract_quotes(frame), "B04_B")
    if frame.match_id.dtype != np.dtype("int64"):
        frame["match_id"] = pd.to_numeric(frame.match_id, errors="raise").astype("int64")
    definitions = {name: (frame.loc[tr].reset_index(drop=True), frame.loc[val].assign(window_id=name).reset_index(drop=True))
                   for name, tr, val in base.windows(frame, cfg, 0)}
    from p3_preprocessing import ComboPreprocessor, AntisymDecomposer, pair_indices, verify_flip_invariants
    from products.settlement import five_state_geometry, settlement_pnl
    baseline = pd.read_parquet(BASE_A_PATH)
    baseline["match_id"] = pd.to_numeric(baseline.match_id, errors="raise").astype("int64")
    stats_rows, val_frames, roles_by_window, flip_rows, per_window = [], {}, {}, [], {}
    started = time.perf_counter()
    for wi, window in enumerate(WINDOWS, 1):
        tr, va = definitions[window]
        pre = ComboPreprocessor(feat_cols)
        Ztr = pre.fit(tr).transform(tr)
        Zva = pre.transform(va)
        raw_tr = tr.loc[:, feat_cols].to_numpy(dtype=np.float64)
        raw_va = va.loc[:, feat_cols].to_numpy(dtype=np.float64)
        ztr_unclipped = (np.nan_to_num(raw_tr, nan=0.0) - pre.mean_) / pre.scale_
        zva_unclipped = (np.nan_to_num(raw_va, nan=0.0) - pre.mean_) / pre.scale_
        tr_nan, va_nan = np.isnan(raw_tr), np.isnan(raw_va)
        tr_inf, va_inf = np.isinf(raw_tr), np.isinf(raw_va)
        clip = np.abs(zva_unclipped) > 5.0
        d = pd.read_parquet(LIVE_DIR / window / "D.parquet")
        d["match_id"] = pd.to_numeric(d.match_id, errors="raise").astype("int64")
        ref = baseline.loc[baseline.window_id.eq(window), KEYS + ["ev_unit"]].copy()
        ref["match_id"] = pd.to_numeric(ref.match_id, errors="raise").astype("int64")
        joined = va[KEYS].merge(ref, on=KEYS, how="left", validate="one_to_one")
        if joined.ev_unit.isna().any():
            raise ValueError(f"A prediction rows do not align: {window}")
        ev = joined.ev_unit.to_numpy(dtype=np.float64)
        bare = np.zeros(len(va), dtype=bool)
        market = va.mcat.astype(str).to_numpy()
        decomp = AntisymDecomposer(pre.output_feature_names).fit(tr, Ztr)
        Zdtr = decomp.transform(tr, Ztr)
        Zdva = decomp.transform(va, Zva)
        roles = pd.Series([r["role"] for r in decomp.col_roles]).value_counts().to_dict()
        roles_by_window[window] = {role: int(roles.get(role, 0)) for role in ("pure_sym", "pure_anti", "mixed")}
        # 完整性：每一对上的 sym/anti 还原标准化前裁剪输入，且方向交换掩码满足合法态合同。
        reconstructed = np.empty_like(Zva)
        col_i = 0
        for j, role_row in enumerate(decomp.col_roles):
            role = role_row["role"]
            if role == "pure_sym":
                reconstructed[:, j] = Zdva[:, col_i]; col_i += 1
            elif role == "pure_anti":
                reconstructed[:, j] = Zdva[:, col_i]; col_i += 1
            else:
                anti, sym = Zdva[:, col_i], Zdva[:, col_i + 1]; col_i += 2
                reconstructed[:, j] = anti + sym
        # pure role component itself is exact only when the omitted component is numerical zero.
        reconstruction_max = float(np.max(np.abs(reconstructed - Zva), initial=0.0))
        _, _, masks = five_state_geometry(va)
        d_probs = probs_of(d)
        flip = verify_flip_invariants(va, Zdva, decomp.anti_indices, decomp.sym_indices, d_probs)
        flip.update({"window": window, "max_reconstruction_err": reconstruction_max,
                     "output_dim": int(Zdva.shape[1]), "input_dim": int(Zva.shape[1]),
                     "legal_mask_rows": int(len(masks)), "k0_rows": int(np.sum(va.kind.isin(["total", "team_total"]) & (pd.to_numeric(va.line).to_numpy() == 0)))})
        flip_rows.append(flip)
        mask_d = five_state_geometry(d)[2]
        # 用 D OOF 作为方向交换预测概率证据；输入预处理与拆分本身没有任何预测器拟合。
        from p3_models_and_runner import validate_probs
        validate_probs(d_probs, mask_d)
        per_window[window] = {"train_rows": int(len(tr)), "validation_rows": int(len(va)),
                              "feature_count": len(feat_cols), "input_dim_with_isna": len(pre.output_feature_names),
                              "decomposed_output_dim": int(Zdva.shape[1]), "role_counts": roles_by_window[window],
                              "clip_rows": int(clip.any(axis=1).sum()), "clip_row_rate": float(clip.any(axis=1).mean()),
                              "mean_clipped_features_per_row": float(clip.sum(axis=1).mean()),
                              "reconstruction_max_abs_error": reconstruction_max,
                              "legal_mask_rows": int(len(masks)), "k0_lower_bound_rows": flip["k0_rows"]}
        for j, col in enumerate(feat_cols):
            row = {"window": window, "feature": col,
                   "train_nan_count": int(tr_nan[:, j].sum()), "train_nan_rate": float(tr_nan[:, j].mean()),
                   "validation_nan_count": int(va_nan[:, j].sum()), "validation_nan_rate": float(va_nan[:, j].mean()),
                   "train_inf_count": int(tr_inf[:, j].sum()), "validation_inf_count": int(va_inf[:, j].sum())}
            for fold_label, raw_values in (("train", raw_tr[:, j]), ("validation", raw_va[:, j])):
                finite = raw_values[np.isfinite(raw_values)]
                for label, fn in (("mean", np.mean), ("std", np.std), ("p01", lambda x: np.quantile(x, .01)),
                                  ("p05", lambda x: np.quantile(x, .05)), ("p50", lambda x: np.quantile(x, .50)),
                                  ("p95", lambda x: np.quantile(x, .95)), ("p99", lambda x: np.quantile(x, .99)),
                                  ("min", np.min), ("max", np.max)):
                    row[f"{fold_label}_raw_{label}"] = float(fn(finite)) if len(finite) else None
            row["train_z_abs_gt5_count"] = int((np.abs(ztr_unclipped[:, j]) > 5).sum())
            row["train_z_abs_gt5_rate"] = float((np.abs(ztr_unclipped[:, j]) > 5).mean())
            row["validation_z_abs_gt5_count"] = int(clip[:, j].sum())
            row["validation_z_abs_gt5_rate"] = float(clip[:, j].mean())
            for m in ("goal", "corner", "card"):
                sel = market == m
                row[f"validation_{m}_z_abs_gt5_rate"] = float(clip[sel, j].mean()) if sel.any() else None
            for label, sel in (("a_ev_top25", np.zeros(len(va), dtype=bool)), ("a_ev_top5", np.zeros(len(va), dtype=bool)), ("bare_top25", bare)):
                row[f"validation_{label}_z_abs_gt5_rate"] = float(clip[sel, j].mean()) if sel.any() else None
            row["antisym_role"] = decomp.col_roles[j]["role"] if j < len(feat_cols) else "unknown"
            stats_rows.append(row)
        val_frames[window] = {"va": va, "clip": clip, "ev": ev, "bare": bare, "d": d, "roles": roles_by_window[window]}
        progress(wi, len(WINDOWS), f"P4 折内预处理 / D 分解 {window}", started)
    # A EV 尖端区域按全六窗精确排序；Bare Top-25% 复用 P4 同场去重后取 262 单的规则。
    a_rank = pd.concat([val_frames[w]["va"].loc[:, KEYS].assign(ev_unit=val_frames[w]["ev"]) for w in WINDOWS], ignore_index=True)
    ranked = a_rank.sort_values(["ev_unit", "match_id", "market", "side", "line"],
                                ascending=[False, True, True, True, True], kind="mergesort")
    top25_keys = set(pd.MultiIndex.from_frame(ranked.head(int(np.ceil(len(ranked) * .25))).loc[:, KEYS]).tolist())
    top5_keys = set(pd.MultiIndex.from_frame(ranked.head(int(np.ceil(len(ranked) * .05))).loc[:, KEYS]).tolist())
    selected = top_picks(a_rank, .25)
    selected_keys = set(pd.MultiIndex.from_frame(selected.loc[:, KEYS]).tolist())
    for window, item in val_frames.items():
        keys_here = [tuple(row) for row in item["va"].loc[:, KEYS].itertuples(index=False, name=None)]
        item["top25"] = np.asarray([key in top25_keys for key in keys_here], dtype=bool)
        item["top5"] = np.asarray([key in top5_keys for key in keys_here], dtype=bool)
        item["bare"] = np.asarray([key in selected_keys for key in keys_here], dtype=bool)
        start = WINDOWS.index(window) * len(feat_cols)
        for j in range(len(feat_cols)):
            for label, sel in (("a_ev_top25", item["top25"]), ("a_ev_top5", item["top5"]), ("bare_top25", item["bare"])):
                stats_rows[start + j][f"validation_{label}_z_abs_gt5_rate"] = float(item["clip"][sel, j].mean()) if sel.any() else None
    stats = pd.DataFrame(stats_rows)
    # 54 原始特征角色以归并后的同名行角色记录；isna 指示列明确列为纯对称/反对称/混合总量。
    stats.to_csv(EXP / "receipts/p4_input_col_stats.csv", index=False, encoding="utf-8-sig")
    all_clip_rows, total_rows = 0, 0
    col_totals = np.zeros(len(feat_cols), dtype=np.int64)
    market_summary, region_summary = {}, {}
    for window, item in val_frames.items():
        clip = item["clip"]; va = item["va"]
        all_clip_rows += int(clip.any(axis=1).sum()); total_rows += len(va); col_totals += clip.sum(axis=0)
        for m in ("goal", "corner", "card"):
            sel = va.mcat.astype(str).to_numpy() == m
            prev = market_summary.setdefault(m, {"rows": 0, "clip_rows": 0})
            prev["rows"] += int(sel.sum()); prev["clip_rows"] += int(clip[sel].any(axis=1).sum())
        for label, sel in (("validation_all", np.ones(len(va), dtype=bool)), ("A_ev_top25", item["top25"]),
                           ("A_ev_top5", item["top5"]), ("bare_top25", item["bare"])):
            rec = region_summary.setdefault(label, {"rows": 0, "clip_rows": 0, "clipped_feature_total": 0})
            rec["rows"] += int(sel.sum()); rec["clip_rows"] += int(clip[sel].any(axis=1).sum()); rec["clipped_feature_total"] += int(clip[sel].sum())
    for rec in market_summary.values():
        rec["clip_row_rate"] = rec["clip_rows"] / rec["rows"] if rec["rows"] else None
    for rec in region_summary.values():
        rec["clip_row_rate"] = rec["clip_rows"] / rec["rows"] if rec["rows"] else None
        rec["mean_clipped_features_per_row"] = rec["clipped_feature_total"] / rec["rows"] if rec["rows"] else None
    top_cols = sorted([{"feature": feat_cols[i], "clipped_rows": int(col_totals[i]), "rate": float(col_totals[i] / total_rows)} for i in range(len(feat_cols))], key=lambda x: (-x["clipped_rows"], x["feature"]))[:10]
    strata = {}
    for arm in ("N", "A"):
        rows = []
        all_arm = []
        for window, item in val_frames.items():
            d = item["d"] if arm == "N" else pd.read_parquet(LIVE_DIR / window / "A.parquet")
            d["match_id"] = pd.to_numeric(d.match_id, errors="raise").astype("int64")
            d["water"] = settlement_pnl(d.unit.to_numpy(dtype=np.float64), d.hk_odds.to_numpy(dtype=np.float64))
            d["clip_any"] = item["clip"].any(axis=1)
            d["window_id"] = window
            all_arm.append(d)
        all_arm = pd.concat(all_arm, ignore_index=True)
        own_picks = top_picks(all_arm, .25)
        own_pick_keys = set(pd.MultiIndex.from_frame(own_picks.loc[:, KEYS]).tolist())
        for window, item in val_frames.items():
            d = item["d"] if arm == "N" else pd.read_parquet(LIVE_DIR / window / "A.parquet")
            d["match_id"] = pd.to_numeric(d.match_id, errors="raise").astype("int64")
            d["water"] = settlement_pnl(d.unit.to_numpy(dtype=np.float64), d.hk_odds.to_numpy(dtype=np.float64))
            d["clip_any"] = item["clip"].any(axis=1)
            d["window_id"] = window
            d["selected_bare_top25"] = [tuple(row) in own_pick_keys for row in d.loc[:, KEYS].itertuples(index=False, name=None)]
            clipped = item["clip"].any(axis=1)
            for label, sel in (("clipped", clipped), ("unclipped", ~clipped)):
                z = d.loc[sel]
                picks = z.loc[z.selected_bare_top25]
                rows.append({"window": window, "group": label, "n": int(len(z)), "five_state_logloss": logloss(z),
                             "ev_bias_mean": float((z.ev_unit - z.unit).mean()) if len(z) else None,
                             "ev_abs_error_mean": float(np.abs(z.ev_unit - z.unit).mean()) if len(z) else None,
                             "bare_top25_n": int(len(picks)),
                             "bare_top25_unit_per_pick": float(picks.unit.mean()) if len(picks) else None,
                             "bare_top25_water_per_pick": float(picks.water.mean()) if len(picks) else None})
        pooled = []
        all_arm["selected_bare_top25"] = [tuple(row) in own_pick_keys for row in all_arm.loc[:, KEYS].itertuples(index=False, name=None)]
        for label, sel in (("clipped", all_arm.clip_any.to_numpy(dtype=bool)), ("unclipped", ~all_arm.clip_any.to_numpy(dtype=bool))):
            z = all_arm.loc[sel]; picks = z.loc[z.selected_bare_top25]
            pooled.append({"group": label, "n": int(len(z)), "five_state_logloss": logloss(z),
                           "ev_bias_mean": float((z.ev_unit - z.unit).mean()) if len(z) else None,
                           "ev_abs_error_mean": float(np.abs(z.ev_unit - z.unit).mean()) if len(z) else None,
                           "bare_top25_n": int(len(picks)), "bare_top25_unit_per_pick": float(picks.unit.mean()) if len(picks) else None,
                           "bare_top25_water_per_pick": float(picks.water.mean()) if len(picks) else None})
        strata[arm] = {"pooled": pooled, "by_window": rows}
    first = val_frames[WINDOWS[0]]
    return {"scope": {"model_fits": 0, "preprocessor_fit_per_window": 1, "features": len(feat_cols), "windows": WINDOWS,
                      "validation_rows": total_rows, "only_dev_seasons": ["2023-24", "2024-25", "2025-26"]},
            "clip_aggregate": {"rows": total_rows, "at_least_one_clipped_rows": all_clip_rows, "clip_row_rate": all_clip_rows / total_rows,
                               "mean_clipped_features_per_row": float(sum(i["clip"].sum() for i in val_frames.values()) / total_rows),
                               "top10_columns": top_cols, "by_market": market_summary, "regions": region_summary},
            "N_vs_A_clipped_strata": strata,
            "antisym_decomposition": {"input_columns_including_isna": 56, "role_counts_by_window": roles_by_window,
                                      "roles_consistent": len({json.dumps(v, sort_keys=True) for v in roles_by_window.values()}) == 1,
                                      "role_differences_by_feature": {name: {w: str(stats.loc[(stats.window == w) & (stats.feature == name), "antisym_role"].iloc[0]) for w in WINDOWS}
                                                                       for name in feat_cols if stats.loc[stats.feature.eq(name), "antisym_role"].nunique() > 1},
                                      "flip_and_scale_checks": flip_rows, "per_window": per_window},
            "pass": total_rows == 37376 and len(feat_cols) == 54 and all(v["max_reconstruction_err"] < 1e-10 for v in flip_rows)}


def main():
    started = time.perf_counter()
    # 导入既有函数只用于数据准备、几何与梯度核验；不调用任何模型 fit 函数。
    import p3_models_and_runner as runner
    import p3_preprocessing  # noqa: F401
    from scripts import kaggle_m3_six_cell_map as base
    base.runner = runner
    base.b4 = runner.b4
    plan = json.loads((EXP / "receipts/p3_experiment_plan_frozen.json").read_text(encoding="utf-8"))
    feat_cols = base.load_config()["tracks"]["big5_live"]["full_features"]
    data_sha = sha(DATA_PATH)
    p0_audit.started = time.perf_counter()
    p0 = p0_audit(base, plan, feat_cols, data_sha)
    write_json(EXP / "receipts/p0_handover_audit.json", p0)
    p4 = p4_audit(base, feat_cols)
    write_json(EXP / "receipts/p4_input_clip_audit.json", p4)
    print(f"[完成] P0 + P4 审计产物已写入；用时 {time.perf_counter() - started:.1f}s", flush=True)
    print(f"[结果] P0 rows={p0['oof_integrity']['all_rows']} matches={p0['oof_integrity']['unique_matches']} fits={p0['ledger']['total_new_fits']} gradient={p0['analytic_gradient']['max_abs_error']:.3g}", flush=True)
    print(f"[结果] P4 rows={p4['scope']['validation_rows']} clip_rows={p4['clip_aggregate']['at_least_one_clipped_rows']} rate={p4['clip_aggregate']['clip_row_rate']:.6f}", flush=True)


if __name__ == "__main__":
    main()
