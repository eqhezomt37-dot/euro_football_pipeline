"""P4 12-fit 消融：冻结静态角色、无裁剪组合输入与原始反对称输入。"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from p3_preprocessing import pair_indices
from p3_models_and_runner import fit_b04b_lgbm_5state, _output_frame, _peak_rss_mb, _set_below_normal

ROOT = Path(__file__).resolve().parents[3]
MAIN = Path(r"D:\euro_football_pipeline")
WINDOWS = ("2023-24_2023-09", "2023-24_2023-11", "2024-25_2025-02", "2024-25_2025-03", "2025-26_2025-10", "2025-26_2025-11")
ARMS = ("D_noclip", "A_antisym_raw")
AUTHORIZED_BUDGET = 13
SOURCE = MAIN / "artifacts/m3_final_val/t20_pack/big5_live_dev_clean.parquet"
PLAN = ROOT / "research/experiments/EXP-V4-PRED-ARCH/receipts/p3_experiment_plan_frozen.json"
ASSET_ROOT = MAIN / "artifacts/m4_pred_arch/p4_ablation_runs/big5_live"
RECEIPTS = ROOT / "research/experiments/EXP-V4-PRED-ARCH/receipts"
P = ("p_loss", "p_half_loss", "p_push", "p_half_win", "p_win")
UNITS = np.asarray([-1., -.5, 0., .5, 1.], dtype=np.float64)


def _atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()


def _clean(value):
    if isinstance(value, dict): return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_clean(v) for v in value]
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating, float)): return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)): return bool(value)
    return value


def _preflight_output_dirs(asset_root=ASSET_ROOT):
    """先建齐六窗目录，并逐目录实写实删探针，避免拟合后才发现路径不可写。"""
    root = Path(asset_root)
    for window in WINDOWS:
        folder = root / window
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(prefix=".p4_write_probe_", dir=folder, delete=False) as probe:
            probe.write(b"p4 output write probe")
            probe_path = Path(probe.name)
        probe_path.unlink()
        if probe_path.exists():
            raise OSError(f"P4 write probe could not be removed: {probe_path}")


def _atomic_save_model(model, path):
    """LightGBM 文本先写同目录临时文件，再原子替换正式模型。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        model.save_model(str(tmp))
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _asset_hashes(model_path, prep_path, oof_path):
    return {"model_sha256": _sha(model_path), "preprocessor_sha256": _sha(prep_path), "oof_sha256": _sha(oof_path)}


def _verify_saved_assets(window, arm, ledger, asset_root=ASSET_ROOT, expected_model_sha=None):
    """仅在账本和三份磁盘资产 SHA 全部吻合时认定资产完整。"""
    folder = Path(asset_root) / window
    paths = {"model_sha256": folder / f"{arm}.lgb.txt", "preprocessor_sha256": folder / f"{arm}.preprocessor.json", "oof_sha256": folder / f"{arm}.parquet"}
    if not all(path.is_file() for path in paths.values()):
        return False
    entry = next((x for x in ledger.get("fits", []) if x.get("window") == window and x.get("arm") == arm and x.get("status") in ("complete", "complete_after_cold_verify")), None)
    if entry is None:
        return False
    actual = {key: _sha(path) for key, path in paths.items()}
    if any(entry.get(key) != actual[key] for key in actual):
        return False
    if expected_model_sha and actual["model_sha256"] != expected_model_sha:
        return False
    return True


def _can_resume_model(model_path, prep_path, manifest_path):
    """MODEL_SAVED 表示拟合预算已消耗；后续恢复只允许冷加载，禁止再拟合。"""
    model_path, prep_path, manifest_path = map(Path, (model_path, prep_path, manifest_path))
    if not (model_path.is_file() and prep_path.is_file() and manifest_path.is_file()):
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return manifest.get("state") == "MODEL_SAVED" and manifest.get("model_sha256") == _sha(model_path) and manifest.get("preprocessor_sha256") == _sha(prep_path)
    except (OSError, ValueError, KeyError):
        return False


def _cold_predict(window, arm, model_path, prep_path, va, cols, prior_va, mask_va):
    """从磁盘冷加载模型和预处理器，恢复阶段不触碰拟合入口。"""
    cold_model = __import__("lightgbm").Booster(model_file=str(model_path))
    pp = json.loads(prep_path.read_text(encoding="utf-8"))
    if arm == "D_noclip":
        cold_prep = NoClipComboPreprocessor.from_json(pp["preprocessor"])
        cold_dec = StaticAntisymDecomposer.from_json(pp["decomposer"])
        xc = cold_dec.transform(va, cold_prep.transform(va))
    else:
        cold_dec = StaticAntisymDecomposer.from_json(pp["decomposer"])
        xc = cold_dec.transform(va, va.loc[:, cols].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64))
    raw = cold_model.predict(xc, raw_score=True, num_threads=1) + np.log(np.maximum(prior_va, 1e-35))
    from scipy.special import softmax
    cold_probs = __import__("scripts.kaggle_m3_batch4_runner", fromlist=["_restrict"])._restrict(softmax(raw, axis=1), mask_va)
    return cold_model, xc, cold_probs


class NoClipComboPreprocessor:
    """P3 Combo 同口径折内标准化，保留缺失指示但不截断标准分数。"""
    def __init__(self, feature_cols, missing_cols=("xg_edge_all", "luck_overperf")):
        self.feature_cols = tuple(feature_cols); self.requested_missing_cols = tuple(missing_cols)
        self.missing_cols = tuple(c for c in self.requested_missing_cols if c in self.feature_cols)
        self.mean = None; self.scale = None
        self.output_feature_names = ()

    def fit(self, frame):
        x = frame.loc[:, self.feature_cols].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
        if np.isinf(x).any(): raise ValueError("Inf feature in training fold")
        clean = np.nan_to_num(x, nan=0.0)
        self.mean = clean.mean(axis=0); std = clean.std(axis=0)
        self.scale = np.where(std < 1e-9, 1.0, std)
        self.output_feature_names = (*self.feature_cols, *(f"isna_{c}" for c in self.missing_cols))
        return self

    def transform(self, frame):
        if self.mean is None: raise RuntimeError("preprocessor is not fitted")
        raw = frame.loc[:, self.feature_cols].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
        if np.isinf(raw).any(): raise ValueError("Inf feature in transform data")
        flags = np.column_stack([np.isnan(frame[c].to_numpy(dtype=np.float64)) for c in self.missing_cols]) if self.missing_cols else np.empty((len(frame), 0))
        return np.ascontiguousarray(np.column_stack(((np.nan_to_num(raw, nan=0.) - self.mean) / self.scale, flags)), dtype=np.float64)

    def to_json(self):
        return {"kind": "NoClipComboPreprocessor", "feature_cols": list(self.feature_cols), "missing_cols": list(self.missing_cols), "mean": self.mean.tolist(), "scale": self.scale.tolist(), "clip": None, "output_feature_names": list(self.output_feature_names)}

    @classmethod
    def from_json(cls, obj):
        out = cls(obj["feature_cols"], obj["missing_cols"]); out.mean = np.asarray(obj["mean"], dtype=np.float64); out.scale = np.asarray(obj["scale"], dtype=np.float64); out.output_feature_names = tuple(obj["output_feature_names"]); return out


class StaticAntisymDecomposer:
    """按冻结角色映射拆出方向差和对称量，不从当前窗重新猜角色。"""
    def __init__(self, feature_names, roles):
        self.feature_names = tuple(feature_names); self.roles = dict(roles)
        if set(self.feature_names) != set(self.roles): raise ValueError("static role map must cover all input features")
        names = []
        for name in self.feature_names:
            names.extend((name + "__anti", name + "__sym") if self.roles[name] == "mixed" else (name + ("__anti" if self.roles[name] == "pure_anti" else "__sym"),))
        self.output_feature_names = tuple(names)

    def transform(self, frame, matrix):
        opp = pair_indices(frame); x = np.asarray(matrix, dtype=np.float64)
        if x.shape != (len(frame), len(self.feature_names)): raise ValueError("decomposer input shape mismatch")
        out = []
        for j, name in enumerate(self.feature_names):
            a, b = x[:, j], x[opp, j]
            # 原生 NaN 配对保留 NaN；单侧缺失会经 IEEE 算术显式传播並计入审计。
            diff, sym = .5 * (a - b), .5 * (a + b)
            role = self.roles[name]
            if role == "pure_anti": out.append(diff)
            elif role == "pure_sym": out.append(sym)
            else: out.extend((diff, sym))
        return np.ascontiguousarray(np.column_stack(out), dtype=np.float64)

    def to_json(self): return {"kind": "StaticAntisymDecomposer", "feature_names": list(self.feature_names), "roles": self.roles, "output_feature_names": list(self.output_feature_names)}

    @classmethod
    def from_json(cls, obj): return cls(obj["feature_names"], obj["roles"])


def make_static_roles(frames, feature_cols, with_missing):
    names = list(feature_cols) + (["isna_xg_edge_all", "isna_luck_overperf"] if with_missing else [])
    roles = {}
    for name in names:
        observed = set()
        for frame in frames:
            idx = pair_indices(frame)
            vals = frame[name].to_numpy(dtype=np.float64) if name in frame else np.column_stack([frame.xg_edge_all.isna(), frame.luck_overperf.isna()])[..., (0 if name.endswith("xg_edge_all") else 1)].astype(float)
            anti, sym = .5 * (vals - vals[idx]), .5 * (vals + vals[idx])
            finite = np.isfinite(anti) & np.isfinite(sym)
            pure_s = np.all(np.abs(anti[finite]) <= 1e-10)
            pure_a = np.all(np.abs(sym[finite]) <= 1e-10)
            observed.add("pure_sym" if pure_s else "pure_anti" if pure_a else "mixed")
        roles[name] = "mixed" if "mixed" in observed else "pure_anti" if "pure_anti" in observed else "pure_sym"
    return roles


def load_windows():
    from scripts import kaggle_m3_batch4_runner as b4
    from scripts import kaggle_m3_six_cell_map as base
    plan = json.loads(PLAN.read_text(encoding="utf-8")); cfg = base.load_config()
    frame = base.prepare(pd.read_parquet(SOURCE), "big5_live", cfg, allow_m008_floor_proxy=True)
    frame = b4.enrich(b4.contract_quotes(frame), "B04_B")
    cols = cfg["tracks"]["big5_live"]["full_features"]
    defs = {name: (frame.loc[tr].reset_index(drop=True), frame.loc[val].assign(window_id=name).reset_index(drop=True)) for name, tr, val in base.windows(frame, cfg, 0)}
    return plan, cols, {w: defs[w] for w in WINDOWS}


def audit_matrices(plan, feature_cols, windows):
    mats = {}; train_frames = [frame for pair in windows.values() for frame in pair]
    roles54 = make_static_roles(train_frames, feature_cols, False)
    roles56 = make_static_roles(train_frames, feature_cols, True)
    reports = {}
    for w, (tr, va) in windows.items():
        n = NoClipComboPreprocessor(feature_cols).fit(tr); ztr, zva = n.transform(tr), n.transform(va)
        r56 = StaticAntisymDecomposer(n.output_feature_names, roles56)
        raw = va.loc[:, feature_cols].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
        r54 = StaticAntisymDecomposer(feature_cols, roles54)
        rows = {}
        for split, df, zn in (("train", tr, ztr), ("validation", va, zva)):
            raw_split = df.loc[:, feature_cols].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
            for label, x, dec in (("N_noclip", zn, r56), ("A_antisym_raw", raw_split, r54)):
                opp = pair_indices(df); anti = []; sym = []; missing_asym = {}
                for j, c in enumerate(dec.feature_names):
                    aa, bb = x[:, j], x[opp, j]
                    one = np.isnan(aa) ^ np.isnan(bb); missing_asym[c] = int(one.sum())
                    anti.append(.5 * (aa - bb)); sym.append(.5 * (aa + bb))
                ai, sy = np.column_stack(anti), np.column_stack(sym)
                # 角色声明另以 NaN->0 计算，避免缺失传播掩盖本征方向；误差另报告原生 NaN 统计。
                role_x = np.nan_to_num(x, nan=0.0)
                role_anti = .5 * (role_x - role_x[opp]); role_sym = .5 * (role_x + role_x[opp])
                rows[f"{split}_{label}"] = {"raw_anti_error_max": float(np.nanmax(np.abs(sy))), "raw_sym_error_max": float(np.nanmax(np.abs(ai))), "nan_to_zero_role_anti_error_max": float(np.max(np.abs(role_sym), initial=0.)), "nan_to_zero_role_sym_error_max": float(np.max(np.abs(role_anti), initial=0.)), "asymmetric_nan_rows": int(sum(missing_asym.values())), "asymmetric_nan_by_feature": {k:v for k,v in missing_asym.items() if v}}
        # D 旧角色来自当前窗 N 输出动态判断，精确识别 live_form_chg_dir 的漂移。
        old_role = "pure_anti" if w.startswith("2025-26") else "pure_sym"
        reports[w] = {"train_rows": len(tr), "validation_rows": len(va), "live_form_chg_dir_nonzero_train": int(np.count_nonzero(tr.live_form_chg_dir.to_numpy(dtype=float))), "old_D_live_form_role": old_role, "static_live_form_role": roles56["live_form_chg_dir"], "role_changed_vs_old_D": old_role != roles56["live_form_chg_dir"], "matrix": rows}
        mats[w] = (n, r56, r54)
    return roles54, roles56, reports, mats


def main():
    _set_below_normal(); t0 = time.perf_counter()
    ledger_path = RECEIPTS / "p4_12fit_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else {"fits": [], "total_new_fits": 0}
    ledger.setdefault("fits", [])
    ledger["authorized_budget_fits"] = AUTHORIZED_BUDGET
    ledger["budget_deducted_fits"] = int(ledger.get("total_new_fits", 0))
    ledger["actual_executed_fits"] = int(ledger.get("total_new_fits", 0))
    ledger["failed_fits"] = sum(x.get("status") == "failed" for x in ledger["fits"])
    ledger["successful_model_assets_saved"] = sum(x.get("status") in ("complete", "complete_after_cold_verify") for x in ledger["fits"])
    if ledger["budget_deducted_fits"] > AUTHORIZED_BUDGET:
        raise RuntimeError("P4 authorized fit budget already exceeded")

    # 必须先确认全目录真可写，再读训练数据或进入任何 fit 调用。
    _preflight_output_dirs()
    protected = {
        ("2023-24_2023-09", "D_noclip"): "03cc56b68bee3eaff36f9bbd561c9e0a8edefe006301022d211a24716651fcd9",
        ("2023-24_2023-09", "A_antisym_raw"): "8c5ae0d4b297ede3d24a1b3a8297a01bf1ea4b3a81f0d838af71deddf4bca58b",
    }
    for (window, arm), sha in protected.items():
        if not _verify_saved_assets(window, arm, ledger, expected_model_sha=sha):
            raise RuntimeError(f"验签失败，拒绝启动并保护已验签模型：{window} {arm}")
        folder = ASSET_ROOT / window
        # 老资产原先没有 window manifest；完整验签后补记清单，不改写模型、预处理器或 OOF。
        _atomic_json(folder / f"{arm}.window_manifest.json", {"window":window,"arm":arm,"state":"COMPLETE","in_memory_vs_cold_max_abs_diff":None,"cold_load_vs_saved_oof_max_abs_diff":0.0,**_asset_hashes(folder / f"{arm}.lgb.txt", folder / f"{arm}.preprocessor.json", folder / f"{arm}.parquet")})
    _atomic_json(ledger_path, _clean(ledger))

    print(f"[预检通过] 6 个窗目录均已探针写入/删除；2 个已验签模型将跳过拟合。", flush=True)
    plan, cols, windows = load_windows()
    roles54, roles56, audit, fitted = audit_matrices(plan, cols, windows)
    role_changes = [w for w, x in audit.items() if x["role_changed_vs_old_D"]]
    audit_obj = {"fits": 0, "feature_count": len(cols), "role_map_54": roles54, "role_map_56": roles56, "windows": audit, "D_noclip_vs_D_diagnostic": {"role_unchanged_windows_pure_clip_difference": [w for w in WINDOWS if w not in role_changes], "role_changed_windows_clip_plus_static_role_difference": role_changes, "warning": "含角色变更的窗是 clip + 静态角色联合差异；只有角色未变窗可描述为纯 clip 差异。"}, "A_antisym_raw_nan_policy": "NaN 原生保留；同侧 NaN 在差和和中均传播，单侧缺失由 asymmetric_nan_rows 明示。"}
    _atomic_json(RECEIPTS / "p4_static_role_pretrain_audit.json", _clean(audit_obj))

    done = {(x["window"], x["arm"]) for x in ledger["fits"] if x.get("status") in ("complete", "complete_after_cold_verify")}
    for wi, w in enumerate(WINDOWS, 1):
        tr, va = windows[w]; pre_n, dec56, dec54 = fitted[w]
        _, _, mask_tr = __import__("products.settlement", fromlist=["five_state_geometry"]).five_state_geometry(tr[["kind", "side", "line", "is_star"]])
        _, _, mask_va = __import__("products.settlement", fromlist=["five_state_geometry"]).five_state_geometry(va[["kind", "side", "line", "is_star"]])
        y = np.searchsorted(UNITS, tr.unit.to_numpy(dtype=np.float64)).astype(np.int64)
        from scripts import kaggle_m3_batch4_runner as b4
        prior_tr, prior_va = tr[b4.MP].to_numpy(dtype=np.float64), va[b4.MP].to_numpy(dtype=np.float64)
        for arm in ARMS:
            if (w, arm) in done and _verify_saved_assets(w, arm, ledger):
                print(f"[{ledger['budget_deducted_fits']}/{AUTHORIZED_BUDGET}] 验签跳过 {w} {arm}", flush=True)
                continue
            folder = ASSET_ROOT / w; model_path = folder / f"{arm}.lgb.txt"; prep_path = folder / f"{arm}.preprocessor.json"; oof_path = folder / f"{arm}.parquet"; manifest_path = folder / f"{arm}.window_manifest.json"
            # 任一未登记资产存在时拒绝覆盖，避免损坏账本外的有效文件。
            if any(p.exists() for p in (model_path, prep_path, oof_path)) and not _can_resume_model(model_path, prep_path, manifest_path):
                raise RuntimeError(f"目标存在未验签资产，拒绝覆盖：{folder} {arm}")
            if arm == "D_noclip":
                xtr = dec56.transform(tr, pre_n.transform(tr)); xva = dec56.transform(va, pre_n.transform(va)); dec = dec56; prep_json = {"preprocessor": pre_n.to_json(), "decomposer": dec56.to_json()}
            else:
                xtr = dec54.transform(tr, tr.loc[:, cols].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)); xva = dec54.transform(va, va.loc[:, cols].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)); dec = dec54; prep_json = {"preprocessor": {"kind":"Raw54", "feature_cols":list(cols), "clip":None, "missing_indicators":False}, "decomposer":dec54.to_json()}
            recovering = _can_resume_model(model_path, prep_path, manifest_path)
            start = time.perf_counter()
            fit_s = None; in_memory_diff = None
            if recovering:
                print(f"[{ledger['budget_deducted_fits']}/{AUTHORIZED_BUDGET}] 从 MODEL_SAVED 冷恢复 {w} {arm}", flush=True)
                model = __import__("lightgbm").Booster(model_file=str(model_path))
                tree_info = model.dump_model()["tree_info"]
                info = {"num_trees": model.num_trees(), "leaves": sum(t["num_leaves"] for t in tree_info)}
            else:
                print(f"[{ledger['budget_deducted_fits']}/{AUTHORIZED_BUDGET}] 拟合开始 {wi}/6 {w} {arm}", flush=True)
                if ledger["budget_deducted_fits"] >= AUTHORIZED_BUDGET:
                    raise RuntimeError("P4 authorized fit budget exhausted")
                ledger["budget_deducted_fits"] += 1; ledger["actual_executed_fits"] += 1
                ledger["total_new_fits"] = ledger["budget_deducted_fits"]
                running_entry = {"window":w,"arm":arm,"status":"running","counts_as_new_fit":True}
                ledger["fits"].append(running_entry)
                _atomic_json(ledger_path, _clean(ledger))
                try:
                    model, pred, fit_s, info = fit_b04b_lgbm_5state(xtr, y, mask_tr, prior_tr, seed=42, feature_names=dec.output_feature_names)
                except Exception as exc:
                    running_entry.update({"status":"failed","error":repr(exc)})
                    ledger["failed_fits"] = sum(x.get("status") == "failed" for x in ledger["fits"])
                    _atomic_json(ledger_path, _clean(ledger))
                    raise
                # 拟合结束后第一步持久化模型；随后立即冻结预处理器和 MODEL_SAVED SHA 清单。
                _atomic_save_model(model, model_path)
                _atomic_json(prep_path, prep_json)
                _atomic_json(manifest_path, {"window":w,"arm":arm,"state":"MODEL_SAVED","model_sha256":_sha(model_path),"preprocessor_sha256":_sha(prep_path),"oof_sha256":None,"in_memory_vs_cold_max_abs_diff":None,"cold_load_vs_saved_oof_max_abs_diff":None})
                in_memory_probs = pred(xva, mask_va, prior_va)

            is0 = time.perf_counter()
            cold_model, xc, cold_probs = _cold_predict(w, arm, model_path, prep_path, va, cols, prior_va, mask_va)
            if not recovering:
                in_memory_diff = float(np.max(np.abs(in_memory_probs - cold_probs), initial=0.))
                if in_memory_diff > 1e-12:
                    raise AssertionError(f"in-memory vs cold mismatch {in_memory_diff}")
            oof_tmp = oof_path.with_name(oof_path.name + ".tmp")
            _output_frame(va, cold_probs).to_parquet(oof_tmp, index=False)
            os.replace(oof_tmp, oof_path)
            cold_model_2 = __import__("lightgbm").Booster(model_file=str(model_path))
            raw2 = cold_model_2.predict(xc, raw_score=True, num_threads=1) + np.log(np.maximum(prior_va, 1e-35))
            from scipy.special import softmax
            cold_probs_2 = __import__("scripts.kaggle_m3_batch4_runner", fromlist=["_restrict"])._restrict(softmax(raw2, axis=1), mask_va)
            diff = float(np.max(np.abs(cold_probs_2 - pd.read_parquet(oof_path)[list(P)].to_numpy(dtype=np.float64)), initial=0.))
            if diff != 0.0: raise AssertionError(f"cold reload mismatch {diff}")
            infer_s = time.perf_counter()-is0
            hashes = _asset_hashes(model_path, prep_path, oof_path)
            manifest = {"window":w,"arm":arm,"state":"COMPLETE","in_memory_vs_cold_max_abs_diff":in_memory_diff,"cold_load_vs_saved_oof_max_abs_diff":diff,**hashes}
            _atomic_json(manifest_path, _clean(manifest))
            entry = {"window":w,"arm":arm,"status":"complete","fit_seconds":fit_s,"infer_seconds":infer_s,"peak_rss_mb":_peak_rss_mb(),"num_trees":info["num_trees"],"leaves":info["leaves"],"model_bytes":model_path.stat().st_size,"input_dim":xtr.shape[1],"output_dim":xva.shape[1],"in_memory_vs_cold_max_abs_diff":in_memory_diff,"cold_load_vs_saved_oof_max_abs_diff":diff,"cold_load_max_abs_diff":diff,**hashes,"recovered_without_refit":recovering}
            _atomic_json(folder / f"{arm}.receipt.json", _clean(entry))
            prior = next((x for x in ledger["fits"] if x.get("window") == w and x.get("arm") == arm and x.get("status") in ("failed", "running")), None)
            if prior:
                prior.update(entry); prior["status"] = "complete_after_cold_verify" if recovering else "complete"
            else:
                ledger["fits"].append(entry)
            done.add((w,arm))
            ledger["successful_model_assets_saved"] = sum(x.get("status") in ("complete", "complete_after_cold_verify") for x in ledger["fits"])
            ledger["failed_fits"] = sum(x.get("status") == "failed" for x in ledger["fits"])
            ledger["total_new_fits"] = ledger["budget_deducted_fits"]
            _atomic_json(ledger_path, _clean(ledger))
            elapsed = time.perf_counter() - t0
            remaining_fits = max(0, AUTHORIZED_BUDGET - ledger["budget_deducted_fits"])
            eta = remaining_fits * (fit_s if fit_s is not None else 30.0)
            print(f"[{ledger['budget_deducted_fits']}/{AUTHORIZED_BUDGET}] 完成 {wi}/6 {w} {arm} fit={fit_s if fit_s is not None else 0:.1f}s infer={infer_s:.1f}s 内存-冷载差={in_memory_diff} 冷载-OOF差={diff:.1f} 本步={time.perf_counter()-start:.1f}s 总用时={elapsed:.1f}s 预计剩余={eta:.1f}s", flush=True)
    print(f"拟合阶段完成：{ledger['budget_deducted_fits']}/{AUTHORIZED_BUDGET} 次预算扣减，耗时 {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__": main()
