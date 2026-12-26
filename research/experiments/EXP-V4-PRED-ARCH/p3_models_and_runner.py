"""P3 五态模型与逐窗实验入口。运行前由调用方通过 PYTHONPATH 注入仓根。"""
from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import ctypes
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os.path
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax

from products.settlement import five_state_geometry
from scripts import kaggle_m3_batch4_runner as b4
from scripts import kaggle_m3_six_cell_map as base
from p3_preprocessing import (
    ComboPreprocessor, AntisymDecomposer, CausalC1Preprocessor,
    AntisymCausalC1Preprocessor, distribution_diagnostics, pair_indices, verify_flip_invariants,
)

UNITS = np.asarray(b4.UNITS, dtype=np.float64)
MP = list(b4.MP)
DEFAULT_OUT = Path(r"D:\euro_football_pipeline\artifacts\m4_pred_arch\p3_runs")


def _legal(mask):
    return ((np.asarray(mask, dtype=np.int64)[:, None] >> np.arange(5)) & 1).astype(bool)


def _row_prior(prior, mask):
    bits = _legal(mask)
    p = np.asarray(prior, dtype=np.float64).copy()
    if p.shape != bits.shape:
        raise ValueError("prior must have shape (N, 5)")
    p[~bits] = 0.0
    sums = p.sum(axis=1)
    missing = ~np.isfinite(sums) | (sums <= 0)
    p[missing] = bits[missing] / bits[missing].sum(axis=1, keepdims=True)
    p /= p.sum(axis=1, keepdims=True)
    return p


def validate_probs(probs, mask, tol=1e-12):
    p = np.asarray(probs, dtype=np.float64)
    legal = _legal(mask)
    if p.shape != legal.shape or not np.isfinite(p).all():
        raise ValueError("invalid five-state probability shape or values")
    illegal = float(np.max(np.abs(p[~legal]), initial=0.0))
    sum_err = float(np.max(np.abs(p.sum(axis=1) - 1.0), initial=0.0))
    if illegal != 0.0 or sum_err >= tol:
        raise ValueError(f"five-state contract failed: illegal={illegal}, sum_err={sum_err}")
    return {"max_illegal_mass": illegal, "max_sum_err": sum_err}


class JointMaskedFiveStateLogit:
    """带合法态掩码与先验 offset 的联合五态多项逻辑回归。"""
    def __init__(self, C=0.1, maxiter=1000):
        self.C, self.maxiter = float(C), int(maxiter)
        self.W_, self.b_, self.receipt_ = None, None, None

    def _loss_grad(self, theta, X, y, mask, prior):
        n, p = X.shape
        W, b = theta[:p * 5].reshape(p, 5), theta[p * 5:]
        bits = _legal(mask)
        logits = X @ W + b + np.log(np.maximum(prior, 1e-35))
        logits[~bits] = -np.inf
        mx = np.max(logits, axis=1, keepdims=True)
        exp = np.exp(logits - mx); probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(np.maximum(probs[np.arange(n), y], 1e-300)).mean() + .5 / (self.C * n) * np.square(W).sum()
        diff = probs.copy(); diff[np.arange(n), y] -= 1.; diff /= n
        grad_w = X.T @ diff + W / (self.C * n)
        return float(loss), np.concatenate((grad_w.ravel(), diff.sum(axis=0))), probs

    def fit(self, X, y, mask, prior):
        X, y, mask = np.asarray(X, float), np.asarray(y, np.int64), np.asarray(mask, np.int64)
        prior = _row_prior(prior, mask)
        if not (len(X) and np.all((_legal(mask)[np.arange(len(y)), y]))):
            raise ValueError("labels must be on each row's legal support")
        p = X.shape[1]; theta0 = np.zeros(p * 5 + 5)
        loss0, _, _ = self._loss_grad(theta0, X, y, mask, prior)
        def objective(theta):
            loss, grad, _ = self._loss_grad(theta, X, y, mask, prior)
            return loss, grad
        opt = minimize(objective, theta0, method="L-BFGS-B", jac=True,
                       options={"maxiter": self.maxiter, "ftol": 1e-10, "gtol": 1e-6})
        self.W_, self.b_ = opt.x[:p * 5].reshape(p, 5), opt.x[p * 5:]
        loss, _, probs = self._loss_grad(opt.x, X, y, mask, prior)
        val = validate_probs(probs, mask)
        self.receipt_ = {"success": bool(opt.success), "status": int(opt.status), "message": str(opt.message),
                         "nit": int(opt.nit), "nfev": int(opt.nfev), "loss_init": loss0,
                         "loss_final": loss, "grad_inf_norm": float(np.max(np.abs(opt.jac))),
                         **val, "n_params": int(len(opt.x))}
        return self.receipt_

    def predict_proba(self, X, mask, prior):
        if self.W_ is None: raise RuntimeError("model not fitted")
        p = _row_prior(prior, mask); bits = _legal(mask)
        logits = np.asarray(X) @ self.W_ + self.b_ + np.log(np.maximum(p, 1e-35))
        logits[~bits] = -np.inf
        return validate_and_return(softmax(logits, axis=1), mask)


def validate_and_return(probs, mask):
    validate_probs(probs, mask)
    return probs


def blend_legal(probs_a, probs_b, mask, weight=.5):
    """同窗零拟合融合；融合后重新投影合法支持并归一化。"""
    a, b = np.asarray(probs_a, float), np.asarray(probs_b, float)
    if a.shape != b.shape or a.shape != _legal(mask).shape:
        raise ValueError("blend shape mismatch")
    p = float(weight) * a + (1.0 - float(weight)) * b
    p[~_legal(mask)] = 0.0
    p /= p.sum(axis=1, keepdims=True)
    validate_probs(p, mask)
    return p


def check_analytic_gradient(X, y, mask, prior, C=0.1, eps=1e-6):
    model = JointMaskedFiveStateLogit(C=C)
    X, y, mask = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.int64), np.asarray(mask, dtype=np.int64)
    prior = _row_prior(prior, mask)
    theta = np.random.default_rng(42).normal(0, .1, X.shape[1] * 5 + 5)
    _, analytic, _ = model._loss_grad(theta, X, y, mask, prior)
    numeric = np.empty_like(analytic)
    for j in range(len(theta)):
        plus, minus = theta.copy(), theta.copy(); plus[j] += eps; minus[j] -= eps
        numeric[j] = (model._loss_grad(plus, X, y, mask, prior)[0] - model._loss_grad(minus, X, y, mask, prior)[0]) / (2 * eps)
    return float(np.max(np.abs(analytic - numeric)))


def fit_b04b_lgbm_5state(X, y, mask, prior, seed=42, feature_names=None):
    """拟合冻结的 B04_B multiclass LightGBM，并提供严格受限预测闭包。"""
    import lightgbm as lgb
    X, y, mask = np.asarray(X, np.float64), np.asarray(y, np.int64), np.asarray(mask, np.int64)
    prior = _row_prior(prior, mask)
    params = dict(learning_rate=.03, num_leaves=31, max_depth=6, min_child_samples=100,
                  subsample=.8, subsample_freq=1, colsample_bytree=.8, reg_alpha=1., reg_lambda=5.,
                  deterministic=True, seed=int(seed), num_threads=1, verbosity=-1,
                  force_col_wise=True, objective="multiclass", num_class=5)
    names = list(feature_names) if feature_names is not None else [f"f{i}" for i in range(X.shape[1])]
    ds = lgb.Dataset(X, label=y, weight=np.ones(len(y), dtype=np.float64),
                     init_score=np.log(np.maximum(prior, 1e-35)), feature_name=names)
    started = time.perf_counter()
    model = lgb.train(params, ds, num_boost_round=400)
    fit_seconds = time.perf_counter() - started
    def predict(x, m, pr):
        raw = model.predict(np.asarray(x, dtype=np.float64), raw_score=True, num_threads=1) + np.log(np.maximum(_row_prior(pr, m), 1e-35))
        probs = b4._restrict(softmax(raw, axis=1), np.asarray(m, np.int64))
        validate_probs(probs, m)
        return probs
    tree_info = model.dump_model()["tree_info"]
    payload = pickle.dumps(model.model_to_string(), protocol=pickle.HIGHEST_PROTOCOL)
    info = {"num_trees": int(model.num_trees()),
            "leaves": int(sum(t["num_leaves"] for t in tree_info)), "model_bytes": len(payload), "params": params}
    return model, predict, fit_seconds, info


def _atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def signature_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def cache_decision(receipt_path, signature, oof_sha):
    path = Path(receipt_path)
    if not path.is_file(): return {"cache_hit": False, "new_fits": 0}
    prior = json.loads(path.read_text(encoding="utf-8"))
    hit = prior.get("signature_sha256") == signature and prior.get("oof_sha256") == oof_sha
    return {"cache_hit": bool(hit), "new_fits": 0 if hit else int(prior.get("new_fits", 0))}


def enforce_fit_budget(ledger, planned_new_fits, max_new_fits):
    if int(ledger.get("total_new_fits", 0)) + int(planned_new_fits) > int(max_new_fits):
        raise RuntimeError("P3 fit budget exceeded")


def _set_below_normal():
    if os.name == "nt":
        try: ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
        except Exception: pass


def _read_asset(path, columns=None):
    return pd.read_parquet(path, columns=columns)


def _peak_rss_mb():
    """读取当前 Windows 进程 PeakWorkingSetSize（显式 64-bit HANDLE）；非 Windows 回退 resource。"""
    if os.name == "nt":
        try:
            import ctypes.wintypes as wt
            class Counters(ctypes.Structure):
                _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wt.HANDLE
            psapi = ctypes.windll.psapi
            psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(Counters), wt.DWORD]
            psapi.GetProcessMemoryInfo.restype = wt.BOOL
            c = Counters(); c.cb = ctypes.sizeof(c)
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
                return float(c.PeakWorkingSetSize / (1024 * 1024))
        except Exception:
            pass
    try:
        import resource
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    except Exception:
        return None


def _output_frame(va, probs):
    cols = ("window_id", "match_id", "season", "market", "kind", "mcat", "side", "line", "is_star", "is_half",
            "league", "hk_odds", "kickoff_utc", "unit", "y_unb")
    out = va.loc[:, [c for c in cols if c in va]].copy()
    if "match_id" in out: out["match_id"] = out.match_id.to_numpy(dtype=np.int64)
    for j, name in enumerate(("p_loss", "p_half_loss", "p_push", "p_half_win", "p_win")): out[name] = probs[:, j]
    out["ev_unit"] = probs @ UNITS
    out["prob_unb"] = probs[:, 2:].sum(axis=1)
    return out


def _hash_frame(frame, cols):
    return hashlib.sha256(pd.util.hash_pandas_object(frame[cols], index=False).values.tobytes()).hexdigest()


def _live_a_probs(va, window, plan, mask):
    path = Path(plan["tracks"]["big5_live_54f"]["baseline_arm_A_oof_parquet"])
    base_oof = pd.read_parquet(path)
    pcols = ["p_loss_seed_42", "p_half_loss_seed_42", "p_push_seed_42", "p_half_win_seed_42", "p_win_seed_42"]
    keys = ["window_id", "match_id", "market", "side", "line"]
    needs = [*keys, "unit", "y_unb", *pcols]
    if any(c not in base_oof for c in needs): raise ValueError("frozen Live A OOF is missing required columns")
    ref = base_oof.loc[base_oof.window_id.eq(window)].copy()
    left, right = va[keys + ["unit", "y_unb"]].copy(), ref[keys + ["unit", "y_unb"]].copy()
    left["line"] = pd.to_numeric(left.line).round(6); right["line"] = pd.to_numeric(right.line).round(6)
    match = left.merge(right.assign(_p=np.arange(len(right), dtype=np.int64)), on=keys, how="left", validate="one_to_one", suffixes=("", "_ref"))
    if len(match) != len(va) or match._p.isna().any(): raise ValueError("Live A seed-42 rows do not exactly align")
    if not np.array_equal(match.unit.to_numpy(), match.unit_ref.to_numpy()) or not np.array_equal(match.y_unb.to_numpy(), match.y_unb_ref.to_numpy()):
        raise ValueError("Live A seed-42 labels differ from validation")
    probs = ref.iloc[match._p.to_numpy(dtype=np.int64)][pcols].to_numpy(dtype=np.float64)
    validate_probs(probs, mask)
    return probs


def _worker_init():
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"
    _set_below_normal()


def _run_window(payload):
    """单窗 worker：本窗训练、OOF、扰动与诊断均留在同一进程内。"""
    _worker_init()
    window, tr, va, track, feat_cols, plan, out_root, signature_base, data_sha, skip_perturb = payload
    folder = Path(out_root) / window; folder.mkdir(parents=True, exist_ok=True)
    fit_rows, ledger_rows = [], []
    _, _, mask_tr = five_state_geometry(tr); _, _, mask_va = five_state_geometry(va)
    y_tr = np.searchsorted(UNITS, tr.unit.to_numpy(dtype=np.float64)).astype(np.int64)
    prior_tr, prior_va = tr[MP].to_numpy(dtype=np.float64), va[MP].to_numpy(dtype=np.float64)
    arms = ("A", "N", "D", "C", "S", "L", "DC")
    probs_by_arm, pred_by_arm, models, diagnostics, infer_times = {}, {}, {}, {}, {}
    transform_by_arm = {}
    # A is OOF-reused in Live and a single native booster in Early.
    started = time.perf_counter()
    if track == "big5_live":
        probs_by_arm["A"] = _live_a_probs(va, window, plan, mask_va)
        models["A"] = None
    else:
        Xa_tr, Xa_va = tr.loc[:, feat_cols].to_numpy(dtype=np.float64), va.loc[:, feat_cols].to_numpy(dtype=np.float64)
        model, pred, sec, info = fit_b04b_lgbm_5state(Xa_tr, y_tr, mask_tr, prior_tr, feature_names=feat_cols)
        infer_start = time.perf_counter(); probs_by_arm["A"] = pred(Xa_va, mask_va, prior_va)
        infer_times["A"] = time.perf_counter() - infer_start; models["A"] = model
        pred_by_arm["A"] = lambda changed, cm, cp, mdl=model, fc=feat_cols: _model_predict(mdl, changed.loc[:, fc].to_numpy(dtype=np.float64), cm, cp)
        transform_by_arm["A"] = lambda changed: changed.loc[:, feat_cols].to_numpy(dtype=np.float64)
        ledger_rows.append(("A", sec, 1, 0, info))

    nprep = ComboPreprocessor(feat_cols); zn_tr = nprep.fit_transform(tr); zn_va = nprep.transform(va)
    nd = AntisymDecomposer(nprep.output_feature_names).fit(tr, zn_tr)
    dc = None
    causal = CausalC1Preprocessor(feat_cols); zc_tr = causal.fit_transform(tr); zc_va = causal.transform(va)
    dcausal = AntisymCausalC1Preprocessor(feat_cols); zdc_tr = dcausal.fit_transform(tr); zdc_va = dcausal.transform(va)
    designs = {"N": (zn_tr, zn_va, lambda f: nprep.transform(f), None),
               "D": (nd.transform(tr, zn_tr), nd.transform(va, zn_va), lambda f: nd.transform(f, nprep.transform(f)), nd),
               "C": (zc_tr, zc_va, lambda f: causal.transform(f), None),
               "DC": (zdc_tr, zdc_va, lambda f: dcausal.transform(f), dcausal.decomposer)}
    for arm in ("N", "D", "C", "DC"):
        Xtr, Xva, transform, decomposer = designs[arm]
        model, _, sec, info = fit_b04b_lgbm_5state(Xtr, y_tr, mask_tr, prior_tr,
                                                  feature_names=(nprep.output_feature_names if arm == "N" else
                                                  decomposer.output_feature_names if arm in ("D", "DC") else causal.output_feature_names))
        infer_start = time.perf_counter(); probs_by_arm[arm] = _model_predict(model, Xva, mask_va, prior_va)
        infer_times[arm] = time.perf_counter() - infer_start; models[arm] = model
        pred_by_arm[arm] = lambda changed, cm, cp, mdl=model, tx=transform: _model_predict(mdl, tx(changed), cm, cp)
        transform_by_arm[arm] = transform
        ledger_rows.append((arm, sec, 1, 0, info))
        if arm in ("D", "DC"):
            diagnostics[arm] = verify_flip_invariants(va, Xva, decomposer.anti_indices, decomposer.sym_indices, probs_by_arm[arm])
            diagnostics[arm]["col_roles"] = decomposer.col_roles
        if arm == "C": diagnostics[arm] = distribution_diagnostics(tr, causal.centerer.transform(causal._ready(tr)), feature_cols=feat_cols)

    # S uses raw A features; only the card expert is fitted on card rows.
    card_tr = tr.mcat.eq("card").to_numpy(); card_va = va.mcat.eq("card").to_numpy()
    Xs_tr_all = Xa_tr if track == "big5_early" else tr.loc[:, feat_cols].to_numpy(dtype=np.float64)
    Smodel, _, sec, info = fit_b04b_lgbm_5state(Xs_tr_all[card_tr],
                                                y_tr[card_tr], mask_tr[card_tr], prior_tr[card_tr], feature_names=feat_cols)
    Xs_va = va.loc[:, feat_cols].to_numpy(dtype=np.float64)
    infer_start = time.perf_counter(); card_p = _model_predict(Smodel, Xs_va, mask_va, prior_va)
    repl = probs_by_arm["A"].copy(); repl[card_va] = card_p[card_va]
    blend = probs_by_arm["A"].copy(); blend[card_va] = blend_legal(probs_by_arm["A"][card_va], card_p[card_va], mask_va[card_va], .5)
    infer_times["S_replace"] = time.perf_counter() - infer_start; infer_times["S_blend50"] = 0.
    probs_by_arm["S_replace"], probs_by_arm["S_blend50"] = repl, blend
    models["S_card_expert"] = Smodel
    def _s_predict(changed, cm, cp):
        expert = _model_predict(Smodel, changed.loc[:, feat_cols].to_numpy(dtype=np.float64), cm, cp)
        card_mask = changed.mcat.eq("card").to_numpy()
        base_p = probs_by_arm["A"] if track == "big5_live" else pred_by_arm["A"](changed, cm, cp)
        out = base_p.copy(); out[card_mask] = expert[card_mask]
        return out
    def _s_blend_predict(changed, cm, cp):
        expert = _model_predict(Smodel, changed.loc[:, feat_cols].to_numpy(dtype=np.float64), cm, cp)
        card_mask = changed.mcat.eq("card").to_numpy()
        base_p = probs_by_arm["A"] if track == "big5_live" else pred_by_arm["A"](changed, cm, cp)
        return _blend_s_live_or_early(base_p, expert, card_mask, cm)
    pred_by_arm["S_replace"] = _s_predict
    pred_by_arm["S_blend50"] = _s_blend_predict
    ledger_rows.append(("S", sec, 1, 0, info))

    Lprep = ComboPreprocessor(feat_cols); XLtr, XLva = Lprep.fit_transform(tr), Lprep.transform(va)
    L = JointMaskedFiveStateLogit(); sec0 = time.perf_counter(); L.fit(XLtr, y_tr, mask_tr, prior_tr); sec = time.perf_counter() - sec0
    infer_start = time.perf_counter(); probs_by_arm["L"] = L.predict_proba(XLva, mask_va, prior_va)
    infer_times["L"] = time.perf_counter() - infer_start; models["L"] = L
    pred_by_arm["L"] = lambda ch, cm, cp, mdl=L, tx=Lprep.transform: mdl.predict_proba(tx(ch), cm, cp)
    transform_by_arm["L"] = Lprep.transform
    ledger_rows.append(("L", sec, 1, 0, L.receipt_))
    blend_start = time.perf_counter(); probs_by_arm["A+L_eq"] = blend_legal(probs_by_arm["A"], probs_by_arm["L"], mask_va, .5)
    infer_times["A+L_eq"] = time.perf_counter() - blend_start
    blend_start = time.perf_counter(); probs_by_arm["N+L_eq"] = blend_legal(probs_by_arm["N"], probs_by_arm["L"], mask_va, .5)
    infer_times["N+L_eq"] = time.perf_counter() - blend_start
    pred_by_arm["A+L_eq"] = lambda ch, cm, cp: blend_legal(pred_by_arm["A"](ch, cm, cp), pred_by_arm["L"](ch, cm, cp), cm, .5) if track == "big5_early" else None
    pred_by_arm["N+L_eq"] = lambda ch, cm, cp: blend_legal(pred_by_arm["N"](ch, cm, cp), pred_by_arm["L"](ch, cm, cp), cm, .5)

    # 全套 OO F 及融合独立落盘，receipt 的 SHA 覆盖实际 Parquet 字节。
    output_names = ["A", "N", "D", "C", "S_replace", "S_blend50", "L", "A+L_eq", "N+L_eq", "DC"]
    main_names = {"A", "N", "D", "C", "S_replace", "L", "DC"}
    for arm in output_names:
        probs = probs_by_arm[arm]; validate_probs(probs, mask_va)
        dest = folder / f"{arm}.parquet"; _output_frame(va, probs).to_parquet(dest, index=False)
        signature = signature_sha({**signature_base, "window": window, "arm": arm})
        fit_arm = "S" if arm == "S_replace" else arm
        receipt = {"signature_sha256": signature, "data_sha256": data_sha,
                   "feature_cols_sha256": signature_sha(feat_cols), "oof_sha256": base.file_sha(dest),
                   "fit_seconds": next((float(row[1]) for row in ledger_rows if row[0] == fit_arm), 0.),
                   "infer_seconds": float(infer_times.get(arm, 0.)), "peak_rss_mb": _peak_rss_mb(),
                   "model_bytes": next((row[4].get("model_bytes") for row in ledger_rows if row[0] == fit_arm and isinstance(row[4], dict)), None),
                   "model_params_info": next((row[4] for row in ledger_rows if row[0] == fit_arm), {}),
                   "new_fits": int(arm in main_names and arm not in ("A",) or (arm == "A" and track == "big5_early")),
                   "reused_fits": int(arm == "A" and track == "big5_live"), "cache_hit": False,
                   "role": "domain_plus_capacity_combo" if arm.startswith("S_") else None,
                   "diagnostics": diagnostics.get(arm)}
        _atomic_json(dest.with_suffix(".receipt.json"), receipt)
        fit_rows.append({"window": window, "arm": arm, **receipt})

    # 每窗统一生成全部 mode/delta 帧与合法掩码，模型间只复用帧与理论先验，逐臂算完即时落盘。
    perturb_arms = ("A", "N", "D", "C", "S_replace", "S_blend50", "L", "A+L_eq", "N+L_eq", "DC")
    if not skip_perturb:
        if track == "big5_live":
            refpath = Path(r"D:\euro_football_pipeline\artifacts\m3_final_val\local_t20_lgbm\big5_live_B04_B_5state_init_score_perturb.json")
            ref = json.loads(refpath.read_text(encoding="utf-8-sig"))
            records = ref.get("rows", ref.get("windows", ref.get("records", ref))) if isinstance(ref, dict) else ref
            if isinstance(records, dict): records = records.get(window, records)
            elif isinstance(records, list): records = [x for x in records if not isinstance(x, dict) or x.get("window_id", window) == window]
            _atomic_json(folder / "perturb_A_5seed_ref.json", {"source": "reused_5seed_b04b_perturb_ref_not_single_seed", "window": window, "records": records})
            _atomic_json(folder / "perturb_A+L_eq.json", {"status": "skipped_no_live_A_booster_zero_refit_rule"})
        orig_theory = b4.market_features(va, preserve_eff=False)
        shock_cache = []
        shock_cases = [(b4.MODES[0], 0.)] + [(mode, delta) for mode in b4.MODES for delta in b4.DELTAS if delta != 0.]
        for mode, delta in shock_cases:
            changed, theory = b4.shock(va, mode, delta, seed=42, original_theory=orig_theory, return_features=True)
            mp = theory.loc[:, MP].to_numpy(dtype=np.float64)
            _, _, cm = five_state_geometry(changed)
            shock_cache.append((mode, float(delta), changed, mp, cm))
        for arm in perturb_arms:
            if track == "big5_live" and arm in ("A", "A+L_eq"): continue
            base_state = b4._perturb_baseline(va, probs_by_arm[arm])
            rows = []
            for mode, delta, changed, mp, cm in shock_cache:
                if arm in ("S_replace", "S_blend50") and track == "big5_live":
                    card_only = changed.mcat.eq("card").to_numpy()
                    expert = _model_predict(Smodel, changed.loc[:, feat_cols].to_numpy(dtype=np.float64), cm, mp)
                    pred = probs_by_arm["A"].copy()
                    if arm == "S_replace": pred[card_only] = expert[card_only]
                    else: pred[card_only] = blend_legal(probs_by_arm["A"][card_only], expert[card_only], cm[card_only], .5)
                else:
                    pred = pred_by_arm[arm](changed, cm, mp)
                if pred is None: continue
                rows.append({"mode": mode, "delta": delta,
                             "metrics": b4.perturb_metrics(va, changed, probs_by_arm[arm], pred, _baseline=base_state)})
            obj = {"records": rows}
            if track == "big5_live" and arm.startswith("S_"):
                obj["scope_note"] = "live_non_card_held_at_reused_A_oof_only_card_expert_shocked"
            _atomic_json(folder / f"perturb_{arm}.json", obj)

    # 固定随机种子，对所有已拟合模型做一次 5% 特征缺失推理检查。
    rng = np.random.default_rng(42); safe_cols = [c for c in feat_cols if c not in ("water_edge_eff", "mkt_water_skew")]
    drop = rng.random((len(va), len(safe_cols))) < .05; missing = va.copy()
    if safe_cols: missing.loc[:, safe_cols] = missing.loc[:, safe_cols].mask(drop)
    sensitivity = {}
    _, _, mmask = five_state_geometry(missing)
    for arm, predictor in pred_by_arm.items():
        if arm == "A+L_eq" and track == "big5_live": continue
        if arm == "S_replace": continue
        p0 = probs_by_arm[arm]; p1 = predictor(missing, mmask, missing[MP].to_numpy(dtype=np.float64))
        if p1 is None: continue
        from scipy.stats import spearmanr
        sensitivity[arm] = {"prob_mad": float(np.abs(p1 - p0).mean()),
                            "ev_unit_drift": float(np.abs(p1 @ UNITS - p0 @ UNITS).mean()),
                            "spearman": (float(spearmanr(p0 @ UNITS, p1 @ UNITS).statistic)
                                         if np.ptp(p0 @ UNITS) and np.ptp(p1 @ UNITS) else None)}
    expert_missing = _model_predict(Smodel, missing.loc[:, feat_cols].to_numpy(dtype=np.float64), mmask,
                                    missing[MP].to_numpy(dtype=np.float64))
    if card_va.any():
        sensitivity["S_card_expert"] = {
            "prob_mad": float(np.abs(expert_missing[card_va] - card_p[card_va]).mean()),
            "ev_unit_drift": float(np.abs(expert_missing[card_va] @ UNITS - card_p[card_va] @ UNITS).mean()),
            "spearman": (float(spearmanr(card_p[card_va] @ UNITS, expert_missing[card_va] @ UNITS).statistic)
                         if np.ptp(card_p[card_va] @ UNITS) and np.ptp(expert_missing[card_va] @ UNITS) else None)}
    _atomic_json(folder / "missing_sensitivity.json", sensitivity)
    return {"window": window, "fits": fit_rows, "ledger_rows": ledger_rows,
            "fit_seconds": float(sum(x[1] for x in ledger_rows)), "infer_seconds": 0., "peak_rss_mb": _peak_rss_mb()}


def _model_predict(model, X, mask, prior):
    raw = model.predict(np.asarray(X, dtype=np.float64), raw_score=True, num_threads=1)
    raw += np.log(np.maximum(_row_prior(prior, mask), 1e-35))
    return validate_and_return(b4._restrict(softmax(raw, axis=1), np.asarray(mask, dtype=np.int64)), mask)


def _blend_s_live_or_early(base_p, expert_p, card_mask, mask):
    out = base_p.copy(); out[card_mask] = blend_legal(base_p[card_mask], expert_p[card_mask], mask[card_mask], .5)
    return out


def _cached_window(window, out_root, signature_base, feat_cols, skip_perturb):
    folder = Path(out_root) / window
    if not (folder / "missing_sensitivity.json").is_file(): return None
    names = ("A", "N", "D", "C", "S_replace", "S_blend50", "L", "A+L_eq", "N+L_eq", "DC")
    rows = []
    for arm in names:
        dest = folder / f"{arm}.parquet"; receipt_path = dest.with_suffix(".receipt.json")
        if not dest.is_file() or not receipt_path.is_file(): return None
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        signature = signature_sha({**signature_base, "window": window, "arm": arm})
        if receipt.get("signature_sha256") != signature or receipt.get("oof_sha256") != base.file_sha(dest): return None
        rows.append({"window": window, "arm": arm, **receipt, "new_fits": 0, "cache_hit": True})
    if not skip_perturb:
        required = [f"perturb_{a}.json" for a in names if not (a == "A" and signature_base["track"] == "big5_live")]
        if signature_base["track"] == "big5_live": required.append("perturb_A_5seed_ref.json")
        if any(not (folder / name).is_file() for name in required): return None
    return {"window": window, "fits": rows, "ledger_rows": [], "fit_seconds": 0., "infer_seconds": 0., "peak_rss_mb": None}


def run(args):
    """先冻结输入签名与预算，再按窗口执行并由主进程合并拟合账本。"""
    _set_below_normal()
    root = Path(__file__).resolve().parents[3]
    plan = json.loads((root / "research/experiments/EXP-V4-PRED-ARCH/receipts/p3_experiment_plan_frozen.json").read_text(encoding="utf-8"))
    frozen_windows = plan["representative_windows"]
    selected = [w for w in (args.windows.split(",") if args.windows else frozen_windows) if w]
    if any(w not in frozen_windows for w in selected): raise ValueError("window outside frozen representative set")
    cfg = base.load_config(); track = args.track
    track_plan = plan["tracks"]["big5_early_37f" if track == "big5_early" else "big5_live_54f"]
    source = Path(args.data_parquet or track_plan["source_parquet"]); data_sha = base.file_sha(source)
    frame = base.prepare(_read_asset(source), track, cfg, allow_m008_floor_proxy=True)
    frame = b4.enrich(b4.contract_quotes(frame), "B04_B")
    if track == "big5_early" and not args.feature_list_json:
        removed = set(track_plan.get("removed_unknown_utc_cols", ()))
        cfg["tracks"][track]["full_features"] = [c for c in cfg["tracks"][track]["full_features"] if c not in removed]
    feat_cols = json.loads(Path(args.feature_list_json).read_text(encoding="utf-8")) if args.feature_list_json else cfg["tracks"][track]["full_features"]
    window_defs = {
        name: (frame.loc[tr].reset_index(drop=True), frame.loc[val].assign(window_id=name).reset_index(drop=True))
        for name, tr, val in base.windows(frame, cfg, 0)
    }
    out_root = Path(args.out_dir) if args.out_dir else DEFAULT_OUT / track; out_root.mkdir(parents=True, exist_ok=True)
    ledger_path = out_root / "fit_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.is_file() else {"total_new_fits": 0, "windows": {}}
    code_sha = {"preprocessing": base.file_sha(Path(__file__).with_name("p3_preprocessing.py")), "runner": base.file_sha(Path(__file__))}
    signature_base = {"data_sha256": data_sha, "feature_cols": feat_cols, "code_sha256": code_sha,
                      "track": track, "seed": 42}
    # 启动前检查拟合预算；缓存只能在数据签名及实际落盘 OOF 字节均匹配时免计拟合。
    max_fit = 42 if track == "big5_early" else 36
    planned = 0; cached_results = []; pending = []
    for window in selected:
        cached = _cached_window(window, out_root, signature_base, feat_cols, args.skip_perturb)
        if cached is not None: cached_results.append(cached)
        else:
            pending.append(window)
            planned += 6 if track == "big5_live" else 7
    enforce_fit_budget(ledger, planned, max_fit)
    tasks = [(w, *window_defs[w], track, feat_cols, plan, str(out_root), signature_base, data_sha, args.skip_perturb) for w in pending]
    workers = min(max(1, int(args.workers)), len(tasks))
    total = len(cached_results) * 10 + len(tasks) * 10
    total_new = 0; elapsed = 0.; completed = 0
    def record_result(result):
        nonlocal total_new, elapsed, completed
        for row in result["fits"]:
            completed += 1; elapsed += float(row["fit_seconds"])
            new_fit = int(row["new_fits"]); total_new += new_fit
            ledger["windows"].setdefault(result["window"], {})[row["arm"]] = {
                "new_fits": new_fit, "reused_fits": row["reused_fits"], "cache_hit": row["cache_hit"],
                "fit_seconds": row["fit_seconds"], "infer_seconds": row["infer_seconds"],
                "peak_rss_mb": row["peak_rss_mb"], "oof_sha256": row["oof_sha256"]}
            eta = max(0., (elapsed / max(completed, 1)) * (total - completed))
            print(f"[{completed}/{total}] window={result['window']} arm={row['arm']} fit={row['fit_seconds']:.2f}s infer={row['infer_seconds']:.2f}s rss={row['peak_rss_mb'] or 0:.1f}MB eta={eta:.1f}s", flush=True)
        ledger["total_new_fits"] = int(ledger.get("total_new_fits", 0)) + sum(int(r["new_fits"]) for r in result["fits"])
        _atomic_json(ledger_path, ledger)
    for result in cached_results: record_result(result)
    if tasks and workers <= 1:
        for task in tasks: record_result(_run_window(task))
    elif tasks:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool:
            futures = [pool.submit(_run_window, task) for task in tasks]
            for future in as_completed(futures): record_result(future.result())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=("big5_live", "big5_early"), required=True)
    parser.add_argument("--windows", default="")
    parser.add_argument("--arms", default="A,N,D,C,S,L,DC")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir")
    parser.add_argument("--skip-perturb", action="store_true")
    parser.add_argument("--data-parquet")
    parser.add_argument("--feature-list-json")
    run(parser.parse_args())


if __name__ == "__main__": main()
