"""RA timing, legal-state and artifact invariants."""
from __future__ import annotations

import ast
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "research/experiments/EXP-V4-PRED-ARCH"
RECEIPTS = EXP / "receipts"
MAIN = Path(r"D:\euro_football_pipeline")
CHARTS = MAIN / "artifacts/m4_pred_arch/charts_ra"
_spec = importlib.util.spec_from_file_location("ra_regime_adaptation_audit", EXP / "ra_regime_adaptation_audit.py")
ra = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ra)


def test_mature_history_is_strictly_asof_and_future_label_mutation_invariant():
    t = pd.Timestamp("2025-01-10T12:00:00Z")
    history = pd.DataFrame({"label_available_at": [t-pd.Timedelta(seconds=1), t, t+pd.Timedelta(seconds=1)],
                            "unit": [1., 0., -1.]})
    before = ra.mature_history(history, t)
    changed = history.copy(); changed.loc[2, "unit"] = 1000.
    after = ra.mature_history(changed, t)
    assert len(before) == 2
    assert np.array_equal(before.unit.to_numpy(), after.unit.to_numpy())
    assert np.max(np.abs(before.unit.to_numpy()-after.unit.to_numpy())) == 0.0


def test_legal_five_state_projection_and_ev():
    q = np.array([[.2,.2,.2,.2,.2],[.1,.2,.3,.2,.2]])
    mask = np.array([[1,0,1,0,1],[0,1,1,1,0]], dtype=bool)
    out = ra.legal_probs(q, mask)
    assert np.isfinite(out).all()
    assert np.all(out[~mask] == 0.0)
    assert np.allclose(out.sum(axis=1), 1.0)
    assert np.allclose(out @ ra.UNITS, np.sum(out*ra.UNITS, axis=1))


def test_cold_start_identity():
    baseline = np.array([[.1,.2,.4,.2,.1]])
    out = ra.legal_probs(baseline, np.ones_like(baseline, dtype=bool))
    assert np.max(np.abs(out-baseline)) == 0.0


def test_opposite_contracts_are_mirrored():
    frame = pd.DataFrame({"match_id": np.array([9,9], dtype=np.int64), "market":["goal_line"]*2,
        "line":[2.5,2.5], "is_star":[False,False], "kind":["total"]*2, "is_half":[False,False],
        "side":["over","under"], "legal_mask":np.array([31,31],dtype=np.int64)})
    q = np.array([[.05,.10,.20,.25,.40],[.40,.20,.20,.10,.10]])
    mirrored, pairs = ra.enforce_mirror(frame,q)
    assert pairs == 1
    assert np.max(np.abs(mirrored[0]-mirrored[1,::-1])) == 0.0
    assert abs(float(mirrored[0]@ra.UNITS + mirrored[1]@ra.UNITS)) <= 1e-15


def test_receipts_no_2627_nan_and_size_caps():
    caps = {"ra0_capability_matrix.json": 150_000, "ra1_drift_map_summary.json": 200_000,
            "ra2_adaptation_eval_summary.json": 250_000, "ra_m006_contract_gap.json": 100_000,
            "ra_compute_ledger.json": 50_000}
    for name, cap in caps.items():
        path = RECEIPTS/name
        assert path.exists() and path.stat().st_size < cap
        data = json.loads(path.read_text(encoding="utf-8"))
        if name in {"ra1_drift_map_summary.json", "ra2_adaptation_eval_summary.json"}:
            assert data["protocol"]["2026_27_rows"] == 0
        def walk(x):
            if isinstance(x, dict): return all(walk(v) for v in x.values())
            if isinstance(x, list): return all(walk(v) for v in x)
            if isinstance(x, float): return math.isfinite(x)
            return True
        assert walk(data)
    assert json.loads((RECEIPTS/"ra1_drift_map_summary.json").read_text(encoding="utf-8"))["protocol"]["2026_27_rows"] == 0
    assert json.loads((RECEIPTS/"ra2_adaptation_eval_summary.json").read_text(encoding="utf-8"))["protocol"]["2026_27_rows"] == 0
    names = sorted(CHARTS.glob("RA_*.png"))
    assert len(names) == 12
    for path in names:
        assert path.stat().st_size > 20_000
        from PIL import Image
        with Image.open(path) as img:
            assert img.info.get("dpi", (0,0))[0] >= 299


def test_no_sys_path_injection_or_python_caches():
    for path in (EXP/"ra_regime_adaptation_audit.py", EXP/"tests_ra_invariants.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {"insert", "append"}:
                assert not (isinstance(node.func.value, ast.Attribute) and isinstance(node.func.value.value, ast.Name)
                            and node.func.value.value.id == "sys" and node.func.value.attr == "path")
    assert not list(ROOT.rglob("__pycache__"))
    assert not list(ROOT.rglob(".pytest_cache"))
