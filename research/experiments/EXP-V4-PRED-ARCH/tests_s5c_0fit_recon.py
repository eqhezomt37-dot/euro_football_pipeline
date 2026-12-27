"""S5C-0FIT-RECON 零训练对账与 H02 实水桥不变量测试。"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "receipts" / "s5c_0fit_recon"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_five_state_water_identity_exact() -> None:
    recon = _load("test_s5c_recon", HERE / "s5c_0fit_recon.py")
    units = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    hk = np.array([0.85, 0.72, 0.90, 0.64, 1.15])
    w, disc = recon.compute_water_and_discount(units, hk)
    np.testing.assert_allclose(w, units + disc, atol=1e-15)
    np.testing.assert_allclose(w, np.where(units > 0, units * hk, units), atol=1e-15)


def test_corrected_bootstrap_preserves_empty_days_and_nan_on_zero_denom() -> None:
    recon = _load("test_s5c_recon_boot", HERE / "s5c_0fit_recon.py")
    stats = _load("test_s5c_stats", HERE / "eval_stats_unified.py")
    # 单窗 10 天跨度仅 1 天有单，保留 9 个空日，重抽必出现空分母并应标为 NaN 而非 0
    df_a = pd.DataFrame({"window_id": ["W1"], "sales_day": ["2024-01-01"], "unit": [1.0], "water": [0.8]})
    df_b = pd.DataFrame({"window_id": ["W1", "W1"], "sales_day": ["2024-01-01", "2024-01-10"], "unit": [-1.0, 1.0], "water": [-1.0, 0.8]})
    rows, wd = recon.corrected_window_block_bootstrap(df_a, df_b, stats, ("unbeaten_rate", "water_total"), block_days=3, B=200, seed=42)
    assert wd[0]["calendar_days"] == 10
    assert wd[0]["empty_days"] == 8
    ub_row = next(r for r in rows if r["metric"] == "unbeaten_rate")
    assert ub_row["degenerate_draws"] > 0
    assert ub_row["valid_draws"] + ub_row["degenerate_draws"] == 200


def test_s5c_receipts_closure_and_guardrails() -> None:
    manifest = json.loads((OUT / "s5c_manifest.json").read_text(encoding="utf-8-sig"))
    assert manifest["fits_used"] == 0
    assert manifest["cumulative_fits"] == 105
    assert manifest["remaining_frozen_fits"] == 11
    assert manifest["season_2026_27_rows"] == 0
    assert manifest["png_count"] == 0
    assert manifest["m2_gate_rc"] == 0
    assert not list(OUT.rglob("*.png"))

    bridge = pd.read_csv(OUT / "s5c_h02_water_bridge.csv", encoding="utf-8-sig")
    summary = json.loads((OUT / "s5c_h02_water_bridge_summary.json").read_text(encoding="utf-8-sig"))
    for track in ("EARLY_1900_COMMON_POOL", "LIVE_J1_COMMON_CLOCK"):
        sub = bridge[bridge["track"].eq(track)]
        assert len(sub) == 4
        assert abs(sub["delta_n"].sum() - summary[track]["delta_n"]) == 0
        assert abs(sub["delta_unit"].sum() - summary[track]["delta_unit"]) < 1e-3
        assert abs(sub["delta_water"].sum() - summary[track]["delta_water"]) < 1e-3
        assert abs((sub["delta_unit"].sum() + sub["delta_water_discount"].sum()) - summary[track]["delta_water"]) < 1e-3
        assert summary[track]["closure_max_abs_err"] < 1e-9
