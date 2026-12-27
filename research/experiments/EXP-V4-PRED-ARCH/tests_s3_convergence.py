"""S3 收敛回执、合法概率、前沿边界与成图不变量。"""
import json
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "research/experiments/EXP-V4-PRED-ARCH"
RECEIPTS = EXP / "receipts"
DATA = RECEIPTS / "stage3_chart_data"
CHARTS = Path(r"D:\euro_football_pipeline\artifacts\m4_pred_arch\charts_stage3_convergence")
PNG_NAMES = (
    "S3_01_dual_attribution_capacity_and_hetero.png",
    "S3_02_dual_prior_shrinkage_0_to_15.png",
    "S3_03_quality_quantity_risk_frontier.png",
)


def _read_receipt():
    path = RECEIPTS / "s3_live_zero_retrain_convergence.json"
    assert path.is_file() and path.stat().st_size > 0
    return json.loads(path.read_text(encoding="utf-8"))


def test_receipt_and_all_probability_arms_are_valid():
    result = _read_receipt()
    meta = result["meta"]
    assert meta["new_pred_model_fits"] == 0
    assert meta["rows"] == 184534
    assert meta["windows"] == 31
    assert meta["season_2026_27_rows"] == 0
    assert meta["zero_training_arm_count"] == 29
    metrics = result["all_arms_prob_metrics"]
    assert len(metrics) == 29
    assert set(result["all_arms_std_policy"]) == set(metrics)
    for row in metrics.values():
        assert row["max_illegal_mass"] == 0.0
        assert row["max_sum_err"] <= 1e-12


def test_s31_seed_capacity_and_equal_budget_comparisons_exist():
    result = _read_receipt()
    arms = set(result["all_arms_prob_metrics"])
    for family in ("LGBM", "XGB", "DUAL_1p1"):
        for seed in ("42", "2024", "7", "100", "2025"):
            assert f"{family}_s{seed}" in arms
    for family in ("LGBM", "XGB"):
        for count in (2, 3, 4, 5):
            assert f"{family}_{count}s" in arms
    assert {"DUAL_1p1_s42", "DUAL_2p2", "DUAL_3p3", "DUAL_eq"} <= arms
    pairs = {row["pair_id"] for row in result["s31_paired_bootstrap"]}
    assert {"DUAL_1p1_vs_LGBM_2s", "DUAL_1p1_vs_XGB_2s", "DUAL_2p2_vs_LGBM_4s",
            "DUAL_2p2_vs_XGB_4s", "DUAL_eq_vs_LGBM_5s", "DUAL_eq_vs_XGB_5s"} <= pairs
    data = pd.read_csv(DATA / "s31_dual_attribution.csv", encoding="utf-8-sig")
    assert {"LGBM_2s", "XGB_2s", "DUAL_1p1_s42", "LGBM_4s", "XGB_4s", "DUAL_2p2", "DUAL_eq"} <= set(data.arm)


def test_s32_prior_grid_and_linear_projection_closure():
    result = _read_receipt()
    rows = result["s32_prior_shrinkage_rows"]
    assert [row["alpha_pct"] for row in rows] == [0, 5, 10, 15]
    assert [row["arm"] for row in rows] == ["DUAL_eq", "DUAL_prior05", "DUAL_prior10", "DUAL_prior15"]
    assert set(result["s32_prior_projection_closure"]) == {"5", "10", "15"}
    assert all(error <= 1e-12 for error in result["s32_prior_projection_closure"].values())
    pairs = {row["pair_id"] for row in result["s32_paired_bootstrap"]}
    assert pairs == {"DUAL_prior05_vs_00", "DUAL_prior10_vs_00", "DUAL_prior15_vs_00"}
    data = pd.read_csv(DATA / "s32_dual_prior_shrinkage.csv", encoding="utf-8-sig")
    assert data.alpha_pct.tolist() == [0, 5, 10, 15]


def test_s33_causal_and_posthoc_frontiers_are_separate():
    causal = pd.read_csv(DATA / "s33_causal_frontier.csv", encoding="utf-8-sig")
    posthoc = pd.read_csv(DATA / "s33_posthoc_topk_frontier.csv", encoding="utf-8-sig")
    assert set(causal.frontier_type) == {"causal_online"}
    assert posthoc.frontier_type.str.startswith("posthoc_topk::").all()
    assert "cap5_q25_g76_locked" in set(causal.label)
    assert 1382 in set(posthoc.k_target)
    assert {"cap", "q_quantile", "exec_water_min", "history_water_min"} <= set(causal.columns)
    assert {"k_target", "water_min", "arm"} <= set(posthoc.columns)
    assert not ("label" in posthoc.columns and "k_target" in causal.columns)


def test_three_300_dpi_charts_are_nonempty():
    for name in PNG_NAMES:
        path = CHARTS / name
        assert path.is_file() and path.stat().st_size > 0
        with Image.open(path) as image:
            dpi = image.info.get("dpi", (0, 0))
            assert image.width > 0 and image.height > 0
            assert min(dpi) >= 299
