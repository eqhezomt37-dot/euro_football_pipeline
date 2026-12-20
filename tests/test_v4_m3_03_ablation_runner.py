import polars as pl
import pytest

from v4.m3_03_ablation_runner import (
    FAMILIES_EARLY,
    FAMILIES_LIVE,
    arm_model_families,
    build_group,
    feature_family_map,
    validate_windows,
)
from v4.m3_03_feature_ablation import fit_fold_scaler, transform_fold
from v4.m3_b1_big5_runner import _flatten_feature_set
from v4.m3_b1_pipeline import guard_fit_seasons


def test_feature_families_are_complete_and_disjoint_for_both_tracks():
    expected = (("big5_early", "V3_3_EARLY_CLEAN", 43, FAMILIES_EARLY),
                ("big5_live", "V3_3_LIVE_CLEAN", 54, FAMILIES_LIVE))
    for product, feature_set, count, families in expected:
        flat = _flatten_feature_set(feature_set)
        all_members = [name for columns in feature_family_map(product).values() for name in columns]
        assert len(flat) == count
        assert len(all_members) == count
        assert len(set(all_members)) == count
        assert set(all_members) == set(flat)


def test_missing_mask_scaler_uses_train_rows_only():
    fold = pl.DataFrame({
        "fixture_id": pl.Series([11, 12, 13], dtype=pl.Int64),
        "season": ["2023-24", "2023-24", "2024-25"],
        "phase": ["train", "train", "val"],
        "signal": [1.0, 3.0, 1000.0],
    })
    scaler = fit_fold_scaler(fold.filter(pl.col("phase") == "train"), ("signal",))
    assert scaler.scales[0].center == 2.0
    transformed = transform_fold(fold.filter(pl.col("phase") == "val"), scaler)
    assert transformed["signal"][0] == 998.0
    assert transformed["signal__missing"][0] is False


def test_open_season_is_blocked_from_train_and_screen():
    with pytest.raises(ValueError, match="2026-27"):
        guard_fit_seasons(["2026-27"], role="train")
    with pytest.raises(ValueError, match="2026-27"):
        guard_fit_seasons(["2026-27"], role="dev_selection")
    with pytest.raises(ValueError, match="2026-27"):
        validate_windows(("2026-10",))
    validate_windows(("2026-04",))


@pytest.mark.parametrize("product,group_id", (("big5_early", "F2"), ("big5_live", "F2")))
def test_ctrl_xgb_only_uses_full_features_and_single_adapter(product, group_id):
    group = build_group(product, group_id)
    baseline = next(arm.features for arm in group.arms if arm.arm_id == "B1")
    control = next(arm for arm in group.arms if arm.arm_id == "CTRL_XGB_ONLY")
    assert control.features == baseline
    assert arm_model_families("CTRL_XGB_ONLY") == ("xgboost",)
