import polars as pl
import pytest

from v4.legacy.m3_03_ablation_runner import (
    FAMILIES_EARLY,
    FAMILIES_LIVE,
    _market_slices,
    _window_split,
    arm_model_families,
    build_group,
    build_finalist_group,
    feature_family_map,
    validate_windows,
)
from v4.legacy.m3_03_feature_ablation import fit_fold_scaler, transform_fold
from v4.legacy.m3_b1_big5_runner import _flatten_feature_set
from v4.legacy.m3_b1_pipeline import guard_fit_seasons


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


@pytest.mark.parametrize("product,expected", (
    ("big5_early", (43, 34, 24, 17)),
    ("big5_live", (54, 45, 37, 30)),
))
def test_finalist_feature_counts_and_drop_sets(product, expected):
    arms = ("B1", "SLIM_NO_SCHED_COACH", "SLIM_NO_SCHED_COACH_HIST",
            "SLIM_NO_SCHED_COACH_HIST_REF")
    group = build_finalist_group(product, arms)
    assert tuple(len(arm.features) for arm in group.arms) == expected
    baseline = set(group.arms[0].features)
    for previous, current in zip(group.arms, group.arms[1:]):
        assert set(current.features) < set(previous.features)
        assert set(previous.features) - set(current.features) <= baseline
    assert len({arm.features for arm in group.arms}) == 4


def test_stress_window_is_read_only_for_training():
    ko = pl.Series(["2026-07-15T10:00:00Z", "2025-08-15T10:00:00Z", "2026-10-15T10:00:00Z"]).str.to_datetime(time_zone="UTC").dt.epoch("ns").to_numpy()
    ready = ko + 150 * 60 * 1_000_000_000
    seasons = __import__("numpy").array(["2026-27", "2025-26", "2026-27"])
    val_idx, train_idx = _window_split("2026-10", "stress", ko, ready, seasons)
    assert val_idx.tolist() == [2]
    assert train_idx.tolist() == [1]


def test_market_slice_metrics_are_aggregated_separately():
    import numpy as np

    mids = np.array([1, 2, 1, 2, 1, 2], dtype=np.int64)
    y = np.array([1, 0, 0, 1, 1, 0], dtype=np.float64)
    unit = np.array([1, -1, -1, 1, 1, -1], dtype=np.float64)
    days = np.array(["d1", "d2"] * 3)
    mcats = np.array(["goal", "goal", "corner", "corner", "card", "card"])
    probs = np.array([0.8, 0.2, 0.4, 0.7, 0.9, 0.1])
    sliced = _market_slices(mids, y, unit, days, mcats, probs)
    assert set(sliced) == {"goal", "corner", "card"}
    assert all(sliced[market]["rows"] == 2 and sliced[market]["unique_matches"] == 2 for market in sliced)
    assert sliced["card"]["top25_unbeaten_rate"] == 1.0
