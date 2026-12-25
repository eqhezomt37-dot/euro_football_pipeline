"""仅使用合成样本验证 M3.03 注册、折边界及特征掩码。"""
from dataclasses import FrozenInstanceError
from functools import partial
from pathlib import Path

import polars as pl
import pytest

from legacy import m3_03_feature_ablation
from legacy.m3_03_feature_ablation import fit_fold_scaler, register_ablation_group, transform_fold
from legacy.m3_protocol import load_protocol


FEATURES = ("form", "constant", "unseen", "partial")


@pytest.fixture
def historical_protocol(monkeypatch):
    # 旧调用方直接导入读取器，在这些用例内绑定历史 v1 原件。
    archived = Path(__file__).with_name("fixtures") / "m3_preregistration_v1.yaml"
    monkeypatch.setattr(m3_03_feature_ablation, "load_protocol", partial(load_protocol, archived))


def _fit():
    return pl.DataFrame({
        "fixture_id": pl.Series([2**31 + 11, 2**31 + 12, 2**31 + 13], dtype=pl.UInt32),
        "phase": ["train"] * 3,
        "season": ["2019-20", "2021-22", "2025-26"],
        "form": [2, 4, 6],
        "constant": [-5.0] * 3,
        "unseen": [None] * 3,
        "partial": [None, 7.0, None],
        "partial__permanent_missing": [True, False, False],
    })


def _later(phase, changed=False):
    return pl.DataFrame({
        "fixture_id": pl.Series([2**53 + 1, 2**53 + 3], dtype=pl.UInt64),
        "phase": [phase] * 2,
        "season": ["2026-27" if phase == "stress" else "2025-26"] * 2,
        "form": [10_000, -10_000] if changed else [4, 6],
        "constant": [-5, -3],
        "unseen": [999.0, None],
        "partial": [None, 7.0],
        "partial__permanent_missing": [True, False],
    })


@pytest.mark.parametrize("phase", ["val", "cal_tail", "stress"])
@pytest.mark.usefixtures("historical_protocol")
def test_fit_parameters_do_not_consume_other_phases(phase):
    fit = _fit()
    scaler = fit_fold_scaler(fit, FEATURES)
    original = transform_fold(_later(phase), scaler)
    changed = transform_fold(_later(phase, changed=True), scaler)
    again = transform_fold(_later(phase), scaler)
    assert scaler == fit_fold_scaler(fit, FEATURES)
    assert original.equals(again) and original["form"].to_list() != changed["form"].to_list()
    assert scaler.scales[0].center == 4.0
    assert scaler.scales[0].scale == pytest.approx((8 / 3) ** 0.5)
    assert original["form"].to_list() == pytest.approx([0.0, 2 / (8 / 3) ** 0.5])
    with pytest.raises(FrozenInstanceError):
        scaler.scales[0].center = 99
    with pytest.raises(ValueError, match="only train"):
        fit_fold_scaler(pl.concat([fit, _later(phase)], how="vertical_relaxed"), FEATURES)


@pytest.mark.usefixtures("historical_protocol")
def test_stress_season_cannot_be_relabelled_as_training():
    stress = _later("stress").with_columns(pl.lit("train").alias("phase"))
    with pytest.raises(ValueError, match="stress is transform only"):
        fit_fold_scaler(stress, FEATURES)


@pytest.mark.usefixtures("historical_protocol")
def test_constant_unseen_and_two_distinct_missing_masks():
    scaler = fit_fold_scaler(_fit(), FEATURES)
    assert [(s.observed_fit, s.center, s.scale) for s in scaler.scales[1:]] == [
        (3, -5.0, 1.0), (0, None, None), (1, 7.0, 1.0),
    ]
    transformed = transform_fold(_later("val"), scaler)
    assert transformed["constant"].to_list() == [0.0, 2.0]
    assert transformed["unseen"].to_list() == [None, None]
    assert transformed["unseen__missing"].to_list() == [False, True]
    assert transformed["unseen__permanent_missing"].to_list() == [False, False]
    assert transformed["partial"].to_list() == [None, 0.0]
    assert transformed["partial__missing"].to_list() == [False, False]
    assert transformed["partial__permanent_missing"].to_list() == [True, False]
    train = transform_fold(_fit(), scaler)
    assert train["partial__missing"].to_list() == [False, False, True]
    assert train["partial__permanent_missing"].to_list() == [True, False, False]
    assert train.schema["partial__missing"] == pl.Boolean
    assert train.schema["partial"] == pl.Float64
    assert transform_fold(_later("val").clear(), scaler).is_empty()


@pytest.mark.usefixtures("historical_protocol")
def test_uint_ids_to_int64_without_float_rounding_or_reordering():
    fit = _fit().rename({"fixture_id": "match_id"})
    scaler = fit_fold_scaler(fit, FEATURES, id_columns=("match_id",))
    result = transform_fold(fit.reverse(), scaler)
    assert result.schema["match_id"] == pl.Int64
    assert result["match_id"].to_list() == [2**31 + 13, 2**31 + 12, 2**31 + 11]
    later = transform_fold(_later("cal_tail").rename({"fixture_id": "match_id"}), scaler)
    assert later["match_id"].to_list() == [2**53 + 1, 2**53 + 3]
    assert "phase" not in later.columns and "season" not in later.columns


@pytest.mark.parametrize(
    ("name", "values", "message"),
    [
        ("fixture_id", [5.0, 8.0, 7.0], "expected integer IDs"),
        ("fixture_id", [None, 8, 7], "cannot be null"),
        ("fixture_id", [-5, 8, 7], "positive Int64"),
        ("form", [float("nan"), 2, 3], "non-finite"),
        ("form", [float("inf"), 2, 3], "non-finite"),
        ("partial", [2.0, 7.0, None], "permanently missing"),
        ("partial__permanent_missing", [None, False, False], "non-null Boolean"),
        ("phase", [None, "train", "train"], "only train"),
        ("season", ["2026-27", "2025-26", "2025-26"], "stress is transform only"),
    ],
)
@pytest.mark.usefixtures("historical_protocol")
def test_unknown_or_contradictory_values_fail_closed(name, values, message):
    with pytest.raises(ValueError, match=message):
        fit_fold_scaler(_fit().with_columns(pl.Series(name, values)), FEATURES)


@pytest.mark.usefixtures("historical_protocol")
def test_fit_ids_must_fit_int64_and_cannot_be_scaled():
    too_large = pl.Series("fixture_id", [2**63, 2, 3], dtype=pl.UInt64)
    with pytest.raises(ValueError, match="signed Int64"):
        fit_fold_scaler(_fit().with_columns(too_large), FEATURES)
    with pytest.raises(ValueError, match="cannot be scaled"):
        fit_fold_scaler(_fit(), ("fixture_id",))
    with pytest.raises(ValueError, match="schema missing"):
        fit_fold_scaler(_fit(), ("unregistered",))


BASELINE = ("movement", "quality", "xg", "lineup", "pressing", "rest")
FAMILIES = {
    "F02": ("movement", "quality"),
    "F07": ("xg",),
    "F10": ("lineup", "quality"),  # quality 显式登记为跨族受影响列。
    "F13": ("pressing",),
}
ARMS = (("B1", None), ("ABL_F02", "F02"), ("ABL_F07", "F07"), ("ABL_F10", "F10"), ("ABL_F13", "F13"))


def _register(arms=ARMS, families=FAMILIES):
    return register_ablation_group(
        "FEATURE_FAMILY_ABLATION",
        product="big5_early",
        baseline_features=BASELINE,
        family_features=families,
        arms=arms,
    )


def test_arms_choose_ordered_columns_and_preserve_frozen_b1():
    plan = _register()
    assert tuple(arm.arm_id for arm in plan.arms) == tuple(arm[0] for arm in ARMS)
    assert plan.arms[0].features == BASELINE
    assert plan.arms[1].features == ("xg", "lineup", "pressing", "rest")
    assert plan.arms[3].features == ("movement", "xg", "pressing", "rest")
    assert 4 <= len({arm.features for arm in plan.arms}) <= 6


@pytest.mark.parametrize(
    ("arms", "families", "message"),
    [
        (ARMS[:3], FAMILIES, "4–6"),
        (ARMS + (("EXTRA1", "F02"), ("EXTRA2", "F02")), FAMILIES, "4–6"),
        ((ARMS[1], ARMS[0], *ARMS[2:]), FAMILIES, "首臂"),
        ((("B1", "F02"), *ARMS[1:]), FAMILIES, "entire frozen baseline"),
        ((ARMS[0], ARMS[1], ("abl_f02", "F07"), *ARMS[3:]), FAMILIES, "重复"),
        ((ARMS[0], ARMS[1], ("OTHER", "F02"), *ARMS[3:]), FAMILIES, "duplicates"),
        (ARMS, {**FAMILIES, "F13": ("quality", "movement")}, "duplicates"),
        (ARMS, {**FAMILIES, "F13": ()}, "unique"),
        (ARMS, {**FAMILIES, "F13": ("unknown",)}, "outside B1"),
        (ARMS, {**FAMILIES, "F13": BASELINE}, "every feature"),
        (ARMS, {key: value for key, value in FAMILIES.items() if key != "F13"}, "registered feature family"),
    ],
)
def test_screen_rejects_duplicate_or_nonindependent_arms(arms, families, message):
    with pytest.raises(ValueError, match=message):
        _register(arms, families)


@pytest.mark.parametrize("count", [4, 5, 6])
def test_each_registered_group_accepts_budget_without_filler(count):
    families = {**FAMILIES, "F14": ("rest",)}
    allowed = (*ARMS, ("ABL_F14", "F14"))[:count]
    group = _register(allowed, families)
    assert len(group.arms) == len({arm.features for arm in group.arms}) == count
