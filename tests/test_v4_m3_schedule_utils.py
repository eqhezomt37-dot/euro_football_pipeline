from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from v4.contracts import read_json
from v4.m3_schedule_utils import (
    RetrainSlice, effective_sample_size, eligible_train_ids, exponential_weights,
    retrain_schedule,
)


def utc(y, m, d=1, **kwargs):
    return datetime(y, m, d, tzinfo=timezone.utc, **kwargs)


def test_half_life_weights_match_manual_values():
    np.testing.assert_array_equal(exponential_weights([0, 90, 180, 270], 90),
                                  [1.0, 0.50, 0.25, 0.125])
    np.testing.assert_array_equal(exponential_weights([0, 90, 180, 270], None),
                                  [1.0, 1.0, 1.0, 1.0])
    assert effective_sample_size([1.0, 0.5, 0.25]) == pytest.approx(49 / 21)


def test_ess_increases_with_half_life_on_fixed_cohort():
    ages = [0, 70, 100, 360, 730, 1000]
    scores = [effective_sample_size(exponential_weights(ages, half_life))
              for half_life in (90, 180, 365, 730, None)]
    assert all(a < b for a, b in zip(scores, scores[1:]))
    assert scores[-1] == 6


def test_ess_extreme_scales_and_zero_samples():
    assert exponential_weights([], 90).shape == (0,)
    assert effective_sample_size([]) == effective_sample_size([0.0, 0.0]) == 0
    shortest = np.finfo(np.float64).smallest_subnormal
    with np.errstate(all="raise"):
        tiny = exponential_weights([0, 1, 2], shortest)
        np.testing.assert_array_equal(tiny, [1, 0, 0])
        assert effective_sample_size(tiny) == 1
        assert effective_sample_size([1e-300, 2e-300]) == pytest.approx(1.8)
        assert effective_sample_size([1e300, 2e300]) == pytest.approx(1.8)


@pytest.mark.parametrize("value", [-1, float("inf"), float("nan")])
def test_invalid_or_future_weight_inputs_are_rejected(value):
    for function in (lambda: exponential_weights([value], 90),
                     lambda: effective_sample_size([value])):
        with pytest.raises(ValueError, match="finite and nonnegative"):
            function()


@pytest.mark.parametrize("half_life", [0, -30, True, float("nan"), float("inf"), "90"])
def test_invalid_half_life_is_rejected(half_life):
    with pytest.raises(ValueError, match="half_life_days"):
        exponential_weights([0], half_life)


def test_real_calendar_fit_counts_and_contiguous_reuse_windows():
    first, last = utc(2024, 8), utc(2025, 2)
    schedules = [retrain_schedule(first, last, history_start=utc(2019, 8),
                                  cadence_months=months)
                 for months in (1, 2, 3, None)]
    assert [len(windows) for windows in schedules] == [6, 3, 2, 1]
    assert [window.eval_start for window in schedules[1]] == [
        utc(2024, 8), utc(2024, 10), utc(2024, 12)]
    assert [window.eval_start for window in schedules[2]] == [utc(2024, 8), utc(2024, 11)]
    for windows in schedules:
        assert windows[0].eval_start == first
        assert windows[-1].eval_end == last
        assert all(w.train_end < w.eval_start for w in windows)
        assert all(a.eval_end == b.eval_start for a, b in zip(windows, windows[1:]))


def test_calendar_uses_utc_not_host_timezone_and_handles_partial_first_month():
    offset = timezone(timedelta(hours=8))
    local_start = datetime(2024, 2, 1, 3, tzinfo=offset)
    windows = retrain_schedule(local_start, utc(2024, 3, 5), history_start=utc(2019, 8),
                               history_months=12, cadence_months=1)
    assert windows[0].eval_start == utc(2024, 1, 31, hour=19)
    assert windows[0].train_start == utc(2023, 1, 31, hour=19)
    assert [w.eval_start for w in windows[1:]] == [utc(2024, 2), utc(2024, 3)]
    assert {w.eval_start.tzinfo for w in windows} == {timezone.utc}
    leap = retrain_schedule(utc(2024, 2, 29), utc(2024, 3), history_start=utc(2019, 8),
                            history_months=12, cadence_months=1)
    assert leap[0].train_start == utc(2023, 2, 28)


@pytest.mark.parametrize("cadence, history", [(4, None), (True, None), (2.0, None), (1, 0)])
def test_reject_nonregistered_calendar_representatives(cadence, history):
    with pytest.raises(ValueError, match="months"):
        retrain_schedule(utc(2024, 8), utc(2024, 9), history_start=utc(2019, 8),
                         cadence_months=cadence, history_months=history)


def test_duplicate_cutoff_or_naive_datetimes_are_rejected():
    with pytest.raises(ValueError, match="train_end < eval_start"):
        RetrainSlice(utc(2024, 1), utc(2024, 9), utc(2024, 9), utc(2024, 10))
    with pytest.raises(ValueError, match="timezone-aware"):
        retrain_schedule(datetime(2024, 9, 1), utc(2024, 10),
                         history_start=utc(2019, 8), cadence_months=1)


def test_future_injection_cannot_change_current_fit_and_ids_stay_int64():
    window, = retrain_schedule(utc(2024, 9), utc(2024, 10), history_start=utc(2019, 8),
                               cadence_months=None)
    fixture_ids = np.array([4_267_814_228, 7, 8, 9, 10], dtype=np.uint32)
    decisions = [
        utc(2024, 8, 15), utc(2024, 8, 31), utc(2024, 9), utc(2024, 9, 2), utc(2019, 7),
    ]
    ready = [
        window.train_end.astimezone(timezone(timedelta(hours=8))),
        window.eval_start, utc(2024, 9, 2), utc(2024, 9, 3), utc(2019, 7, 2),
    ]
    original = eligible_train_ids(window, fixture_ids[:1], decisions[:1], ready[:1])
    injected = eligible_train_ids(window, fixture_ids, decisions, ready)
    np.testing.assert_array_equal(injected, original)
    np.testing.assert_array_equal(injected, [4_267_814_228])
    assert injected.dtype == np.dtype("int64")


def test_train_history_cutoff_stays_fixed_when_extending_future_evaluation():
    start = utc(2024, 8)
    kwargs = {"history_start": utc(2019, 8), "history_months": 24, "cadence_months": 1}
    before = retrain_schedule(start, utc(2024, 10), **kwargs)
    after = retrain_schedule(start, utc(2024, 12), **kwargs)
    assert before == after[:2]
    assert before[0].train_start == utc(2022, 8)


def test_missing_label_evidence_and_bad_ids_do_not_fall_back():
    window, = retrain_schedule(utc(2024, 9), utc(2024, 10), history_start=utc(2019, 8),
                               cadence_months=None)
    with pytest.raises(ValueError, match="timezone-aware"):
        eligible_train_ids(window, [3], [utc(2024, 8)], [None])
    with pytest.raises(ValueError, match="cannot precede"):
        eligible_train_ids(window, [3], [utc(2024, 8)], [utc(2024, 7)])
    with pytest.raises(ValueError, match="positive Int64"):
        eligible_train_ids(window, [np.uint64(2**63)], [utc(2024, 8)], [utc(2024, 8, 2)])
    with pytest.raises(ValueError, match="equal length"):
        eligible_train_ids(window, [3, 4], [utc(2024, 8)], [utc(2024, 8, 2)])


def test_preregistration_enforces_small_independent_screens():
    plan = read_json(Path(__file__).resolve().parents[1] / "v4/plans/m3_window_odds_specs.json")
    assert plan["status"] == "PREREGISTRATION_ONLY"
    entry = plan["entry_requirements"]
    assert entry["M3.05"]["question_ids"] == ["Q006", "Q007", "Q008"]
    assert entry["M3.06"] == {
        "question_ids": ["Q017"],
        "requires": ["OD01", "frozen_common_legal_real_t20_validation_set"],
    }
    assert entry["if_missing"] == "HOLD"
    assert plan["representatives"]["history_months"] == [12, 24, 36, 48, 60, None]
    assert plan["representatives"]["half_life_days"] == [90, 180, 365, 730, None]
    assert plan["representatives"]["cadence_months"] == [1, 2, 3, None]
    rules = plan["constraints"]
    assert rules["id_dtype"] == "int64" and rules["timezone"] == "UTC"
    assert rules["cartesian_product_allowed"] is False
    assert rules["max_finalists"] == rules["finalist_seed_count"] == 2
    assert rules["dev_seasons"] == ["2022-23", "2023-24", "2024-25", "2025-26"]
    assert rules["stress"] == {
        "season": "2026-27", "tuning_allowed": False, "selection_allowed": False,
        "promotion_allowed": False,
    }
    assert rules["raw_closing_use"] == "diagnostic_only"
    assert len({group["group_id"] for group in plan["groups"]}) == len(plan["groups"]) == 6
    seen = set()
    markets = set()
    for group in plan["groups"]:
        ids = [arm["arm_id"] for arm in group["arms"]]
        assert 4 <= len(ids) <= 6 and ids[0] == "B1"
        assert len(set(ids)) == len(ids) and not (seen & set(ids[1:]))
        seen.update(ids[1:])
        if group["stage"] == "M3.06":
            markets.add(group["market"])
            assert group["gates"]["evaluation_quote_route"] == "legal_real_t20_only"
            assert group["gates"]["evaluation_settlement_line"] == "same_frozen_t20_quote"
            assert group["gates"]["closing_fallback_allowed"] is False
            assert group["gates"]["same_evaluation_candidate_keys"] is True
            assert group["gates"]["same_paired_training_candidate_keys"] is True
            assert group["gates"]["global_quote_age_cutoff"] is None
            assert group["min_admitted_season"] == ("2022-23" if group["market"] == "card" else None)
            assert any(a.get("training_quote_route") == "legal_real_t20" for a in group["arms"])
            proxy_arms = [a for a in group["arms"] if "closing" in a.get("training_quote_route", "")]
            assert proxy_arms and all(a["training_quote_route"] == "closing_proxy_training_only"
                                      for a in proxy_arms)
            assert [a.get("incumbent_reference_sigma") for a in proxy_arms
                    if a.get("perturbation") == "incumbent_j1"] == [0.008]
    assert markets == {"goal", "corner", "card"}
