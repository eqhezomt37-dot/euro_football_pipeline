"""P1-B 执行护栏与完赛成熟时间门禁回归测试。"""
import numpy as np
import pandas as pd
import pytest

from model.core.antisym import add_dual_arr, make_pair_diff
from model.core.pools import apply_execution_policy


def test_alt_line_never_keeps_main_settlement_labels():
    frame = pd.DataFrame({
        "line": [2.5, 2.5], "hk_odds": [.9, .9], "alt_line": [3.5, 3.5], "alt_hk": [.8, .8],
        "unit": [1., 1.], "alt_unit": [np.nan, -1.],
    })
    result = apply_execution_policy(frame, min_hk=None, mode="real_alt_quote")
    assert pd.isna(result.loc[0, "unit"])
    assert result.loc[1, "unit"] == -1.

    missing_alt = frame.drop(columns="alt_unit")
    result = apply_execution_policy(missing_alt, min_hk=None, mode="real_alt_quote")
    assert result["unit"].isna().all()

    shifted = pd.DataFrame({"line": [2.5], "hk_odds": [.9], "shift_line": [3.5],
                            "shift_hk": [.8], "unit": [1.]})
    assert pd.isna(apply_execution_policy(shifted, min_hk=None, mode="theoretical_shift").loc[0, "unit"])


def test_strict_quote_meta_rejects_missing_columns():
    frame = pd.DataFrame({"line": [.5], "hk_odds": [.9], "quote_source": ["book"], "is_star": [0]})
    with pytest.raises(ValueError, match="严格报价模式缺少必填元信息列"):
        apply_execution_policy(frame, min_hk=None, require_quote_meta=True)


@pytest.mark.parametrize("order", ([0, 1, 2, 3], [0, 2, 1, 3]))
def test_repeated_pair_id_more_than_twice_fails_closed(order):
    frame = pd.DataFrame({"pair_id": ["p"] * 4, "x": [1., 2., 3., 4.]}).iloc[list(order)]
    for fn, args in ((make_pair_diff, (frame, ["x"])), (add_dual_arr, (frame, np.arange(4.)))):
        with pytest.raises(ValueError, match="pair_id.*p.*4"):
            fn(*args)


def test_legal_pairs_are_order_independent_in_both_paths():
    frame = pd.DataFrame({"pair_id": ["a", "a", "b", "b", "solo"], "x": [1., 3., 8., 2., 4.]})
    values = np.array([1., 5., 7., 3., 11.])
    expected_diff = make_pair_diff(frame, ["x"])
    expected_dual = add_dual_arr(frame, values)
    order = [3, 0, 4, 2, 1]
    shuffled = frame.iloc[order]
    np.testing.assert_array_equal(make_pair_diff(shuffled, ["x"]), expected_diff[order])
    np.testing.assert_array_equal(add_dual_arr(shuffled, values[order]), expected_dual[order])


def test_serving_requires_train_maturity_and_decision_time(monkeypatch):
    from model.core import serving

    predictor = serving.V2ResidentPredictor()
    predictor._pkg = {"meta": {"train_max_kickoff_utc": "2026-11-01T18:00:00Z"}, "bundle": {}}
    monkeypatch.setattr(serving, "predict_v2_bundle", lambda bundle, frame, return_bundle=False: np.zeros(len(frame)))
    with pytest.raises(ValueError, match="150 分钟"):
        predictor.predict_batch(pd.DataFrame({"kickoff_utc": ["2026-11-01T19:00:00Z"]}))
    with pytest.raises(ValueError, match="决策时间"):
        predictor.predict_batch(pd.DataFrame({
            "kickoff_utc": ["2026-11-02T00:00:00Z"], "decision_as_of_utc": ["2026-11-01T19:00:00Z"]
        }))
    scores, _ = predictor.predict_batch(pd.DataFrame({
        "kickoff_utc": ["2026-11-01T22:00:00Z"], "decision_as_of_utc": ["2026-11-01T20:30:00Z"]
    }))
    np.testing.assert_array_equal(scores, [0.])


def test_ref_scale_head_excludes_cross_round_unmatured_makeup(monkeypatch):
    from model.core import v2_engine as engine

    rows = []
    for round_no in range(1, 6):
        for pair_no in range(3):
            kickoff_day = round_no
            if round_no == 4 and pair_no == 2:
                kickoff_day = 6  # rel_round 较早但实际在 tail 开球后才完赛
            for side in range(2):
                rows.append({
                    "pair_id": f"r{round_no}p{pair_no}", "rel_round": round_no,
                    "kickoff_utc": pd.Timestamp(f"2026-01-{kickoff_day:02d}T18:00:00Z"),
                    "mcat": "goal", "kind": "total", "is_half": 0, "is_star": 0,
                    "y_win": side, "y_unb": side, "y_push": 0, "unit": 1. if side else -1.,
                    "f1": float(pair_no + side),
                })
    frame = pd.DataFrame(rows)
    original = engine.fit_v2_bundle
    observed_heads = []

    def capture_cal_head(tr_df, *args, **kwargs):
        if kwargs.get("fit_ref_scales") is False:
            observed_heads.append(tr_df.copy())
        return original(tr_df, *args, **kwargs)

    monkeypatch.setattr(engine, "fit_v2_bundle", capture_cal_head)
    engine.fit_v2_bundle(
        frame, ["f1"], views=("L3c",), family_weights={"lin_reg": 1.},
        fit_ref_scales=True, resource_mode="low", matrix_cache=False,
    )
    assert observed_heads
    assert not observed_heads[0]["kickoff_utc"].eq(pd.Timestamp("2026-01-06T18:00:00Z")).any()
