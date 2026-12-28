"""冻结名单的零训练概率诊断，不生成任何业务输出。"""
import numpy as np
import pandas as pd
import pytest

from scripts.v4_cards_fixed_calibration import half_correction, fixed_roster, score_rows


def test_half_log_odds_and_unsupported_zero():
    q = np.array([[.8, 0., 0., 0., .2]])
    p = np.array([[.2, 0., 0., 0., .8]])
    before = p.copy()
    legal = q > 0
    np.testing.assert_allclose(half_correction(p, q, legal), [[.5, 0., 0., 0., .5]])
    np.testing.assert_allclose(half_correction(p, p, legal), p)
    np.testing.assert_array_equal(before, p)
    for bad in (np.array([[.2, .01, 0., 0., .79]]), np.array([[np.nan, 0., 0., 0., .8]]),
                np.array([[1., 0., 0., 0., 0.]])):
        with pytest.raises(ValueError):
            half_correction(bad, q, legal)


def test_frozen_membership_and_exact_proper_scores():
    n = 4
    x = pd.DataFrame({"window_id": ["2023-24_2023-09"] * n, "match_id": np.array([2**31+2, 2**31+1]*2,
                      dtype=np.int64), "market_key": ["a"] * n, "side_tag": ["home"]*n,
                      "price_origin": ["observed"]*2 + ["model_derived"]*2, "line": [1.5]*n,
                      "CardSmooth": [.5]*n, "pure_unit": [-1.]*n, "sales_day": ["2023-09-09"]*n})
    p = np.tile([.2, 0., 0., 0., .8], (n, 1))
    q = p[:, ::-1].copy()
    calc = score_rows(x, p, q, p > 0)
    np.testing.assert_allclose(calc.brier_base, 1.28)
    np.testing.assert_allclose(calc.brier_half, .5)
    np.testing.assert_allclose(calc.nll_half, np.log(2))
    assert calc.old_roster.tolist() == [False, True]*2
    np.testing.assert_array_equal(fixed_roster(x.assign(pure_unit=1)), calc.old_roster)
    with pytest.raises(ValueError, match="settled label"):
        score_rows(x.assign(pure_unit=.5), p, q, p > 0)
