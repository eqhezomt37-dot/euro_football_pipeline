"""EXP-JC-V33-TTG 核心数学与无泄漏单测。"""
from __future__ import annotations

import numpy as np
from run_jc_v33_ttg import dutching_pair_odds, poisson_ttg_probs, solve_lambda_from_gl


def test_poisson_ttg_sums_to_one() -> None:
    p = poisson_ttg_probs(2.75)
    assert p.shape == (8,)
    assert np.isclose(p.sum(), 1.0, atol=1e-9)
    assert np.all(p > 0.0)


def test_solve_lambda_monotonic() -> None:
    lam_low = solve_lambda_from_gl(2.25, 0.90, 0.90)
    lam_mid = solve_lambda_from_gl(2.75, 0.90, 0.90)
    lam_hi = solve_lambda_from_gl(3.25, 0.90, 0.90)
    assert 1.8 < lam_low < lam_mid < lam_hi < 3.8


def test_dutching_pair_odds_identity() -> None:
    o1, o2 = 3.50, 4.20
    o_eff = dutching_pair_odds(o1, o2)
    w1 = (1.0 / o1) / (1.0 / o1 + 1.0 / o2)
    w2 = 1.0 - w1
    assert np.isclose(w1 * o1, o_eff, atol=1e-9)
    assert np.isclose(w2 * o2, o_eff, atol=1e-9)
