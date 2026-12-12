"""EXP-JC-V33-BIG5 底座升级与 ww 双平探索单元测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import run_jc_v33_ww_explore as mod


def test_ah_gl_solver_recovers_lambdas() -> None:
    """给定已知 (lh, la) 生成精确亚盘与大小球水位，反解误差应 < 0.02。"""
    lh_true, la_true = 1.95, 1.05
    lt_true = lh_true + la_true
    gl_line = np.array([2.5, 3.0, 2.75])
    ah_line = np.array([-0.75, -1.0, -0.5])

    p_over = mod._gl_over_expectation(np.full(3, lt_true), gl_line)
    p_ah = mod._ah_home_expectation(np.full(3, lh_true), np.full(3, la_true), ah_line)

    # 加 3% 抽水转成 HK 水位
    hk_gl = (0.97 / p_over) - 1.0
    opp_hk_gl = (0.97 / (1.0 - p_over)) - 1.0
    hk_ah = (0.97 / p_ah) - 1.0
    opp_hk_ah = (0.97 / (1.0 - p_ah)) - 1.0

    df = pd.DataFrame({
        "line": ah_line,
        "hk_odds": hk_ah,
        "opp_hk_odds": opp_hk_ah,
        "gl_line": gl_line,
        "gl_hk_odds": hk_gl,
        "gl_opp_hk_odds": opp_hk_gl,
        "prior_lh": np.full(3, 1.5),
        "prior_la": np.full(3, 1.2),
    })
    lh_est, la_est = mod.solve_ah_gl_lambdas(df)
    assert np.allclose(lh_est, lh_true, atol=0.02), lh_est
    assert np.allclose(la_est, la_true, atol=0.02), la_est


def test_double_draw_odds_bounds() -> None:
    """外庄双平合买赔率必须满足保守档 <= 标准档且小于单项平赔。"""
    df = pd.DataFrame({
        "line": [-1.0, 0.25],
        "b365_1900_h": [1.63, 2.70],
        "b365_1900_d": [4.30, 3.20],
        "b365_1900_a": [4.50, 2.60],
        "pin_1900_h": [1.66, 2.75],
        "pin_1900_d": [4.35, 3.25],
        "pin_1900_a": [4.60, 2.65],
    })
    res = mod.estimate_ww_double_draw_odds(df, np.array([2.10, 1.25]), np.array([1.20, 1.20]))
    assert (res["o_dd_cons"] < res["o_dd_std"]).all()
    assert (res["o_dd_std"] < res["o_draw_best"]).all()
    assert list(res["dd_h_sign"]) == [-1, 1]


def test_lambdas_to_7probs_valid_distribution() -> None:
    """7 档概率和必须严格为 1 且无 NaN。"""
    p7 = mod.lambdas_to_7probs(np.array([1.8, 0.9]), np.array([1.1, 1.6]), rho=-0.05)
    assert p7.shape == (2, 7)
    assert np.all(np.isfinite(p7))
    assert np.allclose(p7.sum(axis=1), 1.0, atol=1e-9)
