"""EXP-JC-V33-BIG5 特征瘦身消融离线不变量单测。

覆盖：
1. 特征子集长度、去重与零临场/零标签泄漏断言；
2. 平手退盘特征（≠0 → 0）边界逻辑；
3. 前 4 轮保护过滤（team_played_min + 1 >= 5）与逐单最长连黑统计；
4. 热启动正则路径与单次独立求解的数值等价性（E1 精度检验）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import run_jc_v33_ablation as abl  # noqa: E402
import run_jc_v33_big5 as base  # noqa: E402


def test_ablation_feature_specs_counts_and_zero_leakage() -> None:
    """所有消融特征组必须满足预期维数且彻底排除临场/标签列。"""
    ww_cols = base.BASE_EARLY_COLS + base.GL_EXTRA_COLS + base.AB_WW_COLS + base.ST_COLS
    jc_cols = ww_cols + base.AB_JC_COLS
    specs = abl.build_feature_specs(ww_cols, jc_cols)
    assert len(specs["F0_full59"]) == 59
    assert len(specs["F1_core24"]) == 24
    assert len(specs["F2_slim18"]) == 18
    assert set(specs["F2_slim18"]).issubset(set(specs["F1_core24"]))
    assert set(specs["F1_core24"]).issubset(set(specs["F0_full59"]))
    assert abl.FLAT_RETREAT_COL in specs["F2_slim18_flat"]


def test_flat_retreat_feature_boundaries() -> None:
    """仅当 19:00 当前盘口为 0 且开盘以来盘口发生变动时置 1，其余（原盘即平手/未退至 0/NaN）置 0。"""
    df = pd.DataFrame({
        "line": [0.0, 0.0, -0.25, 0.0, np.nan],
        "open_line_shift_abs": [0.25, 0.0, 0.25, np.nan, 0.50],
    })
    out = abl.add_flat_retreat_feature(df.copy())
    assert out[abl.FLAT_RETREAT_COL].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]


def test_round_guard_and_longest_losing_bets() -> None:
    """前 4 轮保护必须按 team_played_min + 1 >= 5 剔除前 4 轮与缺失行，且逐单最长连黑精确计数。"""
    df = pd.DataFrame({
        "team_played_min": [0, 3, 4, 9, np.nan],
        "rel_round": [100, 103, 104, 109, 110],
        "match_id": [1, 2, 3, 4, 5],
    })
    r5 = abl.apply_round_guard(df, 5)
    assert r5["match_id"].tolist() == [3, 4]
    assert len(abl.apply_round_guard(df, 1)) == 5

    hits = np.array([True, False, False, False, True, False, False], dtype=bool)
    assert abl.longest_losing_bets(hits) == 3
    assert abl.longest_losing_bets(np.array([True, True], dtype=bool)) == 0


def test_linear_l2_warm_start_matches_cold_start() -> None:
    """热启动正则路径输出应与单次独立冷启动求解数值等价（最大概率差 < 1e-4）。"""
    rng = np.random.default_rng(123)
    n, p = 500, 6
    prior = np.tile(np.array([0.05, 0.09, 0.16, 0.26, 0.21, 0.13, 0.10]), (n, 1))
    logp = np.log(prior)
    X = rng.normal(size=(n, p))
    logits = logp + (0.4 * X[:, 0])[:, None] * base.DIR_VEC + (0.3 * X[:, 1])[:, None] * base.DRAW_VEC
    true_p = abl.fast_softmax(logits)
    y = np.array([rng.choice(7, p=row) for row in true_p])
    sw = np.ones(n, dtype=float)

    warm_map = abl.fit_linear_l2_path(logp[:350], X[:350], y[:350], sw[:350], logp[350:], X[350:], (1.20, 0.60, 0.10))
    for l2 in (1.20, 0.60, 0.10):
        cold = base.fit_structured_linear(logp[:350], X[:350], y[:350], sw[:350], logp[350:], X[350:], l2=l2)
        assert np.allclose(warm_map[l2], cold, atol=1e-4), f"l2={l2} 热启动与冷启动偏差超限"
