"""E2 合约基率与冻结高分加权概率头的轻量不变量单测。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


def _load_e2_module():
    path = Path(__file__).resolve().parents[1] / "research/experiments/EXP-V34-E2-CONTRACT/run_e2_contract.py"
    spec = importlib.util.spec_from_file_location("run_e2_contract", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_market_non_boundary_t_direction_across_quarter_lines():
    """在等效线等于盘口线时，.25 线非边界大胜率应高于 0.5，.75 线应显著低于 0.5。"""
    mod = _load_e2_module()
    t_25 = mod.market_non_boundary_t(np.array([2.25, 4.25]), np.array([2.25, 4.25]))
    t_75 = mod.market_non_boundary_t(np.array([2.75, 4.75]), np.array([2.75, 4.75]))
    assert np.all(t_25 > 0.50)
    assert np.all(t_75 < 0.45)
    assert np.all(t_25 - t_75 > 0.10)


def test_frozen_weights_are_bounded_match_normalized_and_label_invariant():
    """冻结高分权重必须有界、按同场候选数去重，且与赛后标签完全无关。"""
    mod = _load_e2_module()
    df = pd.DataFrame({
        "match_id": [1, 1, 1, 2],
        "z": [0.2, 2.2, -2.5, 0.2],
        "unit": [1.0, -1.0, 1.0, -1.0],
    })
    w1 = mod.compute_frozen_weights(df)
    df_flip = df.assign(unit=-df["unit"])
    w2 = mod.compute_frozen_weights(df_flip)
    assert np.allclose(w1, w2)
    assert np.isclose(w1.mean(), 1.0)
    # 同一 z=0.2，单候选场 match_id=2 的权重应为三候选场 match_id=1 同 z 行的 3 倍
    assert np.isclose(w1[3] / w1[0], 3.0)
    # 同场内高分行的权重应明显高于低分行
    assert w1[2] > w1[1] > w1[0]


def test_offset_logistic_respects_fixed_offset_and_bounds():
    """零特征信号下，带固定 offset 的逻辑回归应忠实保留市场先验方向。"""
    mod = _load_e2_module()
    rng = np.random.default_rng(42)
    n = 400
    x = rng.normal(0.0, 1.0, size=(n, 3))
    off = np.where(np.arange(n) % 2 == 0, 0.8, -0.8)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-off))).astype(float)
    params = mod.fit_offset_logistic(x, y, offset_tr=off, l2=10.0)
    p_hi = mod.predict_offset_logistic(np.zeros((1, 3)), params, offset_va=np.array([0.8]))[0]
    p_lo = mod.predict_offset_logistic(np.zeros((1, 3)), params, offset_va=np.array([-0.8]))[0]
    assert 0.55 < p_hi < 0.85
    assert 0.15 < p_lo < 0.45


def test_dual_expansion_conserves_probability_and_ev_symmetry():
    """大/小双侧展开必须满足概率互补、境界值取反与非负合法状态约束。"""
    mod = _load_e2_module()
    row = pd.DataFrame({
        "match_id": [101],
        "market_key": ["home_card_ft"],
        "line": [1.75],
        "season": ["2024-25"],
        "mcat": ["card"],
        "sales_day": ["2024-10-01"],
        "sales_week": ["2024-W40"],
        "window_id": ["2024-10"],
        "unit": [-1.0],
        "r": [0.22],
        "t": [0.35],
        "c": [0.5],
        "z": [-2.0],
        "score": [-2.0],
        "score_raw_odd": [-2.0],
        "hk_odds": [0.95],
        "under_hk_odds": [0.85],
        "eff_line": [1.80],
        "price_origin": ["derived"],
        "A_现役": [0.35],
        "B_合约基率": [0.32],
        "C_高分加权": [0.36],
        "D_组合": [0.33],
    })
    both = mod.expand_two_sides(row)
    over = both.loc[both["side_tag"].eq("over")].iloc[0]
    under = both.loc[both["side_tag"].eq("under")].iloc[0]
    assert np.isclose(over["D_组合_t"] + under["D_组合_t"], 1.0)
    assert np.isclose(over["side_c"], 0.5) and np.isclose(under["side_c"], -0.5)
    assert np.isclose(over["D_组合_eunit"] + under["D_组合_eunit"], 0.0)
