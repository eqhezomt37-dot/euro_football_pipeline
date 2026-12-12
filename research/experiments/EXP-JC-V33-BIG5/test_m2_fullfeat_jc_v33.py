"""EXP-JC-V33-BIG5 M2 四联赛全特征脚本离线不变量单测。

验证：
1. 严禁读取或出现 closing 终盘特征；
2. 150 分钟完赛防泄漏门禁（未满 150 分钟的比赛不得流入后续球队因果统计）；
3. 暖启动极速求解器与基线 fit_structured_linear 数值等价（E1 容差 < 1e-4）；
4. 四联赛常量不含法乙。
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import run_jc_v33_big5 as base
import run_m2_fullfeat_jc_v33 as mod


def test_m2_leagues_and_zero_closing_leakage() -> None:
    """四联赛必须剔除法乙，且多庄特征提取逻辑绝不触碰 closing。"""
    assert set(mod.M2_LEAGUES) == {"英冠", "葡超", "荷甲", "德乙"}
    assert "法乙" not in mod.M2_LEAGUES
    src = inspect.getsource(mod.extract_opening_cross_book)
    assert "closing" not in src.replace("禁用 closing", "").replace("严禁读 closing", "")
    for col in mod.FULL_FEAT_COLS:
        assert "closing" not in col and not col.startswith(("live_xi", "outcome", "y_"))


def test_causal_150min_maturity_guard() -> None:
    """开球后未满 150 分钟的比赛绝不可进入下一场的因果积分与 xG 统计。"""
    spine = pd.DataFrame([
        {
            "fixture_id": 1, "league": "英冠", "season": "2024-25",
            "kickoff_utc": "2025-01-10T10:00:00+00:00",
            "home_id": 10, "away_id": 20, "home_goals": 3.0, "away_goals": 0.0,
            "pitch_id": "p1",
        },
        {
            "fixture_id": 2, "league": "英冠", "season": "2024-25",
            "kickoff_utc": "2025-01-10T15:00:00+00:00",
            "home_id": 10, "away_id": 30, "home_goals": 1.0, "away_goals": 1.0,
            "pitch_id": "p2",
        },
    ])
    pitch_stats = {"p1": {"home_xg": 2.5, "away_xg": 0.4}}

    # 场景 A：决策时点为 12:00 UTC（距第 1 场仅 120 分钟 < 150 分钟），第 1 场不可见
    dec_early = {2: pd.Timestamp("2025-01-10T12:00:00+00:00")}
    res_early = mod.compute_causal_team_features(spine, pitch_stats, dec_early)
    assert int(res_early.loc[0, "team_played_min"]) == 0
    assert np.isnan(res_early.loc[0, "xg_edge_all"])

    # 场景 B：决策时点为 12:30 UTC（距第 1 场刚好 150 分钟），第 1 场允许入账
    dec_ok = {2: pd.Timestamp("2025-01-10T12:30:00+00:00")}
    res_ok = mod.compute_causal_team_features(spine, pitch_stats, dec_ok)
    assert float(res_ok.loc[0, "pts_gap_dir"]) > 0.0


def test_fast_solver_matches_baseline_numerically() -> None:
    """极速暖启动求解器与 base.fit_structured_linear 必须数值等价。"""
    rng = np.random.default_rng(42)
    n, p = 320, 8
    prior = np.tile(np.array([0.06, 0.09, 0.16, 0.25, 0.21, 0.13, 0.10]), (n, 1))
    logp = np.log(prior)
    X = rng.normal(size=(n, p))
    y = rng.integers(0, 7, size=n)
    sw = np.linspace(0.5, 1.0, n)

    p_ref = base.fit_structured_linear(logp[:240], X[:240], y[:240], sw[:240], logp[240:], X[240:], l2=1.20)
    p_fast, _ = mod.fit_structured_linear_fast(logp[:240], X[:240], y[:240], sw[:240], logp[240:], X[240:], l2=1.20)
    assert np.allclose(p_fast, p_ref, atol=1e-4)
    assert np.allclose(p_fast.sum(axis=1), 1.0, atol=1e-6)
