"""EXP-JC-V33-BIG5 离线不变量单测：防泄漏、去单平、单腿 >= 1.25、总赔 >= 1.80。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import run_jc_v33_big5 as mod


def test_feature_lists_have_zero_live_or_label_leakage() -> None:
    """所有特征不得包含临场首发或赛果标签列。"""
    all_cols = set(mod.BASE_EARLY_COLS + mod.GL_EXTRA_COLS + mod.AB_WW_COLS + mod.AB_JC_COLS + mod.ST_COLS)
    for col in all_cols:
        assert not col.startswith(("live_xi", "outcome", "y_", "shift_")), col
        assert col not in {"tm_injury_loss_dir", "tm_fresh_injury_loss_dir", "tm_susp_loss_dir"}


def test_no_single_draw_and_leg_floor_125() -> None:
    """主任候选腿必须彻底剔除单平（had_d/hhad_d），并严格拦截 < 1.25 的低赔腿。"""
    p7 = np.array([0.05, 0.08, 0.15, 0.25, 0.22, 0.15, 0.10], dtype=float)
    frame = pd.DataFrame([
        {
            "match_id": 1001, "main_fixture_id": 2001, "season": "25/26", "decision_date": "2026-01-10",
            "goal_line": -1.0, "home_goals": 1.0, "away_goals": 0.0,
            "cutoff_had_h": 1.24, "cutoff_had_d": 4.20, "cutoff_had_a": 7.50,
            "cutoff_hhad_h": 1.90, "cutoff_hhad_d": 3.40, "cutoff_hhad_a": 2.95,
            "p7": p7, "lh": 1.8, "la": 0.9,
        },
        {
            "match_id": 1002, "main_fixture_id": 2002, "season": "25/26", "decision_date": "2026-01-10",
            "goal_line": 1.0, "home_goals": 0.0, "away_goals": 1.0,
            "cutoff_had_h": 4.10, "cutoff_had_d": 3.50, "cutoff_had_a": 1.65,
            "cutoff_hhad_h": 1.88, "cutoff_hhad_d": 3.30, "cutoff_hhad_a": 3.10,
            "p7": p7[::-1], "lh": 0.9, "la": 1.6,
        },
    ])
    legs = mod.build_legs_no_single_draw(frame, "p7", "lh", "la")
    assert set(legs["option"]).isdisjoint({"had_d", "hhad_d"})
    assert (legs["odds"] >= 1.25).all()
    # 1.24 的主胜必须被过滤掉
    assert not ((legs["match_id"] == 1001) & (legs["option"] == "had_h")).any()
    # 两场均有 |H|=1 且双平合法，应生成两条双平腿并正确结算命中（gd=+1 对应 H=-1，gd=-1 对应 H=+1）
    dd = legs[legs["option"] == "double_draw"]
    assert len(dd) == 2
    assert dd["hit"].all()

    # 配对后所有 2 串 1 必须满足总赔 >= 1.80 且不同场次
    books = mod.tk.pair_days(legs)
    pairs = books["2026-01-10"]
    assert (pairs["odds"] >= 1.80).all()
    assert (pairs["i"] != pairs["j"]).all()


def test_structured_linear_recovers_shifted_signal() -> None:
    """结构化 7 档线性残差应在合成偏移信号上稳定降低 LogLoss 且概率归一化。"""
    rng = np.random.default_rng(7)
    n = 600
    prior = np.tile(np.array([0.06, 0.09, 0.16, 0.25, 0.21, 0.13, 0.10]), (n, 1))
    logp = np.log(prior)
    X = rng.normal(size=(n, 5))
    true_logits = logp + (0.6 * X[:, 0])[:, None] * mod.DIR_VEC + (0.4 * X[:, 1])[:, None] * mod.DRAW_VEC
    true_p = mod.softmax(true_logits, axis=1)
    y = np.array([rng.choice(7, p=row) for row in true_p])
    sw = np.ones(n, dtype=float)

    pred = mod.fit_structured_linear(logp[:450], X[:450], y[:450], sw[:450], logp[450:], X[450:], l2=0.05)
    assert pred.shape == (150, 7)
    assert np.allclose(pred.sum(axis=1), 1.0, atol=1e-6)
    ll_prior = -np.mean(np.log(prior[450:][np.arange(150), y[450:]]))
    ll_model = -np.mean(np.log(pred[np.arange(150), y[450:]]))
    assert ll_model < ll_prior
