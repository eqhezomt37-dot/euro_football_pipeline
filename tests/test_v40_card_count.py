"""V4.0 牌数共同计数分布与严格因果动态状态属性/不变量单元测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.research

ROOT = Path(__file__).resolve().parents[1]
V40_DIR = ROOT / "research" / "experiments" / "EXP-V40-CARD-COUNT"
if str(V40_DIR) not in sys.path:
    sys.path.insert(0, str(V40_DIR))

import run_v40_card_count_mvp as v40


def test_joint_and_marginal_consistency_and_mean_additivity() -> None:
    """二维主客联合分布的边际必须与闭式向量化边际逐位等价，且 E[H]+E[A]==E[T]。"""
    for phi in (None, 8.0, 20.0):
        mu_t, p_h = 4.35, 0.46
        joint = v40.joint_ha_pmf(mu_t, p_h, phi)
        assert np.isclose(joint.sum(), 1.0, atol=1e-12)

        p_t_v, p_h_v, p_a_v = v40.marginal_home_away_pmf_vec(
            np.array([mu_t]), np.array([p_h]), phi
        )
        # 联合矩阵按行/列求和得主客边际，按反对角线求和得总量边际
        marg_h = joint.sum(axis=1)
        marg_a = joint.sum(axis=0)
        marg_t = np.array([sum(joint[h, t - h] for h in range(t + 1)) for t in range(v40.T_MAX + 1)])

        np.testing.assert_allclose(p_t_v[0], marg_t, atol=1e-10)
        np.testing.assert_allclose(p_h_v[0], marg_h, atol=1e-6)
        np.testing.assert_allclose(p_a_v[0], marg_a, atol=1e-6)

        ks = np.arange(v40.T_MAX + 1, dtype=float)
        assert np.isclose(np.dot(ks, marg_h) + np.dot(ks, marg_a), np.dot(ks, marg_t), atol=1e-10)


def test_five_state_normalization_monotonicity_and_duality() -> None:
    """五状态概率必须严格归一、跨盘口单调，且大小双侧精确镜像对偶。"""
    pmf = v40.negbin_pmf_vec(np.array([4.2, 4.2, 4.2, 4.2, 4.2]), phi=12.0)
    lines = np.array([3.5, 3.75, 4.0, 4.25, 4.5])
    st_o = v40.asian_ou_five_state_probs(pmf, lines, side="over")
    st_u = v40.asian_ou_five_state_probs(pmf, lines, side="under")

    # 1) 五状态严格归一
    total_o = st_o["p_win"] + st_o["p_half_win"] + st_o["p_push"] + st_o["p_half_loss"] + st_o["p_loss"]
    total_u = st_u["p_win"] + st_u["p_half_win"] + st_u["p_push"] + st_u["p_half_loss"] + st_u["p_loss"]
    np.testing.assert_allclose(total_o, 1.0, atol=1e-12)
    np.testing.assert_allclose(total_u, 1.0, atol=1e-12)

    # 2) 跨盘口线单调性：线越高，大方向全赢概率严格不增、盈利概率不增
    assert np.all(np.diff(st_o["p_win"]) <= 1e-12)
    assert np.all(np.diff(st_o["p_win"] + 0.5 * st_o["p_half_win"]) <= 1e-12)

    # 3) 大小对偶严格镜像对称
    np.testing.assert_allclose(st_o["p_win"], st_u["p_loss"], atol=1e-12)
    np.testing.assert_allclose(st_o["p_half_win"], st_u["p_half_loss"], atol=1e-12)
    np.testing.assert_allclose(st_o["p_push"], st_u["p_push"], atol=1e-12)
    np.testing.assert_allclose(st_o["p_half_loss"], st_u["p_half_win"], atol=1e-12)
    np.testing.assert_allclose(st_o["p_loss"], st_u["p_win"], atol=1e-12)

    # 4) .25 线大方向边界必为半输（无半赢/走盘），.75 线大方向边界必为半赢（无半输/走盘）
    assert st_o["p_half_win"][1] > 0.05 and st_o["p_half_loss"][1] == 0.0 and st_o["p_push"][1] == 0.0
    assert st_o["p_half_loss"][3] > 0.05 and st_o["p_half_win"][3] == 0.0 and st_o["p_push"][3] == 0.0
    assert st_o["p_push"][2] > 0.05 and st_o["p_half_win"][2] == 0.0 and st_o["p_half_loss"][2] == 0.0


def test_causal_league_drift_zero_future_and_unsettled_leakage() -> None:
    """动态联赛偏置状态严禁泄漏未来场次及同日未成熟（ready_at >= kickoff-20m）场次。"""
    times = [
        "2026-09-01T14:00:00Z",
        "2026-09-08T14:00:00Z",
        "2026-09-15T14:00:00Z",  # 目标场 A（开球 14:00，决策 13:40）
        "2026-09-15T12:30:00Z",  # 同日早场 B，但成熟时刻 15:00 > 13:40，不得被 A 看到！
        "2026-09-22T14:00:00Z",  # 未来场 C
    ]
    df1 = pd.DataFrame(
        {
            "match_id": [1, 2, 3, 4, 5],
            "league": ["英超"] * 5,
            "kickoff_utc": times,
            "ready_at": [pd.Timestamp(t) + pd.Timedelta(minutes=150) for t in times],
            "total_cards": [4.0, 5.0, 4.0, 4.0, 4.0],
            "mu_t_mkt": [4.0] * 5,
        }
    )
    df2 = df1.copy()
    # 极端篡改：把同日未成熟场 4 和未来场 5 的实际牌数改成 20 张
    df2.loc[df2["match_id"].isin([4, 5]), "total_cards"] = 20.0

    d1, g1 = v40.compute_causal_league_log_drift(df1, "mu_t_mkt")
    d2, g2 = v40.compute_causal_league_log_drift(df2, "mu_t_mkt")

    # 场 1、2、3（决策时刻均早于场 4 的 ready_at=15:00）必须逐位零变化！
    for mid in (1, 2, 3):
        i = df1.index[df1["match_id"] == mid][0]
        assert d1[i] == pytest.approx(d2[i], abs=1e-15)
        assert g1[i] == pytest.approx(g2[i], abs=1e-15)

    # 场 5（未来场，晚于场 4 成熟时间）应当吸收场 4 的高牌结果，状态严格上调
    i5 = df1.index[df1["match_id"] == 5][0]
    assert d2[i5] > d1[i5] + 0.02
