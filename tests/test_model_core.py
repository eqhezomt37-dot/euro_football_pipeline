"""模型通用内核单测：验证反对称性、时间权重、后处理与评估统计。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from model.core.antisym import add_dual_arr, compute_time_weights, make_pair_diff, norm_wz, soft_tanh_clip
from model.core.evaluation import evaluate_scores, hit_stats
from model.core.pools import filter_pool, select_top_picks
from model.core.postprocess import apply_zpen
from model.core.feature_sets import get_feature_set, V2_LIVE_ONLY_CORE, V2_5_EARLY_CLEAN_CORE
from model.configs import get_spec, verify_alias_roundtrip
from model.pipelines.train import _training_rows
from model.registry import LEGACY_MODEL_ALIASES, MODEL_RECIPES


def test_pairwise_antisymmetry_invariant():
    df = pd.DataFrame({
        "pair_id": ["p1", "p1", "p2", "p2", "p3"],
        "f1": [1.2, -0.4, 0.5, 0.9, 2.0],
        "f2": [-3.0, 1.0, 2.2, -2.2, 0.3],
    })
    X = make_pair_diff(df, ["f1", "f2"])
    # 对阵双方的特征差严格反号；孤立行保留原特征。
    np.testing.assert_allclose(X[0] + X[1], 0.0, atol=1e-12)
    np.testing.assert_allclose(X[2] + X[3], 0.0, atol=1e-12)
    np.testing.assert_allclose(X[4], [2.0, 0.3], atol=1e-12)

    dual = add_dual_arr(df, np.array([0.8, 0.2, -0.5, 0.1, 0.7]))
    assert dual[0] + dual[1] == pytest.approx(0.0, abs=1e-12)
    assert dual[2] + dual[3] == pytest.approx(0.0, abs=1e-12)
    assert dual[4] == pytest.approx(0.7, abs=1e-12)
    clipped = soft_tanh_clip(X)
    np.testing.assert_allclose(clipped[0] + clipped[1], 0.0, atol=1e-12)
    wz = norm_wz(dual[:4])
    assert wz[0] + wz[1] == pytest.approx(0.0, abs=1e-12)


def test_time_weights_mean_one_and_monotone():
    weights = compute_time_weights(np.array([0, 1, 2, 3]), ref_round=4.0, decay=0.85)
    assert float(np.mean(weights)) == pytest.approx(1.0, abs=1e-12)
    assert np.all(np.diff(weights) > 0)


def test_apply_zpen_penalizes_isolated_spike():
    df = pd.DataFrame({
        "match_id": ["m1", "m1", "m2", "m2"],
        "mcat": ["corner"] * 4,
        "kind": ["total"] * 4,
        "side_tag": ["over"] * 4,
        "is_half": [0, 1, 0, 1],
        "score_raw": [2.0, -1.0, -2.0, 1.0],
    })
    adjusted = apply_zpen(df, "score_raw", gamma=0.30)
    assert adjusted[0] < df["score_raw"].iloc[0]
    # 同场半场分数不高于全场时，不触发单向冲突惩罚。
    assert adjusted[1] == pytest.approx(df["score_raw"].iloc[1], abs=1e-12)


def test_apply_zpen_with_fixed_grp_sd_map():
    df = pd.DataFrame({
        "match_id": ["m1", "m1"], "mcat": ["corner", "corner"],
        "kind": ["total", "total"], "side_tag": ["over", "over"],
        "is_half": [0, 1], "score_raw": [1.8, -0.6],
    })
    grp_sd = {("corner", "total", 0): 1.0, ("corner", "total", 1): 0.75}
    adjusted = apply_zpen(df, "score_raw", gamma=0.30, grp_sd_map=grp_sd)
    # z_ft=1.8、z_h1=-0.8，固定分组标尺下只回撤全场高分。
    assert adjusted[0] == pytest.approx(1.8 - 0.30 * (1.8 - (-0.8)), abs=1e-12)
    assert adjusted[1] == pytest.approx(-0.6, abs=1e-12)


def test_pools_and_evaluation_smoke():
    df = pd.DataFrame({
        "match_id": ["m1", "m1", "m2", "m3"],
        "rel_round": [3, 3, 3, 3],
        "mcat": ["corner", "card", "goal", "corner"],
        "kind": ["total", "hcap", "total", "hcap"],
        "is_star": [0, 0, 0, 1],
        "y_unb": [1, 0, 1, 1], "y_win": [1, 0, 0, 1], "y_push": [0, 0, 1, 0],
        "unit": [1.0, -1.0, 0.0, 1.0], "score": [2.0, 3.0, 1.5, 2.5],
    })
    pool_b = filter_pool(df, "PoolB_real_excl_card_hcap")
    assert set(pool_b["match_id"]) == {"m1", "m2"}
    picks = select_top_picks(df, top_k=2, pool_name="PoolB_real_excl_card_hcap")
    assert list(picks["match_id"]) == ["m1", "m2"]
    n, unbeaten, win_decision, win = hit_stats(pool_b)
    assert n == 2
    assert unbeaten == pytest.approx(100.0)
    assert win_decision == pytest.approx(100.0)
    assert win == pytest.approx(50.0)
    evaluation = evaluate_scores(pool_b, score_col="score", ks=(1, 2))
    assert evaluation["by_k"]["R@2"]["n"] == 2


def test_daily_predict_sales_day_window():
    """V2 日报销售日窗口边界保持稳定。"""
    from datetime import date

    from model.pipelines.predict_daily import sales_day_window

    start_bj, end_bj = sales_day_window(date(2026, 11, 23))
    assert start_bj.strftime("%Y-%m-%d %H:%M %z") == "2026-11-23 12:00 +0800"
    assert end_bj.strftime("%Y-%m-%d %H:%M %z") == "2026-11-24 12:00 +0800"


def test_v30_feature_sets_and_recipe_aliases():
    early, _ = get_feature_set("V3_0_EARLY_CLEAN")
    live, _ = get_feature_set("V3_0_LIVE_CLEAN")
    absent = {"tm_injury_loss_dir", "tm_fresh_injury_dir", "tm_susp_loss_dir"}
    assert len(V2_5_EARLY_CLEAN_CORE) - len(early) == 3
    assert len(early) == 45 and absent.isdisjoint(early)
    assert len(live) == 56 and live[:45] == early and live[45:] == V2_LIVE_ONLY_CORE

    for short, canonical in (
        ("v30_early_clean", "big5.closing_proxy_early.multi.v30_clean-v3.0.0"),
        ("v30_live_clean", "big5.closing_proxy_live.multi.v30_clean-v3.0.0"),
    ):
        spec = get_spec(short)
        assert LEGACY_MODEL_ALIASES[short] == canonical == spec.canonical_id
        assert get_spec(canonical).recipe_hash == spec.recipe_hash
        assert MODEL_RECIPES[canonical].status == "trainable"
    assert verify_alias_roundtrip()


def test_all_20_training_pool_excludes_non_twenty_rows():
    frame = pd.DataFrame({
        "match_id": [1, 1, 2, 3, 3],
        "pool_tag": ["Real_Asian", "Derived_Star", "BTTS_Pool", "Real_Asian", "Derived_Star"],
        "mcat": ["goal", "goal", "goal", "corner", "card"],
        "kind": ["total", "team_total", "btts", "hcap", "team_total"],
        "is_star": [0, 1, 0, 1, 1], "is_half": [0, 0, 0, 1, 0],
    })
    selected = _training_rows(frame, "all_20")
    assert len(selected) == 4
    assert set(selected["kind"]) == {"total", "hcap", "team_total"}
    assert "BTTS_Pool" not in set(selected["pool_tag"])


def test_v3_online_market_specs_have_all_derived_pairs():
    from model.features.v2_prematch import _v3_market_specs

    def q(line, home=1.91, away=1.91):
        return {"closing": {"line": line, "home": home, "away": away,
                             "over": home, "under": away}}

    odds = {
        "goal_line": q(2.5), "asian_handicap": q(-0.25),
        "goal_line_half": q(1.0), "asian_handicap_half": q(-0.25),
        "corner_asian": q(-1.0), "corner_line": q(9.5), "corner_line_half": q(4.5),
        "card_asian": q(-0.5), "card_line": q(4.5),
    }
    specs = _v3_market_specs(odds)
    assert len(specs) == 11
    assert sum(row[10] == "Derived_Star" for row in specs) == 10
    assert any(row[2] == "corner_asian_half" and row[3] == "半场主让角*" for row in specs)
    assert all(np.isfinite(row[5:9]).all() for row in specs)
    assert {row[2] for row in specs if row[10] == "Derived_Star"} == {
        "home_goal_ft", "away_goal_ft", "home_goal_h1", "away_goal_h1",
        "home_corner_ft", "away_corner_ft", "home_corner_h1", "away_corner_h1",
        "home_card_ft", "away_card_ft",
    }
