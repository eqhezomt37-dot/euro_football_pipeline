"""P0 审计修复不变量单测：覆盖 m3_06 联赛ID/全键/缺值不继承，以及 m3_12 来源分类/同场切窗/双seed对齐。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from v4.legacy.m3_06_t20_runner import BIG5_LEAGUES, _T20_STATE, _apply_quote_snapshot, _is_quarter_line
from v4.legacy.m3_12_all20_pool_runner import (
    classify_pool_bucket,
    classify_quote_origin,
    merge_dual_seeds_strict,
    split_fit_cal_by_match,
)
from v4.data.features.unified_feature_builder import LEAGUE_ID_TO_CANONICAL


def test_m306_big5_league_ids_match_unified_builder() -> None:
    """五大联赛 ID 必须与 unified_feature_builder 唯一词典 100% 一致，防止仅英超匹配。"""
    expected = {int(k): v for k, v in LEAGUE_ID_TO_CANONICAL.items() if v in ("英超", "西甲", "德甲", "意甲", "法甲")}
    assert BIG5_LEAGUES == expected
    assert len(BIG5_LEAGUES) == 5


def test_m306_quarter_line_rejects_non_quarter() -> None:
    assert _is_quarter_line(2.25) is True
    assert _is_quarter_line(-0.5) is True
    assert _is_quarter_line(2.3) is False
    assert _is_quarter_line(float("nan")) is False


def test_m306_apply_quote_snapshot_does_not_inherit_closing_on_missing_aux() -> None:
    """strict_missing=True 时，缺失的辅助特征（1x2 / xm_*）必须置 NaN，绝不继承原终盘旧值。"""
    _T20_STATE.clear()
    _T20_STATE["kappa"] = np.array([2.5, 2.5], dtype=np.float64)
    col_idx = {
        "mkt_water_skew": 0, "water_edge_eff": 1,
        "xm_hcap_cor_dir": 2, "xm_cor_to_goal": 3, "xm_half_cor_ratio": 4,
        "imp_1x2_h_prob": 5, "imp_1x2_d_prob": 6, "imp_1x2_gap": 7,
    }
    x_mat = np.ones((2, 8), dtype=np.float64) * 9.9
    skew_arr = np.array([0.05, 0.02], dtype=np.float64)
    xm_arr = np.array([[1.0, np.nan, 0.5], [np.nan, np.nan, np.nan]], dtype=np.float64)
    p1x2_arr = np.array([[0.4, 0.3, 0.1], [np.nan, np.nan, np.nan]], dtype=np.float64)
    _apply_quote_snapshot(x_mat, np.array([0, 1]), skew_arr, xm_arr, p1x2_arr, col_idx, strict_missing=True)
    assert np.isnan(x_mat[0, 3])
    assert np.all(np.isnan(x_mat[1, 2:]))
    assert np.isclose(x_mat[0, 5], 0.4)


def test_m312_quote_origin_never_defaults_missing_to_observed() -> None:
    po = np.array(["observed", None, "", "model_derived", "observed"], dtype=object)
    star = np.array([0, 0, 0, 0, 1], dtype=np.int64)
    oc = classify_quote_origin(po, star)
    assert list(oc) == ["real_observed", "missing_origin", "missing_origin", "model_derived_sim", "model_derived_sim"]

    kind = np.array(["total", "total", "hcap", "team_total", "btts"], dtype=object)
    mcat = np.array(["goal", "goal", "corner", "corner", "goal"], dtype=object)
    is_half = np.array([0, 0, 1, 0, 0], dtype=np.int64)
    # 估算半场主让角（is_star=1）归入 Derived_Half_Corner_Hcap_1，不入 Real_Executable_9
    po2 = np.array(["observed", None, "model_derived", "model_derived", "observed"], dtype=object)
    star2 = np.array([0, 0, 1, 1, 0], dtype=np.int64)
    oc2 = classify_quote_origin(po2, star2)
    buckets = classify_pool_bucket(kind, mcat, is_half, oc2)
    assert list(buckets) == [
        "Real_Executable_9", "Missing_Origin", "Derived_Half_Corner_Hcap_1", "Derived_Star_10", "Real_BTTS_1"
    ]


def test_m312_split_fit_cal_by_match_zero_overlap() -> None:
    """同一 match_id 的所有盘口行绝不跨 fit 与 cal。"""
    n_matches = 60
    mids = np.repeat(np.arange(1000, 1000 + n_matches, dtype=np.int64), 4)
    kos = np.repeat(np.arange(n_matches, dtype=np.int64) * 3600, 4)
    train_idx = np.arange(len(mids), dtype=np.int64)
    fit_idx, cal_idx = split_fit_cal_by_match(train_idx, mids, kos, cal_frac=0.2, min_cal_matches=10)
    assert len(fit_idx) > 0 and len(cal_idx) > 0
    assert set(mids[fit_idx].tolist()).isdisjoint(set(mids[cal_idx].tolist()))
    assert int(kos[fit_idx].max()) < int(kos[cal_idx].min())


def test_m312_merge_dual_seeds_strict_rejects_mismatch() -> None:
    df = pd.DataFrame({
        "match_id": [1, 2, 1],
        "seed": [37, 37, 101],
        "p": [0.6, 0.5, 0.62],
    })
    with pytest.raises(ValueError, match="不对齐"):
        merge_dual_seeds_strict(df, (37, 101), ["match_id"], ["p"])
