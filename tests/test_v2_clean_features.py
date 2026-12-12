"""v2 干净主线特征集与水位标定常量回归测试。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.core.feature_sets import V2_LIVE_ONLY_CORE, get_feature_set
from model.features.water_lines import DEFAULT_WATER_KAPPAS


def test_clean_sets_exclude_cross_book_features_and_mark_source() -> None:
    """干净集统一去除跨庄差异，并在 core 与玩法分域保留书商标记。"""
    names = (
        "V2_1_EARLY_CLEAN",
        "V2_1_FULL_CLEAN",
        "V2_4_EARLY_CLEAN",
        "V2_4_FULL_CLEAN",
    )
    for name in names:
        core, domains = get_feature_set(name)
        assert "open_bm_spread" not in core
        assert "open_line_shift_abs" not in core
        assert "is_bookmaker_crown" in core
        for domain in ("goal", "corner", "card"):
            assert "open_bm_spread" not in domains[domain]
            assert "open_line_shift_abs" not in domains[domain]
            assert "is_bookmaker_crown" in domains[domain]


def test_clean_full_sets_add_only_live_features() -> None:
    """FULL 与 EARLY 的差集只包含赛前首发发布后可得的特征。"""
    for early_name, full_name in (
        ("V2_1_EARLY_CLEAN", "V2_1_FULL_CLEAN"),
        ("V2_4_EARLY_CLEAN", "V2_4_FULL_CLEAN"),
    ):
        early, _ = get_feature_set(early_name)
        full, _ = get_feature_set(full_name)
        assert set(full) - set(early) == set(V2_LIVE_ONLY_CORE)


def test_legacy_sets_remain_available() -> None:
    """旧版 v2.1 与 v2.4 特征集名称继续可读取。"""
    for name in ("V2_1_EARLY", "V2_1_FULL", "V2_4_EARLY", "V2_4_FULL"):
        core, domains = get_feature_set(name.lower())
        assert core
        assert set(domains) == {"goal", "corner", "card"}


def test_default_water_kappas_unchanged() -> None:
    """阶段 2 只更新标定说明，不得改动水位斜率常量。"""
    assert DEFAULT_WATER_KAPPAS == {
        "asian_handicap": 2.61,
        "goal_line": 2.12,
        "asian_handicap_half": 1.33,
        "goal_line_half": 1.68,
        "corner_asian": 7.47,
        "corner_line": 11.23,
        "corner_line_half": 5.33,
        "corner_asian_half": 3.50,
        "card_asian": 4.32,
        "card_line": 7.31,
    }


def test_pitch_territory_fields_are_read_from_current_layer() -> None:
    from model.features.build_big5_v2 import _pitch_territory

    assert _pitch_territory({"territory": {"field_tilt": 61.2, "box_entries": 14}}, {}) == (61.2, 14.0)


def test_v3_invalid_half_label_is_nan_without_changing_full_time() -> None:
    import numpy as np
    from model.features.build_big5_v2 import _clean_half_label

    half, full = _clean_half_label(3, 2), 2
    assert np.isnan(half) and full == 2
    assert _clean_half_label(1, 2) == 1.0
