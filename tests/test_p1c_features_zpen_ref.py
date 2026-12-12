import json

import numpy as np
import pandas as pd

from model.core.postprocess import apply_zpen
from model.features.v2_loaders import _extract_11v11_metrics
from model.features.context_align import _extract_referee_name


def test_zpen_keeps_home_and_away_team_totals_separate():
    frame = pd.DataFrame([
        {"match_id": 1, "mcat": "corner", "kind": "team_total", "market_key": mk,
         "side_tag": "O", "is_half": half, "score": score}
        for mk, half, score in (
            ("home_corner_total", 0, 1.0), ("home_corner_total", 1, 0.0),
            ("away_corner_total", 0, 100.0), ("away_corner_total", 1, -100.0),
        )
    ])
    before = apply_zpen(frame, "score", gamma=0.3)
    changed = frame.copy()
    changed.loc[changed.market_key.str.startswith("away_"), "score"] *= 100
    after = apply_zpen(changed, "score", gamma=0.3)
    np.testing.assert_allclose(before[:2], after[:2])


def test_team_total_projection_is_target_only_and_symmetric_for_both_paths():
    from model.features.build_big5_v2 import _project_team_total_features
    values = {
        "xg_h": 2.5, "xg_a": 0.5,
        "xg_r5_h": 2.0, "xg_r5_a": 0.4,
        "ev_h": 2.0, "ev_a": 0.4,
        "luck_h": 0.5, "luck_a": 0.1,
        "ppda_h": 8.0, "ppda_a": 14.0,
        "field_tilt_h": 0.7, "field_tilt_a": 0.3,
        "box_h": 9.0, "box_a": 3.0,
    }
    for market, target_xg in (("home_goal_total", 2.5), ("away_goal_total", 0.5)):
        over = _project_team_total_features(market, 1.0, values)
        under = _project_team_total_features(market, -1.0, values)
        assert over["xg_edge_all"] == target_xg
        assert under["xg_edge_all"] == -target_xg
        for key in over:
            assert over[key] == -under[key]
        # 离线和在线都调用同一投影函数，逐列结果必须一致。
        from model.features.v2_prematch import _project_team_total_features as online_projection
        assert online_projection(market, 1.0, values) == over


def test_team_total_projection_uses_available_target_when_opponent_is_missing():
    from model.features.build_big5_v2 import _project_team_total_features
    projected = _project_team_total_features(
        "home_goal_total", 1.0, {"xg_h": 2.5, "xg_a": np.nan}
    )
    assert projected["xg_edge_all"] == 2.5


def test_ev11_keeps_stoppage_time_events_without_a_red_card():
    result = _extract_11v11_metrics([
        {"minute": 93, "team": "home", "type": "goal"},
        {"minute": 93, "team": "home", "type": "corner"},
        {"minute": 94, "team": "home", "type": "corner"},
    ], 1, 0, 2, 0, 0, 0)
    assert result["h_g90"] == 1.0
    assert result["h_c90"] == 2.0
    assert result["h_late_cor"] == 2.0


def test_ev11_incomplete_stream_falls_back_to_official_match_stats():
    result = _extract_11v11_metrics([
        {"minute": 20, "team": "home", "type": "yellow_card"},
    ], 2, 1, 6, 4, 3, 1)
    assert result["has_ev11"] == 0.0
    assert (result["h_g90"], result["a_g90"]) == (2.0, 1.0)
    assert (result["h_c90"], result["a_c90"]) == (6.0, 4.0)
    assert (result["h_k90"], result["a_k90"]) == (3.0, 1.0)
    assert np.isnan(result["h_late_cor"]) and np.isnan(result["a_late_cor"])


def test_referee_name_unwraps_pitch_data_raw_envelope():
    assert _extract_referee_name(json.dumps({"raw": {"data": {"referee": "Michael Oliver"}}})) == "michael oliver"
    assert _extract_referee_name(json.dumps({"raw": {"data": {"referee": {"name": "Anthony Taylor"}}}})) == "anthony taylor"
