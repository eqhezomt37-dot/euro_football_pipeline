"""V3.2 在线/离线 S 级历史事件特征同源验收。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from model.features import v32_new_features as nf
from model.pipelines.predict_daily import (
    _apply_min_season_round,
    _format_prematch_diagnostics,
    _select_track_deployment,
)

pytestmark = pytest.mark.slow


def test_event_feature_entry_rejects_missing_required_fields():
    # 明确在线入口的最小行合同，避免缺字段时静默生成全零特征。
    with np.testing.assert_raises_regex(ValueError, "缺少字段"):
        nf.compute_event_edge_features(pd.DataFrame({"match_id": [1]}))


def test_unscheduled_online_match_computes_nonzero_s_tier_features():
    """未写入 fixtures 表的线上未开赛场次，通过 league/home_team/away_team 映射后 3 项 S 级特征不应全为 0。"""
    if not nf.DB_PATH.exists():
        pytest.skip("缺少本地主库")
    online_row = pd.DataFrame([{
        "match_id": 999999991,
        "league": "英超",
        "kickoff_utc": "2026-12-07T20:00:00Z",
        "home_team": "阿森纳",
        "away_team": "切尔西",
        "mcat": "card",
        "kind": "total",
        "market_key": "card_line",
        "side_tag": "under",
        "is_half": 0,
        "line": 4.5,
        "eff_line": 4.5,
        "imp_1x2_h_prob": 0.50,
        "imp_1x2_d_prob": 0.25,
        "imp_1x2_gap": 0.25,
    }])
    res = nf.compute_event_edge_features(
        online_row,
        db_path=nf.DB_PATH,
        as_of_utc="2026-12-07T19:40:00Z",
    )
    vals = res.iloc[0].to_dict()
    assert any(abs(float(v)) > 1e-6 for v in vals.values()), f"未开赛场次 S 级特征仍全为 0：{vals}"


def test_early_and_live_track_select_the_matching_production_package():
    active = {
        "default_track": "early",
        "prod": "early-id",
        "prod_live": "live-id",
        "packages": {"prod": {"run_id": "early-run"}, "prod_live": {"run_id": "live-run"}},
    }
    early, early_track, _ = _select_track_deployment(active, "early")
    live, live_track, _ = _select_track_deployment(active, "live")
    assert early_track == "early"
    assert early["prod"] == "early-id"
    assert early["packages"]["prod"]["run_id"] == "early-run"
    assert live_track == "live"
    assert live["prod"] == "live-id"
    assert live["packages"]["prod"]["run_id"] == "live-run"
    assert active["prod"] == "early-id"  # live 路由不改写原始生产指针


def test_min_season_round_stops_only_the_first_four_rounds():
    scored = pd.DataFrame({
        "match_id": [1, 2, 3, 4, 5],
        "team_played_min": [0, 1, 2, 3, 4],
    })
    eligible = _apply_min_season_round(scored, 5)
    assert eligible["match_id"].tolist() == [5]
    assert scored["match_id"].tolist() == [1, 2, 3, 4, 5]  # scores 源表仍保留全部比赛


def test_prematch_diagnostics_reports_referee_and_water_skew():
    """赛前诊断日志应正确汇总主裁判命中率与牌盘水位偏斜分布，并兼容空字段。"""
    playable = [
        {"match_id": "1", "referee": "Michael Oliver"},
        {"match_id": "2", "ref_name": "Anthony Taylor"},
        {"match_id": "3", "referee": ""},
    ]
    scored = pd.DataFrame({
        "mcat": ["card", "card", "corner"],
        "mkt_water_skew": [0.02, -0.06, 0.50],
    })
    line = _format_prematch_diagnostics(playable, scored, "live")
    assert "裁判命中=2/3(66.7%)" in line
    assert "n=2" in line
    assert "|abs|p95=" in line
    empty_line = _format_prematch_diagnostics([], pd.DataFrame(), "early")
    assert "裁判命中=0/0(0.0%)" in empty_line and "无数据" in empty_line
