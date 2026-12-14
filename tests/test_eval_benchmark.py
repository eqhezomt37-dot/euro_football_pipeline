"""统一 36 窗 OOF 体检脚本的指标、插件与总榜契约测试。"""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("eval_benchmark", ROOT / "scripts" / "eval_benchmark.py")
benchmark = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(benchmark)


def test_risk_metrics_use_water_pnl_daily_drawdown_and_losing_streak():
    frame = pd.DataFrame({
        "kickoff_utc": [
            "2024-08-01T10:00:00Z", "2024-08-01T11:00:00Z",
            "2024-08-02T10:00:00Z", "2024-08-02T11:00:00Z",
            "2024-08-02T12:00:00Z",
        ],
        "match_id": [1, 2, 3, 4, 5],
        "sales_day": ["2024-08-01", "2024-08-01", "2024-08-02", "2024-08-02", "2024-08-02"],
        "unit": [1.0, -1.0, -1.0, 0.0, 1.0],
        "hk_odds": [0.8, 0.9, 0.95, 1.0, 0.9],
    })
    result = benchmark.risk_metrics(frame)
    assert result == {
        "picks": 5,
        "win_rate_no_push": 50.0,
        "pnl_u": -0.3,
        "roi_pct": -6.0,
        "max_dd_u": 0.3,
        "max_losing_streak": 2,
    }


def _active():
    return {
        "pool": "all_20",
        "min_hk": 0.76,
        "min_season_round": 5,
        "max_picks_per_match": 1,
        "thresholds": {"reference": 1.6, "regular": 1.8, "high_confidence": 2.0, "super_signal": 2.2},
        "watchlist_only_markets": ["观察盘"],
        "card_drift_breaker_threshold": None,
    }


def _candidate(match_id, market, score):
    return {
        "match_id": match_id,
        "season": "2024-25",
        "kickoff_utc": "2024-09-01T12:00:00Z",
        "sales_day": "2024-09-01",
        "round_no": 5,
        "mcat": "goal",
        "kind": "total",
        "market_key": "asian_total",
        "market": market,
        "side_tag": "over",
        "is_star": 0,
        "is_half": 0,
        "price_origin": "observed",
        "pool_tag": "Real_Asian",
        "hk_odds": 0.8,
        "unit": 1.0,
        "score_zpen_0": score,
        "score_zpen_030": score,
        "score_zpen_030_no_derived_half": score,
        "score_zpen_015": score,
        "score": score,
    }


def test_bare_and_watchlist_change_formal_pick():
    frame = pd.DataFrame([_candidate(1, "观察盘", 2.2), _candidate(2, "普通盘", 2.0)])
    bare = benchmark.select_picks(frame, _active(), score_col="score_zpen_0", watchlist=set())
    watched = benchmark.select_picks(frame, _active(), score_col="score_zpen_0", watchlist={"观察盘"})
    assert bare.match_id.tolist() == [1, 2]
    assert watched.match_id.tolist() == [2]


def test_zpen_score_switch_changes_the_same_match_pick():
    first = _candidate(1, "普通盘甲", 2.2)
    second = _candidate(1, "普通盘乙", 1.9)
    first.update(score_zpen_0=2.2, score_zpen_030=1.7)
    second.update(score_zpen_0=1.9, score_zpen_030=2.1)
    frame = pd.DataFrame([first, second])
    bare = benchmark.select_picks(frame, _active(), score_col="score_zpen_0", watchlist=set())
    penalized = benchmark.select_picks(frame, _active(), score_col="score_zpen_030", watchlist=set())
    assert bare.market.tolist() == ["普通盘甲"]
    assert penalized.market.tolist() == ["普通盘乙"]


def test_derived_half_mask_only_covers_requested_markets():
    frame = pd.DataFrame({
        "price_origin": ["model_derived", "model_derived", "model_derived", "observed"],
        "market_key": ["home_card_h1", "away_goal_h1", "corner_asian_half", "home_card_h1"],
        "is_half": [1, 1, 1, 1],
    })
    assert benchmark._derived_half_mask(frame).tolist() == [True, True, True, False]


def test_leaderboard_csv_and_markdown_updates_are_idempotent(tmp_path, monkeypatch):
    csv_path = tmp_path / "research" / "leaderboard.csv"
    md_path = tmp_path / "docs" / "模型实验冠军总榜.md"
    monkeypatch.setattr(benchmark, "LEADERBOARD_CSV", csv_path)
    monkeypatch.setattr(benchmark, "LEADERBOARD_MD", md_path)
    ablations = [{
        "variant": "B0_bare", "picks": 3, "win_rate_no_push": 50.0, "pnl_u": 0.5,
        "roi_pct": 16.67, "max_dd_u": 1.0, "max_losing_streak": 1, "seasons_all_pos": False,
    }]
    row = {
        "run_name": "baseline", "note": "test", "oof_dir": "research/fake", "model_name": "fake",
        "picks": "3", "win_rate_no_push": "50.0", "pnl_u": "0.5", "roi_pct": "16.67",
        "max_dd_u": "1.0", "max_losing_streak": "1", "seasons_all_pos": "false",
        "season_pnl_u_json": json.dumps({"2023-24": 0.5, "2024-25": 0.0, "2025-26": 0.0}),
        "reference_26_27_json": json.dumps({"picks": 1, "pnl_u": 1.0, "roi_pct": 100.0, "max_dd_u": 0.0}),
        "delta_pnl_u": "0.000", "delta_roi_pct": "0.00", "delta_dd_u": "0.000",
    }
    benchmark.update_leaderboard(dict(row), ablations)
    first_csv, first_md = csv_path.read_bytes(), md_path.read_bytes()
    benchmark.update_leaderboard(dict(row), ablations)
    assert csv_path.read_bytes() == first_csv
    assert md_path.read_bytes() == first_md
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        assert [item["run_name"] for item in csv.DictReader(stream)] == ["baseline"]
    assert "当前冠军锚点" in md_path.read_text(encoding="utf-8")
    assert "B0_bare" in md_path.read_text(encoding="utf-8")
