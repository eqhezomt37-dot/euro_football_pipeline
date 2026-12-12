"""V3.3 最低港水扫描的选单顺序与双口径指标不变量。"""
from __future__ import annotations

from pathlib import Path
import importlib.util
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCRIPT = ROOT / "research/experiments/EXP-V33-WATER-GATE/scan_min_hk.py"
SPEC = importlib.util.spec_from_file_location("scan_min_hk", SCRIPT)
scan_min_hk = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(scan_min_hk)


def _rows():
    return pd.DataFrame([
        {"match_id": 1, "pair_id": "1-high", "score": 1.9, "hk_odds": 0.80, "unit": 1.0,
         "kickoff_utc": "2026-10-01T11:00:00Z", "mcat": "goal"},
        {"match_id": 1, "pair_id": "1-low", "score": 2.1, "hk_odds": 0.72, "unit": -1.0,
         "kickoff_utc": "2026-10-01T11:00:00Z", "mcat": "card"},
    ])


def test_lower_water_gate_reselects_best_candidate_before_match_dedup():
    rows = _rows()
    high = scan_min_hk._select(rows, 0.76)
    low = scan_min_hk._select(rows, 0.72)

    assert high["pair_id"].tolist() == ["1-high"]
    assert low["pair_id"].tolist() == ["1-low"]


def test_metrics_keeps_missing_unit_out_of_push_and_reports_daily_risk():
    rows = pd.DataFrame([
        {"match_id": 1, "pair_id": "a", "unit": 1.0, "hk_odds": 0.8, "kickoff_utc": "2026-10-01T11:00:00Z"},
        {"match_id": 2, "pair_id": "b", "unit": -1.0, "hk_odds": 0.8, "kickoff_utc": "2026-10-02T11:00:00Z"},
        {"match_id": 3, "pair_id": "c", "unit": 0.0, "hk_odds": 0.8, "kickoff_utc": "2026-10-03T11:00:00Z"},
    ])
    got = scan_min_hk.metrics(rows, opportunities=4)

    assert (got["red"], got["black"], got["push"]) == (1, 1, 1)
    assert got["coverage_pct"] == 75.0
    assert got["longest_losing_streak"] == 1 and got["losing_sales_days"] == 1


def test_metrics_rejects_missing_settlement_label():
    rows = _rows().iloc[[0]].copy()
    rows.loc[rows.index[0], "unit"] = float("nan")
    try:
        scan_min_hk.metrics(rows, opportunities=1)
    except ValueError as exc:
        assert "unit/hk_odds" in str(exc)
    else:
        raise AssertionError("缺失赛果不能被计成走盘")


def test_contract_key_includes_match_market_side_and_line():
    row = pd.Series({"match_id": 4, "market_key": "total_goal", "side_tag": "over", "line": 2.5})
    opposite = row.copy()
    opposite["side_tag"] = "under"
    adjacent_line = row.copy()
    adjacent_line["line"] = 2.5001

    assert scan_min_hk._pick_key(row) != scan_min_hk._pick_key(opposite)
    assert scan_min_hk._pick_key(row) != scan_min_hk._pick_key(adjacent_line)


def test_supplemental_gate_preserves_base_match_and_adds_only_empty_match():
    picks = pd.DataFrame([
        {"track": "early", "min_hk": 0.76, "season": "2025-26", "match_id": 1, "unit": 1.0,
         "hk_odds": 0.8, "kickoff_utc": "2026-10-01T11:00:00Z", "pair_id": "base"},
        {"track": "early", "min_hk": 0.72, "season": "2025-26", "match_id": 1, "unit": -1.0,
         "hk_odds": 0.7, "kickoff_utc": "2026-10-01T11:00:00Z", "pair_id": "replacement"},
        {"track": "early", "min_hk": 0.72, "season": "2025-26", "match_id": 2, "unit": -1.0,
         "hk_odds": 0.7, "kickoff_utc": "2026-10-02T11:00:00Z", "pair_id": "added"},
    ])
    rows = scan_min_hk.supplemental_summary(picks)
    dev = rows.loc[rows["season"].eq("Dev 合计") & rows["track"].eq("early")].iloc[0]

    assert dev["base_bets"] == 1 and dev["added_bets"] == 1
    assert dev["added_black"] == 1 and dev["combined_bets"] == 2
    assert dev["combined_longest_losing_streak"] == 1
