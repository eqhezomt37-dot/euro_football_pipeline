"""Ticks 审计解析的本地合成合同。"""

import json

import numpy as np

from scripts.analyze_m3_batch4_ticks_audit import parse_ticks_for_market, pct_summary


def test_parse_ticks_filters_post_kickoff_and_converts_decimal_to_hk():
    ticks = [
        {"recorded_at": "2024-01-01T11:00:00Z", "line": 2.5, "over": 1.91, "under": 1.99},
        {"recorded_at": "2024-01-01T12:00:00Z", "line": 2.5, "over": 1.80, "under": 2.05},
        {"recorded_at": "bad", "line": 2.5, "over": 1.8, "under": 2.0},
        {"recorded_at": "2024-01-01T10:00:00Z", "line": 2.5, "over": 1.0, "under": 2.0},
    ]
    kickoff = 1704110400.0
    rows = parse_ticks_for_market(json.dumps({"data": {"ticks": ticks}}), kickoff, "over", "under")
    assert len(rows) == 1
    np.testing.assert_allclose(rows[0][1:], (2.5, 0.91, 0.99))


def test_pct_summary_reports_absolute_percentiles_and_threshold_rates():
    got = pct_summary(np.array([-0.01, 0.02, -0.04, 0.10]))
    assert got["n"] == 4
    assert np.isclose(got["mean_abs"], 0.0425)
    assert np.isclose(got["p50"], 0.03)
    assert got["ge_001"] == 1.0
    assert got["ge_002"] == 0.75
    assert got["ge_005"] == 0.25
    assert pct_summary(np.array([])) == {"n": 0}
