from __future__ import annotations

from pathlib import Path

import numpy as np

from rebuild_and_diff import EVENT_EDGE_COLUMNS, OUT, _summary


def test_diff_summary_counts_changed_values_and_nan_drift() -> None:
    result = _summary(np.array([1.0, np.nan, 3.0]), np.array([1.5, 2.0, np.nan]))
    assert result["changed_rows"] == 3
    assert result["nan_rate_old"] == 1 / 3
    assert result["nan_rate_new"] == 1 / 3
    assert result["max_abs_diff"] == 0.5


def test_audit_outputs_are_confined_and_three_columns_are_fixed() -> None:
    audit = Path(__file__).resolve().parent
    assert OUT.resolve() == (audit / "outputs").resolve()
    assert EVENT_EDGE_COLUMNS == ("state_adj_event_edge", "state_adj_corner_shift", "ad_event_edge")
