"""审计口径的不变量；最小内存样例仅用于单测。"""
import json

import numpy as np
import pandas as pd
import pytest

from scripts import analyze_m3_batch3_water_audit as audit


def picks(items):
    mid = 3_000_000_000
    return pd.DataFrame(
        [(mid + i, market, "over", 2.25, day, pd.Timestamp(f"{day}T{hour:02d}:00Z"),
          score, score, .76, 1., .76, 1, "goal")
         for i, market, day, hour, score in items],
        columns=[*audit.KEY, "sales_day", "decision_at", "score_policy", "raw_score", "hk_odds",
                 "unit", "_pnl", "y_unb", "mcat"],
    ).astype({"match_id": "int64"})


def test_bins_are_left_closed_and_exhaustive():
    edges = np.array(audit.EDGES[1:-1])
    exact = audit.water_bins(edges)
    below = audit.water_bins(np.nextafter(edges, -np.inf))
    np.testing.assert_array_equal(exact, np.arange(1, len(edges) + 1))
    np.testing.assert_array_equal(below, exact - 1)
    values = np.r_[0.01, np.nextafter(edges, -np.inf), edges, 4.]
    rows = pd.DataFrame({"hk_odds": values, "match_id": np.arange(len(values), dtype=np.int64)})
    assert sum(b["n"] for b in audit.histogram(rows)) == len(values)
    assert audit.water_summary(rows)["below"]["0.76"]["n"] == np.count_nonzero(values < .76)
    with pytest.raises(ValueError, match="有限"):
        audit.water_bins([np.nan, np.inf])


def test_five_attribution_groups_conserve_full_keys():
    d1, d2, d3 = "2025-01-01", "2025-01-02", "2025-01-03"
    before = picks([(1, "goal_line", d1, 9, 4), (2, "goal_line", d1, 10, 3),
                    (3, "goal_line", d1, 11, 2), (4, "goal_line", d2, 9, 2)])
    uncapped = picks([(1, "goal_line", d1, 9, 4), (2, "goal_line_half", d1, 10, 3),
                      (3, "goal_line", d1, 11, 2), (5, "goal_line", d1, 9, 5),
                      (6, "goal_line", d3, 9, 2)])
    after = audit.b2.capped(uncapped, 3, True)
    groups, pairs = audit.classify(before, after, uncapped_after=uncapped)
    assert {k: (len(a), len(b)) for k, (a, b) in groups.items()} == {
        "common_kept": (1, 1), "same_fixture_replaced": (1, 1), "cap_displaced": (1, 1),
        "net_added": (0, 1), "net_removed": (1, 0),
    }
    assert pairs == [(3_000_000_003, 3_000_000_005)]
    assert not audit.classify(before, after)[1]
    for side, ref in enumerate((before, after)):
        actual = pd.concat([pair[side] for pair in groups.values()])
        assert set(audit.key_index(actual)) == set(audit.key_index(ref))
    with pytest.raises(ValueError, match="唯一完整键"):
        audit.classify(pd.concat([before, before]), after)


def test_equal_budget_only_compares_common_n_and_pairs_by_sales_day():
    d1, d2 = "2025-01-01", "2025-01-02"
    before = picks([(4, "goal_line", d1, 9, 1), (3, "goal_line", d2, 9, 3)])
    after = picks([(2, "goal_line", d1, 10, 3), (1, "goal_line", d1, 10, 3),
                   (3, "goal_line", d2, 9, 2)]).assign(unit=0., _pnl=0.)
    a, b = audit.equal_count(before, after, "raw_score", budget=1)
    assert a.match_id.tolist() == [3_000_000_003]
    assert b.match_id.tolist() == [3_000_000_001]
    assert [len(x) for x in audit.equal_count(before, after, "raw_score")] == [2, 2]
    opportunity = pd.concat([before, after]).drop_duplicates("match_id")
    result = audit.compare(a, b, opportunity=opportunity)
    assert result["delta_n"] == result["capacity_unit"] == 0
    assert result["quality_unit"] == result["delta_unit"] == -1
    assert result["paired_ci"]["sales_days"] == 2
    assert result["paired_ci"]["per_pick_fixed_n"]["unit"]["difference_mean"] == -1
    with pytest.raises(ValueError, match="等量"):
        audit.paired_ci(before, after, opportunity)


def test_frozen_arrow_arrays_and_nonfinite_values_export_as_strict_json():
    raw = {"source": np.array(["5Dollar"]), "water": np.array([0.08, np.nan, np.inf]), "missing": pd.NA}
    encoded = json.dumps(audit.json_ready(raw), allow_nan=False)
    assert json.loads(encoded) == {"source": ["5Dollar"], "water": [0.08, None, None], "missing": None}
