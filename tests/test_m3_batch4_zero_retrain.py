"""Batch 4 零重训分析的结算掩码与评分恒等式。"""

import numpy as np
import pandas as pd

from scripts.analyze_m3_batch4_zero_retrain import (
    UNIT_TO_IDX,
    legal_state_mask_for_rows,
    ordered_rps,
    quality_quantity_decomp,
)
from products.settlement import settle


def test_legal_state_mask_matches_settlement_for_all_asian_lines():
    rows = []
    for line in (-2.75, -2.5, -2.25, -2.0, -0.5, -0.25, 0.0, 0.25, 0.5, 2.0, 2.25, 2.5, 2.75):
        for side in ("over", "under", "home", "away"):
            kind = "handicap" if side in ("home", "away") else "total"
            rows.append({"line": line, "side_tag": side, "kind": kind})
    frame = pd.DataFrame(rows)
    mask = legal_state_mask_for_rows(frame)
    labels = ("全输", "半输", "走盘", "半赢", "全赢")

    for i, row in frame.iterrows():
        observed = set()
        for value in range(-6, 7):
            if row.side_tag == "home":
                label = settle(value, -row.line, "over")
            elif row.side_tag == "away":
                label = settle(-value, row.line, "over")
            else:
                label = settle(value, row.line, row.side_tag)
            observed.add(label)
        assert mask[i].tolist() == [label in observed for label in labels]


def test_ordered_rps_matches_cumulative_five_state_definition():
    probs = np.array([[0.10, 0.20, 0.30, 0.15, 0.25], [0.05, 0.10, 0.15, 0.30, 0.40]])
    units = np.array([-0.5, 1.0])
    got = ordered_rps(probs, units)
    expected = []
    for p, unit in zip(probs, units):
        y_idx = UNIT_TO_IDX[float(unit)]
        obs_cdf = np.arange(4) >= y_idx
        expected.append(np.mean((np.cumsum(p)[:4] - obs_cdf) ** 2))
    np.testing.assert_allclose(got, expected)


def test_quality_quantity_decomposition_is_an_identity():
    cases = [(100, 12.5, 80, 9.0), (0, 0.0, 12, 2.5), (9, -1.5, 17, 4.0), (20, 3.0, 0, 0.0)]
    for n0, u0, n1, u1 in cases:
        result = quality_quantity_decomp(n0, u0, n1, u1)
        assert np.isclose(result["qty_contrib"] + result["qual_contrib"], result["delta_u"])
