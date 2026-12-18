from __future__ import annotations

import unittest
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import eval_benchmark
from v4.eval_protocol import (
    evaluate_15col_bridge,
    load_protocol,
    paired_block_bootstrap,
    probability_diagnostics,
    protocol_semantic_sha256,
    score_diagnostics,
)


class EvalProtocolTests(unittest.TestCase):
    def test_yaml_protocol_products_and_semantic_hash(self):
        protocol = load_protocol()
        body = protocol["protocol"]
        self.assertEqual(body["version"], "v4_eval_protocol_v1")
        self.assertEqual(body["status"], "provisional_until_m3_lock")
        self.assertEqual(set(body["product_northstars"]), {
            "big5_early", "big5_live", "ww_win_dd", "jc_big5_2x1", "zc_leadgen"
        })
        self.assertEqual(len(body["standard_15_columns"]), 15)
        self.assertEqual(len(body["required_details"]), 6)
        self.assertEqual(protocol_semantic_sha256(protocol), protocol_semantic_sha256(load_protocol()))
        reordered = {"protocol": dict(reversed(list(body.items())))}
        self.assertEqual(protocol_semantic_sha256(protocol), protocol_semantic_sha256(reordered))

    def test_bridge_is_exact_current_evaluator(self):
        picks = pd.DataFrame({
            "season": ["2023-24", "2023-24", "2024-25", "2025-26", "2026-27"],
            "unit": [1.0, -1.0, 0.5, -0.5, 1.0],
            "hk_odds": [0.82, 0.91, 0.75, 1.05, 0.88],
            "kickoff_utc": pd.to_datetime([
                "2023-08-01T10:00:00Z", "2023-08-02T10:00:00Z", "2024-08-01T10:00:00Z",
                "2025-08-01T10:00:00Z", "2026-08-01T10:00:00Z",
            ], utc=True),
            "match_id": np.array([1, 2, 3, 4, 5], dtype=np.int64),
            "sales_day": ["2023-08-01", "2023-08-02", "2024-08-01", "2025-08-01", "2026-08-01"],
            "sales_week": ["2023-W31", "2023-W31", "2024-W31", "2025-W31", "2026-W31"],
            "mcat": ["goal", "corner", "card", "goal", "corner"],
        })
        weeks = {"2023-24": 8, "2024-25": 7, "2025-26": 6, "2026-27": 4}
        expected = eval_benchmark.evaluate(picks, active_weeks=21, season_weeks=weeks)
        actual = evaluate_15col_bridge(picks, active_weeks=21, season_weeks=weeks)
        self.assertEqual(actual, expected)
        self.assertEqual(len(eval_benchmark.STD15_HEADERS), 15)

    def test_paired_bootstrap_seed_direction_and_d152_input_types(self):
        days = ["d1", "d1", "d2", "d3", "d3"]
        baseline = [0.1, 0.2, 0.0, -0.1, 0.2]
        candidate = [baseline[0] + 0.2, baseline[1] + 0.2, baseline[2] + 0.3,
                     baseline[3] + 0.4, baseline[4] + 0.4]
        result = paired_block_bootstrap(days, baseline, candidate, n_resamples=500, seed=7)
        repeat = paired_block_bootstrap(days, baseline, candidate, n_resamples=500, seed=7)
        self.assertEqual(result, repeat)
        self.assertAlmostEqual(result["difference_mean"], 0.3)
        self.assertGreater(result["ci_low"], 0)
        self.assertGreater(result["ci_high"], result["ci_low"])
        scores = score_diagnostics([0.2, 2.1, -0.4, 1.2], [0, 1, 0, 1], top_ks=(1, 2))
        self.assertAlmostEqual(scores["spearman_rank_ic"], 0.8944271909999159)
        self.assertEqual(scores["top_k_mean"][1], 1.0)
        metrics = probability_diagnostics([0.1, 0.8, 0.4, 0.7], [0, 1, 1, 0], bins=2)
        self.assertTrue(all(np.isfinite(value) for value in metrics.values()))
        with self.assertRaises(ValueError):
            probability_diagnostics([1.7, -0.4], [1, 0])
        with self.assertRaises(ValueError):
            probability_diagnostics([0.2, 0.8], [0, 2])


if __name__ == "__main__":
    unittest.main()
