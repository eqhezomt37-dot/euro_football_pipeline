"""M2 实验离线边界校验，不读取或写入主库。"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).with_name("run_m2_full20.py")
spec = importlib.util.spec_from_file_location("m2_full20", SCRIPT)
m2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m2)


class M2Boundaries(unittest.TestCase):
    def test_market_scope(self):
        self.assertEqual(len(m2.ALL_KEYS), 20)
        self.assertEqual(len(set(m2.ALL_KEYS)), 20)
        self.assertEqual(len(m2.LEAGUES), 6)
        self.assertFalse({"德乙", "荷乙"} & set(m2.LEAGUES))

    def test_causal_builder_source_contract(self):
        # 生产函数变更时必须显式停止，避免回退到收盘盘口。
        self.assertTrue(callable(m2.causal_builder({})))

    def test_quote_cutoff_and_nan(self):
        row = {"match_id": np.int64(12345678901), "league": "英冠",
               "market_key": "goal_line", "kickoff_utc": "2025-09-01T12:00:00+00:00",
               "decision_as_of_utc": "2025-09-01T11:40:00+00:00",
               "quote_time": "2025-09-01T11:39:59+00:00", "mcat": "goal",
               "luck_overperf": 0.1, "unit": 1.0, "hk_odds": 0.9,
               "line": 2.5, "eff_line": 2.6}
        m2.check(pd.DataFrame([row]))
        late = dict(row, quote_time="2025-09-01T11:40:01+00:00")
        with self.assertRaises(AssertionError):
            m2.check(pd.DataFrame([late]))
        bad = dict(row, eff_line=np.nan)
        with self.assertRaises(AssertionError):
            m2.check(pd.DataFrame([bad]))

    def test_one_pick_per_match(self):
        frame = pd.DataFrame({"match_id": np.array([12345678901, 12345678901, 12345678902], dtype=np.int64),
                              "score": [1.7, 1.8, 1.6], "hk_odds": [0.9, 0.8, 0.7]})
        chosen = m2._choose(frame, 1.6)
        self.assertEqual(chosen["match_id"].tolist(), [12345678901])
        self.assertEqual(chosen["score"].tolist(), [1.8])


if __name__ == "__main__":
    unittest.main()
