"""M2 去噪干净池实验离线边界单测，不读写主库与大缓存。"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).with_name("run_m2_clean_pool.py")
spec = importlib.util.spec_from_file_location("m2_clean_pool", SCRIPT)
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)


class M2CleanPoolTests(unittest.TestCase):
    def test_filter_clean_pool_excludes_goal_and_derived(self):
        df = pd.DataFrame([
            {"match_id": 1001, "league": "英冠", "market_key": "corner_line", "luck_overperf": 0.2},
            {"match_id": 1002, "league": "西乙", "market_key": "card_line", "luck_overperf": -0.1},
            {"match_id": 1003, "league": "英冠", "market_key": "goal_line", "luck_overperf": 0.3},
            {"match_id": 1004, "league": "荷甲", "market_key": "home_corner_ft", "luck_overperf": 0.0},
            {"match_id": 1005, "league": "德乙", "market_key": "corner_line", "luck_overperf": 0.0},
            {"match_id": 1006, "league": "葡超", "market_key": "corner_asian_half", "luck_overperf": 0.0},
        ])
        out = mc.filter_clean_pool(df, mc.CLEAN_4_KEYS)
        self.assertEqual(out["match_id"].dtype, np.int64)
        self.assertEqual(out["match_id"].tolist(), [1001, 1002])
        self.assertTrue((out["luck_overperf"] == 0.0).all())

    def test_champ_control_filtering(self):
        frame = pd.DataFrame({
            "match_id": np.array([1, 2, 3], dtype=np.int64),
            "league": ["英冠", "英冠", "西乙"],
            "score": [1.55, 1.65, 1.52],
            "hk_odds": [0.85, 0.85, 0.85],
        })
        p_all = mc.pick_with_champ_control(frame, 1.5)
        self.assertEqual(p_all["match_id"].tolist(), [2, 1, 3])
        p_no_champ = mc.pick_with_champ_control(frame, 1.5, exclude_champ=True)
        self.assertEqual(p_no_champ["match_id"].tolist(), [3])
        p_raise = mc.pick_with_champ_control(frame, 1.5, champ_delta=0.1)
        self.assertEqual(p_raise["match_id"].tolist(), [2, 3])

    def test_admission_gate_logic(self):
        def _mk(seasons, units):
            rows = []
            for idx, (s, u) in enumerate(zip(seasons, units), 1):
                rows.append({
                    "match_id": np.int64(idx),
                    "season": s,
                    "mcat": "corner",
                    "unit": float(u),
                    "hk_odds": 0.90,
                    "sales_day": f"2024-01-{idx:02d}",
                    "sales_week": f"2024-W{idx:02d}",
                    "kickoff_utc": f"2024-01-{idx:02d}T15:00:00+00:00",
                })
            return pd.DataFrame(rows)

        dev_ok = _mk(["2023-24", "2024-25", "2025-26"], [1.0, 1.0, 1.0])
        ref_ok = _mk(["2026-27"], [1.0])
        res = mc.check_admission(dev_ok, ref_ok, dev_weeks=3, ref_weeks=1)
        self.assertTrue(res["passed"])

        dev_bad = _mk(["2023-24", "2024-25", "2025-26"], [-1.0, 1.0, 1.0])
        res_bad = mc.check_admission(dev_bad, ref_ok, dev_weeks=3, ref_weeks=1)
        self.assertFalse(res_bad["passed"])


if __name__ == "__main__":
    unittest.main()
