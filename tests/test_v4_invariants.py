from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "code"))

from core.settlement import settle_contract_unit
from scripts.eval_benchmark import risk_metrics


def load_zc_engine():
    """研究脚本目录含连字符，按文件路径加载其被审计的因果滚存函数。"""
    path = ROOT / "research" / "experiments" / "EXP-ZC-V33" / "zc_engine.py"
    spec = importlib.util.spec_from_file_location("v4_test_zc_engine", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class V4InvariantTests(unittest.TestCase):
    def test_k01_1_future_rollover_cannot_change_current_issue_input(self):
        engine = load_zc_engine()
        issues = [
            {"draw_num": "601", "sale_end_time": "2026-01-09 20:00:00", "draw_time": "2026-01-10 21:00:00", "sfc_pool_balance": 100},
            {"draw_num": "602", "sale_end_time": "2026-01-10 20:00:00", "draw_time": "2026-01-11 21:00:00", "sfc_pool_balance": 200},
            {"draw_num": "603", "sale_end_time": "2026-01-12 20:00:00", "draw_time": "2026-01-13 21:00:00", "sfc_pool_balance": 300},
        ]
        changed = [dict(issue) for issue in issues]
        # 601 的开奖晚于 602 截售；事后注入其滚存变化，不得改变 602 可见信息。
        changed[0]["sfc_pool_balance"] = 9_999_999
        baseline_map = engine.build_known_rollover_map(issues)
        changed_map = engine.build_known_rollover_map(changed)
        self.assertIsNone(baseline_map["602"]["source_draw_num"])
        self.assertEqual(baseline_map["602"], changed_map["602"])
        self.assertEqual(
            engine.build_b0_features([], baseline_map["602"]["known_pool_yuan"]),
            engine.build_b0_features([], changed_map["602"]["known_pool_yuan"]),
        )
        # 603 截售时 602 已开奖，确保时间边界不是全量丢弃历史滚存。
        self.assertEqual(changed_map["603"]["source_draw_num"], "602")

    def test_k01_2_settlement_uses_regulation_time_fields_only(self):
        base = {
            "actual_home_score": 2, "actual_away_score": 1,
            "主队全场进球": 2, "客队全场进球": 1,
            "主队全场角球": 5, "客队全场角球": 3,
            "主队全场牌数": 2, "客队全场牌数": 4,
        }
        with_extra = {**base, "extra_time_home_score": 4, "extra_time_away_score": 3,
                      "penalty_home_score": 5, "penalty_away_score": 4}
        cases = [
            ({"kind": "total", "mcat": "goal", "side_tag": "over"}, {"exec_line": 2.5}),
            ({"kind": "hcap", "mcat": "goal", "side_tag": "home"}, {"exec_line": -0.5}),
            ({"kind": "total", "mcat": "corner", "side_tag": "over"}, {"exec_line": 7.5}),
        ]
        for forecast, decision in cases:
            self.assertEqual(
                settle_contract_unit(base, decision, forecast),
                settle_contract_unit(with_extra, decision, forecast),
            )

    def test_k01_3_unit_water_pnl_roi_and_losing_days_are_separate(self):
        frame = pd.DataFrame({
            "unit": [1.0, -1.0, -1.0, 0.0],
            "hk_odds": [0.1, 1.0, 1.0, 0.8],
            "kickoff_utc": pd.to_datetime([
                "2026-01-01T10:00:00Z", "2026-01-01T11:00:00Z",
                "2026-01-02T10:00:00Z", "2026-01-02T11:00:00Z",
            ], utc=True),
            "match_id": np.array([1, 2, 3, 4], dtype=np.int64),
            "sales_day": ["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-02"],
        })
        metrics = risk_metrics(frame)
        self.assertEqual(metrics["pure_unit"], -1.0)
        self.assertEqual(metrics["pnl_u"], -1.9)
        self.assertEqual(metrics["roi_pct"], -47.5)  # 4 注各 1u 的 stake 分母
        self.assertEqual(metrics["max_losing_days"], 1)  # 第一天纯 unit 净额为 0
        self.assertEqual(metrics["water_max_losing_days"], 2)  # 实水两日均亏

    def test_k01_4_uint32_boundary_ids_survive_merge_and_isin(self):
        ids = np.array([2**31 + 12345, 2**32 - 1], dtype=np.int64)
        left = pd.DataFrame({"fixture_id": ids, "match_id": ids.copy()})
        right = pd.DataFrame({"fixture_id": ids.copy(), "value": ["a", "b"]})
        merged = left.merge(right, on="fixture_id", how="left", validate="one_to_one")
        self.assertEqual(merged["fixture_id"].dtype, np.dtype("int64"))
        self.assertTrue((merged["fixture_id"] >= 0).all())
        self.assertEqual(merged["value"].tolist(), ["a", "b"])
        self.assertTrue(pd.Series(ids, dtype="int64").isin(right["fixture_id"]).all())
        self.assertEqual(merged["match_id"].tolist(), ids.tolist())


if __name__ == "__main__":
    unittest.main()
