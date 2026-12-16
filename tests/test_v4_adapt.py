"""复用现有临场策略适配器，验证开放季隔离；合成 OOF 不代表真实模型成绩。"""
import unittest

import pandas as pd

from model.core.selector import DEV_SEASONS, REFERENCE_SEASON
from model.policy.auto_adapt import (
    PolicyCandidate, default_live_verify_grid, run_nested_policy_adapt,
    run_block_placebo_test, format_human_verdict_card,
)


class V4AdaptTest(unittest.TestCase):
    def setUp(self):
        self.p0 = PolicyCandidate("live_r1.82_ac1.55", 1.82, 1.55)
        self.grid = default_live_verify_grid()
        self.kwargs = dict(score_a_col="score_a", score_b_col="score_b", grid=self.grid, p0=self.p0)
        # 四季固定合成面板，使用真实 selector 的价位、场次与合同字段。
        self.panel = pd.DataFrame([
            {"match_id": 3_100_000_000 + i * 100 + j,
             "season": season, "sales_day": f"{2023 + i}-10-{j % 28 + 1:02d}",
             "round_no": 8, "pool_tag": "Real_Asian", "mcat": "card",
             "kind": "total", "is_star": 0, "price_origin": "observed",
             "market_key": "card_line", "market": "全场大小牌", "line": 4.5, "side_tag": "under",
             "hk_odds": 0.9, "score_a": 1.79 + 0.04 * (j % 5),
             "score_b": 1.76 + 0.05 * (j % 5), "unit": -1.0 if j % 4 == 0 else 1.0}
            for i, season in enumerate((*DEV_SEASONS, REFERENCE_SEASON))
            for j in range(60)
        ])

    def test_invalid_dev_seasons_rejected_before_reading_panel(self):
        for seasons in ((*DEV_SEASONS, REFERENCE_SEASON), tuple(reversed(DEV_SEASONS)),
                        (DEV_SEASONS[0], DEV_SEASONS[0]), ("2022-23", *DEV_SEASONS)):
            with self.subTest(seasons=seasons):
                with self.assertRaisesRegex(ValueError, "frozen Dev protocol"):
                    run_nested_policy_adapt(pd.DataFrame(), dev_seasons=seasons, **self.kwargs)
                with self.assertRaisesRegex(ValueError, "frozen Dev protocol"):
                    run_block_placebo_test(pd.DataFrame(), dev_seasons=seasons, n_perm=0, **self.kwargs)
        with self.assertRaisesRegex(ValueError, "prior Dev season"):
            run_nested_policy_adapt(pd.DataFrame(), warmup_seasons=0, **self.kwargs)

    def test_reference_scores_and_labels_do_not_change_dev(self):
        dev_only = run_nested_policy_adapt(self.panel, **self.kwargs)
        self.assertIsNone(dev_only["ref_2627"])
        baseline = run_nested_policy_adapt(self.panel, include_ref_2627=True, **self.kwargs)
        self.assertEqual(dev_only["dev_decision_hash"], baseline["dev_decision_hash"])
        changed = self.panel.copy()
        ref = changed["season"].eq(REFERENCE_SEASON)
        changed.loc[ref, ["score_a", "score_b"]] = 3.0
        changed.loc[ref, "unit"] = -1.0
        stress = run_nested_policy_adapt(changed, include_ref_2627=True, **self.kwargs)
        self.assertEqual(baseline["outer_seasons"], list(DEV_SEASONS[1:]))
        self.assertEqual(baseline["equal_budget_k"], 9)
        self.assertNotEqual(baseline["ref_2627"], stress["ref_2627"])
        for key in baseline.keys() - {"ref_2627"}:
            self.assertEqual(baseline[key], stress[key], key)

    def test_card_does_not_claim_blind_test_or_full_report(self):
        result = run_nested_policy_adapt(self.panel, **self.kwargs)
        card = format_human_verdict_card(exp_id="TEST", lane="big5_live", verdict="DEV_ONLY",
                                         next_action="仅诊断", base_commit="test",
                                         adapt_result=result, archive_path="test.json")
        self.assertIn("26/27 压测", card)
        self.assertIn("适配明细归档", card)
        self.assertNotIn("盲测", card)
        self.assertNotIn("15 列大表归档", card)
