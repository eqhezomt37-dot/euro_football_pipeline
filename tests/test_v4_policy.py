"""V4 五产品策略逐键 A/A 合同测试。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "code"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from core.picks_common import split_daily_tiers
from model.core.postprocess import apply_zpen as legacy_apply_zpen
from model.core.selector import SelectorPolicy, filter_eligible_candidates, select_official_picks
from model.pipelines.predict_addons import (
    build_jc_parlays_rule_b,
    select_ww_win_dd_v2,
    solve_rj9_multi_rects,
    solve_sfc14_rect1,
)
from products.policy import (
    Big5EarlyPolicy,
    Big5LivePolicy,
    JCPolicy,
    is_derived_corner_mask,
    ZCPolicy,
    apply_zpen,
    run_big5_early_policy,
    run_big5_live_policy,
    run_jc_policy,
    run_ww_policy,
    run_zc_policy,
    settle_jc_ticket,
    settle_market_rows,
    settle_ww_pick,
    settle_zc_match,
    validate_no_open_season_leak,
)


def big5_panel() -> pd.DataFrame:
    """可重复的 Big5 面板，含早盘推算角及临场客角补漏边界。"""
    return pd.DataFrame([
        {"match_id": 1001, "round_no": 8, "hk_odds": .80, "season": "2024-25", "pool": "all_20", "is_star": 0, "market": "goal_ft", "market_key": "goal_ft", "mcat": "goal", "kind": "total", "is_half": 0, "side_tag": "over", "line": 2.5, "score": 1.90, "price_origin": "observed"},
        {"match_id": 1001, "round_no": 8, "hk_odds": .82, "season": "2024-25", "pool": "all_20", "is_star": 0, "market": "全场客队角球*", "market_key": "away_corner_ft", "mcat": "corner", "kind": "total", "is_half": 0, "side_tag": "over", "line": 4.5, "score": 1.60, "price_origin": "observed"},
        {"match_id": 1002, "round_no": 9, "hk_odds": .80, "season": "2024-25", "pool": "all_20", "is_star": 0, "market": "全场客队角球*", "market_key": "away_corner_ft", "mcat": "corner", "kind": "total", "is_half": 0, "side_tag": "over", "line": 4.5, "score": 1.60, "price_origin": "observed"},
        {"match_id": 1003, "round_no": 9, "hk_odds": .90, "season": "2024-25", "pool": "all_20", "is_star": 0, "market": "corner_ft", "market_key": "corner_ft", "mcat": "corner", "kind": "total", "is_half": 0, "side_tag": "over", "line": 9.5, "score": 2.10, "price_origin": "model_derived", "is_star": 1},
        {"match_id": 1004, "round_no": 4, "hk_odds": .90, "season": "2024-25", "pool": "all_20", "is_star": 0, "market": "goal_ft", "market_key": "goal_ft", "mcat": "goal", "kind": "total", "is_half": 0, "side_tag": "over", "line": 2.5, "score": 2.40, "price_origin": "observed"},
    ])


class Big5PolicyTests(unittest.TestCase):
    def test_corner_mask_agrees_with_both_frozen_interfaces_after_reindex(self):
        from model.core.selector import is_derived_corner_mask as positional_mask
        from model.pipelines.predict_daily import _is_derived_corner_mask as indexed_mask

        frame = big5_panel().set_axis([107, 12, 95, 44, 23]).iloc[[3, 0, 2, 1]]
        actual = is_derived_corner_mask(frame)
        pd.testing.assert_series_equal(actual, indexed_mask(frame), check_names=False)
        np.testing.assert_array_equal(actual.to_numpy(), positional_mask(frame))
        self.assertEqual(frame.loc[actual].index.tolist(), [44])

    def test_early_matches_selector_and_split_contract(self):
        panel = big5_panel()
        expected_input = panel.loc[panel.round_no.ge(5) & panel.hk_odds.ge(.76)].copy()
        expected_input = expected_input.loc[~expected_input.match_id.eq(1003)]
        expected_input["score"] = legacy_apply_zpen(expected_input, "score", .30)
        policy = SelectorPolicy(regular_threshold=1.85, min_season_round=5, min_hk=.76, drop_derived_corner=True)
        expected = select_official_picks(expected_input, score_col="score", policy=policy, prepared=True)
        expected_split = split_daily_tiers(expected_input, thresholds={"regular": 1.85})

        actual = run_big5_early_policy(panel, config=Big5EarlyPolicy())
        self.assertEqual(actual["official"]["match_id"].tolist(), expected.match_id.tolist())
        self.assertEqual(actual["official"]["market_key"].tolist(), expected.market_key.tolist())
        self.assertEqual(actual["official"]["match_id"].tolist(), expected_split[0].match_id.tolist())
        self.assertNotIn(1003, actual["eligible"].match_id.tolist())
        self.assertFalse(actual["official"].market_key.str.contains("away_corner").any())
        self.assertEqual(actual["official"]["match_id"].tolist(), [1001])

    def test_live_corner_floor_only_fills_empty_match(self):
        panel = big5_panel()
        panel = filter_eligible_candidates(panel, pool="all_20", min_season_round=5, min_hk=.76)
        panel["score"] = legacy_apply_zpen(panel, "score", .15)
        expected = select_official_picks(
            panel, score_col="score",
            policy=SelectorPolicy(regular_threshold=1.82, min_season_round=5, min_hk=.76,
                                  market_regular_thresholds={"全场客队角球*": 1.55}),
            prepared=True,
        )
        actual = run_big5_live_policy(big5_panel(), config=Big5LivePolicy())
        self.assertEqual(actual["official"]["match_id"].tolist(), expected.match_id.tolist())
        self.assertEqual(actual["official"]["market_key"].tolist(), expected.market_key.tolist())
        self.assertIn((1001, "goal_ft"), list(zip(actual["official"].match_id, actual["official"].market_key)))
        self.assertIn((1002, "away_corner_ft"), list(zip(actual["official"].match_id, actual["official"].market_key)))
        self.assertNotIn(1001, actual["official"].loc[actual["official"].market_key.eq("away_corner_ft"), "match_id"].tolist())

    def test_big5_zpen_wrapper_matches_legacy(self):
        panel = big5_panel().iloc[:2].copy()
        expected = legacy_apply_zpen(panel, "score", .15)
        actual = apply_zpen(panel, "score", .15)
        np.testing.assert_allclose(actual.score, expected)


class AddonPolicyTests(unittest.TestCase):
    def setUp(self):
        self.candidates = [
            {"match_id": "m1", "round_no": 8, "p7": [.04, .04, .04, .10, .12, .33, .33], "b365_h": 1.60, "b365_d": 3.5, "b365_a": 5.0, "ah_line": -1.0, "had_h": 1.50, "lh_mkt": 1.5, "la_mkt": .8},
            {"match_id": "m2", "round_no": 9, "p7": [.34, .10, .04, .10, .10, .20, .12], "b365_h": 2.0, "b365_d": 3.2, "b365_a": 3.8, "ah_line": 0.0, "had_a": 1.70, "lh_mkt": 1.3, "la_mkt": 1.2},
            {"match_id": "m3", "round_no": 10, "p7": [.20, .10, .04, .10, .10, .20, .26], "had_h": 1.40, "had_d": 3.1, "had_a": 5.0, "hhad_h": 3.5, "hhad_d": 3.3, "hhad_a": 1.45, "hhad_goal_line": -1},
        ]

    def test_ww_selection_and_90_minute_settlement(self):
        expected = select_ww_win_dd_v2(self.candidates)
        actual = run_ww_policy(self.candidates)
        self.assertEqual(actual, expected)
        self.assertTrue(actual, "合成 WW 面板应覆盖至少一张现役规则入选票")
        for pick in actual:
            score = (2, 1) if pick["option"] in {"win_home", "dd_home"} else (1, 2)
            direct_won = ((pick["option"] == "win_home" and score[0] > score[1]) or
                          (pick["option"] == "win_away" and score[0] < score[1]) or
                          (pick["option"] == "dd_home" and score[0] - score[1] in (0, 1)) or
                          (pick["option"] == "dd_away" and score[0] - score[1] in (0, -1)))
            settled = settle_ww_pick(pick, score)
            self.assertEqual(settled["result"], "won" if direct_won else "lost")
            self.assertEqual(settled["pnl_u"], round(pick["display_odds"] - 1, 3) if direct_won else -1.0)

    def test_jc_tickets_and_90_minute_settlement(self):
        expected = build_jc_parlays_rule_b(self.candidates)
        actual = run_jc_policy(self.candidates, config=JCPolicy())
        self.assertEqual(actual, expected)
        self.assertTrue(actual, "合成 JC 面板应覆盖至少一张现役规则 B 票")
        for ticket in actual:
            scores = {ticket["legs"][0]["match_id"]: (2, 0), ticket["legs"][1]["match_id"]: (0, 1)}
            settled = settle_jc_ticket(ticket, scores)
            self.assertEqual([leg["match_id"] for leg in settled["legs"]], [leg["match_id"] for leg in ticket["legs"]])
            direct_wins = []
            for leg in ticket["legs"]:
                home, away = scores[leg["match_id"]]
                gd, goal_line, option = home - away, int(leg.get("goal_line") or 0), leg["option"]
                direct_wins.append((option == "had_h" and gd > 0) or (option == "had_a" and gd < 0)
                                   or (option == "hhad_h" and gd + goal_line > 0)
                                   or (option == "hhad_a" and gd + goal_line < 0)
                                   or (option == "double_draw" and (gd == 0 or gd + goal_line == 0)))
            expected_result = "lost" if not all(direct_wins) else "won"
            self.assertEqual(settled["result"], expected_result)
            self.assertEqual(settled["pnl_u"], -1.0 if expected_result == "lost" else round(ticket["combined_odds"] - 1, 3))

    def test_zc_completeness_gate_budget_and_official_result(self):
        probs = [(.55, .25, .20), (.48, .30, .22), (.60, .23, .17), (.44, .32, .24),
                 (.51, .27, .22), (.58, .24, .18), (.47, .31, .22), (.53, .26, .21),
                 (.49, .29, .22), (.56, .25, .19), (.46, .30, .24), (.52, .28, .20),
                 (.57, .24, .19), (.50, .27, .23)]
        cfg = ZCPolicy(rj9_top50_threshold=0.0, sfc14_top50_threshold=0.0)
        actual = run_zc_policy(probs, config=cfg)
        self.assertEqual(actual["rj9"], solve_rj9_multi_rects(probs, cfg.rj9_budget, cfg.rj9_max_slips))
        self.assertEqual(actual["sfc14"], solve_sfc14_rect1(probs, cfg.sfc14_budget))
        with self.assertRaises(ValueError):
            run_zc_policy(probs[:-1], config=cfg)
        blocked = run_zc_policy(probs, config=ZCPolicy(rj9_top50_threshold=1.01, sfc14_top50_threshold=1.01))
        self.assertIsNone(blocked["rj9"])
        self.assertIsNone(blocked["sfc14"])
        self.assertFalse(blocked["rj9_pass"])
        self.assertEqual(settle_zc_match({"selected": ("3", "1")}, "3")["hit"], True)
        self.assertEqual(settle_zc_match({"selected": ("0",)}, "1")["hit"], False)

    def test_common_market_settlement_delegates_90_minute_contract(self):
        pick = {"match_id": "fixture-1", "mcat": "goal", "kind": "total", "side_tag": "over", "exec_line": 2.5, "is_half": False}
        settled = settle_market_rows([pick], {"fixture-1": {"actual_home_score": 2, "actual_away_score": 1}})
        self.assertEqual(settled[0]["unit"], 1.0)
        self.assertEqual(settled[0]["actual_metric_value"], 3)

    def test_open_season_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_no_open_season_leak(["2024-25", "2026-27"], ["2023-24", "2024-25", "2025-26"])
        self.assertEqual(validate_no_open_season_leak(["2024-25"], ["2023-24", "2024-25", "2025-26"]), ("2024-25",))


if __name__ == "__main__":
    unittest.main()



