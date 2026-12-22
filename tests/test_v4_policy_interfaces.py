"""M1.05 策略接口合成合同，不代替真实生产 A/A。"""
from copy import deepcopy
from dataclasses import replace
from datetime import date
from pathlib import Path
import unittest

import pandas as pd

from model.core.postprocess import apply_zpen
from model.core.selector import SelectorPolicy, bet_keys, select_official_picks
from infrastructure.contracts import read_json
from products.policy import (
    Big5EarlyPolicy, Big5LivePolicy, ZCPolicy,
    run_big5_early_policy, run_big5_live_policy, run_jc_policy,
    run_ww_policy, run_zc_policy,
)


def goal_market(match_id, score, *, half=False, hk=.80):
    """合成已标准化盘口；早临输入只共用结构，不能共用评分时点。"""
    return {
        "match_id": match_id, "round_no": 5, "hk_odds": hk,
        "season": "2024-25", "is_star": 0, "price_origin": "observed",
        "market": "半场大小球" if half else "全场大小球",
        "market_key": "goal_line_half" if half else "goal_line",
        "mcat": "goal", "kind": "total", "is_half": int(half),
        "side_tag": "over", "line": 1.0 if half else 2.5, "score": score,
    }


class Big5ScoreInterfaces(unittest.TestCase):
    def test_early_and_live_masks_follow_candidate_keys_not_dataframe_offsets(self):
        frame = pd.DataFrame([
            goal_market(3308019339, 1.96),
            {**goal_market(3308019340, 2.1), "mcat": "corner", "kind": "team_total",
             "is_star": 1, "price_origin": "model_derived",
             "market_key": "away_corner_ft", "market": "全场客队角球*"},
            goal_market(3308019341, 1.93),
        ], index=[40, 5, 87]).iloc[[2, 0, 1]]
        for fn, expected in ((run_big5_early_policy, {3308019339, 3308019341}),
                             (run_big5_live_policy, {3308019339, 3308019340, 3308019341})):
            with self.subTest(lane=fn.__name__):
                picked = fn(frame)["official"]
                self.assertEqual(set(picked.match_id), expected)
                self.assertEqual(bet_keys(picked).tolist(),
                                 bet_keys(fn(frame.reset_index(drop=True))["official"]).tolist())

    def test_raw_score_uses_filtered_out_peer_before_eligibility(self):
        """低水半场仍参与同批 zpen，即使它不会进入最终候选。"""
        for run, cfg, full, half, adjusted in (
            (run_big5_early_policy, Big5EarlyPolicy(), 2.0, 1.4, 1.82),
            (run_big5_live_policy, Big5LivePolicy(), 1.85, 1.3, 1.7675),
        ):
            with self.subTest(lane=run.__name__):
                panel = pd.DataFrame([
                    goal_market(3308019339, full),
                    goal_market(3308019339, half, half=True, hk=.75),
                ])
                result = run(panel, config=cfg)
                self.assertEqual(len(result["eligible"]), 1)
                self.assertAlmostEqual(result["eligible"].iloc[0]["score"], adjusted)
                self.assertTrue(result["official"].empty)

    def test_serving_policy_score_is_not_penalized_again(self):
        """模型包输出的 score_policy 已含 zpen，V4 wrapper 应保持其原值。"""
        panel = pd.DataFrame([
            goal_market(3308019339, 9.0),
            goal_market(3308019339, 1.0, half=True),
        ])
        panel["score_policy"] = [1.82, 1.40]
        result = run_big5_early_policy(panel, score_col="score_policy")
        self.assertAlmostEqual(result["eligible"].iloc[0]["score_policy"], 1.82)
        self.assertTrue(result["official"].empty)

    def test_raw_peer_order_matters(self):
        """对侧时段即使水位不达标，也参与现役评分阶段的惩罚。"""
        for run, cfg, full, half, adjusted in (
            (run_big5_early_policy, Big5EarlyPolicy(), 2.0, 1.4, 1.82),
            (run_big5_live_policy, Big5LivePolicy(), 1.95, 1.0, 1.8075),
        ):
            with self.subTest(lane=run.__name__):
                panel = pd.DataFrame([goal_market(3308019339, full),
                                      goal_market(3308019339, half, half=True, hk=.75)])
                frozen_sd = {("goal", "total", 0): 1., ("goal", "total", 1): 1.}
                scored = panel.assign(score_policy=apply_zpen(
                    panel, "score", gamma=cfg.zpen_gamma, grp_sd_map=frozen_sd,
                ))
                self.assertAlmostEqual(scored.iloc[0]["score_policy"], adjusted)
                filtered = panel.loc[panel.hk_odds >= .76]
                self.assertGreaterEqual(float(apply_zpen(
                    filtered, "score", gamma=cfg.zpen_gamma, grp_sd_map=frozen_sd,
                )[0]), cfg.threshold)
                # 结果阶段关闭重复惩罚：这里只验证显式桥接，不认证默认 wrapper。
                result = run(scored, score_col="score_policy", config=replace(cfg, zpen_gamma=0))
                self.assertTrue(result["official"].empty)
                self.assertAlmostEqual(result["eligible"].iloc[0]["score_policy"], adjusted)

    def test_frozen_policy_score_drives_selection(self):
        for run, cfg, post in (
            (run_big5_early_policy, Big5EarlyPolicy(), 1.86),
            (run_big5_live_policy, Big5LivePolicy(), 1.83),
        ):
            with self.subTest(lane=run.__name__):
                panel = pd.DataFrame([goal_market(3308019339, 1.0), goal_market(3308019339, 2.4, half=True)])
                panel["score_policy"] = [post, 1.20]
                before = panel.copy(deep=True)
                result = run(panel, score_col="score_policy", config=replace(cfg, zpen_gamma=0))
                self.assertEqual(bet_keys(result["official"]).tolist(), ["3308019339|goal_line|over|2.500"])
                self.assertEqual(result["official"]["score"].tolist(), [post])
                pd.testing.assert_frame_equal(panel, before)

    def test_live_market_floor_from_frozen_config(self):
        """真实配置以 market 中文名定义补漏，不是 market_key。"""
        path = Path(__file__).resolve().parents[1] / "model/registry/deployments/active.json"
        active = read_json(path)
        early = SelectorPolicy.from_config(active, track="early")
        live = SelectorPolicy.from_config(active, track="live")
        panel = pd.DataFrame([
            goal_market(3308019339, 1.92),
            {**goal_market(3308019339, 1.60), "market": "全场客队角球*", "market_key": "away_corner_ft",
             "mcat": "corner", "kind": "team_total", "is_star": 1, "price_origin": "model_derived"},
            {**goal_market(3308019340, 1.60), "market": "全场客队角球*", "market_key": "away_corner_ft",
             "mcat": "corner", "kind": "team_total", "is_star": 1, "price_origin": "model_derived"},
        ])
        self.assertEqual(bet_keys(select_official_picks(panel, score_col="score", policy=early)).tolist(),
                         ["3308019339|goal_line|over|2.500"])
        self.assertEqual(bet_keys(select_official_picks(panel, score_col="score", policy=live)).tolist(),
                         ["3308019339|goal_line|over|2.500", "3308019340|away_corner_ft|over|2.500"])

    def test_v4_live_corner_floor_uses_market_name_and_empty_match(self):
        """临场客角只在同场无正式单时按冻结配置的市场名补漏。"""
        panel = pd.DataFrame([
            goal_market(3308019339, 1.90),
            {**goal_market(3308019339, 1.60), "market": "全场客队角球*", "market_key": "away_corner_ft",
             "mcat": "corner", "kind": "team_total", "is_star": 1, "price_origin": "model_derived"},
            {**goal_market(3308019340, 1.60), "market": "全场客队角球*", "market_key": "away_corner_ft",
             "mcat": "corner", "kind": "team_total", "is_star": 1, "price_origin": "model_derived"},
            {**goal_market(3308019341, 1.60, half=True), "market": "半场客队角球*",
             "market_key": "away_corner_h1", "mcat": "corner", "kind": "team_total",
             "is_star": 1, "price_origin": "model_derived"},
            {**goal_market(3308019342, 1.60, half=True), "market": "半场主队角球*",
             "market_key": "home_corner_h1", "mcat": "corner", "kind": "team_total",
             "is_star": 1, "price_origin": "model_derived"},
        ])
        result = run_big5_live_policy(panel)
        self.assertEqual(
            bet_keys(result["official"]).tolist(),
            ["3308019339|goal_line|over|2.500",
             "3308019340|away_corner_ft|over|2.500",
             "3308019341|away_corner_h1|over|1.000"],
        )


class AddonInterfaces(unittest.TestCase):
    def test_jc_and_ww_keep_independent_quotes(self):
        """同一场可以入两线；去掉一家报价不应抹掉另一线票面。"""
        common = {"round_no": 5, "p7": [.04, .04, .04, .10, .12, .33, .33],
                  "b365_h": 1.60, "b365_d": 3.5, "b365_a": 5.0, "ah_line": -1.0}
        candidates = [{"match_id": str(mid), "had_h": h, **common}
                      for mid, h in [(3308019339, 1.60), (3308019340, 1.50)]]
        before = deepcopy(candidates)
        ww, jc = run_ww_policy(candidates), run_jc_policy(candidates)
        self.assertEqual([p["match_id"] for p in ww], ["3308019339", "3308019340"])
        self.assertEqual(len(jc), 1)
        self.assertEqual([leg["option"] for leg in jc[0]["legs"]], ["had_h", "had_h"])
        self.assertEqual(jc[0]["combined_odds"], 2.4)
        missing_jc = [{**c, "had_h": None} for c in candidates]
        missing_ww = [{**c, "b365_h": None} for c in candidates]
        self.assertEqual(run_jc_policy(missing_jc), [])
        self.assertEqual(run_ww_policy(missing_jc), ww)
        self.assertEqual(run_ww_policy(missing_ww), [])
        self.assertEqual(run_jc_policy(missing_ww), jc)
        self.assertEqual(candidates, before)

    def test_zc_golden_window_and_track_budgets(self):
        """统一期次不代表任9和任14共享资格或预算。"""
        p = [(.70, .20, .10)] * 14
        cfg = ZCPolicy(rj9_budget=2, sfc14_budget=4, rj9_top50_threshold=0., sfc14_top50_threshold=0.)
        off = run_zc_policy(p, as_of_bjt=date(2026, 9, 14), config=cfg)
        self.assertEqual((off["status"], off["rj9"], off["sfc14"]), ("off_season", None, None))
        on = run_zc_policy(p, as_of_bjt=date(2026, 9, 15), config=cfg)
        self.assertEqual(on["rj9"]["stake_yuan"], 2)
        self.assertEqual(on["rj9"]["selected_indices"], list(range(9)))
        self.assertEqual(on["sfc14"]["stake_yuan"], 4)
        self.assertEqual(len(on["sfc14"]["selections"]), 14)


if __name__ == "__main__":
    unittest.main()
