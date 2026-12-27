from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from scripts import eval_benchmark
from infrastructure.eval_protocol import (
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


class HandCalculatedEvalTests(unittest.TestCase):
    @staticmethod
    def _picks():
        # 台账手算见 20261220_m101_formula_dict.md。大 ID 确保 Windows 不经 int32。
        return pd.DataFrame({
            "match_id": np.arange(3_000_000_001, 3_000_000_009, dtype=np.int64),
            "season": ["2023-24"] * 3 + ["2024-25"] * 2 + ["2025-26"] * 2 + ["2026-27"],
            "kickoff_utc": pd.to_datetime([
                "2023-08-05T20:00Z", "2023-08-06T03:59Z", "2023-08-07T04:00Z",
                "2024-08-11T17:00Z", "2024-08-12T01:00Z", "2025-08-16T17:00Z",
                "2025-08-21T17:00Z", "2026-08-22T17:00Z",
            ], utc=True),
            "sales_day": ["2023-08-05", "2023-08-05", "2023-08-07", "2024-08-11",
                          "2024-08-11", "2025-08-16", "2025-08-21", "2026-08-22"],
            "sales_week": ["2023-W31", "2023-W31", "2023-W32", "2024-W32",
                           "2024-W32", "2025-W33", "2025-W34", "2026-W34"],
            "mcat": ["goal", "corner", "card", "goal", "corner", "card", "goal", "goal"],
            "market_key": ["total", "corner_total", "card_total", "total",
                           "corner_total", "card_total", "total", "total"],
            "side_tag": ["over"] * 8,
            "line": [2.5, 10.25, 3.5, 2.5, 9.75, 4.0, 2.5, 2.5],
            "price_origin": ["observed", "model_derived"] + ["observed"] * 6,
            "unit": [1.0, -0.5, -1.0, -1.0, 0.5, 0.0, 1.0, -1.0],
            "hk_odds": [0.8, 0.9, 0.9, 0.9, 0.76, 0.9, 0.9, 0.95],
        })

    def test_std15_against_hand_ledger(self):
        picks = self._picks().iloc[::-1]  # 输入倒序，回撤及连黑仍须按时间计算。
        details = evaluate_15col_bridge(
            picks, active_weeks=14,
            season_weeks={"2023-24": 5, "2024-25": 4, "2025-26": 5, "2026-27": 4},
        )
        self.assertEqual(eval_benchmark._std15_values("手算", details), [
            "手算", "7", "0.50", "42.9% / 28.6% / 28.6%",
            "球 42.9% / 角 28.6% / 牌 28.6%", "57.14%", "50.00%", "+0.000",
            "1.500", "-0.420", "1.620", "-6.00%", "3", "2", "-1.000",
        ])
        self.assertEqual((details["wins"], details["losses"], details["pushes"]), (3, 3, 1))
        self.assertEqual(details["season_metrics"]["2023-24"]["weekly_picks"], 0.60)
        self.assertEqual(details["season_metrics"]["2024-25"]["pure_unit"], -0.5)
        self.assertEqual(details["season_metrics"]["2025-26"]["win_rate_no_push"], 100.0)
        self.assertEqual(details["reference_26_27"]["picks"], 1)

    def test_day_net_and_water_losing_days_have_separate_ledgers(self):
        picks = self._picks().iloc[:2].copy()
        # 同日 +1 - 0.5 得 0.5u，但实水 0.49 - 0.5 = -0.01u；逐注不计算日回撤。
        picks.loc[picks.index[0], "hk_odds"] = 0.49
        details = eval_benchmark.risk_metrics(picks, active_weeks=3)
        self.assertEqual(details["pure_unit_dd"], 0.0)
        self.assertEqual(details["max_dd_u"], 0.01)
        self.assertEqual((details["max_losing_days"], details["water_max_losing_days"]), (0, 1))
        self.assertEqual(details["max_losing_streak"], 1)
        self.assertEqual(details["unbeaten_rate"], 50.0)

    def test_category_origin_and_added_removed_hand_counts(self):
        picks = self._picks()
        weeks = {"2023-24": 5, "2024-25": 4, "2025-26": 5, "2026-27": 4}
        slices = {(row["origin"], row["mcat"]): row for row in eval_benchmark.slice_report(picks, 14, weeks)}
        self.assertEqual(len(slices), 9)
        self.assertEqual(
            [[slices[o, m]["picks"] for m in ("goal", "corner", "card")]
             for o in ("observed", "derived", "all")],
            [[3, 1, 2], [0, 1, 0], [3, 2, 2]],
        )
        self.assertEqual(slices["derived", "corner"]["pure_unit"], -0.5)
        self.assertEqual(slices["observed", "corner"]["pnl_u"], 0.38)
        self.assertEqual(slices["all", "corner"]["weekly_picks"], 0.14)

        # 同场换方向只改变合同，不能算作新增比赛覆盖；参考季变动不混入 Dev 红黑走。
        candidate = picks.drop(index=[2, 7]).copy()
        candidate.loc[0, ["side_tag", "unit"]] = ["under", -1.0]
        added = picks.loc[[5]].copy()
        added.loc[5, "match_id"] = np.int64(3_000_000_099)
        candidate = pd.concat([candidate, added])
        self.assertEqual(eval_benchmark.diff_rbp(picks, candidate), "+0红/1黑/1走(0.0%) -1红/1黑/0走(50.0%)")

    def test_season_drift_uses_unique_opportunities_not_candidate_rows(self):
        picks = self._picks()
        opportunities = []
        for i, (season, group) in enumerate(picks.groupby("season", sort=True)):
            missing_picks = pd.DataFrame({
                "season": [season] * (4 - len(group)),
                "match_id": np.int64(3_000_001_000 + 10 * i) + np.arange(4 - len(group), dtype=np.int64),
            })
            opportunities.extend([group[["season", "match_id"]], missing_picks])
        r5 = pd.concat(opportunities)
        r5 = pd.concat([r5, r5])  # 任意重复候选行不能改变分母。
        report = eval_benchmark.season_drift(r5, picks, {})
        self.assertEqual([row["effective_matches_r5_plus"] for row in report["seasons"].values()], [4] * 4)
        self.assertEqual([row["pick_rate_pct"] for row in report["seasons"].values()], [75.0, 50.0, 50.0, 25.0])
        self.assertEqual(report["dev_avg_pick_rate_pct"], 58.33)
        self.assertEqual(report["reference_drop_pct"], 57.14)
        self.assertTrue(report["alert"])

    def test_rank_ic_tied_scores_and_top_k_row_order(self):
        # 前两行入 Top-2；并列时保留输入顺序。该数值原语不提供同场去重。
        result = score_diagnostics([3, 2, 2, 0], [1, -1, 0, -0.5], top_ks=(1, 2, 4))
        self.assertAlmostEqual(result["spearman_rank_ic"], 3 / np.sqrt(22.5))
        self.assertEqual(result["top_k_mean"], {1: 1.0, 2: 0.0, 4: -0.125})
        self.assertTrue(np.isnan(score_diagnostics([1], [0], top_ks=(1,))["spearman_rank_ic"]))
        with self.assertRaises(ValueError):
            score_diagnostics([3, 2], [1, -1], top_ks=(3,))

    def test_strict_n_same_matches_top_k_uses_shared_selector(self):
        from model.core.selector import SelectorPolicy, select_official_variants

        data = self._picks().iloc[[0, 0, 1, 2, 7]].reset_index(drop=True)
        data["pair_id"] = ["z", "a", "b", "c", "d"]
        data["left"] = [4.0, 4.0, 3.0, 1.0, 0.5]
        data["right"] = [3.0, 4.0, 0.0, 2.0, 0.1]
        selected = select_official_variants(
            data, [("left", "left", frozenset()), ("right", "right", frozenset())],
            policy=SelectorPolicy(match_cap=1), prepared=True, topk_dev_ref={"dev": 2, "ref": 1},
        )
        # 同场并列由 pair_id 定序；两臂都取同量但可以各自选不同比赛。
        self.assertEqual(selected["left"]["pair_id"].tolist(), ["a", "b", "d"])
        self.assertEqual(selected["right"]["pair_id"].tolist(), ["a", "c", "d"])
        for part in selected.values():
            self.assertTrue(part["match_id"].is_unique)

    def test_binary_probability_scores_hand_buckets_and_edges(self):
        import math

        metrics = probability_diagnostics([0, 0.25, 0.5, 0.75, 1], [1, 1, 0, 0, 1], bins=2)
        self.assertAlmostEqual(metrics["brier"], 0.475)
        self.assertAlmostEqual(metrics["log_loss"], -(
            math.log(1e-15) + math.log(0.25) + math.log(0.5) + math.log(0.25) + math.log1p(-1e-15)
        ) / 5)
        self.assertAlmostEqual(metrics["ece"], 0.60)

    def test_integer_mass_hand_scores_with_opposite_signed_errors(self):
        from math import log

        from infrastructure.eval_protocol import count_distribution_metrics

        metrics = count_distribution_metrics([[0.25, 0.5, 0.25], [0.5, 0.25, 0.25]], [0, 2])
        self.assertAlmostEqual(metrics["nll"], log(4))
        self.assertAlmostEqual(metrics["mae"], 1.125)
        self.assertAlmostEqual(metrics["bias"], -0.125)
        self.assertAlmostEqual(metrics["crps"], 0.71875)
        for mass, result in (([[0.25, 0.5]], [0]), ([[0.25, 0.75]], [2]), ([[0.25, 0.75]], [0.5])):
            with self.subTest(mass=mass, result=result), self.assertRaises(ValueError):
                count_distribution_metrics(mass, result)

    def test_coverage_funnel_on_four_legal_keys(self):
        from infrastructure.eval_protocol import coverage_funnel

        a, b, c, d = (np.int64(3_000_000_001 + i) for i in range(4))
        metrics = coverage_funnel({a, b, c, d}, {"quality": {a, b, c}, "score": {a, c}, "selected": {c}})
        self.assertEqual(metrics, {"status": "OK", "eligible": 4, "stages": {
            "quality": {"count": 3, "per_100_eligible": 75.0},
            "score": {"count": 2, "per_100_eligible": 50.0},
            "selected": {"count": 1, "per_100_eligible": 25.0},
        }})
        self.assertEqual(coverage_funnel(set(), {"selected": set()})["status"], "INSUFFICIENT_EVIDENCE")
        with self.assertRaises(ValueError):
            coverage_funnel({a, b, c, d}, {"quality": {a, b, c}, "selected": {d}})

    def test_paired_block_statistic_weights_rows_not_days(self):
        result = paired_block_bootstrap(
            ["d1", "d1", "d1", "d2"], [0.0] * 4, [0.0, 0.0, 0.0, 4.0],
            n_resamples=100, seed=42,
        )
        # 四种等概率日块组合均值为 0 / 1 / 1 / 4；原样本逐行均值为 1，不是等日均值 2。
        self.assertEqual((result["difference_mean"], result["ci_low"], result["ci_high"]), (1.0, 0.0, 4.0))

    def test_five_state_ordered_rps_golden_and_invalid_rejection(self):
        from scripts import eval_m3_batch4 as batch4_eval

        eye = np.eye(5)
        self.assertEqual(batch4_eval.ordered_rps(eye, batch4_eval.ev.STATES), 0.0)
        self.assertEqual(batch4_eval.ordered_rps(eye[[4]], [-1]), 1.0)
        self.assertEqual(batch4_eval.ordered_rps(eye[[1]], [-1]), 0.25)
        with self.assertRaises(ValueError):
            batch4_eval.ordered_rps([[1, 1, 0, 0, 0]], [-1])
        with self.assertRaises(ValueError):
            batch4_eval.ordered_rps(eye[:1], [0.2])



if __name__ == "__main__":
    unittest.main()
