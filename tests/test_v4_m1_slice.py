"""M1 合成验收：不访问数据库、模型包或生产档案。"""
import math
import unittest
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from infrastructure.contracts import CandidateKey
from infrastructure.eval_protocol import count_distribution_metrics, coverage_funnel


class ContractsTests(unittest.TestCase):
    def setUp(self):
        t = datetime(2025, 1, 1, 19, tzinfo=timezone(timedelta(hours=8)))
        self.quote = dict(fixture_id=np.int64(3308019339), decision_at=t,
                          available_at=t, kickoff_at=t + timedelta(minutes=20),
                          clock="early", market="goal_total", period="full",
                          direction="over", target="match", line=2.25)

    def key(self, **overrides):
        return CandidateKey.from_quote(**(self.quote | overrides))

    def test_int64_utc_and_exact_line_identity(self):
        k = self.key()
        self.assertEqual(k.fixture_id, 3308019339)
        self.assertEqual(k.decision_at.isoformat(), "2025-01-01T11:00:00+00:00")
        self.assertEqual(k.line_quarters, 9)
        self.assertEqual(self.key(line=np.float32(-.25)).line_quarters, -1)
        self.assertNotEqual(self.key(line=None), self.key(line=0))
        self.assertNotEqual(self.key(period="half"), k)
        self.assertNotEqual(self.key(clock="live"), k)

    def test_bad_times_and_lossy_keys(self):
        for invalid in (
            {"available_at": self.quote["decision_at"] + timedelta(seconds=1)},
            {"decision_at": self.quote["kickoff_at"]},
            {"available_at": self.quote["decision_at"].replace(tzinfo=None)},
            {"fixture_id": -986947957}, {"fixture_id": 3308019339.0},
            {"line": 2.24}, {"line": float("nan")}, {"line": float("inf")},
            {"line": Decimal("2.25000000000000000000000000001")},
        ):
            with self.subTest(invalid=repr(invalid)), self.assertRaises(ValueError):
                self.key(**invalid)

    def test_asof_checks_absolute_instants_at_dst_fold(self):
        berlin = ZoneInfo("Europe/Berlin")
        decision = datetime(2025, 10, 26, 2, 45, tzinfo=berlin, fold=0)
        late = datetime(2025, 10, 26, 2, 15, tzinfo=berlin, fold=1)
        kickoff = datetime(2025, 10, 26, 3, 0, tzinfo=berlin)
        with self.assertRaisesRegex(ValueError, "point-in-time"):
            self.key(available_at=late, decision_at=decision, kickoff_at=kickoff)


class EvaluationTests(unittest.TestCase):
    def test_distribution_metrics_by_hand(self):
        out = count_distribution_metrics([[.25, .50, .25], [0, 1, 0]], [0, 1])
        self.assertAlmostEqual(out["nll"], -math.log(.25) / 2)
        self.assertAlmostEqual(out["mae"], .5)
        self.assertAlmostEqual(out["bias"], .5)
        self.assertAlmostEqual(out["crps"], (.75**2 + .25**2) / 2)

    def test_bad_mass_and_outside_support(self):
        for mass, target in (([[.2, .2]], [0]), ([[1, 0]], [2]), ([[1, 0]], [.5]),
                             ([[float("nan"), 0]], [0])):
            with self.subTest(mass=mass, target=target), self.assertRaises(ValueError):
                count_distribution_metrics(mass, target)

    def test_per_100_uses_opportunities(self):
        r = coverage_funnel({"m1", "m2", "m3", "m4"}, {"quote": {"m1", "m2"}, "picked": {"m2"}})
        self.assertEqual(r["stages"]["picked"], {"count": 1, "per_100_eligible": 25})
        self.assertEqual(coverage_funnel(set(), {})["status"], "INSUFFICIENT_EVIDENCE")
        with self.assertRaises(ValueError):
            coverage_funnel({"m1", "m2"}, {"quote": {"m1"}, "picked": {"m2"}})
        with self.assertRaises(ValueError):
            coverage_funnel(set(), {"picked": {"m2"}})


class ProductBoundaryTests(unittest.TestCase):
    def test_both_big5_lanes_keep_exact_water_floor(self):
        from test_v4_policy import big5_panel
        from products.policy import Big5EarlyPolicy, Big5LivePolicy, run_big5_early_policy, run_big5_live_policy

        legal = big5_panel().iloc[0].to_dict() | {"hk_odds": .76, "score": 2.0}
        invalid = [
            legal | {"hk_odds": float("nan"), "score": 9.0, "line": 3.0},
            legal | {"hk_odds": np.nextafter(.76, 0), "score": 9.0, "line": 3.5},
            legal | {"round_no": None, "score": 9.0, "line": 4.0},
            legal | {"score": float("nan"), "line": 4.5},
        ]
        for run, cfg in ((run_big5_early_policy, Big5EarlyPolicy(zpen_gamma=0)),
                         (run_big5_live_policy, Big5LivePolicy(zpen_gamma=0))):
            actual = run(pd.DataFrame([*invalid, legal]), config=cfg)
            self.assertEqual(actual["official"]["line"].tolist(), [2.5])

    def test_zc_missing_probability_does_not_block_rj9(self):
        from products.policy import ZCPolicy, run_zc_policy

        partial = [(0.7, .2, .1)] * 12 + [None, None]
        out = run_zc_policy(partial, config=ZCPolicy(rj9_top50_threshold=0))
        self.assertEqual((out["rj9_reason"], out["sfc14_reason"]), ("issued", "missing_data"))
        self.assertTrue(set(out["rj9"]["selected_indices"]) <= set(range(12)))
        self.assertEqual(run_zc_policy([None] * 14)["rj9_reason"], "missing_data")

    def test_rj9_uses_locked_gate_type(self):
        from products.policy import ZCPolicy, run_zc_policy

        probs = [(0.7, .2, .1)] * 14
        with patch("model.pipelines.predict_addons.solve_rj9_rect1", return_value={"h0": .30}), patch(
            "model.pipelines.predict_addons.solve_rj9_multi_rects", return_value={"p_pred": .40}
        ):
            out = run_zc_policy(probs, config=ZCPolicy(rj9_gate="single_ticket_h0", rj9_top50_threshold=.35))
            self.assertEqual(out["rj9_reason"], "below_threshold")
            self.assertEqual((out["rj9_gate_type"], out["rj9_gate_value"]), ("single_ticket_h0", .30))
            out = run_zc_policy(probs, config=ZCPolicy(rj9_top50_threshold=.35))
            self.assertEqual(out["rj9_reason"], "issued")

    def test_zc_official_cancel_and_missing_prize(self):
        from products.policy import settle_zc_issue

        outcomes = ["*"] + ["3"] * 13
        nine = {"selected_indices": list(range(9)), "slips": [{"selections": [["3", "1"]] + [["3"]] * 8}]}
        fourteen = {"selections": [["3", "1"], ["3", "0"]] + [["3"]] * 12}
        st = settle_zc_issue(outcomes, nine, fourteen, rj9_amount=100, sfc_first_amount=1000)
        self.assertEqual((st["rj9_hits"], st["sfc_first_hits"], st["sfc_second_hits"]), (2, 2, 2))
        self.assertEqual(st["rj9_payout_yuan"], 200)
        self.assertIsNone(st["sfc_payout_yuan"])
        pending = settle_zc_issue([None] + outcomes[1:], nine, fourteen)
        self.assertFalse(pending["official"])
        self.assertEqual(pending["settled_matches"], 13)

    def test_jc_loss_remains_settled_with_one_pending_leg(self):
        from products.policy import settle_jc_ticket

        ticket = {"combined_odds": 2.50,
                  "legs": [{"match_id": "a", "option": "had_h"},
                           {"match_id": "b", "option": "had_h"}]}
        self.assertIsNone(settle_jc_ticket(ticket, {"a": (1, 0)})["pnl_u"])
        self.assertEqual(settle_jc_ticket(ticket, {"a": (0, 1)})["pnl_u"], -1.0)
