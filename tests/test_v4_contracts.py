"""V4 pure contract tests; no database or model artifacts required."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import unittest

from v4.contracts import assert_anchor, assert_asof, read_json, validate_plan

ROOT = Path(__file__).resolve().parents[1]


class V4ContractsTest(unittest.TestCase):
    def setUp(self):
        self.plan = read_json(ROOT / "v4/plans/architecture_screen.json")

    def test_default_plan(self):
        self.assertEqual(validate_plan(self.plan)[0].id, "champion")

    def test_no_reference_in_dev(self):
        self.plan["dev_seasons"].append("2026-27")
        with self.assertRaises(ValueError):
            validate_plan(self.plan)

    def test_unknown_family_fails(self):
        self.plan["arms"][1]["families"] = ["magic"]
        with self.assertRaises(ValueError):
            validate_plan(self.plan)

    def test_no_automatic_release(self):
        self.plan["mode"] = "production"
        with self.assertRaises(ValueError):
            validate_plan(self.plan)

    def test_time_boundary(self):
        t = datetime(2026, 12, 15, 10, tzinfo=timezone.utc)
        assert_asof(available_at=t, decision_at=t, kickoff_at=t + timedelta(minutes=20))
        with self.assertRaises(ValueError):
            assert_asof(available_at=t + timedelta(seconds=1), decision_at=t, kickoff_at=t + timedelta(minutes=20))
        with self.assertRaises(ValueError):
            assert_asof(available_at=t, decision_at=t, kickoff_at=t)

    def test_early_anchor_cannot_be_788(self):
        expected = self.plan["anchors"]["early"]
        assert_anchor(expected, expected)
        with self.assertRaises(ValueError):
            assert_anchor({**expected, "picks": 788}, expected)
