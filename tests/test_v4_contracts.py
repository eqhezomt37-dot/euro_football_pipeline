"""V4 pure contract tests; no database or model artifacts required."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from infrastructure.contracts import assert_anchor, assert_asof, digest_file, read_frozen_active, read_json, validate_plan

ROOT = Path(__file__).resolve().parents[1]


class V4ContractsTest(unittest.TestCase):
    def setUp(self):
        self.plan = read_json(ROOT / "configs/plans/architecture_screen.json")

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

    def test_track_family_weights_are_validated(self):
        self.plan["tracks"] = {
            "early": {"family_weights": {
                "lgb_reg": 0.25, "xgb_reg": 0.25, "lgb_cls": 0.25,
                "lin_reg": 1 / 12, "cls_bt": 1 / 12, "krr_nys": 1 / 12,
            }},
            "live_j1": {"family_weights": None},
        }
        self.assertEqual(validate_plan(self.plan)[0].id, "champion")

    def test_invalid_track_family_weights_are_rejected(self):
        invalid = [
            {"magic": 1.0}, {"lgb_reg": -0.1}, {"lgb_reg": 0.0},
            {"lgb_reg": float("nan")}, {"lgb_reg": float("inf")},
            {"lgb_reg": True}, {"lgb_reg": "0.25"}, {},
        ]
        for weights in invalid:
            with self.subTest(weights=weights):
                self.plan["tracks"] = {
                    "early": {"family_weights": weights},
                    "live_j1": {"family_weights": None},
                }
                with self.assertRaises(ValueError):
                    validate_plan(self.plan)

    def test_no_automatic_release(self):
        self.plan["mode"] = "production"
        with self.assertRaises(ValueError):
            validate_plan(self.plan)

    def test_legacy_raw_hash_plan_is_rejected(self):
        self.plan["schema"] = 1
        self.plan["active_sha256"] = self.plan.pop("active_semantic_sha256")
        with self.assertRaises(ValueError):
            validate_plan(self.plan)

    def test_frozen_active_formatting(self):
        active = ROOT / "model/registry/deployments/active.json"
        expected, raw_sha = read_frozen_active(active, self.plan["active_semantic_sha256"])
        self.assertEqual(raw_sha, digest_file(active))
        # 真实冻结配置的 LF、CRLF、BOM 和对象键顺序变化均不改变语义身份。
        variants = [
            json.dumps(expected, ensure_ascii=False, indent=2).encode("utf-8"),
            json.dumps(expected, ensure_ascii=False, indent=2).replace("\n", "\r\n").encode("utf-8"),
            json.dumps(expected, ensure_ascii=False, sort_keys=True).encode("utf-8-sig"),
        ]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "active.json"
            raw_hashes = set()
            for raw in variants:
                path.write_bytes(raw)
                parsed, receipt = read_frozen_active(path, self.plan["active_semantic_sha256"])
                self.assertEqual(parsed, expected)
                self.assertEqual(receipt, digest_file(path))
                raw_hashes.add(receipt)
            self.assertEqual(len(raw_hashes), len(variants))

    def test_frozen_active_semantic_change_is_rejected(self):
        active = read_json(ROOT / "model/registry/deployments/active.json")
        active["track_thresholds"]["early"]["regular"] = 1.86
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "active.json"
            path.write_text(json.dumps(active), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "differs from the frozen baseline"):
                read_frozen_active(path, self.plan["active_semantic_sha256"])

    def test_invalid_active_json_is_rejected(self):
        # 重复键与非有限数不能通过语义签名校验。
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "active.json"
            for raw in ('{"a":1,"a":2}', '{"a":NaN}', '[]'):
                path.write_text(raw, encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_frozen_active(path, self.plan["active_semantic_sha256"])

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
