"""V4 manifest 身份、冻结落盘与晋级门禁测试。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from infrastructure.contracts import digest_file, digest_json
from infrastructure.manifest import (
    VERSION_FIELDS,
    build_run_manifest,
    load_strict_yaml,
    validate_artifact_bytes,
    validate_promotion_eligibility,
    validate_reuse_manifest,
    validate_run_manifest,
    write_run_manifest,
)


class V4ManifestTest(unittest.TestCase):
    def make_manifest(self, **changes):
        values = {
            "run_id": "run-001",
            "research_level": "L2",
            "product_id": "early",
            "clock": "early",
            "seed": 17,
            "environment": {"python": "3.x", "platform": "windows"},
            "status": "COMPLETED",
            "versions": {field: f"id-{index}" for index, field in enumerate(VERSION_FIELDS)},
            "artifacts": {"predictions.json": "a" * 64},
            "resources": {"elapsed_seconds": 12.5, "peak_memory_bytes": 1024},
        }
        values.update(changes)
        return build_run_manifest(**values)

    def test_same_shape_or_same_class_name_does_not_certify_finalist(self):
        from dataclasses import dataclass
        from infrastructure.manifest import CHECKS, Finding
        from legacy.m3_finalist_gate import CHECKS as archived_checks

        self.assertEqual(CHECKS, archived_checks)

        @dataclass(frozen=True)
        class Decision:
            product: str
            candidate: str
            verdict: str
            findings: tuple

        fake = Decision("early", "id-6", "PASS", tuple(Finding(c, "PASS", "test") for c in CHECKS))
        with self.assertRaisesRegex(ValueError, "must be a Decision"):
            self.make_manifest(finalist_gate=fake)

    def test_build_write_read_and_semantic_hash(self):
        manifest = self.make_manifest()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.json"
            write_run_manifest(manifest, path)
            parsed = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(validate_run_manifest(parsed), parsed)
            self.assertEqual(parsed["manifest_sha256"], manifest.manifest_sha256)
            lf = json.dumps(parsed, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
            crlf = lf.replace(b"\n", b"\r\n")
            self.assertEqual(digest_json(json.loads(lf)), digest_json(json.loads(crlf)))

    def test_existing_frozen_manifest_cannot_be_overwritten(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.json"
            path.write_text("frozen", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                write_run_manifest(self.make_manifest(), path)
            self.assertEqual(path.read_text(encoding="utf-8"), "frozen")

    def test_yaml_load_returns_canonical_identity(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text("a: 1\nb:\n  - x\n", encoding="utf-8")
            content, sha = load_strict_yaml(path)
            self.assertEqual(content, {"a": 1, "b": ["x"]})
            self.assertEqual(sha, digest_json(content))

    def test_yaml_rejects_duplicate_keys_and_python_tags(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            for raw in ("a: 1\na: 2\n", "!!python/object/apply:os.system ['echo unsafe']\n"):
                path.write_text(raw, encoding="utf-8")
                with self.subTest(raw=raw), self.assertRaises(Exception):
                    load_strict_yaml(path)

    def test_yaml_rejects_non_finite_number(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text("value: .inf\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_strict_yaml(path)

    def test_l1_screen_cannot_be_promoted(self):
        with self.assertRaisesRegex(ValueError, "L0/L1"):
            validate_promotion_eligibility(self.make_manifest(research_level="L1"))

    def test_missing_version_dimension_is_rejected(self):
        versions = {key: f"v-{key}" for key in VERSION_FIELDS if key != "release"}
        with self.assertRaisesRegex(ValueError, "V01–V12"):
            self.make_manifest(versions=versions)

    def test_invalid_research_level_and_status_are_rejected(self):
        for field, value in (("research_level", "L5"), ("status", "DONE")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.make_manifest(**{field: value})

    def test_exposed_2627_tuning_season_cannot_be_promoted(self):
        from infrastructure.manifest import CHECKS, Decision, Finding
        from dataprep.clock import guard_research_season

        template = self.make_manifest()
        gate = Decision(template.product_id, template.versions["model_recipe"], "PASS",
                        tuple(Finding(check, "PASS", "synthetic") for check in CHECKS))
        kwargs = dict(accounting_mode="causal_fixed", finalist_gate=gate)
        # 只改变赛季；不能把错误账本或缺晋级收据造成的拒绝误判为隔离有效。
        validate_promotion_eligibility(self.make_manifest(tuning_seasons=("2025-26",), **kwargs))
        for season in ("2026-27", "2026-2027", "26-2027", "26/27", "2026/27"):
            with self.subTest(season=season):
                guard_research_season(role="read_only_stress", season=season)
                with self.assertRaisesRegex(ValueError, "26/27"):
                    guard_research_season(role="promote", season=season)
                manifest = self.make_manifest(tuning_seasons=(season,), **kwargs)
                with self.assertRaisesRegex(ValueError, "26/27"):
                    validate_promotion_eligibility(manifest)

    def test_incomplete_status_cannot_be_promoted(self):
        with self.assertRaisesRegex(ValueError, "COMPLETED"):
            validate_promotion_eligibility(self.make_manifest(status="RUNNING"))

    def test_reuse_requires_current_complete_identity(self):
        versions = {field: f"id-{index}" for index, field in enumerate(VERSION_FIELDS)}
        versions["code_sha"] = "1" * 40
        opts = {"research_level": "L1", "resources": {"track": "early"}, "versions": versions}
        source = self.make_manifest(**opts, artifacts={"plan.json": "a" * 64, "report.md": "b" * 64})
        expected = self.make_manifest(**opts, status="RUNNING", artifacts={"plan.json": "a" * 64})
        outputs = {Path("report.md"): "b" * 64}
        self.assertEqual(validate_reuse_manifest(source.to_dict(), expected, outputs)["run_id"], "run-001")
        cases = (
            (self.make_manifest(**{**opts, "versions": {**versions, "code_sha": "1" * 40 + "+DIRTY"}},
                                artifacts=expected.artifacts), "clean"),
            (self.make_manifest(**{**opts, "versions": {**versions, "policy": "different"}},
                                artifacts=expected.artifacts), "policy"),
            (self.make_manifest(**{**opts, "environment": {"platform": "different"}},
                                artifacts=expected.artifacts), "environment"),
            (self.make_manifest(**opts, artifacts={"plan.json": "c" * 64}), "artifact paths"),
        )
        for value, error in cases:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                validate_reuse_manifest(source.to_dict(), value, outputs)
        terminal = self.make_manifest(**opts, status="CANCELLED", artifacts=source.artifacts)
        with self.assertRaisesRegex(ValueError, "COMPLETED"):
            validate_reuse_manifest(terminal.to_dict(), expected, outputs)

    def test_artifact_bytes_not_presence_or_size(self):
        with TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "test.bin"
            artifact.write_bytes(b"old")
            original = digest_file(artifact)
            validate_artifact_bytes(artifact, original)
            artifact.write_bytes(b"new")
            with self.assertRaisesRegex(ValueError, "changed artifact"):
                validate_artifact_bytes(artifact, original)
            artifact.unlink()
            with self.assertRaisesRegex(ValueError, "missing or changed artifact"):
                validate_artifact_bytes(artifact, original)


if __name__ == "__main__":
    unittest.main()
