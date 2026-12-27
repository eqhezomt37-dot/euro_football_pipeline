"""冻结资产的只读预检；仅用占位字节模拟文件，不声称验证 Parquet。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import unittest
import pytest
from contextlib import redirect_stdout
from io import StringIO

from infrastructure.assets import baseline_oof_paths
from infrastructure.assets import inspect_assets
from infrastructure.contracts import digest_file, read_json

ROOT = Path(__file__).resolve().parents[1]


class V4AssetsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.active = read_json(ROOT / "model/registry/deployments/active.json")
        self.tracks = ("early", "live_j1")

    def _write(self, path, raw):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return digest_file(path)

    def _fixtures(self, tracks=None, windows=("w01", "w02")):
        tracks = self.tracks if tracks is None else tracks
        for section, roles in (("packages", ("prod", "prod_live", "rollback_target")),
                               ("addons", ("ww_win_dd", "jc_big5_2x1", "zc_leadgen"))):
            for role in roles:
                entry = self.active[section][role]
                entry["package_sha256"] = self._write(self.root / entry["package_path"], role.encode())
        for track in tracks:
            base, model, dataset = baseline_oof_paths(track, self.root)
            self._write(dataset, b"dataset fixture")
            for window in windows:
                folder = base / model / window
                meta = {"schema_ver": 2, "generation_id": window, "model_name": model,
                        "window_id": window, "data_snapshot_sha": track + "-data",
                        "protocol_sha": "protocol", "train_cutoff_utc": "2025-01-01T00:00:00Z",
                        "components": [{"views": ["L6d"], "weight": 1}], "views": ["L6d"],
                        "cal_rounds": 3, "fit_count": 1, "valid_row_count": 2, "cal_row_count": 1}
                for name in ("valid_raw", "cal_tail_raw"):
                    meta[name + "_sha256"] = self._write(folder / (name + ".parquet"), name.encode())
                self._write(folder / "metadata.json", json.dumps(meta).encode())

    def _report(self, verify=False):
        return inspect_assets(self.root, self.active, self.tracks, 2, verify_hashes=verify)

    def _meta(self, track="early", window="w01"):
        base, model, _ = baseline_oof_paths(track, self.root)
        return base / model / window / "metadata.json"

    def test_frozen_baseline_paths(self):
        expected = {
            "early": ("research/experiments/EXP-V33-CLEAN-REBASE/raw_oof_early",
                      "CLEAN_EARLY_1900", "model/artifacts/datasets/big5_v32_early1900_dataset.parquet"),
            "live_j1": ("research/experiments/EXP-V33-ODDS-SHIFT/raw_oof_j1",
                        "J1_CLOSING_on_CLOSING", "model/artifacts/datasets/big5_v32_dataset.parquet"),
        }
        for track, (directory, name, dataset) in expected.items():
            self.assertEqual(baseline_oof_paths(track, self.root),
                             (self.root / directory, name, self.root / dataset))
        with self.assertRaises(ValueError):
            baseline_oof_paths("live", self.root)

    def test_empty_workspace_blocked(self):
        report = self._report()
        self.assertEqual(report["status"], "BLOCKED")
        self.assertEqual([row["window_count"] for row in report["tracks"]], [0, 0])
        self.assertEqual(len(report["packages"]), 6)
        self.assertTrue(all(row["status"] == "MISSING" for row in report["packages"]))
        self.assertFalse(list(self.root.iterdir()))

    def test_presence_and_hash_prechecks_are_read_only(self):
        self._fixtures()
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        presence = self._report()
        self.assertEqual(presence["status"], "PRESENCE_PRECHECK_ONLY")
        self.assertNotIn("sha256", presence["packages"][0])
        report = self._report(True)
        self.assertEqual(report["status"], "HASH_PRECHECK_ONLY")
        self.assertTrue(all(row["status"] == "HASH_OK" for row in report["packages"]))
        self.assertEqual(report["tracks"][0]["dataset"]["status"], "HASHED")
        self.assertEqual(report["tracks"][0]["windows"][0]["files"][0]["status"], "HASH_OK")
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()})

    def test_asset_root_cli_reads_external_assets_without_workspace_changes(self):
        self._fixtures(("early",), tuple(f"w{i:02}" for i in range(1, 37)))
        active_path = ROOT / "model/registry/deployments/active.json"
        plan_path = ROOT / "configs/plans/architecture_screen.json"
        # 元数据快照可证明文件未新增、删除、改大小或改写，同时避免把大型资产读入内存。
        before = {path: (path.stat().st_size, path.stat().st_mtime_ns)
                  for path in (active_path, plan_path)}
        output_root = ROOT / "artifacts"
        output_before = ({path.relative_to(ROOT): (path.stat().st_size, path.stat().st_mtime_ns)
                          for path in output_root.rglob("*") if path.is_file()}
                         if output_root.exists() else None)
        import football_cli
        original_argv = sys.argv
        output = StringIO()
        try:
            sys.argv = ["football_cli", "assets", "--track", "early", "--asset-root", str(self.root)]
            with redirect_stdout(output):
                football_cli.main()
        finally:
            sys.argv = original_argv
        report = json.loads(output.getvalue())
        self.assertEqual(report["status"], "PRESENCE_PRECHECK_ONLY")
        self.assertEqual(report["tracks"][0]["dataset"]["path"],
                         "model/artifacts/datasets/big5_v32_early1900_dataset.parquet")
        self.assertEqual({path: (path.stat().st_size, path.stat().st_mtime_ns)
                          for path in before}, before)
        after_output = ({path.relative_to(ROOT): (path.stat().st_size, path.stat().st_mtime_ns)
                         for path in output_root.rglob("*") if path.is_file()}
                        if output_root.exists() else None)
        self.assertEqual(after_output, output_before)

    def test_raw_or_package_hash_mismatch(self):
        self._fixtures()
        self._meta().with_name("valid_raw.parquet").write_bytes(b"changed raw")
        self._write(self.root / self.active["packages"]["prod"]["package_path"], b"changed package")
        self.assertEqual(self._report()["status"], "PRESENCE_PRECHECK_ONLY")
        report = self._report(True)
        self.assertEqual(report["status"], "BLOCKED")
        self.assertEqual(report["packages"][0]["status"], "HASH_MISMATCH")
        self.assertTrue(any("HASH_MISMATCH" in e for e in report["tracks"][0]["errors"]))

    def test_missing_metadata_or_raw_file(self):
        self._fixtures()
        self._meta().unlink()
        self._meta(window="w02").with_name("cal_tail_raw.parquet").unlink()
        report = self._report()
        self.assertEqual(report["status"], "BLOCKED")
        self.assertEqual(report["tracks"][0]["window_count"], 1)
        errors = " ".join(report["tracks"][0]["errors"])
        self.assertIn("raw files without metadata", errors)
        self.assertIn("cal_tail_raw MISSING", errors)

    def test_inconsistent_lineage_and_empty_calibration(self):
        self._fixtures()
        path = self._meta()
        meta = read_json(path)
        meta["protocol_sha"] = "other"
        path.write_text(json.dumps(meta), encoding="utf-8")
        self.assertIn("mixed data/protocol identities", self._report()["tracks"][0]["errors"])
        meta["cal_row_count"] = 0
        path.write_text(json.dumps(meta), encoding="utf-8")
        self.assertTrue(any("invalid cal_row_count" in e for e in self._report()["tracks"][0]["errors"]))

    def test_invalid_metadata_and_package_lock(self):
        self._fixtures()
        self._meta().write_text('[]', encoding="utf-8")
        self.active["packages"]["rollback_target"]["package_path"] = "../outside.joblib"
        report = self._report()
        self.assertEqual(report["status"], "BLOCKED")
        self.assertEqual(report["packages"][2]["status"], "INVALID")
        self.assertTrue(any("JSON root" in e for e in report["tracks"][0]["errors"]))
