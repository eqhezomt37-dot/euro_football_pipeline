import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from model.registry import (
    DEPRECATED_MODEL_ALIASES,
    LEGACY_MODEL_ALIASES,
    MODEL_RECIPES,
    STANDARD_MODEL_IDS,
    ensure_model_capability,
    parse_model_id,
    read_release_pointer,
    resolve_model_id,
    validate_model_id,
    write_release_manifest,
    write_release_pointer,
)
from model.configs import V24_LIVE_CLEAN, get_spec, verify_alias_roundtrip
from model.core.experiment_ledger import record_experiment, rebuild_ledger_csv
from model.core.cache_store import CacheLease


def test_long_model_ids_and_aliases():
    model_id = "big5.closing_proxy_live.multi.v24_clean-v2.4.0"
    parsed = parse_model_id(model_id)
    assert (parsed.scope, parsed.timing, parsed.task, parsed.arch, parsed.major, parsed.minor, parsed.patch) == (
        "big5", "closing_proxy_live", "multi", "v24_clean", 2, 4, 0
    )
    assert validate_model_id(model_id)
    for invalid in ("btri_v3", "big5.multi.v1.0.0", "big5.closing_proxy.multi.x-v01.0.0", "big5.closing_proxy.multi.x-v1.0"):
        with pytest.raises(ValueError):
            validate_model_id(invalid)
    assert set(LEGACY_MODEL_ALIASES) == {
        "btri_v3", "het6v_zpen30", "v23_early_clean", "v23_live_clean",
        "v24_early_clean", "v24_live_clean", "v25_early_clean",
        "v30_early_clean", "v30_live_clean", "v31_early_clean", "v31_live_clean",
            "v32_early_clean", "v32_live_clean",
    }
    for alias, canonical in LEGACY_MODEL_ALIASES.items():
        assert resolve_model_id(alias) == canonical
        assert resolve_model_id(canonical) == canonical
    assert LEGACY_MODEL_ALIASES["v24_live_clean"] == model_id
    assert get_spec(resolve_model_id("v24_live_clean")) is V24_LIVE_CLEAN
    assert get_spec(model_id).track == "live"
    assert verify_alias_roundtrip()


@pytest.mark.parametrize("alias", ["v2_early_champ", "v2_live_champ"])
def test_deprecated_champion_aliases_are_rejected(alias):
    """已下架冠军简称必须提示用户改选明确的早盘/临场配方。"""
    assert alias in DEPRECATED_MODEL_ALIASES
    with pytest.raises(ValueError, match="老冠军简称已废弃"):
        resolve_model_id(alias)
    with pytest.raises(ValueError, match="老冠军简称已废弃"):
        get_spec(alias)


def test_recipe_status_and_prototype_cli_rejection():
    """原型配方能查询生命周期，但训练和回测入口在执行前明确拒绝。"""
    prototype = next(model_id for model_id, recipe in MODEL_RECIPES.items() if recipe.recipe_id == "dist_challenger")
    assert prototype in STANDARD_MODEL_IDS
    assert MODEL_RECIPES[prototype].status == "prototype"
    with pytest.raises(ValueError, match="当前状态为 prototype"):
        ensure_model_capability("dist_challenger")

    root = Path(__file__).resolve().parents[1]
    for module in ("model.pipelines.train", "model.pipelines.backtest"):
        result = subprocess.run(
            [sys.executable, "-B", "-m", module, "--config", "dist_challenger"],
            cwd=root, capture_output=True, text=True,
        )
        assert result.returncode != 0
        assert "当前状态为 prototype" in result.stderr


def test_manifest_is_immutable_and_pointers_are_atomic(tmp_path):
    manifest = tmp_path / "releases" / "run-1" / "manifest.json"
    arguments = {
        "model_id": "btri_v3", "feature_schema_id": "features-v1", "recipe_id": "recipe-1",
        "data_snapshot_id": "snapshot-1", "training_run_id": "train-1", "strategy_id": "closing",
    }
    write_release_manifest(manifest, **arguments)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["model_id"] == LEGACY_MODEL_ALIASES["btri_v3"]
    for key in ("feature_schema_id", "recipe_id", "data_snapshot_id", "training_run_id", "strategy_id"):
        assert payload[key] == arguments[key]
    with pytest.raises(FileExistsError):
        write_release_manifest(manifest, **arguments)
    for channel in ("champion", "challenger"):
        write_release_pointer(tmp_path / "releases", channel, manifest)
        assert read_release_pointer(tmp_path / "releases", channel)["model_id"] == payload["model_id"]


def test_experiment_archive_and_rebuild(tmp_path):
    root = tmp_path / "experiments"
    record_experiment(
        root / "exp-001", "提高校准质量", {
            "date": "2026-11-29", "model_and_baseline": "v24 vs btri", "unique_variable": "分布损失",
            "data_fingerprint": "sha256:abc", "sample_count": 120, "artifacts": ["plot.png"],
        }, {"r5_unb": 0.51, "r5_unit": -0.02}, "假设被证伪", ["ROI 未改善"], conclusion_status="rejected"
    )
    assert (root / "exp-001" / "findings" / "01.md").exists()
    output = rebuild_ledger_csv(root, tmp_path / "ledger.csv")
    assert output.read_bytes().startswith(b"\xef\xbb\xbf")
    with output.open(encoding="utf-8-sig", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["experiment_id"] == "exp-001"
    assert row["conclusion_status"] == "rejected"
    assert row["sample_count"] == "120"


def test_cleanup_dry_run_and_apply_only_remove_expired_files(tmp_path):
    root = tmp_path / "repo"
    runtime = root / "data" / "runtime"
    runtime.mkdir(parents=True)
    old_log = runtime / "old.log"
    recent_log = runtime / "recent.log"
    protected_db = root / "data" / "europe_football.sqlite3"
    protected_v1 = root / "model" / "artifacts" / "datasets" / "big5_dataset_v3.pkl"
    protected_weight = root / "model" / "artifacts" / "weights" / "legacy.pkl"
    for path in (old_log, recent_log, protected_db, protected_v1, protected_weight):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("keep or remove", encoding="utf-8")
    old_time = (datetime.now().astimezone() - timedelta(days=30)).timestamp()
    os.utime(old_log, (old_time, old_time))
    os.utime(recent_log, None)
    script = Path(__file__).resolve().parents[1] / "code" / "app" / "cleanup_runtime.py"
    common = [sys.executable, "-B", str(script), "--root", str(root), "--keep-days", "14"]
    dry_run = subprocess.run(common + ["--dry-run"], check=True, capture_output=True, text=True)
    assert "old.log" in dry_run.stdout
    assert old_log.exists()
    subprocess.run(common + ["--apply"], check=True, capture_output=True, text=True)
    assert not old_log.exists()
    assert all(path.exists() for path in (recent_log, protected_db, protected_v1, protected_weight))


def test_cleanup_preserves_run_artifacts_and_active_leases(tmp_path):
    """正式 run 证据和租约保护的过期缓存不得被 apply 清理。"""
    root = tmp_path / "repo"
    run_file = root / "model" / "artifacts" / "runs" / "run-1" / "oof.parquet"
    leased_file = root / "model" / "artifacts" / "cache" / "features" / "old.joblib"
    temp_file = root / "model" / "artifacts" / "cache" / "features" / "expired.joblib"
    for path in (run_file, leased_file, temp_file):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"evidence")
    manifest = run_file.parent / "artifacts_manifest.json"
    import hashlib
    manifest.write_text(json.dumps({"artifacts": [{"role": "oof", "uri": "model/artifacts/runs/run-1/oof.parquet", "sha256": hashlib.sha256(b"evidence").hexdigest()}]}), encoding="utf-8")
    old = (datetime.now().astimezone() - timedelta(days=30)).timestamp()
    for path in (run_file, leased_file, temp_file):
        os.utime(path, (old, old))
    script = Path(__file__).resolve().parents[1] / "code" / "app" / "cleanup_runtime.py"
    common = [sys.executable, "-B", str(script), "--root", str(root), "--keep-days", "14", "--apply"]
    with CacheLease(root / "model" / "artifacts" / "cache", "active-test", [leased_file]):
        subprocess.run(common, check=True, capture_output=True, text=True)
        assert leased_file.exists()
    assert run_file.exists()
    assert not temp_file.exists()


def test_cleanup_defaults_to_preview(tmp_path):
    """省略动作参数时只预览，不删除过期缓存。"""
    root = tmp_path / "repo"
    old_file = root / "model" / "artifacts" / "cache" / "old.bin"
    old_file.parent.mkdir(parents=True)
    old_file.write_bytes(b"old")
    old = (datetime.now().astimezone() - timedelta(days=30)).timestamp()
    os.utime(old_file, (old, old))
    script = Path(__file__).resolve().parents[1] / "code" / "app" / "cleanup_runtime.py"
    result = subprocess.run([sys.executable, "-B", str(script), "--root", str(root), "--keep-days", "14"], check=True, capture_output=True, text=True)
    assert "预览" in result.stdout
    assert old_file.exists()


def test_cleanup_never_removes_builder_checkpoints_and_removes_node_pairs(tmp_path):
    root = tmp_path / "repo"
    checkpoint = root / "model" / "artifacts" / "cache" / "builder_ckpt" / "old.joblib"
    manifest = root / "model" / "artifacts" / "cache" / "builder_ckpt" / "generation.json"
    pair_joblib = root / "model" / "artifacts" / "cache" / "v2_nodes" / "fam" / "old.joblib"
    pair_json = pair_joblib.with_suffix(".json")
    orphan = root / "model" / "artifacts" / "cache" / "v2_nodes" / "fam" / "orphan.joblib"
    for path in (checkpoint, manifest, pair_joblib, pair_json, orphan):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"expired")
    old = (datetime.now().astimezone() - timedelta(days=30)).timestamp()
    for path in (checkpoint, manifest, pair_joblib, pair_json, orphan):
        os.utime(path, (old, old))
    script = Path(__file__).resolve().parents[1] / "code" / "app" / "cleanup_runtime.py"
    result = subprocess.run(
        [sys.executable, "-B", str(script), "--root", str(root), "--keep-days", "14", "--apply"],
        check=True, capture_output=True, text=True,
    )
    assert checkpoint.exists() and manifest.exists()
    assert not pair_joblib.exists() and not pair_json.exists()
    assert orphan.exists()
    assert "字节" in result.stdout


def test_cleanup_node_cache_budget_removes_oldest_pairs(tmp_path):
    root = tmp_path / "repo"
    cache = root / "model" / "artifacts" / "cache" / "v2_nodes" / "fam"
    old_pair = (cache / "old.joblib", cache / "old.json")
    new_pair = (cache / "new.joblib", cache / "new.json")
    for path in (*old_pair, *new_pair):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * 8)
    old = (datetime.now().astimezone() - timedelta(days=5)).timestamp()
    for path in old_pair:
        os.utime(path, (old, old))
    script = Path(__file__).resolve().parents[1] / "code" / "app" / "cleanup_runtime.py"
    result = subprocess.run(
        [sys.executable, "-B", str(script), "--root", str(root), "--max-node-cache-gb", "0", "--dry-run"],
        check=True, capture_output=True, text=True,
    )
    assert all(str(path) in result.stdout for path in old_pair + new_pair)
    assert all(path.exists() for path in old_pair + new_pair)
