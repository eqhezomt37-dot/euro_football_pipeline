"""F13/F14 缓存依赖、代次一致性与正式产物保险箱契约。"""
import hashlib
import json
import sqlite3
import pytest

from model.core.cache_store import (
    build_cache_dependency_payload,
    compute_files_fingerprint,
    make_cache_key,
    promote_artifact_to_run,
)
from model.features import build_big5_v2


def test_dependency_payload_invalidates_on_code_params_and_reference_changes(tmp_path):
    """代码、参数或外部参考表变化均必须产生不同的缓存键。"""
    code = tmp_path / "logic.py"
    reference = tmp_path / "teams.csv"
    code.write_text("VALUE = 1\n", encoding="utf-8")
    reference.write_text("team,name\na,A\n", encoding="utf-8")
    def key(params):
        payload = build_cache_dependency_payload({"rows": 3}, extra_params=params, code_files=[code], ref_files=[reference])
        return make_cache_key("features", payload)
    base = key({"depth": 2})
    code.write_text("VALUE = 2\n", encoding="utf-8")
    assert key({"depth": 2}) != base
    changed_code = key({"depth": 2})
    assert key({"depth": 3}) != changed_code
    changed_params = key({"depth": 3})
    reference.write_text("team,name\na,Alpha\n", encoding="utf-8")
    assert key({"depth": 3}) != changed_params
    assert compute_files_fingerprint([tmp_path / "missing.csv"])[str(tmp_path / "missing.csv")] == "missing"


def test_promote_artifact_is_immutable_and_records_hash(tmp_path):
    """提升产物写入校验和清单，并拒绝同名不同内容覆盖。"""
    source = tmp_path / "cache.oof"
    source.write_bytes(b"formal evidence")
    runs = tmp_path / "model" / "artifacts" / "runs"
    record = promote_artifact_to_run(source, "run-7", role="oof", runs_root=runs, relative_name="oof.parquet")
    target = runs / "run-7" / "oof.parquet"
    manifest = json.loads((target.parent / "artifacts_manifest.json").read_text(encoding="utf-8"))
    assert target.read_bytes() == source.read_bytes()
    assert record["sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
    assert manifest["artifacts"][0]["role"] == "oof"
    assert manifest["artifacts"][0]["uri"] == "model/artifacts/runs/run-7/oof.parquet"
    source.write_bytes(b"different")
    with pytest.raises(FileExistsError):
        promote_artifact_to_run(source, "run-7", role="oof", runs_root=runs, relative_name="oof.parquet")


def test_generation_manifest_requires_matching_files_and_reference_fingerprint(tmp_path):
    """双文件哈希或参考依赖不符时，增量代次校验拒绝复用。"""
    out = tmp_path / "features.parquet"
    ckpt = tmp_path / "features_state.joblib"
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    out.write_bytes(b"parquet generation")
    ckpt.write_bytes(b"checkpoint generation")
    ref_fp = {"files": {"fifa.csv": "abc"}, "tables": {"fixtures": {"rows": 2}}}
    build_big5_v2._write_generation_manifest(out, ckpt, ckpt_dir, ref_fp)
    manifest = json.loads((ckpt_dir / "generation_manifest.json").read_text(encoding="utf-8"))
    assert manifest["parquet_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert manifest["ckpt_sha256"] == hashlib.sha256(ckpt.read_bytes()).hexdigest()
    assert build_big5_v2._valid_generation(out, ckpt, ckpt_dir, ref_fp)
    assert not build_big5_v2._valid_generation(out, ckpt, ckpt_dir, {"files": {}, "tables": {}})
    out.write_bytes(b"tampered parquet")
    assert not build_big5_v2._valid_generation(out, ckpt, ckpt_dir, ref_fp)
    build_big5_v2._write_generation_manifest(out, ckpt, ckpt_dir, ref_fp)
    ckpt.write_bytes(b"tampered checkpoint")
    assert not build_big5_v2._valid_generation(out, ckpt, ckpt_dir, ref_fp)


def test_reference_dependency_fingerprint_tracks_fifa_and_fixture_table(tmp_path, monkeypatch):
    """FIFA 文件内容或跨赛事 fixtures 表更新会改变增量参考依赖。"""
    db = tmp_path / "db.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE fixtures (fixture_id INTEGER, kickoff_utc TEXT, updated_at TEXT)")
        conn.execute("INSERT INTO fixtures VALUES (1, '2026-01-01', '2026-01-02')")
    fifa = tmp_path / "fifa.csv"
    fifa.write_text("window\nA\n", encoding="utf-8")
    monkeypatch.setattr(build_big5_v2, "_ROOT", tmp_path)
    monkeypatch.setattr(build_big5_v2, "FIFA_CSV", fifa)
    first = build_big5_v2._reference_dependency_fingerprint(db)
    fifa.write_text("window\nB\n", encoding="utf-8")
    second = build_big5_v2._reference_dependency_fingerprint(db)
    assert first != second
    with sqlite3.connect(db) as conn:
        conn.execute("INSERT INTO fixtures VALUES (2, '2026-02-01', '2026-02-02')")
    assert second != build_big5_v2._reference_dependency_fingerprint(db)
