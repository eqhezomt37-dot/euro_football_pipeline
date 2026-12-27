from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.slow

import football_cli as runner
from infrastructure import replay
from infrastructure.contracts import digest_file
from infrastructure.manifest import validate_run_manifest


def _successful(track, *_args, **_kwargs):
    return {
        "track": track, "status": "SCREEN_ONLY_NOT_PROMOTABLE",
        "arms": [{"arm": "fake", "dev_rank_ic": 0.1,
                  "bare_equal_k": {"picks": 2, "unbeaten_rate": 50, "pure_unit": 0.1},
                  "old_policy_diagnostic": {"picks": 2, "unbeaten_rate": 50,
                                             "pure_unit": 0.1, "pure_unit_dd": 0.2}}],
        "limitations": ["test fixture"],
        "receipts": {"model_name": "fake", "dataset_sha256": "a" * 64,
                     "data_snapshot_sha": "snapshot", "protocol_sha": "protocol",
                     "windows": [{"window": "w1", "valid_sha256": "b" * 64,
                                  "cal_sha256": "c" * 64}],
                     "native_score_max_abs_error": 0, "fit_count": 0},
    }


def _invoke(monkeypatch, output_root, run_id, track, screen, *args):
    monkeypatch.setattr(runner, "OUTPUT_ROOT", output_root)
    monkeypatch.setattr("infrastructure.replay.screen", screen, raising=False)
    monkeypatch.setattr(sys, "argv", ["football_cli", "screen", "--run-id", run_id, "--track", track, *args])
    runner.main()


def _manifest(path):
    return validate_run_manifest(json.loads(path.read_text(encoding="utf-8")))


def test_screen_writes_start_and_terminal_receipts(monkeypatch, tmp_path):
    output_root = tmp_path / "output"
    _invoke(monkeypatch, output_root, "ok1", "early", _successful)
    run = output_root / "ok1"
    start = _manifest(run / "early" / "manifest.start.json")
    terminal = _manifest(run / "early" / "manifest.terminal.json")
    assert start["status"] == "RUNNING"
    assert terminal["status"] == "COMPLETED"
    assert terminal["research_level"] == "L1"
    assert terminal["seed"] == 0
    assert terminal["resources"]["replay_receipt"]["windows"][0]["valid_sha256"] == "b" * 64
    for name in ("summary.json", "report.md"):
        assert terminal["artifacts"][str((run / name).resolve())]
    assert json.loads((run / "summary.json").read_text(encoding="utf-8"))["tracks"][0]["run_status"] == "COMPLETED"


def test_duplicate_run_id_stops_before_replay(monkeypatch, tmp_path):
    output_root = tmp_path / "output"
    (output_root / "same").mkdir(parents=True)
    calls = []

    def replay(*args, **kwargs):
        calls.append(args)
        return _successful(*args, **kwargs)

    with pytest.raises(FileExistsError):
        _invoke(monkeypatch, output_root, "same", "early", replay)
    assert calls == []


def test_screen_failure_writes_failed_terminal(monkeypatch, tmp_path):
    output_root = tmp_path / "output"

    def replay(*_args, **_kwargs):
        raise ValueError("bad fixture")

    with pytest.raises(SystemExit) as exit_info:
        _invoke(monkeypatch, output_root, "failed", "early", replay)
    assert exit_info.value.code == 2
    run = output_root / "failed"
    assert _manifest(run / "early" / "manifest.start.json")["status"] == "RUNNING"
    terminal = _manifest(run / "early" / "manifest.terminal.json")
    assert terminal["status"] == "FAILED"
    assert "bad fixture" in terminal["resources"]["error"]
    assert (run / "summary.json").is_file()
    assert (run / "report.md").is_file()


def test_track_failure_does_not_block_other_track(monkeypatch, tmp_path):
    output_root = tmp_path / "output"
    calls = []

    def replay(track, *args, **kwargs):
        calls.append(track)
        if track == "early":
            raise ValueError("bad early fixture")
        return _successful(track, *args, **kwargs)

    with pytest.raises(SystemExit) as exit_info:
        _invoke(monkeypatch, output_root, "isolated", "both", replay)
    assert exit_info.value.code == 2
    assert calls == ["early", "live_j1"]
    run = output_root / "isolated"
    assert _manifest(run / "early" / "manifest.terminal.json")["status"] == "FAILED"
    assert _manifest(run / "live_j1" / "manifest.terminal.json")["status"] == "COMPLETED"
    report = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert [row["run_status"] for row in report["tracks"]] == ["FAILED", "COMPLETED"]


def test_early_interrupt_does_not_create_live_running_receipt(monkeypatch, tmp_path):
    output_root = tmp_path / "output"

    def replay(*_args, **_kwargs):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _invoke(monkeypatch, output_root, "interrupted", "both", replay)
    run = output_root / "interrupted"
    assert _manifest(run / "early" / "manifest.terminal.json")["status"] == "CANCELLED"
    assert not (run / "live_j1").exists()
    assert json.loads((run / "summary.json").read_text(encoding="utf-8"))["tracks"][0]["run_status"] == "CANCELLED"

# 两轨冻结日历来自上游基线窗，不从当次目录推断。
_WINDOWS = (
    "2023-24_2023-08", "2023-24_2023-09", "2023-24_2023-10", "2023-24_2023-11",
    "2023-24_2023-12", "2023-24_2024-01", "2023-24_2024-02", "2023-24_2024-03",
    "2023-24_2024-04", "2023-24_2024-05", "2023-24_2024-06", "2024-25_2024-08",
    "2024-25_2024-09", "2024-25_2024-10", "2024-25_2024-11", "2024-25_2024-12",
    "2024-25_2025-01", "2024-25_2025-02", "2024-25_2025-03", "2024-25_2025-04",
    "2024-25_2025-05", "2025-26_2025-08", "2025-26_2025-09", "2025-26_2025-10",
    "2025-26_2025-11", "2025-26_2025-12", "2025-26_2026-01", "2025-26_2026-02",
    "2025-26_2026-03", "2025-26_2026-04", "2025-26_2026-05", "2026-27_2026-08",
    "2026-27_2026-09", "2026-27_2026-10", "2026-27_2026-11", "2026-27_2026-12",
)


@pytest.fixture
def asset_screen(monkeypatch, tmp_path):
    # 合成冻结资产是小文本；复用路线只校验字节，不能解码、打分或训练。
    root = tmp_path / "assets"
    directory, model, dataset, _ = replay._track_paths("early", root)
    dataset.parent.mkdir(parents=True)
    dataset.write_bytes(b"fixture-dataset")
    receipt = {
        "asset_schema": 1, "model_name": model, "dataset_path": dataset.relative_to(root).as_posix(),
        "dataset_sha256": digest_file(dataset), "windows": [], "fit_count": 0,
        "asof_status": "LEGACY_PROOF_INCOMPLETE", "data_snapshot_sha": "snapshot", "protocol_sha": "protocol",
    }
    for index, window in enumerate(_WINDOWS):
        base = directory / model / window
        base.mkdir(parents=True)
        valid, cal, meta = (base / name for name in ("valid_raw.parquet", "cal_tail_raw.parquet", "metadata.json"))
        valid.write_bytes(b"valid")
        cal.write_bytes(b"cal")
        meta.write_text(json.dumps({
            "model_name": model, "window_id": window, "schema_ver": 2, "generation_id": f"g{index}",
            "valid_row_count": 1, "cal_row_count": 1, "valid_raw_sha256": digest_file(valid),
            "cal_tail_raw_sha256": digest_file(cal), "components": [{}],
            "train_cutoff_utc": "2023-08-01T00:00:00Z",
            "data_snapshot_sha": "snapshot", "protocol_sha": "protocol",
        }), encoding="utf-8")
        receipt["windows"].append({
            "window": window, "generation_id": f"g{index}", "metadata_sha256": digest_file(meta),
            "metadata_path": meta.relative_to(root).as_posix(), "valid_path": valid.relative_to(root).as_posix(),
            "cal_path": cal.relative_to(root).as_posix(), "valid_sha256": digest_file(valid),
            "cal_sha256": digest_file(cal), "valid_rows": 1, "cal_rows": 1,
            "train_cutoff_utc": "2023-08-01T00:00:00Z",
        })
    monkeypatch.setattr(runner, "_code_identity", lambda: "9" * 40)

    def run(track, *_args, **_kwargs):
        return {**_successful(track), "receipts": deepcopy(receipt)}

    return root, run, receipt


def _no_replay(*_args, **_kwargs):
    pytest.fail("explicit cache reuse must not score or rerun replay")


def test_screen_reuse_validates_real_fixture_bytes_and_keeps_source(monkeypatch, tmp_path, asset_screen):
    root, screen, receipt = asset_screen
    output = tmp_path / "output"
    _invoke(monkeypatch, output, "source", "early", screen, "--asset-root", str(root))
    before = {p: digest_file(p) for p in (output / "source").rglob("*") if p.is_file()}
    _invoke(monkeypatch, output, "new", "early", _no_replay, "--asset-root", str(root), "--reuse-from", "source")
    terminal = _manifest(output / "new" / "early" / "manifest.terminal.json")
    assert terminal["status"] == "COMPLETED"
    assert terminal["resources"]["reused_from"] == "source"
    source = _manifest(output / "source" / "early" / "manifest.terminal.json")
    assert terminal["resources"]["reused_manifest_sha256"] == source["manifest_sha256"]
    assert terminal["resources"]["replay_receipt"] == receipt
    assert {p: digest_file(p) for p in before} == before


@pytest.mark.parametrize("change, diagnostic", [
    ("dataset", "changed artifact"), ("valid", "changed artifact"), ("cal", "changed artifact"),
    ("metadata", "stale replay asset receipt"), ("summary", "stale reuse artifact"),
    ("report", "stale reuse artifact"), ("window", "frozen window IDs mismatch"),
    ("other-code", "stale reuse version"), ("dirty", "clean and known"),
    ("other-track", "FileNotFoundError"), ("old-receipt", "missing or stale replay asset"),
])
def test_reuse_rejects_stale_inputs_without_fallback(monkeypatch, tmp_path, asset_screen, change, diagnostic):
    root, screen, receipt = asset_screen
    output = tmp_path / "output"
    _invoke(monkeypatch, output, "source", "early", _successful if change == "old-receipt" else screen,
            "--asset-root", str(root))
    row = receipt["windows"][0]
    path = {
        "dataset": root / receipt["dataset_path"], "valid": root / row["valid_path"],
        "cal": root / row["cal_path"], "metadata": root / row["metadata_path"],
        "summary": output / "source" / "summary.json", "report": output / "source" / "report.md",
    }.get(change)
    if path:
        path.write_bytes(path.read_bytes() + b" ")
    if change == "window":
        directory = (root / row["metadata_path"]).parent
        directory.rename(directory.with_name("2023-24_2023-07"))
    if change in {"other-code", "dirty"}:
        identity = "8" * 40 if change == "other-code" else "9" * 40 + "+DIRTY"
        monkeypatch.setattr(runner, "_code_identity", lambda: identity)
    track = "live_j1" if change == "other-track" else "early"
    with pytest.raises(SystemExit) as exit_info:
        _invoke(monkeypatch, output, "new", track, _no_replay, "--asset-root", str(root), "--reuse-from", "source")
    assert exit_info.value.code == 2
    terminal = _manifest(output / "new" / track / "manifest.terminal.json")
    assert terminal["status"] == "BLOCKED"
    assert diagnostic in terminal["resources"]["error"]


def test_reuse_rejects_same_hash_under_wrong_receipt_path(asset_screen):
    root, _, receipt = asset_screen
    copied = deepcopy(receipt)
    copied["windows"][0]["valid_path"] = receipt["windows"][1]["valid_path"]
    with pytest.raises(ValueError, match="stale replay asset receipt"):
        replay.validate_replay_assets("early", copied, 36, root)


def test_screen_interrupt_keeps_completed_window_receipt(monkeypatch, tmp_path):
    def replay_then_interrupt(*_args, progress, **_kwargs):
        progress.update({"windows": [{"window": "completed"}], "fit_count": 0})
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _invoke(monkeypatch, tmp_path, "new", "early", replay_then_interrupt)
    result = _manifest(tmp_path / "new" / "early" / "manifest.terminal.json")
    assert result["status"] == "CANCELLED"
    assert result["resources"]["replay_receipt"]["windows"] == [{"window": "completed"}]

def test_fresh_load_binds_consumed_parquet_and_large_id(monkeypatch, tmp_path):
    # 真正使用文件读取和 RawOOFStore 字节/行数校验；只把打分替成合成的固定值。
    directory, model, dataset, _ = replay._track_paths("early", tmp_path)
    store = replay.RawOOFStore(directory)
    window = _WINDOWS[0]
    fixture_id = 3294967200
    raw = pd.DataFrame({
        "match_id": np.array([fixture_id], dtype=np.int64), "pair_id": ["p1"], "mcat": ["goal"],
        "kind": ["asian"], "is_half": [False], "season": ["2023-24"], "rel_round": [5],
        "kickoff_utc": ["2023-08-12T15:00:00Z"],
    })
    store.save_window_raw(model, window, raw, [{}], raw, [{}], {
        "components": [{}], "views": ["example"], "cal_rounds": [3],
        "data_snapshot_sha": "frozen", "protocol_sha": "demo",
        "train_cutoff_utc": "2023-08-11T00:00:00Z", "fit_count": 10,
    })
    dataset.parent.mkdir(parents=True)
    pd.DataFrame({"match_id": np.array([fixture_id], dtype=np.int64),
                  "team_played_min": [4], "league": ["EPL"]}).to_parquet(dataset, index=False)
    monkeypatch.setattr(replay, "_window_ids", lambda *_args: [window])
    monkeypatch.setattr(replay, "_zpen_parts", lambda valid, *_args: (np.zeros(len(valid)), np.zeros(len(valid))))
    monkeypatch.setattr(replay.RawOOFStore, "_replay_frame", lambda _self, valid, *_args, **_kwargs: np.zeros(len(valid)))
    frame, receipt = replay.load_scores("early", (), 1, tmp_path)
    assert frame["match_id"].dtype == np.int64
    assert frame["match_id"].tolist() == [fixture_id]
    assert receipt["fit_count"] == 0 and receipt["native_score_max_abs_error"] == 0
    replay.validate_replay_assets("early", receipt, 1, tmp_path)
    meta = tmp_path / receipt["windows"][0]["metadata_path"]
    payload = json.loads(meta.read_text(encoding="utf-8"))
    meta.write_text(json.dumps({**payload, "window_id": "another-window"}), encoding="utf-8")
    with pytest.raises(ValueError, match="wrong metadata identity"):
        replay.load_scores("early", (), 1, tmp_path)


def test_report_write_failure_keeps_terminal_and_no_success_summary(monkeypatch, tmp_path):
    original = Path.write_text

    def broken_report(path, *args, **kwargs):
        if path.name == "report.md":
            raise OSError("synthetic write failure")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", broken_report)
    with pytest.raises(SystemExit) as exit_info:
        _invoke(monkeypatch, tmp_path, "new", "early", _successful)
    assert exit_info.value.code == 2
    result = _manifest(tmp_path / "new" / "early" / "manifest.terminal.json")
    assert result["status"] == "FAILED"
    assert "synthetic write failure" in result["resources"]["error"]
    assert not (tmp_path / "new" / "summary.json").exists()
