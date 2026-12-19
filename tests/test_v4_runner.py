import json
import sys

import pytest

from v4 import __main__ as runner
from v4.manifest import validate_run_manifest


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


def _invoke(monkeypatch, output_root, run_id, track, screen):
    monkeypatch.setattr(runner, "OUTPUT_ROOT", output_root)
    monkeypatch.setattr("v4.replay.screen", screen, raising=False)
    monkeypatch.setattr(sys, "argv", ["v4", "screen", "--run-id", run_id, "--track", track])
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
