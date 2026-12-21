"""M2.09 逐窗执行的合成回归；不启动模型、不开源库。"""
from dataclasses import replace
import json

import pytest

from v4.infrastructure.contracts import digest_file, digest_json, read_json
from v4.infrastructure.executor import ResearchPlan, WindowSpec, WindowStatus, run_windows, window_states
from v4.infrastructure.manifest import VERSION_FIELDS, build_run_manifest


def _plan(root, name="r1", *, policy="p0", seed=7, level="L2", windows=("w1", "w2", "w3"),
          fit_code="a" * 64, seasons=("2024-25",)):
    versions = {key: key + "-v1" for key in VERSION_FIELDS}
    versions.update(policy=policy, code_sha="d" * 40 if policy == "p0" else "e" * 40)
    manifest = build_run_manifest(
        run_id=name, research_level=level, product_id="big5_early", clock="early_1900",
        seed=seed, environment={"backend": "fake-v1"}, status="RUNNING", versions=versions,
        artifacts={}, resources={"experiment": "fixture"}, tuning_seasons=seasons,
    )
    specs = []
    for window in windows:
        source = root / f"{window}.bin"
        if not source.exists():
            source.write_bytes(window.encode())
        specs.append(WindowSpec(window, {str(source): digest_file(source)}))
    return ResearchPlan(manifest, tuple(specs), fit_code)


class UnexpectedExit(BaseException):
    """模拟既没正常退出又没机会写终态的执行中断。"""


def _callbacks(fitted, evaluated, *, error=None, fatal_window="w2"):
    def fit(spec, seed, target):
        fitted.append((spec.window_id, seed))
        for role in ("model", "raw_oof", "cal_tail"):
            (target / role).write_text(f"{spec.window_id}/{role}/{seed}", encoding="utf-8")
        return {role: role for role in ("model", "raw_oof", "cal_tail")}

    def evaluate(spec, seed, assets, target):
        evaluated.append(spec.window_id)
        assert set(assets) == {"model", "raw_oof", "cal_tail"}
        assert assets["raw_oof"].read_text(encoding="utf-8") == f"{spec.window_id}/raw_oof/{seed}"
        (target / "result").write_text(spec.window_id, encoding="utf-8")
        if error and spec.window_id == fatal_window:
            raise error("mid-window")
        return {"result": "result"}

    return fit, evaluate


def test_three_windows_resume_after_missing_terminal(tmp_path):
    plan, root = _plan(tmp_path), tmp_path / "executor"
    fitted, evaluated = [], []
    fit, stop = _callbacks(fitted, evaluated, error=UnexpectedExit)
    assert list(window_states(root, plan).values()) == [WindowStatus.PENDING] * 3
    with pytest.raises(UnexpectedExit):
        run_windows(root, plan, fit=fit, evaluate=stop)
    assert list(window_states(root, plan).values()) == [
        WindowStatus.DONE, WindowStatus.RUNNING, WindowStatus.PENDING
    ]
    _, evaluate = _callbacks(fitted, evaluated)
    second = run_windows(root, plan, fit=fit, evaluate=evaluate)
    assert [row.status for row in second] == [WindowStatus.SKIPPED_REUSE, WindowStatus.DONE, WindowStatus.DONE]
    assert [row.fit_reused for row in second] == [True, True, False]
    assert fitted == [("w1", 7), ("w2", 7), ("w3", 7)]
    assert evaluated == ["w1", "w2", "w2", "w3"]
    old = read_json(root / "runs/run-r1/window-w2/000001/terminal.json")
    assert old["status"] == "CANCELLED"
    assert "interrupted" in old["resources"]["error"]

    third = run_windows(root, plan, fit=None, evaluate=evaluate)
    fourth = run_windows(root, plan, fit=None, evaluate=evaluate)
    assert [row.status for row in third] == [WindowStatus.SKIPPED_REUSE] * 3
    assert [row.status for row in fourth] == [WindowStatus.SKIPPED_REUSE] * 3
    assert read_json(third[0].manifest)["resources"]["source"] == read_json(fourth[0].manifest)["resources"]["source"]
    assert evaluated == ["w1", "w2", "w2", "w3"]


@pytest.mark.parametrize(("error", "receipt_status"), [(RuntimeError, "FAILED"), (KeyboardInterrupt, "CANCELLED")])
def test_failure_and_keyboard_interrupt_keep_receipts(tmp_path, error, receipt_status):
    plan, root = _plan(tmp_path), tmp_path / "executor"
    fit, stop = _callbacks([], [], error=error)
    with pytest.raises(error, match="mid-window"):
        run_windows(root, plan, fit=fit, evaluate=stop)
    end = read_json(root / "runs/run-r1/window-w2/000001/terminal.json")
    assert end["status"] == receipt_status
    assert end["resources"]["window_status"] == "FAILED"
    assert end["artifacts"] == {}
    assert "mid-window" in end["resources"]["error"]
    failed = root / "runs/run-r1/window-w2/000001"
    assert {path.name for path in failed.iterdir()} == {"start.json", "terminal.json"}


def test_policy_changes_use_frozen_fit_but_recompute_result(tmp_path):
    root = tmp_path / "executor"
    fitted, evaluated = [], []
    fit, evaluate = _callbacks(fitted, evaluated)
    baseline = run_windows(root, _plan(tmp_path), fit=fit, evaluate=evaluate)
    changed = run_windows(root, _plan(tmp_path, "policy-b", policy="p1"), fit=None, evaluate=evaluate)
    assert fitted == [("w1", 7), ("w2", 7), ("w3", 7)]
    assert evaluated == ["w1", "w2", "w3"] * 2
    for old, new in zip(baseline, changed, strict=True):
        assert new.status is WindowStatus.DONE and new.fit_reused
        assert old.manifest != new.manifest
        assert read_json(old.manifest)["resources"]["fit_key"] == read_json(new.manifest)["resources"]["fit_key"]
        assert read_json(new.manifest)["versions"]["policy"] == "p1"


@pytest.mark.parametrize("changed", ["order", "policy", "window", "seed", "fit_code"])
def test_same_run_id_refuses_plan_changes(tmp_path, changed):
    root = tmp_path / "executor"
    fitted, evaluated = [], []
    fit, evaluate = _callbacks(fitted, evaluated)
    run_windows(root, _plan(tmp_path), fit=fit, evaluate=evaluate)
    opts = {
        "order": {"windows": ("w2", "w1", "w3")}, "window": {"windows": ("w1", "w2", "w4")},
        "policy": {"policy": "p1"}, "seed": {"seed": 8}, "fit_code": {"fit_code": "b" * 64},
    }
    with pytest.raises(ValueError, match="identity mismatch"):
        run_windows(root, _plan(tmp_path, **opts[changed]), fit=fit, evaluate=evaluate)
    assert len(fitted) == len(evaluated) == 3


@pytest.mark.parametrize("target", ["fit_bytes", "result_bytes", "receipt", "input_bytes"])
def test_changed_bytes_never_trigger_fallback_fit(tmp_path, target):
    root = tmp_path / "executor"
    calls, evaluations = [], []
    fit, evaluate = _callbacks(calls, evaluations)
    plan = _plan(tmp_path)
    result = run_windows(root, plan, fit=fit, evaluate=evaluate)[0]
    receipt = read_json(result.manifest)
    if target == "fit_bytes":
        path = root / "fits" / receipt["resources"]["fit_key"] / "files" / "cal_tail"
    elif target == "result_bytes":
        path = result.manifest.parent / "files/result"
    elif target == "input_bytes":
        path = tmp_path / "w1.bin"
    else:
        path = result.manifest
    path.write_bytes(b"{}" if target == "receipt" else b"changed bytes")
    with pytest.raises(ValueError, match="missing"):
        run_windows(root, plan, fit=fit, evaluate=evaluate)
    assert len(calls) == len(evaluations) == 3


@pytest.mark.parametrize("level", ["L0", "L1", "L2", "L3", "L4"])
def test_research_levels_are_declarations(tmp_path, level):
    root = tmp_path / "executor"
    plan = _plan(tmp_path, level=level, windows=("w1",))
    fit, evaluate = _callbacks([], [])
    row = run_windows(root, plan, fit=fit, evaluate=evaluate)[0]
    assert row.status is WindowStatus.DONE
    receipt = read_json(row.manifest)
    assert receipt["research_level"] == level
    assert receipt["resources"]["scope"] == "window"


def test_zero_fit_replay_refuses_missing_cache(tmp_path):
    root = tmp_path / "executor"
    _, evaluate = _callbacks([], [])
    with pytest.raises(ValueError, match="zero-fit replay"):
        run_windows(root, _plan(tmp_path), fit=None, evaluate=evaluate)
    assert window_states(root, _plan(tmp_path))["w1"] is WindowStatus.FAILED


def test_only_affected_window_refits_when_frozen_bytes_change(tmp_path):
    root = tmp_path / "executor"
    fitted, evaluated = [], []
    fit, evaluate = _callbacks(fitted, evaluated)
    run_windows(root, _plan(tmp_path), fit=fit, evaluate=evaluate)
    (tmp_path / "w2.bin").write_bytes(b"new inputs after freezing a new run")
    # 新决议显式采用新逐窗字节身份，不允许在原 run ID 上覆盖。
    rows = run_windows(root, _plan(tmp_path, "new-asset"), fit=fit, evaluate=evaluate)
    assert [row.fit_reused for row in rows] == [True, False, True]
    assert fitted == [("w1", 7), ("w2", 7), ("w3", 7), ("w2", 7)]


def test_duplicate_window_or_open_season_rejected_before_work(tmp_path):
    root = tmp_path / "executor"
    fit, evaluate = _callbacks([], [])
    with pytest.raises(ValueError, match="nonempty and unique"):
        run_windows(root, _plan(tmp_path, windows=("w1", "w1")), fit=fit, evaluate=evaluate)
    with pytest.raises(ValueError, match="26/27 exposed"):
        run_windows(root, _plan(tmp_path, seasons=("26/27",)), fit=fit, evaluate=evaluate)
    assert not root.exists()


def test_fit_that_leaves_partial_results_does_not_publish_cache(tmp_path):
    root = tmp_path / "executor"
    plan = _plan(tmp_path, windows=("w1",))
    calls = []
    fit, evaluate = _callbacks(calls, [])

    def fail(_spec, _seed, target):
        (target / "model").write_bytes(b"partial")
        raise ValueError("fit interrupted")

    with pytest.raises(ValueError, match="fit interrupted"):
        run_windows(root, plan, fit=fail, evaluate=evaluate)
    assert not list((root / "fits").iterdir())
    assert run_windows(root, plan, fit=fit, evaluate=evaluate)[0].status is WindowStatus.DONE
    assert calls == [("w1", 7)]


def test_plan_window_list_freezes_caller_owned_mapping(tmp_path):
    spec = _plan(tmp_path).windows[0]
    mutable = dict(spec.fit_inputs)
    clone = replace(spec, fit_inputs=mutable)
    mutable.clear()
    assert dict(clone.fit_inputs) == dict(spec.fit_inputs)



def test_resealed_fit_cache_cannot_rebind_completed_window(tmp_path):
    root = tmp_path / "executor"
    calls, evaluations = [], []
    plan = _plan(tmp_path, windows=("w1",))
    fit, evaluate = _callbacks(calls, evaluations)
    original = run_windows(root, plan, fit=fit, evaluate=evaluate)[0]
    cache = root / "fits" / read_json(original.manifest)["resources"]["fit_key"]
    output = cache / "files" / "model"
    output.write_bytes(b"another synthetic fit")
    manifest_path = cache / "manifest.json"
    manifest = read_json(manifest_path)
    manifest.pop("manifest_sha256")
    manifest["artifacts"]["model"] = digest_file(output)
    manifest["manifest_sha256"] = digest_json(manifest)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="completed window's fit receipt changed"):
        run_windows(root, plan, fit=fit, evaluate=evaluate)
    assert calls == [("w1", 7)] and evaluations == ["w1"]
