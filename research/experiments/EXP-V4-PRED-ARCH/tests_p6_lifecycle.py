"""P6 window checkpoint lifecycle: a saved booster is never fitted twice."""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name("p6_s_31w_train_and_eval.py")
SPEC = importlib.util.spec_from_file_location("p6_train_eval", SCRIPT)
p6 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(p6)


class DummyBooster:
    def __init__(self, value):
        self.value = value

    def model_to_string(self):
        return self.value


def test_saved_model_resumes_without_refit_after_downstream_error(tmp_path):
    folder = tmp_path / "one_window"
    folder.mkdir()
    manifest = {"window_id": "canary", "state": "PRECHECKED", "fit_count": 0}
    p6.atomic_json(folder / "window_manifest.json", manifest)
    fit_calls = []

    def fit_fn():
        fit_calls.append(1)
        return DummyBooster("valid model bytes"), 0.125, {"num_trees": 1, "leaves": 2, "model_bytes": 18}

    def save_fn(model, path):
        path.write_text(model.model_to_string(), encoding="utf-8")

    def load_fn(path):
        return DummyBooster(path.read_text(encoding="utf-8"))

    with pytest.raises(RuntimeError, match="injected downstream failure"):
        p6.ensure_model_checkpoint(folder, manifest, fit_fn, ["x1"], {"prior_source": "B04_B_theoretical"},
                                   fail_after_save=True, save_fn=save_fn, load_fn=load_fn)
    saved_sha = p6.sha_file(folder / "S_card_expert.lgb.txt")
    resumed, meta, current, was_loaded = p6.ensure_model_checkpoint(
        folder, manifest, fit_fn, ["x1"], {"prior_source": "B04_B_theoretical"}, save_fn=save_fn, load_fn=load_fn)
    assert was_loaded is True
    assert resumed.value == "valid model bytes"
    assert meta["feature_cols"] == ["x1"]
    assert current["state"] == "MODEL_SAVED"
    assert fit_calls == [1]
    assert p6.sha_file(folder / "S_card_expert.lgb.txt") == saved_sha
    for state in ("OOF_SAVED", "EVALUATED", "VERIFIED"):
        current = p6.update_manifest(folder, current, state)
    assert current["state"] == "VERIFIED"
    assert fit_calls == [1]


def test_training_entry_has_no_sys_path_mutation():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
             and node.func.attr in {"insert", "append"} and isinstance(node.func.value, ast.Attribute)
             and isinstance(node.func.value.value, ast.Name) and node.func.value.value.id == "sys"
             and node.func.value.attr == "path"]
    assert calls == []
