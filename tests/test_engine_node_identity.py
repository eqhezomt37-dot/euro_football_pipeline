"""验证节点身份严格绑定真实数学输入。"""
import numpy as np
import pandas as pd
import pytest
import importlib

from model.configs import V23_EARLY_CLEAN
configs = importlib.import_module("model.configs")
from model.configs import expanded_recipe_payload
from model.core.node_identity import (
    ExecutionContext, build_family_fit_key, effective_seed_for_family, frame_slice_identity,
)


def _fit(**changes):
    args = dict(X_tr=np.array([[1., 2.], [3., 4.]]), X_s=np.array([[1., 2.]]), fam="lin_reg",
                y_tr=np.array([0., 1.]), sw=np.array([1., 2.]), ratio=0.5, seed=42,
                backend="sklearn", code_hash="code", runtime_hash="runtime")
    args.update(changes)
    return build_family_fit_key(**args)


def test_deterministic_seed_and_view_independent_identity():
    assert effective_seed_for_family("lin_reg", 2) == effective_seed_for_family("lin_reg", 99)
    assert _fit(seed=2) == _fit(seed=99)


@pytest.mark.parametrize("changes", [
    {"seed": 43, "fam": "lgb_reg"}, {"y_tr": np.array([1., 1.])},
    {"sw": np.array([2., 2.])}, {"X_tr": np.array([[1., 3.], [3., 4.]])},
    {"X_tr": np.array([[3., 4.], [1., 2.]])}, {"ratio": 0.6},
    {"backend": "native"}, {"code_hash": "changed"}, {"runtime_hash": "changed"},
])
def test_fit_identity_changes_with_math_dependencies(changes):
    assert _fit(**changes) != _fit()


def test_frame_identity_ignores_unconsumed_columns_but_tracks_order():
    frame = pd.DataFrame({"a": [1, 2], "b": [3., 4.], "unused": [0, 0]})
    first = frame_slice_identity(frame, ["a", "b"], role="main_train")
    frame["unused"] = [8, 9]
    assert first == frame_slice_identity(frame, ["a", "b"], role="main_train")
    assert first != frame_slice_identity(frame.iloc[::-1], ["a", "b"], role="main_train")
    assert first != frame_slice_identity(frame, ["b", "a"], role="main_train")


def test_expanded_component_recipe_changes_recipe_hash(monkeypatch):
    original = V23_EARLY_CLEAN.recipe_hash
    changed = {k: dict(v) for k, v in configs._COMPONENT_RECIPES.items()}
    changed["v2.1-early-btri"]["decay"] += 0.001
    monkeypatch.setattr(configs, "_COMPONENT_RECIPES", changed)
    assert V23_EARLY_CLEAN.recipe_hash != original
    assert "components" in expanded_recipe_payload(V23_EARLY_CLEAN)


@pytest.mark.parametrize("role,identity", [("cal_head", "a"), ("valid", "a"), ("main_train", "b")])
def test_execution_context_rejects_role_or_slice_mismatch(role, identity):
    context = ExecutionContext("main_train", "a")
    with pytest.raises(ValueError):
        context.assert_matches(role, identity)
