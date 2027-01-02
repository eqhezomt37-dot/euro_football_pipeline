import hashlib
import json

import pytest

from scripts import v4_recipes as r


def test_legacy_registries_byte_identity():
    # Reference canonical snapshot from aebec0f; protects keys AND contents.
    registries = {k: getattr(r, k) for k in (
        "V4_REBUILD_6W", "EXTRA_REBUILD", "SLIM39_ARMS",
        "PHASE2B_ARMS", "V4_DIAGNOSTICS")}
    raw = json.dumps(registries, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False, allow_nan=False).encode()
    assert hashlib.sha256(raw).hexdigest() == (
        "4262e0053aa32da0b5597dbcebb717923e4358df33f30566739151c449a406bb")


def test_alias_requires_actual_order_and_equivalence(monkeypatch):
    assert len(r.EXTRA_REBUILD["Slim38F"]["features"]) == 39
    assert r.EXTRA_REBUILD["Slim38F"]["features"] == r.SLIM39["features"]
    assert r.resolve_recipe_alias("Slim38F") == r.resolve_recipe_alias("Slim39F") == "Slim39F"
    assert r.resolve_recipe_alias("Slim39F_D2_zero_water") == "Slim39F_D2_zero_water"
    monkeypatch.setitem(r.EXTRA_REBUILD["Slim38F"], "features", list(reversed(r.SLIM39["features"])))
    with pytest.raises(ValueError):
        r.resolve_recipe_alias("Slim38F")


def inputs():
    return dict(system_version="V4.1", feature_recipe="Slim38F",
                training_quote={"goal": "T20", "corner": "close"},
                model_recipe={"seeds": [42, 2024]},
                training_environment={"actual_device": "cpu", "version": "UNKNOWN"},
                decision_recipe={"ev_gt": .10})


def test_card_hash_canonical_and_detached():
    args = inputs()
    original = r.build_config_card(**args)
    alt = r.build_config_card(**dict(args, feature_recipe="Slim39F",
                                     training_quote={"corner": "close", "goal": "T20"}))
    assert original == alt
    raw = json.dumps({k: v for k, v in original.items() if k != "config_id"},
                     sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    assert original["config_id"] == hashlib.sha256(raw.encode()).hexdigest()
    args["model_recipe"]["seeds"].append(7)
    assert original["model_recipe"]["seeds"] == [42, 2024]


@pytest.mark.parametrize("dimension", list(inputs()))
def test_any_dimension_change_changes_config_id(dimension):
    args = inputs()
    changed = dict(args, **{dimension: "different"})
    assert r.build_config_card(**args)["config_id"] != r.build_config_card(**changed)["config_id"]


def test_nonfinite_value_rejected():
    with pytest.raises(ValueError):
        r.build_config_card(**dict(inputs(), decision_recipe={"x": float("nan")}))

