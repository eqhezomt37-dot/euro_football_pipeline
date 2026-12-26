"""隔离临时目录的只读候选加载；两轨、五种子、各版配方均不指向真实生产。"""
from hashlib import sha256
import json

import pandas as pd
import pytest

from verification.v4_inference_bundle import load_candidate_lane, load_strategy_recipe


CODE, SOURCE = "a"*40, "b"*64
CUTOFF, DECISION = "2026-05-31T00:00:00Z", "2026-12-01T11:00:00Z"
MEMBERS = tuple(f"{head}:{seed}" for head in ("B04_B:lgbm", "B04_C:xgb")
                for seed in (42, 2024, 7, 100, 2025))


def write(path, value):
    data = value if isinstance(value, bytes) else json.dumps(value, allow_nan=False).encode("utf-8-sig")
    path.write_bytes(data)
    return {"path": path.name, "sha256": sha256(data).hexdigest()}


def build(root, lane):
    # 实例的特征、权重表及先验都由清单寻址，不把任何策略参数写入模型目录。
    model_dir = root / lane
    model_dir.mkdir()
    weights = {name: write(model_dir / f"weights-{i}", f"{lane}-{name}".encode())
               for i, name in enumerate(MEMBERS)}
    f14 = write(model_dir / "F14", {"fit_cutoff_utc": CUTOFF, "parameters": {"alpha": .25}})
    prior = write(model_dir / "prior", b"synthetic frozen historical prior")
    model = write(model_dir / "model.json", {"lane": lane, "frozen_learned_assets": {
        "feature_schema": [["F14", "float64"]], "model_weights": weights,
        "feature_generators": {"F14": dict(f14, fit_cutoff_utc=CUTOFF)},
        "learned_prior": {"enabled": True, "asset": dict(prior, fit_cutoff_utc=CUTOFF)},
        "calibrator": {"enabled": False}, "training": {"fit_cutoff_utc": CUTOFF,
        "fit_seasons": ["2025-26"], "used_exposure_for_fit": False},
        "provenance": {"source_data_sha256": SOURCE, "code_commit": CODE},
        "missing_and_cold_start": {"missing": "native_nan", "cold_start": "legal_prior"}}})
    model["path"] = f"{lane}/model.json"
    releases = []
    for cap in (3, 5):
        recipe = write(root / f"{lane}-cap{cap}.json", {"lane": lane, "model_asset_id": model["sha256"],
            "strategy": {"policy": "P11" if cap == 3 else "P19", "cap": cap,
                         "q25_history_pool": "prior_mature_windows", "q25_lookback_windows": 12,
                         "ev_comparison": ">", "q25_comparison": ">=", "warmup_min_windows": 4,
                         "warmup_action": "no_action", "score_semantics": "equal_weight_ev_unit",
                         "budget_clock": {"early":"early_1900", "live":"live_t_minus_20"}[lane],
                         "tie_break": [["ev_unit","desc"],["fixture_id","asc"],["market_key","asc"]],
                         "implementation_sha256": sha256(b"synthetic candidate selector").hexdigest(),
                         "water_min": .65 if cap == 3 else .7, "ev_min": .02}})
        releases.append(write(root / f"{lane}-release{cap}.json",
                              {"lane": lane, "model": model, "recipe": recipe}))
    return releases


def load(root, ref, lane, **overrides):
    snap = {"lane": lane, "snapshot_sha256": "c"*64, "asof_utc": DECISION, "available_at_utc": DECISION}
    roster = [(name, sha256(f"{lane}-{name}".encode()).hexdigest()) for name in MEMBERS]
    args = dict(lane=lane, expected_members=roster, selector_bytes=b"synthetic candidate selector", release_id=ref["sha256"], code_commit=CODE,
                source_data_sha256=SOURCE, features=pd.DataFrame({"F14": [.5]}), decision_at_utc=DECISION,
                dynamic_causal_state=snap, realtime_decision_input=dict(snap, snapshot_sha256="d"*64))
    return load_candidate_lane(root / ref["path"], **{**args, **overrides})


def test_independent_strategy_switch_and_rollback_with_mixed_live(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    active = tmp_path / "model/registry/deployments/active.json"
    active.parent.mkdir(parents=True)
    active.write_bytes(b"untouchable-v3.4-serving-pointer")
    early = build(tmp_path, "early")
    live = build(tmp_path, "live")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    first, other = load(tmp_path, early[0], "early"), load(tmp_path, live[1], "live")
    second = load(tmp_path, early[1], "early")
    assert first["model_asset_id"] == second["model_asset_id"] != other["model_asset_id"]
    assert first["release_id"] != second["release_id"] and first["strategy_recipe_id"] != second["strategy_recipe_id"]
    assert first["verified_bytes"] == second["verified_bytes"]
    assert tuple(first["verified_bytes"]["model_weights"]) == MEMBERS
    assert (first["strategy"]["cap"], second["strategy"]["cap"]) == (3, 5)
    with pytest.raises(ValueError, match="implementation mismatch"):
        load(tmp_path, early[0], "early", selector_bytes=b"wrong consumer")
    assert "strategy" not in first["model"]
    assert load_strategy_recipe(tmp_path / "early-cap5.json", lane="early", model_asset_id=first["model_asset_id"],
                                strategy_recipe_id=second["strategy_recipe_id"], selector_bytes=b"synthetic candidate selector") == second["strategy"]
    assert load(tmp_path, early[0], "early") == first
    assert load(tmp_path, live[1], "live") == other  # 单轨回滚，另一轨 release 原样。
    assert len({first[k] for k in ("model_asset_id","strategy_recipe_id","release_id","dynamic_state_id","data_snapshot_id")}) == 5
    with pytest.raises(TypeError):
        first["strategy"]["cap"] = 9
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("name", ["early-release3.json", "early-cap3.json", "early/model.json",
                                  "early/weights-9", "early/F14", "early/prior"])
def test_tampered_bytes_rejected_at_every_link(tmp_path, name):
    e, _ = build(tmp_path, "early")
    p = tmp_path / name
    p.write_bytes(p.read_bytes() + b" ")
    with pytest.raises(ValueError, match="bytes"):
        load(tmp_path, e, "early")


@pytest.mark.parametrize("bad", ["wrong-lane", "wrong-model", "recipe-lane", "recipe-model",
                                 "foreign-cap", "missing-member", "wrong-member", "reordered", "duplicate", "swapped-weights"])
def test_internally_valid_hashes_do_not_override_boundaries(tmp_path, bad):
    early, _ = build(tmp_path, "early")
    live, _ = build(tmp_path, "live")
    spec = json.loads((tmp_path / early["path"]).read_bytes())
    args = {}
    lane = "live" if bad == "wrong-lane" else "early"
    if bad == "wrong-model":
        spec["model"] = json.loads((tmp_path / live["path"]).read_bytes())["model"]
    elif bad in ("recipe-lane", "recipe-model", "foreign-cap"):
        recipe = json.loads((tmp_path / spec["recipe"]["path"]).read_bytes())
        if bad == "recipe-lane":
            recipe["lane"] = "live"
        elif bad == "recipe-model":
            recipe["model_asset_id"] = "f"*64
        else:
            recipe["strategy"]["cap"] = False
        spec["recipe"] = write(tmp_path / "other-recipe.json", recipe)
    elif bad in ("missing-member", "wrong-member", "reordered", "duplicate", "swapped-weights"):
        model_path = tmp_path / spec["model"]["path"]
        model = json.loads(model_path.read_bytes())
        w = model["frozen_learned_assets"]["model_weights"]
        if bad == "missing-member":
            del w[MEMBERS[-1]]
        elif bad == "wrong-member":
            w["different-seed"] = w.pop(MEMBERS[-1])
        elif bad == "reordered":
            w[MEMBERS[0]] = w.pop(MEMBERS[0])
        elif bad == "swapped-weights":
            w[MEMBERS[0]], w[MEMBERS[1]] = w[MEMBERS[1]], w[MEMBERS[0]]
        else:
            args["expected_members"] = [(k, v["sha256"]) for k, v in w.items()]
            args["expected_members"].append(args["expected_members"][-1])
        spec["model"]["sha256"] = write(model_path, model)["sha256"]
        recipe = json.loads((tmp_path / spec["recipe"]["path"]).read_bytes())
        recipe["model_asset_id"] = spec["model"]["sha256"]
        spec["recipe"] = write(tmp_path / "other-recipe.json", recipe)
    msg = "roster" if bad in ("missing-member", "wrong-member", "reordered", "duplicate", "swapped-weights") else "lane|strategy"
    with pytest.raises(ValueError, match=msg):
        load(tmp_path, write(tmp_path / "checked-release", spec), lane, **args)
    assert load(tmp_path, live, "live")["lane"] == "live"


def test_snapshot_advance_preserves_release_without_accepting_late_data(tmp_path):
    e, _ = build(tmp_path, "early")
    before = load(tmp_path, e, "early")
    snap = {"lane": "early", "snapshot_sha256": "f"*64, "asof_utc": DECISION, "available_at_utc": DECISION}
    after = load(tmp_path, e, "early", dynamic_causal_state=snap)
    assert {k for k in before if before[k] != after[k]} == {"dynamic_state_id"}
    for key in ("dynamic_causal_state", "realtime_decision_input"):
        with pytest.raises(ValueError, match="snapshot lane"):
            load(tmp_path, e, "early", **{key: dict(snap, lane="live")})
    with pytest.raises(ValueError, match="unavailable"):
        load(tmp_path, e, "early", realtime_decision_input=dict(snap, available_at_utc="2026-12-01T11:00:01Z"))


@pytest.mark.parametrize("field,bad", [
    ("q25_lookback_windows", 1), ("q25_history_pool", "prior_mature_sales_days"),
    ("ev_min", 0), ("ev_comparison", ">="), ("warmup_min_windows", None),
    ("warmup_action", None), ("score_semantics", "probability_blend"),
    ("cap", 5), ("budget_clock", "early_1900"),
    ("tie_break", [["score", "asc"], ["score", "desc"]]),
    ("implementation_sha256", "unsigned")])
def test_signed_but_incomplete_or_conflicting_execution_contract(tmp_path, field, bad):
    e, _ = build(tmp_path, "live")
    spec = json.loads((tmp_path / e["path"]).read_bytes())
    recipe = json.loads((tmp_path / spec["recipe"]["path"]).read_bytes())
    if bad is None:
        del recipe["strategy"][field]
    else:
        recipe["strategy"][field] = bad
    spec["recipe"] = write(tmp_path / "different-recipe.json", recipe)
    with pytest.raises(ValueError):
        load(tmp_path, write(tmp_path / "different-release.json", spec), "live")
