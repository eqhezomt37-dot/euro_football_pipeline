"""隔离临时目录的只读候选加载；两轨、五种子、各版配方均不指向真实生产。"""
from hashlib import sha256
import json

import pandas as pd
import pytest

from verification.v4_inference_bundle import (
    load_candidate_lane, load_strategy_recipe, strategy_recipe_to_online_kwargs,
    verify_candidate_lane_stage1, verify_feature_frame_stage2,
)


CODE, SOURCE = "a"*40, "b"*64
CUTOFF, DECISION = "2026-05-31T00:00:00Z", "2026-12-01T11:00:00Z"
MEMBERS = tuple(f"{head}:{seed}" for head in ("B04_B:lgbm", "B04_C:xgb")
                for seed in (42, 2024, 7, 100, 2025))


def write(path, value):
    data = value if isinstance(value, bytes) else json.dumps(value, allow_nan=False).encode("utf-8-sig")
    path.write_bytes(data)
    return {"path": path.name, "sha256": sha256(data).hexdigest()}


def frozen_f14():
    ns = pd.Timestamp(CUTOFF).value
    return {"fit_cutoff_utc": CUTOFF, "parameters": {
        "schema_ver": "f14_dev_frozen_v1", "cutoff_utc": CUTOFF, "cutoff_ns": ns,
        "max_ready_ns": ns - 1, "l2": 12.0, "half_life_days": 440, "buffer_sec": 9000,
        "lg_to_i": {"39": 0}, "tm_to_i": {"101": 0, "102": 1}, "team_name_to_id": {"A": "101"},
        "params_by_cat": {cat: [[.1], [.2], [.5, -.5], [.3, -.3]] for cat in ("goal", "corner", "card")},
    }}


def build(root, lane, *, feature_schema=None):
    # 实例的特征、权重表及先验都由清单寻址，不把任何策略参数写入模型目录。
    model_dir = root / lane
    model_dir.mkdir()
    weights = {name: write(model_dir / f"weights-{i}", f"{lane}-{name}".encode())
               for i, name in enumerate(MEMBERS)}
    f14 = write(model_dir / "F14", frozen_f14())
    prior = write(model_dir / "prior", b"synthetic frozen historical prior")
    model = write(model_dir / "model.json", {"lane": lane, "frozen_learned_assets": {
        "feature_schema": feature_schema if feature_schema is not None else [["F14", "float64"]],
        "model_weights": weights,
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


def v2_strategy(lane, selector_bytes, **overrides):
    strategy = {
        "schema_version": "v2_decision_contract", "policy_id": "A3-main",
        "pool_rule_id": "ALL20_LEGAL", "history_scope": "expanding",
        "history_lookback_windows": None, "history_unit": "wave_fixture_best",
        "history_ev_floor": .02, "history_maturity": "mature_only",
        "history_water_min": .65, "exec_water_min": .65, "ev_min": .02,
        "ev_comparison": ">", "q_quantile": .25, "q_comparison": ">=",
        "cap": 5, "hard_cap": 5, "warmup_action": "ev_only",
        "score_semantics": "EV_unit", "budget_clock": "early_1900" if lane == "early" else "live_t_minus_20",
        "tie_break": [["ev_unit", "desc"], ["match_id", "asc"], ["opportunity_key", "asc"]],
        "history_binding": {"model_recipe_id": "model-r1", "feature_contract_id": "feature-v1",
                            "prior_contract_id": "prior-v1", "score_semantics": "EV_unit",
                            "oof_source_id": "oof-v1", "clock_and_pool_id": "clock-pool-v1"},
        "implementation_sha256": sha256(selector_bytes).hexdigest(),
    }
    strategy.update(overrides)
    return strategy


def attach_v2(root, release, lane, **overrides):
    selector = b"synthetic candidate selector"
    spec = json.loads((root / release["path"]).read_bytes())
    ref = write(root / f"{lane}-v2-recipe.json",
                {"lane": lane, "model_asset_id": spec["model"]["sha256"],
                 "strategy": v2_strategy(lane, selector, **overrides)})
    spec["recipe"] = ref
    return write(root / f"{lane}-v2-release.json", spec)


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


def test_v2_recipe_verifies_and_maps_independent_water_gates_and_loads_lane(tmp_path):
    early, _ = build(tmp_path, "early")
    ref = attach_v2(tmp_path, early, "early", history_water_min=.7, exec_water_min=.4)
    loaded = load(tmp_path, ref, "early")
    assert loaded["strategy"]["schema_version"] == "v2_decision_contract"
    kwargs = strategy_recipe_to_online_kwargs(loaded["strategy"])
    assert kwargs["history_water_min"] == .7 and kwargs["exec_water_min"] == .4
    assert kwargs["history_scope"] == "expanding" and kwargs["mode"] == "early_batch"
    assert kwargs["model_id"] == loaded["strategy"]["history_binding"]["model_recipe_id"]
    assert "history_model_id" not in kwargs


def test_v2_recipe_accepts_equal_explicit_water_gates(tmp_path):
    early, _ = build(tmp_path, "early")
    ref = attach_v2(tmp_path, early, "early", history_water_min=.65, exec_water_min=.65)
    loaded = load(tmp_path, ref, "early")
    kwargs = strategy_recipe_to_online_kwargs(loaded["strategy"])
    assert kwargs["history_water_min"] == kwargs["exec_water_min"] == .65


@pytest.mark.parametrize("field", ["history_water_min", "exec_water_min"])
def test_v2_requires_each_water_gate(tmp_path, field):
    early, _ = build(tmp_path, "early")
    ref = attach_v2(tmp_path, early, "early")
    spec = json.loads((tmp_path / ref["path"]).read_bytes())
    recipe_path = tmp_path / spec["recipe"]["path"]
    recipe = json.loads(recipe_path.read_bytes())
    del recipe["strategy"][field]
    spec["recipe"] = write(tmp_path / "missing-water.json", recipe)
    with pytest.raises(ValueError):
        load(tmp_path, write(tmp_path / "missing-water-release.json", spec), "early")


@pytest.mark.parametrize("change", ["unknown", "prior_waves", "binding", "score", "missing_binding"])
def test_v2_rejects_unknown_or_unbound_history_contract(tmp_path, change):
    early, _ = build(tmp_path, "early")
    ref = attach_v2(tmp_path, early, "early")
    spec = json.loads((tmp_path / ref["path"]).read_bytes())
    recipe = json.loads((tmp_path / spec["recipe"]["path"]).read_bytes())
    if change == "unknown":
        recipe["strategy"]["extra_policy_knob"] = True
    elif change == "prior_waves":
        recipe["strategy"]["history_maturity"] = "prior_waves"
    elif change == "binding":
        del recipe["strategy"]["history_binding"]
    elif change == "score":
        recipe["strategy"]["history_binding"]["score_semantics"] = "other"
    elif change == "missing_binding":
        del recipe["strategy"]["history_binding"]["oof_source_id"]
    spec["recipe"] = write(tmp_path / "bad-v2.json", recipe)
    with pytest.raises(ValueError):
        load(tmp_path, write(tmp_path / "bad-v2-release.json", spec), "early")


def test_v1_remains_verifiable_but_online_mapper_refuses_it(tmp_path):
    early, _ = build(tmp_path, "early")
    loaded = load(tmp_path, early, "early")
    assert loaded["strategy"]["policy"] == "P11"
    with pytest.raises(ValueError, match="only verified v2"):
        strategy_recipe_to_online_kwargs(loaded["strategy"])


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


def test_stage1_release_bound_to_lane_roster_and_actual_stage2_cutoff(tmp_path):
    e, _ = build(tmp_path, "early")
    snap = {"lane": "early", "asof_utc": DECISION, "available_at_utc": DECISION, "snapshot_sha256": "c"*64}
    args = dict(release_id=e["sha256"], lane="early", expected_members=[(n, sha256(f"early-{n}".encode()).hexdigest())
                 for n in MEMBERS], selector_bytes=b"synthetic candidate selector", code_commit=CODE,
                 source_data_sha256=SOURCE, decision_at_utc=DECISION, dynamic_causal_state=snap,
                 realtime_decision_input=dict(snap, snapshot_sha256="d"*64))
    stage1 = verify_candidate_lane_stage1(tmp_path/e["path"], **args)
    assert json.loads(stage1["verified_bytes"]["feature_generators"]["F14"]) == frozen_f14()
    f = pd.DataFrame({"F14": [.25]})
    ev = pd.DataFrame({"F14": [dict(source_id="snapshot", available_at=DECISION, value=.25)]})
    assert verify_feature_frame_stage2(stage1, f, evidence=ev.to_dict(orient="index").items(), decision_at_utc=DECISION)["rows"] == 1
    with pytest.raises(ValueError, match="cutoff"):
        verify_feature_frame_stage2(stage1, f, evidence=ev.to_dict(orient="index").items(), decision_at_utc="2026-12-02T00:00:00Z")


@pytest.mark.parametrize("bad", [[["ev_unit", "desc"], ["match_id", "asc"], ["market_key", "asc"]],
                                 [["ev_unit", "desc"], ["opportunity_key", "asc"], ["match_id", "asc"]],
                                 [["ev_unit", "desc"], ["match_id", "desc"], ["opportunity_key", "asc"]]])
def test_even_signed_v2_cannot_declare_a_different_executed_order(tmp_path, bad):
    e, _ = build(tmp_path, "early")
    with pytest.raises(ValueError, match="tie-break"):
        load(tmp_path, attach_v2(tmp_path, e, "early", tie_break=bad), "early")


def test_independent_history_receipt_binds_all_six_fields_and_actual_oof_bytes(tmp_path):
    e, _ = build(tmp_path, "early")
    strategy = load(tmp_path, attach_v2(tmp_path, e, "early"), "early")["strategy"]
    # 观察侧独立冻结，不用待验配方构造源表或六个观察字段。
    observed = dict(model_recipe_id="model-r1", feature_contract_id="feature-v1", prior_contract_id="prior-v1",
                    score_semantics="EV_unit", oof_source_id="oof-v1", clock_and_pool_id="clock-pool-v1")
    oof = tmp_path / "source.parquet"
    table = pd.DataFrame({"match_id": pd.Series([2**40], dtype="int64"), "model_recipe_id": ["model-r1"]})
    table.to_parquet(oof)
    receipt = {"history_binding": observed, "oof_sha256": sha256(oof.read_bytes()).hexdigest()}
    r = tmp_path / "oof.receipt.json"
    def check(fingerprint):
        return strategy_recipe_to_online_kwargs(strategy, history_receipt_path=r,
                    expected_history_receipt_sha256=fingerprint, history_source_path=oof)
    fingerprint = write(r, receipt)["sha256"]
    pd.testing.assert_frame_equal(check(fingerprint)["history"], table)
    assert "history" not in strategy_recipe_to_online_kwargs(strategy)
    with pytest.raises(ValueError, match="independent"):
        strategy_recipe_to_online_kwargs(strategy, history_source_path=oof)
    for key in observed:
        wrong = write(r, {**receipt, "history_binding": {**observed, key: "different"}})
        with pytest.raises(ValueError, match="history_binding"):
            check(wrong["sha256"])
        with pytest.raises(ValueError, match="mismatched bytes"):
            check(fingerprint)
    write(r, receipt)
    table.assign(model_recipe_id="another-model").to_parquet(oof)
    with pytest.raises(ValueError, match="mismatched bytes"):
        check(fingerprint)
