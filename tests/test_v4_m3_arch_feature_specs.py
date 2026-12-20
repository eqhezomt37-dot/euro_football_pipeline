"""M3.02 / M3.03 静态预注册合同。只读 JSON，不启动研究执行器。"""

import json
import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "v4/plans/m3_arch_feature_specs.json"
DEV = ["2022-23", "2023-24", "2024-25", "2025-26"]
STRESS = {
    "season": "2026-27",
    "tuning_allowed": False,
    "selection_allowed": False,
    "promotion_allowed": False,
}
GROUP_KEYS = {
    "group_id", "stage", "products", "questions", "variable", "activation",
    "fixed", "report", "arms",
}
ARM_KEYS = {"arm_id", "level"}
OPTIONAL_ARM_KEYS = {
    "views", "family_mode", "families", "requires", "domains",
    "keep_source_audit_mask", "diagnostic_only",
}
GROUP_STAGES = {
    "ARCH_VIEW_FAMILY": "M3.02",
    "ARCH_TASK_SHARING": "M3.02",
    "ARCH_MARKET_GROUPING": "M3.02",
    "ARCH_TRAIN_DOMAIN": "M3.02",
    "ARCH_TARGET": "M3.02",
    "FEATURE_FAMILY_ABLATION": "M3.03",
    "FEATURE_SCOPE": "M3.03",
    "FEATURE_PITCH_MISSING": "M3.03",
    "FEATURE_STANDINGS": "M3.03",
    "FEATURE_ODDS": "M3.03",
}


def _unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)


def _strings(seq):
    return (
        type(seq) is list
        and bool(seq)
        and all(type(item) is str and item.strip() for item in seq)
        and len(set(seq)) == len(seq)
    )


def _assert_schema(spec):
    assert set(spec) == {
        "schema", "status", "execution_allowed", "references", "constraints",
        "missing_patterns", "groups",
    }
    assert type(spec["schema"]) is int and spec["schema"] == 1
    assert spec["status"] == "PREREGISTRATION_ONLY"
    assert spec["execution_allowed"] is False
    assert _strings(spec["references"])
    for reference in spec["references"]:
        assert not Path(reference).is_absolute() and ".." not in Path(reference).parts
        assert (ROOT / reference).is_file()

    c = spec["constraints"]
    assert set(c) == {
        "id_dtype", "timezone", "product_clocks", "time_contract", "train_history_start",
        "warmup_season", "dev_seasons", "comparison_seasons", "stress", "slices",
        "card_eligibility_start", "market_quote_policy", "missing_market_policy",
        "baseline", "group_budget", "before_execution",
    }
    assert c["id_dtype"] == "int64"
    assert c["timezone"] == "UTC"
    products = _read(ROOT / "v4/products.json")["products"]
    assert c["product_clocks"] == {p: v["clock"] for p, v in products.items()}
    assert _strings(c["time_contract"]) and _strings(c["before_execution"])
    assert c["train_history_start"] == "2019-20" and c["warmup_season"] == "2021-22"
    assert c["dev_seasons"] == DEV and c["comparison_seasons"] == DEV[1:]
    assert set(c["stress"]) == set(STRESS) and c["stress"]["season"] == STRESS["season"]
    assert all(c["stress"][key] is False for key in STRESS if key != "season")
    assert c["slices"] == ["big5", "non_big5", "cup", "league"]
    assert c["card_eligibility_start"] == DEV[0]
    assert c["market_quote_policy"] == "observed_legal_only"
    assert c["missing_market_policy"] == "mask_no_synthetic_line"
    assert c["baseline"] == "frozen_product_b1"

    budget = c["group_budget"]
    assert set(budget) == {"kind", "min_arms", "max_arms", "max_finalists", "allow_cartesian_product"}
    assert budget["kind"] == "equal_budget"
    assert (budget["min_arms"], budget["max_arms"], budget["max_finalists"]) == (4, 6, 2)
    assert budget["allow_cartesian_product"] is False

    patterns = {}
    for rule in spec["missing_patterns"]:
        assert set(rule) == {"source", "field_group", "seasons", "scope", "evidence", "policy"}
        assert rule["source"] == "PitchAPI" and rule["policy"] == "permanent_missing_mask"
        assert rule["scope"].strip() and rule["evidence"] in spec["references"]
        assert rule["field_group"] not in patterns
        patterns[rule["field_group"]] = rule["seasons"]
    assert patterns == {
        "historical_context": ["2019-20", "2020-21"],
        "advanced": ["2022-23", "2023-24"],
    }

    group_ids = [group["group_id"] for group in spec["groups"]]
    assert _strings(group_ids) and set(group_ids) == set(GROUP_STAGES)
    candidate_ids = set()
    for group in spec["groups"]:
        assert set(group) == GROUP_KEYS and group["stage"] == GROUP_STAGES[group["group_id"]]
        for key in ("products", "questions", "activation", "fixed", "report"):
            assert _strings(group[key])
        assert set(group["products"]) <= set(products)
        assert all(re.fullmatch(r"Q\d{3}", q) for q in group["questions"])
        assert group["variable"].strip()
        assert {"M3.02" if group["stage"] == "M3.03" else "M3.01"} <= set(group["activation"])

        arms = group["arms"]
        assert 4 <= len(arms) <= 6
        assert arms[0]["arm_id"] == "B1" and arms[0]["level"] == "frozen_b1"
        levels = [arm["level"] for arm in arms]
        assert _strings(levels)
        for i, arm in enumerate(arms):
            assert ARM_KEYS <= set(arm) <= ARM_KEYS | OPTIONAL_ARM_KEYS
            assert re.fullmatch(r"[A-Z][A-Z0-9_]+", arm["arm_id"])
            if i:  # B1 以组为作用域；其他 ID 全文件唯一，防收据撞键。
                assert arm["arm_id"] != "B1" and arm["arm_id"] not in candidate_ids
                candidate_ids.add(arm["arm_id"])
            for key in set(arm) & {"views", "families", "requires", "domains"}:
                assert _strings(arm[key])
            for key in set(arm) & {"keep_source_audit_mask", "diagnostic_only"}:
                assert arm[key] is True
            if "family_mode" in arm:
                assert arm["family_mode"] == "frozen_b1"


@pytest.fixture
def spec():
    return _read(PLAN)


def test_spec_schema_and_fixed_b1(spec):
    _assert_schema(spec)


def test_disjoint_domain_contrasts_and_eligibility(spec):
    group = next(g for g in spec["groups"] if g["group_id"] == "ARCH_TRAIN_DOMAIN")
    assert [a["domains"] for a in group["arms"]] == [
        ["big5"], ["big5", "non_big5"], ["big5", "cup"], ["big5", "non_big5", "cup"],
    ]
    assert all("big5" in arm["domains"] for arm in group["arms"])
    assert {"big5_evaluation_keys", "sample_and_fit_budget"} <= set(group["fixed"])
    assert {"adr_006_007_scope_confirmed", "qualified_domain_by_market"} <= set(group["activation"])
    for arm in group["arms"][1:]:
        assert set(arm["requires"]) == {f"{domain}_eligibility" for domain in arm["domains"][1:]}


def test_standings_masks_and_odds_compare_only_legal_inputs(spec):
    groups = {g["group_id"]: g for g in spec["groups"]}
    standings = groups["FEATURE_STANDINGS"]
    assert "four_D94_formula_definitions" in standings["fixed"]
    assert [a["level"] for a in standings["arms"][1:3]] == ["A_exact_as_of", "B_round_freeze"]
    pitch = groups["FEATURE_PITCH_MISSING"]
    assert all(a.get("keep_source_audit_mask") is True for a in pitch["arms"][1:])
    odds = groups["FEATURE_ODDS"]
    assert "same_clock_observed_quote_identity" in odds["activation"]
    assert {a["level"][:4] for a in odds["arms"][1:]} == {"od04", "od05", "od06", "od07", "od08"}


@pytest.mark.parametrize("marker", ["tuning_allowed", "selection_allowed", "promotion_allowed"])
def test_stress_cannot_be_used_for_optimization(spec, marker):
    spec["constraints"]["stress"][marker] = True
    with pytest.raises(AssertionError):
        _assert_schema(spec)


def test_no_stress_season_in_dev(spec):
    spec["constraints"]["dev_seasons"].append(STRESS["season"])
    with pytest.raises(AssertionError):
        _assert_schema(spec)


def test_arm_cannot_override_stress_policy(spec):
    spec["groups"][0]["arms"][-1]["tuning_seasons"] = [STRESS["season"]]
    with pytest.raises(AssertionError):
        _assert_schema(spec)


@pytest.mark.parametrize("case", ["too_few", "too_many", "missing_b1", "duplicate_arm"])
def test_bad_group_is_rejected(spec, case):
    arms = spec["groups"][0]["arms"]
    if case == "too_few":
        del arms[3:]
    elif case == "too_many":
        arms.extend({"arm_id": f"EXTRA_{i}", "level": f"extra_{i}"} for i in range(2))
    elif case == "missing_b1":
        arms[0], arms[1] = arms[1], arms[0]
    else:
        spec["groups"][1]["arms"][1]["arm_id"] = arms[1]["arm_id"]
    with pytest.raises(AssertionError):
        _assert_schema(spec)
