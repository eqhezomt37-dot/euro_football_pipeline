"""M3.02 / M3.03 静态预注册合同。只读 JSON，不启动研究执行器。"""

from copy import deepcopy
import json
import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "configs/plans/m3_arch_feature_specs.json"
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
    "keep_source_audit_mask", "diagnostic_only", "effective_recipe",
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


B1_DEDUP_GROUPS = ("ARCH_MARKET_GROUPING", "ARCH_TARGET", "FEATURE_STANDINGS")
MARKETS = {"goals", "corners", "cards"}
TARGET_COMPONENTS = {
    "direct_unbeaten", "marginal_line_stat_distribution", "joint_home_away_count_distribution",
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


def _recipe_key(group_id, recipe):
    """合成验证所用的有效配方身份；显示名和组内顺序不影响去重。"""
    if group_id == "ARCH_MARKET_GROUPING":
        assert set(recipe) == {"trunk_groups", "head_groups"}
        partitions = []
        for key in ("trunk_groups", "head_groups"):
            assert recipe[key] and all(_strings(members) for members in recipe[key])
            flattened = [market for members in recipe[key] for market in members]
            assert set(flattened) == MARKETS and len(flattened) == len(MARKETS)
            partitions.append(tuple(sorted(tuple(sorted(members)) for members in recipe[key])))
        return tuple(partitions)
    if group_id == "ARCH_TARGET":
        assert set(recipe) == {"components"}
        assert _strings(recipe["components"]) and set(recipe["components"]) <= TARGET_COMPONENTS
        return tuple(sorted(recipe["components"]))
    assert set(recipe) == {"point_rank", "pressure"}
    assert set(recipe.values()) <= {"exact_as_of", "round_freeze", "omitted"}
    return recipe["point_rank"], recipe["pressure"]


def _selected_arms(group, frozen_b1, constraints):
    """模拟规格声明的冻结前去重。不读真实配方，也不是生产调度入口。"""
    if frozen_b1 is None:
        return None  # HOLD：本机尚未冻结有效 B1 配方。
    group_id = group["group_id"]
    seen = {_recipe_key(group_id, frozen_b1)}
    ids = ["B1"]
    for arm in group["arms"][1:]:
        key = _recipe_key(group_id, arm["effective_recipe"])
        if key not in seen:
            seen.add(key)
            ids.append(arm["arm_id"])
        if len(ids) == constraints["min_arms"]:
            return ids
    return None  # HOLD：不能以重复配置凑够预算。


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
        "baseline", "min_arms", "max_arms", "group_budget", "before_execution",
    }
    assert c["id_dtype"] == "int64"
    assert c["timezone"] == "UTC"
    products = _read(ROOT / "configs/products.json")["products"]
    assert c["product_clocks"] == {p: v["clock"] for p, v in products.items()}
    assert _strings(c["time_contract"]) and _strings(c["before_execution"])
    assert c["train_history_start"] == "2019-20" and c["warmup_season"] == "2021-22"
    assert c["dev_seasons"] == DEV, "development seasons must match the registered set"
    assert c["comparison_seasons"] == DEV[1:]
    assert set(c["stress"]) == set(STRESS) and c["stress"]["season"] == STRESS["season"]
    for key in STRESS:
        if key != "season":
            assert c["stress"][key] is False, f"stress flag {key} must be false"
    assert c["slices"] == ["big5", "non_big5", "cup", "league"]
    assert c["card_eligibility_start"] == DEV[0]
    assert c["market_quote_policy"] == "observed_legal_only"
    assert c["missing_market_policy"] == "mask_no_synthetic_line"
    assert c["baseline"] == "frozen_product_b1"

    budget = c["group_budget"]
    assert set(budget) == {"kind", "max_finalists", "allow_cartesian_product"}
    assert budget["kind"] == "equal_budget"
    assert (c["min_arms"], c["max_arms"], budget["max_finalists"]) == (4, 6, 2)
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
        group_id = group["group_id"]
        dedup = group_id in B1_DEDUP_GROUPS
        assert set(group) == GROUP_KEYS | ({"b1_dedup"} if dedup else set())
        assert group["stage"] == GROUP_STAGES[group_id]
        for key in ("products", "questions", "activation", "fixed", "report"):
            assert _strings(group[key])
        assert set(group["products"]) <= set(products)
        assert all(re.fullmatch(r"Q\d{3}", q) for q in group["questions"])
        assert group["variable"].strip()
        assert {"M3.02" if group["stage"] == "M3.03" else "M3.01"} <= set(group["activation"])

        arms = group["arms"]
        assert len(arms) >= c["min_arms"], "arm count below the registered minimum"
        assert len(arms) <= c["max_arms"], "arm count above the registered maximum"
        assert arms[0]["arm_id"] == "B1" and arms[0]["level"] == "frozen_b1", "first arm must be frozen B1"
        levels = [arm["level"] for arm in arms]
        assert _strings(levels)
        if dedup:
            assert group["b1_dedup"] == {
                "identity": "effective_recipe",
                "selection": "first_distinct_to_min_arms",
                "unresolved": "HOLD",
            }
            assert len(arms) == c["max_arms"]
            keys = [_recipe_key(group_id, arm["effective_recipe"]) for arm in arms[1:]]
            assert len(set(keys)) == len(keys), "duplicate effective recipe"
        for i, arm in enumerate(arms):
            assert ("effective_recipe" in arm) == bool(dedup and i)
            assert ARM_KEYS <= set(arm)
            unknown_fields = sorted(set(arm) - ARM_KEYS - OPTIONAL_ARM_KEYS)
            assert not unknown_fields, f"unregistered arm fields: {', '.join(unknown_fields)}"
            assert re.fullmatch(r"[A-Z][A-Z0-9_]+", arm["arm_id"])
            if i:  # B1 以组为作用域；其他 ID 全文件唯一，防收据撞键。
                assert arm["arm_id"] != "B1" and arm["arm_id"] not in candidate_ids, "duplicate arm ID"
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
    # 先确认合法输入；突变必须命中对应字段的门禁。
    _assert_schema(spec)
    spec["constraints"]["stress"][marker] = True
    with pytest.raises(AssertionError, match=rf"^stress flag {marker} must be false(?:\n|$)"):
        _assert_schema(spec)


def test_no_stress_season_in_dev(spec):
    _assert_schema(spec)
    spec["constraints"]["dev_seasons"].append(STRESS["season"])
    with pytest.raises(AssertionError, match=r"^development seasons must match the registered set(?:\n|$)"):
        _assert_schema(spec)


def test_arm_cannot_override_stress_policy(spec):
    _assert_schema(spec)
    spec["groups"][0]["arms"][-1]["tuning_seasons"] = [STRESS["season"]]
    with pytest.raises(AssertionError, match=r"^unregistered arm fields: tuning_seasons(?:\n|$)"):
        _assert_schema(spec)


@pytest.mark.parametrize(
    "case, reason",
    [
        pytest.param("too_few", "arm count below the registered minimum", id="too_few"),
        pytest.param("too_many", "arm count above the registered maximum", id="too_many"),
        pytest.param("missing_b1", "first arm must be frozen B1", id="missing_b1"),
        pytest.param("duplicate_arm", "duplicate arm ID", id="duplicate_arm"),
    ],
)
def test_bad_group_is_rejected(spec, case, reason):
    _assert_schema(spec)
    arms = spec["groups"][0]["arms"]
    if case == "too_few":
        del arms[3:]
    elif case == "too_many":
        arms.extend({"arm_id": f"EXTRA_{i}", "level": f"extra_{i}"} for i in range(2))
    elif case == "missing_b1":
        arms[0], arms[1] = arms[1], arms[0]
    else:
        spec["groups"][1]["arms"][1]["arm_id"] = arms[1]["arm_id"]
    with pytest.raises(AssertionError, match=rf"^{re.escape(reason)}(?:\n|$)"):
        _assert_schema(spec)



@pytest.mark.parametrize("group_id", B1_DEDUP_GROUPS)
def test_frozen_b1_overlap_keeps_four_substantive_arms(spec, group_id):
    group = next(g for g in spec["groups"] if g["group_id"] == group_id)
    primary = group["arms"][1:4]
    ordered_reserve = group["arms"][4]["arm_id"]
    for i, overlapping_arm in enumerate(primary):
        b1 = deepcopy(overlapping_arm["effective_recipe"])
        # 把数组和分区顺序倒过来，验证不是靠显示名或 JSON 原始次序去重。
        for value in b1.values():
            if isinstance(value, list):
                value.reverse()
                for members in value:
                    if isinstance(members, list):
                        members.reverse()
        selected = _selected_arms(group, b1, spec["constraints"])
        assert selected == ["B1", *[arm["arm_id"] for j, arm in enumerate(primary) if j != i], ordered_reserve]
    assert _selected_arms(group, None, spec["constraints"]) is None


@pytest.mark.parametrize("group_id", B1_DEDUP_GROUPS)
def test_no_overlap_does_not_expand_search(spec, group_id):
    group = next(g for g in spec["groups"] if g["group_id"] == group_id)
    # 若 B1 已是备选之一，前三候选均不同；不展开备选，也不再加入 B1 的副本。
    b1 = group["arms"][4]["effective_recipe"]
    assert _selected_arms(group, b1, spec["constraints"]) == [arm["arm_id"] for arm in group["arms"][:4]]


def test_distinct_ids_cannot_mask_substantive_duplicate(spec):
    _assert_schema(spec)
    group = next(g for g in spec["groups"] if g["group_id"] == "ARCH_MARKET_GROUPING")
    group["arms"][-1]["effective_recipe"] = group["arms"][1]["effective_recipe"]
    with pytest.raises(AssertionError, match=r"^duplicate effective recipe(?:\n|$)"):
        _assert_schema(spec)


def test_under_budget_after_dedup_holds(spec):
    group = next(g for g in spec["groups"] if g["group_id"] == "FEATURE_STANDINGS")
    b1 = group["arms"][1]["effective_recipe"]
    del group["arms"][4:]  # 模拟两个备选都没有通过入组门禁。
    assert _selected_arms(group, b1, spec["constraints"]) is None
