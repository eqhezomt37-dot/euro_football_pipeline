"""仅合成协议变异：检查防穷举、开放季隔离和语义指纹。"""
import json
from pathlib import Path

import pytest

from legacy.m3_protocol import (
    DEV_SEASONS,
    MARKETS,
    PRODUCTS,
    SCREEN_ARMS_MAX,
    SCREEN_ARMS_MIN,
    PROTOCOL_PATH,
    STRESS_SEASON,
    load_protocol,
    protocol_semantic_sha256,
    validate_protocol,
    validate_screen_arms,
)


# 历史合同直接读取 Git 导出的 v1 原件，现役 Phase2 保留独立的拒绝断言。
V1_PROTOCOL_PATH = Path(__file__).with_name("fixtures") / "m3_preregistration_v1.yaml"


def test_default_loader_rejects_active_phase2_protocol():
    active = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8-sig"))
    assert active["protocol"]["version"] == "v4_m3_preregistration_phase2"
    with pytest.raises(ValueError, match=r"^m3\.protocol 有缺失或未登记的字段$"):
        load_protocol()


def test_default_protocol_keeps_reports_and_thresholds_separate():
    protocol = load_protocol(V1_PROTOCOL_PATH)["protocol"]
    assert protocol["data"]["dev_seasons"] == list(DEV_SEASONS)
    assert protocol["data"]["v34_comparison_seasons"] == list(DEV_SEASONS[1:])
    assert protocol["data"]["warmup_season"] == "2021-22"
    assert protocol["data"]["stress"]["season"] == STRESS_SEASON
    assert protocol["data"]["market_admission"]["admission_rule"] == "per_league_market_legal_quote"
    assert protocol["data"]["market_admission"]["earliest_season_role"] == "default_reference_only_not_hard_drop"
    assert protocol["data"]["market_admission"]["earliest_season_by_market"]["cards"] == "2022-23"
    assert protocol["data"]["market_admission"]["comparison_denominator"] == "common_valid_fixtures_only"
    assert protocol["decision"]["coverage_watch"] == {
        "relative_total": 0.90,
        "relative_single_season": 0.80,
        "action": "WARN",
    }
    assert protocol["decision"]["final_threshold_lock"]["status"] == "locked_after_m3_01"
    locked = protocol["decision"]["final_threshold_lock"]["values"]
    assert locked["big5_early"]["top_k_25pct_ci95_low_min_delta"] == -0.005
    assert locked["big5_live"]["drawdown_max_ratio"] == 1.15
    assert locked["ww_win_dd"]["hit_rate_ci95_low_min_delta"] == -0.01
    assert locked["jc_big5_2x1"]["net_return_min_delta_cny"] == -1000.0
    assert locked["zc_leadgen"]["longest_no_win_streak_max_delta"] == 5
    assert protocol["highest_evidence_status"] == "UNIT_PASS"
    assert protocol["execution"] == {
        "run_enabled": False,
        "m3_01_prerequisites": ["COV", "H07", "R1"],
        "required_code_gates": ["M2.06", "M2.07", "M2.08"],
        "registered_non_blocking_exceptions": [
            "M0.08_floor_150min_proxy",
            "M2.01_ecs_host_unobserved",
            "M2.03_no_historical_revision_ledger",
            "M2.04_no_historical_fixture_revisions",
        ],
    }


@pytest.mark.parametrize("action", ["fit", "tuning", "selection", "promotion"])
def test_exposed_season_cannot_be_enabled(action):
    protocol = load_protocol(V1_PROTOCOL_PATH)
    protocol["protocol"]["data"]["stress"][f"{action}_allowed"] = True
    with pytest.raises(ValueError, match=rf"stress\.{action}_allowed"):
        validate_protocol(protocol)


@pytest.mark.parametrize("season", ["2026-27", "26/27"])
def test_exposed_season_cannot_replace_a_dev_season(season):
    protocol = load_protocol(V1_PROTOCOL_PATH)
    protocol["protocol"]["data"]["dev_seasons"][-1] = season
    with pytest.raises(ValueError, match="dev_seasons"):
        validate_protocol(protocol)


def test_stress_cannot_be_relabelled_as_blind():
    protocol = load_protocol(V1_PROTOCOL_PATH)
    protocol["protocol"]["data"]["stress"]["role"] = "blind"
    with pytest.raises(ValueError, match="stress.role"):
        validate_protocol(protocol)


@pytest.mark.parametrize("arms", [["B1", "A2", "A3", "A4"], ["B1", "A2", "A3", "A4", "A5", "A6"]])
def test_group_accepts_four_to_six_arms_with_b1_first(arms):
    validate_screen_arms(arms)


@pytest.mark.parametrize(
    ("arms", "message"),
    [
        (["B1", "A2", "A3", "A4", "A5", "A6", "A7"], "4–6"),
        (["B1", "A2", "A3"], "4–6"),
        (["A1", "A2", "A3", "A4"], "首臂"),
        (["A1", "B1", "A3", "A4"], "首臂"),
        (["B1", "B1", "A3", "A4"], "重复"),
        (["B1", "b1", "A3", "A4"], "重复"),
        (["B1", "A2", None, "A4"], "合法 ID"),
        ("B1,A2,A3,A4", "有序"),
    ],
)
def test_group_rejects_overbudget_baseline_reordering_and_duplicate_ids(arms, message):
    with pytest.raises(ValueError, match=message):
        validate_screen_arms(arms)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("execution", "run_enabled"), True),
        (("execution", "m3_01_prerequisites"), ["COV", "R1"]),
        (("execution", "required_code_gates"), ["M2.06", "M2.07"]),
        (("execution", "registered_non_blocking_exceptions"), ["M0.08_floor_150min_proxy"]),
        (("screen", "max_arms"), 7),
        (("screen", "max_finalists"), 3),
        (("screen", "finalist_seeds"), True),
        (("screen", "seed_selection_allowed"), True),
        (("reporting", "strata"), ["big5", "cup", "league"]),
        (("data", "stress", "tuning_allowed"), 0),
        (("data", "market_admission", "admission_rule"), "global_year_hard_drop"),
        (("data", "market_admission", "comparison_denominator"), "all_rows"),
        (("data", "market_admission", "permanent_missing"), "impute"),
        (("data", "market_admission", "synthetic_quote_allowed"), True),
        (("data", "training_scope", "expanded_domain"), "default"),
        (("decision", "coverage_watch", "relative_total"), float("nan")),
        (("decision", "coverage_watch", "relative_single_season"), float("inf")),
        (("decision", "coverage_watch", "action"), "REJECT"),
        (("decision", "metric_weights"), {"accuracy": 0.3, "stability": 0.2, "returns": 0.5}),
        (("decision", "metric_weights"), {"accuracy": -1}),
        (("decision", "final_threshold_lock", "values"), {"max_hit_rate_drop": 0.02}),
        (("decision", "final_threshold_lock", "status"), "unlocked"),
        (("products", "zc_leadgen", "future_rollover_allowed"), True),
    ],
)
def test_protocol_rejects_unregistered_flags_weights_and_numeric_limits(path, value):
    protocol = load_protocol(V1_PROTOCOL_PATH)
    node = protocol["protocol"]
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(ValueError, match=path[-1]):
        protocol_semantic_sha256(protocol)


def test_protocol_rejects_missing_lane_and_unknown_override_fields():
    protocol = load_protocol(V1_PROTOCOL_PATH)
    del protocol["protocol"]["products"]["ww_win_dd"]
    with pytest.raises(ValueError, match="products"):
        validate_protocol(protocol)
    protocol = load_protocol(V1_PROTOCOL_PATH)
    protocol["protocol"]["unknown_override"] = {"2026-27": {"tuning_allowed": True}}
    with pytest.raises(ValueError, match="未登记"):
        validate_protocol(protocol)


def test_semantic_hash_ignores_crlf_bom_key_order_and_indentation(tmp_path):
    protocol = load_protocol(V1_PROTOCOL_PATH)
    lf = tmp_path / "lf.yaml"
    crlf = tmp_path / "crlf.yaml"
    lf.write_bytes(V1_PROTOCOL_PATH.read_bytes().replace(b"\r\n", b"\n"))
    reordered = json.dumps(protocol, indent=4, sort_keys=True)
    crlf.write_bytes(("\ufeff" + reordered.replace("\n", "\r\n")).encode("utf-8"))
    assert len(protocol_semantic_sha256(protocol)) == 64
    assert protocol_semantic_sha256(load_protocol(lf)) == protocol_semantic_sha256(load_protocol(crlf))


@pytest.mark.parametrize(
    ("invalid", "message"),
    [
        ('{"protocol":{"tuning_allowed":false,"tuning_allowed":true}}', "重复"),
        ('{"protocol":{"decision":{"metric_weights":NaN}}}', "非有限"),
        ('{"protocol":{"decision":{"metric_weights":Infinity}}}', "非有限"),
    ],
)
def test_loader_rejects_duplicate_keys_and_nonfinite_literals(tmp_path, invalid, message):
    path = tmp_path / "invalid.yaml"
    path.write_text(invalid, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_protocol(path)


def test_common_lane_contract_keeps_jc_hit_rate_diagnostic():
    config = load_protocol(V1_PROTOCOL_PATH)
    lanes = config["protocol"]["products"]
    assert tuple(lanes) == PRODUCTS
    assert tuple(config["protocol"]["data"]["market_admission"]["earliest_season_by_market"]) == MARKETS
    assert lanes["jc_big5_2x1"]["decision_metrics"] == ["net_ticket_return", "daily_max_drawdown"]
    assert "ticket_hit_rate" in lanes["jc_big5_2x1"]["diagnostics"]
    assert "winning_active_day_rate" in lanes["ww_win_dd"]["decision_metrics"]
    assert "longest_no_win_issue_streak" in lanes["zc_leadgen"]["decision_metrics"]


def test_json_subset_documents_and_rejects_inline_comments(tmp_path):
    source = V1_PROTOCOL_PATH.read_text(encoding="utf-8")
    assert load_protocol(V1_PROTOCOL_PATH)["format_note"] == "严格 JSON 子集 YAML，禁止行内注释"
    bad = tmp_path / "commented.yaml"
    bad.write_text(source.replace('  "protocol":', '  # JSON 不接受注释\n  "protocol":', 1), encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        load_protocol(bad)


@pytest.mark.parametrize("name", ["arch_feature", "side_products", "window_odds"])
def test_spec_templates_use_one_budget_and_product_vocabulary(name):
    path = PROTOCOL_PATH.parent / "plans" / f"m3_{name}_specs.json"
    spec = json.loads(path.read_text(encoding="utf-8"))
    assert spec["constraints"]["min_arms"] == SCREEN_ARMS_MIN
    assert spec["constraints"]["max_arms"] == SCREEN_ARMS_MAX
    assert not ({"min_initial_arms", "max_initial_arms", "min_screen_arms", "max_screen_arms"}
                & spec["constraints"].keys())
    for group in spec["groups"]:
        assert "lane_id" not in group
        assert isinstance(group["products"], list) and group["products"]
        assert set(group["products"]) <= set(PRODUCTS)
        validate_screen_arms([arm["arm_id"] for arm in group["arms"]])
