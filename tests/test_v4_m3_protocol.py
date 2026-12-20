"""仅合成协议变异：检查防穷举、开放季隔离和语义指纹。"""
import json

import pytest

from v4.m3_protocol import (
    DEV_SEASONS,
    PROTOCOL_PATH,
    STRESS_SEASON,
    load_protocol,
    protocol_semantic_sha256,
    validate_protocol,
    validate_screen_arms,
)


def test_default_protocol_keeps_reports_and_thresholds_separate():
    protocol = load_protocol()["protocol"]
    assert protocol["data"]["dev_seasons"] == list(DEV_SEASONS)
    assert protocol["data"]["v34_comparison_seasons"] == list(DEV_SEASONS[1:])
    assert protocol["data"]["warmup_season"] == "2021-22"
    assert protocol["data"]["stress"]["season"] == STRESS_SEASON
    assert protocol["data"]["market_admission"]["earliest_season_by_market"]["cards"] == "2022-23"
    assert protocol["decision"]["coverage_watch"] == {
        "relative_total": 0.90,
        "relative_single_season": 0.80,
        "action": "WARN",
    }
    assert protocol["decision"]["final_threshold_lock"]["values"] is None
    assert protocol["highest_evidence_status"] == "UNIT_PASS"
    assert protocol["execution"] == {"run_enabled": False, "m3_01_prerequisites": ["COV", "H07", "R1"]}


@pytest.mark.parametrize("action", ["fit", "tuning", "selection", "promotion"])
def test_exposed_season_cannot_be_enabled(action):
    protocol = load_protocol()
    protocol["protocol"]["data"]["stress"][f"{action}_allowed"] = True
    with pytest.raises(ValueError, match=rf"stress\.{action}_allowed"):
        validate_protocol(protocol)


@pytest.mark.parametrize("season", ["2026-27", "26/27"])
def test_exposed_season_cannot_replace_a_dev_season(season):
    protocol = load_protocol()
    protocol["protocol"]["data"]["dev_seasons"][-1] = season
    with pytest.raises(ValueError, match="dev_seasons"):
        validate_protocol(protocol)


def test_stress_cannot_be_relabelled_as_blind():
    protocol = load_protocol()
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
        (("screen", "max_arms"), 7),
        (("screen", "max_finalists"), 3),
        (("screen", "finalist_seeds"), True),
        (("screen", "seed_selection_allowed"), True),
        (("reporting", "strata"), ["big5", "cup", "league"]),
        (("data", "stress", "tuning_allowed"), 0),
        (("data", "market_admission", "permanent_missing"), "impute"),
        (("data", "market_admission", "synthetic_quote_allowed"), True),
        (("data", "training_scope", "expanded_domain"), "default"),
        (("decision", "coverage_watch", "relative_total"), float("nan")),
        (("decision", "coverage_watch", "relative_single_season"), float("inf")),
        (("decision", "coverage_watch", "action"), "REJECT"),
        (("decision", "metric_weights"), {"accuracy": 0.3, "stability": 0.2, "returns": 0.5}),
        (("decision", "metric_weights"), {"accuracy": -1}),
        (("decision", "final_threshold_lock", "values"), {"max_hit_rate_drop": 0.02}),
        (("products", "zc_leadgen", "future_rollover_allowed"), True),
    ],
)
def test_protocol_rejects_unregistered_flags_weights_and_numeric_limits(path, value):
    protocol = load_protocol()
    node = protocol["protocol"]
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(ValueError, match=path[-1]):
        protocol_semantic_sha256(protocol)


def test_protocol_rejects_missing_lane_and_unknown_override_fields():
    protocol = load_protocol()
    del protocol["protocol"]["products"]["ww_win_dd"]
    with pytest.raises(ValueError, match="products"):
        validate_protocol(protocol)
    protocol = load_protocol()
    protocol["protocol"]["unknown_override"] = {"2026-27": {"tuning_allowed": True}}
    with pytest.raises(ValueError, match="未登记"):
        validate_protocol(protocol)


def test_semantic_hash_ignores_crlf_bom_key_order_and_indentation(tmp_path):
    protocol = load_protocol()
    lf = tmp_path / "lf.yaml"
    crlf = tmp_path / "crlf.yaml"
    lf.write_bytes(PROTOCOL_PATH.read_bytes().replace(b"\r\n", b"\n"))
    reordered = json.dumps(protocol, indent=4, sort_keys=True)
    crlf.write_bytes(("\ufeff" + reordered.replace("\n", "\r\n")).encode("utf-8"))
    assert len(protocol_semantic_sha256()) == 64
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
