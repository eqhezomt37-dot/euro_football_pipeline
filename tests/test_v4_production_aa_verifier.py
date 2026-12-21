"""生产 A/A 纯内存独立归档样例，不接 ECS 或任何 sqlite。"""
from copy import deepcopy
from datetime import datetime, timezone

import numpy as np
import pytest

from v4.verification.production_aa_verifier import STAGES, sales_day_for, verify_production_aa

MATCH = np.int64(2**32 + 1)
CID = {"fixture_id": MATCH, "key": "corners/FT/away/+0.25/book:1/quote:9"}


def capture():
    def wrap(*rows):
        return {"complete": True, "rows": list(rows)}
    key = "pick-01"
    return {
        "source_ref": "prod/archive01", "input_snapshot": "frozen-state-v1",
        "checked_at": "2026-05-13T10:00:00+00:00",
        "scope": {"product": "big5_early", "clock": "early_1900",
                  "sales_day": "2026-05-12", "decision_at": "2026-05-12T11:00:00+00:00"},
        "stages": {
            "candidates": wrap({**CID, "payload": {"hk": 0.85}}),
            "eligible": wrap(CID.copy()),
            "ranking": wrap({**CID, "rank": 1, "score": 0.86}),
            "selected": wrap({"key": key, "members": [CID.copy()], "payload": {"stake": 1}}),
            "settlement": wrap({"key": key, "period": "regulation_90", "mature": True,
                                "last_kickoff_at": "2026-05-12T12:00:00+00:00",
                                "ready_at": "2026-05-12T15:00:00+00:00",
                                "result": {"state": "HW", "pure": 0.5, "water": 0.425}})}}


def pair():
    p = capture()
    r = deepcopy(p)
    r["source_ref"] = "replay/run01"
    return p, r


def test_five_levels_pass_no_input_mutation_large_id():
    p, r = pair()
    before = deepcopy(p)
    report = verify_production_aa(p, r)
    assert report["status"] == "PASS" and not report["missing"] and not report["differences"]
    assert report["counts"]["production"] == dict.fromkeys(STAGES, 1)
    assert p == before
    assert type(p["stages"]["ranking"]["rows"][0]["fixture_id"]) is np.int64


@pytest.mark.parametrize("stage,field,replacement,expected", [
    ("ranking", "rank", 2, [2**32 + 1, CID["key"]]),
    ("ranking", "score", 0.81, [2**32 + 1, CID["key"]]),
    ("settlement", "result", {"state": "FW", "pure": 1, "water": 0.85}, ["pick-01"])])
def test_single_key_drift(stage, field, replacement, expected):
    p, r = pair()
    r["stages"][stage]["rows"][0][field] = replacement
    report = verify_production_aa(p, r)
    assert report["status"] == "DIFF"
    assert [(d["stage"], d["key"], d["field"]) for d in report["differences"]] == [(stage, expected, field)]


@pytest.mark.parametrize("missing", STAGES)
def test_each_missing_archive_blocks_even_when_later_stages_match(missing):
    p, r = pair()
    del p["stages"][missing]
    report = verify_production_aa(p, r)
    assert report["status"] == "BLOCKED"
    assert any(f"production.{missing}" in reason for reason in report["missing"])


def test_empty_picks_explicitly_archived_are_not_missing():
    p, r = pair()
    for x in (p, r):
        for stage in ("selected", "settlement"):
            x["stages"][stage]["rows"] = []
    assert verify_production_aa(p, r)["status"] == "PASS"
    del p["stages"]["ranking"]["rows"][0]["score"]
    report = verify_production_aa(p, r)
    assert report["status"] == "BLOCKED" and any("score" in x for x in report["missing"])


def test_missing_maturity_or_extra_time_or_unobserved_payout_blocks():
    for change in ({"mature": False}, {"period": "including_extra_time"},
                   {"result": {"water": None}}, {"ready_at": "2026-05-12T13:30:00+00:00"},
                   {"ready_at": "2026-05-14T00:00:00+00:00"}):
        p, r = pair()
        for x in (p, r):
            x["stages"]["settlement"]["rows"][0].update(change)
        assert verify_production_aa(p, r)["status"] == "BLOCKED"


def test_noon_boundary_utc_and_early_anchor():
    for h, minute, expected in [(3, 59, "2026-05-11"), (4, 0, "2026-05-12")]:
        assert sales_day_for(datetime(2026, 5, 12, h, minute, tzinfo=timezone.utc)).isoformat() == expected
    p, r = pair()
    p["scope"]["decision_at"] = "2026-05-12T10:55:00+00:00"  # 触发时间不是计划锚点
    assert verify_production_aa(p, r)["status"] == "BLOCKED"


@pytest.mark.parametrize("product,clock,extra", [
    ("big5_live", "live_t20", {"fixture_id": MATCH, "kickoff_at": "2026-05-12T12:00:00+00:00",
                                "decision_at": "2026-05-12T11:40:00+00:00"}),
    ("zc_leadgen", "sale_end_minus_180m", {"sale_end_at": "2026-05-12T14:00:00+00:00",
                                         "issue_id": "26001"}),
    ("jc_big5_2x1", "early_1900", {}), ("ww_win_dd", "early_1900", {})])
def test_all_wave_scopes(product, clock, extra):
    p, r = pair()
    for x in (p, r):
        x["scope"].update(product=product, clock=clock, **extra)
    assert verify_production_aa(p, r)["status"] == "PASS"
    if product == "zc_leadgen":
        r["scope"]["issue_id"] = "26002"
    elif product == "big5_live":
        r["scope"]["fixture_id"] = np.int64(MATCH + 1)
    else:
        r["scope"]["product"] = "big5_early"
    assert verify_production_aa(p, r)["status"] == "BLOCKED"


def test_unranked_ticket_leg_or_missing_payout_row_not_parity():
    p, r = pair()
    p["stages"]["selected"]["rows"][0]["members"][0]["fixture_id"] = np.int64(MATCH + 1)
    r["stages"]["settlement"]["rows"].clear()
    report = verify_production_aa(p, r)
    assert report["status"] == "BLOCKED"
    assert any("not ranked" in x for x in report["missing"])
    assert any("roster incomplete" in x for x in report["missing"])


@pytest.mark.parametrize("field,wrong", [("source_ref", "prod/archive01"), ("input_snapshot", "other")])
def test_replay_must_be_independently_sourced_and_share_input_scope(field, wrong):
    p, r = pair()
    r[field] = wrong
    assert verify_production_aa(p, r)["status"] == "BLOCKED"


def test_large_ids_remain_distinct_above_float_precision():
    p, r = pair()
    for x, n in ((p, 2**53), (r, 2**53 + 1)):
        for stage in STAGES[:3]:
            x["stages"][stage]["rows"][0]["fixture_id"] = np.int64(n)
        x["stages"]["selected"]["rows"][0]["members"][0]["fixture_id"] = np.int64(n)
    report = verify_production_aa(p, r)
    assert report["status"] == "DIFF"
    assert {d["key"][0] for d in report["differences"] if d["stage"] == "candidates"} == {2**53, 2**53 + 1}
