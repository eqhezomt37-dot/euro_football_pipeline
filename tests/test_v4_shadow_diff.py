from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json

import numpy as np
import pytest

from v4.release.shadow_diff import ShadowRow, reconcile_shadow, shadow_json, shadow_markdown


_AT = datetime(2026, 12, 7, 11, tzinfo=timezone.utc)
_BIG_ID = 2**32 - 23

_LANES = (
    ("big5_early", "early_1900", None, ("over",), (), None),
    ("big5_live", "live_t20", None, ("over",), (), None),
    ("ww_win_dd", "early_1900", None, ("win_home",), (), None),
    ("jc_big5_2x1", "early_1900", None, ("had_h", "hhad_a"), (_BIG_ID, _BIG_ID + 1), None),
    ("zc_leadgen", "sale_end_minus_180m", "rj9", (), (), "full-rj9-multi-slip-recipe"),
    ("zc_leadgen", "sale_end_minus_180m", "sfc14", ("3",) * 14, (), "full-sfc14-recipe"),
)


def _row(product="big5_early", clock="early_1900", zc_track=None, directions=("over",),
         fixture_ids=(), selection_key=None, **changes):
    kwargs = dict(product=product, clock=clock, zc_track=zc_track, directions=directions,
                  fixture_ids=fixture_ids, selection_key=selection_key, wave_id="wave-1",
                  decision_at=_AT, snapshot="frozen-legal-input", unit_id=np.uint32(_BIG_ID),
                  opportunity_id="stable-opportunity", selected=True, settlement="won", net_return=1.0)
    if product != "zc_leadgen":
        kwargs.update(price_basis="observed", hk_odds=.85, quote_id="quote-1")
    return ShadowRow(**{**kwargs, **changes})


def _lane(report, product="big5_early", track=None):
    value = report["products"][product]
    return value[track] if track else value


@pytest.mark.parametrize(("product", "clock", "track", "directions", "fixture_ids", "selection_key"), _LANES)
def test_identical_logs_zero_diff(product, clock, track, directions, fixture_ids, selection_key):
    row = _row(product, clock, track, directions, fixture_ids, selection_key)
    report = reconcile_shadow([row], [row])
    lane = _lane(report, product, track)
    assert (lane["status"], lane["different_rows"], lane["common_inputs"]) == ("MATCH", 0, 1)
    assert lane["common_hit"]["rate_delta"] == 0 and lane["common_hit"]["denominator"] == 1
    assert lane["common_return"]["delta"] == 0 and lane["common_return"]["denominator"] == 1
    assert json.loads(shadow_json(report)) == report
    markdown = shadow_markdown(report)
    assert (f"{product}/{track}" if track else product) in markdown
    assert markdown.count("zc_leadgen/") == 2


def test_direction_flip_does_not_use_a_mutable_quote_as_identity():
    before = _row()
    after = replace(before, directions=("under",), hk_odds=.92, quote_id="opposite-quote",
                    settlement="lost", net_return=-1.0)
    lane = _lane(reconcile_shadow([before], [after]))
    assert lane["common_inputs"] == lane["different_rows"] == 1
    assert "direction_reversal" in lane["flag_counts"] and "odds_drift" not in lane["flag_counts"]
    assert lane["common_hit"]["rate_delta"] == -1
    assert lane["common_return"]["delta"] == -2
    assert lane["rows"][0]["incumbent"]["directions"] == ["over"]
    assert lane["rows"][0]["candidate"]["directions"] == ["under"]


def test_jc_ticket_matches_leg_ids_independent_of_rank_and_display_ticket_number():
    row = _row(*_LANES[3])
    reversed_order = replace(row, unit_id=_BIG_ID - 1, fixture_ids=row.fixture_ids[::-1],
                             directions=row.directions[::-1])
    identical = _lane(reconcile_shadow([row], [reversed_order]), row.product)
    assert identical["status"] == "MATCH" and identical["common_hit"]["denominator"] == 1
    changed_leg = replace(reversed_order, directions=("had_a", "hhad_a"))
    changed = _lane(reconcile_shadow([row], [changed_leg]), row.product)
    assert changed["flag_counts"]["direction_reversal"] == 1
    assert changed["rows"][0]["identity_ids"] == [_BIG_ID, _BIG_ID + 1]


def test_missing_row_is_not_conflated_with_a_confirmed_missed_or_extra_pick():
    hit = _row()
    no_pick = replace(hit, selected=False, settlement=None, net_return=None)
    absent = _lane(reconcile_shadow([hit], []))
    assert absent["status"] == "HOLD"
    assert absent["flag_counts"] == {"missing_candidate_receipt": 1}
    assert absent["common_inputs"] == absent["common_return"]["denominator"] == 0
    missed = _lane(reconcile_shadow([hit], [no_pick]))
    assert missed["flag_counts"] == {"missed_pick": 1}
    assert missed["common_inputs"] == missed["common_return"]["denominator"] == 1
    assert missed["common_hit"]["denominator"] == 0 and missed["common_return"]["delta"] == -1
    extra = _lane(reconcile_shadow([no_pick], [hit]))
    assert extra["flag_counts"] == {"extra_pick": 1}
    assert extra["common_return"]["delta"] == 1


def test_missing_odds_remains_null_not_zero_even_with_equal_settlements():
    before = _row()
    unknown = replace(before, hk_odds=None, quote_id=None)
    report = reconcile_shadow([before], [unknown])
    lane = _lane(report)
    assert lane["status"] == "HOLD" and lane["flag_counts"]["quote_missing"] == 1
    assert "odds_drift" not in lane["flag_counts"]
    observed = json.loads(shadow_json(report))["products"]["big5_early"]["rows"][0]
    assert observed["incumbent"]["hk_odds"] == .85 and observed["candidate"]["hk_odds"] is None


def test_threshold_boundary_and_like_for_like_water_drift():
    before = _row(score=.50, threshold=.50, score_basis="selector-score")
    after = replace(before, threshold=.51, hk_odds=.90, quote_id="quote-2")
    lane = _lane(reconcile_shadow([before], [after]))
    assert {"threshold_changed", "threshold_crossing", "odds_drift"} <= lane["flag_counts"].keys()
    assert lane["rows"][0]["incumbent"]["threshold_pass"] is True
    assert lane["rows"][0]["candidate"]["threshold_pass"] is False
    # 两个分数尺度不同，仍记录阈值变化，但不假称同一量纲的越线。
    comparison = _lane(reconcile_shadow([before], [replace(after, score_basis="different-head")]))
    assert "threshold_basis_changed" in comparison["flag_counts"]
    assert "threshold_crossing" not in comparison["flag_counts"]


def test_quotes_from_a_different_basis_do_not_count_as_water_drift():
    row = _row()
    other = replace(row, price_basis="estimated", hk_odds=.99)
    flags = _lane(reconcile_shadow([row], [other]))["flag_counts"]
    assert "price_basis_changed" in flags and "odds_drift" not in flags


def test_missing_cash_is_not_zero_and_big5_push_is_unbeaten():
    row = _row(settlement="push", net_return=0)
    missing_cash = replace(row, net_return=None)
    lane = _lane(reconcile_shadow([row], [missing_cash]))
    assert lane["common_hit"]["incumbent_hits"] == lane["common_hit"]["candidate_hits"] == 1
    assert lane["common_return"]["denominator"] == 0 and lane["common_return"]["delta"] is None
    assert lane["flag_counts"]["net_return_missing"] == 1


@pytest.mark.parametrize("mutations", [{"snapshot": "other"}, {"decision_at": _AT + timedelta(minutes=1)}])
def test_wrong_frozen_input_is_not_comparable(mutations):
    row = _row()
    lane = _lane(reconcile_shadow([row], [replace(row, **mutations)]))
    assert lane["flag_counts"] == {"input_mismatch": 1}
    assert lane["common_inputs"] == lane["common_hit"]["denominator"] == lane["common_return"]["denominator"] == 0


def test_duplicate_canonical_held_and_reordered_input_stays_deterministic():
    a = _row()
    b = replace(a, unit_id=_BIG_ID + 1, fixture_ids=())
    with pytest.raises(ValueError, match="duplicate"):
        reconcile_shadow([a, a], [b])
    left, right = reconcile_shadow([b, a], [a, b]), reconcile_shadow([a, b], [b, a])
    assert left == right
    rows = _lane(left)["rows"]
    assert isinstance(a.unit_id, np.int64) and a.unit_id > 2**31
    assert [item["identity_ids"][0] for item in rows] == [_BIG_ID, _BIG_ID + 1]
    assert all(item["incumbent"]["unit_id"] == item["candidate"]["unit_id"] for item in rows)


def test_zc_rj9_and_sfc14_do_not_pair_on_same_issue_number():
    rj9, sfc14 = _row(*_LANES[-2]), _row(*_LANES[-1])
    report = reconcile_shadow([rj9, sfc14], [sfc14])
    assert _lane(report, "zc_leadgen", "rj9")["status"] == "HOLD"
    assert _lane(report, "zc_leadgen", "sfc14")["status"] == "MATCH"
    assert _lane(report, "ww_win_dd")["status"] == "NOT_PROVIDED"


@pytest.mark.parametrize("changes", [
    {"unit_id": float(_BIG_ID)}, {"unit_id": 2**63}, {"unit_id": True},
    {"clock": "live_t20"}, {"decision_at": datetime(2026, 12, 7)},
    {"hk_odds": float("nan")}, {"decimal_odds": .5}, {"snapshot": ""},
])
def test_invalid_identity_clock_or_price_rejected(changes):
    # 参数通过 replace 进入同一公开校验入口。
    with pytest.raises(ValueError):
        replace(_row(), **changes)


@pytest.mark.parametrize(("changes", "flag"), [
    ({"settlement": None, "net_return": None}, "settlement_missing"),
    ({"net_return": None}, "net_return_missing"),
])
def test_matching_incomplete_receipts_hold_not_match(changes, flag):
    row = replace(_row(), **changes)
    lane = _lane(reconcile_shadow([row], [row]))
    assert lane["status"] == "HOLD" and lane["flag_counts"] == {flag: 1}
    assert lane["common_return"]["denominator"] == 0


def test_two_confirmed_nonselections_are_not_missing_cash_or_quotes():
    no_pick = _row(selected=False, settlement=None, net_return=None, hk_odds=None, quote_id=None)
    report = reconcile_shadow([no_pick], [no_pick])
    lane = _lane(report)
    assert report["coverage_scope"] == "provided_log_union_only"
    assert lane["status"] == "MATCH" and lane["flag_counts"] == {}
    assert lane["common_hit"]["denominator"] == 0
    assert lane["common_return"]["denominator"] == 1 and lane["common_return"]["delta"] == 0
