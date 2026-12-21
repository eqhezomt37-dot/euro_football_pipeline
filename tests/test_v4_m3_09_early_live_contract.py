from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import numpy as np
import pytest

from v4.data.clock import DecisionContext, ScheduleVersion, TimedRecord, planned_cutoff
from v4.infrastructure.contracts import CandidateKey
from v4.legacy.m3_09_early_live_contract import (
    EL_ARMS,
    MarketIdentity,
    Opportunity,
    Prediction,
    QuoteProof,
    compare_paired_arms,
    prepare_early_live,
)

UTC = timezone.utc
LARGE_ID = np.uint32(4_160_026_622)
SCALE = "cal-tail:fixed-scope"


def opportunity(day=1, fixture=LARGE_ID, *, season="2023-24", line_required=True):
    sales_day = date(int(season[:4]), 12, day)
    # 北京 23:00 开球，实际早盘冻结 18:55。
    kickoff = datetime(sales_day.year, 12, day, 15, tzinfo=UTC)
    early_at = planned_cutoff("early_1900", sales_day=sales_day) - timedelta(minutes=5)
    live_at = planned_cutoff("live_t20", kickoff_at=kickoff)
    published = early_at - timedelta(days=1)
    schedule = ScheduleVersion(fixture, f"schedule:{fixture}", kickoff, published, published)
    early = DecisionContext("big5_early", "early_1900", fixture, early_at, f"early:{day}", schedule)
    live = DecisionContext("big5_live", "live_t20", fixture, live_at, f"live:{day}", schedule)
    key = MarketIdentity(fixture, "corner_line" if line_required else "btts", "full",
                         "over" if line_required else "yes", "match_total", 37 if line_required else None,
                         line_required)
    return Opportunity(f"candidate:{fixture}:{day}", season, sales_day, key, early, live, SCALE)


def prediction(op, *, early, score=None, selected=True):
    ctx = op.early if early else op.live
    key = CandidateKey.from_quote(
        fixture_id=ctx.fixture_id, clock=ctx.clock, decision_at=ctx.decision_at,
        kickoff_at=ctx.kickoff_at, available_at=ctx.decision_at - timedelta(minutes=1),
        market=op.market.market, period=op.market.period, direction=op.market.direction,
        target=op.market.target,
        line=None if op.market.line_quarters is None else Decimal(op.market.line_quarters) / 4,
    )
    tick = TimedRecord(ctx.fixture_id, ctx.schedule_id, f"quote:{ctx.snapshot}",
                       ctx.decision_at - timedelta(minutes=2), ctx.decision_at - timedelta(minutes=1),
                       "T2", (1.95, 1.95))
    return Prediction(
        op.opportunity_id, op.season, ctx, key,
        "early_archive" if early else "live_real_t20", f"pred:{ctx.snapshot}", SCALE,
        (1.90 if early else 1.95) if score is None else score, selected, ctx.decision_at,
        QuoteProof(key, tick, "observed"),
        ctx.decision_at + timedelta(minutes=1) if early else None,
    )


def prepare(roster, early, live, *, purpose="dev"):
    return prepare_early_live(roster, early, live, early_confirmation_min=1.90,
                              live_confirmation_min=1.82, purpose=purpose)


def test_el0_el1_el2_el3_distinct_clocks_exact_large_id_and_threshold():
    op = opportunity()
    a, b = prediction(op, early=True), prediction(op, early=False)
    result = prepare([op], [a], [b])
    assert result.status == "OK" and len(result.common) == 1
    row = result.common[0]
    assert row.early == a and row.live == b  # EL0 早、临保持各自冻结值/选择。
    assert row.early.context.decision_at != row.live.context.decision_at
    assert row.early.quote.tick.key != row.live.quote.tick.key
    assert row.el1_confirmed is True
    assert row.el2_early_input == 1.90
    assert row.el3_live_minus_early == pytest.approx(0.05)
    assert isinstance(row.opportunity.market.fixture_id, np.int64)
    assert int(row.opportunity.market.fixture_id) == 4_160_026_622


@pytest.mark.parametrize(("left", "right"), [(1.89, 1.9), (1.9, 1.81)])
def test_double_confirmation_requires_each_frozen_threshold(left, right):
    op = opportunity()
    row = prepare([op], [prediction(op, early=True, score=left)],
                  [prediction(op, early=False, score=right)]).common[0]
    assert row.el1_confirmed is False


def test_selection_false_is_not_null_or_missing_receipt():
    op = opportunity()
    a, b = prediction(op, early=True, selected=False), prediction(op, early=False)
    result = prepare([op], [a], [b])
    assert result.common[0].el1_confirmed is False and result.status == "OK"
    incomplete = prepare([op], [replace(a, selected=None)], [b]).pairs[0]
    assert incomplete.el1_confirmed is None and incomplete.el2_early_input == 1.9
    result = prepare([op], [], [b])
    assert result.status == "HOLD" and not result.common
    row = result.pairs[0]
    assert row.early is None and row.live is b and row.el2_early_input is None
    assert row.issues == ("early:MISSING_RECEIPT",)


@pytest.mark.parametrize(("field", "value"), [
    ("fixture_id", 7), ("market", "goals_line"), ("period", "half"),
    ("target", "away_total"), ("direction", "under"), ("line_quarters", 36),
    ("line_quarters", None), ("clock", "early_1900"),
])
def test_no_cross_market_direction_line_period_fixture_or_clock_pair(field, value):
    op = opportunity()
    a, b = prediction(op, early=True), prediction(op, early=False)
    other_key = replace(b.candidate, **{field: value})
    b = replace(b, candidate=other_key, quote=replace(b.quote, candidate=other_key))
    row = prepare([op], [a], [b]).pairs[0]
    assert row.issues == ("live:CONTRACT_MISMATCH",)
    assert row.early is a and row.live is None
    assert row.el1_confirmed is row.el2_early_input is row.el3_live_minus_early is None


def test_live_prediction_or_closing_proxy_is_not_early_or_true_t20():
    op = opportunity()
    a, b = prediction(op, early=True), prediction(op, early=False)
    row = prepare([op], [b], [b]).pairs[0]
    assert row.issues == ("early:WRONG_CLOCK_SNAPSHOT_OR_ORIGIN",)
    row = prepare([op], [replace(a, context=replace(a.context, snapshot="live_relabel"))], [b]).pairs[0]
    assert row.issues == ("early:WRONG_CLOCK_SNAPSHOT_OR_ORIGIN",)
    quote = replace(b.quote, origin="proxy", tick=replace(b.quote.tick, evidence="T3B"))
    assert prepare([op], [a], [replace(b, quote=quote)]).pairs[0].issues == ("live:NON_REAL_OR_FUTURE_QUOTE",)
    assert prepare([op], [replace(a, prediction_id=b.prediction_id)], [b]).pairs[0].issues == (
        "SHARED_PREDICTION_ID",
    )


def test_strict_causal_rebuild_must_bind_historical_inputs_and_its_own_receipt():
    op = opportunity()
    a, b = prediction(op, early=True), prediction(op, early=False)
    rebuilt = replace(a, origin="early_causal_rebuild", output_available_at=None,
                      causal_rebuild_id="frozen-inputs-and-early-model")
    report = prepare([op], [rebuilt], [b])
    assert report.status == "OK" and report.pairs[0].early.origin == "early_causal_rebuild"
    assert prepare([op], [replace(rebuilt, causal_rebuild_id=None)], [b]).pairs[0].issues == (
        "early:UNPROVEN_CAUSAL_REBUILD",
    )
    assert prepare([op], [replace(rebuilt, input_available_at=b.context.decision_at)], [b]).pairs[0].issues == (
        "early:FUTURE_INPUT",
    )
    late = replace(a, output_available_at=b.context.decision_at + timedelta(seconds=1))
    assert prepare([op], [late], [b]).pairs[0].issues == ("early:EARLY_OUTPUT_NOT_AVAILABLE_TO_LIVE",)


def test_different_frozen_scales_preserve_el0_but_forbid_cross_clock_comparison():
    op = opportunity()
    a, b = prediction(op, early=True), prediction(op, early=False)
    other = replace(b, scale_id="different-fold-scale")
    row = prepare([op], [a], [other]).pairs[0]
    assert row.early is a and row.live is other and row.issues == ("SCORE_SCALE_MISMATCH",)
    assert row.el1_confirmed is row.el2_early_input is row.el3_live_minus_early is None


def test_missing_wrong_or_future_quote_remains_unpaired_no_convenience_fill():
    op = opportunity()
    a, b = prediction(op, early=True), prediction(op, early=False)
    assert prepare([op], [a], [replace(b, quote=None)]).pairs[0].issues == ("live:MISSING_QUOTE",)
    crossed = replace(b.quote, candidate=replace(b.candidate, line_quarters=38))
    assert prepare([op], [a], [replace(b, quote=crossed)]).pairs[0].issues == ("live:QUOTE_CONTRACT_MISMATCH",)
    future = replace(b.quote, tick=replace(b.quote.tick, available_at=b.context.kickoff_at))
    assert prepare([op], [a], [replace(b, quote=future)]).pairs[0].issues == ("live:NON_REAL_OR_FUTURE_QUOTE",)
    inconsistent = replace(b, input_available_at=b.quote.tick.source_at)
    assert prepare([op], [a], [inconsistent]).pairs[0].issues == ("live:INCONSISTENT_INPUT_RECEIPT",)


def test_clock_assertions_and_valid_line_free_opportunity():
    op = opportunity(line_required=False)
    assert prepare([op], [prediction(op, early=True)], [prediction(op, early=False)]).status == "OK"
    with pytest.raises(ValueError, match="quarter line"):
        replace(op.market, line_required=True)
    with pytest.raises(ValueError, match="true T-20"):
        replace(op, live=replace(op.live, decision_at=op.live.decision_at + timedelta(minutes=5)))
    with pytest.raises(ValueError, match="distinct frozen snapshots"):
        replace(op, live=replace(op.live, snapshot=op.early.snapshot))
    with pytest.raises(ValueError, match="19:00"):
        replace(op, early=replace(op.early, decision_at=op.early.decision_at + timedelta(minutes=6)))
    with pytest.raises(ValueError, match="timezone-aware"):
        replace(op, early=replace(op.early, decision_at=op.early.decision_at.replace(tzinfo=None)))
    with pytest.raises(ValueError, match="Int64"):
        replace(op.market, fixture_id=2**63)
    assert replace(op.market, fixture_id=np.uint64(2**53 + 1)).fixture_id == 2**53 + 1


def metrics_for(roster):
    return {
        arm: {row.opportunity_id: (float(i), 1.0) for row in roster}
        for i, arm in enumerate(EL_ARMS)
    }


def test_paired_arm_bootstrap_shares_complete_sales_day_roster_and_is_reproducible():
    roster = [opportunity(1), opportunity(2, fixture=LARGE_ID - 1)]
    a, b = ([prediction(op, early=role) for op in roster] for role in (True, False))
    report = prepare(roster, list(reversed(a)), b)
    metrics = metrics_for(roster)
    first = compare_paired_arms(report, metrics, seed=137, n_resamples=64)
    assert first == compare_paired_arms(report, metrics, seed=137, n_resamples=64)
    assert first.status == "OK" and first.common_count == 2
    assert list(first.versus_el0) == ["EL1", "EL2", "EL3"]
    for i, arm in enumerate(EL_ARMS[1:], 1):
        result = first.versus_el0[arm]
        assert result["difference"] == result["ci_low"] == result["ci_high"] == float(i)
        assert result["clusters"] == 2 and result["draws_used"] == 64


def test_independent_roster_holds_when_both_clocks_omit_same_row_or_extra_receipt():
    roster = [opportunity(1), opportunity(2, fixture=LARGE_ID - 1)]
    a, b = ([prediction(op, early=role) for op in roster] for role in (True, False))
    report = prepare(roster, a[:1], b[:1])
    assert report.status == "HOLD" and len(report.pairs) == 2 and len(report.common) == 1
    assert report.pairs[1].issues == ("early:MISSING_RECEIPT", "live:MISSING_RECEIPT")
    assert compare_paired_arms(report, metrics_for(roster)).reasons == ("INCOMPLETE_CLOCK_PAIRING",)
    report = prepare(roster[:1], a, b[:1])
    assert report.status == "HOLD" and report.early_extra == (roster[1].opportunity_id,)
    with pytest.raises(ValueError, match="unique"):
        prepare(roster[:1], [a[0], a[0]], b[:1])


def test_paired_metrics_preserve_missing_and_undefined_sampling():
    roster = [opportunity(1), opportunity(2, fixture=LARGE_ID - 1)]
    a, b = ([prediction(op, early=role) for op in roster] for role in (True, False))
    report = prepare(roster, a, b)
    metrics = metrics_for(roster)
    metrics["EL2"][roster[1].opportunity_id] = None
    assert compare_paired_arms(report, metrics).reasons == ("EL2:MISSING_METRIC",)
    metrics["EL2"][roster[1].opportunity_id] = (0.0, 0.0)  # 有证据未出单，非空行。
    result = compare_paired_arms(report, metrics, n_resamples=64, seed=4)
    assert result.status == "HOLD" and result.reasons == ("EL2:UNDEFINED_RESAMPLES",)
    assert result.versus_el0["EL2"]["draws_undefined"] > 0
    metrics["EL2"][roster[0].opportunity_id] = (0.0, 0.0)
    assert compare_paired_arms(report, metrics).reasons == ("EL2:ZERO_DENOMINATOR",)
    with pytest.raises(ValueError, match="exactly"):
        compare_paired_arms(report, {"EL0": metrics["EL0"]})


def test_open_season_is_diagnostic_only_never_paired_inference():
    op = opportunity(season="2026-27")
    a, b = prediction(op, early=True), prediction(op, early=False)
    with pytest.raises(ValueError, match="season role"):
        prepare([op], [a], [b])
    stress = prepare([op], [a], [b], purpose="stress")
    assert stress.status == "OK" and stress.common[0].el1_confirmed is True
    with pytest.raises(ValueError, match="stress-only"):
        compare_paired_arms(stress, metrics_for([op]))
