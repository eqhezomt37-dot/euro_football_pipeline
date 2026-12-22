"""M2.04 因果时点回归；只有合成赛程、tick 和历史标签。"""
from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime, timedelta
from pathlib import Path
import json

import pytest

from matchdata.clock import (
    DecisionContext, DecisionRun, ScheduleVersion, TimedRecord, history_ready_at,
    label_before_cutoff, latest_asof, planned_cutoff, schedule_asof,
)


def ts(value):
    return datetime.fromisoformat(value)


FIXTURE = 4_200_000_000
KICKOFF = ts("2026-12-20T14:00:00+00:00")
EARLY = ts("2026-12-20T11:00:00+00:00")
SCHEDULE = ScheduleVersion(FIXTURE, "schedule:v1", KICKOFF,
                           ts("2026-12-19T10:00:00+00:00"), ts("2026-12-19T10:01:00+00:00"))


def context(*, decision=EARLY, schedule=SCHEDULE, product="big5_early", clock="early_1900"):
    return DecisionContext(product, clock, FIXTURE, decision, "snapshot:1", schedule)


def tick(source_at, available_at, *, key="bet365:corners:FT:9.25", schedule=SCHEDULE,
         value=0.86, evidence="T1"):
    return TimedRecord(FIXTURE, schedule.schedule_id, key, source_at, available_at, evidence, value,
                       collected_at=source_at if evidence == "T1" else None)


def test_three_planning_anchors_and_five_explicit_clocks():
    assert planned_cutoff("early_1900", sales_day=date(2026, 12, 20)) == EARLY
    assert planned_cutoff("live_t20", kickoff_at=KICKOFF) == ts("2026-12-20T13:40:00+00:00")
    assert planned_cutoff("sale_end_minus_180m",
                          sale_end_at=ts("2026-12-20T21:00:00+08:00")) == ts("2026-12-20T10:00:00+00:00")
    products = json.loads((Path(__file__).resolve().parents[1] / "configs/products.json").read_text())["products"]
    assert len(products) == 5
    for product, spec in products.items():
        ctx = context(product=product, clock=spec["clock"])
        assert ctx.fixture_id == 4_200_000_000
    with pytest.raises(ValueError, match="mismatched product clock"):
        context(product="zc_leadgen")


@pytest.mark.parametrize("clock, kwargs", [
    ("early_1900", {"kickoff_at": KICKOFF}),  # 禁止从开球猜早盘。
    ("live_t20", {}),
    ("sale_end_minus_180m", {"kickoff_at": KICKOFF}),  # 禁止从开球猜官方截售。
    ("sale_end_minus_180m", {"sale_end_at": datetime(2026, 12, 20, 18)}),
])
def test_no_inferred_clock(clock, kwargs):
    with pytest.raises(ValueError):
        planned_cutoff(clock, **kwargs)


def test_context_rejects_missing_or_impossible_boundary():
    with pytest.raises(ValueError, match="decision_at"):
        context(decision=None)
    with pytest.raises(ValueError, match="point-in-time violation"):
        context(decision=KICKOFF)
    with pytest.raises(ValueError, match="its own"):
        context(schedule=replace(SCHEDULE, fixture_id=FIXTURE + 1))
    with pytest.raises(ValueError, match="point-in-time violation"):
        context(schedule=replace(SCHEDULE, available_at=EARLY + timedelta(seconds=1)))
    with pytest.raises(ValueError, match="positive Int64"):
        replace(SCHEDULE, fixture_id=2**63)
    with pytest.raises(FrozenInstanceError):
        context().decision_at = KICKOFF


def test_future_injection_and_dirty_postmatch_never_backfill():
    ctx = context()
    first = tick(EARLY - timedelta(hours=1), EARLY - timedelta(hours=1))
    on_cutoff = tick(EARLY - timedelta(minutes=1), EARLY, value=0.91)
    after_cutoff = tick(EARLY, EARLY + timedelta(seconds=1), value=1.10)
    future = tick(EARLY + timedelta(minutes=4), EARLY + timedelta(minutes=4), value=1.20)
    dirty = tick(KICKOFF + timedelta(hours=2), KICKOFF + timedelta(hours=3), value=1.30)
    future_only = replace(future, key="bet365:corners:FT:9.50")
    available_on_other_line = replace(first, key="bet365:corners:FT:9.00")
    baseline = latest_asof(ctx, [first, on_cutoff, available_on_other_line])
    expanded = [future_only, after_cutoff, first, dirty, available_on_other_line, future, on_cutoff]
    assert latest_asof(ctx, expanded) == latest_asof(ctx, reversed(expanded)) == baseline
    assert baseline[on_cutoff.key] == on_cutoff
    assert future_only.key not in baseline


def test_missing_availability_or_backdated_collection_is_not_a_quote():
    with pytest.raises(ValueError, match="available_at"):
        tick(EARLY, None)
    with pytest.raises(ValueError, match="source_at"):
        tick(None, EARLY)
    with pytest.raises(ValueError, match="cannot precede"):
        tick(KICKOFF, EARLY)


def test_raw_collection_does_not_prove_decision_availability():
    vendor = EARLY - timedelta(minutes=4)
    collected = EARLY - timedelta(minutes=2)
    accepted = replace(tick(vendor, EARLY), collected_at=collected)
    delayed = replace(accepted, available_at=EARLY + timedelta(seconds=1))
    assert accepted.source_at != accepted.collected_at != accepted.available_at
    assert latest_asof(context(), [accepted]) == {accepted.key: accepted}
    assert latest_asof(context(), [delayed]) == {}
    with pytest.raises(ValueError, match="T1 requires explicit collected_at"):
        replace(accepted, collected_at=None)
    with pytest.raises(ValueError, match="between source_at and available_at"):
        replace(accepted, collected_at=EARLY + timedelta(seconds=1))


def test_delayed_execution_uses_original_actual_decision_time():
    actual = ts("2026-12-20T18:55:00+08:00")
    ctx = context(decision=actual)
    before = tick(ts("2026-12-20T10:50:00+00:00"), ts("2026-12-20T10:51:00+00:00"))
    arrived_during_retry = tick(actual, EARLY, value=1.50)
    first = DecisionRun(ctx, actual + timedelta(seconds=30))
    retry = DecisionRun(ctx, EARLY + timedelta(minutes=4), EARLY + timedelta(minutes=5))
    assert first.executed_at != retry.executed_at
    assert retry.context.decision_at < planned_cutoff("early_1900", sales_day=date(2026, 12, 20))
    assert latest_asof(retry.context, [before, arrived_during_retry]) == latest_asof(first.context, [before])
    with pytest.raises(ValueError, match="cannot precede"):
        DecisionRun(ctx, actual - timedelta(seconds=1))
    with pytest.raises(ValueError, match="cannot precede"):
        DecisionRun(ctx, EARLY, actual)


@pytest.mark.parametrize("delay", [timedelta(microseconds=1), timedelta(minutes=17), timedelta(minutes=19)])
def test_late_live_run_never_expands_frozen_t20(delay):
    cutoff = planned_cutoff("live_t20", kickoff_at=KICKOFF)
    live = context(decision=cutoff, product="big5_live", clock="live_t20")
    executed = cutoff + delay
    # 用执行时刻冒充截点不合法；按原截点迟跑合法，两者不能混写。
    with pytest.raises(ValueError, match="true T-20"):
        replace(live, decision_at=executed)
    run = DecisionRun(live, executed)
    original = tick(cutoff, cutoff)
    late = tick(KICKOFF - timedelta(minutes=3), KICKOFF - timedelta(minutes=3), value=1.90)
    # 即使延迟期间来了推迟开球的新版本，也只认原冻结赛程与原报价。
    revised = replace(SCHEDULE, schedule_id="postponed", kickoff_at=KICKOFF + timedelta(days=1),
                      source_at=cutoff, available_at=executed)
    rows = [original, late, replace(late, schedule_id=revised.schedule_id)]
    assert schedule_asof([SCHEDULE, revised], fixture_id=FIXTURE, decision_at=run.context.decision_at) == SCHEDULE
    assert latest_asof(run.context, rows) == {original.key: original}


def test_reschedule_does_not_move_old_cutoff_or_reuse_old_quote():
    old_cutoff = planned_cutoff("live_t20", kickoff_at=KICKOFF)
    later = ScheduleVersion(FIXTURE, "schedule:v2", KICKOFF + timedelta(days=2),
                            old_cutoff - timedelta(minutes=1), old_cutoff + timedelta(minutes=1))
    # 供应商时点早于截止，但晚到本系统；旧快照不变。
    assert schedule_asof([later, SCHEDULE], fixture_id=FIXTURE, decision_at=old_cutoff) == SCHEDULE
    old = context(decision=old_cutoff, product="big5_live", clock="live_t20")
    before = tick(old_cutoff - timedelta(minutes=2), old_cutoff)
    assert latest_asof(old, [before]) == {before.key: before}
    new_cutoff = planned_cutoff("live_t20", kickoff_at=later.kickoff_at)
    reingested_old = replace(SCHEDULE, available_at=new_cutoff - timedelta(minutes=1))
    assert schedule_asof([reingested_old, later, SCHEDULE], fixture_id=FIXTURE,
                         decision_at=new_cutoff) == later
    revised = DecisionContext("big5_live", "live_t20", FIXTURE, new_cutoff, "snapshot:2", later)
    assert latest_asof(revised, [before]) == {}
    new_tick = tick(new_cutoff - timedelta(minutes=1), new_cutoff, schedule=later, value=0.92)
    assert latest_asof(revised, [before, new_tick]) == {new_tick.key: new_tick}


def test_uncertain_schedule_is_not_silently_replaced():
    cancelled = ScheduleVersion(FIXTURE, "schedule:cancel", None,
                                EARLY - timedelta(minutes=1), EARLY)
    assert schedule_asof([SCHEDULE, cancelled], fixture_id=FIXTURE, decision_at=EARLY) == cancelled
    with pytest.raises(ValueError, match="active schedule"):
        context(schedule=cancelled)
    with pytest.raises(ValueError, match="conflicting schedule"):
        schedule_asof([SCHEDULE, replace(SCHEDULE, kickoff_at=KICKOFF + timedelta(days=1))],
                      fixture_id=FIXTURE, decision_at=EARLY)
    with pytest.raises(ValueError, match="no schedule"):
        schedule_asof([SCHEDULE], fixture_id=FIXTURE, decision_at=SCHEDULE.available_at - timedelta(seconds=1))


def test_proxy_evidence_not_promoted_and_unproven_tick_rejected():
    records = [tick(EARLY, EARLY, key=grade, evidence=grade) for grade in ("T1", "T2", "T3A", "T3B", "T4")]
    assert set(latest_asof(context(), records)) == {"T1"}
    assert set(latest_asof(context(), records, use="historical")) == {"T1", "T2", "T3A"}
    assert set(latest_asof(context(), records, use="proxy")) == {"T1", "T2", "T3A", "T3B"}


def test_latest_same_key_conflict_does_not_depend_on_input_order():
    original = tick(EARLY - timedelta(seconds=10), EARLY - timedelta(seconds=9))
    conflict = replace(original, value=1.25)
    latest = tick(EARLY, EARLY, value=0.92)
    with pytest.raises(ValueError, match="conflicting records"):
        latest_asof(context(), [original, conflict])
    assert latest_asof(context(), [original, conflict, latest]) == latest_asof(
        context(), [latest, conflict, original],
    )


def test_history_floor_late_labels_and_strict_train_equality():
    floor = ts("2026-12-20T16:30:00+00:00")
    late = ts("2026-12-20T17:00:00+00:00")
    assert history_ready_at(KICKOFF) == history_ready_at(KICKOFF, ts("2026-12-20T16:00:00+00:00")) == floor
    assert history_ready_at(KICKOFF, late) == late
    assert not label_before_cutoff(floor, floor)
    assert label_before_cutoff(floor, floor + timedelta(microseconds=1))
    assert not label_before_cutoff(history_ready_at(KICKOFF, late), floor + timedelta(minutes=1))
    with pytest.raises(ValueError, match="explicit_ready_at"):
        history_ready_at(KICKOFF, datetime(2026, 12, 20, 18))
