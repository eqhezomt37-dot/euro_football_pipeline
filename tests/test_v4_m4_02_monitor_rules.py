"""合成监控与通知意向回归，不运行调度、SMTP、部署或资产写入。"""
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from v4.legacy.m3_protocol import PRODUCTS
from v4.release.m4_02_monitor_rules import (
    DIMENSIONS, Advice, DegradationProof, MonitorKey, MonitorRule, NoticeKind,
    Observation, Signal, Stage, advance_monitor,
)

BASE = datetime(2026, 11, 16, 15, 58, tzinfo=timezone.utc)
M = timedelta(minutes=1)
KEY = MonitorKey("big5_live", "data", "same_time_quotes", "live_t20")
RULE = MonitorRule(KEY, "reviewed-rule-r1", True, 2, 3, 2, 3 * M, 10 * M)


def _obs(minute, signal, *, key=KEY):
    return Observation(key, BASE + minute * M, signal, None if signal == Signal.UNKNOWN else f"sample-{minute}")


def _step(minute, signal, previous=None, *, rule=RULE, proof=None):
    return advance_monitor(rule, _obs(minute, signal, key=rule.key),
                           previous.state if previous is not None else None, degradation=proof)


def _proof(*, key=KEY, policy_id=RULE.policy_id, first=-1, last=8):
    return DegradationProof(key, policy_id, BASE + first * M, BASE + last * M, "manual-validated-run-48")


def test_all_five_states_and_alert_transition_bypass_cooldown():
    normal = _step(0, Signal.HEALTHY)
    observe = _step(1, Signal.BREACH, normal)
    confirmed = _step(2, Signal.BREACH, observe)
    severe = _step(3, Signal.BREACH, confirmed)
    first_clean = _step(4, Signal.HEALTHY, severe)
    recovery = _step(5, Signal.HEALTHY, first_clean)
    normal_again = _step(6, Signal.HEALTHY, recovery)
    assert [r.state.stage for r in (normal, observe, confirmed, severe, first_clean, recovery, normal_again)] == [
        Stage.NORMAL, Stage.OBSERVE, Stage.CONFIRMED, Stage.SEVERE, Stage.SEVERE, Stage.RECOVERY, Stage.NORMAL,
    ]
    assert normal.notice is observe.notice is first_clean.notice is normal_again.notice is None
    assert confirmed.notice.kind == NoticeKind.FIRST
    assert severe.notice.kind == NoticeKind.ESCALATED
    assert recovery.notice.kind == NoticeKind.RECOVERED
    assert observe.advice == Advice.INVESTIGATE
    assert confirmed.advice == severe.advice == Advice.REVIEW_PAUSE
    assert recovery.advice == normal_again.advice == Advice.NONE


def test_reminder_window_is_half_open_and_resets_only_when_notice_is_emitted():
    severe = _step(0, Signal.CRITICAL)
    assert severe.notice.kind == NoticeKind.FIRST
    below = None
    for minute in range(1, 10):
        below = _step(minute, Signal.BREACH, below or severe)
        assert below.notice is None and below.state.last_notice_at == BASE
    exact = _step(10, Signal.BREACH, below)
    assert exact.notice.kind == NoticeKind.PERSISTENT
    assert exact.notice.dedup_key == (KEY, BASE + 10 * M, NoticeKind.PERSISTENT)
    assert _step(11, Signal.BREACH, exact).notice is None


def test_reopened_incident_emits_first_notice_without_waiting_for_previous_window():
    incident = _step(0, Signal.CRITICAL)
    recovering = _step(2, Signal.HEALTHY, _step(1, Signal.HEALTHY, incident))
    reopened = _step(3, Signal.CRITICAL, recovering)
    assert recovering.state.stage == Stage.RECOVERY
    assert reopened.notice.kind == NoticeKind.FIRST
    assert reopened.notice.dedup_key != incident.notice.dedup_key


def test_unknown_cannot_confirm_or_recover():
    unknown = _step(0, Signal.UNKNOWN)
    assert unknown.state.stage == Stage.OBSERVE and unknown.notice is None
    watch = _step(1, Signal.BREACH, unknown)
    unknown = _step(2, Signal.UNKNOWN, watch)
    assert _step(3, Signal.BREACH, unknown).state.stage == Stage.OBSERVE
    incident = _step(1, Signal.CRITICAL)
    clean = _step(2, Signal.HEALTHY, incident)
    unknown = _step(3, Signal.UNKNOWN, clean)
    assert unknown.state.stage == Stage.SEVERE
    assert unknown.notice is None and unknown.state.consecutive_healthy == 0
    clean = _step(4, Signal.HEALTHY, unknown)
    assert clean.state.stage == Stage.SEVERE
    assert _step(5, Signal.HEALTHY, clean).notice.kind == NoticeKind.RECOVERED


def test_large_gap_breaks_streak_in_both_directions_but_never_clears_incident():
    watch = _step(0, Signal.BREACH)
    assert _step(3, Signal.BREACH, watch).state.stage == Stage.CONFIRMED
    assert _step(4, Signal.BREACH, watch).state.stage == Stage.OBSERVE
    severe = _step(0, Signal.CRITICAL)
    clean = _step(1, Signal.HEALTHY, severe)
    broken = _step(5, Signal.HEALTHY, clean)
    assert broken.state.stage == Stage.SEVERE and broken.state.consecutive_healthy == 1
    assert _step(6, Signal.HEALTHY, broken).state.stage == Stage.RECOVERY


def test_utc_duplicates_are_idempotent_and_same_slot_conflict_or_old_events_rejected():
    o = _obs(2, Signal.CRITICAL)
    east = timezone(timedelta(hours=8))
    a = advance_monitor(RULE, replace(o, observed_at=o.observed_at.astimezone(east)))
    b = advance_monitor(RULE, o, a.state)
    assert o.observed_at.date().day == 16 and o.observed_at.astimezone(east).date().day == 17
    assert a.notice.observed_at == o.observed_at
    assert a.state is b.state and b.notice is None
    with pytest.raises(ValueError, match="out-of-order"):
        _step(1, Signal.CRITICAL, a)
    with pytest.raises(ValueError, match="conflicting"):
        _step(2, Signal.HEALTHY, a)
    with pytest.raises(ValueError, match="conflicting"):
        advance_monitor(RULE, replace(o, evidence="changed"), a.state)
    with pytest.raises(ValueError, match="timezone-aware"):
        replace(o, observed_at=o.observed_at.replace(tzinfo=None))


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_each_dimension_tracks_own_statistics_without_tuning_switching_or_pausing(dimension):
    key = replace(KEY, dimension=dimension)
    rule = replace(RULE, key=key, hard_gate=False)
    severe = _step(0, Signal.CRITICAL, rule=rule, proof=_proof(key=key))
    assert severe.state.stage == Stage.SEVERE and severe.notice.kind == NoticeKind.FIRST
    assert severe.advice == Advice.INVESTIGATE
    assert set(Advice) == {
        Advice.NONE, Advice.INVESTIGATE, Advice.REVIEW_VALIDATED_DEGRADATION, Advice.REVIEW_PAUSE,
    }


@pytest.mark.parametrize("product", PRODUCTS)
def test_each_product_has_separate_state_and_alert_key(product):
    old = _step(0, Signal.CRITICAL)
    key = replace(KEY, product=product, metric="snapshot")
    rule = replace(RULE, key=key)
    new = _step(1, Signal.CRITICAL, rule=rule)
    assert old.notice.dedup_key != new.notice.dedup_key
    assert new.notice.key == key
    with pytest.raises(ValueError, match="keys"):
        _step(1, Signal.CRITICAL, old, rule=rule)
    with pytest.raises(ValueError, match="keys"):
        advance_monitor(rule, _obs(1, Signal.CRITICAL))
    with pytest.raises(ValueError, match="versions"):
        _step(1, Signal.CRITICAL, old, rule=replace(RULE, policy_id="r2"))


def test_only_current_exact_verified_degradation_proof_can_change_advice():
    good = _proof(first=0, last=2)
    assert _step(0, Signal.CRITICAL, proof=good).advice == Advice.REVIEW_VALIDATED_DEGRADATION
    for proof in (
        None, _proof(first=1), _proof(last=0), _proof(key=replace(KEY, product="ww_win_dd")),
        _proof(key=replace(KEY, dimension="run")), _proof(key=replace(KEY, scope="different")),
        _proof(key=replace(KEY, metric="other")), _proof(policy_id="stale-rule"),
    ):
        assert _step(0, Signal.CRITICAL, proof=proof).advice == Advice.REVIEW_PAUSE
    assert _step(2, Signal.CRITICAL, proof=good).advice == Advice.REVIEW_PAUSE


def test_bad_policy_inputs_do_not_disable_statistical_protection():
    with pytest.raises(ValueError, match="never a hard gate"):
        replace(RULE, key=replace(KEY, dimension="market"))
    for params in ({"confirm_after": True}, {"severe_after": 2}, {"recover_after": 0},
                   {"reminder_window": timedelta(0)}, {"max_observation_gap": 1}, {"policy_id": ""}):
        with pytest.raises(ValueError):
            replace(RULE, **params)
    with pytest.raises(ValueError, match="explicit evidence"):
        replace(_obs(0, Signal.HEALTHY), evidence=None)
    with pytest.raises(ValueError, match="degradation"):
        _proof(first=4, last=4)
