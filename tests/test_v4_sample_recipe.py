"""M2 标签成熟来源凭证不被代理时间值覆盖。"""
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from v4.data.clock import DecisionContext, ScheduleVersion
from v4.infrastructure.contracts import CandidateKey
from v4.data.features.feature_registry import (
    FeatureRegistry, FeatureSpec, FeatureStage, FeatureValue, LabelReadySource, SourceEvidence,
)
from v4.prediction.sample_recipe import (
    JCLeg, JCTicketSample, Sample, SampleRecipe, SampleWindow,
    ZCIssueSample, ZCMatchSample, ZCRollover,
    prepare_fold, prepare_jc_fold, prepare_zc_fold,
)


def _sample(fixture_id, day, *, source=LabelReadySource.FLOOR_150MIN_PROXY, ready_offset=150):
    decision = datetime(2024, 12, day, 16, 40, tzinfo=timezone.utc)
    kickoff = decision + timedelta(minutes=20)
    context = DecisionContext("big5_live", "live_t20", fixture_id, decision, f"snap-{day}",
                              ScheduleVersion(fixture_id, f"agenda-{day}", kickoff,
                                              decision - timedelta(hours=2), decision - timedelta(hours=1)))
    key = CandidateKey.from_quote(fixture_id=fixture_id, clock=context.clock,
                                  available_at=decision, decision_at=decision, kickoff_at=kickoff,
                                  market="goal_line", period="full", direction="over", target="total", line=2.75)
    proof = SourceEvidence("fixtures.goals", f"result@{day}", decision)
    return Sample(key, context, "2024-25", {"prior_form": FeatureValue(0.1, (proof,))}, "全赢",
                  kickoff + timedelta(minutes=ready_offset), source, f"label-proof-{day}")


def _fold():
    registry = FeatureRegistry()
    registry.register(FeatureSpec("prior_form", "F04", ("fixtures.goals",), FeatureStage.HISTORY,
                                  "model.features.v2_loaders:build", "v1"))
    window = SampleWindow(
        datetime(2024, 12, 2, 0, tzinfo=timezone.utc), datetime(2024, 12, 2, 20, tzinfo=timezone.utc),
        datetime(2024, 12, 4, 0, tzinfo=timezone.utc), datetime(2024, 12, 5, 0, tzinfo=timezone.utc),
    )
    recipe = SampleRecipe("big5_live", "live_t20", ("prior_form",), window)
    return registry, recipe, _sample(3_100_000_001, 2), _sample(3_100_000_002, 3)


def test_proxy_ready_source_is_preserved_and_requires_exact_150_minutes():
    registry, recipe, train, validation = _fold()
    prepared, _ = prepare_fold((train,), (validation,), recipe=recipe, registry=registry)
    assert prepared[0].sample.label_ready_source is LabelReadySource.FLOOR_150MIN_PROXY
    mislabeled = _sample(3_100_000_001, 2, ready_offset=151)
    with pytest.raises(ValueError, match="proxy label maturity"):
        prepare_fold((mislabeled,), (validation,), recipe=recipe, registry=registry)


def test_unknown_label_ready_source_fails_closed():
    registry, recipe, train, validation = _fold()
    mislabeled = Sample(train.key, train.context, train.season, train.features, train.settlement,
                        train.label_ready, LabelReadySource.UNKNOWN, train.label_source)
    with pytest.raises(ValueError, match="maturity evidence"):
        prepare_fold((mislabeled,), (validation,), recipe=recipe, registry=registry)


def test_explicit_end_source_is_preserved_without_proxy_relabeling():
    registry, recipe, train, validation = _fold()
    explicit = Sample(train.key, train.context, train.season, train.features, train.settlement,
                      train.context.kickoff_at + timedelta(minutes=151),
                      LabelReadySource.EXPLICIT_END_TS, train.label_source)
    prepared, _ = prepare_fold((explicit,), (validation,), recipe=recipe, registry=registry)
    assert prepared[0].sample.label_ready_source is LabelReadySource.EXPLICIT_END_TS


def _jc_ticket(ticket_id, first_id, second_id, *, ready1=10, ready2=20,
               source1=LabelReadySource.EXPLICIT_END_TS,
               source2=LabelReadySource.EXPLICIT_END_TS,
               result1="won", result2="won", odds1=1.39, odds2=1.83):
    base = datetime(2024, 12, 2, 12, tzinfo=timezone.utc)
    return JCTicketSample(ticket_id, (
        JCLeg(first_id, result1, odds1, base + timedelta(hours=ready1), source1, kickoff_at=base),
        JCLeg(second_id, result2, odds2, base + timedelta(hours=ready2), source2, kickoff_at=base),
    ))


def test_jc_ticket_maturity_uses_later_leg_and_pnl_matches_ticket_contract():
    train = _jc_ticket("train", 3_100_000_001, 3_100_000_002)
    validation = _jc_ticket("valid", 3_100_000_003, 3_100_000_004)
    assert train.ticket_label_ready == train.legs[1].label_ready
    assert train.target == "won"
    assert train.pnl_u == pytest.approx(1.39 * 1.83 - 1.0)
    prepared, _ = prepare_jc_fold((train,), (validation,),
                                  train_cutoff_utc=datetime(2024, 12, 4, tzinfo=timezone.utc))
    assert prepared[0].pnl_u == pytest.approx(1.5437)
    losing = _jc_ticket("lost", 3_100_000_005, 3_100_000_006, result2="lost")
    assert losing.target == "lost" and losing.pnl_u == -1.0


def test_jc_rejects_unmatured_unknown_and_cross_fold_fixtures():
    cutoff = datetime(2024, 12, 4, tzinfo=timezone.utc)
    validation = _jc_ticket("valid", 3_100_000_003, 3_100_000_004)
    late = _jc_ticket("late", 3_100_000_001, 3_100_000_002, ready2=40)
    with pytest.raises(ValueError, match="strictly before"):
        prepare_jc_fold((late,), (validation,), train_cutoff_utc=cutoff)
    unknown = _jc_ticket("unknown", 3_100_000_001, 3_100_000_002,
                         source1=LabelReadySource.UNKNOWN)
    with pytest.raises(ValueError, match="unknown label"):
        prepare_jc_fold((unknown,), (validation,), train_cutoff_utc=cutoff)
    leaked = _jc_ticket("leaked", 3_100_000_003, 3_100_000_009)
    with pytest.raises(ValueError, match="same JC fixture"):
        prepare_jc_fold((validation,), (leaked,), train_cutoff_utc=cutoff)


def _zc_issue(issue_id, start_id, *, decision=None, sale_end=None, ready_day=2,
              source=LabelReadySource.EXPLICIT_END_TS, features=None, rollover=None, count=14):
    sale_end = sale_end or datetime(2024, 12, 1, 20, tzinfo=timezone.utc)
    decision = decision or sale_end - timedelta(hours=3)
    ready = datetime(2024, 12, ready_day, 12, tzinfo=timezone.utc)
    matches = tuple(ZCMatchSample(start_id + index, ("3", "1", "0")[index % 3], ready, source)
                    for index in range(count))
    return ZCIssueSample(issue_id, sale_end, decision, matches, features or {}, rollover)


def test_zc_requires_14_matches_and_sale_end_minus_three_hour_clock():
    cutoff = datetime(2024, 12, 4, tzinfo=timezone.utc)
    train = _zc_issue("100", 3_100_000_101, ready_day=2)
    validation = _zc_issue("101", 3_100_000_201, ready_day=6, sale_end=cutoff + timedelta(days=1))
    assert len(prepare_zc_fold((train,), (validation,), train_cutoff_utc=cutoff)[0][0].matches) == 14
    assert train.issue_label_ready == max(match.label_ready for match in train.matches)
    short = _zc_issue("100", 3_100_000_101, ready_day=2, count=13)
    with pytest.raises(ValueError, match="exactly 14"):
        prepare_zc_fold((short,), (validation,), train_cutoff_utc=cutoff)
    immature = _zc_issue("100", 3_100_000_101, ready_day=4)
    with pytest.raises(ValueError, match="strictly before"):
        prepare_zc_fold((immature,), (validation,), train_cutoff_utc=cutoff)
    late_decision = train.sale_end_utc - timedelta(hours=2, minutes=59)
    with pytest.raises(ValueError, match="minus 3 hours"):
        prepare_zc_fold((_zc_issue("100", 3_100_000_101, decision=late_decision),),
                        (validation,), train_cutoff_utc=cutoff)


def test_zc_rejects_future_rollover_and_cross_fold_issue_or_fixture():
    cutoff = datetime(2024, 12, 4, tzinfo=timezone.utc)
    valid = _zc_issue("100", 3_100_000_101, ready_day=2)
    other = _zc_issue("101", 3_100_000_201, ready_day=3)
    future = ZCRollover("99", valid.decision_at + timedelta(minutes=1),
                        valid.decision_at + timedelta(minutes=1), 500.0)
    with pytest.raises(ValueError, match="previous issue"):
        prepare_zc_fold((_zc_issue("100", 3_100_000_101, ready_day=2, rollover=future),),
                        (other,), train_cutoff_utc=cutoff)
    injected = _zc_issue("100", 3_100_000_101, ready_day=2,
                         features={"summary": {"jackpot_after_issue": 500.0}})
    with pytest.raises(ValueError, match="rollover fields"):
        prepare_zc_fold((injected,), (other,), train_cutoff_utc=cutoff)
    same_issue = _zc_issue("100", 3_100_000_201, ready_day=3)
    with pytest.raises(ValueError, match="same ZC issue"):
        prepare_zc_fold((valid,), (same_issue,), train_cutoff_utc=cutoff)
    same_fixture = _zc_issue("102", valid.matches[0].fixture_id, ready_day=3)
    with pytest.raises(ValueError, match="same ZC fixture"):
        prepare_zc_fold((valid,), (same_fixture,), train_cutoff_utc=cutoff)


@pytest.mark.parametrize("boundary", ["floor", "receipt"])
@pytest.mark.parametrize("offset_us", [-1, 0, 1])
def test_jc_later_of_actual_receipt_and_floor_must_precede_cutoff(boundary, offset_us):
    cutoff = datetime(2024, 12, 4, tzinfo=timezone.utc)
    ready = cutoff + timedelta(microseconds=offset_us)
    # 令两个时钟轮流成为较晚者；即使另一个已过线也不能提前使用。
    kickoff = (ready if boundary == "floor" else ready - timedelta(minutes=1)) - timedelta(minutes=150)
    receipt = ready if boundary == "receipt" else ready - timedelta(minutes=1)
    train = _jc_ticket("train", 3_100_000_001, 3_100_000_002)
    leg = replace(train.legs[0], kickoff_at=kickoff, label_ready=receipt)
    train = replace(train, legs=(leg, train.legs[1]))
    validation = _jc_ticket("valid", 3_100_000_003, 3_100_000_004)
    if offset_us >= 0:
        with pytest.raises(ValueError, match="strictly before"):
            prepare_jc_fold([train], [validation], train_cutoff_utc=cutoff)
    else:
        assert prepare_jc_fold([train], [validation], train_cutoff_utc=cutoff)[0] == (train,)
        assert train.ticket_label_ready == receipt


@pytest.mark.parametrize(("patch", "reason"), [
    ({"kickoff_at": None}, "requires kickoff_at"),
    ({"label_ready_source": LabelReadySource.FLOOR_150MIN_PROXY}, "not actual"),
])
def test_jc_missing_floor_or_real_source_is_not_proof(patch, reason):
    cutoff = datetime(2024, 12, 4, tzinfo=timezone.utc)
    train = _jc_ticket("train", 3_100_000_001, 3_100_000_002)
    train = replace(train, legs=(replace(train.legs[0], **patch), train.legs[1]))
    with pytest.raises(ValueError, match=reason):
        prepare_jc_fold([train], [_jc_ticket("val", 3_100_000_003, 3_100_000_004)], train_cutoff_utc=cutoff)


@pytest.mark.parametrize("offset", [timedelta(0), timedelta(microseconds=1), timedelta(days=1)])
def test_zc_future_or_equal_sale_excluded_despite_reported_early_results(offset):
    cutoff = datetime(2024, 12, 4, tzinfo=timezone.utc)
    train = _zc_issue("100", 3_100_000_101, sale_end=cutoff + offset)
    validation = _zc_issue("101", 3_100_000_201, ready_day=8, sale_end=cutoff + timedelta(days=2))
    with pytest.raises(ValueError, match="sale end must be strictly before"):
        prepare_zc_fold([train], [validation], train_cutoff_utc=cutoff)


@pytest.mark.parametrize("offset_us", [-1, 0, 1])
def test_zc_last_actual_result_strict_cutoff(offset_us):
    cutoff = datetime(2024, 12, 4, tzinfo=timezone.utc)
    train = _zc_issue("100", 3_100_000_101)
    last = replace(train.matches[-1], label_ready=cutoff + timedelta(microseconds=offset_us))
    train = replace(train, matches=(*train.matches[:-1], last))
    validation = _zc_issue("101", 3_100_000_201, ready_day=8, sale_end=cutoff + timedelta(days=2))
    if offset_us >= 0:
        with pytest.raises(ValueError, match="strictly before"):
            prepare_zc_fold([train], [validation], train_cutoff_utc=cutoff)
    else:
        assert prepare_zc_fold([train], [validation], train_cutoff_utc=cutoff)[0] == (train,)


def test_zc_proxy_timestamp_is_not_actual_maturity_evidence():
    train = _zc_issue("100", 3_100_000_101, source=LabelReadySource.FLOOR_150MIN_PROXY)
    with pytest.raises(ValueError, match="not actual"):
        prepare_zc_fold([train], [_zc_issue("101", 3_100_000_201)],
                        train_cutoff_utc=datetime(2024, 12, 4, tzinfo=timezone.utc))
