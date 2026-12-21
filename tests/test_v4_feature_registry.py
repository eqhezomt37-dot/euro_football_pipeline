"""M2.06/.07 合成配方与时点回归；不读 SQLite、Parquet 或模型。"""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

import pytest

from v4.data.clock import DecisionContext, ScheduleVersion
from v4.infrastructure.contracts import CandidateKey
from v4.data.features.feature_registry import (
    FeatureRegistry, FeatureSpec, FeatureStage, FeatureValue, FeatureValueStatus, LabelReadySource,
    MissingPolicy, SourceEvidence,
)
from v4.prediction.sample_recipe import (
    Sample, SampleRecipe, SampleWindow, WeightRecipe, five_state_target, prepare_fold,
)


def utc(day, hour=16, minute=40):
    return datetime(2024, 12, day, hour, minute, tzinfo=timezone.utc)


def _spec(name="prior_form", **changes):
    return replace(FeatureSpec(name, "F04", ("fixtures.goals", "stats.minutes"),
                               FeatureStage.HISTORY, "model.features.v2_loaders:build", "v1"), **changes)


def _feature(when, value=0.0):
    return FeatureValue(value, (SourceEvidence("fixtures.goals", "result@rev4", when),
                                SourceEvidence("stats.minutes", "minutes@rev7", when)))


def _sample(fixture_id, day, *, season="2024-25", side="over", result="半赢"):
    decision_at = utc(day)
    kickoff = decision_at + timedelta(minutes=20)
    schedule = ScheduleVersion(fixture_id, f"agenda-{day}", kickoff, utc(day, 9), utc(day, 10))
    ctx = DecisionContext("big5_live", "live_t20", fixture_id, decision_at, f"snap-{day}", schedule)
    key = CandidateKey.from_quote(fixture_id=fixture_id, clock=ctx.clock,
                                  available_at=decision_at, decision_at=decision_at, kickoff_at=kickoff,
                                  market="goal_line", period="full", direction=side, target="total", line=2.75)
    return Sample(key, ctx, season, {"prior_form": _feature(decision_at)}, result,
                  kickoff + timedelta(hours=3), LabelReadySource.EXPLICIT_END_TS,
                  f"result-proof-{day}")


@pytest.fixture
def fold():
    registry = FeatureRegistry()
    registry.register(_spec())
    recipe = SampleRecipe("big5_live", "live_t20", ("prior_form",),
                          SampleWindow(utc(1), utc(4), utc(7), utc(8)))
    train = _sample(3_100_000_001, 2)
    test = _sample(3_100_000_002, 5, result="走盘")
    return registry, recipe, train, test


def test_registry_keeps_frozen_order_and_explicit_null(fold):
    registry, _, train, _ = fold
    registry.register(_spec("fallback", missing=MissingPolicy.ALLOW_NULL))
    evidence = train.features["prior_form"].evidence
    values = {**train.features, "fallback": FeatureValue(None, evidence)}
    assert registry.validate(("fallback", "prior_form"), values, train.context) == (None, 0.0)
    with pytest.raises(ValueError, match="duplicate feature"):
        registry.register(_spec(version="v2"))
    with pytest.raises(ValueError, match="must match"):
        registry.validate(("fallback", "prior_form"), train.features, train.context)


@pytest.mark.parametrize("change", (
    {"sources": ("same", "same")}, {"sources": ()}, {"family": "F15"}, {"stage": "history"},
))
def test_invalid_definition_rejected(change):
    with pytest.raises(ValueError):
        _spec(**change)


@pytest.mark.parametrize("proof_case", (
    "missing", "wrong_source", "duplicate_source", "no_identity", "unknown_time", "future", "naive_time",
))
def test_dependency_evidence_is_not_optional_for_evidenced_value(fold, proof_case):
    registry, recipe, train, test = fold
    decision = train.context.decision_at
    valid, second = train.features["prior_form"].evidence
    proofs = {
        "missing": (),
        "wrong_source": (valid, replace(second, source="different.minutes")),
        "duplicate_source": (valid, valid),
        "no_identity": (valid, replace(second, record_id="")),
        "unknown_time": (valid, replace(second, available_at=None)),
        "future": (valid, replace(second, available_at=decision + timedelta(microseconds=1))),
        "naive_time": (valid, replace(second, available_at=decision.replace(tzinfo=None))),
    }[proof_case]
    row = replace(train, features={"prior_form": FeatureValue(0, proofs)})
    with pytest.raises(ValueError, match="source|available_at"):
        prepare_fold((row,), (test,), recipe=recipe, registry=registry)


def test_static_dependency_may_omit_time_but_not_falsify_time(fold):
    registry, _, train, _ = fold
    registry.register(_spec("static_rule", requires_available_at=False))
    value = FeatureValue(1, tuple(replace(e, available_at=None) for e in train.features["prior_form"].evidence))
    assert registry.validate(("static_rule",), {"static_rule": value}, train.context) == (1,)
    future = replace(value, evidence=(replace(value.evidence[0], available_at=utc(7)), value.evidence[1]))
    with pytest.raises(ValueError, match="after decision"):
        registry.validate(("static_rule",), {"static_rule": future}, train.context)


@pytest.mark.parametrize(("settlement", "target"), [
    ("全赢", "FW"), ("半赢", "HW"), ("走盘", "P"), ("半输", "HL"), ("全输", "FL"),
])
def test_five_state_outcomes_remain_distinct(settlement, target):
    assert five_state_target(settlement) == target


@pytest.mark.parametrize("settlement", [None, "取消", "待结算", 0])
def test_missing_or_void_result_is_not_a_push(settlement):
    with pytest.raises(ValueError, match="settled outcome"):
        five_state_target(settlement)


def test_label_just_before_cutoff_is_legal_but_equal_or_later_is_not(fold):
    registry, recipe, train, test = fold
    cutoff = recipe.window.train_cutoff
    one = timedelta(microseconds=1)
    # 转时区不改变同一瞬间的严格不等式。
    utc8 = timezone(timedelta(hours=8))
    before = replace(train, label_ready=(cutoff - one).astimezone(utc8))
    fit, held = prepare_fold((before,), (test,), recipe=recipe, registry=registry)
    assert (fit[0].sample.key.fixture_id, held[0].target) == (3_100_000_001, "P")
    for bad in (cutoff.astimezone(utc8), cutoff + one):
        with pytest.raises(ValueError, match="maturity"):
            prepare_fold((replace(train, label_ready=bad),), (test,), recipe=recipe, registry=registry)
    explicit_below_floor = replace(
        train, label_ready=train.context.kickoff_at + timedelta(minutes=149),
    )
    with pytest.raises(ValueError, match="150-minute floor"):
        prepare_fold((explicit_below_floor,), (test,), recipe=recipe, registry=registry)
    explicit_at_floor = replace(
        train, label_ready=train.context.kickoff_at + timedelta(minutes=150),
    )
    assert (prepare_fold((explicit_at_floor,), (test,), recipe=recipe, registry=registry)[0][0]
            .sample.label_ready_source is LabelReadySource.EXPLICIT_END_TS)


def test_late_held_out_label_cannot_enter_early_report(fold):
    registry, recipe, train, test = fold
    with pytest.raises(ValueError, match="maturity"):
        prepare_fold((train,), (replace(test, label_ready=recipe.window.report_cutoff),),
                     recipe=recipe, registry=registry)


def test_reschedule_and_side_change_cannot_hide_same_fixture(fold):
    registry, recipe, train, _ = fold
    same_fixture = _sample(train.key.fixture_id, 5, side="under")
    assert same_fixture.key != train.key
    with pytest.raises(ValueError, match="same canonical fixture"):
        prepare_fold((train,), (same_fixture,), recipe=recipe, registry=registry)


def test_context_identity_and_duplicate_keys_are_rejected(fold):
    registry, recipe, train, test = fold
    mismatch = replace(train, key=replace(train.key, fixture_id=6))
    with pytest.raises(ValueError, match="frozen context"):
        prepare_fold((mismatch,), (test,), recipe=recipe, registry=registry)
    with pytest.raises(ValueError, match="duplicate canonical"):
        prepare_fold((train, train), (test,), recipe=recipe, registry=registry)


def test_open_season_and_future_decision_cannot_enter_tuning(fold):
    registry, recipe, train, test = fold
    with pytest.raises(ValueError, match="stress-only"):
        prepare_fold((replace(train, season="2026-27"),), (test,), recipe=recipe, registry=registry)
    with pytest.raises(ValueError, match="stress-only"):
        prepare_fold((train,), (replace(test, season="2026-27"),), recipe=recipe, registry=registry)
    with pytest.raises(ValueError, match="outside"):
        prepare_fold((_sample(3_100_000_001, 6),), (test,), recipe=recipe, registry=registry)


def test_baseline_decay_and_fixture_balance_do_not_weight_validation(fold):
    registry, recipe, older, test = fold
    other_side = replace(older, key=replace(older.key, direction="under"))
    newer = _sample(3_100_000_003, 3)
    rows = (older, other_side, newer)
    fit, held = prepare_fold(rows, (test,), recipe=recipe, registry=registry)
    assert [row.weight for row in fit] == [1.0, 1.0, 1.0]
    assert held[0].weight is None
    adapted = replace(recipe, weights=WeightRecipe(half_life_days=1, balance_fixtures=True))
    fit, held = prepare_fold(rows, (test,), recipe=adapted, registry=registry)
    assert [row.weight for row in fit] == [0.125, 0.125, 0.5]
    assert held[0].weight is None and held[0].features == (0.0,)
    with pytest.raises(ValueError, match="maturity"):
        prepare_fold((replace(older, label_source=""), newer), (test,), recipe=adapted, registry=registry)


@pytest.mark.parametrize("half_life", [0, -1, float("nan"), float("inf"), True])
def test_invalid_half_life_is_rejected(half_life):
    with pytest.raises(ValueError, match="half_life"):
        WeightRecipe(half_life)


@pytest.mark.parametrize("invalid", [float("nan"), Decimal("Infinity"), {"Null": True}])
def test_null_and_scalar_are_not_inferred_from_invalid_values(fold, invalid):
    registry, recipe, train, test = fold
    untrusted = replace(train, features={"prior_form": _feature(train.context.decision_at, invalid)})
    with pytest.raises(ValueError, match="explicit null"):
        prepare_fold((untrusted,), (test,), recipe=recipe, registry=registry)


def test_direct_candidate_constructor_cannot_bypass_int64_or_quarter_grid(fold):
    registry, recipe, _, test = fold
    small = _sample(1, 2)
    boolean_fixture = replace(small, key=replace(small.key, fixture_id=True))
    with pytest.raises(ValueError, match="frozen context"):
        prepare_fold((boolean_fixture,), (test,), recipe=recipe, registry=registry)
    malformed_line = replace(small, key=replace(small.key, line_quarters="11"))
    with pytest.raises(ValueError, match="noncanonical"):
        prepare_fold((malformed_line,), (test,), recipe=recipe, registry=registry)


@pytest.mark.parametrize("need_time", [True, False])
def test_allow_null_still_needs_source_identity(fold, need_time):
    registry, _, train, _ = fold
    registry.register(_spec("fallback", missing=MissingPolicy.ALLOW_NULL, requires_available_at=need_time))
    with pytest.raises(ValueError, match="source evidence"):
        registry.validate(("fallback",), {"fallback": FeatureValue(None)}, train.context)
    untimed = tuple(replace(e, available_at=None) for e in train.features["prior_form"].evidence)
    explicit = {"fallback": FeatureValue(None, untimed)}
    if need_time:
        with pytest.raises(ValueError, match="available_at"):
            registry.validate(("fallback",), explicit, train.context)
    else:
        assert registry.validate(("fallback",), explicit, train.context) == (None,)


def test_audit_separates_real_null_from_missing_provenance(fold):
    registry, _, train, _ = fold
    registry.register(_spec("known_null", missing=MissingPolicy.ALLOW_NULL))
    registry.register(_spec("missing_proof", missing=MissingPolicy.ALLOW_NULL))
    evidence = train.features["prior_form"].evidence
    values = {
        "known_null": FeatureValue(None, evidence),
        "missing_proof": FeatureValue(None),
    }
    audit = registry.audit(("known_null", "missing_proof"), values, train.context)
    assert audit.statuses["known_null"] is FeatureValueStatus.MISSING_VALUE
    assert audit.statuses["missing_proof"] is FeatureValueStatus.MISSING_PROVENANCE
    assert audit.counts[FeatureValueStatus.MISSING_VALUE] == 1
    assert audit.counts[FeatureValueStatus.MISSING_PROVENANCE] == 1
    with pytest.raises(ValueError, match="source evidence"):
        registry.validate(("known_null", "missing_proof"), values, train.context)


def test_audit_reports_missing_available_time_separately(fold):
    registry, _, train, _ = fold
    value = FeatureValue(None, tuple(replace(e, available_at=None)
                                     for e in train.features["prior_form"].evidence))
    audit = registry.audit(("prior_form",), {"prior_form": value}, train.context)
    assert audit.statuses["prior_form"] is FeatureValueStatus.MISSING_AVAILABLE_AT
    assert audit.counts[FeatureValueStatus.MISSING_AVAILABLE_AT] == 1
    with pytest.raises(ValueError, match="available_at"):
        registry.validate(("prior_form",), {"prior_form": value}, train.context)


def test_future_season_cannot_be_admitted_even_with_valid_past_dates(fold):
    registry, recipe, train, test = fold
    with pytest.raises(ValueError, match="season"):
        prepare_fold((replace(train, season="2027-28"),), (test,), recipe=recipe, registry=registry)


def test_duplicate_during_dst_fold_uses_canonical_utc(fold):
    registry, recipe, train, test = fold
    at = datetime(2024, 11, 3, 6, 30, tzinfo=timezone.utc)
    local = at.astimezone(ZoneInfo("America/New_York"))
    assert local.fold == 1 and local != at  # Python 回拨时跨时区表示不直接相等。
    kickoff = at + timedelta(minutes=20)
    schedule = replace(train.context.schedule, source_at=at - timedelta(hours=2),
                       available_at=at - timedelta(hours=1), kickoff_at=kickoff)
    context = replace(train.context, decision_at=at, schedule=schedule)
    row = replace(train, context=context, key=replace(train.key, decision_at=at),
                  features={"prior_form": _feature(at)}, label_ready=kickoff + timedelta(hours=3))
    alias = replace(row, key=replace(row.key, decision_at=local))
    window = replace(recipe.window, train_from=at - timedelta(days=1))
    with pytest.raises(ValueError, match="duplicate canonical sample"):
        prepare_fold((row, alias), (test,), recipe=replace(recipe, window=window), registry=registry)
