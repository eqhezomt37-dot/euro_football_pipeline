"""M2 标签成熟来源凭证不被代理时间值覆盖。"""
from datetime import datetime, timedelta, timezone

import pytest

from v4.clock import DecisionContext, ScheduleVersion
from v4.contracts import CandidateKey
from v4.feature_registry import (
    FeatureRegistry, FeatureSpec, FeatureStage, FeatureValue, LabelReadySource, SourceEvidence,
)
from v4.sample_recipe import Sample, SampleRecipe, SampleWindow, prepare_fold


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
