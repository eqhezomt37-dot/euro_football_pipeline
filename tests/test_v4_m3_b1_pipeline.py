"""M3.01 B1 流水线边界：纯合成数据，不访问主库或冻结资产。"""
from datetime import datetime, timedelta, timezone
from dataclasses import replace
import hashlib

import polars as pl
import pytest

from v4.data.clock import DecisionContext, ScheduleVersion
from v4.infrastructure.contracts import digest_file
from v4.prediction.engine import Engine, FeatureRow, Label, Recipe, ScoreStages, Snapshot, View
from v4.infrastructure.executor import ResearchPlan, WindowSpec, WindowStatus, run_windows
from v4.data.features.feature_registry import FeatureRegistry, FeatureSpec, FeatureStage, FeatureValue, LabelReadySource, MissingPolicy, SourceEvidence
from v4.legacy.m3_b1_pipeline import (
    admit_legal_quotes, fit_and_verify, guard_fit_seasons, mature_labels,
    prepare_b1_fold, common_valid_fixtures,
)
from v4.infrastructure.manifest import VERSION_FIELDS, build_run_manifest
from v4.prediction.sample_recipe import Sample, SampleRecipe, SampleWindow
from v4.infrastructure.contracts import CandidateKey

UTC = timezone.utc


def test_admission_uses_real_market_quotes_and_preserves_missing_mask():
    frame = pl.DataFrame({
        "league": ["A", "A", "B", "C", "D"], "market": ["goals"] * 5,
        "hk_odds": [0.9, 0.0, 1.2, 1.1, 1.0], "line": [2.5, 2.5, None, 2.5, 2.5],
        "quote_bookmaker": ["Bet365"] * 5,
        "price_origin": ["observed", "observed", "observed", "derived", "model_derived"],
        "feature": [None, 2.0, 3.0, 4.0, 5.0],
    })
    result = admit_legal_quotes(frame, features=("feature",), product="big5_live")
    assert result.rows.select("league").to_series().to_list() == ["A"]
    assert result.rows["feature"].null_count() == 1
    assert result.summary == ({"league": "A", "market": "goals", "legal_quote_rows": 1,
                               "missing_masks": {"feature": 1}},)
    assert result.protocol_sha256


def test_early_quote_clock_and_floor_150_minute_label_cutoff():
    base = datetime(2024, 10, 1, 18, 0, tzinfo=UTC)
    frame = pl.DataFrame({
        "league": ["A", "A"], "market": ["goals", "goals"],
        "hk_odds": [0.9, 1.0], "line": [2.5, 2.5],
        "quote_bookmaker": ["Bet365", "Bet365"], "price_origin": ["observed", "observed"],
        "quote_time": [base, base + timedelta(hours=2)],
        "feature": [1.0, 2.0],
    })
    result = admit_legal_quotes(frame, features=("feature",), product="big5_early",
                                cutoff_utc=base + timedelta(hours=1))
    assert result.rows.height == 1

    labels = pl.DataFrame({
        "kickoff_utc": ["2024-09-30T20:00:00+00:00", "2024-10-01T00:00:00+00:00"],
        "label_available_at": ["2024-09-30T22:30:00+00:00", "2024-10-01T02:30:00+00:00"],
    })
    mature = mature_labels(labels, cutoff_utc=datetime(2024, 10, 1, tzinfo=UTC))
    assert mature.height == 1
    labels[0, "label_available_at"] = "2024-09-30T22:31:00+00:00"
    with pytest.raises(ValueError, match="150min"):
        mature_labels(labels, cutoff_utc=datetime(2024, 10, 1, tzinfo=UTC))


@pytest.mark.parametrize("role", ["train", "dev_selection"])
def test_open_season_is_rejected_from_fit_and_dev(role):
    with pytest.raises(ValueError, match="2026-27"):
        guard_fit_seasons(["2024-25", "2026-27"], role=role)
    guard_fit_seasons(["2026-27"], role="stress_read")


def test_two_arms_share_only_the_common_valid_fixture_denominator():
    left = pl.DataFrame({"match_id": [2**31 + 1, 2**31 + 2], "x": [1, 2]})
    right = pl.DataFrame({"match_id": [2**31 + 2, 2**31 + 3], "x": [4, 5]})
    a, b = common_valid_fixtures(left, right)
    assert a["match_id"].to_list() == b["match_id"].to_list() == [2**31 + 2]
    assert a.schema["match_id"] == b.schema["match_id"] == pl.Int64


def _sample(fid: int, decision: datetime, season="2024-25"):
    kickoff = decision + timedelta(hours=2)
    schedule = ScheduleVersion(fid, f"schedule-{fid}", kickoff, decision - timedelta(days=1), decision - timedelta(days=1))
    context = DecisionContext("big5_early", "early_1900", fid, decision, "frozen", schedule)
    key = CandidateKey(fid, "early_1900", decision, "goals", "full", "over", "2.5", 10)
    return Sample(key, context, season, {"x": FeatureValue(1.0, (SourceEvidence("src", f"row-{fid}", decision),))},
                  "全赢", kickoff + timedelta(minutes=150), LabelReadySource.FLOOR_150MIN_PROXY, "proxy")


def _fold_recipe():
    from v4.prediction.sample_recipe import WeightRecipe
    registry = FeatureRegistry()
    registry.register(FeatureSpec("x", "F01", ("src",), FeatureStage.MODEL, "fixture", "v1",
                                  missing=MissingPolicy.ALLOW_NULL))
    recipe = SampleRecipe("big5_early", "early_1900", ("x",),
                          SampleWindow(datetime(2024, 9, 1, tzinfo=UTC), datetime(2024, 10, 1, tzinfo=UTC),
                                       datetime(2024, 11, 1, tzinfo=UTC), datetime(2024, 11, 2, tzinfo=UTC)),
                          WeightRecipe())
    return recipe, registry


def test_prepare_fold_rejects_same_fixture_and_stress_season():
    recipe, registry = _fold_recipe()
    first = _sample(2**31 + 19, datetime(2024, 9, 20, tzinfo=UTC))
    validation = _sample(2**31 + 19, datetime(2024, 10, 10, tzinfo=UTC))
    with pytest.raises(ValueError, match="same canonical fixture"):
        prepare_b1_fold([first], [validation], recipe=recipe, registry=registry)
    stress = _sample(2**31 + 20, datetime(2024, 10, 10, tzinfo=UTC), season="2026-27")
    with pytest.raises(ValueError, match="2026-27"):
        prepare_b1_fold([first], [stress], recipe=recipe, registry=registry)
    late_label = replace(first, label_ready=datetime(2024, 10, 2, tzinfo=UTC))
    with pytest.raises(ValueError, match="maturity"):
        prepare_b1_fold([late_label], [_sample(2**31 + 22, datetime(2024, 10, 10, tzinfo=UTC))],
                        recipe=recipe, registry=registry)
    train, val = prepare_b1_fold([first], [_sample(2**31 + 21, datetime(2024, 10, 10, tzinfo=UTC))],
                                 recipe=recipe, registry=registry)
    assert train[0].sample.context.fixture_id == 2**31 + 19
    assert val[0].sample.context.fixture_id > 2**31


def test_engine_fit_serializes_deterministically_and_reloads_exactly(tmp_path):
    from v4.prediction.model_adapters import LightGBMAdapter, LogisticAdapter, RidgeAdapter

    for adapter in (LogisticAdapter(), LightGBMAdapter(), RidgeAdapter()):
        _assert_engine_artifact_round_trip(adapter, tmp_path / adapter.name)


def _assert_engine_artifact_round_trip(adapter, tmp_path):
    engine = Engine()
    engine.register_view(View("base", "v1", ("x",)))
    engine.register_family(adapter.family())
    rows = tuple(FeatureRow(f"r{i}", (2**31 + i,), datetime(2024, 1, 1, tzinfo=UTC), (float(i % 2),))
                 for i in range(60))
    labels = tuple(Label(i % 2, datetime(2024, 1, 2, tzinfo=UTC), 1.0) for i in range(60))
    tail_rows = tuple(FeatureRow(f"t{i}", (2**32 + i,), datetime(2024, 2, 1, tzinfo=UTC), (float(i % 2),))
                      for i in range(8))
    tail_labels = tuple(Label(i % 2, datetime(2024, 2, 2, tzinfo=UTC), 1.0) for i in range(8))
    train = Snapshot("big5_early", "early_1900", "w1", "unbeaten", "src", "train", ("x",), rows, labels)
    tail = Snapshot("big5_early", "early_1900", "w1", "unbeaten", "src", "cal_tail", ("x",), tail_rows, tail_labels)
    stages = ScoreStages("identity", lambda raw: next(iter(raw.values())), "identity", lambda raw, fused: lambda r, f: f)
    recipe = Recipe("big5_early", "early_1900", "w1", "unbeaten", (("base", adapter.name),), 37,
                    datetime(2024, 2, 1, tzinfo=UTC), datetime(2024, 3, 1, tzinfo=UTC), stages)
    result = fit_and_verify(engine, recipe, train, tail, tmp_path)
    assert len(result["artifacts"]) == 1
    assert next(iter(result["artifacts"].values()))["reload_max_abs_error"] == 0.0


def test_eval_card_keeps_prediction_and_decision_ledgers_separate():
    from v4.legacy.m3_eval_cards import build_eval_card, render_eval_card

    row = {
        "unit_id": 2**31 + 99, "opportunity_id": "fixture-1", "sales_day": "2024-10-10",
        "season": "2024-25", "domain": "big5", "competition": "league", "outcome": True,
        "prediction_target": 1,
        "baseline": {"selected": True, "payoff": 1.0, "score": 0.7, "probability": 0.7},
        "candidate": {"selected": True, "payoff": 1.0, "score": 0.8, "probability": 0.8},
    }
    card = build_eval_card("big5_early", [row], top_k=1)
    metrics = card["dev"]["total"]["candidate"]
    assert "log_loss" in metrics and "brier" in metrics
    assert "pure_units" in metrics and "daily_max_drawdown" in metrics and "top_k" in metrics
    assert card["stress"]["eligible_for_decision"] is False
    assert "M3 评估卡" in render_eval_card(card, format="markdown")


def test_executor_resumes_without_fit_and_rejects_changed_artifact(tmp_path):
    source = tmp_path / "source.parquet"
    source.write_bytes(b"frozen data")
    versions = {name: f"{name}-v1" for name in VERSION_FIELDS}
    plan = ResearchPlan(
        build_run_manifest(run_id="step-a", research_level="L1", product_id="big5_live", clock="live_t20",
                           seed=37, environment={"backend": "smoke"}, status="RUNNING", versions=versions,
                           artifacts={}, resources={"evidence_status": "SMOKE_STEP_A_ONLY"},
                           tuning_seasons=("2024-25",)),
        (WindowSpec("oct2024", {str(source.resolve()): digest_file(source)}),), "f" * 64,
    )
    calls = []
    def fit(spec, seed, out):
        calls.append(seed)
        for name in ("model", "raw_oof", "cal_tail"):
            (out / name).write_text(name, encoding="utf-8")
        return {name: name for name in ("model", "raw_oof", "cal_tail")}
    def evaluate(spec, seed, assets, out):
        (out / "result").write_text("ok", encoding="utf-8")
        return {"result": "result"}
    first = run_windows(tmp_path / "run", plan, fit=fit, evaluate=evaluate)
    second = run_windows(tmp_path / "run", plan, fit=fit, evaluate=evaluate)
    assert first[0].status is WindowStatus.DONE
    assert second[0].status is WindowStatus.SKIPPED_REUSE
    assert len(calls) == 1
    artifact = tmp_path / "run" / "fits"
    model_files = list(artifact.rglob("files/model"))
    model_files[0].write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError):
        run_windows(tmp_path / "run", plan, fit=fit, evaluate=evaluate)
    assert len(calls) == 1
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest_file(source)
