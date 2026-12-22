"""M3.01 B1 流水线边界：纯合成数据，不访问主库或冻结资产。"""
from datetime import datetime, timedelta, timezone
from dataclasses import replace
import hashlib

import polars as pl
import pytest

from dataprep.clock import DecisionContext, ScheduleVersion
from infrastructure.contracts import digest_file
from prediction.engine import Engine, FeatureRow, Label, Recipe, ScoreStages, Snapshot, View
from infrastructure.executor import ResearchPlan, WindowSpec, WindowStatus, run_windows
from dataprep.features.feature_registry import FeatureRegistry, FeatureSpec, FeatureStage, FeatureValue, LabelReadySource, MissingPolicy, SourceEvidence
from prediction.model_adapters import load_deterministic_artifact
from prediction.sample_recipe import prepare_fold
from dataprep.clock import guard_research_season
from dataprep.expanded_domain_contract import pair_common_denominator
from test_v4_expanded_domain_contract import make_row, admit
from infrastructure.manifest import VERSION_FIELDS, build_run_manifest
from prediction.sample_recipe import Sample, SampleRecipe, SampleWindow
from infrastructure.contracts import CandidateKey

UTC = timezone.utc


def test_admission_uses_real_market_quotes_and_preserves_missing_mask():
    real = replace(make_row(fixture=2**32-1), features={"pace": None, "pitch": 0.0},
                   missing_masks={"pace": "MISSING"})
    receipt = admit([real, make_row(fixture=12, legal=False)])
    assert len(receipt.eligible) == len(receipt.masked) == 1
    assert receipt.eligible[0].values == (None, 0.)
    assert receipt.eligible[0].masks == ("MISSING", None)
    assert receipt.masked[0].reason == "MISSING_LEGAL_QUOTE"
    for route in ("model_derived", "synthetic"):
        with pytest.raises(ValueError):
            admit([replace(real,wave=replace(real.wave,legal_quote=replace(real.wave.legal_quote,route=route)))])


def test_early_quote_clock_and_floor_150_minute_label_cutoff():
    row = make_row()
    with pytest.raises(ValueError):
        admit([replace(row, wave=replace(row.wave,legal_quote=replace(
            row.wave.legal_quote,available_at=row.wave.decision_at+timedelta(seconds=1))))])
    floor = row.wave.kickoff_at + timedelta(minutes=150)
    historical = replace(row, wave=replace(row.wave, label_ready_at=floor-timedelta(minutes=5)))
    assert not admit([historical],purpose="train",cutoff=floor).eligible
    assert admit([historical],purpose="train",cutoff=floor+timedelta(microseconds=1)).eligible


@pytest.mark.parametrize("role", ["train", "select_params"])
def test_open_season_is_rejected_from_fit_and_dev(role):
    with pytest.raises(ValueError, match="stress-only"):
        guard_research_season(season="2026-27", role=role)
    guard_research_season(season="2026-27", role="read_only_stress")


def test_two_arms_share_only_the_common_valid_fixture_denominator():
    roster = admit([make_row(fixture=2**31+i) for i in (1,2,3)])
    a,b,c=(r.key for r in roster.eligible)
    pairs=pair_common_denominator(roster,[a,b],[b,c])
    assert pairs.common == (b,) and b.fixture_id == 2**31+2
    assert pairs.status == "HOLD" and pairs.baseline_missing == (c,) and pairs.candidate_missing == (a,)


def _sample(fid: int, decision: datetime, season="2024-25"):
    kickoff = decision + timedelta(hours=2)
    schedule = ScheduleVersion(fid, f"schedule-{fid}", kickoff, decision - timedelta(days=1), decision - timedelta(days=1))
    context = DecisionContext("big5_early", "early_1900", fid, decision, "frozen", schedule)
    key = CandidateKey(fid, "early_1900", decision, "goals", "full", "over", "2.5", 10)
    return Sample(key, context, season, {"x": FeatureValue(1.0, (SourceEvidence("src", f"row-{fid}", decision),))},
                  "全赢", kickoff + timedelta(minutes=150), LabelReadySource.FLOOR_150MIN_PROXY, "proxy")


def _fold_recipe():
    from prediction.sample_recipe import WeightRecipe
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
        prepare_fold([first], [validation], recipe=recipe, registry=registry)
    stress = _sample(2**31 + 20, datetime(2024, 10, 10, tzinfo=UTC), season="2026-27")
    with pytest.raises(ValueError, match="stress-only"):
        prepare_fold([first], [stress], recipe=recipe, registry=registry)
    late_label = replace(first, label_ready=datetime(2024, 10, 2, tzinfo=UTC))
    with pytest.raises(ValueError, match="maturity"):
        prepare_fold([late_label], [_sample(2**31 + 22, datetime(2024, 10, 10, tzinfo=UTC))],
                        recipe=recipe, registry=registry)
    train, val = prepare_fold([first], [_sample(2**31 + 21, datetime(2024, 10, 10, tzinfo=UTC))],
                                 recipe=recipe, registry=registry)
    assert train[0].sample.context.fixture_id == 2**31 + 19
    assert val[0].sample.context.fixture_id > 2**31


def test_engine_fit_serializes_deterministically_and_reloads_exactly(tmp_path):
    from prediction.model_adapters import LightGBMAdapter, LogisticAdapter, RidgeAdapter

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
    # 同一场换成另一个盘口行/row_id，仍不能跨 train 与 cal_tail。
    contaminated = replace(tail, rows=(replace(tail.rows[0], fixture_ids=train.rows[0].fixture_ids), *tail.rows[1:]))
    with pytest.raises(ValueError):
        engine.fit(recipe, train, contaminated, expected_train_sha=train.sha256, expected_tail_sha=contaminated.sha256)
    run = engine.fit(recipe, train, tail, expected_train_sha=train.sha256, expected_tail_sha=tail.sha256)
    tmp_path.mkdir()
    assert len(run.save_artifacts(tmp_path)) == 1
    _, _, first = run._models[0]
    restored = load_deterministic_artifact(tmp_path / f"base__{adapter.name}.json")
    matrix = tuple(row.values for row in tail.rows)
    assert tuple(map(tuple, first(matrix))) == tuple(map(tuple, restored(matrix)))


def test_eval_card_keeps_prediction_and_decision_ledgers_separate():
    from legacy.m3_eval_cards import build_eval_card, render_eval_card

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
