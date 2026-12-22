"""M1：赛季或开球任一越界即隔离；验真实接口，不以合成回放作生产证据。"""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from inspect import signature

import numpy as np
import pytest

from dataprep.clock import DecisionContext, ScheduleVersion, TimedRecord, guard_research_season, latest_asof
from infrastructure.contracts import CandidateKey, digest_file
from infrastructure.executor import FixtureScope, ResearchPlan, WindowSpec, run_windows
from dataprep.features.feature_registry import FeatureRegistry, FeatureSpec, FeatureStage, FeatureValue, LabelReadySource, SourceEvidence
from infrastructure.manifest import VERSION_FIELDS, build_run_manifest
from prediction.sample_recipe import (JCLeg, JCTicketSample, Sample, SampleRecipe, SampleWindow, ZCIssueSample,
                              ZCMatchSample, ZCRollover, prepare_fold, prepare_jc_fold, prepare_zc_fold,
                              zc_results_asof)

UTC = timezone.utc
START = datetime(2026, 7, 1, tzinfo=UTC)
DAY = timedelta(days=1)
IDS = np.array([3_000_000_001, 4_294_967_290], dtype=np.uint32)
SOURCE = LabelReadySource.EXPLICIT_END_TS


@pytest.mark.parametrize("role", ["train", "calibrate", "tune", "select_params", "promote", "evaluate"])
@pytest.mark.parametrize("season", ["2026-27", "2026-2027", "26-2027", "26/27", "2026/27"])
def test_exposure_aliases_are_not_training_or_dev(role, season):
    with pytest.raises(ValueError, match="stress-only"):
        guard_research_season(role=role, season=season, fixture_at=START-DAY)
    guard_research_season(role="read_only_stress", season=season, fixture_at=START)


def test_wrong_season_and_timezone_cannot_mask_boundary():
    beijing = timezone(timedelta(hours=8))
    for stamp in [START, START + DAY]:
        with pytest.raises(ValueError, match="stress-only"):
            guard_research_season(role="train", season="2025-26", fixture_at=stamp.astimezone(beijing))
    guard_research_season(role="promote", season="2025-26", fixture_at=START-timedelta(microseconds=1))
    for season, stamp in [("bad", None), (None, None), (None, START.replace(tzinfo=None))]:
        with pytest.raises(ValueError):
            guard_research_season(role="train", season=season, fixture_at=stamp)


def sample(fid, kickoff, *, season="2025-26", extras=False):
    decision = kickoff - timedelta(minutes=20)
    ctx = DecisionContext("big5_live", "live_t20", fid, decision, "frozen",
                          ScheduleVersion(fid, "s1", kickoff, decision-DAY, decision-DAY))
    key = CandidateKey.from_quote(fixture_id=fid, clock=ctx.clock, available_at=decision, decision_at=decision,
                                  kickoff_at=kickoff, market="goals", period="full",
                                  direction="over", target="total", line=2.5)
    # 同键报价、历史赛果和球队状态全部从同一截止读取，不让后到极端值污染训练输入。
    names = ("odds", "past_result", "state")
    ticks = [TimedRecord(fid, "s1", name, decision-DAY, decision, "T2", i)
             for i, name in enumerate(names)]
    if extras:
        ticks += [TimedRecord(fid, "s1", name, decision, kickoff, "T2", 1e30)
                  for name in names]
    picked = latest_asof(ctx, ticks, use="historical")
    features = {name: FeatureValue(row.value, (SourceEvidence(name, "known", row.available_at),))
                for name, row in picked.items()}
    return Sample(key, ctx, season, features, "全赢", kickoff + timedelta(hours=3), SOURCE, "receipt")


def fold_recipe():
    names = ("odds", "past_result", "state")
    registry = FeatureRegistry()
    for name in names:
        registry.register(FeatureSpec(name, "F01", (name,), FeatureStage.HISTORY, "fixture", "v1"))
    return dict(registry=registry, recipe=SampleRecipe("big5_live", "live_t20", names,
                SampleWindow(START-10*DAY, START-3*DAY, START+2*DAY, START+3*DAY)))


def test_injected_futures_do_not_change_prepared_features_label_or_weight():
    kwargs = fold_recipe()
    def build(inject):
        return prepare_fold([sample(IDS[0], START-5*DAY, extras=inject)],
                            [sample(IDS[1], START-DAY, extras=inject)], **kwargs)
    clean = build(False)
    assert clean == build(True)
    for rows, fid in zip(clean, IDS, strict=True):
        actual = rows[0].sample.context.fixture_id
        assert isinstance(actual, np.int64) and int(actual) == int(fid)
        assert rows[0].features == (0, 1, 2)


def test_fit_partition_cannot_borrow_read_only_role():
    kw = fold_recipe()
    good = sample(IDS[0], START-5*DAY)
    bad = sample(IDS[1], START, season="2025-26")
    with pytest.raises(ValueError, match="stress-only"):
        prepare_fold([good], [bad], **kw)
    assert prepare_fold([good], [bad], validation_role="read_only_stress", **kw)[1][0].weight is None
    with pytest.raises(ValueError, match="stress-only"):
        prepare_fold([replace(good, season="26/27")], [bad], validation_role="read_only_stress", **kw)


def issue(num, day, ready):
    cutoff = START+day*DAY
    fixtures = tuple(ZCMatchSample(np.uint32(3_000_000_000+20*num+i), "1", ready, SOURCE)
                     for i in range(14))
    return ZCIssueSample(str(num), cutoff+timedelta(hours=3), cutoff, fixtures, {})


def test_zc_history_uses_only_previous_mature_issues_no_future_rollover():
    old, now, future = issue(11, -8, START-5*DAY), issue(12, -3, START-DAY), issue(13, -1, START+DAY)
    # 即便把本期/未来的赛果写成全胜并伪造早熟日期，也不能改变历史特征。
    injected = [replace(i, matches=tuple(replace(m, result="3", label_ready=START-9*DAY)
                                         for m in i.matches)) for i in (now, future)]
    later = issue(10, -10, now.decision_at)  # 恰好成熟也不得用。
    assert zc_results_asof(now, [future, now, old, later]) == {old.issue_id: ("1",)*14}
    assert zc_results_asof(now, [*injected, old, later]) == zc_results_asof(now, [old])
    for ref in (now, future):
        rollover = ZCRollover(ref.issue_id, ref.sale_end_utc, ref.sale_end_utc, 999.)
        with pytest.raises(ValueError, match="previous issue"):
            prepare_zc_fold([old], [replace(now, rollover=rollover)], train_cutoff_utc=START-4*DAY)


def test_jc_and_zc_targets_cannot_import_stress():
    legs = tuple(JCLeg(fid, "won", 1.5, START+DAY, SOURCE, "2025-26", START) for fid in IDS)
    val = tuple(replace(leg, fixture_id=i+1) for i, leg in enumerate(legs))
    with pytest.raises(ValueError, match="stress-only"):
        prepare_jc_fold([JCTicketSample("a", legs)], [JCTicketSample("b", val)], train_cutoff_utc=START+2*DAY)
    with pytest.raises(ValueError, match="stress-only"):
        prepare_zc_fold([issue(1, -10, START-DAY)], [issue(2, 0, START+DAY)], train_cutoff_utc=START)


def plan_for(tmp_path, window, *, mode=None, name="run", role="train", frozen_mode=None):
    kwargs = {} if mode is None else {"accounting_mode": mode}
    mf = build_run_manifest(run_id=name, research_level="L1", product_id="big5_live", clock="live_t20",
                            seed=7, environment={"source":"fake"}, status="RUNNING",
                            versions={k: k+"-v1" for k in VERSION_FIELDS}, tuning_seasons=("2025-26",),
                            artifacts={}, resources={}, **kwargs)
    return ResearchPlan(mf, (window,), "e"*64, role=role, frozen_fit_accounting_mode=frozen_mode)


def test_executor_checks_actual_scope_before_writes_and_only_replays_stress(tmp_path):
    data = tmp_path/"data.bin"
    data.write_bytes(b"synthetic")
    train = FixtureScope(IDS[0], START-5*DAY, "2025-26")
    held = FixtureScope(IDS[1], START-DAY, "2025-26")
    dev = WindowSpec("w", {str(data):digest_file(data)}, fit_fixtures=(train,), evaluation_fixtures=(held,))
    stress = replace(dev, evaluation_fixtures=(replace(held, kickoff_at=START),))
    def fit(spec, seed, out):
        assert isinstance(spec.fit_fixtures[0].fixture_id, np.int64)
        assert spec.fit_fixtures[0].fixture_id == IDS[0]
        for key in ("model","raw_oof","cal_tail"):
            (out/key).write_text("x")
        return {k:k for k in ("model","raw_oof","cal_tail")}
    def evaluate(spec, seed, assets, out):
        assert isinstance(spec.evaluation_fixtures[0].fixture_id, np.int64)
        assert spec.evaluation_fixtures[0].fixture_id == IDS[1]
        (out/"summary").write_text("s")
        return {"summary":"summary"}
    root = tmp_path/"runs"
    # 另轨提供分账 manifest 时，压测显式选读历史缓存而非把两本账混作一份回执。
    has_mode = "accounting_mode" in signature(build_run_manifest).parameters
    history_mode = "historical_parity" if has_mode else None
    stress_mode = "read_only_stress" if has_mode else None
    with pytest.raises(ValueError, match="stress-only"):
        run_windows(root,plan_for(tmp_path,stress,role="select_params"),fit=fit,evaluate=evaluate)
    assert not root.exists()
    replay = plan_for(tmp_path,stress,mode=stress_mode,role="read_only_stress",name="stress",frozen_mode=history_mode)
    with pytest.raises(ValueError, match="forbids fitting"):
        run_windows(root,replay,fit=fit,evaluate=evaluate)
    assert not root.exists()
    run_windows(root,plan_for(tmp_path,dev,mode=history_mode),fit=fit,evaluate=evaluate)
    assert run_windows(root,replay,fit=None,evaluate=evaluate)[0].fit_reused
