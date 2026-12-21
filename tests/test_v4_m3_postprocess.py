"""只用合成 RawOOF/frozen 策略收据验证 M3 后处理，不调用训练引擎。"""
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from v4.prediction.engine import FeatureRow, Label, Snapshot
from v4.infrastructure.eval_protocol import probability_diagnostics
from v4.legacy.m3_postprocess import (
    RawOOF,
    StrategyReceipt,
    compare_fixed,
    fit_postprocess,
    fuse_scores,
    predict_postprocess,
)

CUT = datetime(2025, 11, 10, tzinfo=timezone.utc)
START = CUT - timedelta(days=30)
A = ("a", "linear")
B = ("b", "tree")
WEIGHTS = {A: 2.0, B: 1.0}
BASE_SHA = "a" * 64
TAIL_SCORES = (-3., -2.5, -2., -1., -.4, .2, .8, 1.5, 2., 3.)
TAIL_LABELS = (0, 0, 1, 0, 0, 1, 1, 0, 1, 1)


def batch(values, *, labels=(), kind="logit", season="2025-26", prefix="tail", offset=0, cutoff=CUT):
    is_tail = len(labels) > 0
    start = cutoff - timedelta(days=14) if is_tail else cutoff
    rows = tuple(
        FeatureRow(f"{prefix}:{i}", (np.int64(2**31 + 50 + offset + i),),
                   start + timedelta(hours=i), (0.,))
        for i in range(len(values))
    )
    snapshots = Snapshot("big5_live", "live_t20", "window-1", "unbeaten", f"source-{prefix}",
                         "cal_tail" if is_tail else "predict", ("x",), rows,
                         tuple(Label(y, row.decision_at + timedelta(hours=3), 1.)
                               for row, y in zip(rows, labels, strict=True)) if is_tail else ())
    return RawOOF(snapshots, BASE_SHA, (season,) * len(values),
                  {A: tuple(values), B: tuple(x + .3 for x in values)}, kind)


def tail(**kwargs):
    return batch(TAIL_SCORES, labels=TAIL_LABELS, **kwargs)


def forward(values=(-2., -.2, .7, 1.5), **kwargs):
    return batch(values, prefix="forward", offset=100, **kwargs)


def fit(raw=None, *, scale="identity", calibration="none", cutoff=CUT, start=START):
    return fit_postprocess(raw or tail(), WEIGHTS, tail_start=start, cutoff=cutoff,
                           scale=scale, calibration=calibration)


def test_fusion_orders_normalizes_and_keeps_float64():
    data = forward()
    inverse = replace(data, scores=dict(reversed(list(data.scores.items()))))
    expected = (-1.9, -.1, .8, 1.6)
    assert fuse_scores(data, WEIGHTS) == pytest.approx(expected, rel=1e-15, abs=1e-15)
    assert fuse_scores(inverse, {B: 1., A: 2.}) == fuse_scores(data, WEIGHTS)
    assert fuse_scores(data, {A: 8e307, B: 4e307}) == fuse_scores(data, WEIGHTS)
    assert fuse_scores(data, {A: 1., B: 0.}) == data.scores[A]
    assert np.asarray(fuse_scores(data, WEIGHTS)).dtype == np.dtype("float64")
    assert forward().snapshot.rows[0].fixture_ids[0] > 2**31


@pytest.mark.parametrize("weights", [
    {A: -1., B: 2.}, {A: 0., B: 0.}, {A: np.nan, B: 1.}, {A: 1., B: np.inf},
    {A: True, B: 1.}, {A: 1.}, {A: 1., B: 1., ("c", "unknown"): 1.},
])
def test_bad_weights_rejected(weights):
    with pytest.raises(ValueError, match="weights|numeric vector"):
        fuse_scores(forward(), weights)


def test_raw_oof_immutable_and_ordered():
    data = forward()
    raw = {key: list(value) for key, value in data.scores.items()}
    frozen = replace(data, scores=raw)
    sha = frozen.sha256
    raw[A][0] = 99.
    assert frozen.sha256 == sha and frozen.scores[A][0] == -2.
    with pytest.raises(TypeError):
        frozen.scores[A] = ()
    with pytest.raises(ValueError, match="row order"):
        replace(data, scores={A: (1.,), B: (1.,)})
    with pytest.raises(ValueError, match="numeric vector"):
        replace(data, scores={A: (1., 2., 3., np.nan), B: data.scores[B]})
    with pytest.raises(ValueError, match="base fit identity"):
        replace(data, base_fit_sha="unknown")


def test_cal_tail_scale_is_unchanged_when_forward_row_added():
    frozen = fit(scale="zscore")
    one = predict_postprocess(frozen, forward((.2,)))
    extended = predict_postprocess(frozen, forward((.2, 900.)))
    reference = np.asarray(TAIL_SCORES) + .1
    assert frozen.scale.center == pytest.approx(reference.mean())
    assert frozen.scale.spread == pytest.approx(reference.std(ddof=0))
    assert one.fused[0] == extended.fused[0]
    assert one.scaled[0] == extended.scaled[0]
    assert one.probability[0] == extended.probability[0]
    with pytest.raises(ValueError, match="positive finite spread"):
        fit(batch([.5] * 10, labels=TAIL_LABELS), scale="zscore")


@pytest.mark.parametrize(("mode", "scale"), [("temperature", "identity"), ("platt", "zscore")])
def test_calibration_and_no_cal_baseline_are_separate_and_repeatable(mode, scale):
    uncalibrated = fit(scale=scale)
    fitted = fit(calibration=mode, scale=scale)
    obs = forward()
    baseline, candidate = (predict_postprocess(model, obs) for model in (uncalibrated, fitted))
    assert uncalibrated.calibrator is None
    assert fitted.calibrator.method == mode
    assert fitted.calibrator.slope > 0
    if mode == "temperature":
        assert fitted.calibrator.intercept == 0.0
    assert fitted.sha256 == fit(calibration=mode, scale=scale).sha256
    assert candidate.raw is obs and candidate.raw is baseline.raw
    assert candidate.fused == baseline.fused and candidate.scaled == baseline.scaled
    assert candidate.probability != baseline.probability
    assert candidate.sha256 == predict_postprocess(fitted, obs).sha256
    # 验证未校准及校准后的合法概率/损失，不声称一个合成尾窗就能证明更优。
    for pred in (baseline, candidate):
        metrics = probability_diagnostics(pred.probability, (0, 1, 0, 1))
        assert 0 <= metrics["brier"] <= 1
        assert np.isfinite(metrics["log_loss"]) and metrics["log_loss"] >= 0


def test_untyped_scores_are_not_probabilities():
    declared_scores = tail(kind="score")
    test_scores = forward(kind="score")
    no_cal = predict_postprocess(fit(declared_scores), test_scores)
    assert no_cal.probability is None
    with pytest.raises(ValueError, match="explicit logits"):
        fit(declared_scores, calibration="temperature")
    with pytest.raises(ValueError, match="identity scale"):
        fit(scale="zscore", calibration="temperature")
    assert predict_postprocess(fit(declared_scores, calibration="platt"), test_scores).probability is not None


def test_calibration_rejects_single_class_and_nonbinary_labels():
    with pytest.raises(ValueError, match="both binary outcomes"):
        fit(batch(TAIL_SCORES, labels=[0] * len(TAIL_SCORES)), calibration="platt")
    with pytest.raises(ValueError, match="both binary outcomes"):
        fit(batch(TAIL_SCORES, labels=[2, *TAIL_LABELS[1:]]), calibration="temperature")


@pytest.mark.parametrize("shift", [0, 1])
def test_cutoff_equality_and_future_label_are_rejected(shift):
    raw = tail()
    later = replace(raw.snapshot.labels[-1], ready_at=CUT + timedelta(seconds=shift))
    bad = replace(raw, snapshot=replace(raw.snapshot, labels=(*raw.snapshot.labels[:-1], later)))
    with pytest.raises(ValueError, match="strictly before cutoff"):
        fit(bad, calibration="platt")


def test_explicit_time_gate_even_for_none_and_tail_start():
    with pytest.raises(ValueError, match="timezone-aware"):
        fit(cutoff=CUT.replace(tzinfo=None))
    with pytest.raises(ValueError, match="historical mature labels"):
        fit(start=CUT - timedelta(days=13))
    bad = forward()
    with pytest.raises(ValueError, match="historical mature labels"):
        fit(bad)


def test_open_season_cannot_fit_even_if_late_cutoff():
    later = datetime(2027, 8, 1, tzinfo=timezone.utc)
    stress_tail = tail(season="2026-27", cutoff=later)
    with pytest.raises(ValueError, match="historical mature labels"):
        fit(stress_tail, cutoff=later, start=later - timedelta(days=30), calibration="platt")
    with pytest.raises(ValueError, match="registered season"):
        tail(season="26/27")


def test_forward_fixtures_rows_scope_and_cutoff_must_be_disjoint():
    model = fit()
    data = forward()
    default_row = data.snapshot.rows[0]
    for reused in (
        replace(default_row, fixture_ids=tail().snapshot.rows[0].fixture_ids),
        replace(default_row, row_id=tail().snapshot.rows[0].row_id),
        replace(default_row, decision_at=CUT - timedelta(microseconds=1)),
    ):
        snapshot = replace(data.snapshot, rows=(reused, *data.snapshot.rows[1:]))
        with pytest.raises(ValueError, match="overlap|precede"):
            predict_postprocess(model, replace(data, snapshot=snapshot))
    for mismatched in (
        replace(data, base_fit_sha="b" * 64),
        replace(data, snapshot=replace(data.snapshot, target="goals")),
        replace(data, scores={A: data.scores[A]}),
        replace(data, score_kind="score"),
    ):
        with pytest.raises(ValueError, match="RawOOF mismatch"):
            predict_postprocess(model, mismatched)


def test_same_frozen_predictions_and_zero_fit_strategy_comparison():
    pred = predict_postprocess(fit(), forward())
    a = StrategyReceipt("B1", pred.sha256, 0)
    b = StrategyReceipt("candidate", pred.sha256, 0)
    assert compare_fixed(pred, [a, b]) == (a, b)
    with pytest.raises(FrozenInstanceError):
        pred.fused = ()
    with pytest.raises(ValueError, match="fit_calls == 0"):
        compare_fixed(pred, [a, replace(b, fit_calls=1)])
    with pytest.raises(ValueError, match="fit_calls == 0"):
        compare_fixed(pred, [a, replace(b, fit_calls=False)])
    for bad in ([a, a], [a], [a, replace(b, prediction_sha="b" * 64)]):
        with pytest.raises(ValueError, match="unique strategies"):
            compare_fixed(pred, bad)
    # 压测可以冻结出分供诊断，但不得作为策略对比/选择的 Dev 样本。
    exposed = predict_postprocess(fit(), forward(season="2026-27",
                                                  cutoff=datetime(2026, 12, 1, tzinfo=timezone.utc)))
    assert exposed.probability is not None
    with pytest.raises(ValueError, match="Dev only"):
        compare_fixed(exposed, [replace(a, prediction_sha=exposed.sha256),
                                replace(b, prediction_sha=exposed.sha256)])
