"""冻结合成序列：校准/选臂不读取外窗，开季不得参与。"""
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from scipy.special import expit

from v4.prediction.engine import Engine, FeatureRow, Label, Snapshot
from v4.infrastructure.eval_protocol import probability_diagnostics
from v4.legacy.m3_07_calibration_sweep import CalibrationArm, CalibrationFold, run_calibration_sweep
from v4.legacy.m3_postprocess import RawOOF

MAIN = ("view", "linear")
ALT = ("view", "tree")
WEIGHTS = {MAIN: 1.0, ALT: 0.0}
METHODS = (("CAL0", "none"), ("PLATT", "platt"), ("TEMP", "temperature"),
           ("GROUP", "group_platt"), ("SHRUNK", "shrink_platt"))
ARMS = tuple(CalibrationArm(arm, WEIGHTS, method) for arm, method in METHODS)
BASE = datetime(2025, 10, 1, tzinfo=timezone.utc)
KINDS = tuple(kind for kind in ("goals", "corners", "cards") for _ in range(4))
SCORES = (-2., -1., 1., 2.) * 3
TRUTH = (0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 1)


def fold(index, kind="logit", *, forward_scores=SCORES, tail_truth=TRUTH):
    cut = BASE + timedelta(days=index * 30)
    tail_ids = np.arange(2**31 + 200 * index, 2**31 + 200 * index + 12, dtype=np.int64)
    fwd_ids = np.arange(2**53 + 200 * index, 2**53 + 200 * index + 12, dtype=np.int64)
    tail_rows = tuple(FeatureRow(f"t{fid}", (fid,), cut - timedelta(days=7), (0.,)) for fid in tail_ids)
    fwd_rows = tuple(FeatureRow(f"p{fid}", (fid,), cut, (0.,)) for fid in fwd_ids)
    tail_labels = tuple(Label(y, cut - timedelta(days=6), 1.) for y in tail_truth)
    fields = ("big5_live", "live_t20", f"fold{index}", "unbeaten", f"snapshot{index}")
    tail = Snapshot(*fields, "cal_tail", ("x",), tail_rows, tail_labels)
    fwd = Snapshot(*fields, "predict", ("x",), fwd_rows)
    season = ("2025-26",) * 12
    asset = f"{index + 1:x}" * 64
    tail_raw = RawOOF(tail, asset, season, {MAIN: SCORES, ALT: SCORES[::-1]}, kind)
    fwd_raw = RawOOF(fwd, asset, season, {MAIN: forward_scores, ALT: SCORES[::-1]}, kind)
    return CalibrationFold(tail_raw, fwd_raw, cut - timedelta(days=30), cut,
                           dict(zip((r.row_id for r in tail_rows), KINDS, strict=True)),
                           dict(zip((r.row_id for r in fwd_rows), KINDS, strict=True)),
                           {r.row_id: Label(y, cut + timedelta(days=1), 1.)
                            for r, y in zip(fwd_rows, TRUTH, strict=True)})


def run(inner=None, outer=None, arms=ARMS, **kwargs):
    opts = {"top_k": 3, "min_group_rows": 4, "shrinkage": 4}
    opts.update(kwargs)
    return run_calibration_sweep([fold(0), fold(1)] if inner is None else inner,
                                 fold(2) if outer is None else outer, arms, **opts)


def test_nested_arm_metrics_and_group_fit_receipts(monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("must never call base model fit")
    monkeypatch.setattr(Engine, "fit", forbidden)
    got = run()
    assert got == run()
    assert got["fit_base_calls"] == 0
    assert got["inner_rows"] == 24
    assert got["selected_arm"] == "GROUP"
    assert set(got["outer"]["arms"]) == {"CAL0", "GROUP"}
    report = got["inner"][0]["arms"]
    assert got["inner_metrics"]["CAL0"] == pytest.approx(probability_diagnostics(expit(SCORES), TRUTH))
    assert got["outer"]["arms"]["CAL0"]["calibration_fit_calls"] == 0
    assert report["TEMP"]["calibration_fit_calls"] == 1
    assert report["GROUP"]["calibration_fit_calls"] == 4
    assert report["GROUP"]["groups"]["corners"]["local_share"] == 1
    assert report["SHRUNK"]["groups"]["corners"]["local_share"] == 0.5
    assert report["GROUP"]["top_k"]["overlap"] < 3
    assert report["GROUP"]["top_k"]["added"]
    for arm_report in report.values():
        diag = arm_report["probability"]
        assert set(diag) == {"log_loss", "brier", "ece"}
        assert diag["log_loss"] >= 0 and 0 <= diag["brier"] <= 1 and 0 <= diag["ece"] <= 1


def test_outer_outcomes_and_scores_cannot_change_inner_choice_or_fit():
    orig = fold(2)
    changed = fold(2, forward_scores=tuple(-3 * x for x in SCORES))
    changed = replace(changed, forward_labels={
        key: replace(label, value=1 - label.value) for key, label in changed.forward_labels.items()
    })
    initial, new = run(outer=orig), run(outer=changed)
    assert initial["selected_arm"] == new["selected_arm"]
    assert initial["inner"] == new["inner"]
    arm = initial["selected_arm"]
    assert initial["outer"]["arms"][arm]["postprocess_sha"] == new["outer"]["arms"][arm]["postprocess_sha"]
    assert initial["outer"]["arms"][arm]["top_k"] != new["outer"]["arms"][arm]["top_k"]


def test_multiple_fusion_and_tail_scaler_arms_are_supported():
    alt = (ARMS[0], CalibrationArm("ALT", {MAIN: 0., ALT: 1.}, "none", "zscore"), *ARMS[1:4])
    reports = run(arms=alt)["inner"][0]["arms"]
    assert reports["ALT"]["probability"] == pytest.approx(probability_diagnostics(expit(SCORES[::-1]), TRUTH))
    assert reports["ALT"]["postprocess_sha"] != reports["CAL0"]["postprocess_sha"]
    assert reports["ALT"]["calibration_fit_calls"] == 0


def test_bare_scores_do_not_invent_cal0_probabilities():
    arms = ARMS[:2] + ARMS[3:]
    result = run([fold(0, "score"), fold(1, "score")], fold(2, "score"), arms)
    assert result["selection_status"] == "NO_CAL0_PROBABILITY"
    assert result["selected_arm"] == "CAL0"
    assert result["inner_metrics"]["CAL0"] is None and result["inner_metrics"]["PLATT"] is not None
    assert result["outer"]["arms"]["CAL0"]["probability"] is None


@pytest.mark.parametrize("key", ("tail", "forward"))
def test_2026_27_cannot_train_calibrate_or_win_even_at_future_dates(key):
    inputs = fold(2)
    exposed = replace(getattr(inputs, key), seasons=("2026-27",) * 12)
    with pytest.raises(ValueError, match="historical mature|stress-only"):
        run(outer=replace(inputs, **{key: exposed}))


def test_strict_tail_label_clock_and_inner_label_selection_clock():
    inner, outer = fold(0), fold(2)
    bad_label = replace(inner.tail.snapshot.labels[0], ready_at=inner.cutoff)
    bad_tail = replace(inner.tail, snapshot=replace(inner.tail.snapshot,
                         labels=(bad_label, *inner.tail.snapshot.labels[1:])))
    with pytest.raises(ValueError, match="strictly before cutoff"):
        run([replace(inner, tail=bad_tail)], outer)
    outcomes = dict(inner.forward_labels)
    key = next(iter(outcomes))
    outcomes[key] = replace(outcomes[key], ready_at=outer.cutoff)
    with pytest.raises(ValueError, match="strictly before selection cutoff"):
        run([replace(inner, forward_labels=outcomes)], outer)


def test_outer_fixture_cannot_be_used_in_an_inner_tail_under_another_key():
    inner, outer = fold(0), fold(2)
    old = inner.tail.snapshot.rows
    same_fixture = replace(old[0], fixture_ids=outer.forward.snapshot.rows[0].fixture_ids)
    poison = replace(inner.tail, snapshot=replace(inner.tail.snapshot, rows=(same_fixture, *old[1:])))
    with pytest.raises(ValueError, match="held-out opportunity or fixture"):
        run([replace(inner, tail=poison)], outer)


def test_clock_and_prediction_scope_cannot_be_mix_and_matched():
    with pytest.raises(ValueError, match="chronological"):
        run([fold(1), fold(0)])
    outer = fold(2)
    with pytest.raises(ValueError, match="base fit identity"):
        run(outer=replace(outer, forward=replace(outer.forward, base_fit_sha="f" * 64)))
    with pytest.raises(ValueError, match="timezone-aware"):
        replace(outer, cutoff=outer.cutoff.replace(tzinfo=None))


@pytest.mark.parametrize("field", ["tail_markets", "forward_markets", "forward_labels"])
def test_common_denominator_never_silently_drops_missing_market_or_label(field):
    frame = fold(0)
    values = dict(getattr(frame, field))
    values.pop(next(iter(values)))
    with pytest.raises(ValueError, match="complete"):
        run([replace(frame, **{field: values})])


def test_sparse_market_receipts_fall_back_with_no_hidden_fit():
    got = run(min_group_rows=5)["inner"][0]["arms"]
    assert got["GROUP"]["probability"] == got["PLATT"]["probability"]
    assert got["GROUP"]["calibration_fit_calls"] == 1
    assert {item["status"] for item in got["GROUP"]["groups"].values()} == {"GLOBAL_MIN_SAMPLE"}
    one_class = fold(0, tail_truth=(1, 1, 1, 1, *TRUTH[4:]))
    got = run([one_class])["inner"][0]["arms"]["GROUP"]
    assert got["groups"]["goals"]["status"] == "GLOBAL_SINGLE_CLASS"
    assert got["groups"]["goals"]["fit_sha"] is None


def test_top_k_tie_uses_exact_int64_fixture_ids_and_impossible_k_is_explicit():
    outer = fold(2, forward_scores=(0.,) * 12)
    data = outer.forward
    rev = replace(data, snapshot=replace(data.snapshot, rows=data.snapshot.rows[::-1]),
                  scores={key: values[::-1] for key, values in data.scores.items()})
    tied = run(outer=replace(outer, forward=rev))["outer"]["arms"]["CAL0"]["top_k"]
    assert tied["keys"] == tuple(row.row_id for row in data.snapshot.rows[:3])
    assert data.snapshot.rows[0].fixture_ids[0] + 1 == data.snapshot.rows[1].fixture_ids[0]
    impossible = run(outer=outer, top_k=13)
    assert impossible["outer"]["arms"]["CAL0"]["top_k"] == {"status": "NOT_COMPARABLE_AT_K", "k": 13}


@pytest.mark.parametrize("arms", [ARMS[1:], ARMS[:3], (*ARMS, ARMS[1])])
def test_fixed_arm_budget_unique_ids_and_cal0(arms):
    with pytest.raises(ValueError, match="4–6 unique arms"):
        run(arms=arms)


def test_effective_arms_cannot_duplicate_weights_under_different_names():
    first = CalibrationArm("FIRST", {MAIN: 2., ALT: 1.}, "platt")
    relabel = CalibrationArm("RELABEL", {ALT: 3., MAIN: 6.}, "platt")
    with pytest.raises(ValueError, match="duplicate effective"):
        run(arms=(ARMS[0], first, relabel, ARMS[2]))
    scale_only = CalibrationArm("NO_CAL_SCALE_ONLY", {MAIN: 2., ALT: 0.}, "none", "zscore")
    with pytest.raises(ValueError, match="duplicate effective"):
        run(arms=(*ARMS, scale_only))
