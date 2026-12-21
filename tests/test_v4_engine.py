"""独立小表和假算法；不用真实模型权重、数据库或训练产物。"""
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone
from random import Random

import pytest

from v4.prediction.engine import Engine, Family, FeatureRow, Label, Recipe, ScoreStages, Snapshot, View


T0 = datetime(2025, 1, 1, tzinfo=timezone.utc)
BASE_SCOPE = ("big5_early", "early_1900", "synthetic-window", "settlement")
SOURCES = ("train-asset", "cal-asset", "predict-asset")
BIG_ID = 3_100_000_005


def _row(x, *, day, fixture, name):
    return FeatureRow(name, (fixture,), T0 + timedelta(days=day), x)


def _stages(calls, probability):
    def fuse(raw):
        a, b = raw[("core", "fake")], raw[("context", "fake")]
        return [(x[0] + 2 * y[0],) for x, y in zip(a, b)]

    def fit_scale(raw, fused):
        calls.append(("scale", raw[("core", "fake")], fused))
        anchor = sum(x[0] for x in fused) / len(fused)
        return lambda _raw, scores: [(x[0] - anchor,) for x in scores]

    def fit_prob(scaled, labels):
        calls.append(("probability", scaled, tuple(y.value for y in labels)))
        return lambda scores: [(0.25 if x[0] < 0 else 0.75,) for x in scores]

    return ScoreStages("weighted-example-v1", fuse, "tail-center-v1", fit_scale,
                       "binary-example-v1" if probability else None,
                       fit_prob if probability else None)


def _case(*, probability=False, scope=BASE_SCOPE, seed=42):
    calls = []

    def fit(x, y, w, *, seed):
        calls.append(("fit", x, y, w, seed))
        jitter = Random(seed).randrange(100)
        # 模拟双原始输出，融合只取约定分量；这里不是生产决策算法。
        return lambda new: [(row[0] + jitter, -row[0]) for row in new]

    recipe = Recipe(*scope, (("core", "fake"), ("context", "fake")), seed,
                    T0 + timedelta(days=2), T0 + timedelta(days=5), _stages(calls, probability))
    f = ("x", "context")
    train = Snapshot(*scope, SOURCES[0], "train", f, (_row((1, 2), day=0, fixture=BIG_ID, name="A"),),
                     (Label("FW", T0 + timedelta(days=1), 0.5),))
    tail = Snapshot(*scope, SOURCES[1], "cal_tail", f,
                    (_row((2, 4), day=2, fixture=BIG_ID + 1, name="B"),
                     _row((4, 6), day=3, fixture=BIG_ID + 2, name="C")),
                    (Label("HL", T0 + timedelta(days=3), 1.0),
                     Label("P", T0 + timedelta(days=4), 1.0)))
    hold = Snapshot(*scope, SOURCES[2], "predict", f, (_row((9, 1), day=5, fixture=BIG_ID + 3, name="D"),))
    engine = Engine()
    engine.register_view(View("core", "v1", ("x",)))
    engine.register_view(View("context", "v1", ("context", "x")))
    engine.register_family(Family("fake", "v1", fit))
    return engine, recipe, train, tail, hold, calls


def _fit(engine, recipe, train, tail):
    return engine.fit(recipe, train, tail, expected_train_sha=train.sha256, expected_tail_sha=tail.sha256)


def test_registry_and_four_distinct_layers():
    engine, recipe, train, tail, hold, calls = _case(probability=True)
    fitted = _fit(engine, recipe, train, tail)
    result = engine.predict(fitted, hold, expected_sha=hold.sha256)
    j = Random(42).randrange(100)
    assert calls == [
        ("fit", ((1,),), ("FW",), (0.5,), 42),
        ("fit", ((2, 1),), ("FW",), (0.5,), 42),
        ("scale", ((2 + j, -2), (4 + j, -4)), ((10 + 3*j,), (16 + 3*j,))),
        ("probability", ((-3,), (3,)), ("HL", "P")),
    ]
    assert result.raw == {("core", "fake"): ((9 + j, -9),), ("context", "fake"): ((1 + j, -1),)}
    assert result.fused == ((11 + 3*j,),)
    assert result.scaled == ((-2,),)
    assert result.probabilities == ((0.25,),)
    assert result.row_ids == ("D",) and fitted.tail_row_ids == ("B", "C")
    assert result.fit_sha == fitted.fit_sha and result.input_sha == hold.sha256
    with pytest.raises(TypeError):
        result.raw[("core", "fake")] = ((0.0,),)


def test_duplicate_and_unknown_registrations_rejected():
    engine, recipe, train, tail, _, calls = _case()
    with pytest.raises(ValueError, match="duplicate"):
        engine.register_view(View("core", "v2", ("x",)))
    with pytest.raises(ValueError, match="duplicate"):
        engine.register_family(Family("fake", "v2", lambda *_: None))
    with pytest.raises(ValueError, match="unknown view or family"):
        _fit(engine, replace(recipe, components=(("core", "absent"),)), train, tail)
    assert calls == []


def test_deterministic_seed_identity_and_frozen_tail():
    engine, recipe, train, tail, hold, calls = _case()
    a = _fit(engine, recipe, train, tail)
    b = _fit(engine, recipe, train, tail)
    one = engine.predict(a, hold, expected_sha=hold.sha256)
    assert one == engine.predict(b, hold, expected_sha=hold.sha256)
    alternate = _fit(engine, replace(recipe, seed=43), train, tail)
    assert alternate.fit_sha != a.fit_sha
    assert engine.predict(alternate, hold, expected_sha=hold.sha256).raw != one.raw
    bigger = replace(hold, rows=(*hold.rows, _row((999, 999), day=6, fixture=BIG_ID + 4, name="E")))
    before = len(calls)
    combined = engine.predict(a, bigger, expected_sha=bigger.sha256)
    assert combined.scaled[0] == one.scaled[0] and combined.probabilities is None
    assert len(calls) == before


@pytest.mark.parametrize("product,clock", [
    ("big5_early", "early_1900"), ("big5_live", "live_t20"),
    ("ww_win_dd", "early_1900"), ("jc_big5_2x1", "early_1900"), ("zc_leadgen", "sale_end_minus_180m"),
])
def test_same_engine_contract_preserves_independent_product_recipe(product, clock):
    scope = (product, clock, "synthetic-window", f"{product}-target")
    engine, recipe, t, c, p, _ = _case(scope=scope)
    fitted = _fit(engine, recipe, t, c)
    assert fitted.recipe.scope == scope
    assert engine.predict(fitted, p, expected_sha=p.sha256).scaled == ((-2,),)
    unrelated = replace(p, target="other-target")
    with pytest.raises(ValueError, match="scope or phase"):
        engine.predict(fitted, unrelated, expected_sha=unrelated.sha256)


def test_snapshot_copies_containers_and_refuses_stale_fingerprints():
    engine, recipe, train, tail, hold, calls = _case()
    mutable = [9, 1]
    row = FeatureRow("D", [BIG_ID + 3], hold.rows[0].decision_at, mutable)
    rows = [row]
    original = replace(hold, rows=rows)
    assert original.sha256 == hold.sha256
    mutable[0] = 100
    rows.clear()
    assert original.sha256 == hold.sha256
    with pytest.raises(FrozenInstanceError):
        row.row_id = "changed"

    changed = replace(train, labels=(replace(train.labels[0], weight=0.75),))
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        engine.fit(recipe, changed, tail, expected_train_sha=train.sha256, expected_tail_sha=tail.sha256)
    changed_tail = replace(tail, rows=(replace(tail.rows[0], values=(9, 4)), tail.rows[1]))
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        engine.fit(recipe, train, changed_tail, expected_train_sha=train.sha256, expected_tail_sha=tail.sha256)
    assert calls == []
    fitted = _fit(engine, recipe, train, tail)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        engine.predict(fitted, replace(hold, source_snapshot="other-source"), expected_sha=hold.sha256)


@pytest.mark.parametrize("which", ["equal_train", "equal_tail", "early_tail", "same_fixture", "wrong_phase"])
def test_holdout_and_label_cutoff_fail_before_fit(which):
    engine, recipe, train, tail, _, calls = _case()
    if which == "equal_train":
        train = replace(train, labels=(replace(train.labels[0], ready_at=recipe.train_cutoff),))
    elif which == "equal_tail":
        tail = replace(tail, labels=(tail.labels[0], replace(tail.labels[1], ready_at=recipe.predict_from)))
    elif which == "early_tail":
        tail = replace(tail, rows=(replace(tail.rows[0], decision_at=recipe.train_cutoff - timedelta(seconds=1)),
                                   tail.rows[1]))
    elif which == "same_fixture":
        tail = replace(tail, rows=(replace(tail.rows[0], fixture_ids=(BIG_ID,)), tail.rows[1]))
    else:
        train = replace(train, phase="predict", labels=())
    with pytest.raises(ValueError, match="causal window|same fixture|scope or phase"):
        _fit(engine, recipe, train, tail)
    assert calls == []


def test_forward_only_prediction_and_optional_calibration_validation():
    engine, recipe, train, tail, hold, _ = _case()
    fitted = _fit(engine, recipe, train, tail)
    for row in (replace(hold.rows[0], fixture_ids=(BIG_ID + 2,)),
                replace(hold.rows[0], decision_at=recipe.predict_from - timedelta(seconds=1))):
        wrong = replace(hold, rows=(row,))
        with pytest.raises(ValueError, match="forward window|fitted fixture"):
            engine.predict(fitted, wrong, expected_sha=wrong.sha256)
    with pytest.raises(ValueError, match="must not contain labels"):
        replace(hold, labels=train.labels)
    invalid_stages = replace(recipe.stages, probability_id="broken-v1",
                             fit_probability=lambda _x, _y: lambda x: [(1.1,) for _ in x])
    fitted = _fit(engine, replace(recipe, stages=invalid_stages), train, tail)
    with pytest.raises(ValueError, match="invalid probability output"):
        engine.predict(fitted, hold, expected_sha=hold.sha256)


def test_base_fit_identity_excludes_postprocessing_version():
    engine, recipe, train, tail, _, _ = _case()
    a = _fit(engine, recipe, train, tail)
    b = _fit(engine, replace(recipe, stages=replace(recipe.stages, scale_id="next-scale")), train, tail)
    assert a.base_fit_sha == b.base_fit_sha and a.fit_sha != b.fit_sha


def test_missing_view_columns_fail_before_any_model_fit():
    engine, recipe, train, tail, _, calls = _case()
    engine.register_view(View("extra", "v1", ("unavailable",)))
    altered = replace(recipe, components=(("core", "fake"), ("extra", "fake")))
    with pytest.raises(ValueError, match="missing view features"):
        _fit(engine, altered, train, tail)
    assert calls == []


def test_native_output_width_is_bound_by_the_calibration_tail():
    engine, recipe, train, tail, hold, _ = _case()
    engine.register_family(Family("variable", "v1", lambda *_, seed: lambda x: [
        (1.0, 2.0) if row[0] == 9 else (1.0,) for row in x
    ]))
    incompatible = replace(recipe, components=(("core", "variable"), ("context", "fake")),
                           stages=ScoreStages("variable-fuse", lambda raw: raw[("core", "variable")],
                                                  "identity-scale", lambda *_: lambda _raw, fused: fused))
    fitted = _fit(engine, incompatible, train, tail)
    with pytest.raises(ValueError, match="raw prediction width"):
        engine.predict(fitted, hold, expected_sha=hold.sha256)
