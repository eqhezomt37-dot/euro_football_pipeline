"""Phase 0B 合成 A/A：使用独立的旧引擎装配，不读库、模型包或历史 OOF。"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from model.configs import V34_EARLY_CLEAN, V34_LIVE_CLEAN
from model.core.antisym import compute_time_weights, make_pair_diff
from model.core.canonical_center import CanonicalPrefixCenterer
from model.core.feature_sets import get_feature_set
from model.core.raw_oof_store import _raw_frame, combine_view_family_duals, compute_ref_scales_from_duals
from model.core.v2_engine import _predict_view_family_duals, apply_antisym_skew_jitter, fit_v2_bundle
from prediction.model_adapters import fit_v34_family
from prediction.sample_recipe import v34_time_weights, v34_unit_labels
from prediction.v34_recipe import (
    b0_zero_aa, dataframe_to_v34_snapshot, make_v34_fit_transform, make_v34_recipe,
    wrap_frozen_v34_component,
)

EARLY = ("big5_early", "early_1900", V34_EARLY_CLEAN)
LIVE = ("big5_live", "closing_j1_proxy", V34_LIVE_CLEAN)
ATOL = 1e-10


def _data(cp, start, n):
    cols, _ = get_feature_set(cp[2].feature_set)
    rng = np.random.default_rng(start)
    rows = []
    for i in range(n):
        match = np.int64(5_000_000_000 + start * 100 + i)
        time = pd.Timestamp(year=2025, month=1, day=start, tz="UTC") + pd.Timedelta(minutes=i)
        cat = "corner" if i % 5 == 1 else "goal"
        # 大组、<80 小组和预测期未见的 corner_hcap 回退；同场两个时段专测 Zpen。
        kind = "hcap" if i % 7 == 0 and (cat == "goal" or start != 1) else "total"
        for half in (0, 1):
            factors = rng.normal(size=len(cols))
            level = (-1, -.5, 0, .5, 1)[np.digitize(factors[0] + .7 * factors[1], [-.9, -.2, .1, .9])]
            for side, sgn in zip(("home", "away") if kind == "hcap" else ("over", "under"), (1, -1)):
                feat = sgn * factors + rng.normal(0, .03, len(cols))
                feat[-1] = np.nan if i % 9 == 0 else feat[-1]
                rows.append(dict(**dict(zip(cols, feat)), match_id=match, pair_id=f"{match}x{half}", side_tag=side,
                                 is_half=half, mcat=cat, kind=kind, rel_round=1 + i % 12, league="EPL",
                                 season="2024-25", market_key=f"{cat}_{kind}_{half}", target_team="",
                                 decision_as_of_utc=time, kickoff_utc=time + pd.Timedelta(minutes=60),
                                 label_available_at=time + pd.Timedelta(minutes=211), unit=sgn * level,
                                 y_win=int(sgn * level > 0), y_push=int(level == 0), y_unb=int(sgn * level >= 0)))
    return pd.DataFrame(rows).astype({"match_id": "int64"})


def _snap(df, phase, cp=EARLY, **kw):
    return dataframe_to_v34_snapshot(df, product=cp[0], clock=cp[1], window_id="fold",
                                     phase=phase, source_snapshot="synthetic-source", **kw)


def _same(a, b):
    np.testing.assert_allclose(a, b, atol=ATOL, rtol=0)


@pytest.mark.parametrize("cp,width", [(EARLY, 43), (LIVE, 54)])
def test_gap1_identity_guards_and_immutable_meta(cp, width):
    df = _data(cp, 1, 2)
    snap = _snap(df, "train", cp)
    assert len(snap.features) == width and len(snap.sha256) == 64
    assert snap.features == tuple(get_feature_set(cp[2].feature_set)[0])
    assert snap.rows[0].fixture_ids == (df.match_id.iloc[0],)
    assert not {"unit", "y_win", "y_unb", "label_available_at"} & snap.row_meta.keys()
    with pytest.raises(TypeError):
        snap.row_meta["other"] = ()
    assert _snap(df.assign(league="new"), "train", cp).sha256 != snap.sha256
    assert _snap(df.assign(label_available_at=df.kickoff_utc), "train", cp).labels[0].ready_at == (
        df.kickoff_utc.iloc[0] + pd.Timedelta(minutes=150))
    assert _snap(df.drop(columns=["unit", "label_available_at"]), "predict", cp).labels == ()
    for bad in (df.assign(season="2026-27"), df.assign(kickoff_utc=pd.Timestamp("2026-08-01", tz="UTC"))):
        with pytest.raises(ValueError, match="stress-only"):
            _snap(bad, "train", cp)
    with pytest.raises(ValueError, match="Int64"):
        _snap(df.assign(match_id=1.5), "train", cp)
    with pytest.raises(ValueError, match="pair"):
        _snap(pd.concat([df, df.iloc[:1]], ignore_index=True), "train", cp)


def test_gap2_frozen_transform_and_train_only_live_jitter():
    cp = LIVE
    train, tail = _data(cp, 1, 10), _data(cp, 10, 4)
    cols, _ = get_feature_set(cp[2].feature_set)
    for df in (train, tail):
        df["luck_overperf"] = 3.1
    source = _snap(train, "train", cp)
    fit = make_v34_fit_transform(skew_jitter_sigma=.008)
    frozen = fit(source)
    # 与权威旧调用逐列对账。校准/验证集分布改变，仍只应用 train 中心，不再拟合。
    def zero(df):
        return df.assign(luck_overperf=df.luck_overperf.where(df.mcat.eq("goal"), 0))
    legacy = CanonicalPrefixCenterer().fit(zero(train))
    for f, phase in ((train, "train"), (tail, "cal_tail"), (tail, "predict")):
        expected = legacy.transform(zero(f))
        if phase == "train":
            expected = apply_antisym_skew_jitter(expected, sigma=.008, seed=42)
        actual = frozen(_snap(f, phase, cp))
        _same([r.values for r in actual.rows], make_pair_diff(expected, cols))
    with pytest.raises(ValueError, match="train"):
        fit(_snap(tail, "cal_tail", cp))


def test_gap3_labels_and_group_time_weights():
    values = np.array([-1., -.5, 0., .5, 1.])
    win, unb, decisive = v34_unit_labels(values)
    assert win.tolist() == [0, 0, 0, 1, 1] and unb.tolist() == [0, 0, 1, 1, 1]
    assert decisive.tolist() == [True, True, False, True, True]
    with pytest.raises(ValueError):
        v34_unit_labels([np.nan])
    _same(v34_time_weights([1, 2, 5], ref_round=6, decay=.9),
          compute_time_weights(np.array([1, 2, 5]), ref_round=6, decay=.9).astype(np.float32))


def test_gap4_tree_native_nan_weights_and_nontree_refusal():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(140, 3)).astype(np.float32)
    u = np.where(x[:, 0] < 0, -1., 1.)
    x[::4, 2] = np.nan
    w = np.linspace(.5, 2, len(x))
    model = fit_v34_family("lgb_reg", x, x, u, w, seed=8)["lgb_reg"]
    out = model.predict(x)
    assert np.isfinite(out).all() and np.ptp(out) > 0
    with pytest.raises(ValueError):
        fit_v34_family("lin_reg", x, x, u, w, seed=8)


def test_gap1_to_5_six_family_independent_legacy_aa_and_b0():
    cp = EARLY
    spec = replace(cp[2], views=("L6d", "L1c"), decay=.991)
    df, ct, va = (_data(cp, day, n) for day, n in [(1, 64), (10, 18), (20, 22)])
    cols, dom = get_feature_set(spec.feature_set)
    tr, tail, valid = _snap(df, "train"), _snap(ct, "cal_tail"), _snap(va, "predict")
    engine, recipe = make_v34_recipe(spec, product=cp[0], clock=cp[1], window_id="fold", seed=42,
                                      train_cutoff=pd.Timestamp("2025-01-08", tz="UTC"),
                                      predict_from=pd.Timestamp("2025-01-18", tz="UTC"))
    seen = []
    real_fit = recipe.fit_transform
    def once(s):
        seen.append(s.phase)
        return real_fit(s)
    run = engine.fit(replace(recipe, fit_transform=once), tr, tail,
                     expected_train_sha=tr.sha256, expected_tail_sha=tail.sha256)
    pred = engine.predict(run, valid, expected_sha=valid.sha256)
    assert seen == ["train"] and pred.probabilities is None
    # 金标从原始 DataFrame 单独拟合，不以新引擎结果作参考。
    def zero(f):
        return f.assign(luck_overperf=f.luck_overperf.where(f.mcat.eq("goal"), 0))
    cc = CanonicalPrefixCenterer().fit(zero(df))
    old = fit_v2_bundle(cc.transform(zero(df)), cols, dom, views=spec.views, family_weights=spec.family_weights,
                        seed=42, decay=.991, n_jobs=1, group_workers=1, include_fallback=True, fit_ref_scales=False)
    _, gold_tail = _predict_view_family_duals(old, cc.transform(zero(ct)))
    _, gold = _predict_view_family_duals(old, cc.transform(zero(va)))
    def flatten(raw):
        return {k: np.asarray(v)[:, 0] for k, v in raw.items()}
    assert set(gold) == set(pred.raw) == set(recipe.components)
    for key in gold:
        _same(gold[key], flatten(pred.raw)[key])
        _same(gold_tail[key], flatten(run.tail_raw)[key])
        _same(gold[key][0::2] + gold[key][1::2], 0)
    # 排除常数/空模型假绿，且证明罚前与罚后不是同一个量。
    for family in spec.family_weights:
        assert np.ptp(gold[("L1c", family)]) > 0, family
    ref = compute_ref_scales_from_duals(ct, gold_tail, spec.views, spec.family_weights)
    scored = combine_view_family_duals(va, gold, spec.views, spec.family_weights, ref, spec.zpen_gamma,
                                       return_bundle=True)
    _same(np.asarray(pred.scaled)[:, 0], scored["score_policy"])
    assert np.max(np.abs(scored["score_policy"] - scored["score_raw_odd"])) > .01
    args = (_raw_frame(ct, [gold_tail]), _raw_frame(va, [gold]), {"components": [
        dict(name="seed42", weight=1, zpen_gamma=spec.zpen_gamma, views=spec.views, family_weights=spec.family_weights)]})
    new_tail, new_val = _raw_frame(ct, [flatten(run.tail_raw)]), _raw_frame(va, [flatten(pred.raw)])
    layers = b0_zero_aa(*args, candidate_cal_tail_raw=new_tail, candidate_valid_raw=new_val)
    assert set(layers) == {f"L{i}" for i in range(1, 7)}
    assert all(r["basis"] == "independent_raw" and r["max_abs_diff"] <= ATOL for r in layers.values())
    replay = b0_zero_aa(*args)
    assert replay["L1"]["max_abs_diff"] is None and replay["L2"]["max_abs_diff"] is None
    assert all(replay[f"L{i}"]["max_abs_diff"] <= ATOL for i in range(3, 7))
    with pytest.raises(ValueError, match="identities"):
        b0_zero_aa(*args, candidate_cal_tail_raw=new_tail, candidate_valid_raw=new_val.iloc[::-1])
    col = "comp__0__L6d__lin_reg"
    new_val.loc[0, col] += 10
    changed = b0_zero_aa(*args, candidate_cal_tail_raw=new_tail, candidate_valid_raw=new_val)
    assert changed["L1"]["max_abs_diff"] <= ATOL and changed["L2"]["max_abs_diff"] > 9
    assert changed["L6"]["max_abs_diff"] > 0


def test_b0_two_frozen_components_and_ref_scale_drift():
    from model.core.raw_oof_store import RawOOFStore

    cal, valid = _data(EARLY, 10, 8), _data(EARLY, 20, 10)
    rng = np.random.default_rng(41)
    # 两个不同的非零 raw 分量；若错误地把 L6 直接设置成某一个子包的 L5，零差断言会失败。
    def raw(f):
        return _raw_frame(f, [{("L1c", "lin_reg"): rng.normal(size=len(f))},
                              {("L6d", "lgb_reg"): rng.normal(size=len(f))}])
    a, b = raw(cal), raw(valid)
    metadata = {"components": [dict(name="A", weight=.2, zpen_gamma=.15,
                                    views=["L1c"], family_weights={"lin_reg": 1}),
                               dict(name="B", weight=.8, zpen_gamma=.30, mkt_zcal=True,
                                    views=["L6d"], family_weights={"lgb_reg": 1})]}
    result = b0_zero_aa(a, b, metadata)
    assert result["L6"] == {"max_abs_diff": 0., "basis": "shared_frozen_raw"}
    changed = a.copy()
    key = "comp__0__L1c__lin_reg"
    changed[key] *= 2
    diff = b0_zero_aa(a, b, metadata, candidate_cal_tail_raw=changed, candidate_valid_raw=b)
    for k in ("L1", "L3", "L4", "L5", "L6"):
        assert diff[k]["max_abs_diff"] > 0
    assert diff["L2"]["max_abs_diff"] == 0
    def legacy(n):
        return RawOOFStore._replay_frame(b, n, metadata, family_weights=None, views=None, families=None,
                                         zpen_gamma=None, mkt_zcal=None, component_weights=None)
    _same(diff["L6"]["max_abs_diff"], np.max(np.abs(legacy(a) - legacy(changed))))


def test_nonunit_sample_weights_pass_to_fit_and_are_not_ignored():
    # 这里保留非均匀权重，防止全部改为 1 后仍因其它测试默认等权而假绿。
    from model.core.v2_engine import _fit_single_family
    rng = np.random.default_rng(93)
    x = rng.normal(size=(90, 4)).astype(np.float32)
    y = np.r_[np.ones(45), -np.ones(45)].astype(np.float32)
    w = np.r_[np.full(45, .1), np.full(45, 2)].astype(np.float32)
    params = (y, (y > 0).astype(np.int64), (y >= 0).astype(np.int64), y != 0)
    for name in ("ridge_lo", "ridge_hi"):
        ref = _fit_single_family("lin_reg", x, x, *params, w, .45, 42, 1)[name].predict(x)
        new = fit_v34_family("lin_reg", x, x, y, w, seed=42)[name].predict(x)
        flat = fit_v34_family("lin_reg", x, x, y, np.ones_like(w), seed=42)[name].predict(x)
        _same(ref, new)
        assert np.max(np.abs(flat - new)) > 1e-4


def test_wrap_frozen_v34_component_predicts_via_engine():
    # 冻结子包零拟合推理：经 Engine.predict 输出与原生 predict_v2_bundle 逐层等价。
    from model.core.v2_engine import _predict_view_family_duals, fit_v2_bundle, predict_v2_bundle
    from model.core.raw_oof_store import compute_ref_scales_from_duals
    from model.core.canonical_center import CanonicalPrefixCenterer
    from model.core.antisym import make_pair_diff
    tr = _data(EARLY, 1, 50)
    te = _data(EARLY, 20, 10)
    cols, dom = get_feature_set("V3_3_EARLY_CLEAN")
    centerer = CanonicalPrefixCenterer().fit(tr)
    tr_c = centerer.transform(tr.copy())
    tr_d = tr_c.copy()
    tr_d[cols] = make_pair_diff(tr_c, cols)
    bundle = fit_v2_bundle(tr_d, cols, dom, views=("L1c",), family_weights={"lin_reg": 0.5, "cls_bt": 0.5},
                           decay=1.0, zpen_gamma=0.3, seed=42, tree_backend="sklearn")
    _, tr_raw = _predict_view_family_duals(bundle, tr_d)
    bundle["ref_scales"] = compute_ref_scales_from_duals(tr_d, tr_raw, bundle["views"], bundle["family_weights"])
    te_c = centerer.transform(te.copy())
    te_d = te_c.copy()
    te_d[cols] = make_pair_diff(te_c, cols)
    ref = predict_v2_bundle(bundle, te_d, return_bundle=True)
    snap = dataframe_to_v34_snapshot(te, product="big5_early", clock="early_1900", window_id="w_frozen",
                                     phase="predict", source_snapshot="s1")
    eng, fitted = wrap_frozen_v34_component(
        bundle, product="big5_early", clock="early_1900", window_id="w_frozen",
        predict_from=pd.Timestamp("2025-01-19", tz="UTC"),
        canonical_centerer=centerer, zero_nongoal_luck=False, source_sha="frozen_test",
    )
    pred = eng.predict(fitted, snap, expected_sha=snap.sha256)
    _same(ref["score_policy"], np.asarray(pred.scaled)[:, 0])
    meta = dict(snap.row_meta)
    _same(ref["score_raw_odd"], fitted._scale.bundle(pred.raw, meta)["score_raw_odd"])
