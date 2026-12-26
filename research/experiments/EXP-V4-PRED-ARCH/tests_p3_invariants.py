"""P3 合成数据不变量：不读取冻结大表、不训练树模型。"""
import numpy as np
import pandas as pd
import pytest

from products.settlement import five_state_geometry
from p3_preprocessing import (
    pair_indices, reverse_5bit_mask, verify_flip_invariants,
    ComboPreprocessor, AntisymDecomposer, CausalC1Preprocessor,
    AntisymCausalC1Preprocessor,
)
from p3_models_and_runner import (
    JointMaskedFiveStateLogit, check_analytic_gradient, validate_probs,
    blend_legal, cache_decision, enforce_fit_budget, fit_b04b_lgbm_5state,
)
from scripts import kaggle_m3_batch4_runner as b4
from scripts import kaggle_m3_six_cell_map as base


def paired_data(n_matches=12):
    rows = []
    kinds = (("hcap", "asian_handicap", .25), ("total", "goal_line", 2.25),
             ("team_total", "home_goal_ft", 1.75))
    for m in range(n_matches):
        for kind, market, line in kinds:
            for side in (("home", "away") if kind == "hcap" else ("over", "under")):
                sign = 1.0 if side in ("home", "over") else -1.0
                rows.append({"match_id": np.int64(3_100_000_001 + m), "market": market, "kind": kind,
                             "side": side, "side_tag": side, "line": sign * line if kind == "hcap" else line,
                             "is_star": int(m % 2), "is_half": int(m % 3 == 0), "league": "L1",
                             "mcat": "goal", "edge": sign * (0.3 + m / 20), "abs_scale": 2.0 + m / 10,
                             "xg_edge_all": sign * (.1 + m / 30), "luck_overperf": float(m % 4),
                             "unit": 0.0, "y_unb": 1})
    df = pd.DataFrame(rows)
    _, _, masks = five_state_geometry(df[["kind", "side", "line", "is_star"]])
    for i in range(0, len(df), 2):
        legal_a = np.flatnonzero([(masks[i] >> s) & 1 for s in range(5)])
        y = int(legal_a[(i // 2) % len(legal_a)])
        units = np.array([-1., -.5, 0., .5, 1.])
        df.loc[i, "unit"] = units[y]; df.loc[i + 1, "unit"] = -units[y]
    df["y_unb"] = (df.unit.to_numpy(dtype=np.float64) >= 0).astype(np.int64)
    return df


def test_d_pairing_decomposition_and_five_state_mirror():
    df = paired_data()
    opp = pair_indices(df)
    assert np.array_equal(opp[opp], np.arange(len(df)))
    assert df.match_id.dtype == np.dtype("int64")
    raw = df[["edge", "abs_scale"]]
    prep = ComboPreprocessor(raw.columns, missing_indicator_cols=())
    z = prep.fit_transform(df)
    dec = AntisymDecomposer(prep.output_feature_names).fit(df, z)
    d = dec.transform(df, z)
    assert any(x["role"] == "pure_sym" for x in dec.col_roles)
    assert np.max(np.abs(d[:, dec.anti_indices] + d[opp][:, dec.anti_indices])) < 1e-10
    assert np.max(np.abs(d[:, dec.sym_indices] - d[opp][:, dec.sym_indices])) < 1e-10
    _, _, mask = five_state_geometry(df[["kind", "side", "line", "is_star"]])
    assert np.array_equal(mask[opp], reverse_5bit_mask(mask))
    y5 = np.searchsorted(np.array([-1., -.5, 0., .5, 1.]), df.unit.to_numpy(dtype=np.float64))
    assert np.array_equal(y5[opp], 4 - y5)
    assert np.array_equal(df.y_unb.to_numpy(), (df.unit.to_numpy() >= 0).astype(np.int64))
    assert np.array_equal(df.unit.to_numpy()[opp], -df.unit.to_numpy())
    report = verify_flip_invariants(df, d, dec.anti_indices, dec.sym_indices)
    assert report["max_anti_sum"] < 1e-10
    # 反对称线性头 + 对偶先验严格产生镜像概率。
    prior = np.zeros((len(df), 5))
    legal = ((mask[:, None] >> np.arange(5)) & 1).astype(bool)
    prior[legal] = 1.0
    prior /= prior.sum(axis=1, keepdims=True)
    logits = np.zeros((len(df), 5))
    logits += d[:, dec.anti_indices[0], None] * np.array([-1., -.5, 0., .5, 1.])[None, :]
    from scipy.special import softmax
    p = softmax(np.where(legal, logits + np.log(np.maximum(prior, 1e-35)), -np.inf), axis=1)
    assert verify_flip_invariants(df, d, dec.anti_indices, dec.sym_indices, p)["max_prob_mirror_diff"] < 1e-12
    with pytest.raises(ValueError): pair_indices(df.iloc[:-1])
    with pytest.raises(ValueError): pair_indices(pd.concat([df.iloc[:2], df.iloc[:1]], ignore_index=True))


def test_joint_logit_gradient_prior_and_fit_contract():
    df = paired_data(8)
    _, _, mask = five_state_geometry(df[["kind", "side", "line", "is_star"]])
    X = df[["edge", "abs_scale"]].to_numpy(float)
    y = np.searchsorted(np.array([-1., -.5, 0., .5, 1.]), df.unit.to_numpy(dtype=np.float64)).astype(np.int64)
    legal = ((mask[:, None] >> np.arange(5)) & 1).astype(bool)
    prior = legal.astype(float); prior /= prior.sum(axis=1, keepdims=True)
    assert check_analytic_gradient(X, y, mask, prior, eps=1e-6) < 1e-6
    model = JointMaskedFiveStateLogit(maxiter=250)
    zero = np.zeros(X.shape[1] * 5 + 5)
    p0 = model._loss_grad(zero, X, y, mask, prior)[2]
    assert np.max(np.abs(p0 - prior)) < 1e-14
    receipt = model.fit(X, y, mask, prior)
    p = model.predict_proba(X, mask, prior)
    assert receipt["success"] and receipt["loss_final"] < receipt["loss_init"]
    assert validate_probs(p, mask)["max_illegal_mass"] == 0.0
    assert np.max(np.abs(p.sum(axis=1) - 1.)) < 1e-12


def test_fold_only_combo_and_c1_fit():
    df = paired_data(8)
    cols = ("edge", "abs_scale", "xg_edge_all", "luck_overperf")
    n = ComboPreprocessor(cols); n.fit(df); before = n.transform(df)
    val = df.copy(); val.loc[:, list(cols)] = 1e6; val.loc[:, "xg_edge_all"] = -1e6
    assert np.array_equal(before, n.transform(df))
    c = CausalC1Preprocessor(cols); c.fit(df); c_before = c.transform(df)
    _ = c.transform(val)
    assert np.array_equal(c_before, c.transform(df))


def test_dc_pipeline_and_flip_invariants():
    df = paired_data(8)
    cols = ("edge", "abs_scale", "xg_edge_all", "luck_overperf")
    dc = AntisymCausalC1Preprocessor(cols); X = dc.fit_transform(df)
    assert np.isfinite(X).all()
    report = verify_flip_invariants(df, X, dc.anti_indices, dc.sym_indices)
    assert report["max_anti_sum"] < 1e-10 and report["max_sym_diff"] < 1e-10


def test_zero_fit_blends_preserve_any_legal_support():
    df = paired_data(5)
    _, _, mask = five_state_geometry(df[["kind", "side", "line", "is_star"]])
    legal = ((mask[:, None] >> np.arange(5)) & 1).astype(bool)
    a = legal * np.arange(1, 6)[None, :]; a = a / a.sum(axis=1, keepdims=True)
    b = legal * np.arange(5, 0, -1)[None, :]; b = b / b.sum(axis=1, keepdims=True)
    for p in (a, blend_legal(a, b, mask), blend_legal(a, b, mask, .5)):
        assert validate_probs(p, mask)["max_illegal_mass"] == 0.0
        assert np.max(np.abs(p.sum(axis=1) - 1.)) < 1e-12


def test_cache_signature_and_budget_hard_stop(tmp_path):
    receipt = tmp_path / "receipt.json"
    receipt.write_text('{"signature_sha256":"sig","oof_sha256":"oof","new_fits":1}', encoding="utf-8")
    assert cache_decision(receipt, "sig", "oof") == {"cache_hit": True, "new_fits": 0}
    with pytest.raises(RuntimeError): enforce_fit_budget({"total_new_fits": 1}, 1, 1)


def test_large_match_ids_stay_int64():
    df = paired_data(1)
    assert df.match_id.dtype == np.dtype("int64")
    _ = pair_indices(df)
    assert int(df.match_id.max()) == 3_100_000_001


def test_lgbm_native_fit_matches_batch4_fit():
    df = paired_data(5)
    cols = ["edge", "abs_scale"]
    X = df[cols].to_numpy(dtype=np.float64)
    _, _, mask = five_state_geometry(df[["kind", "side", "line", "is_star"]])
    y = np.searchsorted(np.array([-1., -.5, 0., .5, 1.]), df.unit.to_numpy(dtype=np.float64)).astype(np.int64)
    legal = ((mask[:, None] >> np.arange(5)) & 1).astype(bool)
    prior = legal.astype(np.float64); prior /= prior.sum(axis=1, keepdims=True)
    for j, name in enumerate(b4.MP): df[name] = prior[:, j]
    model, predict, _, _ = fit_b04b_lgbm_5state(X, y, mask, prior, feature_names=cols)
    expected, _ = b4._fit(df, y, cols, "lightgbm", base.load_config(), 42,
                          np.ones(len(df), dtype=np.float64), "cpu", "B04_B_5state_init_score", 5,
                          prior=prior, _X_tr=X)
    actual_probs = predict(X, mask, prior)
    expected_probs = b4._restrict(expected(df), mask)
    assert np.max(np.abs(actual_probs - expected_probs)) < 1e-12

