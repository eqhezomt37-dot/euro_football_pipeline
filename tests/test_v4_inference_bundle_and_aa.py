"""冻结清单、生命周期及同源 A/A：仅合成资产，不消费现役模型/数据。"""
from hashlib import sha256
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax

from prediction.sample_recipe import SCORE_UNIT
from products.settlement import five_state_geometry, settle, settlement_pnl
from scripts import kaggle_m3_batch4_runner as research
from scripts.analyze_m3_batch4_zero_retrain import select_match_top1_and_cap
from verification.v4_inference_bundle import (
    load_frozen_assets, validate_decision_snapshots, verify_bundle_assets_stage1, verify_feature_frame_stage2,
)


CUTOFF = "2026-06-01T00:00:00Z"
CODE = "a" * 40
SOURCE = sha256(b"synthetic-dev-source").hexdigest()


def payload(value):
    return json.dumps(value, allow_nan=False).encode("utf-8-sig")


def asset(root, name, data, *, fitted=False):
    (root / name).write_bytes(data)
    ref = {"path": name, "sha256": sha256(data).hexdigest()}
    return dict(ref, fit_cutoff_utc=CUTOFF) if fitted else ref


def f14_doc():
    ns = pd.Timestamp(CUTOFF).value
    return {"fit_cutoff_utc": CUTOFF, "parameters": {
        "schema_ver": "f14_dev_frozen_v1", "cutoff_utc": CUTOFF, "cutoff_ns": ns,
        "max_ready_ns": ns - 1, "l2": 12.0, "half_life_days": 440, "buffer_sec": 9000,
        "lg_to_i": {"39": 0}, "tm_to_i": {"101": 0, "102": 1}, "team_name_to_id": {"A": "101"},
        "params_by_cat": {cat: [[.1], [.2], [.5, -.5], [.3, -.3]] for cat in ("goal", "corner", "card")},
    }}


@pytest.fixture
def setup_bundle(tmp_path):
    features = pd.DataFrame({"F14": [1.0], "water": [0.9]})
    a = dict(
        model_weights={"seed42": asset(tmp_path, "weight", b"synthetic-test-model")},
        feature_schema=[["F14", "float64"], ["water", "float64"]],
        feature_generators={"F14": asset(tmp_path, "F14.json", payload(f14_doc()), fitted=True)},
        learned_prior={"enabled": False}, calibrator={"enabled": False},
        strategy={"water_min": 0.6, "ev_min": -0.99, "q25_history_pool": "disabled", "cap": 2},
        missing_and_cold_start={"missing": "native_nan", "cold_start": "uniform_legal_mask"},
        provenance={"code_commit": CODE, "source_data_sha256": SOURCE},
        training={"fit_cutoff_utc": CUTOFF, "fit_seasons": ["2024-25", "2025-26"], "used_exposure_for_fit": False})
    return a, features


def manifest(root, assets):
    data = payload({"frozen_learned_assets": assets})
    path = root / "manifest.json"
    path.write_bytes(data)
    return path, sha256(data).hexdigest()


def load(path, sha, f):
    return load_frozen_assets(path, expected_sha256=sha, code_commit=CODE, source_data_sha256=SOURCE, features=f)


@pytest.mark.parametrize("key", [
    "model_weights", "feature_schema", "feature_generators", "learned_prior", "calibrator",
    "strategy", "missing_and_cold_start", "provenance", "training"])
def test_each_frozen_asset_is_required(tmp_path, setup_bundle, key):
    a, f = setup_bundle
    del a[key]
    with pytest.raises(ValueError, match="expected fields"):
        load(*manifest(tmp_path, a), f)


@pytest.mark.parametrize("obj,changes", [
    ("training", {"fit_cutoff_utc": "2026-07-01T00:00:00Z"}),
    ("training", {"fit_seasons": ["2026-27"]}),
    ("training", {"used_exposure_for_fit": True}),
    ("training", {"fit_cutoff_utc": "2026-06-01"}),
    ("F14", {"fit_cutoff_utc": "2026-06-01T00:00:01Z"}),
    ("F14", {"fit_cutoff_utc": "2026-11-01T00:00:00Z"}),
    ("F14", {"sha256": "0"*64}),
    ("provenance", {"code_commit": "b"*40}), ("provenance", {"source_data_sha256": "c"*64}),
    ("learned_prior", {"enabled": True}), ("calibrator", {"enabled": True}),
    ("strategy", {"water_min": -1}), ("strategy", {"cap": False}),
    ("missing_and_cold_start", {"missing": ""})])
def test_reject_even_if_manifest_bytes_match(tmp_path, setup_bundle, obj, changes):
    a, f = setup_bundle
    (a["feature_generators"]["F14"] if obj == "F14" else a[obj]).update(changes)
    with pytest.raises(ValueError):
        load(*manifest(tmp_path, a), f)


@pytest.mark.parametrize("file", ["weight", "F14.json", "prior", "calibrator", "manifest.json"])
def test_actual_bytes_tamper_then_restore(tmp_path, setup_bundle, file):
    a, f = setup_bundle
    for role, name in (("learned_prior", "prior"), ("calibrator", "calibrator")):
        a[role] = {"enabled": True, "asset": asset(tmp_path, name, payload({"p": 0.6}), fitted=True)}
    m = manifest(tmp_path, a)
    pristine = (tmp_path / file).read_bytes()
    before = load(*m, f)
    (tmp_path / file).write_bytes(pristine + b" ")
    with pytest.raises(ValueError, match="bytes"):
        load(*m, f)
    (tmp_path / file).write_bytes(pristine)
    assert load(*m, f) == before
    with pytest.raises(TypeError):
        before[0]["strategy"]["cap"] = 3


def test_fitted_bytes_cannot_contradict_manifest_or_freeze_world_state(tmp_path, setup_bundle):
    a, f = setup_bundle
    a["feature_generators"]["dynamic_causal_state"] = a["feature_generators"]["F14"]
    with pytest.raises(ValueError, match="runtime state"):
        load(*manifest(tmp_path, a), f)
    del a["feature_generators"]["dynamic_causal_state"]
    a["feature_generators"]["F14"] = asset(tmp_path, "F14.json", payload(
        {"fit_cutoff_utc": "2026-10-01T00:00:00Z", "parameters": {"slope": 1}}), fitted=True)
    with pytest.raises(ValueError, match="F14"):
        load(*manifest(tmp_path, a), f)


def test_schema_is_exact_without_silent_projection_or_dtype_cast(tmp_path, setup_bundle):
    a, f = setup_bundle
    m = manifest(tmp_path, a)
    for bad in (f.iloc[:, ::-1], f.astype("float32"), f.iloc[:, :1], f.assign(extra=1), f.set_axis(["F14", "F14"], axis=1)):
        with pytest.raises(ValueError, match="schema/order"):
            load(*m, bad)


def test_world_state_advances_without_refitting_or_overwriting_assets(tmp_path, setup_bundle):
    a, f = setup_bundle
    m = manifest(tmp_path, a)
    snap = {"snapshot_sha256": "f"*64, "asof_utc": "2026-12-20T08:00:00Z", "available_at_utc": "2026-12-20T09:00:00Z"}
    decision = "2026-12-20T11:00:00Z"
    immutable = load(*m, f)
    kwargs = dict(frozen_learned_assets=immutable[0], decision_at_utc=decision, dynamic_causal_state=snap, realtime_decision_input=snap)
    validate_decision_snapshots(**kwargs)
    validate_decision_snapshots(**{**kwargs, "dynamic_causal_state": dict(snap, snapshot_sha256="d"*64, asof_utc=decision, available_at_utc=decision)})
    with pytest.raises(ValueError, match="model fit cutoff"):
        validate_decision_snapshots(**{**kwargs, "decision_at_utc": CUTOFF})
    assert immutable == load(*m, f)
    for role in ("dynamic_causal_state", "realtime_decision_input"):
        for bad in (dict(snap, F14=a["feature_generators"]["F14"]), dict(snap, available_at_utc="2026-12-20T11:00:01Z")):
            with pytest.raises(ValueError):
                validate_decision_snapshots(**{**kwargs, role: bad})
    del a["feature_generators"]["F14"]
    with pytest.raises(ValueError, match="F14"):
        load(*manifest(tmp_path, a), f)


@pytest.mark.parametrize("prior_kind", ["theoretical", "historical"])
def test_batch4_genuine_synthetic_fit_vs_reloaded_inference(tmp_path, setup_bundle, monkeypatch, prior_kind):
    # 研究端走 Batch4 原生 fit_seed；消费端只读验签后的 Booster 字节，不再训练。
    a, _ = setup_bundle
    cols = ["F14", "water"]
    i = np.arange(80, dtype=np.int64)
    f = pd.DataFrame(dict(match_id=2**33 + i//2, market_key="goal_line", side_tag=np.where(i%2, "under", "over"),
                          kind="total", line=2.25, is_star=False, hk_odds=.8+(i%7)/20,
                          opp_hk_odds=.95, sales_day="2026-05-10", fact=(i//2)%5))
    f["side"] = f.side_tag
    f["unit"] = [SCORE_UNIT[settle(n, line, side)] for n, line, side in zip(f.fact, f.line, f.side)]
    f["F14"], f["water"] = np.sin(i)*.5, f.hk_odds
    tr, va = f.iloc[:68].copy(), f.iloc[68:].copy()
    exp = "B04_B_5state_init_score" if prior_kind == "theoretical" else "B04_C_hist_freq_prior_resid_lgbm"
    config = {"models": {"lightgbm": {"n_estimators": 3, "num_leaves": 4, "min_child_samples": 2}}}
    train = lgb.train

    def save_booster(*args, **kwargs):
        fitted = train(*args, **kwargs)
        a["model_weights"]["seed42"] = asset(tmp_path, "weight", fitted.model_to_string().encode("utf8"))
        return fitted

    monkeypatch.setattr(lgb, "train", save_booster)
    predictor, nfit = research.fit_seed(tr, exp, cols, config, 42, "lightgbm", "cpu")
    assert nfit == 1
    valid = research.enrich(va, exp)
    expected = predictor(valid)
    # 历史支线冻结成熟训练频数；推理端只加载模型+表，不许接触训练标签。
    train_masks = five_state_geometry(tr)[2]
    if prior_kind == "historical":
        prior_fn = research.causal_hist_freq_prior_fn(np.searchsorted(research.UNITS, tr.unit), train_masks)
        table = {str(int(k)): prior_fn(tr.loc[train_masks == k].iloc[:1])[0].tolist() for k in np.unique(train_masks)}
        a["learned_prior"] = {"enabled": True, "asset": asset(tmp_path, "prior", payload(table), fitted=True)}

    # 推理时不提供赛后事实、标签或研究端富化表。F14 由独立当前输入及冻结参数生成。
    live = va.drop(columns=["unit", "fact", "F14", "water"]).copy()
    # 真正两阶段：先验参数，再对从当前输入实际生成的特征表验签；不造空模板。
    m, fingerprint = manifest(tmp_path, a)
    stage1 = verify_bundle_assets_stage1(m, expected_sha256=fingerprint, code_commit=CODE,
                                         source_data_sha256=SOURCE)
    spec, blobs = stage1["model"], stage1["verified_bytes"]
    alpha = json.loads(blobs["feature_generators"]["F14"])["parameters"]["params_by_cat"]["goal"][2][0]
    live["F14"] = np.sin(live.index.to_numpy()) * alpha
    live["water"] = live.hk_odds
    evidence = pd.DataFrame({k: [{"source_id": "separate-oracle", "available_at": CUTOFF, "value": v}
                                 for v in va[k]] for k in cols}, index=va.index)
    verify_feature_frame_stage2(stage1, live[cols], evidence=((i, r.to_dict()) for i, r in evidence.iterrows()),
                                decision_at_utc="2026-06-02T00:00:00Z")
    masks = five_state_geometry(live)[2]
    if prior_kind == "theoretical":
        priors = research.market_features(live)[research.MP].to_numpy()
        np.testing.assert_array_equal(priors, valid[research.MP].to_numpy())
    else:
        table = json.loads(blobs["learned_prior"])
        priors = np.array([table[str(int(k))] for k in masks])
        np.testing.assert_array_equal(priors, prior_fn(valid))
    booster = lgb.Booster(model_str=blobs["model_weights"]["seed42"].decode())
    raw = booster.predict(live[cols], raw_score=True, num_threads=1)
    got = research._restrict(softmax(raw + np.log(np.maximum(priors, 1e-35)), axis=1), masks)
    assert np.max(np.abs(expected - priors)) > 1e-5  # 确有非零学习残差，不是只比对先验。
    np.testing.assert_array_equal(got, expected)
    assert np.all(got[(masks[:, None] & (1 << np.arange(5))) == 0] == 0)
    expected_ev, ev = expected @ research.UNITS, got @ research.UNITS
    np.testing.assert_array_equal(ev, expected_ev)
    s = spec["strategy"]
    ranked = va.assign(score=expected_ev).sort_values(["score", "match_id", "side_tag"], ascending=[False, True, True])
    expected_ids = ranked[ranked.hk_odds.ge(s["water_min"]) & ranked.score.ge(s["ev_min"])].drop_duplicates("match_id").head(2).index
    picked = select_match_top1_and_cap(live.assign(score=ev), "score", min_hk=s["water_min"], min_score=s["ev_min"], cap=s["cap"])
    np.testing.assert_array_equal(live.assign(score=ev).sort_values(["score","match_id","side_tag"], ascending=[False,True,True]).index, ranked.index)
    np.testing.assert_array_equal(picked.index, expected_ids)
    assert len(picked) == picked.match_id.nunique() == 2
    # 成熟后再结算；手算总分 2.25 的半输/半赢，不借用推理侧函数形成自证。
    ix = picked.index
    over = np.where(va.loc[ix, "fact"] > 2, 1., np.where(va.loc[ix, "fact"] == 2, -.5, -1.))
    unit = np.where(va.loc[ix, "side"].eq("over"), over, -over)
    np.testing.assert_array_equal(va.loc[ix, "unit"], unit)
    np.testing.assert_array_equal(settlement_pnl(va.loc[ix, "unit"], picked.hk_odds), np.where(unit > 0, unit*picked.hk_odds, unit))


@pytest.mark.parametrize("bad", ["legacy-fake", "category", "shape", "nonfinite", "nan", "negative-index",
                                 "vector-bool", "leaked-ready", "cutoff-mismatch", "alias", "ns", "version", "field"])
def test_stage1_f14_real_shape_or_fail_closed(tmp_path, setup_bundle, bad):
    a, _ = setup_bundle
    doc = f14_doc()
    p = doc["parameters"]
    if bad == "legacy-fake":
        doc["parameters"] = {"multiplier": .5}
    elif bad == "category":
        del p["params_by_cat"]["card"]
    elif bad == "shape":
        p["params_by_cat"]["goal"][2].pop()
    elif bad in ("nonfinite", "nan", "vector-bool"):
        p["params_by_cat"]["corner"][1][0] = {"nonfinite": float("inf"), "nan": float("nan"), "vector-bool": True}[bad]
    elif bad == "negative-index":
        p["lg_to_i"]["39"] = -1
    elif bad == "leaked-ready":
        p["max_ready_ns"] = p["cutoff_ns"] + 1
    elif bad == "ns":
        p["cutoff_ns"] -= 1
    elif bad == "alias":
        p["team_name_to_id"] = {"canonical": None}
    elif bad == "cutoff-mismatch":
        p["cutoff_utc"] = "2026-06-01T00:00:00.000000001Z"
        p["cutoff_ns"] += 1
    elif bad == "version":
        p["schema_ver"] = "unversioned"
    else:
        del p["team_name_to_id"]
    a["feature_generators"]["F14"] = asset(tmp_path, "F14.json", json.dumps(doc).encode(), fitted=True)
    m, fingerprint = manifest(tmp_path, a)
    with pytest.raises(ValueError):
        verify_bundle_assets_stage1(m, expected_sha256=fingerprint, code_commit=CODE, source_data_sha256=SOURCE)


def test_stage2_checks_actual_frame_missing_mask_source_value_time_and_order(tmp_path, setup_bundle):
    a, frame = setup_bundle
    m, fingerprint = manifest(tmp_path, a)
    stage1 = verify_bundle_assets_stage1(m, expected_sha256=fingerprint, code_commit=CODE, source_data_sha256=SOURCE)
    (tmp_path / "F14.json").write_bytes(b"changed after verification")
    assert json.loads(stage1["verified_bytes"]["feature_generators"]["F14"]) == f14_doc()
    frame.loc[0, "F14"] = np.nan
    frame.loc[1] = [1., 1.2]
    decision = "2026-06-02T00:00:00Z"
    ev = pd.DataFrame({k: [dict(source_id="oracle", available_at=decision, value=v) for v in values]
                       for k, values in (("F14", [None, 1.]), ("water", [.9, 1.2]))})
    def verify(f, evidence):
        return verify_feature_frame_stage2(stage1, f, evidence=((i, r.to_dict()) for i, r in evidence.iterrows()),
                                           decision_at_utc=decision)
    assert verify(frame, ev)["missing_by_feature"] == {"F14": 1, "water": 0}
    for f, evidence in ((frame.iloc[:0], ev.iloc[:0]), (frame.iloc[:, ::-1], ev), (frame.astype("float32"), ev),
                        (frame, ev.iloc[::-1]), (frame.fillna(0.), ev), (frame.replace(1.2, np.inf), ev)):
        with pytest.raises(ValueError):
            verify(f, evidence)
    for change in ({"value": None}, {"value": .89}, {"source_id": ""}, {"available_at": "2026-06-02T00:00:00.000000001Z"}):
        changed = ev.copy()
        changed.at[0, "water"] = {**ev.at[0, "water"], **change}
        with pytest.raises(ValueError):
            verify(frame, changed)

    with pytest.raises(ValueError, match="verified stage1"):
        verify_feature_frame_stage2(stage1.fields, frame, evidence=[], decision_at_utc=decision)
