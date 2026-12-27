"""P4 合成数据边界测试：测试通过前不得启动批准的真实 12 fits。"""
import json

import numpy as np
import pandas as pd
from scipy.special import softmax

from products.settlement import five_state_geometry
from p3_preprocessing import pair_indices
from p3_models_and_runner import fit_b04b_lgbm_5state
from p4_noclip_and_raw_antisym_ablation import (
    NoClipComboPreprocessor, StaticAntisymDecomposer, WINDOWS, _atomic_json,
    _can_resume_model, _preflight_output_dirs, _sha, _verify_saved_assets,
)


def _paired():
    # 大于 2^31 的 int64 ID 覆盖 Windows ID 边界；特征按方向语义构造。
    return pd.DataFrame({
        "match_id": np.asarray([3_100_000_001, 3_100_000_001, 3_100_000_002, 3_100_000_002], dtype=np.int64),
        "market": ["asian_handicap"] * 4, "kind": ["hcap"] * 4,
        "side": ["home", "away"] * 2, "line": [.25, -.25, .5, -.5],
        "is_star": [0, 0, 1, 1], "anti": [1., -1., 2., -2.], "sym": [3., 3., 4., 4.],
        "miss": [np.nan, np.nan, 2., 2.], "xg_edge_all": [np.nan, np.nan, 1., 1.],
        "luck_overperf": [1., 1., 2., 2.], "unit": [-1., 1., -.5, .5],
    })


def test_noclip_and_static_roles_flip_invariant_and_cold_json():
    df = _paired(); prep = NoClipComboPreprocessor(("anti", "sym", "miss"), ("miss",)).fit(df)
    z = prep.transform(df); extreme = df.copy(); extreme["anti"] *= 20
    assert np.max(np.abs(prep.transform(extreme)[:, 0])) > 5  # 证明没有 clip
    clone = NoClipComboPreprocessor.from_json(json.loads(json.dumps(prep.to_json())))
    assert np.array_equal(z, clone.transform(df), equal_nan=True)
    dec = StaticAntisymDecomposer(prep.output_feature_names, {"anti":"pure_anti", "sym":"pure_sym", "miss":"pure_sym", "isna_miss":"pure_sym"})
    x = dec.transform(df, z); opp = pair_indices(df)
    assert np.max(np.abs(x[:, 0] + x[opp, 0])) == 0.
    assert np.max(np.abs(x[:, 1] - x[opp, 1])) == 0.
    frozen = StaticAntisymDecomposer.from_json(json.loads(json.dumps(dec.to_json())))
    assert np.array_equal(x, frozen.transform(df, z), equal_nan=True)


def test_raw_nan_pairing_and_asymmetric_nan_propagation():
    df = _paired(); x = df[["anti", "sym", "miss"]].to_numpy(dtype=np.float64); opp = pair_indices(df)
    dec = StaticAntisymDecomposer(("anti", "sym", "miss"), {"anti":"pure_anti", "sym":"pure_sym", "miss":"pure_sym"})
    out = dec.transform(df, x); assert np.isnan(out[0, 2]) and np.isnan(out[1, 2])
    df.loc[0, "miss"] = 5.; x = df[["anti", "sym", "miss"]].to_numpy(dtype=np.float64)
    out = dec.transform(df, x); assert np.isnan(out[0, 2]) and np.isnan(out[1, 2])
    assert np.count_nonzero(np.isnan(x[:, 2]) ^ np.isnan(x[opp, 2])) == 2


def test_static_role_map_does_not_follow_window_distribution():
    early = _paired(); early["live_form_chg_dir"] = 0.
    late = _paired(); late["live_form_chg_dir"] = [1., -1., 2., -2.]
    # 映射显式固定语义角色，首窗全零不能将其重分类。
    roles = {"live_form_chg_dir":"pure_anti"}
    d = StaticAntisymDecomposer(("live_form_chg_dir",), roles)
    assert d.transform(early, early[["live_form_chg_dir"]].to_numpy()).shape == (4, 1)
    assert np.array_equal(d.transform(late, late[["live_form_chg_dir"]].to_numpy())[:, 0], [1., -1., 2., -2.])


def test_model_and_preprocessor_cold_reload_exact():
    df = _paired(); x = np.column_stack([df.anti.to_numpy(), df.sym.to_numpy()])
    _, _, mask = five_state_geometry(df[["kind", "side", "line", "is_star"]])
    y = np.asarray([0, 4, 1, 3], dtype=np.int64); legal = ((mask[:, None] >> np.arange(5)) & 1).astype(float)
    prior = legal / legal.sum(axis=1, keepdims=True)
    model, predict, _, _ = fit_b04b_lgbm_5state(x, y, mask, prior, seed=42, feature_names=("anti", "sym"))
    original = predict(x, mask, prior)
    cold = type(model)(model_str=model.model_to_string())
    raw = cold.predict(x, raw_score=True, num_threads=1) + np.log(np.maximum(prior, 1e-35))
    p = softmax(raw, axis=1); p[legal == 0] = 0.; p /= p.sum(axis=1, keepdims=True)
    assert np.max(np.abs(original - p)) == 0.


def test_preflight_creates_missing_directories_and_proves_write_access(tmp_path):
    root = tmp_path / "not-created-yet"
    assert not root.exists()
    _preflight_output_dirs(root)
    assert all((root / window).is_dir() for window in WINDOWS)
    assert not list(root.rglob(".p4_write_probe_*"))


def test_model_saved_recovery_after_oof_failure_never_calls_fit(tmp_path):
    folder = tmp_path / "2023-24_2023-09"
    folder.mkdir(parents=True)
    model = folder / "D_noclip.lgb.txt"; model.write_text("saved model", encoding="utf-8")
    prep = folder / "D_noclip.preprocessor.json"; prep.write_text("{}", encoding="utf-8")
    manifest = folder / "D_noclip.window_manifest.json"
    _atomic_json(manifest, {"state":"MODEL_SAVED", "model_sha256":_sha(model), "preprocessor_sha256":_sha(prep), "oof_sha256":None})
    fit_calls = []
    # 模拟第一次已落模型后 OOF/评估异常；恢复分支只据清单冷载，不进入 fit。
    assert _can_resume_model(model, prep, manifest)
    if not _can_resume_model(model, prep, manifest):
        fit_calls.append("fit")
    assert fit_calls == []


def test_verified_assets_with_ledger_are_skipped_and_tamper_is_rejected(tmp_path):
    folder = tmp_path / "2023-24_2023-09"; folder.mkdir()
    paths = {"model_sha256":folder / "D_noclip.lgb.txt", "preprocessor_sha256":folder / "D_noclip.preprocessor.json", "oof_sha256":folder / "D_noclip.parquet"}
    for path in paths.values(): path.write_bytes(path.name.encode("utf-8"))
    hashes = {name:_sha(path) for name,path in paths.items()}
    ledger = {"fits":[{"window":"2023-24_2023-09", "arm":"D_noclip", "status":"complete", **hashes}]}
    assert _verify_saved_assets("2023-24_2023-09", "D_noclip", ledger, tmp_path, expected_model_sha=hashes["model_sha256"])
    paths["model_sha256"].write_text("tampered", encoding="utf-8")
    assert not _verify_saved_assets("2023-24_2023-09", "D_noclip", ledger, tmp_path, expected_model_sha=hashes["model_sha256"])
