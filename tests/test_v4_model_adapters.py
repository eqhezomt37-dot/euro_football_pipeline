"""V4 原生模型适配与确定性 artifact 边界测试。"""
import hashlib

import numpy as np
import pytest

from prediction.model_adapters import (LightGBMAdapter, LogisticAdapter, RidgeAdapter,
                               load_deterministic_artifact, save_deterministic_artifact)


def _data():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(96, 5)).astype(np.float64)
    y = (x[:, 0] - 0.4 * x[:, 1] > 0).astype(np.int64)
    w = np.ones(96, dtype=np.float64)
    return x, y, w


@pytest.mark.parametrize("adapter", [LogisticAdapter(), LightGBMAdapter()])
def test_same_seed_has_identical_scores_and_artifact_bytes(adapter, tmp_path):
    x, y, w = _data()
    first, second = adapter.fit(x, y, w, seed=37), adapter.fit(x, y, w, seed=37)
    score_a, score_b = first(x), second(x)
    assert np.max(np.abs(score_a - score_b)) == 0.0
    a_path, b_path = tmp_path / "a.json", tmp_path / "b.json"
    a_meta = save_deterministic_artifact(first, a_path)
    b_meta = save_deterministic_artifact(second, b_path)
    sha_a = hashlib.sha256(a_path.read_bytes()).hexdigest()
    sha_b = hashlib.sha256(b_path.read_bytes()).hexdigest()
    assert sha_a == sha_b == a_meta["artifact_sha256"] == b_meta["artifact_sha256"]
    loaded = load_deterministic_artifact(a_path)
    assert np.max(np.abs(first(x) - loaded(x))) == 0.0


@pytest.mark.parametrize("adapter", [LogisticAdapter(), LightGBMAdapter()])
def test_different_seed_changes_artifact_and_tampering_is_rejected(adapter, tmp_path):
    x, y, w = _data()
    first = adapter.fit(x, y, w, seed=37)
    second = adapter.fit(x, y, w, seed=38)
    a_path, b_path = tmp_path / "a.json", tmp_path / "b.json"
    save_deterministic_artifact(first, a_path)
    save_deterministic_artifact(second, b_path)
    assert hashlib.sha256(a_path.read_bytes()).digest() != hashlib.sha256(b_path.read_bytes()).digest()
    changed = bytearray(a_path.read_bytes())
    changed[len(changed) // 2] ^= 1
    a_path.write_bytes(changed)
    with pytest.raises((ValueError, UnicodeDecodeError)):
        load_deterministic_artifact(a_path)


def test_ridge_round_trip_and_family_registration(tmp_path):
    x, y, w = _data()
    adapter = RidgeAdapter()
    model = adapter.fit(x, y.astype(np.float64), w, seed=37)
    path = tmp_path / "ridge.json"
    assert adapter.family().name == "ridge"
    save_deterministic_artifact(model, path)
    assert np.max(np.abs(model(x) - load_deterministic_artifact(path)(x))) == 0.0


def test_logistic_adapter_rejects_all_nan_feature_column():
    """核心输入护栏：LogisticAdapter 拒收训练整列全 NaN，禁止从验证集借值补齐。"""
    with pytest.raises(ValueError):
        LogisticAdapter().fit([[1.0, np.nan], [3.0, np.nan]], [0, 1], [1.0, 1.0], seed=37)

