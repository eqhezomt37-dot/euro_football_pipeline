"""ENGINE-001 E4：严格无损矩阵/族节点复用与调度回归。"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from model.core.cache_store import CacheStore
from model.core.node_identity import ExecutionContext, frame_slice_identity
from model.core.resource_scheduler import resolve_global_budget
from model.core import v2_engine


def _frame(pairs_per_market: int = 48, *, start: int = 0, shuffle: bool = False) -> pd.DataFrame:
    rng = np.random.RandomState(613)
    markets = [("goal", "hcap"), ("goal", "total"), ("corner", "total"), ("card", "total")]
    rows = []
    for market_i, (mcat, kind) in enumerate(markets):
        count = 10 if mcat == "card" else pairs_per_market
        for i in range(count):
            pair = f"{start + market_i * 1000 + i}"
            a, b = rng.normal(size=2)
            outcome = int(a > 0)
            for side in (0, 1):
                sign = 1 if side == 0 else -1
                rows.append({
                    "match_id": start + market_i * 1000 + i, "pair_id": pair,
                    "side_tag": "home" if side == 0 else "away", "mcat": mcat, "kind": kind,
                    "is_half": i % 2, "is_star": int(mcat == "corner"),
                    "market_key": "ah" if kind == "hcap" else "ou" if mcat == "goal" else mcat,
                    "rel_round": 20 if mcat == "card" else i // 4 + 1, "y_win": outcome if side == 0 else 1 - outcome,
                    "y_unb": outcome if side == 0 else 1 - outcome, "y_push": 0,
                    "unit": 1.0 if (outcome == (side == 0)) else -1.0,
                    "f1": 0.0 if mcat == "card" else sign * a,
                    "f2": sign * b,
                })
    frame = pd.DataFrame(rows)
    if shuffle:
        frame = frame.sample(frac=1, random_state=87).reset_index(drop=True)
    return frame


def _spec(families=None, *, decay=.992, seeds=(42, 2024)):
    return SimpleNamespace(
        name="e4_synthetic", feature_set="E4", components=(), seeds=seeds,
        family_weights=families or {"lin_reg": .2, "cls_bt": .2, "krr_nys": .15,
                                  "lgb_reg": .15, "xgb_reg": .15, "lgb_cls": .15},
        decay=decay, views=("L6d", "L6c", "L3c", "L7d", "Lfh", "L1c"),
        si_pow=.5, use_tanh=True, zpen_gamma=.3,
    )


def _patch_features(monkeypatch):
    monkeypatch.setattr(v2_engine, "get_feature_set", lambda _name: (["f1", "f2"], {
        "goal": ["f1", "f2"], "corner": ["f1", "f2"], "card": ["f1", "f2"],
    }))


def test_v24_two_seed_exact_outputs_and_deterministic_reuse(monkeypatch, tmp_path):
    _patch_features(monkeypatch)
    # 缩小树轮数和合成样本；该测试比较复用前后逐位结果，不评估模型质量。
    lgb_train, xgb_train = v2_engine.lgb.train, v2_engine.xgb.train

    def fast_lgb(*args, **kwargs):
        return lgb_train(*args, **{**kwargs, "num_boost_round": 3})

    def fast_xgb(*args, **kwargs):
        return xgb_train(*args, **{**kwargs, "num_boost_round": 3})

    monkeypatch.setattr(v2_engine.lgb, "train", fast_lgb)
    monkeypatch.setattr(v2_engine.xgb, "train", fast_xgb)
    train, valid = _frame(32), _frame(4, start=10000, shuffle=True)
    # 覆盖缺边合法语义，并确认超过 2 行的非法重复 pair_id 会被 fail-closed 拦截。
    valid_missing_side = valid.iloc[:-1].reset_index(drop=True)
    valid_dup = pd.concat([valid_missing_side, valid.iloc[[0]]], ignore_index=True)
    spec = _spec()
    spec = SimpleNamespace(**{**vars(spec), "views": ("L6d", "L7d")})
    disk = CacheStore(tmp_path / "cache")
    fitted = v2_engine.fit_v2_spec_bundle(train, spec, disk_cache=disk, resource_mode="eco", n_jobs=1,
                                          group_workers=1, return_cal_artifacts=True)
    with pytest.raises(ValueError, match="最多允许 2 行"):
        v2_engine.predict_v2_spec_bundle_with_raw(fitted, valid_dup)
    valid = valid_missing_side
    score, raw = v2_engine.predict_v2_spec_bundle_with_raw(fitted, valid)
    captured = []
    original_fit = v2_engine.fit_v2_bundle

    def capture_legacy(*args, **kwargs):
        result = original_fit(*args, **kwargs)
        if kwargs.get("fit_ref_scales"):
            captured.append(result)
        return result

    monkeypatch.setattr(v2_engine, "fit_v2_bundle", capture_legacy)
    legacy = v2_engine.legacy_fit_and_score_spec(train, valid, spec, resource_mode="eco")
    monkeypatch.setattr(v2_engine, "fit_v2_bundle", original_fit)
    np.testing.assert_array_equal(score, legacy)
    assert len(captured) == len(raw)
    for expected_duals, old_bundle in zip(raw, captured):
        _, old_duals = v2_engine._predict_view_family_duals(old_bundle, valid)
        for key in expected_duals:
            np.testing.assert_array_equal(expected_duals[key], old_duals[key])
    assert all(set(duals) == {(view, fam) for view in spec.views for fam in spec.family_weights} for duals in raw)
    assert fitted["_exec_stats"]["nodes_fitted"] < fitted["_exec_stats"]["nodes_total"]
    # lin_reg 与 cls_bt 的 seed 不参与数学输入；随机族仍保留 seed 独立节点。
    first, second = [item["bundle"] for item in fitted["components"]]
    assert first["view_models"]["L6d"]["goal_hcap"]["ridge_lo"] is second["view_models"]["L6d"]["goal_hcap"]["ridge_lo"]
    assert first["view_models"]["L6d"]["goal_hcap"]["ridge_lo"] is first["view_models"]["L7d"]["goal_hcap"]["ridge_lo"]
    assert first["view_models"]["L6d"]["goal_hcap"]["lgb_reg"] is not second["view_models"]["L6d"]["goal_hcap"]["lgb_reg"]
    first_group = first["view_models"]["L6d"]["goal_hcap"]
    second_group = second["view_models"]["L6d"]["goal_hcap"]
    assert first_group["nys"] is not second_group["nys"]
    for family in ("xgb_reg", "lgb_cls"):
        assert first_group[family] is not second_group[family]
    assert first_group["logreg_bt"] is second_group["logreg_bt"]
    assert "_cal_artifacts" in fitted and len(fitted["_cal_artifacts"]) == 2


def test_v23_distinct_decay_weights_never_share_fit_nodes(monkeypatch):
    _patch_features(monkeypatch)
    monkeypatch.setattr(v2_engine, "get_component_recipe", lambda name: {
        "family_weights": {"lin_reg": 0.5, "cls_bin": 0.5},
        "decay": .988 if name == "slow" else .995,
    })
    spec = SimpleNamespace(name="e4_v23", feature_set="E4", components=(("slow", .6), ("fast", .4)),
                           seeds=(42, 2024), views=("L6d", "L7d"), si_pow=.5, use_tanh=True, zpen_gamma=.3,
                           family_weights={}, decay=.99)
    fitted = v2_engine.fit_v2_spec_bundle(_frame(32), spec, fit_ref_scales=False, resource_mode="eco",
                                          n_jobs=1, group_workers=1)
    assert fitted["_exec_stats"]["nodes_fitted"] > 0
    assert fitted["_exec_stats"]["cache_hits"] < fitted["_exec_stats"]["nodes_total"]
    assert fitted["components"][0]["bundle"]["decay"] == .988
    assert fitted["components"][1]["bundle"]["decay"] == .995
    slow = fitted["components"][0]["bundle"]["view_models"]["L6d"]["goal_hcap"]
    fast = fitted["components"][1]["bundle"]["view_models"]["L6d"]["goal_hcap"]
    assert slow["scaler"] is fast["scaler"]
    assert slow["ridge_lo"] is not fast["ridge_lo"]
    valid = _frame(8, start=20000)
    np.testing.assert_array_equal(v2_engine.predict_v2_spec_bundle(fitted, valid),
                                  v2_engine.legacy_fit_and_score_spec(_frame(32), valid, spec, fit_ref_scales=False, resource_mode="eco"))


def test_context_and_disk_cache_keep_sklearn_tree_backend_and_validate_identity(monkeypatch, tmp_path):
    _patch_features(monkeypatch)
    train = _frame(12)
    cols = ["f1", "f2"]
    identity = frame_slice_identity(train, [*cols, "pair_id", "mcat", "kind", "is_half", "is_star", "y_win", "y_unb", "y_push", "unit", "rel_round"], role="main_train")
    ctx = ExecutionContext("main_train", identity)
    no_ctx = v2_engine.fit_v2_bundle(train, cols, views=("L3c",), family_weights={"lgb_reg": 1.0},
                                     fit_ref_scales=False, resource_mode="eco", n_jobs=1)
    with_ctx = v2_engine.fit_v2_bundle(train, cols, views=("L3c",), family_weights={"lgb_reg": 1.0},
                                       fit_ref_scales=False, resource_mode="eco", n_jobs=1, ctx_cache=ctx)
    disk_bundle = v2_engine.fit_v2_bundle(train, cols, views=("L3c",), family_weights={"lgb_reg": 1.0},
                                         fit_ref_scales=False, resource_mode="eco", n_jobs=1,
                                         disk_cache=CacheStore(tmp_path / "disk"))
    assert type(no_ctx["view_models"]["L3c"]["goal"]["lgb_reg"]) is type(with_ctx["view_models"]["L3c"]["goal"]["lgb_reg"])
    assert type(with_ctx["view_models"]["L3c"]["goal"]["lgb_reg"]).__name__ == "LGBMRegressor"
    assert type(disk_bundle["view_models"]["L3c"]["goal"]["lgb_reg"]).__name__ == "LGBMRegressor"
    valid = _frame(6, start=30000, shuffle=True)
    expected = v2_engine.predict_v2_bundle(no_ctx, valid)
    pred_cols = ["f1", "f2", "match_id", "pair_id", "side_tag", "mcat", "kind", "is_half", "is_star", "market_key"]
    va_ctx = ExecutionContext("valid", frame_slice_identity(valid, pred_cols, role="valid"))
    np.testing.assert_array_equal(expected, v2_engine.predict_v2_bundle(with_ctx, valid, ctx_cache=va_ctx))
    np.testing.assert_array_equal(expected, v2_engine.predict_v2_bundle(disk_bundle, valid))
    with pytest.raises(ValueError):
        v2_engine.fit_v2_bundle(train.iloc[::-1], cols, views=("L3c",), family_weights={"lin_reg": 1.0},
                                fit_ref_scales=False, ctx_cache=ctx)


def test_calibration_predicts_once_and_matches_two_pass_scale(monkeypatch):
    _patch_features(monkeypatch)
    train = _frame(28)
    calls = 0
    original = v2_engine._predict_view_family_duals

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(v2_engine, "_predict_view_family_duals", counted)
    bundle = v2_engine.fit_v2_bundle(train, ["f1", "f2"], views=("L3c",), family_weights={"lin_reg": 1.0},
                                     fit_ref_scales=True, resource_mode="eco", n_jobs=1)
    assert calls == 1
    assert bundle["ref_scales"]["scale_basis"] == "raw_dual_oos"


def test_shared_prediction_and_global_tree_scheduling_are_exact(monkeypatch):
    _patch_features(monkeypatch)
    train, valid = _frame(18), _frame(9, start=40000, shuffle=True)
    budget_serial = resolve_global_budget("balanced", cpu_budget=4, ram_budget_gb=4, outer_workers=1, inner_threads=1)
    budget_parallel = resolve_global_budget("balanced", cpu_budget=4, ram_budget_gb=4, outer_workers=4, inner_threads=1)
    args = dict(feature_cols=["f1", "f2"], views=("L3c",), family_weights={"lgb_reg": .5, "xgb_reg": .5},
                fit_ref_scales=False, tree_backend="sklearn")
    serial = v2_engine.fit_v2_bundle(train, **args, budget=budget_serial)
    parallel = v2_engine.fit_v2_bundle(train, **args, budget=budget_parallel)
    np.testing.assert_array_equal(v2_engine.predict_v2_bundle(serial, valid), v2_engine.predict_v2_bundle(parallel, valid))


def test_spec_bundle_deduplicates_identical_view_family_nodes(monkeypatch):
    """重叠视图共享同一拟合节点键时，实际拟合节点数必须严格等于唯一节点数且小于总节点数。"""
    _patch_features(monkeypatch)
    train = _frame(24)
    spec = _spec({"lin_reg": .5, "cls_bt": .5})
    spec = SimpleNamespace(**{**vars(spec), "views": ("L6d", "L6c", "L7d")})
    result = v2_engine.fit_v2_spec_bundle(train, spec, fit_ref_scales=False, resource_mode="eco", n_jobs=1,
                                          group_workers=1)
    stats = result["_exec_stats"]
    assert stats["nodes_unique"] < stats["nodes_total"]
    assert stats["nodes_fitted"] == stats["nodes_unique"]


def test_resource_mode_alias_and_invalid_values():
    assert v2_engine.resolve_resource_profile("low")["mode"] == "eco"
    with pytest.raises(ValueError):
        v2_engine.resolve_resource_profile("turbo")
