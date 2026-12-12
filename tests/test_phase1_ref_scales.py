"""阶段 1 固定 OOS 标尺的轻量合成回归测试。"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.core.v2_engine import (
    _predict_view_family_duals,
    fit_and_score_v2,
    fit_v2_bundle,
    predict_v2_bundle,
)


def _matches(rounds: int, start: int = 0) -> pd.DataFrame:
    """构造成对、含全场/半场样本的微型盘口数据，目标分数幅度约为 0.1。"""
    rows: list[dict] = []
    for rel_round in range(start, start + rounds):
        for half in (0, 1):
            match_id = rel_round * 10 + half
            x = float(np.sin(rel_round * 0.71 + half * 0.37))
            for side, sign in (("home", 1.0), ("away", -1.0)):
                signed_x = sign * x
                rows.append({
                    "match_id": match_id,
                    "pair_id": f"{match_id}_{half}",
                    "rel_round": rel_round,
                    "mcat": "goal",
                    "kind": "total",
                    "is_half": half,
                    "is_star": 0,
                    "side_tag": side,
                    "market_key": "goal_line",
                    "y_win": int(signed_x > 0),
                    "y_unb": int(signed_x > 0),
                    "y_push": 0,
                    "unit": 0.1 * np.sign(signed_x),
                    "f1": signed_x,
                })
    return pd.DataFrame(rows)


def _fit(train: pd.DataFrame, families: dict[str, float], fit_ref_scales: bool = True) -> dict:
    """所有测试固定使用单一轻量视角和确定性单线程训练。"""
    return fit_v2_bundle(
        train,
        ["f1"],
        views=("L3c",),
        family_weights=families,
        zpen_gamma=0.3,
        n_jobs=1,
        group_workers=1,
        fit_ref_scales=fit_ref_scales,
    )


def test_reference_family_scale_uses_raw_dual_units() -> None:
    """留出族尺度应等于未归一化原始对偶输出的标准差。"""
    train = _matches(40)
    # 人为在留出尾部放入单样本分组，确认分组标尺会安全回退全局值。
    train.loc[train.index[-1], "kind"] = "hcap"
    bundle = _fit(train, {"lin_reg": 1.0})
    ref = bundle["ref_scales"]
    rounds = np.sort(train["rel_round"].unique())
    cut = rounds[max(0, int(len(rounds) * 0.8) - 1)]
    head = train[train["rel_round"] <= cut]
    tail = train[train["rel_round"] > cut]
    calibrator = fit_v2_bundle(
        head,
        ["f1"],
        views=("L3c",),
        family_weights={"lin_reg": 1.0},
        ref_round=float(head["rel_round"].max()) + 1,
        zpen_gamma=0.0,
        n_jobs=1,
        group_workers=1,
        include_fallback=True,
        fit_ref_scales=False,
    )
    _, raw_duals = _predict_view_family_duals(calibrator, tail)
    raw_sd = float(np.std(raw_duals[("L3c", "lin_reg")]))

    assert ref["scale_basis"] == "raw_dual_oos"
    assert np.isclose(ref["view_family_sd"]["L3c|lin_reg"], raw_sd, rtol=0.0, atol=1e-12)
    assert 0.0 < raw_sd < 1.0
    assert ref["zpen_grp_sd"][("goal", "hcap", 1)] == ref["zpen_sd"]


def test_family_output_and_reference_scale_rescale_invariantly() -> None:
    """同族原始输出和固定标准差同比例缩放后，融合结果保持不变。"""
    train = _matches(40)
    va = _matches(4, start=50)
    bundle = _fit(train, {"lin_reg": 0.5, "cls_bin": 0.5})
    scaled = copy.deepcopy(bundle)
    for models_by_view in (scaled["view_models"], scaled["fallback_models"]):
        for models in models_by_view.values():
            for group_bundle in models.values():
                classifier = group_bundle.get("logreg")
                if classifier is not None:
                    classifier.coef_ *= 10.0
                    classifier.intercept_ *= 10.0
    scaled["ref_scales"]["view_family_sd"]["L3c|cls_bin"] *= 10.0

    expected = predict_v2_bundle(bundle, va)
    actual = predict_v2_bundle(scaled, va)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)


def test_fixed_scales_make_predictions_independent_of_batch_size() -> None:
    """同一场比赛单独预测或与其他比赛同批预测时，固定标尺输出一致。"""
    train = _matches(40)
    va = _matches(5, start=50)
    bundle = _fit(train, {"lin_reg": 1.0})
    one_match = va[va["match_id"] == va["match_id"].iloc[0]]

    single = predict_v2_bundle(bundle, one_match)
    batch = predict_v2_bundle(bundle, va)[:len(one_match)]
    np.testing.assert_allclose(single, batch, rtol=0.0, atol=1e-12)


def test_research_and_deployment_scoring_share_fixed_scale_path() -> None:
    """回测入口与独立训练后部署预测一致，且可关闭标尺复现旧路径。"""
    train = _matches(40)
    va = _matches(4, start=50)
    families = {"lin_reg": 1.0}
    research_scores = fit_and_score_v2(
        train,
        va,
        ["f1"],
        views=("L3c",),
        family_weights=families,
        zpen_gamma=0.3,
        n_jobs=1,
        group_workers=1,
        fit_ref_scales=True,
    )
    deployed_bundle = _fit(train, families, fit_ref_scales=True)
    deployed_scores = predict_v2_bundle(deployed_bundle, va)
    np.testing.assert_allclose(research_scores, deployed_scores, rtol=0.0, atol=1e-12)

    legacy_scores = fit_and_score_v2(
        train,
        va,
        ["f1"],
        views=("L3c",),
        family_weights=families,
        zpen_gamma=0.3,
        n_jobs=1,
        group_workers=1,
        fit_ref_scales=False,
    )
    assert len(legacy_scores) == len(va) and np.isfinite(legacy_scores).all()
