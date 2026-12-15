"""纯 WW（外盘早盘胜/双平）7 档净胜球概率打分头。

封装现役合法的线性 + LightGBM + CatBoost 三路对数融合，完全独立于 JC 模型包。
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from scipy.special import softmax

from model.heads.goal_margin import apply_standardizer, blend_log_probs, predict_structured_linear


def score_ww_probs(
    prior7: np.ndarray,
    X_raw: np.ndarray,
    ww_bundle: Mapping[str, Any],
) -> np.ndarray:
    """使用冻结 WW 融合包（结构化线性 + LightGBM + CatBoost）计算 7 档概率。"""
    import lightgbm as lgb
    from catboost import Pool

    logp = np.log(np.clip(prior7, 1e-12, 1.0))
    X_std = apply_standardizer(X_raw, ww_bundle["med"], ww_bundle["mu"], ww_bundle["sd"])
    p_lin = predict_structured_linear(logp, X_std, ww_bundle["theta_l2_120"])
    lgb_bst = lgb.Booster(model_str=ww_bundle["lgb_model_str"])
    p_lgb = softmax(logp + lgb_bst.predict(X_raw, raw_score=True), axis=1)
    p_cat = ww_bundle["cat_model"].predict_proba(Pool(X_raw, baseline=logp))
    return blend_log_probs([p_lin, p_lgb, p_cat])
