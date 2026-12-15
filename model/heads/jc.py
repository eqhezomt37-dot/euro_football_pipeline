"""纯 JC（竞彩五大 2 串 1）7 档净胜球概率打分头。

零 LightGBM / CatBoost 依赖，完全独立于 WW 模型包，用于彻底消除跨线连坐。
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from model.heads.goal_margin import apply_standardizer, predict_structured_linear


def score_jc_probs(
    prior7: np.ndarray,
    X_raw: np.ndarray,
    jc_bundle: Mapping[str, Any],
) -> np.ndarray:
    """使用冻结 JC 多 L2 结构化线性模型包计算 7 档概率。"""
    thetas = jc_bundle.get("thetas")
    if not isinstance(thetas, Mapping) or not thetas:
        raise ValueError("JC 冻结包缺少有效 thetas 参数")
    logp = np.log(np.clip(prior7, 1e-12, 1.0))
    X_std = apply_standardizer(X_raw, jc_bundle["med"], jc_bundle["mu"], jc_bundle["sd"])
    return sum(predict_structured_linear(logp, X_std, th) for th in thetas.values()) / len(thetas)
