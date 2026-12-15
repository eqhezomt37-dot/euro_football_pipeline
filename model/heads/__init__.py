"""扩展线与主线纯模型打分头（L2 Model Heads）。

只包含无副作用、无跨线耦合的纯打分与先验函数，不读取实时时钟、不写文件、不触发布指针。
"""
from model.heads.goal_margin import (
    DIR_VEC,
    DRAW_VEC,
    SPREAD_VEC,
    WW_55_COLS,
    apply_standardizer,
    blend_log_probs,
    build_single_bundle_prior,
    extract_addon_matrix,
    predict_structured_linear,
)
from model.heads.jc import score_jc_probs
from model.heads.ww import score_ww_probs

__all__ = [
    "DIR_VEC",
    "DRAW_VEC",
    "SPREAD_VEC",
    "WW_55_COLS",
    "apply_standardizer",
    "blend_log_probs",
    "build_single_bundle_prior",
    "extract_addon_matrix",
    "predict_structured_linear",
    "score_jc_probs",
    "score_ww_probs",
]
