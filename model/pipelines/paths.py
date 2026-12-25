"""model 子系统统一路径解析（单一路径真源）。"""
from __future__ import annotations

from pathlib import Path

# 兼容既有训练、基准和历史脚本的冻结路径导出。
from infrastructure.assets import (
    EARLY_DS as EARLY_DS,
    EARLY_NAME as EARLY_NAME,
    EARLY_OOF_DIR as EARLY_OOF_DIR,
    J1_DS as J1_DS,
    J1_NAME as J1_NAME,
    J1_OOF_DIR as J1_OOF_DIR,
    baseline_oof_paths as baseline_oof_paths,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_ROOT = PROJECT_ROOT / "model"
ARTIFACTS_DIR = MODEL_ROOT / "artifacts"
DATASETS_DIR = ARTIFACTS_DIR / "datasets"
WEIGHTS_DIR = ARTIFACTS_DIR / "weights"
PREDICTIONS_DIR = ARTIFACTS_DIR / "predictions"
CACHE_DIR = ARTIFACTS_DIR / "cache"

def dataset_path(filename: str) -> Path:
    return DATASETS_DIR / filename


def cache_path(*parts: str) -> Path:
    return CACHE_DIR.joinpath(*parts)
