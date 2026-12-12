"""model 子系统统一路径解析（单一路径真源）。"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_ROOT = PROJECT_ROOT / "model"
ARTIFACTS_DIR = MODEL_ROOT / "artifacts"
DATASETS_DIR = ARTIFACTS_DIR / "datasets"
WEIGHTS_DIR = ARTIFACTS_DIR / "weights"
PREDICTIONS_DIR = ARTIFACTS_DIR / "predictions"
CACHE_DIR = ARTIFACTS_DIR / "cache"


def dataset_path(filename: str) -> Path:
    return DATASETS_DIR / filename


def weight_path(filename: str) -> Path:
    return WEIGHTS_DIR / filename


def cache_path(*parts: str) -> Path:
    return CACHE_DIR.joinpath(*parts)
