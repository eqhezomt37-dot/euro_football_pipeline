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

# 现役双轨冻结底表与原生 RawOOF 路径：评估、训练辅助头、V4 预检共用。
EARLY_OOF_DIR = PROJECT_ROOT / "research/experiments/EXP-V33-CLEAN-REBASE/raw_oof_early"
EARLY_NAME = "CLEAN_EARLY_1900"
EARLY_DS = DATASETS_DIR / "big5_v32_early1900_dataset.parquet"
J1_OOF_DIR = PROJECT_ROOT / "research/experiments/EXP-V33-ODDS-SHIFT/raw_oof_j1"
J1_NAME = "J1_CLOSING_on_CLOSING"
J1_DS = DATASETS_DIR / "big5_v32_dataset.parquet"


def baseline_oof_paths(track: str, root: Path = PROJECT_ROOT) -> tuple[Path, str, Path]:
    """按相同相对路径访问不同独立工作树；不允许回退退役底表。"""
    # 统一为绝对路径，保证外部资产根下的回执相对路径稳定且可读。
    root = Path(root).expanduser().resolve()
    if track == "early":
        directory, name, dataset = EARLY_OOF_DIR, EARLY_NAME, EARLY_DS
    elif track == "live_j1":
        directory, name, dataset = J1_OOF_DIR, J1_NAME, J1_DS
    else:
        raise ValueError(f"unsupported frozen baseline track: {track}")
    return root / directory.relative_to(PROJECT_ROOT), name, root / dataset.relative_to(PROJECT_ROOT)


def dataset_path(filename: str) -> Path:
    return DATASETS_DIR / filename


def cache_path(*parts: str) -> Path:
    return CACHE_DIR.joinpath(*parts)
