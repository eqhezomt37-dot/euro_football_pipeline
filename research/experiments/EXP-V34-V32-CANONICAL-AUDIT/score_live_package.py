"""用冻结现役 live_j1 模型只读对照原底表与规范球队键底表评分。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

from model.core.serving import V2ResidentPredictor


OUT = Path(__file__).resolve().parent / "outputs"
SOURCE = ROOT / "model/artifacts/datasets/big5_v32_dataset.parquet"
CANONICAL = OUT / "big5_v32_dataset_canonical.parquet"
ACTIVE = ROOT / "model/registry/deployments/active.json"
DIFF_PATH = OUT / "live_j1_score_diff.parquet"
SUMMARY_PATH = OUT / "live_j1_score_summary.json"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    started = time.perf_counter()
    active = json.loads(ACTIVE.read_text(encoding="utf-8-sig"))
    package = ROOT / active["packages"]["prod_live"]["package_path"]
    expected_sha = active["packages"]["prod_live"]["package_sha256"]
    actual_sha = _sha(package)
    if actual_sha != expected_sha:
        raise RuntimeError("现役 prod_live 冻结包哈希与 active.json 不一致")
    print("[0/4] 加载现役冻结 live_j1 包与两份底表", flush=True)
    source = pd.read_parquet(SOURCE, engine="pyarrow")
    canonical = pd.read_parquet(CANONICAL, engine="pyarrow")
    if len(source) != len(canonical) or not source["match_id"].equals(canonical["match_id"]):
        raise RuntimeError("基准与规范键底表行序不一致")
    mask = source["season"].astype(str).isin(("2025-26", "2026-27")).to_numpy()
    before, after = source.loc[mask].reset_index(drop=True), canonical.loc[mask].reset_index(drop=True)
    if not before[["match_id", "market_key", "side_tag", "line"]].equals(after[["match_id", "market_key", "side_tag", "line"]]):
        raise RuntimeError("临场评分对照主键不一致")
    predictor = V2ResidentPredictor(package)
    print(f"[1/4] 评分样本={len(before):,} 场次={before.match_id.nunique():,} 包哈希已验", flush=True)
    scores_old, old_stats = predictor.predict_batch(before, check_cutoff=False)
    scores_new, new_stats = predictor.predict_batch(after, check_cutoff=False)
    scores_old = np.asarray(scores_old, dtype=np.float64)
    scores_new = np.asarray(scores_new, dtype=np.float64)
    if scores_old.shape != scores_new.shape or len(scores_old) != len(before):
        raise RuntimeError("冻结包推理结果维度异常")
    diff = scores_new - scores_old
    finite = np.isfinite(scores_old) & np.isfinite(scores_new)
    cross_up = finite & (scores_old < 1.80) & (scores_new >= 1.80)
    cross_down = finite & (scores_old >= 1.80) & (scores_new < 1.80)
    details = before[["match_id", "league", "season", "market_key", "side_tag", "line"]].copy()
    details["score_old"] = scores_old
    details["score_new"] = scores_new
    details["score_diff"] = diff
    details = details.loc[finite & (diff != 0)].copy()
    details["cross_1_80"] = False
    details.loc[details.index.intersection(before.index[cross_up]), "cross_1_80"] = True
    details.loc[details.index.intersection(before.index[cross_down]), "cross_1_80"] = True
    details.to_parquet(DIFF_PATH, index=False, compression="zstd")
    by_season = {}
    for season in ("2025-26", "2026-27"):
        season_mask = before["season"].astype(str).eq(season).to_numpy()
        valid = season_mask & finite
        absolute = np.abs(diff[valid])
        by_season[season] = {
            "rows": int(season_mask.sum()),
            "matches": int(before.loc[season_mask, "match_id"].nunique()),
            "max_abs_score_diff": float(absolute.max()) if len(absolute) else 0.0,
            "mean_abs_score_diff": float(absolute.mean()) if len(absolute) else 0.0,
            "mean_signed_score_diff": float(diff[valid].mean()) if valid.any() else 0.0,
            "cross_up_1_80": int((cross_up & season_mask).sum()),
            "cross_down_1_80": int((cross_down & season_mask).sum()),
        }
    summary = {
        "run_id": active["packages"]["prod_live"]["run_id"],
        "package_path": str(package.relative_to(ROOT)).replace("\\", "/"),
        "package_sha256": actual_sha,
        "dataset_rows": int(len(before)), "dataset_matches": int(before.match_id.nunique()),
        "by_season": by_season,
        "max_abs_score_diff": float(np.abs(diff[finite]).max()) if finite.any() else 0.0,
        "mean_abs_score_diff": float(np.abs(diff[finite]).mean()) if finite.any() else 0.0,
        "cross_up_1_80": int(cross_up.sum()), "cross_down_1_80": int(cross_down.sum()),
        "n_nonzero_score_diff": int(np.count_nonzero(finite & (diff != 0))),
        "inference_seconds": {"old": old_stats["elapsed_ms"] / 1000, "canonical": new_stats["elapsed_ms"] / 1000},
        "outputs": str(DIFF_PATH.relative_to(ROOT)).replace("\\", "/"),
        "elapsed_sec": round(time.perf_counter() - started, 2),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[2/4] 最大评分差={summary['max_abs_score_diff']:.8g} 均值绝对差={summary['mean_abs_score_diff']:.8g}", flush=True)
    print(f"[3/4] 1.80 翻单上穿={summary['cross_up_1_80']} 下穿={summary['cross_down_1_80']}", flush=True)
    print(f"[4/4] 写入隔离结果，耗时={summary['elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
