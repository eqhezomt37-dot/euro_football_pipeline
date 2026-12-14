"""在隔离目录重建早盘事件特征，供扩展线 OOF 对照使用。"""
from __future__ import annotations

import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

from pathlib import Path
import sys
import time

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
INPUT = ROOT / "model/artifacts/datasets/big5_v32_early1900_dataset.parquet"
OUTPUT = Path(__file__).resolve().parent / "outputs/big5_v32_s_tier_early_cols_canonical.parquet"
DB = ROOT / "data/europe_football.sqlite3"
COLS = [
    "match_id", "league", "kickoff_utc", "mcat", "kind", "market_key", "side_tag",
    "is_half", "line", "eff_line", "imp_1x2_h_prob", "imp_1x2_d_prob", "imp_1x2_gap",
]


def main() -> int:
    started = time.perf_counter()
    print("[0/2] 读取原早盘行底表（只读），输出仅写隔离目录", flush=True)
    source = pd.read_parquet(INPUT, columns=COLS, engine="pyarrow")
    from model.features.v32_new_features import build_s_tier_features
    features = build_s_tier_features(source, None, db_path=DB, event_edge_only=True, _use_edge_cache=False)
    if len(features) != len(source):
        raise RuntimeError(f"事件特征输出行数不匹配：{len(features)} != {len(source)}")
    features.to_parquet(OUTPUT, index=False, compression="zstd")
    print(f"[1/2] 规范键事件列完成：{len(features):,} 行，用时 {time.perf_counter()-started:.1f}s", flush=True)
    print(f"[2/2] 写入 {OUTPUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
