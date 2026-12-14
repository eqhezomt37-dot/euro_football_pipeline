"""把规范键早盘 state_adj_event_edge 注入隔离 addon 缓存，并记录输入差异。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent
SOURCE = ROOT / "research/experiments/EXP-JC-V33-BIG5/big5_jc_base_cache.parquet"
EARLY = EXP / "outputs/big5_v32_s_tier_early_cols_canonical.parquet"
OUTPUT = EXP / "outputs/addon_base_canonical.parquet"
SUMMARY = EXP / "outputs/addon_feature_input_diff.json"


def _ids(values: pd.Series) -> np.ndarray:
    raw = pd.to_numeric(values, errors="raise").to_numpy(dtype=np.int64)
    return np.where(raw < 0, raw + (1 << 32), raw).astype(np.int64)


def main() -> int:
    base = pd.read_parquet(SOURCE, engine="pyarrow")
    edges = pd.read_parquet(EARLY, columns=["match_id", "market_key", "side_tag", "state_adj_event_edge"], engine="pyarrow")
    base["match_id"] = _ids(base["match_id"])
    edges["match_id"] = _ids(edges["match_id"])
    home_ah = edges.loc[edges.market_key.eq("asian_handicap") & edges.side_tag.eq("home"), ["match_id", "state_adj_event_edge"]]
    if home_ah.match_id.duplicated().any() or base.match_id.duplicated().any():
        raise ValueError("addon 输入的 match_id 非唯一")
    canonical = base[["match_id"]].merge(home_ah, on="match_id", how="left", validate="one_to_one")
    if canonical.state_adj_event_edge.isna().any():
        raise ValueError(f"规范键早盘事件特征缺失 {int(canonical.state_adj_event_edge.isna().sum())} 场")
    old = pd.to_numeric(base.state_adj_event_edge, errors="coerce").to_numpy(dtype=np.float64)
    new = pd.to_numeric(canonical.state_adj_event_edge, errors="coerce").to_numpy(dtype=np.float64)
    base["state_adj_event_edge"] = new
    base.to_parquet(OUTPUT, index=False, compression="zstd")
    valid = np.isfinite(old) & np.isfinite(new)
    delta = np.abs(new[valid] - old[valid])
    summary = {
        "rows": int(len(base)),
        "changed_rows": int(np.count_nonzero(old != new)),
        "max_abs_diff": float(delta.max()) if len(delta) else 0.0,
        "p95_abs_diff": float(np.quantile(delta, 0.95)) if len(delta) else 0.0,
        "p99_abs_diff": float(np.quantile(delta, 0.99)) if len(delta) else 0.0,
        "old_nan_rate": float(np.isnan(old).mean()),
        "canonical_nan_rate": float(np.isnan(new).mean()),
        "output": str(OUTPUT.relative_to(ROOT)).replace("\\", "/"),
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
