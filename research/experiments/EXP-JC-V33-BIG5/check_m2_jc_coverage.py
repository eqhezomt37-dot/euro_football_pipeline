"""只读检查 EXP-JC-v32-FULL-ECO/input/jc.parquet 中 M1/M2 (含德乙) 的联赛分布与字段。"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
jc = pd.read_parquet(ROOT / "research/experiments/EXP-JC-v32-FULL-ECO/input/jc.parquet")
print("jc.parquet shape:", jc.shape)
print("columns:", list(jc.columns))
print("\n=== Domain x Season ===")
print(pd.crosstab(jc["domain"], jc["season"], margins=True))
m2 = jc[jc["domain"] == "M2"]
lcol = "league_name" if "league_name" in m2.columns else ("league" if "league" in m2.columns else [c for c in m2.columns if "league" in c][0])
print(f"\n=== M2 by {lcol} x Season ===")
print(pd.crosstab(m2[lcol], m2["season"], margins=True))

# Check key odds columns non-null rates in M2
key_cols = [c for c in jc.columns if any(k in c for k in ("ww_", "crown_", "pinnacle_", "elo", "goal_line", "cutoff_"))]
print("\n=== M2 non-null rate for key columns ===")
for c in key_cols:
    print(f"  {c:24s}: {m2[c].notna().mean()*100:5.1f}%")
