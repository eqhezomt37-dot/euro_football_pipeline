"""只读对比 M2 (full20_dataset.parquet) 与 M1 (big5_jc_base_cache.parquet, 59特征) 的特征完整度与覆盖率。"""
from pathlib import Path
import pandas as pd
import sys

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
sys.path.insert(0, str(EXP_DIR))
import run_jc_v33_big5 as base

m1_cols = base.BASE_EARLY_COLS + base.GL_EXTRA_COLS + base.AB_WW_COLS + base.ST_COLS
f20_path = ROOT / "research/experiments/EXP-V33-M2-FULL20/full20_dataset.parquet"
f20 = pd.read_parquet(f20_path)
# 取每场一条 (asian_handicap + home) 对应赛前场次特征
f20_ah = f20[(f20["market_key"] == "asian_handicap") & (f20["side_tag"] == "home")].drop_duplicates("match_id")

print(f"M1 现役特征数: {len(m1_cols)}")
print(f"M2 full20 场次数 (不含德乙): {len(f20_ah)}, 总列数: {len(f20.columns)}")
print("M2 full20 联赛分布:", f20_ah["league"].value_counts().to_dict())

in_f20 = [c for c in m1_cols if c in f20_ah.columns]
miss_f20 = [c for c in m1_cols if c not in f20_ah.columns]
print(f"\nM1 的 59 特征在 M2 full20 中存在 {len(in_f20)} 个, 缺失 {len(miss_f20)} 个:")
print("  缺失列:", miss_f20)

print("\n=== M2 full20 中关键特征非空率 ===")
for c in in_f20:
    rate = f20_ah[c].notna().mean() * 100
    if rate < 99.0:
        print(f"  {c:26s}: {rate:5.1f}%")
print("  (其余共有特征非空率 >= 99%)")

# 看看 full20 里有哪些 M1 59特征之外的赛前/xG/走势/赔率列
extra = [c for c in f20_ah.columns if c not in m1_cols and not c.startswith(("shift_", "y_")) and c not in (
    "match_id", "pair_id", "season", "league", "kickoff_utc", "label_available_at", "season_round", "rel_round",
    "team_played_min", "home_continuity_w", "away_continuity_w", "min_continuity_w", "pool_tag", "mcat", "kind",
    "market", "market_key", "side_tag", "is_half", "is_star", "hist_n", "eff_line", "outcome", "unit"
)]
print(f"\nM2 full20 其余可用特征列 ({len(extra)} 个):")
for c in extra:
    print(f"  {c:28s}: {f20_ah[c].notna().mean()*100:5.1f}%")
