"""只读排查：(1) M2 缺失 Elo 的球队在 elo_club_ratings 中的真实名称；(2) 竞彩 M2 72 场桥接失败的具体队名。"""
import json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code"))
from core.common import DB, open_readonly_db

jc = pd.read_parquet(ROOT / "research/experiments/EXP-JC-v32-FULL-ECO/input/jc.parquet")

# 1. 排查 Elo 缺失球队
jc_m2 = jc[(jc["domain"] == "M2") & (jc["season"].isin(["23/24", "24/25", "25/26", "26/27"])) & jc["main_fixture_id"].notna()].copy()
miss_elo = jc_m2[jc_m2["club_elo_diff"].isna()]
print(f"=== 一、M2 缺 Elo 场次={len(miss_elo)}/{len(jc_m2)} ===")
with open_readonly_db(DB) as conn:
    elo_clubs = pd.read_sql_query("SELECT DISTINCT club, country FROM elo_club_ratings", conn)
    elo_set = set(elo_clubs["club"].tolist())
    # 查每个缺失 Elo 场次的主客队是否压根不在 elo_club_ratings（还是某天缺快照）
    t_cnt = pd.concat([miss_elo["main_home"], miss_elo["main_away"]]).value_counts().head(20)
    print("  高频缺 Elo 球队及在 elo_club_ratings 中的候选匹配:")
    for tm, cnt in t_cnt.items():
        toks = [w.lower() for w in str(tm).replace("-", " ").split() if len(w) >= 4]
        cands = [c for c in elo_set if any(t in c.lower() for t in toks)][:6]
        print(f"    {tm:24s} ({cnt:2d}场) -> 候选: {cands}")

# 2. 排查竞彩 M2 72 场桥接失败
jc_m2_all = jc[(jc["domain"] == "M2") & (jc["season"].isin(["23/24", "24/25", "25/26", "26/27"])) & jc["is_cancel"].fillna(0).eq(0)]
unb = jc_m2_all[jc_m2_all["main_fixture_id"].isna()]
print(f"\n=== 二、竞彩 M2 桥接失败 {len(unb)} 场的队名统计 ===")
u_teams = pd.concat([unb["home_team"], unb["away_team"]]).value_counts().head(25)
for tm, cnt in u_teams.items():
    # 看看这支队在已桥接场次里有没有出现过（如果出现过说明不是队名问题，是日期/主库缺场）
    matched_cnt = int(((jc_m2["home_team"] == tm) | (jc_m2["away_team"] == tm)).sum())
    print(f"  {tm:14s} | 失败={cnt:2d}场 | 已成功={matched_cnt:3d}场")
