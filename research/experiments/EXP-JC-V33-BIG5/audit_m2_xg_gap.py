"""只读核查 context_raw (PitchAPI) 对 M2 五联赛(英冠/葡超/荷甲/德乙/法乙) 的原始覆盖率与队名桥接缺口。"""
import json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code"))
from core.common import DB, FIVEDOLLAR_LEAGUES, open_readonly_db

with open_readonly_db(DB) as conn:
    # 1. 查看 context_raw 中 PitchAPI 的 competition × season × kind 分布
    q = """
        SELECT competition, season, kind, COUNT(DISTINCT match_id) AS n_matches
        FROM context_raw
        WHERE source = 'PitchAPI'
        GROUP BY competition, season, kind
        ORDER BY competition, season, kind
    """
    df = pd.read_sql_query(q, conn)
    print("=== 一、context_raw (PitchAPI) 全量 competition × season 场次数 (kind='stats' 或最大 kind) ===")
    piv = df.pivot_table(index=["competition", "kind"], columns="season", values="n_matches", aggfunc="sum", fill_value=0)
    print(piv.to_string())

    # 2. 抽样看看葡超在 PitchAPI 中的球队名 vs fixtures 中的球队名
    q_pt = """
        SELECT DISTINCT home_team, away_team FROM fixtures
        WHERE league_id = ? AND season IN ('23/24','24/25','25/26','26/27')
    """
    fx_pt = pd.read_sql_query(q_pt, conn, params=(FIVEDOLLAR_LEAGUES["葡超"],))
    fx_teams = sorted(set(fx_pt["home_team"]).union(set(fx_pt["away_team"])))
    print(f"\n=== 二、主库 fixtures 葡超 (23/24~26/27) 球队数={len(fx_teams)} ===")
    print(" ", fx_teams)

    # 看看 full20 里葡超哪些球队 xg_edge_all 缺失最多
f20 = pd.read_parquet(ROOT / "research/experiments/EXP-V33-M2-FULL20/full20_dataset.parquet")
f20_pt = f20[(f20["league"] == "葡超") & (f20["market_key"] == "asian_handicap") & (f20["side_tag"] == "home")].drop_duplicates("match_id")
with open_readonly_db(DB) as conn:
    fx_all = pd.read_sql_query(
        "SELECT fixture_id AS match_id, home_team, away_team FROM fixtures WHERE league_id = ?",
        conn, params=(FIVEDOLLAR_LEAGUES["葡超"],),
    )
f20_pt = f20_pt.merge(fx_all, on="match_id", how="left")
miss = f20_pt[f20_pt["xg_edge_all"].isna()]
t_miss = pd.concat([miss["home_team"], miss["away_team"]]).value_counts()
t_tot = pd.concat([f20_pt["home_team"], f20_pt["away_team"]]).value_counts()
stat = pd.DataFrame({"miss": t_miss, "total": t_tot}).fillna(0)
stat["miss_pct"] = (stat["miss"] / stat["total"] * 100).round(1)
print("\n=== 三、full20 葡超各球队 xg_edge_all 缺失率 (按缺失率降序) ===")
print(stat.sort_values(["miss_pct", "miss"], ascending=[False, False]).to_string())
