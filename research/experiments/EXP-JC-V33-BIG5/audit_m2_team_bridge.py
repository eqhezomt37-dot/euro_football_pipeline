"""只读列出 英冠 / 荷甲 / 葡超 在 full20 中 xg_edge_all 100% 缺失的球队名，以及 PitchAPI 原始 JSON 中的对应队名。"""
import json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code"))
from core.common import DB, FIVEDOLLAR_LEAGUES, open_readonly_db

f20 = pd.read_parquet(ROOT / "research/experiments/EXP-V33-M2-FULL20/full20_dataset.parquet")
f20_ah = f20[(f20["market_key"] == "asian_handicap") & (f20["side_tag"] == "home")].drop_duplicates("match_id")

with open_readonly_db(DB) as conn:
    for lg in ("英冠", "荷甲", "葡超"):
        fx = pd.read_sql_query(
            "SELECT fixture_id AS match_id, home_team, away_team FROM fixtures WHERE league_id = ?",
            conn, params=(FIVEDOLLAR_LEAGUES[lg],),
        )
        sub = f20_ah[f20_ah["league"] == lg].merge(fx, on="match_id", how="left")
        miss = sub[sub["xg_edge_all"].isna()]
        t_miss = pd.concat([miss["home_team"], miss["away_team"]]).value_counts()
        t_tot = pd.concat([sub["home_team"], sub["away_team"]]).value_counts()
        stat = pd.DataFrame({"miss": t_miss, "total": t_tot}).fillna(0)
        stat["miss_pct"] = (stat["miss"] / stat["total"] * 100).round(1)
        bad = stat[stat["miss_pct"] >= 50.0].sort_values("miss_pct", ascending=False)
        print(f"\n=== [{lg}] xg_edge_all 缺失 >= 50% 的球队 ({len(bad)} 支) ===")
        print(bad.to_string() if len(bad) else "  无")

        # 从 context_raw (PitchAPI, kind='fixture') 提取该联赛全部出现过的 PitchAPI 队名
        rows = conn.execute(
            "SELECT payload FROM context_raw WHERE source='PitchAPI' AND competition=? AND kind='fixture'",
            (lg,),
        ).fetchall()
        p_teams = set()
        for (pl,) in rows:
            try:
                d = json.loads(pl)
                for k in ("home_team", "away_team", "homeTeam", "awayTeam"):
                    v = d.get(k)
                    if isinstance(v, dict):
                        nm = v.get("name") or v.get("shortName")
                        if nm:
                            p_teams.add(nm)
                    elif isinstance(v, str) and v:
                        p_teams.add(v)
            except Exception:
                pass
        fx_teams = set(fx["home_team"]).union(set(fx["away_team"]))
        only_pitch = sorted(p_teams - fx_teams)
        print(f"  [PitchAPI 中有但与 fixtures 名字不同的队名 ({len(only_pitch)} 个)]: {only_pitch}")
