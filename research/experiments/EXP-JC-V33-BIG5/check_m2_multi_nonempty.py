"""只读核验 fixture_odds_multi (pinnacle/crown) 与 fixture_odds_history 对 M2 五联赛的真实非空率（防空壳占位）。"""
import json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code"))
from core.common import DB, FIVEDOLLAR_LEAGUES, open_readonly_db

M2 = ("英冠", "葡超", "荷甲", "德乙", "法乙")
M2_IDS = {FIVEDOLLAR_LEAGUES[k]: k for k in M2}
ids = tuple(M2_IDS.keys())
marks = ",".join("?" * len(ids))

with open_readonly_db(DB) as conn:
    # 1. 检查 fixture_odds_multi 里 pinnacle / crown 的 odds_json 真实非空率
    q = f"""
        SELECT f.league_id, f.season, m.bookmaker,
               COUNT(*) AS n_rows,
               SUM(CASE WHEN m.odds_json IS NOT NULL AND length(m.odds_json) > 50 THEN 1 ELSE 0 END) AS n_nonempty
        FROM fixture_odds_multi m
        JOIN fixtures f ON m.fixture_id = f.fixture_id
        WHERE f.league_id IN ({marks}) AND f.season IN ('22/23','23/24','24/25','25/26','26/27')
          AND m.bookmaker IN ('pinnacle', 'crown', 'bet365', 'williamhill')
        GROUP BY f.league_id, f.season, m.bookmaker
    """
    df = pd.read_sql_query(q, conn, params=ids)
    df["league"] = df["league_id"].map(M2_IDS)
    df["rate"] = df["n_nonempty"] / df["n_rows"] * 100
    for bk in ("pinnacle", "crown", "bet365"):
        sub = df[df["bookmaker"] == bk]
        piv = sub.pivot(index="league", columns="season", values="rate").reindex(index=list(M2))
        print(f"\n=== fixture_odds_multi [{bk}] 非空 odds_json 占比 (%) ===")
        print(piv.round(1).to_string())

    # 抽一条 pinnacle 的 odds_json 看看里面有什么键
    sample = conn.execute(
        f"SELECT m.odds_json FROM fixture_odds_multi m JOIN fixtures f ON m.fixture_id=f.fixture_id WHERE f.league_id={FIVEDOLLAR_LEAGUES['英冠']} AND m.bookmaker='pinnacle' AND length(m.odds_json)>50 LIMIT 1"
    ).fetchone()
    if sample:
        obj = json.loads(sample[0])
        print("\n[英冠 pinnacle odds_json 顶层键]:", list(obj.keys())[:15] if isinstance(obj, dict) else type(obj))

    # 2. 检查 fixture_odds_history 的真实非空率
    cols_h = [r[1] for r in conn.execute("PRAGMA table_info(fixture_odds_history)").fetchall()]
    print("\nfixture_odds_history 列:", cols_h)
    q2 = f"""
        SELECT f.league_id, f.season, COUNT(*) AS n_rows,
               SUM(CASE WHEN h.history_json IS NOT NULL AND length(h.history_json) > 100 THEN 1 ELSE 0 END) AS n_nonempty
        FROM fixture_odds_history h
        JOIN fixtures f ON h.fixture_id = f.fixture_id
        WHERE f.league_id IN ({marks}) AND f.season IN ('22/23','23/24','24/25','25/26','26/27')
        GROUP BY f.league_id, f.season
    """ if "history_json" in cols_h else None
    if q2:
        dh = pd.read_sql_query(q2, conn, params=ids)
        dh["league"] = dh["league_id"].map(M2_IDS)
        dh["rate"] = dh["n_nonempty"] / dh["n_rows"] * 100
        print("\n=== fixture_odds_history 非空占比 (%) ===")
        print(dh.pivot(index="league", columns="season", values="rate").reindex(index=list(M2)).round(1).to_string())
