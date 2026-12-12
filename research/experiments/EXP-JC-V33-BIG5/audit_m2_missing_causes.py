"""只读核查 M2 五联赛缺失数据的真实原因（真没有 vs 未拉取 vs 有存档未解析）+ 19:00 跨庄历史轨迹可用率。"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code"))
from core.common import DB, FIVEDOLLAR_LEAGUES, open_readonly_db

M2 = ("英冠", "葡超", "荷甲", "德乙", "法乙")
M2_IDS = {FIVEDOLLAR_LEAGUES[k]: k for k in M2}
ids = tuple(M2_IDS.keys())
marks = ",".join("?" * len(ids))

with open_readonly_db(DB) as conn:
    tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()]
    print("全部相关表:", [t for t in tables if any(k in t.lower() for k in ("pitch", "odds", "espn", "5d", "sync", "raw"))])

    fx = pd.read_sql_query(
        f"SELECT fixture_id, league_id, season, kickoff_utc FROM fixtures WHERE league_id IN ({marks}) AND season IN ('22/23','23/24','24/25','25/26','26/27')",
        conn, params=ids,
    )
    fx["league"] = fx["league_id"].map(M2_IDS)

    # 1. 检查 fixture_odds_history 里有哪些 bookmaker, 有无 ticks_json
    bk_hist = pd.read_sql_query(
        f"""
        SELECT h.bookmaker, h.market, COUNT(DISTINCT h.fixture_id) AS n_fx,
               SUM(CASE WHEN h.ticks_json IS NOT NULL AND length(h.ticks_json) > 20 THEN 1 ELSE 0 END) AS n_nonempty
        FROM fixture_odds_history h
        JOIN fixtures f ON h.fixture_id = f.fixture_id
        WHERE f.league_id IN ({marks})
        GROUP BY h.bookmaker, h.market
        ORDER BY n_fx DESC
        """,
        conn, params=ids,
    )
    print("\n=== 一、M2 在 fixture_odds_history 中的庄家与市场分布 ===")
    print(bk_hist.to_string(index=False))

    # 抽样检查 fixture_odds_history 的 bet365 / pinnacle (若有) 19:00 截点前非空率
    h_df = pd.read_sql_query(
        f"""
        SELECT h.fixture_id, h.bookmaker, h.market, h.min_recorded_at, h.max_recorded_at, h.tick_count
        FROM fixture_odds_history h
        JOIN fixtures f ON h.fixture_id = f.fixture_id
        WHERE f.league_id IN ({marks}) AND f.season IN ('23/24','24/25','25/26','26/27')
          AND h.market IN ('1x2', 'asian_handicap') AND h.tick_count > 0
        """,
        conn, params=ids,
    )
    h_m = fx.merge(h_df, on="fixture_id", how="inner")
    ko = pd.to_datetime(h_m["kickoff_utc"], format="mixed", utc=True)
    # 19:00 BJT cutoff (11:00 UTC on decision_date)
    bjt = ko + pd.Timedelta(hours=8)
    dec_date = (bjt - pd.Timedelta(hours=12)).dt.floor("D")
    cutoff_1900 = dec_date + pd.Timedelta(hours=11)  # 19:00 BJT = 11:00 UTC
    min_rec = pd.to_datetime(h_m["min_recorded_at"], format="mixed", utc=True, errors="coerce")
    h_m["has_pre1900"] = min_rec.le(cutoff_1900)
    print("\n=== 二、fixture_odds_history 在 19:00 BJT 前已有历史轨迹的占比 (%) ===")
    print(h_m.groupby(["bookmaker", "market"]).agg(n=("fixture_id", "count"), pre1900_pct=("has_pre1900", lambda s: round(s.mean()*100, 1))).to_string())

    # 2. 检查 web_odds_5d (5Dollar 网页端) 对 M2 的覆盖率
    if "web_odds_5d" in tables:
        wcols = [r[1] for r in conn.execute("PRAGMA table_info(web_odds_5d)").fetchall()]
        print("\nweb_odds_5d 列:", wcols)
        if "fixture_id" in wcols:
            wdf = pd.read_sql_query(
                f"SELECT f.league_id, f.season, COUNT(DISTINCT w.fixture_id) AS n_hit FROM web_odds_5d w JOIN fixtures f ON w.fixture_id=f.fixture_id WHERE f.league_id IN ({marks}) GROUP BY f.league_id, f.season",
                conn, params=ids,
            )
            wdf["league"] = wdf["league_id"].map(M2_IDS)
            print("web_odds_5d 命中 M2 场次:")
            print(wdf.pivot(index="league", columns="season", values="n_hit").fillna(0).astype(int).to_string())

    # 3. 检查 pitch_raw (PitchAPI 原始落地) 按联赛 × 赛季覆盖率
    if "pitch_raw" in tables:
        # 看看 pitch_raw 是不是用 pitch_id，以及有没有映射表
        for t in ("fixtures", "pitch_matches", "source_raw"):
            if t in tables:
                tcols = [r[1] for r in conn.execute(f"PRAGMA table_info({t})").fetchall()]
                pcols = [c for c in tcols if "pitch" in c.lower() or "xg" in c.lower()]
                if pcols:
                    print(f"\n表 {t} 含 pitch/xg 列: {pcols}")
        # 查 fixtures 里的 pitch_id 或 xG 列
        fcols = [r[1] for r in conn.execute("PRAGMA table_info(fixtures)").fetchall()]
        print("\nfixtures 与统计/pitch/xg 相关列:", [c for c in fcols if any(k in c.lower() for k in ("pitch", "xg", "stat", "ppda", "espn", "shot"))])
        # 检查 fixture_stats 之类的表
        for t in tables:
            if "stat" in t.lower() or "pitch" in t.lower():
                tcols = [r[1] for r in conn.execute(f"PRAGMA table_info({t})").fetchall()]
                cnt = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                print(f"表 {t}: {cnt} 行, 列={tcols[:15]}")
