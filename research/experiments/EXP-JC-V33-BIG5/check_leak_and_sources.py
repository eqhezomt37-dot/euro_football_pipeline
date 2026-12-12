"""只读核查 fixture_odds_multi 是否有时间戳(防终盘泄漏)、odds_snapshots/the_odds_snapshots 是否有 M2、以及 context_raw/pitch_raw 覆盖。"""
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
    # 1. fixture_odds_multi pinnacle sample structure & fetched_at vs kickoff
    row = conn.execute(
        f"""
        SELECT f.fixture_id, f.kickoff_utc, m.fetched_at, m.odds_json
        FROM fixture_odds_multi m JOIN fixtures f ON m.fixture_id=f.fixture_id
        WHERE f.league_id={FIVEDOLLAR_LEAGUES['英冠']} AND f.season='25/26' AND m.bookmaker='pinnacle' AND length(m.odds_json)>50
        LIMIT 1
        """
    ).fetchone()
    if row:
        print("fixture_odds_multi sample:", row[0], "kickoff:", row[1], "fetched_at:", row[2])
        print("  odds_json:", row[3][:400])

    # 2. odds_snapshots & the_odds_snapshots
    for t in ("odds_snapshots", "the_odds_snapshots"):
        cols = [r[1] for r in conn.execute(f"PRAGMA table_info({t})").fetchall()]
        cnt = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        print(f"\n{t}: {cnt} 行, 列={cols}")
        if "fixture_id" in cols:
            m2_cnt = conn.execute(
                f"SELECT COUNT(DISTINCT s.fixture_id) FROM {t} s JOIN fixtures f ON s.fixture_id=f.fixture_id WHERE f.league_id IN ({marks})",
                ids,
            ).fetchone()[0]
            print(f"  命中 M2 场次: {m2_cnt}")

    # 3. context_raw (PitchAPI 缓存/xG) 看看结构
    ccols = [r[1] for r in conn.execute("PRAGMA table_info(context_raw)").fetchall()]
    ccnt = conn.execute("SELECT COUNT(*) FROM context_raw").fetchone()[0]
    print(f"\ncontext_raw: {ccnt} 行, 列={ccols}")
    csamp = conn.execute("SELECT source, COUNT(*) FROM context_raw GROUP BY source").fetchall() if "source" in ccols else []
    print("  context_raw by source:", csamp)

    # 4. 检查 full20_dataset.parquet 里 xg_edge_all 为空的英冠/葡超场次，在 fixtures 里的 status/日期分布
    fx_m2 = pd.read_sql_query(
        f"SELECT fixture_id, league_id, season, kickoff_utc FROM fixtures WHERE league_id IN ({marks}) AND season IN ('23/24','24/25','25/26','26/27')",
        conn, params=ids,
    )
    fx_m2["league"] = fx_m2["league_id"].map(M2_IDS)

# 检查 full20 里 xg_edge_all 缺失是否集中在特定赛季/近期
f20 = pd.read_parquet(ROOT / "research/experiments/EXP-V33-M2-FULL20/full20_dataset.parquet")
f20_ah = f20[(f20["market_key"] == "asian_handicap") & (f20["side_tag"] == "home")].drop_duplicates("match_id")
for lg in ("葡超", "英冠", "荷甲"):
    sub = f20_ah[(f20_ah["league"] == lg) & (f20_ah["season"].isin(["2023-24", "2024-25", "2025-26", "2026-27"]))]
    print(f"\n[{lg}] xg_edge_all 缺失场次赛季分布: 缺失={int(sub['xg_edge_all'].isna().sum())}/{len(sub)}")
    print(sub.groupby("season")["xg_edge_all"].apply(lambda s: f"{s.notna().sum()}/{len(s)} ({s.notna().mean()*100:.1f}%)").to_dict())
