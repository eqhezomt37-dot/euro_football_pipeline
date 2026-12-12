"""只读盘点 M2 五大竞彩实开联赛(英冠/葡超/荷甲/德乙/法乙) 在本地主库与 full20 中
按【联赛 × 赛季】的数据覆盖率，查清：
1. 缺失是否与联赛/时间强相关；
2. 现有本地主库里还有哪些数据源可以直接补（跨庄、变盘、xG/xGA、Elo、伤停）。
"""
from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
sys.path.insert(0, str(ROOT / "code"))
from core.common import DB, FIVEDOLLAR_LEAGUES, open_readonly_db

M2_JC_LEAGUES = ("英冠", "葡超", "荷甲", "德乙", "法乙")
M2_IDS = {FIVEDOLLAR_LEAGUES[k]: k for k in M2_JC_LEAGUES}
SEASONS = ("22/23", "23/24", "24/25", "25/26", "26/27")


def main() -> None:
    with open_readonly_db(DB) as conn:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()]
        print("=== 一、主库与赔率/统计/伤停相关表清单 ===")
        rel_tables = [t for t in tables if any(k in t.lower() for k in ("odds", "stat", "pitch", "xg", "elo", "tm_", "injur", "coach", "espn", "titan", "582", "multi", "hist"))]
        print(" ", rel_tables)

        ids = tuple(M2_IDS.keys())
        marks = ",".join("?" * len(ids))
        fx = pd.read_sql_query(
            f"SELECT fixture_id, league_id, season FROM fixtures WHERE league_id IN ({marks}) AND season IN ('22/23','23/24','24/25','25/26','26/27')",
            conn,
            params=ids,
        )
        fx["league"] = fx["league_id"].map(M2_IDS)
        print(f"\n=== 二、主库 fixtures 中 M2 五联赛总场次 ({len(fx)}) ===")
        print(pd.crosstab(fx["league"], fx["season"], margins=True))

        # 逐表检查各表对这批 M2 fixture_id 的覆盖率（按联赛 × 赛季）
        fids_set = set(fx["fixture_id"].astype(int).tolist())

        def check_table_coverage(tbl: str, id_col: str, extra_where: str = "", label: str = "") -> None:
            if tbl not in tables:
                return
            cols = [r[1] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()]
            if id_col not in cols:
                return
            q = f"SELECT DISTINCT {id_col} AS fid FROM {tbl}" + (f" WHERE {extra_where}" if extra_where else "")
            df_id = pd.read_sql_query(q, conn)
            hit = set(pd.to_numeric(df_id["fid"], errors="coerce").dropna().astype(int).tolist()) & fids_set
            fx["_hit"] = fx["fixture_id"].isin(hit)
            piv = fx.pivot_table(index="league", columns="season", values="_hit", aggfunc="mean") * 100
            piv = piv.reindex(index=list(M2_JC_LEAGUES), columns=list(SEASONS))
            print(f"\n--- {label or tbl} (命中 {len(hit)}/{len(fx)} = {len(hit)/max(len(fx),1)*100:.1f}%) ---")
            print(piv.round(1).to_string())

        # 检查 fixture_odds_multi 里的 bookmaker 分布
        if "fixture_odds_multi" in tables:
            cols_m = [r[1] for r in conn.execute("PRAGMA table_info(fixture_odds_multi)").fetchall()]
            print("\nfixture_odds_multi 列:", cols_m)
            bcol = "bookmaker" if "bookmaker" in cols_m else ("book_name" if "book_name" in cols_m else None)
            if bcol:
                bks = pd.read_sql_query(
                    f"SELECT m.{bcol}, COUNT(DISTINCT m.fixture_id) AS n_fx FROM fixture_odds_multi m JOIN fixtures f ON m.fixture_id = f.fixture_id WHERE f.league_id IN ({marks}) GROUP BY m.{bcol} ORDER BY n_fx DESC LIMIT 15",
                    conn,
                    params=ids,
                )
                print("M2 在 fixture_odds_multi 中的庄家覆盖 (前15):")
                print(bks.to_string(index=False))
            check_table_coverage("fixture_odds_multi", "fixture_id", "", "fixture_odds_multi (任意跨庄)")

        # 检查多时间点赔率历史表（如 odds_history / fixture_odds_history / oddspapi 等）
        for t in rel_tables:
            cols = [r[1] for r in conn.execute(f"PRAGMA table_info({t})").fetchall()]
            if t in ("fixture_odds_multi",):
                continue
            if "fixture_id" in cols:
                # 看看是否有 xg 或 ppda 或 multi-ts
                if any(k in t.lower() for k in ("pitch", "xg", "stat", "odds_hist", "multi", "oddspapi", "titan", "injur")):
                    check_table_coverage(t, "fixture_id", "", t)

        # 检查 pitch_matches / pitch_match_stats 之类用 pitch_id 关联的表
        for t in rel_tables:
            cols = [r[1] for r in conn.execute(f"PRAGMA table_info({t})").fetchall()]
            if "fixture_id" not in cols and any(k in t.lower() for k in ("pitch", "xg", "elo", "oddspapi")):
                cnt = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                print(f"\n[非 fixture_id 表] {t}: {cnt} 行, 列={cols[:12]}")

    # 三、检查 full20_dataset.parquet 里 xg_edge_all 和 ppda_edge 按联赛 × 赛季的真实非空率
    f20_path = ROOT / "research/experiments/EXP-V33-M2-FULL20/full20_dataset.parquet"
    f20 = pd.read_parquet(f20_path)
    f20_ah = f20[(f20["market_key"] == "asian_handicap") & (f20["side_tag"] == "home")].drop_duplicates("match_id")
    print("\n=== 三、full20_dataset.parquet 中 xg_edge_all 非空率 (%) [联赛 × 赛季] ===")
    p_xg = f20_ah.assign(v=f20_ah["xg_edge_all"].notna()).pivot_table(index="league", columns="season", values="v", aggfunc="mean") * 100
    print(p_xg.round(1).to_string())
    print("\n=== 四、full20_dataset.parquet 中 ppda_edge 非空率 (%) [联赛 × 赛季] ===")
    p_ppda = f20_ah.assign(v=f20_ah["ppda_edge"].notna()).pivot_table(index="league", columns="season", values="v", aggfunc="mean") * 100
    print(p_ppda.round(1).to_string())


if __name__ == "__main__":
    main()
