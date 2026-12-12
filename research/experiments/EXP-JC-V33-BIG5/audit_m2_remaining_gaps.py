"""只读全面盘点 M2 五大竞彩联赛(英冠/葡超/荷甲/德乙/法乙) 在全部特征维度的剩余缺口。"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT), str(ROOT / "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.common import DB, FIVEDOLLAR_LEAGUES, open_readonly_db
from model.features import match_spine as ms

M2 = ("英冠", "葡超", "荷甲", "德乙", "法乙")
M2_IDS = {FIVEDOLLAR_LEAGUES[k]: k for k in M2}


def main() -> None:
    spine = ms.build_match_spine(db_path=DB, leagues=M2)
    print("=== 一、补全桥接后 build_match_spine 核心信号覆盖率 (%) [23/24 ~ 26/27] ===")
    s_eval = spine[spine["season"].isin(["2023-24", "2024-25", "2025-26", "2026-27"])].copy()
    for col, label in [
        ("has_pitch_stats", "PitchAPI stats (xG/射门)"),
        ("has_pitch_adv", "PitchAPI advanced (PPDA/压迫)"),
        ("has_pitch_coach", "PitchAPI 临场主帅"),
        ("has_pitch_referee", "PitchAPI 裁判"),
        ("espn_has_summary", "ESPN summary"),
        ("has_fixture_odds", "5Dollar fixture_odds"),
    ]:
        if col not in s_eval.columns:
            continue
        piv = s_eval.pivot_table(index="league", columns="season", values=col, aggfunc="mean") * 100
        print(f"\n[{label}]")
        print(piv.reindex(index=list(M2)).round(1).to_string())

    # 二、检查 jc.parquet 中 M2 的 club_elo_diff 缺失原因（哪些球队缺 Elo？）
    jc = pd.read_parquet(ROOT / "research/experiments/EXP-JC-v32-FULL-ECO/input/jc.parquet")
    jc_m2 = jc[(jc["domain"] == "M2") & (jc["season"].isin(["23/24", "24/25", "25/26", "26/27"])) & jc["main_fixture_id"].notna()].copy()
    print("\n=== 二、jc.parquet 中 M2 的 club_elo_diff 覆盖率 (%) [联赛 × 赛季] ===")
    piv_elo = jc_m2.assign(has_elo=jc_m2["club_elo_diff"].notna()).pivot_table(
        index="league_name", columns="season", values="has_elo", aggfunc="mean"
    ) * 100
    print(piv_elo.round(1).to_string())

    miss_elo = jc_m2[jc_m2["club_elo_diff"].isna()]
    if len(miss_elo):
        t_miss = pd.concat([miss_elo["main_home"], miss_elo["main_away"]]).value_counts().head(15)
        print("  缺 Elo 高频球队 (前15):", t_miss.to_dict())

    # 三、检查 TM 俱乐部/伤停/换帅表对 M2 五联赛的覆盖
    with open_readonly_db(DB) as conn:
        for tbl in ("tm_clubs", "tm_player_absences_history", "tm_coach_tenures"):
            cols = [r[1] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()]
            cnt = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            print(f"\n[TM表 {tbl}] 总行数={cnt}, 列={cols}")
            lcol = next((c for c in ("league", "competition", "league_name") if c in cols), None)
            if lcol:
                dist = conn.execute(f"SELECT {lcol}, COUNT(*) FROM {tbl} GROUP BY {lcol} ORDER BY COUNT(*) DESC").fetchall()
                print(f"  按 {lcol} 分布:", dist[:15])

        # 四、检查 26/27 葡超/德乙/法乙 那 ~7.5% 未命中 pitch_id 的比赛日期（是不是最新刚踢完还没同步）
        s26 = spine[(spine["season"] == "2026-27") & (spine["league"].isin(["葡超", "德乙", "法乙"])) & (spine["pitch_id"].isna() | spine["pitch_id"].astype(str).eq(""))]
        if len(s26):
            print(f"\n=== 四、26/27 葡超/德乙/法乙 未命中 pitch_id 场次 ({len(s26)} 场) 日期范围 ===")
            print(s26.groupby("league")["kickoff_date"].agg(["count", "min", "max"]).to_string())

        # 五、检查 jc.parquet 中 M2 桥接失败（main_fixture_id 为空）的场次
        jc_m2_all = jc[(jc["domain"] == "M2") & (jc["season"].isin(["23/24", "24/25", "25/26", "26/27"])) & jc["is_cancel"].fillna(0).eq(0)]
        unb = jc_m2_all[jc_m2_all["main_fixture_id"].isna()]
        print(f"\n=== 五、竞彩 M2 (23/24~26/27) 桥接失败场次: {len(unb)}/{len(jc_m2_all)} ({len(unb)/max(len(jc_m2_all),1)*100:.2f}%) ===")
        if len(unb):
            print(unb.groupby(["league_name", "season"]).size().to_string())


if __name__ == "__main__":
    main()
