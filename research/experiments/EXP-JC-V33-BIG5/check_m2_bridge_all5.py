"""只读排查 英冠/葡超/荷甲/德乙/法乙 在 match_spine.build_match_spine 中的 PitchAPI 桥接缺口与精确队名对照。"""
import json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT), str(ROOT / "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.common import DB, FIVEDOLLAR_LEAGUES, open_readonly_db
from core.team_lookup import load_display_names
from model.features import match_spine as ms

M2 = ("英冠", "葡超", "荷甲", "德乙", "法乙")
spine = ms.build_match_spine(db_path=DB, leagues=M2)
pcol = [c for c in spine.columns if "pitch" in c and "id" in c][0]
print("spine pitch col:", pcol, "| all cols:", list(spine.columns))
print("=== 一、当前 build_match_spine 对 M2 五联赛的 PitchAPI 命中率 (%) [联赛 × 赛季] ===")
piv = spine.assign(hit=spine[pcol].notna() & spine[pcol].astype(str).ne("")).pivot_table(index="league", columns="season", values="hit", aggfunc="mean") * 100
print(piv.reindex(index=list(M2)).round(1).to_string())

# 列出每个联赛中 PitchAPI 未命中的球队（按缺失次数降序）
display_names = load_display_names()
for lg in M2:
    sub = spine[(spine["league"] == lg) & (spine["season"].isin(["22/23", "23/24", "24/25", "25/26", "26/27"]))]
    if lg == "法乙":
        sub = sub[sub["season"].isin(["25/26", "26/27"])]
    miss = sub[sub[pcol].isna() | sub[pcol].astype(str).eq("")]
    if len(miss) == 0:
        print(f"\n[{lg}] 0 缺失！")
        continue
    t_miss = pd.concat([miss["home_team"], miss["away_team"]]).value_counts()
    t_tot = pd.concat([sub["home_team"], sub["away_team"]]).value_counts()
    st = pd.DataFrame({"miss": t_miss, "tot": t_tot}).fillna(0)
    st["pct"] = (st["miss"] / st["tot"] * 100).round(1)
    bad = st[st["pct"] >= 30.0].sort_values(["pct", "miss"], ascending=[False, False])
    print(f"\n=== [{lg}] 未桥接场次={len(miss)}/{len(sub)}, 缺失>=30%球队 ({len(bad)}支) ===")
    for tm, row in bad.iterrows():
        norm_fx = ms._norm_team(tm, lg, display_names)
        print(f"  fixtures='{tm}' -> norm='{norm_fx}' | miss={int(row['miss'])}/{int(row['tot'])} ({row['pct']}%)")

# 顺手列出这几个联赛在 context_raw PitchAPI 中出现但未匹配到任何 spine 的 team (name, id, norm)
with open_readonly_db(DB) as conn:
    matched_pids = set(spine[pcol].dropna().astype(str).tolist())
    for lg in M2:
        seasons_ok = ("2025/2026", "2026/2027") if lg == "法乙" else ("2022/2023", "2023/2024", "2024/2025", "2025/2026", "2026/2027")
        marks = ",".join("?" * len(seasons_ok))
        rows = conn.execute(
            f"SELECT match_id, payload FROM context_raw WHERE source='PitchAPI' AND competition=? AND kind='fixture' AND season IN ({marks})",
            (lg, *seasons_ok),
        ).fetchall()
        unmatched_teams = {}
        for mid, pl in rows:
            if str(mid) in matched_pids:
                continue
            d = json.loads(pl)
            for k in ("home_team", "away_team"):
                obj = d.get(k) or {}
                pid, nm = str(obj.get("id") or ""), str(obj.get("name") or "")
                norm_p = ms._norm_team(nm, lg, display_names, source="PitchAPI", source_id=pid)
                unmatched_teams[(pid, nm, norm_p)] = unmatched_teams.get((pid, nm, norm_p), 0) + 1
        top_u = sorted(unmatched_teams.items(), key=lambda kv: -kv[1])[:12]
        if top_u:
            print(f"  [{lg} PitchAPI 未匹配高频队]:")
            for (pid, nm, norm_p), cnt in top_u:
                if cnt >= 5:
                    print(f"    id={pid} name={nm!r} -> norm={norm_p!r} ({cnt}次)")
