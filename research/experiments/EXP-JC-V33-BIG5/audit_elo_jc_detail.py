"""精确排查 M2 Elo 缺失原因（别名 vs 快照日期）和 72 场竞彩 M2 桥接失败原因，输出 UTF-8 JSON。"""
import json, re, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code"))
from core.common import DB, open_readonly_db

jc = pd.read_parquet(ROOT / "research/experiments/EXP-JC-v32-FULL-ECO/input/jc.parquet")
out = {}

# 1. Elo 缺失精确归因：区分 (a) 队名没解出来 (b) 队名解出来了但比赛日之前没有快照
jc_m2 = jc[(jc["domain"] == "M2") & (jc["season"].isin(["23/24", "24/25", "25/26", "26/27"])) & jc["main_fixture_id"].notna()].copy()
miss_elo = jc_m2[jc_m2["club_elo_diff"].isna()].copy()

# 复用 load_data.py 的逻辑检查每个队名是否能解出来
sys.path.insert(0, str(ROOT / "research/experiments/EXP-JC-v32-FULL-ECO"))
import load_data as ld

aliases = json.loads((ROOT / "data/reference/elo_team_aliases.json").read_text(encoding="utf-8-sig"))
club_aliases = aliases["club_aliases"]
with open_readonly_db(DB) as conn:
    elo_rows = pd.read_sql_query("SELECT snapshot_date, club, elo FROM elo_club_ratings", conn)
    fixt = pd.read_sql_query(
        "SELECT fixture_id, league_id, kickoff_utc, home_team, away_team FROM fixtures WHERE status='finished'",
        conn,
    )

source_to_group = {raw: group for group, names in club_aliases.items() if isinstance(names, list) for raw in names}
elo_rows["club_key"] = elo_rows["club"].map(source_to_group).fillna(elo_rows["club"])
elo_rows["snapshot_date"] = pd.to_datetime(elo_rows["snapshot_date"])
club_min_date = elo_rows.groupby("club_key")["snapshot_date"].agg(["min", "max", "count"]).to_dict("index")

names_df = pd.DataFrame({"raw": [*elo_rows.club, *elo_rows.club_key]})
names_df["club_key"] = names_df.raw.map(source_to_group).fillna(names_df.raw)
names_df["norm"] = names_df.raw.map(ld._normal_elo)
names_df = names_df[["norm", "club_key"]].drop_duplicates()
unique = names_df.loc[~names_df.norm.duplicated(keep=False)].set_index("norm").club_key.to_dict()
solved = {
    name: source_to_group.get(value, value) if isinstance(value, str)
    else name if isinstance(value, list) else None
    for name, value in club_aliases.items()
}
prefixes = ("1fc", "afc", "vfb", "vfl", "tsg", "rcd", "rsc", "fc", "ac", "sc", "cf",
            "cd", "ud", "sd", "sv", "as", "ss", "us", "fk", "sk", "nk", "pk")
all_m2_teams = set(jc_m2["main_home"]) | set(jc_m2["main_away"])
for name in all_m2_teams:
    if name not in solved:
        normalized = ld._normal_elo(name)
        stripped = next((normalized[len(p):] for p in prefixes if normalized.startswith(p)
                         and len(normalized) > len(p) + 3), normalized)
        solved[name] = unique.get(normalized) or unique.get(stripped)

unsolved_teams = {}
date_gap_matches = []
elo_set = sorted(set(elo_rows["club"].tolist()))
for _, r in miss_elo.iterrows():
    hk = solved.get(r["main_home"])
    ak = solved.get(r["main_away"])
    asof = pd.Timestamp(r["cutoff_utc"]).tz_localize(None).normalize()
    reasons = []
    for side, tm, key in [("H", r["main_home"], hk), ("A", r["main_away"], ak)]:
        if key is None or key not in club_min_date:
            unsolved_teams[tm] = unsolved_teams.get(tm, 0) + 1
            reasons.append(f"{side}_unsolved:{tm}")
        else:
            mn = club_min_date[key]["min"]
            if mn >= asof:
                reasons.append(f"{side}_date_after:{tm}(min={mn.strftime('%Y-%m-%d')},asof={asof.strftime('%Y-%m-%d')})")
    if not any("unsolved" in x for x in reasons):
        date_gap_matches.append({
            "season": r["season"], "league": r["league_name"], "date": r["decision_date"],
            "home": r["main_home"], "away": r["main_away"], "reasons": reasons
        })

unsolved_detail = {}
for tm, cnt in sorted(unsolved_teams.items(), key=lambda x: -x[1]):
    toks = [w.lower() for w in re.split(r"[\s\-]+", str(tm)) if len(w) >= 3]
    cands = [c for c in elo_set if any(t in c.lower() for t in toks)][:10]
    unsolved_detail[tm] = {"count": cnt, "candidates": cands}

out["elo"] = {
    "total_missing": len(miss_elo),
    "total_m2": len(jc_m2),
    "unsolved_teams": unsolved_detail,
    "date_gap_count": len(date_gap_matches),
    "date_gap_sample": date_gap_matches[:20],
}

# 2. 竞彩 M2 72 场桥接失败精确归因
jc_m2_all = jc[(jc["domain"] == "M2") & (jc["season"].isin(["23/24", "24/25", "25/26", "26/27"])) & jc["is_cancel"].fillna(0).eq(0)].copy()
unb = jc_m2_all[jc_m2_all["main_fixture_id"].isna()].copy()

# 统计所有在 unb 出现但 matched=0 的队名，以及 matched>0 的场次详情
matched_teams = set(jc_m2["home_team"]) | set(jc_m2["away_team"])
zero_match_teams = {}
both_known_unb = []
for _, r in unb.iterrows():
    ht, at = r["home_team"], r["away_team"]
    ha, aa = r["home_team_all"], r["away_team_all"]
    h_ok = ht in matched_teams
    a_ok = at in matched_teams
    if not h_ok:
        zero_match_teams[f"{ht} ({ha})"] = zero_match_teams.get(f"{ht} ({ha})", 0) + 1
    if not a_ok:
        zero_match_teams[f"{at} ({aa})"] = zero_match_teams.get(f"{at} ({aa})", 0) + 1
    if h_ok and a_ok:
        both_known_unb.append({
            "season": r["season"], "league": r["league_name"], "date": r["decision_date"],
            "home": f"{ht}({ha})", "away": f"{at}({aa})",
            "h_key": ld.team_key(ha), "a_key": ld.team_key(aa),
        })

# 顺便查一下这些 0 匹配队名对应的主库英文队名候选（按比赛日期+联赛查主库 fixtures）
m2_lids = [lid for lid, dom in ld.DOMAIN.items() if dom == "M2"]
fixt_m2 = fixt[fixt["league_id"].isin(m2_lids)].copy()
fixt_m2["day"] = pd.to_datetime(fixt_m2["kickoff_utc"], utc=True).dt.strftime("%Y-%m-%d")

zero_team_samples = {}
for _, r in unb.iterrows():
    for side, col, col_all in [("H", "home_team", "home_team_all"), ("A", "away_team", "away_team_all")]:
        tm = r[col]
        if tm not in matched_teams and tm not in zero_team_samples:
            d = pd.Timestamp(r["decision_date"])
            days = [(d + pd.Timedelta(days=k)).strftime("%Y-%m-%d") for k in (-1, 0, 1)]
            sub = fixt_m2[fixt_m2["day"].isin(days)]
            zero_team_samples[tm] = {
                "all_name": r[col_all],
                "league": r["league_name"],
                "date": r["decision_date"],
                "opponent": r["away_team"] if side == "H" else r["home_team"],
                "team_key_now": ld.team_key(r[col_all]),
                "db_matches_same_day": [
                    f"{x.home_team} vs {x.away_team} ({x.day})"
                    for x in sub.itertuples()
                ][:12],
            }

out["jc_bridge"] = {
    "total_unbridged": len(unb),
    "zero_match_teams": dict(sorted(zero_match_teams.items(), key=lambda x: -x[1])),
    "zero_team_samples": zero_team_samples,
    "both_known_count": len(both_known_unb),
    "both_known_list": both_known_unb[:25],
}

out_path = ROOT / "research/experiments/EXP-JC-V33-BIG5/_elo_jc_audit.json"
out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("WROTE", out_path)
