"""刷新 EXP-JC-v32-FULL-ECO/input/jc.parquet 并验证 M2 Elo 与竞彩桥接补丁效果。"""
import json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "research/experiments/EXP-JC-v32-FULL-ECO"))
import load_data as ld

# 1. 刷新 jc.parquet / zc.parquet
jc, zc = ld.load_inputs(refresh=True)

# 2. 统计 23/24~26/27 M2 覆盖率
seasons = ["23/24", "24/25", "25/26", "26/27"]
m2 = jc[(jc["domain"] == "M2") & (jc["season"].isin(seasons)) & jc["is_cancel"].fillna(0).eq(0)].copy()

summary = {"by_league": {}, "totals": {}}
for lg, g in m2.groupby("league_name"):
    bridged = g["main_fixture_id"].notna()
    valid_early = bridged & (~g["early_excluded"].fillna(False))
    elo_ok = valid_early & g["club_elo_diff"].notna()
    summary["by_league"][lg] = {
        "jc_total": int(len(g)),
        "bridged": int(bridged.sum()),
        "unbridged": int((~bridged).sum()),
        "bridge_pct": round(100.0 * bridged.mean(), 2),
        "valid_early": int(valid_early.sum()),
        "elo_ok": int(elo_ok.sum()),
        "elo_miss": int(valid_early.sum() - elo_ok.sum()),
        "elo_pct": round(100.0 * elo_ok.sum() / max(1, valid_early.sum()), 2),
    }

bridged_all = m2["main_fixture_id"].notna()
valid_early_all = bridged_all & (~m2["early_excluded"].fillna(False))
elo_ok_all = valid_early_all & m2["club_elo_diff"].notna()

# 核验专项：朴次茅斯 & SC Preussen Munster
portsmouth = m2[(m2["home_team"] == "朴次茅斯") | (m2["away_team"] == "朴次茅斯")]
munster = m2[(m2["main_home"] == "SC Preussen Munster") | (m2["main_away"] == "SC Preussen Munster")]
munster_early = munster[~munster["early_excluded"].fillna(False)]

summary["totals"] = {
    "jc_total": int(len(m2)),
    "bridged": int(bridged_all.sum()),
    "unbridged": int((~bridged_all).sum()),
    "bridge_pct": round(100.0 * bridged_all.mean(), 2),
    "valid_early": int(valid_early_all.sum()),
    "elo_ok": int(elo_ok_all.sum()),
    "elo_miss": int(valid_early_all.sum() - elo_ok_all.sum()),
    "elo_pct": round(100.0 * elo_ok_all.sum() / max(1, valid_early_all.sum()), 2),
    "portsmouth_total": int(len(portsmouth)),
    "portsmouth_bridged": int(portsmouth["main_fixture_id"].notna().sum()),
    "munster_early_total": int(len(munster_early)),
    "munster_early_elo_ok": int(munster_early["club_elo_diff"].notna().sum()),
}

# 剩余 5 场有效早盘缺 Elo 的明细
miss_elo_rows = m2[valid_early_all & m2["club_elo_diff"].isna()]
summary["remaining_elo_miss"] = [
    {"season": r.season, "league": r.league_name, "date": r.decision_date, "home": r.main_home, "away": r.main_away}
    for r in miss_elo_rows.itertuples()
]

out_path = ROOT / "research/experiments/EXP-JC-V33-BIG5/_m2_patch_verify.json"
out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print("OK_VERIFIED", json.dumps(summary["totals"], ensure_ascii=False))
