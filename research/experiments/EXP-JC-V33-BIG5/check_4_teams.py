"""查清 RKC / Guimaraes / Estrela Amadora / AVS 在 PitchAPI 与 球队对照.csv 中的精确 ID 与名称。"""
import csv, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code"))
from core.common import DB, open_readonly_db

with open_readonly_db(DB) as conn:
    for lg, kw in [("荷甲", ("rkc", "waalwijk", "nac", "breda")), ("葡超", ("sporting", "guimar", "vitoria", "estrela", "avs"))]:
        rows = conn.execute("SELECT payload FROM context_raw WHERE source='PitchAPI' AND competition=? AND kind='fixture'", (lg,)).fetchall()
        found = set()
        for (pl,) in rows:
            d = json.loads(pl)
            for k in ("home_team", "away_team"):
                obj = d.get(k) or {}
                nm = str(obj.get("name") or "")
                pid = str(obj.get("id") or "")
                if any(w in nm.lower() for w in kw):
                    found.add((pid, nm))
        print(f"[{lg}] PitchAPI 匹配队:")
        for pid, nm in sorted(found):
            print(" ", pid, ascii(nm))

print("\n[球队对照.csv 中 RKC / Waalwijk / Guimaraes / Vitoria / Estrela / AVS]:")
with (ROOT / "data/reference/球队对照.csv").open(encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        blob = " ".join(r.values()).lower()
        if any(w in blob for w in ("rkc", "waalwijk", "guimar", "vitoria", "estrela", "avs", "瓦尔韦克", "吉马良斯", "阿马多拉")):
            print(" ", r["球队ID"], r["赛事"], r["中文名"], ascii(r["英文名"]))
