"""幂等补齐 英冠/荷甲/葡超 10 支球队的 5Dollar 简称与 PitchAPI ID 桥接，并立刻复验 build_match_spine 覆盖率。"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT), str(ROOT / "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.common import DB
from model.features import match_spine as ms

MASTER = ROOT / "data/reference/球队对照.csv"
ALIASES = ROOT / "data/reference/球队别名.csv"


def patch_master() -> int:
    with MASTER.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = list(reader)

    by_id = {r["球队ID"]: r for r in rows}
    changed = 0

    # 1. 补齐已有行缺失的标准中文名（确保 _norm_team 返回统一中文标准名）
    fill_cn = {
        "ESPN-5309": ("吉马良斯", "人工整理", "已确认"),
        "ESPN-21610": ("阿马多拉之星", "人工整理", "已确认"),
    }
    for tid, (cn, src, st) in fill_cn.items():
        if tid in by_id and not by_id[tid].get("标准中文名", "").strip():
            by_id[tid]["标准中文名"] = cn
            by_id[tid]["中文名来源"] = src
            by_id[tid]["核对状态"] = st
            changed += 1

    # 2. 新增缺失的 2 支 M2 球队（荷甲瓦尔韦克、葡超AVS）
    new_teams = [
        {
            "球队ID": "PITCH-t_1DTYDe", "球队类型": "俱乐部", "国家": "荷兰", "赛季": "2024-25",
            "本赛季赛事": "荷甲", "标准中文名": "瓦尔韦克", "标准英文名": "RKC Waalwijk",
            "中文名来源": "人工整理", "核对状态": "已确认",
        },
        {
            "球队ID": "PITCH-t_3dYtb5", "球队类型": "俱乐部", "国家": "葡萄牙", "赛季": "2025-26",
            "本赛季赛事": "葡超", "标准中文名": "AVS俱乐部", "标准英文名": "AVS Futebol SAD",
            "中文名来源": "人工整理", "核对状态": "已确认",
        },
    ]
    for rec in new_teams:
        if rec["球队ID"] not in by_id:
            rows.append(rec)
            by_id[rec["球队ID"]] = rec
            changed += 1

    if changed:
        with MASTER.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    return changed


def patch_aliases() -> int:
    with ALIASES.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = list(reader)

    existing = {(r["球队ID"], r["来源"], r["来源球队ID"], r["名称"]) for r in rows}
    to_add = [
        # 英冠 4 队：补 PitchAPI ID + 5Dollar 简称
        ("ESPN-335", "PitchAPI", "t_0RFPlh", "Huddersfield Town", "M2 PitchAPI 桥接补全"),
        ("ESPN-335", "5Dollar", "", "Huddersfield", "M2 5Dollar 简称补全"),
        ("ESPN-307", "PitchAPI", "t_11QrIs", "Plymouth Argyle", "M2 PitchAPI 桥接补全"),
        ("ESPN-307", "5Dollar", "", "Plymouth", "M2 5Dollar 简称补全"),
        ("ESPN-402", "PitchAPI", "t_2z8VDa", "Rotherham United", "M2 PitchAPI 桥接补全"),
        ("ESPN-402", "5Dollar", "", "Rotherham", "M2 5Dollar 简称补全"),
        ("ESPN-350", "PitchAPI", "t_3Wq4Az", "Wigan Athletic", "M2 PitchAPI 桥接补全"),
        ("ESPN-350", "5Dollar", "", "Wigan", "M2 5Dollar 简称补全"),
        # 荷甲 2 队
        ("PITCH-t_0BHTxv", "5Dollar", "", "NAC", "M2 5Dollar 简称补全"),
        ("PITCH-t_1DTYDe", "PitchAPI", "t_1DTYDe", "RKC Waalwijk", "M2 PitchAPI 桥接补全"),
        ("PITCH-t_1DTYDe", "5Dollar", "", "RKC", "M2 5Dollar 简称补全"),
        ("PITCH-t_1DTYDe", "人工确认", "", "瓦尔韦克", "M2 荷甲球队中文名"),
        # 葡超 4 队
        ("PITCH-t_1TAfIz", "5Dollar", "", "Sporting", "M2 5Dollar 简称补全"),
        ("ESPN-5309", "PitchAPI", "t_2S7UQI", "Vitória de Guimarães", "M2 PitchAPI 桥接补全"),
        ("ESPN-5309", "5Dollar", "", "Guimaraes", "M2 5Dollar 简称补全"),
        ("ESPN-5309", "人工确认", "", "吉马良斯", "M2 葡超球队中文名"),
        ("ESPN-21610", "PitchAPI", "t_4JHbKY", "Estrela da Amadora", "M2 PitchAPI 桥接补全"),
        ("ESPN-21610", "5Dollar", "", "Estrela Amadora", "M2 5Dollar 简称补全"),
        ("ESPN-21610", "人工确认", "", "阿马多拉之星", "M2 葡超球队中文名"),
        ("PITCH-t_3dYtb5", "PitchAPI", "t_3dYtb5", "AVS Futebol SAD", "M2 PitchAPI 桥接补全"),
        ("PITCH-t_3dYtb5", "5Dollar", "", "AVS", "M2 5Dollar 简称补全"),
        ("PITCH-t_3dYtb5", "人工确认", "", "AVS俱乐部", "M2 葡超球队中文名"),
    ]
    added = 0
    for tid, src, sid, name, basis in to_add:
        key = (tid, src, sid, name)
        if key not in existing:
            rows.append({"球队ID": tid, "来源": src, "来源球队ID": sid, "名称": name, "依据": basis})
            existing.add(key)
            added += 1

    if added:
        with ALIASES.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    return added


def main() -> None:
    c1 = patch_master()
    c2 = patch_aliases()
    print(f"[补全完成] 球队对照.csv 更新 {c1} 处, 球队别名.csv 新增 {c2} 条")

    # 立刻复验 build_match_spine 覆盖率
    M2 = ("英冠", "葡超", "荷甲", "德乙", "法乙")
    spine = ms.build_match_spine(db_path=DB, leagues=M2)
    piv = spine.assign(hit=spine["pitch_id"].notna() & spine["pitch_id"].astype(str).ne("")).pivot_table(
        index="league", columns="season", values="hit", aggfunc="mean"
    ) * 100
    print("\n=== 补全后 build_match_spine 对 M2 五联赛的 PitchAPI 命中率 (%) [联赛 × 赛季] ===")
    print(piv.reindex(index=list(M2)).round(1).to_string())


if __name__ == "__main__":
    main()
