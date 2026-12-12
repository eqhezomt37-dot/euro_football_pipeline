"""体彩官网在售竞彩实时盘口采集脚本单测（离线隔离，不触网、不碰主库）。"""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

from ingest.sync_sporttery_onsale import parse_onsale_payload, save_onsale_snapshot


def test_parse_and_save_onsale_snapshot(tmp_path: Path) -> None:
    payload = {
        "value": {
            "matchInfoList": [
                {
                    "businessDate": "2026-12-10",
                    "subMatchList": [
                        {
                            "matchId": 2043342,
                            "matchNumStr": "周四002",
                            "matchDate": "2026-12-10",
                            "matchTime": "01:45:00",
                            "leagueAbbName": "英超",
                            "leagueAllName": "英格兰超级联赛",
                            "homeTeamAbbName": "阿森纳",
                            "awayTeamAbbName": "切尔西",
                            "homeTeamAllName": "阿森纳足球俱乐部",
                            "awayTeamAllName": "切尔西足球俱乐部",
                            "homeRank": "1",
                            "awayRank": "4",
                            "sellStatus": "Selling",
                            "had": {"h": "1.75", "d": "3.45", "a": "3.90"},
                            "hhad": {"goalLine": "-1", "h": "3.20", "d": "3.50", "a": "1.88"},
                            "ttg": {
                                "s0": "11.00", "s1": "4.80", "s2": "3.40", "s3": "3.60",
                                "s4": "5.20", "s5": "9.50", "s6": "18.00", "s7": "28.00",
                            },
                            "hafu": {"hh": "2.65"},
                            "crs": {"s01s00": "6.50"},
                            "vote": {"had": {"h": "62%", "d": "20%", "a": "18%"}},
                            "poolList": [
                                {"poolCode": "HAD", "bettingSingle": 1, "poolStatus": "Selling"},
                                {"poolCode": "HHAD", "bettingSingle": 0, "poolStatus": "Selling"},
                                {"poolCode": "TTG", "bettingSingle": 1, "poolStatus": "Selling"},
                            ],
                        }
                    ],
                }
            ]
        }
    }

    records = parse_onsale_payload(payload, "2026-12-10 18:55:00")
    assert len(records) == 1
    r = records[0]
    assert r["match_id"] == 2043342
    assert r["home_team_all"] == "阿森纳足球俱乐部"
    assert r["away_team_all"] == "切尔西足球俱乐部"
    assert r["had_h"] == 1.75
    assert r["hhad_goal_line"] == "-1"
    assert r["ttg_s2"] == 3.40
    assert r["single_had"] == 1
    assert r["single_hhad"] == 0
    assert r["single_ttg"] == 1

    db_path = tmp_path / "jingcai_lottery.sqlite3"
    json_path = tmp_path / "sporttery_onsale_latest.json"
    saved = save_onsale_snapshot(
        records,
        db_path=db_path,
        latest_json_path=json_path,
        snapshot_time_bjt="2026-12-10 18:55:00",
    )
    assert saved == 1

    conn = sqlite3.connect(str(db_path))
    row = conn.execute(
        "SELECT match_id, league_abbr, home_team_all, away_team_all, had_h, ttg_s2, single_had, single_ttg, vote_json "
        "FROM jc_onsale_snapshots"
    ).fetchone()
    conn.close()
    assert row[:8] == (2043342, "英超", "阿森纳足球俱乐部", "切尔西足球俱乐部", 1.75, 3.40, 1, 1)
    assert "62%" in row[8]

    latest = json.loads(json_path.read_text(encoding="utf-8"))
    assert latest["count"] == 1
    assert latest["matches"][0]["match_num_str"] == "周四002"
