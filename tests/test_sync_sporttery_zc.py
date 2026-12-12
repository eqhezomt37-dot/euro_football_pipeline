"""体彩官网传统足彩在售期次与官方开奖奖金同步离线单测。"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

from ingest import sync_sporttery_zc as mod


def _sample_onsale_payload(draw_num: str = "26182", sale_end: str = "2026-12-11 22:00:00") -> dict:
    return {
        "errorCode": "0",
        "success": True,
        "value": {
            "sfclist": ["26182", "26183"],
            "sfcMatch": {
                "lotteryDrawNum": draw_num,
                "lotterySaleBegintime": "2026-12-08 20:00:00",
                "lotterySaleEndtime": sale_end,
                "estimateDrawTime": "2026-12-13",
                "matchList": [
                    {
                        "matchNum": i,
                        "matchName": "英超" if i <= 7 else "欧冠",
                        "startTime": "2026-12-12",
                        "masterTeamName": f"主{i}",
                        "masterTeamAllName": f"主队{i}",
                        "guestTeamName": f"客{i}",
                        "guestTeamAllName": f"客队{i}",
                        "h": "1.80",
                        "d": "3.40",
                        "a": "4.20",
                        "infohubMatchId": 2000 + i,
                    }
                    for i in range(1, 15)
                ],
            },
        },
    }


def _sample_draw_payload(draw_num: str = "26179", with_prizes: bool = True) -> dict:
    prizes = (
        [
            {"awardType": 0, "group": "10", "prizeLevel": "一等奖", "stakeCount": "7", "stakeAmount": "1,310,816"},
            {"awardType": 0, "group": "20", "prizeLevel": "二等奖", "stakeCount": "280", "stakeAmount": "14,044"},
            {"awardType": 0, "group": "1010", "prizeLevel": "任选9场", "stakeCount": "1,581", "stakeAmount": "7,484"},
            {"awardType": 1, "group": "1010", "prizeLevel": "任选9场派奖", "stakeCount": "1,581", "stakeAmount": "999"},
        ]
        if with_prizes
        else []
    )
    return {
        "errorCode": "0",
        "success": True,
        "value": {
            "lotteryDrawNum": draw_num,
            "lotteryDrawTime": "2026-12-07",
            "lotterySaleBeginTime": "2026-12-03 20:00:00",
            "lotterySaleEndtime": "2026-12-05 22:00:00",
            "lotteryDrawResult": "3 1 0 3 1 0 3 1 0 3 1 0 3 1",
            "totalSaleAmount": "21,000,000",
            "poolBalanceAfterdraw": "5,000,000.5",
            "totalSaleAmountRj": "15,200,000",
            "poolBalanceAfterdrawRj": "0",
            "isDelay": 0,
            "prizeLevelList": prizes,
            "matchList": [
                {
                    "matchNum": i,
                    "matchName": "英超",
                    "startTime": "2026-12-06",
                    "masterTeamName": f"主{i}",
                    "masterTeamAllName": f"主队{i}",
                    "guestTeamName": f"客{i}",
                    "guestTeamAllName": f"客队{i}",
                    "result": ("3", "1", "0")[(i - 1) % 3],
                    "czHalfScore": "1:0",
                    "czScore": "2:1",
                    "infohubMatchId": 3000 + i,
                }
                for i in range(1, 15)
            ],
        },
    }


def test_parse_and_save_onsale_and_draw_idempotent(tmp_path):
    db_path = tmp_path / "lottery.sqlite3"
    json_path = tmp_path / "latest.json"

    iss = mod.parse_onsale_issue(_sample_onsale_payload(), "2026-12-11 12:05:00")
    assert iss is not None
    assert iss["draw_num"] == "26182"
    assert iss["sale_end_time"] == "2026-12-11 22:00:00"
    assert len(iss["matches"]) == 14
    assert iss["matches"][0]["ref_h"] == 1.80

    det = mod.parse_draw_detail(_sample_draw_payload("26179", with_prizes=True), "2026-12-11 10:00:00")
    assert det is not None
    assert det["prizes_published"] is True
    assert det["sfc_first_amount"] == 1310816.0
    assert det["sfc_second_amount"] == 14044.0
    # 必须只取基础奖金（awardType == 0），不被派奖覆盖。
    assert det["rj9_amount"] == 7484.0
    assert det["rj9_count"] == 1581
    assert det["matches"][0]["home_goals"] == 2
    assert det["matches"][0]["away_goals"] == 1

    det_pending = mod.parse_draw_detail(_sample_draw_payload("26181", with_prizes=False), "2026-12-11 10:00:00")
    assert det_pending is not None
    assert det_pending["prizes_published"] is False

    conn = sqlite3.connect(str(db_path))
    try:
        mod.save_onsale_issues(conn, [iss, iss])
        mod.save_draw_details(conn, [det, det])
        assert conn.execute("SELECT COUNT(*) FROM zc_onsale_issues").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM zc_onsale_matches").fetchone()[0] == 14
        assert conn.execute("SELECT COUNT(*) FROM zc_issues").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM zc_issue_matches").fetchone()[0] == 14
        rj9_amt = conn.execute("SELECT rj9_amount FROM zc_issues WHERE draw_num='26179'").fetchone()[0]
        assert rj9_amt == 7484.0
    finally:
        conn.close()

    mod.write_latest_summary(json_path, fetched_at_bjt="2026-12-11 12:05:00", onsale=[iss], draws=[det])
    written = json.loads(json_path.read_text(encoding="utf-8"))
    assert written["onsale_issues"][0]["sale_end_time"] == "2026-12-11 22:00:00"
    assert written["recent_draws"][0]["rj9_amount"] == 7484.0


def test_best_effort_returns_zero_on_network_error(monkeypatch, tmp_path):
    def _boom(*args, **kwargs):
        raise RuntimeError("network down")

    monkeypatch.setattr(mod, "fetch_onsale_issues", _boom)
    rc = mod.main(["--mode", "onsale", "--db", str(tmp_path / "l.sqlite3"), "--json-out", str(tmp_path / "o.json"), "--best-effort"])
    assert rc == 0

def test_numeric_away_win_is_not_pending():
    payload = _sample_draw_payload()
    payload["value"]["matchList"][0]["result"] = 0
    assert mod.parse_draw_detail(payload, "2026-12-12")["matches"][0]["result"] == "0"
