"""测试 PitchAPI 赛前主裁单场抓取、去重缓存、ESPN/PitchAPI 跨源合并与线上特征红灯告警。"""
from __future__ import annotations

from datetime import date, datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ingest import sync_presnap
from model.features.v2_schedule_reader import _extract_xi, _match_lineup_snapshot, _snapshot_priority
from model.pipelines.predict_daily import _evaluate_prematch_health, _notify_prematch_health_alerts


def test_api_football_batch_referee_and_big5_lineup_fallback(monkeypatch):
    """主裁按日期批量请求；仅五大赛 ESPN 缺完整首发时补 API-Football 首发。"""
    calls = []
    ko_iso = "2099-05-01T18:00:00Z"

    fake_now = datetime(2099, 5, 1, 16, 0, tzinfo=timezone.utc)

    class _FakeDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fake_now if tz is not None else fake_now.replace(tzinfo=None)

    monkeypatch.setattr(sync_presnap, "datetime", _FakeDateTime)
    monkeypatch.setenv("API_FOOTBALL_KEY", "mock-key")

    class Response:
        def __init__(self, payload): self.payload = payload
        def raise_for_status(self): pass
        def json(self): return self.payload

    def fake_get(url, *, headers, params, timeout):
        calls.append((url, params))
        if url.endswith("/fixtures/lineups"):
            response = []
            for team_id, team_name in ((1, "Arsenal"), (2, "Chelsea")):
                response.append({"team": {"id": team_id, "name": team_name}, "startXI": [
                    {"player": {"id": i + team_id * 100, "name": f"Player {i}", "number": i, "pos": "G" if i == 0 else "D"}}
                    for i in range(11)
                ]})
            return Response({"response": response})
        if params["date"] == "2099-05-01":
            return Response({"response": [
                {"league": {"id": 39}, "fixture": {"id": 1001, "date": ko_iso, "referee": "Michael Oliver"},
                 "teams": {"home": {"name": "Arsenal"}, "away": {"name": "Chelsea"}}},
                {"league": {"id": 40}, "fixture": {"id": 1002, "date": ko_iso, "referee": "Championship Ref"},
                 "teams": {"home": {"name": "Leeds"}, "away": {"name": "Norwich"}}},
            ]})
        return Response({"response": []})

    monkeypatch.setattr(sync_presnap.requests, "get", fake_get)
    rows, warnings = sync_presnap._fetch_api_football_data(espn_rows=[])
    assert warnings == []
    assert len(rows) == 2 and all(row[0] == "API-Football" for row in rows)
    payload = json.loads(next(row[6] for row in rows if row[3] == "1001"))
    assert payload["referee"] == "Michael Oliver"
    assert payload["home"]["confirmed"] and len(payload["home"]["starters"]) == 11
    assert sum(url.endswith("/fixtures/lineups") for url, _ in calls) == 1
    assert json.loads(next(row[6] for row in rows if row[3] == "1002"))["referee"] == "Championship Ref"


def test_api_football_missing_key_is_non_blocking_and_does_not_request(monkeypatch):
    monkeypatch.delenv("API_FOOTBALL_KEY", raising=False)
    monkeypatch.setattr(sync_presnap.requests, "get", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected request")))
    rows, warnings = sync_presnap._fetch_api_football_data()
    assert rows == []
    assert len(warnings) == 1 and "API_FOOTBALL_KEY" in warnings[0]


def test_match_lineup_snapshot_merges_pitch_referee_into_espn_confirmed():
    """ESPN 确认首发优先级高于 PitchAPI，但缺少 referee 时必须合并同场 PitchAPI 的主裁。"""
    ko = datetime(2026, 12, 13, 19, 0, tzinfo=timezone.utc)
    snaps = [
        {
            "id": 1,
            "source": "PitchAPI",
            "league": "英超",
            "home": "阿森纳",
            "away": "切尔西",
            "kickoff_dt": ko,
            "collected_at": "2026-12-13T17:30:00+00:00",
            "payload": {
                "home": {"confirmed": False, "starters": [{"name": "A"}] * 11},
                "away": {"confirmed": False, "starters": [{"name": "B"}] * 11},
                "referee": "Michael Oliver",
            },
        },
        {
            "id": 2,
            "source": "ESPN",
            "league": "英超",
            "home": "阿森纳",
            "away": "切尔西",
            "kickoff_dt": ko,
            "collected_at": "2026-12-13T18:15:00+00:00",
            "payload": {
                "home": {"confirmed": True, "starters": [{"name": "A"}] * 11},
                "away": {"confirmed": True, "starters": [{"name": "B"}] * 11},
                "referee": "",
            },
        },
    ]
    picked = _match_lineup_snapshot(snaps, "英超", ko, "阿森纳", "切尔西")
    assert picked is not None
    assert picked["source"] == "ESPN"
    assert picked["payload"]["referee"] == "Michael Oliver"
    # 不污染原快照 dict
    assert snaps[1]["payload"]["referee"] == ""


def test_api_football_referee_snapshot_cannot_replace_confirmed_lineup():
    ko = datetime(2026, 12, 13, 19, 0, tzinfo=timezone.utc)
    confirmed = {"source": "ESPN", "collected_at": "2026-12-13T18:00:00Z",
                 "collected_dt": datetime(2026, 12, 13, 18, tzinfo=timezone.utc),
                 "payload": {"home": {"confirmed": True, "starters": [{"name": "x"}] * 11},
                             "away": {"confirmed": True, "starters": [{"name": "y"}] * 11}}}
    referee_only = {"source": "API-Football", "collected_at": "2026-12-13T18:30:00Z",
                    "collected_dt": datetime(2026, 12, 13, 18, 30, tzinfo=timezone.utc),
                    "payload": {"referee": "Referee", "home_team": {"name": "A"}, "away_team": {"name": "B"}}}
    assert _snapshot_priority(confirmed) > _snapshot_priority(referee_only)


def test_api_football_raw_player_id_uses_internal_name_mapping():
    state = {"player_name_to_pid": {"Arsenal": {"john smith": "internal-1"}},
             "player_shirt_to_pid": {}, "player_stats_hist": {}}
    xi = {"confirmed": True, "starters": [{"player_id": "api-998", "name": "John Smith", "shirt_number": "9", "position_id": 1}]}
    _, players, _ = _extract_xi(xi, "Arsenal", state, trust_raw_id=False)
    assert players == [("internal-1", False)]


def test_prematch_health_alerts_detect_referee_lineup_skew_and_dedup(monkeypatch, tmp_path):
    """裁判掉 0%、临场首发缺失、牌盘水位僵死均应触发红灯，且同日同异常只发一次邮件。"""
    playable = [
        {"league": "英超", "home": "A", "away": "B", "ref_name": "", "lineup_status": "predicted"},
        {"league": "西甲", "home": "C", "away": "D", "ref_name": "", "lineup_status": "formation_only"},
    ]
    scored = pd.DataFrame({
        "mcat": ["card"] * 12,
        "price_origin": ["observed"] * 12,
        "mkt_water_skew": [0.0] * 12,
    })
    alerts = _evaluate_prematch_health(playable, scored, "live")
    assert any("主裁命中为 0%" in a for a in alerts)
    assert any("确认首发覆盖不足" in a for a in alerts)
    assert any("水位偏斜疑似僵死" in a for a in alerts)

    sent = []
    import app.cloud_scheduler as sched
    monkeypatch.setattr(sched, "load_env", lambda: None)
    monkeypatch.setattr(sched, "send_alert_email", lambda subject, body: sent.append((subject, body)) or True)

    state_file = tmp_path / "alerts.json"
    _notify_prematch_health_alerts(playable, scored, "live", date(2026, 12, 14), record=True, state_path=state_file)
    _notify_prematch_health_alerts(playable, scored, "live", date(2026, 12, 14), record=True, state_path=state_file)
    assert len(sent) == 1
    assert "特征红灯" in sent[0][0]


def test_apply_antisym_skew_jitter_preserves_pair_antisymmetry():
    """引擎反对称水位抖动必须保证同 pair_id 两行之和严格不变且两个 seed 噪声独立。"""
    import numpy as np
    from model.core.v2_engine import apply_antisym_skew_jitter

    n_pairs = 500
    pids = np.repeat(np.arange(n_pairs), 2)
    base = np.random.default_rng(1).uniform(-0.04, 0.04, size=n_pairs)
    sk = np.empty(2 * n_pairs, dtype=np.float64)
    sk[0::2] = base
    sk[1::2] = -base
    df = pd.DataFrame({"pair_id": pids, "mkt_water_skew": sk})
    j42 = apply_antisym_skew_jitter(df, sigma=0.008, seed=42)
    j24 = apply_antisym_skew_jitter(df, sigma=0.008, seed=2024)
    assert np.max(np.abs(j42["mkt_water_skew"].to_numpy()[0::2] + j42["mkt_water_skew"].to_numpy()[1::2])) < 1e-12
    assert np.max(np.abs(j24["mkt_water_skew"].to_numpy()[0::2] + j24["mkt_water_skew"].to_numpy()[1::2])) < 1e-12
    assert not np.allclose(j42["mkt_water_skew"].to_numpy(), j24["mkt_water_skew"].to_numpy())

