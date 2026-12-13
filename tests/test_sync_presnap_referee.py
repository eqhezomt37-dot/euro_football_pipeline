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
from model.features.v2_schedule_reader import _match_lineup_snapshot
from model.pipelines.predict_daily import _evaluate_prematch_health, _notify_prematch_health_alerts


def test_sync_presnap_fetches_single_match_referee_and_caches(monkeypatch):
    """列表与阵容接口缺主裁时应调一次 /matches/{id} 补全；已有缓存场次不得重复请求。"""
    calls = []
    ko_iso = "2099-05-01T18:00:00Z"

    def fake_pitch_get(path, key, params=None, timeout=None, getter=None):
        calls.append(path)
        if path.endswith("/matches"):
            return {
                "data": {
                    "matches": [
                        {
                            "id": 1001,
                            "time_utc": ko_iso,
                            "home_team": {"id": 1, "name": "Arsenal"},
                            "away_team": {"id": 2, "name": "Chelsea"},
                        },
                        {
                            "id": 1002,
                            "time_utc": ko_iso,
                            "home_team": {"id": 3, "name": "Liverpool"},
                            "away_team": {"id": 4, "name": "Everton"},
                        },
                    ]
                }
            }, None
        if path == "/matches/1001/lineups":
            return {
                "data": {
                    "match_id": 1001,
                    "home_team": {"id": 1, "name": "Arsenal"},
                    "away_team": {"id": 2, "name": "Chelsea"},
                    "home": {"starters": [{"name": "A"}]},
                    "away": {"starters": [{"name": "B"}]},
                }
            }, None
        if path == "/matches/1002/lineups":
            return {
                "data": {
                    "match_id": 1002,
                    "home_team": {"id": 3, "name": "Liverpool"},
                    "away_team": {"id": 4, "name": "Everton"},
                    "home": {"starters": [{"name": "C"}]},
                    "away": {"starters": [{"name": "D"}]},
                }
            }, None
        if path == "/matches/1001":
            return {"data": {"id": 1001, "referee": "Michael Oliver"}}, None
        raise AssertionError(f"意外重复调用接口: {path}")

    monkeypatch.setenv("PITCHAPI_KEY", "test-key")
    monkeypatch.setattr(sync_presnap, "PITCH_LEAGUES", {"英超": 1})
    monkeypatch.setattr(sync_presnap, "SECONDARY", {})
    monkeypatch.setattr(sync_presnap, "pitch_get", fake_pitch_get)
    # 将“当前时间”锚定在开赛前 2 小时，确保进入 48 小时赛前窗口。
    fake_now = datetime(2099, 5, 1, 16, 0, tzinfo=timezone.utc)

    class _FakeDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fake_now if tz is not None else fake_now.replace(tzinfo=None)

    monkeypatch.setattr(sync_presnap, "datetime", _FakeDateTime)

    rows, failures = sync_presnap._fetch_lineups_data(
        espn_rows=[],
        known_refs={"1002": "Anthony Taylor"},
    )
    assert failures == []
    assert len(rows) == 2
    by_fid = {str(r[3]): json.loads(r[6]) for r in rows}
    assert by_fid["1001"]["referee"] == "Michael Oliver"
    assert by_fid["1002"]["referee"] == "Anthony Taylor"
    assert "/matches/1001" in calls
    assert "/matches/1002" not in calls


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

