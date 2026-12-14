"""销售日临场边界、波次时间台账与冻结结果重发契约。"""
from datetime import date, datetime, time, timedelta
import json
import sqlite3
import sys
import csv
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from app import cloud_scheduler, local_auto_refresh, publish_to_modelscope


def _make_db(path: Path, rows: list[tuple]) -> None:
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE upcoming_fixtures (league TEXT, fixture_id TEXT, kickoff_utc TEXT, home_team TEXT, away_team TEXT)")
        conn.executemany("INSERT INTO upcoming_fixtures VALUES (?, ?, ?, ?, ?)", rows)


def test_sales_day_live_window_noon_early_window_and_1900_boundary(tmp_path):
    db = tmp_path / "fixtures.sqlite3"
    _make_db(db, [
        ("意甲", "summer", "2026-03-15T10:30:00Z", "A", "B"),  # 北京时间 18:30
        ("德甲", "winter", "2026-12-03T11:30:00Z", "C", "D"),  # 19:30
        ("英超", "exact", "2026-12-03T11:00:00Z", "E", "F"),  # 19:00
        ("英超", "noon", "2026-12-03T04:00:00Z", "G", "H"),  # 12:00
        ("西甲", "before_noon", "2026-12-03T03:59:00Z", "I", "J"),
    ])
    sales_day = date(2026, 12, 3)
    daily = cloud_scheduler.build_plan(db, sales_day, start_at=time(12))
    live = {f["fixture_id"]: job for job in daily if job["kind"] == "live" for f in job["fixtures"]}
    assert set(live) == {"winter", "exact", "noon"}
    assert live["exact"]["at"] == datetime(2026, 12, 3, 18, 40, tzinfo=cloud_scheduler.BJT)
    assert next(job for job in daily if job["kind"] == "early")["at"] == datetime(2026, 12, 3, 18, 55, tzinfo=cloud_scheduler.BJT)
    assert {f["fixture_id"] for f in cloud_scheduler.load_fixtures(db, sales_day, start_at=time(19))} == {"winter", "exact"}
    assert cloud_scheduler.sales_date(datetime(2026, 12, 3, 11, 59, tzinfo=cloud_scheduler.BJT)) == date(2026, 12, 2)
    assert cloud_scheduler.sales_date(datetime(2026, 12, 3, 12, 0, tzinfo=cloud_scheduler.BJT)) == sales_day

    summer_jobs = cloud_scheduler.build_plan(db, date(2026, 3, 15), start_at=time(12))
    summer_live = next(job for job in summer_jobs if job["kind"] == "live")
    assert summer_live["at"] == datetime(2026, 3, 15, 18, 10, tzinfo=cloud_scheduler.BJT)
    assert publish_to_modelscope.live_wave_times(db, date(2026, 3, 15))["summer"] == summer_live["at"]


def test_local_same_minute_live_precedes_settlement(tmp_path):
    db = tmp_path / "fixtures.sqlite3"
    _make_db(db, [
        ("英超", "settle", "2026-12-03T14:30:00Z", "A", "B"),  # 22:30 -> +150m at 01:00
        ("意甲", "live", "2026-12-03T17:20:00Z", "C", "D"),  # 01:20 -> T-20 at 01:00
    ])
    plan = local_auto_refresh.build_plan(db, date(2026, 12, 3))
    same_minute = [job["slot"] for job in plan if job["at"] == datetime(2026, 12, 4, 1, 0, tzinfo=cloud_scheduler.BJT)]
    assert same_minute[:2] == ["live", "settle"]


def test_1900_early_wave_does_not_replace_live_confirmed_pick(tmp_path, monkeypatch):
    day = date(2026, 12, 3)
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    db = tmp_path / "fixtures.sqlite3"
    _make_db(db, [("英超", "exact", "2026-12-03T11:00:00Z", "A", "B")])
    early_path = snapshots / f"early_{day}.csv"
    early_path.write_text("match_id,kickoff_utc\nexact,2026-12-03T11:00:00Z\n", encoding="utf-8-sig")
    live_scores = snapshots / f"live_{day}_scores.csv"
    live_scores.write_text("match_id,kickoff_utc\nexact,2026-12-03T11:00:00Z\n", encoding="utf-8-sig")

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            current = cls(2026, 12, 3, 18, 55, tzinfo=cloud_scheduler.BJT)
            return current if tz is None else current.astimezone(tz)

    monkeypatch.setattr(local_auto_refresh, "datetime", FixedDateTime)
    monkeypatch.setattr(local_auto_refresh, "SNAPSHOTS", snapshots)
    monkeypatch.setattr(local_auto_refresh, "PICKS_DIR", tmp_path / "picks")
    monkeypatch.setattr(local_auto_refresh, "DEFAULT_DB", db)
    monkeypatch.setattr(local_auto_refresh, "_check_write_access", lambda *args: None)
    monkeypatch.setattr(local_auto_refresh, "_collect_presnap", lambda *args: None)
    monkeypatch.setattr(local_auto_refresh, "_run_early_addons_best_effort", lambda *args: True)
    monkeypatch.setattr(local_auto_refresh, "_has_finished_picks", lambda *args: False)
    monkeypatch.setattr(local_auto_refresh, "send_alert_email", lambda *args: None)
    monkeypatch.setenv("SKIP_MODELSCOPE_UPLOAD", "true")

    def fake_run(command, timeout):
        if "--csv-out" in command:
            output = Path(command[command.index("--csv-out") + 1])
            with output.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["match_id", "kickoff_utc"])
                writer.writeheader()
                writer.writerow({"match_id": "exact", "kickoff_utc": "2026-12-03T11:00:00Z"})

    monkeypatch.setattr(local_auto_refresh, "run_command", fake_run)
    local_auto_refresh.run_refresh("early", day)
    assert "exact,2026-12-03T11:00:00Z" not in early_path.read_text(encoding="utf-8-sig")


def test_private_wave_receipt_records_feed_and_publish_segments(tmp_path, monkeypatch):
    day = date(2026, 12, 3)
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    status_path = snapshots / f"run_status_{day}.json"
    status_path.write_text(json.dumps({"live": {"status": "success", "wave_receipt": {
        "scheduled_at_utc": "2026-12-03T10:40:00+00:00",
        "started_at_utc": "2026-12-03T10:40:08+00:00",
        "presnap_done_at_utc": "2026-12-03T10:41:00+00:00",
        "predict_done_at_utc": "2026-12-03T10:42:30+00:00",
    }}}, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(publish_to_modelscope, "SNAPSHOTS", snapshots)
    publish_to_modelscope._record_wave_timing(day, "live", "feed_built_at_utc")
    publish_to_modelscope._record_wave_timing(day, "live", "published_at_utc")
    status = json.loads(status_path.read_text(encoding="utf-8"))["live"]["wave_receipt"]
    for key in ("scheduled_at_utc", "started_at_utc", "presnap_done_at_utc", "predict_done_at_utc", "feed_built_at_utc", "published_at_utc"):
        assert datetime.fromisoformat(status[key]).utcoffset() == timedelta(0)
    assert status["feed_built_seconds"] >= 0
    assert status["publish_seconds"] >= 0
    assert "wave_receipt" not in json.loads((snapshots / f"run_status_{day}.json").read_text(encoding="utf-8"))


def test_pending_publish_reuses_existing_wave_snapshot(tmp_path, monkeypatch):
    day = date(2026, 12, 3)
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    snapshot = snapshots / f"live_{day}.csv"
    original = "match_id,kickoff_utc\n1,2026-12-03T11:00:00Z\n"
    snapshot.write_text(original, encoding="utf-8-sig")
    status_path = snapshots / f"run_status_{day}.json"
    status_path.write_text(json.dumps({"live": {
        "status": "failed", "pending_publish": True,
        "pending_publish_wave": "2026-12-03T11:00:00+00:00",
        "wave_receipt": {"scheduled_at_utc": "2026-12-03T10:40:00+00:00"},
    }}), encoding="utf-8")
    calls = []
    monkeypatch.setattr(local_auto_refresh, "SNAPSHOTS", snapshots)
    monkeypatch.setattr(local_auto_refresh, "PICKS_DIR", tmp_path / "picks")
    monkeypatch.setattr(local_auto_refresh, "DEFAULT_DB", tmp_path / "missing.sqlite3")
    monkeypatch.setattr(local_auto_refresh, "_check_write_access", lambda *args: None)
    monkeypatch.setattr(local_auto_refresh, "live_wave_times", lambda *args: {})
    monkeypatch.setattr(local_auto_refresh, "run_command", lambda command, timeout: calls.append(command))
    monkeypatch.setenv("SKIP_MODELSCOPE_UPLOAD", "true")
    local_auto_refresh.run_refresh("live", day)
    assert len(calls) == 1 and "--slot" in calls[0] and "live" in calls[0]
    assert "--csv-out" not in calls[0]
    assert snapshot.read_text(encoding="utf-8-sig") == original
