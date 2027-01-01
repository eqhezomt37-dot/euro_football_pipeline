"""云端调度规划、幂等与在线备份的离线契约测试。"""
from datetime import date, datetime
import json
import sqlite3
import sys

import pytest

from app import cloud_scheduler as scheduler


def make_db(path, rows):
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE upcoming_fixtures (league TEXT, fixture_id TEXT, kickoff_utc TEXT, home_team TEXT, away_team TEXT, fetched_at TEXT)")
    conn.executemany("INSERT INTO upcoming_fixtures VALUES (?, ?, ?, ?, ?, 'test')", rows)
    conn.commit()
    conn.close()


def test_sales_window_and_wave_grouping_filters_out_of_window_and_other_leagues(tmp_path):
    db_path = tmp_path / "fixtures.sqlite3"
    make_db(db_path, [
        ("英超", "1", "2026-12-03T14:00:00Z", "A", "B"),  # 22:00
        ("西甲", "2", "2026-12-03T14:10:00Z", "C", "D"),  # 22:10，同波
        ("意甲", "3", "2026-12-03T19:00:00Z", "E", "F"),  # 次日 03:00
        ("德乙", "4", "2026-12-03T05:00:00Z", "G", "H"),  # 13:00，窗口外
        ("法甲", "5", "2026-12-03T09:00:00Z", "I", "J"),  # 17:00，窗口外
    ])
    plan = scheduler.build_plan(db_path, date(2026, 12, 3))
    early_job = next(job for job in plan if job["kind"] == "early")
    assert early_job["at"].strftime("%H:%M") == "18:55"
    waves = [job for job in plan if job["kind"] == "live"]
    assert [(job["at"].strftime("%H:%M"), len(job["fixtures"])) for job in waves] == [("21:40", 1), ("21:50", 1), ("02:40", 1)]
    assert scheduler.sales_date(datetime(2026, 12, 4, 3, tzinfo=scheduler.BJT)) == date(2026, 12, 3)
    assert scheduler.sales_date(datetime(2026, 12, 4, 12, tzinfo=scheduler.BJT)) == date(2026, 12, 4)


def test_zc_scan_plan_keeps_three_sorted_sales_day_scans(tmp_path):
    db_path = tmp_path / "fixtures.sqlite3"
    make_db(db_path, [])
    jobs = scheduler.build_plan(db_path, date(2026, 12, 3))
    scans = [job for job in jobs if job["kind"] == "zc_scan"]
    assert [(job["job_key"], job["at"].strftime("%H:%M")) for job in scans] == [
        ("zc_scan:2026-12-03", "12:05"),
        ("zc_scan:2026-12-03:1405", "14:05"),
        ("zc_scan:2026-12-03:1805", "18:05"),
    ]
    assert jobs == sorted(jobs, key=lambda job: (job["at"], job["kind"] != "zc_predict", job["kind"]))


def test_upstream_retries_return_per_item_summary(monkeypatch, tmp_path):
    monkeypatch.setattr(scheduler, "ROOT", tmp_path)
    ckpt = tmp_path / "model" / "artifacts" / "cache" / "builder_ckpt" / "big5_v3_dataset_state.joblib"
    ckpt.parent.mkdir(parents=True)
    ckpt.touch()
    db = tmp_path / "db.sqlite3"
    db.touch()
    monkeypatch.setenv("CLOUD_DB_PATH", str(db))
    monkeypatch.setenv("CLOUD_UPSTREAM_MAX_RETRIES", "2")
    monkeypatch.setenv("CLOUD_UPSTREAM_RETRY_DELAY_SEC", "0")
    monkeypatch.setattr(scheduler, "build_subprocess_env", lambda: {})
    counts = {}

    def run_once(command, **kwargs):
        name = command[2] if len(command) > 2 else "cache"
        counts[name] = counts.get(name, 0) + 1
        if counts[name] == 1:
            raise RuntimeError("temporary")

    monkeypatch.setattr(scheduler.subprocess, "run", run_once)
    summary = scheduler._refresh_upstream_context_tables()
    assert len(summary) == 6
    assert all(item["status"] == "success" and item["attempts"] == 2 for item in summary.values())


def test_upstream_missing_checkpoint_is_skipped(monkeypatch, tmp_path):
    monkeypatch.setattr(scheduler, "ROOT", tmp_path)
    monkeypatch.setattr(scheduler, "build_subprocess_env", lambda: {})
    monkeypatch.setattr(scheduler.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setenv("CLOUD_UPSTREAM_RETRY_DELAY_SEC", "0")
    summary = scheduler._refresh_upstream_context_tables()
    assert summary["V3检查点增量推进"]["status"] == "skipped"
    assert summary["V3上下文缓存预热"]["status"] == "skipped"


def test_backup_stays_success_and_records_upstream_failures(tmp_path, monkeypatch):
    db = tmp_path / "main.sqlite3"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE sample (value TEXT)")
    state_path = tmp_path / "cloud_scheduler_state.json"
    job = {"job_key": "backup:2026-12-03", "kind": "backup"}
    summary = {"ESPN上下文": {"status": "failed", "attempts": 2, "error": "RuntimeError: down"}}
    monkeypatch.setattr(scheduler, "_refresh_upstream_context_tables", lambda: summary)
    monkeypatch.setattr(scheduler.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(scheduler, "build_subprocess_env", lambda: {})
    sent = []
    monkeypatch.setattr(scheduler, "send_alert_email", lambda subject, body: sent.append((subject, body)) or True)
    result = scheduler.run_job(job, date(2026, 12, 3), db, tmp_path / "backups", state_path,
                               tmp_path / "lock", now=datetime(2026, 12, 4, 8, tzinfo=scheduler.BJT))
    saved = json.loads(state_path.read_text(encoding="utf-8"))["jobs"][job["job_key"]]
    assert result == "success" and saved["status"] == "success"
    assert saved["upstream_failed"] is True and saved["upstream"] == summary
    assert len(sent) == 1 and "ESPN上下文" in sent[0][1] and "2 次" in sent[0][1]


def test_dry_run_prints_plan_without_state_write(tmp_path, monkeypatch, capsys):
    db_path = tmp_path / "empty.sqlite3"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE upcoming_fixtures (league TEXT, fixture_id TEXT, kickoff_utc TEXT, home_team TEXT, away_team TEXT, fetched_at TEXT)")
    conn.execute("INSERT INTO upcoming_fixtures VALUES ('英超', '1', '2026-12-03T14:00:00Z', 'A', 'B', 'test')")
    conn.commit()
    conn.close()
    state_path = tmp_path / "state.json"
    monkeypatch.setenv("CLOUD_DB_PATH", str(db_path))
    monkeypatch.setenv("CLOUD_STATE_PATH", str(state_path))
    assert scheduler.main(["--dry-run", "--date", "2026-12-03"]) == 0
    output = capsys.readouterr().out
    assert "early" in output and "live" in output and "backup" in output
    assert not state_path.exists()


def test_file_lock_and_success_state_prevent_duplicate_job(tmp_path, monkeypatch):
    lock_path = tmp_path / "scheduler.lock"
    with scheduler.file_lock(lock_path) as acquired:
        assert acquired
        with scheduler.file_lock(lock_path) as nested:
            assert not nested
    state_path = tmp_path / "state.json"
    monkeypatch.setattr(scheduler.subprocess, "run", lambda *args, **kwargs: None)
    job = {"job_key": "early:2026-12-03", "kind": "early"}
    paths = (tmp_path / "db.sqlite3", tmp_path / "backups", state_path, lock_path)
    assert scheduler.run_job(job, date(2026, 12, 3), *paths) == "success"
    assert scheduler.run_job(job, date(2026, 12, 3), *paths) == "skipped"
    assert json.loads(state_path.read_text(encoding="utf-8"))["jobs"][job["job_key"]]["status"] == "success"


def test_failed_job_cooldown_retry_limit_and_exhaustion(tmp_path, monkeypatch):
    monkeypatch.setenv("CLOUD_RETRY_COOLDOWN_SEC", "300")
    monkeypatch.setenv("CLOUD_MAX_RETRIES", "2")
    monkeypatch.setattr(scheduler.subprocess, "run", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("failed")))
    job = {"job_key": "early:2026-12-03", "kind": "early"}
    state_path, lock_path = tmp_path / "state.json", tmp_path / "scheduler.lock"
    paths = (tmp_path / "db.sqlite3", tmp_path / "backups", state_path, lock_path)
    first_try = datetime(2026, 12, 3, 19, tzinfo=scheduler.BJT)
    try:
        scheduler.run_job(job, date(2026, 12, 3), *paths, now=first_try)
    except RuntimeError:
        pass
    else:
        raise AssertionError("失败任务应保留原异常")
    assert scheduler.run_job(job, date(2026, 12, 3), *paths, now=first_try + scheduler.timedelta(minutes=4)) == "cooldown"
    try:
        scheduler.run_job(job, date(2026, 12, 3), *paths, now=first_try + scheduler.timedelta(minutes=5))
    except RuntimeError:
        pass
    else:
        raise AssertionError("冷却结束后应允许重试")
    assert scheduler.run_job(job, date(2026, 12, 3), *paths, now=first_try + scheduler.timedelta(minutes=10)) == "exhausted"
    failed = json.loads(state_path.read_text(encoding="utf-8"))["jobs"][job["job_key"]]
    assert failed["attempts"] == 2
    assert failed["error"] == "failed"


def test_schedule_overview_reports_live_waves_and_empty_schedules(tmp_path):
    db_path = tmp_path / "fixtures.sqlite3"
    make_db(db_path, [
        ("英超", "1", "2026-12-03T14:00:00Z", "A", "B"),
        ("西甲", "2", "2026-12-03T14:10:00Z", "C", "D"),
        ("意甲", "3", "2026-12-03T19:00:00Z", "E", "F"),
    ])
    overview = scheduler.schedule_overview(
        db_path, date(2026, 12, 3), now=datetime(2026, 12, 3, 22, tzinfo=scheduler.BJT),
    )
    assert overview == {
        "sales_date": "2026-12-03",
        "fixture_count": 3,
        "early_at_bjt": "2026-12-03T19:00:00+08:00",
        "live_waves_total": 3,
        "live_waves_past": 2,
        "live_waves": [
            {"at_bjt": "2026-12-03T21:40:00+08:00", "kickoff_bjt": "2026-12-03T22:00:00+08:00",
             "fixture_count": 1, "leagues": ["英超"], "sample_matchup": "A vs B"},
            {"at_bjt": "2026-12-03T21:50:00+08:00", "kickoff_bjt": "2026-12-03T22:10:00+08:00",
             "fixture_count": 1, "leagues": ["西甲"], "sample_matchup": "C vs D"},
            {"at_bjt": "2026-12-04T02:40:00+08:00", "kickoff_bjt": "2026-12-04T03:00:00+08:00",
             "fixture_count": 1, "leagues": ["意甲"], "sample_matchup": "E vs F"},
        ],
    }
    empty_db = tmp_path / "empty.sqlite3"
    make_db(empty_db, [])
    empty = scheduler.schedule_overview(empty_db, date(2026, 12, 3))
    assert empty["fixture_count"] == empty["live_waves_total"] == empty["live_waves_past"] == 0
    assert empty["live_waves"] == []
    assert scheduler.schedule_overview(tmp_path / "missing.sqlite3", date(2026, 12, 3)) == {
        "sales_date": "2026-12-03", "fixture_count": 0,
        "early_at_bjt": "2026-12-03T19:00:00+08:00", "live_waves_total": 0,
        "live_waves_past": 0, "live_waves": [],
    }


def test_settle_job_tracks_last_kickoff_plus_three_hours_and_skips_empty(tmp_path, monkeypatch):
    db_path = tmp_path / "fixtures.sqlite3"
    make_db(db_path, [
        ("英超", "1", "2026-12-03T14:00:00Z", "A", "B"),
        ("西甲", "2", "2026-12-03T19:00:00Z", "C", "D"),
    ])
    jobs = scheduler.build_plan(db_path, date(2026, 12, 3))
    settle = next(job for job in jobs if job["kind"] == "settle")
    assert settle["job_key"] == "settle:2026-12-03"
    assert settle["at"] == datetime(2026, 12, 4, 6, tzinfo=scheduler.BJT)
    assert [fixture["fixture_id"] for fixture in settle["fixtures"]] == ["2"]

    empty_db = tmp_path / "empty.sqlite3"
    make_db(empty_db, [])
    assert not any(job["kind"] == "settle" for job in scheduler.build_plan(empty_db, date(2026, 12, 3)))

    monkeypatch.setenv("CLOUD_SETTLE_COMMAND", '["settle", "{sales_date}", "{kickoff_bj}", "{fixture_ids}"]')
    assert scheduler.command_for("settle", date(2026, 12, 3), settle) == [
        "settle", "2026-12-03", "2026-12-04T03:00:00+08:00", "2",
    ]
    monkeypatch.delenv("CLOUD_SETTLE_COMMAND")
    assert scheduler.command_for("settle", date(2026, 12, 3), settle) == [
        sys.executable, "-B", "code/app/local_auto_refresh.py", "--once", "--slot", "settle", "--date", "2026-12-03",
    ]


def test_rescheduled_fixture_moves_t20_and_settle_plan(tmp_path):
    db_path = tmp_path / "fixtures.sqlite3"
    make_db(db_path, [
        ("英超", "man-utd", "2026-12-05T16:00:00Z", "Man Utd", "Coventry"),
    ])
    plan = scheduler.build_plan(db_path, date(2026, 12, 5))
    live = next(job for job in plan if job["kind"] == "live")
    settle = next(job for job in plan if job["kind"] == "settle")
    assert live["at"] == datetime(2026, 12, 5, 23, 40, tzinfo=scheduler.BJT)
    assert settle["at"] == datetime(2026, 12, 6, 3, 0, tzinfo=scheduler.BJT)


def test_sqlite_online_backup_integrity_and_expired_cleanup(tmp_path):
    source_path = tmp_path / "source.sqlite3"
    conn = sqlite3.connect(source_path)
    conn.execute("CREATE TABLE sample (value TEXT)")
    conn.execute("INSERT INTO sample VALUES ('完整')")
    conn.commit()
    conn.close()
    backup_dir = tmp_path / "backups"
    expired = backup_dir / "europe_football_2026-11-30.sqlite3"
    backup_dir.mkdir()
    expired.touch()
    result = scheduler.backup_database(source_path, backup_dir, keep_days=3, today=date(2026, 12, 3))
    with sqlite3.connect(result) as backup:
        assert backup.execute("SELECT value FROM sample").fetchone() == ("完整",)
    assert not expired.exists()
    assert result.exists()


@pytest.mark.parametrize("factory", ["SMTP", "SMTP_SSL"])
def test_pytest_blocks_real_smtp_before_socket(factory, monkeypatch):
    import smtplib
    import socket

    monkeypatch.setattr(socket, "create_connection", lambda *a, **kw: pytest.fail("socket reached"))
    with pytest.raises(RuntimeError, match="pytest blocked real SMTP"):
        getattr(smtplib, factory)("smtp.example.invalid", 465, local_hostname="localhost")


def test_alert_defaults_stay_disabled_after_env_load(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "ROOT", tmp_path)
    (tmp_path / ".env").write_text(
        "ALERT_SMTP_USER=bot@example.invalid\nALERT_SMTP_PASS=dummy\nALERT_EMAIL_TO=qa@example.invalid\n"
    )
    scheduler.load_env()
    monkeypatch.setattr(scheduler.smtplib, "SMTP_SSL", lambda *a, **kw: pytest.fail("SMTP reached"))
    assert not scheduler.send_alert_email("test", "test")


def test_alert_email_sent_on_first_failure_and_skips_when_unconfigured(tmp_path, monkeypatch):
    sent = []

    class FakeSMTP:
        def __init__(self, host, port, timeout=10):
            self.host, self.port = host, port

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def login(self, user, password):
            sent.append(("login", self.host, self.port, user, password))

        def send_message(self, msg):
            sent.append(("msg", msg["Subject"], msg["To"], msg.get_content()))

    def fail_job(command, *, env, stderr, **kwargs):
        assert env["CLOUD_MANAGES_FAILURE_ALERT"] == "1"
        stderr.write("保存档期快照失败：PermissionError: /tmp/snapshot.csv\n".encode())
        raise scheduler.subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(scheduler.smtplib, "SMTP_SSL", FakeSMTP, raising=False)
    monkeypatch.setattr(scheduler.subprocess, "run", fail_job)
    monkeypatch.setenv("CLOUD_MAX_RETRIES", "2")
    monkeypatch.delenv("ALERT_SMTP_USER", raising=False)
    monkeypatch.delenv("ALERT_SMTP_PASS", raising=False)
    monkeypatch.delenv("ALERT_EMAIL_TO", raising=False)

    job = {"job_key": "early:2026-12-06", "kind": "early"}
    paths = (tmp_path / "db.sqlite3", tmp_path / "backups", tmp_path / "state.json", tmp_path / "s.lock")
    try:
        scheduler.run_job(job, date(2026, 12, 6), *paths, now=datetime(2026, 12, 6, 19, tzinfo=scheduler.BJT))
    except scheduler.subprocess.CalledProcessError:
        pass
    assert sent == []

    monkeypatch.setenv("ALERT_SMTP_USER", "alerts@example.invalid")
    monkeypatch.setenv("ALERT_SMTP_PASS", "dummy_auth_code")
    monkeypatch.setenv("ALERT_EMAIL_TO", "alerts@example.invalid")
    paths2 = (tmp_path / "db.sqlite3", tmp_path / "backups", tmp_path / "state2.json", tmp_path / "s2.lock")
    try:
        scheduler.run_job(job, date(2026, 12, 6), *paths2, now=datetime(2026, 12, 6, 19, tzinfo=scheduler.BJT))
    except scheduler.subprocess.CalledProcessError:
        pass
    assert len(sent) == 2
    assert sent[0] == ("login", "smtp.qq.com", 465, "alerts@example.invalid", "dummy_auth_code")
    assert "early:2026-12-06" in sent[1][1] and "1/2" in sent[1][1]
    assert "PermissionError: /tmp/snapshot.csv" in sent[1][3]


def test_alert_email_failure_does_not_mask_job_exception(tmp_path, monkeypatch):
    def broken_smtp(*args, **kwargs):
        raise OSError("smtp unreachable")

    monkeypatch.setattr(scheduler.smtplib, "SMTP_SSL", broken_smtp, raising=False)
    monkeypatch.setattr(scheduler.subprocess, "run", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("real_error")))
    monkeypatch.setenv("ALERT_SMTP_USER", "alerts@example.invalid")
    monkeypatch.setenv("ALERT_SMTP_PASS", "dummy_auth_code")
    monkeypatch.setenv("ALERT_EMAIL_TO", "alerts@example.invalid")

    job = {"job_key": "early:2026-12-06", "kind": "early"}
    state_path = tmp_path / "state.json"
    paths = (tmp_path / "db.sqlite3", tmp_path / "backups", state_path, tmp_path / "s.lock")
    try:
        scheduler.run_job(job, date(2026, 12, 6), *paths, now=datetime(2026, 12, 6, 19, tzinfo=scheduler.BJT))
    except RuntimeError as exc:
        assert str(exc) == "real_error"
    else:
        raise AssertionError("邮件失败不应掩盖原任务异常")
    assert json.loads(state_path.read_text(encoding="utf-8"))["jobs"][job["job_key"]]["status"] == "failed"


def test_cli_test_alert_sends_mail(monkeypatch, capsys):
    called = []
    monkeypatch.setattr(scheduler, "send_alert_email", lambda subject, body: called.append((subject, body)) or True)
    assert scheduler.main(["--test-alert"]) == 0
    assert len(called) == 1 and "测试" in called[0][0]
    assert "成功" in capsys.readouterr().out



def test_custom_wave_window_and_job_expiry(tmp_path):
    db_path = tmp_path / "fixtures.sqlite3"
    make_db(db_path, [
        ("英超", "1", "2026-12-03T14:00:00Z", "A", "B"),
        ("西甲", "2", "2026-12-03T14:10:00Z", "C", "D"),
    ])
    plan = scheduler.build_plan(db_path, date(2026, 12, 3), wave_minutes=15)
    waves = [job for job in plan if job["kind"] == "live"]
    assert len(waves) == 1 and len(waves[0]["fixtures"]) == 2
    assert all("expires_at" not in job for job in plan if job["kind"] != "live")
    assert waves[0]["expires_at"] == waves[0]["fixtures"][0]["kickoff"]


def test_expired_jobs_are_not_started(tmp_path, monkeypatch):
    job = {"job_key": "early:2026-12-03", "kind": "early",
           "expires_at": datetime(2026, 12, 3, 19, 15, tzinfo=scheduler.BJT)}
    paths = (tmp_path / "db.sqlite3", tmp_path / "backups", tmp_path / "state.json", tmp_path / "lock")
    assert scheduler.run_job(job, date(2026, 12, 3), *paths,
                             now=datetime(2026, 12, 3, 19, 15, tzinfo=scheduler.BJT)) == "expired"
    assert not paths[2].exists()


def test_running_state_uses_cooldown_and_retries_crashed_attempt(tmp_path, monkeypatch):
    monkeypatch.setenv("CLOUD_RETRY_COOLDOWN_SEC", "300")
    job = {"job_key": "early:2026-12-03", "kind": "early"}
    state_path, lock_path = tmp_path / "state.json", tmp_path / "lock"
    started = datetime(2026, 12, 3, 19, tzinfo=scheduler.BJT)
    scheduler.state_write(state_path, {"jobs": {job["job_key"]: {
        "status": "running", "started_at": started.isoformat(), "attempts": 0,
    }}})
    called = []
    monkeypatch.setattr(scheduler.subprocess, "run", lambda *a, **k: called.append((a, k)))
    args = (job, date(2026, 12, 3), tmp_path / "db", tmp_path / "backups", state_path, lock_path)
    assert scheduler.run_job(*args, now=started + scheduler.timedelta(minutes=4)) == "cooldown"
    assert scheduler.run_job(*args, now=started + scheduler.timedelta(minutes=5)) == "success"
    assert called[0][1]["timeout"] == 1800


def test_early_addons_retry_is_independent_and_bounded(tmp_path):
    day = date(2026, 12, 3)
    now = datetime(2026, 12, 3, 20, tzinfo=scheduler.BJT)
    snapshots = tmp_path / "snapshots"
    scheduler.state_write(snapshots / f"run_status_{day}.json", {"early": {"status": "success"}})
    scheduler.state_write(snapshots / f"addons_status_{day}.json", {"status": "failed", "attempts": 1})
    job = scheduler.early_addons_job(snapshots, day, now)
    assert job == {"job_key": f"early_addons:{day}:compute", "kind": "early_addons", "at": now, "fixtures": []}
    assert scheduler.command_for("early_addons", day, job) == [
        sys.executable, "-B", "code/app/local_auto_refresh.py", "--once", "--slot", "early", "--date", str(day),
    ]
    scheduler.state_write(snapshots / f"addons_status_{day}.json", {"status": "missing_data", "attempts": 1})
    assert scheduler.early_addons_job(snapshots, day, now) is None
    scheduler.state_write(snapshots / f"addons_status_{day}.json", {"status": "failed", "attempts": 3})
    assert scheduler.early_addons_job(snapshots, day, now) is None
    scheduler.state_write(snapshots / f"addons_status_{day}.json", {
        "status": "pending_publish", "attempts": 3, "publish_attempts": 1,
    })
    assert scheduler.early_addons_job(snapshots, day, now)["job_key"] == f"early_addons:{day}:publish"
    scheduler.state_write(snapshots / f"addons_status_{day}.json", {
        "status": "pending_publish", "attempts": 3, "publish_attempts": 3,
    })
    assert scheduler.early_addons_job(snapshots, day, now) is None


def test_early_addons_parent_timeout_exceeds_child_timeout(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(scheduler.subprocess, "run", lambda *a, **k: called.append(k))
    job = {"job_key": "early_addons:2026-12-03", "kind": "early_addons"}
    paths = (tmp_path / "db", tmp_path / "backups", tmp_path / "state.json", tmp_path / "lock")
    assert scheduler.run_job(job, date(2026, 12, 3), *paths) == "success"
    assert called[0]["timeout"] == 600  # local 扩展推理 180 秒 + 发布 300 秒仍留有父级余量


def test_early_addons_job_passes_addons_flag(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setattr(scheduler.subprocess, "run", lambda *a, **k: captured.update(k))
    monkeypatch.setenv("CLOUD_RUN_ADDONS", "1")
    job = {"job_key": "early_addons:2026-12-03:compute", "kind": "early_addons"}
    paths = (tmp_path / "db", tmp_path / "backups", tmp_path / "state.json", tmp_path / "lock")
    assert scheduler.run_job(job, date(2026, 12, 3), *paths) == "success"
    assert captured["env"]["CLOUD_RUN_ADDONS"] == "1"


def test_settle_job_uses_bounded_timeout(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(scheduler.subprocess, "run", lambda *a, **k: called.append((a, k)))
    job = {"job_key": "settle:2026-12-03", "kind": "settle"}
    paths = (tmp_path / "db", tmp_path / "backups", tmp_path / "state.json", tmp_path / "lock")
    assert scheduler.run_job(job, date(2026, 12, 3), *paths) == "success"
    assert called[0][1]["timeout"] == 300


def test_one_job_failure_does_not_block_later_due_job(tmp_path, monkeypatch, capsys):
    jobs = [
        {"job_key": "early:2026-12-03", "kind": "early", "at": datetime(2026, 12, 3, 19, tzinfo=scheduler.BJT),
         "expires_at": datetime(2026, 12, 3, 20, 15, tzinfo=scheduler.BJT), "fixtures": []},
        {"job_key": "backup:2026-12-03", "kind": "backup", "at": datetime(2026, 12, 3, 20, tzinfo=scheduler.BJT),
         "expires_at": datetime(2026, 12, 3, 22, tzinfo=scheduler.BJT), "fixtures": []},
    ]
    outcomes = []
    def fake_run(job, *args):
        outcomes.append(job["kind"])
        if job["kind"] == "early":
            raise RuntimeError("failed")
        return "success"
    monkeypatch.setattr(scheduler, "build_plan", lambda *a, **k: jobs)
    monkeypatch.setattr(scheduler, "run_job", fake_run)
    monkeypatch.setenv("CLOUD_DB_PATH", str(tmp_path / "db"))
    monkeypatch.setenv("CLOUD_STATE_PATH", str(tmp_path / "state.json"))
    monkeypatch.setenv("CLOUD_BACKUP_DIR", str(tmp_path / "backups"))
    monkeypatch.setattr(scheduler, "datetime", type("Now", (), {"now": staticmethod(lambda tz: datetime(2026, 12, 3, 20, tzinfo=scheduler.BJT))}))
    assert scheduler.main(["--once", "--date", "2026-12-03"]) == 0
    assert outcomes == ["early", "backup"]


@pytest.mark.parametrize("cloud_manages_alert", [False, True])
def test_missing_early_output_keeps_previous_snapshot_and_records_failure(tmp_path, monkeypatch, capsys, cloud_manages_alert):
    from app import local_auto_refresh as refresh
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    existing = snapshots / "early_2026-12-03.csv"
    # 固定在有效运行窗口内，本用例只检查 CSV 丢失，超时拒绝另测。
    class EarlyClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 3, 18, 56, tzinfo=tz)
    monkeypatch.setattr(refresh, "datetime", EarlyClock)
    old_content = "match_id,kickoff_utc\nold,2026-12-03T14:00:00Z\n"
    existing.write_text(old_content, encoding="utf-8-sig")
    monkeypatch.setattr(refresh, "SNAPSHOTS", snapshots)
    monkeypatch.setattr(refresh, "run_command", lambda *args, **kwargs: None)
    sent = []
    monkeypatch.setattr(refresh, "send_alert_email", lambda *args: sent.append(args))
    monkeypatch.delenv("CLOUD_MANAGES_FAILURE_ALERT", raising=False)
    if cloud_manages_alert:
        monkeypatch.setenv("CLOUD_MANAGES_FAILURE_ALERT", "1")
    try:
        refresh.run_refresh("early", date(2026, 12, 3))
    except RuntimeError as exc:
        assert "保存档期快照失败" in str(exc)
    else:
        raise AssertionError("缺少模型输出应记录失败")
    assert existing.read_text(encoding="utf-8-sig") == old_content
    status = json.loads((snapshots / "run_status_2026-12-03.json").read_text(encoding="utf-8"))
    assert status["early"]["status"] == "failed"
    assert len(sent) == int(not cloud_manages_alert)
    assert "现役模型未生成档期 CSV" in capsys.readouterr().err


def test_checkpoint_only_command_requires_checkpoint_and_uses_exact_cli(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "ROOT", tmp_path)
    monkeypatch.setenv("CLOUD_SYNC_UPSTREAM", "1")
    checkpoint = tmp_path / "model" / "artifacts" / "cache" / "builder_ckpt" / "big5_v3_dataset_state.joblib"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    calls = []
    monkeypatch.setattr(scheduler.subprocess, "run", lambda command, **kwargs: calls.append((command, kwargs)))
    scheduler._refresh_upstream_context_tables()
    expected = [
        sys.executable, "-B", "model/features/build_big5_v2.py", "--feature-version", "v3",
        "--kappa-profile", "poisson", "--ckpt-path", str(checkpoint), "--incremental", "--ckpt-only",
    ]
    assert calls[-1][0] == expected
    assert calls[-1][1]["timeout"] == 300
    upstream_cmds = [call[0] for call in calls[:-1]]
    assert len(upstream_cmds) == 4
    assert all("code/ingest/sync_absences_tm.py" not in cmd for cmd in upstream_cmds)
    assert all("code/ingest/sync_coaches_tm.py" not in cmd for cmd in upstream_cmds)
    assert [sys.executable, "-B", "code/ingest/sync_football_data_history.py", "--current-only"] in upstream_cmds
    assert [sys.executable, "-B", "code/ingest/sync_clubelo.py", "--today"] in upstream_cmds

    checkpoint.unlink()
    calls.clear()
    scheduler._refresh_upstream_context_tables()
    assert not any("model/features/build_big5_v2.py" in call[0] for call in calls)
    assert any("code/ingest/sync_football_data_history.py" in call[0] for call in calls)
    assert any("code/ingest/sync_clubelo.py" in call[0] for call in calls)


def test_backup_at_0800_zc_t3h_buffer_and_wave_settle_recheck(tmp_path, monkeypatch):
    db_path = tmp_path / "fixtures.sqlite3"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE upcoming_fixtures (league TEXT, fixture_id TEXT, kickoff_utc TEXT, home_team TEXT, away_team TEXT, fetched_at TEXT)")
    conn.execute("CREATE TABLE fixtures (fixture_id TEXT, home_goals INTEGER, away_goals INTEGER)")
    conn.execute("INSERT INTO upcoming_fixtures VALUES ('英超', '10', '2026-12-11T12:30:00Z', 'A', 'B', 'test')")  # BJT 20:30
    conn.commit()
    conn.close()

    lot_db = tmp_path / "lottery.sqlite3"
    lconn = sqlite3.connect(lot_db)
    lconn.execute("CREATE TABLE zc_onsale_issues (draw_num TEXT PRIMARY KEY, sale_end_time TEXT)")
    lconn.execute("CREATE TABLE zc_issues (draw_num TEXT PRIMARY KEY, rj9_amount REAL, sfc_first_amount REAL, sfc_second_amount REAL)")
    # 22:00 截售 -> T-3h 为 19:00 与早盘同为 18:55 启动，优先计算传足；且次日待官宣奖金应生成 10:00/11:00 轮询
    lconn.execute("INSERT INTO zc_onsale_issues VALUES ('26182', '2026-12-11 22:00:00')")
    lconn.commit()
    lconn.close()

    plan = scheduler.build_plan(db_path, date(2026, 12, 11), lottery_db=lot_db)
    backup_job = next(j for j in plan if j["kind"] == "backup")
    assert backup_job["at"] == datetime(2026, 12, 12, 8, 0, tzinfo=scheduler.BJT)
    zc_scan = next(j for j in plan if j["kind"] == "zc_scan")
    assert zc_scan["at"] == datetime(2026, 12, 11, 12, 5, tzinfo=scheduler.BJT)
    zc_pred = next(j for j in plan if j["kind"] == "zc_predict")
    assert zc_pred["at"] == datetime(2026, 12, 11, 18, 55, tzinfo=scheduler.BJT)
    assert plan.index(zc_pred) < next(i for i, j in enumerate(plan) if j["kind"] == "early")
    zc_prizes = [j for j in plan if j["kind"] == "zc_prize"]
    assert [j["at"].strftime("%H:%M") for j in zc_prizes] == ["10:00", "11:00"]

    sw_job = next(j for j in plan if j["kind"] == "settle_wave")
    assert sw_job["at"] == datetime(2026, 12, 11, 23, 0, tzinfo=scheduler.BJT)  # 20:30 + 2.5h = 23:00

    # 模拟 23:00 首次波次结算时尚未拿到终场比分 -> 自动进入 recheck_pending，20 分钟内冷却，30 分钟后补查完赛即转 success
    monkeypatch.setattr(scheduler.subprocess, "run", lambda *a, **k: None)
    state_path, lock_path = tmp_path / "state.json", tmp_path / "s.lock"
    t0 = datetime(2026, 12, 11, 23, 0, tzinfo=scheduler.BJT)
    assert scheduler.run_job(sw_job, date(2026, 12, 11), db_path, tmp_path / "bak", state_path, lock_path, now=t0) == "recheck_pending"
    assert scheduler.run_job(sw_job, date(2026, 12, 11), db_path, tmp_path / "bak", state_path, lock_path, now=t0 + scheduler.timedelta(minutes=20)) == "cooldown"

    # 30 分钟后终场比分入库 -> 补查立即标记 success
    conn = sqlite3.connect(db_path)
    conn.execute("INSERT INTO fixtures VALUES ('10', 2, 1)")
    conn.commit()
    conn.close()
    assert scheduler.run_job(sw_job, date(2026, 12, 11), db_path, tmp_path / "bak", state_path, lock_path, now=t0 + scheduler.timedelta(minutes=30)) == "success"


def test_zc_score_independent_of_big5(tmp_path):
    ko = datetime(2026, 12, 12, 23, 30, tzinfo=scheduler.BJT)
    match = dict(fixture_id="101", kickoff_bjt=ko.isoformat())
    path = tmp_path / "zc_issue_26183.json"
    def due(minutes):
        path.write_text(json.dumps({"matches": [match]}), encoding="utf8")
        return scheduler.zc_score_job(tmp_path, ko + scheduler.timedelta(minutes=minutes))
    assert not due(110) and not due(149)
    for offset in (150, 180, 210, 240):
        assert due(offset)["kind"] == "zc_score"
        match["checked_at_bjt"] = (ko + scheduler.timedelta(minutes=offset)).isoformat()
        assert not due(offset) and not due(offset + 1)
    assert not due(241)
    assert due(510)["kind"] == "zc_score"  # 跨日 08:00 兜底
    match["result"] = "0"
    assert not due(510)


def test_live_retry_uses_short_default_cooldown_and_stops_near_kickoff(tmp_path, monkeypatch):
    monkeypatch.delenv("CLOUD_RETRY_COOLDOWN_SEC", raising=False)
    monkeypatch.delenv("CLOUD_LIVE_RETRY_COOLDOWN_SEC", raising=False)
    monkeypatch.setattr(scheduler.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("failed")))
    now = datetime(2026, 12, 3, 20, 40, tzinfo=scheduler.BJT)
    job = {"job_key": "live:test", "kind": "live", "at": now,
           "expires_at": now + scheduler.timedelta(minutes=20),
           "fixtures": [{"kickoff": now + scheduler.timedelta(minutes=20), "fixture_id": "1"}]}
    state_path, lock_path = tmp_path / "state.json", tmp_path / "lock"
    with pytest.raises(RuntimeError):
        scheduler.run_job(job, date(2026, 12, 3), tmp_path / "db", tmp_path, state_path, lock_path, now=now)
    failed = json.loads(state_path.read_text(encoding="utf-8"))["jobs"][job["job_key"]]
    assert failed["next_retry_at"] == (now + scheduler.timedelta(seconds=45)).isoformat()
    assert scheduler.run_job(job, date(2026, 12, 3), tmp_path / "db", tmp_path, state_path, lock_path,
                             now=now + scheduler.timedelta(minutes=19, seconds=59)) == "window_too_short"


def test_zc_deadline_without_frozen_is_terminal_but_frozen_allows_resend(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "ROOT", tmp_path)
    monkeypatch.setattr(scheduler.subprocess, "run", lambda *a, **k: None)
    day = date(2026, 12, 3)
    deadline = datetime(2026, 12, 3, 19, 0, tzinfo=scheduler.BJT)
    job = {"job_key": "zc_predict:26182", "kind": "zc_predict", "draw_num": "26182",
           "at": deadline - scheduler.timedelta(minutes=5),
           "expires_at": deadline + scheduler.timedelta(hours=3),
           "sale_end_bjt": (deadline + scheduler.timedelta(hours=3)).isoformat(), "fixtures": []}
    state_path, lock_path = tmp_path / "state.json", tmp_path / "lock"
    assert scheduler.run_job(job, day, tmp_path / "db", tmp_path, state_path, lock_path, now=deadline) == "deadline_expired"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["jobs"][job["job_key"]]["status"] == "deadline_expired"
    frozen = tmp_path / "output/studio_feed/snapshots/zc_issue_26182.json"
    frozen.parent.mkdir(parents=True)
    frozen.write_text(json.dumps({"draw_num": "26182", "status": "recommended", "matches": [{}] * 14}), encoding="utf-8")
    assert scheduler.run_job(job, day, tmp_path / "db", tmp_path, state_path, lock_path, now=deadline) == "success"


def test_pending_live_publish_can_resend_after_kickoff_without_recompute(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "ROOT", tmp_path)
    commands = []
    monkeypatch.setattr(scheduler.subprocess, "run", lambda command, **kwargs: commands.append(command))
    day = date(2026, 12, 3)
    kickoff = datetime(2026, 12, 3, 21, 0, tzinfo=scheduler.BJT)
    snapshots = tmp_path / "output/studio_feed/snapshots"
    snapshots.mkdir(parents=True)
    (snapshots / f"run_status_{day}.json").write_text(json.dumps({"live": {
        "status": "failed", "pending_publish": True, "pending_publish_wave": kickoff.isoformat(),
    }}), encoding="utf-8")
    job = {"job_key": "live:resend", "kind": "live", "at": kickoff - scheduler.timedelta(minutes=20),
           "expires_at": kickoff, "fixtures": [{"kickoff": kickoff, "fixture_id": "1"}]}
    result = scheduler.run_job(job, day, tmp_path / "db", tmp_path, tmp_path / "state.json", tmp_path / "lock", now=kickoff)
    assert result == "success"
    assert commands == [[sys.executable, "-B", "code/app/local_auto_refresh.py", "--once", "--slot", "live", "--date", str(day)]]


def test_wave_slots_are_anchored_and_scoped(tmp_path, monkeypatch):
    """延迟 6 分钟启动，下一档仍在原定时刻，超过四小时停止。"""
    kickoff = datetime(2026, 12, 18, 23, 30, tzinfo=scheduler.BJT)
    job = {"job_key": "settle_wave:late", "kind": "settle_wave",
           "fixtures": [{"fixture_id": "3080329803", "league": "英超", "kickoff": kickoff}]}
    scopes = []
    monkeypatch.setattr(scheduler.subprocess, "run", lambda *a, **kw: scopes.append(kw["env"]["CLOUD_SCORE_IDS"]))
    monkeypatch.setattr(scheduler, "_wave_has_unfinished_fixtures", lambda *a: True)
    def run(minutes):
        return scheduler.run_job(job, kickoff.date(), tmp_path / "db", tmp_path / "bak",
                                 tmp_path / "state", tmp_path / "lock",
                                 now=kickoff + scheduler.timedelta(minutes=minutes))
    assert run(149) == "expired"
    assert run(156) == "recheck_pending"
    assert run(179) == "cooldown"
    assert run(180) == run(210) == "recheck_pending"
    assert run(240) == "success"
    assert run(241) == "skipped"
    assert [json.loads(scope) for scope in scopes] == [{"3080329803": "英超"}] * 4


def test_fifa_low_peak_opt_in_keeps_last_good(tmp_path, monkeypatch):
    import csv
    from app import check_freshness as fresh

    monkeypatch.setattr(scheduler, 'ROOT', tmp_path)
    monkeypatch.delenv('CLOUD_FIFA_SYNC', raising=False)
    monkeypatch.setenv('CLOUD_FIFA_SYNC_COMMAND', '["configured", "{output}"]')
    now = datetime(2025, 6, 12, tzinfo=scheduler.BJT)
    assert scheduler._refresh_fifa(now) is None and not list(tmp_path.iterdir())
    cal = tmp_path / fresh.FIFA_CALENDAR
    cal.parent.mkdir(parents=True)
    cal.write_text('赛季,开始日期,结束日期\n2024-25,2025-03-01,2025-03-10\n2024-25,2025-06-01,2025-06-10\n2025-26,2025-10-01,2025-10-10\n', encoding='utf-8-sig')
    target = tmp_path / fresh.FIFA_TABLE
    target.parent.mkdir(parents=True)
    march = {**dict.fromkeys(fresh.FIFA_REQUIRED, '0'), '赛季': '2024-25', '球队': '甲队', '窗口开始日期': '2025-03-01',
             '窗口结束日期': '2025-03-10', '最晚国脚出场UTC': ''}
    june = {**march, '窗口开始日期': '2025-06-01', '窗口结束日期': '2025-06-10'}

    def write(path, rows):
        with path.open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fresh.FIFA_REQUIRED)
            writer.writeheader()
            writer.writerows(rows)

    march_b = {**march, '球队': '乙队'}
    june_b = {**june, '球队': '乙队'}
    write(target, [march, march_b])
    original = target.read_bytes()
    monkeypatch.setenv('CLOUD_FIFA_SYNC', '1')
    monkeypatch.delenv('CLOUD_FIFA_SYNC_COMMAND')
    assert scheduler._refresh_fifa(now)['status'] == 'STALE' and target.read_bytes() == original
    monkeypatch.setenv('CLOUD_FIFA_SYNC_COMMAND', '["configured", "{output}"]')
    for outcome in ('error', 'stale', 'partial', 'new_window_partial', 'ok'):
        def producer(argv, **kwargs):
            stage = scheduler.Path(argv[1])
            assert stage != target and target.parent in stage.parents and target.read_bytes() == original
            assert kwargs['shell'] is False and 0 < kwargs['timeout'] <= 60
            if outcome == 'error':
                stage.write_bytes(b'truncated')
                raise scheduler.subprocess.CalledProcessError(1, argv)
            rows = {'stale': [march, march_b], 'partial': [june, june_b],
                    'new_window_partial': [march, march_b, june], 'ok': [march, march_b, june, june_b]}
            write(stage, rows[outcome])

        monkeypatch.setattr(scheduler.subprocess, 'run', producer)
        report = scheduler._refresh_fifa(now)
        if outcome != 'ok':
            assert report['status'] in ('STALE', 'UNKNOWN') and report['action'] == 'kept_previous'
            assert target.read_bytes() == original
            if outcome == 'new_window_partial':
                assert report['status'] == 'UNKNOWN' and report['missing_previous_teams'] == 1
        else:
            assert report['status'] == 'OK' and report['action'] == 'replaced'
            assert fresh.check_fifa_freshness(tmp_path, now_utc=now)['rows'] == 4
            assert report['roster_coverage'] == 'PREVIOUS_WINDOW_LOWER_BOUND'
        assert list(target.parent.iterdir()) == [target]


def test_backup_records_fifa_warning_without_failing_core(tmp_path, monkeypatch):
    """健康检查本身不可用也必须留下 UNKNOWN，绝不阻塞既有低峰与五线排程。"""
    state_path = tmp_path / 'scheduler.json'
    monkeypatch.setattr(scheduler, 'backup_database', lambda *_: 'backed up')
    monkeypatch.setattr(scheduler, '_refresh_upstream_context_tables', lambda: {})
    monkeypatch.setattr(scheduler, '_refresh_fifa', lambda _: (_ for _ in ()).throw(OSError('read failed')))
    monkeypatch.setattr(scheduler.subprocess, 'run', lambda *args, **kwargs: None)
    job = {'job_key': 'backup:2025-06-11', 'kind': 'backup'}
    outcome = scheduler.run_job(job, date(2025, 6, 11), tmp_path / 'main', tmp_path / 'backups', state_path,
                                tmp_path / 'lock', now=datetime(2025, 6, 12, 8, tzinfo=scheduler.BJT))
    saved = json.loads(state_path.read_text(encoding='utf-8'))['jobs'][job['job_key']]
    assert outcome == 'success' and saved['status'] == 'success'
    assert saved['upstream']['FIFA国脚损耗']['status'] == 'UNKNOWN'


def test_standalone_fifa_offline_staging_and_atomic_failure(tmp_path, monkeypatch, capsys):
    """真实子进程搬运合成完整 CSV；校验前不换发布文件，且 --fifa-only 不触发排程、主库或外网。"""
    import csv
    from datetime import timedelta, timezone
    from app import check_freshness as fresh

    monkeypatch.setattr(scheduler, "ROOT", tmp_path)
    monkeypatch.setattr(scheduler, "load_env", lambda: None)
    monkeypatch.setattr(scheduler, "build_plan", lambda *a, **kw: pytest.fail("不该读主库或跑其他调度"))
    monkeypatch.delenv("CLOUD_FIFA_SYNC_COMMAND", raising=False)
    monkeypatch.delenv("CLOUD_FIFA_SYNC", raising=False)
    incoming = tmp_path / "trusted-export.csv"
    monkeypatch.setenv("CLOUD_FIFA_SYNC_SOURCE", str(incoming))
    assert scheduler.main(["--fifa-only"]) == 0 and not list(tmp_path.iterdir())
    assert json.loads(capsys.readouterr().out) == {"status": "OFF"}

    today = datetime.now(timezone.utc).date()
    old, new, future = [str(today + timedelta(days=x)) for x in (-20, -5, 30)]
    cal, target = tmp_path / fresh.FIFA_CALENDAR, tmp_path / fresh.FIFA_TABLE
    cal.parent.mkdir(parents=True)
    target.parent.mkdir(parents=True)
    cal.write_text("赛季,开始日期,结束日期\n" + "".join(f"TEST,{x},{x}\n" for x in (old, new, future)), encoding="utf-8-sig")
    def export(path, windows):
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            out = csv.DictWriter(f, fresh.FIFA_REQUIRED)
            out.writeheader()
            for win in windows:
                out.writerow({**dict.fromkeys(fresh.FIFA_REQUIRED, "0"), "球队": "甲队", "赛季": "TEST",
                              "最晚国脚出场UTC": "", "窗口开始日期": win, "窗口结束日期": win})
    export(target, [old])
    original = target.read_bytes()
    monkeypatch.setenv("CLOUD_FIFA_SYNC", "1")
    # 失败的真实子进程、能搬运但不合格的文件，都不得破坏旧字节。
    for truncated in (False, True):
        if truncated:
            incoming.write_bytes(b"truncated")
        assert scheduler.main(["--fifa-only"]) == 1
        assert json.loads(capsys.readouterr().out)["action"] == "kept_previous"
        assert target.read_bytes() == original and list(target.parent.iterdir()) == [target]
    export(incoming, [old, new])
    assert scheduler.main(["--fifa-only"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert (report["status"], report["action"], report["rows"]) == ("OK", "replaced", 2)
    assert target.read_bytes() == incoming.read_bytes() and list(target.parent.iterdir()) == [target]


def test_late_backup_does_not_fetch_fifa(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "backup_database", lambda *_: "mock")
    monkeypatch.setattr(scheduler, "_refresh_upstream_context_tables", lambda: {})
    monkeypatch.setattr(scheduler, "_refresh_fifa", lambda _: pytest.fail("过低峰不补抓 FIFA"))
    monkeypatch.setattr(scheduler.subprocess, "run", lambda *a, **kw: None)
    job = {"job_key": "backup:2025-06-11", "kind": "backup"}
    assert scheduler.run_job(job, date(2025, 6, 11), tmp_path / "db", tmp_path / "backup", tmp_path / "state",
                             tmp_path / "lock", now=datetime(2025, 6, 12, 9, tzinfo=scheduler.BJT)) == "success"

@pytest.mark.parametrize("enabled,report,expected", [
    ("0", {"status":"STALE"}, False),
    ("1", {"status":"STALE"}, True),
    ("1", {"status":"UNKNOWN"}, True),
    ("yes", {"status":"OK","action":"kept_previous"}, True),
    ("1", {"status":"OK","action":"replaced"}, False),
])
def test_fifa_warning_email_nonblocking_and_opt_in(tmp_path, monkeypatch, enabled, report, expected):
    monkeypatch.setenv("CLOUD_FIFA_SYNC",enabled)
    monkeypatch.setattr(scheduler,"backup_database",lambda *_: "mock")
    monkeypatch.setattr(scheduler,"_refresh_upstream_context_tables",lambda: {})
    monkeypatch.setattr(scheduler,"_refresh_fifa",lambda _: report)
    monkeypatch.setattr(scheduler.subprocess,"run",lambda *a,**kw: None)
    sent=[]
    def fail_email(subject,body):
        sent.append(body)
        raise OSError("offline")
    monkeypatch.setattr(scheduler,"send_alert_email",fail_email)
    job={"job_key":"backup:2025-06-11","kind":"backup"}
    assert scheduler.run_job(job,date(2025,6,11),tmp_path/"db",tmp_path/"backup",tmp_path/"state",tmp_path/"lock",
                             now=datetime(2025,6,12,8,tzinfo=scheduler.BJT))=="success"
    assert len(sent)==int(expected)
    if expected:
        assert "FIFA 国脚损耗" in sent[0]
