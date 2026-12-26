"""隔离故障及恢复：仅临时文件、合成赛程、进程边界替身，不访问线上服务。"""
from datetime import date, datetime, timedelta
from pathlib import Path
import hashlib
import json
import pickle
import sqlite3
import subprocess

import pytest

from app import cloud_scheduler as cloud
from app import local_auto_refresh as local
from app import publish_to_modelscope as pub

DAY = date(2026, 12, 20)
TRIGGER = datetime(2026, 12, 20, 20, 40, tzinfo=cloud.BJT)


@pytest.fixture(autouse=True)
def no_external_io(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("非生产测试禁止调用真实子进程或远端")
    monkeypatch.setattr(cloud.subprocess, "run", forbidden)
    monkeypatch.setattr(cloud, "send_alert_email", lambda *a, **k: False)
    monkeypatch.setattr(local, "send_alert_email", lambda *a, **k: False)
    monkeypatch.setattr(pub, "upload_feed", forbidden)
    monkeypatch.setattr(pub, "_remote_feed_sha", forbidden)
    monkeypatch.setattr(cloud, "load_env", lambda: None)
    monkeypatch.setattr(cloud, "build_subprocess_env", lambda: {})


@pytest.mark.parametrize("healthy,failed", [("ww", "jc"), ("jc", "ww")])
def test_partial_retry_targets_only_unfinished_lane_even_after_shared_success(tmp_path, monkeypatch, healthy, failed):
    monkeypatch.setattr(local, "SNAPSHOTS", tmp_path)
    monkeypatch.setattr(local, "_check_write_access", lambda *_: None)
    monkeypatch.setenv("CLOUD_RUN_ADDONS", "1")
    files = {"ww": tmp_path / f"ww_win_dd_{DAY}.json", "jc": tmp_path / f"jc_parlay_{DAY}.json"}
    files[healthy].write_bytes(b'{"kept":true}')
    original = {"early": {"status": "success", "pick_count": 1}}
    cloud.state_write(tmp_path / f"run_status_{DAY}.json", original)
    cloud.state_write(tmp_path / f"addons_{healthy}_status_{DAY}.json", {"status": "computed", "attempts": 3})
    cloud.state_write(tmp_path / f"addons_{failed}_status_{DAY}.json", {"status": "failed", "attempts": 1})
    cloud.state_write(tmp_path / f"addons_status_{DAY}.json",
                      {"status": "partial", "attempts": 3, f"{healthy}_ok": True, f"{failed}_ok": False})
    state = tmp_path / "jobs.json"
    cloud.state_write(state, {"jobs": {f"early_addons:{DAY}:compute": {"status": "success"}}})
    job = cloud.early_addons_job(tmp_path, DAY, TRIGGER)
    assert job is not None
    calls = []
    def command(cmd, timeout):
        calls.append(cmd)
        if "--early-lane" in cmd:
            assert cmd[cmd.index("--early-lane") + 1] == failed
            files[failed].write_bytes(b'{"computed":true}')
        else:
            assert "code/app/publish_to_modelscope.py" in cmd
    monkeypatch.setattr(local, "run_command", command)
    monkeypatch.setattr(cloud.subprocess, "run", lambda *a, **k: local.run_refresh("early", DAY))
    assert cloud.run_job(job, DAY, tmp_path / "db", tmp_path / "backup", state, tmp_path / "lock", TRIGGER) == "success"
    assert len(calls) == 2 and files[healthy].read_bytes() == b'{"kept":true}'
    assert cloud.state_read(tmp_path / f"run_status_{DAY}.json") == original
    assert cloud.early_addons_job(tmp_path, DAY, TRIGGER) is None


@pytest.mark.parametrize("minutes,expected", [(-1, False), (0, True), (5, True), (20, False)])
def test_missing_scores_without_early_pick_only_alert_inside_live_window(tmp_path, monkeypatch, minutes, expected):
    sent = []
    monkeypatch.setattr(local, "send_alert_email", lambda *a: sent.append(a))
    local._alert_live_anomalies(DAY, TRIGGER + timedelta(minutes=minutes), {"42": TRIGGER}, tmp_path / "no.csv", [], [])
    assert bool(sent) is expected


def test_sql_failure_is_unknown_not_successful_empty(tmp_path, monkeypatch, capsys):
    db = tmp_path / "main.sqlite"
    db.touch()
    monkeypatch.setenv("CLOUD_DB_PATH", str(db))
    monkeypatch.setenv("CLOUD_LOTTERY_DB_PATH", str(tmp_path / "absent"))
    with pytest.raises(sqlite3.Error):
        cloud.load_fixtures(db, DAY)
    with pytest.raises(sqlite3.Error):
        cloud._wave_has_unfinished_fixtures(db, ["42"])
    assert cloud.schedule_overview(db, DAY)["fixture_count"] is None
    assert cloud.main(["--dry-run", "--date", str(DAY)]) != 0
    assert "UNKNOWN" in capsys.readouterr().err
    monkeypatch.setattr(cloud, "ROOT", tmp_path)
    kinds = lambda: {job["kind"] for job in cloud.build_plan(db, DAY, query_errors=[])}
    assert "backup" in kinds() and "early" not in kinds()
    snapshots = tmp_path / "output" / "studio_feed" / "snapshots"
    cloud.state_write(snapshots / f"run_status_{DAY}.json", {"early": {"pending_publish": True}})
    assert "early" not in kinds()
    (snapshots / f"early_{DAY}.csv").write_text("match_id\n", encoding="utf-8-sig")
    assert "early" in kinds()
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE upcoming_fixtures(league,fixture_id,kickoff_utc,home_team,away_team)")
    assert cloud.load_fixtures(db, DAY) == []
    assert cloud.main(["--dry-run", "--date", str(DAY)]) == 0


def test_lottery_sql_error_does_not_displace_live(tmp_path, monkeypatch, capsys):
    db, lot = tmp_path / "main.sqlite", tmp_path / "lot.sqlite"
    lot.touch()
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE upcoming_fixtures(league,fixture_id,kickoff_utc,home_team,away_team)")
        conn.execute("INSERT INTO upcoming_fixtures VALUES('英超','42','2026-12-20T13:00:00Z','A','B')")
    monkeypatch.setenv("CLOUD_DB_PATH", str(db))
    monkeypatch.setenv("CLOUD_LOTTERY_DB_PATH", str(lot))
    assert cloud.main(["--dry-run", "--date", str(DAY)]) != 0
    out = capsys.readouterr()
    assert "UNKNOWN" in out.err and "live" in out.out and "A vs B" in out.out
    class Now(datetime):
        @classmethod
        def now(cls, tz=None):
            return TRIGGER.astimezone(tz or cloud.BJT)
    monkeypatch.setattr(cloud, "datetime", Now)
    monkeypatch.setattr(cloud, "ROOT", tmp_path)
    monkeypatch.setenv("CLOUD_STATE_PATH", str(tmp_path / "scheduler.json"))
    dispatched = []
    monkeypatch.setattr(cloud, "run_job", lambda job, *args: dispatched.append(job["kind"]) or "success")
    assert cloud.main(["--once", "--date", str(DAY)]) != 0
    assert "live" in dispatched and "zc_predict" not in dispatched


@pytest.mark.parametrize("error", [
    PermissionError("presnap output not writable"), ModuleNotFoundError("optional estimator unavailable"),
    pickle.UnpicklingError("corrupt model"), subprocess.TimeoutExpired("API client", 5),
])
def test_job_error_persisted_then_restart_cooldown_lock_and_dedup(tmp_path, monkeypatch, error):
    job = {"kind": "early", "job_key": f"early:{DAY}"}
    state, lock = tmp_path / "state.json", tmp_path / "lock"
    args = (job, DAY, tmp_path / "db", tmp_path / "backup", state, lock)
    # 仅替代子进程边界；锁、状态文件、重启后的冷却与去重均执行真实代码。
    calls = []
    def run(*a, **k):
        calls.append(a)
        if len(calls) == 1:
            raise error
    monkeypatch.setattr(cloud.subprocess, "run", run)
    monkeypatch.setenv("CLOUD_RETRY_COOLDOWN_SEC", "30")
    with cloud.file_lock(lock) as acquired:
        assert acquired and cloud.run_job(*args, now=TRIGGER) == "locked"
    with pytest.raises(type(error)):
        cloud.run_job(*args, now=TRIGGER)
    assert cloud.state_read(state)["jobs"][job["job_key"]]["status"] == "failed"
    assert cloud.run_job(*args, now=TRIGGER + timedelta(seconds=10)) == "cooldown"
    assert cloud.run_job(*args, now=TRIGGER + timedelta(seconds=31)) == "success"
    assert cloud.run_job(*args, now=TRIGGER + timedelta(minutes=1)) == "skipped"
    assert len(calls) == 2 and cloud.state_read(state)["jobs"][job["job_key"]]["attempts"] == 2


def test_non_zc_required_single_fixture_failure_fails_closed_but_zc_checks_individually(tmp_path, monkeypatch):
    monkeypatch.setattr(local, "SNAPSHOTS", tmp_path)
    def missing(command, *, timeout):
        assert "code/ingest/sync_presnap.py" in command
        raise subprocess.CalledProcessError(1, command, stderr=b"one fixture quote unavailable")
    monkeypatch.setattr(local, "run_command", missing)
    with pytest.raises(subprocess.CalledProcessError):
        local._collect_presnap(DAY, "live")
    local._collect_presnap(DAY, "zc")
    assert not (tmp_path / "audit" / "presnap.json").exists()  # 未完成不伪造已冻结批次


def test_visible_live_zero_scores_does_not_consume_wave(tmp_path, monkeypatch):
    from datetime import timezone
    class Now(datetime):
        @classmethod
        def now(cls, tz=None):
            return TRIGGER.astimezone(tz or cloud.BJT)
    monkeypatch.setattr(local, "datetime", Now)
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / f"run_status_{DAY}.json").write_text('{"live":{"waves_done":2}}', encoding="utf-8")
    monkeypatch.setattr(local, "SNAPSHOTS", snap)
    monkeypatch.setattr(local, "PICKS_DIR", tmp_path)
    monkeypatch.setattr(local, "DEFAULT_DB", tmp_path / "test.sqlite")
    monkeypatch.setattr(local, "_check_write_access", lambda *a: None)
    monkeypatch.setattr(local, "_has_finished_picks", lambda *a: False)
    monkeypatch.setattr(local, "_collect_presnap", lambda *a: None)
    monkeypatch.setattr(local, "live_wave_times", lambda *a: {"42": TRIGGER})
    sent = []
    monkeypatch.setattr(local, "send_alert_email", lambda *a: sent.append(a))
    with_scores = False
    def run(command, timeout):
        if "--csv-out" not in command:
            assert "code/app/publish_to_modelscope.py" in command
            return
        path = Path(command[command.index("--csv-out") + 1])
        header = "match_id,kickoff_utc\n"
        row = "42," + (TRIGGER + timedelta(minutes=20)).astimezone(timezone.utc).isoformat() + "\n"
        path.write_text(header, encoding="utf-8-sig")
        path.with_name(path.stem + "_scores.csv").write_text(header + (row if with_scores else ""), encoding="utf-8-sig")
    monkeypatch.setattr(local, "run_command", run)
    local.run_refresh("live", DAY)
    result = cloud.state_read(snap / f"run_status_{DAY}.json")["live"]
    assert result["waves_done"] == 2 and result["waves_scanned_matches"] == 0
    assert any("无有效打分" in msg[0] for msg in sent)
    sent.clear()
    with_scores = True
    local.run_refresh("live", DAY)
    result = cloud.state_read(snap / f"run_status_{DAY}.json")["live"]
    assert result["waves_scanned_matches"] == 1 and result["pick_count"] == 0 and not sent


def test_changed_historical_signature_replays_only_impacted_season():
    import pandas as pd
    from model.features.v2_loaders import _plan_incremental
    ids = [2**31 + 1, 2**31 + 2]
    spine = pd.DataFrame({"fixture_id": pd.Series(ids, dtype="int64"),
                          "season_norm": ["2025-26", "2026-27"],
                          "kickoff_utc": ["2025-12-10T18:00:00Z", "2026-12-10T18:00:00Z"]})
    old = dict(zip(ids, ["ok", "uncorrected"]))
    new = {**old, ids[1]: "corrected"}
    meta = {fid: {"season_norm": season} for fid, season in zip(ids, spine.season_norm)}
    ckpt = {"2026-27": {"start_kickoff": spine.iloc[-1].kickoff_utc, "state": {}}}
    assert _plan_incremental(spine, old, new, meta, ckpt) == {
        "action": "rollback", "season": "2026-27", "kickoff": spine.iloc[-1].kickoff_utc}
    assert _plan_incremental(spine, new, new, meta, ckpt)["action"] == "noop"


def test_archive_spool_during_publication_recovers_without_second_upload(tmp_path, monkeypatch):
    from verification.m06_candidate_archiver import append_archive_event, replay_archive_spool
    root, spool = tmp_path / "archive", tmp_path / "spool"
    # 用普通文件阻断主目录创建，跨平台、无需 root 权限，故障不会影响主发布目录。
    root.touch()
    snap, run = "quote:42", "early:2026-12-20"
    event = {"complete": True, "rows": [{"fixture_id": 2**31 + 6, "key": "42:corner", "payload": {"market": "corners", "direction": "away"}}],
             "input_snapshot": snap, "source_ref": "capture"}
    receipt = append_archive_event(root, spool, run_id=run, input_snapshot=snap, event="candidates", payload=event)
    assert (receipt["status"], receipt["storage"]) == ("ARCHIVE_PENDING", "SPOOLED")
    out, store = tmp_path / "feed.json", pub.LanePointerStore(tmp_path / "releases")
    remote = []
    monkeypatch.setenv("FEED_REPO_ID", "isolated/mock")
    def read():
        if not remote:
            raise FileNotFoundError
        return hashlib.sha256(remote[-1]).hexdigest()
    monkeypatch.setattr(pub, "upload_feed", lambda path, *, attempts: remote.append(path.read_bytes()))
    monkeypatch.setattr(pub, "_remote_feed_sha", read)
    feed = {"current_sales_date": str(DAY), "picks": [],
            "daily_status": {str(DAY): {"early_state": "done_empty", "live_review_state": "done", "has_live_snapshot": True}},
            "ww_win_dd": {"by_date": {str(DAY): {"picks": [], "status": "done_empty"}}},
            "jc_parlay": {"by_date": {str(DAY): {"parlays": [], "status": "missing_data"}}}}
    pub._publish_verified(feed, out, store, "early", {})
    lanes = store.load_targets()["lanes"]
    assert lanes["big5_early"]["status"] == "EMPTY" and lanes["jc_big5_2x1"]["status"] != "EMPTY"
    assert out.read_bytes() == remote[0]
    root.unlink()
    entries = replay_archive_spool(root, spool)
    assert len(entries) == 1 and entries[0]["sha256"] == receipt["sha256"] and entries[0]["storage"] == "ARCHIVED"
    assert replay_archive_spool(root, spool) == []
    assert len(remote) == 1


@pytest.mark.parametrize("fault", ["timeout_then_old", "crash_after_upload", "other_version"])
def test_fake_remote_recovery_never_overwrites_unknown_or_duplicates_upload(tmp_path, monkeypatch, fault):
    store, out = pub.LanePointerStore(tmp_path / "releases"), tmp_path / "feed.json"
    monkeypatch.setenv("FEED_REPO_ID", "isolated/mock")
    monkeypatch.setattr(pub, "sleep", lambda seconds: None)
    feed = {"current_sales_date": str(DAY), "picks": [{"slot": "early", "pick_id": "old"}]}
    remote, reads_after_new = [], []
    def upload(path, *, attempts):
        assert attempts == 1
        remote.append(path.read_bytes())
        if len(remote) == 2 and fault == "crash_after_upload":
            raise TimeoutError("请求已提交，响应丢失")
    def read():
        if not remote:
            raise FileNotFoundError
        if len(remote) == 2:
            reads_after_new.append(True)
            if fault == "other_version":
                return "f"*64
            if fault == "timeout_then_old" and len(reads_after_new) <= 2:
                if len(reads_after_new) == 1:
                    raise TimeoutError("read timeout")
                return hashlib.sha256(remote[0]).hexdigest()
        return hashlib.sha256(remote[-1]).hexdigest()
    monkeypatch.setattr(pub, "upload_feed", upload)
    monkeypatch.setattr(pub, "_remote_feed_sha", read)
    pub._publish_verified(feed, out, store, "early", {})
    previous = (store.targets_path.read_bytes(), out.read_bytes())
    feed["picks"][0]["pick_id"] = "replacement"
    if fault == "other_version":
        with pytest.raises((ValueError, RuntimeError)):
            pub._publish_verified(feed, out, store, "early", {})
        assert (store.targets_path.read_bytes(), out.read_bytes()) == previous and len(remote) == 2
        return
    if fault == "crash_after_upload":
        with pytest.raises(TimeoutError):
            pub._publish_verified(feed, out, store, "early", {})
        assert (store.targets_path.read_bytes(), out.read_bytes()) == previous
        feed["next_refresh"] = {"at_bjt": "later"}  # 同一波重建漂移不得覆盖 prepared
    pub._publish_verified(feed, out, store, "early", {})
    assert len(remote) == 2 and out.read_bytes() == remote[-1] and "next_refresh" not in json.loads(out.read_bytes())
    assert store.load_targets()["lanes"]["big5_early"]["rev"] == 2
