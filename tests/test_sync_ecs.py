import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tarfile
from datetime import datetime, timedelta, timezone

import pytest

from scripts import sync_ecs as sync
from test_sync_cloud_delta import SCHEMAS, create_db

FIXTURES = {
    "fixtures": "CREATE TABLE fixtures(fixture_id INTEGER PRIMARY KEY,kickoff_utc TEXT,status TEXT,home_goals INTEGER,away_goals INTEGER,home_corners INTEGER)",
    "fixture_events": "CREATE TABLE fixture_events(fixture_id INTEGER PRIMARY KEY,events_json TEXT,fetched_at TEXT)",
    "fixture_odds": "CREATE TABLE fixture_odds(fixture_id INTEGER PRIMARY KEY,bet365_json TEXT,raw_json TEXT,fetched_at TEXT)",
}


@pytest.fixture(autouse=True)
def no_network_alert(monkeypatch):
    sent = []
    monkeypatch.setattr(sync, "_alert", lambda *args: sent.append(args))
    monkeypatch.setattr(sync.time, "sleep", lambda _: None)
    return sent


def remote_fixture(root):
    (root / "data").mkdir(parents=True)
    feed = root / "output/studio_feed"
    (feed / "snapshots").mkdir(parents=True)
    (feed / "latest_picks.json").write_text('{"day":"today"}', encoding="utf-8")
    (feed / "snapshots/live.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    db = root / "data/europe_football.sqlite3"
    with create_db(db, {**SCHEMAS, **FIXTURES}) as conn:
        stamp = datetime.now(timezone.utc).isoformat()
        conn.execute("INSERT INTO fixtures VALUES(1,?,'FT',3,1,5)", (stamp,))
        conn.execute("INSERT INTO fixture_events VALUES(1,'[1]',?)", (stamp,))
        conn.execute("INSERT INTO fixture_odds VALUES(1,'{a:1}','{}',?)", (stamp,))
        conn.execute("INSERT INTO fixtures VALUES(2,'2000-01-01T12:00:00Z','FT',0,0,2)")
        conn.execute("INSERT INTO fixture_events VALUES(2,'[]',?)", (stamp,))
    conn.close()
    return db


def cli(command, *extra):
    return [command, "--ecs-host", "mock.invalid", "--ssh-key", "unused", "--startup-delay", "0", *extra]


def test_pull_executes_same_exporter_without_remote_install(tmp_path, monkeypatch, no_network_alert):
    cloud = tmp_path / "cloud"
    db = remote_fixture(cloud)
    before = db.read_bytes()
    original = sync.remote_program
    monkeypatch.setattr(sync, "remote_program", lambda days: original(days, str(cloud)))
    class LocalTransport:
        def ssh(self, command, *, input, stdout):
            # No remote Python file or repository checkout exists in fake cloud.
            subprocess.run([sys.executable, "-B", "-"], input=input, stdout=stdout,
                           stderr=subprocess.PIPE, check=True)
    monkeypatch.setattr(sync, "Transport", lambda *args: LocalTransport())
    local = tmp_path / "local"
    (local / "data").mkdir(parents=True)
    dest = local / "data/europe_football.sqlite3"
    with create_db(dest, {**SCHEMAS, **FIXTURES}) as conn:
        conn.execute("INSERT INTO fixtures VALUES(1,?,'FT',2,NULL,NULL)",
                     (datetime.now(timezone.utc).isoformat(),))
        conn.execute("INSERT INTO fixture_odds VALUES(1,'old',NULL,NULL)")
    conn.close()
    assert sync.main(cli("pull", "--dry-run"), root=local) == 0
    assert not (local / "output").exists()
    assert not (local / "data/runtime/cloud_delta_sync_state.json").exists()
    with sqlite3.connect(dest) as conn:
        assert conn.execute("SELECT away_goals FROM fixtures").fetchone()[0] is None
    conn.close()
    assert sync.main(cli("pull"), root=local) == 0
    assert db.read_bytes() == before
    with sqlite3.connect(dest) as conn:
        assert conn.execute("SELECT home_goals,away_goals,home_corners FROM fixtures").fetchall() == [(2,1,5)]
        assert conn.execute("SELECT fixture_id,events_json FROM fixture_events").fetchall() == [(1,"[1]")]
        assert conn.execute("SELECT bet365_json,raw_json FROM fixture_odds").fetchall() == [("old","{}")]
    conn.close()
    assert (local / "output/studio_feed/latest_picks.json").read_text() == '{"day":"today"}'
    assert (local / "data/runtime/cloud_delta_sync_state.json").exists()
    # fixtures / fixture_odds 属于赛后可修订表，保留本机原值但不发噪音告警邮件。
    assert not no_network_alert
    assert sync.main(cli("pull"), root=local) == 0
    with sqlite3.connect(dest) as conn:
        assert conn.execute("SELECT count(*) FROM fixture_events").fetchone()[0] == 1
    conn.close()


def test_coverage_overlap_and_bound(tmp_path):
    p = tmp_path / "state"
    now = datetime(2026, 12, 30, tzinfo=timezone.utc)
    assert sync.coverage_days(p, 14, now) == 14
    sync.atomic_json(p, {"through_utc": (now - timedelta(days=35)).isoformat()})
    assert sync.coverage_days(p, 14, now) == 37
    sync.atomic_json(p, {"through_utc": (now - timedelta(days=90)).isoformat()})
    old = p.read_bytes()
    with pytest.raises(ValueError, match="60"):
        sync.coverage_days(p, 14, now)
    assert p.read_bytes() == old


def test_retry_three_then_alert(tmp_path, monkeypatch, no_network_alert):
    calls, waits = [], []
    class Failing:
        def ssh(self, *args, **kwargs):
            calls.append(1)
            raise OSError("simulated outage")
    monkeypatch.setattr(sync, "Transport", lambda *args: Failing())
    monkeypatch.setattr(sync.time, "sleep", waits.append)
    assert sync.main(cli("pull"), root=tmp_path) == 1
    assert len(calls) == 3 and waits == [15, 30]
    assert len(no_network_alert) == 1
    assert not (tmp_path / "data/runtime/cloud_delta_sync_state.json").exists()


@pytest.mark.parametrize("kind,k,payload", [
    ("push-absences","absences",{"runs":[{"league":"EPL"}]}),
    ("push-coaches","coach",{"clubs":{"1":[[1]]}}),
])
def test_push_dryrun_then_pending_retries(tmp_path, monkeypatch, no_network_alert, kind, k, payload):
    scans, uploads, imports = [], [], []
    class Simulated:
        fail = True
        def scp(self, path, remote):
            uploads.append((json.loads(path.read_text()), remote))
        def ssh(self, command):
            imports.append(command)
            if self.fail:
                raise OSError("import interrupted")
    transport = Simulated()
    monkeypatch.setattr(sync,"Transport",lambda *a: transport)
    def scan(command,*args,**kw):
        scans.append(command)
        generated = Path(command[command.index("--export-json" if k == "absences" else "--changed-out")+1])
        generated.write_text(json.dumps(payload),encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, stdout="mock", stderr="")
    monkeypatch.setattr(sync.subprocess,"run",scan)
    runtime = tmp_path / "data/runtime"
    pending = runtime / f"{k}_delta_pending.json"
    assert sync.main(cli(kind,"--dry-run"),root=tmp_path) == 0
    assert not pending.exists() and not uploads
    assert sync.main(cli(kind),root=tmp_path) == 1
    assert pending.exists() and len(uploads) == 3 and len(no_network_alert) == 1
    transport.fail = False
    assert sync.main(cli(kind),root=tmp_path) == 0
    assert not pending.exists() and len(scans) == 2 and len(uploads) == 4
    assert all(item[0] == payload for item in uploads)
    assert len(set(path for _,path in uploads)) == 4
    assert all("--import-json" in cmd for cmd in imports)


@pytest.mark.parametrize("invalid_name", ["../outside.csv", "feed/../outside.csv", "feed/evil:stream.csv"])
def test_reject_path_traversal(tmp_path, invalid_name):
    archive = tmp_path / "bad.tar.gz"
    with tarfile.open(archive,"w:gz") as tar:
        entry = tarfile.TarInfo(invalid_name)
        entry.size = 1
        tar.addfile(entry,io.BytesIO(b"x"))
    with pytest.raises(ValueError,match="非法同步包"):
        sync.stage_bundle(archive,tmp_path / "stage")
    assert not (tmp_path / "outside.csv").exists()


def test_truncated_batch_keeps_feed_and_state(tmp_path, monkeypatch, no_network_alert):
    target = tmp_path/"output/studio_feed"
    target.mkdir(parents=True)
    (target/"latest_picks.json").write_text('{"good":1}')
    class Bad:
        def ssh(self,cmd,*,input,stdout):
            stdout.write(b"\x1f\x8b\x08\x00")
    monkeypatch.setattr(sync,"Transport",lambda *a: Bad())
    assert sync.main(cli("pull"),root=tmp_path)==1
    assert (target/"latest_picks.json").read_text()=='{"good":1}'
    assert not (tmp_path/"data/europe_football.sqlite3").exists()
    assert not (tmp_path/"data/runtime/cloud_delta_sync_state.json").exists()
    assert len(no_network_alert)==1


def test_feed_replace_failure_restores_previous(tmp_path,monkeypatch):
    stage=tmp_path/"stage"; target=tmp_path/"target"
    for p in (stage,target):
        p.mkdir()
    for name in ("a.csv","latest_picks.json"):
        (stage/name).write_text("new")
        (target/name).write_text("old")
    actual = os.replace
    def broken(src,dst):
        if Path(src)==stage/"latest_picks.json":
            raise OSError("simulated rename failure")
        actual(src,dst)
    monkeypatch.setattr(sync.os,"replace",broken)
    with pytest.raises(OSError):
        sync.publish_feed(stage,target,tmp_path/"previous")
    assert [(target/name).read_text() for name in ("a.csv","latest_picks.json")]==["old","old"]


def test_lock_is_exclusive(tmp_path):
    p=tmp_path/"lock"
    with sync.sync_lock(p):
        with pytest.raises(OSError):
            with sync.sync_lock(p):
                pytest.fail("second lock acquired")
    with sync.sync_lock(p):
        pass


def test_pull_conflict_alert_filters_postmatch_tables(tmp_path, monkeypatch, no_network_alert):
    """赛后修订类表冲突仅记日志不发邮件，核心生产表冲突照常发告警。"""
    (tmp_path / "data/runtime").mkdir(parents=True)

    def _run_with(counts):
        no_network_alert.clear()
        class DummyTransport:
            def ssh(self, cmd, *, input, stdout):
                stdout.write(b"ok")
        monkeypatch.setattr(sync, "Transport", lambda *a: DummyTransport())
        monkeypatch.setattr(sync, "stage_bundle", lambda pkg, dst: (tmp_path / "in.db", tmp_path / "feed"))
        monkeypatch.setattr(sync, "publish_feed", lambda *a, **k: None)
        monkeypatch.setattr(sync.delta, "merge_delta", lambda ns: counts)
        assert sync.main(cli("pull"), root=tmp_path) == 0

    _run_with({"fixture_events": (0, 50, 0, 1), "fixtures": (0, 50, 0, 1), "v2_decisions": (0, 10, 0, 0)})
    assert len(no_network_alert) == 0

    _run_with({"fixture_events": (0, 50, 0, 1), "v2_decisions": (0, 10, 0, 2)})
    assert len(no_network_alert) == 1
    assert "v2_decisions" in no_network_alert[0][1] and "fixture_events" not in no_network_alert[0][1]
