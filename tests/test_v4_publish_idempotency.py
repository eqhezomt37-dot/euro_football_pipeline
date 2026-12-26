"""私有数据集模拟远端：发布载荷、读回和指针三者必须一致。"""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from app import publish_to_modelscope as pub


DAY = "2026-12-26"


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    feed = {"schema_version": 1, "updated_at_bjt": "09:00", "current_sales_date": DAY,
            "picks": [{"slot": slot, "pick_id": slot, "line": 0.25} for slot in ("live", "early")],
            "ww_win_dd": {"by_date": {DAY: {"picks": [{"id": 12}]}}},
            "jc_parlay": {"by_date": {DAY: {"parlays": [{"id": 42}]}}},
            "zc_lottery": {"issues": [{"draw_num": "007"}]}}
    store = pub.LanePointerStore(tmp_path / "state")
    out = tmp_path / "latest_picks.json"
    remote = []
    monkeypatch.setenv("FEED_REPO_ID", "synthetic/feed")
    def upload(path, *, attempts):
        assert attempts == 1
        assert json.loads((store.root_dir / "publication.json").read_text(encoding="utf-8-sig"))["status"] == "prepared"
        remote.append(path.read_bytes())
    def readback():
        if not remote:
            raise FileNotFoundError("尚未首发")
        return hashlib.sha256(remote[-1]).hexdigest()
    monkeypatch.setattr(pub, "upload_feed", upload)
    monkeypatch.setattr(pub, "_remote_feed_sha", readback)
    def publish(doc=None, ids=None):
        return pub._publish_verified(doc or feed, out, store, "live", ids or {})
    return feed, store, out, remote, publish


@pytest.mark.parametrize(("lane", "mutate"), [
    ("big5_live", lambda f: f["picks"][0].update(pick_id="replacement")),
    ("big5_early", lambda f: f["picks"][1].update(line=0.5)),
    ("ww_win_dd", lambda f: f["ww_win_dd"]["by_date"][DAY]["picks"][0].update(id=44)),
    ("jc_big5_2x1", lambda f: f["jc_parlay"]["by_date"][DAY]["parlays"][0].update(id=45)),
    ("zc_leadgen", lambda f: f["zc_lottery"]["issues"][0].update(draw_num="008")),
])
def test_same_day_same_count_replacement_only_advances_changed_lane(sandbox, lane, mutate):
    feed, store, out, remote, publish = sandbox
    publish()
    old = store.load_targets()["lanes"]
    assert all(x["status"] == "READY" for x in old.values())
    mutate(feed)
    publish()
    new = store.load_targets()["lanes"]
    changed = [k for k in new if old[k] != new[k]]
    assert changed == [lane]
    for field in ("active_release_id", "artifact_sha256"):
        assert new[lane][field] != old[lane][field]
    assert remote[-1] == out.read_bytes()
    assert json.loads(remote[-1])["lane_release_status"]["lanes"][lane]["rev"] == 2


@pytest.mark.parametrize("field", ["declared_package_sha256", "deployment_config_sha256", "snapshot_rows_sha256"])
def test_identity_alone_changes_release(sandbox, field):
    _, store, _, _, publish = sandbox
    publish(ids={"big5_early": {field: "a"*64}})
    before = store.load_targets()["lanes"]
    publish(ids={"big5_early": {field: "b"*64}})
    after = store.load_targets()["lanes"]
    assert [k for k in after if before[k] != after[k]] == ["big5_early"]


def test_upload_failure_no_partial_commit_then_retry(sandbox, monkeypatch):
    _, store, out, _, publish = sandbox
    with monkeypatch.context() as m:
        def fail(*args, **kwargs):
            raise ConnectionError("上传中断")
        m.setattr(pub, "upload_feed", fail)
        with pytest.raises(ConnectionError):
            publish()
    assert not store.targets_path.exists() and not store.releases_dir.exists() and not out.exists()
    publish()
    assert all(x["rev"] == 1 for x in store.load_targets()["lanes"].values())


def test_lost_receipt_retry_uses_original_bytes_and_no_duplicate_upload(sandbox, monkeypatch):
    feed, store, out, remote, publish = sandbox
    uploader = pub.upload_feed
    def lost(*args, **kwargs):
        uploader(*args, **kwargs)
        raise TimeoutError("远端已写入但回执未到")
    monkeypatch.setattr(pub, "upload_feed", lost)
    with pytest.raises(TimeoutError):
        publish()
    assert len(remote) == 1 and not store.targets_path.exists()
    feed["updated_at_bjt"] = "09:04"
    publish()
    publish()
    assert out.read_bytes() == remote[0] and len(remote) == 1
    assert len(list(store.releases_dir.glob("*/*.json"))) == 5
    receipt = json.loads((store.root_dir / "publication.json").read_text(encoding="utf-8-sig"))
    assert receipt["status"] == "verified_remote"
    assert receipt["remote_sha256"] == hashlib.sha256(remote[0]).hexdigest()


def test_remote_mismatch_does_not_change_existing_good_pointers(sandbox, monkeypatch):
    feed, store, out, _, publish = sandbox
    publish()
    original = store.targets_path.read_bytes(), out.read_bytes()
    feed["picks"].clear()
    monkeypatch.setattr(pub, "_remote_feed_sha", lambda: "f"*64)
    with pytest.raises(ValueError, match="远端读回"):
        publish()
    assert (store.targets_path.read_bytes(), out.read_bytes()) == original


def test_concurrent_rollback_not_overwritten_after_readback(sandbox, monkeypatch):
    feed, store, _, _, publish = sandbox
    publish()
    old_id = store.load_targets()["lanes"]["big5_live"]["active_release_id"]
    feed["picks"][0]["line"] = 0.75
    publish()
    feed["picks"][0]["line"] = 1.00
    real_read = pub._remote_feed_sha
    def rollback_and_read():
        store.rollback_lane("big5_live", target_release_id=old_id, expected_rev=2)
        return real_read()
    monkeypatch.setattr(pub, "_remote_feed_sha", rollback_and_read)
    with pytest.raises(ValueError, match="代次冲突"):
        publish()
    assert store.load_targets()["lanes"]["big5_live"]["active_release_id"] == old_id


@pytest.mark.parametrize("flag", ["--dry-run", "--local-only"])
def test_no_production_pointer_for_offline_modes(sandbox, monkeypatch, flag):
    feed, store, out, remote, _ = sandbox
    monkeypatch.setattr(pub, "LANE_STORE_DIR", store.root_dir)
    monkeypatch.setattr(pub, "load_env", lambda: None)
    monkeypatch.setattr(pub, "build_feed", lambda *a, **k: copy.deepcopy(feed))
    monkeypatch.setattr(pub, "_record_wave_timing", lambda *a: None)
    assert pub.main([flag, "--local-out", str(out)]) == 0
    assert not remote and not store.root_dir.exists()
    assert json.loads(out.read_text(encoding="utf-8")) == feed


def test_crash_after_immutable_records_before_pointer_retries_without_reupload(sandbox, monkeypatch):
    from app.release import lane_pointers

    _, store, _, remote, publish = sandbox
    atomic = lane_pointers._atomic_write_json
    with monkeypatch.context() as m:
        def crash(path, data):
            if path == store.targets_path:
                raise OSError("模拟最终指针写盘失败")
            return atomic(path, data)
        m.setattr(lane_pointers, "_atomic_write_json", crash)
        with pytest.raises(OSError, match="写盘失败"):
            publish()
    assert len(remote) == 1 and not store.targets_path.exists()
    immutable = {p: p.read_bytes() for p in store.releases_dir.glob("*/*.json")}
    assert len(immutable) == 5
    publish()
    assert len(remote) == 1 and store.targets_path.is_file()
    assert immutable == {p: p.read_bytes() for p in store.releases_dir.glob("*/*.json")}


def test_remote_reader_uses_private_repo_fresh_cache_and_raw_bytes(monkeypatch):
    import sys
    from types import SimpleNamespace
    visibility, dirs, raw = [1], [], b"\xef\xbb\xbf{}\n"
    monkeypatch.setenv("MODELSCOPE_TOKEN", "synthetic")
    monkeypatch.setenv("FEED_REPO_ID", "synthetic/private")
    hub = SimpleNamespace(get_dataset=lambda **kw: {"Visibility": visibility[0]})
    monkeypatch.setitem(sys.modules, "modelscope.hub.api", SimpleNamespace(HubApi=lambda **kw: hub))
    monkeypatch.setitem(sys.modules, "modelscope.hub.errors", SimpleNamespace(NotExistError=KeyError))
    def get(**kw):
        assert kw["dataset_id"] == "synthetic/private" and kw["token"] == "synthetic"
        assert kw["revision"] == "master" and not kw["local_files_only"]
        dirs.append(kw["local_dir"])
        path = Path(kw["local_dir"]) / kw["file_path"]
        path.write_bytes(raw)
        return path
    monkeypatch.setitem(sys.modules, "modelscope.hub.file_download", SimpleNamespace(dataset_file_download=get))
    assert pub._remote_feed_sha() == pub._remote_feed_sha() == hashlib.sha256(raw).hexdigest()
    assert dirs[0] != dirs[1] and not any(Path(d).exists() for d in dirs)
    visibility[0] = 5
    with pytest.raises(ValueError, match="私有"):
        pub._remote_feed_sha()


def test_sdk_ambiguous_not_found_never_treated_as_confirmed_absence(monkeypatch):
    import sys
    from types import SimpleNamespace
    monkeypatch.setenv("MODELSCOPE_TOKEN", "synthetic")
    monkeypatch.setenv("FEED_REPO_ID", "synthetic/private")
    def unavailable(*args, **kwargs):
        raise TimeoutError("目录不可读")
    def download(**kwargs):
        raise KeyError("SDK 折叠后的 NotExistError")
    hub = SimpleNamespace(get_dataset=lambda **kw: {"Visibility": 1}, get_dataset_files=unavailable)
    monkeypatch.setitem(sys.modules, "modelscope.hub.api", SimpleNamespace(HubApi=lambda **kw: hub))
    monkeypatch.setitem(sys.modules, "modelscope.hub.errors", SimpleNamespace(NotExistError=KeyError))
    monkeypatch.setitem(sys.modules, "modelscope.hub.file_download", SimpleNamespace(dataset_file_download=download))
    with pytest.raises(TimeoutError):
        pub._remote_feed_sha()
    hub.get_dataset_files = lambda *a, **k: [{"Path": "latest_picks.json"}]
    with pytest.raises(RuntimeError, match="禁止盲重传"):
        pub._remote_feed_sha()
    hub.get_dataset_files = lambda *a, **k: []
    with pytest.raises(FileNotFoundError):
        pub._remote_feed_sha()


def test_cli_recovers_frozen_transaction_before_rebuild(sandbox, monkeypatch):
    feed, store, out, remote, publish = sandbox
    monkeypatch.setattr(pub, "SNAPSHOTS", out.parent)
    day = pub.date.fromisoformat(DAY)
    pub.state_write(out.parent / f"run_status_{day}.json", {
        "live": {"pending_publish": True, "wave_receipt": {"scheduled_at_utc": "2026-12-26T03:40:00Z"}}})
    monkeypatch.setattr(pub, "LANE_STORE_DIR", store.root_dir)
    monkeypatch.setattr(pub, "load_env", lambda: None)
    monkeypatch.setattr(pub, "report_failure", lambda *a, **k: None)
    uploaded = pub.upload_feed
    def lose_ack(*a, **k):
        uploaded(*a, **k)
        raise TimeoutError("已上传，回执丢失")
    with monkeypatch.context() as m:
        m.setattr(pub, "build_feed", lambda *a, **k: copy.deepcopy(feed))
        m.setattr(pub, "upload_feed", lose_ack)
        assert pub.main(["--slot", "live", "--date", DAY, "--local-out", str(out)]) == 1
    def no_rebuild(*a, **k):
        pytest.fail("冻结事务应在 build_feed 之前恢复")
    monkeypatch.setattr(pub, "build_feed", no_rebuild)
    assert pub.main(["--slot", "live", "--date", DAY, "--local-out", str(out)]) == 0
    assert remote == [out.read_bytes()]


def test_acknowledged_upload_with_stale_or_foreign_readback_never_reuploaded(sandbox, monkeypatch):
    feed, store, out, remote, publish = sandbox
    publish()
    original, targets = out.read_bytes(), store.targets_path.read_bytes()
    previous = hashlib.sha256(original).hexdigest()
    feed['picks'][0]['line'] = .75
    read = pub._remote_feed_sha
    with monkeypatch.context() as m:
        m.setattr(pub, "sleep", lambda _: None)
        m.setattr(pub, "_remote_feed_sha", lambda: previous)
        with pytest.raises(ValueError, match="远端读回"):
            publish()
        assert len(remote) == 2
        frozen = remote[-1]
        feed["next_refresh"] = {"label":"重试时钟已漂移"}
        for observed in (previous, 'f'*64):
            m.setattr(pub, "_remote_feed_sha", lambda: observed)
            with pytest.raises(ValueError, match="远端读回"):
                publish()
            assert len(remote) == 2 and store.targets_path.read_bytes() == targets and out.read_bytes() == original
    publish()
    assert remote == [original, frozen] and out.read_bytes() == frozen


def test_bounded_readback_recovers_timeout_then_stale(sandbox, monkeypatch):
    feed, store, out, remote, publish = sandbox
    publish()
    old = hashlib.sha256(out.read_bytes()).hexdigest()
    feed["picks"][1]["line"] = .75
    read = pub._remote_feed_sha
    errors = iter([TimeoutError("暂态"), old, None])
    def eventually():
        if len(remote) == 1:
            return old
        val = next(errors)
        if isinstance(val, Exception):
            raise val
        return val or read()
    monkeypatch.setattr(pub, "_remote_feed_sha", eventually)
    monkeypatch.setattr(pub, "sleep", lambda _: None)
    publish()
    assert len(remote) == 2 and remote[-1] == out.read_bytes()


def test_lane_input_unknown_vs_empty_and_scoped_error(sandbox):
    feed, store, out, _, publish = sandbox
    publish()
    initial = store.load_targets()["lanes"]
    feed["daily_status"] = {DAY: {"early_state": "failed", "early_error": "early failed",
                                 "last_error": "early failed", "live_review_state": "done"}}
    feed["jc_parlay"]["by_date"][DAY] = {"status":"missing_data", "parlays":[]}
    feed["ww_win_dd"]["by_date"][DAY] = {"status":"done_empty", "picks":[]}
    feed["zc_lottery"] = {"issues":[]}
    publish()
    lanes = store.load_targets()["lanes"]
    for lane in ("jc_big5_2x1", "zc_leadgen"):
        assert lanes[lane]["active_release_id"] == initial[lane]["active_release_id"]
        assert lanes[lane]["status"] == "STALE" and "UNKNOWN" in lanes[lane]["error"]
    assert lanes["big5_live"]["status"] == "READY" and lanes["big5_early"]["status"] == "STALE"
    assert lanes["ww_win_dd"]["status"] == "EMPTY"


def test_per_lane_addon_markers_override_unscoped_status(tmp_path):
    day = pub.date.fromisoformat(DAY)
    for name, doc in {
        f'ww_win_dd_{day}':{'picks':[{'id':45}]}, f'jc_parlay_{day}':{'parlays':[]},
        f'addons_status_{day}':{'status':'failed'}, f'addons_ww_status_{day}':{'status':'computed'},
        f'addons_jc_status_{day}':{'status':'failed'},
    }.items():
        pub.state_write(tmp_path / (name+'.json'), doc)
    (tmp_path / "addons_status_2026-12-24.json").write_text("bad")
    result = pub._load_addons_feed(tmp_path, day)
    assert result['ww_win_dd']['by_date'][DAY]['picks'] == [{'id':45}]
    assert result['jc_parlay']['by_date'][DAY]['status'] == 'failed'


def test_hung_reader_obeys_absolute_budget_without_upload(sandbox, monkeypatch):
    from threading import Event
    _, store, out, remote, publish = sandbox
    release = Event()
    def delayed():
        release.wait(3)
        raise FileNotFoundError
    monkeypatch.setattr(pub, "_remote_feed_sha", delayed)
    monkeypatch.setattr(pub, "_READBACK_SECONDS", .05)
    start = pub.monotonic()
    try:
        with pytest.raises(TimeoutError):
            publish()
        assert pub.monotonic() - start < 1 and not remote and not out.exists() and not store.targets_path.exists()
    finally:
        release.set()


def test_remote_newer_content_blocks_new_write(sandbox, monkeypatch):
    feed, store, out, remote, publish = sandbox
    publish()
    old = out.read_bytes(), store.targets_path.read_bytes()
    remote.append(b"newer remote writer")
    feed["picks"][0]["line"] = .75
    with pytest.raises(ValueError, match="禁止覆盖"):
        publish()
    assert remote[-1] == b"newer remote writer" and (out.read_bytes(), store.targets_path.read_bytes()) == old


def test_zc_reports_empty_only_for_real_no_action(sandbox):
    feed, store, out, _, publish = sandbox
    for reason, observed in [("below_threshold", "DONE_EMPTY"), ("missing_data", "UNKNOWN")]:
        feed["zc_lottery"] = {"issues":[{"status":"skipped_chaotic", "rj9_reason":reason, "sfc14_reason":reason}]}
        result = publish()["lane_release_status"]["lanes"]["zc_leadgen"]
        assert result["observation"] == observed
        assert result["status"] == ("EMPTY" if reason == "below_threshold" else "STALE")


def test_live_zero_scores_is_not_a_completed_empty_wave(sandbox):
    feed, store, out, _, publish = sandbox
    publish()
    feed["picks"] = [p for p in feed["picks"] if p["slot"] == "early"]
    today = {"live_review_state":"done", "has_live_snapshot":True, "live_verified_match_count":8,
             "live_waves_total":2, "last_wave_receipt":{"scanned_matches":0}}
    feed["daily_status"] = {DAY:today}
    assert publish()["lane_release_status"]["lanes"]["big5_live"]["observation"] == "UNKNOWN"
    today["last_wave_receipt"]["scanned_matches"] = 3
    assert publish()["lane_release_status"]["lanes"]["big5_live"]["observation"] == "DONE_EMPTY"
