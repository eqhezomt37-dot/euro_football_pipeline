"""隔离演练；两套目录、地址和指针均为合成资产，不连接真实发布目标。"""
from copy import deepcopy
from hashlib import sha256
import json
import os
import subprocess
import sys
from time import perf_counter
from pathlib import Path

import pytest

from app import publish_to_modelscope as pub
from products.settlement import SCORE_UNIT, settle, settlement_pnl
from release import m4_01_release_bundle as bundle
from release.release_guard import ProductionPointer, RegistrySnapshot

DAY = "2026-05-12"


def _files(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_shadow_pause_restart_five_lanes_and_historical_rollback(tmp_path, monkeypatch):
    from test_v4_m4_01_release_bundle import _bundle  # 与锁包权威单测共享 fixture。

    # 仅替换网络边界：真实发布器仍执行 prepared、远端字节读回和指针 CAS。
    roots = {side: tmp_path / side for side in ("serving", "shadow")}
    stores = {s: pub.LanePointerStore(r / "pointers") for s, r in roots.items()}
    endpoints = {s: f"test-only/{s}" for s in roots}
    remotes = {addr: [] for addr in endpoints.values()}
    monkeypatch.delenv("V4_M06_ARCHIVE_ROOT", raising=False)
    monkeypatch.delenv("MODELSCOPE_TOKEN", raising=False)

    def upload(path, *, attempts):
        assert attempts == 1
        remotes[os.environ["FEED_REPO_ID"]].append(path.read_bytes())

    def readback():
        history = remotes[os.environ["FEED_REPO_ID"]]
        if not history:
            raise FileNotFoundError
        return sha256(history[-1]).hexdigest()

    monkeypatch.setattr(pub, "_remote_feed_sha", readback)
    monkeypatch.setattr(pub, "upload_feed", upload)
    for root in roots.values():
        root.mkdir()
    feed = {"schema_version": 1, "current_sales_date": DAY,
            "picks": [{"pick_id": slot, "slot": slot, "line": 2.25} for slot in ("early", "live")],
            "ww_win_dd": {"by_date": {DAY: {"picks": [{"id": "WW"}]}}},
            "jc_parlay": {"by_date": {DAY: {"parlays": [{"id": "JC"}]}}},
            "zc_lottery": {"issues": [{"draw_num": "ZC"}]}}

    def publish(side, doc, identities):
        monkeypatch.setenv("FEED_REPO_ID", endpoints[side])
        monkeypatch.setattr(pub, "SNAPSHOTS", roots[side] / "snapshots")
        return pub._publish_verified(doc, roots[side] / "feed.json", stores[side], "early", identities)

    lanes = tuple(stores["shadow"].load_targets()["lanes"])
    incumbent, blobs, locks = {}, {}, {}
    for lane in lanes:
        base, assets = _bundle(product=lane)
        incumbent[lane] = bundle.bundle_identity(base)
        locks[incumbent[lane]] = base
        blobs.update(assets)
    lane = "big5_early"
    old = locks[incumbent[lane]]
    new, new_blobs = _bundle(product=lane, predecessor=old, changes=("model", "policy"), kind=bundle.RESEARCH)
    candidate = bundle.bundle_identity(new)
    blobs.update(new_blobs)
    locks[candidate] = new
    bundle.validate_bundle(new, blobs, expected_sha256=candidate, rollback=old)
    ids = {k: {"declared_package_sha256": v} for k, v in incumbent.items()}
    publish("serving", feed, ids)
    serving_before = _files(roots["serving"]), tuple(remotes[endpoints["serving"]])
    publish("shadow", feed, ids)
    store = stores["shadow"]
    before = store.load_targets()["lanes"]
    assert set(before) == {"big5_early", "big5_live", "ww_win_dd", "jc_big5_2x1", "zc_leadgen"}
    assert all(row["status"] == "READY" for row in before.values())
    next_ids = {**ids, lane: {"declared_package_sha256": candidate}}
    with monkeypatch.context() as m:
        # 进程在准备后、远端动作前停止；重新开进程时只认已有事务。
        def pause(*args, **kwargs):
            raise ValueError("shadow paused")
        m.setattr(pub, "_remote_feed_sha", pause)
        with pytest.raises(ValueError, match="shadow paused"):
            publish("shadow", feed, next_ids)
    journal = lambda: json.loads((store.root_dir / "publication.json").read_text("utf-8-sig"))
    plan = journal()
    assert plan["status"] == "prepared" and plan["repo"] == endpoints["shadow"]
    assert store.load_targets()["lanes"] == before
    stores["shadow"] = pub.LanePointerStore(store.root_dir)
    monkeypatch.setenv("FEED_REPO_ID", endpoints["serving"])
    with pytest.raises(ValueError, match="远端身份不匹配"):
        pub._publish_verified(None, roots["shadow"] / "feed.json", store, "early", {})
    publish("shadow", None, {})
    publish("shadow", feed, next_ids)
    after = store.load_targets()["lanes"]
    assert journal()["key"] == plan["key"] and journal()["status"] == "verified_remote"
    assert journal()["remote_sha256"] == sha256(remotes[endpoints["shadow"]][-1]).hexdigest()
    assert len(remotes[endpoints["shadow"]]) == 2 and [k for k in lanes if after[k] != before[k]] == [lane]

    # 先验证旧模型/策略的真实合成字节，再对影子发布 pointer 做单线 CAS 回退。
    snapshot = RegistrySnapshot(2, tuple(ProductionPointer(k, candidate if k == lane else v)
                                          for k, v in incumbent.items()))
    for role in ("model", "policy"):
        key = next(a.key for a in old.lock.artifacts if a.role == role)
        with pytest.raises(ValueError):
            bundle.rehearse_rollback(snapshot, locks, {**blobs, key: b"corrupt"}, product=lane)
    drill = bundle.rehearse_rollback(snapshot, locks, blobs, product=lane)
    restored = store.rollback_lane(lane, target_release_id=before[lane]["active_release_id"],
                                   expected_rev=after[lane]["rev"])
    with pytest.raises(ValueError, match="代次冲突"):
        store.rollback_lane(lane, target_release_id=restored["active_release_id"], expected_rev=after[lane]["rev"])
    record_path = store.releases_dir / lane / (restored["active_release_id"] + ".json")
    original_record = record_path.read_bytes()
    record = json.loads(original_record.decode("utf-8-sig"))
    assert record["payload"]["identity"]["declared_package_sha256"] == drill.target_sha256 == incumbent[lane]
    assert restored["rolled_back_from"] == after[lane]["active_release_id"]
    assert restored["artifact_sha256"] == before[lane]["artifact_sha256"]

    # 使用恢复的选单和修订后的 90 分钟事实重结算，旧版发布记录不可被重写。
    current = deepcopy(feed)
    pick = record["payload"]["picks"][0]
    def settled(goals):
        unit = SCORE_UNIT[settle(goals, pick["line"])]
        return {"pick_id": pick["pick_id"], "unit": unit, "water": float(settlement_pnl(unit, .80))}
    for goals, expected in [(2, (-.5, -.5)), (3, (1., .8))]:
        row = settled(goals)
        assert (row["unit"], row["water"]) == expected
        current["addons_recap"] = {"football_settled": [row]}
        result = publish("shadow", current, ids)
        assert result["addons_recap"]["football_settled"] == [row]
        before_retry = _files(roots["shadow"]), len(remotes[endpoints["shadow"]])
        publish("shadow", current, ids)
        assert before_retry == (_files(roots["shadow"]), len(remotes[endpoints["shadow"]]))
        assert json.loads(remotes[endpoints["shadow"]][-1])["addons_recap"]["football_settled"] == [row]
    assert record_path.read_bytes() == original_record
    assert all(store.load_targets()["lanes"][k] == before[k] for k in lanes if k != lane)
    assert serving_before == (_files(roots["serving"]), tuple(remotes[endpoints["serving"]]))


@pytest.mark.parametrize("target_status", ["READY", "EMPTY"])
def test_rollback_restores_published_state_and_isolates_lanes(tmp_path, target_status):
    store = pub.LanePointerStore(tmp_path)
    lane = "big5_early"
    for name in store.load_targets()["lanes"]:
        status = target_status if name == lane else "READY"
        payload = {"picks": [] if status == "EMPTY" else [name]}
        store.commit_lane(name, release_id="first", status=status, expected_rev=0,
                          artifact_sha256=sha256(json.dumps(payload).encode()).hexdigest(), payload=payload)
    store.mark_lane_failed("ww_win_dd", expected_rev=1, error="offline")
    old = store.load_targets()["lanes"][lane]
    store.commit_lane(lane, release_id="second", status="READY", expected_rev=1,
                      artifact_sha256="b" * 64, payload={"picks": ["second"]})
    before = store.load_targets()["lanes"]
    other_lanes = {k: v for k, v in before.items() if k != lane}
    originals = _files(store.releases_dir)

    # 两次回到同一目标：代次递增，但发行内容、原发行时刻与其余四线均不变。
    for rev, previous in [(2, "second"), (3, "first")]:
        restored = store.rollback_lane(lane, target_release_id="first", expected_rev=rev)
        assert restored == {**old, "rev": rev + 1, "rolled_back_from": previous}
        assert store.load_targets()["lanes"] == {**other_lanes, lane: restored}
        assert _files(store.releases_dir) == originals
    pointer = store.targets_path.read_bytes()
    with pytest.raises(ValueError, match="代次冲突"):
        store.rollback_lane(lane, target_release_id="first", expected_rev=3)
    with pytest.raises(FileNotFoundError):
        store.rollback_lane(lane, target_release_id="absent", expected_rev=4)
    assert store.targets_path.read_bytes() == pointer


@pytest.mark.parametrize(("field", "bad"), [
    ("lane", "big5_live"), ("release_id", "other"),
    ("status", None), ("status", 1), ("status", "FAILED"), ("status", "STALE"),
    ("committed_at_utc", None), ("committed_at_utc", 123),
    ("committed_at_utc", "2026-02-30T12:00:00Z"), ("committed_at_utc", "2026-04-01T12:00:00"),
    ("committed_at_utc", "2026-04-01T12:00:00+08:00"),
    ("artifact_sha256", None), ("artifact_sha256", 1), ("artifact_sha256", "a" * 63),
    ("artifact_sha256", "z" * 64),
])
def test_rollback_rejects_invalid_record_without_pointer_write(tmp_path, field, bad):
    store = pub.LanePointerStore(tmp_path)
    lane = "big5_early"
    for rev, rid in enumerate(("old", "current")):
        store.commit_lane(lane, release_id=rid, expected_rev=rev, artifact_sha256="a" * 64, payload={})
    record_path = store.releases_dir / lane / "old.json"
    doc = json.loads(record_path.read_bytes())
    if bad is None:
        del doc[field]  # 不提供必填字段。
    else:
        doc[field] = bad
    record_path.write_text(json.dumps(doc), encoding="utf-8-sig")
    before = store.targets_path.read_bytes(), record_path.read_bytes()
    with pytest.raises(ValueError):
        store.rollback_lane(lane, target_release_id="old", expected_rev=2)
    assert (store.targets_path.read_bytes(), record_path.read_bytes()) == before


def _isolated_wave(root):
    """分别在新解释器中跑相同的候选→正式选单→模拟远端；统计边界不含训练与网络。"""
    import pandas as pd
    import numpy as np
    from app import local_auto_refresh as refresh
    from app.release import lane_pointers
    from model.pipelines import predict_daily as daily
    from test_v4_m06_hotpath_wiring import ASOF, DAY as sale_day, frames

    base = frames()[0]
    scored = pd.concat([base.assign(match_id=np.int64(2**34 + i), fixture_id=np.int64(2**34 + i),
                                    matchup=f"A{i} vs B{i}", pair_id=f"p{i}")
                        for i in range(32)], ignore_index=True)
    scored["_score_row_id"] = np.arange(len(scored), dtype=np.int64)
    formal, selected = scored.iloc[::2].copy(), scored.iloc[::8].copy()
    feed = {"current_sales_date": str(sale_day), "picks": [
        pub.project_pick(row, sale_day, "early", "big5")[0] for row in selected.to_dict("records")],
            "daily_status": {str(sale_day): {"early_state": "done"}}}
    run = {"run_id": "shadow-benchmark", "input_snapshot": "fixed-input",
           "scheduled_at": ASOF.isoformat(), "executed_at": ASOF.isoformat(), "data_asof": ASOF.isoformat()}
    remote = {}
    with pytest.MonkeyPatch.context() as m:
        m.setattr(pub, "SNAPSHOTS", root / "snapshots")
        m.setattr(lane_pointers, "_utc_now_iso", lambda: ASOF.isoformat())
        m.setattr(pub, "_remote_feed_sha", lambda: remote.get("sha"))
        m.setattr(pub, "upload_feed", lambda path, **kw: remote.update(sha=sha256(path.read_bytes()).hexdigest()))
        m.setenv("FEED_REPO_ID", "synthetic/isolated")
        t0 = perf_counter()
        ctx = daily._m06_capture_prediction(run, scored=scored, formal=formal, selected=selected,
                                            feature_cols=["line"], active={"min_hk": .76}, package_sha="d"*64,
                                            track="early", day=sale_day, as_of=ASOF)
        staged = root / "early.csv"
        if ctx is not None:
            refresh.state_write(staged.with_suffix(".m06.json"), ctx)
        wave = {}
        refresh._m06_attach_prediction(wave, staged, ASOF, "early", sale_day)
        pub.state_write(pub.SNAPSHOTS / f"run_status_{sale_day}.json", {"early": {
            "pending_publish": True, "wave_receipt": {**wave, "scheduled_at_utc": ASOF.isoformat()}}})
        pub._publish_verified(feed, root / "out.json", pub.LanePointerStore(root / "pointers"), "early", {})
        seconds = perf_counter() - t0
    if sys.platform == "win32":
        # Windows 无 resource 模块；使用系统峰值工作集，而不是此刻的 RSS。
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (f, ctypes.c_size_t) for f in ("peak_rss", "rss", "peak_paged", "paged", "peak_nonpaged",
                                              "nonpaged", "pagefile", "peak_pagefile")]
        info = Counters()
        info.cb = ctypes.sizeof(info)
        handle = wintypes.HANDLE(-1)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(info), info.cb):
            raise ctypes.WinError()
        rss = info.peak_rss
    else:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    print(json.dumps({"seconds": seconds, "peak_rss_bytes": rss, "feed_sha": remote["sha"]}))


def test_archive_on_off_isolated_wall_and_peak_rss(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    reports = {}
    for mode in ("off", "on"):
        folder = tmp_path / mode
        folder.mkdir()
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
               "PYTHONPATH": os.pathsep.join(str(x) for x in [repo, repo / "code", repo / "tests"])}
        for var in ("MODELSCOPE_TOKEN", "V4_M06_ARCHIVE_ROOT", "V4_M06_ARCHIVE_SPOOL"):
            env.pop(var, None)
        archive = folder / "archive"
        if mode == "on":
            env.update(V4_M06_ARCHIVE_ROOT=str(archive), V4_M06_ARCHIVE_SPOOL=str(folder/"spool"))
        started = perf_counter()
        cp = subprocess.run([sys.executable, "-B", __file__, str(folder)], cwd=repo, env=env,
                            capture_output=True, text=True, timeout=90)
        assert cp.returncode == 0, cp.stderr + cp.stdout
        reports[mode] = {**json.loads(cp.stdout.splitlines()[-1]), "process_seconds": perf_counter() - started}
        if mode == "on":
            stored = archive / sha256(b"shadow-benchmark").hexdigest()
            read = lambda event: json.loads((stored / (event + ".json")).read_bytes())["record"]["payload"]
            assert [len(read(s)["rows"]) for s in ("candidates", "eligible", "ranking", "selected")] == [64, 32, 32, 8]
            assert read("publication")["remote_sha256"] == reports[mode]["feed_sha"]
        else:
            assert not archive.exists()
    assert reports["off"]["feed_sha"] == reports["on"]["feed_sha"]
    assert all(r["seconds"] > 0 and r["peak_rss_bytes"] > 0 for r in reports.values())
    print("M06 isolated synthetic 64 candidates:", json.dumps(reports))


if __name__ == "__main__":
    _isolated_wave(Path(sys.argv[1]))
