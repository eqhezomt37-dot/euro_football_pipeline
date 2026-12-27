"""在隔离目录验证真实旁路；不访问生产、真实模型及远端。"""
import json
from datetime import date, datetime, timezone
from hashlib import sha256

import pandas as pd
import pytest

pytestmark = pytest.mark.slow

from model.pipelines import predict_daily as daily
from app import local_auto_refresh as refresh, publish_to_modelscope as pub
from verification.m06_candidate_archiver import replay_archive_spool

DAY = date(2026, 12, 24)
ASOF = datetime(2026, 12, 24, 11, tzinfo=timezone.utc)


def frames():
    base = dict(kickoff_utc="2026-12-24T15:00:00+00:00", market="全场进球", market_key="goal_line",
                side_tag="over", line=2.5, hk_odds=.91, score=1.8, score_raw_odd=2.0,
                odds_source="observed", snapshot_id="snap1", odds_collected_at=ASOF.isoformat(),
                matchup="A vs B", decision_type="official_pick", stake_units=1, pair_id="pair",
                match_id=2**34, fixture_id=2**34)
    scored = pd.DataFrame([{**base, "_score_row_id":0},
                           {**base, "_score_row_id":1, "side_tag":"under", "hk_odds":.5}])
    return scored, scored.iloc[:1].copy(), scored.iloc[:1].copy()


def capture():
    scored, formal, selected = frames()
    return daily._m06_capture_prediction(
        {"run_id":"big5:sample", "input_snapshot":"raw:1", "scheduled_at":"2026-12-24T10:53:00+00:00",
         "data_asof":ASOF.isoformat(), "executed_at":ASOF.isoformat()}, scored=scored, formal=formal,
        selected=selected, feature_cols=["line"], active={"min_hk":.76}, package_sha="d"*64,
        track="early", day=DAY, as_of=ASOF)


def test_full_roster_not_reconstructed_and_real_publication(tmp_path, monkeypatch):
    root = tmp_path/"archive"
    monkeypatch.setenv("V4_M06_ARCHIVE_ROOT", str(root))
    ctx = capture()
    folder = root / sha256(ctx["run_id"].encode()).hexdigest()
    def load(stage):
        return json.loads((folder/(stage+".json")).read_bytes())["record"]["payload"]
    assert len(load("candidates")["rows"]) == 2
    assert len(load("eligible")["rows"]) == 1
    assert sum(d["eligible"] for d in load("eligible")["decisions"]) == 1
    assert len(load("selected")["rows"]) == len(load("ranking")["rows"]) == 1
    assert load("candidates")["rows"][0]["fixture_id"] == 2**34
    assert load("candidates")["rows"][0]["payload"]["timing"]["delay_bucket"] == ">5m"
    assert not (folder/"settlement.json").exists()
    staged = tmp_path / "early.csv"
    refresh.state_write(staged.with_suffix(".m06.json"), ctx)
    wave = {}
    refresh._m06_attach_prediction(wave, staged, ASOF, "early", DAY)
    assert wave["m06"] == ctx
    run_state = tmp_path/"snapshots"
    monkeypatch.setattr(pub, "SNAPSHOTS", run_state)
    pub.state_write(run_state/f"run_status_{DAY}.json", {"early":{
        "pending_publish": True, "wave_receipt":{**wave,"scheduled_at_utc":"wave1"}}})
    rows = frames()[2].to_dict("records")
    pick = pub.project_pick(rows[0], DAY, "early", "big5")[0]
    feed = {"current_sales_date":str(DAY), "picks":[pick], "daily_status":{str(DAY):{"early_state":"done"}}}
    monkeypatch.setenv("FEED_REPO_ID", "isolated/test")
    remote = {}
    monkeypatch.setattr(pub, "_remote_feed_sha", lambda:remote.get("sha"))
    def upload(path, **kw):
        remote["sha"] = sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(pub,"upload_feed",upload)
    store = pub.LanePointerStore(tmp_path/"pointers")
    out = tmp_path/"public.json"
    pub._publish_verified(feed,out,store,"early",{})
    pr = load("publication")
    assert pr["status"] == "verified_remote" and pr["remote_sha256"] == remote["sha"]
    assert pr["remote_selected_keys"] == [pick["pick_id"]]
    assert pr["timing"]["published_at"] != "UNKNOWN"
    assert "m06" not in out.read_text(encoding="utf-8-sig") and ctx["run_id"] not in out.read_text(encoding="utf-8-sig")
    before = (folder/"publication.json").read_bytes()
    pub._publish_verified(None,out,store,"early",{})
    assert before == (folder/"publication.json").read_bytes()


def test_off_or_main_disk_failure(tmp_path, monkeypatch):
    monkeypatch.delenv("V4_M06_ARCHIVE_ROOT",raising=False)
    assert capture() is None
    block = tmp_path/"not_a_directory"
    block.write_text("x")
    monkeypatch.setenv("V4_M06_ARCHIVE_ROOT",str(block))
    monkeypatch.setenv("V4_M06_ARCHIVE_SPOOL",str(tmp_path/"spool"))
    ctx = capture()
    assert ctx and list((tmp_path/"spool"/"pending").glob("*.json"))
    replay_archive_spool(tmp_path/"good", tmp_path/"spool")
    assert (tmp_path/"good"/sha256(ctx["run_id"].encode()).hexdigest()/"candidates.json").is_file()


def test_same_count_changed_quote_never_verifies_roster(tmp_path, monkeypatch):
    monkeypatch.setenv("V4_M06_ARCHIVE_ROOT",str(tmp_path))
    ctx = capture()
    item = pub.project_pick(frames()[2].to_dict("records")[0], DAY, "early","big5")[0]
    item["hk_odds"] += .01
    txn = {"m06":ctx,"repo":"isolated/test","key":"txn","remote_sha256":"a"*64,"feed_sha256":"a"*64,
           "feed":{"picks":[item]},"targets":{"lanes":{"big5_early":{"status":"READY","active_release_id":"r"}}}}
    pub._m06_publication(txn,"verified_remote")
    folder = tmp_path/sha256(ctx["run_id"].encode()).hexdigest()
    assert not (folder/"publication.json").exists()
    provisional, = (folder/"observations").glob("publication.*")
    payload = json.loads(provisional.read_bytes())["record"]["payload"]
    assert payload["status"]=="UNKNOWN" and payload["timing"]["published_at"]=="UNKNOWN"


def test_real_prediction_entry_capture_not_required_for_business(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from numpy import asarray
    scored = frames()[0].assign(kind="total", mcat="goal", option=["大","小"])
    match = {"match_id":2**34,"fixture_id":2**34,"kickoff_bj":"2026-12-24 23:00",
             "odds_source":"observed","snapshot_id":"s","odds_collected_at":ASOF.isoformat(),
             "matchup":"A vs B","league":"英超"}
    monkeypatch.setattr(daily,"load_active_deployment",lambda _:{"prod":"demo","thresholds":{"regular":1.1}})
    monkeypatch.setattr(daily,"get_spec",lambda _:SimpleNamespace(engine="v2",feature_set="s"))
    monkeypatch.setattr(daily,"resolve_deployed_package",lambda *a,**k:{"meta":{},"package_sha256":"d"*64})
    monkeypatch.setattr(daily,"_resolved_predictor",lambda *a:SimpleNamespace(
        predict_batch=lambda x,**k:(asarray([1.8]*len(x)),{"elapsed_ms":1})))
    monkeypatch.setattr(daily,"get_feature_set",lambda _: ([],None))
    monkeypatch.setattr(daily,"load_v2_history_state",lambda *_:{})
    monkeypatch.setattr(daily,"_discover_v2_sales_day_matches",lambda *a,**k:[match])
    monkeypatch.setattr(daily,"evaluate_match_preflight_gate",lambda *a,**k:([match],[]))
    monkeypatch.setattr(daily,"build_v2_prematch_rows",lambda *a,**k:scored.copy())
    monkeypatch.setattr(daily,"_notify_prematch_health_alerts",lambda *a,**k:None)
    monkeypatch.setattr(daily,"attach_peer_bookmaker_quotes",lambda *a,**k:pd.DataFrame())
    monkeypatch.setattr(daily,"build_match_explanation_card",lambda *a:{})
    staged = tmp_path/"scheduled.csv"
    kwargs = dict(csv_out=staged,no_report=True,as_of_utc=ASOF,track="early",db_path=tmp_path/"unused")
    monkeypatch.delenv("V4_M06_ARCHIVE_ROOT",raising=False)
    daily.run_daily_v2(DAY, **kwargs)
    before = staged.read_bytes()
    assert not staged.with_suffix(".m06.json").exists()
    monkeypatch.setenv("V4_M06_ARCHIVE_ROOT",str(tmp_path/"archive"))
    daily.run_daily_v2(DAY, **kwargs)
    assert before == staged.read_bytes()
    receipt = {}
    refresh._m06_attach_prediction(receipt,staged,ASOF,"early",DAY)
    ctx = receipt["m06"]
    assert ctx["archive_receipts"]["header"]["storage"] == "ARCHIVED"
    folder = tmp_path/"archive"/sha256(ctx["run_id"].encode()).hexdigest()
    assert json.loads((folder/"eligible.json").read_bytes())["record"]["payload"]["decisions"][1]["reject_reason"] == "water_missing_or_below_floor"


def test_rank_capture_matches_actual_selector_sorted_view_not_threshold_position(tmp_path, monkeypatch):
    """捕获调用真 selector 时产生的截断前排序，验证同分、稳定键、市场分档不改原排序。"""
    from model.core.selector import split_tiers_by_policy
    scored = frames()[0].assign(market=["客角","主盘"],hk_odds=.88)
    scored = pd.concat([scored,scored.iloc[:1].assign(_score_row_id=2, market_key="z",pair_id="p3",score=1.7)],ignore_index=True)
    scored = scored.iloc[[2,1,0]]
    captured = []
    real_sort = pd.DataFrame.sort_values
    def observe(self, by, *a, **kw):
        frame = real_sort(self,by,*a,**kw)
        if isinstance(by,list) and by and by[0]=="score" and "_score_row_id" in frame:
            captured.append(frame["_score_row_id"].tolist())
        return frame
    with monkeypatch.context() as hooks:
        hooks.setattr(pd.DataFrame,"sort_values",observe)
        act,ref,_ = split_tiers_by_policy(scored,thresholds={"regular":1.9,"reference":1.65},
                                           market_regular_thresholds={"客角":1.7})
    monkeypatch.setenv("V4_M06_ARCHIVE_ROOT",str(tmp_path))
    ctx = daily._m06_capture_prediction({"run_id":"r","input_snapshot":"s","data_asof":ASOF.isoformat()},
            scored=scored,formal=scored,selected=pd.concat([act,ref]),feature_cols=["line"],active={},
            package_sha="a"*64,track="early",day=DAY,as_of=ASOF)
    folder=tmp_path/sha256(b"r").hexdigest()
    def read(name):
        return json.loads((folder/(name+".json")).read_bytes())["record"]["payload"]["rows"]
    rid_by_key = {r["key"]:i for r,i in zip(read("candidates"),scored["_score_row_id"])}
    assert [rid_by_key[r["key"]] for r in read("ranking")] == captured[0]
    assert "selected" in ctx["archive_receipts"]


def test_big5_settlements_preserve_exact_run_contract_and_revisions(tmp_path, monkeypatch):
    from app import cloud_scheduler as cloud
    from verification import m06_candidate_archiver as archive

    root, spool, snapshots = (tmp_path / n for n in ("primary", "spool", "snapshots"))
    monkeypatch.setenv("V4_M06_ARCHIVE_ROOT", str(root))
    monkeypatch.setenv("V4_M06_ARCHIVE_SPOOL", str(spool))
    monkeypatch.setattr(refresh, "SNAPSHOTS", snapshots)
    monkeypatch.setattr(pub, "LOCAL_OUT", tmp_path / "latest.json")
    ctx = capture()
    staged = tmp_path / "wave.csv"
    handoffs = snapshots / "audit" / "m06_handoff" / "big5"
    item = pub.project_pick(frames()[2].to_dict("records")[0], DAY, "early", "big5")[0]
    for run in (ctx, {**ctx, "run_id": "other-wave", "input_snapshot": "other-snapshot",
                      "expected_picks": [[item["pick_id"], item["line"], 0.99, item["stake_units"]]]}):
        refresh.state_write(staged.with_suffix(".m06.json"), run)
        refresh._m06_attach_prediction({}, staged, ASOF, "early", DAY, handoffs=handoffs)
    # 较晚同日状态不覆盖早先波次。一条坏回执、一条不同水位均不能污染匹配或中断其他线。
    (handoffs / str(DAY) / "000-invalid.json").write_text("broken", encoding="utf8")
    item.update(outcome="win", actual_text="⚽ 3:1")
    feed = {"current_sales_date": str(DAY), "picks": [{"section": "big5", "slot": "early",
            "sales_date": str(DAY), "pick_id": "bad", "line": []}, item]}
    refresh.state_write(pub.LOCAL_OUT, feed)
    with monkeypatch.context() as hooks:
        hooks.setattr(archive, "_persist_event", lambda *_: (_ for _ in ()).throw(OSError("disk full")))
        refresh._m06_collect_settlements()
        refresh._m06_collect_settlements()
    assert len(list((spool/"pending").glob("*.json"))) == 1
    cloud._m06_maintain()
    assert not list((spool/"pending").glob("*.json"))
    folder = root / sha256(ctx["run_id"].encode()).hexdigest()
    obs, = (folder/"observations").glob("settlement.*.json")
    original = obs.read_bytes()
    event = json.loads(original)["record"]
    row, = event["payload"]["rows"]
    assert (event["run_id"], event["input_snapshot"]) == (ctx["run_id"], ctx["input_snapshot"])
    assert row["result"]["outcome"] == "win" and row["key"] == item["pick_id"]
    assert row["ready_at"] == "UNKNOWN" and row["revision_reason"] == "UNKNOWN"
    assert row["result_version_sha256"] and not event["payload"]["complete"]
    assert not (root/sha256(b"other-wave").hexdigest()).exists()
    refresh._m06_collect_settlements()
    assert list((folder/"observations").glob("settlement.*.json")) == [obs]
    item.update(outcome="push", actual_text="⚽ 2:0", revision_reason="official correction")
    refresh.state_write(pub.LOCAL_OUT, feed)
    refresh._m06_collect_settlements()
    versions = [json.loads(p.read_bytes())["record"]["payload"]["rows"][0]
                for p in (folder/"observations").glob("settlement.*.json")]
    assert len({r["result_version_sha256"] for r in versions}) == 2 and obs.read_bytes() == original
    assert any(r["revision_reason"] == "official correction" for r in versions)
    assert not (folder/"settlement.json").exists() and not (folder/"sealed.json").exists()


def test_periodic_restart_replays_and_seals_only_with_real_maturity(tmp_path, monkeypatch):
    import subprocess
    import sys
    from app import cloud_scheduler as cloud
    from verification import m06_candidate_archiver as archive

    root = tmp_path / "primary"
    spool = tmp_path / "spool"
    monkeypatch.setenv("V4_M06_ARCHIVE_ROOT", str(root))
    monkeypatch.setenv("V4_M06_ARCHIVE_SPOOL", str(spool))
    ctx = capture()
    key = ctx["expected_picks"][0][0]
    digest = "b"*64
    pub._m06_emit(ctx, "publication", {"status": "verified_remote", "remote_selected_keys": [key],
                  "release_id": "mock", "remote_ref": "mock://isolated", "payload_sha256": digest, "remote_sha256": digest})
    # 单独提供合成的权威首次可用时间。旧看板本身不具备这个字段，不能从刷新时间猜测。
    with monkeypatch.context() as hooks:
        hooks.setattr(archive, "_persist_event", lambda *_: (_ for _ in ()).throw(OSError("disk full")))
        res = pub._m06_emit(ctx, "settlement", {"input_snapshot": ctx["input_snapshot"], "complete": True,
                  "source_ref": "synthetic:mature_result", "rows": [{"key": key, "period": "regulation_90",
                  "last_kickoff_at": "2026-12-24T15:00:00+00:00", "ready_at": "2026-12-24T18:00:00+00:00",
                  "mature": True, "result": {"unit": 1}}]})
        assert res["storage"] == "SPOOLED"
    # 运行与 direct scheduler 相同的入口；无 pytest 的 sys.path，也不访问 SQLite/SDK/生产。
    cmd = [sys.executable, "-I", "-B", "-c", "import runpy; d=runpy.run_path('code/app/cloud_scheduler.py'); d['_m06_sidecar']('maintenance')"]
    subprocess.run(cmd, cwd=cloud.ROOT, check=True)
    seal = root/sha256(ctx["run_id"].encode()).hexdigest()/"sealed.json"
    before = seal.read_bytes()
    assert json.loads(before)["capture_status"] == "CAPTURED"
    cloud._m06_maintain()
    assert seal.read_bytes() == before


def test_sidecars_off_and_after_normal_settle_publish(tmp_path, monkeypatch):
    from app import cloud_scheduler as cloud
    monkeypatch.delenv("V4_M06_ARCHIVE_ROOT", raising=False)
    monkeypatch.setattr(pub, "LOCAL_OUT", tmp_path/"does-not-exist")
    with monkeypatch.context() as hooks:
        hooks.setattr(cloud.subprocess, "run", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("OFF spawned")))
        cloud._m06_sidecar("maintenance")
        cloud._m06_maintain()
        refresh._m06_collect_settlements()
    seen = []
    monkeypatch.setattr(refresh, "SNAPSHOTS", tmp_path)
    monkeypatch.setattr(refresh, "_run_light_settle", lambda: seen.append("settled"))
    monkeypatch.setattr(refresh, "run_command", lambda cmd, timeout: seen.append("published"))
    monkeypatch.setattr(refresh, "_m06_sidecar", seen.append)
    refresh.run_refresh("settle", DAY)
    assert seen == ["settled", "published", "settlement"]


def test_scheduler_only_maintains_after_due_jobs_never_on_dry_run(tmp_path, monkeypatch):
    from app import cloud_scheduler as cloud

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 25, 14, 5, tzinfo=cloud.BJT).astimezone(tz)

    due = {"kind": "settle", "job_key": "settle:prior", "at": Clock.now(cloud.BJT), "fixtures": []}
    monkeypatch.setattr(cloud, "datetime", Clock)
    monkeypatch.setattr(cloud, "load_env", lambda: None)
    monkeypatch.setattr(cloud, "build_plan", lambda *a, **kw: [due])
    seen = []
    monkeypatch.setattr(cloud, "run_job", lambda *a: seen.append("normal"))
    monkeypatch.setattr(cloud, "_m06_sidecar", seen.append)
    assert cloud.main(["--dry-run", "--date", "2026-12-24"]) == 0 and not seen
    assert cloud.main(["--once", "--date", "2026-12-24"]) == 0
    assert seen == ["normal", "maintenance"]
