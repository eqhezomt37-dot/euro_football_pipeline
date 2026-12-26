"""在隔离目录验证真实旁路；不访问生产、真实模型及远端。"""
import json
from datetime import date, datetime, timezone
from hashlib import sha256

import pandas as pd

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
