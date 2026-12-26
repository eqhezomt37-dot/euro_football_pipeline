"""三条扩展线真实入口；SQLite、SDK、快照与模型输入均为隔离合成件。"""
from datetime import date, datetime
import hashlib
import json
import sqlite3

from app import publish_to_modelscope as pub
from ingest.sync_sporttery_zc import init_zc_tables
from model.pipelines import predict_addons as addons

DAY = date(2026, 6, 20)
AT = datetime(2026, 6, 20, 19, tzinfo=addons.BJT)


def rows():
    return [dict(match_id=str(2**33+i), round_no=2 if i==2 else 12, league="英超",
                 home_team="主"+str(i),away_team="客"+str(i),kickoff_bjt="2026-06-21T01:00:00+08:00",
                 kickoff_utc="2026-06-20T17:00:00+00:00",ah_line=-1.5, b365_h=1.6,b365_d=4,b365_a=6,
                 p7=[.02,.03,.05,.15,.25,.25,.25],p7_ww=[.02,.03,.05,.15,.25,.25,.25],
                 p7_jc=[.02,.03,.05,.15,.25,.25,.25]) for i in range(3)]


def early(tmp, monkeypatch, missing_jc=False):
    for f in ("jc_big5_lin_avg.joblib", "ww_win_dd_ens.joblib"):
        (tmp/f).write_bytes(b"stub")
    monkeypatch.setattr(addons,"load_addon",lambda *_:{})
    monkeypatch.setattr(addons,"_prepare_big5_early_state",lambda *a,**k:{"m06_roster":([],[])})
    monkeypatch.setattr(addons,"_score_single_early_lane",lambda *_:rows())
    monkeypatch.setattr(addons,"_load_onsale_batch",lambda *_:[])
    monkeypatch.setattr(addons,"_match_onsale_rows",lambda rs,*a:({} if missing_jc else
                    {i:{**r,"had_h":1.6,"had_d":4,"had_a":6} for i,r in enumerate(rs)},[]))
    return addons.run_early_addons(DAY,snapshots_dir=tmp,addons_dir=tmp,as_of=AT)


def zc_summer(tmp,monkeypatch):
    lot = tmp/"zc.db"
    with sqlite3.connect(lot) as conn:
        init_zc_tables(conn)
        conn.execute("INSERT INTO zc_onsale_issues(draw_num,sale_end_time,fetched_at) VALUES ('26101','2026-06-20 22:00:00','2026-06-20 18:50:00')")
        conn.executemany("INSERT INTO zc_onsale_matches(draw_num,match_num,match_name) VALUES ('26101',?,'友谊赛')",
                         [(i,) for i in range(1,15)])
    (tmp/"zc_leadgen_base.joblib").write_bytes(b"stub")
    monkeypatch.setattr(addons,"load_addon",lambda *_:{})
    return addons.run_zc_issue("26101",main_db=tmp/"absent",lottery_db=lot,addons_dir=tmp,snapshots_dir=tmp,as_of=AT)


def bound(tmp, lane, doc):
    ctx = pub._addon_binding(tmp, lane, doc)
    return ctx, hashlib.sha256(ctx["run_id"].encode()).hexdigest()


def payload(path):
    return json.loads(path.read_bytes())["record"]["payload"]


def test_real_addon_run_preserves_outputs_archives_before_selection_and_publishes(tmp_path, monkeypatch):
    tmp = tmp_path
    monkeypatch.delenv("V4_M06_ARCHIVE_ROOT",raising=False)
    off = early(tmp,monkeypatch)
    before = [p.read_bytes() for p in sorted(tmp.glob("*_2026-06-20.json"))]
    assert not (tmp/"audit"/"m06_handoff").exists()
    root = tmp/"archive"
    monkeypatch.setenv("V4_M06_ARCHIVE_ROOT",str(root))
    monkeypatch.setattr(pub,"SNAPSHOTS",tmp)
    assert early(tmp,monkeypatch)==off
    assert [p.read_bytes() for p in sorted(tmp.glob("*_2026-06-20.json"))]==before
    zc = zc_summer(tmp,monkeypatch)
    assert zc["status"]=="off_season"
    feed = {"current_sales_date":DAY.isoformat(),"picks":[],**pub._load_addons_feed(tmp,DAY,tmp/"absent")}
    ctxs = pub._addon_contexts(feed)
    assert {c["lane"] for c in ctxs}==set(pub._ADDON_FIELDS)
    for ctx in ctxs:
        folder = root/hashlib.sha256(ctx["run_id"].encode()).hexdigest()
        candidates = payload(folder/"candidates.json")["rows"]
        if ctx["lane"] != "zc_leadgen":
            assert len(candidates)==3 and candidates[0]["fixture_id"]==2**33
            assert len(ctx["selected_keys"]) == (1 if ctx["lane"]=="jc_big5_2x1" else 2)
            gates = payload(next((folder/"observations").glob("eligible.*")))["decisions"]
            assert gates[-1]["reject_reason"]=="before_round_5"
        else:
            assert len(candidates)==14 and ctx["decision_status"]=="DONE_EMPTY"
            assert not ctx["selected_keys"]
        assert not (folder/"ranking.json").exists()
        assert not (folder/"publication.json").exists()
        timing = candidates[0]["payload"]["timing"]
        assert timing["delay_bucket"]=="UNKNOWN" and timing["data_asof"]==AT.isoformat()
    monkeypatch.setenv("FEED_REPO_ID","isolated/mock")
    remote=[]
    def readback():
        if not remote:
            raise FileNotFoundError
        return hashlib.sha256(remote[-1]).hexdigest()
    monkeypatch.setattr(pub,"upload_feed",lambda p,attempts:remote.append(p.read_bytes()))
    monkeypatch.setattr(pub,"_remote_feed_sha",readback)
    store=pub.LanePointerStore(tmp/"private")
    pub._publish_verified(feed,tmp/"public.json",store,"manual",{})
    assert len(remote)==1 and b"m06_addons" not in remote[0]
    for ctx in ctxs:
        receipt = payload(root/hashlib.sha256(ctx["run_id"].encode()).hexdigest()/"publication.json")
        assert receipt["status"]=="verified_remote" and receipt["remote_sha256"]==readback()
        assert receipt["remote_selected_keys"]==ctx["selected_keys"]
        assert receipt["timing"]["published_at"]!="UNKNOWN"


def test_unmatched_jc_not_empty_spool_and_wrong_feed_cannot_certify(tmp_path,monkeypatch):
    root=tmp_path/"unwritable"
    root.write_text("this is not a directory")
    monkeypatch.setenv("V4_M06_ARCHIVE_ROOT",str(root))
    monkeypatch.setenv("V4_M06_ARCHIVE_SPOOL",str(tmp_path/"spool"))
    monkeypatch.setattr(pub,"SNAPSHOTS",tmp_path)
    res=early(tmp_path,monkeypatch,missing_jc=True)
    assert res["ww_count"]==2 and res["lanes"]["jc_big5_2x1"]["status"]=="missing_data"
    feed={"current_sales_date":DAY.isoformat(),**pub._load_addons_feed(tmp_path,DAY,tmp_path/"absent")}
    ww,jc = pub._addon_contexts(feed)
    assert ww["decision_status"]=="SELECTED" and jc["decision_status"]=="UNKNOWN"
    events=[json.loads(p.read_bytes())["record"] for p in (tmp_path/"spool"/"pending").glob("*.json")]
    assert any(e["run_id"]==jc["run_id"] and e["event"]=="selected" and not e["payload"]["complete"] for e in events)
    assert any(e["run_id"]==ww["run_id"] and e["event"]=="selected" and e["payload"]["complete"] for e in events)
    feed["ww_win_dd"]["by_date"][DAY.isoformat()]["picks"][0]["display_odds"]+=.01
    assert [c["lane"] for c in pub._addon_contexts(feed)]==["jc_big5_2x1"]


def test_settlement_update_uses_original_ticket_scope(tmp_path,monkeypatch):
    root = tmp_path/"archive"
    monkeypatch.setenv("V4_M06_ARCHIVE_ROOT",str(root))
    early(tmp_path,monkeypatch)
    main=tmp_path/"fixture.db"
    with sqlite3.connect(main) as conn:
        conn.execute("CREATE TABLE fixtures(fixture_id,home_goals,away_goals,status)")
        conn.executemany("INSERT INTO fixtures VALUES (?,2,0,'finished')",[(2**33+i,) for i in range(3)])
    res=addons.settle_addons(main_db=main,lottery_db=tmp_path/"absent",snapshots_dir=tmp_path,lookback_days=99999)
    assert res["updated_ww"]==res["updated_jc"]==1
    for lane,file in [("ww_win_dd","ww_win_dd"),("jc_big5_2x1","jc_parlay")]:
        doc=json.loads((tmp_path/f"{file}_{DAY}.json").read_bytes())
        ctx,sub=bound(tmp_path,lane,doc)
        observed=[payload(p) for p in (root/sub/"observations").glob("settlement.*.json")]
        settled=next(d for d in observed if d["rows"])
        assert {r["key"] for r in settled["rows"]}==set(ctx["selected_keys"])
        assert all(r["result"]=="won" for r in settled["rows"]) and not settled["complete"]


def test_exception_collecting_private_metadata_does_not_alter_other_lane_or_output(tmp_path,monkeypatch):
    # 将异常注入观察器，不向策略或 SDK 注入任何行为。
    original=pub._addon_decision_sha
    def fail_one(lane,doc):
        if lane=="ww_win_dd":
            raise OSError("synthetic observation failure")
        return original(lane,doc)
    monkeypatch.setattr(pub,"_addon_decision_sha",fail_one)
    monkeypatch.setenv("V4_M06_ARCHIVE_ROOT",str(tmp_path/"arc"))
    res=early(tmp_path,monkeypatch)
    assert res["status"]=="ok" and res["ww_count"]==2 and res["jc_count"]==1
    assert not (tmp_path/"audit"/"m06_handoff"/"ww_win_dd").exists()
    assert (tmp_path/"audit"/"m06_handoff"/"jc_big5_2x1").is_dir()


def test_zc_full_issue_solver_before_gate_and_fixture_identity(tmp_path,monkeypatch):
    lot=tmp_path/"lot.db"
    with sqlite3.connect(lot) as conn:
        init_zc_tables(conn)
        conn.execute("INSERT INTO zc_onsale_issues(draw_num,sale_end_time,fetched_at) VALUES ('26194','2026-12-26 22:00:00','2026-12-26 18:57:00')")
        conn.executemany("INSERT INTO zc_onsale_matches(draw_num,match_num,start_time,ref_h,ref_d,ref_a) VALUES ('26194',?,'2026-12-27 13:00:00',1.5,3.5,4.5)",
                         [(i,) for i in range(1,15)])
    (tmp_path/"zc_leadgen_base.joblib").write_bytes(b"stub")
    monkeypatch.setenv("V4_M06_ARCHIVE_ROOT",str(tmp_path/"arc"))
    monkeypatch.setattr(addons,"load_addon",lambda *_:{"rule":{"rj9_budget":2,"rj9_max_slips":1,"sfc14_budget":2},
                          "rj9_top50_threshold":0,"sfc14_top50_threshold":1})
    monkeypatch.setattr(addons,"zc_calibrate",lambda base,*_:base)
    doc=addons.run_zc_issue("26194",main_db=tmp_path/"absent",lottery_db=lot,addons_dir=tmp_path,
                             snapshots_dir=tmp_path,as_of=datetime(2026,12,26,19,tzinfo=addons.BJT))
    assert doc["rj9_reason"]=="issued" and doc["sfc14_reason"]=="below_threshold"
    ctx,sub=bound(tmp_path,"zc_leadgen",doc)
    directory=tmp_path/"arc"/sub
    assert ctx["selected_keys"]==["26194:rj9"]
    ranked=payload(next((directory/"observations").glob("ranking.*")))
    assert ranked["rows"][0]["solver_before_threshold"]["sfc14"] is not None and not ranked["complete"]
    assert payload(directory/"selected.json")["rows"][0]["members"][0]["fixture_id"]=="UNKNOWN"
