"""真实采集窗口不等于严格历史决策：微秒边界、来源、阵容和缓存重放。"""
import json
import sqlite3
from datetime import date
from hashlib import sha256

import pandas as pd
import pytest

from app import v4_raw_wave as raw, v4_cutover_input as inputs, v4_cutover_wave as wave

SLOT = pd.Timestamp("2026-11-05T12:00:00Z")
ID = "3000000001"
KO = (SLOT+pd.Timedelta(minutes=20)).isoformat()


def t(seconds):
    return (SLOT+pd.Timedelta(seconds=seconds)).isoformat()


def quote(seconds):
    return dict(source="5Dollar",bookmaker="Bet365",source_fixture_identifier=ID,kickoff_utc=KO,collected_at=t(seconds))


@pytest.mark.parametrize("seconds",[-300,0,38,300])
def test_actual_capture_clock_bounds(seconds):
    at=max(SLOT,pd.Timestamp(t(seconds)))
    got=inputs.check_live_quote(quote(seconds),at,scheduled_at=SLOT)
    assert got==dict(captured_at_utc=t(seconds),capture_delay_sec=seconds,soft_window_exceeded=seconds>0)
    if seconds>0:
        with pytest.raises(ValueError):
            inputs.check_live_quote(quote(seconds),SLOT)


@pytest.mark.parametrize("seconds,decision",[(-300.001,0),(38,37),(300.001,300.001),(1201,1201)])
def test_never_read_future_stale_or_post_kickoff(seconds,decision):
    with pytest.raises(ValueError):
        inputs.check_live_quote(quote(seconds),t(decision),scheduled_at=SLOT)


def test_config_only_narrows_window(monkeypatch):
    monkeypatch.setenv("V4_LIVE_CAPTURE_LATE_SEC","38")
    monkeypatch.setenv("V4_LIVE_CAPTURE_EARLY_SEC","10")
    inputs.check_live_quote(quote(38),t(38),scheduled_at=SLOT)
    for delay in (39,-11):
        with pytest.raises(ValueError):
            inputs.check_live_quote(quote(delay),t(max(0,delay)),scheduled_at=SLOT)
    monkeypatch.setenv("V4_LIVE_CAPTURE_LATE_SEC","301")
    with pytest.raises(ValueError,match="window"): raw.live_capture_window()


def source_db(path):
    con=sqlite3.connect(path)
    con.executescript("create table odds_snapshots(id,source,fixture_id,league,kickoff_utc,collected_at,bookmaker,odds_json);"
                      "create table lineup_snapshots(id,source,fixture_id,league,kickoff_utc,collected_at,payload);")
    return con


def test_raw_archive_has_distinct_strict_and_operational_payloads(tmp_path,monkeypatch):
    db=tmp_path/"synthetic.sqlite"
    with source_db(db) as con:
        for sid,sec in enumerate((0,38,301),1):
            con.execute("insert into odds_snapshots values(?,?,?,?,?,?,?,?)",(sid,"5Dollar",ID,"PL",KO,t(sec),"Bet365","{}"))
    con.close()
    saved=[]
    def record(*args,**kwargs):
        saved.append(kwargs["payload"]["fixtures"][0]);return {"storage":"ARCHIVED"}
    monkeypatch.setenv("V4_M06_ARCHIVE_ROOT",str(tmp_path))
    monkeypatch.setattr(raw,"append_archive_event",record)
    job=dict(kind="live",job_key="offline",fixtures=[dict(fixture_id=ID,league="PL",home="A",away="B",kickoff=pd.Timestamp(KO))])
    raw.capture(db,job,as_of=t(37));raw.capture(db,job,as_of=t(301))
    assert [x["quotes"][0]["id"] for x in saved]==[1,1]
    assert [x["operational"]["quotes"][0]["id"] for x in saved]==[1,2]
    q=saved[1]["operational"]["quotes"][0]
    assert q["captured_at_utc"]==t(38) and q["capture_delay_sec"]==38 and q["soft_window_exceeded"] is True
    assert saved[1]["cutoff_utc"]==t(0) and saved[1]["operational"]["available_through_utc"]==t(300)
    m=dict(fixture_id=ID,league="PL",home="A",away="B",kickoff_utc=KO,snapshot_id=2,odds_collected_at=t(38),odds_json={})
    assert inputs._require_source(db,m,pd.Timestamp(t(38)),live=True,scheduled_at=SLOT)["quote"]["id"]==2
    with pytest.raises(ValueError,match="unavailable"): inputs._require_source(db,m,SLOT,live=True)


def test_source_checks_real_players_keeper_provider_referee_and_ties(tmp_path):
    db=tmp_path/"lineup.sqlite"
    m=dict(fixture_id=ID,league="PL",home="A",away="B",kickoff_utc=KO,snapshot_id=1,odds_collected_at=t(0),odds_json={},
           lineup_status="confirmed",lineup_provider="ESPN",lineup_snapshot_id=3,lineup_fixture_id="88",lineup_collected_at=t(-50))
    obj={"match_id":"88","home_team":{"name":"A"},"away_team":{"name":"B"},"referee":{"name":"王明"}}
    for side,start in (("home",100),("away",200)):
        ids=[str(start+i) for i in range(11)]
        m[side+"_xi"]=ids;m[side+"_gk"]=ids[0]
        obj[side]={"confirmed":True,"starters":[{"player_id":v,"position_id":11 if i==0 else 4} for i,v in enumerate(ids)]}
    def lineup(con,sid,payload):
        con.execute("insert into lineup_snapshots values(?,?,?,?,?,?,?)",(sid,"ESPN","88","PL",KO,t(-50),json.dumps(payload)))
    with source_db(db) as con:
        con.execute("insert into odds_snapshots values(?,?,?,?,?,?,?,?)",(1,"5Dollar",ID,"PL",KO,t(0),"Bet365","{}"))
        lineup(con,3,obj)
    con.close()
    def check(extra):return inputs._require_source(db,m|extra,SLOT,live=True,scheduled_at=SLOT)
    got=check({"ref_name":"王明"})
    assert got["lineups"][0]["canonical_xi"]["away"]["gk"]=="200"
    for edit in ({"home_gk":"101"},{"away_xi":[*m["away_xi"][:-1],"999"]},{"lineup_provider":"PitchAPI"},
                 {"ref_name":"李明"},{"referee":"王明","ref_name":"李明"},{"ref_name":"UNKNOWN"}):
        with pytest.raises(ValueError):check(edit)
    bad=json.loads(json.dumps(obj));bad["home"]["starters"][-1]["player_id"]="999";bad["referee"]={"name":"赵刚"}
    with sqlite3.connect(db) as con:
        lineup(con,2,bad)  # 较小行号的同刻冲突不得被较大行号吞掉，即使消费者恰好宣称后者。
    con.close()
    with pytest.raises(ValueError,match="captured fixture/source"):
        check({})
    no_xi={k:v for k,v in m.items() if not k.startswith("lineup_") and not k.endswith(("_xi","_gk"))}
    with pytest.raises(ValueError,match="referee"):
        inputs._require_source(db,no_xi|{"ref_name":"王明"},SLOT,live=True,scheduled_at=SLOT)


def test_decision_comes_from_signed_freeze_not_runner_or_schedule():
    doc=dict(decision_at=t(38),scheduled_at=t(0),clock_mode="operational_live")
    assert inputs.packet_decision(doc,SLOT,t(45),False)==pd.Timestamp(t(38))
    for change,seen in (({"scheduled_at":t(1)},45),({"clock_mode":"strict_t20"},45),({},37),({"decision_at":t(301)},320)):
        with pytest.raises(ValueError):
            inputs.packet_decision(doc|change,SLOT,t(seen),False)
    with pytest.raises(ValueError,match="Early"):
        inputs.packet_decision(doc,SLOT,t(45),True)


def test_empty_quote_cannot_be_reopened_by_legacy_builder(monkeypatch):
    from model.features import v2_prematch
    monkeypatch.setattr(v2_prematch,"build_v2_prematch_rows",lambda *a,**k: pytest.fail("must not reopen snapshot"))
    assert inputs._frame([{"odds_json":{},"snapshot_id":123}],{},SLOT,None,None).empty


def test_new_late_capture_verifies_sql_but_never_publishes_packet(tmp_path):
    at=t(38);release="live-unit"
    db=tmp_path/"provider.sqlite";odds={"goal_line":{"closing":{"line":2.5,"over":1.9,"under":1.9}}}
    with source_db(db) as con:
        con.execute("insert into odds_snapshots values(?,?,?,?,?,?,?,?)",(17,"5Dollar",ID,"PL",KO,at,"Bet365",json.dumps(odds)))
    con.close()
    src=tmp_path/"capture"/str(SLOT.value);src.mkdir(parents=True)
    def put(name,val): (src/name).write_text(json.dumps(val))
    def digest(name): return sha256((src/name).read_bytes()).hexdigest()
    put("matches.json",[dict(fixture_id=ID,league="PL",home="A",away="B",kickoff_utc=KO,snapshot_id=17,odds_json=odds,odds_collected_at=at)])
    put("proof.json",{})
    for name in ("day_prefix","mature_history"):
        pd.DataFrame().to_parquet(src/(name+".parquet"),index=False)
    put("published_receipt.json",dict(release=release,as_of=at,source_id="fixture",rows_sha256=digest("day_prefix.parquet"),issued=[]))
    put("maturity_receipt.json",dict(release=release,as_of=at,source_id="fixture",rows_sha256=digest("mature_history.parquet")))
    put("ledger.json",dict(schema="v4_observed_ledger_v1",release=release,as_of=at,prefix_complete=True,history_inventory_complete=True,issued=[]))
    put("capture.json",dict(schema="v4_cutover_capture_v1",release=release,scheduled_at=t(0),decision_at=at,clock_mode="operational_live",
                            fixtures={ID:"captured"},files={p.name:digest(p.name) for p in src.iterdir()}))
    (src/"capture.ready").write_text(digest("capture.json"))
    out=tmp_path/"packet"
    with pytest.raises(inputs.OperationalCaptureHold) as held:
        inputs.produce(src.parent,out,SLOT,[ID],{"release":release,"cfg":{"selection":{"mode":"live_wave"}}},db,"unused",observed_through=t(49))
    receipt=held.value.receipt
    assert receipt["capture_timing"][ID]["capture_delay_sec"]==38 and receipt["source_issues"]=={}
    assert not list(out.rglob("packet.ready")) and not list(out.rglob("packet.json"))


def test_cached_late_packet_holds_before_scoring_without_creating_csv(tmp_path,monkeypatch):
    at=t(38);release="live-unit";dest=tmp_path/str(SLOT.value);dest.mkdir()
    for n in ("current","day_prefix","mature_history"):
        pd.DataFrame().to_parquet(dest/(n+".parquet"),index=False)
    for n,val in {"matches":[],"proof":{},"ledger":{"issued":[],"release":release,"as_of":at},
                  "raw":{ID:{"quote":quote(38)}}}.items():
        (dest/(n+".json")).write_text(json.dumps(val))
    files={p.name:sha256(p.read_bytes()).hexdigest() for p in dest.iterdir()}
    doc=dict(schema="cutover_wave_v1",release=release,scheduled_at=t(0),decision_at=at,clock_mode="operational_live",
             quote_pool="ALL20_LEGAL",prior_day_prefix_complete=True,history_inventory_complete=True,
             fixtures={ID:"confirmed_empty"},capture_sha256="a"*64,files=files,issued=[])
    manifest=json.dumps(doc).encode()
    (dest/"packet.json").write_bytes(manifest);(dest/"packet.ready").write_text(sha256(manifest).hexdigest())
    for k,v in {"CLOUD_SCHEDULED_AT_UTC":t(0),"V4_LIVE_WAVE_FIXTURES":json.dumps([ID]),"V4_LIVE_ASSETS_ROOT":"unused",
                "V4_LIVE_INPUT_ROOT":str(tmp_path)}.items():monkeypatch.setenv(k,v)
    monkeypatch.setattr(wave,"assets",lambda *a:{})
    monkeypatch.setattr(wave,"score_wave",lambda *a,**k:pytest.fail("not a strict T-20 packet"))
    out=tmp_path/"no_pick.csv"
    with pytest.raises(ValueError,match="OPERATIONAL_CAPTURE_HOLD"):
        wave.run(release,date(2026,11,5),out,at,db_path="unused")
    assert not out.exists() and not out.with_suffix(".cutover.json").exists()
    receipt=out.with_suffix(f".{SLOT.value}.capture_hold.json")
    first=receipt.read_bytes()
    with pytest.raises(ValueError,match="OPERATIONAL_CAPTURE_HOLD"):
        wave.run(release,date(2026,11,5),out,t(49),db_path="unused")
    assert receipt.read_bytes()==first
    held=json.loads(first)
    assert held["status"]=="OPERATIONAL_CAPTURE_HOLD" and held["decision_at"]==at and not held["forecast_executed"]
    assert held["capture_timing"][ID]==dict(captured_at_utc=at,capture_delay_sec=38,soft_window_exceeded=True)
