"""独立采集交卷依赖真实源时点；业务硬字段不可借模型NaN兜底。"""
import hashlib
import json
from datetime import date
import sqlite3

import numpy as np
import pandas as pd
import pytest

from app import v4_cutover_wave as adapter
from app import v4_cutover_input as producer
from verification import live_cutover as v
from verification.v4_inference_bundle import _validate_built_frame
from model.features.v2_prematch import valid_v4_quote,v4_clean_odds
from scripts.v4_early43f_stress import tagged

AT="2026-11-05T12:00:00+00:00"
KO="2026-11-05T12:20:00+00:00"
ID=3000000001
NPOL="native_tree_nan_and_uniform_legal_prior_fallback"


def receipt(m,schema="x"):
    b=v.recipe()[1]
    return dict(release=v.recipe()[0],cfg=b,columns=["x"],
         schema={"feature_schema":[["x","float64"]],"missing_and_cold_start":{"missing":NPOL}},
         f14=b"",dual={},card={})


def test_signed_missing_strategy_accepts_nan_but_not_Inf_or_dtype():
    spec={"feature_schema":[["x","float64"]],"missing_and_cold_start":{"missing":NPOL}}
    _validate_built_frame(spec,pd.DataFrame({"x":[np.nan,0.]}))
    with pytest.raises(ValueError):_validate_built_frame(spec,pd.DataFrame({"x":[np.inf]}))
    with pytest.raises(ValueError):_validate_built_frame(spec,pd.DataFrame({"x":["NaN"]}))
    spec["missing_and_cold_start"]["missing"]="reject"
    with pytest.raises(ValueError):_validate_built_frame(spec,pd.DataFrame({"x":[np.nan]}))


def test_bad_total_only_removed_and_legal_zero_handicap_remains():
    odds={"goal_line_half":{"closing":{"line":-.75,"over":1.8,"under":2.0}},
          "goal_line":{"closing":{"line":0,"over":1.8,"under":2.0}},
          "asian_handicap":{"closing":{"line":0,"home":1.8,"away":2.0}},
          "card_line":{"closing":{"line":3.5,"over":1.9,"under":1.9}}}
    assert set(v4_clean_odds(odds))=={"asian_handicap","card_line"}
    assert len(odds)==4
    assert not valid_v4_quote("team_total",0,1.9,1.9,is_star=True)
    assert not valid_v4_quote("total",2.5,np.inf,1.9)
    assert not valid_v4_quote("total",2.5,1.0,1.9)
    assert valid_v4_quote("hcap",0,1.9,1.9)


def fixture_rows(ids,at=AT,ko=KO):
    rows=[]
    for fid in ids:
        for key,cat in (("goal_line","goal"),("card_line","card")):
            for side,prob in (("over",.80),("under",.20)):
                rows.append(dict(match_id=np.int64(fid),fixture_id=np.int64(fid),market_key=key,market="全场大小球" if cat=="goal" else "全场大小牌",
                    opportunity_key=key+"|total|"+side+"|2.5|0",mcat=cat,kind="total",is_star=0,is_half=0,side_tag=side,price_origin="observed",
                    line=2.5,hk_odds=.9,team_played_min=4,referee_valid="0",decision_at=at,kickoff_utc=ko,matchup="A vs B",
                    x=np.nan,**dict(zip(v.PRIOR,[.5,0.,0.,0.,.5])),**dict(zip(v._FIVE_P,[1-prob,0.,0.,0.,prob]))))
    return pd.DataFrame(rows)


def independent_proof(f,at):
    # Test fixture explicitly represents a separate, already-observed source. Never used by production code.
    cols=["x",*v.PRIOR,"line","hk_odds","market_key","mcat","kind","side_tag","is_star","price_origin","kickoff_utc","decision_at","referee_valid","team_played_min"]
    return {str(r["match_id"])+"/"+r["opportunity_key"]:{k:{"source_id":"fixture-observation","available_at":at,
                    "value":None if pd.isna(r[k]) else r[k]} for k in cols} for r in f.to_dict("records")}


@pytest.mark.parametrize("early,delay",[(False,0),(False,38),(False,300),(False,301),(True,0)])
def test_raw_sql_to_atomic_packet_to_selection_and_csv(tmp_path,monkeypatch,early,delay):
    at="2026-11-05T10:58:00+00:00" if early else AT
    ko="2026-11-05T13:00:00+00:00" if early else KO
    scheduled="2026-11-05T10:55:00+00:00" if early else at
    lane="early" if early else "live"
    bundle=receipt(None)
    if early:bundle.update(release=v.recipe("early","a"*64)[0],cfg=v.early_config(),f14=None)
    rid=bundle["release"]
    ids=[ID,ID+1];f=fixture_rows(ids,at,ko)
    odds={"goal_line":{"closing":{"line":2.5,"over":1.9,"under":1.9}}}
    db=tmp_path/"raw.sqlite";con=sqlite3.connect(db)
    con.execute("create table odds_snapshots(id,source,fixture_id,league,kickoff_utc,collected_at,bookmaker,odds_json)")
    con.execute("create table lineup_snapshots(id,source,fixture_id,league,kickoff_utc,collected_at,payload)")
    for fid in ids:
        # Bad fixture has only after-cutoff capture; cannot be treated as no opportunities or borrow a future quote.
        collected=at if fid==ID else (pd.Timestamp(at)+pd.Timedelta(seconds=1)).isoformat()
        con.execute("insert into odds_snapshots values(?,?,?,?,?,?,?,?)",(fid,"5Dollar",str(fid),"PL",ko,collected,"Bet365",json.dumps(odds)))
    con.commit();con.close()
    src=tmp_path/"independent"; folder=src/str(pd.Timestamp(at).value);folder.mkdir(parents=True)
    dst=tmp_path/"packet"
    matches=[dict(fixture_id=str(fid),match_id=str(fid),league="PL",home="A",away="B",
                  kickoff_utc=ko,snapshot_id=fid,
                  odds_collected_at=at if fid==ID else (pd.Timestamp(at)+pd.Timedelta(seconds=1)).isoformat(),
                  odds_json=odds) for fid in ids]
    def put(n,content):
        (folder/n).write_bytes(json.dumps(content).encode())
    put("matches.json",matches);put("proof.json",independent_proof(f,at))
    for n in ("day_prefix","mature_history"):pd.DataFrame().to_parquet(folder/(n+".parquet"),index=False)
    hs=lambda n:hashlib.sha256((folder/n).read_bytes()).hexdigest()
    put("ledger.json",dict(schema="v4_observed_ledger_v1",release=rid,as_of=at,prefix_complete=True,history_inventory_complete=True,issued=[]))
    put("published_receipt.json",dict(release=rid,as_of=at,source_id="isolated-publisher-first-wave",rows_sha256=hs("day_prefix.parquet"),issued=[]))
    put("maturity_receipt.json",dict(release=rid,as_of=at,source_id="isolated-maturity-ledger",rows_sha256=hs("mature_history.parquet")))
    doc=dict(schema="v4_cutover_capture_v1",release=rid,decision_at=at,fixtures={str(fid):"captured" for fid in ids},
             files={p.name:hs(p.name) for p in folder.iterdir()})
    put("capture.json",doc);(folder/"capture.ready").write_text(hs("capture.json"))
    # 模拟昂贵特征投影和树预测本身；真实 SQLite 源、原子交接、合同校验、唯一选择器和项目发布投影均实际执行。
    monkeypatch.setattr(producer,"_frame",lambda matches,*args: f.loc[f.fixture_id.isin([int(x["fixture_id"]) for x in matches])].copy())
    monkeypatch.setattr(adapter,"assets",lambda *args:bundle)
    monkeypatch.setattr(v,"predict",lambda frame,*args,**kw:frame[list(v._FIVE_P)].to_numpy())
    base="V4_"+lane.upper()
    for key,val in {"CLOUD_SCHEDULED_AT_UTC":scheduled,base+"_CAPTURE_ROOT":str(src),base+"_INPUT_ROOT":str(dst),
                    base+"_CHECKPOINT":"fixture",base+"_WAVE_FIXTURES":json.dumps(ids),base+"_ASSETS_ROOT":"fixture"}.items():monkeypatch.setenv(key,val)
    monkeypatch.setenv("V4_M06_ARCHIVE_ROOT",str(tmp_path/"archive"))
    monkeypatch.setenv("V4_LIVE_CAPTURE_LATE_SEC","300")
    executed=(pd.Timestamp(at)+pd.Timedelta(seconds=delay)).isoformat()
    out=tmp_path/"staged.csv"
    if delay==301:
        with pytest.raises(ValueError,match="execution window"):
            adapter.run(rid,date(2026,11,5),out,executed,db_path=db)
        assert not dst.exists() and not out.exists()
        return
    picks=adapter.run(rid,date(2026,11,5),out,executed,db_path=db)
    assert len(picks)==1 and picks.iloc[0].match_id==ID and picks.iloc[0].mcat=="goal"
    actual=json.loads(out.with_suffix(".cutover.json").read_bytes())
    assert actual["fixture_status"]=={str(ID):"available",str(ID+1):"unavailable"}
    assert actual["source_issues"] and (dst/str(pd.Timestamp(at).value)/"packet.ready").is_file()
    assert actual["decision_at"]==at and actual["executed_at"]==executed
    if not early:
        assert actual["clock_mode"]=="strict_t20" and actual["execution_delay_sec"]==delay
        assert actual["execution_mode"]==("late_frozen_input" if delay else "on_time")
    handoff=json.loads(out.with_suffix(".m06.json").read_bytes())
    assert handoff["data_asof"]==handoff["execution_as_of"]==executed
    assert handoff["decision_cutoff"]==at and handoff["clock_mode"]==actual["clock_mode"]
    if not early:
        assert handoff["execution_delay_sec"]==delay and handoff["execution_mode"]==actual["execution_mode"]
        # 已冻结缓存包的再次读取不能改成迟到报价，也不能绕过实跑时间窗。
        cached=adapter.run(rid,date(2026,11,5),out,executed,db_path=db)
        pd.testing.assert_frame_equal(picks,cached)
        with pytest.raises(ValueError,match="execution window"):
            adapter.run(rid,date(2026,11,5),tmp_path/"expired.csv",
                        (pd.Timestamp(at)+pd.Timedelta(seconds=301)).isoformat(),db_path=db)
        assert not (tmp_path/"expired.csv").exists()
        monkeypatch.setenv("V4_LIVE_CAPTURE_LATE_SEC","37")
        with pytest.raises(ValueError,match="execution window"):
            adapter.run(rid,date(2026,11,5),tmp_path/"too_late.csv",
                        (pd.Timestamp(at)+pd.Timedelta(seconds=38)).isoformat(),db_path=db)
        assert not (tmp_path/"too_late.csv").exists()
    assert pd.read_csv(out.with_name("staged_scores.csv")).card_ref_blocked.astype(str).eq("1").sum()==2
    # Unknown history cannot be replaced with empty table, even if all previous model artifacts are known.
    (folder/"maturity_receipt.json").write_text("{}")
    with pytest.raises(ValueError,match="mismatch"):
        producer.produce(src,tmp_path/"fresh",pd.Timestamp(at),ids,bundle,db,"fixture")


def test_array_source_identity_hashable_no_drop_or_merge():
    f=fixture_rows([ID]);f["unit"]=0.;f["source_bookmaker"]=[np.array(["Bet365","source-B"]),np.array(["Bet365","source-B"]),
        np.array(["Bet365"]),np.array(["Bet365"])]
    a=tagged(f.assign(decision_at=pd.to_datetime(f.decision_at,utc=True),legal_mask=17))
    assert len(a.drop_duplicates(["source_bookmaker"]))==2
