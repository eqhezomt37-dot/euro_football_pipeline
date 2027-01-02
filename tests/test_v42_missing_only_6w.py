"""Proofs for missing opportunity identity, mixed parents, immutable strict features and launch hold."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scripts import v42_missing_only_features as f,v42_missing_only_6w as m,v42_missing_only_6w_jobs as j
from scripts import v4_clean_rebuild_6w as r,v4_sameenv_anchor as a
from scripts.v4_t20_quote_source import universe,quote_map


def test_real_market_extractor_mixed_parents_and_no_common_native_change(monkeypatch):
    fid=2**33; t=pd.Timestamp("2024-02-01",tz="UTC")
    q={"goal_line":(t,{"line":2.5,"over":1.9,"under":1.9},"Bet365","observed")}
    close={"goal_line":(None,{"line":3.5,"over":1.95,"under":1.95},"Bet365_closing","untimed_close"),
           "asian_handicap":(None,{"line":-.25,"home":1.95,"away":1.85},"Bet365_closing","untimed_close")}
    rep=f.MixedReplay()
    oldrows=universe(fid,q,decision_at=t)
    for z in oldrows:z["season"]="2023-24"
    def fake_load(self,db,spine):self.priced=oldrows.copy();self.xi={};return {fid:quote_map(q)}
    monkeypatch.setattr(r.builder.Replay,"load",fake_load)
    monkeypatch.setattr(f,"read_goal",lambda *x:{fid:close})
    monkeypatch.setattr(f.cc,"read_close_sources",lambda *x:{fid:{}})
    monkeypatch.setattr(f.card,"read_card_sources",lambda *x:{fid:{}})
    spine=pd.DataFrame(dict(fixture_id=[fid],season=["2023-24"],league=["EPL"],kickoff_utc=[t+pd.Timedelta(minutes=20)]))
    raw=rep.load(None,spine)
    assert raw[fid]["goal_line"]["closing"]==q["goal_line"][1]
    assert (fid,"goal_line") not in rep.added and (fid,"asian_handicap") in rep.added
    assert rep.native_add=={"asian_handicap":1}
    new=[z for z in rep.priced if (fid,z["market_key"]) in rep.added]
    assert all(z["quote_time"] is None for z in new)
    mixed=[z for z in new if z["market_key"] in ("home_goal_ft","away_goal_ft")]
    assert mixed and all(json.loads(z["parent_sources"])=={"asian_handicap":"Bet365_closing","goal_line":"Bet365"} for z in mixed)


def test_append_preserves_existing_values_and_forbids_same_opportunity_even_new_line():
    def row(fid,mk,quote):
        dt=pd.Timestamp("2024-02-01",tz="UTC")
        rows=pd.DataFrame(dict(match_id=np.array([fid,fid],dtype=np.int64),market_key=mk,side=["over","under"],
            side_tag=["over","under"],is_star=False,kind="total",mcat="goal",line=2.5,unit=[1.,-1.],season="2023-24",
            kickoff_utc=dt,_decision=dt-pd.Timedelta(minutes=20),_ready=dt+pd.Timedelta(minutes=150),
            quote_time=pd.to_datetime([dt-pd.Timedelta(minutes=30)]*2 if quote else [None]*2,utc=True),
            fixture_uses_close_proxy=not quote,has_crown_parent=False,feature=[np.nan,123.4]))
        rows["legal_mask"]=r.b4.geometry(rows)[2];return rows
    orig=row(2**33,"goal_line",True);extra=row(2**33,"goal_line_half",False)
    out=f.verify_appended(orig,extra)
    pd.testing.assert_frame_equal(out.iloc[:2],orig)
    bad=extra.assign(market_key="goal_line",line=3.5)
    with pytest.raises(ValueError,match="overwrite"):f.verify_appended(orig,bad)
    with pytest.raises(ValueError,match="partial"):f.verify_appended(orig,extra.iloc[:1])


def test_formal_loader_refuses_partial_smoke(tmp_path):
    (tmp_path/"receipt.json").write_text(json.dumps(dict(schema=f.SCHEMA,source=a.DEV,role="dev",training_ready=False,
        original_overwrites=0,common_rows_exact=True,pressure_labels_read=0)))
    with pytest.raises(ValueError,match="BLOCKED"):f.load_extra(tmp_path,None,False)


def test_112_fit_arms_and_runner():
    m.register();assert len(r.columns(m.SPLIT,r.LIVE))==len(r.columns(m.UNIFIED,r.LIVE))==39
    assert r.plan(m.SPLIT)==r.plan(m.UNIFIED)==((("goal","corner"),48),(("card",),48))
    assert r.prior_recipe(m.SPLIT)==r.prior_recipe(m.UNIFIED)==r.recipes.DUAL
    assert 7*len(j.expected("w"))*len(m.SEEDS)*4==112
    text=j.runner(dict(RUN_ID="r",SHARD="kg1-card",BUNDLE_NAME="smoothcode.zbin",BUNDLE_FILES={},RAW={},SLIM={}))
    assert "root.mkdir(parents=True,exist_ok=True)" in text and '"--missing",str(missing)' in text

