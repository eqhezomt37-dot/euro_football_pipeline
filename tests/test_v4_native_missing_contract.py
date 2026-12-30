"""Comparable clocks and source inputs; actual historical and online builders, no model fit."""
from contextlib import closing
import json
import sqlite3

import joblib
import numpy as np
import pandas as pd
import pytest

from model.features import build_big5_v2 as historical, early1900_builder as early, v2_prematch as online
from scripts.v4_true_t20_rebuild import Replay
from model.features.v4_missing_contract import NATIVE_NULLS, TAG, build_online, feature_columns, finish_rows
from test_ckpt_only_parity import ODDS, fixture_db  # real minimal SQLite with two fixtures in independent leagues


def sparse_case(fixture_db, tmp_path, monkeypatch, with_corner):
    """Sparse price-only match (no ref, XI or prior results); do not compare copies of pre-normalised rows."""
    fifa = tmp_path / "calendar.csv"
    fifa.write_text("球队,赛季,窗口结束日期\nArsenal,2024-25,2024-07-01\n", encoding="utf-8-sig")
    monkeypatch.setattr(historical, "FIFA_CSV", fifa)
    monkeypatch.setattr(online, "FIFA_CSV", fifa)
    blank = tmp_path / "blank.joblib"
    joblib.dump({}, blank)
    ko = pd.Timestamp("2025-01-15T20:00:00Z")
    # Keep only this raw fixture; remove dated identity bridges so that missing truly means unknown.
    quotes=dict(ODDS) if with_corner else {"goal_line":ODDS["goal_line"]}
    with closing(sqlite3.connect(fixture_db)) as d, d:
        d.execute("update fixture_odds set bet365_json=? where fixture_id=1001",(json.dumps(quotes),))
        d.execute("delete from fixtures where fixture_id != 1001")
        d.execute("delete from fd_matches")
        d.execute("delete from context_raw")
        d.execute("delete from pitch_raw")
        d.execute("delete from web_odds_5d")
        d.execute("create table fixture_odds_history(fixture_id integer,market text,bookmaker text,ticks_json text,is_complete integer,fetched_at text)")
        d.execute("create table lineup_snapshots(fixture_id text,league text,kickoff_utc text,collected_at text,payload text,source text)")
        for mk,source in (("goal_line","goalline"),("corner_line","corner")):
            if mk not in quotes: continue
            snap=dict(quotes[mk]["closing"],recorded_at="2025-01-15T10:00:00Z",bookmaker="bet365")
            d.execute("insert into fixture_odds_history values(?,?,?,?,1,NULL)",(1001,source,"bet365",json.dumps([snap])))
    base=historical.build_big5_v2_dataset(db_path=fixture_db,out_path=tmp_path/"base.parquet",checkpoint_dir=tmp_path/"hist",
                                         feature_version="v3",water_kappas="poisson")
    # Actual online entry sourcing exactly the same two prices; neither old table is an online input.
    match=dict(fixture_id=1001,match_id="1001",kickoff_utc=ko.isoformat(),league="英超",home="Arsenal",away="Chelsea",odds_json=quotes)
    opts=dict(db_path=fixture_db,ckpt_path=blank,use_context_cache=False)
    live=build_online([match],track="live",as_of_utc=ko-pd.Timedelta(minutes=20),verified_model_metadata={TAG:NATIVE_NULLS},**opts)
    replay=Replay("dev",feature_missing_contract=NATIVE_NULLS); replay.fifa_csv=fifa
    hist=historical.build_big5_v2_dataset(db_path=fixture_db,out_path=tmp_path/"t20.parquet",checkpoint_dir=tmp_path/"thist",
                                         feature_version="v3",water_kappas="poisson",t20_replay=replay)
    strict=historical.build_big5_v2_dataset(db_path=fixture_db,out_path=tmp_path/"strict.parquet",checkpoint_dir=tmp_path/"ehist",
                                            feature_version="v3",water_kappas="poisson",strict_early_1900=True, feature_missing_contract=NATIVE_NULLS)
    eh=early.build_early1900_dataset(base,None,fixture_db,strict_six_source=strict,feature_missing_contract=NATIVE_NULLS)
    early_state=tmp_path/"early-blank.joblib"
    joblib.dump({"strict_early_1900":True},early_state)
    eo=build_online([match],track="early",as_of_utc=pd.Timestamp("2025-01-15T11:00Z"),verified_model_metadata={TAG:NATIVE_NULLS},**{**opts,"ckpt_path":early_state})
    facts=[]
    for track,off,on,width in (("early",eh.loc[eh.opening_covered],eo,43),("live",hist,live,54)):
        cols=feature_columns(track); assert len(cols)==len(set(cols))==width
        keys=["market_key","side_tag"]
        x=off[off.market_key.isin(["goal_line","corner_line"])].set_index(keys).sort_index()
        y=on[on.market_key.isin(["goal_line","corner_line"])].set_index(keys).sort_index()
        assert len(x)==len(y)==2*len(quotes) and x.index.equals(y.index)
        for col in cols:
            np.testing.assert_array_equal(x[col].isna(),y[col].isna(),err_msg=track+" "+col)
            known=(x[col].notna() & y[col].notna())
            # Equal missingness alone is too weak: a hardcoded default must agree for this cold-start fixture.
            # The historical export rounds water_edge_eff; its pricing precision is not a missing value.
            tol=0.00006 if col=="water_edge_eff" else 1e-6
            np.testing.assert_allclose(x.loc[known,col],y.loc[known,col],atol=tol,err_msg=track+" "+col)
            facts.append((track, "goal+corner" if with_corner else "goal",col,len(x),
                          int(x[col].isna().sum()),int(y[col].isna().sum()),int(x[col].eq(0).sum()),int(y[col].eq(0).sum()),
                          float((x.loc[known,col]-y.loc[known,col]).abs().max()) if known.any() else None))
        for c in ("imp_1x2_h_prob","imp_1x2_d_prob","imp_1x2_gap","xm_half_cor_ratio","xm_hcap_cor_dir","ref_cards_bayes","xg_edge_all"):
            assert x[c].isna().all() and y[c].isna().all(),(track,c)
        assert x.card_ref_inter.eq(0).all() and y.card_ref_inter.eq(0).all()
        assert x.xm_cor_to_goal.notna().eq(with_corner).all() and y.xm_cor_to_goal.notna().eq(with_corner).all()
        assert set(x[TAG])==set(y[TAG])=={NATIVE_NULLS}
    assert hist.filter(regex="^live_.*_dir$").isna().all().all()
    frozen=online.build_v2_prematch_rows([match],track="live",as_of_utc=ko-pd.Timedelta(minutes=20),
                                        feature_version="v3",kappa_profile="poisson",strict_v4_quotes=True,**opts)
    assert frozen.loc[frozen.has_live_xi_mask.eq(0),"live_xi_overlap_dir"].eq(0).all()
    assert TAG not in frozen
    if not with_corner:
        with pytest.raises((KeyError,ValueError),match="feature_missing_contract|incompatible"):
            early._apply_strict_six(eh.copy(),strict.drop(columns=TAG),native_nulls=True)
        # Lack of this season's calendar is not proof of zero international workload.
        fifa.write_text("球队,赛季,窗口结束日期\nArsenal,2018-19,2018-07-01\n",encoding="utf-8-sig")
        missing=build_online([match],track="live",as_of_utc=ko-pd.Timedelta(minutes=20),
                             verified_model_metadata={TAG:NATIVE_NULLS},**opts)
        assert missing[["fifa_callups_dir","fifa_starters_dir","fifa_longhaul_dir","fifa_mins_dir"]].isna().all().all()
    return facts


@pytest.mark.parametrize("with_corner",[False,True])
def test_all_features_from_sparse_raw_sources(fixture_db, tmp_path, monkeypatch, with_corner):
    sparse_case(fixture_db, tmp_path, monkeypatch, with_corner)


def test_unknown_and_frozen_model_rejected():
    for manifest in ({}, {TAG:None}, {TAG:"old"}):
        with pytest.raises(ValueError,match="incompatible"):
            build_online([],track="live",verified_model_metadata=manifest)


def test_true_zero_is_not_a_missing_mask():
    cols=feature_columns("live")
    raw={k:0.0 for k in cols}
    raw.update(mcat="card",referee_valid="1",has_pitch_mask=1,has_ev11_mask=1,has_live_xi_mask=1)
    test=pd.DataFrame([raw,dict(raw,referee_valid="0",has_pitch_mask=0,has_live_xi_mask=0)])
    out=finish_rows(test,"live")
    assert out.loc[0,list(cols)].eq(0).all()
    assert out.loc[1,["live_form_chg_dir","xg_edge_all","ref_home_bias_dir","card_ref_inter"]].isna().all()
    with pytest.raises(ValueError,match="mask"):
        finish_rows(test.assign(has_live_xi_mask=np.nan),"live")


def test_xi_complete_and_coach_source_are_required():
    from model.features.v4_missing_contract import complete_xi, supported_coach
    h={"starters":[str(i) for i in range(11)]}
    assert complete_xi({"home":h,"away":h})
    assert not complete_xi({"home":h})
    assert not complete_xi({"home":h,"away":{"starters":["one"]*11}})
    ko=pd.Timestamp("2025-01-15T20:00Z"); cutoff=ko-pd.Timedelta(minutes=20)
    cur=("a","", "2024-12-01","2026-02-01"); same_day=("b","","2025-01-15","2026-02-01")
    assert supported_coach([cur],ko,cutoff,"英超")=="a"
    assert not supported_coach([cur,same_day],ko,cutoff,"英超")
    assert not supported_coach([],ko,cutoff,"英超")


def test_native_generation_does_not_write_legacy_roots(tmp_path,monkeypatch):
    from scripts import v4_true_t20_rebuild as replay
    frozen=tmp_path/"frozen";monkeypatch.setattr(replay,"OUT",frozen)
    for dest in (None,frozen,frozen/"next"):
        with pytest.raises(ValueError,match="separate"):
            replay.run("dev",1,feature_missing_contract=NATIVE_NULLS,generation_root=dest)
    assert not frozen.exists()
    with pytest.raises(ValueError,match="六列|Early generation|合同"):
        early.build_early1900_dataset(pd.DataFrame(),early.DEFAULT_EARLY,tmp_path/"unused",feature_missing_contract=NATIVE_NULLS)
