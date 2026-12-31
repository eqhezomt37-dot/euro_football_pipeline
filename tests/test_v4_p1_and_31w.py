"""Independent entry-point tests on small, out-of-time fixtures; no production files are written."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app import v4_cutover_input as capture
from model.features import build_big5_v2 as hist, v2_prematch as online
from model.features.v4_missing_contract import NATIVE_NULLS, mature_season_round
from prediction import frozen_live_heads
from products.policy import _prepare_online
from scripts import v4_clean_rebuild_6w as r
from verification import live_cutover
from test_ckpt_only_parity import fixture_db
from test_v4_clean_rebuild_6w import split_fixture_rows
from test_v4_ecs_live_cutover import candidates
from test_v4_native_missing_contract import sparse_case


def test_native_cutover_vs_historical_build_missing_xi_and_transform(fixture_db,tmp_path,monkeypatch):
    captured={}
    offline=hist.build_big5_v2_dataset
    online_builder=online.build_v2_prematch_rows
    def offline_spy(*args,**kw):
        rows=offline(*args,**kw)
        if kw.get("t20_replay") is not None:captured["historical"]=rows.copy()
        return rows
    def online_spy(matches,**kw):
        if kw.get("feature_missing_contract")==NATIVE_NULLS and kw.get("track")=="live":
            captured["matches"]=matches
        return online_builder(matches,**kw)
    monkeypatch.setattr(hist,"build_big5_v2_dataset",offline_spy)
    monkeypatch.setattr(online,"build_v2_prematch_rows",online_spy)
    sparse_case(fixture_db,tmp_path,monkeypatch,True)
    at=pd.Timestamp("2025-01-15T19:40Z")
    cfg={"selection":{"mode":"live_wave"},"feature_missing_contract":NATIVE_NULLS}
    def make(cfg):
        return capture._frame(captured["matches"],dict(cfg=cfg,f14=None),at,fixture_db,tmp_path/"blank.joblib")
    off=captured["historical"];on=make(cfg)
    def aligned(x):
        return x.loc[x.market_key.isin(["goal_line","corner_line"])].set_index(["market_key","side_tag"]).sort_index()
    a,b=aligned(off),aligned(on)
    assert len(a)==len(b)==4 and a.index.equals(b.index)
    for side in (a,b):
        assert (side.season_round==side.team_played_min+1).all()
        assert side.live_xi_overlap_dir.isna().all()
    # Same controlled stress input entering the two model-matrix paths, not a claim about real margin values.
    cols=["margin_sharpe","season_round","live_xi_overlap_dir"]
    x=r.model_x(a.assign(margin_sharpe=5.),cols,"Slim38F")
    y=frozen_live_heads.matrix(b.assign(margin_sharpe=5.),cols,{"margin_sharpe_clip":[-3,3]})
    assert (y[:,0]==3).all() and np.array_equal(np.isnan(x),np.isnan(y)) and np.nanmax(abs(x-y))<1e-12
    # Intercept precisely at the learner input, after the release forwards its frozen options.
    original_matrix=frozen_live_heads.matrix
    class Captured(Exception):pass
    def take(rows,columns,transforms,means):
        np.testing.assert_allclose(original_matrix(rows,columns,transforms,means),x,atol=1e-12,rtol=0,equal_nan=True)
        assert transforms=={"margin_sharpe_clip":[-3,3]}
        raise Captured
    prepared=b.assign(margin_sharpe=5.,legal_mask=17)
    with monkeypatch.context() as patch:
        patch.setattr(frozen_live_heads,"matrix",take)
        patch.setattr(live_cutover,"validate_wave",lambda *_:prepared)
        with pytest.raises(Captured):
            live_cutover.score_wave(prepared,{},dict(cfg={**cfg,"feature_transforms":{"margin_sharpe_clip":[-3,3]}},
                                                   columns=cols,dual={},card=None),at)
    legacy=make({"selection":{"mode":"live_wave"}})
    assert legacy.live_xi_overlap_dir.eq(0.).all() and "feature_missing_contract" not in legacy
    assert [mature_season_round(i) for i in (0,4,37)]==[1,5,38]
    with pytest.raises(ValueError):mature_season_round(38)


def test_numeric_pins_fail_closed(tmp_path,monkeypatch):
    cfg=json.loads(live_cutover.CONFIG.read_bytes()); live_cutover.verify_numeric_code(cfg,r.ROOT)
    pins={n:hashlib.sha256((r.ROOT/n).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
          for n in live_cutover.NUMERIC_CORE}
    live_cutover.verify_numeric_code({"code_sha256":pins},r.ROOT)
    for broken in ({},None,{**pins,"../escape":"0"*64},{**pins,"products/policy.py":"0"*64}):
        with pytest.raises(ValueError,match="code_sha256"):live_cutover.verify_numeric_code({"code_sha256":broken},r.ROOT)
    # Assert the release loader actually checks the pins before attempting to open any weights.
    target=tmp_path/"configs"/"v4.json";target.parent.mkdir();target.write_text(json.dumps({**cfg,"code_sha256":{}}))
    monkeypatch.setattr(live_cutover,"CONFIG",target)
    with pytest.raises(ValueError,match="code_sha256"):live_cutover.assets(tmp_path,"invalid")


def prepare(c,h,mirror=True):
    return _prepare_online(c,h,"live_wave","mature_only","opportunity_row",0.,None,None,mirror_sym=mirror)


def test_immutable_maturity_coalesced_only_in_history():
    f=candidates();t=pd.Timestamp(f.kickoff_utc.iloc[0])+pd.Timedelta(minutes=150)
    fresh=f.assign(label_available_at=pd.NaT); snapshot=fresh.copy(deep=True)
    assert prepare(fresh,None)[4].empty
    mature=f.assign(label_available_at=t);raw,eligible,pool,src,rows,ready=prepare(fresh,mature)
    assert len(src)==2 and src.label_available_at.eq(t).all() and len(rows)==1
    assert ready.tolist()==[t.value] and np.searchsorted(ready,t.value,side="left")==0
    assert np.searchsorted(ready,t.value+1,side="left")==1 and pool.label_available_at.isna().all()
    pd.testing.assert_frame_equal(fresh,snapshot)
    for other in [mature.assign(ev_unit=[.3,-.3]),mature.assign(hk_odds=.83),
                  mature.assign(p_win=[.7,.25],p_loss=[.3,.75]),
                  mature.assign(label_available_at=t-pd.Timedelta(seconds=1))]:
        with pytest.raises(ValueError,match="conflicting opportunity history"):prepare(fresh,other)
    with pytest.raises(ValueError,match="conflicting opportunity history"):
        prepare(mature,mature.assign(label_available_at=t+pd.Timedelta(seconds=1)))
    g=mature.assign(match_id=mature.match_id+1)
    exact=prepare(fresh,g)
    assert len(exact[3])==4
    pd.testing.assert_frame_equal(exact[2],prepare(fresh,None)[2])


@pytest.mark.parametrize("start",["2024-04-29","2024-12-30"])
def test_week_cap_uses_chronological_prefix(start):
    times=pd.date_range(start,periods=4,freq="D",tz="UTC")
    tab=pd.DataFrame(dict(decision_at=times,sales_day=times,match_id=np.arange(4,dtype=np.int64)+1,
        window_id=["old","old","new","new"],partition=["history","history","evaluation","evaluation"],
        market_key="card",side_tag="over",line=1.5,price_origin="observed",risk_or_ev=[1,2,99,100]))
    assert r.selected_window(tab,"new",2).empty
    assert r.selected_window(tab,"new",3).match_id.tolist()==[3]
    pd.testing.assert_frame_equal(r.selected_window(tab,"new"),tab.iloc[2:])
    # Same week from adjacent *evaluation* months counts too.
    assert r.selected_window(tab.assign(partition="evaluation"),"new",3).match_id.tolist()==[3]


def test_continuous_batches_causal_and_freeze_disjoint():
    one=split_fixture_rows().query("kickoff_utc >= '2023-11-01T00:00Z'").copy()
    a,b="2023-24_2023-11","2023-24_2023-12"
    first=one.assign(window_id=a,partition="evaluation")
    second=first.assign(window_id=b,match_id=first.match_id+900,
        decision_at=first.decision_at+pd.DateOffset(months=1),kickoff_utc=first.kickoff_utc+pd.DateOffset(months=1))
    stress=second.assign(window_id="freeze",season="2026-27")
    sets=list(r.replay_batches([(b,second),("freeze",stress),(a,first)],True))
    assert [w for w,_ in sets]==[(a,b),("freeze",)]
    assert sets[0][1].decision_at.is_monotonic_increasing and sets[0][1].season.ne("2026-27").all()
    with pytest.raises(ValueError):list(r.replay_batches([(a,first),(b,second.assign(match_id=first.match_id))],True))
    with pytest.raises(ValueError):list(r.replay_batches([(a,first.assign(partition="history"))],True))


def test_opt_arms_and_quantization():
    default=set(r.ARMS)
    new={"Slim38F_dyn3","M1a_split3_48m","Slim38F_D1_bin05","Slim38F_D2_zero_water"}
    assert not new&default and len(default)==8
    assert ({"Slim38F","M2_split3_60m_cat"}|new)<=r.SHOCK
    cols=r.V4_REBUILD_6W["Slim38F"]["features"]
    assert r.columns("Slim38F_dyn3",cols+list(r.DYNAMIC))==cols+list(r.DYNAMIC)
    assert [months for _,months in r.plan("M1a_split3_48m")]==[48,48,36]
    f=pd.DataFrame(dict(margin_sharpe=[5.],mkt_water_skew=[.071]))
    assert r.model_x(f,list(f),"Slim38F_D1_bin05").tolist()==[[3.,.05]]
    assert r.model_x(f,list(f),"Slim38F_D2_zero_water").tolist()==[[3.,0.]]


def test_water_shock_respects_implied_probability_units():
    old=pd.DataFrame(dict(hk_odds=[.8,1.1,.8],opp_hk_odds=[1.1,.8,1.1],early_to_t20_water_delta=[.005,-.005,np.nan]))
    alt=old.assign(hk_odds=[.83,1.07,.83],opp_hk_odds=[1.07,.83,1.07])
    delta=(1/1.83-1/2.07-1/1.8+1/2.1)/2
    got=r.reprice_dynamic_water(old,alt)
    np.testing.assert_allclose(got,[.005+delta,-.005-delta,np.nan],rtol=0,atol=1e-14)


def test_continuous_split_merge_grid_cpu(tmp_path_factory,monkeypatch):
    tmp=tmp_path_factory.mktemp("native_oof");src=tmp/"source"/"dev";src.mkdir(parents=True)
    f=split_fixture_rows();f.to_parquet(src/"rows.parquet",index=False)
    sig={"schema":r.STRICT,"files":{"rows.parquet":r.sha(src/"rows.parquet")}}
    r.write(src/"receipt.json",sig)
    monkeypatch.setattr(r,"STATE",dict(dev=f,receipt=sig,cfg=r.tree_config.load_config(r.ROOT/"configs/research_base_v1.yaml"),
                                       threads=1,device="cpu"))
    monkeypatch.setattr(r,"worker",lambda *_:None)
    arm="M2_split3_60m_cat";w=r.SIX[0];out=tmp/"separate"
    flags=["--source",str(src.parent),"--out-root",str(out),"--smoke","--arms",arm,"--windows",w,
           "--continuous-oof","--workers","1","--threads","1","--xgb-device","cpu","--seeds","42"]
    with pytest.raises(SystemExit):r.main(flags+["--cold-diagnostic"])
    for fam in r.prior_recipe(arm):r.main(flags+["--families",fam])
    monkeypatch.setattr(r,"train_head",lambda *_a,**_kw:pytest.fail("merge/eval called fit"))
    r.main(flags+["--merge-families"]);cell=out/arm/w
    rec=json.loads((cell/"receipt.json").read_bytes())
    assert rec["identity"]["policy_memory"]=="continuous_oof" and rec["physical_fits"]==9 and rec["merge_fits"]==0
    assert not (cell/"history_oof.parquet").exists() and pd.read_parquet(cell/"oof.parquet").partition.eq("evaluation").all()
    for other in (True,False):
        with pytest.raises(ValueError):r.verify_cell(cell,{**rec["identity"],"policy_memory":other})
    r.main(flags+["--eval-only","--policy-grid"])
    assert (out/"evaluation_grid"/"receipt.json").is_file()


def test_all31_empty_august_is_checked(tmp_path):
    aug=[w for w in r.dual.WINDOWS if w.endswith("-08")]
    f=pd.DataFrame([dict(match_id=np.int64(i+1),season=w[:7],kickoff_utc=pd.Timestamp(w[-7:]+"-15",tz="UTC"),
                         team_played_min=2,line=1.5,kind="total") for i,w in enumerate(aug)])
    d=tmp_path/"dev";d.mkdir();f.to_parquet(d/"rows.parquet")
    windows=r.parse_windows("all31,freeze",tmp_path)
    assert len(windows)==29 and windows[-1]=="freeze" and set(windows[:-1])==set(r.dual.WINDOWS)-set(aug)
    assert r.parse_windows(windows[1],tmp_path)==[windows[1]]
    assert r.parse_windows(aug[0],tmp_path)==[]
    f.loc[0,"team_played_min"]=4;f.to_parquet(d/"rows.parquet")
    with pytest.raises(ValueError,match="8月"):r.parse_windows("all31",tmp_path)
    assert r.reference_31(tmp_path,windows) is None
