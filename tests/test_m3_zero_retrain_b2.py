"""仅合成历史 OOF；拒绝用不同分母或未来分布解释产品容量。"""
import json

import numpy as np
import pandas as pd
import pytest

from scripts import analyze_m3_zero_retrain_b2 as b
from scripts import eval_m3_batch_contract as ev


def sample(lane="big5_live"):
    rows = []
    for month in (8, 9, 10):
        for i in range(12):
            kick = pd.Timestamp(f"2023-{month:02}-10T13:00Z") + pd.Timedelta(minutes=i*5)
            mid = np.int64(2**53 + 100*month+i)
            for side in ("over","under"):
                s = .2 + .02*i + .03*(side=="under") + .11*(month-8)
                u = ev.STATES[(i + (side=="under"))%5]
                rows.append(dict(match_id=mid,season="2023-24",market="goal_line",market_name="全场大小球",
                    side=side,line=[2,2.5,-.25,1.125][i%4],is_star=0,is_half=0,season_round=9,
                    pool_tag="Real_Asian",price_origin="observed",kind="total",mcat="goal",league="EPL",
                    hk_odds=.74 if i%2==0 else .96,unit=u,y_unb=u>=0,kickoff_utc=kick,
                    window_id=f"2023-24_2023-{month:02}",label_available_at=kick+pd.Timedelta(hours=3),
                    seed_std=.01,raw_score_seed_42=s-.01,raw_score_seed_2024=s+.01,raw_score=s,prob_unb=s))
    return ev.normalize(pd.DataFrame(rows),lane,"UNB")


def test_five_state_water_uses_five_weights():
    f = pd.DataFrame([[.1,.2,.3,.15,.25,.8],[.1,.2,.3,.15,.25,1.2]],columns=[*ev.MASS,"hk_odds"])
    unit, water = b.five_state_scores(f)
    np.testing.assert_allclose(unit,[.125,.125])
    np.testing.assert_allclose(water,[.060,.190])
    with pytest.raises(ValueError):
        b.five_state_scores(f.assign(p_push=.5))


def test_daily_caps_live_never_waits_for_a_later_stronger_pick():
    f = sample()
    high = pd.Series(10.,index=f.index)
    high += f.match_id.sub(2**53).mod(100)
    best, official = b.selections(f,"big5_live",high,frozenset(),0.)
    assert best.match_id.dtype == np.dtype("int64")
    for cap in b.CAPS:
        causal = b.capped(official,cap,True)
        diag = b.capped(best,cap,False)
        assert causal.groupby("sales_day").size().eq(cap).all()
        assert diag.groupby("sales_day").size().eq(cap).all()
        assert causal.match_id.sub(2**53).mod(100).max() == cap-1
        assert diag.match_id.sub(2**53).mod(100).min() == 12-cap
    high.loc[f.match_id.sub(2**53).mod(100).eq(11)] += 100
    _, changed = b.selections(f,"big5_live",high,frozenset(),0.)
    assert b.capped(changed,1,True).match_id.tolist()==b.capped(official,1,True).match_id.tolist()


def test_floor_ablation_changes_picks_not_scores_and_allows_no_picks():
    f = sample("big5_early")
    v = pd.Series(np.where(f.hk_odds<.76,5.,-5.),index=f.index)
    _, blocked = b.selections(f,"big5_early",v,frozenset(),.76)
    _, open_floor = b.selections(f,"big5_early",v,frozenset(),0.)
    assert len(blocked)==0 and len(open_floor)==18
    assert b.stats(blocked)["net_profitable_day_rate"] is None
    assert f.raw_score.equals(f.prob_unb)


def test_time_bridge_changes_future_only():
    f = sample()
    later = f.window_id.str.endswith("10") & f.match_id.sub(2**53).mod(100).ge(7)
    old, quiet = ev.standardized_scores(f,"UNB")
    new, _ = ev.standardized_scores(f.assign(raw_score=f.raw_score.mask(later,.999)),"UNB")
    assert quiet == ["2023-24_2023-08"]
    np.testing.assert_array_equal(new[~later],old[~later])
    late = f.assign(ready_at=f.ready_at.mask(f.index==0,pd.Timestamp("2023-09-01",tz="UTC")))
    z, _ = ev.standardized_scores(late,"UNB")
    assert z[late.window_id.str.endswith("09")].isna().all()


def test_selection_diff_and_line_bins_preserve_concrete_keys():
    f = sample()
    a,b2=f.iloc[[0,2]],f.iloc[[1,2,4]]
    diff=b.changes(a,b2)
    assert diff["added"]["keys"][0]["match_id"] == 2**53+800
    assert diff["added"]["market_counts"]=={"goal":2}
    assert diff["added_fixtures"]==[2**53+802] and diff["removed_fixtures"]==[]
    assert diff["changed_selection_same_fixture"]==[2**53+800]
    assert diff["removed"]["summary"]["rows"]==1 and diff["unchanged_keys"]==1
    assert diff["unit_delta"]==pytest.approx(b2.unit.sum()-a.unit.sum())
    bins=b.line_audit(f)
    assert {r["bin"] for r in bins}=={"integer","quarter","half","other"}
    assert sum(r["picks"] for r in bins)==len(ev.picks(f))


def test_risk_includes_initial_loss_and_flat_day_is_not_profitable():
    f = sample().iloc[[0,24,48]].assign(unit=[-.5,-1,0],_pnl=[-.5,-1,0])
    s=b.stats(f)
    assert s["unit_max_daily_drawdown"]==1.5
    assert s["longest_unit_losing_pick_streak"]==s["longest_unit_losing_active_day_streak"]==2
    assert s["net_profitable_day_rate"]==0.


def test_five_module_report_runs_on_synthetic_aligned_arrays():
    f=sample("big5_early")
    scores={name:f.raw_score.to_numpy() for name in b.TARGETS if name not in ("T03_5STATE","F8_live_lineup")}
    scores.update(T03_EV_unit=f.raw_score-.4,T03_EV_water=f.raw_score-.55)
    result=b.analyze(f,scores,"big5_early",frozenset())
    assert set(result)=={"capacity","mechanisms","objectives","ablation","line_expression"}
    assert result["ablation"]["F8_live_lineup"]["status"]=="NOT_APPLICABLE"
    assert set(result["capacity"]["T02_UNIT"]["hk_ge_0.76"])==set(map(str,b.CAPS))
    assert "T02_UNIT" in result["objectives"]["Blend_equal"]["paired_top25"]
    assert result["objectives"]["Blend_prior_z"]["rank_opportunities"]==48
    assert result["ablation"]["F6_referee_cards"]["unit_delta"] == 0
    result["identity"]={"scope":{"clock":"historical J1","maturity_evidence":"floor"}}
    report={"tracks":{"big5_early":result},"scope":"test"}
    assert "T03_EV_water" in b.markdown(report)
    json.dumps(report,allow_nan=False)


def write_receipts(tmp_path, cfg, lane):
    f = sample(lane)
    f["window_cutoff_utc"] = f.window_id.map(lambda k: pd.Timestamp(k.split("_")[1]+"-01",tz="UTC"))
    for exp,target in b.TARGETS.items():
        if exp.startswith("F8_") and lane=="big5_early":
            continue
        g=f.copy()
        p=g.raw_score
        if target not in ("UNB","5STATE"):
            g=g.drop(columns="prob_unb")
            g[{"UNIT":"pred_unit","WATER":"pred_pnl","WIN":"prob_win"}[target]]=p
        if target=="5STATE":
            for col,v in zip(ev.MASS,[.8*(1-p),.2*(1-p),.6*p,.3*p,.1*p]):
                g[col]=v
            g["ev_unit"]=g[ev.MASS].to_numpy() @ ev.STATES
        pq=tmp_path / f"{lane}_{exp}.parquet"
        g.to_parquet(pq,index=False)
        ident=dict(track=lane,exp_id=exp,seeds=[42,2024],windows=sorted(g.window_id.unique()),
                   smoke_windows=0,verify_sha256=True,config_sha256=ev.frozen.semantic(cfg),
                   data_sha256=cfg["tracks"][lane]["data_sha256"],clock="early",maturity_evidence="historical_proxy")
        rec=dict(status="DONE",identity=ident,target_type=target,oof_sha256=ev.frozen.file_sha(pq))
        pq.with_suffix(".receipt.json").write_text(json.dumps(rec),encoding="utf-8-sig")
    return f


def test_signed_cli_report_and_reject_wrong_experiment(tmp_path,monkeypatch):
    lane = "big5_early"
    cfg = ev.frozen.load_config(ev.CONFIG)
    cfg["windowing"]["dev_window_count"] = 3  # 测试控制规模；正式 CLI 从冻结配置读 31。
    f=write_receipts(tmp_path,cfg,lane)
    write_receipts(tmp_path,cfg,"big5_live")
    monkeypatch.setattr(ev.frozen,"load_config",lambda path: cfg)
    out=tmp_path/"out"
    b.main(["--oof-dir",str(tmp_path),"--out-dir",str(out)])
    result=ev.read_json(out/"zero_retrain_b2.json")
    assert set(result["tracks"])==set(ev.LANES) and result["fit_calls"]==0
    for lane_result in result["tracks"].values():
        bins=lane_result["line_expression"]["C1"]
        ledger=lane_result["mechanisms"]["C1"]["hk_ge_0.76"]["causal_threshold_uncapped"]
        assert sum(x["causal_unit"] for x in bins)==pytest.approx(ledger["units"])
    assert "因果限额" in (out/"zero_retrain_b2.md").read_text(encoding="utf-8-sig")
    base,scores,proof=b.load_lane(tmp_path,lane,cfg)
    assert len(base)==len(f) and "T03_EV_water" in scores and len(proof["oof_sha256"])==6
    path=tmp_path / f"{lane}_T02_UNIT.receipt.json"
    rec=ev.read_json(path)
    rec["identity"]["exp_id"]="T04_WATER"
    path.write_text(json.dumps(rec),encoding="utf-8-sig")
    with pytest.raises(ValueError,match="signed night batch"):
        b.load_lane(tmp_path,lane,cfg)
