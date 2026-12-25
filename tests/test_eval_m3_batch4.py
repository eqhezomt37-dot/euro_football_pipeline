"""无外部资产：手算、成对统计与临时带摘要的 OOF 端到端校验。"""
import json

import numpy as np
import pandas as pd
import pytest

from scripts import eval_m3_batch4 as e
from scripts.kaggle_m3_batch3_runner import score_frame


def cell(folder, name, shift=0, lane="big5_early", target="5STATE"):
    rows=[]
    for i in range(16):
        kick=pd.Timestamp("2024-08-03T17:00Z")+pd.Timedelta(days=i)
        for j in range(2):
            unit=([-1.,1.,0.,1.] if not j else [1.,1.,-1.,-1.])[i%4]
            rows.append(dict(match_id=np.int64(2**34+i),unit=unit,y_unb=int(unit>=0),
                 window_id="2024-25_2024-08",season="2024-25",market="goal_line" if not j else "corner_line",
                 mcat="goal" if not j else "corner",kind="total",side="over",line=2. if not j else 9.5,is_half=0,
                 kickoff_utc=kick,ready_at=kick+pd.Timedelta(hours=3),hk_odds=.8+.1*j,
                 window_cutoff_utc=pd.Timestamp("2024-08-01T00:00Z"),is_star=0,pool_tag="Real_Asian",
                 price_origin="observed",legal_mask=21 if not j else 17))
    f=pd.DataFrame(rows).astype({"match_id":"int64"})
    x=.35+((np.arange(len(f))+shift)%9)/30
    seeds=[17];w=np.column_stack([1-x,np.zeros(len(x)),np.zeros(len(x)),np.zeros(len(x)),x])
    f=f.join(score_frame({17:w if target=="5STATE" else x},seeds,target,f.index))
    path=folder/f"{lane}_{name}.parquet";f.to_parquet(path,index=False)
    cfg=e.ev.frozen.load_config(e.ev.CONFIG);lc=cfg["tracks"][lane]
    i=dict(track=lane,exp_id=name,target_type=target,seeds=seeds,windows=list(f.window_id.unique()),
           data_sha256=lc["data_sha256"],config_sha256=e.ev.frozen.semantic(cfg),feature_order_sha256="2"*64,smoke_windows=1,
           verify_sha256=True,maturity_evidence="explicit_publication",clock=lc.get("historical_proxy_note",lc["clock"]))
    r=dict(status="DONE",rows=len(f),identity=i,model_count=1,feature_count=3,oof_sha256=e.ev.frozen.file_sha(path))
    path.with_suffix(".receipt.json").write_text(json.dumps(r));return path,r


def test_ordered_rps_and_invalid():
    eye=np.eye(5)
    assert e.ordered_rps(eye,e.ev.STATES)==0
    assert e.ordered_rps(eye[[4]],[-1])==1
    assert e.ordered_rps(eye[[1]],[-1])==.25
    with pytest.raises(ValueError): e.ordered_rps([[1,1,0,0,0]],[-1])
    with pytest.raises(ValueError): e.ordered_rps(eye[:1],[.2])


@pytest.mark.parametrize("n0,u0,n1,u1",[(4,2.,10,3.),(10,3.,4,2.),(8,-3.,0,0.)])
def test_volume_plus_quality(n0,u0,n1,u1):
    v=e.quantity_quality(n0,u0,n1,u1)
    assert v["quantity"]+v["quality"]==pytest.approx(u1-u0)
    assert e.quantity_quality(0,0.,4,2.)["quantity"] is None


def test_corrections_and_pareto_hand_computed():
    p=[.2,.01,.04,.03]
    assert e.adjust_pvalues(p,"holm")==pytest.approx([.2,.04,.09,.09])
    assert e.adjust_pvalues(p,"bh")==pytest.approx([.2,.04,.16/3,.16/3])
    assert e.pareto_flags([[1,4],[0,3],[2,2],[None,4],[2,2]])==[True,False,True,None,True]
    with pytest.raises(ValueError): e.adjust_pvalues([np.nan],"bh")


def test_win_denominators_and_profitable_days(tmp_path):
    path,r=cell(tmp_path,"A")
    f,_=e._load(path)
    s=f.loc[f.mcat.eq("goal")].iloc[:4].copy()
    assert s.unit.tolist()==[-1.,1.,0.,1.]
    d=e.book(s,set(f.sales_day))
    assert d["win_rate_all"]==.5 and d["win_rate_non_push"]==pytest.approx(2/3)
    assert d["unit"]["profitable_days_all"]==2/16 and d["unit"]["profitable_days_active"]==.5
    assert d["unit"]["drawdown_pick"]==1 and d["water"]["drawdown_daily"]==1
    assert e.book(s.loc[s.unit.eq(0)],set(f.sales_day))["win_rate_non_push"] is None


def test_cli_ablation_signed_summary_and_independent_lanes(tmp_path):
    a,rec=cell(tmp_path,"A");cell(tmp_path,"B",5);cell(tmp_path,"A",6,lane="big5_live",target="UNB")
    cfg={"big5_early":{"E0":{"components":["A"]},"E1":{"components":{"A":1,"B":2},"family":"confirmatory"}}}
    meta={"track":"big5_early","exp_id":"A","scope":"offline_window_top25","oof_sha256":rec["oof_sha256"],
          "rows":[dict(window_id="2024-25_2024-08",mode="one_side",delta=0,n=32,prob_mad=0.,prob_p95=0.,prob_p99=0.,
                       ev_unit_drift=0.,spearman=1.,top25_overlap=1.,candidate_jaccard=1.,selection_flip_rate=0.,pure_unit_delta=0.,water_net_delta=0.)]}
    meta["rows"]=[{**meta["rows"][0],"mode":m,"delta":d} for m in ("one_side","both_same","both_opposite","realistic_random")
                  for d in (0.,.005,-.005,.01,-.01,.02,-.02,.03,-.03,.05,-.05,.1,-.1)]
    pp=tmp_path/"big5_early_A_perturb.json";pp.write_text(json.dumps(meta));rec["perturb_sha256"]=e.ev.frozen.file_sha(pp)
    a.with_suffix(".receipt.json").write_text(json.dumps(rec))
    zero=tmp_path/"external.json";zero.write_text('{"task":"synthetic"}')
    dest=tmp_path/"out"
    e.main(["--oof-dir",str(tmp_path),"--out-dir",str(dest),"--candidates-json",json.dumps(cfg),"--perturb-dir",str(tmp_path),"--zero-retrain-json",str(zero)])
    p=dest/"batch4_eval_summary.json";assert p.read_bytes().startswith(b"\xef\xbb\xbf")
    r=json.loads(p.read_text(encoding="utf-8-sig"));c=r["tracks"]["big5_early"]["candidates"]["E1"]
    assert set(c["ablations"])=={"A","B"} and type(c["pareto"])==bool
    x,y=c["ablations"].values()
    for v in (x,y):
        assert v["n_resamples"]==2000 and v["n"]==16 and v["days"]==16
        assert v["scope"]=="top25_pure_units_per_common_fixture" and v["ci_low"]<=v["ci_high"]
        assert v["p_adjusted"]>=v["p_raw"]
        assert v["quantity_quality"]["delta_u"]==pytest.approx(v["difference_mean"]*16)
    assert r["tracks"]["big5_live"]["candidates"]=={}
    assert r["chart_rows"]["perturbation"][0]["prob_mad"]==0.
    assert r["zero_retrain"]["scope"]=="external_summary_not_pooled"
    assert len(r["chart_rows"]["legal_comparison"])==2 and r["chart_rows"]["ev_deciles"]
    assert "历史" in (dest/"batch4_eval_summary.md").read_text(encoding="utf-8")
    pp.write_text("{}")
    with pytest.raises((KeyError,ValueError)): e.evaluate([tmp_path],cfg,[tmp_path])
    a.with_suffix(".receipt.json").unlink()
    with pytest.raises(ValueError,match="receipt"): e.evaluate([tmp_path])


def test_no_intersection_or_seed_clock_mixing(tmp_path):
    p,r=cell(tmp_path,"A"); f,_=e._load(p);x=f.iloc[1:].copy()
    with pytest.raises(ValueError,match="分母"): e.fuse({"A":(f,r),"B":(x,r)},{"components":["A","B"]})
    q={**r,"identity":{**r["identity"],"clock":"other"}}
    with pytest.raises(ValueError,match="scope"): e.fuse({"A":(f,r),"B":(f,q)},{"components":["A","B"]})
    p.with_suffix(".receipt.json").write_text(json.dumps(q))
    with pytest.raises(ValueError,match="clock"): e._load(p)
    p.with_suffix(".receipt.json").write_text(json.dumps(r))
    assert not e.evaluate([tmp_path],{"big5_early":{"E2":{"components":["A","missing"]}}})["tracks"]["big5_early"]["candidates"]["E2"]["reason"]==""


def test_calibration_handfit_and_no_manufactured_mle():
    p=[.25]*4+[.75]*4
    known=e.calibration(p,[0,0,0,1,0,1,1,1])
    assert known["intercept"]==pytest.approx(0.,abs=1e-7)
    assert known["slope"]==pytest.approx(1.,abs=1e-7)
    assert e.calibration(p,[0]*4+[1]*4)["slope"] is None


def test_stress_alias_and_native_units_fail_closed(tmp_path):
    p,r=cell(tmp_path,"binary",target="UNB"); f,_=e._load(p)
    with pytest.raises(ValueError,match="incompatible native"):
        e.fuse({"binary":(f,r)},{"components":["binary"],"scale":"ev_unit"})
    with pytest.raises(ValueError,match="no mature"):
        e.fuse({"binary":(f,r)},{"components":["binary"],"scale":"past_z"})
    frame=pd.read_parquet(p); frame["season"]="2026-27"; frame.to_parquet(p,index=False)
    r["oof_sha256"]=e.ev.frozen.file_sha(p)
    p.with_suffix(".receipt.json").write_text(json.dumps(r))
    with pytest.raises(ValueError,match="stress-only"):
        e._load(p)


def test_real_asian_half_corner_can_have_model_derived_prices(tmp_path):
    path,r=cell(tmp_path,"half_corner")
    f=pd.read_parquet(path)
    m=f.market.eq("corner_line")
    f.loc[m,"market"]="corner_asian_half"
    f.loc[m,"kind"]="hcap"
    f.loc[m,"side"]="home"
    f.loc[m,"line"]=-1.5
    f.loc[m,"is_half"]=1
    f.loc[m,"is_star"]=1
    f.loc[m,"price_origin"]="model_derived"
    # Batch3 历史 OOF 无 bitset，必须从已签的原几何重建。
    f=f.drop(columns="legal_mask")
    f.to_parquet(path,index=False)
    r["oof_sha256"]=e.ev.frozen.file_sha(path)
    path.with_suffix(".receipt.json").write_text(json.dumps(r))
    loaded,_=e._load(path)
    rows=loaded.loc[loaded.market.eq("corner_asian_half")]
    assert len(rows)==16 and rows.is_star.eq(1).all()
    assert rows.pool_tag.eq("Real_Asian").all() and rows.price_origin.eq("model_derived").all()
    assert rows.legal_mask.eq(17).all() and rows.legal_mask_source.eq("derived_from_signed_geometry").all()
    result=e.evaluate([tmp_path])["tracks"]["big5_early"]["cells"]["half_corner"]
    assert result["L0_scope"]["source_counts"]=={"observed":16,"model_derived":16}
    assert set(result["L4_stability"]["price_origin"])=={"observed","model_derived"}


def test_mask_tampering_and_invalid_geometry_fail(tmp_path):
    path,r=cell(tmp_path,"mask")
    f=pd.read_parquet(path)
    f.loc[f.market.eq("corner_line"),"legal_mask"]=31
    f.to_parquet(path,index=False)
    r["oof_sha256"]=e.ev.frozen.file_sha(path)
    path.with_suffix(".receipt.json").write_text(json.dumps(r))
    with pytest.raises(ValueError,match="legal_mask disagrees"):
        e._load(path)
    f=f.drop(columns="legal_mask")
    f.loc[f.market.eq("corner_line"),"line"]=9.125  # 非派生真盘不允许未知八分之一档
    f.to_parquet(path,index=False)
    r["oof_sha256"]=e.ev.frozen.file_sha(path)
    path.with_suffix(".receipt.json").write_text(json.dumps(r))
    with pytest.raises(ValueError): e._load(path)


@pytest.mark.parametrize("change", ["unsigned", "wrong_frozen_sha", "wrong_config_sha"])
def test_frozen_scope_fails_closed(tmp_path, change):
    path, receipt = cell(tmp_path, "frozen")
    if change == "unsigned":
        receipt["identity"]["verify_sha256"] = False
    else:
        field = "data_sha256" if change == "wrong_frozen_sha" else "config_sha256"
        receipt["identity"][field] = "0" * 64
    path.with_suffix(".receipt.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="scope|frozen"):
        e._load(path)


@pytest.mark.parametrize(("field", "value", "message"), [
    ("status", "SKIPPED_REUSE", "not DONE"),
    ("rows", 1, "rows/windows"),
    ("windows", ["2024-25_2024-09"], "rows/windows"),
    ("oof_sha256", "0" * 64, "changed artifact"),
])
def test_receipt_binds_status_bytes_and_scope(tmp_path, field, value, message):
    path, receipt = cell(tmp_path, "scope")
    (receipt["identity"] if field == "windows" else receipt)[field] = value
    path.with_suffix(".receipt.json").write_text(json.dumps(receipt), encoding="utf-8-sig")
    with pytest.raises(ValueError, match=message):
        e._load(path)


def test_is_lexsorted_and_ensure_sorted_skip_redundant_sort():
    df_sorted = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "y", "a"]})
    assert e._is_lexsorted(df_sorted, ["a", "b"]) is True
    assert e._ensure_sorted_by_key(df_sorted, ["a", "b"]) is df_sorted

    df_unsorted = pd.DataFrame({"a": [1, 1, 2], "b": ["y", "x", "a"]})
    assert e._is_lexsorted(df_unsorted, ["a", "b"]) is False
    fixed = e._ensure_sorted_by_key(df_unsorted, ["a", "b"])
    assert fixed["b"].tolist() == ["x", "y", "a"]

    df_nan = pd.DataFrame({"a": [1.0, np.nan, 2.0], "b": [1, 2, 3]})
    assert e._is_lexsorted(df_nan, ["a", "b"]) is False



def test_clean_snapshot_shared_only_within_run_and_oofs_always_verified(tmp_path, monkeypatch):
    from collections import Counter
    folder = tmp_path/"oofs"
    folder.mkdir()
    cfg = e.ev.frozen.load_config(e.ev.CONFIG)
    manifest = {"tracks":{}, "original_sha256":{}}
    mp = tmp_path/"clean.json"
    for lane in e.ev.LANES:
        lc = cfg["tracks"][lane]
        clean_file = (tmp_path/lc["data_file"]).stem+"_clean.parquet"
        (tmp_path/clean_file).write_bytes(lane.encode())
        manifest["tracks"][lane] = dict(file=clean_file, sha256=e.ev.frozen.file_sha(tmp_path/clean_file))
        manifest["original_sha256"]["output/v4/kaggle_research_pack/"+lc["data_file"]] = lc["data_sha256"]
    mp.write_text(json.dumps(manifest))
    for lane in e.ev.LANES:
        _, identity = e.load_clean_manifest(mp,lane,cfg["tracks"][lane])
        for name in ("A","B"):
            p,r = cell(folder,name,lane=lane)
            r["identity"].update(clean_manifest=identity,data_sha256=identity["clean_sha256"])
            p.with_suffix(".receipt.json").write_text(json.dumps(r))
    real_clean,real_oof=e.load_clean_manifest,e.verify_oof_receipt_bytes_and_scope
    checked,read=Counter(),Counter()
    def clean(path,lane,lc):
        checked[lane]+=1
        return real_clean(path,lane,lc)
    def oof(path,receipt):
        read[path.name]+=1
        return real_oof(path,receipt)
    monkeypatch.setattr(e,"load_clean_manifest",clean)
    monkeypatch.setattr(e,"verify_oof_receipt_bytes_and_scope",oof)
    e.evaluate([folder],clean_manifest=mp)
    assert checked=={lane:1 for lane in e.ev.LANES}
    assert read=={f"{lane}_{n}.parquet":1 for lane in e.ev.LANES for n in ("A","B")}
    payload=p.read_bytes()
    p.write_bytes(payload+b"x")
    with pytest.raises(ValueError, match="changed artifact"):
        e.evaluate([folder],clean_manifest=mp)
    p.write_bytes(payload)
    (tmp_path/identity["clean_file"]).write_bytes(b"mutated")
    with pytest.raises(ValueError, match="clean input SHA"):
        e.evaluate([folder],clean_manifest=mp)


def test_loco_full_rank_once_exact_common_window_ceil_and_seed(tmp_path, monkeypatch):
    cells = {}
    for i,name in enumerate("ABC"):
        p,r=cell(tmp_path,name,i)
        f,_=e._load(p)
        # 两个非整除窗口、错序、同分，避免只验证整齐无平局的输入。
        f.loc[f.match_id < 2**34+5, "window_id"]="2024-25_2024-07"
        f["ev_unit"]=f.ev_unit.round(1)
        cells[name]=f.sample(frac=1,random_state=i),r
    spec={"components":{"A":1,"B":2,"C":3}}
    paired,top=e._paired,e._top
    comparisons=[]
    def reference(a,b,*,full_picks):
        old_top=top(b.sort_values(e.b3.KEY).reset_index(drop=True),.25)
        pd.testing.assert_frame_equal(old_top,full_picks,check_exact=True)
        old=paired(a,b)
        new=paired(a,b,full_picks=full_picks)
        assert new==old
        comparisons.append(old)
        return new
    with monkeypatch.context() as mp:
        mp.setattr(e,"_paired",reference)
        old_full,old_cuts,_,_=e.fuse(cells,spec)
    assert len(comparisons)==3
    calls=[]
    def count(f,frac):
        calls.append(frac)
        return top(f,frac)
    monkeypatch.setattr(e,"_top",count)
    full,cuts,c,_,rank=e.fuse(cells,spec,return_ranking=True)
    assert cuts==old_cuts
    pd.testing.assert_frame_equal(old_full,full,check_exact=True)
    e.describe(full,"big5_early","E1","ev_unit",c,{k:[] for k in e.TABLES},universe=rank)
    assert calls==[1.,.25,.25,.25]
    other = dict(cells)
    other["B"] = cells["B"][0].iloc[1:],cells["B"][1]
    with pytest.raises(ValueError,match="分母"):
        e.fuse(other,spec)


def test_describe_allows_all_nan_market_prior_and_rejects_partial_nan(tmp_path):
    p, r = cell(tmp_path, "nanprior")
    f, _ = e._load(p)
    # 模拟 Plan 1：缺同场总盘行将全部 5 列理论先验置 NaN，应正常通过并显式记录覆盖率。
    for col, val in zip(e.MKT, [0.2, 0.1, 0.2, 0.1, 0.4]):
        f[col] = val
    f.loc[0, e.MKT] = np.nan
    tables = {k: [] for k in e.TABLES}
    e.describe(f, "big5_early", "nanprior", "5state", {}, tables)
    assert len(tables["market_model"]) == 5
    row0 = tables["market_model"][0]
    assert row0["n"] == len(f) - 1 and row0["n_total"] == len(f)
    assert np.isclose(row0["prior_coverage"], (len(f) - 1) / len(f))
    # 部分 NaN 行仍应严格阻断。
    f.loc[1, e.MKT[0]] = np.nan
    with pytest.raises(ValueError, match="部分 NaN"):
        e.describe(f, "big5_early", "nanprior", "5state", {}, {k: [] for k in e.TABLES})
