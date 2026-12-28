"""Phase 1A isolated contract regressions; no model fitted, no local football assets used."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts import v34_phase1a_train as run


def record(match=1, side="home", unit=1., odds=.76):
    when = pd.Timestamp("2024-11-01 17:40Z")
    return dict(match_id=np.int64(match), pair_id=f"{match}_hcap", market="hcap_g_ft",
                market_key="hcap_g_ft", side_tag=side, line=-.5, is_half=0, is_star=0,
                price_origin="observed", kickoff_utc="2024-11-01T18:00:00Z", season="2024-25",
                league="PL", team_played_min=10, hk_odds=odds, mcat="goal", kind="hcap",
                rel_round=10, pool_tag="Real_Asian", y_win=unit>0, y_unb=unit>=0, y_push=unit==0,
                _when=when, unit=unit)


def test_mixed_physical_prefix_never_materializes_exposure_payload(tmp_path):
    rows=pd.DataFrame({"season":["2022-23","2025-26","2026-27"],"unit":[1.,-1.,999.]})
    p=tmp_path/"sample.parquet"
    rows.to_parquet(p,index=False,row_group_size=3)
    out=run.restrict_dev(p,["season","unit"])
    assert out.unit.tolist()==[1.,-1.]
    rows.iloc[[0,2,1]].to_parquet(p,index=False,row_group_size=3)
    with pytest.raises(ValueError,match="contiguous physical prefix"):
        run.restrict_dev(p,["season","unit"])


def test_dual_uses_exact_same_keys_water_clock_and_legal_mass(monkeypatch):
    v=pd.DataFrame([record(),record(2,"away",-1.,.9)])
    b=v.copy()
    b["window_id"]=run.SMOKE
    b["decision_at"]=b["_when"]
    b["legal_mask"]=17
    b[run.PROBS]=[[.5,0,0,0,.5],[.75,0,0,0,.25]]
    c=b.iloc[::-1].copy()
    c[run.PROBS]=[[.25,0,0,0,.75],[.0,0,0,0,1.]]
    def fake_read(path, cols):
        return (b if str(path).endswith("big5_live_B04_B_5state_init_score.parquet") else c).copy()
    monkeypatch.setattr(run,"restrict_dev",fake_read)
    out=run.d_pred(v,run.SMOKE,Path("fake"))
    assert out.score.tolist()==[.5,0.]
    assert out.pure_unit.tolist()==[1.,-1.] and out.pnl_w.tolist()==[.76,-1.]
    assert out.match_id.dtype==np.dtype("int64") and out.clock.eq(run.T20).all()
    c.loc[c.index[0],"hk_odds"]+=.01
    with pytest.raises(ValueError,match="hk_odds mismatch"):
        run.d_pred(v,run.SMOKE,Path("fake"))
    c.loc[c.index[0],"hk_odds"]=.9
    c.loc[c.index[0],"decision_at"]+=pd.Timedelta(seconds=1)
    with pytest.raises(ValueError,match="decision time mismatch"):
        run.d_pred(v,run.SMOKE,Path("fake"))
    c.loc[c.index[0],"decision_at"]-=pd.Timedelta(seconds=1)
    c.loc[c.index[0],run.PROBS]=[.25,.25,0,0,.5]
    with pytest.raises(ValueError,match="illegal five-state"):
        run.d_pred(v,run.SMOKE,Path("fake"))


def test_shared_j_model_and_c1_scope_with_dry_spies(monkeypatch):
    # Spy on graph topology and input boundaries, not model performance.
    base=pd.DataFrame([record(i) for i in range(1,5)])
    for k in run.F:
        if k not in base: base[k]=np.arange(4,dtype=float)/4
    base["rel_round"]=range(1,5)
    va=base.iloc[0:2].copy(); vb=base.iloc[0:1].copy()
    hi=pd.Index([0,1]); ti=pd.Index([2,3])
    c1=[]; calls=[]
    class Center:
        def fit(self,rows): c1.append(tuple(rows.match_id)); return self
        def transform(self,rows): return rows
    class Family:
        def fit(self, x,y,weights, *, seed,row_meta,view):
            key=len(calls); calls.append([seed,len(x),[]])
            def predict(xx, *,row_meta):
                calls[key][2].append(len(xx))
                return np.zeros((len(xx),1))
            return predict
    def recipe(*a,**kw):
        return SimpleNamespace(_families={"f":Family()},_views={"v":"v"}), SimpleNamespace(components=[("v","f")])
    def fit_scale(raw,fused,*,row_meta):
        def bundle(raw,row_meta):
            s=next(iter(raw.values()))[:,0]
            return {"score_policy":s,"score_raw_odd":s}
        return SimpleNamespace(bundle=bundle)
    monkeypatch.setattr(run,"CanonicalPrefixCenterer",Center)
    monkeypatch.setattr(run.vr,"make_v34_recipe",recipe)
    monkeypatch.setattr(run.vr,"make_v34_score_stages",lambda *a,**kw:SimpleNamespace(fit_scale=fit_scale,fuse=lambda r:None))
    monkeypatch.setattr(run.vr,"b0_zero_aa",lambda *a,**kw:{"L1":{"max_abs_diff":0.}})
    monkeypatch.setattr(run,"import_module",lambda p:SimpleNamespace(_seed_for_task=lambda w,s:s,
                      apply_antisym_skew_jitter=lambda tr,**kw:tr))
    src=(base,va,hi,ti,pd.Timestamp("2024-10-31 00:00Z"))
    dummy={"valid_raw":None,"cal_tail_raw":None}
    out=run.train(run.SMOKE,"J",src,{"L-JJ":(run.J1,va),"L-JT":(run.T20,vb)},dummy,dict(physical_group_fits=0))
    assert [len(g) for g in out]==[2,1]
    assert c1==[(1,2,3,4)]*2
    assert calls==[[42,2,[2]],[42,4,[2,1]],[2024,2,[2]],[2024,4,[2,1]]]
    assert out[0][run.PROBS].isna().all().all()
    c1.clear(); calls.clear()
    run.train(run.SMOKE,"TT-S",src,{"L-TT-S":(run.T20,vb)},dummy,dict(physical_group_fits=0))
    assert c1==[(1,2)]*2 and len(calls)==4


def normalized_arm(arm,clock,datetime_ko=False):
    f=pd.DataFrame([record(1,"home",1.),record(2,"away",-1.,.9)])
    if datetime_ko:
        f["kickoff_utc"]=pd.to_datetime(f.kickoff_utc,utc=True)
    if clock==run.J1:
        f["_when"]=pd.to_datetime(f.kickoff_utc,utc=True)
    p=np.array([[.2,0,0,0,.8],[.8,0,0,0,.2]]) if arm=="D-Live" else None
    return run.make_rows(run.SMOKE,arm,clock,f,[.6,-.6],[.6,-.6],p)


def test_actual_mixed_timestamp_schema_roundtrip(tmp_path):
    a=normalized_arm("L-JJ",run.J1)
    b=normalized_arm("L-JT",run.T20,datetime_ko=True)
    d=normalized_arm("D-Live",run.T20,datetime_ko=True)
    expected=pd.concat([a,b,d],ignore_index=True)
    assert str(expected.kickoff_utc.dtype)=="datetime64[ns, UTC]"
    assert str(expected.decision_at.dtype)=="datetime64[ns, UTC]"
    assert expected.match_id.dtype==np.dtype("int64")
    path=tmp_path/"predictions.parquet"
    digest=run.write_parquet_roundtrip(path,expected)
    assert digest==run.sha_file(path)
    pd.testing.assert_frame_equal(pd.read_parquet(path),expected,check_exact=True)
    assert expected.loc[~expected.arm.eq("D-Live"),run.PROBS].isna().all().all()


def test_arm_commit_and_fail_closed_resume(tmp_path):
    d=normalized_arm("D-Live",run.T20,datetime_ko=True)
    ident={"source":"test","window_id":run.SMOKE}
    assert run.load_arm(tmp_path,"D",d,ident) is None
    pd.testing.assert_frame_equal(run.store_arm(tmp_path,"D",d,d,ident,{})[0],d)
    pd.testing.assert_frame_equal(run.load_arm(tmp_path,"D",d,ident)[0],d)
    with pytest.raises(ValueError,match="identity mismatch"):
        run.load_arm(tmp_path,"D",d,{"source":"other"})
    path,_,_=run.arm_paths(tmp_path,"D")
    with path.open("ab") as f: f.write(b"corruption")
    with pytest.raises(ValueError,match="SHA/source identity mismatch"):
        run.load_arm(tmp_path,"D",d,ident)


def test_started_arm_counts_and_joint_j1_receipt(tmp_path):
    a=normalized_arm("L-JJ",run.J1)
    b=normalized_arm("L-JT",run.T20,datetime_ko=True)
    j=pd.concat([a,b],ignore_index=True)
    ident={"source":"test"}
    _,_,marker=run.arm_paths(tmp_path,"J")
    run.json_write(marker,dict(identity=ident,budget_cost=1,label="J"))
    # Crash before receipt must not permit refit. A joint payload requires both clocks.
    with pytest.raises(ValueError,match="partial/unverified arm"):
        run.load_arm(tmp_path,"J",j,ident)
    layers={f"L{i}":{"max_abs_diff":0.,"basis":"independent_raw"} for i in range(1,7)}
    with pytest.raises(AssertionError):
        run.store_arm(tmp_path,"J",a,j,ident,dict(J1_layers=layers,physical_group_fits=1152))
    joined,doc=run.store_arm(tmp_path,"J",j,j,ident,dict(J1_layers=layers,physical_group_fits=1152))
    assert doc["physical_group_fits"]==1152 and doc["rows_by_arm"]=={"L-JJ":2,"L-JT":2}
    pd.testing.assert_frame_equal(joined,j)
    # A second unfinished logical arm cannot consume a new slot on resume.
    p,_,_=run.arm_paths(tmp_path,"TT-H")
    p.with_suffix(".tmp").write_bytes(b"partial")
    with pytest.raises(ValueError,match="partial/unverified arm"):
        run.load_arm(tmp_path,"TT-H",a,ident)


def test_window_lock_excludes_reentrance_and_releases(tmp_path):
    path=tmp_path/"lock"
    with run.window_lock(path):
        with pytest.raises(OSError):
            with run.window_lock(path):
                pass
    with run.window_lock(path):
        assert path.exists()


def test_main_verified_restart_never_refits_completed_windows(tmp_path,monkeypatch):
    """Controller-free contract test: substitute spy predictors, not real fits."""
    root=tmp_path/"source"
    for filename in ("model/artifacts/datasets/big5_v32_dataset.parquet",
                     "artifacts/m3_t2_poc/live_t20_strict_rebuilt_4season.parquet",*run.D_FILES):
        path=root/filename
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(b"synthetic")
    out=tmp_path/"out"
    monkeypatch.setattr(run,"OUT",out)
    monkeypatch.setattr(run,"assert_window",lambda *a:None)
    monkeypatch.setattr(run,"plan_a_legacy_gate",lambda:"legacy-3-verified")
    meta={k:"test" for k in ("generation_id","data_snapshot_sha","protocol_sha","valid_raw_sha256","cal_tail_raw_sha256")}
    monkeypatch.setattr(run,"RawOOFStore",lambda _:SimpleNamespace(load_window_raw=lambda *a:{"metadata":meta}))
    a=pd.DataFrame([record(1,"home"),record(2,"away",-1.)])
    b=a.copy()
    b["kickoff_utc"]=pd.to_datetime(b.kickoff_utc,utc=True)
    a["_when"]=pd.to_datetime(a.kickoff_utc,utc=True)
    cut=pd.Timestamp("2024-11-01T00:00:00Z")
    src=lambda f:(f.copy(),f.copy(),pd.Index([0]),pd.Index([1]),cut)
    monkeypatch.setattr(run,"load_source",lambda p,clock,*a_:src(a if clock==run.J1 else b))
    d=run.make_rows(run.SMOKE,"D-Live",run.T20,b,[.6,-.6],[.6,-.6],np.array([[.2,0,0,0,.8],[.8,0,0,0,.2]]))
    monkeypatch.setattr(run,"d_pred",lambda *a:d)
    calls=[]
    def fake_train(w,group,src,targets,j,progress):
        calls.append(group)
        progress["physical_group_fits"]+=1152
        if group=="J":
            progress["J1_layers"]={f"L{i}":{"max_abs_diff":0.,"basis":"independent_raw"} for i in range(1,7)}
        return [run.make_rows(w,arm,clock,data,[2.,-2.],[2.,-2.]) for arm,(clock,data) in targets.items()]
    monkeypatch.setattr(run,"train",fake_train)
    run.main(run.SMOKE,root)
    assert calls==list(run.TRAIN_GROUPS)
    run.main(run.SMOKE,root)
    assert calls==list(run.TRAIN_GROUPS)
    wd=out/run.SMOKE
    doc=__import__("json").loads((wd/"train_receipt.json").read_text(encoding="utf-8-sig"))
    assert doc["status"]=="PASS" and doc["logical_train_windows_started"]==3
    assert doc["reused_groups"]==["D","J","TT-H","TT-S"]
    assert doc["physical_group_fits"]==3456
    assert run.sha_file(wd/"predictions.parquet")==doc["prediction_sha256"]
    # If verified payload bytes change, even a zero-fit repeat must refuse rather than refit.
    with (wd/"TT-S.parquet").open("ab") as f: f.write(b"corrupt")
    with pytest.raises(ValueError,match="SHA/source identity mismatch"):
        run.main(run.SMOKE,root)
    assert calls==list(run.TRAIN_GROUPS)
