"""Synthetic Early43F contract checks. No data load or fitting."""
import json
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from scripts import v4_early_dual_devonly as d


def fixture(kick,mid=3_000_000_001,season="2023-24"):
    k=pd.Timestamp(kick,tz="UTC")
    at=(k-pd.Timedelta(hours=4)).floor("D")+pd.Timedelta(hours=11)
    return dict(match_id=np.int64(mid),season=season,kind="total",line=2.25,kickoff_utc=k,
                cutoff_1900_utc=at,decision_as_of_utc=at,six_feature_cutoff_utc=at,
                quote_time=at-pd.Timedelta(seconds=1),label_available_at=k+pd.Timedelta(minutes=150))


def test_early_cutoff_and_id():
    f=pd.DataFrame([fixture("2023-09-09 11:00"),fixture("2023-09-09 11:01",3_000_000_002)])
    valid,n,fixtures=d.strict_early(f)
    assert (n,fixtures)==(1,1)
    assert valid.match_id.dtype==np.dtype("int64") and int(valid.match_id.iloc[0])==3_000_000_002
    with pytest.raises(ValueError,match="int64"):
        d.strict_early(f.assign(match_id=f.match_id.astype(np.float64)))
    with pytest.raises(ValueError,match="non-Dev"):
        d.strict_early(f.assign(season="2026-27"))
    with pytest.raises(ValueError,match="time"):
        d.strict_early(f.assign(quote_time=f.cutoff_1900_utc+pd.Timedelta(seconds=1)))
    with pytest.raises(ValueError,match="negative total"):
        d.strict_early(f.assign(line=-.5))


def test_fold_strict_maturity_and_fixture_disjoint():
    def frame(rec):
        return pd.DataFrame([rec]).assign(_decision=rec["cutoff_1900_utc"],_ready=rec["label_available_at"])
    tr=frame(fixture("2023-09-20 20:00"))
    va=frame(fixture("2023-10-01 17:00",3_000_000_002))
    cutoff=d.validate_fold("2023-24_2023-10",tr,va)
    assert cutoff==pd.Timestamp("2023-10-01T00:00:00Z")
    with pytest.raises(ValueError,match="fold maturity"):
        d.validate_fold("2023-24_2023-10",tr.assign(_ready=cutoff),va)
    with pytest.raises(ValueError,match="fold maturity"):
        d.validate_fold("2023-24_2023-10",tr.assign(match_id=va.match_id.iloc[0]),va)
    assert len(d.WINDOWS)==31 and d.WINDOWS[0]=="2023-24_2023-08" and d.WINDOWS[-1]=="2025-26_2026-05"


def test_probabilities_fail_closed():
    p=np.array([[.4,0,0,0,.6]])
    mask=np.array([17],dtype=np.int64); unit=np.array([1.])
    d.validate_probs(p,mask,unit)
    with pytest.raises(ValueError,match="illegal"):
        d.validate_probs(np.array([[.4,.000001,0,0,.599999]]),mask,unit)
    with pytest.raises(ValueError,match="illegal"):
        d.validate_probs(p,mask,np.array([.5]))
    with pytest.raises(ValueError,match="illegal"):
        d.validate_probs(p*.9,mask,unit)


def test_thread_params_injected_without_training(monkeypatch):
    import lightgbm as lgb
    import xgboost as xgb
    lt,xt,dm=Mock(),Mock(),Mock()
    monkeypatch.setattr(lgb,"train",lt);monkeypatch.setattr(xgb,"train",xt);monkeypatch.setattr(xgb,"DMatrix",dm)
    with d.tree_threads(4):
        lgb.train({"num_threads":1,"seed":42},"not-a-dataset")
        xgb.train({"nthread":1,"seed":42},"not-a-dataset")
        xgb.DMatrix("not-a-dataset",nthread=1)
    assert lt.call_args.args[0]=={"num_threads":4,"seed":42}
    assert xt.call_args.args[0]=={"nthread":4,"seed":42}
    assert dm.call_args.kwargs["nthread"]==4
    assert lgb.train is lt and xgb.train is xt and xgb.DMatrix is dm


def test_resume_signed_partition(tmp_path):
    p=tmp_path/"predictions.parquet";p.write_bytes(b"fixture")
    expect={"window":d.WINDOWS[0],"rows":1,"identity":{"seeds":[42]}}
    receipt=dict(expect,illegal_mass=0,physical_fits=2,prediction_sha256=d.b4.base.file_sha(p))
    (tmp_path/"receipt.json").write_text(json.dumps(receipt),encoding="utf-8")
    assert d.verified(tmp_path,expect)==receipt
    p.write_bytes(b"broken")
    with pytest.raises(ValueError,match="partition"):
        d.verified(tmp_path,expect)


def test_atomic_window_resume(monkeypatch,tmp_path):
    va=pd.DataFrame([dict(dict.fromkeys(d.META,0),match_id=np.int64(3_000_000_002),
                          market_key="goal_line",side_tag="over",season="2023-24")])
    va["match_id"]=va.match_id.astype(np.int64)
    va["window_id"]=d.WINDOWS[0]
    va["kickoff_utc"]=pd.Timestamp("2023-08-10T16:00:00Z")
    va["decision_at"]=va["_decision"]=pd.Timestamp("2023-08-10T11:00:00Z")
    va["_ready"]=pd.Timestamp("2023-08-10T18:30:00Z")
    va["unit"]=1.
    tr=va.copy()
    tr["match_id"]=np.array([3_000_000_001],dtype=np.int64)
    tr["kickoff_utc"]=pd.Timestamp("2023-07-01T16:00:00Z")
    tr["decision_at"]=tr["_decision"]=pd.Timestamp("2023-07-01T11:00:00Z")
    tr["_ready"]=pd.Timestamp("2023-07-01T18:30:00Z")
    f=pd.concat([tr,va],ignore_index=True)
    monkeypatch.setattr(d,"DEST",tmp_path)
    monkeypatch.setattr(d,"load",lambda:(f,{d.WINDOWS[0]:([0],[1])},[],{}))
    monkeypatch.setattr(d,"identity",lambda cfg,cols,seeds:{"seeds":list(seeds)})
    p=np.array([[.4,0,0,0,.6]])
    fake=Mock(return_value=([p,p],np.array([17],dtype=np.int64),2))
    monkeypatch.setattr(d,"fit_members",fake)
    first=d.run_window(d.WINDOWS[0],True,1)
    folder=tmp_path/"smoke_seed42"/d.WINDOWS[0]
    saved=pd.read_parquet(folder/"predictions.parquet")
    assert saved.match_id.dtype==np.dtype("int64")
    assert saved[d.P5].to_numpy().tolist()==p.tolist()
    assert np.isclose(saved.ev_unit.iloc[0],.2)
    assert d.run_window(d.WINDOWS[0],True,1)==first
    assert fake.call_count==1
    assert not (tmp_path/d.WINDOWS[0]).exists()
