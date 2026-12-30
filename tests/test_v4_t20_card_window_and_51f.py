import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scripts import v4_t20_card_window_and_51f as r

def test_round_filter_is_single_gate():
    f=pd.DataFrame(dict(match_id=np.array([3000000001]*2+[3000000002]*2+[3000000003],dtype=np.int64),
                        team_played_min=[3,3,4,4,4],kind=["total","total","total","total","hcap"],line=[2,2,2,2,0]))
    z=r.eligible(f)
    assert z.match_id.tolist()==[3000000002]*2+[3000000003] and z.match_id.dtype==np.int64

def test_formation_needs_varying_confirmed_values_in_both():
    f=pd.DataFrame(dict(match_id=np.array([3000000001,3000000002],dtype=np.int64),has_live_xi_mask=[1,1],
                        **{c:[0.,1.] for c in r.DROP}))
    assert r.formation(f,f)["meaningful"]
    assert not r.formation(f,f.assign(has_live_xi_mask=0))["meaningful"]
    assert not r.formation(f,f.assign(**{c:np.nan for c in r.DROP}))["meaningful"]
    assert not r.formation(f,f.assign(**{c:0. for c in r.DROP}))["meaningful"]

def test_windows_only_mature_and_zero_opportunity():
    cut=pd.Timestamp("2026-03-01",tz="UTC")
    n=10002
    f=pd.DataFrame(dict(match_id=np.arange(3_000_000_000,3_000_000_000+n+3,dtype=np.int64),
                        _ready=[cut-pd.Timedelta(days=1)]*n+[cut-pd.DateOffset(months=36,days=1),cut,cut+pd.Timedelta(days=4)],
                        _decision=[cut-pd.Timedelta(days=2)]*n+[cut-pd.DateOffset(months=36,days=2),cut-pd.Timedelta(days=1),cut+pd.Timedelta(days=3)],
                        kickoff_utc=[cut-pd.Timedelta(days=2,minutes=-20)]*n+[cut-pd.DateOffset(months=36,days=2),cut-pd.Timedelta(days=1),cut+pd.Timedelta(days=3)],
                        y_unb=[0,1]*(n//2)+[1,1,1],season=["2025-26"]*n+["2022-23","2025-26","2025-26"]))
    a,b,v,d=r.split(f,"2025-26_2026-03")
    assert (len(a),len(b),len(v))==(n,n+1,1) and d==cut and b._ready.lt(cut).all()
    a,b,v,d=r.split(f,"2025-26_2025-08")
    assert len(v)==0  # 不拟合不存在的验证样本

def test_native_pending_cannot_fall_back(tmp_path,monkeypatch):
    monkeypatch.setattr(r,"SOURCE",tmp_path/"native")
    monkeypatch.setattr(r,"LEGACY",tmp_path/"legacy")
    (r.LEGACY/"dev").mkdir(parents=True)
    (r.LEGACY/"dev"/"receipt.json").write_text("{}")
    with pytest.raises(ValueError,match="WAIT_SOURCE"):
        r.source("dev")

def test_windows_resume_refuses_changed_bytes(tmp_path,monkeypatch):
    monkeypatch.setattr(r,"DEST",tmp_path)
    p=tmp_path/"formal"/"w";p.mkdir(parents=True)
    out=p/"predictions.parquet";out.write_bytes(b"sealed")
    ident={"a":1}
    rec=dict(identity=ident,window="w",smoke=False,final=False,narrow=False,illegal_mass=0,
             physical_fits=14,identical_card_history=True,max_ready="2026-02-28T12:00:00Z",cutoff="2026-03-01T00:00:00Z",
             files={out.name:r.sha(out)})
    r.write(p/"receipt.json",rec)
    assert r.verified("w",ident,False)==rec
    out.write_bytes(b"altered")
    with pytest.raises(ValueError,match="resume"):
        r.verified("w",ident,False)
    out.write_bytes(b"sealed");(p/"extra").write_bytes(b"bad")
    with pytest.raises(ValueError,match="resume"):
        r.verified("w",ident,False)

def test_real_zero_not_missing():
    f=pd.DataFrame(dict(match_id=np.array([3_000_000_001,3_000_000_002],dtype=np.int64),has_live_xi_mask=[1,0],
                        **{c:[0.,0.] for c in r.DROP}))
    z=r.formation(f,f)["train"]
    assert z["xi_model_fixtures"]==1 and z["finite"]=={v:1 for v in r.DROP}


def test_reference_retains_pinned_same_six_windows():
    a,b=r.reference()
    assert a["注数"]==254 and a["纯 unit"]==50.5
    assert b["方案"].startswith("现役 V3.4")

def test_historical_actual_lineups_not_time_capture():
    q=pd.DataFrame(dict(match_id=np.array([3000000001,3000000002],dtype=np.int64),
                        has_live_xi_mask=[1,1],confirmed_xi_at_cutoff=[False,False],
                        **{c:[0.,1.] for c in r.DROP}))
    z=r.formation(q,q)
    assert z["meaningful"] and z["train"]["xi_model_fixtures"]==2 and z["train"]["xi_independent_at_t20"]==0
