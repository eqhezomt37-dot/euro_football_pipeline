import json
from pathlib import Path
from types import SimpleNamespace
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


def test_narrow31_text_signatures_allow_only_line_endings(tmp_path):
    f=tmp_path/"fixture.py"
    f.write_bytes(b"first\nsecond\n")
    signed=r.sha(f)
    f.write_bytes(b"first\r\nsecond\r\n")
    assert r.text_signed(f,signed)
    f.write_bytes(b"first\r\nchanged\r\n")
    assert not r.text_signed(f,signed)


def test_narrow31_shard_skips_sealed_and_resumes(tmp_path,monkeypatch):
    formal=tmp_path/"formal"
    dest=tmp_path/r.NARROW31
    old,new,resume=r.SIX[0],"2023-24_2023-09","2023-24_2023-10"
    (dest/resume).mkdir(parents=True)
    args=SimpleNamespace(windows=f"{old},{new},{resume},freeze",narrow_smoke=False,
                         workers=1,threads=2,skip_report=True)
    visited=[]
    monkeypatch.setattr(r,"DEST",tmp_path)
    monkeypatch.setattr(r,"source_manifest",lambda *a,**kw:(None,None,{}))
    monkeypatch.setattr(r,"fit_identity",lambda *a:{})
    monkeypatch.setattr(r,"formal_plan",lambda *a:([old,new,resume],{},{}))
    monkeypatch.setattr(r,"narrow_context",lambda *a:({},{}))
    monkeypatch.setattr(r,"narrow_worker",lambda *a:None)
    monkeypatch.setattr(r,"verify_narrow",lambda path,*a:visited.append(("reuse",path.name)))

    def fit(output,source,win,*args):
        assert output==dest and source==formal
        visited.append(("fit",win))
        return {"seconds":1,"physical_fits":14}

    monkeypatch.setattr(r,"fit_narrow31",fit)
    r.run_narrow31(args,formal)
    assert visited==[("reuse",resume),("fit",new)]


def test_narrow31_writes_only_51f_and_verifies_resume(tmp_path,monkeypatch):
    win="2023-24_2023-09"
    formal,dest=tmp_path/"formal",tmp_path/r.NARROW31
    (formal/win).mkdir(parents=True)
    dest.mkdir()
    va=pd.DataFrame(dict(match_id=np.array([3_000_000_001,3_000_000_002],dtype=np.int64),
                         unit=[1.,1.],mcat=["goal","card"],legal_mask=[31,31]))
    tr=va.assign(_ready=pd.Timestamp("2023-08-30",tz="UTC"))
    cut=pd.Timestamp("2023-09-01",tz="UTC")
    context=dict(features=[k for k in r.features() if k not in r.DROP],seeds=list(r.SEEDS),smoke=False)
    base=dict(train_rows=2,valid_rows=2,rolling_card_rows=1,cutoff=cut.isoformat())
    signed=formal/win/"predictions.parquet"
    r.prediction_meta(va,win).to_parquet(signed,index=False)
    original=signed.read_bytes()
    calls=[]
    monkeypatch.setattr(r,"XGB_DEVICE","cpu")
    monkeypatch.setattr(r,"STATE",(None,va.iloc[[1]],None,None,1,None))
    monkeypatch.setattr(r,"split",lambda *a:(tr,tr,va,cut))

    def dual(tr,va,cols,cfg,seeds,threads,**kw):
        assert len(cols)==51 and not set(cols)&set(r.DROP) and seeds==r.SEEDS
        calls.append("dual")
        return np.tile([.1,.1,.1,.1,.6],(len(va),1)),10

    def card(tr,va,cols,cfg):
        assert len(tr)==len(va)==1 and len(cols)==51
        calls.append("card")
        return np.array([[.1,.1,.1,.2,.5]]),[]

    monkeypatch.setattr(r,"dual_fit",dual)
    monkeypatch.setattr(r,"card_fit",card)
    rec=r.fit_narrow31(dest,formal,win,base,context)
    assert rec["physical_fits"]==14 and calls==["dual","card"]
    actual=pd.read_parquet(dest/win/"predictions.parquet")
    assert actual.columns[-5:].tolist()==r.NARROW_PROBS
    assert actual.match_id.tolist()==va.match_id.tolist() and actual.match_id.dtype==np.int64
    assert actual[r.NARROW_PROBS[-1]].tolist()==[.6,.5]
    assert r.fit_narrow31(dest,formal,win,base,context)==rec and calls==["dual","card"]
    assert signed.read_bytes()==original
    with pytest.raises(AssertionError,match="narrow31 signed rows"):
        r.align_narrow(actual,actual.iloc[::-1])
    # 非核心展示列 quote_timing 差异放行，核心字段差异仍严格拦截。
    r.align_narrow(actual.assign(quote_timing="T-20"),actual.assign(quote_timing="provider_last_tick_reconstruction"))
    with pytest.raises(AssertionError,match="narrow31 signed rows"):
        r.align_narrow(actual,actual.assign(unit=actual.unit+1.0))
    # 兼容已封存旧 runner SHA，但拒绝未知 runner SHA。
    rec_path=dest/win/"receipt.json"
    rec_obj=json.loads(rec_path.read_bytes())
    compat_sha=next(iter(r.COMPAT_NARROW_RUNNERS))
    rec_obj["context"]=dict(rec_obj["context"],runner=compat_sha)
    r.write(rec_path,rec_obj)
    assert r.verify_narrow(dest/win,dict(context,runner="new_runner_sha"),base)==rec_obj
    rec_obj["context"]=dict(rec_obj["context"],runner="unknown_runner_sha")
    r.write(rec_path,rec_obj)
    with pytest.raises(ValueError,match="resume"):
        r.verify_narrow(dest/win,dict(context,runner="new_runner_sha"),base)
    rec_obj["context"]=context
    r.write(rec_path,rec_obj)
    (dest/win/"predictions.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError,match="resume"):
        r.fit_narrow31(dest,formal,win,base,context)


def test_narrow31_report_uses_full_51f_for_selection(tmp_path,monkeypatch):
    formal=tmp_path/"formal"
    dest=tmp_path/r.NARROW31
    common,extra="2023-24_2023-11","2023-24_2023-09"
    monkeypatch.setattr(r,"DEST",tmp_path)
    monkeypatch.setattr(r,"SIX",(common,))
    monkeypatch.setattr(r.d,"WINDOWS",(common,extra))
    meta=pd.DataFrame({k:[0] for k in r.d.s.KEY}).assign(
        match_id=np.array([3_000_000_001],dtype=np.int64),season="2023-24",unit=1.,hk_odds=.9,
        pnl_w=.9,pure_unit=1.,hit=True,unbeaten=True,mcat="goal",sales_day="2023-11-01",
        kickoff_utc=pd.Timestamp("2023-11-01T01:00Z"),decision_at=pd.Timestamp("2023-11-01",tz="UTC"))
    base_cols=["base_"+k for k in r._FIVE_P]
    for w in (common,extra,"freeze"):
        (formal/w).mkdir(parents=True)
        r.write(formal/w/"receipt.json",{})
    for w,last in ((common,.6),(extra,.7)):
        meta_w=meta.assign(window_id=w)
        part=meta_w.copy()
        part[base_cols]=[[.1,.1,.1,.1,.6]]
        meta_w[r.NARROW_PROBS]=[[1-last,0.,0.,0.,last]]
        if w==common:
            part[r.NARROW_PROBS]=meta_w[r.NARROW_PROBS]
        else:
            (dest/w).mkdir(parents=True)
            meta_w.to_parquet(dest/w/"predictions.parquet",index=False)
            r.write(dest/w/"receipt.json",{})
        part.to_parquet(formal/w/"predictions.parquet",index=False)
    z=part.assign(season=r.STRESS,window_id="pressure")
    z[r.NARROW_PROBS]=[[.2,0.,0.,0.,.8]]
    monkeypatch.setattr(r,"pressure",lambda *a,**kw:(z,{}))
    monkeypatch.setattr(r.guard.s,"prepare",lambda q:q)
    monkeypatch.setattr(r.guard,"verify_scope",lambda q:q.season.notna())
    monkeypatch.setattr(r.guard.deep,"_input_fields",lambda q:[])
    monkeypatch.setattr(r,"mirror_five_state",lambda q:q)
    monkeypatch.setattr(r.guard.p,"source_denoms",lambda q:{s:{"weeks":1} for s in ("all","observed_only")})
    monkeypatch.setattr(r,"reference",lambda **kw:[{r.guard.s.NEW[0]:"独立参照"},{r.ev.OBS[0]:"独立参照"}])
    seen=[]

    def select(q,water):
        assert water==.70
        seen.append(q[r._FIVE_P[-1]].tolist())
        return q.rowid.to_numpy(np.int64),None

    monkeypatch.setattr(r.guard,"select_rows",select)
    recs={w:{"valid_rows":1} for w in (common,extra,"freeze")}
    r.report({},True,recs,{},formal=formal,supplements={extra:{"physical_fits":14}})
    evaluation=dest/"evaluation"
    all15=pd.read_csv(evaluation/"all15.csv")
    assert all15.columns.tolist()==list(r.guard.s.NEW)
    assert all15.iloc[:,0].tolist()==[
        "54F · 牌36个月 · 共同6窗","54F · 牌36个月 · 31窗",
        "51F · 牌36个月 · 共同6窗","51F · 牌36个月 · 31窗","独立参照"]
    assert pd.read_csv(evaluation/"observed6.csv").shape==(5,6)
    assert pd.read_csv(evaluation/"pressure_both.csv").shape[0]==4
    assert set(pd.read_parquet(evaluation/"selected.parquet").arm)=={"base","narrow"}
    assert json.loads((evaluation/"receipt.json").read_bytes())["actual_fits"]==14
    assert seen==[[.6,.6,.6]]*2+[[.6,.7,.8]]*2
