"""Zero training, no cloud; negative controls use deliberately stale and missing evidence."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from scripts import v42_final_seal as s, v42_final_seal_jobs as j, v42_final_seal_score as sc, v42_final_seal_maturity as m

def blank():
    doc={"dev_fits":840,"stress_fits":0,"dev":{}}
    for i in range(31):
        doc["dev"][str(i)]=dict(train_rows=[(i+100)*10,5*i+20],planned_fits=30 if i<28 else 0)
    return doc
def test_28_active_5_shards_no_multiplying_families():
    doc=blank();bs=j.shards(doc)
    assert len(bs)==5 and sum(len(q)*30 for q,cost in bs)==840 and max(len(q) for q,cost in bs)<=6
    doc["dev"]["1"]["planned_fits"]=0
    with pytest.raises(ValueError):j.shards(doc)
def test_seed_and_38f_order():
    assert len(set(s.COLS))==len(s.COLS)==38 and "mkt_water_skew" not in s.COLS and s.SEEDS==[42,2024,7,100,2025]
    s.base.smooth.register();assert s.r.columns(s.base.smooth.ARM,s.r.LIVE)==s.COLS
    assert list(sc.MIX)==["dual","triple"] and set(sc.MIX["dual"])==set(sc.MIX["triple"])-{"catboost"}
def test_wont_run_stress_without_verified_signature(tmp_path):
    with pytest.raises(ValueError):s.run("2026-27_2026-09",blank(),tmp_path)
def test_reject_actual_mismatched_platform(monkeypatch):
    monkeypatch.setattr(s.platform,"system",lambda:"not-linux")
    assert s.environment(False)["system"]=="not-linux"
    with pytest.raises(ValueError):s.environment(True)
def test_runner_reads_dev_only_no_pip_no_bare_root():
    x=j.runner(dict(RUN_ID="dummy",SHARD="kg1-card",BUNDLE_NAME="v42sealcode.zbin",BUNDLE_FILES={},RAW={},SLIM={}))
    assert 'for role in ("dev",):' in x and 'v4_true_t20_native_strict7_v7/dev/' in x
    assert 'root.mkdir(parents=True,exist_ok=True)' in x and "pip install" not in x
def test_locked_execution_does_not_replace_or_use_wrong_price():
    q=pd.DataFrame(dict(match_id=np.array([111,222,333],dtype="int64"),unit=[1.,-.5,1.]))
    picked,reject=sc.locked(q,[.69,.71,.8]);assert reject==1 and list(picked.match_id)==[222,333] and list(picked.pnl_w)==[-.5,.8]
def test_strict_top_k_after_dedup():
    q=pd.DataFrame(dict(match_id=[1,1,2,3,4,5,6,7,8,9,10],opportunity_key=list("abcdefghijk"),season="2025-26",
        true_observed=True,pnb=.6,ev_unit=.4,E_U=.1,E_NB=.55,unit=1.,pnl_w=.8))
    rows=list(sc.strict_top(q,"observed_only"));assert {x["k"] for x in rows}=={1,3,10} and all(x["n"]==x["k"] for x in rows)
def fixture():
    k=dict(match_id=5,market_key="m",side="home");past=pd.DataFrame([dict(**k,kickoff_utc="2026-09-29T12:00Z")])
    d=dict(**k,kickoff_utc="2026-09-29T12:00Z",actual_end_at="2026-09-29T13:50Z",first_available_at="2026-09-29T14:40Z",maturity_source_id="receipt1")
    x=pd.DataFrame([dict(**d,revision_available_at="2026-09-29T14:40Z",unit=.5,label_version=1),dict(**d,revision_available_at="2026-10-04T01:00Z",unit=1.,label_version=2)])
    p=pd.DataFrame([dict(**k,predicted_at="2026-09-29T11:40Z",model_cutoff="2026-09-01T00:00Z",prediction_archived_at="2026-09-29T11:41Z",prediction_run_sha="a"*64,window_id="2026-27_2026-09")])
    return past,x,p
def test_revisions_and_floor_in_asof():
    a,b,p=fixture();z,oo=m.monthly_evidence(a,b,p,s.cut("2026-10"),role="isolated_stress_month")
    assert z.unit.tolist()==oo.unit.tolist()==[.5]
    assert z.mature_at.iloc[0]==pd.Timestamp('2026-09-29T14:40Z')
@pytest.mark.parametrize("col",["actual_end_at","first_available_at","revision_available_at","maturity_source_id","label_version"])
def test_cannot_substitute_floor_or_final_settlement(col):
    a,b,p=fixture()
    with pytest.raises(ValueError):m.monthly_evidence(a,b.drop(columns=col),p,s.cut("2026-10"),role="isolated_stress_month")
def test_no_late_archive_or_current_month_calibration():
    a,b,p=fixture();p["prediction_archived_at"]="2026-10-02T00:00Z"
    _,oo=m.monthly_evidence(a,b,p,s.cut("2026-10"),role="isolated_stress_month");assert oo.empty
    p["prediction_archived_at"]="2026-09-30T00:00Z";p["window_id"]="2026-27_2026-10"
    _,oo=m.monthly_evidence(a,b,p,s.cut("2026-10"),role="isolated_stress_month");assert oo.empty
def test_dev_refuses_stress_and_holes():
    a,b,p=fixture()
    with pytest.raises(ValueError):m.monthly_evidence(a,b,p,s.cut("2026-10"),role="dev")
    a.loc[0,"match_id"]=6
    with pytest.raises(ValueError):m.monthly_evidence(a,b,p,s.cut("2026-10"),role="isolated_stress_month")
def test_unbound_reference_fail_closed(tmp_path):
    assert "HOLD" in sc.read_references(None)["live_j1"]["state"]
    (tmp_path/"reference.json").write_text(json.dumps(dict(fake=dict(state="any",files={}))))
    with pytest.raises(ValueError):sc.read_references(tmp_path)
