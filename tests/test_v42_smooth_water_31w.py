"""Zero-fit checks for the 31w ARM2-only runner and exact policy rails."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from scripts import v42_smooth_water_31w as m, v42_smooth_water_31w_jobs as j, v42_smooth_water_31w_score as sc
from scripts import v4_sameenv_anchor as a, v4_clean_rebuild_6w as r


def test_single_arm_dual48_theory_seed_grid():
    m.register()
    assert r.plan(m.ARM)==((("goal","corner"),48),(("card",),48))
    assert r.prior_recipe(m.ARM)==dict.fromkeys(a.FAM,r.THEORY)
    assert len(r.columns(m.ARM,r.LIVE))==38 and "mkt_water_skew" not in r.columns(m.ARM,r.LIVE)
    assert len(m.SEEDS)==5
    plan={str(k):dict(train_rows=[200000,30000+k]) for k in range(28)}
    plan["freeze"]=dict(train_rows=[180000,46000]);j.plan_check(plan)
    assert sum(len(j.expected(w))*20 for w in plan)==580
    assert all(len(j.expected(w))==1 for w in plan)


def test_s7_composite_qualification_and_base_capacity(monkeypatch):
    seen=[]
    def fake(q,ev_floor,water_min):
        seen.append((q.copy(),ev_floor,water_min));return len(seen)
    monkeypatch.setattr(sc,"_LiveReplay",fake)
    q=pd.DataFrame(dict(ev_unit=[.2,.2,.09,.2],E_U=[.05,-.01,.2,.4],E_NB=[.6,.7,.8,.5],
                        true_observed=[True,True,True,False]))
    f=q.copy();f["hk_odds"]=.8
    gate,cap,rank,floor=sc.ctx(q,f,"all","S7a")
    assert cap==1 and gate==2 and rank is None and floor==0.
    assert list(seen[0][0].index)==[0,1,2,3]
    assert list(seen[1][0].index)==[0,3]
    np.testing.assert_allclose(seen[1][0].ev_unit,[.625,.7])
    seen.clear();sc.ctx(q,f,"all","S5")
    assert list(seen[1][0].index)==[0,1,2,3]
    assert seen[1][1]==.1


def test_frozen_q_uses_mature_dev_only():
    cut=pd.Timestamp("2026-07-01",tz="UTC")
    x=np.array([.2,.9,.7,.6]);t=np.array([(cut-pd.Timedelta(days=10)).value,(cut-pd.Timedelta(days=10)).value,
                    (cut+pd.Timedelta(days=1)).value,(cut-pd.Timedelta(days=90)).value])
    ready=t.copy();ready[1]=cut.value
    stub=type("Ctx",(),{"waves":(None,None,None,None,None,x,t,ready,None)})()
    assert sc.frozen_q(stub,.1)==.2


def test_verify_nested_per_seed_manifest(tmp_path):
    for n in m.files([42]):
        p=tmp_path/n;p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(b"t")
    rec=dict(seeds=[42],files={n:a.sha(tmp_path/n) for n in m.files([42])})
    (tmp_path/"smooth31.receipt.json").write_text(json.dumps(rec))
    assert m.verify(tmp_path,{"seeds":[42]})==rec
    (tmp_path/"goal-corner"/"xgboost"/"seed_42.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError,match="payload"):m.verify(tmp_path,{"seeds":[42]})


def test_remote_template_exact_580_runner():
    z=j.runner(dict(RUN_ID="r",SHARD="kg1-card",BUNDLE_NAME="smoothcode.zbin",BUNDLE_FILES={},RAW={},SLIM={}))
    assert "root.mkdir(parents=True,exist_ok=True)" in z and "scripts.v42_smooth_water_31w_jobs" in z
    assert "corner_close_dev.parquet" in z and "smoothplan.zbin" in z

