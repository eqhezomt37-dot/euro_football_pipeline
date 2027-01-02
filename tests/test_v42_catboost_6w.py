import json, zipfile
from pathlib import Path
import numpy as np
import pytest
from scripts import v42_catboost_6w as t,v42_catboost_6w_jobs as j,v42_catboost_6w_score as s

def test_zero_duplicate_plan(tmp_path):
    ws=[*t.r.SIX,"freeze"];doc={w:dict(overwrites=0,arm_rows={a:[210000+n,12000] for a in t.m.ARMS}) for n,w in enumerate(ws)}
    (tmp_path/"plan").mkdir();sm=j.make_watch(tmp_path,"offline",doc)
    jobs=t.read(tmp_path/"watch.json")["kaggle_jobs"];probe=t.read(tmp_path/"watch_probe.json")["kaggle_jobs"]
    assert len(jobs)==5 and list(probe)==["kg1-card"] and {x["acc"] for x in jobs.values()}=={"acc2"}
    assert sum(x["physical_fits"] for x in sm["shards"].values())==84 and "freeze" not in sm["shards"]["kg1-card"]["windows"]
    assert sorted(w for x in sm["shards"].values() for w in x["windows"])==sorted(ws)
def test_seed_then_family_average_same_legal_mass():
    vals={f:np.array([.6-n*.1,0,0,0,.4+n*.1])[None,None,:] for n,f in enumerate(t.FAMILIES)}
    for g,fs in t.ARMS.items():
        p=s.mix(vals,g);t.a.legal(p[0],[17]);np.testing.assert_allclose(p,np.stack([vals[f] for f in fs]).sum(axis=0)/len(fs))
    np.testing.assert_array_equal(s.mix(vals,"CAT_ONLY"),vals["catboost"])
def test_lossless_binning_guards():
    assert t.share_lgb(200000,{}) and not t.share_lgb(200001,{})
    assert t.share_lgb(5000,{"bin_construct_sample_cnt":300,"data_random_seed":42})
    assert not t.share_lgb(3001,{"subsample_for_bin":3000})
def test_grid_and_partial_receipt_fail_closed(tmp_path):
    assert len(t.expected_files([42,2024]))==1+6+12
    assert len(t.expected_files([42]))==1+3+6 and 'card/catboost/cat-42.cbm' in t.expected_files([42])
    (tmp_path/"cat.receipt.json").write_text(json.dumps(dict(window="freeze",files={},seeds=[42])),encoding="utf8")
    with pytest.raises(ValueError):t.verify(tmp_path,{"window":"freeze"})
    with pytest.raises(ValueError):t.load_plan(tmp_path/"cat.receipt.json")
def test_runner_and_no_cloud_without_gate():
    x=j.runner(dict(RUN_ID="offline",SHARD="kg1-card",BUNDLE_NAME="smoothcode.zbin",BUNDLE_FILES={},RAW={},SLIM={}))
    assert 'root.mkdir(parents=True,exist_ok=True)' in x and j.ENTRY in x and "missing.zbin" in x and "pip install" not in x
    assert {s.title(i) for i in s.rails.RAILS}=={"A_BASE","S4","S5","S7a","S7b"}
def test_registry_masks_and_no_undefined_stress_fit():
    assert list(t.SEEDS)==[42,2024] and len(t.SCEN)==7 and set(t.SCEN.values())=={0,.01,-.01,.02,-.02,.05,-.05}
    assert len(t.ARMS)==5
    with pytest.raises(ValueError):t.a.legal(np.array([[.5,.1,0,0,.4]]),np.array([17]))

