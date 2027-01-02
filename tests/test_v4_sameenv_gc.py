"""GC-only training support, immutability, effective device and signed resume (zero physical fits)."""
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from scripts import v4_sameenv_gc as g


def toy():
    # Common corner opportunity deliberately changes line AND realized unit; relabeling is part of price replacement.
    rows=[(1,"corner_a","home","corner",1.,1.),(1,"corner_a","away","corner",1.,-1.),
          (2,"corner_a","home","corner",1.,0.),(2,"corner_a","away","corner",1.,0.),
          (4,"goals","home","goal",0.,1.)]
    close=[(1,"corner_a","away","corner",2.,0.),(1,"corner_a","home","corner",2.,0.),
           (1,"corner_b","away","corner",3.,-1.),(1,"corner_b","home","corner",3.,1.),
           (3,"corner_a","home","corner",2.,1.),(3,"corner_a","away","corner",2.,-1.)]
    cols=["match_id","market_key","side","mcat","line","unit"]
    def make(x):
        f=pd.DataFrame(x,columns=cols);f["match_id"]=f.match_id.astype("int64");return f
    return make(rows), make(close), ("corner_a","corner_b")


def test_support_contrasts_cancel_noncorner_and_use_train_opportunity():
    a,b,scope=toy(); arms={k:g.arm_rows(a,b,scope,k) for k in g.ARMS}
    t,mt=arms[g.MT]; c,mc=arms[g.MC]
    assert mt["training_key_sha"]==mc["training_key_sha"] and len(t)==len(c)==3
    assert t[g.CK].equals(c[g.CK])
    assert not t.line.equals(c.line) and not t.unit.equals(c.unit)
    assert len(arms[g.BASE][0])==5 and len(arms[g.ALL][0])==7
    assert len(arms[g.FC][0])==5
    assert mt["t20_only_keys"]==2 and mt["close_only_keys"]==4
    assert mt["common_fixtures"]==1 and mt["close_only_fixtures"]==mt["t20_only_fixtures"]==1
    assert mt["extra_keys_on_shared_fixtures"]==mt["corner_keys_on_new_fixtures"]==2
    for z,audit in arms.values():
        assert z[z.mcat=="goal"].to_dict("records")==a[a.mcat=="goal"].to_dict("records")


def test_card_and_duplicate_opportunities_refused():
    a,b,scope=toy()
    with pytest.raises(ValueError,match="unexpected"):
        g.arm_rows(a.assign(mcat="card"),b,scope,g.BASE)
    with pytest.raises((ValueError,RuntimeError,AssertionError)):
        g.arm_rows(a,pd.concat([b,b.iloc[:1]]),scope,g.ALL)


def test_same_endpoints_invariant_to_input_order():
    a,b,scope=toy()
    for arm in g.ARMS:
        x,f=g.arm_rows(a,b,scope,arm); y,h=g.arm_rows(a.iloc[::-1],b.iloc[::-1],scope,arm)
        pd.testing.assert_frame_equal(x,y); assert f==h


def test_actual_device_not_requested_and_silent_fallback_fails(tmp_path):
    m=NS(save_config=lambda:json.dumps({"learner":{"generic_param":{"device":"cpu"}}}))
    assert g.actual_device("xgboost",m,None)=="cpu"
    with pytest.raises(ValueError,match="fallback"):
        g.env_record("xgboost",{"cpu"},4,"cuda")
    path=tmp_path/"lgb.txt";path.write_text("parameters:\n[device_type: cpu]\nend of parameters\n")
    assert g.actual_device("lightgbm",None,path)=="cpu"
    path.write_text("no native parameters")
    with pytest.raises(ValueError,match="missing effective"):
        g.actual_device("lightgbm",None,path)


def test_verify_rejects_altered_data_or_seed_identity(tmp_path):
    ident={"schema":"sameenv.gc.v1","family":"xgboost","seeds":[42],"arm":g.BASE,"full_fit":True}
    files={}
    for n in ("gc_seed_42.parquet","xgb-42.ubj","head_xgboost.json"):
        (tmp_path/n).write_bytes(b"abc");files[n]=g.r.sha(tmp_path/n)
    r=dict(**ident,files=files)
    (tmp_path/"gc.receipt.json").write_text(json.dumps(r))
    assert g.verify(tmp_path,ident)==r
    with pytest.raises(ValueError): g.verify(tmp_path,{**ident,"full_fit":False})
    (tmp_path/"gc_seed_42.parquet").write_bytes(b"abd")
    with pytest.raises(ValueError):g.verify(tmp_path,ident)
