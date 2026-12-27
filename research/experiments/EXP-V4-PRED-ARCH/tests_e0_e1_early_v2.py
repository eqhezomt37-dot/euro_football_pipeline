"""E1 合成合同与真实回执条件检查。不寻找本机大表，不启动真实 E1 fits。"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def module(name):
    spec = importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+".py"))
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


e1=module("e1_early_v2_24fit_runner")


def sample():
    n=150
    df=pd.DataFrame({"match_id":2**53+1+np.arange(n,dtype=np.int64),"market":"goal_line",
                     "side":"over","kind":"total","line":2.,"is_star":False,"season":"2024-25",
                     "unit":np.tile([-1.,0.,1.],50),"hk_odds":.9,"mcat":"goal","fifa_active":True,
                     "kickoff_utc":pd.Timestamp("2024-09-04 21:00Z"),"_decision":pd.Timestamp("2024-09-04 11:00Z"),
                     "x":np.random.default_rng(42).normal(size=n)})
    df[e1.b4.MP]=np.tile([.3,0.,.2,0.,.5],(n,1))
    return df


def test_same_table_feature_space_order_and_bad_gate():
    cfg=e1.config(); cols=cfg["tracks"]["big5_early"]["full_features"]
    assert e1.spaces(cfg)=={"new43F":cols,"new37F":[x for x in cols if x not in e1.SIX]}
    assert module("e0_early_v2_contract_gate").project_features(cols)==e1.spaces(cfg)
    for status in ("FAIL","PASS"):
        with pytest.raises(ValueError):
            e1.validate_gate({"status":status},cfg)


@pytest.mark.parametrize("recipe",list(e1.RECIPES))
def test_real_signed_model_reloads_without_refit(tmp_path,recipe):
    cfg=e1.config()
    for m in ("lightgbm","xgboost"):
        cfg["models"][m]["n_estimators"]=2  # 仅合成模型
    tr=sample(); va=tr.iloc[::11].copy()
    out=tmp_path/"window"/recipe
    ident={"window":"window","seed":42}
    def stop():
        raise InterruptedError
    with pytest.raises(InterruptedError):
        e1.run_arm(out,ident,tr,va,["x"],cfg,recipe,after_model=stop)
    assert json.loads((out/"state.json").read_bytes())["state"]=="MODEL_SAVED"
    def no_fit(*args):
        pytest.fail("MODEL_SAVED was re-trained")
    e1.run_arm(out,ident,tr,va,["x"],cfg,recipe,fit=no_fit)
    state=json.loads((out/"state.json").read_bytes())
    assert state["history"]==list(e1.STATES)
    assert state["max_illegal_mass"]==state["max_warm_cold"]==state["max_cold_oof"]==0.
    saved=pd.read_parquet(out/"oof.parquet")
    assert np.array_equal(saved.match_id,va.match_id)
    assert (saved.match_id>2**53).all()
    e1.run_arm(out,ident,tr,va,["x"],cfg,recipe,fit=no_fit)
    assert e1.ledger(tmp_path,["window"])["budget_deducted_fits"]==1
    (out/"model.pkl").write_bytes(b"corrupt")
    with pytest.raises(ValueError,match="SHA mismatch"):
        e1.run_arm(out,ident,tr,va,["x"],cfg,recipe,fit=no_fit)


def test_reject_exposure_and_mass():
    f=sample(); m=e1.geometry(f)
    p=f[e1.b4.MP].to_numpy()
    e1.check_p(p,m)
    p[0,1]=1e-25
    with pytest.raises(ValueError):
        e1.check_p(p,m)
    f["season"]="2026-27"
    with pytest.raises(ValueError,match="2026-27"):
        e1.geometry(f)


def test_started_failed_cell_never_retries(tmp_path):
    d=tmp_path/"window"/"arm"; f=sample(); ident={"window":"window"}
    def fail(*args):
        raise RuntimeError("simulated fit failure")
    with pytest.raises(RuntimeError):
        e1.run_arm(d,ident,f,f,["x"],{}, "B04_B",fit=fail)
    with pytest.raises(ValueError,match="no automatic retry"):
        e1.run_arm(d,ident,f,f,["x"],{}, "B04_B",fit=fail)
    assert e1.ledger(tmp_path,["window"])==dict(actual_executed_fits=1,failed_fits=1,
        successful_model_assets_saved=0,budget_deducted_fits=1,unknown_interrupted_starts=0)


def test_actual_receipts_if_present():
    e0=Path(__file__).parent/"receipts/e0_early_v2_gate_receipt.json"
    summary=e1.OUT/"e1_early_v2_eval_summary.json"
    if e0.is_file():
        e1.validate_gate(json.loads(e0.read_bytes()),e1.config())
    if summary.is_file():
        assert e0.is_file()
        assert len(json.loads(summary.read_bytes())["arms"])==6
        l=json.loads((e1.OUT/"e1_24fit_ledger.json").read_bytes())
        assert l["budget_deducted_fits"]==l["actual_executed_fits"]==l["successful_model_assets_saved"]==24
        assert l["failed_fits"]==0


@pytest.mark.parametrize("recipe",list(e1.RECIPES))
def test_fresh_interpreter_cold_load(tmp_path,recipe):
    import subprocess
    import sys
    from scripts import kaggle_m3_batch4_runner as b4
    cfg=e1.config()
    cfg["models"][e1.RECIPES[recipe][1]]["n_estimators"]=1
    rows=sample()
    pred,n=b4.fit_seed(rows,e1.RECIPES[recipe][0],["x"],cfg,42,e1.RECIPES[recipe][1],"cpu",
                       prepared_train=rows,_train_cache={})
    assert n==1
    (tmp_path/"model").write_bytes(e1.cloudpickle.dumps(pred))
    rows.to_parquet(tmp_path/"v.parquet", index=False)
    np.save(tmp_path/"warm.npy",pred(rows))
    code="""import pathlib,sys
from joblib.externals import cloudpickle
import pandas as pd, numpy as np
p=pathlib.Path(sys.argv[1])
cold=cloudpickle.loads((p/'model').read_bytes())(pd.read_parquet(p/'v.parquet'))
np.testing.assert_array_equal(cold,np.load(p/'warm.npy'))
"""
    subprocess.run([sys.executable,"-B","-c",code,str(tmp_path)],cwd=e1.ROOT,check=True)


def test_six_window_selection_excludes_outcomes():
    e0=module("e0_early_v2_contract_gate")
    rows=[dict(window_id=f"{s}_{s[:4]}-{m:02}",season=s,fixtures=n,
               card_fixtures=n,corner_fixtures=n//2,fifa_fixtures=int(m==10))
          for s in ["2023-24","2024-25","2025-26"] for m,n in [(8,10),(9,30),(10,45),(11,60)]]
    a=e0.select_windows(rows)
    b=e0.select_windows([dict(row,unit=1e9) for row in reversed(rows)])
    assert [r["window_id"] for r in a]==[r["window_id"] for r in b]
    assert len({r["window_id"] for r in a})==6
    assert sum(r["fifa_fixtures"] for r in a)==3


def test_e0_keys_and_fifa_source_boundary():
    e0=module("e0_early_v2_contract_gate")
    key=pd.DataFrame({"match_id":np.array([2**53+1],dtype=np.int64),"market_key":"goal_line","side_tag":"over"})
    assert e0.keys(key).is_unique
    for invalid in [key.assign(match_id=np.int32(1)),pd.concat([key,key])]:
        with pytest.raises(ValueError):
            e0.keys(invalid)
    fixtures=key.assign(season="2024-25",kickoff_utc=pd.Timestamp("2024-09-10T20:00Z"),
                        _decision=pd.Timestamp("2024-09-10T11:00Z"))
    day="2024-09-09"
    calendar=pd.DataFrame([{"赛季":"2024-25","结束日期":day}])
    loads=pd.DataFrame([{**dict.fromkeys(["FIFA窗口征召人数","FIFA窗口出场人数","FIFA窗口主力出场人数",
                         "FIFA窗口跨洲出场人数","FIFA窗口国脚累计分钟","FIFA窗口主力累计分钟"],1),
                         "赛季":"2024-25","窗口结束日期":day,"最晚国脚出场UTC":"2024-09-10T08:30:00Z"}])
    assert e0.fifa_activity(fixtures,calendar,loads)==[2**53+1]
    loads["最晚国脚出场UTC"]="2024-09-10T08:30:01Z"
    with pytest.raises(ValueError):
        e0.fifa_activity(fixtures,calendar,loads)
