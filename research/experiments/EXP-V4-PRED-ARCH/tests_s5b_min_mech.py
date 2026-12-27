"""Small invariants for the frozen Stage-5B mechanisms and fit budget."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def load(name,file):
    spec=importlib.util.spec_from_file_location(name,HERE/file); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


z1=load("s5b_z1_test", "s5b_z1_contract_utility.py")
cap=load("s5b_capacity_test", "s5b_capacity1_6fit_runner.py")


def test_z1_utility_formula_and_truth_isolation():
    p=np.array([[.1,.2,.3,.15,.25]],dtype=np.float64)
    frame=pd.DataFrame({"p_loss":p[:,0],"p_half_loss":p[:,1],"p_push":p[:,2],"p_half_win":p[:,3],"p_win":p[:,4],"hk_odds":[.8],"unit":[-1.],"water":[-1.]})
    out=z1._utility(frame)
    assert np.isclose(out.EV_unit_calc.iloc[0],(.25-.1)+.5*(.15-.2))
    assert np.isclose(out.EW.iloc[0],.8*(.25+.5*.15)-(.1+.5*.2))
    assert np.isclose(out.P_win.iloc[0],.4)
    assert np.isclose(out.P_unb.iloc[0],.7)
    assert out.EW.iloc[0] != out.unit.iloc[0]


def test_z1_same_fixture_origin_equal_count_and_c_fallback_contract():
    a=pd.Series({"match_id":np.int64(1),"market_key":"m","side_tag":"home","line":0.,"is_half":0,"is_star":0,"EW":-.1,"EV_unit_calc":.2,"P_win":.5,"P_unb":.7})
    candidates=pd.DataFrame({"match_id":np.array([1,1,1],dtype=np.int64),"market_key":["m"]*3,"side_tag":["home","away","over"],"line":[0.,0.,1.],"is_half":[0,0,0],"is_star":[0,0,0],
                             "EW":[-.1,.2,.1],"EV_unit_calc":[.2,.1,.3],"P_win":[.5,.4,.4],"P_unb":[.7,.6,.9]})
    b,c,cf=z1.select_contracts(candidates,a)
    assert b.side_tag=="away"  # only EW >= 0 candidates qualify for B
    assert c is None and tuple(cf[z1.KEY])==tuple(a[z1.KEY])  # no C candidate: reject; fallback is separately equal coverage
    assert candidates.match_id.dtype==np.dtype("int64")
    candidates.loc[2,"P_win"]=.6
    _,c,_=z1.select_contracts(candidates,a)
    assert c.side_tag=="over" and c.EW>=0 and c.P_win>=a.P_win


def test_capacity_configuration_frozen_and_exposure_season_excluded():
    assert cap.WINDOWS==["2023-24_2023-09","2023-24_2023-11","2024-25_2025-02","2024-25_2025-03","2025-26_2025-10","2025-26_2025-11"]
    assert cap.EXPECTED_SOURCE=="223d317e728d4551851249e07a0e1328c95b62e7b371f3ddd8c32e26ad1c4b36"
    assert cap.EXPECTED_ANCHOR=="2c2e47a68b4fabae39e57aa53e958481eb1339cac526787ae070ea01a975a1fb"
    assert len(cap.WINDOWS)==6 and "2026-27" not in " ".join(cap.WINDOWS)
    assert cap.MAX_FITS==6
    assert cap.CAPACITY_PARAMS=={"objective":"multiclass","num_class":5,"learning_rate":.03,"max_depth":3,"num_leaves":7,
                                 "min_child_samples":100,"subsample":.8,"subsample_freq":1,"colsample_bytree":.8,
                                 "reg_alpha":1.,"reg_lambda":25.,"deterministic":True,"seed":42,"num_threads":1,
                                 "verbosity":-1,"force_col_wise":True}
    assert cap.row_prior(np.array([[.1,.2,.3,.2,.2]]),np.array([31],dtype=np.int64)).shape==(1,5)

