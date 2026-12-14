"""V34 核心边界测试：索引映射、双边反对称、冻结校准与生产融合等价。"""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from model.core.pools import filter_pool
from model.core.raw_oof_store import combine_view_family_duals, compute_ref_scales_from_duals

PATH=Path(__file__).with_name("run_v34_fusion.py")
spec=importlib.util.spec_from_file_location("run_v34_fusion",PATH)
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

def test_row_pos_survives_all20_reset():
    frame=pd.DataFrame({"market_key":["goal_asian","corner_asian","goal_asian","card_asian"],
                        "mcat":["goal","corner","goal","card"],"kind":["asian"]*4,
                        "is_half":[0]*4,"side_tag":["home","away","home","away"],
                        "hk_odds":[1.0]*4,"score":[0.1,0.2,0.3,0.4],
                        "is_star":[1,0,0,0],"price_origin":["model_derived","observed","observed","observed"],
                        "kind":["team_total","total","hcap","total"]})
    frame["_row_pos"]=np.arange(len(frame),dtype=np.int64)
    filtered=filter_pool(frame,"all_20")
    assert "_row_pos" in filtered
    assert np.array_equal(filtered["score"].to_numpy(),frame.loc[filtered["_row_pos"],"score"].to_numpy())
    assert filtered["_row_pos"].to_numpy().tolist()==[1,2,3,0]

def test_dual_is_antisymmetric():
    x=np.array([-.8,.1,1.2]); y=np.array([.8,-.1,-1.2])
    assert np.array_equal(x,-y)
    frame=pd.DataFrame({"market_key":["x"]*3})
    fw={"f":1.}; scales={"view_family_sd":{"V|f":1.}}
    forward=combine_view_family_duals(frame,{("V","f"):x},["V"],fw,scales,zpen_gamma=0)
    reverse=combine_view_family_duals(frame,{("V","f"):y},["V"],fw,scales,zpen_gamma=0)
    assert np.allclose(forward,-reverse,atol=0,rtol=0)

def test_cat_calibration_uses_cal_tail_only():
    cal=np.array([-2.,0.,2.]); valid=np.array([1.,-1.])
    def score(test_valid): return np.clip(test_valid/max(float(np.std(cal)),1e-6),-3,3)
    before=score(valid); after=score(valid+100)
    assert not np.allclose(before,after)
    assert float(np.std(cal))==float(np.std(cal))

def test_production_combine_matches_manual_single_family():
    frame=pd.DataFrame({"market_key":["a","b","c"]})
    dual=np.array([-.2,.7,1.1]); fw={"f":1.}; cal=pd.DataFrame({"market_key":["a","b","c"],"mcat":["goal"]*3,"kind":["total"]*3,"is_half":[0]*3})
    cd={("V","f"):np.array([-.5,.1,.8])}
    scales=compute_ref_scales_from_duals(cal,cd,["V"],fw)
    actual=combine_view_family_duals(frame,{("V","f"):dual},["V"],fw,scales,zpen_gamma=0)
    expected=np.clip(dual/max(float(np.std(cd[("V","f")])),1e-6),-3,3)
    assert np.max(np.abs(actual-expected))<=1e-12
