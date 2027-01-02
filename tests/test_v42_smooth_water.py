"""Zero-fit contract tests for three-arm V4.2 smooth-water experiment."""
import json
import numpy as np
import pandas as pd
import pytest
from scripts import v42_smooth_water as s, v42_smooth_water_jobs as j
from scripts import v4_clean_rebuild_6w as r, v4_sameenv_anchor as a


def test_single_variable_recipes():
    s.register()
    cols=[r.columns(arm,r.LIVE) for arm in s.ARMS]
    assert [c for c in cols[0] if c!="mkt_water_skew"]==cols[1]==cols[2]
    assert r.prior_recipe(s.ARM0)==r.prior_recipe(s.ARM1)
    assert r.prior_recipe(s.ARM2)==dict(lightgbm=r.THEORY,xgboost=r.THEORY)
    assert all(r.plan(arm)==((("goal","corner"),48),(("card",),36)) for arm in s.ARMS)


def test_actual_bidirectional_price_perturbation():
    f=pd.DataFrame(dict(match_id=np.array([2**33,2**33],dtype=np.int64),market_key="goal_line",market="goal_line",
        kind="total",mcat="goal",is_half=0,is_star=False,side=["over","under"],side_tag=["over","under"],
        hk_odds=[.83,.99],opp_hk_odds=[.99,.83],line=2.5,unit=[1.,-1.],price_origin="observed",
        _decision=pd.Timestamp("2025-01-01",tz="UTC"),mkt_water_skew=[.02,-.02],quote_bookmaker="Bet365",quote_timing="T20"))
    f=r.b4.enrich(r.b4.contract_quotes(f),r.THEORY);z=s.perturb(f,.05)
    np.testing.assert_allclose(z.hk_odds,[.88,.94],atol=1e-12,rtol=0)
    np.testing.assert_allclose(z.opp_hk_odds,[.94,.88],atol=1e-12,rtol=0)
    assert z[r.KEY].equals(f[r.KEY]) and z.unit.equals(f.unit)
    assert not np.array_equal(z.mkt_water_skew,f.mkt_water_skew)
    assert not np.array_equal(z[r.b4.MP],f[r.b4.MP])
    with pytest.raises(ValueError,match="positive"):s.perturb(f,1.1)


def test_theory_missing_uniform_not_fake_smooth():
    frame=pd.DataFrame(np.full((1,5),np.nan),columns=r.b4.MP)
    score=r.prior(r.THEORY,frame,np.array([17]),{})
    assert np.exp(score[0,0])==pytest.approx(.5)
    assert np.exp(score[0,4])==pytest.approx(.5)
    assert np.exp(score[0,1:4]).sum()<1e-30


def test_plan_exact_168_and_whole_window():
    doc={str(k):dict(train_rows=[200000,20000+k]) for k in range(6)}
    doc["freeze"]=dict(train_rows=[180000,35000]);j.plan_check(doc)
    bins=j.split(doc)
    assert len(bins)==5 and sorted(w for group,_ in bins for w in group)==sorted(doc)
    assert sum(len(j.expected(w))*8 for w in doc)==168
    # All three arms colocated.
    assert all(len(j.expected(w))==3 for w in doc)
    text=j.runner_text(dict(RUN_ID="r",SHARD="kg1-card",BUNDLE_NAME="smoothcode.zbin",BUNDLE_FILES={},RAW={},SLIM={}))
    assert "root.mkdir(parents=True,exist_ok=True)" in text and "scripts.v42_smooth_water_jobs" in text
    assert "corner_close_dev.parquet" in text and 'smoothplan.zbin' in text


def test_receipt_rejects_tampered_nested_model(tmp_path):
    names=["predictions.parquet"];seeds=[42]
    for h in ("goal-corner","card"):
        for fam in s.F:
            names.extend([f"{h}/{fam}/head_{fam}.json",f"{h}/{fam}/"+r.MODEL_FILE[fam].format(42)])
    for name in names:
        p=tmp_path/name;p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(b"w")
    rec=dict(seeds=seeds,files={n:a.sha(tmp_path/n) for n in names})
    (tmp_path/"smooth.receipt.json").write_text(json.dumps(rec))
    assert s.verify(tmp_path,{"seeds":[42]})==rec
    (tmp_path/names[-1]).write_bytes(b"x")
    with pytest.raises(ValueError,match="artifact"):s.verify(tmp_path,{"seeds":[42]})

