"""Shadow candidate invariants; no training and no production pointer access."""
import os
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from release import v41_shadow_bundle as b
from release import v41_shadow_runner as r
from release import m4_slim39 as m4


def cells():
    rows=[]
    for t in ("U","NB"):
        for scope,market,src in [("global","ALL","ALL"), *[( "group",m,s) for m in b.MARKETS for s in b.SOURCES]]:
            rows.append(dict(window_id="freeze",cutoff=b.FREEZE,scope=scope,mcat=market,source=src,target=t,
                             n_fixtures=100,n_rows=100,weight=.5,intercept=0.,slope=.8,last_ready_ns=0,last_fixture_ns=0))
    return pd.DataFrame(rows)


def test_freeze_coefficients_fail_closed():
    c=cells()
    coef=b.freeze_coef(c)
    assert len(b.check_coef(coef))==12
    for bad in [c.iloc[1:],c.assign(last_ready_ns=pd.Timestamp(b.FREEZE).value),
                c.assign(cutoff="2026-08-01T00:00:00+00:00"),c.assign(slope=-1.)]:
        with pytest.raises(ValueError):
            b.freeze_coef(bad)
    stress=c.iloc[:1].assign(window_id="stress",slope=999.)
    assert b.freeze_coef(pd.concat([c,stress]))==coef


def test_manifest_pin_role_and_no_activation(tmp_path):
    pin=tmp_path/"manifest.json"
    active=tmp_path.parent/"active.json"
    pin.write_text('{"schema":"wrong"}')
    with pytest.raises(ValueError,match="SHA-256"):
        b.load(tmp_path,"0"*64)
    with pytest.raises(ValueError,match="wrong shadow manifest"):
        b.load(tmp_path,hashlib.sha256(pin.read_bytes()).hexdigest())
    assert not active.exists()
    with pytest.raises(ValueError,match="fresh shadow"):
        b.seal(tmp_path,tmp_path,tmp_path,tmp_path,tmp_path)
    with pytest.raises(ValueError,match="fresh shadow"):
        b.seal(tmp_path,tmp_path,tmp_path,tmp_path,tmp_path/"active.json")
    assert not (tmp_path/"active.json").exists()


def packet():
    data=[]
    for i,(at,market,origin,e) in enumerate([
        ("2026-08-01T13:00:00Z","goal","observed",.24),
        ("2026-08-02T13:00:00Z","goal","model_derived",.25),
        ("2026-08-02T13:00:00Z","corner","observed",.24),
        ("2026-08-02T13:00:00Z","card","observed",.30),
        ("2026-08-02T15:00:00Z","corner","observed",.35),
        ("2026-08-02T15:00:00Z","goal","model_derived",.36),
        ("2026-08-03T13:00:00Z","goal","observed",.36),
    ],1):
        at=pd.Timestamp(at);ko=at+pd.Timedelta(minutes=20)
        d=dict(match_id=np.int64(i),pair_id=str(i),market_key=market,kind="total",side_tag="over",line=2.5,
               is_star=origin!="observed",is_half=0,price_origin=origin,season="2026-27",mcat=market,kickoff_utc=ko,
               decision_at=at,label_available_at=ko+pd.Timedelta(minutes=150),hk_odds=.85,pool_tag="test",eligible=True,
               quote_timing="live",source_bookmaker="test",quote_bookmaker="test",quote_time=at,
               quote_timestamp=at,has_crown_parent=False,quote_price_kind="observed_tick" if origin=="observed" else "model_derived",
               fixture_uses_close_proxy=False,has_titan_close_parent=False,referee_valid="1",evidence_scope="test",
               legal_mask=17,opportunity_key=f"{market}|over",sales_day=at.date().isoformat(),ev_unit=e,E_U=.9*e,
               sigma_seed=0. if market=="card" else .04,seed_sigma_available=market!="card",
               true_observed=origin=="observed",model_recipe_id="pin")
        d.update(dict(zip(r._FIVE_P,[(1-e)*.5,0,0,0,(1+e)*.5])));data.append(d)
    q=pd.DataFrame(data);q["match_id"]=q.match_id.astype("int64")
    return q


def keys(x):
    return x[["arm","pool",*r.KEY]].sort_values(["arm","pool",*r.KEY]).reset_index(drop=True)


def test_past_prefix_and_outcome_invariance():
    q=packet();bundle=SimpleNamespace(digest="pin")
    full=r.select_shadow(q,bundle)
    cut=q.decision_at.unique()[2];a=q[q.decision_at<cut];f=q[q.decision_at>=cut]
    prefix=r.select_shadow(a,bundle)
    suffix=r.select_shadow(f,bundle,a)
    pd.testing.assert_frame_equal(keys(full),keys(pd.concat([prefix,suffix])))
    altered=q.assign(unit=-1,y_unb=0,pnl_w=-1)
    pd.testing.assert_frame_equal(keys(full),keys(r.select_shadow(altered,bundle)))
    # A later wave, even with huge score, cannot change the earlier decisions.
    changed=q.copy();changed.loc[changed.decision_at.ge(cut),"E_U"]=.99
    pd.testing.assert_frame_equal(keys(prefix),keys(r.select_shadow(changed,bundle).query("decision_at < @cut")))
    with pytest.raises(ValueError,match="history role/order"):
        r.select_shadow(a,bundle,f)
    with pytest.raises(ValueError,match="bad seed"):
        r.select_shadow(q.assign(sigma_seed=.1),bundle)
    with pytest.raises(ValueError,match="strict T-20"):
        r.select_shadow(q.assign(quote_time=q.decision_at+pd.Timedelta(seconds=1)),bundle)
    with pytest.raises(ValueError,match="current scorer identity"):
        r.select_shadow(q.assign(model_recipe_id="other"),bundle)


def test_actual_package_if_requested(tmp_path):
    package=os.getenv("V41_TEST_PACKAGE")
    if not package:
        pytest.skip("actual signed bundle is an opt-in local fixture, not a repository asset")
    pin=os.environ["V41_TEST_MANIFEST_SHA"]
    package=Path(package)
    native=b.load(package,pin)
    assert len(native.features)==39 and all(len(native.heads[h][f][1])==5 for h in ("gc","card") for f in m4.FAMILIES)
    from shutil import copytree
    other=tmp_path/"tamper"
    copytree(package,other)
    weight=other/"gc/lightgbm/lgb-42.txt"
    with weight.open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError,match="SHA-256"):
        b.load(other,pin)


def test_real_replay_parity():
    root=os.getenv("V41_TEST_REPLAY")
    if not root:
        pytest.skip("local signed 514-fixture replay is opt-in")
    from products.settlement import settlement_pnl
    from scripts.v4_sameenv_anchor import sha
    root=Path(root)
    audit=Path(os.environ["V41_TEST_AUDIT"])
    truth=Path(os.environ["V41_TEST_TRUTH"])
    assert sha(audit/"final_receipt.json")==b.AUDIT_SHA
    hashes=json.loads((audit/"final_receipt.json").read_bytes())["hashes"]
    assert sha(audit/"selected_orders.parquet")==hashes["selected_orders.parquet"]
    assert sha(truth)=="4fc857878eff0d773b1ee08fe368b7b154c97f3215bba080af50239c8444e3c8"
    # Produced by independently running the actual bundled native weights against raw pre-match features.
    scores=pd.read_parquet(root/"shadow_scores.parquet")
    assert len(scores)==20514 and scores.match_id.nunique()==514
    assert not {"unit","outcome","pnl_w","y_unb"} & set(scores)
    picks=r.select_shadow(scores,SimpleNamespace(digest=scores.model_recipe_id.iloc[0]))
    prior=pd.read_parquet(audit/"selected_orders.parquet")
    prior=prior.loc[prior.partition.eq("stress")&prior.arm.isin(b.ARMS)]
    key=["arm","pool",*r.KEY]
    pd.testing.assert_frame_equal(keys(picks),keys(prior))
    rawkeys=["match_id","market_key","side_tag","line","price_origin"]
    actual=pd.read_parquet(truth,columns=rawkeys+["unit"])
    x=picks.merge(actual,on=rawkeys,validate="m:1")
    x["pnl_w"]=settlement_pnl(x.unit,x.hk_odds)
    x=x.sort_values(key);y=prior.sort_values(key)
    np.testing.assert_allclose(x[["unit","pnl_w"]],y[["unit","pnl_w"]],rtol=0,atol=1e-12)
