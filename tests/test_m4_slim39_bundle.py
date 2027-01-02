"""The small M4 candidate is opt-in, strict and deterministic. No fits or network."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from release import m4_slim39 as slim


def _base(features):
    m = [[m, t] for m, t in slim.HEADS.values()]
    fs = list(features)
    seeds = list(slim.SEEDS)
    rec = {"identity": {
        "arm": "Slim39F", "window": "freeze", "smoke": False, "columns": fs, "heads": m,
        "seeds": seeds, "priors": slim.PRIORS, "freeze": "2026-07-01T00:00:00+00:00",
        "source_schema": "v4_t20_replay_v3_strict7",
        "recipe": {"name": "Slim39F", "heads": m, "seeds": seeds, "priors": slim.PRIORS,
                   "card_override": None, "margin_sharpe_clip": [-3.,3.],
                   "missing": "v4.native_missing.v1", "features": fs}},
        "folds": [{"part":"evaluation","markets":m0,"months":t,"cut":"2026-07-01T00:00:00+00:00",
                   "latest":"2026-05-24T21:30:00+00:00","train_seasons":["2025-26"],"rows":400}
                  for m0,t in m],
        "training_on_stress":False,"physical_fits":20,"merge_fits":0,"files":{name:"0"*64 for name in slim._names()}}
    return rec


FEATURES = ["margin_sharpe"] + [f"f{i}" for i in range(38)]


def test_only_exact_recipe_dimensions_and_exposure():
    assert len(slim._check_contract(_base(FEATURES))["columns"]) == 39
    for features in [FEATURES[:38], FEATURES+list("ABCDEFGHIJKLMNO"), FEATURES[:-1]+[FEATURES[0]]]:
        with pytest.raises(ValueError):
            slim._check_contract(_base(features))
    r = _base(FEATURES)
    r["folds"][1]["train_seasons"].append("2026-27")
    with pytest.raises(ValueError): slim._check_contract(r)
    r = _base(FEATURES)
    r["identity"]["recipe"]["card_override"] = "legacy_54f_card_model"
    with pytest.raises(ValueError): slim._check_contract(r)


def test_seal_refuses_bad_grid_and_existing_destination(tmp_path):
    cells = tmp_path / "cells"
    grid = cells / "evaluation_grid" / "receipt.json"
    grid.parent.mkdir(parents=True)
    grid.write_text("{}", encoding="ascii")
    with pytest.raises(ValueError,match="SHA-256"):
        slim.seal_slim39(cells, tmp_path / "new", "0"*64)
    assert not (tmp_path / "new").exists()
    with pytest.raises(ValueError,match="destination already exists"):
        slim.seal_slim39(cells, tmp_path, "whatever")


def test_reject_altered_weight_and_missing_member(tmp_path):
    name = tmp_path / "lgb-42.txt"
    name.write_bytes(b"genuine")
    h = hashlib.sha256(name.read_bytes()).hexdigest()
    assert slim._signed(name,h) == b"genuine"
    name.write_bytes(b"changed")
    with pytest.raises(ValueError,match="SHA-256"): slim._signed(name,h)
    name.unlink()
    with pytest.raises(ValueError,match="regular asset"): slim._signed(name,h)


def test_two_different_priors_and_legality_on_missing():
    priors = np.array([[.55,0.,0.,0.,.45],[np.nan]*5])
    legal, theory, history = slim._margins(priors, np.array([17,21]), {"17":[.4,0,0,0,.6]})
    np.testing.assert_allclose(np.exp(theory)[0,[0,4]],[.55,.45])
    np.testing.assert_allclose(np.exp(history)[0,[0,4]],[.4,.6])
    np.testing.assert_allclose(np.exp(theory)[1,legal[1]], np.ones(3)/3)
    np.testing.assert_allclose(theory[1],history[1])
    assert np.isnan(priors[1]).all()  # no in-place input fill
    with pytest.raises(ValueError,match="infinite"):
        slim._margins(np.full((1,5),np.inf),np.array([17]),{})


class FakeTree:
    def __init__(self,bias,seen):
        self.bias, self.seen = bias, seen
    def predict(self, x, **opts):
        if opts.get("output_margin"):
            margin = x.get_base_margin().reshape(-1,5)
            return np.add(margin,np.array([self.bias,0,0,0,0],dtype=np.float32))
        assert opts == {"raw_score":True,"num_threads":1}
        self.seen.extend(x[:,0].tolist())
        result=np.zeros((len(x),5))
        result[:,0]=self.bias
        return result


def test_two_heads_project_by_name_preserve_order_clip_and_refuse_bad_inputs():
    seen=[]
    def head(bias):
        return ({},tuple((family,FakeTree(bias,seen)) for family in slim.FAMILIES for _ in slim.SEEDS))
    bundle=slim.Slim39Bundle(tuple(FEATURES),"pin",{"card":head(2),"goal-corner":head(0)})
    rows=pd.DataFrame({c:[0.,0.,0.] for c in FEATURES})
    rows["margin_sharpe"]=[8.,-5.,np.nan]
    rows=rows.assign(mcat=["card","corner","goal"],kind="total",side="over",line=2.5,is_star=False,
                     legal_mask=17, **dict(zip(slim.PRIOR,[.5,0,0,0,.5])))
    orig=rows.copy()
    p=slim.score_slim39(rows,bundle)
    assert p.shape==(3,5) and p[0,0]>.8 and p[1,0]==p[2,0]==.5
    assert (p[:,1:4]==0).all()
    assert set(v for v in seen if np.isfinite(v))=={-3.,3.}
    assert any(np.isnan(v) for v in seen)
    np.testing.assert_array_equal(p,slim.score_slim39(rows[rows.columns[::-1]],bundle))
    pd.testing.assert_frame_equal(rows,orig)
    assert slim.score_slim39(rows.iloc[:0],bundle).shape==(0,5)
    cases=[(rows.drop(columns=["f5"]),"missing model"),(rows.assign(mcat="unknown"),"unknown market"),
           (rows.assign(legal_mask=19),"geometry/declared"),(rows.assign(f5=np.inf),"infinite feature")]
    for bad, msg in cases:
        with pytest.raises(ValueError,match=msg):
            slim.score_slim39(bad,bundle)


def test_manifest_pin_and_role(tmp_path):
    p=tmp_path/"manifest.json"
    p.write_bytes(b'{"schema":"old54F"}')
    with pytest.raises(ValueError,match="SHA-256"):
        slim.load_slim39(tmp_path,"0"*64)
    with pytest.raises(ValueError,match="wrong package role"):
        slim.load_slim39(tmp_path,hashlib.sha256(p.read_bytes()).hexdigest())


def test_reject_undeclared_child_even_if_all_member_hashes_are_well_formed(tmp_path):
    r=_base(FEATURES)
    source=json.dumps(r).encode()
    (tmp_path/"freeze_receipt.json").write_bytes(source)
    m={"schema":slim.SCHEMA,"release_state":"candidate_only",
       "freeze_receipt_sha256":hashlib.sha256(source).hexdigest(),"features":FEATURES,"assets":r["files"]}
    raw=json.dumps(m).encode()
    (tmp_path/"manifest.json").write_bytes(raw)
    (tmp_path/"old54F.bin").write_bytes(b"")
    with pytest.raises(ValueError,match="undeclared or linked"):
        slim.load_slim39(tmp_path,hashlib.sha256(raw).hexdigest())
