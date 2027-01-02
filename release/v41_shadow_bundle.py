"""Seal immutable shadow-only V4.1 native weights; no activation or fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import dataclass

import numpy as np
import pandas as pd
from release import m4_slim39 as m4
from scripts import v4_sameenv_anchor as anc

SCHEMA = "v4.1.allcorner.eb-cross.r25.shadow.v1"
FREEZE = "2026-07-01T00:00:00+00:00"
ARMS = ("A_BASE", "A_EB_X", "A_R25")
MARKETS = ("goal", "corner", "card")
SOURCES = ("observed", "model_derived")
POLICY = {"ev_gt": .10, "hk_min": .70, "days": 60, "quantile": .70, "cap": .30,
          "seed_sd_ddof": 1, "seed_penalty": .25, "card_sigma": "not_observable; zero penalty"}
PAIR_SHA = "5adb2959ae76aeb53f7f4f79f4be5b8f37fc4b8ac4a11832edbead8fe40d9587"
AUDIT_SHA = "be4870302d419b3a51c30724e8092f04f8afcb0bde0f050af8248b960ead5787"
need, signed, jb = m4._need, m4._signed, m4._json


def names(family):
    return [m4._model_name(family, s) for s in m4.SEEDS]


def check_freeze(p, g, c):
    """Match original signed source identity, including fold clock and exact recipes."""
    ident = m4._check_contract(c)
    need(ident["freeze"] == FREEZE and ident["dev"] == anc.DEV and ident["pressure"] == anc.STRESS,
         "wrong frozen card source")
    need(p["schema"] == "sameenv.gc-pair.v1" and p["arm"] == anc.ALL and p["window"] == "freeze"
         and p["seeds"] == list(m4.SEEDS) and p["freeze_role"] == "read_only_stress"
         and not p["smoke"] and p["physical_fits"] == 0 and p["anchor_index_sha"] == anc.ANCHOR_INDEX
         and p["anchor_predictions_sha"] == c["files"]["predictions.parquet"],
         "wrong pair source")
    anc.compare([g, g])
    for f, r in g.items():
        need(r["schema"] == "sameenv.gc.v1" and r["window"] == "freeze" and r["arm"] == anc.ALL
             and r["family"] == f and r["cutoff"] == FREEZE and r["full_fit"] is True
             and r["source"] == anc.DEV and r["close_sha"] == anc.CLOSE and r["stress_sha"] == anc.STRESS
             and r["physical_fits"] == 5 and r["card_fits"] == 0 and r["actual_rounds"] == 400
             and r["eval_rows"] == p["gc_rows"] and r["seeds"] == list(m4.SEEDS)
             and r["audit_env"] == p["env"][f] and r["audit_env"]["actual_device"] == "cpu"
             and r["seasons"] and "2026-27" not in r["seasons"]
             and pd.Timestamp(r["training_latest_ready"]) < pd.Timestamp(FREEZE), "invalid frozen GC fold")
    return ident["columns"]


def freeze_coef(frame):
    """Keep prior Dev coefficients only; no fitting and no exposure target read."""
    z = frame.loc[frame.window_id.eq("freeze")]
    keys = {(r.scope, r.mcat, r.source, r.target) for r in z.itertuples()}
    expected = {("global", "ALL", "ALL", t) for t in ("U","NB")} | {
        ("group", m, s, t) for m in MARKETS for s in SOURCES for t in ("U","NB")}
    need(len(z) == len(keys) == len(expected) and keys == expected, "freeze calibration grid incomplete")
    need(pd.to_datetime(z.cutoff, utc=True).eq(pd.Timestamp(FREEZE)).all(), "unexpected calibration cutoff")
    need((z.last_ready_ns < pd.Timestamp(FREEZE).value).all()
         and (z.last_fixture_ns < pd.Timestamp(FREEZE).value).all()
         and z.n_rows.ge(z.n_fixtures).all() and z.n_fixtures.ge(0).all()
         and np.isfinite(z[["intercept","slope","weight"]]).all().all() and z.slope.ge(0).all(),
         "invalid or future calibration coefficient")
    keep = ["scope","mcat","source","target","n_fixtures","n_rows","last_ready_ns","last_fixture_ns",
            "intercept","slope","weight"]
    return {"cutoff": FREEZE, "target": "separate Unit score and NB probability; no five-state rewrite",
            "training_role": "dev_only_prior_mature", "cells": z[keep].to_dict("records")}


def check_coef(coef):
    need(coef["cutoff"] == FREEZE and coef["training_role"] == "dev_only_prior_mature", "calibration role")
    rows = pd.DataFrame(coef["cells"]).assign(window_id="freeze", cutoff=FREEZE)
    need(freeze_coef(rows) == coef, "invalid sealed freeze calibration")
    return {(r["mcat"], r["source"], r["target"]): (r["intercept"],r["slope"]) for r in coef["cells"]
            if r["scope"] == "group"}


def seal(gc, cards, pair, audit, destination):
    """Copy role-specific signed weights into a fresh directory. No selected/pressure rows enter the package."""
    gc, cards, pair, audit, destination = map(Path, (gc,cards,pair,audit,destination))
    need(not destination.exists() and destination.name.lower() != "active.json", "fresh shadow directory required")
    repo=Path(__file__).resolve().parents[1]
    need(not destination.resolve().is_relative_to(repo) and not destination.resolve().is_relative_to(cards.resolve())
         and not destination.resolve().is_relative_to(gc.resolve()),"shadow package must be outside the worktree/source weights")
    pair_raw = signed(pair, PAIR_SHA)
    a_raw = signed(audit/"final_receipt.json", AUDIT_SHA)
    a = json.loads(a_raw)
    need(a["rc"] == 0 and a["tree_fits"] == 0 and a["actual_gc_sigma_verified"], "unverified research audit")
    p = json.loads(pair_raw)
    freeze = anc.index(cards)["freeze"]   # external index verifies exact original Wave B receipts
    cr = (freeze/"receipt.json").read_bytes()
    c = json.loads(cr)
    gs = {f:signed(gc/f/"gc.receipt.json",p["gc_receipt_sha"][anc.ALL][f]) for f in m4.FAMILIES}
    g = {f:json.loads(raw) for f,raw in gs.items()}
    features = check_freeze(p,g,c)
    coeff_raw = signed(audit/"coefficients_A.csv",a["hashes"]["coefficients_A.csv"])
    from io import BytesIO
    coef = freeze_coef(pd.read_csv(BytesIO(coeff_raw),float_precision="round_trip"))
    payload = {"pair.receipt.json":pair_raw, "research.receipt.json":a_raw,
               "card.receipt.json":cr, "coefficients.json":jb(coef)}
    for f in m4.FAMILIES:
        payload[f"gc/{f}/receipt.json"] = gs[f]
        for n in [f"head_{f}.json", *names(f)]:
            payload[f"gc/{f}/{n}"] = signed(gc/f/n,g[f]["files"][n])
    for n in ["head.json", *(n for f in m4.FAMILIES for n in names(f))]:
        src = "evaluation_card/"+n
        payload[f"card/{n}"] = signed(freeze/src,c["files"][src])
    manifest = {"schema": SCHEMA, "release_state":"shadow_only","cutoff":FREEZE,"features":features,
                "feature_transforms":{"margin_sharpe_clip":[-3.,3.],"missing":"v4.native_missing.v1"},
                "prior":m4.PRIORS,"seeds":list(m4.SEEDS),"arms":list(ARMS),"policy":POLICY,
                "assets":{n:m4._sum(raw) for n,raw in payload.items()}}
    raw = jb(manifest)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=destination.parent,prefix=".shadow-") as temp:
        stage = Path(temp)/"stage"
        stage.mkdir()
        for n,v in payload.items():
            q=stage/n;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(v)
        (stage/"manifest.json").write_bytes(raw)
        need(not destination.exists(),"destination exists")
        stage.rename(destination)
    return m4._sum(raw)


@dataclass(frozen=True)
class Bundle:
    features: tuple
    digest: str
    heads: dict
    coefficients: dict


def load(package, pin):
    """Verify every byte and role before deserializing any native model."""
    package = Path(package)
    need(package.is_dir() and not package.is_symlink(),"invalid shadow package")
    m = json.loads(signed(package/"manifest.json",pin))
    need(m["schema"] == SCHEMA and m["release_state"] == "shadow_only" and m["cutoff"] == FREEZE
         and m["arms"] == list(ARMS) and m["policy"] == POLICY and m["seeds"] == list(m4.SEEDS)
         and m["prior"] == m4.PRIORS and m["feature_transforms"] == {"margin_sharpe_clip":[-3.,3.],"missing":"v4.native_missing.v1"},
         "wrong shadow manifest")
    expected = {"pair.receipt.json","research.receipt.json","card.receipt.json","coefficients.json","card/head.json"}
    for f in m4.FAMILIES:
        expected |= {f"gc/{f}/{n}" for n in ["receipt.json",f"head_{f}.json",*names(f)]}
        expected |= {f"card/{n}" for n in names(f)}
    paths = list(package.rglob("*"))
    need(not any(p.is_symlink() for p in paths) and expected == set(m["assets"])
         and {p.relative_to(package).as_posix() for p in paths if p.is_file()} == expected|{"manifest.json"},
         "undeclared or linked asset")
    assets = {n:signed(package/n,m["assets"][n]) for n in sorted(expected)}
    need(m4._sum(assets["pair.receipt.json"]) == PAIR_SHA and m4._sum(assets["research.receipt.json"]) == AUDIT_SHA,
         "source receipt digest changed")
    p,c = (json.loads(assets[n]) for n in ("pair.receipt.json","card.receipt.json"))
    g = {f:json.loads(assets[f"gc/{f}/receipt.json"]) for f in m4.FAMILIES}
    need(m["features"] == check_freeze(p,g,c),"feature schema mismatch")
    coefficients = check_coef(json.loads(assets["coefficients.json"]))
    import lightgbm as lgb
    import xgboost as xgb
    heads = {}
    for h in ("gc","card"):
        trees = {}
        for f in m4.FAMILIES:
            prefix = f"gc/{f}/" if h == "gc" else "card/"
            meta = f"head_{f}.json" if h == "gc" else "head.json"
            orig = g[f]["files"] if h == "gc" else c["files"]
            src_prefix = "" if h == "gc" else "evaluation_card/"
            if h=="gc":
                need(m4._sum(assets[prefix+"receipt.json"]) == p["gc_receipt_sha"][anc.ALL][f],"GC receipt changed")
            for n in [meta,*names(f)]:
                need(m4._sum(assets[prefix+n]) == orig[src_prefix+n],"weight/source disagreement")
            r = json.loads(assets[prefix+meta])
            need(r["arm"] == ("Slim39F_AllCorner_AllClose" if h=="gc" else m4.ARM)
                 and r["cols"] == m["features"] and r["seeds"] == list(m4.SEEDS)
                 and r["priors"] == m4.PRIORS and r["families"] == list(m4.FAMILIES), "head identity")
            models = []
            for n in names(f):
                raw = assets[prefix+n]
                if f=="lightgbm":
                    model=lgb.Booster(model_str=raw.decode("utf8"))
                    cols=model.feature_name()
                else:
                    model=xgb.Booster(params={"nthread":1})
                    model.load_model(bytearray(raw))
                    model.set_param({"nthread":1,"device":"cpu"})
                    cols=model.feature_names
                need(cols == m["features"],"native model order mismatch")
                models.append(model)
            trees[f]=(r["hist"],models)
        heads[h]=trees
    return Bundle(tuple(m["features"]),pin,heads,coefficients)


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("gc","cards","pair","audit","destination"):
        ap.add_argument("--"+name,type=Path,required=True)
    print(seal(**vars(ap.parse_args())),flush=True)
