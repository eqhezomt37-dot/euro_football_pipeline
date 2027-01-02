"""Isolated M4 model candidate. No registry, activation, training or network I/O."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import softmax

from prediction.feature_transforms import matrix
from prediction.frozen_live_heads import PRIOR, SEEDS
from products.settlement import five_state_geometry

ARM = "Slim39F"
SCHEMA = "v4.slim39.dual-48-36.native-missing.candidate.v1"
FAMILIES = ("lightgbm", "xgboost")
PRIORS = dict(zip(FAMILIES, ("B04_B_5state_init_score", "B04_C_hist_freq_prior_resid_xgb")))
HEADS = {"goal-corner": (["goal", "corner"], 48), "card": (["card"], 36)}
TRAIN_ONLY = ("2026-27",)  # explicitly excluded from fitting; this is not a live release.


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def _sum(raw):
    return hashlib.sha256(raw).hexdigest()


def _signed(path, expected):
    _need(isinstance(expected, str) and len(expected) == 64, "external SHA-256 pin required")
    _need(not path.is_symlink() and path.is_file(), f"not a regular asset: {path.name}")
    raw = path.read_bytes()
    _need(_sum(raw) == expected, f"SHA-256 mismatch: {path.name}")
    return raw


def _model_name(family, seed):
    return ("lgb-{}.txt" if family == "lightgbm" else "xgb-{}.ubj").format(seed)


def _names():
    return tuple("evaluation_" + h + "/" + n for h in HEADS
                 for n in ("head.json", *(_model_name(f, s) for f in FAMILIES for s in SEEDS)))


def _check_contract(r):
    i = r["identity"]
    spec = i["recipe"]
    expected_heads = [[m, t] for m, t in HEADS.values()]
    _need(i["arm"] == ARM == spec["name"] and i["window"] == "freeze"
          and i["smoke"] is False and i["heads"] == expected_heads
          and spec["heads"] == expected_heads and i["seeds"] == list(SEEDS) == spec["seeds"]
          and i["priors"] == PRIORS == spec["priors"] and spec["card_override"] is None
          and spec["margin_sharpe_clip"] == [-3., 3.] and spec["missing"] == "v4.native_missing.v1"
          and len(i["columns"]) == len(set(i["columns"])) == 39
          and i["columns"] == spec["features"] and i["source_schema"] == "v4_t20_replay_v3_strict7"
          and r["training_on_stress"] is False and r["physical_fits"] == 20 and r["merge_fits"] == 0,
          "not the signed frozen Slim39F two-head/five-seed recipe")
    fold_spec = [[x["markets"], x["months"]] for x in r["folds"]]
    _need(fold_spec == expected_heads and all(
        f["part"] == "evaluation" and f["cut"] == i["freeze"]
        and f["latest"] < f["cut"] and f["rows"] > 0
        and f["train_seasons"] and not set(TRAIN_ONLY).intersection(f["train_seasons"])
        for f in r["folds"]), "training fold/freeze identity invalid")
    _need(set(_names()) <= r["files"].keys(), "missing frozen model roles")
    return i


def _json(raw):
    return json.dumps(raw, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def seal_slim39(cells, destination, expected_grid_sha):
    """Export existing signed weights only. Never touch a release pointer or overwrite a package."""
    cells, destination = Path(cells), Path(destination)
    _need(not destination.exists(), "destination already exists; no overwrite")
    grid = json.loads(_signed(cells / "evaluation_grid" / "receipt.json", expected_grid_sha))
    _need(grid["identity"]["smoke"] is False and not grid["identity"]["pressure_for_selection"],
          "not an independent development evaluation grid")
    freeze_sha = grid["identity"]["cells"][ARM + "/freeze"]
    source = cells / ARM / "freeze"
    raw = _signed(source / "receipt.json", freeze_sha)
    receipt = json.loads(raw)
    ident = _check_contract(receipt)
    manifest = {"schema": SCHEMA, "release_state": "candidate_only", "grid_sha256": expected_grid_sha,
                "freeze_receipt_sha256": freeze_sha, "features": ident["columns"],
                "assets": {n: receipt["files"][n] for n in _names()}}
    canonical = _json(manifest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".slim39-") as temp:
        staged = Path(temp) / "candidate"
        staged.mkdir()
        for name, digest in manifest["assets"].items():
            output = staged / name
            output.parent.mkdir(exist_ok=True)
            output.write_bytes(_signed(source / name, digest))
        (staged / "freeze_receipt.json").write_bytes(raw)
        (staged / "manifest.json").write_bytes(canonical)
        _need(not destination.exists(), "destination exists")
        staged.rename(destination)
    return _sum(canonical)


@dataclass(frozen=True)
class Slim39Bundle:
    features: tuple
    manifest_sha256: str
    heads: dict


def load_slim39(package, expected_manifest_sha):
    """Verify the caller's independent pin and every source role BEFORE deserializing those bytes."""
    import lightgbm as lgb
    import xgboost as xgb

    package = Path(package)
    _need(not package.is_symlink() and package.is_dir(), "invalid package")
    m = json.loads(_signed(package / "manifest.json", expected_manifest_sha))
    _need(m["schema"] == SCHEMA and m["release_state"] == "candidate_only", "wrong package role")
    receipt = json.loads(_signed(package / "freeze_receipt.json", m["freeze_receipt_sha256"]))
    ident = _check_contract(receipt)
    _need(m["features"] == ident["columns"] and m["assets"] == {n: receipt["files"][n] for n in _names()},
          "manifest/source model disagreement")
    paths = list(package.rglob("*"))
    _need(not any(p.is_symlink() for p in paths) and
          {p.relative_to(package).as_posix() for p in paths if p.is_file()} ==
          {*_names(), "manifest.json", "freeze_receipt.json"}, "undeclared or linked package asset")
    heads = {}
    for h in HEADS:
        prefix = f"evaluation_{h}/"
        def asset(name):
            rel = prefix + name
            return _signed(package / rel, m["assets"][rel])
        meta = json.loads(asset("head.json"))
        _need(meta["arm"] == ARM and meta["cols"] == m["features"] and meta["seeds"] == list(SEEDS)
              and meta["families"] == list(FAMILIES) and meta["priors"] == PRIORS,
              "wrong trained head")
        trees = []
        for family in FAMILIES:
            for seed in SEEDS:
                blob = asset(_model_name(family, seed))
                if family == "lightgbm":
                    model = lgb.Booster(model_str=blob.decode("utf8"))
                    cols = model.feature_name()
                else:
                    model = xgb.Booster(params={"nthread": 1})
                    model.load_model(bytearray(blob))
                    model.set_param({"nthread": 1, "device": "cpu"})
                    cols = model.feature_names
                _need(cols == m["features"], "weights/feature order mismatch")
                trees.append((family, model))
        heads[h] = (meta["hist"], tuple(trees))
    return Slim39Bundle(tuple(m["features"]), expected_manifest_sha, heads)


def _margins(priors, masks, hist):
    legal = (masks[:, None] & (1 << np.arange(5))) != 0
    uni = legal / legal.sum(1, keepdims=True)
    theory = np.array(priors, dtype=np.float64, copy=True)
    _need(not np.isinf(theory).any(), "infinite market prior")
    absent = ~np.isfinite(theory).all(1)
    theory[absent] = uni[absent]
    historical = uni.copy()
    for key in np.unique(masks):
        if str(key) in hist:
            historical[masks == key] = hist[str(key)]
    def normalize(a):
        p = np.where(legal, a, 0.)
        den = p.sum(1, keepdims=True)
        _need(np.isfinite(p).all() and (p >= 0).all() and (den > 0).all(), "invalid prior mass")
        return np.log(np.maximum(p / den, 1e-35))
    return legal, normalize(theory), normalize(historical)


def score_slim39(rows, bundle):
    """Score an enriched paired-contract frame. Preserves input row order/index, uses no outcome fields."""
    import xgboost as xgb
    _need(len(bundle.features) == 39 and len(set(bundle.features)) == 39, "expected 39F bundle")
    _need(rows.columns.is_unique, "ambiguous input schema")
    required = {*bundle.features, *PRIOR, "mcat", "kind", "side", "line", "is_star"}
    _need(required <= set(rows), "missing model input(s): " + ",".join(sorted(required - set(rows))))
    _need(rows.mcat.isin(("goal", "corner", "card")).all(), "unknown market")
    masks = five_state_geometry(rows)[2]
    if "legal_mask" in rows:
        _need(np.array_equal(masks, rows.legal_mask.to_numpy()), "geometry/declared legal mask mismatch")
    result = np.empty((len(rows), 5), dtype=np.float64)
    for name, (markets, _) in HEADS.items():
        pos = np.flatnonzero(rows.mcat.isin(markets))
        if not len(pos):
            continue
        f = rows.iloc[pos]
        x = matrix(f, list(bundle.features), {"margin_sharpe_clip": [-3., 3.]})
        _need(not np.isinf(x).any(), "infinite feature")
        hist, trees = bundle.heads[name]
        legal, m_theory, m_hist = _margins(f.loc[:, list(PRIOR)], masks[pos], hist)
        dm = xgb.DMatrix(x, base_margin=m_hist, feature_names=list(bundle.features), nthread=1)
        probabilities = []
        for family, tree in trees:
            raw = (tree.predict(x, raw_score=True, num_threads=1) + m_theory
                   if family == "lightgbm" else tree.predict(dm, output_margin=True))
            prob = np.where(legal, softmax(np.asarray(raw, dtype=np.float64), axis=1), 0.)
            den = prob.sum(axis=1, keepdims=True)
            _need(np.isfinite(den).all() and (den > 0).all(), "invalid model probability")
            probabilities.append(prob / den)
        result[pos] = np.mean(probabilities, axis=0)
    return result


def main():
    p = argparse.ArgumentParser(description="Seal frozen Wave B Slim39F model candidate (zero fits).")
    p.add_argument("--cells", type=Path, required=True)
    p.add_argument("--destination", type=Path, required=True)
    p.add_argument("--expected-grid-sha", required=True)
    opts = p.parse_args()
    print(seal_slim39(opts.cells, opts.destination, opts.expected_grid_sha), flush=True)


if __name__ == "__main__":
    main()
