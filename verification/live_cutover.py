"""Offline and opt-in Live cutover: verified inference bytes + one selector. No publisher or training."""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd

from prediction.frozen_live_heads import SEEDS, UNIT, PRIOR, predict
from products.policy import _FIVE_P, select_v4_online
from products.settlement import five_state_geometry
from verification.v4_inference_bundle import _verified, _valid_f14, _validate_built_frame


def _time(v):
    t = pd.Timestamp(v)
    if pd.isna(t) or t.tz is None:
        raise ValueError("explicit timezone required")
    return t.tz_convert("UTC")

CONFIG = Path(__file__).resolve().parents[1] / "configs/v4_big5_live_frozen_cutover.json"
LEGACY_SCHEMA = "ed9d32191043b758ff4095827ec6e4bae999a5fd1f71060aa7ec16f84d291040"
SOURCE = "12a9c9f25ad33ea858d79a422749d9d540e0cd841fb06917f768d78c80ccaf3b"
CUTOFF = pd.Timestamp("2026-07-01T00:00Z")
PREFIX = "v4.big5_live.cutover."
D = Path("v4_cards_catchup/dual_31w_devonly_v2/frozen_d")
C = Path("v4_cards_catchup/full_template_v34_v4_v1/frozen_card")
F = Path("m3_strategy_conv/track_f/candidate_live")


EARLY_PREFIX = "v4.big5_early.cutover."
EARLY_CONFIG = CONFIG.with_name("v4_big5_early_frozen_cutover.json")
EARLY_SOURCE = "4c13f4ca6871c604a354c113778c3aaaea5e716fb592bd7cf7971af297e663de"


def early_config():
    return json.loads(EARLY_CONFIG.read_bytes())


def recipe(lane="live", manifest_sha=None):
    if lane not in ("early","live"):
        raise ValueError("invalid cutover lane")
    obj = json.loads((CONFIG if lane=="live" else EARLY_CONFIG).read_bytes())
    if lane=="early":
        if not isinstance(manifest_sha,str) or len(manifest_sha)!=64 or any(c not in "0123456789abcdef" for c in manifest_sha):
            raise ValueError("explicit Early frozen manifest SHA required")
        obj["manifest_sha256"] = manifest_sha
    code = {n: sha256((CONFIG.parents[1]/n).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for n in (
        "products/policy.py","prediction/frozen_live_heads.py","verification/live_cutover.py","code/app/v4_cutover_wave.py")}
    digest = sha256(json.dumps([obj,code], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if lane=="early":
        return EARLY_PREFIX + manifest_sha + "." + digest, obj
    return PREFIX + digest, obj


def assets(root, expected_release):
    root = Path(root)
    if expected_release.startswith(EARLY_PREFIX):
        return early_assets(root, expected_release)
    identity, cfg = recipe()
    if identity != expected_release:
        raise ValueError("unknown or changed live cutover release")
    # AGY staged the verified files under v4_prod/big5_live_v4; keep explicit research layout for old dry runs.
    packaged = root/"big5_live_v4" if (root/"big5_live_v4").is_dir() else root
    if (packaged/"dual"/"manifest.json").is_file():
        dual_dir,card_dir,f14_dir=packaged/"dual",packaged/"card",packaged
    else:
        dual_dir,card_dir,f14_dir=root/D,root/C,root/F
    d = json.loads(_verified(dual_dir/"manifest.json", cfg["dual_manifest"]))
    c = json.loads(_verified(card_dir/"manifest.json", cfg["card_manifest"]))
    schema = json.loads(_verified(f14_dir/"model_manifest.json", LEGACY_SCHEMA))["frozen_learned_assets"]
    f14 = _verified(f14_dir/"f14_dev_frozen_20260701.json", cfg["f14_sha256"])
    _valid_f14(f14, schema["feature_generators"]["F14"]["fit_cutoff_utc"])
    cols = d["features"]
    if not (d["fit_count"] == 10 and d["identity"]["seeds"] == list(SEEDS)
            and d["identity"]["dev_sha"] == c["dev_sha"] == SOURCE
            and d["exposure_rows"] == c["exposure_rows"] == 0
            and c["arm"] == "C_resid_reg_xgb" and len(set(cols)) == len(cols) == 54
            and cols == c["features"] == [v[0] for v in schema["feature_schema"]]
            and _time(d["fit_cutoff"]) == _time(c["fit_cutoff_exclusive"]) == CUTOFF
            and max(_time(d["max_ready"]), _time(c["max_ready"])) < CUTOFF):
        raise ValueError("weights, feature order, coverage or fit boundary mismatch")
    names = {n+str(s) for n in ("b04b_lgbm_seed_", "b04c_xgb_seed_") for s in SEEDS} | {"prior.json"}
    if set(d["sha256"]) != names or set(c["sha256"]) != {"prior.npz", "xgb.json"}:
        raise ValueError("incomplete frozen heads")
    def read(folder, m):
        return {name: _verified(folder/name, sig) for name, sig in m["sha256"].items()}
    return dict(release=identity, columns=cols, schema=schema, f14=f14, cfg=cfg,
                dual=read(dual_dir,d), card=read(card_dir,c))


def early_assets(root, expected_release, *, smoke=False):
    root = Path(root)
    folder = root/"big5_early_v4" if (root/"big5_early_v4").is_dir() else root
    manifest = expected_release.removeprefix(EARLY_PREFIX).split(".",1)[0]
    identity,cfg = recipe("early",manifest)
    if expected_release != identity:
        raise ValueError("Early recipe or manifest pin mismatch")
    d = json.loads(_verified(folder/"MANIFEST.json",manifest))
    want_seeds = (42,) if smoke else SEEDS
    if not (d["schema"]=="early43f_frozen_v1" and d["smoke"] is smoke and d["seeds"]==list(want_seeds)
            and d["data_sha256"]==EARLY_SOURCE and d["research_config"]==cfg["research_config"]
            and d["features"]==cfg["features"] and len(set(d["features"]))==43
            and d["exposure_rows"]==0 and d["fit_count"]==2*len(want_seeds)
            and d["full_dev_rows"]==182056 and (smoke or d["rows"]==182056)
            and _time(d["fit_cutoff"])==CUTOFF and _time(d["max_ready"])<CUTOFF
            and d["parity_max_abs"]<=1e-12 and d["illegal_mass"]==0):
        raise ValueError("invalid Early frozen pack")
    names={prefix+str(seed) for prefix in ("b04b_lgbm_seed_","b04c_xgb_seed_") for seed in want_seeds}|{"prior.json"}
    if set(d["sha256"])!=names:
        raise ValueError("missing Early frozen member")
    dual={n:_verified(folder/"dual"/n,h) for n,h in d["sha256"].items()}
    schema={"feature_schema":[[c,"float64"] for c in cfg["features"]],"missing_and_cold_start":{"missing":"native_nan"}}
    return dict(release=identity,columns=cfg["features"],schema=schema,f14=None,cfg=cfg,dual=dual,card=None,seeds=want_seeds)


def score_wave(rows, proof, bundle, at):
    """proof: independent records from recorder, keyed by immutable row identity (never derived here)."""
    at = _time(at)
    if at < CUTOFF:
        raise ValueError("model not frozen at requested decision")
    if rows.empty:
        if proof:
            raise ValueError("evidence for missing opportunity")
        return rows.copy()
    cols = bundle["columns"]
    if rows.match_id.dtype != np.int64 or rows.match_id.le(0).any() or not rows.columns.is_unique:
        raise ValueError("positive int64 fixture and unique schema required")
    _validate_built_frame(bundle["schema"], rows[cols])
    checked = set()
    for r in rows.to_dict("records"):
        early=bundle["cfg"]["selection"]["mode"]=="early_batch"
        ko=_time(r["kickoff_utc"])
        planned=(ko-pd.Timedelta(hours=4)).normalize()+pd.Timedelta(hours=11) if early else ko-pd.Timedelta(minutes=20)
        clock_ok=(planned-pd.Timedelta(minutes=5)<=at<=planned<ko) if early else at==planned
        if _time(r["decision_at"]) != at or not clock_ok or at>=ko:
            raise ValueError("not this exact lane cutoff")
        key = str(r["match_id"]) + "/" + r["opportunity_key"]
        if key in checked or key not in proof:
            raise ValueError("duplicate opportunity or missing upstream evidence")
        checked.add(key)
        evidence = proof[key]
        rounds=("team_played_min",) if bundle["cfg"]["selection"].get("min_season_round") is not None else ()
        for name in (*cols, *PRIOR, "line", "hk_odds", "market_key", "mcat", "kind", "side_tag",
                     "is_star", "price_origin", "kickoff_utc", "decision_at", *rounds):
            ob = evidence[name]
            if not isinstance(ob.get("source_id"), str) or not ob["source_id"].strip() or _time(ob["available_at"]) > at:
                raise ValueError("missing or post-cutoff observation: " + name)
            v = r[name]
            if not (pd.isna(v) and ob["value"] is None) and ob["value"] != v:
                raise ValueError("evidence value mismatch: " + name)
        if r["price_origin"] not in ("observed", "model_derived") or r["is_star"] not in (0, 1) or (
                r["price_origin"] == "model_derived") != bool(r["is_star"]):
            raise ValueError("quote origin mismatch")
        if not np.isfinite(r["hk_odds"]) or r["hk_odds"] <= 0:
            raise ValueError("invalid executable quote")
    if set(proof) != checked:
        raise ValueError("extra feature evidence")
    out = rows.copy()
    if "label_available_at" in out and out.label_available_at.notna().any():
        raise ValueError("fresh wave contains mature labels")
    out["available_at"] = at
    out["model_recipe_id"] = bundle["release"]
    out["legal_mask"] = five_state_geometry(out.assign(side=out.side_tag))[2]
    p = predict(out, cols, bundle["dual"], bundle["card"], out.legal_mask.to_numpy(), **({"seeds":bundle["seeds"]} if "seeds" in bundle else {}))
    out[list(_FIVE_P)] = p
    out["ev_unit"] = p @ UNIT
    return out


def decide(current, earlier_today, history, issued, bundle, at):
    """Replay earlier waves on their frozen inputs; refuse if a previous selection changes."""
    at = _time(at)
    start = (at - pd.Timedelta(hours=4)).normalize() + pd.Timedelta(hours=4)
    for f in (current, earlier_today, history):
        if not f.empty and ("model_recipe_id" not in f or not f.model_recipe_id.eq(bundle["release"]).all()):
            raise ValueError("nonempty input bound to a different scorer")
    if not current.empty and not current.decision_at.map(_time).eq(at).all():
        raise ValueError("current wave mismatch")
    if bundle["cfg"]["selection"]["mode"]=="early_batch" and (not earlier_today.empty or issued):
        raise ValueError("Early has a single batch; recomputation of prior issue forbidden")
    if not earlier_today.empty and not earlier_today.decision_at.map(_time).between(start, at, inclusive="left").all():
        raise ValueError("earlier ledger is not the current sales day prefix")
    candidates = pd.concat([f for f in (earlier_today, current) if not f.empty], ignore_index=True) if (
        not current.empty or not earlier_today.empty) else pd.DataFrame()
    picks, meta = select_v4_online(candidates, history=history, model_id=bundle["release"], **bundle["cfg"]["selection"])
    if not picks.empty:
        previous = [[int(r.match_id),r.opportunity_key] for r in picks.loc[picks.decision_at.lt(at)].itertuples()]
        picks = picks.loc[picks.decision_at.eq(at)].copy()
    else:
        previous = []
    if previous != issued:
        raise ValueError("published prefix differs; refusing to replace or double issue")
    return picks, meta
