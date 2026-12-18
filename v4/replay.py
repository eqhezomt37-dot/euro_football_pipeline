"""Read-only adapter to existing V3.5 RawOOFStore, selector and evaluation.

No parallel model implementation, no DB access, no fit, no deployment. Private
legacy entrypoints are intentionally confined here until parity migration.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from v4.contracts import DEV, REFERENCE, Arm, assert_anchor, digest_file, digest_json

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

from scripts import eval_benchmark as eb
from model.core.raw_oof_store import RawOOFStore
from model.core.selector import (
    SelectorPolicy, bet_keys, select_official_picks, select_official_variants,
)
from model.pipelines.paths import baseline_oof_paths
from model.pipelines.predict_daily import _is_derived_corner_mask
from core.picks_common import split_daily_tiers


def _arm_metadata(meta, arm: Arm, family_weights=None):
    out = deepcopy(meta)
    for comp in out["components"]:
        if family_weights is not None:
            comp["family_weights"] = dict(family_weights)
        if arm.views is not None:
            if not set(arm.views).issubset(comp["views"]):
                raise ValueError(f"{arm.id}: missing requested views")
            comp["views"] = list(arm.views)
        if arm.families is not None:
            fw = comp["family_weights"]
            if not set(arm.families).issubset(fw):
                raise ValueError(f"{arm.id}: missing requested families")
            comp["family_weights"] = {f: w for f, w in fw.items() if f in arm.families}
            if not any(w > 0 for w in comp["family_weights"].values()):
                raise ValueError(f"{arm.id}: zero retained family weights")
    return out


def _finite(frame, columns):
    for c in columns:
        if c not in frame or not np.isfinite(pd.to_numeric(frame[c], errors="coerce")).all():
            raise ValueError(f"missing or nonfinite {c}; cannot turn missing values into pushes")


def _keys(frame):
    keys = sorted(bet_keys(frame).tolist())
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate selected contract keys")
    return keys


def _key_hash(keys):
    return sha256("\n".join(keys).encode("utf-8")).hexdigest()


def _track_paths(track, asset_root):
    if track == "early":
        oof_dir, name, dataset = baseline_oof_paths(track, asset_root)
        return oof_dir, name, dataset, 0.30
    if track == "live_j1":
        oof_dir, name, dataset = baseline_oof_paths(track, asset_root)
        return oof_dir, name, dataset, 0.15
    raise ValueError("unsupported track")


def load_scores(track, arms, expected_windows, asset_root=ROOT, family_weights=None):
    oof_dir, model_name, dataset, gamma = _track_paths(track, asset_root)
    store = RawOOFStore(oof_dir)
    windows = store.list_windows(model_name)
    if len(windows) != expected_windows:
        raise ValueError(f"{track}: expected {expected_windows} windows, found {len(windows)}")
    ds_sha = digest_file(dataset)
    frames, receipts = [], []
    identity = None
    aa_error = 0.0
    for i, window in enumerate(windows, 1):
        obj = store.load_window_raw(model_name, window)
        meta, valid, cal = obj["metadata"], obj["valid_raw"], obj["cal_tail_raw"]
        pair = (meta.get("data_snapshot_sha"), meta.get("protocol_sha"))
        if not all(pair) or (identity is not None and identity != pair):
            raise ValueError("mixed or missing snapshot/protocol")
        identity = pair
        if not meta.get("train_cutoff_utc") or cal.empty or not meta.get("components"):
            raise ValueError("missing calibration or training receipt")
        frame = valid.loc[:, [c for c in valid.columns if not c.startswith("comp__")]].copy()
        frame["window_id"] = window
        for arm in arms:
            # Recompute reference scales on the original calibration tail after any ablation.
            raw, penalty = eb._zpen_parts(
                valid, cal, _arm_metadata(meta, arm, family_weights), track)
            frame[f"raw_{arm.id}"] = raw
            frame[f"score_{arm.id}"] = raw - gamma * penalty
        direct = store._replay_frame(valid, cal, meta, family_weights=None, views=None,
                                     families=None, zpen_gamma=gamma, mkt_zcal=False,
                                     component_weights=None)
        # 原生 OOF A/A 始终验证 metadata 中的 F0 配方，与轨道生产权重无关。
        native_raw, native_penalty = eb._zpen_parts(valid, cal, meta, track)
        native_score = native_raw - gamma * native_penalty
        err = float(np.max(np.abs(direct - native_score))) if len(valid) else 0.0
        if not np.isfinite(err) or err > 1e-12:
            raise ValueError(f"{track}/{window}: native replay A/A failed: {err}")
        aa_error = max(aa_error, err)
        receipts.append({"window": window, "valid_sha256": meta["valid_raw_sha256"],
                         "cal_sha256": meta["cal_tail_raw_sha256"], "valid_rows": len(valid),
                         "cal_rows": len(cal), "train_cutoff_utc": meta["train_cutoff_utc"],
                         "native_score_max_abs_error": err})
        frames.append(frame)
        print(f"{track}: {i}/{len(windows)} {window}", flush=True)
    out = pd.concat(frames, ignore_index=True)
    out["match_id"] = pd.to_numeric(out["match_id"], errors="raise").astype("int64")
    ds = pd.read_parquet(dataset, columns=["match_id", "team_played_min", "league"], use_threads=False)
    if digest_file(dataset) != ds_sha:
        raise ValueError("dataset changed during replay")
    ds["match_id"] = pd.to_numeric(ds["match_id"], errors="raise").astype("int64")
    ds = ds.drop_duplicates()
    if ds["match_id"].duplicated().any():
        raise ValueError("inconsistent match metadata")
    out = out.merge(ds, how="left", on="match_id", validate="many_to_one")
    if out[["team_played_min", "league"]].isna().any().any():
        raise ValueError("missing match metadata")
    out["round_no"] = pd.to_numeric(out["team_played_min"], errors="raise") + 1
    kickoff = pd.to_datetime(out["kickoff_utc"], utc=True, format="mixed", errors="raise")
    if kickoff.isna().any():
        raise ValueError("missing kickoff")
    day = (kickoff.dt.tz_convert("Asia/Shanghai") - pd.Timedelta(hours=12)).dt.normalize()
    out["sales_day"] = day.dt.strftime("%Y-%m-%d")
    iso = day.dt.isocalendar()
    out["sales_week"] = iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)
    return out, {"model_name": model_name, "dataset_sha256": ds_sha,
                 "data_snapshot_sha": identity[0], "protocol_sha": identity[1],
                 "windows": receipts, "native_score_max_abs_error": aa_error,
                 "asof_status": "LEGACY_PROOF_INCOMPLETE",
                 "fit_count": 0}


def _eligibility(out, active, track):
    required = ("match_id", "pair_id", "market", "market_key", "mcat", "kind",
                "is_half", "is_star", "price_origin", "line", "side_tag",
                "hk_odds", "unit", "season", "round_no", "kickoff_utc", "sales_day")
    missing = set(required) - set(out)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if active.get("card_drift_breaker_threshold") is not None:
        raise ValueError("unsupported active drift breaker")
    if active.get("pool") != "all_20" or active.get("min_hk") != 0.76 or active.get("min_season_round") != 5:
        raise ValueError("frozen baseline eligibility changed")
    r5 = eb._r5_pool(out, active)
    weeks, season_weeks, matches = eb._week_context(r5)
    _finite(r5, ("hk_odds",))
    base = r5.loc[r5["hk_odds"].ge(active["min_hk"])].copy()
    _finite(base, ("unit", "line", "round_no"))
    if not base["unit"].isin((-1, -0.5, 0, 0.5, 1)).all():
        raise ValueError("invalid settlement states")
    if base[["market_key", "market", "side_tag", "season", "price_origin"]].isna().any().any():
        raise ValueError("missing contract metadata")
    if not base["price_origin"].isin(("observed", "model_derived")).all():
        raise ValueError("unrecognized quote origin")
    if not base["season"].astype(str).isin((*DEV, REFERENCE)).all():
        raise ValueError("unexpected season")
    product = base
    if track == "early" and active["early_drop_derived_corner"]:
        product = base.loc[~_is_derived_corner_mask(base)].copy()
    return base, product, weeks, season_weeks, matches


def _selection_policy(active, track):
    regular, _ = eb._track_baseline_config(track, active)
    floors = eb._track_market_regular_thresholds(track, active)
    watch = frozenset(active["watchlist_only_markets"])
    return SelectorPolicy.from_config(active, watchlist=watch,
                                      regular_threshold=regular, market_regular_thresholds=floors)


def _legacy_parity(product, active, track, policy):
    champ = select_official_picks(product, score_col="score_champion", policy=policy, prepared=True)
    formal = product.loc[~product["market"].isin(policy.watchlist)].copy()
    thresholds = dict(active["thresholds"])
    thresholds["regular"] = policy.regular_threshold
    legacy, _, _ = split_daily_tiers(
        formal, score_col="score_champion", thresholds=thresholds,
        match_cap=policy.match_cap, watchlist_top_n=active["daily_watchlist_top_n"],
        market_regular_thresholds=policy.market_regular_thresholds,
    )
    if _keys(champ) != _keys(legacy):
        raise ValueError("selector vs legacy tier entrypoint contract-key A/A failed")
    return champ


def _rank_ic(frame, score):
    if len(frame) < 2 or frame[score].nunique() < 2 or frame["unit"].nunique() < 2:
        return None
    x = float(spearmanr(frame[score], frame["unit"]).statistic)
    return x if np.isfinite(x) else None


def screen(track, arms, plan, active, *, asset_root=ROOT):
    started = perf_counter()
    track_weights = plan.get("tracks", {}).get(track, {}).get("family_weights")
    out, receipt = load_scores(track, arms, plan["expected_windows"], asset_root=asset_root,
                               family_weights=track_weights)
    base, product, weeks, season_weeks, matches = _eligibility(out, active, track)
    for arm in arms:
        _finite(base, (f"raw_{arm.id}", f"score_{arm.id}"))
    policy = _selection_policy(active, track)
    champion = _legacy_parity(product, active, track, policy)
    anchor = eb.evaluate(champion, weeks, season_weeks)
    assert_anchor(anchor, plan["anchors"][track])
    budgets = {s: int(champion["season"].astype(str).eq(s).sum()) for s in (*DEV, REFERENCE)}
    top_policy = SelectorPolicy(pool=policy.pool, min_season_round=policy.min_season_round,
                                min_hk=policy.min_hk, match_cap=policy.match_cap)
    all_results = []
    akeys = set(_keys(champion))
    for arm in arms:
        raw_col, score_col = f"raw_{arm.id}", f"score_{arm.id}"
        picks = select_official_picks(product, score_col=score_col, policy=policy, prepared=True)
        bare = select_official_variants(
            base, [(arm.id, raw_col, frozenset())], policy=top_policy, prepared=True,
            topk_by_season=budgets,
        )[arm.id]
        if any(int(bare["season"].astype(str).eq(s).sum()) != k for s, k in budgets.items()):
            raise ValueError(f"{arm.id}: equal coverage unavailable")
        bkeys = set(_keys(picks))
        dev_picks = picks.loc[picks["season"].astype(str).isin(DEV)]
        dev_keys = sorted(bet_keys(dev_picks).tolist())
        common, added, removed = akeys & bkeys, bkeys - akeys, akeys - bkeys
        dev = base.loc[base["season"].astype(str).isin(DEV)]
        result = {"arm": arm.id,
                  "views": arm.views, "families": arm.families,
                  "bare_equal_k": eb.evaluate(bare, weeks, season_weeks),
                  "dev_rank_ic": _rank_ic(dev, raw_col),
                  "rank_ic_by_season": {s: _rank_ic(base.loc[base["season"].astype(str).eq(s)], raw_col)
                                        for s in (*DEV, REFERENCE)},
                  "old_policy_diagnostic": eb.evaluate(picks, weeks, season_weeks),
                  "contract_key_sha256": _key_hash(sorted(bkeys)),
                  "dev_contract_key_sha256": _key_hash(dev_keys),
                  "cnr_all_seasons": {"common": len(common), "added": len(added), "removed": len(removed)},
                  "cnr_added": eb.evaluate(picks.loc[bet_keys(picks).isin(added)], weeks, season_weeks),
                  "cnr_removed": eb.evaluate(champion.loc[bet_keys(champion).isin(removed)], weeks, season_weeks)}
        all_results.append(result)
    return {"track": track, "status": "SCREEN_ONLY_NOT_PROMOTABLE",
            "elapsed_seconds": round(perf_counter() - started, 3),
            "anchor": anchor, "anchor_key_sha256": _key_hash(sorted(akeys)),
            "anchor_dev_key_sha256": _key_hash(sorted(
                bet_keys(champion.loc[champion["season"].astype(str).isin(DEV)]).tolist())),
            "selector_entrypoint_key_parity": True,
            "equal_k_by_season": budgets, "eligible_matches": matches,
            "receipts": receipt, "arms": all_results,
            "limitations": ["not independent live trace A/A", "legacy as-of proof incomplete",
                            "no nested policy adaptation or confirmatory CI",
                            "no probability proper scores", "no measured training speed",
                            "reference season already exposed; never use to select arms",
                            "no production verdict"]}
