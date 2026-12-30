"""Opt-in V4 native-missing contract. Existing V3.4 and frozen V4 releases never call this module."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from model.features.v3_common import LIVE_XI_FEATURES

NATIVE_NULLS = "v4.native_missing.v1"
TAG = "feature_missing_contract"


@lru_cache(maxsize=2)
def feature_columns(track):
    import yaml

    if track not in ("early", "live"):
        raise ValueError("unknown V4 track")
    cfg = Path(__file__).resolve().parents[2] / "configs/research_base_v1.yaml"
    return tuple(yaml.safe_load(cfg.read_bytes())["tracks"]["big5_" + track]["full_features"])


def require_generation(actual):
    if actual != NATIVE_NULLS:
        raise ValueError("missing or incompatible feature_missing_contract; frozen weights require their original input")


def finish_rows(rows, track):
    """Only call on fresh output of the authorised builders, never to convert a legacy parquet."""
    cols = feature_columns(track)
    if rows.empty:
        return rows.assign(**{TAG: NATIVE_NULLS})
    required = set(cols) | {"referee_valid", "mcat", "has_pitch_mask", "has_ev11_mask"}
    if track == "live":
        required.add("has_live_xi_mask")
    missing = required - set(rows)
    if missing:
        raise ValueError(f"missing feature/source columns: {sorted(missing)}")
    out = rows.copy()
    if TAG in out and not out[TAG].eq(NATIVE_NULLS).all():
        raise ValueError("mixed null generations")
    for col in ("has_pitch_mask", "has_ev11_mask", *(("has_live_xi_mask",) if track == "live" else ())):
        if not out[col].isin([0, 1]).all():
            raise ValueError(f"invalid source availability mask: {col}")
    ref = out["referee_valid"].astype(str).str.lower()
    if not ref.isin(["true", "false", "1", "0"]).all():
        raise ValueError("invalid referee_valid")
    no_ref = ref.isin(["false", "0"])
    out.loc[no_ref, ["ref_cards_bayes", "ref_cards_r5", "ref_home_bias_dir", "ref_fouls_bayes", "ref_mkt_unit"]] = np.nan
    no_card = out["mcat"].ne("card")
    out.loc[no_ref & ~no_card, ["card_ref_inter", "card_clash_edge"]] = np.nan
    out.loc[no_card, ["card_ref_inter", "card_clash_edge"]] = 0.0  # inapplicable, not an unknown official
    out.loc[out["has_pitch_mask"].eq(0), ["xg_edge_all", "luck_overperf"]] = np.nan
    if track == "live":
        out.loc[out["has_live_xi_mask"].eq(0), list(LIVE_XI_FEATURES[:-1])] = np.nan
    # has_ev11_mask=0 is *not* a blanket null: those named features include specified league priors and the actual line.
    if np.isinf(out.loc[:, list(cols)].to_numpy(dtype=float)).any():
        raise ValueError("infinite predictor")
    out[TAG] = NATIVE_NULLS
    return out


def complete_xi(xi):
    """An 8-player partial archive and a one-sided record are not a confirmed starting XI."""
    return bool(xi) and all(len((xi.get(side) or {}).get("starters") or ()) == 11
                            and len({str(x).strip() for x in xi[side]["starters"] if x is not None and str(x).strip()}) == 11
                            for side in ("home", "away"))


def supported_coach(records, ko, cutoff, league):
    from model.features.v2_loaders import coach_cutoff_day, select_active_coach_asof
    strict = select_active_coach_asof(records, coach_cutoff_day(ko,cutoff,league))
    inclusive = {cid for cid,_,s,e in records if s <= str(ko)[:10] <= e}
    return strict if strict and inclusive == {strict} else ""


def _source_checks(rows, matches, db_path, cutoff, track):
    """Keep signed V3.4/old V4 source untouched; admit its values only if supported at this decision clock."""
    from collections import defaultdict
    from contextlib import closing
    from model.features import v2_prematch as live
    from model.features.v2_loaders import _strict_utc
    from model.features.build_big5_v2 import open_readonly_db

    cutoff = _strict_utc(cutoff)
    if not live.FIFA_CSV.is_file():
        raise FileNotFoundError(live.FIFA_CSV)
    teams = {(m["league"], str(m[side])) for m in matches for side in ("home", "away")}
    aliases = {(lg, name): (live.translate_name(name, league=lg) or name) for lg, name in teams}
    by_name = {(lg, value) for (lg, _), value in aliases.items()}
    cal = defaultdict(set)
    windows = live._load_fifa_windows({live.loose_key(n) for _, n in teams if live.loose_key(n)},
                                      {n for _, n in by_name}, live.FIFA_CSV, calendar=cal)
    with closing(open_readonly_db(db_path)) as db:
        clubs = defaultdict(set)
        leagues = {lg for lg, _ in teams}
        for cid, name, lgs in db.execute("SELECT tm_club_id,club_name,leagues FROM tm_clubs"):
            for lg in leagues:
                if lgs and lg not in str(lgs): continue
                can = live.translate_name(str(name), league=lg) or str(name)
                if (lg, can) in by_name: clubs[(lg, can)].add(str(cid))
        tenures = defaultdict(list)
        # One small table, a few rows per known club; only query this batch's clubs.
        for cid in {cid for ids in clubs.values() for cid in ids}:
            for co, start, end in db.execute("SELECT coach_id,start_date,end_date FROM tm_coach_tenures WHERE tm_club_id=?",(cid,)):
                tenures[cid].append((str(co or ""), "", str(start or ""), str(end or "9999-12-31")))
    rows = rows.copy()
    for m in matches:
        match_rows = rows.match_id.astype(str).eq(str(m["match_id"]))
        if not match_rows.any(): continue
        ko = live._parse_iso_dt(str(m["kickoff_utc"]))
        if ko is None or cutoff >= ko: raise ValueError("invalid V4 decision clock")
        ss = live._infer_season_norm(ko)
        if not cal.get(ss):
            rows.loc[match_rows, ["fifa_callups_dir","fifa_starters_dir","fifa_longhaul_dir","fifa_mins_dir"]] = np.nan
        if track == "early": continue  # the strict Early builder already checks the two sides at 19:00
        lg = m["league"]
        for side in ("home", "away"):
            name = aliases[(lg, str(m[side]))]
            # A failed time/active-team guard must not become a plausible zero.
            live._fifa_window_features(windows, name, ss, ko, cutoff, season_window_ends=cal[ss])
            ids = clubs[(lg, name)]
            records = tenures[next(iter(ids))] if len(ids)==1 else []
            if not supported_coach(records, ko, cutoff, lg):
                rows.loc[match_rows, ["new_coach_w5_dir","continuity_w_dir"]] = np.nan
        ok = live._has_confirmed_xi(m) and all(
            len(live._normalize_xi_input(m.get(side+"_xi"),m.get(side+"_gk"))[0]) == 11 for side in ("home","away"))
        if not ok: rows.loc[match_rows,"has_live_xi_mask"] = 0
    return rows


def build_online(matches, *, verified_model_metadata, track, **kwargs):
    """Future signed model must opt in; never select an imputation rule by inspecting scores or values."""
    from model.features.v2_prematch import build_v2_prematch_rows

    require_generation(verified_model_metadata.get(TAG) if isinstance(verified_model_metadata, dict) else None)
    rows = build_v2_prematch_rows(matches, track=track, feature_version="v3", kappa_profile="poisson",
                                 strict_early_1900=track == "early", strict_v4_quotes=True, **kwargs)
    if not rows.empty:
        from model.features.build_big5_v2 import DB
        rows = _source_checks(rows, matches, kwargs.get("db_path", DB), kwargs.get("as_of_utc"), track)
    return finish_rows(rows, track)
