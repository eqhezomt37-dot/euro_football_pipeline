from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from app import predictions
from core.settlement import effective_cards
from model.core.evaluation import evaluate_equity_and_risk
from model.core.pools import apply_execution_policy, paired_hk_odds
from model.core.raw_oof_store import combine_view_family_duals
from model.core.canonical_center import CanonicalPrefixCenterer
from model.features import v2_prematch
from model.pipelines.predict_daily import _quote_values, add_opposite_water


FAMILIES = {f"f{i}": 1.0 for i in range(6)}


def test_canonical_centerer_zeros_true_missing_but_centers_real_zero():
    """缺失特征输出严格中性零，真实零仍参与正常中心化，双边缺失保持反对称。"""
    train = pd.DataFrame([
        {"match_id": i, "league": "英超", "mcat": "goal", "kind": "total", "is_half": 0,
         "side_tag": "over", "ref_cards_bayes": value, "new_coach_w5_dir": coach,
         "fifa_callups_dir": fifa}
        for i, (value, coach, fifa) in enumerate(((2.0, 1.0, 2.0), (4.0, 1.0, 2.0), (6.0, 1.0, 2.0)), 1)
    ])
    centerer = CanonicalPrefixCenterer(cols=("ref_cards_bayes", "new_coach_w5_dir", "fifa_callups_dir")).fit(train)
    sample = pd.DataFrame([
        {"match_id": 9, "league": "英超", "mcat": "goal", "kind": "total", "is_half": 0,
         "side_tag": "over", "ref_cards_bayes": np.nan, "new_coach_w5_dir": 0.0, "fifa_callups_dir": 0.0},
        {"match_id": 9, "league": "英超", "mcat": "goal", "kind": "total", "is_half": 0,
         "side_tag": "under", "ref_cards_bayes": np.nan, "new_coach_w5_dir": 0.0, "fifa_callups_dir": 0.0},
    ])
    got = centerer.transform(sample)
    assert got["ref_cards_bayes"].tolist() == [0.0, 0.0]
    assert got["new_coach_w5_dir"].iloc[0] != 0.0
    assert got["fifa_callups_dir"].iloc[0] != 0.0
    assert got["new_coach_w5_dir"].sum() == pytest.approx(0.0)


def _score_rows(away_shift: float = 0.0) -> tuple[pd.DataFrame, dict]:
    rows = [
        ("home_ft_over", "home_ft", "over", "home", 0, 2.4),
        ("home_ft_under", "home_ft", "under", "home", 0, -2.4),
        ("home_h1_over", "home_h1", "over", "home", 1, 2.0),
        ("home_h1_under", "home_h1", "under", "home", 1, -2.0),
        ("away_ft_over", "away_ft", "over", "away", 0, 0.2 + away_shift),
        ("away_ft_under", "away_ft", "under", "away", 0, -0.2 - away_shift),
        ("away_h1_over", "away_h1", "over", "away", 1, -2.0),
        ("away_h1_under", "away_h1", "under", "away", 1, 2.0),
    ]
    frame = pd.DataFrame([{
        "match_id": "m1", "pair_id": pair_group, "mcat": "corner", "kind": "team_total",
        "is_half": half, "side_tag": side, "target_team": team,
        "market_key": f"{team}_corner_ft", "market": f"{'主队' if team == 'home' else '客队'}角球",
    } for _, pair_group, side, team, half, _ in rows])
    dual = np.array([row[-1] for row in rows], dtype=float)
    duals = {(view, family): dual.copy() for view in ("full", "half") for family in FAMILIES}
    # 覆盖不同时间视角的对偶值，半场/全场冲突是有意构造的。
    for i, row in enumerate(rows):
        if row[4] == 0:
            duals[("half", "f0")][i] = row[-1]
        else:
            duals[("full", "f0")][i] = row[-1]
    for family in FAMILIES:
        for view in ("full", "half"):
            if family != "f0":
                duals[(view, family)] = duals[(view, "f0")].copy()
    return frame, duals


def test_zpen_team_identity_and_score_bundle_components():
    frame, duals = _score_rows()
    refs = {"view_family_sd": {f"{view}|{family}": 1.0 for view in ("full", "half") for family in FAMILIES},
            "zpen_grp_sd": {("corner", "team_total", half): 1.0 for half in (0, 1)}}
    first = combine_view_family_duals(frame, duals, ("full", "half"), FAMILIES, refs, .3, return_bundle=True)
    changed_frame, changed_duals = _score_rows(away_shift=1.8)
    second = combine_view_family_duals(changed_frame, changed_duals, ("full", "half"), FAMILIES, refs, .3,
                                       return_bundle=True)
    assert first["score_policy"][0] == pytest.approx(2.28)
    assert first["score_policy"][0] == pytest.approx(second["score_policy"][0])
    assert np.allclose(first["family_std"], 0.0)
    assert first["penalty_even"][0] > 0
    assert {"score_raw_odd", "peer_score_scaled", "peer_conflict_penalty", "score_post_odd",
            "penalty_even", "family_std", "score_policy"}.issubset(first)


def test_zpen_skips_unresolved_team_total_identity_with_reason():
    frame = pd.DataFrame({"match_id": ["m", "m"], "mcat": ["corner"] * 2,
                          "kind": ["team_total"] * 2, "is_half": [0, 1],
                          "side_tag": ["over"] * 2, "score": [2.0, -2.0]})
    from model.core.postprocess import apply_zpen
    with pytest.warns(RuntimeWarning, match="缺少主客身份"):
        bundle = apply_zpen(frame, "score", return_bundle=True)
    assert np.array_equal(bundle["score_policy"], frame["score"].to_numpy())
    assert set(bundle["skip_reason"]) == {"team_total_identity_unresolved"}


@pytest.mark.parametrize("value,expected", [(.9, .9), ({"hk": .9}, .9), ({"hk_odds": .8}, .8), ({"odds": .7}, .7)])
def test_quote_hk_returns_scalar_and_supported_dicts(value, expected):
    assert v2_prematch._quote_hk(value) == expected


def test_derived_quote_is_never_official_by_default_and_peer_nan_stays_unknown():
    frame = pd.DataFrame({"line": [2.5], "hk_odds": [.9], "is_star": [1], "price_origin": ["model_derived"],
                          "kind": ["team_total"], "pool_tag": ["Derived_Star"]})
    result = apply_execution_policy(frame, min_hk=None)
    assert result.loc[0, "quote_basis"] == "derived_research"
    assert result.loc[0, "decision_type"] == "watchlist_only"
    assert result.loc[0, "stake_units"] == 0
    pair = pd.DataFrame({"pair_id": ["p", "p"], "market_key": ["goal_line", "goal_line"],
                         "kind": ["total", "total"], "is_half": [0, 0], "line": [2.5, 2.5],
                         "side_tag": ["over", "under"], "hk_odds": [.9, np.nan]})
    assert pd.isna(paired_hk_odds(pair).iloc[0])
    assert pd.isna(add_opposite_water(pair).loc[0, "opp_hk_odds"])
    assert add_opposite_water(pair).loc[0, "water_side_tag"] == "待核验"
    same_side = pair.assign(side_tag=["over", "over"], hk_odds=[.9, .8])
    assert paired_hk_odds(same_side).isna().all()


def test_strict_quote_rejects_future_and_stale_times_and_uses_alt_time():
    frame = pd.DataFrame({"line": [2.5, 2.5, 2.5], "hk_odds": [.9, .9, .9], "is_star": [0, 0, 0],
                          "quote_id": ["q1", "q2", "q3"], "quote_time": ["2026-12-05T11:00:00Z", "2026-12-03T00:00:00Z", "2026-12-05T13:00:00Z"],
                          "quote_source": ["book"] * 3, "bookmaker": ["B"] * 3})
    strict = apply_execution_policy(frame, min_hk=None, require_quote_meta=True,
                                    decision_time="2026-12-05T12:00:00Z")
    assert strict["quote_time_status"].tolist() == ["verified", "unverified_time", "unverified_time"]
    assert strict.loc[1:, "quote_basis"].eq("unverified_quote").all()
    alt = pd.DataFrame({"line": [2.5], "hk_odds": [.9], "is_star": [0], "quote_id": ["q"],
                        "quote_time": ["2026-12-05T10:00:00Z"], "quote_source": ["book"], "bookmaker": ["B"],
                        "alt_line": [2.25], "alt_hk": [.85], "alt_quote_id": ["a"],
                        "alt_quote_time": ["2026-12-05T11:30:00Z"]})
    result = apply_execution_policy(alt, mode="real_alt_quote", min_hk=None, require_quote_meta=True,
                                    decision_time="2026-12-05T12:00:00Z")
    assert result.loc[0, "quote_time"] == "2026-12-05T11:30:00Z"
    assert result.loc[0, "quote_time_status"] == "verified"


def test_hcap_away_quote_line_flips_for_half_markets():
    for key in ("asian_handicap_half", "corner_asian_half"):
        data = {key: {"closing": {"line": -.25, "away": 1.9}}}
        assert _quote_values(data, key, "away")[0] == .25


def test_unknown_unit_is_not_counted_as_zero_risk():
    frame = pd.DataFrame({"unit": [np.nan], "hk_odds": [.8], "score": [2.1]})
    with pytest.raises(ValueError, match="未知或非法结算 unit"):
        evaluate_equity_and_risk(frame)


def test_card_points_require_same_player_for_second_yellow():
    different_players = [
        {"event_id": "y1", "player_id": "A", "team": "主队", "minute": 67, "type": "yellow_card"},
        {"event_id": "r1", "player_id": "B", "team": "主队", "minute": 67, "type": "red_card"},
    ]
    same_player = [
        {"event_id": "y1", "player_id": "A", "team": "主队", "minute": 67, "type": "yellow_card"},
        {"event_id": "y2", "player_id": "A", "team": "主队", "minute": 67, "type": "red_card"},
    ]
    assert effective_cards(1, 1, different_players, "主队") == 3
    assert effective_cards(1, 1, same_player, "主队") == 2
    assert effective_cards(1, 1, [{**same_player[1], "card_subtype": "second_yellow", "player_id": None}], "主队") == 2


def _bundle_rows():
    forecasts, quotes, decisions = [], [], []
    for side in ("over", "under"):
        fid, qid = f"f_{side}", f"q_{side}"
        forecasts.append({"forecast_id": fid, "run_date": "2026-12-05", "as_of_utc": "2026-12-05T12:00:00Z",
                          "model_id": "m", "role": "prod", "track": "early", "match_id": "match1", "pair_id": "pair1",
                          "mcat": "goal", "kind": "total", "is_half": 0, "side_tag": side, "line": 2.5, "score": 2.0})
        quotes.append({"quote_id": qid, "forecast_id": fid, "match_id": "match1", "pair_id": "pair1",
                       "market_key": "goal_line", "side_tag": side, "quote_source": "book", "bookmaker": "B",
                       "quote_time_utc": "2026-12-05T11:00:00Z", "hk_odds": .9, "line": 2.5, "pool_tag": "real_main"})
        decisions.append({"decision_id": f"d_{side}", "forecast_id": fid, "quote_id": qid, "run_date": "2026-12-05",
                          "model_id": "m", "role": "prod", "track": "early", "match_id": "match1", "pair_id": "pair1",
                          "decision_type": "official_pick", "stake_units": 1.0, "exec_hk": .9, "exec_line": 2.5})
    return forecasts, quotes, decisions


def test_settlement_recalculates_fallback_direction_and_reuses_existing_rows(tmp_path):
    db = tmp_path / "ledger.sqlite"
    forecasts, quotes, decisions = _bundle_rows()
    predictions.record_v2_daily_bundle(db, forecasts, quotes, decisions)
    # 分步写入引用既存 forecast/quote，tuple row 不得在 dict 映射处报错。
    predictions.record_v2_daily_bundle(db, [], [], [decisions[0]])
    result = pd.DataFrame([{"decision_id": "d_over", "match_id": "match1", "pair_id": "pair1", "unit": 1.0,
                            "actual_home_score": 2, "actual_away_score": 1,
                            "主队全场进球": 2, "客队全场进球": 1, "status": "finished"}])
    predictions.settle_v2_decisions(db, result)
    with sqlite3.connect(db) as conn:
        units = dict(conn.execute("SELECT decision_id, unit FROM v2_settlements"))
    assert units == {"d_over": 1.0, "d_under": -1.0}


def test_prefix_signature_detects_same_length_raw_json_revision(tmp_path):
    db = tmp_path / "history.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE fixtures (fixture_id INTEGER, status TEXT, home_goals INTEGER, away_goals INTEGER, raw_json TEXT)")
        conn.execute("INSERT INTO fixtures VALUES (1,'finished',1,0,?)", (json.dumps({"xg": 1.2}),))
        spine = pd.DataFrame({"fixture_id": [1], "pitch_id": [None], "espn_event_id": [None]})
        first = v2_prematch._finished_prefix_signature(conn, spine)
        conn.execute("UPDATE fixtures SET raw_json=? WHERE fixture_id=1", (json.dumps({"xg": 1.9}),))
        second = v2_prematch._finished_prefix_signature(conn, spine)
    assert first != second


def test_prediction_id_changes_with_snapshot_time_and_kappa_profile_is_explicit():
    first = predictions.build_v2_forecast_id("train:run-a", "prod", "m", "p", "over")
    second = predictions.build_v2_forecast_id("train:run-b", "prod", "m", "p", "over")
    assert first != second
    assert "kappa_profile" in v2_prematch.build_v2_prematch_rows.__annotations__
    with pytest.raises(ValueError, match="profile 未知"):
        v2_prematch.build_v2_prematch_rows([{}], feature_version="v3", kappa_profile="not-a-profile")


def test_derived_online_market_specs_receive_explicit_kappa_profile(monkeypatch):
    profile = {"asian_handicap": 99.0}
    seen = []

    def no_half(*args, **kwargs):
        seen.append(kwargs["kappas"])
        return None, None, None

    def no_derived(*args, **kwargs):
        seen.append(kwargs["kappas"])
        return {}

    monkeypatch.setattr(v2_prematch, "estimate_half_corner_hcap", no_half)
    monkeypatch.setattr(v2_prematch, "derive_team_totals", no_derived)
    v2_prematch._v3_market_specs({}, profile)
    assert seen and all(item is profile for item in seen)


def test_real_alt_quote_keeps_unverified_time_status():
    alt = pd.DataFrame({
        "line": [2.5], "hk_odds": [.9], "is_star": [0], "quote_id": ["q"],
        "quote_time": ["2026-12-05T10:00:00Z"], "quote_source": ["book"], "bookmaker": ["B"],
        "alt_line": [2.25], "alt_hk": [.85], "alt_quote_id": ["a"],
        "alt_quote_time": ["2026-12-03T00:00:00Z"],
    })
    res = apply_execution_policy(alt, mode="real_alt_quote", min_hk=None, require_quote_meta=True,
                                 decision_time="2026-12-05T12:00:00Z")
    assert res.loc[0, "quote_time_status"] == "unverified_time"
    assert res.loc[0, "quote_basis"] == "unverified_quote"
    assert res.loc[0, "decision_type"] == "watchlist_only"
    assert res.loc[0, "stake_units"] == 0.0


def test_card_points_do_not_deduct_same_player_straight_red_at_different_minute():
    straight_red = [
        {"event_id": "y1", "player_id": "A", "team": "主队", "minute": 12, "type": "yellow_card"},
        {"event_id": "r1", "player_id": "A", "team": "主队", "minute": 80, "type": "red_card"},
    ]
    two_yellows = [
        {"event_id": "y1", "player_id": "A", "team": "主队", "minute": 12, "type": "yellow_card"},
        {"event_id": "y2", "player_id": "A", "team": "主队", "minute": 80, "type": "yellow_card"},
        {"event_id": "r1", "player_id": "A", "team": "主队", "minute": 80, "type": "red_card"},
    ]
    assert effective_cards(1, 1, straight_red, "主队") == 3
    assert effective_cards(2, 1, two_yellows, "主队") == 3


def test_spec_bundle_return_bundle_merges_zpen_skip_reason(monkeypatch):
    from model.core import v2_engine

    frame = pd.DataFrame({
        "match_id": ["m1", "m1"], "pair_id": ["p1", "p1"], "mcat": ["corner", "corner"],
        "kind": ["team_total", "team_total"], "is_half": [0, 1], "side_tag": ["over", "over"],
    })
    dummy = {"views": ("full",), "family_weights": {"f0": 1.0}, "view_models": {}, "fallback_models": {}}
    bundle = {"components": [{"weight": 0.6, "bundle": dummy}, {"weight": 0.4, "bundle": dummy}]}
    monkeypatch.setattr(v2_engine, "_predict_view_family_duals",
                        lambda m, df, ctx_cache=None: (df, {("full", "f0"): np.array([1.0, -1.0])}))
    monkeypatch.setattr(v2_engine, "combine_view_family_duals",
                        lambda *args, **kwargs: {
                            "score_raw_odd": np.array([1.0, -1.0]), "peer_score_scaled": np.array([1.0, -1.0]),
                            "peer_conflict_penalty": np.array([0.0, 0.0]), "score_post_odd": np.array([1.0, -1.0]),
                            "penalty_even": np.array([0.0, 0.0]), "family_std": np.array([0.0, 0.0]),
                            "score_policy": np.array([1.0, -1.0]),
                            "zpen_skip_reason": np.array(["team_total_identity_unresolved", ""], dtype=object),
                        })
    merged = v2_engine.predict_v2_spec_bundle(bundle, frame, return_bundle=True)
    assert merged["zpen_skip_reason"].tolist() == ["team_total_identity_unresolved", ""]
    assert np.allclose(merged["score_policy"], [1.0, -1.0])


def test_peer_quote_log_keeps_partial_verified_when_other_bookmaker_absent(tmp_path):
    from model.pipelines.predict_daily import append_quote_check_log, attach_peer_bookmaker_quotes

    db = tmp_path / "peer.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE fixture_odds_multi (fixture_id INTEGER, bookmaker TEXT, odds_json TEXT, fetched_at TEXT)")
        conn.execute(
            "INSERT INTO fixture_odds_multi VALUES (10, 'pinnacle', ?, ?)",
            (json.dumps({"goal_line": {"closing": {"line": 2.5, "over": 1.9, "under": 1.95}}}), "2026-12-05T11:00:00Z"),
        )
    shown = pd.DataFrame([{
        "fixture_id": 10, "market_key": "goal_line", "side_tag": "over", "option": "大",
        "cur_line": 2.5, "decision_time_utc": "2026-12-05T12:00:00Z",
    }])
    attached = attach_peer_bookmaker_quotes(shown, db)
    log_path = tmp_path / "quote_log.csv"
    append_quote_check_log(attached, target_day="2026-12-05", log_path=log_path)
    out = pd.read_csv(log_path, encoding="utf-8-sig", dtype=str).fillna("")
    assert out.loc[0, "核价状态"] == "部分核价(缺皇冠)"
