"""Native Live integrity vs. unchanged frozen predictors. Only disposable synthetic fixtures."""
from contextlib import closing
import json
import sqlite3

import joblib
import numpy as np
import pandas as pd
import pytest

from model.features import build_big5_v2 as hist, v2_prematch as online, v32_new_features as f09
from model.features.v3_common import build_market_side_features, compute_live_xi_sides, project_live_xi_features
from model.features.v4_missing_contract import NATIVE_NULLS, complete_xi, feature_columns, finish_rows
from test_ckpt_only_parity import fixture_db, ODDS
from test_property_model_invariants import _event_db, _fixture, _target, _t


def _rosters():
    return {side: {"starters": [str(i + offset) for i in range(11)], "gk": str(offset)}
            for side, offset in (("home", 100), ("away", 200))}


def test_xi_identity_is_not_evidence_of_personal_discipline_and_absences_never_remove_exits():
    xi = _rosters()
    h_now, a_now = (set(xi[side]["starters"]) for side in ("home", "away"))
    recent = {("L", "H"): [h_now - {"100"} | {"old"}], ("L", "A"): [a_now]}
    observed = {"100": [(2., None), (0., None), (np.nan, None)], "200": [(None, 0.)]}
    opts = dict(team_recent_xi=recent, league="L", home_team="H", away_team="A", player_hist_stats=observed)
    native = compute_live_xi_sides(xi, unavailable_player_ids={"old"}, **opts, native_missing=True)
    assert native["home"]["live_unexpected_out_dir"] == native["home"]["live_unexpected_in_dir"] == 1
    assert native["away"]["live_unexpected_out_dir"] == 0
    frozen = compute_live_xi_sides(xi, unavailable_player_ids={"old"}, **opts)
    assert frozen["home"]["live_unexpected_out_dir"] == 0
    assert frozen["home"]["live_xi_cards_dir"] == .18 and frozen["away"]["live_xi_foul_dir"] == .9
    for kind, market, foul, card in [("team_total", "home_card_ft", 1., np.nan),
                                     ("team_total", "away_card_ft", np.nan, 0.),
                                     ("total", "card_line", np.nan, np.nan),
                                     ("hcap", "card_asian", np.nan, np.nan)]:
        p = project_live_xi_features(native, kind, market, 1., 1.)
        assert p["has_live_xi_mask"] == 1
        np.testing.assert_equal([p["live_xi_foul_dir"], p["live_xi_cards_dir"]], [foul, card])
        assert (p["has_live_xi_foul_mask"], p["has_live_xi_cards_mask"]) == (np.isfinite(foul), np.isfinite(card))
    no_xi = project_live_xi_features(compute_live_xi_sides(None, native_missing=True), "total", "card_line", 1., 1.)
    assert no_xi["has_live_xi_mask"] == no_xi["has_live_xi_cards_mask"] == no_xi["has_live_xi_foul_mask"] == 0


def test_actual_espn_archive_guessed_keeper_is_not_a_native_lineup():
    from model.features.v2_loaders import _parse_espn_summary_obj
    def parsed(goalkeeper):
        rows = []
        for side, team in _rosters().items():
            players = [{"starter": True, "athlete": {"id": p},
                        "position": {"abbreviation": "GK" if p == team["gk"] and goalkeeper else "D"}}
                       for p in team["starters"]]
            rows.append({"homeAway": side, "team": {"id": side}, "roster": players})
        dst = {}
        _parse_espn_summary_obj("9", {"rosters": rows}, dst)
        return dst["9"]
    bad, good = parsed(False), parsed(True)
    assert complete_xi(bad) and not complete_xi(bad, source="ESPN.summary")
    assert complete_xi(good, source="ESPN.summary")
    assert not complete_xi({"home":good["home"],"away":good["home"]},source="ESPN.summary")
    good["away"]["starters"][1] = "away-name"
    assert not complete_xi(good, source="ESPN.summary")


def test_signed_rows_keep_true_zero_vs_unmeasured_even_with_complete_xi():
    raw = dict.fromkeys(feature_columns("live"), 0.)
    raw.update(mcat="card", referee_valid="1", has_live_xi_mask=1, has_pitch_mask=1, has_ev11_mask=1)
    frame = pd.DataFrame([dict(raw, has_live_xi_cards_mask=1, has_live_xi_foul_mask=0)])
    done = finish_rows(frame, "live", require_discipline_masks=True)
    assert done.live_xi_cards_dir.iloc[0] == 0 and np.isnan(done.live_xi_foul_dir.iloc[0])
    for bad in (frame.drop(columns="has_live_xi_foul_mask"), frame.assign(has_live_xi_mask=0)):
        with pytest.raises(ValueError, match="mask|source columns"):
            finish_rows(bad, "live", require_discipline_masks=True)


@pytest.mark.parametrize("kind,market,expected", [
    ("total", "corner_line", 1.25), ("total", "card_line", 1.25), ("hcap", "asian_handicap", .25),
    ("team_total", "home_corner_ft", .75), ("team_total", "away_card_ft", .50)])
def test_luck_projection_is_xg_minus_expected_goals_in_all_market_units(kind, market, expected):
    vals = dict(xg_h=2.0, xg_a=1.25, ev_h=5.7, ev_a=4.4, expected_goals=(1.25, .75))
    for sign in (-1., 1.):
        assert build_market_side_features(kind, market, sign, vals)["luck_overperf"] == sign * expected
    # Missing goal expectation must not silently substitute observed corner/card history.
    assert np.isnan(build_market_side_features(kind, market, 1., {**vals,"expected_goals":(np.nan,np.nan)})["luck_overperf"])


def _ev(cat, side="home", minute=10, **extra):
    return dict(type=cat, team=side, minute=minute, **extra)


@pytest.mark.parametrize("goals,official", [
    ([_ev("goal")], (0, 0)), ([_ev("goal", "away")], (1, 0)), ([_ev("goal")], (0, None))])
def test_official_goals_reconcile_by_side_including_scoreless_and_partial_official(goals, official):
    st = f09.parse_match_score_states(goals, *official, 0, 0, 0, 0, 0, 0, strict_event_stream=True)
    assert not st["valid"] and not st["valid_categories"] and sum(st["home_t"]) == 0


def test_scoreless_genuine_zero_and_second_yellow_counted_once():
    stream = [_ev("yellow_card", player_id="1"), _ev("second_yellow", player_id="1")]
    st = f09.parse_match_score_states(stream, 0, 0, 0, 0, 1, 0, 1, 0, strict_event_stream=True)
    assert st["valid"] and set(st["valid_categories"]) == {"goal", "corner", "card"}
    after = f09.parse_match_score_states([_ev("red_card", minute=5), _ev("goal", "away", 70)],
                                         0, 0, 0, 0, 0, 0, 1, 0, strict_event_stream=True)
    assert not after["valid"]  # FT reconciliation must precede truncation at first red.


def test_f09_category_history_rejects_both_events_and_exposure_without_erasing_other_categories(tmp_path):
    t = _t("2025-02-03 20:00")
    targets = pd.DataFrame([{**_target(2, t), "mcat":cat, "market_key":market, "line":line, "eff_line":line}
                           for cat, market, line in (("goal", "goal_line", 2.5), ("corner", "corner_line", 9.5),
                                                    ("card", "card_line", 4.0))])
    complete = [_ev("goal"), _ev("corner","home",20), _ev("corner","away",40),
                _ev("yellow_card","home",35), _ev("yellow_card","away",50)]
    def forecast(name, events):
        db_path = tmp_path / (name + ".sqlite")
        _event_db(db_path)
        with closing(sqlite3.connect(db_path)) as db, db:
            _fixture(db, 2, t, status="scheduled")
            if events is not None:
                _fixture(db, 1, t - pd.Timedelta(days=2))
                db.execute("UPDATE fixtures SET home_corners=1,away_corners=1,home_yellows=1,away_yellows=1 WHERE fixture_id=1")
                db.execute("UPDATE fixture_events SET events_json=? WHERE fixture_id='1'", (json.dumps(events),))
        return f09.compute_event_edge_features(targets, db_path=db_path, as_of_utc=t-pd.Timedelta(minutes=20),
                                              strict_event_stream=True).state_adj_event_edge.to_numpy()
    none, all_ok = forecast("empty", None), forecast("all", complete)
    assert np.all(none != all_ok)
    for i, bad in ((1, "corner"), (2, "yellow_card")):
        result = forecast(bad, [ev for ev in complete if ev["type"] != bad])
        expected = all_ok.copy()
        expected[i] = none[i]  # retaining 90 minutes but treating missing events as 0 would fail.
        np.testing.assert_array_equal(result, expected)
    swapped = [{**ev, "team":"home"} if ev["type"]=="yellow_card" else ev for ev in complete]
    assert forecast("swapped", swapped)[2] == none[2]


def test_only_bound_raw_espn_snapshot_is_independently_observed(monkeypatch):
    from scripts import v4_true_t20_rebuild as rebuild
    monkeypatch.setattr(rebuild, "read_quotes", lambda db, cut, *, corner_ah_policy: ({}, {}, {}))
    ko = pd.Timestamp("2025-02-03T20:00Z")
    cutoff = ko - pd.Timedelta(minutes=20)
    spine = pd.DataFrame([dict(fixture_id=np.int64(3100000001), league="英超", season="2024-25",
                               kickoff_utc=ko, effective_as_of_utc=cutoff, espn_event_id="99",
                               home_team="Arsenal", away_team="Chelsea")])
    payload = {"match_id": "99", "home_team": {"name": "Arsenal"}, "away_team": {"name":"Chelsea"}}
    for side, info in _rosters().items():
        payload[side] = {"confirmed":True, "starters":[{"player_id": p, "position_id": 11 if p == info["gk"] else 5}
                                                       for p in info["starters"]]}
    class Source:
        def __init__(self, data): self.data = data
        def execute(self, sql):
            assert "FROM lineup_snapshots" in sql
            return [("99", "英超", ko.isoformat(), when.isoformat(), json.dumps(raw)) for when, raw in self.data]
    def read(observations):
        r = rebuild.Replay("dev",feature_missing_contract=NATIVE_NULLS)
        r.load(Source(observations), spine)
        return r.xi
    assert read([(cutoff, payload)])[3100000001]["home"]["gk"] == "100"
    assert not read([(cutoff, {**payload, "match_id":"100"})])
    assert not read([(cutoff, {**payload, "home_team":{"name":"Chelsea"}})])
    assert not read([(cutoff + pd.Timedelta(seconds=1), payload)])
    assert not read([(cutoff, payload), (cutoff, {**payload, "away":payload["home"]})])


def test_actual_offline_and_online_luck_use_goal_history_for_all_three_markets(fixture_db, tmp_path, monkeypatch):
    quotes = {**ODDS, "card_line": {"closing": {"line": 4.5, "over": 1.9, "under": 1.9}}}
    fifa = tmp_path/"calendar.csv"
    fifa.write_text("球队,赛季,窗口结束日期\nArsenal,2024-25,2024-07-01\n", encoding="utf-8-sig")
    original = hist.build_multi_season_state
    def with_pitch(*a, **kw):
        return original(*a, **kw).assign(home_slow_xg=2.5, away_slow_xg=1.35)
    for module in (hist, online):
        monkeypatch.setattr(module, "build_multi_season_state", with_pitch)
        monkeypatch.setattr(module, "FIFA_CSV", fifa)
    class NativeSource:
        feature_missing_contract = NATIVE_NULLS
        xi = {}
        fifa_csv = fifa
        def spine(self, all_matches):
            a = all_matches.loc[all_matches.fixture_id.eq(1001)].copy()
            return a.assign(effective_as_of_utc=pd.to_datetime(a.kickoff_utc,utc=True)-pd.Timedelta(minutes=20))
        def load(self, db, spine):
            return {1001:quotes}
        def finalize(self, rows, db):
            return rows
    ckpt = tmp_path/"blank.joblib"
    joblib.dump({}, ckpt)
    t = pd.Timestamp("2025-01-15T20:00Z")
    m = dict(match_id=1001,fixture_id=1001,kickoff_utc=t.isoformat(),league="英超",home="Arsenal",away="Chelsea",odds_json=quotes)
    opts = dict(track="live",feature_version="v3",kappa_profile="poisson",strict_v4_quotes=True,include_event_edges=False,
                ckpt_path=ckpt,use_context_cache=False,db_path=fixture_db,as_of_utc=t-pd.Timedelta(minutes=20))
    online_native = online.build_v2_prematch_rows([m],feature_missing_contract=NATIVE_NULLS,**opts)
    offline = hist.build_big5_v2_dataset(db_path=fixture_db,out_path=tmp_path/"unused.parquet",checkpoint_dir=tmp_path/"ckpt",
                                        feature_version="v3",water_kappas="poisson",t20_replay=NativeSource())
    legacy = online.build_v2_prematch_rows([m], **opts)
    for table, expected in ((offline,[1.25]*3),(online_native,[1.25]*3),(legacy,[1.25,-6.15,-.15])):
        over = table.loc[table.side_tag.eq("over")].set_index("market_key")
        np.testing.assert_allclose(over.loc[["goal_line","corner_line","card_line"],"luck_overperf"],expected,atol=1e-6)
