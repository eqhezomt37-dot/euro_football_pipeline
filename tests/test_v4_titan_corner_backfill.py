from datetime import datetime, timezone
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from core import unified_quotes
from core.unified_quotes import CORNER_AH_FULL_BACKFILL, _titan_corner_backfill
from scripts import v4_t20_quote_source as src
from scripts import v4_true_t20_rebuild as rebuild


def test_titan_sign_water_conversion_and_priority():
    db = sqlite3.connect(":memory:")
    db.execute("create table titan_corner_odds(fivedollar_id text, bookmaker text, corner_ah_close_line real, corner_ah_close_h real, corner_ah_close_a real)")
    db.executemany("insert into titan_corner_odds values(?,?,?,?,?)",
                   [("10", "Crow*", 0.25, 0.92, 0.98), ("10", "36*", 0.5, 0.8, 1.7)])
    got = _titan_corner_backfill(db, [10])
    assert got[10] == ({"line": -0.5, "home": 1.8, "away": 2.7}, "Titan_365")
    db.close()


def test_universe_keeps_titan_bookmaker_and_crown(monkeypatch):
    monkeypatch.setattr(src, "markets", lambda _: [
        dict(market_key="corner_asian", side="home", line=-0.25, hk_odds=0.8, price_origin="observed"),
        dict(market_key="goal_line", side="over", line=2.5, hk_odds=0.9, price_origin="observed"),
    ])
    q = {
        "corner_asian": (pd.Timestamp("2026-01-01T12:00Z"), {"line": -0.25, "home": 1.8, "away": 2.0}, "Titan_Crown", "titan_close_backfill"),
        "goal_line": (pd.Timestamp("2026-01-01T12:00Z"), {"line": 2.5, "over": 1.9, "under": 1.9}, "Bet365", "observed"),
    }
    rows = {r["market_key"]: r for r in src.universe(10, q)}
    assert rows["corner_asian"]["quote_bookmaker"] == "Titan_Crown"
    assert rows["corner_asian"]["quote_price_kind"] == "titan_close_backfill" and rows["corner_asian"]["has_crown_parent"]
    assert rows["goal_line"]["quote_bookmaker"] == "Bet365" and not rows["goal_line"]["has_crown_parent"]


def test_fivedollar_native_wins_and_only_missing_corner_is_backfilled(monkeypatch):
    native = unified_quotes.SourceQuote(pd.Timestamp("2026-01-01T10:00Z"),
        {"line": 0.0, "home": 1.8, "away": 2.0}, "observed", "fixture_odds_history", "Bet365")
    monkeypatch.setattr(unified_quotes, "_strict_observed", lambda *_: ({1: {}, 2: {"corner_asian": native}}, {}, {}))
    monkeypatch.setattr(unified_quotes, "_titan_corner_backfill", lambda *_: {
        1: ({"line": -0.25, "home": 1.8, "away": 2.0}, "Titan_365")})
    got, counts, _ = unified_quotes.read_quotes(object(), {1: datetime.now(timezone.utc), 2: datetime.now(timezone.utc)},
        mode=unified_quotes.T20, corner_ah_policy=CORNER_AH_FULL_BACKFILL)
    assert got[2]["corner_asian"] is native
    assert got[1]["corner_asian"].recorded_at is None
    assert got[1]["corner_asian"].bookmaker == "Titan_365"
    assert got[1]["corner_asian"].price_kind == "titan_close_backfill"


def test_corner_coverage_fails_closed_below_95():
    with pytest.raises(ValueError, match="2025-26"):
        rebuild.validate_corner_coverage({"2025-26": 0.949})
    rebuild.validate_corner_coverage({"2020-21": 0.90, "2026-27": 0.91})


def test_early_features_are_cutoff_bounded_nan_when_missing_and_antisymmetric(monkeypatch):
    monkeypatch.setattr(src, "markets", lambda _: [
        dict(market_key="corner_asian", side="home", line=0.25, hk_odds=0.8, price_origin="observed"),
        dict(market_key="corner_asian", side="away", line=-0.25, hk_odds=1.0, price_origin="observed")])
    current = {"corner_asian": (pd.Timestamp("2026-01-01T11:30Z"), {"line": 0.25, "home": 1.8, "away": 2.0}, "Bet365", "observed_tick")}
    early = {1: {"corner_asian": (pd.Timestamp("2026-01-01T10:00Z"), {"line": 0.0, "home": 2.0, "away": 2.0})}}
    rows = src.universe(1, current, early_quotes=early, decision_at=pd.Timestamp("2026-01-01T11:40Z"))
    assert rows[0]["quote_age_min"] == pytest.approx(10)
    assert rows[0]["early_to_t20_line_delta"] == -rows[1]["early_to_t20_line_delta"]
    assert rows[0]["early_to_t20_water_delta"] == -rows[1]["early_to_t20_water_delta"]
    missing = src.universe(1, current, decision_at=pd.Timestamp("2026-01-01T11:40Z"))
    assert all(np.isnan(r["early_to_t20_line_delta"]) and np.isnan(r["early_to_t20_water_delta"]) for r in missing)


def test_early_anchor_reader_ignores_ticks_after_min_cutoff():
    conn = sqlite3.connect(":memory:")
    conn.execute("create table fixture_odds_history(fixture_id integer,market text,bookmaker text,is_complete integer,ticks_json text,fetched_at text)")
    ticks = [
        {"recorded_at": "2026-01-01T10:45:00Z", "line": 0.0, "home": 1.9, "away": 1.9},
        {"recorded_at": "2026-01-01T11:00:00Z", "line": 0.25, "home": 1.8, "away": 2.0},
        {"recorded_at": "2026-01-01T11:01:00Z", "line": 0.5, "home": 1.7, "away": 2.1},
    ]
    conn.execute("insert into fixture_odds_history values(1,'corner_asian','bet365',1,?,NULL)", (json.dumps(ticks),))
    early = src.read_early_quotes(conn, {1: pd.Timestamp("2026-01-01T11:00:00Z")})
    assert early[1]["corner_asian"].recorded_at == pd.Timestamp("2026-01-01T11:00:00Z")
    assert early[1]["corner_asian"].values["line"] == 0.25
    conn.close()


def test_quarter_crown_lines_settle_with_legal_five_state_mass():
    from core.settlement import settle_contract_unit
    from scripts.v4_live_dual_devonly import b4
    for line in (-0.25, -0.75):
        frame = pd.DataFrame([dict(kind="hcap", side="home", is_star=False, line=line)])
        mask = b4.geometry(frame)[2][0]
        result = settle_contract_unit({"主队全场角球": 6, "客队全场角球": 5}, {"exec_line": line},
            {"market_key": "corner_asian", "mcat": "corner", "kind": "hcap", "side_tag": "home", "is_half": False})
        result = result[0]
        state = np.searchsorted(np.array([-1., -.5, 0., .5, 1.]), result)
        assert mask & (1 << state)
        probabilities = np.zeros(5)
        probabilities[state] = 1.0
        allowed = np.array([bool(mask & (1 << i)) for i in range(5)])
        assert probabilities[~allowed].sum() == 0.0 and probabilities.sum() == 1.0
