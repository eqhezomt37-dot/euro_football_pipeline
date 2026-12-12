from datetime import datetime, timezone

import pytest

from model.core.feature_sets import get_feature_set
from model.features import build_big5_v2, v2_prematch
from model.features.v3_common import (
    build_market_side_features,
    compute_live_xi_features,
    rollover_previous_season,
)


def test_team_total_projection_is_shared_and_defined_for_first_market():
    values = {
        "xg_h": 1.4, "xg_a": 1.1, "xg_r5_h": 1.2, "xg_r5_a": 1.0,
        "ev_h": 1.3, "ev_a": 1.0, "ppda_h": 9.0, "ppda_a": 11.0,
        "field_tilt_h": 0.55, "field_tilt_a": 0.45, "box_h": 5.0, "box_a": 3.0,
    }
    expected = build_market_side_features("team_total", "home_corner_total", 1.0, values)
    assert expected["xg_edge_all"] == 1.4
    assert build_big5_v2._project_team_total_features("home_corner_total", 1.0, values) == expected
    assert v2_prematch._project_team_total_features("home_corner_total", 1.0, values) == expected


def test_live_xi_has_all_live_feature_set_columns_and_online_rows_use_same_formula():
    home = [f"h{i}" for i in range(11)]
    away = [f"a{i}" for i in range(11)]
    lineup = {
        "home": {"starters": home, "gk": "h0", "formation": "4-3-3"},
        "away": {"starters": away, "gk": "a0", "formation": "4-4-2"},
    }
    expected = compute_live_xi_features(lineup)
    columns, _ = get_feature_set("V3_0_LIVE_CLEAN")
    live_columns = [name for name in columns if name.startswith("live_xi_") or name.startswith("live_unexpected_") or name in {"live_gk_chg_dir", "live_form_chg_dir", "live_form_att_dir", "live_form_def_dir", "has_live_xi_mask"}]
    assert set(live_columns) <= set(expected)
    assert len([name for name in expected if name.startswith("live_") or name == "has_live_xi_mask"]) == 11


@pytest.mark.parametrize("lineup", [
    {"lineup_status": "formation_only", "home_xi": [f"h{i}" for i in range(11)], "away_xi": [f"a{i}" for i in range(11)]},
    {"lineup_status": "confirmed", "home_xi": None, "away_xi": [f"a{i}" for i in range(11)]},
    {"lineup_status": "confirmed", "home_xi": [f"h{i}" for i in range(10)], "away_xi": [f"a{i}" for i in range(11)]},
])
def test_live_gate_rejects_unconfirmed_or_incomplete_starting_xi(lineup):
    match = {
        "match_id": "m1", "kickoff_utc": "2026-12-03T12:00:00Z",
        "odds_collected_at": "2026-12-02T10:00:00Z", "plines": {"hcap": 0.25},
        "lineup_source": "official", **lineup,
    }
    passed, skipped = v2_prematch.evaluate_match_preflight_gate(
        [match], as_of_utc=datetime(2026, 12, 2, 11, tzinfo=timezone.utc), track="live"
    )
    assert not passed and skipped


def test_live_gate_allows_complete_predicted_starting_xi():
    match = {
        "match_id": "m1", "kickoff_utc": "2026-12-03T12:00:00Z",
        "odds_collected_at": "2026-12-02T10:00:00Z", "plines": {"hcap": 0.25},
        "lineup_source": "快照#1(预测首发(11/11)/预测首发(11/11))", "lineup_status": "predicted",
        "home_xi": [f"h{i}" for i in range(11)], "away_xi": [f"a{i}" for i in range(11)],
    }
    passed, skipped = v2_prematch.evaluate_match_preflight_gate(
        [match], as_of_utc=datetime(2026, 12, 2, 11, tzinfo=timezone.utc), track="live"
    )
    assert len(passed) == 1 and not skipped
    assert passed[0]["lineup_fallback"] == "predicted_lineup_live_ok"


def test_valid_confirmed_starting_xi_passes_live_gate():
    match = {
        "match_id": "m1", "kickoff_utc": "2026-12-03T12:00:00Z",
        "odds_collected_at": "2026-12-02T10:00:00Z", "plines": {"hcap": 0.25},
        "lineup_source": "official", "lineup_status": "confirmed",
        "home_xi": [f"h{i}" for i in range(11)], "away_xi": [f"a{i}" for i in range(11)],
    }
    passed, skipped = v2_prematch.evaluate_match_preflight_gate(
        [match], as_of_utc=datetime(2026, 12, 2, 11, tzinfo=timezone.utc), track="live"
    )
    assert len(passed) == 1 and not skipped


@pytest.mark.parametrize("quote_time", [None, "2026-12-02T12:00:01Z"])
def test_odds_gate_rejects_missing_or_future_quote_time(quote_time):
    match = {
        "match_id": "m1", "kickoff_utc": "2026-12-03T12:00:00Z",
        "odds_collected_at": quote_time, "plines": {"hcap": 0.25},
    }
    passed, skipped = v2_prematch.evaluate_match_preflight_gate(
        [match], as_of_utc=datetime(2026, 12, 2, 12, tzinfo=timezone.utc)
    )
    assert not passed and skipped


def test_rollover_archives_previous_season_only_once():
    style = {}
    units = {}
    history = {("EPL", "2025-26", "A"): [(1.0, 2.0, 3.0, 0.4)] * 5}
    markets = {("EPL", "2025-26", "A", "goal_line"): [("全赢", 2.0, 1.0, True)] * 5}
    archived_style, archived_units = rollover_previous_season(
        "EPL", "2026-27", "2025-26", style, units,
        ev11_hist_ssn=history, mkt_hist_ssn=markets,
    )
    assert archived_style[("EPL", "A")] == {"g90": 1.0, "c90": 2.0, "k90": 3.0, "late_c": 0.4}
    assert archived_units[("EPL", "A", "goal_line")] == 1.0
    assert rollover_previous_season("EPL", "2026-27", "2025-26", archived_style, archived_units, ev11_hist_ssn=history, mkt_hist_ssn=markets) == (archived_style, archived_units)


def test_coach_id_is_flushed_with_its_mature_history_event():
    from model.features.history_buffer import HistoryEventBuffer

    buffer = HistoryEventBuffer()
    payload = {
        "league": "EPL", "season_norm": "2025-26", "norm_home": "A", "norm_away": "B",
        "ev11": {"has_ev11": 0.0}, "h1_ratios": {}, "half_act": {},
        "raw_act": {"h_g": 1, "h_c": 4, "h_k": 2, "a_g": 0, "a_c": 3, "a_k": 1},
        "pitch_ex": None, "coach_ids": {"home": "coach-1", "away": None}, "xi": {},
        "mkt_updates": [], "ref_mkt_updates": [],
    }
    buffer.push("event-1", "2026-12-01T00:00:00Z", payload)
    state = v2_prematch._restore_and_flush_state(
        {"history_buffer": buffer.export_state()}, "2026-12-01T03:00:00Z"
    )
    assert state["coach_games_cnt"][("EPL", "A", "coach-1")] == 1
    assert state["team_last_coach_end_prev"][("EPL", "A")] == "coach-1"


def test_live_xi_uses_restored_gk_form_stats_and_excludes_known_absences():
    from model.features.history_buffer import HistoryEventBuffer

    buffer = HistoryEventBuffer()
    prev_home = [f"h{i}" for i in range(11)]
    prev_away = [f"a{i}" for i in range(11)]
    payload = {
        "league": "EPL", "season_norm": "2025-26", "norm_home": "A", "norm_away": "B",
        "ev11": {"has_ev11": 0.0}, "h1_ratios": {}, "half_act": {},
        "raw_act": {"h_g": 1, "h_c": 4, "h_k": 2, "a_g": 0, "a_c": 3, "a_k": 1},
        "pitch_ex": None, "coach_ids": {"home": None, "away": None},
        "xi": {
            "home": {"starters": prev_home, "gk": "h0", "formation": "4-4-2", "p_stats": {"h1": (2.0, 0.5)}},
            "away": {"starters": prev_away, "gk": "a0", "formation": "4-3-3", "p_stats": {"a1": (0.5, 0.0)}},
        },
        "mkt_updates": [], "ref_mkt_updates": [],
    }
    buffer.push("event-xi", "2026-12-01T00:00:00Z", payload)
    state = v2_prematch._restore_and_flush_state(
        {"history_buffer": buffer.export_state()}, "2026-12-01T03:00:00Z"
    )
    assert state["team_last_gk"][("EPL", "A")] == "h0"
    assert state["team_last_form"][("EPL", "A")] == "4-4-2"
    assert list(state["player_hist_stats"]["h1"]) == [(2.0, 0.5)]

    # 主队替换 h0(已知伤停，不计入 unexpected_out) 并更换门将/阵型；客队不变
    cur_home = ["h_new"] + prev_home[1:]
    xi_match = {
        "home": {"starters": cur_home, "gk": "h_new", "formation": "4-3-3"},
        "away": {"starters": prev_away, "gk": "a0", "formation": "4-3-3"},
    }
    feats = compute_live_xi_features(
        xi_match, state["team_recent_xi"], state["team_last_gk"], state["team_last_form"],
        state["player_hist_stats"], unavailable_player_ids={"h0"},
        league="EPL", home_team="A", away_team="B",
    )
    assert feats["live_unexpected_out_dir"] == 0.0
    assert feats["live_gk_chg_dir"] == 1.0
    assert feats["live_form_chg_dir"] == 1.0
    assert feats["live_xi_foul_dir"] > 0.0
    assert feats["live_xi_cards_dir"] > 0.0
