"""P2C 回归测试，构建器仅使用临时库中的少量比赛。"""
import json
import sqlite3
from contextlib import closing

import joblib
import pytest

from core.team_lookup import translate_name
from model.features.build_big5_v2 import build_big5_v2_dataset
from model.features.match_spine import build_match_spine
from model.features.v2_loaders import _extract_11v11_metrics, _load_espn_lineups
from test_match_spine import _create_mock_db


def _roster(side, formation="", keeper=None, player_stats=None):
    entries = []
    for index in range(1, 12):
        player = {"starter": True, "athlete": {"id": f"{side}{index}"}}
        if index == keeper:
            player["position"] = {"abbreviation": "GK"}
        if index in (player_stats or {}):
            player["stats"] = [{"name": "foulsCommitted", "value": player_stats[index]}]
        entries.append(player)
    return {"homeAway": side, "formation": formation, "roster": entries}


@pytest.mark.parametrize("source_table", [True, False])
def test_espn_uses_full_summary_and_supplements_missing_fields(tmp_path, source_table):
    with closing(sqlite3.connect(tmp_path / "lineups.sqlite3")) as db:
        db.execute("CREATE TABLE context_raw (source TEXT, kind TEXT, match_id TEXT, payload TEXT)")
        context = {"rosters": [_roster("home", "352", 2, {1: 9, 3: 0}), _roster("away", "451", 3)]}
        db.executemany("INSERT INTO context_raw VALUES ('ESPN', 'summary', ?, ?)",
                       [(eid, json.dumps(context)) for eid in ("1", "2")])
        if source_table:
            db.execute("CREATE TABLE source_raw (source TEXT, source_id TEXT, payload TEXT)")
            source = {"rosters": [_roster("home", "433", 4, {1: 2}), _roster("away")]}
            db.execute("INSERT INTO source_raw VALUES ('ESPN', '1', ?)", (json.dumps({"summary": source}),))
        lineups = _load_espn_lineups(db.cursor(), {"1", "2"})

    home = lineups["1"]["home"]
    assert (home["formation"], home["gk"]) == (("4-3-3", "home4") if source_table else ("3-5-2", "home2"))
    assert home["p_stats"] == {"home1": (2.0 if source_table else 9.0, None), "home3": (0.0, None)}
    assert (lineups["1"]["away"]["formation"], lineups["1"]["away"]["gk"]) == ("4-5-1", "away3")
    assert lineups["2"]["away"]["p_stats"] == {}


@pytest.mark.parametrize(("home_cards", "points"), [
    ([(10, "yellow_card", "p1"), (45, "yellow_card", "p1"), (45, "red_card", "p1")], 3),
    ([(45, "red_card", "p2")], 2),
    ([(45, "yellow_card", "p3")], 1),
])
def test_11v11_cards_match_settlement(home_cards, points):
    events = [{"team": "home", "minute": minute, "type": kind, "player_id": pid} for minute, kind, pid in home_cards]
    result = _extract_11v11_metrics(events, 0, 0, 0, 0, points, 0)
    scale = 2 if any(kind == "red_card" for _, kind, _ in home_cards) else 1
    assert result["has_ev11"] == 1.0
    assert result["h_k90"] == points * scale


def test_luton_variants_translate_to_the_same_team():
    assert translate_name("Luton", league="英超") == "卢顿"
    assert translate_name("Luton Town", league="英超") == "卢顿"


@pytest.mark.parametrize("aliases", ['["2716010485"]', "2716010485", '"2716010485"',
                                     "2716010485, 2716010486 2716010487"])
def test_duplicate_formats_keep_canonical_espn_and_pitch(tmp_path, aliases):
    db_path = tmp_path / "duplicate.sqlite3"
    _create_mock_db(db_path)
    with closing(sqlite3.connect(db_path)) as db:
        db.executescript("""
            DELETE FROM fixtures WHERE fixture_id=1001;
            UPDATE fixtures SET fixture_id=3308019339 WHERE fixture_id=1002;
            UPDATE web_odds_5d SET fixture_id=2716010485 WHERE fixture_id=1002;
            UPDATE pitch_raw SET match_id='5Dollar-2716010485';
            CREATE TABLE match_links (match_id TEXT, espn_id TEXT, api_id TEXT, duplicate_api_ids TEXT);
        """)
        db.execute("INSERT INTO fixtures SELECT ?, league_id, kickoff_utc, season, status, home_id, home_team, "
                   "away_id, away_team, home_corners, away_corners, home_yellows, away_yellows, home_reds, away_reds, "
                   "home_goals, away_goals, raw_json, fetched_at FROM fixtures WHERE fixture_id=3308019339",
                   (2716010485,))
        db.execute("INSERT INTO match_links VALUES ('ESPN-401888', '401888', '3308019339', ?)", (aliases,))
        db.commit()

    spine = build_match_spine(db_path)
    assert spine.fixture_id.tolist() == [3308019339]
    assert spine.espn_event_id.tolist() == ["401888"]
    assert spine.pitch_id.tolist() == ["m_p002"]
    assert spine.has_events.tolist() == [True]


@pytest.fixture
def offline_sample(tmp_path):
    db_path = tmp_path / "builder.sqlite3"
    _create_mock_db(db_path)
    goals = {"goal_line": {"closing": {"line": 2.5, "over": 1.9, "under": 1.9}}}
    territory = {"home_id": "h", "raw": {"data": {"teams": [
        {"team": {"id": "a"}, "territory": {"field_tilt": 40, "box_entries": 12}},
        {"team": {"id": "h"}, "territory": {"field_tilt": 60, "box_entries": 21}},
    ]}}}
    with closing(sqlite3.connect(db_path)) as db:
        db.executescript("""
            CREATE TABLE fixture_odds_multi (fixture_id INTEGER, odds_json TEXT);
            CREATE TABLE fixture_events (fixture_id INTEGER, events_json TEXT);
            CREATE TABLE tm_clubs (tm_club_id TEXT, club_name TEXT, leagues TEXT);
            CREATE TABLE tm_coach_tenures (tm_club_id TEXT, coach_id TEXT, coach_name TEXT, start_date TEXT, end_date TEXT);
            CREATE TABLE tm_player_roster (tm_player_id TEXT, season TEXT, market_value_eur REAL);
            CREATE TABLE tm_player_absences_history (tm_player_id TEXT, absence_type TEXT, from_date TEXT, until_date TEXT);
            CREATE TABLE player_links (espn_athlete_id TEXT, espn_name TEXT, tm_player_id TEXT, tm_name TEXT, match_method TEXT);
            INSERT INTO player_links VALUES ('test-espn', 'Test', 'test-tm', 'Test', 'manual');
            CREATE TABLE match_links (match_id TEXT, espn_id TEXT, api_id TEXT, duplicate_api_ids TEXT);
            INSERT INTO match_links VALUES ('ESPN-401888', '401888', '1002', '["2002"]');
            UPDATE fixtures SET home_corners=0, away_corners=0, home_yellows=0, away_yellows=0,
                home_reds=0, away_reds=0, home_goals=2, away_goals=0 WHERE fixture_id=1002;
            UPDATE web_odds_5d SET events_json='[]' WHERE fixture_id=1002;
            INSERT INTO fixture_events VALUES (1002, '[]');
            INSERT INTO fixture_events VALUES (2002, '[{"minute": 10, "type": "goal", "team": "home"},
                {"minute": 20, "type": "goal", "team": "home"}]');
            INSERT INTO fixtures (fixture_id, league_id, kickoff_utc, season, status, home_team, away_team) VALUES
                (3001, 99, '2026-02-01T16:30:00+00:00', '25/26', 'finished', 'Real Madrid', 'Other A'),
                (3002, 99, '2026-02-01T17:00:00+00:00', '25/26', 'finished', 'Real Madrid', 'Other B'),
                (3003, 99, '2026-02-03T19:00:00+00:00', '25/26', 'scheduled', 'Real Madrid', 'Other C');
        """)
        db.execute("INSERT INTO fixture_odds VALUES (1002, ?, NULL, NULL)", (json.dumps(goals),))
        db.execute("UPDATE pitch_raw SET payload=? WHERE pitch_id='m_p002' AND kind='advanced'",
                   (json.dumps(territory),))
        db.commit()

    dataset = build_big5_v2_dataset(db_path=db_path, out_path=tmp_path / "sample.parquet", checkpoint_dir=tmp_path)
    checkpoint = joblib.load(tmp_path / "sample_state.joblib")
    pending = next(item["payload"] for item in checkpoint["history_buffer"]["pending"] if item["event_id"] == 1002)
    return dataset, pending


def test_offline_pitch_territory_falls_back_to_pitch_raw(offline_sample):
    _, pending = offline_sample
    assert pending["pitch_ex"] == (60.0, 40.0, 21.0, 12.0)


def test_offline_schedule_excludes_immature_history_and_keeps_future_cup(offline_sample):
    dataset, _ = offline_sample
    target = dataset[dataset.match_id.eq(1002)]
    assert set(target.games_7d_dir) == {-1.0, 1.0}
    assert set(target.games_14d_dir) == {-1.0, 1.0}
    assert set(target.sandwich_euro_dir) == {-1.0, 1.0}
    # 大小球总盘 h_sign=a_sign=+1，主队距 3001（150min 成熟）休 150/1440 天，客队无历史默认 7 天。
    assert max(target.rest_days_dir) == pytest.approx(7 + 150 / 1440)


def test_offline_events_fall_back_to_duplicate_when_canonical_empty(offline_sample):
    _, pending = offline_sample
    assert pending["ev11"]["has_ev11"] == 1.0
    assert pending["ev11"]["h_g90"] == 2.0
