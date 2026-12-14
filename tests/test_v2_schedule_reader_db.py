import json
import sqlite3
from pathlib import Path

import pytest

from core.common import open_readonly_db
from core.pitch_data import add_pitch
from export.big5_report import big5_rows
from model.features import v2_schedule_reader as reader


def _make_db(db_path: Path) -> tuple[dict, dict]:
    """创建仅含一场已完赛赛事的最小只读主库样本。"""
    event = {
        "id": "100", "date": "2026-08-15T17:30Z",
        "competitions": [{"competitors": [
            {"homeAway": "home", "id": "home-id", "score": "2"},
            {"homeAway": "away", "id": "away-id", "score": "1"},
        ]}],
    }
    summary = {
        "gameInfo": {"officials": [], "venue": {"fullName": "Test Ground"}},
        "rosters": [
            {"team": {"id": "home-id"}, "formation": "4-4-2", "roster": [
                {"athlete": {"id": "player-1", "displayName": "A. Player"}, "position": {"abbreviation": "F"},
                 "jersey": "9", "starter": True, "subbedIn": False, "subbedOut": False,
                 "stats": [{"name": "appearances", "value": 1}]},
            ]},
            {"team": {"id": "away-id"}, "formation": "3-5-2", "roster": []},
        ],
        "boxscore": {"teams": []},
    }
    espn = {"event": event, "summary": summary}
    api = {"success": 1, "data": {
        "id": "api-1", "kickoff_utc": event["date"], "round": 1,
        "teams": {"home": {"id": "home-api", "name": "Home FC"},
                  "away": {"id": "away-api", "name": "Away FC"}},
        "goals": {"home": 2, "away": 1}, "odds": {
            "asian_handicap": {"closing": {"line": -0.25}},
            "goal_line": {"closing": {"line": 2.5}},
        },
    }}
    conn = sqlite3.connect(db_path)
    conn.executescript("""
        CREATE TABLE match_links (
            match_id TEXT PRIMARY KEY, season TEXT NOT NULL, league TEXT NOT NULL,
            espn_id TEXT NOT NULL, api_id TEXT NOT NULL, duplicate_api_ids TEXT
        );
        CREATE TABLE source_raw (
            source TEXT, league TEXT, season TEXT, source_id TEXT, payload TEXT NOT NULL,
            fetched_at TEXT NOT NULL, PRIMARY KEY(source, source_id)
        );
        CREATE TABLE pitch_raw (
            match_id TEXT NOT NULL, pitch_id TEXT NOT NULL, kind TEXT NOT NULL,
            payload TEXT NOT NULL, fetched_at TEXT NOT NULL, PRIMARY KEY(match_id, kind)
        );
        INSERT INTO match_links VALUES ('ESPN-100', '2026-27', '英超', '100', 'api-1', '');
    """)
    conn.execute("INSERT INTO source_raw VALUES ('ESPN', '英超', '26/27', '100', ?, '')", (json.dumps(espn),))
    conn.execute("INSERT INTO source_raw VALUES ('5Dollar', '英超', '26/27', 'api-1', ?, '')", (json.dumps(api),))
    conn.commit()
    conn.close()
    return espn, api


def test_loads_readonly_db_without_csv_directory(tmp_path):
    db_path = tmp_path / "data" / "europe_football.sqlite3"
    db_path.parent.mkdir()
    _make_db(db_path)
    assert not (tmp_path / "output").exists()

    state = reader.load_v2_history_state(tmp_path)

    assert len(state["odds_rows"]) == 1
    assert state["odds_rows"][0]["主让球"] == "-0.25"
    assert state["match_by_id"]["ESPN-100"]["主队阵型"] == "4–4–2"
    assert state["max_round_by_league"]["英超"] == 1
    assert state["player_name_to_pid"]["Home FC"]["a player"] == "player-1"
    assert state["player_shirt_to_pid"]["Home FC"]["9"] == "player-1"
    assert state["player_stats_hist"] == {"player-1"}

    conn = open_readonly_db(db_path)
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM match_links")
    conn.close()


def test_rows_match_big5_export_source_logic(tmp_path):
    db_path = tmp_path / "europe_football.sqlite3"
    _make_db(db_path)
    state = reader.load_v2_history_state(tmp_path, db_path=db_path)

    conn = open_readonly_db(db_path)
    conn.row_factory = sqlite3.Row
    expected_odds, expected_matches, expected_players = big5_rows(conn)
    add_pitch(conn, expected_matches)
    conn.close()
    csv_values = reader._csv_values
    exported_odds = [{key: value for key, value in row.items() if not key.startswith("_")}
                     for row in state["odds_rows"]]
    assert exported_odds == [csv_values(row) for row in expected_odds]
    assert state["match_by_id"] == {
        row["比赛ID"]: csv_values(row) for row in expected_matches
    }

    names, shirts, known = {}, {}, set()
    for row in expected_players:
        player_id = "" if row.get("球员ID") is None else str(row["球员ID"])
        team = str(row.get("球队") or "")
        name = str(row.get("球员原名") or "")
        shirt = "" if row.get("球衣号") is None else str(row["球衣号"]).strip()
        if team and name:
            names.setdefault(team, {})[reader.normalize_player_name(name)] = player_id
        if team and shirt:
            shirts.setdefault(team, {})[shirt] = player_id
        if float(row.get("出场") or 0) > 0:
            known.add(player_id)
    assert dict(state["player_name_to_pid"]) == names
    assert dict(state["player_shirt_to_pid"]) == shirts
    assert state["player_stats_hist"] == known


def test_history_cache_invalidates_when_database_changes(tmp_path):
    db_path = tmp_path / "europe_football.sqlite3"
    espn, _ = _make_db(db_path)
    reader._HISTORY_STATE_CACHE.clear()

    first = reader.load_v2_history_state(tmp_path, db_path=db_path)
    assert reader.load_v2_history_state(tmp_path, db_path=db_path) is first

    espn["summary"]["rosters"][0]["formation"] = "4-3-3"
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE source_raw SET payload=? WHERE source='ESPN'", (json.dumps(espn),))
    conn.commit()
    conn.close()

    updated = reader.load_v2_history_state(tmp_path, db_path=db_path)
    assert updated is not first
    assert updated["match_by_id"]["ESPN-100"]["主队阵型"] == "4–3–3"
