"""阶段 1（前置 1）统一比赛对齐脊柱单元测试。"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from model.features.match_spine import build_match_spine, summarize_alignment


def _create_mock_db(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE fixtures (
            fixture_id INTEGER PRIMARY KEY, league_id INTEGER, kickoff_utc TEXT,
            season TEXT, status TEXT, home_id INTEGER, home_team TEXT,
            away_id INTEGER, away_team TEXT, home_corners INTEGER, away_corners INTEGER,
            home_yellows INTEGER, away_yellows INTEGER, home_reds INTEGER, away_reds INTEGER,
            home_goals INTEGER, away_goals INTEGER, raw_json TEXT, fetched_at TEXT
        );
        CREATE TABLE fd_matches (
            match_id TEXT PRIMARY KEY, season TEXT, league TEXT, div_code TEXT,
            match_date TEXT, kickoff_utc TEXT, home_team TEXT, away_team TEXT,
            referee TEXT, fthg INTEGER, ftag INTEGER, hthg INTEGER, htag INTEGER,
            hs INTEGER, as_ INTEGER, hst INTEGER, ast INTEGER, hf INTEGER, af INTEGER,
            hc INTEGER, ac INTEGER, hy INTEGER, ay INTEGER, hr INTEGER, ar INTEGER,
            b365h REAL, b365d REAL, b365a REAL, b365ch REAL, b365cd REAL, b365ca REAL,
            psh REAL, psd REAL, psa REAL, psch REAL, pscd REAL, psca REAL,
            ahh REAL, b365ahh REAL, b365aha REAL, ahch REAL, b365cahh REAL, b365caha REAL,
            pcahh REAL, pcaha REAL, b365_o25 REAL, b365_u25 REAL, b365c_o25 REAL,
            b365c_u25 REAL, p_o25 REAL, p_u25 REAL, pc_o25 REAL, pc_u25 REAL,
            raw_json TEXT, fetched_at TEXT
        );
        CREATE TABLE context_raw (
            source TEXT, competition TEXT, season TEXT, match_id TEXT,
            kind TEXT, payload TEXT, fetched_at TEXT
        );
        CREATE TABLE source_raw (
            source TEXT, league TEXT, season TEXT, source_id TEXT,
            payload TEXT, fetched_at TEXT
        );
        CREATE TABLE pitch_raw (
            match_id TEXT, pitch_id TEXT, kind TEXT, payload TEXT, fetched_at TEXT
        );
        CREATE TABLE fixture_odds (
            fixture_id INTEGER PRIMARY KEY, bet365_json TEXT, raw_json TEXT, fetched_at TEXT
        );
        CREATE TABLE web_odds_5d (
            fixture_id INTEGER PRIMARY KEY, league TEXT, season TEXT, kickoff_utc TEXT,
            home_team TEXT, away_team TEXT, fd_match_id TEXT, espn_id TEXT,
            score_json TEXT, bet365_json TEXT, estimated_half_json TEXT,
            source_url TEXT, fetched_at TEXT, events_json TEXT
        );
        CREATE TABLE titan_corner_odds (
            titan_match_id INTEGER PRIMARY KEY, league TEXT, season TEXT, kickoff_utc TEXT,
            home_team TEXT, away_team TEXT, fivedollar_id TEXT, bookmaker TEXT,
            corner_ah_open_line REAL, corner_ah_open_h REAL, corner_ah_open_a REAL,
            corner_ah_close_line REAL, corner_ah_close_h REAL, corner_ah_close_a REAL,
            corner_ou_open_line REAL, corner_ou_open_o REAL, corner_ou_open_u REAL,
            corner_ou_close_line REAL, corner_ou_close_o REAL, corner_ou_close_u REAL,
            corner_ou_half_close_line REAL, corner_ou_half_close_o REAL, corner_ou_half_close_u REAL,
            raw_json TEXT, fetched_at TEXT
        );
        """
    )

    # 比赛 1（英超 24/25）：通过 context_raw 对齐 ESPN & PitchAPI + fd_matches + titan_corner
    cur.execute(
        """INSERT INTO fixtures VALUES
        (1001, 4160026622, '2025-01-15T20:00:00+00:00', '24/25', 'finished',
         1, 'Arsenal', 2, 'Chelsea', 6, 4, 2, 3, 0, 0, 2, 1, NULL, '2025-01-16')"""
    )
    cur.execute(
        """INSERT INTO fd_matches (match_id, season, league, match_date, kickoff_utc, home_team, away_team,
            b365ch, b365cd, b365ca, psch, pscd, psca, ahch, b365cahh, b365caha, pcahh, pcaha, b365c_o25, b365c_u25)
        VALUES ('FD-2425-E0:2025-01-15:Arsenal:Chelsea', '2425', '英超', '2025-01-15',
            '2025-01-15T20:00:00+00:00', 'Arsenal', 'Chelsea',
            1.90, 3.50, 4.00, 1.95, 3.60, 4.10, -0.5, 1.92, 1.98, 1.94, 1.96, 1.85, 2.05)"""
    )
    cur.execute(
        "INSERT INTO context_raw VALUES ('ESPN', '英超', '2024-25', '700001', 'fixture', ?, '2025-01-16')",
        (json.dumps({"id": "700001", "date": "2025-01-15T20:00Z", "name": "Chelsea at Arsenal"}),),
    )
    cur.execute(
        "INSERT INTO context_raw VALUES ('ESPN', '英超', '2024-25', '700001', 'summary', '{}', '2025-01-16')"
    )
    cur.execute(
        "INSERT INTO context_raw VALUES ('PitchAPI', '英超', '2024/2025', 'm_p001', 'fixture', ?, '2025-01-16')",
        (json.dumps({
            "id": "m_p001", "time_utc": "2025-01-15T20:00:00Z",
            "home_team": {"id": "t_1", "name": "Arsenal"},
            "away_team": {"id": "t_2", "name": "Chelsea"},
        }),),
    )
    cur.execute(
        "INSERT INTO context_raw VALUES ('PitchAPI', '英超', '2024/2025', 'm_p001', 'stats', '{}', '2025-01-16')"
    )
    cur.execute(
        "INSERT INTO context_raw VALUES ('PitchAPI', '英超', '2024/2025', 'm_p001', 'coach', '{}', '2025-01-16')"
    )
    cur.execute(
        "INSERT INTO fixture_odds VALUES (1001, '{}', '{}', '2025-01-16')"
    )
    cur.execute(
        "INSERT INTO titan_corner_odds (titan_match_id, league, season, kickoff_utc, home_team, away_team, fivedollar_id) VALUES (9001, '英超', '24/25', '2025-01-15T20:00:00+00:00', 'Arsenal', 'Chelsea', '1001')"
    )

    # 比赛 2（西甲 25/26）：测试 pitch_raw（ESPN-xxx）与 web_odds_5d 合并消除存储分裂
    cur.execute(
        """INSERT INTO fixtures VALUES
        (1002, 4212821298, '2026-02-01T19:00:00+00:00', '25/26', 'finished',
         3, 'Real Madrid', 4, 'Barcelona', 5, 5, 1, 2, 0, 0, 3, 2, NULL, '2026-02-02')"""
    )
    cur.execute(
        "INSERT INTO web_odds_5d (fixture_id, league, season, espn_id, events_json) VALUES (1002, '西甲', '25/26', '401888', '[{\"type\":\"goal\"}]')"
    )
    cur.execute(
        "INSERT INTO pitch_raw VALUES ('ESPN-401888', 'm_p002', 'advanced', '{}', '2026-02-02')"
    )
    cur.execute(
        "INSERT INTO pitch_raw VALUES ('ESPN-401888', 'm_p002', 'fixture', ?, '2026-02-02')",
        (json.dumps({"data": {"referee": {"name": "Gil Manzano"}}}),),
    )

    conn.commit()
    conn.close()


def test_build_match_spine_and_summarize(tmp_path: Path) -> None:
    db = tmp_path / "mock.sqlite3"
    _create_mock_db(db)

    df = build_match_spine(db_path=db)
    assert len(df) == 2

    m1 = df.loc[df["fixture_id"] == 1001].iloc[0]
    assert (m1["home_id"], m1["away_id"], m1["away_team"]) == (1, 2, "Chelsea")
    assert m1["league"] == "英超"
    assert m1["season"] == "2024-25"
    assert m1["fd_match_id"] == "FD-2425-E0:2025-01-15:Arsenal:Chelsea"
    assert m1["b365ch"] == 1.90
    assert m1["espn_event_id"] == "700001"
    assert bool(m1["espn_has_summary"]) is True
    assert m1["pitch_id"] == "m_p001"
    assert bool(m1["has_pitch_stats"]) is True
    assert bool(m1["has_pitch_coach"]) is True
    assert bool(m1["has_pitch_adv"]) is False
    assert bool(m1["has_fixture_odds"]) is True
    assert bool(m1["has_titan_corner"]) is True

    m2 = df.loc[df["fixture_id"] == 1002].iloc[0]
    assert m2["league"] == "西甲"
    assert m2["season"] == "2025-26"
    assert m2["espn_event_id"] == "401888"
    assert m2["pitch_id"] == "m_p002"
    assert bool(m2["has_pitch_adv"]) is True
    assert bool(m2["has_pitch_referee"]) is True
    assert bool(m2["has_web_odds_5d"]) is True
    assert bool(m2["has_events"]) is True

    summary = summarize_alignment(df)
    assert len(summary) == 2
    assert set(summary["league"]) == {"英超", "西甲"}
    assert (summary["total"] == 1).all()


def test_duplicate_api_fixture_ids_are_removed(tmp_path: Path) -> None:
    db = tmp_path / "duplicate.sqlite3"
    _create_mock_db(db)
    conn = sqlite3.connect(db)
    conn.execute(
        "INSERT INTO fixtures VALUES (3308019339, 4160026622, '2025-02-01T15:00:00+00:00', '24/25', 'finished', "
        "3, 'Atletico Madrid', 4, 'Sevilla', 5, 3, 2, 2, 0, 0, 1, 0, NULL, '2025-02-02')"
    )
    conn.execute("CREATE TABLE match_links(match_id TEXT, season TEXT, league TEXT, espn_id TEXT, api_id TEXT, duplicate_api_ids TEXT)")
    conn.execute("INSERT INTO match_links VALUES ('canonical', '24/25', '西甲', 'e1', '2716010485', '[\"3308019339\"]')")
    conn.commit()
    conn.close()

    spine = build_match_spine(db_path=db, leagues=["英超"])
    assert 3308019339 not in set(spine.fixture_id.astype(int))
