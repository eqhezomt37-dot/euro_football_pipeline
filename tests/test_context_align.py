"""阶段 2（前置 2）零泄露上下文对齐与清洗单元测试。"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from model.features.context_align import (
    align_tm_espn_players,
    build_unified_absences,
    classify_absence_reason,
    compute_absence_decay,
    compute_match_referee_features,
)


def _create_context_mock_db(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE tm_player_roster (
            tm_player_id TEXT, player_name TEXT, player_slug TEXT,
            tm_club_id TEXT, team_id TEXT, league TEXT, season TEXT,
            appearances INTEGER, minutes INTEGER, market_value TEXT,
            market_value_eur INTEGER, fetched_at TEXT
        );
        CREATE TABLE tm_absences_snapshot (
            snapshot_date TEXT, league TEXT, absence_type TEXT, tm_player_id TEXT,
            player_name TEXT, position TEXT, tm_club_id TEXT, club_name TEXT,
            team_id TEXT, reason TEXT, until_date TEXT, matches_missed INTEGER,
            market_value TEXT, fetched_at TEXT
        );
        CREATE TABLE tm_player_absences_history (
            tm_player_id TEXT, player_name TEXT, absence_type TEXT, season TEXT,
            competition TEXT, reason TEXT, from_date TEXT, until_date TEXT,
            days INTEGER, games_missed INTEGER, fetched_at TEXT
        );
        CREATE TABLE context_raw (
            source TEXT, competition TEXT, season TEXT, match_id TEXT,
            kind TEXT, payload TEXT, fetched_at TEXT
        );
        """
    )

    # 球员 1：同联赛精确对齐；球员 2：德甲转会到英超，触发全局兜底对齐
    cur.execute(
        "INSERT INTO tm_player_roster VALUES ('tm1', 'Bukayo Saka', 'saka', 'c1', 't1', '英超', '2024-25', 25, 2100, '100m', 100000000, '2025-01-01')"
    )
    cur.execute(
        "INSERT INTO tm_player_roster VALUES ('tm2', 'Florian Wirtz', 'wirtz', 'c2', 't2', '德甲', '2024-25', 20, 1700, '120m', 120000000, '2025-01-01')"
    )
    cur.execute(
        "INSERT INTO context_raw VALUES ('ESPN', '英超', '2024-25', 'e1', 'summary', ?, '2025-01-02')",
        (
            json.dumps(
                {
                    "rosters": [
                        {
                            "team": {"displayName": "Arsenal"},
                            "roster": [
                                {"athlete": {"id": "ath1", "displayName": "Bukayo Saka"}},
                                {"athlete": {"id": "ath2", "displayName": "Florian Wirtz"}},
                                {"athlete": {"id": "ath3", "displayName": "Unknown Youth"}},
                            ],
                        }
                    ]
                }
            ),
        ),
    )

    # 伤停：包含未来日期（验证 as_of_date 零泄露过滤）
    cur.execute(
        "INSERT INTO tm_player_absences_history VALUES ('tm1', 'Bukayo Saka', 'injury', '24/25', '英超', 'Hamstring injury', '2025-01-01', '2025-01-10', 9, 2, '2025-01-11')"
    )
    cur.execute(
        "INSERT INTO tm_player_absences_history VALUES ('tm1', 'Bukayo Saka', 'injury', '24/25', '英超', 'Cruciate ligament tear', '2025-03-01', '2025-06-01', 90, 15, '2025-06-02')"
    )
    cur.execute(
        "INSERT INTO tm_absences_snapshot VALUES ('2025-01-05', '英超', 'suspension', 'tm99', 'New Signing', 'MF', 'c1', 'Arsenal', 't1', 'Yellow card suspension', '2025-01-12', 1, '10m', '2025-01-05')"
    )

    # 裁判：PitchAPI 优先 + ESPN 兜底
    cur.execute(
        "INSERT INTO context_raw VALUES ('PitchAPI', '英超', '2024/2025', 'p1', 'referee', ?, '2025-01-02')",
        (json.dumps({"referee": "Michael Oliver"}),),
    )
    cur.execute(
        "INSERT INTO context_raw VALUES ('PitchAPI', '英超', '2024/2025', 'p1', 'stats', ?, '2025-01-02')",
        (json.dumps({"periods": [{"period": "All", "groups": [{"items": [{"key": "fouls", "home": 10, "away": 12}]}]}]}),),
    )
    cur.execute(
        "INSERT INTO context_raw VALUES ('ESPN', '英超', '2024-25', 'e2', 'referee', ?, '2025-01-10')",
        (json.dumps({"referee": "Dr. Michael Oliver"}),),
    )

    conn.commit()
    conn.close()


def test_player_alignment_and_absence_decay(tmp_path: Path) -> None:
    db = tmp_path / "ctx.sqlite3"
    _create_context_mock_db(db)

    aligned = align_tm_espn_players(db)
    by_id = aligned.set_index("espn_athlete_id")
    assert by_id.loc["ath1", "tm_player_id"] == "tm1"
    assert by_id.loc["ath1", "match_scope"] == "team_exact"
    assert by_id.loc["ath2", "tm_player_id"] == "tm2"
    assert by_id.loc["ath2", "match_scope"] == "global_fallback"
    assert by_id.loc["ath3", "match_scope"] == "unmatched"

    assert classify_absence_reason("suspension", "Yellow card suspension") == "suspension"
    assert classify_absence_reason("injury", "Cruciate ligament tear") == "knee_acl"
    assert classify_absence_reason("injury", "Hamstring injury") == "muscle_injury"
    assert classify_absence_reason("injury", "Corona virus") == "illness"
    assert classify_absence_reason("injury", "Ankle sprain") == "other_injury"

    fresh = compute_absence_decay(10, appearances=20)
    chronic = compute_absence_decay(60, appearances=20)
    cold = compute_absence_decay(10, appearances=0)
    assert fresh["injury_stage"] == "fresh" and fresh["decay_weight"] == 1.0
    assert chronic["injury_stage"] == "chronic" and chronic["decay_weight"] < 0.5
    assert cold["is_cold_start"] is True and cold["cold_start_weight"] == 0.5

    # 验证 as_of_date 严格过滤未来伤停
    abs_df = build_unified_absences(db, as_of_date="2025-01-15")
    assert len(abs_df) == 2
    assert "knee_acl" not in set(abs_df["category"])


def test_referee_baseline_zero_leakage(tmp_path: Path) -> None:
    db = tmp_path / "ctx.sqlite3"
    _create_context_mock_db(db)

    spine = pd.DataFrame(
        [
            {
                "fixture_id": 1,
                "league": "英超",
                "kickoff_utc": "2025-01-01T15:00:00+00:00",
                "status": "finished",
                "pitch_id": "p1",
                "espn_event_id": "e1",
                "home_yellows": 3,
                "home_reds": 0,
                "away_yellows": 4,
                "away_reds": 0,
            },
            {
                "fixture_id": 2,
                "league": "英超",
                "kickoff_utc": "2025-01-01T15:00:00+00:00",
                "status": "finished",
                "pitch_id": None,
                "espn_event_id": "e2",
                "home_yellows": 1,
                "home_reds": 0,
                "away_yellows": 1,
                "away_reds": 0,
            },
            {
                "fixture_id": 3,
                "league": "英超",
                "kickoff_utc": "2025-01-15T20:00:00+00:00",
                "status": "finished",
                "pitch_id": None,
                "espn_event_id": "e2",
                "home_yellows": 2,
                "home_reds": 0,
                "away_yellows": 2,
                "away_reds": 0,
            },
            {
                "fixture_id": 4,
                "league": "英超",
                "kickoff_utc": "2025-01-16T20:00:00+00:00",
                "status": "scheduled",
                "pitch_id": None,
                "espn_event_id": None,
                "referee": "Dr. Michael Oliver",
                "home_yellows": np.nan,
                "home_reds": np.nan,
                "away_yellows": np.nan,
                "away_reds": np.nan,
            },
        ]
    )

    res = compute_match_referee_features(spine, db_path=db, prior_matches=10.0)
    r1 = res.loc[res["fixture_id"] == 1].iloc[0]
    r2 = res.loc[res["fixture_id"] == 2].iloc[0]
    r3 = res.loc[res["fixture_id"] == 3].iloc[0]

    # 同时间戳的第 1、2 场均不可见彼此历史（hist_n == 0）
    assert r1["ref_hist_n"] == 0
    assert r2["ref_hist_n"] == 0
    assert r1["referee_norm"] == "michael oliver"
    assert r2["referee_norm"] == "michael oliver"

    # 第 3 场严格看到前 2 场（7 + 2 = 9 牌，均值 4.5）
    assert r3["ref_hist_n"] == 2
    expected_bayes = (10.0 * 4.5 + 9.0) / (10.0 + 2.0)
    assert np.isclose(r3["ref_eff_cards_bayes"], expected_bayes, atol=1e-3)
    assert np.isclose(r3["ref_fouls_bayes"], 22.0, atol=1e-3)
    r4 = res.loc[res["fixture_id"] == 4].iloc[0]
    assert r4["referee_norm"] == "michael oliver"
    assert not np.isclose(r4["ref_eff_cards_bayes"], 4.0)


def test_referee_cards_fall_back_to_fivedollar_events(tmp_path: Path) -> None:
    db = tmp_path / "events.sqlite3"
    _create_context_mock_db(db)
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE source_raw(source TEXT, league TEXT, season TEXT, source_id TEXT, payload TEXT, fetched_at TEXT)")
    conn.execute(
        "INSERT INTO source_raw VALUES ('5Dollar','英超','24/25','10',?, '2025-01-01')",
        (json.dumps({"data": {"events": [
            # 同球员同分钟黄+红才按两黄变红扣 1 点（无 player_id 不启发式误扣）
            {"team": "home", "minute": 30, "type": "yellow_card", "player_id": "p1"},
            {"team": "home", "minute": 30, "type": "red_card", "player_id": "p1"},
        ]}}),),
    )
    conn.commit()
    conn.close()
    spine = pd.DataFrame([
        {"fixture_id": 10, "league": "英超", "kickoff_utc": "2025-01-01T15:00:00+00:00",
         "status": "finished", "pitch_id": None, "espn_event_id": None, "referee": "Test Ref",
         "home_yellows": 2, "home_reds": 1, "away_yellows": 1, "away_reds": 0},
        {"fixture_id": 11, "league": "英超", "kickoff_utc": "2025-01-10T15:00:00+00:00",
         "status": "scheduled", "pitch_id": None, "espn_event_id": None, "referee": "Test Ref",
         "home_yellows": np.nan, "home_reds": np.nan, "away_yellows": np.nan, "away_reds": np.nan},
    ])
    result = compute_match_referee_features(spine, db_path=db, prior_matches=1.0)
    upcoming = result.loc[result.fixture_id.eq(11)].iloc[0]
    assert upcoming["ref_hist_n"] == 1
    assert np.isclose(upcoming["ref_eff_cards_bayes"], 4.0)


def test_align_tm_espn_players_prefers_player_links_table(tmp_path):
    db = tmp_path / "links.sqlite3"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE player_links ("
        "tm_player_id TEXT, espn_athlete_id TEXT, tm_name TEXT, espn_name TEXT, "
        "match_method TEXT, confidence TEXT, matched_team_id TEXT, matched_season TEXT, updated_at TEXT)"
    )
    conn.execute(
        "INSERT INTO player_links VALUES ('9001', 'ath_9001', 'B. Saka', 'Bukayo Saka', 'team_season_exact', 'high', 'T1', '2026-27', '2026-11-28')"
    )
    conn.commit()
    conn.close()

    df = align_tm_espn_players(db)
    assert len(df) == 1
    assert df.loc[0, "espn_athlete_id"] == "ath_9001"
    assert df.loc[0, "tm_player_id"] == "9001"
    assert df.loc[0, "match_scope"] == "team_season_exact"
