import csv
import sqlite3
import warnings
from datetime import datetime, timezone
from pathlib import Path

import pytest

from core.common import normalize_season
from core.team_lookup import loose_key, translate_name
from model.features import v2_prematch as prematch


def test_fifa_chinese_and_english_team_keys_and_window(tmp_path):
    csv_path = tmp_path / "fifa.csv"
    rows = [
        {
            "赛季": "2026-27", "窗口结束日期": "2026-11-18", "球队": team,
            "FIFA窗口征召人数": "8", "FIFA窗口主力出场人数": "5",
            "FIFA窗口跨洲出场人数": "2", "FIFA窗口国脚累计分钟": "2400",
        }
        for team in ("阿森纳", "切尔西", "Team 2")
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    assert loose_key("阿森纳") == ""
    target_names = {"阿森纳", "切尔西", "Team 2"}
    windows = prematch._load_fifa_windows({"team"}, target_names, csv_path)
    season = normalize_season("2026-27")

    for team in target_names:
        within_window = prematch._fifa_window_features(
            windows, team, season, datetime(2026, 11, 22, tzinfo=timezone.utc)
        )
        outside_window = prematch._fifa_window_features(
            windows, team, season, datetime(2026, 12, 4, tzinfo=timezone.utc)
        )
        assert all(value > 0 for value in within_window)
        assert outside_window == (0.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    ("tm_name", "league", "expected"),
    [
        ("Stade Brestois 29", "法甲", "布雷斯特"),
        ("RC Strasbourg Alsace", "法甲", "斯特拉斯堡"),
        ("RCD Espanyol Barcelona", "西甲", "西班牙人"),
    ],
)
def test_tm_coach_club_aliases_translate_exactly(tm_name, league, expected):
    assert translate_name(tm_name, league=league) == expected


def _absence_snapshot(snapshot_date):
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE tm_absences_snapshot (
            tm_player_id TEXT, absence_type TEXT, until_date TEXT,
            fetched_at TEXT, snapshot_date TEXT
        );
        CREATE TABLE tm_player_absences_history (
            tm_player_id TEXT, absence_type TEXT, from_date TEXT, until_date TEXT
        );
        """
    )
    conn.execute(
        "INSERT INTO tm_absences_snapshot VALUES (?, ?, ?, ?, ?)",
        ("p1", "injury", "2026-11-30", f"{snapshot_date}T10:00:00Z", snapshot_date),
    )
    conn.execute(
        "INSERT INTO tm_player_absences_history VALUES (?, ?, ?, ?)",
        ("p1", "injury", "2026-11-01", "2026-11-30"),
    )
    return conn


def test_tm_absence_stale_snapshot_warns_without_changing_values():
    expected = {"p1": [("2026-11-01", "2026-11-30", "inj")]}
    cutoff = datetime(2026, 11, 10, 12, tzinfo=timezone.utc)

    stale = _absence_snapshot("2026-11-01")
    try:
        with pytest.warns(RuntimeWarning, match="已过期 9 天"):
            stale_result = prematch._load_tm_absences(stale.cursor(), "v3", cutoff)
    finally:
        stale.close()

    fresh = _absence_snapshot("2026-11-08")
    try:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            fresh_result = prematch._load_tm_absences(fresh.cursor(), "v3", cutoff)
        assert not captured
    finally:
        fresh.close()

    assert stale_result == expected
    assert fresh_result == expected
