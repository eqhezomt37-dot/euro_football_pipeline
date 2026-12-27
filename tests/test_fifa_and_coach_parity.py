import csv
import sqlite3
import warnings
from datetime import datetime, timezone
from pathlib import Path

import pytest

from core.common import normalize_season
from core.team_lookup import loose_key, translate_name
from model.features import v2_prematch as prematch
from test_ckpt_only_parity import fixture_db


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


@pytest.mark.parametrize(("delta", "allowed"), [(-1, True), (0, True), (1, False)])
def test_strict_fifa_maturity_from_csv_at_seconds(tmp_path, delta, allowed):
    from datetime import timedelta
    cutoff = datetime(2024, 11, 22, 11, tzinfo=timezone.utc)
    ko = cutoff + timedelta(hours=5)
    row = {"赛季": "2024-25", "球队": "阿森纳", "窗口结束日期": "2024-11-19",
           "FIFA窗口征召人数": 8, "FIFA窗口出场人数": 7, "FIFA窗口主力出场人数": 5,
           "FIFA窗口跨洲出场人数": 2, "FIFA窗口国脚累计分钟": 2400, "FIFA窗口主力累计分钟": 1800,
           "最晚国脚出场UTC": (cutoff - timedelta(minutes=150) + timedelta(seconds=delta)).isoformat()}
    path = tmp_path / "load.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    windows = prematch._load_fifa_windows(set(), {"阿森纳"}, path)
    args = (windows, "阿森纳", normalize_season(row["赛季"]), ko)
    expected = (8., 5., 2., 2.4)
    assert prematch._fifa_window_features(*args) == expected  # 旧调用不受影响
    if allowed:
        assert prematch._fifa_window_features(*args, decision_cutoff_utc=cutoff) == expected
    else:
        with pytest.raises(ValueError, match="成熟"):
            prematch._fifa_window_features(*args, decision_cutoff_utc=cutoff)


@pytest.mark.parametrize(("stamp", "has_load", "accept"), [
    ("", True, False), ("bad-utc", True, False), ("2024-11-10", True, False),
    ("", False, True), ("bad-utc", False, False)])
def test_strict_fifa_missing_timestamp_distinguishes_real_zero(stamp, has_load, accept):
    from model.features.v2_loaders import fifa_window_features
    cutoff = datetime(2024, 11, 12, 11, tzinfo=timezone.utc)
    row = dict(end_dt=datetime(2024, 11, 11), callups=0, starters=0, longhaul=0, mins=0,
               has_load=has_load, latest_appearance_utc=stamp)
    if accept:
        assert fifa_window_features([row], cutoff, cutoff) == (0., 0., 0., 0.)
    else:
        with pytest.raises(ValueError):
            fifa_window_features([row], cutoff, cutoff)


def test_strict_coach_first_day_conflicts_and_overlap_permutations():
    from itertools import permutations
    from model.features.v2_loaders import select_active_coach_asof, coach_cutoff_day
    old = ("a", "旧帅", "2022-06-01", "2023-03-19")
    single = ("b", "Patrick McCarthy", "2023-03-19", "")
    dual = ("c", "Ray Lewington", "2023-03-19", "")
    assert select_active_coach_asof([single, dual], "2023-03-19") is None
    assert select_active_coach_asof([old, single, dual], "2023-03-19") == "a"
    assert select_active_coach_asof([single, single], "2023-03-20") == "b"
    assert select_active_coach_asof([single, dual], "2023-03-20") is None
    assert select_active_coach_asof([("z", "未知", "", "")], "2023-03-20") is None
    overlapping = (("x", "早", "2022-06-01", ""), ("y", "晚", "2023-02-15", ""), single)
    assert {select_active_coach_asof(order, "2023-03-19") for order in permutations(overlapping)} == {"y"}
    assert str(coach_cutoff_day("2024-10-27T00:30Z", "2024-10-26T11:00Z", "英超")) == "2024-10-26"


def test_strict_six_source_reuses_builder_without_refitting_and_refuses_overwrite(tmp_path, monkeypatch, fixture_db):
    from model.features import build_big5_v2 as builder, v32_new_features

    db = fixture_db
    fifa = tmp_path / "fifa.csv"
    row = {"赛季": "2024-25", "球队": "阿森纳", "窗口结束日期": "2025-01-13",
           "FIFA窗口征召人数": "8", "FIFA窗口出场人数": "7", "FIFA窗口主力出场人数": "5",
           "FIFA窗口跨洲出场人数": "2", "FIFA窗口国脚累计分钟": "2400", "FIFA窗口主力累计分钟": "1800",
           "最晚国脚出场UTC": "2025-01-15T08:30:00Z"}
    with fifa.open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=row)
        w.writeheader()
        w.writerow(row)
    monkeypatch.setattr(builder, "FIFA_CSV", fifa)
    monkeypatch.setattr(v32_new_features, "compute_event_edge_features",
                        lambda *a, **kw: pytest.fail("严格六列来源不能拟合 F14"))
    out = tmp_path / "strict_six.parquet"
    opts = dict(db_path=db, out_path=out, feature_version="v3", water_kappas="poisson", strict_early_1900=True)
    with pytest.raises(ValueError, match="缺球队记录"):
        builder.build_big5_v2_dataset(**opts)
    assert not out.exists()
    with fifa.open("a", encoding="utf-8", newline="") as fp:
        zero = {k: ("0" if k.startswith("FIFA窗口") else v) for k, v in row.items()}
        zero.update({"球队": "切尔西", "最晚国脚出场UTC": ""})
        csv.DictWriter(fp, fieldnames=row).writerow(zero)
    result = builder.build_big5_v2_dataset(**opts)
    assert set(result) == {"match_id", "market_key", "side_tag", "line", "six_feature_cutoff_utc",
                           "fifa_callups_dir", "fifa_starters_dir", "fifa_longhaul_dir", "fifa_mins_dir",
                           "new_coach_w5_dir", "continuity_w_dir"}
    home = result.loc[result.match_id.eq(1001) & result.market_key.eq("goal_line") & result.side_tag.eq("over")].iloc[0]
    assert home.six_feature_cutoff_utc.isoformat() == "2025-01-15T11:00:00+00:00"
    assert home.fifa_callups_dir > 0
    before = out.read_bytes()
    with pytest.raises(ValueError, match="全新路径"):
        builder.build_big5_v2_dataset(**opts)
    assert out.read_bytes() == before
