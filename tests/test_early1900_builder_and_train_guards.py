"""无泄漏早盘 19:00 生成器、train.py 禁止静默回退与月训底表重建不变量测试。"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from model.features import early1900_builder as early_mod
from model.features.early1900_builder import build_early1900_dataset
from dataprep.features.features_asof import build_asof_features
from model.pipelines import train as train_mod
from scripts import retrain_monthly


def _make_tiny_main_db(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE fixtures (
                fixture_id INTEGER PRIMARY KEY,
                league TEXT,
                season TEXT,
                kickoff_utc TEXT,
                status TEXT,
                home_team TEXT,
                away_team TEXT,
                home_goals INTEGER,
                away_goals INTEGER,
                home_corners INTEGER,
                away_corners INTEGER,
                home_yellows INTEGER,
                away_yellows INTEGER,
                home_reds INTEGER,
                away_reds INTEGER,
                raw_json TEXT
            );
            CREATE TABLE fixture_events (
                fixture_id INTEGER PRIMARY KEY,
                events_json TEXT
            );
            CREATE TABLE fixture_odds_history (
                fixture_id INTEGER,
                bookmaker TEXT,
                market TEXT,
                is_complete INTEGER,
                ticks_json TEXT
            );
            """
        )
        # 2026-11-01T15:00:00Z = 北京时间 23:00，当日 19:00 截点为 2026-11-01T11:00:00Z
        conn.execute(
            """
            INSERT INTO fixtures VALUES
            (1001, '英超', '2026-27', '2026-11-01T15:00:00+00:00', 'finished',
             'Arsenal', 'Chelsea', 2, 1, 6, 4, 2, 3, 0, 0,
             '{"goals":{"home":2,"away":1,"half_home":1,"half_away":0},"corners":{"home":6,"away":4,"half_home":3,"half_away":2}}')
            """
        )
        # 只给 corner_line 在 19:00 前的报价，故意不给 corner_asian 任何 19:00 前报价（只有一条 14:50 的临盘报价）
        ticks_corner_line = json.dumps([
            {"recorded_at": "2026-11-01T10:30:00Z", "line": 9.5, "over": 1.90, "under": 1.95, "bookmaker": "bet365"},
            {"recorded_at": "2026-11-01T14:50:00Z", "line": 10.5, "over": 1.85, "under": 2.00, "bookmaker": "bet365"},
        ])
        ticks_corner_asian_late_only = json.dumps([
            {"recorded_at": "2026-11-01T14:50:00Z", "line": -1.5, "home": 1.90, "away": 1.95, "bookmaker": "bet365"},
        ])
        conn.execute(
            "INSERT INTO fixture_odds_history VALUES (1001, 'bet365', 'corner', 1, ?)",
            (ticks_corner_line,),
        )
        conn.execute(
            "INSERT INTO fixture_odds_history VALUES (1001, 'bet365', 'corner_asian', 1, ?)",
            (ticks_corner_asian_late_only,),
        )
        conn.commit()
    finally:
        conn.close()


def test_early1900_builder_requires_a_real_quote_before_1900(tmp_path: Path) -> None:
    """核心不变量：缺失 19:00 corner_asian 时绝不回填终盘报价，且所有已覆盖行严格 quote_time <= cutoff_1900_utc。"""
    db_path = tmp_path / "mini.sqlite3"
    _make_tiny_main_db(db_path)

    base = pd.DataFrame([
        {
            "match_id": 1001, "pair_id": "1001_corner_line", "league": "英超", "season": "2026-27",
            "kickoff_utc": "2026-11-01T15:00:00+00:00", "home_team": "阿森纳", "away_team": "切尔西",
            "pool_tag": "Real_Asian", "mcat": "corner", "kind": "total", "market": "全场大小角",
            "market_key": "corner_line", "side_tag": "over", "is_half": 0, "is_star": 0,
            "line": 10.5, "eff_line": 10.6, "hk_odds": 0.85, "hist_n": 5, "line_adv": 0.1,
            "tgt_margin_mean": 0.2, "tgt_margin_sharpe": 0.1, "tgt_vs_hist_gap": 0.0,
            "ev11_rate_edge": 0.1, "water_edge_eff": 0.0, "unit": -1.0,
            "imp_1x2_h_prob": 0.5, "imp_1x2_d_prob": 0.25, "imp_1x2_gap": 0.2,
        },
        {
            "match_id": 1001, "pair_id": "1001_corner_line", "league": "英超", "season": "2026-27",
            "kickoff_utc": "2026-11-01T15:00:00+00:00", "home_team": "阿森纳", "away_team": "切尔西",
            "pool_tag": "Real_Asian", "mcat": "corner", "kind": "total", "market": "全场大小角",
            "market_key": "corner_line", "side_tag": "under", "is_half": 0, "is_star": 0,
            "line": 10.5, "eff_line": 10.6, "hk_odds": 1.00, "hist_n": 5, "line_adv": -0.1,
            "tgt_margin_mean": -0.2, "tgt_margin_sharpe": -0.1, "tgt_vs_hist_gap": 0.0,
            "ev11_rate_edge": -0.1, "water_edge_eff": 0.0, "unit": 1.0,
            "imp_1x2_h_prob": -0.5, "imp_1x2_d_prob": -0.25, "imp_1x2_gap": -0.2,
        },
        {
            "match_id": 1001, "pair_id": "1001_corner_asian", "league": "英超", "season": "2026-27",
            "kickoff_utc": "2026-11-01T15:00:00+00:00", "home_team": "阿森纳", "away_team": "切尔西",
            "pool_tag": "Real_Asian", "mcat": "corner", "kind": "hcap", "market": "全场让角",
            "market_key": "corner_asian", "side_tag": "home", "is_half": 0, "is_star": 0,
            "line": -1.5, "eff_line": -1.5, "hk_odds": 0.90, "hist_n": 5, "line_adv": 0.0,
            "tgt_margin_mean": 0.0, "tgt_margin_sharpe": 0.0, "tgt_vs_hist_gap": 0.0,
            "ev11_rate_edge": 0.0, "water_edge_eff": 0.0, "unit": 1.0,
            "imp_1x2_h_prob": 0.5, "imp_1x2_d_prob": 0.25, "imp_1x2_gap": 0.2,
        },
        {
            "match_id": 1001, "pair_id": "1001_corner_asian", "league": "英超", "season": "2026-27",
            "kickoff_utc": "2026-11-01T15:00:00+00:00", "home_team": "阿森纳", "away_team": "切尔西",
            "pool_tag": "Real_Asian", "mcat": "corner", "kind": "hcap", "market": "全场让角",
            "market_key": "corner_asian", "side_tag": "away", "is_half": 0, "is_star": 0,
            "line": 1.5, "eff_line": 1.5, "hk_odds": 0.95, "hist_n": 5, "line_adv": 0.0,
            "tgt_margin_mean": 0.0, "tgt_margin_sharpe": 0.0, "tgt_vs_hist_gap": 0.0,
            "ev11_rate_edge": 0.0, "water_edge_eff": 0.0, "unit": -1.0,
            "imp_1x2_h_prob": -0.5, "imp_1x2_d_prob": -0.25, "imp_1x2_gap": -0.2,
        },
    ])

    out_pq = tmp_path / "early.parquet"
    out = build_early1900_dataset(base, early_out=out_pq, main_db=db_path, spine=pd.DataFrame())
    cov = json.loads(out_pq.with_suffix(".coverage.json").read_text(encoding="utf-8-sig"))
    assert cov["corner_asian_fallback_fixtures"] == 0

    cl = out[out["market_key"] == "corner_line"]
    assert cl["opening_covered"].all()
    assert np.allclose(cl["line"].to_numpy(), 9.5)
    assert (cl["quote_time"] <= cl["cutoff_1900_utc"]).all()
    # 实际总角 6+4=10 > 9.5，over 应重算为赢 (+1.0)
    assert float(cl.loc[cl["side_tag"] == "over", "unit"].iloc[0]) == 1.0

    ca = out[out["market_key"] == "corner_asian"]
    assert not ca["opening_covered"].any()
    assert ca["line"].isna().all()
    assert ca["unit"].isna().all()


def test_early_asof_features_ignore_matches_maturing_after_1900() -> None:
    """19:00 后完赛但在开球前成熟的插入赛，不能改变五列历史特征。"""
    fixtures = pl.DataFrame([
        {"fixture_id": 1, "kickoff_utc": "2025-03-10T15:00:00Z", "status": "finished", "home_team": "Arsenal", "away_team": "Chelsea"},
        {"fixture_id": 2, "kickoff_utc": "2025-03-25T15:00:00Z", "status": "finished", "home_team": "Arsenal", "away_team": "Wolves"},
        {"fixture_id": 3, "kickoff_utc": "2025-03-18T15:00:00Z", "status": "finished", "home_team": "Everton", "away_team": "Chelsea"},
        {"fixture_id": 4, "kickoff_utc": "2025-03-31T15:00:00Z", "status": "finished", "home_team": "Arsenal", "away_team": "Newcastle"},
        {"fixture_id": 9, "kickoff_utc": "2025-04-01T15:00:00Z", "status": "finished", "home_team": "Arsenal", "away_team": "Chelsea"},
    ])
    metrics = pl.DataFrame([
        {"fixture_id": 1, "home_team": "Arsenal", "away_team": "Chelsea", "h_g90": 1.2, "a_g90": 0.7},
        {"fixture_id": 2, "home_team": "Arsenal", "away_team": "Wolves", "h_g90": 2.4, "a_g90": 1.1},
        {"fixture_id": 3, "home_team": "Everton", "away_team": "Chelsea", "h_g90": 0.9, "a_g90": 1.7},
        {"fixture_id": 4, "home_team": "Arsenal", "away_team": "Newcastle", "h_g90": 10.0, "a_g90": 0.0},
    ])
    before = build_asof_features(
        fixtures, target_fixture_id=9, decision_at=pd.Timestamp("2025-04-01T11:00:00Z").to_pydatetime(), event_metrics=metrics,
    )
    late = pl.DataFrame([
        {"fixture_id": 5, "kickoff_utc": "2025-04-01T09:00:00Z", "status": "finished", "home_team": "Arsenal", "away_team": "Brighton"},
    ])
    appended_metrics = pl.concat([metrics, pl.DataFrame([
        {"fixture_id": 5, "home_team": "Arsenal", "away_team": "Brighton", "h_g90": 9.0, "a_g90": 0.1},
    ])])
    after = build_asof_features(
        pl.concat([fixtures, late]), target_fixture_id=9,
        decision_at=pd.Timestamp("2025-04-01T11:00:00Z").to_pydatetime(), event_metrics=appended_metrics,
    )
    columns = ("ev11_rate_edge", "ev11_r5_edge", "rest_days_dir", "games_7d_dir", "games_14d_dir")
    assert {col: after[col] for col in columns} == {col: before[col] for col in columns}
    assert all(abs(float(before[col])) > 1e-9 for col in columns)
    assert 5 not in after["history_fixture_ids"]
    after_mature = build_asof_features(
        pl.concat([fixtures, late]), target_fixture_id=9,
        decision_at=pd.Timestamp("2025-04-01T14:45:00Z").to_pydatetime(), event_metrics=appended_metrics,
    )
    assert any(abs(float(after_mature[col]) - float(before[col])) > 1e-9 for col in columns)
    assert 5 in after_mature["history_fixture_ids"]


def test_early_builder_nonempty_spine_replays_only_schedule_and_preserves_ev11(tmp_path: Path, monkeypatch) -> None:
    """非空同联赛 spine 会走 as-of 重放；只修目标队赛程列，不改 EV11 公式列。"""
    db_path = tmp_path / "schedule.sqlite3"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("CREATE TABLE fixtures (fixture_id INTEGER PRIMARY KEY, kickoff_utc TEXT, status TEXT, home_team TEXT, away_team TEXT)")
        conn.executemany("INSERT INTO fixtures VALUES (?, ?, ?, ?, ?)", [
            (61, "2025-03-31T15:00:00Z", "finished", "Arsenal", "Tottenham"),
            (62, "2025-03-18T15:00:00Z", "finished", "Chelsea", "Everton"),
            (70, "2025-04-01T09:00:00Z", "finished", "Arsenal", "Brighton"),
            (80, "2025-04-01T10:00:00Z", "finished", "Liverpool", "Newcastle"),
            (90, "2025-04-01T15:00:00Z", "scheduled", "Arsenal", "Chelsea"),
        ])
        conn.commit()
    finally:
        conn.close()

    spine = pd.DataFrame([
        {"fixture_id": 61, "league": "英超", "season": "2024-25", "kickoff_utc": "2025-03-31T15:00:00Z", "status": "finished", "norm_home": "Arsenal", "norm_away": "Tottenham"},
        {"fixture_id": 62, "league": "英超", "season": "2024-25", "kickoff_utc": "2025-03-18T15:00:00Z", "status": "finished", "norm_home": "Chelsea", "norm_away": "Everton"},
        {"fixture_id": 70, "league": "英超", "season": "2024-25", "kickoff_utc": "2025-04-01T09:00:00Z", "status": "finished", "norm_home": "Arsenal", "norm_away": "Brighton"},
        {"fixture_id": 80, "league": "英超", "season": "2024-25", "kickoff_utc": "2025-04-01T10:00:00Z", "status": "finished", "norm_home": "Liverpool", "norm_away": "Newcastle"},
        {"fixture_id": 90, "league": "英超", "season": "2024-25", "kickoff_utc": "2025-04-01T15:00:00Z", "status": "scheduled", "norm_home": "Arsenal", "norm_away": "Chelsea"},
    ])
    markets = [
        ("asian_handicap", "hcap", "home", 0), ("asian_handicap", "hcap", "away", 0),
        ("goal_line", "total", "over", 0), ("goal_line", "total", "under", 0),
        ("goal_line_half", "total", "over", 1), ("goal_line_half", "total", "under", 1),
        ("home_goal_ft", "team_total", "over", 0), ("home_goal_ft", "team_total", "under", 0),
        ("away_goal_ft", "team_total", "over", 0), ("away_goal_ft", "team_total", "under", 0),
    ]
    base = pd.DataFrame([
        {"match_id": 90, "pair_id": f"90_{market}_{side}", "league": "英超", "season": "2024-25",
         "kickoff_utc": "2025-04-01T15:00:00Z", "home_team": "Arsenal", "away_team": "Chelsea",
         "market_key": market, "mcat": "goal", "kind": kind, "side_tag": side,
         "is_half": half, "is_star": 0, "pool_tag": "Real_Asian", "market": market,
         "line": 2.5, "ev11_rate_edge": 10.5, "ev11_r5_edge": -3.25,
         "rest_days_dir": 99.0, "games_7d_dir": 99.0, "games_14d_dir": 99.0,
         "unit": 1.0}
        for market, kind, side, half in markets
    ])

    monkeypatch.setattr(early_mod, "_opening_source", lambda conn, matches: pd.DataFrame())
    monkeypatch.setattr(early_mod, "_opening_lookup", lambda source: pd.DataFrame([
        {"match_id": 90, "market_key": market, "side_tag": side, "recorded_at": "2025-04-01T10:55:00Z"}
        for market, _, side, _ in markets
    ]))
    def opening_frame(frame, lookup, actual):
        out = frame.copy()
        out["opening_covered"] = True
        out["price_origin"] = "observed"
        out["quote_time"] = pd.Timestamp("2025-04-01T10:55:00Z")
        return out, {"rows": len(out)}
    monkeypatch.setattr(early_mod, "_opening_frame", opening_frame)
    monkeypatch.setattr(early_mod, "_load_match_teams_and_actuals", lambda *args: ({90: ("Arsenal", "Chelsea")}, {}))
    monkeypatch.setattr(early_mod, "build_multi_season_state", lambda replay, db_path: pd.DataFrame([
        {"fixture_id": 90, "home_pts": 1.0, "away_pts": 0.0, "rank_diff": 1.0, "home_gap_rel": -4.0,
         "away_gap_rel": -5.0, "home_gap_euro": 3.0, "away_gap_euro": 4.0, "home_slow_xg": 1.2,
         "away_slow_xg": 0.8, "home_fast_r5_xg": 1.1, "away_fast_r5_xg": 0.9}
    ]))
    monkeypatch.setattr(early_mod, "compute_match_referee_features", lambda replay, db_path: pd.DataFrame([
        {"fixture_id": 90, "ref_eff_cards_bayes": 4.0, "ref_cards_r5": 4.0, "ref_cards_r10": 4.0,
         "ref_cards_std": 1.8, "ref_red_rate": 0.12, "ref_home_card_bias": 0.0, "ref_fouls_bayes": 23.0}
    ]))
    monkeypatch.setattr(early_mod, "_read_ev11_metrics", lambda spine, db_path: {})
    monkeypatch.setattr(early_mod, "_legacy_rates", lambda spine, targets, metrics: pd.DataFrame([
        {"home_goal": 1.4, "away_goal": 0.8, "home_corner": 5.0, "away_corner": 4.0,
         "home_card": 2.0, "away_card": 2.0}
    ], index=targets.index))
    monkeypatch.setattr(early_mod, "_sos_team_means", lambda spine, metrics, targets, category, actuals: pd.DataFrame(
        {"sos_home": [1.3], "sos_away": [1.2]}, index=targets.index
    ))
    monkeypatch.setattr(early_mod, "_target_history", lambda *args: None)
    monkeypatch.setattr(early_mod, "_opening_labels", lambda *args: None)
    monkeypatch.setattr(early_mod, "set_process_priority_windows", lambda *args: None)

    out = build_early1900_dataset(base, early_out=None, main_db=db_path, spine=spine)
    assert out["ev11_rate_edge"].eq(10.5).all()
    assert out["ev11_r5_edge"].eq(-3.25).all()
    # 19:00 之后 150 分钟才成熟的 Arsenal 比赛 70 不计入，历史赛程因此为主 1/1/1、客 14/0/1。
    expected = {
        ("asian_handicap", "home"): (-13.0, 1.0, 0.0), ("asian_handicap", "away"): (13.0, -1.0, 0.0),
        ("goal_line", "over"): (15.0, 1.0, 2.0), ("goal_line", "under"): (-15.0, -1.0, -2.0),
        ("goal_line_half", "over"): (15.0, 1.0, 2.0), ("goal_line_half", "under"): (-15.0, -1.0, -2.0),
        ("home_goal_ft", "over"): (1.0, 1.0, 1.0), ("home_goal_ft", "under"): (-1.0, -1.0, -1.0),
        ("away_goal_ft", "over"): (14.0, 0.0, 1.0), ("away_goal_ft", "under"): (-14.0, 0.0, -1.0),
    }
    for (market, side), values in expected.items():
        row = out.loc[out["market_key"].eq(market) & out["side_tag"].eq(side)].iloc[0]
        assert np.allclose([row["rest_days_dir"], row["games_7d_dir"], row["games_14d_dir"]], values)


def test_schedule_repair_normalizes_unmapped_teams_and_preserves_label_boundaries(tmp_path: Path) -> None:
    """未映射队名按 loose_key 匹配，并保留晚熟、盘口侧与缺失半场比分边界。"""
    def make_db(path: Path, add_away_history: bool) -> None:
        conn = sqlite3.connect(path)
        try:
            conn.execute(
                "CREATE TABLE fixtures (fixture_id INTEGER PRIMARY KEY, kickoff_utc TEXT, status TEXT, home_team TEXT, away_team TEXT)"
            )
            rows = [
                (11, "2025-03-20T15:00:00Z", "finished", "AC Ajaccio", "Nice"),
                (12, "2025-03-31T15:00:00Z", "finished", "Salernitana", "Lecce"),
                # 两场都在 19:00 截点后成熟，不能进入目标赛程。
                (70, "2025-04-01T09:00:00Z", "finished", "AC Ajaccio", "Brest"),
                (71, "2025-04-01T09:00:00Z", "finished", "Salernitana", "Torino"),
            ]
            if add_away_history:
                rows.append((13, "2025-03-29T15:00:00Z", "finished", "Salernitana", "Udinese"))
            conn.executemany("INSERT INTO fixtures VALUES (?, ?, ?, ?, ?)", rows)
            conn.commit()
        finally:
            conn.close()

    spine = pd.DataFrame([{
        "fixture_id": 90, "kickoff_utc": "2025-04-01T15:00:00Z",
        "norm_home": "ajaccio", "norm_away": "salernitana",
    }])
    markets = [
        ("asian_handicap", "hcap", "home"), ("asian_handicap", "hcap", "away"),
        ("home_goal_ft", "team_total", "over"), ("away_goal_ft", "team_total", "over"),
    ]
    out = pd.DataFrame([{
        "match_id": 90, "opening_covered": True, "cutoff_1900_utc": "2025-04-01T11:00:00Z",
        "kickoff_utc": "2025-04-01T15:00:00Z", "market_key": market,
        "kind": kind, "side_tag": side,
    } for market, kind, side in markets])

    first_db, changed_away_db = tmp_path / "teams.sqlite3", tmp_path / "teams_changed.sqlite3"
    make_db(first_db, add_away_history=False)
    make_db(changed_away_db, add_away_history=True)
    changed = early_mod._repair_schedule_asof(out.copy(), spine, first_db)
    repaired = out.copy()
    early_mod._repair_schedule_asof(repaired, spine, first_db)
    changed_away = out.copy()
    early_mod._repair_schedule_asof(changed_away, spine, changed_away_db)

    assert changed.tolist() == [90]
    cols = ["rest_days_dir", "games_7d_dir", "games_14d_dir"]
    hcap_home, hcap_away = repaired.iloc[0][cols].to_numpy(float), repaired.iloc[1][cols].to_numpy(float)
    assert np.allclose(hcap_home, -hcap_away)
    # 增加 Salernitana 的赛程只改变客队分量，不得渗入主队 team_total。
    assert np.allclose(repaired.iloc[2][cols].to_numpy(float), changed_away.iloc[2][cols].to_numpy(float))
    assert not np.allclose(repaired.iloc[3][cols].to_numpy(float), changed_away.iloc[3][cols].to_numpy(float))
    # 主队自己的单队盘 7 日计数为 0；09:00 开赛的晚熟比赛不得混入。
    assert repaired.iloc[2]["games_7d_dir"] == 0.0

    # 中文标准名、重音拉丁名（Bayern München）与已登记中文别名（AC 米兰队）均须统一归一化，不得折为空串或漏触发。
    cn_db = tmp_path / "cn_teams.sqlite3"
    conn = sqlite3.connect(cn_db)
    try:
        conn.execute("CREATE TABLE fixtures (fixture_id INTEGER PRIMARY KEY, kickoff_utc TEXT, status TEXT, home_team TEXT, away_team TEXT)")
        conn.executemany("INSERT INTO fixtures VALUES (?, ?, ?, ?, ?)", [
            (21, "2025-03-31T15:00:00Z", "finished", "Arsenal", "Chelsea"),
            (72, "2025-04-01T09:00:00Z", "finished", "Arsenal", "Brighton"),
            (22, "2025-03-31T15:00:00Z", "finished", "Bayern München", "AC 米兰队"),
            (73, "2025-04-01T09:00:00Z", "finished", "Bayern München", "RB 莱比锡"),
        ])
        conn.commit()
    finally:
        conn.close()
    cn_spine = pd.DataFrame([
        {"fixture_id": 91, "kickoff_utc": "2025-04-01T15:00:00Z", "norm_home": "阿森纳", "norm_away": "切尔西"},
        {"fixture_id": 92, "kickoff_utc": "2025-04-01T15:00:00Z", "norm_home": "拜仁慕尼黑", "norm_away": "AC米兰"},
    ])
    cn_out = pd.DataFrame([
        {"match_id": 91, "opening_covered": True, "cutoff_1900_utc": "2025-04-01T11:00:00Z",
         "kickoff_utc": "2025-04-01T15:00:00Z", "market_key": "home_goal_ft", "kind": "team_total", "side_tag": "over"},
        {"match_id": 92, "opening_covered": True, "cutoff_1900_utc": "2025-04-01T11:00:00Z",
         "kickoff_utc": "2025-04-01T15:00:00Z", "market_key": "home_goal_ft", "kind": "team_total", "side_tag": "over"},
    ])
    assert sorted(early_mod._repair_schedule_asof(cn_out, cn_spine, cn_db).tolist()) == [91, 92]
    assert np.isclose(float(cn_out.loc[0, "rest_days_dir"]), 1.0)
    assert np.isclose(float(cn_out.loc[0, "games_7d_dir"]), 1.0)
    assert np.isclose(float(cn_out.loc[1, "rest_days_dir"]), 1.0)
    assert np.isclose(float(cn_out.loc[1, "games_7d_dir"]), 1.0)

    half_row = pd.DataFrame([{
        "match_id": 90, "opening_covered": True, "kind": "total", "market_key": "goal_line_half",
        "side_tag": "over", "line": 0.5, "hk_odds": 0.9, "is_star": False, "mcat": "goal", "is_half": 1,
    }])
    results = pd.DataFrame([{
        "hg_h1": np.nan, "ag_h1": np.nan, "hg": 2.0, "ag": 1.0,
        "hc_h1": np.nan, "ac_h1": np.nan, "hc": 4.0, "ac": 3.0, "hec": 2.0, "aec": 1.0,
    }], index=pd.Index([90]))
    early_mod._opening_labels(half_row, results)
    assert pd.isna(half_row.loc[0, "unit"])
    assert pd.isna(half_row.loc[0, "y_unb"])


def test_train_prob_head_fails_loud_without_native_j1_oof(tmp_path: Path) -> None:
    """核心不变量：train.py 不再依赖 research/experiments 动态导入，且缺失原生 J1 OOF 时显式报错。"""
    src = Path(train_mod.__file__).read_text(encoding="utf-8")
    assert "research/experiments/EXP-V33-PROB-HEAD" not in src
    assert "research/experiments/EXP-V33-ODDS-SHIFT/run_odds_shift_36w.py" not in src
    assert "research/experiments/EXP-V33-C0-C1" not in src

    with pytest.raises(FileNotFoundError, match="拒绝静默回退"):
        train_mod._save_live_h0_f2(
            target_path=tmp_path / "head.joblib",
            base_canonical_id="big5.closing_proxy_live.multi.v33_clean-v3.3.0",
            oof_dir=tmp_path / "missing_oof",
        )


def test_retrain_monthly_includes_dataset_rebuilds_by_default() -> None:
    """核心不变量：月训默认先重建终盘、19:00 早盘底表与早盘规范键事件特征表，并默认训练 V3.4 双轨。"""
    full_cmds = retrain_monthly.build_commands("20270104")
    joined = [" ".join(cmd) for _, cmd in full_cmds]
    assert any("model.features.build_big5_v2" in s and "--kappa-profile poisson" in s for s in joined)
    assert any("model.features.early1900_builder" in s for s in joined)
    assert any("model.features.v32_new_features" in s and "--track early" in s for s in joined)
    assert any("big5.closing_proxy_early.multi.v34_clean-v3.4.0" in s for s in joined)
    assert any("big5.closing_proxy_live.multi.v34_clean-v3.4.0" in s for s in joined)
    idx_closing = joined.index(next(s for s in joined if "build_big5_v2" in s))
    idx_early = joined.index(next(s for s in joined if "early1900_builder" in s))
    idx_stier = joined.index(next(s for s in joined if "v32_new_features" in s))
    idx_train = joined.index(next(s for s in joined if "model.pipelines.train" in s))
    idx_addons = joined.index(next(s for s in joined if "predict_addons" in s))
    assert idx_closing < idx_early < idx_stier < idx_train < idx_addons

    skipped = [" ".join(cmd) for _, cmd in retrain_monthly.build_commands("20270104", skip_dataset_rebuild=True)]
    assert not any("early1900_builder" in s for s in skipped)
    assert not any("v32_new_features" in s for s in skipped)

    addons = [" ".join(cmd) for _, cmd in retrain_monthly.build_commands("20270104", addons_only=True)]
    assert len(addons) == 1 and "predict_addons" in addons[0]


def test_target_history_same_opening_different_close_uses_only_mature_market_records(tmp_path):
    """两队曾直接对阵；最后三场分别缺该盘/尚未成熟/缺比分，不能挤掉合法 tail(15)。"""
    db = tmp_path / "history.sqlite3"
    _make_tiny_main_db(db)
    fixture = 1001
    policy = {"league": "英超", "season": "2026-27", "pool_tag": "Real_Asian", "is_half": 0, "is_star": 0,
              "mcat": "corner", "market": "全场大小角", "home_team": "Arsenal", "away_team": "Chelsea",
              "eff_line": 10.0, "hk_odds": 0.95, "water_edge_eff": 0.0, "ev11_rate_edge": 0.0,
              "tgt_margin_mean": 71.0, "tgt_margin_sharpe": 72.0, "tgt_unit_mean": 73.0, "tgt_vs_hist_gap": 74.0,
              "line_adv": 0.0, "unit": 1.0}
    rows = []
    with sqlite3.connect(db) as conn:
        for day in range(1, 21):
            ko = f"2026-10-{day:02}T15:00:00Z"
            # 18 有赛果却只有另一市场；19 的标签在当前决策后 1 秒才可用；20 缺真实赛果。
            col = None if day == 20 else day
            conn.execute("INSERT INTO fixtures VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                         (day, "英超", "2026-27", ko, "finished", "Arsenal", "Chelsea", 2, 1,
                          col, 0, 0, 0, 0, 0, "{}"))
            market, kind, sides = ("corner_asian", "hcap", ("home", "away")) if day == 18 else (
                "corner_line", "total", ("over", "under"))
            for side in sides:
                rows.append(dict(policy, match_id=day, pair_id=f"{day}_{market}", market_key=market, side_tag=side,
                                 kind=kind, kickoff_utc=ko, line=10.0, label_available_at=(
                                     "2026-11-01T11:00:01Z" if day == 19 else None)))
    for side in ("over", "under"):
        rows.append(dict(policy, match_id=fixture, pair_id="1001_corner_line", market_key="corner_line",
                         side_tag=side, kind="total", kickoff_utc="2026-11-01T15:00:00Z", line=9.5))
    base = pd.DataFrame(rows)
    assert base["match_id"].dtype == np.dtype("int64")
    a = build_early1900_dataset(base, early_out=None, main_db=db, spine=pd.DataFrame())
    base.loc[base.match_id.eq(fixture), ["line", "eff_line", "hk_odds"]] = [14.0, 14.1, 0.70]
    b = build_early1900_dataset(base, early_out=None, main_db=db, spine=pd.DataFrame())
    cols = list(early_mod.TARGET_STATS)
    x, y = [frame.loc[frame.match_id.eq(fixture)].set_index("side_tag")[cols] for frame in (a, b)]
    pd.testing.assert_frame_equal(x, y, check_exact=True)
    # 窗内 3..17 的 15 场，同场不计两次；目标 9.5，历史线 10。
    actual = np.arange(3.0, 18.0)
    for side, sign in (("over", 1.0), ("under", -1.0)):
        expected = [0.5*sign, 0.5*sign / (actual.std() + 0.5), sign / 19.0, 0.5*sign]
        np.testing.assert_allclose(x.loc[side], expected, atol=1e-15, rtol=0)


def test_strict_six_overlay_rejects_wrong_clock_and_preserves_other_features():
    keys = dict(match_id=np.int64(961813975), market_key="goal_line", side_tag="over")
    now = pd.Timestamp("2025-04-01 11:00Z")
    out = pd.DataFrame([{**keys, "cutoff_1900_utc": now, "opening_covered": True, "line": 2.25,
                         "ev11_rate_edge": 9.5, **{c: 0.0 for c in early_mod._STRICT_SIX}}])
    strict = pd.DataFrame([{**keys, "line": 2.5, "six_feature_cutoff_utc": now,
                            "ev11_rate_edge": -1.5, **{c: float(i) for i, c in enumerate(early_mod._STRICT_SIX)}}])
    early_mod._apply_strict_six(out, strict)
    assert list(out.loc[0, list(early_mod._STRICT_SIX)]) == list(range(6))
    assert out.loc[0, "ev11_rate_edge"] == 9.5 and out.loc[0, "line"] == 2.25
    strict["six_feature_cutoff_utc"] += pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="截点"):
        early_mod._apply_strict_six(out, strict)
