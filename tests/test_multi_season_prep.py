"""阶段 3（前置 3 & 4）滚动战意/状态空间 + 5 季 Walk-Forward & ICIR 单元测试。"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from model.core.walkforward_icir import compute_seasonal_icir, generate_walkforward_splits
from model.features.multi_season_state import build_multi_season_state


def _create_state_mock_db(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE fixtures (
            fixture_id INTEGER PRIMARY KEY, raw_json TEXT
        );
        CREATE TABLE context_raw (
            source TEXT, competition TEXT, season TEXT, match_id TEXT,
            kind TEXT, payload TEXT, fetched_at TEXT
        );
        """
    )
    cur.execute(
        "INSERT INTO fixtures VALUES (1, ?)",
        (json.dumps({"statistics": {"dangerous_attacks": {"home": 50, "away": 30}, "first_half": {"dangerous_attacks": {"home": 25, "away": 15}}}}),),
    )
    cur.execute(
        "INSERT INTO context_raw VALUES ('PitchAPI', '英超', '2023/2024', 'p1', 'stats', ?, '2024-05-01')",
        (json.dumps({"periods": [{"period": "All", "groups": [{"items": [{"key": "expected_goals_non_penalty", "home": 1.8, "away": 0.9}]}]}]}),),
    )
    cur.execute(
        "INSERT INTO context_raw VALUES ('PitchAPI', '英超', '2023/2024', 'p1', 'advanced', ?, '2024-05-01')",
        (json.dumps({"teams": [{"team": {"id": "t1"}, "defending": {"ppda": 8.5}}, {"team": {"id": "t2"}, "defending": {"ppda": 14.0}}]}),),
    )
    conn.commit()
    conn.close()


def test_multi_season_state_zero_leakage_and_summer_reset(tmp_path: Path) -> None:
    db = tmp_path / "state.sqlite3"
    _create_state_mock_db(db)

    spine = pd.DataFrame(
        [
            # 23/24 第1场：有 PitchAPI stats/adv
            {
                "fixture_id": 1, "league": "英超", "season": "2023-24",
                "kickoff_utc": "2024-05-01T15:00:00+00:00", "status": "finished",
                "norm_home": "阿森纳", "norm_away": "切尔西",
                "home_goals": 3, "away_goals": 1,
                "home_yellows": 1, "home_reds": 0, "away_yellows": 2, "away_reds": 0,
                "pitch_id": "p1", "has_pitch_stats": True, "has_pitch_adv": True,
            },
            # 24/25 第1场：跨夏窗，fast 必须清零 (NaN)，slow 应有收缩先验，且 PitchAPI 缺失置 NaN
            {
                "fixture_id": 2, "league": "英超", "season": "2024-25",
                "kickoff_utc": "2024-08-17T15:00:00+00:00", "status": "finished",
                "norm_home": "阿森纳", "norm_away": "热刺",
                "home_goals": 2, "away_goals": 0,
                "home_yellows": 2, "home_reds": 0, "away_yellows": 3, "away_reds": 0,
                "pitch_id": None, "has_pitch_stats": False, "has_pitch_adv": False,
            },
            # 24/25 第2场：积分榜应严格看到第1场（阿森纳 3 分，热刺 0 分）
            {
                "fixture_id": 3, "league": "英超", "season": "2024-25",
                "kickoff_utc": "2024-08-24T15:00:00+00:00", "status": "finished",
                "norm_home": "热刺", "norm_away": "阿森纳",
                "home_goals": 1, "away_goals": 1,
                "home_yellows": 1, "home_reds": 0, "away_yellows": 1, "away_reds": 0,
                "pitch_id": None, "has_pitch_stats": False, "has_pitch_adv": False,
            },
        ]
    )

    state = build_multi_season_state(spine, db_path=db, summer_shrink=0.35, early_prior_k=4.0)
    r2 = state.loc[state["fixture_id"] == 2].iloc[0]
    r3 = state.loc[state["fixture_id"] == 3].iloc[0]

    # 跨夏窗快变量清零
    assert np.isnan(r2["home_fast_r3_gf"])
    assert np.isnan(r2["home_fast_r5_xg"])
    # 慢变量跨夏窗向联赛均值收缩（阿森纳上季 gf=3, 联赛均值 (3+1)/2=2 -> 0.65*3 + 0.35*2 = 2.65）
    assert np.isclose(r2["home_slow_gf"], 2.65, atol=1e-4)
    # 积分榜零泄露与排名战意
    assert r2["home_pts"] == 0 and r2["away_pts"] == 0
    assert r3["home_pts"] == 0 and r3["away_pts"] == 3
    assert r3["away_rank"] == 1 and r3["home_rank"] == 2
    assert r3["home_gap_top"] == -3 and r3["away_gap_top"] == 0
    # PitchAPI 缺失严格置 NaN + 掩码
    assert bool(r3["has_pitch_stats"]) is False
    assert np.isnan(r3["away_fast_r3_xg"])


def test_walkforward_splits_and_icir() -> None:
    rng = np.random.RandomState(42)
    seasons = ["2022-23", "2023-24", "2024-25", "2025-26", "2026-27"]
    rows = []
    for idx_s, s in enumerate(seasons):
        sign = 1.0 if idx_s % 2 == 0 else -1.0
        for _ in range(60):
            y = rng.randn()
            rows.append(
                {
                    "season": s,
                    "unit": y,
                    "good_feat": y + rng.randn() * 0.5,
                    "noise_feat": sign * y + rng.randn() * 0.5,
                }
            )
    df = pd.DataFrame(rows)

    splits = generate_walkforward_splits(df, min_train_seasons=3, include_holdout=True)
    assert len(splits) == 1
    assert splits[0]["train_seasons"] == ["2022-23", "2023-24", "2024-25"]
    assert splits[0]["val_season"] == "2025-26"
    assert splits[0]["holdout_season"] == "2026-27"

    icir_df = compute_seasonal_icir(df, ["good_feat", "noise_feat"], target_col="unit")
    by_f = icir_df.set_index("feature")
    assert bool(by_f.loc["good_feat", "keep"]) is True
    assert bool(by_f.loc["noise_feat", "keep"]) is False
    assert by_f.loc["good_feat", "sign_consistency"] == 1.0
