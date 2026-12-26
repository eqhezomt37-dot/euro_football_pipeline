"""无泄漏早盘 19:00 生成器、train.py 禁止静默回退与月训底表重建不变量测试。"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from model.features.early1900_builder import _expand_opening_candidates, build_early1900_dataset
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


def test_early1900_builder_blocks_closing_corner_asian_leakage(tmp_path: Path) -> None:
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
        {"fixture_id": 1, "kickoff_utc": "2025-03-20T15:00:00Z", "status": "finished", "home_team": "Arsenal", "away_team": "Chelsea"},
        {"fixture_id": 9, "kickoff_utc": "2025-04-01T15:00:00Z", "status": "finished", "home_team": "Arsenal", "away_team": "Chelsea"},
    ])
    metrics = pl.DataFrame([
        {"fixture_id": 1, "h_g90": 1.2, "a_g90": 0.7},
        {"fixture_id": 9, "h_g90": 8.0, "a_g90": 0.1},
    ])
    before = build_asof_features(
        fixtures, target_fixture_id=9, decision_at=pd.Timestamp("2025-04-01T11:00:00Z").to_pydatetime(), event_metrics=metrics,
    )
    late = pd.DataFrame([
        {"fixture_id": 2, "kickoff_utc": "2025-04-01T12:00:00Z", "status": "finished", "home_team": "Arsenal", "away_team": "Chelsea"},
    ])
    appended_metrics = pl.concat([metrics, pl.DataFrame([{"fixture_id": 2, "h_g90": 10.0, "a_g90": 0.0}])])
    after = build_asof_features(
        pl.concat([fixtures, pl.DataFrame(late.to_dict(orient="records"))]), target_fixture_id=9,
        decision_at=pd.Timestamp("2025-04-01T11:00:00Z").to_pydatetime(), event_metrics=appended_metrics,
    )
    columns = ("ev11_rate_edge", "ev11_r5_edge", "rest_days_dir", "games_7d_dir", "games_14d_dir")
    assert {col: after[col] for col in columns} == {col: before[col] for col in columns}
    assert 2 not in after["history_fixture_ids"]


def test_early_opportunity_survives_terminal_market_withdrawal() -> None:
    """有 19:00 报价的键即使终盘底表缺失，也进入权威 Early 候选池。"""
    terminal = pd.DataFrame([
        {"match_id": 1001, "pair_id": "1001_corner_asian", "market_key": "corner_asian", "side_tag": "home", "market": "全场让角", "mcat": "corner", "kind": "hcap", "pool_tag": "Real_Asian", "is_half": 0, "is_star": 0, "line": -1.0},
        {"match_id": 1002, "pair_id": "1002_corner_line", "market_key": "corner_line", "side_tag": "over", "market": "全场大小角", "mcat": "corner", "kind": "total", "pool_tag": "Real_Asian", "is_half": 0, "is_star": 0, "line": 9.5},
    ])
    opening = pd.DataFrame([
        {"match_id": 1002, "market_key": "corner_asian", "side_tag": "home", "recorded_at": pd.Timestamp("2025-04-01T10:55:00Z"), "opening_line": -0.5},
    ])
    expanded = _expand_opening_candidates(terminal, opening)
    opportunity = expanded.loc[(expanded.match_id == 1002) & (expanded.market_key == "corner_asian") & (expanded.side_tag == "home")]
    assert len(opportunity) == 1
    assert bool(opportunity.iloc[0]["_opening_candidate_added"])
    assert opportunity.iloc[0]["pair_id"] == "1002_corner_asian_early1900"
    quoted = opportunity.merge(opening, on=["match_id", "market_key", "side_tag"], validate="one_to_one")
    assert quoted.iloc[0]["recorded_at"] == pd.Timestamp("2025-04-01T10:55:00Z")
    assert float(quoted.iloc[0]["opening_line"]) == -0.5


def test_early_future_terminal_append_does_not_change_opening_candidate_keys() -> None:
    """只追加未来终盘市场行不会改变以既有 19:00 lookup 为准的候选键。"""
    terminal = pd.DataFrame([
        {"match_id": 1002, "pair_id": "1002_corner_line", "market_key": "corner_line", "side_tag": "over", "market": "全场大小角", "mcat": "corner", "kind": "total", "pool_tag": "Real_Asian", "is_half": 0, "is_star": 0, "line": 9.5},
        {"match_id": 1003, "pair_id": "1003_corner_asian", "market_key": "corner_asian", "side_tag": "home", "market": "全场让角", "mcat": "corner", "kind": "hcap", "pool_tag": "Real_Asian", "is_half": 0, "is_star": 0, "line": -1.0},
    ])
    opening = pd.DataFrame([{"match_id": 1002, "market_key": "corner_asian", "side_tag": "home"}])
    first = _expand_opening_candidates(terminal, opening)
    later_terminal = pd.concat([terminal, pd.DataFrame([{"match_id": 1004, "pair_id": "1004_goal_line", "market_key": "goal_line", "side_tag": "over", "market": "全场大小球", "mcat": "goal", "kind": "total", "pool_tag": "Real_Asian", "is_half": 0, "is_star": 0, "line": 2.5}])], ignore_index=True)
    second = _expand_opening_candidates(later_terminal, opening)
    keys = ["match_id", "market_key", "side_tag"]
    first_keys = first.loc[first.match_id.eq(1002), keys].sort_values(keys).reset_index(drop=True)
    second_keys = second.loc[second.match_id.eq(1002), keys].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(first_keys, second_keys)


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
