"""Prior_V2 训练口径与全量打分报价来源导出的不变量测试。"""
from __future__ import annotations

from datetime import date
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from app.publish_to_modelscope import project_pick
from model.pipelines import predict_addons as addons
from model.pipelines import predict_daily as daily


def test_prior_uses_single_book_until_both_bundles_declare_multi():
    b365 = np.array([[2.10, 3.40, 3.70], [1.82, 3.80, 4.60]], dtype=float)
    pin = np.array([[1.90, 3.70, 4.30], [2.05, 3.60, 3.90]], dtype=float)
    crown = np.array([[2.25, 3.30, 3.30], [1.75, 3.90, 5.10]], dtype=float)
    missing = np.full(2, np.nan)
    jc = {}
    ww = {}

    single = addons._build_bundle_prior(
        b365, pin, crown, missing, missing, missing, missing, missing, missing, jc, ww,
    )[0]
    expected_single = addons.build_prior_v2(
        b365, np.full_like(b365, np.nan), np.full_like(b365, np.nan),
        missing, missing, missing, missing, missing, missing,
    )[0]
    np.testing.assert_allclose(single, expected_single, atol=1e-12, rtol=0)

    jc["prior_uses_multi_1x2"] = True
    ww["prior_uses_multi_1x2"] = True
    multi = addons._build_bundle_prior(
        b365, pin, crown, missing, missing, missing, missing, missing, missing, jc, ww,
    )[0]
    expected_multi = addons.build_prior_v2(
        b365, pin, crown, missing, missing, missing, missing, missing, missing,
    )[0]
    np.testing.assert_allclose(multi, expected_multi, atol=1e-12, rtol=0)
    assert not np.allclose(multi, single, atol=1e-6, rtol=0)


def test_scores_export_fills_quote_origin_for_publish_feed():
    scored = pd.DataFrame([
        {
            "match_id": "101", "fixture_id": "101", "kickoff_utc": "2026-12-15T12:00:00Z",
            "league": "英超", "home_team": "主队", "away_team": "客队", "matchup": "主队 vs 客队",
            "market": "亚洲让球", "market_key": "asian_handicap", "side_tag": "home",
            "line": -0.5, "hk_odds": 0.90, "score": 1.8, "decision_type": "official_pick",
            "stake_units": 1.0, "price_origin": "observed", "quote_bookmaker": "Bet365",
        },
        {
            "match_id": "102", "fixture_id": "102", "kickoff_utc": "2026-12-15T13:00:00Z",
            "league": "西甲", "home_team": "主队乙", "away_team": "客队乙", "matchup": "主队乙 vs 客队乙",
            "market": "亚洲让球", "market_key": "asian_handicap", "side_tag": "home",
            "line": -0.25, "hk_odds": 0.88, "score": 1.7, "decision_type": "official_pick",
            "stake_units": 1.0, "price_origin": "model_derived", "quote_bookmaker": "Bet365",
        },
    ])
    score_columns = ["match_id", "fixture_id", "kickoff_utc", "league", "home_team", "away_team",
                     "matchup", "market", "market_key", "side_tag", "line", "hk_odds", "score",
                     "decision_type", "stake_units", "price_origin", "quote_bookmaker", "quote_origin"]
    scores_export = scored.reindex(columns=score_columns).copy()
    daily._fill_scores_quote_origin(scores_export, scored)

    assert scores_export["quote_origin"].tolist() == ["Bet365（真实盘）", "Bet365（推算盘）"]
    for row, expected in zip(scores_export.to_dict(orient="records"), ("真实盘", "推算盘")):
        pick, _, _ = project_pick(row, date(2026, 12, 15), "early", "big5")
        assert pick["quote_origin"] == expected
