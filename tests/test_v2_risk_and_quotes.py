from __future__ import annotations

import json
import sqlite3
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from model.core.evaluation import (
    block_bootstrap_diff,
    evaluate_equity_and_risk,
    evaluate_strategy_benchmarks,
    paired_model_test,
    settlement_breakdown,
)
from model.core.pools import apply_execution_policy, compare_adjacent_lines, filter_pool
from model.pipelines.monitor_v2 import _health_check


def test_business_pool_names_and_old_aliases():
    df = pd.DataFrame({
        "is_star": [0, 1, 0, 1], "kind": ["hcap", "hcap", "btts", "team_total"],
        "mcat": ["goal", "corner", "goal", "goal"], "is_half": [0, 1, 0, 0],
    })
    assert len(filter_pool(df, "主流盘口池")) == len(filter_pool(df, "Real_Asian")) == 2
    assert len(filter_pool(df, "可下单真报价池")) == 1
    assert len(filter_pool(df, "双方进球池")) == 1
    assert len(filter_pool(df, "单队盘口池")) == 1


def test_adjacent_lines_compare_same_distribution_and_water_floor():
    result = compare_adjacent_lines([0, 1, 2], [.2, .5, .3], .75, .80, 1.0, .90)
    assert result["line_a"]["expected_unit"] != result["line_b"]["expected_unit"]
    assert result["preferred_line"] == .75
    assert result["expected_unit_diff"] == pytest.approx(
        result["line_a"]["expected_unit"] - result["line_b"]["expected_unit"]
    )
    assert sum(result["line_a"]["five_outcome_probabilities"].values()) == pytest.approx(1)


def test_under_adjacent_lines_and_objective_switch():
    """核对小球相邻线的不败概率，并验证默认目标和 EV 目标的排序方向。"""
    result = compare_adjacent_lines([0, 1, 2], [.2, .5, .3], .75, .8, 1.0, .9, side="under")
    assert result["line_a"]["unbeaten_rate"] == .2
    assert result["line_b"]["unbeaten_rate"] == .7
    assert sum(result["line_a"]["five_outcome_probabilities"].values()) == 1.0
    unb = compare_adjacent_lines([0, 1, 2], [.8, .05, .15], .75, 1.2, 1.0, .76, side="under")
    ev = compare_adjacent_lines([0, 1, 2], [.8, .05, .15], .75, 1.2, 1.0, .76,
                                side="under", objective="ev")
    assert unb["preferred_line"] == 1.0
    assert ev["preferred_line"] == .75


def test_execution_modes_separate_real_main_real_alt_and_theoretical_shift():
    df = pd.DataFrame({"line": [.75], "hk_odds": [.8], "is_star": [0], "kind": ["hcap"], "mcat": ["goal"],
                       "y_win": [0], "y_unb": [0], "y_push": [0], "unit": [-1],
                       "shift_hk": [.9], "shift_line": [.5], "shift_y_win": [1], "shift_y_unb": [1],
                       "shift_y_push": [0], "shift_unit": [1], "alt_hk": [.85], "alt_line": [1.0],
                       "alt_y_win": [0], "alt_y_unb": [1], "alt_y_push": [1], "alt_unit": [0]})
    assert apply_execution_policy(df).iloc[0]["exec_line"] == .75
    assert apply_execution_policy(df).iloc[0]["quote_basis"] == "real_main"
    assert apply_execution_policy(filter_pool(df, "Real_Executable")).iloc[0]["exec_line"] == .75
    assert apply_execution_policy(df, mode="orig_main").iloc[0]["exec_line"] == .75
    assert apply_execution_policy(df, mode="real_alt_quote").iloc[0]["exec_line"] == 1.0
    assert apply_execution_policy(df, mode="theoretical_shift").iloc[0]["quote_basis"] == "theoretical_shift"


def test_alt_quote_works_without_settlement_labels_and_strict_mode_needs_quote_id():
    """赛前替代线候选无需标签，但严格真实报价必须有可验证的报价 ID。"""
    future = pd.DataFrame({"line": [.75], "hk_odds": [.8], "alt_line": [1.0], "alt_hk": [.85],
                           "alt_quote_id": ["alt-1"]})
    result = apply_execution_policy(future, mode="real_alt_quote", min_hk=None)
    assert result.iloc[0]["exec_line"] == 1.0
    assert result.iloc[0]["quote_basis"] == "real_alt"
    no_quote = future.assign(quote_id="", alt_quote_id="")
    assert apply_execution_policy(no_quote, mode="real_alt_quote", min_hk=None,
                                  require_quote_meta=True).empty


def test_three_win_rates_and_two_equity_curves():
    df = pd.DataFrame({"unit": [1, .5, 0, -1], "hk_odds": [.8] * 4,
                       "score": [2.1, 1.0, 2.2, 1.0], "kickoff_utc": pd.date_range("2026-01-01", periods=4)})
    stats = settlement_breakdown(df)
    assert stats["strict_full_win_rate"] == .25
    assert stats["any_profit_rate"] == .5 == stats["win_pct"] / 100
    assert stats["unbeaten_rate"] == .75
    risk = evaluate_equity_and_risk(df, high_thresh=2)
    assert risk["fixed_1u"]["cumulative_net_profit"] == pytest.approx(.2)
    assert risk["score_weighted"]["weighted_stake_units"] == 5
    assert risk["valid_quote_coverage"] == 1


def test_strategy_benchmarks_and_cross_dimension_two_bets():
    df = pd.DataFrame({"match_id": ["m1", "m1", "m2"], "mcat": ["goal", "corner", "goal"],
                       "score": [2, 1, 1.8], "unit": [1, -1, 0], "hk_odds": [.8] * 3,
                       "probability": [.7, .5, .6]})
    bench = evaluate_strategy_benchmarks(df)
    assert set(bench) == {"S0-market-benchmark", "S1-fixed-topk", "S2-selective",
                          "S3-probability-quote", "cross_dimension_top2"}
    assert bench["S1-fixed-topk"]["fixed_1u"]["n"] == 2
    assert bench["cross_dimension_top2"]["fixed_1u"]["n"] == 3


def test_block_bootstrap_and_paired_model_test():
    df = pd.DataFrame({"match_id": ["m1", "m1", "m2", "m2", "m3"], "season_round_key": [1, 1, 2, 2, 3],
                       "score_a": [2, 1, 2, 1, 1], "score_b": [1, 2, 1, 2, 1],
                       "candidate_id": ["c1", "c2", "c3", "c4", "c5"],
                       "unit": [1, -1, 0, 1, 1], "y_unb": [1, 0, 1, 1, 1], "y_win": [1, 0, 0, 1, 1]})
    boot = block_bootstrap_diff(pd.DataFrame({"match_id": [1, 1, 2], "a": [1, 0, 1], "b": [0, 0, 0]}), "a", "b")
    assert boot["n_blocks"] == 2
    paired = paired_model_test(df, "score_a", "score_b", k_per_round=1, n_boot=100)
    assert "block_bootstrap_diff" in paired
    assert paired["n_picks"] == 3
    assert "block_bootstrap_by_match" in paired
    assert paired["candidate_id_paired"]["n_paired_candidates"] == 1


def test_monitor_three_lights_separates_real_and_shadow(tmp_path, monkeypatch, capsys):
    """健康检查读取 V2 四表台账与影子 CSV，不再依赖已退役的 V1 predictions 表。"""
    db, shadow = tmp_path / "monitor.sqlite", tmp_path / "shadow.csv"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE v2_decisions (decision_id TEXT PRIMARY KEY, role TEXT)")
    conn.execute("CREATE TABLE v2_settlements (decision_id TEXT PRIMARY KEY, unit REAL)")
    for i in range(5):
        conn.execute("INSERT INTO v2_decisions VALUES (?,?)", (f"d{i}", "prod"))
        conn.execute("INSERT INTO v2_settlements VALUES (?,?)", (f"d{i}", 1.0))
    conn.commit()
    conn.close()
    pd.DataFrame({"score": range(8), "feature_a": [0] * 6 + [None, None],
                  "feature_b": [0] * 6 + [None, None]}).to_csv(shadow, index=False)
    report = _health_check(db, shadow)
    assert report["real_account"]["rows"] == 5
    assert report["real_account"]["settled_rows"] == 5
    assert report["shadow_account"]["written_to_predictions"] is False
    assert report["lights"]["v2_settlements"]["status"] == "正常"
    assert report["lights"]["feature_missing_spike"]["status"] == "告警"
    from model.pipelines import monitor_v2
    monkeypatch.setattr("sys.argv", ["monitor_v2", "--check", "--json", "--db", str(db), "--shadow", str(shadow)])
    assert monitor_v2.main() == 1
    cli = json.loads(capsys.readouterr().out)
    assert cli["shadow_account"]["written_to_predictions"] is False


def test_oddspapi_reads_only_target_fixture_and_keeps_bookmaker_source(tmp_path, monkeypatch):
    """核价只读取目标 fixture，并将 singbet 报价写入 singbet 行。"""
    import sys
    code_dir = str(Path(__file__).resolve().parents[1] / "code")
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    from ingest import oddspapi_quotes

    db = tmp_path / "quotes.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE fixture_odds_multi (fixture_id INTEGER NOT NULL, bookmaker TEXT NOT NULL, "
                     "bookmaker_name TEXT, odds_json TEXT NOT NULL, fetched_at TEXT NOT NULL, PRIMARY KEY(fixture_id,bookmaker))")
        conn.execute("INSERT INTO fixture_odds_multi VALUES (?,?,?,?,?)",
                     (321, "crown", "Crown", '{"corner_line":{"closing":{"line":8.5,"over":1.8,"under":2.0}}}', "old"))
        conn.executemany("INSERT INTO fixture_odds_multi VALUES (?,?,?,?,?)",
                         [(i, "pinnacle", "Pinnacle", "{}", "old") for i in range(1000, 5000)])
    real_connect = sqlite3.connect
    traced = []

    def traced_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(traced.append)
        return conn

    monkeypatch.setattr(oddspapi_quotes.sqlite3, "connect", traced_connect)
    market_map = tmp_path / "markets.json"
    market_map.write_text(json.dumps({"corner-total": {"market_key": "corner_line", "line": 9.5,
                                                         "outcomes": {"o": "over", "u": "under"}}}), encoding="utf-8")
    payloads = [
        {"fixtures": [{"id": 765, "tournamentSlug": "premier-league", "participant1Name": "Alpha FC",
                       "participant2Name": "Beta FC", "startTime": "2026-12-01T20:00:00Z"}]},
        {"bookmakerOdds": {"singbet": {"bookmakerName": "SingBet", "markets": {
            "corner-total": {"mainLine": True, "outcomes": {
                "o": {"players": {"0": {"price": 1.9, "active": True}}},
                "u": {"players": {"0": {"price": 1.9, "active": True}}},
            }}
        }}}},
    ]

    class Response:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self.payload

    calls = []

    def get(url, **kwargs):
        calls.append(url)
        return Response(payloads.pop(0))

    shown = pd.DataFrame([{"fixture_id": 321, "market_key": "corner_line", "league": "英超",
                           "home": "Alpha FC", "away": "Beta FC", "kickoff_utc": "2026-12-01T20:00:00Z"}])
    result = oddspapi_quotes.fetch_oddspapi_quotes_for_picks(
        shown, db, api_key="test", market_map_path=market_map, min_interval=0, http_get=get,
    )
    assert result["updated"] == 1
    assert len(calls) == 2
    target_selects = [query for query in traced if "SELECT fixture_id, lower(bookmaker), odds_json" in query]
    assert len(target_selects) == 1 and "fixture_id IN ('321')" in target_selects[0]
    with sqlite3.connect(db) as conn:
        rows = dict((bookmaker, (name, json.loads(raw))) for bookmaker, name, raw in conn.execute(
            "SELECT bookmaker,bookmaker_name,odds_json FROM fixture_odds_multi WHERE fixture_id=321"))
    assert rows["crown"][0] == "Crown"
    assert rows["crown"][1]["corner_line"]["closing"]["line"] == 8.5
    assert rows["singbet"][0] == "SingBet"
    assert rows["singbet"][1]["corner_line"]["closing"]["line"] == 9.5


def test_oddspapi_skips_equally_near_fixture_candidates(tmp_path):
    """同队名且开球时间等距的多个候选必须跳过并说明歧义。"""
    import sys
    code_dir = str(Path(__file__).resolve().parents[1] / "code")
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    from ingest import oddspapi_quotes

    db = tmp_path / "ambiguous.sqlite"
    market_map = tmp_path / "markets.json"
    market_map.write_text("{}", encoding="utf-8")
    fixtures = [{"id": fid, "tournamentSlug": "premier-league", "participant1Name": "Alpha FC",
                 "participant2Name": "Beta FC", "startTime": "2026-12-01T20:00:00Z"}
                for fid in (765, 766)]

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"fixtures": fixtures}

    calls = []
    shown = pd.DataFrame([{"fixture_id": 321, "market_key": "corner_line", "league": "英超",
                           "home": "Alpha FC", "away": "Beta FC", "kickoff_utc": "2026-12-01T20:00:00Z"}])
    result = oddspapi_quotes.fetch_oddspapi_quotes_for_picks(
        shown, db, api_key="test", market_map_path=market_map,
        http_get=lambda url, **kwargs: (calls.append(url) or Response()),
    )
    assert len(calls) == 1
    assert result["fetched"] == result["updated"] == 0
    assert any("ambiguous fixture match" in error for error in result["errors"])
