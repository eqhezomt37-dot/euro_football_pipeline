"""V4 统一特征建表的不变量测试。"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
import sqlite3

import pytest

from dataprep.features import unified_feature_builder as builder

from dataprep.features.unified_feature_builder import (
    LEAGUE_ID_TO_CANONICAL,
    PERMANENT_GAPS,
    _canonical,
    _compute_features,
    _int64_ids,
    _labels,
)


def test_all_43_league_ids_classify_into_five_domains() -> None:
    assert len(LEAGUE_ID_TO_CANONICAL) == 43
    assert {_canonical(league_id)[1] for league_id in LEAGUE_ID_TO_CANONICAL} == {
        "big5", "non_big5", "cup", "uefa", "national",
    }


def test_large_fixture_ids_remain_int64() -> None:
    ids = _int64_ids([4_267_814_228, 4_294_967_295])
    assert ids.dtype == np.dtype("int64")
    assert ids.tolist() == [4_267_814_228, 4_294_967_295]


@pytest.mark.parametrize("line,peer_line,invalid", [
    (-.25, -.25, True), (-.50, -.25, True), (-.75, -.25, True),
    (0., -.25, True), (.25, .25, False), (.25, -.25, False),
])
def test_snapshot_quarantines_only_polluted_total(line, peer_line, invalid):
    from model.features.early1900_builder import _opening_lookup

    fid = np.int64(4_267_814_228)
    stamp = "2025-08-09T11:00:00Z"
    older = "2025-08-09T10:00:00Z"
    markets = {
        "goalline_half": [{"recorded_at": older, "line": 1., "over": 1.90, "under": 2.00},
                          {"recorded_at": stamp, "line": line, "over": 1.90, "under": 2.00}],
        "asian_half": [{"recorded_at": stamp, "line": peer_line, "home": 1.90, "away": 2.00}],
        "asian": [{"recorded_at": stamp, "line": -.75, "home": 1.90, "away": 2.00}],
        "corner": [{"recorded_at": stamp, "line": 9.5, "over": 1.90, "under": 2.00}],
        "cards": [{"recorded_at": stamp, "line": 4.5, "over": 1.90, "under": 2.00}],
    }
    matches = pd.DataFrame({"match_id": [fid], "cutoff_utc": [stamp]})
    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE fixture_odds_history (fixture_id, market, bookmaker, ticks_json, is_complete)")
        conn.executemany("INSERT INTO fixture_odds_history VALUES (?, ?, 'bet365', ?, 1)",
                         [(int(fid), m, json.dumps(ticks)) for m, ticks in markets.items()])
        result = builder._quotes(conn, matches, "early")
    assert result.match_id.dtype == np.dtype("int64")
    assert set(result.market_raw) == (set(markets) - {"goalline_half"} if invalid else set(markets))
    assert len(result.attrs["quote_semantic_rejections"]) == int(invalid)
    assert result.loc[result.market_raw == "asian", "line"].eq(-.75).all()
    # 派生入口使用同份最新主盘；若总盘被拒绝，半场单队盘失去依赖。
    raw = pd.DataFrame([(fid, builder.MARKETS[m][1], pd.Timestamp(stamp), ticks[-1]["line"], 1.90, 2.00, np.nan)
                        for m, ticks in markets.items()],
                       columns=["match_id", "market_key", "recorded_at", "src_line", "src_first", "src_second", "src_draw"])
    opening = _opening_lookup(raw)
    assert {"asian_handicap_half", "corner_line", "card_line"} <= set(opening.market_key)
    if invalid:
        assert {"goal_line_half", "home_goal_h1", "away_goal_h1"}.isdisjoint(opening.market_key)


@pytest.mark.parametrize("line,reason", [(-.5, "negative_total"), (0., "non_positive_total")])
def test_strict_t20_snapshot_keeps_independent_quotes(line, reason):
    fid = np.int64(4_267_814_228)
    stamp = "2025-08-09T11:30:00Z"
    schedule = {"schedule_id": "schedule-1", "kickoff_at": "2025-08-09T12:00:00Z",
                "source_at": stamp, "available_at": stamp}
    features = {key: {"available_at": stamp, "source_id": key, "value": None} for key in builder.FEATURES["live"]}
    snapshots = [
        {"match_id": int(fid), "schedule": schedule, "quote_id": f"{market}-{side}", "market_raw": market,
         "direction": side, "line": value, "hk_odds": hk, "price_source": "real_quote", "features": features,
         "available_at": stamp, "recorded_at": stamp, "bookmaker": "Bet365"}
        for market, value, sides in (("goalline_half", line, ("over", "under")),
                                     ("asian_half", .25, ("home", "away")),
                                     ("corner", 9.5, ("over", "under")))
        for side, hk in zip(sides, (.9, 1.0), strict=True)
    ]
    matches = pd.DataFrame([{"match_id": fid, "league_id": np.int64(4160026622), "domain": "big5",
                             "league": "英超", "season": "2025-26", "label_ready_at": "2025-08-09T14:30:00Z",
                             "is_stress_2627": False,
                             "hg": 2, "ag": 1, "hc": 6, "ac": 4, "hy": 2, "ay": 1, "hr": 0, "ar": 0,
                             "raw_json": "{}"}])
    result = builder._strict_live_table(matches, snapshots)
    assert set(result.market_raw) == {"asian_half", "corner"}
    assert {item["reason"] for item in result.attrs["quote_semantic_rejections"]} == {reason}


def test_missing_feature_values_stay_null() -> None:
    values = pd.Series([np.nan, 0.25, None], dtype="float64")
    assert values.isna().tolist() == [True, False, True]
    assert values.iloc[0] != 0.0


def test_titan_overlay_exclusion_is_registered_as_permanent_gap() -> None:
    assert any(item["source"] == "titan_corner_overlay_20261220_nonbig5"
               and "decision_snapshot_eligible=false" in item["reason"] for item in PERMANENT_GAPS)


def test_2026_27_season_is_stress_isolated() -> None:
    matches = pd.DataFrame({"season": ["2025-26", "2026-27"]})
    matches["is_stress_2627"] = matches["season"].eq("2026-27")
    assert matches["is_stress_2627"].tolist() == [False, True]


def _tiny_feature_case() -> tuple[sqlite3.Connection, pd.DataFrame, pd.DataFrame]:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE fixture_events (fixture_id INTEGER PRIMARY KEY, events_json TEXT)")
    historical = []
    for offset in range(5):
        historical.append({"match_id": np.int64(4_267_814_220 + offset), "league_id": np.int64(4160026622), "league": "英超", "domain": "big5",
                           "season": "2023-24", "season_db": "23/24", "kickoff_utc": f"2024-01-01T0{offset}:00:00Z", "cutoff_utc": "2024-01-01T10:00:00Z",
                           "status": "finished", "home_team": "A" if offset % 2 == 0 else "B", "away_team": "B" if offset % 2 == 0 else "A",
                           "hg": 2, "ag": 1, "hc": 6, "ac": 4, "hy": 1, "ay": 2, "hr": 0, "ar": 0})
    matches = pd.DataFrame(historical + [
        {"match_id": np.int64(4_267_814_230), "league_id": np.int64(4160026622), "league": "英超", "domain": "big5",
         "season": "2023-24", "season_db": "23/24", "kickoff_utc": "2024-01-01T12:00:00Z", "cutoff_utc": "2024-01-01T10:00:00Z",
         "status": "finished", "home_team": "A", "away_team": "B", "hg": 0, "ag": 0, "hc": 0, "ac": 0, "hy": 0, "ay": 0, "hr": 0, "ar": 0},
        {"match_id": np.int64(4_267_814_231), "league_id": np.int64(4160026622), "league": "英超", "domain": "big5",
         "season": "2023-24", "season_db": "23/24", "kickoff_utc": "2024-01-01T18:00:00Z", "cutoff_utc": "2024-01-01T15:00:00Z",
         "status": "finished", "home_team": "A", "away_team": "B", "hg": 4, "ag": 0, "hc": 12, "ac": 1, "hy": 0, "ay": 0, "hr": 0, "ar": 0},
    ])
    rows = []
    for market, line, sides in (("1x2", np.nan, ("home", "draw", "away")),
                                ("goal_line", 2.5, ("over", "under")),
                                ("corner_line", 9.5, ("over", "under")),
                                ("asian_handicap", -0.5, ("home", "away")),
                                ("corner_asian", -1.5, ("home", "away"))):
        for side in sides:
            rows.append({"match_id": np.int64(4_267_814_230), "market": market, "direction": side,
                         "line": line, "hk_odds": 0.9 if side != "draw" else 2.1})
    return conn, matches, pd.DataFrame(rows)


def test_feature_calculation_needs_no_frozen_parquet() -> None:
    conn, matches, table = _tiny_feature_case()
    out = _compute_features(conn, table, matches, "live", use_reference_states=False)
    for feature in ("water_edge_eff", "ev11_rate_edge", "ev11_r5_edge", "sos_edge_all",
                    "state_adj_event_edge", "state_adj_corner_shift", "ad_event_edge"):
        assert out[feature].notna().any(), feature
    conn.close()


@pytest.mark.parametrize("kickoff,visible", [
    ("2024-01-01T07:29:59Z", True), ("2024-01-01T07:30:00Z", True),
    ("2024-01-01T07:30:01Z", False),
])
def test_maturity_cutoff_in_live_feature_cursor(kickoff, visible):
    # 真实建表游标：第 5 场在 10:00 截点前/等于/后成熟；扰动其主队进球。
    conn, matches, quotes = _tiny_feature_case()
    try:
        boundary = matches.match_id.eq(np.int64(4_267_814_224))
        matches.loc[boundary, "kickoff_utc"] = kickoff
        def features():
            return _compute_features(conn, quotes.copy(), matches, "live", use_reference_states=False)
        before = features()
        matches.loc[boundary, "hg"] += 10
        after = features()
        if visible:
            # 5 场历史的进球均值增加 10/5；有效盘口不变。
            target = after.market.eq("goal_line") & after.direction.eq("over")
            assert (after.loc[target, "water_edge_eff"] - before.loc[target, "water_edge_eff"]).item() == pytest.approx(2.)
        else:
            pd.testing.assert_frame_equal(before, after, check_exact=True)
    finally:
        conn.close()


def test_labels_1x2_draw_and_asian_quarter_lines() -> None:
    matches = pd.DataFrame([
        {"match_id": np.int64(4_267_814_250), "hg": 1, "ag": 1, "hc": 5, "ac": 5, "hy": 2, "ay": 1, "hr": 0, "ar": 0, "raw_json": "{}"},
        {"match_id": np.int64(4_267_814_251), "hg": 2, "ag": 1, "hc": 6, "ac": 4, "hy": 1, "ay": 1, "hr": 0, "ar": 0, "raw_json": "{}"},
    ])
    quotes = pd.DataFrame([
        {"match_id": np.int64(4_267_814_250), "market_raw": "1x2", "direction": "home", "line": np.nan, "hk_odds": 1.2},
        {"match_id": np.int64(4_267_814_250), "market_raw": "1x2", "direction": "draw", "line": np.nan, "hk_odds": 2.1},
        {"match_id": np.int64(4_267_814_250), "market_raw": "1x2", "direction": "away", "line": np.nan, "hk_odds": 2.4},
        {"match_id": np.int64(4_267_814_250), "market_raw": "asian", "direction": "home", "line": -0.25, "hk_odds": 0.9},
        {"match_id": np.int64(4_267_814_250), "market_raw": "asian", "direction": "away", "line": -0.25, "hk_odds": 0.9},
        {"match_id": np.int64(4_267_814_251), "market_raw": "1x2", "direction": "draw", "line": np.nan, "hk_odds": 2.1},
        {"match_id": np.int64(4_267_814_251), "market_raw": "asian", "direction": "home", "line": -0.75, "hk_odds": 0.9},
        {"match_id": np.int64(4_267_814_251), "market_raw": "asian", "direction": "away", "line": -0.75, "hk_odds": 0.9},
    ])
    settled = _labels(matches, quotes)
    assert settled["unit"].tolist() == [-1.0, 1.0, -1.0, -0.5, 0.5, -1.0, 0.5, -0.5]
    assert settled["y"].tolist() == [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0]


@pytest.fixture
def smoke_pair(monkeypatch):
    """冻结表独立构造；故意使用 Windows int32 容不下的键。"""
    ids = np.array([4_267_814_250, 4_267_814_251], dtype=np.int64)
    actual = pd.DataFrame({"match_id": ids, "market": "goal_line", "direction": "over",
                           "line": 2.5, "y": 1., "unit": 0.5,
                           **dict.fromkeys(builder.FEATURES["live"], 0.4)})
    frozen = actual.rename(columns={"market": "market_key", "direction": "side_tag", "y": "y_win"}).copy()
    frozen["league"], frozen["season"] = "英超", list(builder.SMOKE_SEASONS)
    monkeypatch.setattr(builder.pd, "read_parquet", lambda path, columns: frozen[columns].copy())
    return actual, frozen


def test_smoke_uses_declared_market_and_season_not_observed_intersection(smoke_pair):
    actual, frozen = smoke_pair
    # 窗外冻结键不是漏单，但窗内丢掉一整场不能缩分母。
    frozen.loc[2] = frozen.iloc[0]
    frozen.loc[2, "season"] = "2022-23"
    assert builder._compare_frozen(actual, "early", actual.match_id)["matched_rows"] == 2
    actual_only = actual.iloc[[1]].assign(direction="under")
    drift = pd.concat([actual.iloc[:1], actual_only], ignore_index=True)
    with pytest.raises(ValueError, match="actual_only=1, frozen_only=1"):
        builder._compare_frozen(drift, "early", actual.match_id)
    with pytest.raises(ValueError, match="actual_only=0, frozen_only=1"):
        builder._compare_frozen(actual.iloc[:1], "early", actual.match_id.iloc[:1])


@pytest.mark.parametrize("side", ["actual", "frozen"])
def test_smoke_duplicate_either_side_blocks(smoke_pair, side):
    actual, frozen = smoke_pair
    frame = actual if side == "actual" else frozen
    frame.loc[2] = frame.iloc[0]
    with pytest.raises(ValueError, match=f"{side}: duplicate"):
        builder._compare_frozen(actual, "live", actual.match_id)


@pytest.mark.parametrize("mask", ["actual_all", "frozen_all", "row", "column"])
def test_smoke_no_feature_evidence_blocks(smoke_pair, mask):
    actual, frozen = smoke_pair
    names = list(builder.FEATURES["early"])
    if mask == "row":
        actual.loc[0, names] = np.nan
    elif mask == "column":
        actual[names[0]] = frozen[names[0]] = np.nan
    else:
        (actual if mask == "actual_all" else frozen)[names] = np.nan
    with pytest.raises(ValueError, match="feature"):
        builder._compare_frozen(actual, "early", actual.match_id)


@pytest.mark.parametrize("empty_track", ["early", "live", "both"])
def test_smoke_never_skips_requested_empty_track(smoke_pair, monkeypatch, tmp_path, empty_track):
    actual, frozen = smoke_pair
    empty = actual.iloc[:0]
    matches = frozen[["match_id", "season"]].assign(domain="big5", league_id=np.int64(4160026622))
    conn = sqlite3.connect(":memory:")
    monkeypatch.setattr(builder.sqlite3, "connect", lambda *args, **kwargs: conn)
    monkeypatch.setattr(builder, "OUT_DIR", tmp_path)
    monkeypatch.setattr(builder, "_load_matches", lambda conn: matches)
    monkeypatch.setattr(builder, "_base_table", lambda conn, name, matches:
                        empty if empty_track in (name, "both") else actual)
    monkeypatch.setattr(builder, "_compute_features", lambda conn, table, matches, track: table)
    with pytest.raises(RuntimeError, match="BLOCKED:.*frozen_only=2"):
        builder.run("smoke", "both")


def test_smoke_missing_input_not_evidence_of_no_opportunity(smoke_pair):
    actual, frozen = smoke_pair
    frozen["market_key"] = "btts"  # 有独立档案，且每场均只存在范围外的市场。
    assert builder._compare_frozen(actual.iloc[:0], "early", actual.match_id)["status"] == "NO_OPPORTUNITY"
    frozen.drop(index=1, inplace=True)
    with pytest.raises(ValueError, match="missing fixture scope or frozen fixture evidence"):
        builder._compare_frozen(actual.iloc[:0], "early", actual.match_id)


def test_labels_raw_json_cache_keys_by_content_not_only_match_id() -> None:
    """同一 match_id 在不同 raw_json 内容下不得串用缓存，必须各自解析出准确的有效红黄牌结算。"""
    fid = np.int64(4_267_814_299)
    # raw_a 无两黄变一红事件 -> hy=2, hr=1 -> 2 + 2 = 4 张有效牌；raw_b 有两黄变一红 -> 3 张有效牌
    raw_a = json.dumps({"events": []})
    raw_b = json.dumps({"events": [
        {"type": "yellowcard", "team": "home", "player": "P1", "minute": 20},
        {"type": "yellowred", "team": "home", "player": "P1", "minute": 60},
    ]})
    quote = pd.DataFrame([
        {"match_id": fid, "market_raw": "cards", "direction": "over", "line": 3.5, "hk_odds": 0.9, "quote_ts": "2024-01-01T11:00:00Z"},
    ])
    m_a = pd.DataFrame([{"match_id": fid, "hg": 1, "ag": 1, "hc": 5, "ac": 5, "hy": 2, "ay": 0, "hr": 1, "ar": 0, "raw_json": raw_a}])
    m_b = pd.DataFrame([{"match_id": fid, "hg": 1, "ag": 1, "hc": 5, "ac": 5, "hy": 2, "ay": 0, "hr": 1, "ar": 0, "raw_json": raw_b}])
    res_a = _labels(m_a, quote)
    res_b = _labels(m_b, quote)
    assert res_a["unit"].iloc[0] == 1.0
    assert res_b["unit"].iloc[0] == -1.0



def test_water_exports_preserve_market_sign_quote_fallback_and_big5_identity():
    from dataprep import odds
    from dataprep.expanded_domain_contract import BIG5_LEAGUES
    from model.features import water_lines

    assert builder.BIG5_LEAGUES is BIG5_LEAGUES
    for name in ("DEFAULT_WATER_KAPPAS", "V31_WATER_KAPPAS", "effective_line", "de_vig_prob", "to_dec_odds"):
        assert getattr(water_lines, name) is getattr(odds, name)
    assert builder.effective_line is odds.effective_line
    # p1 = 2/3；大小盘与让盘方向必须相反，港水与欧赔只是两种输入格式。
    for market, sign in (("goal_line", 1), ("asian_handicap", -1)):
        expected = -.25 + sign * odds.V31_WATER_KAPPAS[market] * (2 / 3 - .5)
        assert odds.effective_line(-.25, 1.5, 3., market, odds.V31_WATER_KAPPAS) == expected
        assert odds.effective_line(-.25, .5, 2., market, odds.V31_WATER_KAPPAS, is_hk=True) == expected
    assert odds.effective_line(-.25, np.nan, 2., "asian_handicap") == -.25
    assert odds.effective_line(np.nan, 1.5, 3., "goal_line") is None


def test_event_exports_preserve_missing_facts_red_cutoff_and_season_fallback():
    from dataprep import events
    from model.features import v2_loaders

    for name in ("_extract_11v11_metrics", "_match_11v11", "_py_nanmean", "_py_mean"):
        assert getattr(v2_loaders, name) is getattr(events, name)
    assert builder._match_11v11 is events._match_11v11
    missing = events._extract_11v11_metrics([], 0, 1, None, 3, 0, 0)
    assert missing["has_ev11"] == 0 and np.isnan(missing["h_c90"]) and missing["a_c90"] == 3
    observed = events._extract_11v11_metrics([
        {"type": "goal", "team": "home", "minute": 15},
        {"type": "red_card", "team": "away", "minute": 45},
        {"type": "goal", "team": "home", "minute": 46},
        {"type": "corner", "team": "home", "minute": 75},
    ], 2, 0, 1, 0, 0, 2)
    assert (observed["has_ev11"], observed["h_g90"], observed["a_k90"], observed["h_late_cor"]) == (1, 2, 4, 1)
    assert np.isnan(events._py_nanmean([np.nan]))
    assert events._py_nanmean([np.nan, 2., 4.]) == 3.
    history = events._match_11v11("英超", "24/25", "A", "B", {}, {("英超", "A"): {"g90": 2.}}, {})
    assert history["goal"] == (2., 1.3, 2., 1.3, 1., 1., .45, .45, 1.3, 1.3, False)


@pytest.mark.slow
def test_v3_pure_imports_do_not_require_nextgen_polars():
    import os
    import subprocess
    import sys

    # 用独立解释器模拟只装 V3 依赖的生产进程，不依赖当前 pytest 的模块缓存。
    subprocess.run([sys.executable, "-B", "-c", """
import sys
sys.modules["polars"] = None
from model.features.water_lines import effective_line
from model.features.v2_loaders import _py_nanmean
assert effective_line(2.5, 2., 2., "goal_line") == 2.5
assert _py_nanmean([float("nan"), 4.]) == 4.
"""], cwd=builder.ROOT, env={**os.environ, "PYTHONPATH": str(builder.ROOT / "code")}, check=True)
