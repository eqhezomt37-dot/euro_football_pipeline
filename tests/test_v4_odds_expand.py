"""纯合成 5Dollar tick；没有 SQLite、供应商 API 或生产快照。"""
from datetime import datetime, timezone
import json

import polars as pl
from polars.testing import assert_frame_equal
import pytest

from dataprep.odds_expand import ODDS_TICK_SCHEMA, expand_5dollar_history, expand_5dollar_ticks

FID = 3_101_234_567
AT = "2025-08-09T19:00:00+08:00"


def test_archived_handicap_identity_and_price_format():
    raw = [{"recorded_at": AT, "line": "-0.75", "home": "1.91", "away": 2, "tick_id": "provider-7"}]
    frame = expand_5dollar_ticks(json.dumps(raw), fixture_id=FID, market="asian_half")
    assert frame.schema == ODDS_TICK_SCHEMA
    tick = frame.row(0, named=True)
    assert (tick["fixture_id"], tick["market"], tick["period"]) == (FID, "asian_handicap_half", "half")
    assert (tick["line_quarters"], tick["home_decimal"], tick["away_decimal"]) == (-3, 1.91, 2.0)
    assert (tick["source"], tick["bookmaker"], tick["source_quote_id"]) == ("5dollar", "bet365", "provider-7")
    assert tick["recorded_at"] == datetime(2025, 8, 9, 11, tzinfo=timezone.utc)
    assert tick["available_at"] is None
    assert tick["structural_valid"] is True
    assert tick["quote_key"] and tick["record_key"]


def test_wrapped_three_sided_and_explicit_draw_required():
    ticks = [
        {"recorded_at": "2025-08-09T10:00:00Z", "home": 2.2, "draw": 3.3, "away": 2.7},
        {"recorded_at": AT, "home": 2.2, "away": 2.7},
    ]
    raw = {"data": {"bookmaker": {"slug": "Bet365"}, "market": "1x2", "ticks": ticks}}
    rows = expand_5dollar_ticks(raw, fixture_id=str(FID), market="1x2").to_dicts()
    assert rows[0]["structural_valid"] and rows[0]["draw_decimal"] == 3.3
    assert all(row["line_quarters"] is None for row in rows)
    assert rows[1]["validation_flags"] == ["missing_draw"] and not rows[1]["structural_valid"]


@pytest.mark.parametrize(
    ("market", "expected", "period"),
    [
        ("goalline", "goal_line", "full"),
        ("goalline_half", "goal_line_half", "half"),
        ("corner", "corner_line", "full"),
        ("corner_half", "corner_line_half", "half"),
        ("cards", "card_line", "full"),
    ],
)
def test_over_under_mapping(market, expected, period):
    row = expand_5dollar_ticks(
        [{"recorded_at": AT, "line": 2.25, "over": 2.02, "under": 1.8}],
        fixture_id=FID, market=market,
    ).row(0, named=True)
    assert row["structural_valid"]
    assert (row["market"], row["period"], row["line_quarters"]) == (expected, period, 9)
    assert (row["over_decimal"], row["under_decimal"], row["home_decimal"]) == (2.02, 1.8, None)


def test_btts_unlined_and_no_cross_side_fallback():
    base = {"recorded_at": AT, "yes": "1.7", "no": "2.20"}
    row = expand_5dollar_ticks([base], fixture_id=FID, market="btts").row(0, named=True)
    assert row["structural_valid"] and row["line_quarters"] is None
    assert (row["yes_decimal"], row["no_decimal"]) == (1.7, 2.2)
    row = expand_5dollar_ticks(
        [{"recorded_at": AT, "line": 3, "home": 2, "away": 2.1}],
        fixture_id=FID, market="goalline",
    ).row(0, named=True)
    assert row["validation_flags"] == ["missing_over", "missing_under"]


def test_precise_time_sort_and_no_lookahead():
    early = {"recorded_at": "2025-08-09T10:59:59.123456000+00:00", "line": 0, "home": 1.95, "away": 2}
    later = {**early, "recorded_at": AT}
    game = {**early, "recorded_at": "2025-08-09T11:30:00Z", "minute": 0}
    rows = expand_5dollar_ticks(
        [game, later, early], fixture_id=FID, market="asian", kickoff_at="2025-08-09T11:30:00Z",
    ).to_dicts()
    assert rows[0]["recorded_at"].microsecond == 123456
    assert rows[0]["line_quarters"] == 0
    assert rows[0]["structural_valid"] and rows[1]["structural_valid"]
    assert set(rows[2]["validation_flags"]) == {"at_or_after_kickoff", "in_play_tick"}
    assert all(row["available_at"] is None for row in rows)


def test_invalid_timestamp_and_price_stay_visible():
    tick = {"recorded_at": "2025-08-09T11:00:00", "line": 2.3, "home": 0.8,
            "away": None, "anomaly_flags": {"vendor_reason": "late-feed"}, "more_metadata": 7}
    out = expand_5dollar_ticks([tick], fixture_id=FID, market="asian").row(0, named=True)
    assert out["recorded_at"] is out["line_quarters"] is out["home_decimal"] is out["quote_key"] is None
    assert set(out["validation_flags"]) == {
        "invalid_recorded_at", "invalid_line", "invalid_home", "missing_away", "source_anomaly",
    }
    assert json.loads(out["raw_tick_json"]) == tick
    assert json.loads(out["source_anomalies_json"]) == {"anomaly_flags": {"vendor_reason": "late-feed"}}


def test_exact_dup_and_conflict_without_best_price():
    base = {"recorded_at": AT, "line": "-0.25", "home": "1.85", "away": "2.01"}
    other_price = {**base, "home": "1.99"}
    other_line = {**base, "line": "0"}
    raw = [other_price, base, other_line, dict(reversed(list(base.items())))]
    d1 = expand_5dollar_ticks(raw, fixture_id=FID, market="asian")
    d2 = expand_5dollar_ticks(list(reversed(raw)), fixture_id=FID, market="asian")
    assert_frame_equal(d1, d2)
    assert d1.height == 3 and d1["record_key"].n_unique() == 3
    same_slot = d1.filter(pl.col("line_quarters") == -1)
    assert same_slot["quote_key"].n_unique() == 1
    assert set(same_slot["home_decimal"].to_list()) == {1.85, 1.99}
    assert same_slot["validation_flags"].to_list() == [["conflicting_quote"], ["conflicting_quote"]]
    assert d1.filter(pl.col("line_quarters") == 0)["structural_valid"].item()


@pytest.mark.parametrize(
    ("raw", "flag"),
    [
        ("{bad", "invalid_json"),
        ('{"data":{"ticks":[],"ticks":[1]}}', "invalid_json"),
        ({"data": {}}, "invalid_envelope"),
        ([None], "invalid_tick"),
    ],
)
def test_unparseable_items_not_misreported_as_empty(raw, flag):
    out = expand_5dollar_ticks(raw, fixture_id=FID, market="asian")
    assert out.height == 1 and flag in out["validation_flags"].item().to_list()
    assert not out["structural_valid"].item()


def test_typed_empty_and_mismatched_bookmaker():
    empty = expand_5dollar_ticks('{"data":{"ticks":[]}}', fixture_id=FID, market="asian")
    assert empty.is_empty() and empty.schema == ODDS_TICK_SCHEMA
    raw = [{"recorded_at": AT, "line": 0, "home": 2, "away": 1.9, "bookmaker": "other"}]
    bad = expand_5dollar_ticks(raw, fixture_id=FID, market="asian").row(0, named=True)
    assert bad["bookmaker"] == "other"
    assert bad["validation_flags"] == ["bookmaker_mismatch"] and not bad["structural_valid"]


@pytest.mark.parametrize("fixture", ["0", -1, 2**63, True, 3.1])
def test_invalid_outer_ids_are_not_coerced(fixture):
    with pytest.raises((ValueError, pl.exceptions.InvalidOperationError)):
        expand_5dollar_ticks([], fixture_id=fixture, market="asian")


def test_exact_json_line_and_timestamp_precision():
    raw = '[{"recorded_at":"2025-08-09T11:00:00.0000001Z","line":0.250000000000000001,"home":1.9,"away":2}]'
    row = expand_5dollar_ticks(raw, fixture_id=FID, market="asian").row(0, named=True)
    assert row["recorded_at"] is row["line_quarters"] is None
    assert set(row["validation_flags"]) == {"invalid_line", "invalid_recorded_at"}


def test_archive_and_wrapped_same_record_share_identity():
    # 同一源响应的数字尾零及标准公司外壳不是新的逐笔记录。
    tick = {"recorded_at": AT, "line": -0.25, "home": 1.9, "away": 2}
    archive = expand_5dollar_ticks([tick], fixture_id=FID, market="asian")
    payload = '{"data":{"bookmaker":{"slug":"bet365"},"ticks":[{"recorded_at":"' + AT + '","line":-0.250,"home":1.900,"away":2.0}]}}'
    wrapped = expand_5dollar_ticks(payload, fixture_id=FID, market="asian")
    assert_frame_equal(archive, wrapped)


def test_fixture_and_market_mismatch_keep_upstream_header():
    tick = {"recorded_at": AT, "line": 0, "home": 2, "away": 1.9, "bookmaker": "Bet365"}
    raw = {"data": {"bookmaker": {"slug": "another"}, "fixture_id": FID + 1, "market": "goalline", "ticks": [tick]}}
    row = expand_5dollar_ticks(raw, fixture_id=FID, market="asian").row(0, named=True)
    assert set(row["validation_flags"]) == {"bookmaker_mismatch", "fixture_mismatch", "market_mismatch"}
    assert json.loads(row["source_anomalies_json"]) == {
        "envelope_bookmaker": "another", "reported_market": "goalline", "reported_fixture_id": FID + 1,
    }
    assert not row["structural_valid"]


def test_negative_totals_are_not_handicaps_and_unsigned_id_stays_int64():
    fixture = pl.Series("fixture_id", [FID], dtype=pl.UInt32).item()
    out = expand_5dollar_ticks(
        [{"recorded_at": AT, "line": -0.25, "over": 2, "under": 2}],
        fixture_id=fixture, market="goalline",
    )
    assert out["fixture_id"].dtype == pl.Int64 and out["fixture_id"].item() == FID
    assert out["line_quarters"].item() is None
    assert out["validation_flags"].item().to_list() == ["invalid_line"]


@pytest.mark.parametrize("line", [-0.25, -0.50, -0.75, 0., 0.25])
def test_half_total_signed_lines(line):
    total = [{"recorded_at": AT, "line": line, "over": 1.9, "under": 2.0}]
    handicap = [{"recorded_at": AT, "line": line, "home": 1.9, "away": 2.0}]
    # 总盘 <= 0 数学非法；+0.25 可结算；同一负盘口/平手盘在让盘属于合法方向。
    output = expand_5dollar_ticks(total, fixture_id=FID, market="goalline_half")
    peer = expand_5dollar_ticks(handicap, fixture_id=FID, market="asian_half")
    assert output["structural_valid"].item() == (line > 0)
    assert peer["structural_valid"].item()
    assert peer["line_quarters"].item() == line * 4


@pytest.mark.parametrize("line,stamp,away,invalid", [
    (0., "2025-08-09T11:00:00Z", 2., True),
    (.25, "2025-08-09T11:00:00Z", 2., False),
    (.25, "2025-08-09T11:00:01Z", 2., False),
    (.75, "2025-08-09T11:00:00Z", 2., False),
])
def test_half_total_crosstalk_requires_exact_peer(line, stamp, away, invalid):
    total = [{"recorded_at": AT, "line": line, "over": 1.9, "under": 2.0}]
    peer = [{"recorded_at": stamp, "line": line, "home": 1.9, "away": away}]
    args = dict(fixture_id=FID, market="goalline_half", asian_half_ticks=peer)
    result = expand_5dollar_ticks(total, **args)
    assert result["structural_valid"].item() == (not invalid)
    if invalid:
        assert result["validation_flags"].item().to_list() == ["invalid_line"]
    assert_frame_equal(result, expand_5dollar_ticks(total + total, **args))


def test_duplicate_api_history_ids_merge_under_canonical_int64_id():
    canonical, duplicate = 3_308_019_339, 2_716_010_485
    tick = {"recorded_at": AT, "line": "-0.75", "home": 1.91, "away": 1.99}
    rows = [
        {"fixture_id": canonical, "market": "asian", "ticks_json": json.dumps([tick])},
        {"fixture_id": duplicate, "market": "asian", "ticks_json": json.dumps([tick])},
    ]
    result = expand_5dollar_history(
        rows, fixture_id=canonical, market="asian", duplicate_api_ids=str(duplicate),
    )
    assert result.height == 1
    assert result["fixture_id"].dtype == pl.Int64 and result["fixture_id"].item() == canonical
    assert result["line_quarters"].item() == -3


def test_cross_batch_same_time_different_prices_are_both_flagged():
    canonical, duplicate = 3_308_019_339, 2_716_010_485
    rows = [
        {"fixture_id": canonical, "ticks_json": json.dumps([
            {"recorded_at": AT, "line": "-0.25", "home": 1.85, "away": 2.01},
        ])},
        {"fixture_id": duplicate, "ticks_json": json.dumps([
            {"recorded_at": AT, "line": "-0.25", "home": 1.99, "away": 1.87},
        ])},
    ]
    result = expand_5dollar_history(rows, fixture_id=canonical, market="asian", duplicate_api_ids=[duplicate])
    assert result.height == 2
    assert result["line_quarters"].to_list() == [-1, -1]
    assert result["validation_flags"].list.contains("conflicting_quote").to_list() == [True, True]


def test_duplicate_api_history_rejects_unlinked_id_and_wrong_market():
    with pytest.raises(ValueError, match="outside"):
        expand_5dollar_history(
            [{"fixture_id": FID + 1, "ticks_json": "[]"}], fixture_id=FID, market="asian",
        )
    with pytest.raises(ValueError, match="market"):
        expand_5dollar_history(
            [{"fixture_id": FID, "market": "goalline", "ticks_json": "[]"}],
            fixture_id=FID, market="asian",
        )


@pytest.mark.parametrize("marker", ["price_origin", "price_source"])
def test_conflicting_envelope_sources_are_rejected_before_dedup(marker):
    tick = {"recorded_at": AT, "line": -0.25, "home": 1.85, "away": 2.01}
    clean = {**tick, "line": 0}
    rows = [
        {"fixture_id": FID, "ticks_json": {"data": {marker: "observed", "ticks": [tick, clean]}}},
        {"fixture_id": FID, "ticks_json": {"data": {marker: "model_derived", "ticks": [tick]}}},
    ]
    frame = expand_5dollar_history(rows, fixture_id=FID, market="asian")
    # 倒序、重投都不能洗白冲突；不同盘口不受影响。
    assert_frame_equal(frame, expand_5dollar_history(rows[::-1] + rows, fixture_id=FID, market="asian"))
    assert frame.filter(pl.col("line_quarters") == 0)["structural_valid"].item()
    conflict = frame.filter(pl.col("line_quarters") == -1)
    assert conflict.height == conflict["record_key"].n_unique() == 2
    assert conflict["quote_key"].n_unique() == 1
    assert not conflict["structural_valid"].any() and conflict["price_source"].null_count() == 2
    assert conflict["validation_flags"].list.contains("conflicting_price_source").all()
    assert conflict["raw_tick_json"].n_unique() == 1
    evidence = [json.loads(value) for value in conflict["source_anomalies_json"]]
    assert any(item.get("pre_conflict_price_source") == "observed" for item in evidence)
    assert any(item.get("envelope_price_sources") == {marker: "model_derived"} for item in evidence)

    # 原身份中的错市场包不是同键来源矛盾。
    rows[1]["ticks_json"]["data"]["market"] = "goalline"
    separate = expand_5dollar_history(rows, fixture_id=FID, market="asian")
    assert separate.filter(pl.col("structural_valid")).height == 2
    assert not separate["validation_flags"].list.contains("conflicting_price_source").any()
