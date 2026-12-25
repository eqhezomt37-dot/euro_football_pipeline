from datetime import datetime, timedelta, timezone
from decimal import Decimal
from math import nextafter

import numpy as np
import pandas as pd
import polars as pl
import pytest

from infrastructure.contracts import CandidateKey
from dataprep.polars_ops import (
    UTC_US, aggregate_numeric, join_quote_values, line_quarters, normalize_ids, parse_utc,
)

MAX_U32 = 2**32 - 1
QUOTE = {
    "fixture_id": MAX_U32, "clock": "early_1900", "decision_at": "2025-02-06T11:00:00Z",
    "market": "asian_handicap", "period": "FT", "direction": "home",
    "target": "goal_margin", "line": -0.25,
}


def test_uint32_ids_widen_exactly_but_leave_null():
    raw = pl.DataFrame({"id": pl.Series([MAX_U32, 2**31 + 7, None], dtype=pl.UInt32)})
    original = raw.clone()
    normalized = normalize_ids(raw, "id")
    assert normalized.schema["id"] == pl.Int64
    assert normalized["id"].to_list() == [MAX_U32, 2**31 + 7, None]
    assert raw.equals(original)
    assert normalize_ids(pl.DataFrame({"id": [str(MAX_U32), None]}), "id").equals(
        normalized[[0, 2]],
    )


def test_k01_4_uint32_boundary_ids_survive_merge_and_isin():
    # pandas 路径也要保住超过 Windows int32 上限的 ID。
    ids = np.array([2**31 + 12345, 2**32 - 1], dtype=np.int64)
    left = pd.DataFrame({"fixture_id": ids, "match_id": ids.copy()})
    right = pd.DataFrame({"fixture_id": ids.copy(), "value": ["a", "b"]})
    merged = left.merge(right, on="fixture_id", how="left", validate="one_to_one")
    assert merged["fixture_id"].dtype == np.dtype("int64")
    assert (merged["fixture_id"] >= 0).all()
    assert merged["value"].tolist() == ["a", "b"]
    assert pd.Series(ids, dtype="int64").isin(right["fixture_id"]).all()
    assert merged["match_id"].tolist() == ids.tolist()


@pytest.mark.parametrize("value", [-1, 0, 3.0, True, " 42", "042", "2.5", 2**63])
def test_ids_reject_ambiguous_or_out_of_range_values(value):
    with pytest.raises((ValueError, pl.exceptions.InvalidOperationError)):
        normalize_ids(pl.DataFrame({"id": [value]}), "id")


def test_parse_utc_matches_offset_instant_and_retains_microseconds():
    raw = pl.DataFrame({"t": ["2025-02-06T11:00:00.123456Z", "2025-02-06 19:00:00.123456+08:00", None]})
    expected = datetime(2025, 2, 6, 11, 0, 0, 123456, tzinfo=timezone.utc)
    parsed = parse_utc(raw, "t")
    assert parsed.schema["t"] == UTC_US
    assert parsed["t"].to_list() == [expected, expected, None]
    shanghai = parsed.with_columns(pl.col("t").dt.convert_time_zone("Asia/Shanghai"))
    assert parse_utc(shanghai, "t").equals(parsed)


@pytest.mark.parametrize("value", ["2025-02-06T11:00:00", "2025-02-06", "2025-02-06T11:00:00.1234567Z", "2016-12-31T23:59:60Z"])
def test_parse_utc_rejects_guessing_or_precision_loss(value):
    with pytest.raises(ValueError, match="explicit UTC offset"):
        parse_utc(pl.DataFrame({"t": [value]}), "t")


def test_parse_utc_rejects_naive_typed_values_and_significant_ns():
    with pytest.raises(ValueError, match="zoned"):
        parse_utc(pl.DataFrame({"t": [datetime(2025, 2, 6, 11)]}), "t")
    nanos = pl.Series("t", [1_738_839_600_123_456_789], dtype=pl.Int64).cast(pl.Datetime("ns", "UTC"))
    with pytest.raises(ValueError, match="lose precision"):
        parse_utc(nanos.to_frame(), "t")


@pytest.mark.parametrize(
    ("raw", "want"),
    [
        (pl.Series([-1.25, -0.0, 1.75, None], dtype=pl.Float32), [-5, 0, 7, None]),
        (pl.Series([-(2**61), 2**61 - 1, None], dtype=pl.Int64), [-(2**63), 2**63 - 4, None]),
        (pl.Series([Decimal("-0.25"), Decimal("0.75"), None], dtype=pl.Decimal(38, 38)), [-1, 3, None]),
        (pl.Series([Decimal("2305843009213693951.75")], dtype=pl.Decimal(38, 2)), [2**63 - 1]),
    ],
)
def test_exact_quarter_line_supports_typed_numeric_inputs(raw, want):
    quarters = line_quarters(raw)
    assert quarters.dtype == pl.Int64
    assert quarters.to_list() == want


@pytest.mark.parametrize("raw", [
    pl.Series([0.1]), pl.Series([float("nan")]), pl.Series([float("inf")]),
    pl.Series([nextafter(0.25, 1.0)]), pl.Series([2**61]),
    pl.Series([Decimal("0.2500000000000001")]), pl.Series(["0.25"]), pl.Series([True]),
])
def test_no_silent_rounding_float_or_decimal(raw):
    with pytest.raises((ValueError, pl.exceptions.InvalidOperationError)):
        line_quarters(raw)


def test_left_join_matches_scalar_contract_and_keeps_order_and_absence():
    rows = [
        QUOTE | {"fixture_id": 2**31 + 1, "left_tag": "unknown"},
        QUOTE | {"left_tag": "match"},
        QUOTE | {"line": 0.0, "left_tag": "zero"},
        QUOTE | {"line": None, "left_tag": "missing line"},
        QUOTE | {"line": None, "market": "1x2", "left_tag": "unlined"},
    ]
    rhs_rows = [
        QUOTE | {"decision_at": "2025-02-06T19:00:00+08:00", "quality": 0, "fixture_id": MAX_U32},
        QUOTE | {"line": None, "quality": 3},
        QUOTE | {"line": 0.0, "quality": None},
        QUOTE | {"line": None, "market": "1x2", "quality": 4},
    ]
    left = pl.DataFrame(rows, schema_overrides={"fixture_id": pl.UInt32})
    right = pl.DataFrame(rhs_rows)
    joined = join_quote_values(left, right, values=["quality"])
    assert joined.schema["fixture_id"] == pl.Int64
    assert joined.schema["decision_at"] == UTC_US
    assert joined.schema["line_quarters"] == pl.Int64
    assert joined["left_tag"].to_list() == ["unknown", "match", "zero", "missing line", "unlined"]
    assert joined["quality"].to_list() == [None, 0, None, None, None]
    assert joined["line_quarters"].to_list() == [-1, -1, 0, None, None]

    # 用现有独立标量合同核对完整键，而不是沿用 dataframe 转换的内部表达式。
    decision = datetime(2025, 2, 6, 11, 0, tzinfo=timezone.utc)
    key = CandidateKey.from_quote(**(QUOTE | {
        "decision_at": decision, "available_at": decision - timedelta(minutes=1),
        "kickoff_at": decision + timedelta(hours=1),
    }))
    assert {name: joined[name][1] for name in vars(key)} == vars(key)
    assert join_quote_values(left, right, values=["quality"], unlined_markets=("1x2",))["quality"].to_list() == [
        None, 0, None, None, 4,
    ]


@pytest.mark.parametrize(("name", "other"), [
    ("fixture_id", MAX_U32 - 1), ("clock", "live_t20"), ("decision_at", "2025-02-06T11:00:00.000001Z"),
    ("market", "asian_total"), ("period", "1H"), ("direction", "away"),
    ("target", "corner_margin"), ("line", -0.5),
])
def test_join_checks_each_contract_dimension(name, other):
    left = pl.DataFrame([QUOTE])
    right = pl.DataFrame([QUOTE | {name: other, "quality": 1}])
    assert join_quote_values(left, right, values=["quality"])["quality"].to_list() == [None]


def test_join_rejects_duplicate_keys_null_identity_and_payload_collision():
    left = pl.DataFrame([QUOTE])
    row = QUOTE | {"quality": 1}
    # 同一时点两种时区表示，归一后仍是重复键，不能扩成多行。
    same_instant = row | {"decision_at": "2025-02-06T19:00:00+08:00"}
    with pytest.raises(ValueError, match="duplicate"):
        join_quote_values(left, pl.DataFrame([row, same_instant]), values=["quality"])
    with pytest.raises(ValueError, match="cannot be Null"):
        join_quote_values(left, pl.DataFrame([row | {"market": None}]), values=["quality"])
    with pytest.raises(ValueError, match="no key/left overlap"):
        join_quote_values(left.with_columns(pl.lit(4).alias("quality")), pl.DataFrame([row]), values=["quality"])


def test_group_aggregation_hand_checked_values_denominators_and_stable_order():
    rows = pl.DataFrame({
        "market": ["z", "a", "z", "m", "z", "m", "z", None],
        "score": [2.0, 9.0, None, None, 0.0, float("nan"), float("nan"), 1.0],
    })
    result = aggregate_numeric(rows, by=["market"], value="score")
    assert result.rows() == [
        ("z", 4, 2, 2.0, 1.0), ("a", 1, 1, 9.0, 9.0),
        ("m", 2, 0, None, None), (None, 1, 1, 1.0, 1.0),
    ]
    assert result.schema == {
        "market": pl.String, "n_rows": pl.UInt32, "n_values": pl.UInt32,
        "sum": pl.Float64, "mean": pl.Float64,
    }


def test_group_aggregation_does_not_mask_invalid_infinity():
    bad = pl.DataFrame({"market": ["z"], "score": [float("inf")]})
    with pytest.raises(ValueError, match="infinite"):
        aggregate_numeric(bad, by=["market"], value="score")
