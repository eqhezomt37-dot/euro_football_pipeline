from decimal import Decimal

import polars as pl
import pytest

from matchdata.all20_pool import ALL_20_MARKETS, build_all20_pool, water_ledgers
from matchdata.odds_expand import expand_5dollar_ticks


ID = 2**31 + 75
NATIVE = {"asian_handicap", "asian_handicap_half", "goal_line", "goal_line_half",
          "corner_line", "corner_line_half", "corner_asian", "card_line", "card_asian"}
STARS = {"corner_asian_half"} | {
    f"{s}_{k}_{t}" for s in ("home", "away") for k, t in
    (("goal", "ft"), ("goal", "h1"), ("corner", "ft"), ("corner", "h1"), ("card", "ft"))}
UTC = "2024-10-01T11:00:00Z"


def row(m="goal_line", **changes):
    derived = m in STARS
    value = dict(fixture_id=ID, market=m, period="half" if m.endswith(("_half", "_h1")) else "full",
                 clock="early", decision_at=UTC, available_at=UTC, kickoff_at="2024-10-01T14:00:00Z",
                 bookmaker=None if derived else "test-book", source="poisson" if derived else "feed",
                 source_quote_id="q/" + m, price_source="derived_star" if derived else "real_quote",
                 pool_tag=("Real_Asian" if m in NATIVE | {"corner_asian_half"} else
                           ("BTTS_Pool" if m == "btts" else "Derived_Star")),
                 line_quarters=None if m == "btts" else 9)
    sides = (("yes", "no") if m == "btts" else
             ("home", "away") if "asian" in m else ("over", "under"))
    value.update({s + "_decimal": p for s, p in zip(sides, [Decimal("1.92"), Decimal("1.81")])})
    value.update(changes)
    return value


def frame(*rows):
    return pl.from_dicts(rows, infer_schema_length=None).with_columns(pl.col("fixture_id").cast(pl.UInt32))


def test_all20_space_and_large_id_and_two_sided_conservation():
    assert ALL_20_MARKETS == NATIVE | STARS and len(ALL_20_MARKETS) == 20
    quotes = frame(*(row(m) for m in sorted(ALL_20_MARKETS)))
    opportunities = build_all20_pool(quotes)
    assert opportunities.height == 40
    assert opportunities.filter(pl.col("market") == "corner_asian_half").select("pool_tag", "price_origin").unique().row(0) == ("Real_Asian", "model_derived")
    assert opportunities["market"].value_counts()["count"].to_list() == [2] * 20
    assert opportunities["fixture_id"].dtype == pl.Int64 and opportunities["fixture_id"].unique().to_list() == [ID]
    assert opportunities.filter(pl.col("price_source") == "real_quote").height == 18
    assert opportunities.filter(pl.col("price_source") == "derived_star").height == 22
    assert build_all20_pool(quotes.reverse()).equals(opportunities)
    assert build_all20_pool(quotes.head(0)).height == 0


def test_combined_hk_is_exact_partition_not_all_executable():
    p = build_all20_pool(frame(row(), row("corner_asian_half"), row("away_card_ft")))
    states = {"goal_line": {"over": "HW", "under": "FL"},
              "corner_asian_half": {"home": "P", "away": "HL"}, "away_card_ft": {"over": "FW", "under": "P"}}
    p = p.with_columns(pl.Series("settlement", [states[m][s] for m, s in p.select("market", "direction").rows()]))
    receipts = water_ledgers(p)
    assert receipts == {"real_quote": {"rows": 2, "hk_units": Decimal("-0.54")},
                        "derived_star": {"rows": 4, "hk_units": Decimal("0.42")},
                        "total": {"rows": 6, "hk_units": Decimal("-0.12")}}
    tiny = p[:1].with_columns(pl.lit(Decimal("0.000000000000000001")).alias("hk"), pl.lit("HW").alias("settlement"))
    assert water_ledgers(tiny)["total"]["hk_units"] == Decimal("0.0000000000000000005")
    with pytest.raises(ValueError):
        water_ledgers(pl.concat([p, p]))
    with pytest.raises(ValueError):
        water_ledgers(p.with_columns(pl.lit(None).alias("settlement")))


def test_null_missing_price_source_or_washed_alias_and_duplicate_rejected():
    for m, changes in (("goal_line", {"price_source": None}), ("goal_line", {"price_source": "unknown"}),
                       ("away_goal_ft", {"price_source": "real_quote"}),
                       ("corner_asian_half", {"price_origin": "observed"}),
                       ("corner_asian_half", {"pool_tag": "Derived_Star"}),
                       ("goal_line", {"kind": "双方进球"}), ("goal_line", {"under_decimal": None}),
                       ("goal_line", {"over_decimal": Decimal("1")}),
                       ("goal_line", {"period": "half"}), ("goal_line", {"line_quarters": 2.5}),
                       ("goal_line", {"source_quote_id": ""}), ("goal_line", {"match_id": ID-1})):
        with pytest.raises(ValueError):
            build_all20_pool(frame(row(m, **changes)))
    for changes in ({"source_quote_id": "revision2"}, {"source": "another-book"}, {"price_source": "derived_star"}):
        with pytest.raises(ValueError):
            build_all20_pool(frame(row(), row(**changes)))


def test_no_btts_without_explicit_historical_mode_or_cross_mode_ledger():
    btts = frame(row("btts"))
    with pytest.raises(ValueError):
        build_all20_pool(btts)
    hist = build_all20_pool(btts, mode="historical_parity").with_columns(pl.lit("FW").alias("settlement"))
    assert build_all20_pool(frame(row("btts", line_quarters=2)), mode="historical_parity")["line_quarters"].null_count() == 2
    with pytest.raises(ValueError, match="重复机会键"):
        build_all20_pool(frame(row("btts", line_quarters=2), row("btts")), mode="historical_parity")
    assert hist["direction"].to_list() == ["no", "yes"]
    assert water_ledgers(hist, mode="historical_parity")["real_quote"]["hk_units"] == Decimal("1.73")
    with pytest.raises(ValueError):
        water_ledgers(hist)
    for invalid in ("", "legacy"):
        with pytest.raises(ValueError):
            build_all20_pool(btts, mode=invalid)


def test_real_expander_requires_separate_availability_and_respects_source_flags():
    quote = expand_5dollar_ticks([dict(recorded_at=UTC, over=1.87, under=1.8, line=2.25, quote_id="r")],
                                  market="goalline", fixture_id=ID)
    quote = quote.with_columns(pl.lit("early").alias("clock"), pl.lit(UTC).alias("decision_at"),
                               pl.lit("2024-10-01T14:00:00Z").alias("kickoff_at"))
    with pytest.raises(ValueError, match="available_at"):
        build_all20_pool(quote)
    ok = quote.with_columns(pl.lit(UTC).alias("available_at"))
    assert build_all20_pool(ok)["price_source"].to_list() == ["real_quote"] * 2
    for col, val in (("available_at", "2024-10-01T11:00:01Z"), ("available_at", "2024-10-01T10:59:59Z"),
                     ("kickoff_at", UTC), ("structural_valid", False)):
        with pytest.raises(ValueError):
            build_all20_pool(ok.with_columns(pl.lit(val).alias(col)))
