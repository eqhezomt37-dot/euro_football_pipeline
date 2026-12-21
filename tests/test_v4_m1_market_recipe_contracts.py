"""纯合成报价/配方，不读取生产数据和模型包。"""
from copy import deepcopy

import numpy as np
import polars as pl
import pytest

from model.heads.goal_margin import WW_55_COLS
from v4.infrastructure.contracts import validate_product_recipes
from v4.data.odds_expand import ALL_20_MARKETS, expand_5dollar_ticks, validate_candidate_quotes

NATIVE = {"asian_handicap", "goal_line", "asian_handicap_half", "goal_line_half",
          "corner_asian", "corner_line", "corner_line_half", "card_asian", "card_line"}
DERIVED = {"corner_asian_half", "home_goal_ft", "away_goal_ft", "home_goal_h1", "away_goal_h1",
           "home_corner_ft", "away_corner_ft", "home_corner_h1", "away_corner_h1",
           "home_card_ft", "away_card_ft"}


def quotes(markets, sources):
    return pl.DataFrame({"match_id": [4_294_967_290] * len(markets),
                         "market_key": markets, "price_source": sources},
                        schema_overrides={"match_id": pl.Int64, "price_source": pl.String})


def test_all20_exact_membership_and_source_retention():
    assert ALL_20_MARKETS == NATIVE | DERIVED
    keys = sorted(ALL_20_MARKETS)
    frame = quotes(keys, ["observed" if k in NATIVE else "model_derived" for k in keys])
    before = frame.clone()
    validate_candidate_quotes(frame)
    assert frame.equals(before)
    assert frame.schema["match_id"] == pl.Int64


def test_raw_btts_is_archivable_but_requires_replay_exemption():
    tick = {"yes": 2.0, "no": 1.9, "recorded_at": "2025-01-01T01:02:03Z"}
    frame = expand_5dollar_ticks([tick], fixture_id=4_294_967_290, market="btts")
    assert frame["price_source"].item() == "observed"
    with pytest.raises(ValueError, match="market"):
        validate_candidate_quotes(frame)
    validate_candidate_quotes(frame, mode="historical_parity")
    with pytest.raises(ValueError, match="模式"):
        validate_candidate_quotes(frame, mode="unchecked")


@pytest.mark.parametrize("key,source", [
    ("1x2", "observed"), ("new_market", "observed"), ("BTTS", "observed"),
    ("home_goal_ft", ""), ("away_card_ft", None), ("home_corner_h1", "observed"),
    ("corner_asian_half", "observed"), ("goal_line", "unknown")
])
def test_unregistered_markets_and_unproven_or_relabelled_prices_fail(key, source):
    with pytest.raises(ValueError):
        validate_candidate_quotes(quotes([key], [source]))


def test_projection_or_contradictory_legacy_markers_fail():
    f = quotes(["home_corner_ft"], ["model_derived"])
    for broken in (f.drop("price_source"), f.with_columns(pl.lit("observed").alias("price_origin")),
                   f.with_columns(pl.lit("Real_Asian").alias("pool_tag")),
                   f.with_columns(pl.lit("双方进球").alias("market")),
                   f.with_columns(pl.col("match_id").cast(pl.UInt32))):
        with pytest.raises(ValueError):
            validate_candidate_quotes(broken)
    # 半场让角虽挂 Real_Asian，来源仍必须为派生价。
    validate_candidate_quotes(quotes(["corner_asian_half"], ["model_derived"]).with_columns(
        pl.lit("Real_Asian").alias("pool_tag")))


def test_raw_tick_cannot_launder_derived_price():
    tick = {"over": 1.9, "under": 1.9, "line": 2.5, "recorded_at": "2025-01-01T01:02:03Z",
            "price_source": "model_derived"}
    f = expand_5dollar_ticks([tick], fixture_id=4_294_967_290, market="goalline")
    assert not f["structural_valid"].item() and f["price_source"].item() is None
    assert "price_source_mismatch" in f.row(0, named=True)["validation_flags"]
    with pytest.raises(ValueError):
        validate_candidate_quotes(f)


def recipes():
    data = {}
    for product, clock, predictor, cols, target, n in (
        ("big5_early", "early_1900", "big5_early", ["early_a"], "y_unb", 2),
        ("big5_live", "live_t20", "big5_live", ["live_a", "live_b"], "y_unb", 2),
        ("ww_win_dd", "early_1900", "ww_ensemble_55f", WW_55_COLS, "goal_margin", 7),
        ("jc_big5_2x1", "early_1900", "jc_linear_55f", WW_55_COLS, "goal_margin", 7),
        ("zc_leadgen", "sale_end_minus_180m", "zc_linear_5f", list("abcde"), "1x2", 3),
    ):
        data[product] = dict(clock=clock, predictor=predictor, feature_cols=list(cols),
                             target=target, n_classes=n, model_id=f"frozen:{product}",
                             key_dtypes={"fixture_id": pl.Int64, "match_id": np.int64})
    return data


def test_native_five_line_structures():
    data = recipes()
    data["big5_early"]["key_dtypes"] = {"match_id": "int64"}
    validate_product_recipes(data)


@pytest.mark.parametrize("product,change", [
    ("ww_win_dd", {"feature_cols": WW_55_COLS[:16]}),
    ("jc_big5_2x1", {"feature_cols": list(reversed(WW_55_COLS))}),
    ("jc_big5_2x1", {"predictor": "ww_ensemble_55f"}),
    ("ww_win_dd", {"n_classes": 3}),
    ("jc_big5_2x1", {"target": "binary_win"}),
    ("jc_big5_2x1", {"model_id": "frozen:ww_win_dd"}),
    ("zc_leadgen", {"feature_cols": WW_55_COLS}),
    ("big5_live", {"model_id": "frozen:big5_early"}),
    ("big5_early", {"clock": "live_t20"}),
    ("big5_live", {"key_dtypes": {"fixture_id": "uint32"}}),
    ("big5_early", {"key_dtypes": {"match_id": int}}),
])
def test_incompatible_five_line_structures_fail(product, change):
    data = deepcopy(recipes())
    data[product].update(change)
    with pytest.raises(ValueError):
        validate_product_recipes(data)


def test_missing_product_rejected():
    data = recipes()
    del data["zc_leadgen"]
    with pytest.raises(ValueError):
        validate_product_recipes(data)
