"""已退役 runner 的 P0 性质，改验当前的准入/全键和双 seed 合同。"""
from dataclasses import replace
import numpy as np
import polars as pl
import pytest

from dataprep.features.unified_feature_builder import LEAGUE_ID_TO_CANONICAL, _canonical
from dataprep.polars_ops import join_quote_values, line_quarters
from dataprep.all20_pool import build_all20_pool
from test_v4_polars_ops import QUOTE
from test_v4_all20_pool import row, frame
from test_v4_m3_11_finalist_freeze import assess, fixtures


def test_big5_league_ids_classify_exactly_once():
    actual={name for k,name in LEAGUE_ID_TO_CANONICAL.items() if _canonical(k)[1]=="big5"}
    assert actual=={"英超","西甲","德甲","意甲","法甲"}
    assert sum(_canonical(k)[1]=="big5" for k in LEAGUE_ID_TO_CANONICAL)==5


def test_line_keys_are_exact_quarters_not_float_rounding():
    assert line_quarters(pl.Series([2.25,-.5])).to_list()==[9,-2]
    for x in (2.3,float("nan")):
        with pytest.raises(ValueError):
            line_quarters(pl.Series([x]))


def test_missing_t20_quote_does_not_inherit_closing_auxiliaries():
    lhs=pl.DataFrame([QUOTE,{**QUOTE,"fixture_id":int(QUOTE["fixture_id"])-1}])
    rhs=pl.DataFrame([{**QUOTE,"aux_1x2":.4,"xm":None},
                      {**QUOTE,"fixture_id":int(QUOTE["fixture_id"])-1,"clock":"closing","aux_1x2":.99,"xm":9.9}])
    got=join_quote_values(lhs,rhs,values=["aux_1x2","xm"])
    assert got["aux_1x2"].to_list()==[.4,None] and got["xm"].to_list()==[None,None]


def test_source_never_inferred_or_promoted():
    for value in (None,"","real_quote"):
        with pytest.raises(ValueError):
            build_all20_pool(frame(row("corner_asian_half",price_source=value)))
    ok=build_all20_pool(frame(row("corner_asian_half"),row("away_goal_ft")))
    assert set(ok["price_source"])=={"derived_star"}
    assert set(ok["pool_tag"])=={"Real_Asian","Derived_Star"}


def test_mismatched_second_seed_roster_never_freezes():
    plan,screen,roster,runs=fixtures()
    bad=replace(runs[1],pairs=runs[1].pairs[:-1])
    result=assess((plan,screen,roster,(runs[0],bad)))
    assert result["status"]!="PASS" and result["manifest"] is None
