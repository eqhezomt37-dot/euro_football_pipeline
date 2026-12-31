"""报价读入→候选两侧→独立赛果核验；不依赖主库、历史底表或训练。"""
from datetime import datetime, timezone
import json

import pytest

from core.settlement import settle_contract_unit
from core.unified_quotes import tick
from scripts.v4_t20_quote_source import universe


AT = datetime(2024, 5, 11, 11, 10, tzinfo=timezone.utc)
FID = 4_000_000_001


def native(key, values):
    found, reason = tick(json.dumps([{"recorded_at": AT.isoformat(), **values}]), key, AT)
    assert reason == "ok"
    return (*found, "Bet365", "observed")


@pytest.mark.parametrize(("home_line", "home_goals", "away_goals", "units"),
                         [(-0.25, 0, 0, (-0.5, 0.5)), (0.75, 0, 1, (-0.5, 0.5)),
                          (-0.75, 2, 1, (0.5, -0.5)), (0.0, 1, 1, (0.0, 0.0))])
def test_raw_tick_to_side_line_and_quarter_settlement(home_line, home_goals, away_goals, units):
    q = {"asian_handicap": native("asian_handicap", {"line": home_line, "home": 2.05, "away": 1.8})}
    sides = {r["side_tag"]: r for r in universe(FID, q, decision_at=AT)}
    assert sides["away"]["line"] == -sides["home"]["line"] == -home_line
    assert [sides[s]["hk_odds"] for s in ("home", "away")] == pytest.approx([1.05, .8])
    assert all(r["match_id"] == FID and r["quote_age_min"] == 0 for r in sides.values())
    for side, unit in zip(("home", "away"), units):
        actual = {"主队全场进球": home_goals, "客队全场进球": away_goals}
        forecast = {"mcat": "goal", "kind": "hcap", "market_key": "asian_handicap", "side_tag": side}
        assert settle_contract_unit(actual, {"exec_line": sides[side]["line"]}, forecast)[0] == unit


def test_untimed_titan_only_contaminates_actual_quote_descendants():
    # 全场/半场让角与四个单队角球用到该父盘；两个独立角球大小盘不应继承它的时间或水位。
    total = {"line": 10, "over": 1.9, "under": 1.9}
    q = {"corner_asian": (None, {"line": -0.75, "home": 1.85, "away": 1.99},
                          "Titan_Crown", "titan_close_backfill"),
         "corner_line": native("corner_line", total),
         "corner_line_half": native("corner_line_half", {**total, "line": 4.5})}
    rows = universe(FID, q, decision_at=AT)
    descendants = {"corner_asian", "corner_asian_half", "home_corner_ft", "away_corner_ft",
                   "home_corner_h1", "away_corner_h1"}
    assert {r["market_key"] for r in rows} == descendants | {"corner_line", "corner_line_half"}
    for r in rows:
        affected = r["market_key"] in descendants
        assert r["has_titan_close_parent"] is affected and r["has_crown_parent"] is affected
        assert (r["quote_time"] is None) is affected
        assert ("corner_asian" in json.loads(r["provider_parents"])) is affected


def test_same_minute_is_not_proof_of_double_counted_yellow():
    # 富勒姆–曼城：原始两张黄牌是不同球员；补时第二黄已经不在黄牌汇总中。
    events = [{"team": "home", "type": "yellow_card", "minute": 78, "count": 1},
              {"team": "home", "type": "yellow_card", "minute": 90, "count": 2},
              {"team": "home", "type": "red_card", "minute": 90}]
    result = {"主队黄牌": 2, "主队红牌": 1, "客队黄牌": 0, "客队红牌": 0,
              "罚牌事件JSON": events}
    for side, expected in [("over", 1.0), ("under", -1.0)]:
        fc = {"market_key": "card_line", "mcat": "card", "kind": "total", "side_tag": side}
        unit, metric, *_ = settle_contract_unit(result, {"exec_line": 3.0}, fc)
        assert (unit, metric) == (expected, 4.0)
