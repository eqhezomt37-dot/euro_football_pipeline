"""真 T-20 原始末笔清洗，离线复现 Bet365 半场串盘。"""
import json
import sqlite3
from contextlib import closing

import pytest

from core.unified_quotes import T20, read_quotes, tick, utc
from scripts.v4_t20_quote_source import universe


def total(stamp, line):
    return dict(recorded_at=stamp, line=line, over=1.9, under=1.95)


@pytest.mark.parametrize("stamp,line,blocked", [
    ("2024-10-07T14:08:59Z", .25, False),
    ("2024-10-07T14:09:00Z", 0, True),
    ("2024-10-19T16:08:53Z", .25, True),
    ("2024-10-20T12:34:08Z", .5, True),
    ("2024-10-25T20:44:10+08:00", -.5, True),
    ("2024-10-25T20:44:20+08:00", .75, False),
    ("2024-10-27T14:03:28Z", .5, False),
])
def test_feed_boundary(stamp, line, blocked):
    value, reason = tick(json.dumps([total(stamp, line)]), "goal_line_half", utc(stamp))
    assert reason == ("quarantined_half_goal_feed" if blocked else "ok")
    assert (value is None) == blocked


def test_last_record_and_children():
    # 真实大 ID。末笔串盘不能借用旧价，也不能偷看恢复后的新价。
    fid = 3383008073
    stamp = "2024-10-19T16:08:53Z"
    half = [total("2024-10-25T12:44:20Z", 1.25), total(stamp, .25),
            total("2024-10-06T19:12:43Z", 1.25)]
    feeds = {"goalline_half": half, "goalline": [total(stamp, 2.5)],
             "asian_half": [dict(recorded_at=stamp, line=.25, home=2.025, away=1.825)]}
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE fixture_odds_history(fixture_id,market,bookmaker,ticks_json,is_complete,fetched_at)")
        db.executemany("INSERT INTO fixture_odds_history VALUES(?,?,'bet365',?,1,NULL)",
                       [(fid, market, json.dumps(rows)) for market, rows in feeds.items()])
        q, counts, audit = read_quotes(db, {fid: utc("2024-10-19T16:10:00Z")}, mode=T20)
    assert counts["quarantined_half_goal_feed"] == 1
    assert counts["ok"] == 2
    assert (fid, "goal_line_half") not in audit
    parents = {k: (v.recorded_at, v.values) for k, v in q[fid].items()}
    assert {row["market_key"] for row in universe(fid, parents)} == {"goal_line", "asian_handicap_half"}


@pytest.mark.parametrize("key,fields,reason", [
    ("goal_line", dict(line=0, over=1.8, under=2), "invalid_or_closed_last_tick"),
    ("corner_line_half", dict(line=-1, over=1.8, under=2), "invalid_or_closed_last_tick"),
    ("card_line", dict(line=4.1, over=1.8, under=2), "invalid_or_closed_last_tick"),
    ("corner_asian", dict(line=-11, home=1.9, away=1.95), "ok"),
    ("card_asian", dict(line=0, home=1.9, away=1.95), "ok"),
    ("1x2", dict(home=1.01, draw=26, away=251), "ok"),
    ("1x2", dict(home=1, draw=26, away=251), "invalid_or_closed_last_tick"),
    ("goal_line", dict(line=9, over=1.9, under=1.95), "ok"),
    ("goal_line", dict(line=3, over=1.9, under=1.95, score={"home": 0}), "no_eligible_record"),
    ("goal_line", dict(line=3, over=1.9, under=1.95, minute=0), "no_eligible_record"),
])
def test_price_and_live_boundaries(key, fields, reason):
    stamp = "2024-10-19T16:08:53Z"
    assert tick(json.dumps([dict(fields, recorded_at=stamp)]), key, utc(stamp))[1] == reason
