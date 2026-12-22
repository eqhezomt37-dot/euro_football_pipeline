"""V4 红牌事件 count 只从完整且对得上的明细重算。"""
from matchdata.events import load_fixture_events, normalize_red_card_counts


def test_red_card_count_is_reconstructed_from_matching_authoritative_team_total():
    events = [
        {"type": "yellow_card", "team": "home", "count": 1},
        {"type": "red_card", "team": "home", "minute": 77},
        {"type": "red_card", "team": "away", "minute": 85},
    ]
    result = normalize_red_card_counts(events, home_reds=1, away_reds=1)
    assert result[1]["count"] == result[2]["count"] == 1
    assert "count" not in events[1] and "count" not in events[2]


def test_red_card_count_stays_missing_when_event_and_summary_disagree():
    events = [
        {"type": "red_card", "team": "home", "minute": 50},
        {"type": "red_card", "team": "home", "minute": 50},
    ]
    result = normalize_red_card_counts(events, home_reds=1, away_reds=0)
    assert all("count" not in event for event in result)


def test_red_card_count_is_not_fabricated_from_missing_summary_or_empty_events():
    events = [{"type": "red_card", "team": "home", "minute": 50}]
    assert "count" not in normalize_red_card_counts(events, home_reds=None, away_reds=0)[0]
    assert normalize_red_card_counts([], home_reds=1, away_reds=0) == []


def test_existing_red_card_count_is_preserved():
    event = {"type": "red_card", "team": "home", "minute": 50, "count": 8}
    assert normalize_red_card_counts([event], home_reds=1, away_reds=0)[0]["count"] == 8


def test_fixture_event_reader_parses_json_and_applies_conservative_fallback():
    events_json = '[{"type":"red_card","team":"home","minute":72}]'
    assert load_fixture_events(events_json, home_reds=1, away_reds=0)[0]["count"] == 1
