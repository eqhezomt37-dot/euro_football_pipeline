"""V4 事件事实读取的保守缺失字段归一。"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json


def load_fixture_events(
    events_json: str, *, home_reds: int | None, away_reds: int | None,
) -> list[object]:
    """解析 fixture_events 并在可信队伍总数吻合时补齐红牌顺序。"""
    events = json.loads(events_json)
    if not isinstance(events, list):
        raise ValueError("fixture events payload must be a JSON list")
    return normalize_red_card_counts(events, home_reds=home_reds, away_reds=away_reds)


def normalize_red_card_counts(
    events: Sequence[object], *, home_reds: int | None, away_reds: int | None,
) -> list[object]:
    """仅在逐队事件数与权威红牌总数一致时，为缺 count 的红牌事件补序号。"""
    normalized = [dict(event) if isinstance(event, Mapping) else event for event in events]
    indexes = {"home": [], "away": []}
    for index, event in enumerate(normalized):
        if isinstance(event, Mapping) and event.get("type") == "red_card" and event.get("team") in indexes:
            indexes[event["team"]].append(index)

    for side, expected in (("home", home_reds), ("away", away_reds)):
        if (isinstance(expected, bool) or not isinstance(expected, int) or expected < 0
                or len(indexes[side]) != expected):
            continue
        for ordinal, index in enumerate(indexes[side], 1):
            event = normalized[index]
            if "count" not in event:
                normalized[index] = {**event, "count": ordinal}
    return normalized
