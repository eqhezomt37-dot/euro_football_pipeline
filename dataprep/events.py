"""V4 事件事实读取的保守缺失字段归一。"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math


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


def _py_mean(values) -> float:
    """小列表均值；空列表沿用 NumPy 返回 NaN 的口径且不产生空切片警告。"""
    return sum(values) / len(values) if values else float("nan")


def _py_nanmean(values) -> float:
    """忽略 NaN 的小列表均值；全 NaN 时返回 NaN 且不触发 NumPy 警告。"""
    valid = [value for value in values if not math.isnan(float(value))]
    return sum(valid) / len(valid) if valid else float("nan")


def _match_11v11(lg, ssn, ht, at, ev11_hist_ssn, team_prev_ssn_style, team_concede_ssn):
    """从已可见的球队历史计算 11v11 近期表现、半场占比与对手强度校正。"""
    match_history = {}
    for cat, idx_m in (("goal", 0), ("corner", 1), ("card", 2)):
        h_ev = list(ev11_hist_ssn.get((lg, ssn, ht), ()))
        a_ev = list(ev11_hist_ssn.get((lg, ssn, at), ()))
        default_v = 1.3 if cat == "goal" else (5.0 if cat == "corner" else 2.0)

        def _ev_stat(seq, team_k, last_n=None):
            sub = seq[-last_n:] if last_n else seq
            if sub:
                return float(_py_nanmean([item[idx_m] for item in sub]))
            return team_prev_ssn_style.get((lg, team_k), {}).get(("g90", "c90", "k90")[idx_m], default_v)

        def _sos_adj(seq):
            if not seq:
                return default_v
            vals_adj = []
            for item in seq:
                raw_v, opp_k = item[idx_m], item[6]
                if raw_v is None or math.isnan(raw_v):
                    continue
                opp_c = team_concede_ssn.get((lg, ssn, opp_k), {}).get(cat, [])
                opp_m = float(_py_mean(opp_c)) if opp_c else default_v
                vals_adj.append(raw_v - opp_m + default_v)
            return float(_py_mean(vals_adj)) if vals_adj else default_v

        h1_idx = 4 if cat == "goal" else 5
        h1_h = float(_py_nanmean([x[h1_idx] for x in h_ev])) if h_ev else 0.45
        h1_a = float(_py_nanmean([x[h1_idx] for x in a_ev])) if a_ev else 0.45
        match_history[cat] = (
            _ev_stat(h_ev, ht), _ev_stat(a_ev, at), _ev_stat(h_ev, ht, 5), _ev_stat(a_ev, at, 5),
            float(_py_nanmean([x[3] for x in h_ev])) if h_ev else 1.0,
            float(_py_nanmean([x[3] for x in a_ev])) if a_ev else 1.0,
            0.45 if math.isnan(h1_h) else h1_h,
            0.45 if math.isnan(h1_a) else h1_a,
            _sos_adj(h_ev), _sos_adj(a_ev), bool(h_ev and a_ev),
        )
    return match_history


def _extract_11v11_metrics(
    events_list: list[dict] | None,
    hg: int | None,
    ag: int | None,
    hc: int | None,
    ac: int | None,
    hec: int | None,
    aec: int | None,
) -> dict[str, float]:
    """基于事件流清洗 11v11 均势每 90 分钟速率及 75 分钟后落后方刷角弹性。"""
    fallback = {
        "has_ev11": 0.0,
        "h_g90": float(hg) if hg is not None else math.nan,
        "a_g90": float(ag) if ag is not None else math.nan,
        "h_c90": float(hc) if hc is not None else math.nan,
        "a_c90": float(ac) if ac is not None else math.nan,
        "h_k90": float(hec) if hec is not None else math.nan,
        "a_k90": float(aec) if aec is not None else math.nan,
        "h_late_cor": math.nan,
        "a_late_cor": math.nan,
    }
    if not events_list:
        return fallback

    # 查找双方首次红牌分钟，界定 11v11 均势时长；按球员身份识别同分钟两黄变红，严禁按 (team, minute) 误合并不同球员的牌。
    first_red_min: int | None = None
    player_yellow_mins: set[tuple[str, str, int]] = set()
    for ev in events_list:
        if not isinstance(ev, dict):
            continue
        m = ev.get("minute")
        t = ev.get("team")
        et = ev.get("type")
        if isinstance(m, (int, float)) and t in ("home", "away"):
            mi = int(m)
            if et == "yellow_card":
                pid = str(ev.get("player_id") or ev.get("player_name") or ev.get("player") or "").strip().lower()
                if pid:
                    player_yellow_mins.add((t, pid, mi))
            if et in ("red_card", "second_yellow", "yellow_red", "yellowred"):
                mi_clamped = max(1, mi)
                first_red_min = mi_clamped if first_red_min is None else min(first_red_min, mi_clamped)

    def _red_card_points(ev: dict, team_side: str, minute_int: int) -> int:
        subtype = str(ev.get("card_subtype") or ev.get("subtype") or "").strip().lower()
        if subtype in ("straight_red", "direct_red"):
            return 2
        if ev.get("type") in ("second_yellow", "yellow_red", "yellowred") or subtype in ("second_yellow", "yellow_red", "yellowred", "second_yellow_red"):
            return 1
        pid = str(ev.get("player_id") or ev.get("player_name") or ev.get("player") or "").strip().lower()
        if pid and (team_side, pid, minute_int) in player_yellow_mins:
            return 1
        return 2

    eq_mins = max(15.0, float(first_red_min)) if first_red_min is not None else 90.0
    scale = 90.0 / eq_mins
    counts = {"home": [0, 0, 0, 0], "away": [0, 0, 0, 0]}  # g, c, k, late_c
    all_counts = {"home": [0, 0, 0], "away": [0, 0, 0]}  # 全场 g, c, k，用于观测完整性核验
    for ev in events_list:
        if not isinstance(ev, dict):
            continue
        t = ev.get("team")
        et = ev.get("type")
        m = ev.get("minute")
        if t not in ("home", "away") or not isinstance(m, (int, float)):
            continue
        mi = int(m)
        if et == "corner" and mi >= 75:
            counts[t][3] += 1
        slot, delta = (
            (0, 1) if et == "goal" else
            (1, 1) if et == "corner" else
            (2, 1) if et == "yellow_card" else
            (2, _red_card_points(ev, t, mi)) if et in ("red_card", "second_yellow", "yellow_red", "yellowred") else
            (None, 0)
        )
        if slot is not None:
            all_counts[t][slot] += delta
            if first_red_min is None or mi <= first_red_min:
                counts[t][slot] += delta

    official_goals = (hg or 0) + (ag or 0)
    official_corners = (hc or 0) + (ac or 0)
    official_cards = (hec or 0) + (aec or 0)
    event_goals = all_counts["home"][0] + all_counts["away"][0]
    event_corners = all_counts["home"][1] + all_counts["away"][1]
    event_cards = all_counts["home"][2] + all_counts["away"][2]
    # 无红牌时事件流若与官方角/牌/球数存在明显缺漏（而非仅在 0 时才判），必须回退官方完整 90 分钟统计。
    incomplete = (
        (first_red_min is None and official_goals > 0 and (event_goals == 0 or official_goals - event_goals >= 2))
        or (first_red_min is None and official_corners >= 4 and (event_corners == 0 or official_corners - event_corners >= max(2, int(round(official_corners * 0.3)))))
        or (first_red_min is None and official_cards >= 3 and (event_cards == 0 or official_cards - event_cards >= 2))
        or (first_red_min is not None and first_red_min >= 45 and official_corners >= 6
            and official_goals >= 2 and event_corners == 0 and event_goals == 0)
    )
    if incomplete:
        return fallback

    return {
        "has_ev11": 1.0,
        "h_g90": counts["home"][0] * scale,
        "a_g90": counts["away"][0] * scale,
        "h_c90": counts["home"][1] * scale,
        "a_c90": counts["away"][1] * scale,
        "h_k90": counts["home"][2] * scale,
        "a_k90": counts["away"][2] * scale,
        "h_late_cor": float(counts["home"][3]),
        "a_late_cor": float(counts["away"][3]),
    }
