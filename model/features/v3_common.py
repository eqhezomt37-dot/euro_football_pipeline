"""V3 离线构表与在线推理共用的纯特征计算。"""
from __future__ import annotations

from bisect import bisect_left, bisect_right

import numpy as np

from model.features.v2_loaders import _form_profile, _py_mean, _py_nanmean


LIVE_XI_FEATURES = (
    "live_xi_overlap_dir", "live_unexpected_out_dir", "live_unexpected_in_dir",
    "live_gk_chg_dir", "live_form_chg_dir", "live_form_att_dir", "live_form_def_dir",
    "live_xi_foul_dir", "live_xi_cards_dir", "live_xi_mins_share_dir", "has_live_xi_mask",
)

# Metadata, not model inputs. A measured zero is supported.
XI_DISCIPLINE_MASKS = {"live_xi_foul_dir": "has_live_xi_foul_mask",
                       "live_xi_cards_dir": "has_live_xi_cards_mask"}


def project_team_total_features(market_key: str, dir_sign: float, values: dict) -> dict[str, float]:
    """单队盘只投影目标队，避免把对手侧数据混入特征。"""
    is_home = str(market_key).startswith("home_")
    side = "h" if is_home else "a"
    out = {"h_sign": dir_sign if is_home else 0.0, "a_sign": 0.0 if is_home else dir_sign}
    for feature, source in (
        ("xg_edge_all", "xg"), ("xg_edge_r5", "xg_r5"), ("ppda_edge", "ppda"),
        ("field_tilt_edge", "field_tilt"), ("box_touches_edge", "box"),
    ):
        value = values.get(f"{source}_{side}", np.nan)
        out[feature] = dir_sign * value if not np.isnan(value) else np.nan
    xg = values.get(f"xg_{side}", np.nan)
    goals = values.get("expected_goals")
    expected = goals[0 if is_home else 1] if goals is not None else values.get(f"ev_{side}", np.nan)
    out["luck_overperf"] = dir_sign * (xg - expected) if not (np.isnan(xg) or np.isnan(expected)) else np.nan
    return out


def build_market_side_features(kind: str, market_key: str, dir_sign: float, values: dict) -> dict[str, float]:
    """统一市场方向符号与单队盘口的基本面投影。"""
    if kind == "team_total":
        return project_team_total_features(market_key, dir_sign, values)
    h_sign, a_sign = ((1.0, -1.0) if dir_sign > 0 else (-1.0, 1.0)) if kind == "hcap" else (dir_sign, dir_sign)
    result = {"h_sign": h_sign, "a_sign": a_sign}
    for feature, h_key, a_key in (
        ("xg_edge_all", "xg_h", "xg_a"), ("xg_edge_r5", "xg_r5_h", "xg_r5_a"),
        ("ppda_edge", "ppda_h", "ppda_a"), ("field_tilt_edge", "field_tilt_h", "field_tilt_a"),
        ("box_touches_edge", "box_h", "box_a"),
    ):
        h, a = values.get(h_key, np.nan), values.get(a_key, np.nan)
        result[feature] = h_sign * h + a_sign * a if not (np.isnan(h) or np.isnan(a)) else np.nan
    xh, xa = values.get("xg_h", np.nan), values.get("xg_a", np.nan)
    goals = values.get("expected_goals")
    eh, ea = goals[:2] if goals is not None else (values.get("ev_h", np.nan), values.get("ev_a", np.nan))
    result["luck_overperf"] = (xh - eh) * h_sign + (xa - ea) * a_sign if not any(np.isnan(v) for v in (xh, xa, eh, ea)) else np.nan
    return result


def compute_live_xi_sides(
    xi_match: dict | None,
    team_recent_xi: dict | None = None,
    team_last_gk: dict | None = None,
    team_last_form: dict | None = None,
    player_hist_stats: dict | None = None,
    unavailable_player_ids: set | None = None,
    league: str = "",
    home_team: str = "",
    away_team: str = "",
    *, native_missing: bool = False,
) -> dict[str, object]:
    """保留主/客队各自的 10 个临盘首发指标及有效掩码，供各市场按真实语义投影。"""
    names = LIVE_XI_FEATURES[:-1]
    zero_side = dict.fromkeys(names, 0.0)
    has_xi = float(bool(xi_match and all(side in xi_match for side in ("home", "away"))))
    if not has_xi:
        return {"home": dict(zero_side), "away": dict(zero_side), "diff": dict(zero_side),
                "has_live_xi_mask": 0.0 if native_missing else float(bool(xi_match)),
                **({"native_missing": True} if native_missing else {})}
    recent, last_gk, last_form = team_recent_xi or {}, team_last_gk or {}, team_last_form or {}
    stats, unavailable = player_hist_stats or {}, unavailable_player_ids or set()
    side_values = {}
    for side, team in (("home", home_team), ("away", away_team)):
        record = xi_match[side]
        starters = set(record["starters"])
        previous = recent.get((league, team), ())
        if previous:
            prev = previous[-1]
            overlap = len(starters & prev) / max(1, len(starters))
            # V4 native: count physical exits, independent of injury archive coverage.
            unexpected_out = len(prev - starters) if native_missing else len(prev - starters - unavailable)
            unexpected_in = len(starters - prev)
            minutes = sum(sum(pid in xi for xi in previous) / len(previous) for pid in starters) / max(1, len(starters))
        else:
            overlap, unexpected_out, unexpected_in, minutes = 0.75, 0.0, 0.0, 0.75
        goalkeeper_change = float(bool(last_gk.get((league, team)) and record.get("gk") != last_gk[(league, team)]))
        formation = record.get("formation") or ""
        prev_formation = last_form.get((league, team), "")
        formation_change = float(bool(formation and prev_formation and formation != prev_formation))
        defense, attack = _form_profile(formation)
        def discipline_mean(index, legacy_default):
            per_player = []
            for pid in starters:
                rows = [r[index] for r in stats.get(pid, ()) if r[index] is not None
                        and (not native_missing or (np.isfinite(r[index]) and r[index] >= 0))]
                if rows:
                    per_player.append(_py_mean(rows))
            return float(_py_mean(per_player)) if per_player else (np.nan if native_missing else legacy_default)
        side_values[side] = (overlap, unexpected_out, unexpected_in, goalkeeper_change, formation_change,
                             attack, defense, discipline_mean(0, 0.9), discipline_mean(1, 0.18), minutes)
    home_map = {name: float(side_values["home"][i]) for i, name in enumerate(names)}
    away_map = {name: float(side_values["away"][i]) for i, name in enumerate(names)}
    diff_map = {name: home_map[name] - away_map[name] for name in names}
    return {"home": home_map, "away": away_map, "diff": diff_map, "has_live_xi_mask": 1.0,
            **({"native_missing": True} if native_missing else {})}


def project_live_xi_features(
    live_sides: dict,
    kind: str,
    market_key: str,
    dir_sign: float,
    sgn: float,
) -> dict[str, float]:
    """按市场物理语义投影 10 个临盘首发特征（离线建表与在线推理唯一共用入口）：
    - hcap（让盘）：dir_sign * (home - away)
    - team_total（单队盘）：sgn * own_team（主队单队盘取主队、客队单队盘取客队，彻底消除主客混用）
    - total（总大小盘）：sgn * 0.5 * (home + away)（主客对称合量，大=+1/小=-1 反对称）
    """
    names = LIVE_XI_FEATURES[:-1]
    out: dict[str, float] = {"has_live_xi_mask": float(live_sides.get("has_live_xi_mask", 0.0))}
    home_map = live_sides.get("home") or {}
    away_map = live_sides.get("away") or {}
    if kind == "hcap":
        for name in names:
            out[name] = float(dir_sign) * (float(home_map.get(name, 0.0)) - float(away_map.get(name, 0.0)))
    elif kind == "team_total":
        own_map = home_map if str(market_key).startswith("home_") else away_map
        for name in names:
            out[name] = float(sgn) * float(own_map.get(name, 0.0))
    else:
        for name in names:
            out[name] = float(sgn) * 0.5 * (float(home_map.get(name, 0.0)) + float(away_map.get(name, 0.0)))
    if live_sides.get("native_missing"):
        # Projection consumed exactly the required side(s): own side, or both.
        for feature, mask in XI_DISCIPLINE_MASKS.items():
            out[mask] = float(bool(out["has_live_xi_mask"]) and np.isfinite(out[feature]))
    return out


def compute_live_xi_features(
    xi_match: dict | None,
    team_recent_xi: dict | None = None,
    team_last_gk: dict | None = None,
    team_last_form: dict | None = None,
    player_hist_stats: dict | None = None,
    unavailable_player_ids: set | None = None,
    league: str = "",
    home_team: str = "",
    away_team: str = "",
) -> dict[str, float]:
    """兼容旧入口：返回主减客 10 项差值及有效首发掩码。"""
    sides = compute_live_xi_sides(
        xi_match, team_recent_xi, team_last_gk, team_last_form,
        player_hist_stats, unavailable_player_ids, league, home_team, away_team,
    )
    out = dict(sides["diff"])
    out["has_live_xi_mask"] = float(sides["has_live_xi_mask"])
    return out


def compute_schedule_load(schedule, schedule_dates, k_dt, decision_as_of_dt=None):
    """统一离线与在线的赛程负荷计算。"""
    hist = [d for d in schedule_dates[:bisect_left(schedule_dates, k_dt)] if decision_as_of_dt is None or d <= decision_as_of_dt]
    future = [d for d, tag in schedule[bisect_right(schedule_dates, k_dt):] if tag == "cup" and 0 < (d-k_dt).total_seconds()/86400 <= 4.5]
    rest = min(14.0, (k_dt-hist[-1]).total_seconds()/86400) if hist else 7.0
    return rest, float(sum((k_dt-d).total_seconds()/86400 <= 7.5 for d in hist)), float(sum((k_dt-d).total_seconds()/86400 <= 14.5 for d in hist)), float(bool(future))


def rollover_previous_season(league, season, previous_season, style, units, *, ev11_hist_ssn=None, mkt_hist_ssn=None):
    """首次进入新赛季时归档上季已成熟的风格与盘口先验；调用可重复。"""
    if not previous_season or season <= previous_season:
        return style, units
    archived_style = dict(style)
    archived_units = dict(units)
    for (lg, ssn, team), rows in (ev11_hist_ssn or {}).items():
        if lg == league and ssn == previous_season and len(rows) >= 5:
            archived_style[(league, team)] = {
                "g90": float(_py_nanmean([row[0] for row in rows])),
                "c90": float(_py_nanmean([row[1] for row in rows])),
                "k90": float(_py_nanmean([row[2] for row in rows])),
                "late_c": float(_py_nanmean([row[3] for row in rows])),
            }
    if mkt_hist_ssn:
        from core.settlement import SCORE_UNIT
        for (lg, ssn, team, market), rows in mkt_hist_ssn.items():
            if lg == league and ssn == previous_season and len(rows) >= 5:
                archived_units[(league, team, market)] = float(_py_mean([SCORE_UNIT.get(row[0], 0.0) for row in rows]))
    return archived_style, archived_units
