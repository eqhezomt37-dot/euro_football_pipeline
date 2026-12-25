"""90 分钟事实结算与实水记账：先按盘口算五态，再按已结 unit 和港水算盈亏。"""
import json
import math
from decimal import Decimal, getcontext
from functools import lru_cache
from typing import Mapping

import numpy as np

from prediction.sample_recipe import SCORE_UNIT

LABELS = {unit: label for label, unit in SCORE_UNIT.items()}


def settlement_pnl(unit, hk) -> np.ndarray:
    """实水账本：输退沿用 unit；只有全赢或半赢乘下注时的港水。"""
    return np.where(unit > 0.0, unit * hk, unit)


def d(value):
    return Decimal(str(value))


def settle(value, line, side='over'):
    """Settlement from the perspective of betting value > line (over) or < line (under).

    Every stake is split in half if the line is N.25 or N.75.
    Returns one of: 全赢/半赢/走盘/半输/全输.
    """
    if value is None or line is None:
        return None
    # 小数的四分之一格点可精确转整数；大数与非格点仍由 Decimal 定义比较和异常语义。
    if (type(value) in (int, float) and type(line) in (int, float)
            and abs(value) <= 2**44 and abs(line) <= 2**44):
        line_q, value_q = float(line) * 4, float(value) * 4
        if line_q.is_integer() and value_q.is_integer():
            context = getcontext()
            if context.prec >= 16 and context.Emax >= 16 and context.Emin <= -2:
                if side not in ('over', 'under'):
                    raise ValueError('side must be over or under')
                threshold = int(line_q)
                delta = int(value_q) - threshold
                if side == 'under':
                    delta = -delta
                # 两条分腿仅可能在距离四分之一档 1 格时一腿走盘。
                return LABELS[0.5 * delta if threshold % 2 and abs(delta) == 1 else (delta > 0) - (delta < 0)]
    value, line = d(value), d(line)
    if line * 4 != (line * 4).to_integral_value():
        raise ValueError('亚洲盘口线必须为 0.25 的倍数')
    if side not in ('over', 'under'):
        raise ValueError('side must be over or under')
    fractional = abs(line) % 1
    if fractional in (Decimal('0.25'), Decimal('0.75')):
        lines = [line - Decimal('0.25'), line + Decimal('0.25')]
    else:
        lines = [line]
    points = []
    for threshold in lines:
        delta = value - threshold if side == 'over' else threshold - value
        points.append(1 if delta > 0 else -1 if delta < 0 else 0)
    score = sum(points) / len(points)
    return LABELS[score]


def settle_theoretical(value, line, side='over'):
    """Hypothetical team threshold; never represents an offered bookmaker market.

    Use normal Asian splitting if the derived threshold is a quarter-step line;
    1/8-step or other non-quoted thresholds receive a direct threshold comparison.
    """
    if value is None or line is None:
        return None
    val, ln = d(value), d(line)
    if ln * 4 == (ln * 4).to_integral_value():
        return settle(val,ln,side)
    delta = val-ln if side == 'over' else ln-val
    return '全赢' if delta > 0 else '全输' if delta < 0 else '走盘'


@lru_cache(maxsize=4096)
def _pivot_states(kind, side, line, star):
    """三段整数支持域：球队让盘 line 已按本侧定向，不能再把客让盘取反。"""
    hcap = kind in ("hcap", "handicap")
    if (not np.isfinite(line) or abs(line) > 10000 or
            (hcap and side not in ("home", "away")) or
            (not hcap and (kind not in ("team_total", "total") or side not in ("over", "under") or line < 0))):
        raise ValueError(f"invalid kind/side/line {kind}/{side}/{line}")
    t = -line if hcap else line
    k = int(np.floor(t + .5))
    fn = settle_theoretical if star else settle
    return k, tuple(int(2 * SCORE_UNIT[fn(k+j, t, "under" if side == "under" else "over")] + 2)
                    for j in (-1, 0, 1))


def five_state_geometry(rows):
    """返回整数枢轴、三段结算态索引与每行合法五态 bitmask。"""
    if rows.empty:
        return np.empty(0, dtype=np.int64), np.empty((0, 3), dtype=np.int64), np.empty(0, dtype=np.int64)
    cols = ["kind", "side", "line", "is_star"]
    keys = rows[cols].copy(deep=False)
    # 不把缺值或字符串 "False" 当成派生盘，从而绕过真盘的 1/4 网格检查。
    if not keys.is_star.isin([False, True]).all():
        raise ValueError("invalid is_star: expected boolean or 0/1")
    keys["is_star"] = keys.is_star.astype(bool)
    # 数值列走批量转换，其余保留原先逐值 float 的转换/报错语义。
    line = keys.line
    keys["line"] = line.astype(np.float64) if line.dtype.kind in "iuf" else line.map(float)
    # sort=False 按首现顺序编码；不丢 NA 组，每个异常键都必须经过原有校验。
    groups = keys.groupby(cols, sort=False, observed=True, dropna=False).ngroup()
    distinct = keys.loc[~groups.duplicated()]
    vals = [_pivot_states(k, s, l, z) for k, s, l, z in distinct.itertuples(index=False, name=None)]
    k = np.array([x[0] for x in vals], dtype=np.int64)
    states = np.array([x[1] for x in vals], dtype=np.int64)
    bits = 1 << states
    # 总数下界为 0；k==0 时没有左尾。按原始位置回填，不依赖 DataFrame 的索引标签。
    bits[(~distinct.kind.isin(["hcap", "handicap"]).to_numpy()) & (k == 0), 0] = 0
    ix = groups.to_numpy(dtype=np.int64)
    return k[ix], states[ix], np.bitwise_or.reduce(bits, axis=1)[ix]


def settle_corner_handicap(home, away, home_handicap, side='home'):
    """H<0 means home gives corners. Home wins if home-away+H>0."""
    if None in (home, away, home_handicap):
        return None
    difference = d(home) - d(away)
    h = d(home_handicap)
    if side not in ('home', 'away'):
        raise ValueError('side must be home or away')
    return settle(difference, -h) if side == 'home' else settle(-difference, h)


def effective_cards(yellow, red, events=None, team=None):
    """按 Bet365 Asian Cards 口径精确结算牌数：yellow + 2*red - 两黄变红次数 k。"""
    if yellow is None or red is None:
        return None
    if isinstance(events, str):
        text = events.strip()
        if text:
            try:
                events = json.loads(text)
            except ValueError:
                events = []
        else:
            events = []
    k = 0
    if isinstance(events, list):
        # 同球员仅在两张黄牌+红牌、同分钟黄+红或显式第二黄时扣除 1 点，避免把 1 黄 + 异分钟直红误扣。
        yellow_minutes: dict[str, list] = {}
        red_minutes: dict[str, list] = {}
        confirmed_second_yellows: set[str] = set()
        for idx, ev in enumerate(events):
            if not isinstance(ev, dict):
                continue
            ev_team = ev.get('team')
            if team is not None and ev_team != team:
                continue
            ev_type = str(ev.get('type') or '').strip().lower()
            player_id = ev.get('player_id')
            subtype = str(ev.get('card_subtype') or '').strip().lower().replace('-', '_').replace(' ', '_')
            is_explicit_second = (
                subtype in ('second_yellow', 'yellow_red', 'yellowred')
                or ev_type in ('second_yellow', 'yellow_red', 'yellowred')
            )
            if is_explicit_second:
                if player_id not in (None, ''):
                    confirmed_second_yellows.add(f"player:{player_id}")
                elif ev.get('event_id') not in (None, ''):
                    confirmed_second_yellows.add(f"event:{ev.get('event_id')}")
                else:
                    confirmed_second_yellows.add(f"event_idx:{ev.get('minute')}:{idx}")
                continue
            if ev_type == 'yellow_card' and player_id not in (None, ''):
                yellow_minutes.setdefault(str(player_id), []).append(ev.get('minute'))
            elif ev_type == 'red_card' and player_id not in (None, ''):
                # 明确标注直红时绝不按同分钟黄+红启发式误扣 1 点。
                if subtype in ('straight_red', 'direct_red'):
                    continue
                red_minutes.setdefault(str(player_id), []).append(ev.get('minute'))
        inferred_players = {
            pid for pid, r_mins in red_minutes.items()
            if pid in yellow_minutes and (
                len(yellow_minutes[pid]) >= 2
                or bool({m for m in yellow_minutes[pid] if m not in (None, '')}
                        & {m for m in r_mins if m not in (None, '')})
            )
        }
        explicit_players = {key.removeprefix('player:') for key in confirmed_second_yellows if key.startswith('player:')}
        explicit_events = sum(1 for key in confirmed_second_yellows if not key.startswith('player:'))
        k = min(len(inferred_players | explicit_players) + explicit_events, int(yellow), int(red))
    return max(0, int(yellow) + 2 * int(red) - k)


def extract_side_values(row, stat_type, as_decimal=False):
    """从导出结果行提取主客队统计值；牌数按两黄变红口径精确扣减。"""
    if stat_type == '牌数':
        raw_events = row.get('罚牌事件JSON')
        parsed_events = None
        if raw_events not in (None, ''):
            try:
                items = json.loads(raw_events) if isinstance(raw_events, str) else raw_events
                parsed_events = [
                    {
                        'team': {'home': '主队', 'away': '客队'}.get(
                            str(item.get('主客') or item.get('team') or '').strip().lower(),
                            item.get('主客') or item.get('team'),
                        ),
                        'minute': item.get('时间分钟') if '时间分钟' in item else item.get('minute'),
                        'event_id': item.get('event_id'),
                        'player_id': item.get('player_id'),
                        'player_name': item.get('player_name') or item.get('球员'),
                        'card_subtype': item.get('card_subtype') or item.get('cardSubtype'),
                        'type': {'黄牌': 'yellow_card', '红牌': 'red_card'}.get(item.get('类型'), item.get('type')),
                    }
                    for item in items if isinstance(item, dict)
                ]
            except (TypeError, ValueError):
                parsed_events = None
        vals = []
        for side in ('主队', '客队'):
            y, r = row.get(side + '黄牌'), row.get(side + '红牌')
            if y in (None, '') or r in (None, ''):
                return None, None
            pts = effective_cards(int(float(y)), int(float(r)), events=parsed_events, team=side)
            vals.append(Decimal(pts) if as_decimal else float(pts))
        return vals[0], vals[1]

    hv, av = row.get('主队' + stat_type), row.get('客队' + stat_type)
    if hv in (None, '') or av in (None, ''):
        return None, None
    return (d(hv), d(av)) if as_decimal else (float(hv), float(av))


def valid_half_stat(half, full) -> float | None:
    """半场计数须为有限非负数，且不能超过已知的全场计数。"""
    try:
        half = float(half)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(half) or half < 0:
        return None
    try:
        full = float(full)
    except (TypeError, ValueError):
        return half
    return None if math.isfinite(full) and half > full else half


def is_dirty_half_stat(half, full) -> bool:
    """缺失与异常分开判断，防止旧的预计算结果绕过半场质量门禁。"""
    return valid_half_stat(half, None) is not None and valid_half_stat(half, full) is None


def _is_first_half_minute(raw_min) -> bool:
    """判断事件分钟是否属于上半场（兼容 45+k 上半场补时，排除 46+ 下半场事件）。"""
    if raw_min in (None, ''):
        return False
    if isinstance(raw_min, (int, float)):
        return math.isfinite(float(raw_min)) and float(raw_min) <= 45.0
    text = str(raw_min).strip().rstrip("'")
    if not text:
        return False
    try:
        if '+' in text:
            base, added = text.split('+', 1)
            base_val, added_val = float(base), float(added)
            return math.isfinite(base_val) and math.isfinite(added_val) and base_val <= 45.0 and added_val >= 0.0
        val = float(text)
        return math.isfinite(val) and val <= 45.0
    except ValueError:
        return False


def _filter_half_card_fixture(fixture: Mapping) -> dict:
    """按上半场（含 45+k 补时）截断牌数事件，供半场牌盘结算与展示共用。"""
    raw_events = fixture.get('罚牌事件JSON') or []
    try:
        events = json.loads(raw_events) if isinstance(raw_events, str) else raw_events
    except (TypeError, ValueError):
        events = []
    half_events = []
    counts = {'主队': {'黄牌': 0, '红牌': 0}, '客队': {'黄牌': 0, '红牌': 0}}
    second_yellow_types = {'second_yellow', 'yellow_red', 'yellowred'}
    # 先记录上半场已显式出现黄牌的 (主客, 球员/事件槽, 分钟)，避免 second_yellow 单事件少计第二张黄牌。
    yellow_slots: set[tuple[str, str, str]] = set()
    first_half_raw = []
    for ev in events if isinstance(events, list) else []:
        if not isinstance(ev, dict):
            continue
        raw_min = ev.get('时间分钟', ev.get('minute'))
        if not _is_first_half_minute(raw_min):
            continue
        side_name = ev.get('主客', ev.get('team'))
        side_name = {'home': '主队', 'away': '客队'}.get(side_name, side_name)
        if side_name not in counts:
            continue
        first_half_raw.append((ev, side_name, str(raw_min).strip()))
        raw_type = ev.get('类型', ev.get('type'))
        if raw_type in ('yellow_card', '黄牌'):
            pid = str(ev.get('player_id') or ev.get('player_name') or ev.get('球员') or '')
            yellow_slots.add((side_name, pid, str(raw_min).strip()))
    for ev, side_name, min_key in first_half_raw:
        raw_type = ev.get('类型', ev.get('type'))
        raw_type_lower = str(raw_type or '').strip().lower()
        if raw_type_lower in second_yellow_types:
            card_type = '红牌'
            norm_ev = {**ev, '类型': '红牌', 'type': 'red_card', 'card_subtype': 'second_yellow'}
            pid = str(ev.get('player_id') or ev.get('player_name') or ev.get('球员') or '')
            if (side_name, pid, min_key) not in yellow_slots:
                counts[side_name]['黄牌'] += 1
        else:
            card_type = {'yellow_card': '黄牌', 'red_card': '红牌'}.get(raw_type, raw_type)
            norm_ev = ev
        if card_type in counts[side_name]:
            counts[side_name][card_type] += 1
            half_events.append(norm_ev)
    return {**fixture, **{side + card: n for side, cards in counts.items() for card, n in cards.items()},
            '罚牌事件JSON': json.dumps(half_events, ensure_ascii=False)}


def _is_nan(value) -> bool:
    return isinstance(value, float) and math.isnan(value)


def _contract_market_key(row: Mapping) -> str | None:
    if row.get('market_key'):
        return str(row['market_key']).strip().lower()
    pair_id = str(row.get('pair_id') or row.get('forecast_pair_id') or '').strip()
    if pair_id:
        match_id = str(row.get('match_id') or '').strip().removeprefix('5Dollar-')
        if match_id and pair_id.startswith(f'{match_id}_'):
            suffix = pair_id[len(match_id) + 1:].strip().lower()
            if suffix:
                return suffix
        parts = pair_id.split('_', 1)
        if len(parts) == 2 and parts[1].strip():
            return parts[1].strip().lower()
    mcat, kind, is_half = row.get('mcat'), row.get('kind'), bool(row.get('is_half'))
    if mcat in ('goal', 'corner', 'card') and kind in ('total', 'hcap', 'handicap'):
        if mcat == 'goal' and kind != 'total':
            return 'asian_handicap_half' if is_half else 'asian_handicap'
        return f"{mcat}_{'line' if kind == 'total' else 'asian'}{'_half' if is_half else ''}"
    return None


def settle_contract_unit(
    result: Mapping,
    decision: Mapping,
    forecast: Mapping | None,
    *,
    trust_precomputed_unit: bool = False,
) -> tuple[float | None, float | None, float | None, float | None]:
    """统一合同结算核心：提取主客统计并计算五档 unit（台账与看板唯一实现）。"""
    forecast = forecast or {}
    home_score = result.get('actual_home_score', result.get('主队全场进球', result.get('主队进球')))
    away_score = result.get('actual_away_score', result.get('客队全场进球', result.get('客队进球')))
    mcat = forecast.get('mcat')
    is_half = bool(forecast.get('is_half'))
    metric_name = '角球' if mcat == 'corner' else '进球'
    if is_half and mcat != 'card':
        dirty_fields = result.get('_dirty_half_fields') or ()
        for side_name, score in (('主队', home_score), ('客队', away_score)):
            half_field = side_name + '半场' + metric_name
            full = result.get(side_name + '全场' + metric_name, score if metric_name == '进球' else None)
            if half_field in dirty_fields or is_dirty_half_stat(result.get(half_field), full):
                return None, None, home_score, away_score
    raw_unit = result.get('unit')
    if trust_precomputed_unit and raw_unit not in (None, '') and not _is_nan(raw_unit):
        unit = float(raw_unit)
        if unit not in SCORE_UNIT.values():
            raise ValueError(f'非法结算 unit：{unit}')
        return unit, result.get('actual_metric_value'), result.get('actual_home_score'), result.get('actual_away_score')
    kind = forecast.get('kind')
    side = forecast.get('side_tag')
    line = decision.get('exec_line')
    if line in (None, '') or _is_nan(line):
        return None, None, home_score, away_score

    stat_type = '牌数' if mcat == 'card' else ('半场' if is_half else '全场') + metric_name
    eval_row = _filter_half_card_fixture(result) if (mcat == 'card' and is_half) else result
    home_value, away_value = extract_side_values(eval_row, stat_type)
    if home_value is None and away_value is None and not is_half and mcat in (None, 'goal', 'goal_line'):
        home_value, away_value = home_score, away_score
    metric = result.get('actual_metric_value') if trust_precomputed_unit else None
    if _is_nan(metric):
        metric = None
    if kind == 'team_total':
        market = _contract_market_key(forecast) or ''
        team = str(forecast.get('target_team') or '')
        home_team, away_team = str(forecast.get('home_team') or ''), str(forecast.get('away_team') or '')
        is_home = market.startswith('home_') or (team and team == home_team)
        is_away = market.startswith('away_') or (team and team == away_team)
        if is_home == is_away:
            raise ValueError(f"team_total 决策 {decision.get('decision_id')} 缺少明确的主客队目标标识")
        metric = home_value if is_home else away_value
    elif home_value is not None and away_value is not None:
        metric = home_value + away_value if kind in ('total', '大小') else home_value - away_value

    label = None
    if metric is not None:
        if kind in ('hcap', 'handicap', '让球', '让角', '让牌'):
            selected_side = 'away' if side in ('away', '客') else 'home'
            home_line = float(line) if selected_side == 'home' else -float(line)
            if home_value is not None and away_value is not None:
                label = settle_corner_handicap(home_value, away_value, home_line, side=selected_side)
            else:
                label = settle(float(metric) if selected_side == 'home' else -float(metric), -float(line), 'over')
        else:
            # 只有派生队盘允许八分之一等非报价线；大小方向与两边提取的事实共用。
            settle_total = settle_theoretical if kind == 'team_total' else settle
            label = settle_total(float(metric), float(line), 'under' if side in ('under', '小') else 'over')
    return SCORE_UNIT.get(label), metric, home_score, away_score


def evaluate_zc_hits(
    res14: list[str],
    rj9_plan: dict | None,
    sfc14_plan: dict | None,
    *,
    rj9_amount: float | None = None,
    sfc_first_amount: float | None = None,
    sfc_second_amount: float | None = None,
) -> dict:
    """按体彩法定规则核算任 9（最多 4 票复式）与任 14（1 票复式）命中注数、奖级与实付金额。"""
    out: dict[str, Any] = {
        "settled_matches": sum(1 for r in res14 if r in ("3", "1", "0", "*")),
        "all_finished": len(res14) == 14 and all(r in ("3", "1", "0", "*") for r in res14),
        "rj9_hits": 0,
        "rj9_max_hits": None,
        "rj9_prize_yuan": None,
        "sfc14_match_hits": None,
        "sfc_first_prize_yuan": None,
        "sfc_second_prize_yuan": None,
        "rj9_payout_yuan": None,
        "sfc_first_hits": 0,
        "sfc_second_hits": 0,
        "sfc_payout_yuan": None,
        "prize_tier_label": "待开赛",
    }
    if not out["all_finished"]:
        if out["settled_matches"] > 0:
            out["prize_tier_label"] = f"进行中 ({out['settled_matches']}/14)"
        return out

    if rj9_amount is not None:
        out["rj9_prize_yuan"] = round(float(rj9_amount), 2)
    if sfc_first_amount is not None:
        out["sfc_first_prize_yuan"] = round(float(sfc_first_amount), 2)
    if sfc_second_amount is not None:
        out["sfc_second_prize_yuan"] = round(float(sfc_second_amount), 2)

    if rj9_plan and rj9_plan.get("slips"):
        sel_idx = rj9_plan["selected_indices"]
        sub_res = [res14[i] for i in sel_idx]
        total_r9_hits = 0
        best_r9_matches = 0
        for slip in rj9_plan["slips"]:
            slip_matches = 0
            hit_mult = 1
            for pos, opts in enumerate(slip["selections"]):
                r = sub_res[pos]
                if r == "*":
                    hit_mult *= len(opts)
                    slip_matches += 1
                elif r in opts:
                    slip_matches += 1
                else:
                    hit_mult = 0
                    continue
                    break
            if slip_matches > best_r9_matches:
                best_r9_matches = slip_matches
            total_r9_hits += hit_mult
        out["rj9_hits"] = int(total_r9_hits)
        out["rj9_max_hits"] = int(best_r9_matches)
        if rj9_amount is not None:
            out["rj9_payout_yuan"] = round(total_r9_hits * float(rj9_amount), 2)

    if sfc14_plan and sfc14_plan.get("selections"):
        sels = sfc14_plan["selections"]
        miss_indices = [i for i in range(14) if res14[i] != "*" and res14[i] not in sels[i]]
        out["sfc14_match_hits"] = int(14 - len(miss_indices))
        # 取消场按全算中（乘该场复式选项数）
        star_mult = 1
        for i in range(14):
            if res14[i] == "*":
                star_mult *= len(sels[i])
        if len(miss_indices) == 0:
            out["sfc_first_hits"] = int(star_mult)
            # 复式猜全中 14 场同时附带每场多选产生的二等奖注数
            sec = 0
            for i in range(14):
                if res14[i] != "*" and len(sels[i]) > 1:
                    sec += star_mult * (len(sels[i]) - 1)
            out["sfc_second_hits"] = int(sec)
        elif len(miss_indices) == 1:
            m_idx = miss_indices[0]
            out["sfc_second_hits"] = int(star_mult * len(sels[m_idx]))
        # 只要命中的任一奖级还没公布，就不能把缺失金额折算成零。
        if ((sfc_first_amount is not None or sfc_second_amount is not None)
                and (not out["sfc_first_hits"] or sfc_first_amount is not None)
                and (not out["sfc_second_hits"] or sfc_second_amount is not None)):
            f_amt = float(sfc_first_amount or 0.0)
            s_amt = float(sfc_second_amount or 0.0)
            out["sfc_payout_yuan"] = round(out["sfc_first_hits"] * f_amt + out["sfc_second_hits"] * s_amt, 2)

    if not rj9_plan and not sfc14_plan:
        out["prize_tier_label"] = "本期轮空"
        return out
    tags = []
    if out["rj9_hits"] > 0:
        tags.append(f"中任9×{out['rj9_hits']}" + (f" ({out['rj9_payout_yuan']:,.0f}元)" if out["rj9_payout_yuan"] is not None else " (待官宣奖金)"))
    if out["sfc_first_hits"] > 0:
        tags.append(f"中一等×{out['sfc_first_hits']}")
    if out["sfc_second_hits"] > 0:
        tags.append(f"中二等×{out['sfc_second_hits']}")
    if tags:
        out["prize_tier_label"] = " / ".join(tags)
    else:
        out["prize_tier_label"] = "未中奖"
    return out
