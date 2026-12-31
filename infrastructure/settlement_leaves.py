"""两套结算入口共用的纯计算，盘口键与合约解析由各入口负责。"""
import json
import math
from decimal import Decimal, getcontext

LABELS = {1: '全赢', 0.5: '半赢', 0: '走盘', -0.5: '半输', -1: '全输'}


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


def _is_nan(value) -> bool:
    return isinstance(value, float) and math.isnan(value)
