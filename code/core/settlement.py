"""Quarter-line Asian settlement for outcome-only research (NO odds/ROI)."""
import json
import math
from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_UP, getcontext
from typing import Mapping

from core.common import normalize_fixture_id

LABELS = {1: '全赢', 0.5: '半赢', 0: '走盘', -0.5: '半输', -1: '全输'}
# 实盘结算与模型标签共用五档及其对侧结果，赔率和仓位在各调用处处理。
SCORE_UNIT = {label: float(unit) for unit, label in LABELS.items()}
# 看板台账和赛果直算共用五档，不能仅按正负号归类，否则半份会被计成整份。
BOARD_OUTCOMES = {1: 'win', 0.5: 'half_win', 0: 'push', -0.5: 'half_loss', -1: 'loss'}
REV_OUTCOME = {label: LABELS[-unit] for unit, label in LABELS.items()}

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

def settle_corner_handicap(home, away, home_handicap, side='home'):
    """H<0 means home gives corners. Home wins if home-away+H>0."""
    if None in (home, away, home_handicap):
        return None
    difference = d(home) - d(away)
    h = d(home_handicap)
    if side == 'home':
        return settle(difference, -h, 'over')
    if side == 'away':
        return settle(-difference, h, 'over')
    raise ValueError('side must be home or away')

def theoretical_team_lines(total_line, home_handicap, *, quarter=False):
    if total_line is None or home_handicap is None:
        return (None, None)
    total_line, home_handicap = d(total_line), d(home_handicap)
    # 调用方选择 0.25 或 0.5 档，总线须能拆成对应档位。
    scale = 4 if quarter else 2
    precision = Decimal('0.00' if quarter else '0.0')
    if total_line * scale != (total_line * scale).to_integral_value():
        return (None, None)
    home = (total_line - home_handicap) / 2
    # 主队等距时向上取档，客队取差额，使两边相加等于总线。
    home = (home * scale + Decimal('0.5')).to_integral_value(rounding=ROUND_FLOOR) / scale
    return home.quantize(precision), (total_line - home).quantize(precision)


def _closing_value(odds, key):
    """兼容标量收盘线与嵌套 {'closing': {'line': ...}} 赛前快照格式。"""
    if not key or not isinstance(odds, dict):
        return None
    closing = (odds.get(key) or {}).get('closing')
    return closing.get('line') if isinstance(closing, dict) else closing


def market_row(base, odds):
    """按统一盘口口径展开全场/半场收盘线与主客队四分之一档推测线。"""
    market = dict(base)
    # 主客队推测线沿用四分之一档，半场让角仅在全场盘口存在时推算。
    for kind, period, handicap, total in (
        ('球', '', 'asian_handicap', 'goal_line'),
        ('球', '半场', 'asian_handicap_half', 'goal_line_half'),
        ('角', '', 'corner_asian', 'corner_line'),
        ('角', '半场', None, 'corner_line_half'),
        ('牌', '', 'card_asian', 'card_line'),
    ):
        handicap_line = _closing_value(odds, handicap)
        if handicap is None and market['主让角'] is not None:
            handicap_line = Decimal(str(market['主让角'])) / 2
        total_line = _closing_value(odds, total)
        market[f'{period}主让{kind}' + ('*' if handicap is None else '')] = handicap_line
        market[f'{period or "全场"}{kind}大小'] = total_line
        home_line, away_line = theoretical_team_lines(total_line, handicap_line, quarter=True)
        market[f'{period}主队{kind}大小*'] = home_line
        market[f'{period}客队{kind}大小*'] = away_line
    return market


# 基于 338 场 fixture_odds 真实 Bet365 Closing 水位拟合的半场折算参数：
# (alpha, k_water, beta, step)，其中 eff = full + sign * k_water * (p_primary - 0.5)
_HALF_LINE_PARAMS = {
    'asian_handicap': (0.425, -4.60, 0.002, Decimal('0.25')),
    'goal_line': (0.403, 4.89, 0.043, Decimal('0.25')),
    'corner_line': (0.404, 7.53, 0.508, Decimal('0.5')),
}


def to_hk_odds(decimal_odds):
    """将欧赔（Decimal odds）转为港式水位（decimal - 1.0）；无效或 <= 1.0 返回 None。"""
    if decimal_odds is None:
        return None
    try:
        val = float(decimal_odds)
    except (TypeError, ValueError):
        return None
    if not (val > 1.0) or math.isinf(val):
        return None
    return round(val - 1.0, 4)


def estimate_half_line(market, full_line, odd_primary, odd_secondary, hk=False):
    """由全场盘口线与去水 Closing 水位推算半场推测线（仅用于含推测池，不覆盖真实半场盘口）。

    hk=True 时表示传入水位为港式水位，内部自动 +1.0 还原为欧赔再计算去水概率。
    """
    params = _HALF_LINE_PARAMS.get(market)
    if params is None or None in (full_line, odd_primary, odd_secondary):
        return None
    try:
        o1, o2 = float(odd_primary), float(odd_secondary)
    except (TypeError, ValueError):
        return None
    if hk:
        o1 += 1.0
        o2 += 1.0
    if not (o1 > 1.0 and o2 > 1.0):
        return None
    alpha, k_water, beta, step = params
    p_primary = (1.0 / o1) / (1.0 / o1 + 1.0 / o2)
    raw = alpha * (float(full_line) + k_water * (p_primary - 0.5)) + beta
    # 按对应市场最小盘口步长（0.25 或 0.5）四舍五入，避免浮点误差
    steps = (Decimal(str(raw)) / step).quantize(Decimal('1'), rounding=ROUND_HALF_UP)
    return (steps * step).normalize() if step == Decimal('0.25') else (steps * step).quantize(Decimal('0.0'))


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


def is_single_integer_pk(table_info_rows, id_column: str) -> bool:
    """判定 SQLite 列是否为单列 INTEGER PRIMARY KEY（rowid 别名，不可能存非整数文本）。"""
    rows = list(table_info_rows or ())
    pk_rows = [row for row in rows if len(row) >= 6 and int(row[5] or 0) > 0]
    if len(pk_rows) != 1:
        return False
    row = pk_rows[0]
    return str(row[1]) == str(id_column) and str(row[2] or "").strip().upper() == "INTEGER"


def id_filter_clauses(
    id_column: str,
    col_type: str,
    match_ids,
    *,
    include_prefixed_text: bool = False,
    integer_pk_only: bool = False,
) -> list[tuple[str, tuple]]:
    """按列类型生成无 OR-CAST 退化的主键查询条件，纯数字键直走 INTEGER PRIMARY KEY。"""
    ids = {normalize_fixture_id(value) for value in (match_ids or ()) if normalize_fixture_id(value)}
    if not ids:
        return []
    if "INT" in str(col_type or "").upper():
        clauses: list[tuple[str, tuple]] = []
        numeric = sorted({
            int(v) for v in ids
            if (v[1:] if v.startswith("-") else v).isdecimal() and str(int(v)) == v
        })
        non_numeric = sorted(ids - {str(n) for n in numeric})
        if numeric:
            marks = ",".join("?" for _ in numeric)
            clauses.append((f" WHERE {id_column} IN ({marks})", tuple(numeric)))
        # 单列 INTEGER PRIMARY KEY 仅存有符号整数，跳过不可能命中的 CAST 文本全表扫描。
        if non_numeric and not integer_pk_only:
            marks = ",".join("?" for _ in non_numeric)
            clauses.append((f" WHERE CAST({id_column} AS TEXT) IN ({marks})", tuple(non_numeric)))
        return clauses
    candidates = set(ids)
    if include_prefixed_text:
        candidates.update(f"5Dollar-{v}" for v in ids)
    ordered = sorted(candidates)
    marks = ",".join("?" for _ in ordered)
    return [(f" WHERE {id_column} IN ({marks})", tuple(ordered))]


def normalize_card_events(events) -> list[dict]:
    """将 fixtures.raw_json 或 fixture_events 统一标准化为结算器识别的事件列表。"""
    items = json.loads(events) if isinstance(events, str) else events
    if not isinstance(items, list):
        return []
    return [{
        'event_id': ev.get('event_id') or ev.get('id'),
        'player_id': ev.get('player_id') or ev.get('playerId'),
        'player_name': ev.get('player_name') or ev.get('playerName'),
        'card_subtype': ev.get('card_subtype') or ev.get('cardSubtype'),
        '时间分钟': ev.get('minute', ev.get('时间分钟')),
        '主客': {'home': '主队', 'away': '客队'}.get(ev.get('team', ev.get('主客')), ev.get('主客')),
        '类型': {'yellow_card': '黄牌', 'red_card': '红牌'}.get(ev.get('type', ev.get('类型')), ev.get('类型')),
    } for ev in items if isinstance(ev, dict)]


def load_finished_fixtures(conn, match_ids, *, finished_only: bool = True) -> dict[str, dict]:
    """统一只读加载主库完赛统计（合并 fixtures 与 fixture_events），供台账与看板共用。"""
    ids = {normalize_fixture_id(v) for v in (match_ids or ()) if normalize_fixture_id(v)}
    if not ids:
        return {}
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='fixtures'").fetchone():
        return {}
    fix_info = conn.execute("PRAGMA table_info(fixtures)").fetchall()
    fix_col_types = {row[1]: row[2] for row in fix_info}
    filters = id_filter_clauses(
        "fixture_id",
        fix_col_types.get("fixture_id", ""),
        ids,
        include_prefixed_text=False,
        integer_pk_only=is_single_integer_pk(fix_info, "fixture_id"),
    )
    select = ("SELECT fixture_id,status,home_goals,away_goals,home_corners,away_corners,"
              "home_yellows,away_yellows,home_reds,away_reds,raw_json FROM fixtures")
    rows = [row for clause, params in filters for row in conn.execute(select + clause, params)]
    event_rows: dict[str, str] = {}
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='fixture_events'").fetchone():
        ev_info = conn.execute("PRAGMA table_info(fixture_events)").fetchall()
        ev_col_types = {row[1]: row[2] for row in ev_info}
        ev_filters = id_filter_clauses(
            "fixture_id",
            ev_col_types.get("fixture_id", ""),
            ids,
            include_prefixed_text=False,
            integer_pk_only=is_single_integer_pk(ev_info, "fixture_id"),
        )
        event_rows = {
            str(row[0]): row[1]
            for clause, params in ev_filters
            for row in conn.execute(f"SELECT fixture_id,events_json FROM fixture_events{clause}", params)
        }
    finished_statuses = {'finished', 'complete', 'completed', 'ft', '完赛'}
    result: dict[str, dict] = {}
    for row in rows:
        fid, status, hg, ag, hc, ac, hy, ay, hr, ar, raw_json = (
            row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7], row[8], row[9], row[10],
        )
        if finished_only and str(status or '').strip().lower() not in finished_statuses:
            continue
        raw = json.loads(raw_json or '{}')
        goals, corners = raw.get('goals') or {}, raw.get('corners') or {}
        raw_half = {
            '主队半场进球': (goals.get('half_home'), hg),
            '客队半场进球': (goals.get('half_away'), ag),
            '主队半场角球': (corners.get('half_home'), hc),
            '客队半场角球': (corners.get('half_away'), ac),
        }
        dirty_fields = frozenset(k for k, (h_val, f_val) in raw_half.items() if is_dirty_half_stat(h_val, f_val))
        events_src = event_rows.get(str(fid)) or raw.get('events') or []
        result[str(fid)] = {
            'match_id': str(fid), 'status': status,
            'actual_home_score': hg, 'actual_away_score': ag,
            '主队全场进球': hg, '客队全场进球': ag,
            '主队半场进球': valid_half_stat(*raw_half['主队半场进球']),
            '客队半场进球': valid_half_stat(*raw_half['客队半场进球']),
            '主队全场角球': hc, '客队全场角球': ac,
            '主队半场角球': valid_half_stat(*raw_half['主队半场角球']),
            '客队半场角球': valid_half_stat(*raw_half['客队半场角球']),
            '主队黄牌': hy, '客队黄牌': ay,
            '主队红牌': hr, '客队红牌': ar,
            '罚牌事件JSON': json.dumps(normalize_card_events(events_src), ensure_ascii=False),
            '_dirty_half_fields': dirty_fields,
        }
    return result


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
    return dict(fixture, **{
        '主队黄牌': counts['主队']['黄牌'], '主队红牌': counts['主队']['红牌'],
        '客队黄牌': counts['客队']['黄牌'], '客队红牌': counts['客队']['红牌'],
        '罚牌事件JSON': json.dumps(half_events, ensure_ascii=False),
    })


def _is_nan(value) -> bool:
    return isinstance(value, float) and math.isnan(value)


def _contract_market_key(row: Mapping) -> str | None:
    if row.get('market_key'):
        return str(row['market_key']).strip().lower()
    pair_id = str(row.get('pair_id') or row.get('forecast_pair_id') or '').strip()
    if pair_id:
        match_id = normalize_fixture_id(row.get('match_id'))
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
    if is_half and mcat != 'card':
        metric_name = '角球' if mcat == 'corner' else '进球'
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

    stat_type = {'goal': '半场进球' if is_half else '全场进球',
                 'corner': '半场角球' if is_half else '全场角球',
                 'card': '牌数'}.get(mcat)
    if stat_type is None:
        stat_type = '半场进球' if is_half else '全场进球'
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
        elif kind == 'team_total':
            label = settle_theoretical(float(metric), float(line), 'under' if side in ('under', '小') else 'over')
        elif side in ('under', '小'):
            label = settle(float(metric), float(line), 'under')
        else:
            label = settle(float(metric), float(line), 'over')
    unit = SCORE_UNIT.get(label)
    if unit is None:
        return None, metric, home_score, away_score
    return unit, metric, home_score, away_score


def settle_fixture_pick(pick: Mapping, fixture: Mapping) -> dict | None:
    """按看板选单合同结算五档结果与实出文案，缺少统计时保持未结算。"""
    key = str(pick.get('_market_key') or '').casefold()
    mcat = 'corner' if 'corner' in key else 'card' if 'card' in key else 'goal'
    is_half = key.endswith(('_half', '_h1')) or '_h1_' in key
    is_team = key.startswith(('home_', 'away_'))
    kind = 'team_total' if is_team else ('total' if 'total' in key or 'line' in key else 'hcap')
    market_key = key.removesuffix('_half').removesuffix('_h1')
    side = {'大': 'over', '小': 'under', '主': 'home', '客': 'away'}.get(pick.get('side'), pick.get('side'))
    home_team, away_team = pick.get('_home_team'), pick.get('_away_team')
    forecast = {
        'market_key': market_key, 'mcat': mcat, 'kind': kind, 'is_half': is_half,
        'side_tag': side,
        'target_team': home_team if key.startswith('home_') else away_team if key.startswith('away_') else None,
        'home_team': home_team, 'away_team': away_team,
    }
    unit, _, home_score, away_score = settle_contract_unit(fixture, {'exec_line': pick.get('line')}, forecast)
    if unit is None:
        return None
    stat_type = {'goal': '半场进球' if is_half else '全场进球',
                 'corner': '半场角球' if is_half else '全场角球', 'card': '牌数'}[mcat]
    side_fixture = _filter_half_card_fixture(fixture) if (mcat == 'card' and is_half) else fixture
    home_val, away_val = extract_side_values(side_fixture, stat_type)
    if home_val is not None and away_val is not None:
        prefix = {'goal': '⚽半' if is_half else '⚽',
                  'corner': '🚩半' if is_half else '🚩',
                  'card': '🟨半' if is_half else '🟨'}[mcat]
        actual_text = f'{prefix} {home_val:g}:{away_val:g}'
    else:
        actual_text = f'⚽ {home_score:g}:{away_score:g}' if home_score is not None and away_score is not None else None
    return {'outcome': BOARD_OUTCOMES[unit], 'actual_text': actual_text}
