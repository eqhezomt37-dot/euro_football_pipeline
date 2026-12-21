"""M3.10 副线离线实付口径。票面与决策时点先冻结，开奖只进入结算。

调用方负责核实官方原始回执、90 分钟比分口径及预先冻结的共同机会全集；
本模块不选票、读生产数据、分析滚存或给阶段验收。金额统一整数分。
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from math import prod
from numbers import Integral
from typing import Iterable

import numpy as np

from v4.data.clock import planned_cutoff, utc_time
from v4.legacy.m3_protocol import DEV_SEASONS, STRESS_SEASON

WW, JC, ZC = "ww_win_dd", "jc_big5_2x1", "zc_leadgen"
JC_STAKE_CENTS, ZC_UNIT_CENTS = 100_000, 200
WW_OPTIONS = ("win_home", "win_away", "dd_home", "dd_away")
JC_OPTIONS = ("had_h", "had_a", "hhad_h", "hhad_a", "double_draw")
ZC_GAMES, ZC_RESULTS = ("rj9", "sfc14"), ("3", "1", "0")


def _integer(value: int, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _id(value: int) -> np.int64:
    checked = _integer(value, "ID", minimum=1)
    if checked > np.iinfo(np.int64).max:
        raise ValueError("ID must fit positive int64")
    return np.int64(checked)


def _identity(value: str) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError("receipt identity must be a canonical non-empty string")


def _scope(season: str) -> str:
    if season in DEV_SEASONS:
        return "DEV"
    if season == STRESS_SEASON:
        return "STRESS_ONLY"
    raise ValueError("receipt season must belong to frozen Dev or stress scope")


def _dates(decision_at: datetime, as_of: datetime) -> tuple[datetime, datetime, date]:
    decision, reading = utc_time(decision_at, "decision_at"), utc_time(as_of, "as_of")
    if reading < decision:
        raise ValueError("as_of precedes ticket freeze")
    # 北京销售日以北京时间 12:00 划分；时间比较全部用 UTC。
    return decision, reading, (decision - timedelta(hours=4)).date()


@dataclass(frozen=True)
class Quote:
    receipt_id: str
    fixture_id: np.int64
    option: str
    decimal_odds: Decimal
    available_at: datetime
    basis: str = "observed"

    def __post_init__(self) -> None:
        _identity(self.receipt_id)
        object.__setattr__(self, "fixture_id", _id(self.fixture_id))
        object.__setattr__(self, "available_at", utc_time(self.available_at, "quote available_at"))
        if self.basis not in {"observed", "estimated"}:
            raise ValueError("unknown price basis")
        if not isinstance(self.decimal_odds, Decimal) or not self.decimal_odds.is_finite() or self.decimal_odds <= 1:
            raise ValueError("decimal_odds must be a finite Decimal > 1")


@dataclass(frozen=True)
class Leg:
    fixture_id: np.int64
    option: str
    goal_line: int = 0
    quotes: tuple[Quote, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "fixture_id", _id(self.fixture_id))
        object.__setattr__(self, "quotes", tuple(self.quotes))

    def true_prices(self, decision: datetime) -> tuple[Decimal, ...]:
        expected = {"had_d", "hhad_d"} if self.option == "double_draw" else {self.option}
        if (any(q.fixture_id != self.fixture_id or q.option not in expected for q in self.quotes)
                or len({q.option for q in self.quotes}) != len(self.quotes)
                or len({q.receipt_id for q in self.quotes}) != len(self.quotes)):
            raise ValueError("quotes must bind the frozen leg and its underlying selections")
        if any(q.available_at > decision for q in self.quotes):
            raise ValueError("future quote cannot enter a frozen ticket")
        if {q.option for q in self.quotes if q.basis == "observed"} != expected:
            return ()
        return tuple(q.decimal_odds for q in self.quotes)


@dataclass(frozen=True)
class MatchResult:
    fixture_id: np.int64
    available_at: datetime
    score_90: tuple[int, int] | None = None
    cancelled: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "fixture_id", _id(self.fixture_id))
        object.__setattr__(self, "available_at", utc_time(self.available_at, "result available_at"))
        if type(self.cancelled) is not bool or self.cancelled == (self.score_90 is not None):
            raise ValueError("match record must be an approved cancellation or a 90-minute score")
        if self.score_90 is not None:
            if len(self.score_90) != 2:
                raise ValueError("score_90 must have two components")
            object.__setattr__(self, "score_90", tuple(_integer(x, "score") for x in self.score_90))


@dataclass(frozen=True)
class OfficialTicketCash:
    ticket_id: np.int64
    receipt_id: str
    available_at: datetime
    outcome: str
    gross_cents: int

    def __post_init__(self) -> None:
        _identity(self.receipt_id)
        object.__setattr__(self, "ticket_id", _id(self.ticket_id))
        object.__setattr__(self, "available_at", utc_time(self.available_at, "cash available_at"))
        object.__setattr__(self, "gross_cents", _integer(self.gross_cents, "gross_cents"))
        if self.outcome not in {"won", "lost", "void"}:
            raise ValueError("invalid official ticket outcome")


@dataclass(frozen=True)
class ZCSlip:
    slip_id: np.int64
    positions: tuple[int, ...]  # 官方 1–14 位，不按球队或排序重编号。
    selections: tuple[tuple[str, ...], ...]
    multiple: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "slip_id", _id(self.slip_id))
        positions = tuple(_integer(p, "position", minimum=1) for p in self.positions)
        choices = tuple(tuple(s) for s in self.selections)
        if (len(positions) not in (9, 14) or len(positions) != len(choices)
                or max(positions) > 14 or len(set(positions)) != len(positions)):
            raise ValueError("ZC slip must bind 9 or 14 distinct official positions")
        if any(not s or len(s) != len(set(s)) or not set(s) <= set(ZC_RESULTS) for s in choices):
            raise ValueError("each position requires unique 3/1/0 selections")
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "selections", choices)
        object.__setattr__(self, "multiple", _integer(self.multiple, "multiple", minimum=1))

    @property
    def paid_units(self) -> int:
        return prod(map(len, self.selections)) * self.multiple


@dataclass(frozen=True)
class ZCDraw:
    issue_id: np.int64
    receipt_id: str
    available_at: datetime
    results: tuple[str | None, ...]
    rj9_cents: int | None = None
    sfc_first_cents: int | None = None
    sfc_second_cents: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "issue_id", _id(self.issue_id))
        _identity(self.receipt_id)
        object.__setattr__(self, "available_at", utc_time(self.available_at, "draw available_at"))
        results = tuple(self.results)
        if len(results) != 14 or any(r not in (*ZC_RESULTS, "*", None) for r in results):
            raise ValueError("draw needs all 14 official slots; None is distinct from cancellation '*'")
        object.__setattr__(self, "results", results)
        for name in ("rj9_cents", "sfc_first_cents", "sfc_second_cents"):
            if (amount := getattr(self, name)) is not None:
                object.__setattr__(self, name, _integer(amount, name))


@dataclass(frozen=True)
class Settlement:
    product: str
    unit_id: np.int64
    scope: str
    sales_day: date
    decision_at: datetime
    status: str
    outcome: bool | None
    stake_cents: int
    gross_cents: int | None
    event: str | None = None
    true_quote: bool | None = None
    quoted_gross_cents: int | None = None
    zc_game: str | None = None
    golden_issue: bool = False
    budget_cents: int | None = None
    paid_units: int = 0
    winning_units: tuple[tuple[str, int], ...] = ()
    evidence_id: str | None = None

    @property
    def net_cents(self) -> int | None:
        return None if self.gross_cents is None else self.gross_cents - self.stake_cents

    @property
    def future_rollover_used(self) -> bool:
        # 接口只吃本期比赛结果和本期官方单注奖金，无开奖或奖池字段可回流决策。
        return False


def _match(leg: Leg, result: MatchResult | None, decision: datetime, as_of: datetime) -> MatchResult | None:
    if result is not None:
        if result.fixture_id != leg.fixture_id:
            raise ValueError("result belongs to a different fixture")
        if result.available_at <= decision:
            raise ValueError("ticket result was already known before decision")
        if result.available_at <= as_of:
            return result
    return None


def _quoted_gross(stake: int, prices: tuple[Decimal, ...]) -> int | None:
    # 未提供庄家取整证据时只接受整分值，不能静默按自己的规则四舍五入。
    amount = stake * prod(map(Fraction, prices))
    return amount.numerator if amount.denominator == 1 else None


def _visible_cash(cash: OfficialTicketCash | None, ticket_id: np.int64, decision: datetime,
                  as_of: datetime) -> OfficialTicketCash | None:
    if cash is None:
        return None
    if cash.ticket_id != ticket_id or cash.available_at <= decision:
        raise ValueError("official gross must bind this ticket and postdate freeze")
    return cash if cash.available_at <= as_of else None


def _official_amount(cash: OfficialTicketCash, state: str, stake: int) -> int:
    if cash.outcome != state:
        raise ValueError("official outcome conflicts with the completed ticket")
    expected = {"lost": 0, "void": stake}.get(state)
    if ((expected is not None and cash.gross_cents != expected)
            or (state == "won" and cash.gross_cents <= 0)):
        raise ValueError("official gross conflicts with the ticket outcome")
    return cash.gross_cents


def settle_ww(*, ticket_id: int, season: str, leg: Leg, result: MatchResult | None,
              stake_cents: int, decision_at: datetime, as_of: datetime,
              cash: OfficialTicketCash | None = None) -> Settlement:
    """胜/双平独立判断；估价不用于实付，取消不默认退款。"""
    from v4.products.policy import settle_ww_pick

    if leg.option not in WW_OPTIONS or leg.goal_line != 0:
        raise ValueError("unsupported WW option")
    decision, reading, day = _dates(decision_at, as_of)
    stake = _integer(stake_cents, "stake_cents", minimum=1)
    prices = leg.true_prices(decision)
    current = _match(leg, result, decision, reading)
    event = "win" if leg.option.startswith("win") else "double_draw"
    ticket_id = _id(ticket_id)
    base = (WW, ticket_id, _scope(season), day, decision)
    cash = _visible_cash(cash, ticket_id, decision, reading)
    evidence = dict(event=event, true_quote=bool(prices))
    if current is None:
        return Settlement(*base, "PENDING_RESULT", None, stake, None, **evidence)
    if cash is not None:
        if cash.available_at < current.available_at:
            raise ValueError("official cash precedes the known match result")
        evidence["evidence_id"] = cash.receipt_id
    if current.cancelled:
        gross = _official_amount(cash, "void", stake) if cash is not None else None
        return Settlement(*base, "VOID", None, stake, gross, **evidence)
    # 仅复用现役分类，忽略它的浮点 pnl_u；没有真价也可核实胜/双平命中。
    hit = settle_ww_pick({"option": leg.option, "display_odds": float("nan")},
                         current.score_90)["result"] == "won"
    if cash is not None:
        gross = _official_amount(cash, "won" if hit else "lost", stake)
    else:
        gross = (_quoted_gross(stake, prices) if prices else None) if hit else 0
    return Settlement(*base, "SETTLED" if gross is not None else "PENDING_CASH", hit,
                      stake, gross, **evidence)


def settle_jc(*, ticket_id: int, season: str, legs: tuple[Leg, Leg],
              results: tuple[MatchResult | None, MatchResult | None],
              decision_at: datetime, as_of: datetime, cash: OfficialTicketCash | None = None) -> Settlement:
    """固定 ¥1000 整票；开奖回执的实付优先，真实报价乘积只是诊断。"""
    from v4.products.policy import settle_jc_ticket

    ticket_id = _id(ticket_id)
    decision, reading, day = _dates(decision_at, as_of)
    if len(legs) != 2 or len(results) != 2 or legs[0].fixture_id == legs[1].fixture_id:
        raise ValueError("JC requires exactly two distinct fixture legs and corresponding results")
    for leg in legs:
        if (leg.option not in JC_OPTIONS or type(leg.goal_line) is bool
                or not isinstance(leg.goal_line, Integral)
                or leg.goal_line not in ((0,) if leg.option.startswith("had_") else (-1, 1))):
            raise ValueError("unsupported JC leg option or line")
    prices = tuple(leg.true_prices(decision) for leg in legs)
    current = [_match(leg, result, decision, reading) for leg, result in zip(legs, results)]
    cash = _visible_cash(cash, ticket_id, decision, reading)
    base = (JC, ticket_id, _scope(season), day, decision)
    fields = {"true_quote": all(prices)}
    if any(r is None for r in current):
        return Settlement(*base, "PENDING_RESULT", None, JC_STAKE_CENTS, None, **fields)
    if cash is not None and cash.available_at < max(r.available_at for r in current):
        raise ValueError("official cash precedes the known match results")
    if any(r.cancelled for r in current):
        if cash is None:
            return Settlement(*base, "PENDING_CASH", None, JC_STAKE_CENTS, None, **fields)
        # 取消后降串、退款等规则只接受官方整票结算，不自定腿倍率。
        state = cash.outcome
    else:
        state = settle_jc_ticket(
            {"combined_odds": float("nan"), "legs": [
                {"match_id": str(leg.fixture_id), "option": leg.option, "goal_line": leg.goal_line}
                for leg in legs
            ]},
            {str(r.fixture_id): r.score_90 for r in current},
        )["result"]
        if state == "won" and all(len(p) == 1 for p in prices):
            fields["quoted_gross_cents"] = _quoted_gross(JC_STAKE_CENTS, (prices[0][0], prices[1][0]))
    if cash is not None:
        gross = _official_amount(cash, state, JC_STAKE_CENTS)
        fields["evidence_id"] = cash.receipt_id
    else:
        gross = 0 if state == "lost" else None
    if state == "void":
        return Settlement(*base, "VOID", None, JC_STAKE_CENTS, gross, **fields)
    return Settlement(*base, "SETTLED" if gross is not None else "PENDING_CASH",
                      state == "won", JC_STAKE_CENTS, gross, **fields)


def settle_zc(*, issue_id: int, season: str, game: str, golden_issue: bool,
              frozen_at: datetime, sale_end_at: datetime, as_of: datetime, budget_cents: int,
              slips: Iterable[ZCSlip], draw: ZCDraw | None) -> Settlement:
    """独立按期按玩法结算；复式和倍数按实际购买注计，预算必须在截止前冻结。"""
    from v4.products.policy import settle_zc_issue

    if game not in ZC_GAMES or type(golden_issue) is not bool:
        raise ValueError("ZC requires registered game and explicit frozen golden-issue flag")
    issue = _id(issue_id)
    sale_end = utc_time(sale_end_at, "sale_end_at")
    cutoff = planned_cutoff("sale_end_minus_180m", sale_end_at=sale_end)
    frozen = utc_time(frozen_at, "frozen_at")
    if frozen > cutoff:
        raise ValueError("ticket and budget must be frozen by sale_end minus 180 minutes")
    decision, reading, day = _dates(cutoff, as_of)
    slips = tuple(slips)
    if (len(slips) > (4 if game == "rj9" else 1)
            or len({s.slip_id for s in slips}) != len(slips)
            or any(len(s.positions) != (9 if game == "rj9" else 14) for s in slips)):
        raise ValueError("slip layout or identity does not match the registered track")
    cap = _integer(budget_cents, "budget_cents", minimum=1)
    units = sum(s.paid_units for s in slips)
    stake = units * ZC_UNIT_CENTS
    if stake > cap:
        raise ValueError("actual stake exceeds the frozen issue budget")
    base = (ZC, issue, _scope(season), day, decision)
    fields = dict(zc_game=game, golden_issue=golden_issue, budget_cents=cap, paid_units=units)
    if draw is not None and (draw.issue_id != issue or draw.available_at <= sale_end):
        raise ValueError("draw evidence must come from this issue after sale closes")
    if not slips:
        return Settlement(*base, "NO_ACTION", None, 0, 0, **fields)
    if draw is None or draw.available_at > reading or None in draw.results:
        return Settlement(*base, "PENDING_RESULT", None, stake, None, **fields)

    wins: dict[str, int] = defaultdict(int)
    amounts = {"rj9": draw.rj9_cents, "first": draw.sfc_first_cents, "second": draw.sfc_second_cents}
    for slip in slips:
        if game == "rj9":
            rj9 = {"selected_indices": [p - 1 for p in slip.positions],
                   "slips": [{"selections": slip.selections}]}
            hit = settle_zc_issue(draw.results, rj9, None)
            wins["rj9"] += hit["rj9_hits"] * slip.multiple
        else:
            # 原算子按官方位置结算，不能使用输入票面的排列顺序。
            by_position = dict(zip(slip.positions, slip.selections))
            sfc = {"selections": [by_position[p] for p in range(1, 15)]}
            hit = settle_zc_issue(draw.results, None, sfc)
            wins["first"] += hit["sfc_first_hits"] * slip.multiple
            wins["second"] += hit["sfc_second_hits"] * slip.multiple

    # 缺中奖奖级不能当 0；官方 0 也不证明反事实试验有可核对的单注奖。
    gross = None if any(n and not amounts[k] for k, n in wins.items()) else sum(
        n * amounts[k] for k, n in wins.items() if n
    )
    return Settlement(*base, "SETTLED" if gross is not None else "PENDING_CASH",
                      bool(sum(wins.values())), stake, gross, winning_units=tuple(wins.items()),
                      evidence_id=draw.receipt_id, **fields)


def _return_stats(selected: list[Settlement]) -> dict:
    daily: dict[date, int] = defaultdict(int)
    for row in selected:
        if row.net_cents is not None:
            daily[row.sales_day] += row.net_cents
    known = sum(daily.values())
    complete = bool(selected) and all(r.net_cents is not None for r in selected)
    equity = peak = drawdown = 0
    for day in sorted(daily):
        equity += daily[day]
        peak = max(equity, peak)
        drawdown = max(drawdown, peak - equity)
    return dict(net_return_cents=known if complete else None, known_cash_subtotal_cents=known,
                daily_max_drawdown_cents=drawdown if complete else None,
                missing_cash=sum(r.net_cents is None for r in selected),
                stake_cents=sum(r.stake_cents for r in selected))


def _hit_stats(rows: list[Settlement]) -> dict:
    outcomes = [r for r in rows if r.outcome is not None]
    won = [r for r in outcomes if r.outcome]
    active_days, win_days = {r.sales_day for r in outcomes}, {r.sales_day for r in won}
    return dict(wins=len(won), settled_valid=len(outcomes),
                hit_rate=len(won) / len(outcomes) if outcomes else None,
                winning_active_day_rate=len(win_days) / len(active_days) if active_days else None,
                winning_active_day_denominator=len(active_days))


def summarize_tickets(receipts: Iterable[Settlement], *, product: str, scope: str = "DEV",
                      zc_game: str | None = None) -> dict:
    """每线独立主尺；只读压力切面不得混入 Dev。空回报和未知现金不是零收益。

    期级共同全集由调用方在决策前冻结并逐期传入，包括已知的 NO_ACTION；
    本汇总不推断漏传期次，也绝不把漏传当显式轮空供晋级。
    """
    rows = list(receipts)
    if (product not in (WW, JC, ZC) or scope not in {"DEV", "STRESS_ONLY"}
            or (zc_game not in ZC_GAMES if product == ZC else zc_game is not None)):
        raise ValueError("unknown evaluation lane, scope or ZC game")
    if (any(r.product != product or r.scope != scope or r.zc_game != zc_game for r in rows)
            or len({r.unit_id for r in rows}) != len(rows)):
        raise ValueError("cannot mix lanes, scopes or duplicate ticket/issue IDs")
    selected = [r for r in rows if r.status != "NO_ACTION"]
    stats = _return_stats(selected)
    common = dict(product=product, scope=scope, selected=len(selected),
                  pending_results=sum(r.status == "PENDING_RESULT" for r in selected),
                  voids=sum(r.status == "VOID" for r in selected))
    if product == WW:
        return {**common, "priority": ("hit_rate", "winning_active_day_rate"),
                "primary": _hit_stats(selected), "by_event": {
                    e: _hit_stats([r for r in selected if r.event == e]) for e in ("win", "double_draw")
                }, "true_price_count": sum(r.true_quote is True for r in selected),
                "audit_only_cash": stats}
    if product == JC:
        return {**common, "priority": ("returns", "stability"),
                "primary": {key: stats[key] for key in ("net_return_cents", "daily_max_drawdown_cents")},
                "cash_receipt": stats, "diagnostics": _hit_stats(selected)}
    golden = sorted((r for r in rows if r.golden_issue), key=lambda r: (r.decision_at, r.unit_id))
    issued = [r for r in golden if r.status != "NO_ACTION"]
    hit_stats = _hit_stats(issued)
    longest = run = 0
    for r in golden:
        run = 0 if r.outcome is True else run + 1
        longest = max(longest, run)
    # 未开奖号不是落败；有未知期时不认证一条最终最长连不中。
    pending = any(r.status == "PENDING_RESULT" for r in issued)
    return {**common, "zc_game": zc_game, "priority": ("golden_issue_hit_rate", "stability", "cost"),
            "future_rollover_used": False,
            "primary": dict(golden_issue_hit_rate=hit_stats["hit_rate"],
                            longest_no_win_issue_streak=longest if golden and not pending else None,
                            golden_stake_per_winning_issue_cents=(
                                sum(r.stake_cents for r in issued) / hit_stats["wins"]
                                if hit_stats["wins"] and not pending else None)),
            "legal_golden_issues": len(golden), "settled_golden_issues": hit_stats["settled_valid"],
            "winning_golden_issues": hit_stats["wins"], "cash_receipt": stats}
