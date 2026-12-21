from datetime import datetime, timedelta, timezone
from decimal import Decimal

import numpy as np
import pytest

from v4.legacy.m3_10_real_ticket_contract import (
    JC, WW, ZC, Leg, MatchResult, OfficialTicketCash, Quote, ZCDraw, ZCSlip,
    settle_jc, settle_ww, settle_zc, summarize_tickets,
)

UTC = timezone.utc
T = datetime(2025, 10, 4, 11, tzinfo=UTC)
RESULT = T + timedelta(hours=5)
AS_OF = T + timedelta(days=1)
BIG = 2**32 - 3
ISSUE = 2**53 + 17
DEV = "2025-26"


def _quote(fid, option, odds="1.725", *, at=T, basis="observed"):
    return Quote(f"quote-{fid}-{option}", fid, option, Decimal(odds), at, basis)


def _ww(ticket=BIG, option="win_home", score=(2, 0), quote=None, **overrides):
    args = dict(ticket_id=ticket, season=DEV, leg=Leg(BIG, option, quotes=(quote,) if quote else ()),
                result=MatchResult(BIG, RESULT, score), stake_cents=1_000, decision_at=T, as_of=AS_OF)
    return settle_ww(**(args | overrides))


def _legs():
    return (Leg(BIG, "had_h", quotes=(_quote(BIG, "had_h", "1.25"),)),
            Leg(BIG + 1, "hhad_a", -1, (_quote(BIG + 1, "hhad_a", "1.8"),)))


def _results(at=RESULT):
    return (MatchResult(BIG, at, (2, 0)), MatchResult(BIG + 1, at, (1, 1)))


def _jc(ticket=ISSUE, **overrides):
    args = dict(ticket_id=ticket, season=DEV, legs=_legs(), results=_results(),
                decision_at=T, as_of=AS_OF)
    return settle_jc(**(args | overrides))


def _cash(amount, outcome="won", *, ticket=ISSUE, at=AS_OF):
    return OfficialTicketCash(ticket, "published-ticket-cash", at, outcome, amount)


def _draw(*, issue=ISSUE, results=("3",) * 14, at=RESULT, **prizes):
    return ZCDraw(issue, "official-draw", at, results, **prizes)


def _zc(*, issue=ISSUE, game="rj9", slips=None, draw=None, **overrides):
    n = 9 if game == "rj9" else 14
    if slips is None:
        slips = (ZCSlip(ISSUE + 1, tuple(range(1, n + 1)), (("3",),) * n),)
    args = dict(issue_id=issue, season=DEV, game=game, golden_issue=True, frozen_at=T,
                sale_end_at=T + timedelta(hours=3), as_of=AS_OF, budget_cents=2_000,
                slips=slips, draw=draw)
    return settle_zc(**(args | overrides))


@pytest.mark.parametrize(("option", "score", "won"), [
    ("win_home", (1, 0), True), ("win_away", (0, 2), True),
    ("win_home", (1, 1), False), ("dd_home", (1, 1), True),
    ("dd_home", (2, 1), True), ("dd_home", (3, 1), False),
    ("dd_away", (0, 1), True), ("dd_away", (1, 0), False),
])
def test_ww_independent_90minute_win_or_double_draw(option, score, won):
    row = _ww(option=option, score=score, quote=_quote(BIG, option))
    assert row.outcome is won
    assert row.net_cents == (725 if won else -1000)
    assert isinstance(row.unit_id, np.int64) and row.unit_id == BIG


def test_ww_estimate_and_void_are_not_fake_cash_or_hits():
    win = _ww(option="dd_away", score=(0, 0), quote=_quote(BIG, "dd_away", basis="estimated"))
    void = _ww(ticket=BIG + 1, result=MatchResult(BIG, RESULT, cancelled=True))
    lose = _ww(ticket=BIG + 2, score=(0, 1))
    assert win.status == "PENDING_CASH" and win.outcome is True and win.net_cents is None
    assert void.status == "VOID" and void.net_cents is None and void.outcome is None
    card = summarize_tickets([win, void, lose], product=WW)
    assert card["primary"]["hit_rate"] == 0.5
    assert card["by_event"]["win"]["hit_rate"] == 0
    assert card["by_event"]["double_draw"]["hit_rate"] == 1
    assert card["primary"]["winning_active_day_denominator"] == 1
    assert card["voids"] == 1 and card["audit_only_cash"]["net_return_cents"] is None


def test_ww_rejects_future_prices_and_defers_future_result():
    with pytest.raises(ValueError, match="future quote"):
        _ww(quote=_quote(BIG, "win_home", at=RESULT))
    with pytest.raises(ValueError, match="bind"):
        _ww(quote=_quote(BIG + 1, "win_home"))
    with pytest.raises(ValueError, match="already known"):
        _ww(result=MatchResult(BIG, T, (1, 0)))
    row = _ww(as_of=RESULT - timedelta(seconds=1))
    assert row.status == "PENDING_RESULT" and row.outcome is None


def test_ww_cancellation_refund_needs_ticket_bound_official_cash():
    cancelled = MatchResult(BIG, RESULT, cancelled=True)
    refund = OfficialTicketCash(BIG, "official-refund", AS_OF, "void", 1000)
    assert _ww(result=cancelled, cash=refund).net_cents == 0
    assert _ww(result=cancelled, cash=refund, as_of=RESULT).net_cents is None
    unknown_rounding = _ww(quote=_quote(BIG, "win_home", "1.7256"))
    assert unknown_rounding.status == "PENDING_CASH"


def test_jc_published_gross_wins_over_real_quoted_diagnostic():
    row = _jc(cash=_cash(224_837))
    assert (row.quoted_gross_cents, row.gross_cents, row.net_cents) == (225_000, 224_837, 124_837)
    assert row.evidence_id == "published-ticket-cash"
    assert row.unit_id == ISSUE and isinstance(row.unit_id, np.int64)
    waiting = _jc()
    assert waiting.outcome is True and waiting.status == "PENDING_CASH" and waiting.net_cents is None


def test_jc_synthesized_double_draw_price_is_not_an_official_leg_price():
    direct = Leg(BIG, "double_draw", -1, (_quote(BIG, "double_draw"),))
    with pytest.raises(ValueError, match="underlying"):
        _jc(legs=(direct, _legs()[1]))
    split = Leg(BIG, "double_draw", -1, (_quote(BIG, "had_d"), _quote(BIG, "hhad_d")))
    row = _jc(legs=(split, _legs()[1]), results=(MatchResult(BIG, RESULT, (1, 0)), _results()[1]),
              cash=_cash(202_472))
    assert row.true_quote is True and row.quoted_gross_cents is None
    assert row.net_cents == 102_472


def test_jc_posted_cancellation_only_no_leg_substitution():
    partial = (MatchResult(BIG, RESULT, cancelled=True), _results()[1])
    assert _jc(results=partial).status == "PENDING_CASH"
    void = _jc(results=partial, cash=_cash(100_000, "void"))
    assert (void.status, void.outcome, void.net_cents) == ("VOID", None, 0)
    assert _jc(results=partial, cash=_cash(143_000)).net_cents == 43_000
    with pytest.raises(ValueError, match="gross conflicts"):
        _jc(results=partial, cash=_cash(100_001, "void"))


def test_jc_awaits_whole_ticket_uses_same_day_aggregate_and_ignores_hit_as_gate():
    bad = (MatchResult(BIG, RESULT, (0, 1)), _results()[1])
    assert _jc(results=(bad[0], None)).status == "PENDING_RESULT"
    won, lost = _jc(cash=_cash(238_400)), _jc(ISSUE + 1, results=bad)
    card = summarize_tickets([lost, won], product=JC)
    assert card["priority"] == ("returns", "stability")
    assert card["primary"] == {"net_return_cents": 38_400, "daily_max_drawdown_cents": 0}
    assert card["diagnostics"]["hit_rate"] == 0.5
    assert lost.stake_cents == 100_000 and lost.net_cents == -100_000
    assert summarize_tickets([_jc()], product=JC)["primary"]["net_return_cents"] is None


def test_jc_rejects_mismatched_payout_wrong_outcome_and_same_fixture():
    with pytest.raises(ValueError, match="bind"):
        _jc(cash=_cash(200_000, ticket=ISSUE + 1))
    with pytest.raises(ValueError, match="outcome conflicts"):
        _jc(cash=_cash(0, "lost"))
    with pytest.raises(ValueError, match="distinct"):
        _jc(legs=(_legs()[0], _legs()[0]))


def test_zc_rj9_cancellation_multipliers_exact_cash_and_variable_prize():
    canceled = ("*",) + ("3",) * 13
    s1 = ZCSlip(ISSUE + 3, tuple(range(1, 10)), (("3", "1"), ("3", "0")) + (("3",),) * 7, 2)
    s2 = ZCSlip(ISSUE + 4, tuple(range(2, 11)), (("3",),) * 9, 1)
    row = _zc(slips=(s1, s2), draw=_draw(results=canceled, rj9_cents=18_357))
    assert (row.paid_units, row.stake_cents, row.winning_units) == (9, 1_800, (("rj9", 5),))
    assert row.gross_cents == 91_785 and row.net_cents == 89_985
    same_hit = _zc(slips=(s1, s2), draw=_draw(results=canceled, rj9_cents=75_527))
    assert same_hit.outcome == row.outcome and same_hit.gross_cents == 377_635
    assert same_hit.stake_cents == row.stake_cents and not row.future_rollover_used
    assert row.unit_id == ISSUE and isinstance(row.unit_id, np.int64)


def test_zc_sfc14_cancellation_allows_first_and_second_tiers_on_same_slip():
    canceled = ("*",) + ("3",) * 13
    # 取消位有两选，第二位也两选；各产生两注一等与两注二等，再乘 3 倍。
    slip = ZCSlip(ISSUE + 2, tuple(range(14, 0, -1)), (("3",),) * 12 + (("3", "0"), ("3", "1")), 3)
    row = _zc(game="sfc14", slips=[slip], budget_cents=2_400,
              draw=_draw(results=canceled, sfc_first_cents=114_321, sfc_second_cents=7_659))
    assert row.winning_units == (("first", 6), ("second", 6))
    assert row.paid_units == 12 and row.gross_cents == 731_880
    waiting = _zc(game="sfc14", slips=[slip], budget_cents=2_400,
                  draw=_draw(results=canceled, sfc_first_cents=114_321))
    assert waiting.outcome is True and waiting.net_cents is None and waiting.status == "PENDING_CASH"


def test_zc_only_second_tier_does_not_require_first_prize():
    results = ("0",) + ("3",) * 13
    row = _zc(game="sfc14", draw=_draw(results=results, sfc_second_cents=25_413))
    assert row.winning_units == (("first", 0), ("second", 1)) and row.net_cents == 25_213


def test_zc_unknown_awards_not_zero_but_known_loss_does_not_need_award():
    pending = _zc(draw=_draw())
    assert pending.outcome is True and pending.gross_cents is None
    assert _zc(draw=_draw(rj9_cents=0)).gross_cents is None
    lost = _zc(draw=_draw(results=("0",) * 14))
    assert lost.outcome is False and lost.gross_cents == 0 and lost.net_cents == -200


def test_zc_no_future_draw_backfill_or_other_issue_prize():
    row = _zc(draw=_draw(rj9_cents=18_357), as_of=RESULT - timedelta(seconds=1))
    missing = _zc(draw=_draw(results=(None,) + ("3",) * 13, rj9_cents=18_357))
    for candidate in (row, missing):
        assert candidate.status == "PENDING_RESULT" and candidate.outcome is None
    with pytest.raises(ValueError, match="this issue"):
        _zc(draw=_draw(issue=ISSUE + 1, rj9_cents=18_357))


def test_zc_streak_uses_no_action_golden_issues_and_holds_on_unknown():
    loss = _zc(draw=_draw(results=("0",) * 14))
    no_action = _zc(issue=ISSUE + 1, slips=[])
    nongolden = _zc(issue=ISSUE + 2, slips=[], golden_issue=False)
    win = _zc(issue=ISSUE + 3, draw=_draw(issue=ISSUE + 3, rj9_cents=22_000))
    report = summarize_tickets([win, loss, nongolden, no_action], product=ZC, zc_game="rj9")
    assert report["primary"] == dict(golden_issue_hit_rate=.5,
                                     longest_no_win_issue_streak=2,
                                     golden_stake_per_winning_issue_cents=400)
    assert report["legal_golden_issues"] == 3 and not report["future_rollover_used"]
    unknown = _zc(issue=ISSUE + 4)
    report = summarize_tickets([win, unknown, loss], product=ZC, zc_game="rj9")
    assert report["primary"]["longest_no_win_issue_streak"] is None


def test_zc_budget_time_identity_and_play_are_frozen():
    with pytest.raises(ValueError, match="frozen issue budget"):
        _zc(budget_cents=199)
    with pytest.raises(ValueError, match="frozen by sale_end"):
        _zc(frozen_at=T + timedelta(seconds=1))
    with pytest.raises(ValueError, match="slip layout"):
        _zc(game="sfc14", slips=[ZCSlip(BIG, tuple(range(1, 10)), (("3",),) * 9)])
    with pytest.raises(ValueError, match="unique"):
        ZCSlip(BIG, tuple(range(1, 10)), (("3", "3"),) * 9)
    with pytest.raises(ValueError, match="int64"):
        _zc(issue=2**63)
    with pytest.raises(ValueError, match="duplicate ticket"):
        # 攻防合成：不能把两个相同实付票的记录当作两个独立期次。
        summarize_tickets([_zc(), _zc()], product=ZC, zc_game="rj9")


def test_result_and_scope_use_utc_and_stress_remains_readonly_separate():
    utc8 = timezone(timedelta(hours=8))
    stress = _ww(season="2026-27", decision_at=T.astimezone(utc8))
    assert stress.decision_at == T and stress.decision_at.tzinfo is UTC
    with pytest.raises(ValueError, match="cannot mix"):
        summarize_tickets([stress], product=WW)
    assert summarize_tickets([stress], product=WW, scope="STRESS_ONLY")["scope"] == "STRESS_ONLY"
    with pytest.raises(ValueError, match="timezone-aware"):
        _ww(decision_at=T.replace(tzinfo=None))
