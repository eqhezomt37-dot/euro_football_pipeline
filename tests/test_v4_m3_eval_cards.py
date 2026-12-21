"""纯合成反例，验证产品结算边界及 Dev/暴露季隔离。"""
import json

import numpy as np
import pytest

from v4.legacy.m3_eval_cards import DEV_SEASONS, _normalize, build_eval_card, render_eval_card


def row(idx, *, season="2022-23", day="2023-04-02", outcome=True, score=0.7,
        baseline=None, candidate=None, domain="big5", competition="league"):
    default = {"selected": True, "payoff": 1.0 if outcome else -1.0, "score": score, "probability": score}
    return {
        "unit_id": np.uint32((1 << 31) + idx), "opportunity_id": f"case-{idx}",
        "sales_day": day, "season": season, "domain": domain, "competition": competition,
        "prediction_target": int(bool(outcome)), "outcome": outcome, "event": "win",
        "baseline": {**default, **(baseline or {})}, "candidate": {**default, **(candidate or {})},
    }


def four_seasons():
    return [
        row(i, season=season, day=f"{season[:4]}-10-10",
            domain="big5" if i % 2 == 0 else "non_big5", competition="cup" if i % 2 == 0 else "league")
        for i, season in enumerate(DEV_SEASONS)
    ]


def test_render_and_slices_keep_distinct_cohorts():
    card = build_eval_card("big5_early", four_seasons(), top_k=2, accuracy_margin=0)
    assert card["clock"] == "early_1900"
    assert card["decision"] == {"status": "PASS", "reasons": []}
    assert card["dev"]["total"]["eligible"] == 4
    assert card["v34_comparison"]["seasons"] == list(DEV_SEASONS[1:])
    assert card["v34_comparison"]["total"]["eligible"] == 3
    assert set(card["dev"]["slices"]["domain"]) == {"big5", "non_big5"}
    assert set(card["dev"]["slices"]["competition"]) == {"cup", "league"}
    assert set(card["dev"]["slices"]["quarter"]) == {f"{s[:4]}-Q4" for s in DEV_SEASONS}
    assert card["stress"]["role"] == "exposed_stress_only"
    assert json.loads(render_eval_card(card)) == card
    markdown = render_eval_card(card, format="markdown")
    assert "big5_early" in markdown and "2026-27 仅暴露压测" in markdown
    assert "万能总分" not in markdown and "overall_score" not in render_eval_card(card)


@pytest.mark.parametrize("missing", ["unit_id", "sales_day", "domain", "competition", "outcome", "baseline"])
def test_missing_fields_fail_closed(missing):
    fixture = row(0)
    del fixture[missing]
    with pytest.raises(ValueError, match=missing):
        build_eval_card("big5_live", [fixture])


def test_missing_probability_and_nonfinite_payoff_fail_closed():
    fixture = row(0, candidate={"payoff": np.inf})
    del fixture["baseline"]["probability"]
    with pytest.raises(ValueError, match="probability"):
        build_eval_card("big5_live", [fixture])
    fixture["baseline"]["probability"] = 0.5
    with pytest.raises(ValueError, match="payoff"):
        build_eval_card("big5_live", [fixture])


def test_coverage_is_warning_not_automatic_rejection():
    records = four_seasons()
    extra = row(4, day="2022-10-10", candidate={"selected": False, "payoff": None})
    remaining = row(5, day="2022-10-10", baseline={"payoff": 0}, candidate={"payoff": 1})
    card = build_eval_card("big5_live", records + [extra, remaining], accuracy_margin=0)
    assert card["dev"]["total"]["coverage"] == {
        "candidate_over_baseline": 5 / 6, "watch_line": 0.90, "status": "WARN",
    }
    assert card["dev"]["seasons"]["2022-23"]["coverage"]["status"] == "WARN"
    assert card["decision"]["status"] == "PASS"


def test_open_season_changes_neither_dev_nor_decision():
    rows = four_seasons()
    pressure = row(8, season="2026-27", day="2026-10-10", outcome=False,
                   candidate={"selected": False, "payoff": None})
    baseline = build_eval_card("big5_live", rows, accuracy_margin=0)
    with_stress = build_eval_card("big5_live", [pressure, *rows], accuracy_margin=0)
    for key in ("dev", "v34_comparison", "decision"):
        assert with_stress[key] == baseline[key]
    assert with_stress["stress"]["total"]["eligible"] == 1
    assert with_stress["stress"]["selection_allowed"] is False
    assert with_stress["stress"]["eligible_for_decision"] is False


def test_higher_return_does_not_buy_higher_accuracy_or_drawdown():
    rows = four_seasons()
    lower_hit = row(10, day="2022-10-10", outcome=False, baseline={"selected": False, "payoff": None})
    rows[0]["candidate"]["payoff"] = 10
    card = build_eval_card("big5_live", rows + [lower_hit], accuracy_margin=0.3)
    assert card["dev"]["paired_ci"]["return"]["difference"] > 0
    assert card["decision"]["status"] == "REJECT"
    assert "ACCURACY_DECLINED" in card["decision"]["reasons"]

    rows[0]["candidate"]["payoff"] = -3
    rows[1]["candidate"]["payoff"] = 20
    card = build_eval_card("big5_live", rows, accuracy_margin=0)
    assert card["dev"]["paired_ci"]["return"]["difference"] > 0
    assert card["decision"] == {"status": "REJECT", "reasons": ["DAILY_DRAWDOWN_WORSENED"]}


def test_int64_ids_and_top_k_one_fixture_only():
    fixture = row(1)
    another_market = {**row(2), "unit_id": fixture["unit_id"], "outcome": False}
    assert _normalize(fixture, "big5_live")["unit_id"].dtype == np.dtype("int64")
    assert _normalize(fixture, "big5_live")["unit_id"] == (1 << 31) + 1
    card = build_eval_card("big5_live", [fixture, another_market], top_k=2)
    assert card["dev"]["total"]["candidate"]["top_k"]["status"] == "NOT_COMPARABLE_AT_K"
    with pytest.raises(ValueError, match="duplicate"):
        build_eval_card("big5_live", [fixture, fixture])


def test_pure_prediction_uses_binary_truth_not_unbeaten():
    fixtures = [row(1, score=.1), row(2, score=.9)]
    fixtures[0]["prediction_target"] = 0  # 走盘/不败，但预注册二元事件没有命中。
    metrics = build_eval_card("big5_live", fixtures, top_k=2)["dev"]["total"]["baseline"]
    assert metrics["brier"] == pytest.approx(.01)
    assert metrics["log_loss"] == pytest.approx(-np.log(.9))
    assert metrics["ic"] == pytest.approx(1)
    assert metrics["rank_ic"] == pytest.approx(1)
    assert metrics["top_k"]["unbeaten_rate"] == 1


def test_bootstrap_recomputes_per_arm_denominators_and_is_order_invariant():
    red = row(1, day="2023-04-03", candidate={"selected": True, "payoff": 1})
    loss = row(2, outcome=False, baseline={"selected": False, "payoff": None})
    shared = row(3)
    rows = [red, loss, shared]
    card = build_eval_card("big5_live", rows)
    ci = card["dev"]["paired_ci"]
    assert ci["accuracy"]["difference"] == pytest.approx(2 / 3 - 1.0)
    assert (ci["accuracy"]["ci_low"], ci["accuracy"]["ci_high"]) == (-0.5, 0.0)
    assert ci["accuracy"]["draws_used"] == 2000
    assert ci["seed"] == 42
    assert card == build_eval_card("big5_live", reversed(rows))


def test_undefined_draws_held_not_imputed_as_zero():
    only_a = row(0, candidate={"selected": False, "payoff": None}, baseline={"payoff": 0})
    only_b = row(1, day="2023-04-03", baseline={"selected": False, "payoff": None}, candidate={"payoff": 0})
    card = build_eval_card("big5_live", [only_a, only_b], accuracy_margin=0)
    interval = card["dev"]["paired_ci"]["accuracy"]
    assert interval["draws_undefined"] > 0
    assert interval["difference"] == 0
    assert "PAIRED_ACCURACY_CI_INCOMPLETE" in card["decision"]["reasons"]


def test_fresh_card_cannot_claim_numeric_lock_or_perfect_empty_accuracy():
    card = build_eval_card("big5_live", [])
    assert card["dev"]["total"]["baseline"]["unbeaten_rate"] is None
    assert card["dev"]["total"]["coverage"]["status"] == "INSUFFICIENT_EVIDENCE"
    assert card["decision"]["status"] == "HOLD"
    assert "B1_ACCURACY_MARGIN_NOT_LOCKED" in card["decision"]["reasons"]
    assert "DEV_SEASON_EVIDENCE_INCOMPLETE" in card["decision"]["reasons"]


def test_ww_split_and_push_denominator_not_big5():
    fixtures = [row(1), row(2, outcome=None, baseline={"payoff": 0}, candidate={"payoff": 0})]
    fixtures[1]["event"] = "double_draw"
    card = build_eval_card("ww_win_dd", fixtures)
    baseline = card["dev"]["total"]["baseline"]
    assert baseline["accuracy_denominator"] == baseline["settled_pushes"] == 1
    assert baseline["selected"] == 2 and baseline["hit_rate"] == 1.0
    assert {"win", "double_draw"} == set(card["dev"]["slices"]["event"])
    assert "brier" not in baseline


def test_jc_drawdown_is_whole_ticket_and_same_day_net():
    fixtures = [
        row(1, outcome=False, baseline={"stake": 1000, "payoff": -1000},
            candidate={"stake": 1000, "payoff": -1000}),
        row(2, baseline={"stake": 1000, "payoff": 800}, candidate={"stake": 1000, "payoff": 800}),
    ]
    card = build_eval_card("jc_big5_2x1", fixtures)
    baseline = card["dev"]["total"]["baseline"]
    assert baseline["daily_max_drawdown"] == 200
    assert baseline["ticket_net_return"] == -200
    assert baseline["stake"] == 2000 and baseline["ticket_hit_rate"] == .5
    fixtures[1]["opportunity_id"] = "other-leg"
    fixtures[1]["unit_id"] = fixtures[0]["unit_id"]
    with pytest.raises(ValueError, match="settlement unit"):
        build_eval_card("jc_big5_2x1", fixtures)


@pytest.mark.parametrize("game", ["rj9", "sfc14"])
def test_zc_independent_issue_level_and_clock(game):
    poor = row(1, outcome=False, baseline={"stake": 10, "payoff": -10},
               candidate={"stake": 10, "payoff": -10})
    good = row(2, baseline={"stake": 20, "payoff": 25}, candidate={"stake": 20, "payoff": 25})
    nongolden = row(3, baseline={"stake": 5, "payoff": 10}, candidate={"stake": 5, "payoff": 10})
    poor.update(zc_game=game, golden_issue=True)
    good.update(zc_game=game, golden_issue=True)
    nongolden.update(zc_game=game, golden_issue=False)
    card = build_eval_card("zc_leadgen", [poor, good, nongolden], zc_game=game)
    base = card["dev"]["total"]["baseline"]
    assert card["clock"] == "sale_end_minus_180m" and card["zc_game"] == game
    assert base["issue_hit_rate"] == .5 and base["golden_stake_per_winning_issue"] == 30
    assert base["selected_golden_issues"] == 2 and base["selected_non_golden_issues"] == 1
    assert base["longest_no_win_issue_streak"] == 1
    with pytest.raises(ValueError, match="zc_game"):
        build_eval_card("zc_leadgen", [poor, good])


def test_zc_cannot_silently_aggregate_other_track():
    fixture = row(0, baseline={"stake": 10}, candidate={"stake": 10})
    fixture.update(zc_game="rj9", golden_issue=True)
    with pytest.raises(ValueError, match="zc_game"):
        build_eval_card("zc_leadgen", [fixture], zc_game="sfc14")


def test_probability_optional_but_not_mixed_denominator():
    a = row(1, baseline={"probability": None}, candidate={"probability": None})
    b = row(2, outcome=False, score=.2, baseline={"probability": None})
    with pytest.raises(ValueError, match="whole comparison scope"):
        build_eval_card("big5_live", [a, b])
    b["candidate"]["probability"] = None
    block = build_eval_card("big5_live", [a, b])["dev"]["total"]["candidate"]
    assert block["brier"] is None and block["log_loss"] is None
    assert block["probability_status"] == "NOT_PROVIDED" and block["ic"] == pytest.approx(1)


def test_id_above_signed_int64_rejected_before_cast():
    fixture = row(1)
    fixture["unit_id"] = np.uint64(1 << 63)
    with pytest.raises(ValueError, match="int64"):
        build_eval_card("big5_live", [fixture])


def test_ww_active_day_rate_excludes_push_only_and_rotation():
    won = row(20, day="2023-01-01")
    lost = row(21, day="2023-01-02", outcome=False)
    pushed = row(22, day="2023-01-03", outcome=None, baseline={"payoff": 0}, candidate={"payoff": 0})
    rotated = row(23, day="2023-01-04", baseline={"selected": False, "payoff": None},
                  candidate={"selected": False, "payoff": None})
    m = build_eval_card("ww_win_dd", [won, lost, pushed, rotated])["dev"]["total"]["candidate"]
    assert m["winning_active_day_rate"] == .5
    assert m["winning_active_days"] == 1
    assert m["winning_active_day_denominator"] == 2
    assert m["push_only_days"] == m["no_selection_days"] == 1


def test_ww_day_stability_gate_uses_native_rate_not_daily_drawdown():
    # 两臂有效单均 2 红 1 黑，日回撤均为零，但候选的命中都挤在同一天。
    off = {"selected": False, "payoff": None}
    fixtures = [
        row(30, day="2023-01-01", candidate=off),
        row(31, day="2023-01-02", baseline={"payoff": 2}, candidate={"payoff": 2}),
        row(32, day="2023-01-02", baseline=off),
        row(33, day="2023-01-01", outcome=False, baseline={"payoff": 0}, candidate={"payoff": 0}),
    ]
    card = build_eval_card("ww_win_dd", fixtures, accuracy_margin=0)
    a, b = (card["dev"]["total"][arm] for arm in ("baseline", "candidate"))
    assert a["hit_rate"] == b["hit_rate"] == 2 / 3
    assert a["daily_max_drawdown"] == b["daily_max_drawdown"] == 0
    assert a["winning_active_day_rate"] == 1 and b["winning_active_day_rate"] == .5
    assert card["stability_metric"] == "winning_active_day_rate"
    assert card["decision"] == {"status": "REJECT", "reasons": ["WW_WINNING_ACTIVE_DAY_RATE_DECLINED"]}


def test_zc_streak_counts_unselected_legal_golden_issues_and_checks_stability():
    won = {"stake": 10, "payoff": 20}
    lost = {"stake": 10, "payoff": -10}
    off = {"selected": False, "payoff": None}
    fixture_rows = [
        row(40, day="2023-01-01", baseline=won, candidate=won),
        row(41, day="2023-01-02", baseline=won, candidate=off),
        row(42, day="2023-01-03", baseline=won, candidate=won),  # 非黄金中奖不得重置。
        row(43, day="2023-01-04", outcome=False, baseline=lost, candidate=off),
        row(44, day="2023-01-05", baseline=won, candidate=off),
        row(45, day="2023-01-06", baseline=won, candidate=won),
    ]
    for r in fixture_rows:
        r.update(zc_game="rj9", golden_issue=r["opportunity_id"] != "case-42")
    card = build_eval_card("zc_leadgen", fixture_rows, zc_game="rj9", accuracy_margin=0)
    a, b = (card["dev"]["total"][arm] for arm in ("baseline", "candidate"))
    assert a["longest_no_win_issue_streak"] == 1 and b["longest_no_win_issue_streak"] == 3
    assert b["issue_hit_rate"] > a["issue_hit_rate"]
    assert a["legal_golden_issues"] == b["legal_golden_issues"] == 5
    assert card["stability_metric"] == "longest_no_win_issue_streak"
    assert card["decision"] == {"status": "REJECT", "reasons": ["ZC_NO_WIN_ISSUE_STREAK_WORSENED"]}


def test_jc_higher_payout_with_lower_ticket_hit_does_not_reject():
    paid = {"stake": 1000, "payoff": 100}
    off = {"selected": False, "payoff": None}
    fixtures = []
    for i, season in enumerate(DEV_SEASONS):
        day = f"{season[:4]}-10-01"
        fixtures += [
            row(50 + 3 * i, season=season, day=day, baseline=paid, candidate=off),
            row(51 + 3 * i, season=season, day=day, baseline=off, candidate={"stake": 1000, "payoff": 1500}),
            row(52 + 3 * i, season=season, day=day, outcome=False, baseline=off,
                candidate={"stake": 1000, "payoff": -1000}),
        ]
    card = build_eval_card("jc_big5_2x1", fixtures)
    assert card["dev"]["total"]["candidate"]["ticket_hit_rate"] == .5
    assert card["dev"]["paired_ci"]["accuracy"]["difference"] == -.5
    assert card["dev"]["paired_ci"]["return"]["difference"] == 1600
    assert card["accuracy_role"] == "diagnostic_only"
    assert card["decision"] == {"status": "PASS", "reasons": []}


def test_jc_no_ticket_in_a_draw_makes_hit_ci_undefined_but_net_return_known():
    paid = {"stake": 1000, "payoff": 100}
    off = {"selected": False, "payoff": None}
    fixtures = [
        row(70 + i, season=s, day=f"{s[:4]}-09-10", baseline=paid,
            candidate=off if i else {"stake": 1000, "payoff": 1000})
        for i, s in enumerate(DEV_SEASONS)
    ]
    card = build_eval_card("jc_big5_2x1", fixtures)
    assert card["dev"]["paired_ci"]["accuracy"]["draws_undefined"] > 0
    assert card["dev"]["paired_ci"]["return"]["draws_undefined"] == 0
    assert card["decision"]["status"] == "PASS"
    fixtures[0]["candidate"]["payoff"] = 200
    card = build_eval_card("jc_big5_2x1", fixtures)
    assert card["decision"] == {"status": "REJECT", "reasons": ["JC_NET_TICKET_RETURN_DECLINED"]}


def test_jc_requires_actual_payoff_and_dev_evidence_not_hit_margin():
    fixture = row(80, baseline={"stake": 1000}, candidate={"stake": 1000})
    card = build_eval_card("jc_big5_2x1", [fixture])
    assert card["decision"] == {"status": "HOLD", "reasons": [
        "DEV_SEASON_EVIDENCE_INCOMPLETE", "PAIRED_NET_RETURN_EVIDENCE_INCOMPLETE",
    ]}
    fixture["candidate"]["payoff"] = None
    with pytest.raises(ValueError, match="payoff"):
        build_eval_card("jc_big5_2x1", [fixture])


def test_jc_requires_settled_b1_tickets_but_candidate_abstention_is_known():
    paid = {"stake": 1000, "payoff": 100}
    off = {"selected": False, "payoff": None}
    fixtures = [
        row(90 + i, season=s, day=f"{s[:4]}-09-10", baseline=off, candidate=paid)
        for i, s in enumerate(DEV_SEASONS)
    ]
    card = build_eval_card("jc_big5_2x1", fixtures)
    assert card["decision"] == {"status": "HOLD", "reasons": ["JC_B1_SETTLED_TICKET_EVIDENCE_INCOMPLETE"]}
    for fixture in fixtures:
        fixture["outcome"] = False
        fixture["baseline"] = {"selected": True, "payoff": -1000, "stake": 1000}
        fixture["candidate"] = off
    card = build_eval_card("jc_big5_2x1", fixtures)
    assert card["decision"] == {"status": "PASS", "reasons": []}
    assert card["dev"]["total"]["coverage"]["status"] == "WARN"
    assert card["dev"]["paired_ci"]["accuracy"]["difference"] is None
    assert card["dev"]["paired_ci"]["return"]["difference"] == 4000
