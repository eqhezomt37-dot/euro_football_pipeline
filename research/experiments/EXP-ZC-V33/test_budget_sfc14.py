"""任14预算敏感性账本的纯函数边界测试。"""
from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXP_DIR))

import budget_sfc14 as study
from model.pipelines import predict_addons as z


def test_score_ticket_separates_14_13_and_no_prize():
    full = {"selections": [["3"] for _ in range(14)]}
    assert study.score_ticket(["3"] * 14, full)["hit_14"] == 1
    assert study.score_ticket(["3"] * 13 + ["0"], full)["only_13"] == 1
    assert study.score_ticket(["3"] * 12 + ["0", "0"], full)["black"] == 1
    assert study.score_ticket(["3"] * 13 + [""], full)["black"] == 0


def test_production_solver_obeys_yuan_caps_and_budget_order():
    probs = [(0.62, 0.23, 0.15)] * 14
    plans = [z.solve_sfc14_rect1(probs, budget_yuan=b) for b in study.BUDGETS]
    assert all(p is not None and p["stake_yuan"] <= b for p, b in zip(plans, study.BUDGETS))
    assert [p["p_pred"] for p in plans] == sorted(p["p_pred"] for p in plans)


def test_summary_and_hit_delta_use_same_issue_keys():
    baseline = [
        {"draw_num": "24001", "selected": 1, "hit_14": 1, "only_13": 0, "any_prize": 1,
         "black": 0, "stake_yuan": 4096},
        {"draw_num": "24002", "selected": 1, "hit_14": 0, "only_13": 0, "any_prize": 0,
         "black": 1, "stake_yuan": 4096},
    ]
    revised = [
        {**baseline[0], "budget_yuan": 4374, "hit_14": 0, "only_13": 1, "any_prize": 1,
         "black": 0, "stake_yuan": 4374},
        {**baseline[1], "budget_yuan": 4374, "hit_14": 1, "only_13": 0, "any_prize": 1,
         "black": 0, "stake_yuan": 4374},
    ]
    assert study.summarize(revised)["longest_black"] == 0
    assert study.compare_hits(revised, baseline) == {"new_any": 1, "lost_any": 0, "new_first": 1, "lost_first": 1}


def test_two_ticket_pair_is_mutually_exclusive_and_within_equal_caps():
    probs = [(0.55, 0.30, 0.15)] * 14
    first, second, hard_match = study.build_pair(probs, budget_yuan=4096)
    assert first["stake_yuan"] <= 2048
    assert second["stake_yuan"] <= 2048
    assert first["selections"][hard_match] != second["selections"][hard_match]
    assert first["selections"][hard_match] == ["3"]
    assert second["selections"][hard_match] == ["1"]


def test_fixed_pick_rejects_outcome_outside_top_two():
    probs = [(0.70, 0.20, 0.10)] * 14
    try:
        study.solve_fixed_pick(probs, fixed_match=0, fixed_outcome="0")
    except ValueError as exc:
        assert "首选或次选" in str(exc)
    else:
        raise AssertionError("第三选不应通过固定结果校验")


def test_any13_dp_matches_exhaustive_small_sample():
    probs = [
        (0.51, 0.31, 0.18), (0.43, 0.39, 0.18), (0.70, 0.20, 0.10),
        (0.38, 0.34, 0.28), (0.62, 0.25, 0.13),
    ]
    budget = 40
    expected = 0.0
    for sizes in product((1, 2, 3), repeat=len(probs)):
        bets = 1
        all_prob = any_prob = 1.0
        for p, k in zip(probs, sizes):
            bets *= k
            if bets * 2 > budget:
                break
            q = sum(sorted(p, reverse=True)[:k])
            all_prob, any_prob = all_prob * q, any_prob * q + all_prob * (1.0 - q)
        else:
            expected = max(expected, any_prob)
    plan = study._solve_at_least_n_minus_1(probs, budget)
    assert plan["stake_yuan"] <= budget
    assert abs(plan["p_pred_any13"] - expected) < 1e-12


def test_any13_solver_enforces_fourteen_complete_probabilities():
    assert study.solve_sfc14_any13([(0.6, 0.3, 0.1)] * 13) is None
    assert study.solve_sfc14_any13([None] + [(0.6, 0.3, 0.1)] * 13) is None


def test_ticket_hit_probability_uses_same_at_least_13_definition():
    probs = [(0.7, 0.2, 0.1), (0.5, 0.3, 0.2)]
    plan = {"selections": [["3"], ["3"]]}
    assert study.ticket_hit_probs(probs, plan) == (0.35, 0.85)
