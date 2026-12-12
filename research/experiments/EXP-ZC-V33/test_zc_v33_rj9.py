"""EXP-ZC-V33 核心引擎单元测试：零泄漏滚存、自稀释账本、取消场倍增与 T3/T4 票池单调性。"""
from __future__ import annotations

import os
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import sys
from pathlib import Path

import numpy as np
import pytest

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import zc_engine as eng


def test_known_rollover_blocks_same_day_and_future_draw():
    issues = [
        {"draw_num": "24001", "draw_time": "2024-01-05 20:00:00", "sale_end_time": "2024-01-04 22:00:00", "sfc_pool_balance": 1_000_000.0},
        # 24002 截售日在 24001 开奖日当天 -> 不可见 24001 滚存
        {"draw_num": "24002", "draw_time": "2024-01-08 20:00:00", "sale_end_time": "2024-01-05 22:00:00", "sfc_pool_balance": 5_000_000.0},
        # 24003 截售日在 24001 之后、但在 24002 开奖前 -> 只能看到 24001
        {"draw_num": "24003", "draw_time": "2024-01-10 20:00:00", "sale_end_time": "2024-01-07 22:00:00", "sfc_pool_balance": 0.0},
        # 24004 截售日在 24002 开奖日之后 -> 可看到 24002
        {"draw_num": "24004", "draw_time": "2024-01-12 20:00:00", "sale_end_time": "2024-01-09 22:00:00", "sfc_pool_balance": 0.0},
    ]
    known = eng.build_known_rollover_map(issues)
    assert known["24002"]["known_pool_yuan"] == 0.0
    assert known["24003"]["known_pool_yuan"] == 1_000_000.0
    assert known["24003"]["source_draw_num"] == "24001"
    assert known["24004"]["known_pool_yuan"] == 5_000_000.0
    assert known["24004"]["source_draw_num"] == "24002"


def test_self_diluted_rj9_accounting_and_cancel_multiplier():
    # 取消场 "*" 选中 2 个选项 -> 中奖注数翻倍为 2 注
    results = ["3", "1", "0", "3", "3", "1", "0", "3", "*"]
    selections = [["3"], ["1"], ["0"], ["3"], ["3"], ["1"], ["0"], ["3"], ["3", "1"]]
    hits, miss = eng.count9(results, selections)
    assert hits == 2 and miss == 0

    # 原始公告中奖 8 注、单注 10,000 元 -> 总奖池 80,000 元
    # 我方新增 2 注后，自稀释单注 = 80,000 / (8 + 2) = 8,000 元 -> 实收 16,000 元
    issue = {
        "draw_num": "25001",
        "draw_time": "2025-03-01",
        "rj9_count": 8,
        "rj9_amount": 10_000.0,
        "rj9_sale_amount": 125_000.0,
        "prize_list_json": "[]",
        "raw_json": "{}",
    }
    res = eng.settle_dual_ledger_issue(issue, stake_yuan=2048.0, rj9_hits=2)
    assert res["shadow_payout_yuan"] == pytest.approx(20_000.0)
    assert res["diluted_payout_yuan"] == pytest.approx(16_000.0)
    assert res["diluted_net_yuan"] == pytest.approx(16_000.0 - 2048.0)


def test_t3_and_t4_dominate_rect9_theory_hit_prob():
    rng = np.random.default_rng(42)
    raw = rng.uniform(0.15, 0.85, size=(14, 3))
    probs = raw / raw.sum(axis=1, keepdims=True)
    matches = [{"match_num": i + 1, "probabilities": tuple(map(float, probs[i]))} for i in range(14)]

    rect = eng.solve9_rect(matches, budget_yuan=512)
    assert rect is not None
    t3 = eng.solve9_top_m(matches, budget_yuan=512, selected_indices=rect["selected_indices"], target_tickets=rect["tickets_count"])
    t4 = eng.solve9_two_group_swap(matches, budget_yuan=512)
    assert t3 is not None and t4 is not None
    assert t3["h0"] >= rect["h0"] - 1e-12
    assert t4["h0"] >= rect["h0"] - 1e-12
