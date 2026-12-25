"""全部输入都是合成的期档、冻结概率、校准参数与官方票款回执。"""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from bases.zc_parity import (
    FIVE, FrozenIssue, Slot, ZCDraw, predict_frozen_5f, reconcile, replay_p1, settle_plan,
)
from infrastructure.contracts import digest_json
from products.policy import ZCPolicy


T = datetime(2025, 10, 6, 13, tzinfo=timezone.utc)
F = 2**32 - 100
I = 2**31 + 25153
SZ = dict(med=[0.] * 5, mu=[0.] * 5, sd=[1.] * 5, theta=[1.] + [0.] * 18)


def issue(i=I):
    end = T + timedelta(days=i - I)
    rows = tuple(Slot(p, np.uint32(F+p), end - timedelta(hours=3),
                      (0., .1, .2, .3, .4), (.80, .12, .08)) for p in range(1, 15))
    return FrozenIssue(i, end, rows, "a" * 64, ((i-1, end - timedelta(days=1)),), official_season="2025-26")


def preds(f):
    return predict_frozen_5f(f, bundle=SZ, expected_parameters_sha256=digest_json(SZ))


def plan(f):
    return replay_p1(f, predictions=reversed(preds(f)), frozen_at=f.cutoff,
                     parameters_sha256=digest_json(SZ), policy=ZCPolicy(
        rj9_budget=4, sfc14_budget=4, rj9_top50_threshold=0., sfc14_top50_threshold=0.))


def settle(p, draw=None, **overrides):
    f = p.issue
    kw = dict(season="2025-26", as_of=f.sale_end_at + timedelta(days=1), draw=draw,
              official_roster=tuple(s.fixture_id for s in f.slots))
    return settle_plan(p, **{**kw, **overrides})


def official(f, **overrides):
    kw = dict(issue_id=f.issue_id, receipt_id="official-local", available_at=f.sale_end_at+
              timedelta(hours=6), results=("*",) * 14, rj9_cents=7623,
              sfc_first_cents=12345, sfc_second_cents=854)
    return ZCDraw(**{**kw, **overrides})


def test_export_and_frozen_calibration():
    f = issue()
    x = f.export()
    assert x["manifest"]["feature_cols"] == FIVE
    assert x["rows"][0]["fixture_id"] == F + 1
    assert x["sha256"] == replace(f, slots=tuple(reversed(f.slots))).export()["sha256"]
    assert x["sha256"] != replace(f, slots=(replace(f.slots[0], features=(1.,)*5), *f.slots[1:])).export()["sha256"]
    assert all(isinstance(s.fixture_id, np.int64) for s in f.slots)
    assert np.allclose(preds(f)[0][1], [.8, .12, .08], rtol=0., atol=1e-15)
    missing = replace(f, slots=(replace(f.slots[0], base_1x2=None), *f.slots[1:]))
    assert preds(missing)[0][1] is None
    with pytest.raises(ValueError, match="SHA"):
        predict_frozen_5f(f, bundle=SZ, expected_parameters_sha256="0"*64)


@pytest.mark.parametrize("patch", [
    {"future_rollover_allowed": True},
    {"feature_cols": FIVE[::-1]}, {"feature_cols": ("a",)*16},
    {"prior_results": ((I, T - timedelta(days=2)),)},
    {"prior_results": ((I + 1, T - timedelta(days=2)),)},
    {"prior_results": ((I - 1, T - timedelta(hours=2)),)},
])
def test_causal_decision_has_no_current_or_future_result(patch):
    with pytest.raises(ValueError):
        replace(issue(), **patch)


def test_k01_1_future_rollover_cannot_change_current_issue_input():
    # 直接加载被审计的研究引擎，目录名中的连字符不能用于普通导入。
    path = Path(__file__).resolve().parents[1] / "research/experiments/EXP-ZC-V33/zc_engine.py"
    spec = importlib.util.spec_from_file_location("v4_test_zc_engine", path)
    assert spec is not None and spec.loader is not None
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    issues = [
        {"draw_num": "601", "sale_end_time": "2026-01-09 20:00:00", "draw_time": "2026-01-10 21:00:00", "sfc_pool_balance": 100},
        {"draw_num": "602", "sale_end_time": "2026-01-10 20:00:00", "draw_time": "2026-01-11 21:00:00", "sfc_pool_balance": 200},
        {"draw_num": "603", "sale_end_time": "2026-01-12 20:00:00", "draw_time": "2026-01-13 21:00:00", "sfc_pool_balance": 300},
    ]
    changed = [dict(issue) for issue in issues]
    # 601 的开奖晚于 602 截售；事后注入其滚存变化，不得改变 602 可见信息。
    changed[0]["sfc_pool_balance"] = 9_999_999
    baseline_map = engine.build_known_rollover_map(issues)
    changed_map = engine.build_known_rollover_map(changed)
    assert baseline_map["602"]["source_draw_num"] is None
    assert baseline_map["602"] == changed_map["602"]
    assert engine.build_b0_features([], baseline_map["602"]["known_pool_yuan"]) == (
        engine.build_b0_features([], changed_map["602"]["known_pool_yuan"])
    )
    # 603 截售时 602 已开奖，确保时间边界不是全量丢弃历史滚存。
    assert changed_map["603"]["source_draw_num"] == "602"


def test_clock_roster_keyed_probabilities():
    f = issue()
    assert f.cutoff == T - timedelta(hours=3)
    with pytest.raises(ValueError, match="180m"):
        replace(f, slots=(replace(f.slots[0], available_at=f.cutoff+timedelta(microseconds=1)), *f.slots[1:]))
    with pytest.raises(ValueError, match="roster"):
        replace(f, slots=(f.slots[1], *f.slots[1:]))
    with pytest.raises(ValueError, match="14 frozen fixture keys"):
        replay_p1(f, predictions=preds(f)[:-1], policy=ZCPolicy(),
                  parameters_sha256=digest_json(SZ), frozen_at=f.cutoff)
    with pytest.raises(ValueError, match="decision cutoff"):
        replay_p1(f, predictions=preds(f), policy=ZCPolicy(),
                  parameters_sha256=digest_json(SZ), frozen_at=f.cutoff+timedelta(seconds=1))
    with pytest.raises(ValueError, match="fixture order"):
        settle(plan(f), official(f), official_roster=[s.fixture_id for s in reversed(f.slots)])
    with pytest.raises(ValueError, match="issue"):
        settle(plan(f), official(f, issue_id=f.issue_id+1))


def test_multi_issue_budgets_variable_prizes_and_parity():
    ledgers = []
    for i in (I, I+1):
        f = issue(i)
        p = plan(f)
        rows = settle(p, official(f, rj9_cents=7623+i-I))
        for row in rows:
            assert row["status"] == "SETTLED"
            assert row["budget_cents"] == 400
            assert row["stake_cents"] == 200 * row["paid_units"] <= 400
            assert row["paid_units"] == 2
            tier = "rj9" if row["game"] == "rj9" else "first"
            assert dict(row["winning_units"])[tier] == row["paid_units"]
            assert row["gross_cents"] == row["paid_units"] * (7623+i-I if tier == "rj9" else 12345)
            assert row["net_cents"] == row["gross_cents"] - row["stake_cents"]
            assert row["future_rollover_allowed"] is False
        ledgers.extend(rows)
    assert reconcile(ledgers, ledgers[::-1])["status"] == "MATCH"
    changed = [*ledgers[:-1], {**ledgers[-1], "budget_cents": 600}]
    assert reconcile(ledgers, changed)["differences"] == [((I+1, "sfc14"), "budget_cents")]


def test_official_prize_not_yet_known_is_not_zero():
    f = issue()
    p = plan(f)
    unknown = settle(p, official(f, sfc_first_cents=None))
    assert unknown[1]["status"] == "PENDING_CASH" and unknown[1]["gross_cents"] is None
    assert reconcile(unknown, unknown)["status"] == "BLOCKED"
    future = settle(p, official(f), as_of=f.sale_end_at+timedelta(seconds=1))
    assert all(row["status"] == "PENDING_RESULT" for row in future)
    changed = settle(p, official(f, sfc_first_cents=999999))
    assert unknown[1]["slips"] == changed[1]["slips"]
    assert unknown[1]["prediction_sha256"] == changed[1]["prediction_sha256"]


def test_incomplete_parity_evidence_cannot_match():
    f = issue()
    rows = settle(plan(f), official(f))
    assert reconcile(rows[:1], rows[:1])["status"] == "BLOCKED"
    partial = [{k: v for k, v in row.items() if k != "winning_units"} for row in rows]
    assert reconcile(partial, partial)["status"] == "BLOCKED"


def test_sfc_one_miss_second_prize_and_missing_positions():
    f = issue()
    p = plan(f)
    slip = p.sfc14[0]
    winners = [s[0] for s in slip.selections]
    i = next(j for j, s in enumerate(slip.selections) if len(s) == 1)
    winners[i] = next(x for x in "310" if x not in slip.selections[i])
    row = settle(p, official(f, results=tuple(winners)))[1]
    assert dict(row["winning_units"]) == {"first": 0, "second": 1}
    assert row["gross_cents"] == 854
    winners[i] = None
    assert settle(p, official(f, results=tuple(winners)))[1]["status"] == "PENDING_RESULT"


@pytest.mark.parametrize("prize", [None, 0, 12345])
def test_core_issue_receipt_matches_archived_oracle(prize):
    from dataclasses import asdict
    from bases.zc_parity import settle_zc
    from legacy.m3_10_real_ticket_contract import settle_zc as archived

    f = issue()
    p = plan(f)
    for game, slips in (("rj9", p.rj9), ("sfc14", p.sfc14)):
        kwargs = dict(issue_id=I, season="2025-26", game=game, golden_issue=True,
                      frozen_at=p.frozen_at, sale_end_at=f.sale_end_at,
                      as_of=f.sale_end_at + timedelta(days=1), budget_cents=400, slips=slips,
                      draw=official(f, sfc_first_cents=prize, rj9_cents=prize))
        assert asdict(settle_zc(**kwargs)) == asdict(archived(**kwargs))
