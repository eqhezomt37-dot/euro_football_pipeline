"""用合成冻结预测、整票/期结算及零 fit 收据，与旧卡逐项对账。"""
from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pytest

from v4.legacy import m3_eval_fast as fast
from v4.prediction.engine import FeatureRow, Label, Snapshot
from v4.legacy.m3_eval_cards import build_eval_card
from v4.legacy.m3_postprocess import RawOOF, StrategyReceipt, fit_postprocess, predict_postprocess
from v4.legacy.m3_protocol import DEV_SEASONS, STRESS_SEASON

CLOCKS = {"big5_early": "early_1900", "big5_live": "live_t20", "ww_win_dd": "early_1900",
          "jc_big5_2x1": "early_1900", "zc_leadgen": "sale_end_minus_180m"}
COMPONENT = ("simple", "linear")
BASE = "a" * 64


def _dt(stamp):
    return datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc)


def _batch(product, data, scores, *, stress=False):
    tail = Snapshot(product, CLOCKS[product], "window", "target", "tail", "cal_tail", ("x",),
                    (FeatureRow("tail", (99,), _dt("2022-02-01"), (1.,)),),
                    (Label(1, _dt("2022-02-02"), 1.),))
    fitted = fit_postprocess(RawOOF(tail, BASE, ("2021-22",), {COMPONENT: (0.,)}, "logit"),
                             {COMPONENT: 1.}, tail_start=_dt("2022-01-01"), cutoff=_dt("2022-03-01"),
                             scale="identity", calibration="none")
    def fixtures(row):
        id_ = row["unit_id"]
        return (id_, id_ + 80) if product in ("jc_big5_2x1", "zc_leadgen") else (id_,)

    rows = tuple(FeatureRow(row["opportunity_id"], fixtures(row), _dt(row["sales_day"]), (2.,)) for row in data)
    forward = Snapshot(product, CLOCKS[product], "window", "target", "stress" if stress else "dev",
                       "predict", ("x",), rows)
    frozen = RawOOF(forward, BASE, tuple(row["season"] for row in data), {COMPONENT: tuple(scores)}, "logit")
    return predict_postprocess(fitted, frozen)


def _inputs(product="big5_live", zc_game=None, *, seasons=DEV_SEASONS, start=0):
    rows, scores = [], []
    for season in seasons:
        for i in range(4):
            idx = len(rows) + start
            # 未排序机会、跨季／同日聚簇、大 ID、并列得分。
            day = f"{season[:4]}-10-{10 + i // 2}"
            only_big5 = product in ("big5_early", "big5_live", "jc_big5_2x1")
            rows.append({"unit_id": np.uint32(2**31 + idx + 1), "opportunity_id": f"opp:{idx}",
                         "sales_day": day, "season": season, "domain": "big5" if only_big5 or i % 2 == 0 else "non_big5",
                         "competition": "league" if only_big5 or i % 2 == 0 else "cup", "outcome": i != 3,
                         "prediction_target": int(i != 3), "event": "double_draw" if i == 3 else "win",
                         "zc_game": zc_game, "golden_issue": i != 0})
            scores.append((.4, .4, -.1, -.2)[i])
    frozen = _batch(product, rows, scores, stress=seasons == (STRESS_SEASON,))
    policies = {}
    for strategy, threshold in (("B1", -1.0), ("keep", -.1), ("strict", .2)):
        action = {}
        for row, score in zip(rows, scores, strict=True):
            pick = {"selected": score >= threshold}
            if pick["selected"]:
                pick["payoff"] = .095 if row["outcome"] else -.732
                if product in ("jc_big5_2x1", "zc_leadgen"):
                    pick["stake"] = 1000 if product == "jc_big5_2x1" else 2
            action[row["opportunity_id"]] = pick
        policies[strategy] = fast.StrategyArm(StrategyReceipt(strategy, frozen.sha256, 0), action)
    return frozen, rows, policies


def _old_card(frozen, rows, arm1, arm2, *, k=2, game=None):
    full = []
    for i, fact in enumerate(rows):
        key = fact["opportunity_id"]
        fixed = {"score": frozen.scaled[i], "probability": frozen.probability[i]}
        full.append({**fact, "baseline": {**fixed, **arm1.by_opportunity[key]},
                     "candidate": {**fixed, **arm2.by_opportunity[key]}})
    return build_eval_card(frozen.raw.snapshot.product, full, top_k=k, zc_game=game, accuracy_margin=.01)


def _equivalent(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for k in expected:
            _equivalent(actual[k], expected[k])
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, abs=1e-12, rel=0)
    else:
        assert actual == expected


@pytest.mark.parametrize("product,game", [
    ("big5_early", None), ("big5_live", None), ("ww_win_dd", None), ("jc_big5_2x1", None),
    ("zc_leadgen", "rj9"), ("zc_leadgen", "sfc14"),
])
def test_all_products_and_strategies_match_legacy(product, game):
    frozen, rows, arms = _inputs(product, game)
    cards = fast.build_eval_cards_fast(frozen, reversed(rows), tuple(arms.values()), baseline_id="B1",
                                       top_k=2, zc_game=game, accuracy_margin=.01)
    assert tuple(cards) == ("keep", "strict")
    for strategy, card in cards.items():
        expected = _old_card(frozen, rows, arms["B1"], arms[strategy], game=game)
        _equivalent({k: card[k] for k in expected}, expected)
        assert card["prediction_sha"] == frozen.sha256 and card["fit_calls"] == 0
        assert card["evidence"]["baseline_receipts"] == len(rows)
        assert card["evidence"]["missing_required_slices"] == []


def test_bootstrap_keeps_unequal_denominators_and_undefined_draws():
    frozen, rows, arms = _inputs()
    sparse = {row["opportunity_id"]: {"selected": i == 0, **({"payoff": .095} if i == 0 else {})}
              for i, row in enumerate(rows)}
    arm = replace(arms["keep"], by_opportunity=sparse)
    fast_card = fast.build_eval_cards_fast(frozen, rows, (arms["B1"], arm), baseline_id="B1",
                                          accuracy_margin=.01)["keep"]
    ref = _old_card(frozen, rows, arms["B1"], arm)
    _equivalent(fast_card["dev"]["paired_ci"], ref["dev"]["paired_ci"])
    assert 0 < fast_card["dev"]["paired_ci"]["accuracy"]["draws_undefined"] < 2000
    assert fast_card["dev"]["paired_ci"]["return"]["draws_undefined"] == 0
    assert fast_card["dev"]["total"]["coverage"]["status"] == "WARN"
    assert fast_card["decision"]["status"] == "HOLD"


def test_one_sales_day_is_not_bootstrapped():
    rows = _inputs()[1][:1]
    frozen = _batch("big5_live", rows, (.4,))
    arms = tuple(fast.StrategyArm(StrategyReceipt(name, frozen.sha256, 0),
                                  {rows[0]["opportunity_id"]: {"selected": True, "payoff": 1.}})
                 for name in ("B1", "x"))
    actual = fast.build_eval_cards_fast(frozen, rows, arms, baseline_id="B1")["x"]
    ref = _old_card(frozen, rows, *arms)
    _equivalent(actual["dev"]["paired_ci"], ref["dev"]["paired_ci"])
    assert actual["dev"]["paired_ci"]["accuracy"]["draws_undefined"] == 2000


def test_strategy_receipts_need_same_cache_and_zero_fit():
    frozen, rows, arms = _inputs()
    for arm in (replace(arms["keep"], receipt=replace(arms["keep"].receipt, fit_calls=1)),
                replace(arms["keep"], receipt=replace(arms["keep"].receipt, prediction_sha="b" * 64))):
        with pytest.raises(ValueError, match="fit_calls|same frozen prediction"):
            fast.build_eval_cards_fast(frozen, rows, (arms["B1"], arm), baseline_id="B1")
    changed = replace(frozen, scaled=(1., *frozen.scaled[1:]))
    with pytest.raises(ValueError, match="same frozen prediction"):
        fast.build_eval_cards_fast(changed, rows, tuple(arms.values()), baseline_id="B1")


def test_required_slice_hold_and_explicit_no_action_is_not_missing_support():
    frozen, rows, arms = _inputs()
    report = fast.build_eval_cards_fast(frozen, rows, tuple(arms.values()), baseline_id="B1",
                                       expected_quarters=("2025-Q4", "2026-Q2"))["strict"]
    assert report["decision"]["status"] == "HOLD"
    assert report["evidence"]["missing_required_slices"] == ["quarter/2026-Q2"]
    assert report["evidence"]["candidate_receipts"] == len(rows)
    assert report["dev"]["total"]["candidate"]["selected"] < len(rows)
    partial = dict(arms["keep"].by_opportunity)
    partial.pop(rows[0]["opportunity_id"])
    held = fast.build_eval_cards_fast(frozen, rows, (arms["B1"], replace(arms["keep"], by_opportunity=partial)),
                                     baseline_id="B1")["keep"]
    assert held["decision"]["status"] == "HOLD"
    assert held["decision"]["reasons"] == ["MISSING_STRATEGY_OPPORTUNITY_RECEIPTS"]
    assert held["evidence"]["candidate_receipts"] == len(rows) - 1
    assert "dev" not in held   # 不拿共同交集冒充完整评估。


def test_open_season_is_readonly_and_cannot_change_dev():
    frozen, rows, arms = _inputs()
    exposed, stress_rows, stress_arms = _inputs(seasons=(STRESS_SEASON,), start=300)
    args = dict(baseline_id="B1", accuracy_margin=.01)
    without = fast.build_eval_cards_fast(frozen, rows, tuple(arms.values()), **args)["keep"]
    with_stress = fast.build_eval_cards_fast(
        frozen, rows, tuple(arms.values()), **args,
        stress=fast.StressSlice(exposed, stress_rows, tuple(stress_arms.values())),
    )["keep"]
    for key in ("dev", "v34_comparison", "decision"):
        assert with_stress[key] == without[key]
    assert with_stress["stress"]["eligible_for_decision"] is False
    assert with_stress["stress"]["total"]["eligible"] == len(stress_rows)
    with pytest.raises(ValueError, match="Dev only"):
        fast.build_eval_cards_fast(exposed, stress_rows, tuple(stress_arms.values()), **args)


def test_cache_metrics_once_per_slice_not_once_per_strategy(monkeypatch):
    frozen, rows, arms = _inputs()
    calls = []
    function = fast._prediction_metrics
    def spy(group, *args):
        if group:
            calls.append(tuple(r["opportunity_id"] for r in group))
        return function(group, *args)
    monkeypatch.setattr(fast, "_prediction_metrics", spy)
    fast.build_eval_cards_fast(frozen, rows, (arms["B1"], arms["keep"]), baseline_id="B1")
    once = list(calls)
    calls.clear()
    fast.build_eval_cards_fast(frozen, rows, tuple(arms.values()), baseline_id="B1")
    assert calls == once and once


def test_zero_observed_accuracy_denominator_does_not_discard_returns():
    frozen, rows, arms = _inputs()
    empty = replace(arms["keep"], by_opportunity={row["opportunity_id"]: {"selected": False} for row in rows})
    actual = fast.build_eval_cards_fast(frozen, rows, (arms["B1"], empty), baseline_id="B1")["keep"]
    ref = _old_card(frozen, rows, arms["B1"], empty)
    _equivalent(actual["dev"]["paired_ci"], ref["dev"]["paired_ci"])
    assert actual["dev"]["paired_ci"]["accuracy"]["difference"] is None
    assert actual["dev"]["paired_ci"]["return"]["draws_used"] == 2000


def test_rank_ties_deduplicate_fixture_and_cards_do_not_share_output():
    frozen, rows, arms = _inputs()
    # 另一方向是同场同分；旧口径按完整机会键稳定打破并列，再每场保一条。
    rows[1]["unit_id"] = rows[0]["unit_id"]
    frozen = _batch("big5_live", rows, frozen.scaled)
    arms = {name: replace(arm, receipt=replace(arm.receipt, prediction_sha=frozen.sha256))
            for name, arm in arms.items()}
    cards = fast.build_eval_cards_fast(frozen, reversed(rows), tuple(arms.values()), baseline_id="B1", top_k=2)
    expected = _old_card(frozen, rows, arms["B1"], arms["keep"])
    _equivalent(cards["keep"]["dev"]["total"], expected["dev"]["total"])
    cards["keep"]["dev"]["total"]["baseline"]["top_k"]["k"] = 200
    assert cards["strict"]["dev"]["total"]["baseline"]["top_k"]["k"] == 2


def test_missing_mandatory_wide_product_strata_holds():
    frozen, rows, arms = _inputs("ww_win_dd")
    for row in rows:
        row["domain"] = "big5"
        row["competition"] = "league"
    report = fast.build_eval_cards_fast(frozen, rows, tuple(arms.values()), baseline_id="B1")["keep"]
    assert report["decision"]["status"] == "HOLD"
    assert report["evidence"]["missing_required_slices"] == ["domain/non_big5", "competition/cup"]
