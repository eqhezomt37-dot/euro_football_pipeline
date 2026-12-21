"""只用合成报价、成熟时钟和指标验证 M3.06；不访问任何历史资产。"""
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from v4.legacy.m3_06_t20_compare import (
    CLOSING, J1_SIGMA, REAL_T20, Quote, QuoteKey, fit_residuals, pair_quotes,
    paired_differences, training_skews,
)

UTC = timezone.utc
FIT_KICKOFF = datetime(2023, 8, 5, 19, tzinfo=UTC)
CUTOFF = datetime(2023, 9, 1, tzinfo=UTC)
VAL_KICKOFF = datetime(2023, 9, 4, 19, tzinfo=UTC)
BASE = 2**53


def _quote(offset=1, *, market="goals", season="2023-24", kickoff=FIT_KICKOFF,
           route=REAL_T20, shift=0, age=5):
    fixture = BASE + offset
    key = QuoteKey(np.int64(fixture), f"{fixture}_{market}", "EPL", season, market, "total",
                   "full", "Bet365", 9, "frozen-schedule", kickoff)
    if route == REAL_T20:
        at = key.decision_at - timedelta(minutes=age)
        tier = "T2"
        available = at
    else:
        at = key.kickoff_at - timedelta(minutes=1)
        tier = "T3B"
        available = key.kickoff_at + timedelta(minutes=10)
    # 相对无水概率为 (0.5 + shift)，同时产生两边真正有限的十进制价格。
    return Quote(key, f"{key.pair_id}/{route}", "5Dollar", route, tier, "Q01",
                 available, at, 1 / (0.5 + shift), 1 / (0.5 - shift))


def _val(offset=50, **kwargs):
    return _quote(offset, kickoff=VAL_KICKOFF, **kwargs)


def _fit(real, proxy, *, validation=None, label_ready=None, cutoff=CUTOFF):
    ready = {q.key.fixture_id: q.key.kickoff_at + timedelta(hours=3) for q in real + proxy}
    return fit_residuals(real, proxy, train_cutoff=cutoff, label_ready=ready if label_ready is None else label_ready,
                         validation=[_val()] if validation is None else validation)


def test_match_exact_offer_and_preserve_uint32_and_larger_ids():
    first = _quote(1)
    proxy = _quote(1, route=CLOSING)
    second = _quote(2, market="corners")
    uint32 = replace(second, key=replace(second.key, fixture_id=np.uint32(2**31 + 23)))
    pair = pair_quotes([first, uint32], [proxy])
    assert pair.pairs == ((first, proxy),)
    assert pair.missing_closing == (uint32.key,)
    assert pair.missing_t20 == ()
    assert first.key.fixture_id == 2**53 + 1
    assert type(first.key.fixture_id) is type(uint32.key.fixture_id) is np.int64
    assert uint32.key.fixture_id == 2**31 + 23


@pytest.mark.parametrize("field,value", [
    ("line_quarters", 10), ("bookmaker", "Other"), ("period", "half"), ("offer", "handicap"),
    ("schedule_id", "revised"), ("league", "L2"), ("market", "corners"),
])
def test_do_not_pair_equal_fixture_different_contract(field, value):
    real, closing = _quote(), _quote(route=CLOSING)
    closing = replace(closing, key=replace(closing.key, **{field: value}))
    pair = pair_quotes([real], [closing])
    assert not pair.pairs
    assert pair.missing_closing == (real.key,)
    assert pair.missing_t20 == (closing.key,)


@pytest.mark.parametrize("market", ["corners", "cards"])
def test_old_legal_t20_in_sparse_markets_is_retained(market):
    real = _quote(market=market, age=4 * 24 * 60)
    proxy = _quote(market=market, route=CLOSING)
    assert real.age_seconds == 4 * 24 * 3600
    assert pair_quotes([real], [proxy]).pairs == ((real, proxy),)


def test_normalizes_utc_without_inventing_timestamps():
    q = _quote()
    east = timezone(timedelta(hours=8))
    moved = replace(q, key=replace(q.key, kickoff_at=q.key.kickoff_at.astimezone(east)),
                    source_at=q.source_at.astimezone(east), available_at=q.available_at.astimezone(east))
    assert moved == q
    with pytest.raises(ValueError, match="timezone-aware"):
        replace(q, available_at=q.available_at.replace(tzinfo=None))
    with pytest.raises(ValueError, match="timezone-aware"):
        replace(q.key, kickoff_at=q.key.kickoff_at.replace(tzinfo=None))


def test_exact_cutoff_t20_is_legal_with_proof_but_not_future_or_proxy():
    exact = _quote(age=0)
    assert exact.age_seconds == 0
    late = exact.available_at + timedelta(microseconds=1)
    for fields in ({"available_at": late}, {"time_evidence": "T3B"}, {"source_at": None},
                   {"time_evidence": "T1"}, {"available_at": exact.key.kickoff_at}):
        with pytest.raises(ValueError, match="real T-20"):
            replace(exact, **fields)
    assert replace(exact, time_evidence="T1", collected_at=exact.source_at).time_evidence == "T1"
    reconstructed = replace(exact, collected_at=exact.key.kickoff_at + timedelta(days=7))
    assert reconstructed.available_at == exact.key.decision_at
    with pytest.raises(ValueError, match="unexpected quote route"):
        pair_quotes([_quote(route=CLOSING)], [])


def test_invalid_synthetic_or_one_sided_quote_cannot_pair():
    real = _quote(market="cards")
    for change in ({"quote_evidence": "Q03"}, {"quote_evidence": "Q04"}, {"price_b_decimal": None},
                   {"price_a_decimal": np.nan}, {"price_b_decimal": 1.0}):
        with pytest.raises(ValueError, match="two-sided"):
            replace(real, **change)
    with pytest.raises(ValueError, match="duplicate"):
        pair_quotes([real, real], [])


def test_signed_standard_deviations_are_independent_not_mae():
    # 四个角球常数差不应被误设为 sigma。球的 MAE 不是同一估计量。
    raw = [(1, "goals", -0.04), (2, "goals", 0.02), (3, "goals", 0.01),
           (4, "corners", 0.12), (5, "corners", 0.12), (6, "cards", 0.04), (7, "cards", 0.09)]
    fit_real = [_quote(i, market=m, shift=d) for i, m, d in raw]
    fit_proxy = [_quote(i, market=m, route=CLOSING) for i, m, _ in raw]
    fit = _fit(fit_real[::-1], fit_proxy)
    goal, corner, card = fit.markets
    assert goal.sigma == pytest.approx(np.std([-0.04, 0.02, 0.01], ddof=1))
    assert goal.mean_absolute_delta == pytest.approx(0.07 / 3)
    assert corner.mean_absolute_delta == pytest.approx(0.12)
    assert corner.sigma is None
    assert card.sigma == pytest.approx(np.std([0.04, 0.09], ddof=1))
    assert goal.sigma != pytest.approx(goal.mean_absolute_delta)
    with pytest.raises(ValueError, match="HOLD.*corners"):
        training_skews(fit, "j2", seed=37)


@pytest.mark.parametrize("arm", ["real_t20", "j0", "j1", "j2", "j3"])
def test_training_transforms_same_pair_ids_and_never_rewrite_quotes(arm):
    real = [_quote(1, shift=0.01), _quote(2, shift=-0.02), _quote(3)]
    proxy = [_quote(1, route=CLOSING), _quote(2, route=CLOSING), _quote(3, route=CLOSING)]
    fold = _fit(real, proxy)
    original = fold.pairs.pairs
    output = training_skews(fold, arm, seed=37)
    assert training_skews(_fit(real[::-1], proxy[::-1]), arm, seed=37) == output
    assert len(output) == 3 and fold.pairs.pairs == original
    assert all(a == -b for row in output for a, b in [row.mkt_water_skew])
    assert [row.input_route for row in output] == [REAL_T20 if arm == "real_t20" else CLOSING] * 3
    signed = [row.mkt_water_skew[0] for row in output]
    if arm == "real_t20":
        assert signed == pytest.approx([0.01, -0.02, 0])
    elif arm == "j0":
        assert signed == [0, 0, 0]
    elif arm == "j1":
        expected = np.random.default_rng(37 * 1_000_003 + 20261214).normal(0, J1_SIGMA, 3)
        assert signed == list(expected)
    elif arm == "j2":
        expected = np.random.default_rng(37 * 1_000_003 + 20261214).normal(0, 1, 3) * fold.markets[0].sigma
        assert signed == list(expected)
    else:
        assert set(signed) <= set(fold.markets[0].residuals)


def test_training_only_fit_cutoff_fixture_and_label_guardrails():
    q, c = _quote(), _quote(route=CLOSING)
    altered_validation_price = _val(shift=0.20)
    assert _fit([q], [c]) == _fit([q], [c], validation=[altered_validation_price])
    with pytest.raises(ValueError, match="same-fixture"):
        _fit([q], [c], validation=[_val(offset=1)])
    with pytest.raises(ValueError, match="Dev validation"):
        _fit([q], [c], validation=[_val(season="2026-27")])
    with pytest.raises(ValueError, match="non-causal"):
        _fit([q], [c], label_ready={q.key.fixture_id: CUTOFF})
    with pytest.raises(ValueError, match="non-causal"):
        _fit([q], [c], label_ready={})
    with pytest.raises(ValueError, match="non-causal"):
        _fit([q], [replace(c, available_at=CUTOFF)])
    with pytest.raises(ValueError, match="non-causal"):
        _fit([q], [c], cutoff=q.key.kickoff_at + timedelta(hours=2),
             label_ready={q.key.fixture_id: q.key.kickoff_at + timedelta(hours=1)})
    for bad in ([_quote(99, season="2026-27")], [_quote(99, route=CLOSING, season="2026-27")]):
        with pytest.raises(ValueError, match="exposed"):
            _fit([q, *bad] if bad[0].route == REAL_T20 else [q],
                 [c, *bad] if bad[0].route == CLOSING else [c])


def test_training_fit_holds_no_pairs_even_if_both_have_rows():
    with pytest.raises(ValueError, match="no common"):
        _fit([_quote()], [_quote(2, route=CLOSING)])


def test_compare_uses_one_common_denominator_for_all_arms_and_reports_missing():
    ga, gb, cb = _val(50), _val(51), _val(52, market="corners")
    receipt = paired_differences([gb, ga, cb], {
        "real": {ga: 1.0, gb: 0.0, cb: 0.5},
        "j0": {ga: 0.0, gb: 10.0, cb: 0.0},
        "j1": {ga: 2.0, cb: 1.0},
        "j2": {ga: 3.0, gb: 30.0, cb: 0.5},
    }, baseline="real")
    assert receipt.status == "HOLD" and receipt.denominator == 3
    assert receipt.common == (ga, cb)
    assert receipt.missing["j1"] == (gb.key,)
    assert receipt.deltas["j0"] == {"goals": (1, -1.0), "corners": (1, -0.5), "cards": (0, None)}
    assert receipt.deltas["j2"]["goals"] == (1, 2.0)


def test_does_not_substitute_quote_even_when_candidate_key_and_counts_are_unchanged():
    q = _val()
    for changed in (replace(q, quote_id="different"), replace(q, price_a_decimal=1.89),
                    _quote(50, kickoff=VAL_KICKOFF, route=CLOSING)):
        with pytest.raises(ValueError, match="changed, proxy"):
            paired_differences([q], {"real": {q: 1}, "j1": {changed: 0}}, baseline="real")
    with pytest.raises(ValueError, match="non-finite"):
        paired_differences([q], {"real": {q: 1}, "j1": {q: np.inf}}, baseline="real")
    with pytest.raises(ValueError, match="unexpected quote route"):
        paired_differences([_quote(50, kickoff=VAL_KICKOFF, route=CLOSING)],
                           {"real": {q: 1}, "j1": {q: 0}}, baseline="real")


def test_stress_only_metrics_separate_from_dev_and_never_pass_as_dev():
    q = _val(season="2026-27")
    arms = {"real": {q: 1}, "j1": {q: 0}}
    with pytest.raises(ValueError, match="isolated Dev"):
        paired_differences([q], arms, baseline="real")
    stress = paired_differences([q], arms, baseline="real", stress_only=True)
    assert stress.status == "STRESS_ONLY"
    assert stress.deltas["j1"]["goals"] == (1, -1.0)
    with pytest.raises(ValueError, match="isolated Dev"):
        paired_differences([q, _val(52)], arms, baseline="real", stress_only=True)


def test_hold_when_every_arm_omits_a_different_quote():
    a, b = _val(50), _val(51)
    r = paired_differences([a, b], {"real": {a: 1}, "j1": {b: 0}}, baseline="real")
    assert r.status == "HOLD" and r.denominator == 2 and not r.common
    assert r.deltas["j1"]["goals"] == (0, None)
    assert r.missing == {"real": (b.key,), "j1": (a.key,)}


def test_api_cannot_relabel_an_exposed_cohort_as_training():
    q, c = _quote(), _quote(route=CLOSING)
    fold = _fit([q], [c])
    exposed = pair_quotes([_quote(season="2026-27")], [_quote(route=CLOSING, season="2026-27")])
    for arm in ("real_t20", "j0", "j1", "j2", "j3"):
        with pytest.raises(ValueError, match="non-exposed"):
            training_skews(replace(fold, pairs=exposed), arm, seed=37)
