"""M3 历史窗跑表合成合同；不读取资产、不发起拟合。"""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from legacy import m3_wave_spec
from legacy.m3_04_window_runner import (
    STRESS_ONLY,
    ValidationDecision,
    WindowConfig,
    common_validation,
    plan_windows,
)
from legacy.m3_protocol import load_protocol
from legacy.m3_wave_spec import LegalQuote, WaveRow


@pytest.fixture
def historical_protocol(monkeypatch):
    # 旧调用方直接导入读取器，在这些用例内绑定历史 v1 原件。
    archived = Path(__file__).with_name("fixtures") / "m3_preregistration_v1.yaml"
    monkeypatch.setattr(m3_wave_spec, "load_protocol", partial(load_protocol, archived))


def at(year, month, day=1):
    return datetime(year, month, day, tzinfo=timezone.utc)


def example(i, decision, season, *, league="L1", market="goals", with_quote=True):
    identity = f"candidate-{i}"
    fixture_id = np.int64(2**31 + i)
    quote = LegalQuote(f"quote-{i}", identity, fixture_id, league, market, decision, "observed")
    kickoff = decision + timedelta(hours=1)
    return WaveRow(identity, fixture_id, league, market, season, decision, kickoff,
                   quote if with_quote else None, decision, kickoff + timedelta(hours=3))


def plan(rows, config=None, *, left=at(2022, 7), right=at(2026, 7)):
    return plan_windows(rows, config=config or WindowConfig(None, None, 1), product="big5_early",
                        eval_start=left, eval_end=right, label_cutoff=at(2027, 1))


@pytest.fixture
def samples():
    rows = [example(1, at(2019, 9), "2019-20"), example(2, at(2020, 9), "2020-21"),
            example(3, at(2021, 9), "2021-22")]
    for i in range(48):
        y, month_index = divmod(2022 * 12 + 6 + i, 12)
        season = y if month_index >= 6 else y - 1
        rows.append(example(4 + i, at(y, month_index + 1, 10), f"{season}-{(season + 1) % 100}"))
    return [*rows, example(52, at(2026, 8), "2026-27")]


@pytest.mark.usefixtures("historical_protocol")
def test_48_dev_months_and_separate_monthly_quarterly_real_fit_plans(samples):
    monthly = plan(samples)
    quarterly = plan(samples, WindowConfig(None, None, 3))
    assert len(monthly.months) == len(quarterly.months) == len(monthly.fit_jobs) == 48
    assert len(quarterly.fit_jobs) == 16
    assert monthly.months[0].start == at(2022, 7) and monthly.months[-1].end == at(2026, 7)
    assert all(a.end == b.start for a, b in zip(monthly.months[:-1], monthly.months[1:]))
    first_month_ids = {k.fixture_id for k in monthly.months[0].roster}
    assert first_month_ids == {samples[3].fixture_id}
    assert {k.season for k in monthly.fit_jobs[0].keys} == {"2019-20", "2020-21", "2021-22"}
    assert first_month_ids.isdisjoint(k.fixture_id for k in monthly.fit_jobs[0].keys)
    assert first_month_ids <= {k.fixture_id for k in monthly.fit_jobs[1].keys}
    assert len({month.fit_sha256 for month in quarterly.months[:3]}) == 1
    assert quarterly.months[3].fit_sha256 != quarterly.months[0].fit_sha256
    assert all(k.decision_at < fit.train_cutoff for fit in monthly.fit_jobs for k in fit.keys)
    assert monthly.stress_status == STRESS_ONLY and monthly.stress[0].season == "2026-27"
    assert all(k.season != "2026-27" for w in monthly.months for k in w.roster)
    assert all(k.season != "2026-27" for w in monthly.fit_jobs for k in w.keys)
    assert isinstance(monthly.fit_jobs[0].keys[0].fixture_id, np.int64)


@pytest.mark.parametrize(("months", "expected"), [(12, {3}), (24, {2, 3}), (36, {1, 2, 3}), (None, {1, 2, 3})])
@pytest.mark.usefixtures("historical_protocol")
def test_memory_arms_filter_only_when_registered(samples, months, expected):
    runner = plan(samples, WindowConfig(months, None, 1))
    assert {int(key.fixture_id) - 2**31 for key in runner.fit_jobs[0].keys} == expected


@pytest.mark.usefixtures("historical_protocol")
def test_exact_ready_boundary_and_floor_controls():
    left, right = at(2022, 7), at(2022, 8)
    kickoff = left - timedelta(minutes=150)
    tied = example(1, kickoff - timedelta(hours=1), "2021-22")
    tied = replace(tied, label_ready_at=kickoff + timedelta(minutes=1))
    before = example(2, tied.decision_at - timedelta(microseconds=1), "2021-22")
    before = replace(before, label_ready_at=before.kickoff_at + timedelta(minutes=1))
    late = example(3, at(2022, 5), "2021-22")
    late = replace(late, label_ready_at=left + timedelta(microseconds=1))
    unknown = replace(example(4, at(2022, 6), "2021-22"), label_ready_at=None)
    in_month = example(5, left, "2022-23")
    result = plan([tied, before, late, unknown, in_month], left=left, right=right)
    assert [k.fixture_id for k in result.fit_jobs[0].keys] == [before.fixture_id]
    assert [k.fixture_id for k in result.months[0].roster] == [in_month.fixture_id]
    assert result.train_masks == ((unknown.fixture_id, unknown.candidate_id, "MISSING_FEATURE_OR_LABEL_EVIDENCE"),)


@pytest.mark.usefixtures("historical_protocol")
def test_legal_quote_by_league_market_not_blanket_year():
    l1 = example(1, at(2021, 9), "2021-22", market="cards")
    l2 = example(2, at(2021, 9), "2021-22", league="L2", market="cards", with_quote=False)
    result = plan([l1, l2], right=at(2022, 8))
    assert [(k.league, k.market, k.season) for k in result.fit_jobs[0].keys] == [("L1", "cards", "2021-22")]
    assert result.train_masks == ((l2.fixture_id, l2.candidate_id, "MISSING_LEGAL_QUOTE"),)
    # 不能用同玩法另一联赛的盘，或同一场另一玩法的盘充当本候选报价。
    for changed in (replace(l1.legal_quote, league="L2"), replace(l1.legal_quote, market="goals")):
        with pytest.raises(ValueError, match="报价"):
            plan([replace(l1, legal_quote=changed)], right=at(2022, 8))


@pytest.mark.usefixtures("historical_protocol")
def test_fingerprints_bind_fit_recipe_and_inputs_not_exposed_diagnostics(samples):
    fixed = WindowConfig(None, 90, 3)
    baseline = plan(samples, fixed)
    first = baseline.fit_jobs[0]
    assert 0 < first.ess < len(first.keys)
    expected = sum(first.weights) ** 2 / sum(w*w for w in first.weights)
    assert first.ess == pytest.approx(expected, abs=1e-12)
    assert plan(samples).fit_jobs[0].ess == 3
    assert baseline.sha256 == plan(list(reversed(samples)), fixed).sha256
    alt_quote = replace(samples[0].legal_quote, quote_id="new-quote")
    assert first.sha256 != plan([replace(samples[0], legal_quote=alt_quote), *samples[1:]], fixed).fit_jobs[0].sha256
    alt_stress = replace(samples[-1].legal_quote, quote_id="new-stress-quote")
    assert baseline.sha256 == plan([*samples[:-1], replace(samples[-1], legal_quote=alt_stress)], fixed).sha256
    assert baseline.sha256 != plan(samples, WindowConfig(None, 180, 3)).sha256


@pytest.mark.usefixtures("historical_protocol")
def test_future_and_warmup_never_become_selection_even_for_calendar_span(samples):
    warmup = plan(samples, left=at(2021, 7), right=at(2021, 10))
    assert all(not month.roster for month in warmup.months)
    through_stress = plan(samples, left=at(2026, 7), right=at(2026, 10))
    assert all(not month.roster for month in through_stress.months)
    assert all(k.season != "2026-27" for w in through_stress.fit_jobs for k in w.keys)
    assert len(through_stress.stress) == 1
    # 同一冻结比赛不得以另一个季别重复入账。
    with pytest.raises(ValueError, match="different seasons"):
        plan([*samples, replace(samples[-1], season="2025-26")])


@pytest.mark.usefixtures("historical_protocol")
def test_common_denominator_distinguishes_missing_no_action_and_swapped_quote():
    rows = [example(i, at(2022, 7, 3), "2022-23") for i in range(100)]
    month = plan(rows, right=at(2022, 8)).months[0]
    keys = month.roster
    b1 = tuple(ValidationDecision(key, i < 60) for i, key in enumerate(keys))
    partial = common_validation(month, {"B1": b1, "arm": b1[:60]})
    assert partial.status == "HOLD"
    assert partial.roster_count == 100 and len(partial.common) == 60
    assert len(partial.arms[1].missing) == 40 and len(partial.arms[1].no_action) == 0
    complete = common_validation(month, {"B1": b1, "arm": b1})
    assert complete.status == "OK"
    assert len(complete.common) == 100 and len(complete.arms[1].no_action) == 40
    swapped = replace(b1[-1], key=replace(keys[-1], quote_id="different-quote"))
    wrong_key = common_validation(month, {"B1": b1, "arm": (*b1[:-1], swapped)})
    assert wrong_key.status == "HOLD"
    assert len(wrong_key.common) == 99
    assert wrong_key.arms[1].missing == (keys[-1],)
    assert wrong_key.arms[1].unexpected == (swapped.key,)
    with pytest.raises(ValueError, match="unique Dev"):
        common_validation(month, {"B1": b1, "arm": [replace(swapped, key=replace(swapped.key, season="2026-27"))]})


@pytest.mark.parametrize("values", [(18, 90, 1), (None, 0, 1), (12, True, 1), (24, None, 2), (36, 365, True)])
def test_invalid_unregistered_candidate(values):
    with pytest.raises(ValueError, match="registered"):
        WindowConfig(*values)



@pytest.mark.usefixtures("historical_protocol")
def test_shared_fixture_with_other_candidate_id_cannot_leak_into_quarter():
    old = example(1, at(2022, 7, 10), "2022-23")
    forward = example(2, at(2022, 10, 20), "2022-23")
    forward = replace(forward, fixture_id=old.fixture_id,
                      legal_quote=replace(forward.legal_quote, fixture_id=old.fixture_id))
    with pytest.raises(ValueError, match="cannot share a fixture"):
        plan([old, forward], WindowConfig(None, None, 3), right=at(2023, 1))
