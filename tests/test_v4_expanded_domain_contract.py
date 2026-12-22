from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from matchdata.expanded_domain_contract import (
    ExpandedRow, LegalQuote, WaveRow,
    PermanentGap,
    admit_expanded_rows,
    classify_domain,
    pair_common_denominator,
)

UTC = timezone.utc
ID = np.uint32(4_160_026_622)


def make_row(*, league="英超", market="goals", season="2023-24", fixture=ID,
             candidate=None, legal=True):
    kickoff = datetime(int(season[:4]), 12, 1, 15, tzinfo=UTC)
    decision = kickoff - timedelta(minutes=20)
    candidate = candidate or f"{fixture}:{market}:full:over:half"
    quote = LegalQuote(
        f"quote:{candidate}", candidate, fixture, league, market,
        decision - timedelta(minutes=1), "observed",
    ) if legal else None
    wave = WaveRow(candidate, fixture, league, market, season, decision, kickoff,
                   quote, decision, kickoff + timedelta(hours=3))
    return ExpandedRow(classify_domain(league), wave, {"pace": 0.0, "pitch": 2.5}, {})


def admit(rows, *, purpose="selection", gaps=None, cutoff=None, declared_seasons=None):
    return admit_expanded_rows(
        rows, product="big5_early", purpose=purpose, feature_names=("pace", "pitch"),
        permanent_gaps=gaps or {},
        declared_seasons=declared_seasons or tuple(sorted({row.wave.season for row in rows})),
        label_cutoff=cutoff or datetime(2027, 1, 1, tzinfo=UTC),
    )


@pytest.mark.parametrize(("league", "domain"), [
    ("英超", "big5"), ("西甲", "big5"), ("英冠", "non_big5"), ("法乙", "non_big5"),
    ("葡超", "non_big5"), ("荷甲", "non_big5"), ("意大利杯", "cup"), ("欧冠", "uefa"),
    ("欧协联22/23", "uefa"), ("欧国联A", "national"), ("亚洲杯", "national"),
])
def test_competition_domain(league, domain):
    assert classify_domain(league) == domain


def test_unknown_and_misclassified_competitions_fail_closed():
    with pytest.raises(ValueError, match="unmapped"):
        classify_domain("未知赛事杯")
    with pytest.raises(ValueError, match="declared domain"):
        admit([replace(make_row(league="欧冠"), domain="cup")])


def test_dynamic_old_big5_and_separate_quote_coverage_by_domain_league_market():
    rows = [
        make_row(season="2019-20", market="goals"),
        make_row(season="2019-20", market="cards"),
        make_row(season="2019-20", market="corners", legal=False),
        make_row(season="2020-21", market="goals", fixture=61, league="荷甲"),
        make_row(season="2020-21", market="corners", fixture=61, league="荷甲"),
        make_row(season="2020-21", market="cards", fixture=61, league="荷甲", legal=False),
        make_row(season="2021-22", market="goals", fixture=71),
        make_row(season="2021-22", market="cards", fixture=72, league="欧协联"),
    ]
    result = admit(rows, purpose="train", gaps={
        ("non_big5", "荷甲", "cards", "2020-21"): PermanentGap(no_legal_quote=True),
    })
    assert [(r.domain, r.key.league, r.key.market, r.key.season) for r in result.eligible] == [
        ("big5", "英超", "goals", "2019-20"),
        ("big5", "英超", "cards", "2019-20"),
        ("non_big5", "荷甲", "goals", "2020-21"),
        ("non_big5", "荷甲", "corners", "2020-21"),
        ("big5", "英超", "goals", "2021-22"),
        ("uefa", "欧协联", "cards", "2021-22"),
    ]
    assert [(r.scope, r.reason) for r in result.masked] == [
        (("big5", "英超", "corners", "2019-20"), "MISSING_LEGAL_QUOTE"),
        (("non_big5", "荷甲", "cards", "2020-21"), "PERMANENTLY_MISSING_LEGAL_QUOTE"),
    ]
    assert isinstance(result.eligible[0].key.fixture_id, np.int64)
    assert isinstance(result.masked[0].fixture_id, np.int64)
    assert result.eligible[0].key.fixture_id == result.masked[0].fixture_id == 4_160_026_622


def test_operand_id_is_exact_int64_even_above_float_precision():
    big = 2**53 + 1
    row = make_row(fixture=np.uint64(big))
    assert admit([row]).eligible[0].key.fixture_id == big
    for invalid in (float(big), 2**63, True):
        with pytest.raises(ValueError, match="Int64"):
            admit([make_row(fixture=invalid)])


@pytest.mark.parametrize(("field", "value"), [
    ("route", "synthetic"), ("route", "closing_J1_proxy"), ("market", "corners"),
    ("league", "荷甲"), ("fixture_id", 1), ("candidate_id", "another"),
])
def test_fabricated_or_cross_scope_cards_rejected(field, value):
    row = make_row(market="cards")
    quote = replace(row.wave.legal_quote, **{field: value})
    with pytest.raises(ValueError, match="报价"):
        admit([replace(row, wave=replace(row.wave, legal_quote=quote))])


def test_permanent_quote_gap_cannot_be_overridden_by_conflicting_row():
    row = make_row(market="cards")
    with pytest.raises(ValueError, match="contradicts"):
        admit([row], gaps={("big5", "英超", "cards", "2023-24"): PermanentGap(no_legal_quote=True)})


@pytest.mark.parametrize("season", ["2018-19", "2023-25", "23/24", "2027-28", None])
def test_unregistered_permanent_gap_season_is_rejected(season):
    with pytest.raises(ValueError, match="gap season"):
        admit([make_row()], gaps={("big5", "英超", "goals", season): PermanentGap(no_legal_quote=True)})


def test_mask_keeps_real_null_distinct_from_zero_and_permanent_null():
    gap = {("big5", "英超", "cards", "2023-24"): PermanentGap(frozenset({"pitch"}))}
    permanent = replace(make_row(market="cards"), features={"pace": 0.0, "pitch": None},
                        missing_masks={"pitch": "PERMANENT_MISSING"})
    ordinary = replace(make_row(market="goals"), features={"pace": None, "pitch": 0.0},
                       missing_masks={"pace": "MISSING"})
    a, b = admit([permanent, ordinary], gaps=gap).eligible
    assert a.values == (0.0, None) and a.masks == (None, "PERMANENT_MISSING")
    assert b.values == (None, 0.0) and b.masks == ("MISSING", None)


@pytest.mark.parametrize(("value", "masks", "error"), [
    (0, {}, "permanent feature gap"),
    (None, {"pitch": "MISSING"}, "permanent feature gap"),
    (None, {}, "explicit null masks"),
    (0, {"pitch": "PERMANENT_MISSING"}, "explicit null masks"),
])
def test_permanent_mask_rejects_filled_or_inconsistent_gaps(value, masks, error):
    gap = {("big5", "英超", "cards", "2023-24"): PermanentGap(frozenset({"pitch"}))}
    row = replace(make_row(market="cards"), features={"pace": 0.0, "pitch": value}, missing_masks=masks)
    with pytest.raises(ValueError, match=error):
        admit([row], gaps=gap)


@pytest.mark.parametrize(("value", "masks", "error"), [
    (None, {"pitch": "PERMANENT_MISSING"}, "registered gap"),
    (np.nan, {}, "finite"),
    (np.inf, {}, "finite"),
])
def test_unregistered_permanent_mask_and_nonfinite_are_invalid(value, masks, error):
    row = replace(make_row(), features={"pace": 0.0, "pitch": value}, missing_masks=masks)
    with pytest.raises(ValueError, match=error):
        admit([row])


@pytest.mark.parametrize("purpose", ["train", "calibration", "selection"])
def test_open_season_rejected_for_all_dev_uses(purpose):
    row = make_row(season="2026-27")
    with pytest.raises(ValueError, match="2026-27"):
        admit([row], purpose=purpose)
    stress = admit([row], purpose="stress")
    assert stress.purpose == "stress" and len(stress.eligible) == 1
    with pytest.raises(ValueError, match="selection roster"):
        pair_common_denominator(stress, (), ())


def test_utc_and_quote_feature_asof_and_strict_calibration_maturity():
    row = make_row()
    plus_eight = timezone(timedelta(hours=8))
    local = replace(row, wave=replace(row.wave, decision_at=row.wave.decision_at.astimezone(plus_eight)))
    assert admit([local]).eligible[0].key.decision_at.tzinfo is UTC
    quote = replace(row.wave.legal_quote, available_at=row.wave.decision_at + timedelta(seconds=1))
    with pytest.raises(ValueError, match="时点"):
        admit([replace(row, wave=replace(row.wave, legal_quote=quote))])
    future_features = replace(row.wave, feature_available_at=row.wave.kickoff_at)
    with pytest.raises(ValueError, match="时点"):
        admit([replace(row, wave=future_features)])
    with pytest.raises(ValueError, match="timezone-aware"):
        admit([replace(row, wave=replace(row.wave, decision_at=row.wave.decision_at.replace(tzinfo=None)))])
    early_label = replace(row, wave=replace(row.wave, label_ready_at=row.wave.kickoff_at + timedelta(minutes=1)))
    floor = row.wave.kickoff_at + timedelta(minutes=150)
    assert admit([early_label], purpose="calibration", cutoff=floor).masked[0].reason == "LABEL_NOT_READY_AT_CUTOFF"
    assert len(admit([early_label], purpose="calibration", cutoff=floor + timedelta(seconds=1)).eligible) == 1
    missing = replace(row, wave=replace(row.wave, label_ready_at=None))
    assert admit([missing]).masked[0].reason == "MISSING_FEATURE_OR_LABEL_EVIDENCE"


def test_common_denominator_keeps_full_roster_and_rejects_same_count_quote_swap():
    rows = [make_row(market="goals"), make_row(market="cards"),
            make_row(league="荷甲", fixture=68), make_row(market="corners", legal=False)]
    roster = admit(rows)
    a, b, c = (r.key for r in roster.eligible)
    result = pair_common_denominator(roster, [b, c, a], [c, a, b])
    assert result.status == "OK" and result.common == (a, b, c)
    assert result.roster_count == 3 and result.admission_masked_count == 1
    substituted = replace(b, quote_id="different")
    result = pair_common_denominator(roster, [a, b, c], [c, a, substituted])
    assert result.status == "HOLD" and result.roster_count == 3 and result.common == (a, c)
    assert result.candidate_missing == (b,) and result.candidate_extra == (substituted,)
    assert not result.baseline_missing and not result.baseline_extra
    result = pair_common_denominator(roster, [a, b], [a, b])
    assert result.status == "HOLD" and result.roster_count == 3 and result.common == (a, b)
    assert result.baseline_missing == result.candidate_missing == (c,)
    result = pair_common_denominator(roster, [a], [b])
    assert result.status == "HOLD" and result.common == ()
    with pytest.raises(ValueError, match="duplicate"):
        pair_common_denominator(roster, [a, a], [a])
    with pytest.raises(ValueError, match="Dev keys only"):
        pair_common_denominator(roster, [a], [a, replace(b, season="2026-27")])
    with pytest.raises(ValueError, match="重复候选"):
        admit([rows[0], rows[0]])


@pytest.mark.parametrize("purpose", ["train", "calibration", "selection"])
def test_exposed_date_cannot_hide_behind_dev_season(purpose):
    row = make_row(season="2026-27")
    disguised = replace(row, wave=replace(row.wave, season="2024-25"))
    with pytest.raises(ValueError, match="stress-only"):
        admit([disguised], purpose=purpose)
