"""M3 波次合成反例；无真实资产、计划执行或训练。"""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
import re

import numpy as np
import pytest

from legacy import m3_wave_spec
from legacy.m3_protocol import DEV_SEASONS, STRESS_SEASON, load_protocol
from legacy.m3_wave_spec import (
    LegalQuote,
    WaveHold,
    WaveRow,
    admit_wave_rows,
    common_wave_keys,
    load_wave_groups,
    resolve_frozen_arms,
    validate_wave_arms,
    validate_wave_dependencies,
)

WINDOWS = ("2022-10", "2023-10")
PROOF = "a" * 64
LIVE = "big5_live"


@pytest.fixture
def historical_protocol(monkeypatch):
    # 旧调用方直接导入读取器，在这些用例内绑定历史 v1 原件。
    archived = Path(__file__).with_name("fixtures") / "m3_preregistration_v1.yaml"
    monkeypatch.setattr(m3_wave_spec, "load_protocol", partial(load_protocol, archived))


@pytest.fixture(scope="module")
def groups():
    return load_wave_groups()


def receipts(*names):
    # 这些仅是合成身份，不能把登记的不阻塞例外当真实门禁回执。
    return dict.fromkeys(("COV", "H07", "R1", "M2.06", "M2.07", "M2.08", "M3.01", *names), PROOF)


def frozen(group):
    return {arm: {window: {"model": "lin", "parameter": i} for window in WINDOWS}
            for i, arm in enumerate(group.arm_ids)}


@pytest.mark.usefixtures("historical_protocol")
def test_normal_wave_uses_repository_specs_and_passes(groups):
    group = groups["ARCH_VIEW_FAMILY"]
    assert "m306_card_odds" in groups and groups["m306_card_odds"].market == "cards"
    validate_wave_dependencies(group.stage, receipts(*group.evidence_ids), group=group)
    resolution = resolve_frozen_arms(group, LIVE, WINDOWS, frozen(group))
    validate_wave_arms(resolution, group.arm_ids)
    assert resolution.aliases == ()


@pytest.mark.usefixtures("historical_protocol")
def test_wave_dependencies_respect_parallel_slots_and_declared_exceptions(groups):
    prior = receipts("M3.02", "M3.03", "M3.05", "OD01", "Q017",
                     "frozen_common_legal_real_t20_validation_set", "DEP01", "Q024")
    # .04 与 .06 在同一个层次，不因为先后到达就互相阻塞。
    validate_wave_dependencies("M3.06", prior, group=groups["m306_card_odds"])
    validate_wave_dependencies("M3.04", prior)
    assert not any(group.stage == "M3.04" for group in groups.values())
    for missing in ("M3.05", "M3.03", "OD01", "M2.06"):
        with pytest.raises(WaveHold, match=re.escape(missing)):
            validate_wave_dependencies("M3.06", {**prior, missing: None},
                                       group=groups["m306_card_odds"])
    with pytest.raises(ValueError, match="无效冻结前置回执"):
        validate_wave_dependencies("M3.06", {**prior, "M3.05": "PASS"})


def test_over_budget_and_duplicate_literal_b1_reject(groups):
    arm_ids = ("B1", "A", "B", "C", "D", "E", "F")
    group = groups["ARCH_VIEW_FAMILY"]
    with pytest.raises(ValueError, match="4–6"):
        resolve_frozen_arms(replace(group, arm_ids=arm_ids), LIVE, WINDOWS, {})
    with pytest.raises(ValueError, match="重复"):
        resolve_frozen_arms(replace(group, arm_ids=("B1", "B1", "C", "D")), LIVE, WINDOWS, {})


def test_frozen_b1_alias_does_not_consume_a_slot(groups):
    group = groups["ARCH_MARKET_GROUPING"]
    aliases = frozen(group)
    aliases["GR_SHARED"] = {key: {"parameter": 0, "model": "lin"} for key in WINDOWS}
    resolved = resolve_frozen_arms(group, LIVE, WINDOWS, aliases)
    assert resolved.kept == ("B1", "GR_INDEPENDENT", "GR_MIXED", "GR_GOALS_CORNERS")
    assert resolved.aliases == (("GR_SHARED", "B1"),)
    validate_wave_arms(resolved, resolved.kept)
    with pytest.raises(ValueError, match="B1 重复"):
        validate_wave_arms(resolved, ("B1", "GR_SHARED", "GR_INDEPENDENT", "GR_MIXED"))


def test_only_equivalence_in_all_registered_windows_collapses(groups):
    group = groups["m305_cadence"]
    recipes = frozen(group)
    recipes["retrain_1m"][WINDOWS[0]] = recipes["B1"][WINDOWS[0]]
    assert "retrain_1m" in resolve_frozen_arms(group, LIVE, WINDOWS, recipes).kept
    recipes["retrain_1m"][WINDOWS[1]] = recipes["B1"][WINDOWS[1]]
    resolved = resolve_frozen_arms(group, LIVE, WINDOWS, recipes)
    assert len(resolved.kept) == 4 and ("retrain_1m", "B1") in resolved.aliases
    recipes["retrain_2m"] = recipes["B1"]
    with pytest.raises(WaveHold, match="不足 4"):
        resolve_frozen_arms(group, LIVE, WINDOWS, recipes)


def test_missing_window_or_runtime_identity_cannot_repair_budget(groups):
    group = groups["m305_cadence"]
    recipes = frozen(group)
    recipes["retrain_1m"].pop(WINDOWS[0])
    with pytest.raises(WaveHold, match="缺完整逐窗"):
        resolve_frozen_arms(group, LIVE, WINDOWS, recipes)
    recipes["retrain_1m"] = {window: {"model": "lin", "nested": {"arm_id": "I_AM_NOT_B1"}} for window in WINDOWS}
    with pytest.raises(ValueError, match="展示身份"):
        resolve_frozen_arms(group, LIVE, WINDOWS, recipes)


def make_row(key, season="2022-23", *, league="EPL", market="cards"):
    day = datetime(int(season[:4]), 10, 1, tzinfo=timezone.utc)
    candidate = f"{key}:{league}:{market}:FT:O:2.5"
    quote = LegalQuote(f"qt:{candidate}", candidate, key, league, market, day - timedelta(minutes=1),
                       "legal_real_t20")
    return WaveRow(candidate, key, league, market, season, day, day + timedelta(minutes=20),
                   quote, day - timedelta(minutes=1), day + timedelta(hours=3))


def admitted(groups, rows, purpose, seasons=None, **kw):
    label_cutoff = kw.pop("label_cutoff", datetime(2027, 1, 1, tzinfo=timezone.utc))
    return admit_wave_rows(rows, group=kw.pop("group", groups["m306_card_odds"]), product=LIVE,
                           purpose=purpose, declared_seasons=seasons or tuple(dict.fromkeys(x.season for x in rows)),
                           label_cutoff=label_cutoff, **kw)


@pytest.mark.usefixtures("historical_protocol")
def test_earlier_missing_cards_masked_but_earlier_real_cards_allowed_by_key(groups):
    seen = make_row(2**31 + 91, "2020-21")
    missing = replace(make_row(2**31 + 92, "2020-21", league="LIGUE1"), legal_quote=None)
    result = admitted(groups, [seen, missing], "train")
    assert result.eligible[0].league == "EPL" and result.eligible[0].season == "2020-21"
    assert type(result.eligible[0].fixture_id) is np.int64 and result.eligible[0].fixture_id == 2**31 + 91
    assert result.masked == ((2**31 + 92, missing.candidate_id, "MISSING_LEGAL_QUOTE"),)


@pytest.mark.parametrize("field,value", [("league", "LALIGA"), ("market", "corners"),
                                         ("fixture_id", 123), ("candidate_id", "other"),
                                         ("route", "closing_proxy")])
@pytest.mark.usefixtures("historical_protocol")
def test_cross_scope_quotes_or_training_proxies_cannot_admit_other_rows(groups, field, value):
    row = make_row(20)
    changed = replace(row, legal_quote=replace(row.legal_quote, **{field: value}))
    with pytest.raises(ValueError, match="跨候选"):
        admitted(groups, [changed], "selection")


@pytest.mark.parametrize("purpose", ["train", "selection"])
@pytest.mark.usefixtures("historical_protocol")
def test_stress_season_rejected_from_claim_and_actual_rows(groups, purpose):
    row = make_row(20, DEV_SEASONS[0])
    exposed = make_row(21, STRESS_SEASON)
    with pytest.raises(ValueError, match="只可作独立压测"):
        admitted(groups, [row], purpose, (row.season, STRESS_SEASON))
    with pytest.raises(ValueError, match="只可作独立压测"):
        admitted(groups, [row, exposed], purpose, (row.season,))
    assert admitted(groups, [exposed], "stress").eligible[0].season == STRESS_SEASON


@pytest.mark.usefixtures("historical_protocol")
def test_label_cutoff_and_late_capture_are_not_silently_legal(groups):
    row = make_row(20)
    result = admitted(groups, [row], "train", label_cutoff=row.label_ready_at)
    assert result.masked == ((20, row.candidate_id, "LABEL_NOT_READY_AT_CUTOFF"),)
    late = replace(row, legal_quote=replace(row.legal_quote, available_at=row.decision_at + timedelta(seconds=1)))
    with pytest.raises(ValueError, match="时点不合法"):
        admitted(groups, [late], "selection")


@pytest.mark.usefixtures("historical_protocol")
def test_common_selection_denominator_uses_exact_eligible_quote_keys(groups):
    lead, changed = make_row(20), make_row(21)
    baseline = admitted(groups, [lead, changed], "selection")
    alt_price = replace(changed, legal_quote=replace(changed.legal_quote, quote_id="other eligible quote"))
    alternate = admitted(groups, [lead, alt_price], "selection")
    assert common_wave_keys({"B1": baseline, "A": baseline, "B": alternate, "C": baseline}) == baseline.eligible[:1]
    empty = admitted(groups, [replace(lead, legal_quote=None)], "selection")
    with pytest.raises(WaveHold, match="无共同"):
        common_wave_keys({"B1": baseline, "A": baseline, "B": empty, "C": baseline})
    stress = admitted(groups, [make_row(22, STRESS_SEASON)], "stress")
    with pytest.raises(ValueError, match="Dev selection"):
        common_wave_keys({"B1": baseline, "A": baseline, "B": stress, "C": baseline})
    with pytest.raises(ValueError, match="不能混用"):
        common_wave_keys({"B1": baseline, "A": baseline, "B": replace(alternate, product="big5_early"),
                          "C": baseline})


@pytest.mark.parametrize("key", [0, -2, True, 1.5, 2**63])
@pytest.mark.usefixtures("historical_protocol")
def test_reject_int64_overflow_or_noncanonical_ids(groups, key):
    with pytest.raises(ValueError, match="正 Int64"):
        admitted(groups, [make_row(key)], "selection")
