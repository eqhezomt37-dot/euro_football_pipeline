"""六格地图仅用合成场次；不加载真实底表、不拟合模型。"""
from datetime import datetime, timezone
from itertools import product

import numpy as np
import pytest

from infrastructure.executor import FixtureScope
from bases.research_base import CONFIG_PATH, expand_map, hypothesis_record, load_research_base, three_view_summary


def scope(year=2025, season="2025-26", day=1):
    return FixtureScope(np.int64(2**31 + day), datetime(year, 9, day, tzinfo=timezone.utc), season)


def cells(fixtures=None, role="fit", product_id="big5_live"):
    return expand_map(product_id=product_id, role=role, fixtures=[scope()] if fixtures is None else fixtures)


def test_six_cells_share_version_and_scope_but_have_independent_identities():
    a, b = scope(day=1), scope(day=2)
    assert isinstance(a.fixture_id, np.int64) and a.fixture_id > 2**31
    grid = cells([a, b])
    assert grid == cells([b, a])
    assert {(c.model, c.feature_set) for c in grid} == set(product(
        ["lightgbm", "logistic", "xgboost"], ["Full", "Slim"]))
    assert {c.config_sha256 for c in grid} == {load_research_base()[1]}
    assert len({c.cell_sha256 for c in grid}) == 6
    assert grid[0].scope_sha256 != cells([a])[0].scope_sha256
    assert all(c.clock == "live_t20" and c.accounting_mode == "causal_fixed" for c in grid)
    assert cells(product_id="big5_early")[0].clock == "early_1900"


@pytest.mark.parametrize("lane", ["ww_win_dd", "jc_big5_2x1", "zc_leadgen"])
def test_no_borrowing_big5_map(lane):
    with pytest.raises(ValueError, match="independent"):
        cells(product_id=lane)


@pytest.mark.parametrize("role", ["fit", "train", "calibrate", "select_params", "tune", "evaluate"])
@pytest.mark.parametrize("row", [scope(2025, "26/27"), scope(2026, "2025-26")])
def test_label_or_actual_utc_date_is_independently_sufficient_to_block(role, row):
    with pytest.raises(ValueError, match="stress-only"):
        cells([row], role=role)


def test_empty_duplicate_and_stress_roles():
    for bad in ([], [scope(), scope()]):
        with pytest.raises(ValueError):
            cells(bad)
    grid = cells([scope(2026, "2026-27")], role="read_only_stress")
    assert {c.accounting_mode for c in grid} == {"read_only_stress"}
    with pytest.raises(ValueError, match="role"):
        cells(role="promote")


@pytest.mark.parametrize("old,new", [
    ("read_only_stress_only: true", "read_only_stress_only: false"),
    ("[lightgbm, logistic, xgboost]", "[lightgbm, logistic, logistic]"),
    ("history_months: 36", "history_months: 24"),
    ("market_pool: ALL_20", "market_pool: ALL_21"),
    ("independent_pending", "inherit_big5"),
    ("status: frozen_v1", "status: frozen_v1\nstatus: confirmed"),
    ("  read_only_stress_only: true", "  read_only_stress_only: true\n  train_allowed: true"),
])
def test_strict_yaml(tmp_path, old, new):
    s = CONFIG_PATH.read_text(encoding="utf-8")
    assert old in s
    path = tmp_path / "research_base_v1.yaml"
    path.write_text(s.replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError):
        load_research_base(path)


def arguments():
    return dict(question_id="Q-01", hypothesis="Slim 降成本但保持预测效果", cell=next(c for c in cells(role="evaluate")
                if (c.model, c.feature_set) == ("logistic", "Slim")),
                baseline_version="v0", candidate_version="v0-test1",
                baseline_recipe={"feature_set": "Full", "model": "logistic"},
                candidate_recipe={"feature_set": "Slim", "model": "logistic"},
                evidence_sha256="0" * 64, outcome="locally_effective_product_not_adopted",
                views=three_view_summary(probabilities=[.2, .8], outcomes=[0, 1],
                                         stability={"max_dd": 1.5}, product_metrics={"unbeaten": .5}),
                pareto=dict(role="异质备选", cost="单线程", state="dormant",
                            dormancy_reason="产品侧未改善", wake_condition="同池新增独立赛季"))


def test_distinct_axes_and_local_gain_without_adoption():
    record = hypothesis_record(**arguments())
    assert set(record["views"]) == {"prediction", "stability", "product"}
    assert record["views"]["prediction"]["brier"] == pytest.approx(.04)
    assert record["outcome"] == "locally_effective_product_not_adopted"
    assert record["production_state"] == "unchanged" and record["pareto"]["state"] == "dormant"
    assert record["changed_fields"] == ["feature_set"]


def test_interaction_is_versioned_whole_recipe_retest_not_sum_of_gains():
    args = arguments()
    args.update(candidate_recipe={"feature_set": "Slim", "model": "lightgbm"}, outcome="pending")
    args["cell"] = next(c for c in cells(role="evaluate") if (c.model, c.feature_set) == ("lightgbm", "Slim"))
    with pytest.raises(ValueError, match="new candidate"):
        hypothesis_record(**{**args, "candidate_version": args["baseline_version"]})
    with pytest.raises(ValueError, match="pending"):
        hypothesis_record(**{**args, "outcome": "candidate"})
    result = hypothesis_record(**args)
    assert result["validation"] == "whole_recipe_retest_required"
    assert result["changed_fields"] == ["feature_set", "model"]
    assert result["baseline_recipe_sha256"] != result["candidate_recipe_sha256"]


def test_dormancy_requires_reason_and_nonfinite_view_rejected():
    args = arguments()
    args["pareto"]["dormancy_reason"] = ""
    with pytest.raises(ValueError, match="reason"):
        hypothesis_record(**args)
    with pytest.raises(ValueError, match="finite"):
        three_view_summary(probabilities=[.5], outcomes=[1], stability={"dd": np.nan},
                           product_metrics={"count": 1})


def test_stress_only_cells_cannot_produce_selection_evidence():
    args = arguments()
    args["cell"] = cells([scope(2026, "26/27")], role="read_only_stress")[0]
    with pytest.raises(ValueError, match="exposed evidence"):
        hypothesis_record(**args)


def test_other_cell_or_fit_cannot_label_evaluation_evidence():
    args = arguments()
    with pytest.raises(ValueError, match="evaluated cell"):
        hypothesis_record(**{**args, "cell": cells(role="evaluate")[0]})
    with pytest.raises(ValueError, match="Dev evaluation"):
        hypothesis_record(**{**args, "cell": cells(role="fit")[0]})


def test_frozen_v1_exact_feature_widths_and_no_forbidden_columns():
    cfg, _ = load_research_base()
    assert (cfg["version"], cfg["status"], cfg["seeds"]) == ("research_base_v1", "frozen_v1", [42, 2024])
    for name, widths in (("big5_early", (43, 17)), ("big5_live", (54, 30))):
        full, slim = (cfg["tracks"][name][k] for k in ("full_features", "slim_features"))
        assert (len(set(full)), len(set(slim))) == widths and set(slim) <= set(full)
        assert not {"tm_injury_loss_dir", "tm_fresh_injury_dir", "tm_susp_loss_dir",
                    "open_bm_spread", "open_line_shift_abs", "has_ev11_mask",
                    "is_bookmaker_crown", "has_live_xi_mask"}.intersection(full)
        assert name != "big5_early" or not any(c.startswith("live_") for c in full)


@pytest.mark.parametrize("old,new", [
    ("tgt_unit_mean,", "tm_injury_loss_dir,"), ("margin_sharpe,", "margin_mean,"),
    ("window_count: 31", "window_count: 32"), ("0.0001", "0.0002"), ("42, 2024", "42, 42"),
    ("closing_J1_proxy_not_true_T20", "real_t20"), ("margin_mean, margin_sharpe", "margin_sharpe, margin_mean"),
])
def test_frozen_v1_rejects_mutated_recipe(tmp_path, old, new):
    raw = CONFIG_PATH.read_text(encoding="utf-8")
    assert old in raw
    path = tmp_path / CONFIG_PATH.name
    path.write_text(raw.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ValueError):
        load_research_base(path)
