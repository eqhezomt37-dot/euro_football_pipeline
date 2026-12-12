"""特征体检模块 explainability 合成测试。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.core.explainability import build_feature_audit


def test_dead_feature_after_pair_diff():
    df = pd.DataFrame({"pair_id": [1, 1, 2, 2], "season": ["a"] * 4, "mcat": ["goal"] * 4,
                       "unit": [1, 0, 1, 0], "dead": [3, 3, 8, 8], "alive": [1, -1, 2, -2]})
    audit = build_feature_audit(df, ["dead", "alive"], by_mcat=True)
    dead = audit[audit.feature.eq("dead")]
    assert dead.is_dead_after_diff.all()
    assert dead.pair_diff_std.eq(0).all()


def test_feature_audit_distinguishes_domain_and_pair_states():
    df = pd.DataFrame({
        "pair_id": [1, 1, 2, 2, 3, 3, 4, 4], "mcat": ["goal"] * 4 + ["card"] * 4,
        "unit": [1, 0] * 4, "card_clash_edge": [0, 0, 0, 0, 2, -2, 3, -3],
        "shared_pace_sum": [3, 3, 4, 4, 5, 5, 6, 6], "constant": [7] * 8,
        "missing": [np.nan] * 4 + [1, 2, 3, 4], "active": [1, -1, 2, -2, 3, -3, 4, -4],
    })
    audit = build_feature_audit(df, ["card_clash_edge", "shared_pace_sum", "constant", "missing", "active"])
    goal = audit[audit.mcat.eq("goal")].set_index("feature")
    card = audit[audit.mcat.eq("card")].set_index("feature")
    assert goal.loc["card_clash_edge", "audit_status"] == "not_applicable"
    assert card.loc["card_clash_edge", "audit_status"] == "active"
    assert goal.loc["shared_pace_sum", "audit_status"] == "cancelled_by_pair_diff"
    assert goal.loc["constant", "audit_status"] == "raw_constant"
    assert goal.loc["missing", "audit_status"] == "source_missing"
    assert not audit[(audit.feature == "card_clash_edge") & audit.mcat.eq("ALL")].is_dead_after_diff.any()


def test_feature_audit_dev_redline_and_target_free():
    df = pd.DataFrame({"season": ["2026-27"] * 4, "mcat": ["goal"] * 4,
                       "unit": [1, 0, 1, 0], "signal": [1, -1, 2, -2]})
    with pytest.raises(ValueError, match="Dev"):
        build_feature_audit(df, ["signal"])
    safe = build_feature_audit(df.drop(columns="unit"), ["signal"], target_free_only=True)
    assert safe.ic_mean.isna().all() and safe.icir.isna().all()
    assert safe.target_scope.eq("target_free").all()
