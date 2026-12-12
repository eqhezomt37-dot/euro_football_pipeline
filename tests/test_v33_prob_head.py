from __future__ import annotations

import sys
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/experiments/EXP-V33-PROB-HEAD"))

from model.core.settlement_probability_head import SettlementProbabilityHead, contract_support
from run_v33_prob_lab import phys_incompatible


def _training_rows(count: int = 220) -> pd.DataFrame:
    # 每场仅保留 canonical Over 合同；整数盘的边界走盘率固定为可学习标签。
    return pd.DataFrame({
        "match_id": [f"m{i}" for i in range(count)],
        "mcat": ["goal"] * count,
        "z": np.linspace(-1.0, 1.0, count),
        "line": [1.0] * count,
        "side_tag": ["over"] * count,
        "unit": [0.0 if i % 4 == 0 else 1.0 if i % 2 else -1.0 for i in range(count)],
        "hk_odds": [0.9] * count,
        "is_half": [0] * count,
    })


def _prediction(side: str = "over", line: float = 1.0, z: float = 0.4) -> pd.DataFrame:
    return pd.DataFrame({"match_id": ["new"], "mcat": ["goal"], "z": [z], "line": [line],
                         "side_tag": [side], "hk_odds": [0.9], "is_half": [0]})


def test_integer_dual_unbeaten_identity_preserves_push_probability():
    head = SettlementProbabilityHead().fit(_training_rows())
    over = head.predict(_prediction("over"))
    under = head.predict(_prediction("under", z=-0.4))
    assert np.isclose(over.loc[0, "r"], under.loc[0, "r"])
    assert np.isclose(over.loc[0, "p_unb"] + under.loc[0, "p_unb"], 1.0 + over.loc[0, "r"])


def test_support_boundaries_quarter_duals_and_nonnegative_degeneracy():
    assert contract_support(0.5, "over").boundary == 0.0
    assert contract_support(0.5, "over").states == (-1.0, 1.0)
    assert contract_support(0.25, "over").boundary == -0.5
    assert contract_support(0.25, "under").boundary == 0.5
    assert contract_support(0.75, "over").boundary == 0.5
    assert contract_support(0.75, "under").boundary == -0.5


def test_live_f2_reader_needs_only_readonly_fd_and_odds_tables(tmp_path):
    from model.features.v33_micro_features import FD_COLS, SIDE_KEYS, build_f2_features

    db_path = tmp_path / "f2.sqlite3"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE fd_matches (" + ",".join(f'"{name}" TEXT' for name in FD_COLS) + ")")
        conn.execute("CREATE TABLE web_odds_5d (fixture_id TEXT, fd_match_id TEXT)")
    decision = pd.DataFrame([{
        "match_id": "5Dollar-future", "track": "live", "decision_as_of_utc": "2026-12-07T10:00:00Z",
        "market_key": "corner_line", "target_team": "", "is_half": 0, "side_tag": "over",
        "line": 9.5, "snapshot_id": "snap", "mcat": "corner", "kind": "total",
    }], columns=[*SIDE_KEYS, "mcat", "kind"])
    out = build_f2_features(decision, db_path)
    assert out.loc[0, "match_id"] == "5Dollar-future"
    assert out.loc[0, "foul_supply_demand_edge"] == 0.0
    assert out.loc[0, "foul_supply_demand_edge_valid"] == 0
    assert contract_support(0.0, "over").states == (0.0, 1.0)
    assert contract_support(0.25, "over").states == (-0.5, 1.0)
    head = SettlementProbabilityHead().fit(_training_rows())
    half = head.predict(_prediction("over", 0.5))
    over_quarter = head.predict(_prediction("over", 0.25))
    under_quarter = head.predict(_prediction("under", 0.25, z=-0.4))
    assert half.loc[0, "r"] == 0.0
    assert set(half.loc[0, "states"]) == {-1.0, 1.0}
    assert set(over_quarter.loc[0, "states"]) == {-0.5, 1.0}
    assert set(under_quarter.loc[0, "states"]) == {-1.0, 0.5}


def test_prefix_fit_is_invariant_to_future_rows_and_cold_start_is_safe():
    history = _training_rows(220)
    history["decision_as_of_utc"] = pd.Timestamp("2025-01-01", tz="UTC")
    history["ready_at"] = pd.Timestamp("2025-01-02", tz="UTC")
    cutoff = pd.Timestamp("2025-02-01", tz="UTC")
    future = _training_rows(20)
    future["match_id"] = [f"future{i}" for i in range(len(future))]
    future["decision_as_of_utc"] = pd.Timestamp("2025-03-01", tz="UTC")
    future["ready_at"] = pd.Timestamp("2025-03-02", tz="UTC")
    first = SettlementProbabilityHead().fit_prefix(history, cutoff).predict(_prediction())
    extended = SettlementProbabilityHead().fit_prefix(pd.concat([history, future]), cutoff).predict(_prediction())
    assert np.allclose(first[["r", "t", "p_unb", "ev"]], extended[["r", "t", "p_unb", "ev"]])
    cold = SettlementProbabilityHead().fit(_training_rows(199)).predict(_prediction())
    assert cold.loc[0, "cold_start"]
    assert np.isnan(cold.loc[0, "p_unb"])


def test_phys_veto_proves_contradiction_and_keeps_compatible_contracts():
    impossible_total = pd.Series({"market_key": "asian_total", "side_tag": "under", "line": 3.0, "target_team": ""})
    impossible_home = pd.Series({"market_key": "home_team_total", "side_tag": "over", "line": 5.0, "target_team": "home"})
    compatible_total = pd.Series({"market_key": "asian_total", "side_tag": "over", "line": 5.0, "target_team": ""})
    assert phys_incompatible(impossible_total, impossible_home) is True
    assert phys_incompatible(compatible_total, impossible_home) is False
