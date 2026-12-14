"""EXP-V34-NORTHSTAR-VERIFY 轻量口径对齐与单调性不变量单测。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/experiments/EXP-V34-NORTHSTAR-VERIFY"))

from model.core.raw_oof_store import RawOOFStore
from scripts.eval_benchmark import (
    ACTIVE_PATH,
    EARLY_NAME,
    EARLY_OOF_DIR,
    J1_NAME,
    J1_OOF_DIR,
    _zpen_parts,
)
import run_v34_northstar as v34


def test_base_specs_weights_and_views() -> None:
    """校验底座视角数与族权重配置符合设计预期。"""
    assert len(v34.ALL_VIEWS) == 6
    assert len(v34.VIEWS_NO_LFH) == 5
    assert "Lfh" not in v34.VIEWS_NO_LFH
    tree_sum = sum(v34.WEIGHT_TREE75[k] for k in ("lgb_reg", "xgb_reg", "lgb_cls"))
    other_sum = sum(v34.WEIGHT_TREE75[k] for k in ("lin_reg", "cls_bt", "krr_nys"))
    assert np.isclose(tree_sum, 0.75, atol=1e-12)
    assert np.isclose(other_sum, 0.25, atol=1e-12)


def test_single_window_f0_matches_eval_benchmark_bit_for_bit() -> None:
    """单窗重放现役 F0 底座必须与 scripts/eval_benchmark._zpen_parts 误差 <= 1e-12。"""
    for track, oof_dir, arm_name in (
        ("live_j1", J1_OOF_DIR, J1_NAME),
        ("early", EARLY_OOF_DIR, EARLY_NAME),
    ):
        store = RawOOFStore(oof_dir)
        windows = sorted(store.list_windows(arm_name))
        assert len(windows) == 36
        # 抽一个有充分校准样本的中后段窗口校验逐行数值等价。
        sample_w = windows[20]
        stored = store.load_window_raw(arm_name, sample_w)
        ref_raw, ref_pen = _zpen_parts(stored["valid_raw"], stored["cal_tail_raw"], stored["metadata"], track)
        views, fw, _ = v34.BASE_SPECS["F0_eq6"]
        got_raw, got_pen, err = v34.compute_window_base_scores(
            stored["valid_raw"], stored["cal_tail_raw"], stored["metadata"], views, fw, verify_gamma_030=True
        )
        assert err <= 1e-12
        assert float(np.max(np.abs(got_raw - ref_raw))) <= 1e-12
        assert float(np.max(np.abs(got_pen - ref_pen))) <= 1e-12


def test_gate_monotonicity_invariant() -> None:
    """不变量校验：门槛越高，同底座同配置下选出注数必须单调不增。"""
    active = json.loads(ACTIVE_PATH.read_text(encoding="utf-8"))
    store = RawOOFStore(J1_OOF_DIR)
    sample_w = sorted(store.list_windows(J1_NAME))[25]
    stored = store.load_window_raw(J1_NAME, sample_w)
    valid = stored["valid_raw"]
    cal = stored["cal_tail_raw"]
    meta = stored["metadata"]
    views, fw, _ = v34.BASE_SPECS["F0_eq6"]
    raw, pen, _ = v34.compute_window_base_scores(valid, cal, meta, views, fw)
    frame = valid.loc[:, [c for c in valid.columns if not c.startswith("comp__")]].copy()
    frame["match_id"] = frame["match_id"].astype("int64")
    frame["round_no"] = 10
    frame["sales_day"] = "2025-10-01"
    frame["sales_week"] = "2025-W40"
    frame["s15"] = raw - 0.15 * pen
    watch6 = frozenset(active.get("watchlist_only_markets") or [])
    counts = []
    for gate in v34.LIVE_GATES:
        picks = v34._select_variants(frame, active, [("g", "s15", watch6)], score_min=gate)["g"]
        counts.append(len(picks))
    assert counts == sorted(counts, reverse=True)
