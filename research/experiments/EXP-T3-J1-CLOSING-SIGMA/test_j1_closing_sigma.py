"""J1 sigma 初筛的轻量边界与格式测试。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import run_j1_closing_sigma as exp


def test_antisymmetric_jitter_preserves_pair_sums_and_has_target_std() -> None:
    pairs = 3000
    ids = np.repeat(np.arange(pairs), 2)
    values = np.random.default_rng(4).uniform(-0.05, 0.05, size=pairs)
    skew = np.column_stack((values, -values)).reshape(-1)
    source = pd.DataFrame({"pair_id": ids, "mkt_water_skew": skew})
    changed = exp.apply_antisym_skew_jitter(source, sigma=0.020, rng=np.random.default_rng(42))
    got = changed["mkt_water_skew"].to_numpy()
    assert np.max(np.abs(got[::2] + got[1::2])) < 1e-12
    measured = float(np.std(got[::2] - values))
    assert 0.018 < measured < 0.022


def test_base_spec_has_no_builtin_jitter() -> None:
    from model.configs import get_spec

    assert float(get_spec("big5.closing_proxy_live.multi.v32_clean-v3.2.0").skew_jitter_sigma) == 0.0


def test_resume_path_skips_existing_atom(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(exp, "TMP_DIR", tmp_path)
    target = exp.task_path(0.020, "2025-26_2026-05", 42)
    target.parent.mkdir(parents=True)
    target.touch()
    assert exp.task_is_done(0.020, "2025-26_2026-05", 42)


def test_legacy_seed42_atom_is_compatible_with_raw_oof_store() -> None:
    from model.core.raw_oof_store import RawOOFStore
    import run_odds_shift_36w as base36

    windows = RawOOFStore(base36.L0_RAW_DIR).list_windows(base36.L0_MODEL_NAME)
    assert len(windows) == 36
    source = exp.BASE_TMP / f"{windows[0]}__s42.npz"
    with np.load(source) as atom:
        assert "cal_rounds" in atom.files and "fit_count" in atom.files
        spec = __import__("model.configs", fromlist=["get_spec"]).get_spec(base36.SPEC_NAME)
        for view in spec.views:
            for family in base36.EQUAL_6FAM:
                assert atom[f"va__{view}__{family}"].ndim == 1
                assert atom[f"cal__{view}__{family}"].ndim == 1

