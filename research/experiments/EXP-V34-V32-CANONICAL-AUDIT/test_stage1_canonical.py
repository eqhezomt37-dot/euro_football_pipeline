from __future__ import annotations

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for path in (ROOT, ROOT / "code", ROOT / "research/experiments/EXP-V33-ODDS-SHIFT"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import run_odds_shift_36w as base36
import stage1_canonical as stage1
from model.configs import get_spec
from model.core.feature_sets import get_feature_set
from model.core.raw_oof_store import RawOOFStore


def test_stage1_contract_is_canonical_and_isolated() -> None:
    cols, _ = get_feature_set(get_spec(base36.SPEC_NAME).feature_set)
    assert set(("state_adj_event_edge", "state_adj_corner_shift", "ad_event_edge")) <= set(cols)
    assert float(get_spec(base36.SPEC_NAME).skew_jitter_sigma) == 0.0
    assert stage1.SIGMAS == (0.008,)
    assert stage1.CANONICAL.resolve().is_relative_to(HERE.resolve())
    assert stage1.TMP_DIR.resolve().is_relative_to(HERE.resolve())
    assert stage1.RAW_DIR.resolve().is_relative_to(HERE.resolve())
    assert len(RawOOFStore(base36.L0_RAW_DIR).list_windows(base36.L0_MODEL_NAME)) == 36
    assert len(RawOOFStore(HERE / "../EXP-T3-J1-CLOSING-SIGMA/raw_oof").list_windows("J1_s008_seed42")) == 36
