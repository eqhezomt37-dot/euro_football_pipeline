"""V2 E0 内存生命周期优化的逐位基准回归。"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import model.core.v2_engine as engine


FAMILY_WEIGHTS = {
    "lin_reg": 0.20, "cls_bin": 0.15, "cls_bt": 0.10, "krr_nys": 0.15,
    "lgb_reg": 0.15, "xgb_reg": 0.15, "lgb_cls": 0.10,
}
VIEWS = ("L6d", "L3c", "L6c")

# 2026-12-02 修改前，以固定种子 20261202 和单线程资源配置拟合所得。
REFERENCE_SCORES = {
    False: np.array([
        0.12636591361015145, -0.12636591361015145, -0.20878046649578885, 0.20878046649578885,
        0.0018729814667527113, -0.0018729814667527113, 0.06522228304288995, -0.06522228304288995,
        0.019375097386957703, -0.019375097386957703, -0.010637904022795549, 0.010637904022795549,
        0.016419667213911443, -0.016419667213911443, 0.3371695984952395, -0.3371695984952395,
        -0.328472189140592, 0.328472189140592, 0.22776475200576884, -0.22776475200576884,
        0.3714304704535345, -0.3714304704535345, 0.06334082194288995, -0.06334082194288995,
    ]),
    True: np.array([
        0.1477579532330297, -0.1477579532330297, -0.244124174970367, 0.244124174970367,
        0.0021900518902950917, -0.0021900518902950917, 0.07626353319720369, -0.07626353319720369,
        0.022655039257022475, -0.022655039257022475, -0.012438757258123538, 0.012438757258123538,
        0.01919929473845182, -0.01919929473845182, 0.3942478500947331, -0.3942478500947331,
        -0.3840780869999387, 0.3840780869999387, 0.26632224318676906, -0.26632224318676906,
        0.4343086241746343, -0.4343086241746343, 0.07406356618614658, -0.07406356618614658,
    ]),
}


def _synthetic_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(20261202)
    rows = []
    for rnd in range(1, 9):
        for mcat in ("goal", "corner", "card"):
            for kind in ("total", "hcap"):
                for star in (0, 1):
                    pair_id = f"{rnd}-{mcat}-{kind}-{star}"
                    f1, f2 = rng.normal(size=2)
                    outcome = int((rnd + len(mcat) + star) % 2 == 0)
                    for side, sign in (("home", 1), ("away", -1)):
                        rows.append({
                            "match_id": f"m-{rnd}-{mcat}", "pair_id": pair_id, "side_tag": side,
                            "mcat": mcat, "kind": kind, "is_half": (rnd + star) % 2,
                            "is_star": star, "pool_tag": "Derived_Star" if star else "Real_Asian",
                            "rel_round": rnd, "kickoff_utc": f"2026-{rnd:02d}-01T00:00:00Z",
                            "f1": sign * f1 + rnd * 0.03, "f2": sign * f2 - rnd * 0.02,
                            "unit": sign * (1.0 if outcome else -1.0),
                            "y_win": int(outcome if sign == 1 else not outcome),
                            "y_unb": int(outcome if sign == 1 else not outcome), "y_push": 0,
                        })
    frame = pd.DataFrame(rows)
    return frame[frame.rel_round < 8].reset_index(drop=True), frame[frame.rel_round == 8].reset_index(drop=True)


def _spec() -> SimpleNamespace:
    return SimpleNamespace(
        name="e0_mem_test", feature_set="synthetic", components=(), seeds=(2718,),
        family_weights=FAMILY_WEIGHTS, decay=0.9, views=VIEWS, si_pow=0.2,
        use_tanh=True, zpen_gamma=0.0,
    )


@pytest.mark.parametrize("fit_ref_scales", (False, True))
def test_spec_bundle_matches_preoptimization_scores(monkeypatch, fit_ref_scales):
    monkeypatch.setattr(engine, "get_feature_set", lambda _name: (["f1", "f2"], {}))
    train, valid = _synthetic_data()
    bundle = engine.fit_v2_spec_bundle(
        train, _spec(), fit_ref_scales=fit_ref_scales,
        resource_mode="eco", n_jobs=1, group_workers=1,
    )
    score = engine.predict_v2_spec_bundle(bundle, valid)
    assert np.max(np.abs(score - REFERENCE_SCORES[fit_ref_scales])) <= 1e-12
    timings = bundle["meta"]["family_timings_sec"]
    assert set(FAMILY_WEIGHTS).issubset(timings)
    assert "fit_ref_scales" in timings
    assert all(np.isfinite(value) and value >= 0 for value in timings.values())


def test_spec_bundle_prediction_is_repeatable(monkeypatch):
    monkeypatch.setattr(engine, "get_feature_set", lambda _name: (["f1", "f2"], {}))
    train, valid = _synthetic_data()
    first = engine.fit_v2_spec_bundle(train, _spec(), fit_ref_scales=False,
                                      resource_mode="eco", n_jobs=1, group_workers=1)
    second = engine.fit_v2_spec_bundle(train, _spec(), fit_ref_scales=False,
                                       resource_mode="eco", n_jobs=1, group_workers=1)
    diff = np.max(np.abs(engine.predict_v2_spec_bundle(first, valid)
                         - engine.predict_v2_spec_bundle(second, valid)))
    assert diff == 0.0
