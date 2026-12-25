"""Batch 4 零重训分析的结算掩码与评分恒等式。"""

import json

import numpy as np
import pandas as pd
import pytest

from scripts.analyze_m3_batch4_zero_retrain import (
    P5,
    UNIT_TO_IDX,
    build_market_baselines,
    historical_state_prior,
    legal_state_mask_for_rows,
    ordered_rps,
    quality_quantity_decomp,
    run_causal_calibration,
)
from products.settlement import settle


def test_legal_state_mask_matches_settlement_for_all_asian_lines():
    rows = []
    for line in (-2.75, -2.5, -2.25, -2.0, -0.5, -0.25, 0.0, 0.25, 0.5, 2.0, 2.25, 2.5, 2.75):
        for side in ("over", "under", "home", "away"):
            kind = "handicap" if side in ("home", "away") else "total"
            if kind == "total" and line < 0:
                continue
            rows.append({"line": line, "side_tag": side, "kind": kind, "is_star": 0})
    frame = pd.DataFrame(rows)
    mask = legal_state_mask_for_rows(frame)
    labels = ("全输", "半输", "走盘", "半赢", "全赢")

    for i, (line, side, kind, _) in enumerate(frame.itertuples(index=False, name=None)):
        values = range(-6, 7) if kind == "handicap" else range(7)
        if kind == "handicap":
            observed = {settle(value, -line, "over") for value in values}
        else:
            observed = {settle(value, line, side) for value in values}
        assert mask[i].tolist() == [label in observed for label in labels]

    invalid = pd.DataFrame([dict(line=-0.25, side_tag="over", kind="total", is_star=0)])
    with pytest.raises(ValueError, match="invalid kind/side/line"):
        legal_state_mask_for_rows(invalid)


def test_ordered_rps_matches_cumulative_five_state_definition():
    probs = np.array([[0.10, 0.20, 0.30, 0.15, 0.25], [0.05, 0.10, 0.15, 0.30, 0.40]])
    units = np.array([-0.5, 1.0])
    got = ordered_rps(probs, units)
    expected = []
    for p, unit in zip(probs, units):
        y_idx = UNIT_TO_IDX[float(unit)]
        obs_cdf = np.arange(4) >= y_idx
        expected.append(np.mean((np.cumsum(p)[:4] - obs_cdf) ** 2))
    np.testing.assert_allclose(got, expected)


def test_quality_quantity_decomposition_is_an_identity():
    cases = [(100, 12.5, 80, 9.0), (0, 0.0, 12, 2.5), (9, -1.5, 17, 4.0), (20, 3.0, 0, 0.0)]
    for n0, u0, n1, u1 in cases:
        result = quality_quantity_decomp(n0, u0, n1, u1)
        assert np.isclose(result["qty_contrib"] + result["qual_contrib"], result["delta_u"])


def calibration_rows():
    windows = pd.date_range("2024-08-01", periods=4, freq="MS", tz="UTC")
    rows = []
    for w, cutoff in enumerate(windows):
        for i in range(60):
            unit = 1.0 if i % 3 == 0 else -1.0
            prob = 0.15 + .7 * i / 60
            rows.append(dict(window_id=cutoff.strftime("%Y-%m"), window_cutoff_utc=cutoff,
                             ready_at=cutoff + pd.Timedelta(days=2), match_id=np.int64(2**32 + w*60 + i),
                             market_key="goal_line", side_tag="over", kind="total", line=2.5, is_star=0,
                             hk_odds=.8, unit=unit, y_unb=int(unit > 0), prob_unb=prob, ev_unit=2*prob-1,
                             **dict(zip(P5, (1-prob, 0., 0., 0., prob)))))
    return pd.DataFrame(rows)


def test_delayed_labels_and_cutoff_ties_cannot_change_historical_prior_or_calibration():
    frame = calibration_rows()
    cutoff = frame.window_cutoff_utc.max()
    is_current = frame.window_cutoff_utc.eq(cutoff)
    late = frame.window_id.eq("2024-10")
    frame.loc[late, "ready_at"] = cutoff
    frame.loc[late & frame.y_unb.eq(0), "ready_at"] += pd.Timedelta(seconds=1)
    mutated = frame.copy()
    mutated.loc[late, "unit"] *= -1
    mutated.loc[late, "y_unb"] = 1 - mutated.loc[late, "y_unb"]

    legal = legal_state_mask_for_rows(frame)
    outcomes = frame.unit.map(UNIT_TO_IDX).to_numpy(dtype=np.int64)
    changed = mutated.unit.map(UNIT_TO_IDX).to_numpy(dtype=np.int64)
    prior = historical_state_prior(frame, legal, outcomes)
    prior_mutated = historical_state_prior(mutated, legal, changed)
    np.testing.assert_array_equal(prior[is_current], prior_mutated[is_current])
    np.testing.assert_allclose(prior[is_current, 4], (40 + 1) / (120 + 2))

    result = run_causal_calibration(frame, "big5_early", "sample")
    assert result["eval_windows"] == 1 and result["eval_rows"] == 60
    assert result == run_causal_calibration(mutated, "big5_early", "sample")
    matured = mutated.copy()
    matured.loc[late, "ready_at"] = cutoff - pd.Timedelta(seconds=1)
    assert result != run_causal_calibration(matured, "big5_early", "sample")


def test_missing_opposite_quotes_stay_out_of_novig_metrics():
    frame = calibration_rows().iloc[:4].copy()
    quotes = frame.assign(opp_hk_odds=[1.2, .6, np.nan, np.nan])
    report = build_market_baselines(frame, quotes)
    for key in ("novig_implied", "legal_market_prior_5state"):
        assert report[key]["rows"] == report[key]["missing_rows"] == 2
        assert report[key]["coverage"] == 0.5
    p = (1 + np.array([1.2, .6])) / (2.8 + np.array([1.2, .6]))
    assert report["novig_implied"]["brier_unb"] == pytest.approx(np.mean((p - [1, 0]) ** 2))
    assert report["raw_implied"]["rows"] == 4
    assert build_market_baselines(frame, quotes.assign(opp_hk_odds=np.nan))["novig_implied"]["status"] == "NO_COVERAGE"
    only_one = quotes.assign(opp_hk_odds=[1.2, np.nan, np.nan, np.nan])
    single = build_market_baselines(frame, only_one)
    assert single["novig_implied"]["auc_unb"] is None
    json.dumps(single, allow_nan=False)


def test_calibration_requires_ev_and_maturity_evidence():
    frame = calibration_rows()
    with pytest.raises(KeyError, match="ev_unit"):
        run_causal_calibration(frame.drop(columns="ev_unit").assign(raw_score=0.), "big5_live", "sample")
    with pytest.raises(KeyError, match="ready_at"):
        run_causal_calibration(frame.drop(columns="ready_at"), "big5_live", "sample")
    late = frame.assign(ready_at=frame.window_cutoff_utc.max())
    assert run_causal_calibration(late, "big5_live", "sample")["status"] == "NO_MATURE_CALIBRATION"


def test_historical_state_prior_handles_early_ready_fallback_without_leakage():
    """若个别样本 ready_at 早于所属窗 cutoff，回退分支仍须严格按 (window < w) & (ready < cutoff) 零前视。"""
    frame = calibration_rows()
    # 人为将第 3 窗的 ready_at 设得早于第 2 窗 cutoff，强制触发 fallback 分支
    frame.loc[frame.window_id.eq("2024-10"), "ready_at"] = pd.Timestamp("2024-08-05T00:00:00Z")
    legal = legal_state_mask_for_rows(frame)
    outcomes = frame.unit.map(UNIT_TO_IDX).to_numpy(dtype=np.int64)
    prior = historical_state_prior(frame, legal, outcomes)
    # 2024-09 窗只能看到 2024-08 窗的 60 行（20 赢 / 40 输），绝不能看到 2024-10 窗
    w2 = frame.window_id.eq("2024-09").to_numpy()
    np.testing.assert_allclose(prior[w2, 4], (20 + 1) / (60 + 2))



@pytest.mark.parametrize("clock", ["early", "live", "live_missing_column"])
def test_d04_cached_ladders_match_per_cap_sorts(clock):
    from scripts.analyze_m3_batch4_zero_retrain import _capacity_ladders

    # 同场同分保留相反的市场输入顺序；非法低水高分不能抢占名额。
    df = pd.DataFrame([
        (2**34+i, market, "over", i//12, pd.NaT if i==3 else pd.Timestamp("2024-08-01T10:00Z")+pd.Timedelta(minutes=i%3),
         .99 if market=="x" else (.04,.2,.1,.2)[i%4], .57 if market=="x" else .83)
        for i in range(27) for market in ["z", "a", "x"]
    ], columns=["match_id","market_key","side_tag","sales_day","decision_at","score","hk_odds"]
    ).astype({"match_id":"int64"}).sample(frac=1, random_state=42)
    if clock=="live_missing_column":
        df = df.drop(columns="decision_at")
    sub = df.loc[df.hk_odds >= .60]
    threshold = np.where(sub.market_key=="a", .15, .03)
    got = {(pool,label): picks for pool,label,picks in _capacity_ladders(sub,"score",threshold,clock!="early")}
    for pool, cut in (("causal_q25_hk060",threshold), ("causal_abs005_hk060",.05),
                      ("oracle_daily_topN_hk060",None)):
        for cap in (1,2,3,5,10,None):
            if cut is None:
                if cap is None:
                    continue
                best = sub.sort_values(["score","match_id"], ascending=[False,True],kind="mergesort").drop_duplicates("match_id")
                cols,asc = ["sales_day","score"], [True,False]
            else:
                eligible = sub.loc[sub.score >= cut]
                best = eligible.sort_values(["score","match_id","market_key","side_tag"],
                    ascending=[False,True,True,True],kind="mergesort").drop_duplicates("match_id")
                cols,asc = (["sales_day","decision_at","score"],[True,True,False]) if clock=="live" else (["sales_day","score","match_id"],[True,False,True])
            want = best if cap is None else best.sort_values(cols,ascending=asc,kind="mergesort").groupby("sales_day",sort=False).head(cap)
            pd.testing.assert_frame_equal(got[pool,"unlimited" if cap is None else f"cap_{cap}"],want,check_exact=True)
    assert len(got)==17
