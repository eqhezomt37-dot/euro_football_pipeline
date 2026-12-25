import numpy as np
import pandas as pd
import pytest

from bases import big5_parity as bp

MID = 2**31 + 19


def data(product="big5_live", mode="historical_parity"):
    ids = np.array([MID, MID, MID + 1, MID + 2, MID + 3], dtype=np.int64)
    # 替补只有 1.60 分，不能挤走同场正规 1.90；第三场只差一秒即跨销售日。
    candidates = pd.DataFrame(dict(
        match_id=ids, market_key=["total", "away_corner", "away_corner", "total", "total"],
        market=["全场大小球", "全场客队角球*", "全场客队角球*", "全场大小球", "全场大小球"],
        line=[2.5, 3.5, 4.5, 2.5, 2.5], side_tag="over", mcat=["goal", "corner", "corner", "goal", "goal"],
        kind=["total", "team_total", "team_total", "total", "total"], is_half=0, is_star=[0, 1, 1, 0, 0],
        price_origin=["observed", "model_derived", "model_derived", "observed", "observed"],
        season="2024-25", round_no=[7, 7, 7, 9, 4], hk_odds=[.8, .78, .9, .84, .9],
        unit=[1., 0., .5, -1., 1.], product=product, recipe=bp.RECIPES[product], accounting_mode=mode,
        kickoff_utc=["2025-01-03T03:59:59Z"] * 3 + ["2025-01-03T04:00:00Z"] * 2,
        available_at="2025-01-02T10:00:00Z", decision_at="2025-01-02T11:00:00Z"))
    if product == "big5_live":
        candidates["decision_at"] = pd.to_datetime(candidates.kickoff_utc, utc=True) - pd.Timedelta(minutes=20)
    preds = candidates[bp.KEY + bp.SCOPE].assign(zpen_gamma=.30 if product == "big5_early" else .15, score_policy=[1.90, 1.60, 1.60, 1.88, 3.00])
    return preds, candidates


def run(pred, cand, product="big5_live", mode="historical_parity"):
    early = product == "big5_early"
    thresholds = dict(threshold=1.85 if early else 1.82, zpen_gamma=.30 if early else .15, min_hk=.76)
    if not early:
        thresholds["away_corner_floor"] = 1.55
    return bp.replay_big5(pred, cand, product=product, thresholds=thresholds, watchlist=[],
                          accounting_mode=mode)


def test_live_book_and_fill():
    p, c = data()
    result = run(p.sample(frac=1, random_state=9), c)
    picks = result.ledger[result.ledger.selected]
    assert picks.match_id.dtype == np.int64
    assert list(zip(picks.match_id, picks.market_key)) == [(MID, "total"), (MID + 1, "away_corner"), (MID + 2, "total")]
    assert picks.sales_day.tolist() == ["2025-01-02", "2025-01-02", "2025-01-03"]
    assert result.metrics["picks"] == 3 and result.metrics["unbeaten_rate"] == 66.67
    assert result.metrics["pure_unit"] == .5 and result.metrics["pnl_u"] == .25
    assert result.metrics["max_dd_u"] == result.metrics["pure_unit_dd"] == 1.
    assert bp.compare_big5(result)["status"] == "BLOCKED"


def test_early_no_derived_corners():
    p, c = data("big5_early")
    book = run(p, c, "big5_early")
    assert book.recipe == "F1_tree75"
    assert set(book.ledger.loc[book.ledger.selected, "match_id"]) == {MID, MID + 2}
    assert not book.ledger.loc[book.ledger.market_key.eq("away_corner"), "eligible"].any()


def test_exact_drift_and_scope():
    p, c = data(mode="causal_fixed")
    original = run(p, c, mode="causal_fixed")
    changed = c.copy()
    changed.loc[0, "hk_odds"] = .88
    diff = bp.compare_big5(run(p, changed, mode="causal_fixed"), original)
    assert diff["status"] == "MISMATCH" and not diff["missing"] and not diff["extra"]
    assert diff["changed"] == {(MID, "total", 2.5, "over"): {"hk_odds": (.8, .88), "pnl_u": (.8, .88)}}
    identical = run(p, c.sample(frac=1, random_state=3), mode="causal_fixed")
    assert bp.compare_big5(identical, original)["status"] == "MATCH"
    with pytest.raises(ValueError, match="accounting_mode"):
        bp.compare_big5(run(*data()), original)


@pytest.mark.parametrize("mutation", ["dup", "missing", "wrong_recipe", "fractional_id", "nan_settle",
                                     "stress", "unknown_price", "late_quote"])
def test_fail_closed(mutation):
    p, c = data(mode="causal_fixed")
    if mutation == "dup":
        p = pd.concat([p, p.iloc[:1]])
    elif mutation == "missing":
        p = p.iloc[1:]
    elif mutation == "wrong_recipe":
        p.loc[0, "recipe"] = "F1_tree75"
    elif mutation == "fractional_id":
        p["match_id"] = p.match_id.astype(np.float64) + .25
    elif mutation == "nan_settle":
        c.loc[0, "unit"] = np.nan
    elif mutation == "stress":
        c.loc[0, "season"] = "2026-27"
    elif mutation == "unknown_price":
        c.loc[0, "price_origin"] = None
    else:
        c.loc[0, "available_at"] = "2025-01-03T03:59:50Z"
    with pytest.raises(ValueError):
        run(p, c, mode="causal_fixed")


@pytest.mark.parametrize("product,tree_w", [("big5_early", .25), ("big5_live", 1/6)])
def test_p2_consumes_frozen_window_contract(monkeypatch, tmp_path, product, tree_w):
    from infrastructure import replay
    _, c = data(product)
    def fake(track, arms, count, root, weights):
        assert track == ("early" if product == "big5_early" else "live_j1")
        assert count == 36 and root == tmp_path and [a.id for a in arms] == ["champion"]
        assert len(weights) == 6 and weights["xgb_reg"] == tree_w and sum(weights.values()) == pytest.approx(1.)
        return c.assign(score_champion=1.95), {"synthetic": True}
    monkeypatch.setattr(replay, "load_scores", fake)
    p2, receipt = bp.rebuild_big5_scores(tmp_path, product=product)
    assert p2.score_policy.eq(1.95).all() and receipt == {"synthetic": True}
    assert run(p2, c, product).metrics["picks"] > 0


def test_frozen_penalty_applied_once_even_after_peer_fails_water_gate():
    p, c = data()
    raw = p.drop(columns=["score_policy", "zpen_gamma"]).assign(
        score_raw_odd=[2., 1.6, 1.6, 1.88, 3.], peer_conflict_penalty=[2., 0., 0., 0., 0.])
    c.loc[1, "hk_odds"] = .7
    book = run(raw, c)
    first = book.ledger.loc[book.ledger.match_id.eq(MID) & book.ledger.market_key.eq("total")].iloc[0]
    assert first.score_policy == pytest.approx(1.7) and not first.selected
    with pytest.raises(ValueError, match="zpen_gamma"):
        run(p.assign(zpen_gamma=.3), c)


@pytest.mark.parametrize("star_dtype,expected", [
    ("float64", [0, 3, 4]),
    ("Int64", [0, 4]),
])
def test_replay_early_mask_preserves_sparse_indices_and_nullable_stars(star_dtype, expected):
    from infrastructure.replay import _eligibility

    # 旧布尔索引只排除 nullable 的未知角球；可空星标也不能误删非角球。
    _, frame = data("big5_early")
    frame = frame.assign(
        sales_week="2025-01", sales_day="2025-01-02",
        pair_id=["g1", "g2", "c1", "c2", "g3"], price_origin="observed", round_no=9,
        kind=["total", "total", "team_total", "team_total", "team_total"],
        mcat=["goal", "goal", "corner", "corner", "goal"], hk_odds=[.8, .75, .8, .8, .8],
    )
    frame["is_star"] = pd.array([0, 0, 1, None, None], dtype=star_dtype)
    active = dict(pool="all_20", min_hk=.76, min_season_round=5, early_drop_derived_corner=True)
    base, early, *_ = _eligibility(frame, active, "early")
    assert base.index.tolist() == [0, 2, 3, 4]
    assert early.index.tolist() == expected
    _, live, *_ = _eligibility(frame, active, "live_j1")
    assert live.index.tolist() == base.index.tolist()
