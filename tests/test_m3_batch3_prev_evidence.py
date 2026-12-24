import codecs

import numpy as np
import pandas as pd
import pytest

from products.settlement import settlement_pnl
from scripts import analyze_m3_batch3_prev_evidence as audit


def test_effective_windows_uses_actual_training_members():
    def fold(window, count, train_hash, start, months):
        return dict(window_id=window, train_rows=count, train_row_ids_hash=train_hash,
                    valid_row_ids_hash=f"valid-{window}", train_min_kickoff=start,
                    actual_hist_months=months, requested_hist_months=36)

    before = [fold("w1", 12, "same", "2019-08-01", 30), fold("w2", 20, "short", "2020-02-01", 36),
              fold("w3", 20, "first-set", "2020-02-01", 36)]
    after = [dict(before[0], requested_hist_months=48),
             dict(fold("w2", 24, "long", "2019-08-01", 42), requested_hist_months=48),
             dict(before[2], train_row_ids_hash="other-set", requested_hist_months=48)]
    assert audit.effective_windows(before, after[::-1]) == ["w2", "w3"]
    with pytest.raises(ValueError, match="验证成员"):
        audit.effective_windows(before, [dict(after[0], valid_row_ids_hash=None), *after[1:]])
    with pytest.raises(ValueError, match="validation population"):
        audit.effective_windows(before, [dict(after[0], valid_row_ids_hash="different"), *after[1:]])


def selection_fixture():
    # 第一条两侧相同，第二、三条是同场换方向，另有一条新增场次。
    rows = pd.DataFrame({
        "match_id": np.array([2**31 + 1, 2**31 + 2, 2**31 + 2, 2**32 - 1], dtype=np.int64),
        "market_key": ["goal_line", "corner_line", "corner_line", "card_line"],
        "side_tag": ["over", "over", "under", "under"],
        "mcat": ["goal", "corner", "corner", "card"],
        "sales_day": ["d1", "d2", "d2", "d2"], "line": [2., 9.25, 9.25, 4.5],
        "unit": [1., -.5, .5, -1.], "hk_odds": [.8, .7, .9, .8],
    })
    return rows.assign(y_unb=rows.unit.ge(0), _pnl=settlement_pnl(rows.unit, rows.hk_odds))


def test_ablation_selection_difference_closes_by_key_and_market():
    rows = selection_fixture()
    before, after = rows.iloc[[0, 1]], rows.iloc[[0, 2, 3]]
    out = audit.selection_diff(before, after)
    assert out["overlap_rate"] == .25
    assert out["baseline_retained_rate"] == .5
    assert [out[k]["rows"] for k in ("common", "only_baseline", "only_ablation")] == [1, 1, 2]
    assert out["only_ablation"]["by_mcat"]["corner"]["units"] == .5
    assert out["only_ablation"]["by_mcat"]["card"]["water_pnl"] == -1.
    for metric in ("units", "water_pnl"):
        assert out["delta_" + metric] == pytest.approx(out["ablation"][metric] - out["baseline"][metric])
        assert out["delta_" + metric] == pytest.approx(
            sum(out["only_ablation"]["by_mcat"][k][metric] - out["only_baseline"]["by_mcat"][k][metric]
                for k in audit.MCATS))
        ci = audit.pick_ci(rows, before, after, 32)[metric]
        assert ci["difference_mean"] == pytest.approx(out["delta_" + metric])
        assert ci["confidence_level"] == .95


def test_line_bins_and_settlement_rates_include_other_and_missing():
    lines = pd.Series([-2., -.5, -.25, .75, -1.125, 3., 3.5])
    assert audit.b2.line_bins(lines).tolist() == ["integer", "half", "quarter", "quarter", "other",
                                                 "integer", "half"]
    odds = np.full(len(lines), .8)
    unit = np.array([-1., -.5, 0., .5, 1., 0., 1.])
    skew = pd.Series([-.06, -.05, -.02, 0., .02, .05, np.nan])
    rows = pd.DataFrame({"match_id": np.arange(2**31, 2**31 + len(lines), dtype=np.int64),
                         "line_type": audit.b2.line_bins(lines), "skew_bin": audit.skew_bins(skew),
                         "mkt_water_skew": skew, "hk_odds": odds, "unit": unit,
                         "y_unb": unit >= 0, "_pnl": settlement_pnl(unit, odds)})
    out = audit.mechanism_rows(rows, rows)
    rates = out["total"]["settlement_rates"]
    assert list(rates) == ["loss", "half_loss", "push", "half_win", "win"]
    assert list(rates.values()) == pytest.approx([1/7, 1/7, 2/7, 1/7, 2/7])
    assert out["line_type"]["quarter"]["settlement_rates"]["half_win"] == .5
    assert out["line_type"]["other"]["settlement_rates"]["win"] == 1.
    assert out["skew_bin"]["missing"]["rows"] == 1
    assert [out["skew_bin"][k]["rows"] for k in audit.SKEW_BINS] == [1] * 6
    with pytest.raises(ValueError, match="非法五态"):
        audit.settlement_rates(rows.assign(unit=.25))


def test_large_int64_match_id_and_report_utf8_bom(tmp_path):
    rows = selection_fixture()
    keys = audit.water.key_index(rows.iloc[[0, 2, 3]])
    assert keys.get_level_values("match_id").dtype == np.dtype("int64")
    assert keys.get_level_values("match_id").tolist() == [2**31 + 1, 2**31 + 2, 2**32 - 1]
    report = {"title": "盘口证据", "notes": [], "match_id": keys.get_level_values("match_id").to_numpy(),
              "unavailable": np.nan}
    audit.write_report(tmp_path, "test", report, [])
    path = tmp_path / "test.json"
    assert path.read_bytes().startswith(codecs.BOM_UTF8)
    assert audit.ev.read_json(path) == {
        "title": "盘口证据", "notes": [], "match_id": [2**31 + 1, 2**31 + 2, 2**32 - 1], "unavailable": None}
    with pytest.raises(ValueError, match="int64"):
        audit.water.key_index(rows.iloc[[0]].astype({"match_id": "int32"}))


def test_paired_top25_and_prediction_on_effective_windows():
    rows = selection_fixture().assign(window_id=["w1", "w2", "w2", "w2"])
    before = rows.assign(_rank_score=[.8, .9, .2, .3], prob_unb=[.8, .9, .2, .3])
    after = rows.assign(_rank_score=[.8, .1, .9, .2], prob_unb=[.8, .1, .9, .2])
    out = audit.history_view(before, after, ["w2"], 16)
    assert out["candidates"] == 3
    assert out["top25"]["before"]["rows"] == out["top25"]["after"]["rows"] == 1
    assert out["top25"]["paired_ci"]["units"]["difference_mean"] == 1.
    assert out["prediction"]["paired_ci"]["unb_log_loss"]["ci_high"] < 0.
    assert out["prediction"]["paired_ci"]["mean_daily_rank_ic_unit"]["ci_low"] > 0.
    unit = audit.history_view(before.drop(columns="prob_unb"), after, ["w2"], 16)
    assert unit["prediction"]["before"]["unb_log_loss"] is None
    assert "unb_log_loss" not in unit["prediction"]["paired_ci"]
    assert audit.history_view(before, after, [], 16)["status"] == "NO_DIFFERENT_TRAINING_WINDOWS"
