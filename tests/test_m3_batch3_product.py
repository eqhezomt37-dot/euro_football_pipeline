from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from products.settlement import settlement_pnl
from scripts import analyze_m3_batch3_product as product


def candidates(scores, decisions, *, water=None, units=None, markets=None):
    n = len(scores)
    decision = pd.Series(pd.to_datetime(decisions, utc=True, format="ISO8601"))
    hk = np.asarray(water if water is not None else [.90] * n, dtype=np.float64)
    unit = np.asarray(units if units is not None else [1.] * n, dtype=np.float64)
    market = markets if markets is not None else ["goal_line"] * n
    return pd.DataFrame({
        "match_id": np.arange(2**31 + 1, 2**31 + 1 + n, dtype=np.int64), "market_key": market,
        "market": market, "market_name": ["全场大小球"] * n, "side_tag": "over", "line": 2.5,
        "raw_score": scores, "score_policy": scores, "hk_odds": hk, "unit": unit, "y_unb": unit >= 0,
        "_pnl": settlement_pnl(unit, hk), "decision_at": decision,
        "ready_at": decision + pd.Timedelta(hours=3), "sales_day": decision.dt.strftime("%Y-%m-%d"),
        "window_id": "2023-24_" + decision.dt.strftime("%Y-%m"), "season": "2023-24",
        "season_round": 10, "round_no": 10, "mcat": "goal", "kind": "total", "is_half": 0,
        "pool_tag": "Real_Asian", "price_origin": "observed", "is_star": 0,
    })


def test_live_capacity_keeps_earliest_and_uses_key_for_ties():
    rows = candidates([.2, .9, .6, .1], ["2024-02-01 12:00", "2024-02-01 18:00",
                                         "2024-02-01 12:00", "2024-02-02 12:00"])
    # 所有单先过独立门槛，并打乱输入顺序模拟底表按其他字段排列。
    passed = product.one_pick(rows.iloc[[1, 2, 3, 0]].loc[lambda r: r.raw_score.gt(.05)])
    result = product.daily_cap(passed, "big5_live", 1)
    assert result.match_id.tolist() == rows.match_id.iloc[[0, 3]].tolist()
    assert product.daily_cap(passed, "big5_live", 2).match_id.tolist() == rows.match_id.iloc[[0, 2, 3]].tolist()
    assert product.daily_cap(passed, "big5_early", 1).match_id.tolist() == rows.match_id.iloc[[1, 3]].tolist()


def test_history_quantile_and_standardization_do_not_use_current_or_future_scores():
    rows = candidates([-.10, .30, 2., .40, .20, 3.], ["2024-01-13", "2024-01-14", "2024-02-28",
                                                      "2024-03-02", "2024-03-03", "2024-04-02"])
    # 2 月这场在 3 月第一次决策时恰好成熟，只能进第二次决策的分位历史。
    rows.loc[2, "ready_at"] = rows.loc[3, "decision_at"]
    current = rows.window_id.eq("2023-24_2024-03")
    mutated = rows.copy()
    mutated.loc[[4, 5], "raw_score"] = [-100., 100.]
    expected = product.historical_quantile(rows)
    pd.testing.assert_series_equal(expected.loc[current], product.historical_quantile(mutated).loc[current])
    assert expected.loc[0:1].isna().all()
    assert expected.loc[3] == pytest.approx(.20)
    assert expected.loc[4] == pytest.approx(1.15)
    z, _ = product.ev.standardized_scores(rows, "UNIT")
    changed_z, _ = product.ev.standardized_scores(mutated, "UNIT")
    assert z.loc[3] == pytest.approx(1.5)
    assert changed_z.loc[3] == pytest.approx(z.loc[3])
    # 同窗被篡改行用相同均值及标准差转换，输入差只按原历史尺度传播。
    assert changed_z.loc[4] - z.loc[4] == pytest.approx((-100. - .20) / .20)


def test_profit_day_denominators_and_counts_include_empty_days():
    days = ["2024-01-01 12:00", "2024-01-01 13:00", *[f"2024-01-{i:02d}" for i in range(2, 11)]]
    rows = candidates([.10] * len(days), days, water=[1.60, .9, .9, *[.9] * 8],
                      units=[.5, -.5, 1., *[-1.] * 8])
    selected = rows.iloc[:3]
    result = product.capacity_metrics(selected, rows)
    assert result["legal_days"] == 10
    assert result["active_days"] == 2
    assert result["net_profit_day_rate_all"] == .2
    assert result["net_profit_day_rate_active"] == 1.
    assert result["unit_profit_day_rate_all"] == .1
    assert result["unit_profit_day_rate_active"] == .5
    assert result["daily_pick_frequency"]["0"] == {"days": 8, "share": .8}
    assert result["daily_pick_frequency"]["1"] == {"days": 1, "share": .1}
    assert result["daily_pick_frequency"]["2"] == {"days": 1, "share": .1}
    assert result["by_season"]["2023-24"]["units"] == 1.
    empty = product.capacity_metrics(rows.iloc[:0], rows)
    assert empty["net_profit_day_rate_all"] == 0.
    assert empty["unit_profit_day_rate_active"] is None
    assert empty["daily_pick_frequency"]["0"] == {"days": 10, "share": 1.}


def test_water_grid_keeps_common_budget_and_int64():
    rows = candidates([3., 2.8, 2.6, 2.5], ["2024-01-01"] * 4, water=[.74, .76, .80, .89])
    cfg = product.ev.Big5LivePolicy()
    result = product.water_analysis(rows, rows, "big5_live", cfg)
    edges = {(d["from_hk"], d["to_hk"]): d for d in result["adjacent"]["all20"]}
    assert edges[.75, .76]["zero_candidate_difference"] is True
    assert edges[.75, .76]["removed_share"] == 0.
    assert edges[.70, .75]["removed_rows"] == 1
    assert edges[.70, .75]["removed_share"] == .25
    assert edges[.76, .80]["removed_rows"] == 1
    assert all(level["top25_fixed"]["rows"] == 1 for level in result["grid"].values())
    assert result["grid"]["0.76"]["natural"]["rows"] == 3
    picks = product.one_pick(product.water_gate(rows, .76))
    assert picks.match_id.dtype == np.dtype("int64")
    assert picks.match_id.min() == 2**31 + 2


def test_cli_writes_both_reports_from_synthetic_oof(tmp_path, monkeypatch):
    rows = candidates([-.10, .10, .14, .25, .30, .21], ["2024-01-02", "2024-01-03", "2024-02-04",
                                                          "2024-02-05", "2024-03-01", "2024-03-02"])
    scores = {"C1": np.array([.40, .45, .60, .76, .85, .65]),
              "pred_unit": rows.raw_score.to_numpy(), "ev_unit": rows.raw_score.to_numpy() - .01}
    sources = {k: {"experiment": k, "seeds": [42, 2024], "clock": "early_1900",
                   "maturity_evidence": "explicit_publication"} for k in scores}
    spec = tmp_path / "input.json"
    spec.write_text(json.dumps({"tracks": {"big5_early": {k: k for k in scores}}}), encoding="utf-8-sig")

    def load(paths, lane, cfg):
        assert paths == {k: tmp_path / k for k in scores}
        return rows, scores, sources

    monkeypatch.setattr(product, "load_lane", load)
    product.main(["--oof-spec", str(spec), "--out-dir", str(tmp_path), "--tracks", "big5_early", "--n-boot", "20"])
    summary = tmp_path / "m3_batch3_product_summary.json"
    assert summary.read_bytes().startswith(b"\xef\xbb\xbf")
    track = json.loads(summary.read_text(encoding="utf-8-sig"))["tracks"]["big5_early"]
    assert set(track) >= {"C2", "C3", "C4"}
    assert track["C3"]["ev_unit"]["all20"]["parent"] == "fixed_gt_0.05"
    assert set(track["C3"]["ev_unit"]["zpen_off"]["vs_parent"]) == {"unit", "net", "picks", "daily_drawdown"}
    assert track["C4"]["pred_unit"]["fixed_gt_0.05"]["unlimited"]["legal_days"] == 6
    report = (tmp_path / "m3_batch3_product_report.md").read_text(encoding="utf-8")
    assert all(section in report for section in ("### C2", "### C3", "### C4", "95% CI"))


def test_read_signed_multiseed_oof(tmp_path):
    lane = "big5_early"
    cfg = product.ev.frozen.load_config(product.ev.CONFIG)
    cfg["windowing"]["dev_window_count"] = 1
    rows = candidates([.10, .20], ["2024-03-03 11:00", "2024-03-04 11:00"])
    rows = rows.assign(side=rows.side_tag, league="synthetic", pred_unit=rows.raw_score,
                       kickoff_utc=rows.decision_at + pd.Timedelta(hours=3),
                       ready_at=rows.decision_at + pd.Timedelta(hours=6),
                       window_cutoff_utc=pd.Timestamp("2024-03-01", tz="UTC"))
    seed_values = {42: -.02, 2024: -.01, 7: 0., 100: .01, 2025: .02}
    for seed, delta in seed_values.items():
        rows[f"raw_score_seed_{seed}"] = rows.raw_score + delta
    rows["seed_std"] = np.std(list(seed_values.values()))
    parquet = tmp_path / "big5_early_B1_02_lgbm_UNIT.parquet"
    rows.to_parquet(parquet, index=False)
    receipt = parquet.with_suffix(".receipt.json")
    evidence = {"status": "DONE", "oof_sha256": product.ev.frozen.file_sha(parquet), "identity": {
        "exp_id": "B1_02_lgbm_UNIT", "track": lane, "config_sha256": product.ev.frozen.semantic(cfg),
        "data_sha256": cfg["tracks"][lane]["data_sha256"], "verify_sha256": True, "smoke_windows": 0,
        "clock": "early_1900", "maturity_evidence": "m008_floor_proxy_150m", "target_type": "UNIT",
        "seeds": list(seed_values), "windows": ["2023-24_2024-03"],
    }}
    receipt.write_text(json.dumps(evidence), encoding="utf-8-sig")
    loaded, source = product.load_source(receipt, lane, "pred_unit", cfg)
    pd.testing.assert_series_equal(loaded._native, rows.pred_unit, check_names=False)
    assert loaded.match_id.dtype == np.dtype("int64")
    assert source["seeds"] == list(seed_values)
    evidence["oof_sha256"] = "0" * 64
    receipt.write_text(json.dumps(evidence), encoding="utf-8-sig")
    with pytest.raises(ValueError, match="SHA256"):
        product.load_source(receipt, lane, "pred_unit", cfg)
