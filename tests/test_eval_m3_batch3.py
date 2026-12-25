"""M3 Batch 3 验收。只读写 pytest 临时目录中的合成 OOF。"""
import json

import numpy as np
import pandas as pd
import pytest

from products.settlement import settlement_pnl
from scripts import eval_m3_batch3 as batch
from scripts.kaggle_m3_batch3_runner import score_frame


def make_pool(lane="big5_early"):
    rows = []
    for month in ("2024-08", "2024-09", "2024-10"):
        for i in range(4):
            kick = pd.Timestamp(f"{month}-{10 + i} 19:00", tz="UTC")
            decision = kick.floor("D") + pd.Timedelta(hours=11) if lane == "big5_early" else kick - pd.Timedelta(minutes=20)
            for cat, key, name, line, unit, score, odds in (
                ("goal", "goal_line", "全场大小球", 2., 1., .70 + i * .01, .86),
                ("corner", "corner_line", "全场角球大小", 9.5, -1., .60 + i * .01, .87),
                ("card", "card_line", "全场牌数大小", 3.25, .5, .50 + i * .01, .75),
            ):
                rows.append({"match_id": np.int64(4_000_000_000 + len(rows) // 3),
                             "season": "2024-25", "window_id": f"2024-25_{month}",
                             "market": key, "market_key": key, "side": "over", "side_tag": "over",
                             "mcat": cat, "market_name": name, "line": line, "kind": "total",
                             "is_half": 0, "is_star": 0, "pool_tag": "Real_Asian", "price_origin": "observed",
                             "hk_odds": odds, "unit": unit, "y_unb": unit >= 0, "season_round": 6,
                             "kickoff_utc": kick, "decision_at": decision,
                             "ready_at": kick + pd.Timedelta(hours=3), "sales_day": kick.strftime("%Y-%m-%d"),
                             "window_cutoff_utc": pd.Timestamp(month + "-01", tz="UTC"),
                             "test_score": score})
    f = pd.DataFrame(rows).astype({"match_id": "int64"})
    f["_pnl"] = settlement_pnl(f.unit, f.hk_odds)
    return f


@pytest.mark.parametrize("target", ("UNB", "UNIT", "5STATE"))
def test_seed_prefixes_agree_with_runner_aggregation(target):
    meta = make_pool().drop(columns="_pnl")
    seeds = batch.B1_SEEDS
    predictions = {}
    for i, seed in enumerate(seeds):
        x = meta.test_score.to_numpy() + .01 * i
        predictions[seed] = (np.column_stack((1 - x, x * .1, x * .2, x * .3, x * .4))
                             if target == "5STATE" else x)
    full = score_frame(predictions, seeds, target, meta.index)
    normalized = batch.normalize_oof(meta.join(full), "big5_early", target, seeds)
    for k in (1, 2, 3, 5):
        prefix = seeds[:k]
        expected = score_frame(predictions, prefix, target, meta.index)
        mean, std = batch.seed_stats(normalized, target, prefix)
        np.testing.assert_allclose(mean, expected[batch.SCORE[target]], atol=1e-12, rtol=0)
        np.testing.assert_allclose(std, expected.ev_unit_seed_std if target == "5STATE" else expected.seed_std)
        raw, raw_std = batch.seed_stats(normalized, target, prefix, raw=True)
        np.testing.assert_allclose(raw, expected.raw_score, atol=1e-12, rtol=0)
        np.testing.assert_allclose(raw_std, expected.seed_std)
    report = batch.seed_prefixes(normalized, target, 15)
    assert report["prefixes"]["1"]["mean_seed_std"] == 0
    assert report["prefixes"]["5"]["top25"]["top25"]["jaccard"] == 1
    assert normalized.match_id.dtype == np.dtype("int64")


def test_impossible_state_masks_and_renormalization():
    row = np.array([.1, .2, .3, .15, .25])
    masked, mass, classes = batch.mask_states(np.tile(row, (4, 1)), [-2., 2.5, -2.25, 2.75])
    expected = np.array([[.1, 0, .3, 0, .25], [.1, 0, 0, 0, .25],
                         [.1, .2, 0, .15, .25], [.1, .2, 0, .15, .25]])
    np.testing.assert_array_equal(classes, [0, 2, 1, 3])
    np.testing.assert_allclose(mass, [.35, .65, .3, .3])
    np.testing.assert_allclose(masked, expected / expected.sum(axis=1, keepdims=True))
    np.testing.assert_allclose(masked.sum(axis=1), 1.)
    unavailable, _, _ = batch.mask_states([[0., .5, 0., .5, 0.]], [2.])
    assert np.isnan(unavailable).all()
    with pytest.raises(ValueError, match="行和"):
        batch.validate_mass(np.tile(row * .9, (1, 1)))


def test_cross_causal_z_uses_only_strictly_mature_past_windows():
    f = make_pool()
    p = f.test_score
    u = p * 4 - 2
    z, warmup = batch.cross_causal_z(f, p, u)
    aug = f.window_id.str.endswith("08")
    sep = f.window_id.str.endswith("09")
    oct_ = f.window_id.str.endswith("10")
    assert z[aug].isna().all() and warmup == ["2024-25_2024-08"]
    np.testing.assert_allclose(z[sep], (p[sep] - p[aug].mean()) / p[aug].std(ddof=0))
    mutated = batch.cross_causal_z(f, p.where(~oct_, .999), u.where(~oct_, 20.))[0]
    pd.testing.assert_series_equal(z[~oct_], mutated[~oct_])
    # 只延迟历史窗中一条记录至严格截点，整窗不能进入拟合。
    late = f.copy()
    late.loc[late.index[aug][0], "ready_at"] = f.loc[sep, "window_cutoff_utc"].iloc[0]
    assert batch.cross_causal_z(late, p, u)[0][sep].isna().all()
    # 更改当窗一条分数不影响当窗其他行的尺度。
    changed = p.copy()
    changed.loc[p.index[sep][0]] = .99
    updated = batch.cross_causal_z(f, changed, u)[0]
    pd.testing.assert_series_equal(z[sep].iloc[1:], updated[sep].iloc[1:])


def test_b2_reselects_each_market_separately_from_pooled_attribution():
    f = make_pool()
    pooled, budget = batch.top25(f, "test_score")
    result = batch.market_evaluation(f, "test_score", pooled)
    independent = result["independent_reselection"]
    split = result["pooled_selection_breakdown"]["top25"]
    assert budget == 3
    assert {k: v["selection"]["top25"]["rows"] for k, v in independent.items()} == {
        "goal": 3, "corner": 3, "card": 0}
    assert independent["corner"]["selection"]["top25"]["units"] == -3
    assert split["corner"] == {"rows": 0, "share": 0., "units": 0.}
    assert sum(row["rows"] for row in split.values()) == len(pooled["top25"])
    assert sum(row["units"] for row in split.values()) == pooled["top25"].unit.sum()
    assert all(book.match_id.is_unique for book in pooled.values())
    assert len(pooled["top25"]) == len(pooled["top25_water"])


def test_clustered_pair_ci_is_reproducible_and_keeps_large_int64_ids():
    f = make_pool()
    a = f.loc[f.mcat.eq("goal") & f.window_id.str.endswith("08")]
    b = f.loc[f.mcat.eq("corner") & f.window_id.str.endswith("08")]
    ci = batch.pick_ci(f, a, b, 100)
    again = batch.pick_ci(f.sample(frac=1., random_state=7), a.iloc[::-1], b.iloc[::-1], 100)
    assert ci == again
    assert ci["common_fixtures"] == 12
    unit = ci["delta_per_common_fixture"]["units"]
    assert unit["delta_total"] == -8
    assert unit["difference_mean"] == pytest.approx(-8 / 12)
    assert unit["ci_low"] < unit["difference_mean"] < unit["ci_high"]
    assert all(x.match_id.dtype == np.dtype("int64") and x.match_id.min() > 2**31 for x in (f, a, b))
    with pytest.raises(ValueError, match="int64"):
        batch.pick_ci(f.astype({"match_id": "uint64"}), a, b, 10)


def test_water_gate_reselects_without_changing_top25_budget_or_causal_scale():
    f = make_pool()
    low = f.index[f.mcat.eq("goal") & f.window_id.str.endswith("10")][-1]
    f.loc[low, ["hk_odds", "test_score", "_pnl"]] = [.75, .99, .75]
    mid = f.loc[low, "match_id"]
    top, _ = batch.top25(f, "test_score")
    assert len(top["top25"]) == len(top["top25_water"]) == 3
    assert mid in top["top25"].match_id.to_numpy()
    assert top["top25_water"].hk_odds.ge(.76).all()
    chosen, status = batch.causal_picks(f, "big5_early", "test_score", frozenset())
    assert status["status"] == "OK"
    without_gate = chosen["causal_no_water"].set_index("match_id")
    assert without_gate.loc[mid, "hk_odds"] == .75
    assert chosen["causal"].hk_odds.ge(.76).all()


def test_read_oof_rejects_unsigned_by_default(tmp_path):
    lane, exp, target, seeds = "big5_early", "example", "UNB", batch.LEGACY_SEEDS
    pool = make_pool(lane)
    f = pool.drop(columns=["_pnl", "test_score"])
    f = f.join(score_frame(dict.fromkeys(seeds, pool.test_score.to_numpy()), seeds, target, f.index))
    path = tmp_path / f"{lane}_{exp}.parquet"
    f.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="receipt"):
        batch.read_oof(path, lane, exp, target, seeds)
    frame, source = batch.read_oof(path, lane, exp, target, seeds, allow_unsigned=True)
    assert len(frame) == len(f) and source["oof_sha256"] is None
    path.with_suffix(".receipt.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="receipt JSON"):
        batch.read_oof(path, lane, exp, target, seeds, allow_unsigned=True)


def test_synthetic_cli_writes_complete_reports_and_ensemble_oof(tmp_path):
    b3, batch1, six, out = (tmp_path / name for name in ("batch3", "batch1", "six", "out"))
    for path in (b3, batch1 / "markets", batch1 / "weights", six):
        path.mkdir(parents=True)
    for lane in batch.ev.LANES:
        pool = make_pool(lane)
        f = pool.drop(columns=["_pnl", "test_score"])
        for name in (*batch.B1, *batch.B2, *batch.B3, "C1", "W02_weight_market"):
            dest, exp = b3, name
            if name == batch.B2[0]:
                dest, exp = batch1 / "markets", "M01_split_mcat"
            elif name == "W02_weight_market":
                dest = batch1 / "weights"
            elif name == "C1":
                dest, exp = six, "lightgbm_Full"
            seeds = batch.B1_SEEDS if name in batch.B1 else batch.LEGACY_SEEDS
            target = name.rsplit("_", 1)[1] if name in (*batch.B1, *batch.B2, *batch.B3) else "UNB"
            pred = {}
            for i, seed in enumerate(seeds):
                x = pool.test_score.to_numpy() + i * .01
                pred[seed] = (np.column_stack((1 - x, x * .1, x * .2, x * .3, x * .4))
                              if target == "5STATE" else x)
            oof = f.join(score_frame(pred, seeds, target, f.index))
            path = dest / f"{lane}_{exp}.parquet"
            if name == "C1":
                oof = oof.drop(columns="raw_score").rename(
                    columns={f"raw_score_seed_{seed}": f"prob_unb_seed_{seed}" for seed in seeds})
            oof.sample(frac=1., random_state=13).to_parquet(path, index=False)
            identity = {"track": lane, "seeds": seeds, "windows": sorted(f.window_id.unique()),
                        "data_sha256": "a" * 64, "config_sha256": "b" * 64}
            identity.update({"cell": "C1"} if name == "C1" else {"exp_id": exp, "target_type": target})
            receipt = {"identity": identity, "status": "DONE", "rows": len(oof),
                       "oof_sha256": batch.ev.frozen.file_sha(path)}
            path.with_suffix(".receipt.json").write_text(json.dumps(receipt), encoding="utf-8-sig")
    assert batch.main(["--b3-dir", str(b3), "--batch1-dir", str(batch1), "--six-cell-dir", str(six),
                       "--out-dir", str(out), "--n-boot", "9", "--save-ensemble-oof"]) == 0
    path = out / "eval_m3_batch3_summary.json"
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    for lane, report in data["tracks"].items():
        assert len(report["main"]) == 17
        assert len(report["ensembles"]) == 7
        assert len(report["b2_markets"]) == 3
        assert len(report["b3_trends"]) == 8
        assert len(report["b3_unavailable"]) == 2
        assert report["w02_consistency"]["status"] == "MATCH"
        assert report["main"]["C1"]["source"]["oof_sha256"]
        assert report["ensembles"]["ENS_LGBM_XGB_5STATE_EV"]["prediction"]["auc"] is not None
        row = report["main"][batch.B1[2]]
        assert row["rank_score"] == "ev_unit"
        assert row["causal_scope"]["status"] == "OK"
        assert row["prediction"]["auc"] is not None
        cross = report["ensembles"]["ENS_CROSS_CAUSAL_Z"]
        assert cross["best_single_reference"] in batch.B1
        assert cross["warmup_windows"] == ["2024-25_2024-08"]
        assert cross["unscored_rows"] == 12
        oof = pd.read_parquet(out / cross["oof_file"])
        assert oof.match_id.dtype == np.dtype("int64")
        assert oof.loc[~oof.score_available, "ranking_score"].isna().all()
    assert "B3_03 与 W02 核对结果为 MATCH" in (out / "eval_m3_batch3_report.md").read_text(encoding="utf-8")
