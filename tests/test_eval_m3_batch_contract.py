"""M3 夜间合同：仅用临时合成 OOF，不依赖冻结模型或真实档案。"""
import json

import numpy as np
import pandas as pd
import pytest

from scripts import eval_m3_batch_contract as ev


def frame(target="UNB"):
    rows = []
    for month in range(8, 11):
        for i in range(5):
            kick = pd.Timestamp(f"2023-{month:02}-{i+3:02}T18:05Z")
            for half in (0, 1):
                p = .15 + (i + half + month % 3) / 12
                unit = [-1., -.5, 0., .5, 1.][(i+half) % 5]
                m = "goal_line_half" if half else "goal_line"
                row = dict(match_id=2**53 + month*10 + i, market=m, market_name="半场大小球" if half else "全场大小球",
                           side="over", line=2.25, season="2023-24", window_id=f"2023-24_2023-{month:02}",
                           league="test league", season_round=7, mcat="goal", kind="total", is_half=half,
                           is_star=int(i == 3), pool_tag="Derived_Star" if half else "Real_Asian",
                           price_origin="model_derived" if i % 2 else "observed", unit=unit,
                           y_unb=int(unit>=0), hk_odds=.97, kickoff_utc=kick, label_available_at=kick+pd.Timedelta(hours=4))
                if target == "5STATE":
                    mass = [.65*(1-p), .35*(1-p), .25*p, .25*p, .50*p]
                    row.update(dict(zip(ev.MASS, mass)))
                if target in ("UNB", "5STATE"):
                    row["prob_unb"] = p
                if target in ("WATER", "UNIT"):
                    p = p*4 - 2
                rows.append({**row, "raw_score": p, "raw_score_seed_42": p+.01, "raw_score_seed_2024": p-.01,
                             "seed_std": .01})
    return pd.DataFrame(rows)


def ready(target="UNB"):
    return ev.normalize(frame(target), "big5_live", target)


def test_pool_star_price_sources_independent():
    f = ready()
    out = ev.summarize(f, "big5_live", "UNB", frozenset({"半场大小球"}))
    assert out["by"]["pool_tag"]["Derived_Star"]["all"]["rows"] == 15
    assert out["by"]["is_star"]["1"]["all"]["rows"] == 6
    for v, sub in f.groupby("price_origin"):
        assert out["by"]["price_origin"][v]["all"]["roi"] == pytest.approx(sub._pnl.mean())
        assert out["by"]["price_origin"][v]["top25"]["rows"] == (sub.match_id.nunique()+3)//4
    assert f.match_id.dtype == np.dtype("int64") and len(f.match_id.unique()) == 15
    assert out["causal_policy"]["warmup_windows"] == ["2023-24_2023-08"]
    assert out["offline_zscore_diag_DIAGNOSTIC_ONLY"]["status"] == "DIAGNOSTIC_ONLY"


def test_causal_no_current_window_statistics_or_unfinished_history():
    f = ready()
    old, _ = ev.standardized_scores(f, "UNB")
    delayed = f.copy()
    delayed.loc[0, "ready_at"] = pd.Timestamp("2023-09-01", tz="UTC")
    score, warm = ev.standardized_scores(delayed, "UNB")
    assert "2023-24_2023-09" in warm and score[f.kickoff_utc.dt.month.eq(9)].isna().all()
    after = f.copy()
    sept = after.kickoff_utc.dt.month.eq(9)
    after.loc[sept & after.kickoff_utc.dt.day.ge(5), "raw_score"] = .998
    new, _ = ev.standardized_scores(after, "UNB")
    first = sept & after.kickoff_utc.dt.day.lt(5)
    np.testing.assert_array_equal(old[first], new[first])
    offline_a, _ = ev.standardized_scores(f, "UNB", offline=True)
    offline_b, _ = ev.standardized_scores(after, "UNB", offline=True)
    assert not np.allclose(offline_a[first], offline_b[first])


@pytest.mark.parametrize("target", ["WIN", "UNIT", "WATER", "5STATE", "UNB"])
def test_native_target_contract_and_common_pairing(target):
    f = ready(target)
    metrics = ev.native_metrics(f, target)
    if target == "WIN":
        expected = ev.probability_diagnostics(f.raw_score, (f.unit>0))
        assert metrics == {"win_log_loss": expected["log_loss"], "win_brier": expected["brier"]}
    elif target in ("UNIT", "WATER"):
        truth = f.unit if target == "UNIT" else f._pnl
        assert metrics == {"rmse": pytest.approx(np.sqrt(np.mean((f.raw_score-truth)**2))),
                           "mae": pytest.approx(np.mean(abs(f.raw_score - truth)))}
    else:
        assert "unb_log_loss" in metrics
        assert ("multiclass_log_loss" in metrics) == (target == "5STATE")
    pair = ev.paired(f.sample(frac=1, random_state=31), ready(), target)["delta_candidate_minus_C1"]
    assert ("unb_log_loss" in pair) == (target in ("5STATE", "UNB"))
    assert pair["top25_water_pnl_per_common_fixture"]["n_resamples"] == 2000


def test_keyed_denom_and_missing_not_zero():
    f = ready()
    assert ev.policy(f.drop(columns="market_name"), "big5_live", "UNB", frozenset())["status"] == "BLOCKED"
    assert ev.policy(f.drop(columns="ready_at"), "big5_live", "UNB", frozenset())["status"] == "BLOCKED"
    with pytest.raises(ValueError, match="候选分母"):
        ev.paired(f.iloc[1:], f, "UNB")
    bad = frame()
    bad.loc[0, "season"] = "2026-27"
    with pytest.raises(ValueError, match="stress-only"):
        ev.normalize(bad, "big5_live", "UNB")


def test_zpen_single_pass_equivalent_to_clock_batches():
    f = ready()
    scores, _ = ev.standardized_scores(f, "UNB")
    f = f.loc[scores.notna()].assign(score=scores[scores.notna()], round_no=7)
    f["market"] = f.market_name
    parts = [ev.run_big5_live_policy(g, score_col="score") for _,g in f.groupby("decision_at")]
    expected = ev.ledger(pd.concat([x["official"] for x in parts]))
    assert ev.policy(ready(), "big5_live", "UNB", frozenset())["official"] == expected


def test_cli_reads_multiple_dirs_and_lists_failed(tmp_path):
    batch, c1, out = [tmp_path / x for x in ("batch", "c1", "report")]
    batch.mkdir(); c1.mkdir()
    cfg = ev.frozen.load_config(ev.CONFIG)
    for folder, name, target, old in [(batch, "big5_live_T01_WIN", "WIN", False),
                                       (c1, "big5_live_lightgbm_Full", "UNB", True)]:
        f = frame(target)
        identity = dict(track="big5_live", seeds=[42, 2024], data_sha256="synthetic", verify_sha256=False,
                        config_sha256=ev.frozen.semantic(cfg), smoke_windows=3, windows=sorted(f.window_id.unique()))
        if old:
            identity.update(cell="C1", model="lightgbm", features="Full")
            f = f.drop(columns=["raw_score", "market_name", "price_origin", "pool_tag"]).rename(
                columns={c:c.replace("raw_score", "prob_unb") for c in ev.SEEDS})
        else:
            identity["exp_id"] = "T01_WIN"
        pq = folder / (name + ".parquet")
        f.to_parquet(pq, index=False)
        (folder / (name+".receipt.json")).write_text(json.dumps(dict(identity=identity, target_type=target,
                            oof_sha256=ev.frozen.file_sha(pq), elapsed_sec=3)), encoding="utf-8-sig")
    (batch / "batch_summary_p0_targets.json").write_text(json.dumps({"experiments":{
        "big5_live_T02_UNIT": dict(track="big5_live", exp_id="T02_UNIT", status="FAILED",
                                   error="synthetic failure", elapsed_sec=2)}}))
    assert ev.main(["--batch-dirs", str(batch), "--c1-dir", str(c1), "--out-dir", str(out)]) == 1
    report = ev.read_json(out/"m3_batch_eval.json")
    assert (report["experiments"], report["completed"], report["failed"], report["elapsed_task_seconds"]) == (3,2,1,8)
    assert report["tracks"]["big5_live"]["T01_WIN"]["paired_vs_C1"]["status"] == "OK"
    assert report["tracks"]["big5_live"]["C1"]["causal_policy"]["status"] == "BLOCKED"
    md = (out/"m3_batch_board.md").read_text(encoding="utf-8-sig")
    for token in ("失败 1", "synthetic failure", "DIAGNOSTIC_ONLY", "不是完整生产实盘回放", "price_origin", "big5_live"):
        assert token in md


def test_frozen_c1_metadata_exact_join_and_drift(tmp_path):
    f = frame()
    cfg = ev.frozen.load_config(ev.CONFIG)
    data = f.rename(columns={"market": "market_key", "market_name": "market", "side": "side_tag"})
    path = tmp_path / cfg["tracks"]["big5_live"]["data_file"]
    data.sample(frac=1, random_state=17).to_parquet(path, index=False)
    ident = {"data_sha256": ev.frozen.file_sha(path)}
    legacy = f.drop(columns=["market_name", "season_round", "kind", "pool_tag", "league"])
    got = ev.hydrate(legacy, tmp_path, "big5_live", ident, cfg)
    assert got.market_name.tolist() == f.market_name.tolist()
    assert got.pool_tag.tolist() == f.pool_tag.tolist()
    with pytest.raises(ValueError, match="指纹"):
        ev.hydrate(legacy, tmp_path, "big5_live", {"data_sha256":"other"}, cfg)
    mismatched = legacy.copy()
    mismatched.loc[0,"hk_odds"] += .01
    with pytest.raises(ValueError, match="hk_odds"):
        ev.hydrate(mismatched, tmp_path, "big5_live", ident, cfg)


def test_one_window_smoke_completes_with_causal_warmup_blocked():
    source = frame()
    only = ev.normalize(source.loc[source.kickoff_utc.dt.month.eq(8)], "big5_live", "UNB")
    out = ev.summarize(only, "big5_live", "UNB", frozenset())
    causal = out["causal_policy"]
    assert causal["status"] == "BLOCKED"
    assert causal["warmup_windows"] == ["2023-24_2023-08"]
    assert causal["usable_rows"] == 0
    assert causal["excluded_rows"] == len(only)
    assert "official" not in causal
    assert out["offline_zscore_diag_DIAGNOSTIC_ONLY"]["status"] == "DIAGNOSTIC_ONLY"
    assert out["native"]["unb_log_loss"] > 0
