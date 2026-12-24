"""用合成 ALL20 数据验证真实模型、逐种子回执和 spawn 数值一致性。"""
import json
import os

import numpy as np
import pandas as pd
import pytest

from scripts import kaggle_m3_batch3_runner as runner
from scripts import kaggle_m3_batch_runner as batch
from scripts import kaggle_m3_six_cell_map as base


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    root = tmp_path_factory.mktemp("m3_batch3")
    cfg = base.load_config()
    # 测试降低树数和叶子门槛，正式入口仍加载冻结配置。
    cfg["models"]["lightgbm"].update(n_estimators=5, min_child_samples=4)
    cfg["models"]["xgboost"].update(n_estimators=5, min_child_weight=1)
    cfg["windowing"]["min_train_rows"] = 40
    lane = "big5_live"
    markets = sorted(base.ALL20)
    m = pd.Series(markets * 36)
    k = np.repeat(np.arange(36, dtype=np.int64), len(markets))
    i = np.arange(len(k), dtype=np.int64)
    kick = pd.Series(pd.to_datetime(["2022-09-01T17:00Z"] * 24 + ["2023-08-07T17:00Z"] * 6
                                    + ["2023-09-07T17:00Z"] * 6)).repeat(len(markets)).reset_index(drop=True)
    mcat = np.select([m.str.contains("corner"), m.str.contains("card")], ["corner", "card"], "goal")
    derived = m.str.startswith(("home_", "away_"))
    state = (i + k) % 5
    # 训练折的牌盘只出现半输、全赢，覆盖二类且全局类别编号不连续的情况。
    state = np.where(mcat == "card", np.where(state < 2, 1, 4), state)
    data = pd.DataFrame(dict(match_id=k + 2**31 + 1, market_key=m, market="中文盘口", side_tag="over",
                             line=1.25, season=np.where(k < 24, "2022-23", "2023-24"), kickoff_utc=kick,
                             label_available_at=kick + pd.Timedelta(hours=3), unit=runner.UNITS[state],
                             y_unb=(state >= 2).astype(np.int64), pool_tag=np.where(derived, "Derived_Star", "Real_Asian"),
                             price_origin=np.where(derived, "model_derived", "observed"), is_star=derived.astype(np.int64),
                             hk_odds=.8 + state / 40, is_half=m.str.contains("half|h1").astype(np.int64),
                             mcat=mcat, kind="total", league="英超", season_round=k % 22 + 1))
    for j, col in enumerate(cfg["tracks"][lane]["full_features"]):
        data[col] = (state + (i + j) % 13 / 20).astype(np.float64)
    data.to_parquet(root / cfg["tracks"][lane]["data_file"], index=False)
    return root, cfg, lane, data


def run_pack(pack, out, **kwargs):
    root, cfg, lane, _ = pack
    result = runner.run(root, out, cfg, tracks=[lane], smoke_windows=2, verify_sha256=False,
                        cache_dir=root / "cache", **kwargs)
    return result["experiments"]


def read_result(out, lane, exp):
    name = f"{lane}_{exp}"
    receipt = out / f"{name}.receipt.json"
    parquet = out / f"{name}.parquet"
    assert receipt.read_bytes().startswith(b"\xef\xbb\xbf")
    signed = json.loads(receipt.read_text(encoding="utf-8-sig"))
    assert signed["oof_sha256"] == base.file_sha(parquet)
    return pd.read_parquet(parquet), signed


def test_all_experiments_and_parallel_are_identical(pack, tmp_path):
    root, _, lane, data = pack
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    a = run_pack(pack, serial, workers=1)
    b = run_pack(pack, parallel, workers=2)
    ids = sum(runner.GROUPS.values(), ())
    assert set(a) == set(b) == {f"{lane}_{exp}" for exp in ids}
    assert all(row["status"] == "DONE" for row in a.values()), a
    assert all(row["status"] == "DONE" for row in b.values()), b
    expected = (data.loc[data.season.eq("2023-24")].rename(columns={"market": "market_name",
                "market_key": "market", "side_tag": "side"})[base.KEY].sort_values(base.KEY).reset_index(drop=True))
    for exp in ids:
        oof, signed = read_result(serial, lane, exp)
        other, _ = read_result(parallel, lane, exp)
        pd.testing.assert_frame_equal(oof, other, check_exact=True)
        pd.testing.assert_frame_equal(oof[base.KEY], expected, check_exact=True)
        assert oof.match_id.dtype == np.dtype("int64") and oof.match_id.min() > 2**31
        assert not oof.duplicated(runner.ROW_KEY).any()
        assert oof.window_id.nunique() == 2
        seeds = [42, 2024, 7, 100, 2025] if exp.startswith("B1_") else [42, 2024]
        assert signed["trained_seeds"] == seeds
        if exp.endswith("5STATE"):
            assert (oof[runner.P5] >= 0).all().all()
            np.testing.assert_allclose(oof[runner.P5].sum(axis=1), 1., atol=1e-10, rtol=0)
            np.testing.assert_array_equal(oof.raw_score, oof.prob_unb)
            np.testing.assert_array_equal(oof.prob_unb, oof[runner.P5[2:]].sum(axis=1))
            np.testing.assert_allclose(oof.ev_unit, oof[runner.P5].to_numpy() @ runner.UNITS, atol=1e-14, rtol=0)
            ev = oof[[f"ev_unit_seed_{s}" for s in seeds]].to_numpy()
            unb = oof[[f"prob_unb_seed_{s}" for s in seeds]].to_numpy()
            np.testing.assert_allclose(oof.ev_unit, ev.mean(axis=1), atol=1e-14, rtol=0)
            np.testing.assert_allclose(oof.seed_std, unb.std(axis=1), atol=1e-14, rtol=0)
            np.testing.assert_allclose(oof.ev_unit_seed_std, ev.std(axis=1), atol=1e-14, rtol=0)
            assert signed["score_semantics"] == runner.SCORE_5STATE
        else:
            vals = oof[[f"raw_score_seed_{s}" for s in seeds]].to_numpy()
            np.testing.assert_allclose(oof.raw_score, vals.mean(axis=1), atol=1e-14, rtol=0)
            np.testing.assert_allclose(oof.seed_std, vals.std(axis=1), atol=1e-14, rtol=0)
            native = "pred_unit" if exp.endswith("UNIT") else "prob_unb"
            np.testing.assert_array_equal(oof[native], oof.raw_score)
        if exp == "B2_03_mcat_5STATE":
            assert oof.loc[oof.mcat.eq("card"), ["p_loss", "p_push", "p_half_win"]].eq(0).all().all()
            events = signed["missing_class_events"]
            assert len(events) == 2
            assert all(e["mcat"] == "card" and e["missing_classes"] == [0, 2, 3] for e in events)
    expected_files = {"batch_summary_all.json"} | {f"{lane}_{exp}.{ext}" for exp in ids
                                                    for ext in ("parquet", "receipt.json")}
    assert all({p.name for p in folder.iterdir()} == expected_files for folder in (serial, parallel))
    assert not list((root / "cache").iterdir())
    assert all(os.environ[n] == "1" for n in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                              "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"))


def test_balance_weights_and_maturity():
    cutoff = pd.Timestamp("2023-08-01T00:00Z")
    train = pd.DataFrame(dict(market_key=["a", "a", "a", "b", "b", "c"],
                              mcat=["goal"] * 5 + ["card"], _ready=cutoff - pd.Timedelta(days=1)))
    for group, alpha in runner.BALANCE.values():
        w = runner.balance_weights(train, cutoff, group, alpha)
        assert w.mean() == pytest.approx(1.)
        counts = train.groupby(group)[group].transform("size").to_numpy(dtype=np.float64)
        expected = counts ** -alpha
        np.testing.assert_allclose(w, expected / expected.mean(), rtol=1e-15)
    np.testing.assert_array_equal(runner.balance_weights(train, cutoff, "market_key", 1.),
                                  batch.weights(train, cutoff, "W02_weight_market"))
    train.loc[0, "_ready"] = cutoff
    with pytest.raises(ValueError, match="immature"):
        runner.balance_weights(train, cutoff, "mcat", .5)


def test_legacy_seed_reuse_and_resume(pack, tmp_path, monkeypatch):
    root, cfg, lane, _ = pack
    old, fresh, mixed = (tmp_path / name for name in ("old", "fresh", "mixed"))
    legacy = batch.run(root, old, cfg, "p0_targets", [lane], workers=1, smoke_windows=2, verify_sha256=False)
    assert all(r["status"] == "DONE" for r in legacy["experiments"].values()), legacy
    base.run(root, old, cfg, [lane], ["C5"], smoke_windows=2, verify_sha256=False)
    ids = runner.GROUPS["b1_targets"][:4]
    opts = dict(group="b1_targets", experiments=ids)
    run_pack(pack, fresh, **opts)
    results = run_pack(pack, mixed, reuse_dir=old, **opts)
    assert all(r["status"] == "DONE" for r in results.values()), results
    for exp in ids:
        fitted, signed = read_result(mixed, lane, exp)
        baseline, _ = read_result(fresh, lane, exp)
        pd.testing.assert_frame_equal(fitted, baseline, check_exact=True)
        if exp.endswith("5STATE"):
            assert signed["reused_seeds"] == []
            assert signed["trained_seeds"] == [42, 2024, 7, 100, 2025]
            assert "missing per-seed five-state matrices" in signed["reuse_source"]["rejected"][0]
        else:
            assert signed["reused_seeds"] == [42, 2024]
            assert signed["trained_seeds"] == [7, 100, 2025]
            assert signed["reuse_source"]["oof_sha256"] == base.file_sha(old / signed["reuse_source"]["file"])

    # 给旧五态产物补上真实的两颗种子矩阵，并打乱行序验证复用按候选键对齐。
    source = old / f"{lane}_T03_5STATE.parquet"
    source_receipt = source.with_suffix(".receipt.json")
    signed_old = json.loads(source_receipt.read_text(encoding="utf-8-sig"))
    legacy_oof = pd.read_parquet(source)
    track = cfg["tracks"][lane]
    df = batch.prepared(root / track["data_file"], signed_old["identity"]["data_sha256"], lane, json.dumps(cfg), False)
    pieces = []
    for _, ti, vi in base.windows(df, cfg, 2):
        pred, _ = runner.fit_seeds(df.loc[ti], df.loc[vi], track["full_features"], cfg,
                                   "lightgbm", "5STATE", [42, 2024], None, None)
        pieces.append(np.column_stack([pred[42], pred[2024]]))
    legacy_oof[runner.seed_columns("5STATE", 42) + runner.seed_columns("5STATE", 2024)] = np.concatenate(pieces)
    legacy_oof.sample(frac=1, random_state=7).to_parquet(source, index=False)
    signed_old["oof_sha256"] = base.file_sha(source)
    batch.save_json(source_receipt, signed_old)
    matrix_out = tmp_path / "matrix_reuse"
    run_pack(pack, matrix_out, group="b1_targets", experiments=[ids[2]], reuse_dir=old)
    fitted, signed = read_result(matrix_out, lane, ids[2])
    baseline, _ = read_result(fresh, lane, ids[2])
    assert signed["reused_seeds"] == [42, 2024] and signed["trained_seeds"] == [7, 100, 2025]
    pd.testing.assert_frame_equal(fitted, baseline, check_exact=True)

    # 修改一个环境版本：原 Parquet 哈希虽一致，旧签名也不能用于补训。
    unit_receipt = old / f"{lane}_T02_UNIT.receipt.json"
    bad = json.loads(unit_receipt.read_text(encoding="utf-8-sig"))
    bad["identity"]["environment"]["lightgbm"] = "incompatible"
    batch.save_json(unit_receipt, bad)
    out = tmp_path / "environment_mismatch"
    run_pack(pack, out, group="b1_targets", experiments=[ids[1]], reuse_dir=old, seeds=[42, 2024])
    _, signed = read_result(out, lane, ids[1])
    assert signed["reused_seeds"] == [] and signed["trained_seeds"] == [42, 2024]
    assert "environment" in signed["reuse_source"]["rejected"][0]

    monkeypatch.setattr(runner, "fit_seeds", lambda *args: pytest.fail("匹配的断点不能重训"))
    results = run_pack(pack, mixed, resume=True, **opts)
    assert {r["status"] for r in results.values()} == {"SKIPPED_REUSE"}
    with (mixed / f"{lane}_{ids[0]}.parquet").open("ab") as stream:
        stream.write(b"corrupt")
    results = run_pack(pack, mixed, resume=True, experiments=[ids[0]], group="b1_targets")
    assert results[f"{lane}_{ids[0]}"]["status"] == "FAILED"
    assert "checkpoint" in results[f"{lane}_{ids[0]}"]["error"]
