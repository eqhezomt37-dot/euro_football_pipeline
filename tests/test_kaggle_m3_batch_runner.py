"""夜间实验全用合成数据；实验目录互相隔离，不读本机/生产资产。"""
import json
import os

import numpy as np
import pandas as pd
import pytest

from scripts import kaggle_m3_batch_runner as run
from scripts import kaggle_m3_six_cell_map as base


@pytest.fixture
def pack(tmp_path):
    cfg = base.load_config()
    cfg["models"]["lightgbm"].update(n_estimators=4, min_child_samples=6)
    cfg["windowing"]["min_train_rows"] = 200
    lane = "big5_live"
    # 每场均有 20 个玩法；故意令一个原生盘有推算报价，pool_tag 不等于 is_star。
    markets = sorted(base.ALL20)
    n = 180
    i = np.arange(n * len(markets))
    k = i // 20
    m = pd.Series(np.tile(markets, n))
    derived = m.str.startswith(("home_", "away_"))
    stars = derived | m.eq("asian_handicap")
    kick = (pd.Series(pd.Timestamp("2022-09-01 17:00Z") + pd.to_timedelta(k, unit="D"))
            .where(k < 160, pd.Timestamp("2023-08-08 17:00Z") + pd.to_timedelta(k-160, unit="D")))
    unit = run.UNITS[(i + k) % 5]
    data = pd.DataFrame(dict(match_id=(k + 2**31).astype(np.int64), market_key=m, market="中文盘口",
                             side_tag="over", line=1.25, season=np.where(k < 160, "2022-23", "2023-24"),
                             kickoff_utc=kick, label_available_at=kick + pd.Timedelta(hours=3), unit=unit,
                             y_unb=(unit >= 0).astype(np.int64), pool_tag=np.where(derived, "Derived_Star", "Real_Asian"),
                             price_origin=np.where(stars,"model_derived","observed"), is_star=stars.astype(np.int64),
                             hk_odds=.8 + (i % 5)/40, is_half=m.str.contains("half|h1").astype(np.int64),
                             mcat=np.select([m.str.contains("corner"), m.str.contains("card")], ["corner", "card"], "goal"),
                             kind="total", league=np.where(k % 3, "英超", "西甲"), season_round=k % 30 + 1))
    for j, col in enumerate(cfg["tracks"][lane]["full_features"]):
        data[col] = ((i+j)%17).astype(np.float64)
    data.to_parquet(tmp_path/cfg["tracks"][lane]["data_file"], index=False)
    return cfg, lane, data


def test_partition_and_registry():
    cfg = base.load_config()
    for lane, n in (("big5_early",7), ("big5_live",9)):
        fam = run.families(cfg, lane)
        flat = sum(fam.values(), [])
        assert len(fam) == n and len(flat) == len(set(flat))
        assert set(flat) == set(cfg["tracks"][lane]["full_features"])
        assert len(set(run.experiments(cfg, lane, "all"))) == 5+n+4+12
    cfg["tracks"]["big5_early"]["full_features"].append("bogus")
    with pytest.raises(ValueError, match="partition"):
        run.families(cfg, "big5_early")


def test_weights_use_only_mature_training_rows():
    cutoff = pd.Timestamp("2025-02-01", tz="UTC")
    train = pd.DataFrame({"_ready": cutoff - pd.to_timedelta([1, 31, 61], unit="D"), "league":["A","A","B"]})
    w = run.weights(train, cutoff, "D01_decay_6m")
    assert w.mean() == pytest.approx(1)
    assert w[2]/w[0] == pytest.approx(2**(-60/(6*30.4375)))
    assert run.weights(train, cutoff, "W03_weight_league").tolist() == pytest.approx([.75,.75,1.5])
    train.loc[0, "_ready"] = cutoff
    for exp in ("D01_decay_6m","W03_weight_league"):
        with pytest.raises(ValueError, match="immature"):
            run.weights(train, cutoff, exp)


def test_all_groups_and_checkpoints(pack, tmp_path, monkeypatch):
    cfg, lane, _ = pack
    out = tmp_path/"batch"
    # 跑六种研究变量与四种目标的实际 LGBM 拟合；合成的小树预算不更改正式配方。
    ids = [*run.TARGETS, "F1_hist_margin", "M01_split_mcat", "M02_split_pool_tag", "M03_split_is_star",
           "M04_split_is_half", "H01_hist_12m", "D01_decay_6m", "W03_weight_league"]
    monkeypatch.setattr(run, "experiments", lambda *args: ids)
    result = run.run(tmp_path,out,cfg,"all",[lane],workers=1,smoke_windows=1,verify_sha256=False)
    for exp in ids:
        key = lane+"_"+exp
        assert result["experiments"][key]["status"] == "DONE", result["experiments"][key]
        oof = pd.read_parquet(out / (key+".parquet"))
        assert len(oof) == 400 and not oof.duplicated(base.KEY).any()
        assert oof.match_id.dtype == np.int64 and oof.match_id.min() > 2**31
        assert oof.market_name.eq("中文盘口").all() and oof.window_cutoff_utc.nunique() == 1
        assert oof.loc[oof.pool_tag.eq("Real_Asian"), "is_star"].eq(1).any()
        assert np.allclose(oof.raw_score, (oof.raw_score_seed_42+oof.raw_score_seed_2024)/2)
        assert np.allclose(oof.seed_std, np.abs(oof.raw_score_seed_42-oof.raw_score_seed_2024)/2)
        assert ("prob_unb" in oof) == (run.TARGETS.get(exp, "UNB") in ("UNB","5STATE"))
        if exp == "T03_5STATE":
            assert np.allclose(oof[run.P5].sum(axis=1), 1.)
            assert np.allclose(oof.raw_score, oof[run.P5[2:]].sum(axis=1))
            assert np.allclose(oof.ev_unit, oof[run.P5].to_numpy() @ run.UNITS)
        receipt = json.loads((out/(key+".receipt.json")).read_text(encoding="utf-8-sig"))
        assert receipt["oof_sha256"] == base.file_sha(out/(key+".parquet"))
    monkeypatch.setattr(run,"fit_fold",lambda *args: pytest.fail("no refit on reuse"))
    repeat = run.run(tmp_path,out,cfg,"all",[lane],workers=1,smoke_windows=1,verify_sha256=False)
    assert {r["status"] for r in repeat["experiments"].values()} == {"SKIPPED_REUSE"}
    (out/(lane+"_C1.parquet")).write_bytes(b"corrupt")
    bad = run.run(tmp_path,out,cfg,"all",[lane],workers=1,smoke_windows=1,verify_sha256=False)
    assert "checkpoint" in bad["experiments"][lane+"_C1"]["error"]
    assert bad["experiments"][lane+"_T02_UNIT"]["status"] == "SKIPPED_REUSE"


def test_upstream_c1_verified_and_enriched(pack,tmp_path,monkeypatch):
    cfg, lane, _ = pack
    src, dest = tmp_path/"old", tmp_path/"new"
    base.run(tmp_path,src,cfg,[lane],["C1"],1,False)
    monkeypatch.setattr(run,"experiments",lambda *args:["C1"])
    monkeypatch.setattr(run,"fit_fold",lambda *args: pytest.fail("external C1 should not refit"))
    def once():
        return run.run(tmp_path,dest,cfg,"p0_targets",[lane],1,1,src,False,False)["experiments"][lane+"_C1"]
    assert once()["status"] == "DONE"
    a = pd.read_parquet(src/(lane+"_lightgbm_Full.parquet")).sort_values(base.KEY)
    b = pd.read_parquet(dest/(lane+"_C1.parquet")).sort_values(base.KEY)
    assert np.array_equal(a.prob_unb_seed_2024,b.raw_score_seed_2024)
    assert set(["pool_tag","league","ready_at","market_name","window_cutoff_utc"]) <= set(b)
    sign = src/(lane+"_lightgbm_Full.receipt.json")
    meta = json.loads(sign.read_text())
    meta["identity"]["smoke_windows"] = 0
    sign.write_text(json.dumps(meta))
    assert "identity/hash" in once()["error"]


def test_split_small_or_single_class_isolated(pack,tmp_path,monkeypatch):
    cfg, lane, data = pack
    data["kind"] = "total"
    # 少数分组不足 200；其他实验仍必须完成。此处也走真实进程池。
    data.loc[data.mcat.eq("card"),"mcat"] = "goal"
    data.loc[[0,1],"mcat"] = "card"
    data.to_parquet(tmp_path/cfg["tracks"][lane]["data_file"],index=False)
    monkeypatch.setattr(run,"experiments",lambda *args:["M01_split_mcat","T01_WIN"])
    out = tmp_path/"batch"
    report = run.run(tmp_path,out,cfg,"all",[lane],2,1,None,False,False)["experiments"]
    failed = report[lane+"_M01_split_mcat"]
    assert failed["status"] == "FAILED" and ">=200 and two classes" in failed["error"]
    assert not (out/(lane+"_M01_split_mcat.parquet")).exists()
    assert report[lane+"_T01_WIN"]["status"] == "DONE"
    assert all(os.environ[key] == "1" for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"))


def test_split_fit_is_disjoint_and_c1_matches_original(pack, monkeypatch):
    cfg, lane, raw = pack
    df = base.prepare(raw.assign(market_name=raw.market), lane, cfg)
    plan = base.windows(df, cfg, 1)
    key, ti, vi = plan[0]
    cols = cfg["tracks"][lane]["full_features"]
    c1 = run.fit_experiment(df, plan, cfg, lane, "C1", cols)
    mean, spread, seeds = base.fit_probs("lightgbm", df.loc[ti,cols], df.loc[ti,"y_unb"], df.loc[vi,cols], cfg)
    assert np.array_equal(c1.raw_score,mean) and np.array_equal(c1.seed_std,spread)
    for seed, p in seeds.items():
        assert np.array_equal(c1[f"raw_score_seed_{seed}"], p)
    seen = []
    def inspect(tr, va, cols, cfg, exp, cutoff):
        assert tr.pool_tag.unique().tolist() == va.pool_tag.unique().tolist()
        assert tr["_ready"].max() < cutoff <= va["_decision"].min()
        assert not set(tr.match_id) & set(va.match_id)
        seen.extend(va.index)
        return pd.DataFrame({"raw_score": .5}, index=va.index)
    monkeypatch.setattr(run,"fit_fold", inspect)
    result = run.fit_experiment(df,plan,cfg,lane,"M02_split_pool_tag",cols)
    assert len(result) == len(vi) and sorted(seen) == list(vi)
