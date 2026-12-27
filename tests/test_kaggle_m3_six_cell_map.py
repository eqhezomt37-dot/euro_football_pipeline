"""纯合成回归：不访问真实包，不修改冻结参数，不产生任何正式 OOF。"""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.research

from bases.research_base import CONFIG_PATH, load_research_base
from dataprep.odds_expand import ALL_20_MARKETS
from scripts import kaggle_m3_six_cell_map as runner


@pytest.fixture(scope="module")
def cfg():
    return runner.load_config()


def table(cfg, lane="big5_live", cold=1):
    markets = sorted(ALL_20_MARKETS)
    n = cold + 5 + 1
    kick = pd.to_datetime(["2022-08-10T19:00Z"]*cold + ["2023-08-01T03:00Z"]*5 + ["2023-09-04T19:00Z"], utc=True)
    k = np.arange(n * len(markets))
    body = {"market": np.tile(markets, n), "line": np.full(len(k), .25),
            "side": "over", "season": np.repeat(["2022-23"]*cold + ["2023-24"]*6, 20),
            "match_id": np.repeat(np.arange(n, dtype=np.uint32) + 2**31, 20),
            "kickoff_utc": kick.repeat(20), "label_available_at": (kick + pd.Timedelta(hours=3)).repeat(20),
            "opening_covered": True, "is_star": np.tile([int(m.startswith(("home_", "away_"))) for m in markets], n),
            "unit": np.where(k % 3 == 0, -1., .5), "y_unb": (k % 3 != 0).astype(np.int64),
            "hk_odds": .91}
    for j, field in enumerate(cfg["tracks"][lane]["full_features"]):
        body[field] = np.where((k+j)%7, (k+j)%13, np.nan)
    return pd.DataFrame(body)


def test_frozen_sources_identical(cfg, tmp_path):
    actual, digest = load_research_base()
    assert actual == cfg == runner.load_config(CONFIG_PATH)
    assert runner.semantic(cfg) == digest
    assert set(ALL_20_MARKETS) == runner.ALL20 and len(runner.ALL20) == 20
    conf = tmp_path / "wrong.yaml"
    with pytest.raises(FileNotFoundError):
        runner.load_config(conf)
    conf.write_text(runner.FROZEN_YAML.replace("min_train_rows: 10000", "min_train_rows: 20"), encoding="utf8")
    with pytest.raises(ValueError, match="frozen"):
        runner.load_config(conf)
    conf.write_text(runner.FROZEN_YAML + "\nversion: research_base_v1\n", encoding="utf8")
    with pytest.raises(ValueError, match="duplicate"):
        runner.load_config(conf)


@pytest.mark.parametrize("mutation,expected", [
    ("season", "season"), ("date", "season"), ("btts", "ALL_20"), ("substitute", "ALL_20"),
    ("float_id", "int64"), ("wide_id", "int64"), ("duplicate", "opportunity"),
    ("no_maturity", "label_available_at"), ("proxy", "proxy"), ("silent_floor", "proxy"),
    ("date_only", "exact kickoff"), ("local_time", "exact kickoff")])
def test_fail_closed(cfg, mutation, expected):
    data = table(cfg)
    if mutation == "season": data.loc[0, "season"] = "2026-27"
    if mutation == "date": data.loc[0, "kickoff_utc"] = pd.Timestamp("2026-07-01", tz="UTC")
    if mutation in {"btts", "substitute"}:
        data.loc[data.market == "card_line", "market"] = "btts" if mutation == "btts" else "unknown"
    if mutation == "float_id": data["match_id"] = data.match_id.astype(np.float64)
    if mutation == "wide_id": data["match_id"] = np.uint64(2**63)
    if mutation == "duplicate": data = pd.concat([data, data.iloc[:1]], ignore_index=True)
    if mutation == "no_maturity": data = data.drop(columns="label_available_at")
    if mutation == "proxy": data["label_ready_source"] = "floor_150min_proxy"
    if mutation == "silent_floor": data["label_available_at"] = data.kickoff_utc + pd.Timedelta(minutes=150)
    if mutation in {"date_only", "local_time"}:
        data["match_date"] = data.kickoff_utc.dt.strftime("%Y-%m-%d" if mutation == "date_only" else "%Y-%m-%d %H:%M:%S")
        data = data.drop(columns="kickoff_utc")
    with pytest.raises(ValueError, match=expected):
        runner.prepare(data, "big5_live", cfg)


def test_window_cutoffs_and_early_filter(cfg):
    data = table(cfg, "big5_early", cold=502)
    # 八月凌晨场属于七月末销售日，严格按较早的冻结预测时点，不用 8/1 零时。
    cutoff = pd.Timestamp("2023-07-31 11:00:00Z")
    data.loc[0, "label_available_at"] = cutoff
    data.loc[1, "label_available_at"] = cutoff - pd.Timedelta(nanoseconds=1)
    data.loc[2, "label_available_at"] = data.at[2, "kickoff_utc"] + pd.Timedelta(minutes=90)
    data.loc[3, "opening_covered"] = False
    df = runner.prepare(data, "big5_early", cfg)
    assert df.match_id.dtype == np.dtype("int64") and df.match_id.min() == 2**31
    assert len(df) == len(data)-1
    assert df.loc[(df.match_id == data.at[2, "match_id"]) & (df.market == data.at[2, "market"]), "_ready"].item() == data.at[2, "kickoff_utc"] + pd.Timedelta(minutes=150)
    key, train, valid = runner.windows(df, cfg, 1)[0]
    assert key == "2023-24_2023-08" and len(train) == 10038
    assert df.loc[train, "_ready"].max() == cutoff - pd.Timedelta(nanoseconds=1)
    assert set(df.loc[train, "match_id"]).isdisjoint(df.loc[valid, "match_id"])
    assert len(df.loc[valid]) == 100
    with pytest.raises(ValueError, match="31 Dev windows"):
        runner.windows(df, cfg, 0)
    # 用同一行对 36 个月下界做纳秒边界试验，不能丢掉下界本身。
    idx = df.index[df._ready < cutoff][:2]
    df.loc[idx[0], "_ready"] = cutoff - pd.DateOffset(months=36)
    df.loc[idx[1], "_ready"] = cutoff - pd.DateOffset(months=36) - pd.Timedelta(nanoseconds=1)
    _, train2, _ = runner.windows(df, cfg, 1)[0]
    assert idx[0] in train2 and idx[1] not in train2


def test_local_standalone_smoke_and_checkpoint(tmp_path, cfg, monkeypatch):
    lane, name = "big5_live", "big5_live_logistic_Slim"
    src = tmp_path / cfg["tracks"][lane]["data_file"]
    data = table(cfg, lane, cold=501)
    data.to_parquet(src, index=False)
    copied = tmp_path / "kaggle_m3_six_cell_map.py"
    shutil.copyfile(runner.__file__, copied)
    out = tmp_path / "out"
    cmd = [sys.executable, "-B", str(copied), "--data-dir", str(tmp_path), "--out-dir", str(out),
           "--tracks", lane, "--cells", "C4", "--smoke-windows", "1"]
    assert runner.file_sha(src) == hashlib.sha256(src.read_bytes()).hexdigest()
    # 默认真实数据校验必须早于任何 fit 或输出。
    fail = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)
    assert fail.returncode != 0 and "SHA-256 mismatch" in fail.stderr and not list(out.glob("*.parquet"))
    success = subprocess.run(cmd + ["--skip-sha256"], cwd=tmp_path, capture_output=True, text=True, check=True)
    assert "[1/1]" in success.stdout
    summary = json.loads((out / "kaggle_m3_6cell_summary.json").read_text())
    cell = summary["cells"][name]
    assert summary["verify_sha256"] is False
    assert cell["identity"]["clock"] == "closing_J1_proxy_not_true_T20"
    oof = pd.read_parquet(out / cell["oof_file"])
    signed = json.loads((out / f"{name}.receipt.json").read_text(encoding="utf-8"))
    assert signed["status"] == "DONE" and signed["rows"] == len(oof)
    assert signed["oof_sha256"] == runner.file_sha(out / cell["oof_file"])
    assert len(oof) == 100 and oof.match_id.dtype == np.dtype("int64") and oof.match_id.min() > 2**31
    assert oof.prob_unb.between(0., 1.).all() and oof.seed_std.eq(0).all()
    assert {"prob_unb_seed_42", "prob_unb_seed_2024"} <= set(oof)
    assert np.allclose(oof[["prob_unb_seed_42", "prob_unb_seed_2024"]].mean(axis=1), oof.prob_unb, atol=1e-12)
    assert set(cell["by_seed"].keys()) == {"42", "2024"} and cell["seed_stability"]["max_abs_diff"] == 0.0
    assert set(runner.OUTPUT + ["hk_odds", "kickoff_utc"]) <= set(oof)
    assert sum(v["rows"] for v in cell["by_is_star"].values()) == 100
    assert cell["all"]["top25_picks"] == 2  # ceil(5/4)，不是按 100 个候选取 25 条。
    monkeypatch.setattr(runner, "fit_probs", lambda *args: pytest.fail("reused result must not refit"))
    assert runner.run(tmp_path, out, cfg, [lane], ["C4"], 1, False)["cells"] == summary["cells"]
    with pytest.raises(ValueError, match="stale/corrupt"):
        runner.run(tmp_path, out, cfg, [lane], ["C4"], 2, False)
    with (out / cell["oof_file"]).open("ab") as f:
        f.write(b"unexpected")
    with pytest.raises(ValueError, match="stale/corrupt"):
        runner.run(tmp_path, out, cfg, [lane], ["C4"], 1, False)
    with pytest.raises(ValueError, match="synthetic smoke"):
        runner.run(tmp_path, out, cfg, [lane], ["C4"], 0, False)


def test_metric_tie_order_and_constants(cfg):
    vals = table(cfg).assign(prob_unb=.5)
    a, b = runner.metrics(vals), runner.metrics(vals.sample(frac=1, random_state=8))
    assert a == b and a["rank_ic"] is None and a["brier"] == .25
    assert a["log_loss"] == pytest.approx(np.log(2.)) and a["top25_picks"] == 2
    assert runner.metrics(vals.iloc[:0])["top25_unbeaten"] is None


@pytest.mark.parametrize("model", ["lightgbm", "logistic", "xgboost"])
def test_tiny_model_fit_with_native_missing_values(model, cfg):
    # 仅验证拟合/预测路径和双 seed 回执；不把合成得分当作模型优劣证据。
    rng = np.random.default_rng(7)
    x = pd.DataFrame(rng.normal(size=(320, 3)), columns=["signal", "constant", "empty"])
    x["constant"], x["empty"] = 1., np.nan
    y = x.signal.gt(0).astype(np.int64)
    x.loc[x.index % 7 == 0, "signal"] = np.nan
    valid = x.iloc[:8].copy()
    p, spread, per_seed = runner.fit_probs(model, x.iloc[8:], y.iloc[8:], valid, cfg)
    assert np.all((p >= 0) & (p <= 1)) and np.all((spread >= 0) & (spread <= .5))
    assert set(per_seed.keys()) == {42, 2024}
    assert np.allclose(0.5 * (per_seed[42] + per_seed[2024]), p, atol=1e-12)
    assert np.allclose(0.5 * np.abs(per_seed[42] - per_seed[2024]), spread, atol=1e-12)
    # 外折其余观测的极值不能影响第一行预测；预处理只在 fit 折拟合。
    valid.loc[valid.index[1:], "signal"] = 1e5
    q, repeat_spread, repeat_seed = runner.fit_probs(model, x.iloc[8:], y.iloc[8:], valid, cfg)
    assert p[0] == q[0] and repeat_spread[0] == spread[0] and per_seed[42][0] == repeat_seed[42][0]


def test_m008_floor_proxy_requires_explicit_opt_in_and_records_evidence(tmp_path, cfg):
    # M0.08 历史地板代理必须显式声明并写入回执；时间倒挂依然硬阻断。
    lane = "big5_live"
    data = table(cfg, lane, cold=501)
    data["label_available_at"] = data.kickoff_utc + pd.Timedelta(minutes=150)
    with pytest.raises(ValueError, match="proxy"):
        runner.prepare(data, lane, cfg)
    bad = data.copy()
    bad.loc[0, "label_available_at"] = bad.at[0, "kickoff_utc"] - pd.Timedelta(minutes=1)
    with pytest.raises(ValueError, match="impossible"):
        runner.prepare(bad, lane, cfg, allow_m008_floor_proxy=True)
    src = tmp_path / cfg["tracks"][lane]["data_file"]
    data.to_parquet(src, index=False)
    summary = runner.run(tmp_path, tmp_path / "out", cfg, [lane], ["C4"],
                         smoke_windows=1, verify_sha256=False, allow_m008_floor_proxy=True)
    assert summary["maturity_evidence"] == "m008_floor_proxy_150m"
    assert summary["cells"]["big5_live_logistic_Slim"]["identity"]["maturity_evidence"] == "m008_floor_proxy_150m"
