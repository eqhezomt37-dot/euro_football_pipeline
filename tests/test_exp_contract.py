"""P0 实验契约 CLI 与校验纯函数单测。"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import exp


def _make_sample_parquet(tmp_path: Path) -> tuple[Path, str]:
    """生成轻量临时 Parquet 与其真实 SHA-256，供训练前契约破坏用例隔离测试。"""
    ds_path = tmp_path / "mini_big5.parquet"
    df = pd.DataFrame(
        {
            "match_id": np.array([3945872640, 3945872641], dtype=np.int64),
            "season": ["2023-24", "2024-25"],
            "pool_tag": ["Real_Asian", "Real_Asian"],
            "price_origin": ["observed", "observed"],
            "is_star": np.array([0, 0], dtype=np.int64),
            "kind": ["total", "hcap"],
            "hk_odds": [0.88, 0.92],
            "unit": [1.0, -1.0],
        }
    )
    df.to_parquet(ds_path, index=False)
    return ds_path, exp.sha256_file(ds_path)


def _valid_manifest(ds_path: Path, ds_sha: str) -> dict:
    return {
        "experiment_id": "EXP-P0-UNIT-TEST",
        "base_commit": "259743f",
        "lane": "big5_live",
        "dataset": {
            "path": str(ds_path),
            "sha256": ds_sha,
            "cutoff_protocol": "closing_proxy_j1",
        },
        "feature_contract": {
            "contract_id": "mini_v1",
            "required_columns": ["match_id", "season", "pool_tag", "price_origin", "hk_odds", "unit"],
        },
        "windows_spec": {
            "cadence": "monthly",
            "anchors_or_count": 36,
        },
        "locked_k": {
            "id": "locked_k_v1",
            "dynamic": False,
            "quotas": {"2023-24": 300, "2024-25": 300, "2025-26": 300},
        },
        "fit_id": "fit_v34_live",
        "eval_id": "eval_v34_live_36w",
        "policy_id": "policy_v34_live",
        "baseline_ref": "prod-v34-live-20261214-j1",
        "candidate_ref": "cand-v35-test",
        "seed": 42,
        "resources": {
            "workers": 6,
            "inner_threads": 1,
            "native_bin_cache": False,
        },
        "scale_mode": "self_calibrated",
        "open_season_used": False,
    }


def test_validate_baseline_manifest_and_cli_pass() -> None:
    """现役基准 manifest 必须直接通过 validate 纯函数与 CLI 校验。"""
    baseline_path = ROOT / "research/manifests/baseline_big5_live_j1.json"
    manifest = exp.load_manifest(baseline_path)
    # 若环境缺少大底表则仅跳过文件存在校验；本地存在时做全量 SHA-256 与列校验。
    ds_exists = (ROOT / manifest["dataset"]["path"]).is_file()
    errors = exp.validate_manifest(manifest, root=ROOT, check_dataset_file=ds_exists)
    assert errors == []

    cli_args = ["validate", str(baseline_path)]
    if not ds_exists:
        cli_args.append("--skip-dataset-check")
    assert exp.main(cli_args) == 0


def test_validate_blocks_four_corrupted_inputs_before_training(tmp_path: Path) -> None:
    """故意破坏 4 项输入（sha256 / 缺列 / 非法 cutoff 或 quarterly 代理 monthly / 未锁 K），全部训练前硬拦截。"""
    ds_path, ds_sha = _make_sample_parquet(tmp_path)
    base = _valid_manifest(ds_path, ds_sha)
    assert exp.validate_manifest(base, root=tmp_path, check_dataset_file=True) == []

    # 1. 篡改数据 sha256
    bad_sha = copy.deepcopy(base)
    bad_sha["dataset"]["sha256"] = "0" * 64
    errs_sha = exp.validate_manifest(bad_sha, root=tmp_path, check_dataset_file=True)
    assert any("sha256" in e for e in errs_sha)

    # 2. 缺失特征列
    bad_col = copy.deepcopy(base)
    bad_col["feature_contract"]["required_columns"].append("nonexistent_feature_col")
    errs_col = exp.validate_manifest(bad_col, root=tmp_path, check_dataset_file=True)
    assert any("nonexistent_feature_col" in e for e in errs_col)

    # 3a. 非法 cutoff_protocol
    bad_cutoff = copy.deepcopy(base)
    bad_cutoff["dataset"]["cutoff_protocol"] = "future_post_match_leak"
    errs_cutoff = exp.validate_manifest(bad_cutoff, root=tmp_path, check_dataset_file=True)
    assert any("cutoff_protocol" in e for e in errs_cutoff)

    # 3b. 禁止用 quarterly 代理 monthly
    bad_cadence = copy.deepcopy(base)
    bad_cadence["windows_spec"]["cadence"] = "quarterly"
    errs_cadence = exp.validate_manifest(bad_cadence, root=tmp_path, check_dataset_file=True)
    assert any("quarterly" in e for e in errs_cadence)

    # 4. 未锁定 locked_k（空 quotas 或开动态改 K）
    bad_k = copy.deepcopy(base)
    bad_k["locked_k"]["quotas"] = {}
    bad_k["locked_k"]["dynamic"] = True
    errs_k = exp.validate_manifest(bad_k, root=tmp_path, check_dataset_file=True)
    assert any("locked_k" in e for e in errs_k)


def test_validate_hard_blocks_workers_and_open_season(tmp_path: Path) -> None:
    """硬拦截 workers > 6、inner_threads != 1、native_bin_cache = True 及 open_season_used = True。"""
    ds_path, ds_sha = _make_sample_parquet(tmp_path)
    bad = _valid_manifest(ds_path, ds_sha)
    bad["resources"]["workers"] = 8
    bad["resources"]["inner_threads"] = 2
    bad["resources"]["native_bin_cache"] = True
    bad["open_season_used"] = True

    errors = exp.validate_manifest(bad, root=tmp_path, check_dataset_file=True)
    assert any("workers" in e for e in errors)
    assert any("inner_threads" in e for e in errors)
    assert any("native_bin_cache" in e for e in errors)
    assert any("open_season_used" in e for e in errors)


def test_check_observed_quote_eligibility_blocks_corner_asian_half_leak() -> None:
    """真报价双字段资格检查必须拦截挂在 Real_Asian 下的 corner_asian_half (model_derived)。"""
    df = pd.DataFrame(
        [
            {
                "match_id": np.int64(3945872640),
                "market_key": "corner_line",
                "mcat": "corner",
                "pool_tag": "Real_Asian",
                "price_origin": "observed",
                "is_star": 0,
                "is_half": 0,
                "kind": "total",
            },
            {
                "match_id": np.int64(3945872640),
                "market_key": "corner_asian_half",
                "mcat": "corner",
                "pool_tag": "Real_Asian",
                "price_origin": "model_derived",
                "is_star": 1,
                "is_half": 1,
                "kind": "hcap",
            },
            {
                "match_id": np.int64(3945872641),
                "market_key": "away_corner_ft",
                "mcat": "corner",
                "pool_tag": "Derived_Star",
                "price_origin": "model_derived",
                "is_star": 1,
                "is_half": 0,
                "kind": "team_total",
            },
        ]
    )
    report = exp.check_observed_quote_eligibility(df)
    assert report["ok"] is False
    assert report["eligible_rows"] == 1
    assert report["ineligible_rows"] == 2
    assert report["eligible_mask"].tolist() == [True, False, False]
    corner_half_violation = report["violations"][0]
    assert corner_half_violation["market_key"] == "corner_asian_half"
    assert "corner_asian_half_model_derived_leak" in corner_half_violation["reasons"]
    assert "price_origin=model_derived" in corner_half_violation["reasons"]


def test_validate_window_ref_origins_inconclusive_and_cross_domain_mix() -> None:
    """逐窗标尺出处校验：valid_n < 200 判 INCONCLUSIVE，跨训练域混用判 INVALID，干净一致判 PASS。"""
    clean_windows = [
        {
            "window_id": "2024-01",
            "ref_origin": "big5_only_cal_tail",
            "valid_n": 310,
            "row_keys_hash": "a" * 64,
            "scale_mode": "self_calibrated",
        },
        {
            "window_id": "2024-02",
            "ref_origin": "big5_only_cal_tail",
            "valid_n": 245,
            "row_keys_hash": "b" * 64,
            "scale_mode": "self_calibrated",
        },
    ]
    res_ok = exp.validate_window_ref_origins(clean_windows, min_valid_n=200)
    assert res_ok["status"] == "PASS" and res_ok["ok"] is True

    # 有效校准样本不足 200 -> INCONCLUSIVE
    low_n = copy.deepcopy(clean_windows)
    low_n[1]["valid_n"] = 180
    res_low = exp.validate_window_ref_origins(low_n, min_valid_n=200)
    assert res_low["status"] == "INCONCLUSIVE" and res_low["ok"] is False
    assert any("2024-02" in r and "180" in r for r in res_low["reasons"])

    # 跨训练域混用不同 ref_origin -> INVALID
    mixed = copy.deepcopy(clean_windows)
    mixed[1]["ref_origin"] = "big5_plus_m2_cal_tail"
    res_mix = exp.validate_window_ref_origins(mixed, min_valid_n=200)
    assert res_mix["status"] == "INVALID" and res_mix["ok"] is False
    assert any("混用标尺" in r for r in res_mix["reasons"])


def test_decision_card_atomic_write_five_slots_and_no_overwrite(tmp_path: Path) -> None:
    """决策卡必须包含 5 个固定对决槽位、原子落盘，且同一 run_id/目标文件拒绝覆写。"""
    ds_path, ds_sha = _make_sample_parquet(tmp_path)
    manifest_path = tmp_path / "exp_manifest.json"
    manifest_path.write_text(
        json.dumps(_valid_manifest(ds_path, ds_sha), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "result": "POLICY_MISMATCH",
                "blockers": ["old floor changed direction at equal count"],
                "comparisons": {
                    "bare": {"delta_unbeaten_pp": 0.45},
                    "incumbent": {"picks": 960},
                    "legacy_transfer": {"picks": 960, "delta_unbeaten_pp": -0.3},
                    "fair_adapt": {"picks": 960, "delta_unbeaten_pp": 0.35},
                    "loo": {"away_corner_155": -0.25},
                },
                "evidence": {"l1": "pass", "l2": "run_001", "l3": None, "shadow": None},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    out_path = tmp_path / "decisions" / "run_001.json"
    rc = exp.main(
        [
            "card",
            "--manifest",
            str(manifest_path),
            "--run-id",
            "run_001",
            "--out",
            str(out_path),
            "--metrics",
            str(metrics_path),
        ]
    )
    assert rc == 0
    assert out_path.is_file()

    card = json.loads(out_path.read_text(encoding="utf-8"))
    assert card["run_id"] == "run_001"
    assert tuple(card["comparisons"].keys()) == exp.COMPARISON_SLOTS
    assert card["policy_search"]["validation"] == "nested_forward"
    assert card["policy_search"]["open_season_used"] is False
    assert card["promotion"]["approval_required"] is True
    assert card["promotion"]["eligible"] is False
    assert card["result"] == "POLICY_MISMATCH"

    # 同一目标路径再次写入必须拒绝覆写（防止多窗口覆盖）
    with pytest.raises(FileExistsError):
        exp.write_decision_card(card, out_path)
