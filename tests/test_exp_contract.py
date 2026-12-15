"""P0 实验契约 CLI 与校验纯函数单测。"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

from core.picks_common import split_daily_tiers
from model.core.selector import SelectorPolicy, bet_keys, select_official_picks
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


def _sample_window_receipts(n: int = 2) -> list[dict]:
    return [
        {
            "window_id": f"2024-{m:02d}",
            "ref_origin": "big5_only_cal_tail",
            "valid_n": 300,
            "row_keys_hash": f"{m:064x}",
            "scale_mode": "self_calibrated",
        }
        for m in range(1, n + 1)
    ]


def test_decision_card_atomic_write_five_slots_and_no_overwrite(tmp_path: Path) -> None:
    """决策卡必须由真裁决器自动推导判词（不信外部 result）、含 5 槽位与 1 行摘要，且拒绝覆写。"""
    ds_path, ds_sha = _make_sample_parquet(tmp_path)
    manifest_path = tmp_path / "exp_manifest.json"
    manifest_path.write_text(
        json.dumps(_valid_manifest(ds_path, ds_sha), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    win_recs = _sample_window_receipts(2)
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                # 故意填一个虚假的 PASS，验证真裁决器不会盲信，而是根据 fair_adapt 不败率下跌自动判 POLICY_MISMATCH
                "result": "PASS",
                "window_records": win_recs,
                "expected_window_ids": [w["window_id"] for w in win_recs],
                "comparisons": {
                    "bare": {"passed": True, "delta_unbeaten_pp": 0.45, "delta_logloss": -0.0002},
                    "incumbent": {"picks": 960, "unbeaten_rate": 64.54, "pure_unit": 287.5, "pure_unit_dd": 8.0, "max_losing_streak": 6, "roi_pct": 11.08},
                    "legacy_transfer": {"picks": 960, "unbeaten_rate": 63.10, "pure_unit": 250.0},
                    "fair_adapt": {"picks": 1000, "unbeaten_rate": 63.80, "pure_unit": 289.5, "pure_unit_dd": 8.5, "max_losing_streak": 6, "roi_pct": 9.8},
                    "loo": {"away_corner_155": -0.25},
                },
                "evidence": {"l1": "pass", "l2": "run_001", "l3": "l3_36w_verified", "shadow": None},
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
    assert card["one_line_summary"].startswith("POLICY_MISMATCH | big5_live |")

    # 同一目标路径再次写入必须拒绝覆写（防止多窗口覆盖）
    with pytest.raises(FileExistsError):
        exp.write_decision_card(card, out_path)


def test_exact_window_set_blocks_missing_plus_duplicate_36() -> None:
    """缺 1 月同时复制相邻月且总数仍为 36 窗时，必须被精确窗口集合校验拦截。"""
    expected = [f"2023-24_2023-{m:02d}" for m in range(8, 13)] + [f"2024-25_2024-{m:02d}" for m in range(1, 13)]
    expected += [f"2025-26_2025-{m:02d}" for m in range(1, 13)] + [f"2025-26_2026-{m:02d}" for m in range(1, 8)]
    assert len(expected) == 36

    # 删除最后一个窗口，并复制第一个窗口凑满 36 条
    tampered_ids = expected[:-1] + [expected[0]]
    assert len(tampered_ids) == 36
    records = [
        {
            "window_id": wid,
            "ref_origin": "big5_only_cal_tail",
            "valid_n": 260,
            "row_keys_hash": f"{i:064x}",
            "scale_mode": "self_calibrated",
        }
        for i, wid in enumerate(tampered_ids)
    ]
    res = exp.validate_window_ref_origins(records, min_valid_n=200, expected_window_ids=expected)
    assert res["status"] == "INVALID" and res["ok"] is False
    assert any("重复 window_id" in r for r in res["reasons"])
    assert any("缺少预注册窗口" in r for r in res["reasons"])


def test_verdict_blocks_forged_pass_without_receipts(tmp_path: Path) -> None:
    """外部伪造 result=PASS 或缺少 L3/窗口收据时，必须判 REJECT_EVIDENCE_INVALID。"""
    ds_path, ds_sha = _make_sample_parquet(tmp_path)
    manifest = _valid_manifest(ds_path, ds_sha)

    card_forged = exp.build_decision_card(manifest, run_id="forged_01", metrics={"result": "PASS"})
    assert card_forged["result"] == "REJECT_EVIDENCE_INVALID"
    assert card_forged["promotion"]["eligible"] is False
    assert any("L3" in b or "window_records" in b for b in card_forged["blockers"])


def test_verdict_five_lane_natural_volume_north_star(tmp_path: Path) -> None:
    """五线独立北极星：竞彩命中涨但 ¥1,000 净收益跌判 POLICY_MISMATCH；临场全过才判 PASS。"""
    ds_path, ds_sha = _make_sample_parquet(tmp_path)
    win_recs = _sample_window_receipts(2)
    win_ids = [w["window_id"] for w in win_recs]

    # 1. 竞彩 2 串 1：命中率提高但 ¥1,000 模拟净收益下降 -> POLICY_MISMATCH
    jc_manifest = _valid_manifest(ds_path, ds_sha)
    jc_manifest["lane"] = "jc_big5_2x1"
    jc_receipts = {
        "window_records": win_recs,
        "expected_window_ids": win_ids,
        "evidence": {"l1": "ok", "l2": "ok", "l3": "jc_36w"},
        "comparisons": {
            "bare": {"passed": True, "delta_logloss": -0.001},
            "incumbent": {"hit_rate": 47.0, "net_profit_cny": 23862.0, "daily_dd_cny": 4023.0},
            "fair_adapt": {"hit_rate": 51.0, "net_profit_cny": 21000.0, "daily_dd_cny": 3900.0},
        },
    }
    jc_verdict = exp.evaluate_verdict(jc_manifest, jc_receipts)
    assert jc_verdict["result"] == "POLICY_MISMATCH"
    assert any("模拟净收益" in b for b in jc_verdict["blockers"])

    # 2. 五大临场：证据、纯模型、自然出单不败率/回撤/纯 unit/实水全过 -> PASS
    live_manifest = _valid_manifest(ds_path, ds_sha)
    live_receipts = {
        "window_records": win_recs,
        "expected_window_ids": win_ids,
        "evidence": {"l1": "ok", "l2": "ok", "l3": "live_36w"},
        "comparisons": {
            "bare": {"passed": True, "delta_unbeaten_pp": 0.40, "delta_logloss": -0.0003},
            "incumbent": {"picks": 1382, "unbeaten_rate": 64.54, "pure_unit": 287.5, "pure_unit_dd": 8.0, "max_losing_streak": 6, "roi_pct": 11.08},
            "fair_adapt": {"picks": 1410, "unbeaten_rate": 64.80, "pure_unit": 298.0, "pure_unit_dd": 7.5, "max_losing_streak": 6, "roi_pct": 11.40, "added_unbeaten_rate": 66.0},
        },
    }
    live_verdict = exp.evaluate_verdict(live_manifest, live_receipts)
    assert live_verdict["result"] == "PASS"
    assert live_verdict["one_line_summary"].startswith("PASS | big5_live |")


def test_write_decision_card_concurrent_no_clobber(tmp_path: Path) -> None:
    """并发多线程写入同一决策卡路径，仅一方成功且赢家字节永不被覆写。"""
    target = tmp_path / "decisions" / "concurrent_run.json"

    def _attempt(worker_id: int) -> tuple[bool, int]:
        try:
            exp.write_decision_card({"winner": worker_id, "payload": "x" * 256}, target)
            return True, worker_id
        except FileExistsError:
            return False, worker_id

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(_attempt, range(8)))

    winners = [wid for ok, wid in outcomes if ok]
    assert len(winners) == 1
    saved = json.loads(target.read_text(encoding="utf-8"))
    assert saved["winner"] == winners[0]


def test_selector_matches_split_daily_tiers_exact_keys() -> None:
    """唯一纯 selector 在港水 0.76 边界、同分 tie-break 与客角 1.55 空场补漏上与生产 split_daily_tiers 逐键一致。"""
    frame = pd.DataFrame(
        [
            # 场 1：有 >=1.82 原单（全场大小牌）+ 客角 1.65，客角不得抢占原单
            {"match_id": np.int64(3945872640), "season": "2024-25", "round_no": 8, "pool_tag": "Real_Asian", "mcat": "card", "kind": "total", "is_star": 0, "is_half": 0, "market_key": "card_line", "market": "全场大小牌", "side_tag": "Under", "line": 4.5, "hk_odds": 0.76, "score_x": 1.85},
            {"match_id": np.int64(3945872640), "season": "2024-25", "round_no": 8, "pool_tag": "Derived_Star", "mcat": "corner", "kind": "team_total", "is_star": 1, "is_half": 0, "market_key": "away_corner_ft", "market": "全场客队角球*", "side_tag": "Under", "line": 4.5, "hk_odds": 0.85, "score_x": 1.65},
            # 场 2：无 >=1.82 原单，客角 1.60 命中空场补漏；另有港水 0.759 废单应被水门拦掉
            {"match_id": np.int64(3945872641), "season": "2024-25", "round_no": 8, "pool_tag": "Real_Asian", "mcat": "card", "kind": "total", "is_star": 0, "is_half": 0, "market_key": "card_line", "market": "全场大小牌", "side_tag": "Under", "line": 4.5, "hk_odds": 0.759, "score_x": 2.10},
            {"match_id": np.int64(3945872641), "season": "2024-25", "round_no": 8, "pool_tag": "Derived_Star", "mcat": "corner", "kind": "team_total", "is_star": 1, "is_half": 0, "market_key": "away_corner_ft", "market": "全场客队角球*", "side_tag": "Under", "line": 3.5, "hk_odds": 0.82, "score_x": 1.60},
            # 场 3：同分 1.90 检验确定性 tie-break
            {"match_id": np.int64(3945872642), "season": "2024-25", "round_no": 8, "pool_tag": "Real_Asian", "mcat": "goal", "kind": "total", "is_star": 0, "is_half": 0, "market_key": "goal_line", "market": "全场大小球", "side_tag": "Over", "line": 2.5, "hk_odds": 0.90, "score_x": 1.90},
            {"match_id": np.int64(3945872642), "season": "2024-25", "round_no": 8, "pool_tag": "Real_Asian", "mcat": "card", "kind": "total", "is_star": 0, "is_half": 0, "market_key": "card_line", "market": "全场大小牌", "side_tag": "Under", "line": 4.5, "hk_odds": 0.90, "score_x": 1.90},
            # 场 4：半场主队角球* 1.65 不得放宽（维持 1.82）
            {"match_id": np.int64(3945872643), "season": "2024-25", "round_no": 8, "pool_tag": "Derived_Star", "mcat": "corner", "kind": "team_total", "is_star": 1, "is_half": 1, "market_key": "home_corner_h1", "market": "半场主队角球*", "side_tag": "Under", "line": 2.5, "hk_odds": 0.88, "score_x": 1.65},
        ]
    )
    overrides = {"全场客队角球*": 1.55, "半场客队角球*": 1.55}
    policy = SelectorPolicy(
        pool="all_20",
        min_season_round=5,
        min_hk=0.76,
        regular_threshold=1.82,
        market_regular_thresholds=overrides,
    )
    sel_picks = select_official_picks(frame, score_col="score_x", policy=policy)

    prod_in = frame.loc[frame["hk_odds"] >= 0.76].copy()
    prod_in["score"] = prod_in["score_x"]
    prod_picks, _, _ = split_daily_tiers(
        prod_in,
        thresholds={"super_signal": 2.30, "high_confidence": 2.00, "regular": 1.82, "reference": 1.60},
        match_cap=1,
        market_regular_thresholds=overrides,
    )
    assert sorted(bet_keys(sel_picks).tolist()) == sorted(bet_keys(prod_picks).tolist())
    assert len(sel_picks) == 3
    assert set(sel_picks["match_id"].tolist()) == {3945872640, 3945872641, 3945872642}
