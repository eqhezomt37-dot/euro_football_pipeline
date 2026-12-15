"""V3.5 Research Reset P0 契约不变量单测套件（覆盖 T01–T10 全部核心门禁）。"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

from model.core.selector import (
    SelectorPolicy,
    bet_keys,
    is_derived_corner_mask,
    select_official_picks,
)
from model.policy.auto_adapt import (
    PolicyCandidate,
    default_early_verify_grid,
    default_live_verify_grid,
    resolve_lane_policy_spec,
    run_block_placebo_test,
    run_nested_policy_adapt,
    summarize_picks_dual_ledger,
)
from scripts import exp


def _make_panel(n_per_season: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(12345)
    rows = []
    base_mid = 3_600_000_000
    for s_idx, season in enumerate(("2023-24", "2024-25", "2025-26", "2026-27")):
        for m_idx in range(n_per_season):
            mid = np.int64(base_mid + s_idx * 10000 + m_idx)
            day = f"202{3 + s_idx}-{(m_idx % 9) + 1:02d}-{(m_idx % 25) + 1:02d}"
            ko = f"{day}T15:00:00Z"
            latent = float(rng.normal(0.0, 1.0))
            for mk, market, side, orig, is_star, pool_tag, mcat, line in (
                ("card_line", "全场大小牌", "under", "observed", 0, "Real_Asian", "card", 4.5),
                ("card_line", "全场大小牌", "over", "observed", 0, "Real_Asian", "card", 4.5),
                ("away_corner_ft", "全场客队角球*", "under", "model_derived", 1, "Derived_Star", "corner", 4.5),
            ):
                sign = 1.0 if side == "under" else -1.0
                score_a = 1.70 + 0.30 * sign * latent + float(rng.normal(0.0, 0.2))
                score_b = score_a + float(rng.normal(0.0, 0.1))
                p_win = 1.0 / (1.0 + np.exp(-0.35 * sign * latent))
                unit = 1.0 if rng.random() < p_win else -1.0
                rows.append(
                    {
                        "match_id": mid,
                        "season": season,
                        "league": "英超" if m_idx % 2 == 0 else "西甲",
                        "kickoff_utc": ko,
                        "sales_day": day,
                        "round_no": 8 + (m_idx % 20),
                        "pool_tag": pool_tag,
                        "mcat": mcat,
                        "kind": "total" if mk == "card_line" else "team_total",
                        "is_star": is_star,
                        "is_half": 0,
                        "price_origin": orig,
                        "market_key": mk,
                        "market": market,
                        "side_tag": side,
                        "line": line,
                        "hk_odds": 0.88,
                        "score_a": score_a,
                        "score_b": score_b,
                        "unit": unit,
                    }
                )
    return pd.DataFrame(rows)


def test_t01_early_drop_derived_corner_before_match_competition() -> None:
    """T01：早盘停推算角必须在同场竞争前剔除推算角球，让同场合法真报价有机会胜出。"""
    df = pd.DataFrame(
        [
            # 同场：推算客角 2.15 > 真报价牌盘 1.90；早盘启用 drop_derived_corner 后应选中牌盘而非被推算角占坑
            {"match_id": np.int64(3700000001), "season": "2024-25", "round_no": 10, "pool_tag": "Derived_Star", "mcat": "corner", "kind": "team_total", "is_half": 0, "is_star": 1, "price_origin": "model_derived", "market_key": "away_corner_ft", "market": "全场客队角球*", "side_tag": "under", "line": 4.5, "hk_odds": 0.90, "score": 2.15},
            {"match_id": np.int64(3700000001), "season": "2024-25", "round_no": 10, "pool_tag": "Real_Asian", "mcat": "card", "kind": "total", "is_half": 0, "is_star": 0, "price_origin": "observed", "market_key": "card_line", "market": "全场大小牌", "side_tag": "under", "line": 4.5, "hk_odds": 0.90, "score": 1.90},
            # 场 2：半场主让角* 虽在 Real_Asian 但 price_origin=model_derived，亦属于推算角球
            {"match_id": np.int64(3700000002), "season": "2024-25", "round_no": 10, "pool_tag": "Real_Asian", "mcat": "corner", "kind": "hcap", "is_half": 1, "is_star": 1, "price_origin": "model_derived", "market_key": "corner_asian_half", "market": "半场主让角*", "side_tag": "home", "line": -0.5, "hk_odds": 0.90, "score": 2.10},
        ]
    )
    assert is_derived_corner_mask(df).tolist() == [True, False, True]

    pol_early = SelectorPolicy(regular_threshold=1.85, drop_derived_corner=True)
    picks_early = select_official_picks(df, score_col="score", policy=pol_early)
    assert len(picks_early) == 1
    assert picks_early["market"].iloc[0] == "全场大小牌"

    pol_no_drop = SelectorPolicy(regular_threshold=1.85, drop_derived_corner=False)
    picks_no_drop = select_official_picks(df, score_col="score", policy=pol_no_drop)
    assert len(picks_no_drop) == 2
    assert set(picks_no_drop["market"].tolist()) == {"全场客队角球*", "半场主让角*"}


def test_t04_missing_unit_hk_origin_never_fabricate_results() -> None:
    """T04：缺失 unit/hk_odds/price_origin 严禁静默填 0/0.85/observed 造假。"""
    bad_unit = pd.DataFrame([{"match_id": np.int64(1), "kickoff_utc": "2024-09-01T15:00:00Z", "sales_day": "2024-09-01", "unit": np.nan, "hk_odds": 0.90, "price_origin": "observed"}])
    with pytest.raises(ValueError, match="unit"):
        summarize_picks_dual_ledger(bad_unit, strict=True)
    soft_unit = summarize_picks_dual_ledger(bad_unit, strict=False)
    assert soft_unit["bets"] == 0 and soft_unit["unsettled_bets"] == 1

    bad_hk = pd.DataFrame([{"match_id": np.int64(1), "kickoff_utc": "2024-09-01T15:00:00Z", "sales_day": "2024-09-01", "unit": 1.0, "hk_odds": np.nan, "price_origin": "observed"}])
    with pytest.raises(ValueError, match="hk_odds"):
        summarize_picks_dual_ledger(bad_hk, strict=True)
    soft_hk = summarize_picks_dual_ledger(bad_hk, strict=False)
    assert soft_hk["hk_pnl"] is None and soft_hk["missing_hk_bets"] == 1

    missing_origin = pd.DataFrame([{"match_id": np.int64(1), "kickoff_utc": "2024-09-01T15:00:00Z", "sales_day": "2024-09-01", "unit": 1.0, "hk_odds": 0.90}])
    res_unk = summarize_picks_dual_ledger(missing_origin, strict=True)
    assert res_unk["observed_bets"] == 0 and res_unk["derived_bets"] == 0 and res_unk["unknown_origin_bets"] == 1


def test_t06_chronological_streak_matches_eval_benchmark_contract() -> None:
    """T06：连黑必须按时间序计算且走盘打断连黑，不受输入行分数排序干扰。"""
    # 故意打乱输入顺序；按 kickoff_utc 排序应为 L, L, P, L, L, L -> 权威连黑=3，忽略走盘连黑=5
    df = pd.DataFrame(
        [
            {"match_id": np.int64(5), "kickoff_utc": "2024-09-05T15:00:00Z", "sales_day": "2024-09-05", "unit": -1.0, "hk_odds": 0.90, "price_origin": "observed"},
            {"match_id": np.int64(3), "kickoff_utc": "2024-09-03T15:00:00Z", "sales_day": "2024-09-03", "unit": 0.0, "hk_odds": 0.90, "price_origin": "observed"},
            {"match_id": np.int64(1), "kickoff_utc": "2024-09-01T15:00:00Z", "sales_day": "2024-09-01", "unit": -1.0, "hk_odds": 0.90, "price_origin": "observed"},
            {"match_id": np.int64(6), "kickoff_utc": "2024-09-06T15:00:00Z", "sales_day": "2024-09-06", "unit": -1.0, "hk_odds": 0.90, "price_origin": "observed"},
            {"match_id": np.int64(2), "kickoff_utc": "2024-09-02T15:00:00Z", "sales_day": "2024-09-02", "unit": -1.0, "hk_odds": 0.90, "price_origin": "observed"},
            {"match_id": np.int64(4), "kickoff_utc": "2024-09-04T15:00:00Z", "sales_day": "2024-09-04", "unit": -1.0, "hk_odds": 0.90, "price_origin": "observed"},
        ]
    )
    m = summarize_picks_dual_ledger(df, strict=True)
    assert m["max_loss_streak"] == 3
    assert m["max_loss_streak_ignore_push"] == 5


def test_t07_lane_policy_resolution_and_fail_closed(tmp_path: Path) -> None:
    """T07：big5_early 解析早盘 1.85+停推算角，WW/JC/ZC 不得被 Live 配置静默接管。"""
    p0_e, grid_e, _ = resolve_lane_policy_spec("big5_early", {"early_drop_derived_corner": True})
    assert p0_e.regular_threshold == 1.85 and p0_e.drop_derived_corner is True and p0_e.away_corner_floor is None
    assert all(c.drop_derived_corner and c.away_corner_floor is None for c in grid_e)

    for unsupported in ("ww_win_dd", "jc_big5_2x1", "zc_leadgen", "unknown_lane"):
        with pytest.raises(ValueError, match="尚未实现权威策略适配网格"):
            resolve_lane_policy_spec(unsupported)

    oof_path = tmp_path / "dummy.parquet"
    _make_panel(20).to_parquet(oof_path, index=False)
    rc = exp.main(["adapt", "--exp-id", "TEST-WW", "--lane", "ww_win_dd", "--oof", str(oof_path), "--out-dir", str(tmp_path)])
    assert rc == 1


def test_t08_tampering_ref_2627_labels_never_changes_dev_decision_hash() -> None:
    """T08：篡改 26/27 标签与分数，不得改变默认隔离模式下的任何 Dev 决策指纹。"""
    panel = _make_panel(90)
    p0 = PolicyCandidate("early_r1.85_dc0", 1.85, None, 1, True, 0, True)
    grid = default_early_verify_grid(p0_regular=1.85, drop_derived_corner=True)

    res_clean = run_nested_policy_adapt(panel, score_a_col="score_a", score_b_col="score_b", grid=grid, p0=p0, lane="big5_early")
    assert res_clean["ref_2627"] is None

    tampered = panel.copy()
    mask_ref = tampered["season"].eq("2026-27")
    tampered.loc[mask_ref, "unit"] = -tampered.loc[mask_ref, "unit"]
    tampered.loc[mask_ref, "score_b"] = 99.0
    res_tampered = run_nested_policy_adapt(tampered, score_a_col="score_a", score_b_col="score_b", grid=grid, p0=p0, lane="big5_early")
    assert res_tampered["ref_2627"] is None
    assert res_tampered["dev_decision_hash"] == res_clean["dev_decision_hash"]


def test_t09_placebo_preserves_full_match_vector_and_family_selection() -> None:
    """T09：整场向量块置换保持多市场对偶结构并支持候选族全族检验。"""
    panel = _make_panel(70)
    panel["score_b2"] = panel["score_a"] + 0.05 * (panel["score_b"] - panel["score_a"])
    p0 = PolicyCandidate("live_r1.82_ac1.55", 1.82, 1.55, 1, True, 0, False)
    grid = default_live_verify_grid()[:3]
    pl = run_block_placebo_test(
        panel,
        score_a_col="score_a",
        score_b_col="score_b",
        candidate_cols=["score_b", "score_b2"],
        grid=grid,
        p0=p0,
        n_perm=10,
        seed=42,
    )
    assert pl["preserve_full_match_vector"] is True
    assert pl["family_size"] == 2
    assert 0.0 < pl["p_value"] <= 1.0


def test_t10_evaluate_verdict_fail_closed_on_missing_risk_fields() -> None:
    """T10：收据缺少任意必填风控字段（如 pure_unit_dd / max_losing_streak / roi_pct）必须判 REJECT_EVIDENCE_INVALID。"""
    manifest = {
        "experiment_id": "EXP-T10",
        "base_commit": "e722333",
        "lane": "big5_live",
        "open_season_used": False,
    }
    win_recs = [
        {"window_id": "2024-01", "ref_origin": "big5_only_cal_tail", "valid_n": 250, "row_keys_hash": "a" * 64, "scale_mode": "self_calibrated"}
    ]
    incomplete_receipts = {
        "window_records": win_recs,
        "expected_window_ids": ["2024-01"],
        "evidence": {"l3": "l3_ok"},
        "comparisons": {
            "bare": {"passed": True, "delta_logloss": -0.0005, "delta_unbeaten_pp": 0.4},
            # 故意漏掉 pure_unit_dd / max_losing_streak / roi_pct
            "incumbent": {"unbeaten_rate": 64.54, "pure_unit": 287.5},
            "fair_adapt": {"unbeaten_rate": 65.10, "pure_unit": 295.0},
        },
    }
    v = exp.evaluate_verdict(manifest, incomplete_receipts)
    assert v["result"] == "REJECT_EVIDENCE_INVALID"
    assert any("pure_unit_dd" in b for b in v["blockers"])
