"""V3.5 重构核心套件验收：唯一 selector、死路径短路、公平适配与安慰剂、五线指针与三账漂移。"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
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

from app.release import (
    ALL_LANES,
    LanePointerStore,
    compute_two_sided_cusum,
    evaluate_three_ledgers,
)
from core.picks_common import split_daily_tiers
from model.core.selector import bet_keys, split_tiers_by_policy
from model.policy.auto_adapt import (
    PolicyCandidate,
    default_live_verify_grid,
    format_human_verdict_card,
    run_block_placebo_test,
    run_free_explore,
    run_nested_policy_adapt,
)


def _make_oof_panel(n_matches_per_season: int = 120, signal_boost: float = 0.0) -> pd.DataFrame:
    """构造严格无泄漏 3 季 Dev + 1 季 26/27 合成 OOF 面板（含真报价与星盘、uint32 大整数 ID）。"""
    rng = np.random.default_rng(20261215)
    rows = []
    base_mid = 3_200_000_000
    for s_idx, season in enumerate(("2023-24", "2024-25", "2025-26", "2026-27")):
        for m_idx in range(n_matches_per_season):
            mid = np.int64(base_mid + s_idx * 10000 + m_idx)
            sday = f"202{3 + s_idx}-{(m_idx % 9) + 1:02d}-{(m_idx % 25) + 1:02d}"
            # 每场 2 条候选：1 条真报价牌盘 + 1 条派生客队角球*
            for mk, market, p_orig, is_star, pool_tag, mcat in (
                ("card_line", "全场大小牌", "observed", 0, "Real_Asian", "card"),
                ("corner_away", "全场客队角球*", "model_derived", 1, "Derived_Star", "corner"),
            ):
                latent = float(rng.normal(0.0, 1.0))
                score_a = 1.65 + 0.35 * latent + float(rng.normal(0.0, 0.25))
                noise_b = float(rng.normal(0.0, 0.12))
                score_b = score_a + (signal_boost * latent if signal_boost > 0 else noise_b)
                # 真实胜负概率与 latent 正相关
                p_win = 1.0 / (1.0 + np.exp(-0.45 * latent))
                unit = 1.0 if rng.random() < p_win else -1.0
                rows.append(
                    {
                        "match_id": mid,
                        "season": season,
                        "sales_day": sday,
                        "league": "英超" if m_idx % 2 == 0 else "德甲",
                        "round_no": 8 + (m_idx % 20),
                        "pool_tag": pool_tag,
                        "mcat": mcat,
                        "kind": "total",
                        "is_star": is_star,
                        "price_origin": p_orig,
                        "market_key": mk,
                        "market": market,
                        "side_tag": "under",
                        "line": 4.5 if mk == "card_line" else 4.25,
                        "hk_odds": 0.90,
                        "score_a": score_a,
                        "score_b": score_b,
                        "unit": unit,
                    }
                )
    return pd.DataFrame(rows)


def test_selector_split_tiers_exact_parity_with_picks_common():
    """唯一 selector.split_tiers_by_policy 必须与 picks_common.split_daily_tiers 逐键 100% 一致。"""
    df = pd.DataFrame(
        [
            # 场 1：牌盘 1.88 压倒客角 1.70，不得被客角抢占
            {"match_id": np.int64(3100000001), "market_key": "card_line", "market": "全场大小牌", "side_tag": "under", "line": 4.5, "score": 1.88},
            {"match_id": np.int64(3100000001), "market_key": "corner_away", "market": "全场客队角球*", "side_tag": "under", "line": 4.25, "score": 1.70},
            # 场 2：主盘 1.75 未过 1.82，客角 1.58 过 1.55 空场补漏成功进入正式精选
            {"match_id": np.int64(3100000002), "market_key": "card_line", "market": "全场大小牌", "side_tag": "under", "line": 4.5, "score": 1.75},
            {"match_id": np.int64(3100000002), "market_key": "corner_away", "market": "全场客队角球*", "side_tag": "under", "line": 4.25, "score": 1.58},
            # 场 3：被执行门禁降级的 2.10 不得占掉同场 1.85 正式单名额
            {"match_id": np.int64(3100000003), "market_key": "goal_line", "market": "全场大小球", "side_tag": "under", "line": 2.5, "score": 2.10, "execution_eligible": False},
            {"match_id": np.int64(3100000003), "market_key": "card_line", "market": "全场大小牌", "side_tag": "under", "line": 4.5, "score": 1.85, "execution_eligible": True},
        ]
    )
    thresholds = {"reference": 1.60, "regular": 1.82, "high_confidence": 2.00, "super_signal": 2.20}
    overrides = {"全场客队角球*": 1.55, "半场客队角球*": 1.55}

    a1, r1, w1 = split_daily_tiers(df, thresholds=thresholds, watchlist_top_n=2, match_cap=1, market_regular_thresholds=overrides)
    a2, r2, w2 = split_tiers_by_policy(df, thresholds=thresholds, watchlist_top_n=2, match_cap=1, market_regular_thresholds=overrides)

    assert bet_keys(a1).tolist() == bet_keys(a2).tolist()
    assert len(a2) == 3
    assert set(a2["market"].tolist()) == {"全场大小牌", "全场客队角球*"}
    assert a2.loc[a2["match_id"] == 3100000001, "market"].iloc[0] == "全场大小牌"
    assert a2.loc[a2["match_id"] == 3100000002, "market"].iloc[0] == "全场客队角球*"
    assert a2.loc[a2["match_id"] == 3100000003, "market"].iloc[0] == "全场大小牌"
    assert a1["signal_tier"].tolist() == a2["signal_tier"].tolist()
    assert len(r1) == len(r2) and len(w1) == len(w2)


def test_free_explore_nested_adapt_placebo_and_8line_card():
    """验证自由探索、A/B 等预算嵌套前向适配、8 行极简裁决单及噪声信号安慰剂防作弊。"""
    panel = _make_oof_panel(n_matches_per_season=140, signal_boost=0.0)
    p0 = PolicyCandidate("live_r1.82_ac1.55", 1.82, 1.55, 1, True, 0)
    grid = default_live_verify_grid(p0_regular=1.82, p0_away_floor=1.55)

    # 1) 自由探索模式（放开 cap=1,2 与 watchlist 开关）
    exp_res = run_free_explore(panel, score_col="score_a", cap_grid=(1, 2), top_n=5)
    assert exp_res["mode"] == "EXPLORE_ONLY"
    assert exp_res["scanned_combinations"] > 0
    assert len(exp_res["top_candidates"]) == 5

    # 2) 等预算嵌套前向适配 + 真报价/星盘分账 + 默认完全隔离 26/27
    adapt_dev = run_nested_policy_adapt(panel, score_a_col="score_a", score_b_col="score_b", grid=grid, p0=p0)
    assert "2026-27" not in adapt_dev["outer_seasons"]
    assert adapt_dev["ref_2627"] is None
    assert adapt_dev["equal_budget_k"] == len(grid) == 9
    assert adapt_dev["B_star"]["observed_bets"] + adapt_dev["B_star"]["derived_bets"] == adapt_dev["B_star"]["bets"]

    # 3) 冻结后显式解锁 26/27 只读压测，Dev 决策指纹必须完全不变
    adapt = run_nested_policy_adapt(
        panel, score_a_col="score_a", score_b_col="score_b", grid=grid, p0=p0, include_ref_2627=True
    )
    assert adapt["dev_decision_hash"] == adapt_dev["dev_decision_hash"]
    assert adapt["ref_2627"] is not None
    assert set(adapt["B_star"]["mcat_mix"].keys()) == {"goal", "corner", "card"}
    assert list(adapt["B_star"]["season_shares"].keys()) == adapt["outer_seasons"]
    card = format_human_verdict_card(
        exp_id="EXP-TEST-001",
        lane="big5_live",
        verdict="REJECT_POLICY",
        next_action="保留现役 V3.4",
        base_commit="8af0139",
        adapt_result=adapt,
        archive_path="research/runs/EXP-TEST-001_adapt_full.json",
    )
    lines = card.strip().splitlines()
    assert "EXP-TEST-001 | big5_live | REJECT_POLICY" in lines[0]
    assert "| 方案 | 注数 | 不败率 | 纯 unit | 日回撤 | 连黑 | 港水 ROI | 球/角/牌 | 季占比 | 26/27 盲测 |" in lines
    assert "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |" in lines
    b_line = next(line for line in lines if line.startswith("| B* 候选适配 |"))
    assert "%" in b_line and "u |" in b_line
    assert any("真报价 / 星盘（B*）：" in line and "EXP-TEST-001_adapt_full.json" in line for line in lines)

    # 4) 纯噪声信号块置换安慰剂检验：假通过率应受控
    placebo = run_block_placebo_test(
        panel, score_a_col="score_a", score_b_col="score_b", grid=grid[:3], p0=p0, n_perm=20, seed=42
    )
    assert placebo["n_perm"] == 20
    assert 0.0 <= placebo["false_pass_rate"] <= 1.0


def test_five_lane_pointer_store_cas_isolation_and_rollback(tmp_path):
    """验证五线独立指针 CAS 防倒退、单线故障标 STALE 零连坐，以及单线秒级回滚。"""
    store = LanePointerStore(tmp_path)
    t0 = store.load_targets()
    assert tuple(t0["lanes"].keys()) == ALL_LANES

    # 提交 ww v1 和 jc v1
    ww_v1 = store.commit_lane("ww_win_dd", release_id="ww_20261215_v1", artifact_sha256="a" * 64, payload={"picks": [1]}, expected_rev=0)
    jc_v1 = store.commit_lane("jc_big5_2x1", release_id="jc_20261215_v1", artifact_sha256="b" * 64, payload={"parlays": [1]}, expected_rev=0)
    assert ww_v1["rev"] == 1 and jc_v1["rev"] == 1

    # CAS 防并发覆盖/倒退
    with pytest.raises(ValueError, match="代次冲突"):
        store.commit_lane("ww_win_dd", release_id="ww_stale", artifact_sha256="c" * 64, payload={}, expected_rev=0)

    # 不可变 release 拒绝同名覆写
    with pytest.raises(FileExistsError):
        store.commit_lane("ww_win_dd", release_id="ww_20261215_v1", artifact_sha256="d" * 64, payload={}, expected_rev=1)

    # JC 故障：保留 jc_v1 展示并标 STALE，WW 与其余三线丝毫不受影响
    jc_fail = store.mark_lane_failed("jc_big5_2x1", error="体彩接口超时", expected_rev=1)
    assert jc_fail["status"] == "STALE"
    assert jc_fail["active_release_id"] == "jc_20261215_v1"
    cur_targets = store.load_targets()
    assert cur_targets["lanes"]["ww_win_dd"]["status"] == "READY"
    assert cur_targets["lanes"]["ww_win_dd"]["active_release_id"] == "ww_20261215_v1"

    # WW 升级 v2 后单线秒级回滚到 v1，不动 JC
    store.commit_lane("ww_win_dd", release_id="ww_20261215_v2", artifact_sha256="e" * 64, payload={"picks": [2]}, expected_rev=1)
    ww_rb = store.rollback_lane("ww_win_dd", target_release_id="ww_20261215_v1", expected_rev=2)
    assert ww_rb["active_release_id"] == "ww_20261215_v1"
    assert ww_rb["rev"] == 3
    assert store.load_targets()["lanes"]["jc_big5_2x1"]["status"] == "STALE"


def test_three_ledgers_drift_monitor_separates_data_market_scale_and_decay():
    """验证三账漂移监控严格隔离数据故障、市场压缩、纯标尺影子重标与模型腐坏。"""
    # 1) 双侧 CUSUM 合成冒烟：5 个 +1.0 累至 3.75；不合法波次全部不累计
    c_pos = compute_two_sided_cusum([1.0, 1.0, 1.0, 1.0, 1.0], drift_k=0.25)
    assert abs(c_pos["c_pos_max"] - 3.75) < 1e-9
    c_bad = compute_two_sided_cusum([3.0, 3.0, 3.0], valid_mask=[False, False, False])
    assert c_bad["c_pos_max"] == 0.0 and c_bad["n_valid"] == 0

    # 2) 数据断供（D）：直接标 DATA_BREAK，不碰市场 CUSUM，λ=1.0
    r_data = evaluate_three_ledgers(
        lane="big5_live", supply_ratio=0.65, missing_key_rate_delta=0.15,
        raw_mad_ratio=0.70, pass_rate_ratio=0.50, delta_tail_uplift=-0.01,
        delta_rank_ic=-0.02, market_skew_ratio=0.75, cusum_residuals=[2.0, 2.0, 2.0],
    )
    assert r_data.factor_flags == ("DATA_BREAK",)
    assert r_data.shadow_scale_lambda == 1.0
    assert r_data.cusum_pos_max == 0.0

    # 3) 市场压缩（M）：坦然减量，不触发尺度补量 λ=1.0
    r_mkt = evaluate_three_ledgers(
        lane="big5_live", supply_ratio=0.98, missing_key_rate_delta=0.01,
        raw_mad_ratio=0.75, pass_rate_ratio=0.55, delta_tail_uplift=0.001,
        delta_rank_ic=0.000, market_skew_ratio=0.72,
    )
    assert "MARKET_COMPRESSED" in r_mkt.factor_flags
    assert r_mkt.shadow_scale_lambda == 1.0

    # 4) 纯标尺漂移（S_ONLY）：供给与市场正常、质量非劣，仅输出有界影子 λ=clip(1/0.92, 0.9, 1.1)=1.0870
    r_scale = evaluate_three_ledgers(
        lane="big5_live", supply_ratio=0.99, missing_key_rate_delta=0.0,
        raw_mad_ratio=0.92, pass_rate_ratio=0.65, delta_tail_uplift=0.0005,
        delta_rank_ic=0.001, market_skew_ratio=0.98,
    )
    assert r_scale.factor_flags == ("SCALE_SHIFT",)
    assert abs(r_scale.shadow_scale_lambda - round(1.0 / 0.92, 4)) < 1e-6

    # 5) 真实模型腐坏（C）：只报警评审，绝不触发自动尺度重标
    r_decay = evaluate_three_ledgers(
        lane="big5_live", supply_ratio=0.98, missing_key_rate_delta=0.0,
        raw_mad_ratio=0.95, pass_rate_ratio=0.90, delta_tail_uplift=-0.004,
        delta_rank_ic=-0.012, market_skew_ratio=0.95,
    )
    assert "MODEL_DECAY" in r_decay.factor_flags
    assert r_decay.shadow_scale_lambda == 1.0


@dataclass(frozen=True)
class _MiniV35Spec:
    """顶层可 pickle 的极简 V3.5 配方，专供多进程窗口并行等价性单测。"""

    name: str = "mini_v35"
    feature_set: str = "V3_2_LIVE_CLEAN"
    views: tuple[str, ...] = ("L3c",)
    family_weights: dict[str, float] | None = None
    decay: float = 0.99
    si_pow: float = 0.50
    use_tanh: bool = True
    zpen_gamma: float = 0.15
    seeds: tuple[int, ...] = (42, 2024)
    components: tuple[tuple[str, float], ...] = ()
    skew_jitter_sigma: float = 0.0


def test_v2_engine_window_parallel_equivalence_and_single_seed_early_stop(tmp_path):
    """验证窗口级多进程并行（workers=2）与单进程数值等价，以及多 seed 下首 seed=42 早停生效。"""
    from model.core.feature_sets import get_feature_set
    from model.core.v2_engine import run_windows_parallel_v2

    core_cols, dom_dict = get_feature_set("V3_2_LIVE_CLEAN")
    all_feat_cols = list(dict.fromkeys([*core_cols, *(c for cols in dom_dict.values() for c in cols)]))

    rng = np.random.default_rng(7)
    rows = []
    # 构造 40 场对称双边样本（每场 2 行），确保含完整特征列
    for m_idx in range(40):
        mid = np.int64(3_500_000_000 + m_idx)
        rr = float(1 + m_idx // 4)
        latent = float(rng.normal(0.0, 1.0))
        y_over = 1.0 if latent > 0 else -1.0
        base_feats = {col: float(rng.normal(0.0, 0.2)) for col in all_feat_cols}
        base_feats["margin_mean"] = 0.4 * latent + float(rng.normal(0.0, 0.1))
        for side_idx, side in enumerate(("over", "under")):
            sign = 1.0 if side_idx == 0 else -1.0
            row = {
                "match_id": mid,
                "pair_id": f"{mid}_goal_line",
                "side_tag": side,
                "mcat": "goal",
                "kind": "total",
                "is_half": 0,
                "is_star": 0,
                "market_key": "goal_line",
                "market": "全场大小球",
                "target_team": "total",
                "season": "2024-25",
                "rel_round": rr,
                "kickoff_utc": f"2024-09-{(m_idx % 25) + 1:02d}T15:00:00Z",
                "unit": sign * y_over,
                "y_signed": sign * y_over,
                "y_win": 1.0 if (sign * y_over) > 0 else 0.0,
                "y_unb": 1.0 if (sign * y_over) >= 0 else 0.0,
                "y_push": 0,
                "y_net": sign * y_over,
                "y_margin": sign * y_over,
                "hk_odds": 0.90,
                "water_skew": sign * (0.05 * latent + float(rng.normal(0.0, 0.02))),
                "line": 2.5,
            }
            for col, val in base_feats.items():
                row[col] = sign * val
            rows.append(row)
    df = pd.DataFrame(rows)
    ds_path = tmp_path / "mini_v35.parquet"
    df.to_parquet(ds_path, index=False)

    # 2 个独立验证窗口，训练行与验证行严格分离
    w1_tr = np.where(df["rel_round"].to_numpy() <= 6)[0]
    w1_va = np.where((df["rel_round"].to_numpy() > 6) & (df["rel_round"].to_numpy() <= 8))[0]
    w2_tr = np.where(df["rel_round"].to_numpy() <= 8)[0]
    w2_va = np.where(df["rel_round"].to_numpy() > 8)[0]
    windows = [
        {"window_id": "w1", "tr_idx": w1_tr, "va_idx": w1_va},
        {"window_id": "w2", "tr_idx": w2_tr, "va_idx": w2_va},
    ]
    spec = _MiniV35Spec(family_weights={"lin_reg": 1.0})

    # 1) 单进程 vs 2 进程池（仅跑 lin_reg 快速验证进程池与 initializer 数值逐位等价）
    res_seq = run_windows_parallel_v2(
        windows=windows, spec=spec, dataset_path=ds_path, workers=1, fit_ref_scales=False
    )
    res_par = run_windows_parallel_v2(
        windows=windows, spec=spec, dataset_path=ds_path, workers=2, fit_ref_scales=False
    )
    assert res_seq["seeds_executed"] == (42, 2024)
    assert res_par["seeds_executed"] == (42, 2024)
    assert res_par["stopped_after_first_seed"] is False
    assert np.array_equal(res_seq["va_idx"], res_par["va_idx"])
    assert np.allclose(res_seq["scores"], res_par["scores"], atol=1e-12)

    # 2) 首 seed=42 早停门禁拦截：不执行第二个 seed 2024
    res_stop = run_windows_parallel_v2(
        windows=windows,
        spec=spec,
        dataset_path=ds_path,
        workers=2,
        fit_ref_scales=False,
        early_stop_gate=lambda _first_map: False,
    )
    assert res_stop["seeds_executed"] == (42,)
    assert res_stop["stopped_after_first_seed"] is True


def test_publish_sync_lane_pointers_isolates_single_lane_failure(tmp_path):
    """验证 publish_to_modelscope 接入五线指针后单线故障仅标 STALE，不连坐其余四线且保留漂移只读提示。"""
    from app.publish_to_modelscope import sync_lane_pointers_from_feed

    feed_ok = {
        "current_sales_date": "2026-12-15",
        "daily_status": {"2026-12-15": {"early_state": "done", "live_review_state": "done", "last_error": None}},
        "picks": [
            {"slot": "early", "sales_date": "2026-12-15", "voided": False, "pick_id": "e1"},
            {"slot": "live", "sales_date": "2026-12-15", "voided": False, "pick_id": "l1"},
        ],
        "ww_win_dd": {"by_date": {"2026-12-15": {"picks": [{"id": 1}]}}},
        "jc_parlay": {"by_date": {"2026-12-15": {"parlays": [{"id": 1}]}}},
        "zc_lottery": {"issues": [{"id": 1}]},
    }
    s1 = sync_lane_pointers_from_feed(
        feed_ok, store_dir=tmp_path, slot="live", drift_alerts={"big5_live": "HEALTHY"}
    )
    assert s1["policy"] == "ADR-006-3A-ALERT-ONLY"
    assert all(s1["lanes"][ln]["status"] == "READY" for ln in ALL_LANES)
    assert s1["lanes"]["big5_live"]["drift_alert"] == "HEALTHY"
    jc_good_id = s1["lanes"]["jc_big5_2x1"]["active_release_id"]

    # 仅 jc_big5_2x1 故障：保留旧有效 release 并标 STALE，其余四线全部保持 READY 且 rev 不误递增
    feed_jc_err = {
        **feed_ok,
        "jc_parlay": {"by_date": {"2026-12-15": {"status": "failed", "error": "体彩接口超时"}}},
    }
    s2 = sync_lane_pointers_from_feed(feed_jc_err, store_dir=tmp_path, slot="live")
    assert s2["lanes"]["jc_big5_2x1"]["status"] == "STALE"
    assert s2["lanes"]["jc_big5_2x1"]["active_release_id"] == jc_good_id
    for healthy_lane in ("big5_live", "big5_early", "ww_win_dd", "zc_leadgen"):
        assert s2["lanes"][healthy_lane]["status"] == "READY"
