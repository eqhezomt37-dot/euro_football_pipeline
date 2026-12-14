"""V3.4 双轨配方、分轨门槛、早盘停推算角与纯早临双确认 VIP 不变量单测。"""
from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from model.configs import get_spec, verify_alias_roundtrip
from model.pipelines import predict_daily
from model.registry import ensure_model_capability
from model.registry.deployment import get_active_thresholds, get_vip_policy, select_track_deployment


def test_v34_specs_registered_and_exact_weights() -> None:
    """校验 V3.4 早盘 A 档与临盘主轨配方注册、别名往返与精确权重。"""
    assert verify_alias_roundtrip() is True
    ensure_model_capability("big5.closing_proxy_early.multi.v34_clean-v3.4.0")
    ensure_model_capability("big5.closing_proxy_live.multi.v34_clean-v3.4.0")

    early = get_spec("v34_early_clean")
    live = get_spec("v34_live_clean")
    assert early.canonical_id == "big5.closing_proxy_early.multi.v34_clean-v3.4.0"
    assert live.canonical_id == "big5.closing_proxy_live.multi.v34_clean-v3.4.0"
    assert early.zpen_gamma == pytest.approx(0.30)
    assert live.zpen_gamma == pytest.approx(0.15)
    assert live.skew_jitter_sigma == pytest.approx(0.008)
    assert early.zero_nongoal_luck and early.use_canonical_centerer
    assert live.zero_nongoal_luck and live.use_canonical_centerer
    # 早盘树族占 75%（lgb_reg/xgb_reg/lgb_cls 各 25%），线性/核族占 25%
    tree_sum = early.family_weights["lgb_reg"] + early.family_weights["xgb_reg"] + early.family_weights["lgb_cls"]
    non_tree_sum = early.family_weights["lin_reg"] + early.family_weights["cls_bt"] + early.family_weights["krr_nys"]
    assert tree_sum == pytest.approx(0.75)
    assert non_tree_sum == pytest.approx(0.25)
    assert sum(live.family_weights.values()) == pytest.approx(1.0)


def test_track_thresholds_override_early_and_live_without_mutating_source() -> None:
    """分轨门槛正确覆盖早盘 1.85 / 临场 1.82，且不污染原始 active 字典。"""
    active = {
        "default_track": "early",
        "prod": "big5.closing_proxy_early.multi.v34_clean-v3.4.0",
        "prod_live": "big5.closing_proxy_live.multi.v34_clean-v3.4.0",
        "packages": {
            "prod": {"canonical_id": "big5.closing_proxy_early.multi.v34_clean-v3.4.0"},
            "prod_live": {"canonical_id": "big5.closing_proxy_live.multi.v34_clean-v3.4.0"},
        },
        "thresholds": {"reference": 1.6, "regular": 1.82, "high_confidence": 2.0, "super_signal": 2.2},
        "track_thresholds": {
            "early": {"regular": 1.85},
            "live": {"regular": 1.82},
        },
        "vip_policy": "early_live_consensus",
    }
    assert get_active_thresholds(active, track="early")["regular"] == pytest.approx(1.85)
    assert get_active_thresholds(active, track="live")["regular"] == pytest.approx(1.82)
    assert get_vip_policy(active) == "early_live_consensus"

    sel_e, trk_e, _ = select_track_deployment(active, track="early")
    sel_l, trk_l, _ = select_track_deployment(active, track="live")
    assert trk_e == "early" and sel_e["thresholds"]["regular"] == pytest.approx(1.85)
    assert trk_l == "live" and sel_l["thresholds"]["regular"] == pytest.approx(1.82)
    assert active["thresholds"]["regular"] == pytest.approx(1.82)


def test_early_drop_derived_corner_only_affects_early_track() -> None:
    """早盘开启 early_drop_derived_corner 时仅剔除推算角球，真盘角球/推算牌盘及临场均不受影响。"""
    active = {"pool": "all_20", "early_drop_derived_corner": True}
    eligible = pd.DataFrame([
        {"match_id": "m1", "market": "全场客队角球*", "market_key": "away_corner_ft", "mcat": "corner",
         "price_origin": "model_derived", "is_star": 1, "score": 1.95},
        {"match_id": "m2", "market": "全场角球", "market_key": "corner_line", "mcat": "corner",
         "price_origin": "observed", "is_star": 0, "score": 1.90},
        {"match_id": "m3", "market": "全场客队牌数*", "market_key": "away_card_ft", "mcat": "card",
         "price_origin": "model_derived", "is_star": 1, "score": 1.92},
    ])
    empty_obs = eligible.iloc[0:0]
    early_formal = predict_daily._formal_daily_candidates(
        eligible.copy(), empty_obs, active, set(), track_name="early",
    )
    live_formal = predict_daily._formal_daily_candidates(
        eligible.copy(), empty_obs, active, set(), track_name="live",
    )
    assert early_formal["match_id"].tolist() == ["m2", "m3"]
    assert live_formal["match_id"].tolist() == ["m1", "m2", "m3"]


def test_consensus_vip_large_int64_ids_and_fail_safe_fallback(tmp_path: Path) -> None:
    """纯早临双确认 VIP：校验大整数 ID（>2^31）、门槛 1.90、同场同盘同向、推算角排除及缺早盘安全降级。"""
    big_id_hit = 3945872640  # > 2^31，专测 Windows int32 溢出防回归
    big_id_low = 3945872641
    big_id_opp = 3945872642
    big_id_dc = 3945872643

    early_csv = tmp_path / "early_2026-12-14.csv"
    pd.DataFrame([
        # 命中：同场同盘同向且早盘分 >= 1.90
        {"match_id": str(big_id_hit), "market": "全场牌数", "market_key": "card_line",
         "side_tag": "under", "option": "小", "score": 1.95, "stake_units": 1.0,
         "decision_type": "official_pick", "price_origin": "observed"},
        # 低于早盘 1.90 门槛
        {"match_id": str(big_id_low), "market": "全场牌数", "market_key": "card_line",
         "side_tag": "under", "option": "小", "score": 1.88, "stake_units": 1.0,
         "decision_type": "official_pick", "price_origin": "observed"},
        # 方向相反（早盘大，临场小）
        {"match_id": str(big_id_opp), "market": "全场角球", "market_key": "corner_line",
         "side_tag": "over", "option": "大", "score": 2.05, "stake_units": 1.0,
         "decision_type": "official_pick", "price_origin": "observed"},
        # 推算角球即使出现在旧早盘 CSV 也应被过滤
        {"match_id": str(big_id_dc), "market": "全场客队角球*", "market_key": "away_corner_ft",
         "side_tag": "under", "option": "小", "score": 2.10, "stake_units": 1.0,
         "decision_type": "official_pick", "price_origin": "model_derived"},
    ]).to_csv(early_csv, index=False, encoding="utf-8-sig")

    live_frame = pd.DataFrame([
        {"match_id": np.int64(big_id_hit), "market": "全场牌数", "market_key": "card_line",
         "side_tag": "under", "option": "小", "score": 1.86, "stake_units": 1.0},
        {"match_id": np.int64(big_id_low), "market": "全场牌数", "market_key": "card_line",
         "side_tag": "under", "option": "小", "score": 1.91, "stake_units": 1.0},
        {"match_id": np.int64(big_id_opp), "market": "全场角球", "market_key": "corner_line",
         "side_tag": "under", "option": "小", "score": 1.93, "stake_units": 1.0},
        {"match_id": np.int64(big_id_dc), "market": "全场客队角球*", "market_key": "away_corner_ft",
         "side_tag": "under", "option": "小", "score": 1.98, "stake_units": 1.0},
    ])
    active = {
        "vip_policy": "early_live_consensus",
        "vip_consensus_early_min": 1.90,
        "vip_stake_units": 1.5,
        "early_drop_derived_corner": True,
    }
    predict_daily._apply_board_fields(
        (live_frame,),
        db_path=tmp_path / "unused.sqlite3",
        active=active,
        track_name="live",
        as_of=datetime(2026, 12, 14, 18, 0, tzinfo=timezone.utc),
        target_day=date(2026, 12, 14),
        early_picks_path=early_csv,
    )
    assert live_frame["is_vip"].tolist() == [True, False, False, False]
    assert live_frame["stake_units"].tolist() == pytest.approx([1.5, 1.0, 1.0, 1.0])
    assert live_frame["board_score"].isna().all()

    # 缺失早盘快照时安全降级为全 1.0u，绝不崩溃或误加注
    fallback = live_frame.copy()
    predict_daily._apply_board_fields(
        (fallback,),
        db_path=tmp_path / "unused.sqlite3",
        active=active,
        track_name="live",
        as_of=datetime(2026, 12, 14, 18, 0, tzinfo=timezone.utc),
        target_day=date(2026, 12, 14),
        early_picks_path=tmp_path / "missing_early.csv",
    )
    assert fallback["is_vip"].tolist() == [False, False, False, False]
    assert fallback["stake_units"].tolist() == pytest.approx([1.0, 1.0, 1.0, 1.0])


def test_consensus_vip_resolves_parent_snapshot_from_refresh_tempdir(tmp_path: Path) -> None:
    """模拟生产 local_auto_refresh 临时子目录 refresh_xxx/live_DAY.csv，向上命中 snapshots/early_DAY.csv 且兼容 5Dollar- 前缀。"""
    snapshots = tmp_path / "snapshots"
    temp_dir = snapshots / "refresh_ab12cd"
    temp_dir.mkdir(parents=True)
    day = date(2026, 12, 14)

    early_csv = snapshots / f"early_{day.isoformat()}.csv"
    pd.DataFrame([
        {"match_id": "5Dollar-1165840335", "market": "全场大小牌", "market_key": "card_line",
         "side_tag": "under", "option": "全场大小牌小 3", "score": 2.561, "stake_units": 1.0,
         "decision_type": "official_pick", "price_origin": "observed"},
    ]).to_csv(early_csv, index=False, encoding="utf-8-sig")

    live_frame = pd.DataFrame([
        {"match_id": "5Dollar-1165840335", "market": "全场大小牌", "market_key": "card_line",
         "side_tag": "under", "option": "全场大小牌小 3", "score": 2.228, "stake_units": 1.0},
        {"match_id": "1165840335", "market": "全场大小牌", "market_key": "card_line",
         "side_tag": "under", "option": "全场大小牌小 3", "score": 2.100, "stake_units": 1.0},
    ])
    active = {
        "vip_policy": "early_live_consensus",
        "vip_consensus_early_min": 1.90,
        "vip_stake_units": 1.5,
        "early_drop_derived_corner": True,
    }
    predict_daily._apply_board_fields(
        (live_frame,),
        db_path=tmp_path / "unused.sqlite3",
        active=active,
        track_name="live",
        as_of=datetime(2026, 12, 14, 19, 40, tzinfo=timezone.utc),
        target_day=day,
        csv_out=temp_dir / f"live_{day.isoformat()}.csv",
    )
    assert live_frame["is_vip"].tolist() == [True, True]
    assert live_frame["stake_units"].tolist() == pytest.approx([1.5, 1.5])

