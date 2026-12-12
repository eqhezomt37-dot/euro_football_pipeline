"""Astra 第二轮深度终审底层核心修复的离线回归测试。"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "code")):
    if p not in sys.path:
        sys.path.insert(0, p)

from core.picks_common import split_daily_tiers
from core.settlement import extract_side_values
from model.core.evaluation import evaluate_equity_and_risk, mc_permutation_test
from model.core.pools import apply_execution_policy
from model.core.raw_oof_store import RawOOFStore, combine_view_family_duals, compute_ref_scales_from_duals
from model.core.v2_engine import fit_v2_bundle
from model.features.match_spine import build_match_spine
from model.features.v2_loaders import _extract_11v11_metrics


def test_settlement_english_team_events_deduct_second_yellow():
    """英文 team='home'/'away' 事件流中两黄变红必须正确扣点，不再跳过。"""
    row = {
        "主队黄牌": 2, "主队红牌": 1, "客队黄牌": 1, "客队红牌": 0,
        "罚牌事件JSON": json.dumps([
            {"team": "home", "minute": 20, "type": "yellow_card", "player_id": "p1"},
            {"team": "home", "minute": 60, "type": "yellow_card", "player_id": "p1"},
            {"team": "home", "minute": 60, "type": "red_card", "player_id": "p1"},
        ]),
    }
    home_pts, away_pts = extract_side_values(row, "牌数", as_decimal=False)
    # 2 黄 + 1 两黄变红 = 3 点（而非跳过英文事件后的 4 点）
    assert home_pts == pytest.approx(3.0)
    assert away_pts == pytest.approx(1.0)


def test_split_daily_tiers_does_not_let_watchlist_crowd_out_official_pick():
    """同场高分被降级为观察单时，不得占掉每场名额导致次高分正式单漏单。"""
    df = pd.DataFrame([
        {"match_id": 1, "market_key": "corner_asian", "score": 2.5, "execution_eligible": False, "decision_type": "watchlist_only"},
        {"match_id": 1, "market_key": "card_line", "score": 2.0, "execution_eligible": True},
    ])
    core, refs, watch = split_daily_tiers(df, match_cap=1)
    assert len(core) == 1 and core.loc[0, "market_key"] == "card_line"
    assert len(refs) == 0
    assert len(watch) == 1 and watch.loc[0, "market_key"] == "corner_asian"


def test_v2_loaders_11v11_handles_yellow_red_and_incomplete_corner_events():
    """11v11 识别 yellow_red 截断，且无红牌残缺事件角球（1 vs 官方 10）回退官方统计。"""
    ev_yr = [
        {"team": "home", "minute": 30, "type": "yellow_card", "player_id": "p1"},
        {"team": "home", "minute": 45, "type": "yellow_red", "player_id": "p1"},
        {"team": "away", "minute": 80, "type": "goal"},
    ]
    res_yr = _extract_11v11_metrics(ev_yr, 0, 1, 0, 0, 3, 0)
    # 45 分钟被 yellow_red 截断，80 分钟客队进球不计入 11v11
    assert res_yr["a_g90"] == pytest.approx(0.0)
    assert res_yr["h_k90"] == pytest.approx(4.0)  # (1 黄 + 1 两黄变红) * 90/45

    # 无红牌官方 10 角，但事件流仅记 1 角 -> 判残缺并回退官方完整 10 角
    ev_partial = [{"team": "home", "minute": 10, "type": "corner"}]
    res_inc = _extract_11v11_metrics(ev_partial, 1, 1, 6, 4, 2, 2)
    assert res_inc["has_ev11"] == 0.0
    assert res_inc["h_c90"] == pytest.approx(6.0)
    assert res_inc["a_c90"] == pytest.approx(4.0)


def test_match_spine_preserves_explicit_availability_columns(tmp_path):
    """fixtures 若携带 actual_end_at/available_at/label_available_at，match_spine 必须透传。"""
    from model.features.match_spine import LEAGUE_BY_ID

    epl_id = next(lid for lid, name in LEAGUE_BY_ID.items() if name == "英超")
    db = tmp_path / "spine_avail.sqlite3"
    with sqlite3.connect(db) as conn:
        conn.execute("""
            CREATE TABLE fixtures (
                fixture_id INTEGER PRIMARY KEY, league_id INTEGER, kickoff_utc TEXT,
                season TEXT, status TEXT, home_id INTEGER, home_team TEXT,
                away_id INTEGER, away_team TEXT, home_goals INTEGER, away_goals INTEGER,
                home_corners INTEGER, away_corners INTEGER, home_yellows INTEGER,
                away_yellows INTEGER, home_reds INTEGER, away_reds INTEGER,
                actual_end_at TEXT, available_at TEXT, label_available_at TEXT
            )
        """)
        conn.execute(f"""
            INSERT INTO fixtures VALUES (
                999, {epl_id}, '2025-09-01T12:00:00Z', '25/26', 'finished',
                1, 'Arsenal', 2, 'Chelsea', 2, 1, 5, 4, 1, 2, 0, 0,
                '2025-09-01T16:00:00Z', '2025-09-01T16:10:00Z', '2025-09-01T16:15:00Z'
            )
        """)
    spine = build_match_spine(db_path=db, leagues=["英超"])
    assert len(spine) == 1
    assert spine.loc[0, "actual_end_at"] == "2025-09-01T16:00:00Z"
    assert spine.loc[0, "label_available_at"] == "2025-09-01T16:15:00Z"


def test_cold_start_frozen_ref_scales_and_frozen_mkt_zcal_and_window_consistency(tmp_path):
    """冷启动冻结标尺不回退 va_self；mkt_zcal 冻结模式禁批内缩放；跨窗指纹不一致必须报错。"""
    small_tr = pd.DataFrame([
        {"match_id": i, "pair_id": f"p{i}", "mcat": "goal", "kind": "total", "is_half": 0,
         "side_tag": "over" if j == 0 else "under", "market_key": "goal_line", "rel_round": 1.0,
         "f1": 0.1 * i * (1 if j == 0 else -1), "y_win": j, "y_unb": 1, "y_push": 0, "unit": 1.0 if j == 0 else -1.0}
        for i in range(1, 6) for j in (0, 1)
    ])
    bundle = fit_v2_bundle(small_tr, ["f1"], {}, views=("L3c",), family_weights={"lin_reg": 1.0}, fit_ref_scales=True)
    assert "ref_scales" in bundle and bundle["ref_scales"]["scale_basis"] == "cold_start_identity"

    # 冻结标尺模式下 mkt_zcal 只用冻结统计，不受同批新增极端样本影响
    tail = pd.DataFrame([
        {"match_id": i, "pair_id": f"t{i}", "mcat": "goal", "kind": "total", "is_half": 0, "market_key": "goal_line"}
        for i in range(4)
    ])
    ref = compute_ref_scales_from_duals(tail, {("L3c", "lin_reg"): np.array([1.0, -1.0, 2.0, -2.0])}, ("L3c",), {"lin_reg": 1.0})
    va1 = pd.DataFrame([{"match_id": 10, "pair_id": "v1", "mcat": "goal", "kind": "total", "is_half": 0, "market_key": "goal_line"}])
    va2 = pd.DataFrame([
        {"match_id": 10, "pair_id": "v1", "mcat": "goal", "kind": "total", "is_half": 0, "market_key": "goal_line"},
        {"match_id": 11, "pair_id": "v2", "mcat": "goal", "kind": "total", "is_half": 0, "market_key": "goal_line"},
    ])
    s1 = combine_view_family_duals(va1, {("L3c", "lin_reg"): np.array([1.0])}, ("L3c",), {"lin_reg": 1.0}, ref_scales=ref, zpen_gamma=0.0, mkt_zcal=True)
    s2 = combine_view_family_duals(va2, {("L3c", "lin_reg"): np.array([1.0, 99.0])}, ("L3c",), {"lin_reg": 1.0}, ref_scales=ref, zpen_gamma=0.0, mkt_zcal=True)
    assert s1[0] == pytest.approx(s2[0])

    # replay_model_oof 拒绝混拼不同 data_snapshot_sha 的月窗
    store = RawOOFStore(tmp_path)
    valid_df = pd.DataFrame([{
        "match_id": 1, "pair_id": "p1", "mcat": "goal", "kind": "total", "is_half": 0,
        "season": "2025-26", "rel_round": 8.0, "kickoff_utc": "2025-11-01T12:00:00Z", "market_key": "goal_line",
    }])
    tail_meta = tail.assign(season="2025-26", rel_round=7.0, kickoff_utc="2025-10-20T12:00:00Z")
    for wid, snap in (("2025-10", "snap_old"), ("2025-11", "snap_new")):
        store.save_window_raw(
            "m1", wid, valid_df, [{("L3c", "lin_reg"): np.array([0.5])}],
            tail_meta, [{("L3c", "lin_reg"): np.array([1.0, -1.0, 2.0, -2.0])}],
            {"views": ["L3c"], "components": [{"name": "c0", "weight": 1.0, "views": ["L3c"], "family_weights": {"lin_reg": 1.0}, "zpen_gamma": 0.0, "mkt_zcal": False}],
             "cal_rounds": [7.0], "zpen_gamma": 0.0, "mkt_zcal": False,
             "data_snapshot_sha": snap, "protocol_sha": "proto_v1",
             "train_cutoff_utc": "2025-10-31T00:00:00Z", "fit_count": 1},
        )
    with pytest.raises(ValueError, match="数据/协议指纹"):
        store.replay_model_oof("m1")


def test_real_alt_quote_fallback_validates_main_quote_time():
    """严格替代线模式缺 alt_hk 回退主盘时，必须按主盘 quote_time 核验，不得借用 alt_quote_time。"""
    df = pd.DataFrame([{
        "match_id": 1, "mcat": "goal", "kind": "total", "is_half": 0, "is_star": 0,
        "line": 2.5, "hk_odds": 0.85, "alt_hk": np.nan, "alt_line": np.nan,
        "quote_id": "q1", "alt_quote_id": "aq1", "quote_source": "bet365", "bookmaker": "Bet365",
        "quote_time": "2025-09-01T15:00:00Z",      # 晚于决策时点（未来主盘，非法！）
        "alt_quote_time": "2025-09-01T10:00:00Z",  # 合法替代线时间
    }])
    out = apply_execution_policy(df, min_hk=0.76, mode="real_alt_quote", require_quote_meta=True, decision_time="2025-09-01T11:00:00Z")
    assert out.loc[0, "quote_time_status"] == "unverified_time"
    assert out.loc[0, "quote_basis"] == "unverified_quote"


def test_mc_permutation_drops_nan_and_losing_streak_ignores_walks():
    """蒙特卡洛过滤 NaN 行不压低 p 值；逐单连黑跳过走盘且不被同刻一赢一输抵消。"""
    df = pd.DataFrame([
        {"rel_round": 1, "match_id": 1, "score": 2.0, "y_unb": 1.0, "y_win": 1.0, "unit": 1.0},
        {"rel_round": 1, "match_id": 2, "score": 1.0, "y_unb": np.nan, "y_win": np.nan, "unit": np.nan},
    ])
    mc = mc_permutation_test(df, "score", k_per_round=1, n_sim=100, seed=7)
    assert mc["p_unit"] == pytest.approx(1.0)

    picks = pd.DataFrame([
        {"kickoff_utc": "2025-09-01T12:00:00Z", "match_id": 1, "score": 2.0, "unit": -1.0, "hk_odds": 0.9},
        {"kickoff_utc": "2025-09-01T12:00:00Z", "match_id": 2, "score": 2.0, "unit": 0.0, "hk_odds": 0.9},
        {"kickoff_utc": "2025-09-01T14:00:00Z", "match_id": 3, "score": 2.0, "unit": -0.5, "hk_odds": 0.9},
    ])
    risk = evaluate_equity_and_risk(picks)["fixed_1u"]
    assert risk["longest_losing_streak"] == 2
