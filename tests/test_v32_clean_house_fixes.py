"""V3.2 W0 底座闭环（打扫屋子）离线回归单测：覆盖专家审计全部核心反例。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "code"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from core.picks_common import split_daily_tiers
from core.settlement import effective_cards
from app.predictions import record_v2_daily_bundle
from model.core.evaluation import merge_paired_candidates
from model.core.pools import filter_pool, paired_hk_odds
from model.core.raw_oof_store import combine_view_family_duals
from model.features.history_buffer import HistoryEventBuffer, compute_ready_at, history_is_ready
from model.features.v2_loaders import _extract_11v11_metrics
from model.features.water_lines import derive_market_eff_lines, derive_team_totals, fit_expanding_season_kappas
from model.features import build_big5_v2, v2_prematch
from model.pipelines.predict_daily import append_quote_check_log


def test_h03_ready_at_enforces_150m_floor_and_late_available():
    """显式时间早于 150 分钟不得放行；晚于 150 分钟须等更晚者。"""
    assert not history_is_ready("2025-09-01T09:00:00Z", "2025-09-01T11:00:00Z", label_available_at="2025-09-01T10:45:00Z")
    assert history_is_ready("2025-09-01T09:00:00Z", "2025-09-01T11:30:00Z", label_available_at="2025-09-01T10:45:00Z")
    assert not history_is_ready("2025-09-01T18:00:00Z", "2025-09-01T20:30:00Z", actual_end_at="2025-09-01T21:00:00Z")
    assert history_is_ready("2025-09-01T18:00:00Z", "2025-09-01T21:00:00Z", actual_end_at="2025-09-01T21:00:00Z")

    buf = HistoryEventBuffer(minutes=150)
    buf.push(1, "2025-09-01T09:00:00Z", {"label_available_at": "2025-09-01T10:45:00Z"})
    assert buf.drain_ready("2025-09-01T11:00:00Z") == []
    assert len(buf.drain_ready("2025-09-01T11:30:00Z")) == 1
    assert compute_ready_at("2025-09-01T09:00:00Z", label_available_at="2025-09-01T10:45:00Z") == pd.Timestamp("2025-09-01T11:30:00Z")


def test_h02_expanding_season_kappas_strictly_prior():
    """按季滚动拟合 κ 仅使用早于目标赛季的历史。"""
    hist = pd.DataFrame({
        "season": ["2022-23"] * 100 + ["2023-24"] * 100,
        "kappa_key": ["goal_line"] * 200,
        "probability_minus_half": [0.1] * 200,
        "actual_minus_line": [0.2] * 100 + [5.0] * 100,
    })
    res = fit_expanding_season_kappas(hist, "2023-24", min_samples=80)
    assert res["goal_line"] == pytest.approx(2.0, abs=1e-4)


def test_h04_settlement_straight_red_and_ev11_same_minute_multi_players():
    """同球员同分钟一黄+明确直红保持 3 分；11v11 同分钟不同球员拿牌不误合并。"""
    events_straight = [
        {"team": "home", "minute": 67, "type": "yellow_card", "player_id": "p1"},
        {"team": "home", "minute": 67, "type": "red_card", "player_id": "p1", "card_subtype": "straight_red"},
    ]
    assert effective_cards(1, 1, events=events_straight, team="home") == 3

    ev_ab = [
        {"team": "home", "minute": 60, "type": "yellow_card", "player_id": "A"},
        {"team": "home", "minute": 60, "type": "red_card", "player_id": "B", "card_subtype": "straight_red"},
    ]
    m1 = _extract_11v11_metrics(ev_ab, 0, 0, 0, 0, 3, 0)
    assert m1["h_k90"] == pytest.approx(4.5, abs=1e-6)

    ev_rr = [
        {"team": "home", "minute": 60, "type": "red_card", "player_id": "A", "card_subtype": "straight_red"},
        {"team": "home", "minute": 60, "type": "red_card", "player_id": "B", "card_subtype": "straight_red"},
    ]
    m2 = _extract_11v11_metrics(ev_rr, 0, 0, 0, 0, 4, 0)
    assert m2["h_k90"] == pytest.approx(6.0, abs=1e-6)


def test_h08_h14_unified_pool_routing_and_null_snapshot_pairing():
    """唯一池子路由支持 18/20/10 池并拒绝未知池名；全空 snapshot_id 不清空对侧水位。"""
    df = pd.DataFrame([
        {"match_id": 1, "pair_id": "p1", "market_key": "card_line", "mcat": "card", "kind": "total", "is_half": 0, "is_star": 0, "price_origin": "observed", "side_tag": "over", "line": 4.5, "hk_odds": 0.9, "snapshot_id": None},
        {"match_id": 1, "pair_id": "p1", "market_key": "card_line", "mcat": "card", "kind": "total", "is_half": 0, "is_star": 0, "price_origin": "observed", "side_tag": "under", "line": 4.5, "hk_odds": 0.8, "snapshot_id": None},
        {"match_id": 1, "pair_id": "p2", "market_key": "corner_asian", "mcat": "corner", "kind": "hcap", "is_half": 0, "is_star": 0, "price_origin": "observed", "side_tag": "home", "line": -1.5, "hk_odds": 0.85, "snapshot_id": None},
        {"match_id": 1, "pair_id": "p3", "market_key": "home_card_ft", "mcat": "card", "kind": "team_total", "is_half": 0, "is_star": 1, "price_origin": "model_derived", "side_tag": "over", "line": 2.5, "hk_odds": 0.88, "snapshot_id": None},
    ])
    assert len(filter_pool(df, "all_20")) == 4
    assert len(filter_pool(df, "excl_corner_hcap")) == 3
    assert len(filter_pool(df, "Real_Asian")) == 3
    with pytest.raises(ValueError):
        filter_pool(df, "non_existent_pool")

    opp = paired_hk_odds(df.iloc[:2])
    assert opp.iloc[0] == pytest.approx(0.8)
    assert opp.iloc[1] == pytest.approx(0.9)


def test_h09_h17_contract_mismatch_and_strict_frozen_scale():
    """跨模型水位/unit 不一致必须报错；缺冻结标尺时拒绝静默退回批次 std。"""
    left = pd.DataFrame([{"match_id": 1, "market_key": "card_line", "side_tag": "over", "line": 4.5, "hk_odds": 0.8, "unit": 1.0, "score": 2.0}])
    right = pd.DataFrame([{"match_id": 1, "market_key": "card_line", "side_tag": "over", "line": 4.5, "hk_odds": 0.9, "unit": 1.0, "score": 2.0}])
    with pytest.raises(ValueError):
        merge_paired_candidates(left, right, left_score_col="score", right_score_col="score")

    va_df = pd.DataFrame([{"match_id": 1, "mcat": "card", "kind": "total", "is_half": 0, "side_tag": "over"}])
    with pytest.raises(ValueError):
        combine_view_family_duals(
            va_df,
            raw_duals={("v1", "f1"): np.array([1.0])},
            views=["v1"],
            family_weights={"f1": 1.0},
            ref_scales={"view_family_sd": {}},
        )


def test_h05_h12_h13_record_idempotent_quote_status_and_demotion(tmp_path):
    """同报价快照新 forecast 重跑不冲突；缺状态不误标已核价；降级单不被评分提升。"""
    db = tmp_path / "test_pred.sqlite3"
    f1 = [{"forecast_id": "f1", "model_id": "m1", "match_id": "100", "pair_id": "p1", "market_key": "card_line", "side_tag": "over", "line": 4.5, "score": 2.0, "track": "early", "as_of_utc": "2026-12-05T11:00:00Z"}]
    q1 = [{"quote_id": "q1", "forecast_id": "f1", "match_id": "100", "pair_id": "p1", "market_key": "card_line", "side_tag": "over", "snapshot_id": "s1", "bookmaker": "Bet365", "hk_odds": 0.85, "line": 4.5, "quote_time_utc": "2026-12-05T10:55:00Z"}]
    d1 = [{"decision_id": "d1", "forecast_id": "f1", "quote_id": "q1", "match_id": "100", "pair_id": "p1", "decision_type": "official_pick", "stake_units": 1.0, "exec_hk": 0.85, "exec_line": 4.5, "track": "early"}]
    record_v2_daily_bundle(db, f1, q1, d1)

    f2 = [{**f1[0], "forecast_id": "f2", "as_of_utc": "2026-12-05T11:05:00Z"}]
    q2 = [{**q1[0], "forecast_id": "f2"}]
    d2 = [{**d1[0], "decision_id": "d2", "forecast_id": "f2"}]
    record_v2_daily_bundle(db, f2, q2, d2)

    log_path = tmp_path / "quote_log.csv"
    shown = pd.DataFrame([{"fixture_id": "100", "market_key": "card_line", "side_tag": "over", "crown_hk": 0.85, "pinnacle_hk": 0.86, "crown_quote_time_status": "", "pinnacle_quote_time_status": ""}])
    append_quote_check_log(shown, target_day="2026-12-05", log_path=log_path)
    out = pd.read_csv(log_path, encoding="utf-8-sig")
    assert out.loc[0, "核价状态"] == "未核验"

    cand = pd.DataFrame([{"match_id": 1, "score": 2.4, "execution_eligible": False, "decision_type": "watchlist_only"}])
    core, refs, watch = split_daily_tiers(cand)
    assert len(core) == 0 and len(refs) == 0 and len(watch) == 1
    assert watch.loc[0, "decision_type"] == "watchlist_only" and float(watch.loc[0, "stake_units"]) == 0.0


def test_w05_settlement_scales_pnl_by_stake_units(tmp_path):
    """台账契约：v2_settlements.real_pnl_u 记每 1u 实水盈亏，下游周报按 stake_units 单次缩放且排除 0u 观察单。"""
    import json
    import sqlite3
    from datetime import datetime, timezone
    from app.predictions import settle_v2_decisions
    from model.pipelines.monitor_v2 import build_weekly_monitor_report

    db = tmp_path / "settle_stake.sqlite3"
    today = datetime.now(timezone.utc).date().isoformat()
    ko = f"{today}T12:00:00Z"
    f = [
        {"forecast_id": "f1", "model_id": "m1", "match_id": "100", "pair_id": "p1", "mcat": "card", "kind": "total", "is_half": 0, "side_tag": "over", "line": 4.5, "score": 2.0, "track": "early", "as_of_utc": f"{today}T11:00:00Z", "kickoff_utc": ko},
        {"forecast_id": "f2", "model_id": "m1", "match_id": "100", "pair_id": "p2", "mcat": "card", "kind": "total", "is_half": 0, "side_tag": "over", "line": 4.5, "score": 1.65, "track": "early", "as_of_utc": f"{today}T11:00:00Z", "kickoff_utc": ko},
        {"forecast_id": "f3", "model_id": "m1", "match_id": "100", "pair_id": "p3", "mcat": "card", "kind": "total", "is_half": 0, "side_tag": "over", "line": 4.5, "score": 1.4, "track": "early", "as_of_utc": f"{today}T11:00:00Z", "kickoff_utc": ko},
    ]
    q = [
        {"quote_id": f"q{i}", "forecast_id": f"f{i}", "match_id": "100", "pair_id": f"p{i}", "market_key": "card_line", "side_tag": "over", "snapshot_id": "s1", "bookmaker": "Bet365", "hk_odds": 0.80, "line": 4.5, "quote_time_utc": f"{today}T10:55:00Z"}
        for i in (1, 2, 3)
    ]
    d = [
        {"decision_id": "d_full", "forecast_id": "f1", "quote_id": "q1", "role": "prod", "run_date": today, "match_id": "100", "pair_id": "p1", "decision_type": "official_pick", "stake_units": 1.0, "exec_hk": 0.80, "exec_line": 4.5, "track": "early"},
        {"decision_id": "d_half", "forecast_id": "f2", "quote_id": "q2", "role": "prod", "run_date": today, "match_id": "100", "pair_id": "p2", "decision_type": "official_pick", "stake_units": 0.5, "exec_hk": 0.80, "exec_line": 4.5, "track": "early"},
        {"decision_id": "d_zero", "forecast_id": "f3", "quote_id": "q3", "role": "prod", "run_date": today, "match_id": "100", "pair_id": "p3", "decision_type": "watchlist_only", "stake_units": 0.0, "exec_hk": 0.80, "exec_line": 4.5, "track": "early"},
    ]
    record_v2_daily_bundle(db, f, q, d)
    settle_v2_decisions(db, pd.DataFrame([{"match_id": "100", "status": "finished", "主队黄牌": 3, "客队黄牌": 3, "主队红牌": 0, "客队红牌": 0}]))
    with sqlite3.connect(db) as conn:
        rows = {r[0]: (r[1], r[2]) for r in conn.execute("SELECT decision_id, unit, real_pnl_u FROM v2_settlements")}
    # 结算表保持每 1u 实水盈亏，避免下游周报二次乘 stake_units
    assert rows["d_full"] == (pytest.approx(1.0), pytest.approx(0.80))
    assert rows["d_half"] == (pytest.approx(1.0), pytest.approx(0.80))
    assert rows["d_zero"] == (pytest.approx(1.0), pytest.approx(0.80))

    deploy = tmp_path / "active.json"
    deploy.write_text(json.dumps({"prod": "m1", "shadow": None}), encoding="utf-8")
    report = build_weekly_monitor_report(db, deploy)
    # 仅 official_pick 计入正式战绩：1.0*0.80 + 0.5*0.80 = 1.20u，0u 观察单不计入
    assert report["prod"]["settled_bets"] == 2
    assert report["prod"]["net_u"] == pytest.approx(1.20)
    assert report["watchlist"]["prod"] == 1


def test_w05_live_xi_projection_and_poisson_extreme_lines():
    """临盘 10 特征单队盘按主/客各自投影、大小盘按双队均值投影；极端盘口不抛异常；方案 A 抑制单季负斜率。"""
    from model.features.v3_common import compute_live_xi_sides, project_live_xi_features
    from model.features import water_lines as wl

    xi = {
        "home": {"starters": ["h1", "h2"], "gk": "hg1", "formation": "4-3-3"},
        "away": {"starters": ["a1", "a2"], "gk": "ag1", "formation": "5-4-1"},
    }
    sides = compute_live_xi_sides(xi, player_hist_stats={"h1": [(2.0, 0.5)], "a1": [(0.2, 0.0)]})
    h_tt = project_live_xi_features(sides, "team_total", "home_card_ft", 1.0, 1.0)
    a_tt = project_live_xi_features(sides, "team_total", "away_card_ft", 1.0, 1.0)
    tot_over = project_live_xi_features(sides, "total", "card_line", 1.0, 1.0)
    tot_under = project_live_xi_features(sides, "total", "card_line", -1.0, -1.0)
    assert h_tt["live_xi_cards_dir"] != a_tt["live_xi_cards_dir"]
    assert h_tt["live_xi_cards_dir"] == pytest.approx(0.5)
    assert a_tt["live_xi_cards_dir"] == pytest.approx(0.0)
    assert tot_over["live_xi_cards_dir"] == pytest.approx(0.25)
    assert tot_under["live_xi_cards_dir"] == pytest.approx(-0.25)

    # 极端深盘不中断求解器
    res_ext = wl.solve_goal_lambdas(8.5, 1.9, 1.9, -4.5, 1.9, 1.9)
    assert res_ext is None or all(np.isfinite(x) for x in res_ext)

    # 方案 A 轻度收缩抑制单季极端负斜率
    bad_hist = pd.DataFrame({
        "season": ["2022-23"] * 100,
        "kappa_key": ["goal_line"] * 100,
        "probability_minus_half": [0.1] * 100,
        "actual_minus_line": [-0.01] * 100,
    })
    shrunk = wl.fit_v32_causal_kappas(bad_hist, "2023-24")
    assert shrunk["goal_line"] > 1.5


def test_w05_ref_scale_split_respects_late_label_available():
    """标尺校准留出切分遵守显式 label_available_at，不得把晚完赛场次提前放进 head。"""
    from model.core.v2_engine import _ref_scale_split

    df = pd.DataFrame([
        {"rel_round": 1, "kickoff_utc": "2025-09-01T12:00:00Z", "label_available_at": "2025-09-02T12:00:00Z"},
        {"rel_round": 2, "kickoff_utc": "2025-09-01T12:00:00Z", "label_available_at": "2025-09-01T14:30:00Z"},
        {"rel_round": 3, "kickoff_utc": "2025-09-01T18:00:00Z", "label_available_at": "2025-09-01T20:30:00Z"},
    ])
    head, tail, _, _ = _ref_scale_split(df)
    assert 1 not in set(head["rel_round"])
    assert 2 in set(head["rel_round"])


def test_v32_poisson_eff_lines_match_online_market_specs():
    """零 κ 下在线半场让角与全部单队派生盘口共用离线等效线口径。"""
    odds = {
        "goal_line": {"closing": {"line": 2.5, "over": 1.91, "under": 1.99}},
        "asian_handicap": {"closing": {"line": -0.5, "home": 1.88, "away": 2.02}},
        "goal_line_half": {"closing": {"line": 1.0, "over": 1.95, "under": 1.95}},
        "asian_handicap_half": {"closing": {"line": -0.25, "home": 1.92, "away": 1.98}},
        "corner_line": {"closing": {"line": 9.5, "over": 1.90, "under": 2.00}},
        "corner_asian": {"closing": {"line": -1.0, "home": 1.85, "away": 2.05}},
        "corner_line_half": {"closing": {"line": 4.5, "over": 1.93, "under": 1.97}},
        "card_line": {"closing": {"line": 4.5, "over": 1.95, "under": 1.95}},
        "card_asian": {"closing": {"line": -0.5, "home": 1.90, "away": 2.00}},
    }
    quotes = {key: v2_prematch._extract_market_quote(odds, key) for key in (
        "goal_line", "asian_handicap", "goal_line_half", "asian_handicap_half",
        "corner_line", "corner_asian", "corner_line_half", "card_line", "card_asian",
    )}
    eff = derive_market_eff_lines(quotes, include_half_corner=True)
    specs = v2_prematch._v3_market_specs(odds, "poisson")
    half_corner = next(spec for spec in specs if spec[2] == "corner_asian_half")
    assert half_corner[8] == pytest.approx(eff["corner_asian_half"], abs=1e-12)
    quotes_with_half_corner = dict(quotes)
    quotes_with_half_corner["corner_asian_half"] = (
        half_corner[5], half_corner[6], half_corner[7],
    )
    derived_offline = derive_team_totals(quotes_with_half_corner, include_half_corner=True, kappas={}) or {}
    derived_online_specs = {spec[2]: spec[8] for spec in specs if spec[1] == "team_total"}
    for key, (_, mean, _, _) in derived_offline.items():
        assert derived_online_specs[key] == pytest.approx(mean, abs=1e-9)
    assert eff["goal_line"] > 0 and eff["corner_asian"] < 0


def test_v32_away_team_total_home_away_history_and_prior_key():
    """客队单队盘仅计客场样本，且在线跨季先验命中单队归档键。"""
    hist = [
        ("赢", 2.5, 3.0, True),
        ("输", 2.5, 1.0, False),
        ("走盘", 2.5, 2.5, False),
    ]
    offline = build_big5_v2._ha_history(hist, "team_total", "away_goal_ft", 0)
    online = v2_prematch._ha_history(hist, "team_total", "away_goal_ft", 0)
    assert offline == online == hist[1:]
    assert len(offline) == 2

    archive = {("英超", "客队", "goal_ft_tt"): 0.37}
    prev_home, prev_away = v2_prematch._team_prior_values(
        archive, "英超", "主队", "客队", "away_goal_ft", "goal_ft_tt",
    )
    assert prev_home == 0.0
    assert prev_away == pytest.approx(0.37)


def test_v32_injury_snapshot_uses_original_history_start(tmp_path):
    """伤停快照跨日时优先保留历史表中的真实 from_date。"""
    import sqlite3
    from datetime import datetime, timezone

    db = tmp_path / "absence_start.sqlite3"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE tm_absences_snapshot (snapshot_date TEXT, fetched_at TEXT, tm_player_id TEXT, absence_type TEXT, until_date TEXT)")
        conn.execute("CREATE TABLE tm_player_absences_history (tm_player_id TEXT, absence_type TEXT, from_date TEXT, until_date TEXT)")
        conn.executemany("INSERT INTO tm_absences_snapshot VALUES (?, ?, ?, ?, ?)", [
            ("2026-12-04", "2026-12-04T09:00:00Z", "p1", "Injury", "2026-12-20"),
            ("2026-12-05", "2026-12-05T09:00:00Z", "p1", "Injury", "2026-12-20"),
        ])
        conn.execute("INSERT INTO tm_player_absences_history VALUES (?, ?, ?, ?)", ("p1", "Injury", "2026-11-20", ""))
        for as_of in ("2026-12-04T10:00:00Z", "2026-12-05T10:00:00Z"):
            as_of_utc = datetime.fromisoformat(as_of.replace("Z", "+00:00")).astimezone(timezone.utc)
            rows = v2_prematch._load_tm_absences(conn.cursor(), "v3", as_of_utc)
            assert rows["p1"] == [("2026-11-20", "2026-12-20", "inj")]


def test_v32_decision_id_stays_idempotent_across_as_of_retries(tmp_path):
    """日报同销售日重跑更换 as_of 后仍由稳定 decision_id 幂等覆盖。"""
    import inspect
    import sqlite3
    from app.predictions import record_v2_daily_bundle
    from model.pipelines import predict_daily

    source = inspect.getsource(predict_daily.run_daily_v2)
    assert '"decision_id": f"{run_day}:{track_name}:{role_name}:dec:{mid}:{pid}:{side_tag}"' in source
    db = tmp_path / "stable_decision.sqlite3"
    for suffix, as_of in (("a", "2026-12-05T10:00:00+00:00"), ("b", "2026-12-05T11:00:00+00:00")):
        forecast_id, quote_id = f"f_{suffix}", f"q_{suffix}"
        record_v2_daily_bundle(
            db,
            forecasts=[{"forecast_id": forecast_id, "model_id": "m1", "match_id": "100", "pair_id": "p1", "track": "early", "as_of_utc": as_of}],
            quotes=[{"quote_id": quote_id, "forecast_id": forecast_id, "match_id": "100", "pair_id": "p1", "market_key": "goal_line", "side_tag": "over", "snapshot_id": "s1", "bookmaker": "Bet365", "hk_odds": 0.85, "line": 2.5}],
            decisions=[{"decision_id": "2026-12-05:early:prod:dec:100:p1:over", "forecast_id": forecast_id, "quote_id": quote_id, "match_id": "100", "pair_id": "p1", "decision_type": "official_pick", "stake_units": 1.0, "exec_hk": 0.85, "exec_line": 2.5, "track": "early"}],
        )
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM v2_decisions").fetchone()[0] == 1
