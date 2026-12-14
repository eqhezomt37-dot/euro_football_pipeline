"""临场 6 小时逆势避雷针、独立角球跨庄 VIP 加权与赛前多庄落盘不变量测试。"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

from ingest import sync_presnap
from model.pipelines import predict_daily


def _mk_test_db(tmp_path: Path) -> Path:
    db = tmp_path / "guards.sqlite3"
    conn = sqlite3.connect(db)
    sync_presnap._ensure_odds_tables(conn)
    # 写入场次 101：6 小时前小牌 4.5 @ 1.80/2.00 -> 临场变为 1.98/1.82（买小明显被庄家升水逆势）
    q_ref = {"card_line": {"closing": {"line": 4.5, "over": 2.00, "under": 1.80}}}
    q_cur = {"card_line": {"closing": {"line": 4.5, "over": 1.82, "under": 1.98}}}
    # 写入场次 102：顺势降水（1.95 -> 1.80）
    q_ref2 = {"card_line": {"closing": {"line": 4.5, "over": 1.85, "under": 1.95}}}
    q_cur2 = {"card_line": {"closing": {"line": 4.5, "over": 2.00, "under": 1.80}}}
    rows = [
        ("5Dollar", "英超", "2026-27", "101", "2026-12-07T20:00:00+00:00", "A", "B", "2026-12-07T13:30:00+00:00", "Bet365", json.dumps(q_ref)),
        ("5Dollar", "英超", "2026-27", "101", "2026-12-07T20:00:00+00:00", "A", "B", "2026-12-07T19:35:00+00:00", "Bet365", json.dumps(q_cur)),
        ("5Dollar", "英超", "2026-27", "102", "2026-12-07T20:00:00+00:00", "C", "D", "2026-12-07T13:30:00+00:00", "Bet365", json.dumps(q_ref2)),
        ("5Dollar", "英超", "2026-27", "102", "2026-12-07T20:00:00+00:00", "C", "D", "2026-12-07T19:35:00+00:00", "Bet365", json.dumps(q_cur2)),
    ]
    conn.executemany(
        "INSERT INTO odds_snapshots (source,league,season,fixture_id,kickoff_utc,home_team,away_team,collected_at,bookmaker,odds_json) VALUES (?,?,?,?,?,?,?,?,?,?)",
        rows,
    )
    # 写入场次 201 跨庄角球开盘价：Bet365 小 10.5 @ 1.95/1.85，皇冠/平博把小水压低到 1.78/2.05（外庄力挺小角 > +2%）
    b365_201 = {"corner_line": {"opening": {"line": 10.5, "over": 1.85, "under": 1.95}}}
    ext_201 = {"corner_line": {"opening": {"line": 10.5, "over": 2.05, "under": 1.78}}}
    conn.executemany(
        "INSERT INTO fixture_odds_multi VALUES (?,?,?,?,?)",
        [
            (201, "bet365", "Bet 365", json.dumps(b365_201), "2026-12-07T13:00:00+00:00"),
            (201, "crown", "Crown", json.dumps(ext_201), "2026-12-07T13:00:00+00:00"),
            (201, "pinnacle", "Pinnacle", json.dumps(ext_201), "2026-12-07T13:00:00+00:00"),
        ],
    )
    conn.commit()
    conn.close()
    return db


def test_historical_peer_quote_uses_only_quote_collected_by_as_of(tmp_path):
    db = tmp_path / "peer_quotes.sqlite3"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE fixture_odds_multi (fixture_id INTEGER, bookmaker TEXT, name TEXT, odds_json TEXT, fetched_at TEXT)")
        conn.executemany(
            "INSERT INTO fixture_odds_multi VALUES (?, ?, ?, ?, ?)",
            [
                (900, "crown", "Crown", json.dumps({"corner_line": {"opening": {"line": 10.5, "under": 1.90}}}), "2026-12-07T18:30:00+00:00"),
                (900, "crown", "Crown", json.dumps({"corner_line": {"opening": {"line": 10.5, "under": 1.70}}}), "2026-12-07T20:00:00+00:00"),
            ],
        )
    shown = pd.DataFrame([{
        "fixture_id": 900, "match_id": 900, "market_key": "corner_line", "side_tag": "under",
        "option": "小", "line": 10.5, "decision_time_utc": "2026-12-07T19:00:00+00:00",
    }])

    got = predict_daily.attach_peer_bookmaker_quotes(
        shown, db, as_of_utc=datetime(2026, 12, 7, 19, tzinfo=timezone.utc),
    )
    assert got.loc[0, "crown_hk"] == 0.9
    assert got.loc[0, "crown_quote_time_status"] == "已核验"


def test_cli_passes_aware_as_of_and_no_report(monkeypatch):
    seen = {}
    monkeypatch.setattr(sys, "argv", [
        "predict_daily", "--as-of-utc", "2026-12-07T19:00:00Z", "--no-report", "--fetch-oddspapi",
    ])
    monkeypatch.setattr(predict_daily, "run_daily_v2", lambda day, **kwargs: seen.update(kwargs))

    assert predict_daily.main() == 0
    assert seen["as_of_utc"] == datetime(2026, 12, 7, 19, tzinfo=timezone.utc)
    assert seen["no_report"] is True and seen["fetch_oddspapi"] is True


def test_cli_rejects_naive_as_of(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["predict_daily", "--as-of-utc", "2026-12-07T19:00:00"])
    try:
        predict_daily.main()
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("不带时区的 --as-of-utc 应由 argparse 拒绝")


def test_live_steam_6h_veto_blocks_reverse_main_and_spares_corner_and_missing(tmp_path):
    db = _mk_test_db(tmp_path)
    as_of = datetime(2026, 12, 7, 19, 40, tzinfo=timezone.utc)
    frame = pd.DataFrame([
        # 101 主推逆势 -> 必须拦截
        {"match_id": 101, "fixture_id": 101, "league": "英超", "matchup": "A vs B", "market": "全场大小牌", "market_key": "card_line", "side_tag": "under", "signal_track": "main"},
        # 102 主推顺势 -> 必须保留
        {"match_id": 102, "fixture_id": 102, "league": "英超", "matchup": "C vs D", "market": "全场大小牌", "market_key": "card_line", "side_tag": "under", "signal_track": "main"},
        # 103 无 6h 快照 -> 优雅放行（fail-open）
        {"match_id": 103, "fixture_id": 103, "league": "英超", "matchup": "E vs F", "market": "全场大小牌", "market_key": "card_line", "side_tag": "under", "signal_track": "main"},
        # 101 若为独立角球 -> 严格豁免不拦截
        {"match_id": 101, "fixture_id": 101, "league": "英超", "matchup": "A vs B", "market": "全场大小角", "market_key": "corner_line", "side_tag": "under", "signal_track": "corner_solo"},
    ])
    kept, vetoed = predict_daily._apply_live_steam_veto(
        frame, db_path=db, active={"live_steam_veto_threshold": -0.035},
        track_name="live", as_of=as_of, history_fetcher=lambda *_: None,
    )
    assert len(vetoed) == 1
    assert int(vetoed.iloc[0]["match_id"]) == 101
    assert str(vetoed.iloc[0]["signal_track"]) == "main"
    assert "steam_6h_reverse_veto" in str(vetoed.iloc[0]["veto_reason"])
    assert len(kept) == 3
    # 早盘轨道与开关关闭时绝不触发拦截
    kept_early, vetoed_early = predict_daily._apply_live_steam_veto(
        frame, db_path=db, active={"live_steam_veto_threshold": -0.035},
        track_name="early", as_of=as_of, history_fetcher=lambda *_: None,
    )
    assert len(vetoed_early) == 0 and len(kept_early) == 4


def test_live_steam_poisson_handles_line_shift_and_handicap_sign(tmp_path, monkeypatch):
    """无参数泊松等效线应正确处理升盘/换盘、让球正负号，且缺环境变量时优雅放行不报错。"""
    as_of = datetime(2026, 12, 7, 19, 40, tzinfo=timezone.utc)
    empty_db = tmp_path / "empty.sqlite3"

    # 1) 大小牌纯升盘 4.5 -> 4.75（同水 1.90/1.90）：买小严格逆势（<-0.035），买大严格顺势（>+0.035）
    ticks_up = [
        {"recorded_at": "2026-12-07T13:00:00+00:00", "line": 4.5, "over": 1.90, "under": 1.90},
        {"recorded_at": "2026-12-07T19:30:00+00:00", "line": 4.75, "over": 1.90, "under": 1.90},
    ]
    z_under, src1 = predict_daily._calc_live_steam_6h(
        {"fixture_id": 501, "market_key": "card_line", "side_tag": "under"},
        db_path=empty_db, as_of=as_of, history_fetcher=lambda *_: ticks_up,
    )
    z_over, _ = predict_daily._calc_live_steam_6h(
        {"fixture_id": 501, "market_key": "card_line", "side_tag": "over"},
        db_path=empty_db, as_of=as_of, history_fetcher=lambda *_: ticks_up,
    )
    assert src1 == "api_history"
    assert z_under is not None and z_over is not None
    assert z_under < -0.035 and z_over > 0.035 and abs(z_under + z_over) < 1e-6

    # 2) 让牌盘主让从 -0.5 顺势升盘到 -0.75（同水）：买主为正（顺势不误拦），买客为负（逆势）
    ticks_hc = [
        {"recorded_at": "2026-12-07T13:00:00+00:00", "handicap": -0.5, "home": 1.90, "away": 1.90},
        {"recorded_at": "2026-12-07T19:30:00+00:00", "handicap": -0.75, "home": 1.90, "away": 1.90},
    ]
    z_home, _ = predict_daily._calc_live_steam_6h(
        {"fixture_id": 502, "market_key": "card_asian", "side_tag": "home"},
        db_path=empty_db, as_of=as_of, history_fetcher=lambda *_: ticks_hc,
    )
    z_away, _ = predict_daily._calc_live_steam_6h(
        {"fixture_id": 502, "market_key": "card_asian", "side_tag": "away"},
        db_path=empty_db, as_of=as_of, history_fetcher=lambda *_: ticks_hc,
    )
    assert z_home is not None and z_away is not None
    assert z_home > 0.035 and z_away < -0.035

    # 3) 默认走 os.getenv 分支且无 API key 时不抛 NameError，优雅返回 no_6h_data
    monkeypatch.delenv("FIVEDOLLAR_API_KEY", raising=False)
    z_none, src_none = predict_daily._calc_live_steam_6h(
        {"fixture_id": 503, "market_key": "card_line", "side_tag": "under"},
        db_path=empty_db, as_of=as_of, history_fetcher=None,
    )
    assert z_none is None and src_none == "no_6h_data"


def test_corner_ext_open_vip_is_suppressed_while_live_staking_is_disabled(tmp_path, monkeypatch):
    db = _mk_test_db(tmp_path)
    as_of = datetime(2026, 12, 7, 19, 40, tzinfo=timezone.utc)

    class FakeHead:
        def predict(self, decisions, extra_cols=()):
            # 构造 3 条：第 1 条普通正 EV 角球（外庄强挺应升 VIP+90+）；第 2 条负 EV 角球（严禁升 VIP）；第 3 条罚牌主推（不受角球外庄影响）
            n = len(decisions)
            return pd.DataFrame({
                "p_unb": [0.62, 0.62, 0.62][:n],
                "ev": [0.05, -0.02, 0.05][:n],
                "cold_start": [False, False, False][:n],
            })

    monkeypatch.setattr("model.core.settlement_probability_head.SettlementProbabilityHead.load", lambda _: (FakeHead(), {}))
    monkeypatch.setattr("model.features.v33_micro_features.build_f2_features", lambda df, db_path=None: pd.DataFrame({"foul_supply_demand_edge": np.zeros(len(df))}))

    frame = pd.DataFrame([
        {"match_id": 201, "fixture_id": 201, "market_key": "corner_line", "mcat": "corner", "side_tag": "under", "line": 10.5, "hk_odds": 0.85, "score": 1.88, "signal_track": "main"},
        {"match_id": 201, "fixture_id": 201, "market_key": "away_corner_ft", "mcat": "corner", "side_tag": "under", "line": 4.5, "hk_odds": 0.85, "score": 1.85, "signal_track": "main"},
        {"match_id": 201, "fixture_id": 201, "market_key": "card_line", "mcat": "card", "side_tag": "under", "line": 4.5, "hk_odds": 0.85, "score": 1.85, "signal_track": "main"},
    ])
    predict_daily._apply_board_fields(
        (frame,), db_path=db, active={"corner_ext_vip_threshold": 0.02},
        track_name="live", as_of=as_of,
    )
    # 概率头仍输出原值，但跨庄加权也不能恢复临场重点标记或 90+ 分。
    assert bool(frame.loc[0, "is_vip"]) is False
    assert bool(frame.loc[0, "ext_vip_boost"]) is False
    assert float(frame.loc[0, "stake_units"]) == 1.0
    assert float(frame.loc[0, "board_score"]) == 89.0
    assert float(frame.loc[0, "p_unb"]) == 0.62 and float(frame.loc[0, "ev"]) == 0.05
    # 负 EV 角球与罚牌主推同样保持普通出手。
    assert bool(frame.loc[1, "is_vip"]) is False and float(frame.loc[1, "board_score"]) < 90.0
    assert bool(frame.loc[2, "is_vip"]) is False and float(frame.loc[2, "board_score"]) < 90.0
    assert (pd.to_numeric(frame["board_score"]) <= 89.0).all()

    # 关闭外挂阈值与显式开启独立角球副赛道时，VIP 仍由总开关统一关闭。
    frame_off = frame.iloc[[0]].copy()
    predict_daily._apply_board_fields(
        (frame_off,), db_path=db, active={"corner_ext_vip_threshold": None},
        track_name="live", as_of=as_of,
    )
    assert bool(frame_off.loc[0, "is_vip"]) is False and float(frame_off.loc[0, "stake_units"]) == 1.0

    frame_solo = pd.DataFrame([
        {"match_id": 201, "fixture_id": 201, "market_key": "corner_line", "mcat": "corner", "side_tag": "under", "line": 10.5, "hk_odds": 0.85, "score": 1.60, "signal_track": "corner_solo"},
    ])
    predict_daily._apply_board_fields(
        (frame_solo,), db_path=db, active={"corner_ext_vip_threshold": 0.02, "enable_corner_solo": True},
        track_name="live", as_of=as_of,
    )
    assert bool(frame_solo.loc[0, "is_vip"]) is False
    assert float(frame_solo.loc[0, "board_score"]) == 89.0
    assert float(frame_solo.loc[0, "stake_units"]) == 1.0


def test_v33_feature_aliases_and_strategy_plugins_invariants():
    """V3_3_* 别名应与底层列完全一致且保持 recipe_hash 不变；策略插件开关解析应无损一致。"""
    from dataclasses import replace
    from model.configs import V33_EARLY_CLEAN, V33_LIVE_CLEAN
    from model.core.feature_sets import get_feature_set
    from model.core.strategy_plugins import StrategyPlugins, resolve_stake_units

    assert V33_EARLY_CLEAN.feature_set == "V3_3_EARLY_CLEAN"
    assert V33_LIVE_CLEAN.feature_set == "V3_3_LIVE_CLEAN"
    assert get_feature_set("V3_3_EARLY_CLEAN") == get_feature_set("V3_1_EARLY_CLEAN")
    assert get_feature_set("V3_3_LIVE_CLEAN") == get_feature_set("V3_2_LIVE_CLEAN")
    assert V33_EARLY_CLEAN.recipe_hash == replace(V33_EARLY_CLEAN, feature_set="V3_1_EARLY_CLEAN").recipe_hash
    assert V33_LIVE_CLEAN.recipe_hash == replace(V33_LIVE_CLEAN, feature_set="V3_2_LIVE_CLEAN").recipe_hash

    plugins = StrategyPlugins.from_active({
        "min_season_round": 5, "min_hk": 0.76, "live_confirm_policy": "route_b_layered",
        "live_steam_veto_threshold": -0.035, "corner_ext_vip_threshold": None,
        "card_drift_breaker_threshold": 0.06, "enable_corner_solo": False,
    })
    assert plugins.min_season_round == 5 and plugins.corner_ext_vip_threshold is None
    assert plugins.card_drift_breaker_threshold == 0.06
    assert resolve_stake_units(is_vip=True, is_s2_core=True, live_confirm_policy="route_b_layered") == 1.5
    assert resolve_stake_units(is_vip=True, is_s2_core=False, live_confirm_policy="route_b_layered") == 1.0
    assert resolve_stake_units(is_vip=True, is_s2_core=False, live_confirm_policy="route_b_layered", use_prob_head_vip=False) == 1.0
    assert resolve_stake_units(is_vip=True, is_s2_core=False, live_confirm_policy="route_b_layered", boosted_by_ext=True) == 1.5


def test_presnap_extracts_multi_bookmakers_zero_extra_calls(tmp_path):
    payload = {
        "data": {
            "fixture_id": 999,
            "bookmakers": [
                {"slug": "bet365", "name": "Bet 365", "odds": {"corner_line": {"opening": {"line": 10.5, "over": 1.9, "under": 1.9}}}},
                {"slug": "crown", "name": "Crown", "odds": {"corner_line": {"opening": {"line": 10.5, "over": 2.0, "under": 1.8}}}},
                {"slug": "pinnacle", "name": "Pinnacle", "odds": {"corner_line": {"opening": {"line": 10.5, "over": 2.02, "under": 1.79}}}},
                {"slug": "other_bm", "name": "Other", "odds": {"corner_line": {"opening": {"line": 10.5, "over": 1.9, "under": 1.9}}}},
            ],
        }
    }
    rows = sync_presnap._extract_presnap_multi_rows(payload, 999, "2026-12-07T12:00:00+00:00")
    slugs = {r[1] for r in rows}
    assert slugs == {"bet365", "crown", "pinnacle"}
    db = tmp_path / "multi.sqlite3"
    with sqlite3.connect(db) as conn:
        sync_presnap._write_odds_data(conn, [], [], ok_leagues=set(), multi_rows=rows)
        cnt = conn.execute("SELECT COUNT(*) FROM fixture_odds_multi WHERE fixture_id = 999").fetchone()[0]
    assert cnt == 3


def test_presnap_fetch_odds_passes_multi_bookmakers_and_downgrades_on_403(monkeypatch):
    """单场赔率请求应附带 bet365/crown/pinnacle（零额外请求），遇 403 时自动降级回默认 Bet365。"""
    kickoff = (datetime.now(timezone.utc) + timedelta(hours=3)).isoformat().replace("+00:00", "Z")
    fixture = {
        "id": 777,
        "kickoff_utc": kickoff,
        "teams": {"home": {"name": "Arsenal"}, "away": {"name": "Chelsea"}},
    }
    odds_ok = {
        "success": 1,
        "data": {
            "fixture_id": 777,
            "bookmakers": [
                {"slug": "bet365", "name": "Bet 365", "odds": {"goal_line": {"opening": {"line": 2.5, "over": 1.9, "under": 1.9}}}},
                {"slug": "crown", "name": "Crown", "odds": {"corner_line": {"opening": {"line": 10.5, "over": 2.0, "under": 1.8}}}},
                {"slug": "pinnacle", "name": "Pinnacle", "odds": {"corner_line": {"opening": {"line": 10.5, "over": 2.02, "under": 1.79}}}},
            ],
        },
    }
    monkeypatch.setattr(sync_presnap, "LEAGUES", {"英超": "1"})

    seen_normal = []

    class NormalClient:
        def __init__(self, *args, **kwargs):
            pass

        def get(self, path, **params):
            seen_normal.append((path, params))
            if path.startswith("/leagues/"):
                return {"data": [fixture], "pagination": {"has_more": False}}
            return odds_ok

    monkeypatch.setattr(sync_presnap, "Client", NormalClient)
    multi_out = []
    _, _, snaps, failures, _ = sync_presnap._fetch_odds_data(multi_out=multi_out)
    assert not failures and len(snaps) == 1
    assert any(p == "/fixtures/777/odds" and kw.get("bookmakers") == "bet365,crown,pinnacle" for p, kw in seen_normal)
    assert {r[1] for r in multi_out} == {"bet365", "crown", "pinnacle"}

    seen_pro = []

    class ProClient:
        def __init__(self, *args, **kwargs):
            pass

        def get(self, path, **params):
            seen_pro.append((path, params))
            if path.startswith("/leagues/"):
                return {"data": [fixture], "pagination": {"has_more": False}}
            if "bookmakers" in params:
                raise sync_presnap.APIError("HTTP 403: plan does not allow multiple bookmakers")
            return {"success": 1, "data": {"fixture_id": 777, "bookmakers": [odds_ok["data"]["bookmakers"][0]]}}

    monkeypatch.setattr(sync_presnap, "Client", ProClient)
    multi_pro = []
    _, _, snaps_pro, failures_pro, _ = sync_presnap._fetch_odds_data(multi_out=multi_pro)
    assert not failures_pro and len(snaps_pro) == 1
    assert [kw for p, kw in seen_pro if p == "/fixtures/777/odds"] == [{"bookmakers": "bet365,crown,pinnacle"}, {}]
    assert {r[1] for r in multi_pro} == {"bet365"}


def test_live_steam_6h_rejects_short_span_and_sorts_mixed_timezones(tmp_path):
    """5 分钟短跨度 API 报价不得冒充 6 小时避雷针；混时区时间戳须按 UTC 排序。"""
    as_of = datetime(2026, 12, 7, 19, 40, tzinfo=timezone.utc)
    empty_db = tmp_path / "empty.sqlite3"

    # 1) 仅有决策前 10 分钟与 5 分钟两条 ticks：严禁触发 6h steam veto
    short_ticks = [
        {"recorded_at": "2026-12-07T19:30:00+00:00", "line": 4.5, "over": 1.90, "under": 1.90},
        {"recorded_at": "2026-12-07T19:35:00+00:00", "line": 4.75, "over": 1.90, "under": 1.90},
    ]
    z_short, src_short = predict_daily._calc_live_steam_6h(
        {"fixture_id": 601, "market_key": "card_line", "side_tag": "under"},
        db_path=empty_db, as_of=as_of, history_fetcher=lambda *_: short_ticks,
    )
    assert z_short is None and src_short == "no_6h_data"

    # 2) 混时区：06:00Z (4.5) -> 19:00+08:00 (=11:00Z, 5.0) -> 12:00Z (4.0)，真实走势 4.5->4.0 对买小应为正顺势
    as_of_mix = datetime(2026, 12, 7, 12, 10, tzinfo=timezone.utc)
    mixed_ticks = [
        {"recorded_at": "2026-12-07T06:00:00Z", "line": 4.5, "over": 1.90, "under": 1.90},
        {"recorded_at": "2026-12-07T12:00:00Z", "line": 4.0, "over": 1.90, "under": 1.90},
        {"recorded_at": "2026-12-07T19:00:00+08:00", "line": 5.0, "over": 1.90, "under": 1.90},
    ]
    z_mix, src_mix = predict_daily._calc_live_steam_6h(
        {"fixture_id": 602, "market_key": "card_line", "side_tag": "under"},
        db_path=empty_db, as_of=as_of_mix, history_fetcher=lambda *_: mixed_ticks,
    )
    assert src_mix == "api_history"
    assert z_mix is not None and z_mix > 0.05


def test_board_fields_consumes_score_raw_odd_and_degrades_on_incompatible_head(tmp_path, monkeypatch):
    """概率头必须优先消费严格奇对称 score_raw_odd；元数据不兼容时优雅降级为普通 1u。"""
    db = _mk_test_db(tmp_path)
    as_of = datetime(2026, 12, 7, 19, 40, tzinfo=timezone.utc)
    seen_z = []

    class CaptureHead:
        def predict(self, decisions, extra_cols=()):
            seen_z.extend(decisions["z"].astype(float).tolist())
            return pd.DataFrame({"p_unb": [0.68], "ev": [0.10], "cold_start": [False]})

    monkeypatch.setattr("model.features.v33_micro_features.build_f2_features", lambda df, db_path=None: pd.DataFrame({"foul_supply_demand_edge": np.zeros(len(df))}))
    monkeypatch.setattr(
        "model.core.settlement_probability_head.SettlementProbabilityHead.load",
        lambda _: (CaptureHead(), {"base_score_definition": "raw_odd_v1"}),
    )
    frame = pd.DataFrame([{
        "match_id": 201, "fixture_id": 201, "market_key": "corner_line", "side_tag": "under",
        "line": 10.5, "hk_odds": 0.85, "score": 1.90, "score_raw_odd": 2.50, "signal_track": "main",
    }])
    predict_daily._apply_board_fields((frame,), db_path=db, active={}, track_name="live", as_of=as_of)
    assert seen_z == [2.50]
    assert bool(frame.loc[0, "is_vip"]) is False
    assert float(frame.loc[0, "stake_units"]) == 1.0
    assert float(frame.loc[0, "board_score"]) <= 89.0
    assert float(frame.loc[0, "p_unb"]) == 0.68 and float(frame.loc[0, "ev"]) == 0.10

    # 不兼容的旧分数口径必须降级，绝不误出 VIP
    monkeypatch.setattr(
        "model.core.settlement_probability_head.SettlementProbabilityHead.load",
        lambda _: (CaptureHead(), {"base_score_definition": "legacy_policy_v0"}),
    )
    frame_bad = frame.copy()
    predict_daily._apply_board_fields((frame_bad,), db_path=db, active={}, track_name="live", as_of=as_of)
    assert bool(frame_bad.loc[0, "is_vip"]) is False
    assert float(frame_bad.loc[0, "stake_units"]) == 1.0
    assert pd.isna(frame_bad.loc[0, "p_unb"])


def test_missing_referee_blocks_every_card_market_but_keeps_other_scores():
    """无主裁时牌类候选全部被拦，目标场进球/角球与全量评分行仍保留。"""
    scored = pd.DataFrame([
        {"mcat": "card", "market_key": "card_line", "referee_valid": "0"},
        {"mcat": "goal", "market_key": "home_goal_ft", "referee_valid": "0"},
        {"mcat": "corner", "market_key": "corner_line", "referee_valid": "0"},
        {"mcat": "goal", "market_key": "away_card_ft", "referee_valid": "0"},
        {"mcat": "card", "market_key": "card_line", "referee_valid": "1"},
    ])
    marked = predict_daily._mark_referee_card_blocks(scored)
    candidates = predict_daily._exclude_blocked_card_candidates(marked)
    assert marked["card_ref_blocked"].tolist() == ["1", "0", "0", "1", "0"]
    assert len(marked) == 5
    assert candidates.index.tolist() == [1, 2, 4]
    assert set(candidates.loc[:2, "mcat"]) == {"goal", "corner"}


def test_corner_routing_monotonic_after_main_steam_veto(tmp_path):
    """三类角球 1.81 分进主推被 6h 避雷针拦下后，仍应保留其合法 corner_solo 资格（与 1.79 单调一致）。"""
    as_of = datetime(2026, 12, 7, 19, 40, tzinfo=timezone.utc)
    empty_db = tmp_path / "empty.sqlite3"
    reverse_ticks = [
        {"recorded_at": "2026-12-07T13:00:00+00:00", "line": 9.5, "over": 1.90, "under": 1.90},
        {"recorded_at": "2026-12-07T19:30:00+00:00", "line": 10.0, "over": 1.90, "under": 1.90},
    ]
    eligible = pd.DataFrame([{
        "match_id": 701, "fixture_id": 701, "league": "英超", "matchup": "X vs Y",
        "market": "全场大小角", "market_key": "corner_line", "side_tag": "under",
        "line": 9.5, "pair_id": "701|corner_line|9.5", "score": 1.81, "signal_track": "main",
    }])
    surviving_main, vetoed = predict_daily._apply_live_steam_veto(
        eligible, db_path=empty_db, active={"live_steam_veto_threshold": -0.035},
        track_name="live", as_of=as_of, history_fetcher=lambda *_: reverse_ticks,
    )
    assert len(vetoed) == 1 and surviving_main.empty
    solo = predict_daily._corner_candidates(eligible, surviving_main)
    assert len(solo) == 1 and str(solo.iloc[0]["signal_track"]) == "corner_solo"


def test_v33_c1_serving_applies_zero_nongoal_luck_and_canonical_centerer_without_mutating_input(tmp_path, monkeypatch):
    """V3.3 C1 推理包加载后应自动把非进球 luck_overperf 置 0 并执行冻结中心化，且不改写调用方原表、保反对称性。"""
    from model.core.canonical_center import CanonicalPrefixCenterer
    from model.core.serving import V2ResidentPredictor, save_v2_model_package

    tr_df = pd.DataFrame([
        {"match_id": 1, "league": "英超", "mcat": "card", "kind": "total", "is_half": 0, "side_tag": "over", "ref_cards_bayes": 4.0, "luck_overperf": 1.2},
        {"match_id": 2, "league": "英超", "mcat": "card", "kind": "total", "is_half": 0, "side_tag": "over", "ref_cards_bayes": 5.0, "luck_overperf": 0.8},
        {"match_id": 3, "league": "英超", "mcat": "card", "kind": "total", "is_half": 0, "side_tag": "over", "ref_cards_bayes": 6.0, "luck_overperf": 0.4},
    ])
    centerer = CanonicalPrefixCenterer(cols=("ref_cards_bayes",)).fit(tr_df)
    pkg_path = tmp_path / "v33_c1_pkg.joblib"
    save_v2_model_package(
        {"components": [], "zero_nongoal_luck": True, "canonical_centerer": centerer},
        {"deployable": True},
        pkg_path,
    )
    captured = {}

    def _fake_predict(bundle, batch, return_bundle=False):
        captured["batch"] = batch.copy()
        return np.zeros(len(batch), dtype=float)

    monkeypatch.setattr("model.core.v2_engine.predict_v2_spec_bundle", _fake_predict)
    predictor = V2ResidentPredictor(pkg_path)
    df_in = pd.DataFrame([
        {"match_id": 99, "league": "英超", "mcat": "card", "kind": "total", "is_half": 0, "side_tag": "over", "ref_cards_bayes": 5.5, "luck_overperf": 1.5},
        {"match_id": 99, "league": "英超", "mcat": "card", "kind": "total", "is_half": 0, "side_tag": "under", "ref_cards_bayes": -5.5, "luck_overperf": -1.5},
        {"match_id": 99, "league": "英超", "mcat": "goal", "kind": "total", "is_half": 0, "side_tag": "over", "ref_cards_bayes": 5.5, "luck_overperf": 0.9},
    ])
    orig_luck = df_in["luck_overperf"].tolist()
    orig_ref = df_in["ref_cards_bayes"].tolist()
    predictor.predict_batch(df_in, check_cutoff=False)

    # 1. 不修改调用方输入原表
    assert df_in["luck_overperf"].tolist() == orig_luck
    assert df_in["ref_cards_bayes"].tolist() == orig_ref
    # 2. 非进球 luck_overperf 严格置 0，进球保留原值
    got = captured["batch"]
    assert got.loc[0, "luck_overperf"] == 0.0 and got.loc[1, "luck_overperf"] == 0.0
    assert abs(float(got.loc[2, "luck_overperf"]) - 0.9) < 1e-12
    # 3. 冻结前缀中心化后正反双边严格反对称（和为 0）
    assert abs(float(got.loc[0, "ref_cards_bayes"]) - 5.5) > 1e-6
    assert abs(float(got.loc[0, "ref_cards_bayes"]) + float(got.loc[1, "ref_cards_bayes"])) < 1e-12


def test_early_kickoff_window_enforces_1900_to_next_1200_boundary_matrix(tmp_path, monkeypatch):
    """五大早盘必须守住 [19:00, 次日 12:00) 赛程边界，杜绝 18:55 冻结后 18:56 开球场次越界；临场轨不受此限。"""
    from datetime import date
    from types import SimpleNamespace

    target = date(2026, 12, 13)
    # 覆盖完整边界矩阵（含 UTC Z / +00:00 / kickoff_bj 多种时间格式）
    cases = [
        ("m_185459", "2026-12-13T10:54:59Z", None, False),
        ("m_185531", "2026-12-13T10:55:31+00:00", None, False),
        ("m_185959", "2026-12-13T10:59:59Z", None, False),
        ("m_190000", "2026-12-13T11:00:00Z", None, True),
        ("m_next115959", "2026-12-14T03:59:59+00:00", None, True),
        ("m_next120000", "2026-12-14T04:00:00Z", None, False),
        ("m_bj_early", None, "2026-12-13 18:56", False),
        ("m_bj_ok", None, "2026-12-13 19:00", True),
    ]
    raw_matches = [
        {"match_id": mid, **({"kickoff_utc": ku} if ku else {}), **({"kickoff_bj": kb} if kb else {})}
        for mid, ku, kb, _ in cases
    ]
    kept, skipped = predict_daily._filter_early_kickoff_window(raw_matches, target)
    assert {m["match_id"] for m in kept} == {mid for mid, _, _, ok in cases if ok}
    assert {m["match_id"] for m in skipped} == {mid for mid, _, _, ok in cases if not ok}
    assert all("早盘窗口外" in "；".join(m["skip_reasons"]) for m in skipped)

    # 端到端链路验证：18:55:30 冻结且盘口 collected == as_of 时，早盘拦截 18:56 改期场，临场保留
    as_of = datetime(2026, 12, 13, 10, 55, 30, tzinfo=timezone.utc)  # 北京 18:55:30
    valid_odds = {"goal_line": {"closing": {"line": 2.5, "over": 1.90, "under": 1.90}}}
    valid_xi = {
        "lineup_status": "confirmed",
        "lineup_source": "lineup_snapshots",
        "home_xi": [f"h{i}" for i in range(11)],
        "away_xi": [f"a{i}" for i in range(11)],
    }
    two_matches = [
        {
            "match_id": "resched_1856", "kickoff_utc": "2026-12-13T10:56:00Z",
            "kickoff_bj": "2026-12-13 18:56", "league": "英超", "matchup": "改期A vs 改期B",
            "odds_json": valid_odds, "odds_collected_at": "2026-12-13T10:55:30Z",
            **valid_xi,
        },
        {
            "match_id": "ok_1900", "kickoff_utc": "2026-12-13T11:00:00Z",
            "kickoff_bj": "2026-12-13 19:00", "league": "英超", "matchup": "正常A vs 正常B",
            "odds_json": valid_odds, "odds_collected_at": "2026-12-13T10:55:30Z",
            **valid_xi,
        },
    ]
    seen_by_track: dict[str, list[str]] = {}
    monkeypatch.setattr(predict_daily, "load_active_deployment", lambda _: {})
    monkeypatch.setattr(predict_daily, "get_spec", lambda _: SimpleNamespace(engine="v2", feature_set="sample"))
    monkeypatch.setattr(predict_daily, "get_feature_set", lambda _: (["x"], []))
    monkeypatch.setattr(predict_daily, "load_v2_history_state", lambda _: {})
    monkeypatch.setattr(predict_daily, "_discover_v2_sales_day_matches", lambda *a, **kw: two_matches)
    monkeypatch.setattr(predict_daily, "resolve_deployed_package", lambda *a, **kw: {"meta": {}})
    monkeypatch.setattr(predict_daily, "_resolved_predictor", lambda _: SimpleNamespace())
    for track_name in ("early", "live"):
        monkeypatch.setattr(predict_daily, "_select_track_deployment", lambda *_, t=track_name: ({"prod": "pkg"}, t, None))

        def _capture_playable(playable, *_a, t=track_name, **_kw):
            seen_by_track[t] = [str(m["match_id"]) for m in playable]
            raise RuntimeError("stop_after_gate")

        monkeypatch.setattr(predict_daily, "build_v2_prematch_rows", _capture_playable)
        try:
            predict_daily.run_daily_v2(target, db_path=tmp_path / "unused.sqlite3", as_of_utc=as_of, track=track_name)
        except RuntimeError as exc:
            assert "stop_after_gate" in str(exc)
    assert seen_by_track["early"] == ["ok_1900"]
    assert seen_by_track["live"] == ["resched_1856", "ok_1900"]


def test_card_drift_breaker_150min_maturity_and_scope_invariants(tmp_path):
    """联赛发牌漂移必须严守 150 分钟成熟门禁，且硬熔断仅拦截强上漂联赛的牌盘小牌。"""
    from core.common import FIVEDOLLAR_LEAGUES

    db_clean = tmp_path / "drift_clean.sqlite3"
    db_dirty = tmp_path / "drift_dirty.sqlite3"
    as_of = datetime(2026, 12, 13, 18, 0, tzinfo=timezone.utc)
    epl_id = int(FIVEDOLLAR_LEAGUES["英超"])
    bun_id = int(FIVEDOLLAR_LEAGUES["德甲"])
    card_quote = json.dumps({"card_line": {"closing": {"line": 4.0, "over": 1.90, "under": 1.90}}})
    second_yellow_ev = json.dumps([
        {"team": "home", "type": "yellow", "player_id": "p1", "minute": 20},
        {"team": "home", "type": "yellow", "player_id": "p1", "minute": 60},
        {"team": "home", "type": "red", "player_id": "p1", "minute": 60, "card_subtype": "second_yellow"},
    ])

    def _seed(db_file: Path, with_unmature: bool) -> None:
        with sqlite3.connect(db_file) as conn:
            conn.executescript("""
                CREATE TABLE fixtures (
                    fixture_id INTEGER PRIMARY KEY, league_id INTEGER, kickoff_utc TEXT,
                    season TEXT, status TEXT, home_yellows INTEGER, away_yellows INTEGER,
                    home_reds INTEGER, away_reds INTEGER
                );
                CREATE TABLE fixture_odds_multi (
                    fixture_id INTEGER, bookmaker TEXT, odds_json TEXT
                );
                CREATE TABLE fixture_events (
                    fixture_id INTEGER PRIMARY KEY, events_json TEXT
                );
            """)
            fid = 1000
            for i in range(60):
                ko = (as_of - timedelta(days=90 - i)).isoformat()
                # 英超持续高牌（含两黄变红：2 黄 + 1 红按 Bet365 计 3 牌，加客队 3 黄 = 6 牌 > 盘口 4.0）
                fid += 1
                conn.execute(
                    "INSERT INTO fixtures VALUES (?,?,?,?,?,?,?,?,?)",
                    (fid, epl_id, ko, "26/27", "finished", 2, 3, 1, 0),
                )
                conn.execute("INSERT INTO fixture_odds_multi VALUES (?,?,?)", (fid, "bet365", card_quote))
                conn.execute("INSERT INTO fixture_events VALUES (?,?)", (fid, second_yellow_ev))
                # 德甲平稳偏低（3 牌 <= 盘口 4.0）
                fid += 1
                conn.execute(
                    "INSERT INTO fixtures VALUES (?,?,?,?,?,?,?,?,?)",
                    (fid, bun_id, ko, "26/27", "finished", 1, 2, 0, 0),
                )
                conn.execute("INSERT INTO fixture_odds_multi VALUES (?,?,?)", (fid, "bet365", card_quote))
            if with_unmature:
                # 注入 80 场“刚开球 149 分钟（差 1 分钟未成熟）”与未来暴牌（20 张牌）德甲记录，严禁泄漏！
                for j in range(40):
                    for delta_min in (-149, 60):
                        fid += 1
                        ko = (as_of + timedelta(minutes=delta_min)).isoformat().replace("+00:00", "Z")
                        conn.execute(
                            "INSERT INTO fixtures VALUES (?,?,?,?,?,?,?,?,?)",
                            (fid, bun_id, ko, "26/27", "finished", 10, 10, 0, 0),
                        )
                        conn.execute("INSERT INTO fixture_odds_multi VALUES (?,?,?)", (fid, "bet365", card_quote))

    _seed(db_clean, with_unmature=False)
    _seed(db_dirty, with_unmature=True)

    deltas_clean = predict_daily._load_league_card_drift(db_clean, as_of=as_of)
    deltas_dirty = predict_daily._load_league_card_drift(db_dirty, as_of=as_of)
    # 1) 150 分钟成熟门禁与 Z/+00:00 混排零泄漏不变量
    assert deltas_clean["英超"] > 0.06
    assert deltas_clean["德甲"] < 0.0
    assert abs(deltas_clean["德甲"] - deltas_dirty["德甲"]) < 1e-12
    assert abs(deltas_clean["英超"] - deltas_dirty["英超"]) < 1e-12

    # 2) 全玩法作用范围与双轨（early / live）一致不变量
    candidates = pd.DataFrame([
        {"match_id": 1, "league": "英超", "mcat": "card", "market_key": "card_line", "market": "全场大小牌", "side_tag": "under"},
        {"match_id": 2, "league": "英超", "mcat": "card", "market_key": "home_card_ft", "market": "全场主队牌*", "side_tag": "under"},
        {"match_id": 3, "league": "英超", "mcat": "card", "market_key": "away_card_ft", "market": "全场客队牌*", "side_tag": "under"},
        {"match_id": 4, "league": "英超", "mcat": "card", "market_key": "card_line", "market": "全场大小牌", "side_tag": "over"},
        {"match_id": 5, "league": "英超", "mcat": "card", "market_key": "card_asian", "market": "全场让牌", "side_tag": "home"},
        {"match_id": 6, "league": "英超", "mcat": "corner", "market_key": "corner_line", "market": "全场大小角", "side_tag": "under"},
        {"match_id": 7, "league": "英超", "mcat": "goal", "market_key": "goal_line", "market": "全场大小球", "side_tag": "under"},
        {"match_id": 8, "league": "德甲", "mcat": "card", "market_key": "card_line", "market": "全场大小牌", "side_tag": "under"},
    ])
    annotated = predict_daily._annotate_card_drift_columns(
        candidates, league_deltas=deltas_clean, threshold=0.06,
    )
    assert annotated.loc[0, "card_drift_breaker_status"].startswith("已熔断(delta=")
    assert ">+0.060,跳过小牌" in annotated.loc[0, "card_drift_breaker_status"]
    assert "强上漂硬熔断跳过小牌" in annotated.loc[0, "card_drift_breaker_reason"]
    assert annotated.loc[3, "card_drift_breaker_status"] == "不适用(非小牌)"
    assert annotated.loc[4, "card_drift_breaker_status"] == "不适用(非小牌)"
    assert annotated.loc[7, "card_drift_breaker_status"].startswith("未触发(delta=")

    for track_name in ("early", "live"):
        kept, blocked = predict_daily._apply_card_drift_breaker(
            annotated, league_deltas=deltas_clean, active={"card_drift_breaker_threshold": 0.06}, track_name=track_name,
        )
        assert blocked["match_id"].tolist() == [1, 2, 3]
        assert kept["match_id"].tolist() == [4, 5, 6, 7, 8]

    # 3) threshold=None 关闭时零侵入放行，私有快照仍保留 delta 与“已关闭”状态
    off_annotated = predict_daily._annotate_card_drift_columns(
        candidates.iloc[[0]], league_deltas=deltas_clean, threshold=None,
    )
    assert off_annotated.loc[0, "card_drift_breaker_status"].startswith("已关闭(delta=")
    kept_off, blocked_off = predict_daily._apply_card_drift_breaker(
        off_annotated, league_deltas=deltas_clean, active={"card_drift_breaker_threshold": None}, track_name="early",
    )
    assert len(kept_off) == 1 and blocked_off.empty


def test_card_drift_breaker_end_to_end_private_csv_and_public_feed_isolation(tmp_path, monkeypatch):
    """端到端核验早盘/临场双轨熔断、私有快照自解释留档及魔搭公开 JSON 零泄漏。"""
    from datetime import date
    from types import SimpleNamespace
    from app import publish_to_modelscope as pub

    target = date(2026, 12, 13)
    as_of = datetime(2026, 12, 13, 10, 55, tzinfo=timezone.utc)
    valid_odds = {"card_line": {"closing": {"line": 4.5, "over": 1.90, "under": 1.90}}}
    valid_xi = {
        "lineup_status": "confirmed", "lineup_source": "lineup_snapshots",
        "home_xi": [f"h{i}" for i in range(11)], "away_xi": [f"a{i}" for i in range(11)],
    }
    matches = [
        {
            "match_id": "m_epl", "fixture_id": "m_epl", "kickoff_utc": "2026-12-13T15:00:00Z",
            "kickoff_bj": "2026-12-13 23:00", "league": "英超", "home": "阿森纳", "away": "切尔西",
            "matchup": "阿森纳 vs 切尔西", "odds_json": valid_odds,
            "odds_collected_at": "2026-12-13T10:50:00Z", "odds_source": "bet365",
            "snapshot_id": "snap1", **valid_xi,
        },
        {
            "match_id": "m_bun", "fixture_id": "m_bun", "kickoff_utc": "2026-12-13T16:30:00Z",
            "kickoff_bj": "2026-12-14 00:30", "league": "德甲", "home": "拜仁", "away": "多特",
            "matchup": "拜仁 vs 多特", "odds_json": valid_odds,
            "odds_collected_at": "2026-12-13T10:50:00Z", "odds_source": "bet365",
            "snapshot_id": "snap2", **valid_xi,
        },
    ]

    def _fake_rows(*_a, **_kw):
        rows = []
        for mid, lg, h, a in (("m_epl", "英超", "阿森纳", "切尔西"), ("m_bun", "德甲", "拜仁", "多特")):
            for side, opt, sc in (("under", "小", 1.95), ("over", "大", 0.20)):
                rows.append({
                    "match_id": mid, "fixture_id": mid, "pair_id": f"{mid}_card_line",
                    "league": lg, "home_team": h, "away_team": a, "matchup": f"{h} vs {a}",
                    "kickoff_utc": "2026-12-13T15:00:00+00:00" if mid == "m_epl" else "2026-12-13T16:30:00+00:00",
                    "mcat": "card", "kind": "total", "is_half": 0, "is_star": 0,
                    "pool_tag": "Real_Asian", "market_key": "card_line", "market": "全场大小牌",
                    "referee_valid": "1",
                    "side_tag": side, "option": opt, "line": 4.5, "cur_line": 4.5,
                    "hk_odds": 0.90, "hk": 0.90, "team_played_min": 15, "x": sc,
                })
        return pd.DataFrame(rows)

    class FakePredictor:
        def predict_batch(self, frame, return_bundle=False):
            arr = frame["x"].to_numpy(dtype=float)
            if return_bundle:
                return {"score_policy": arr, "score_raw_odd": arr}, {"elapsed_ms": 1.0}
            return arr, {"elapsed_ms": 1.0}

    monkeypatch.setattr(predict_daily, "load_active_deployment", lambda _: {})
    monkeypatch.setattr(predict_daily, "get_spec", lambda _: SimpleNamespace(engine="v2", feature_set="sample"))
    monkeypatch.setattr(predict_daily, "get_feature_set", lambda _: (["x"], []))
    monkeypatch.setattr(predict_daily, "load_v2_history_state", lambda _: {})
    monkeypatch.setattr(predict_daily, "_discover_v2_sales_day_matches", lambda *a, **kw: matches)
    monkeypatch.setattr(predict_daily, "resolve_deployed_package", lambda *a, **kw: {"meta": {}})
    monkeypatch.setattr(predict_daily, "_resolved_predictor", lambda _: FakePredictor())
    monkeypatch.setattr(predict_daily, "build_v2_prematch_rows", _fake_rows)
    monkeypatch.setattr(predict_daily, "_load_league_card_drift", lambda *a, **kw: {"英超": 0.0812, "德甲": -0.0123})
    monkeypatch.setattr(predict_daily, "_apply_live_steam_veto", lambda df, **kw: (df, df.iloc[0:0].copy()))
    monkeypatch.setattr(predict_daily, "_apply_board_fields", lambda *a, **kw: None)
    monkeypatch.setattr(predict_daily, "attach_peer_bookmaker_quotes", lambda df, *a, **kw: df.assign(
        crown_line=None, crown_hk=None, crown_quote_text="", crown_quote_time_status="",
        pinnacle_line=None, pinnacle_hk=None, pinnacle_quote_text="", pinnacle_quote_time_status="",
        breakeven_hint="",
    ))

    for track_name in ("early", "live"):
        active_cfg = {
            "prod": "big5.closing_proxy_early.multi.v33_clean-v3.3.0",
            "pool": "all_20", "min_hk": 0.76, "min_season_round": 5,
            "max_picks_per_match": 1, "daily_watchlist_top_n": 0,
            "card_drift_breaker_threshold": 0.06,
            "thresholds": {"reference": 1.6, "regular": 1.8, "high_confidence": 2.0, "super_signal": 2.2},
        }
        monkeypatch.setattr(predict_daily, "_select_track_deployment", lambda *_, cfg=active_cfg, t=track_name: (cfg, t, None))
        csv_path = tmp_path / f"{track_name}_2026-12-13.csv"
        out = predict_daily.run_daily_v2(
            target, db_path=tmp_path / "unused.sqlite3", as_of_utc=as_of,
            track=track_name, no_report=True, csv_out=csv_path,
        )
        # 1) 英超强上漂小牌在早盘与临场均被熔断，德甲正常小牌放行
        assert out["match_id"].tolist() == ["m_bun"]
        assert float(out.iloc[0]["league_card_drift_delta"]) == -0.0123
        assert "未触发(delta=-0.0123<=+0.060)" == str(out.iloc[0]["card_drift_breaker_status"])
        # 2) 私有全量打分快照完整保留被熔断的英超小牌与自解释原因，便于 2026-12-20 复盘
        scores_df = pd.read_csv(csv_path.with_name(f"{csv_path.stem}_scores.csv"), encoding="utf-8-sig")
        assert {"referee_valid", "card_ref_blocked"}.issubset(scores_df.columns)
        epl_under = scores_df.loc[(scores_df["match_id"] == "m_epl") & (scores_df["side_tag"] == "under")].iloc[0]
        assert (str(epl_under["referee_valid"]), str(epl_under["card_ref_blocked"])) == ("1", "0")
        assert abs(float(epl_under["league_card_drift_delta"]) - 0.0812) < 1e-6
        assert "已熔断(delta=+0.0812>+0.060,跳过小牌)" == str(epl_under["card_drift_breaker_status"])
        assert "强上漂硬熔断跳过小牌" in str(epl_under["card_drift_breaker_reason"])
        # 3) 魔搭公开白名单绝不泄漏任何私有发牌漂移字段
        picks_rows = pd.read_csv(csv_path, encoding="utf-8-sig").to_dict(orient="records")
        public_pick, _, _ = pub.project_pick(picks_rows[0], target, track_name, "big5")
        assert public_pick is not None
        for private_col in ("league_card_drift_delta", "card_drift_breaker_status", "card_drift_breaker_reason"):
            assert private_col not in public_pick
