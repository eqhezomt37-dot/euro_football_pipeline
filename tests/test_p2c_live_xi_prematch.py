import json
import sqlite3
from contextlib import closing
from datetime import date, datetime, timezone

import joblib
import pandas as pd
import pytest
import requests

from ingest import sync_presnap as sync_mod
from model.features import v2_prematch as prematch
from model.features.history_buffer import HistoryEventBuffer
from model.features.v2_schedule_reader import discover_sales_day_matches


LEAGUE = "英超"
HOME = "Team A"
AWAY = "Team B"
KICKOFF = "2025-08-02T16:00:00Z"
AS_OF = datetime(2025, 8, 2, 15, tzinfo=timezone.utc)
ODDS = {"asian_handicap": {"closing": {"line": -0.25, "home": 1.95, "away": 1.95}}}
HOME_XI = [f"h{i}" for i in range(11)]
AWAY_XI = [f"a{i}" for i in range(11)]


@pytest.fixture
def prematch_db(tmp_path):
    db = tmp_path / "prematch.sqlite"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.executescript("""
            CREATE TABLE fixtures (fixture_id INTEGER, league_id INTEGER, kickoff_utc TEXT, season TEXT,
                status TEXT, home_id INTEGER, home_team TEXT, away_id INTEGER, away_team TEXT,
                home_goals INTEGER, away_goals INTEGER, home_corners INTEGER, away_corners INTEGER,
                home_yellows INTEGER, away_yellows INTEGER, home_reds INTEGER, away_reds INTEGER);
            CREATE TABLE fixture_events (fixture_id INTEGER, events_json TEXT);
            CREATE TABLE tm_clubs (tm_club_id TEXT, club_name TEXT, leagues TEXT);
            CREATE TABLE tm_player_absences_history (tm_player_id TEXT, absence_type TEXT,
                from_date TEXT, until_date TEXT);
            CREATE TABLE lineup_snapshots (id INTEGER, source TEXT, league TEXT, fixture_id TEXT,
                kickoff_utc TEXT, collected_at TEXT, payload TEXT);
            CREATE TABLE odds_snapshots (id INTEGER, source TEXT, league TEXT, fixture_id TEXT,
                kickoff_utc TEXT, home_team TEXT, away_team TEXT, collected_at TEXT, odds_json TEXT);
        """)
        conn.execute("INSERT INTO odds_snapshots VALUES (1,'5Dollar',?,'100',?,?,?,?,?)",
                     (LEAGUE, KICKOFF, HOME, AWAY, AS_OF.isoformat(), json.dumps(ODDS)))
    return db


def _build_home_row(db, monkeypatch, match, checkpoint):
    # 隔离无关的完赛脊柱和裁判状态，实际执行线上 checkpoint、阵容和盘口计算。
    finished = pd.DataFrame([{
        "fixture_id": 1, "status": "finished", "season": "2024-25",
        "kickoff_utc": "2025-05-01T16:00:00Z",
    }])
    monkeypatch.setattr(prematch, "build_match_spine", lambda **_: finished)
    monkeypatch.setattr(prematch, "compute_match_referee_features", lambda *a, **k: pd.DataFrame({"fixture_id": []}))
    monkeypatch.setattr(prematch, "build_multi_season_state", lambda *a, **k: pd.DataFrame({"fixture_id": []}))
    monkeypatch.setattr(prematch, "FIFA_CSV", db.with_name("absent.csv"))
    path = db.with_name("checkpoint.joblib")
    joblib.dump(checkpoint, path)
    rows = prematch.build_v2_prematch_rows(
        [match], db_path=db, ckpt_path=path, as_of_utc=AS_OF, track="live",
        feature_version="v3", use_context_cache=False,
    )
    return rows.loc[rows["market_key"].eq("asian_handicap") & rows["side_tag"].eq("home")].iloc[0]


@pytest.mark.parametrize("confirmed, with_players, status", [
    (True, True, "confirmed"),
    (False, True, "predicted"),
    (False, False, "formation_only"),
])
def test_discovery_keeps_xi_pairs_and_reports_lineup_status(prematch_db, confirmed, with_players, status):
    payload = {"home_team": {"name": HOME}, "away_team": {"name": AWAY}}
    for side, players in (("home", HOME_XI), ("away", AWAY_XI)):
        payload[side] = {
            "formation": "4-3-3", "confirmed": confirmed,
            "starters": [{"player_id": pid, "position_id": 11 if i == 0 else 1}
                         for i, pid in enumerate(players)] if with_players else [],
        }
    with closing(sqlite3.connect(prematch_db)) as conn, conn:
        conn.execute("INSERT INTO lineup_snapshots VALUES (1,'PitchAPI',?,'100',?,?,?)",
                     (LEAGUE, KICKOFF, AS_OF.isoformat(), json.dumps(payload)))
    state = {"odds_rows": [], "match_by_id": {}, "max_round_by_league": {},
             "player_stats_hist": set(HOME_XI + AWAY_XI)}
    match, = discover_sales_day_matches(date(2025, 8, 2), state, db_path=prematch_db, as_of_utc=AS_OF)
    assert match["lineup_status"] == status
    for side, players in (("home", HOME_XI), ("away", AWAY_XI)):
        expected_xi = [(pid, i == 0) for i, pid in enumerate(players)] if with_players else None
        assert match[f"{side}_xi"] == expected_xi
    assert (match["home_gk"], match["away_gk"]) == (("h0", "a0") if with_players else ("", ""))
    passed, skipped = prematch.evaluate_match_preflight_gate([match], as_of_utc=AS_OF, track="live")
    assert len(passed) == int(with_players)
    assert len(skipped) == int(not with_players)


@pytest.fixture
def espn_summary():
    return {
        "gameInfo": {"officials": [{"fullName": "Michael Oliver"}]},
        "rosters": [
            {
                "homeAway": "home", "formation": "3-4-2-1", "team": {"id": "1"},
                "roster": [
                    {"starter": True, "jersey": str(i + 1), "formationPlace": "1" if i == 0 else str(i + 1),
                     "athlete": {"id": pid, "displayName": f"H{i}"},
                     "position": {"abbreviation": "G" if i == 0 else "M"}}
                    for i, pid in enumerate(HOME_XI)
                ],
            },
            {
                "homeAway": "away", "formation": "4-4-2", "team": {"id": "2"},
                "roster": [
                    {"starter": True, "jersey": str(i + 1), "formationPlace": "1" if i == 0 else str(i + 1),
                     "athlete": {"id": pid, "displayName": f"A{i}"},
                     "position": {"abbreviation": "G" if i == 0 else "M"}}
                    for i, pid in enumerate(AWAY_XI)
                ],
            },
        ]
    }


@pytest.mark.parametrize("pitch_confirmed", [False, True])
def test_espn_confirmed_lineup_beats_pitchapi_predicted_and_official(prematch_db, espn_summary, pitch_confirmed):
    """ESPN 官方首发优先，且直接命中原生 athlete.id 并回填主裁。"""
    espn_payload = sync_mod._parse_espn_lineup_payload(
        "9001", {"id": "1", "name": HOME}, {"id": "2", "name": AWAY}, espn_summary,
    )
    assert espn_payload is not None and espn_payload["home"]["formation"] == "3-4-2-1"

    pitch_pred = {
        "home_team": {"name": HOME}, "away_team": {"name": AWAY},
        "home": {"formation": "4-2-3-1", "confirmed": pitch_confirmed,
                 "starters": [{"player_id": f"p{i}", "position_id": 11 if i == 0 else 1} for i in range(11)]},
        "away": {"formation": "4-3-3", "confirmed": pitch_confirmed,
                 "starters": [{"player_id": f"q{i}", "position_id": 11 if i == 0 else 1} for i in range(11)]},
    }
    with closing(sqlite3.connect(prematch_db)) as conn, conn:
        # 即使 PitchAPI 预测快照采集时间更晚，仍必须优先选用 ESPN 官方首发。
        conn.execute("INSERT INTO lineup_snapshots VALUES (1,'ESPN',?,'9001',?,?,?)",
                     (LEAGUE, KICKOFF, "2025-08-02T14:50:00+00:00", json.dumps(espn_payload)))
        conn.execute("INSERT INTO lineup_snapshots VALUES (2,'PitchAPI',?,'100',?,?,?)",
                     (LEAGUE, KICKOFF, AS_OF.isoformat(), json.dumps(pitch_pred)))

    state = {"odds_rows": [], "match_by_id": {}, "max_round_by_league": {},
             "player_stats_hist": set(HOME_XI + AWAY_XI)}
    match, = discover_sales_day_matches(date(2025, 8, 2), state, db_path=prematch_db, as_of_utc=AS_OF)
    assert match["lineup_status"] == "confirmed"
    assert match["home_formation"] == "3-4-2-1"
    assert match["lineup_source"].startswith("ESPN快照#1(")
    assert match["home_gk"] == "h0" and match["away_gk"] == "a0"
    assert match["ref_name"] == "Michael Oliver"


@pytest.mark.parametrize("now_text, dates, failed_endpoint", [
    ("2025-08-03T00:00:00+00:00", ["20250803"], None),
    ("2025-08-02T23:20:00+00:00", ["20250802", "20250803"], None),
    ("2025-08-02T23:20:00+00:00", ["20250802", "20250803"], "20250802"),
    ("2025-08-02T23:20:00+00:00", ["20250802", "20250803"], "9001"),
    ("2025-08-03T00:00:00+00:00", ["20250803"], "recover"),
    ("2025-08-03T00:00:00+00:00", ["20250803"], "kickoff"),
    ("2025-08-03T00:00:00+00:00", ["20250803"], "400"),
])
def test_espn_single_day_fetch_to_live_reader(monkeypatch, tmp_path, espn_summary, now_text, dates, failed_endpoint):
    now = datetime.fromisoformat(now_text)
    kickoff = "2025-08-03T00:10Z"
    competitors = [
        {"homeAway": "home", "team": {"id": "1", "displayName": "Everton"}},
        {"homeAway": "away", "team": {"id": "2", "displayName": "Fulham"}},
    ]
    event = {"id": "9001", "date": kickoff, "competitions": [{"competitors": competitors}]}
    requests_made = []

    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz):
            return now.astimezone(tz)

    def get(url, *, params, **kwargs):
        nonlocal now
        key = params.get("dates") or params["event"]
        requests_made.append(key)
        if key == "9001" and failed_endpoint in ("recover", "kickoff"):
            if requests_made.count(key) == 1:
                raise requests.ReadTimeout()
            if failed_endpoint == "kickoff":
                # 首次超时后补抓成功，但响应抵达时已开球，严禁入库。
                now = datetime.fromisoformat(kickoff.replace("Z", "+00:00"))
        response = requests.Response()
        response.url = url
        response.status_code = 503 if key == failed_endpoint else 200
        if key == "9001" and failed_endpoint == "400":
            response.status_code = 400
        data = {"events": [event, dict(event, id="late", date="2025-08-03T04:00Z")]} if "dates" in params else espn_summary
        response._content = json.dumps(data).encode()
        return response

    monkeypatch.setattr(sync_mod, "datetime", FrozenDateTime)
    monkeypatch.setattr(sync_mod, "ESPN_LEAGUES", {LEAGUE: "eng.1"})
    monkeypatch.setattr(sync_mod, "thread_session_get", get)
    rows, warnings = sync_mod._fetch_espn_lineups_data()
    expected = [*dates, "9001"]
    if failed_endpoint in expected:
        index = expected.index(failed_endpoint)
        expected[index:index] = [failed_endpoint] * 2
    elif failed_endpoint in ("recover", "kickoff"):
        expected.append("9001")
    assert requests_made == expected
    if failed_endpoint == "400":
        assert not rows and len(warnings) == 1 and "HTTP 400" in warnings[0]
        return
    if failed_endpoint == "kickoff":
        assert not rows and not warnings
        return
    if failed_endpoint in expected:
        assert len(warnings) == 1 and failed_endpoint in warnings[0] and "HTTP 503" in warnings[0]
    else:
        assert not warnings
    if failed_endpoint == "9001":
        assert rows == []
        return

    row, = rows
    db = tmp_path / "espn.sqlite3"
    with closing(sqlite3.connect(db)) as conn, conn:
        sync_mod._write_lineups_data(conn, [row])
        conn.execute("""CREATE TABLE upcoming_fixtures (league, fixture_id, kickoff_utc, home_team, away_team)""")
        conn.execute("INSERT INTO upcoming_fixtures VALUES (?,?,?,?,?)",
                     (LEAGUE, "100", "2025-08-03T08:10:00+08:00", "埃弗顿", "富勒姆"))
    state = {"odds_rows": [], "match_by_id": {}, "max_round_by_league": {}}
    match, = discover_sales_day_matches(date(2025, 8, 2), state, db_path=db, as_of_utc=now)
    assert match["lineup_status"] == "confirmed" and match["lineup_source"].startswith("ESPN快照#")
    assert [pid for pid, _ in match["home_xi"]] == HOME_XI
    assert [pid for pid, _ in match["away_xi"]] == AWAY_XI


def test_espn_rejects_duplicate_starter_and_wrong_roster_team(espn_summary):
    home, away = {"id": "1", "name": HOME}, {"id": "2", "name": AWAY}
    roster = espn_summary["rosters"][0]
    athlete = roster["roster"][0]["athlete"]
    original_id = athlete["id"]
    athlete["id"] = roster["roster"][1]["athlete"]["id"]
    assert sync_mod._parse_espn_lineup_payload("9001", home, away, espn_summary) is None
    athlete["id"] = original_id
    roster["team"]["id"] = "2"
    assert sync_mod._parse_espn_lineup_payload("9001", home, away, espn_summary) is None


def _live_match():
    return {
        "match_id": "m1", "league": LEAGUE, "home": HOME, "away": AWAY,
        "kickoff_utc": KICKOFF, "odds_collected_at": AS_OF.isoformat(), "odds_json": ODDS,
        "lineup_status": "confirmed",
        "home_xi": [("new-gk", True)] + [(pid, False) for pid in HOME_XI[1:]],
        "away_xi": [(pid, i == 0) for i, pid in enumerate(AWAY_XI)],
    }


def test_tuple_xi_uses_player_history_and_inferred_goalkeepers(prematch_db, monkeypatch):
    checkpoint = {
        "team_recent_xi": {(LEAGUE, HOME): [set(HOME_XI)], (LEAGUE, AWAY): [set(AWAY_XI)]},
        "team_last_gk": {(LEAGUE, HOME): "h0", (LEAGUE, AWAY): "a0"},
        "player_hist_stats": {"h1": [(2.0, 0.5)], "a1": [(0.5, 0.1)]},
    }
    row = _build_home_row(prematch_db, monkeypatch, _live_match(), checkpoint)
    assert row["has_live_xi_mask"] == 1.0
    assert row["live_xi_overlap_dir"] == pytest.approx(-1 / 11)
    assert row["live_xi_mins_share_dir"] == pytest.approx(-1 / 11)
    assert row["live_unexpected_out_dir"] == 1.0
    assert row["live_unexpected_in_dir"] == 1.0
    assert row["live_gk_chg_dir"] == 1.0
    assert row["live_xi_foul_dir"] == pytest.approx(1.5)
    assert row["live_xi_cards_dir"] == pytest.approx(0.4)


def test_gate_counts_unique_player_ids_across_pair_and_string_inputs():
    match = _live_match()
    # 同一 ID 的门将标记不同，也只算一名球员。
    match["home_xi"] = [("h1", True)] + [(pid, False) for pid in HOME_XI[1:]]
    match["away_xi"] = AWAY_XI
    passed, skipped = prematch.evaluate_match_preflight_gate([match], as_of_utc=AS_OF, track="live")
    assert not passed and len(skipped) == 1


def test_normalization_accepts_list_pairs_and_prefers_explicit_goalkeeper():
    players = [["p1", True], ("p1", False), "p2", (None, True)]
    assert prematch._normalize_xi_input(players, " p2 ") == (["p1", "p1", "p2"], "p2")
    assert prematch._normalize_xi_input(players) == (["p1", "p1", "p2"], "p1")
    assert prematch._normalize_xi_input(["p2"]) == (["p2"], "")


def test_rollover_archives_core_after_flushing_mature_xi(prematch_db, monkeypatch):
    buffer = HistoryEventBuffer()
    payload = {
        "league": LEAGUE, "season_norm": "2024-25", "norm_home": HOME, "norm_away": AWAY,
        "ev11": {"has_ev11": 0.0}, "raw_act": dict.fromkeys(("h_g", "h_c", "h_k", "a_g", "a_c", "a_k")),
        "pitch_ex": None, "coach_ids": {"home": None, "away": None}, "mkt_updates": [],
        "xi": {"home": {"starters": ["h1", "h1"], "gk": "", "formation": ""}},
    }
    buffer.push("mature", "2025-06-01T16:00:00Z", payload)
    checkpoint = {
        "history_buffer": buffer.export_state(), "last_season_by_lg": {LEAGUE: "2024-25"},
        "team_season_xi_counts": {
            (LEAGUE, "2024-25", HOME): {"h1": 7, "below-threshold": 7},
            (LEAGUE, "2024-25", AWAY): {"a1": 7},
        },
        "team_prev_core_xi": {(LEAGUE, HOME): {"old-home"}, (LEAGUE, AWAY): {"old-away"}},
    }
    row = _build_home_row(prematch_db, monkeypatch, _live_match(), checkpoint)
    # 主队名单随第八次首发更新，客队沿用已有名单及无近期阵容时的回退系数。
    assert row["continuity_w_dir"] == pytest.approx(0.35 - 0.35 * 0.65)
    state = prematch._restore_and_flush_state(checkpoint, AS_OF.isoformat())
    assert state["team_season_xi_counts"][(LEAGUE, "2024-25", HOME)]["h1"] == 8
    assert checkpoint["team_season_xi_counts"][(LEAGUE, "2024-25", HOME)]["h1"] == 7


@pytest.mark.parametrize("watermark", ["2025-08-02T15:00:01Z", "2025-08-02T15:00:00.000000001Z"])
def test_restore_rejects_checkpoint_with_future_watermark(watermark):
    buffer = HistoryEventBuffer()
    buffer.push("already-applied", "2025-08-02T12:30:00Z", {})
    assert buffer.drain_ready(watermark)
    with pytest.raises(ValueError, match="watermark"):
        prematch._restore_and_flush_state({"history_buffer": buffer.export_state()}, AS_OF.isoformat())


@pytest.mark.parametrize("history", [{}, {"watermark": None}, {"watermark": "2025-08-02T23:00:00+08:00"}])
def test_restore_accepts_missing_or_equal_watermark(history):
    prematch._restore_and_flush_state({"history_buffer": history}, AS_OF.isoformat())


def test_tm_absences_loads_all_teams_across_multiple_fetched_at_timestamps(tmp_path):
    """同一 snapshot_date 下不同球队 fetched_at 时间戳不同，必须全部读取而非只留 MAX(fetched_at)。"""
    db = tmp_path / "abs.sqlite"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(
            "CREATE TABLE tm_absences_snapshot (snapshot_date TEXT, fetched_at TEXT, "
            "tm_player_id TEXT, absence_type TEXT, until_date TEXT)"
        )
        conn.executemany(
            "INSERT INTO tm_absences_snapshot VALUES (?,?,?,?,?)",
            [
                ("2025-08-02", "2025-08-02T08:00:01+00:00", "p1", "injury", "2025-08-20"),
                ("2025-08-02", "2025-08-02T08:05:12+00:00", "p2", "suspension", "2025-08-10"),
                ("2025-08-02", "2025-08-02T16:00:00+00:00", "p_future", "injury", "2025-08-20"),
            ],
        )
        res = prematch._load_tm_absences(conn.cursor(), "v3", AS_OF)
    assert "p1" in res and "p2" in res and "p_future" not in res


def test_predicted_live_xi_is_consumed_by_feature_builder_and_espn_trusts_raw_id(prematch_db, monkeypatch):
    """临场降级预测首发必须保留 10 维特征而非静默清零；ESPN 原生 athlete.id 无需旧 CSV 即可放行。"""
    pred_match = dict(_live_match(), lineup_status="predicted")
    checkpoint = {
        "team_recent_xi": {(LEAGUE, HOME): [set(HOME_XI)], (LEAGUE, AWAY): [set(AWAY_XI)]},
        "team_last_gk": {(LEAGUE, HOME): "h0", (LEAGUE, AWAY): "a0"},
        "player_hist_stats": {"h1": [(2.0, 0.5)], "a1": [(0.5, 0.1)]},
    }
    row = _build_home_row(prematch_db, monkeypatch, pred_match, checkpoint)
    assert row["has_live_xi_mask"] == 1.0
    assert row["live_gk_chg_dir"] == 1.0

    # 验证 ESPN 快照在 player_stats_hist 为空（升班马/新赛季）时依然能完整保留 11 人首发。
    espn_payload = {
        "home_team": {"name": HOME}, "away_team": {"name": AWAY},
        "home": {"formation": "4-3-3", "confirmed": True,
                 "starters": [{"player_id": f"espn_h{i}", "position_id": 11 if i == 0 else 1} for i in range(11)]},
        "away": {"formation": "4-4-2", "confirmed": True,
                 "starters": [{"player_id": f"espn_a{i}", "position_id": 11 if i == 0 else 1} for i in range(11)]},
    }
    with closing(sqlite3.connect(prematch_db)) as conn, conn:
        conn.execute("INSERT INTO lineup_snapshots VALUES (9,'ESPN',?,'999',?,?,?)",
                     (LEAGUE, KICKOFF, AS_OF.isoformat(), json.dumps(espn_payload)))
    empty_state = {"odds_rows": [], "match_by_id": {}, "max_round_by_league": {}, "player_stats_hist": {}}
    match, = discover_sales_day_matches(date(2025, 8, 2), empty_state, db_path=prematch_db, as_of_utc=AS_OF)
    assert match["lineup_status"] == "confirmed"
    assert len(match["home_xi"]) == 11 and match["home_gk"] == "espn_h0"


def test_espn_random_retry_schedule_enforces_kickoff_cutoff_property(monkeypatch, espn_summary):
    """随机超时、5xx 重试顺序与响应时间漂移下，只要最终抵达时间 >= 开球时刻，绝不能作为赛前阵容入库。"""
    from datetime import timedelta
    import random

    rng = random.Random(20261213)
    kickoff_dt = datetime(2025, 8, 3, 0, 10, 0, tzinfo=timezone.utc)
    kickoff_str = "2025-08-03T00:10Z"
    competitors = [
        {"homeAway": "home", "team": {"id": "1", "displayName": "Everton"}},
        {"homeAway": "away", "team": {"id": "2", "displayName": "Fulham"}},
    ]
    event = {"id": "9001", "date": kickoff_str, "competitions": [{"competitors": competitors}]}

    # 覆盖边界与随机故障序列：(失败前缀列表, 最终成功相对开球秒数[负数=开球前, >=0=已开球])
    trials = [
        (["timeout"], -1),
        (["timeout"], 0),
        (["503"], 0),
        (["503", "timeout"], 1),
        (["timeout", "503"], -5),
        (["503", "503", "503"], -30),  # 超过重试上限
    ]
    for _ in range(8):
        n_fail = rng.randint(0, 2)
        fails = [rng.choice(["timeout", "503", "502"]) for _ in range(n_fail)]
        offset_sec = rng.choice([-120, -10, -1, 0, 1, 45, 300])
        trials.append((fails, offset_sec))

    for fails, offset_sec in trials:
        cur_now = kickoff_dt - timedelta(minutes=10)
        attempts = {"9001": 0}

        class FrozenDateTime(datetime):
            @classmethod
            def now(cls, tz):
                return cur_now.astimezone(tz)

        def fake_get(url, *, params, **kwargs):
            nonlocal cur_now
            if "dates" in params:
                resp = requests.Response()
                resp.url = url
                resp.status_code = 200
                resp._content = json.dumps({"events": [event]}).encode()
                return resp
            idx = attempts["9001"]
            attempts["9001"] += 1
            if idx < len(fails):
                kind = fails[idx]
                if kind == "timeout":
                    raise requests.ReadTimeout()
                resp = requests.Response()
                resp.url = url
                resp.status_code = int(kind)
                resp._content = b"{}"
                return resp
            # 模拟重试耗时后在目标时刻拿到 200 响应
            cur_now = kickoff_dt + timedelta(seconds=offset_sec)
            resp = requests.Response()
            resp.url = url
            resp.status_code = 200
            resp._content = json.dumps(espn_summary).encode()
            return resp

        monkeypatch.setattr(sync_mod, "datetime", FrozenDateTime)
        monkeypatch.setattr(sync_mod, "ESPN_LEAGUES", {LEAGUE: "eng.1"})
        monkeypatch.setattr(sync_mod, "thread_session_get", fake_get)
        rows, _warnings = sync_mod._fetch_espn_lineups_data()

        if len(fails) >= 3:
            assert rows == []
        elif offset_sec >= 0:
            # 无论之前是否超时/5xx，一旦响应抵达时间 >= 开球时刻，绝对拦截
            assert rows == []
        else:
            assert len(rows) == 1
