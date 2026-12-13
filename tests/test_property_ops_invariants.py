"""以确定性的边界生成验证生产调度、合同、采集和看板性质。"""
from contextlib import closing
import csv
from datetime import date, datetime, timedelta, timezone
from itertools import product
import json
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from app import cloud_scheduler, local_auto_refresh, predictions, publish_to_modelscope as publisher
from ingest import sync_presnap


BJT = timezone(timedelta(hours=8))
DAY = date(2026, 12, 6)


def _write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize("relation", ["same", "shift", "reverse", "swap", "cross"])
def test_s2_reference_rows_have_no_effect_on_officials(tmp_path, monkeypatch, relation):
    monkeypatch.setattr(publisher, "_live_confirm_policy", lambda: "same_category_swap")
    official = dict(match_id="42", market_key="card_line", market="全场大小牌", matchup="A vs B",
                    kickoff_utc="2026-12-06T14:00:00+00:00", side_tag="under", line="3.5",
                    hk_odds="0.81", decision_type="official_pick", stake_units="1")
    live = {**official, **{
        "same": {},
        "shift": {"line": "4.0"},
        "reverse": {"side_tag": "over"},
        "swap": {"market_key": "away_card_ft", "market": "客队罚牌", "line": "1.5"},
        "cross": {"market_key": "corner_line", "market": "全场大小角", "line": "9.5"},
    }[relation]}
    reference = {"decision_type": "reference_pick", "stake_units": "0.5"}
    # 对手方向和重复合同键的参考行是最容易污染合并结果的输入。
    early_refs = [{**official, **reference}, {**live, **reference}]
    live_refs = [{**live, **reference}, {**official, "side_tag": "over", **reference}]

    def feed(early_rows, live_rows):
        _write_csv(tmp_path / f"early_{DAY}.csv", early_rows)
        _write_csv(tmp_path / f"live_{DAY}.csv", live_rows)
        return publisher.build_feed(
            "live", now=datetime(2026, 12, 6, 21, 45, tzinfo=BJT), picks_dir=tmp_path,
            snapshots=tmp_path, target_day=DAY,
        )["picks"]

    for early_formal, live_formal in product((False, True), repeat=2):
        early_rows = [official] if early_formal else []
        live_rows = [live] if live_formal else []
        expected = feed(early_rows, live_rows)
        for first in (False, True):
            left = early_refs + early_rows if first else early_rows + early_refs
            right = live_refs + live_rows if first else live_rows + live_refs
            actual = feed(left, right)
            assert actual == expected
            assert all(pick["stake_units"] == 1 for pick in actual)
            assert sum(pick["track_status"] not in {"cancelled", "reversed"} for pick in actual) <= 1


def test_corner_solo_is_not_blocked_as_s2_added_or_counted_as_swap():
    from app.feed_state import resolve_track_status

    keep, status = resolve_track_status(
        early_pick=None, live_pick={"signal_track": "corner_solo"}, raw_status="",
        special_case=False, due_for_live_now=True, has_live_evidence=True,
        live_confirm_policy="same_category_swap", is_reversed=False,
        is_s2_swapped=False, is_s2_replaced=False, voided_candidate=False,
        signal_track="corner_solo",
    )
    assert (keep, status) == (True, "added")


def test_snapshot_contract_key_keeps_same_match_tracks_and_markets_distinct():
    rows = [
        {"match_id": "5Dollar-42", "signal_track": "main", "market_key": "card_line",
         "side_tag": "under", "line": "3.5"},
        {"match_id": "42", "signal_track": "corner_solo", "market_key": "corner_line",
         "side_tag": "over", "line": "9.5"},
    ]
    keys = {local_auto_refresh._snapshot_key(row) for row in rows}
    assert len(keys) == 2
    assert {key[0] for key in keys} == {"42"}


def _bundle(hk, snapshot=1, version="a", *, metric="goal", kind="total", half=0, side="over"):
    market = metric + "_line" + ("_half" if half else "")
    pair = f"42_{market}"
    forecast_id = predictions.build_v2_forecast_id(version, "prod", "42", pair, side)
    quote_id = predictions.build_v2_quote_id(snapshot, "Bet365", "42", market, 2.5, side)
    identity = dict(match_id="42", pair_id=pair, run_date=DAY.isoformat(), track="early", role="prod")
    forecast = dict(identity, forecast_id=forecast_id, side_tag=side, mcat=metric, kind=kind, is_half=half)
    quote = dict(quote_id=quote_id, forecast_id=forecast_id, match_id="42", pair_id=pair, market_key=market,
                 side_tag=side, snapshot_id=snapshot, bookmaker="Bet365", hk_odds=hk, line=2.5)
    decision = dict(identity, decision_id=f"{DAY}:early:prod:dec:42:{pair}:{side}",
                    forecast_id=forecast_id, quote_id=quote_id, exec_hk=hk, exec_line=2.5,
                    stake_units=1.0, decision_type="official_pick")
    return [forecast], [quote], [decision]


@pytest.mark.parametrize("snapshot,hk", product((1, 2), (0.80, 0.81, 0.82)))
def test_early_record_retries_preserve_first_contract(tmp_path, snapshot, hk):
    db = tmp_path / "contracts.sqlite3"
    first = _bundle(0.81)
    predictions.record_v2_daily_bundle(db, *first)
    table_names = ("v2_forecasts", "v2_quotes", "v2_decisions")
    with closing(sqlite3.connect(db)) as conn:
        expected = [conn.execute(f"SELECT * FROM {table}").fetchall() for table in table_names]
    for version in ("a", "b", "c"):
        retry = _bundle(hk, snapshot, version)
        predictions.record_v2_daily_bundle(db, *retry, keep_existing=True)
    with closing(sqlite3.connect(db)) as conn:
        assert [conn.execute(f"SELECT * FROM {table}").fetchall() for table in table_names] == expected
    if hk != 0.81:
        with pytest.raises(ValueError, match="合同"):
            predictions.record_v2_daily_bundle(db, *_bundle(hk, snapshot, "d"))


@pytest.mark.parametrize("metric,team,precomputed", product(("goal", "corner"), ("主队", "客队"), (False, True)))
def test_dirty_half_cannot_settle(tmp_path, metric, team, precomputed):
    db = tmp_path / "halves.sqlite3"
    forecasts, quotes, decisions = _bundle(0.81, metric=metric, half=1)
    predictions.record_v2_daily_bundle(db, forecasts, quotes, decisions)
    name = "进球" if metric == "goal" else "角球"
    for half, full in ((0, 0), (2, 2), (3, 2)):
        result = {"match_id": "42", "主队半场" + name: 1, "客队半场" + name: 1,
                  "主队全场" + name: 2, "客队全场" + name: 2, team + "半场" + name: half,
                  team + "全场" + name: full}
        if precomputed:
            result.update(decision_id=decisions[0]["decision_id"], unit=1.0)
        unit, *_ = predictions._result_unit(result, decisions[0], forecasts[0],
                                            trust_precomputed_unit=precomputed)
        assert (unit is None) is (half > full)
    assert predictions.settle_v2_decisions(db, pd.DataFrame([result]))["v2_settlements"] == 0


def test_daily_cli_sales_date_and_input_failure(monkeypatch, capsys):
    from model.pipelines import predict_daily

    class FakeDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 7, 0, 15, tzinfo=tz)

    monkeypatch.setattr(predict_daily, "datetime", FakeDatetime)
    monkeypatch.setattr(sys, "argv", ["predict_daily"])
    calls = []
    monkeypatch.setattr(predict_daily, "run_daily_v2", lambda target_day, **kwargs: calls.append(target_day))
    assert predict_daily.main() == 0
    assert calls == [DAY]

    def missing_inputs(*args, **kwargs):
        raise predict_daily.DailyDataNotReady("赔率未就绪")

    monkeypatch.setattr(predict_daily, "run_daily_v2", missing_inputs)
    assert predict_daily.main() == 75
    assert "赔率未就绪" in capsys.readouterr().err


def test_early_upload_failure_reuses_same_snapshot(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(local_auto_refresh, "SNAPSHOTS", tmp_path)
    monkeypatch.setattr(local_auto_refresh, "_has_finished_picks", lambda *a: False)
    monkeypatch.setattr(local_auto_refresh, "send_alert_email", lambda *a: None)
    monkeypatch.setenv("SKIP_MODELSCOPE_UPLOAD", "1")

    def run(command, timeout):
        calls.append(command)
        if "--csv-out" in command:
            staged = tmp_path / command[command.index("--csv-out") + 1]
            _write_csv(staged, [{"match_id": "42", "kickoff_utc": "2026-12-06T14:00:00Z",
                                 "decision_type": "official_pick", "stake_units": "1"}])
        elif "--local-only" in command and len(calls) == 3:
            raise RuntimeError("模拟发布失败")

    monkeypatch.setattr(local_auto_refresh, "run_command", run)
    with pytest.raises(RuntimeError, match="发布看板数据失败"):
        local_auto_refresh.run_refresh("early", DAY)
    snapshot = tmp_path / f"early_{DAY}.csv"
    first = snapshot.read_bytes()
    local_auto_refresh.run_refresh("early", DAY)
    assert len(calls) == 4 and calls[-1] == calls[-2]
    assert snapshot.read_bytes() == first
    assert local_auto_refresh.state_read(tmp_path / f"run_status_{DAY}.json")["early"]["status"] == "success"


@pytest.mark.parametrize("track", ["early", "live"])
def test_daily_serving_receives_decision_time_and_only_early_skips_event_edges(tmp_path, monkeypatch, track):
    from model.pipelines import predict_daily

    stamp = datetime(2026, 12, 6, 11, tzinfo=timezone.utc)
    match = {"match_id": "42"}
    monkeypatch.setattr(predict_daily, "load_active_deployment", lambda _: {})
    monkeypatch.setattr(predict_daily, "_select_track_deployment", lambda *_: ({"prod": "pkg"}, track, None))
    monkeypatch.setattr(predict_daily, "get_spec", lambda _: SimpleNamespace(engine="v2", feature_set="sample"))
    monkeypatch.setattr(predict_daily, "get_feature_set", lambda _: (["x"], []))
    monkeypatch.setattr(predict_daily, "load_v2_history_state", lambda _: {})
    monkeypatch.setattr(predict_daily, "_discover_v2_sales_day_matches", lambda *a, **kw: [match])
    monkeypatch.setattr(predict_daily, "evaluate_match_preflight_gate", lambda *a, **kw: ([match], []))
    monkeypatch.setattr(predict_daily, "resolve_deployed_package", lambda *a, **kw: {"meta": {}})
    calls = []

    def features(*args, **kwargs):
        calls.append(kwargs["include_event_edges"])
        return pd.DataFrame([{"x": 1, "unit": 1}])

    def score(frame, **_kwargs):
        assert frame["decision_time_utc"].iat[0] == stamp.isoformat()
        assert frame["decision_as_of_utc"].iat[0] == stamp.isoformat()
        assert "unit" not in frame
        raise RuntimeError("已进入 serving")

    monkeypatch.setattr(predict_daily, "build_v2_prematch_rows", features)
    monkeypatch.setattr(predict_daily, "_resolved_predictor", lambda _: SimpleNamespace(predict_batch=score))
    with pytest.raises(RuntimeError, match="已进入 serving"):
        predict_daily.run_daily_v2(DAY, db_path=tmp_path / "unused", as_of_utc=stamp, track=track)
    assert calls == [track == "live"]


def test_waves_are_exact_and_expire_at_kickoff(tmp_path, monkeypatch):
    first = datetime(2026, 12, 6, 22, tzinfo=BJT)
    offsets = (0, 0, 1, 15, 30, 180)
    fixtures = [{"fixture_id": str(i), "kickoff": first + timedelta(minutes=m)}
                for i, m in enumerate(offsets)]
    monkeypatch.setattr(cloud_scheduler, "load_fixtures", lambda *a, **kw: fixtures)
    waves = [job for job in cloud_scheduler.build_plan(tmp_path / "unused", DAY) if job["kind"] == "live"]
    assert len(waves) == len(set(offsets))
    assert len(waves[0]["fixtures"]) == 2
    for wave in waves:
        assert {f["kickoff"] for f in wave["fixtures"]} == {wave["expires_at"]}
        assert wave["expires_at"] - wave["at"] == timedelta(minutes=20)
    monkeypatch.setattr(cloud_scheduler.subprocess, "run", lambda *a, **kw: pytest.fail("已开球的临场任务不能启动进程"))
    for wave in waves:
        assert cloud_scheduler.run_job(
            wave, DAY, tmp_path / "unused", tmp_path, tmp_path / "state.json", tmp_path / "lock",
            now=wave["expires_at"],
        ) == "expired"


def test_lock_release_keeps_replacement_owner(tmp_path):
    lock = tmp_path / "scheduler.lock"
    first = cloud_scheduler.file_lock(lock)
    assert first.__enter__()
    # 模拟另一个进程接管锁，并验证旧进程迟到退出时的所有权核验。
    lock.unlink()
    second = cloud_scheduler.file_lock(lock)
    try:
        assert second.__enter__()
        first.__exit__(None, None, None)
        assert lock.is_file()
    finally:
        second.__exit__(None, None, None)
    assert not lock.exists()


def test_truncated_presnap_page_cannot_delete_schedule(tmp_path, monkeypatch):
    calls = []

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def get(self, path, **params):
            calls.append(params["page"])
            return {"data": [], "pagination": {"has_more": True}}

    monkeypatch.setattr(sync_presnap, "Client", Client)
    monkeypatch.setattr(sync_presnap, "LEAGUES", {"英超": "1"})
    _, rows, odds, failures, complete = sync_presnap._fetch_odds_data()
    assert calls == list(range(1, 16))
    assert failures and "英超" not in complete
    with closing(sqlite3.connect(tmp_path / "schedule.sqlite3")) as conn:
        sync_presnap._ensure_odds_tables(conn)
        conn.execute("INSERT INTO upcoming_fixtures VALUES ('英超','42','2026-12-06T14:00:00Z','A','B','test')")
        sync_presnap._write_odds_data(conn, rows, odds, complete)
        assert conn.execute("SELECT fixture_id FROM upcoming_fixtures").fetchall() == [("42",)]


@pytest.mark.parametrize("starters,odds_fail,expected", [(10, False, 1), (11, False, 0), (11, True, 1)])
def test_espn_official_lineup_covers_pitch_failure(tmp_path, monkeypatch, capsys, starters, odds_fail, expected):
    kickoff = datetime.now(timezone.utc) + timedelta(minutes=30)
    teams = {"home_team": {"id": "a", "name": "A"}, "away_team": {"id": "b", "name": "B"}}
    sides = {side: {"confirmed": True, "starters": [{"player_id": str(i)} for i in range(starters)]}
             for side in ("home", "away")}
    payload = json.dumps({**teams, **sides})
    fixture = dict(teams, id="pitch-42", time_utc=kickoff.isoformat())
    espn = ("ESPN", "英超", "26/27", "espn-42", kickoff.isoformat(), datetime.now(timezone.utc).isoformat(), payload)
    monkeypatch.setenv("PITCHAPI_KEY", "offline")
    monkeypatch.setattr(sync_presnap, "load_keys", lambda: None)
    monkeypatch.setattr(sync_presnap, "PITCH_LEAGUES", {"英超": "league"})
    monkeypatch.setattr(sync_presnap, "SECONDARY", {})
    monkeypatch.setattr(sync_presnap, "_fetch_odds_data", lambda: (1, [], [], ["赔率失败"] if odds_fail else [], set()))
    monkeypatch.setattr(sync_presnap, "_fetch_espn_lineups_data", lambda: ([espn], []))
    monkeypatch.setattr(sync_presnap, "connect", lambda: closing(sqlite3.connect(tmp_path / "presnap.sqlite3")))

    def pitch(path, *args, **kwargs):
        if path.endswith("/matches"):
            return {"data": {"matches": [fixture]}}, None
        return None, "timeout"

    monkeypatch.setattr(sync_presnap, "pitch_get", pitch)
    assert sync_presnap.main() == expected
    captured = capsys.readouterr()
    assert ("采集失败" in captured.err) == bool(expected)
    assert ("赔率失败" in captured.err) == odds_fail


def _result_fixture_db(path, key_type):
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript(f"""
            CREATE TABLE upcoming_fixtures (fixture_id TEXT, kickoff_utc TEXT, fetched_at TEXT);
            CREATE TABLE fixtures (fixture_id {key_type} PRIMARY KEY, kickoff_utc TEXT, fetched_at TEXT,
                status TEXT, home_goals INTEGER, away_goals INTEGER, home_corners INTEGER, away_corners INTEGER,
                home_yellows INTEGER, away_yellows INTEGER, home_reds INTEGER, away_reds INTEGER, raw_json TEXT);
            CREATE TABLE fixture_events (fixture_id {key_type} PRIMARY KEY, events_json TEXT);
        """)
        keys = (42, 73, 91) if key_type == "INTEGER" else ("42", "73", "091", "legacy-x", "5Dollar-17")
        for key in keys:
            conn.execute("INSERT INTO fixtures VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                         (key, "2026-12-06T14:00:00Z", "2026-12-06T18:00:00Z", "finished",
                          2, 1, 4, 3, 0, 0, 0, 0, json.dumps({"goals": {"half_home": 3, "half_away": 1}})))
            conn.execute("INSERT INTO fixture_events VALUES (?,?)", (key, "[]"))
        conn.execute("INSERT INTO upcoming_fixtures VALUES (?,?,?)",
                     ("5Dollar-73", "2026-12-07T14:00:00Z", "2026-12-06T19:00:00Z"))


@pytest.mark.parametrize("key_type", ["INTEGER", "TEXT"])
def test_scoped_publish_queries_match_legacy_lookup(tmp_path, key_type):
    db = tmp_path / "results.sqlite3"
    _result_fixture_db(db, key_type)
    for ids in ({"42"}, {"5Dollar-73", "legacy-x", "not-in-db"}, {"73", "", None, "5Dollar-42", "091", "17"}):
        wanted = {publisher._match_key(v) for v in ids}
        full_times = publisher.latest_kickoff_times(db, tmp_path, DAY)
        full_statuses = publisher.latest_fixture_statuses(db)
        assert publisher.latest_kickoff_times(db, tmp_path, DAY, match_ids=ids) == {
            k: v for k, v in full_times.items() if k in wanted
        }
        assert publisher.latest_fixture_statuses(db, match_ids=ids) == {
            k: v for k, v in full_statuses.items() if k in wanted
        }
        old_ids = [str(v).removeprefix("5Dollar-") for v in ids if v]
        with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            marks = ",".join("?" for v in old_ids)
            expected = {str(row[0]) for row in conn.execute(
                f"SELECT fixture_id FROM fixtures WHERE CAST(fixture_id AS TEXT) IN ({marks})", old_ids)}
        rows = publisher._load_fixture_settlements(db, ids)
        assert rows.keys() == expected
        assert all(row["主队半场进球"] is None for row in rows.values())


def test_db_dirty_half_beats_stale_export_at_settlement(tmp_path):
    db = tmp_path / "results.sqlite3"
    _result_fixture_db(db, "INTEGER")
    half = _bundle(0.81, half=1)
    full = _bundle(0.81)
    predictions.record_v2_daily_bundle(db, *(half_rows + full_rows for half_rows, full_rows in zip(half, full)))
    # 导出曾在主库修订前记为全红；现役半场结算须看到主库的半场越界。
    stale_export = pd.DataFrame([{"match_id": "42", "decision_id": half[2][0]["decision_id"], "unit": 1.0,
                                  "主队半场进球": 1, "客队半场进球": 1}])
    assert predictions.settle_v2_decisions(db, stale_export) == {"v2_settlements": 1}
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        assert conn.execute("SELECT decision_id FROM v2_settlements").fetchall() == [(full[2][0]["decision_id"],)]


@pytest.mark.parametrize("mixed", [False, True])
def test_publish_numeric_queries_use_integer_primary_key(tmp_path, monkeypatch, mixed):
    db = tmp_path / "results.sqlite3"
    _result_fixture_db(db, "INTEGER")
    connect = sqlite3.connect
    traced = []

    def capture(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(traced.append)
        return conn

    monkeypatch.setattr(publisher.sqlite3, "connect", capture)
    ids = {"5Dollar-42", "73"} | ({"legacy-x"} if mixed else set())
    publisher.latest_kickoff_times(db, tmp_path, DAY, match_ids=ids)
    publisher.latest_fixture_statuses(db, match_ids=ids)
    publisher._load_fixture_settlements(db, ids)
    fixture_queries = [sql for sql in traced if ("FROM fixtures " in sql or "FROM fixture_events " in sql)]
    assert fixture_queries and not any(" OR " in sql for sql in fixture_queries)
    fallback_queries = [sql for sql in fixture_queries if "CAST(" in sql]
    # fixtures / fixture_events 为单列 INTEGER PRIMARY KEY，混入非整数文本 ID 也不得退化为 CAST 全表扫描。
    assert fallback_queries == []
    numeric_queries = [sql for sql in fixture_queries if "CAST(" not in sql]
    assert len(numeric_queries) >= 4
    with closing(connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for sql in numeric_queries:
            assert "CAST(" not in sql and " OR " not in sql
            details = " ".join(r[3] for r in conn.execute("EXPLAIN QUERY PLAN " + sql))
            assert "SEARCH" in details and "INTEGER PRIMARY KEY" in details and "SCAN" not in details


@pytest.mark.parametrize("error_kind", ["invalid", "remote", "exception"])
def test_feed_refresh_keeps_last_success(error_kind):
    from web_studio.app import FeedCache

    success = {"schema_version": 1, "picks": [{"pick_id": "kept"}]}
    refreshed = {"schema_version": 1, "picks": [{"pick_id": "new"}]}
    outcomes = iter((success, error_kind, refreshed))

    def reader():
        result = next(outcomes)
        if result == "exception":
            raise TimeoutError("remote timeout")
        if result == "remote":
            return {"schema_version": 1, "picks": [], "_error": "读取超时"}
        if result == "invalid":
            return {"schema_version": 2, "picks": []}
        return result

    cache = FeedCache(reader=reader)
    assert cache.get() == success
    stale = cache.get(force=True)
    assert stale["picks"] == success["picks"] and stale["stale"] is True and stale["warning"]
    assert cache.get() == stale
    assert cache.get(force=True) == refreshed


@pytest.mark.parametrize("policy", ["same_category_swap", "exclude_added", "allow_all"])
@pytest.mark.parametrize("official", [True, False])
def test_feed_state_due_with_live_evidence_never_reverts_to_early_only(policy, official):
    from app.feed_state import resolve_track_status, summarize_wave_progress

    early = {"line": 3.0, "_official_pick": official}
    keep, status = resolve_track_status(
        early_pick=early, live_pick=None, raw_status="", special_case=False,
        due_for_live_now=True, has_live_evidence=True, live_confirm_policy=policy,
        is_reversed=False, is_s2_swapped=False, is_s2_replaced=False, voided_candidate=False,
    )
    assert keep is True and status == "cancelled"

    # 波次进度单调不变量：无论 upcoming 如何萎缩，done 与 total 都不应低于已落盘临场唯一波次数。
    t1 = datetime(2026, 12, 6, 13, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 6, 17, 0, tzinfo=timezone.utc)
    t3 = datetime(2026, 12, 6, 20, 0, tzinfo=timezone.utc)
    done, total = summarize_wave_progress(
        upcoming_kickoffs=[t3], early_kickoffs=[t1, t2, t3], live_kickoffs=[t1, t2, t3],
        recorded_waves_done=1, has_live_snapshot=True,
    )
    assert (done, total) == (3, 3)


@pytest.mark.parametrize(
    "league,fd_home,fd_away,cn_home,cn_away",
    [
        ("英超", "Liverpool", "Arsenal", "利物浦", "阿森纳"),
        ("德甲", "Dortmund", "Leverkusen", "多特蒙德", "勒沃库森"),
    ],
)
def test_live_apply_board_fields_handles_missing_target_team_and_chinese_f2_parity(
    tmp_path, league, fd_home, fd_away, cn_home, cn_away,
):
    """CE-1/CE-2：无 target_team 列的临场选单进 _apply_board_fields 不崩，且中文队名 F2 与英文 FD 完全等价。"""
    import numpy as np
    from model.core.settlement_probability_head import SettlementProbabilityHead
    from model.features.v33_micro_features import compute_micro_features
    from model.pipelines import predict_daily

    db = tmp_path / "f2_parity.sqlite3"
    rows = []
    for idx in range(12):
        day = f"2026-10-{idx + 1:02d}T12:00:00Z"
        rows.append((f"fd_{idx}_a", league, day, "RefA", fd_home, fd_away, 14, 9, 3, 1, 0, 0, 12, 8, 6, 4))
        rows.append((f"fd_{idx}_b", league, day, "RefA", fd_away, fd_home, 8, 15, 1, 3, 0, 0, 9, 13, 4, 7))
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(
            "CREATE TABLE fd_matches (match_id TEXT PRIMARY KEY, league TEXT, kickoff_utc TEXT, referee TEXT, "
            "home_team TEXT, away_team TEXT, hf REAL, af REAL, hy REAL, ay REAL, hr REAL, ar REAL, "
            "hs REAL, as_ REAL, hc REAL, ac REAL)"
        )
        conn.executemany("INSERT INTO fd_matches VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        conn.execute("CREATE TABLE web_odds_5d (fixture_id TEXT PRIMARY KEY, fd_match_id TEXT)")
        conn.commit()
        fd_df = pd.read_sql_query("SELECT * FROM fd_matches", conn)

    base = {
        "match_id": "5Dollar-9001", "track": "live", "decision_as_of_utc": "2026-12-07T10:00:00+00:00",
        "market_key": "card_line", "mcat": "card", "kind": "total", "target_team": "",
        "is_half": False, "side_tag": "over", "line": 3.5, "snapshot_id": "s1", "league": league,
    }
    cn_res = compute_micro_features(pd.DataFrame([{**base, "home_team": cn_home, "away_team": cn_away}]), fd_df)
    en_res = compute_micro_features(pd.DataFrame([{**base, "home_team": fd_home, "away_team": fd_away}]), fd_df)
    assert bool(cn_res["foul_supply_demand_edge_valid"].iloc[0]) is True
    assert cn_res["foul_supply_demand_edge"].iloc[0] == pytest.approx(en_res["foul_supply_demand_edge"].iloc[0])

    # 端到端验证 _apply_board_fields 接收缺少 target_team 列的真实 v2_prematch 结构。
    head = SettlementProbabilityHead(min_matches=1, c=1.0)
    head_path = tmp_path / "head.joblib"
    head.save(head_path, {"track": "live"})
    live_frame = pd.DataFrame([{
        "match_id": "9001", "league": league, "home_team": cn_home, "away_team": cn_away,
        "market_key": "home_card_ft", "mcat": "card", "kind": "team_total", "is_half": False,
        "side_tag": "over", "cur_line": 1.5, "score": 2.05, "hk_odds": 0.88,
    }])
    predict_daily._apply_board_fields(
        (live_frame,), db_path=db, active={"prob_head_path": str(head_path)},
        track_name="live", as_of=datetime(2026, 12, 7, 10, 0, tzinfo=timezone.utc),
    )
    assert np.isfinite(float(live_frame["foul_supply_demand_edge"].iloc[0]))
    assert float(live_frame["foul_supply_demand_edge"].iloc[0]) != 0.0


@pytest.mark.parametrize(
    "events,expected_home_cards",
    [
        ([{"minute": 20, "team": "home", "type": "yellow_card"},
          {"minute": "45+2", "team": "home", "type": "yellow_card"},
          {"minute": 46, "team": "home", "type": "yellow_card"}], 2.0),
        ([{"minute": 18, "team": "home", "type": "yellow_card", "player_id": "p1"},
          {"minute": "45+1'", "team": "home", "type": "second_yellow", "player_id": "p1"}], 3.0),
        ([{"minute": 12, "team": "home", "type": "yellow_card", "player_id": "p1"},
          {"minute": 45, "team": "home", "type": "yellow_card", "player_id": "p1"},
          {"minute": 45, "team": "home", "type": "yellow_red", "player_id": "p1"},
          {"minute": "90+3", "team": "home", "type": "red_card", "player_id": "p2"}], 3.0),
    ],
)
def test_half_card_filter_preserves_stoppage_time_and_second_yellow(events, expected_home_cards):
    """CE-4：半场牌截断须保留 45+k 补时牌与显式 second_yellow/yellow_red，并排除 46+ 下半场事件。"""
    from core.settlement import _filter_half_card_fixture, extract_side_values

    filtered = _filter_half_card_fixture({"罚牌事件JSON": json.dumps(events, ensure_ascii=False)})
    home_val, away_val = extract_side_values(filtered, "牌数")
    assert home_val == pytest.approx(expected_home_cards)
    assert away_val == pytest.approx(0.0)


@pytest.mark.parametrize("raw_mid", ["42", "5Dollar-42", " 5Dollar-42 "])
def test_publish_prefixed_early_match_cancels_and_isolates_signal_tracks(tmp_path, monkeypatch, raw_mid):
    """CE-5/CE-9：5Dollar- 前缀到期早盘单见同场临场打分必转 cancelled；main 与 corner_solo 同合约互不合并。"""
    snaps = tmp_path / "snapshots"
    snaps.mkdir()
    day = date(2026, 12, 6)
    ko = "2026-12-06T20:00:00+00:00"
    _write_csv(snaps / f"early_{day}.csv", [
        {"match_id": raw_mid, "league": "英超", "home_team": "阿森纳", "away_team": "切尔西",
         "kickoff_utc": ko, "market": "全场牌数大小", "market_key": "card_line", "side_tag": "over",
         "line": "3.5", "hk_odds": "0.88", "score": "1.95", "decision_type": "official_pick",
         "stake_units": "1.0", "signal_track": "main"},
        {"match_id": "5Dollar-99", "league": "英超", "home_team": "利物浦", "away_team": "热刺",
         "kickoff_utc": ko, "market": "全场角球大小", "market_key": "corner_line", "side_tag": "over",
         "line": "9.5", "hk_odds": "0.86", "score": "1.92", "decision_type": "official_pick",
         "stake_units": "1.0", "signal_track": "main"},
    ])
    _write_csv(snaps / f"live_{day}.csv", [
        {"match_id": "5Dollar-99", "league": "英超", "home_team": "利物浦", "away_team": "热刺",
         "kickoff_utc": ko, "market": "全场角球大小", "market_key": "corner_line", "side_tag": "over",
         "line": "9.5", "hk_odds": "0.86", "score": "1.55", "decision_type": "official_pick",
         "stake_units": "1.0", "signal_track": "corner_solo"},
    ])
    _write_csv(snaps / f"live_{day}_scores.csv", [
        {"match_id": "42", "kickoff_utc": ko, "market_key": "goal_line", "side_tag": "over", "line": "2.5", "score": "1.10"},
        {"match_id": "99", "kickoff_utc": ko, "market_key": "corner_line", "side_tag": "over", "line": "9.5", "score": "1.55"},
    ])
    db = tmp_path / "empty.sqlite3"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(
            "CREATE TABLE fixtures (fixture_id INTEGER PRIMARY KEY, kickoff_utc TEXT, status TEXT, "
            "home_goals INTEGER, away_goals INTEGER, home_corners INTEGER, away_corners INTEGER, "
            "home_yellows INTEGER, away_yellows INTEGER, home_reds INTEGER, away_reds INTEGER, raw_json TEXT)"
        )
        conn.execute("CREATE TABLE upcoming_fixtures (fixture_id TEXT, kickoff_utc TEXT, collected_at TEXT)")
    monkeypatch.setattr(publisher, "due_for_live", lambda *a, **k: True)
    feed = publisher.build_feed(
        "live", now=datetime(2026, 12, 7, 3, 50, tzinfo=publisher.BJT),
        picks_dir=tmp_path, snapshots=snaps, target_day=day, db_path=db,
    )
    by_match_track = {(p["matchup"], p.get("signal_track", "main")): p for p in feed["picks"]}
    assert by_match_track[("阿森纳 vs 切尔西", "main")]["track_status"] == "cancelled"
    assert by_match_track[("利物浦 vs 热刺", "main")]["track_status"] == "cancelled"
    assert by_match_track[("利物浦 vs 热刺", "corner_solo")]["track_status"] == "added"


def test_live_snapshot_merge_replaces_shifted_pre_kickoff_line_and_keeps_started(tmp_path, monkeypatch):
    """CE-6：开赛前同场盘口由 3.5 变线为 4.0 时，合并后只留新线 4.0；已开赛旧合同永久保留。"""
    from app import local_auto_refresh as scheduler

    day = date(2026, 12, 6)
    snaps = tmp_path / "snapshots"
    snaps.mkdir()
    live_csv = snaps / f"live_{day}.csv"
    ko_started = "2026-12-06T18:00:00+00:00"
    ko_shift = "2026-12-06T20:00:00+00:00"
    _write_csv(live_csv, [
        {"match_id": "5Dollar-201", "kickoff_utc": ko_started, "market_key": "card_line", "side_tag": "over",
         "line": "3.5", "signal_track": "main", "decision_type": "official_pick", "stake_units": "1.0"},
        {"match_id": "5Dollar-202", "kickoff_utc": ko_shift, "market_key": "card_line", "side_tag": "over",
         "line": "3.5", "signal_track": "main", "decision_type": "official_pick", "stake_units": "1.0"},
    ])

    def fake_run_command(cmd, timeout=0):
        if "--csv-out" in cmd:
            staged = Path(cmd[cmd.index("--csv-out") + 1])
            _write_csv(staged, [
                {"match_id": "5Dollar-202", "kickoff_utc": ko_shift, "market_key": "card_line", "side_tag": "over",
                 "line": "4.0", "signal_track": "main", "decision_type": "official_pick", "stake_units": "1.0"},
            ])
            _write_csv(staged.with_name(f"{staged.stem}_scores.csv"), [
                {"match_id": "5Dollar-202", "kickoff_utc": ko_shift, "market_key": "card_line", "side_tag": "over",
                 "line": "4.0", "score": "1.95"},
            ])

    monkeypatch.setattr(scheduler, "SNAPSHOTS", snaps)
    monkeypatch.setattr(scheduler, "PICKS_DIR", tmp_path / "picks")
    monkeypatch.setattr(scheduler, "run_command", fake_run_command)
    monkeypatch.setattr(scheduler, "live_wave_times", lambda *a, **k: {})
    monkeypatch.setattr(scheduler, "due_for_live", lambda *a, **k: True)
    monkeypatch.setattr(scheduler, "_has_finished_picks", lambda *a, **k: False)
    monkeypatch.setattr(scheduler, "_alert_live_anomalies", lambda *a, **k: None)

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 7, 3, 25, tzinfo=tz or scheduler.BJT)

    monkeypatch.setattr(scheduler, "datetime", FixedDatetime)
    scheduler.run_refresh("live", day)
    rows = scheduler.read_rows(live_csv)
    assert [(r["match_id"], r["line"]) for r in rows] == [("5Dollar-201", "3.5"), ("5Dollar-202", "4.0")]


def test_monitor_excludes_reference_pick_and_validates_prod_live(tmp_path, monkeypatch, capsys):
    """REF_POLLUTE/INV-15：0.5u reference_pick 绝不污染周报正式指标，--check 必校验 prod_live。"""
    from model.pipelines import monitor_v2

    db = tmp_path / "mon.sqlite3"
    active_file = tmp_path / "active.json"
    active_file.write_text(
        json.dumps({
            "prod": "big5.closing_proxy_early.multi.v32_clean-v3.2.0",
            "prod_live": "big5.closing_proxy_live.multi.v32_clean-v3.2.0",
            "shadow": None,
        }),
        encoding="utf-8",
    )
    today_iso = datetime.now(timezone.utc).date().isoformat()
    ko_past = (datetime.now(timezone.utc) - timedelta(hours=5)).isoformat()
    with closing(sqlite3.connect(db)) as conn:
        predictions.init_v2_tables(conn)
        conn.execute(
            "INSERT INTO v2_forecasts (forecast_id, model_id, match_id, pair_id, side_tag, kickoff_utc) VALUES (?,?,?,?,?,?)",
            ("f1", "m", "1", "p1", "over", ko_past),
        )
        conn.execute(
            "INSERT INTO v2_decisions (decision_id, forecast_id, run_date, role, match_id, pair_id, decision_type, stake_units, reason) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            ("d_ref", "f1", today_iso, "prod", "1", "p1", "official_pick", 0.5, "reference_pick"),
        )
        conn.execute(
            "INSERT INTO v2_settlements (decision_id, unit, real_pnl_u) VALUES (?,?,?)",
            ("d_ref", -1.0, -1.0),
        )
        conn.commit()
    report = monitor_v2.build_weekly_monitor_report(db, active_file)
    assert report["settled_count"] == 0 and report["prod"]["settled_bets"] == 0 and report["unsettled_decisions"] == 0

    monkeypatch.setattr(sys, "argv", ["monitor_v2", "--check", "--deployment-file", str(active_file)])
    assert monitor_v2.main() == 0
    assert json.loads(capsys.readouterr().out)["prod_live"] == "big5.closing_proxy_live.multi.v32_clean-v3.2.0"

    bad_active = tmp_path / "bad_active.json"
    bad_active.write_text(json.dumps({"prod": "big5.closing_proxy_early.multi.v32_clean-v3.2.0", "prod_live": "bad_id"}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["monitor_v2", "--check", "--deployment-file", str(bad_active)])
    with pytest.raises(ValueError):
        monitor_v2.main()


def test_mixed_timezone_snapshots_pick_true_latest_utc():
    """CE-8：混合 +08:00 与 Z 时区快照必须按真实 UTC 时刻取最新，绝不被字符串字典序误导。"""
    from core.picks_common import load_prematch_snapshots
    from model.features.v2_schedule_reader import _load_lineup_snapshots, _snapshot_priority

    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE odds_snapshots (
            id INTEGER PRIMARY KEY, source TEXT, league TEXT, fixture_id TEXT,
            kickoff_utc TEXT, home_team TEXT, away_team TEXT, collected_at TEXT, odds_json TEXT
        );
        CREATE TABLE lineup_snapshots (
            id INTEGER PRIMARY KEY, source TEXT, league TEXT, fixture_id TEXT,
            kickoff_utc TEXT, collected_at TEXT, payload TEXT
        );
    """)
    conn.execute(
        "INSERT INTO odds_snapshots VALUES (1,'5Dollar','英超','100','2026-12-06T15:00:00Z','A','B','2026-12-06T19:00:00+08:00',?)",
        (json.dumps({"goal_line": {"closing": {"line": 2.5}}}),),
    )
    conn.execute(
        "INSERT INTO odds_snapshots VALUES (2,'5Dollar','英超','100','2026-12-06T15:00:00Z','A','B','2026-12-06T11:30:00Z',?)",
        (json.dumps({"goal_line": {"closing": {"line": 3.0}}}),),
    )
    snaps = load_prematch_snapshots(conn, as_of_utc="2026-12-06T12:00:00Z")
    only = next(iter(snaps.values()))
    assert only["id"] == 2 and only["odds"]["goal_line"]["closing"]["line"] == 3.0

    p_old = json.dumps({"home_team": {"name": "A"}, "away_team": {"name": "B"}, "tag": "old"})
    p_new = json.dumps({"home_team": {"name": "A"}, "away_team": {"name": "B"}, "tag": "new"})
    conn.execute("INSERT INTO lineup_snapshots VALUES (1,'ESPN','英超','100','2026-12-06T15:00:00Z','2026-12-06T19:00:00+08:00',?)", (p_old,))
    conn.execute("INSERT INTO lineup_snapshots VALUES (2,'ESPN','英超','100','2026-12-06T15:00:00Z','2026-12-06T11:30:00Z',?)", (p_new,))
    lineups = _load_lineup_snapshots(conn, datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc))
    assert len(lineups) == 1 and lineups[0]["id"] == 2 and lineups[0]["payload"]["tag"] == "new"
    assert _snapshot_priority({"source": "ESPN", "collected_at": "2026-12-06T11:30:00Z", "payload": {}}) > _snapshot_priority(
        {"source": "ESPN", "collected_at": "2026-12-06T19:00:00+08:00", "payload": {}}
    )
    conn.close()


def test_history_buffer_non_monotonic_as_of_and_tm_partial_league_and_fast_cache(tmp_path):
    """CE-12/CE-13/INV-04：非单调水位不吐未来事件；单联赛伤停快照不清空他联；快路径缓存防 Z/+00:00 边界漏检。"""
    import joblib
    from model.features.history_buffer import HistoryEventBuffer
    from model.features import v2_prematch

    buf = HistoryEventBuffer(minutes=150)
    buf.drain_ready("2026-12-06T16:00:00Z")
    buf.push("future_ev", "2026-12-06T13:00:00Z", {"v": 1})
    assert buf.drain_ready("2026-12-06T14:00:00Z") == []
    assert [e["event_id"] for e in buf.drain_ready("2026-12-06T15:30:00Z")] == ["future_ev"]

    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE tm_absences_snapshot (snapshot_date TEXT, league TEXT, tm_player_id TEXT, "
        "absence_type TEXT, until_date TEXT, fetched_at TEXT)"
    )
    conn.executemany(
        "INSERT INTO tm_absences_snapshot VALUES (?,?,?,?,?,?)",
        [
            ("2026-12-06", "英超", "p_epl", "injury", "", "2026-12-06T04:00:00Z"),
            ("2026-12-05", "英超", "p_epl_old", "injury", "", "2026-12-05T04:00:00Z"),
            ("2026-12-05", "西甲", "p_ll", "injury", "", "2026-12-05T04:00:00Z"),
        ],
    )
    absences = v2_prematch._load_tm_absences(conn.cursor(), "v3", datetime(2026, 12, 6, 10, 0, tzinfo=timezone.utc))
    assert "p_epl" in absences and "p_ll" in absences and "p_epl_old" not in absences
    conn.close()

    db = tmp_path / "fast_ctx.sqlite3"
    with closing(sqlite3.connect(db)) as c:
        c.execute("CREATE TABLE fixtures (fixture_id INTEGER PRIMARY KEY, kickoff_utc TEXT, status TEXT)")
        c.execute("INSERT INTO fixtures VALUES (1, '2026-12-06T12:00:00Z', 'finished')")
        c.commit()
    ckpt = tmp_path / "big5_v3_dataset_state.joblib"
    cache_path = ckpt.with_name("v2_prematch_context_state.joblib")
    with closing(v2_prematch.open_readonly_db(db)) as ro:
        db_fp = v2_prematch._context_db_fingerprint(ro)
    joblib.dump({
        "schema_ver": 2, "code_sha256": v2_prematch._context_code_fingerprint(),
        "db_file_stat": v2_prematch._db_stat_fingerprint(db.resolve()),
        "db_tables_fp": db_fp,
        "cutoff_ko_iso": "2026-12-06T11:00:00+00:00",
        "finished_spine": pd.DataFrame(columns=["fixture_id", "kickoff_utc"]),
        "prefix_signature": "", "ref_state": {}, "multi_state": {},
    }, cache_path)
    hit = v2_prematch._try_fast_context_hit(db, ckpt, datetime(2026, 12, 6, 14, 30, tzinfo=timezone.utc))
    assert hit is None


@pytest.mark.parametrize(
    "raw,expected_utc",
    [
        ("2026-12-06T12:00:00Z", datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)),
        ("2026-12-06T12:00:00+00:00", datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)),
        ("2026-12-06T20:00:00+08:00", datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)),
        ("2026-12-06T12:00:00", datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)),
    ],
)
def test_unified_parse_utc_timezone_and_boundary_invariants(raw, expected_utc):
    """统一后的 parse_utc 在 Z / 偏移 / 无时区 / 空值 / 非法文本及 BJT 转换上必须保持一致不变量。"""
    from core.picks_common import parse_utc as shared_parse_utc

    assert shared_parse_utc(raw) == expected_utc
    assert shared_parse_utc(raw).tzinfo == timezone.utc
    assert cloud_scheduler.parse_utc(raw) == expected_utc.astimezone(BJT)
    assert shared_parse_utc("") is None
    assert shared_parse_utc(None) is None
    assert shared_parse_utc("not-a-timestamp") is None
    with pytest.raises(ValueError):
        shared_parse_utc("not-a-timestamp", strict=True)


def test_stale_export_never_overrides_db_revised_scores_property(tmp_path):
    """随机多组比分冲突（含 0:0 假值边界、缺失比分、整数/文本与 5Dollar- 前缀 ID）下，主库有效修订永远优先于陈旧导出。"""
    import random

    rng = random.Random(20261213)
    # 故意覆盖 0:0、0:2、3:0、None(主库缺比分) 与多组随机修订比分
    cases = [
        ("INTEGER", 42, "42", (0, 0), (3, 1)),
        ("INTEGER", 42, "5Dollar-42", (0, 2), (2, 2)),
        ("TEXT", "42", "5Dollar-42", (3, 0), (0, 0)),
        ("TEXT", "42", "42", (None, None), (2, 1)),
    ]
    for _ in range(12):
        kt = rng.choice(["INTEGER", "TEXT"])
        mid_num = rng.randint(100, 9999)
        db_key = mid_num if kt == "INTEGER" else str(mid_num)
        exp_mid = f"5Dollar-{mid_num}" if rng.random() < 0.5 else str(mid_num)
        db_score = (rng.randint(0, 4), rng.randint(0, 4))
        stale_score = (rng.randint(0, 4), rng.randint(0, 4))
        if stale_score == db_score:
            stale_score = ((db_score[0] + 1) % 5, db_score[1])
        cases.append((kt, db_key, exp_mid, db_score, stale_score))

    for idx, (key_type, db_key, exp_mid, (db_h, db_a), (st_h, st_a)) in enumerate(cases):
        db = tmp_path / f"rev_{idx}.sqlite3"
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.executescript(f"""
                CREATE TABLE fixtures (fixture_id {key_type} PRIMARY KEY, kickoff_utc TEXT, fetched_at TEXT,
                    status TEXT, home_goals INTEGER, away_goals INTEGER, home_corners INTEGER, away_corners INTEGER,
                    home_yellows INTEGER, away_yellows INTEGER, home_reds INTEGER, away_reds INTEGER, raw_json TEXT);
                CREATE TABLE fixture_events (fixture_id {key_type} PRIMARY KEY, events_json TEXT);
            """)
            conn.execute(
                "INSERT INTO fixtures VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (db_key, "2026-12-06T14:00:00Z", "2026-12-06T18:00:00Z", "finished",
                 db_h, db_a, 4, 3, 1, 1, 0, 0, json.dumps({})),
            )
            conn.execute("INSERT INTO fixture_events VALUES (?,?)", (db_key, "[]"))

        forecasts, quotes, decisions = _bundle(0.90)
        mid_str = str(db_key)
        for row in forecasts:
            row["match_id"] = mid_str
            row["line"] = 2.5
            row["side_tag"] = "over"
        for row in quotes:
            row["match_id"] = mid_str
            row["line"] = 2.5
            row["side_tag"] = "over"
        for row in decisions:
            row["match_id"] = mid_str
            row["exec_line"] = 2.5
        predictions.record_v2_daily_bundle(db, forecasts, quotes, decisions)

        stale_export = pd.DataFrame([{
            "match_id": exp_mid,
            "decision_id": decisions[0]["decision_id"],
            "unit": 1.0 if (st_h + st_a) > 2.5 else -1.0,
            "主队进球": st_h,
            "客队进球": st_a,
        }])
        result = predictions.settle_v2_decisions(db, stale_export)
        with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            settled = conn.execute(
                "SELECT unit, actual_metric_value, actual_home_score, actual_away_score FROM v2_settlements"
            ).fetchall()
        if db_h is None or db_a is None:
            # 主库缺失比分时，陈旧导出即使带分也绝不能越权结算。
            assert result == {"v2_settlements": 0} and settled == []
        else:
            expected_tot = float(db_h + db_a)
            expected_unit = 1.0 if expected_tot > 2.5 else -1.0
            assert result == {"v2_settlements": 1} and len(settled) == 1
            assert float(settled[0][0]) == expected_unit
            assert float(settled[0][1]) == expected_tot
            assert float(settled[0][2]) == float(db_h)
            assert float(settled[0][3]) == float(db_a)


def test_checkpoint_pickle_and_joblib_fallback_roundtrip(tmp_path):
    """标准 pickle 协议 5 检查点读写与旧 joblib 格式回退必须严格等价，且拒绝尾部拼接脏字节。"""
    import joblib
    from model.features import build_big5_v2, v2_prematch

    payload = {
        "ckpt_schema_ver": 99,
        "numbers": [1, 2.5, -0.0],
        "nested": {"a": (10, "x"), "arr": [3.141592653589793]},
    }
    p_pkl = tmp_path / "ckpt_fast.joblib"
    build_big5_v2.save_checkpoint_dict(payload, p_pkl)
    assert build_big5_v2.load_checkpoint_dict(p_pkl) == payload
    assert v2_prematch._load_checkpoint(p_pkl) == payload

    # 兼容旧 joblib 压缩格式回退读取。
    p_jl = tmp_path / "ckpt_legacy.joblib"
    joblib.dump(payload, p_jl, compress=3)
    assert build_big5_v2.load_checkpoint_dict(p_jl) == payload

    # 单对象尾部若被拼接多余字节，pickle 快路径不得吞掉而是走回退校验。
    p_trailing = tmp_path / "ckpt_trailing.joblib"
    p_trailing.write_bytes(p_pkl.read_bytes() + b"JUNK")
    assert build_big5_v2.load_checkpoint_dict(p_trailing) == payload


def test_history_buffer_fast_utc_iso_equivalence():
    """history_buffer 的 UTC ISO 快路径在边界、非零偏移、无效文本及倒序 as_of 下与 pd.to_datetime 严格等价。"""
    from model.features.history_buffer import HistoryEventBuffer, compute_ready_at, history_is_ready

    samples = [
        "2026-12-06T12:00:00Z",
        "2026-12-06T12:00:00+00:00",
        "2026-12-06T12:00:00.123456Z",
        "2026-12-06T20:00:00+08:00",
        "2026-12-06 12:00:00",
        None,
        "invalid-ts",
    ]
    for raw in samples:
        got = compute_ready_at(raw, minutes=150)
        ref_ko = pd.to_datetime(raw, utc=True, errors="coerce")
        ref = ref_ko + pd.Timedelta(minutes=150) if pd.notna(ref_ko) else pd.NaT
        assert (pd.isna(got) and pd.isna(ref)) or got == ref

    assert history_is_ready("2026-12-06T12:00:00Z", "2026-12-06T14:30:00+00:00") is True
    assert history_is_ready("2026-12-06T12:00:00Z", "2026-12-06T14:29:59+00:00") is False

    buf = HistoryEventBuffer(minutes=150)
    assert buf.push(1, "2026-12-06T12:00:00Z", {"v": 1}, available_at="2026-12-06T15:00:00Z") is True
    assert buf.drain_ready("2026-12-06T14:59:59Z") == []
    drained = buf.drain_ready("2026-12-06T15:00:00+00:00")
    assert [item["event_id"] for item in drained] == [1]


def test_integer_pk_skips_impossible_cast_scan_without_breaking_text_tables():
    """单列 INTEGER PRIMARY KEY 跳过不可能命中的 CAST 文本扫描，而普通 INT / TEXT 表保留原语义。"""
    from core.settlement import id_filter_clauses, is_single_integer_pk

    int_pk_info = [(0, "fixture_id", "INTEGER", 0, None, 1), (1, "status", "TEXT", 0, None, 0)]
    text_pk_info = [(0, "fixture_id", "TEXT", 0, None, 1), (1, "status", "TEXT", 0, None, 0)]
    comp_pk_info = [(0, "fixture_id", "INTEGER", 0, None, 1), (1, "market", "TEXT", 0, None, 2)]

    assert is_single_integer_pk(int_pk_info, "fixture_id") is True
    assert is_single_integer_pk(text_pk_info, "fixture_id") is False
    assert is_single_integer_pk(comp_pk_info, "fixture_id") is False

    ids = ["1001", "-7", "ESPN-999", "not-a-number"]
    clauses_pk = id_filter_clauses("fixture_id", "INTEGER", ids, integer_pk_only=True)
    assert len(clauses_pk) == 1
    assert "CAST(" not in clauses_pk[0][0]
    assert clauses_pk[0][1] == (-7, 1001)

    clauses_non_pk = id_filter_clauses("fixture_id", "INT", ids, integer_pk_only=False)
    assert len(clauses_non_pk) == 2 and "CAST(" in clauses_non_pk[1][0]

    clauses_text = id_filter_clauses("fixture_id", "TEXT", ["1001"], include_prefixed_text=True, integer_pk_only=False)
    assert clauses_text[0][1] == ("1001", "5Dollar-1001")
