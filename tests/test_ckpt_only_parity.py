"""检查点只推进历史状态，输出与完整构表从同一比赛序列演化。"""
from __future__ import annotations

from contextlib import closing
import json
import sqlite3

import joblib
import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.slow

from model.features import build_big5_v2 as builder, v32_new_features as events
from model.features.v2_prematch import build_v2_prematch_rows
from test_match_spine import _create_mock_db


COLUMNS = ["state_adj_event_edge", "state_adj_corner_shift", "ad_event_edge"]
ODDS = {
    "goal_line": {"closing": {"line": 2.5, "over": 1.87, "under": 1.93}},
    "corner_line": {"closing": {"line": 9.5, "over": 1.92, "under": 1.96}},
}
META = {"db_stat_fingerprint", "reference_fp", "cutoff_utc"}


@pytest.fixture
def fixture_db(tmp_path):
    db_path = tmp_path / "matches.sqlite3"
    _create_mock_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE fixture_odds_multi (fixture_id INTEGER, odds_json TEXT);
            CREATE TABLE fixture_events (fixture_id INTEGER PRIMARY KEY, events_json TEXT);
            CREATE TABLE tm_clubs (tm_club_id TEXT, club_name TEXT, leagues TEXT);
            CREATE TABLE tm_coach_tenures (tm_club_id TEXT, coach_id TEXT, coach_name TEXT, start_date TEXT, end_date TEXT);
            CREATE TABLE tm_player_roster (tm_player_id TEXT, season TEXT, market_value_eur REAL);
            CREATE TABLE tm_player_absences_history (tm_player_id TEXT, absence_type TEXT, from_date TEXT, until_date TEXT);
            CREATE TABLE player_links (espn_athlete_id TEXT, espn_name TEXT, tm_player_id TEXT, tm_name TEXT, match_method TEXT);
            INSERT INTO player_links VALUES ('espn-1', 'Jugador', 'tm-1', 'Jugador', 'manual');
        """)
        for fid in (1001, 1002):
            conn.execute("INSERT OR REPLACE INTO fixture_odds VALUES (?, ?, NULL, NULL)", (fid, json.dumps(ODDS)))
    return db_path


def _append(db_path, fid, day):
    time = f"2026-02-{day:02d}T19:00:00+00:00"
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "INSERT INTO fixtures SELECT ?, league_id, ?, season, status, home_id, home_team,"
            " away_id, away_team, home_corners, away_corners, home_yellows, away_yellows, home_reds,"
            " away_reds, home_goals, away_goals, raw_json, ? FROM fixtures WHERE fixture_id=1002",
            (fid, time, time),
        )
        conn.execute("INSERT INTO fixture_odds VALUES (?, ?, NULL, NULL)", (fid, json.dumps(ODDS)))


def _build(db_path, out, path, **options):
    return builder.build_big5_v2_dataset(
        db_path=db_path, out_path=out, ckpt_path=path,
        feature_version="v3", water_kappas="poisson", **options,
    )


def _assert_state_equal(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_state_equal(actual[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        assert type(actual) is type(expected)
        for item, other in zip(actual, expected, strict=True):
            _assert_state_equal(item, other)
    elif isinstance(expected, (float, np.floating)):
        # 浮点比较到位，包括带符号零和缺失值。
        assert np.float64(actual).tobytes() == np.float64(expected).tobytes()
    else:
        assert actual == expected


def _assert_paths(db, state, full):
    actual, expected = joblib.load(state), joblib.load(full)
    _assert_state_equal({k: v for k, v in actual.items() if k not in META},
                        {k: v for k, v in expected.items() if k not in META})
    as_of = pd.Timestamp("2026-02-08T19:40:00Z").to_pydatetime()
    matches = [{
        "fixture_id": 1999, "match_id": "5Dollar-1999", "kickoff_utc": "2026-02-08T20:00:00Z",
        "league": "西甲", "home": "Real Madrid", "away": "Barcelona", "odds_json": ODDS,
    }]
    options = dict(as_of_utc=as_of, db_path=db, use_context_cache=False, track="live",
                   feature_version="v3", kappa_profile="poisson")
    a = build_v2_prematch_rows(matches, ckpt_path=state, **options)
    b = build_v2_prematch_rows(matches, ckpt_path=full, **options)
    assert not a.empty
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_state_only_matches_full_through_append_rollback_and_noop(fixture_db, tmp_path, monkeypatch):
    db = fixture_db
    state, full = tmp_path / "only" / "state.joblib", tmp_path / "full" / "state.joblib"
    absent, parquet = tmp_path / "never_created.parquet", tmp_path / "full.parquet"
    plan_calls, signature_calls = [], []
    plan, signatures = builder._plan_incremental, builder._match_signatures

    def record_plan(*args):
        decision = plan(*args)
        plan_calls.append(decision["action"])
        return decision

    def record_signatures(cur, spine):
        signature_calls.append(set(spine["fixture_id"]))
        return signatures(cur, spine)

    monkeypatch.setattr(builder, "_plan_incremental", record_plan)
    monkeypatch.setattr(builder, "_match_signatures", record_signatures)

    def state_only(**kwargs):
        def forbidden(*args, **options):
            pytest.fail("检查点专用路径不得读写底表、展开跨季特征或计算事件输出")
        with monkeypatch.context() as m:
            m.setattr(pd, "read_parquet", forbidden)
            m.setattr(pd.DataFrame, "to_parquet", forbidden)
            m.setattr(builder, "build_multi_season_state", forbidden)
            m.setattr(events, "compute_event_edge_features", forbidden)
            m.setattr(builder, "align_tm_espn_players", forbidden)
            assert _build(db, absent, state, ckpt_only=True, **kwargs).empty
        assert not absent.exists()
        assert not (state.parent / "generation_manifest.json").exists()

    state_only()
    _build(db, parquet, full)
    _assert_paths(db, state, full)

    _append(db, 1003, 2)
    state_only(incremental=True)
    assert plan_calls[-1] == "append"
    assert signature_calls[-1] == {1002, 1003}
    _build(db, parquet, full)
    _assert_paths(db, state, full)

    # 延迟补录适用于已进入历史的旧场。追加新场不能被误判为纯尾部追加。
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE pitch_raw SET payload=? WHERE pitch_id='m_p002' AND kind='fixture'",
                     (json.dumps({"data": {"referee": {"name": "Late Referee"}}}),))
    _append(db, 1004, 3)
    state_only(incremental=True)
    assert plan_calls[-1] == "rollback"
    assert signature_calls[-1] == {1002, 1003, 1004}
    _build(db, parquet, full)
    _assert_paths(db, state, full)

    # 无新增时，14 天内的原地赛果修订也必须单独触发赛季回滚。
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE fixtures SET home_goals=home_goals+1 WHERE fixture_id=1002")
    state_only(incremental=True)
    assert plan_calls[-1] == "rollback"
    assert signature_calls[-1] == {1002, 1003, 1004}
    _build(db, parquet, full)
    _assert_paths(db, state, full)

    # 数据库文件代际相同时直接返回，连脊柱和逐场签名都无需读取。
    stamp = state.stat().st_mtime_ns
    with monkeypatch.context() as m:
        m.setattr(builder, "build_match_spine", lambda **_: pytest.fail("noop 不得重建脊柱"))
        state_only(incremental=True)
    assert state.stat().st_mtime_ns == stamp


@pytest.mark.parametrize("legacy_prefix", [False, True])
def test_incremental_preserves_s_tier_prefix_and_only_prices_new_rows(fixture_db, tmp_path, monkeypatch, legacy_prefix):
    db = fixture_db
    _append(db, 1003, 2)
    cutoff = "2026-02-01T19:00:00+00:00"
    state = tmp_path / "rolling.joblib"
    out = tmp_path / "rolling.parquet"
    prefix = _build(db, out, state, cutoff_utc=cutoff)
    assert prefix[COLUMNS].ne(0.0).any(axis=None)

    if legacy_prefix:
        # 模拟无 S 级列的旧代产物，同时保持正常配对清单契约。
        prefix.drop(columns=COLUMNS).to_parquet(out, index=False)
        builder._write_generation_manifest(out, state, state.parent, joblib.load(state)["reference_fp"])
    calls = []
    compute = events.compute_event_edge_features

    def record(frame, **kwargs):
        calls.append(set(frame.match_id))
        return compute(frame, **kwargs)

    monkeypatch.setattr(events, "compute_event_edge_features", record)
    appended = _build(db, out, state, incremental=True)
    assert calls == ([{1001, 1002}, {1003}] if legacy_prefix else [{1003}])
    full = _build(db, tmp_path / "all.parquet", tmp_path / "other" / "all.joblib")
    pd.testing.assert_frame_equal(
        appended.loc[appended.match_id.eq(1003), COLUMNS].reset_index(drop=True),
        full.loc[full.match_id.eq(1003), COLUMNS].reset_index(drop=True), check_exact=True,
    )
    # 无原始等效线的旧代产物只能按已公开精度补算，已有三列的产物则逐位保留。
    expected_prefix = compute(prefix, db_path=db) if legacy_prefix else prefix[COLUMNS]
    assert expected_prefix.ne(0.0).any(axis=None)
    pd.testing.assert_frame_equal(
        appended.loc[appended.match_id.isin(prefix.match_id), COLUMNS].reset_index(drop=True),
        expected_prefix, check_exact=True,
    )
