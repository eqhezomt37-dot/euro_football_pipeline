"""可重复枚举与小库验证模型、时间、缓存和结算合同。"""
from __future__ import annotations

from contextlib import closing
from datetime import timedelta
from decimal import Decimal, localcontext
from random import Random
import json
import pickle
import sqlite3

import joblib
import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.slow

from core.common import FIVEDOLLAR_LEAGUES
from core.settlement import LABELS, SCORE_UNIT, settle, settle_corner_handicap
from model.features import v32_new_features as events
from test_ckpt_only_parity import fixture_db


def _t(value):
    return pd.Timestamp(value, tz="UTC")


def _fixture(conn, fid, kickoff, *, status="finished", score=1, home="A", away="B", late=None):
    conn.execute("INSERT INTO fixtures VALUES (?, ?, ?, '25/26', ?, ?, ?, ?, ?, ?, 0, 0, 0, 0, 0, 0, 0, ?)",
                 (fid, FIVEDOLLAR_LEAGUES["英超"], kickoff.isoformat(), status,
                  home, home, away, away, score, late.isoformat() if late is not None else None))
    stream = [{"minute": 10 + i, "team": "home", "type": "goal"} for i in range(score)]
    conn.execute("INSERT INTO fixture_events VALUES (?, ?)", (str(fid), json.dumps(stream)))


def _event_db(path):
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript("""
            CREATE TABLE fixtures(fixture_id INTEGER PRIMARY KEY, league_id INTEGER, kickoff_utc TEXT,
                season TEXT, status TEXT, home_id TEXT, home_team TEXT, away_id TEXT, away_team TEXT,
                home_goals INTEGER, away_goals INTEGER, home_corners INTEGER, away_corners INTEGER,
                home_yellows INTEGER, away_yellows INTEGER, home_reds INTEGER, away_reds INTEGER, actual_end_at TEXT);
            CREATE TABLE fixture_events(fixture_id TEXT PRIMARY KEY, events_json TEXT);
        """)


def _target(fid, kickoff, *, home="A", away="B"):
    return {
        "match_id": fid, "league": "英超", "kickoff_utc": kickoff.isoformat(), "home_team": home, "away_team": away,
        "mcat": "goal", "kind": "total", "market_key": "goal_line", "side_tag": "over", "is_half": False,
        "line": 2.5, "eff_line": 2.5, "imp_1x2_h_prob": .42, "imp_1x2_d_prob": .27, "imp_1x2_gap": .11,
    }


def test_f09_is_invariant_to_unrelated_games_and_target_status(tmp_path):
    db = tmp_path / "f09.sqlite3"
    _event_db(db)
    kickoff = _t("2026-02-06 21:45")
    target = pd.DataFrame([_target(30, kickoff)])
    cutoff = kickoff - timedelta(minutes=20)
    with closing(sqlite3.connect(db)) as conn, conn:
        _fixture(conn, 10, _t("2026-02-06 19:00"))
        _fixture(conn, 30, kickoff)
    expected = events.compute_event_edge_features(target, db_path=db, as_of_utc={30: cutoff})
    with closing(sqlite3.connect(db)) as conn, conn:
        _fixture(conn, 20, _t("2026-02-06 21:35"), home="C", away="D")
    pd.testing.assert_frame_equal(expected, events.compute_event_edge_features(target, db_path=db, as_of_utc={30: cutoff}),
                                  check_exact=True)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE fixtures SET status='scheduled' WHERE fixture_id=30")
    pd.testing.assert_frame_equal(expected, events.compute_event_edge_features(target, db_path=db, as_of_utc=cutoff),
                                  check_exact=True)
    matured = events.compute_event_edge_features(target, db_path=db, as_of_utc=_t("2026-02-06 21:30"))
    assert expected["state_adj_event_edge"].item() != matured["state_adj_event_edge"].item()


def test_f14_respects_per_match_cutoffs_and_actual_availability(tmp_path):
    db = tmp_path / "f14.sqlite3"
    _event_db(db)
    first, second = _t("2026-03-01 00:10"), _t("2026-03-01 03:00")
    first_cutoff, second_cutoff = first - timedelta(minutes=20), second - timedelta(minutes=20)
    targets = pd.DataFrame([_target(1001, first), _target(1002, second)])
    cutoffs = {1001: first_cutoff, 1002: second_cutoff}
    rng = Random(931)
    with closing(sqlite3.connect(db)) as conn, conn:
        for i in range(120):
            _fixture(conn, i + 1, _t("2026-02-01") + timedelta(hours=4*i), score=rng.randrange(5))
        _fixture(conn, 1001, first, status="scheduled")
        _fixture(conn, 1002, second, status="scheduled")
    before = events.compute_event_edge_features(targets, db_path=db, as_of_utc=cutoffs)
    with closing(sqlite3.connect(db)) as conn, conn:
        # 这场赛果 23:55 才成熟，落在第一个决策与 UTC 月初之间。
        _fixture(conn, 501, _t("2026-02-28 21:25"), score=6)
        # 显式晚完赛覆盖 150 分钟下限，即使比赛本身开球很早。
        _fixture(conn, 502, _t("2026-02-28 12:00"), score=8, late=_t("2026-03-01 06:00"))
    after = events.compute_event_edge_features(targets, db_path=db, as_of_utc=cutoffs)
    assert before["ad_event_edge"].iloc[0] != 0.0
    pd.testing.assert_series_equal(before.iloc[0], after.iloc[0], check_exact=True)
    assert before["ad_event_edge"].iloc[1] != after["ad_event_edge"].iloc[1]
    for i, cutoff in enumerate(cutoffs.values()):
        single = events.compute_event_edge_features(targets.iloc[[i]], db_path=db, as_of_utc=cutoff)
        pd.testing.assert_frame_equal(after.iloc[[i]].reset_index(drop=True), single, check_exact=True)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("DELETE FROM fixtures WHERE fixture_id=502")
    without_late = events.compute_event_edge_features(targets, db_path=db, as_of_utc=cutoffs)
    pd.testing.assert_frame_equal(after, without_late, check_exact=True)


@pytest.mark.parametrize("use_joblib", [False, True])
def test_pickle_checkpoint_keeps_type_order_and_float_bits(tmp_path, use_joblib):
    from model.features.v2_prematch import _load_checkpoint

    path = tmp_path / "state.joblib"
    state = {"ckpt_schema_ver": 5, "history_buffer": {"watermark": None, "applied": [], "pending": []},
             "max_processed_kickoff_utc": None,
             "float_bits": np.array([0x8000_0000_0000_0000, 0x7FF8_0000_0000_0003, 0x3FE0_0000_0000_0000],
                                    dtype=np.uint64).view(np.float64),
             "id": np.int64(4_294_967_294), "ordered": {"b": (None,), "a": [4]}}
    if use_joblib:
        joblib.dump(state, path, compress=3)
    else:
        with path.open("wb") as handle:
            pickle.dump(state, handle, protocol=pickle.HIGHEST_PROTOCOL)
    reference, result = joblib.load(path), _load_checkpoint(path)
    assert list(result) == list(reference)
    assert list(result["ordered"]) == list(reference["ordered"])
    assert type(result["id"]) is type(reference["id"])
    assert result["float_bits"].dtype == reference["float_bits"].dtype
    assert result["float_bits"].tobytes() == reference["float_bits"].tobytes()
    assert {k: v for k, v in result.items() if k != "float_bits"} == {
        k: v for k, v in reference.items() if k != "float_bits"
    }


def _decimal_reference(value, line, side):
    value, line = Decimal(str(value)), Decimal(str(line))
    lines = [line - Decimal("0.25"), line + Decimal("0.25")] if abs(line) % 1 in {
        Decimal("0.25"), Decimal("0.75")
    } else [line]
    sign = 1 if side == "over" else -1
    points = [sign * ((value > split) - (value < split)) for split in lines]
    return LABELS[sum(points) / len(points)]


def test_integer_grid_matches_decimal_and_opposite_side():
    for actual in range(-40, 61):
        for tick in range(-245, 246):
            line = tick / 4
            dec_line = Decimal(tick) / 4
            over = settle(actual, line, "over")
            under = settle(float(actual), dec_line, "under")
            assert over == _decimal_reference(actual, line, "over")
            assert under == _decimal_reference(actual, dec_line, "under")
            assert settle(Decimal(actual), dec_line, "over") == over
            assert SCORE_UNIT[over] == -SCORE_UNIT[under]
            if tick % 2:
                legs = [SCORE_UNIT[settle(actual, line + step)] for step in (-0.25, 0.25)]
                assert SCORE_UNIT[over] == sum(legs) / 2
            else:
                assert settle(actual, int(line) if tick % 4 == 0 else line) == over
    rng = Random(766)
    for _ in range(400):
        a, b, tick = rng.randrange(20), rng.randrange(20), rng.randrange(-48, 49)
        val = rng.uniform(-8, 16)
        assert settle(val, tick / 4) == _decimal_reference(val, tick / 4, "over")
        assert SCORE_UNIT[settle_corner_handicap(a, b, tick / 4)] == -SCORE_UNIT[
            settle_corner_handicap(a, b, tick / 4, "away")]


def test_settlement_large_and_decimal_context_fallback():
    for actual, line in (
        (2**53 + 1, 2**53), (2**53, 2**53 + 1),
        (10**325, 1), (-10**325, -1),
    ):
        assert settle(actual, line) == _decimal_reference(actual, line, "over")
    with localcontext() as context:
        context.prec = 4
        assert settle(1000, 999.75) == _decimal_reference(1000, 999.75, "over")


@pytest.mark.parametrize("pairs", [["A"] * 4, ["A", "B", "A", "B", "A", "B", "A", "B"]])
def test_e0_refuses_invalid_pairs_even_in_cached_path(pairs):
    from model.core import v2_engine

    frame = pd.DataFrame({"pair_id": pairs, "mcat": "goal", "kind": "total", "is_half": 0})
    package = {"view_models": {}, "fallback_models": {}, "family_weights": {}, "views": ()}
    with pytest.raises(ValueError, match="最多允许 2 行"):
        v2_engine._predict_view_family_duals(package, frame, ctx_cache={})


@pytest.mark.parametrize("weights", [{}, {"f1": 0.0}, {"f1": -1, "f2": 0}])
def test_raw_oof_refuses_no_positive_family_weight(weights):
    from model.core.raw_oof_store import combine_view_family_duals

    with pytest.raises(ValueError, match="权重"):
        combine_view_family_duals(pd.DataFrame({"match_id": [1]}), {}, ["L1c"], weights)


def test_tm_snapshot_cutoff_uses_utc_instants(tmp_path):
    from model.features.v2_prematch import _load_tm_absences

    db = tmp_path / "tm.sqlite3"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.executescript("""
            CREATE TABLE tm_absences_snapshot(snapshot_date TEXT, tm_player_id TEXT, absence_type TEXT,
                until_date TEXT, fetched_at TEXT);
            CREATE TABLE tm_player_absences_history(tm_player_id TEXT, absence_type TEXT, from_date TEXT,
                until_date TEXT);
        """)
        conn.executemany("INSERT INTO tm_absences_snapshot VALUES ('2026-02-01', ?, 'Injury', '2026-02-19', ?)",
                         [("z", "2026-02-01T12:00:00Z"), ("offset", "2026-02-01T20:00:00+08:00"),
                          ("late", "2026-02-01T12:00:00.000001Z"), ("early", "2026-02-01T11:59:59Z")])
        conn.executemany("INSERT INTO tm_player_absences_history VALUES (?, 'Injury', ?, '2026-02-19')",
                         [("z", "2026-01-28"), ("offset", "2026-01-25")])
        found = _load_tm_absences(conn.cursor(), "v3", _t("2026-02-01 12:00").to_pydatetime())
        assert set(found) == {"z", "offset", "early"}
        assert found["z"] == [("2026-01-28", "2026-02-19", "inj")]
        assert found["offset"] == [("2026-01-25", "2026-02-19", "inj")]


def test_live_schedule_uses_same_maturity_gate(fixture_db, tmp_path, monkeypatch):
    from model.features import v2_prematch as live

    state = tmp_path / "schedule_state.joblib"
    joblib.dump({}, state)
    kickoff = _t("2026-02-03 20:00")
    as_of = kickoff - timedelta(minutes=20)
    schedule_cutoff = as_of - timedelta(minutes=150)
    def schedule(_cursor, _teams, _start, _end, target_cn_names=None):
        prior = [(schedule_cutoff.to_pydatetime(), "league"), (as_of.to_pydatetime(), "league")]
        from core.team_lookup import translate_name
        return {translate_name("Real Madrid", league="西甲"): prior}

    monkeypatch.setattr(live, "_load_schedule_window", schedule)
    original = live.compute_schedule_load
    calls = []

    def record(items, dates, target, cutoff):
        answer = original(items, dates, target, cutoff)
        calls.append((cutoff, answer))
        return answer

    monkeypatch.setattr(live, "compute_schedule_load", record)
    matches = [{
        "fixture_id": 9999, "match_id": "5Dollar-9999", "kickoff_utc": kickoff.isoformat(),
        "league": "西甲", "home": "Real Madrid", "away": "Barcelona",
        "odds_json": {"goal_line": {"closing": {"line": 2.5, "over": 1.9, "under": 1.9}}},
    }]
    rows = live.build_v2_prematch_rows(
        matches, db_path=fixture_db, ckpt_path=state, as_of_utc=as_of.to_pydatetime(),
        feature_version="v3", use_context_cache=False, include_event_edges=False)
    assert not rows.empty
    assert len(calls) == 2
    assert all(cutoff == schedule_cutoff for cutoff, _ in calls)
    assert calls[0][1][1:3] == (1.0, 1.0)


def test_large_cache_rejects_wal_only_score_swap_and_same_length_payload(tmp_path, monkeypatch):
    from model.features import v2_prematch as live
    from test_p2_prematch_speed_e0 import _spine

    db = tmp_path / "large.sqlite3"
    ckpt = tmp_path / "history.joblib"
    rows = _spine().iloc[:1].reset_index(drop=True)
    rows.loc[0, ["home_goals", "away_goals"]] = [2, 1]
    cutoff = _t("2025-01-05").to_pydatetime()
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript("""
            CREATE TABLE fixtures(fixture_id INTEGER PRIMARY KEY, status TEXT, kickoff_utc TEXT,
                home_goals INTEGER, away_goals INTEGER, raw_json TEXT, updated_at TEXT);
            CREATE TABLE context_raw(source TEXT, kind TEXT, match_id TEXT, payload TEXT, updated_at TEXT);
            CREATE TABLE padding(payload BLOB);
            INSERT INTO padding VALUES (zeroblob(11010048));
            INSERT INTO fixtures VALUES (1, 'finished', '2025-01-01T12:00:00+00:00', 2, 1, '{}', '2025-01-02');
            INSERT INTO context_raw VALUES ('PitchAPI', 'referee', 'p1', '{"referee":"ref_A"}', '2025-01-02');
        """)
        assert db.stat().st_size > 10 * 1024 * 1024
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        conn.execute("PRAGMA wal_autocheckpoint=0")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        original_main = (db.stat().st_size, db.stat().st_mtime_ns)

        live._load_context_states(rows, db, ckpt, cutoff)
        assert live._try_fast_context_hit(db, ckpt, cutoff) is not None
        # 写入无关赛前赔率/赛程表（如 sync_presnap）虽会改变 SQLite 文件代际，大库仍必须秒级热命中。
        with conn:
            conn.execute("CREATE TABLE IF NOT EXISTS odds_snapshots(id INTEGER PRIMARY KEY, payload TEXT)")
            conn.execute("INSERT INTO odds_snapshots VALUES (1, '{\"card_line\":4.5}')")
        assert live._try_fast_context_hit(db, ckpt, cutoff) is not None

        # 修改完赛比分必须改变历史表轻量指纹并触发缓存失效。
        before = live._context_db_fingerprint(conn, include_payload_len=False)["fixtures"]
        with conn:
            conn.execute("UPDATE fixtures SET home_goals=1, away_goals=2 WHERE fixture_id=1")
        assert (db.stat().st_size, db.stat().st_mtime_ns) == original_main
        assert before != live._context_db_fingerprint(conn, include_payload_len=False)["fixtures"]
        assert live._try_fast_context_hit(db, ckpt, cutoff) is None

        # 上游增量更新 context_raw（更新时间戳或新增行）必须触发缓存失效。
        rows.loc[0, ["home_goals", "away_goals"]] = [1, 2]
        live._load_context_states(rows, db, ckpt, cutoff)
        assert live._try_fast_context_hit(db, ckpt, cutoff) is not None
        with conn:
            conn.execute("UPDATE context_raw SET payload=REPLACE(payload, 'ref_A', 'ref_B'), updated_at='2025-01-03'")
        assert live._try_fast_context_hit(db, ckpt, cutoff) is None

        # 完赛历史字段被修订且同时追加新完赛场，因 finished_spine 前缀变化必须从头重建裁判状态。
        combined = _spine().iloc[:2].reset_index(drop=True)
        combined.loc[0, ["home_goals", "away_goals"]] = [2, 2]
        with conn:
            conn.execute("UPDATE fixtures SET home_goals=2, away_goals=2 WHERE fixture_id=1")
            conn.execute("UPDATE context_raw SET payload=REPLACE(payload, 'ref_B', 'ref_C'), updated_at='2025-01-04'")
            conn.execute("INSERT INTO fixtures VALUES (2, 'finished', ?, 1, 1, '{}', NULL)", (combined.loc[1, "kickoff_utc"],))
        original = live.compute_match_referee_features
        observed = []

        def record(frame, **kwargs):
            observed.append((frame.fixture_id.tolist(), kwargs.get("init_state")))
            return original(frame, **kwargs)

        monkeypatch.setattr(live, "compute_match_referee_features", record)
        live._load_context_states(combined, db, ckpt, cutoff)
        assert observed == [([1, 2], None)]


def test_history_digest_ignores_only_unrelated_snapshots():
    from model.features.match_spine import event_history_digest
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.executescript("""
            CREATE TABLE fixtures(fixture_id INTEGER PRIMARY KEY, home_goals INTEGER, away_goals INTEGER);
            CREATE TABLE fixture_events(fixture_id INTEGER PRIMARY KEY, events_json TEXT, fetched_at TEXT);
            CREATE TABLE lineup_snapshots(payload TEXT);
            INSERT INTO fixtures VALUES(1, 2, 1);
            INSERT INTO fixture_events VALUES(1, '[]', '2026-12-01'), (2, '[]', '2026-12-10');
        """)
        first = event_history_digest(conn)
        conn.execute("INSERT INTO lineup_snapshots VALUES ('new')")
        assert event_history_digest(conn) == first
        # 修订早期记录，即便全表最大采集时间不变也必须失效。
        conn.execute("UPDATE fixture_events SET fetched_at='2026-12-02' WHERE fixture_id=1")
        revised = event_history_digest(conn)
        assert revised != first
        conn.execute("UPDATE fixtures SET home_goals=1, away_goals=2")
        assert revised != event_history_digest(conn)
        conn.execute("CREATE TABLE fixture_revisions(fixture_id INTEGER, old_kickoff TEXT)")
        before = event_history_digest(conn)
        conn.execute("INSERT INTO fixture_revisions VALUES(1, '2025-12-01')")
        assert before != event_history_digest(conn)


def test_f2_eligible_rows_slow_and_fast_cache_agree_on_null_red(tmp_path, monkeypatch):
    """红牌字段缺失但犯规黄牌齐全的历史行，F2 慢路径与冷/热缓存必须完全一致（均不视作 0 红牌）。"""
    import sqlite3
    from contextlib import closing
    from model.features import v33_micro_features as mf

    db = tmp_path / "f2_large.sqlite3"
    cache_path = tmp_path / "f2_cache.joblib"
    monkeypatch.setattr(mf, "_F2_STATE_CACHE", cache_path)
    # 构造正常周度历史（每队每周至多 1 场），其中 1 场 hr=NULL 检验快慢一致性
    fd_rows = [
        (1, "英超", "2025-01-01T15:00:00+00:00", "TeamA", "TeamC", 10, 12, 2, 2, 0, 0),
        (2, "英超", "2025-01-08T15:00:00+00:00", "TeamA", "TeamD", 11, 11, 2, 1, 0, 0),
        (3, "英超", "2025-01-15T15:00:00+00:00", "TeamA", "TeamE", 10, 10, 1, 2, 0, 0),
        (4, "英超", "2025-01-22T15:00:00+00:00", "TeamB", "TeamC", 12, 10, 2, 2, 0, 0),
        (5, "英超", "2025-01-29T15:00:00+00:00", "TeamB", "TeamD", 11, 11, 2, 2, 0, 0),
        (6, "英超", "2025-02-05T15:00:00+00:00", "TeamB", "TeamE", 12, 10, 2, 1, 0, 0),
        (7, "英超", "2025-02-12T15:00:00+00:00", "TeamA", "TeamB", 25, 25, 4, 4, None, 0),
    ]
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript("""
            CREATE TABLE fd_matches(match_id INTEGER, league TEXT, kickoff_utc TEXT, home_team TEXT, away_team TEXT,
                hf REAL, af REAL, hy REAL, ay REAL, hr REAL, ar REAL, hs REAL, as_ REAL, hc REAL, ac REAL, referee TEXT);
            CREATE TABLE web_odds_5d(fixture_id INTEGER, fd_match_id INTEGER);
            CREATE TABLE padding(payload BLOB);
            INSERT INTO padding VALUES (zeroblob(1500000));
        """)
        conn.executemany(
            "INSERT INTO fd_matches(match_id,league,kickoff_utc,home_team,away_team,hf,af,hy,ay,hr,ar) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            fd_rows,
        )
        conn.commit()
    dec = pd.DataFrame([{
        "match_id": "999", "snapshot_id": "999", "track": "live", "decision_as_of_utc": "2025-02-20T14:40:00+00:00",
        "kickoff_utc": "2025-02-20T15:00:00+00:00", "league": "英超", "home_team": "TeamA", "away_team": "TeamB",
        "mcat": "card", "kind": "total", "market_key": "card_line", "side_tag": "over",
        "target_team": "", "line": 4.5, "is_half": 0,
    }])
    with closing(sqlite3.connect(db)) as conn:
        fd_df = pd.read_sql_query("SELECT * FROM fd_matches", conn)
    assert int(mf.eligible_fd_f2_rows(fd_df).sum()) == 6
    slow = mf.compute_micro_features(dec, fd_df, web_odds=pd.DataFrame(columns=["fixture_id", "fd_match_id"]))
    cold = mf.build_f2_features(dec, db_path=db)
    cached = joblib.load(cache_path)["db_stat"]
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE lineup_snapshots(payload TEXT)")
        conn.execute("INSERT INTO lineup_snapshots VALUES('new')")
    hot = mf.build_f2_features(dec, db_path=db)
    assert joblib.load(cache_path)["db_stat"] == cached
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE fd_matches SET hf=22 WHERE match_id=1")
    mf.build_f2_features(dec, db_path=db)
    assert joblib.load(cache_path)["db_stat"] != cached
    assert cache_path.is_file()
    v_slow = float(slow.loc[0, "foul_supply_demand_edge"])
    assert abs(v_slow - float(cold.loc[0, "foul_supply_demand_edge"])) < 1e-10
    assert abs(v_slow - float(hot.loc[0, "foul_supply_demand_edge"])) < 1e-10


def test_prob_head_dual_symmetry_and_validate_metadata():
    """使用严格奇对称 score_raw_odd 时，整数盘对偶两侧必须满足 P_+(U>=0)+P_-(U>=0)=1+P(U=0) 且共享走盘概率。"""
    from model.core.settlement_probability_head import SettlementProbabilityHead

    rng = np.random.default_rng(7)
    n = 300
    z = rng.normal(0.0, 1.2, size=n)
    p_win = 1.0 / (1.0 + np.exp(-0.9 * z))
    u = np.where(rng.random(n) < 0.18, 0.0, np.where(rng.random(n) < p_win, 1.0, -1.0))
    train_df = pd.DataFrame({
        "match_id": [str(i) for i in range(n)],
        "mcat": ["corner"] * n,
        "z": z,
        "line": [8.0] * n,
        "side_tag": ["over"] * n,
        "hk_odds": [0.90] * n,
        "is_half": [0] * n,
        "unit": u,
    })
    head = SettlementProbabilityHead(min_matches=100, c=0.5).fit(train_df)
    pair = pd.DataFrame([
        {"mcat": "corner", "z": -2.5, "line": 8.0, "side_tag": "over", "hk_odds": 0.90, "is_half": 0},
        {"mcat": "corner", "z": +2.5, "line": 8.0, "side_tag": "under", "hk_odds": 0.90, "is_half": 0},
    ])
    pred = head.predict(pair)
    r0, r1 = float(pred.loc[0, "r"]), float(pred.loc[1, "r"])
    assert abs(r0 - r1) < 1e-10
    assert abs((float(pred.loc[0, "p_unb"]) + float(pred.loc[1, "p_unb"])) - (1.0 + r0)) < 1e-10
    ok_empty, _ = SettlementProbabilityHead.validate_metadata({})
    ok_good, _ = SettlementProbabilityHead.validate_metadata({"base_score_definition": "raw_odd_v1"})
    ok_bad, _ = SettlementProbabilityHead.validate_metadata({"base_score_definition": "legacy_policy"})
    assert ok_empty and ok_good and not ok_bad


def test_canonical_prefix_centerer_invariants():
    """冻结前缀中心化须满足：严格反对称、单场多合同只计一次、hcap 不动、常量列不爆炸。"""
    from model.core.canonical_center import CanonicalPrefixCenterer

    # 比赛 1 展开 10 个合同（ref=10.0），比赛 2 仅 1 个合同（ref=20.0），等权唯一比赛均值应为 15.0 而非 10.9
    rows = []
    for i in range(10):
        rows.append({"match_id": 1, "league": "英超", "mcat": "card", "kind": "total", "is_half": 0,
                     "side_tag": "over", "ref_cards_bayes": 10.0, "xm_half_cor_ratio": 0.48})
        rows.append({"match_id": 1, "league": "英超", "mcat": "card", "kind": "total", "is_half": 0,
                     "side_tag": "under", "ref_cards_bayes": -10.0, "xm_half_cor_ratio": -0.48})
    rows.extend([
        {"match_id": 2, "league": "英超", "mcat": "card", "kind": "total", "is_half": 0,
         "side_tag": "over", "ref_cards_bayes": 20.0, "xm_half_cor_ratio": 0.48},
        {"match_id": 2, "league": "英超", "mcat": "card", "kind": "total", "is_half": 0,
         "side_tag": "under", "ref_cards_bayes": -20.0, "xm_half_cor_ratio": -0.48},
        # hcap 行必须原封不动
        {"match_id": 3, "league": "英超", "mcat": "card", "kind": "hcap", "is_half": 0,
         "side_tag": "home", "ref_cards_bayes": 1.23, "xm_half_cor_ratio": 0.55},
    ])
    tr = pd.DataFrame(rows)
    centerer = CanonicalPrefixCenterer(cols=("ref_cards_bayes", "xm_half_cor_ratio"), shrink_k=0.0).fit(tr)
    mu_ref, _ = centerer.global_stats_["ref_cards_bayes"]
    assert abs(mu_ref - 15.0) < 1e-9

    va = pd.DataFrame([
        {"match_id": 9, "league": "英超", "mcat": "card", "kind": "total", "is_half": 0,
         "side_tag": "over", "ref_cards_bayes": 18.0, "xm_half_cor_ratio": 0.48},
        {"match_id": 9, "league": "英超", "mcat": "card", "kind": "total", "is_half": 0,
         "side_tag": "under", "ref_cards_bayes": -18.0, "xm_half_cor_ratio": -0.48},
        {"match_id": 10, "league": "英超", "mcat": "card", "kind": "hcap", "is_half": 0,
         "side_tag": "home", "ref_cards_bayes": 1.23, "xm_half_cor_ratio": 0.55},
    ])
    out = centerer.transform(va)
    # 1) 双边严格反对称
    assert abs(float(out.loc[0, "ref_cards_bayes"]) + float(out.loc[1, "ref_cards_bayes"])) < 1e-12
    assert float(out.loc[0, "ref_cards_bayes"]) > 0.0  # 18 > 15
    # 2) 零方差常量列不得除零爆炸
    assert np.isfinite(out["xm_half_cor_ratio"]).all() and abs(float(out.loc[0, "xm_half_cor_ratio"])) < 1e-9
    # 3) hcap 保持原值
    assert abs(float(out.loc[2, "ref_cards_bayes"]) - 1.23) < 1e-12
