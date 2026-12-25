"""V4 定向赛程补库的窄窗口、来源过滤和只新增合同。"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import sqlite3

from dataprep.backfill_fixtures import SEASON_WINDOWS, build_windows, fetch_candidates, insert_missing


def _fixture(fid=3_500_000_001, league_id=3614399544, kickoff="2026-04-19T12:00:00+00:00",
             home_id=868438440, away_id=509501798, score=(1, 3), status="finished"):
    return {
        "id": fid,
        "league": {"id": league_id},
        "kickoff_utc": kickoff,
        "status": status,
        "teams": {"home": {"id": home_id, "name": "Home"}, "away": {"id": away_id, "name": "Away"}},
        "goals": {"home": score[0], "away": score[1]},
    }


def _db():
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE fixtures (
            fixture_id INTEGER PRIMARY KEY, league_id INTEGER, kickoff_utc TEXT,
            season TEXT, status TEXT, home_id INTEGER, home_team TEXT,
            away_id INTEGER, away_team TEXT, home_corners INTEGER, away_corners INTEGER,
            home_yellows INTEGER, away_yellows INTEGER, home_reds INTEGER, away_reds INTEGER,
            home_goals INTEGER, away_goals INTEGER, raw_json TEXT, fetched_at TEXT
        );
    """)
    return conn


def test_5dollar_season_windows_keep_inclusive_utc_boundaries():
    # 19/20 疫情复赛延长，但相邻赛季仍无缺口、无重复秒。
    windows = list(SEASON_WINDOWS.values())
    for (_, end), (next_start, _) in zip(windows, windows[1:]):
        assert datetime.fromisoformat(end) + timedelta(seconds=1) == datetime.fromisoformat(next_start)
    assert SEASON_WINDOWS["19/20"][1] == "2020-08-19T23:59:59Z"
    assert SEASON_WINDOWS["20/21"][0] == "2020-08-20T00:00:00Z"


def test_windows_are_limited_to_confirmed_date_and_competition_scope():
    windows = build_windows(datetime(2026, 12, 19, tzinfo=timezone.utc))
    current = [w for w in windows if w.season == "26/27"]
    old = [w for w in windows if w.season == "25/26"]
    assert len(current) == 5
    assert {w.league for w in current} == {"英超", "西甲", "意甲", "德甲", "法甲"}
    assert all(w.start == datetime(2026, 12, 8, tzinfo=timezone.utc) for w in current)
    assert len(old) == 1 and old[0].league == "法甲"
    assert old[0].target_fixtures == (
        (868438440, 509501798, 1, 3),
        (2446757790, 3330370276, 1, 1),
        (3742904027, 3603874470, 0, 3),
    )
    assert old[0].start == datetime(2026, 4, 19, tzinfo=timezone.utc)
    season_end = datetime.fromisoformat(SEASON_WINDOWS["26/27"][1].replace("Z", "+00:00"))
    future_windows = [w for w in build_windows(datetime(2030, 1, 1, tzinfo=timezone.utc)) if w.season == "26/27"]
    assert len(future_windows) == 5
    assert all(w.end == season_end for w in future_windows)


def test_fetch_filters_unfinished_wrong_league_window_and_unrelated_pair():
    wanted = _fixture()
    rejected = [
        _fixture(4_000_000_001, status="scheduled"),
        _fixture(4_000_000_002, league_id=4160026622),
        _fixture(4_000_000_003, kickoff="2026-04-20T12:00:00+00:00"),
        _fixture(4_000_000_004, home_id=33, away_id=34),
    ]

    class Client:
        def __init__(self):
            self.calls = []

        def get(self, path, **params):
            self.calls.append((path, params))
            return {"data": [wanted, *rejected], "pagination": {"has_more": False}}

    windows = (next(w for w in build_windows(datetime(2026, 12, 19, tzinfo=timezone.utc))
                    if w.season == "25/26"),)
    client = Client()
    result = fetch_candidates(client, windows)
    assert result == [("25/26", wanted)]
    assert len(client.calls) == 1
    assert client.calls[0][1]["status"] == "finished"


def test_fetch_excludes_known_bad_spanish_fixture_id():
    bad = _fixture(4_019_389_726, league_id=4212821298, kickoff="2026-12-09T15:59:32Z")
    good = _fixture(4_019_389_727, league_id=4212821298, kickoff="2026-12-09T16:00:00Z",
                    home_id=17, away_id=18)

    class Client:
        def get(self, path, **params):
            return {"data": [bad, good], "pagination": {"has_more": False}}

    windows = tuple(w for w in build_windows(datetime(2026, 12, 19, tzinfo=timezone.utc))
                    if w.season == "26/27")
    result = fetch_candidates(Client(), windows)
    assert result == [("26/27", good)]


def test_insert_only_preserves_existing_and_accepts_large_unsigned_ids():
    conn = _db()
    existing = _fixture(3_500_000_001)
    from core.common import save_fixture
    save_fixture(conn, existing, "25/26")
    old_raw = conn.execute("SELECT raw_json FROM fixtures WHERE fixture_id=?", (existing["id"],)).fetchone()[0]

    new = _fixture(3_500_000_002, home_id=17, away_id=18)
    inserted = insert_missing(conn, [("25/26", existing), ("25/26", new)])
    assert inserted == [new["id"]]
    assert conn.execute("SELECT COUNT(*) FROM fixtures").fetchone()[0] == 2
    assert conn.execute("SELECT raw_json FROM fixtures WHERE fixture_id=?", (existing["id"],)).fetchone()[0] == old_raw
    assert insert_missing(conn, [("25/26", existing), ("25/26", new)]) == []
    assert conn.execute("SELECT COUNT(*) FROM fixtures").fetchone()[0] == 2


def test_existing_id_with_conflicting_fixture_identity_aborts_without_writes():
    conn = _db()
    from core.common import save_fixture
    save_fixture(conn, _fixture(), "25/26")
    conn.commit()
    before = conn.execute("SELECT raw_json FROM fixtures").fetchone()[0]
    conflict = _fixture()
    conflict["teams"] = {"home": {"id": 99, "name": "Other"}, "away": {"id": 98, "name": "Else"}}
    try:
        insert_missing(conn, [("25/26", conflict), ("25/26", _fixture(3_500_000_003))])
    except ValueError as exc:
        assert "拒绝覆盖" in str(exc)
    else:
        raise AssertionError("conflicting source identity must fail closed")
    assert conn.execute("SELECT COUNT(*) FROM fixtures").fetchone()[0] == 1
    assert conn.execute("SELECT raw_json FROM fixtures").fetchone()[0] == before


def test_same_team_same_utc_day_conflict_aborts_the_whole_batch():
    conn = _db()
    first = _fixture()
    other = _fixture(3_500_000_003, home_id=868438440, away_id=70, score=(0, 2))
    try:
        insert_missing(conn, [("25/26", first), ("25/26", other)])
    except ValueError as exc:
        assert "同一 UTC 日" in str(exc)
    else:
        raise AssertionError("a team cannot be inserted twice on the same UTC day")
    assert conn.execute("SELECT COUNT(*) FROM fixtures").fetchone()[0] == 0


def test_insert_missing_rejects_known_bad_spanish_fixture_id():
    conn = _db()
    bad = _fixture(4_019_389_726, league_id=4212821298, kickoff="2026-12-09T15:59:32Z")
    try:
        insert_missing(conn, [("26/27", bad)])
    except ValueError as exc:
        assert "已知异常 fixture 已隔离" in str(exc)
    else:
        raise AssertionError("known bad Spanish fixture must fail closed")
    assert conn.execute("SELECT COUNT(*) FROM fixtures").fetchone()[0] == 0
