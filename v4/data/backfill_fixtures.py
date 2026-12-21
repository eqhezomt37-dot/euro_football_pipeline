"""受限补回 5Dollar 完赛赛程；网络与写库都只能由显式调用方注入。"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[2] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core.common import FIXTURE_OVERRIDES, FIVEDOLLAR_LEAGUES, save_fixture
from ingest.sync_ultra_5dollar import SEASON_WINDOWS

# 该 5Dollar 西甲源 ID 报 12/09 15:59:32Z；ESPN 与 PitchAPI 核实 Rayo–Athletic 为 19:00Z。
# 保留原始源时间并隔离此 ID，不用其他来源时间覆盖。
BLOCKED_FIXTURES = {("26/27", FIVEDOLLAR_LEAGUES["西甲"], 4019389726)}


@dataclass(frozen=True)
class Window:
    league: str
    league_id: int
    season: str
    start: datetime
    end: datetime
    target_fixtures: tuple[tuple[int, int, int, int], ...] | None = None


def _utc(value: str | datetime) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00")) if isinstance(value, str) else value
    if parsed.tzinfo is None:
        raise ValueError("时间必须包含时区")
    return parsed.astimezone(timezone.utc)


def _is_blocked(season: str, league_id: int, fid: int) -> bool:
    return (season, league_id, fid) in BLOCKED_FIXTURES


def build_windows(now_utc: datetime) -> tuple[Window, ...]:
    """只生成已确认的法甲三场补查窗口和 2026-12-08 之后的五大窗口。"""
    season_end = _utc(SEASON_WINDOWS["26/27"][1])
    now_utc = min(_utc(now_utc), season_end)
    windows = []
    for league in ("英超", "西甲", "意甲", "德甲", "法甲"):
        windows.append(Window(
            league, FIVEDOLLAR_LEAGUES[league], "26/27",
            datetime(2026, 12, 8, tzinfo=timezone.utc), now_utc,
        ))
    # 只接受已确认的主客队 ID 与 90 分钟比分，避免同名赛事或反向对阵误入。
    matches = (
        (868438440, 509501798, 1, 3),
        (2446757790, 3330370276, 1, 1),
        (3742904027, 3603874470, 0, 3),
    )
    windows.append(Window(
        "法甲", FIVEDOLLAR_LEAGUES["法甲"], "25/26",
        datetime(2026, 4, 19, tzinfo=timezone.utc),
        datetime(2026, 4, 20, tzinfo=timezone.utc), matches,
    ))
    return tuple(window for window in windows if window.start < window.end)


def fetch_candidates(client, windows: tuple[Window, ...]) -> list[tuple[str, dict]]:
    """拉取窄日期窗口，只保留目标联赛、赛季、已完赛且未重复的 API ID。"""
    candidates: dict[int, tuple[str, dict]] = {}
    for window in windows:
        start_ts = int(window.start.timestamp())
        end_ts = int(window.end.timestamp())
        for page in range(1, 30):
            response = client.get(
                f"/leagues/{window.league_id}/fixtures",
                start_time=start_ts,
                end_time=end_ts,
                status="finished",
                per_page=100,
                page=page,
                order="asc",
                include="stats",
            )
            data = response.get("data") or []
            if not isinstance(data, list):
                raise ValueError("赛程 API data 必须是列表")
            for fixture in data:
                if not isinstance(fixture, dict):
                    raise ValueError("赛程 API 返回非对象记录")
                fid = fixture.get("id")
                if isinstance(fid, bool) or not isinstance(fid, int) or not 0 < fid < (1 << 32):
                    raise ValueError(f"非法 5Dollar fixture ID: {fid!r}")
                fixture_league = (fixture.get("league") or {}).get("id")
                kickoff = fixture.get("kickoff_utc")
                if fixture.get("status") != "finished" or fixture_league != window.league_id:
                    continue
                if _is_blocked(window.season, fixture_league, fid):
                    continue
                if not kickoff or not (window.start <= _utc(kickoff) < window.end):
                    continue
                if window.target_fixtures is not None:
                    goals = fixture.get("goals") or {}
                    teams = fixture.get("teams") or {}
                    home_id = (teams.get("home") or {}).get("id")
                    away_id = (teams.get("away") or {}).get("id")
                    score = (goals.get("home"), goals.get("away"))
                    if (home_id, away_id, *score) not in window.target_fixtures:
                        continue
                previous = candidates.get(fid)
                current = (window.season, fixture)
                if previous is not None and previous != current:
                    raise ValueError(f"同一 fixture ID 返回冲突记录: {fid}")
                candidates[fid] = current
            pagination = response.get("pagination") or {}
            if not pagination.get("has_more"):
                break
        else:
            raise ValueError(f"赛程分页超过安全上限: {window.league}/{window.season}")
    by_event = {}
    for fid, (_, fixture) in candidates.items():
        teams = fixture.get("teams") or {}
        event_key = (
            (fixture.get("league") or {}).get("id"),
            _utc(fixture["kickoff_utc"]).date(),
            (teams.get("home") or {}).get("id"),
            (teams.get("away") or {}).get("id"),
        )
        other = by_event.get(event_key)
        if other is not None and other != fid:
            raise ValueError(f"同日同主客队返回多个 fixture ID，需先确认别名: {other}/{fid}")
        by_event[event_key] = fid
    return [candidates[fid] for fid in sorted(candidates)]


def insert_missing(conn, candidates: list[tuple[str, dict]]) -> list[int]:
    """仅插入库中不存在的 ID；任何已有记录都不经由 save_fixture 覆盖。"""
    inserted = []
    owns_transaction = not conn.in_transaction
    if owns_transaction:
        conn.execute("BEGIN IMMEDIATE")
    else:
        conn.execute("SAVEPOINT v4_fixture_backfill")
    try:
        # 同一 UTC 日每队只允许一场，先读两个目标赛季的既有身份，避免异 ID 重复。
        existing_rows = conn.execute(
            "SELECT fixture_id, league_id, kickoff_utc, season, status, home_id, away_id, "
            "home_goals, away_goals FROM fixtures WHERE season IN ('25/26','26/27')"
        ).fetchall()
        existing_by_day = {}
        for row in existing_rows:
            day = _utc(row[2]).date()
            existing_by_day.setdefault(day, []).append(row)
        for season, fixture in candidates:
            fid = fixture["id"]
            league_id = (fixture.get("league") or {}).get("id")
            if _is_blocked(season, league_id, fid):
                raise ValueError(f"已知异常 fixture 已隔离，拒绝入库: {fid}/{league_id}")
            kickoff = _utc(fixture["kickoff_utc"])
            teams = fixture.get("teams") or {}
            home, away = teams.get("home") or {}, teams.get("away") or {}
            home_id, away_id = home.get("id"), away.get("id")
            if home_id is None or away_id is None or home_id == away_id:
                raise ValueError(f"比赛缺少有效主客队 ID: {fid}")
            goals = fixture.get("goals") or {}
            score = (goals.get("home"), goals.get("away"))
            if score[0] is None or score[1] is None:
                raise ValueError(f"完赛记录缺少常规时间比分: {fid}")
            existing = conn.execute(
                "SELECT league_id, kickoff_utc, season, status, home_id, away_id, home_goals, away_goals "
                "FROM fixtures WHERE fixture_id=?", (fid,),
            ).fetchone()
            if existing is not None:
                league_id = FIXTURE_OVERRIDES.get(fid, {}).get("league_id", (fixture.get("league") or {}).get("id"))
                status = FIXTURE_OVERRIDES.get(fid, {}).get("status", fixture.get("status"))
                expected = (
                    league_id, kickoff, season, status, home_id, away_id, score[0], score[1],
                )
                actual = tuple(existing)
                same = (actual[0], _utc(actual[1]), *actual[2:]) == expected
                if not same:
                    raise ValueError(f"已有 fixture ID 与来源身份冲突，拒绝覆盖: {fid}")
                continue
            overlap = False
            for row in existing_by_day.get(kickoff.date(), []):
                row_id, row_league, row_kickoff, row_season, row_status, row_home, row_away, row_hg, row_ag = row
                if home_id not in (row_home, row_away) and away_id not in (row_home, row_away):
                    continue
                if (row_home, row_away) == (home_id, away_id):
                    if (row_league, row_status, row_hg, row_ag) != (
                        (fixture.get("league") or {}).get("id"), "finished", score[0], score[1]
                    ):
                        raise ValueError(f"同日同方向比赛已有冲突记录，拒绝补入: {fid}/{row_id}")
                    overlap = True
                    break
                raise ValueError(f"候选会造成球队同一 UTC 日重复比赛: {fid}/{row_id}")
            if overlap:
                continue
            # save_fixture 负责复用唯一字段映射与已登记的源数据纠偏表。
            save_fixture(conn, fixture, season)
            inserted.append(fid)
            existing_by_day.setdefault(kickoff.date(), []).append((
                fid, (fixture.get("league") or {}).get("id"), fixture["kickoff_utc"],
                season, fixture.get("status"), home_id, away_id, score[0], score[1],
            ))
        if owns_transaction:
            conn.commit()
        else:
            conn.execute("RELEASE SAVEPOINT v4_fixture_backfill")
    except Exception:
        if owns_transaction:
            conn.rollback()
        else:
            conn.execute("ROLLBACK TO SAVEPOINT v4_fixture_backfill")
            conn.execute("RELEASE SAVEPOINT v4_fixture_backfill")
        raise
    return inserted


def backfill(conn, client, now_utc: datetime) -> list[int]:
    """显式调用时先取窄窗口候选，再对共享连接做只新增入库。"""
    return insert_missing(conn, fetch_candidates(client, build_windows(now_utc)))
