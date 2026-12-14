"""V2 日推轻量读取器：只构造赛程、收盘回退与阵容球员映射所需状态。"""
from __future__ import annotations

import json
import sqlite3
import unicodedata
from contextlib import redirect_stdout
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from io import StringIO
from pathlib import Path
from zoneinfo import ZoneInfo

from core.common import BIG5_LEAGUES, DB, SEASON_5D, SEASON_LABEL, open_readonly_db
from core.picks_common import (
    _match_snapshot,
    build_prematch_lines,
    closing_lines_from_row,
    load_prematch_snapshots,
    parse_utc,
    sales_window,
)
from core.team_lookup import translate_name

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BEIJING = ZoneInfo("Asia/Shanghai")


def normalize_player_name(name: str) -> str:
    """沿用历史球员映射使用的姓名归一化口径。"""
    text = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode("ascii")
    return " ".join(text.lower().replace("-", " ").replace("'", "").replace(".", "").split())


_HISTORY_STATE_CACHE: dict[tuple, dict] = {}


def _db_fingerprint(db_path: Path) -> tuple:
    """用主库与 WAL 文件指纹识别进程内可复用的历史状态。"""
    paths = (db_path, db_path.with_name(db_path.name + "-wal"))
    return tuple(
        (str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns)
        if path.exists() else (str(path.resolve()), None, None)
        for path in paths
    )


def _csv_values(row: dict) -> dict:
    """复现 DictWriter 导出文本值的类型转换，避免推理期改变字段口径。"""
    return {key: "" if value is None else str(value) for key, value in row.items()}


def _db_team_names(conn: sqlite3.Connection) -> dict[tuple[str, str], str]:
    """按导出器规则从 JSON 投票球队名，遍历游标避免同时持有整季原始响应。"""
    rows = conn.execute(
        "SELECT m.league, m.duplicate_api_ids, e.payload AS espn_payload, a.payload AS api_payload "
        "FROM match_links AS m "
        "JOIN source_raw AS e ON e.source='ESPN' AND e.source_id=m.espn_id AND e.season=? "
        "JOIN source_raw AS a ON a.source='5Dollar' AND a.source_id=m.api_id AND a.season=? "
        "WHERE m.season=?",
        (SEASON_5D, SEASON_5D, SEASON_LABEL),
    )
    api_index: dict[tuple, list[tuple]] = defaultdict(list)
    duplicate_ids = set()
    espn_matches = []
    for row in rows:
        league = row[0]
        event = json.loads(row[2])["event"]
        teams = {item["homeAway"]: item for item in event["competitions"][0]["competitors"]}
        fixture = json.loads(row[3])["data"]
        goals, api_teams = fixture.get("goals") or {}, fixture["teams"]
        api = (league, fixture["kickoff_utc"], goals.get("home"), goals.get("away"),
               api_teams["home"]["id"], api_teams["home"]["name"],
               api_teams["away"]["id"], api_teams["away"]["name"])
        api_index[(league, parse_utc(api[1]), str(api[2]), str(api[3]))].append(api)
        espn_matches.append((league, event["date"], teams["home"]["id"], teams["home"]["score"],
                             teams["away"]["id"], teams["away"]["score"]))
        duplicate_ids.update(part.strip() for part in str(row[1] or "").split(",") if part.strip())

    # 合并导出器也把重复 API ID 纳入候选集；仅按具体 ID 的主键回查这些少量额外行。
    duplicate_ids = sorted(duplicate_ids)
    if duplicate_ids:
        placeholders = ",".join("?" for _ in duplicate_ids)
        duplicates = conn.execute(
            "SELECT league, json_extract(payload, '$.data.kickoff_utc'), "
            "json_extract(payload, '$.data.goals.home'), json_extract(payload, '$.data.goals.away'), "
            "json_extract(payload, '$.data.teams.home.id'), json_extract(payload, '$.data.teams.home.name'), "
            "json_extract(payload, '$.data.teams.away.id'), json_extract(payload, '$.data.teams.away.name') "
            "FROM source_raw WHERE source='5Dollar' AND season=? AND source_id IN (" + placeholders + ")",
            (SEASON_5D, *duplicate_ids),
        ).fetchall()
        for row in duplicates:
            api = (row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7])
            api_index[(row[0], parse_utc(row[1]), str(row[2]), str(row[3]))].append(api)

    team_votes: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for league, kickoff, home_id, home_score, away_id, away_score in espn_matches:
        candidates = api_index[(league, parse_utc(kickoff), str(home_score), str(away_score))]
        if len(candidates) != 1:
            continue
        candidate = candidates[0]
        team_votes[(league, str(home_id))][candidate[5]] += 1
        team_votes[(league, str(away_id))][candidate[7]] += 1

    names = {}
    for key, votes in team_votes.items():
        highest = max(votes.values())
        winners = [name for name, count in votes.items() if count == highest]
        if len(winners) != 1:
            raise ValueError(f"5Dollar 和 ESPN 球队名称无法唯一确认：{key} {dict(votes)}")
        names[key] = winners[0]
    return names


def load_v2_history_state(project_root: Path = PROJECT_ROOT, *, db_path: Path | None = None) -> dict:
    """从只读主库构造日推历史状态，并按主库/WAL 指纹进程内复用。"""
    path = Path(db_path) if db_path is not None else Path(project_root) / "data" / "europe_football.sqlite3"
    stat_key = _db_fingerprint(path)
    cached = _HISTORY_STATE_CACHE.get(stat_key)
    if cached is not None:
        return cached

    # 复用 CSV 导出的原有转换函数，保证赔率、比赛和球员字段仍按同一来源逻辑生成。
    from core.settlement import market_row
    from core.team_lookup import load_team_names, resolve_team
    from core.pitch_data import add_pitch
    from export.big5_report import build_match_row, build_player_rows, espn_teams

    conn = open_readonly_db(path)
    try:
        conn.row_factory = sqlite3.Row
        # match_links 的赛季索引集很小；按主键回查两种来源，避免扫描整张大型 source_raw。
        team_names = _db_team_names(conn)
        team_registry = load_team_names()
        odds_rows, match_rows = [], []
        player_name_to_pid: dict[str, dict[str, str]] = defaultdict(dict)
        player_shirt_to_pid: dict[str, dict[str, str]] = defaultdict(dict)
        player_stats_hist: set[str] = set()
        match_cursor = conn.execute(
            "SELECT m.match_id, m.league, m.espn_id, m.api_id, m.duplicate_api_ids, "
            "e.payload AS espn_payload, a.payload AS api_payload "
            "FROM match_links AS m "
            "JOIN source_raw AS e ON e.source='ESPN' AND e.source_id=m.espn_id AND e.season=? "
            "JOIN source_raw AS a ON a.source='5Dollar' AND a.source_id=m.api_id AND a.season=? "
            "WHERE m.season=? "
            "ORDER BY json_extract(e.payload, '$.event.date'), json_extract(e.payload, '$.event.id')",
            (SEASON_5D, SEASON_5D, SEASON_LABEL),
        )
        for link in match_cursor:
            data = json.loads(link["espn_payload"])
            fixture = json.loads(link["api_payload"])["data"]
            event, summary = data["event"], data["summary"]
            teams = espn_teams(event)
            names = [team_names[(link["league"], str(teams[side]["id"]))] for side in ("home", "away")]
            base = {
                "比赛ID": link["match_id"], "联赛": link["league"], "赛季": SEASON_LABEL,
                "开赛UTC": event["date"], "主队": names[0], "客队": names[1],
                "主队球队ID": resolve_team(team_registry, link["league"], names[0]),
                "客队球队ID": resolve_team(team_registry, link["league"], names[1]),
                "对阵": " vs ".join(names), "5Dollar比赛ID": link["api_id"],
                "ESPN比赛ID": link["espn_id"],
                "5Dollar重复比赛ID": str(link["duplicate_api_ids"] or ""),
            }
            odds_rows.append(_csv_values(market_row(base, fixture.get("odds") or {})))
            match_rows.append(build_match_row(base, fixture, summary, teams))
            for row in build_player_rows(base, link["league"], names, link["espn_id"], summary, teams):
                player_id = "" if row.get("球员ID") is None else str(row["球员ID"])
                team = str(row.get("球队") or "")
                name = str(row.get("球员原名") or "")
                shirt = "" if row.get("球衣号") is None else str(row["球衣号"]).strip()
                if team and name:
                    player_name_to_pid[team][normalize_player_name(name)] = player_id
                if team and shirt:
                    player_shirt_to_pid[team][shirt] = player_id
                try:
                    appeared = float(row.get("出场") or 0)
                except (TypeError, ValueError):
                    appeared = 0
                if appeared > 0:
                    player_stats_hist.add(player_id)
        with redirect_stdout(StringIO()):
            add_pitch(conn, match_rows)
    finally:
        conn.close()

    odds_rows = [_csv_values(row) for row in odds_rows]
    match_rows = [_csv_values(row) for row in match_rows]
    match_by_id = {row["比赛ID"]: row for row in match_rows}

    by_league: dict[str, list[dict]] = defaultdict(list)
    for row in odds_rows:
        row["_dt"] = parse_utc(row["开赛UTC"])
        by_league[row["联赛"]].append(row)
    max_round_by_league = {}
    for league in BIG5_LEAGUES:
        rows = sorted(by_league[league], key=lambda item: (item["_dt"], item["比赛ID"]))
        played = Counter()
        for row in rows:
            row["_round"] = max(played[row["主队"]] + 1, played[row["客队"]] + 1)
            played[row["主队"]] += 1
            played[row["客队"]] += 1
        max_round_by_league[league] = max((row["_round"] for row in rows), default=0)
        for row in rows:
            row["_rel_round"] = row["_round"] - (max_round_by_league[league] - 4)

    state = {
        "odds_rows": odds_rows,
        "match_by_id": match_by_id,
        "max_round_by_league": max_round_by_league,
        "player_name_to_pid": player_name_to_pid,
        "player_shirt_to_pid": player_shirt_to_pid,
        "player_stats_hist": player_stats_hist,
    }
    _HISTORY_STATE_CACHE.clear()
    _HISTORY_STATE_CACHE[stat_key] = state
    return state


def _load_lineup_snapshots(conn: sqlite3.Connection, as_of_utc: datetime) -> list[dict]:
    """读取决策时点前、开球前的 ESPN / API-Football / 历史 PitchAPI 阵容快照。"""
    try:
        lg_marks = ",".join("?" for _ in BIG5_LEAGUES)
        rows = conn.execute(
            "SELECT id, source, league, fixture_id, kickoff_utc, collected_at, payload "
            f"FROM lineup_snapshots WHERE source IN ('ESPN', 'API-Football', 'PitchAPI') AND league IN ({lg_marks}) "
            "ORDER BY collected_at DESC",
            tuple(BIG5_LEAGUES),
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    best_by_key: dict[tuple[str, str, str], dict] = {}
    for sid, source, league, fixture_id, kickoff, collected, payload_text in rows:
        if source not in ("ESPN", "API-Football", "PitchAPI") or league not in BIG5_LEAGUES:
            continue
        kickoff_dt, collected_dt = parse_utc(kickoff), parse_utc(collected)
        if not kickoff_dt or not collected_dt or collected_dt >= kickoff_dt or collected_dt > as_of_utc:
            continue
        key = (source, league, str(fixture_id))
        prev = best_by_key.get(key)
        # 按真实 UTC 采集时刻择优，防止混合时区字符串排序覆盖更新的阵容快照。
        if prev is not None and collected_dt <= prev["collected_dt"]:
            continue
        try:
            payload = json.loads(payload_text) if payload_text else {}
        except json.JSONDecodeError:
            continue
        best_by_key[key] = {
            "id": sid, "source": source, "league": league, "fixture_id": str(fixture_id), "kickoff_dt": kickoff_dt,
            "collected_at": collected, "collected_dt": collected_dt,
            "home": translate_name((payload.get("home_team") or {}).get("name") or ""),
            "away": translate_name((payload.get("away_team") or {}).get("name") or ""), "payload": payload,
        }
    return list(best_by_key.values())


def _snapshot_priority(snapshot: dict) -> tuple[int, int, int, float]:
    """官方确认首发按 ESPN、API-Football、PitchAPI 排序；预测首发再高于仅主裁快照。"""
    payload = snapshot.get("payload") or {}
    both_confirmed = int(all(
        isinstance(payload.get(side), dict) and bool(payload[side].get("confirmed"))
        and len(payload[side].get("starters") or []) >= 11
        for side in ("home", "away")
    ))
    source_rank = {"ESPN": 4, "API-Football": 3, "PitchAPI": 2}.get(snapshot.get("source"), 0)
    collected_dt = snapshot.get("collected_dt") or parse_utc(snapshot.get("collected_at"))
    ts = collected_dt.timestamp() if collected_dt is not None else float("-inf")
    # 显式把确认名单和预测名单分层，确保仅主裁快照无法覆盖有阵容的快照。
    has_xi = int(any((payload.get(side) or {}).get("starters") for side in ("home", "away")))
    return (both_confirmed, has_xi, source_rank, ts)


def _extract_referee_name(payload: dict | None) -> str:
    """兼容字符串与字典格式，从阵容快照 payload 提取主裁判名。"""
    if not isinstance(payload, dict):
        return ""
    raw_ref = payload.get("referee")
    if isinstance(raw_ref, dict):
        return str(raw_ref.get("name") or raw_ref.get("fullName") or raw_ref.get("full_name") or "").strip()
    return str(raw_ref or "").strip()


def _match_lineup_snapshot(snapshots: list[dict], league: str, kickoff_dt: datetime,
                           home: str, away: str) -> dict | None:
    matched = [
        snapshot for snapshot in snapshots
        if (snapshot["league"] == league and snapshot["home"] == home and snapshot["away"] == away
            and abs((snapshot["kickoff_dt"] - kickoff_dt).total_seconds()) <= 900)
    ]
    if not matched:
        return None
    best = max(matched, key=_snapshot_priority)
    # 跨源补齐裁判：优先使用 API-Football，其次使用最新的其他含主裁快照。
    if not _extract_referee_name(best.get("payload")):
        ref_candidates = [
            (0 if snap.get("source") == "API-Football" else 1,
             -(snap.get("collected_dt") or parse_utc(snap.get("collected_at"))).timestamp(),
             _extract_referee_name(snap.get("payload")))
            for snap in matched if _extract_referee_name(snap.get("payload"))
        ]
        if ref_candidates:
            ref_candidates.sort()
            merged_payload = dict(best.get("payload") or {})
            merged_payload["referee"] = ref_candidates[0][2]
            best = {**best, "payload": merged_payload}
    return best


def _extract_xi(side_payload: dict | None, team: str, state: dict, *,
                trust_raw_id: bool = False, trust_known_id: bool = True) -> tuple[str, list | None, str]:
    if not isinstance(side_payload, dict):
        return "", None, "无"
    formation = str(side_payload.get("formation") or "").strip()
    confirmed = bool(side_payload.get("confirmed"))
    starters = side_payload.get("starters") or []
    label = "确认首发" if confirmed else ("预测首发" if starters else "仅阵型")
    if not starters:
        return formation, None, label if formation else "无"
    names = state.get("player_name_to_pid", {}).get(team, {})
    shirts = state.get("player_shirt_to_pid", {}).get(team, {})
    known = state.get("player_stats_hist", {})
    xi, matched = [], 0
    for starter in starters:
        if not isinstance(starter, dict):
            continue
        raw_id = str(starter.get("player_id") or "").strip()
        name = normalize_player_name(str(starter.get("name") or ""))
        shirt = str(starter.get("shirt_number") or "").strip()
        goalkeeper = starter.get("position_id") == 11
        # 仅 ESPN 原生 athlete.id 直接信任；历史 PitchAPI 保留 known 命中；API-Football 数字 ID 仅走姓名/号码映射避免撞号。
        mapped = raw_id if (raw_id and (trust_raw_id or (trust_known_id and raw_id in known))) else names.get(name) or shirts.get(shirt)
        if mapped:
            matched += 1
            xi.append((mapped, goalkeeper))
        elif raw_id or name:
            xi.append((raw_id or name, goalkeeper))
    if matched == 0:
        return formation, None, f"{label}(未命中球员ID)"
    return formation, xi, f"{label}({matched}/{len(starters)})"


def discover_sales_day_matches(target_day: date, state: dict, *, league: str | None = None,
                               db_path: Path = DB, as_of_utc: datetime | None = None) -> list[dict]:
    """按北京时间销售日窗口发现比赛，保留原有来源优先级与回退口径。"""
    start_bj, end_bj = sales_window(target_day)
    as_of = as_of_utc or datetime.now(timezone.utc)
    if as_of.tzinfo is None:
        as_of = as_of.replace(tzinfo=timezone.utc)
    as_of = as_of.astimezone(timezone.utc)
    snaps, lineups, upcoming = {}, [], []
    if db_path.is_file():
        conn = open_readonly_db(db_path)
        try:
            snaps = load_prematch_snapshots(conn, as_of_utc=as_of.isoformat())
            lineups = _load_lineup_snapshots(conn, as_of)
            try:
                upcoming = conn.execute(
                    "SELECT league, fixture_id, kickoff_utc, home_team, away_team FROM upcoming_fixtures"
                ).fetchall()
            except sqlite3.OperationalError:
                pass
        finally:
            conn.close()

    by_key = {}
    def add_fixture(lg, fid, kickoff, home, away, *, match_id=None, closing_row=None, source="unknown"):
        if lg not in BIG5_LEAGUES or (league and lg != league):
            return
        kickoff_dt = parse_utc(kickoff)
        if not kickoff_dt:
            return
        kickoff_bj = kickoff_dt.astimezone(BEIJING)
        if not (start_bj <= kickoff_bj < end_bj):
            return
        fixture_id = str(fid).strip() if fid else ""
        key = ("5d", fixture_id) if fixture_id else ("ko", lg, kickoff_bj.strftime("%Y-%m-%d %H:%M"), home, away)
        current = by_key.get(key)
        if current is None:
            by_key[key] = {
                "match_id": match_id or (f"5Dollar-{fixture_id}" if fixture_id else f"DAILY-{lg}-{home}-{away}"),
                "fixture_id": fixture_id, "league": lg, "kickoff_utc": kickoff, "_dt": kickoff_dt,
                "kickoff_bj": kickoff_bj.strftime("%m-%d %H:%M"), "home": home, "away": away,
                "schedule_source": source, "closing_row": closing_row,
            }
        else:
            if match_id and current["match_id"].startswith(("5Dollar-", "DAILY-")):
                current["match_id"] = match_id
            if closing_row and current["closing_row"] is None:
                current["closing_row"] = closing_row

    for lg, fid, kickoff, home, away in upcoming:
        add_fixture(lg, fid, kickoff, translate_name(home), translate_name(away), source="upcoming_fixtures")
    for snap in snaps.values():
        add_fixture(snap["league"], snap["fixture_id"], snap["kickoff_utc"], snap["home"], snap["away"], source="odds_snapshots")
    for row in state["odds_rows"]:
        add_fixture(row["联赛"], row.get("5Dollar比赛ID"), row["开赛UTC"], row["主队"], row["客队"],
                    match_id=row["比赛ID"], closing_row=row, source="big5_csv")

    matches = []
    for item in sorted(by_key.values(), key=lambda row: (row["_dt"], row["league"], row["home"])):
        lg, fixture_id, match_id, closing = item["league"], item["fixture_id"], item["match_id"], item["closing_row"]
        hist_match = state["match_by_id"].get(match_id) or {}
        snap = _match_snapshot(snaps, fixture_id, item["_dt"]) if fixture_id else None
        if snap is not None:
            plines, odds_source = build_prematch_lines(snap["odds"]), f"赛前快照#{snap['id']}"
            collected_at, snapshot_id = snap["collected_at"], snap["id"]
        elif closing is not None:
            plines, odds_source, collected_at, snapshot_id = closing_lines_from_row(closing), "收盘线(回测)", "", None
        else:
            plines, odds_source, collected_at, snapshot_id = {}, "缺盘口", "", None
        lineup = _match_lineup_snapshot(lineups, lg, item["_dt"], item["home"], item["away"])
        lineup_status = "formation_only"
        snap_referee = ""
        if lineup:
            is_espn = lineup.get("source") == "ESPN"
            trust_known = lineup.get("source") != "API-Football"
            home_form, home_xi, home_tag = _extract_xi(
                lineup["payload"].get("home"), item["home"], state, trust_raw_id=is_espn, trust_known_id=trust_known
            )
            away_form, away_xi, away_tag = _extract_xi(
                lineup["payload"].get("away"), item["away"], state, trust_raw_id=is_espn, trust_known_id=trust_known
            )
            raw_ref = lineup["payload"].get("referee")
            if isinstance(raw_ref, dict):
                snap_referee = str(raw_ref.get("name") or raw_ref.get("fullName") or "").strip()
            elif raw_ref:
                snap_referee = str(raw_ref).strip()
            lineup_source = f"{lineup.get('source', 'PitchAPI')}快照#{lineup['id']}({home_tag}/{away_tag})"
            # 双方均有可用的官方首发才标为确认，名单完整性由赛前门禁校验。
            if home_xi and away_xi and home_tag.startswith("确认首发") and away_tag.startswith("确认首发"):
                lineup_status = "confirmed"
            elif home_xi or away_xi:
                lineup_status = "predicted"
        else:
            home_form, away_form = (hist_match.get("主队阵型") or "").strip(), (hist_match.get("客队阵型") or "").strip()
            home_xi = away_xi = None
            lineup_source = "历史阵型" if (home_form or away_form) else "中性回退"
        if closing is not None and "_round" in closing:
            round_no, rel_round, espn_id = int(closing["_round"]), int(closing["_rel_round"]), closing.get("ESPN比赛ID")
        else:
            round_no, rel_round, espn_id = state["max_round_by_league"].get(lg, 0) + 1, 5, None
        matches.append({
            "match_id": match_id, "fixture_id": fixture_id, "league": lg, "home": item["home"], "away": item["away"],
            "kickoff_utc": item["kickoff_utc"], "kickoff_bj": item["kickoff_bj"], "_dt": item["_dt"],
            "round": round_no, "rel_round": rel_round, "espn_match_id": espn_id,
            "ref_name": (hist_match.get("裁判") or "").strip() or snap_referee, "home_formation": home_form,
            "away_formation": away_form, "home_xi": home_xi, "away_xi": away_xi, "plines": plines,
            # 保留首发元组，另行提供门将 ID 供赛前特征计算。
            "home_gk": next((pid for pid, is_gk in (home_xi or []) if is_gk), ""),
            "away_gk": next((pid for pid, is_gk in (away_xi or []) if is_gk), ""),
            "lineup_status": lineup_status,
            "odds_json": snap["odds"] if snap is not None else None, "odds_source": odds_source,
            "odds_collected_at": collected_at, "snapshot_id": snapshot_id, "lineup_source": lineup_source,
        })
    return matches
