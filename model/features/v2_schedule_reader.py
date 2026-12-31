"""V2 日推轻量读取器：只构造赛程、收盘回退与阵容球员映射所需状态。"""
from __future__ import annotations

import json
import sqlite3
import unicodedata
from contextlib import redirect_stdout
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from io import StringIO
from numbers import Integral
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
from core.team_lookup import normalize_person_name, translate_name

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


def _load_lineup_snapshots(conn: sqlite3.Connection, as_of_utc: datetime, *, strict=False) -> list[dict]:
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
        if prev is not None and (collected_dt < prev["collected_dt"] or (not strict and collected_dt == prev["collected_dt"])):
            continue
        try:
            payload = json.loads(payload_text) if payload_text else {}
        except json.JSONDecodeError:
            continue
        if strict and prev is not None and collected_dt == prev["collected_dt"]:
            if payload != prev["payload"]:
                prev["ambiguous"] = True
            continue
        best_by_key[key] = {
            "id": sid, "source": source, "league": league, "fixture_id": str(fixture_id), "kickoff_dt": kickoff_dt,
            "collected_at": collected, "collected_dt": collected_dt,
            "home": translate_name((payload.get("home_team") or {}).get("name") or ""),
            "away": translate_name((payload.get("away_team") or {}).get("name") or ""), "payload": payload,
        }
    return [r for r in best_by_key.values() if not r.get("ambiguous")]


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



# V4 原生缺失 / 切换的证据合同；V3.4 的 _extract_xi 生产兼容路径保持不变。
_XI_PROVIDERS = ("ESPN", "API-Football", "PitchAPI")
_SIDES = ("home", "away")


def _canonical_athlete_id(value):
    if isinstance(value, bool) or not isinstance(value, (str, Integral)):
        return None
    value = str(value)
    if (not value.isascii() or not value.isdecimal() or value.startswith("0")
            or len(value) > 19 or int(value) > 2**63 - 1):
        return None
    return value


def _observed_utc(value):
    try:
        t = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return t.astimezone(timezone.utc) if t.tzinfo is not None else None
    except (ValueError, OverflowError):
        return None


def _raw_sides(payload):
    if not isinstance(payload, dict):
        return None
    sides = {}
    for side in _SIDES:
        part = payload.get(side)
        if not isinstance(part, dict) or part.get("confirmed") is not True:
            return None
        players = part.get("starters")
        if not isinstance(players, list) or len(players) != 11 or not all(isinstance(p, dict) for p in players):
            return None
        sides[side] = players
    return sides


def _identity_key(player):
    # 两个独立同场原件中的全名与球衣号必须同时唯一一致；号码或裸外源ID皆不是证据。
    name = normalize_person_name(player.get("name"))
    shirt = _canonical_athlete_id(player.get("shirt_number"))
    return (name, shirt) if shirt and len(name) > 1 and name not in {"unknown", "unnamed", "none", "null", "tbd", "n a", "未知"} else None


def strict_snapshot_xi(source, payload, *, espn_reference=None):
    """解析同一份双方正式原件；非 ESPN 名单须由同场独立 ESPN 的 22 人逐一交叉确认。"""
    sides = _raw_sides(payload)
    if sides is None or source not in _XI_PROVIDERS:
        return None
    refs = _raw_sides(espn_reference) if source != "ESPN" else None
    if source != "ESPN" and (refs is None or strict_snapshot_xi("ESPN", espn_reference) is None):
        return None
    xi, seen, foreign = {}, set(), set()
    for side, players in sides.items():
        cross = {_identity_key(p): p for p in refs[side]} if refs else {}
        if refs and (len(cross) != 11 or None in cross or len({k[0] for k in cross}) != 11):
            return None
        ids, goalkeepers = [], []
        for p in players:
            pos = _canonical_athlete_id(p.get("position_id"))
            if pos is None:
                return None
            gk = pos == "11"
            if refs:
                raw = p.get("player_id")
                if isinstance(raw, bool) or not isinstance(raw, (str, Integral)) or not str(raw).strip() or str(raw) in foreign:
                    return None
                foreign.add(str(raw))
                peer = cross.get(_identity_key(p))
                if peer is None or (_canonical_athlete_id(peer.get("position_id")) == "11") != gk:
                    return None
            else:
                peer = p
            pid = _canonical_athlete_id(peer.get("player_id"))
            if pid is None or pid in seen:
                return None
            seen.add(pid)
            ids.append(pid)
            if gk:
                goalkeepers.append(pid)
        if len(goalkeepers) != 1:
            return None
        xi[side] = {"starters": ids, "gk": goalkeepers[0], "formation": str(payload[side].get("formation") or "").strip()}
    return xi


def _claimed_xi(match):
    """返回实际将被 _normalize_xi_input 消费的 ID；元组中的门将标记不得与显式门将矛盾。"""
    if (match.get("lineup_status") != "confirmed" or match.get("lineup_provider") not in _XI_PROVIDERS
            or _canonical_athlete_id(match.get("lineup_snapshot_id")) is None
            or not isinstance(match.get("lineup_fixture_id"), (str, Integral))
            or isinstance(match.get("lineup_fixture_id"), bool) or not str(match["lineup_fixture_id"]).strip()
            or _observed_utc(match.get("lineup_collected_at")) is None):
        return None
    if match.get("lineup_mapping_status", "canonical_espn") != "canonical_espn":
        return None
    label = str(match.get("lineup_source") or "")
    if any(tag in label.casefold() for tag in ("predict", "fallback", "预测", "回退", "未命中")):
        return None
    if label and label != match["lineup_provider"] and not label.startswith(
            f"{match['lineup_provider']}快照#{match['lineup_snapshot_id']}("):
        return None
    seen, xi = set(), {}
    for side in _SIDES:
        rows = match.get(side + "_xi")
        if not isinstance(rows, (list, tuple)) or len(rows) != 11:
            return None
        ids, marked = [], []
        paired = isinstance(rows[0], (list, tuple))
        for entry in rows:
            if isinstance(entry, (list, tuple)) != paired:
                return None
            if paired and (len(entry) != 2 or type(entry[1]) is not bool):
                return None
            pid = _canonical_athlete_id(entry[0] if paired else entry)
            if pid is None or pid in seen:
                return None
            seen.add(pid)
            ids.append(pid)
            if paired and entry[1]:
                marked.append(pid)
        explicit = match.get(side + "_gk")
        gk = _canonical_athlete_id(explicit) if explicit not in (None, "") else None
        if (explicit not in (None, "") and gk is None) or (paired and len(marked) != 1):
            return None
        if paired and gk is not None and marked[0] != gk:
            return None
        gk = marked[0] if paired else gk
        if gk not in ids:
            return None
        xi[side] = {"starters": ids, "gk": gk, "formation": str(match.get(side + "_formation") or "").strip()}
    return xi


def strict_match_xi(match):
    """已持有独立采集源的调用方额外检查名单结构；此函数本身不证明来源。"""
    return _claimed_xi(match) is not None


def _bound_payload(match, row):
    if (row.get("league") != match.get("league") or not row.get("league") or
            _observed_utc(row.get("kickoff_utc")) != _observed_utc(match.get("kickoff_utc"))):
        return None
    ko, ts = _observed_utc(row.get("kickoff_utc")), _observed_utc(row.get("collected_at"))
    if ko is None or ts is None or ts >= ko:
        return None
    obj = json.loads(row["raw_payload"])
    fixture = row.get("source_fixture_identifier")
    if not isinstance(obj, dict) or not fixture or str(obj.get("match_id") or "") != str(fixture):
        return None
    if row.get("source") == "ESPN" and match.get("espn_match_id") not in (None, "") and str(match["espn_match_id"]) != str(fixture):
        return None
    def team(x):
        return translate_name(x, league=row["league"]) if isinstance(x, str) and x.strip() else ""
    names = [team(match.get(s)) for s in _SIDES]
    raw_names = [team(obj[s + "_team"].get("name")) if isinstance(obj.get(s + "_team"), dict) else "" for s in _SIDES]
    return obj if all(names) and names[0] != names[1] and raw_names == names else None


def validate_bound_xi(match, lineups):
    """对比实际消费的 22 人与同场、同源、同快照、同采集时间的原件，不信回执中自报的计数。
    未宣称名单允许走缺失；宣称但没有匹配原件必须拒绝（不可把整个采集失败谎报成空盘口）。
    """
    if (not any(match.get(s + k) for s in _SIDES for k in ("_xi", "_gk"))
            and match.get("lineup_status") not in ("confirmed", "predicted")
            and match.get("lineup_mapping_status") != "canonical_espn"):
        return
    claim = _claimed_xi(match)
    if claim is None:
        raise ValueError("lineup lacks canonical 22-player/goalkeeper/status/source identity")
    provider, fixture = match["lineup_provider"], str(match["lineup_fixture_id"])
    hits = [r for r in lineups if r.get("source") == provider and str(r.get("id")) == str(match["lineup_snapshot_id"])
            and str(r.get("source_fixture_identifier")) == fixture
            and _observed_utc(r.get("collected_at")) == _observed_utc(match["lineup_collected_at"])]
    siblings = [r for r in lineups if r.get("source") == provider and str(r.get("source_fixture_identifier")) == fixture]
    stamp = _observed_utc(match["lineup_collected_at"])
    if (len(hits) != 1 or any((_observed_utc(r.get("collected_at")) or stamp) > stamp for r in siblings)
            or len({r.get("raw_payload") for r in siblings if _observed_utc(r.get("collected_at")) == stamp}) != 1
            or (payload := _bound_payload(match, hits[0])) is None):
        raise ValueError("lineup does not belong to the named captured fixture/source")
    if provider == "ESPN":
        expected = strict_snapshot_xi(provider, payload)
    else:
        refs = [raw for r in lineups if r.get("source") == "ESPN" and (raw := _bound_payload(match, r)) is not None]
        expected = strict_snapshot_xi(provider, payload, espn_reference=refs[0]) if len(refs) == 1 else None
    if expected is None or any(
        set(claim[s]["starters"]) != set(expected[s]["starters"]) or claim[s]["gk"] != expected[s]["gk"]
        or (claim[s]["formation"] and claim[s]["formation"] != expected[s]["formation"]) for s in _SIDES
    ):
        raise ValueError("consumed lineup players/goalkeepers differ from confirmed canonical raw source")


def db_match_xi(db, match, cutoff):
    """原生缺失在线入口直接按已命名快照回查；裸 fixture_id、签名状态或事后同名不算证据。"""
    if not strict_match_xi(match) or (at := _observed_utc(cutoff)) is None:
        return False
    # 原生 ESPN 按 (来源/联赛/来源比赛ID) 索引点查，可识别截止前已更正的旧名单。
    cols = "id, source, league, fixture_id AS source_fixture_identifier, kickoff_utc, collected_at, payload AS raw_payload"
    try:
        selected = db.execute("SELECT " + cols + " FROM lineup_snapshots WHERE source=? AND league=? AND fixture_id=?",
                              (match["lineup_provider"], match["league"], str(match["lineup_fixture_id"])))
        keys = [d[0] for d in selected.description]
        rows = [dict(zip(keys, r)) for r in selected]
        if match["lineup_provider"] != "ESPN":
            peers = db.execute("SELECT " + cols + " FROM lineup_snapshots WHERE source='ESPN' AND league=? "
                               "AND julianday(kickoff_utc)=julianday(?)", (match["league"], match["kickoff_utc"]))
            refs = [dict(zip(keys, r)) for r in peers]
            refs = [r for r in refs if (t := _observed_utc(r["collected_at"])) is not None and t <= at
                    and _bound_payload(match, r) is not None]
            if refs:
                newest = max(_observed_utc(r["collected_at"]) for r in refs)
                rows.extend(r for r in refs if _observed_utc(r["collected_at"]) == newest)
        rows = [r for r in rows if (t := _observed_utc(r["collected_at"])) is not None and t <= at]
        validate_bound_xi(match, rows)
    except (ValueError, TypeError, KeyError, AttributeError, sqlite3.OperationalError):
        return False
    return True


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
                               db_path: Path = DB, as_of_utc: datetime | None = None,
                               strict_lineups: bool = False) -> list[dict]:
    """发现销售日比赛；默认兼容 V3.4，strict_lineups 为 V4 记录可重查的实际首发来源。"""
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
            lineups = _load_lineup_snapshots(conn, as_of, strict=True) if strict_lineups else _load_lineup_snapshots(conn, as_of)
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
        eligible = lineups
        if strict_lineups:
            # 比赛同名不等于同场：新生成器只认本场精确开球与队序。旧生成器保留原15分钟容差。
            eligible = [r for r in lineups if r["kickoff_dt"] == item["_dt"]]
        lineup = _match_lineup_snapshot(eligible, lg, item["_dt"], item["home"], item["away"])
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
        lineage = {}
        if strict_lineups:
            raw = lineup["payload"] if lineup else {}
            provider = lineup.get("source") if lineup else None
            canonical = strict_snapshot_xi(provider, raw)
            fid_ok = lineup and str(raw.get("match_id") or "") == lineup["fixture_id"]
            espn_ok = not espn_id or (provider == "ESPN" and str(espn_id) == lineup["fixture_id"])
            if canonical and fid_ok and espn_ok:
                lineage = dict(lineup_provider=provider, lineup_snapshot_id=lineup["id"], lineup_fixture_id=lineup["fixture_id"],
                               lineup_collected_at=lineup["collected_at"], lineup_mapping_status="canonical_espn")
                home_xi, away_xi = ([(pid, pid == canonical[s]["gk"]) for pid in canonical[s]["starters"]] for s in _SIDES)
                lineup_status = "confirmed"
            else:
                home_xi = away_xi = None
                home_form = away_form = ""
                lineup_status = "missing"
                lineage = {"lineup_mapping_status": "missing"}
        matches.append({
            **lineage, "match_id": match_id, "fixture_id": fixture_id, "league": lg, "home": item["home"], "away": item["away"],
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
