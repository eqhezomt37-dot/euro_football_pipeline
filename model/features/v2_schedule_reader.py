"""V2 日推轻量读取器：只构造赛程、收盘回退与阵容球员映射所需状态。"""
from __future__ import annotations

import csv
import json
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from core.common import BIG5_LEAGUES, DB, open_readonly_db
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


def load_v2_history_state(project_root: Path = PROJECT_ROOT) -> dict:
    """只读取赛程发现和阵容映射所需列，不计算 V3 特征历史状态（按三表文件指纹进程内复用）。"""
    output = project_root / "output"
    paths = (
        output / "五大联赛" / "01_五大联赛盘口.csv",
        output / "五大联赛" / "02_五大联赛比赛数据.csv",
        output / "五大联赛" / "03_五大联赛球员数据.csv",
    )
    stat_key = tuple((str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths)
    cached = _HISTORY_STATE_CACHE.get(stat_key)
    if cached is not None:
        return cached
    with paths[0].open(encoding="utf-8-sig", newline="") as stream:
        odds_rows = list(csv.DictReader(stream))
    with paths[1].open(encoding="utf-8-sig", newline="") as stream:
        match_rows = list(csv.DictReader(stream))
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

    odds_by_id = {row["比赛ID"]: row for row in odds_rows}
    player_name_to_pid: dict[str, dict[str, str]] = defaultdict(dict)
    player_shirt_to_pid: dict[str, dict[str, str]] = defaultdict(dict)
    player_stats_hist: set[str] = set()
    with paths[2].open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["比赛ID"] not in odds_by_id:
                continue
            player_id, team = str(row["球员ID"]), str(row.get("球队") or "")
            name = str(row.get("球员原名") or "")
            shirt = str(row.get("球衣号") or "").strip()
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
