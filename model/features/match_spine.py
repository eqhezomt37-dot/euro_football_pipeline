"""11 联赛 × 5 季统一比赛对齐脊柱（以 fixtures.fixture_id 为唯一主锚点）。

对齐数据源：
  - fd_matches：fd_match_id 及基础 1X2 / 亚让 / 大小球收盘线
  - ESPN：合并 source_raw 与 context_raw 的 event_id 及 summary 覆盖状态
  - PitchAPI：合并 pitch_raw 与 context_raw，消除存储分裂，标记 stats/advanced/referee/coach
  - 赔率与事件覆盖：fixture_odds / web_odds_5d / titan_corner_odds / events
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[2]
_CODE_DIR = str(_ROOT / "code")
if _CODE_DIR not in _sys.path:
    _sys.path.insert(0, _CODE_DIR)

import hashlib
import json
import re
import sqlite3
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Iterable

import pandas as pd

from core.common import DB, FIVEDOLLAR_LEAGUES, normalize_season, open_readonly_db
from core.team_lookup import display_team, load_display_names, loose_key, translate_name

LEAGUE_BY_ID: dict[int, str] = {v: k for k, v in FIVEDOLLAR_LEAGUES.items()}


def history_digest(conn, table: str, columns: list[str]) -> bytes:
    """只校验累计态实际使用的历史列，赛前快照写入不影响历史指纹。"""
    digest = hashlib.sha256()
    # 固定行顺序，逐行保留主键、空值和数值类型，避免总和相同的修订漏检。
    order = "fetched_at, rowid" if "fetched_at" in columns else "rowid"
    for row in conn.execute(f"SELECT {','.join(columns)} FROM {table} ORDER BY {order}"):
        digest.update(repr(tuple(row)).encode("utf-8"))
    return digest.digest()


def event_history_digest(conn) -> tuple:
    """事件 JSON 正常修订会更新 fetched_at，按场校验，避免扫描整列大文本。"""
    fields = [row[1] for row in conn.execute("PRAGMA table_info(fixtures)")
              if row[1] not in ("raw_json", "fetched_at")]
    events = {row[1] for row in conn.execute("PRAGMA table_info(fixture_events)")}
    event_col = "fetched_at" if "fetched_at" in events else "events_json"
    revisions = None
    if conn.execute("PRAGMA table_info(fixture_revisions)").fetchone():
        revisions = history_digest(conn, "fixture_revisions", ["fixture_id", "old_kickoff"])
    return (history_digest(conn, "fixtures", fields),
            history_digest(conn, "fixture_events", ["fixture_id", event_col]), revisions)


def _parse_date(ts_str: str | None) -> date | None:
    """从 ISO 时间或 YYYY-MM-DD 字符串提取 UTC 日期。"""
    if not ts_str:
        return None
    text = str(ts_str).strip()
    if len(text) < 10:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
        except ValueError:
            return None


def _pitch_referee_name(payload: str | dict | None) -> str:
    """从 PitchAPI 直出或 raw 信封中读取裁判名称。"""
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except (TypeError, ValueError):
            return ""
    if not isinstance(payload, dict):
        return ""
    raw = payload.get("raw") if isinstance(payload.get("raw"), dict) else {}
    data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
    raw_data = raw.get("data") if isinstance(raw.get("data"), dict) else {}
    candidates = (
        raw_data.get("referee"),
        raw.get("referee"),
        data.get("referee"),
        payload.get("referee"),
    )
    for referee in candidates:
        if isinstance(referee, dict):
            referee = next((referee.get(key) for key in ("name", "displayName", "fullName")
                            if referee.get(key)), None)
        if referee is not None and str(referee).strip():
            return str(referee).strip()
    return ""


def _norm_team(
    name: str | None,
    league: str | None,
    display_names: tuple,
    source: str | None = None,
    source_id: str | None = None,
) -> str:
    """将不同来源的球队名称或来源 ID 归一化为统一键（中文标准名优先，loose_key 兜底）。"""
    if source and source_id:
        mapped = display_team(display_names, source, str(source_id), league, name or "")
        if mapped and mapped != (name or ""):
            return mapped
    if name:
        cn = translate_name(name, league=league)
        if cn and cn != name:
            return cn
        return loose_key(name)
    return ""


def _split_espn_name(name: str | None) -> tuple[str, str]:
    """拆分 ESPN 事件标题（如 'Away at Home' 或 'Home vs Away'）为 (home, away)。"""
    text = (name or "").strip()
    if " at " in text:
        away, home = text.split(" at ", 1)
        return home.strip(), away.strip()
    if " vs " in text:
        home, away = text.split(" vs ", 1)
        return home.strip(), away.strip()
    if " v " in text:
        home, away = text.split(" v ", 1)
        return home.strip(), away.strip()
    return "", ""


def _build_fixture_index(rows: list[dict]) -> dict[tuple[str, str, str], list[tuple[date, int]]]:
    """按 (league, norm_home, norm_away) 索引赛程日期与 fixture_id。"""
    idx: dict[tuple[str, str, str], list[tuple[date, int]]] = defaultdict(list)
    for r in rows:
        d = r["_date"]
        if d is not None and r["norm_home"] and r["norm_away"]:
            idx[(r["league"], r["norm_home"], r["norm_away"])].append((d, r["fixture_id"]))
    return idx


def _match_fixture(
    idx: dict[tuple[str, str, str], list[tuple[date, int]]],
    league: str,
    target_date: date | None,
    norm_home: str,
    norm_away: str,
    max_day_diff: int = 1,
) -> int | None:
    """在 ±max_day_diff 天窗口内匹配最近的 fixture_id。"""
    if target_date is None or not league or not norm_home or not norm_away:
        return None
    candidates = idx.get((league, norm_home, norm_away))
    if not candidates:
        return None
    best_id: int | None = None
    best_diff = max_day_diff + 1
    for d, fid in candidates:
        diff = abs((d - target_date).days)
        if diff <= max_day_diff and diff < best_diff:
            best_diff = diff
            best_id = fid
    return best_id


def _table_exists(cur: sqlite3.Cursor, name: str) -> bool:
    row = cur.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def _parse_duplicate_api_ids(raw: object) -> list[str]:
    """兼容 JSON 列表、单个标量及逗号/空白分隔的纯文本重复 API ID。"""
    if raw is None:
        return []
    text = str(raw).strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except (TypeError, ValueError):
        parsed = None
    if isinstance(parsed, list):
        return [str(x).strip() for x in parsed if x is not None and str(x).strip()]
    if isinstance(parsed, (int, str)) and str(parsed).strip():
        return [str(parsed).strip()]
    return [tok for tok in re.split(r"[\s,;]+", text) if tok]


def build_match_spine(
    db_path: Path | str = DB,
    leagues: Iterable[str] | None = None,
    seasons: Iterable[str] | None = None,
) -> pd.DataFrame:
    """构建 11 联赛 × 5 季统一比赛对齐脊柱 DataFrame。

    Args:
        db_path: SQLite 数据库路径，默认读取项目主库（只读 URI 模式）。
        leagues: 可选联赛过滤集合（中文名，如 {'英超', '西甲'}）。
        seasons: 可选赛季过滤集合（自动做 normalize_season 归一化）。
    """
    league_filter = set(leagues) if leagues else None
    season_filter = {normalize_season(s) for s in seasons} if seasons else None
    display_names = load_display_names()

    conn = open_readonly_db(db_path)
    try:
        cur = conn.cursor()
        # 1. 读取主锚点 fixtures（若表存在晚完赛/发布时间列则一并透传，绝不混入事后回填 fetched_at）
        fix_cols = {r[1] for r in cur.execute("PRAGMA table_info(fixtures)").fetchall()}
        opt_avail = [col for col in ("actual_end_at", "available_at", "label_available_at") if col in fix_cols]
        opt_sql = (", " + ", ".join(opt_avail)) if opt_avail else ""
        fix_rows = cur.execute(
            f"""
            SELECT fixture_id, league_id, kickoff_utc, season, status,
                   home_id, home_team, away_id, away_team,
                   home_goals, away_goals, home_corners, away_corners,
                   home_yellows, away_yellows, home_reds, away_reds{opt_sql}
            FROM fixtures
            """
        ).fetchall()

        # match_links 保留 API 重复别名；排除重复 API ID 对应的 fixture，并把其跨源信号路由回主 ID。
        duplicate_api_ids: set[str] = set()
        alias_to_canonical: dict[int, int] = {}
        canonical_espn_by_fid: dict[int, str] = {}
        if _table_exists(cur, "match_links"):
            ml_cols = {r[1] for r in cur.execute("PRAGMA table_info(match_links)").fetchall()}
            has_api = "api_id" in ml_cols
            has_espn = "espn_id" in ml_cols
            sel = ", ".join(c for c in ("api_id" if has_api else "NULL", "espn_id" if has_espn else "NULL", "duplicate_api_ids"))
            for api_id, espn_id, dup_raw in cur.execute(f"SELECT {sel} FROM match_links"):
                canon_fid = int(str(api_id).strip()) if api_id is not None and str(api_id).strip().isdigit() else None
                if canon_fid is not None and espn_id is not None and str(espn_id).strip():
                    canonical_espn_by_fid[canon_fid] = str(espn_id).strip()
                for alias in _parse_duplicate_api_ids(dup_raw):
                    duplicate_api_ids.add(alias)
                    if canon_fid is not None and alias.isdigit():
                        alias_to_canonical[int(alias)] = canon_fid

        records: list[dict] = []
        by_fid: dict[int, dict] = {}
        for r in fix_rows:
            fid, lid, k_utc, raw_season, status, hid, hteam, aid, ateam, hg, ag, hc, ac, hy, ay, hr, ar = r[:17]
            opt_vals = dict(zip(opt_avail, r[17:]))
            if str(fid) in duplicate_api_ids:
                continue
            league = LEAGUE_BY_ID.get(int(lid)) if lid is not None else None
            if not league:
                continue
            season = normalize_season(raw_season)
            if league_filter and league not in league_filter:
                continue
            if season_filter and season not in season_filter:
                continue
            nh = _norm_team(hteam, league, display_names)
            na = _norm_team(ateam, league, display_names)
            k_date = _parse_date(k_utc)
            rec = {
                "fixture_id": int(fid),
                "league": league,
                "season": season,
                "kickoff_utc": k_utc or "",
                "actual_end_at": opt_vals.get("actual_end_at"),
                "available_at": opt_vals.get("available_at"),
                "label_available_at": opt_vals.get("label_available_at"),
                "kickoff_date": k_date.isoformat() if k_date else "",
                "_date": k_date,
                "status": status or "",
                "home_id": hid,
                "home_team": hteam or "",
                "away_id": aid,
                "away_team": ateam or "",
                "norm_home": nh,
                "norm_away": na,
                "home_goals": hg,
                "away_goals": ag,
                "home_corners": hc,
                "away_corners": ac,
                "home_yellows": hy,
                "away_yellows": ay,
                "home_reds": hr,
                "away_reds": ar,
                # 对齐目标列初始化
                "fd_match_id": None,
                "b365ch": None,
                "b365cd": None,
                "b365ca": None,
                "psch": None,
                "pscd": None,
                "psca": None,
                "ahch": None,
                "b365cahh": None,
                "b365caha": None,
                "pcahh": None,
                "pcaha": None,
                "b365c_o25": None,
                "b365c_u25": None,
                "espn_event_id": canonical_espn_by_fid.get(int(fid)),
                "espn_has_summary": False,
                "pitch_id": None,
                "referee": "",
                "has_pitch_stats": False,
                "has_pitch_adv": False,
                "has_pitch_referee": False,
                "has_pitch_coach": False,
                "has_fixture_odds": False,
                "has_web_odds_5d": False,
                "has_titan_corner": False,
                "has_events": False,
            }
            records.append(rec)
            by_fid[int(fid)] = rec

        if not records:
            return pd.DataFrame()

        idx = _build_fixture_index(records)

        # 2. 对齐 fd_matches
        if _table_exists(cur, "fd_matches"):
            fd_by_id: dict[str, tuple] = {}
            for r in cur.execute(
                """
                SELECT match_id, league, match_date, kickoff_utc, home_team, away_team,
                       b365ch, b365cd, b365ca, psch, pscd, psca,
                       ahch, b365cahh, b365caha, pcahh, pcaha, b365c_o25, b365c_u25
                FROM fd_matches
                """
            ).fetchall():
                fd_mid, lg, mdate, kutc, ht, at = r[:6]
                fd_by_id[fd_mid] = r
                if league_filter and lg not in league_filter:
                    continue
                nh = _norm_team(ht, lg, display_names, source="FD")
                na = _norm_team(at, lg, display_names, source="FD")
                d = _parse_date(mdate) or _parse_date(kutc)
                fid = _match_fixture(idx, lg, d, nh, na)
                if fid is not None:
                    rec = by_fid[fid]
                    rec["fd_match_id"] = fd_mid
                    (
                        rec["b365ch"], rec["b365cd"], rec["b365ca"],
                        rec["psch"], rec["pscd"], rec["psca"],
                        rec["ahch"], rec["b365cahh"], rec["b365caha"],
                        rec["pcahh"], rec["pcaha"], rec["b365c_o25"], rec["b365c_u25"],
                    ) = r[6:]

        # 3. 读取 web_odds_5d（覆盖标记 + 辅助 fd_match_id / espn_id / events 标记）
        if _table_exists(cur, "web_odds_5d"):
            for fid_raw, fd_mid, espn_id, has_events in cur.execute(
                "SELECT fixture_id, fd_match_id, espn_id, "
                "CASE WHEN events_json IS NOT NULL AND trim(events_json) NOT IN ('', '[]', 'null') THEN 1 ELSE 0 END "
                "FROM web_odds_5d"
            ).fetchall():
                fid_mapped = alias_to_canonical.get(int(fid_raw), int(fid_raw)) if fid_raw is not None else None
                rec = by_fid.get(fid_mapped) if fid_mapped is not None else None
                if rec is None:
                    continue
                rec["has_web_odds_5d"] = True
                if not rec["fd_match_id"] and fd_mid:
                    rec["fd_match_id"] = fd_mid
                    if fd_mid in fd_by_id:
                        r = fd_by_id[fd_mid]
                        (
                            rec["b365ch"], rec["b365cd"], rec["b365ca"],
                            rec["psch"], rec["pscd"], rec["psca"],
                            rec["ahch"], rec["b365cahh"], rec["b365caha"],
                            rec["pcahh"], rec["pcaha"], rec["b365c_o25"], rec["b365c_u25"],
                        ) = r[6:]
                if not rec["espn_event_id"] and espn_id:
                    rec["espn_event_id"] = str(espn_id)
                if has_events:
                    rec["has_events"] = True

        # 4. 对齐 ESPN（合并 context_raw + source_raw）
        espn_to_fid: dict[str, int] = {}
        for rec in records:
            if rec["espn_event_id"]:
                espn_to_fid[str(rec["espn_event_id"])] = rec["fixture_id"]

        espn_summary_ids: set[str] = set()
        if _table_exists(cur, "context_raw"):
            for lg, mid, kind, payload_str in cur.execute(
                """
                SELECT competition, match_id, kind,
                       CASE WHEN kind = 'fixture' THEN payload END
                FROM context_raw
                WHERE source = 'ESPN' AND kind IN ('fixture', 'summary')
                """
            ):
                if lg not in LEAGUE_BY_ID.values():
                    continue
                if league_filter and lg not in league_filter:
                    continue
                if kind == "summary":
                    espn_summary_ids.add(str(mid))
                    continue
                try:
                    data = json.loads(payload_str)
                except (TypeError, ValueError):
                    continue
                d = _parse_date(data.get("date"))
                ht, at = _split_espn_name(data.get("name"))
                nh = _norm_team(ht, lg, display_names, source="ESPN")
                na = _norm_team(at, lg, display_names, source="ESPN")
                fid = _match_fixture(idx, lg, d, nh, na)
                if fid is not None:
                    eid = str(data.get("id") or mid)
                    by_fid[fid]["espn_event_id"] = eid
                    espn_to_fid[eid] = fid

        if _table_exists(cur, "source_raw"):
            for src, lg, sid, payload_str in cur.execute(
                "SELECT source, league, source_id, payload FROM source_raw WHERE source IN ('ESPN', '5Dollar')"
            ).fetchall():
                if league_filter and lg not in league_filter:
                    continue
                if src == "5Dollar":
                    try:
                        fid_int = int(sid)
                    except (TypeError, ValueError):
                        continue
                    rec = by_fid.get(alias_to_canonical.get(fid_int, fid_int))
                    if rec is not None:
                        try:
                            d = (json.loads(payload_str) or {}).get("data") or {}
                        except (TypeError, ValueError):
                            d = {}
                        if d.get("events"):
                            rec["has_events"] = True
                    continue

                # ESPN source_raw
                try:
                    payload = json.loads(payload_str)
                except (TypeError, ValueError):
                    continue
                ev = payload.get("event") or {}
                eid = str(ev.get("id") or sid)
                if payload.get("summary"):
                    espn_summary_ids.add(eid)
                if eid in espn_to_fid:
                    continue
                d = _parse_date(ev.get("date"))
                comps = (ev.get("competitions") or [{}])[0].get("competitors") or []
                h_cid = next((c.get("id") for c in comps if c.get("homeAway") == "home"), None)
                a_cid = next((c.get("id") for c in comps if c.get("homeAway") == "away"), None)
                nh = _norm_team(None, lg, display_names, source="ESPN", source_id=h_cid)
                na = _norm_team(None, lg, display_names, source="ESPN", source_id=a_cid)
                fid = _match_fixture(idx, lg, d, nh, na)
                if fid is not None:
                    by_fid[fid]["espn_event_id"] = eid
                    espn_to_fid[eid] = fid

        for eid, fid in espn_to_fid.items():
            if eid in espn_summary_ids:
                by_fid[fid]["espn_has_summary"] = True

        # 5. 对齐 PitchAPI（合并 context_raw + pitch_raw，消除存储分裂）
        pitch_to_fid: dict[str, int] = {}
        pitch_kinds_by_pid: dict[str, set[str]] = defaultdict(set)
        if _table_exists(cur, "context_raw"):
            for lg, mid, kind, payload_str in cur.execute(
                """
                SELECT competition, match_id, kind,
                       CASE WHEN kind = 'fixture' THEN payload END
                FROM context_raw
                WHERE source = 'PitchAPI'
                """
            ):
                if lg not in LEAGUE_BY_ID.values():
                    continue
                if league_filter and lg not in league_filter:
                    continue
                if kind in ("stats", "advanced", "referee", "coach", "events"):
                    pitch_kinds_by_pid[str(mid)].add(kind)
                    continue
                if kind != "fixture":
                    continue
                try:
                    data = json.loads(payload_str)
                except (TypeError, ValueError):
                    continue
                d = _parse_date(data.get("time_utc") or data.get("date"))
                ht_obj = data.get("home_team") or {}
                at_obj = data.get("away_team") or {}
                nh = _norm_team(ht_obj.get("name"), lg, display_names, source="PitchAPI", source_id=ht_obj.get("id"))
                na = _norm_team(at_obj.get("name"), lg, display_names, source="PitchAPI", source_id=at_obj.get("id"))
                fid = _match_fixture(idx, lg, d, nh, na)
                if fid is not None:
                    pid = str(data.get("id") or mid)
                    by_fid[fid]["pitch_id"] = pid
                    by_fid[fid]["referee"] = _pitch_referee_name(data)
                    pitch_to_fid[pid] = fid

        if _table_exists(cur, "pitch_raw"):
            for raw_mid, pid, kind, payload_str in cur.execute(
                "SELECT match_id, pitch_id, kind, CASE WHEN kind = 'fixture' THEN payload END FROM pitch_raw"
            ):
                fid = pitch_to_fid.get(str(pid))
                if fid is None and str(raw_mid).startswith("ESPN-"):
                    fid = espn_to_fid.get(str(raw_mid)[5:])
                if fid is None and str(raw_mid).startswith("5Dollar-"):
                    raw_num = str(raw_mid)[8:]
                    if raw_num.isdigit():
                        cand_fid = alias_to_canonical.get(int(raw_num), int(raw_num))
                        if cand_fid in by_fid:
                            fid = cand_fid
                if fid is not None:
                    rec = by_fid[fid]
                    if not rec["pitch_id"]:
                        rec["pitch_id"] = str(pid)
                    pitch_to_fid[str(pid)] = fid
                    if kind == "fixture":
                        referee = _pitch_referee_name(payload_str)
                        if referee:
                            rec["referee"] = referee
                            pitch_kinds_by_pid[str(pid)].add("referee")
                    else:
                        pitch_kinds_by_pid[str(pid)].add(kind)

        for pid, fid in pitch_to_fid.items():
            kinds = pitch_kinds_by_pid.get(pid, set())
            rec = by_fid[fid]
            if "stats" in kinds:
                rec["has_pitch_stats"] = True
            if "advanced" in kinds:
                rec["has_pitch_adv"] = True
            if "referee" in kinds:
                rec["has_pitch_referee"] = True
            if "coach" in kinds:
                rec["has_pitch_coach"] = True
            if "events" in kinds:
                rec["has_events"] = True

        # 6. 赔率覆盖标记：fixture_odds & titan_corner_odds
        if _table_exists(cur, "fixture_odds"):
            for (fid_raw,) in cur.execute("SELECT fixture_id FROM fixture_odds").fetchall():
                if fid_raw in by_fid:
                    by_fid[fid_raw]["has_fixture_odds"] = True

        if _table_exists(cur, "titan_corner_odds"):
            for lg, kutc, ht, at, fd_id in cur.execute(
                "SELECT league, kickoff_utc, home_team, away_team, fivedollar_id FROM titan_corner_odds"
            ).fetchall():
                if league_filter and lg not in league_filter:
                    continue
                fid = None
                if fd_id:
                    try:
                        cand = int(fd_id)
                        if cand in by_fid:
                            fid = cand
                    except (TypeError, ValueError):
                        pass
                if fid is None:
                    d = _parse_date(kutc)
                    nh = _norm_team(ht, lg, display_names)
                    na = _norm_team(at, lg, display_names)
                    fid = _match_fixture(idx, lg, d, nh, na)
                if fid is not None:
                    by_fid[fid]["has_titan_corner"] = True
    finally:
        conn.close()

    df = pd.DataFrame(records).drop(columns=["_date"])
    return df.sort_values(["kickoff_utc", "fixture_id"], kind="stable").reset_index(drop=True)


def summarize_alignment(spine_df: pd.DataFrame) -> pd.DataFrame:
    """按 (league, season) 统计各数据源与覆盖标记的对齐数量及对齐率（%）。"""
    if spine_df.empty:
        return pd.DataFrame()
    grouped = spine_df.groupby(["league", "season"], sort=True)
    rows = []
    for (league, season), g in grouped:
        n = len(g)
        rows.append(
            {
                "league": league,
                "season": season,
                "total": n,
                "fd_pct": round(g["fd_match_id"].notna().mean() * 100.0, 2),
                "espn_pct": round(g["espn_event_id"].notna().mean() * 100.0, 2),
                "pitch_pct": round(g["pitch_id"].notna().mean() * 100.0, 2),
                "pitch_stats_pct": round(g["has_pitch_stats"].mean() * 100.0, 2),
                "pitch_adv_pct": round(g["has_pitch_adv"].mean() * 100.0, 2),
                "pitch_ref_pct": round(g["has_pitch_referee"].mean() * 100.0, 2),
                "pitch_coach_pct": round(g["has_pitch_coach"].mean() * 100.0, 2),
                "fixture_odds_pct": round(g["has_fixture_odds"].mean() * 100.0, 2),
                "web_odds_5d_pct": round(g["has_web_odds_5d"].mean() * 100.0, 2),
                "titan_corner_pct": round(g["has_titan_corner"].mean() * 100.0, 2),
                "events_pct": round(g["has_events"].mean() * 100.0, 2),
            }
        )
    return pd.DataFrame(rows)
