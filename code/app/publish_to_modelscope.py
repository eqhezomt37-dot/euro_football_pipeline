"""只读汇总现役选单和已结算台账，生成看板数据并推送到魔搭私有数据集。"""
from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, time, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
from tempfile import TemporaryDirectory
from concurrent.futures import Future
from threading import Thread
from typing import Any
from time import monotonic, sleep
from urllib.request import Request, urlopen

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.cloud_scheduler import (
    BJT, DEFAULT_DB, ROOT, build_plan as cloud_plan, file_lock, parse_utc, sales_date, schedule_overview, state_read, state_write, zc_deadline,
)
from app.feed_state import (
    LONG_UNRESOLVED_SPECIAL_STATUSES,
    SPECIAL_SETTLEMENT_GRACE,
    TERMINAL_SPECIAL_STATUSES,
    resolve_special_settlement,
    resolve_track_status,
    summarize_wave_progress,
)
from app.release import (
    ALL_LANES,
    LanePointerStore,
    compute_two_sided_cusum,
    evaluate_three_ledgers,
)
from core.common import load_env_vars, normalize_fixture_id, open_readonly_db
from core.settlement import (
    BOARD_OUTCOMES,
    id_filter_clauses as _id_filter_clauses,
    is_single_integer_pk as _is_single_integer_pk,
    load_finished_fixtures,
    settle_fixture_pick as _settle_fixture_pick,
)


PICKS_DIR = ROOT / "output" / "每日推荐"
LOCAL_OUT = ROOT / "output" / "studio_feed" / "latest_picks.json"
SNAPSHOTS = LOCAL_OUT.parent / "snapshots"
LANE_STORE_DIR = LOCAL_OUT.parent / "lane_releases"
ACTIVE_PATH = ROOT / "model" / "registry" / "deployments" / "active.json"
ENV_KEYS = {
    "MODELSCOPE_TOKEN", "FEED_REPO_ID", "STUDIO_REPO_ID", "VIEWER_PASSWORD", "VIEWER_USERNAME",
    "FEISHU_WEBHOOK_URL", "WXPUSHER_APP_TOKEN", "WXPUSHER_UIDS", "SKIP_MODELSCOPE_UPLOAD",
}
SIDES = {"over": "大", "under": "小", "home": "主", "away": "客", "draw": "平"}
HIGH_TIERS = {"高置信", "高置信精选", "高置信门槛精选", "高强度信号", "超级强信号", "high_confidence", "super_signal"}
SPECIAL_FIXTURE_STATUSES = {
    "postponed", "delayed", "rescheduled", "deferred", "abandoned", "suspended",
    "interrupted", "cancelled", "canceled", "awarded",
}
S2_OFFICIAL_ONLY_SINCE = date(2026, 12, 6)
# 临场 VIP 加注已由生产推理关闭，发布端也执行同一锁定，防止旧评分字段恢复徽章或 1.5u。
LIVE_VIP_STAKING_ENABLED = False


def _live_confirm_policy() -> str:
    """统一经 deployment 模块读取部署策略；配置缺失或损坏时按 S2 拦截临场新晋。"""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from model.registry.deployment import get_live_confirm_policy

    return get_live_confirm_policy(active_path=ACTIVE_PATH)


def _vip_policy_and_min() -> tuple[str, float]:
    """统一读取临场 VIP 策略与早盘双确认门槛；缺省回退旧 prob_head。"""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from model.registry.deployment import get_vip_policy, load_active_deployment

    policy = get_vip_policy(active_path=ACTIVE_PATH)
    early_min = 1.90
    try:
        cfg = json.loads(ACTIVE_PATH.read_text(encoding="utf-8-sig")) if ACTIVE_PATH.is_file() else load_active_deployment()
        if isinstance(cfg, dict) and cfg.get("vip_consensus_early_min") is not None:
            early_min = float(cfg["vip_consensus_early_min"])
    except (OSError, UnicodeError, ValueError, TypeError):
        pass
    return policy, early_min


def live_wave_times(db_path: Path | None, sale_day: date) -> dict[str, datetime]:
    """按生产排程建立比赛 ID 到临场波次触发时间的映射。"""
    if db_path is None or not db_path.is_file():
        return {}
    try:
        return {
            normalize_fixture_id(fixture["fixture_id"]): job["at"]
            for job in cloud_plan(db_path, sale_day, start_at=time(12)) if job["kind"] == "live"
            for fixture in job["fixtures"]
        }
    except (OSError, sqlite3.Error, ValueError):
        return {}


def due_for_live(sale_day: date, kickoff: datetime, now: datetime, match_id: str = "",
                 wave_times: dict[str, datetime] | None = None, current_day: date | None = None) -> bool:
    """历史销售日已到期；当日优先按所属合并波次，否则回退到开球前 20 分钟。"""
    if sale_day < (current_day or sales_date(now)):
        return True
    wave_at = (wave_times or {}).get(normalize_fixture_id(match_id))
    return now.astimezone(BJT) >= (wave_at or kickoff - timedelta(minutes=20))


_match_key = normalize_fixture_id


def _kickoff_value(value) -> datetime | None:
    try:
        return parse_utc(str(value)) if value else None
    except (TypeError, ValueError):
        return None


def latest_kickoff_times(db_path: Path | None, snapshots: Path, sale_day: date,
                         match_ids: set[str] | None = None, official_live_only: bool = False,
                         db_conn: sqlite3.Connection | None = None) -> dict[str, datetime]:
    """合并只读赛程表与临场快照，返回各场最新可用开球时间。"""
    latest = {}
    observed = {}
    if db_conn is not None or (db_path is not None and db_path.is_file()):
        conn = db_conn or open_readonly_db(db_path)
        owns_conn = db_conn is None
        try:
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            ids = {_match_key(value) for value in (match_ids or ()) if _match_key(value)}
            if "upcoming_fixtures" in tables and (match_ids is None or ids):
                up_info = conn.execute("PRAGMA table_info(upcoming_fixtures)").fetchall()
                col_types = {row[1]: row[2] for row in up_info}
                columns = set(col_types)
                if {"fixture_id", "kickoff_utc"}.issubset(columns):
                    fetched = ", fetched_at" if "fetched_at" in columns else ""
                    clauses = [("", ())] if match_ids is None else _id_filter_clauses(
                        "fixture_id", col_types.get("fixture_id", ""), match_ids,
                        include_prefixed_text=True,
                        integer_pk_only=_is_single_integer_pk(up_info, "fixture_id"),
                    )
                    for clause, params in clauses:
                        for row in conn.execute(f"SELECT fixture_id, kickoff_utc{fetched} FROM upcoming_fixtures{clause}", params):
                            key, kickoff = _match_key(row[0]), _kickoff_value(row[1])
                            if key and kickoff:
                                latest[key] = kickoff
                                observed[key] = _kickoff_value(row[2]) if fetched else None
            if "fixtures" in tables and (match_ids is None or ids):
                fix_info = conn.execute("PRAGMA table_info(fixtures)").fetchall()
                col_types = {row[1]: row[2] for row in fix_info}
                columns = set(col_types)
                id_column = "fixture_id" if "fixture_id" in columns else "match_id" if "match_id" in columns else None
                if id_column and "kickoff_utc" in columns:
                    updated = next((name for name in ("fetched_at", "updated_at") if name in columns), None)
                    suffix = f", {updated}" if updated else ""
                    clauses = [("", ())] if match_ids is None else _id_filter_clauses(
                        id_column, col_types.get(id_column, ""), match_ids,
                        include_prefixed_text=True,
                        integer_pk_only=_is_single_integer_pk(fix_info, id_column),
                    )
                    for clause, params in clauses:
                        for row in conn.execute(f"SELECT {id_column}, kickoff_utc{suffix} FROM fixtures{clause}", params):
                            key, kickoff = _match_key(row[0]), _kickoff_value(row[1])
                            if key and kickoff and key not in latest:
                                latest[key] = kickoff
                                observed[key] = _kickoff_value(row[2]) if updated else None
        finally:
            if owns_conn:
                conn.close()

    # 临场入选 CSV 会漏掉落选场次；全量 scores 快照仍保留这些场次的最新赛程时间。
    for live_path in (snapshots / f"live_{sale_day}.csv", snapshots / f"live_{sale_day}_scores.csv"):
        if live_path.is_file():
            file_observed = datetime.fromtimestamp(live_path.stat().st_mtime, timezone.utc)
            for row in read_rows(live_path):
                if (official_live_only and live_path.name == f"live_{sale_day}.csv"
                        and row.get("decision_type") != "official_pick"):
                    continue
                key = _match_key(row.get("fixture_id") or row.get("match_id"))
                kickoff = _kickoff_value(row.get("kickoff_utc"))
                seen = _kickoff_value(row.get("odds_collected_at")) or file_observed
                if key and kickoff and (key not in latest or observed.get(key) is None or seen >= observed[key]):
                    latest[key] = kickoff
                    observed[key] = seen
    return latest


def latest_fixture_statuses(db_path: Path | None, match_ids: set[str] | None = None) -> dict[str, str]:
    """只读读取当前赛程和历史赛事状态，供特殊赛况规则使用。"""
    if db_path is None or not db_path.is_file():
        return {}
    conn = open_readonly_db(db_path)
    try:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        statuses = {}
        ids = {_match_key(value) for value in (match_ids or ()) if _match_key(value)}
        if match_ids is not None and not ids:
            return statuses
        for table in ("fixtures", "upcoming_fixtures"):
            if table not in tables:
                continue
            tbl_info = conn.execute(f"PRAGMA table_info({table})").fetchall()
            col_types = {row[1]: row[2] for row in tbl_info}
            columns = set(col_types)
            id_column = "fixture_id" if "fixture_id" in columns else "match_id" if "match_id" in columns else None
            if not id_column or "status" not in columns:
                continue
            clauses = [("", ())] if match_ids is None else _id_filter_clauses(
                id_column, col_types.get(id_column, ""), match_ids,
                include_prefixed_text=True,
                integer_pk_only=_is_single_integer_pk(tbl_info, id_column),
            )
            for clause, params in clauses:
                for row in conn.execute(f"SELECT {id_column}, status FROM {table}{clause}", params):
                    key = _match_key(row[0])
                    status = str(row[1] or "").strip().casefold()
                    if key and status:
                        statuses[key] = status
        return statuses
    finally:
        conn.close()


def _decision_key(row: dict) -> tuple[str, str, str, str]:
    """统一结算统计的匹配键，兼容 5Dollar- 前缀。"""
    match_id = row.get("match_id") or ""
    market_key = row.get("market_key") or row.get("market_key_or_market") or row.get("market") or ""
    side = row.get("side_tag") or row.get("side") or ""
    return (str(row.get("run_date") or ""), _match_key(match_id), str(market_key).casefold(), _side_norm(side))


# 因线上事故明确下架不展示且不计入战绩的场次（销售日, 规范化 match_id）：
# 2026-12-14 凌晨受 V3.4 双确认 VIP 路径 Bug 影响，按确认保留未在早盘发布的西班牙人单下架；
# 尤文图斯 vs 蒙扎（1165840335）因早盘已展示且满足早临双确认，已恢复展示并按双确认重点补标。
_SUPPRESSED_PICKS = frozenset({
    ("2026-12-14", "919144402"),   # 西甲 西班牙人 vs 塞尔塔
})


def _is_suppressed_pick(sale, match_id) -> bool:
    """匹配已确认下架不展示的事故场次，既不推看板也不计入结算统计。"""
    return (str(sale or ""), _match_key(match_id)) in _SUPPRESSED_PICKS


def _is_voided_pick(sale, match_id, market_key, side, line) -> bool:
    """仅匹配已核实的历史误发，展示字段里的队名不参与判断。"""
    return (sale, _match_key(match_id), market_key, _side_norm(side), number(line)) == (
        "2026-12-05", "2088545865", "away_card_ft", "小", 2.25,
    )


def _voided_decision_ids(tables: Path, rows) -> set[str]:
    """正式台账的方向可通过 forecast_id 回连，盘口以执行线为准。"""
    excluded = set()
    forecast_sides = None
    for row in rows:
        sale, match_id, market, side = _decision_key(row)
        if _is_suppressed_pick(sale, match_id):
            excluded.add(row.get("decision_id"))
            continue
        if sale != "2026-12-05" or match_id != "2088545865":
            continue
        if not market and row.get("pair_id") == f"{match_id}_away_card_ft":
            market = "away_card_ft"
        line = number(row.get("exec_line"))
        if line is None:
            line = number(row.get("line", row.get("cur_line")))
        if market != "away_card_ft" or line != 2.25:
            continue
        if not side:
            if forecast_sides is None:
                forecast_sides = {f["forecast_id"]: f.get("side_tag") for f in read_rows(tables / "v2_forecasts.csv")
                                  if f.get("forecast_id")}
            side = forecast_sides.get(row.get("forecast_id"))
        if _is_voided_pick(sale, match_id, market, side, line):
            excluded.add(row.get("decision_id"))
    return excluded


def load_env() -> None:
    """只加载看板和告警所需变量，系统环境变量优先。"""
    load_env_vars(ENV_KEYS, env_file=ROOT / ".env")


def read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if path.suffix == ".csv":
            return list(csv.DictReader(stream))
        content = json.load(stream)
    rows = content.get("picks") if isinstance(content, dict) else content
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("选单 JSON 必须是对象列表或包含 picks 对象列表")
    return rows


def number(value) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if not isinstance(value, bool) and math.isfinite(result) else None


def sanitize_market(value: str) -> str:
    """清洗玩法名称中的内部星号与敏感字眼，统一用 emoji 表达。"""
    text = value.replace("*", "").strip()
    for token in ("角球", "角旗", "角"):
        if token in text:
            text = text.replace(token, " 🚩")
    for token in ("大小牌", "牌数", "黄牌", "牌"):
        if token in text:
            text = text.replace(token, " 🟨")
            break
    return " ".join(text.split())


def _market_dim(market_key: str, market_text: str) -> str:
    """只返回玩法大类，避免发布内部玩法键。"""
    key, text = str(market_key or "").casefold(), str(market_text or "")
    if "corner" in key or "🚩" in text or "角" in text:
        return "corner"
    if "card" in key or "🟨" in text or "牌" in text:
        return "card"
    return "goal"


def _side_norm(value) -> str:
    side = str(value or "").strip()
    return SIDES.get(side.casefold(), side)


def _score_index(path: Path, *, rows: list[dict] | None = None) -> tuple[dict, set[str]]:
    """按匿名前不输出的原始比赛键读取全量打分，仅供本次内存匹配。"""
    rows = read_rows(path) if rows is None else rows
    index: dict[tuple[str, str, str], list[dict]] = {}
    match_ids = set()
    for row in rows:
        match_id = _match_key(row.get("match_id"))
        if not match_id:
            continue
        match_ids.add(match_id)
        key = (match_id, str(row.get("market_key") or "").strip(), _side_norm(row.get("side_tag")))
        index.setdefault(key, []).append({
            "line": number(row.get("line")), "hk_odds": number(row.get("hk_odds")),
            "score": number(row.get("score")),
        })
    return index, match_ids


def _score_match(index: dict, match_id: str, market_key: str, side: str, line: float | None) -> dict | None:
    rows = index.get((_match_key(match_id), market_key, _side_norm(side)), [])
    if not rows:
        return None
    if line is not None:
        exact = [row for row in rows if row["line"] is not None and abs(row["line"] - line) <= 1e-9]
        if exact:
            return exact[0]
    return max(rows, key=lambda row: row["score"] if row["score"] is not None else float("-inf"))


def _load_settlements(picks_dir: Path, start_day: date, end_day: date) -> dict:
    """只读既有决策与结算表，为发布选单补充赛后结果。"""
    tables = picks_dir / "v2_tables"
    decisions = {row.get("decision_id"): row for row in read_rows(tables / "v2_decisions.csv")
                 if start_day.isoformat() <= str(row.get("run_date") or "") <= end_day.isoformat()}
    voided_ids = _voided_decision_ids(tables, decisions.values())
    result = {}
    for settled in read_rows(tables / "v2_settlements.csv"):
        decision_id = settled.get("decision_id")
        decision = decisions.get(decision_id)
        unit = number(settled.get("unit"))
        if decision is None or decision_id in voided_ids or unit not in BOARD_OUTCOMES:
            continue
        run_date = str(decision.get("run_date") or "")
        match_id = str(decision.get("match_id") or settled.get("match_id") or "").strip()
        market_key = str(decision.get("market_key") or decision.get("market_key_or_market") or "").strip()
        # 结算台账按执行盘口线复用，换线且无新记录时交由主库按当前线重算。
        line = number(decision.get("exec_line"))
        if line is None:
            line = number(decision.get("line"))
        if line is None:
            line = number(decision.get("cur_line"))
        line = round(line, 3) if line is not None else None
        market = sanitize_market(display_text(decision.get("market")))
        side = _side_norm(decision.get("side_tag") or decision.get("side"))
        actual_value = number(settled.get("actual_value"))
        if actual_value is None:
            actual_value = number(settled.get("actual_metric_value"))
        home, away = number(settled.get("actual_home_score")), number(settled.get("actual_away_score"))
        market_key = str(decision.get("market_key") or decision.get("market_key_or_market") or "").casefold()
        is_goal = not any(token in market_key for token in ("corner", "card", "角", "牌"))
        actual_text = (f"⚽ {home:g}:{away:g}" if is_goal and home is not None and away is not None else
                       f"实出 {actual_value:g}" if actual_value is not None else
                       f"⚽ {home:g}:{away:g}" if home is not None and away is not None else None)
        item = {"outcome": BOARD_OUTCOMES[unit],
                "actual_text": actual_text}
        if match_id:
            result[(run_date, match_id, market_key or market, side, line)] = item
        matchup = display_text(decision.get("matchup"))
        if not matchup:
            home_team, away_team = display_text(decision.get("home_team")), display_text(decision.get("away_team"))
            matchup = f"{home_team} vs {away_team}" if home_team and away_team else ""
        if matchup and market:
            result[(run_date, matchup, market, side, line)] = item
    return result


def _load_fixture_settlements(db_path: Path | None, match_ids: set[str]) -> dict:
    """经统一结算核只读加载主库完赛统计，保持台账与看板完全同口径。"""
    if db_path is None or not db_path.is_file() or not match_ids:
        return {}
    conn = open_readonly_db(db_path)
    try:
        return load_finished_fixtures(conn, match_ids, finished_only=True)
    finally:
        conn.close()


_NON_SECRET_ENV_KEYS = {"FEED_REPO_ID", "VIEWER_USERNAME", "WXPUSHER_UIDS", "SKIP_MODELSCOPE_UPLOAD"}


def _contains_secret(value: str) -> bool:
    """拦截与已配置密钥完全一致或包含长密钥子串的展示文本。"""
    for key in (*ENV_KEYS, "FIVEDOLLAR_API_KEY", "PITCHAPI_KEY", "THE_ODDS_API_KEY", "ODDSPAPI_API_KEY"):
        secret = os.getenv(key, "")
        if secret and key not in _NON_SECRET_ENV_KEYS:
            if value == secret or (len(secret) >= 8 and secret in value):
                return True
    return False


def display_text(value) -> str:
    # 展示文本限队名和玩法等短名称，拒绝路径、URL、结构化内容及已配置密钥。
    if not isinstance(value, str):
        return ""
    value = value.strip()
    if not re.fullmatch(r"[\w .·&'’()（）*+\-]{1,100}", value) or _contains_secret(value):
        return ""
    return value


def _peer_text(value) -> str:
    """允许核价简短文本含 @ 与 /，仍严格拦截路径、URL 与密钥。"""
    if not isinstance(value, str):
        return ""
    value = value.strip()
    if not value or "://" in value or "\\" in value:
        return ""
    if not re.fullmatch(r"[\w .·&'’()（）*+\-@/,:：，]{1,60}", value) or _contains_secret(value):
        return ""
    return value


def project_pick(row: dict, day: date, slot: str, section: str) -> tuple | None:
    decision = row.get("decision_type")
    stake = number(row.get("stake_units"))
    if (decision and decision not in ("official_pick", "reference_pick")) or (stake is not None and stake <= 0):
        return None
    raw_bjt = row.get("kickoff_bjt")
    try:
        if row.get("kickoff_utc"):
            kickoff = parse_utc(row["kickoff_utc"])
        else:
            kickoff = datetime.fromisoformat(raw_bjt)
            kickoff = kickoff.replace(tzinfo=BJT) if kickoff.tzinfo is None else kickoff.astimezone(BJT)
    except (AttributeError, TypeError, ValueError):
        return None
    if section != "big5" and sales_date(kickoff) != day:
        return None
    if section == "big5" and slot == "early" and kickoff.date() == day and kickoff.time() < time(19):
        return None
    matchup = display_text(row.get("matchup"))
    if not matchup:
        home = display_text(row.get("home_team"))
        away = display_text(row.get("away_team"))
        if not home or not away:
            return None
        matchup = f"{home} vs {away}"
    market = sanitize_market(display_text(row.get("market")))
    side = display_text(row.get("side_tag") or row.get("side"))
    side = SIDES.get(side.casefold(), side)
    if not market or not side:
        return None
    line = number(row.get("line"))
    if line is None:
        line = number(row.get("cur_line"))
    if line == 0:
        line = 0.0  # 平手盘的 -0.0 与 0.0 属于同一盘口线。
    odds = number(row.get("hk_odds"))
    if odds is None:
        odds = number(row.get("hk"))
    score = number(row.get("score"))
    # 保留盘口线、产品和销售日边界，发布端只输出匿名标识，不发源 ID 或模型字段。
    fixture_id = str(row.get("fixture_id") or "").strip()
    match_id = str(row.get("match_id") or fixture_id or "").strip()
    market_key = str(row.get("market_key") or "").strip()
    signal_track = str(row.get("signal_track") or "main").strip() or "main"
    key = (day.isoformat(), section, _match_key(match_id) or matchup, market_key or market, side)
    # 独立角球赛道单独加后缀，防止早盘主推与临场独立角球同合约碰撞合体，同时保持主推 pick_id 向后一致。
    if signal_track != "main":
        key = (*key, signal_track)
    pick_id = hashlib.sha256(json.dumps(key, ensure_ascii=False).encode("utf-8")).hexdigest()[:24]
    quote_origin = str(row.get("quote_origin") or "")
    quote_origin = "推算盘" if "推算盘" in quote_origin else "真实盘" if "真实盘" in quote_origin else None
    peer_parts = []
    for label, field in (("皇冠", "crown_quote_text"), ("平博", "pinnacle_quote_text")):
        quote = str(row.get(field) or "").replace("待联网速查", "").strip()
        safe_quote = _peer_text(quote)
        if safe_quote:
            item = f"{label} {safe_quote}"[:30]
            if item not in peer_parts:
                peer_parts.append(item)
    peer_hint = _peer_text(" / ".join(peer_parts)) or None
    # S2 资格只来自正式入选且实际 stake 大于 0 的选单。
    pick = {
        "pick_id": pick_id, "sales_date": day.isoformat(), "section": section, "slot": slot,
        "league": display_text(row.get("league")), "matchup": matchup,
        "kickoff_bjt": kickoff.isoformat(timespec="seconds"), "market": market, "market_dim": _market_dim(market_key, market), "side": side,
        "line": line, "hk_odds": odds,
        "quote_origin": quote_origin, "peer_hint": peer_hint,
        "confidence": "高置信" if str(row.get("signal_tier") or row.get("confidence")) in HIGH_TIERS else "常规",
        "stake_units": stake if stake is not None and stake > 0 else None,
        "signal_track": "corner_solo" if str(row.get("signal_track") or "") == "corner_solo" else "main",
        "board_score": number(row.get("board_score")),
        "is_vip": str(row.get("is_vip") or "").strip().casefold() in {"true", "1", "yes"},
        "double_confirmed": False,
        # 内部标记：L5b 跨庄角球开盘强挺升重点，供路线 B 临场新晋分层豁免，发布 JSON 前剥离。
        "_ext_vip_boost": str(row.get("ext_vip_boost") or "").strip().casefold() in {"true", "1", "yes"},
        "_official_pick": row.get("decision_type") == "official_pick" and stake is not None and stake > 0,
        "_match_id": match_id, "_fixture_id": fixture_id, "_market_key": market_key,
        "_home_team": row.get("home_team"), "_away_team": row.get("away_team"),
    }
    # 只公开版本号，不下发内部模型配置名。
    version = re.search(r"-v(\d+\.\d+\.\d+)$", str(row.get("model_prod") or ""))
    if version:
        pick["model_version"] = "V" + version.group(1)
    # 缺失源标识的候选可展示，但不能证明是早临同单。
    return pick, bool(match_id and market_key), round(score, 3) if score is not None else None


def _track_reason(
    status: str,
    early_odds: float | None,
    live_odds: float | None,
    early_score: float | None = None,
    live_score: float | None = None,
    early_line: float | None = None,
    live_line: float | None = None,
    is_hcap: bool = False,
) -> str:
    line_text = f"线 {early_line:g}→{live_line:g}" if early_line is not None and live_line is not None else ""
    score_text = (f"分 {early_score:.3f} → {live_score:.3f} ({live_score - early_score:+.3f})"
                  if early_score is not None and live_score is not None else "")
    detail = ", ".join(value for value in (line_text, score_text) if value)
    if status == "confirmed":
        return f"双轮确认，{detail}" if detail else "双轮确认，信号维持"
    if status == "line_shifted":
        if early_line is not None and live_line is not None:
            hcap = is_hcap or early_line < 0 or live_line < 0
            if hcap and early_line * live_line < 0:
                move_text = "反让"
            else:
                delta = (abs(live_line) - abs(early_line)) if hcap else (live_line - early_line)
                move_text = f"{'升盘' if delta > 0 else '降盘'} {abs(delta):g}"
        else:
            move_text = "变线"
        return f"早临确认（{move_text}）：{detail}" if detail else f"早临盘口变线（{move_text}）"
    if status == "cancelled":
        if live_score is not None and live_score >= 1.6 and live_odds is not None and live_odds < 0.76:
            return "临场水位低于门槛，暂不关注"
        if early_score is not None and live_score is not None:
            return f"早盘 {early_score:.3f} → 临场 {live_score:.3f} ({live_score - early_score:+.3f})，{line_text + '，' if line_text else ''}未达入选门槛，暂不关注"
        if early_score is not None:
            return f"早盘评分 {early_score:.3f}，未达入选门槛，暂不关注"
        return "未达入选门槛，暂不关注"
    if status == "reversed":
        return "临场信号反向翻转，方向不一致"
    if status == "attenuated":
        return "临场信号衰减至门槛边缘，暂不关注"
    if status == "added":
        if early_score is not None and live_score is not None:
            return f"早盘 {early_score:.3f} → 临场 {live_score:.3f} ({live_score - early_score:+.3f})，临场新入选"
        if live_score is not None:
            return f"临场新入选，评分 {live_score:.3f}"
        return "临场新入选"
    if status == "early_only":
        return "早盘已锁定，待赛前 15min 临场复核"
    return "早盘已锁定，待赛前 15min 临场复核"


def build_feed(slot: str, *, now: datetime | None = None, picks_dir: Path | None = None,
               snapshots: Path | None = None, target_day: date | None = None,
               db_path: Path | None = None, _days_window: int = 3,
               _include_addons: bool = True, _release_identity: dict | None = None) -> dict:
    now = now or datetime.now(BJT)
    day = target_day or sales_date(now)
    custom_paths = picks_dir is not None or snapshots is not None
    picks_dir = picks_dir or PICKS_DIR
    snapshots = snapshots or SNAPSHOTS
    live_confirm_policy = _live_confirm_policy()
    official_only_policy = live_confirm_policy in ("same_category_swap", "route_b_layered")
    if db_path is None and not custom_paths and DEFAULT_DB.is_file():
        db_path = DEFAULT_DB
    picks = {}
    big5_tracks: dict[tuple[str, str], dict[str, dict]] = {}
    score_indexes = {}
    scored_match_ids = {}
    source_files = {}
    early_counts = {}
    early_pick_ids = {}
    snapshot_exists = {}
    wave_times_by_day = {}
    latest_kickoffs_by_day = {}
    early_kickoffs_by_day = {}
    candidate_ids = set()
    candidate_ids_by_day = {}
    # 同一次 build_feed 内对同一快照/评分 CSV 只读盘一次，避免 4–6 遍重复 IO。
    rows_cache: dict[Path, list[dict]] = {}

    def _cached_rows(file_path: Path) -> list[dict]:
        cached = rows_cache.get(file_path)
        if cached is None:
            cached = read_rows(file_path)
            rows_cache[file_path] = cached
        return cached

    # 看板日常展示三日；源文件读取仍按销售日循环，跨日改期的历史快照不受 UI 窗口限制。
    for offset in range(_days_window):
        date_key = day - timedelta(days=offset)
        day_ids = candidate_ids_by_day.setdefault(date_key, set())
        for track in ("early", "live"):
            path = snapshots / f"{track}_{date_key}.csv"
            if not path.is_file() and path.with_suffix(".json").is_file():
                path = path.with_suffix(".json")
            if track == "early" and not path.is_file():
                path = picks_dir / f"v2_picks_{date_key}.csv"
            for input_path in (path, snapshots / f"{track}_{date_key}_scores.csv"):
                for row in _cached_rows(input_path):
                    row_ids = {
                        value for field in ("fixture_id", "match_id")
                        for value in (str(row.get(field) or "").strip(), _match_key(row.get(field))) if value
                    }
                    candidate_ids.update(row_ids)
                    day_ids.update(row_ids)
    # 四日看板外，只回看确有赛程移动的历史销售日，保留其原销售日直至完赛结算。
    archive_by_day = {}
    historical_fixture_ids = {}
    archive_root = snapshots
    if _include_addons and archive_root.is_dir():
        for path in archive_root.glob("early_*.csv"):
            try:
                sale_day = date.fromisoformat(path.stem.removeprefix("early_"))
            except ValueError:
                continue
            if sale_day > day - timedelta(days=3):
                continue
            rows_by_id = archive_by_day.setdefault(sale_day, {})
            for row in read_rows(path):
                stake = number(row.get("stake_units"))
                if row.get("decision_type") != "official_pick" or stake is None or stake <= 0:
                    continue
                key = _match_key(row.get("fixture_id") or row.get("match_id"))
                kickoff = _kickoff_value(row.get("kickoff_utc") or row.get("kickoff_bjt"))
                if key and kickoff:
                    rows_by_id.setdefault(key, kickoff)
    historical_days = set()
    archive_conn = (open_readonly_db(db_path)
                    if archive_by_day and db_path is not None and db_path.is_file() else None)
    try:
        for sale_day, early_times in archive_by_day.items():
            ids = set(early_times)
            moved_ids = set()
            for start in range(0, len(ids), 400):
                chunk = set(sorted(ids)[start:start + 400])
                latest = latest_kickoff_times(
                    db_path, snapshots, sale_day, chunk,
                    official_live_only=official_only_policy and sale_day >= S2_OFFICIAL_ONLY_SINCE,
                    db_conn=archive_conn,
                )
                moved_ids.update(key for key, old in early_times.items()
                                 if key in chunk and key in latest
                                 and abs(latest[key] - old) >= timedelta(minutes=1)
                                 and latest[key].astimezone(BJT).date() >= day - timedelta(days=3))
            if moved_ids:
                historical_days.add(sale_day)
                historical_fixture_ids[sale_day] = moved_ids
                candidate_ids_by_day[sale_day] = moved_ids
                candidate_ids.update(moved_ids)
    finally:
        if archive_conn is not None:
            archive_conn.close()
    fixture_statuses = {}
    for start in range(0, len(candidate_ids), 400):
        chunk = set(sorted(candidate_ids)[start:start + 400])
        fixture_statuses.update(latest_fixture_statuses(db_path, chunk))
    # 日常状态和常规快照只保留三日；跨日改期涉及的原销售日仍单独延展读取。
    date_keys = [day - timedelta(days=offset) for offset in range(_days_window)] + sorted(historical_days, reverse=True)
    for date_key in date_keys:
        wave_times_by_day[date_key] = live_wave_times(db_path, date_key)
        latest_kickoffs_by_day[date_key] = latest_kickoff_times(
            db_path, snapshots, date_key, candidate_ids_by_day.get(date_key, set()),
            official_live_only=official_only_policy and date_key >= S2_OFFICIAL_ONLY_SINCE,
        )
        early_path = snapshots / f"early_{date_key}.csv"
        if not early_path.is_file():
            early_path = picks_dir / f"v2_picks_{date_key}.csv"
        early_kickoffs = {}
        for early_row in _cached_rows(early_path):
            if date_key in historical_fixture_ids and _match_key(
                early_row.get("fixture_id") or early_row.get("match_id")
            ) not in historical_fixture_ids[date_key]:
                continue
            if (official_only_policy and date_key >= S2_OFFICIAL_ONLY_SINCE
                    and early_row.get("decision_type") != "official_pick"):
                continue
            key = _match_key(early_row.get("fixture_id") or early_row.get("match_id"))
            kickoff = _kickoff_value(early_row.get("kickoff_utc") or early_row.get("kickoff_bjt"))
            if key and kickoff:
                early_kickoffs.setdefault(key, kickoff)
        early_kickoffs_by_day[date_key] = early_kickoffs
        for track in ("early", "live"):
            score_path = snapshots / f"{track}_{date_key}_scores.csv"
            score_index, match_ids = _score_index(score_path, rows=_cached_rows(score_path))
            score_indexes[track, date_key] = score_index
            scored_match_ids[track, date_key] = match_ids
            snapshot_csv = snapshots / f"{track}_{date_key}.csv"
            snapshot_json = snapshots / f"{track}_{date_key}.json"
            snapshot_exists[track, date_key] = snapshot_csv.is_file() or snapshot_json.is_file()
        sources = []
        for track in ("early", "live"):
            path = snapshots / f"{track}_{date_key}.csv"
            if not path.is_file() and path.with_suffix(".json").is_file():
                path = path.with_suffix(".json")
            if track == "early" and not path.is_file():
                path = picks_dir / f"v2_picks_{date_key}.csv"
            source_files[track, date_key] = path
            sources.append(("big5", track, path))
        for section in ("jingcai", "chuantou"):
            prefix = picks_dir / f"{section}_picks_{date_key}"
            json_path = prefix.with_suffix(".json")
            sources.append((section, "manual", json_path if json_path.is_file() else prefix.with_suffix(".csv")))
        for section, default_slot, path in sources:
            for row in _cached_rows(path):
                if section == "big5" and date_key in historical_fixture_ids:
                    fixture_key = _match_key(row.get("fixture_id") or row.get("match_id"))
                    stake = number(row.get("stake_units"))
                    if (fixture_key not in historical_fixture_ids[date_key]
                            or row.get("decision_type") != "official_pick" or stake is None or stake <= 0):
                        continue
                row_slot = row.get("slot", default_slot) if section != "big5" else default_slot
                if row_slot not in ("early", "live", "manual"):
                    row_slot = default_slot
                projected = project_pick(row, date_key, row_slot, section)
                if projected is None:
                    continue
                pick, can_confirm, pick_score = projected
                # S2 / 路线 B 自 2026-12-06 起只让正式正 stake 选单参与轨迹，参考行不能确认、反转或替换正式单。
                if (section == "big5" and official_only_policy
                        and date_key >= S2_OFFICIAL_ONLY_SINCE
                        and not pick.get("_official_pick")):
                    continue
                if section == "big5" and row_slot == "live":
                    # 只有生产状态明确标注的行可绕过波次门槛；预测快照按真实波次时间过滤。
                    valid_raw = {"confirmed", "line_shifted", "changed", "cancelled", "reversed", "attenuated", "added", "early_only"}
                    raw_status = str(row.get("raw_status") or "").strip()
                    kickoff = latest_kickoffs_by_day[date_key].get(_match_key(pick["_match_id"]))
                    kickoff = kickoff or datetime.fromisoformat(pick["kickoff_bjt"])
                    if raw_status not in valid_raw and not due_for_live(
                        date_key, kickoff, now, pick["_match_id"], wave_times_by_day[date_key], day,
                    ):
                        continue
                pick_id = pick["pick_id"]
                if _is_suppressed_pick(row.get("sales_date") or date_key.isoformat(), pick.get("_match_id")):
                    continue
                if section == "big5" and row_slot in ("early", "live"):
                    entry = big5_tracks.setdefault((pick_id, row.get("sales_date") or date_key.isoformat()), {})
                    entry[row_slot] = {**pick, "_can_confirm": can_confirm, "_score": pick_score,
                                       "_raw_status": str(row.get("raw_status") or row.get("track_status") or row.get("signal_status") or "").strip()}
                    if row_slot == "early":
                        early_pick_ids.setdefault(date_key, set()).add(pick_id)
                else:
                    picks[pick_id, row_slot] = pick

    live_directions = set()
    for entry in big5_tracks.values():
        live = entry.get("live")
        if live and live.get("signal_track") != "corner_solo" and live.get("_match_id") and live.get("_market_key"):
            live_directions.add((live["sales_date"], _match_key(live["_match_id"]), live["_market_key"], live["side"]))
    # S2 与路线 B 早临分层均需识别“早盘正式单 + 临场同大类换盘”，确保同大类换盘归入早临共识。
    s2_swapped = set()
    s2_swap_source = {}
    s2_replaced = set()
    if official_only_policy:
        early_by_match = {}
        for entry in big5_tracks.values():
            early = entry.get("early")
            if (early and early.get("_official_pick") and early.get("_match_id") and early.get("_market_key")
                    and not _is_voided_pick(early["sales_date"], early["_match_id"], early["_market_key"],
                                            early["side"], early["line"])):
                key = (early["sales_date"], _match_key(early["_match_id"]))
                early_by_match.setdefault(key, []).append(early)
        for entry_key, entry in big5_tracks.items():
            live = entry.get("live")
            # 只有临场正式单（非 0.5u 参考单）才允许触发 S2 同大类换盘，且必须排除同盘反向。
            if (not live or live.get("signal_track") == "corner_solo" or not live.get("_official_pick")
                    or not live.get("_match_id") or not live.get("_market_key")):
                continue
            candidates = early_by_match.get((live["sales_date"], _match_key(live["_match_id"])), [])
            source = next((early for early in candidates
                           if early["_market_key"] != live["_market_key"]
                           and _market_dim(early["_market_key"], early["market"])
                           == _market_dim(live["_market_key"], live["market"])), None)
            if source:
                s2_swapped.add(entry_key)
                s2_swap_source[entry_key] = source
                s2_replaced.add((source["sales_date"], _match_key(source["_match_id"]), source["_market_key"], source["side"]))
    reversed_early = set()
    reverse_side = {"大": "小", "小": "大", "主": "客", "客": "主"}
    for entry in big5_tracks.values():
        early = entry.get("early")
        if early and early.get("_match_id") and early.get("_market_key"):
            opposite = reverse_side.get(early["side"])
            reverse_key = (early["sales_date"], _match_key(early["_match_id"]), early["_market_key"], opposite)
            if opposite and reverse_key in live_directions:
                reversed_early.add((early["sales_date"], _match_key(early["_match_id"]), early["_market_key"], early["side"]))

    _CORNER_SOLO_MARKETS = frozenset({"corner_line", "away_corner_ft", "away_corner_h1"})
    # 预先索引每场已有的独立角球最高分，保证 S2 拦截主推三类角球后的兜底承接仍严格遵守每场 1 条不重复。
    solo_best_by_match: dict[tuple[str, str], tuple[float, tuple]] = {}
    for _ek, _en in big5_tracks.items():
        _lv = _en.get("live")
        if _lv and _lv.get("signal_track") == "corner_solo" and _lv.get("_match_id"):
            _mk = (_lv["sales_date"], _match_key(_lv["_match_id"]))
            _sc = float(_lv.get("_score") if _lv.get("_score") is not None else -1e9)
            if _mk not in solo_best_by_match or _sc > solo_best_by_match[_mk][0]:
                solo_best_by_match[_mk] = (_sc, _ek)

    for entry_key, entry in big5_tracks.items():
        pick_id, _ = entry_key
        early_pick = entry.get("early")
        live_pick = entry.get("live")
        base = dict(live_pick or early_pick)
        raw_status = base.pop("_raw_status", "")
        if raw_status == "changed":
            raw_status = "line_shifted"  # 同场换盘统一使用看板的状态名。
        sale_day = date.fromisoformat(base["sales_date"])
        match_id, market_key = base.get("_match_id", ""), base.get("_market_key", "")
        match_key = _match_key(match_id)
        latest_kickoff = latest_kickoffs_by_day.get(sale_day, {}).get(match_key)
        early_kickoff = early_kickoffs_by_day.get(sale_day, {}).get(match_key)
        fixture_status = fixture_statuses.get(match_key, "")
        base["kickoff_changed"] = False
        base["early_kickoff_bjt"] = None
        if latest_kickoff:
            base["kickoff_bjt"] = latest_kickoff.isoformat(timespec="seconds")
            if early_kickoff and abs(latest_kickoff - early_kickoff) >= timedelta(minutes=1):
                base["kickoff_changed"] = True
                base["early_kickoff_bjt"] = early_kickoff.isoformat(timespec="seconds")
        special_case = base["kickoff_changed"] or fixture_status in SPECIAL_FIXTURE_STATUSES
        if special_case:
            # 特殊赛况一律沿用早盘信号；临场分只用于普通比赛的原有复核逻辑。
            if early_pick is None:
                continue
            base = dict(early_pick)
            base["kickoff_changed"] = bool(latest_kickoff and early_kickoff and
                                           abs(latest_kickoff - early_kickoff) >= timedelta(minutes=1))
            base["early_kickoff_bjt"] = (early_kickoff.isoformat(timespec="seconds")
                                         if base["kickoff_changed"] else None)
            if latest_kickoff:
                base["kickoff_bjt"] = latest_kickoff.isoformat(timespec="seconds")
            base["_special_case"] = True
            base["_special_status"] = fixture_status
            base["_special_kickoff"] = (latest_kickoff or early_kickoff).isoformat(timespec="seconds") if (latest_kickoff or early_kickoff) else None
            live_pick = None
            raw_status = ""
        can_confirm = bool((early_pick and early_pick.get("_can_confirm")) and (live_pick and live_pick.get("_can_confirm")))
        early_score_row = _score_match(score_indexes.get(("early", sale_day), {}), match_id, market_key,
                                       base["side"], early_pick.get("line") if early_pick else None)
        live_score_row = _score_match(score_indexes.get(("live", sale_day), {}), match_id, market_key,
                                      base["side"], live_pick.get("line") if live_pick else None)
        if early_pick and early_score_row:
            early_pick = {
                **early_pick,
                "line": early_pick["line"] if early_pick["line"] is not None else early_score_row["line"],
                "hk_odds": early_pick["hk_odds"] if early_pick["hk_odds"] is not None else early_score_row["hk_odds"],
                "_score": early_pick.get("_score") if early_pick.get("_score") is not None else early_score_row["score"],
            }
        if live_pick and live_score_row:
            live_pick = {
                **live_pick,
                "line": live_pick["line"] if live_pick["line"] is not None else live_score_row["line"],
                "hk_odds": live_pick["hk_odds"] if live_pick["hk_odds"] is not None else live_score_row["hk_odds"],
                "_score": live_pick.get("_score") if live_pick.get("_score") is not None else live_score_row["score"],
            }
        # 临场反向新单已被早盘侧标记 reversed，避免重复展示一条反向 added。
        if not special_case and not early_pick and live_pick:
            opposite = reverse_side.get(live_pick["side"])
            if opposite and (sale_day.isoformat(), _match_key(match_id), market_key, opposite) in reversed_early:
                continue
        due_for_live_now = False
        has_live_evidence = False
        if early_pick and not live_pick and not special_case:
            live_path = source_files.get(("live", sale_day))
            has_live_scores = (snapshots / f"live_{sale_day}_scores.csv").is_file()
            scored_ids = scored_match_ids.get(("live", sale_day), set())
            kickoff = latest_kickoff or datetime.fromisoformat(early_pick["kickoff_bjt"])
            due_for_live_now = due_for_live(
                sale_day, kickoff, now, match_id, wave_times_by_day.get(sale_day), day,
            )
            has_live_evidence = bool(
                live_score_row or (match_key and match_key in scored_ids)
                or (live_path and live_path.is_file() and not has_live_scores)
            )
        is_reversed = bool(
            early_pick and (sale_day.isoformat(), _match_key(match_id), market_key, early_pick["side"]) in reversed_early
        )
        replaced_early = bool(not special_case and early_pick and not live_pick and
                              (early_pick["sales_date"], _match_key(early_pick["_match_id"]),
                               early_pick["_market_key"], early_pick["side"]) in s2_replaced)
        voided_candidate = bool(live_pick and _is_voided_pick(
            base["sales_date"], match_id, market_key, base["side"], base["line"],
        ))
        keep_pick, track_status = resolve_track_status(
            early_pick=early_pick,
            live_pick=live_pick,
            raw_status=raw_status,
            special_case=special_case,
            due_for_live_now=due_for_live_now,
            has_live_evidence=has_live_evidence,
            live_confirm_policy=live_confirm_policy,
            is_reversed=is_reversed,
            is_s2_swapped=(entry_key in s2_swapped),
            is_s2_replaced=replaced_early,
            voided_candidate=voided_candidate,
            signal_track=base.get("signal_track", "main"),
        )
        if not keep_pick:
            # 路由单调性修复：仅在旧 S2 拦截模式下，临场三类角球因分高(>=1.80)缺早盘被拦下时按 corner_solo 承接。
            _live_sc = live_pick.get("_score") if live_pick else None
            _can_solo_fallback = (
                live_confirm_policy == "same_category_swap"
                and sale_day >= S2_OFFICIAL_ONLY_SINCE
                and live_pick is not None
                and early_pick is None
                and not special_case
                and not voided_candidate
                and base.get("signal_track", "main") == "main"
                and market_key in _CORNER_SOLO_MARKETS
                and base.get("_official_pick")
                and (_live_sc is None or float(_live_sc) >= 1.50)
            )
            if _can_solo_fallback:
                _mkey = (base["sales_date"], match_key)
                _cand_sc = float(_live_sc) if _live_sc is not None else 1.80
                _prev = solo_best_by_match.get(_mkey)
                if _prev is None or _cand_sc > _prev[0]:
                    if _prev is not None:
                        # 替换同场更低分的既有 solo，避免同场重复两条独立角球。
                        picks.pop((_prev[1][0], "merged"), None)
                    solo_best_by_match[_mkey] = (_cand_sc, entry_key)
                    base["signal_track"] = "corner_solo"
                    base["signal_tier"] = "首发角球"
                    keep_pick, track_status = True, "added"
                else:
                    continue
            else:
                continue
        # 未到 T-20 的早盘单不提前暴露早场波次顺带算出的临场中间分。
        use_live_lookup = track_status != "early_only"
        early_odds = early_pick["hk_odds"] if early_pick else (early_score_row.get("hk_odds") if early_score_row else None)
        live_odds = live_pick["hk_odds"] if live_pick else (live_score_row.get("hk_odds") if (use_live_lookup and live_score_row) else None)
        early_score = early_pick.get("_score") if early_pick else (early_score_row.get("score") if early_score_row else None)
        live_score = live_pick.get("_score") if live_pick else (live_score_row.get("score") if (use_live_lookup and live_score_row) else None)
        early_line = early_pick["line"] if early_pick else (early_score_row.get("line") if early_score_row else None)
        live_line = live_pick["line"] if live_pick else (live_score_row.get("line") if (use_live_lookup and live_score_row) else None)
        if early_score is not None:
            early_score = round(early_score, 3)
        if live_score is not None:
            live_score = round(live_score, 3)
        line_delta = round(live_line - early_line, 3) if early_line is not None and live_line is not None else None
        odds_delta = round(live_odds - early_odds, 3) if early_odds is not None and live_odds is not None else None
        score_delta = round(live_score - early_score, 3) if early_score is not None and live_score is not None else None
        if live_pick:
            base["line"], base["hk_odds"] = live_line, live_odds
        base["double_confirmed"] = track_status in ("confirmed", "line_shifted") and can_confirm
        if track_status == "swapped":
            base["double_confirmed"] = True
        base["track_status"] = track_status
        if track_status in ("early_only", "attenuated"):
            # 做法 A：早盘尚未经临场定级前，绝不在发布 JSON 暴露百分制或重点徽章。
            base["board_score"] = None
            base["is_vip"] = False
        elif (
            live_confirm_policy == "route_b_layered"
            and track_status == "added"
            and base.get("signal_track", "main") != "corner_solo"
            and not base.get("_ext_vip_boost")
            and sale_day >= S2_OFFICIAL_ONLY_SINCE
        ):
            # 路线 B 早临分层：普通临场首发新晋主推锁 1.0u 常规且百分制封顶 89 分；
            # L5b 跨庄角球开盘强挺升级（_ext_vip_boost=True）豁免上限，保留 90+ 重点与 1.5u。
            base["is_vip"] = False
            if base.get("stake_units") is not None and float(base["stake_units"]) > 1.0:
                base["stake_units"] = 1.0
            if base.get("board_score") is not None and float(base["board_score"]) >= 90.0:
                base["board_score"] = 89.0
        vip_policy, vip_early_min = _vip_policy_and_min()
        if live_pick:
            if vip_policy == "early_live_consensus":
                # V3.4 纯早临双确认 VIP 硬守卫：仅主轨同场同盘同向双确认（confirmed / line_shifted）
                # 且早盘达到确认门槛时放行 1.5u 重点；换盘、临场新晋、独立角球与旧跨庄角球加权一律锁回 1.0u。
                consensus_vip_ok = (
                    track_status in ("confirmed", "line_shifted")
                    and base.get("signal_track", "main") == "main"
                    and bool(base.get("is_vip"))
                    and early_score is not None
                    and float(early_score) >= vip_early_min
                )
                if not consensus_vip_ok:
                    base["is_vip"] = False
                    base["_ext_vip_boost"] = False
                    if base.get("stake_units") is not None and float(base["stake_units"]) > 1.0:
                        base["stake_units"] = 1.0
                    if base.get("board_score") is not None:
                        base["board_score"] = min(89.0, float(base["board_score"]))
            elif not LIVE_VIP_STAKING_ENABLED:
                base["is_vip"] = False
                base["_ext_vip_boost"] = False
                if base.get("stake_units") is not None and float(base["stake_units"]) > 1.0:
                    base["stake_units"] = 1.0
                if base.get("board_score") is not None:
                    base["board_score"] = min(89.0, float(base["board_score"]))
        base["line_changed"] = bool(line_delta is not None and abs(line_delta) > 1e-9)
        base["line_delta"] = line_delta
        base["odds_delta"] = odds_delta
        base["score_delta"] = score_delta
        base["early_line"] = early_line
        base["early_odds"] = early_odds
        base["early_score"] = early_score
        base["live_line"] = live_line
        base["live_odds"] = live_odds
        base["live_score"] = live_score
        is_hcap = base.get("side") in ("主", "客") or "让" in str(base.get("market") or "")
        base["track_reason"] = ("临场同类换盘" if replaced_early else
                                f"同类换盘 · 原早盘{s2_swap_source[entry_key]['market']}{s2_swap_source[entry_key]['side']}"
                                if track_status == "swapped" else
                                "特殊赛况待结"
                                if special_case else
                                _track_reason(track_status, early_odds, live_odds, early_score, live_score,
                                              early_line, live_line, is_hcap=is_hcap))
        base.pop("_can_confirm", None)
        base.pop("_score", None)
        base.pop("_raw_status", None)
        # 2026-12-06 起，看板只展示正式正 stake 单，与正式回测口径一致；历史销售日沿用旧展示。
        stake_units = number(base.get("stake_units"))
        if (official_only_policy and sale_day >= S2_OFFICIAL_ONLY_SINCE
                and not (base.get("_official_pick") and stake_units is not None and stake_units > 0)):
            continue
        base.pop("_official_pick", None)
        base.pop("_ext_vip_boost", None)
        # 唯一历史误发保留作废展示，其他临场新晋继续按 S2 过滤。
        if _is_voided_pick(base["sales_date"], match_id, market_key, base["side"], base["line"]):
            base["voided"] = True
            base["void_reason"] = "网站 Bug：单轮误入作废"
            base["stake_units"] = None
            base["double_confirmed"] = False
            if sale_day in early_pick_ids:
                early_pick_ids[sale_day].discard(pick_id)
        elif live_confirm_policy == "exclude_added" and track_status == "added":
            continue
        picks[pick_id, "merged"] = base

    settlements = _load_settlements(picks_dir, day - timedelta(days=3), day)
    missing_picks = [pick for pick in picks.values()
                     if pick.get("section") == "big5" and not pick.get("voided") and not settlements.get((
                         pick.get("sales_date", ""), pick.get("_match_id", ""),
                         pick.get("_market_key") or pick.get("market", ""), _side_norm(pick.get("side")),
                         round(pick["line"], 3) if pick.get("line") is not None else None,
                     ))]
    fixture_lookup_ids = set()
    for pick in missing_picks:
        if pick.get("_fixture_id"):
            fixture_lookup_ids.add(str(pick["_fixture_id"]))
        if pick.get("_match_id"):
            fixture_lookup_ids.add(str(pick["_match_id"]))
    fixture_results = _load_fixture_settlements(db_path, fixture_lookup_ids)
    excluded_special_settlements = set()
    for pick in picks.values():
        pick.setdefault("kickoff_changed", False)
        pick.setdefault("early_kickoff_bjt", None)
        sale = pick.get("sales_date", "")
        side = _side_norm(pick.get("side"))
        settlement = None
        # 作废行只作展示，跳过台账和赛果两条结算路径。
        if not pick.get("voided"):
            settlement_line = round(pick["line"], 3) if pick.get("line") is not None else None
            settlement = settlements.get((sale, pick.get("_match_id", ""),
                                          pick.get("_market_key") or pick.get("market", ""), side,
                                          settlement_line))
            if settlement is None:
                settlement = settlements.get((sale, pick.get("matchup", ""), pick.get("market", ""), side,
                                              settlement_line))
            if settlement is None and pick.get("section") == "big5":
                fid = normalize_fixture_id(pick.get("_fixture_id"))
                mid = normalize_fixture_id(pick.get("_match_id"))
                fixture = fixture_results.get(fid) or fixture_results.get(mid)
                if fixture:
                    settlement = _settle_fixture_pick(pick, fixture)
        pick["outcome"] = settlement.get("outcome") if settlement else None
        pick["actual_text"] = settlement.get("actual_text") if settlement else None
        special_case = bool(pick.pop("_special_case", False))
        fixture_status = str(pick.pop("_special_status", "")).casefold()
        special_kickoff = _kickoff_value(pick.pop("_special_kickoff", None))
        pick["special_case"] = special_case
        if special_case and not pick.get("voided"):
            match_key = _match_key(pick.get("_match_id"))
            sp_status, sp_reason, exclude_settle = resolve_special_settlement(
                outcome=pick["outcome"],
                fixture_status=fixture_status,
                special_kickoff=special_kickoff,
                now_bjt=now.astimezone(BJT),
            )
            pick["track_status"] = sp_status
            pick["track_reason"] = sp_reason
            if exclude_settle:
                excluded_special_settlements.add((
                    str(pick.get("sales_date") or ""), match_key,
                    str(pick.get("_market_key") or "").casefold(), _side_norm(pick.get("side")),
                ))
            pick["double_confirmed"] = False
            pick["line"] = pick.get("early_line")
            pick["hk_odds"] = pick.get("early_odds")
            pick["line_changed"] = False
            pick["line_delta"] = None
            pick["odds_delta"] = None
            pick["score_delta"] = None
            pick["live_line"] = None
            pick["live_odds"] = None
            pick["live_score"] = None
        pick.pop("_match_id", None)
        pick.pop("_fixture_id", None)
        pick.pop("_market_key", None)
        pick.pop("_home_team", None)
        pick.pop("_away_team", None)
        pick.pop("_ext_vip_boost", None)

    early_counts = {sale_day: len(pick_ids) for sale_day, pick_ids in early_pick_ids.items()}
    now_bjt = now.astimezone(BJT)
    daily_status: dict[str, dict] = {}
    next_candidates = []
    for offset in range(3):
        sale_day = day - timedelta(days=offset)
        date_key = sale_day.isoformat()
        status_path = snapshots / f"run_status_{date_key}.json"
        try:
            run_status = json.loads(status_path.read_text(encoding="utf-8-sig")) if status_path.is_file() else {}
        except (OSError, json.JSONDecodeError):
            run_status = {}
        early_run = run_status.get("early", {}) if isinstance(run_status, dict) else {}
        live_run = run_status.get("live", {}) if isinstance(run_status, dict) else {}
        run_state = early_run.get("status") if isinstance(early_run, dict) else None
        early_at_bjt = early_run.get("at_bjt") if isinstance(early_run, dict) else None
        live_at_bjt = live_run.get("at_bjt") if isinstance(live_run, dict) else None
        live_waves_done = int(live_run.get("waves_done") or 0) if isinstance(live_run, dict) else 0
        last_error = (early_run.get("error") if run_state == "failed" else None) or (
            live_run.get("error") if isinstance(live_run, dict) and live_run.get("status") == "failed" else None
        )
        overview = schedule_overview(db_path, sale_day, now=now_bjt) if (db_path is not None and db_path.is_file()) else None
        fixture_count = overview["fixture_count"] if overview is not None else None
        live_waves = overview["live_waves"] if overview is not None else []
        early_count = early_counts.get(sale_day, 0)
        has_early = snapshot_exists.get(("early", sale_day), False) or source_files.get(("early", sale_day), Path()).is_file()
        has_live = snapshot_exists.get(("live", sale_day), False)
        # 合并未开赛排程与已落盘早/临场快照的开球时刻，防止比赛开球离开 upcoming_fixtures 后波次缩水成 1/1。
        upcoming_kos = [dt for item in live_waves if (dt := _kickoff_value(item.get("kickoff_bjt"))) is not None]
        wave_counts: dict[datetime, int] = {}
        for item in live_waves:
            w_ko = _kickoff_value(item.get("kickoff_bjt"))
            if w_ko is not None:
                wave_counts[w_ko] = wave_counts.get(w_ko, 0) + int(item.get("fixture_count") or 0)
        early_kos: list[datetime] = []
        expected_ko_ids: dict[datetime, set[str]] = {}
        for path in (snapshots / f"early_{date_key}_scores.csv", snapshots / f"early_{date_key}.csv"):
            if path.is_file():
                for row in _cached_rows(path):
                    dt = _kickoff_value(row.get("kickoff_utc") or row.get("kickoff_bjt"))
                    if dt is not None:
                        early_kos.append(dt)
                        mid = _match_key(row.get("match_id") or row.get("fixture_id"))
                        if mid:
                            expected_ko_ids.setdefault(dt, set()).add(mid)
        live_kos: list[datetime] = []
        verified_ids: set[str] = set()
        verified_ko_ids: dict[datetime, set[str]] = {}
        for path in (snapshots / f"live_{date_key}_scores.csv", snapshots / f"live_{date_key}.csv"):
            if path.is_file():
                for row in _cached_rows(path):
                    mid = _match_key(row.get("match_id") or row.get("fixture_id"))
                    if mid:
                        verified_ids.add(mid)
                    dt = _kickoff_value(row.get("kickoff_utc") or row.get("kickoff_bjt"))
                    if dt is not None:
                        live_kos.append(dt)
                        if mid:
                            verified_ko_ids.setdefault(dt, set()).add(mid)
        all_kos = sorted(set(upcoming_kos + early_kos + live_kos))

        def _wave_verified(ko: datetime) -> bool:
            """判定某开球波次是否已被临场快照完整复核，避免 T-20 提前完成时在 T-15 前假挂复核中。"""
            v_ids = verified_ko_ids.get(ko)
            if not v_ids:
                return False
            exp_ids = expected_ko_ids.get(ko)
            if exp_ids and not exp_ids.issubset(v_ids):
                return False
            wave_cnt = wave_counts.get(ko, 0)
            if wave_cnt and len(v_ids) < wave_cnt:
                return False
            return True
        fixture_ids = {
            _match_key(row.get("match_id") or row.get("fixture_id"))
            for path in (snapshots / f"early_{date_key}_scores.csv", snapshots / f"live_{date_key}_scores.csv")
            if path.is_file()
            for row in _cached_rows(path)
            if row.get("match_id") or row.get("fixture_id")
        }
        finished_statuses = {"finished", "complete", "completed", "ft", "full time", "ended"}
        fixture_states = latest_fixture_statuses(db_path, fixture_ids) if fixture_ids else {}
        all_finished = bool(fixture_ids) and all(
            fixture_states.get(match_id, "") in finished_statuses for match_id in fixture_ids
        )
        live_waves_done, live_waves_total = summarize_wave_progress(
            upcoming_kickoffs=upcoming_kos,
            early_kickoffs=early_kos,
            live_kickoffs=live_kos,
            recorded_waves_done=live_waves_done,
            has_live_snapshot=has_live,
        )
        if run_state == "failed":
            early_state = "failed"
        elif has_early or run_state == "success":
            early_state = "done_picks" if early_count else "done_empty"
        elif fixture_count == 0:
            early_state = "no_fixtures"
        elif sale_day == day and now_bjt < datetime.combine(day, time(19), BJT):
            early_state = "not_due"
        else:
            early_state = "unknown"
        hhmm = str(early_at_bjt)[11:16] if isinstance(early_at_bjt, str) and len(early_at_bjt) >= 16 else ""
        if early_state == "failed":
            summary_text = f"早盘运行异常{f'（{hhmm}）' if hhmm else ''}，等待自动重试"
        elif early_state == "done_picks":
            summary_text = f"早盘已推（{f'{hhmm} · ' if hhmm else ''}{early_count} 单）"
        elif early_state == "done_empty":
            scope = f"（覆盖 {fixture_count} 场）" if fixture_count else ""
            summary_text = f"{f'{hhmm} ' if hhmm else ''}已完成早盘计算{scope}，无达标选单"
        elif early_state == "no_fixtures":
            summary_text = "该销售日无五大联赛赛程"
        elif early_state == "not_due":
            scope = f"（{fixture_count} 场待测）" if fixture_count else ""
            summary_text = f"尚未到达 19:00 早盘触发点{scope}"
        else:
            summary_text = "当日尚未生成选单记录"
        review_pending = [
            ko for ko in all_kos
            if ko - timedelta(minutes=15) > now_bjt and not _wave_verified(ko)
        ]
        if not all_kos and not has_live:
            live_review_text = "赛前 15 分钟自动复核" if sale_day == day and fixture_count else "当日临场暂无记录"
            live_review_state = "pending" if sale_day == day and fixture_count else "empty"
        elif all_kos and not review_pending and (has_live or all_finished):
            live_review_text = f"今日复核已完成{f' · {str(live_at_bjt)[11:16]}' if live_at_bjt else ''}"
            live_review_state = "done"
        elif has_live or (all_kos and not review_pending):
            count = len(verified_ids)
            live_review_text = f"临场复核中 · 已复核 {count} 场"
            live_review_state = "in_progress"
        else:
            live_review_text = "赛前 15 分钟自动复核" if sale_day == day else "当日临场暂无记录"
            live_review_state = "pending" if sale_day == day else "empty"
        daily_status[date_key] = {
            "sales_date": date_key,
            "fixture_count": fixture_count,
            "early_state": early_state,
            "early_at_bjt": early_at_bjt,
            "early_pick_count": early_count,
            "live_waves_total": live_waves_total,
            "live_waves_done": live_waves_done,
            "live_at_bjt": live_at_bjt,
            "live_review_text": live_review_text,
            "live_review_state": live_review_state,
            "live_verified_match_count": len(verified_ids),
            "last_error": last_error,  # 旧看板的日级展示字段，不用它归责某条线
            "early_error": "failed" if run_state == "failed" else None,
            "live_error": "failed" if isinstance(live_run, dict)
                          and live_run.get("status") == "failed" else None,
            "has_early_snapshot": has_early,
            "has_live_snapshot": has_live,
            "corner_pending_count": sum(
                int(wave.get("fixture_count") or 0) for wave in live_waves
                if (w_ko := _kickoff_value(wave.get("kickoff_bjt"))) is not None
                and w_ko - timedelta(minutes=15) > now_bjt
                and not _wave_verified(w_ko)
            ),
            "last_wave_receipt": live_run.get("last_wave") if isinstance(live_run, dict) else None,
            "summary_text": summary_text,
        }
        early_at = datetime.combine(sale_day, time(19), BJT)
        if early_at > now_bjt:
            day_tag = "今日" if early_at.date() == now_bjt.date() else (
                "明日" if early_at.date() == now_bjt.date() + timedelta(days=1) else early_at.strftime("%m-%d")
            )
            count_hint = f"（{fixture_count} 场）" if fixture_count else ""
            next_candidates.append((early_at, "early", f"{day_tag} 19:00 早盘{count_hint}", fixture_count))
        for wave in live_waves:
            kickoff = _kickoff_value(wave.get("kickoff_bjt"))
            if kickoff is not None and _wave_verified(kickoff):
                continue
            wave_at = kickoff - timedelta(minutes=15) if kickoff else datetime.fromisoformat(wave["at_bjt"])
            if wave_at > now_bjt:
                leagues = wave.get("leagues") or []
                lead = f"{leagues[0]}等 " if len(leagues) > 1 else (f"{leagues[0]} " if leagues else "")
                label = (f"下波临场复核 {wave_at:%H:%M}"
                         if sale_day == day else f"{wave_at:%H:%M} 临场（{lead}{wave['fixture_count']} 场）")
                next_candidates.append((wave_at, "live", label, wave["fixture_count"]))
    next_refresh = None
    if next_candidates:
        at, refresh_slot, label, fixture_count = min(next_candidates, key=lambda item: item[0])
        next_refresh = {"slot": refresh_slot, "at_bjt": at.isoformat(timespec="minutes"),
                        "label": label, "fixture_count": fixture_count}
    elif db_path is not None and db_path.is_file():
        tomorrow = day + timedelta(days=1)
        tmr = schedule_overview(db_path, tomorrow, now=now_bjt)
        at = datetime.combine(tomorrow, time(19), BJT)
        day_tag = "今日" if at.date() == now_bjt.date() else (
            "明日" if at.date() == now_bjt.date() + timedelta(days=1) else at.strftime("%m-%d")
        )
        count_hint = f"（{tmr['fixture_count']} 场）" if tmr["fixture_count"] else ""
        next_refresh = {"slot": "early", "at_bjt": at.isoformat(timespec="minutes"),
                        "label": f"{day_tag} 19:00 早盘{count_hint}", "fixture_count": tmr["fixture_count"]}
    today_status = daily_status.get(day.isoformat(), {})
    if today_status.get("live_review_state") == "done":
        next_refresh = {**(next_refresh or {}), "label": "今日复核已完成"}
    ordered = sorted(picks.values(), key=lambda pick: (pick["kickoff_bjt"], pick["pick_id"], pick["slot"]))
    if not _include_addons:
        return {"picks": ordered}
    # 历史战绩暂未下发至旧 recent_settled 字段；新增 addons_recap.football_settled 聚合近 30 日已完赛有效单。
    addons_payload = _load_addons_feed(snapshots, day)
    addons_payload["addons_recap"]["football_settled"] = _load_football_history(
        snapshots=snapshots,
        picks_dir=picks_dir,
        day=day,
        db_path=db_path,
        now=now,
        current_picks=ordered,
        days_window=_days_window,
    )
    if _release_identity is not None:
        # 配置身份是发布时声明值，并非对历史推理实际加载权重的证明。
        active_bytes = ACTIVE_PATH.read_bytes() if ACTIVE_PATH.is_file() else None
        active = json.loads(active_bytes.decode("utf-8-sig")) if active_bytes else {}
        for lane in ALL_LANES:
            track = {"big5_early": "early", "big5_live": "live"}.get(lane)
            model = ((active.get("packages") or {}).get("prod" if track == "early" else "prod_live")
                     if track else (active.get("addons") or {}).get(lane)) or {}
            identity = {"declared_package_sha256": model.get("package_sha256") or "UNKNOWN",
                        "deployment_config_sha256": hashlib.sha256(active_bytes).hexdigest()
                        if active_bytes else "UNKNOWN"}
            if track:
                # 对本轮构表实际消费的原始行签名，保留 snapshot_id、策略、盘口和行序。
                for name, src in (("snapshot", source_files[track, day]),
                                  ("scores", snapshots / f"{track}_{day}_scores.csv")):
                    rows = rows_cache.get(src)
                    identity[name + "_rows_sha256"] = _digest(rows) if rows is not None and src.is_file() else "UNKNOWN"
            _release_identity[lane] = identity
    return {"schema_version": 1, "updated_at_bjt": now.astimezone(BJT).isoformat(timespec="seconds"),
            "slot": slot, "picks": ordered, "recent_summary": None,
            "current_sales_date": day.isoformat(), "next_refresh": next_refresh, "daily_status": daily_status,
            "corner_pending_count": int(today_status.get("corner_pending_count") or 0),
            "last_wave_receipt": today_status.get("last_wave_receipt"),
            "schedule_hint": "19:00 早盘 · 赛前 15min 临场",
            "recent_equity_curve": [], "recent_settled": [],
            **addons_payload}


def _load_football_history(
    *,
    snapshots: Path,
    picks_dir: Path,
    day: date,
    db_path: Path | None,
    now: datetime,
    current_picks: list[dict],
    days_window: int = 3,
    history_days: int | None = None,
) -> list[dict]:
    """聚合全量累计（默认不限天数；可选 history_days 截断）已完赛有效单，供历史回顾走势与统计使用。"""
    valid_outcomes = BOARD_OUTCOMES.values()
    excluded_statuses = {"cancelled", "reversed", "attenuated"}
    by_id: dict[str, dict] = {}

    def _ingest(items: list[dict]) -> None:
        for p in items:
            if p.get("voided") is True:
                continue
            if p.get("track_status") in excluded_statuses:
                continue
            outcome = str(p.get("outcome") or "").strip().lower()
            if outcome not in valid_outcomes:
                continue
            pid = str(p.get("pick_id") or "")
            sdt = str(p.get("sales_date") or "")
            if pid and sdt:
                # 只下发历史列表展示所需的公开字段，不携带内部评分和原始模型输入。
                by_id[pid] = {"pick_id": pid, "sales_date": sdt, "outcome": outcome,
                              **{key: p.get(key) for key in (
                                  "model_version", "matchup", "market", "side", "line", "actual_text")}}

    _ingest(current_picks)
    cutoff_start = (day - timedelta(days=history_days - 1)) if history_days is not None else None
    cutoff_end = day - timedelta(days=days_window)
    older_days: set[date] = set()
    if snapshots.is_dir():
        for prefix in ("early_", "live_"):
            for path in snapshots.glob(f"{prefix}*.csv"):
                stem = path.stem
                if stem.endswith("_scores"):
                    continue
                try:
                    d = date.fromisoformat(stem.removeprefix(prefix))
                except ValueError:
                    continue
                if d <= cutoff_end and (cutoff_start is None or d >= cutoff_start):
                    older_days.add(d)
    for older_day in sorted(older_days):
        try:
            hist = build_feed(
                "history",
                now=now,
                picks_dir=picks_dir,
                snapshots=snapshots,
                target_day=older_day,
                db_path=db_path,
                _days_window=1,
                _include_addons=False,
            )
            _ingest(hist.get("picks") or [])
        except Exception:
            continue
    return sorted(by_id.values(), key=lambda x: (x["sales_date"], x["pick_id"]))


def _load_addons_feed(snapshots: Path, day: date, lottery_db: Path | None = None) -> dict:
    """只读聚合全量累计（不限 365 天）胜负/双平、竞彩 2 串 1、传统足彩（含下期倒计时预告与开奖奖金）与近 30 天复盘汇总。"""
    today_iso = day.isoformat()
    ww_by_date: dict[str, dict] = {}
    jc_by_date: dict[str, dict] = {}
    if snapshots.is_dir():
        for ww_path in sorted(snapshots.glob("ww_win_dd_*.json"), reverse=True):
            dk = ww_path.stem.removeprefix("ww_win_dd_")
            if dk > today_iso:
                continue
            try:
                doc = json.loads(ww_path.read_text(encoding="utf-8-sig"))
                if isinstance(doc, dict) and isinstance(doc.get("picks"), list):
                    ww_by_date[dk] = doc
            except (ValueError, OSError):
                pass
        for jc_path in sorted(snapshots.glob("jc_parlay_*.json"), reverse=True):
            dk = jc_path.stem.removeprefix("jc_parlay_")
            if dk > today_iso:
                continue
            try:
                doc = json.loads(jc_path.read_text(encoding="utf-8-sig"))
                if isinstance(doc, dict) and isinstance(doc.get("parlays"), list):
                    jc_by_date[dk] = doc
            except (ValueError, OSError):
                pass

        # 以各线标记为准。旧总标记无归属时不能连坐已明确产出的一线。
        for lane, table, items in (("ww", ww_by_date, "picks"), ("jc", jc_by_date, "parlays")):
            prefix = f"addons_{lane}_status_"
            days = {p.stem.removeprefix(prefix) for p in snapshots.glob(prefix + "*.json")}
            days.update(p.stem.removeprefix("addons_status_") for p in snapshots.glob("addons_status_*.json"))
            for dk in days:
                if dk > today_iso:
                    continue
                per_lane = snapshots / f"{prefix}{dk}.json"
                try:
                    scoped = per_lane.is_file()
                    path = per_lane if scoped else snapshots / f"addons_status_{dk}.json"
                    marker = json.loads(path.read_text(encoding="utf-8-sig"))
                    if not isinstance(marker, dict):
                        raise ValueError("invalid status")
                    st = marker.get("status")
                    if not scoped:
                        if marker.get(lane + "_ok") is True:
                            st = "computed"
                        elif marker.get(lane + "_ok") is False:
                            st = "failed"
                        elif st == "partial":
                            if dk in table:
                                continue  # 部分成功但无归属字段时，保留已有独立产物
                            st = "missing_data"
                    if lane == "jc" and marker.get("data_status") == "missing_data":
                        st = "missing_data"
                    if st == "exhausted":
                        st = "failed"
                    if st in ("failed", "running", "missing_data", "unknown"):
                        table[dk] = {"status": st, items: []}
                except (OSError, ValueError):
                    if scoped or dk not in table:
                        table[dk] = {"status": "missing_data", items: []}

    # 传统足彩：保留最近 3 期详情，旧期仅下发统计所需字段（供历史回顾完整展示）+ 从隔离体彩库读取下期在售倒计时预告
    zc_issues: list[dict] = []
    zc_latest_unknown = False
    for p in sorted(snapshots.glob("zc_issue_*.json"), reverse=True):
        try:
            issue = json.loads(p.read_text(encoding="utf-8-sig"))
            if not isinstance(issue, dict):
                raise ValueError("非法期次记录")
            st = issue.get("settlement")
            if isinstance(st, dict) and st.get("all_finished"):
                games = issue.get("matches") or []
                if len(games) == 14:
                    res14 = [str(m.get("result") or "") for m in games]
                    if st.get("rj9_max_hits") is None and isinstance(issue.get("rj9"), dict) and issue["rj9"].get("slips"):
                        sel_idx = issue["rj9"].get("selected_indices") or []
                        st["rj9_max_hits"] = max(
                            sum(
                                1
                                for pos, opts in enumerate(sl.get("selections") or [])
                                if pos < len(sel_idx) and sel_idx[pos] < 14
                                and (res14[sel_idx[pos]] == "*" or res14[sel_idx[pos]] in [str(o) for o in opts])
                            )
                            for sl in issue["rj9"]["slips"]
                        )
                    if st.get("sfc14_match_hits") is None and isinstance(issue.get("sfc14"), dict) and issue["sfc14"].get("selections"):
                        sels = issue["sfc14"]["selections"]
                        if len(sels) == 14:
                            st["sfc14_match_hits"] = sum(
                                1
                                for i in range(14)
                                if res14[i] == "*" or res14[i] in [str(o) for o in sels[i]]
                            )
            if len(zc_issues) >= 3:
                for key in ("matches", "ref_selections", "rj9", "sfc14"):
                    issue.pop(key, None)
            else:
                # 比赛源 ID 只供后台查询，不随公开看板下发。
                for match in issue.get("matches", []):
                    match.pop("fixture_id", None)
            zc_issues.append(issue)
        except (ValueError, OSError, TypeError, AttributeError):
            if not zc_issues:
                zc_latest_unknown = True  # 最新期坏档，不把上期冒充本期
            continue


    issued_draws = {str(x.get("draw_num") or "") for x in zc_issues}
    next_preview = None
    lot_path = lottery_db or (ROOT / "data" / "jingcai_lottery.sqlite3")
    if lot_path.is_file():
        try:
            now_str = datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S")
            conn = open_readonly_db(lot_path)
            try:
                rows = conn.execute(
                    "SELECT draw_num, sale_end_time FROM zc_onsale_issues "
                    "WHERE sale_end_time >= ? ORDER BY sale_end_time ASC",
                    (now_str,),
                ).fetchall()
                need_prize = [
                    str(x.get("draw_num") or "")
                    for x in zc_issues
                    if isinstance(x.get("settlement"), dict)
                    and x["settlement"].get("all_finished")
                    and x["settlement"].get("official") is not False
                    and (
                        x["settlement"].get("rj9_prize_yuan") is None
                        or x["settlement"].get("sfc_first_prize_yuan") is None
                    )
                ]
                if need_prize:
                    ph = ",".join("?" for _ in need_prize)
                    try:
                        prize_map = {
                            str(r[0]): (r[1], r[2], r[3])
                            for r in conn.execute(
                                f"SELECT draw_num, sfc_first_amount, sfc_second_amount, rj9_amount "
                                f"FROM zc_issues WHERE draw_num IN ({ph})",
                                tuple(need_prize),
                            ).fetchall()
                        }
                    except sqlite3.OperationalError:
                        # 隔离库缺少开奖表时仍继续生成在售期次预告，不让可选奖级回填阻断主 Feed。
                        prize_map = {}
                    for x in zc_issues:
                        dn_k = str(x.get("draw_num") or "")
                        if dn_k in prize_map and isinstance(x.get("settlement"), dict):
                            f_a, s_a, r9_a = prize_map[dn_k]
                            if x["settlement"].get("sfc_first_prize_yuan") is None and f_a is not None:
                                x["settlement"]["sfc_first_prize_yuan"] = round(float(f_a), 2)
                            if x["settlement"].get("sfc_second_prize_yuan") is None and s_a is not None:
                                x["settlement"]["sfc_second_prize_yuan"] = round(float(s_a), 2)
                            if x["settlement"].get("rj9_prize_yuan") is None and r9_a is not None:
                                x["settlement"]["rj9_prize_yuan"] = round(float(r9_a), 2)
            finally:
                conn.close()
            row = next((r for r in rows if str(r[0]) not in issued_draws), None)
            if row:
                dn, se_raw = str(row[0]), str(row[1] or "")
                try:
                    se_dt = datetime.strptime(se_raw[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=BJT)
                    t3 = zc_deadline(se_dt)
                    eta_text = t3.strftime("%m-%d %H:%M")
                    end_text = se_dt.strftime("%m-%d %H:%M")
                    next_preview = {
                        "draw_num": dn,
                        "sale_end_time": se_raw,
                        "eta_bjt": t3.isoformat(timespec="minutes"),
                        "label": f"第 {dn} 期 · {end_text} 截售 · 预计 {eta_text} 定稿",
                    }
                except ValueError:
                    next_preview = {"draw_num": dn, "sale_end_time": se_raw, "label": f"第 {dn} 期在售中"}
        except Exception:
            pass

    # 近 30 天新增线已结算汇总（供战绩复盘 Tab 自动展示）
    cutoff_30 = (day - timedelta(days=30)).isoformat()
    ww_w = ww_l = 0
    ww_pnl = 0.0
    for dk, doc in sorted(ww_by_date.items()):
        if dk < cutoff_30:
            continue
        for item in doc.get("picks") or []:
            if item.get("result") == "won":
                ww_w += 1
                ww_pnl += float(item.get("pnl_u") or 0.0)
            elif item.get("result") == "lost":
                ww_l += 1
                ww_pnl += float(item.get("pnl_u") or -1.0)
    jc_w = jc_l = 0
    jc_pnl = 0.0
    for dk, doc in sorted(jc_by_date.items()):
        if dk < cutoff_30:
            continue
        for item in doc.get("parlays") or []:
            if item.get("result") == "won":
                jc_w += 1
                jc_pnl += float(item.get("pnl_u") or 0.0)
            elif item.get("result") == "lost":
                jc_l += 1
                jc_pnl += float(item.get("pnl_u") or -1.0)
    zc_settled = zc_r9_settled = zc_14_settled = zc_r9_hit = zc_14_any = 0
    zc_r9_payout = 0.0
    zc_14_payout = 0.0
    for doc in zc_issues:
        st = doc.get("settlement") or {}
        if st.get("all_finished") and st.get("official") is not False and doc.get("status") == "recommended":
            zc_settled += 1
            if doc.get("rj9_recommended") is True or bool(doc.get("rj9")) or st.get("rj9_payout_yuan") is not None:
                zc_r9_settled += 1
            if doc.get("sfc14_recommended") is True or bool(doc.get("sfc14")) or st.get("sfc_payout_yuan") is not None:
                zc_14_settled += 1
            if int(st.get("rj9_hits") or 0) > 0:
                zc_r9_hit += 1
                zc_r9_payout += float(st.get("rj9_payout_yuan") or 0.0)
            if int(st.get("sfc_first_hits") or 0) > 0 or int(st.get("sfc_second_hits") or 0) > 0:
                zc_14_any += 1
                zc_14_payout += float(st.get("sfc_payout_yuan") or 0.0)

    return {
        "ww_win_dd": {"by_date": ww_by_date, "current_date": day.isoformat()},
        "jc_parlay": {"by_date": jc_by_date, "current_date": day.isoformat()},
        "zc_lottery": {"next_preview": next_preview, "issues": zc_issues,
                       **({"status": "unknown"} if zc_latest_unknown else {})},
        "addons_recap": {
            "window_days": 30,
            "ww_win_dd": {"won": ww_w, "lost": ww_l, "total": ww_w + ww_l, "pnl_u": round(ww_pnl, 2)},
            "jc_parlay": {"won": jc_w, "lost": jc_l, "total": jc_w + jc_l, "pnl_u": round(jc_pnl, 2)},
            "zc_lottery": {
                "settled": zc_settled,
                "rj9_settled": zc_r9_settled,
                "sfc14_settled": zc_14_settled,
                "rj9_hit_issues": zc_r9_hit,
                "sfc14_any_issues": zc_14_any,
                "rj9_payout_yuan": round(zc_r9_payout, 2),
                "sfc14_payout_yuan": round(zc_14_payout, 2),
            },
        },
    }


def upload_feed(path: Path, *, api=None, attempts: int = 3) -> None:
    token, repo = os.getenv("MODELSCOPE_TOKEN"), os.getenv("FEED_REPO_ID")
    if not token or not repo:
        raise ValueError("请配置 MODELSCOPE_TOKEN 与 FEED_REPO_ID")
    if api is None:
        from modelscope.hub.api import HubApi

        api = HubApi(max_retries=0)
    # 魔搭数据集 Visibility=1 代表私有，确认后才允许向该仓库写入。
    repo_info = api.get_dataset(dataset_id=repo, token=token)
    if str(repo_info.get("Visibility")) != "1":
        raise ValueError("FEED_REPO_ID 必须指向私有数据集")
    for attempt in range(attempts):
        try:
            api.upload_file(path_or_fileobj=str(path), path_in_repo="latest_picks.json", repo_id=repo,
                            repo_type="dataset", token=token)
            return
        except Exception:
            if attempt + 1 == attempts:
                raise
            sleep(2 ** attempt)


def _record_wave_timing(sale_day: date, slot: str, key: str) -> None:
    """只写私有运行台账，记录 Feed 生成/上传完成时间，不扩展公开 Feed 字段。"""
    if slot not in ("early", "live"):
        return
    status_path = SNAPSHOTS / f"run_status_{sale_day}.json"
    status = state_read(status_path)
    slot_status = status.get(slot)
    if not isinstance(slot_status, dict):
        return
    receipt = dict(slot_status.get("wave_receipt") or {})
    receipt[key] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    boundaries = {
        "feed_built_at_utc": ("predict_done_at_utc", "feed_built_seconds"),
        "published_at_utc": ("feed_built_at_utc", "publish_seconds"),
    }
    start_key, duration_key = boundaries[key]
    if receipt.get(start_key):
        receipt[duration_key] = round((datetime.fromisoformat(receipt[key]) - datetime.fromisoformat(receipt[start_key])).total_seconds(), 3)
    slot_status["wave_receipt"] = receipt
    state_write(status_path, status)
    print(json.dumps({"event": "wave_stage", "slot": slot, **receipt}, ensure_ascii=False), flush=True)


def trigger_studio_deploy(
    repo: str,
    token: str,
    *,
    timeout_sec: float = 240.0,
    poll_interval: float = 5.0,
    opener=None,
) -> dict:
    """调用魔搭 OpenAPI 触发创空间自动重建，并轮询至 Running 生效。"""
    fetch = opener or urlopen
    base_url = f"https://www.modelscope.cn/openapi/v1/studios/{repo}"
    base_headers = {
        "Authorization": f"Bearer {token}",
        "User-Agent": "euro-football/1.0",
    }
    deploy_req = Request(
        f"{base_url}/deploy",
        data=b"{}",
        headers={**base_headers, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with fetch(deploy_req, timeout=20) as resp:
            deploy_body = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(f"魔搭创空间 OpenAPI 触发部署请求失败（{type(exc).__name__}）") from exc
    if isinstance(deploy_body, dict) and deploy_body.get("success") is False:
        raise RuntimeError(f"魔搭创空间 OpenAPI 拒绝部署（{deploy_body.get('message') or 'unknown'}）")
    init_status = str(((deploy_body or {}).get("data") or {}).get("status") or "Triggered")
    print(f"已触发魔搭创空间自动部署：{repo}（初始状态 {init_status}）", flush=True)

    started = monotonic()
    deadline = started + max(0.0, float(timeout_sec))
    failed_states = {"Failed", "BuildFailed", "StartFailed", "Error"}
    last_status, last_rt = init_status, ""
    while True:
        if poll_interval > 0:
            sleep(poll_interval)
        status_req = Request(base_url, headers=base_headers, method="GET")
        try:
            with fetch(status_req, timeout=15) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            if monotonic() >= deadline:
                raise RuntimeError(f"魔搭创空间状态查询超时（{type(exc).__name__}）") from exc
            continue
        data = (body or {}).get("data") or {}
        status = str(data.get("status") or "")
        rt_status = str((data.get("runtime") or {}).get("status") or "")
        last_status, last_rt = status, rt_status
        if status == "Running" and (not rt_status or rt_status == "Running"):
            print(f"魔搭创空间自动部署生效：{repo}（status={status}, runtime={rt_status or status}）", flush=True)
            return data
        if status in failed_states or rt_status in failed_states:
            raise RuntimeError(f"魔搭创空间部署失败（status={status}, runtime={rt_status}）")
        elapsed = int(monotonic() - started)
        print(f"[部署中] 魔搭创空间 {repo}：status={status} runtime={rt_status}（已耗时 {elapsed}s）", flush=True)
        if monotonic() >= deadline:
            raise RuntimeError(f"魔搭创空间部署等待超时（最后状态 status={last_status}, runtime={last_rt}）")


def deploy_studio(
    studio_repo=None,
    studio_dir: Path = ROOT / "web_studio",
    api=None,
    *,
    auto_deploy: bool = True,
) -> None:
    """将白名单前端文件推送到魔搭创空间仓库，并自动调用 OpenAPI 重建至 Running。"""
    load_env()
    token = os.getenv("MODELSCOPE_TOKEN")
    repo = studio_repo or os.getenv("STUDIO_REPO_ID")
    if not token or not repo:
        raise ValueError("请配置 MODELSCOPE_TOKEN 与 STUDIO_REPO_ID，或传入 --studio-repo")
    required = ("app.py", "index.html", "requirements.txt")
    files = [(name, Path(studio_dir) / name) for name in required]
    missing = [name for name, path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"创空间部署文件缺失：{', '.join(missing)}")
    if api is not None:
        # 测试或自定义 SDK 客户端走显式上传通道。
        for name, path in files:
            for attempt in range(3):
                try:
                    api.upload_file(path_or_fileobj=str(path), path_in_repo=name, repo_id=repo,
                                    repo_type="model", token=token, commit_message=f"Deploy Studio {name}")
                    print(f"创空间文件上传完成：{name}")
                    break
                except Exception as exc:
                    if attempt == 2:
                        raise RuntimeError(f"创空间文件上传失败：{name}（{type(exc).__name__}）") from exc
                    sleep(2 ** attempt)
        return
    # 魔搭创空间官方仓库位于 studios/<repo>.git，用临时目录浅克隆后只覆盖白名单文件再推送。
    import shutil
    import subprocess
    from tempfile import TemporaryDirectory
    from urllib.parse import quote

    safe_token = quote(token, safe="")
    remote = f"https://oauth2:{safe_token}@www.modelscope.cn/studios/{repo}.git"
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    with TemporaryDirectory(prefix="ms_studio_deploy_") as tmp:
        work = Path(tmp) / "repo"
        clone = subprocess.run(
            ["git", "clone", "--depth", "1", remote, str(work)],
            env=env, capture_output=True, text=True, check=False,
        )
        if clone.returncode != 0:
            raise RuntimeError("创空间仓库克隆失败，请检查 STUDIO_REPO_ID 与 MODELSCOPE_TOKEN 权限")
        for name, src in files:
            shutil.copy2(src, work / name)
        subprocess.run(["git", "-C", str(work), "config", "user.name", "studio-deploy"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(work), "config", "user.email", "studio-deploy@local"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(work), "add", *required], check=True, capture_output=True)
        diff = subprocess.run(["git", "-C", str(work), "diff", "--cached", "--quiet"], check=False)
        if diff.returncode == 0:
            print("创空间文件已是最新，无需重复提交；继续触发 OpenAPI 自动部署以确保生效。", flush=True)
        else:
            subprocess.run(["git", "-C", str(work), "commit", "-m", "Update Studio dashboard UI"], check=True, capture_output=True)
            push = subprocess.run(["git", "-C", str(work), "push", "origin", "HEAD"], env=env, capture_output=True, text=True, check=False)
            if push.returncode != 0:
                raise RuntimeError("创空间仓库推送失败，请检查令牌写权限或网络状态")
            print(f"创空间仓库推送完成：{repo}（已更新 {', '.join(required)}），开始触发 OpenAPI 自动部署...", flush=True)
    if auto_deploy:
        trigger_studio_deploy(repo, token)


def post_alert(message: str) -> bool:
    webhook, token = os.getenv("FEISHU_WEBHOOK_URL"), os.getenv("WXPUSHER_APP_TOKEN")
    uids = os.getenv("WXPUSHER_UIDS", "").replace(",", " ").split()
    if webhook:
        url, payload, success = webhook, {"msg_type": "text", "content": {"text": message}}, 0
    elif token and uids:
        url = "https://wxpusher.zjiecode.com/api/send/message"
        payload, success = {"appToken": token, "uids": uids, "content": message, "contentType": 1}, 1000
    else:
        return False
    request = Request(url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                      headers={"Content-Type": "application/json; charset=utf-8"}, method="POST")
    with urlopen(request, timeout=10) as response:
        result = json.load(response)
    if result.get("code", result.get("StatusCode")) != success:
        raise RuntimeError("告警服务未接受消息")
    return True


def report_failure(message: str, *, alert: bool = True) -> None:
    now = datetime.now(BJT)
    try:
        if alert:
            post_alert(message)
    except Exception as exc:
        # 服务报错可能带含密钥的 URL，只记异常类名。
        message += f"（告警发送失败，{type(exc).__name__}）"
    print(message, file=sys.stderr)
    try:
        logs = ROOT / "logs"
        logs.mkdir(exist_ok=True)
        with (logs / f"auto_refresh_{now:%Y%m%d}.log").open("a", encoding="utf-8") as stream:
            stream.write(f"{now:%Y-%m-%d %H:%M:%S} {message}\n")
    except OSError:
        print("无法写入本机刷新日志。", file=sys.stderr)


def _digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _stage_lanes(feed, store, slot, identities, drift_alerts=None):
    """只写隔离的准备区；真实 serving_targets 在远端验签以后一次替换。"""
    targets = store.load_targets()
    day = str(feed["current_sales_date"])
    today = (feed.get("daily_status") or {}).get(day, {})
    recap = feed.get("addons_recap") or {}
    sections = {"ww_win_dd": ("ww_win_dd", "picks"), "jc_big5_2x1": ("jc_parlay", "parlays"),
                "zc_leadgen": ("zc_lottery", "issues")}
    snapshot = {}
    for lane in ALL_LANES:
        cur = targets["lanes"][lane]
        payload = {"sales_date": day, "identity": identities.get(lane, {})}
        if lane not in sections:
            track = "early" if lane == "big5_early" else "live"
            rows = [p for p in feed.get("picks", []) if p.get("slot") == track]
            # 已撤单、结算订正也是有效内容；不能只签未撤销单的条数。
            pick_ids = {r.get("pick_id") for r in rows}
            payload.update(picks=rows, state=today.get("early_state" if track == "early" else "live_review_state"),
                           history=[p for p in recap.get("football_settled", [])
                                    if p.get("pick_id") in pick_ids])
            # 多日展示行仍参与签名，但昨天的选单不能证明今天有供。
            current = [p for p in rows if p.get("sales_date", day) == day]
            has_items = any(not p.get("voided") for p in current)
            state = payload["state"]
            error = today.get(track + "_error") or ("failed" if state == "failed" else None)
            known_empty = state in ("done_empty", "no_fixtures") if track == "early" else (
                (today.get("fixture_count") == 0 and not today.get("live_waves_total"))
                or (today.get("has_live_snapshot") and state == "done" and today.get("live_verified_match_count")
                    and (today.get("last_wave_receipt") or {}).get("scanned_matches") != 0))
            if not error and not has_items and not known_empty:
                error = "UNKNOWN: 未证实当日完成且空仓"
        else:
            field, items = sections[lane]
            section = feed.get(field)
            # 兼容旧调用者的 addons_today；真实 feed 的权威键是 ww_win_dd/jc_parlay/zc_lottery。
            current = ((section or {}).get("by_date", {}).get(day) if field != "zc_lottery" else section)
            if section is None:
                current = section = (feed.get("addons_today") or {}).get(lane)
            current = current or {}
            payload.update(payload=section, recap=recap.get(field))
            has_items = bool(current.get(items))
            st = current.get("status")
            if field == "zc_lottery" and has_items and current.get("issues"):
                issue = current["issues"][0]
                if issue.get("status") == "off_season":
                    st, has_items = "done_empty", False
                elif issue.get("status") == "skipped_chaotic":
                    reasons = (issue.get("rj9_reason"), issue.get("sfc14_reason"))
                    st, has_items = ("done_empty" if all(x == "below_threshold" for x in reasons)
                                     else "missing_data"), False
                if current.get("status") == "unknown":
                    st = "unknown"
            error = current.get("error") or (st if st in ("failed", "exhausted") else None)
            if not error and (st in ("missing_data", "unknown", "running") or not isinstance(current.get(items), list)
                              or (not has_items and field == "zc_lottery" and st != "done_empty")):
                error = "UNKNOWN: " + str(st or "缺少有效产物")
        digest = _digest(payload)
        if error:
            updated = (cur if cur.get("error") == str(error) and cur["status"] in ("STALE", "FAILED")
                       else store.mark_lane_failed(lane, error=str(error), expected_rev=cur["rev"]))
        elif cur.get("artifact_sha256") == digest and cur["status"] in ("READY", "EMPTY"):
            updated = cur
        else:
            rel_id = f"{lane}_{day.replace('-', '')}_{digest}_r{cur['rev'] + 1}"
            updated = store.commit_lane(lane, release_id=rel_id, artifact_sha256=digest, payload=payload,
                                        expected_rev=cur["rev"], status="READY" if has_items else "EMPTY")
        snapshot[lane] = {k: updated.get(k) for k in ("rev", "status", "active_release_id", "last_good_at_utc", "error")}
        # 兼容 serving 状态 STALE/FAILED；单列描述缺供与有凭据的失败。
        snapshot[lane]["observation"] = ("UNKNOWN" if str(error).startswith("UNKNOWN:") else
                                          "FAILED" if error else "READY" if has_items else "DONE_EMPTY")
        snapshot[lane]["drift_alert"] = (drift_alerts or {}).get(lane)
    return {"schema_version": "1.0", "policy": "ADR-006-3A-ALERT-ONLY", "lanes": snapshot}


def sync_lane_pointers_from_feed(feed, *, store_dir: Path, slot: str = "manual", drift_alerts=None):
    """离线回放入口必须显式指定隔离目录；真实发布只能走远端读回事务。"""
    if Path(store_dir).resolve() == LANE_STORE_DIR.resolve():
        raise ValueError("生产指针必须经过远端读回校验")
    return _stage_lanes(feed, LanePointerStore(store_dir), slot, {}, drift_alerts)


def _remote_feed_sha() -> str:
    from modelscope.hub.api import HubApi
    from modelscope.hub.errors import NotExistError
    from modelscope.hub.file_download import dataset_file_download
    repo, token = os.environ["FEED_REPO_ID"], os.environ["MODELSCOPE_TOKEN"]
    api = HubApi(max_retries=0)
    if str(api.get_dataset(dataset_id=repo, token=token).get("Visibility")) != "1":
        raise ValueError("FEED_REPO_ID 必须指向私有数据集")
    # 与消费者取同一文件，但每次使用全新缓存；不信上传回执或历史缓存。
    with TemporaryDirectory(prefix="feed_readback_") as tmp:
        try:
            path = dataset_file_download(dataset_id=repo, file_path="latest_picks.json", revision="master",
                                         token=token, local_dir=tmp, local_files_only=False)
        except NotExistError as exc:
            # SDK 会把列目录异常包装成 NotExistError；只有成功列完根目录才认定缺文件。
            page = 1
            while True:
                files = api.get_dataset_files(repo, revision="master", root_path="/", recursive=False,
                                              token=token, page_number=page, page_size=100)
                if any(item["Path"] == "latest_picks.json" for item in files):
                    raise RuntimeError("远端载荷存在但读回失败，禁止盲重传") from exc
                if len(files) < 100:
                    raise FileNotFoundError("远端尚无 latest_picks.json") from exc
                page += 1
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()


_READBACK_SECONDS = 12.0
_READBACK_ATTEMPTS = 3


def _probe_remote(expected, previous, *, wait_for_write):
    """只读回；单次验证总预算含 SDK 阻塞。超时后不再启动下一次读操作。"""
    deadline = monotonic() + _READBACK_SECONDS
    for attempt in range(_READBACK_ATTEMPTS):
        if monotonic() >= deadline:
            raise TimeoutError("远端只读回超时")
        result = Future()
        def read_once(future=result):
            try:
                future.set_result(_remote_feed_sha())
            except FileNotFoundError:
                future.set_result(None)  # SDK 已核实仓库及文件列表
            except Exception as exc:
                future.set_exception(exc)
        Thread(target=read_once, daemon=True).start()
        try:
            sha = result.result(timeout=max(0.0, deadline - monotonic()))
        except (OSError, RuntimeError):
            if not result.done() or attempt + 1 == _READBACK_ATTEMPTS or monotonic() >= deadline:
                raise
        else:
            if sha == expected:
                return sha
            if sha != previous:
                raise ValueError("远端读回 SHA-256 不属原版本或准备版本，禁止覆盖")
            if not wait_for_write or attempt + 1 == _READBACK_ATTEMPTS or monotonic() >= deadline:
                return sha
        sleep(min(0.15 * (attempt + 1), max(0.0, deadline - monotonic())))


def _journal(store):
    file = store.root_dir / "publication.json"
    return json.loads(file.read_text(encoding="utf-8-sig")) if file.is_file() else {}


def _unfinished(last, store, out):
    if not last or last.get("installed") is True:
        return False
    # 兼容旧版没有 installed 标记的已经完成事务。
    return not (last.get("status") == "verified_remote"
                and store.load_targets()["lanes"] == last["targets"]["lanes"]
                and out.is_file() and hashlib.sha256(out.read_bytes()).hexdigest() == last["feed_sha256"])


def _wave_identity(slot, day):
    state = state_read(SNAPSHOTS / f"run_status_{day}.json").get(slot) or {}
    receipt = state.get("wave_receipt") or {}
    return (receipt.get("scheduled_at_utc") if state.get("pending_publish") else None) or os.getenv("CLOUD_SCHEDULED_AT_UTC")


def _m06_timing(ctx, *, published_at="UNKNOWN", kickoff_at=None):
    times = {k:ctx.get(k) or "UNKNOWN" for k in ("scheduled_at","data_asof","executed_at")}
    times.update(published_at=published_at, kickoff_at=kickoff_at or ctx.get("kickoff_at") or "UNKNOWN")
    try:
        scheduled, actual = (datetime.fromisoformat(times[k]) for k in ("scheduled_at","executed_at"))
        if scheduled.utcoffset() is None or actual.utcoffset() is None:
            raise ValueError("unknown timezone")
        delay = (actual-scheduled).total_seconds()
        bucket = ("EARLY" if delay < 0 else "0-1m" if delay <= 60 else "1-2m" if delay <= 120
                  else "2-5m" if delay <= 300 else ">5m")
    except (ValueError,TypeError):
        bucket = "UNKNOWN"
    return {**times,"delay_bucket":bucket}


def _m06_emit(ctx, event, payload):
    # 旁路失败只记录回执；双盘均失败不能伪报已恢复或阻断产品。
    try:
        from verification.m06_candidate_archiver import append_archive_event
        root = Path(os.environ["V4_M06_ARCHIVE_ROOT"])
        result = append_archive_event(root, os.getenv("V4_M06_ARCHIVE_SPOOL") or root.with_name(root.name+".spool"),
                   run_id=ctx["run_id"],input_snapshot=ctx["input_snapshot"],event=event,payload=payload)
    except Exception as exc:
        result = {"status":"ARCHIVE_FAILED","storage":"UNSTORED","reason":str(exc)}
    if result["storage"] != "ARCHIVED":
        # 不输出完整私有载荷（双盘不可写时，原始可重建输入/事务须另外保留）。
        print(json.dumps({k:result[k] for k in ("run_id","status","storage","event","reason","sha256","spool_error")
                          if k in result}, ensure_ascii=False),file=sys.stderr,flush=True)
    return result


def _m06_pending_context(slot, day):
    if os.getenv("V4_M06_ARCHIVE_ROOT") and slot in ("early","live"):
        try:
            state = state_read(SNAPSHOTS/f"run_status_{day}.json").get(slot) or {}
            ctx = (state.get("wave_receipt") or {}).get("m06")
            if state.get("pending_publish") and ctx and ctx["slot"] == slot and ctx["day"] == str(day):
                return ctx
        except Exception as exc:
            print(f"[M0.06] publication UNKNOWN: {exc}",file=sys.stderr)
    return None


_ADDON_FIELDS = {"ww_win_dd": "ww_win_dd", "jc_big5_2x1": "jc_parlay", "zc_leadgen": "zc_lottery"}


def _addon_decision_sha(lane, doc):
    # 完整决策投影，只有明列的赛后字段及公开端刻意隐藏的 ZC 比赛 ID 不参与关联。
    view = dict(doc)
    drop = lambda row, keys: {k: v for k, v in row.items() if k not in keys}
    if lane == "ww_win_dd":
        view["picks"] = [drop(p, ("result", "full_score", "pnl_u")) for p in doc["picks"]]
    elif lane == "jc_big5_2x1":
        view["parlays"] = [{**drop(p, ("result", "pnl_u")),
                             "legs": [drop(m, ("result", "full_score")) for m in p["legs"]]}
                            for p in doc["parlays"]]
    else:
        view = drop(doc, ("settlement", "score_updated_at_bjt"))
        view["matches"] = [drop(m, ("fixture_id", "result", "full_score", "checked_at_bjt", "match_status")) for m in doc["matches"]]
    return _digest([lane, view])


def _addon_doc(feed, lane):
    section = feed.get(_ADDON_FIELDS[lane]) or {}
    if lane == "zc_leadgen":
        return next(iter(section.get("issues") or []), None) if section.get("status") != "unknown" else None
    return (section.get("by_date") or {}).get(feed["current_sales_date"])


def _addon_binding(snapshots, lane, doc):
    sig = _addon_decision_sha(lane, doc)
    folder = Path(snapshots)/"audit"/"m06_handoff"/lane/sig
    paths = list(folder.glob("*.json"))
    if len(paths) != 1:  # 相同公开字节对应多个预测身份时不替任一批次背书。
        return None
    path = paths[0]
    ctx = json.loads(path.read_text(encoding="utf-8-sig"))
    if ctx["decision_sha"] != sig or ctx["lane"] != lane or _digest(ctx) != path.stem:
        raise ValueError("addon private handoff mismatch")
    return ctx


def _addon_contexts(feed):
    result = []
    for lane in _ADDON_FIELDS:
        try:
            doc = _addon_doc(feed, lane)
            ctx = _addon_binding(SNAPSHOTS, lane, doc) if doc else None
            if ctx:
                result.append(ctx)
        except Exception as exc:
            print(f"[M0.06] {lane} publication UNKNOWN: {exc}",file=sys.stderr)
    return result


def _addon_publications(txn, status):
    for ctx in txn.get("m06_addons", ()):
        try:
            lane = ctx["lane"]
            # 同一预测在随后几天的累计看板中可能重复出现。只保留原发布回执，不覆盖它。
            if status == "verified_remote":
                original = Path(os.environ["V4_M06_ARCHIVE_ROOT"])/hashlib.sha256(ctx["run_id"].encode()).hexdigest()/"publication.json"
                if original.is_file():
                    continue
            data = {"status": status, "transaction_key": txn["key"], "payload_sha256": txn["feed_sha256"],
                    "timing": _m06_timing(ctx, published_at=txn.get("m06_published_at", "UNKNOWN"))}
            if status == "verified_remote":
                target = txn["targets"]["lanes"][lane]
                actual = _addon_doc(txn["feed"], lane)
                if (target["status"] in ("READY", "EMPTY") and target.get("active_release_id")
                        and actual and _addon_decision_sha(lane, actual) == ctx["decision_sha"]
                        and txn["feed_sha256"] == txn["remote_sha256"]):
                    data.update(release_id=target["active_release_id"],remote_selected_keys=ctx["selected_keys"],
                                remote_sha256=txn["remote_sha256"],remote_ref=txn["repo"]+"/latest_picks.json",
                                verified_remote_at=txn.get("m06_verified_at","UNKNOWN"))
                else:
                    data.update(status="UNKNOWN",reason="lane output or release did not match prediction")
            _m06_emit(ctx, "publication", data)
        except Exception as exc:
            print(f"[M0.06] addon publication UNKNOWN: {exc}", file=sys.stderr)


def _m06_publication(txn, status):
    if os.getenv("V4_M06_ARCHIVE_ROOT"):
        _addon_publications(txn, status)
    ctx = txn.get("m06")
    if not ctx or not os.getenv("V4_M06_ARCHIVE_ROOT"):
        return
    try:
        data = {"status":status,"timing":_m06_timing(ctx, published_at=txn.get("m06_published_at","UNKNOWN")),
                "transaction_key":txn["key"],"payload_sha256":txn["feed_sha256"]}
        if status == "verified_remote":
            # 只认冻结远端字节中的当前产品行；旧日选单或另一波次不能替本次验签。
            picks = [p for p in txn["feed"].get("picks",[]) if p.get("slot")==ctx["slot"]
                     and p.get("sales_date")==ctx["day"] and p.get("section")=="big5" and not p.get("voided")]
            observed = [[p.get(k) for k in ("pick_id","line","hk_odds","stake_units")] for p in picks]
            lane = txn["targets"]["lanes"]["big5_"+ctx["slot"]]
            data.update(verified_remote_at=txn.get("m06_verified_at","UNKNOWN"),remote_sha256=txn["remote_sha256"],remote_ref=txn["repo"]+"/latest_picks.json",
                        release_id=lane.get("active_release_id"),remote_selected_keys=[p[0] for p in observed])
            if (lane["status"] not in ("READY","EMPTY") or not data["release_id"] or "expected_picks" not in ctx
                    or sorted(ctx["expected_picks"]) != sorted(observed)):
                data.update(status="UNKNOWN",reason="no exact match between prediction and published lane roster")
        _m06_emit(ctx,"publication",data)
    except Exception as exc:
        print(f"[M0.06] publication ARCHIVE_FAILED: {exc}",file=sys.stderr,flush=True)


def _publish_verified(feed, out: Path, store: LanePointerStore, slot: str, identities: dict):
    repo = os.environ["FEED_REPO_ID"]
    last = _journal(store)
    pending = _unfinished(last, store, out)
    if last.get("repo", last.get("remote_repo", repo)) != repo:
        raise ValueError("准备事务远端身份不匹配，禁止换仓")
    if pending and feed is not None and (last.get("slot", slot) != slot
            or last["feed"]["current_sales_date"] != feed["current_sales_date"]):
        _publish_verified(None, out, store, slot, identities)
        return _publish_verified(feed, out, store, slot, identities)
    key = _digest([repo, slot, {k: v for k, v in feed.items() if k != "updated_at_bjt"}, identities]) if feed is not None else None
    base = store.load_targets()
    retry = bool(last) and (pending or key is None or last["key"] == key)
    if retry:
        txn = last
        # 旧版 journal 未记录目标仓库时，仅接受原输入/原 key 或明确的远端回执身份。
        if txn.get("repo", txn.get("remote_repo")) != repo and not (
                "repo" not in txn and "remote_repo" not in txn and key == txn["key"]):
            raise ValueError("准备事务远端身份不匹配，禁止续发")
        if base["lanes"] not in (txn["base_lanes"], txn["targets"]["lanes"]):
            raise ValueError("准备期间指针代次冲突，拒绝覆盖")
    else:
        if feed is None:
            raise ValueError("没有可恢复的准备事务")
        with TemporaryDirectory(prefix="feed_prepare_") as directory:
            staged = LanePointerStore(Path(directory))
            state_write(staged.targets_path, base)
            status = _stage_lanes(feed, staged, slot, identities)
            prepared = {**feed, "lane_release_status": status}
            targets = staged.load_targets()
            records = [json.loads(p.read_text(encoding="utf-8-sig")) for p in sorted(staged.releases_dir.glob("*/*.json"))]
        # 只允许更新明确的旧版本；无回执的首次切换必须有匹配的本地旧文件或确认远端为空。
        predecessor = last.get("remote_sha256") if last else (
            hashlib.sha256(out.read_bytes()).hexdigest() if out.is_file() else None)
        txn = {"key": key, "status": "prepared", "base_lanes": base["lanes"], "targets": targets,
               "records": records, "feed": prepared, "repo": repo, "slot": slot,
               "wave": _wave_identity(slot, feed["current_sales_date"]), "previous_remote_sha": predecessor}
    plan = [txn["key"], txn["base_lanes"], txn["targets"], txn["records"]]
    if "repo" in txn:
        plan += [txn["repo"], txn["slot"], txn["wave"], txn["previous_remote_sha"]]
    if not retry and os.getenv("V4_M06_ARCHIVE_ROOT"):
        ctx = _m06_pending_context(slot,feed["current_sales_date"])
        if ctx:
            txn["m06"] = ctx
        addons = _addon_contexts(feed)
        if addons:
            txn["m06_addons"] = addons
    if "m06_addons" in txn:
        plan.append(txn["m06_addons"])
    if "m06" in txn:
        plan.append(txn["m06"])  # 纳入原 prepared 事务指纹，不写入公开 feed。
    plan_sha = _digest(plan)
    if retry and plan_sha != txn["plan_sha256"]:
        raise ValueError("准备区指针计划指纹不符")
    txn["plan_sha256"] = plan_sha
    with TemporaryDirectory(prefix="feed_upload_", dir=out.parent) as tmp:
        artifact = Path(tmp) / "latest_picks.json"
        state_write(artifact, txn["feed"])
        expected = hashlib.sha256(artifact.read_bytes()).hexdigest()
        if retry and expected != txn["feed_sha256"]:
            raise ValueError("准备区 feed 指纹不符")
        txn["feed_sha256"] = expected
        if not retry:
            store.write_publication(txn)
        if (txn.get("m06") or txn.get("m06_addons")) and txn["status"] != "verified_remote":
            _m06_publication(txn,"prepared")
        previous = txn.get("previous_remote_sha")
        attempted = txn.get("upload_attempted", retry and "repo" not in txn)
        observed = _probe_remote(expected, previous, wait_for_write=attempted or txn["status"] == "verified_remote")
        if observed != expected:
            # 已明确收到写成功的事务，只能读回；绝不因旧读覆盖后来的第三版本。
            if txn.get("upload_ack") or txn["status"] == "verified_remote" or (
                    attempted and previous is not None):
                raise ValueError("远端读回仍为旧版本，保留冻结事务；不盲重传")
            if store.load_targets()["lanes"] != txn["base_lanes"]:
                raise ValueError("准备期间指针代次冲突，拒绝上传")
            txn["upload_attempted"] = True
            store.write_publication(txn)
            upload_feed(artifact, attempts=1)
            txn["upload_ack"] = True
            if txn.get("m06") or txn.get("m06_addons"):
                txn["m06_published_at"] = datetime.now(timezone.utc).isoformat()  # 上传返回时刻，非服务端提交时刻。
            store.write_publication(txn)
            observed = _probe_remote(expected, previous, wait_for_write=True)
        if observed != expected:
            raise ValueError("远端读回 SHA-256 不匹配，本地指针未推进")
        if (txn.get("m06") or txn.get("m06_addons")) and txn.get("status") != "verified_remote":
            txn["m06_verified_at"] = datetime.now(timezone.utc).isoformat()
        txn.update(status="verified_remote", remote_sha256=observed, remote_repo=repo)
        store.write_publication(txn)
        store.install_verified(txn)
        os.replace(artifact, out)
        if not txn.get("installed"):
            txn["installed"] = True
            store.write_publication(txn)
    _m06_publication(txn,"verified_remote")
    return txn["feed"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slot", choices=("early", "live", "manual"), default="manual")
    parser.add_argument("--dry-run", action="store_true", help="只生成和校验本地 JSON")
    parser.add_argument("--local-only", action="store_true", help="更新本地 JSON，不上传魔搭")
    parser.add_argument("--local-out", type=Path, default=LOCAL_OUT)
    parser.add_argument("--date", type=date.fromisoformat, help="指定北京时间销售日")
    parser.add_argument("--no-alert", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--deploy-studio", action="store_true", help="上传看板文件到魔搭创空间")
    parser.add_argument("--studio-repo", help="覆盖 STUDIO_REPO_ID")
    args = parser.parse_args(argv)
    if args.dry_run and args.deploy_studio:
        parser.error("--dry-run 不能与 --deploy-studio 同时使用")
    if args.local_out.suffix.lower() != ".json":
        parser.error("--local-out 必须是 JSON 文件路径")
    phase = "读取配置"
    try:
        load_env()
        if args.deploy_studio:
            deploy_studio(args.studio_repo)
            return 0
        phase = "打包选单"
        with file_lock(args.local_out.with_suffix(".publish.lock")) as acquired:
            if not acquired:
                raise RuntimeError("已有打包任务正在执行")
            identities = {}
            day = args.date or sales_date(datetime.now(BJT))
            def build():
                payload = build_feed(args.slot, target_day=args.date, _release_identity=identities)
                json.dumps(payload, allow_nan=False)
                _record_wave_timing(day, args.slot, "feed_built_at_utc")
                return payload
            if args.dry_run or args.local_only:
                feed = build()
                state_write(args.local_out, feed)
                ctx = _m06_pending_context(args.slot,day)
                if ctx:
                    # dry-run/local-only 不是最终不发布；保留以后正式读回的完成槽。
                    _m06_emit(ctx,"publication",{"status":"NOT_YET_PUBLISHED","timing":_m06_timing(ctx)})
            else:
                phase = "上传与读回验签"
                store = LanePointerStore(LANE_STORE_DIR)
                with file_lock(store.root_dir / "publication.lock") as locked:
                    if not locked:
                        raise RuntimeError("已有发布事务")
                    last = _journal(store)
                    wave = _wave_identity(args.slot, day)
                    same_wave = bool(last and wave and last.get("wave") == wave
                                     and last.get("slot") == args.slot and last["feed"]["current_sales_date"] == day.isoformat())
                    # 恢复优先于重读任何快照。不可把另一日期/波次的成功误报成本次完成。
                    if _unfinished(last, store, args.local_out) or same_wave:
                        feed = _publish_verified(None, args.local_out, store, args.slot, identities)
                    if not same_wave:
                        feed = _publish_verified(build(), args.local_out, store, args.slot, identities)
                _record_wave_timing(day, args.slot, "published_at_utc")
        mode = "本地校验" if args.dry_run else "本地更新模式" if args.local_only else "魔搭数据上传"
        valid_count = sum(not pick.get("voided") for pick in feed["picks"])
        print(f"{mode}完成，共 {valid_count} 条选单。")
        return 0
    except Exception as exc:
        report_failure(f"看板{phase}失败（{args.slot}，{type(exc).__name__}）。",
                       alert=not args.dry_run and not args.local_only and not args.no_alert)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
