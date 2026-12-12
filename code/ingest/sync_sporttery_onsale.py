"""同步体彩官网在售竞彩足球实时盘口快照（getMatchCalculatorV1.qry）。

严格隔离写入 data/jingcai_lottery.sqlite3（jc_onsale_snapshots）与
data/runtime/sporttery_onsale_latest.json，绝不触碰主库 europe_football.sqlite3。
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOTTERY_DB = ROOT / "data" / "jingcai_lottery.sqlite3"
DEFAULT_LATEST_JSON = ROOT / "data" / "runtime" / "sporttery_onsale_latest.json"
BJT = timezone(timedelta(hours=8))

ONSALE_URL = (
    "https://webapi.sporttery.cn/gateway/uniform/football/"
    "getMatchCalculatorV1.qry?channel=c&poolCode=&partEncoding=utf8"
)
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Origin": "https://www.sporttery.cn",
    "Referer": "https://www.sporttery.cn/",
}


def _to_float(val) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if f > 0 else None
    except (TypeError, ValueError):
        return None


def _compact_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def parse_onsale_payload(payload: dict, snapshot_time_bjt: str) -> list[dict]:
    """解析 getMatchCalculatorV1.qry 返回结构为标准在售场次列表。"""
    value = payload.get("value") if isinstance(payload, dict) else None
    if not isinstance(value, dict):
        return []
    groups = value.get("matchInfoList")
    if not isinstance(groups, list):
        return []

    records: list[dict] = []
    for group in groups:
        if not isinstance(group, dict):
            continue
        sub_list = group.get("subMatchList")
        if not isinstance(sub_list, list):
            continue
        for item in sub_list:
            if not isinstance(item, dict):
                continue
            mid_raw = item.get("matchId")
            if mid_raw is None:
                continue
            try:
                match_id = int(mid_raw)
            except (TypeError, ValueError):
                continue

            had = item.get("had") if isinstance(item.get("had"), dict) else {}
            hhad = item.get("hhad") if isinstance(item.get("hhad"), dict) else {}
            ttg = item.get("ttg") if isinstance(item.get("ttg"), dict) else {}
            hafu = item.get("hafu") if isinstance(item.get("hafu"), dict) else {}
            crs = item.get("crs") if isinstance(item.get("crs"), dict) else {}
            pool_list = item.get("poolList") if isinstance(item.get("poolList"), list) else []
            vote = item.get("vote")

            single_flags: dict[str, int] = {}
            pool_status_map: dict[str, str] = {}
            for p in pool_list:
                if not isinstance(p, dict):
                    continue
                code = str(p.get("poolCode") or "").strip().upper()
                if not code:
                    continue
                single_flags[code] = int(p.get("bettingSingle") or p.get("single") or 0)
                pool_status_map[code] = str(p.get("poolStatus") or "")

            records.append(
                {
                    "snapshot_time_bjt": snapshot_time_bjt,
                    "match_id": match_id,
                    "business_date": str(item.get("businessDate") or group.get("businessDate") or ""),
                    "match_num_str": str(item.get("matchNumStr") or ""),
                    "match_date": str(item.get("matchDate") or ""),
                    "match_time": str(item.get("matchTime") or ""),
                    "league_abbr": str(item.get("leagueAbbName") or ""),
                    "league_name": str(item.get("leagueAllName") or ""),
                    "home_team": str(item.get("homeTeamAbbName") or ""),
                    "away_team": str(item.get("awayTeamAbbName") or ""),
                    "home_team_all": str(item.get("homeTeamAllName") or ""),
                    "away_team_all": str(item.get("awayTeamAllName") or ""),
                    "home_rank": str(item.get("homeRank") or ""),
                    "away_rank": str(item.get("awayRank") or ""),
                    "sell_status": str(item.get("sellStatus") or ""),
                    "had_h": _to_float(had.get("h")),
                    "had_d": _to_float(had.get("d")),
                    "had_a": _to_float(had.get("a")),
                    "hhad_goal_line": str(hhad.get("goalLine") or ""),
                    "hhad_h": _to_float(hhad.get("h")),
                    "hhad_d": _to_float(hhad.get("d")),
                    "hhad_a": _to_float(hhad.get("a")),
                    "ttg_s0": _to_float(ttg.get("s0")),
                    "ttg_s1": _to_float(ttg.get("s1")),
                    "ttg_s2": _to_float(ttg.get("s2")),
                    "ttg_s3": _to_float(ttg.get("s3")),
                    "ttg_s4": _to_float(ttg.get("s4")),
                    "ttg_s5": _to_float(ttg.get("s5")),
                    "ttg_s6": _to_float(ttg.get("s6")),
                    "ttg_s7": _to_float(ttg.get("s7")),
                    "single_had": int(single_flags.get("HAD", 0)),
                    "single_hhad": int(single_flags.get("HHAD", 0)),
                    "single_ttg": int(single_flags.get("TTG", 0)),
                    "single_flags": single_flags,
                    "pool_status": pool_status_map,
                    "had_raw": had,
                    "hhad_raw": hhad,
                    "ttg_raw": ttg,
                    "hafu_raw": hafu,
                    "crs_raw": crs,
                    "vote_raw": vote,
                }
            )
    return records


def init_onsale_table(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=15000")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS jc_onsale_snapshots (
            snapshot_time_bjt TEXT NOT NULL,
            match_id INTEGER NOT NULL,
            business_date TEXT,
            match_num_str TEXT,
            match_date TEXT,
            match_time TEXT,
            league_abbr TEXT,
            league_name TEXT,
            home_team TEXT,
            away_team TEXT,
            home_team_all TEXT,
            away_team_all TEXT,
            sell_status TEXT,
            had_h REAL, had_d REAL, had_a REAL,
            hhad_goal_line TEXT,
            hhad_h REAL, hhad_d REAL, hhad_a REAL,
            ttg_s0 REAL, ttg_s1 REAL, ttg_s2 REAL, ttg_s3 REAL,
            ttg_s4 REAL, ttg_s5 REAL, ttg_s6 REAL, ttg_s7 REAL,
            single_had INTEGER,
            single_hhad INTEGER,
            single_ttg INTEGER,
            single_flags_json TEXT,
            hafu_json TEXT,
            crs_json TEXT,
            vote_json TEXT,
            PRIMARY KEY (snapshot_time_bjt, match_id)
        )
        """
    )
    # 兼容存量库，自动补齐主客队全称列。
    existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(jc_onsale_snapshots)")}
    for col in ("home_team_all", "away_team_all"):
        if col not in existing_cols:
            conn.execute(f"ALTER TABLE jc_onsale_snapshots ADD COLUMN {col} TEXT")
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_jc_onsale_bdate_match
        ON jc_onsale_snapshots (business_date, match_id)
        """
    )
    conn.commit()


def save_onsale_snapshot(
    records: list[dict],
    *,
    db_path: Path = DEFAULT_LOTTERY_DB,
    latest_json_path: Path = DEFAULT_LATEST_JSON,
    snapshot_time_bjt: str,
) -> int:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        init_onsale_table(conn)
        rows = [
            (
                r["snapshot_time_bjt"],
                r["match_id"],
                r["business_date"],
                r["match_num_str"],
                r["match_date"],
                r["match_time"],
                r["league_abbr"],
                r["league_name"],
                r["home_team"],
                r["away_team"],
                r.get("home_team_all", ""),
                r.get("away_team_all", ""),
                r["sell_status"],
                r["had_h"],
                r["had_d"],
                r["had_a"],
                r["hhad_goal_line"],
                r["hhad_h"],
                r["hhad_d"],
                r["hhad_a"],
                r["ttg_s0"],
                r["ttg_s1"],
                r["ttg_s2"],
                r["ttg_s3"],
                r["ttg_s4"],
                r["ttg_s5"],
                r["ttg_s6"],
                r["ttg_s7"],
                r["single_had"],
                r["single_hhad"],
                r["single_ttg"],
                _compact_json(r["single_flags"]),
                _compact_json(r["hafu_raw"]),
                _compact_json(r["crs_raw"]),
                _compact_json(r["vote_raw"]),
            )
            for r in records
        ]
        if rows:
            conn.executemany(
                """
                INSERT OR REPLACE INTO jc_onsale_snapshots (
                    snapshot_time_bjt, match_id, business_date, match_num_str,
                    match_date, match_time, league_abbr, league_name,
                    home_team, away_team, home_team_all, away_team_all, sell_status,
                    had_h, had_d, had_a,
                    hhad_goal_line, hhad_h, hhad_d, hhad_a,
                    ttg_s0, ttg_s1, ttg_s2, ttg_s3, ttg_s4, ttg_s5, ttg_s6, ttg_s7,
                    single_had, single_hhad, single_ttg,
                    single_flags_json, hafu_json, crs_json, vote_json
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                rows,
            )
            conn.commit()
    finally:
        conn.close()

    latest_json_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = latest_json_path.with_name(f"{latest_json_path.name}.{os.getpid()}.tmp")
    out_obj = {
        "snapshot_time_bjt": snapshot_time_bjt,
        "count": len(records),
        "matches": records,
    }
    tmp_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, latest_json_path)
    return len(records)


def fetch_onsale_json(timeout: int = 15) -> dict:
    req = Request(ONSALE_URL, headers=HEADERS)
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description="抓取体彩官网在售竞彩足球实时盘口快照")
    ap.add_argument("--db", type=Path, default=DEFAULT_LOTTERY_DB)
    ap.add_argument("--json-out", type=Path, default=DEFAULT_LATEST_JSON)
    ap.add_argument("--timeout", type=int, default=15)
    ap.add_argument("--best-effort", action="store_true", help="请求失败仅打印告警并返回 0，不阻断主流程")
    args = ap.parse_args()

    try:
        payload = fetch_onsale_json(timeout=args.timeout)
        # 快照时间记在成功响应后，作为该批次实际写入时可核对的本地时间。
        now_bjt = datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S")
        records = parse_onsale_payload(payload, now_bjt)
        saved = save_onsale_snapshot(
            records,
            db_path=args.db,
            latest_json_path=args.json_out,
            snapshot_time_bjt=now_bjt,
        )
        print(f"[sporttery-onsale] {now_bjt} 落库 {saved} 场在售竞彩快照 -> {args.json_out.name}", flush=True)
        return 0
    except Exception as exc:
        print(f"[sporttery-onsale][WARN] 抓取失败（不影响主流程）：{type(exc).__name__}: {exc}", flush=True)
        return 0 if args.best_effort else 1


if __name__ == "__main__":
    raise SystemExit(main())
