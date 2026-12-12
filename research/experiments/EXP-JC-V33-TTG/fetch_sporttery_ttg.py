"""从体彩官网公开 JSON 接口补抓五大联赛总进球(TTG)及半全场/比分/单关历史流水，仅写入隔离库 data/jingcai_lottery.sqlite3。"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[3]
LOTTERY_DB = ROOT / "data/jingcai_lottery.sqlite3"
API_URL = "https://webapi.sporttery.cn/gateway/uniform/football/getFixedBonusV1.qry?clientCode=3001&matchId={match_id}"
BIG5_ABBRS = ("英超", "西甲", "德甲", "意甲", "法甲")
BJT = timezone(timedelta(hours=8))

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


class RequestGate:
    def __init__(self, min_interval: float) -> None:
        self.min_interval = max(0.0, float(min_interval))
        self.lock = threading.Lock()
        self.last_ts = 0.0

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            delay = self.min_interval - (now - self.last_ts)
            if delay > 0:
                time.sleep(delay)
            self.last_ts = time.monotonic()


def init_extra_tables(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=15000")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS jc_ttg_history (
            match_id INTEGER NOT NULL,
            update_time_bjt TEXT NOT NULL,
            seq_idx INTEGER NOT NULL,
            s0 REAL, s1 REAL, s2 REAL, s3 REAL,
            s4 REAL, s5 REAL, s6 REAL, s7 REAL,
            PRIMARY KEY (match_id, seq_idx)
        )
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_jc_ttg_match_time
        ON jc_ttg_history (match_id, update_time_bjt)
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS jc_extra_odds_raw (
            match_id INTEGER PRIMARY KEY,
            ttg_count INTEGER NOT NULL,
            hafu_count INTEGER NOT NULL,
            crs_count INTEGER NOT NULL,
            ttg_list_json TEXT,
            hafu_list_json TEXT,
            crs_list_json TEXT,
            single_list_json TEXT,
            fetched_at TEXT NOT NULL
        )
        """
    )
    conn.commit()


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


def fetch_one(match_id: int, gate: RequestGate, retries: int = 3) -> tuple[int, dict | None, str | None]:
    url = API_URL.format(match_id=match_id)
    last_err = None
    for attempt in range(retries):
        gate.wait()
        try:
            req = Request(url, headers=HEADERS)
            with urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            val = data.get("value") if isinstance(data, dict) else None
            oh = val.get("oddsHistory") if isinstance(val, dict) else None
            if not isinstance(oh, dict):
                return match_id, None, "missing_oddsHistory"
            return match_id, oh, None
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_err = str(exc)
            time.sleep(0.5 * (attempt + 1))
    return match_id, None, last_err


def save_batch(conn: sqlite3.Connection, batch: list[tuple[int, dict]]) -> None:
    now_str = datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S")
    ttg_rows = []
    raw_rows = []
    for match_id, oh in batch:
        ttg_list = oh.get("ttgList") if isinstance(oh.get("ttgList"), list) else []
        hafu_list = oh.get("hafuList") if isinstance(oh.get("hafuList"), list) else []
        crs_list = oh.get("crsList") if isinstance(oh.get("crsList"), list) else []
        single_list = oh.get("singleList") if isinstance(oh.get("singleList"), list) else []

        for idx, item in enumerate(ttg_list):
            if not isinstance(item, dict):
                continue
            ud = str(item.get("updateDate") or "").strip()
            ut = str(item.get("updateTime") or "").strip()
            ts = f"{ud} {ut}".strip()
            ttg_rows.append(
                (
                    match_id,
                    ts,
                    idx,
                    _to_float(item.get("s0")),
                    _to_float(item.get("s1")),
                    _to_float(item.get("s2")),
                    _to_float(item.get("s3")),
                    _to_float(item.get("s4")),
                    _to_float(item.get("s5")),
                    _to_float(item.get("s6")),
                    _to_float(item.get("s7")),
                )
            )

        raw_rows.append(
            (
                match_id,
                len(ttg_list),
                len(hafu_list),
                len(crs_list),
                _compact_json(ttg_list),
                _compact_json(hafu_list),
                _compact_json(crs_list),
                _compact_json(single_list),
                now_str,
            )
        )

    if ttg_rows:
        conn.executemany(
            """
            INSERT OR REPLACE INTO jc_ttg_history
            (match_id, update_time_bjt, seq_idx, s0, s1, s2, s3, s4, s5, s6, s7)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ttg_rows,
        )
    if raw_rows:
        conn.executemany(
            """
            INSERT OR REPLACE INTO jc_extra_odds_raw
            (match_id, ttg_count, hafu_count, crs_count, ttg_list_json, hafu_list_json, crs_list_json, single_list_json, fetched_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            raw_rows,
        )
    conn.commit()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--interval", type=float, default=0.12)
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--limit", type=int, default=0, help="0=全量未抓取五大联赛")
    args = ap.parse_args()

    conn = sqlite3.connect(str(LOTTERY_DB), timeout=30.0)
    init_extra_tables(conn)

    placeholders = ",".join("?" for _ in BIG5_ABBRS)
    pending = [
        int(r[0])
        for r in conn.execute(
            f"""
            SELECT m.match_id
            FROM jc_matches m
            LEFT JOIN jc_extra_odds_raw r ON r.match_id = m.match_id
            WHERE m.league_abbr IN ({placeholders})
              AND r.match_id IS NULL
            ORDER BY m.match_date DESC, m.match_id DESC
            """,
            BIG5_ABBRS,
        ).fetchall()
    ]
    total_big5 = conn.execute(
        f"SELECT COUNT(1) FROM jc_matches WHERE league_abbr IN ({placeholders})",
        BIG5_ABBRS,
    ).fetchone()[0]
    done_before = total_big5 - len(pending)

    if args.limit > 0:
        pending = pending[: args.limit]

    print(
        f"[TTG-FETCH] total_big5={total_big5}, already_done={done_before}, to_fetch={len(pending)}, "
        f"workers={args.workers}, interval={args.interval}s",
        flush=True,
    )
    if not pending:
        print("[TTG-FETCH] nothing pending, exit.", flush=True)
        conn.close()
        return

    gate = RequestGate(args.interval)
    t0 = time.monotonic()
    ok_cnt = 0
    err_cnt = 0
    batch: list[tuple[int, dict]] = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(fetch_one, mid, gate): mid for mid in pending}
        for i, fut in enumerate(as_completed(futs), 1):
            mid, oh, err = fut.result()
            if oh is not None:
                batch.append((mid, oh))
                ok_cnt += 1
            else:
                err_cnt += 1
                if err_cnt <= 10:
                    print(f"[TTG-FETCH][WARN] match_id={mid} err={err}", flush=True)

            if len(batch) >= args.batch_size:
                save_batch(conn, batch)
                batch.clear()

            if i % 200 == 0 or i == len(pending):
                elapsed = time.monotonic() - t0
                rate = i / max(elapsed, 0.1)
                eta = (len(pending) - i) / max(rate, 0.01)
                print(
                    f"[TTG-FETCH] {i}/{len(pending)} (ok={ok_cnt}, err={err_cnt}) "
                    f"elapsed={elapsed:.1f}s rate={rate:.2f}/s eta={eta/60:.1f}min",
                    flush=True,
                )

    if batch:
        save_batch(conn, batch)
        batch.clear()

    total_ttg_rows = conn.execute("SELECT COUNT(1) FROM jc_ttg_history").fetchone()[0]
    total_raw_rows = conn.execute("SELECT COUNT(1) FROM jc_extra_odds_raw").fetchone()[0]
    conn.close()
    print(
        f"[TTG-FETCH] DONE in {time.monotonic() - t0:.1f}s | ok={ok_cnt}, err={err_cnt} | "
        f"db jc_extra_odds_raw={total_raw_rows}, jc_ttg_history={total_ttg_rows}",
        flush=True,
    )


if __name__ == "__main__":
    main()
