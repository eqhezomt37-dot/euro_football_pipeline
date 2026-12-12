"""同步体彩官网传统足彩（胜负彩 14 场 / 任 9）在售期次、截售时间、14 场对阵与开奖奖金。

严格隔离写入 data/jingcai_lottery.sqlite3 与 data/runtime/sporttery_zc_latest.json，
绝不触碰主库 data/europe_football.sqlite3。
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
from typing import Any
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOTTERY_DB = ROOT / "data" / "jingcai_lottery.sqlite3"
DEFAULT_LATEST_JSON = ROOT / "data" / "runtime" / "sporttery_zc_latest.json"
BJT = timezone(timedelta(hours=8))

ONSALE_BASE_URL = (
    "https://webapi.sporttery.cn/gateway/lottery/"
    "getFootBallMatchV1.qry?param=90,0&sellStatus=0&termLimits=10"
)
HIST_LIST_URL = (
    "https://webapi.sporttery.cn/gateway/lottery/"
    "getHistoryPageListV1.qry?gameNo=90&provinceId=0&pageSize={page_size}&isVerify=1&pageNo=1"
)
DRAW_DETAIL_URL = (
    "https://webapi.sporttery.cn/gateway/lottery/"
    "getFootBallDrawInfoByDrawNumV1.qry?isVerify=1&lotteryGameNum=90&lotteryDrawNum={draw_num}"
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


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, (dict, list)):
        return None
    text = str(val).strip().replace(",", "").replace("元", "")
    if not text or text in ("-", "--", "None", "nan", "NaN"):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _to_int(val: Any) -> int | None:
    f = _to_float(val)
    return int(round(f)) if f is not None else None


def _parse_score_goals(score_text: str) -> tuple[int | None, int | None]:
    text = str(score_text or "").strip()
    if ":" not in text:
        return None, None
    left, _, right = text.partition(":")
    return _to_int(left), _to_int(right)


def _fetch_json(url: str, timeout: int = 15) -> dict:
    req = Request(url, headers=HEADERS)
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_onsale_issue(payload: dict, fetched_at_bjt: str) -> dict | None:
    """解析 getFootBallMatchV1.qry 单期在售报文，返回期次头与 14 场对阵。"""
    val = payload.get("value") if isinstance(payload, dict) else None
    if not isinstance(val, dict):
        return None
    sfc = val.get("sfcMatch")
    if not isinstance(sfc, dict):
        return None
    draw_num = str(sfc.get("lotteryDrawNum") or "").strip()
    match_list = sfc.get("matchList")
    if not draw_num or not isinstance(match_list, list) or not match_list:
        return None

    matches: list[dict] = []
    for item in match_list:
        if not isinstance(item, dict):
            continue
        mnum = _to_int(item.get("matchNum"))
        if mnum is None:
            continue
        matches.append(
            {
                "draw_num": draw_num,
                "match_num": mnum,
                "match_name": str(item.get("matchName") or "").strip(),
                "start_time": str(item.get("startTime") or "").strip(),
                "home_team": str(item.get("masterTeamName") or "").strip(),
                "home_team_all": str(item.get("masterTeamAllName") or item.get("masterTeamName") or "").strip(),
                "away_team": str(item.get("guestTeamName") or "").strip(),
                "away_team_all": str(item.get("guestTeamAllName") or item.get("guestTeamName") or "").strip(),
                "ref_h": _to_float(item.get("h")),
                "ref_d": _to_float(item.get("d")),
                "ref_a": _to_float(item.get("a")),
                "infohub_match_id": _to_int(item.get("infohubMatchId")),
            }
        )
    matches.sort(key=lambda x: x["match_num"])
    return {
        "draw_num": draw_num,
        "sale_begin_time": str(sfc.get("lotterySaleBegintime") or sfc.get("lotterySaleBeginTime") or "").strip(),
        "sale_end_time": str(sfc.get("lotterySaleEndtime") or sfc.get("lotterySaleEndTime") or "").strip(),
        "estimate_draw_time": str(sfc.get("estimateDrawTime") or sfc.get("lotteryDrawTime") or "").strip(),
        "sfclist": [str(x).strip() for x in (val.get("sfclist") or []) if str(x).strip()],
        "fetched_at": fetched_at_bjt,
        "matches": matches,
        "raw_json": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
    }


def parse_draw_detail(payload: dict, fetched_at_bjt: str) -> dict | None:
    """解析 getFootBallDrawInfoByDrawNumV1.qry 官方开奖详情（含一等/二等/任 9 奖金）。"""
    val = payload.get("value") if isinstance(payload, dict) else None
    if not isinstance(val, dict):
        return None
    draw_num = str(val.get("lotteryDrawNum") or "").strip()
    if not draw_num:
        return None

    prizes = val.get("prizeLevelList") if isinstance(val.get("prizeLevelList"), list) else []
    sfc_first_cnt = sfc_first_amt = None
    sfc_second_cnt = sfc_second_amt = None
    rj9_cnt = rj9_amt = None
    for p in prizes:
        if not isinstance(p, dict):
            continue
        grp = str(p.get("group") or "").strip()
        lvl = str(p.get("prizeLevel") or "").strip()
        # 仅取基础奖级（awardType == 0 或未标派奖），不把派奖加奖混入基础字段。
        award_type = _to_int(p.get("awardType"))
        if award_type not in (None, 0):
            continue
        cnt = _to_int(p.get("stakeCount"))
        amt = _to_float(p.get("stakeAmount"))
        if grp == "10" or lvl == "一等奖":
            sfc_first_cnt, sfc_first_amt = cnt, amt
        elif grp == "20" or lvl == "二等奖":
            sfc_second_cnt, sfc_second_amt = cnt, amt
        elif grp == "1010" or "任" in lvl:
            rj9_cnt, rj9_amt = cnt, amt

    matches: list[dict] = []
    for item in val.get("matchList") or []:
        if not isinstance(item, dict):
            continue
        mnum = _to_int(item.get("matchNum"))
        if mnum is None:
            continue
        full_score = str(item.get("czScore") or "").strip()
        hg, ag = _parse_score_goals(full_score)
        matches.append(
            {
                "draw_num": draw_num,
                "match_num": mnum,
                "match_name": str(item.get("matchName") or "").strip(),
                "start_time": str(item.get("startTime") or "").strip(),
                "home_team": str(item.get("masterTeamName") or "").strip(),
                "home_team_all": str(item.get("masterTeamAllName") or item.get("masterTeamName") or "").strip(),
                "away_team": str(item.get("guestTeamName") or "").strip(),
                "away_team_all": str(item.get("guestTeamAllName") or item.get("guestTeamName") or "").strip(),
                # 客胜可能是数值 0，不能被空值兜底吞掉。
                "result": str(item["result"]).strip() if item.get("result") is not None else "",
                "half_score": str(item.get("czHalfScore") or "").strip(),
                "full_score": full_score,
                "home_goals": hg,
                "away_goals": ag,
                "infohub_match_id": _to_int(item.get("infohubMatchId")),
            }
        )
    matches.sort(key=lambda x: x["match_num"])
    # 有奖金公告即视为官方已公布派奖金额（一等/二等/任 9 至少一项金额非空且 > 0，或有中奖注数）。
    prizes_published = any(
        (v is not None and v > 0)
        for v in (sfc_first_amt, sfc_second_amt, rj9_amt, sfc_first_cnt, sfc_second_cnt, rj9_cnt)
    )
    return {
        "draw_num": draw_num,
        "draw_time": str(val.get("lotteryDrawTime") or "").strip(),
        "sale_begin_time": str(val.get("lotterySaleBeginTime") or val.get("lotterySaleBegintime") or "").strip(),
        "sale_end_time": str(val.get("lotterySaleEndtime") or val.get("lotterySaleEndTime") or "").strip(),
        "draw_result": str(val.get("lotteryDrawResult") or "").strip(),
        "sfc_sale_amount": _to_float(val.get("totalSaleAmount")),
        "sfc_pool_balance": _to_float(val.get("poolBalanceAfterdraw")),
        "rj9_sale_amount": _to_float(val.get("totalSaleAmountRj")),
        "rj9_pool_balance": _to_float(val.get("poolBalanceAfterdrawRj")),
        "sfc_first_count": sfc_first_cnt,
        "sfc_first_amount": sfc_first_amt,
        "sfc_second_count": sfc_second_cnt,
        "sfc_second_amount": sfc_second_amt,
        "rj9_count": rj9_cnt,
        "rj9_amount": rj9_amt,
        "is_delay": _to_int(val.get("isDelay")) or 0,
        "prize_list_json": json.dumps(prizes, ensure_ascii=False, separators=(",", ":")),
        "raw_json": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        "fetched_at": fetched_at_bjt,
        "prizes_published": prizes_published,
        "matches": matches,
    }


def init_zc_tables(conn: sqlite3.Connection) -> None:
    """初始化隔离库中的传足在售表与开奖表（与既有 zc_issues / zc_issue_matches 字段兼容）。"""
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=15000")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS zc_onsale_issues (
            draw_num TEXT PRIMARY KEY,
            sale_begin_time TEXT,
            sale_end_time TEXT,
            estimate_draw_time TEXT,
            fetched_at TEXT NOT NULL,
            raw_json TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS zc_onsale_matches (
            draw_num TEXT NOT NULL,
            match_num INTEGER NOT NULL,
            match_name TEXT,
            start_time TEXT,
            home_team TEXT,
            home_team_all TEXT,
            away_team TEXT,
            away_team_all TEXT,
            ref_h REAL,
            ref_d REAL,
            ref_a REAL,
            infohub_match_id INTEGER,
            PRIMARY KEY (draw_num, match_num)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS zc_issues (
            draw_num TEXT PRIMARY KEY,
            draw_time TEXT,
            sale_begin_time TEXT,
            sale_end_time TEXT,
            draw_result TEXT,
            sfc_sale_amount REAL,
            sfc_pool_balance REAL,
            rj9_sale_amount REAL,
            rj9_pool_balance REAL,
            sfc_first_count INTEGER,
            sfc_first_amount REAL,
            sfc_second_count INTEGER,
            sfc_second_amount REAL,
            rj9_count INTEGER,
            rj9_amount REAL,
            is_delay INTEGER,
            prize_list_json TEXT,
            raw_json TEXT,
            fetched_at TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS zc_issue_matches (
            draw_num TEXT NOT NULL,
            match_num INTEGER NOT NULL,
            match_name TEXT,
            start_time TEXT,
            home_team TEXT,
            home_team_all TEXT,
            away_team TEXT,
            away_team_all TEXT,
            result TEXT,
            half_score TEXT,
            full_score TEXT,
            home_goals INTEGER,
            away_goals INTEGER,
            infohub_match_id INTEGER,
            PRIMARY KEY (draw_num, match_num)
        )
        """
    )
    conn.commit()


def save_onsale_issues(conn: sqlite3.Connection, issues: list[dict]) -> int:
    init_zc_tables(conn)
    for iss in issues:
        conn.execute(
            """
            INSERT OR REPLACE INTO zc_onsale_issues (
                draw_num, sale_begin_time, sale_end_time, estimate_draw_time, fetched_at, raw_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                iss["draw_num"],
                iss["sale_begin_time"],
                iss["sale_end_time"],
                iss["estimate_draw_time"],
                iss["fetched_at"],
                iss["raw_json"],
            ),
        )
        if iss["matches"]:
            conn.executemany(
                """
                INSERT OR REPLACE INTO zc_onsale_matches (
                    draw_num, match_num, match_name, start_time,
                    home_team, home_team_all, away_team, away_team_all,
                    ref_h, ref_d, ref_a, infohub_match_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        m["draw_num"], m["match_num"], m["match_name"], m["start_time"],
                        m["home_team"], m["home_team_all"], m["away_team"], m["away_team_all"],
                        m["ref_h"], m["ref_d"], m["ref_a"], m["infohub_match_id"],
                    )
                    for m in iss["matches"]
                ],
            )
    conn.commit()
    return len(issues)


def save_draw_details(conn: sqlite3.Connection, details: list[dict]) -> int:
    init_zc_tables(conn)
    for det in details:
        conn.execute(
            """
            INSERT OR REPLACE INTO zc_issues (
                draw_num, draw_time, sale_begin_time, sale_end_time, draw_result,
                sfc_sale_amount, sfc_pool_balance, rj9_sale_amount, rj9_pool_balance,
                sfc_first_count, sfc_first_amount, sfc_second_count, sfc_second_amount,
                rj9_count, rj9_amount, is_delay, prize_list_json, raw_json, fetched_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                det["draw_num"], det["draw_time"], det["sale_begin_time"], det["sale_end_time"],
                det["draw_result"], det["sfc_sale_amount"], det["sfc_pool_balance"],
                det["rj9_sale_amount"], det["rj9_pool_balance"], det["sfc_first_count"],
                det["sfc_first_amount"], det["sfc_second_count"], det["sfc_second_amount"],
                det["rj9_count"], det["rj9_amount"], det["is_delay"], det["prize_list_json"],
                det["raw_json"], det["fetched_at"],
            ),
        )
        if det["matches"]:
            conn.executemany(
                """
                INSERT OR REPLACE INTO zc_issue_matches (
                    draw_num, match_num, match_name, start_time,
                    home_team, home_team_all, away_team, away_team_all,
                    result, half_score, full_score, home_goals, away_goals, infohub_match_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        m["draw_num"], m["match_num"], m["match_name"], m["start_time"],
                        m["home_team"], m["home_team_all"], m["away_team"], m["away_team_all"],
                        m["result"], m["half_score"], m["full_score"], m["home_goals"],
                        m["away_goals"], m["infohub_match_id"],
                    )
                    for m in det["matches"]
                ],
            )
    conn.commit()
    return len(details)


def fetch_onsale_issues(timeout: int = 15, fetched_at_bjt: str | None = None) -> list[dict]:
    """拉取当前全部在售胜负彩/任 9 期次（首页拿 sfclist，再逐期拉满 14 场对阵）。"""
    now_str = fetched_at_bjt or datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S")
    first_payload = _fetch_json(ONSALE_BASE_URL, timeout=timeout)
    first = parse_onsale_issue(first_payload, now_str)
    if first is None:
        return []
    out: dict[str, dict] = {first["draw_num"]: first}
    for dn in first.get("sfclist") or []:
        if dn in out:
            continue
        sub_url = f"{ONSALE_BASE_URL}&lotteryDrawNum={dn}"
        try:
            sub = parse_onsale_issue(_fetch_json(sub_url, timeout=timeout), now_str)
            if sub is not None:
                out[sub["draw_num"]] = sub
        except Exception as exc:
            print(f"[sporttery-zc][WARN] 拉取在售期次 {dn} 失败：{type(exc).__name__}: {exc}", flush=True)
    return [out[k] for k in sorted(out.keys())]


def fetch_recent_draws(
    *,
    recent_limit: int = 5,
    extra_draw_nums: list[str] | None = None,
    timeout: int = 15,
    fetched_at_bjt: str | None = None,
) -> list[dict]:
    """拉取近期已开奖与指定期号的官方开奖详情（含一等/二等/任 9 奖金）。"""
    now_str = fetched_at_bjt or datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S")
    target_nums: list[str] = []
    if recent_limit > 0:
        hist_payload = _fetch_json(HIST_LIST_URL.format(page_size=recent_limit), timeout=timeout)
        lst = ((hist_payload.get("value") or {}).get("list") or []) if isinstance(hist_payload, dict) else []
        for item in lst:
            dn = str((item or {}).get("lotteryDrawNum") or "").strip()
            if dn and dn not in target_nums:
                target_nums.append(dn)
    for dn in extra_draw_nums or []:
        clean = str(dn).strip()
        if clean and clean not in target_nums:
            target_nums.append(clean)

    details: list[dict] = []
    for dn in target_nums:
        try:
            det = parse_draw_detail(_fetch_json(DRAW_DETAIL_URL.format(draw_num=dn), timeout=timeout), now_str)
            if det is not None:
                details.append(det)
        except Exception as exc:
            print(f"[sporttery-zc][WARN] 拉取开奖期次 {dn} 失败：{type(exc).__name__}: {exc}", flush=True)
    return details


def write_latest_summary(
    path: Path,
    *,
    fetched_at_bjt: str,
    onsale: list[dict],
    draws: list[dict],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "fetched_at_bjt": fetched_at_bjt,
        "onsale_issues": [
            {
                "draw_num": iss["draw_num"],
                "sale_begin_time": iss["sale_begin_time"],
                "sale_end_time": iss["sale_end_time"],
                "estimate_draw_time": iss["estimate_draw_time"],
                "match_count": len(iss["matches"]),
                "matches": iss["matches"],
            }
            for iss in onsale
        ],
        "recent_draws": [
            {
                "draw_num": det["draw_num"],
                "draw_time": det["draw_time"],
                "sale_end_time": det["sale_end_time"],
                "draw_result": det["draw_result"],
                "sfc_first_count": det["sfc_first_count"],
                "sfc_first_amount": det["sfc_first_amount"],
                "sfc_second_count": det["sfc_second_count"],
                "sfc_second_amount": det["sfc_second_amount"],
                "rj9_count": det["rj9_count"],
                "rj9_amount": det["rj9_amount"],
                "prizes_published": det["prizes_published"],
            }
            for det in draws
        ],
    }
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="抓取体彩官网传统足彩在售期次与开奖奖金")
    ap.add_argument("--mode", choices=("all", "onsale", "draws"), default="all")
    ap.add_argument("--recent-draws", type=int, default=5, help="同步最近几期官方开奖详情")
    ap.add_argument("--draw-nums", type=str, default="", help="额外指定需核查开奖的期号，逗号分隔")
    ap.add_argument("--db", type=Path, default=DEFAULT_LOTTERY_DB)
    ap.add_argument("--json-out", type=Path, default=DEFAULT_LATEST_JSON)
    ap.add_argument("--timeout", type=int, default=15)
    ap.add_argument("--best-effort", action="store_true", help="抓取失败仅告警并返回 0，不阻断主流程")
    args = ap.parse_args(argv)

    now_bjt = datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S")
    extra_nums = [x.strip() for x in args.draw_nums.split(",") if x.strip()]
    try:
        onsale = fetch_onsale_issues(timeout=args.timeout, fetched_at_bjt=now_bjt) if args.mode in ("all", "onsale") else []
        draws = (
            fetch_recent_draws(
                recent_limit=args.recent_draws,
                extra_draw_nums=extra_nums,
                timeout=args.timeout,
                fetched_at_bjt=now_bjt,
            )
            if args.mode in ("all", "draws")
            else []
        )
        args.db.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(args.db), timeout=30.0)
        try:
            if onsale:
                save_onsale_issues(conn, onsale)
            if draws:
                save_draw_details(conn, draws)
        finally:
            conn.close()
        write_latest_summary(args.json_out, fetched_at_bjt=now_bjt, onsale=onsale, draws=draws)
        print(
            f"[sporttery-zc] {now_bjt} 同步在售 {len(onsale)} 期、开奖 {len(draws)} 期 -> {args.json_out.name}",
            flush=True,
        )
        return 0
    except Exception as exc:
        print(f"[sporttery-zc][WARN] 抓取失败（不影响主流程）：{type(exc).__name__}: {exc}", flush=True)
        return 0 if args.best_effort else 1


if __name__ == "__main__":
    raise SystemExit(main())
