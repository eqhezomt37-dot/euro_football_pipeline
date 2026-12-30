"""云端值班调度骨架：只读规划赛程，按销售日执行早盘、临场与备份任务。"""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import contextmanager
from datetime import date, datetime, time, timedelta, timezone
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
import json
import os
from pathlib import Path
import smtplib
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
import time as clock

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.common import build_subprocess_env, load_env_vars, open_readonly_db
from core.picks_common import parse_utc as _parse_utc


ROOT = Path(__file__).resolve().parents[2]
BJT = timezone(timedelta(hours=8))
BIG5 = {"英超", "西甲", "意甲", "德甲", "法甲"}
DEFAULT_DB = ROOT / "data" / "europe_football.sqlite3"
DEFAULT_LOTTERY_DB = ROOT / "data" / "jingcai_lottery.sqlite3"
DEFAULT_STATE = ROOT / "data" / "runtime" / "cloud_scheduler_state.json"
DEFAULT_BACKUPS = ROOT / "data" / "backups"


def load_env() -> None:
    """读取项目 .env 中 CLOUD_/ALERT_ 配置，已有系统环境变量优先。"""
    load_env_vars(prefixes=("CLOUD_", "ALERT_"), env_file=ROOT / ".env")


def send_alert_email(subject: str, body: str) -> bool:
    """通过 SMTP SSL 发送告警邮件；未配置关键环境变量时静默跳过，发信失败不抛出异常。"""
    smtp_user = os.getenv("ALERT_SMTP_USER", "").strip()
    smtp_pass = os.getenv("ALERT_SMTP_PASS", "").strip()
    recipients = [addr.strip() for addr in os.getenv("ALERT_EMAIL_TO", smtp_user).split(",") if addr.strip()]
    if not (smtp_user and smtp_pass and recipients):
        return False
    try:
        smtp_host = os.getenv("ALERT_SMTP_HOST", "smtp.qq.com").strip() or "smtp.qq.com"
        smtp_port = int(os.getenv("ALERT_SMTP_PORT", "465"))
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = smtp_user
        msg["To"] = ", ".join(recipients)
        msg["Date"] = formatdate(localtime=True)
        msg["Message-ID"] = make_msgid(domain=smtp_user.split("@")[-1] if "@" in smtp_user else None)
        msg.set_content(body)
        with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=10) as client:
            client.login(smtp_user, smtp_pass)
            client.send_message(msg)
        return True
    except Exception as exc:
        print(f"[告警邮件发送失败] {type(exc).__name__}: {exc}", file=sys.stderr)
        return False


def sales_date(now: datetime) -> date:
    """销售日从北京时间当日 12:00 开始；中午前归入前一销售日。"""
    local = now.astimezone(BJT)
    return local.date() if local.time() >= time(12) else local.date() - timedelta(days=1)


def parse_utc(value: str) -> datetime:
    """解析 ISO UTC 时间文本并统一转换为北京时间（BJT）datetime。"""
    parsed = _parse_utc(value, tz=BJT, strict=True)
    if parsed is None:
        raise ValueError("空时间文本无法解析")
    return parsed


def load_fixtures(db_path: Path, target_day: date, *, start_at: time = time(19)) -> list[dict]:
    """只读读取指定窗口的五大赛程；生产临场入口显式从销售日 12:00 起算。"""
    start = datetime.combine(target_day, start_at, BJT)
    end = datetime.combine(target_day + timedelta(days=1), time(12), BJT)
    conn = open_readonly_db(db_path)
    try:
        rows = conn.execute(
            "SELECT league, fixture_id, kickoff_utc, home_team, away_team "
            "FROM upcoming_fixtures"
        ).fetchall()
    finally:
        conn.close()
    fixtures = []
    for league, fixture_id, kickoff, home, away in rows:
        if league not in BIG5:
            continue
        kickoff_bj = parse_utc(kickoff)
        if start <= kickoff_bj < end:
            fixtures.append({
                "league": league, "fixture_id": str(fixture_id),
                "kickoff": kickoff_bj, "home": home, "away": away,
            })
    return sorted(fixtures, key=lambda item: (item["kickoff"], item["fixture_id"]))


def zc_deadline(sale_end: datetime) -> datetime:
    """客户看到的定稿时间固定为截售前 3 小时，调度另留 5 分钟计算。"""
    return sale_end - timedelta(hours=3)


def _valid_zc_frozen(path: Path, draw_num: str) -> bool:
    """只认可期号匹配且结构完整的已冻结传足结果，供定稿后发布重用。"""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        isinstance(doc, dict)
        and str(doc.get("draw_num") or "") == draw_num
        and doc.get("status") in {"recommended", "skipped_chaotic", "off_season"}
        and isinstance(doc.get("matches"), list)
        and len(doc["matches"]) == 14
    )


def _has_pending_live_publish(target_day: date, job: dict) -> bool:
    """只有待发波次与当前任务开球时刻吻合时，才允许过期后安全重发快照。"""
    path = ROOT / "output" / "studio_feed" / "snapshots" / f"run_status_{target_day}.json"
    try:
        live = json.loads(path.read_text(encoding="utf-8")).get("live", {})
        pending = parse_utc(live.get("pending_publish_wave", "")) if live.get("pending_publish") else None
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return False
    return pending is not None and any(item.get("kickoff") == pending for item in job.get("fixtures", []))


# 全部板块按开球时间对齐四个查分节点；错过多档只补最近一档。
SCORE_MINUTES = (150, 180, 210, 240)


def score_slot(kickoff: datetime, now: datetime) -> datetime | None:
    minute = now.replace(second=0, microsecond=0)
    if minute > kickoff + timedelta(minutes=SCORE_MINUTES[-1]):
        return None
    for offset in reversed(SCORE_MINUTES):
        at = kickoff + timedelta(minutes=offset)
        if at <= minute:
            return at
    return None


def zc_score_due(match: dict, now: datetime) -> bool:
    """有 ID 缺开球时间时先补赛程；常规查分与五大共用时点。"""
    if match.get("result") or not match.get("fixture_id"):
        return False
    last = parse_utc(match["checked_at_bjt"]) if match.get("checked_at_bjt") else None
    if not match.get("kickoff_bjt"):
        return not last or now - last >= timedelta(minutes=30)
    kickoff = parse_utc(match["kickoff_bjt"])
    slot = score_slot(kickoff, now)
    if slot:
        return not last or last < slot
    # 当日 08:00 只为已超出常规窗口的未结场次兜底一次。
    morning = now.astimezone(BJT).replace(hour=8, minute=0, second=0, microsecond=0)
    return (morning <= now < morning + timedelta(hours=1)
            and kickoff + timedelta(hours=4) < morning and (not last or last < morning))


def zc_score_job(snapshots: Path, now: datetime) -> dict | None:
    # 按已定稿的跨日赛程独立触发，不依赖五大波次，也不补跑错过的每个时间点。
    for path in sorted(snapshots.glob("zc_issue_*.json"))[-5:]:
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            # 单期损坏不阻断当天早盘和临场。
            continue
        if doc.get("status") == "off_season":
            continue
        if any(zc_score_due(m, now) for m in doc.get("matches", [])):
            return {"kind": "zc_score", "job_key": f"zc_score:{now:%Y%m%d%H%M}",
                    "at": now, "fixtures": []}
    return None


def _load_zc_onsale_for_sales_day(lottery_db: Path, target_day: date) -> list[dict]:
    """只读读取隔离体彩库中计算启动时间落在目标销售日内的传足在售期次。"""
    if not lottery_db.is_file():
        return []
    start = datetime.combine(target_day, time(12), BJT)
    end = datetime.combine(target_day + timedelta(days=1), time(12), BJT)
    conn = open_readonly_db(lottery_db)
    try:
        rows = conn.execute(
            "SELECT draw_num, sale_end_time FROM zc_onsale_issues WHERE sale_end_time IS NOT NULL"
        ).fetchall()
    finally:
        conn.close()
    out = []
    for dn, se_raw in rows:
        try:
            se_dt = datetime.strptime(str(se_raw)[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=BJT)
        except ValueError:
            continue
        if start <= zc_deadline(se_dt) - timedelta(minutes=5) < end:
            out.append({"draw_num": str(dn), "sale_end_bjt": se_dt})
    return sorted(out, key=lambda x: (x["sale_end_bjt"], x["draw_num"]))


def _has_pending_zc_draws(lottery_db: Path, target_day: date) -> bool:
    """只读检查是否存在已截售但尚未公布官方奖金（任 9 / 胜负彩）的近期传足期次。"""
    if not lottery_db.is_file():
        return False
    lookback = (target_day - timedelta(days=4)).isoformat()
    cutoff = datetime.combine(target_day + timedelta(days=1), time(10), BJT).strftime("%Y-%m-%d %H:%M:%S")
    conn = open_readonly_db(lottery_db)
    try:
        onsale_nums = {
            str(r[0])
            for r in conn.execute(
                "SELECT draw_num FROM zc_onsale_issues WHERE sale_end_time >= ? AND sale_end_time <= ?",
                (lookback, cutoff),
            ).fetchall()
        }
        if not onsale_nums:
            return False
        ph = ",".join("?" for _ in onsale_nums)
        settled_nums = {
            str(r[0])
            for r in conn.execute(
                f"SELECT draw_num FROM zc_issues WHERE draw_num IN ({ph}) "
                f"AND rj9_amount IS NOT NULL AND sfc_first_amount IS NOT NULL AND sfc_second_amount IS NOT NULL",
                list(onsale_nums),
            ).fetchall()
        }
        return bool(onsale_nums - settled_nums)
    finally:
        conn.close()


def _wave_has_unfinished_fixtures(db_path: Path, fixture_ids: list[str]) -> bool:
    """只读检查指定波次是否仍有未拿到终场比分（90 分钟）的场次。"""
    if not fixture_ids:
        return False
    conn = open_readonly_db(db_path)
    try:
        ph = ",".join("?" for _ in fixture_ids)
        done = {
            str(r[0])
            for r in conn.execute(
                f"SELECT fixture_id FROM fixtures WHERE fixture_id IN ({ph}) "
                f"AND home_goals IS NOT NULL AND away_goals IS NOT NULL",
                fixture_ids,
            ).fetchall()
        }
        return len(done) < len(set(fixture_ids))
    finally:
        conn.close()


def build_plan(
    db_path: Path,
    target_day: date,
    wave_minutes: int = 0,
    *,
    start_at: time = time(19),
    lottery_db: Path | None = None,
    query_errors: list[str] | None = None,
) -> list[dict]:
    """按开球间隔聚合临场波次，加入早盘、波次动态结算、传足排程和 08:00 绝对低峰维护。"""
    def note_error(source, exc):
        text = f"[排程 UNKNOWN] {source}: {type(exc).__name__}: {exc}"
        print(text, file=sys.stderr)
        if query_errors is not None:
            query_errors.append(text)

    try:
        fixtures = load_fixtures(db_path, target_day, start_at=start_at)
    except (sqlite3.Error, OSError) as exc:
        if query_errors is None:
            raise
        note_error("upcoming_fixtures", exc)
        fixtures = None  # 缺赛程不启动新的主线预测；独立的体彩和维护排程仍可继续。
    lot_db = lottery_db if lottery_db is not None else Path(os.getenv("CLOUD_LOTTERY_DB_PATH", str(DEFAULT_LOTTERY_DB)))
    # 每日 12:05 全量巡检，14:05 与 18:05 做轻量补扫。
    zc_scan_times = (time(12, 5), time(14, 5), time(18, 5))
    # 早盘提前 5 分钟于 18:55 启动，保障 19:00 整点前出单；赛程窗口与对外文案仍锚定 19:00。
    early = datetime.combine(target_day, time(18, 55), BJT)
    plan = [{
        "job_key": (f"zc_scan:{target_day}" if index == 0 else f"zc_scan:{target_day}:{at:%H%M}"),
        "kind": "zc_scan", "at": datetime.combine(target_day, at, BJT), "fixtures": [],
    } for index, at in enumerate(zc_scan_times)]
    pending_early = False
    if fixtures is None:
        snapshots = ROOT / "output" / "studio_feed" / "snapshots"
        marker = state_read(snapshots / f"run_status_{target_day}.json").get("early") or {}
        pending_early = marker.get("pending_publish") is True and (snapshots / f"early_{target_day}.csv").is_file()
    if fixtures is not None or pending_early:
        plan.append({"job_key": f"early:{target_day}", "kind": "early", "at": early, "fixtures": [],
                     "early_roster": None if fixtures is None else [f["fixture_id"] for f in fixtures
                        if f["kickoff"]>early+timedelta(minutes=5)]})
    # 同时到期先跑耗时较短的传足，随后早盘复用同一销售日。
    try:
        onsale = _load_zc_onsale_for_sales_day(lot_db, target_day)
    except (sqlite3.Error, OSError) as exc:
        note_error("zc_onsale_issues", exc)
        onsale = []
    for zc_iss in onsale:
        trigger_at = zc_deadline(zc_iss["sale_end_bjt"]) - timedelta(minutes=5)
        plan.append({
            "job_key": f"zc_predict:{target_day}:{zc_iss['draw_num']}",
            "kind": "zc_predict",
            "at": trigger_at, "expires_at": zc_iss["sale_end_bjt"],
            "draw_num": zc_iss["draw_num"],
            "sale_end_bjt": zc_iss["sale_end_bjt"].isoformat(timespec="minutes"),
            "fixtures": [],
        })
    waves: list[list[dict]] = []
    for fixture in fixtures or ():
        if not waves or fixture["kickoff"] - waves[-1][-1]["kickoff"] > timedelta(minutes=wave_minutes):
            waves.append([fixture])
        else:
            waves[-1].append(fixture)
    for wave in waves:
        kickoff = wave[0]["kickoff"]
        plan.append({
            "job_key": f"live:{target_day}:{kickoff.isoformat()}",
            "kind": "live", "at": kickoff - timedelta(minutes=20), "expires_at": kickoff, "fixtures": wave,
        })
        # 每波开球满 2.5 小时自动动态结算；未完赛在 run_job 内按 30 分钟冷却自动补查至 +4.0h。
        plan.append({
            "job_key": f"settle_wave:{target_day}:{kickoff.isoformat()}",
            "kind": "settle_wave",
            "at": kickoff + timedelta(minutes=SCORE_MINUTES[0]),
            "fixtures": wave,
        })
    if fixtures:
        last_fixture = fixtures[-1]
        plan.append({
            "job_key": f"settle:{target_day}", "kind": "settle",
            "at": last_fixture["kickoff"] + timedelta(hours=3), "fixtures": [last_fixture],
        })
    # 绝对低峰维护由 04:00 迁至次日 08:00，覆盖冬令时 04:00 晚场 150 分钟完赛冲刷线且避开深夜临场。
    backup_at = datetime.combine(target_day + timedelta(days=1), time(8), BJT)
    plan.append({"job_key": f"backup:{target_day}", "kind": "backup", "at": backup_at, "fixtures": []})
    # 若有已截售但未出官方奖金的传足期次，次日 10:00 / 11:00 轮询官方开奖公告回填奖级与金额。
    try:
        pending = _has_pending_zc_draws(lot_db, target_day)
    except (sqlite3.Error, OSError) as exc:
        note_error("zc_prize", exc)
        pending = None
    if pending:
        for hh in (10, 11):
            poll_at = datetime.combine(target_day + timedelta(days=1), time(hh, 0), BJT)
            plan.append({
                "job_key": f"zc_prize:{target_day}:{hh:02d}",
                "kind": "zc_prize",
                "at": poll_at,
                "fixtures": [],
            })
    return sorted(plan, key=lambda item: (item["at"], item["kind"] != "zc_predict", item["kind"]))


def schedule_overview(db_path: Path, target_day: date, now: datetime | None = None,
                      *, start_at: time = time(12)) -> dict:
    """只读汇总销售日早盘和临场波次，不存在的可选库沿用旧展示；已存在但查询失败不能报告合法空日。"""
    now = now or datetime.now(BJT)
    overview = {
        "sales_date": target_day.isoformat(),
        "fixture_count": 0,
        "early_at_bjt": datetime.combine(target_day, time(19), BJT).isoformat(timespec="seconds"),
        "live_waves_total": 0,
        "live_waves_past": 0,
        "live_waves": [],
    }
    if not db_path.is_file():
        return overview
    try:
        waves = [job for job in build_plan(db_path, target_day, start_at=start_at) if job["kind"] == "live"]
    except (OSError, sqlite3.Error, ValueError) as exc:
        return {**overview, "fixture_count": None, "live_waves_total": None, "live_waves_past": None,
                "status": "UNKNOWN", "error": str(exc)}
    overview["live_waves_total"] = len(waves)
    overview["live_waves_past"] = sum(job["at"] <= now for job in waves)
    overview["fixture_count"] = sum(len(job["fixtures"]) for job in waves)
    overview["live_waves"] = [
        {
            "at_bjt": job["at"].isoformat(timespec="seconds"),
            "kickoff_bjt": job["fixtures"][0]["kickoff"].isoformat(timespec="seconds"),
            "fixture_count": len(job["fixtures"]),
            "leagues": sorted({fixture["league"] for fixture in job["fixtures"]}),
            "sample_matchup": f"{job['fixtures'][0]['home']} vs {job['fixtures'][0]['away']}",
        }
        for job in waves
    ]
    return overview


def state_read(path: Path) -> dict:
    if not path.is_file():
        return {"jobs": {}}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"jobs": {}}


def state_write(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def early_addons_job(snapshots: Path, target_day: date, now: datetime) -> dict | None:
    """主线成功后，只为可恢复的扩展失败创建独立任务；缺数据与超限不重试。"""
    run_status = state_read(snapshots / f"run_status_{target_day}.json")
    addons_status = state_read(snapshots / f"addons_status_{target_day}.json")
    if run_status.get("early", {}).get("status") != "success":
        return None
    status = addons_status.get("status")
    if status == "partial":
        # 汇总 attempts 是两线最大值；只有失败侧自己的剩余额度才决定能否恢复。
        for lane in ("ww", "jc"):
            mark = state_read(snapshots / f"addons_{lane}_status_{target_day}.json")
            if mark.get("status") in ("failed", "running") and int(mark.get("attempts", 0)) < 3:
                return {"job_key": f"early_addons:{target_day}:compute:{lane}", "kind": "early_addons",
                        "at": now, "fixtures": []}
        return None
    retry_count = (int(addons_status.get("publish_attempts", 0)) if status == "pending_publish"
                   else int(addons_status.get("attempts", 0)))
    if status not in ("failed", "pending_publish") or retry_count >= 3:
        return None
    phase = "publish" if status == "pending_publish" else "compute"
    return {"job_key": f"early_addons:{target_day}:{phase}", "kind": "early_addons",
            "at": now, "fixtures": []}


@contextmanager
def file_lock(path: Path):
    """用独占创建加锁；按令牌校验锁归属，避免清理其他进程新建的锁。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    token = f"{os.getpid()} {clock.time()} {os.urandom(16).hex()}"
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.write(fd, token.encode("ascii"))
            os.close(fd)
            break
        except FileExistsError:
            try:
                old_stat = path.stat()
                if clock.time() - old_stat.st_mtime <= 6 * 3600:
                    yield False
                    return
                # 仅清理仍是刚检查过的陈旧锁，避免误删已替换的新锁。
                current_stat = path.stat()
                if (old_stat.st_ino, old_stat.st_mtime_ns) == (current_stat.st_ino, current_stat.st_mtime_ns):
                    path.unlink()
            except FileNotFoundError:
                continue
    else:
        yield False
        return
    try:
        yield True
    finally:
        try:
            if path.read_text(encoding="ascii") == token:
                path.unlink()
        except FileNotFoundError:
            pass


def backup_database(db_path: Path, backup_dir: Path, keep_days: int = 7, today: date | None = None) -> Path:
    """通过 SQLite 在线备份接口复制数据库，并清除超过保留期的本函数备份。"""
    today = today or datetime.now(BJT).date()
    backup_dir.mkdir(parents=True, exist_ok=True)
    destination = backup_dir / f"europe_football_{today.isoformat()}.sqlite3"
    source = open_readonly_db(db_path)
    target = sqlite3.connect(destination)
    try:
        source.backup(target)
    finally:
        target.close()
        source.close()
    cutoff = today - timedelta(days=keep_days - 1)
    for old in backup_dir.glob("europe_football_????-??-??.sqlite3"):
        try:
            backup_day = date.fromisoformat(old.stem.removeprefix("europe_football_"))
        except ValueError:
            continue
        if backup_day < cutoff:
            old.unlink()
    return destination


def command_for(kind: str, target_day: date, job: dict) -> list[str]:
    fixtures = job.get("fixtures", [])
    day_text = target_day.isoformat()
    if kind == "early_addons":
        # 固定走本地 early 恢复入口，由其只计算或重发扩展，不接受可改成主预测的覆盖命令。
        return [sys.executable, "-B", "code/app/local_auto_refresh.py",
                "--once", "--slot", "early", "--date", day_text]
    values = {
        "{sales_date}": day_text,
        "{kickoff_bj}": fixtures[0]["kickoff"].isoformat() if fixtures else "",
        "{fixture_ids}": ",".join(item["fixture_id"] for item in fixtures),
    }
    # 默认临场走统一刷新入口，确保采集、临场合同、私有时间台账与发布重发机制完整执行。
    specs = {
        "early": ("CLOUD_PREDICT_COMMAND", ("{sales_date}",), [
            sys.executable, "-B", "code/app/local_auto_refresh.py",
            "--once", "--slot", "early", "--date", day_text,
        ]),
        "live": ("CLOUD_LIVE_COMMAND", ("{sales_date}", "{kickoff_bj}", "{fixture_ids}"), [
            sys.executable, "-B", "code/app/local_auto_refresh.py",
            "--once", "--slot", "live", "--date", day_text,
        ]),
        "settle": ("CLOUD_SETTLE_COMMAND", ("{sales_date}", "{kickoff_bj}", "{fixture_ids}"), [
            sys.executable, "-B", "code/app/local_auto_refresh.py",
            "--once", "--slot", "settle", "--date", day_text,
        ]),
        "settle_wave": ("CLOUD_SETTLE_COMMAND", ("{sales_date}", "{kickoff_bj}", "{fixture_ids}"), [
            sys.executable, "-B", "code/app/local_auto_refresh.py",
            "--once", "--slot", "settle", "--date", day_text,
        ]),
        "zc_scan": ("CLOUD_ZC_SCAN_COMMAND", ("{sales_date}",), [
            sys.executable, "-B", "code/app/local_auto_refresh.py",
            "--once", "--slot", "zc_scan", "--date", day_text,
        ]),
        "zc_score": ("CLOUD_ZC_SCORE_COMMAND", ("{sales_date}",), [
            sys.executable, "-B", "code/app/local_auto_refresh.py",
            "--once", "--slot", "zc_score", "--date", day_text,
        ]),
        "zc_predict": ("CLOUD_ZC_PREDICT_COMMAND", ("{sales_date}",), [
            sys.executable, "-B", "code/app/local_auto_refresh.py",
            "--once", "--slot", "zc", "--date", day_text,
            *(["--draw-num", str(job["draw_num"])] if job.get("draw_num") else []),
        ]),
        "zc_prize": ("CLOUD_ZC_PRIZE_COMMAND", ("{sales_date}",), [
            sys.executable, "-B", "code/app/local_auto_refresh.py",
            "--once", "--slot", "zc_prize", "--date", day_text,
        ]),
    }
    if kind not in specs:
        raise ValueError(f"未知任务类型：{kind}")
    env_name, keys, default_cmd = specs[kind]
    override = os.getenv(env_name)
    if not override:
        return default_cmd
    command = json.loads(override)
    if not isinstance(command, list) or not command:
        raise ValueError(f"{env_name} 必须是非空 JSON 字符串数组")
    rendered = []
    for part in command:
        text = str(part)
        for token in keys:
            text = text.replace(token, values[token])
        rendered.append(text)
    return rendered


def _refresh_fifa(now):
    """仅用于 08:00 维护台账；显式开启，可选 JSON argv 必须将完整 CSV 写到 {output}。"""
    if os.getenv("CLOUD_FIFA_SYNC", "").strip().lower() not in ("1", "true", "yes"):
        return None
    from app.check_freshness import FIFA_TABLE, check_fifa_freshness

    target = ROOT / FIFA_TABLE
    previous_keys, next_keys = set(), set()
    current = check_fifa_freshness(ROOT, now_utc=now, _keys=previous_keys)
    raw = os.getenv("CLOUD_FIFA_SYNC_COMMAND", "").strip()
    if not raw and not os.getenv("CLOUD_FIFA_SYNC_SOURCE", "").strip():
        return {**current, "action": "health_only"}
    try:
        # 默认关闭；显式提供完整导出源时才内置搬运。保留已有部署的自定义生成命令。
        argv = (json.loads(raw) if raw else [
            sys.executable, "-B", str(Path(__file__).resolve().parents[1] / "ingest" / "stage_fifa_csv.py"),
            "{output}",
        ])
        if (not isinstance(argv, list) or not argv or not all(isinstance(x, str) and x for x in argv)
                or "{output}" not in argv[1:]):
            raise ValueError('CLOUD_FIFA_SYNC_COMMAND 必须是含独立 "{output}" 参数的 JSON argv')
        # 同目录的临时产物通过全部检查后才替换；一次有界尝试，下个维护周期可安全再试。
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".fifa-", dir=target.parent) as temp:
            stage = Path(temp) / target.name
            subprocess.run([str(stage) if x == "{output}" else x for x in argv], cwd=ROOT,
                           env=build_subprocess_env(), check=True, timeout=60, shell=False)
            if stage.is_symlink() or not stage.is_file():
                raise ValueError("生成器未写入普通临时 CSV")
            checked = check_fifa_freshness(ROOT, csv_path=stage, now_utc=now, _keys=next_keys)
            if checked["status"] != "OK":
                return {**checked, "action": "kept_previous", "previous_status": current["status"]}
            if not previous_keys <= next_keys:
                raise ValueError("同步表遗漏已归档的球队/窗口，未替换历史资产")
            if target.exists():
                stage.chmod(target.stat().st_mode & 0o777)
            os.replace(stage, target)
        return {**checked, "action": "replaced"}
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        detail = type(exc).__name__ if isinstance(exc, subprocess.SubprocessError) else str(exc)
        return {**current, "status": "STALE" if current["status"] == "STALE" else "UNKNOWN",
                "reason": f"FIFA 同步未换代：{detail}", "action": "kept_previous",
                "previous_status": current["status"]}


def _refresh_upstream_context_tables() -> dict:
    """重试执行 6 项低峰上游任务，并返回逐项状态供备份台账和邮件汇总。"""
    labels = ("ESPN上下文", "PitchAPI进阶裁判", "Football-Data赛果犯规", "ClubElo俱乐部评分",
              "V3检查点增量推进", "V3上下文缓存预热")
    if os.getenv("CLOUD_SYNC_UPSTREAM", "1").strip().lower() in ("0", "false", "no"):
        return {label: {"status": "skipped", "attempts": 0, "error": "上游同步已关闭"} for label in labels}
    timeout_sec = int(os.getenv("CLOUD_UPSTREAM_TIMEOUT_SEC", "180"))
    retries = max(1, int(os.getenv("CLOUD_UPSTREAM_MAX_RETRIES", "2")))
    delay = max(0, float(os.getenv("CLOUD_UPSTREAM_RETRY_DELAY_SEC", "5")))
    sub_env = build_subprocess_env()
    results = {}

    def run_item(label, command, timeout):
        error = ""
        for attempt in range(1, retries + 1):
            try:
                subprocess.run(command, cwd=ROOT, env=sub_env, check=True, timeout=timeout)
                print(f"[upstream] {label} 完成（尝试 {attempt}/{retries}）", flush=True)
                return {"status": "success", "attempts": attempt, "error": None}
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"[:500]
                if attempt < retries:
                    clock.sleep(delay)
        print(f"[upstream] {label} 最终失败：{error}", flush=True)
        return {"status": "failed", "attempts": retries, "error": error}

    scripts = (
        ("ESPN上下文", [sys.executable, "-B", "code/ingest/sync_espn_context.py"]),
        ("PitchAPI进阶裁判", [sys.executable, "-B", "code/ingest/sync_pitch_fixtures_and_officials.py"]),
        ("Football-Data赛果犯规", [sys.executable, "-B", "code/ingest/sync_football_data_history.py", "--current-only"]),
        ("ClubElo俱乐部评分", [sys.executable, "-B", "code/ingest/sync_clubelo.py", "--today"]),
    )
    for label, command in scripts:
        results[label] = run_item(label, command, timeout_sec)

    ckpt = ROOT / "model" / "artifacts" / "cache" / "builder_ckpt" / "big5_v3_dataset_state.joblib"
    if not ckpt.is_file():
        results["V3检查点增量推进"] = {"status": "skipped", "attempts": 0, "error": "检查点文件不存在"}
        results["V3上下文缓存预热"] = {"status": "skipped", "attempts": 0, "error": "检查点文件不存在"}
        return results
    ckpt_command = [sys.executable, "-B", "model/features/build_big5_v2.py", "--feature-version", "v3",
                    "--kappa-profile", "poisson", "--ckpt-path", str(ckpt), "--incremental", "--ckpt-only"]
    ckpt_timeout = int(os.getenv("CLOUD_CKPT_TIMEOUT_SEC", "300"))
    results["V3检查点增量推进"] = run_item("V3检查点增量推进", ckpt_command, ckpt_timeout)
    db_file = Path(os.getenv("CLOUD_DB_PATH") or (ROOT / "data" / "europe_football.sqlite3"))
    if not db_file.is_file():
        results["V3上下文缓存预热"] = {"status": "skipped", "attempts": 0, "error": "主库文件不存在"}
    else:
        cache_command = [sys.executable, "-B", "-c",
                         "import sys; from pathlib import Path; r=Path.cwd(); sys.path[:0]=[str(r),str(r/'code')]; "
                         "from model.features.v2_prematch import refresh_context_state_cache; "
                         "refresh_context_state_cache(sys.argv[1],sys.argv[2])", str(db_file), str(ckpt)]
        results["V3上下文缓存预热"] = run_item("V3上下文缓存预热", cache_command, ckpt_timeout)
    return results


def _sync_sporttery_onsale_snapshot() -> bool:
    """每日 18:55 早盘前容错拉取体彩在售实时盘口快照（仅写隔离库与 runtime JSON，不影响主流程）。"""
    if os.getenv("CLOUD_SYNC_SPORTTERY_ONSALE", "0").strip().lower() not in ("1", "true", "yes"):
        return True
    try:
        result = subprocess.run(
            [sys.executable, "-B", "code/ingest/sync_sporttery_onsale.py"],
            cwd=ROOT,
            env=build_subprocess_env(),
            check=False,
            timeout=int(os.getenv("CLOUD_SPORTTERY_TIMEOUT_SEC", "25")),
        )
        return result.returncode == 0
    except Exception as exc:
        print(f"[sporttery-onsale] 在售盘口快照告警（不影响主流程）：{type(exc).__name__}: {exc}", flush=True)
        return False


def run_job(job: dict, target_day: date, db_path: Path, backup_dir: Path,
            state_path: Path, lock_path: Path, now: datetime | None = None) -> str:
    """串行执行到期任务；成功跳过，失败任务按冷却和次数限制重试。"""
    with file_lock(lock_path) as acquired:
        if not acquired:
            return "locked"
        supplied_now = now is not None
        now = now or datetime.now(BJT)
        state = state_read(state_path)
        jobs = state.setdefault("jobs", {})
        previous = jobs.get(job["job_key"], {})
        if previous.get("status") == "success":
            return "skipped"
        pending_live_publish = job["kind"] == "live" and _has_pending_live_publish(target_day, job)
        if job["kind"] == "zc_predict":
            # 定稿线后只允许安全重发已生成的冻结文件；没有合规冻结文件则记终态，不再空转采集。
            deadline = parse_utc(job["sale_end_bjt"]) - timedelta(hours=3)
            frozen = ROOT / "output" / "studio_feed" / "snapshots" / f"zc_issue_{job.get('draw_num')}.json"
            if (now >= deadline and previous.get("status") == "deadline_expired"
                    and not _valid_zc_frozen(frozen, str(job.get("draw_num") or ""))):
                return "deadline_expired"
            if now >= deadline and not _valid_zc_frozen(frozen, str(job.get("draw_num") or "")):
                jobs[job["job_key"]] = {"status": "deadline_expired", "finished_at": now.astimezone(timezone.utc).isoformat()}
                state_write(state_path, state)
                return "deadline_expired"
            if now >= deadline and _valid_zc_frozen(frozen, str(job.get("draw_num") or "")):
                job = {**job, "expires_at": None}
        if job.get("expires_at") and now >= job["expires_at"] and not pending_live_publish:
            return "expired"
        if job["kind"] == "live" and not pending_live_publish:
            # 调度迟到或冷却后窗口不足 5 分钟时不启动新采集和重算。
            remaining = min((item["kickoff"] - now for item in job.get("fixtures", [])), default=timedelta(0))
            if remaining < timedelta(seconds=int(os.getenv("CLOUD_LIVE_MIN_WINDOW_SEC", "300"))):
                return "window_too_short"
        # 同一查分档最多跑一次，延迟启动也按原开球时间计算下一档。
        if job["kind"] == "settle_wave":
            kickoff = job["fixtures"][0]["kickoff"]
            slot = score_slot(kickoff, now)
            if slot is None:
                return "expired"
            if previous.get("started_at") and parse_utc(previous["started_at"]) >= slot:
                return "cooldown"
        crashed_running = previous.get("status") == "running"
        prev_attempts = int(previous.get("attempts") or (1 if previous.get("status") in ("failed", "running") else 0))
        max_retries = int(os.getenv("CLOUD_MAX_RETRIES", "3"))
        if job["kind"] == "settle_wave":
            max_retries = len(SCORE_MINUTES)
        if previous.get("status") == "recheck_pending":
            next_recheck = previous.get("next_retry_at")
            if next_recheck and now < parse_utc(next_recheck):
                return "cooldown"
        if previous.get("status") in ("failed", "running"):
            if prev_attempts >= max_retries:
                return "exhausted"
            next_retry_at = previous.get("next_retry_at")
            if crashed_running and not next_retry_at and previous.get("started_at"):
                fallback = "30" if job["kind"] == "early" else "45" if job["kind"] == "live" else "300"
                cooldown = os.getenv("CLOUD_LIVE_RETRY_COOLDOWN_SEC", os.getenv("CLOUD_RETRY_COOLDOWN_SEC", fallback)) if job["kind"] == "live" else os.getenv("CLOUD_RETRY_COOLDOWN_SEC", fallback)
                next_retry_at = (parse_utc(previous["started_at"]) + timedelta(seconds=int(cooldown))).isoformat()
            if job["kind"] != "settle_wave" and next_retry_at and now < parse_utc(next_retry_at):
                return "cooldown"
        started_at = now.isoformat()
        jobs[job["job_key"]] = {
            "status": "running", "attempts": prev_attempts + 1, "started_at": started_at,
        }
        # 赛前采集会移除已开赛的 upcoming 行，保存实际临场波次供赛后及跨日回查。
        if job["kind"] == "live" and job.get("fixtures"):
            waves = state.setdefault("score_fixtures", {})
            for fixture in job["fixtures"]:
                waves[str(fixture["fixture_id"])] = {**fixture, "kickoff": fixture["kickoff"].isoformat()}
            state["score_fixtures"] = {fid: row for fid, row in waves.items()
                                       if parse_utc(row["kickoff"]) >= now - timedelta(days=2)}
        state_write(state_path, state)
        stderr_tail: deque[str] = deque(maxlen=30)
        upstream_summary = None
        try:
            if job["kind"] == "backup":
                result = backup_database(db_path, backup_dir, int(os.getenv("CLOUD_BACKUP_KEEP_DAYS", "7")))
                print(f"SQLite 备份完成：{result}")
                upstream_summary = _refresh_upstream_context_tables()
                # FIFA 旁路只影响 V4 Shadow 的健康状态；失败也不得改变五线任务或备份结果。
                try:
                    # 迟到的备份可补跑，FIFA 可选同步不能因此拖进日间。
                    fifa = _refresh_fifa(now) if now.astimezone(BJT).hour == 8 else None
                except Exception as exc:
                    fifa = {"status": "UNKNOWN", "reason": type(exc).__name__}
                if fifa is not None:
                    upstream_summary["FIFA国脚损耗"] = fifa
                    print("[fifa-shadow] " + json.dumps(fifa, ensure_ascii=False), flush=True)
                failed_upstream = {name: info for name, info in upstream_summary.items()
                                   if info.get("status") == "failed"}
                lines = [f"- {name}：{item.get('attempts', 0)} 次；{item.get('error') or '未知错误'}"
                         for name, item in failed_upstream.items()]
                if (fifa is not None and os.getenv("CLOUD_FIFA_SYNC", "").strip().lower() in ("1", "true", "yes")
                        and (fifa.get("status") in ("STALE", "UNKNOWN") or fifa.get("action") == "kept_previous")):
                    lines.append(f"- FIFA 国脚损耗（影子旁路，不影响备份）：{fifa.get('status')}；{fifa.get('action', 'health_only')}")
                if lines:
                    try:
                        send_alert_email(f"[足球上游告警] {target_day} 08:00 同步失败汇总",
                                         "\n".join(["08:00 备份已完成，上游维护提示：", *lines]))
                    except Exception as exc:
                        print(f"[upstream-alert] {type(exc).__name__}", flush=True)
                # 08:00 绝对低峰顺手同步传足最新在售与昨日开奖公告（非阻塞容错）。
                try:
                    subprocess.run(
                        command_for("zc_scan", target_day, job),
                        cwd=ROOT, env=build_subprocess_env(), check=True, timeout=300,
                    )
                except Exception as exc:
                    print(f"[sporttery-zc] 08:00 同步告警（不影响主流程）：{type(exc).__name__}: {exc}", flush=True)
            else:
                kind = job["kind"]
                default_timeout = "300" if kind in ("settle", "settle_wave", "zc_scan", "zc_predict", "zc_prize", "zc_score") else (
                    "600" if kind == "early_addons" else "1800" if kind == "early" else "1200"
                )
                timeout = int(os.getenv(f"CLOUD_{kind.upper()}_TIMEOUT_SEC", default_timeout))
                env = build_subprocess_env()
                if kind in ("settle_wave", "settle"):
                    # 日终汇总只消费已入库结果；波次和早晨兜底才允许外查。
                    scope = {}
                    if kind == "settle_wave" or job.get("morning"):
                        scope = {str(f["fixture_id"]): f["league"] for f in job["fixtures"]}
                    env["CLOUD_SCORE_IDS"] = json.dumps(scope)
                if kind == "zc_score":
                    env["CLOUD_SHARED_IDS"] = ",".join(job.get("shared_ids", []))
                if kind == "live":
                    env["V4_LIVE_WAVE_FIXTURES"] = json.dumps([f["fixture_id"] for f in job.get("fixtures",[])])
                    env["V4_LIVE_WAVE_JOB_KEY"] = job["job_key"]
                if kind == "early":
                    env.pop("V4_EARLY_WAVE_FIXTURES",None)
                    if job.get("early_roster") is not None:
                        env["V4_EARLY_WAVE_FIXTURES"] = json.dumps(job["early_roster"])
                    env["V4_EARLY_WAVE_JOB_KEY"] = job["job_key"]
                env["CLOUD_MANAGES_FAILURE_ALERT"] = "1"
                env["CLOUD_SCHEDULED_AT_UTC"] = job.get("at", now).astimezone(timezone.utc).isoformat()
                # football 无权读系统 journal，直接保留子任务 stderr，同时保留 stdout 实时日志。
                with TemporaryFile() as stderr:
                    try:
                        subprocess.run(command_for(kind, target_day, job), cwd=ROOT, env=env,
                                       check=True, timeout=timeout, stderr=stderr)
                    finally:
                        if kind == "live" and os.getenv("V4_M06_ARCHIVE_ROOT"):
                            # Private sidecar runs after the forecast and publication. It cannot relabel a late quote as T-20.
                            _capture_live_raw(db_path, job, env)
                        stderr.seek(0)
                        for raw in stderr:
                            line = raw.decode("utf-8", errors="replace").rstrip()
                            print(line, file=sys.stderr, flush=True)
                            if line:
                                stderr_tail.append(line)
            done_at = now if supplied_now else datetime.now(BJT)
            # 波次动态结算跑完后核查是否仍有未完赛场次；若有则 30 分钟后自动补查（最多 3 次至 +4.0h）。
            if job["kind"] == "settle_wave":
                fids = [str(item["fixture_id"]) for item in job.get("fixtures", []) if item.get("fixture_id")]
                next_check = next((kickoff + timedelta(minutes=m) for m in SCORE_MINUTES
                                   if kickoff + timedelta(minutes=m) > done_at), None)
                if next_check and _wave_has_unfinished_fixtures(db_path, fids):
                    jobs[job["job_key"]] = {
                        "status": "recheck_pending",
                        "rechecks": int(previous.get("rechecks") or 0) + 1,
                        "attempts": prev_attempts + 1,
                        "started_at": started_at,
                        "finished_at": done_at.isoformat(),
                        "next_retry_at": next_check.isoformat(),
                    }
                    state_write(state_path, state)
                    return "recheck_pending"
            jobs[job["job_key"]] = {
                "status": "success", "attempts": prev_attempts + 1, "started_at": started_at,
                "finished_at": done_at.isoformat(),
            }
            if upstream_summary is not None:
                jobs[job["job_key"]]["upstream"] = upstream_summary
                jobs[job["job_key"]]["upstream_failed"] = any(
                    item.get("status") == "failed" for item in upstream_summary.values()
                )
            state_write(state_path, state)
            return "success"
        except Exception as exc:
            done_at = now if supplied_now else datetime.now(BJT)
            attempts = prev_attempts + 1
            default_cooldown = "30" if job["kind"] == "early" else "45" if job["kind"] == "live" else "300"
            cooldown = os.getenv("CLOUD_LIVE_RETRY_COOLDOWN_SEC", os.getenv("CLOUD_RETRY_COOLDOWN_SEC", default_cooldown)) if job["kind"] == "live" else os.getenv("CLOUD_RETRY_COOLDOWN_SEC", default_cooldown)
            next_retry_at = (done_at + timedelta(seconds=int(cooldown))).isoformat()
            jobs[job["job_key"]] = {
                "status": "failed", "attempts": attempts, "started_at": started_at,
                "finished_at": done_at.isoformat(),
                "next_retry_at": next_retry_at,
                "error": str(exc),
            }
            state_write(state_path, state)
            retry_note = f"下次自动重试：{next_retry_at}" if attempts < max_retries else "已达最大重试次数，任务将停止重试"
            body_lines = [
                f"任务：{job['job_key']}（销售日 {target_day.isoformat()}）",
                f"失败次数：{attempts}/{max_retries}（{retry_note}）",
                f"开始时间：{started_at}",
                f"失败时间：{done_at.isoformat()}",
                f"异常信息：{type(exc).__name__}: {exc}",
            ]
            if stderr_tail:
                body_lines.extend(["", "子任务错误日志：", *stderr_tail])
            send_alert_email(
                subject=f"[足球看板告警] {job['job_key']} 失败 ({attempts}/{max_retries})",
                body="\n".join(body_lines),
            )
            raise


def _capture_live_raw(db, job, env):
    try:
        raw_env = {**env, "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT/"code"), str(ROOT), env.get("PYTHONPATH"))))}
        packet = {"kind":"live", "job_key":job["job_key"], "fixtures":[
            {**item, "kickoff":item["kickoff"].isoformat()} for item in job["fixtures"]]}
        subprocess.run([sys.executable,"-B","-m","app.v4_raw_wave",str(db)], cwd=ROOT, env=raw_env,
                       input=json.dumps(packet).encode(), check=True, timeout=8)
    except Exception as exc:
        print(f"[M0.06] raw input pending: {exc}", file=sys.stderr, flush=True)


def _m06_sidecar(task):
    """直接脚本入口不加 sys.path；仅启用时为限时旁路子进程提供真实包路径。"""
    root = os.getenv("V4_M06_ARCHIVE_ROOT")
    if not root:
        return
    try:
        env = build_subprocess_env()
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT/"code"), str(ROOT), env.get("PYTHONPATH"))))
        entry = {"settlement": "from app.local_auto_refresh import _m06_collect_settlements as run",
                 "maintenance": "from app.cloud_scheduler import _m06_maintain as run"}[task]
        subprocess.run([sys.executable, "-B", "-c", entry + "; run()"], cwd=ROOT, env=env, timeout=10, check=True)
    except Exception as exc:
        print(f"[M0.06] {task} pending: {exc}", file=sys.stderr, flush=True)


def _m06_maintain():
    """补录所有可恢复事件；仅封齐备的 run。重启不需要内存队列或前一波状态。"""
    if not os.getenv("V4_M06_ARCHIVE_ROOT"):
        return
    from hashlib import sha256
    from verification.m06_candidate_archiver import replay_archive_spool, seal_archive_run

    root = Path(os.environ["V4_M06_ARCHIVE_ROOT"])
    spool = os.getenv("V4_M06_ARCHIVE_SPOOL") or root.with_name(root.name + ".spool")
    replayed = set()
    try:
        for receipt in replay_archive_spool(root, spool):
            if receipt["storage"] == "ARCHIVED":
                replayed.add(sha256(receipt["run_id"].encode()).hexdigest())
            else:
                print(f"[M0.06] replay {receipt}", file=sys.stderr, flush=True)
    except Exception as exc:
        print(f"[M0.06] replay pending: {exc}", file=sys.stderr, flush=True)
    # 每五分钟轮转一桶，优先补录本次刚恢复的 run；无需每分钟全仓读每个阶段。
    now = datetime.now(timezone.utc)
    prefix = format(int(now.timestamp() // 300) % 16, "x")
    folders = {root/d for d in replayed} | set(root.glob(prefix + "*"))
    for folder in sorted(folders):
        try:
            if not (folder/"settlement.json").is_file() or (folder/"sealed.json").exists():
                continue
            run_id = json.loads((folder/"identity.json").read_bytes())["run_id"]
            if sha256(run_id.encode()).hexdigest() != folder.name:
                raise ValueError("archive run directory identity mismatch")
            receipt = seal_archive_run(root, run_id=run_id, checked_at=now.isoformat())
            if receipt["status"] == "ARCHIVE_FAILED":
                raise ValueError(receipt["reason"])
        except Exception as exc:
            print(f"[M0.06] seal {folder.name}: {exc}", file=sys.stderr, flush=True)


def print_plan(plan: list[dict]) -> None:
    print("任务      触发时间（北京时间）       说明")
    for job in plan:
        matches = ", ".join(
            f"{row['league']} {row['home']} vs {row['away']} ({row['kickoff']:%H:%M})"
            for row in job["fixtures"]
        ) or "每日任务"
        print(f"{job['kind']:<8} {job['at']:%Y-%m-%d %H:%M}       {matches}")


def main(argv: list[str] | None = None) -> int:
    load_env()
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true", help="只读输出当日排程，不执行或写状态")
    modes.add_argument("--once", action="store_true", help="执行当前到期任务一次")
    modes.add_argument("--fifa-only", action="store_true", help="仅同步/检查 FIFA 影子参考表，不读主库、不跑其他调度")
    modes.add_argument("--backup-only", action="store_true", help="立即执行一次 SQLite 在线备份")
    modes.add_argument("--test-alert", action="store_true", help="立即发送一封测试告警邮件并退出")
    parser.add_argument("--date", type=date.fromisoformat, help="指定销售日 YYYY-MM-DD")
    args = parser.parse_args(argv)
    if args.fifa_only:
        report = _refresh_fifa(datetime.now(BJT))
        print(json.dumps(report or {"status": "OFF"}, ensure_ascii=False))
        return 0 if report is None or report["status"] == "OK" else 1
    if args.test_alert:
        now_text = datetime.now(BJT).isoformat(timespec="seconds")
        ok = send_alert_email(
            subject="[足球看板告警测试] ECS 邮件通知链路正常",
            body=f"这是一封测试邮件，发送时间（北京时间）：{now_text}\n当云端早盘/临场/结算/备份任务首次报错时，系统会自动发送同类邮件通知。",
        )
        if not ok:
            print("测试告警邮件发送失败（请检查 .env 中的 ALERT_SMTP_USER / ALERT_SMTP_PASS / ALERT_EMAIL_TO）。", file=sys.stderr)
            return 1
        print("测试告警邮件发送成功。")
        return 0
    db_path = Path(os.getenv("CLOUD_DB_PATH", str(DEFAULT_DB))).expanduser()
    state_path = Path(os.getenv("CLOUD_STATE_PATH", str(DEFAULT_STATE))).expanduser()
    backup_dir = Path(os.getenv("CLOUD_BACKUP_DIR", str(DEFAULT_BACKUPS))).expanduser()
    now = datetime.now(BJT)
    target_day = args.date or sales_date(now)
    if args.backup_only:
        backup_path = backup_database(db_path, backup_dir, int(os.getenv("CLOUD_BACKUP_KEEP_DAYS", "7")))
        print(f"SQLite 备份完成：{backup_path}")
        return 0
    query_errors = []
    plan = build_plan(db_path, target_day, start_at=time(12), query_errors=query_errors)
    # 主早盘已成功时，将扩展重试独立排队；local_auto_refresh 会复用主快照，不再运行 predict_daily。
    if target_day == sales_date(now):
        snapshots = ROOT / "output" / "studio_feed" / "snapshots"
        addon_job = early_addons_job(snapshots, target_day, now)
        if addon_job:
            plan.append(addon_job)
    if target_day == sales_date(now):
        # 合并在售赛程和已触发临场的赛程，避免开赛后从待赛表消失而漏查。
        known = state_read(state_path).get("score_fixtures", {})
        waves = {job["fixtures"][0]["kickoff"]: job for job in plan if job["kind"] == "settle_wave"}
        shared = {str(f["fixture_id"]): f for job in waves.values() for f in job["fixtures"]}
        for fid, row in known.items():
            if fid in shared:
                continue
            kickoff = parse_utc(row["kickoff"])
            fixture = {**row, "kickoff": kickoff}
            shared[fid] = fixture
            if score_slot(kickoff, now) is None:
                continue
            if kickoff not in waves:
                waves[kickoff] = {"kind": "settle_wave", "fixtures": [],
                                  "job_key": f"settle_wave:{sales_date(kickoff)}:{kickoff.isoformat()}",
                                  "at": kickoff + timedelta(minutes=SCORE_MINUTES[0])}
                plan.append(waves[kickoff])
            waves[kickoff]["fixtures"].append(fixture)
        morning = now.astimezone(BJT).replace(hour=8, minute=0, second=0, microsecond=0)
        if morning <= now < morning + timedelta(hours=1):
            overdue = [f for f in shared.values() if morning - timedelta(hours=28) <= f["kickoff"] < morning - timedelta(hours=4)]
            if overdue:
                plan.append({"job_key": f"score_morning:{now.date()}", "kind": "settle",
                             "at": morning, "fixtures": overdue, "morning": True})
        score_job = zc_score_job(snapshots, now)
        if score_job:
            score_job["shared_ids"] = sorted(shared)
            plan.append(score_job)
    # 同一分钟多个任务到期时先复核临场，再处理普通结算，避免结算占用采集窗口。
    priority = {"live": 0, "zc_predict": 1, "early": 2, "settle_wave": 3, "settle": 4}
    plan.sort(key=lambda job: (job["at"], priority.get(job["kind"], 5), job["kind"]))
    if args.dry_run:
        print_plan(plan)
        return int(bool(query_errors))
    lock_path = state_path.with_name("cloud_scheduler.lock")
    for job in plan:
        may_resend_live = job["kind"] == "live" and _has_pending_live_publish(target_day, job)
        if job["at"] <= now and (job.get("expires_at") is None or now < job["expires_at"]
                                 or job["kind"] == "zc_predict" or may_resend_live):
            try:
                status = run_job(job, target_day, db_path, backup_dir, state_path, lock_path)
            except sqlite3.Error as exc:
                # 仍执行其他已到期任务，但不把 SQL 异常报成正常空仓。
                status = f"failed ({type(exc).__name__})"
                query_errors.append(str(exc))
            except Exception as exc:
                # 单项失败留在状态文件并告警，继续处理同一排程中的其他任务。
                status = f"failed ({type(exc).__name__})"
            print(f"{job['job_key']}：{status}")
    if now.minute % 5 == 0:
        _m06_sidecar("maintenance")  # 正常到期任务跑完再维护；dry-run 已提前退出。
    return int(bool(query_errors))


if __name__ == "__main__":
    raise SystemExit(main())
