"""按北京时间在本机安排早盘和临场刷新，调用现役入口并发布看板数据。"""
from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, time, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time as clock

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.cloud_scheduler import (
    BJT, DEFAULT_DB, ROOT, _m06_sidecar, _sync_sporttery_onsale_snapshot,
    build_plan as cloud_plan, file_lock, parse_utc, sales_date,
    send_alert_email, state_read, state_write,
)
from app.feed_state import distinct_wave_count
from app.publish_to_modelscope import (
    PICKS_DIR, SNAPSHOTS, due_for_live, latest_kickoff_times, live_wave_times, load_env, read_rows, report_failure,
)
from core.common import build_subprocess_env, normalize_fixture_id


STATE_PATH = ROOT / "data" / "runtime" / "local_auto_refresh_state.json"
LOCK_PATH = STATE_PATH.with_suffix(".lock")


def _snapshot_key(row: dict) -> tuple[str, str, str, str]:
    """多波次合并按信号合同去重，保留同场主推与独立角球并存。"""
    match_id = normalize_fixture_id(row.get("match_id") or row.get("fixture_id"))
    line_value = row.get("line") if row.get("line") not in (None, "") else row.get("cur_line")
    line = str(line_value if line_value is not None else "")
    return (match_id, str(row.get("market_key") or ""), str(row.get("side_tag") or ""), line)


def build_plan(db_path: Path, target_day: date) -> list[dict]:
    """沿用只读赛程与波次逻辑，保留 19:00 早盘与开球前 T-20 临场档。"""
    plan = []
    for job in cloud_plan(db_path, target_day, start_at=time(12)):
        if job["kind"] == "early":
            # 19:00 后只允许用冻结输入恢复，计算窗口最晚于 19:15 关闭。
            plan.append({**job, "slot": "early", "trigger": "早盘",
                         "expires_at": job["at"] + timedelta(minutes=20)})
        elif job["kind"] == "live":
            plan.append({**job, "slot": "live", "trigger": "开球前 T-20",
                         "expires_at": job["fixtures"][0]["kickoff"]})
        elif job["kind"] in ("settle", "settle_wave"):
            plan.append({**job, "slot": "settle", "trigger": "赛后收尾亮灯",
                         "expires_at": job["at"] + timedelta(hours=2)})
    # 同分钟临场复核先于普通结算，降低文件锁串行导致的临场延迟。
    priority = {"live": 0, "early": 1, "settle": 2}
    return sorted(plan, key=lambda job: (job["at"], priority.get(job["kind"], 3), job["kind"]))


def _utc_stamp(value: datetime | None = None) -> str:
    """波次运行台账统一保存 UTC ISO 时间。"""
    return (value or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat(timespec="seconds")


def _wave_duration(receipt: dict, start_key: str, end_key: str) -> float | None:
    """按相邻波次时间戳计算分段耗时秒数；缺任一端点时不伪造数据。"""
    if not receipt.get(start_key) or not receipt.get(end_key):
        return None
    return round((datetime.fromisoformat(receipt[end_key]) - datetime.fromisoformat(receipt[start_key])).total_seconds(), 3)


def _has_finished_picks(target_day: date, now: datetime) -> bool:
    """只读检查近三个销售日的选单快照是否已有满 2.5 小时的比赛。"""
    for offset in range(3):
        sale_day = target_day - timedelta(days=offset)
        latest_kickoffs = latest_kickoff_times(DEFAULT_DB, SNAPSHOTS, sale_day)
        for slot in ("early", "live"):
            for row in read_rows(SNAPSHOTS / f"{slot}_{sale_day}.csv"):
                match_id = row.get("fixture_id") or row.get("match_id", "")
                kickoff = latest_kickoffs.get(normalize_fixture_id(match_id))
                kickoff = kickoff or (parse_utc(row["kickoff_utc"]) if row.get("kickoff_utc") else None)
                if kickoff and kickoff + timedelta(hours=2, minutes=30) <= now:
                    return True
    return False


def _run_light_settle() -> None:
    """轻量更新完赛数据、复用 V2 结算并同步结算竞彩 2 串 1 / 胜双平 / 传足。"""
    python = [sys.executable, "-B"]
    # 云端日终汇总、早盘与临场顺带结算仅使用已入库赛果，避免提前扫到其他波次。
    scope = os.getenv("CLOUD_SCORE_IDS")
    if (scope and json.loads(scope)) or (scope is None and not os.getenv("CLOUD_MANAGES_FAILURE_ALERT")):
        run_command([*python, "code/ingest/sync_big5.py", "--results-only"], timeout=180)
    run_command([*python, "code/app/predictions.py", "--settle-v2", "--export-v2-csv",
                 str(PICKS_DIR / "v2_tables")], timeout=180)
    try:
        run_command([*python, "-m", "model.pipelines.predict_addons", "--settle"], timeout=120)
    except Exception as exc:
        print(f"[addons-settle] 扩展模块结算告警（不影响主流程）：{type(exc).__name__}: {exc}", flush=True)


def print_plan(plan: list[dict]) -> None:
    print("档位      触发时间（北京时间）       说明")
    for job in plan:
        matches = ", ".join(f"{row['league']} {row['home']} vs {row['away']} ({row['kickoff']:%H:%M})"
                            for row in job["fixtures"])
        print(f"{job['slot']:<8} {job['at']:%Y-%m-%d %H:%M}       {job['trigger']} {matches}".rstrip())


def run_command(command: list[str], timeout: int) -> None:
    env = build_subprocess_env()
    if os.getenv("V4_M06_ARCHIVE_ROOT") and "code/app/publish_to_modelscope.py" in command:
        # direct script 的 sys.path[0] 是 code/app；只为已启用的旁路提供仓库根包。
        env["PYTHONPATH"] = os.pathsep.join(filter(None,(str(ROOT),env.get("PYTHONPATH"))))
    priority = subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
    subprocess.run(command, cwd=ROOT, env=env, check=True, timeout=timeout, creationflags=priority)


def _m06_attach_prediction(receipt, staged, as_of, slot, day, *, handoffs=None):
    if not os.getenv("V4_M06_ARCHIVE_ROOT"):
        return
    receipt.pop("m06",None)
    try:
        ctx = json.loads(staged.with_suffix(".m06.json").read_bytes())
        if (ctx.get("slot") != slot or ctx.get("day") != str(day) or not ctx.get("run_id")
                or not ctx.get("input_snapshot") or datetime.fromisoformat(ctx["data_asof"]) != as_of):
            raise ValueError("prediction receipt does not match this slot/date/as-of")
        receipt["m06"] = ctx
        if handoffs is not None and isinstance(ctx.get("expected_picks"), list):
            # 同日 Live 波次会覆盖 run_status；保留预测端给出的原 run / 盘口 / 水位 / 仓位。
            from app.publish_to_modelscope import _digest
            binding = {k: ctx[k] for k in ("slot", "day", "run_id", "input_snapshot", "expected_picks")}
            path = handoffs / ctx["day"] / (_digest(binding) + ".json")
            if not path.exists():
                state_write(path, binding)
    except Exception as exc:
        print(f"[M0.06] prediction handoff UNKNOWN: {exc}",file=sys.stderr,flush=True)


def _m06_collect_settlements():
    """只追加真实看板已结算的同合同结果；不拿出单日、写表时刻或 150min 冒充首次成熟。"""
    if not os.getenv("V4_M06_ARCHIVE_ROOT"):
        return
    from app.publish_to_modelscope import BOARD_OUTCOMES, LOCAL_OUT, _digest, _m06_emit

    feed = json.loads(LOCAL_OUT.read_bytes())
    picks = {}
    # 用完整当前看板，不用删掉水位、仓位和波次的旧 recap。相同合同有歧义时拒配。
    for p in feed["picks"]:
        if (isinstance(p, dict) and p.get("section") == "big5" and p.get("slot") in ("early", "live")
                and isinstance(p.get("sales_date"), str) and isinstance(p.get("pick_id"), str)):
            contract = (p.get("line"), p.get("hk_odds"), p.get("stake_units"))
            if not all(type(v) in (int, float) for v in contract) or not isinstance(p.get("kickoff_bjt"), str):
                print(f"[M0.06] incomplete settlement contract: {p['pick_id']}", file=sys.stderr, flush=True)
                continue
            key = (p["sales_date"], p["slot"], p["pick_id"], *contract)
            picks[key] = p if key not in picks else None
    days = {key[0] for key in picks} | {feed["current_sales_date"]}
    for day in sorted(days):
        # 日期来自输出，不能当任意相对路径使用。
        try:
            day = date.fromisoformat(day).isoformat()
        except (TypeError, ValueError):
            print("[M0.06] invalid settlement sales day", file=sys.stderr, flush=True)
            continue
        for path in sorted((SNAPSHOTS/"audit"/"m06_handoff"/"big5"/day).glob("*.json")):
            try:
                ctx = json.loads(path.read_bytes())
                if _digest(ctx) != path.stem or ctx["day"] != day or ctx["slot"] not in ("early", "live"):
                    raise ValueError("settlement handoff identity mismatch")
                rows = []
                for pid, line, hk, stake in ctx["expected_picks"]:
                    p = picks.get((day, ctx["slot"], pid, line, hk, stake))
                    if (not p or p.get("voided") or p.get("track_status") in ("cancelled", "reversed", "attenuated")
                            or p.get("outcome") not in BOARD_OUTCOMES.values()):
                        continue
                    result = {"outcome": p["outcome"], "actual_text": p.get("actual_text") or "UNKNOWN"}
                    # 以结算证据内容签版本，不用每次刷新变化的时钟制造修订；上游没给修订理由就明说。
                    rows.append({"key": pid, "period": "regulation_90", "last_kickoff_at": p["kickoff_bjt"],
                                 "ready_at": "UNKNOWN", "mature": False, "result": result,
                                 "maturity_source": "Big5 board settled outcome; first availability UNKNOWN",
                                 "result_version_sha256": _digest(result), "revision_reason": p.get("revision_reason") or "UNKNOWN",
                                 "line": line, "hk_odds": hk, "stake_units": stake})
                if rows or not ctx["expected_picks"]:
                    out = _m06_emit(ctx, "settlement", {"complete": not ctx["expected_picks"],
                              "input_snapshot": ctx["input_snapshot"], "source_ref": "studio_feed/latest_picks.json:picks",
                              "rows": rows})
                    # 最新看板构建时刻是观测出处，不是首次成熟时刻；刷新时钟不能制造新证据版本。
                    print(f"[M0.06] settlement run={ctx['run_id']} sha={out.get('sha256')} "
                          f"board_at={feed.get('updated_at_bjt', 'UNKNOWN')} storage={out['storage']}", flush=True)
            except Exception as exc:
                print(f"[M0.06] settlement {path.name}: UNKNOWN: {exc}", file=sys.stderr, flush=True)


def _check_write_access(paths: tuple[Path, ...]) -> None:
    """在采集和推理前验证业务用户对输出目录及早盘台账库的写权限。"""
    for path in paths:
        target = path if path.is_dir() else path.parent
        if not target.is_dir() or not os.access(target, os.W_OK):
            raise PermissionError(f"业务路径不可写：{target}")
        if path.is_file() and not os.access(path, os.W_OK):
            raise PermissionError(f"业务文件不可写：{path}")


def _alert_live_anomalies(
    target_day: date,
    as_of: datetime,
    wave_times: dict[str, datetime],
    early_snapshot: Path,
    fresh_scores: list[dict],
    fresh_picks: list[dict],
    espn_warnings: tuple[str, ...] = (),
) -> None:
    """宁可多报不漏报：临场到期场次无打分或降级用预测首发时，主动发邮件告警。"""
    score_ids = {str(row.get("match_id") or "").strip() for row in fresh_scores if row.get("match_id")}
    # 1. 到期且未开球的早盘场次缺失临场打分（通常因门禁拦截或数据异常）
    missing_early: list[str] = []
    if early_snapshot.is_file():
        seen_early: set[str] = set()
        for row in read_rows(early_snapshot):
            mid = str(row.get("match_id") or "").strip()
            ko_raw = row.get("kickoff_utc") or ""
            if not mid or mid in seen_early or not ko_raw:
                continue
            ko = parse_utc(ko_raw)
            if ko <= as_of:
                continue
            if due_for_live(target_day, ko, as_of, mid, wave_times) and mid not in score_ids:
                seen_early.add(mid)
                matchup = row.get("matchup") or f"{row.get('home_team', '')} vs {row.get('away_team', '')}"
                missing_early.append(f"- {ko.strftime('%m-%d %H:%M')} {row.get('league', '')} {matchup} ({mid})")
    if missing_early:
        body = (
            f"销售日 {target_day} 在 {as_of.strftime('%Y-%m-%d %H:%M:%S')} 临场刷新完成，"
            f"但以下已到波次的早盘场次未产出临场打分（可能被门禁拦截或盘口/阵容异常）：\n"
            + "\n".join(missing_early)
        )
        send_alert_email(f"[足球临场告警] {target_day} {len(missing_early)} 场到期早盘缺临场打分", body)
    elif not fresh_scores and any(trigger <= as_of < trigger + timedelta(minutes=20)
                                  for trigger in wave_times.values()):
        body = (
            f"销售日 {target_day} 在 {as_of.strftime('%Y-%m-%d %H:%M:%S')} 存在已到波次的未开赛场次，"
            f"但本轮临场推理产出 0 条打分（可能全量被门禁拦截或数据缺失），请及时核查 ECS 日志。"
        )
        send_alert_email(f"[足球临场告警] {target_day} 到期临场波次无有效打分", body)

    # 2. 临场被迫降级使用预测首发（未拿到官方确认首发）
    degraded: list[str] = []
    seen_deg: set[str] = set()
    for row in (fresh_scores or fresh_picks):
        if row.get("lineup_fallback") != "predicted_lineup_live_ok":
            continue
        mid = str(row.get("match_id") or "").strip()
        if mid in seen_deg:
            continue
        seen_deg.add(mid)
        matchup = row.get("matchup") or f"{row.get('home_team', '')} vs {row.get('away_team', '')}"
        src = row.get("lineup_source") or "预测首发"
        degraded.append(f"- {row.get('league', '')} {matchup} ({mid})：{src}")
    if degraded:
        body = (
            f"销售日 {target_day} 在 {as_of.strftime('%Y-%m-%d %H:%M:%S')} 临场刷新触发预测首发降级"
            f"（未取得可用的双方确认首发，10 维首发特征可能与实际首发存在偏差）：\n"
            + "\n".join(degraded)
        )
        # 赛程接口失败可能影响多场，按本波列出，避免把其他比赛的故障归给降级场次。
        if espn_warnings:
            body += "\n本波 ESPN 抓取异常（按联赛、对阵核对）：\n" + "\n".join(espn_warnings)
        send_alert_email(f"[足球临场提醒] {target_day} {len(degraded)} 场临场降级使用预测首发", body)


def _alert_card_ref_blocked(target_day: date, slot: str, fresh_scores: list[dict], status_path: Path) -> None:
    """按销售日、档位和比赛 ID 持久去重，汇总通知被主裁门禁拦截的牌盘。"""
    status = state_read(status_path) if status_path.is_file() else {}
    sent = status.setdefault("card_ref_alerted", {})
    grouped = {}
    for row in fresh_scores:
        if str(row.get("card_ref_blocked")) != "1":
            continue
        match_id = normalize_fixture_id(row.get("match_id") or row.get("fixture_id"))
        if not match_id:
            continue
        key = f"{target_day.isoformat()}:{slot}:{match_id}"
        if key in sent:
            continue
        item = grouped.setdefault(key, {
            "league": str(row.get("league") or "未知联赛"),
            "matchup": str(row.get("matchup") or f"{row.get('home_team', '')} vs {row.get('away_team', '')}"),
            "markets": set(),
        })
        market = str(row.get("market_key") or row.get("market") or "牌盘")
        item["markets"].add(market)
    if not grouped:
        return
    lines = [f"销售日 {target_day} {slot} 刷新发现主裁缺失导致牌盘被门禁拦截："]
    for key, item in grouped.items():
        match_id = key.rsplit(":", 1)[-1]
        lines.append(f"- {item['league']} {item['matchup']}（{match_id}）：{', '.join(sorted(item['markets']))}")
        sent[key] = datetime.now(BJT).isoformat(timespec="seconds")
    state_write(status_path, status)
    send_alert_email(f"[足球牌盘告警] {target_day} {slot} {len(grouped)} 场缺主裁拦截", "\n".join(lines))


def _alert_zc_team_name_mismatches(
    target_day: date,
    *,
    lottery_db: Path | None = None,
    db_path: Path | None = None,
    alert_state_path: Path | None = None,
) -> int:
    """在 zc_scan 后只读巡检所有在售传足期次的队名匹配情况，发现缺口按期次去重发邮件。"""
    import sqlite3
    from core.common import FIVEDOLLAR_CUPS, FIVEDOLLAR_INTL, FIVEDOLLAR_LEAGUES
    from core.team_lookup import load_name_map, name_key, translate_name

    lot_db = lottery_db or Path(os.getenv("CLOUD_LOTTERY_DB_PATH", str(ROOT / "data" / "jingcai_lottery.sqlite3")))
    main_db = db_path or DEFAULT_DB
    state_file = alert_state_path or (SNAPSHOTS / "audit" / "zc_team_alerted.json")
    if not lot_db.is_file():
        return 0

    league_to_5d = {
        **FIVEDOLLAR_LEAGUES, **FIVEDOLLAR_CUPS, **FIVEDOLLAR_INTL,
        "欧罗巴": FIVEDOLLAR_CUPS["欧联"], "欧协": FIVEDOLLAR_CUPS["欧协联"],
        "足总杯": FIVEDOLLAR_CUPS["英足总杯"], "英联杯": FIVEDOLLAR_CUPS["英联赛杯"],
        "联赛杯": FIVEDOLLAR_CUPS["英联赛杯"], "西国王杯": FIVEDOLLAR_CUPS["国王杯"],
        "世预赛": FIVEDOLLAR_INTL["欧洲区世预赛"], "欧预赛": FIVEDOLLAR_INTL["欧洲杯2024预选赛"],
        "友谊赛": FIVEDOLLAR_INTL["国际友谊赛"],
    }
    id_to_lg = {v: k for d in (FIVEDOLLAR_LEAGUES, FIVEDOLLAR_CUPS, FIVEDOLLAR_INTL) for k, v in d.items()}

    # 读取球队对照表全部已确认标准中文名，用于判定体彩队名是否已入表
    known_cn: set[str] = set()
    master_csv = ROOT / "data" / "reference" / "球队对照.csv"
    if master_csv.is_file():
        with master_csv.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                cn = (row.get("标准中文名") or "").strip()
                if cn:
                    known_cn.add(name_key(cn))
    load_name_map()

    now_bjt_str = datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S")
    lconn = sqlite3.connect(f"{lot_db.resolve().as_uri()}?mode=ro", uri=True)
    try:
        onsale = lconn.execute(
            "SELECT draw_num, sale_end_time FROM zc_onsale_issues WHERE sale_end_time >= ? ORDER BY draw_num",
            (now_bjt_str,),
        ).fetchall()
        if not onsale:
            return 0
        draws_matches: list[tuple[str, str, list[tuple]]] = []
        for draw_num, sale_end in onsale:
            rows = lconn.execute(
                "SELECT match_num, match_name, start_time, "
                "COALESCE(NULLIF(home_team_all,''), home_team), home_team, "
                "COALESCE(NULLIF(away_team_all,''), away_team), away_team "
                "FROM zc_issue_matches WHERE draw_num=? ORDER BY match_num",
                (draw_num,),
            ).fetchall()
            if rows:
                draws_matches.append((str(draw_num), str(sale_end or ""), rows))
    finally:
        lconn.close()

    # 读取近期 upcoming_fixtures 与 fixtures，辅助发现 5Dollar 英文侧未对齐的候选队名
    fx_by_date: dict[str, list[tuple[str, str, str, str, str]]] = {}
    if main_db.is_file():
        min_date = (target_day - timedelta(days=2)).isoformat()
        mconn = sqlite3.connect(f"{main_db.resolve().as_uri()}?mode=ro", uri=True)
        try:
            for lg, ko, h, a in mconn.execute(
                "SELECT league, kickoff_utc, home_team, away_team FROM upcoming_fixtures WHERE kickoff_utc >= ?",
                (min_date,),
            ):
                if lg and ko and h and a:
                    fx_by_date.setdefault(str(ko)[:10], []).append(
                        (lg, h, a, name_key(translate_name(h, league=lg)), name_key(translate_name(a, league=lg)))
                    )
            for lid, ko, h, a in mconn.execute(
                "SELECT league_id, kickoff_utc, home_team, away_team FROM fixtures WHERE kickoff_utc >= ?",
                (min_date,),
            ):
                lg = id_to_lg.get(lid)
                if lg and ko and h and a:
                    fx_by_date.setdefault(str(ko)[:10], []).append(
                        (lg, h, a, name_key(translate_name(h, league=lg)), name_key(translate_name(a, league=lg)))
                    )
        finally:
            mconn.close()

    alert_state = state_read(state_file) if state_file.is_file() else {}
    sent = alert_state.setdefault("zc_team_alerted", {})
    alerted_count = 0

    for draw_num, sale_end, rows in draws_matches:
        issues: list[str] = []
        for mnum, lg_raw, stime, h_all, h_abbr, a_all, a_abbr in rows:
            if lg_raw not in league_to_5d:
                continue
            lg = id_to_lg.get(league_to_5d[lg_raw], lg_raw)
            h_cn = translate_name(h_all, league=lg)
            a_cn = translate_name(a_all, league=lg)
            hk, ak = name_key(h_cn), name_key(a_cn)
            h_ok = hk in known_cn
            a_ok = ak in known_cn

            # 检查同日 upcoming/fixtures 是否一侧命中、另一侧英文未译出
            cand_hint = ""
            if stime and len(str(stime)) >= 10:
                try:
                    d0 = date.fromisoformat(str(stime)[:10])
                    dates = [(d0 + timedelta(days=delta)).isoformat() for delta in (-1, 0, 1)]
                except ValueError:
                    dates = []
                for d in dates:
                    for flg, fh, fa, fhk, fak in fx_by_date.get(d, ()):
                        if flg != lg:
                            continue
                        if hk == fhk and ak != fak:
                            a_ok = False
                            cand_hint = f"（5Dollar 候选客队：{fa} -> {translate_name(fa, league=lg)}）"
                            break
                        if ak == fak and hk != fhk:
                            h_ok = False
                            cand_hint = f"（5Dollar 候选主队：{fh} -> {translate_name(fh, league=lg)}）"
                            break
                    if cand_hint:
                        break

            if not (h_ok and a_ok):
                bad_parts = []
                if not h_ok:
                    bad_parts.append(f"主队「{h_all}」")
                if not a_ok:
                    bad_parts.append(f"客队「{a_all}」")
                issues.append(f"- 第{mnum}场 [{lg}] {h_all} vs {a_all}：{'、'.join(bad_parts)}未匹配{cand_hint}")

        if not issues:
            continue
        sig = "|".join(issues)
        if sent.get(draw_num) == sig:
            continue
        body_lines = [
            f"在售传足第 {draw_num} 期（截售时间：{sale_end}）巡检发现 {len(issues)} 场已覆盖赛事存在队名失配：",
            *issues,
            "",
            "请及时在 data/reference/球队对照.csv 与 data/reference/球队别名.csv 补全双向别名并同步 ECS，避免出单跳过。",
        ]
        send_alert_email(f"[足球队名失配告警] 传足第{draw_num}期发现 {len(issues)} 场队名未匹配", "\n".join(body_lines))
        sent[draw_num] = sig
        alerted_count += 1

    if alerted_count:
        state_write(state_file, alert_state)
    return alerted_count


def _collect_presnap(target_day: date, slot: str, espn_status: Path | None = None) -> None:
    """同一销售日 18:55 同批任务只抓一次，临场和其他传足档位独立采集。"""
    if espn_status is None:
        espn_status = SNAPSHOTS / "audit" / f"presnap_sources_{target_day}.json"
    start = datetime.now(BJT)
    anchor = datetime.combine(target_day, time(18, 55), BJT)
    deadline = anchor + timedelta(minutes=5)
    marker = SNAPSHOTS / "audit" / "presnap.json"
    sporttery_marker = SNAPSHOTS / "audit" / f"sporttery_onsale_{target_day}.json"
    shared = slot in ("early", "zc") and anchor <= start < deadline
    presnap_done = state_read(marker).get("anchor") == anchor.isoformat()
    sporttery_done = state_read(sporttery_marker).get("anchor") == anchor.isoformat()
    sporttery_enabled = os.getenv("CLOUD_SYNC_SPORTTERY_ONSALE", "0").strip().lower() in ("1", "true", "yes")
    if shared and (presnap_done and (sporttery_done or not sporttery_enabled)):
        return
    try:
        # 体彩是独立 best-effort 采集：遵循开关，失败不阻断赛前采集，窗口内后续轮询可单独重试。
        if shared and sporttery_enabled and not sporttery_done:
            if _sync_sporttery_onsale_snapshot():
                state_write(sporttery_marker, {"anchor": anchor.isoformat(), "finished": datetime.now(BJT).isoformat()})
        if not (shared and presnap_done):
            # 赛前公共采集只能在 18:55–19:00 内完成，避免采到晚盘阵容或水位。
            timeout = max(1, min(150, int((deadline - datetime.now(BJT)).total_seconds()))) if shared else (150 if slot == "zc" else 900)
            command = [sys.executable, "-B", "code/ingest/sync_presnap.py"]
            espn_status.parent.mkdir(parents=True, exist_ok=True)
            command.extend(["--espn-status", str(espn_status)])
            run_command(command, timeout=timeout)
    except subprocess.SubprocessError:
        if slot != "zc":
            raise
        # 阵容源失败时赔率可能已提交，传足仍逐场核查本批报价并按需补抓。
        print("[zc] 采集不完整，逐场检查报价", file=sys.stderr, flush=True)
        return
    if shared and not presnap_done:
        finished = datetime.now(BJT)
        if finished >= deadline:
            raise RuntimeError("早盘赛前采集未能在 19:00 前完成，冻结批次无效")
        state_write(marker, {"anchor": anchor.isoformat(), "started": start.isoformat(),
                             "finished": finished.isoformat()})


def _frozen_presnap_time(target_day: date) -> datetime | None:
    """只接受目标销售日 18:55–19:00 完成的采集批次作为早盘重试输入。"""
    anchor = datetime.combine(target_day, time(18, 55), BJT)
    deadline = anchor + timedelta(minutes=5)
    marker = SNAPSHOTS / "audit" / "presnap.json"
    doc = state_read(marker)
    if doc.get("anchor") != anchor.isoformat() or not doc.get("finished"):
        return None
    try:
        finished = parse_utc(doc["finished"])
    except (TypeError, ValueError):
        return None
    return finished if anchor <= finished < deadline else None


def _run_early_addons_best_effort(target_day: date) -> bool:
    """早盘主线完成后按环境变量 CLOUD_RUN_ADDONS=1 独立容错运行 WW 与 JC，互不连坐且不重复构表。

    策略：
    - 两条线均未完成时仅启动 1 次 `--early-lane all`（进程内共享一次 55 列特征构建，但 WW/JC 独立异常隔离落盘）；
    - 后续重试仅对未成功的单线调用 `--early-lane ww` 或 `--early-lane jc`，绝不重跑已成功线。
    """
    if os.getenv("CLOUD_RUN_ADDONS", "0").strip().lower() not in ("1", "true", "yes"):
        return True

    ww_out = SNAPSHOTS / f"ww_win_dd_{target_day}.json"
    jc_out = SNAPSHOTS / f"jc_parlay_{target_day}.json"
    ww_marker_path = SNAPSHOTS / f"addons_ww_status_{target_day}.json"
    jc_marker_path = SNAPSHOTS / f"addons_jc_status_{target_day}.json"
    agg_marker_path = SNAPSHOTS / f"addons_status_{target_day}.json"

    ww_prev = state_read(ww_marker_path)
    jc_prev = state_read(jc_marker_path)
    ww_done = (ww_prev.get("status") == "computed") and ww_out.is_file()
    jc_done = (jc_prev.get("status") == "computed") and jc_out.is_file()
    if ww_done and jc_done:
        return True

    ww_attempts = int(ww_prev.get("attempts", 0))
    jc_attempts = int(jc_prev.get("attempts", 0))
    need_ww = (not ww_done) and (ww_attempts < 3)
    need_jc = (not jc_done) and (jc_attempts < 3)

    if not need_ww and not need_jc:
        if not ww_done and ww_prev.get("status") != "exhausted":
            send_alert_email(f"[早盘扩展告警] {target_day} WW胜/双平恢复次数已达上限", "早盘主线已完成，WW连续失败 3 次。")
            state_write(ww_marker_path, {**ww_prev, "status": "exhausted"})
        if not jc_done and jc_prev.get("status") != "exhausted":
            send_alert_email(f"[早盘扩展告警] {target_day} 竞彩2串1恢复次数已达上限", "早盘主线已完成，JC连续失败 3 次。")
            state_write(jc_marker_path, {**jc_prev, "status": "exhausted"})
        return False

    lane_flag = "all" if (need_ww and need_jc) else ("ww" if need_ww else "jc")
    if need_ww:
        ww_attempts += 1
        state_write(ww_marker_path, {"status": "running", "attempts": ww_attempts})
    if need_jc:
        jc_attempts += 1
        state_write(jc_marker_path, {"status": "running", "attempts": jc_attempts})

    cmd_err: str | None = None
    try:
        run_command(
            [
                sys.executable, "-B", "-m", "model.pipelines.predict_addons",
                "--early-date", target_day.isoformat(),
                "--early-lane", lane_flag,
            ],
            timeout=180,
        )
    except Exception as exc:
        cmd_err = f"{type(exc).__name__}: {exc}"
        print(f"[addons-early] 早盘扩展({lane_flag})告警（不影响其他线）：{cmd_err}", file=sys.stderr, flush=True)

    # 逐线独立核验实际产物，确保单线成功立刻锁定为 computed，不因另一线失败连坐。
    if need_ww:
        if ww_out.is_file():
            ww_done = True
            state_write(ww_marker_path, {"status": "computed", "attempts": ww_attempts, "data_status": "ok"})
        else:
            st = "exhausted" if ww_attempts >= 3 else "failed"
            err_text = cmd_err or f"未生成 {ww_out.name}"
            state_write(ww_marker_path, {"status": st, "attempts": ww_attempts, "error": err_text})
            send_alert_email(f"[早盘扩展告警] {target_day} WW胜/双平计算失败", err_text)

    jc_data_status = "ok"
    if need_jc:
        if jc_out.is_file():
            jc_done = True
            jc_data_status = "missing_data" if state_read(jc_out).get("status") == "missing_data" else "ok"
            state_write(jc_marker_path, {"status": "computed", "attempts": jc_attempts, "data_status": jc_data_status})
            if jc_data_status == "missing_data":
                send_alert_email(f"[早盘扩展告警] {target_day} 竞彩输入缺失", "本期没有合规竞彩批次；已停止竞彩重试，并发布已生成的 ww 文件。")
        else:
            st = "exhausted" if jc_attempts >= 3 else "failed"
            err_text = cmd_err or f"未生成 {jc_out.name}"
            state_write(jc_marker_path, {"status": st, "attempts": jc_attempts, "error": err_text})
            send_alert_email(f"[早盘扩展告警] {target_day} 竞彩2串1计算失败", err_text)
    elif jc_done and jc_out.is_file():
        jc_data_status = "missing_data" if state_read(jc_out).get("status") == "missing_data" else "ok"

    overall = "computed" if (ww_done and jc_done) else ("partial" if (ww_done or jc_done) else "failed")
    state_write(agg_marker_path, {
        "status": overall,
        "attempts": max(ww_attempts, jc_attempts),
        "data_status": jc_data_status,
        "ww_ok": ww_done,
        "jc_ok": jc_done,
    })
    return ww_done and jc_done


def run_refresh(slot: str, target_day: date, *, draw_num: str | None = None) -> None:
    """按采集、预测、保存独立档期快照和发布的顺序执行。"""
    python = [sys.executable, "-B"]
    SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    if slot in ("zc", "zc_prize", "zc_scan", "zc_score"):
        publish_command = [*python, "code/app/publish_to_modelscope.py", "--slot", "manual",
                           "--date", target_day.isoformat(), "--no-alert"]
        if os.getenv("SKIP_MODELSCOPE_UPLOAD", "").lower() in ("1", "true", "yes"):
            publish_command.append("--local-only")
        if slot == "zc" and not (draw_num and (SNAPSHOTS / f"zc_issue_{draw_num}.json").is_file()):
            _collect_presnap(target_day, slot)
            run_command([*python, "code/ingest/sync_sporttery_onsale.py", "--best-effort"], timeout=45)
            run_command([*python, "code/ingest/sync_sporttery_zc.py", "--mode", "onsale", "--best-effort"], timeout=45)
            cmd = [*python, "-m", "model.pipelines.predict_addons", "--zc-issue", draw_num or "AUTO"]
            run_command(cmd, timeout=180)
        elif slot == "zc_score":
            run_command([*python, "-m", "model.pipelines.predict_addons", "--zc-scores"], timeout=150)
        elif slot != "zc":
            # 12:05 巡检同时回填晚到的官方结果，并将新一期预告发布到看板。
            mode = "all" if slot == "zc_scan" else "draws"
            run_command([*python, "code/ingest/sync_sporttery_zc.py", "--mode", mode, "--best-effort"], timeout=45)
            run_command([*python, "-m", "model.pipelines.predict_addons", "--settle"], timeout=120)
            if slot == "zc_scan":
                try:
                    _alert_zc_team_name_mismatches(target_day)
                except Exception as exc:
                    print(f"[警告] {target_day} zc_scan 队名失配巡检异常（不阻断发布）：{exc}", flush=True)
        run_command(publish_command, timeout=300)
        print(f"{target_day} {slot} 传统足彩刷新完成。", flush=True)
        return
    if slot == "settle":
        _run_light_settle()
        publish_command = [*python, "code/app/publish_to_modelscope.py", "--slot", "manual",
                           "--date", target_day.isoformat(), "--no-alert"]
        if os.getenv("SKIP_MODELSCOPE_UPLOAD", "").lower() in ("1", "true", "yes"):
            publish_command.append("--local-only")
        run_command(publish_command, timeout=300)
        _m06_sidecar("settlement")
        print(f"{target_day} settle 看板刷新完成。", flush=True)
        return
    snapshot = SNAPSHOTS / f"{slot}_{target_day}.csv"
    status_path = SNAPSHOTS / f"run_status_{target_day}.json"
    publish_command = [*python, "code/app/publish_to_modelscope.py", "--slot", slot,
                       "--date", target_day.isoformat(), "--no-alert"]
    if os.getenv("SKIP_MODELSCOPE_UPLOAD", "").lower() in ("1", "true", "yes"):
        publish_command.append("--local-only")
    phase = "采集赛前快照"
    started_utc = _utc_stamp()
    scheduled_utc = os.getenv("CLOUD_SCHEDULED_AT_UTC") or started_utc
    addon_recovery = False
    refreshed_settlements = False
    presnap_warnings: tuple[str, ...] = ()
    try:
        saved_status = state_read(status_path)
        previous = saved_status.get(slot, {})
        receipt = dict(previous.get("wave_receipt") or {})
        if previous.get("pending_publish"):
            receipt.setdefault("scheduled_at_utc", scheduled_utc)
            receipt.setdefault("started_at_utc", started_utc)
        else:
            receipt.update({"scheduled_at_utc": scheduled_utc, "started_at_utc": started_utc})
        addons_marker = SNAPSHOTS / f"addons_status_{target_day}.json"
        if (slot == "early" and isinstance(saved_status.get("early"), dict)
                and saved_status["early"].get("status") == "success"
                and state_read(addons_marker).get("status") in ("failed", "partial", "computed", "pending_publish")):
            # 已成功的主早盘只恢复扩展计算/发布；发布失败时复用算好的扩展文件，不再重算。
            addon_recovery = True
        # 先识别独立恢复任务，再做权限预检，避免预检失败覆盖已成功的主早盘状态。
        _check_write_access((SNAPSHOTS, PICKS_DIR, DEFAULT_DB))
        if addon_recovery:
            addon_state = state_read(addons_marker)
            if addon_state.get("status") in ("failed", "partial"):
                if not _run_early_addons_best_effort(target_day):
                    addon_state = state_read(addons_marker)
                    if addon_state.get("status") in ("failed", "partial"):
                        raise RuntimeError("扩展恢复计算失败，等待独立调度重试")
                    return
                addon_state = state_read(addons_marker)
            if addon_state.get("status") in ("computed", "pending_publish"):
                try:
                    run_command(publish_command, timeout=300)
                except Exception:
                    publish_attempts = int(addon_state.get("publish_attempts", 0)) + 1
                    retry_state = "pending_publish" if publish_attempts < 3 else "exhausted"
                    state_write(addons_marker, {**state_read(addons_marker), "status": retry_state,
                                                "publish_attempts": publish_attempts})
                    raise
                state_write(addons_marker, {**state_read(addons_marker), "status": "ok", "publish_attempts": 0})
            return
        if slot in ("early", "live") and isinstance(previous, dict) and previous.get("pending_publish") and snapshot.is_file():
            # 已完成的早盘合同或同一临场波次只重发快照，不能吞掉后续新波次。
            publish_only = slot == "early"
            if slot == "live":
                pending_wave = previous.get("pending_publish_wave")
                now = datetime.now(BJT)
                # 波次表记录触发时间，快照记录开球时间，统一后再比较。
                current_waves = [trigger + timedelta(minutes=20) for trigger in live_wave_times(DEFAULT_DB, target_day).values()
                                 if trigger <= now < trigger + timedelta(minutes=20)]
                publish_only = not current_waves or not pending_wave or max(current_waves) <= parse_utc(pending_wave)
            phase = "发布看板数据"
            previous["wave_receipt"] = receipt
            previous.update(status="success", error=None)
            state_write(status_path, saved_status)
            run_command(publish_command, timeout=300)
            saved_status = state_read(status_path)
            previous = saved_status.get(slot, previous)
            previous.pop("pending_publish", None)
            previous.pop("pending_publish_wave", None)
            if slot == "early" and state_read(addons_marker).get("status") == "computed":
                state_write(addons_marker, {**state_read(addons_marker), "status": "ok"})
            state_write(status_path, saved_status)
            if publish_only:
                return
        with tempfile.TemporaryDirectory(prefix="refresh_", dir=SNAPSHOTS) as folder:
            staged = Path(folder) / snapshot.name
            # 定稿与恢复截止沿用云端自动任务边界，保留手工入口。
            early = slot == "early" and os.getenv("CLOUD_MANAGES_FAILURE_ALERT") == "1"
            now = datetime.now(BJT)
            early_anchor = datetime.combine(target_day, time(18, 55), BJT)
            collect_deadline = early_anchor + timedelta(minutes=5)
            recovery_deadline = early_anchor + timedelta(minutes=20)
            late_recovery = early and now >= collect_deadline
            historical_retry = early and (late_recovery or previous.get("status") == "failed")
            if early and now < early_anchor:
                raise RuntimeError("早盘任务早于 18:55 采集窗口")
            if early and late_recovery and now >= recovery_deadline:
                raise RuntimeError("早盘失败且超过 19:15 恢复计算截止时间")
            frozen_at = _frozen_presnap_time(target_day) if early and late_recovery else None
            if late_recovery and frozen_at is None:
                raise RuntimeError("19:00 后没有合规的早盘冻结输入，禁止采集或补算")
            if not late_recovery:
                # 早盘和临场都将 ESPN/API-Football 非阻断告警写入本档期状态。
                espn_status = Path(folder) / "espn_status.json" if slot in ("early", "live") else None
                _collect_presnap(target_day, slot, espn_status)
                if espn_status is not None:
                    presnap_warnings = tuple(state_read(espn_status).get("warnings", ()))
                frozen_at = _frozen_presnap_time(target_day) if early else None
            receipt["presnap_done_at_utc"] = _utc_stamp()
            receipt["presnap_seconds"] = _wave_duration(receipt, "started_at_utc", "presnap_done_at_utc")
            if early and frozen_at is None:
                raise RuntimeError("早盘赛前采集未生成有效冻结批次")
            phase = "运行现役模型"
            as_of = frozen_at if early else datetime.now(BJT)
            command = [*python, "-m", "model.pipelines.predict_daily", "--date", target_day.isoformat(),
                       "--engine", "v2", "--track", slot, "--no-report", "--as-of-utc",
                       as_of.astimezone(timezone.utc).isoformat(), "--csv-out", str(staged)]
            if not historical_retry and (not early or datetime.now(BJT) < collect_deadline):
                command.append("--fetch-oddspapi")
            if slot == "early":
                # 早盘使用早盘模型轨并写入正式台账；临场轨单独打分，不覆盖早盘台账。
                command.append("--record")
            timeout = 1200
            if early:
                timeout = min(timeout, max(1, int((recovery_deadline - datetime.now(BJT)).total_seconds())))
            run_command(command, timeout=timeout)
            receipt.pop("m06", None)  # 新计算不能沿用上一波的私有归档身份。
            if os.getenv("V4_M06_ARCHIVE_ROOT"):
                _m06_attach_prediction(receipt, staged, as_of, slot, target_day,
                                       handoffs=SNAPSHOTS/"audit"/"m06_handoff"/"big5")
            receipt["predict_done_at_utc"] = _utc_stamp()
            receipt["predict_seconds"] = _wave_duration(receipt, "presnap_done_at_utc", "predict_done_at_utc")
            if early and datetime.now(BJT) > recovery_deadline:
                raise RuntimeError("早盘恢复计算超过 19:15 截止时间")
            phase = "保存档期快照"
            if not staged.exists():
                # 缺少输出文件视为异常，不用空档覆盖已发布快照；外层会记录失败状态并告警。
                raise RuntimeError("现役模型未生成档期 CSV")
            staged_scores = staged.with_name(f"{staged.stem}_scores.csv")
            scores_target = SNAPSHOTS / f"{slot}_{target_day}_scores.csv"
            def _rewrite_csv(csv_path: Path, rows: list[dict]) -> None:
                with csv_path.open(encoding="utf-8-sig", newline="") as stream:
                    fields = list(csv.DictReader(stream).fieldnames or ())
                merged_fields = list(dict.fromkeys(fields + [key for row in rows for key in row]))
                with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=merged_fields)
                    writer.writeheader()
                    writer.writerows(rows)

            fresh = read_rows(staged)
            fresh_scores: list[dict] = read_rows(staged_scores) if staged_scores.is_file() else []
            blocked_early_ids: set[str] = set()
            if slot == "live":
                wave_times = live_wave_times(DEFAULT_DB, target_day)
                # 预测入口会产出整日选单；快照与评分均只收已到波次的场次，历史行仍按 T-20 保留。
                fresh = [row for row in fresh if due_for_live(
                    target_day, parse_utc(row["kickoff_utc"]), as_of, row.get("match_id", ""), wave_times,
                )]
                if staged_scores.is_file():
                    fresh_scores = [row for row in fresh_scores if due_for_live(
                        target_day, parse_utc(row["kickoff_utc"]), as_of, row.get("match_id", ""), wave_times,
                    )]
                fresh_keys = {_snapshot_key(row) for row in fresh}
                fresh_score_keys = {_snapshot_key(row) for row in fresh_scores}
                fresh_scored_matches = {
                    normalize_fixture_id(row.get("match_id") or row.get("fixture_id"))
                    for row in fresh_scores
                    if normalize_fixture_id(row.get("match_id") or row.get("fixture_id"))
                }
                fresh_pick_tracks = {
                    (
                        normalize_fixture_id(row.get("match_id") or row.get("fixture_id")),
                        str(row.get("signal_track") or "main").strip() or "main",
                    )
                    for row in fresh
                    if normalize_fixture_id(row.get("match_id") or row.get("fixture_id"))
                }
                # 已开赛合同永久保留；未开赛合同若本波已重评分或同赛道已重出新线，则由本波替换，杜绝变盘残留双线。
                past = []
                if snapshot.is_file():
                    for row in read_rows(snapshot):
                        if _snapshot_key(row) in fresh_keys:
                            continue
                        if parse_utc(row["kickoff_utc"]) <= as_of:
                            past.append(row)
                            continue
                        mid = normalize_fixture_id(row.get("match_id") or row.get("fixture_id"))
                        row_track = str(row.get("signal_track") or "main").strip() or "main"
                        if mid not in fresh_scored_matches and (mid, row_track) not in fresh_pick_tracks:
                            past.append(row)
                _rewrite_csv(staged, past + fresh)
                if staged_scores.is_file():
                    past_scores = [row for row in read_rows(scores_target)
                                   if _snapshot_key(row) not in fresh_score_keys] if scores_target.is_file() else []
                    _rewrite_csv(staged_scores, past_scores + fresh_scores)
            elif slot == "early":
                # 18:55 早盘若排队到开球后才完成，或临场已先确认该场，不再作为新鲜早盘推出。
                live_path = SNAPSHOTS / f"live_{target_day}.csv"
                confirmed_ids = {
                    normalize_fixture_id(row.get("match_id") or row.get("fixture_id"))
                    for path in (live_path, SNAPSHOTS / f"live_{target_day}_scores.csv")
                    if path.is_file()
                    for row in read_rows(path)
                }
                actual_now = datetime.now(BJT)
                if target_day == sales_date(actual_now):
                    blocked_early_ids = {
                        normalize_fixture_id(row.get("match_id") or row.get("fixture_id"))
                        for row in fresh + (read_rows(snapshot) if snapshot.is_file() else [])
                        if parse_utc(row["kickoff_utc"]) <= actual_now
                        or normalize_fixture_id(row.get("match_id") or row.get("fixture_id")) in confirmed_ids
                    }
                    keep_early = lambda row: (
                        parse_utc(row["kickoff_utc"]) > actual_now
                        and normalize_fixture_id(row.get("match_id") or row.get("fixture_id")) not in confirmed_ids
                    )
                    fresh = [row for row in fresh if keep_early(row)]
                    fresh_scores = [row for row in fresh_scores if keep_early(row)]
                    if blocked_early_ids:
                        # 清掉早盘旧快照里同场已临场确认/已开球的合同，避免重新发布时状态退回早盘。
                        retained = {
                            _snapshot_key(row): row for row in read_rows(snapshot)
                            if normalize_fixture_id(row.get("match_id") or row.get("fixture_id")) not in blocked_early_ids
                        } if snapshot.is_file() else {}
                        retained.update({_snapshot_key(row): row for row in fresh})
                        _rewrite_csv(staged, list(retained.values()))
                        if staged_scores.is_file():
                            retained_scores = {
                                _snapshot_key(row): row for row in read_rows(scores_target)
                                if normalize_fixture_id(row.get("match_id") or row.get("fixture_id")) not in blocked_early_ids
                            } if scores_target.is_file() else {}
                            retained_scores.update({_snapshot_key(row): row for row in fresh_scores})
                            _rewrite_csv(staged_scores, list(retained_scores.values()))
            if slot in ("early", "live"):
                _alert_card_ref_blocked(target_day, slot, fresh_scores, status_path)
            if staged_scores.is_file():
                os.replace(staged_scores, scores_target)
            if slot == "live":
                _alert_live_anomalies(
                    target_day, as_of, wave_times, SNAPSHOTS / f"early_{target_day}.csv", fresh_scores, fresh,
                    tuple(state_read(espn_status).get("warnings", ())),
                )
            tables = PICKS_DIR / "v2_tables"
            for name in ("v2_decisions.csv", "v2_settlements.csv"):
                exported = Path(folder) / "v2_tables" / name
                if exported.is_file():
                    tables.mkdir(parents=True, exist_ok=True)
                    os.replace(exported, tables / name)
            # 真无赛程可能来自跨日改期，已有早盘合同仍留在原销售日供发布跟踪。
            if not (slot == "early" and not fresh and not fresh_scores
                    and snapshot.is_file() and read_rows(snapshot) and not blocked_early_ids):
                os.replace(staged, snapshot)
        if slot == "early":
            _run_early_addons_best_effort(target_day)
        if slot in ("early", "live") and _has_finished_picks(target_day, as_of):
            try:
                _run_light_settle()
                refreshed_settlements = True
            except Exception as exc:
                print(f"赛后顺带结算失败（{type(exc).__name__}），继续发布推单。", file=sys.stderr, flush=True)
        # 先落运行台账，让紧接着启动的发布脚本立即读到本次完成状态。
        raw_status = state_read(status_path) if status_path.is_file() else {}
        status_doc = {k: v for k, v in raw_status.items() if k != "jobs"}
        status_doc["sales_date"] = target_day.isoformat()
        prev_slot = status_doc.get(slot, {}) if isinstance(status_doc.get(slot), dict) else {}
        picks = []
        for row in read_rows(snapshot):
            decision = row.get("decision_type", "")
            stake = row.get("stake_units", "")
            if decision and decision not in ("official_pick", "reference_pick"):
                continue
            if stake not in (None, ""):
                try:
                    if not float(stake) > 0:
                        continue
                except (TypeError, ValueError):
                    continue
            picks.append(row)
        success_status = {
            "status": "success", "at_bjt": as_of.isoformat(timespec="seconds"),
            "pick_count": len(picks), "error": None,
        }
        if presnap_warnings:
            success_status["presnap_warnings"] = list(presnap_warnings)
        receipt["scheduled_at_utc"] = scheduled_utc
        receipt.setdefault("started_at_utc", started_utc)
        success_status["wave_receipt"] = receipt
        if slot == "live":
            # 用已落盘临场快照的唯一开球时刻统计真实完成波次，绝不用动态缩水的 upcoming_fixtures 截断。
            live_kos = [
                parse_utc(row["kickoff_utc"])
                for path in (SNAPSHOTS / f"live_{target_day}_scores.csv", snapshot)
                if path.is_file()
                for row in read_rows(path)
                if row.get("kickoff_utc")
            ]
            scored_waves = distinct_wave_count(live_kos)
            previous_count = int(prev_slot.get("waves_done", 0))
            success_status["waves_done"] = max(previous_count, scored_waves)
            success_status["waves_scanned_matches"] = len({_snapshot_key(row)[0] for row in fresh_scores})
            scanned_wave_times = [
                parse_utc(row["kickoff_utc"]) - timedelta(minutes=20)
                for row in fresh_scores if row.get("kickoff_utc")
            ]
            wave_at = max(scanned_wave_times).astimezone(BJT) if scanned_wave_times else as_of
            success_status["last_wave"] = {
                "at_bjt": wave_at.isoformat(timespec="minutes"),
                "scanned_matches": success_status["waves_scanned_matches"],
                "main_confirmed_count": sum(
                    row.get("signal_track") != "corner_solo" and row.get("decision_type") == "official_pick"
                    for row in fresh
                ),
                "corner_added_count": sum(row.get("signal_track") == "corner_solo" for row in fresh),
            }
        if slot in ("early", "live"):
            # 上传期间即使调度进程被终止，下次也能直接从已安装的快照续发。
            success_status["pending_publish"] = True
            if slot == "live":
                pending_kickoffs = [parse_utc(row["kickoff_utc"]) for row in fresh_scores if row.get("kickoff_utc")]
                if pending_kickoffs:
                    success_status["pending_publish_wave"] = max(pending_kickoffs).isoformat()
        status_doc[slot] = success_status
        print(json.dumps({"event": "wave_stage", "slot": slot, **receipt}, ensure_ascii=False), flush=True)
        state_write(SNAPSHOTS / f"run_status_{target_day}.json", status_doc)
        phase = "发布看板数据"
        run_command(publish_command, timeout=300)
        if slot == "early" and state_read(addons_marker).get("status") == "computed":
            state_write(addons_marker, {**state_read(addons_marker), "status": "ok"})
        if slot in ("early", "live"):
            # 发布脚本会更新 Feed/上传时间戳；先重读再清掉待发标记，避免覆盖新台账。
            status_doc = state_read(status_path)
            success_status = status_doc.get(slot, success_status)
            success_status.pop("pending_publish", None)
            success_status.pop("pending_publish_wave", None)
            status_doc[slot] = success_status
            state_write(status_path, status_doc)
        if refreshed_settlements:
            _m06_sidecar("settlement")
    except Exception as exc:
        # 保留原始异常细节，云调度器会将子任务 stderr 带入失败邮件。
        print(f"{target_day} {slot} {phase}失败（{type(exc).__name__}: {exc}）", file=sys.stderr, flush=True)
        if addon_recovery:
            if os.getenv("CLOUD_MANAGES_FAILURE_ALERT") != "1":
                send_alert_email(f"[早盘扩展告警] {target_day} 发布失败", f"{exc}")
            raise RuntimeError(f"扩展恢复发布失败（{type(exc).__name__}）") from None
        raw_status = state_read(status_path) if status_path.is_file() else {}
        status_doc = {k: v for k, v in raw_status.items() if k != "jobs"}
        status_doc["sales_date"] = target_day.isoformat()
        prev_slot = status_doc.get(slot, {}) if isinstance(status_doc.get(slot), dict) else {}
        failed_status = {
            "status": "failed", "at_bjt": datetime.now(BJT).isoformat(timespec="seconds"),
            "pick_count": prev_slot.get("pick_count", 0),
            "error": f"{phase}失败（{type(exc).__name__}）",
        }
        if "waves_done" in prev_slot:
            failed_status["waves_done"] = prev_slot["waves_done"]
        if slot in ("early", "live") and receipt:
            failed_status["wave_receipt"] = receipt
        if slot in ("early", "live") and phase == "发布看板数据" and snapshot.is_file():
            failed_status["pending_publish"] = True
            if slot == "live" and prev_slot.get("pending_publish_wave"):
                failed_status["pending_publish_wave"] = prev_slot["pending_publish_wave"]
        status_doc[slot] = failed_status
        state_write(status_path, status_doc)
        if os.getenv("CLOUD_MANAGES_FAILURE_ALERT") != "1":
            send_alert_email(
                f"[足球调度异常] {target_day} {slot} {phase}失败",
                f"销售日 {target_day} 档期 {slot} 在「{phase}」阶段异常退出：{type(exc).__name__}: {exc}",
            )
        raise RuntimeError(f"{phase}失败（{type(exc).__name__}）") from None
    print(f"{target_day} {slot} 看板刷新完成。", flush=True)


def refresh_due(db_path: Path, target_day: date, *, now: datetime) -> None:
    plan = build_plan(db_path, target_day)
    state = state_read(STATE_PATH)
    jobs = state.setdefault("jobs", {})
    # 同一轮的同档位波次复用一次预测；失败时留待下一次守护轮询重试。
    processed = set()
    due = [job for job in plan if job["at"] <= now < job["expires_at"]
           and not (isinstance(jobs.get(job["job_key"]), dict)
                    and jobs[job["job_key"]].get("status") == "success")]
    for job in due:
        if job["job_key"] in processed or (isinstance(jobs.get(job["job_key"]), dict)
                and jobs[job["job_key"]].get("status") == "success") \
                or datetime.now(BJT) >= job["expires_at"]:
            continue
        # 同时到期的停售档和赛程波次复用一次全销售日推理。
        batch = [ready for ready in due if ready["slot"] == job["slot"]]
        status = "success"
        try:
            run_refresh(job["slot"], target_day)
        except RuntimeError as exc:
            status = "failed"
            report_failure(f"{target_day} {job['trigger']}，{exc}。")
        for ready in batch:
            jobs[ready["job_key"]] = {"status": status, "finished_at": datetime.now(BJT).isoformat()}
            processed.add(ready["job_key"])
        oldest = (target_day - timedelta(days=7)).isoformat()
        state["jobs"] = {key: value for key, value in jobs.items() if key.split(":")[1] >= oldest}
        state_write(STATE_PATH, state)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true", help="只读打印当前销售日触发时间表")
    modes.add_argument("--once", action="store_true", help="立即运行指定档位一次")
    modes.add_argument("--daemon", action="store_true", help="常驻检查动态排程")
    parser.add_argument("--slot", choices=("early", "live", "settle", "zc", "zc_prize", "zc_scan", "zc_score"), help="配合 --once 使用")
    parser.add_argument("--draw-num", type=str, default=None, help="配合 --slot zc 指定传足期号")
    parser.add_argument("--date", type=date.fromisoformat, help="只读排程或单次任务的销售日")
    args = parser.parse_args(argv)
    if args.once != bool(args.slot):
        parser.error("--once 与 --slot 必须一起使用")
    if args.daemon and args.date:
        parser.error("--daemon 自动滚动销售日，不能指定 --date")
    target_day = args.date or sales_date(datetime.now(BJT))
    if args.dry_run:
        print_plan(build_plan(DEFAULT_DB, target_day))
        return 0

    try:
        load_env()
        with file_lock(LOCK_PATH) as acquired:
            if not acquired:
                print("已有本机刷新进程持锁。", file=sys.stderr)
                return 1
            if args.once:
                run_refresh(args.slot, target_day, draw_num=args.draw_num)
                return 0
            print("本机刷新守护已启动，使用 Ctrl+C 退出。", flush=True)
            plan_failed = False
            while True:
                now = datetime.now(BJT)
                try:
                    # 复用云端锁的遗留锁恢复机制，常驻进程主动刷新持锁时间。
                    LOCK_PATH.touch()
                    refresh_due(DEFAULT_DB, sales_date(now), now=now)
                    if time(11, 15) <= now.time() < time(12):
                        # 当日 12:00 后的首批比赛，其 T-20 可能早于销售日切换点。
                        refresh_due(DEFAULT_DB, now.date(), now=now)
                    plan_failed = False
                except Exception as exc:
                    if not plan_failed:
                        report_failure(f"本机排程检查失败（{type(exc).__name__}）。")
                        plan_failed = True
                current = datetime.now(BJT)
                clock.sleep(60 - current.second - current.microsecond / 1_000_000)
    except KeyboardInterrupt:
        print("本机刷新已退出。")
        return 0
    except Exception as exc:
        detail = str(exc) if args.once and type(exc) is RuntimeError else type(exc).__name__
        report_failure(f"本机刷新失败（{args.slot or '守护'}，{detail}）。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
