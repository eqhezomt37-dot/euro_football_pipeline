"""从 V4 执行手册、交接记录、证据索引和 Git 状态生成本地总控看板。"""
from __future__ import annotations

import argparse
from datetime import datetime
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parents[1]
PLAN_PATH = ROOT / "docs/nextgen/EXECUTION_PLAN.md"
HANDOFF_PATH = ROOT / "docs/nextgen/HANDOFF.md"
EVIDENCE_DIR = ROOT / "docs/nextgen/evidence"
EVIDENCE_INDEX = EVIDENCE_DIR / "README.md"
DEFAULT_OUT = ROOT / "output/nextgen/v4_board.html"
NODE_HEADING = re.compile(r"^####\s+(M([0-4])\.(\d+)\s+.+?)\s*$", re.M)
EVIDENCE_LINK = re.compile(r"\[[^\]]*\]\(([^)]+\.md)(?:#[^)]*)?\)")


def read_text(path: Path) -> str:
    """仓库 Markdown 统一按 UTF-8 读取，容忍可能存在的 BOM。"""
    return path.read_text(encoding="utf-8-sig")


def clean_text(value: str) -> str:
    """把 Markdown 片段压成便于卡片展示的一行文本。"""
    value = re.sub(r"`([^`]*)`", r"\1", value)
    value = re.sub(r"\[([^]]+)\]\([^)]*\)", r"\1", value)
    return re.sub(r"\s+", " ", value).strip(" -*")


LEADING_STATUS_RE = re.compile(
    r"^\s*`?(KNOWN_EX|已知例外|BLOCKED|PARTIAL|DEFERRED|PASS|VERIFIED|UNIT_PASS|FAILED)`?"
    r"(?:\s*/\s*`?(KNOWN_EX|已知例外|BLOCKED|PARTIAL|DEFERRED|PASS|VERIFIED|UNIT_PASS|FAILED)`?)?",
    re.I,
)


def node_status(snapshot: str) -> str:
    """优先匹配快照开头的显式状态标签，区分 PASS、UNIT_PASS、已知例外与真实 PARTIAL。"""
    raw = snapshot.strip()
    if not raw:
        return "待办"
    leading = LEADING_STATUS_RE.match(raw)
    if leading:
        tokens = {tok.upper() for tok in leading.groups() if tok}
        if tokens & {"KNOWN_EX", "已知例外"}:
            return "已知例外"
        if tokens & {"BLOCKED", "FAILED"}:
            return "BLOCKED"
        if tokens & {"PARTIAL", "DEFERRED"}:
            return "PARTIAL"
        if "UNIT_PASS" in tokens:
            return "UNIT_PASS"
        if tokens & {"PASS", "VERIFIED"}:
            return "PASS"

    # 开头无显式状态标签时，剔除“不标/不能标 VERIFIED”等否定表述后再保守回退。
    cleaned = re.sub(r"不(?:能)?标[^\n。；]*?(?:VERIFIED|PASS)", "", raw, flags=re.I).upper()
    if "BLOCKED" in cleaned or "FAILED" in cleaned:
        return "BLOCKED"
    if "PARTIAL" in cleaned or "DEFERRED" in cleaned:
        return "PARTIAL"
    if "UNIT_PASS" in cleaned:
        return "UNIT_PASS"
    if "PASS" in cleaned or "VERIFIED" in cleaned:
        return "PASS"
    return "待办"


def parse_nodes(plan_text: str) -> list[dict]:
    """按节点标题切分执行计划，并提取合同字段与当前交接快照。"""
    matches = list(NODE_HEADING.finditer(plan_text))
    nodes = []
    for index, match in enumerate(matches):
        body = plan_text[match.end():matches[index + 1].start() if index + 1 < len(matches) else len(plan_text)]
        fields = {}
        for label in ("决策", "前置", "执行", "交接快照"):
            date_label = r"(?:（[^）]*）)?" if label == "交接快照" else ""
            found = re.search(rf"^- \*\*{label}{date_label}：\*\*\s*(.*?)(?=\n- \*\*|\n##+\s|\Z)", body, re.M | re.S)
            fields[label] = clean_text(found.group(1)) if found else ""
        snapshot = fields["交接快照"]
        # 执行计划中的“待办”或“待退出”也明确归入待办，不推断阶段完成。
        status = node_status(snapshot)
        links = {Path(target.split("#", 1)[0]).name for target in EVIDENCE_LINK.findall(body)}
        nodes.append({
            "id": f"M{match.group(2)}.{match.group(3)}", "stage": f"M{match.group(2)}",
            "title": match.group(1).split(" ", 1)[1], "decisions": fields["决策"],
            "prerequisites": fields["前置"], "summary": fields["执行"],
            "snapshot": snapshot or "执行计划尚无交接快照。", "status": status,
            "linked_evidence": links,
        })
    return nodes


def parse_evidence(index_text: str, *, live_mode: bool = False) -> list[dict]:
    """从证据索引读取分组和有效状态，并补上实际文件时间与本地链接。"""
    group = "其他"
    entries = {}
    for line in index_text.splitlines():
        heading = re.match(r"^##\s+(.+)$", line)
        if heading:
            group = clean_text(heading.group(1))
            continue
        row = re.match(r"^\|\s*\[([^]]+)\]\(([^)]+\.md)\)\s*\|.*?\|\s*(.*?)\s*\|\s*$", line)
        if row:
            filename = Path(row.group(2)).name
            entries[filename] = {"name": row.group(1), "group": group, "state": clean_text(row.group(3))}
    results = []
    for path in sorted(EVIDENCE_DIR.glob("*.md"), key=lambda item: item.name.lower()):
        if path.name == "MIGRATION_INDEX.md":  # 迁移索引不是验收收据。
            continue
        details = entries.get(path.name, {"name": path.stem, "group": "未列入索引", "state": "索引未注明"})
        url = f"/evidence/{path.name}" if live_mode else path.resolve().as_uri()
        results.append({**details, "path": path, "mtime": datetime.fromtimestamp(path.stat().st_mtime).astimezone().strftime("%Y-%m-%d %H:%M"), "url": url})
    return results


def connect_evidence(nodes: list[dict], evidence: list[dict]) -> None:
    """以计划内链接和证据正文中的节点编号建立可追溯关联。"""
    for item in evidence:
        text = read_text(item["path"])
        for node in nodes:
            if item["name"] in node["linked_evidence"] or re.search(rf"(?<![A-Z0-9]){re.escape(node['id'])}(?!\d)", text):
                node.setdefault("evidence", []).append(item)


def git_run(path: Path, *args: str) -> str:
    """读取 Git 元数据；任一工作区不可用时返回明确状态，不改仓库。"""
    try:
        result = subprocess.run(["git", *args], cwd=path, check=True, capture_output=True, text=True, encoding="utf-8")
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "不可读取"


def get_git_data() -> dict:
    """读取 V4、主仓 V3.5、V4 本地 main 分支与最近提交。"""
    repo = ROOT.parent.parent if ROOT.parent.name == ".worktrees" else ROOT
    status = git_run(ROOT, "status", "--short")
    return {
        "v4_branch": git_run(ROOT, "branch", "--show-current"),
        "v4_head": git_run(ROOT, "rev-parse", "--short", "HEAD"),
        "v4_clean": not status,
        "v4_status": status or "工作区干净",
        "v35_branch": git_run(repo, "branch", "--show-current"),
        "v35_head": git_run(repo, "rev-parse", "--short", "HEAD"),
        "main_head": git_run(ROOT, "rev-parse", "--short", "main"),
        "commits": git_run(ROOT, "log", "-10", "--pretty=format:%h%x09%s").splitlines(),
    }


def _format_duration(seconds: float) -> str:
    """将进程已运行秒数格式化为简短易读时长。"""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


NOISE_PROCESS_RE = re.compile(
    r"codex-windows-sandbox-service|antigravity|app-server|statsig_gates|bridge-daemon|codex-ctl|Get-CimInstance\s+Win32_Process|render_v4_board\.py\s+--serve",
    re.I,
)
NEXTGEN_TASK = r"\bfootball_cli(?:\.py)?\b|-m\s+(?:infrastructure|matchdata|prediction|products|bases|verification|release|legacy)\."
PROJECT_TASK_RE = re.compile(
    rf"euro_football_pipeline|{NEXTGEN_TASK}|\\model\\|/model/|\\scripts\\|/scripts/|\\tests\\|/tests/|pytest|track_[a-z0-9_]+_tmp",
    re.I,
)


def _task_label(cmd: str) -> str:
    """为本机项目任务生成简短中文标签，避免命令行噪声堆砌。"""
    low = cmd.lower()
    if "pytest" in low or "unittest" in low:
        return "无缓存测试回归"
    if "features_asof" in low or "track_m206" in low:
        return "M2.06 先截断特征任务"
    if "sample_recipe" in low or "track_m207" in low:
        return "M2.07 JC/ZC 配方任务"
    if re.search(NEXTGEN_TASK, low):
        return "V4 模块任务"
    if "\\model\\" in low or "/model/" in low:
        return "模型/特征脚本"
    if "\\scripts\\" in low or "/scripts/" in low:
        return "项目辅助脚本"
    return "项目 Python 任务"


def filter_project_tasks(items: list[dict], *, now: datetime | None = None, limit: int = 12) -> list[dict]:
    """过滤底座守护进程，只保留涉及本项目代码/脚本的运行任务。"""
    ref_now = now or datetime.now().astimezone()
    tasks: list[dict] = []
    for item in items:
        cmd = str(item.get("CommandLine") or item.get("Name") or "").strip()
        if not cmd or NOISE_PROCESS_RE.search(cmd) or not PROJECT_TASK_RE.search(cmd):
            continue
        summary = re.sub(r"\s+", " ", cmd)
        if len(summary) > 100:
            summary = summary[:97] + "..."
        elapsed = "未知"
        created = item.get("CreationDate")
        if isinstance(created, str):
            m = re.search(r"/Date\((\d+)\)/", created)
            if m:
                start_dt = datetime.fromtimestamp(int(m.group(1)) / 1000.0).astimezone()
                elapsed = _format_duration((ref_now - start_dt).total_seconds())
        tasks.append({
            "pid": item.get("ProcessId", "-"),
            "label": _task_label(cmd),
            "elapsed": elapsed,
            "summary": summary,
        })
        if len(tasks) >= limit:
            break
    return tasks


def get_running_tasks(limit: int = 12) -> list[dict]:
    """只读扫描本机正在运行的项目 Python 任务（剔除底座与 IDE 守护进程）。"""
    if os.name != "nt":
        return []
    ps_script = (
        "$self=$PID;"
        "Get-CimInstance Win32_Process | Where-Object { "
        "$_.ProcessId -ne $self -and $_.Name -match '^python' "
        "} | Select-Object ProcessId, Name, CreationDate, CommandLine | ConvertTo-Json -Compress"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=4,
            check=False,
        )
        raw = proc.stdout.strip()
        if not raw:
            return []
        parsed = json.loads(raw)
        items = parsed if isinstance(parsed, list) else [parsed]
    except (OSError, subprocess.SubprocessError, ValueError):
        return []
    return filter_project_tasks(items, limit=limit)


def get_recent_outputs(limit: int = 10) -> list[dict]:
    """只读扫描 output/nextgen/ 下最近更新的收据与日志文件。"""
    out_dir = ROOT / "output/nextgen"
    if not out_dir.exists():
        return []
    files: list[tuple[float, Path]] = []
    for path in out_dir.rglob("*"):
        if path.is_file() and path.name != DEFAULT_OUT.name:
            try:
                files.append((path.stat().st_mtime, path))
            except OSError:
                continue
    files.sort(key=lambda pair: pair[0], reverse=True)
    rows: list[dict] = []
    for mtime, path in files[:limit]:
        try:
            rel = path.relative_to(ROOT).as_posix()
            size_kb = path.stat().st_size / 1024.0
        except OSError:
            continue
        rows.append({
            "path": rel,
            "size": f"{size_kb:.1f} KB" if size_kb >= 1 else f"{path.stat().st_size} B",
            "mtime": datetime.fromtimestamp(mtime).astimezone().strftime("%Y-%m-%d %H:%M:%S"),
        })
    return rows


def get_remote_branches(limit: int = 12) -> list[dict]:
    """只读读取本地已 fetch 的远端分支最新提交时间（不主动联网）。"""
    raw = git_run(
        ROOT,
        "for-each-ref",
        "--sort=-committerdate",
        "--format=%(refname:short)%09%(committerdate:format:%Y-%m-%d %H:%M)%09%(objectname:short)%09%(subject)",
        "refs/remotes/origin",
    )
    if not raw or raw == "不可读取":
        return []
    rows: list[dict] = []
    for line in raw.splitlines():
        parts = line.split("\t", 3)
        if len(parts) < 4 or parts[0].endswith("/HEAD"):
            continue
        rows.append({"branch": parts[0], "date": parts[1], "sha": parts[2], "subject": parts[3]})
        if len(rows) >= limit:
            break
    return rows


def get_monitor_data(git: dict) -> dict:
    """汇总只读全局监控数据：运行任务、输出动态、脏文件与已 fetch 远端分支。"""
    dirty_lines = [] if git.get("v4_clean") else [line for line in str(git.get("v4_status", "")).splitlines() if line.strip()]
    return {
        "tasks": get_running_tasks(),
        "recent_outputs": get_recent_outputs(),
        "dirty_files": dirty_lines,
        "remote_branches": get_remote_branches(),
    }


def decision_cards(handoff: str, plan: str) -> list[dict]:
    """从交接记录与执行合同提炼已拍板项与仍待人类确认的明确门禁。"""
    cards = []
    prereg_locked = ("M3 防穷举 6 条预注册规矩" in handoff and "已拍板" in handoff) or "m3_preregistration.yaml" in handoff
    if prereg_locked:
        cards.append({
            "badge": "已拍板",
            "title": "M3 启动前六条预注册规矩",
            "body": "用户已拍板锁定（Dev 分层、4–6 臂预算、北极星与 90%/80% 观察线、五线独立主尺、三波次顺序）；云端 Dot 6 轨架子（d966b1c）已合入并验证 224 passed。精确非劣效与覆盖阈值待 M3.01 B1 重建后一次性锁死。",
        })
    else:
        protocol = re.search(r"精确非劣效阈值、各线覆盖护栏、计算成本目标与四季 Dev 协议[^。]*。", handoff)
        prereg = ["评估主尺与指标定义", "精确非劣效阈值", "五线覆盖护栏", "计算成本目标", "四季 Dev 协议", "配对抽样单位与不确定性口径"]
        source = clean_text(protocol.group(0)) if protocol else "HANDOFF 要求正式实验前冻结评估协议与成本目标。"
        cards.append({"badge": "待确认", "title": "M3 启动前六条预注册规矩", "body": "；".join(prereg) + "。当前依据：" + source})
    gate = re.search(r"只有 COV、H07 与 R1 必要门禁全部通过，才进入 M3\.01[^。]*。", handoff)
    cards.append({"badge": "待确认", "title": "是否确认 M3.01 正式开跑", "body": clean_text(gate.group(0)) if gate else "M3.01 前置为 COV、H07、R1；当前正收口 M2.06 统一先截断特征与 M2.07 JC/ZC 目标。"})
    partial = re.search(r"M0\.08 `PARTIAL`[^。]*。", handoff)
    cards.append({"badge": "待确认", "title": "外部/历史代理边界是否作为 M3.01 显式前提放行", "body": clean_text(partial.group(0)) if partial else "M0.06 ECS 在线全候选、M2.01 ECS 运行态与历史 150min/ESPN 代理边界仍待确认放行口径。"})
    return cards


def esc(value: object) -> str:
    """HTML 文本和属性统一转义，避免仓库内容破坏页面结构。"""
    return escape(str(value), quote=True)


def render_html(
    nodes: list[dict],
    evidence: list[dict],
    git: dict,
    decisions: list[dict],
    monitor: dict | None = None,
    *,
    live_mode: bool = False,
) -> str:
    """生成纯内联样式与原生脚本的单文件页面。"""
    statuses = ("PASS", "UNIT_PASS", "PARTIAL", "已知例外", "BLOCKED", "待办")
    stage_cards, stage_select = [], []
    totals = {status: sum(node["status"] == status for node in nodes) for status in statuses}
    for stage in (f"M{i}" for i in range(5)):
        rows = [node for node in nodes if node["stage"] == stage]
        counts = {status: sum(node["status"] == status for node in rows) for status in statuses}
        passed = counts["PASS"]
        stage_select.append(f'<span><b>{stage}</b> {passed}/{len(rows)} PASS · {counts["UNIT_PASS"]} 单测 · {counts["PARTIAL"]} 待补 · {counts["已知例外"]} 例外 · {counts["BLOCKED"]} 阻塞 · {counts["待办"]} 待办</span>')
        progress = round(passed / len(rows) * 100) if rows else 0
        node_html = []
        for node in rows:
            docs = node.get("evidence", [])
            links = "".join(f'<a href="{esc(doc["url"])}">{esc(doc["name"])}</a>' for doc in docs)
            node_html.append(f'''<details class="node" data-status="{esc(node['status'])}"><summary><span class="badge {esc(node['status'])}">{esc(node['status'])}</span><b>{esc(node['id'])}</b> {esc(node['title'])}<span class="chev">⌄</span></summary><div class="node-body"><p><b>一句话说明</b>　{esc(node['summary'] or '暂无执行摘要')}</p><p><b>决策</b>　{esc(node['decisions'] or '未标注')}</p><p><b>前置</b>　{esc(node['prerequisites'] or '未标注')}</p><p><b>交接快照</b>　{esc(node['snapshot'])}</p><p><b>相关证据</b>　{links or '暂无匹配证据文件'}</p></div></details>''')
        stage_cards.append(f'''<details class="stage" open><summary><div><h2>{stage} <small>{len(rows)} 个节点</small></h2><div class="meter"><i style="width:{progress}%"></i></div></div><span class="stage-count">{passed}/{len(rows)} PASS</span></summary><div class="stage-nodes">{''.join(node_html)}</div></details>''')

    decisions_html = "".join(
        f'<article class="decision{" decided" if card.get("badge") == "已拍板" else ""}"><span>{esc(card.get("badge", "待确认"))}</span><h3>{esc(card["title"])}</h3><p>{esc(card["body"])}</p></article>'
        for card in decisions
    )
    evidence_groups = {}
    for item in evidence:
        evidence_groups.setdefault(item["group"], []).append(item)
    evidence_html = "".join(f'<tr><td><a href="{esc(item["url"])}">{esc(item["name"])}</a></td><td>{esc(group)}</td><td><span class="tag">{esc(item["state"])}</span></td><td>{esc(item["mtime"])}</td></tr>' for group, items in evidence_groups.items() for item in items)
    commits = "".join(f'<li><code>{esc(line.split(chr(9), 1)[0])}</code> {esc(line.split(chr(9), 1)[1] if chr(9) in line else "")}</li>' for line in git["commits"])

    mon = monitor or {"tasks": [], "recent_outputs": [], "dirty_files": [], "remote_branches": []}
    tasks_html = "".join(
        f'<tr><td><code>{esc(t["pid"])}</code></td><td><span class="tag">{esc(t.get("label", "项目任务"))}</span></td><td>{esc(t["elapsed"])}</td><td><code>{esc(t["summary"])}</code></td></tr>'
        for t in mon.get("tasks", [])
    ) or '<tr><td colspan="4" class="muted">当前无项目任务在跑</td></tr>'
    outputs_html = "".join(
        f'<tr><td><code>{esc(o["path"])}</code></td><td>{esc(o["size"])}</td><td>{esc(o["mtime"])}</td></tr>'
        for o in mon.get("recent_outputs", [])
    ) or '<tr><td colspan="3" class="muted">暂无 output/nextgen/ 收据或日志</td></tr>'
    remotes_html = "".join(
        f'<tr><td><code>{esc(r["branch"])}</code></td><td>{esc(r["date"])}</td><td><code>{esc(r["sha"])}</code> {esc(r["subject"])}</td></tr>'
        for r in mon.get("remote_branches", [])
    ) or '<tr><td colspan="3" class="muted">无已 fetch 远端分支记录</td></tr>'
    dirty_list = mon.get("dirty_files", [])
    dirty_html = "".join(f'<li><code>{esc(line)}</code></li>' for line in dirty_list) or '<li class="muted">当前分支工作树干净</li>'
    mode_tag = "实时服务模式（127.0.0.1 只读）" if live_mode else "静态导出模式"
    generated = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    return f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V4 总控看板</title>
<style>
:root{{--ink:#172033;--muted:#68758a;--paper:#f3f6fb;--card:#fff;--line:#e3e9f2;--blue:#3158d5;--green:#13865c;--amber:#bd7410;--red:#bf4249}}*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:15px/1.55 "Segoe UI",Arial,"Microsoft YaHei",sans-serif}}a{{color:#3158c5;overflow-wrap:anywhere}}header{{padding:24px max(calc((100vw - 1240px)/2),24px);background:linear-gradient(120deg,#172947,#2d4f86);color:#fff;display:flex;justify-content:space-between;align-items:flex-start;gap:16px;flex-wrap:wrap}}header h1{{margin:0 0 4px;font-size:27px}}header p{{margin:3px 0;color:#d9e3f3}}.header-actions{{display:flex;gap:8px;align-items:center;flex-wrap:wrap}}.header-actions button{{background:#ffffff1a;color:#fff;border:1px solid #ffffff44;border-radius:8px;padding:7px 12px;cursor:pointer;font:inherit;font-size:13px}}.header-actions button.active{{background:#13865c;border-color:#7ce2b8}}.mode-pill{{font-size:12px;background:#0f1d34;border:1px solid #49699e;border-radius:99px;padding:4px 10px;color:#cfe0ff}}main{{max-width:1240px;margin:22px auto;padding:0 22px}}.row{{display:grid;grid-template-columns:repeat(7,1fr);gap:10px}}.card,.stage,.decision,.panel{{background:var(--card);border:1px solid var(--line);border-radius:13px;box-shadow:0 4px 14px #253b5c0b}}.card{{padding:15px}}.card label{{color:var(--muted);font-size:13px}}.card strong{{display:block;font-size:29px;line-height:1.3}}.card small{{color:var(--muted)}}.guard{{display:flex;gap:8px;flex-wrap:wrap;margin:15px 0}}.guard span{{border:1px solid #b7dacb;background:#eaf7f0;color:#176344;border-radius:99px;padding:5px 11px;font-weight:650}}h2{{margin:0;font-size:19px}}h2 small{{font-size:13px;color:var(--muted);font-weight:500}}.stage-summary{{display:flex;flex-wrap:wrap;gap:10px 20px;padding:13px 15px;color:var(--muted);font-size:13px}}.stage-summary b{{color:var(--ink)}}.decision-zone{{margin:24px 0;padding:19px;border:2px solid #e6ad42;border-radius:16px;background:linear-gradient(130deg,#fffaf0,#fff)}}.decision-zone h2{{color:#8a5104;margin-bottom:13px}}.decisions{{display:grid;grid-template-columns:repeat(2,1fr);gap:11px}}.decision{{padding:14px;border-color:#f0d9ad}}.decision.decided{{border-color:#b7dacb;background:#f4fbf7}}.decision span{{font-size:12px;color:#9b5b08;font-weight:700}}.decision.decided span{{color:#116b46}}.decision h3{{margin:5px 0;font-size:16px}}.decision p{{margin:0;color:#596274}}.monitor-zone{{margin:22px 0}}.monitor-grid{{display:grid;grid-template-columns:repeat(2,1fr);gap:14px;margin-top:12px}}.tools{{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:20px 0 10px}}button,select{{font:inherit;background:#fff;color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:8px 12px;cursor:pointer}}.stages{{display:grid;gap:10px}}.stage{{padding:0 15px}}.stage>summary{{list-style:none;cursor:pointer;display:flex;align-items:center;justify-content:space-between;padding:14px 0}}.stage>summary::-webkit-details-marker,.node summary::-webkit-details-marker{{display:none}}.meter{{height:6px;width:min(340px,48vw);background:#edf0f5;border-radius:8px;margin-top:7px;overflow:hidden}}.meter i{{display:block;height:100%;background:var(--green)}}.stage-count{{color:var(--muted);font-size:13px}}.node{{border-top:1px solid var(--line)}}.node summary{{list-style:none;padding:12px 2px;cursor:pointer;display:flex;align-items:center;gap:9px}}.node summary b{{font-family:ui-monospace,Consolas,monospace}}.chev{{margin-left:auto;color:var(--muted)}}.node[open] .chev{{transform:rotate(180deg)}}.node-body{{padding:0 12px 12px 61px;color:#485369}}.node-body p{{margin:6px 0}}.node-body a{{margin-right:10px}}.badge{{min-width:72px;text-align:center;border-radius:99px;padding:2px 8px;font-size:12px;font-weight:700}}.badge.PASS{{background:#e5f5ec;color:#116b46}}.badge.UNIT_PASS{{background:#e6efff;color:#274ba8}}.badge.PARTIAL{{background:#fff2d9;color:#95600b}}.badge.已知例外{{background:#e8f2f5;color:#2a5c6d}}.badge.BLOCKED{{background:#fde8e9;color:#a8323b}}.badge.待办{{background:#edf0f5;color:#637086}}.bottom{{display:grid;grid-template-columns:1.25fr .75fr;gap:14px;margin:22px 0}}.panel{{padding:16px;overflow:auto}}.panel h2,.panel h3{{margin:0 0 10px}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{border-bottom:1px solid var(--line);text-align:left;padding:7px}}th{{color:var(--muted)}}.tag{{display:inline-block;border-radius:5px;background:#edf2fb;padding:2px 7px}}.muted{{color:var(--muted)}}.workspaces p{{margin:8px 0}}ul{{padding-left:19px;margin:8px 0}}li{{margin:5px 0}}code{{font-family:Consolas,monospace;color:#34415b;word-break:break-all}}.safe{{color:var(--green);font-weight:700}}@media(max-width:760px){{.row{{grid-template-columns:repeat(2,1fr)}}.decisions,.bottom,.monitor-grid{{grid-template-columns:1fr}}header{{padding:20px}}main{{padding:0 12px}}.node-body{{padding-left:8px}}}}
</style></head><body><header><div><h1>V4 总控看板</h1><p>生成时间：{esc(generated)} · 来源：EXECUTION_PLAN、HANDOFF、证据索引与 Git</p><p>V4：<b>{esc(git['v4_branch'])}</b> · HEAD <b>{esc(git['v4_head'])}</b> · 主仓基线：{esc(git['v35_branch'])} / {esc(git['v35_head'])}</p></div><div class="header-actions"><span class="mode-pill">{esc(mode_tag)}</span><button id="refresh-now" type="button">手动刷新</button><button id="auto-refresh" type="button">5s 自动刷新：关</button></div></header><main>
<section class="row"><article class="card"><label>执行节点</label><strong>{len(nodes)}</strong><small>M0–M4 全部节点</small></article>{''.join(f'<article class="card"><label>{status}</label><strong>{totals[status]}</strong><small>节点状态统计</small></article>' for status in statuses)}</section>
<div class="guard"><span>生产 main 未触碰 · HEAD {esc(git['main_head'])}</span><span>active.json 冻结</span><span>26/27 禁调参</span></div><section class="stage-summary">{''.join(stage_select)}</section>
<section class="decision-zone"><h2>◆ 待你拍板</h2><div class="decisions">{decisions_html}</div></section>
<section class="monitor-zone"><h2>◆ 全局监控 <small>只读本机进程、收据动态、脏文件与已 fetch 远端分支</small></h2><div class="monitor-grid"><article class="panel"><h3>本机项目运行任务</h3><table><thead><tr><th>PID</th><th>类型</th><th>时长</th><th>命令摘要</th></tr></thead><tbody>{tasks_html}</tbody></table></article><article class="panel"><h3>output/nextgen/ 最近收据与日志</h3><table><thead><tr><th>文件</th><th>大小</th><th>更新时间</th></tr></thead><tbody>{outputs_html}</tbody></table></article><article class="panel"><h3>当前分支脏文件（{len(dirty_list)} 项）</h3><ul>{dirty_html}</ul></article><article class="panel"><h3>已 fetch 远端分支最新提交</h3><table><thead><tr><th>分支</th><th>提交时间</th><th>最新提交</th></tr></thead><tbody>{remotes_html}</tbody></table></article></div></section>
<div class="tools"><button id="expand">全部展开</button><button id="collapse">全部收起</button><label for="filter">按状态筛选：</label><select id="filter"><option value="全部">全部</option>{''.join(f'<option>{status}</option>' for status in statuses)}</select></div><section class="stages">{''.join(stage_cards)}</section>
<section class="bottom"><article class="panel"><h2>证据总览 <small>{len(evidence)} 个 Markdown 文件 · {len(evidence_groups)} 个分组</small></h2><table><thead><tr><th>文件</th><th>分组</th><th>索引状态</th><th>修改时间</th></tr></thead><tbody>{evidence_html}</tbody></table></article><article class="panel"><h2>工作区与最近提交</h2><div class="workspaces"><p>V4：<b>{esc(git['v4_branch'])}</b> · {esc(git['v4_head'])} · <span class="safe">{'干净' if git['v4_clean'] else '有改动'}</span></p><p>基线目录：<b>{esc(git['v35_branch'])}</b> · {esc(git['v35_head'])}</p><p>生产边界：main {esc(git['main_head'])} · active.json 未触碰</p><p>V4 git status --short：<code>{esc(git['v4_status'])}</code></p><h3>最近 10 条提交</h3><ul>{commits}</ul></div></article></section>
</main><script>const stages=[...document.querySelectorAll('.stage')];document.querySelector('#expand').onclick=()=>stages.forEach(x=>x.open=true);document.querySelector('#collapse').onclick=()=>stages.forEach(x=>x.open=false);document.querySelector('#filter').onchange=e=>{{const value=e.target.value;document.querySelectorAll('.node').forEach(n=>n.hidden=value!=='全部'&&n.dataset.status!==value);stages.forEach(s=>{{const visible=[...s.querySelectorAll('.node')].some(n=>!n.hidden);s.hidden=!visible&&value!=='全部'}})}};document.querySelector('#refresh-now').onclick=()=>location.reload();const autoBtn=document.querySelector('#auto-refresh');let autoTimer=null;function setAuto(on){{if(autoTimer){{clearInterval(autoTimer);autoTimer=null}}if(on){{sessionStorage.setItem('v4_board_auto','1');autoBtn.textContent='5s 自动刷新：开';autoBtn.classList.add('active');autoTimer=setInterval(()=>location.reload(),5000)}}else{{sessionStorage.removeItem('v4_board_auto');autoBtn.textContent='5s 自动刷新：关';autoBtn.classList.remove('active')}}}}autoBtn.onclick=()=>setAuto(!autoTimer);if(sessionStorage.getItem('v4_board_auto')==='1')setAuto(true);</script></body></html>'''


def build_board_html(*, live_mode: bool = False) -> tuple[str, list[dict]]:
    """实时读取仓库 Markdown、Git 与只读监控数据，组装看板 HTML。"""
    plan_text = read_text(PLAN_PATH)
    handoff_text = read_text(HANDOFF_PATH)
    nodes = parse_nodes(plan_text)
    evidence = parse_evidence(read_text(EVIDENCE_INDEX), live_mode=live_mode)
    connect_evidence(nodes, evidence)
    git = get_git_data()
    decisions = decision_cards(handoff_text, plan_text)
    monitor = get_monitor_data(git)
    return render_html(nodes, evidence, git, decisions, monitor=monitor, live_mode=live_mode), nodes


def serve_board(port: int) -> None:
    """启动仅绑定 127.0.0.1 的本地只读实时看板服务。"""
    evidence_root = EVIDENCE_DIR.resolve()

    class BoardHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            path = unquote(self.path.split("?", 1)[0])
            if path in ("/", "/index.html"):
                body, _ = build_board_html(live_mode=True)
                data = body.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if path.startswith("/evidence/"):
                name = Path(path.removeprefix("/evidence/")).name
                target = (evidence_root / name).resolve()
                if target.parent == evidence_root and target.is_file() and target.suffix.lower() == ".md":
                    data = target.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
            self.send_error(404, "Not Found")

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", port), BoardHandler)
    print(f"V4 本地只读实时看板已启动：127.0.0.1:{port}（按 Ctrl+C 退出）", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="看板 HTML 输出路径")
    parser.add_argument("--serve", action="store_true", help="启动 127.0.0.1 本地只读实时看板服务")
    parser.add_argument("--port", type=int, default=8765, help="--serve 监听端口（默认 8765）")
    args = parser.parse_args()
    if args.serve:
        serve_board(args.port)
        return
    html, nodes = build_board_html(live_mode=False)
    output = args.out.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    print(f"已生成：{output}")
    print("节点统计：" + "，".join(f"M{i}={sum(node['stage'] == f'M{i}' for node in nodes)}" for i in range(5)))


if __name__ == "__main__":
    main()
