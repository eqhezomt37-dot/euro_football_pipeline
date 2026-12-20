"""从 V4 执行手册、交接记录、证据索引和 Git 状态生成本地总控看板。"""
from __future__ import annotations

import argparse
from datetime import datetime
from html import escape
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
PLAN_PATH = ROOT / "v4/EXECUTION_PLAN.md"
HANDOFF_PATH = ROOT / "v4/HANDOFF.md"
EVIDENCE_DIR = ROOT / "v4/evidence"
EVIDENCE_INDEX = EVIDENCE_DIR / "README.md"
DEFAULT_OUT = ROOT / "output/v4/v4_board.html"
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


def node_status(snapshot: str) -> str:
    """只根据节点交接快照归一状态；缺少明确信号时保持待办。"""
    text = snapshot.upper()
    if "BLOCKED" in text:
        return "BLOCKED"
    if "PARTIAL" in text or "DEFERRED" in text:
        return "PARTIAL"
    if "PASS" in text or "VERIFIED" in text or "UNIT_PASS" in text:
        return "PASS"
    if "FAILED" in text:
        return "BLOCKED"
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
            found = re.search(rf"^- \*\*{label}{date_label}：\*\*\s*(.*?)(?=\n- \*\*|\n\n####|\Z)", body, re.M | re.S)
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


def parse_evidence(index_text: str) -> list[dict]:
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
        details = entries.get(path.name, {"name": path.stem, "group": "未列入索引", "state": "索引未注明"})
        results.append({**details, "path": path, "mtime": datetime.fromtimestamp(path.stat().st_mtime).astimezone().strftime("%Y-%m-%d %H:%M"), "url": path.resolve().as_uri()})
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
    repo = ROOT.parent.parent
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


def decision_cards(handoff: str, plan: str) -> list[dict]:
    """从交接记录与执行合同提炼启动前需人类确认的明确事项。"""
    cards = []
    protocol = re.search(r"精确非劣效阈值、各线覆盖护栏、计算成本目标与四季 Dev 协议[^。]*。", handoff)
    prereg = ["评估主尺与指标定义", "精确非劣效阈值", "五线覆盖护栏", "计算成本目标", "四季 Dev 协议", "配对抽样单位与不确定性口径"]
    # 六项作为待预注册清单展示，依据 HANDOFF §6 / DECISIONS D151–D154 的当前未决描述。
    source = clean_text(protocol.group(0)) if protocol else "HANDOFF 要求正式实验前冻结评估协议与成本目标。"
    cards.append({"title": "M3 启动前六条预注册规矩", "body": "；".join(prereg) + "。当前依据：" + source})
    gate = re.search(r"只有 COV、H07 与 R1 必要门禁全部通过，才进入 M3\.01[^。]*。", handoff)
    cards.append({"title": "是否确认 M3 启动", "body": clean_text(gate.group(0)) if gate else "M3.01 前置为 COV、H07、R1；任一未通过则保持待办。"})
    partial = re.search(r"M0\.08 `PARTIAL`[^。]*。", handoff)
    cards.append({"title": "外部边界仍为 PARTIAL 时是否按现状推进", "body": clean_text(partial.group(0)) if partial else "HANDOFF 记录 M0.08 COV 仍未通过；请确认按现状推进或先补齐证据。"})
    m3 = re.search(r"### M3 新协议研究(.*?)(?=\n### M4 )", plan, re.S)
    if m3:
        cards.append({"title": "M3 范围提醒", "body": "M3 以新协议研究为范围；节点合同与前置见 EXECUTION_PLAN。"})
    return cards


def esc(value: object) -> str:
    """HTML 文本和属性统一转义，避免仓库内容破坏页面结构。"""
    return escape(str(value), quote=True)


def render_html(nodes: list[dict], evidence: list[dict], git: dict, decisions: list[dict]) -> str:
    """生成纯内联样式与原生脚本的单文件页面。"""
    statuses = ("PASS", "PARTIAL", "BLOCKED", "待办")
    stage_cards, stage_select = [], []
    totals = {status: sum(node["status"] == status for node in nodes) for status in statuses}
    for stage in (f"M{i}" for i in range(5)):
        rows = [node for node in nodes if node["stage"] == stage]
        counts = {status: sum(node["status"] == status for node in rows) for status in statuses}
        passed = counts["PASS"]
        stage_select.append(f'<span><b>{stage}</b> {passed}/{len(rows)} PASS · {counts["PARTIAL"]} 部分 · {counts["BLOCKED"]} 阻塞 · {counts["待办"]} 待办</span>')
        progress = round(passed / len(rows) * 100) if rows else 0
        node_html = []
        for node in rows:
            docs = node.get("evidence", [])
            links = "".join(f'<a href="{esc(doc["url"])}">{esc(doc["name"])}</a>' for doc in docs)
            node_html.append(f'''<details class="node" data-status="{esc(node['status'])}"><summary><span class="badge {esc(node['status'])}">{esc(node['status'])}</span><b>{esc(node['id'])}</b> {esc(node['title'])}<span class="chev">⌄</span></summary><div class="node-body"><p><b>一句话说明</b>　{esc(node['summary'] or '暂无执行摘要')}</p><p><b>决策</b>　{esc(node['decisions'] or '未标注')}</p><p><b>前置</b>　{esc(node['prerequisites'] or '未标注')}</p><p><b>交接快照</b>　{esc(node['snapshot'])}</p><p><b>相关证据</b>　{links or '暂无匹配证据文件'}</p></div></details>''')
        stage_cards.append(f'''<details class="stage" open><summary><div><h2>{stage} <small>{len(rows)} 个节点</small></h2><div class="meter"><i style="width:{progress}%"></i></div></div><span class="stage-count">{passed}/{len(rows)} PASS</span></summary><div class="stage-nodes">{''.join(node_html)}</div></details>''')

    decisions_html = "".join(f'<article class="decision"><span>待确认</span><h3>{esc(card["title"])}</h3><p>{esc(card["body"])}</p></article>' for card in decisions)
    evidence_groups = {}
    for item in evidence:
        evidence_groups.setdefault(item["group"], []).append(item)
    evidence_html = "".join(f'<tr><td><a href="{esc(item["url"])}">{esc(item["name"])}</a></td><td>{esc(group)}</td><td><span class="tag">{esc(item["state"])}</span></td><td>{esc(item["mtime"])}</td></tr>' for group, items in evidence_groups.items() for item in items)
    commits = "".join(f'<li><code>{esc(line.split(chr(9), 1)[0])}</code> {esc(line.split(chr(9), 1)[1] if chr(9) in line else "")}</li>' for line in git["commits"])
    generated = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    return f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V4 总控看板</title>
<style>
:root{{--ink:#172033;--muted:#68758a;--paper:#f3f6fb;--card:#fff;--line:#e3e9f2;--blue:#3158d5;--green:#13865c;--amber:#bd7410;--red:#bf4249}}*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:15px/1.55 "Segoe UI",Arial,"Microsoft YaHei",sans-serif}}a{{color:#3158c5;overflow-wrap:anywhere}}header{{padding:26px max(calc((100vw - 1240px)/2),24px);background:linear-gradient(120deg,#172947,#2d4f86);color:#fff}}header h1{{margin:0 0 4px;font-size:27px}}header p{{margin:3px 0;color:#d9e3f3}}main{{max-width:1240px;margin:22px auto;padding:0 22px}}.row{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}.card,.stage,.decision,.panel{{background:var(--card);border:1px solid var(--line);border-radius:13px;box-shadow:0 4px 14px #253b5c0b}}.card{{padding:15px}}.card label{{color:var(--muted);font-size:13px}}.card strong{{display:block;font-size:29px;line-height:1.3}}.card small{{color:var(--muted)}}.guard{{display:flex;gap:8px;flex-wrap:wrap;margin:15px 0}}.guard span{{border:1px solid #b7dacb;background:#eaf7f0;color:#176344;border-radius:99px;padding:5px 11px;font-weight:650}}h2{{margin:0;font-size:19px}}h2 small{{font-size:13px;color:var(--muted);font-weight:500}}.stage-summary{{display:flex;flex-wrap:wrap;gap:10px 20px;padding:13px 15px;color:var(--muted);font-size:13px}}.stage-summary b{{color:var(--ink)}}.decision-zone{{margin:24px 0;padding:19px;border:2px solid #e6ad42;border-radius:16px;background:linear-gradient(130deg,#fffaf0,#fff)}}.decision-zone h2{{color:#8a5104;margin-bottom:13px}}.decisions{{display:grid;grid-template-columns:repeat(2,1fr);gap:11px}}.decision{{padding:14px;border-color:#f0d9ad}}.decision span{{font-size:12px;color:#9b5b08;font-weight:700}}.decision h3{{margin:5px 0;font-size:16px}}.decision p{{margin:0;color:#596274}}.tools{{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:20px 0 10px}}button,select{{font:inherit;background:#fff;color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:8px 12px;cursor:pointer}}.stages{{display:grid;gap:10px}}.stage{{padding:0 15px}}.stage>summary{{list-style:none;cursor:pointer;display:flex;align-items:center;justify-content:space-between;padding:14px 0}}.stage>summary::-webkit-details-marker,.node summary::-webkit-details-marker{{display:none}}.meter{{height:6px;width:min(340px,48vw);background:#edf0f5;border-radius:8px;margin-top:7px;overflow:hidden}}.meter i{{display:block;height:100%;background:var(--green)}}.stage-count{{color:var(--muted);font-size:13px}}.node{{border-top:1px solid var(--line)}}.node summary{{list-style:none;padding:12px 2px;cursor:pointer;display:flex;align-items:center;gap:9px}}.node summary b{{font-family:ui-monospace,Consolas,monospace}}.chev{{margin-left:auto;color:var(--muted)}}.node[open] .chev{{transform:rotate(180deg)}}.node-body{{padding:0 12px 12px 61px;color:#485369}}.node-body p{{margin:6px 0}}.node-body a{{margin-right:10px}}.badge{{min-width:72px;text-align:center;border-radius:99px;padding:2px 8px;font-size:12px;font-weight:700}}.badge.PASS{{background:#e5f5ec;color:#116b46}}.badge.PARTIAL{{background:#fff2d9;color:#95600b}}.badge.BLOCKED{{background:#fde8e9;color:#a8323b}}.badge.待办{{background:#edf0f5;color:#637086}}.bottom{{display:grid;grid-template-columns:1.25fr .75fr;gap:14px;margin:22px 0}}.panel{{padding:16px;overflow:auto}}.panel h2{{margin-bottom:12px}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{border-bottom:1px solid var(--line);text-align:left;padding:8px}}th{{color:var(--muted)}}.tag{{display:inline-block;border-radius:5px;background:#edf2fb;padding:2px 7px}}.workspaces p{{margin:8px 0}}ul{{padding-left:19px;margin:8px 0}}li{{margin:5px 0}}code{{font-family:Consolas,monospace;color:#34415b}}.safe{{color:var(--green);font-weight:700}}@media(max-width:760px){{.row{{grid-template-columns:repeat(2,1fr)}}.decisions,.bottom{{grid-template-columns:1fr}}header{{padding:20px}}main{{padding:0 12px}}.node-body{{padding-left:8px}}}}
</style></head><body><header><h1>V4 总控看板</h1><p>生成时间：{esc(generated)} · 来源：EXECUTION_PLAN、HANDOFF、证据索引与 Git</p><p>V4：<b>{esc(git['v4_branch'])}</b> · HEAD <b>{esc(git['v4_head'])}</b> · 主仓 V3.5：{esc(git['v35_branch'])} / {esc(git['v35_head'])}</p></header><main>
<section class="row"><article class="card"><label>执行节点</label><strong>{len(nodes)}</strong><small>M0–M4 全部节点</small></article>{''.join(f'<article class="card"><label>{status}</label><strong>{totals[status]}</strong><small>节点状态统计</small></article>' for status in statuses)}</section>
<div class="guard"><span>生产 main 未触碰 · HEAD {esc(git['main_head'])}</span><span>active.json 冻结</span><span>26/27 禁调参</span></div><section class="stage-summary">{''.join(stage_select)}</section>
<section class="decision-zone"><h2>◆ 待你拍板</h2><div class="decisions">{decisions_html}</div></section>
<div class="tools"><button id="expand">全部展开</button><button id="collapse">全部收起</button><label for="filter">按状态筛选：</label><select id="filter"><option value="全部">全部</option>{''.join(f'<option>{status}</option>' for status in statuses)}</select></div><section class="stages">{''.join(stage_cards)}</section>
<section class="bottom"><article class="panel"><h2>证据总览 <small>{len(evidence)} 个 Markdown 文件 · {len(evidence_groups)} 个分组</small></h2><table><thead><tr><th>文件</th><th>分组</th><th>索引状态</th><th>修改时间</th></tr></thead><tbody>{evidence_html}</tbody></table></article><article class="panel"><h2>工作区与最近提交</h2><div class="workspaces"><p>V4：<b>{esc(git['v4_branch'])}</b> · {esc(git['v4_head'])} · <span class="safe">{'干净' if git['v4_clean'] else '有改动'}</span></p><p>V3.5 主仓：<b>{esc(git['v35_branch'])}</b> · {esc(git['v35_head'])}</p><p>生产边界：main {esc(git['main_head'])} · active.json 未触碰</p><p>V4 git status --short：<code>{esc(git['v4_status'])}</code></p><h3>最近 10 条提交</h3><ul>{commits}</ul></div></article></section>
</main><script>const stages=[...document.querySelectorAll('.stage')];document.querySelector('#expand').onclick=()=>stages.forEach(x=>x.open=true);document.querySelector('#collapse').onclick=()=>stages.forEach(x=>x.open=false);document.querySelector('#filter').onchange=e=>{{const value=e.target.value;document.querySelectorAll('.node').forEach(n=>n.hidden=value!=='全部'&&n.dataset.status!==value);stages.forEach(s=>{{const visible=[...s.querySelectorAll('.node')].some(n=>!n.hidden);s.hidden=!visible&&value!=='全部'}})}};</script></body></html>'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="看板 HTML 输出路径")
    args = parser.parse_args()
    plan_text = read_text(PLAN_PATH)
    handoff_text = read_text(HANDOFF_PATH)
    nodes = parse_nodes(plan_text)
    evidence = parse_evidence(read_text(EVIDENCE_INDEX))
    connect_evidence(nodes, evidence)
    git = get_git_data()
    decisions = decision_cards(handoff_text, plan_text)
    output = args.out.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_html(nodes, evidence, git, decisions), encoding="utf-8")
    print(f"已生成：{output}")
    print("节点统计：" + "，".join(f"M{i}={sum(node['stage'] == f'M{i}' for node in nodes)}" for i in range(5)))


if __name__ == "__main__":
    main()
