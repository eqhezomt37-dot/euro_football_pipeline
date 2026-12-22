from __future__ import annotations

import re
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from scripts.render_v4_board import (
    connect_evidence,
    decision_cards,
    filter_project_tasks,
    get_monitor_data,
    node_status,
    parse_evidence,
    parse_nodes,
    read_text,
    render_html,
    get_git_data,
    EVIDENCE_INDEX,
    HANDOFF_PATH,
    PLAN_PATH,
)


class RenderV4BoardTests(unittest.TestCase):
    def test_real_plan_contains_all_stages(self):
        nodes = parse_nodes(read_text(PLAN_PATH))
        connect_evidence(nodes, parse_evidence(read_text(EVIDENCE_INDEX)))
        self.assertTrue(nodes)
        self.assertEqual({node["stage"] for node in nodes}, {f"M{i}" for i in range(5)})
        self.assertGreaterEqual(len(nodes), 40)
        self.assertTrue(any(node["status"] == "PASS" for node in nodes))
        self.assertTrue(any(node["status"] == "PARTIAL" for node in nodes))
        self.assertTrue(any(node["status"] == "BLOCKED" for node in nodes))
        self.assertTrue(any(node["evidence"] for node in nodes))
        for stage in (f"M{i}" for i in range(5)):
            self.assertTrue(any(node["stage"] == stage for node in nodes))

    def test_render_writes_self_contained_escaped_html(self):
        nodes = parse_nodes(read_text(PLAN_PATH))
        evidence = parse_evidence(read_text(EVIDENCE_INDEX))
        connect_evidence(nodes, evidence)
        decisions = decision_cards(read_text(HANDOFF_PATH))
        with tempfile.TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / "board.html"
            target.write_text(render_html(nodes, evidence, get_git_data(), decisions), encoding="utf-8")
            html = target.read_text(encoding="utf-8")

        self.assertIn("M0–M4", html)
        self.assertIn("待你拍板", html)
        self.assertIn("M3 启动前六条预注册规矩", html)
        self.assertNotRegex(html, re.compile(r"https?://", re.I))
        self.assertNotRegex(html, re.compile(r"<(?:script|link)[^>]+(?:src|href)=['\"]https?://", re.I))
        sample = {"id": "M0.99", "stage": "M0", "title": "特殊 <标题> & \"引号\"", "decisions": "D1", "prerequisites": "无", "summary": "说明", "snapshot": "PASS", "status": "PASS", "linked_evidence": set(), "evidence": []}
        escaped = render_html([sample], [], {"v4_branch": "b", "v4_head": "h", "v4_clean": True, "v4_status": "干净", "v35_branch": "v35", "v35_head": "h", "main_head": "m", "commits": []}, decisions)
        self.assertIn("特殊 &lt;标题&gt; &amp; &quot;引号&quot;", escaped)
        self.assertNotIn("特殊 <标题>", escaped)
        self.assertIn("全局监控", escaped)
        self.assertIn("手动刷新", escaped)
        self.assertIn("5s 自动刷新", escaped)

    def test_node_status_prefers_leading_tag_over_body_mentions(self):
        self.assertEqual(node_status("PASS：已精读 79 份报告；13 类缺陷映射为 8 COVERED / 4 PARTIAL / 1 MISSING。"), "PASS")
        self.assertEqual(node_status("UNIT_PASS：策略接口及边界回归已合入；真实五线 A/A 仍未完成。"), "UNIT_PASS")
        self.assertEqual(node_status("PARTIAL/BLOCKED：Early 47/47 一致，但缺全候选输入。"), "BLOCKED")
        self.assertEqual(node_status("BLOCKED / 待退出：仍有实证缺口。"), "BLOCKED")
        self.assertEqual(node_status("合同实现已合入；保留未完成，不标 VERIFIED。"), "待办")
        nodes = {node["id"]: node["status"] for node in parse_nodes(read_text(PLAN_PATH))}
        self.assertEqual(nodes["M0.03"], "PASS")
        self.assertEqual(nodes["M0.06"], "BLOCKED")
        self.assertEqual(nodes["M1.02"], "UNIT_PASS")
        self.assertEqual(nodes["M1.05"], "UNIT_PASS")
        self.assertEqual(nodes["M1.07"], "PASS")
        self.assertEqual(nodes["M0.08"], "已知例外")
        self.assertEqual(nodes["M2.01"], "已知例外")
        m08 = next(node for node in parse_nodes(read_text(PLAN_PATH)) if node["id"] == "M0.08")
        self.assertNotIn("### M1", m08["snapshot"])

    def test_preregistration_reads_current_state_not_old_handoff_claims(self):
        old_claim = "m3_preregistration.yaml 已拍板，224 passed"
        card = decision_cards(old_claim, live_mode=True)[0]
        self.assertEqual(card["badge"], "未冻结")
        self.assertIn("unfrozen_pending_m2_dual_base", card["body"])
        self.assertIn("运行开关：关闭", card["body"])
        self.assertNotIn("224 passed", card["body"])
        self.assertEqual(card["evidence_url"], "/evidence/README.md")
        self.assertEqual(decision_cards("")[0]["evidence_url"], EVIDENCE_INDEX.as_uri())
        with patch("scripts.render_v4_board.read_text", return_value='{"protocol":{}}'):
            self.assertEqual(decision_cards(old_claim)[0]["badge"], "待核")

    def test_filter_project_tasks_excludes_daemon_noise_and_labels_project_scripts(self):
        sample_items = [
            {"ProcessId": 1, "Name": "codex-windows-sandbox-service.exe", "CommandLine": "codex-windows-sandbox-service.exe --app-server"},
            {"ProcessId": 2, "Name": "node.exe", "CommandLine": "node antigravity-ide bridge-daemon.mjs --statsig_gates"},
            {"ProcessId": 3, "Name": "python.exe", "CommandLine": "python -B -u scripts/render_v4_board.py --serve --port 8765"},
            {"ProcessId": 4, "Name": "python.exe", "CommandLine": "python -B -u -m pytest -p no:cacheprovider tests/test_v4_m3_protocol.py"},
            {"ProcessId": 5, "Name": "python.exe", "CommandLine": "python -B -m dataprep.features.unified_feature_builder"},
        ]
        filtered = filter_project_tasks(sample_items)
        self.assertEqual([t["pid"] for t in filtered], [4, 5])
        self.assertEqual(filtered[0]["label"], "无缓存测试回归")
        self.assertEqual(filtered[1]["label"], "V4 模块任务")

    def test_monitor_data_structure_is_readonly_and_complete(self):
        git = get_git_data()
        mon = get_monitor_data(git)
        self.assertEqual(set(mon.keys()), {"tasks", "recent_outputs", "dirty_files", "remote_branches"})
        self.assertIsInstance(mon["tasks"], list)
        self.assertIsInstance(mon["recent_outputs"], list)
        self.assertIsInstance(mon["dirty_files"], list)
        self.assertIsInstance(mon["remote_branches"], list)


if __name__ == "__main__":
    unittest.main()
