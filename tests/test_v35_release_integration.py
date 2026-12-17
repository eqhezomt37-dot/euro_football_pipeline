"""V3.5 发布/调度契约：无模型包、无网络即可执行的回归测试。"""
from __future__ import annotations

from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from app import cloud_scheduler as scheduler, local_auto_refresh as refresh, publish_to_modelscope as publisher
from app.release.feed_lanes import lane_payloads, publish_with_receipts, read_drift_alerts
from app.release.lane_pointers import LanePointerStore
from app.release.drift_monitor import compute_two_sided_cusum, evaluate_three_ledgers


DAY = "2026-12-17"


def pick(pid, day=DAY, track="early", outcome=None):
    return {"sales_date": day, "slot": track, "pick_id": pid, "kickoff_bjt": day + "T21:00:00+08:00",
            "voided": False, "outcome": outcome}


def feed_fixture():
    return {"current_sales_date": DAY, "schema_version": 1,
            "daily_status": {DAY: {"early_state": "done_picks", "live_review_state": "done"}},
            "picks": [pick("y", "2026-12-16"), pick("e"), pick("l", track="live")],
            "ww_win_dd": {"by_date": {DAY: {"picks": [{"id": 1, "result": "pending"}]}, "2026-12-16": {"picks": [{"id": 9, "result": "won"}]}}},
            "jc_parlay": {"by_date": {DAY: {"parlays": [{"id": 2, "result": "pending"}]}}},
            "zc_lottery": {"issues": [{"draw_num": "1", "status": "recommended"}], "next_preview": None},
            "addons_recap": {"historical": "untouched"}}


class ReleaseContracts(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = LanePointerStore(self.root / "lane_releases")
        self.output = self.root / "latest_picks.json"
        self.snapshots = self.root / "snapshots"
        self.snapshots.mkdir()
        self.remote = []

    def publish(self, feed, **kwargs):
        return publish_with_receipts(feed, store_dir=self.store.root_dir, output=self.output,
                                     snapshots=self.snapshots, upload=lambda p: self.remote.append(json.loads(p.read_text())),
                                     write_json=scheduler.state_write, **kwargs)

    def test_normal_feed_exact_and_real_keys(self):
        feed = feed_fixture()
        result = self.publish(feed)
        self.assertEqual(feed, {k: v for k, v in result.items() if k != "lane_release_status"})
        self.assertEqual(result, self.remote[-1])
        self.assertTrue(all(row["status"] == "READY" for row in result["lane_release_status"]["lanes"].values()))
        self.assertEqual(["e"], [r["pick_id"] for r in lane_payloads(feed)["big5_early"][0]["picks"]])
        # 数量不变但合同内容改变，必须新版本；仅历史日期变化不影响当日早盘。
        old = self.store.load_targets()["lanes"]["big5_early"]
        altered = deepcopy(feed)
        altered["picks"][1]["pick_id"] = "e2"
        self.publish(altered)
        self.assertNotEqual(old["active_release_id"], self.store.load_targets()["lanes"]["big5_early"]["active_release_id"])
        before = self.store.load_targets()["lanes"]["big5_early"]
        altered["picks"][0]["pick_id"] = "old2"
        self.publish(altered)
        self.assertEqual(before, self.store.load_targets()["lanes"]["big5_early"])

    def test_real_builder_contract(self):
        scheduler.state_write(self.snapshots / f"ww_win_dd_{DAY}.json", {"picks": [{"id": 1, "result": "pending"}]})
        scheduler.state_write(self.snapshots / f"jc_parlay_{DAY}.json", {"parlays": [{"id": 2, "result": "pending"}]})
        scheduler.state_write(self.snapshots / "zc_issue_1.json", {"draw_num": "1", "status": "recommended"})
        # 冻结策略配置直接取自 active.json；此用例只隔离模型包加载，真实构表/发布照跑。
        active = json.loads(publisher.ACTIVE_PATH.read_text(encoding="utf-8-sig"))
        with patch.object(publisher, "_live_confirm_policy", return_value=active["live_confirm_policy"]), patch.object(
            publisher, "_vip_policy_and_min", return_value=(active["vip_policy"], active["vip_consensus_early_min"])
        ):
            f = publisher.build_feed("manual", target_day=date.fromisoformat(DAY), snapshots=self.snapshots,
                                     picks_dir=self.root / "picks", now=datetime.fromisoformat(DAY + "T20:00:00+08:00"))
        result = self.publish(f)
        self.assertEqual(f, {k: v for k, v in result.items() if k != "lane_release_status"})
        for lane in ("ww_win_dd", "jc_big5_2x1", "zc_leadgen"):
            self.assertEqual("READY", result["lane_release_status"]["lanes"][lane]["status"])

    def test_upload_failure_does_not_advance(self):
        feed = feed_fixture()
        self.publish(feed)
        targets = self.store.targets_path.read_bytes()
        prior = self.output.read_bytes()
        releases = sorted(self.store.releases_dir.glob("*/*.json"))
        feed["picks"][1]["pick_id"] = "new"
        def fail(_):
            raise RuntimeError("offline")
        with self.assertRaises(RuntimeError):
            publish_with_receipts(feed, store_dir=self.store.root_dir, output=self.output, snapshots=self.snapshots,
                                  upload=fail, write_json=scheduler.state_write)
        self.assertEqual(targets, self.store.targets_path.read_bytes())
        self.assertEqual(prior, self.output.read_bytes())
        self.assertEqual(releases, sorted(self.store.releases_dir.glob("*/*.json")))

    def test_rollback_republishes_one_lane(self):
        f = feed_fixture()
        self.publish(f)
        old = self.store.load_targets()["lanes"]["big5_early"]["active_release_id"]
        f["picks"][1]["pick_id"] = "new"
        f["jc_parlay"]["by_date"][DAY]["parlays"][0]["id"] = 777
        self.publish(f)
        current = self.store.load_targets()["lanes"]["jc_big5_2x1"]
        result = self.publish({}, rollback=("big5_early", old), expected_day=DAY)
        self.assertEqual(result, self.remote[-1])
        self.assertEqual(["y", "e", "l"], [p["pick_id"] for p in result["picks"]])
        self.assertEqual(f["jc_parlay"], result["jc_parlay"])
        self.assertEqual(current, self.store.load_targets()["lanes"]["jc_big5_2x1"])
        self.assertEqual(old, self.store.load_targets()["lanes"]["big5_early"]["active_release_id"])

    def test_rollback_cannot_rewrite_settled_contract(self):
        f = feed_fixture()
        self.publish(f)
        old = self.store.load_targets()["lanes"]["big5_early"]["active_release_id"]
        f["picks"][1]["outcome"] = "win"
        self.publish(f)
        count = len(self.remote)
        with self.assertRaises(ValueError):
            self.publish({}, rollback=("big5_early", old), expected_day=DAY)
        self.assertEqual(count, len(self.remote))

    def test_partial_failure_keeps_other_lines(self):
        f = feed_fixture()
        self.publish(f)
        prior = self.store.load_targets()["lanes"]
        f["jc_parlay"]["by_date"][DAY] = {"status": "failed", "parlays": []}
        result = self.publish(f)
        after = self.store.load_targets()["lanes"]
        self.assertEqual("STALE", after["jc_big5_2x1"]["status"])
        self.assertEqual(prior["jc_big5_2x1"]["active_release_id"], after["jc_big5_2x1"]["active_release_id"])
        self.assertEqual(2, result["jc_parlay"]["by_date"][DAY]["parlays"][0]["id"])
        for lane in prior.keys() - {"jc_big5_2x1"}:
            self.assertEqual(prior[lane], after[lane])

    def test_missing_vs_empty_and_manual_failure_attribution(self):
        f = feed_fixture()
        f["ww_win_dd"]["by_date"].pop(DAY)
        f["jc_parlay"]["by_date"][DAY]["parlays"] = []
        scheduler.state_write(self.snapshots / f"run_status_{DAY}.json", {"early": {"status": "failed", "error": "early"}, "live": {"status": "success"}})
        result = self.publish(f)["lane_release_status"]["lanes"]
        self.assertEqual("MISSING", result["ww_win_dd"]["status"])
        self.assertEqual("EMPTY", result["jc_big5_2x1"]["status"])
        self.assertEqual("FAILED", result["big5_early"]["status"])
        self.assertEqual("READY", result["big5_live"]["status"])

    def test_local_only_does_not_publish_or_advance(self):
        self.publish(feed_fixture())
        before = self.store.targets_path.read_bytes()
        with patch.object(publisher, "load_env"), patch.object(publisher, "build_feed", return_value=feed_fixture()), patch.object(
            publisher, "_record_wave_timing"
        ), patch.object(publisher, "upload_feed") as upload:
            self.assertEqual(0, publisher.main(["--local-only", "--local-out", str(self.output), "--no-alert"]))
            upload.assert_not_called()
        self.assertEqual(before, self.store.targets_path.read_bytes())

    def test_drift_fail_closed(self):
        metrics = dict(supply_ratio=1., missing_key_rate_delta=0., raw_mad_ratio=.9, pass_rate_ratio=.6,
                       delta_tail_uplift=-.01, delta_rank_ic=0., market_skew_ratio=1.)
        r = evaluate_three_ledgers(lane="big5_live", **metrics)
        self.assertEqual(1., r.shadow_scale_lambda)
        with self.assertRaises(ValueError):
            compute_two_sided_cusum([1, 2], valid_mask=[True])
        scheduler.state_write(self.snapshots / "audit" / f"drift_metrics_{DAY}.json",
                              {"sales_date": DAY, "matured": True, "lanes": {"big5_live": metrics}})
        self.assertIn("ALERT_QUALITY_REVIEW", read_drift_alerts(self.snapshots, DAY)["big5_live"])


class SchedulerContracts(unittest.TestCase):
    def test_partial_retry_independent(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            day = date.fromisoformat(DAY)
            scheduler.state_write(root / f"run_status_{DAY}.json", {"early": {"status": "success"}})
            scheduler.state_write(root / f"addons_status_{DAY}.json", {"status": "partial", "attempts": 3})
            scheduler.state_write(root / f"addons_ww_status_{DAY}.json", {"status": "computed", "attempts": 3})
            scheduler.state_write(root / f"addons_jc_status_{DAY}.json", {"status": "failed", "attempts": 1})
            self.assertEqual("early_addons", scheduler.early_addons_job(root, day, datetime.now(timezone.utc))["kind"])
            scheduler.state_write(root / f"addons_jc_status_{DAY}.json", {"status": "exhausted", "attempts": 3})
            self.assertIsNone(scheduler.early_addons_job(root, day, datetime.now(timezone.utc)))

    def test_scheduler_requeues_partial_after_successful_child(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshots = root / "output" / "studio_feed" / "snapshots"
            day = date.fromisoformat(DAY)
            now = datetime.fromisoformat(DAY + "T20:00:00+08:00")
            marker = snapshots / f"addons_status_{DAY}.json"
            scheduler.state_write(snapshots / f"run_status_{DAY}.json", {"early": {"status": "success"}})
            scheduler.state_write(marker, {"status": "partial", "attempts": 1})
            job = scheduler.early_addons_job(snapshots, day, now)
            state = root / "state.json"
            lock = root / "lock"
            with patch.object(scheduler, "ROOT", root), patch.object(scheduler.subprocess, "run") as run:
                self.assertEqual("retry_pending", scheduler.run_job(job, day, root / "db", root, state, lock, now))
                self.assertEqual("cooldown", scheduler.run_job(job, day, root / "db", root, state, lock, now))
                self.assertEqual(1, run.call_count)
                self.assertEqual("retry_pending", scheduler.run_job(job, day, root / "db", root, state, lock, now + timedelta(seconds=301)))
                self.assertEqual(2, run.call_count)

    def test_recovery_calls_only_failed_head(self):
        with TemporaryDirectory() as tmp, patch.dict("os.environ", {"CLOUD_RUN_ADDONS": "1"}):
            root = Path(tmp)
            day = date.fromisoformat(DAY)
            calls = []
            def run(cmd, timeout):
                lane = cmd[cmd.index("--early-lane") + 1]
                calls.append(lane)
                if lane == "all":
                    scheduler.state_write(root / f"ww_win_dd_{DAY}.json", {"picks": []})
                else:
                    scheduler.state_write(root / f"jc_parlay_{DAY}.json", {"parlays": []})
            with patch.object(refresh, "SNAPSHOTS", root), patch.object(refresh, "run_command", run), patch.object(refresh, "send_alert_email"):
                self.assertFalse(refresh._run_early_addons_best_effort(day))
                self.assertEqual("partial", scheduler.state_read(root / f"addons_status_{DAY}.json")["status"])
                self.assertTrue(refresh._run_early_addons_best_effort(day))
            self.assertEqual(["all", "jc"], calls)


if __name__ == "__main__":
    unittest.main()
