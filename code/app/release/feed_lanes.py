"""从真实看板 Feed 提取五线不可变发行收据；不参与模型选单。"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.release.drift_monitor import evaluate_three_ledgers

from app.release.lane_pointers import ALL_LANES, LanePointerStore


def read_marker(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        return value if isinstance(value, dict) else {"status": "failed", "error": "状态格式错误"}
    except (OSError, ValueError):
        return {"status": "failed", "error": "状态读取失败"}


def lane_payloads(feed: dict[str, Any], snapshots: Path | None = None) -> dict:
    """按当日销售日/独立业务字段提取完整合同，不把前几日选单算进当日。"""
    day = feed["current_sales_date"]
    today = (feed.get("daily_status") or {}).get(day) or {}
    run = {}
    if snapshots is not None:
        path = snapshots / f"run_status_{day}.json"
        run = read_marker(path)
    result = {}
    for track, key in (("early", "early_state"), ("live", "live_review_state")):
        picks = [p for p in feed.get("picks", []) if p.get("slot") == track and p.get("sales_date") == day]
        state = today.get(key)
        status = run.get(track) or {}
        error = status.get("error") if status.get("status") == "failed" else None
        if track == "early" and state == "failed":
            error = error or "早盘计算失败"
        missing = not picks and state not in ("done", "done_empty", "no_fixtures", "done_picks", "empty", "in_progress")
        result["big5_" + track] = (
            {"sales_date": day, "picks": picks, "state": state, "daily_status": {
                k: v for k, v in today.items()
                if (track == "early" and (k.startswith("early_") or k == "summary_text" or k == "has_early_snapshot"))
                or (track == "live" and (k.startswith("live_") or k in ("has_live_snapshot", "last_wave_receipt", "corner_pending_count")))
            }},
            "FAILED" if error else "MISSING" if missing else "READY" if any(not p.get("voided") for p in picks) else "EMPTY",
            error,
        )
    for lane, key, items, prefix in (("ww_win_dd", "ww_win_dd", "picks", "ww"),
                                     ("jc_big5_2x1", "jc_parlay", "parlays", "jc")):
        payload = ((feed.get(key) or {}).get("by_date") or {}).get(day)
        marker = {}
        if snapshots is not None:
            path = snapshots / f"addons_{prefix}_status_{day}.json"
            marker = read_marker(path)
        failed = marker.get("status") in ("failed", "exhausted") or (payload or {}).get("status") == "failed"
        missing = payload is None or (payload or {}).get("status") in ("missing_data", "running")
        result[lane] = (
            {"sales_date": day, "payload": payload},
            "FAILED" if failed else "MISSING" if missing else "READY" if payload.get(items) else "EMPTY",
            marker.get("error") or (payload or {}).get("error"),
        )
    zc = feed.get("zc_lottery")
    # 传足按期号发布；已开奖历史保持原样，不把历史期数视为本期新供给。
    active = [i for i in (zc or {}).get("issues", []) if not (i.get("settlement") or {}).get("all_finished")]
    result["zc_leadgen"] = (
        {"sales_date": day, "payload": zc},
        "MISSING" if zc is None or ((zc or {}).get("next_preview") and not active) else "READY" if active else "EMPTY",
        None,
    )
    return result


def digest_payload(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def read_drift_alerts(snapshots: Path, day: str) -> dict:
    """仅消费同销售日已成熟的独立只读收据；无证据不宣称健康。"""
    path = snapshots / "audit" / f"drift_metrics_{day}.json"
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    if not isinstance(doc, dict) or doc.get("sales_date") != day or doc.get("matured") is not True:
        return {}
    alerts = {}
    lanes = doc.get("lanes")
    if not isinstance(lanes, dict):
        return {}
    for lane, metrics in lanes.items():
        if lane not in ALL_LANES:
            continue
        try:
            alerts[lane] = evaluate_three_ledgers(lane=lane, **metrics).action
        except (TypeError, ValueError):
            alerts[lane] = "UNAVAILABLE：三账指标不完整或不合法"
    return alerts


def snapshot_status(targets: dict, drift_alerts: dict | None = None) -> dict:
    return {"schema_version": "1.0", "policy": "ADR-006-3A-ALERT-ONLY", "lanes": {
        lane: {
            "rev": row["rev"], "status": row["status"], "active_release_id": row.get("active_release_id"),
            "last_good_at_utc": row.get("last_good_at_utc"), "error": row.get("error"),
            "drift_alert": (drift_alerts or {}).get(lane, "UNAVAILABLE：暂无同源成熟三账指标"),
        } for lane, row in targets["lanes"].items()
    }}


def sync_lane_pointers_from_feed(feed: dict, *, store_dir: Path, slot: str = "manual",
                                 drift_alerts: dict | None = None, snapshots: Path | None = None) -> dict:
    """只更新发行收据；正常路径绝不更改 V3.4 的 Feed 内容。"""
    store = LanePointerStore(store_dir)
    for lane, (payload, status, error) in lane_payloads(feed, snapshots).items():
        cur = store.load_targets()["lanes"][lane]
        if status in ("FAILED", "MISSING"):
            store.mark_lane_failed(lane, error=error or status, expected_rev=cur["rev"], missing=status == "MISSING")
            continue
        digest = digest_payload(payload)
        if cur.get("artifact_sha256") == digest and cur.get("status") == status:
            continue
        # 上传失败所留下的候选收据不会被误认为已发布；重试使用新的不可变 ID。
        release_id = f"{lane}_{payload['sales_date'].replace('-', '')}_{digest[:10]}_{uuid4().hex}"
        store.commit_lane(lane, release_id=release_id, artifact_sha256=digest,
                          payload=payload, expected_rev=cur["rev"], status=status)
    return snapshot_status(store.load_targets(), drift_alerts if drift_alerts is not None else (
        read_drift_alerts(snapshots, feed["current_sales_date"]) if snapshots is not None else {}
    ))


def _settled(value: Any) -> list:
    """仅用于回滚门禁：禁止覆盖已结算或官方历史合同。"""
    if isinstance(value, list):
        return [row for item in value for row in _settled(item)]
    if not isinstance(value, dict):
        return []
    if str(value.get("outcome") or value.get("result") or "").lower() in (
        "won", "lost", "win", "loss", "push", "half_win", "half_loss", "half_won", "half_lost", "void",
    ) or (isinstance(value.get("settlement"), dict) and value["settlement"].get("all_finished")):
        return [value]
    return [row for item in value.values() for row in _settled(item)]


def restore_lane(feed: dict, lane: str, payload: dict) -> dict:
    """重组真实 Feed 的单线当前销售日产物；已结算内容变化时拒绝回滚。"""
    if lane not in ALL_LANES or payload.get("sales_date") != feed["current_sales_date"]:
        raise ValueError("仅允许同销售日的已发行产物回滚")
    before = lane_payloads(feed)[lane][0]
    if digest_payload(payload) == digest_payload(before):
        return deepcopy(feed)
    if _settled(before) != _settled(payload):
        raise ValueError("回滚会改变已结算合同，拒绝执行")
    staged = deepcopy(feed)
    day = feed["current_sales_date"]
    if lane in ("big5_early", "big5_live"):
        track = lane.removeprefix("big5_")
        if "picks" not in payload:
            raise ValueError("旧收据未保存完整选单，无法安全回滚")
        current = [p for p in staged["picks"] if not (p.get("sales_date") == day and p.get("slot") == track)]
        staged["picks"] = sorted(current + deepcopy(payload["picks"]),
                                 key=lambda p: (p["kickoff_bjt"], p["pick_id"], p["slot"]))
        # 不改历史日期及其他运行线；恢复本线当日状态。
        status = staged["daily_status"][day]
        status.update(payload.get("daily_status", {}))
        if track == "early":
            status["early_state"] = payload["state"]
            status["early_pick_count"] = sum(not p.get("voided") for p in payload["picks"])
        else:
            status["live_review_state"] = payload["state"]
    elif lane == "zc_leadgen":
        # 传足只能回滚同一期的当前产物，不能增删或重写以前已发行期次。
        current_zc = staged["zc_lottery"]
        previous_zc = payload["payload"]
        now_issues, old_issues = current_zc.get("issues", []), previous_zc.get("issues", [])
        if (not now_issues or not old_issues or now_issues[0].get("draw_num") != old_issues[0].get("draw_num")
                or now_issues[1:] != old_issues[1:]):
            raise ValueError("传足回滚涉及跨期历史，拒绝执行")
        staged["zc_lottery"] = deepcopy(previous_zc)
    else:
        key = "ww_win_dd" if lane == "ww_win_dd" else "jc_parlay"
        staged[key]["by_date"][day] = deepcopy(payload["payload"])
    return staged

def publish_with_receipts(feed: dict, *, store_dir: Path, output: Path, snapshots: Path,
                          upload, write_json, rollback: tuple[str, str] | None = None, expected_day: str | None = None) -> dict:
    """旧看板继续读完整 Feed；只有上传成功后才推进本地已发布指针。
    
    先生成不可变候选，再上传真实 Feed，最后提交已发行记录和指针。上传失败不推进任何线。
    本函数由调用方的单机发布锁串行保护。
    """
    from tempfile import TemporaryDirectory
    from shutil import copyfile

    store = LanePointerStore(store_dir)
    store_dir.mkdir(parents=True, exist_ok=True)
    published_path = store_dir / "published_feed.json"
    with TemporaryDirectory(prefix="publish_", dir=store_dir) as folder:
        stage = LanePointerStore(Path(folder))
        if store.targets_path.is_file():
            copyfile(store.targets_path, stage.targets_path)
        if rollback:
            lane, release_id = rollback
            if lane not in ALL_LANES or Path(release_id).name != release_id:
                raise ValueError("非法回滚目标")
            if not published_path.is_file():
                raise ValueError("尚无经上传确认的 Feed，禁止回滚")
            feed = json.loads(published_path.read_text(encoding="utf-8-sig"))
            if expected_day is not None and feed["current_sales_date"] != expected_day:
                raise ValueError("已发布 Feed 非当前销售日，禁止回滚")
            rel = store.releases_dir / lane / f"{release_id}.json"
            record = json.loads(rel.read_text(encoding="utf-8-sig"))
            if digest_payload(record["payload"]) != record["artifact_sha256"]:
                raise ValueError("回滚合同摘要不一致")
            feed = restore_lane(feed, lane, record["payload"])
            stage_rel = stage.releases_dir / lane / rel.name
            stage_rel.parent.mkdir(parents=True, exist_ok=True)
            copyfile(rel, stage_rel)
            current = stage.load_targets()["lanes"][lane]
            stage.rollback_lane(lane, target_release_id=release_id, expected_rev=current["rev"])
            previous_alerts = {k: v.get("drift_alert") for k, v in (feed.get("lane_release_status") or {}).get("lanes", {}).items()}
            status = snapshot_status(stage.load_targets(), previous_alerts)
        else:
            status = sync_lane_pointers_from_feed(feed, store_dir=stage.root_dir, snapshots=snapshots)
            # 缺失或故障且有同销售日的已发行产物，尽可能保留该线；其他四线照常发布。
            for lane, row in status["lanes"].items():
                if row["status"] != "STALE":
                    continue
                rel = store.releases_dir / lane / f"{row['active_release_id']}.json"
                if not rel.is_file():
                    continue
                old = json.loads(rel.read_text(encoding="utf-8-sig"))
                current_payload = lane_payloads(feed)[lane][0]
                # 已存在的当日选单/结算结果优先：只补缺失线，不覆盖新结算。
                current_items = current_payload.get("picks")
                if lane in ("ww_win_dd", "jc_big5_2x1"):
                    current_items = (current_payload.get("payload") or {}).get("picks" if lane == "ww_win_dd" else "parlays")
                if lane == "zc_leadgen" or current_items:
                    continue
                if old["payload"].get("sales_date") != feed["current_sales_date"]:
                    continue
                try:
                    feed = restore_lane(feed, lane, old["payload"])
                except ValueError:
                    pass
        # 真实对外载荷的指纹独立于 last-good 指针，失败时也可核对实际展示内容。
        for lane, (payload, _, _) in lane_payloads(feed).items():
            status["lanes"][lane]["served_payload_sha256"] = digest_payload(payload)
        feed = {**feed, "lane_release_status": status}
        json.dumps(feed, allow_nan=False)
        candidate = Path(folder) / "latest_picks.json"
        write_json(candidate, feed)
        # 上传前校验全部目标；上传失败不留可被回滚的未发行 release。
        records = [(rel, store.releases_dir / rel.relative_to(stage.releases_dir))
                   for rel in stage.releases_dir.glob("*/*.json")]
        for rel, dest in records:
            if dest.exists() and dest.read_bytes() != rel.read_bytes():
                raise ValueError("不可变 release 内容冲突")
        upload(candidate)
        # 仅上传确认后保存不可变发行产物，再推进本地已发布指针。
        for rel, dest in records:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                with dest.open("xb") as out:
                    out.write(rel.read_bytes())
        write_json(published_path, feed)
        write_json(output, feed)
        write_json(store.targets_path, stage.load_targets())
        return feed
