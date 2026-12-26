"""五线独立不可变发布指针、CAS 防倒退提交、单线故障隔离与秒级回滚。

严格遵循 ADR-006 3A 拍板口径：
- 五条运行线（big5_live / big5_early / ww_win_dd / jc_big5_2x1 / zc_leadgen）各自独立版本代次 rev；
- 单线故障（FAILED / MISSING）绝不连坐其余四条线，且保留故障线最后一次成功产物并标 STALE 与原发行时刻；
- 单线秒级回滚仅原子切换该线的 serving_targets.json 指针，绝不改写历史已发行产物或战绩。
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from functools import wraps
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Mapping

from app.cloud_scheduler import file_lock

ALL_LANES: tuple[str, ...] = (
    "big5_live",
    "big5_early",
    "ww_win_dd",
    "jc_big5_2x1",
    "zc_leadgen",
)
LANE_STATES: tuple[str, ...] = ("READY", "EMPTY", "MISSING", "FAILED", "STALE", "EXPIRED")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8-sig")
    os.replace(tmp, path)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _locked(method):
    """发布安装与人工回滚共享同一 CAS 锁，远端 IO 不占用此锁。"""
    @wraps(method)
    def write(self, *args, **kwargs):
        with file_lock(self.root_dir / "targets.lock") as acquired:
            if not acquired:
                raise RuntimeError("五线指针忙，请重试")
            return method(self, *args, **kwargs)
    return write


class LanePointerStore:
    """基于不可变 release 记录 + 单一原子 serving_targets.json 的五线指针仓库。"""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.releases_dir = self.root_dir / "releases"
        self.targets_path = self.root_dir / "serving_targets.json"

    def load_targets(self) -> dict[str, Any]:
        if not self.targets_path.is_file():
            return {
                "schema_version": "1.0",
                "updated_at_utc": _utc_now_iso(),
                "lanes": {
                    lane: {
                        "rev": 0,
                        "status": "EMPTY",
                        "active_release_id": None,
                        "last_good_release_id": None,
                        "last_good_at_utc": None,
                        "error": None,
                    }
                    for lane in ALL_LANES
                },
            }
        return json.loads(self.targets_path.read_text(encoding="utf-8-sig"))

    def write_publication(self, txn: Mapping[str, Any]) -> None:
        _atomic_write_json(self.root_dir / "publication.json", txn)

    @_locked
    def install_verified(self, txn: Mapping[str, Any]) -> None:
        """先补齐不可变记录，最后一次替换五线指针；崩溃后相同记录可继续。"""
        if (txn.get("status") != "verified_remote" or not txn.get("feed_sha256")
                or txn.get("remote_sha256") != txn["feed_sha256"]):
            raise ValueError("未取得匹配的远端字节读回")
        current = self.load_targets()["lanes"]
        if current == txn["targets"]["lanes"]:
            return
        if current != txn["base_lanes"]:
            raise ValueError("准备期间指针代次冲突，拒绝覆盖")
        for record in txn["records"]:
            lane, release_id = record["lane"], record["release_id"]
            if lane not in ALL_LANES or Path(release_id).name != release_id:
                raise ValueError("非法发布身份")
            dest = self.releases_dir / lane / (release_id + ".json")
            dest.parent.mkdir(parents=True, exist_ok=True)
            # 先完整写临时文件再原子创建硬链，既不可覆盖，也不遗留半个 release。
            with NamedTemporaryFile(dir=dest.parent, delete=False) as fh:
                tmp = Path(fh.name)
                try:
                    fh.write((json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode("utf-8-sig"))
                    fh.flush()
                    os.fsync(fh.fileno())
                except BaseException:
                    fh.close()
                    tmp.unlink(missing_ok=True)
                    raise
            try:
                os.link(tmp, dest)
            except FileExistsError:
                if json.loads(dest.read_text(encoding="utf-8-sig")) != record:
                    raise ValueError("不可变记录与准备区不符")
            finally:
                tmp.unlink(missing_ok=True)
        _atomic_write_json(self.targets_path, txn["targets"])

    @_locked
    def commit_lane(
        self,
        lane: str,
        *,
        release_id: str,
        artifact_sha256: str,
        payload: Mapping[str, Any],
        expected_rev: int,
        status: str = "READY",
    ) -> dict[str, Any]:
        """CAS 校验代次后原子落盘不可变 release 与单线指针（拒绝并发覆盖或版本倒退）。"""
        if lane not in ALL_LANES:
            raise ValueError(f"非法产品线：{lane}")
        if status not in ("READY", "EMPTY"):
            raise ValueError(f"正常提交状态仅允许 READY / EMPTY，当前：{status}")

        targets = self.load_targets()
        cur = targets["lanes"][lane]
        if int(cur["rev"]) != int(expected_rev):
            raise ValueError(f"{lane} 代次冲突：expected_rev={expected_rev}, actual_rev={cur['rev']}")

        # 不可变 release 文件使用 O_EXCL 原子创建，防止覆写历史已发版本。
        rel_path = self.releases_dir / lane / f"{release_id}.json"
        rel_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "lane": lane,
            "release_id": release_id,
            "rev": int(expected_rev) + 1,
            "committed_at_utc": _utc_now_iso(),
            "artifact_sha256": artifact_sha256,
            "status": status,
            "payload": dict(payload),
        }
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        fd = os.open(str(rel_path), flags)
        try:
            with os.fdopen(fd, "w", encoding="utf-8-sig") as fh:
                fh.write(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        except Exception:
            try:
                os.close(fd)
            except OSError:
                pass
            raise

        now_iso = record["committed_at_utc"]
        targets["updated_at_utc"] = now_iso
        targets["lanes"][lane] = {
            "rev": int(expected_rev) + 1,
            "status": status,
            "active_release_id": release_id,
            "last_good_release_id": release_id,
            "last_good_at_utc": now_iso,
            "artifact_sha256": artifact_sha256,
            "error": None,
        }
        _atomic_write_json(self.targets_path, targets)
        return targets["lanes"][lane]

    @_locked
    def mark_lane_failed(self, lane: str, *, error: str, expected_rev: int) -> dict[str, Any]:
        """标记单线故障：按 ADR-006 3A 保留最近一次有效产物并标 STALE，绝不连坐其余四条线。"""
        if lane not in ALL_LANES:
            raise ValueError(f"非法产品线：{lane}")
        targets = self.load_targets()
        cur = targets["lanes"][lane]
        if int(cur["rev"]) != int(expected_rev):
            raise ValueError(f"{lane} 代次冲突：expected_rev={expected_rev}, actual_rev={cur['rev']}")

        has_last_good = bool(cur.get("last_good_release_id"))
        targets["updated_at_utc"] = _utc_now_iso()
        targets["lanes"][lane] = {
            **cur,
            "rev": int(expected_rev) + 1,
            # 有历史有效版本则保留旧版本对外展示并标 STALE，无则标 FAILED
            "status": "STALE" if has_last_good else "FAILED",
            "active_release_id": cur.get("last_good_release_id"),
            "error": str(error),
        }
        _atomic_write_json(self.targets_path, targets)
        return targets["lanes"][lane]

    @_locked
    def rollback_lane(self, lane: str, *, target_release_id: str, expected_rev: int) -> dict[str, Any]:
        """单线秒级回滚：仅将指定线指针切换回既有不可变 release，不动其他四线及历史产物。"""
        if lane not in ALL_LANES:
            raise ValueError(f"非法产品线：{lane}")
        if not isinstance(target_release_id, str) or not target_release_id or Path(target_release_id).name != target_release_id:
            raise ValueError("非法回滚目标身份")
        rel_path = self.releases_dir / lane / f"{target_release_id}.json"
        if not rel_path.is_file():
            raise FileNotFoundError(f"回滚目标不存在：{rel_path}")
        rel_doc = json.loads(rel_path.read_text(encoding="utf-8-sig"))
        # 回滚只接受原线已发行的完整记录，不能将空仓或故障补写成 READY。
        if not isinstance(rel_doc, dict) or rel_doc.get("lane") != lane or rel_doc.get("release_id") != target_release_id:
            raise ValueError("回滚目标产品线或 release_id 不匹配")
        if rel_doc.get("status") not in ("READY", "EMPTY"):
            raise ValueError("回滚目标状态仅允许 READY / EMPTY")
        stamp = rel_doc.get("committed_at_utc")
        if not isinstance(stamp, str) or datetime.fromisoformat(stamp).utcoffset() != timedelta(0):
            raise ValueError("回滚目标缺少有效 UTC 发行时刻")
        digest = rel_doc.get("artifact_sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise ValueError("回滚目标缺少有效 artifact_sha256")

        targets = self.load_targets()
        cur = targets["lanes"][lane]
        if int(cur["rev"]) != int(expected_rev):
            raise ValueError(f"{lane} 代次冲突：expected_rev={expected_rev}, actual_rev={cur['rev']}")

        targets["updated_at_utc"] = _utc_now_iso()
        targets["lanes"][lane] = {
            "rev": int(expected_rev) + 1,
            "status": rel_doc["status"],
            "active_release_id": target_release_id,
            "last_good_release_id": target_release_id,
            "last_good_at_utc": rel_doc["committed_at_utc"],
            "artifact_sha256": rel_doc["artifact_sha256"],
            "error": None,
            "rolled_back_from": cur.get("active_release_id"),
        }
        _atomic_write_json(self.targets_path, targets)
        return targets["lanes"][lane]
