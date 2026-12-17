"""五线独立不可变发布指针、CAS 防倒退提交、单线故障隔离与秒级回滚。

严格遵循 ADR-006 3A 拍板口径：
- 五条运行线（big5_live / big5_early / ww_win_dd / jc_big5_2x1 / zc_leadgen）各自独立版本代次 rev；
- 单线故障（FAILED / MISSING）绝不连坐其余四条线，且保留故障线最后一次成功产物并标 STALE 与原发行时刻；
- 单线秒级回滚仅原子切换该线的 serving_targets.json 指针，绝不改写历史已发行产物或战绩。
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Mapping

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
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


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
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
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

    def mark_lane_failed(self, lane: str, *, error: str, expected_rev: int, missing: bool = False) -> dict[str, Any]:
        """标记单线故障：按 ADR-006 3A 保留最近一次有效产物并标 STALE，绝不连坐其余四条线。"""
        if lane not in ALL_LANES:
            raise ValueError(f"非法产品线：{lane}")
        targets = self.load_targets()
        cur = targets["lanes"][lane]
        if int(cur["rev"]) != int(expected_rev):
            raise ValueError(f"{lane} 代次冲突：expected_rev={expected_rev}, actual_rev={cur['rev']}")

        has_last_good = bool(cur.get("last_good_release_id"))
        new_status = "STALE" if has_last_good else ("MISSING" if missing else "FAILED")
        if cur.get("status") == new_status and cur.get("error") == str(error):
            return cur
        targets["updated_at_utc"] = _utc_now_iso()
        targets["lanes"][lane] = {
            **cur,
            "rev": int(expected_rev) + 1,
            # 有历史有效版本则保留旧版本对外展示并标 STALE，无则标 FAILED
            "status": new_status,
            "active_release_id": cur.get("last_good_release_id"),
            "error": str(error),
        }
        _atomic_write_json(self.targets_path, targets)
        return targets["lanes"][lane]

    def rollback_lane(self, lane: str, *, target_release_id: str, expected_rev: int) -> dict[str, Any]:
        """单线秒级回滚：仅将指定线指针切换回既有不可变 release，不动其他四线及历史产物。"""
        if lane not in ALL_LANES:
            raise ValueError(f"非法产品线：{lane}")
        rel_path = self.releases_dir / lane / f"{target_release_id}.json"
        if not rel_path.is_file():
            raise FileNotFoundError(f"回滚目标不存在：{rel_path}")
        rel_doc = json.loads(rel_path.read_text(encoding="utf-8-sig"))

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
