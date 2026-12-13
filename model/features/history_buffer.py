"""历史完赛状态的统一冲刷时间边界与轻量等待队列。"""
from __future__ import annotations

import functools
import re

import pandas as pd

# 仅对严格 UTC ISO 标量字符串走有界缓存快路径，其余输入原样回退 pd.to_datetime 保持语义一致。
_UTC_ISO_RE = re.compile(r"20\d{2}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,9})?(?:Z|\+00:00)")


@functools.lru_cache(maxsize=16384)
def _parse_utc_iso_cached(text: str) -> pd.Timestamp:
    return pd.Timestamp(text).as_unit("ns")


def _parse_utc_ts(value, *, errors: str = "coerce") -> pd.Timestamp:
    """解析单个 UTC 时间戳：严格 UTC ISO 标量走有界缓存快路径，避免冷构表重复推断格式。"""
    if value is None:
        return pd.NaT
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return pd.NaT
        return value.tz_convert("UTC") if value.tzinfo is not None else value.tz_localize("UTC")
    if isinstance(value, str) and _UTC_ISO_RE.fullmatch(value):
        try:
            return _parse_utc_iso_cached(value)
        except ValueError:
            pass
    return pd.to_datetime(value, utc=True, errors=errors)


def compute_ready_at(kickoff_utc, minutes: int = 150, *, available_at=None,
                     actual_end_at=None, label_available_at=None) -> pd.Timestamp:
    """统一就绪时刻：严格取 (kickoff + minutes) 与所有显式可得时间的最大值。"""
    kickoff = _parse_utc_ts(kickoff_utc, errors="coerce")
    floor_time = kickoff + pd.Timedelta(minutes=minutes) if pd.notna(kickoff) else pd.NaT
    candidates = [floor_time]
    for value in (available_at, actual_end_at, label_available_at):
        ts = _parse_utc_ts(value, errors="coerce")
        if pd.notna(ts):
            candidates.append(ts)
    valid = [ts for ts in candidates if pd.notna(ts)]
    return max(valid) if valid else pd.NaT


def history_is_ready(kickoff_utc, as_of_utc, minutes: int = 150, *, available_at=None,
                     actual_end_at=None, label_available_at=None) -> bool:
    """统一守住 150 分钟硬下限与显式发布/完赛时间，取最晚者与 as_of 比较。"""
    ready_at = compute_ready_at(
        kickoff_utc,
        minutes=minutes,
        available_at=available_at,
        actual_end_at=actual_end_at,
        label_available_at=label_available_at,
    )
    as_of = _parse_utc_ts(as_of_utc, errors="coerce")
    return bool(pd.notna(ready_at) and pd.notna(as_of) and ready_at <= as_of)


class HistoryEventBuffer:
    """按显式可用时刻或 150 分钟 fallback 保存历史事件，并按事件 ID 去重。"""

    def __init__(self, minutes: int = 150):
        self.minutes = int(minutes)
        self._pending: dict[object, dict] = {}
        self._applied: set[object] = set()
        self._watermark: pd.Timestamp | None = None

    def push(self, event_id, kickoff_utc, payload, *, available_at=None) -> bool:
        """加入待缓冲事件；重复 ID（包括已经应用的 ID）不会覆盖原事件。"""
        if event_id in self._applied or event_id in self._pending:
            return False
        kickoff = _parse_utc_ts(kickoff_utc, errors="coerce")
        if pd.isna(kickoff):
            raise ValueError(f"无效的历史事件开球时间：{kickoff_utc!r}")
        payload_dict = payload if isinstance(payload, dict) else {}
        ready_at = compute_ready_at(
            kickoff,
            minutes=self.minutes,
            available_at=available_at if available_at is not None else payload_dict.get("available_at"),
            actual_end_at=payload_dict.get("actual_end_at"),
            label_available_at=payload_dict.get("label_available_at"),
        )
        # 若显式参数 available_at 与 payload 中字段均存在，也全部纳入取最大。
        if available_at is not None and payload_dict.get("available_at") is not None:
            extra_ready = compute_ready_at(kickoff, minutes=self.minutes, available_at=payload_dict.get("available_at"))
            if pd.notna(extra_ready) and (pd.isna(ready_at) or extra_ready > ready_at):
                ready_at = extra_ready
        self._pending[event_id] = {
            "event_id": event_id,
            "kickoff_utc": kickoff.isoformat(),
            "available_at": ready_at.isoformat(),
            "payload": payload,
        }
        return True

    def drain_ready(self, as_of_utc, force: bool = False) -> list[dict]:
        """仅取出不晚于当前 as_of_utc 的已到期事件；水位单调记录历史最大推进点，但绝不用历史高水位提前吐出未来事件。"""
        as_of = _parse_utc_ts(as_of_utc, errors="coerce")
        if pd.notna(as_of) and (self._watermark is None or as_of > self._watermark):
            self._watermark = as_of
        ready = []
        for event_id, event in list(self._pending.items()):
            available_at = _parse_utc_ts(event["available_at"], errors="raise")
            if force or (pd.notna(as_of) and available_at <= as_of):
                ready.append(event)
                self._applied.add(event_id)
                del self._pending[event_id]
        ready.sort(key=lambda item: (item["available_at"], str(item["event_id"])))
        return ready

    def export_state(self) -> dict:
        """导出纯 Python 状态，供 joblib 等 checkpoint 直接持久化。"""
        return {
            "minutes": self.minutes,
            "pending": list(self._pending.values()),
            "applied": list(self._applied),
            "watermark": self._watermark.isoformat() if self._watermark is not None else None,
        }

    def restore_state(self, state: dict) -> None:
        """从 checkpoint 恢复队列、水位及去重集合；缺字段视为安全空状态。"""
        self.minutes = int(state.get("minutes", self.minutes))
        self._applied = set(state.get("applied", ()))
        self._pending = {
            event["event_id"]: dict(event)
            for event in state.get("pending", ())
            if event["event_id"] not in self._applied
        }
        watermark = _parse_utc_ts(state.get("watermark"), errors="coerce")
        self._watermark = watermark if pd.notna(watermark) else None
