"""阶段 1 历史缓冲队列的合成回归测试，不依赖生产比赛主库。"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.features.build_big5_v2 import _plan_incremental
from model.features.history_buffer import HistoryEventBuffer
from model.features.multi_season_state import build_multi_season_state


def test_history_buffer_waits_deduplicates_and_restores():
    """14:00 事件在 15:00 仍不可见，恢复后到期只交付一次。"""
    buffer = HistoryEventBuffer()
    assert buffer.push(1, "2026-01-01T14:00:00Z", {"points": 3})
    assert not buffer.push(1, "2026-01-01T14:00:00Z", {"points": 99})

    assert buffer.drain_ready("2026-01-01T15:00:00Z") == []
    checkpoint = buffer.export_state()
    assert len(checkpoint["pending"]) == 1
    restored = HistoryEventBuffer()
    restored.restore_state(checkpoint)

    ready = restored.drain_ready("2026-01-01T17:00:00Z")
    assert [event["payload"]["points"] for event in ready] == [3]
    assert restored.drain_ready("2026-01-01T18:00:00Z") == []
    assert not restored.push(1, "2026-01-01T14:00:00Z", {"points": 5})


def test_same_kickoff_events_are_not_ready_for_each_other():
    buffer = HistoryEventBuffer()
    buffer.push("home", "2026-01-01T14:00:00Z", {"score": 1})
    buffer.push("away", "2026-01-01T14:00:00Z", {"score": 2})
    assert buffer.drain_ready("2026-01-01T14:00:00Z") == []
    assert len(buffer.export_state()["pending"]) == 2


def _spine_row(fid, kickoff, home, away, hg=None, ag=None):
    """构造跨季状态所需的最小脊柱行，缺失统计保留为 NaN。"""
    return {
        "fixture_id": fid,
        "kickoff_utc": kickoff,
        "league": "ENG-Premier-League",
        "season": "2025-26",
        "norm_home": home,
        "norm_away": away,
        "pitch_id": None,
        "status": "finished",
        "home_goals": hg,
        "away_goals": ag,
        "home_yellows": 0,
        "away_yellows": 0,
        "home_reds": 0,
        "away_reds": 0,
        "has_pitch_stats": False,
        "has_pitch_adv": False,
    }


def test_multi_season_state_keeps_waiting_match_and_applies_once(tmp_path):
    """验证多季状态消费者的 60/180 分钟边界及事件只应用一次。"""
    db_path = tmp_path / "synthetic.sqlite"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE fixtures (fixture_id INTEGER, raw_json TEXT)")
        conn.execute("CREATE TABLE context_raw (source TEXT, kind TEXT, match_id TEXT, payload TEXT)")
        conn.execute("CREATE TABLE pitch_raw (pitch_id TEXT, kind TEXT, payload TEXT)")

    spine = pd.DataFrame([
        _spine_row(1, "2026-01-01T14:00:00Z", "A", "B", 3, 0),
        _spine_row(2, "2026-01-01T15:00:00Z", "A", "C", 0, 0),
        _spine_row(3, "2026-01-01T17:00:00Z", "A", "D", 0, 0),
        _spine_row(4, "2026-01-01T18:00:00Z", "A", "E", 0, 0),
    ])
    state = build_multi_season_state(spine, db_path=db_path).set_index("fixture_id")

    assert state.loc[2, "home_pts"] == 0  # 14:00 赛果在 15:00 仍处于缓冲期
    assert state.loc[3, "home_pts"] == 3  # 17:00 已超过 150 分钟缓冲
    assert state.loc[4, "home_pts"] == 4  # 后续仅增加 17:00 平局的 1 分


def test_incremental_plan_replays_non_tail_additions_and_accepts_append():
    """新增赛事在尾部时可续算；同开球补录触发赛季快照回放。"""
    spine = pd.DataFrame([
        {"fixture_id": 8, "season_norm": "2024-25", "kickoff_utc": "2025-08-01T14:00:00Z"},
        {"fixture_id": 10, "season_norm": "2025-26", "kickoff_utc": "2026-01-01T14:00:00Z"},
        {"fixture_id": 11, "season_norm": "2025-26", "kickoff_utc": "2026-01-01T15:00:00Z"},
        {"fixture_id": 12, "season_norm": "2025-26", "kickoff_utc": "2026-01-01T17:00:00Z"},
    ])
    old_signatures = {8: "z", 10: "a", 11: "b"}
    old_meta = {
        8: {"season_norm": "2024-25"},
        10: {"season_norm": "2025-26"},
        11: {"season_norm": "2025-26"},
    }
    assert _plan_incremental(spine, old_signatures, {8: "z", 10: "a", 11: "b", 12: "c"}, old_meta, {})["action"] == "append"

    late_spine = pd.concat([
        spine,
        pd.DataFrame([{"fixture_id": 9, "season_norm": "2025-26", "kickoff_utc": "2026-01-01T14:00:00Z"}]),
    ], ignore_index=True).sort_values(["kickoff_utc", "fixture_id"], kind="stable")
    current_signatures = {8: "z", 10: "a", 11: "b", 9: "c"}
    snapshot = {"2025-26": {"start_kickoff": "2026-01-01T14:00:00Z", "state": {"history_buffer": {}, "max_processed_kickoff_utc": "2025-08-01T14:00:00Z"}}}
    plan = _plan_incremental(late_spine, old_signatures, current_signatures, old_meta, snapshot)
    assert plan["action"] == "rollback"  # 同开球补录回退到已有赛季边界快照
    assert _plan_incremental(late_spine, old_signatures, current_signatures, old_meta, {})["action"] == "full"


def test_full_and_checkpoint_sliced_queue_results_match():
    """切片 checkpoint 恢复后应用的事件和值与全量队列推进完全一致。"""
    events = [
        (1, "2026-01-01T14:00:00Z", 3.0),
        (2, "2026-01-01T15:00:00Z", 1.0),
        (3, "2026-01-01T17:00:00Z", 2.0),
    ]

    def process(queue, selected, current_total=0.0):
        visible = []
        for event_id, kickoff, value in selected:
            current_total += sum(event["payload"] for event in queue.drain_ready(kickoff))
            visible.append(current_total)
            queue.push(event_id, kickoff, value)
        return visible, current_total

    whole, _ = process(HistoryEventBuffer(), events)
    first = HistoryEventBuffer()
    prefix_visible, prefix_total = process(first, events[:2])
    resumed = HistoryEventBuffer()
    resumed.restore_state(first.export_state())
    suffix_visible, _ = process(resumed, events[2:], prefix_total)
    sliced = prefix_visible + suffix_visible
    assert max(abs(full_value - sliced_value) for full_value, sliced_value in zip(whole, sliced)) <= 1e-12
    assert whole == [0.0, 0.0, 3.0]
