"""看板发布层纯函数状态机与波次进度统计。

设计目标：
  1. 将早临双轨状态裁决收口为单一纯函数（单处唯一赋值，杜绝循环内反复改写）；
  2. 将特殊赛况（改期/延期/腰斩）赛后展示规则集中管理（红单算红，非红/终止/过期撤回）；
  3. 合并未开赛排程与历史快照的开球时刻集合统计波次进度，避免比赛开球离开
     upcoming_fixtures 后把 waves_done / live_waves_total 截断成 1/1。
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Iterable, Mapping, Sequence

VALID_RAW_STATUSES = frozenset({
    "confirmed", "line_shifted", "cancelled", "reversed", "attenuated", "added", "early_only",
})
TERMINAL_SPECIAL_STATUSES = frozenset({"abandoned", "cancelled", "canceled", "awarded"})
LONG_UNRESOLVED_SPECIAL_STATUSES = frozenset({
    "postponed", "delayed", "rescheduled", "deferred", "suspended", "interrupted",
})
SPECIAL_SETTLEMENT_GRACE = timedelta(hours=3)


def resolve_track_status(
    *,
    early_pick: Mapping | None,
    live_pick: Mapping | None,
    raw_status: str,
    special_case: bool,
    due_for_live_now: bool,
    has_live_evidence: bool,
    live_confirm_policy: str,
    is_reversed: bool,
    is_s2_swapped: bool,
    is_s2_replaced: bool,
    voided_candidate: bool,
    signal_track: str = "main",
) -> tuple[bool, str]:
    """单一真源裁决某条五大联赛信号的展示状态。

    返回 (keep, track_status)：keep=False 表示按当前策略拦截不展示。
    """
    # 1. 特殊赛况（改期/延期/腰斩）：临场不更新，先锁定早盘态，后续按赛果裁决留红撤黑。
    if special_case:
        return (early_pick is not None), "early_only"

    # 独立角球线自行确认，不参与 S2 的同类换盘、替换或临场新增拦截。
    if signal_track == "corner_solo":
        if raw_status in VALID_RAW_STATUSES:
            return True, raw_status
        if early_pick and live_pick:
            e_line, l_line = early_pick.get("line"), live_pick.get("line")
            shifted = e_line is not None and l_line is not None and abs(float(l_line) - float(e_line)) > 1e-9
            return True, "line_shifted" if shifted else "confirmed"
        return True, "cancelled" if early_pick and due_for_live_now and has_live_evidence else (
            "early_only" if early_pick else "added"
        )

    # 2. 先确定基础轨迹状态（不含 S2 拦截）。
    if raw_status in VALID_RAW_STATUSES:
        status = raw_status
    elif early_pick and live_pick:
        e_line, l_line = early_pick.get("line"), live_pick.get("line")
        shifted = e_line is not None and l_line is not None and abs(float(l_line) - float(e_line)) > 1e-9
        status = "line_shifted" if shifted else "confirmed"
    elif early_pick and is_reversed:
        status = "reversed"
    elif early_pick:
        # 只要已到达该场 T-20 临场波次且存在临场打分/快照证据而未入选，必须标记为临场撤回。
        status = "cancelled" if (due_for_live_now and has_live_evidence) else "early_only"
    else:
        status = "added"

    # 3. 路线 B 早临分层（route_b_layered）：放行全部临场正式单（同盘确认/同大类换盘/临场首发新晋），
    #    早临共识允许 90+ 重点（1.5u），临场新晋（added）由发布层锁 1.0u 常规（封顶 89 分）。
    if live_confirm_policy == "route_b_layered":
        if live_pick:
            if early_pick and (early_pick.get("_official_pick") or not live_pick.get("_official_pick")):
                e_line, l_line = early_pick.get("line"), live_pick.get("line")
                shifted = raw_status == "line_shifted" or (
                    e_line is not None and l_line is not None and abs(float(l_line) - float(e_line)) > 1e-9
                )
                status = "line_shifted" if shifted else "confirmed"
            elif is_s2_swapped:
                status = "swapped"
            else:
                status = "added"
        if is_s2_replaced:
            status = "cancelled"
        return True, status

    # 4. S2（same_category_swap）策略收口：放行同盘确认与同大类换盘，拦截参考单抬轿与临场纯新晋。
    if live_confirm_policy == "same_category_swap":
        if live_pick:
            if early_pick and (early_pick.get("_official_pick") or not live_pick.get("_official_pick")):
                e_line, l_line = early_pick.get("line"), live_pick.get("line")
                shifted = raw_status == "line_shifted" or (
                    e_line is not None and l_line is not None and abs(float(l_line) - float(e_line)) > 1e-9
                )
                status = "line_shifted" if shifted else "confirmed"
            elif is_s2_swapped:
                status = "swapped"
            elif not voided_candidate:
                return False, "dropped"
        if is_s2_replaced:
            status = "cancelled"
        if live_pick and status not in ("confirmed", "line_shifted", "swapped") and not voided_candidate:
            return False, "dropped"

    if live_confirm_policy == "exclude_added" and status == "added" and not voided_candidate:
        return False, "dropped"
    return True, status


def resolve_special_settlement(
    *,
    outcome: str | None,
    fixture_status: str,
    special_kickoff: datetime | None,
    now_bjt: datetime,
) -> tuple[str, str, bool]:
    """裁决特殊赛况赛后展示态。

    返回 (track_status, track_reason, exclude_from_settlement)：
      - 红单（win/half_win）：留在有效区正常计红；
      - 非红（loss/half_loss/push）或终止/超 48h 未结：折叠为撤回且不计黑；
      - 未开赛/未出结果：保持早盘态等待结算。
    """
    status_low = str(fixture_status or "").casefold()
    expired = (
        status_low in LONG_UNRESOLVED_SPECIAL_STATUSES
        and special_kickoff is not None
        and now_bjt >= special_kickoff + SPECIAL_SETTLEMENT_GRACE
    )
    if outcome in {"win", "half_win"}:
        return "early_only", "特殊赛况", False
    if outcome in {"loss", "half_loss", "push"} or status_low in TERMINAL_SPECIAL_STATUSES or expired:
        return "cancelled", "特殊赛况撤回", True
    return "early_only", "特殊赛况待结", False


def wave_bucket_key(kickoff: datetime | None) -> str | None:
    """按精确到分钟的 UTC 开球时刻归一波次键（与 wave_minutes=0 逐波 T-20 对齐）。"""
    if kickoff is None:
        return None
    if kickoff.tzinfo is None:
        return kickoff.strftime("%Y-%m-%dT%H:%M")
    t = kickoff.utctimetuple()
    return f"{t.tm_year:04d}-{t.tm_mon:02d}-{t.tm_mday:02d}T{t.tm_hour:02d}:{t.tm_min:02d}Z"


def distinct_wave_count(kickoffs: Iterable[datetime | None]) -> int:
    """统计一组开球时刻对应的独立波次数（精确到分钟去重）。"""
    return len({key for dt in kickoffs if (key := wave_bucket_key(dt)) is not None})


def summarize_wave_progress(
    *,
    upcoming_kickoffs: Sequence[datetime],
    early_kickoffs: Sequence[datetime],
    live_kickoffs: Sequence[datetime],
    recorded_waves_done: int,
    has_live_snapshot: bool,
) -> tuple[int, int]:
    """合并未开赛赛程与已落盘快照，计算不会随开球缩水的 (waves_done, waves_total)。"""
    all_keys = {k for dt in (*upcoming_kickoffs, *early_kickoffs, *live_kickoffs) if (k := wave_bucket_key(dt))}
    live_keys = {k for dt in live_kickoffs if (k := wave_bucket_key(dt))}
    total = len(all_keys)
    done = max(int(recorded_waves_done or 0), len(live_keys))
    if has_live_snapshot and done == 0:
        done = 1
    if total > 0:
        done = min(done, total)
    elif done > 0:
        total = done
    return done, total
