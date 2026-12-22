"""按同一冻结快照批算旧版时点特征，不接生产入口。

索引与查询约 O((历史行+请求数) log(历史行+请求数))；旧合同逐请求返回
全部历史 ID，物化仍需 O(实际返回 ID 数)。不压缩或省略证据来夸大提速。
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right, insort
from collections import defaultdict
from collections.abc import Iterable
from datetime import datetime, timedelta
from math import isfinite
from numbers import Integral

import polars as pl

from matchdata.clock import utc_time
from matchdata.features.features_asof import (
    _ARCHIVE, _EV11, _SCHEDULE, _archive_values, _utc_column, build_asof_features,
)
from matchdata.features.feature_registry import LabelReadySource

_METRICS = (
    ("h_g90", "a_g90", "ev11_rate_edge"),
    ("h_h1_ratio", "a_h1_ratio", "ev11_h1_ratio_edge"),
    ("h_late_cor", "a_late_cor", "ev11_late_push_edge"),
    ("h_sos", "a_sos", "sos_edge_all"),
)
# 二进制浮点均是最小正次正规数的整数倍；精确增量和不受成熟顺序影响。
_QUANTUM = 1 << 1074


class _Counts:
    """Fenwick 累计计数：启用历史位置、查区间数量、反查第 k 个位置。"""

    def __init__(self, size: int) -> None:
        self.tree = [0] * (size + 1)

    def add(self, position: int) -> None:
        i = position + 1
        while i < len(self.tree):
            self.tree[i] += 1
            i += i & -i

    def before(self, stop: int) -> int:
        total = 0
        while stop:
            total += self.tree[stop]
            stop -= stop & -stop
        return total

    def kth(self, rank: int) -> int:
        position = 0
        step = 1 << ((len(self.tree) - 1).bit_length() - 1)
        while step:
            trial = position + step
            if trial < len(self.tree) and self.tree[trial] < rank:
                rank -= self.tree[trial]
                position = trial
            step >>= 1
        return position


class _Team:
    def __init__(self, schedules: list[tuple[datetime, int]]) -> None:
        ordered = sorted(schedules)
        self.kickoffs = [dt for dt, _ in ordered]
        self.positions = {row: i for i, (_, row) in enumerate(ordered)}
        self.counts = _Counts(len(ordered))

    def schedule(self, kickoff: datetime) -> tuple[float, float, float]:
        # 同刻比赛不属于赛程历史；周窗口边界沿用旧版的包含关系。
        upper = self.counts.before(bisect_left(self.kickoffs, kickoff))
        if not upper:
            return 7.0, 0.0, 0.0
        latest = self.kickoffs[self.counts.kth(upper)]
        rest = min(14.0, (kickoff - latest).total_seconds() / 86400.0)
        return rest, *(
            float(upper - self.counts.before(bisect_left(self.kickoffs, kickoff - timedelta(days=days))))
            for days in (7.5, 14.5)
        )


class _Stat:
    def __init__(self) -> None:
        self.total = self.absolute = self.count = 0
        self.unsafe = False

    def add(self, value: float) -> None:
        if not isfinite(value):
            self.unsafe = True
            return
        p, q = value.as_integer_ratio()
        scaled = p * (_QUANTUM // q)
        self.total += scaled
        self.absolute += abs(scaled)
        self.count += 1

    @property
    def can_reorder(self) -> bool:
        # 即使旧版是未补偿的顺序求和，也只允许保守误差界内的重排；
        # 大尺度/非有限值走旧版，不让排序变化引入跨平台浮点漂移。
        return not self.unsafe and self.count * 2**-52 * (self.absolute / (max(1, self.count) * _QUANTUM)) < 2e-13

    def mean(self) -> float:
        return self.total / (self.count * _QUANTUM)


def _ns(frame: pl.DataFrame | None, columns: tuple[str, ...]) -> bool:
    return frame is not None and any(
        isinstance(frame.schema.get(c), pl.Datetime) and frame.schema[c].time_unit == "ns" for c in columns
    )


def build_asof_features_batch(
    fixtures: pl.DataFrame,
    *,
    requests: Iterable[tuple[int, datetime]],
    event_metrics: pl.DataFrame | None = None,
    archive_records: pl.DataFrame | None = None,
) -> list[dict[str, object]]:
    """输入有序 (fixture_id, decision_at)，按输入顺序返回旧版特征字典。

    同场可在多个决策时点重复请求；输入表和产物均不改写。旧 Polars
    Join 在特殊 schema、重复键或同队同 kickoff 时的 tie 语义留给旧版。
    """
    targets = []
    for fixture_id, when in requests:
        if isinstance(fixture_id, bool) or not isinstance(fixture_id, Integral) or not 0 < fixture_id < 2**63:
            raise ValueError("target_fixture_id must fit positive Int64")
        targets.append((int(fixture_id), utc_time(when, "decision_at")))
    if not targets:
        return []

    def legacy(fixture_id: int, cutoff: datetime) -> dict[str, object]:
        return build_asof_features(fixtures, target_fixture_id=fixture_id, decision_at=cutoff,
                                   event_metrics=event_metrics, archive_records=archive_records)

    if not {"fixture_id", "kickoff_utc", "status"} <= set(fixtures.columns):
        return [legacy(*request) for request in targets]
    # Polars 的纳秒边界不可用 to_python datetime 的微秒精度替代。
    if _ns(fixtures, ("kickoff_utc", "actual_end_at")) or _ns(archive_records, ("recorded_at",)):
        return [legacy(*request) for request in targets]
    source = _utc_column(fixtures.with_columns(pl.col("fixture_id").cast(pl.Int64, strict=True)), "kickoff_utc")
    ready = pl.col("kickoff_utc") + pl.duration(minutes=150)
    has_end = "actual_end_at" in source.columns
    if has_end:
        source = _utc_column(source, "actual_end_at")
        ready = pl.max_horizontal(ready, "actual_end_at")
    source = source.with_columns(ready.alias("history_ready_at"))
    label_source = (LabelReadySource.EXPLICIT_END_TS if has_end else LabelReadySource.FLOOR_150MIN_PROXY).value
    has_teams = {"home_team", "away_team"} <= set(source.columns)
    working = source.select("fixture_id", "kickoff_utc", "history_ready_at",
                            (pl.col("status") == "finished").alias("_finished"),
                            *(("home_team", "away_team") if has_teams else ()))
    rows = working.rows(named=True)
    positions: dict[int | None, list[int]] = defaultdict(list)
    matured = []
    schedules: dict[str, list[tuple[datetime, int]]] = defaultdict(list)
    for i, row in enumerate(rows):
        positions[row["fixture_id"]].append(i)
        if not row["_finished"] or row["history_ready_at"] is None:
            continue
        matured.append((row["history_ready_at"], i))
        if has_teams and row["kickoff_utc"] is not None:
            for team in {row["home_team"], row["away_team"]}:
                if team:
                    schedules[team].append((row["kickoff_utc"], i))
    matured.sort()
    teams = {team: _Team(schedule) for team, schedule in schedules.items()}
    if any(len(positions.get(fixture_id, ())) != 1 for fixture_id, _ in targets):
        raise ValueError("target fixture must appear exactly once")

    metric_map = {}
    if event_metrics is not None and not event_metrics.is_empty():
        if not {"fixture_id"} <= set(event_metrics.columns):
            return [legacy(*request) for request in targets]
        metrics = event_metrics.with_columns(pl.col("fixture_id").cast(pl.Int64, strict=True))
        if {"home_team", "away_team"} <= set(metrics.columns):
            active_fields = [(h, a, k) for h, a, k in _METRICS if h in metrics.columns and a in metrics.columns]
            if (not has_teams or {"home_team_fixture", "away_team_fixture", "fixture_kickoff_utc"} & set(metrics.columns)
                    or any(len(indices) != 1 for fid, indices in positions.items() if fid is not None)
                    or metrics["fixture_id"].n_unique() != metrics.height
                    or any(not metrics.schema[c].is_numeric() and metrics.schema[c] not in (pl.Null, pl.Boolean)
                           and not (c in ("h_g90", "a_g90") and metrics.schema[c] == pl.String)
                           for h, a, _ in active_fields for c in (h, a))):
                return [legacy(*request) for request in targets]
            values = sorted({c for h, a, _ in active_fields for c in (h, a)})
            metric_map = {row.pop("fixture_id"): row for row in metrics.select("fixture_id", *values).with_columns(
                pl.col(c).cast(pl.Float64, strict=False) for c in values
            ).iter_rows(named=True)}

    archives = None
    archive_keys: list[datetime] = []
    if archive_records is not None and not archive_records.is_empty():
        archives = _utc_column(archive_records, "recorded_at").drop_nulls("recorded_at").sort("recorded_at")
        archive_keys = archives["recorded_at"].to_list()

    # 查前驱后把启用行插入原表顺序链：逐请求物化只走可见节点，不再扫全历史。
    order = _Counts(len(rows))
    links = [-1] * (len(rows) + 1)  # -1 同时作为头部哨兵下标
    stats = defaultdict(_Stat)
    last_five: dict[str, list[tuple[datetime, float]]] = defaultdict(list)
    tied_teams = set()
    last_goals: set[tuple[str, datetime]] = set()
    cursor = 0
    old_count = -1
    history_ids: list[int | None] = []
    output: dict[int, dict[str, object]] = {}
    for request_order in sorted(range(len(targets)), key=lambda i: targets[i][1]):
        fixture_id, cutoff = targets[request_order]
        while cursor < len(matured) and matured[cursor][0] <= cutoff:
            _, i = matured[cursor]
            row = rows[i]
            prior = order.before(i)
            predecessor = order.kth(prior) if prior else -1
            links[i], links[predecessor] = links[predecessor], i
            order.add(i)
            cursor += 1
            if not has_teams:
                continue
            kickoff = row["kickoff_utc"]
            for team in {row["home_team"], row["away_team"]}:
                if team is None:
                    continue
                if team and kickoff is not None:
                    teams[team].counts.add(teams[team].positions[i])
                event = metric_map.get(row["fixture_id"])
                if event is None or row["fixture_id"] is None:
                    continue
                for h, a, key in _METRICS:
                    value = event.get(h if row["home_team"] == team else a)
                    if value is None:
                        continue
                    stats[team, key].add(value)
                    if key == "ev11_rate_edge":
                        if kickoff is None or (team, kickoff) in last_goals:
                            tied_teams.add(team)
                        else:
                            last_goals.add((team, kickoff))
                            insort(last_five[team], (kickoff, value))
                            if len(last_five[team]) > 5:
                                last_five[team].pop(0)

        row = rows[positions[fixture_id][0]]
        kickoff = row["kickoff_utc"]
        home, away = row.get("home_team"), row.get("away_team")
        if (kickoff is None or home in tied_teams or away in tied_teams
                or any(not stats[team, key].can_reorder for team in (home, away) for _, _, key in _METRICS)):
            output[request_order] = legacy(fixture_id, cutoff)
            continue
        values: dict[str, object] = dict.fromkeys((*_SCHEDULE, *_EV11), 0.0)
        for name, h_value, a_value in zip(
            _SCHEDULE,
            teams[home].schedule(kickoff) if home in teams else (7.0, 0.0, 0.0),
            teams[away].schedule(kickoff) if away in teams else (7.0, 0.0, 0.0),
        ):
            values[name] = h_value - a_value
        for _, _, key in _METRICS:
            h, a = stats[home, key], stats[away, key]
            if h.count and a.count:
                values[key] = h.mean() - a.mean()
                if key == "ev11_rate_edge":
                    hg, ag = last_five[home], last_five[away]
                    values["ev11_r5_edge"] = sum(x for _, x in hg) / len(hg) - sum(x for _, x in ag) / len(ag)
                    values["has_ev11_mask"] = 1.0
        values["label_ready_source"] = label_source
        values.update(dict.fromkeys(_ARCHIVE, 0.0), archive_provenance="KNOWN_ARCHIVE_PROXY")
        if archives is not None:
            j = bisect_right(archive_keys, cutoff - timedelta(days=1)) - 1
            if j >= 1 and archive_keys[j - 1] == archive_keys[j]:
                values.update(_archive_values(archive_records, cutoff))
            elif j >= 0:
                for name in _ARCHIVE:
                    if name in archives.columns:
                        values[name] = float(archives[name][j] or 0.0)
        if cursor != old_count:
            history_ids = []
            i = links[-1]
            while i != -1:
                history_ids.append(rows[i]["fixture_id"])
                i = links[i]
            old_count = cursor
        values.update(history_fixture_ids=history_ids.copy(), decision_at=cutoff)
        output[request_order] = values
    return [output[i] for i in range(len(targets))]
