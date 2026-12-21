"""M3 下游历史窗口跑表（对应看板 M3.05 历史权重周期）：按本批路径交付，不改执行手册 M3.04/M3.05 编号。

仅接收冻结的单产品候选行，规划取样、权重和共同分母；不搜参、不拟合、
不读取训练资产。指纹绑定这里可见的取样契约，不替代特征、目标或模型字节证明。
"""
from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from numbers import Integral, Real

import numpy as np

from v4.data.clock import history_ready_at, utc_time
from v4.infrastructure.contracts import digest_json
from v4.legacy.m3_protocol import DEV_SEASONS, PRODUCTS, STRESS_SEASON
from v4.legacy.m3_schedule_utils import effective_sample_size, exponential_weights, retrain_schedule
from v4.legacy.m3_wave_spec import AdmittedKey, WaveRow, admit_wave_rows, load_wave_groups

HISTORY_SEASONS = ("2019-20", "2020-21", "2021-22", *DEV_SEASONS)
HISTORY_START = datetime(2019, 1, 1, tzinfo=timezone.utc)
WINDOW_MONTHS = (12, 24, 36, None)
HALF_LIFE_DAYS = (90, 180, 365, 730, None)
FIT_CADENCES = (1, 3)
STRESS_ONLY = "STRESS_ONLY"


@dataclass(frozen=True)
class WindowConfig:
    """一个事先指定的代表臂；None 的历史长度为 19/20 起合法全量。"""

    history_months: int | None
    half_life_days: int | None
    cadence_months: int

    def __post_init__(self) -> None:
        for name, options in (("history_months", WINDOW_MONTHS), ("half_life_days", HALF_LIFE_DAYS),
                              ("cadence_months", FIT_CADENCES)):
            value = getattr(self, name)
            # 半衰期是数值量，90.0 与 90 绑定相同代表臂；日历长度只接受整数。
            kind = Real if name == "half_life_days" else Integral
            if ((value is not None and (isinstance(value, bool) or not isinstance(value, kind)))
                    or value not in options):
                raise ValueError(f"{name} is not a registered representative")
            if value is not None:
                object.__setattr__(self, name, int(value))


@dataclass(frozen=True)
class FitPlan:
    train_start: datetime
    train_cutoff: datetime  # label_ready_at < train_cutoff 严格成立。
    keys: tuple[AdmittedKey, ...]
    weights: tuple[float, ...]
    ess: float
    sha256: str

    @property
    def status(self) -> str:
        return "PLANNED" if self.ess > 0 else "HOLD"


@dataclass(frozen=True)
class MonthPlan:
    start: datetime
    end: datetime
    fit_sha256: str
    roster: tuple[AdmittedKey, ...]  # 独立于臂结果的原始合法、已结算机会。


@dataclass(frozen=True)
class WindowPlan:
    product: str
    config: WindowConfig
    fit_jobs: tuple[FitPlan, ...]  # 计划次数，不是实际 fit 收据。
    months: tuple[MonthPlan, ...]
    sha256: str
    stress: tuple[AdmittedKey, ...]
    train_masks: tuple[tuple[np.int64, str, str], ...]
    validation_masks: tuple[tuple[np.int64, str, str], ...]
    stress_masks: tuple[tuple[np.int64, str, str], ...]
    stress_status: str = STRESS_ONLY


def _key_identity(key: AdmittedKey) -> tuple:
    return (int(key.fixture_id), key.candidate_id, key.league, key.market, key.season, key.quote_id,
            key.decision_at.isoformat(), key.quote_available_at.isoformat(), key.quote_route)


def _maturity(row: WaveRow) -> WaveRow:
    """夹紧共享 D92 下界；缺显式成熟证明仍为空，不在这里编一个代理。"""
    if row.label_ready_at is None:
        return row
    reported = utc_time(row.label_ready_at)
    if reported < utc_time(row.kickoff_at):
        raise ValueError("reported label maturity precedes kickoff")
    return replace(row, label_ready_at=history_ready_at(row.kickoff_at, reported))


def plan_windows(rows: Sequence[WaveRow], *, config: WindowConfig, product: str,
                 eval_start: datetime, eval_end: datetime, label_cutoff: datetime) -> WindowPlan:
    """按 UTC 月切 Dev 报告，季训的三个月复用同一个期初拟合计划。

    赛季须由上游按联赛日历标好；不会用明确不到的报价、特征或标签凑覆盖。
    19/20 起成熟历史可入后续 fit，21/22 仅暖机/训练，26/27 单独登记压测。
    """
    if product not in PRODUCTS:
        raise ValueError("unknown product")
    left, right, label_cutoff = (utc_time(x) for x in (eval_start, eval_end, label_cutoff))
    if label_cutoff < right:
        raise ValueError("report label cutoff must cover the requested validation interval")
    cadence = retrain_schedule(left, right, history_start=HISTORY_START,
                               cadence_months=config.cadence_months, history_months=config.history_months)
    months = retrain_schedule(left, right, history_start=HISTORY_START, cadence_months=1)
    group = load_wave_groups()["m305_history"]  # 权威历史窗模板，仅复用其准入合同。
    if any(row.season not in (*HISTORY_SEASONS, STRESS_SEASON) for row in rows):
        raise ValueError("unregistered season in frozen rows")
    history, open_season, facts, fixture_seasons = [], [], {}, {}
    for row in rows:
        row = _maturity(row)
        if fixture_seasons.setdefault(row.fixture_id, row.season) != row.season:
            raise ValueError("one frozen fixture cannot belong to different seasons")
        (open_season if row.season == STRESS_SEASON else history).append(row)
        # 只作索引；重复或非法的完整候选键继续由共享准入门禁拒收。
        facts[(row.season, row.fixture_id, row.candidate_id)] = row

    def order(row: WaveRow):
        return utc_time(row.decision_at), row.fixture_id, row.candidate_id

    history.sort(key=order)
    open_season.sort(key=order)
    dev = [row for row in history if row.season in DEV_SEASONS and left <= utc_time(row.decision_at) < right]
    train = admit_wave_rows(history, group=group, product=product, purpose="train",
                            declared_seasons=HISTORY_SEASONS, label_cutoff=label_cutoff)
    val = admit_wave_rows(dev, group=group, product=product, purpose="selection",
                          declared_seasons=DEV_SEASONS, label_cutoff=label_cutoff)
    stress = admit_wave_rows(open_season, group=group, product=product, purpose="stress",
                             declared_seasons=(STRESS_SEASON,), label_cutoff=label_cutoff)

    def provenance_for(key: AdmittedKey) -> tuple:
        row = facts[(key.season, key.fixture_id, key.candidate_id)]
        return (_key_identity(key), utc_time(row.feature_available_at).isoformat(),
                row.label_ready_at.isoformat())

    training_times = [key.decision_at for key in train.eligible]
    evaluation_times = [key.decision_at for key in val.eligible]
    fit_jobs = []
    for window in cadence:
        cutoff = window.eval_start
        start, end = (bisect_left(training_times, t) for t in (window.train_start, cutoff))
        keys = []
        for key in train.eligible[start:end]:
            row = facts[(key.season, key.fixture_id, key.candidate_id)]
            if row.label_ready_at < cutoff:
                keys.append(key)
        # 一个季度共享一次拟合；整个复用区间不得与该次拟合共享任何比赛。
        val_start, val_end = (bisect_left(evaluation_times, t) for t in (cutoff, window.eval_end))
        forward_ids = {key.fixture_id for key in val.eligible[val_start:val_end]}
        if any(key.fixture_id in forward_ids for key in keys):
            raise ValueError("fit and validation cannot share a fixture in the cadence block")
        ages = [(cutoff - key.decision_at).total_seconds() / 86400 for key in keys]
        weights = exponential_weights(ages, config.half_life_days)
        identity = digest_json((product, window.train_start.isoformat(), cutoff.isoformat(),
                                config.half_life_days, [provenance_for(k) for k in keys], weights.tolist()))
        fit_jobs.append(FitPlan(window.train_start, cutoff, tuple(keys), tuple(weights.tolist()),
                                effective_sample_size(weights), identity))

    month_plans = []
    fit_index = 0
    for month in months:
        while month.eval_start >= cadence[fit_index].eval_end:
            fit_index += 1
        start, end = (bisect_left(evaluation_times, t) for t in (month.eval_start, month.eval_end))
        month_plans.append(MonthPlan(month.eval_start, month.eval_end, fit_jobs[fit_index].sha256,
                                     val.eligible[start:end]))
    identity = digest_json((product, config.history_months, config.half_life_days, config.cadence_months,
                            label_cutoff.isoformat(),
                            [(m.start.isoformat(), m.end.isoformat(), m.fit_sha256,
                              [provenance_for(k) for k in m.roster]) for m in month_plans],
                            [(int(f), k, reason) for f, k, reason in (*train.masked, *val.masked)]))
    return WindowPlan(product, config, tuple(fit_jobs), tuple(month_plans), identity,
                      stress.eligible, train.masked, val.masked, stress.masked)


@dataclass(frozen=True)
class ValidationDecision:
    key: AdmittedKey
    selected: bool  # 明确 False 是已评估未选，不是未交预测。


@dataclass(frozen=True)
class ArmCoverage:
    arm_id: str
    evaluated: tuple[AdmittedKey, ...]
    selected: tuple[AdmittedKey, ...]
    no_action: tuple[AdmittedKey, ...]
    missing: tuple[AdmittedKey, ...]
    unexpected: tuple[AdmittedKey, ...]


@dataclass(frozen=True)
class CommonValidation:
    roster_count: int
    common: tuple[AdmittedKey, ...]
    arms: tuple[ArmCoverage, ...]
    status: str


def common_validation(month: MonthPlan,
                      arms: Mapping[str, Sequence[ValidationDecision]]) -> CommonValidation:
    """仅在共同已评估键上作质量对比；缺交不偷偷缩小原分母。"""
    if "B1" not in arms or len(arms) < 2:
        raise ValueError("B1 and at least one challenger are required")
    roster = set(month.roster)
    if (len(roster) != len(month.roster)
            or any(key.season not in DEV_SEASONS for key in roster)):
        raise ValueError("frozen validation roster must contain unique Dev keys")
    reports = []
    common = roster.copy()
    for arm_id, records in arms.items():
        received = {}
        for record in records:
            if type(record.selected) is not bool or record.key in received or record.key.season not in DEV_SEASONS:
                raise ValueError("arm must submit unique Dev decisions with explicit selection")
            received[record.key] = record.selected
        common.intersection_update(received)
        evaluated = tuple(key for key in month.roster if key in received)
        reports.append(ArmCoverage(arm_id, evaluated, tuple(k for k in evaluated if received[k]),
                                   tuple(k for k in evaluated if not received[k]),
                                   tuple(k for k in month.roster if k not in received),
                                   tuple(sorted(received.keys() - roster, key=_key_identity))))
    return CommonValidation(len(roster), tuple(k for k in month.roster if k in common), tuple(reports),
                            "OK" if common and not any(r.missing or r.unexpected for r in reports) else "HOLD")
