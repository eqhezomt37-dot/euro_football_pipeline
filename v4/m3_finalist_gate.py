"""M3.11 B2 候选离线门禁；PASS 只表示通过本卡，不是实证验收或发布。"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Literal, Mapping

from .m3_protocol import DEV_SEASONS, DIMS, FINALIST_MAX, validate_screen_arms


Verdict = Literal["PASS", "HOLD", "REJECT"]
PRODUCTS = frozenset(("big5_early", "big5_live", "ww_win_dd", "jc_big5_2x1", "zc_leadgen"))
CHECKS = (
    "01 初筛与决赛预算",
    "02 完整双 seed",
    "03 稳定邻域",
    "04 准度 → 稳定 → 收益 / 覆盖",
    "05 Dev 与压测隔离",
    "06 分层回执",
)


@dataclass(frozen=True)
class ThresholdLock:
    """M3.01 B1 重建后一次锁定；没有默认正式阈值。

    accuracy_ci_loss 是配对准度差置信下界允许的损失，不是观察值可掉准度；
    return_floor 是本产品、本结算单位的候选减 B1 下限，收益不替代前置条件。
    """

    accuracy_ci_loss: float
    neighbor_accuracy_gap: float
    return_floor: float
    total_coverage: float
    season_coverage: float


@dataclass(frozen=True)
class SeasonUse:
    """如实登记实际消耗季；预配候选无调参时显式给 tuning=()。"""

    tuning: tuple[str, ...]
    selection: tuple[str, ...]
    advancement: tuple[str, ...]


@dataclass(frozen=True)
class GatePlan:
    product: str
    arm_ids: tuple[str, ...]
    finalist_ids: tuple[str, ...]
    seeds: tuple[int, ...]
    window_ids: tuple[str, ...]
    quarters: tuple[str, ...]
    neighbors: Mapping[str, tuple[str, ...]]
    seasons: SeasonUse
    lock: ThresholdLock | None


@dataclass(frozen=True)
class Metrics:
    """同产品主尺：准度为比例，回撤为非负损失，收益越高越好；不做总分。"""

    accuracy: float
    drawdown: float
    net_return: float


@dataclass(frozen=True)
class ScreenReceipt:
    arm_id: str
    seed: int
    paired_scope: str
    seasons: tuple[str, ...]
    metrics: Metrics


@dataclass(frozen=True)
class SliceReceipt:
    dimension: str
    value: str
    paired_count: int
    baseline: Metrics | None
    candidate: Metrics | None


@dataclass(frozen=True)
class SeedReceipt:
    arm_id: str
    seed: int
    window_ids: tuple[str, ...]
    seasons: tuple[str, ...]
    paired_scope: str
    baseline: Metrics
    candidate: Metrics
    accuracy_ci: tuple[float, float] | None
    # (B1, 候选) 自然覆盖数，独立于同机会配对的分层样本数。
    season_coverage: Mapping[str, tuple[int, int]]
    slices: tuple[SliceReceipt, ...]


@dataclass(frozen=True)
class Finding:
    check: str
    verdict: Verdict
    detail: str


@dataclass(frozen=True)
class Decision:
    product: str
    candidate: str
    verdict: Verdict
    findings: tuple[Finding, ...]


def _finite(value: float) -> bool:
    return type(value) in (int, float) and -math.inf < value < math.inf


def _count(value: int) -> bool:
    return type(value) is int and 0 <= value < 2**63


def _metrics_ok(metrics: Metrics) -> bool:
    return (all(_finite(value) for value in (metrics.accuracy, metrics.drawdown, metrics.net_return))
            and 0 <= metrics.accuracy <= 1 and metrics.drawdown >= 0)


def _lock_ok(lock: ThresholdLock) -> bool:
    rates = (lock.accuracy_ci_loss, lock.neighbor_accuracy_gap,
             lock.total_coverage, lock.season_coverage)
    return (all(_finite(rate) and 0 <= rate <= 1 for rate in rates)
            and lock.total_coverage > 0 and lock.season_coverage > 0
            and _finite(lock.return_floor))


def _names_ok(names: tuple[str, ...]) -> bool:
    return all(isinstance(name, str) and bool(name.strip()) for name in names) and len(set(names)) == len(names)


def _quarter_season(quarter: str) -> str | None:
    match = re.fullmatch(r"(20\d{2})-Q([1-4])", quarter)
    if not match:
        return None
    year = int(match[1]) - (int(match[2]) <= 2)
    return f"{year}-{(year + 1) % 100:02}"


def assess_finalist(plan: GatePlan, candidate: str, screen: tuple[ScreenReceipt, ...],
                    finals: tuple[SeedReceipt, ...]) -> Decision:
    """审计一个候选，不负责选 seed、重训、推送或解锁冻结门槛。

    产品/seed/时期/机会身份由上游冻结清单及逐键回执提供；本函数检查
    声明的匹配关系，不以字符串当作实际资产或日期的证明。
    """
    findings: list[Finding] = []

    def record(check: int, verdict: Verdict, detail: str) -> None:
        findings.append(Finding(CHECKS[check], verdict, detail))

    # 不只数汇报行；注册、筛选和决赛实际 arm 均必须对应，拒悄悄加入/省略试臂。
    arms = tuple(row.arm_id for row in screen)
    try:
        validate_screen_arms(plan.arm_ids)
        registered = True
    except ValueError:
        registered = False
    if (plan.product not in PRODUCTS or not registered
            or not 1 <= len(plan.finalist_ids) <= FINALIST_MAX or not _names_ok(plan.finalist_ids)
            or not set(plan.finalist_ids) <= set(plan.arm_ids[1:])
            or candidate not in plan.finalist_ids or not _names_ok(arms)
            or not set(arms) <= set(plan.arm_ids)
            or any(row.arm_id not in plan.finalist_ids for row in finals)):
        record(0, "REJECT", "要求独立产品、首臂 B1、4–6 个唯一初筛臂、1–2 个注册决赛臂；禁止额外运行")
    elif set(arms) != set(plan.arm_ids):
        record(0, "HOLD", "缺少注册初筛臂回执")

    seed_rows = tuple(row for row in finals if row.arm_id == candidate)
    plan_seeds_ok = len(plan.seeds) == 2 and all(map(_count, plan.seeds)) and len(set(plan.seeds)) == 2
    run_ids = tuple((row.arm_id, row.seed) for row in finals)
    scopes = {row.paired_scope for row in finals}
    expected_runs = {(arm, seed) for arm in plan.finalist_ids for seed in plan.seeds}
    if (not plan_seeds_ok or not plan.window_ids or not _names_ok(plan.window_ids)
            or any(not _count(row.seed) or row.seed not in plan.seeds for row in finals)
            or len(set(run_ids)) != len(run_ids)
            or any(row.window_ids != plan.window_ids for row in finals)
            or any(not scope.strip() for scope in scopes) or len(scopes) > 1):
        record(1, "REJECT", "seed、逐窗或同机会范围不符；禁止替换、重复或者只选较好的 seed")
    elif set(run_ids) != expected_runs:
        record(1, "HOLD", "每个注册决赛臂都须提交两个预注册 seed，不能只报较好 seed")

    lock = plan.lock
    if lock is None:
        record(3, "HOLD", "M3.01 后才锁定非劣效与覆盖门槛；90% / 80% 仅观察线")
    elif not _lock_ok(lock):
        record(3, "REJECT", "锁定阈值无效")
        lock = None

    # 只用同一初筛机会范围的已注册邻居，不额外开臂或用决赛 seed 补挑。
    neighbors = plan.neighbors.get(candidate, ())
    screen_by_arm = {row.arm_id: row for row in screen}
    if (neighbors and (not _names_ok(neighbors) or candidate in neighbors or "B1" in neighbors
                       or not set(neighbors) <= set(plan.arm_ids))):
        record(2, "REJECT", "邻域有重复、候选自身、B1 对照或预算外的臂；必须有独立相邻变体")
    elif (not neighbors or not ({"B1", candidate, *neighbors} <= screen_by_arm.keys())):
        record(2, "HOLD", "缺少预注册邻域或其初筛证据")
    if screen:
        scopes = {row.paired_scope for row in screen}
        screen_ok = (len(scopes) == 1 and all(scope.strip() for scope in scopes)
                     and plan_seeds_ok and all(_count(row.seed) and row.seed == plan.seeds[0]
                                               and _metrics_ok(row.metrics) for row in screen))
        if not screen_ok:
            record(2, "REJECT", "邻域须使用同一合法配对范围、首个预注册 seed 与有效主尺")
        elif lock and neighbors and {"B1", candidate, *neighbors} <= screen_by_arm.keys():
            base = screen_by_arm["B1"].metrics
            selected = screen_by_arm[candidate].metrics
            # 邻居不只接近候选，也必须守住 B1 的准度与回撤。
            for arm in neighbors:
                peer = screen_by_arm[arm].metrics
                if (peer.accuracy < base.accuracy or peer.drawdown > base.drawdown
                        or selected.accuracy - peer.accuracy > lock.neighbor_accuracy_gap):
                    record(2, "REJECT", f"{arm} 不满足邻域非劣效；不选孤立尖峰")

    for row in seed_rows:
        prefix = f"seed {row.seed}："
        if not _metrics_ok(row.baseline) or not _metrics_ok(row.candidate):
            record(3, "REJECT", prefix + "主尺缺失或非法")
        else:
            base, challenger = row.baseline, row.candidate
            if challenger.accuracy < base.accuracy:
                record(3, "REJECT", prefix + "准度低于 B1；更高收益也不补偿")
            if challenger.drawdown > base.drawdown:
                record(3, "REJECT", prefix + "回撤高于 B1；更高收益也不补偿")
            if lock and challenger.net_return - base.net_return < lock.return_floor:
                record(3, "REJECT", prefix + "收益未达到本产品预注册底线")
        if row.accuracy_ci is None:
            record(3, "HOLD", prefix + "缺配对准度差置信区间")
        else:
            low, high = row.accuracy_ci
            if not _finite(low) or not _finite(high) or not -1 <= low <= high <= 1:
                record(3, "REJECT", prefix + "配对准度差置信区间非法")
            elif lock and low < -lock.accuracy_ci_loss:
                record(3, "HOLD", prefix + "无法从配对下界确认非劣效")
        coverage = row.season_coverage
        if (set(coverage) - set(DEV_SEASONS)
                or any(not _count(base) or not _count(challenger) for base, challenger in coverage.values())):
            record(3, "REJECT", prefix + "覆盖违反 Dev 或非负 int64 计数契约")
        elif set(coverage) != set(DEV_SEASONS) or any(base == 0 for base, _ in coverage.values()):
            record(3, "HOLD", prefix + "缺完整四季有效 B1 覆盖分母")
        else:
            total = sum(c for _, c in coverage.values()) / sum(b for b, _ in coverage.values())
            by_season = {season: c / b for season, (b, c) in coverage.items()}
            if total < 0.90 or min(by_season.values()) < 0.80:
                record(3, "PASS", prefix + "WARN：总覆盖低于 90% 或单季低于 80% 观察线")
            if lock and (total < lock.total_coverage or min(by_season.values()) < lock.season_coverage):
                record(3, "REJECT", prefix + "覆盖低于锁定下限")

    usage = plan.seasons
    replay_seasons = (usage.advancement, *(row.seasons for row in finals))
    phase_seasons = (usage.tuning, usage.selection, *(row.seasons for row in screen), *replay_seasons)
    if any(not _names_ok(seasons) or not set(seasons) <= set(DEV_SEASONS) for seasons in phase_seasons):
        record(4, "REJECT", "26/27 压测及其他非 Dev 季不得调参、选参或决定晋级")
    elif any(row.seasons != usage.selection for row in screen):
        record(4, "REJECT", "初筛各臂实际选参范围与登记不符")
    elif (not usage.selection or any(seasons != DEV_SEASONS for seasons in replay_seasons)):
        record(4, "HOLD", "需声明选参 Dev 口径；决赛回放与晋级须覆盖完整有序四季 Dev")

    quarter_seasons = {_quarter_season(q) for q in plan.quarters}
    if not _names_ok(plan.quarters) or not quarter_seasons <= set(DEV_SEASONS):
        record(5, "REJECT", "季度必须唯一且属于 Dev")
    elif quarter_seasons != set(DEV_SEASONS):
        record(5, "HOLD", "季度预注册必须覆盖全部 Dev 季")
    required = ({("domain", value) for value in DIMS if value in ("big5", "non_big5")}
                | {("competition", value) for value in DIMS if value in ("cup", "league")}
                | {("quarter", value) for value in plan.quarters}
                | {("season", value) for value in DEV_SEASONS})
    for row in seed_rows:
        keys = [(item.dimension, item.value) for item in row.slices]
        if (not set(keys) <= required or len(set(keys)) != len(keys)
                or any(not _count(item.paired_count) or
                       any(metric is not None and not _metrics_ok(metric)
                           for metric in (item.baseline, item.candidate)) for item in row.slices)):
            record(5, "REJECT", f"seed {row.seed} 分层回执含未知、重复或非法键/分母/主尺")
        elif set(keys) != required or any(item.paired_count == 0 or item.baseline is None
                                          or item.candidate is None for item in row.slices):
            record(5, "HOLD", f"seed {row.seed} 缺非空 big5 / non_big5 / cup / league / 季 / 季度主尺回执")
        else:
            # 四种切面分别分割同一配对机会池；不能把同一比赛跨切面加总。
            totals = {dim: sum(item.paired_count for item in row.slices if item.dimension == dim)
                      for dim in ("domain", "competition", "quarter", "season")}
            by_key = {(item.dimension, item.value): item.paired_count for item in row.slices}
            if (len(set(totals.values())) != 1 or
                    any(by_key["season", season] != sum(by_key["quarter", quarter]
                                                        for quarter in plan.quarters
                                                        if _quarter_season(quarter) == season)
                        for season in DEV_SEASONS)):
                record(5, "REJECT", f"seed {row.seed} 各切面或季内季度的配对分母不一致")

    for check in CHECKS:
        if not any(item.check == check for item in findings):
            findings.append(Finding(check, "PASS", "满足本门禁"))
    verdict: Verdict = ("REJECT" if any(item.verdict == "REJECT" for item in findings) else
                        "HOLD" if any(item.verdict == "HOLD" for item in findings) else "PASS")
    ordered = tuple(sorted(findings, key=lambda item: item.check))
    return Decision(plan.product, candidate, verdict, ordered)


def render_decision(decision: Decision) -> str:
    """渲染逐条拦截原因，不把本卡结论称为 B2 真实验收。"""
    rows = [
        "# M3.11 B2 候选离线决策卡",
        "",
        f"- 产品：{decision.product}；候选：{decision.candidate}；门禁：**{decision.verdict}**",
        "- 范围：仅本卡结构与离线门禁；非真实资产、LOO 或发布证明。",
        "",
    ]
    rows.extend(f"- {item.check} **{item.verdict}**：{item.detail}" for item in decision.findings)
    return "\n".join(rows) + "\n"
