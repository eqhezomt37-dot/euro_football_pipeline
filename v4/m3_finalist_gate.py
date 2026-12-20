"""M3.11 B2 候选离线门禁；PASS 只表示通过本卡，不是实证验收或发布。"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Literal, Mapping

from .m3_protocol import DEV_SEASONS, DIMS, FINALIST_MAX, PRODUCTS, validate_screen_arms


Verdict = Literal["PASS", "HOLD", "REJECT"]
JC = "jc_big5_2x1"
WW = "ww_win_dd"
ZC = "zc_leadgen"
BIG5_SCOPE = frozenset(("big5_early", "big5_live", JC))
STABILITY_NAMES = {WW: "winning_active_day_rate", ZC: "longest_no_win_issue_streak"}
CHECKS = (
    "01 初筛与决赛预算",
    "02 完整双 seed",
    "03 稳定邻域",
    "04 产品主尺 / 覆盖",
    "05 Dev 与压测隔离",
    "06 分层回执",
)


@dataclass(frozen=True)
class ThresholdLock:
    """M3.01 B1 重建后一次锁定；没有默认正式阈值。

    accuracy_ci_loss 是配对准度差置信下界允许的损失，不是观察值可掉准度；
    return_floor 是本产品、本结算单位的候选减 B1 下限。JC 用实赔净收益
    （含配对区间）和日回撤，不用准度或准度区间；其邻域距离亦以净收益计。
    """

    accuracy_ci_loss: float | None
    neighbor_accuracy_gap: float | None
    return_floor: float
    total_coverage: float
    season_coverage: float
    neighbor_return_gap: float | None = None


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
    """准度为比例、回撤为非负损失；取决于产品，诊断项允许缺失。"""

    accuracy: float | None
    drawdown: float | None
    net_return: float | None
    winning_active_day_rate: float | None = None   # WW：越高越好
    longest_no_win_issue_streak: int | None = None  # ZC：越低越好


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
    # JC 使用同一结算单位的候选减 B1 实赔净收益区间，不硬卡命中率区间。
    return_ci: tuple[float, float] | None = None
    # 来自共同机会池的独立总分母，不从切面反推。
    paired_total: int | None = None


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


def _rate(value: float | None) -> bool:
    return _finite(value) and 0 <= value <= 1


def _metrics_status(product: str, metrics: Metrics) -> Verdict:
    """只验本产品参与裁决的字段；非主尺的诊断项不能阻止晋级。"""
    constraints = [(metrics.net_return, _finite)]
    if product != JC:
        constraints.append((metrics.accuracy, _rate))
    if product == WW:
        constraints.append((metrics.winning_active_day_rate, _rate))
    elif product == ZC:
        constraints.append((metrics.longest_no_win_issue_streak, _count))
    else:
        constraints.append((metrics.drawdown, lambda value: _finite(value) and value >= 0))
    if any(value is not None and not valid(value) for value, valid in constraints):
        return "REJECT"
    if any(value is None for value, _ in constraints):
        return "HOLD"
    return "PASS"


def _stability_loss(product: str, metrics: Metrics) -> float:
    """合法主尺归为越小越稳；只在必填字段通过检查后使用。"""
    if product == WW:
        return -metrics.winning_active_day_rate
    if product == ZC:
        return metrics.longest_no_win_issue_streak
    return metrics.drawdown


def _lock_status(product: str, lock: ThresholdLock | None) -> Verdict:
    if lock is None:
        return "HOLD"
    if (not _rate(lock.total_coverage) or lock.total_coverage == 0
            or not _rate(lock.season_coverage) or lock.season_coverage == 0
            or not _finite(lock.return_floor)):
        return "REJECT"
    if product == JC:
        gap = lock.neighbor_return_gap
        return "HOLD" if gap is None else "PASS" if _finite(gap) and gap >= 0 else "REJECT"
    return "PASS" if _rate(lock.accuracy_ci_loss) and _rate(lock.neighbor_accuracy_gap) else "REJECT"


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

    product = plan.product
    stability_name = STABILITY_NAMES.get(product, "daily_max_drawdown")
    lock_status = _lock_status(product, plan.lock)
    lock = plan.lock if lock_status == "PASS" else None
    if lock_status == "HOLD":
        record(3, "HOLD", "M3.01 后才锁定本产品非劣效、邻域与覆盖门槛；90% / 80% 仅观察线")
    elif lock_status == "REJECT":
        record(3, "REJECT", "锁定阈值无效")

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
                                               for row in screen))
        states = {_metrics_status(product, row.metrics) for row in screen}
        if not screen_ok or "REJECT" in states:
            record(2, "REJECT", f"邻域须使用同一合法配对范围、首个预注册 seed 与有效主尺（{stability_name}）")
        elif "HOLD" in states:
            record(2, "HOLD", f"初筛缺本产品主尺（稳定性：{stability_name}）")
        elif lock and neighbors and {"B1", candidate, *neighbors} <= screen_by_arm.keys():
            base = screen_by_arm["B1"].metrics
            selected = screen_by_arm[candidate].metrics
            # JC 的代表臂和邻居看实赔与日回撤，不套用其他线的命中主尺。
            if product == JC and (selected.net_return - base.net_return < lock.return_floor
                                  or _stability_loss(product, selected) > _stability_loss(product, base)):
                record(2, "REJECT", "JC 初筛实赔净收益或日回撤未达到 B1 锁定门禁")
            for arm in neighbors:
                peer = screen_by_arm[arm].metrics
                if product == JC:
                    primary_worse = (peer.net_return - base.net_return < lock.return_floor or
                                     selected.net_return - peer.net_return > lock.neighbor_return_gap)
                else:
                    primary_worse = (peer.accuracy < base.accuracy or
                                     selected.accuracy - peer.accuracy > lock.neighbor_accuracy_gap)
                if primary_worse or _stability_loss(product, peer) > _stability_loss(product, base):
                    record(2, "REJECT", f"{arm} 不满足本产品邻域非劣效（{stability_name}）；不选孤立尖峰")

    for row in seed_rows:
        prefix = f"seed {row.seed}："
        states = {_metrics_status(product, metrics) for metrics in (row.baseline, row.candidate)}
        if "REJECT" in states:
            record(3, "REJECT", prefix + f"主尺非法（稳定性：{stability_name}）")
        elif "HOLD" in states:
            record(3, "HOLD", prefix + f"主尺缺证（稳定性：{stability_name}）")
        else:
            base, challenger = row.baseline, row.candidate
            if product != JC and challenger.accuracy < base.accuracy:
                record(3, "REJECT", prefix + "准度低于 B1；更高收益也不补偿")
            if _stability_loss(product, challenger) > _stability_loss(product, base):
                record(3, "REJECT", prefix + f"稳定主尺 {stability_name} 劣于 B1；更高收益也不补偿")
            if lock and challenger.net_return - base.net_return < lock.return_floor:
                record(3, "REJECT", prefix + "收益未达到本产品预注册底线")
        interval = row.return_ci if product == JC else row.accuracy_ci
        measure = "实赔净收益差" if product == JC else "准度差"
        if interval is None:
            record(3, "HOLD", prefix + f"缺配对{measure}置信区间")
        else:
            low, high = interval
            if (not _finite(low) or not _finite(high) or low > high
                    or (product != JC and not -1 <= low <= high <= 1)):
                record(3, "REJECT", prefix + f"配对{measure}置信区间非法")
            elif lock and low < (lock.return_floor if product == JC else -lock.accuracy_ci_loss):
                record(3, "HOLD", prefix + f"无法从配对{measure}下界确认非劣效")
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
    allowed = ({("domain", value) for value in DIMS if value in ("big5", "non_big5")}
               | {("competition", value) for value in DIMS if value in ("cup", "league")}
               | {("quarter", value) for value in plan.quarters}
               | {("season", value) for value in DEV_SEASONS})
    optional = {("domain", "non_big5"), ("competition", "cup")} if product in BIG5_SCOPE else set()
    required = allowed - optional
    for row in seed_rows:
        keys = [(item.dimension, item.value) for item in row.slices]
        observed = {key for key, item in zip(keys, row.slices) if _count(item.paired_count) and item.paired_count > 0}
        states = {_metrics_status(product, metric) if metric is not None else "HOLD"
                  for item in row.slices if _count(item.paired_count) and item.paired_count > 0
                  for metric in (item.baseline, item.candidate)}
        if ((row.paired_total is not None and not _count(row.paired_total))
                or (row.paired_total == 0 and observed)
                or not set(keys) <= allowed or len(set(keys)) != len(keys)
                or any(not _count(item.paired_count) for item in row.slices) or "REJECT" in states
                or any(item.paired_count == 0 and (item.baseline is not None or item.candidate is not None)
                       for item in row.slices)):
            record(5, "REJECT", f"seed {row.seed} 分层回执含未知、重复或非法键/分母/主尺")
        elif not row.paired_total or not required <= observed or "HOLD" in states:
            record(5, "HOLD", f"seed {row.seed} 缺共同总分母、本产品必填切面或非空切面的成对主尺回执")
        else:
            # 四种切面分别分割同一配对机会池；不能把同一比赛跨切面加总。
            totals = {dim: sum(item.paired_count for item in row.slices if item.dimension == dim)
                      for dim in ("domain", "competition", "quarter", "season")}
            by_key = {(item.dimension, item.value): item.paired_count for item in row.slices}
            if (any(total != row.paired_total for total in totals.values()) or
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
    order = ("实赔净收益 + 日回撤；命中率只诊断" if decision.product == JC else
             f"准度 → {STABILITY_NAMES.get(decision.product, 'daily_max_drawdown')} → 收益")
    rows = [
        "# M3.11 B2 候选离线决策卡",
        "",
        f"- 产品：{decision.product}；候选：{decision.candidate}；门禁：**{decision.verdict}**",
        f"- 主尺：{order}",
        "- 范围：仅本卡结构与离线门禁；非真实资产、LOO 或发布证明。",
        "",
    ]
    rows.extend(f"- {item.check} **{item.verdict}**：{item.detail}" for item in decision.findings)
    return "\n".join(rows) + "\n"
