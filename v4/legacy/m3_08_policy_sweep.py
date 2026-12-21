"""M3.08：固定预测上的等预算阈值研究，不训练、不校准、不自动发布。

一次只跑一个产品（ZC 任9/任14分别调用）。上游提供独立冻结的完整合法机会池、
同量纲的选前分数、实际成熟回执及产品指标函数。本层只扫分数阈值；同场竞争、
现役资格、水位、组合/票面与真实结算须已按各自产品合同处理。
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from numbers import Integral, Real
from types import MappingProxyType

import numpy as np

from v4.data.clock import utc_time
from v4.infrastructure.contracts import digest_json
from v4.legacy.m3_protocol import DEV_SEASONS, PRODUCTS, STRESS_SEASON, validate_screen_arms

_SEASONS = (*DEV_SEASONS, STRESS_SEASON)
_TOTAL_FLOOR = 0.90
_SEASON_FLOOR = 0.80
Scalar = str | int | float | bool | None


def _name(value: str) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip()


def _number(value: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError("score, threshold and metric values must be finite numbers")
    return float(value)


@dataclass(frozen=True)
class Opportunity:
    """每次调用每个比赛/整票/整期一行；完整键已由上游绑定快照与报价身份。"""

    key: str
    unit_id: np.int64
    season: str
    decision_at: datetime

    def __post_init__(self) -> None:
        if not _name(self.key) or self.season not in _SEASONS:
            raise ValueError("canonical opportunity key and registered season are required")
        if (isinstance(self.unit_id, (bool, np.bool_)) or not isinstance(self.unit_id, Integral)
                or not 0 < int(self.unit_id) < 2**63):
            raise ValueError("unit_id must be a positive signed Int64")
        object.__setattr__(self, "unit_id", np.int64(self.unit_id))
        object.__setattr__(self, "decision_at", utc_time(self.decision_at))


@dataclass(frozen=True)
class Outcome:
    """单独冻结的结算字段；没有成熟证明的记录不填零，也不进入候选评分。"""

    ready_at: datetime
    values: Mapping[str, Scalar]

    def __post_init__(self) -> None:
        fields = dict(self.values)
        if not fields or any(not _name(k) or type(v) not in (str, int, float, bool, type(None))
                             or (type(v) is float and not isfinite(v)) for k, v in fields.items()):
            raise ValueError("outcome fields require immutable finite scalar evidence")
        object.__setattr__(self, "values", MappingProxyType(fields))
        object.__setattr__(self, "ready_at", utc_time(self.ready_at))


@dataclass(frozen=True)
class Threshold:
    policy_id: str
    minimum_score: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "minimum_score", _number(self.minimum_score))


@dataclass(frozen=True)
class Evaluated:
    opportunity: Opportunity
    outcome: Outcome
    selected: bool


@dataclass(frozen=True)
class Metrics:
    """外部产品合同决定量纲与排序；rank 为按优先级比较的有序向量，不是万能总分。"""

    quality: Mapping[str, float | None]
    risk: Mapping[str, float | None]
    rank: tuple[float, ...] | None


def _measure(rows, actions, outcomes, evaluate) -> dict:
    paired = tuple(Evaluated(row, outcomes[row.key], actions[row.key]) for row in rows if row.key in actions)
    metrics = evaluate(paired) if paired else None
    if metrics is not None and not isinstance(metrics, Metrics):
        raise ValueError("evaluator must return preregistered product Metrics")
    quality, risk, rank = ({}, {}, None) if metrics is None else (metrics.quality, metrics.risk, metrics.rank)
    if rank is not None:
        if not isinstance(rank, tuple) or not rank:
            raise ValueError("rank must be a finite nonempty lexicographic tuple, or None")
        rank = tuple(_number(x) for x in rank)
    return {
        "quality": {k: None if v is None else _number(v) for k, v in quality.items()},
        "risk": {k: None if v is None else _number(v) for k, v in risk.items()},
        "rank": rank, "settled_pairs": len(paired),
    }


def _mature_batches(rows, outcomes, cutoff):
    # 同刻有一条结算未成熟时整批暂不用于内层挑阈值，不让只截取半批改变相对成绩。
    pending = {r.decision_at for r in rows if r.key not in outcomes or outcomes[r.key].ready_at >= cutoff}
    return tuple(r for r in rows if r.decision_at not in pending)


def _coverage(roster, ref_actions, actions, *, complete: bool) -> dict:
    base = sum(ref_actions.values())
    selected = sum(actions.values())
    return {"legal_opportunities": len(roster), "reference_selected": base, "selected": selected,
            "received": len(actions), "confirmed_no_action": len(actions) - selected,
            "missing_keys": tuple(r.key for r in roster if r.key not in actions),
            "selected_per_100_legal": (100 * selected / len(roster)) if complete and roster else None,
            "relative_to_b1": selected / base if complete and base else None}


def run_policy_sweep(
    *,
    product: str,
    roster: Sequence[Opportunity],
    scores: Mapping[str, Mapping[str, float]],
    outcomes: Mapping[str, Outcome],
    thresholds: Sequence[Threshold],
    reference_arm: str,
    season_starts: Mapping[str, datetime],
    report_asof: datetime,
    evaluate: Callable[[tuple[Evaluated, ...]], Metrics],
) -> dict:
    """首个 Dev 考卷只放 B1；再逐季用此前成熟 Dev 做内层同网格重放。

    season_starts 由上游按产品日历冻结（含开放季边界），外季从该边界锁定，
    不能以候选臂最早可评分行替代。evaluate 必须是只使用传入行的纯函数；
    两臂在同一完整机会池、同一成熟标签/合法口径上比较，缺证据仅出诊断。
    内层阈值先经独立 B1 分母的覆盖线；外层四季护栏仅决定交接是否降为 B1，
    不用外层结果在阈值网格上重新择优。
    LOO 各去掉一个历史季独立重投，单列且不影响主策略；开放季从不读分数或标签。
    """
    if product not in PRODUCTS or reference_arm not in scores or len(scores) < 2:
        raise ValueError("two or more frozen score arms and an explicit product/reference arm are required")
    if any(not _name(arm) for arm in scores):
        raise ValueError("score arm IDs must be canonical non-empty strings")
    arms = tuple(sorted(scores))
    grid = tuple(thresholds)
    validate_screen_arms(tuple(p.policy_id for p in grid))
    if len({p.minimum_score for p in grid}) != len(grid):
        raise ValueError("duplicate effective threshold in shared budget")
    if set(season_starts) != set(_SEASONS):
        raise ValueError("season_starts needs four Dev boundaries plus the stress boundary")
    starts = tuple(utc_time(season_starts[s]) for s in _SEASONS)
    if any(a >= b for a, b in zip(starts, starts[1:])):
        raise ValueError("frozen season boundaries must be strictly chronological")
    report_at = utc_time(report_asof)

    by_key = {r.key: r for r in roster}
    if len(by_key) != len(roster) or len({r.unit_id for r in roster}) != len(roster):
        raise ValueError("frozen roster requires unique exact keys and settlement-unit IDs")
    dev_parts = [[] for _ in DEV_SEASONS]
    for row in roster:
        i = _SEASONS.index(row.season)
        if row.decision_at < starts[i] or (i < len(DEV_SEASONS) and row.decision_at >= starts[i + 1]):
            raise ValueError("opportunity is outside its frozen season bounds")
        if i < len(DEV_SEASONS):
            if row.decision_at >= report_at:
                raise ValueError("report_asof must follow every Dev decision on the frozen roster")
            dev_parts[i].append(row)
    folds = tuple(tuple(sorted(rows, key=lambda r: (r.decision_at, r.key))) for rows in dev_parts)
    dev = tuple(row for fold in folds for row in fold)
    dev_keys = {r.key for r in dev}
    for entries in (*scores.values(), outcomes):
        if entries.keys() - by_key.keys():
            raise ValueError("receipt contains unknown opportunity keys")
    fixed = {arm: {key: _number(scores[arm][key]) for key in dev_keys & scores[arm].keys()}
             for arm in arms}
    labels = {key: outcomes[key] for key in dev_keys & outcomes.keys()}
    if any(not isinstance(x, Outcome) or x.ready_at <= by_key[k].decision_at for k, x in labels.items()):
        raise ValueError("Dev outcome requires an explicit readiness time after its decision")
    common_keys = set.intersection(*(set(values) for values in fixed.values()))
    arm_hashes = {arm: digest_json(sorted(values.items())) for arm, values in fixed.items()}
    rank_dims = set()

    def replay(arm, point, rows):
        return {r.key: fixed[arm][r.key] >= point.minimum_score for r in rows if r.key in fixed[arm]}

    def curve(arm, rows):
        paired = tuple(r for r in rows if r.key in common_keys)
        complete = bool(rows) and len(rows) == len(paired)
        reference = replay(reference_arm, grid[0], rows)
        by_season = {s: tuple(r.key for r in rows if r.season == s) for s in DEV_SEASONS}
        base_counts = {s: sum(reference.get(k, False) for k in keys)
                       for s, keys in by_season.items() if keys}
        points = []
        best = grid[0]
        best_rank = None
        for point in grid if rows else ():
            actions = replay(arm, point, rows)
            result = _measure(paired, actions, labels, evaluate)
            rank = result["rank"]
            season_ratios = {}
            for season, base in base_counts.items():
                selected = sum(actions.get(key, False) for key in by_season[season])
                season_ratios[season] = selected / base if complete and base else None
            base_total = sum(base_counts.values())
            ratio = sum(actions.values()) / base_total if complete and base_total else None
            coverage_ok = (ratio is not None and ratio >= _TOTAL_FLOOR
                           and all(v is not None and v >= _SEASON_FLOOR for v in season_ratios.values()))
            if rank is not None:
                rank_dims.add(len(rank))
                if coverage_ok and (best_rank is None or rank > best_rank):
                    # 同分取冻结注册顺序，避免臂顺序或开放季变化导致翻转。
                    best, best_rank = point, rank
            points.append({"policy_id": point.policy_id, "threshold": point.minimum_score,
                           "selected": sum(actions.values()), "received": len(actions),
                           "legal_opportunities": len(rows), "relative_to_b1": ratio,
                           "season_relative_to_b1": season_ratios, "coverage_ok": coverage_ok, **result})
        status = "CHOSEN" if best_rank is not None else "INSUFFICIENT_EVIDENCE_FROZEN_B1"
        return best, {"status": status, "trials": points, "common_mature": len(paired),
                      "mature_keys": tuple(r.key for r in rows)}

    def choose(past, cutoff):
        mature = _mature_batches(past, labels, cutoff)
        selected, traces = {}, {}
        for arm in arms:
            selected[arm], traces[arm] = curve(arm, mature)
        return selected, traces, mature

    def leave_one_out(mature):
        # 仅删除本轮内层已经成熟的一季；不用该季结果或未来外季重选主方案。
        result = {}
        for season in DEV_SEASONS:
            if not any(r.season == season for r in mature):
                continue
            excluded = tuple(r for r in mature if r.season != season)
            result[season] = {}
            for arm in arms:
                pick, trace = curve(arm, excluded)
                result[season][arm] = {"policy_id": pick.policy_id, "mature_keys": trace["mature_keys"],
                                       "trials_evaluated": len(trace["trials"]), "status": trace["status"]}
        return result

    report = {"product": product, "reference_arm": reference_arm, "fit_base_calls": 0,
              "shared_budget": len(grid), "registered_thresholds": {p.policy_id: p.minimum_score for p in grid},
              "score_sha_by_arm": arm_hashes, "outer_folds": {}, "coverage": {},
              "dev_roster_sha256": digest_json(
                  [(r.key, int(r.unit_id), r.season, r.decision_at.isoformat()) for r in dev])}
    past, sums, warnings, blockers = (), {arm: Counter() for arm in arms}, {}, {}
    for i, (season, rows) in enumerate(zip(DEV_SEASONS, folds, strict=True)):
        inner_cutoff = min(starts[i], report_at)
        picked, curves, mature = choose(past, inner_cutoff)
        if i == 0:
            for trace in curves.values():
                trace["status"] = "FIRST_DEV_FROZEN_B1"
        past += rows
        reference = replay(reference_arm, grid[0], rows)
        settled = tuple(r for r in rows if r.key in common_keys and r.key in labels
                        and labels[r.key].ready_at < report_at)
        paired_scores = all(r.key in common_keys for r in rows)
        outer = {"cutoff": inner_cutoff.isoformat(), "inner": curves, "loo_diagnostic": leave_one_out(mature),
                 "paired_settled_keys": tuple(r.key for r in settled), "by_arm": {}}
        for arm in arms:
            decisions = replay(arm, picked[arm], rows)
            counts = _coverage(rows, reference, decisions, complete=paired_scores)
            sums[arm].update({k: n for k, n in counts.items() if type(n) is int})
            ratio = counts["relative_to_b1"]
            if not rows or not paired_scores or len(settled) != len(rows) or ratio is None:
                gate = "HOLD"
                blockers.setdefault(arm, []).append(season)
            elif ratio < _SEASON_FLOOR:
                gate = "WARN"
                warnings.setdefault(arm, []).append(season)
            else:
                gate = "OK"
            outer["by_arm"][arm] = {
                "policy_id": picked[arm].policy_id, "coverage": {**counts, "status": gate},
                "selected_keys": tuple(k for k, selected in decisions.items() if selected),
                "fixed_b1": _measure(settled, replay(arm, grid[0], rows), labels, evaluate),
                "adapted": _measure(settled, decisions, labels, evaluate),
            }
        report["outer_folds"][season] = outer

    terminal_cutoff = min(report_at, starts[-1])
    terminal, terminal_curves, terminal_mature = choose(past, terminal_cutoff)
    for arm in arms:
        counts = sums[arm]
        complete = counts["received"] == len(dev) and len(common_keys) == len(dev)
        ratio = counts["selected"] / counts["reference_selected"] if complete and counts["reference_selected"] else None
        if ratio is not None and ratio < _TOTAL_FLOOR:
            warnings.setdefault(arm, []).append("four_dev_total")
        blocked = tuple(blockers.get(arm, ()))
        warned = tuple(warnings.get(arm, ()))
        gate = "HOLD" if blocked or ratio is None else ("WARN" if warned else "OK")
        report["coverage"][arm] = {**dict(counts), "relative_to_b1": ratio, "status": gate,
                                   "warning_slices": warned, "blocked_slices": blocked}
    handoff = {}
    for arm in arms:
        gate = report["coverage"][arm]["status"]
        policy = terminal[arm].policy_id
        # WARN 必须退回独立参考臂的 B1；只拿本臂套 B1 阈值也可能仍然量不足。
        effective_arm, effective_policy = {
            "OK": (arm, policy), "WARN": (reference_arm, grid[0].policy_id), "HOLD": (None, None),
        }[gate]
        handoff[arm] = {"selected_on_mature_dev": policy, "effective_arm": effective_arm,
                        "effective_policy_id": effective_policy}
    report["terminal"] = {"cutoff": terminal_cutoff.isoformat(), "inner": terminal_curves,
                          "loo_diagnostic": leave_one_out(terminal_mature), "by_arm": handoff}
    if len(rank_dims) > 1:
        raise ValueError("preregistered product rank dimensions must not change across trials")
    report["dev_sha256"] = digest_json(report)
    report["stress"] = {"status": "STRESS_ONLY", "opportunities": len(roster) - len(dev),
                        "scored_by_sweep": False, "selection_allowed": False}
    return report
