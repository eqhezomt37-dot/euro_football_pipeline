"""M3.07 冻结 RawOOF 后处理对比。仅单产品二元 Target，不决定发布或晋级。

调用方须提供已验明的 RawOOF、cal-tail、完整机会键、球角牌标签及成熟时间。
Snapshot 不含开球证明；D92 的 max(kickoff + 150min, explicit ready) 必须在上游落实。
CAL0 保留裸分排序；只有已声明为 log-odds 的输出才可作未校准概率基线。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from math import isfinite
from numbers import Real
from types import MappingProxyType

import numpy as np
from scipy.special import expit

from v4.data.clock import utc_time
from v4.infrastructure.contracts import digest_json
from v4.prediction.engine import Component, Label
from v4.infrastructure.eval_protocol import probability_diagnostics
from v4.legacy.m3_postprocess import RawOOF, _weights, fit_postprocess, fuse_scores, predict_postprocess
from v4.legacy.m3_protocol import DEV_SEASONS, MARKETS, SCREEN_ARMS_MAX, SCREEN_ARMS_MIN


@dataclass(frozen=True)
class CalibrationArm:
    arm_id: str
    weights: Mapping[Component, float]
    method: str  # none / platt / temperature / group_platt / shrink_platt
    scale: str = "identity"

    def __post_init__(self) -> None:
        if not isinstance(self.arm_id, str) or not self.arm_id or self.arm_id.strip() != self.arm_id:
            raise ValueError("canonical arm ID required")
        if self.method not in ("none", "platt", "temperature", "group_platt", "shrink_platt"):
            raise ValueError("unknown calibration method")
        object.__setattr__(self, "weights", MappingProxyType(dict(self.weights)))


@dataclass(frozen=True)
class CalibrationFold:
    """外窗预测快照无标签；外部标签与 market 以完整机会 ID 对齐。"""
    tail: RawOOF
    forward: RawOOF
    tail_start: datetime
    cutoff: datetime
    tail_markets: Mapping[str, str]
    forward_markets: Mapping[str, str]
    forward_labels: Mapping[str, Label]

    def __post_init__(self) -> None:
        for key in ("tail_markets", "forward_markets", "forward_labels"):
            object.__setattr__(self, key, MappingProxyType(dict(getattr(self, key))))
        for key in ("tail_start", "cutoff"):
            object.__setattr__(self, key, utc_time(getattr(self, key), key))


def _market_positions(raw: RawOOF, mapping: Mapping[str, str]) -> dict[str, np.ndarray]:
    ids = tuple(row.row_id for row in raw.snapshot.rows)
    if mapping.keys() != set(ids) or any(market not in MARKETS for market in mapping.values()):
        raise ValueError("markets must bind the complete RawOOF keys to goals/corners/cards")
    by_position = np.asarray([mapping[row_id] for row_id in ids])
    return {market: np.flatnonzero(by_position == market) for market in MARKETS}


def _subset(raw: RawOOF, idx: np.ndarray) -> RawOOF:
    tail = raw.snapshot
    return replace(raw, snapshot=replace(tail, rows=tuple(tail.rows[i] for i in idx),
                                         labels=tuple(tail.labels[i] for i in idx)),
                   seasons=tuple(raw.seasons[i] for i in idx),
                   scores={key: tuple(values[i] for i in idx) for key, values in raw.scores.items()})


def _fit_arm(fold: CalibrationFold, arm: CalibrationArm, tail_positions, forward_positions,
             min_group_rows: int, shrinkage: float):
    is_grouped = arm.method in ("group_platt", "shrink_platt")
    fitted = fit_postprocess(fold.tail, arm.weights, tail_start=fold.tail_start, cutoff=fold.cutoff,
                             scale=arm.scale, calibration="platt" if is_grouped else arm.method)
    pred = predict_postprocess(fitted, fold.forward)
    cal = fitted.calibrator
    # 保留 logit 排序而非饱和概率排序；无校准时使用原始冻结标尺。
    ranks = np.asarray(pred.scaled, dtype=np.float64)
    if cal is not None:
        ranks = ranks * cal.slope + cal.intercept
    probability = pred.probability
    groups = {}
    if is_grouped:
        fused_tail = fuse_scores(fold.tail, arm.weights) if arm.scale == "zscore" else None
        for market, idx in tail_positions.items():
            n = idx.size
            receipt = groups[market] = {"tail_n": n, "local_share": 0.0, "fit_sha": None}
            # 不拿前向批的分数或标签补缺。不足样本只回退到已冻结的全局参数。
            if n < min_group_rows:
                receipt["status"] = "GLOBAL_MIN_SAMPLE"
                continue
            if {fold.tail.snapshot.labels[i].value for i in idx} != {0, 1}:
                receipt["status"] = "GLOBAL_SINGLE_CLASS"
                continue
            if fused_tail is not None and len({fused_tail[i] for i in idx}) == 1:
                receipt["status"] = "GLOBAL_ZERO_SPREAD"
                continue
            # 混合在 logit 层做，局部标尺/校准仍只在当前窗口 cal-tail 拟合。
            group = fit_postprocess(_subset(fold.tail, idx), arm.weights, tail_start=fold.tail_start,
                                    cutoff=fold.cutoff, scale=arm.scale, calibration="platt")
            share = n / (n + shrinkage) if arm.method == "shrink_platt" else 1.0
            j = forward_positions[market]
            if j.size:
                local = np.asarray(group.scale.apply(tuple(pred.fused[i] for i in j)), dtype=np.float64)
                ranks[j] = (1 - share) * ranks[j] + share * (local * group.calibrator.slope +
                                                           group.calibrator.intercept)
            receipt.update(status="LOCAL", local_share=share, fit_sha=group.sha256)
        if not np.isfinite(ranks).all():
            raise ValueError("non-finite grouped calibration logit")
        probability = tuple(expit(ranks).tolist())
    return ranks, probability, {
        "postprocess_sha": digest_json((arm.method, fitted.sha256, groups)),
        "global_fit_sha": fitted.sha256,
        "calibration_fit_calls": (int(cal is not None) + sum(g["fit_sha"] is not None for g in groups.values())),
        "groups": groups,
    }


def _checked_labels(fold: CalibrationFold, known_before: datetime | None) -> tuple[int, ...]:
    rows = fold.forward.snapshot.rows
    labels = fold.forward_labels
    if labels.keys() != {row.row_id for row in rows}:
        raise ValueError("forward labels must bind the complete frozen opportunity keys")
    aligned = tuple(labels[row.row_id] for row in rows)
    if any(type(y) is not Label or y.value not in (0, 1) or y.ready_at <= row.decision_at or
           (known_before is not None and y.ready_at >= known_before)
           for row, y in zip(rows, aligned, strict=True)):
        raise ValueError("binary forward labels must mature after decision and strictly before selection cutoff")
    return tuple(int(y.value) for y in aligned)


def _evaluate_fold(fold: CalibrationFold, arms: Sequence[CalibrationArm], top_k: int,
                   min_group_rows: int, shrinkage: float, known_before: datetime | None):
    tail_pos = _market_positions(fold.tail, fold.tail_markets)
    predict_pos = _market_positions(fold.forward, fold.forward_markets)
    rows = fold.forward.snapshot.rows
    # 先生成全部冻结预测，再读取结果。外窗标签无从改变任何拟合参数。
    predictions = {arm.arm_id: _fit_arm(fold, arm, tail_pos, predict_pos, min_group_rows, shrinkage)
                   for arm in arms}
    truth = _checked_labels(fold, known_before)
    reference = None
    report, probabilities = {}, {}
    for arm_id, (ranks, p, fit_receipt) in predictions.items():
        probabilities[arm_id] = p
        diagnostic = None if p is None else probability_diagnostics(p, truth)
        if len(rows) < top_k:
            ranking = {"status": "NOT_COMPARABLE_AT_K", "k": top_k}
        else:
            order = sorted(range(len(rows)), key=lambda i: (-ranks[i], rows[i].fixture_ids, rows[i].row_id))
            selected = tuple(rows[i].row_id for i in order[:top_k])
            if reference is None:
                reference = selected
            positions = {row_id: i for i, row_id in enumerate(reference)}
            selected_keys = set(selected)
            ranking = {"status": "OK", "k": top_k, "keys": selected,
                       "overlap": sum(key in positions for key in selected),
                       "changed_positions": sum(positions.get(key) != i for i, key in enumerate(selected)),
                       "added": tuple(key for key in selected if key not in positions),
                       "dropped": tuple(key for key in reference if key not in selected_keys)}
        report[arm_id] = {"probability": diagnostic, "top_k": ranking, **fit_receipt}
    return ({"window_id": fold.forward.snapshot.window_id, "opportunity_n": len(rows),
             "tail_raw_sha": fold.tail.sha256, "forward_raw_sha": fold.forward.sha256,
             "cutoff": fold.cutoff.isoformat(), "arms": report}, probabilities, truth)


def _opportunity_keys(raw: RawOOF):
    return ({row.row_id for row in raw.snapshot.rows},
            {key for row in raw.snapshot.rows for key in row.fixture_ids})


def run_calibration_sweep(inner_folds: Sequence[CalibrationFold], outer_fold: CalibrationFold,
                          arms: Sequence[CalibrationArm], *, top_k: int,
                          min_group_rows: int = 8, shrinkage: float = 20.0) -> dict:
    """用较早的内窗比较候选；外窗只给 CAL0 和预先选定的臂出诊断。

    内窗按机会数汇总 LogLoss（同分按注册顺序，CAL0 优先）；不存在可比
    概率基线时不选校准臂。Top-K 独立，不用外窗指标反向选择或升级产品。
    """
    inner, arms = tuple(inner_folds), tuple(arms)
    if (not inner or not SCREEN_ARMS_MIN <= len(arms) <= SCREEN_ARMS_MAX or
        len({arm.arm_id for arm in arms}) != len(arms) or
        (arms[0].arm_id, arms[0].method) != ("CAL0", "none")):
        raise ValueError("require inner folds and 4–6 unique arms with uncalibrated CAL0 first")
    if (type(top_k) is not int or top_k < 1 or type(min_group_rows) is not int or min_group_rows < 2 or
            isinstance(shrinkage, (bool, np.bool_)) or not isinstance(shrinkage, Real) or
            not isfinite(shrinkage) or shrinkage <= 0):
        raise ValueError("invalid fixed diagnostic K or group shrinkage")
    # 复用后处理本身的权重规范化；把同一配方改名或等比例放大不算新增臂。
    # CAL0 类不使用校准标尺决定概率，且正标准化不改变排序。
    identities = {(arm.method, "rank_preserving" if arm.method == "none" else arm.scale,
                   tuple(_weights(inner[0].tail.scores, arm.weights).items())) for arm in arms}
    if len(identities) != len(arms):
        raise ValueError("duplicate effective calibration arms")
    outer_keys, outer_fixtures = _opportunity_keys(outer_fold.forward)
    seen_keys, seen_fixtures, seen_windows = set(), set(), set()
    outer_scope = outer_fold.forward.snapshot.scope
    previous_end = None
    for fold in (*inner, outer_fold):
        forward = fold.forward
        product, clock, window, target = forward.snapshot.scope
        if ((product, clock, target) != (outer_scope[0], outer_scope[1], outer_scope[3])
                or set(forward.scores) != set(outer_fold.forward.scores)
                or forward.score_kind != outer_fold.forward.score_kind or window in seen_windows):
            raise ValueError("sweep requires distinct windows with the same product, clock, target and components")
        if not set(forward.seasons) <= set(DEV_SEASONS):
            raise ValueError("2026-27 is stress-only and cannot enter calibration sweep or selection")
        lo, hi = min(r.decision_at for r in forward.snapshot.rows), max(r.decision_at for r in forward.snapshot.rows)
        if fold.cutoff > lo or (previous_end is not None and fold.cutoff <= previous_end):
            raise ValueError("forward folds must be chronological, non-overlapping and start at or after cutoff")
        fwd_keys, fwd_fixtures = _opportunity_keys(forward)
        tail_keys, tail_fixtures = _opportunity_keys(fold.tail)
        if (fwd_keys & seen_keys or fwd_fixtures & seen_fixtures or
                tail_keys & outer_keys or tail_fixtures & outer_fixtures):
            raise ValueError("held-out opportunity or fixture overlaps another evaluation or a calibration tail")
        seen_keys.update(fwd_keys)
        seen_fixtures.update(fwd_fixtures)
        seen_windows.add(window)
        previous_end = hi

    reports, labels = [], []
    pooled = {arm.arm_id: [] for arm in arms}
    for fold in inner:
        report, probabilities, truth = _evaluate_fold(fold, arms, top_k, min_group_rows, shrinkage, outer_fold.cutoff)
        reports.append(report)
        labels.extend(truth)
        for key, vector in probabilities.items():
            if vector is not None:
                pooled[key].extend(vector)
    summary = {key: probability_diagnostics(values, labels) if len(values) == len(labels) else None
               for key, values in pooled.items()}
    comparable = summary["CAL0"] is not None
    selected_arm = (min((arm for arm in arms if summary[arm.arm_id] is not None),
                        key=lambda arm: summary[arm.arm_id]["log_loss"]) if comparable else arms[0])
    outer_arms = (arms[0],) if selected_arm.arm_id == "CAL0" else (arms[0], selected_arm)
    outer, _, _ = _evaluate_fold(outer_fold, outer_arms, top_k, min_group_rows, shrinkage, None)
    calibration_fit_calls = sum(arm["calibration_fit_calls"] for frame in (*reports, outer)
                                for arm in frame["arms"].values())
    return {"fit_base_calls": 0, "calibration_fit_calls": calibration_fit_calls,
            "selection_status": "INNER_DIAGNOSTIC" if comparable else "NO_CAL0_PROBABILITY",
            "selected_arm": selected_arm.arm_id, "inner_rows": len(labels), "inner_metrics": summary,
            "inner": tuple(reports), "outer": outer}
