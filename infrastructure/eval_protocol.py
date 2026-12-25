"""V4 评估协议入口；现役标准指标由 eval_benchmark 唯一计算。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml
from scipy.stats import spearmanr


PROTOCOL_PATH = Path(__file__).resolve().parents[1] / "configs" / "eval_protocol.yaml"


def load_protocol(path: str | Path = PROTOCOL_PATH) -> dict[str, Any]:
    """用 safe_load 读取协议，并拒绝空值或非映射根节点。"""
    with Path(path).open("r", encoding="utf-8") as stream:
        protocol = yaml.safe_load(stream)
    if not isinstance(protocol, dict) or not isinstance(protocol.get("protocol"), dict):
        raise ValueError("评估协议必须包含 protocol 映射")
    return protocol


def protocol_semantic_sha256(protocol: dict[str, Any] | None = None) -> str:
    """忽略 YAML 排版与键顺序，按规范 JSON 对语义内容计算 SHA-256。"""
    value = protocol if protocol is not None else load_protocol()
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def evaluate_15col_bridge(picks, active_weeks: int = 0,
                          season_weeks: dict[str, int] | None = None) -> dict[str, Any]:
    """直接调用现役 evaluate，避免复制 15 列指标公式造成口径分叉。"""
    from scripts.eval_benchmark import evaluate

    return evaluate(picks, active_weeks=active_weeks, season_weeks=season_weeks)


def _aligned(first, *others):
    return first.ndim == 1 and first.size > 0 and all(item.shape == first.shape for item in others)


def score_diagnostics(scores: Sequence[float], outcomes: Sequence[float],
                      top_ks: Sequence[int] = (10, 25, 50)) -> dict[str, Any]:
    """对任意实数分数计算 Spearman Rank IC 和稳定排序的等量 Top-K 均值。"""
    score = np.asarray(scores, dtype=float)
    target = np.asarray(outcomes, dtype=float)
    if not _aligned(score, target):
        raise ValueError("scores 与 outcomes 必须为等长非空一维数组")
    if not np.isfinite(score).all() or not np.isfinite(target).all():
        raise ValueError("scores 与 outcomes 必须是有限数值")
    ic = float(spearmanr(score, target).statistic) if len(score) > 1 else float("nan")
    order = np.argsort(-score, kind="mergesort")
    top_k = {}
    for k in top_ks:
        if not isinstance(k, (int, np.integer)) or k < 1 or k > len(score):
            raise ValueError(f"Top-K 必须在 1 到样本数范围内：{k}")
        top_k[int(k)] = float(target[order[:k]].mean())
    return {"spearman_rank_ic": ic, "top_k_mean": top_k}


def binary_log_loss_rows(probabilities, outcomes):
    """按 M3 配对评估口径裁剪端点，逐行计算二元损失；分母由调用方决定。"""
    prob = np.clip(probabilities, 1e-15, 1 - 1e-15)
    return -(outcomes * np.log(prob) + (1 - outcomes) * np.log1p(-prob))


def probability_diagnostics(probabilities: Sequence[float], outcomes: Sequence[int],
                            *, bins: int = 10) -> dict[str, float]:
    """只接收二元真概率；分数需先经合法概率模型校准后才能传入。"""
    prob = np.asarray(probabilities, dtype=float)
    truth = np.asarray(outcomes)
    if not _aligned(prob, truth):
        raise ValueError("probabilities 与 outcomes 必须为等长非空一维数组")
    if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
        raise ValueError("真概率必须为 [0, 1] 内的有限值；任意分数不能作为概率输入")
    if not np.isin(truth, (0, 1)).all():
        raise ValueError("本工具只接受 0/1 二元结果")
    if bins < 1:
        raise ValueError("bins 必须为正整数")
    truth = truth.astype(np.int8)
    clipped = np.clip(prob, 1e-15, 1 - 1e-15)
    bucket = np.minimum((prob * bins).astype(np.int64), bins - 1)
    ece = 0.0
    for idx in range(bins):
        mask = bucket == idx
        if mask.any():
            ece += float(mask.mean()) * abs(float(prob[mask].mean()) - float(truth[mask].mean()))
    return {
        "brier": float(np.mean((prob - truth) ** 2)),
        "log_loss": float(-np.mean(truth * np.log(clipped) + (1 - truth) * np.log(1 - clipped))),
        "ece": ece,
    }


def paired_block_bootstrap(sales_day: Sequence[Any], baseline: Sequence[float],
                           candidate: Sequence[float], *, n_resamples: int = 2000,
                           seed: int = 42, confidence_level: float = 0.95) -> dict[str, float | int]:
    """按销售日有放回抽取配对区块，返回候选减基准的均值与百分位置信区间。"""
    days = np.asarray(sales_day, dtype=object)
    base = np.asarray(baseline, dtype=float)
    cand = np.asarray(candidate, dtype=float)
    if not _aligned(days, base, cand):
        raise ValueError("sales_day、baseline、candidate 必须等长且非空")
    if any(value is None for value in days) or not np.isfinite(base).all() or not np.isfinite(cand).all():
        raise ValueError("销售日不得缺失，配对指标必须为有限数值")
    if n_resamples < 1 or not 0 < confidence_level < 1:
        raise ValueError("重抽样次数须为正数，置信水平须在 (0, 1) 内")
    # 延用 np.unique 的排序和同一 RNG 流；日块被抽中时，分子和分母一起重复。
    unique_days, codes, day_cnt = np.unique(days, return_inverse=True, return_counts=True)
    n_days = len(unique_days)
    difference = cand - base
    # 稳定分段后按连续数组求和，避免超长销售日的逐行浮点累加漂移。
    blocks = np.split(np.argsort(codes, kind="stable"), np.cumsum(day_cnt[:-1]))
    rng = np.random.default_rng(seed)
    draws = np.empty(n_resamples, dtype=float)
    # 按行分批，避免一次分配重抽样数 × 全部销售日的大矩阵。
    batch = max(1, 1_000_000 // n_days)
    # 极端尺度下浮点加法不可结合。保守估算三次成对求和的误差预算，
    # 可能超出 1e-12 时保留旧逐行算术；不把两种累加顺序误称位级等价。
    sum_depth = 16 + (n_days * int(day_cnt.max())).bit_length()
    use_blocks = 3 * np.finfo(float).eps * sum_depth * np.max(np.abs(difference)) > 1e-12
    if not use_blocks:
        day_sum = np.array([difference[block].sum() for block in blocks])
    for start in range(0, n_resamples, batch):
        part = draws[start:start + batch]
        sampled = rng.integers(0, n_days, size=(len(part), n_days))
        if use_blocks:
            for i, sample in enumerate(sampled):
                part[i] = difference[np.concatenate([blocks[j] for j in sample])].mean()
        else:
            part[:] = day_sum[sampled].sum(axis=1) / day_cnt[sampled].sum(axis=1)
    tail = (1 - confidence_level) / 2
    low, high = np.quantile(draws, (tail, 1 - tail))
    return {
        "difference_mean": float(difference.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "confidence_level": float(confidence_level),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
    }


def count_distribution_metrics(mass: Sequence[Sequence[float]],
                               outcomes: Sequence[int]) -> dict[str, float]:
    """对固定整数支撑 0..K 的结果分布计算 NLL/MAE/Bias/离散 CRPS。

    MAE 和 Bias 使用期望值，Bias 为预测减实绩；NLL 沿用二元诊断的
    1e-15 数值下限。输入必须是已归一的概率，不自动修正或补齐尾部。
    """
    prob = np.asarray(mass, dtype=float)
    truth = np.asarray(outcomes, dtype=float)
    if prob.ndim != 2 or truth.ndim != 1 or not len(truth) or prob.shape[0] != len(truth) or not prob.shape[1]:
        raise ValueError("需要非空的逐场分布与等长实绩")
    if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)) or not np.allclose(
        prob.sum(axis=1), 1, rtol=0, atol=1e-8
    ):
        raise ValueError("每场必须提供完整归一的概率质量")
    width = prob.shape[1]
    if not np.isfinite(truth).all() or np.any((truth < 0) | (truth >= width) | (truth != np.floor(truth))):
        raise ValueError("实绩必须落在整数分布的支撑内")
    support = np.arange(width)
    error = prob @ support - truth
    observed = prob[np.arange(len(truth)), truth.astype(np.int64)]
    cdf_error = np.cumsum(prob, axis=1)[:, :-1] - (support[:-1] >= truth[:, None])
    return {
        "nll": float(-np.log(np.maximum(observed, 1e-15)).mean()),
        "mae": float(np.abs(error).mean()),
        "bias": float(error.mean()),
        "crps": float(np.square(cdf_error).sum(axis=1).mean()),
    }


def coverage_funnel(eligible_keys: set, stages: dict[str, set]) -> dict[str, Any]:
    """每百个合法机会的漏斗；集合必须逐关收窄，不用行数代替场次。"""
    if not eligible_keys:
        if any(stages.values()):
            raise ValueError("没有合法机会时，后续阶段不得出现机会")
        return {"status": "INSUFFICIENT_EVIDENCE", "eligible": 0, "stages": {}}
    n = len(eligible_keys)
    previous = eligible_keys
    result = {}
    for name, keys in stages.items():
        if not keys <= previous:
            raise ValueError(f"阶段 {name} 包含上游不存在的机会")
        result[name] = {"count": len(keys), "per_100_eligible": 100 * len(keys) / n}
        previous = keys
    return {"status": "OK", "eligible": n, "stages": result}


def _evaluation_keys(rows):
    """同一产品、时钟、来源内比较；盘口是已冻结的键，不按赔率或邻近盘口模糊配对。"""
    from numbers import Integral, Real

    fields = ("match_id", "market", "line_key", "side")
    values = (rows.loc[:, list(fields)].itertuples(index=False, name=None)
              if hasattr(rows, "itertuples") else (tuple(row[key] for key in fields) for row in rows))
    result = {}
    for index, (mid, market, line, side) in enumerate(values):
        if isinstance(mid, bool) or not isinstance(mid, Integral) or not 0 < int(mid) < 2**63:
            raise ValueError("match_id must fit positive int64")
        if not all(isinstance(s, str) and s and s == s.strip() for s in (market, side)):
            raise ValueError("invalid market/side")
        # 字符串键保留字面身份，数值键用精确分数，禁止浮点舍入后对上不同线。
        if isinstance(line, str) and line and line == line.strip():
            token = ("text", line)
        elif not isinstance(line, bool) and isinstance(line, Real) and np.isfinite(line):
            n, d = (int(line), 1) if isinstance(line, Integral) else line.as_integer_ratio()
            token = ("number", n, d)
        else:
            raise ValueError("line_key must be explicit and finite")
        key = (int(np.int64(mid)), market, token, side)
        if key in result:
            raise ValueError("duplicate exact key")
        result[key] = index
    if not result:
        raise ValueError("empty comparison denominator")
    return result


def align_exact_keys(baseline, candidate, *, eligible=None, min_coverage=1.0,
                     allow_low_coverage: bool = False) -> dict[str, Any]:
    """返回共同有序行索引、身份及相对合法池的覆盖；任何两臂间的键差异均拒绝。"""
    from infrastructure.contracts import digest_json

    if (type(allow_low_coverage) is not bool or isinstance(min_coverage, bool)
            or not isinstance(min_coverage, (int, float)) or not 0 <= min_coverage <= 1):
        raise ValueError("invalid coverage controls")
    left, right = _evaluation_keys(baseline), _evaluation_keys(candidate)
    if left.keys() != right.keys():
        raise ValueError(f"exact key sets differ: baseline_only={len(left.keys()-right.keys())}, "
                         f"candidate_only={len(right.keys()-left.keys())}")
    universe = _evaluation_keys(eligible) if eligible is not None else left
    if not left.keys() <= universe.keys():
        raise ValueError("comparison contains ineligible keys")
    ordered = sorted(left)
    coverage = len(ordered) / len(universe)
    if coverage < min_coverage and not allow_low_coverage:
        raise ValueError("coverage below required minimum")
    return {"key_set_hash": digest_json(ordered), "paired_rows": len(ordered),
            "eligible_rows": len(universe), "coverage": coverage,
            "dropped_rows": len(universe) - len(ordered),
            "baseline_indices": np.asarray([left[k] for k in ordered], dtype=np.int64),
            "candidate_indices": np.asarray([right[k] for k in ordered], dtype=np.int64)}


def ww_day_stability(settled_tickets) -> dict[str, Any]:
    """每张已结算 WW 票一行；sales_day 是调用方按北京时间正午切好的销售日，不是 UTC 日。"""
    from datetime import date
    from decimal import Decimal
    from numbers import Real

    days = {}
    for ticket in settled_tickets:
        day, hit, pnl = ticket["sales_day"], ticket["hit"], ticket["net_pnl"]
        if not isinstance(day, str) or date.fromisoformat(day).isoformat() != day:
            raise ValueError("sales_day must be YYYY-MM-DD")
        if not isinstance(hit, (bool, np.bool_)) or isinstance(pnl, bool) or not isinstance(pnl, (Real, Decimal)):
            raise ValueError("WW requires settled hit and net_pnl in one consistent unit")
        # 十进制现金加总：平本日不能被二进制浮点误差变成净盈利日。
        amount = Decimal(str(pnl))
        if not amount.is_finite():
            raise ValueError("WW net_pnl must be finite")
        any_hit, total = days.get(day, (False, Decimal(0)))
        days[day] = (any_hit or bool(hit), total + amount)
    if not days:
        raise ValueError("WW needs at least one settled sales day")
    return {"active_days": len(days), "primary_metric": "net_profitable_day_rate",
            "hit_day_rate": sum(hit for hit, _ in days.values()) / len(days),
            "net_profitable_day_rate": sum(pnl > 0 for _, pnl in days.values()) / len(days)}
