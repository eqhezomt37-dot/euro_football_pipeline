"""V4 评估协议入口；现役标准指标由 eval_benchmark 唯一计算。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml
from scipy.stats import spearmanr


PROTOCOL_PATH = Path(__file__).resolve().parent / "configs" / "eval_protocol.yaml"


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


def score_diagnostics(scores: Sequence[float], outcomes: Sequence[float],
                      top_ks: Sequence[int] = (10, 25, 50)) -> dict[str, Any]:
    """对任意实数分数计算 Spearman Rank IC 和稳定排序的等量 Top-K 均值。"""
    score = np.asarray(scores, dtype=float)
    target = np.asarray(outcomes, dtype=float)
    if score.ndim != 1 or target.ndim != 1 or len(score) != len(target) or not len(score):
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


def probability_diagnostics(probabilities: Sequence[float], outcomes: Sequence[int],
                            *, bins: int = 10) -> dict[str, float]:
    """只接收二元真概率；分数需先经合法概率模型校准后才能传入。"""
    prob = np.asarray(probabilities, dtype=float)
    truth = np.asarray(outcomes)
    if prob.ndim != 1 or truth.ndim != 1 or len(prob) != len(truth) or not len(prob):
        raise ValueError("probabilities 与 outcomes 必须为等长非空一维数组")
    if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
        raise ValueError("真概率必须为 [0, 1] 内的有限值；任意分数不能作为概率输入")
    if not np.isin(truth, (0, 1)).all():
        raise ValueError("本工具只接受 0/1 二元结果")
    if bins < 1:
        raise ValueError("bins 必须为正整数")
    truth = truth.astype(np.int8)
    clipped = np.clip(prob, 1e-15, 1 - 1e-15)
    bucket = np.minimum((prob * bins).astype(int), bins - 1)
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
    if days.ndim != 1 or base.ndim != 1 or cand.ndim != 1 or not len(days) or len(days) != len(base) or len(base) != len(cand):
        raise ValueError("sales_day、baseline、candidate 必须等长且非空")
    if any(value is None for value in days) or not np.isfinite(base).all() or not np.isfinite(cand).all():
        raise ValueError("销售日不得缺失，配对指标必须为有限数值")
    if n_resamples < 1 or not 0 < confidence_level < 1:
        raise ValueError("重抽样次数须为正数，置信水平须在 (0, 1) 内")
    # 用首见顺序固定销售日索引，避免依赖输入中的日字符串排序规则。
    unique_days, day_codes = np.unique(days, return_inverse=True)
    blocks = [np.flatnonzero(day_codes == idx) for idx in range(len(unique_days))]
    difference = cand - base
    rng = np.random.default_rng(seed)
    draws = np.empty(n_resamples, dtype=float)
    for draw_idx in range(n_resamples):
        sampled_blocks = rng.integers(0, len(blocks), size=len(blocks))
        rows = np.concatenate([blocks[idx] for idx in sampled_blocks])
        draws[draw_idx] = float(difference[rows].mean())
    tail = (1 - confidence_level) / 2
    return {
        "difference_mean": float(difference.mean()),
        "ci_low": float(np.quantile(draws, tail)),
        "ci_high": float(np.quantile(draws, 1 - tail)),
        "confidence_level": float(confidence_level),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
    }
