"""盘后三账只读漂移监控（O 供给账 / Q 质量账 / R 风险账）与四因子分流（D / M / S / C）。

严格遵循 ADR-006 3A 拍板口径与 V3.5 终态契约 §4：
- 数据/采集故障（D）单独拦截，绝不污染市场 CUSUM 或触发误重标；
- 仅在纯标尺漂移（S_ONLY：供给正常且排序/质量非劣）时输出有界单参数影子系数 λ∈[0.90,1.10]；
- 默认仅报警提示，绝不自动停单、不自动降门槛、不自动改线上活跃指针。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class DriftMonitorResult:
    """单条产品线盘后三账体检与四因子归因输出。"""

    lane: str
    factor_flags: tuple[str, ...]
    action: str
    cusum_pos_max: float | None
    cusum_neg_max: float | None
    shadow_scale_lambda: float
    diagnostics: dict[str, Any]


def compute_two_sided_cusum(
    residuals: Sequence[float],
    *,
    center: float = 0.0,
    scale: float = 1.0,
    drift_k: float = 0.25,
    clip_z: float = 3.0,
    valid_mask: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """截断双侧 CUSUM：自动跳过不合法/数据故障波次（valid_mask=False 不累计）。"""
    arr = np.asarray(residuals, dtype=float)
    mask = np.ones(len(arr), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if mask.shape != arr.shape:
        raise ValueError("CUSUM mask and residual lengths must match")
    sd = max(float(scale), 1e-6)
    c_pos = 0.0
    c_neg = 0.0
    pos_hist: list[float] = []
    neg_hist: list[float] = []
    used = 0
    for val, ok in zip(arr.tolist(), mask.tolist()):
        if not ok or not np.isfinite(val):
            pos_hist.append(c_pos)
            neg_hist.append(c_neg)
            continue
        z = float(np.clip((val - float(center)) / sd, -clip_z, clip_z))
        c_pos = max(0.0, c_pos + z - float(drift_k))
        c_neg = max(0.0, c_neg - z - float(drift_k))
        pos_hist.append(c_pos)
        neg_hist.append(c_neg)
        used += 1
    return {
        "status": "OBSERVED" if used else "UNKNOWN",
        "n_valid": used,
        "c_pos_max": round(float(max(pos_hist)) if pos_hist else 0.0, 4),
        "c_neg_max": round(float(max(neg_hist)) if neg_hist else 0.0, 4),
        "c_pos_last": round(float(c_pos), 4),
        "c_neg_last": round(float(c_neg), 4),
    }


def evaluate_three_ledgers(
    *,
    lane: str,
    supply_ratio: float,
    missing_key_rate_delta: float,
    raw_mad_ratio: float,
    pass_rate_ratio: float,
    delta_tail_uplift: float,
    delta_rank_ic: float,
    market_skew_ratio: float,
    cusum_residuals: Sequence[float] = (),
    cusum_valid_mask: Sequence[bool] | None = None,
    cusum_threshold: float = 4.5,
    market_pools: dict[str, Sequence[dict]] | None = None,
) -> DriftMonitorResult:
    """综合 O/Q/R 三账指标执行四因子分流，仅产出只读报警与单参数影子锚（绝不自动停单）。"""
    flags: list[str] = []

    # 集中度只随回执展示，既不生成因子标记，也不参与阈值、排序或选单。
    concentration = {"status": "UNKNOWN"}
    if market_pools is not None:
        from verification.m06_candidate_archiver import market_direction_concentration
        concentration = {stage: market_direction_concentration(market_pools.get(stage))
                         for stage in ("candidates", "eligible", "selected")}
    inputs = {"supply_ratio": supply_ratio, "missing_key_rate_delta": missing_key_rate_delta,
              "raw_mad_ratio": raw_mad_ratio, "pass_rate_ratio": pass_rate_ratio,
              "delta_tail_uplift": delta_tail_uplift, "delta_rank_ic": delta_rank_ic,
              "market_skew_ratio": market_skew_ratio}
    missing = [key for key, value in inputs.items() if not isinstance(value, (float, int, np.number))
               or isinstance(value, (bool, np.bool_)) or not np.isfinite(value)]
    if missing:
        return DriftMonitorResult(lane, ("UNKNOWN",), "UNKNOWN（缺少三账观测，不判正常或重标）",
                                  None, None, 1.0, {"missing": missing, "market_concentration": concentration})

    # 1) D 数据/供给故障优先隔离，绝不进市场 CUSUM 或尺度重标
    data_broken = (float(supply_ratio) <= 0.80) or (float(missing_key_rate_delta) >= 0.10)
    if data_broken:
        flags.append("DATA_BREAK")
        return DriftMonitorResult(
            lane=lane,
            factor_flags=tuple(flags),
            action="ALERT_DATA_ONLY（故障线标记核查，不更新市场检测、不改门槛、不重训）",
            cusum_pos_max=0.0,
            cusum_neg_max=0.0,
            shadow_scale_lambda=1.0,
            diagnostics={"supply_ratio": supply_ratio, "missing_key_rate_delta": missing_key_rate_delta,
                         "cusum_status": "NOT_UPDATED_DATA_BREAK", "market_concentration": concentration},
        )

    cusum = compute_two_sided_cusum(cusum_residuals, valid_mask=cusum_valid_mask)
    cusum_triggered = max(cusum["c_pos_max"], cusum["c_neg_max"]) >= float(cusum_threshold)

    # 2) M 市场空间压缩
    market_compressed = float(market_skew_ratio) <= 0.80
    if market_compressed:
        flags.append("MARKET_COMPRESSED")

    # 3) C 模型真实增量腐坏（成熟高分 uplift 显著跌且 Rank IC 同步跌）
    model_decayed = (float(delta_tail_uplift) < -0.001) and (float(delta_rank_ic) < -0.005)
    if model_decayed:
        flags.append("MODEL_DECAY")

    # 4) S 分数标尺漂移（MAD 越出 [0.80, 1.25] 或越线率骤降 >= 30%）
    scale_shifted = (float(raw_mad_ratio) < 0.80 or float(raw_mad_ratio) > 1.25) or (float(pass_rate_ratio) <= 0.70)
    if scale_shifted:
        flags.append("SCALE_SHIFT")

    # 仅在纯标尺漂移（排除 D / M / C）且质量非劣时计算有界单参数影子 λ∈[0.90, 1.10]
    shadow_lambda = 1.0
    if scale_shifted and (not market_compressed) and (not model_decayed) and float(raw_mad_ratio) > 1e-6:
        shadow_lambda = round(float(np.clip(1.0 / float(raw_mad_ratio), 0.90, 1.10)), 4)
        action = f"SHADOW_SCALE_ONLY（仅影子评估 λ={shadow_lambda:.4f}，现役主线保持不动）"
    elif model_decayed:
        action = "ALERT_MODEL_REVIEW（仅报警安排本地同配方复核，不自动停单或改门槛）"
    elif market_compressed:
        action = "ALLOW_NATURAL_SHRINK（市场空间压缩，按 ADR-006 2A 坦然减量不凑单）"
    elif cusum_triggered:
        action = "ALERT_CUSUM_WATCH（双侧 CUSUM 越警报线，进入只读观察不自动停单）"
    elif not cusum["n_valid"]:
        flags.append("UNKNOWN")
        action = "UNKNOWN（无有效 CUSUM 观测，不判三账全正常）"
    else:
        action = "HEALTHY（三账正常，保持现役）"

    return DriftMonitorResult(
        lane=lane,
        factor_flags=tuple(flags) if flags else ("HEALTHY",),
        action=action,
        cusum_pos_max=cusum["c_pos_max"] if cusum["n_valid"] else None,
        cusum_neg_max=cusum["c_neg_max"] if cusum["n_valid"] else None,
        shadow_scale_lambda=shadow_lambda,
        diagnostics={
            "supply_ratio": supply_ratio,
            "raw_mad_ratio": raw_mad_ratio,
            "pass_rate_ratio": pass_rate_ratio,
            "delta_tail_uplift": delta_tail_uplift,
            "delta_rank_ic": delta_rank_ic,
            "market_skew_ratio": market_skew_ratio,
            "cusum": cusum if cusum["n_valid"] else {"status": "UNKNOWN", "n_valid": 0},
            "market_concentration": concentration,
        },
    )
