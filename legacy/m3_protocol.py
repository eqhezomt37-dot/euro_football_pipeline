"""M3 预注册合同：锁定研究边界，不授予训练或晋级资格。"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any


PROTOCOL_PATH = Path(__file__).resolve().parents[1] / "configs" / "m3_preregistration.yaml"
DEV_SEASONS = ("2022-23", "2023-24", "2024-25", "2025-26")
COMPARISON_SEASONS = DEV_SEASONS[1:]
STRESS_SEASON = "2026-27"
DIMS = ("big5", "non_big5", "cup", "league")
MARKETS = ("goals", "corners", "cards")
SCREEN_ARMS_MIN = 4
SCREEN_ARMS_MAX = 6
FINALIST_MAX = 2

_BIG5_METRICS = ("equal_coverage_top_k_unbeaten_rate", "pure_units", "daily_unit_drawdown")
_PREDICTION_DIAGNOSTICS = ("ic", "rank_ic", "log_loss", "brier")

# 这里是不可通过编辑 YAML 绕开的用户已定边界，而不是实测通过的阈值。
# B1 锁表必须另行审阅；本骨架不接收提前填报的非劣效界值。
_SCHEMA = {
    "format_note": "严格 JSON 子集 YAML，禁止行内注释",
    "protocol": {
        "version": "v4_m3_preregistration_v1",
        "status": "PREREGISTRATION_ONLY",
        "highest_evidence_status": "UNIT_PASS",
        # 骨架不能启动实验；显式区分必过代码实活门禁与已登记不挡 M3.01 的历史外部例外。
        "execution": {
            "run_enabled": False,
            "m3_01_prerequisites": ("COV", "H07", "R1"),
            "required_code_gates": ("M2.06", "M2.07", "M2.08"),
            "registered_non_blocking_exceptions": (
                "M0.08_floor_150min_proxy",
                "M2.01_ecs_host_unobserved",
                "M2.03_no_historical_revision_ledger",
                "M2.04_no_historical_fixture_revisions",
            ),
        },
        "data": {
            "id_dtype": "int64",
            "timezone": "UTC",
            "legal_history_start": "2019-20",
            "warmup_season": "2021-22",
            "dev_seasons": DEV_SEASONS,
            "v34_comparison_seasons": COMPARISON_SEASONS,
            "train_policy": "all_causal_eligible_history",
            "selection_policy": "nested_forward_dev_only",
            "stress": {
                "season": STRESS_SEASON,
                "role": "exposed_stress_only",
                "fit_allowed": False,
                "tuning_allowed": False,
                "selection_allowed": False,
                "promotion_allowed": False,
            },
            # 准入按 (league, market) 存在真实 legal_quote 判定；earliest_season_by_market 仅作默认参考，不因全局年份一刀切丢弃早期已有真盘的联赛；双臂对比强制共同有效分母。
            "market_admission": {
                "admission_rule": "per_league_market_legal_quote",
                "earliest_season_role": "default_reference_only_not_hard_drop",
                "earliest_season_by_market": dict(zip(MARKETS, ("2019-20", "2019-20", "2022-23"), strict=True)),
                "requires": ("legal_quote", "causal_features", "mature_label"),
                "comparison_denominator": "common_valid_fixtures_only",
                "permanent_missing": "mask",
                "synthetic_quote_allowed": False,
            },
            "training_scope": {"baseline": "clean_b1_per_product", "expanded_domain": "controlled_comparison_only"},
        },
        "reporting": {"strata": DIMS, "cuts": ("season", "quarter", "market")},
        "screen": {
            "min_arms": SCREEN_ARMS_MIN,
            "max_arms": SCREEN_ARMS_MAX,
            "first_arm": "B1",
            "exhaustive_grid_allowed": False,
            "finalist_stage": "M3.11",
            "max_finalists": FINALIST_MAX,
            "finalist_seeds": 2,
            "seed_selection_allowed": False,
            "stable_neighborhood_required": True,
        },
        "decision": {
            "priority": ("accuracy", "stability", "returns"),
            "metric_weights": None,
            "coverage_watch": {"relative_total": 0.90, "relative_single_season": 0.80, "action": "WARN"},
            "final_threshold_lock": {
                "after": "M3.01",
                "status": "locked_after_m3_01",
                "values": {
                    "big5_early": {
                        "top_k_25pct_ci95_low_min_delta": -0.005,
                        "top_k_25pct_point_min_delta": -0.002,
                        "log_loss_max_delta": 0.001,
                        "ic_min_delta": -0.005,
                        "drawdown_max_ratio": 1.15,
                        "coverage_total_min_ratio": 0.9,
                        "coverage_single_season_min_ratio": 0.8,
                    },
                    "big5_live": {
                        "top_k_25pct_ci95_low_min_delta": -0.005,
                        "top_k_25pct_point_min_delta": -0.002,
                        "log_loss_max_delta": 0.001,
                        "ic_min_delta": -0.005,
                        "drawdown_max_ratio": 1.15,
                        "coverage_total_min_ratio": 0.9,
                        "coverage_single_season_min_ratio": 0.8,
                    },
                    "ww_win_dd": {
                        "hit_rate_ci95_low_min_delta": -0.01,
                        "winning_active_day_rate_min_delta": -0.015,
                        "coverage_total_min_ratio": 0.9,
                        "coverage_single_season_min_ratio": 0.8,
                    },
                    "jc_big5_2x1": {
                        "net_return_min_delta_cny": -1000.0,
                        "drawdown_max_ratio": 1.15,
                        "coverage_total_min_ratio": 0.9,
                        "coverage_single_season_min_ratio": 0.8,
                    },
                    "zc_leadgen": {
                        "golden_hit_rate_min_delta": -0.005,
                        "longest_no_win_streak_max_delta": 5,
                        "cost_per_winning_issue_max_ratio": 1.1,
                    },
                },
            },
        },
        "products": {
            "big5_early": {
                "clock": "early_1900",
                "unit": "selection",
                "prediction_diagnostics": _PREDICTION_DIAGNOSTICS,
                "decision_metrics": _BIG5_METRICS,
            },
            "big5_live": {
                "clock": "live_t20",
                "unit": "selection",
                "prediction_diagnostics": _PREDICTION_DIAGNOSTICS,
                "decision_metrics": _BIG5_METRICS,
            },
            "ww_win_dd": {
                "clock": "early_1900",
                "unit": "ticket",
                "targets": ("win", "double_draw"),
                "decision_metrics": ("ticket_hit_rate", "winning_active_day_rate", "ticket_return"),
                "return_scope": "research_only",
            },
            "jc_big5_2x1": {
                "clock": "early_1900",
                "unit": "2x1_ticket",
                "stake_cny": 1000,
                "decision_metrics": ("net_ticket_return", "daily_max_drawdown"),
                "priority": ("returns", "stability"),
                "diagnostics": ("ticket_hit_rate", "mean_ticket_decimal_odds"),
            },
            "zc_leadgen": {
                "clock": "sale_end_minus_180m",
                "unit": "settled_issue",
                "tracks": ("rj9", "sfc14"),
                "decision_metrics": ("golden_issue_hit_rate", "longest_no_win_issue_streak", "cost_per_winning_issue"),
                "future_rollover_allowed": False,
            },
        },
        "waves": (
            (("M3.01",), ("M3.02",)),
            (("M3.03",), ("M3.05",), ("M3.04", "M3.06")),
            (("M3.07",), ("M3.08",), ("M3.09",), ("M3.10",), ("M3.11",)),
        ),
    }
}


PRODUCTS = tuple(_SCHEMA["protocol"]["products"])


def _unique_mapping(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # 同名键禁止覆盖；避免前半部宣称 26/27 锁死，后半部将其启用。
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"YAML 键重复：{key}")
        value[key] = item
    return value


def _reject_nonfinite(value: str) -> None:
    raise ValueError(f"M3 预注册禁止非有限数：{value}")


def _require_schema(value: Any, expected: Any, label: str) -> None:
    if isinstance(expected, dict):
        if type(value) is not dict or value.keys() != expected.keys():
            raise ValueError(f"{label} 有缺失或未登记的字段")
        for key, rule in expected.items():
            _require_schema(value[key], rule, f"{label}.{key}")
    elif isinstance(expected, tuple):
        if type(value) is not list or len(value) != len(expected):
            raise ValueError(f"{label} 的项目不完整或有额外项")
        for i, (item, rule) in enumerate(zip(value, expected)):
            _require_schema(item, rule, f"{label}[{i}]")
    elif type(value) is not type(expected) or value != expected:
        # 同时拒绝 NaN、Inf 和伪装成数值/真假值的其他类型，例如 0 代替 false。
        raise ValueError(f"{label} 必须为 {expected!r}")


def validate_protocol(protocol: dict[str, Any]) -> None:
    """校验预注册文档；拒绝新增字段、开放季泄漏和提前写死的界值。"""
    _require_schema(protocol, _SCHEMA, "m3")


def load_protocol(path: str | Path = PROTOCOL_PATH) -> dict[str, Any]:
    """读取严格 JSON 子集 YAML，禁止行内注释；拒绝重复键，不引入 YAML 依赖。"""
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        protocol = json.load(stream, object_pairs_hook=_unique_mapping, parse_constant=_reject_nonfinite)
    validate_protocol(protocol)
    return protocol


def protocol_semantic_sha256(protocol: dict[str, Any] | None = None) -> str:
    """按规范 JSON 计算已校验合同的标识；缩进、换行和映射顺序不影响结果。"""
    if protocol is None:
        protocol = load_protocol()
    else:
        validate_protocol(protocol)
    canonical = json.dumps(protocol, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_screen_arms(arm_ids: Sequence[str]) -> None:
    """检查实际组的有序候选 ID；每组预算独立，首项不能仅事后补成 B1。"""
    if isinstance(arm_ids, (str, bytes)) or not isinstance(arm_ids, Sequence):
        raise ValueError("初筛臂必须以有序 ID 序列登记")
    if not SCREEN_ARMS_MIN <= len(arm_ids) <= SCREEN_ARMS_MAX:
        raise ValueError("每组初筛必须 4–6 臂（含 B1）")
    if arm_ids[0] != "B1":
        raise ValueError("首臂必须是 B1")
    if any(not isinstance(arm, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", arm) is None for arm in arm_ids):
        raise ValueError("初筛臂必须有合法 ID")
    if len({arm.casefold() for arm in arm_ids}) != len(arm_ids):
        raise ValueError("同组初筛臂 ID 不得重复")
