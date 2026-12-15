"""策略适配、自由探索与极简裁决单模块（L3 Policy Layer）。"""
from model.policy.auto_adapt import (
    SUPPORTED_ADAPT_LANES,
    PolicyCandidate,
    default_early_verify_grid,
    default_live_verify_grid,
    evaluate_frozen_reference_season,
    format_human_verdict_card,
    resolve_lane_policy_spec,
    run_block_placebo_test,
    run_free_explore,
    run_nested_policy_adapt,
)

__all__ = [
    "SUPPORTED_ADAPT_LANES",
    "PolicyCandidate",
    "default_early_verify_grid",
    "default_live_verify_grid",
    "evaluate_frozen_reference_season",
    "format_human_verdict_card",
    "resolve_lane_policy_spec",
    "run_block_placebo_test",
    "run_free_explore",
    "run_nested_policy_adapt",
]
