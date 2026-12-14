"""V3.4 双轨（临场 F0_eq6 + 早盘 F1_tree75，均配 zpen=0.15）分品类门槛扫描脚本。

只读零训练：
1. 输出球/角/牌（含真盘 vs 推算盘）在 7 个分数区间的边际红黑走与双口径收益；
2. 按「先达所属品类门槛 -> 再同场取最高分单选」逻辑扫描低自由度分品类门槛组合，
   校验统一门槛时与 scripts/eval_benchmark._select_variants 逐单一致；
3. 全部使用最新标准 15 列模板（含「各季出单占比」）落盘 category_threshold_report.md。
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(HERE))

from scripts.eval_benchmark import (  # noqa: E402
    ACTIVE_PATH,
    DEV_SEASONS,
    EARLY_DS,
    EARLY_NAME,
    EARLY_OOF_DIR,
    J1_DS,
    J1_NAME,
    J1_OOF_DIR,
    REFERENCE_SEASON,
    _eligible_pool,
    _report_metrics,
    _select_variants,
    _std15_table,
    _week_context,
    risk_metrics,
)
import run_v34_northstar as v34  # noqa: E402

REPORT_PATH = HERE / "category_threshold_report.md"

SCORE_BINS: tuple[tuple[str, float, float], ...] = (
    ("[1.60, 1.70)", 1.60, 1.70),
    ("[1.70, 1.75)", 1.70, 1.75),
    ("[1.75, 1.80)", 1.75, 1.80),
    ("[1.80, 1.85)", 1.80, 1.85),
    ("[1.85, 1.90)", 1.85, 1.90),
    ("[1.90, 2.00)", 1.90, 2.00),
    (">= 2.00", 2.00, float("inf")),
)


def select_by_category_gates(
    base_pool: pd.DataFrame,
    *,
    score_col: str,
    watch_excluded: frozenset[str],
    gates: dict[str, float],
    drop_derived_corner: bool = False,
) -> pd.DataFrame:
    """按分品类门槛筛选达标候选后，与现役完全同序地执行同场 Top-1 单选。"""
    markets = base_pool["market"].fillna("").astype(str)
    mcats = base_pool["mcat"].fillna("").astype(str)
    scores = pd.to_numeric(base_pool[score_col], errors="coerce")
    thresholds = mcats.map(gates).astype(float)

    allowed = (~markets.isin(watch_excluded)) & np.isfinite(scores) & scores.ge(thresholds)
    if drop_derived_corner:
        is_derived = base_pool["price_origin"].fillna("observed").eq("model_derived")
        allowed &= ~(mcats.eq("corner") & is_derived)

    cand = base_pool.loc[allowed].copy()
    if cand.empty:
        return cand
    cand["score"] = scores.loc[allowed].to_numpy(dtype=float)

    # 与 eval_benchmark._select_variants 保持严格一致的确定性排序键。
    tie_cols = [c for c in ("match_id", "market_key", "market", "side_tag", "line") if c in cand.columns]
    cand["_line_sort"] = pd.to_numeric(cand["line"], errors="coerce").fillna(-np.inf) if "line" in cand else 0.0
    sort_cols = ["score"] + [("_line_sort" if c == "line" else c) for c in tie_cols]
    ascending = [False] + [True] * len(tie_cols)
    cand = cand.sort_values(sort_cols, ascending=ascending, kind="mergesort")
    picks = cand.drop_duplicates(subset=["match_id"], keep="first").drop(columns=["_line_sort"])
    return picks


def build_bin_rows(
    base_pool: pd.DataFrame,
    *,
    score_col: str,
    watch_excluded: frozenset[str],
    active: dict[str, Any],
    active_weeks: int,
) -> list[str]:
    """按 1.60 起同场单选后的候选，拆球/角/牌（及角球真盘/推盘）看 7 段边际表现。"""
    picks160 = _select_variants(
        base_pool, active, [("b160", score_col, watch_excluded)], score_min=1.60, prepared=True
    )["b160"]
    dev = picks160.loc[picks160["season"].astype(str).isin(DEV_SEASONS)]
    ref = picks160.loc[picks160["season"].astype(str).eq(REFERENCE_SEASON)]

    groups = (
        ("card（全部牌盘）", lambda d: d["mcat"].eq("card")),
        ("corner（全部角球）", lambda d: d["mcat"].eq("corner")),
        ("corner_observed（真盘角球）", lambda d: d["mcat"].eq("corner") & ~d["price_origin"].eq("model_derived")),
        ("corner_derived（推算角球）", lambda d: d["mcat"].eq("corner") & d["price_origin"].eq("model_derived")),
        ("goal（全部进球）", lambda d: d["mcat"].eq("goal")),
    )
    lines = [
        "| 切片 | 分数区间 | Dev 注数 | 红/黑/走 | 不败率 | 去走胜率 | 纯 unit | 实水 PnL | 实际 ROI | 26-27 注数 / 纯 u |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for gname, pred in groups:
        g_dev = dev.loc[pred(dev)]
        g_ref = ref.loc[pred(ref)]
        for blabel, lo, hi in SCORE_BINS:
            s_dev = g_dev.loc[(g_dev["score"] >= lo) & (g_dev["score"] < hi)]
            s_ref = g_ref.loc[(g_ref["score"] >= lo) & (g_ref["score"] < hi)]
            m = risk_metrics(s_dev, active_weeks)
            mr = risk_metrics(s_ref, active_weeks)
            lines.append(
                f"| {gname} | {blabel} | {m['picks']} | {m['wins']}/{m['losses']}/{m['pushes']} | "
                f"{m['unbeaten_rate']:.2f}% | {m['win_rate_no_push']:.2f}% | {m['pure_unit']:+.3f} | "
                f"{m['pnl_u']:+.3f} | {m['roi_pct']:+.2f}% | {mr['picks']} / {mr['pure_unit']:+.2f} |"
            )
    return lines


def run_track_scan(
    track: str,
    title: str,
    oof_dir: Path,
    arm_name: str,
    ds_path: Path,
    *,
    score_col: str,
    base_gate: float,
    combos: list[tuple[str, dict[str, float], bool]],
    active: dict[str, Any],
) -> list[str]:
    """对单轨完成口径自检、边际分箱与分品类门槛 15 列扫描。"""
    oof, _ = v34.replay_track_all_bases(track, oof_dir, arm_name, ds_path)
    base_pool = _eligible_pool(oof, active)
    active_weeks, season_weeks, _ = _week_context(base_pool)
    watch6 = frozenset(active.get("watchlist_only_markets") or [])

    # 校验统一门槛下 select_by_category_gates 与 eval_benchmark._select_variants 完全逐单等价。
    ref_picks = _select_variants(
        base_pool, active, [("ref", score_col, watch6)], score_min=base_gate, prepared=True
    )["ref"]
    got_base = select_by_category_gates(
        base_pool,
        score_col=score_col,
        watch_excluded=watch6,
        gates={"goal": base_gate, "corner": base_gate, "card": base_gate},
    )
    if set(ref_picks["match_id"].tolist()) != set(got_base["match_id"].tolist()) or len(ref_picks) != len(got_base):
        raise AssertionError(
            f"{track} 统一门槛自检不一致：eval_benchmark={len(ref_picks)} vs custom={len(got_base)}"
        )

    lines: list[str] = [f"## {title}", ""]
    lines.extend(["### 1. 球 / 角 / 牌（含真盘 vs 推算盘）7 段边际分箱体检", ""])
    lines.extend(build_bin_rows(base_pool, score_col=score_col, watch_excluded=watch6, active=active, active_weeks=active_weeks))
    lines.append("")

    lines.extend(["### 2. 低自由度分品类门槛扫描（标准 15 列模板）", ""])
    table_rows: list[tuple[str, dict[str, Any]]] = []
    detail_notes: list[str] = []
    for label, gates, drop_dc in combos:
        picks = select_by_category_gates(
            base_pool,
            score_col=score_col,
            watch_excluded=watch6,
            gates=gates,
            drop_derived_corner=drop_dc,
        )
        is_base = label == combos[0][0]
        met = _report_metrics(picks, active_weeks, season_weeks, None if is_base else ref_picks)
        table_rows.append((label, met))
        detail_notes.append(
            f"- `{label}`：红线={met['guard_pass']}，三季实水 `{met['season_pnl_u']}`，相对本轨 V3.4 基准差异 `{met['diff_rbp']}`。"
        )
    lines.extend(_std15_table(table_rows))
    lines.append("")
    lines.extend(detail_notes)
    lines.append("")
    return lines


def main() -> None:
    v34.set_below_normal_priority()
    t0 = time.perf_counter()
    active = json.loads(ACTIVE_PATH.read_text(encoding="utf-8"))

    live_combos = [
        ("V3.4 临场基准（统一 1.82）", {"card": 1.82, "corner": 1.82, "goal": 1.82}, False),
        ("牌 1.82 / 角 1.75 / 球 1.82", {"card": 1.82, "corner": 1.75, "goal": 1.82}, False),
        ("牌 1.82 / 角 1.80 / 球 1.82", {"card": 1.82, "corner": 1.80, "goal": 1.82}, False),
        ("牌 1.82 / 角 1.85 / 球 1.82", {"card": 1.82, "corner": 1.85, "goal": 1.82}, False),
        ("牌 1.82 / 角 1.90 / 球 1.82", {"card": 1.82, "corner": 1.90, "goal": 1.82}, False),
        ("牌 1.82 / 角 1.95 / 球 1.82", {"card": 1.82, "corner": 1.95, "goal": 1.82}, False),
        ("牌 1.78 / 角 1.82 / 球 1.82", {"card": 1.78, "corner": 1.82, "goal": 1.82}, False),
        ("牌 1.80 / 角 1.82 / 球 1.82", {"card": 1.80, "corner": 1.82, "goal": 1.82}, False),
        ("牌 1.85 / 角 1.82 / 球 1.82", {"card": 1.85, "corner": 1.82, "goal": 1.82}, False),
        ("牌 1.82 / 角 1.82 / 球关停", {"card": 1.82, "corner": 1.82, "goal": 99.0}, False),
        ("牌 1.82 / 角 1.82 / 停推算角球", {"card": 1.82, "corner": 1.82, "goal": 1.82}, True),
    ]

    early_combos = [
        ("V3.4 早盘基准（统一 1.85）", {"card": 1.85, "corner": 1.85, "goal": 1.85}, False),
        ("牌 1.85 / 角 1.75 / 球 1.85", {"card": 1.85, "corner": 1.75, "goal": 1.85}, False),
        ("牌 1.85 / 角 1.80 / 球 1.85", {"card": 1.85, "corner": 1.80, "goal": 1.85}, False),
        ("牌 1.85 / 角 1.90 / 球 1.85", {"card": 1.85, "corner": 1.90, "goal": 1.85}, False),
        ("牌 1.85 / 角 1.95 / 球 1.85", {"card": 1.85, "corner": 1.95, "goal": 1.85}, False),
        ("牌 1.85 / 角 2.00 / 球 1.85", {"card": 1.85, "corner": 2.00, "goal": 1.85}, False),
        ("牌 1.80 / 角 1.85 / 球 1.85", {"card": 1.80, "corner": 1.85, "goal": 1.85}, False),
        ("牌 1.82 / 角 1.85 / 球 1.85", {"card": 1.82, "corner": 1.85, "goal": 1.85}, False),
        ("牌 1.90 / 角 1.85 / 球 1.85", {"card": 1.90, "corner": 1.85, "goal": 1.85}, False),
        ("牌 1.85 / 角 1.85 / 球关停", {"card": 1.85, "corner": 1.85, "goal": 99.0}, False),
        ("牌 1.85 / 角 1.85 / 停推算角球", {"card": 1.85, "corner": 1.85, "goal": 1.85}, True),
        ("牌 1.85 / 角 1.85 / 停推算角+停球", {"card": 1.85, "corner": 1.85, "goal": 99.0}, True),
    ]

    report_lines = [
        "# V3.4 双轨分品类门槛诊断与扫描报告（标准 15 列）",
        "",
        "- **基准配置**：临场 V3.4 = `F0_eq6 + 6 项观察名单 + zpen=0.15 @ 1.82`；早盘 V3.4 = `F1_tree75 + 6 项观察名单 + zpen=0.15 @ 1.85`。",
        "- **执行规则**：各候选先满足所属品类门槛，再按现役同序做同场最高分单选；统一门槛时已自检与 `eval_benchmark._select_variants` 逐单一致。",
        "",
    ]
    report_lines.extend(
        run_track_scan(
            "live_j1",
            "一、临场 V3.4（`F0_eq6 + zpen_0.15`，基准统一 `1.82`）",
            J1_OOF_DIR,
            J1_NAME,
            J1_DS,
            score_col="F0_eq6__z015",
            base_gate=1.82,
            combos=live_combos,
            active=active,
        )
    )
    report_lines.extend(
        run_track_scan(
            "early",
            "二、早盘 V3.4（`F1_tree75 + zpen_0.15`，基准统一 `1.85`）",
            EARLY_OOF_DIR,
            EARLY_NAME,
            EARLY_DS,
            score_col="F1_tree75__z015",
            base_gate=1.85,
            combos=early_combos,
            active=active,
        )
    )
    REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"[完成] 分品类门槛报告写入：{REPORT_PATH}，总耗时 {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
