"""V3.4 规范球队键 36 窗最终北极星终审 + 早盘 A 档 (z0.30) × V7 VIP 精确对账脚本。

只读复用已完成产物：
1. Codex 隔离产出的 36 窗规范键 OOF（raw_oof_canonical / J1_s008_seed42_canonical）vs 原 36 窗基准（J1_s008_seed42），
   同时输出全样本与严格公共 key 口径下的标准 15 列北极星表、新增/移除红黑走、等量 Top-K、9 切片与分季出单率漂移；
2. 零训练核验早盘 A 档单分（F1_tree75 + z0.30 + 停推算角）与临盘 V3.4（F0_eq6 + z0.15 @ 1.82）的 V7 纯双确认 VIP 精确指标。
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
EXP_DIR = Path(__file__).resolve().parent
NORTHSTAR_DIR = ROOT / "research/experiments/EXP-V34-NORTHSTAR-VERIFY"
for _p in (str(ROOT), str(ROOT / "code"), str(NORTHSTAR_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts import eval_benchmark as eb  # noqa: E402
import run_v34_northstar as v34  # noqa: E402
from eval_product_reselect_and_vip import (  # noqa: E402
    _consensus_vip_subset,
    _select_early,
    _weighted_portfolio_metrics,
    _whole_line_ratio,
)

CAN_OOF_DIR = EXP_DIR / "raw_oof_canonical"
CAN_NAME = "J1_s008_seed42_canonical"
CAN_DS = EXP_DIR / "outputs" / "big5_v32_dataset_canonical.parquet"

BASE_OOF_DIR = ROOT / "research/experiments/EXP-T3-J1-CLOSING-SIGMA/raw_oof"
BASE_NAME = "J1_s008_seed42"
BASE_DS = eb.J1_DS

OUT_MD = EXP_DIR / "final_audit_metrics.md"


def _eval_pair(
    base_df: pd.DataFrame,
    can_df: pd.DataFrame,
    active: dict[str, Any],
    watch: frozenset[str],
    *,
    score_col: str,
    gate: float,
    tag: str,
) -> list[str]:
    """输出单组（基准 vs 规范键）完整 15 列、Top-K、9 切片与分季漂移。"""
    aw_b, sw_b, _ = eb._week_context(base_df)
    aw_c, sw_c, _ = eb._week_context(can_df)

    p_base = eb._select_variants(base_df, active, [("b", score_col, watch)], score_min=gate, prepared=True)["b"]
    p_can = eb._select_variants(can_df, active, [("c", score_col, watch)], score_min=gate, prepared=True)["c"]
    k_dev = int(p_base["season"].astype(str).isin(eb.DEV_SEASONS).sum())
    k_ref = int(p_base["season"].astype(str).eq(eb.REFERENCE_SEASON).sum())
    p_can_tk = eb._select_variants(
        can_df,
        active,
        [("tk", score_col, watch)],
        score_min=-float("inf"),
        topk={"dev": k_dev, "ref": k_ref},
        prepared=True,
    )["tk"]

    m_base = eb._report_metrics(p_base, aw_b, sw_b, None)
    m_can = eb._report_metrics(p_can, aw_c, sw_c, p_base)
    m_tk = eb._report_metrics(p_can_tk, aw_c, sw_c, p_base)

    lines = [
        f"### {tag}（`{score_col} >= {gate:.2f}`）",
        "",
    ]
    lines.extend(eb._std15_table([
        ("原基准 J1_s008_seed42", m_base),
        ("规范键 J1_s008_seed42_canonical", m_can),
        (f"规范键等量 Top-K (Dev {k_dev} / 26-27 {k_ref})", m_tk),
    ]))
    lines.extend([
        "",
        f"- 规范键相对原基准红黑走差异：`{m_can['diff_rbp']}`；红线通过：`{m_can['guard_pass']}`。",
        f"- 等量 Top-K 相对原基准红黑走差异：`{m_tk['diff_rbp']}`；红线通过：`{m_tk['guard_pass']}`。",
        "",
        "#### 真盘 / 推算盘 9 切片（Dev 三季：规范键 vs 原基准）",
        "",
        "| 切片 | 基准单数 | 基准不败率 | 基准纯unit | 基准实水 | 规范键单数 | 规范键不败率 | 规范键纯unit | 规范键实水 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    s_base = {(r["origin"], r["mcat"]): r for r in eb.slice_report(p_base, aw_b, sw_b)}
    s_can = {(r["origin"], r["mcat"]): r for r in eb.slice_report(p_can, aw_c, sw_c)}
    for origin, mcat in s_base:
        mb = s_base[(origin, mcat)]
        mc = s_can[(origin, mcat)]
        lines.append(
            f"| {origin}/{mcat} | {mb['picks']} | {mb['unbeaten_rate']:.2f}% | {mb['pure_unit']:+.1f} | {mb['pnl_u']:+.2f}u | "
            f"{mc['picks']} | {mc['unbeaten_rate']:.2f}% | {mc['pure_unit']:+.1f} | {mc['pnl_u']:+.2f}u |"
        )
    drift_b = eb.season_drift(base_df, p_base, sw_b)["seasons"]
    drift_c = eb.season_drift(can_df, p_can, sw_c)["seasons"]
    lines.extend([
        "",
        "#### 分季出单率漂移",
        "",
        "| 赛季 | 基准出单/总场(出单率) | 规范键出单/总场(出单率) | 基准不败率 | 规范键不败率 | 基准纯unit | 规范键纯unit |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for s in (*eb.DEV_SEASONS, eb.REFERENCE_SEASON):
        db = drift_b.get(s, {})
        dc = drift_c.get(s, {})
        lines.append(
            f"| {s} | {db.get('picks', 0)}/{db.get('effective_matches_r5_plus', 0)} ({db.get('pick_rate_pct', 0.0):.2f}%) | "
            f"{dc.get('picks', 0)}/{dc.get('effective_matches_r5_plus', 0)} ({dc.get('pick_rate_pct', 0.0):.2f}%) | "
            f"{db.get('unbeaten_rate', 0.0):.2f}% | {dc.get('unbeaten_rate', 0.0):.2f}% | "
            f"{db.get('pure_unit', 0.0):+.1f} | {dc.get('pure_unit', 0.0):+.1f} |"
        )
    lines.append("")
    return lines


def main() -> int:
    t0 = time.perf_counter()
    v34.set_below_normal_priority()
    active = json.loads(eb.ACTIVE_PATH.read_text(encoding="utf-8-sig"))
    watch = frozenset(active.get("watchlist_only_markets") or [])
    min_hk = float(active.get("min_hk", 0.76))

    print("[0/3] 开始加载 36 窗规范键 OOF 与原基准 OOF", flush=True)
    oof_base = eb.replay_oof(BASE_OOF_DIR, BASE_NAME, BASE_DS, "live_j1")
    oof_can = eb.replay_oof(CAN_OOF_DIR, CAN_NAME, CAN_DS, "live_j1")

    r5_base = eb._r5_pool(oof_base, active)
    r5_can = eb._r5_pool(oof_can, active)
    pool_base = r5_base.loc[r5_base["hk_odds"].astype(float).ge(min_hk)].copy().reset_index(drop=True)
    pool_can = r5_can.loc[r5_can["hk_odds"].astype(float).ge(min_hk)].copy().reset_index(drop=True)

    kb = eb._bet_keys(pool_base)
    kc = eb._bet_keys(pool_can)
    common = set(kb) & set(kc)
    pool_base_common = pool_base.loc[kb.isin(common)].copy().reset_index(drop=True)
    pool_can_common = pool_can.loc[kc.isin(common)].copy().reset_index(drop=True)
    print(
        f"[1/3] 36 窗规范键/基准对齐完成（耗时 {time.perf_counter() - t0:.1f}s）："
        f"基准 {len(pool_base)} 行，规范键 {len(pool_can)} 行，严格公共 {len(pool_base_common)} 行",
        flush=True,
    )

    lines: list[str] = [
        "# V3.4 规范球队键 36 窗终审北极星对照 + 早盘 A 档 × V7 VIP 精确对账",
        "",
        f"- 样本规模：原基准 R5+港水合格池 `{len(pool_base)}` 行；规范键 `{len(pool_can)}` 行；严格公共 key 池 `{len(pool_base_common)}` 行（差值：规范键新增 `{len(set(kc) - set(kb))}` 行，原基准独有 `{len(set(kb) - set(kc))}` 行）。",
        "",
        "## 一、严格公共 Key 口径对照（排除底表新增行干扰）",
        "",
    ]
    lines.extend(_eval_pair(pool_base_common, pool_can_common, active, watch, score_col="score_zpen_030", gate=1.80, tag="1.1 现役口径 (zpen=0.30 @ 1.80)"))
    lines.extend(_eval_pair(pool_base_common, pool_can_common, active, watch, score_col="score_zpen_015", gate=1.82, tag="1.2 V3.4 新临盘基准 (zpen=0.15 @ 1.82)"))

    print(f"[2/3] 开始核验早盘 A 档 (z0.30) × 临盘 V3.4 (z0.15 @ 1.82) V7 纯双确认 VIP（累计 {time.perf_counter() - t0:.1f}s）", flush=True)
    live_oof, _ = v34.replay_track_all_bases("live_j1", eb.J1_OOF_DIR, eb.J1_NAME, eb.J1_DS)
    early_oof, _ = v34.replay_track_all_bases("early", eb.EARLY_OOF_DIR, eb.EARLY_NAME, eb.EARLY_DS)
    live_pool = eb._eligible_pool(live_oof, active)
    early_pool = eb._eligible_pool(early_oof, active)
    live_weeks, _, _ = eb._week_context(live_pool)

    live_v34 = eb._select_variants(live_pool, active, [("v34", "F0_eq6__z015", watch)], score_min=1.82, prepared=True)["v34"]
    base_port = _weighted_portfolio_metrics(live_v34, set(), vip_stake=1.5)

    vip_specs = [
        ("V7_原测 (early z0.15 >= 1.90)", "F1_tree75__z015", 1.90),
        ("V7_A档单分_1.85 (early z0.30 >= 1.85，即A档原单重合)", "F1_tree75__z030", 1.85),
        ("V7_A档单分_1.88 (early z0.30 >= 1.88)", "F1_tree75__z030", 1.88),
        ("V7_A档单分_1.90 (early z0.30 >= 1.90，单分无缝衔接)", "F1_tree75__z030", 1.90),
        ("V7_A档单分_1.92 (early z0.30 >= 1.92)", "F1_tree75__z030", 1.92),
    ]

    lines.extend([
        "## 三、早盘 A 档单分 (`F1_tree75 + z0.30 + 停推算角`) × 临盘 V3.4 (`F0_eq6 + z0.15 @ 1.82`) V7 VIP 精确对账",
        "",
        f"- 临盘 V3.4 纯 `1.0u` 基线：Dev 纯 `unit` `{base_port['dev']['pure_u']:+.1f}`（日级回撤 `{base_port['dev']['pure_dd']:.1f}`），实水 `{base_port['dev']['pnl_u']:+.2f}u`（日级回撤 `{base_port['dev']['pnl_dd']:.2f}u`）；26-27 纯 `unit` `{base_port['ref']['pure_u']:+.1f}`。",
        "",
        "| VIP 方案 | Dev单数(占临盘%) | 整盘占比 | 不败率 | 去走胜率 | 独立纯unit(回撤) | 连黑单/日 | 分季纯unit (23/24/25 \\| 26) | 1.5u叠加纯unit(增量/日回撤) | 1.5u叠加实水(日回撤) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    dev_live_n = int(live_v34["season"].astype(str).isin(eb.DEV_SEASONS).sum())
    for label, ecol, egate in vip_specs:
        ep = _select_early(early_pool, score_col=ecol, watch6=watch, gate=egate, drop_derived_corner=True)
        vip = _consensus_vip_subset(live_v34, ep, live_min=1.82, early_min=egate)
        v_dev = vip.loc[vip["season"].astype(str).isin(eb.DEV_SEASONS)]
        m_dev = eb.risk_metrics(v_dev, live_weeks)
        s_units = []
        for s in (*eb.DEV_SEASONS, eb.REFERENCE_SEASON):
            sub_s = vip.loc[vip["season"].astype(str).eq(s)]
            ms = eb.risk_metrics(sub_s, live_weeks)
            s_units.append(f"{ms['picks']}单/{ms['pure_unit']:+.1f}")
        s_str = f"{s_units[0]} / {s_units[1]} / {s_units[2]} \\| {s_units[3]}"
        port = _weighted_portfolio_metrics(live_v34, set(vip["match_id"].astype(np.int64)), vip_stake=1.5)
        d_pu = port["dev"]["pure_u"] - base_port["dev"]["pure_u"]
        ratio = (m_dev["picks"] / dev_live_n * 100.0) if dev_live_n else 0.0
        lines.append(
            f"| {label} | {m_dev['picks']} ({ratio:.1f}%) | {_whole_line_ratio(v_dev):.1f}% | "
            f"{m_dev['unbeaten_rate']:.2f}% | {m_dev['win_rate_no_push']:.2f}% | "
            f"{m_dev['pure_unit']:+.1f} ({m_dev['pure_unit_dd']:.1f}) | "
            f"{m_dev['max_losing_streak']}/{m_dev['max_losing_days']} | {s_str} | "
            f"{port['dev']['pure_u']:+.1f} ({d_pu:+.1f} / {port['dev']['pure_dd']:.1f}) | "
            f"{port['dev']['pnl_u']:+.2f}u ({port['dev']['pnl_dd']:.2f}u) |"
        )
    lines.append("")

    text = "\n".join(lines) + "\n"
    OUT_MD.write_text(text, encoding="utf-8")
    print(f"[3/3] 全部计算完成并落盘 {OUT_MD}（总耗时 {time.perf_counter() - t0:.1f}s）", flush=True)
    print("\n" + text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
