"""按最新产品口径（临盘纯 unit 优先、早盘不败率优先）重选最优 + 纯早临双筛 VIP 零训练复测。

只读复用现役 36 窗双 seed live_j1 与 early RawOOFStore，不训练、不改生产配置/主库/总榜。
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
    _max_drawdown,
    _pnl_values,
    _report_metrics,
    _select_variants,
    _std15_table,
    _week_context,
    risk_metrics,
    season_drift,
    slice_report,
)
import run_v34_northstar as v34  # noqa: E402
from scan_category_thresholds import select_by_category_gates  # noqa: E402

REPORT_PATH = HERE / "product_reselect_and_vip_report.md"


def _whole_line_ratio(frame: pd.DataFrame) -> float:
    """统计整数盘（如 2.0 / 3.0 / 4.0，易产生走水）占比，防范刷走水陷阱。"""
    if frame.empty or "line" not in frame.columns:
        return 0.0
    lines = pd.to_numeric(frame["line"], errors="coerce")
    valid = lines.dropna()
    if valid.empty:
        return 0.0
    is_whole = np.isclose(np.abs(valid - np.round(valid)), 0.0, atol=1e-6)
    return float(is_whole.mean() * 100.0)


def _season_breakdown_lines(label: str, picks: pd.DataFrame, r5_counts: dict[str, int], active_weeks: int) -> list[str]:
    """生成单方案分季拆账行（含纯 unit、纯 unit 日级回撤与不败率）。"""
    rows: list[str] = []
    dev_total = int(picks["season"].astype(str).isin(DEV_SEASONS).sum())
    for season in (*DEV_SEASONS, REFERENCE_SEASON):
        sub = picks.loc[picks["season"].astype(str).eq(season)]
        m = risk_metrics(sub, active_weeks)
        r5 = r5_counts.get(season, 0)
        rate = (m["picks"] / r5 * 100.0) if r5 else 0.0
        share = f"{(m['picks'] / dev_total * 100.0):.1f}%" if (season in DEV_SEASONS and dev_total) else "参考季"
        rows.append(
            f"| {label} | {season} | {m['picks']} | {share} | {rate:.2f}% | "
            f"{m['wins']}/{m['losses']}/{m['pushes']} | {m['unbeaten_rate']:.2f}% | "
            f"{m['win_rate_no_push']:.2f}% | {m['pure_unit']:+.3f} | {m['pure_unit_dd']:.3f} | "
            f"{m['pnl_u']:+.3f} | {m['max_dd_u']:.3f} | {m['max_losing_streak']} |"
        )
    return rows


def _weighted_portfolio_metrics(
    live_picks: pd.DataFrame,
    vip_match_ids: set[int],
    vip_stake: float = 1.5,
) -> dict[str, Any]:
    """计算包含式组合（普通单 1.0u + VIP 单升至 1.5u）的纯 unit 与实水双账日级指标。"""
    def _calc(sub: pd.DataFrame) -> dict[str, float]:
        if sub.empty:
            return {
                "stake_sum": 0.0,
                "pure_u": 0.0,
                "pure_dd": 0.0,
                "pnl_u": 0.0,
                "pnl_dd": 0.0,
                "roi_pct": 0.0,
                "pure_roi_pct": 0.0,
            }
        ordered = sub.sort_values(["kickoff_utc", "match_id", "market", "side_tag"], kind="mergesort")
        unit, pnl = _pnl_values(ordered)
        stake = np.where(ordered["match_id"].isin(vip_match_ids).to_numpy(dtype=bool), float(vip_stake), 1.0)
        w_unit = unit * stake
        w_pnl = pnl * stake
        daily = (
            pd.DataFrame({"sales_day": ordered["sales_day"].to_numpy(), "wu": w_unit, "wp": w_pnl})
            .groupby("sales_day", sort=True)
            .sum()
        )
        stake_sum = float(stake.sum())
        return {
            "stake_sum": stake_sum,
            "pure_u": float(w_unit.sum()),
            "pure_dd": _max_drawdown(daily["wu"].to_numpy(dtype=float)),
            "pnl_u": float(w_pnl.sum()),
            "pnl_dd": _max_drawdown(daily["wp"].to_numpy(dtype=float)),
            "roi_pct": float(w_pnl.sum() / stake_sum * 100.0) if stake_sum else 0.0,
            "pure_roi_pct": float(w_unit.sum() / stake_sum * 100.0) if stake_sum else 0.0,
        }

    dev = live_picks.loc[live_picks["season"].astype(str).isin(DEV_SEASONS)]
    ref = live_picks.loc[live_picks["season"].astype(str).eq(REFERENCE_SEASON)]
    return {"dev": _calc(dev), "ref": _calc(ref)}


def _consensus_vip_subset(
    live_picks: pd.DataFrame,
    early_picks: pd.DataFrame,
    *,
    live_min: float | None = None,
    early_min: float | None = None,
    avg_min: float | None = None,
) -> pd.DataFrame:
    """按严格同场 + 同市场 + 同方向筛选早临双确认 VIP（不改变临场原单属性）。"""
    e_cols = ["match_id", "market", "side_tag", "score", "line"]
    e_sub = early_picks[e_cols].rename(columns={"score": "early_score", "line": "early_line"})
    merged = live_picks.merge(e_sub, on=["match_id", "market", "side_tag"], how="inner")
    if live_min is not None:
        merged = merged.loc[pd.to_numeric(merged["score"], errors="coerce").ge(float(live_min))]
    if early_min is not None:
        merged = merged.loc[pd.to_numeric(merged["early_score"], errors="coerce").ge(float(early_min))]
    if avg_min is not None:
        avg = (pd.to_numeric(merged["score"], errors="coerce") + pd.to_numeric(merged["early_score"], errors="coerce")) * 0.5
        merged = merged.loc[avg.ge(float(avg_min))]
    return merged.copy()


def _select_early(
    pool: pd.DataFrame,
    *,
    score_col: str,
    watch6: frozenset[str],
    gate: float,
    drop_derived_corner: bool = False,
) -> pd.DataFrame:
    return select_by_category_gates(
        pool,
        score_col=score_col,
        watch_excluded=watch6,
        gates={"goal": gate, "corner": gate, "card": gate},
        drop_derived_corner=drop_derived_corner,
    )


def main() -> None:
    v34.set_below_normal_priority()
    t0 = time.perf_counter()
    active = json.loads(ACTIVE_PATH.read_text(encoding="utf-8"))
    watch6 = frozenset(active.get("watchlist_only_markets") or [])

    print("[0/3] 开始加载 live_j1 与 early 36 窗 OOF", flush=True)
    live_oof, _ = v34.replay_track_all_bases("live_j1", J1_OOF_DIR, J1_NAME, J1_DS)
    early_oof, _ = v34.replay_track_all_bases("early", EARLY_OOF_DIR, EARLY_NAME, EARLY_DS)
    print(f"[1/3] 双轨 OOF 重放完成（累计 {time.perf_counter() - t0:.1f}s）", flush=True)

    live_pool = _eligible_pool(live_oof, active)
    early_pool = _eligible_pool(early_oof, active)
    live_weeks, live_sweeks, _ = _week_context(live_pool)
    early_weeks, early_sweeks, _ = _week_context(early_pool)

    live_r5 = {
        s: int(live_oof.loc[live_oof["season"].astype(str).eq(s) & (pd.to_numeric(live_oof["round_no"], errors="coerce") >= 5), "match_id"].nunique())
        for s in (*DEV_SEASONS, REFERENCE_SEASON)
    }
    early_r5 = {
        s: int(early_oof.loc[early_oof["season"].astype(str).eq(s) & (pd.to_numeric(early_oof["round_no"], errors="coerce") >= 5), "match_id"].nunique())
        for s in (*DEV_SEASONS, REFERENCE_SEASON)
    }

    lines: list[str] = [
        "# V3.4 产品口径重选（临盘纯 unit 优先 / 早盘不败率优先）与纯早临双筛 VIP 复测报告",
        "",
        "- **产品新口径**：全维临盘对外只展示纯 `unit`（以纯 `unit` + 不败率/连黑/纯 `unit` 回撤为核心）；早盘稳选只看命中率/不败率与稳健度；VIP 彻底去掉旧 `H0+F2` 概率头，仅测试纯「早盘 + 临场同场同盘同向双确认」。",
        "- **防过拟合边界**：所有排序均基于 Dev 三季（`2023-24 / 2024-25 / 2025-26`），`2026-27` 仅列最右开放参考。",
        "",
    ]

    # ========== 一、临盘纯 unit 口径平滑邻域核验 ==========
    lines.extend(["## 一、全维临盘（`live_j1`）：纯 `unit` + 准/稳口径邻域核验", ""])
    live_base_ref = _select_variants(
        live_pool, active, [("ref", "F0_eq6__z030", watch6)], score_min=1.80, prepared=True
    )["ref"]
    live_specs = [
        ("F0_eq6 + zpen_0.30 @ 1.80（现役）", "F0_eq6__z030", 1.80),
        ("F0_eq6 + zpen_0.15 @ 1.78", "F0_eq6__z015", 1.78),
        ("F0_eq6 + zpen_0.15 @ 1.80", "F0_eq6__z015", 1.80),
        ("F0_eq6 + zpen_0.15 @ 1.81", "F0_eq6__z015", 1.81),
        ("F0_eq6 + zpen_0.15 @ 1.82（V3.4 主推）", "F0_eq6__z015", 1.82),
        ("F0_eq6 + zpen_0.15 @ 1.83", "F0_eq6__z015", 1.83),
        ("F0_eq6 + zpen_0.15 @ 1.84", "F0_eq6__z015", 1.84),
        ("F0_eq6 + zpen_0.15 @ 1.85", "F0_eq6__z015", 1.85),
        ("F2_drop_Lfh + zpen_0.15 @ 1.80（冲量对照）", "F2_drop_Lfh__z015", 1.80),
        ("F2_drop_Lfh + zpen_0.15 @ 1.82（对照）", "F2_drop_Lfh__z015", 1.82),
    ]
    live_table: list[tuple[str, dict[str, Any]]] = []
    live_picks_map: dict[str, pd.DataFrame] = {}
    for idx, (label, col, gate) in enumerate(live_specs):
        p = _select_variants(live_pool, active, [("x", col, watch6)], score_min=gate, prepared=True)["x"]
        live_picks_map[label] = p
        met = _report_metrics(p, live_weeks, live_sweeks, None if idx == 0 else live_base_ref)
        live_table.append((label, met))
    lines.extend(_std15_table(live_table))
    lines.append("")

    # ========== 二、早盘稳选：不败率 / 命中率优先全景筛选 ==========
    lines.extend(["## 二、早盘稳选（`early 19:00`）：不败率 / 命中率优先全景筛选", ""])
    early_base_ref = _select_early(early_pool, score_col="F0_eq6__z030", watch6=watch6, gate=1.80, drop_derived_corner=False)
    early_specs = [
        ("F0_eq6 + z0.30 @ 1.80（现役）", "F0_eq6__z030", 1.80, False),
        ("F1_tree75 + z0.15 @ 1.85（原 V3.4）", "F1_tree75__z015", 1.85, False),
        ("F1_tree75 + z0.15 @ 1.90（统一提门槛）", "F1_tree75__z015", 1.90, False),
        ("F1_tree75 + z0.30 @ 1.90（强扣+提门槛）", "F1_tree75__z030", 1.90, False),
        ("F1_tree75 + z0.15 @ 1.95（更严门槛）", "F1_tree75__z015", 1.95, False),
        ("F1_tree75 + z0.15 @ 1.80 + 停推算角", "F1_tree75__z015", 1.80, True),
        ("F1_tree75 + z0.15 @ 1.85 + 停推算角", "F1_tree75__z015", 1.85, True),
        ("F1_tree75 + z0.30 @ 1.85 + 停推算角", "F1_tree75__z030", 1.85, True),
        ("F1_tree75 + z0.15 @ 1.90 + 停推算角", "F1_tree75__z015", 1.90, True),
        ("F1_tree75 + z0.30 @ 1.90 + 停推算角", "F1_tree75__z030", 1.90, True),
        ("F1_tree75 + z0.15 @ 1.95 + 停推算角", "F1_tree75__z015", 1.95, True),
    ]
    early_table: list[tuple[str, dict[str, Any]]] = []
    early_picks_map: dict[str, pd.DataFrame] = {}
    early_notes: list[str] = []
    for idx, (label, col, gate, drop_dc) in enumerate(early_specs):
        p = _select_early(early_pool, score_col=col, watch6=watch6, gate=gate, drop_derived_corner=drop_dc)
        early_picks_map[label] = p
        met = _report_metrics(p, early_weeks, early_sweeks, None if idx == 0 else early_base_ref)
        early_table.append((label, met))
        early_notes.append(f"- `{label}`：红线={met['guard_pass']}，相对现役差异 `{met['diff_rbp']}`，整盘占比 `{_whole_line_ratio(p.loc[p['season'].astype(str).isin(DEV_SEASONS)]):.1f}%`。")
    lines.extend(_std15_table(early_table))
    lines.append("")
    lines.extend(early_notes)
    lines.append("")

    # 早盘核心候选分季拆账（检查是否每季都稳）
    lines.extend([
        "### 早盘核心候选分季拆账（含纯 unit 与纯 unit 回撤）",
        "",
        "| 方案 | 赛季 | 注数 | 占 Dev 比 | 出单率 | 红/黑/走 | 不败率 | 去走胜率 | 纯 unit | 纯 u 回撤 | 实水 PnL | 实水回撤 | 连黑 |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for key in (
        "F0_eq6 + z0.30 @ 1.80（现役）",
        "F1_tree75 + z0.15 @ 1.85（原 V3.4）",
        "F1_tree75 + z0.15 @ 1.90（统一提门槛）",
        "F1_tree75 + z0.15 @ 1.85 + 停推算角",
        "F1_tree75 + z0.15 @ 1.90 + 停推算角",
        "F1_tree75 + z0.30 @ 1.90 + 停推算角",
    ):
        lines.extend(_season_breakdown_lines(key, early_picks_map[key], early_r5, early_weeks))
    lines.append("")

    # 补充早盘「停推算角」真盘/推盘 9 切片校验
    lines.extend([
        "### 早盘 `F1_tree75 + z0.15 @ 1.85 + 停推算角` 真盘/推盘 9 切片（Dev 三季）",
        "",
        "| 来源 | 品类 | 注数 | 红/黑/走 | 不败率 | 去走胜率 | 纯 unit | 纯 u 回撤 | 实水 PnL | ROI |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    dc_picks = early_picks_map["F1_tree75 + z0.15 @ 1.85 + 停推算角"]
    dc_dev = dc_picks.loc[dc_picks["season"].astype(str).isin(DEV_SEASONS)]
    for orig_lbl, orig_mask in (
        ("observed", ~dc_dev["price_origin"].eq("model_derived")),
        ("derived", dc_dev["price_origin"].eq("model_derived")),
        ("all", pd.Series(True, index=dc_dev.index)),
    ):
        for cat in ("goal", "corner", "card"):
            sub = dc_dev.loc[orig_mask & dc_dev["mcat"].eq(cat)]
            m = risk_metrics(sub, early_weeks)
            lines.append(
                f"| {orig_lbl} | {cat} | {m['picks']} | {m['wins']}/{m['losses']}/{m['pushes']} | "
                f"{m['unbeaten_rate']:.2f}% | {m['win_rate_no_push']:.2f}% | {m['pure_unit']:+.3f} | "
                f"{m['pure_unit_dd']:.3f} | {m['pnl_u']:+.3f} | {m['roi_pct']:+.2f}% |"
            )
    lines.append("")
    print(f"[2/3] 临盘邻域与早盘高准筛选完成（累计 {time.perf_counter() - t0:.1f}s）", flush=True)

    # ========== 三、纯早盘+临场双确认 VIP 复测（零 H0+F2 概率头） ==========
    lines.extend([
        "## 三、纯「早盘 + 临场双确认」VIP 复测（完全去除旧 `H0+F2` 概率头）",
        "",
        "- **匹配规则**：同一场比赛（`match_id`）+ 同一玩法（`market`）+ 同一方向（`side_tag`）在早盘正式单与临场正式单同时命中；VIP 按**包含式规则**叠加到全量临盘（普通单 `1.0u`、VIP 命中单升 `1.5u`）。",
        "",
    ])

    live_prod = live_picks_map["F0_eq6 + zpen_0.30 @ 1.80（现役）"]
    live_v34 = live_picks_map["F0_eq6 + zpen_0.15 @ 1.82（V3.4 主推）"]
    early_prod = early_picks_map["F0_eq6 + z0.30 @ 1.80（现役）"]
    early_v34_185 = early_picks_map["F1_tree75 + z0.15 @ 1.85（原 V3.4）"]
    early_v34_185_nodc = early_picks_map["F1_tree75 + z0.15 @ 1.85 + 停推算角"]
    early_v34_190_nodc = early_picks_map["F1_tree75 + z0.15 @ 1.90 + 停推算角"]
    early_v34_180_nodc = early_picks_map["F1_tree75 + z0.15 @ 1.80 + 停推算角"]

    vip_cases = [
        ("V0 现役双轨双确（早 F0@1.80 ∩ 临 F0@1.80）", live_prod, early_prod, None, None, None),
        ("V1 原V3.4双确（早 F1@1.85 ∩ 临 F0@1.82）", live_v34, early_v34_185, None, None, None),
        ("V2 原V3.4双确+临>=1.90", live_v34, early_v34_185, 1.90, None, None),
        ("V3 原V3.4双确+双>=1.90", live_v34, early_v34_185, 1.90, 1.90, None),
        ("V4 原V3.4双确+均分>=2.00", live_v34, early_v34_185, None, None, 2.00),
        ("V5 新早盘停推算角@1.85 ∩ 临@1.82", live_v34, early_v34_185_nodc, None, None, None),
        ("V6 新早盘停推算角@1.85 ∩ 临>=1.90", live_v34, early_v34_185_nodc, 1.90, None, None),
        ("V7 新早盘停推算角@1.90 ∩ 临@1.82", live_v34, early_v34_190_nodc, None, None, None),
        ("V8 新早盘停推算角@1.90 ∩ 临>=1.90", live_v34, early_v34_190_nodc, 1.90, None, None),
        ("V9 新早盘停推算角@1.85 ∩ 临均分>=2.00", live_v34, early_v34_185_nodc, None, None, 2.00),
        ("V10 新早盘停推算角@1.80 ∩ 临@1.82（略宽早盘）", live_v34, early_v34_180_nodc, None, None, None),
    ]

    lines.extend([
        "### 1. VIP 独立子池体检（验证准度、整盘比例与四季全正）",
        "",
        "| VIP 方案 | Dev 注数 | 占临盘 | 周均 | 整盘占比 | 球 / 角 / 牌 | 不败率 | 去走胜率 | 纯 unit | 纯 u 回撤 | 实水 PnL | 实水 ROI | 连黑/连亏日 | Dev 三季纯 unit (23/24/25) | 26-27 注数 / 纯 u | 四季全正 |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |",
    ])

    overlay_rows: list[str] = []
    # 先加两条 1.0u 基线到叠加表
    base_prod_1u = _weighted_portfolio_metrics(live_prod, set(), vip_stake=1.0)
    base_v34_1u = _weighted_portfolio_metrics(live_v34, set(), vip_stake=1.0)
    overlay_rows.append(
        f"| 【基线】现役临盘全量 1.0u（无 VIP） | 0 | {base_prod_1u['dev']['stake_sum']:.1f} | "
        f"{base_prod_1u['dev']['pure_u']:+.3f} | +0.000 | {base_prod_1u['dev']['pure_dd']:.3f} | "
        f"{base_prod_1u['dev']['pnl_u']:+.3f} | +0.000 | {base_prod_1u['dev']['pnl_dd']:.3f} | "
        f"{base_prod_1u['dev']['roi_pct']:+.2f}% | {base_prod_1u['ref']['pure_u']:+.3f} |"
    )
    overlay_rows.append(
        f"| 【基线】V3.4 临盘全量 1.0u（无 VIP） | 0 | {base_v34_1u['dev']['stake_sum']:.1f} | "
        f"{base_v34_1u['dev']['pure_u']:+.3f} | +0.000 | {base_v34_1u['dev']['pure_dd']:.3f} | "
        f"{base_v34_1u['dev']['pnl_u']:+.3f} | +0.000 | {base_v34_1u['dev']['pnl_dd']:.3f} | "
        f"{base_v34_1u['dev']['roi_pct']:+.2f}% | {base_v34_1u['ref']['pure_u']:+.3f} |"
    )

    vip_detail_seasons: list[str] = []
    for label, lp, ep, lmin, emin, amin in vip_cases:
        vip = _consensus_vip_subset(lp, ep, live_min=lmin, early_min=emin, avg_min=amin)
        vip_dev = vip.loc[vip["season"].astype(str).isin(DEV_SEASONS)]
        vip_ref = vip.loc[vip["season"].astype(str).eq(REFERENCE_SEASON)]
        lp_dev_n = int(lp["season"].astype(str).isin(DEV_SEASONS).sum())

        m = risk_metrics(vip_dev, live_weeks)
        mr = risk_metrics(vip_ref, live_weeks)
        whole_pct = _whole_line_ratio(vip_dev)
        share_pct = (m["picks"] / lp_dev_n * 100.0) if lp_dev_n else 0.0

        s_pure = []
        s_pnl = []
        for s in DEV_SEASONS:
            sm = risk_metrics(vip.loc[vip["season"].astype(str).eq(s)], live_weeks)
            s_pure.append(sm["pure_unit"])
            s_pnl.append(sm["pnl_u"])
        all4_pure = all(v > 0 for v in (*s_pure, mr["pure_unit"]))
        all4_pnl = all(v > 0 for v in (*s_pnl, mr["pnl_u"]))
        all4_txt = f"纯u:{'是' if all4_pure else '否'} / 实水:{'是' if all4_pnl else '否'}"

        lines.append(
            f"| {label} | {m['picks']} | {share_pct:.1f}% | {m['weekly_picks']:.2f} | {whole_pct:.1f}% | "
            f"{m['mcat_mix']} | {m['unbeaten_rate']:.2f}% | {m['win_rate_no_push']:.2f}% | "
            f"{m['pure_unit']:+.3f} | {m['pure_unit_dd']:.3f} | {m['pnl_u']:+.3f} | {m['roi_pct']:+.2f}% | "
            f"{m['max_losing_streak']} / {m['max_losing_days']} | "
            f"{s_pure[0]:+.1f} / {s_pure[1]:+.1f} / {s_pure[2]:+.1f} | "
            f"{mr['picks']} / {mr['pure_unit']:+.1f} | {all4_txt} |"
        )

        # 包含式 1.5u 组合评估
        vip_ids = set(int(x) for x in vip["match_id"].tolist())
        port = _weighted_portfolio_metrics(lp, vip_ids, vip_stake=1.5)
        ref_base = base_prod_1u if lp is live_prod else base_v34_1u
        du = port["dev"]["pure_u"] - ref_base["dev"]["pure_u"]
        dp = port["dev"]["pnl_u"] - ref_base["dev"]["pnl_u"]
        overlay_rows.append(
            f"| {label}（1.5u） | {m['picks']} | {port['dev']['stake_sum']:.1f} | "
            f"{port['dev']['pure_u']:+.3f} | {du:+.3f} | {port['dev']['pure_dd']:.3f} | "
            f"{port['dev']['pnl_u']:+.3f} | {dp:+.3f} | {port['dev']['pnl_dd']:.3f} | "
            f"{port['dev']['roi_pct']:+.2f}% | {port['ref']['pure_u']:+.3f} |"
        )

        if label in (
            "V1 原V3.4双确（早 F1@1.85 ∩ 临 F0@1.82）",
            "V5 新早盘停推算角@1.85 ∩ 临@1.82",
            "V7 新早盘停推算角@1.90 ∩ 临@1.82",
            "V8 新早盘停推算角@1.90 ∩ 临>=1.90",
        ):
            vip_detail_seasons.extend(_season_breakdown_lines(label, vip, live_r5, live_weeks))

    lines.extend([
        "",
        "### 2. 包含式仓位叠加效果（普通单 `1.0u` + VIP 命中单升至 `1.5u`，全量组合视角）",
        "",
        "| 组合方案 | VIP Dev 注数 | 总投注 u | 加权纯 unit | 纯 u 增量 | 加权纯 u 日回撤 | 加权实水 PnL | 实水增量 | 加权实水日回撤 | 加权 ROI | 26-27 加权纯 u |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *overlay_rows,
        "",
        "### 3. 核心 VIP 候选分季明细",
        "",
        "| VIP 方案 | 赛季 | 注数 | 占 Dev 比 | 出单率 | 红/黑/走 | 不败率 | 去走胜率 | 纯 unit | 纯 u 回撤 | 实水 PnL | 实水回撤 | 连黑 |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *vip_detail_seasons,
        "",
    ])

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"[3/3] 报告写入完成：{REPORT_PATH}，总耗时 {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
