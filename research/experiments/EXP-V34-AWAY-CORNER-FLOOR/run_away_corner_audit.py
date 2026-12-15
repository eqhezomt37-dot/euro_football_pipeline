"""EXP-V34-AWAY-CORNER-FLOOR：临场客队角球*空场补漏（>= 1.55）只读零训练完整复核与归档脚本。

复用现役 live_j1（原生 J1 σ=0.008 双 seed 36 窗 OOF），输出：
1. 全档位扫描（1.50 / 1.55 / 1.60 / 1.65 / 1.70 / 1.75 / 1.82）标准 15 列总表；
2. 相对 B0 空场新增池 N 独立拆账（核验 0 抢占 B0 原单）与反事实对照（仅全场客角 / 仅半场客角 / 误放宽半场主角）；
3. 分季明细、球/角/牌与真/推 9 切片、跨季出单率漂移；
4. 客队角球* 无条件盲打（大/小）逐季偏差检验与玩法内 Spearman Rank IC。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent
for _p in (ROOT, ROOT / "code", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_benchmark as eb  # noqa: E402

DEV_SEASONS = ("2023-24", "2024-25", "2025-26")
REF_SEASON = "2026-27"
SCORE_COL = "score_zpen_015"
THRESH_SCAN = (1.50, 1.55, 1.60, 1.65, 1.70, 1.75, 1.82)


def _season_shares(df_dev: pd.DataFrame) -> str:
    n = max(1, len(df_dev))
    return "/".join(f"{df_dev['season'].eq(s).sum() / n * 100:.1f}%" for s in DEV_SEASONS)


def _fmt_15_row(label: str, md: dict[str, Any], mr: dict[str, Any], shares: str) -> str:
    return (
        f"| {label} | {md['picks']} | {md['weekly_picks']:.2f} | {shares} | {md['mcat_mix']} | "
        f"{md['unbeaten_rate']:.2f}% | {md['win_rate_no_push']:.2f}% | {md['pure_unit']:+.1f} | "
        f"{md['pure_unit_dd']:.1f} | {md['pnl_u']:+.2f}u | {md['max_dd_u']:.2f}u | {md['roi_pct']:+.2f}% | "
        f"{md['max_losing_streak']} | {md['max_losing_days']} (实水 {md['water_max_losing_days']}) | "
        f"{mr['pure_unit']:+.1f} ({mr['picks']}单 {mr['unbeaten_rate']:.1f}%) |"
    )


def _select_with_floor(
    base: pd.DataFrame,
    active: dict[str, Any],
    watch: frozenset[str],
    market_floors: dict[str, float] | None,
) -> pd.DataFrame:
    """使用与 eval_benchmark 生产同源入口按指定玩法补漏门槛重放选单。"""
    return eb._select_variants(
        base,
        active,
        [("arm", SCORE_COL, watch)],
        score_min=1.82,
        prepared=True,
        market_regular_thresholds=market_floors,
    )["arm"]


def _diff_frames(base_df: pd.DataFrame, cand_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """返回相对 base_df 的新增子集与移除子集（按 match_id+market_key+side_tag+line 精确匹配）。"""
    bk = set(eb._bet_keys(base_df)) if not base_df.empty else set()
    ck = set(eb._bet_keys(cand_df)) if not cand_df.empty else set()
    added = cand_df.loc[~eb._bet_keys(cand_df).isin(bk)].copy() if not cand_df.empty else cand_df.iloc[0:0].copy()
    dropped = base_df.loc[~eb._bet_keys(base_df).isin(ck)].copy() if not base_df.empty else base_df.iloc[0:0].copy()
    return added, dropped


def _blind_and_ic_stats(base: pd.DataFrame) -> list[dict[str, Any]]:
    """计算目标单队角球* 玩法的无条件盲打（大/小）与模型排序 Spearman Rank IC。"""
    rows: list[dict[str, Any]] = []
    targets = ("全场客队角球*", "半场客队角球*", "半场主队角球*")
    for mkt in targets:
        sub = base.loc[base["market"].eq(mkt) & base["unit"].notna()].copy()
        for span_name, seasons in (("Dev (23-26)", DEV_SEASONS), ("2026-27", (REF_SEASON,))):
            s_df = sub.loc[sub["season"].isin(seasons)]
            ic_val = float(spearmanr(s_df[SCORE_COL], s_df["unit"]).statistic) if len(s_df) >= 10 else float("nan")
            for side in ("over", "under"):
                sd = s_df.loc[s_df["side_tag"].eq(side)]
                m = eb.risk_metrics(sd, active_weeks=1)
                rows.append({
                    "market": mkt,
                    "span": span_name,
                    "side": side,
                    "n": m["picks"],
                    "unbeaten_rate": m["unbeaten_rate"],
                    "win_rate_no_push": m["win_rate_no_push"],
                    "mean_unit": round(float(sd["unit"].mean()), 4) if len(sd) else 0.0,
                    "roi_pct": m["roi_pct"],
                    "rank_ic": round(ic_val, 4) if np.isfinite(ic_val) else None,
                })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    active = json.loads(eb.ACTIVE_PATH.read_text(encoding="utf-8"))
    watch = frozenset(active.get("watchlist_only_markets") or [])

    oof = eb.replay_oof(eb.J1_OOF_DIR, eb.J1_NAME, eb.J1_DS, "live_j1")
    base = eb._eligible_pool(oof, active)
    dev_weeks, season_weeks, _ = eb._week_context(base)
    ref_weeks = max(1, int(season_weeks.get(REF_SEASON, 1)))

    # 1. 全档位扫描 + 反事实对照
    arm_configs: list[tuple[str, dict[str, float] | None]] = [
        (f"客角* >= {thr:.2f}" if thr < 1.82 else "B0 基准 (>= 1.82 无补漏)",
         None if thr >= 1.82 else {"全场客队角球*": thr, "半场客队角球*": thr})
        for thr in THRESH_SCAN
    ]
    arm_configs += [
        ("仅 全场客队角球* >= 1.55", {"全场客队角球*": 1.55}),
        ("仅 半场客队角球* >= 1.55", {"半场客队角球*": 1.55}),
        ("反事实：再加 半场主队角球* >= 1.55", {"全场客队角球*": 1.55, "半场客队角球*": 1.55, "半场主队角球*": 1.55}),
    ]

    picks_map: dict[str, pd.DataFrame] = {}
    for label, cfg in arm_configs:
        picks_map[label] = _select_with_floor(base, active, watch, cfg)

    b0_label = "B0 基准 (>= 1.82 无补漏)"
    p155_label = "客角* >= 1.55"
    b0_df = picks_map[b0_label]
    b0_dev = b0_df.loc[b0_df["season"].isin(DEV_SEASONS)]
    b0_ref = b0_df.loc[b0_df["season"].eq(REF_SEASON)]

    summary: dict[str, Any] = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "track": "live_j1",
        "score_col": SCORE_COL,
        "arms": {},
    }

    lines: list[str] = [
        "# EXP-V34-AWAY-CORNER-FLOOR：临场客队角球`* >= 1.55` 空场补漏独立复核归档",
        "",
        "- **评测基线**：现役 `live_j1`（原生硬终盘 `J1 σ=0.008` 双 seed 36 窗 OOF，`F0_eq6 + zpen=0.15 @ 1.82 + watchlist_6 + hk >= 0.76 + R5+ + 同场 Top-1`），纯只读零训练重放。",
        "- **补漏机制**：`split_daily_tiers` 仅对同场无常规 `>= 1.82` 达标单的空场启用玩法特例门槛，不抢占任何原 `>= 1.82` 正式单，不影响早盘轨道。",
        "- **汇报顺序**：① 准（不败率 / 去走胜率 / 红黑走）→ ② 稳（最长连黑单 / 纯 `unit` 连亏日 / 日级回撤）→ ③ 纯 `unit` 与实盘港水护栏。",
        "",
        "## 一、全档位扫描与反事实对照（标准 15 列，1u 平注）",
        "",
        "| 方案 / 版本 | 注数 | 周均单数 | 各季出单占比 (23/24/25) | 球 / 角 / 牌占比 | 不败率 | 去走胜率 | 纯 unit | 纯 unit 回撤 | 实水 PnL | 实水回撤 | 实际 ROI | 最长连黑单 | 最长连亏日（纯 unit） | 2026-27 纯 unit |",
        "| :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]

    for label, _ in arm_configs:
        pk = picks_map[label]
        pk_d = pk.loc[pk["season"].isin(DEV_SEASONS)]
        pk_r = pk.loc[pk["season"].eq(REF_SEASON)]
        md = eb.risk_metrics(pk_d, active_weeks=dev_weeks)
        mr = eb.risk_metrics(pk_r, active_weeks=ref_weeks)
        lines.append(_fmt_15_row(label, md, mr, _season_shares(pk_d)))

        add_d, drop_d = _diff_frames(b0_dev, pk_d)
        add_r, drop_r = _diff_frames(b0_ref, pk_r)
        summary["arms"][label] = {
            "dev": md,
            "ref": mr,
            "added_dev": eb.risk_metrics(add_d, active_weeks=dev_weeks),
            "dropped_dev_n": len(drop_d),
            "added_ref": eb.risk_metrics(add_r, active_weeks=ref_weeks),
            "dropped_ref_n": len(drop_r),
        }

    # 二、相对 B0 空场新增池 N 独立拆账
    lines += [
        "",
        "## 二、相对 B0 空场新增池 `N` 独立拆账（核验 0 抢占原单）",
        "",
        "| 方案 | Dev 移除原单 | Dev 新增 `N`（红/黑/走） | `N` 不败率 | `N` 去走胜率 | `N` 纯 unit | `N` 实水 PnL / ROI | 26/27 新增 `N`（红/黑/走 / 不败 / 纯u / 实水） |",
        "| :--- | ---: | :--- | ---: | ---: | ---: | :--- | :--- |",
    ]
    for label, _ in arm_configs:
        if label == b0_label:
            continue
        info = summary["arms"][label]
        ad = info["added_dev"]
        ar = info["added_ref"]
        lines.append(
            f"| {label} | {info['dropped_dev_n']} | {ad['picks']} ({ad['wins']}/{ad['losses']}/{ad['pushes']}) | "
            f"{ad['unbeaten_rate']:.2f}% | {ad['win_rate_no_push']:.2f}% | {ad['pure_unit']:+.1f} | "
            f"{ad['pnl_u']:+.2f}u ({ad['roi_pct']:+.2f}%) | "
            f"{ar['picks']} ({ar['wins']}/{ar['losses']}/{ar['pushes']} / {ar['unbeaten_rate']:.1f}% / {ar['pure_unit']:+.1f} / {ar['pnl_u']:+.2f}u) |"
        )

    # 三、客角* >= 1.55 新增池按玩法与方向拆解 + 严格等量 Top-K 对照
    p155 = picks_map[p155_label]
    p155_dev = p155.loc[p155["season"].isin(DEV_SEASONS)]
    p155_ref = p155.loc[p155["season"].eq(REF_SEASON)]
    add155_dev, _ = _diff_frames(b0_dev, p155_dev)
    add155_ref, _ = _diff_frames(b0_ref, p155_ref)

    lines += [
        "",
        "## 三、`客角* >= 1.55` 新增池按玩法 / 方向拆解与严格等量 Top-K 对照",
        "",
        "### 3.1 新增池内部结构（Dev 3 季 / 2026-27）",
        "",
        "| 区间 | 玩法 | 方向 | 注数 | 红/黑/走 | 不败率 | 去走胜率 | 纯 unit | 实水 PnL | 实水 ROI |",
        "| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for span_name, df_add in (("Dev (23-26)", add155_dev), ("2026-27", add155_ref)):
        for mkt in ("全场客队角球*", "半场客队角球*"):
            for side in ("all", "over", "under"):
                sub = df_add.loc[df_add["market"].eq(mkt)]
                if side != "all":
                    sub = sub.loc[sub["side_tag"].eq(side)]
                if sub.empty:
                    continue
                m = eb.risk_metrics(sub, active_weeks=1)
                lines.append(
                    f"| {span_name} | {mkt} | {side} | {m['picks']} | {m['wins']}/{m['losses']}/{m['pushes']} | "
                    f"{m['unbeaten_rate']:.2f}% | {m['win_rate_no_push']:.2f}% | {m['pure_unit']:+.1f} | "
                    f"{m['pnl_u']:+.2f}u | {m['roi_pct']:+.2f}% |"
                )

    # 严格等量 Top-K 对照（锁定 1.55 相同注数：Dev K=len(p155_dev), 26/27 K=len(p155_ref)）
    k_dev, k_ref = len(p155_dev), len(p155_ref)
    clean_pool = base.loc[~base["market"].isin(watch)].copy()
    topk_dev = (
        clean_pool.loc[clean_pool["season"].isin(DEV_SEASONS)]
        .sort_values([SCORE_COL, "pair_id"], ascending=[False, True], kind="mergesort")
        .drop_duplicates("match_id")
        .head(k_dev)
    )
    topk_ref = (
        clean_pool.loc[clean_pool["season"].eq(REF_SEASON)]
        .sort_values([SCORE_COL, "pair_id"], ascending=[False, True], kind="mergesort")
        .drop_duplicates("match_id")
        .head(k_ref)
    )
    m_tk_d = eb.risk_metrics(topk_dev, active_weeks=dev_weeks)
    m_tk_r = eb.risk_metrics(topk_ref, active_weeks=ref_weeks)
    m_155_d = summary["arms"][p155_label]["dev"]
    m_155_r = summary["arms"][p155_label]["ref"]
    lines += [
        "",
        f"### 3.2 严格等量 Top-K 对照（锁定 Dev K={k_dev} / 26-27 K={k_ref}，均不含观察名单 6 项）",
        "",
        "| 方案 / 版本 | 注数 | 周均单数 | 各季出单占比 (23/24/25) | 球 / 角 / 牌占比 | 不败率 | 去走胜率 | 纯 unit | 纯 unit 回撤 | 实水 PnL | 实水回撤 | 实际 ROI | 最长连黑单 | 最长连亏日（纯 unit） | 2026-27 纯 unit |",
        "| :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
        _fmt_15_row(f"B0 原分等量 Top-{k_dev}", m_tk_d, m_tk_r, _season_shares(topk_dev)),
        _fmt_15_row(p155_label, m_155_d, m_155_r, _season_shares(p155_dev)),
    ]

    # 四、分季明细与跨季出单率漂移
    lines += [
        "",
        "## 四、分季逐年明细与跨季出单率漂移（`B0` vs `1.50` vs `1.55` vs `1.60`）",
        "",
        "| 方案 | 赛季 | 注数 | 红/黑/走 | 不败率 | 去走胜率 | 纯 unit | 纯回撤 | 实水 PnL | 实水 ROI | 连黑 | 纯连亏日 |",
        "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label in (b0_label, "客角* >= 1.50", p155_label, "客角* >= 1.60"):
        pk = picks_map[label]
        for s in (*DEV_SEASONS, REF_SEASON):
            ms = eb.risk_metrics(pk.loc[pk["season"].eq(s)], active_weeks=max(1, int(season_weeks.get(s, 1))))
            lines.append(
                f"| {label} | {s} | {ms['picks']} | {ms['wins']}/{ms['losses']}/{ms['pushes']} | "
                f"{ms['unbeaten_rate']:.2f}% | {ms['win_rate_no_push']:.2f}% | {ms['pure_unit']:+.1f} | "
                f"{ms['pure_unit_dd']:.1f} | {ms['pnl_u']:+.2f}u | {ms['roi_pct']:+.2f}% | "
                f"{ms['max_losing_streak']} | {ms['max_losing_days']} |"
            )

    lines += ["", "### 4.1 新增池 `N`（`>= 1.55`）逐季独立成色", ""]
    lines += [
        "| 赛季 | 新增注数 | 红/黑/走 | 不败率 | 去走胜率 | 纯 unit | 实水 PnL | 实水 ROI |",
        "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    add155_all, _ = _diff_frames(b0_df, p155)
    for s in (*DEV_SEASONS, REF_SEASON):
        ms = eb.risk_metrics(add155_all.loc[add155_all["season"].eq(s)], active_weeks=1)
        lines.append(
            f"| {s} | {ms['picks']} | {ms['wins']}/{ms['losses']}/{ms['pushes']} | "
            f"{ms['unbeaten_rate']:.2f}% | {ms['win_rate_no_push']:.2f}% | {ms['pure_unit']:+.1f} | "
            f"{ms['pnl_u']:+.2f}u | {ms['roi_pct']:+.2f}% |"
        )

    drift_b0 = eb.season_drift(base, b0_df, season_weeks)
    drift_155 = eb.season_drift(base, p155, season_weeks)
    lines += [
        "",
        f"- **跨季出单率漂移**：`B0` Dev 季均出单率 `{drift_b0['dev_avg_pick_rate_pct']:.2f}%` → 26/27 降幅 `{drift_b0['reference_drop_pct']:.1f}%`（alert=`{drift_b0['alert']}`）；`客角* >= 1.55` Dev 季均出单率 `{drift_155['dev_avg_pick_rate_pct']:.2f}%` → 26/27 降幅 `{drift_155['reference_drop_pct']:.1f}%`（alert=`{drift_155['alert']}`）。",
    ]

    # 五、球 / 角 / 牌独立明细与真盘 / 推算盘 9 切片
    lines += [
        "",
        "## 五、球 / 角 / 牌独立明细与真盘 / 推算盘 9 切片（Dev，`B0` vs `>= 1.55`）",
        "",
        "| 方案 | 来源 | 品类 | 注数 | 不败率 | 去走胜率 | 纯 unit | 实水 PnL | 实水 ROI |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label in (b0_label, p155_label):
        pk_d = picks_map[label].loc[picks_map[label]["season"].isin(DEV_SEASONS)]
        for sl in eb.slice_report(pk_d, dev_weeks, season_weeks):
            if sl["picks"] == 0:
                continue
            lines.append(
                f"| {label} | {sl['origin']} | {sl['mcat']} | {sl['picks']} | "
                f"{sl['unbeaten_rate']:.2f}% | {sl['win_rate_no_push']:.2f}% | "
                f"{sl['pure_unit']:+.1f} | {sl['pnl_u']:+.2f}u | {sl['roi_pct']:+.2f}% |"
            )

    # 六、无条件盲打偏差检定与玩法内 Rank IC
    blind_rows = _blind_and_ic_stats(base)
    summary["blind_and_ic"] = blind_rows
    lines += [
        "",
        "## 六、无条件盲打偏差检定与玩法内 Spearman Rank IC（`R5+` & `hk >= 0.76`）",
        "",
        "| 玩法 | 区间 | 方向 | 样本数 | 不败率 | 去走胜率 | 均纯 unit | 盲打实水 ROI | 玩法内 Rank IC |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in blind_rows:
        ic_s = f"{r['rank_ic']:+.4f}" if r["rank_ic"] is not None else "-"
        lines.append(
            f"| {r['market']} | {r['span']} | {r['side']} | {r['n']} | "
            f"{r['unbeaten_rate']:.2f}% | {r['win_rate_no_push']:.2f}% | "
            f"{r['mean_unit']:+.4f} | {r['roi_pct']:+.2f}% | {ic_s} |"
        )

    lines += [
        "",
        f"- 复核耗时：`{time.perf_counter() - t0:.2f}s`；汇总 JSON 见 `summary.json`。",
    ]

    report_path = EXP / "report.md"
    summary_path = EXP / "summary.json"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[归档完成] {report_path} ({time.perf_counter() - t0:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
