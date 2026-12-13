"""传足（任 9 + 任 14）预算扩容统一确定性 + 严格因果 OOF 门槛复核。

严格只读访问主库与体彩库，使用 commit 7025626 后确定性求解器：
- 任 9（最多 4 票复式）：1024（现役基准）、1152、1296、1536 元；
- 任 14（单票复式）：4096（现役基准）、5184、6144 元。

每季严格因果口径：
- 对每个评估季 year ∈ {2023, 2024, 2025, 2026}，仅用 season_year < year 且 draw_time + 1d < year-07-01
  的已完赛样本拟合标准化器与温度校准参数，再预测当季样本外 OOF 概率；
- Top 50% 门槛：2024–2026 季严格仅使用更早评估季累积的 OOF 黄金季中位数（杜绝样本内回算）；
  2023 首评估季因 2022 季无更早训练季生成 OOF，使用 2022 季在 2023 季前模型下的预测中位数作为冷启动基准，
  并在报告中同时单列“2023–2026 四季合计”与“2024–2026 纯 OOF 三季合计”。
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from itertools import groupby
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
ZC_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
for _p in (ROOT, ZC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audit_zc_production as _audit

z = _audit.z

RJ9_BUDGETS = (1024, 1152, 1296, 1536)
SFC14_BUDGETS = (4096, 5184, 6144)
EVAL_YEARS = (2023, 2024, 2025, 2026)


def _longest_black(flags: list[int]) -> int:
    return max((len(list(g)) for v, g in groupby(flags) if v == 1), default=0)


def _score_rj9(results: list[str], plan: dict[str, Any]) -> int:
    ev = z.evaluate_zc_hits(results, plan, None)
    return int(bool(ev["all_finished"] and int(ev["rj9_hits"]) > 0))


def _score_sfc14(results: list[str], plan: dict[str, Any]) -> tuple[int, int, int]:
    ev = z.evaluate_zc_hits(results, None, plan)
    if not ev["all_finished"]:
        return 0, 0, 0
    hit14 = int(int(ev["sfc_first_hits"]) > 0)
    only13 = int(hit14 == 0 and int(ev["sfc_second_hits"]) > 0)
    any_p = int(hit14 > 0 or only13 > 0)
    return hit14, only13, any_p


def run_unified_audit() -> tuple[pd.DataFrame, pd.DataFrame, dict[int, dict[str, dict[int, float]]]]:
    t0 = perf_counter()
    print("[0/6] 读取 T-185 传足历史真实外盘与体彩开奖真值...", flush=True)
    df = _audit.data(max(EVAL_YEARS))
    base, features, valid, *_ = z.zc_features(df)
    y = df["result"].map({"3": 0, "1": 1, "0": 2}).fillna(-1).to_numpy(dtype=int)

    groups = [
        ix for ix in df.groupby("draw_num", sort=False).indices.values()
        if len(ix) == 14 and z.in_zc_golden_window(df["sale"].iloc[ix[0]]) and int(valid[ix].sum()) >= 9
    ]
    print(f"[1/6] 数据就绪（{len(df)} 场，黄金季可计算 {len(groups)} 期，耗时 {perf_counter()-t0:.1f}s）", flush=True)

    # 保存各季严格 OOF 期次票面概率供后续季作为纯 OOF 门槛池
    oof_rj9_pool: dict[int, list[tuple[pd.Timestamp, float]]] = {b: [] for b in RJ9_BUDGETS}
    oof_sfc14_pool: dict[int, list[tuple[pd.Timestamp, float]]] = {b: [] for b in SFC14_BUDGETS}
    thr_log: dict[int, dict[str, dict[int, float]]] = {}

    rj9_rows: list[dict[str, Any]] = []
    sfc14_rows: list[dict[str, Any]] = []

    for step_idx, year in enumerate(EVAL_YEARS, start=2):
        step_t0 = perf_counter()
        split = pd.Timestamp(year=year, month=7, day=1, tz="Asia/Shanghai")
        train_m = (df["year"].lt(year) & df["known"].lt(split)).to_numpy() & valid & (y >= 0)
        med, mu, sd = z.fit_standardizer(features[train_m])
        X_tr_std = np.clip((np.where(np.isfinite(features[train_m]), features[train_m], med) - mu) / sd, -3.5, 3.5)
        theta = z.fit_temp_cal_1x2_theta(np.log(np.clip(base[train_m], 1e-6, 1.0)), y[train_m], X_tr_std, l2=400.0)
        bundle = {"med": med, "mu": mu, "sd": sd, "theta": theta}
        probs_all = z.zc_calibrate(base, features, bundle)

        # 确定本季各预算 Top 50% 门槛：
        # 2024+ 严格仅使用之前评估季累积的纯 OOF 期次且 known < split；
        # 2023 首评估季使用 2022 季在季前模型下的预测作为冷启动基线。
        if year == EVAL_YEARS[0]:
            cold_rj9: dict[int, list[float]] = {b: [] for b in RJ9_BUDGETS}
            cold_sfc14: dict[int, list[float]] = {b: [] for b in SFC14_BUDGETS}
            for ix in groups:
                if int(df["year"].iloc[ix[0]]) >= year:
                    continue
                known = df["known"].iloc[ix[0]]
                if pd.isna(known) or known >= split:
                    continue
                ps = [tuple(float(v) for v in probs_all[i]) if valid[i] else None for i in ix]
                for b in RJ9_BUDGETS:
                    pl = z.solve_rj9_multi_rects(ps, budget_yuan=b)
                    if pl is not None:
                        cold_rj9[b].append(float(pl["p_pred"]))
                if bool(valid[ix].all()):
                    for b in SFC14_BUDGETS:
                        pl14 = z.solve_sfc14_rect1(ps, budget_yuan=b)
                        if pl14 is not None:
                            cold_sfc14[b].append(round(float(pl14["p_pred"]), 6))
            rj9_thr = {b: float(np.median(vals)) for b, vals in cold_rj9.items()}
            sfc14_thr = {b: float(np.median(vals)) for b, vals in cold_sfc14.items()}
        else:
            rj9_thr = {
                b: float(np.median([p for kn, p in vals if pd.notna(kn) and kn < split]))
                for b, vals in oof_rj9_pool.items()
            }
            sfc14_thr = {
                b: float(np.median([p for kn, p in vals if pd.notna(kn) and kn < split]))
                for b, vals in oof_sfc14_pool.items()
            }

        thr_log[year] = {"rj9": rj9_thr, "sfc14": sfc14_thr}

        # 遍历本评估季黄金季期次（严格样本外 OOF 预测与组票）
        season_groups = [ix for ix in groups if int(df["year"].iloc[ix[0]]) == year]
        for idx_g, ix in enumerate(season_groups, start=1):
            draw_num = str(df["draw_num"].iloc[ix[0]])
            known = df["known"].iloc[ix[0]]
            results = [str(df["result"].iloc[i]) for i in ix]
            results_ok = all(r in ("3", "1", "0", "*") for r in results)
            ps = [tuple(float(v) for v in probs_all[i]) if valid[i] else None for i in ix]

            # --- 任 9 ---
            rj9_plans = {b: z.solve_rj9_multi_rects(ps, budget_yuan=b) for b in RJ9_BUDGETS}
            base9 = rj9_plans[1024]
            fixed9_sel = bool(base9 is not None and base9["p_pred"] >= rj9_thr[1024] and results_ok)
            for b in RJ9_BUDGETS:
                pl = rj9_plans[b]
                if pl is None:
                    continue
                oof_rj9_pool[b].append((known, float(pl["p_pred"])))
                hit = _score_rj9(results, pl) if results_ok else 0
                resel = bool(pl["p_pred"] >= rj9_thr[b] and results_ok)
                for cohort, is_sel in (("fixed_base", fixed9_sel), ("reselected_top50", resel)):
                    rj9_rows.append({
                        "season": year,
                        "draw_num": draw_num,
                        "cohort": cohort,
                        "budget_yuan": b,
                        "selected": int(is_sel),
                        "stake_yuan": int(pl["stake_yuan"]) if is_sel else 0,
                        "p_pred": float(pl["p_pred"]),
                        "threshold": float(rj9_thr[b]),
                        "hit": int(hit) if is_sel else 0,
                        "black": int(not hit) if is_sel else 0,
                    })

            # --- 任 14（需 14 场全有真盘） ---
            if bool(valid[ix].all()):
                sfc_plans = {b: z.solve_sfc14_rect1(ps, budget_yuan=b) for b in SFC14_BUDGETS}
                base14 = sfc_plans[4096]
                fixed14_sel = bool(base14 is not None and round(float(base14["p_pred"]), 6) >= sfc14_thr[4096] and results_ok)
                for b in SFC14_BUDGETS:
                    pl14 = sfc_plans[b]
                    if pl14 is None:
                        continue
                    p14 = round(float(pl14["p_pred"]), 6)
                    oof_sfc14_pool[b].append((known, p14))
                    h14, o13, any_p = _score_sfc14(results, pl14) if results_ok else (0, 0, 0)
                    resel14 = bool(p14 >= sfc14_thr[b] and results_ok)
                    for cohort, is_sel in (("fixed_base", fixed14_sel), ("reselected_top50", resel14)):
                        sfc14_rows.append({
                            "season": year,
                            "draw_num": draw_num,
                            "cohort": cohort,
                            "budget_yuan": b,
                            "selected": int(is_sel),
                            "stake_yuan": int(pl14["stake_yuan"]) if is_sel else 0,
                            "p_pred": p14,
                            "threshold": float(sfc14_thr[b]),
                            "hit_14": int(h14) if is_sel else 0,
                            "only_13": int(o13) if is_sel else 0,
                            "any_prize": int(any_p) if is_sel else 0,
                            "black": int(not any_p) if is_sel else 0,
                        })
            if idx_g % 40 == 0 and idx_g < len(season_groups):
                print(
                    f"  -> {year} 季进度 [{idx_g}/{len(season_groups)}]（本季耗时 {perf_counter()-step_t0:.1f}s）",
                    flush=True,
                )

        elapsed = perf_counter() - t0
        rem = elapsed * (6 - step_idx) / step_idx
        print(
            f"[{step_idx}/6] 完成 {year} 季（{len(season_groups)} 期，本步 {perf_counter()-step_t0:.1f}s，累计 {elapsed:.1f}s，预计余 {rem:.1f}s）",
            flush=True,
        )

    return pd.DataFrame(rj9_rows), pd.DataFrame(sfc14_rows), thr_log


def _agg_rj9(df: pd.DataFrame, base_df: pd.DataFrame) -> dict[str, Any]:
    sel = df.loc[df["selected"] == 1].sort_values("draw_num")
    bsel = base_df.loc[base_df["selected"] == 1]
    bmap = dict(zip(bsel["draw_num"], bsel["hit"]))
    cmap = dict(zip(sel["draw_num"], sel["hit"]))
    new_hit = sum(1 for d, h in cmap.items() if h == 1 and bmap.get(d, 0) == 0)
    lost_hit = sum(1 for d, h in bmap.items() if h == 1 and cmap.get(d, 0) == 0)
    n = int(len(sel))
    hits = int(sel["hit"].sum())
    stake = int(sel["stake_yuan"].sum())
    base_stake = int(bsel["stake_yuan"].sum())
    base_hits = int(bsel["hit"].sum())
    dhits = hits - base_hits
    dstake = stake - base_stake
    marginal = f"{dstake / dhits:,.0f}" if dhits > 0 else ("—" if dhits == 0 else "净减少")
    return {
        "n": n,
        "hits": hits,
        "miss": n - hits,
        "rate": f"{100.0 * hits / n:.2f}%" if n else "0.00%",
        "delta": f"+{new_hit} / -{lost_hit}",
        "lblack": _longest_black(sel["black"].tolist()),
        "stake": stake,
        "avg_stake": f"{stake / n:,.1f}" if n else "0.0",
        "marginal": marginal,
    }


def _agg_sfc14(df: pd.DataFrame, base_df: pd.DataFrame) -> dict[str, Any]:
    sel = df.loc[df["selected"] == 1].sort_values("draw_num")
    bsel = base_df.loc[base_df["selected"] == 1]
    b_any = dict(zip(bsel["draw_num"], bsel["any_prize"]))
    c_any = dict(zip(sel["draw_num"], sel["any_prize"]))
    b_14 = dict(zip(bsel["draw_num"], bsel["hit_14"]))
    c_14 = dict(zip(sel["draw_num"], sel["hit_14"]))
    new_any = sum(1 for d, h in c_any.items() if h == 1 and b_any.get(d, 0) == 0)
    lost_any = sum(1 for d, h in b_any.items() if h == 1 and c_any.get(d, 0) == 0)
    new_14 = sum(1 for d, h in c_14.items() if h == 1 and b_14.get(d, 0) == 0)
    lost_14 = sum(1 for d, h in b_14.items() if h == 1 and c_14.get(d, 0) == 0)
    n = int(len(sel))
    h14 = int(sel["hit_14"].sum())
    o13 = int(sel["only_13"].sum())
    any_p = int(sel["any_prize"].sum())
    stake = int(sel["stake_yuan"].sum())
    base_stake = int(bsel["stake_yuan"].sum())
    base_any = int(bsel["any_prize"].sum())
    d_any = any_p - base_any
    d_stake = stake - base_stake
    marginal = f"{d_stake / d_any:,.0f}" if d_any > 0 else ("—" if d_any == 0 else "净减少")
    return {
        "n": n,
        "h14": h14,
        "o13": o13,
        "any_p": any_p,
        "rate": f"{100.0 * any_p / n:.2f}%" if n else "0.00%",
        "delta_any": f"+{new_any} / -{lost_any}",
        "delta_14": f"+{new_14} / -{lost_14}",
        "lblack": _longest_black(sel["black"].tolist()),
        "stake": stake,
        "avg_stake": f"{stake / n:,.1f}" if n else "0.0",
        "marginal": marginal,
    }


def write_report(
    rj9: pd.DataFrame,
    sfc14: pd.DataFrame,
    thr_log: dict[int, dict[str, dict[int, float]]],
) -> str:
    lines = [
        "# 传足预算扩容统一复核报告（确定性求解器 + 严格因果 OOF 门槛）",
        "",
        "2026-12-13 · 离线只读复核，未改动生产包与线上配置。使用 commit `7025626` 固化后的确定性求解器与按季严格因果 OOF 门槛（2024–2026 门槛纯由更早季 OOF 黄金季中位数冻结；2023 首评估季用 2022 季前预测冷启动）。不虚构奖金与 ROI。",
        "",
        "## 1. 各季因果 Top 50% 门槛",
        "",
        "| 赛季 | 任 9 1024 | 任 9 1152 | 任 9 1296 | 任 9 1536 | 任 14 4096 | 任 14 5184 | 任 14 6144 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for y in EVAL_YEARS:
        r9 = thr_log[y]["rj9"]
        r14 = thr_log[y]["sfc14"]
        lines.append(
            f"| {y} | {r9[1024]*100:.2f}% | {r9[1152]*100:.2f}% | {r9[1296]*100:.2f}% | {r9[1536]*100:.2f}% "
            f"| {r14[4096]*100:.3f}% | {r14[5184]*100:.3f}% | {r14[6144]*100:.3f}% |"
        )
    lines.append("")

    # 任 9 汇总表
    lines.extend([
        "## 2. 任 9（最多 4 票复式）预算对照",
        "",
        "| 范围 | 期组 | 预算(元) | 覆盖期 | 命中 | 未中 | 命中率 | 新增/失去 | 最长连黑 | 总支出(元) | 均期支出 | 边际增命成本(元/次) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    scopes = [
        ("2023–2026 四季合计", list(EVAL_YEARS)),
        ("2024–2026 纯 OOF 三季", [2024, 2025, 2026]),
        *[(f"{y} 季", [y]) for y in EVAL_YEARS],
    ]
    for label, yrs in scopes:
        sub = rj9.loc[rj9["season"].isin(yrs)]
        for cohort in ("fixed_base", "reselected_top50"):
            c_sub = sub.loc[sub["cohort"].eq(cohort)]
            base_c = c_sub.loc[c_sub["budget_yuan"] == 1024]
            for b in RJ9_BUDGETS:
                st = _agg_rj9(c_sub.loc[c_sub["budget_yuan"] == b], base_c)
                lines.append(
                    f"| {label} | {cohort} | {b} | {st['n']} | {st['hits']} | {st['miss']} | {st['rate']} "
                    f"| {st['delta']} | {st['lblack']} | {st['stake']:,} | {st['avg_stake']} | {st['marginal']} |"
                )
    lines.append("")

    # 任 14 汇总表
    lines.extend([
        "## 3. 任 14（单票复式）预算对照",
        "",
        "| 范围 | 期组 | 预算(元) | 覆盖期 | 14 中 | 仅 13 中 | 任一奖 | 任一奖率 | 新增/失去任一奖 | 新增/失去 14 中 | 最长连黑 | 总支出(元) | 均期支出 | 边际增奖成本(元/次) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for label, yrs in scopes:
        sub = sfc14.loc[sfc14["season"].isin(yrs)]
        for cohort in ("fixed_base", "reselected_top50"):
            c_sub = sub.loc[sub["cohort"].eq(cohort)]
            base_c = c_sub.loc[c_sub["budget_yuan"] == 4096]
            for b in SFC14_BUDGETS:
                st = _agg_sfc14(c_sub.loc[c_sub["budget_yuan"] == b], base_c)
                lines.append(
                    f"| {label} | {cohort} | {b} | {st['n']} | {st['h14']} | {st['o13']} | {st['any_p']} | {st['rate']} "
                    f"| {st['delta_any']} | {st['delta_14']} | {st['lblack']} | {st['stake']:,} | {st['avg_stake']} | {st['marginal']} |"
                )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    t0 = perf_counter()
    rj9_df, sfc14_df, thr_log = run_unified_audit()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rj9_df.to_csv(OUT_DIR / "rj9_budget_unified_ledger.csv", index=False, encoding="utf-8-sig")
    sfc14_df.to_csv(OUT_DIR / "sfc14_budget_unified_ledger.csv", index=False, encoding="utf-8-sig")
    md = write_report(rj9_df, sfc14_df, thr_log)
    (OUT_DIR / "report.md").write_text(md, encoding="utf-8")
    print(f"[6/6] 传足统一预算复核落盘完成：{OUT_DIR / 'report.md'}（总耗时 {perf_counter()-t0:.1f}s）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
