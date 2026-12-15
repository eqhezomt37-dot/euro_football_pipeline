"""EXP-ZC-V34-55F-SWAP：传足 ZC 五大场次替换 JC-V3.4 55 列 1X2 概率零重训快验。

复用 EXP-V34-ADDON-DENOISE/denoise_oof.parquet（F1_no_dead_xbm4 55 列严格因果 OOF）
与 EXP-ZC-V33 确定性求解器及因果 OOF 门槛，对比现役 ZC-V3.4（1296 / 6144 预算）与换 55 列方案。
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from itertools import groupby
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
ZC_DIR = ROOT / "research/experiments/EXP-ZC-V33"
OUT_DIR = Path(__file__).resolve().parent
for _p in (ROOT, ZC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audit_zc_production as _audit

z = _audit.z

DENOISE_OOF = ROOT / "research/experiments/EXP-V34-ADDON-DENOISE/denoise_oof.parquet"
EVAL_YEARS = (2023, 2024, 2025, 2026)
RJ9_BUDGET = 1296
SFC14_BUDGET = 6144


def _longest_black(flags: list[int]) -> int:
    return max((len(list(g)) for v, g in groupby(flags) if v == 1), default=0)


def _load_jc55_1x2_map(col: str = "F1_no_dead_xbm4__lin_avg") -> dict[int, tuple[float, float, float]]:
    """读取 55 列 7 档净胜球 OOF 概率并折叠为 (P_home, P_draw, P_away)。"""
    raw = pd.read_parquet(DENOISE_OOF, columns=["match_id", col], use_threads=False)
    mids = pd.to_numeric(raw["match_id"], errors="raise").astype(np.int64).to_numpy()
    out: dict[int, tuple[float, float, float]] = {}
    for mid, p7 in zip(mids, raw[col].tolist()):
        if p7 is None or len(p7) != 7:
            continue
        arr = np.asarray(p7, dtype=float)
        if not np.isfinite(arr).all():
            continue
        ph = float(arr[4:].sum())
        pd_ = float(arr[3])
        pa = float(arr[:3].sum())
        s = ph + pd_ + pa
        if s > 0:
            out[int(mid)] = (ph / s, pd_ / s, pa / s)
    return out


def _score_rj9(results: list[str], plan: dict[str, Any]) -> int:
    ev = z.evaluate_zc_hits(results, plan, None)
    return int(bool(ev["all_finished"] and int(ev["rj9_hits"]) > 0))


def _score_sfc14(results: list[str], plan: dict[str, Any]) -> tuple[int, int, int]:
    ev = z.evaluate_zc_hits(results, None, plan)
    if not ev["all_finished"]:
        return 0, 0, 0
    h14 = int(int(ev["sfc_first_hits"]) > 0)
    o13 = int(h14 == 0 and int(ev["sfc_second_hits"]) > 0)
    return h14, o13, int(h14 > 0 or o13 > 0)


def _eval_arm(
    df: pd.DataFrame,
    base: np.ndarray,
    features: np.ndarray,
    valid: np.ndarray,
    y: np.ndarray,
    groups_by_scope: dict[str, list[np.ndarray]],
    jc55_map: dict[int, tuple[float, float, float]] | None,
    arm_name: str,
) -> dict[str, Any]:
    """按严格因果季前重训 + OOF 中位门槛回放现役 1296/6144 预算表现。"""
    fids = pd.to_numeric(df["main_fixture_id"], errors="coerce").fillna(-1).astype(np.int64).to_numpy()
    swap_hits = 0
    swap_total_big5 = 0

    all_groups = groups_by_scope["all"]
    golden_set = {str(df["draw_num"].iloc[ix[0]]) for ix in groups_by_scope["golden"]}

    # 仅用黄金季期次计算 Top 50% 因果门槛（与现役完全一致）
    oof_rj9_pool: list[tuple[pd.Timestamp, float]] = []
    oof_sfc14_pool: list[tuple[pd.Timestamp, float]] = []
    rj9_rows: list[dict[str, Any]] = []
    sfc14_rows: list[dict[str, Any]] = []

    for year in EVAL_YEARS:
        split = pd.Timestamp(year=year, month=7, day=1, tz="Asia/Shanghai")
        train_m = (df["year"].lt(year) & df["known"].lt(split)).to_numpy() & valid & (y >= 0)
        med, mu, sd = z.fit_standardizer(features[train_m])
        X_tr_std = np.clip((np.where(np.isfinite(features[train_m]), features[train_m], med) - mu) / sd, -3.5, 3.5)
        theta = z.fit_temp_cal_1x2_theta(np.log(np.clip(base[train_m], 1e-6, 1.0)), y[train_m], X_tr_std, l2=400.0)
        probs = z.zc_calibrate(base, features, {"med": med, "mu": mu, "sd": sd, "theta": theta}).copy()

        # 若启用 55 列替换，仅替换命中 denoise_oof 的五大场次（非五大场次保持原 ZC-V3.4）
        if jc55_map is not None:
            for i in range(len(df)):
                if int(df["year"].iloc[i]) == year and str(df["domain"].iloc[i]) == "big5":
                    swap_total_big5 += 1
                p_rep = jc55_map.get(int(fids[i]))
                if p_rep is not None and valid[i]:
                    probs[i, 0], probs[i, 1], probs[i, 2] = p_rep
                    if int(df["year"].iloc[i]) == year:
                        swap_hits += 1

        # 冻结本季因果 Top 50% 门槛
        if year == EVAL_YEARS[0]:
            c9, c14 = [], []
            for ix in groups_by_scope["golden"]:
                if int(df["year"].iloc[ix[0]]) >= year:
                    continue
                known = df["known"].iloc[ix[0]]
                if pd.isna(known) or known >= split:
                    continue
                ps = [tuple(float(v) for v in probs[i]) if valid[i] else None for i in ix]
                p9 = z.solve_rj9_multi_rects(ps, budget_yuan=RJ9_BUDGET)
                if p9 is not None:
                    c9.append(float(p9["p_pred"]))
                if bool(valid[ix].all()):
                    p14 = z.solve_sfc14_rect1(ps, budget_yuan=SFC14_BUDGET)
                    if p14 is not None:
                        c14.append(round(float(p14["p_pred"]), 6))
            thr9 = float(np.median(c9))
            thr14 = float(np.median(c14))
        else:
            thr9 = float(np.median([p for kn, p in oof_rj9_pool if pd.notna(kn) and kn < split]))
            thr14 = float(np.median([p for kn, p in oof_sfc14_pool if pd.notna(kn) and kn < split]))

        for ix in all_groups:
            if int(df["year"].iloc[ix[0]]) != year:
                continue
            draw_num = str(df["draw_num"].iloc[ix[0]])
            is_golden = int(draw_num in golden_set)
            known = df["known"].iloc[ix[0]]
            results = [str(df["result"].iloc[i]) for i in ix]
            results_ok = all(r in ("3", "1", "0", "*") for r in results)
            ps = [tuple(float(v) for v in probs[i]) if valid[i] else None for i in ix]
            n_swapped = sum(1 for i in ix if jc55_map is not None and int(fids[i]) in jc55_map and valid[i])

            pl9 = z.solve_rj9_multi_rects(ps, budget_yuan=RJ9_BUDGET)
            if pl9 is not None:
                if is_golden:
                    oof_rj9_pool.append((known, float(pl9["p_pred"])))
                hit9 = _score_rj9(results, pl9) if results_ok else 0
                sel9 = int(bool(pl9["p_pred"] >= thr9 and results_ok))
                rj9_rows.append({
                    "arm": arm_name, "season": year, "draw_num": draw_num, "is_golden": is_golden,
                    "n_swapped": n_swapped, "selected": sel9, "p_pred": float(pl9["p_pred"]),
                    "stake_yuan": int(pl9["stake_yuan"]), "hit": hit9, "black": int(not hit9),
                })

            if bool(valid[ix].all()):
                pl14 = z.solve_sfc14_rect1(ps, budget_yuan=SFC14_BUDGET)
                if pl14 is not None:
                    p14 = round(float(pl14["p_pred"]), 6)
                    if is_golden:
                        oof_sfc14_pool.append((known, p14))
                    h14, o13, any_p = _score_sfc14(results, pl14) if results_ok else (0, 0, 0)
                    sel14 = int(bool(p14 >= thr14 and results_ok))
                    sfc14_rows.append({
                        "arm": arm_name, "season": year, "draw_num": draw_num, "is_golden": is_golden,
                        "n_swapped": n_swapped, "selected": sel14, "p_pred": p14,
                        "stake_yuan": int(pl14["stake_yuan"]), "hit_14": h14, "only_13": o13,
                        "any_prize": any_p, "black": int(not any_p),
                    })

    return {
        "arm": arm_name,
        "swap_hits": swap_hits,
        "swap_total_big5": swap_total_big5,
        "rj9": pd.DataFrame(rj9_rows),
        "sfc14": pd.DataFrame(sfc14_rows),
    }


def _agg_rj9(cand: pd.DataFrame, base: pd.DataFrame, *, fixed_draws: set[str] | None = None) -> dict[str, Any]:
    if fixed_draws is not None:
        sel = cand.loc[cand["draw_num"].isin(fixed_draws)].sort_values("draw_num")
        bsel = base.loc[base["draw_num"].isin(fixed_draws)].sort_values("draw_num")
    else:
        sel = cand.loc[cand["selected"] == 1].sort_values("draw_num")
        bsel = base.loc[base["selected"] == 1].sort_values("draw_num")
    bmap = dict(zip(bsel["draw_num"], bsel["hit"]))
    cmap = dict(zip(sel["draw_num"], sel["hit"]))
    new_hit = sum(1 for d, h in cmap.items() if h == 1 and bmap.get(d, 0) == 0)
    lost_hit = sum(1 for d, h in bmap.items() if h == 1 and cmap.get(d, 0) == 0)
    n = int(len(sel))
    hits = int(sel["hit"].sum())
    stake = int(sel["stake_yuan"].sum())
    dhits = hits - int(bsel["hit"].sum())
    dstake = stake - int(bsel["stake_yuan"].sum())
    marginal = "同支出增命" if (dhits > 0 and dstake <= 0) else (f"{dstake / dhits:,.0f}" if dhits > 0 else ("持平" if dhits == 0 else "净减少"))
    return {
        "n": n, "hits": hits, "rate": round(100.0 * hits / n, 2) if n else 0.0,
        "new_hit": new_hit, "lost_hit": lost_hit, "net_hit": hits - int(bsel["hit"].sum()),
        "lblack": _longest_black(sel["black"].tolist()), "stake": stake, "marginal": marginal,
    }


def _agg_sfc14(cand: pd.DataFrame, base: pd.DataFrame, *, fixed_draws: set[str] | None = None) -> dict[str, Any]:
    if fixed_draws is not None:
        sel = cand.loc[cand["draw_num"].isin(fixed_draws)].sort_values("draw_num")
        bsel = base.loc[base["draw_num"].isin(fixed_draws)].sort_values("draw_num")
    else:
        sel = cand.loc[cand["selected"] == 1].sort_values("draw_num")
        bsel = base.loc[base["selected"] == 1].sort_values("draw_num")
    bmap = dict(zip(bsel["draw_num"], bsel["any_prize"]))
    cmap = dict(zip(sel["draw_num"], sel["any_prize"]))
    new_any = sum(1 for d, h in cmap.items() if h == 1 and bmap.get(d, 0) == 0)
    lost_any = sum(1 for d, h in bmap.items() if h == 1 and cmap.get(d, 0) == 0)
    n = int(len(sel))
    h14 = int(sel["hit_14"].sum())
    any_p = int(sel["any_prize"].sum())
    stake = int(sel["stake_yuan"].sum())
    dany = any_p - int(bsel["any_prize"].sum())
    dstake = stake - int(bsel["stake_yuan"].sum())
    marginal = "同支出增奖" if (dany > 0 and dstake <= 0) else (f"{dstake / dany:,.0f}" if dany > 0 else ("持平" if dany == 0 else "净减少"))
    return {
        "n": n, "h14": h14, "any_p": any_p, "rate": round(100.0 * any_p / n, 2) if n else 0.0,
        "new_any": new_any, "lost_any": lost_any, "net_any": dany,
        "lblack": _longest_black(sel["black"].tolist()), "stake": stake, "marginal": marginal,
    }


def main() -> int:
    t0 = perf_counter()
    print("[0/4] 读取传足 T-185 历史数据与 JC-V3.4 55 列 OOF...", flush=True)
    df = _audit.data(max(EVAL_YEARS))
    base, features, valid, *_ = z.zc_features(df)
    y = df["result"].map({"3": 0, "1": 1, "0": 2}).fillna(-1).to_numpy(dtype=np.int64)
    jc55_lin = _load_jc55_1x2_map("F1_no_dead_xbm4__lin_avg")
    jc55_ens = _load_jc55_1x2_map("F1_no_dead_xbm4__ens")

    all_groups = [
        ix for ix in df.groupby("draw_num", sort=False).indices.values()
        if len(ix) == 14 and int(valid[ix].sum()) >= 9
    ]
    golden_groups = [ix for ix in all_groups if z.in_zc_golden_window(df["sale"].iloc[ix[0]])]
    groups_by_scope = {"all": all_groups, "golden": golden_groups}
    print(f"[1/4] 数据就绪：{len(df)} 场，全期 {len(all_groups)} 期 / 黄金期 {len(golden_groups)} 期，JC55 命中字典 {len(jc55_lin)} 场（{perf_counter()-t0:.1f}s）", flush=True)

    res_base = _eval_arm(df, base, features, valid, y, groups_by_scope, None, "ZC_V34_BASE")
    print(f"[2/4] 现役基准 ZC_V34_BASE 完成（{perf_counter()-t0:.1f}s）", flush=True)
    res_lin = _eval_arm(df, base, features, valid, y, groups_by_scope, jc55_lin, "ZC_SWAP_JC55_LIN")
    print(f"[3/4] 55 列替换 ZC_SWAP_JC55_LIN 完成（命中替换 {res_lin['swap_hits']} 场，{perf_counter()-t0:.1f}s）", flush=True)
    res_ens = _eval_arm(df, base, features, valid, y, groups_by_scope, jc55_ens, "ZC_SWAP_JC55_ENS")

    summary: dict[str, Any] = {
        "swap_hits_lin": res_lin["swap_hits"],
        "swap_total_big5": res_lin["swap_total_big5"],
        "rj9": {},
        "sfc14": {},
    }

    lines = [
        "# EXP-ZC-V34-55F-SWAP：传足 ZC 五大场次替换 JC-V3.4 55 列零重训快验",
        "",
        f"- 日期：2026-12-15｜预算口径：现役任 9 `{RJ9_BUDGET}` 元（最多 4 票）/ 任 14 `{SFC14_BUDGET}` 元（单票），严格因果 Top 50% OOF 门槛。",
        f"- 替换覆盖：2023–2026 评估季五大场次中，命中 `denoise_oof.parquet`（`F1_no_dead_xbm4__lin_avg`）替换 **{res_lin['swap_hits']}** 场（非五大场次保持原 ZC-V3.4 5 特征温度底座）。",
        "",
        "## 一、任 9（1,296 元 / 最多 4 票）对照",
        "",
        "| 范围 | 期组 | 方案 | 期数 | 命中 | 命中率 | 新增/失去 | 最长连不中 | 总支出(元) | 边际增命成本 |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | :---: |",
    ]

    for scope_label, cond in [("黄金期 2023–2026", lambda d: d["is_golden"] == 1), ("黄金期 2024–2026 纯OOF", lambda d: (d["is_golden"] == 1) & (d["season"] >= 2024)), ("全期 2023–2026", lambda d: d["season"] >= 2023)]:
        b9 = res_base["rj9"].loc[cond(res_base["rj9"])]
        fixed9 = set(b9.loc[b9["selected"] == 1, "draw_num"].tolist())
        for cohort_name, fset in [("fixed_base", fixed9), ("reselected_top50", None)]:
            for arm_res in (res_base, res_lin, res_ens):
                c9 = arm_res["rj9"].loc[cond(arm_res["rj9"])]
                st = _agg_rj9(c9, b9, fixed_draws=fset)
                key = f"{scope_label}|{cohort_name}|{arm_res['arm']}"
                summary["rj9"][key] = st
                lines.append(
                    f"| {scope_label} | {cohort_name} | {arm_res['arm']} | {st['n']} | {st['hits']} | {st['rate']:.2f}% "
                    f"| +{st['new_hit']} / -{st['lost_hit']} | {st['lblack']} | {st['stake']:,} | {st['marginal']} |"
                )

    lines.extend([
        "",
        "## 二、任 14（6,144 元 / 单票）对照",
        "",
        "| 范围 | 期组 | 方案 | 期数 | 14中 | 任一奖 | 任一奖率 | 新增/失去 | 最长连不中 | 总支出(元) | 边际增奖成本 |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |",
    ])
    for scope_label, cond in [("黄金期 2023–2026", lambda d: d["is_golden"] == 1), ("黄金期 2024–2026 纯OOF", lambda d: (d["is_golden"] == 1) & (d["season"] >= 2024)), ("全期 2023–2026", lambda d: d["season"] >= 2023)]:
        b14 = res_base["sfc14"].loc[cond(res_base["sfc14"])]
        fixed14 = set(b14.loc[b14["selected"] == 1, "draw_num"].tolist())
        for cohort_name, fset in [("fixed_base", fixed14), ("reselected_top50", None)]:
            for arm_res in (res_base, res_lin, res_ens):
                c14 = arm_res["sfc14"].loc[cond(arm_res["sfc14"])]
                st = _agg_sfc14(c14, b14, fixed_draws=fset)
                key = f"{scope_label}|{cohort_name}|{arm_res['arm']}"
                summary["sfc14"][key] = st
                lines.append(
                    f"| {scope_label} | {cohort_name} | {arm_res['arm']} | {st['n']} | {st['h14']} | {st['any_p']} | {st['rate']:.2f}% "
                    f"| +{st['new_any']} / -{st['lost_any']} | {st['lblack']} | {st['stake']:,} | {st['marginal']} |"
                )

    # 自动裁决：看黄金期 2023-2026 fixed_base 与 reselected_top50 任 9 + 任 14 综合净增命与连不中
    g9_base = summary["rj9"]["黄金期 2023–2026|fixed_base|ZC_V34_BASE"]
    g9_lin_f = summary["rj9"]["黄金期 2023–2026|fixed_base|ZC_SWAP_JC55_LIN"]
    g9_lin_r = summary["rj9"]["黄金期 2023–2026|reselected_top50|ZC_SWAP_JC55_LIN"]
    g14_lin_f = summary["sfc14"]["黄金期 2023–2026|fixed_base|ZC_SWAP_JC55_LIN"]
    g14_lin_r = summary["sfc14"]["黄金期 2023–2026|reselected_top50|ZC_SWAP_JC55_LIN"]

    if g9_lin_f["net_hit"] >= 2 and g9_lin_r["net_hit"] >= 1 and g9_lin_f["lblack"] <= g9_base["lblack"] and g14_lin_f["net_any"] >= 0:
        verdict = "PASS"
        reason = "黄金期固定期组与重选期组任 9 均净增命且最长连不中不恶化，任 14 不退化。"
    elif g9_lin_f["net_hit"] <= 0 and g9_lin_r["net_hit"] <= 0 and g14_lin_f["net_any"] <= 0:
        verdict = "REJECT"
        reason = "黄金期任 9 与任 14 替换 55 列后未带来净增命（持平或退化），不值得增加跨包推理耦合。"
    else:
        verdict = "INCONCLUSIVE"
        reason = "任 9 与任 14 或固定期组与重选期组方向分歧/幅度偏薄，暂不建议切线上。"

    summary["verdict"] = verdict
    summary["reason"] = reason
    lines.extend(["", "## 三、裁决", "", f"- **裁决**：`{verdict}` — {reason}", ""])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[4/4] EXP-ZC-V34-55F-SWAP 完成：verdict={verdict}（耗时 {perf_counter()-t0:.1f}s）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
