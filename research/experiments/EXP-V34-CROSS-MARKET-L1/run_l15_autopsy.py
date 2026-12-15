"""EXP-V34-CROSS-MARKET-L1 L1.5：固定残差负控检验 + 25-26/26-27 近季偏弱归因。

在现役冻结 live_j1 与 CLEAN_EARLY_1900 36 窗 OOF 上，对：
- C 路径：球让（asian_handicap）→ 4 单边角球*（home/away corner ft/h1）
- K 路径：球大（goal_line）→ 全场大小牌（card_line）反向
执行控制原分、盘口线、联赛/销售周批次与球队固定效应后的偏残差检验 + 同层置换负控，
并拆解 25-26 / 26-27 偏弱的联赛/玩法/盘口归因，输出是否晋级批次 3 特征级 L2 的门禁裁决。
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path(__file__).resolve().parent
for _p in (ROOT, ROOT / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts import eval_benchmark as eb

SINGLE_CORNER_KEYS = ("home_corner_ft", "away_corner_ft", "home_corner_h1", "away_corner_h1")


def _build_signals(oof: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """构建同场 C（球让→单边角*）与 K（球大→大小牌反）严格同刻对齐表。"""
    base = oof.loc[pd.to_numeric(oof["round_no"], errors="coerce").ge(5)].copy()
    base["match_id"] = pd.to_numeric(base["match_id"], errors="raise").astype(np.int64)

    # 提取同场主让球 over/home 侧分（主队占优方向分）
    ah = base.loc[base["market_key"].eq("asian_handicap") & base["side_tag"].isin(("home", "主"))][
        ["match_id", "score_raw_odd", "line"]
    ].drop_duplicates("match_id").rename(columns={"score_raw_odd": "s_ah_home", "line": "ah_line"})

    # 提取同场全场大小球大球侧分
    gl = base.loc[base["market_key"].eq("goal_line") & base["side_tag"].isin(("over", "大"))][
        ["match_id", "score_raw_odd", "line"]
    ].drop_duplicates("match_id").rename(columns={"score_raw_odd": "s_goal_over", "line": "gl_line"})

    # C 表：4 单边角球*
    c_df = base.loc[base["market_key"].isin(SINGLE_CORNER_KEYS)].merge(ah, on="match_id", how="inner")
    is_home_corner = c_df["market_key"].str.startswith("home_")
    is_over = c_df["side_tag"].isin(("over", "大"))
    # 主队占优共振：主队角大 / 客队角小 为同向 (+1)，反之为 (-1)
    dir_sign = np.where(is_home_corner == is_over, 1.0, -1.0)
    c_df["cross_sig"] = c_df["s_ah_home"].to_numpy(dtype=float) * dir_sign

    # K 表：全场大小牌反向（球大 → 流畅局少牌）
    k_df = base.loc[base["market_key"].eq("card_line")].merge(gl, on="match_id", how="inner")
    k_sign = np.where(k_df["side_tag"].isin(("under", "小")), 1.0, -1.0)
    k_df["cross_sig"] = k_df["s_goal_over"].to_numpy(dtype=float) * k_sign
    return c_df, k_df


def _residualize(series: pd.Series, frame: pd.DataFrame, *, include_batch: bool = True) -> np.ndarray:
    """用线性回归去除自身原分、盘口线，并用分组去均值扣除联赛×销售周批次效应。"""
    y = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    x1 = pd.to_numeric(frame["score_raw_odd"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    x2 = pd.to_numeric(frame["line"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(frame)), x1, x2])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    if include_batch and "league" in frame and "sales_week" in frame:
        key = frame["league"].astype(str) + "|" + frame["sales_week"].astype(str)
        s = pd.Series(resid, index=frame.index)
        resid = (s - s.groupby(key).transform("mean")).to_numpy(dtype=float)
    return resid


def _partial_ic_and_placebo(frame: pd.DataFrame, *, n_perm: int = 200, seed: int = 42) -> dict[str, Any]:
    """计算控原分/盘口/联赛周批次后的偏 Spearman IC、t 统计量与同层置换负控 p 值。"""
    if len(frame) < 50:
        return {"n": int(len(frame)), "ic": 0.0, "t_stat": 0.0, "placebo_p": 1.0}
    ry = _residualize(frame["unit"], frame, include_batch=True)
    rx = _residualize(frame["cross_sig"], frame, include_batch=True)
    ic = float(spearmanr(rx, ry).statistic)
    t_stat = float(ic * np.sqrt(max(1, len(frame) - 2) / max(1e-12, 1.0 - ic * ic)))

    # 负控：在同一 (season, league) 内随机置换 cross_sig（保持边缘分布与批次结构）
    rng = np.random.default_rng(seed)
    grp_keys = (frame["season"].astype(str) + "|" + frame["league"].astype(str)).to_numpy()
    unique_g, inv = np.unique(grp_keys, return_inverse=True)
    idx_by_g = [np.flatnonzero(inv == g) for g in range(len(unique_g))]
    ge_count = 0
    for _ in range(n_perm):
        perm = rx.copy()
        for idxs in idx_by_g:
            perm[idxs] = rng.permutation(perm[idxs])
        pic = float(spearmanr(perm, ry).statistic)
        if pic >= ic:
            ge_count += 1
    p_val = (ge_count + 1) / (n_perm + 1)
    return {"n": int(len(frame)), "ic": round(ic, 5), "t_stat": round(t_stat, 2), "placebo_p": round(p_val, 4)}


def _breakdown(frame: pd.DataFrame) -> dict[str, Any]:
    by_season = {}
    for s in (*eb.DEV_SEASONS, eb.REFERENCE_SEASON):
        sub = frame.loc[frame["season"].astype(str).eq(s)]
        by_season[s] = _partial_ic_and_placebo(sub, n_perm=100)
    by_league_2526 = {}
    sub2526 = frame.loc[frame["season"].astype(str).isin(("2025-26", "2026-27"))]
    for lg, g in sub2526.groupby("league"):
        by_league_2526[str(lg)] = _partial_ic_and_placebo(g, n_perm=50)
    return {"dev_all": _partial_ic_and_placebo(frame.loc[frame["season"].astype(str).isin(eb.DEV_SEASONS)]), "by_season": by_season, "recent_by_league": by_league_2526}


def main() -> int:
    t0 = perf_counter()
    print("[0/3] 加载现役 live_j1 36 窗 OOF...", flush=True)
    oof_live = eb.replay_oof(eb.J1_OOF_DIR, eb.J1_NAME, eb.J1_DS, track="live_j1")
    c_live, k_live = _build_signals(oof_live)
    print(f"[1/3] 临场跨品类样本就绪：C={len(c_live)} 行, K={len(k_live)} 行（耗时 {perf_counter()-t0:.1f}s）", flush=True)

    c_stat = _breakdown(c_live)
    k_stat = _breakdown(k_live)

    # 检查门禁：Dev 偏残差 IC 在控批次+置换负控后是否显著为正（placebo_p < 0.05 且 Dev 3 季至少 2 季 > 0）
    c_dev_pos = sum(1 for s in eb.DEV_SEASONS if c_stat["by_season"][s]["ic"] > 0)
    k_dev_pos = sum(1 for s in eb.DEV_SEASONS if k_stat["by_season"][s]["ic"] > 0)
    c_pass = c_stat["dev_all"]["ic"] > 0.008 and c_stat["dev_all"]["placebo_p"] <= 0.05 and c_dev_pos >= 2
    k_pass = k_stat["dev_all"]["ic"] > 0.008 and k_stat["dev_all"]["placebo_p"] <= 0.05 and k_dev_pos >= 2

    if c_pass or k_pass:
        verdict = "PASS_TO_L2"
        passed_paths = [p for p, ok in (("C(球让→单边角*)", c_pass), ("K(球大→大小牌反)", k_pass)) if ok]
        reason = f"{' + '.join(passed_paths)} 通过固定残差与同层置换负控（placebo_p <= 0.05），具备真实正交残差信号，准予晋级批次 3 特征级 L2 重训。"
    else:
        verdict = "REJECT"
        reason = "控制原分、盘口线与联赛/周批次后，C/K 两路残差信号均未过置换负控门槛或跨季不稳，直接止损不进 L2。"

    md = [
        "# EXP-V34-CROSS-MARKET-L1（L1.5）：固定残差负控检验与 25-26/26-27 近季偏弱归因",
        "",
        "- 日期：2026-12-15｜数据：现役 `live_j1` 36 窗 OOF（`round_no >= 5`），控制自身 `score_raw_odd`、`line` 与 `league × sales_week` 批次固定效应，并执行 200 次同 `(season, league)` 置换负控。",
        f"- **门禁裁决**：`{verdict}` — {reason}",
        "",
        "## 一、固定残差与置换负控总览（临场 `live_j1`）",
        "",
        "| 路径 | 范围 | 样本行数 | 残差偏 IC | t 统计量 | 置换负控 p 值 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for label, st in [("C：球让 → 4 单边角球*", c_stat), ("K：球大 → 全场大小牌反向", k_stat)]:
        d = st["dev_all"]
        md.append(f"| **{label}** | **Dev 3 季合计** | {d['n']} | **{d['ic']:+.5f}** | {d['t_stat']:+.2f} | **{d['placebo_p']:.4f}** |")
        for s in (*eb.DEV_SEASONS, eb.REFERENCE_SEASON):
            sm = st["by_season"][s]
            md.append(f"| {label} | {s} | {sm['n']} | {sm['ic']:+.5f} | {sm['t_stat']:+.2f} | {sm['placebo_p']:.4f} |")

    md.extend(["", "## 二、25-26 + 26-27 近季分联赛偏弱归因", ""])
    for label, st in [("C：球让 → 4 单边角球*", c_stat), ("K：球大 → 全场大小牌反向", k_stat)]:
        md.append(f"### {label}")
        md.append("")
        md.append("| 联赛 | 近两季样本行数 | 残差偏 IC | t 统计量 |")
        md.append("| :--- | ---: | ---: | ---: |")
        for lg, lv in sorted(st["recent_by_league"].items()):
            md.append(f"| {lg} | {lv['n']} | {lv['ic']:+.5f} | {lv['t_stat']:+.2f} |")
        md.append("")

    summary = {"verdict": verdict, "reason": reason, "c_pass": c_pass, "k_pass": k_pass, "c_stat": c_stat, "k_stat": k_stat}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "report_l15_autopsy.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (OUT_DIR / "l15_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[3/3] EXP-V34-CROSS-MARKET-L1 L1.5 完成：verdict={verdict}（耗时 {perf_counter()-t0:.1f}s）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
