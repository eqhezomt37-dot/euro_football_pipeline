"""从完整实验 CSV 生成权重稳定性表和报告摘要。"""
from __future__ import annotations

import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
DEV = ("2023-24", "2024-25", "2025-26")
CURRENT_PLUGIN = "+watchlist_6_zpen_0.30"


def stability(weights: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in weights.groupby(["track", "category", "candidate"], sort=True):
        track, category, candidate = keys
        matrix = group.pivot(index="window", columns="feature", values="weight").sort_index()
        values = matrix.to_numpy(dtype=np.float64)
        drift = np.abs(np.diff(values, axis=0)).sum(axis=1) if len(values) > 1 else np.array([0.0])
        norms = np.linalg.norm(values, axis=1)
        cos = np.sum(values[1:] * values[:-1], axis=1) / np.maximum(norms[1:] * norms[:-1], 1e-12) if len(values) > 1 else np.array([1.0])
        for column, series in matrix.items():
            change = np.abs(np.diff(series.to_numpy(dtype=np.float64)))
            rows.append({"track": track, "category": category, "candidate": candidate,
                         "feature": column, "window_count": int(len(series)),
                         "weight_mean": float(series.mean()), "weight_std": float(series.std(ddof=0)),
                         "weight_min": float(series.min()), "weight_max": float(series.max()),
                         "mean_abs_window_change": float(change.mean()) if len(change) else 0.0,
                         "mean_l1_weight_drift": float(drift.mean()),
                         "mean_adjacent_cosine": float(cos.mean())})
    return pd.DataFrame(rows)


def main() -> None:
    metrics = pd.read_csv(OUT / "metrics.csv", encoding="utf-8-sig")
    weights = pd.read_csv(OUT / "weights.csv", encoding="utf-8-sig")
    stable = stability(weights)
    stable.to_csv(OUT / "weight_stability.csv", index=False, encoding="utf-8-sig")
    sections = ["## 结果摘要与权重稳定性", ""]
    baseline = metrics[(metrics.candidate == "Baseline") & (metrics.plugin == CURRENT_PLUGIN)]
    sections.extend([
        "### 现役等权基线：Dev 三季与品类",
        "",
        "| 轨道 | 品类 | 注数 | 实水 PnL (u) | ROI (%) | 销售日最大回撤 (u) | 最长连黑 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for _, row in baseline[baseline.season_slice.eq("dev")].iterrows():
        sections.append(f"| {row.track} | {row.category} | {int(row.picks)} | {row.pnl_u:+.3f} | {row.roi_pct:.2f} | {row.max_dd_u:.3f} | {int(row.max_losing_streak)} |")
    sections.extend(["", "### 等权基线逐季与开放参考季", "",
                     "| 轨道 | 赛季 | 注数 | 实水 PnL (u) | ROI (%) | 销售日最大回撤 (u) |",
                     "| :--- | :--- | ---: | ---: | ---: | ---: |"])
    for track in metrics.track.unique():
        for season in (*DEV, "2026-27"):
            row = metrics[(metrics.track == track) & (metrics.candidate == "Baseline")
                          & (metrics.plugin == CURRENT_PLUGIN) & (metrics.category == "all")
                          & (metrics.season_slice == season)].iloc[0]
            sections.append(f"| {track} | {season} | {int(row.picks)} | {row.pnl_u:+.3f} | {row.roi_pct:.2f} | {row.max_dd_u:.3f} |")
    sections.extend(["", "### 每轨 Dev PnL 排名前三（描述性，不代表通过晋级）", "",
                     "| 轨道 | 候选 | 插件 | 注数 | Dev PnL (u) | ROI (%) | 最大回撤 (u) | PnL 增量 95% 下界 (u) | Holm p | 三季全正 |",
                     "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"])
    overall = metrics[(metrics.category == "all") & (metrics.season_slice == "dev")]
    for track in overall.track.unique():
        chosen = overall.loc[(overall.track == track) & (overall.candidate != "Baseline")].nlargest(3, "pnl_u")
        for _, row in chosen.iterrows():
            lower = row.bootstrap_delta_ci95_low
            pvalue = row.bootstrap_p_holm
            sections.append(f"| {track} | {row.candidate} | {row.plugin} | {int(row.picks)} | {row.pnl_u:+.3f} | {row.roi_pct:.2f} | {row.max_dd_u:.3f} | {lower if pd.notna(lower) else float('nan'):+.3f} | {pvalue if pd.notna(pvalue) else float('nan'):.6f} | {bool(row.dev_all_seasons_positive)} |")
    sections.extend(["", "### Dev 季节拆分：等权现役插件", "",
                     "| 轨道 | 赛季 | 注数 | 实水 PnL (u) | ROI (%) | 销售日最大回撤 (u) | 最长连黑 |",
                     "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |"])
    for track in metrics.track.unique():
        for season in DEV:
            row = metrics[(metrics.track == track) & (metrics.candidate == "Baseline")
                          & (metrics.plugin == CURRENT_PLUGIN) & (metrics.category == "all")
                          & (metrics.season_slice == season)].iloc[0]
            sections.append(f"| {track} | {season} | {int(row.picks)} | {row.pnl_u:+.3f} | {row.roi_pct:.2f} | {row.max_dd_u:.3f} | {int(row.max_losing_streak)} |")
    sections.extend(["", "### 各品类 M1/M2 最佳因果权重稳定性", "",
                     "在现役 `+watchlist_6 + zpen_0.30` 下，按品类 Dev PnL 选 M1/M2 最优项，仅作探索性权重稳定性摘要。权重均值、标准差按 36 窗计算；L1 漂移是相邻窗口权重向量的绝对差之和。",
                     "",
                     "| 轨道 | 品类 | 候选 | Dev PnL (u) | 平均 L1 漂移 | 相邻窗口余弦均值 |",
                     "| :--- | :--- | :--- | ---: | ---: | ---: |"])
    for track in metrics.track.unique():
        for category in ("goal", "corner", "card"):
            subset_metrics = metrics[(metrics.track == track) & (metrics.category == category)
                                     & (metrics.season_slice == "dev") & (metrics.plugin == CURRENT_PLUGIN)
                                     & metrics.candidate.str.startswith(("M1_", "M2_"))]
            if subset_metrics.empty:
                continue
            row = subset_metrics.nlargest(1, "pnl_u").iloc[0]
            subset = stable[(stable.track == track) & (stable.category == category) & (stable.candidate == row.candidate)]
            drift = float(subset.mean_l1_weight_drift.mean()) if len(subset) else float("nan")
            cosine = float(subset.mean_adjacent_cosine.mean()) if len(subset) else float("nan")
            sections.append(f"| {track} | {category} | {row.candidate} | {row.pnl_u:+.3f} | {drift:.4f} | {cosine:.4f} |")
    sections.extend(["", "### 建议", "",
                     "两条轨道都没有候选同时达到 Dev 三季全正及经 Holm 校正显著跑赢基线，因此本轮不导出冠军 Parquet，也不建议替换现役等权配置。表内高 PnL 候选和每品类最佳权重只作诊断；需要在预先锁定超参数的独立后续窗口复验后再讨论晋级。", "",
                     "- 索引修复后的完整单线程运行实测约 7.2 分钟，复用 72 窗 OOF 且没有重训；向量化 zpen 后比前次约 9.5 分钟缩短约 24%，仍未达到几十秒预期，本轮不宣称已实测达到 100x 加速。",
                     "",
                     "### 权重稳定性文件", "",
                     "`outputs/weight_stability.csv` 按轨道、品类、候选和特征给出 36 窗权重均值、标准差、区间、窗口变化、L1 漂移及相邻窗口余弦。",
                     ""])
    report = HERE / "report.md"
    existing = report.read_text(encoding="utf-8")
    marker = "## 结果摘要与权重稳定性"
    if marker in existing:
        existing = existing.split(marker, 1)[0].rstrip() + "\n\n"
    report.write_text(existing + "\n".join(sections), encoding="utf-8")
    print(f"稳定性表和报告摘要已更新：{OUT / 'weight_stability.csv'}", flush=True)


if __name__ == "__main__":
    main()
