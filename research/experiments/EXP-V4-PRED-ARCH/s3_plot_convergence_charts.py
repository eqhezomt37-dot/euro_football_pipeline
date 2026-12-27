"""Stage-3 收敛结果中文高清图。只读回执与 CSV，不执行模型训练或策略回放。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "research/experiments/EXP-V4-PRED-ARCH"
RECEIPTS = EXP / "receipts"
DATA = RECEIPTS / "stage3_chart_data"
OUT = Path(r"D:\euro_football_pipeline\artifacts\m4_pred_arch\charts_stage3_convergence")
JSON_PATH = RECEIPTS / "s3_live_zero_retrain_convergence.json"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "#fbfcfe",
    "axes.grid": True,
    "grid.alpha": 0.22,
})


def read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name, encoding="utf-8-sig")


def finish(fig, name: str, bottom: float = 0.0) -> None:
    fig.tight_layout(rect=(0, bottom, 1, 0.96))
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_attribution(attr: pd.DataFrame) -> None:
    fig, ax = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("S3.1｜DUAL 融合优势归因  [REAL DATA]", fontsize=17, weight="bold")
    colors = {"LGBM": "#2878b5", "XGB": "#e07a2d"}
    singles = attr[attr.arm.str.match(r"^(LGBM|XGB)_s")]
    for fam in ("LGBM", "XGB"):
        vals = singles[singles.arm.str.startswith(fam + "_s")]
        x = np.arange(1, 6)
        ax[0, 0].plot(x, [vals.logloss.mean()] * 5, color=colors[fam], alpha=.35, linestyle=":")
        ax[0, 0].scatter(np.ones(len(vals)) * .82 if fam == "LGBM" else np.ones(len(vals)) * 1.18,
                         vals.logloss, color=colors[fam], s=24, alpha=.7)
        for metric, target, label in (("logloss", ax[0, 0], "LogLoss ↓"), ("full_ic", ax[0, 1], "全池 IC ↑")):
            series = [float(vals[metric].mean())] + [float(attr.loc[attr.arm.eq(f"{fam}_{k}s"), metric].iloc[0]) for k in range(2, 6)]
            target.plot(x, series, marker="o", linewidth=2, color=colors[fam], label=fam)
            target.set_ylabel(label)
        series_w = [float(vals.pol_water_sum.mean())] + [float(attr.loc[attr.arm.eq(f"{fam}_{k}s"), "pol_water_sum"].iloc[0]) for k in range(2, 6)]
        series_dd = [float(vals.pol_max_drawdown_water.mean())] + [float(attr.loc[attr.arm.eq(f"{fam}_{k}s"), "pol_max_drawdown_water"].iloc[0]) for k in range(2, 6)]
        ax[1, 0].plot(x, series_w, marker="o", color=colors[fam], label=f"{fam} 实水")
        ax[1, 1].plot(x, series_dd, marker="o", color=colors[fam], label=f"{fam} MaxDD")
    ax[0, 0].set_xticks(range(1, 6), ["1 seed\n(5 seed 分布)", "2", "3", "4", "5"])
    ax[0, 0].set_ylabel("LogLoss ↓"); ax[0, 0].legend(fontsize=8)
    ax[0, 1].set_xticks(range(1, 6), ["1", "2", "3", "4", "5"]); ax[0, 1].set_xlabel("同族种子数")
    ax[1, 0].set_xticks(range(1, 6), ["1", "2", "3", "4", "5"]); ax[1, 0].set_xlabel("同族种子数"); ax[1, 0].set_ylabel("在线实水总额")
    ax[1, 1].set_xticks(range(1, 6), ["1", "2", "3", "4", "5"]); ax[1, 1].set_xlabel("同族种子数"); ax[1, 1].set_ylabel("在线实水 MaxDD")
    for a in (ax[0, 1], ax[1, 0], ax[1, 1]): a.legend(fontsize=8)
    # 严格等容量点的表格，避免把不等预算曲线误读为互补收益。
    short_rows = []
    for budget, names in (("M=2", ["LGBM_2s", "XGB_2s", "DUAL_1p1_s42"]),
                          ("M=4", ["LGBM_4s", "XGB_4s", "DUAL_2p2"]),
                          ("M=10", ["DUAL_eq"])):
        bits = []
        for n in names:
            r = attr.loc[attr.arm.eq(n)].iloc[0]
            bits.append(f"{n} LL {r.logloss:.4f} / IC {r.full_ic:.4f} / 水 {r.pol_water_sum:.1f} / DD {r.pol_max_drawdown_water:.1f}")
        short_rows.append(budget + "：" + "；".join(bits))
    fig.text(.02, .025, "严格等容量对照（LL / IC / 在线实水 / MaxDD）：\n" + "\n".join(short_rows), fontsize=7, va="bottom")
    finish(fig, "S3_01_dual_attribution_capacity_and_hetero.png", bottom=.19)


def plot_prior(prior: pd.DataFrame) -> None:
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("S3.2｜DUAL_eq 轻度先验收缩  [REAL DATA]", fontsize=17, weight="bold")
    x = prior.alpha_pct.to_numpy()
    for field, label in (("logloss", "五态 LogLoss ↓"), ("ece_unb", "不败率 ECE ↓")):
        ax[0, 0].plot(x, prior[field], marker="o", label=label)
    ax[0, 0].set_xlabel("合法先验收缩 α (%)"); ax[0, 0].legend()
    ax[0, 1].plot(x, prior.card_goal_p90_ratio, marker="o", color="#8e5ea2", label="牌/球 EV P90 比")
    ax[0, 1].set_xlabel("合法先验收缩 α (%)"); ax[0, 1].set_ylabel("跨市场 EV 尺度比"); ax[0, 1].legend()
    for mcat, color in (("goal", "#2878b5"), ("corner", "#59a14f"), ("card", "#e07a2d")):
        ax[1, 0].plot(x, prior[f"pol_{mcat}_share"], marker="o", color=color, label=f"{mcat} 份额")
        ax[1, 0].plot(x, prior[f"w_{mcat}"], marker="x", linestyle="--", color=color, label=f"{mcat} 实水")
    ax[1, 0].set_xlabel("合法先验收缩 α (%)"); ax[1, 0].set_ylabel("份额 / 实水"); ax[1, 0].legend(fontsize=8, ncol=2)
    ax[1, 1].plot(x, prior.pol_water_sum, marker="o", label="三季总实水")
    ax[1, 1].plot(x, prior.pol_worst_season_water, marker="s", label="最差季实水")
    ax[1, 1].plot(x, prior.pol_max_drawdown_water, marker="^", label="MaxDD（正值）")
    ax[1, 1].set_xlabel("合法先验收缩 α (%)"); ax[1, 1].set_ylabel("实水"); ax[1, 1].legend(fontsize=8)
    for a in ax.flat: a.set_xticks(x)
    fig.text(.02, .01, "概率质量：LogLoss / ECE；策略为冻结 DUAL_eq、自然因果选单。", fontsize=9)
    finish(fig, "S3_02_dual_prior_shrinkage_0_to_15.png")


def plot_frontier(receipt: dict, causal: pd.DataFrame, posthoc: pd.DataFrame) -> None:
    fig, ax = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("S3.3｜质量—数量—风险前沿  [REAL DATA]", fontsize=17, weight="bold")
    natural = causal.sort_values("picks")
    ph = posthoc[(posthoc.arm == "DUAL_eq")].sort_values("picks")
    anchor = receipt["s33_v34_j1_anchor"]
    def lines(a, field, ylabel):
        a.plot(natural.picks, natural[field], "o-", color="#2878b5", label="自然因果策略前沿（实线）")
        a.plot(ph.picks, ph[field], "o--", color="#e07a2d", label="事后等量诊断（虚线，不可上线）")
        a.set_xlabel("出单量"); a.set_ylabel(ylabel)
    lines(ax[0, 0], "unbeaten_rate", "不败率")
    lines(ax[0, 1], "unit_per_pick", "单手纯 unit")
    ax[1, 0].plot(natural.picks, natural.water_sum, "o-", label="自然因果累计实水", color="#2878b5")
    ax[1, 0].plot(ph.picks, ph.water_sum, "o--", label="事后 Top-K 累计实水（不可上线）", color="#e07a2d")
    ax[1, 0].plot(natural.picks, natural.max_drawdown_water, "s-", label="自然因果 MaxDD", color="#59a14f")
    ax[1, 0].set_xlabel("出单量"); ax[1, 0].set_ylabel("累计实水 / MaxDD")
    ax[1, 1].plot(natural.picks, natural.worst_season_water, "o-", label="自然因果最差季实水", color="#2878b5")
    ax[1, 1].plot(ph.picks, ph.worst_season_water, "o--", label="事后最差季实水（不可上线）", color="#e07a2d")
    ax[1, 1].set_xlabel("出单量"); ax[1, 1].set_ylabel("最差季实水")
    for a in ax.flat: a.legend(fontsize=8)
    # 标记解耦因果点及外部旧锚点；外部锚点钟点不同，不绘入可比实线。
    g = natural[natural.label.eq("cap5_q25_g76_locked")]
    if len(g):
        r = g.iloc[0]; ax[0, 0].scatter([r.picks], [r.unbeaten_rate], marker="D", s=70, color="#6f4e7c", zorder=5, label="g0.76_locked")
        ax[0, 0].annotate("g0.76_locked", (r.picks, r.unbeaten_rate), xytext=(5, 8), textcoords="offset points", fontsize=8)
    for a, field in ((ax[0, 0], "unbeaten_rate"), (ax[0, 1], "unit_per_pick"), (ax[1, 0], "water_sum")):
        a.scatter([anchor["picks"]], [anchor[field]], marker="*", s=150, color="#777777", edgecolor="black", zorder=6)
        a.annotate("V3.4 J1 1,382（不可比）", (anchor["picks"], anchor[field]), xytext=(5, -13), textcoords="offset points", color="#666666", fontsize=8)
    fig.text(.02, .005, "灰星：V3.4 J1-proxy 1,382 锚点；closing proxy 与严格 T-20 OOF 时钟不可比。事后 Top-K 使用全样本排序，仅诊断。", fontsize=9)
    finish(fig, "S3_03_quality_quantity_risk_frontier.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    receipt = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    plot_attribution(read_csv("s31_dual_attribution.csv"))
    plot_prior(read_csv("s32_dual_prior_shrinkage.csv"))
    plot_frontier(receipt, read_csv("s33_causal_frontier.csv"), read_csv("s33_posthoc_topk_frontier.csv"))
    for path in sorted(OUT.glob("S3_*.png")):
        print(f"[图表] {path} ({path.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
