"""只读统计传统足彩（任 9 / 任 14）按域（M1 / M1+M2 / 主库全桥接 / 有效外盘赔率）与季节（常规季 vs 夏休期 6-7 月）的覆盖率。"""
from __future__ import annotations

import os
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
ZC_PATH = ROOT / "research/experiments/EXP-JC-v32-FULL-ECO/input/zc.parquet"


def main() -> None:
    zc = pd.read_parquet(ZC_PATH)
    print(f"[zc.parquet] 总行数={len(zc)}, 总期数={zc['draw_num'].nunique()}, 列={list(zc.columns)}\n")

    # 取每期最早比赛日或销售日确定月份
    date_col = next((c for c in ("sale_end_time", "decision_date", "match_date", "kickoff_utc") if c in zc.columns), None)
    zc["_dt"] = pd.to_datetime(zc[date_col], format="mixed", errors="coerce")
    draw_dt = zc.groupby("draw_num")["_dt"].min()

    # 判断每场是否属于各覆盖层级
    bridged = zc["main_fixture_id"].notna() if "main_fixture_id" in zc.columns else pd.Series(False, index=zc.index)
    dom = zc["domain"].fillna("OTHER") if "domain" in zc.columns else pd.Series("OTHER", index=zc.index)

    # 检查外盘赔率列（ww_h/ww_d/ww_a）
    has_ww = (
        (zc["ww_h"] > 1) & (zc["ww_d"] > 1) & (zc["ww_a"] > 1)
        if {"ww_h", "ww_d", "ww_a"}.issubset(zc.columns)
        else pd.Series(False, index=zc.index)
    )

    zc["is_m1"] = bridged & (dom == "M1")
    zc["is_m12"] = bridged & dom.isin(("M1", "M2"))
    zc["is_bridge"] = bridged
    zc["is_ww"] = has_ww
    zc["is_m2_only"] = bridged & (dom == "M2")

    g = zc.groupby("draw_num").agg(
        total=("draw_num", "size"),
        n_m1=("is_m1", "sum"),
        n_m2=("is_m2_only", "sum"),
        n_m12=("is_m12", "sum"),
        n_bridge=("is_bridge", "sum"),
        n_ww=("is_ww", "sum"),
    )
    g["dt"] = draw_dt
    g["month"] = g["dt"].dt.month
    g["period"] = np.where(g["month"].isin((6, 7)), "夏休期(6-7月)", "常规季(8-5月)")

    print("=== 一、传统足彩 任 9（单期 >= 9 场覆盖）与 任 14（单期 14/14 全覆盖）期数占比 ===")
    print("| 时段 | 总期数 | 纯M1 任9 | M1+M2 任9 | 主库全桥接 任9 | 有效赔率 任9 | 纯M1 任14 | M1+M2 任14 | 主库全桥接 任14 | 有效赔率 任14 |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for label, sub in [("全样本", g), ("常规季(8-5月)", g[g["period"] == "常规季(8-5月)"]), ("夏休期(6-7月)", g[g["period"] == "夏休期(6-7月)"])]:
        n = len(sub)
        def fmt(col: str, thr: int) -> str:
            c = int((sub[col] >= thr).sum())
            return f"{c} ({c/max(n,1)*100:.1f}%)"
        print(
            f"| {label} | {n} | {fmt('n_m1', 9)} | {fmt('n_m12', 9)} | {fmt('n_bridge', 9)} | {fmt('n_ww', 9)} | "
            f"{fmt('n_m1', 14)} | {fmt('n_m12', 14)} | {fmt('n_bridge', 14)} | {fmt('n_ww', 14)} |"
        )

    print("\n=== 二、按月份拆解（1–12 月：期数 / 场均 M1 / 场均 M2 / M1+M2 任9率 / 主库全桥接 任9率 / 任14率）===")
    print("| 月份 | 期数 | 场均 M1 | 场均 M2 | 场均全桥接 | 纯M1 任9 | M1+M2 任9 | 全桥接 任9 | 全桥接 任14 | 有效赔率 任14 |")
    print("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for m in range(1, 13):
        sub = g[g["month"] == m]
        n = len(sub)
        if n == 0:
            continue
        print(
            f"| {m:02d}月 | {n} | {sub['n_m1'].mean():.1f} | {sub['n_m2'].mean():.1f} | {sub['n_bridge'].mean():.1f} | "
            f"{(sub['n_m1']>=9).mean()*100:.1f}% | {(sub['n_m12']>=9).mean()*100:.1f}% | "
            f"{(sub['n_bridge']>=9).mean()*100:.1f}% | {(sub['n_bridge']>=14).mean()*100:.1f}% | {(sub['n_ww']>=14).mean()*100:.1f}% |"
        )

    # 看看夏休期（6-7月）足彩都是什么联赛构成
    zc["month"] = zc["draw_num"].map(g["month"])
    summer = zc[zc["month"].isin((6, 7))]
    lg_col = "league_name" if "league_name" in zc.columns else ("league" if "league" in zc.columns else None)
    if lg_col:
        print(f"\n=== 三、夏休期（6-7 月，共 {g[g['month'].isin((6,7))].shape[0]} 期 / {len(summer)} 场）Top 12 赛事分布 ===")
        vc = summer[lg_col].value_counts().head(12)
        for k, v in vc.items():
            br = summer[summer[lg_col] == k]["is_bridge"].mean() * 100
            ww = summer[summer[lg_col] == k]["is_ww"].mean() * 100
            print(f"  {k:16s}: {v:4d} 场 ({v/len(summer)*100:5.1f}%) | 主库桥接={br:5.1f}% | 有效外盘赔率={ww:5.1f}%")

    # 看看常规季（8-5月）足彩 Top 12 赛事与 M2 占比
    reg = zc[~zc["month"].isin((6, 7))]
    if lg_col:
        print(f"\n=== 四、常规季（8-5 月，共 {g[~g['month'].isin((6,7))].shape[0]} 期 / {len(reg)} 场）Top 12 赛事分布 ===")
        vc = reg[lg_col].value_counts().head(12)
        for k, v in vc.items():
            br = reg[reg[lg_col] == k]["is_bridge"].mean() * 100
            ww = reg[reg[lg_col] == k]["is_ww"].mean() * 100
            print(f"  {k:16s}: {v:4d} 场 ({v/len(reg)*100:5.1f}%) | 主库桥接={br:5.1f}% | 有效外盘赔率={ww:5.1f}%")


if __name__ == "__main__":
    main()
