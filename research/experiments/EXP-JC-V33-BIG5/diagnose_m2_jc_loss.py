"""深度诊断 M2 五联赛(英冠/葡超/荷甲/德乙/法乙) 在主任 2 串 1 上亏损的根因：
1. 校准偏差：预测概率 p_pred vs 实际命中率 hit_rate（按联赛、按玩法、按是否入选票）；
2. 主任抽水对比：M1 vs M2 的 19:00 主任 HAD / HHAD 返还率与外盘隐含差；
3. 换 M2 底座对比：Prior_V2(纯先验) vs A_calibrated(v32) vs M2_lin_l2_120 vs M2 温度校准版；
4. 检查 EXP-V33-M2-FULL20/full20_dataset.parquet 有哪些现成高阶特征可用于单独训练 M2。
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
ECO_DIR = ROOT / "research/experiments/EXP-JC-v32-FULL-ECO"
for _p in (str(EXP_DIR), str(ECO_DIR), str(ROOT), str(ROOT / "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_jc_v33_big5 as base
import run_jc_v33_ablation as abl
import run_jc_v33_ww_explore as exp
import run_m1_m2_jc_v33 as m12
import explore_cap_and_low_odds as ex_cap
import margin_model as mm


def had_payout(df: pd.DataFrame, prefix: str) -> np.ndarray:
    q = mm.quotes(df, prefix)
    valid = (np.isfinite(q) & (q > 1)).all(axis=1)
    out = np.full(len(df), np.nan)
    out[valid] = 1.0 / (1.0 / q[valid]).sum(axis=1)
    return out


def main() -> None:
    jc_raw = pd.read_parquet(ECO_DIR / "input/jc.parquet")
    eligible = (
        jc_raw.main_fixture_id.notna()
        & jc_raw.domain.isin(("M1", "M2"))
        & ~jc_raw.early_excluded.fillna(True)
        & ~jc_raw.sale_weekday_mismatch
        & ~jc_raw.bridge_duplicate
        & ~jc_raw.official_score_conflict
        & jc_raw.is_cancel.fillna(0).eq(0)
        & jc_raw[["home_goals", "away_goals"]].notna().all(axis=1)
        & (mm.quotes(jc_raw, "ww") > 1).all(axis=1)
        & ((mm.quotes(jc_raw, "cutoff_had") > 1).all(axis=1) | (mm.quotes(jc_raw, "cutoff_hhad") > 1).all(axis=1))
    )
    jc = jc_raw.loc[eligible].copy()
    jc["main_fixture_id"] = jc["main_fixture_id"].astype(np.int64)
    jc["match_id"] = jc["match_id"].astype(np.int64)
    tpm = m12.load_team_played_min_all_leagues()
    jc = jc.merge(tpm, on="main_fixture_id", how="left")

    # 1. M1 vs M2 主任返还率 & 外盘返还率对比
    jc_dev = jc[jc["season"].isin(base.DEV_SEASONS)].copy()
    jc_dev = abl.apply_round_guard(jc_dev, 5)
    print("=== 一、M1 vs M2 19:00 主任与外盘返还率对比 (Dev, R5+) ===")
    for dom in ("M1", "M2"):
        sub = jc_dev[jc_dev["domain"] == dom]
        p_had = np.nanmean(had_payout(sub, "cutoff_had")) * 100
        p_hhad = np.nanmean(had_payout(sub, "cutoff_hhad")) * 100
        p_ww = np.nanmean(had_payout(sub, "ww")) * 100
        print(f"  {dom} ({len(sub):4d}场) | 主任HAD返还率={p_had:.2f}% | 主任HHAD返还率={p_hhad:.2f}% | 外盘1X2返还率={p_ww:.2f}%")

    # 2. 重建 M2 的 Prior_V2, M2_lin_l2_120, 并拼上 v32 的 A_calibrated
    m2 = jc[jc["domain"] == "M2"].copy().reset_index(drop=True)
    prior_v2_m2, lh_m2, la_m2, X_m2 = m12.build_m2_prior_and_features(m2)
    m2_preds = m12.fit_m2_rolling_linear(m2, prior_v2_m2, X_m2, l2_list=(1.20,))
    m2["Prior_V2"] = list(prior_v2_m2)
    m2["M2_lin_l2_120"] = list(m2_preds["M2_lin_l2_120"])
    m2["v2_lh"] = lh_m2
    m2["v2_la"] = la_m2

    eco_oof = pd.read_parquet(ECO_DIR / "outputs/jc_model_oof.parquet")[["main_fixture_id", "A_calibrated"]]
    m2 = m2.merge(eco_oof, on="main_fixture_id", how="left")

    # M1 基准用于同口径对比
    df_m1, _ = exp.load_or_build_explore_base()
    oof_m1 = pd.read_parquet(exp.OOF_OUT_PATH)
    m1_map = df_m1[["match_id", "prior_lh", "prior_la"]].merge(oof_m1[["match_id", "V2_lin_l2_120"]], on="match_id", how="inner")
    m1_map = m1_map.rename(columns={"match_id": "main_fixture_id", "prior_lh": "v2_lh", "prior_la": "v2_la", "V2_lin_l2_120": "M2_lin_l2_120"})
    m1 = jc[jc["domain"] == "M1"].merge(m1_map, on="main_fixture_id", how="inner")

    m1_dev = abl.apply_round_guard(m1[m1["season"].isin(base.DEV_SEASONS)], 5).reset_index(drop=True)
    m2_dev = abl.apply_round_guard(m2[m2["season"].isin(base.DEV_SEASONS)], 5).reset_index(drop=True)

    # 3. 候选单腿级别：预测概率 vs 实际命中率 vs 理论EV vs 实际ROI（单腿 EV >= -0.05，也就是容易进 2 串 1 的腿！）
    print("\n=== 二、高价值候选单腿校准诊断 (Dev, R5+, 单腿赔率>=1.25, 单腿EV>=-0.04) ===")
    for tag, frame, col in [("M1 (V2_lin_l2_120)", m1_dev, "M2_lin_l2_120"),
                            ("M2 (M2_lin_l2_120)", m2_dev, "M2_lin_l2_120"),
                            ("M2 (Prior_V2纯先验)", m2_dev, "Prior_V2"),
                            ("M2 (v32 A_calibrated)", m2_dev.dropna(subset=["A_calibrated"]).reset_index(drop=True), "A_calibrated")]:
        lhc = "v2_lh"
        lac = "v2_la"
        legs = ex_cap.build_legs(frame, col, lhc, lac, 1.25)
        legs = legs.merge(frame[["main_fixture_id", "league_name"]], on="main_fixture_id", how="left")
        hi = legs[legs["ev"] >= -0.04].copy()
        hi["pnl"] = np.where(hi["hit"], hi["odds"] - 1.0, -1.0)
        print(f"\n[{tag}] 高价值腿={len(hi)}条 | 预测均概率={hi['probability'].mean()*100:.2f}% | 实际命中={hi['hit'].mean()*100:.2f}% | "
              f"偏差(实-预)={(hi['hit'].mean()-hi['probability'].mean())*100:+.2f}pp | 理论EV={hi['ev'].mean()*100:+.2f}% | 实水ROI={hi['pnl'].mean()*100:+.2f}% | PnL={hi['pnl'].sum():+.2f}")
        if tag == "M2 (M2_lin_l2_120)":
            print("  -- 按玩法拆解 (M2 高价值腿 EV>=-0.04):")
            for opt, g in hi.groupby("option"):
                print(f"     {opt:12s} | {len(g):3d}条 | 预{g['probability'].mean()*100:5.1f}% vs 实{g['hit'].mean()*100:5.1f}% ({(g['hit'].mean()-g['probability'].mean())*100:+5.1f}pp) | 均赔{g['odds'].mean():.2f} | 实ROI{g['pnl'].mean()*100:+6.1f}% | PnL{g['pnl'].sum():+6.2f}")
            print("  -- 按联赛拆解 (M2 高价值腿 EV>=-0.04):")
            for lg, g in hi.groupby("league_name"):
                print(f"     {lg:10s} | {len(g):3d}条 | 预{g['probability'].mean()*100:5.1f}% vs 实{g['hit'].mean()*100:5.1f}% ({(g['hit'].mean()-g['probability'].mean())*100:+5.1f}pp) | 均赔{g['odds'].mean():.2f} | 实ROI{g['pnl'].mean()*100:+6.1f}% | PnL{g['pnl'].sum():+6.2f}")

    # 4. 看看 M2 全量单腿（不筛 EV，只看赔率>=1.25）是不是本身就系统性高估，还是只在“看起来有正EV”的腿上翻车（赢家诅咒/报价滞后假象）？
    print("\n=== 三、M2 全量单腿(不筛EV) vs 高EV腿 对比 (排查是否赢家诅咒/假正EV) ===")
    legs_m2 = ex_cap.build_legs(m2_dev, "M2_lin_l2_120", "v2_lh", "v2_la", 1.25)
    legs_m2["pnl"] = np.where(legs_m2["hit"], legs_m2["odds"] - 1.0, -1.0)
    legs_m1 = ex_cap.build_legs(m1_dev, "M2_lin_l2_120", "v2_lh", "v2_la", 1.25)
    legs_m1["pnl"] = np.where(legs_m1["hit"], legs_m1["odds"] - 1.0, -1.0)
    for dom, ldf in [("M1", legs_m1), ("M2", legs_m2)]:
        print(f"  [{dom}] 全量单腿({len(ldf)}条): 预{ldf['probability'].mean()*100:.2f}% vs 实{ldf['hit'].mean()*100:.2f}% (偏{(ldf['hit'].mean()-ldf['probability'].mean())*100:+.2f}pp)")
        for lo, hi_e in [(-0.20, -0.10), (-0.10, -0.04), (-0.04, 0.00), (0.00, 0.05), (0.05, 1.0)]:
            g = ldf[(ldf["ev"] >= lo) & (ldf["ev"] < hi_e)]
            if len(g):
                print(f"     EV[{lo:+.2f},{hi_e:+.2f}) | {len(g):4d}条 | 预{g['probability'].mean()*100:5.1f}% vs 实{g['hit'].mean()*100:5.1f}% (偏{(g['hit'].mean()-g['probability'].mean())*100:+5.1f}pp) | 理论EV{g['ev'].mean()*100:+5.1f}% | 实ROI{g['pnl'].mean()*100:+6.1f}%")

    # 5. 检查 EXP-V33-M2-FULL20/full20_dataset.parquet 的可用特征数与覆盖
    f20_path = ROOT / "research/experiments/EXP-V33-M2-FULL20/full20_dataset.parquet"
    if f20_path.exists():
        import pyarrow.parquet as pq
        sch = pq.read_schema(f20_path)
        print(f"\n=== 四、EXP-V33-M2-FULL20/full20_dataset.parquet 列数={len(sch.names)} ===")
        print("  样本列前40个:", sch.names[:40])


if __name__ == "__main__":
    main()
