"""深度对比 V3.3 底座 vs v31_M2_ww：分季 LogLoss、7档校准误差、残差幅度漂移（零重训，只读诊断）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
for _p in (str(EXP_DIR), str(ROOT), str(ROOT / "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_jc_v33_big5 as base
import run_jc_v33_ww_explore as exp


def logloss_7(p7: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p7[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def logloss_1x2(p7: np.ndarray, y: np.ndarray) -> float:
    p1x2 = np.column_stack([p7[:, 4:].sum(1), p7[:, 3], p7[:, :3].sum(1)])
    y1x2 = np.where(y > 3, 0, np.where(y == 3, 1, 2))
    p = np.clip(p1x2[np.arange(len(y)), y1x2], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def main() -> None:
    df, _ = exp.load_or_build_explore_base()
    oof_v2 = pd.read_parquet(exp.OOF_OUT_PATH)
    oof_abl_path = EXP_DIR / "jc_v33_ablation_oof.parquet"
    v31 = pd.read_parquet(base.V31_OOF_PATH)

    # 对齐到共同 4,516 场
    v31 = v31.copy()
    v31["match_id"] = pd.to_numeric(v31["main_fixture_id"], errors="coerce").astype("Int64")
    v31 = v31.dropna(subset=["match_id"]).copy()
    v31["match_id"] = v31["match_id"].astype(np.int64)
    v31 = v31.drop_duplicates("match_id")

    m = df.merge(oof_v2, on="match_id", how="inner").merge(
        v31[["match_id", "M0", "M1", "M2_ww", "M2_mix", "M2_ww_lgb"]], on="match_id", how="inner"
    )
    if oof_abl_path.exists():
        o_abl = pd.read_parquet(oof_abl_path)
        keep_cols = ["match_id"] + [c for c in ("F0_full59_ens_l2_120", "F0_full59_lin_l2_120", "F0_full59_gbdt", "F2_slim18_ens_l2_120") if c in o_abl.columns]
        m = m.merge(o_abl[keep_cols], on="match_id", how="left")

    print(f"对齐场数: {len(m)} | 分季: {m['season_short'].value_counts().sort_index().to_dict()}")
    y = m["label7"].to_numpy(dtype=int)
    seasons = m["season_short"].to_numpy()

    models = [
        ("v31_M1(纯外盘泊松+DC)", "M1"),
        ("v31_M2_ww(老基线线性)", "M2_ww"),
        ("v31_M2_ww_lgb(老基线树)", "M2_ww_lgb"),
        ("Prior_1900(仅B365-1X2)", "Prior_1900"),
        ("Prior_V2(AH+GL+DC)", "Prior_V2"),
        ("V2_lin_l2_120(新线性)", "V2_lin_l2_120"),
        ("V2_gbdt(新树模型)", "V2_gbdt"),
        ("V2_ens_l2_120(新融合)", "V2_ens_l2_120"),
    ]
    for c in ("F0_full59_lin_l2_120", "F0_full59_gbdt", "F0_full59_ens_l2_120"):
        if c in m.columns:
            models.append((c, c))

    print("\n=== 一、分赛季 7档 LogLoss（越低越好）===")
    print("模型 | 23/24 | 24/25 | 25/26 | Dev汇总 | 26/27 | 26/27 vs v31_M2_ww")
    p_v31_26 = np.stack(m.loc[seasons == "26/27", "M2_ww"].to_numpy())
    y_26 = y[seasons == "26/27"]
    ll_v31_26 = logloss_7(p_v31_26, y_26)

    for name, col in models:
        if col not in m.columns:
            continue
        p7 = np.stack(m[col].to_numpy())
        vals = []
        for s in ("23/24", "24/25", "25/26"):
            mask = seasons == s
            vals.append(f"{logloss_7(p7[mask], y[mask]):.5f}")
        dev_m = np.isin(seasons, ("23/24", "24/25", "25/26"))
        oos_m = seasons == "26/27"
        ll_dev = logloss_7(p7[dev_m], y[dev_m])
        ll_oos = logloss_7(p7[oos_m], y[oos_m])
        print(f"{name} | {' | '.join(vals)} | {ll_dev:.5f} | {ll_oos:.5f} | {ll_oos - ll_v31_26:+.5f}")

    p_pr19_all = m[[f"prior_{k}" for k in range(7)]].to_numpy(dtype=float)
    p_pr2_all = m[[f"prior_v2_{k}" for k in range(7)]].to_numpy(dtype=float) if "prior_v2_0" in m.columns else p_pr19_all

    print("\n=== 二、26/27 (490场) 按真实净胜球 7 档拆解 LogLoss 差值 (V2_ens - v31_M2_ww，正=V3.3更差) ===")
    p_v2 = np.stack(m.loc[seasons == "26/27", "V2_ens_l2_120"].to_numpy())
    p_v2_lin = np.stack(m.loc[seasons == "26/27", "V2_lin_l2_120"].to_numpy())
    p_v2_gbdt = np.stack(m.loc[seasons == "26/27", "V2_gbdt"].to_numpy())
    p_pr19 = p_pr19_all[seasons == "26/27"]
    p_m1 = np.stack(m.loc[seasons == "26/27", "M1"].to_numpy())
    lbls = ["<=-3", "-2", "-1", "0(平)", "+1", "+2", ">=+3"]
    print("档位 | 场数 | 实际占比 | v31均概率 | V2_ens均概率 | V2_ens-v31 LL贡献 | V2_gbdt-v31 LL贡献 | Prior19-v31M1 LL贡献")
    n26 = len(y_26)
    for k in range(7):
        mk = y_26 == k
        c = int(mk.sum())
        d_ens = float((-np.log(np.clip(p_v2[mk, k], 1e-12, 1)) + np.log(np.clip(p_v31_26[mk, k], 1e-12, 1))).sum() / n26)
        d_gbdt = float((-np.log(np.clip(p_v2_gbdt[mk, k], 1e-12, 1)) + np.log(np.clip(p_v31_26[mk, k], 1e-12, 1))).sum() / n26)
        d_pr = float((-np.log(np.clip(p_pr19[mk, k], 1e-12, 1)) + np.log(np.clip(p_m1[mk, k], 1e-12, 1))).sum() / n26)
        print(f"{lbls[k]} | {c} | {c/n26*100:.1f}% | {p_v31_26[:,k].mean()*100:.2f}% | {p_v2[:,k].mean()*100:.2f}% | {d_ens:+.5f} | {d_gbdt:+.5f} | {d_pr:+.5f}")

    print("\n=== 三、残差幅度漂移审计：各季 mean(|p_model - p_prior|)（查为什么出单率 23/24->26/27 上浮超50%）===")
    p_pr_all = p_pr2_all
    p_m1_all = np.stack(m["M1"].to_numpy())
    for name, col, ref_p in (
        ("v31_M2_ww vs v31_M1", "M2_ww", p_m1_all),
        ("V2_lin_l2_120 vs Prior_V2", "V2_lin_l2_120", p_pr_all),
        ("V2_gbdt vs Prior_V2", "V2_gbdt", p_pr_all),
        ("V2_ens_l2_120 vs Prior_V2", "V2_ens_l2_120", p_pr_all),
        ("F0_lin vs Prior_1900", "F0_full59_lin_l2_120", p_pr19_all),
        ("F0_gbdt vs Prior_1900", "F0_full59_gbdt", p_pr19_all),
    ):
        if col not in m.columns:
            continue
        p7 = np.stack(m[col].to_numpy())
        diffs = []
        for s in ("23/24", "24/25", "25/26", "26/27"):
            mk = seasons == s
            d1 = np.abs(p7[mk, 4:].sum(1) - ref_p[mk, 4:].sum(1)).mean() * 100
            d7 = np.abs(p7[mk] - ref_p[mk]).mean() * 100
            diffs.append(f"{s}:1X2={d1:.2f}pp/7档={d7:.2f}pp")
        print(f"{name:28s} | {' | '.join(diffs)}")

    print("\n=== 四、26/27 先验对比：v31_M1 vs Prior_1900 / Prior_V2 1X2 预测差 ===")
    p_pr2_26 = p_pr2_all[seasons == "26/27"]
    for nm, pp in (("v31_M1", p_m1), ("v31_M2_ww", p_v31_26), ("Prior_1900", p_pr19), ("Prior_V2", p_pr2_26), ("V2_lin", p_v2_lin), ("V2_gbdt", p_v2_gbdt)):
        print(f"{nm:12s} | 7档LL={logloss_7(pp, y_26):.5f} | 1X2_LL={logloss_1x2(pp, y_26):.5f} | 均值H/D/A={pp[:,4:].sum(1).mean()*100:.2f}%/{pp[:,3].mean()*100:.2f}%/{pp[:,:3].sum(1).mean()*100:.2f}%")
    print(f"{'实际赛果':12s} | H/D/A={(y_26>3).mean()*100:.2f}%/{(y_26==3).mean()*100:.2f}%/{(y_26<3).mean()*100:.2f}%")


if __name__ == "__main__":
    main()
