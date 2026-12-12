"""快速测算主任总进球数：双选(2球)命中率天花板 vs 三选(3球)能否达到 65%+ 命中率及对应赔率/ROI。"""
from __future__ import annotations

import numpy as np
import pandas as pd
from run_jc_v33_ttg import DEV_SEASONS, REF_SEASON, TTG_COLS, load_aligned_ttg_dataset


def dutch_odds(odds_list: list[float]) -> float:
    inv = sum(1.0 / o for o in odds_list)
    return 1.0 / inv if inv > 0 else 0.0


def eval_k_subset(df: pd.DataFrame, p_mat: np.ndarray, k_size: int, p_thrs: list[float]) -> None:
    odds = df[TTG_COLS].to_numpy(dtype=float)
    y = df["y_ttg"].to_numpy(dtype=int)
    if k_size == 2:
        combos = [(i, i + 1) for i in range(7)]
    else:
        combos = [(i, i + 1, i + 2) for i in range(6)]

    # 每场选理论命中率最高的相邻 k 球组合
    best_p = np.zeros(len(df))
    best_o = np.zeros(len(df))
    best_hit = np.zeros(len(df), dtype=int)
    best_lbl = []
    for i in range(len(df)):
        bp = -1.0
        bc = None
        for c in combos:
            pc = float(sum(p_mat[i, k] for k in c))
            if pc > bp:
                bp = pc
                bc = c
        best_p[i] = bp
        best_o[i] = dutch_odds([odds[i, k] for k in bc])
        best_hit[i] = int(y[i] in bc)
        best_lbl.append("/".join(str(k) for k in bc))

    dev_m = df["season_short"].isin(DEV_SEASONS).to_numpy()
    ref_m = (df["season_short"] == REF_SEASON).to_numpy()

    print(f"\n=== {k_size} 球相邻复选（每场取最高命中率组合）| 最高理论概率 Dev={best_p[dev_m].max()*100:.1f}% ===")
    print("p_thr | Dev注数 | Dev命中率 | Dev均赔 | DevROI | 主力组合 | 26/27注数 | 26/27命中 | 26/27ROI")
    for thr in p_thrs:
        md = dev_m & (best_p >= thr)
        mr = ref_m & (best_p >= thr)
        nd = int(md.sum())
        nr = int(mr.sum())
        if nd == 0:
            print(f">={thr*100:4.0f}% | 0 | - | - | - | - | {nr} | - | -")
            continue
        hd = float(best_hit[md].mean())
        od = float(best_o[md].mean())
        pnl_d = np.where(best_hit[md] == 1, best_o[md] - 1.0, -1.0)
        roid = float(pnl_d.mean())
        top_lbl = pd.Series([best_lbl[i] for i in np.where(md)[0]]).value_counts().head(2).to_dict()
        if nr > 0:
            hr = float(best_hit[mr].mean())
            pnl_r = np.where(best_hit[mr] == 1, best_o[mr] - 1.0, -1.0)
            roir = f"{float(pnl_r.mean())*100:+.2f}%"
            hrs = f"{hr*100:.1f}%"
        else:
            hrs, roir = "-", "-"
        print(f">={thr*100:4.0f}% | {nd:5d} | {hd*100:6.2f}% | {od:5.2f} | {roid*100:+6.2f}% | {top_lbl} | {nr:4d} | {hrs} | {roir}")


def main() -> None:
    df = load_aligned_ttg_dataset()
    if "team_played_min" in df.columns:
        r5 = df[pd.to_numeric(df["team_played_min"], errors="coerce") + 1 >= 5].reset_index(drop=True)
    else:
        r5 = df.reset_index(drop=True)
    p_ww = r5[[f"p_ww_{k}" for k in range(8)]].to_numpy(dtype=float)
    eval_k_subset(r5, p_ww, 2, [0.44, 0.48, 0.50, 0.52, 0.54, 0.56])
    eval_k_subset(r5, p_ww, 3, [0.60, 0.64, 0.66, 0.68, 0.70, 0.72])


if __name__ == "__main__":
    main()
