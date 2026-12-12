"""M1 五大联赛 Prior_V2 + 纯结构化线性 (l2=0.20/0.30/0.50/0.80/1.20) 36 窗因果验证（主任 2 串 1 基准）。"""

from __future__ import annotations

import os
for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
for _p in (str(EXP_DIR), str(ROOT), str(ROOT / "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_jc_v33_big5 as base
import run_jc_v33_ablation as abl
import run_jc_v33_ww_explore as exp
from model.core.antisym import compute_time_weights

L2_GRID = (0.20, 0.30, 0.50, 0.80, 1.20)
_WDATA: dict = {}


def init_w(payload: dict) -> None:
    base.set_below_normal_priority()
    _WDATA.clear()
    _WDATA.update(payload)


def solve_lin_window(wid: str) -> tuple[str, np.ndarray, dict[str, np.ndarray]]:
    d = _WDATA
    start_ns = d["win_start"][wid]
    va_idx = d["win_indices"][wid]
    tr_idx = np.flatnonzero(d["ready_ns"] < start_ns)
    if len(va_idx) == 0 or len(tr_idx) < 300:
        return wid, va_idx, {}
    assert int(d["ready_ns"][tr_idx].max()) < start_ns
    assert int(d["ko_ns"][va_idx].min()) >= start_ns

    logp_tr = d["logp_v2"][tr_idx]
    logp_va = d["logp_v2"][va_idx]
    y_tr = d["y"][tr_idx]
    ref_round = float(d["rel_round"][tr_idx].max()) + 1.0
    sw = compute_time_weights(d["rel_round"][tr_idx], ref_round=ref_round, decay=base.DECAY)
    X_tr, X_va = base.standardize_train_valid(d["X"][tr_idx], d["X"][va_idx])

    preds = {}
    for l2 in L2_GRID:
        tag = f"V2_lin_l2_{int(round(l2 * 100)):03d}"
        preds[tag] = base.fit_structured_linear(logp_tr, X_tr, y_tr, sw, logp_va, X_va, l2=l2)
    return wid, va_idx, preds


def ll7(p7: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(p7[np.arange(len(y)), y], 1e-12, 1.0))))


def main() -> None:
    t0 = time.time()
    df, ww_cols = exp.load_or_build_explore_base()
    lh_mkt, la_mkt = exp.solve_ah_gl_lambdas(df)
    p7_ahgl_dc = exp.lambdas_to_7probs(lh_mkt, la_mkt, rho=-0.05)
    p7_cons, _ = exp.build_multi_1x2_consensus(df)
    prior_v2 = base.blend_log_probs([p7_ahgl_dc, p7_cons])
    df["Prior_V2"] = list(prior_v2)

    eval_mask = df["season_short"].isin((*base.DEV_SEASONS, base.REF_SEASON))
    windows = sorted(df.loc[eval_mask, "window"].unique().tolist())
    win_start = {w: int(pd.Timestamp(f"{w}-01", tz="UTC").value) for w in windows}
    win_indices = {w: df.index[df["window"] == w].to_numpy() for w in windows}

    model_names = [f"V2_lin_l2_{int(round(l2 * 100)):03d}" for l2 in L2_GRID]
    payload = {
        "logp_v2": np.log(np.clip(prior_v2, 1e-12, 1.0)),
        "y": df["label7"].to_numpy(dtype=int),
        "ready_ns": df["ready_ns"].to_numpy(dtype=np.int64),
        "ko_ns": df["ko_ns"].to_numpy(dtype=np.int64),
        "rel_round": df["rel_round"].to_numpy(dtype=float),
        "win_start": win_start,
        "win_indices": win_indices,
        "X": df[ww_cols].to_numpy(dtype=np.float32),
    }
    oof_store = {m: np.full((len(df), 7), np.nan, dtype=float) for m in model_names}
    ordered = sorted(windows, key=lambda w: int((df["ready_ns"].to_numpy() < win_start[w]).sum()), reverse=True)
    with ProcessPoolExecutor(max_workers=base.MAX_WORKERS, initializer=init_w, initargs=(payload,)) as ex:
        futs = [ex.submit(solve_lin_window, w) for w in ordered]
        for fut in as_completed(futs):
            wid, va_idx, preds = fut.result()
            for m, arr in preds.items():
                oof_store[m][va_idx] = arr

    for m in model_names:
        df[m] = list(oof_store[m])
    print(f"[36窗纯线性训练完成] {len(L2_GRID)}档l2, 耗时={time.time()-t0:.2f}s", flush=True)

    # 对齐到共同 4,516 场主任表
    v31 = pd.read_parquet(base.V31_OOF_PATH).copy()
    v31["match_id"] = pd.to_numeric(v31["main_fixture_id"], errors="coerce").astype("Int64")
    v31 = v31.dropna(subset=["match_id"]).copy()
    v31["match_id"] = v31["match_id"].astype(np.int64)
    v31 = v31.drop_duplicates("match_id")

    jc = v31.merge(
        df[["match_id", "team_played_min", "Prior_V2", "prior_lh", "prior_la", *model_names]],
        on="match_id",
        how="inner",
    )
    jc["v31_M2_ww"] = jc["M2_ww"]
    y = (jc["home_goals"] - jc["away_goals"]).astype(int).clip(-3, 3).to_numpy() + 3
    seasons = jc["season"].to_numpy()
    p_pr2 = np.stack(jc["Prior_V2"].to_numpy())
    p_m1 = np.stack(jc["M1"].to_numpy())

    print(f"\n=== 一、共同五大 ({len(jc)}场) 分季 7档 LogLoss + 平均残差幅度 ===")
    print("模型 | 23/24 | 24/25 | 25/26 | Dev汇总 | 26/27 | 残差幅度(23/24->26/27)")
    for mcol, ref_p in [("v31_M2_ww", p_m1), ("Prior_V2", p_pr2), *[(m, p_pr2) for m in model_names]]:
        p7 = np.stack(jc[mcol].to_numpy())
        s_lls = [f"{ll7(p7[seasons == s], y[seasons == s]):.5f}" for s in ("23/24", "24/25", "25/26")]
        dev_m = np.isin(seasons, base.DEV_SEASONS)
        oos_m = seasons == base.REF_SEASON
        d23 = np.abs(p7[seasons == "23/24"] - ref_p[seasons == "23/24"]).mean() * 100
        d26 = np.abs(p7[seasons == "26/27"] - ref_p[seasons == "26/27"]).mean() * 100
        print(f"{mcol:15s} | {' | '.join(s_lls)} | {ll7(p7[dev_m], y[dev_m]):.5f} | {ll7(p7[oos_m], y[oos_m]):.5f} | {d23:.2f}pp -> {d26:.2f}pp")

    # 主任 2 串 1 评估 (R5+)
    jc_r5 = abl.apply_round_guard(jc, 5).reset_index(drop=True)
    days_all = jc[["decision_date", "season"]].drop_duplicates().copy()
    iso = pd.to_datetime(days_all["decision_date"]).dt.isocalendar()
    days_all["week"] = iso.year.astype(str) + "-" + iso.week.astype(str).str.zfill(2)

    print("\n=== 二、主任 2 串 1 (R5+, 单腿>=1.25, 总赔>=1.80, 无单平) 14列标准对比 ===")
    print("模型 | 轮次 | 档位 | Dev注数 | Dev周均 | Dev命中 | Dev均赔 | Dev实水PnL | Dev日回撤 | DevROI | 连黑单 | 连亏日 | 26/27注数 | 26/27PnL")
    all_rows = []
    for mcol in ["v31_M2_ww", *model_names]:
        lh_c = "lh" if mcol == "v31_M2_ww" else "prior_lh"
        la_c = "la" if mcol == "v31_M2_ww" else "prior_la"
        rows = abl.eval_parlay_model(jc_r5, mcol, lh_c, la_c, days_all, "R5+")
        all_rows.extend(rows)
        by_tier: dict[str, dict[str, dict]] = {}
        for r in rows:
            by_tier.setdefault(r["tier"], {})[r["scope"]] = r
        for tier, sc_map in by_tier.items():
            d, o = sc_map["Dev"], sc_map["26/27"]
            hr = f"{d['hit_rate']*100:.1f}%" if np.isfinite(d["hit_rate"]) else "-"
            ao = f"{d['average_odds']:.2f}" if np.isfinite(d["average_odds"]) else "-"
            roi = f"{d['roi']*100:+.2f}%" if np.isfinite(d["roi"]) else "-"
            print(
                f"{mcol} | R5+ | {tier} | {d['bets']} | {d['bets_per_week']:.2f} | "
                f"{hr} | {ao} | {d['profit']:+.2f} | {d['max_daily_drawdown']:.2f} | "
                f"{roi} | {d['longest_losing_bets']} | {d['longest_losing_days']} | {o['bets']} | {o['profit']:+.2f}"
            )

    print("\n=== 三、固定基准档(p≥0.35,EV≥-0.06,cap1) R5+ 分季逐年明细与出单率 ===")
    s_counts = {s: int((jc_r5["season"] == s).sum()) for s in ("23/24", "24/25", "25/26", "26/27")}
    for mcol in ["v31_M2_ww", *model_names]:
        sub = [r for r in all_rows if r["model"] == mcol and r["tier"].startswith("固定基准")]
        sm = {r["scope"]: r for r in sub}
        parts = []
        for s in ("23/24", "24/25", "25/26", "26/27"):
            r = sm[s]
            rate = r["bets"] / max(s_counts[s], 1) * 100
            parts.append(f"{s}:{r['bets']}注({rate:.2f}%)/{r['profit']:+.2f}/DD{r['max_daily_drawdown']:.2f}")
        print(f"{mcol:15s} | {' | '.join(parts)}")


if __name__ == "__main__":
    main()
