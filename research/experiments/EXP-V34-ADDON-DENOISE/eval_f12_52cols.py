"""验证扩展线 52 列方案 F12_no_xbm4_tm3（去 4 个跨庄死/噪列 + 3 个 TM 伤停列）。

与已落盘的 denoise_oof.parquet（F0_full59 / F1_no_dead_xbm4 / F2_no_tm3）严格同窗、同 seed、同口径对照，
输出：
1. 第一层：纯模型概率精度（Dev LL7/LL3/Brier7 + 4 季 LL7）+ 纯 Top-K 裸选；
2. 第二层：jc_big5_2x1 Rule B 与 ww_win_dd 改良 2 完整指标 + 相对 F0 与 F1 的逐单新增/移除归因。
全程绝对只读，不修改任何数据库或生产文件。
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
JC_DIR = ROOT / "research" / "experiments" / "EXP-JC-V33-BIG5"
ABL_DIR = ROOT / "research" / "experiments" / "EXP-ADDON-ABLATION-TIME-TM"
for _p in (str(ROOT), str(ROOT / "code"), str(ROOT / "scripts"), str(JC_DIR), str(ABL_DIR), str(EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_addon_denoise_and_loo as mod
import run_jc_v33_ablation as abl
import run_jc_v33_big5 as base
from model.core.antisym import compute_time_weights

OUT_PARQUET = EXP_DIR / "f12_52cols_oof.parquet"
OUT_JSON = EXP_DIR / "f12_52cols_summary.json"

DROP_F12 = mod.DROP_DEAD_XBM | mod.DROP_TM  # 4 + 3 = 7 列 -> 52 列
_W: dict[str, Any] = {}


def _init_worker(payload: dict[str, Any]) -> None:
    mod._set_below_normal()
    _W.clear()
    _W.update(payload)
    abl.init_worker(payload)


def _solve_win(wid: str) -> tuple[str, np.ndarray, dict[str, np.ndarray], float]:
    t0 = time.perf_counter()
    d = _W
    start_ns = int(d["win_start"][wid])
    va_idx = d["win_indices"][wid]
    tr_idx = np.flatnonzero(d["ready_ns"] < start_ns)
    if len(va_idx) == 0 or len(tr_idx) < 300:
        return wid, va_idx, {}, time.perf_counter() - t0
    if int(d["ready_ns"][tr_idx].max()) >= start_ns or int(d["ko_ns"][va_idx].min()) < start_ns:
        raise AssertionError(f"{wid} 时间泄漏")

    logp_tr, logp_va = d["logp_v2"][tr_idx], d["logp_v2"][va_idx]
    y_tr = d["y"][tr_idx]
    sw = compute_time_weights(
        d["rel_round"][tr_idx],
        ref_round=float(d["rel_round"][tr_idx].max()) + 1.0,
        decay=base.DECAY,
    )
    cols = d["cols_52"]
    X_tr_raw, X_va_raw = d["X_all"][tr_idx][:, cols], d["X_all"][va_idx][:, cols]
    X_tr_std, X_va_std = base.standardize_train_valid(X_tr_raw, X_va_raw)
    lins = abl.fit_linear_l2_path(logp_tr, X_tr_std, y_tr, sw, logp_va, X_va_std, mod.L2_GRID)
    p_lgb = abl.fit_lgb_reg(logp_tr, X_tr_raw, y_tr, sw, logp_va, X_va_raw, seed=42)
    p_cat = abl.fit_cat_reg(logp_tr, X_tr_raw, y_tr, sw, logp_va, X_va_raw, seed=42)
    out = {
        "F12_no_xbm4_tm3__lin_avg": (lins[0.60] + lins[1.20] + lins[2.00]) / 3.0,
        "F12_no_xbm4_tm3__lin_120": lins[1.20],
        "F12_no_xbm4_tm3__ens": base.blend_log_probs([lins[1.20], p_lgb, p_cat]),
    }
    return wid, va_idx, out, time.perf_counter() - t0


def _diff_jc(l_base: pd.DataFrame, l_cand: pd.DataFrame, seasons: set[str]) -> dict[str, Any]:
    a = l_base[l_base["season"].isin(seasons)]
    b = l_cand[l_cand["season"].isin(seasons)]
    k0, k1 = set(a["pair_id"]), set(b["pair_id"])
    res = {}
    for tag, sub in [("common", a[a["pair_id"].isin(k0 & k1)]), ("removed", a[a["pair_id"].isin(k0 - k1)]), ("added", b[b["pair_id"].isin(k1 - k0)])]:
        n = len(sub)
        w = int(sub["ticket_hit"].sum()) if n else 0
        res[tag] = dict(n=n, w=w, l=n - w, wr=round(100.0 * w / max(n, 1), 1), pnl_1000=round(float(sub["pnl_u"].sum()) * 1000.0, 0) if n else 0.0)
    return res


def _diff_ww(l_base: pd.DataFrame, l_cand: pd.DataFrame, seasons: set[str]) -> dict[str, Any]:
    a = l_base[l_base["season"].isin(seasons)].copy()
    b = l_cand[l_cand["season"].isin(seasons)].copy()
    a["k"] = a["match_id"].astype(str) + "_" + a["option"].astype(str)
    b["k"] = b["match_id"].astype(str) + "_" + b["option"].astype(str)
    k0, k1 = set(a["k"]), set(b["k"])
    res = {}
    for tag, sub in [("common", a[a["k"].isin(k0 & k1)]), ("removed", a[a["k"].isin(k0 - k1)]), ("added", b[b["k"].isin(k1 - k0)])]:
        n = len(sub)
        w = int(sub["hit"].sum()) if n else 0
        res[tag] = dict(n=n, w=w, l=n - w, wr=round(100.0 * w / max(n, 1), 1), pnl_u=round(float(sub["pnl_u"].sum()), 2) if n else 0.0)
    return res


def main() -> int:
    t0 = time.perf_counter()
    print("[0/3] 加载离线缓存与历史 OOF...", flush=True)
    df, ww_cols = mod._load_cached_base()
    oof_prev = pd.read_parquet(mod.OUT_OOF)
    assert (df["match_id"].astype(np.int64).to_numpy() == oof_prev["match_id"].astype(np.int64).to_numpy()).all()

    b36 = df[["b365_1900_h", "b365_1900_d", "b365_1900_a"]].to_numpy(dtype=float)
    pin = df[["pin_1900_h", "pin_1900_d", "pin_1900_a"]].to_numpy(dtype=float)
    crn = df[["crn_1900_h", "crn_1900_d", "crn_1900_a"]].to_numpy(dtype=float)
    prior_v2, lh_mkt, la_mkt = mod.pa.build_prior_v2(
        b36, pin, crn,
        df["line"].to_numpy(dtype=float),
        df["hk_odds"].to_numpy(dtype=float) + 1.0,
        df["opp_hk_odds"].to_numpy(dtype=float) + 1.0,
        df["gl_line"].to_numpy(dtype=float),
        df["gl_hk_odds"].to_numpy(dtype=float) + 1.0,
        df["gl_opp_hk_odds"].to_numpy(dtype=float) + 1.0,
    )
    logp_v2 = np.log(np.clip(prior_v2, 1e-12, 1.0))

    cols_52 = [i for i, c in enumerate(ww_cols) if c not in DROP_F12]
    assert len(cols_52) == 52, f"期望 52 列，实际 {len(cols_52)}"

    win_indices: dict[str, np.ndarray] = {}
    win_start: dict[str, int] = {}
    for wid, grp in df.groupby("window", sort=True):
        if str(grp["season_short"].iloc[0]) not in (*mod.DEV_SEASONS, mod.REF_SEASON):
            continue
        win_indices[str(wid)] = grp.index.to_numpy(dtype=np.int64)
        ym = str(wid).split("_")[-1]
        win_start[str(wid)] = int(pd.Timestamp(f"{ym}-01T00:00:00Z").value)

    wids = sorted(win_indices.keys(), reverse=True)
    mnames = ("F12_no_xbm4_tm3__lin_avg", "F12_no_xbm4_tm3__lin_120", "F12_no_xbm4_tm3__ens")
    preds_f12 = {m: np.full((len(df), 7), np.nan, dtype=np.float64) for m in mnames}

    payload = {
        "X_all": df[ww_cols].to_numpy(dtype=np.float32),
        "cols_52": cols_52,
        "logp_v2": logp_v2,
        "y": df["label7"].to_numpy(dtype=int),
        "ready_ns": df["ready_ns"].to_numpy(dtype=np.int64),
        "ko_ns": df["ko_ns"].to_numpy(dtype=np.int64),
        "rel_round": df["rel_round"].to_numpy(dtype=float),
        "win_indices": win_indices,
        "win_start": win_start,
    }

    print(f"[1/3] 6 进程跑 36 窗 F12_no_xbm4_tm3 (52 列)...", flush=True)
    t_w = time.perf_counter()
    with ProcessPoolExecutor(max_workers=mod.MAX_WORKERS, initializer=_init_worker, initargs=(payload,)) as ex:
        futs = [ex.submit(_solve_win, w) for w in wids]
        done = 0
        for fut in as_completed(futs):
            wid, va_idx, out_w, sec = fut.result()
            done += 1
            for m, arr in out_w.items():
                preds_f12[m][va_idx] = arr
            if done % 6 == 0 or done == len(wids):
                el = time.perf_counter() - t_w
                eta = el * (len(wids) - done) / max(done, 1)
                print(f"  [{done}/{len(wids)}] 完成 {wid} ({sec:.1f}s), 累计 {el:.1f}s, 预计剩余 {eta:.1f}s", flush=True)

    save_d = {"match_id": df["match_id"].astype(np.int64)}
    for m in mnames:
        save_d[m] = list(preds_f12[m])
    pd.DataFrame(save_d).to_parquet(OUT_PARQUET, index=False)

    print("[2/3] 评测第一层纯模型精度与第二层业务线对比（F0 vs F1 vs F2 vs F12 vs F4）...", flush=True)
    # 加载竞彩源与去重集合
    jc_raw = pd.read_parquet(mod.JC_PARQUET_PATH)
    jc_m1 = jc_raw.loc[jc_raw["domain"].eq("M1")].copy()
    jc_m1["main_fixture_id_num"] = pd.to_numeric(jc_m1["main_fixture_id"], errors="coerce").astype("Int64")
    big5_ids = set(df.loc[df["season_short"].isin((*mod.DEV_SEASONS, mod.REF_SEASON)), "match_id"].astype(np.int64))
    jc_m1 = jc_m1.loc[jc_m1["main_fixture_id_num"].isin(big5_ids)].copy()
    had_ok = jc_m1[["cutoff_had_h", "cutoff_had_d", "cutoff_had_a"]].apply(pd.to_numeric, errors="coerce").gt(1.0).all(axis=1)
    hhad_ok = jc_m1[["cutoff_hhad_h", "cutoff_hhad_d", "cutoff_hhad_a"]].apply(pd.to_numeric, errors="coerce").gt(1.0).all(axis=1) & jc_m1["goal_line"].notna()
    jc_source = jc_m1.loc[
        (had_ok | hhad_ok)
        & ~jc_m1["is_cancel"].fillna(False)
        & ~jc_m1["early_excluded"].fillna(False)
        & ~jc_m1["sale_weekday_mismatch"].fillna(False)
        & ~jc_m1["bridge_duplicate"].fillna(False)
    ].drop_duplicates("main_fixture_id").copy()
    jc_source["main_fixture_id"] = jc_source["main_fixture_id_num"].astype(np.int64)

    v33_ids = mod.load_early_main_ids("v33")
    v34_ids = mod.load_early_main_ids("v34")

    jc_week_map = jc_source.assign(_w=pd.to_datetime(jc_source["decision_date"]).dt.strftime("%G-%V")).groupby("season")["_w"].nunique().to_dict()
    bjt = pd.to_datetime(df["kickoff_utc"], utc=True) + pd.Timedelta(hours=8)
    ww_week_map = pd.DataFrame({"season": df["season_short"], "w": (bjt - pd.Timedelta(hours=12)).dt.strftime("%G-%V")}).groupby("season")["w"].nunique().to_dict()
    jc_dev_weeks = sum(int(jc_week_map.get(s, 0)) for s in mod.DEV_SEASONS)
    ww_dev_weeks = sum(int(ww_week_map.get(s, 0)) for s in mod.DEV_SEASONS)

    compare_models = {
        "F0_full59__lin_avg": np.vstack(oof_prev["F0_full59__lin_avg"].to_numpy()),
        "F1_no_dead_xbm4__lin_avg": np.vstack(oof_prev["F1_no_dead_xbm4__lin_avg"].to_numpy()),
        "F2_no_tm3__lin_avg": np.vstack(oof_prev["F2_no_tm3__lin_avg"].to_numpy()),
        "F12_no_xbm4_tm3__lin_avg": preds_f12["F12_no_xbm4_tm3__lin_avg"],
        "F4_clean48__lin_avg": np.vstack(oof_prev["F4_clean48__lin_avg"].to_numpy()),
        "F0_full59__ens": np.vstack(oof_prev["F0_full59__ens"].to_numpy()),
        "F1_no_dead_xbm4__ens": np.vstack(oof_prev["F1_no_dead_xbm4__ens"].to_numpy()),
        "F2_no_tm3__ens": np.vstack(oof_prev["F2_no_tm3__ens"].to_numpy()),
        "F12_no_xbm4_tm3__ens": preds_f12["F12_no_xbm4_tm3__ens"],
        "F12_no_xbm4_tm3__lin_120": preds_f12["F12_no_xbm4_tm3__lin_120"],
        "F4_clean48__ens": np.vstack(oof_prev["F4_clean48__ens"].to_numpy()),
    }

    valid_mask = np.isfinite(compare_models["F0_full59__lin_avg"]).all(axis=1) & df["season_short"].isin((*mod.DEV_SEASONS, mod.REF_SEASON))
    eval_df = df.loc[valid_mask].reset_index(drop=True)
    eval_idx = np.flatnonzero(valid_mask.to_numpy())
    gd_eval = eval_df["gd"].to_numpy(dtype=int)

    prob_rows = []
    jc_rows = []
    ww_rows = []
    jc_ledgers = {}
    ww_ledgers = {}

    for mname, arr in compare_models.items():
        arr_e = arr[eval_idx]
        rec = {"模型": mname}
        for scope in ("Dev", *mod.DEV_SEASONS, mod.REF_SEASON):
            sm = eval_df["season_short"].isin(mod.DEV_SEASONS).to_numpy() if scope == "Dev" else eval_df["season_short"].eq(scope).to_numpy()
            met = base.eval_prob_metrics(arr_e[sm], gd_eval[sm])
            if scope == "Dev":
                rec["Dev_LL7"] = round(met["ll7"], 5)
                rec["Dev_LL3"] = round(met["ll3"], 5)
                rec["Dev_Brier7"] = round(met["brier7"], 5)
            else:
                rec[f"LL7_{scope}"] = round(met["ll7"], 5)
        prob_rows.append(rec)

        l_jc = mod.build_jc_ledger_custom(df, arr, jc_source, {})
        jc_ledgers[mname] = l_jc
        jm_dev = mod._calc_jc_metrics(l_jc, "Dev", jc_dev_weeks)
        jm_ref = mod._calc_jc_metrics(l_jc, mod.REF_SEASON, int(jc_week_map.get(mod.REF_SEASON, 14)))
        s_jc = [mod._calc_jc_metrics(l_jc, s, int(jc_week_map.get(s, 35)))["pnl_u"] for s in mod.DEV_SEASONS]
        jc_rows.append({
            "模型": mname,
            "注数": jm_dev["bets"],
            "胜率%": jm_dev["hit_rate"],
            "实赔(元)": jm_dev["pnl_1000"],
            "ROI%": jm_dev["roi"],
            "日DD(元)": jm_dev["dd_1000"],
            "连黑/连亏日": f"{jm_dev['lsb']}/{jm_dev['lsd']}",
            "分季(23/24/25)u": f"{s_jc[0]:+.1f}/{s_jc[1]:+.1f}/{s_jc[2]:+.1f}",
            "26/27注数/u": f"{jm_ref['bets']}/{jm_ref['pnl_u']:+.2f}",
        })

        l_ww = mod.build_ww_ledger_custom(df, arr, lh_mkt, la_mkt, v33_ids)
        l_ww_v34 = mod.build_ww_ledger_custom(df, arr, lh_mkt, la_mkt, v34_ids)
        ww_ledgers[mname] = l_ww
        wm_dev = mod._calc_ww_metrics(l_ww, "Dev", ww_dev_weeks)
        wm_v34 = mod._calc_ww_metrics(l_ww_v34, "Dev", ww_dev_weeks)
        wm_ref = mod._calc_ww_metrics(l_ww, mod.REF_SEASON, int(ww_week_map.get(mod.REF_SEASON, 14)))
        s_ww = [mod._calc_ww_metrics(l_ww, s, int(ww_week_map.get(s, 35)))["pnl_u"] for s in mod.DEV_SEASONS]
        ww_rows.append({
            "模型": mname,
            "注数": wm_dev["bets"],
            "胜率%": wm_dev["hit_rate"],
            "PnL(u)": wm_dev["pnl_u"],
            "ROI%": wm_dev["roi"],
            "日DD": wm_dev["dd_u"],
            "连黑/连亏日": f"{wm_dev['lsb']}/{wm_dev['lsd']}",
            "分季(23/24/25)u": f"{s_ww[0]:+.1f}/{s_ww[1]:+.1f}/{s_ww[2]:+.1f}",
            "V34去重PnL": wm_v34["pnl_u"],
            "26/27注数/u": f"{wm_ref['bets']}/{wm_ref['pnl_u']:+.2f}",
        })

    diffs = {
        "jc_F0_to_F12_dev": _diff_jc(jc_ledgers["F0_full59__lin_avg"], jc_ledgers["F12_no_xbm4_tm3__lin_avg"], set(mod.DEV_SEASONS)),
        "jc_F0_to_F12_ref": _diff_jc(jc_ledgers["F0_full59__lin_avg"], jc_ledgers["F12_no_xbm4_tm3__lin_avg"], {mod.REF_SEASON}),
        "jc_F1_to_F12_dev": _diff_jc(jc_ledgers["F1_no_dead_xbm4__lin_avg"], jc_ledgers["F12_no_xbm4_tm3__lin_avg"], set(mod.DEV_SEASONS)),
        "ww_F0_to_F12_dev": _diff_ww(ww_ledgers["F0_full59__ens"], ww_ledgers["F12_no_xbm4_tm3__ens"], set(mod.DEV_SEASONS)),
        "ww_F0_to_F12_ref": _diff_ww(ww_ledgers["F0_full59__ens"], ww_ledgers["F12_no_xbm4_tm3__ens"], {mod.REF_SEASON}),
        "ww_F1_to_F12_dev": _diff_ww(ww_ledgers["F1_no_dead_xbm4__ens"], ww_ledgers["F12_no_xbm4_tm3__ens"], set(mod.DEV_SEASONS)),
    }

    summary = {"prob": prob_rows, "jc": jc_rows, "ww": ww_rows, "diffs": diffs}
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n=== 1. 纯模型概率精度 ===")
    print(pd.DataFrame(prob_rows).to_string(index=False))
    print("\n=== 2. 竞彩二串一 Rule B ===")
    print(pd.DataFrame(jc_rows).to_string(index=False))
    print("\n=== 3. 外盘 ww_win_dd 改良 2 ===")
    print(pd.DataFrame(ww_rows).to_string(index=False))
    print("\n=== 4. 逐单新增/移除归因 ===")
    print(json.dumps(diffs, ensure_ascii=False, indent=2))
    print(f"\n[3/3] 完成！总耗时 {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
