"""A1 历史分位数统计总体最小裁决 & A2 水门与历史质量门槛解耦（严格 mature_only 复核）。

零重训、只读 31 窗冻结 Dev OOF（严格排除 2026-27），输出 CSV/JSON 机器回执至
artifacts/v4_decision_contract/。
"""
from __future__ import annotations

import heapq
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
OUT = ROOT / "artifacts/v4_decision_contract"
TRACK_S_PATH = ROOT / "artifacts/m3_strategy_conv/track_s/run_track_s_all.py"
DEV_SEASONS = ["2023-24", "2024-25", "2025-26"]
SPECS = {
    "early": {
        "b": ROOT / "artifacts/m3_batch4_v1/kaggle_run/b4_cpu_early/b4_cpu_early/big5_early_B04_B_5state_init_score.parquet",
        "c": ROOT / "artifacts/m3_batch4_v1/colab_run/b4_gpu_early/big5_early_B04_C_hist_freq_prior_resid_xgb.parquet",
        "src": ROOT / "artifacts/m3_d0_clean/rb_v1_clean/big5_early_dev_clean.parquet",
        "v34": ROOT / "artifacts/m3_mic/agent_m/dev_early_picks.csv",
    },
    "live": {
        "b": ROOT / "artifacts/m3_final_val/local_t20_lgbm/big5_live_B04_B_5state_init_score.parquet",
        "c": ROOT / "artifacts/m3_final_val/cloud_out/t20_xgb/big5_live_B04_C_hist_freq_prior_resid_xgb.parquet",
        "src": ROOT / "artifacts/m3_final_val/t20_pack/big5_live_dev_clean.parquet",
        "v34": ROOT / "artifacts/m3_mic/agent_m/dev_live_picks.csv",
    },
}


def load_track_s():
    spec = importlib.util.spec_from_file_location("track_s_ref_a1a2", TRACK_S_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def attach_keys_and_mcat(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["match_id"] = out["match_id"].astype(np.int64)
    out["opportunity_key"] = [
        f"{int(m):012d}|{mk}|{st}|{float(ln):.4f}"
        for m, mk, st, ln in zip(out["match_id"], out["market_key"], out["side_tag"], out["line"])
    ]
    mk = out["market_key"].astype(str)
    out["mcat"] = np.where(
        mk.str.contains("card", case=False),
        "card",
        np.where(mk.str.contains("corner", case=False), "corner", "goal"),
    )
    return out


def compute_wave_thresholds(
    df: pd.DataFrame,
    *,
    track: str,
    hist_gate: float,
    history_unit: str,
    history_ev_floor: float,
    maturity: str,
    q: float = 0.25,
    order_variant: str = "top1_then_maturity",
) -> tuple[dict, pd.DataFrame]:
    """严格按波次因果计算历史分位数与轨迹诊断。

    maturity:
      - 'mature_only': 严格要求 decision_at < at, label_available_at < at,
        label_available_at >= kickoff_utc, kickoff_utc + 150m < at
      - 'prior_waves': 仅要求 decision_at < at（诊断对照）
    """
    wave_keys = ["sales_day", "kickoff_utc"] if track == "live" else ["sales_day"]
    legal = df.loc[(df.legal_mask_b > 0) & (df.legal_mask_c > 0) & (df.hk_odds >= hist_gate)].copy()
    legal = legal.loc[np.isfinite(legal.ev_unit)].copy()

    # 确定性排序：ev_unit desc, match_id asc, opportunity_key asc
    if history_unit == "wave_fixture_best":
        if order_variant == "top1_then_maturity":
            cand = (
                legal.sort_values(
                    [*wave_keys, "ev_unit", "match_id", "opportunity_key"],
                    ascending=[True] * len(wave_keys) + [False, True, True],
                    kind="mergesort",
                )
                .drop_duplicates([*wave_keys, "match_id"])
            )
            cand = cand.loc[cand.ev_unit > history_ev_floor].copy()
        elif order_variant == "floor_then_top1":
            cand = legal.loc[legal.ev_unit > history_ev_floor].copy()
            cand = (
                cand.sort_values(
                    [*wave_keys, "ev_unit", "match_id", "opportunity_key"],
                    ascending=[True] * len(wave_keys) + [False, True, True],
                    kind="mergesort",
                )
                .drop_duplicates([*wave_keys, "match_id"])
            )
        else:
            raise ValueError(f"unknown order_variant: {order_variant}")
    elif history_unit == "opportunity_row":
        cand = legal.loc[legal.ev_unit > history_ev_floor].copy()
    else:
        raise ValueError(f"unknown history_unit: {history_unit}")

    # 成熟时间有效性：必须 label_available_at 非空且 >= kickoff_utc，有效释放时刻 = max(label_available_at, kickoff_utc + 150m)
    if maturity == "mature_only":
        valid_lbl = cand["label_available_at"].notna() & (cand["label_available_at"] >= cand["kickoff_utc"])
        cand = cand.loc[valid_lbl].copy()
        floor_150 = cand["kickoff_utc"] + pd.Timedelta(minutes=150)
        cand["_release_at"] = cand["label_available_at"].where(cand["label_available_at"] >= floor_150, floor_150)
    elif maturity == "prior_waves":
        cand["_release_at"] = pd.NaT
    else:
        raise ValueError(f"unknown maturity: {maturity}")

    all_waves = (
        df.sort_values([*wave_keys, "kickoff_utc"], kind="mergesort")[wave_keys + ["decision_at", "season"]]
        .drop_duplicates(wave_keys)
    )
    wave_rows = {
        (k[0], k[1]) if len(wave_keys) == 2 else (k[0], None): g
        for k, g in cand.groupby(wave_keys, sort=False)
    }

    hist_arr = np.empty(0, dtype=np.float64)
    hist_matches: set[int] = set()
    pending: list[tuple[int, int, float, int]] = []
    seq = 0
    wave_q: dict = {}
    traj_rows = []

    def _sorted_quantile(arr: np.ndarray, q_val: float) -> float:
        n = arr.size
        pos = q_val * (n - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return float(arr[lo])
        return float(arr[lo] + (pos - lo) * (arr[hi] - arr[lo]))

    for row in all_waves.itertuples(index=False):
        day = row.sales_day
        wk = row.kickoff_utc if track == "live" else None
        at = row.decision_at
        if maturity == "mature_only" and pd.notna(at):
            at_ns = pd.Timestamp(at).value
            new_vals = []
            while pending and pending[0][0] < at_ns:
                _, _, v, mid = heapq.heappop(pending)
                new_vals.append(v)
                hist_matches.add(mid)
            if new_vals:
                hist_arr = np.sort(
                    np.concatenate([hist_arr, np.asarray(new_vals, dtype=np.float64)]),
                    kind="mergesort",
                )
        if hist_arr.size:
            q_val = _sorted_quantile(hist_arr, q)
        else:
            q_val = None
        wave_q[(day, wk)] = q_val
        traj_rows.append(
            {
                "sales_day": str(day),
                "season": str(row.season),
                "hist_n": int(hist_arr.size),
                "hist_unique_matches": len(hist_matches),
                "q_val": np.nan if q_val is None else q_val,
            }
        )
        batch = wave_rows.get((day, wk))
        if batch is not None and not batch.empty:
            vals = batch["ev_unit"].to_numpy(dtype=np.float64)
            mids = batch["match_id"].to_numpy(dtype=np.int64)
            if maturity == "mature_only":
                rels = batch["_release_at"].to_numpy(dtype="datetime64[ns]")
                for rel, v, mid in zip(rels, vals, mids):
                    if not np.isnat(rel):
                        seq += 1
                        heapq.heappush(pending, (pd.Timestamp(rel).value, seq, float(v), int(mid)))
            else:
                hist_arr = np.sort(np.concatenate([hist_arr, vals]), kind="mergesort")
                hist_matches.update(int(m) for m in mids)

    return wave_q, pd.DataFrame(traj_rows)


def run_selection(
    df: pd.DataFrame,
    *,
    track: str,
    exec_gate: float,
    wave_q: dict,
    cap: int | None,
    ev_min: float = 0.02,
    q_cmp: str = ">=",
) -> pd.DataFrame:
    """严格逐波（Live）或批量（Early）选单，确定性 tie-break：ev_unit desc, match_id asc, opportunity_key asc。"""
    eligible = df.loc[
        (df.legal_mask_b > 0) & (df.legal_mask_c > 0) & (df.hk_odds >= exec_gate) & (df.ev_unit > ev_min)
    ].copy()
    if eligible.empty:
        return eligible

    if track == "live":
        q_arr = np.array(
            [
                ev_min if wave_q.get((d, k)) is None else max(ev_min, float(wave_q[(d, k)]))
                for d, k in zip(eligible["sales_day"], eligible["kickoff_utc"])
            ],
            dtype=float,
        )
    else:
        q_arr = np.array(
            [
                ev_min if wave_q.get((d, None)) is None else max(ev_min, float(wave_q[(d, None)]))
                for d in eligible["sales_day"]
            ],
            dtype=float,
        )
    eligible["_th"] = q_arr
    if q_cmp == ">=":
        eligible = eligible.loc[eligible["ev_unit"] >= eligible["_th"]].copy()
    elif q_cmp == ">":
        eligible = eligible.loc[eligible["ev_unit"] > eligible["_th"]].copy()
    else:
        raise ValueError(f"unknown q_cmp: {q_cmp}")

    order = ["ev_unit", "match_id", "opportunity_key"]
    picked = []
    issued: set[int] = set()
    for _, day_df in eligible.groupby("sales_day", sort=True):
        remaining = cap
        waves = day_df.groupby("kickoff_utc", sort=True) if track == "live" else [(None, day_df)]
        for _, wdf in waves:
            if remaining is not None and remaining <= 0:
                break
            opts = wdf.loc[~wdf["match_id"].isin(issued)]
            if opts.empty:
                continue
            best = opts.sort_values(order, ascending=[False, True, True], kind="mergesort").drop_duplicates("match_id")
            if remaining is not None:
                best = best.head(remaining)
                remaining -= len(best)
            if not best.empty:
                issued.update(int(m) for m in best["match_id"].to_numpy(dtype=np.int64))
                picked.append(best)
    return pd.concat(picked, ignore_index=False) if picked else eligible.iloc[:0].copy()


def summarize_picks(picks: pd.DataFrame, all_days: list[str]) -> dict:
    if picks.empty:
        return {
            "n": 0, "unbeaten": 0.0, "unit": 0.0, "water": 0.0,
            "unit_per_pick": 0.0, "water_per_pick": 0.0,
            "max_dd_u": 0.0, "max_dd_w": 0.0, "max_daily_loss_u": 0.0,
            "longest_black": 0, "mean_hk": 0.0,
            "goal_share": 0.0, "corner_share": 0.0, "card_share": 0.0,
        }
    p = picks.sort_values(["sales_day", "kickoff_utc", "ev_unit", "match_id", "opportunity_key"],
                          ascending=[True, True, False, True, True], kind="mergesort")
    u = p["unit"].to_numpy(dtype=float)
    w = p["water"].to_numpy(dtype=float)
    cum_u = np.cumsum(u)
    dd_u = float(np.max(np.maximum.accumulate(np.r_[0.0, cum_u]) - np.r_[0.0, cum_u]))
    cum_w = np.cumsum(w)
    dd_w = float(np.max(np.maximum.accumulate(np.r_[0.0, cum_w]) - np.r_[0.0, cum_w]))
    day_u = p.groupby("sales_day")["unit"].sum()
    max_dl_u = float(min(0.0, day_u.min()))
    # longest black streak (unit < 0)
    cur = mx = 0
    for val in u:
        if val < 0:
            cur += 1
            if cur > mx:
                mx = cur
        else:
            cur = 0
    mc = p["mcat"].value_counts(normalize=True)
    return {
        "n": int(len(p)),
        "unbeaten": float((u >= 0).mean()),
        "unit": float(u.sum()),
        "water": float(w.sum()),
        "unit_per_pick": float(u.mean()),
        "water_per_pick": float(w.mean()),
        "max_dd_u": dd_u,
        "max_dd_w": dd_w,
        "max_daily_loss_u": max_dl_u,
        "longest_black": int(mx),
        "mean_hk": float(p["hk_odds"].mean()),
        "goal_share": float(mc.get("goal", 0.0)),
        "corner_share": float(mc.get("corner", 0.0)),
        "card_share": float(mc.get("card", 0.0)),
    }


def block_bootstrap_diff(
    picks_a: pd.DataFrame,
    picks_b: pd.DataFrame,
    all_days: list[str],
    *,
    block_size: int = 7,
    n_boot: int = 2000,
    seed: int = 20261226,
) -> dict:
    """销售日聚类 7 日移动块 Bootstrap：A - B 的总 Unit、总实水、每手实水 95% CI。"""
    days = sorted(all_days)
    idx = pd.Index(days, name="sales_day")
    ua = picks_a.groupby("sales_day")["unit"].sum().reindex(idx, fill_value=0.0).to_numpy(dtype=float)
    ub = picks_b.groupby("sales_day")["unit"].sum().reindex(idx, fill_value=0.0).to_numpy(dtype=float)
    wa = picks_a.groupby("sales_day")["water"].sum().reindex(idx, fill_value=0.0).to_numpy(dtype=float)
    wb = picks_b.groupby("sales_day")["water"].sum().reindex(idx, fill_value=0.0).to_numpy(dtype=float)
    na = picks_a.groupby("sales_day").size().reindex(idx, fill_value=0).to_numpy(dtype=float)
    nb = picks_b.groupby("sales_day").size().reindex(idx, fill_value=0).to_numpy(dtype=float)

    T = len(days)
    n_blocks = math.ceil(T / block_size)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, T - block_size + 1, size=(n_boot, n_blocks))
    offsets = np.arange(block_size)
    # shape (n_boot, n_blocks * block_size) -> truncate to T
    idx_mat = (starts[:, :, None] + offsets[None, None, :]).reshape(n_boot, -1)[:, :T]

    du = (ua[idx_mat] - ub[idx_mat]).sum(axis=1)
    dw = (wa[idx_mat] - wb[idx_mat]).sum(axis=1)
    wpa = wa[idx_mat].sum(axis=1) / np.maximum(na[idx_mat].sum(axis=1), 1.0)
    wpb = wb[idx_mat].sum(axis=1) / np.maximum(nb[idx_mat].sum(axis=1), 1.0)
    dwpp = wpa - wpb

    def ci(arr):
        return [round(float(np.quantile(arr, 0.025)), 4), round(float(np.quantile(arr, 0.975)), 4)]

    return {
        "diff_unit": round(float((ua - ub).sum()), 4),
        "diff_unit_ci95": ci(du),
        "diff_water": round(float((wa - wb).sum()), 4),
        "diff_water_ci95": ci(dw),
        "diff_water_per_pick": round(float(wa.sum() / max(na.sum(), 1) - wb.sum() / max(nb.sum(), 1)), 5),
        "diff_water_per_pick_ci95": ci(dwpp),
        "p_water_gt0": round(float((dw > 0).mean()), 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    rs = load_track_s()

    frames: dict[str, pd.DataFrame] = {}
    all_days_map: dict[str, list[str]] = {}
    for track in ("live", "early"):
        print(f"[加载] 读取 {track} 31 窗 Dev OOF...", flush=True)
        df, _, _ = rs.read_track(SPECS[track], track)
        df = df.loc[df.season.isin(DEV_SEASONS)].copy()
        df = attach_keys_and_mcat(df)
        frames[track] = df
        all_days_map[track] = sorted(df["sales_day"].astype(str).unique().tolist())
        print(f"  {track}: {len(df):,} 行, {df['match_id'].nunique():,} 场, {len(all_days_map[track])} 销售日", flush=True)

    # =========================================================================
    # A1: 历史分位数统计总体最小裁决
    # =========================================================================
    print("\n[1/3] 执行 A1：历史分位数统计总体对比与顺序/膨胀敏感性检验...", flush=True)
    a1_rows = []
    a1_season_rows = []
    a1_order_checks = []
    a1_inflation = {}

    for track, exec_gate in (("live", 0.60), ("early", 0.70)):
        df = frames[track]
        days = all_days_map[track]

        # 统计单场机会行数分布（解释 opportunity_row 的单场权重放大效应）
        legal_g = df.loc[(df.legal_mask_b > 0) & (df.legal_mask_c > 0) & (df.hk_odds >= exec_gate)]
        per_match_all = legal_g.groupby("match_id").size()
        per_match_pos0 = legal_g.loc[legal_g.ev_unit > 0.0].groupby("match_id").size()
        per_match_pos02 = legal_g.loc[legal_g.ev_unit > 0.02].groupby("match_id").size()
        a1_inflation[track] = {
            "gate": exec_gate,
            "legal_rows_per_match": {
                "min": int(per_match_all.min()), "p25": float(per_match_all.quantile(0.25)),
                "p50": float(per_match_all.quantile(0.50)), "p75": float(per_match_all.quantile(0.75)),
                "max": int(per_match_all.max()), "mean": round(float(per_match_all.mean()), 3),
                "max_to_min_ratio": round(float(per_match_all.max() / max(per_match_all.min(), 1)), 2),
            },
            "ev_gt_0_rows_per_match": {
                "p50": float(per_match_pos0.quantile(0.50)), "p90": float(per_match_pos0.quantile(0.90)),
                "max": int(per_match_pos0.max()), "mean": round(float(per_match_pos0.mean()), 3),
            },
            "ev_gt_002_rows_per_match": {
                "p50": float(per_match_pos02.quantile(0.50)), "p90": float(per_match_pos02.quantile(0.90)),
                "max": int(per_match_pos02.max()), "mean": round(float(per_match_pos02.mean()), 3),
            },
        }

        # 4 组统计总体 × mature_only（主） + prior_waves（诊断）
        configs = [
            ("wave_fixture_best", 0.02, "mature_only", 0.25, 5),
            ("wave_fixture_best", 0.00, "mature_only", 0.25, 5),
            ("opportunity_row", 0.02, "mature_only", 0.25, 5),
            ("opportunity_row", 0.00, "mature_only", 0.25, 5),
            ("wave_fixture_best", 0.02, "prior_waves", 0.25, 5),
            ("wave_fixture_best", 0.00, "prior_waves", 0.25, 5),
            ("opportunity_row", 0.02, "prior_waves", 0.25, 5),
            ("opportunity_row", 0.00, "prior_waves", 0.25, 5),
            # 附带 q50 Cap8 对照
            ("wave_fixture_best", 0.02, "mature_only", 0.50, 8),
            ("opportunity_row", 0.00, "mature_only", 0.50, 8),
        ]
        for h_unit, h_floor, mat, q, cap in configs:
            wq, traj = compute_wave_thresholds(
                df, track=track, hist_gate=exec_gate, history_unit=h_unit,
                history_ev_floor=h_floor, maturity=mat, q=q, order_variant="top1_then_maturity",
            )
            picks = run_selection(df, track=track, exec_gate=exec_gate, wave_q=wq, cap=cap, ev_min=0.02, q_cmp=">=")
            m = summarize_picks(picks, days)
            valid_q = traj["q_val"].dropna()
            rec = {
                "track": track, "exec_gate": exec_gate, "history_unit": h_unit,
                "history_ev_floor": h_floor, "maturity": mat, "q": q, "cap": cap,
                "final_hist_n": int(traj["hist_n"].iloc[-1]),
                "final_hist_matches": int(traj["hist_unique_matches"].iloc[-1]),
                "rows_per_hist_match": round(float(traj["hist_n"].iloc[-1] / max(traj["hist_unique_matches"].iloc[-1], 1)), 3),
                "q_mean": round(float(valid_q.mean()), 5) if len(valid_q) else np.nan,
                "q_p50": round(float(valid_q.median()), 5) if len(valid_q) else np.nan,
                "q_final": round(float(valid_q.iloc[-1]), 5) if len(valid_q) else np.nan,
                **m,
            }
            a1_rows.append(rec)

            # 分季明细（仅 mature_only 且 q=0.25, cap=5）
            if mat == "mature_only" and q == 0.25 and cap == 5:
                for s in DEV_SEASONS:
                    sp = picks.loc[picks["season"] == s]
                    sm = summarize_picks(sp, days)
                    st = traj.loc[traj["season"] == s, "q_val"].dropna()
                    a1_season_rows.append({
                        "track": track, "history_unit": h_unit, "history_ev_floor": h_floor,
                        "season": s, "q_mean": round(float(st.mean()), 5) if len(st) else np.nan,
                        **sm,
                    })

        # 顺序核验：top1_then_maturity vs floor_then_top1（wave_fixture_best, ev_floor=0.02, mature_only）
        wq_a, _ = compute_wave_thresholds(
            df, track=track, hist_gate=exec_gate, history_unit="wave_fixture_best",
            history_ev_floor=0.02, maturity="mature_only", q=0.25, order_variant="top1_then_maturity",
        )
        wq_b, _ = compute_wave_thresholds(
            df, track=track, hist_gate=exec_gate, history_unit="wave_fixture_best",
            history_ev_floor=0.02, maturity="mature_only", q=0.25, order_variant="floor_then_top1",
        )
        diffs = [
            abs((0.0 if wq_a[k] is None else wq_a[k]) - (0.0 if wq_b[k] is None else wq_b[k]))
            for k in wq_a
        ]
        a1_order_checks.append({
            "track": track,
            "waves_checked": len(wq_a),
            "max_q_diff_top1_vs_floor_first": float(max(diffs)) if diffs else 0.0,
        })

    pd.DataFrame(a1_rows).to_csv(OUT / "a1_history_unit_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(a1_season_rows).to_csv(OUT / "a1_history_unit_seasonal.csv", index=False, encoding="utf-8-sig")

    # =========================================================================
    # A2: 水门与历史质量门槛解耦（Live T-20 严格 mature_only + prior_waves 对照）
    # =========================================================================
    print("[2/3] 执行 A2：Live T-20 水门×阈值池×容量 2×2×2 反事实（mature_only + prior_waves）...", flush=True)
    live_df = frames["live"]
    live_days = all_days_map["live"]

    a2_rows = []
    a2_seasonal = []
    a2_picks_store: dict[str, pd.DataFrame] = {}

    for mat in ("mature_only", "prior_waves"):
        wq_060, _ = compute_wave_thresholds(
            live_df, track="live", hist_gate=0.60, history_unit="wave_fixture_best",
            history_ev_floor=0.02, maturity=mat, q=0.25,
        )
        wq_076, _ = compute_wave_thresholds(
            live_df, track="live", hist_gate=0.76, history_unit="wave_fixture_best",
            history_ev_floor=0.02, maturity=mat, q=0.25,
        )
        arms = [
            ("g0.60_self_q25_Cap5", 0.60, 0.60, wq_060, 5),
            ("g0.60_self_q25_NoCap", 0.60, 0.60, wq_060, None),
            ("g0.76_self_q25_Cap5", 0.76, 0.76, wq_076, 5),
            ("g0.76_self_q25_NoCap", 0.76, 0.76, wq_076, None),
            ("g0.76_locked_g060_q25_Cap5", 0.76, 0.60, wq_060, 5),
            ("g0.76_locked_g060_q25_NoCap", 0.76, 0.60, wq_060, None),
        ]
        for arm_name, exec_g, hist_g, wq, cap in arms:
            # 注意：与 run_track_ds_study / Agent B 对齐的严格 > vs >= 也检查一下
            picks = run_selection(live_df, track="live", exec_gate=exec_g, wave_q=wq, cap=cap, ev_min=0.02, q_cmp=">=")
            m = summarize_picks(picks, live_days)
            a2_picks_store[f"{mat}__{arm_name}"] = picks
            a2_rows.append({
                "maturity": mat, "arm": arm_name, "exec_gate": exec_g,
                "hist_gate": hist_g, "cap": "NoCap" if cap is None else f"Cap{cap}",
                **m,
            })
            if mat == "mature_only" and cap == 5:
                for s in DEV_SEASONS:
                    sp = picks.loc[picks["season"] == s]
                    sm = summarize_picks(sp, live_days)
                    a2_seasonal.append({"arm": arm_name, "season": s, **sm})

    # 正交因果分解（mature_only & prior_waves）
    decomp = {}
    for mat in ("mature_only", "prior_waves"):
        w = {
            name: float(a2_picks_store[f"{mat}__{name}"]["water"].sum())
            for name in (
                "g0.60_self_q25_Cap5", "g0.60_self_q25_NoCap",
                "g0.76_self_q25_Cap5", "g0.76_self_q25_NoCap",
                "g0.76_locked_g060_q25_Cap5", "g0.76_locked_g060_q25_NoCap",
            )
        }
        total_diff = w["g0.76_self_q25_Cap5"] - w["g0.60_self_q25_Cap5"]
        direct_gate = w["g0.76_locked_g060_q25_NoCap"] - w["g0.60_self_q25_NoCap"]
        q25_drift = w["g0.76_self_q25_NoCap"] - w["g0.76_locked_g060_q25_NoCap"]
        cap_did = (w["g0.76_locked_g060_q25_Cap5"] - w["g0.76_locked_g060_q25_NoCap"]) - (
            w["g0.60_self_q25_Cap5"] - w["g0.60_self_q25_NoCap"]
        )
        third_order = total_diff - (direct_gate + q25_drift + cap_did)
        decomp[mat] = {
            "total_diff_g076_minus_g060_water": round(total_diff, 4),
            "direct_gate_effect_water": round(direct_gate, 4),
            "q25_drift_effect_water": round(q25_drift, 4),
            "cap_did_effect_water": round(cap_did, 4),
            "third_order_coupling_water": round(third_order, 4),
            "locked_minus_g060_cap5_water": round(w["g0.76_locked_g060_q25_Cap5"] - w["g0.60_self_q25_Cap5"], 4),
        }

    # 等量对照（Matched-N：按 g0.76_locked_g060_q25_Cap5 的总单量，对 g0.60_self_q25_Cap5 取按 ev_unit 排序 Top-N）
    p_060 = a2_picks_store["mature_only__g0.60_self_q25_Cap5"]
    p_076_self = a2_picks_store["mature_only__g0.76_self_q25_Cap5"]
    p_076_lock = a2_picks_store["mature_only__g0.76_locked_g060_q25_Cap5"]
    matched_n = len(p_076_lock)
    p_060_topn = p_060.sort_values(["ev_unit", "match_id", "opportunity_key"], ascending=[False, True, True]).head(matched_n)
    p_076_self_topn = p_076_self.sort_values(["ev_unit", "match_id", "opportunity_key"], ascending=[False, True, True]).head(matched_n)
    matched_n_compare = {
        "matched_n": int(matched_n),
        "g0.76_locked_g060_Cap5_natural": summarize_picks(p_076_lock, live_days),
        "g0.60_self_Cap5_topN": summarize_picks(p_060_topn, live_days),
        "g0.76_self_Cap5_topN": summarize_picks(p_076_self_topn, live_days),
    }

    # 7 日移动块 Bootstrap 配对 95% CI（严格 mature_only）
    print("[3/3] 计算 7 日移动块 Bootstrap 配对 95% CI...", flush=True)
    boot_ci = {
        "locked_g076_vs_g060_cap5_ALL": block_bootstrap_diff(p_076_lock, p_060, live_days),
        "locked_g076_vs_self_g076_cap5_ALL": block_bootstrap_diff(p_076_lock, p_076_self, live_days),
        "locked_g076_vs_g060_cap5_by_season": {
            s: block_bootstrap_diff(
                p_076_lock.loc[p_076_lock["season"] == s],
                p_060.loc[p_060["season"] == s],
                sorted(live_df.loc[live_df["season"] == s, "sales_day"].astype(str).unique().tolist()),
            )
            for s in DEV_SEASONS
        },
    }

    pd.DataFrame(a2_rows).to_csv(OUT / "a2_g076_decouple_2x2x2.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(a2_seasonal).to_csv(OUT / "a2_g076_decouple_seasonal.csv", index=False, encoding="utf-8-sig")

    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "a1_inflation": a1_inflation,
        "a1_order_checks": a1_order_checks,
        "a1_summary_rows": a1_rows,
        "a2_orthogonal_decomp": decomp,
        "a2_matched_n_compare": matched_n_compare,
        "a2_bootstrap_ci95": boot_ci,
    }
    (OUT / "a1_a2_contract_study_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8-sig"
    )
    print(f"\n完成！总耗时 {summary['elapsed_sec']}s；结果已写入 {OUT}", flush=True)


if __name__ == "__main__":
    main()
