"""M3.07（校准/融合）、M3.08（策略门禁/水门/Nested Forward）、M3.09（早临联动）零重训统一运行器。

严格消费已落盘的 `big5_{early,live}_locked_with_cal.parquet`（fit_count = 0），
每个窗口内仅用 `cal_tail == True` 拟合校准参数，外窗 `cal_tail == False` 独立评估；
2026-27 严格只读压测，绝不参与任何校准、阈值选择或晋级。
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from legacy.m3_05_expanded_and_history_runner import (
    DEV_SEASONS, RAW_DIR, STRESS, _dump, _evaluate_predictions, _gate_detail,
    _metrics, _paired_ci_rows,
)

OUT_DIR = ROOT / "output/nextgen/m3_07_09_zero_retrain"
SEEDS = (37, 101)


def _safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-6, 1.0 - 1e-6))


def _fit_platt(scores: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """在窗口 cal_tail 的 logit 空间拟合 Platt (a * z + b)。"""
    z = _safe_logit(scores).reshape(-1, 1)
    if len(np.unique(y)) < 2 or np.std(z) < 1e-8:
        return 1.0, 0.0
    clf = LogisticRegression(C=10.0, solver="lbfgs", max_iter=200)
    clf.fit(z, y)
    return float(clf.coef_[0, 0]), float(clf.intercept_[0])


def _fit_temperature(scores: np.ndarray, y: np.ndarray) -> float:
    """在窗口 cal_tail 拟合单参数温度缩放 T > 0。"""
    z = _safe_logit(scores)
    if len(np.unique(y)) < 2:
        return 1.0
    def loss(t_arr: np.ndarray) -> float:
        t = float(t_arr[0])
        p = np.clip(expit(z / t), 1e-6, 1.0 - 1e-6)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    res = minimize(loss, x0=np.array([1.0]), bounds=[(0.2, 5.0)], method="L-BFGS-B")
    return float(res.x[0]) if res.success else 1.0


def _ece(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        mask = (p >= edges[i]) & (p < edges[i + 1] if i < n_bins - 1 else p <= edges[i + 1])
        if mask.any():
            ece += (mask.sum() / n) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(ece)


def _brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2)) if len(y) else 0.0


def _score_prob_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    base = _evaluate_predictions(rows)
    if rows:
        p = np.asarray([r["prob_a4"] for r in rows], dtype=np.float64)
        y = np.asarray([r["y"] for r in rows], dtype=np.int64)
        base["overall"]["brier"] = round(_brier(p, y), 6)
        base["overall"]["ece"] = round(_ece(p, y), 6)
    return base


def _apply_m307_arms(df: pl.DataFrame, arm_id: str, seed: int) -> dict[str, list[dict[str, Any]]]:
    """按窗口隔离 cal_tail，零重训产出 6 个校准/融合臂的外窗预测。"""
    sub = df.filter((pl.col("arm_id") == arm_id) & (pl.col("seed") == seed))
    windows = sorted(sub["eval_window"].unique().to_list())
    arm_names = ("CAL0_EQUAL", "CAL1_PLATT", "CAL2_TEMP", "CAL3_SHRINK_PLATT",
                 "BLEND_TREE75", "BLEND_DUAL_TREE", "BLEND_LGBM_ONLY")
    out: dict[str, list[dict[str, Any]]] = {k: [] for k in arm_names}

    for ym in windows:
        wdf = sub.filter(pl.col("eval_window") == ym)
        cal = wdf.filter(pl.col("cal_tail"))
        ev = wdf.filter(~pl.col("cal_tail"))
        if ev.height == 0:
            continue
        p_log_e = ev["prob_logit"].to_numpy().astype(np.float64)
        p_lgb_e = ev["prob_lgbm"].to_numpy().astype(np.float64)
        p_xgb_e = ev["prob_xgb"].to_numpy().astype(np.float64)
        p_eq_e = (p_log_e + p_lgb_e + p_xgb_e) / 3.0
        p_t75_e = 0.25 * p_log_e + 0.375 * p_lgb_e + 0.375 * p_xgb_e
        p_dual_e = 0.5 * p_lgb_e + 0.5 * p_xgb_e
        p_lgb_only_e = np.clip(p_lgb_e, 1e-6, 1.0 - 1e-6)

        if cal.height >= 100:
            p_eq_c = cal["prob_a4"].to_numpy().astype(np.float64)
            y_c = cal["y"].to_numpy().astype(np.int64)
            mc_c = np.asarray(cal["market_category"].to_list())
            a_g, b_g = _fit_platt(p_eq_c, y_c)
            t_g = _fit_temperature(p_eq_c, y_c)
            z_e = _safe_logit(p_eq_e)
            p_platt_e = np.clip(expit(a_g * z_e + b_g), 1e-6, 1.0 - 1e-6)
            p_temp_e = np.clip(expit(z_e / t_g), 1e-6, 1.0 - 1e-6)
            # 分市场收缩 Platt（shrinkage=20，样本不足自动回退全局）。
            mc_e = np.asarray(ev["market_category"].to_list())
            z_shrink = a_g * z_e + b_g
            for mc in ("goal", "corner", "card"):
                idx_c = np.flatnonzero(mc_c == mc)
                idx_e = np.flatnonzero(mc_e == mc)
                if len(idx_c) >= 50 and len(idx_e) > 0:
                    a_m, b_m = _fit_platt(p_eq_c[idx_c], y_c[idx_c])
                    share = len(idx_c) / (len(idx_c) + 20.0)
                    z_shrink[idx_e] = (1.0 - share) * z_shrink[idx_e] + share * (a_m * z_e[idx_e] + b_m)
            p_shrink_e = np.clip(expit(z_shrink), 1e-6, 1.0 - 1e-6)
        else:
            p_platt_e = p_temp_e = p_shrink_e = p_eq_e

        preds = {
            "CAL0_EQUAL": p_eq_e,
            "CAL1_PLATT": p_platt_e,
            "CAL2_TEMP": p_temp_e,
            "CAL3_SHRINK_PLATT": p_shrink_e,
            "BLEND_TREE75": p_t75_e,
            "BLEND_DUAL_TREE": p_dual_e,
            "BLEND_LGBM_ONLY": p_lgb_only_e,
        }
        mids = ev["match_id"].to_numpy().astype(np.int64)
        seasons = ev["season"].to_list()
        markets = ev["market"].to_list()
        mcats = ev["market_category"].to_list()
        dirs = ev["direction"].to_list()
        odds = ev["hk_odds"].to_numpy().astype(np.float64)
        kos = ev["kickoff_utc"].to_list()
        ys = ev["y"].to_numpy().astype(np.int64)
        units = ev["unit"].to_numpy().astype(np.float64)
        roles = ev["role"].to_list()

        for k, sc in preds.items():
            lst = out[k]
            for j in range(len(mids)):
                lst.append({
                    "match_id": int(mids[j]), "season": seasons[j], "market": markets[j],
                    "market_category": mcats[j], "direction": dirs[j],
                    "hk_odds": None if not np.isfinite(odds[j]) else float(odds[j]),
                    "kickoff_utc": kos[j], "y": int(ys[j]), "unit": float(units[j]),
                    "prob_a4": float(sc[j]), "role": roles[j], "seed": seed,
                })
    return out


def _eval_policy_subset(rows: list[dict[str, Any]], threshold: float, min_hk_odds: float | None = None) -> dict[str, Any]:
    """同场取最高分单向候选，按分数阈值与可选水门筛选，产出纯单位与实水 ROI 双账。"""
    best: dict[int, dict[str, Any]] = {}
    for r in rows:
        if min_hk_odds is not None and (r["hk_odds"] is None or r["hk_odds"] < min_hk_odds):
            continue
        mid = r["match_id"]
        if mid not in best or r["prob_a4"] > best[mid]["prob_a4"]:
            best[mid] = r
    chosen = [r for r in best.values() if r["prob_a4"] >= threshold]
    if not chosen:
        return {"selected": 0, "total_matches": len(best), "unbeaten_rate": 0.0,
                "pure_units": 0.0, "real_water_units": 0.0, "real_roi": 0.0, "daily_max_drawdown": 0.0}
    byday: dict[str, float] = defaultdict(float)
    real_u = 0.0
    for r in chosen:
        u = float(r["unit"])
        byday[r["kickoff_utc"][:10]] += u
        hk = float(r["hk_odds"]) if r["hk_odds"] is not None else 0.90
        real_u += u * hk if u > 0 else u
    eq = np.r_[0.0, np.cumsum([byday[d] for d in sorted(byday)])]
    dd = float(np.max(np.maximum.accumulate(eq) - eq))
    return {
        "selected": len(chosen), "total_matches": len(best),
        "unbeaten_rate": float(np.mean([r["y"] for r in chosen])),
        "pure_units": float(sum(r["unit"] for r in chosen)),
        "real_water_units": round(real_u, 2),
        "real_roi": round(real_u / len(chosen), 4),
        "daily_max_drawdown": dd,
    }


def _run_m308_nested_policy(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """严格逐季 Nested Forward 阈值扫描（首季 22/23 放 75% 分位基准，后季仅用已成熟前季择优）。"""
    dev_rows = [r for r in rows if r["role"] == "dev"]
    stress_rows = [r for r in rows if r["role"] == "stress"]
    by_season = {s: [r for r in dev_rows if r["season"] == s] for s in DEV_SEASONS}

    # 计算 B1 基准 Top-25% 每季选场数（覆盖分母）。
    b1_counts = {}
    b1_selected_rows = []
    for s in DEV_SEASONS:
        srows = by_season[s]
        best = {}
        for r in srows:
            mid = r["match_id"]
            if mid not in best or r["prob_a4"] > best[mid]["prob_a4"]:
                best[mid] = r
        ranked = sorted(best.values(), key=lambda x: (-x["prob_a4"], x["match_id"]))
        k = max(1, round(len(ranked) * 0.25))
        b1_counts[s] = k
        b1_selected_rows.extend(ranked[:k])
    total_b1 = sum(b1_counts.values())

    # 网格：5 个固定概率阈值，受总覆盖 >= 90% 且单季覆盖 >= 80% 约束。
    all_best_scores = []
    for s in DEV_SEASONS:
        best = {}
        for r in by_season[s]:
            mid = r["match_id"]
            if mid not in best or r["prob_a4"] > best[mid]["prob_a4"]:
                best[mid] = r
        all_best_scores.extend(x["prob_a4"] for x in best.values())
    q75 = float(np.quantile(all_best_scores, 0.75))
    grid = [round(q75 + d, 4) for d in (-0.015, -0.008, 0.0, 0.008, 0.015)]

    out_water = {}
    for gate_name, min_hk in (("NO_WATER_GATE", None), ("HK_GE_076", 0.76), ("HK_GE_080", 0.80)):
        chosen_all = []
        season_log = {}
        season_cov = {}
        for idx_s, s in enumerate(DEV_SEASONS):
            if idx_s == 0:
                # 首季不调参，用首季前 25% 对应分位作固定起点。
                th = grid[2]
            else:
                # 仅在先前已成熟 Dev 季中选择满足覆盖约束且命中/回撤最优的阈值。
                past_seasons = DEV_SEASONS[:idx_s]
                best_th, best_key = grid[2], (-1.0, -1e9)
                for cand_th in grid:
                    past_sel, past_b1, ok_season = 0, 0, True
                    past_hits, past_units = [], []
                    for ps in past_seasons:
                        m = _eval_policy_subset(by_season[ps], cand_th, min_hk)
                        if m["selected"] < 0.80 * b1_counts[ps]:
                            ok_season = False
                        past_sel += m["selected"]
                        past_b1 += b1_counts[ps]
                    if not ok_season or past_sel < 0.90 * past_b1:
                        continue
                    past_all = [r for ps in past_seasons for r in by_season[ps]]
                    pm = _eval_policy_subset(past_all, cand_th, min_hk)
                    score_key = (pm["unbeaten_rate"], -pm["daily_max_drawdown"], pm["pure_units"])
                    if score_key > best_key:
                        best_key = score_key
                        best_th = cand_th
                th = best_th
            sm = _eval_policy_subset(by_season[s], th, min_hk)
            season_log[s] = {"threshold": th, **sm}
            season_cov[s] = round(sm["selected"] / max(1, b1_counts[s]), 4)
            # 收集该季选中行用于整体汇总。
            best = {}
            for r in by_season[s]:
                if min_hk is not None and (r["hk_odds"] is None or r["hk_odds"] < min_hk):
                    continue
                mid = r["match_id"]
                if mid not in best or r["prob_a4"] > best[mid]["prob_a4"]:
                    best[mid] = r
            chosen_all.extend(r for r in best.values() if r["prob_a4"] >= th)

        # 汇总 Dev 整体（Nested Forward 无泄露）与 Stress（使用 4 个 Dev 季最终选定阈值）。
        byday: dict[str, float] = defaultdict(float)
        real_u = 0.0
        for r in chosen_all:
            u = float(r["unit"])
            byday[r["kickoff_utc"][:10]] += u
            hk = float(r["hk_odds"]) if r["hk_odds"] is not None else 0.90
            real_u += u * hk if u > 0 else u
        eq = np.r_[0.0, np.cumsum([byday[d] for d in sorted(byday)])]
        dd = float(np.max(np.maximum.accumulate(eq) - eq)) if len(eq) else 0.0
        final_th = season_log[DEV_SEASONS[-1]]["threshold"]
        stress_m = _eval_policy_subset(stress_rows, final_th, min_hk)
        out_water[gate_name] = {
            "grid": grid,
            "dev_nested_overall": {
                "selected": len(chosen_all), "b1_selected": total_b1,
                "coverage_ratio": round(len(chosen_all) / max(1, total_b1), 4),
                "min_season_coverage": min(season_cov.values()),
                "unbeaten_rate": round(float(np.mean([r["y"] for r in chosen_all])), 5) if chosen_all else 0.0,
                "pure_units": round(float(sum(r["unit"] for r in chosen_all)), 2),
                "real_water_units": round(real_u, 2),
                "real_roi": round(real_u / max(1, len(chosen_all)), 4),
                "daily_max_drawdown": round(dd, 2),
            },
            "season_coverage": season_cov,
            "stress_read_only": stress_m,
        }
    return out_water


def _run_m309_early_live(early_rows: list[dict[str, Any]], live_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """M3.09 早临四臂联动（EL0/EL1/EL2/EL3），严格在共同 (match_id, market, direction) 分母对比。"""
    def _index(rows: list[dict[str, Any]], role: str) -> dict[tuple[int, str, str], dict[str, Any]]:
        return {(r["match_id"], r["market"], r["direction"]): r for r in rows if r["role"] == role}

    res: dict[str, Any] = {}
    for role in ("dev", "stress"):
        e_map, l_map = _index(early_rows, role), _index(live_rows, role)
        common_keys = sorted(set(e_map) & set(l_map))
        # 计算 Early 每场最优侧（用于 EL1 早临双确认）
        early_best_side: dict[int, tuple[str, str]] = {}
        early_best_p: dict[int, float] = {}
        for k in common_keys:
            r = e_map[k]
            mid = r["match_id"]
            if mid not in early_best_p or r["prob_a4"] > early_best_p[mid]:
                early_best_p[mid] = r["prob_a4"]
                early_best_side[mid] = (r["market"], r["direction"])

        arms_rows: dict[str, list[dict[str, Any]]] = {"EL0_LIVE_ONLY": [], "EL1_DUAL_CONFIRM": [],
                                                      "EL2_WEIGHTED_30_70": [], "EL3_LIVE_DELTA": []}
        for k in common_keys:
            er, lr = e_map[k], l_map[k]
            pe, pl_v = er["prob_a4"], lr["prob_a4"]
            same_best = (lr["market"], lr["direction"]) == early_best_side.get(lr["match_id"])
            # EL1：早临同向双确认加 +0.02 提权；EL2：0.3*Early+0.7*Live；EL3：Live+0.25*(Live-Early)
            scores = {
                "EL0_LIVE_ONLY": pl_v,
                "EL1_DUAL_CONFIRM": min(1.0 - 1e-6, pl_v + (0.02 if same_best else 0.0)),
                "EL2_WEIGHTED_30_70": 0.30 * pe + 0.70 * pl_v,
                "EL3_LIVE_DELTA": float(np.clip(pl_v + 0.25 * (pl_v - pe), 1e-6, 1.0 - 1e-6)),
            }
            for a, sc in scores.items():
                arms_rows[a].append({**lr, "prob_a4": float(sc)})

        base_rows = arms_rows["EL0_LIVE_ONLY"]
        role_doc: dict[str, Any] = {"common_rows": len(common_keys), "arms": {}}
        for a, rows in arms_rows.items():
            gate = None if a == "EL0_LIVE_ONLY" or role != "dev" else _gate_detail(
                _metrics(base_rows), _metrics(rows), _paired_ci_rows(base_rows, rows), "big5_live")
            role_doc["arms"][a] = {"metrics": _evaluate_predictions(rows), "gate_vs_EL0": gate}
        res[role] = role_doc
    return res


def main() -> None:
    t0 = time.perf_counter()
    print("[1/3] 加载 Early & Live 含 cal_tail 冻结 RawOOF（fit_count=0）...", flush=True)
    early_df = pl.read_parquet(RAW_DIR / "big5_early_locked_with_cal.parquet")
    live_df = pl.read_parquet(RAW_DIR / "big5_live_locked_with_cal.parquet")

    m307_doc: dict[str, Any] = {"fit_count": 0, "tracks": {}}
    m308_doc: dict[str, Any] = {"fit_count": 0, "tracks": {}}
    best_eval_rows: dict[str, list[dict[str, Any]]] = {}

    for track, df, arm_ids in (
        ("early", early_df, ("H_36M_NONE_1M",)),
        ("live", live_df, ("H_36M_NONE_1M", "H_24M_NONE_1M", "H_36M_NONE_3M")),
    ):
        product = "big5_early" if track == "early" else "big5_live"
        m307_doc["tracks"][track] = {}
        m308_doc["tracks"][track] = {}
        for hist_arm in arm_ids:
            by_seed_arms = {s: _apply_m307_arms(df, hist_arm, s) for s in SEEDS}
            arm_summary: dict[str, Any] = {}
            base_dev_s = {s: [r for r in by_seed_arms[s]["CAL0_EQUAL"] if r["role"] == "dev"] for s in SEEDS}
            for cal_arm in by_seed_arms[37]:
                per_seed = {str(s): {
                    "dev": _score_prob_metrics([r for r in by_seed_arms[s][cal_arm] if r["role"] == "dev"]),
                    "stress": _score_prob_metrics([r for r in by_seed_arms[s][cal_arm] if r["role"] == "stress"]),
                } for s in SEEDS}
                gates = {}
                if cal_arm != "CAL0_EQUAL":
                    for s in SEEDS:
                        cand = [r for r in by_seed_arms[s][cal_arm] if r["role"] == "dev"]
                        gates[str(s)] = _gate_detail(_metrics(base_dev_s[s]), _metrics(cand),
                                                     _paired_ci_rows(base_dev_s[s], cand), product)
                mean_dev = {k: round(float(np.mean([per_seed[str(s)]["dev"]["overall"][k] for s in SEEDS])), 6)
                            for k in ("top25_unbeaten_rate", "log_loss", "brier", "ece", "ic", "pure_units", "daily_max_drawdown")}
                arm_summary[cal_arm] = {"mean_dev": mean_dev, "per_seed": per_seed, "gate_vs_CAL0": gates}
            m307_doc["tracks"][track][hist_arm] = arm_summary
            # M3.08 策略门禁：以 CAL0_EQUAL (seed 37) 与最优校准臂 (CAL1_PLATT) 跑 Nested Forward。
            m308_doc["tracks"][track][hist_arm] = {
                "CAL0_EQUAL": _run_m308_nested_policy(by_seed_arms[37]["CAL0_EQUAL"]),
                "CAL1_PLATT": _run_m308_nested_policy(by_seed_arms[37]["CAL1_PLATT"]),
            }
            if (track == "early" and hist_arm == "H_36M_NONE_1M") or (track == "live" and hist_arm == "H_36M_NONE_1M"):
                best_eval_rows[track] = by_seed_arms[37]["CAL0_EQUAL"]
            if track == "live" and hist_arm == "H_24M_NONE_1M":
                best_eval_rows["live_24m"] = by_seed_arms[37]["CAL0_EQUAL"]
            if track == "live" and hist_arm == "H_36M_NONE_3M":
                best_eval_rows["live_3m"] = by_seed_arms[37]["CAL0_EQUAL"]
        print(f"[2/3] {track} M3.07+M3.08 零重训完成，累计 {time.perf_counter()-t0:.1f}s", flush=True)

    m309_doc = {
        "fit_count": 0, "seed": 37,
        "early_36m_vs_live_36m_1m": _run_m309_early_live(best_eval_rows["early"], best_eval_rows["live"]),
        "early_36m_vs_live_24m_1m": _run_m309_early_live(best_eval_rows["early"], best_eval_rows["live_24m"]),
        "early_36m_vs_live_36m_3m": _run_m309_early_live(best_eval_rows["early"], best_eval_rows["live_3m"]),
    }
    _dump(OUT_DIR / "m3_07_calibration_summary.json", m307_doc)
    _dump(OUT_DIR / "m3_08_policy_summary.json", m308_doc)
    _dump(OUT_DIR / "m3_09_early_live_summary.json", m309_doc)
    print(f"[3/3] M3.07+M3.08+M3.09 全部落盘，总耗时 {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
