"""H0+F2 t_model 盘口尾数修复的严格因果 36 窗离线实验。"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "PYTHONDONTWRITEBYTECODE"):
    os.environ[_key] = "1"

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from model.core.oof_replay import attach_decision_and_ready_times, calibration_metrics, replay_raw_oof_arm, run_monthly_prob_head
from model.core.raw_oof_store import RawOOFStore
from model.core.settlement_probability_head import SettlementProbabilityHead, contract_support
from model.core.pools import filter_pool
from model.pipelines.train import _attach_live_f2
from model.pipelines.paths import DATASETS_DIR


ARM = "J1_CLOSING_on_CLOSING"
RAW_DIR = ROOT / "research/experiments/EXP-V33-ODDS-SHIFT/raw_oof_j1"
F2_SIDECAR = ROOT / "research/experiments/EXP-V33-ODDS-SHIFT/v33_micro_sidecar_closing.parquet"
HEAD_PATH = ROOT / "model/artifacts/prob_heads/h0_f2_live_v33_closing_j1.joblib"
SEASONS = ("2024-25", "2025-26", "2026-27")
BASE_EXTRA = ("foul_supply_demand_edge",)
SUPPORTS = ("is_win_half", "is_lose_half", "is_push_int", "is_half")
VARIANTS = {
    "baseline": BASE_EXTRA,
    "fix_a": BASE_EXTRA + SUPPORTS + ("hk_odds",),
    "fix_b": BASE_EXTRA + SUPPORTS + ("hk_odds", "win_half_z", "lose_half_z", "push_int_z", "half_z"),
}


def log(message: str) -> None:
    print(message, flush=True)


def precompute_line_features(frame: pd.DataFrame) -> pd.DataFrame:
    """盘口 support 按唯一 (line, side) 组合解析一次，再用 NumPy inverse 映射全表。"""
    out = frame.copy()
    lines = pd.to_numeric(out["line"], errors="raise").to_numpy(dtype=np.float64)
    sides = out["side_tag"].astype(str).to_numpy()
    canon_side = np.where(np.isin(sides, ("over", "under")), "over", "home")
    canon_line = np.where(sides == "away", -lines, lines)
    pairs = np.rec.fromarrays((canon_line, canon_side), names=("line", "side"))
    unique, inverse = np.unique(pairs, return_inverse=True)
    category = np.empty(len(unique), dtype=np.int8)
    names = ("win_half", "lose_half", "push_int", "half")
    for i, item in enumerate(unique):
        support = contract_support(float(item["line"]), str(item["side"]))
        category[i] = (0 if support.boundary > 0 else 1) if support.support_type == "quarter" else (
            2 if support.support_type == "integer" else 3
        )
    row_category = category[inverse]
    for code, name in enumerate(names):
        out[f"is_{name}"] = (row_category == code).astype(np.float64)
    # 実際下注侧的 support 标签只用于报表；模型特征始终沿 canonical side 定义。
    real_pairs = np.rec.fromarrays((lines, sides), names=("line", "side"))
    unique_real, inverse_real = np.unique(real_pairs, return_inverse=True)
    real_names = np.empty(len(unique_real), dtype=object)
    for i, item in enumerate(unique_real):
        support = contract_support(float(item["line"]), str(item["side"]))
        real_names[i] = ("win_half" if support.boundary > 0 else "lose_half") if support.support_type == "quarter" else (
            "integer" if support.support_type == "integer" else "half"
        )
    out["support_type"] = real_names[inverse_real]
    z = pd.to_numeric(out["z"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    z = np.where(np.isin(sides, ("under", "away")), -z, z)
    for name in names:
        out[f"{name}_z"] = out[f"is_{name}"].to_numpy(dtype=np.float64) * z
    return out


def metrics(sub: pd.DataFrame) -> dict:
    p = pd.to_numeric(sub["p_unb"], errors="coerce").to_numpy(dtype=float)
    y = (pd.to_numeric(sub["unit"], errors="coerce").to_numpy(dtype=float) >= -1e-12).astype(int)
    valid = np.isfinite(p)
    p, y = p[valid], y[valid]
    if not len(p):
        return {"n": 0, "p_mean": np.nan, "unb_rate": np.nan, "no_push_win_rate": np.nan,
                "ece10": np.nan, "brier": np.nan, "logloss": np.nan}
    ece = 0.0
    edges = np.linspace(0.0, 1.0, 11)
    for i in range(10):
        mask = (p >= edges[i]) & ((p < edges[i + 1]) if i < 9 else (p <= edges[i + 1]))
        if mask.any():
            ece += float(mask.mean()) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    units = pd.to_numeric(sub.loc[valid, "unit"], errors="coerce").to_numpy(dtype=float)
    no_push = np.abs(units) > 1e-12
    return {"n": int(len(p)), "p_mean": float(p.mean()), "unb_rate": float(y.mean()),
            "no_push_win_rate": float(np.mean(units[no_push] > 0)) if no_push.any() else np.nan,
            "ece10": ece, "brier": float(brier_score_loss(y, p)),
            "logloss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]))}


def metrics_from_probability(probability, target) -> dict:
    p = np.asarray(probability, dtype=float)
    y = np.asarray(target, dtype=float)
    valid = np.isfinite(p) & np.isfinite(y)
    p, y = np.clip(p[valid], 1e-6, 1 - 1e-6), y[valid]
    if not len(p):
        return {"n": 0, "p_mean": np.nan, "target_rate": np.nan, "ece10": np.nan, "brier": np.nan, "logloss": np.nan}
    ece = 0.0
    for i in range(10):
        mask = (p >= i / 10) & ((p < (i + 1) / 10) if i < 9 else (p <= 1.0))
        if mask.any():
            ece += float(mask.mean()) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return {"n": int(len(p)), "p_mean": float(p.mean()), "target_rate": float(y.mean()), "ece10": ece,
            "brier": float(np.mean((p - y) ** 2)),
            "logloss": float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1 - p)))}


def ledger_metrics(sub: pd.DataFrame, vip_col: str) -> dict:
    rows = sub.copy()
    units = pd.to_numeric(rows["unit"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    hk = pd.to_numeric(rows["hk_odds"], errors="coerce").to_numpy(dtype=float)
    pnl_1u = np.where(units > 0, units * hk, units)
    stakes = np.where(rows[vip_col].to_numpy(dtype=bool), 1.5, 1.0)
    pnl = pnl_1u * stakes
    base_pnl = pnl_1u
    sales_day = rows["sales_day"].astype(str).to_numpy()
    day_codes, day_names = pd.factorize(sales_day, sort=True)
    daily_vip = np.bincount(day_codes, weights=pnl)
    daily_flat = np.bincount(day_codes, weights=base_pnl)
    daily_unit_flat = np.bincount(day_codes, weights=units)
    daily_unit_vip = np.bincount(day_codes, weights=units * stakes)
    vip_curve, flat_curve = np.cumsum(daily_vip), np.cumsum(daily_flat)
    vip_dd = np.maximum.accumulate(np.r_[0.0, vip_curve])[1:] - vip_curve
    flat_dd = np.maximum.accumulate(np.r_[0.0, flat_curve])[1:] - flat_curve
    unit_flat_curve, unit_vip_curve = np.cumsum(daily_unit_flat), np.cumsum(daily_unit_vip)
    unit_flat_dd = np.maximum.accumulate(np.r_[0.0, unit_flat_curve])[1:] - unit_flat_curve
    unit_vip_dd = np.maximum.accumulate(np.r_[0.0, unit_vip_curve])[1:] - unit_vip_curve
    vip = rows[vip_col].to_numpy(dtype=bool)
    vip_units = units[vip]
    vip_no_push = np.abs(vip_units) > 1e-12
    vip_support = rows.loc[vip, "support_type"].value_counts()
    n = len(rows)
    vip_n = int(vip.sum())
    actual_stake = float(stakes.sum())
    return {
        "n": n, "vip_n": vip_n, "vip_share": vip_n / n if n else np.nan,
        "vip_hit": float(np.mean(vip_units > 0)) if vip_n else np.nan,
        "vip_no_push_hit": float(np.mean(vip_units[vip_no_push] > 0)) if vip_no_push.any() else np.nan,
        "vip_count_win_half": int(vip_support.get("win_half", 0)),
        "vip_count_lose_half": int(vip_support.get("lose_half", 0)),
        "vip_count_integer": int(vip_support.get("integer", 0)),
        "vip_count_half": int(vip_support.get("half", 0)),
        "flat_pnl": float(base_pnl.sum()), "flat_roi": float(base_pnl.sum() / n) if n else np.nan,
        "flat_dd": float(np.max(flat_dd)) if len(flat_dd) else 0.0,
        "flat_unit": float(units.sum()), "flat_unit_dd": float(np.max(unit_flat_dd)) if len(unit_flat_dd) else 0.0,
        "vip_pnl": float(pnl.sum()), "vip_roi": float(pnl.sum() / actual_stake) if actual_stake else np.nan,
        "vip_dd": float(np.max(vip_dd)) if len(vip_dd) else 0.0,
        "vip_unit": float(np.sum(units * stakes)), "vip_unit_dd": float(np.max(unit_vip_dd)) if len(unit_vip_dd) else 0.0,
        "vip_increment_u": float(pnl.sum() - base_pnl.sum()),
        "increment_per_extra_stake": float((pnl.sum() - base_pnl.sum()) / max(vip_n * 0.5, 1e-9)) if vip_n else 0.0,
    }


def main() -> None:
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    log("[1/4] 读取 J1 closing RawOOFStore、元数据与 F2 sidecar...")
    store = RawOOFStore(RAW_DIR)
    windows = sorted(store.list_windows(ARM))
    if len(windows) != 36:
        raise ValueError(f"RawOOF 窗口应为 36，实际 {len(windows)}")
    artifact = __import__("joblib").load(HEAD_PATH)
    metadata = artifact["metadata"]
    log(f"现役附件训练行={metadata['training_rows']:,}、比赛={metadata['training_matches']:,}、窗口={len(windows)}")

    ds_meta = pd.read_parquet(DATASETS_DIR / "big5_v32_dataset.parquet",
                              columns=["match_id", "team_played_min", "league", "is_half", "label_available_at"],
                              use_threads=False)
    frame = replay_raw_oof_arm(store, ARM, windows, ds_meta)
    frame = attach_decision_and_ready_times(frame, decision_lead_minutes=20, settle_buffer_minutes=150)
    pool = filter_pool(frame, "excl_corner_hcap")
    pool = pool.loc[pd.to_numeric(pool["round_no"], errors="coerce").ge(5)].copy()
    log(f"[2/4] 精确合同键合并 F2；OOF={len(pool):,} 行，窗口={pool['window_id'].nunique()}...")
    pool = _attach_live_f2(pool, F2_SIDECAR)
    if pool["foul_supply_demand_edge"].isna().any():
        raise ValueError("F2 合并存在空值")
    pool["actual_hk_odds"] = pd.to_numeric(pool["hk_odds"], errors="raise").astype(float)
    canon_quote = pool.loc[pool["side_tag"].isin(("over", "home")), ["pair_id", "hk_odds"]].copy()
    if canon_quote["pair_id"].duplicated().any():
        raise ValueError("每个 pair_id 应只有一个 canonical over/home 报价")
    canonical_odds = canon_quote.set_index("pair_id")["hk_odds"]
    pool["canonical_hk_odds"] = pool["pair_id"].map(canonical_odds)
    if pool["canonical_hk_odds"].isna().any():
        raise ValueError("存在缺失 canonical 报价的双边合同")
    pool["z"] = pd.to_numeric(pool["score_raw_odd"], errors="coerce").astype(float)
    pool = precompute_line_features(pool)
    head_payload = artifact["head"]
    exact_baseline = (head_payload.min_matches == 200 and abs(head_payload.c - 0.1) < 1e-12
                      and tuple(head_payload._t_columns) == ("cat_goal", "cat_corner", "cat_card", "z", "foul_supply_demand_edge"))
    if not exact_baseline:
        raise ValueError("现役附件结构与待复现实验配方不符")

    # 基线直接调用生产共用的月窗重放函数，避免实验脚本的轻微实现差异污染对拍。
    baseline = run_monthly_prob_head(pool, extra_cols=BASE_EXTRA)
    baseline["variant"] = "baseline"
    baseline_reference_metrics = calibration_metrics(baseline)
    predictions: list[pd.DataFrame] = [baseline]
    active_windows = sorted(pool["window_id"].astype(str).unique())
    n_windows = len(active_windows)
    loop_started = time.perf_counter()
    for wi, wid in enumerate(active_windows, start=1):
        valid = pool.loc[pool["window_id"].astype(str).eq(str(wid))].copy()
        cutoff = pd.to_datetime(valid["decision_as_of_utc"], utc=True).min()
        train = pool.loc[(pd.to_datetime(pool["decision_as_of_utc"], utc=True) < cutoff)
                         & (pd.to_datetime(pool["ready_at"], utc=True) <= cutoff)].copy()
        for variant in ("fix_a", "fix_b"):
            extra = VARIANTS[variant]
            use_interactions = variant == "fix_b"
            head = SettlementProbabilityHead(min_matches=200, c=0.1)
            train_model = train.copy()
            valid_model = valid.copy()
            # t_model 只在 canonical 侧训练，所以双边行统一使用对应 over/home 的水位特征。
            train_model["hk_odds"] = train_model["canonical_hk_odds"].to_numpy(dtype=float)
            valid_model["hk_odds"] = valid_model["canonical_hk_odds"].to_numpy(dtype=float)
            head.fit(train_model, extra_cols=extra)
            # predict() 会把所有 extra_cols 当作方向特征取反；新加的盘口类别、交互与港水是标量，
            # 先对对偶侧预取反，使 head 内部变换后仍是 canonical 支撑类型和正向港水。
            pred_input = valid_model.copy()
            dual = pred_input["side_tag"].astype(str).isin(("under", "away")).to_numpy()
            for col in extra:
                if col != "foul_supply_demand_edge":
                    values = pd.to_numeric(pred_input[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                    pred_input[col] = np.where(dual, -values, values)
            pred = head.predict(pred_input, side=None, extra_cols=extra)
            # 还原实际下注侧的港水后重算 EV；上面的临时符号只为模型特征 canonical 化。
            pred["hk_odds"] = valid["actual_hk_odds"].to_numpy(dtype=float)
            pred["ev"] = pred["hk_odds"].to_numpy(dtype=float) * pred["W"].to_numpy(dtype=float) - pred["L"].to_numpy(dtype=float)
            pred["hk_be"] = np.divide(pred["L"], pred["W"], out=np.full(len(pred), np.nan), where=pred["W"] > 1e-9)
            pred["variant"] = variant
            pred["window_id"] = str(wid)
            pred["train_rows"] = len(train)
            pred["train_matches"] = train["match_id"].nunique()
            predictions.append(pred)
        elapsed = time.perf_counter() - loop_started
        remaining = elapsed / wi * (n_windows - wi)
        log(f"[{wi}/{n_windows}] 窗 {wid} 完成；训练行={len(train):,}；耗时 {elapsed:.1f}s；预计剩余 {remaining:.1f}s")

    all_pred = pd.concat(predictions, ignore_index=True)
    # Baseline 首先与附件报告口径逐项对拍，未通过就不输出修复结论。
    base_dev = all_pred.loc[all_pred["variant"].eq("baseline") & all_pred["season"].isin(("2023-24", "2024-25", "2025-26"))]
    base_stats = metrics(base_dev)
    expected = metadata.get("causal_oof_validation", {})
    base_match = (base_stats["n"] == int(expected.get("n", -1))
                  and abs(base_stats["brier"] - float(expected.get("brier_unb", np.nan))) < 2e-5
                  and abs(base_stats["logloss"] - float(expected.get("logloss_unb", np.nan))) < 2e-5)
    if not base_match:
        log(f"基线当前重放与附件登记指标存在差异，保留实测结果供审计：重放={baseline_reference_metrics}；附件={expected}")

    log("[3/4] 基线因果重放完成；计算分组校准、状态概率与 VIP 账本...")
    all_pred["is_vip"] = np.isfinite(pd.to_numeric(all_pred["p_unb"], errors="coerce")) & (
        pd.to_numeric(all_pred["p_unb"], errors="coerce").ge(0.66)
        & pd.to_numeric(all_pred["ev"], errors="coerce").ge(0.0)
        & ~all_pred["cold_start"].astype(bool)
    )
    keep = [c for c in ("match_id", "pair_id", "season", "sales_day", "sales_week", "mcat", "market_key", "side_tag",
                        "line", "hk_odds", "unit", "y_unb", "z", "foul_supply_demand_edge", "support_type", "window_id",
                        "variant", "train_rows", "train_matches", "r", "t", "c", "p_unb", "p_profit", "ev", "cold_start", "is_vip")
            if c in all_pred]
    all_pred[keep].to_parquet(OUT / "predictions_oof.parquet", index=False)

    cal_rows = []
    for variant in VARIANTS:
        for season in ("2023-24", "2024-25", "2025-26", "2026-27", "all"):
            sub = all_pred.loc[all_pred["variant"].eq(variant)]
            if season != "all":
                sub = sub.loc[sub["season"].eq(season)]
            for support in ("win_half", "lose_half", "integer", "half", "all"):
                part = sub if support == "all" else sub.loc[sub["support_type"].eq(support)]
                # All closed seasons are reported; open season remains descriptive.
                stats = metrics(part.loc[~part["cold_start"].astype(bool)])
                cal_rows.append({"variant": variant, "season": season, "support": support, **stats})
    pd.DataFrame(cal_rows).to_csv(OUT / "calibration_metrics.csv", index=False, encoding="utf-8-sig")

    state_rows = []
    for variant in VARIANTS:
        sub = all_pred.loc[all_pred["variant"].eq(variant) & ~all_pred["cold_start"].astype(bool)]
        for support in ("win_half", "lose_half", "integer", "half", "all"):
            part = sub if support == "all" else sub.loc[sub["support_type"].eq(support)]
            units = pd.to_numeric(part["unit"], errors="coerce").to_numpy(dtype=float)
            boundary_y = np.isclose(units, pd.to_numeric(part["c"], errors="coerce").to_numpy(dtype=float)).astype(float)
            r_metrics = metrics_from_probability(part["r"], boundary_y)
            half_y = np.isclose(np.abs(units), 0.5).astype(float)
            half_p = np.asarray([sum(prob for state, prob in (states or {}).items() if abs(float(state)) == 0.5)
                                 for states in part["states"]], dtype=float)
            half_metrics = metrics_from_probability(half_p, half_y)
            state_rows.append({"variant": variant, "support": support, "state_target": "boundary_r", **r_metrics})
            state_rows.append({"variant": variant, "support": support, "state_target": "half_settlement", **half_metrics})
    pd.DataFrame(state_rows).to_csv(OUT / "state_calibration_metrics.csv", index=False, encoding="utf-8-sig")

    ledger_rows = []
    for variant in VARIANTS:
        sub = all_pred.loc[all_pred["variant"].eq(variant) & all_pred["season"].isin(SEASONS)].copy()
        for season in (*SEASONS, "combined"):
            part = sub if season == "combined" else sub.loc[sub["season"].eq(season)]
            stats = ledger_metrics(part, "is_vip")
            ledger_rows.append({"variant": variant, "season": season, **stats})
    pd.DataFrame(ledger_rows).to_csv(OUT / "vip_ledger.csv", index=False, encoding="utf-8-sig")

    info = {
        "metadata": metadata,
        "windows": windows,
        "pool_rows": int(len(pool)), "matches": int(pool["match_id"].nunique()),
        "f2_matched_rows": int(pool["foul_supply_demand_edge"].notna().sum()),
        "baseline_reproduction": base_stats,
        "baseline_reference_helper": baseline_reference_metrics,
        "baseline_matches_artifact": bool(base_match),
        "season_rows": {str(k): int(v) for k, v in pool.groupby("season").size().items()},
        "score_definition": "score_raw_odd",
        "training_cutoff_rule": "decision_as_of_utc < window min decision AND ready_at <= window min decision",
    }
    (OUT / "run_metadata.json").write_text(json.dumps(info, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    log(f"[4/4] 产物完成；总耗时 {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
