"""共享 36 窗 RawOOFStore 重放与严格因果概率头评估助手。

将生产训练 (`model/pipelines/train.py`) 与离线实验共用的 OOF 重放、
决策/成熟时间戳补齐、逐月因果概率头拟合与校准指标集中到 `model/core/`，
彻底解耦生产链路对 `research/experiments/` 的运行时导入依赖。
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from model.core.raw_oof_store import (
    RawOOFStore,
    combine_spec_component_scores,
    combine_view_family_duals,
    compute_ref_scales_from_duals,
)
from model.core.settlement_probability_head import SettlementProbabilityHead

EQUAL_6FAM: dict[str, float] = {
    "lin_reg": 1.0,
    "cls_bt": 1.0,
    "krr_nys": 1.0,
    "lgb_reg": 1.0,
    "xgb_reg": 1.0,
    "lgb_cls": 1.0,
}
DEV_SEASONS: tuple[str, ...] = ("2023-24", "2024-25", "2025-26")


def replay_raw_oof_arm(
    store: RawOOFStore,
    arm_name: str,
    window_ids: Sequence[str] | None = None,
    ds_meta: pd.DataFrame | None = None,
    *,
    family_weights: Mapping[str, float] = EQUAL_6FAM,
    zpen_gamma: float = 0.30,
) -> pd.DataFrame:
    """按给定家族权重与 zpen 参数，零泄露重放 RawOOFStore 指定臂的全部窗口。"""
    wids = list(window_ids) if window_ids is not None else sorted(store.list_windows(arm_name))
    if not wids:
        raise FileNotFoundError(f"RawOOFStore 中找不到臂 {arm_name} 的任何窗口：{store.root_dir}")
    parts: list[pd.DataFrame] = []
    for wid in wids:
        win = store.load_window_raw(arm_name, wid)
        meta = win["metadata"]
        valid = win["valid_raw"]
        cal = win["cal_tail_raw"]
        views = list(meta["views"])
        policy_parts: list[tuple[float, np.ndarray]] = []
        raw_parts: list[tuple[float, np.ndarray]] = []
        for idx, comp in enumerate(meta["components"]):
            w = float(comp["weight"])
            va_duals = {(v, f): valid[f"comp__{idx}__{v}__{f}"].to_numpy(dtype=float) for v in views for f in family_weights}
            cal_duals = {(v, f): cal[f"comp__{idx}__{v}__{f}"].to_numpy(dtype=float) for v in views for f in family_weights}
            scales = compute_ref_scales_from_duals(cal, cal_duals, views, family_weights, cal_rounds=meta.get("cal_rounds"))
            bundle = combine_view_family_duals(
                valid, va_duals, views, family_weights, scales,
                zpen_gamma=zpen_gamma, mkt_zcal=False, return_bundle=True,
            )
            policy_parts.append((w, bundle["score_policy"]))
            raw_parts.append((w, bundle["score_raw_odd"]))
        out = valid.loc[:, [c for c in valid.columns if not c.startswith("comp__")]].copy()
        out["match_id"] = pd.to_numeric(out["match_id"], errors="raise").astype(np.int64)
        out["score"] = combine_spec_component_scores(policy_parts)
        out["score_raw_odd"] = combine_spec_component_scores(raw_parts)
        out["window_id"] = str(wid)
        parts.append(out)

    rep = pd.concat(parts, ignore_index=True)
    if ds_meta is not None and not ds_meta.empty:
        meta_1 = ds_meta.drop_duplicates("match_id").copy()
        meta_1["match_id"] = pd.to_numeric(meta_1["match_id"], errors="raise").astype(np.int64)
        missing_cols = [c for c in ("team_played_min", "league", "is_half", "label_available_at")
                        if c in meta_1.columns and c not in rep.columns]
        if missing_cols:
            rep = rep.merge(meta_1[["match_id", *missing_cols]], on="match_id", how="left", validate="many_to_one")
    if "team_played_min" in rep.columns:
        rep["round_no"] = pd.to_numeric(rep["team_played_min"], errors="coerce") + 1
    ko_bjt = pd.to_datetime(rep["kickoff_utc"], format="mixed", utc=True).dt.tz_convert("Asia/Shanghai")
    sday = (ko_bjt - pd.Timedelta(hours=12)).dt.normalize()
    rep["sales_day"] = sday.dt.strftime("%Y-%m-%d")
    iso = sday.dt.isocalendar()
    rep["sales_week"] = iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)
    return rep.reset_index(drop=True)


def attach_decision_and_ready_times(
    frame: pd.DataFrame, *, decision_lead_minutes: int = 20, settle_buffer_minutes: int = 150,
) -> pd.DataFrame:
    """补齐严格因果概率头所需的 decision_as_of_utc 与 ready_at（max(kickoff+150m, label_available_at)）。"""
    out = frame.copy()
    ko_utc = pd.to_datetime(out["kickoff_utc"], format="mixed", utc=True)
    out["decision_as_of_utc"] = ko_utc - pd.Timedelta(minutes=decision_lead_minutes)
    ready = ko_utc + pd.Timedelta(minutes=settle_buffer_minutes)
    if "label_available_at" in out.columns:
        la = pd.to_datetime(out["label_available_at"], format="mixed", utc=True, errors="coerce")
        ready = pd.to_datetime(np.where(la.notna() & (la > ready), la, ready), utc=True)
    out["ready_at"] = ready
    return out


def run_monthly_prob_head(
    live_pool: pd.DataFrame,
    extra_cols: Sequence[str] = (),
    min_matches: int = 200,
    c: float = 0.1,
) -> pd.DataFrame:
    """按真实月窗顺序，仅用严格历史前缀 (decision < cutoff & ready <= cutoff) 滚动拟合 r/t 概率头。"""
    df = live_pool.copy()
    z_col = "score_raw_odd" if "score_raw_odd" in df.columns else "score"
    df["z"] = pd.to_numeric(df[z_col], errors="coerce").astype(float)
    windows = sorted(df["window_id"].astype(str).unique())
    out_parts: list[pd.DataFrame] = []
    for wid in windows:
        valid = df.loc[df["window_id"].astype(str).eq(wid)].copy()
        cutoff = valid["decision_as_of_utc"].min()
        head = SettlementProbabilityHead(min_matches=min_matches, c=c)
        head.fit_prefix(df, cutoff=cutoff, extra_cols=extra_cols)
        out_parts.append(head.predict(valid, side=None, extra_cols=extra_cols))
    return pd.concat(out_parts, ignore_index=True)


def calibration_metrics(df: pd.DataFrame, dev_seasons: Sequence[str] = DEV_SEASONS) -> dict[str, Any]:
    """在开发季非冷启动样本上计算真 y_unb 的 Brier / LogLoss 与合法状态 NLL。"""
    sub = df.loc[df["season"].isin(dev_seasons) & (~df["cold_start"].astype(bool)) & df["p_unb"].notna()].copy()
    if sub.empty:
        return {"n": 0, "brier_unb": np.nan, "logloss_unb": np.nan, "state_nll": np.nan, "mean_p_unb": np.nan, "emp_unb": np.nan}
    y_unb = (sub["unit"].astype(float) >= -1e-12).astype(float).to_numpy()
    p = np.clip(sub["p_unb"].astype(float).to_numpy(), 1e-6, 1.0 - 1e-6)
    brier = float(np.mean((p - y_unb) ** 2))
    ll = float(-np.mean(y_unb * np.log(p) + (1.0 - y_unb) * np.log(1.0 - p)))
    nll_list = []
    for u, st_map in zip(sub["unit"].astype(float), sub["states"]):
        u_key = 0.0 if abs(u) < 1e-9 else round(float(u) * 2.0) / 2.0
        prob = float(st_map.get(u_key, 1e-6)) if isinstance(st_map, dict) else 1e-6
        nll_list.append(-np.log(max(prob, 1e-6)))
    return {
        "n": int(len(sub)),
        "brier_unb": round(brier, 5),
        "logloss_unb": round(ll, 5),
        "state_nll": round(float(np.mean(nll_list)), 5),
        "mean_p_unb": round(float(np.mean(p) * 100.0), 2),
        "emp_unb": round(float(np.mean(y_unb) * 100.0), 2),
    }
