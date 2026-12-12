"""特征体检模块：按适用玩法与对偶差分巡检特征活性与跨季 ICIR。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from model.core.antisym import make_pair_diff
from model.core.feature_catalog import FEATURE_CATALOG
from model.core.walkforward_icir import compute_seasonal_icir


def _pair_diff(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    if "pair_id" in df:
        return make_pair_diff(df, cols)
    return np.nan_to_num(df[cols].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)


def build_feature_audit(
    df: pd.DataFrame, feature_cols: list[str], target_col: str = "unit", by_mcat: bool = True,
    *, dev_seasons=("2023-24", "2024-25", "2025-26"), allow_target_on_opened_holdout=False,
    target_free_only=False, view_name="default", timing="closing_proxy_early", data_snapshot_id="unknown",
) -> pd.DataFrame:
    """按适用玩法巡检特征；目标指标默认仅读取 Dev 赛季。"""
    cols = [c for c in feature_cols if c in df.columns]
    output_cols = ["feature", "mcat", "view", "timing", "data_snapshot_id", "raw_std", "pair_diff_std", "missing_rate", "zero_rate", "is_dead_after_diff", "audit_status", "target_scope", "ic_mean", "icir", "sign_consistency", "action"]
    if not cols:
        return pd.DataFrame(columns=output_cols)
    # 数字化赛季标签执行 Dev 红线；纯合成短标签继续兼容旧调用。
    target_df, target_scope = df, "target_free" if target_free_only else "all_available"
    if not target_free_only and "season" in df:
        seasons = df["season"].dropna().astype(str).unique().tolist()
        season_like = any("-" in s and any(ch.isdigit() for ch in s) for s in seasons)
        if season_like and any(s not in dev_seasons for s in seasons):
            target_df = df[df["season"].isin(dev_seasons)]
            if target_df.empty and not allow_target_on_opened_holdout:
                raise ValueError("目标相关体检仅允许使用 dev_seasons；当前输入没有 Dev 行")
            if target_df.empty:
                target_df, target_scope = df, "opened_holdout_allowed"
            else:
                target_scope = "dev_only"
        elif season_like:
            target_scope = "dev_only"
    groups = [(k, g) for k, g in df.groupby("mcat", dropna=False)] if by_mcat and "mcat" in df else [("ALL", df)]
    if by_mcat and not any(str(key) == "ALL" for key, _ in groups):
        groups.append(("ALL", df))
    rows = []
    for mcat, group in groups:
        applicable_cols = [c for c in cols if mcat == "ALL" or mcat in FEATURE_CATALOG.get(c, {}).get("applicable_markets", ("goal", "corner", "card"))]
        diffs = _pair_diff(group, cols)
        metric_group = target_df if mcat == "ALL" else target_df[target_df["mcat"].eq(mcat)] if "mcat" in target_df else target_df
        metric_group = metric_group.loc[metric_group.index.intersection(group.index)]
        if not target_free_only and target_col in metric_group and "season" in metric_group and applicable_cols:
            metric_diff = _pair_diff(metric_group, applicable_cols)
            metric_frame = metric_group.copy()
            metric_frame.loc[:, applicable_cols] = metric_diff
            ic = compute_seasonal_icir(metric_frame, applicable_cols, target_col=target_col)
        else:
            ic = pd.DataFrame()
        ic_map = ic.set_index("feature").to_dict("index") if len(ic) else {}
        for i, col in enumerate(cols):
            vals = group[col]
            raw_sd = float(vals.std(ddof=0)) if vals.notna().any() else 0.0
            sd = float(np.std(diffs[:, i]))
            stat = ic_map.get(col, {})
            miss = float(vals.isna().mean())
            has_cross_season_evidence = stat.get("n_seasons", 0) >= 2
            status = "not_applicable" if col not in applicable_cols else "source_missing" if miss >= .5 else "raw_constant" if raw_sd <= 1e-12 else "cancelled_by_pair_diff" if sd <= 1e-12 else "low_incremental_value" if has_cross_season_evidence and (stat.get("sign_consistency", 0) < .6 or stat.get("icir", np.nan) == 0) else "active"
            action = {"not_applicable": "当前玩法不适用", "source_missing": "高缺失告警", "raw_constant": "原始常量待核对", "cancelled_by_pair_diff": "对偶差分抵消", "low_incremental_value": "跨季不稳定", "active": "保留"}[status]
            rows.append({"feature": col, "mcat": mcat, "view": view_name, "timing": timing, "data_snapshot_id": data_snapshot_id,
                         "raw_std": raw_sd, "pair_diff_std": sd, "missing_rate": miss, "zero_rate": float(vals.eq(0).mean()),
                         "is_dead_after_diff": status in {"raw_constant", "cancelled_by_pair_diff"}, "audit_status": status,
                         "target_scope": "target_free" if target_free_only else target_scope,
                         "ic_mean": stat.get("ic_mean", np.nan), "icir": stat.get("icir", np.nan),
                         "sign_consistency": stat.get("sign_consistency", np.nan), "action": action})
    return pd.DataFrame(rows, columns=output_cols)
