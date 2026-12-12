"""阶段 3（前置 4）：5 季严格 Walk-Forward 切分与 ICIR 特征筛选器。"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def generate_walkforward_splits(
    df: pd.DataFrame,
    season_col: str = "season",
    min_train_seasons: int = 2,
    include_holdout: bool = True,
) -> list[dict]:
    """按归一化赛季升序生成严格 Walk-Forward 切分（如 Train 22/23~24/25 -> Val 25/26 -> Holdout 26/27）。"""
    if df.empty or season_col not in df.columns:
        return []
    seasons = sorted(s for s in df[season_col].dropna().unique() if str(s).strip())
    needed = min_train_seasons + (2 if include_holdout else 1)
    if len(seasons) < needed:
        return []

    splits: list[dict] = []
    end_idx = len(seasons) - (1 if include_holdout else 0)
    for val_pos in range(min_train_seasons, end_idx):
        train_seasons = seasons[:val_pos]
        val_season = seasons[val_pos]
        holdout_season = seasons[val_pos + 1] if include_holdout else None

        train_mask = df[season_col].isin(train_seasons)
        val_mask = df[season_col] == val_season
        split = {
            "train_seasons": list(train_seasons),
            "val_season": val_season,
            "holdout_season": holdout_season,
            "train_idx": df.index[train_mask].to_numpy(),
            "val_idx": df.index[val_mask].to_numpy(),
        }
        if include_holdout:
            split["holdout_idx"] = df.index[df[season_col] == holdout_season].to_numpy()
        splits.append(split)
    return splits


def compute_seasonal_icir(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "unit",
    season_col: str = "season",
    min_samples: int = 30,
    min_seasons: int = 2,
    icir_threshold: float = 0.30,
    consistency_threshold: float = 0.60,
) -> pd.DataFrame:
    """计算每个特征在各独立赛季的 RankIC 均值、标准差、ICIR 与方向一致性，输出保留/剪枝清单。"""
    if df.empty or not feature_cols:
        return pd.DataFrame()

    seasons = sorted(s for s in df[season_col].dropna().unique())
    rows: list[dict] = []

    for feat in feature_cols:
        if feat not in df.columns:
            continue
        ics: list[float] = []
        season_details: dict[str, float] = {}
        for ssn in seasons:
            sub = df.loc[df[season_col] == ssn, [feat, target_col]].dropna()
            if len(sub) < min_samples or sub[feat].nunique() < 2 or sub[target_col].nunique() < 2:
                continue
            rho = float(spearmanr(sub[feat], sub[target_col]).statistic)
            if np.isfinite(rho):
                ics.append(rho)
                season_details[str(ssn)] = round(rho, 4)

        n_s = len(ics)
        if n_s == 0:
            rows.append(
                {
                    "feature": feat,
                    "n_seasons": 0,
                    "ic_mean": np.nan,
                    "ic_std": np.nan,
                    "icir": np.nan,
                    "abs_icir": np.nan,
                    "sign_consistency": 0.0,
                    "keep": False,
                    "prune_reason": "insufficient_samples",
                }
            )
            continue

        ic_mean = float(np.mean(ics))
        ic_std = float(np.std(ics, ddof=1)) if n_s > 1 else 0.0
        icir = (ic_mean / ic_std) if ic_std > 1e-9 else (np.sign(ic_mean) * 10.0 if n_s >= min_seasons else 0.0)
        abs_icir = abs(icir)
        sign_cons = float(np.mean([np.sign(x) == np.sign(ic_mean) for x in ics])) if ic_mean != 0 else 0.0

        reason = ""
        if n_s < min_seasons:
            reason = f"seasons<{min_seasons}"
        elif abs_icir < icir_threshold:
            reason = f"|ICIR|<{icir_threshold}"
        elif sign_cons < consistency_threshold:
            reason = f"consistency<{consistency_threshold}"

        rows.append(
            {
                "feature": feat,
                "n_seasons": n_s,
                "ic_mean": round(ic_mean, 4),
                "ic_std": round(ic_std, 4),
                "icir": round(icir, 4),
                "abs_icir": round(abs_icir, 4),
                "sign_consistency": round(sign_cons, 4),
                "keep": reason == "",
                "prune_reason": reason,
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["keep", "abs_icir"], ascending=[False, False], kind="stable").reset_index(drop=True)
    return out
