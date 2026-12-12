"""预测后处理模块：尺度校准半全场冲突惩罚（zpen）与仅作提示用的节奏熵风控指标。"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def apply_zpen(
    df_round: pd.DataFrame,
    score_col: str,
    gamma: float = 0.30,
    grp_sd_map: dict[tuple[str, str, int], float] | None = None,
    return_bundle: bool = False,
) -> np.ndarray | dict[str, np.ndarray]:
    """
    严格单轮/单批内零泄露尺度校准半全场冲突惩罚（Iter 10 提出，Iter 12 Holdout 强验真）：
      1. 在同批同 (mcat, kind, is_half) 子组内按标准差归一化得 z = s / grp_sd
         （消除半场 H1 标准差比全场 FT 小 20%~25% 的系统偏差）；
         若传入 grp_sd_map（来自 OOS 历史参考校准），则使用固定子组标准差，避免小场次日失真；
      2. 查找同场 (match_id, mcat, kind, side_tag) 另一时段 (1 - is_half) 的 z_peer；
      3. 若当前时段孤立冲顶高于另一时段 (z > z_peer)，按比例回撤：
         s_adj = s - gamma * grp_sd * max(0, z - z_peer)。
    """
    s = df_round[score_col].values.astype(float).copy()
    if gamma <= 0.0 or len(df_round) == 0:
        bundle = {"score_policy": s, "peer_score_scaled": s.copy(),
                  "peer_conflict_penalty": np.zeros(len(s)), "skip_reason": np.full(len(s), "", dtype=object)}
        return bundle if return_bundle else s

    sub_key = list(zip(df_round["mcat"], df_round["kind"], df_round["is_half"].astype(int)))
    sub_ser = pd.Series(sub_key, index=df_round.index)
    batch_sd = (
        pd.Series(s, index=df_round.index)
        .groupby(sub_ser)
        .transform(lambda x: max(float(np.std(x)), 1e-6))
        .values
    )
    if grp_sd_map:
        grp_sd = np.array(
            [max(float(grp_sd_map.get(k, batch_sd[i])), 1e-6) for i, k in enumerate(sub_key)],
            dtype=float,
        )
    else:
        grp_sd = batch_sd
    z = s / grp_sd

    # 纯向量化计算同场同方向另一时段 (1 - is_half) 的 z_mean，消除 iterrows() 热点
    is_h = df_round["is_half"].to_numpy(dtype=int)
    target_team = pd.Series("", index=df_round.index, dtype=object)
    team_total = df_round["kind"].eq("team_total")
    if "target_team" in df_round.columns:
        target_team.loc[team_total] = df_round.loc[team_total, "target_team"].fillna("").astype(str)
    if "market_key" in df_round.columns:
        market_key = df_round["market_key"].fillna("").astype(str)
        target_team.loc[team_total & market_key.str.startswith("home_")] = "home"
        target_team.loc[team_total & market_key.str.startswith("away_")] = "away"
    if "market" in df_round.columns:
        market = df_round["market"].fillna("").astype(str)
        target_team.loc[team_total & market.str.contains("主队", regex=False)] = "home"
        target_team.loc[team_total & market.str.contains("客队", regex=False)] = "away"

    work = pd.DataFrame({
        "match_id": df_round["match_id"].to_numpy(),
        "mcat": df_round["mcat"].to_numpy(),
        "kind": df_round["kind"].to_numpy(),
        "target_team": target_team.to_numpy(),
        "side_tag": df_round["side_tag"].to_numpy(),
        "is_half": is_h,
        "z": z,
    })
    valid_identity = ~team_total.to_numpy() | target_team.ne("").to_numpy()
    # 未解析主客身份的单队盘不进入分组，避免空串把主客队合并成同一 peer。
    work.loc[~valid_identity, "target_team"] = [f"__unresolved_{i}" for i in np.flatnonzero(~valid_identity)]
    grp_means = work.groupby(["match_id", "mcat", "kind", "target_team", "side_tag", "is_half"], sort=False)["z"].mean()
    peer_idx = pd.MultiIndex.from_arrays([
        work["match_id"],
        work["mcat"],
        work["kind"],
        work["target_team"],
        work["side_tag"],
        1 - is_h,
    ])
    peer_z = grp_means.reindex(peer_idx).to_numpy(dtype=float)
    miss = np.isnan(peer_z)
    if miss.any():
        peer_z[miss] = z[miss]
    peer_score = peer_z * grp_sd
    skip_reason = np.full(len(s), "", dtype=object)
    skip_reason[~valid_identity] = "team_total_identity_unresolved"
    if (~valid_identity).any():
        warnings.warn(f"zpen 跳过 {int((~valid_identity).sum())} 行缺少主客身份的 team_total，避免主客混组。",
                      RuntimeWarning, stacklevel=2)
    skipped = (~valid_identity) | miss
    skip_reason[miss & valid_identity] = "peer_missing"
    penalty = float(gamma) * np.maximum(0.0, s - peer_score)
    penalty[skipped] = 0.0
    adjusted = s - penalty
    bundle = {"score_policy": adjusted, "peer_score_scaled": peer_score,
              "peer_conflict_penalty": penalty, "skip_reason": skip_reason}
    return bundle if return_bundle else adjusted


