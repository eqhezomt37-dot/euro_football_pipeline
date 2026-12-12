"""对偶反对称变换、特征软截断、时间衰减与多视角分组工具。

核心数学不变量：
  对于同一对盘口 (A, B)（共享 pair_id），特征差分满足 X'(A) + X'(B) = 0，
  对偶去噪后的模型评分满足 s(A) + s(B) = 0，彻底屏蔽单边均值漂移与脆弱方向截距。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _check_pair_counts(pids: np.ndarray) -> None:
    """严格拒绝无法唯一组成双边盘口的重复 pair_id。"""
    counts = pd.Series(pids).value_counts()
    repeated = counts[counts > 2]
    if not repeated.empty:
        pid = repeated.index[0]
        raise ValueError(f"pair_id {pid!r} 出现 {int(repeated.iloc[0])} 行，最多允许 2 行")


def make_pair_diff(df_sub: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """将双边盘口特征转化为严格反对称的对偶差分特征 0.5 * (X_i - X_j)。

    对结构性缺失 (NaN/Inf) 做对称零填充，确保保持 X'(A) + X'(B) = 0 且不污染线性/核模型。
    """
    X = np.nan_to_num(df_sub[cols].values.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    pids = df_sub["pair_id"].values
    n = len(pids)
    # 快路径：连续成对排列时直接用向量化切片（20 万行耗时 < 10ms，与通用路径逐元素等价）
    if n >= 2 and (n % 2 == 0) and np.all(pids[0::2] == pids[1::2]):
        if len(pd.unique(pids[0::2])) != n // 2:
            _check_pair_counts(pids)
        out = np.empty_like(X)
        diff = 0.5 * (X[0::2] - X[1::2])
        out[0::2] = diff
        out[1::2] = -diff
        return out

    _check_pair_counts(pids)
    cnt = df_sub.groupby("pair_id")["pair_id"].transform("count").values
    out = X.copy()
    idx_map: dict = {}
    for i, (pid, c) in enumerate(zip(pids, cnt)):
        if c == 2:
            if pid in idx_map:
                j = idx_map[pid]
                diff = 0.5 * (X[i] - X[j])
                out[i] = diff
                out[j] = -diff
            else:
                idx_map[pid] = i
    return out


def add_dual_arr(df_sub: pd.DataFrame, vals: np.ndarray) -> np.ndarray:
    """对同一 pair_id 下的双边盘口预测值做反对称对偶去噪：s_i - 0.5 * (s_i + s_j)。"""
    vals = np.asarray(vals, dtype=float)
    pids = df_sub["pair_id"].values
    n = len(pids)
    # 快路径：连续成对排列时直接用 O(N) NumPy 切片计算，与 s_i - 0.5*(s_i+s_j) 严格等价
    if n >= 2 and (n % 2 == 0) and np.all(pids[0::2] == pids[1::2]):
        if len(pd.unique(pids[0::2])) != n // 2:
            _check_pair_counts(pids)
        out = np.empty(n, dtype=float)
        half_diff = 0.5 * (vals[0::2] - vals[1::2])
        out[0::2] = half_diff
        out[1::2] = -half_diff
        return out

    _check_pair_counts(pids)
    tmp = pd.Series(vals, index=df_sub.index)
    p_sum = tmp.groupby(df_sub["pair_id"]).transform("sum").values
    p_cnt = tmp.groupby(df_sub["pair_id"]).transform("count").values
    return np.where(p_cnt == 2, vals - 0.5 * p_sum, vals)


def norm_wz(v: np.ndarray, clip: float = 3.0) -> np.ndarray:
    """Winsorized Z-Score：按样本标准差缩放并温和截断至 [-clip, +clip]。"""
    v = np.asarray(v, dtype=float)
    sd = float(np.std(v))
    return np.clip(v / sd, -clip, clip) if sd > 1e-9 else np.zeros_like(v)


def soft_tanh_clip(X_s: np.ndarray, scale: float = 3.0) -> np.ndarray:
    """平滑 Tanh 软截断：温和压制极端特征离群值冲顶，同时严格保持反对称性。"""
    return scale * np.tanh(X_s / scale)


def compute_time_weights(
    rel_rounds: np.ndarray,
    ref_round: float,
    decay: float = 0.85,
) -> np.ndarray:
    """计算轻度时间衰减样本权重（均值为 1.0）。"""
    age = np.maximum(1.0, float(ref_round) - np.asarray(rel_rounds, dtype=float))
    sw = float(decay) ** (age - 1.0)
    return sw / float(np.mean(sw))


def add_view_group_columns(df: pd.DataFrame) -> pd.DataFrame:
    """为数据集补充标准多粒度视角分组列（不修改原 DataFrame）。"""
    out = df.copy()
    is_hcap = out["kind"] == "hcap"
    out["_grp6"] = out["mcat"] + "_" + np.where(is_hcap, "hcap", "ou")
    out["_grp7"] = np.where(
        (out["mcat"] == "corner") & (out["kind"] == "total"),
        "corner_total",
        out["_grp6"],
    )
    out["_grp_fh"] = out["_grp6"] + "_" + np.where(out["is_half"].astype(int) == 1, "H1", "FT")
    out["_grp1"] = "ALL"
    return out
