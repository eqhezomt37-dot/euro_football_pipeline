"""P3 折内预处理与双边方向不变量；所有统计量只由 fit 输入估计。"""
from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import pandas as pd

from model.core.canonical_center import CanonicalPrefixCenterer
from products.settlement import five_state_geometry


def pair_indices(df: pd.DataFrame) -> np.ndarray:
    """按规范市场、盘口与方向严格配对；任何不完整或歧义组均拒绝。"""
    required = {"match_id", "market", "kind", "side", "line"}
    if not required.issubset(df.columns):
        raise ValueError(f"pairing missing columns: {sorted(required - set(df.columns))}")
    ids = pd.to_numeric(df["match_id"], errors="raise")
    if not pd.api.types.is_integer_dtype(ids.dtype) or ids.isna().any():
        raise ValueError("match_id must remain lossless int64")
    ids = ids.to_numpy(dtype=np.int64)
    lines = pd.to_numeric(df["line"], errors="raise").to_numpy(dtype=np.float64)
    sides = df["side"].astype(str).to_numpy()
    kinds = df["kind"].astype(str).to_numpy()
    markets = df["market"].astype(str).to_numpy()
    if not np.isfinite(lines).all():
        raise ValueError("line must be finite")
    groups: dict[tuple, list[int]] = {}
    for i, (mid, market, kind, line) in enumerate(zip(ids, markets, kinds, lines)):
        hcap = kind in ("hcap", "handicap")
        key_line = round(abs(float(line)) if hcap else float(line), 6)
        groups.setdefault((int(mid), market, key_line), []).append(i)
    opp = np.full(len(df), -1, dtype=np.int64)
    for key, ix in groups.items():
        if len(ix) != 2:
            raise ValueError(f"pair must have exactly two rows: {key}")
        a, b = ix
        hcap = kinds[a] in ("hcap", "handicap")
        wanted = {"home", "away"} if hcap else {"over", "under"}
        if {sides[a], sides[b]} != wanted:
            raise ValueError(f"pair direction mismatch: {key}")
        if hcap and abs(lines[a] + lines[b]) > 1e-9:
            raise ValueError(f"handicap lines are not opposite: {key}")
        opp[a], opp[b] = b, a
    if np.any(opp < 0) or not np.array_equal(opp[opp], np.arange(len(df), dtype=np.int64)):
        raise ValueError("pairing is not a complete involution")
    return opp


def reverse_5bit_mask(mask):
    """把五态 bitmask 按 FL↔FW、HL↔HW、Push 固定交换。"""
    values = np.asarray(mask, dtype=np.int64)
    out = np.zeros_like(values)
    for state in range(5):
        out |= ((values >> state) & 1) << (4 - state)
    return int(out) if out.ndim == 0 else out


def verify_flip_invariants(df, X, anti_idx, sym_idx, probs=None):
    """断言双边特征、合法态和标签交换；可选核验预测概率镜像。"""
    opp = pair_indices(df)
    x = np.asarray(X, dtype=np.float64)
    anti_idx, sym_idx = np.asarray(anti_idx, dtype=np.int64), np.asarray(sym_idx, dtype=np.int64)
    if x.shape[0] != len(df):
        raise ValueError("X row count mismatch")
    anti_err = float(np.max(np.abs(x[:, anti_idx] + x[opp][:, anti_idx]))) if len(anti_idx) else 0.0
    sym_err = float(np.max(np.abs(x[:, sym_idx] - x[opp][:, sym_idx]))) if len(sym_idx) else 0.0
    if anti_err >= 1e-10 or sym_err >= 1e-10:
        raise AssertionError(f"feature flip mismatch: anti={anti_err}, sym={sym_err}")
    result = {"max_anti_sum": anti_err, "max_sym_diff": sym_err, "k0_nonnegative_lower_bound_rows": 0}
    if "kind" in df and "is_star" in df:
        geo = pd.DataFrame({"kind": df.kind, "side": df.side, "line": df.line, "is_star": df.is_star})
        _, _, masks = five_state_geometry(geo)
        mismatched = masks[opp] != reverse_5bit_mask(masks)
        # k == 0 total under has no left-tail state and is an explicitly recorded boundary.
        k0 = int(np.sum((df.kind.isin(["total", "team_total"]) & (pd.to_numeric(df.line).to_numpy() == 0))))
        result["k0_nonnegative_lower_bound_rows"] = k0
        if np.any(mismatched):
            # The lower-bound edge is documented; all other geometry must mirror exactly.
            bad = mismatched.copy()
            if k0:
                bad &= ~df.kind.isin(["total", "team_total"]).to_numpy()[opp]
            if bad.any():
                raise AssertionError("legal five-state masks do not reverse")
    if "unit" in df:
        unit = pd.to_numeric(df.unit).to_numpy(dtype=np.float64)
        y5 = np.searchsorted(np.asarray([-1., -.5, 0., .5, 1.], dtype=np.float64), unit)
        if not np.allclose(unit[opp], -unit, atol=0, rtol=0) or not np.array_equal(y5[opp], 4 - y5):
            raise AssertionError("paired labels do not reverse")
    if probs is not None:
        p = np.asarray(probs, dtype=np.float64)
        if p.shape != (len(df), 5):
            raise ValueError("probs must have shape (N, 5)")
        dif = np.abs(p - p[opp, ::-1])
        units = np.array([-1., -.5, 0., .5, 1.])
        result.update(max_prob_mirror_diff=float(dif.max(initial=0.)),
                      mean_prob_mirror_diff=float(dif.mean()) if dif.size else 0.,
                      mean_abs_ev_pair_sum=float(np.abs(p @ units + p[opp] @ units).mean()) if len(p) else 0.)
    return result


class ComboPreprocessor:
    """折内均值/尺度归一化，并冻结缺失指示列集合。"""
    def __init__(self, feature_cols, missing_indicator_cols=("xg_edge_all", "luck_overperf")):
        self.feature_cols = tuple(feature_cols)
        self.requested_missing_cols = tuple(missing_indicator_cols)
        self.mean_ = None
        self.scale_ = None
        self.missing_cols_ = tuple(c for c in self.requested_missing_cols if c in self.feature_cols)
        self.output_feature_names = ()
        self.metadata = {"kind": "combo_preprocess_not_3way_ablation"}

    def fit(self, tr_df):
        x = tr_df.loc[:, self.feature_cols].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
        if np.isinf(x).any():
            raise ValueError("Inf feature in training fold")
        clean = np.nan_to_num(x, nan=0.0)
        self.mean_ = clean.mean(axis=0) if len(clean) else np.zeros(len(self.feature_cols))
        std = clean.std(axis=0) if len(clean) else np.ones(len(self.feature_cols))
        self.scale_ = np.where(std < 1e-9, 1.0, std)
        self.output_feature_names = (*self.feature_cols, *(f"isna_{c}" for c in self.missing_cols_))
        return self

    def transform(self, df):
        if self.mean_ is None:
            raise RuntimeError("ComboPreprocessor must be fitted first")
        raw = df.loc[:, self.feature_cols].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
        if np.isinf(raw).any():
            raise ValueError("Inf feature in transform data")
        indicators = np.column_stack([np.isnan(df[c].to_numpy(dtype=np.float64)) for c in self.missing_cols_]) if self.missing_cols_ else np.empty((len(df), 0))
        scaled = np.clip((np.nan_to_num(raw, nan=0.0) - self.mean_) / self.scale_, -5.0, 5.0)
        return np.ascontiguousarray(np.column_stack((scaled, indicators)), dtype=np.float64)

    def fit_transform(self, tr_df):
        return self.fit(tr_df).transform(tr_df)


class AntisymDecomposer:
    """从 N 特征中提取严格反对称差分，同时保留绝对尺度对称量。"""
    def __init__(self, feature_names, tol=1e-8):
        self.feature_names, self.tol = tuple(feature_names), float(tol)
        self.col_roles, self.anti_indices, self.sym_indices = [], [], []
        self.output_feature_names = ()

    def fit(self, tr_df, Z_tr):
        opp = pair_indices(tr_df)
        z = np.asarray(Z_tr, dtype=np.float64)
        if z.shape != (len(tr_df), len(self.feature_names)):
            raise ValueError("Z_tr shape mismatch")
        cols, anti, sym, roles = [], [], [], []
        for j, name in enumerate(self.feature_names):
            diff, summ = .5 * (z[:, j] - z[opp, j]), .5 * (z[:, j] + z[opp, j])
            pure_sym, pure_anti = np.max(np.abs(diff), initial=0.) <= self.tol, np.max(np.abs(summ), initial=0.) <= self.tol
            if pure_sym:
                role, vals = "pure_sym", ((f"{name}__sym", summ, "sym"),)
            elif pure_anti:
                role, vals = "pure_anti", ((f"{name}__anti", diff, "anti"),)
            else:
                role, vals = "mixed", ((f"{name}__anti", diff, "anti"), (f"{name}__sym", summ, "sym"))
            roles.append({"feature": name, "role": role})
            for out_name, _, typ in vals:
                idx = len(cols); cols.append(out_name)
                (anti if typ == "anti" else sym).append(idx)
        self.col_roles, self.anti_indices, self.sym_indices = roles, anti, sym
        self.output_feature_names = tuple(cols)
        return self

    def transform(self, df, Z):
        opp = pair_indices(df)
        z = np.asarray(Z, dtype=np.float64)
        out = []
        for j, role in enumerate(self.col_roles):
            diff, summ = .5 * (z[:, j] - z[opp, j]), .5 * (z[:, j] + z[opp, j])
            if role["role"] == "pure_sym": out.append(summ)
            elif role["role"] == "pure_anti": out.append(diff)
            else: out.extend((diff, summ))
        return np.ascontiguousarray(np.column_stack(out), dtype=np.float64)


class CausalC1Preprocessor:
    def __init__(self, feature_cols, missing_indicator_cols=("xg_edge_all", "luck_overperf")):
        self.feature_cols = tuple(feature_cols)
        self.centerer = CanonicalPrefixCenterer(cols=self.feature_cols)
        self.combo = ComboPreprocessor(self.feature_cols, missing_indicator_cols)
        self.output_feature_names = ()

    @staticmethod
    def _ready(df):
        out = df.copy()
        if "side_tag" not in out and "side" in out: out["side_tag"] = out["side"]
        for col, default in (("is_half", 0), ("league", "unknown"), ("mcat", "goal"), ("kind", "total"), ("match_id", np.arange(len(out), dtype=np.int64))):
            if col not in out: out[col] = default
        return out

    def fit(self, tr_df):
        tr = self._ready(tr_df)
        self.centerer.fit(tr)
        self.combo.fit(self.centerer.transform(tr))
        self.output_feature_names = self.combo.output_feature_names
        return self

    def transform(self, df):
        return self.combo.transform(self.centerer.transform(self._ready(df)))

    def fit_transform(self, tr_df):
        return self.fit(tr_df).transform(tr_df)


def distribution_diagnostics(tr_df_raw, tr_df_c1, feature_cols=None):
    """记录 C1 前后 goal/corner/card 在真实特征列上的均值、尺度及跨市场尺度比。"""
    result = {"before": {}, "after": {}}
    use_cols = list(feature_cols) if feature_cols is not None else None
    for tag, frame in (("before", tr_df_raw), ("after", tr_df_c1)):
        for market in ("goal", "corner", "card"):
            cols = [c for c in (use_cols if use_cols is not None else frame.columns) if c in frame and c != "mcat"]
            vals = frame.loc[frame.mcat.eq(market), cols].select_dtypes(include=[np.number]).to_numpy(dtype=float) if "mcat" in frame else np.empty((0, 0))
            result[tag][market] = {"mean": float(np.nanmean(vals)) if vals.size else None, "std": float(np.nanstd(vals)) if vals.size else None}
    scales = [v["std"] for v in result["after"].values() if v["std"] is not None and v["std"] > 0]
    result["after_cross_market_scale_ratio"] = max(scales) / min(scales) if scales else None
    return result


class AntisymCausalC1Preprocessor:
    def __init__(self, feature_cols, missing_indicator_cols=("xg_edge_all", "luck_overperf")):
        self.causal = CausalC1Preprocessor(feature_cols, missing_indicator_cols)
        self.decomposer = None
        self.output_feature_names = ()
        self.anti_indices, self.sym_indices = [], []

    def fit(self, tr_df):
        z = self.causal.fit_transform(tr_df)
        self.decomposer = AntisymDecomposer(self.causal.output_feature_names).fit(tr_df, z)
        self.output_feature_names = self.decomposer.output_feature_names
        self.anti_indices, self.sym_indices = self.decomposer.anti_indices, self.decomposer.sym_indices
        return self

    def transform(self, df):
        return self.decomposer.transform(df, self.causal.transform(df))

    def fit_transform(self, tr_df):
        return self.fit(tr_df).transform(tr_df)
