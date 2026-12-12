"""盘口支持集约束的亚洲盘二头概率模型（严格按专家报告 P2.1 实现）。"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import tempfile
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def is_vip_signal(p_unb: float, ev: float, cold_start: bool = False) -> bool:
    """统一全赛道 VIP 门槛；冷启动或缺失概率均不授予 VIP。"""
    try:
        p_value, ev_value = float(p_unb), float(ev)
    except (TypeError, ValueError):
        return False
    return bool(
        not cold_start
        and np.isfinite(p_value)
        and np.isfinite(ev_value)
        and p_value >= 0.66
        and ev_value >= 0.0
    )


def compute_board_score(p_unb: float, ev: float, cold_start: bool = False) -> float:
    """映射唯一前台百分制，保证 90+ 与 VIP 严格充要等价。"""
    try:
        p = float(p_unb)
    except (TypeError, ValueError):
        p = 0.0
    if not np.isfinite(p):
        p = 0.0
    p = float(np.clip(p, 0.0, 1.0))
    if not is_vip_signal(p, ev, cold_start):
        # 常规分始终封顶 89，EV 负值和冷启动都无法越过 VIP 分界。
        return round(80.0 + 9.0 * min(p / 0.66, 1.0), 1)
    if p < 0.70:
        score = 90.0 + (p - 0.66) * 125.0
    elif p < 0.73:
        score = 95.0 + (p - 0.70) * (4.0 / 0.03)
    else:
        score = 99.0
    return round(min(score, 99.0), 1)


def _settle_diff(diff: float, line: float, side: str) -> float:
    """给定结算差值（总量/单队为 count，让盘为 H-A），返回亚洲盘单位结算值。"""
    is_hcap = side in {"home", "away"}
    # 让盘语义：home 为 (H - A) + line，away 为对偶 -(H - A) - line
    # 总量语义：over 为 count - line，under 为对偶 line - count
    quarter = round(abs(line) * 4) % 2 == 1
    if quarter:
        low = np.floor(line * 2.0) / 2.0
        high = low + 0.5
        vals = []
        for split in (low, high):
            if is_hcap:
                adj = (diff + split) if side == "home" else -(diff + split)
            else:
                adj = (diff - split) if side == "over" else (split - diff)
            vals.append(1.0 if adj > 0 else -1.0 if adj < 0 else 0.0)
        return float(np.mean(vals))
    if is_hcap:
        adj = (diff + line) if side == "home" else -(diff + line)
    else:
        adj = (diff - line) if side == "over" else (line - diff)
    return 1.0 if adj > 0 else -1.0 if adj < 0 else 0.0


@dataclass(frozen=True)
class ContractSupport:
    """单份合同由离散计数/差值域可达的结算边界与状态集合。"""

    line: float
    side: str
    boundary: float
    states: tuple[float, ...]
    support_type: str


@lru_cache(maxsize=4096)
def contract_support(line: float, side: str, max_count: int = 40) -> ContractSupport:
    """枚举合法状态并解析半球/整数/四分线边界（兼容总量非负域与让盘正负线）。"""
    if side not in {"over", "under", "home", "away"}:
        raise ValueError(f"unsupported side: {side}")
    line_f = float(line)
    if not np.isfinite(line_f):
        raise ValueError(f"line must be finite: {line}")
    is_hcap = side in {"home", "away"}
    if not is_hcap and line_f < 0:
        # 极少数历史半场大小球脏线（如 -0.25/-0.75）做非负绝对值兜底，不中断整表评估
        line_f = abs(line_f)

    frac_q = round(line_f * 4) % 4
    if frac_q == 2:
        support_type = "half"
    elif frac_q == 0:
        support_type = "integer"
    elif frac_q in (1, 3):
        support_type = "quarter"
    else:
        raise ValueError(f"Asian line must use integer, half or quarter increments: {line}")

    if abs(line_f * 4 - round(line_f * 4)) > 1e-6:
        raise ValueError(f"Asian line must use integer, half or quarter increments: {line}")

    if is_hcap:
        bound = max(20, int(np.ceil(abs(line_f))) + 4)
        grid = range(-bound, bound + 1)
    else:
        bound = max(max_count, int(np.ceil(line_f)) + 4)
        grid = range(0, bound + 1)
    states = tuple(sorted({_settle_diff(float(v), line_f, side) for v in grid}))

    if support_type == "half":
        boundary = 0.0
    elif support_type == "integer":
        boundary = 0.0
    else:
        # 从真实合法状态中读取唯一的半结算态（+0.5 或 -0.5）
        half_states = [u for u in states if abs(abs(u) - 0.5) < 1e-9]
        boundary = float(half_states[0]) if half_states else 0.0

    return ContractSupport(line_f, side, boundary, states, support_type)


def canonical_side(market_key: str, side_tag: str) -> str:
    """总量/单队盘用 over，亚洲让球/让牌用 home 作为 canonical 拟合侧。"""
    if side_tag in {"over", "under"}:
        return "over"
    if side_tag in {"home", "away"}:
        return "home"
    return "over" if market_key in {"total_goals", "team_total", "total_corners", "total_cards"} else "home"


class SettlementProbabilityHead:
    """以 canonical 一侧拟合 r（边界概率）与 t（非边界胜率），对偶侧解析映射。"""

    SCORE_DEF_RAW_ODD = "raw_odd_v1"

    @classmethod
    def validate_metadata(
        cls,
        metadata: dict | None,
        *,
        expected_score_def: str = SCORE_DEF_RAW_ODD,
        expected_canonical_id: str | None = None,
    ) -> tuple[bool, str]:
        """校验概率头与当前底座的分数口径及版本兼容性；旧无标签测试头保持放行。"""
        meta = metadata or {}
        score_def = meta.get("base_score_definition")
        if score_def is not None and str(score_def) != str(expected_score_def):
            return False, f"score_def_mismatch:{score_def}!={expected_score_def}"
        base_cid = meta.get("base_canonical_id")
        if expected_canonical_id and base_cid is not None and str(base_cid) != str(expected_canonical_id):
            return False, f"canonical_id_mismatch:{base_cid}!={expected_canonical_id}"
        return True, "ok"

    def __init__(self, min_matches: int = 200, c: float = 0.1):
        self.min_matches = int(min_matches)
        self.c = float(c)
        self.r_scaler: StandardScaler | None = None
        self.t_scaler: StandardScaler | None = None
        self.r_model: LogisticRegression | None = None
        self.t_model: LogisticRegression | None = None
        self.r_fallback = 0.5
        self.t_fallback = 0.5
        self.enabled = False
        self.cold_start = True
        self.training_matches = 0
        self._r_columns: list[str] = []
        self._t_columns: list[str] = []
        self._line_stats: dict[str, tuple[float, float]] = {}

    def save(self, path: Path, metadata: dict | None = None) -> Path:
        """原子保存轻量概率头及可审计元数据，不触碰现役 V2 模型包。"""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": 1, "head": self, "metadata": metadata or {}}
        fd, temp_name = tempfile.mkstemp(prefix=f".{target.stem}_", suffix=".tmp", dir=target.parent)
        os.close(fd)
        try:
            joblib.dump(payload, temp_name, compress=3)
            os.replace(temp_name, target)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)
        return target

    @classmethod
    def load(cls, path: Path) -> tuple["SettlementProbabilityHead", dict]:
        """加载单独注册的轻量概率头附件。"""
        payload = joblib.load(Path(path))
        if payload.get("schema_version") != 1 or not isinstance(payload.get("head"), cls):
            raise ValueError(f"不支持的概率头附件格式：{path}")
        return payload["head"], dict(payload.get("metadata") or {})

    def _std_line(self, mcat: pd.Series, line: pd.Series, *, fit_stats: bool = False) -> np.ndarray:
        vals = line.astype(float).to_numpy()
        cats = mcat.astype(str).to_numpy()
        out = np.zeros(len(vals), dtype=float)
        if fit_stats:
            self._line_stats = {}
            for cat in ("goal", "corner", "card"):
                mask = cats == cat
                if mask.sum() >= 2:
                    mu = float(np.nanmean(vals[mask]))
                    sd = max(float(np.nanstd(vals[mask])), 1e-6)
                    self._line_stats[cat] = (mu, sd)
        for cat in np.unique(cats):
            mask = cats == cat
            mu, sd = self._line_stats.get(str(cat), (0.0, 1.0))
            out[mask] = (vals[mask] - mu) / sd
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def _build_r_features(self, df: pd.DataFrame, supports: list[ContractSupport], *, fit_stats: bool = False) -> pd.DataFrame:
        st = pd.Series([s.support_type for s in supports], index=df.index)
        bd = pd.Series([s.boundary for s in supports], index=df.index)
        half = df["is_half"].astype(float) if "is_half" in df.columns else pd.Series(0.0, index=df.index)
        return pd.DataFrame({
            "support_integer": st.eq("integer").astype(float),
            "support_q_pos": (st.eq("quarter") & bd.gt(0)).astype(float),
            "support_q_neg": (st.eq("quarter") & bd.lt(0)).astype(float),
            "cat_goal": df["mcat"].astype(str).eq("goal").astype(float),
            "cat_corner": df["mcat"].astype(str).eq("corner").astype(float),
            "cat_card": df["mcat"].astype(str).eq("card").astype(float),
            "abs_z": df["z"].astype(float).abs(),
            "line_std": self._std_line(df["mcat"], df["line"], fit_stats=fit_stats),
            "is_half": half,
        }, index=df.index)

    @staticmethod
    def _build_t_features(df: pd.DataFrame, extra_cols: Sequence[str]) -> pd.DataFrame:
        tf = pd.DataFrame({
            "cat_goal": df["mcat"].astype(str).eq("goal").astype(float),
            "cat_corner": df["mcat"].astype(str).eq("corner").astype(float),
            "cat_card": df["mcat"].astype(str).eq("card").astype(float),
            "z": df["z"].astype(float),
        }, index=df.index)
        for col in extra_cols:
            if col not in df.columns:
                raise ValueError(f"extra feature missing from frame: {col}")
            tf[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float)
        return tf

    def fit(self, frame: pd.DataFrame, extra_cols: Sequence[str] = ()) -> "SettlementProbabilityHead":
        """只使用传入的历史前缀拟合，所有标准化参数均从此前缀估计。"""
        required = {"match_id", "mcat", "z", "line", "side_tag", "unit"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"training frame missing columns: {sorted(missing)}")
        data = frame.copy()
        data["match_id"] = data["match_id"].astype(str)
        self.training_matches = int(data["match_id"].nunique())
        self.enabled = self.training_matches >= self.min_matches
        self.cold_start = not self.enabled
        if not self.enabled:
            return self

        canonical = data.loc[data["side_tag"].isin(["over", "home"])].copy()
        if canonical.empty:
            self.enabled = False
            self.cold_start = True
            return self

        supports = [contract_support(float(row.line), str(row.side_tag)) for row in canonical.itertuples()]
        canonical["boundary"] = [s.boundary for s in supports]
        canonical["support_type"] = [s.support_type for s in supports]
        canonical["y_r"] = np.isclose(canonical["unit"].astype(float), canonical["boundary"]).astype(int)
        canonical["y_t"] = (canonical["unit"].astype(float) > 0.0).astype(int)

        r_features = self._build_r_features(canonical, supports, fit_stats=True)
        t_features = self._build_t_features(canonical, extra_cols)
        self._r_columns, self._t_columns = list(r_features.columns), list(t_features.columns)

        # 半数线 r 恒为 0，仅在可达边界的整数/四分线样本上拟合 r
        has_boundary = canonical["support_type"].isin(["integer", "quarter"])
        self.r_model, self.r_scaler, self.r_fallback = self._fit_binary(
            r_features.loc[has_boundary], canonical.loc[has_boundary, "y_r"],
        )
        # 仅在非边界样本上拟合条件胜率 t = P(U=+1 | U!=c)
        non_boundary = ~canonical["y_r"].astype(bool)
        self.t_model, self.t_scaler, self.t_fallback = self._fit_binary(
            t_features.loc[non_boundary], canonical.loc[non_boundary, "y_t"],
        )
        return self

    def fit_prefix(self, frame: pd.DataFrame, cutoff, extra_cols: Sequence[str] = ()) -> "SettlementProbabilityHead":
        """严格只用决策早于 cutoff 且标签已 ready 的历史 OOF 前缀拟合。"""
        required = {"decision_as_of_utc", "ready_at"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"causal frame missing columns: {sorted(missing)}")
        cutoff_ts = pd.Timestamp(cutoff)
        if cutoff_ts.tzinfo is None:
            cutoff_ts = cutoff_ts.tz_localize("UTC")
        decision = pd.to_datetime(frame["decision_as_of_utc"], utc=True)
        ready = pd.to_datetime(frame["ready_at"], utc=True)
        prefix = frame.loc[(decision < cutoff_ts) & (ready <= cutoff_ts)]
        return self.fit(prefix, extra_cols=extra_cols)

    def _fit_binary(self, features: pd.DataFrame, target: pd.Series):
        y = target.to_numpy(dtype=int)
        fallback = float((y.sum() + 1) / (len(y) + 2)) if len(y) else 0.5
        if len(y) == 0 or len(np.unique(y)) < 2:
            return None, None, fallback
        x_raw = np.nan_to_num(features.to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        scaler = StandardScaler().fit(x_raw)
        x = scaler.transform(x_raw)
        model = LogisticRegression(C=self.c, penalty="l2", solver="lbfgs", max_iter=500)
        model.fit(x, y)
        return model, scaler, fallback

    def predict(self, frame: pd.DataFrame, side: str | None = None, extra_cols: Sequence[str] = ()) -> pd.DataFrame:
        """支持混有多种 side_tag 的整表预测，输出合法状态概率与 P_unb/P_profit/EV。"""
        result = frame.copy().reset_index(drop=True)
        required = {"mcat", "z", "line", "side_tag", "hk_odds"}
        missing = required - set(result.columns)
        if missing:
            raise ValueError(f"prediction frame missing columns: {sorted(missing)}")
        if result.empty:
            for col in ("r", "t", "c", "cold_start", "states", "p_unb", "p_profit", "W", "L", "ev", "hk_be"):
                result[col] = []
            return result

        actual_sides = [str(side)] * len(result) if side is not None else result["side_tag"].astype(str).tolist()
        canon_sides = [canonical_side("", s) for s in actual_sides]
        is_dual = np.array([a != c for a, c in zip(actual_sides, canon_sides)], dtype=bool)

        if not self.enabled:
            result["r"] = np.nan
            result["t"] = np.nan
            result["cold_start"] = True
            result["p_unb"] = np.nan
            result["p_profit"] = np.nan
            result["W"] = np.nan
            result["L"] = np.nan
            result["ev"] = np.nan
            result["hk_be"] = np.nan
            sup = [contract_support(float(l), s) for l, s in zip(result["line"].astype(float), actual_sides)]
            result["states"] = [s.states for s in sup]
            result["c"] = [s.boundary for s in sup]
            return result

        # 将对偶行翻回 canonical 侧计算 (r, t)，再按解析对偶关系映射回实际侧
        pred = result.copy()
        z_arr = pred["z"].astype(float).to_numpy()
        line_arr = pred["line"].astype(float).to_numpy()
        is_hcap_dual = np.array([a == "away" for a in actual_sides], dtype=bool)
        z_canon = np.where(is_dual, -z_arr, z_arr)
        # 客队让盘的 canonical 主队盘口线为其相反数；over/under 共享同一非负盘口线
        line_canon = np.where(is_hcap_dual, -line_arr, line_arr)
        pred["z"] = z_canon
        pred["line"] = line_canon

        # 额外特征若是反对称方向特征，在对偶侧同样需要取反
        for col in extra_cols:
            vals = pd.to_numeric(pred[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            pred[col] = np.where(is_dual, -vals, vals)

        canon_supports = [contract_support(float(l), cs) for l, cs in zip(line_canon, canon_sides)]
        rf = self._build_r_features(pred, canon_supports, fit_stats=False)
        tf = self._build_t_features(pred, extra_cols)
        r_canon = self._proba(rf, self.r_model, self.r_scaler, self.r_fallback)
        t_canon = self._proba(tf, self.t_model, self.t_scaler, self.t_fallback)

        r_out = np.zeros(len(result), dtype=float)
        t_out = np.zeros(len(result), dtype=float)
        c_out = np.zeros(len(result), dtype=float)
        states_out: list[dict[float, float]] = []
        p_unb = np.zeros(len(result), dtype=float)
        p_profit = np.zeros(len(result), dtype=float)
        w_vals = np.zeros(len(result), dtype=float)
        l_vals = np.zeros(len(result), dtype=float)

        for i, cs in enumerate(canon_supports):
            rr = 0.0 if cs.support_type == "half" else float(np.clip(r_canon[i], 1e-6, 1.0 - 1e-6))
            tt = float(np.clip(t_canon[i], 1e-6, 1.0 - 1e-6))
            # 非负计数物理退化（如 Over 0 缺 -1、Over 0.25 缺 -1）：固定唯一可达非边界态
            if 1.0 not in cs.states:
                tt = 0.0
            if -1.0 not in cs.states:
                tt = 1.0
            if cs.boundary not in cs.states or cs.support_type == "half":
                rr = 0.0

            outcome_p: dict[float, float] = {}
            if -1.0 in cs.states:
                outcome_p[-1.0] = (1.0 - rr) * (1.0 - tt)
            if cs.support_type != "half" and cs.boundary in cs.states:
                outcome_p[cs.boundary] = rr
            if 1.0 in cs.states:
                outcome_p[1.0] = (1.0 - rr) * tt
            tot = sum(outcome_p.values())
            if tot > 0:
                outcome_p = {u: p / tot for u, p in outcome_p.items()}

            if is_dual[i]:
                outcome_p = {(-0.0 if u == 0.0 else -u): p for u, p in outcome_p.items()}
                # 统一 0.0 键名避免 -0.0
                outcome_p = {(0.0 if abs(u) < 1e-12 else u): p for u, p in outcome_p.items()}
                r_out[i] = rr
                t_out[i] = 1.0 - tt
                c_out[i] = 0.0 if abs(cs.boundary) < 1e-12 else -cs.boundary
            else:
                r_out[i] = rr
                t_out[i] = tt
                c_out[i] = cs.boundary

            states_out.append(outcome_p)
            p_unb[i] = sum(p for u, p in outcome_p.items() if u >= -1e-12)
            p_profit[i] = sum(p for u, p in outcome_p.items() if u > 1e-12)
            w_vals[i] = sum(p * max(u, 0.0) for u, p in outcome_p.items())
            l_vals[i] = sum(p * max(-u, 0.0) for u, p in outcome_p.items())

        hk = result["hk_odds"].astype(float).to_numpy()
        result["r"] = r_out
        result["t"] = t_out
        result["c"] = c_out
        result["cold_start"] = False
        result["states"] = states_out
        result["p_unb"] = p_unb
        result["p_profit"] = p_profit
        result["W"] = w_vals
        result["L"] = l_vals
        result["ev"] = hk * w_vals - l_vals
        result["hk_be"] = np.divide(l_vals, w_vals, out=np.full(len(result), np.nan), where=w_vals > 1e-9)
        return result

    @staticmethod
    def _proba(features: pd.DataFrame, model, scaler, fallback: float) -> np.ndarray:
        if model is None:
            return np.full(len(features), float(fallback), dtype=float)
        x_raw = np.nan_to_num(features.to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        return model.predict_proba(scaler.transform(x_raw))[:, 1]
