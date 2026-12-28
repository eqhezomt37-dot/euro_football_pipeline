"""V4 原生模型族适配器及可校验的确定性模型文件。"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import gammaln, softmax
from sklearn.linear_model import LogisticRegression, Ridge

from infrastructure.contracts import Family, canonical_json_bytes


# 冻结附加产品沿用原概率变换，保持计算顺序和数值精度。
def _poisson_pmf_matrix(lam: np.ndarray, max_g: int = 11) -> np.ndarray:
    k = np.arange(max_g + 1, dtype=float)[None, :]
    lam_c = np.clip(lam, 1e-6, 15.0)[:, None]
    return np.exp(k * np.log(lam_c) - lam_c - gammaln(k + 1.0))

def lambdas_to_7probs(lh: np.ndarray, la: np.ndarray, rho: float = 0.0) -> np.ndarray:
    """将 (lh, la) 转为 7 档净胜球分布（支持 Dixon-Coles 低比分修正）。"""
    lh = np.asarray(lh, dtype=float)
    la = np.asarray(la, dtype=float)
    n = len(lh)
    out = np.full((n, 7), np.nan, dtype=float)
    valid = np.isfinite(lh) & np.isfinite(la) & (lh > 0) & (la > 0)
    if not valid.any():
        return out
    lh_v, la_v = lh[valid], la[valid]
    max_g = 11
    ph = _poisson_pmf_matrix(lh_v, max_g=max_g)
    pa = _poisson_pmf_matrix(la_v, max_g=max_g)
    mat = ph[:, :, None] * pa[:, None, :]
    if abs(rho) > 1e-9:
        mat[:, 0, 0] *= np.maximum(0.0, 1.0 - lh_v * la_v * rho)
        mat[:, 1, 0] *= np.maximum(0.0, 1.0 + la_v * rho)
        mat[:, 0, 1] *= np.maximum(0.0, 1.0 + lh_v * rho)
        mat[:, 1, 1] *= np.maximum(0.0, 1.0 - rho)
        mat /= np.maximum(mat.sum(axis=(1, 2), keepdims=True), 1e-12)
    p7 = np.zeros((len(lh_v), 7), dtype=float)
    for d in range(-max_g, max_g + 1):
        val = np.diagonal(mat, offset=-d, axis1=1, axis2=2).sum(axis=1)
        idx = int(np.clip(d, -3, 3)) + 3
        p7[:, idx] += val
    p7 = np.maximum(p7, 1e-12)
    p7 /= p7.sum(axis=1, keepdims=True)
    out[valid] = p7
    return out

def predict_temp_cal_1x2(logp: np.ndarray, X_std: np.ndarray, theta: np.ndarray) -> np.ndarray:
    d = X_std.shape[1]
    tau = theta[0]
    b = theta[1:4]
    W = theta[4:].reshape(d, 3)
    return softmax(tau * logp + b[None, :] + X_std @ W, axis=1)

def zc_calibrate(base, features, bundle):
    """线上与按季回放均使用各自训练期冻结的统计量。"""
    filled = np.where(np.isfinite(features), features, bundle["med"])
    scaled = np.clip((filled - bundle["mu"]) / bundle["sd"], -3.5, 3.5)
    return predict_temp_cal_1x2(np.log(np.clip(base, 1e-6, 1.0)), scaled, bundle["theta"])


class NativePredictor:
    """把库模型统一成 Engine 需要的二维 raw-score callable。"""

    def __init__(self, estimator, family: str, seed: int):
        self.estimator, self._v4_family, self._v4_seed = estimator, family, int(seed)

    def __call__(self, features):
        x = np.asarray(features, dtype=np.float64)
        if self._v4_family in ("logistic", "ridge"):
            # 两端统一按相同 NumPy 运算顺序，避免 sklearn wrapper 路径产生末位舍入差。
            values = x @ np.asarray(self.estimator.coef_, dtype=np.float64).T
            values = values + np.asarray(self.estimator.intercept_, dtype=np.float64)
        elif self._v4_family == "lightgbm":
            booster = getattr(self.estimator, "booster_", self.estimator)
            values = booster.predict(x, raw_score=True)
        elif self._v4_family == "xgboost":
            import xgboost as xgb
            booster = getattr(self.estimator, "get_booster", lambda: self.estimator)()
            values = booster.predict(xgb.DMatrix(x))
        else:
            values = self.estimator.predict(x)
        # 规范到 10 位小数，消除矩阵存储布局造成的末位浮点舍入差。
        return np.round(np.asarray(values, dtype=np.float64), decimals=10).reshape(-1, 1)


def _arrays(features, labels, weights):
    """固定训练矩阵精度，并拒绝缺失特征及非有限标签/权重。"""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels)
    w = np.asarray(weights, dtype=np.float64)
    if x.ndim != 2 or len(x) != len(y) or len(y) != len(w) or not np.isfinite(x).all():
        raise ValueError("训练输入形状错误或特征含非有限值")
    if not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("训练权重必须为正有限值")
    return x, y, w


class _NativeAdapter:
    regression = True

    def fit(self, features, labels, weights, *, seed: int):
        x, y, w = _arrays(features, labels, weights)
        model = self._estimator(seed)
        if self.regression:
            y = np.asarray(y, dtype=np.float64)
        model.fit(x, y, sample_weight=w)
        return NativePredictor(model, self.name, seed)


class LogisticAdapter(_NativeAdapter):
    """二分类逻辑回归，返回正类 decision_function 原始分数。"""

    regression = False
    name = "logistic"
    version = "sklearn-logistic-v1"

    def _estimator(self, seed):
        return LogisticRegression(C=1.0, solver="lbfgs", max_iter=500,
                                   random_state=seed, n_jobs=1)

    def family(self, name: str = "logistic") -> Family:
        return Family(name, self.version, self.fit)


class RidgeAdapter(_NativeAdapter):
    """加权 Ridge 回归，输出连续原始分数。"""

    name = "ridge"
    version = "sklearn-ridge-v1"

    def _estimator(self, seed):
        return Ridge(alpha=1.0, solver="svd")

    def family(self, name: str = "ridge") -> Family:
        return Family(name, self.version, self.fit)


class LightGBMAdapter(_NativeAdapter):
    """单线程确定性 LightGBM 回归族。"""

    name = "lightgbm"
    version = "lightgbm-regressor-v1"

    def _estimator(self, seed):
        import lightgbm as lgb

        return lgb.LGBMRegressor(
            objective="regression", n_estimators=100, learning_rate=0.04,
            num_leaves=7, max_depth=3, min_child_samples=20,
            subsample=0.75, subsample_freq=1, colsample_bytree=0.65,
            reg_alpha=4.0, reg_lambda=25.0, random_state=seed,
            n_jobs=1, verbosity=-1, deterministic=True, force_col_wise=True,
            data_random_seed=seed, feature_fraction_seed=seed, bagging_seed=seed,
        )

    def family(self, name: str = "lightgbm") -> Family:
        return Family(name, self.version, self.fit)


class XGBoostAdapter(_NativeAdapter):
    """单线程 XGBoost 回归族。"""

    name = "xgboost"
    version = "xgboost-regressor-v1"

    def _estimator(self, seed):
        from xgboost import XGBRegressor

        return XGBRegressor(objective="reg:squarederror", tree_method="hist",
                             n_estimators=90, learning_rate=0.04, max_depth=3,
                             min_child_weight=20, subsample=0.75, colsample_bytree=0.65,
                             reg_alpha=4.0, reg_lambda=25.0, random_state=seed,
                             n_jobs=1, nthread=1, verbosity=0)

    def family(self, name: str = "xgboost") -> Family:
        return Family(name, self.version, self.fit)


class CatBoostAdapter(_NativeAdapter):
    """单线程 CatBoost 回归族。"""

    name = "catboost"
    version = "catboost-regressor-v1"

    def _estimator(self, seed):
        from catboost import CatBoostRegressor

        return CatBoostRegressor(loss_function="RMSE", iterations=100, depth=3,
                                  learning_rate=0.04, l2_leaf_reg=25.0,
                                  random_seed=seed, thread_count=1,
                                  verbose=False, allow_writing_files=False)

    def family(self, name: str = "catboost") -> Family:
        return Family(name, self.version, self.fit)


def _canonical_model(model) -> tuple[str, dict[str, Any]]:
    """将已支持模型转成不含 pickle、路径或时间戳的规范结构。"""
    family = getattr(model, "_v4_family", None)
    seed = int(getattr(model, "_v4_seed", 0))
    model = getattr(model, "estimator", model)
    if family in {"ridge", "logistic"}:
        payload = {
            "family": family, "seed": seed,
            "classes": getattr(model, "classes_", np.array([])).tolist(),
            "coef": np.asarray(model.coef_, dtype="<f8").tolist(),
            "intercept": np.asarray(model.intercept_, dtype="<f8").tolist(),
        }
        return "linear-json-v1", payload
    if family == "lightgbm":
        return "lightgbm-text-v1", {"family": family, "seed": seed,
                                    "model": model.booster_.model_to_string(num_iteration=-1)}
    if family == "xgboost":
        raw = bytes(model.get_booster().save_raw(raw_format="json"))
        return "xgboost-json-v1", {"family": family, "seed": seed,
                                   "model_b64": base64.b64encode(raw).decode("ascii")}
    if family == "catboost":
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.cbm"
            model.save_model(str(path), format="cbm")
            raw = path.read_bytes()
        return "catboost-cbm-v1", {"family": family, "seed": seed,
                                  "model_b64": base64.b64encode(raw).decode("ascii")}
    raise TypeError("仅支持由 V4 原生适配器拟合的模型")


# 历史文件的摘要只列这组参数；不能随模型库版本添加默认项。
_ARTIFACT_PARAMS = {
    "logistic": dict(C=1.0, solver="lbfgs", max_iter=500, n_jobs=1),
    "ridge": dict(alpha=1.0, solver="svd"),
    "lightgbm": dict(n_estimators=100, learning_rate=0.04, num_leaves=7, max_depth=3,
                     n_jobs=1, deterministic=True),
    "xgboost": dict(n_estimators=90, learning_rate=0.04, max_depth=3, tree_method="hist", n_jobs=1),
    "catboost": dict(iterations=100, learning_rate=0.04, depth=3, thread_count=1, allow_writing_files=False),
}


def save_deterministic_artifact(model, path: str | Path) -> dict[str, str]:
    """写规范 JSON artifact，返回字节 SHA 和规范参数摘要。"""
    kind, payload = _canonical_model(model)
    family, seed = payload["family"], payload["seed"]
    params = {"kind": kind, "family": family, "seed": seed, "raw_score_round_digits": 10,
              **_ARTIFACT_PARAMS[family]}
    envelope = {"schema": 1, "kind": kind, "params": params, "payload": payload}
    envelope["payload_sha256"] = hashlib.sha256(canonical_json_bytes(envelope)).hexdigest()
    content = canonical_json_bytes(envelope) + b"\n"
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    return {"artifact_sha256": hashlib.sha256(content).hexdigest(),
            "params_sha256": hashlib.sha256(json.dumps(params, sort_keys=True,
                                                        separators=(",", ":")).encode()).hexdigest()}


def load_deterministic_artifact(path: str | Path):
    """校验规范负载摘要后重建预测器；任何内容字节篡改都会拒绝。"""
    envelope = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = envelope.pop("payload_sha256", None)
    raw = canonical_json_bytes(envelope)
    if not isinstance(expected, str) or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("模型 artifact 内容摘要不匹配")
    payload, kind = envelope["payload"], envelope["kind"]
    if kind == "linear-json-v1":
        model = LogisticRegression() if payload["family"] == "logistic" else Ridge()
        model.coef_ = np.asarray(payload["coef"], dtype=np.float64)
        model.intercept_ = np.asarray(payload["intercept"], dtype=np.float64)
        if payload["family"] == "logistic":
            model.classes_ = np.asarray(payload["classes"])
            model.n_features_in_ = model.coef_.shape[1]
        return NativePredictor(model, payload["family"], payload["seed"])
    if kind == "lightgbm-text-v1":
        import lightgbm as lgb
        model = lgb.Booster(model_str=payload["model"])
        return NativePredictor(model, "lightgbm", payload["seed"])
    if kind == "xgboost-json-v1":
        import xgboost as xgb
        booster = xgb.Booster()
        booster.load_model(bytearray(base64.b64decode(payload["model_b64"])))
        return NativePredictor(booster, "xgboost", payload["seed"])
    if kind == "catboost-cbm-v1":
        import tempfile
        from catboost import CatBoostRegressor
        model = CatBoostRegressor(thread_count=1, verbose=False)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.cbm"
            path.write_bytes(base64.b64decode(payload["model_b64"]))
            model.load_model(str(path), format="cbm")
        return NativePredictor(model, "catboost", payload["seed"])
    raise ValueError("未知模型 artifact 格式")


def fit_v34_family(name, x_raw, x_scaled, unit, weights, *, seed, si_pow=0.50,
                   tree_backend="sklearn", tree_n_jobs=1):
    """研究用薄适配：复用现役六族的监督目标、正则和训练实现，不伪装成可发布工件。

    x_raw 是树族入口，允许真实 NaN；线性/核族消费组内标准化后的 x_scaled。
    此处不复用旧五适配器的全有限约束或十位舍入，以免引入 V3.4 数值漂移。
    """
    from infrastructure.contracts import FAMILIES
    from model.core.v2_engine import _fit_single_family
    from prediction.sample_recipe import v34_unit_labels

    x = np.asarray(x_raw, dtype=np.float32)
    xs = np.asarray(x_scaled, dtype=np.float32)
    u = np.asarray(unit, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float32)
    win, unb, decisive = v34_unit_labels(u)
    if (name not in FAMILIES or tree_backend not in {"sklearn", "native"}
            or x.ndim != 2 or not x.size or xs.shape != x.shape
            or len(u) != len(x) or w.shape != u.shape
            or not np.isfinite(w).all() or (w <= 0).any() or np.isinf(x).any()
            or (name in {"lin_reg", "cls_bt", "krr_nys"} and not np.isfinite(xs).all())
            or not np.isfinite(si_pow) or si_pow < 0 or tree_n_jobs != 1):
        raise ValueError("invalid V3.4 family, matrix, weights or fitting parameters")
    ratio = max(0.45, (len(x) / 2000.0) ** si_pow) if si_pow > 0 else 1.0
    return _fit_single_family(name, x, xs, u.astype(np.float32), win, unb, decisive, w,
                              ratio, seed, tree_n_jobs, tree_backend=tree_backend)
