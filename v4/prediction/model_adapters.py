"""V4 原生模型族适配器及可校验的确定性模型文件。"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

from v4.infrastructure.contracts import Family


class NativePredictor:
    """把库模型统一成 Engine 需要的二维 raw-score callable。"""

    def __init__(self, estimator, family: str, seed: int):
        self.estimator, self._v4_family, self._v4_seed = estimator, family, int(seed)

    def __call__(self, features):
        x = np.asarray(features, dtype=np.float64)
        if self._v4_family == "logistic":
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
        elif self._v4_family == "ridge":
            values = x @ np.asarray(self.estimator.coef_, dtype=np.float64).T
            values = values + np.asarray(self.estimator.intercept_, dtype=np.float64)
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


class LogisticAdapter:
    """二分类逻辑回归，返回正类 decision_function 原始分数。"""

    name = "logistic"
    version = "sklearn-logistic-v1"

    def fit(self, features, labels, weights, *, seed: int):
        x, y, w = _arrays(features, labels, weights)
        model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500,
                                   random_state=seed, n_jobs=1)
        model.fit(x, y, sample_weight=w)
        return NativePredictor(model, self.name, seed)

    def family(self, name: str = "logistic") -> Family:
        return Family(name, self.version, self.fit)


class RidgeAdapter:
    """加权 Ridge 回归，输出连续原始分数。"""

    name = "ridge"
    version = "sklearn-ridge-v1"

    def fit(self, features, labels, weights, *, seed: int):
        x, y, w = _arrays(features, labels, weights)
        model = Ridge(alpha=1.0, solver="svd")
        model.fit(x, np.asarray(y, dtype=np.float64), sample_weight=w)
        return NativePredictor(model, self.name, seed)

    def family(self, name: str = "ridge") -> Family:
        return Family(name, self.version, self.fit)


class LightGBMAdapter:
    """单线程确定性 LightGBM 回归族。"""

    name = "lightgbm"
    version = "lightgbm-regressor-v1"

    def fit(self, features, labels, weights, *, seed: int):
        import lightgbm as lgb

        x, y, w = _arrays(features, labels, weights)
        model = lgb.LGBMRegressor(
            objective="regression", n_estimators=100, learning_rate=0.04,
            num_leaves=7, max_depth=3, min_child_samples=20,
            subsample=0.75, subsample_freq=1, colsample_bytree=0.65,
            reg_alpha=4.0, reg_lambda=25.0, random_state=seed,
            n_jobs=1, verbosity=-1, deterministic=True, force_col_wise=True,
            data_random_seed=seed, feature_fraction_seed=seed, bagging_seed=seed,
        )
        model.fit(x, np.asarray(y, dtype=np.float64), sample_weight=w)
        return NativePredictor(model, self.name, seed)

    def family(self, name: str = "lightgbm") -> Family:
        return Family(name, self.version, self.fit)


class XGBoostAdapter:
    """单线程 XGBoost 回归族。"""

    name = "xgboost"
    version = "xgboost-regressor-v1"

    def fit(self, features, labels, weights, *, seed: int):
        from xgboost import XGBRegressor

        x, y, w = _arrays(features, labels, weights)
        model = XGBRegressor(objective="reg:squarederror", tree_method="hist",
                             n_estimators=90, learning_rate=0.04, max_depth=3,
                             min_child_weight=20, subsample=0.75, colsample_bytree=0.65,
                             reg_alpha=4.0, reg_lambda=25.0, random_state=seed,
                             n_jobs=1, nthread=1, verbosity=0)
        model.fit(x, np.asarray(y, dtype=np.float64), sample_weight=w)
        return NativePredictor(model, self.name, seed)

    def family(self, name: str = "xgboost") -> Family:
        return Family(name, self.version, self.fit)


class CatBoostAdapter:
    """单线程 CatBoost 回归族。"""

    name = "catboost"
    version = "catboost-regressor-v1"

    def fit(self, features, labels, weights, *, seed: int):
        from catboost import CatBoostRegressor

        x, y, w = _arrays(features, labels, weights)
        model = CatBoostRegressor(loss_function="RMSE", iterations=100, depth=3,
                                  learning_rate=0.04, l2_leaf_reg=25.0,
                                  random_seed=seed, thread_count=1,
                                  verbose=False, allow_writing_files=False)
        model.fit(x, np.asarray(y, dtype=np.float64), sample_weight=w)
        return NativePredictor(model, self.name, seed)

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


def save_deterministic_artifact(model, path: str | Path) -> dict[str, str]:
    """写规范 JSON artifact，返回字节 SHA 和规范参数摘要。"""
    kind, payload = _canonical_model(model)
    family, seed = payload["family"], payload["seed"]
    params = {"kind": kind, "family": family, "seed": seed,
              "raw_score_round_digits": 10}
    if family == "logistic":
        params.update({"C": 1.0, "solver": "lbfgs", "max_iter": 500, "n_jobs": 1})
    elif family == "ridge":
        params.update({"alpha": 1.0, "solver": "svd"})
    elif family == "lightgbm":
        params.update({"n_estimators": 100, "learning_rate": 0.04, "num_leaves": 7,
                       "max_depth": 3, "n_jobs": 1, "deterministic": True})
    elif family == "xgboost":
        params.update({"n_estimators": 90, "learning_rate": 0.04, "max_depth": 3,
                       "tree_method": "hist", "n_jobs": 1})
    elif family == "catboost":
        params.update({"iterations": 100, "learning_rate": 0.04, "depth": 3,
                       "thread_count": 1, "allow_writing_files": False})
    envelope = {"schema": 1, "kind": kind, "params": params, "payload": payload}
    payload_bytes = json.dumps(envelope, ensure_ascii=False, sort_keys=True,
                               separators=(",", ":"), allow_nan=False).encode("utf-8")
    envelope["payload_sha256"] = hashlib.sha256(payload_bytes).hexdigest()
    content = json.dumps(envelope, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"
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
    raw = json.dumps(envelope, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode("utf-8")
    if not isinstance(expected, str) or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("模型 artifact 内容摘要不匹配")
    payload, kind = envelope["payload"], envelope["kind"]
    if kind == "linear-json-v1":
        from sklearn.linear_model import LogisticRegression, Ridge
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

