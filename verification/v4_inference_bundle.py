"""V4 推理前的只读资产合同。可信清单 SHA 由发布指针提供，不从待验包自取。"""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import math
from pathlib import Path
import re
from types import MappingProxyType

from infrastructure.contracts import STRESS_SEASON, _parse_json, season_is_exposed


_ASSETS = {"model_weights", "feature_schema", "feature_generators", "learned_prior",
           "calibrator", "strategy", "missing_and_cold_start", "provenance", "training"}
_EXPOSURE = datetime(int(STRESS_SEASON[:4]), 7, 1, tzinfo=timezone.utc)


def _keys(obj, keys):
    if not isinstance(obj, dict) or set(obj) != set(keys):
        raise ValueError(f"expected fields: {sorted(keys)}")


def _time(value):
    if not isinstance(value, str):
        raise ValueError("explicit UTC timestamp required")
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.utcoffset() != timezone.utc.utcoffset(dt):
        raise ValueError("explicit UTC timestamp required")
    return dt


def _hex(value, n):
    if not isinstance(value, str) or not re.fullmatch(f"[0-9a-f]{{{n}}}", value):
        raise ValueError(f"expected {n}-digit hex identity")
    return value


def _verified(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != _hex(expected, 64) or not data:
        raise ValueError(f"empty or mismatched bytes: {path.name}")
    return data


def _freeze(obj):
    if isinstance(obj, dict):
        return MappingProxyType({k: _freeze(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return tuple(map(_freeze, obj))
    return obj


def validate_feature_schema(schema, features):
    """按实际输入表核对，既不隐式选列/重排，也不转换 dtype。"""
    actual = [(name, str(dtype)) for name, dtype in features.dtypes.items()]
    if (not actual or not features.columns.is_unique
            or not isinstance(schema, (list, tuple))
            or any(not isinstance(x, (list, tuple)) or len(x) != 2 for x in schema)
            or actual != list(map(tuple, schema))
            or any(not isinstance(name, str) or not name.strip() for name, _ in actual)):
        raise ValueError("feature schema/order mismatch")


def load_frozen_assets(manifest_path, *, expected_sha256, code_commit, source_data_sha256, features):
    """核验九项及精确输入表；返回只读参数及已验原字节，调用方不得重新打开路径。

    code_commit/source_data_sha256 是调用方期望的身份，而非现场重算整个训练底表。
    可选先验/校准器须显式 enabled；多模型/多种子逐份验签，不反序列化可执行对象。
    """
    path = Path(manifest_path)
    manifest = _parse_json(_verified(path, expected_sha256))
    _keys(manifest, {"frozen_learned_assets"})
    a = manifest["frozen_learned_assets"]
    _keys(a, _ASSETS)
    origin = a["provenance"]
    _keys(origin, {"code_commit", "source_data_sha256"})
    if (origin["code_commit"], origin["source_data_sha256"]) != (_hex(code_commit, 40), _hex(source_data_sha256, 64)):
        raise ValueError("unexpected code or source data")

    train = a["training"]
    _keys(train, {"fit_cutoff_utc", "fit_seasons", "used_exposure_for_fit"})
    cutoff = _time(train["fit_cutoff_utc"])
    seasons = train["fit_seasons"]
    if (cutoff >= _EXPOSURE or train["used_exposure_for_fit"] is not False
            or not isinstance(seasons, list) or not seasons or any(map(season_is_exposed, seasons))):
        raise ValueError("exposed-season fitting forbidden")
    validate_feature_schema(a["feature_schema"], features)

    strategy = a["strategy"]
    _keys(strategy, {"water_min", "ev_min", "q25_history_pool", "cap"})
    if (any(type(strategy[k]) not in (int, float) or not math.isfinite(strategy[k]) for k in ("water_min", "ev_min"))
            or strategy["water_min"] < 0 or not -1 <= strategy["ev_min"] <= 1
            or strategy["q25_history_pool"] not in ("prior_mature_sales_days", "disabled")
            or type(strategy["cap"]) is not int or strategy["cap"] < 1):
        raise ValueError("invalid frozen strategy")
    rules = a["missing_and_cold_start"]
    _keys(rules, {"missing", "cold_start"})
    if not all(isinstance(v, str) and v.strip() for v in rules.values()):
        raise ValueError("missing fallback rule")

    def artifact(ref, *, fitted=False):
        _keys(ref, {"path", "sha256", "fit_cutoff_utc"} if fitted else {"path", "sha256"})
        if fitted and _time(ref["fit_cutoff_utc"]) > cutoff:
            raise ValueError("asset fitted after model cutoff")
        if not isinstance(ref["path"], str) or Path(ref["path"]).is_absolute():
            raise ValueError("asset path must be relative")
        file = (path.parent / ref["path"]).resolve()
        if not file.is_relative_to(path.parent.resolve()) or not file.is_file():
            raise ValueError("missing or external bundle asset")
        return _verified(file, ref["sha256"])

    weights, generators = a["model_weights"], a["feature_generators"]
    if not isinstance(weights, dict) or not weights or not isinstance(generators, dict) or "F14" not in generators:
        raise ValueError("model weights and fitted F14 are mandatory")
    if {"dynamic_causal_state", "realtime_decision_input", "team_t", "team_ev"} & generators.keys():
        raise ValueError("runtime state cannot be a fitted feature generator")
    blobs = {"model_weights": {k: artifact(v) for k, v in weights.items()},
             "feature_generators": {k: artifact(v, fitted=True) for k, v in generators.items()}}
    # F14 是有截止的拟合参数块，不把当前队伍状态打入模型包。
    f14 = _parse_json(blobs["feature_generators"]["F14"])
    _keys(f14, {"fit_cutoff_utc", "parameters"})
    if (_time(f14["fit_cutoff_utc"]) != _time(generators["F14"]["fit_cutoff_utc"])
            or not isinstance(f14["parameters"], dict) or not f14["parameters"]):
        raise ValueError("F14 parameters or fit cutoff disagree with manifest")
    for name in ("learned_prior", "calibrator"):
        spec = a[name]
        if not isinstance(spec, dict) or type(spec.get("enabled")) is not bool:
            raise ValueError(f"explicit {name} applicability required")
        _keys(spec, {"enabled", "asset"} if spec["enabled"] else {"enabled"})
        if spec["enabled"]:
            blobs[name] = artifact(spec["asset"], fitted=True)
    return _freeze(a), _freeze(blobs)


def validate_decision_snapshots(frozen_learned_assets, *, decision_at_utc, dynamic_causal_state, realtime_decision_input):
    """两个运行态身份与学习资产分开，按本次决策验时（不按历史训练截止验时）。

    snapshot_sha256 由上游分别核验；此处仅验证身份与时点声明，不替代原始数据的审计。
    """
    at = _time(decision_at_utc)
    if not _time(frozen_learned_assets["training"]["fit_cutoff_utc"]) < at:
        raise ValueError("model fit cutoff must precede decision")
    for snapshot in (dynamic_causal_state, realtime_decision_input):
        _keys(snapshot, {"snapshot_sha256", "asof_utc", "available_at_utc"})
        _hex(snapshot["snapshot_sha256"], 64)
        if not _time(snapshot["asof_utc"]) <= _time(snapshot["available_at_utc"]) <= at:
            raise ValueError("snapshot unavailable at decision")
