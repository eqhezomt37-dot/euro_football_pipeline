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


def _asset_path(manifest, name):
    if not isinstance(name, str) or Path(name).is_absolute():
        raise ValueError("asset path must be relative")
    file = (manifest.parent / name).resolve()
    if not file.is_relative_to(manifest.parent.resolve()) or not file.is_file():
        raise ValueError("missing or external bundle asset")
    return file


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
    _validate_strategy(a["strategy"])
    return _verified_model_assets(path, a, code_commit, source_data_sha256, features)


def _validate_strategy(strategy):
    _keys(strategy, {"water_min", "ev_min", "q25_history_pool", "cap"})
    if (any(type(strategy[k]) not in (int, float) or not math.isfinite(strategy[k]) for k in ("water_min", "ev_min"))
            or strategy["water_min"] < 0 or not -1 <= strategy["ev_min"] <= 1
            or strategy["q25_history_pool"] not in ("prior_mature_sales_days", "disabled")
            or type(strategy["cap"]) is not int or strategy["cap"] < 1):
        raise ValueError("invalid frozen strategy")


def _verified_model_assets(path, a, code_commit, source_data_sha256, features):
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

    rules = a["missing_and_cold_start"]
    _keys(rules, {"missing", "cold_start"})
    if not all(isinstance(v, str) and v.strip() for v in rules.values()):
        raise ValueError("missing fallback rule")

    def artifact(ref, *, fitted=False):
        _keys(ref, {"path", "sha256", "fit_cutoff_utc"} if fitted else {"path", "sha256"})
        if fitted and _time(ref["fit_cutoff_utc"]) > cutoff:
            raise ValueError("asset fitted after model cutoff")
        return _verified(_asset_path(path, ref["path"]), ref["sha256"])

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


def load_strategy_recipe(path, *, strategy_recipe_id, lane, model_asset_id, selector_bytes):
    """独立验证配方。回滚重选旧 SHA；不复制模型、不改部署指针。"""
    recipe = _parse_json(_verified(Path(path), strategy_recipe_id))
    _keys(recipe, {"lane", "model_asset_id", "strategy"})
    if (lane not in ("early", "live") or recipe["lane"] != lane
            or recipe["model_asset_id"] != _hex(model_asset_id, 64)):
        raise ValueError("strategy lane/model mismatch")
    # 只认证本轮 P11/P19 候选合同，不把旧四字段或 D02 的分位阈值当作同一策略。
    s = recipe["strategy"]
    _keys(s, {"policy", "water_min", "ev_min", "ev_comparison", "q25_comparison",
              "q25_history_pool", "q25_lookback_windows", "warmup_min_windows", "warmup_action",
              "cap", "score_semantics", "budget_clock", "tie_break", "implementation_sha256"})
    if (s["policy"] not in ("P11", "P19") or type(s["cap"]) is not int
            or s["cap"] != (3 if s["policy"] == "P11" else 5)
            or type(s["water_min"]) not in (int, float) or not math.isfinite(s["water_min"]) or s["water_min"] < 0
            or s["ev_min"] != .02 or s["ev_comparison"] != ">" or s["q25_comparison"] not in (">", ">=")
            or s["q25_history_pool"] != "prior_mature_windows" or type(s["q25_lookback_windows"]) is not int
            or s["q25_lookback_windows"] != 12 or type(s["warmup_min_windows"]) is not int
            or not 1 <= s["warmup_min_windows"] <= 12 or s["warmup_action"] not in ("no_action", "ev_only")
            or s["score_semantics"] not in ("ev_unit", "equal_weight_ev_unit")
            or s["budget_clock"] != {"early":"early_1900", "live":"live_t_minus_20"}[lane]):
        raise ValueError("invalid versioned strategy")
    order = s["tie_break"]
    if (not isinstance(order, list) or not order
            or any(not isinstance(t, list) or len(t) != 2 or not isinstance(t[0], str)
                   or not t[0].strip() or t[1] not in ("asc", "desc") for t in order)
            or len({t[0] for t in order}) != len(order)):
        raise ValueError("invalid strategy tie-break")
    # 消费者所持选择器与配方必须是同一字节版本；这里不执行策略代码。
    if not isinstance(selector_bytes, bytes) or not selector_bytes or sha256(selector_bytes).hexdigest() != _hex(s["implementation_sha256"], 64):
        raise ValueError("strategy implementation mismatch")
    return _freeze(s)


def load_candidate_lane(release_path, *, release_id, lane, expected_members, selector_bytes, code_commit,
                        source_data_sha256, features, decision_at_utc, dynamic_causal_state,
                        realtime_decision_input):
    """隔离消费入口：Early、Live 各传自己的可信 release SHA 与独立批准的有序 (成员名, 权重 SHA) 清单。

    release 的 model/recipe 引用均为 {path, sha256}。model 包含 lane 及去掉
    strategy 的 frozen_learned_assets；recipe 只含 lane、model_asset_id、strategy。
    上游按“头/先验/种子”分配唯一成员名，另行冻结成员、权重字节和顺序；此处不解释不可信模型字节。
    两个运行态快照由上游验原字节。这里既不读写 active.json，也不推进任何产品线。
    """
    path = Path(release_path)
    release = _parse_json(_verified(path, release_id))
    _keys(release, {"lane", "model", "recipe"})
    if lane not in ("early", "live") or release["lane"] != lane:
        raise ValueError("release lane mismatch")
    for ref in (release["model"], release["recipe"]):
        _keys(ref, {"path", "sha256"})
    model_id, recipe_id = release["model"]["sha256"], release["recipe"]["sha256"]
    model_path = _asset_path(path, release["model"]["path"])
    model = _parse_json(_verified(model_path, model_id))
    _keys(model, {"lane", "frozen_learned_assets"})
    if model["lane"] != lane:
        raise ValueError("model lane mismatch")
    a = model["frozen_learned_assets"]
    _keys(a, _ASSETS - {"strategy"})
    weights = a["model_weights"]
    if (not isinstance(weights, dict) or not weights
            or not isinstance(expected_members, (list, tuple))
            or any(not isinstance(k, str) or not k.strip() or not isinstance(v, dict)
                   for k, v in weights.items())
            or list(expected_members) != [(k, v.get("sha256")) for k, v in weights.items()]):
        raise ValueError("unexpected model member roster/order")
    strategy = load_strategy_recipe(_asset_path(path, release["recipe"]["path"]),
                                    strategy_recipe_id=recipe_id, lane=lane, model_asset_id=model_id,
                                    selector_bytes=selector_bytes)
    spec, blobs = _verified_model_assets(model_path, a, code_commit, source_data_sha256, features)
    # 新入口校验两条快照的消费轨，再复用旧入口的截止与可用时点合约。
    snapshots = []
    for snapshot in (dynamic_causal_state, realtime_decision_input):
        if not isinstance(snapshot, dict) or snapshot.get("lane") != lane:
            raise ValueError("snapshot lane mismatch")
        snapshots.append({k: v for k, v in snapshot.items() if k != "lane"})
    validate_decision_snapshots(spec, decision_at_utc=decision_at_utc,
                                dynamic_causal_state=snapshots[0], realtime_decision_input=snapshots[1])
    return _freeze(dict(lane=lane, model_asset_id=model_id, strategy_recipe_id=recipe_id,
                        release_id=release_id, dynamic_state_id=dynamic_causal_state["snapshot_sha256"],
                        data_snapshot_id=realtime_decision_input["snapshot_sha256"],
                        model=spec, verified_bytes=blobs, strategy=strategy))
