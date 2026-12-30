"""V4 推理前的只读资产合同。可信清单 SHA 由发布指针提供，不从待验包自取。"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path
import re
from types import MappingProxyType

import numpy as np
import pandas as pd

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
    return pd.Timestamp(value)  # 保留纳秒边界，不将晚 1 ns 的观测截断成相等。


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


@dataclass(frozen=True, slots=True)
class _Stage1(Mapping):
    """不可变的验签结果类型；普通字典/只读视图不是 Stage-1 收据。"""
    fields: MappingProxyType

    def __getitem__(self, key):
        return self.fields[key]

    def __len__(self):
        return len(self.fields)

    def __iter__(self):
        return iter(self.fields)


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
    """旧入口仍返回 (spec, blobs)；不为没有独立证据的矩阵签发 Stage-2 回执。"""
    stage1 = verify_bundle_assets_stage1(manifest_path, expected_sha256=expected_sha256,
                                          code_commit=code_commit, source_data_sha256=source_data_sha256)
    _validate_built_frame(stage1["model"], features)
    return stage1["model"], stage1["verified_bytes"]


def verify_bundle_assets_stage1(manifest_path, *, expected_sha256, code_commit, source_data_sha256):
    """仅核验九项静态资产；在构建特征之前返回只读参数及已验原字节，调用方不得重新打开路径。

    code_commit/source_data_sha256 是调用方期望的身份，而非现场重算整个训练底表。
    可选先验/校准器须显式 enabled；多模型/多种子逐份验签，不反序列化可执行对象。
    """
    path = Path(manifest_path)
    manifest = _parse_json(_verified(path, expected_sha256))
    _keys(manifest, {"frozen_learned_assets"})
    a = manifest["frozen_learned_assets"]
    _keys(a, _ASSETS)
    _validate_strategy(a["strategy"])
    spec, blobs = _verified_model_assets(path, a, code_commit, source_data_sha256)
    return _Stage1(_freeze(dict(model=spec, verified_bytes=blobs, model_asset_id=expected_sha256)))


def _validate_strategy(strategy):
    _keys(strategy, {"water_min", "ev_min", "q25_history_pool", "cap"})
    if (any(type(strategy[k]) not in (int, float) or not math.isfinite(strategy[k]) for k in ("water_min", "ev_min"))
            or strategy["water_min"] < 0 or not -1 <= strategy["ev_min"] <= 1
            or strategy["q25_history_pool"] not in ("prior_mature_sales_days", "disabled")
            or type(strategy["cap"]) is not int or strategy["cap"] < 1):
        raise ValueError("invalid frozen strategy")


def _valid_f14(raw, expected_cutoff):
    """只接受冻结权重的真实结构；索引空间、向量维数和成熟上界须同时成立。"""
    doc = _parse_json(raw)
    _keys(doc, {"fit_cutoff_utc", "parameters"})
    if _time(doc["fit_cutoff_utc"]) != _time(expected_cutoff):
        raise ValueError("F14 cutoff disagrees with manifest")
    p = doc["parameters"]
    required_f14 = {"schema_ver", "cutoff_utc", "cutoff_ns", "max_ready_ns", "l2", "half_life_days",
                    "buffer_sec", "lg_to_i", "tm_to_i", "params_by_cat", "team_name_to_id"}
    optional_f14 = {"max_ready_utc", "sample_counts", "fit_fixture_count",
                    "source_code_commit", "v32_new_features_sha256"}
    if not isinstance(p, dict) or not (required_f14 <= set(p) <= required_f14 | optional_f14):
        raise ValueError("unexpected or missing F14 parameter keys")
    fit_ns = _time(expected_cutoff).value
    cutoff_ns = _time(p["cutoff_utc"]).value
    cutoff_aligned = cutoff_ns == fit_ns or (cutoff_ns - fit_ns == 1_000_000_000 and cutoff_ns % 86_400_000_000_000 == 0)
    if (p["schema_ver"] != "f14_dev_frozen_v1" or type(p["cutoff_ns"]) is not int
            or p["cutoff_ns"] != cutoff_ns or type(p["max_ready_ns"]) is not int
            or not cutoff_aligned or not 0 < p["max_ready_ns"] <= fit_ns
            or any(type(p[k]) not in (int, float) or not math.isfinite(p[k]) or p[k] < 0
                   for k in ("l2", "half_life_days", "buffer_sec"))
            or p["half_life_days"] == 0 or not isinstance(p["team_name_to_id"], dict)):
        raise ValueError("invalid frozen F14 version, clock or fit settings")
    if any(not alias.strip() or not ((type(tid) is int and tid >= 0)
           or (isinstance(tid, str) and tid.strip())) for alias, tid in p["team_name_to_id"].items()):
        raise ValueError("invalid frozen F14 team identity map")
    for index in (p["lg_to_i"], p["tm_to_i"]):
        if (not isinstance(index, dict) or not index or any(not k.strip() for k in index)
                or any(type(v) is not int for v in index.values())
                or set(index.values()) != set(range(len(index)))):
            raise ValueError("invalid frozen F14 index")
    _keys(p["params_by_cat"], ("goal", "corner", "card"))
    sizes = (len(p["lg_to_i"]),) * 2 + (len(p["tm_to_i"]),) * 2
    for vectors in p["params_by_cat"].values():
        if (not isinstance(vectors, list) or len(vectors) != 4
                or any(not isinstance(v, list) or len(v) != n
                       or any(type(x) not in (int, float) or not math.isfinite(x) for x in v)
                       for v, n in zip(vectors, sizes))):
            raise ValueError("invalid frozen F14 parameter dimensions/values")


def _validate_built_frame(model, features):
    if not isinstance(features, pd.DataFrame) or features.empty:
        raise ValueError("nonempty built feature frame required (not a schema template)")
    validate_feature_schema(model["feature_schema"], features)
    for name, col in features.items():
        if not pd.api.types.is_numeric_dtype(col.dtype) or not np.isfinite(col.dropna()).all():
            raise ValueError(f"non-numeric or infinite feature: {name}")
        # 同一冻结合同两种既有名字均只许可模型特征原生 NaN，绝不放宽其它数值或身份列。
        if col.isna().any() and model["missing_and_cold_start"]["missing"] not in (
                "native_nan", "native_tree_nan_and_uniform_legal_prior_fallback"):
            raise ValueError(f"missing feature not allowed by signed rule: {name}")


def verify_feature_frame_stage2(stage1, features, *, evidence, decision_at_utc):
    """evidence 流式提供 (原表行索引, {列名: {source_id, available_at, value}})。

    上游从独立观测提供证据，不能从特征表回填。单次仅持一行证据，适用于 2C2G。
    不声称已向远端复核来源；成功回执仅对应当次输入。
    """
    if not isinstance(stage1, _Stage1):
        raise ValueError("verified stage1 assets required")
    _validate_built_frame(stage1["model"], features)
    at = _time(decision_at_utc)
    if (at <= _time(stage1["model"]["training"]["fit_cutoff_utc"])
            or ("decision_at_utc" in stage1 and at != _time(stage1["decision_at_utc"]))):
        raise ValueError("feature evidence decision cutoff mismatch")
    if evidence is None:
        raise ValueError("independent feature evidence required")
    columns = features.columns.tolist()
    for row, (index, observations) in zip(features.itertuples(name=None), evidence, strict=True):
        if row[0] != index:
            raise ValueError("feature evidence row alignment mismatch")
        _keys(observations, columns)
        for name, value in zip(columns, row[1:]):
            obs = observations[name]
            _keys(obs, {"source_id", "available_at", "value"})
            if not isinstance(obs["source_id"], str) or not obs["source_id"].strip() or _time(obs["available_at"]) > at:
                raise ValueError(f"missing or late source evidence: {name}")
            expected = obs["value"]
            if (expected is None and not pd.isna(value)) or (expected is not None and (
                    type(expected) not in (int, float) or not math.isfinite(expected)
                    or pd.isna(value) or value != expected)):
                raise ValueError(f"feature evidence value/NaN mismatch: {name}")
    return _freeze(dict(model_asset_id=stage1["model_asset_id"], rows=len(features),
                        decision_at_utc=decision_at_utc, missing_by_feature=features.isna().sum().to_dict()))


def _verified_model_assets(path, a, code_commit, source_data_sha256):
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

    # Stage-1 可检查声明本身，但不拿声明拼空模板冒充已构建的特征表。
    schema = a["feature_schema"]
    if (not isinstance(schema, list) or not schema or any(not isinstance(pair, list) or len(pair) != 2
            or any(not isinstance(x, str) or not x.strip() for x in pair) for pair in schema)
            or len({col for col, _ in schema}) != len(schema)):
        raise ValueError("invalid signed feature schema/order")
    try:
        numeric = all(pd.api.types.is_numeric_dtype(pd.api.types.pandas_dtype(dtype)) for _, dtype in schema)
    except (TypeError, ValueError) as e:
        raise ValueError("invalid signed feature dtype") from e
    if not numeric:
        raise ValueError("non-numeric signed feature dtype")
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
    _valid_f14(blobs["feature_generators"]["F14"], generators["F14"]["fit_cutoff_utc"])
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
    s = recipe["strategy"]
    if isinstance(s, dict) and "schema_version" in s:
        _validate_v2_strategy(s, lane, selector_bytes)
        return _freeze(s)
    # v1 P11/P19 配方保持原样验签，不向 v2 静默升级。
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


_V2_STRATEGY_KEYS = {
    "schema_version", "policy_id", "pool_rule_id", "history_scope", "history_lookback_windows",
    "history_unit", "history_ev_floor", "history_maturity", "history_water_min", "exec_water_min",
    "ev_min", "ev_comparison", "q_quantile", "q_comparison", "cap", "hard_cap", "warmup_action",
    "score_semantics", "budget_clock", "tie_break", "history_binding", "implementation_sha256",
}
_HISTORY_BINDING_KEYS = {"model_recipe_id", "feature_contract_id", "prior_contract_id",
                         "score_semantics", "oof_source_id", "clock_and_pool_id"}


def _validate_v2_strategy(s, lane, selector_bytes):
    """只验证 v2 决策合同；键集合精确，水门必须由配方分别声明。"""
    _keys(s, _V2_STRATEGY_KEYS)
    if s["schema_version"] != "v2_decision_contract":
        raise ValueError("unknown strategy schema_version")
    if (s["history_scope"] not in ("expanding", "prior_mature_windows")
            or (s["history_scope"] == "expanding" and s["history_lookback_windows"] is not None)
            or (s["history_scope"] == "prior_mature_windows"
                and (type(s["history_lookback_windows"]) is not int or s["history_lookback_windows"] < 1))
            or s["history_unit"] not in ("wave_fixture_best", "opportunity_row")
            or s["history_maturity"] != "mature_only"
            or s["pool_rule_id"] != "ALL20_LEGAL"
            or s["ev_comparison"] != ">" or s["q_comparison"] not in (">", ">=")
            or s["warmup_action"] not in ("ev_only", "no_action")):
        raise ValueError("invalid v2 decision contract")
    for key in ("history_water_min", "exec_water_min"):
        value = s[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid explicit {key}")
    for key in ("history_ev_floor", "ev_min", "q_quantile"):
        value = s[key]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"invalid {key}")
    if not 0 < s["q_quantile"] < 1 or type(s["cap"]) is not int or type(s["hard_cap"]) is not int:
        raise ValueError("invalid v2 quantile or capacity")
    if s["cap"] < 1 or s["hard_cap"] < 1 or s["cap"] > s["hard_cap"]:
        raise ValueError("invalid v2 capacity")
    expected_clock = {"early": "early_1900", "live": "live_t_minus_20"}
    if lane not in expected_clock or s["budget_clock"] != expected_clock[lane]:
        raise ValueError("v2 budget clock mismatch")
    for key in ("policy_id", "score_semantics"):
        if not isinstance(s[key], str) or not s[key].strip():
            raise ValueError(f"invalid {key}")
    binding = s["history_binding"]
    _keys(binding, _HISTORY_BINDING_KEYS)
    if (any(not isinstance(v, str) or not v.strip() for v in binding.values())
            or binding["score_semantics"] != s["score_semantics"]):
        raise ValueError("invalid history_binding")
    if s["tie_break"] != [["ev_unit", "desc"], ["match_id", "asc"], ["opportunity_key", "asc"]]:
        raise ValueError("v2 tie-break disagrees with executed selector")
    if not isinstance(selector_bytes, bytes) or not selector_bytes or sha256(selector_bytes).hexdigest() != _hex(s["implementation_sha256"], 64):
        raise ValueError("strategy implementation mismatch")


def strategy_recipe_to_online_kwargs(strategy, *, history_receipt_path=None,
                                     expected_history_receipt_sha256=None, history_source_path=None):
    """将已验签的 v2 配方映射为唯一在线算子的显式参数。"""
    if not isinstance(strategy, MappingProxyType) or strategy.get("schema_version") != "v2_decision_contract":
        raise ValueError("only verified v2_decision_contract strategies are accepted")
    _keys(dict(strategy), _V2_STRATEGY_KEYS)
    lane = "early" if strategy["budget_clock"] == "early_1900" else "live" if strategy["budget_clock"] == "live_t_minus_20" else None
    if lane is None:
        raise ValueError("invalid verified strategy budget_clock")
    # 信任锚来自另行冻结的历史回执；绝不从策略复制 observed，更不能验 A 的字节却消费 B 的表。
    history = None
    source = (history_receipt_path, expected_history_receipt_sha256, history_source_path)
    if any(x is not None for x in source):
        if any(x is None for x in source):
            raise ValueError("independent history receipt, trusted SHA and OOF source required")
        receipt = _parse_json(_verified(Path(history_receipt_path), expected_history_receipt_sha256))
        _keys(receipt, {"history_binding", "oof_sha256"})
        _keys(receipt["history_binding"], _HISTORY_BINDING_KEYS)
        if receipt["history_binding"] != strategy["history_binding"]:
            raise ValueError("observed OOF history_binding differs from strategy")
        history = pd.read_parquet(BytesIO(_verified(Path(history_source_path), receipt["oof_sha256"])))
    return {
        **({"history": history} if history is not None else {}),
        "mode": "early_batch" if lane == "early" else "live_wave",
        "cap": strategy["cap"], "hard_cap": strategy["hard_cap"], "ev_min": strategy["ev_min"],
        "q25_mode": "prior_positive_ev_q25", "history_scope": strategy["history_scope"],
        "history_lookback_windows": strategy["history_lookback_windows"],
        "history_unit": strategy["history_unit"], "history_ev_floor": strategy["history_ev_floor"],
        "history_maturity": strategy["history_maturity"], "history_water_min": strategy["history_water_min"],
        "exec_water_min": strategy["exec_water_min"], "q_quantile": strategy["q_quantile"],
        "q_comparison": strategy["q_comparison"], "pool_rule_id": strategy["pool_rule_id"],
        "warmup_action": strategy["warmup_action"], "model_id": strategy["history_binding"]["model_recipe_id"],
    }


def load_candidate_lane(release_path, *, release_id, lane, expected_members, selector_bytes, code_commit,
                        source_data_sha256, features, decision_at_utc, dynamic_causal_state,
                        realtime_decision_input):
    """兼容入口：保留原有返回结构；新消费者分两阶段验签、验真实特征与来源。"""
    stage1 = verify_candidate_lane_stage1(
        release_path, release_id=release_id, lane=lane, expected_members=expected_members, selector_bytes=selector_bytes,
        code_commit=code_commit, source_data_sha256=source_data_sha256, decision_at_utc=decision_at_utc,
        dynamic_causal_state=dynamic_causal_state, realtime_decision_input=realtime_decision_input,
    )
    _validate_built_frame(stage1["model"], features)
    return _freeze({k: v for k, v in stage1.items() if k != "decision_at_utc"})


def verify_candidate_lane_stage1(release_path, *, release_id, lane, expected_members, selector_bytes,
                                 code_commit, source_data_sha256, decision_at_utc, dynamic_causal_state,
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
    spec, blobs = _verified_model_assets(model_path, a, code_commit, source_data_sha256)
    # 新入口校验两条快照的消费轨，再复用旧入口的截止与可用时点合约。
    snapshots = []
    for snapshot in (dynamic_causal_state, realtime_decision_input):
        if not isinstance(snapshot, dict) or snapshot.get("lane") != lane:
            raise ValueError("snapshot lane mismatch")
        snapshots.append({k: v for k, v in snapshot.items() if k != "lane"})
    validate_decision_snapshots(spec, decision_at_utc=decision_at_utc,
                                dynamic_causal_state=snapshots[0], realtime_decision_input=snapshots[1])
    return _Stage1(_freeze(dict(lane=lane, model_asset_id=model_id, strategy_recipe_id=recipe_id,
                        release_id=release_id, decision_at_utc=decision_at_utc,
                        dynamic_state_id=dynamic_causal_state["snapshot_sha256"],
                        data_snapshot_id=realtime_decision_input["snapshot_sha256"],
                        model=spec, verified_bytes=blobs, strategy=strategy)))
