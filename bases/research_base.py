"""冻结的 Research Base v1：只编排、归档，不训练、不签准基座或更改生产。"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from math import isfinite
from numbers import Real
from pathlib import Path
import re

from dataprep.clock import guard_research_season
from infrastructure.contracts import STRESS_SEASON, digest_json
from infrastructure.eval_protocol import probability_diagnostics
from infrastructure.executor import FixtureScope
from infrastructure.manifest import load_strict_yaml
from prediction.model_adapters import LightGBMAdapter, LogisticAdapter, XGBoostAdapter

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "research_base_v1.yaml"
_FROZEN_V1 = "73122db62d5eb1f3ed7d2f2bd3531a3722a74ca45e4fed34f3cba3e7b96d3e69"
_ADAPTERS = {a.name: a for a in (LightGBMAdapter, LogisticAdapter, XGBoostAdapter)}
_CLOCKS = {"big5_early": "early_1900", "big5_live": "live_t20"}
_SIDE = {"ww_win_dd", "jc_big5_2x1", "zc_leadgen"}
_REFERENCE = dict(domain="big5", market_pool="ALL_20", target="TGT_UNB", feature_set="Full",
                  legal_features_only=True, history_months=36, retrain_months=1,
                  time_decay="none", sample_weight="equal")


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name}: nonempty text required")
    return value.strip()


def _keys(value, keys, name):
    if not isinstance(value, Mapping) or set(value) != set(keys):
        raise ValueError(f"{name}: unexpected or missing keys")
    return value


def load_research_base(path: str | Path = CONFIG_PATH) -> tuple[dict, str]:
    """严格 YAML 与指纹走公共收据协议；冻结身份包含有序列、超参、数据、时钟和样本成熟协议；更改要升版。"""
    cfg, sha = load_strict_yaml(path)
    _keys(cfg, {"status", "version", "reference", "matrix", "independent_bases", "stress",
                "windowing", "tracks", "models", "seeds"}, "root")
    if cfg["status"] != "frozen_v1" or cfg["version"] != "research_base_v1":
        raise ValueError("not frozen research_base_v1")
    if digest_json(cfg["reference"]) != digest_json(_REFERENCE):
        raise ValueError("reference recipe differs from frozen v1")
    matrix = _keys(cfg["matrix"], {"models", "feature_sets"}, "matrix")
    for field, expected in (("models", _ADAPTERS), ("feature_sets", ("Full", "Slim"))):
        vals = matrix[field]
        if (not isinstance(vals, list) or not all(isinstance(v, str) for v in vals)
                or len(vals) != len(expected) or set(vals) != set(expected)):
            raise ValueError(f"incomplete or duplicate {field}")
    if cfg["independent_bases"] != dict.fromkeys(_SIDE, "independent_pending"):
        raise ValueError("WW/JC/ZC must keep independent placeholders")
    stress = _keys(cfg["stress"], {"season", "read_only_stress_only"}, "stress")
    if stress["season"] != STRESS_SEASON or stress["read_only_stress_only"] is not True:
        raise ValueError("2026-27 must remain read_only_stress_only")
    # 先给列数/禁列的可读错误，再按语义 SHA 锁死顺序、模型参数及其他所有字段。
    tracks = _keys(cfg["tracks"], _CLOCKS, "tracks")
    banned = {"tm_injury_loss_dir", "tm_fresh_injury_dir", "tm_susp_loss_dir",
              "open_bm_spread", "open_line_shift_abs", "has_ev11_mask",
              "is_bookmaker_crown", "has_live_xi_mask"}
    for lane, widths in (("big5_early", (43, 17)), ("big5_live", (54, 30))):
        track = tracks[lane]
        if not isinstance(track, dict) or not re.fullmatch(r"[0-9a-f]{64}", str(track.get("data_sha256", ""))):
            raise ValueError(f"{lane}: invalid data SHA-256")
        for field, width in zip(("full_features", "slim_features"), widths):
            cols = track.get(field)
            if (not isinstance(cols, list) or len(cols) != width or not all(isinstance(k, str) for k in cols)
                    or len(set(cols)) != width or banned.intersection(cols)
                    or (lane == "big5_early" and any(k.startswith("live_") for k in cols))):
                raise ValueError(f"{lane}/{field}: invalid frozen features")
    if sha != _FROZEN_V1:
        raise ValueError("frozen v1 semantic identity mismatch")
    return cfg, sha


@dataclass(frozen=True)
class MapCell:
    model: str
    feature_set: str
    adapter_version: str
    product_id: str
    clock: str
    role: str
    accounting_mode: str
    config_sha256: str
    scope_sha256: str
    cell_sha256: str


def expand_map(*, product_id: str, role: str, fixtures: Sequence[FixtureScope],
               path: str | Path = CONFIG_PATH) -> tuple[MapCell, ...]:
    """每产品/职责一张六格图。角色与实际场次同时进身份，不共用压测缓存。"""
    cfg, sha = load_research_base(path)
    if product_id not in _CLOCKS:
        raise ValueError("Big5 only: side products need their independent base")
    # 研究合同不授权晋级；只读暴露任务只产生压测声明，不生成拟合任务。
    if role not in {"train", "fit", "calibrate", "tune", "evaluate", "select_params", "read_only_stress"}:
        raise ValueError("invalid research role")
    scope = {}
    for row in fixtures:
        if not isinstance(row, FixtureScope) or row.fixture_id in scope:
            raise ValueError("expected unique executor FixtureScope records")
        guard_research_season(role=role, season=row.season, fixture_at=row.kickoff_at)
        scope[row.fixture_id] = row.identity()
    if not scope:
        raise ValueError("empty fixture scope")
    scope_sha = digest_json([scope[k] for k in sorted(scope)])
    # 六格共用研究范围；模型、特征与适配器版本仍各自进入单格指纹，原顺序不变。
    mode = "read_only_stress" if role == "read_only_stress" else "causal_fixed"
    scope_fields = (product_id, _CLOCKS[product_id], role, mode, sha, scope_sha)
    cells = []
    for model, features in product(cfg["matrix"]["models"], cfg["matrix"]["feature_sets"]):
        fields = (model, features, _ADAPTERS[model].version, *scope_fields)
        cells.append(MapCell(*fields, digest_json(fields)))
    return tuple(cells)


def _metrics(value, axis):
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{axis}: metrics required")
    result = {}
    for key, v in value.items():
        _text(key, axis)
        if isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v):
            raise ValueError(f"{axis}: finite metric required")
        result[key] = float(v)
    return result


def three_view_summary(*, probabilities, outcomes, stability: Mapping, product_metrics: Mapping):
    """只收真概率。稳定、产品指标来自同产品冻结账本；不凭行级概率推收益/万能分。"""
    return {"prediction": probability_diagnostics(probabilities, outcomes),
            "stability": _metrics(stability, "stability"), "product": _metrics(product_metrics, "product")}


def hypothesis_record(*, question_id: str, hypothesis: str, cell: MapCell, baseline_recipe: Mapping,
                      candidate_recipe: Mapping, baseline_version: str, candidate_version: str,
                      evidence_sha256: str, views: Mapping, outcome: str, pareto: Mapping):
    """以单一可证伪假设留痕；组合实测前只登记待整体重验，不将局部效果相加。"""
    for k, x in (("question_id", question_id), ("hypothesis", hypothesis),
                 ("baseline_version", baseline_version), ("candidate_version", candidate_version)):
        _text(x, k)
    if not isinstance(evidence_sha256, str) or not re.fullmatch("[0-9a-f]{64}", evidence_sha256):
        raise ValueError("evidence_sha256 required")
    if not isinstance(cell, MapCell) or cell.role != "evaluate":
        raise ValueError("candidate records require Dev evaluation, not fit or exposed evidence")
    if not baseline_recipe or not isinstance(baseline_recipe, Mapping):
        raise ValueError("baseline recipe required")
    _keys(candidate_recipe, baseline_recipe, "candidate recipe")
    if (candidate_recipe.get("model"), candidate_recipe.get("feature_set")) != (cell.model, cell.feature_set):
        raise ValueError("candidate recipe model/feature_set does not match evaluated cell")
    changes = sorted(k for k in baseline_recipe
                     if digest_json(baseline_recipe[k]) != digest_json(candidate_recipe[k]))
    if not changes:
        raise ValueError("identical recipes")
    combined = len(changes) > 1
    if combined and baseline_version == candidate_version:
        raise ValueError("combined changes need a new candidate version and whole-recipe retest")
    if outcome not in {"pending", "no_effect", "locally_effective_product_not_adopted", "candidate"}:
        raise ValueError("unknown research outcome")
    if combined and outcome != "pending":
        raise ValueError("combined changes must remain pending whole-recipe retest")
    _keys(views, {"prediction", "stability", "product"}, "three views")
    scores = {axis: _metrics(metrics, axis) for axis, metrics in views.items()}
    _keys(pareto, {"role", "cost", "state", "dormancy_reason", "wake_condition"}, "pareto")
    if pareto["state"] not in {"candidate", "dormant", "outside"}:
        raise ValueError("unknown Pareto state")
    for name in ("role", "cost", "wake_condition"):
        _text(pareto[name], name)
    if pareto["state"] == "dormant":
        _text(pareto["dormancy_reason"], "dormancy reason")
    return dict(question_id=question_id, hypothesis=hypothesis, product_id=cell.product_id,
                clock=cell.clock, cell_sha256=cell.cell_sha256, evidence_sha256=evidence_sha256,
                baseline_version=baseline_version, candidate_version=candidate_version,
                baseline_recipe_sha256=digest_json(dict(baseline_recipe)),
                candidate_recipe_sha256=digest_json(dict(candidate_recipe)), changed_fields=changes,
                validation="whole_recipe_retest_required" if combined else "single_factor",
                outcome=outcome, views=scores, pareto=dict(pareto), production_state="unchanged")
