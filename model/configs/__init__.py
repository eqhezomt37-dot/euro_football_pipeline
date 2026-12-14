"""冻结模型配方与注册表（单文件真源，纯声明，无训练业务逻辑）。"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from model.core.feature_sets import canonical_feature_set_name
from model.registry import DEPRECATED_MODEL_ALIASES, LEGACY_MODEL_ALIASES, STANDARD_MODEL_IDS, resolve_model_id


@dataclass(frozen=True)
class ModelSpec:
    """不可变模型配方：完整描述一个冻结模型的特征集、视图、正则、融合配比与后处理。"""

    name: str
    version: str
    description: str
    dataset_filename: str
    weight_filename: str
    feature_set: str
    views: tuple[str, ...]
    family_weights: dict[str, float]
    decay: float = 0.85
    seeds: tuple[int, ...] = (42, 2024, 7)
    si_pow: float = 0.0
    use_tanh: bool = False
    zpen_gamma: float = 0.0
    default_pool: str = "PoolB_real_excl_card_hcap"
    notes: tuple[str, ...] = field(default_factory=tuple)
    engine: str = "v1"
    components: tuple[tuple[str, float], ...] = ()
    track: str = "early"
    canonical_id: str = ""
    status: str = "trainable"
    # V3.3 C1 去偏开关：默认 False，保证 V3.2 及更早历史配方 recipe_hash 逐位不变。
    zero_nongoal_luck: bool = False
    use_canonical_centerer: bool = False
    # 临盘训练期反对称水位偏斜抖动（>0 时仅在训练阶段对 mkt_water_skew 成对注噪，不改推理口径）。
    skew_jitter_sigma: float = 0.0

    def expanded_components(self) -> list[dict[str, object]]:
        """返回与 seed 对齐的完整训练子配方。"""
        if self.components:
            return [
                {"name": name, "weight": float(weight), "seed": int(seed), **get_component_recipe(name)}
                for ((name, weight), seed) in zip(self.components, self.seeds)
            ]
        return [{"name": f"{self.name}_seed{seed}", "weight": 1.0 / len(self.seeds), "seed": int(seed),
                 "family_weights": dict(self.family_weights), "decay": float(self.decay)} for seed in self.seeds]

    @property
    def recipe_hash(self) -> str:
        """按训练与轨道相关字段生成稳定指纹，不受字典插入顺序影响。"""
        recipe = {
            key: (canonical_feature_set_name(getattr(self, key)) if key == "feature_set" else getattr(self, key))
            for key in (
                "feature_set", "views", "family_weights", "decay", "seeds", "si_pow",
                "use_tanh", "zpen_gamma", "engine", "components", "track",
            )
        }
        recipe["expanded_components"] = self.expanded_components()
        if self.zero_nongoal_luck:
            recipe["zero_nongoal_luck"] = True
        if self.use_canonical_centerer:
            recipe["use_canonical_centerer"] = True
        if self.skew_jitter_sigma > 0.0:
            recipe["skew_jitter_sigma"] = float(self.skew_jitter_sigma)
        payload = json.dumps(recipe, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def expanded_recipe_payload(spec: ModelSpec) -> dict[str, object]:
    """导出 JSON 可序列化的完整配方，包含展开后的子包参数。"""
    return {
        "name": spec.name, "canonical_id": spec.canonical_id, "feature_set": spec.feature_set,
        "views": list(spec.views), "family_weights": dict(spec.family_weights), "decay": float(spec.decay),
        "seeds": list(spec.seeds), "si_pow": float(spec.si_pow), "use_tanh": spec.use_tanh,
        "zpen_gamma": float(spec.zpen_gamma), "engine": spec.engine, "track": spec.track,
        "components": spec.expanded_components(),
    }


# V1 历史配方留作静态溯源；不再进入可执行注册表。
BTRI_V3 = ModelSpec(
    name="btri_v3",
    version="big5_v3_btri_frozen_iter4",
    description="极简冻结主基准：3视角 (L6d+L3c+L6c) + 50/50 线树均衡回归 + decay=0.85",
    dataset_filename="big5_dataset_v3.pkl",
    weight_filename="btri_v3_frozen.pkl",
    feature_set="V3",
    views=("L6d", "L3c", "L6c"),
    family_weights={"lin_reg": 0.50, "tre_reg": 0.50},
    decay=0.85,
    seeds=(42, 2024, 7),
    si_pow=0.0,
    use_tanh=False,
    zpen_gamma=0.0,
    default_pool="PoolB_real_excl_card_hcap",
    notes=(
        "复杂度最低、无事后调参，与 Iter 4 盲测脚本逐行数值等价。",
        "实盘建议限定在 Pool B 纯真实盘口，每轮精选 R@5~R@8。",
    ),
    canonical_id="big5.closing_proxy.multi.btri-v1.0.0", status="deployable",
)

# 精炼升级版影子盘：Big5 v4-Clean · Het6v_zpen30（Iter 12 验真精炼版）
HET6V_ZPEN30 = ModelSpec(
    name="het6v_zpen30",
    version="big5_v4clean_het6v_zpen30_iter12",
    description="精炼升级版：V3_PHYS + 6视图 + SqSI50 + Tanh + 五族均衡异构(30%浅树) + zpen30（无强SNR）",
    dataset_filename="big5_dataset_v4.pkl",
    weight_filename="het6v_zpen30_frozen.pkl",
    feature_set="V3_PHYS",
    views=("L6d", "L6c", "L3c", "L7d", "L1c", "Lfh"),
    family_weights={
        "lin_reg": 0.25,
        "cls_tri": 0.25,
        "krr": 0.20,
        "tre_reg": 0.15,
        "cls_tre": 0.15,
    },
    decay=0.85,
    seeds=(42, 2024, 7),
    si_pow=0.50,
    use_tanh=True,
    zpen_gamma=0.30,
    default_pool="PoolB_real_excl_card_hcap",
    notes=(
        "Iter 12 验真精炼架构：保留 30% 浅树反周期护城河，移除被证伪的强 SNR 缩放。",
        "推荐与 btri_v3 双轨并行进行未来新轮次前瞻影子盘跟踪。",
    ),
    canonical_id="big5.closing_proxy.multi.het6v-v1.1.0", status="deployable",
)

# V2.3 早盘融合的内部子配方，严格对应实验报告 §8.1。
_V23_BASELINE_FAMILIES = {
    "lin_reg": 0.25, "cls_bin": 0.25, "lgb_reg": 0.20, "xgb_reg": 0.15, "lgb_cls": 0.15,
}
_V23_FAMILIES = {"lin_reg": 0.20, "cls_bin": 0.20, "lgb_reg": 0.25, "xgb_reg": 0.15, "lgb_cls": 0.20}
_COMPONENT_RECIPES = {
    "v2.1-early-btri": {"family_weights": _V23_BASELINE_FAMILIES, "decay": 0.988},
    "v2.2-tree-heavy": {"family_weights": _V23_FAMILIES, "decay": 0.995},
}
V23_EARLY_CLEAN = ModelSpec(
    name="v23_early_clean", version="v2.3_clean", description="V2.3 稳健早盘双子包融合（0.60/0.40）",
    dataset_filename="big5_v2_dataset.parquet", weight_filename="v23_early_clean.pkl",
    feature_set="V2_1_EARLY_CLEAN", views=("L6d", "L6c", "L3c", "L7d", "Lfh"),
    family_weights=_V23_FAMILIES, decay=0.995, seeds=(42, 2024), si_pow=0.50,
    use_tanh=True, zpen_gamma=0.30, default_pool="Real_Asian", engine="v2", track="early",
    components=(("v2.1-early-btri", 0.60), ("v2.2-tree-heavy", 0.40)),
    canonical_id="big5.closing_proxy_early.multi.v23_clean-v2.3.0",
)
V23_LIVE_CLEAN = ModelSpec(
    name="v23_live_clean", version="v2.3_clean", description="V2.3 稳健临场干净配方",
    dataset_filename="big5_v2_dataset.parquet", weight_filename="v23_live_clean.pkl",
    feature_set="V2_1_FULL_CLEAN", views=V23_EARLY_CLEAN.views, family_weights=_V23_FAMILIES,
    decay=0.995, seeds=(42, 2024), si_pow=0.50, use_tanh=True, zpen_gamma=0.30,
    default_pool="Real_Asian", engine="v2", track="live",
    canonical_id="big5.closing_proxy_live.multi.v23_clean-v2.3.0",
)
V24_EARLY_CLEAN = ModelSpec(
    name="v24_early_clean", version="v2.4_clean", description="V2.4 融合升级早盘干净配方",
    dataset_filename="big5_v2_dataset.parquet", weight_filename="v24_early_clean.pkl",
    feature_set="V2_4_EARLY_CLEAN", views=("L6d", "L6c", "L3c", "L7d", "Lfh", "L1c"),
    family_weights={"lin_reg": 0.15, "cls_bt": 0.20, "krr_nys": 0.20, "lgb_reg": 0.20, "xgb_reg": 0.10, "lgb_cls": 0.15},
    decay=0.992, seeds=(42, 2024), si_pow=0.50, use_tanh=True, zpen_gamma=0.30,
    default_pool="Real_Asian", engine="v2", track="early",
    canonical_id="big5.closing_proxy_early.multi.v24_clean-v2.4.0",
)
V25_EARLY_CLEAN = ModelSpec(
    name="v25_early_clean", version="v2.5_clean", description="V2.5 基本面噪声裁剪早盘干净配方",
    dataset_filename="big5_v2_dataset.parquet", weight_filename="v25_early_clean.pkl",
    feature_set="V2_5_EARLY_CLEAN", views=V24_EARLY_CLEAN.views,
    family_weights=dict(V24_EARLY_CLEAN.family_weights), decay=1.0, seeds=V24_EARLY_CLEAN.seeds,
    si_pow=V24_EARLY_CLEAN.si_pow, use_tanh=V24_EARLY_CLEAN.use_tanh,
    zpen_gamma=V24_EARLY_CLEAN.zpen_gamma, default_pool=V24_EARLY_CLEAN.default_pool,
    engine="v2", track="early",
    canonical_id="big5.closing_proxy_early.multi.v25_clean-v2.5.0",
)
V30_EARLY_CLEAN = ModelSpec(
    name="v30_early_clean", version="v3.0.0", description="V3.0 早盘清洁配方",
    dataset_filename="big5_v3_dataset.parquet", weight_filename="v30_early_clean.pkl",
    feature_set="V3_0_EARLY_CLEAN", views=V25_EARLY_CLEAN.views,
    family_weights=dict(V25_EARLY_CLEAN.family_weights), decay=1.0, seeds=(42, 2024),
    si_pow=0.50, use_tanh=True, zpen_gamma=0.30, default_pool="all_20",
    engine="v2", track="early", canonical_id="big5.closing_proxy_early.multi.v30_clean-v3.0.0",
)
V30_LIVE_CLEAN = ModelSpec(
    name="v30_live_clean", version="v3.0.0", description="V3.0 临场清洁配方",
    dataset_filename="big5_v3_dataset.parquet", weight_filename="v30_live_clean.pkl",
    feature_set="V3_0_LIVE_CLEAN", views=V25_EARLY_CLEAN.views,
    family_weights=dict(V25_EARLY_CLEAN.family_weights), decay=1.0, seeds=(42, 2024),
    si_pow=0.50, use_tanh=True, zpen_gamma=0.30, default_pool="all_20",
    engine="v2", track="live", canonical_id="big5.closing_proxy_live.multi.v30_clean-v3.0.0",
)
V31_EARLY_CLEAN = ModelSpec(
    name="v31_early_clean", version="v3.1.0", description="V3.1 早盘清洁配方",
    dataset_filename="big5_v31_dataset.parquet", weight_filename="v31_early_clean.pkl",
    feature_set="V3_1_EARLY_CLEAN", views=V30_EARLY_CLEAN.views,
    family_weights=dict(V30_EARLY_CLEAN.family_weights), decay=V30_EARLY_CLEAN.decay,
    seeds=V30_EARLY_CLEAN.seeds, si_pow=V30_EARLY_CLEAN.si_pow,
    use_tanh=V30_EARLY_CLEAN.use_tanh, zpen_gamma=V30_EARLY_CLEAN.zpen_gamma,
    default_pool=V30_EARLY_CLEAN.default_pool, engine=V30_EARLY_CLEAN.engine, track="early",
    canonical_id="big5.closing_proxy_early.multi.v31_clean-v3.1.0",
)
V31_LIVE_CLEAN = ModelSpec(
    name="v31_live_clean", version="v3.1.0", description="V3.1 临场清洁配方",
    dataset_filename="big5_v31_dataset.parquet", weight_filename="v31_live_clean.pkl",
    feature_set="V3_1_LIVE_CLEAN", views=V30_LIVE_CLEAN.views,
    family_weights=dict(V30_LIVE_CLEAN.family_weights), decay=V30_LIVE_CLEAN.decay,
    seeds=V30_LIVE_CLEAN.seeds, si_pow=V30_LIVE_CLEAN.si_pow,
    use_tanh=V30_LIVE_CLEAN.use_tanh, zpen_gamma=V30_LIVE_CLEAN.zpen_gamma,
    default_pool=V30_LIVE_CLEAN.default_pool, engine=V30_LIVE_CLEAN.engine, track="live",
    canonical_id="big5.closing_proxy_live.multi.v31_clean-v3.1.0",
)
_V32_FAMILIES = {
    "lin_reg": 1 / 6, "cls_bt": 1 / 6, "krr_nys": 1 / 6,
    "lgb_reg": 1 / 6, "xgb_reg": 1 / 6, "lgb_cls": 1 / 6,
}
V32_EARLY_CLEAN = ModelSpec(
    name="v32_early_clean", version="v3.2.0", description="V3.2 早盘清洁正式配方",
    dataset_filename="big5_v32_early1900_dataset.parquet", weight_filename="v32_early_clean.pkl",
    feature_set="V3_1_EARLY_CLEAN", views=V30_EARLY_CLEAN.views,
    family_weights=dict(_V32_FAMILIES), decay=1.0, seeds=(42, 2024),
    si_pow=0.50, use_tanh=True, zpen_gamma=0.30, default_pool="all_20",
    engine="v2", track="early",
    canonical_id="big5.closing_proxy_early.multi.v32_clean-v3.2.0",
)
V32_LIVE_CLEAN = ModelSpec(
    name="v32_live_clean", version="v3.2.0", description="V3.2 临场清洁正式配方",
    dataset_filename="big5_v32_live_t20_dataset.parquet", weight_filename="v32_live_clean.pkl",
    feature_set="V3_2_LIVE_CLEAN", views=V30_LIVE_CLEAN.views,
    family_weights=dict(_V32_FAMILIES), decay=0.991, seeds=(42, 2024),
    si_pow=0.50, use_tanh=True, zpen_gamma=0.30, default_pool="all_20",
    engine="v2", track="live",
    canonical_id="big5.closing_proxy_live.multi.v32_clean-v3.2.0",
)
V33_EARLY_CLEAN = ModelSpec(
    name="v33_early_clean", version="v3.3.0", description="V3.3 C1 去偏早盘正式配方（非进球luck置零+前缀去偏中心化）",
    dataset_filename="big5_v32_early1900_dataset.parquet", weight_filename="v33_early_clean.pkl",
    feature_set="V3_3_EARLY_CLEAN", views=V30_EARLY_CLEAN.views,
    family_weights=dict(_V32_FAMILIES), decay=1.0, seeds=(42, 2024),
    si_pow=0.50, use_tanh=True, zpen_gamma=0.30, default_pool="all_20",
    engine="v2", track="early",
    canonical_id="big5.closing_proxy_early.multi.v33_clean-v3.3.0",
    zero_nongoal_luck=True, use_canonical_centerer=True,
)
V33_LIVE_CLEAN = ModelSpec(
    name="v33_live_clean", version="v3.3.0", description="V3.3 C1 去偏临场正式配方（终盘基座+反对称水位抖动0.008）",
    dataset_filename="big5_v32_dataset.parquet", weight_filename="v33_live_clean.pkl",
    feature_set="V3_3_LIVE_CLEAN", views=V30_LIVE_CLEAN.views,
    family_weights=dict(_V32_FAMILIES), decay=0.991, seeds=(42, 2024),
    si_pow=0.50, use_tanh=True, zpen_gamma=0.30, default_pool="all_20",
    engine="v2", track="live",
    canonical_id="big5.closing_proxy_live.multi.v33_clean-v3.3.0",
    zero_nongoal_luck=True, use_canonical_centerer=True,
    skew_jitter_sigma=0.008,
)
# V3.4 早盘 A 档：6 视角下树族占 75%（lgb_reg/xgb_reg/lgb_cls 各 25%），线性/核族占 25%（各 1/12）。
_V34_EARLY_TREE75 = {
    "lin_reg": 1.0 / 12.0, "cls_bt": 1.0 / 12.0, "krr_nys": 1.0 / 12.0,
    "lgb_reg": 0.25, "xgb_reg": 0.25, "lgb_cls": 0.25,
}
V34_EARLY_CLEAN = ModelSpec(
    name="v34_early_clean", version="v3.4.0", description="V3.4 早盘稳选正式配方（F1_tree75 + zpen0.30 + C1去偏）",
    dataset_filename="big5_v32_early1900_dataset.parquet", weight_filename="v34_early_clean.pkl",
    feature_set="V3_3_EARLY_CLEAN", views=V30_EARLY_CLEAN.views,
    family_weights=dict(_V34_EARLY_TREE75), decay=1.0, seeds=(42, 2024),
    si_pow=0.50, use_tanh=True, zpen_gamma=0.30, default_pool="all_20",
    engine="v2", track="early",
    canonical_id="big5.closing_proxy_early.multi.v34_clean-v3.4.0",
    zero_nongoal_luck=True, use_canonical_centerer=True,
)
V34_LIVE_CLEAN = ModelSpec(
    name="v34_live_clean", version="v3.4.0", description="V3.4 全维临场正式配方（F0_eq6 + zpen0.15 + J1反对称水位抖动0.008）",
    dataset_filename="big5_v32_dataset.parquet", weight_filename="v34_live_clean.pkl",
    feature_set="V3_3_LIVE_CLEAN", views=V30_LIVE_CLEAN.views,
    family_weights=dict(_V32_FAMILIES), decay=0.991, seeds=(42, 2024),
    si_pow=0.50, use_tanh=True, zpen_gamma=0.15, default_pool="all_20",
    engine="v2", track="live",
    canonical_id="big5.closing_proxy_live.multi.v34_clean-v3.4.0",
    zero_nongoal_luck=True, use_canonical_centerer=True,
    skew_jitter_sigma=0.008,
)
V24_LIVE_CLEAN = ModelSpec(
    name="v24_live_clean", version="v2.4_clean", description="V2.4 融合升级临场干净配方",
    dataset_filename="big5_v2_dataset.parquet", weight_filename="v24_live_clean.pkl",
    feature_set="V2_4_FULL_CLEAN", views=V24_EARLY_CLEAN.views,
    family_weights=V24_EARLY_CLEAN.family_weights, decay=0.992, seeds=(42, 2024),
    si_pow=0.50, use_tanh=True, zpen_gamma=0.30, default_pool="Real_Asian", engine="v2", track="live",
    canonical_id="big5.closing_proxy_live.multi.v24_clean-v2.4.0",
)

# 原型仅登记其生命周期，供 CLI 给出明确拒绝信息，不代表已有可运行训练配方。
DIST_CHALLENGER = ModelSpec(
    name="dist_challenger", version="v1.0.0-prototype", description="分布式挑战者研究原型",
    dataset_filename="big5_v2_dataset.parquet", weight_filename="dist_challenger.pkl",
    feature_set="V2_4_EARLY_CLEAN", views=V24_EARLY_CLEAN.views,
    family_weights=dict(V24_EARLY_CLEAN.family_weights), engine="v2",
    canonical_id="big5.closing_proxy.multi.dist_challenger-v1.0.0", status="prototype",
)

_REGISTRY: dict[str, ModelSpec] = {
    DIST_CHALLENGER.name: DIST_CHALLENGER,
    V23_EARLY_CLEAN.name: V23_EARLY_CLEAN,
    V23_LIVE_CLEAN.name: V23_LIVE_CLEAN,
    V24_EARLY_CLEAN.name: V24_EARLY_CLEAN,
    V25_EARLY_CLEAN.name: V25_EARLY_CLEAN,
    V30_EARLY_CLEAN.name: V30_EARLY_CLEAN,
    V30_LIVE_CLEAN.name: V30_LIVE_CLEAN,
    V31_EARLY_CLEAN.name: V31_EARLY_CLEAN,
    V31_LIVE_CLEAN.name: V31_LIVE_CLEAN,
    V32_EARLY_CLEAN.name: V32_EARLY_CLEAN,
    V32_LIVE_CLEAN.name: V32_LIVE_CLEAN,
    V33_EARLY_CLEAN.name: V33_EARLY_CLEAN,
    V33_LIVE_CLEAN.name: V33_LIVE_CLEAN,
    V34_EARLY_CLEAN.name: V34_EARLY_CLEAN,
    V34_LIVE_CLEAN.name: V34_LIVE_CLEAN,
    V24_LIVE_CLEAN.name: V24_LIVE_CLEAN,
}


def get_spec(name: str) -> ModelSpec:
    # 发布配置优先使用注册表长 ID；短名仍解析到同一份冻结配方。
    if name in {BTRI_V3.name, HET6V_ZPEN30.name, BTRI_V3.canonical_id, HET6V_ZPEN30.canonical_id}:
        raise ValueError(f"V1 配方 {name} 已退役；请使用现役 V2 配方 v25_early_clean。")
    if name in DEPRECATED_MODEL_ALIASES:
        raise ValueError(DEPRECATED_MODEL_ALIASES[name])
    if name in _REGISTRY:
        return _REGISTRY[name]
    try:
        model_id = resolve_model_id(name)
    except ValueError:
        model_id = None
    if model_id:
        canonical_names = {spec.canonical_id: spec.name for spec in _REGISTRY.values() if spec.canonical_id}
        name = canonical_names.get(model_id, name)
    if name not in _REGISTRY:
        raise KeyError(f"未知模型配方: {name}（可选: {sorted(_REGISTRY)}）")
    return _REGISTRY[name]


def verify_alias_roundtrip() -> bool:
    """校验合法短名和非原型标准 ID 往返后仍选择完全相同的训练配方。"""
    registered_ids = {spec.canonical_id for spec in _REGISTRY.values() if spec.canonical_id}
    for alias, canonical_id in LEGACY_MODEL_ALIASES.items():
        if canonical_id not in registered_ids:
            continue
        if get_spec(alias).recipe_hash != get_spec(resolve_model_id(alias)).recipe_hash:
            return False
    for canonical_id in STANDARD_MODEL_IDS:
        if canonical_id not in registered_ids:
            continue
        spec = get_spec(canonical_id)
        if spec.status != "prototype" and get_spec(resolve_model_id(canonical_id)).recipe_hash != spec.recipe_hash:
            return False
    return True


def list_specs() -> list[str]:
    return sorted(_REGISTRY.keys())


def get_component_recipe(name: str) -> dict[str, object]:
    """返回融合子配方的训练参数副本，避免子包共用可变权重字典。"""
    if name not in _COMPONENT_RECIPES:
        raise KeyError(f"未知融合子配方: {name}")
    recipe = _COMPONENT_RECIPES[name]
    return {"family_weights": dict(recipe["family_weights"]), "decay": float(recipe["decay"])}


__all__ = ["BTRI_V3", "HET6V_ZPEN30", "V23_EARLY_CLEAN", "V23_LIVE_CLEAN", "V24_EARLY_CLEAN", "V24_LIVE_CLEAN", "V25_EARLY_CLEAN", "V30_EARLY_CLEAN", "V30_LIVE_CLEAN", "V31_EARLY_CLEAN", "V31_LIVE_CLEAN", "V32_EARLY_CLEAN", "V32_LIVE_CLEAN", "DIST_CHALLENGER", "ModelSpec", "get_spec", "list_specs", "verify_alias_roundtrip", "expanded_recipe_payload"]
