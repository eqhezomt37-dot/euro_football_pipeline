"""V2 窗口计算计划的轻量展开，不执行模型拟合。"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Mapping

import numpy as np
import pandas as pd

from model.core.antisym import add_view_group_columns, compute_time_weights
from model.core.cache_store import CacheStore, compute_runtime_env_fingerprint
from model.core.feature_sets import get_feature_set
from model.core.node_identity import build_family_fit_key, engine_code_fingerprint
from model.core.v2_engine import VIEW_GROUPS, _prepare_group_arrays, _ref_scale_split, resolve_resource_profile
from model.configs import get_component_recipe


def compile_spec_window_plan(
    tr_df: pd.DataFrame, va_df: pd.DataFrame, spec: Any, *, fit_ref_scales: bool = True,
    ref_round: float | None = None, disk_cache: CacheStore | None = None,
    tree_backend: str = "sklearn", budget: Any = None,
) -> dict[str, Any]:
    """按拟合实际消费的行、列、标签和权重展开主训练及标尺 head 节点。"""
    feature_cols, dom_dict = get_feature_set(spec.feature_set)
    if getattr(spec, "components", ()):
        definitions = [(name, float(weight), int(seed), get_component_recipe(name))
                       for ((name, weight), seed) in zip(spec.components, spec.seeds)]
    else:
        definitions = [(f"{spec.name}_seed{seed}", 1.0 / len(spec.seeds), int(seed),
                        {"family_weights": spec.family_weights, "decay": spec.decay}) for seed in spec.seeds]
    consumers: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_family, by_role = Counter(), Counter()
    code_hash = engine_code_fingerprint()
    runtime_hash = compute_runtime_env_fingerprint()
    tree_jobs = int(budget.inner_threads) if budget is not None else resolve_resource_profile()["tree_n_jobs"]

    def add_nodes(frame: pd.DataFrame, role: str, component: str, seed: int, families: Mapping[str, float], decay: float,
                  ref: float, include_fallback: bool = False, target_df: pd.DataFrame | None = None) -> None:
        tr = add_view_group_columns(frame).reset_index(drop=True)
        group_frames = {col: list(tr.groupby(col, sort=False)) for col, _ in VIEW_GROUPS.values()}
        for view in spec.views:
            grp_col, use_dom = VIEW_GROUPS[view]
            groups = group_frames[grp_col]
            seen = {name for name, _ in groups}
            tasks: list[tuple[Any, pd.DataFrame, list[str], bool]] = []
            for gname, group in groups:
                mc = str(group["mcat"].iloc[0])
                fallback = len(group) < 80
                use = tr[tr.mcat.eq(mc)] if fallback else group
                cols = list(dom_dict[mc] if use_dom and mc in dom_dict else feature_cols)
                tasks.append((gname, use, cols, fallback))
            if role == "main_train":
                needs = set()
            elif include_fallback:
                needs = {str(mc) for mc in tr.mcat.unique()}
            else:
                va = add_view_group_columns(va_df if target_df is None else target_df)
                needs = {str(group.mcat.iloc[0]) for gname, group in va.groupby(grp_col, sort=False) if gname not in seen}
            for market in sorted(needs):
                use = tr[tr.mcat.eq(market)]
                if len(use):
                    cols = list(dom_dict[market] if use_dom and market in dom_dict else feature_cols)
                    tasks.append((market, use, cols, True))
            for gname, use, cols, fallback in tasks:
                arrays = _prepare_group_arrays(use, cols, bool(spec.use_tanh))
                X_tr, X_s, _, y_tr, y_win, y_unb, dec_mask, rel_rounds = arrays
                sw = compute_time_weights(rel_rounds, ref_round=ref, decay=decay).astype(np.float32)
                ratio = max(.45, (float(len(use)) / 2000.0) ** spec.si_pow) if spec.si_pow > 0 else 1.0
                for fam in families:
                    key = build_family_fit_key(
                        X_tr=X_tr, X_s=X_s, y_tr=y_tr, y_win=y_win, y_unb=y_unb, dec_mask=dec_mask,
                        sw=sw, ratio=ratio, fam=fam, seed=seed, backend=tree_backend,
                        hyperparams={"decay": float(decay), "si_pow": float(spec.si_pow),
                                     "tree_n_jobs": tree_jobs if fam.startswith(("lgb_", "xgb_")) else 1},
                        code_hash=code_hash, runtime_hash=runtime_hash,
                    )
                    consumers[key].append({"component": component, "role": role, "view": view,
                                           "gname": str(gname), "fam": fam, "seed": seed, "fallback": bool(fallback)})
                    by_family[fam] += 1
                    by_role[role] += 1

    for name, _weight, seed, recipe in definitions:
        families = recipe["family_weights"]
        main_ref = ref_round if ref_round is not None else (float(tr_df.rel_round.max()) + 1.0)
        add_nodes(tr_df, "main_train", name, seed, families, recipe["decay"], main_ref)
        if fit_ref_scales and len(tr_df) >= 20 and tr_df.rel_round.nunique() >= 2:
            head, tail, _, _ = _ref_scale_split(tr_df)
            if len(head) >= 20 and len(tail) >= 2:
                add_nodes(head, "cal_head", name, seed, families, recipe["decay"], float(head.rel_round.max()) + 1.0, target_df=tail)

    total = sum(map(len, consumers.values()))
    unique = len(consumers)
    deterministic = sum(max(0, len({item["seed"] for item in items}) - 1)
                        for items in consumers.values() if items[0]["fam"] in {"lin_reg", "cls_bin", "cls_bt"})
    repeated_view_keys = {key for key, items in consumers.items() if len({item["view"] for item in items}) > 1}
    cached = sum(disk_cache.get("v2_fam_v2", {"fit_key": key}) is not None
                 for key in consumers) if disk_cache is not None and disk_cache.enabled else 0
    samples = [items for items in consumers.values() if len(items) > 1]
    return {
        "nodes_total": total, "nodes_unique": unique,
        "deterministic_reused": deterministic,
        "view_dedup_reused": sum(max(0, len(items) - 1) for items in samples if len({i["view"] for i in items}) > 1),
        "estimated_cache_hits": cached,
        "estimated_cache_misses": max(0, unique - cached) if disk_cache is not None and disk_cache.enabled else 0,
        "by_family": dict(by_family), "by_role": dict(by_role),
        "consumers_sample": [items[:8] for items in samples[:12]],
    }
