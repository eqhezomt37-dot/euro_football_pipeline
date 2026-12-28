"""在 V4 Engine 装配 V3.4 研究配方；只接收已准入的内存切片，不读生产资产。"""
from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from types import MappingProxyType

import numpy as np
import pandas as pd

from dataprep.clock import fixture_int64, guard_research_season, history_ready_at, utc_time
from infrastructure.contracts import FAMILIES, Family, digest_json
from model.core.antisym import add_view_group_columns, make_pair_diff
from model.core.canonical_center import CanonicalPrefixCenterer
from model.core.feature_sets import get_feature_set
from model.core.raw_oof_store import (
    RawOOFStore, combine_spec_component_scores, combine_view_family_duals, compute_ref_scales_from_duals,
)
from model.core.v2_engine import VIEW_GROUPS, _predict_view_family_duals, _prepare_group_arrays, apply_antisym_skew_jitter
from prediction.engine import Engine, FeatureRow, FittedRun, Label, Recipe, ScoreStages, Snapshot, View
from prediction.model_adapters import fit_v34_family
from prediction.sample_recipe import v34_time_weights, v34_unit_labels


_FEATURE_SET = {"big5_early": "V3_3_EARLY_CLEAN", "big5_live": "V3_3_LIVE_CLEAN"}
_REQUIRED_META = ("match_id", "season", "league", "pair_id", "mcat", "kind", "side_tag", "is_half", "rel_round")
_OPTIONAL_META = ("market_key", "market", "target_team", "price_origin", "line", "is_star")


def _guard_frame(frame):
    if frame.empty or frame["season"].isna().any():
        raise ValueError("non-empty rows and known seasons required")
    for s in frame["season"].unique():
        guard_research_season(role="evaluate", season=s)
    if "kickoff_utc" in frame:
        for ts in frame["kickoff_utc"].unique():
            guard_research_season(role="evaluate", fixture_at=utc_time(pd.Timestamp(ts)))


def dataframe_to_v34_snapshot(frame, *, product, clock, window_id, phase, source_snapshot,
                              decision_col="decision_as_of_utc", ready_col="label_available_at",
                              weight_col=None):
    """投影真实 43F/54F 原顺序；调用方明确传入决策/成熟时间列，不用开球猜 J1 或 T−20。

    原底表若没有逐行决策时间，须先在上游补足有凭证的时点；此投影不把 J1 变成严格 T−20。
    source_snapshot 为上游身份，
    返回值的 sha256 另外绑定实际输入、列、每行时点、元数据、unit 与样本权重。
    """
    _guard_frame(frame)
    if product not in _FEATURE_SET or not frame.columns.is_unique:
        raise ValueError("unsupported product or duplicate columns")
    columns, _ = get_feature_set(_FEATURE_SET[product])
    if frame[list(_REQUIRED_META)].isna().any().any():
        raise ValueError("missing V3.4 row identity")
    meta_cols = [*_REQUIRED_META, *(k for k in _OPTIONAL_META if k in frame)]
    meta = {k: tuple(None if pd.isna(v) else v for v in frame[k].tolist()) for k in meta_cols}
    meta["match_id"] = tuple(fixture_int64(v) for v in meta["match_id"])
    times = [utc_time(pd.Timestamp(v), decision_col) for v in frame[decision_col]]
    # 拒绝跨决策时点、比赛或盘口域的脏 pair_id；V3.4 支持未配对单边，但不接受伪对偶。
    identity = frame[["pair_id", "match_id", "mcat", "kind", "is_half", "side_tag"]].assign(decision_at=times)
    pair_groups = identity.groupby("pair_id", sort=False)
    pairs = pair_groups.size()
    # 无序双边必须互补：组键本身不证明 home/over 可组成合法双边。
    side_type = identity["side_tag"].map({"home": 1, "away": 1, "over": 2, "under": 2, "yes": 3, "no": 3})
    if (side_type.isna().any() or side_type.groupby(identity["pair_id"]).nunique().gt(1).any()
            or identity.duplicated(["pair_id", "side_tag"]).any() or pairs.gt(2).any()
            or pair_groups[["match_id", "decision_at", "mcat", "kind", "is_half"]].nunique().gt(1).any().any()):
        raise ValueError("ambiguous V3.4 pair identity")
    rows = []
    for fid, pair, side, t, values in zip(meta["match_id"], meta["pair_id"], meta["side_tag"],
                                          times, frame[columns].itertuples(index=False, name=None)):
        guard_research_season(role="evaluate", fixture_at=t)
        rows.append(FeatureRow(digest_json([int(fid), pair, side, t.isoformat()]), (fid,), t,
                               tuple(None if pd.isna(v) else v for v in values)))
    labels = ()
    if phase != "predict":
        v34_unit_labels(frame["unit"])
        weights = frame[weight_col] if weight_col else np.ones(len(frame))
        ready = [utc_time(pd.Timestamp(t), ready_col) for t in frame[ready_col]]
        if "kickoff_utc" in frame:
            ready = [history_ready_at(pd.Timestamp(k), t) for k, t in zip(frame["kickoff_utc"], ready)]
        labels = tuple(Label(u, t, w) for u, t, w in zip(frame["unit"], ready, weights))
    return Snapshot(product, clock, window_id, "unit", source_snapshot, phase,
                    tuple(columns), tuple(rows), labels, meta)


def _frame(values, features, meta):
    if meta is None:
        raise ValueError("V3.4 requires row_meta")
    return pd.concat([pd.DataFrame(dict(meta)).astype({"match_id": "int64"}), pd.DataFrame(values, columns=features, dtype=float)], axis=1)


def make_v34_fit_transform(*, center=True, zero_nongoal_luck=True, skew_jitter_sigma=0.0, seed=42):
    """在 train 上拟合一次 C1；按原序处理：零非进球 luck → C1 → 仅训练抖动 → 对偶差分。"""
    def frame_for(s):
        frame = _frame([r.values for r in s.rows], s.features, s.row_meta)
        if zero_nongoal_luck and "luck_overperf" in frame:
            frame.loc[frame["mcat"].ne("goal"), "luck_overperf"] = 0.0
        return frame

    def fit(train):
        if train.phase != "train":
            raise ValueError("fit_transform requires train")
        centerer = CanonicalPrefixCenterer().fit(frame_for(train)) if center else None

        def transform(s):
            frame = frame_for(s)
            if centerer is not None:
                frame = centerer.transform(frame)
            if s.phase == "train" and skew_jitter_sigma:
                frame = apply_antisym_skew_jitter(frame, sigma=skew_jitter_sigma, seed=seed)
            x = make_pair_diff(frame, list(s.features))
            return replace(s, rows=tuple(replace(row, values=tuple(a)) for row, a in zip(s.rows, x)))
        return transform
    fit.version = digest_json(["v34-c1-diff-v1", center, zero_nongoal_luck, skew_jitter_sigma, seed])
    return fit


class GroupedViewAdapter:
    """按 V3.4 视角分域训练；V4 的显式样本权重与组内时间衰减相乘。"""
    def __init__(self, family, *, dom_features, decay=1.0, ref_round=None, si_pow=0.5,
                 use_tanh=True, tree_backend="sklearn"):
        if family not in FAMILIES:
            raise ValueError("unknown V3.4 family")
        self.name = family
        self.dom = {k: tuple(v) for k, v in dom_features.items()}
        self.decay, self.ref_round = decay, ref_round
        self.si_pow, self.use_tanh, self.backend = si_pow, use_tanh, tree_backend

    def family(self):
        version = digest_json(["v34-group-v1", self.name, self.dom, self.decay, self.ref_round,
                               self.si_pow, self.use_tanh, self.backend])
        return Family(self.name, version, self.fit)

    def fit(self, x, y, weights, *, seed, row_meta, view):
        tr = add_view_group_columns(_frame(x, view.features, row_meta))
        win, unb, decisive = v34_unit_labels(y)
        tr = tr.assign(unit=y, y_win=win, y_unb=unb, y_push=~decisive)
        grp, prune = VIEW_GROUPS[view.name]
        cats = dict(tuple(tr.groupby("mcat", sort=False)))
        ref = self.ref_round if self.ref_round is not None else float(tr.rel_round.max()) + 1.0
        weights = np.asarray(weights, dtype=np.float64)
        pool = {}

        def train_group(sub):
            cat = sub.mcat.iloc[0]
            cols = list(self.dom.get(cat, view.features) if prune else view.features)
            key = (tuple(sub.index), tuple(cols))
            if key not in pool:
                x_raw, xs, scaler, unit, _, _, _, rounds = _prepare_group_arrays(sub, cols, self.use_tanh)
                sw = weights[sub.index] * v34_time_weights(rounds, ref_round=ref, decay=self.decay)
                fit = fit_v34_family(self.name, x_raw, xs, unit, sw, seed=seed,
                                     si_pow=self.si_pow, tree_backend=self.backend)
                pool[key] = dict(cols=cols, scaler=scaler, use_tanh=self.use_tanh, fams=[self.name], **fit)
            return pool[key]

        groups = {key: train_group(sub if len(sub) >= 80 else cats[sub.mcat.iloc[0]])
                  for key, sub in tr.groupby(grp, sort=False)}
        fallback = {cat: train_group(sub) for cat, sub in cats.items()}
        bundle = dict(views=(view.name,), family_weights={self.name: 1.0},
                      view_models={view.name: groups}, fallback_models={view.name: fallback})

        def predict(values, *, row_meta):
            # 已冻结分组和 scaler；旧权威函数完成不可见组回退、各族评分及 add_dual_arr。
            _, raw = _predict_view_family_duals(bundle, _frame(values, view.features, row_meta))
            return raw[(view.name, self.name)][:, None]
        return predict


def _duals(raw):
    values = {key: np.asarray(val, dtype=float) for key, val in raw.items()}
    if not values or any(v.ndim != 2 or v.shape[1] != 1 or not np.isfinite(v).all() for v in values.values()):
        raise ValueError("V3.4 requires a single finite dual per component per row")
    return {key: arr[:, 0] for key, arr in values.items()}


def make_v34_score_stages(views, family_weights, *, zpen_gamma, mkt_zcal=False):
    """保留分量至标尺阶段：必须先按 cal-tail 缩放每族，再做融合和同场 Zpen。"""
    views = tuple(views)
    weights = dict(family_weights)
    components = tuple((v, f) for v in views for f in weights)

    def fuse(raw):
        if set(raw) != set(components):
            raise ValueError("V3.4 score components differ from frozen recipe")
        vals = _duals(raw)
        return np.column_stack([vals[k] for k in components])

    def fit_scale(raw, fused, *, row_meta):
        scales = compute_ref_scales_from_duals(pd.DataFrame(dict(row_meta)), _duals(raw), views, weights)

        def bundle(raw, row_meta):
            return combine_view_family_duals(pd.DataFrame(dict(row_meta)), _duals(raw), views, weights,
                                             scales, zpen_gamma, mkt_zcal, return_bundle=True)

        def scale(raw, fused, *, row_meta):
            return bundle(raw, row_meta)["score_policy"][:, None]
        scale.ref_scales, scale.bundle = scales, bundle
        return scale
    return ScoreStages("v34-ordered-duals-v1", fuse,
                       digest_json(["v34-fixed-sd-v1", views, list(weights.items()), zpen_gamma, mkt_zcal]), fit_scale)


def make_v34_recipe(spec, *, product, clock, window_id, seed, train_cutoff, predict_from,
                    ref_round=None, tree_backend="sklearn"):
    """装配单 seed、单 train 前缀的 V4 配方，不把原 V3.4 完整前缀模型冒充校准头模型。

    历史部署中最终验证模型可拟合完整前缀，校准参考分另用更早训练头。
    复刻这种双来源时应分别提供独立的 tail/valid raw 给 b0_zero_aa；多 seed
    最终融合仍使用权威 combine_spec_component_scores。
    """
    if product not in _FEATURE_SET or spec.feature_set != _FEATURE_SET[product] or spec.components:
        raise ValueError("not a single V3.4 component for this product")
    features, dom = get_feature_set(spec.feature_set)
    engine = Engine()
    for view in spec.views:
        engine.register_view(View(view, "v34-view-v1", tuple(features)))
    for family in spec.family_weights:
        adapter = GroupedViewAdapter(family, dom_features=dom, decay=spec.decay, ref_round=ref_round,
                                     si_pow=spec.si_pow, use_tanh=spec.use_tanh, tree_backend=tree_backend)
        engine.register_family(adapter.family())
    components = tuple((v, f) for v in spec.views for f in spec.family_weights)
    recipe = Recipe(product, clock, window_id, "unit", components, seed, train_cutoff, predict_from,
                    make_v34_score_stages(spec.views, spec.family_weights, zpen_gamma=spec.zpen_gamma),
                    make_v34_fit_transform(center=spec.use_canonical_centerer,
                                           zero_nongoal_luck=spec.zero_nongoal_luck,
                                           skew_jitter_sigma=spec.skew_jitter_sigma, seed=seed))
    return engine, recipe


def b0_zero_aa(cal_tail_raw, valid_raw, metadata, *, candidate_cal_tail_raw=None, candidate_valid_raw=None):
    """一窗零拟合：可直接 **RawOOFStore.load_window_raw(...)，也可传独立 V4 同键 raw 表。

    L1 留出 raw，L2 验证 raw，L3 冻结尺度，L4 罚前分，L5 各子包策略分，L6 多子包最终分。
    没有独立 raw 时前两层返回 None；后四层只度量从共同冻结 raw 开始的重放，并非重训证据。
    """
    paired = candidate_cal_tail_raw is not None
    if paired != (candidate_valid_raw is not None):
        raise ValueError("both independent raw tables are required")
    frames = [cal_tail_raw, valid_raw, candidate_cal_tail_raw if paired else cal_tail_raw,
              candidate_valid_raw if paired else valid_raw]
    frames = [f.reset_index(drop=True) for f in frames]
    sources = []
    for frame in frames:
        _guard_frame(frame)
        for fid in frame["match_id"].unique():
            fixture_int64(fid)
        # 仅传赛前元数据，不传冻结 raw 文件中用于事后评估的标签与结算值。
        cols = [c for c in (*_REQUIRED_META, *_OPTIONAL_META, "kickoff_utc") if c in frame.columns]
        keys = frame[["match_id", "pair_id", "side_tag"]]
        if keys.isna().any().any() or keys.duplicated().any():
            raise ValueError("invalid or ambiguous frozen raw keys")
        sources.append(frame[cols])
    if not (sources[0].equals(sources[2]) and sources[1].equals(sources[3])):
        raise ValueError("frozen and candidate raw identities, order or metadata differ")
    tail, valid, vt, vv = frames
    result = {f"L{i}": (None if i < 3 and not paired else 0.0) for i in range(1, 7)}

    def compare(level, a, b):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"{level}: incomplete or invalid scores")
        result[level] = max(result[level], float(np.max(np.abs(a - b))))

    parts = []
    for i, comp in enumerate(metadata["components"]):
        views, fw = comp["views"], comp["family_weights"]
        gamma, mcal = comp["zpen_gamma"], comp.get("mkt_zcal", False)
        keys = {(v, f): f"comp__{i}__{v}__{f}" for v in views for f in fw}
        a, b, c, d = [{k: frame[col].to_numpy(dtype=float) for k, col in keys.items()} for frame in frames]
        if paired:
            for k in keys:
                compare("L1", a[k], c[k])
                compare("L2", b[k], d[k])
        old = compute_ref_scales_from_duals(tail, a, views, fw)
        old_scores = combine_view_family_duals(valid, b, views, fw, old, gamma, mcal, return_bundle=True)
        stage = make_v34_score_stages(views, fw, zpen_gamma=gamma, mkt_zcal=mcal)
        c, d = ({k: v[:, None] for k, v in rows.items()} for rows in (c, d))
        scale = stage.fit_scale(c, stage.fuse(c), row_meta=sources[2].to_dict("list"))
        new = scale.ref_scales
        compare("L3", old["zpen_sd"], new["zpen_sd"])
        for key in ("view_family_sd", "zpen_grp_sd", "mkt_zcal_stats"):
            if old[key].keys() != new[key].keys():
                raise ValueError("different reference scale groups")
            for group, value in old[key].items():
                compare("L3", value, new[key][group])
        meta = sources[3].to_dict("list")
        bundle = scale.bundle(d, meta)
        compare("L4", old_scores["score_raw_odd"], bundle["score_raw_odd"])
        policy = scale(d, stage.fuse(d), row_meta=meta)[:, 0]
        compare("L5", old_scores["score_policy"], policy)
        parts.append((float(comp["weight"]), policy))
    expected = RawOOFStore._replay_frame(valid, tail, metadata, family_weights=None, views=None, families=None,
                                          zpen_gamma=None, mkt_zcal=None, component_weights=None)
    compare("L6", expected, combine_spec_component_scores(parts))
    return {k: {"max_abs_diff": v, "basis": ("independent_raw" if paired else
                ("not_observed" if v is None else "shared_frozen_raw"))} for k, v in result.items()}


def wrap_frozen_v34_component(component_bundle, *, product, clock, window_id, predict_from,
                              canonical_centerer=None, zero_nongoal_luck=True, source_sha="frozen"):
    """将内存中的冻结 V3.4 子包装配为 V4 FittedRun，供 Engine.predict 零拟合逐层核验。"""
    if product not in _FEATURE_SET:
        raise ValueError("unsupported product")
    features, _ = get_feature_set(_FEATURE_SET[product])
    feat_tuple = tuple(features)
    views = tuple(component_bundle["views"])
    weights = dict(component_bundle["family_weights"])
    zpen_gamma = float(component_bundle["zpen_gamma"])
    mkt_zcal = bool(component_bundle.get("mkt_zcal", False))
    ref_scales = component_bundle["ref_scales"]
    components = tuple((v, f) for v in views for f in weights)
    predict_at = utc_time(predict_from, "predict_from")
    stages = make_v34_score_stages(views, weights, zpen_gamma=zpen_gamma, mkt_zcal=mkt_zcal)
    recipe = Recipe(product, clock, window_id, "unit", components, 0,
                    predict_at - timedelta(seconds=1), predict_at, stages)

    def transform(s):
        frame = _frame([r.values for r in s.rows], s.features, s.row_meta)
        if zero_nongoal_luck and "luck_overperf" in frame:
            frame.loc[frame["mcat"].ne("goal"), "luck_overperf"] = 0.0
        if canonical_centerer is not None:
            frame = canonical_centerer.transform(frame)
        x = make_pair_diff(frame, list(s.features))
        return replace(s, rows=tuple(replace(row, values=tuple(a)) for row, a in zip(s.rows, x)))

    def make_predictor(v_name, fam):
        sub_bundle = dict(
            views=(v_name,), family_weights={fam: 1.0},
            view_models={v_name: {k: {**m, "fams": [fam]} for k, m in component_bundle["view_models"][v_name].items()}},
            fallback_models={v_name: {k: {**m, "fams": [fam]} for k, m in component_bundle["fallback_models"][v_name].items()}},
        )

        def predict(values, *, row_meta):
            _, raw = _predict_view_family_duals(sub_bundle, _frame(values, feat_tuple, row_meta))
            return raw[(v_name, fam)][:, None]
        return predict

    models = tuple(((v, f), View(v, "v34-frozen-v1", feat_tuple), make_predictor(v, f))
                   for v, f in components)

    def bundle_fn(raw, row_meta):
        return combine_view_family_duals(pd.DataFrame(dict(row_meta)), _duals(raw), views, weights,
                                         ref_scales, zpen_gamma, mkt_zcal, return_bundle=True)

    def scale(raw, fused, *, row_meta):
        return bundle_fn(raw, row_meta)["score_policy"][:, None]
    scale.ref_scales, scale.bundle = ref_scales, bundle_fn

    fit_sha = digest_json(["v34-frozen-component-v1", source_sha, product, clock, window_id,
                           views, list(weights.items()), zpen_gamma, mkt_zcal])
    tail_raw = MappingProxyType({k: ((0.0,),) for k in components})
    fitted = FittedRun(recipe, source_sha, source_sha, fit_sha, fit_sha, tail_raw, ("frozen",),
                       feat_tuple, frozenset(), models, scale, None, transform)
    return Engine(), fitted
