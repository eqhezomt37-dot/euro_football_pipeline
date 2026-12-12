"""ENGINE-001 E2：纯融合、校准 tail 资产及零训练 OOF 重放验收。"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from model.core.antisym import add_view_group_columns
from model.core.evaluation import settlement_breakdown
from model.core.pools import apply_execution_policy, filter_pool
from model.core.raw_oof_store import (
    RawOOFStore,
    combine_spec_component_scores,
    combine_view_family_duals,
    compute_ref_scales_from_duals,
)
from model.core import v2_engine


def _matches(n_matches: int = 72) -> pd.DataFrame:
    rng = np.random.RandomState(814)
    rows = []
    markets = [("goal", "total"), ("goal", "hcap"), ("corner", "total"), ("card", "hcap"), ("goal", "total")]
    for match in range(n_matches):
        mcat, kind = markets[match % len(markets)]
        half = (match // len(markets)) % 2
        x = rng.normal()
        for side in (0, 1):
            rows.append({
                "match_id": match, "pair_id": f"p{match}", "side_tag": "home" if side == 0 else "away",
                "mcat": mcat, "kind": kind, "is_half": half,
                "market_key": f"{'ah' if kind == 'hcap' else 'ou'}_{mcat}_{half}",
                "season": "2024-25", "rel_round": match // 6 + 1,
                "kickoff_utc": (pd.Timestamp("2024-01-01T12:00:00Z") + pd.Timedelta(days=match)).isoformat(),
                "is_star": int(mcat == "corner" and kind == "hcap"),
                "y_win": int((x > 0) == (side == 0)), "y_unb": int(x > 0), "y_push": 0,
                "unit": 1.0 if x > 0 else -1.0,
                "f1": x if side == 0 else -x, "f2": rng.normal() if side == 0 else -rng.normal(),
                "line": 2.5, "hk_odds": .82, "alt_hk": .78, "alt_line": 2.25,
                "shift_hk": .79, "shift_line": 2.25,
                "quote_id": f"q{match}", "quote_time": "2024-01-01T00:00:00Z",
                "alt_quote_id": f"aq{match}", "alt_quote_time": "2024-01-01T00:00:00Z",
                "quote_source": "test", "bookmaker": "test",
                "shift_y_win": int((x > 0) == (side == 0)), "shift_y_unb": int(x > 0),
                "shift_y_push": 0, "shift_unit": 1.0 if x > 0 else -1.0,
            })
    frame = pd.DataFrame(rows)
    # 单个零方差组覆盖标尺回退逻辑。
    zero = frame["mcat"].eq("card")
    frame.loc[zero, "f1"] = 0.0
    return frame


def _small_spec(monkeypatch):
    recipes = {
        "component_a": {"family_weights": {"lin_reg": .55, "cls_bin": .45}, "decay": .992},
        "component_b": {"family_weights": {"lin_reg": .35, "cls_bin": .65}, "decay": .988},
    }
    monkeypatch.setattr(v2_engine, "get_feature_set", lambda _: (["f1", "f2"], {k: ["f1", "f2"] for k in ("goal", "corner", "card")}))
    monkeypatch.setattr(v2_engine, "get_component_recipe", lambda name: recipes[name])
    return SimpleNamespace(
        name="synthetic_v23_v24", feature_set="SYNTHETIC", components=(("component_a", .6), ("component_b", .4)),
        seeds=(42, 2024), views=("L3c", "L1c"), si_pow=.5, use_tanh=True, zpen_gamma=.3,
    )


def _raw_for_bundle(bundle, frame):
    _, raw = v2_engine._predict_view_family_duals(bundle, frame)
    return raw


def _cal_split(frame):
    rounds = np.sort(frame["rel_round"].dropna().unique())
    cut = rounds[max(0, int(len(rounds) * .8) - 1)]
    return frame[frame.rel_round <= cut], frame[frame.rel_round > cut], [float(x) for x in rounds[rounds > cut]]


def test_single_tail_raw_scales_and_fusion_match_v2_bitwise(monkeypatch) -> None:
    train = _matches()
    valid = _matches(12).assign(match_id=lambda x: x.match_id + 1000, pair_id=lambda x: "v" + x.pair_id)
    train = add_view_group_columns(train)
    tail_train, tail, rounds = _cal_split(train)
    fit = dict(views=("L3c", "L1c"), family_weights={"lin_reg": .55, "cls_bin": .45},
               decay=.992, si_pow=.5, use_tanh=True, zpen_gamma=.3, seed=42,
               n_jobs=1, group_workers=1, resource_mode="eco")
    fitted = v2_engine.fit_v2_bundle(train, ["f1", "f2"], fit_ref_scales=True, **fit)
    cal_model = v2_engine.fit_v2_bundle(
        tail_train, ["f1", "f2"], ref_round=float(tail_train.rel_round.max()) + 1,
        zpen_gamma=0.0, fit_ref_scales=False, **{k: v for k, v in fit.items() if k != "zpen_gamma"},
    )
    tail_raw = _raw_for_bundle(cal_model, tail)
    scales = compute_ref_scales_from_duals(tail, tail_raw, fit["views"], fit["family_weights"], rounds)
    assert "L3c|lin_reg" in scales["view_family_sd"]
    for key in ("view_family_sd", "zpen_grp_sd", "zpen_sd"):
        assert scales[key] == fitted["ref_scales"][key]
    assert scales["cal_rows"] == len(tail) and scales["scale_basis"] == "raw_dual_oos"

    raw_valid = _raw_for_bundle(fitted, valid)
    combined = combine_view_family_duals(valid, raw_valid, fit["views"], fit["family_weights"],
                                         fitted["ref_scales"], zpen_gamma=.3)
    np.testing.assert_array_equal(combined, v2_engine.predict_v2_bundle(fitted, valid))


def test_raw_oof_store_replay_zero_fit_and_recipe_changes_match_full_fusion(monkeypatch, tmp_path) -> None:
    train = _matches()
    valid = _matches(12).assign(match_id=lambda x: x.match_id + 1000, pair_id=lambda x: "v" + x.pair_id)
    spec = _small_spec(monkeypatch)
    bundle = v2_engine.fit_v2_spec_bundle(train, spec, fit_ref_scales=True,
                                          n_jobs=1, group_workers=1, resource_mode="eco")
    expected = v2_engine.predict_v2_spec_bundle(bundle, valid)
    cal_models, cal_raws, valid_raws = [], [], []
    cal_frames = []
    tail_rounds = []
    for comp in bundle["components"]:
        original = comp["bundle"]
        head, tail, rounds = _cal_split(train)
        recipe = {"lin_reg": .55, "cls_bin": .45} if comp["name"] == "component_a" else {"lin_reg": .35, "cls_bin": .65}
        cal_model = v2_engine.fit_v2_bundle(
            head, ["f1", "f2"], views=spec.views, family_weights=recipe,
            decay=.992 if comp["name"] == "component_a" else .988, si_pow=.5, use_tanh=True,
            zpen_gamma=0.0, seed=42 if comp["name"] == "component_a" else 2024,
            n_jobs=1, group_workers=1, resource_mode="eco", ref_round=float(head.rel_round.max()) + 1,
            fit_ref_scales=False,
        )
        cal_models.append(cal_model)
        cal_raws.append(_raw_for_bundle(cal_model, tail))
        valid_raws.append(_raw_for_bundle(original, valid))
        cal_frames.append(tail.reset_index(drop=True))
        tail_rounds = rounds

    # 子包的 tail 行集合相同，资产只保存一份候选表及各子包的 raw 列。
    components = []
    for comp in bundle["components"]:
        source = comp["bundle"]
        components.append({"name": comp["name"], "weight": comp["weight"],
                           "family_weights": source["family_weights"], "views": source["views"],
                           "zpen_gamma": source["zpen_gamma"], "mkt_zcal": source["mkt_zcal"]})
    store = RawOOFStore(tmp_path / "raw_oof")
    store.save_window_raw("synthetic", "w1", valid, valid_raws, cal_frames[0], cal_raws,
                          {"components": components, "views": list(spec.views), "cal_rounds": tail_rounds,
                           "data_snapshot_sha": "data", "protocol_sha": "protocol", "train_cutoff_utc": "2024-12-31T00:00:00Z", "fit_count": 4})
    loaded = store.load_window_raw("synthetic", "w1")
    assert store.list_windows("synthetic") == ["w1"]
    real_fit = v2_engine.fit_v2_bundle
    monkeypatch.setattr(v2_engine, "fit_v2_bundle", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("重放不得拟合")))
    replay = store.replay_window_score("synthetic", "w1")
    np.testing.assert_array_equal(replay, expected)
    replay_df, stats = store.replay_model_oof("synthetic")
    assert stats == {"fit_count": 0, "windows_replayed": 1}
    np.testing.assert_array_equal(replay_df.score.to_numpy(), expected)
    assert str(loaded["valid_raw"].filter(like="comp__").dtypes.iloc[0]) == "float64"

    # 新权重、删族、改 gamma 与子包权重均重新从 cal tail 估标尺。
    new_family_weights = {"lin_reg": .8}
    changed = store.replay_model_oof("synthetic", family_weights=new_family_weights,
                                     families=("lin_reg",), zpen_gamma=.55,
                                     component_weights={"component_a": .25, "component_b": .75})
    replay_changed, changed_stats = changed
    assert changed_stats["fit_count"] == 0
    # 用相同保存的模型 raw 输出，独立按新配方重算尺度并核对最终融合。
    expected_parts = []
    for index, name in enumerate(("component_a", "component_b")):
        cal_duals = {("L3c", "lin_reg"): cal_raws[index][("L3c", "lin_reg")],
                     ("L1c", "lin_reg"): cal_raws[index][("L1c", "lin_reg")]}
        valid_duals = {key: value for key, value in valid_raws[index].items() if key[1] == "lin_reg"}
        scales = compute_ref_scales_from_duals(cal_frames[index], cal_duals, spec.views, new_family_weights, tail_rounds)
        actual_part = combine_view_family_duals(valid, valid_duals, spec.views, new_family_weights, scales, .55)
        expected_parts.append((.25 if index == 0 else .75, actual_part))
    changed_expected = combine_spec_component_scores(expected_parts)
    np.testing.assert_allclose(replay_changed.score.to_numpy(), changed_expected, rtol=0, atol=1e-12)

    # 完整重训同一新配方作对照；只改变融合权重时，各模型族 raw 仍来自对应相同训练数据。
    monkeypatch.setattr(v2_engine, "fit_v2_bundle", real_fit)
    recipes = {
        "component_a": {"family_weights": new_family_weights, "decay": .992},
        "component_b": {"family_weights": new_family_weights, "decay": .988},
    }
    monkeypatch.setattr(v2_engine, "get_component_recipe", lambda name: recipes[name])
    changed_spec = SimpleNamespace(**{**vars(spec), "components": (("component_a", .25), ("component_b", .75)), "zpen_gamma": .55})
    retrained = v2_engine.fit_v2_spec_bundle(train, changed_spec, fit_ref_scales=True,
                                              n_jobs=1, group_workers=1, resource_mode="eco")
    retrained_score = v2_engine.predict_v2_spec_bundle(retrained, valid)
    np.testing.assert_allclose(replay_changed.score.to_numpy(), retrained_score, rtol=0, atol=1e-12)
    assert any(retrained["components"][i]["bundle"]["ref_scales"]["zpen_sd"] !=
               bundle["components"][i]["bundle"]["ref_scales"]["zpen_sd"] for i in range(2))


def test_replayed_candidates_keep_three_pool_selection_and_settlement() -> None:
    frame = _matches(20)
    frame["score"] = np.linspace(-1, 1, len(frame))
    frame["is_star"] = 0
    frame["alt_y_win"] = frame["y_win"]
    frame["alt_y_unb"] = frame["y_unb"]
    frame["alt_y_push"] = 0
    frame["alt_unit"] = frame["unit"]
    threshold = .1
    main = apply_execution_policy(filter_pool(frame, "Real_Executable"), min_hk=.76, mode="orig_main")
    alt = apply_execution_policy(filter_pool(frame, "Real_Executable"), min_hk=.76, mode="real_alt_quote")
    alt = alt[alt.quote_basis.eq("real_alt")]
    theory = apply_execution_policy(filter_pool(frame, "Real_Asian"), min_hk=.76, mode="theoretical_shift")
    pools = {"real_main": main, "real_alt_quote": alt, "theoretical_shift": theory}
    for candidates in pools.values():
        selected = (candidates[candidates.score >= threshold]
                    .sort_values("score", ascending=False, kind="stable").drop_duplicates("match_id"))
        assert selected.match_id.is_unique
        result = settlement_breakdown(selected)
        assert result["n"] == len(selected)
        assert list(selected.score) == sorted(selected.score, reverse=True)
