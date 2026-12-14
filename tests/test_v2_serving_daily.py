import pickle
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from core import picks_common
from model.configs import get_spec
from model.core import v2_engine
from model.pipelines import backtest, predict, train
V24_FW: dict[str, float] = {
    "lin_reg": 0.15, "cls_bt": 0.20, "krr_nys": 0.20,
    "lgb_reg": 0.20, "xgb_reg": 0.10, "lgb_cls": 0.15,
}


def _tiny_frame(matches=45):
    """构造 UTC 时间合法的合成盘口样本，供小型训练与截止测试复用。"""
    rows = []
    for i in range(matches):
        for side, sign in (("home", 1.0), ("away", -1.0)):
            rows.append({
                "pair_id": f"p{i}", "match_id": f"m{i}", "mcat": "goal", "kind": "total",
                "is_half": 0, "side_tag": side, "f1": sign * (i + 1) / matches,
                "unit": sign * (i % 3 - 1) * 0.4, "y_win": int(sign * (i % 3 - 1) > 0),
                "y_unb": int(i % 2), "y_push": 0, "rel_round": i // 3 + 1,
                "kickoff_utc": (pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(days=i)).isoformat(),
            })
    return pd.DataFrame(rows)


def _tiny_spec(spec):
    return replace(spec, feature_set="UNIT", views=("L1c",), family_weights={"lin_reg": 1.0},
                   seeds=(42,), components=(), zpen_gamma=0.0)


def test_fixed_reference_scale_is_batch_invariant():
    df = _tiny_frame()
    bundle = v2_engine.fit_v2_bundle(
        df, ["f1"], views=("L1c",), family_weights={"lin_reg": 1.0},
        use_tanh=False, zpen_gamma=0.30, fit_ref_scales=True,
    )
    assert bundle["ref_scales"]["view_family_sd"]
    assert bundle["ref_scales"]["zpen_grp_sd"]
    alone = v2_engine.predict_v2_bundle(bundle, df.iloc[:2].reset_index(drop=True))
    batch = v2_engine.predict_v2_bundle(bundle, df.reset_index(drop=True))[:2]
    np.testing.assert_allclose(alone, batch, rtol=0.0, atol=1e-12)


def test_native_tree_cache_models_serialize_and_serve(tmp_path):
    """ctx_cache 原生 Dataset/DMatrix 训练结果可打包并由 serving 推理。"""
    from model.core.serving import V2ResidentPredictor, save_v2_model_package

    train_df = _tiny_frame(50).drop(columns=["kickoff_utc"])
    cache = {}
    kwargs = dict(
        views=("L1c",), family_weights={"lgb_reg": 1.0, "xgb_reg": 1.0, "lgb_cls": 1.0},
        use_tanh=False, zpen_gamma=0.0, ctx_cache=cache, n_jobs=1, group_workers=1,
        tree_backend="native", native_bin_cache=True,
    )
    bundle = v2_engine.fit_v2_bundle(train_df, ["f1"], decay=0.988, **kwargs)
    native_ids = {key: id(value) for key, value in cache["tree_data"].items()}
    bundle = v2_engine.fit_v2_bundle(train_df, ["f1"], decay=0.95, **kwargs)
    assert len(cache["tree_data"]) == 3
    assert native_ids == {key: id(value) for key, value in cache["tree_data"].items()}
    package = tmp_path / "native-model.joblib"
    save_v2_model_package(bundle, {"cutoff_round": None}, package)
    predictor = V2ResidentPredictor(package)
    scores, stats = predictor.predict_batch(_tiny_frame(3).drop(columns=["kickoff_utc"]))
    assert scores.shape == (6,) and np.isfinite(scores).all()
    assert stats["n_rows"] == 6


def test_clean_specs_train_and_weighted_fusion(monkeypatch):
    v23, v24 = get_spec("v23_early_clean"), get_spec("v24_early_clean")
    assert v23.feature_set == "V2_1_EARLY_CLEAN"
    assert v23.components == (("v2.1-early-btri", 0.6), ("v2.2-tree-heavy", 0.4))
    assert v24.feature_set == "V2_4_EARLY_CLEAN" and v24.family_weights == V24_FW
    monkeypatch.setattr(v2_engine, "get_feature_set", lambda name: (["f1"], None))
    for registered in (v23, v24):
        bundle = v2_engine.fit_v2_spec_bundle(_tiny_frame(), _tiny_spec(registered), fit_ref_scales=False)
        score = v2_engine.predict_v2_spec_bundle(bundle, _tiny_frame(2))
        assert score.shape == (4,) and np.isfinite(score).all()


def test_v23_components_train_with_distinct_recipes(monkeypatch):
    spec = get_spec("v23_early_clean")
    monkeypatch.setattr(v2_engine, "get_feature_set", lambda name: (["f1"], None))
    trained = []

    def record_fit(df, feature_cols, **kwargs):
        trained.append((kwargs["family_weights"], kwargs["decay"]))
        return {"family_weights": kwargs["family_weights"], "decay": kwargs["decay"]}

    monkeypatch.setattr(v2_engine, "fit_v2_bundle", record_fit)
    package = v2_engine.fit_v2_spec_bundle(_tiny_frame(2), spec)
    baseline = {"lin_reg": 0.25, "cls_bin": 0.25, "lgb_reg": 0.20, "xgb_reg": 0.15, "lgb_cls": 0.15}
    tree_heavy = {"lin_reg": 0.20, "cls_bin": 0.20, "lgb_reg": 0.25, "xgb_reg": 0.15, "lgb_cls": 0.20}
    assert trained == [(baseline, 0.988), (tree_heavy, 0.995)]
    assert package["components"][0]["bundle"]["family_weights"] != package["components"][1]["bundle"]["family_weights"]
    assert package["components"][0]["bundle"]["decay"] != package["components"][1]["bundle"]["decay"]


def test_train_parquet_saves_and_reads_v2_bundle(tmp_path, monkeypatch):
    spec = _tiny_spec(get_spec("v24_early_clean"))
    monkeypatch.setattr(train, "get_spec", lambda _: spec)
    monkeypatch.setattr(v2_engine, "get_feature_set", lambda name: (["f1"], None))
    monkeypatch.setattr(train, "get_feature_set", lambda name: (["f1"], None))
    source, target = tmp_path / "tiny.parquet", tmp_path / "weights.joblib"
    _tiny_frame().to_parquet(source, index=False)
    saved = train.run_train(spec.name, source, target, fit_ref_scales=False)
    from model.core.serving import load_v2_model_package

    package = load_v2_model_package(saved)
    assert package["meta"]["config_name"] == spec.name
    assert package["meta"]["feature_set"] == spec.feature_set
    assert package["meta"]["recipe_hash"] == spec.recipe_hash
    assert package["bundle"]["components"]


def test_train_serve_predict_v2_packages_end_to_end(tmp_path, monkeypatch):
    """V2 训练产物直接作为 serving/predict 输入，覆盖融合包与单包合同。"""
    from model.core.serving import V2ResidentPredictor, load_v2_model_package
    from model.core.v2_engine import predict_v2_spec_bundle

    specs = {name: _tiny_spec(get_spec(name)) for name in ("v23_early_clean", "v24_early_clean")}
    specs["v23_early_clean"] = replace(specs["v23_early_clean"], components=get_spec("v23_early_clean").components)
    monkeypatch.setattr(train, "get_spec", lambda name: specs[name])
    monkeypatch.setattr(predict, "get_spec", lambda name: specs[name])
    monkeypatch.setattr(v2_engine, "get_feature_set", lambda name: (["f1"], None))
    monkeypatch.setattr(train, "get_feature_set", lambda name: (["f1"], None))

    def small_fit(frame, *, seed, fit_ref_scales=False):
        return v2_engine.fit_v2_bundle(
            frame, ["f1"], views=("L1c",), family_weights={"lin_reg": 1.0},
            use_tanh=False, zpen_gamma=0.0, seed=seed, fit_ref_scales=fit_ref_scales,
        )

    def fit_for_contract(frame, spec, fit_ref_scales=True, **kwargs):
        if spec.name == "v23_early_clean":
            return {
                "engine": "v2", "spec_name": spec.name,
                "components": [
                    {"name": name, "weight": weight, "bundle": small_fit(frame, seed=seed)}
                    for (name, weight), seed in zip(spec.components, (42, 2024))
                ],
                "train_max_rel_round": float(frame["rel_round"].max()),
                "train_max_kickoff_utc": str(frame["kickoff_utc"].max()),
            }
        return v2_engine.fit_v2_spec_bundle(frame, spec, fit_ref_scales=False)

    monkeypatch.setattr(train, "fit_v2_spec_bundle", fit_for_contract)
    source = tmp_path / "train.parquet"
    _tiny_frame(45).to_parquet(source, index=False)
    outputs = {}
    for name in ("v23_early_clean", "v24_early_clean"):
        target = tmp_path / f"{name}.joblib"
        outputs[name] = train.run_train(name, source, target, fit_ref_scales=False, run_id=f"run-{name}")
        package = load_v2_model_package(outputs[name])
        assert package["meta"]["run_id"] == f"run-{name}"
        assert package["meta"]["canonical_id"] == specs[name].canonical_id
        if name == "v23_early_clean":
            assert [item["weight"] for item in package["bundle"]["components"]] == [0.6, 0.4]

        candidates = _tiny_frame(4)
        candidates["kickoff_utc"] = [
            (pd.Timestamp("2026-04-01", tz="UTC") + pd.Timedelta(days=i)).isoformat()
            for i in range(len(candidates))
        ]
        expected = predict_v2_spec_bundle(package["bundle"], candidates)
        served, _ = V2ResidentPredictor(outputs[name]).predict_batch(candidates)
        np.testing.assert_allclose(served, expected, rtol=0.0, atol=1e-12)
        candidate_path = tmp_path / f"{name}-candidates.parquet"
        candidates.to_parquet(candidate_path, index=False)
        picks = predict.run_predict(name, candidate_path, outputs[name], pool_name="All", top_k=20)
        expected_by_row = dict(zip(zip(candidates["match_id"], candidates["side_tag"]), expected))
        np.testing.assert_allclose(
            picks["score"].to_numpy(),
            [expected_by_row[key] for key in zip(picks["match_id"], picks["side_tag"])],
            rtol=0.0,
            atol=1e-12,
        )


def test_backtest_uses_v2_season_protocol_and_rejects_retired_v1(monkeypatch, tmp_path):
    """V2 按赛季路由 2026-27，V1 配方保持退役状态。"""
    with pytest.raises(ValueError, match="V1 配方.*已退役"):
        get_spec("btri_v3")
    v2_spec = _tiny_spec(get_spec("v24_early_clean"))
    monkeypatch.setattr(backtest, "get_spec", lambda name: v2_spec)
    monkeypatch.setattr(backtest, "ensure_model_capability", lambda name: None)
    observed = []

    def fit_v2(frame, spec):
        observed.append(("v2", tuple(sorted(frame["season"].unique()))))
        return {}

    monkeypatch.setattr(backtest, "fit_v2_spec_bundle", fit_v2)
    monkeypatch.setattr(backtest, "predict_v2_spec_bundle", lambda bundle, frame: np.zeros(len(frame)))
    monkeypatch.setattr(backtest, "apply_execution_policy", lambda frame, **_: frame)
    monkeypatch.setattr(backtest, "filter_pool", lambda frame, _pool: frame)
    monkeypatch.setattr(backtest, "evaluate_scores", lambda frame, score_col: {"n_rows": len(frame), "n_matches": 0})
    monkeypatch.setattr(backtest, "format_eval_summary", lambda name, ev: "ok")
    rows = []
    for season, rounds in (("2025-26", (3, 4)), ("2026-27", (3, 4))):
        for i, rr in enumerate(rounds):
            rows.append({"season": season, "rel_round": rr, "match_id": f"{season}-{i}",
                         "is_star": 0, "kind": "total", "mcat": "goal", "is_half": 0,
                         "hk_odds": 0.9, "kickoff_utc": "2026-10-01T12:00:00Z"})
    frame = pd.DataFrame(rows)
    path = tmp_path / "v2-fixture.parquet"
    monkeypatch.setattr(backtest, "dataset_path", lambda _: path)
    monkeypatch.setattr(pd, "read_parquet", lambda _: frame)
    result = backtest.run_walk_forward("v2", split="holdout")
    assert set(result["season"]) == {"2026-27"}
    assert observed == [("v2", ("2025-26",))]



def test_predict_rejects_prototype_and_dependency_files_are_complete(tmp_path):
    """CLI 拦截研究原型，并确认运行依赖清单包含新导出与 Parquet 依赖。"""
    import pytest
    from model.pipelines.predict import main

    import sys
    old_argv = sys.argv
    try:
        sys.argv = ["predict", "--config", "dist_challenger"]
        with pytest.raises(SystemExit) as exc:
            main()
    finally:
        sys.argv = old_argv
    assert exc.value.code == 2
    root = Path(__file__).resolve().parents[1]
    assert "pyarrow>=14.0.0" in (root / "requirements.txt").read_text(encoding="utf-8")
    assert "tabulate>=0.9.0" in (root / "requirements.txt").read_text(encoding="utf-8")
    assert (root / "requirements.lock.txt").stat().st_size > 0


def test_predict_daily_uses_shared_snapshot_tools():
    from model.pipelines import predict_daily

    for name in ("parse_utc", "load_prematch_snapshots", "_match_snapshot",
                 "build_prematch_lines", "closing_lines_from_row"):
        assert getattr(predict_daily, name) is getattr(picks_common, name)
    assert predict_daily.sales_day_window is picks_common.sales_window
    from model.features import v2_schedule_reader
    assert predict_daily.discover_sales_day_matches is v2_schedule_reader.discover_sales_day_matches
    assert "model.features.v3_builder" not in __import__("inspect").getsource(predict_daily)


def test_v25_three_daily_tiers_and_explanation_fields():
    """覆盖当前 V3.4 双轨部署阈值、每场一单三档和消融解释卡字段。"""
    from model.registry import deployment

    active = deployment.load_active_deployment(ROOT)
    assert active["prod"] == "big5.closing_proxy_early.multi.v34_clean-v3.4.0"
    assert active["prod_live"] == "big5.closing_proxy_live.multi.v34_clean-v3.4.0"
    assert active["shadow"] is None
    assert active["thresholds"] == {"reference": 1.6, "regular": 1.82, "high_confidence": 2.0, "super_signal": 2.2}
    assert deployment.get_active_thresholds(active, track="early")["regular"] == 1.85
    assert deployment.get_active_thresholds(active, track="live")["regular"] == 1.82
    scored = pd.DataFrame({
        "match_id": ["m1", "m2", "m3", "m4", "m5"],
        "pair_id": list("abcde"),
        "score": [1.85, 1.65, 1.55, 2.4, 1.2],
    })
    core, ref, watch = picks_common.split_daily_tiers(scored, thresholds=active["thresholds"])
    assert core["match_id"].tolist() == ["m4", "m1"]
    assert core["stake_units"].tolist() == [1.0, 1.0]
    assert ref["match_id"].tolist() == ["m2"]
    assert ref["stake_units"].tolist() == [0.5]
    assert watch["match_id"].tolist() == ["m3", "m5"]
    assert watch["stake_units"].tolist() == [0.0, 0.0]
    assert ref["decision_type"].tolist() == ["reference_pick"]
    card = picks_common.build_match_explanation_card({
        "score": 1.6, "signal_tier": "稳健参考", "water_side_tag": "低水侧", "opp_hk_odds": 1.0,
        "water_delta": 1.33, "water_share_pct": 56, "non_water_score": 1.036,
        "non_water_top_reasons": [{"feature": "xg_edge_all", "contribution": 0.22}],
        "shift_hint": "理论参考，请核对实盘真实报价",
    })
    text = " ".join(card["main_reasons"])
    assert "水位位置：低水侧" in text and "水位特征组贡献 +1.330" in text
    assert "预期进球实力差" in text and "理论参考，请核对实盘真实报价" in text
    html = picks_common.render_daily_report_html("日报", core, watch, reference_df=ref)
    assert "重心精选（全仓）" in html and "稳健参考（半仓/参考）" in html and "每日焦点观察（不计正式战绩）" in html


def test_shift_072_hint_uses_safe_market_estimate():
    row = {"line": 2.5, "hk_odds": 1.8, "mcat": "goal", "kind": "total", "side_tag": "over"}
    hint = picks_common.format_shift_072_hint(row, min_hk=0.72)
    assert "理论参考，请核对实盘真实报价" in hint
    assert "盘口 2.25" in hint
    assert picks_common.format_shift_072_hint(row, min_hk=1.1) == ""


def test_peer_bookmaker_quotes_match_market_and_side(tmp_path):
    """仅按上榜比赛、玩法和方向读取皇冠/平博的真实报价。"""
    import json
    import sqlite3
    from model.pipelines.predict_daily import attach_peer_bookmaker_quotes

    db_path = tmp_path / "odds.sqlite"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE fixture_odds_multi (fixture_id INTEGER, bookmaker TEXT, odds_json TEXT)")
        records = {
            "corner_line": {"closing": {"line": 9.5, "over": 1.88, "under": 1.96}},
            "asian_handicap": {"closing": {"line": -0.5, "home": 1.91, "away": 1.99}},
            "goal_line": {"opening": {"line": 2.5, "over": 1.82, "under": 2.02}},
        }
        for bookmaker, dec_offset in (("crown", 0), ("pinnacle", 0.02)):
            for fixture_id in (1, 2, 3):
                market = list(records)[fixture_id - 1]
                data = json.loads(json.dumps({market: records[market]}))
                price_key = "closing" if "closing" in data[market] else "opening"
                for direction in ("over", "under", "home", "away"):
                    if direction in data[market][price_key]:
                        data[market][price_key][direction] += dec_offset
                conn.execute("INSERT INTO fixture_odds_multi VALUES (?, ?, ?)", (fixture_id, bookmaker, json.dumps(data)))
    shown = pd.DataFrame([
        {"fixture_id": 1, "market_key": "corner_line", "side_tag": "over", "option": "大"},
        {"fixture_id": 2, "market_key": "asian_handicap", "side_tag": "away", "option": "客"},
        {"fixture_id": 3, "market_key": "goal_line", "side_tag": "under", "option": "小"},
        {"fixture_id": 4, "market_key": "card_line", "side_tag": "over", "option": "大", "hk_odds": 9.9},
    ])

    quoted = attach_peer_bookmaker_quotes(shown, db_path).set_index("fixture_id")
    assert quoted.loc[1, "crown_line"] == 9.5 and quoted.loc[1, "crown_hk"] == 0.88
    assert quoted.loc[2, "pinnacle_line"] == 0.5 and quoted.loc[2, "pinnacle_hk"] == 1.01
    assert quoted.loc[3, "crown_line"] == 2.5 and quoted.loc[3, "crown_hk"] == 1.02
    assert quoted.loc[4, "crown_line"] is None and quoted.loc[4, "crown_hk"] is None
    assert quoted.loc[4, "crown_quote_text"] == "待联网速查"
    assert "9.9" not in quoted.loc[4, "crown_quote_text"]


def test_explanation_card_shows_peer_quotes_and_breakeven():
    row = {
        "score": 1.8, "market_key": "corner_line", "crown_quote_text": "大 9.5 @ 0.88",
        "pinnacle_quote_text": "大 9.5 @ 0.90",
    }
    reasons = " ".join(picks_common.build_match_explanation_card(row)["main_reasons"])
    assert "皇冠/平博核价：皇冠 大 9.5 @ 0.88｜平博 大 9.5 @ 0.90" in reasons
    assert "保本底线(EXP-P7-04参考)：原盘≥0.50｜退0.25档≥0.42｜退半档≥0.35" in reasons


def test_quote_check_log_is_idempotent_and_preserves_manual_fields(tmp_path):
    """台账重复运行更新系统报价，但保留实盘手填内容并写入 UTF-8 BOM。"""
    from model.pipelines.predict_daily import append_quote_check_log

    log_path = tmp_path / "daily" / "crown_quote_log.csv"
    row = {
        "fixture_id": 77, "market_key": "corner_line", "side_tag": "over", "kickoff_bj": "12-01 20:00",
        "league": "英超", "matchup": "甲 vs 乙", "market": "全场角球", "option": "大", "line": 9.5,
        "hk_odds": 0.82, "score": 1.8, "crown_line": 9.5, "crown_hk": 0.88,
        "pinnacle_line": 9.5, "pinnacle_hk": 0.9, "breakeven_hint": "保本参考",
    }
    append_quote_check_log(pd.DataFrame([row]), target_day="2026-12-01", log_path=log_path)
    assert log_path.read_bytes().startswith(b"\xef\xbb\xbf")
    table = pd.read_csv(log_path, encoding="utf-8-sig", dtype=str).fillna("")
    table.loc[0, ["实盘手填平台", "实盘手填盘口", "实盘手填港水", "赛果结算"]] = ["平台 A", "9.75", "0.91", "赢"]
    table.to_csv(log_path, index=False, encoding="utf-8-sig")
    row["crown_hk"] = 0.93
    append_quote_check_log(pd.DataFrame([row, row]), target_day="2026-12-01", log_path=log_path)
    final = pd.read_csv(log_path, encoding="utf-8-sig", dtype=str).fillna("")
    assert len(final) == 1
    assert final.loc[0, "皇冠港水"] == "0.93"
    assert final.loc[0, ["实盘手填平台", "实盘手填盘口", "实盘手填港水", "赛果结算"]].tolist() == ["平台 A", "9.75", "0.91", "赢"]


def test_oddspapi_skips_non_corner_picks_without_network(monkeypatch, tmp_path):
    import uuid
    from ingest.oddspapi_quotes import fetch_oddspapi_quotes_for_picks

    monkeypatch.setenv("ODDSPAPI_API_KEY", uuid.uuid4().hex)
    called = []
    result = fetch_oddspapi_quotes_for_picks(
        pd.DataFrame([{"fixture_id": 1, "market_key": "asian_handicap"}]),
        tmp_path / "odds.sqlite", http_get=lambda *args, **kwargs: called.append(args),
    )
    assert result["skipped_reason"] == "no_corner_or_card_picks"
    assert called == []


def test_oddspapi_filters_srl_matches_and_merges_markets(monkeypatch, tmp_path):
    import json
    import sqlite3
    import uuid
    from ingest.oddspapi_quotes import fetch_oddspapi_quotes_for_picks

    monkeypatch.setenv("ODDSPAPI_API_KEY", uuid.uuid4().hex)
    market_map = tmp_path / "markets.json"
    market_map.write_text(json.dumps({"m1o": {"market_key": "corner_line", "line": 9.5,
        "outcomes": {"m1o": "over", "m1u": "under"}}}), encoding="utf-8")
    db_path = tmp_path / "odds.sqlite"
    original = {"1x2": {"closing": {"home": 2.0, "draw": 3.0, "away": 4.0}},
                "asian_handicap": {"opening": {"line": -0.5, "home": 1.9, "away": 2.0}}}
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE fixture_odds_multi (fixture_id INTEGER, bookmaker TEXT, bookmaker_name TEXT, odds_json TEXT, fetched_at TEXT, PRIMARY KEY(fixture_id,bookmaker))")
        for bookmaker in ("singbet", "pinnacle"):
            conn.execute("INSERT INTO fixture_odds_multi VALUES (?,?,?,?,?)", (7, bookmaker, bookmaker, json.dumps(original), "old"))
    kickoff = "2026-12-01T18:00:00Z"
    fixtures = [
        {"fixtureId": "virtual", "tournamentSlug": "premier-league-srl", "participant1Name": "Alpha", "participant2Name": "Beta", "startTime": kickoff},
        {"fixtureId": "real", "tournamentSlug": "premier-league", "participant1Name": "Alpha", "participant2Name": "Beta", "startTime": kickoff},
    ]
    odds = {"bookmakerOdds": {
        "singbet": {"markets": {
            "m1o": {"marketActive": True, "outcomes": {
                "m1o": {"players": {"0": {"active": True, "price": 1.91, "mainLine": True}}},
                "m1u": {"players": {"0": {"active": True, "price": 1.99, "mainLine": True}}},
            }}
        }},
        "pinnacle": {"markets": {
            "m1o": {"marketActive": True, "outcomes": {
                "m1o": {"players": {"0": {"active": True, "price": 1.92, "mainLine": True}}},
                "m1u": {"players": {"0": {"active": True, "price": 1.98, "mainLine": True}}},
            }}
        }},
    }}
    calls = []
    class Response:
        def __init__(self, payload): self.payload = payload
        def raise_for_status(self): pass
        def json(self): return self.payload
    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        return Response(fixtures if url.endswith("/fixtures") else odds)
    result = fetch_oddspapi_quotes_for_picks(pd.DataFrame([{
        "fixture_id": 7, "market_key": "corner_line", "kickoff_utc": kickoff,
        "home": "Alpha", "away": "Beta", "league": "英超",
    }]), db_path, market_map_path=market_map, min_interval=0, http_get=fake_get)
    assert len(calls) == 2 and calls[1][1]["params"]["fixtureId"] == "real"
    assert result["fetched"] == 1 and result["updated"] == 2
    with sqlite3.connect(db_path) as conn:
        stored = {bookmaker: json.loads(data) for bookmaker, data in conn.execute(
            "SELECT bookmaker, odds_json FROM fixture_odds_multi WHERE fixture_id=7")}
    for bookmaker in ("singbet", "pinnacle"):
        assert stored[bookmaker]["1x2"] == original["1x2"]
        assert stored[bookmaker]["asian_handicap"] == original["asian_handicap"]
        assert stored[bookmaker]["corner_line"]["closing"]["over"] > 1
        assert "opening" not in stored[bookmaker]["corner_line"]


def test_oddspapi_missing_key_and_network_errors_are_safe(monkeypatch, tmp_path):
    import pandas as pd
    import uuid
    import ingest.oddspapi_quotes as oddspapi_quotes
    from ingest.oddspapi_quotes import fetch_oddspapi_quotes_for_picks

    picks = pd.DataFrame([{"fixture_id": 2, "market_key": "corner_line", "kickoff_utc": "2026-12-01T18:00:00Z"}])
    monkeypatch.delenv("ODDSPAPI_API_KEY", raising=False)
    monkeypatch.setattr(oddspapi_quotes, "load_keys", lambda: None)
    assert fetch_oddspapi_quotes_for_picks(picks, tmp_path / "no-key.sqlite", http_get=lambda *a, **k: None)["skipped_reason"] == "missing_key"
    monkeypatch.setenv("ODDSPAPI_API_KEY", uuid.uuid4().hex)
    result = fetch_oddspapi_quotes_for_picks(picks, tmp_path / "network.sqlite", http_get=lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    assert result["fetched"] == 0 and result["errors"]


def test_peer_quote_away_line_and_same_line_alt_text(tmp_path):
    import json
    import sqlite3
    from model.pipelines.predict_daily import attach_peer_bookmaker_quotes

    db_path = tmp_path / "alts.sqlite"
    market = {"corner_asian": {"closing": {"line": 0.5, "home": 1.9, "away": 2.01},
        "alts": [{"line": 0.5, "home": 1.9, "away": 2.01}, {"line": -0.5, "home": 1.8, "away": 1.64}]}}
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE fixture_odds_multi (fixture_id INTEGER, bookmaker TEXT, odds_json TEXT)")
        conn.execute("INSERT INTO fixture_odds_multi VALUES (?,?,?)", (1, "crown", json.dumps(market)))
        conn.execute("INSERT INTO fixture_odds_multi VALUES (?,?,?)", (1, "pinnacle", json.dumps(market)))
    row = {"fixture_id": 1, "market_key": "corner_asian", "side_tag": "away", "option": "客", "cur_line": -0.5}
    quoted = attach_peer_bookmaker_quotes(pd.DataFrame([row]), db_path).iloc[0]
    assert quoted["crown_line"] == -0.5
    assert quoted["crown_quote_text"] == "客 -0.5 @ 1.01"

    total = {"corner_line": {"closing": {"line": 3.5, "over": 2.0, "under": 2.01},
        "alts": [{"line": 4.0, "over": 2.0, "under": 1.64}]}}
    with sqlite3.connect(db_path) as conn:
        for bookmaker in ("singbet", "pinnacle"):
            conn.execute("INSERT OR REPLACE INTO fixture_odds_multi VALUES (?,?,?)", (2, bookmaker, json.dumps(total)))
    same = attach_peer_bookmaker_quotes(pd.DataFrame([{"fixture_id": 2, "market_key": "corner_line", "side_tag": "under", "option": "小", "cur_line": 4.0}]), db_path).iloc[0]
    assert same["pinnacle_quote_text"] == "小 3.5 @ 1.01（同线 4 @ 0.64）"


def test_quote_check_log_four_statuses_preserve_manual_fields(tmp_path):
    from model.pipelines.predict_daily import append_quote_check_log

    path = tmp_path / "quotes.csv"
    rows = [
        {"fixture_id": 1, "market_key": "corner_line", "side_tag": "over", "crown_hk": .8, "pinnacle_hk": .9, "crown_quote_time_status": "已核验", "pinnacle_quote_time_status": "已核验"},
        {"fixture_id": 2, "market_key": "corner_line", "side_tag": "over", "crown_hk": .8, "crown_quote_time_status": "已核验"},
        {"fixture_id": 3, "market_key": "corner_line", "side_tag": "over", "pinnacle_hk": .9, "pinnacle_quote_time_status": "已核验"},
        {"fixture_id": 4, "market_key": "corner_line", "side_tag": "over"},
    ]
    append_quote_check_log(pd.DataFrame(rows), target_day="2026-12-01", log_path=path)
    from pandas import read_csv
    frame = read_csv(path, encoding="utf-8-sig", dtype=str).fillna("").sort_values("fixture_id")
    assert frame["核价状态"].tolist() == ["已核价", "部分核价(缺平博)", "部分核价(缺皇冠)", "待联网速查"]
    frame.loc[0, ["实盘手填平台", "实盘手填盘口", "实盘手填港水", "赛果结算"]] = ["手填", "9.5", "0.8", "赢"]
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    append_quote_check_log(pd.DataFrame([rows[0]]), target_day="2026-12-01", log_path=path)
    final = read_csv(path, encoding="utf-8-sig", dtype=str).fillna("")
    assert final.loc[0, ["实盘手填平台", "实盘手填盘口", "实盘手填港水", "赛果结算"]].tolist() == ["手填", "9.5", "0.8", "赢"]


def test_opposite_water_is_vectorized_before_match_dedup():
    from model.pipelines.predict_daily import add_opposite_water

    frame = add_opposite_water(pd.DataFrame({"pair_id": ["p1", "p1", "p2", "p2"], "hk_odds": [0.8, 1.0, 1.1, 0.9]}))
    np.testing.assert_allclose(frame["opp_hk_odds"], [1.0, 0.8, 0.9, 1.1])
    assert frame["water_side_tag"].tolist() == ["低水侧", "高水侧", "高水侧", "低水侧"]


def test_serving_rejects_exact_timestamp_at_training_boundary(tmp_path):
    """精确截止检查拒绝等于训练最大开球时间的候选场次。"""
    import pytest
    from model.core.serving import V2ResidentPredictor, save_v2_model_package

    package = tmp_path / "cutoff.joblib"
    save_v2_model_package({"weight": 1}, {"train_max_kickoff_utc": "2026-11-28T18:00:00Z"}, package)
    predictor = V2ResidentPredictor(package)
    with pytest.raises(ValueError, match="kickoff_utc <= train_max_kickoff_utc"):
        predictor.predict_batch(pd.DataFrame({"kickoff_utc": ["2026-11-28T18:00:00Z"]}))


def test_registry_long_ids_resolve_to_clean_specs():
    """训练/回测配置入口接受模型注册表独立早盘/临场长 ID，同时保留短名。"""
    assert get_spec("big5.closing_proxy_early.multi.v23_clean-v2.3.0").name == "v23_early_clean"
    assert get_spec("big5.closing_proxy_live.multi.v23_clean-v2.3.0").name == "v23_live_clean"
    assert get_spec("big5.closing_proxy_early.multi.v24_clean-v2.4.0").name == "v24_early_clean"
    assert get_spec("big5.closing_proxy_live.multi.v24_clean-v2.4.0").name == "v24_live_clean"
    assert get_spec("v23_early_clean").components == (("v2.1-early-btri", 0.6), ("v2.2-tree-heavy", 0.4))


def test_run_daily_v2_record_uses_temporary_db_and_exports_tables(tmp_path, monkeypatch):
    """record=True 使用调用方 SQLite，并将台账 CSV 放在显式日报目录。"""
    import sqlite3
    from datetime import date
    from types import SimpleNamespace

    from model.pipelines import predict_daily

    output_dir = tmp_path / "daily"
    db_path = tmp_path / "ledger.sqlite"
    monkeypatch.setattr(predict_daily, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(predict_daily, "load_active_deployment", lambda _: {
        "prod": "prod-model", "shadow": "shadow-model", "default_track": "early",
        "thresholds": {"regular": 2.1, "high_confidence": 2.2, "super_signal": 2.5},
    })
    monkeypatch.setattr(predict_daily, "get_spec", lambda _: SimpleNamespace(engine="v2", feature_set="test"))
    monkeypatch.setattr(predict_daily, "resolve_deployed_package", lambda role, active: {
        "meta": {"run_id": f"{role}-run"}, "path": tmp_path / f"{role}.joblib",
        "package_sha256": role,
    })

    class Predictor:
        def __init__(self):
            pass

        def predict_batch(self, frame, return_bundle=False):
            return np.full(len(frame), 2.3), {"elapsed_ms": 1.0}

    monkeypatch.setattr(predict_daily, "V2ResidentPredictor", Predictor)
    match = {"match_id": "m1", "kickoff_bj": "2026-11-30 20:00", "league": "英超", "matchup": "主队 vs 客队"}
    monkeypatch.setattr(predict_daily, "load_v2_history_state", lambda _: {})
    monkeypatch.setattr(predict_daily, "_discover_v2_sales_day_matches", lambda *_, **__: [match])
    monkeypatch.setattr(predict_daily, "evaluate_match_preflight_gate", lambda matches, **_: (matches, []))
    feature_rows = [{
        "match_id": "m1", "pair_id": "p1", "league": "英超", "matchup": "主队 vs 客队",
        "market": "全场进球", "market_key": "goal_line", "option": option, "kickoff_utc": "2026-11-30T12:00:00Z",
        "home_team": "主队", "away_team": "客队", "mcat": "goal", "kind": "total",
        "is_half": 0, "side_tag": side, "line": 2.5, "hk_odds": 0.9, "odds_source": "test",
    } for option, side in (("大", "over"), ("小", "under"))]
    monkeypatch.setattr(predict_daily, "build_v2_prematch_rows", lambda *_, **__: pd.DataFrame(feature_rows))
    monkeypatch.setattr(predict_daily, "get_feature_set", lambda _: ([], None))
    monkeypatch.setattr(predict_daily, "build_match_explanation_card", lambda row: {
        "match": row["matchup"], "signal_tier": "常规精选", "main_reasons": [], "risk_notes": [],
    })
    monkeypatch.setattr(predict_daily, "render_daily_report_html", lambda *_, **__: "<html></body>")

    predict_daily.run_daily_v2(
        date(2026, 11, 30), db_path=db_path, csv_out=output_dir / "daily.csv",
        html_out=output_dir / "daily.html", record=True,
    )

    with sqlite3.connect(db_path) as conn:
        counts = {table: conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                  for table in ("v2_forecasts", "v2_quotes", "v2_decisions", "v2_settlements")}
    assert counts["v2_forecasts"] == 4
    assert counts["v2_quotes"] == 2
    assert counts["v2_decisions"] == 2
    assert counts["v2_settlements"] == 0
    assert {path.name for path in (output_dir / "v2_tables").glob("*.csv")} == {
        "v2_forecasts.csv", "v2_quotes.csv", "v2_decisions.csv", "v2_settlements.csv",
    }
    assert (output_dir / "crown_quote_log.csv").is_file()
    assert not (tmp_path / "output" / "每日推荐" / "v2_tables").exists()
    assert not (tmp_path / "output" / "每日推荐" / "crown_quote_log.csv").exists()
    with sqlite3.connect(db_path) as conn:
        ids = conn.execute("SELECT forecast_id, role, side_tag FROM v2_forecasts").fetchall()
        assert len(ids) == 4 and len({row[0] for row in ids}) == 4
        assert {row[2] for row in ids} == {"over", "under"}


def test_monitor_keeps_cli_health_check_without_http_server():
    """monitor_v2 保留 CLI 健康检查并且不再包含本地 HTTP 服务。"""
    import inspect
    from model.pipelines import monitor_v2

    source = inspect.getsource(monitor_v2)
    assert "--check" in source
    assert "HTTPServer" not in source and "class _Handler" not in source


def test_deployment_resolver_uses_locked_package_and_rejects_tampering(tmp_path):
    """部署解析按锁定路径读取包，校验摘要与包内 canonical_id。"""
    import hashlib
    from model.core.serving import save_v2_model_package
    from model.registry import deployment

    canonical_id = "big5.closing_proxy_early.multi.v25_clean-v2.5.0"
    package_path = tmp_path / "model/artifacts/runs/run-1/model_package.joblib"
    save_v2_model_package({"engine": "v2"}, {"canonical_id": canonical_id, "run_id": "run-1"}, package_path)
    sha = hashlib.sha256(package_path.read_bytes()).hexdigest()
    active = {
        "prod": canonical_id,
        "packages": {"prod": {
            "canonical_id": canonical_id, "run_id": "run-1",
            "package_path": "model/artifacts/runs/run-1/model_package.joblib", "package_sha256": sha,
        }},
        "_project_root": str(tmp_path),
    }
    package = deployment.resolve_deployed_package("prod", active=active)
    assert package["meta"]["canonical_id"] == canonical_id
    assert package["meta"]["run_id"] == "run-1"
    package_path.write_bytes(package_path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        deployment.resolve_deployed_package("prod", active=active)

    # 旧格式只用于测试或临时指针时，才按 canonical_id 回退查找。
    legacy_path = tmp_path / "model/artifacts/runs/legacy/model_package.joblib"
    save_v2_model_package({"engine": "v2"}, {"canonical_id": canonical_id}, legacy_path)
    fallback = deployment.resolve_deployed_package(
        "prod", active={"prod": canonical_id, "_project_root": str(tmp_path)},
    )
    assert fallback["path"] == legacy_path


def test_deployment_resolver_allows_missing_optional_tracks():
    from model.registry import deployment

    active = {"prod": None, "shadow": None, "rollback_target": None}
    assert deployment.resolve_deployed_package("shadow", active=active) is None
    assert deployment.resolve_deployed_package("rollback_target", active=active) is None
    with pytest.raises(ValueError, match="prod"):
        deployment.resolve_deployed_package("prod", active=active)


def test_run_daily_v2_single_track_watchlist_does_not_block_formal_pick(tmp_path, monkeypatch):
    """单轨 V3 只记 prod；观察玩法从正式同场限单前移出。"""
    import json
    import sqlite3
    from datetime import date
    from types import SimpleNamespace
    from model.pipelines import predict_daily

    output_dir = tmp_path / "daily"
    db_path = tmp_path / "ledger.sqlite"
    active = {
        "prod": "prod-model", "shadow": None, "rollback_target": None,
        "feature_version": "v3", "pool": "all_20", "min_hk": 0.76,
        "watchlist_only_markets": ["全场让角", "半场主让角*"],
        "default_track": "early",
        "thresholds": {"reference": 1.6, "regular": 1.8, "high_confidence": 2.0, "super_signal": 2.2},
    }
    monkeypatch.setattr(predict_daily, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(predict_daily, "load_active_deployment", lambda _: active)
    monkeypatch.setattr(predict_daily, "get_spec", lambda _: SimpleNamespace(engine="v2", feature_set="test"))
    resolved = []
    monkeypatch.setattr(predict_daily, "resolve_deployed_package", lambda role, active: resolved.append(role) or {
        "meta": {"run_id": f"{role}-run"}, "path": tmp_path / f"{role}.joblib", "package_sha256": role,
    })

    class Predictor:
        def __init__(self):
            pass

        def predict_batch(self, frame, return_bundle=False):
            scores = frame["market"].map({"全场让角": 2.4, "全场进球": 2.3}).to_numpy()
            return scores, {"elapsed_ms": 1.0}

    monkeypatch.setattr(predict_daily, "V2ResidentPredictor", Predictor)
    match = {"match_id": "m1", "kickoff_bj": "2026-11-30 20:00", "league": "英超", "matchup": "主队 vs 客队"}
    monkeypatch.setattr(predict_daily, "load_v2_history_state", lambda _: {})
    monkeypatch.setattr(predict_daily, "_discover_v2_sales_day_matches", lambda *_, **__: [match])
    monkeypatch.setattr(predict_daily, "evaluate_match_preflight_gate", lambda matches, **_: (matches, []))
    feature_rows = []
    for market, pool_tag, key, kind, sides in (("全场让角", "Real_Asian", "corner_asian", "hcap", (("主", "home"), ("客", "away"))),
                                               ("全场进球", "Real_Asian", "goal_line", "total", (("大", "over"), ("小", "under")))):
        for option, side in sides:
            feature_rows.append({
                "match_id": "m1", "pair_id": key, "pool_tag": pool_tag, "league": "英超", "matchup": "主队 vs 客队",
                "market": market, "market_key": key, "option": option, "kickoff_utc": "2026-11-30T12:00:00Z",
                "home_team": "主队", "away_team": "客队", "mcat": "corner" if "角" in market else "goal",
                "kind": kind, "is_half": 0, "side_tag": side, "line": 2.5, "hk_odds": 0.9,
                "odds_source": "test",
            })
    observed_features = {}
    monkeypatch.setattr(predict_daily, "build_v2_prematch_rows", lambda *_, **kwargs: observed_features.update(kwargs) or pd.DataFrame(feature_rows))
    monkeypatch.setattr(predict_daily, "get_feature_set", lambda _: ([], None))
    monkeypatch.setattr(predict_daily, "build_match_explanation_card", lambda row: {
        "match": row["matchup"], "signal_tier": row.get("signal_tier", "常规精选"), "main_reasons": [], "risk_notes": [],
    })
    html_calls = {}
    monkeypatch.setattr(predict_daily, "render_daily_report_html", lambda *args, **kwargs: html_calls.update(kwargs) or "<html></body>")

    result = predict_daily.run_daily_v2(
        date(2026, 11, 30), db_path=db_path, csv_out=output_dir / "daily.csv",
        html_out=output_dir / "daily.html", record=True,
    )

    assert resolved == ["prod"]
    assert observed_features["feature_version"] == "v3"
    assert "全场进球" in set(result["market"])
    assert "全场让角" in set(result.loc[result["decision_type"] == "watchlist_only", "market"])
    assert "**影子模型**：无（单轨模式）" in (tmp_path / "output/每日推荐/v2_picks_2026-11-30.md").read_text(encoding="utf-8")
    assert "score_shadow" not in (tmp_path / "output/每日推荐/v2_picks_2026-11-30.md").read_text(encoding="utf-8")
    assert html_calls["shadow_df"] is None
    assert html_calls["meta"]["影子模型"] == "无（单轨模式）"
    with sqlite3.connect(db_path) as conn:
        roles = {row[0] for row in conn.execute("SELECT DISTINCT role FROM v2_forecasts")}
        counts = {table: conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                  for table in ("v2_forecasts", "v2_quotes", "v2_decisions", "v2_settlements")}
        decisions = conn.execute("SELECT decision_type, match_id FROM v2_decisions").fetchall()
    assert roles == {"prod"}
    assert counts["v2_forecasts"] == 4 and counts["v2_quotes"] == 4 and counts["v2_decisions"] == 2
    assert {row[0] for row in decisions} == {"official_pick", "watchlist_only"}
    assert all(row[1] == "m1" for row in decisions)
    assert ("全场让角", "全场进球") == tuple(result.sort_values("score", ascending=False).drop_duplicates("decision_type")["market"].tolist())


def test_schedule_reader_passes_as_of_and_filters_late_lineup_snapshots(tmp_path, monkeypatch):
    import sqlite3
    from datetime import date, datetime, timezone
    from model.features import v2_schedule_reader as reader

    db = tmp_path / "schedule.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE lineup_snapshots (id, source, league, fixture_id, kickoff_utc, collected_at, payload)")
        payload = '{"home_team":{"name":"A"},"away_team":{"name":"B"}}'
        conn.executemany("INSERT INTO lineup_snapshots VALUES (?,?,?,?,?,?,?)", [
            ("old", "PitchAPI", "英超", "m1", "2026-12-01T20:00:00Z", "2026-12-01T09:00:00Z", payload),
            ("future", "PitchAPI", "英超", "m1", "2026-12-01T20:00:00Z", "2026-12-01T11:00:00Z", payload),
        ])
    as_of = datetime(2026, 12, 1, 10, tzinfo=timezone.utc)
    with sqlite3.connect(db) as conn:
        snapshots = reader._load_lineup_snapshots(conn, as_of)
    assert [snapshot["id"] for snapshot in snapshots] == ["old"]

    observed = []
    monkeypatch.setattr(reader, "load_prematch_snapshots", lambda _conn, *, as_of_utc: observed.append(as_of_utc) or {})
    reader.discover_sales_day_matches(
        date(2026, 12, 1),
        {"odds_rows": [], "match_by_id": {}, "max_round_by_league": {}},
        db_path=db, as_of_utc=as_of,
    )
    assert observed == [as_of.isoformat()]


def test_empty_sales_day_returns_before_resolving_model_packages(tmp_path, monkeypatch, capsys):
    from datetime import date
    from types import SimpleNamespace
    from model.pipelines import predict_daily

    monkeypatch.setattr(predict_daily, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(predict_daily, "load_active_deployment", lambda _: {
        "prod": "prod", "shadow": "shadow", "default_track": "early",
    })
    monkeypatch.setattr(predict_daily, "get_spec", lambda _: SimpleNamespace(engine="v2", feature_set="test"))
    monkeypatch.setattr(predict_daily, "load_v2_history_state", lambda _: {})
    monkeypatch.setattr(predict_daily, "_discover_v2_sales_day_matches", lambda *_, **__: [])
    monkeypatch.setattr(predict_daily, "resolve_deployed_package", lambda *_args, **_kwargs: pytest.fail("空赛日不应解包"))
    result = predict_daily.run_daily_v2(date(2026, 11, 30), db_path=tmp_path / "none.sqlite")
    assert result.empty
    assert "未发现本地目标赛程" in capsys.readouterr().out


def test_daily_cli_rejects_retired_v1_and_pool_arguments(monkeypatch, capsys):
    import sys
    from model.pipelines import predict_daily

    for argv in (["predict_daily", "--engine", "v1"], ["predict_daily", "--pool", "PoolA_clean"]):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as exc:
            predict_daily.main()
        assert exc.value.code == 2
        assert capsys.readouterr().err


def test_prematch_snapshot_rejects_post_kickoff_and_rescheduled_match(tmp_path):
    """迁移自原 V1 快照契约：拒绝开球后快照、改期赛程不复用旧开球快照。"""
    import json
    import sqlite3
    from datetime import date
    from core import picks_common
    from model.features import v2_schedule_reader as reader

    db = tmp_path / "snap.sqlite3"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE odds_snapshots (id INTEGER PRIMARY KEY, source TEXT, league TEXT, season TEXT, "
        "fixture_id TEXT, kickoff_utc TEXT, home_team TEXT, away_team TEXT, collected_at TEXT, bookmaker TEXT, odds_json TEXT)"
    )
    conn.execute(
        "CREATE TABLE upcoming_fixtures (league TEXT, fixture_id TEXT, kickoff_utc TEXT, home_team TEXT, away_team TEXT, fetched_at TEXT)"
    )
    conn.execute(
        "INSERT INTO odds_snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (1, "5Dollar", "英超", "2026-27", "100", "2026-11-22T16:30:00+00:00", "Liverpool", "Man Utd",
         "2026-11-22T16:00:00+00:00", "bet365", json.dumps({"goal_line": {"closing": {"line": 2.5}}})),
    )
    conn.execute(
        "INSERT INTO odds_snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (2, "5Dollar", "英超", "2026-27", "100", "2026-11-22T16:30:00+00:00", "Liverpool", "Man Utd",
         "2026-11-22T16:35:00+00:00", "bet365", json.dumps({"goal_line": {"closing": {"line": 3.5}}})),
    )
    conn.execute(
        "INSERT INTO odds_snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (3, "5Dollar", "西甲", "2026-27", "F1", "2026-11-22T16:00:00+00:00", "Home", "Away",
         "2026-11-22T12:00:00+00:00", "bet365", json.dumps({"goal_line": {"closing": {"line": 2.5}}})),
    )
    conn.execute(
        "INSERT INTO upcoming_fixtures VALUES (?,?,?,?,?,?)",
        ("西甲", "F1", "2026-11-23T18:00:00Z", "Home", "Away", "2026-11-22T15:00:00+00:00"),
    )
    conn.commit()
    snaps = picks_common.load_prematch_snapshots(conn)
    ko_100 = picks_common.parse_utc("2026-11-22T16:30:00+00:00")
    assert snaps[("100", ko_100)]["id"] == 1
    conn.close()
    targets = reader.discover_sales_day_matches(
        date(2026, 11, 23),
        {"odds_rows": [], "match_by_id": {}, "max_round_by_league": {}},
        db_path=db,
    )
    assert len(targets) == 1
    assert targets[0]["snapshot_id"] is None
