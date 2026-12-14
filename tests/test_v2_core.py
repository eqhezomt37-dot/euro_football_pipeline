"""模型 v2 核心单测：水位感知推测线、三池执行策略、动态阈值与冷启动分段。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.core.antisym import make_pair_diff
from model.core.evaluation import evaluate_cold_start_by_round, evaluate_dynamic_threshold
from model.core.feature_sets import get_feature_set
from model.core.pools import apply_execution_policy, filter_pool
from model.features.water_lines import (
    DEFAULT_HALF_CORNER_DIFF_ALPHA,
    effective_line,
    estimate_half_corner_hcap,
    estimate_shifted_hk,
    solve_goal_lambdas,
    solve_nb_means,
    team_line_and_hk,
)


def test_fixture_ids_keep_int64_and_fingerprint_hashes_values_and_order(tmp_path) -> None:
    """超 32 位赛事 ID 保持完整；缓存指纹覆盖内容和行序。"""
    from model.core.cache_store import CacheStore, compute_df_fingerprint
    from model.features.build_big5_v2 import _fixture_ids_i64

    ids = _fixture_ids_i64(pd.Series([3_000_000_001]))
    assert str(ids.dtype) == "int64" and int(ids.iloc[0]) == 3_000_000_001

    frame = pd.DataFrame({"match_id": [1, 2], "feature": [0.2, 0.8]})
    base = compute_df_fingerprint(frame)
    assert compute_df_fingerprint(frame.assign(feature=[0.2, 0.9]))["data_sha"] != base["data_sha"]
    assert compute_df_fingerprint(frame.iloc[::-1])["data_sha"] != base["data_sha"]
    store = CacheStore(tmp_path / "cache")
    payload = {"df": base}
    store.set("frame", payload, "cached")
    assert store.get("frame", payload) == "cached"

    from model.core.cache_store import CheckpointStore
    ckpt = CheckpointStore("manifest_test", tmp_path / "checkpoints")
    parquet = ckpt.save_parquet("rows", frame)
    assert ckpt.load_parquet("rows").equals(frame)
    parquet.write_bytes(b"tampered")
    assert ckpt.load_parquet("rows") is None
    ckpt.save_json("state", {"revision": 1})
    assert ckpt.load_json("state") == {"revision": 1}
    ckpt.json_path("state").write_text('{"_manifest":{"schema_ver":2},"payload":{"revision":2}}', encoding="utf-8")
    assert ckpt.load_json("state") is None


def test_v2_resident_reloads_same_path_and_validates_package(tmp_path) -> None:
    """同路径模型包覆盖后按文件 SHA-256 重载新元数据与权重。"""
    from model.core.serving import V2ResidentPredictor, save_v2_model_package

    package = tmp_path / "model.joblib"
    save_v2_model_package({"weight": 1}, {"revision": 1}, package)
    predictor = V2ResidentPredictor(package)
    first_id = predictor._pkg["package_id"]
    save_v2_model_package({"weight": 2}, {"revision": 2}, package)
    assert predictor.load(package) == {"revision": 2}
    assert predictor._pkg["bundle"]["weight"] == 2
    assert predictor._pkg["package_id"] != first_id


def test_integer_quarter_settlement_matches_decimal_reference() -> None:
    """四分之一档整数判定对常见大小球实绩与 Decimal 结算逐项一致。"""
    from core.settlement import settle_theoretical
    from model.features.build_big5_v2 import _quarter_settle, _sf

    assert _sf(1.25) == 1.25
    assert _sf(float("nan")) is None
    for value in range(16):
        for line4 in range(1, 49):
            line = line4 / 4
            for side in ("over", "under"):
                assert _quarter_settle(value, line, side) == settle_theoretical(value, line, side)


def test_incremental_plan_covers_append_revision_and_out_of_order_insert() -> None:
    """检查点规划能识别尾部追加、老场修订、乱序补赛及无快照全量回退。"""
    from model.features.build_big5_v2 import _plan_incremental

    spine = pd.DataFrame({
        "fixture_id": pd.Series([1, 2, 3, 4], dtype="int64"),
        "kickoff_utc": ["2022-08-01", "2022-08-08", "2023-08-01", "2023-08-08"],
        "season_norm": ["2022-23", "2022-23", "2023-24", "2023-24"],
    })
    old = {1: "a", 2: "b", 3: "c", 4: "d"}
    meta = {fid: {"season_norm": season} for fid, season in zip((1, 2, 3, 4), ("2022-23", "2022-23", "2023-24", "2023-24"))}
    snapshots = {"2023-24": {"start_kickoff": "2023-08-01", "state": {}}}
    append_spine = pd.concat([spine, pd.DataFrame({"fixture_id": [5], "kickoff_utc": ["2023-08-15"], "season_norm": ["2023-24"]})]).sort_values("kickoff_utc")
    assert _plan_incremental(append_spine, old, {**old, 5: "e"}, meta, snapshots)["action"] == "append"

    revised = _plan_incremental(spine, old, {1: "a", 2: "b", 3: "revised", 4: "d"}, meta, snapshots)
    assert revised == {"action": "rollback", "season": "2023-24", "kickoff": "2023-08-01"}
    # 新 ID 落在历史季中段时不能当作尾部追加，必须从该季快照乱序回放。
    inserted_spine = pd.concat([spine, pd.DataFrame({"fixture_id": [9], "kickoff_utc": ["2023-08-05"], "season_norm": ["2023-24"]})]).sort_values("kickoff_utc")
    inserted = _plan_incremental(inserted_spine, old, {**old, 9: "new"}, meta, snapshots)
    assert inserted["action"] == "rollback" and inserted["season"] == "2023-24"
    assert _plan_incremental(spine, old, {1: "changed", 2: "b", 3: "c"}, meta, snapshots)["action"] == "full"


def test_water_lines_getafe_vs_atletico_h1() -> None:
    """赫塔菲主受让高水 (+0.25 主2.05/客1.75) + 半场总球 1.0，必须显著拉开主客期望。"""
    lam = solve_goal_lambdas(1.0, 1.90, 1.90, 0.25, 2.05, 1.75, is_half=True)
    assert lam is not None
    lh, la = lam
    assert lh < 0.42
    assert la > 0.65
    ln_h, hko_h, _ = team_line_and_hk(lh, "goal", is_half=True)
    ln_a, _, _ = team_line_and_hk(la, "goal", is_half=True)
    assert float(ln_h) == 0.25
    assert float(ln_a) >= 0.50
    assert hko_h is not None and hko_h > 0.76


def test_solve_nb_means_eliminates_card_and_corner_downward_bias() -> None:
    """负二项联合反解应还原高于总盘中位线的真实期望均值，避免单队牌/角被压低 0.25 档。"""
    # 总牌 4.5 [1.90/1.90] + 让牌 0 [2.10/1.70]：真实均值之和应高于 4.5，主队盘口应落到 2.00 而非 1.75。
    card_mus = solve_nb_means(4.5, 1.90, 1.90, 0.0, 2.10, 1.70, mcat="card", is_half=False)
    assert card_mus is not None
    mu_h, mu_a = card_mus
    assert mu_h + mu_a > 4.60
    assert mu_a > mu_h
    ln_h, hko_h, hku_h = team_line_and_hk(mu_h, "card", is_half=False)
    ln_a, _, _ = team_line_and_hk(mu_a, "card", is_half=False)
    assert float(ln_h) == 2.00
    assert float(ln_a) == 2.25
    assert hko_h is not None and hku_h is not None and 0.80 <= hko_h <= 1.00

    # 总角 10.5 [2.025/1.775] + 让角 -0.5 [1.85/1.95]：主客单队角球应较旧公式各自上移 0.25 档。
    cor_mus = solve_nb_means(10.5, 2.025, 1.775, -0.5, 1.85, 1.95, mcat="corner", is_half=False)
    assert cor_mus is not None
    ch, ca = cor_mus
    assert ch + ca > 10.35
    assert float(team_line_and_hk(ch, "corner", is_half=False)[0]) == 5.25
    # 泊松口径下客队均值 4.89 对应公平盘口 4.75（不再受旧负二项过离散压低至 4.50）。
    assert float(team_line_and_hk(ca, "corner", is_half=False)[0]) == 4.75

    # 半场角球也应正常收敛且主客均值大于总中位线（泊松统一定价下总均值 > 4.60）。
    h1_mus = solve_nb_means(4.5, 1.90, 1.90, -0.5, 1.90, 1.90, mcat="corner", is_half=True)
    assert h1_mus is not None and h1_mus[0] > h1_mus[1] and (h1_mus[0] + h1_mus[1]) > 4.60


def test_effective_line_and_half_corner_hcap() -> None:
    """测试去水连续等效线方向、半场主让角* 与退 0.25 档估算港水。"""
    # 大球低水 1.75 / 小球高水 2.05 => 等效线应高于标称线 2.5
    eff_o = effective_line(2.5, 1.75, 2.05, "goal_line")
    assert eff_o is not None and eff_o > 2.5
    # 主让球 -0.5 主低水 1.75 / 客高水 2.05 => 等效让球应更深 (< -0.5)
    eff_h = effective_line(-0.5, 1.75, 2.05, "asian_handicap")
    assert eff_h is not None and eff_h < -0.5

    h1_ln, hk_h, hk_a = estimate_half_corner_hcap(-1.5, 1.90, 1.90)
    assert h1_ln is not None and float(h1_ln) == -0.75
    assert hk_h is not None and hk_a is not None

    # 实盘斜率应能与旧的历史赛果斜率区分：平水 -3.0 按 ÷2 得 -1.50。
    assert DEFAULT_HALF_CORNER_DIFF_ALPHA == 0.50
    new_ln, _, _ = estimate_half_corner_hcap(-3.0, 1.90, 1.90)
    old_ln, _, _ = estimate_half_corner_hcap(-3.0, 1.90, 1.90, alpha_diff=0.4536)
    assert float(new_ln) == -1.50
    assert float(old_ln) == -1.25

    # 非对称水位也要由等效全场线乘 0.50 后再按四分之一档舍入。
    new_ln, _, _ = estimate_half_corner_hcap(-2.0, 1.917, 1.806)
    old_ln, _, _ = estimate_half_corner_hcap(-2.0, 1.917, 1.806, alpha_diff=0.4536)
    assert float(new_ln) == -1.00
    assert float(old_ln) == -0.75

    sh_hk = estimate_shifted_hk(0.95, "goal_line")
    assert sh_hk is not None and sh_hk < 0.95


def test_star_market_does_not_update_referee_market_bucket() -> None:
    """半场合成盘不进入共享的 (裁判, 玩法, 盘口类型) 裁判桶。"""
    from model.features.build_big5_v2 import _ref_mkt_update

    assert _ref_mkt_update("ref-a", "corner", "hcap", "全赢", is_star=1) is None
    assert _ref_mkt_update("ref-a", "corner", "hcap", "全赢", is_star=0) == (
        ("ref-a", "corner", "hcap"), 1.0
    )


def test_v2_three_pools_and_execution_policy() -> None:
    """验证三池互斥、港水 >=0.76 过滤与安全退 0.25 档切换（不影响 BTTS/Derived_Star）。"""
    df = pd.DataFrame([
        # 真盘池：主盘 0.96，退档 0.78 (>=0.76 -> 应切换为退档)
        {"match_id": 1, "mcat": "goal", "kind": "total", "is_half": 0, "is_star": 0,
         "line": 2.5, "hk_odds": 0.96, "y_win": 0, "y_unb": 0, "y_push": 0, "unit": -1.0,
         "shift_line": 2.25, "shift_hk": 0.78, "shift_y_win": 0, "shift_y_unb": 1, "shift_y_push": 0, "shift_unit": -0.5},
        # 真盘池：半场主让角* (is_star=1, corner hcap H1 -> 纳入 Real_Asian)
        {"match_id": 2, "mcat": "corner", "kind": "hcap", "is_half": 1, "is_star": 1,
         "line": -0.75, "hk_odds": 0.90, "y_win": 1, "y_unb": 1, "y_push": 0, "unit": 1.0,
         "shift_line": -0.5, "shift_hk": 0.70, "shift_y_win": 1, "shift_y_unb": 1, "shift_y_push": 0, "shift_unit": 1.0},
        # BTTS 池：低水 0.65 被 >=0.76 过滤
        {"match_id": 3, "mcat": "goal", "kind": "btts", "is_half": 0, "is_star": 0,
         "line": 0.5, "hk_odds": 0.65, "y_win": 1, "y_unb": 1, "y_push": 0, "unit": 1.0,
         "shift_line": None, "shift_hk": None, "shift_y_win": None, "shift_y_unb": None, "shift_y_push": None, "shift_unit": None},
        # Derived_Star 池
        {"match_id": 4, "mcat": "goal", "kind": "team_total", "is_half": 1, "is_star": 1,
         "line": 0.25, "hk_odds": 0.85, "y_win": 1, "y_unb": 1, "y_push": 0, "unit": 1.0,
         "shift_line": None, "shift_hk": None, "shift_y_win": None, "shift_y_unb": None, "shift_y_push": None, "shift_unit": None},
    ])

    assert len(filter_pool(df, "Real_Asian")) == 2
    assert len(filter_pool(df, "BTTS_Pool")) == 1
    assert len(filter_pool(df, "Derived_Star")) == 1

    ra_exec = apply_execution_policy(
        filter_pool(df, "Real_Asian"), min_hk=0.76,
        allow_quarter_shift=True, mode="theoretical_shift",
    )
    assert len(ra_exec) == 2
    r1 = ra_exec[ra_exec["match_id"] == 1].iloc[0]
    assert r1["is_shifted"] == 1 and r1["exec_line"] == 2.25 and r1["y_unb"] == 1
    r2 = ra_exec[ra_exec["match_id"] == 2].iloc[0]
    assert r2["is_shifted"] == 0 and r2["exec_line"] == -0.75

    btts_exec = apply_execution_policy(
        filter_pool(df, "BTTS_Pool"), min_hk=0.76,
        allow_quarter_shift=True, mode="theoretical_shift",
    )
    assert len(btts_exec) == 0


def test_dynamic_threshold_cold_start_and_early_isolation() -> None:
    """验证置信度动态出单（含空仓）、冷启动分段曲线与早盘特征隔离。"""
    for fs_name in ("V2_EARLY", "V2_1_EARLY"):
        early_cols, dom_dict = get_feature_set(fs_name)
        assert not any(c.startswith("live_") for c in early_cols)
        for d_cols in dom_dict.values():
            assert not any(c.startswith("live_") for c in d_cols)

    df = pd.DataFrame([
        {"match_id": 1, "pair_id": "p1", "season_round": 1, "team_played_min": 1, "min_continuity_w": 0.8,
         "score": 1.8, "y_win": 1, "y_unb": 1, "y_push": 0, "unit": 1.0, "f1": np.nan},
        {"match_id": 2, "pair_id": "p1", "season_round": 1, "team_played_min": 1, "min_continuity_w": 0.8,
         "score": -1.8, "y_win": 0, "y_unb": 0, "y_push": 0, "unit": -1.0, "f1": 1.0},
        {"match_id": 3, "pair_id": "p2", "season_round": 2, "team_played_min": 5, "min_continuity_w": 0.2,
         "score": 0.9, "y_win": 1, "y_unb": 1, "y_push": 0, "unit": 1.0, "f1": 2.0},
    ])
    X_diff = make_pair_diff(df.iloc[:2], ["f1"])
    assert np.allclose(X_diff[:, 0], [-0.5, 0.5])
    # 乱序与成对快路径应逐行等价
    df_shuf = df.iloc[[1, 0]].copy()
    X_shuf = make_pair_diff(df_shuf, ["f1"])
    assert np.allclose(X_shuf[:, 0], [0.5, -0.5])

    dyn = evaluate_dynamic_threshold(df, score_col="score", thresholds=(1.5,), max_per_round=8, round_col="season_round")
    assert dyn[1.5]["n"] == 1 and dyn[1.5]["empty_rounds"] == 1

    cs = evaluate_cold_start_by_round(df, score_col="score", top_k=2, round_col="season_round")
    assert not cs.empty and "延续队(cont>=0.5)" in set(cs["cohort"])


def test_v2_registry_totals_pool_and_engine_antisymmetry() -> None:
    """验证 v2 配方注册、Real_Totals_Only 池及 v2_engine 输出严格反对称。"""
    from model.configs import get_spec, list_specs
    from model.core.v2_engine import fit_and_score_v2

    assert "v2_early_champ" not in list_specs() and "v2_live_champ" not in list_specs()
    assert get_spec("v23_early_clean").feature_set == "V2_1_EARLY_CLEAN"
    assert get_spec("v24_live_clean").track == "live"

    rng = np.random.RandomState(42)
    rows = []
    for i in range(60):
        pid = f"m{i}_gl"
        x1, x2 = rng.randn(), rng.randn()
        y_w = int(x1 > 0)
        rows.append({"match_id": i, "pair_id": pid, "rel_round": i // 6, "mcat": "goal", "kind": "total", "is_half": 0, "is_star": 0, "market_key": "goal_line", "y_win": y_w, "y_unb": y_w, "y_push": 0, "unit": 1.0 if y_w else -1.0, "f1": x1, "f2": x2})
        rows.append({"match_id": i, "pair_id": pid, "rel_round": i // 6, "mcat": "goal", "kind": "total", "is_half": 0, "is_star": 0, "market_key": "goal_line", "y_win": 1 - y_w, "y_unb": 1 - y_w, "y_push": 0, "unit": -1.0 if y_w else 1.0, "f1": -x1, "f2": -x2})
    df_syn = pd.DataFrame(rows)
    assert len(filter_pool(df_syn, "Real_Totals_Only")) == len(df_syn)
    scores = fit_and_score_v2(df_syn.iloc[:80], df_syn.iloc[80:], ["f1", "f2"], views=("L3c",), family_weights={"lin_reg": 0.5, "lgb_reg": 0.5}, zpen_gamma=0.0)
    assert np.allclose(scores[0::2] + scores[1::2], 0.0, atol=1e-6)

    # 验证 v2.4: V2_4_EARLY 早盘隔离 + cls_bt/krr_nys/L1c 严格反对称
    v24_cols, v24_dom = get_feature_set("V2_4_EARLY")
    assert not any(c.startswith("live_") for c in v24_cols)
    for d_cols in v24_dom.values():
        assert not any(c.startswith("live_") for c in d_cols)
    scores_24 = fit_and_score_v2(
        df_syn.iloc[:80], df_syn.iloc[80:], ["f1", "f2"],
        views=("L3c", "L1c"),
        family_weights={"lin_reg": 0.2, "cls_bt": 0.4, "krr_nys": 0.4},
        zpen_gamma=0.0,
    )
    assert np.allclose(scores_24[0::2] + scores_24[1::2], 0.0, atol=1e-6)


def test_weighted_ridge_matches_sklearn() -> None:
    """闭式加权 Ridge 与 sklearn 的截距、权重和正则化口径一致。"""
    from sklearn.linear_model import Ridge
    from model.core.v2_engine import _weighted_ridge_models

    rng = np.random.RandomState(13)
    X, y, sw = rng.randn(160, 9), rng.randn(160), rng.uniform(0.1, 1.0, 160)
    actual = _weighted_ridge_models(X, y, sw, (12.0, 37.0))
    for alpha, model in zip((12.0, 37.0), actual):
        expected = Ridge(alpha=alpha).fit(X, y, sample_weight=sw)
        np.testing.assert_allclose(model.predict(X), expected.predict(X), rtol=0.0, atol=1e-4)


def test_history_buffer_isolates_same_day_and_overlapping_kickoffs() -> None:
    """150 分钟内的同日重叠比赛不冲刷进后续历史状态。"""
    from model.features.history_buffer import history_is_ready

    first = "2026-11-28T18:00:00Z"
    assert not history_is_ready(first, "2026-11-28T20:29:59Z")
    assert history_is_ready(first, "2026-11-28T20:30:00Z")
    assert not history_is_ready(first, "2026-11-28T19:45:00Z")


def test_tm_market_value_uses_latest_available_season_without_future_leakage() -> None:
    """更晚赛季的高身价不能回流到早期赛季，较近的历史季优先。"""
    from model.features.build_big5_v2 import _select_tm_market_value

    history = [("2022", 5_000_000), ("2024", 12_000_000), ("2026", 90_000_000)]
    assert _select_tm_market_value(history, "2023-24") == 5_000_000
    assert _select_tm_market_value(history, "2025-26") == 12_000_000


def test_titan_corner_bookmaker_allowlist_and_priority() -> None:
    """让角报价仅允许 Bet365/皇冠，且 Bet365 优先并标记皇冠来源。"""
    from model.features.build_big5_v2 import _select_titan_quote

    rows = [("平*", -1.0, 1.9, 1.9), ("None", -2.0, 1.8, 2.0),
            ("Crow*", -3.0, 1.7, 2.1), ("36*", -4.0, 1.6, 2.2)]
    assert _select_titan_quote(rows) == (-4.0, 1.6, 2.2, "36*", 0.0)
    assert _select_titan_quote(rows[:3]) == (-3.0, 1.7, 2.1, "Crow*", 1.0)
    assert _select_titan_quote(rows[:2]) is None


def test_v3_hcap_edges_preserve_direction_and_h1_ratios_are_team_specific() -> None:
    from model.features.build_big5_v2 import _bayes_h1_ratio, _hcap_edges, _hcap_history_views

    home_ratio = _bayes_h1_ratio(8, 10, prior_ratio=0.45, prior_n=8)
    away_ratio = _bayes_h1_ratio(2, 10, prior_ratio=0.45, prior_n=8)
    assert home_ratio != away_ratio and home_ratio > away_ratio
    home = _hcap_edges(1.8, 1.1, 1.7, 1.0, 1.5, 0.9, -0.25, -0.2, 0, True, "v3", home_ratio, away_ratio)
    away = _hcap_edges(1.8, 1.1, 1.7, 1.0, 1.5, 0.9, 0.25, 0.2, 1, True, "v3", home_ratio, away_ratio)
    assert home[0] == -away[0] and home[1] == -away[1]
    assert home[2] == -away[2] and home[3] == -away[3] and home[4] == -away[4]
    home_rows, away_rows = _hcap_history_views([("全赢", -0.5, 1, True)], [("全赢", 0.5, -1, False)], "v3")
    assert home_rows[0][0] == "全赢" and away_rows[0][0] == "全赢"
    assert away_rows[0][1:3] == (0.5, -1)


def test_titan_hk_131_converts_by_source_format() -> None:
    from model.features.build_big5_v2 import _titan_hk_to_decimal

    assert _titan_hk_to_decimal(1.31) == 2.31


def test_v3_prematch_prefers_latest_asof_absence_snapshot(tmp_path) -> None:
    import sqlite3
    from datetime import datetime, timezone
    from model.features.v2_prematch import _load_tm_absences

    db = tmp_path / "absences.sqlite3"
    conn = sqlite3.connect(db)
    conn.executescript("""
        CREATE TABLE tm_player_absences_history(tm_player_id TEXT, absence_type TEXT, from_date TEXT, until_date TEXT);
        CREATE TABLE tm_absences_snapshot(snapshot_date TEXT, fetched_at TEXT, tm_player_id TEXT,
            absence_type TEXT, until_date TEXT);
    """)
    conn.execute("INSERT INTO tm_player_absences_history VALUES ('history-player','injury','2025-01-01','2025-01-31')")
    conn.executemany("INSERT INTO tm_absences_snapshot VALUES (?,?,?,?,?)", [
        # 更早快照日不混入最新快照日；同日不同球队分时抓取同时保留；同日同球员同伤停取较晚 fetched_at。
        ("2025-01-01", "2025-01-01T08:00:00+00:00", "old-day-player", "injury", "2025-01-10"),
        ("2025-01-02", "2025-01-02T08:00:00+00:00", "same-day-teammate", "injury", "2025-01-12"),
        ("2025-01-02", "2025-01-02T08:00:00+00:00", "latest-player", "suspension", "2025-01-15"),
        ("2025-01-02", "2025-01-02T09:00:00+00:00", "latest-player", "suspension", "2025-01-20"),
        ("2025-01-03", "2025-01-03T11:00:00+00:00", "future-player", "injury", "2025-01-30"),
    ])
    conn.commit()
    v3 = _load_tm_absences(conn.cursor(), "v3", datetime(2025, 1, 3, 10, tzinfo=timezone.utc))
    v2 = _load_tm_absences(conn.cursor(), "v2", datetime(2025, 1, 3, 10, tzinfo=timezone.utc))
    conn.close()

    assert set(v3) == {"latest-player", "same-day-teammate"}
    assert v3["latest-player"][0][1] == "2025-01-20"
    assert v3["latest-player"][0][2] == "susp"
    assert set(v2) == {"history-player"}


def test_v3_online_quotes_require_both_sides() -> None:
    from model.features.v2_prematch import _has_pair_quotes

    assert _has_pair_quotes(0.82, 0.91)
    assert not _has_pair_quotes(None, 0.91)
    assert not _has_pair_quotes(0.82, 0.0)
