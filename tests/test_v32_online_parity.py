"""V3.2 在线/离线 S 级历史事件特征同源验收。"""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

from model.features import v32_new_features as nf
from model.features.v2_prematch import build_v2_prematch_rows
from model.pipelines.predict_daily import _apply_min_season_round, _select_track_deployment
from model.pipelines.paths import DATASETS_DIR


def test_s_tier_event_features_match_saved_offline_cols():
    dataset_path = DATASETS_DIR / "big5_v32_live_t20_dataset.parquet"
    sidecar_path = DATASETS_DIR / "big5_v32_s_tier_live_cols.parquet"
    dataset = pd.read_parquet(dataset_path, use_threads=False)
    offline = pd.read_parquet(sidecar_path, use_threads=False)

    # 固定取五大联赛各一场，兼顾不同联赛和历史时点，避免只验证单一赛季窗口。
    match_meta = (
        dataset.sort_values(["league", "kickoff_utc", "match_id"], kind="stable")
        .drop_duplicates("match_id")
        .groupby("league", sort=True, group_keys=False)
        .nth([0, -1])
    )
    sample_ids = match_meta["match_id"].astype("int64").tolist()
    assert len(set(sample_ids)) >= 5
    sample = dataset.loc[dataset["match_id"].isin(sample_ids)].copy()

    cutoffs = (
        dataset[["match_id", "live_cutoff_utc"]]
        .drop_duplicates("match_id")
        .set_index("match_id")["live_cutoff_utc"]
        .to_dict()
    )
    online = nf.compute_event_edge_features(
        sample,
        db_path=nf.DB_PATH,
        as_of_utc={int(match_id): cutoff for match_id, cutoff in cutoffs.items()},
    )
    feature_cols = ("state_adj_event_edge", "state_adj_corner_shift", "ad_event_edge")
    join_cols = ["match_id", "market_key", "side_tag", "line"]
    expected = sample[join_cols].merge(
        offline.loc[offline["match_id"].isin(sample_ids), join_cols + list(feature_cols)],
        on=join_cols,
        how="left",
        validate="many_to_one",
    )
    assert expected[list(feature_cols)].notna().all().all()
    for col in feature_cols:
        error = np.max(np.abs(online[col].to_numpy(dtype=np.float64) - expected[col].to_numpy(dtype=np.float64)))
        assert error < 1e-6, f"{col} online/offline 最大误差 {error}"


def test_live_prematch_rows_attach_offline_parity_features():
    # 取检查点水位之后的真实历史比赛，用零-κ checkpoint 执行一次在线 live 构表。
    dataset = pd.read_parquet(DATASETS_DIR / "big5_v32_live_t20_dataset.parquet")
    sample_id = 228921329  # 2026-12-03 英超，开球时点恰好等于检查点水位。
    target = dataset.loc[dataset["match_id"].eq(sample_id)].copy()
    assert not target.empty
    meta = target.iloc[0]
    uri = nf.DB_PATH.resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        fixture = conn.execute(
            "SELECT home_team, away_team FROM fixtures WHERE CAST(fixture_id AS INTEGER)=?",
            (sample_id,),
        ).fetchone()
    assert fixture is not None

    # 用该场已落盘的盘口报价恢复在线 builder 所需的 opening/closing 行结构。
    odds_json = {"1x2": {"closing": {}}}
    positive_side = target.loc[target["side_tag"].isin(("home", "over"))]
    first = positive_side.iloc[0]
    p_home = float(first["imp_1x2_h_prob"])
    p_draw = float(first["imp_1x2_d_prob"])
    p_away = max(1e-6, 1.0 - p_home - p_draw)
    odds_json["1x2"]["closing"] = {
        "home": 1.0 / max(p_home, 1e-6),
        "draw": 1.0 / max(p_draw, 1e-6),
        "away": 1.0 / p_away,
    }
    for market_key in (
        "asian_handicap", "goal_line", "asian_handicap_half", "goal_line_half",
        "corner_asian", "corner_line", "corner_line_half", "card_asian", "card_line",
    ):
        market = target.loc[target["market_key"].eq(market_key)]
        if market.empty:
            continue
        is_hcap = market["side_tag"].isin(("home", "away")).any()
        sides = ("home", "away") if is_hcap else ("over", "under")
        quote = {"line": float(market.loc[market["side_tag"].eq(sides[0]), "line"].iloc[0])}
        quote[sides[0]] = 1.0 + float(market.loc[market["side_tag"].eq(sides[0]), "hk_odds"].iloc[0])
        quote[sides[1]] = 1.0 + float(market.loc[market["side_tag"].eq(sides[1]), "hk_odds"].iloc[0])
        odds_json[market_key] = {"closing": quote}

    match = {
        "match_id": str(sample_id), "fixture_id": sample_id, "league": str(meta["league"]),
        "home": str(fixture[0]), "away": str(fixture[1]), "kickoff_utc": str(meta["kickoff_utc"]),
        "odds_collected_at": str(meta["decision_as_of_utc"]), "odds_json": odds_json,
        "lineup_status": "confirmed", "lineup_source": "PitchAPI",
        "home_xi": [f"home-{i}" for i in range(11)], "away_xi": [f"away-{i}" for i in range(11)],
    }
    online = build_v2_prematch_rows(
        [match], db_path=nf.DB_PATH,
        ckpt_path=nf.PROJECT_ROOT / "model" / "artifacts" / "cache" / "builder_ckpt" / "big5_v32_dataset_state.joblib",
        as_of_utc=pd.Timestamp(meta["kickoff_utc"]).to_pydatetime(),
        track="live", feature_version="v3", use_context_cache=False, kappa_profile="poisson",
    )
    assert not online.empty
    cols = ("state_adj_event_edge", "state_adj_corner_shift", "ad_event_edge")
    keys = ["match_id", "market_key", "side_tag", "line"]
    online = online.copy()
    online["match_id"] = online["match_id"].astype(str)
    target = target.copy()
    target["match_id"] = target["match_id"].astype(str)
    expected_features = nf.compute_event_edge_features(
        target,
        db_path=nf.DB_PATH,
        as_of_utc=pd.Timestamp(meta["kickoff_utc"]).to_pydatetime(),
    )
    expected = target[keys].reset_index(drop=True).join(expected_features.reset_index(drop=True))
    comparison = online[keys + ["eff_line", "imp_1x2_h_prob", "imp_1x2_d_prob"] + list(cols)].merge(
        expected[keys + list(cols)], on=keys, how="inner", validate="one_to_one",
        suffixes=("_online", "_offline"),
    )
    assert len(comparison) > 0
    for col in cols:
        delta = np.abs(
            comparison[f"{col}_online"].to_numpy(float)
            - comparison[f"{col}_offline"].to_numpy(float)
        )
        max_idx = int(np.argmax(delta))
        error = float(delta[max_idx])
        assert error < 1e-6, (
            f"build_v2_prematch_rows {col} 最大误差 {error}，"
            f"样本键={comparison.iloc[max_idx][keys].to_dict()}，"
            f"eff_line={comparison.iloc[max_idx]['eff_line']}，"
            f"1x2=({comparison.iloc[max_idx]['imp_1x2_h_prob']}, {comparison.iloc[max_idx]['imp_1x2_d_prob']})，"
            f"online={comparison.iloc[max_idx][f'{col}_online']}，"
            f"offline={comparison.iloc[max_idx][f'{col}_offline']}"
        )


def test_event_feature_entry_rejects_missing_required_fields():
    # 明确在线入口的最小行合同，避免缺字段时静默生成全零特征。
    with np.testing.assert_raises_regex(ValueError, "缺少字段"):
        nf.compute_event_edge_features(pd.DataFrame({"match_id": [1]}))


def test_unscheduled_online_match_computes_nonzero_s_tier_features():
    """未写入 fixtures 表的线上未开赛场次，通过 league/home_team/away_team 映射后 3 项 S 级特征不应全为 0。"""
    if not nf.DB_PATH.exists():
        pytest.skip("缺少本地主库")
    online_row = pd.DataFrame([{
        "match_id": 999999991,
        "league": "英超",
        "kickoff_utc": "2026-12-07T20:00:00Z",
        "home_team": "阿森纳",
        "away_team": "切尔西",
        "mcat": "card",
        "kind": "total",
        "market_key": "card_line",
        "side_tag": "under",
        "is_half": 0,
        "line": 4.5,
        "eff_line": 4.5,
        "imp_1x2_h_prob": 0.50,
        "imp_1x2_d_prob": 0.25,
        "imp_1x2_gap": 0.25,
    }])
    res = nf.compute_event_edge_features(
        online_row,
        db_path=nf.DB_PATH,
        as_of_utc="2026-12-07T19:40:00Z",
    )
    vals = res.iloc[0].to_dict()
    assert any(abs(float(v)) > 1e-6 for v in vals.values()), f"未开赛场次 S 级特征仍全为 0：{vals}"


def test_early_and_live_track_select_the_matching_production_package():
    active = {
        "default_track": "early",
        "prod": "early-id",
        "prod_live": "live-id",
        "packages": {"prod": {"run_id": "early-run"}, "prod_live": {"run_id": "live-run"}},
    }
    early, early_track, _ = _select_track_deployment(active, "early")
    live, live_track, _ = _select_track_deployment(active, "live")
    assert early_track == "early"
    assert early["prod"] == "early-id"
    assert early["packages"]["prod"]["run_id"] == "early-run"
    assert live_track == "live"
    assert live["prod"] == "live-id"
    assert live["packages"]["prod"]["run_id"] == "live-run"
    assert active["prod"] == "early-id"  # live 路由不改写原始生产指针


def test_min_season_round_stops_only_the_first_four_rounds():
    scored = pd.DataFrame({
        "match_id": [1, 2, 3, 4, 5],
        "team_played_min": [0, 1, 2, 3, 4],
    })
    eligible = _apply_min_season_round(scored, 5)
    assert eligible["match_id"].tolist() == [5]
    assert scored["match_id"].tolist() == [1, 2, 3, 4, 5]  # scores 源表仍保留全部比赛
