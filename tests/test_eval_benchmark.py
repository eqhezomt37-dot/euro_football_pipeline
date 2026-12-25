"""统一 36 窗 OOF 体检脚本的指标、插件与总榜契约测试。"""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("eval_benchmark", ROOT / "scripts" / "eval_benchmark.py")
benchmark = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(benchmark)


def test_risk_metrics_use_water_pnl_daily_drawdown_and_losing_streak():
    frame = pd.DataFrame({
        "kickoff_utc": [f"2024-08-0{day}T{hour}:00:00Z" for day, hour in ((1, 10), (1, 11), (2, 10), (2, 11), (3, 10), (3, 11))],
        "match_id": [1, 2, 3, 4, 5, 6],
        "sales_day": ["2024-08-01", "2024-08-01", "2024-08-02", "2024-08-02", "2024-08-03", "2024-08-03"],
        "unit": [1.0, -1.0, -1.0, 0.0, 0.5, -0.5],
        "hk_odds": [0.8, 0.9, 0.95, 1.0, 0.8, 0.8],
        "mcat": ["goal", "goal", "corner", "card", "goal", "card"],
    })
    result = benchmark.risk_metrics(frame, active_weeks=2)
    assert result == {
        "picks": 6, "weekly_picks": 3.0,
        "mcat_mix": "球 50.0% / 角 16.7% / 牌 33.3%",
        "wins": 2, "losses": 3, "pushes": 1, "unbeaten_rate": 50.0,
        "win_rate_no_push": 40.0, "pure_unit": -1.0, "pure_unit_dd": 1.0,
        "pnl_u": -1.3, "max_dd_u": 1.3, "roi_pct": -21.67,
        "max_losing_streak": 2, "max_losing_days": 1, "water_max_losing_days": 3,
    }


def test_k01_3_unit_water_pnl_roi_and_losing_days_are_separate():
    frame = pd.DataFrame({
        "unit": [1.0, -1.0, -1.0, 0.0],
        "hk_odds": [0.1, 1.0, 1.0, 0.8],
        "kickoff_utc": pd.to_datetime([
            "2026-01-01T10:00:00Z", "2026-01-01T11:00:00Z",
            "2026-01-02T10:00:00Z", "2026-01-02T11:00:00Z",
        ], utc=True),
        "match_id": np.array([1, 2, 3, 4], dtype=np.int64),
        "sales_day": ["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-02"],
    })
    metrics = benchmark.risk_metrics(frame)
    assert metrics["pure_unit"] == -1.0
    assert metrics["pnl_u"] == -1.9
    assert metrics["roi_pct"] == -47.5  # 4 注各 1u 的 stake 分母
    assert metrics["max_losing_days"] == 1  # 第一天纯 unit 净额为 0
    assert metrics["water_max_losing_days"] == 2  # 实水两日均亏


def _active():
    return {
        "pool": "all_20",
        "min_hk": 0.76,
        "min_season_round": 5,
        "max_picks_per_match": 1,
        "thresholds": {"reference": 1.6, "regular": 1.8, "high_confidence": 2.0, "super_signal": 2.2},
        "watchlist_only_markets": ["观察盘"],
        "card_drift_breaker_threshold": None,
    }


def _candidate(match_id, market, score):
    return {
        "match_id": match_id,
        "season": "2024-25",
        "kickoff_utc": "2024-09-01T12:00:00Z",
        "sales_day": "2024-09-01",
        "round_no": 5,
        "mcat": "goal",
        "kind": "total",
        "market_key": "asian_total",
        "market": market,
        "side_tag": "over",
        "is_star": 0,
        "is_half": 0,
        "price_origin": "observed",
        "pool_tag": "Real_Asian",
        "hk_odds": 0.8,
        "unit": 1.0,
        "score_zpen_0": score,
        "score_zpen_030": score,
        "score_zpen_030_no_derived_half": score,
        "score_zpen_015": score,
        "score_zpen_015_no_derived_half": score,
        "score": score,
    }


def test_bare_and_watchlist_change_formal_pick():
    frame = pd.DataFrame([_candidate(1, "观察盘", 2.2), _candidate(2, "普通盘", 2.0)])
    bare = benchmark.select_picks(frame, _active(), score_col="score_zpen_0", watchlist=set())
    watched = benchmark.select_picks(frame, _active(), score_col="score_zpen_0", watchlist={"观察盘"})
    assert bare.match_id.tolist() == [1, 2]
    assert watched.match_id.tolist() == [2]


def test_zpen_score_switch_changes_the_same_match_pick():
    first = _candidate(1, "普通盘甲", 2.2)
    second = _candidate(1, "普通盘乙", 1.9)
    first.update(score_zpen_0=2.2, score_zpen_030=1.7)
    second.update(score_zpen_0=1.9, score_zpen_030=2.1)
    frame = pd.DataFrame([first, second])
    bare = benchmark.select_picks(frame, _active(), score_col="score_zpen_0", watchlist=set())
    penalized = benchmark.select_picks(frame, _active(), score_col="score_zpen_030", watchlist=set())
    assert bare.market.tolist() == ["普通盘甲"]
    assert penalized.market.tolist() == ["普通盘乙"]


def test_batched_variant_selection_matches_production_selector():
    first = _candidate(1, "观察盘", 2.2)
    second = _candidate(1, "普通盘乙", 2.0)
    third = _candidate(2, "普通盘甲", 2.1)
    variants = [
        ("bare", "score_zpen_0", frozenset()),
        ("watched", "score_zpen_0", frozenset({"观察盘"})),
        ("penalty", "score_zpen_030", frozenset()),
    ]
    frame = pd.DataFrame([first, second, third])
    actual = benchmark._select_variants(frame, _active(), variants)
    for label, score_col, watchlist in variants:
        expected = benchmark.select_picks(frame, _active(), score_col=score_col, watchlist=set(watchlist))
        assert actual[label].match_id.tolist() == expected.match_id.tolist()
        assert actual[label].market.tolist() == expected.market.tolist()


def test_topk_uses_equal_dev_and_reference_counts_without_score_floor():
    rows = []
    for match_id, season, score in ((1, "2023-24", 1.2), (2, "2024-25", 2.4),
                                    (3, "2025-26", 2.0), (4, "2026-27", 1.4)):
        item = _candidate(match_id, "普通盘", score)
        item["season"] = season
        rows.append(item)
    frame = pd.DataFrame(rows)
    frame["sales_week"] = ["2024-W01", "2024-W02", "2025-W03", "2026-W04"]
    variants = [("candidate", "score_zpen_0", frozenset())]
    picked = benchmark._select_variants(frame, _active(), variants, score_min=float("-inf"),
                                        topk={"dev": 2, "ref": 1})["candidate"]
    assert picked.match_id.tolist() == [2, 3, 4]
    assert picked.groupby("season").size().to_dict() == {"2024-25": 1, "2025-26": 1, "2026-27": 1}


def test_diff_rbp_uses_rounded_line_contract_keys():
    base = pd.DataFrame([_candidate(1, "普通盘", 2.0)])
    candidate = base.copy()
    base["line"] = [2.0004]
    candidate["line"] = [2.00049]
    base["unit"] = [-1.0]
    candidate["unit"] = [1.0]
    assert benchmark.diff_rbp(base, candidate) == "同单"
    candidate["line"] = [2.01]
    assert benchmark.diff_rbp(base, candidate) == "+1红/0黑/0走(100.0%) -0红/1黑/0走(0.0%)"


def test_slice_report_contains_observed_and_derived_for_all_categories():
    frame = pd.DataFrame([_candidate(1, "普通盘", 2.0), _candidate(2, "普通盘", 2.0)])
    frame["price_origin"] = ["observed", "model_derived"]
    frame["sales_week"] = ["2024-W01", "2024-W01"]
    slices = benchmark.slice_report(frame, 2, {"2024-25": 1})
    assert len(slices) == 9
    assert {(row["origin"], row["mcat"]) for row in slices} == {
        (origin, mcat) for origin in ("observed", "derived", "all") for mcat in ("goal", "corner", "card")
    }


def test_gate_scan_reuses_in_memory_scores_for_five_thresholds():
    frame = pd.DataFrame([_candidate(i, "普通盘", score) for i, score in enumerate((1.55, 1.65, 1.75, 1.85, 1.95, 2.05), 1)])
    rows = benchmark.plugin_ablation(frame, _active(), gate_scan=True)
    gates = [row for row in rows if row["status"] == "门槛扫描"]
    assert [row["variant"] for row in gates] == [f"gate >= {value:.1f}" for value in (1.6, 1.7, 1.8, 1.9, 2.0)]
    assert [row["picks"] for row in gates] == [5, 4, 3, 2, 1]


def test_season_drift_uses_fixed_r5_match_denominators_and_alerts():
    rows = []
    for season in (*benchmark.DEV_SEASONS, benchmark.REFERENCE_SEASON):
        for match_id in range(10):
            item = _candidate(match_id + len(rows) + 1, "普通盘", 2.0)
            item["season"] = season
            item["sales_week"] = f"{season}-W{match_id // 2 + 1:02d}"
            rows.append(item)
    pool = pd.DataFrame(rows)
    picks = pool.loc[pool.season.ne(benchmark.REFERENCE_SEASON)].groupby("season", sort=False).head(2)
    drift = benchmark.season_drift(pool, picks, {})
    assert all(item["effective_matches_r5_plus"] == 10 for item in drift["seasons"].values())
    assert drift["alert"] is True
    assert drift["reference_drop_pct"] == 100.0


def test_j1_track_and_northstar_rank_prefer_guard_then_unbeaten_rate():
    assert benchmark.J1_NAME == "J1_CLOSING_on_CLOSING"
    assert benchmark.J1_OOF_DIR.name == "raw_oof_j1"
    low = {"guard_pass": "false", "pnl_u": "999", "max_dd_u": "0", "max_losing_streak": "0",
           "northstar_json": json.dumps({"metrics": {"unbeaten_rate": 99, "pure_unit": 999, "pnl_u": 999, "max_dd_u": 0, "max_losing_days": 0}})}
    high = {"guard_pass": "true", "pnl_u": "-1", "max_dd_u": "8", "max_losing_days": "3",
            "northstar_json": json.dumps({"metrics": {"unbeaten_rate": 70, "pure_unit": 1, "pnl_u": -1, "max_dd_u": 8, "max_losing_days": 3}})}
    assert benchmark._rank_key(high) > benchmark._rank_key(low)
    assert benchmark.J1_DS.name == "big5_v32_dataset.parquet"
    assert len(benchmark.STD15_HEADERS) == 15
    assert "各季出单占比" in benchmark.STD15_HEADERS[3]


def test_season_share_mix_invariants():
    """不变量校验：正常分布总和为 100%，全零与缺失不报错。"""
    sample = {
        "season_metrics": {
            "2023-24": {"picks": 1},
            "2024-25": {"picks": 2},
            "2025-26": {"picks": 1},
        }
    }
    assert benchmark._season_share_mix(sample) == "25.0% / 50.0% / 25.0%"
    assert benchmark._season_share_mix({"season_metrics": {"2023-24": {"picks": 0}}}) == "0.0% / 0.0% / 0.0%"
    assert benchmark._season_share_mix({}) == "-"


def test_derived_half_mask_only_covers_requested_markets():
    frame = pd.DataFrame({
        "price_origin": ["model_derived", "model_derived", "model_derived", "observed"],
        "market_key": ["home_card_h1", "away_goal_h1", "corner_asian_half", "home_card_h1"],
        "is_half": [1, 1, 1, 1],
    })
    assert benchmark._derived_half_mask(frame).tolist() == [True, True, True, False]


def test_leaderboard_csv_and_markdown_updates_are_idempotent(tmp_path, monkeypatch):
    csv_path = tmp_path / "research" / "leaderboard.csv"
    md_path = tmp_path / "docs" / "模型实验冠军总榜.md"
    monkeypatch.setattr(benchmark, "LEADERBOARD_CSV", csv_path)
    monkeypatch.setattr(benchmark, "LEADERBOARD_MD", md_path)
    ablations = [{
        "variant": "B0_bare", "picks": 3, "win_rate_no_push": 50.0, "pnl_u": 0.5,
        "roi_pct": 16.67, "max_dd_u": 1.0, "max_losing_streak": 1, "seasons_all_pos": False,
    }]
    row = {
        "run_name": "baseline", "note": "test", "oof_dir": "research/fake", "model_name": "fake",
        "picks": "3", "win_rate_no_push": "50.0", "pnl_u": "0.5", "roi_pct": "16.67",
        "max_dd_u": "1.0", "max_losing_streak": "1", "seasons_all_pos": "false",
        "season_pnl_u_json": json.dumps({"2023-24": 0.5, "2024-25": 0.0, "2025-26": 0.0}),
        "reference_26_27_json": json.dumps({"picks": 1, "pnl_u": 1.0, "roi_pct": 100.0, "max_dd_u": 0.0}),
        "delta_pnl_u": "0.000", "delta_roi_pct": "0.00", "delta_dd_u": "0.000",
    }
    report = {"metrics": {"picks": 3, "unbeaten_rate": 50.0, "pure_unit": 0.5, "pure_unit_dd": 1.0,
                           "pnl_u": 0.5, "max_dd_u": 1.0, "roi_pct": 16.67, "max_losing_streak": 1,
                           "max_losing_days": 1, "guard_pass": False, "weekly_picks": 1.5,
                           "mcat_mix": "球 100.0% / 角 0.0% / 牌 0.0%", "reference_26_27": {"pure_unit": 1.0}},
               "ablations": ablations, "topk": [], "slices": [], "drift": {"seasons": {}}}
    row = benchmark._csv_row("live", "baseline", "test", Path("research/fake"), "fake", {
        **report["metrics"], "win_rate_no_push": 50.0, "seasons_all_pos": False, "season_pnl_u": {"2023-24": 0.5},
        "reference_26_27": {"picks": 1, "pnl_u": 1.0, "roi_pct": 100.0, "max_dd_u": 0.0,
                            "pure_unit": 1.0, "unbeaten_rate": 100.0},
    }, report)
    benchmark.update_leaderboard(dict(row), report)
    first_csv, first_md = csv_path.read_bytes(), md_path.read_bytes()
    benchmark.update_leaderboard(dict(row), report)
    assert csv_path.read_bytes() == first_csv
    assert md_path.read_bytes() == first_md
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        assert [item["run_name"] for item in csv.DictReader(stream)] == ["baseline"]
    assert "北极星总排序" in md_path.read_text(encoding="utf-8")
    assert "B0_bare" in md_path.read_text(encoding="utf-8")


def test_leaderboard_track_key_keeps_live_and_early_rows_separate(tmp_path, monkeypatch):
    csv_path = tmp_path / "research" / "leaderboard.csv"
    md_path = tmp_path / "docs" / "模型实验冠军总榜.md"
    monkeypatch.setattr(benchmark, "LEADERBOARD_CSV", csv_path)
    monkeypatch.setattr(benchmark, "LEADERBOARD_MD", md_path)
    metrics = {"picks": 1, "win_rate_no_push": 100.0, "pnl_u": 0.8, "roi_pct": 80.0,
               "max_dd_u": 0.0, "max_losing_streak": 0, "seasons_all_pos": True,
               "unbeaten_rate": 100.0, "pure_unit": 1.0, "pure_unit_dd": 0.0,
               "max_losing_days": 0, "guard_pass": True,
               "season_pnl_u": {"2023-24": 0.8, "2024-25": 0.0, "2025-26": 0.0},
               "reference_26_27": {"picks": 0, "pnl_u": 0.0, "roi_pct": 0.0, "max_dd_u": 0.0}}
    ablations = [{"variant": "B0_bare", **metrics}]
    for track in ("live", "early", "early"):
        report = {"metrics": metrics, "ablations": ablations, "topk": [], "slices": [], "drift": {"seasons": {}}}
        row = benchmark._csv_row(track, "shared_baseline", "test", Path("research/fake"), "fake", metrics, report)
        benchmark.update_leaderboard(row, report)
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(row["track"], row["run_name"]) for row in rows] == [("live", "shared_baseline"), ("early", "shared_baseline")]
    assert "临场 T-20" in md_path.read_text(encoding="utf-8")
    assert "早盘 19:00" in md_path.read_text(encoding="utf-8")


def test_track_baseline_config_matches_active_v34_tracks():
    """不变量校验：临场锚点绑定 zpen=0.15 与 live.regular，早盘绑定 zpen=0.30 与 early.regular。"""
    active = {
        "thresholds": {"regular": 1.82},
        "track_thresholds": {"early": {"regular": 1.85}, "live": {"regular": 1.82}},
        "live_market_regular_thresholds": {"全场客队角球*": 1.55, "半场客队角球*": 1.55},
    }
    assert benchmark._track_baseline_config("live_j1", active) == (1.82, "+zpen_0.15")
    assert benchmark._track_baseline_config("live", active) == (1.82, "+zpen_0.15")
    assert benchmark._track_baseline_config("early", active) == (1.85, "+zpen_0.30")
    assert benchmark._track_market_regular_thresholds("live_j1", active) == {"全场客队角球*": 1.55, "半场客队角球*": 1.55}
    assert benchmark._track_market_regular_thresholds("early", active) is None


def test_live_market_regular_thresholds_fill_empty_matches_without_preempting_and_keep_parity():
    """不变量校验：不抢占原 >=1.82 正式单、不被未达标废单遮挡、档位标为常规精选，且生产与评测逐键一致。"""
    from core.picks_common import split_daily_tiers

    active = _active()
    active["thresholds"]["regular"] = 1.82
    floors = {"全场客队角球*": 1.55, "半场客队角球*": 1.55}
    rows = [
        # 场 1：原 >=1.82 牌单必须胜出，绝不被同场 1.75 客队角球* 抢占
        {**_candidate(1, "全场大小牌", 1.90), "mcat": "card", "market_key": "card_line"},
        {**_candidate(1, "全场客队角球*", 1.75), "mcat": "corner", "market_key": "away_corner_ft"},
        # 场 2：最高分 1.78 牌单未过 1.82，次高 1.57 半场客队角球* 达 1.55 应补漏放行且标为常规精选
        {**_candidate(2, "全场大小牌", 1.78), "mcat": "card", "market_key": "card_line"},
        {**_candidate(2, "半场客队角球*", 1.57), "mcat": "corner", "market_key": "away_corner_h1"},
        # 场 3：1.65 半场主队角球* 未在降档列表内，不应放行进正式池（应落入参考档）
        {**_candidate(3, "半场主队角球*", 1.65), "mcat": "corner", "market_key": "home_corner_h1"},
        # 场 4：1.54 客队角球* 低于 1.55，不应放行
        {**_candidate(4, "全场客队角球*", 1.54), "mcat": "corner", "market_key": "away_corner_ft"},
    ]
    frame = pd.DataFrame(rows)
    core, refs, _ = split_daily_tiers(
        frame, score_col="score", thresholds=active["thresholds"],
        watchlist_top_n=0, match_cap=1, market_regular_thresholds=floors,
    )
    assert core["match_id"].tolist() == [1, 2]
    assert core["market"].tolist() == ["全场大小牌", "半场客队角球*"]
    assert core["decision_type"].tolist() == ["official_pick", "official_pick"]
    assert core["signal_tier"].tolist() == ["常规精选", "常规精选"]
    assert core["stake_units"].tolist() == [1.0, 1.0]
    assert refs["match_id"].tolist() == [3]

    # 校验 eval_benchmark._select_variants 与 select_picks / split_daily_tiers 逐键一致
    batched = benchmark._select_variants(
        frame, active, [("live", "score_zpen_015", frozenset())],
        score_min=1.82, market_regular_thresholds=floors,
    )["live"]
    direct = benchmark.select_picks(
        frame, active, score_col="score_zpen_015", watchlist=set(),
        market_regular_thresholds=floors,
    )
    assert batched["match_id"].tolist() == [1, 2]
    assert batched["market"].tolist() == ["全场大小牌", "半场客队角球*"]
    assert direct["match_id"].tolist() == batched["match_id"].tolist()
    assert direct["market"].tolist() == batched["market"].tolist()
