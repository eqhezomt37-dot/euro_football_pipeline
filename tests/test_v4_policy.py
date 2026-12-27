"""V4 五产品策略逐键 A/A 合同测试。"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from core.picks_common import split_daily_tiers
from model.core.postprocess import apply_zpen as legacy_apply_zpen
from model.core.selector import SelectorPolicy, filter_eligible_candidates, select_official_picks
from model.pipelines.predict_addons import (
    build_jc_parlays_rule_b,
    select_ww_win_dd_v2,
    solve_rj9_multi_rects,
    solve_sfc14_rect1,
)
from products.policy import (
    Big5EarlyPolicy,
    Big5LivePolicy,
    JCPolicy,
    is_derived_corner_mask,
    ZCPolicy,
    apply_zpen,
    run_big5_early_policy,
    run_big5_live_policy,
    run_jc_policy,
    run_ww_policy,
    run_zc_policy,
    settle_jc_ticket,
    settle_market_rows,
    settle_ww_pick,
    settle_zc_match,
    validate_no_open_season_leak,
)


def big5_panel() -> pd.DataFrame:
    """可重复的 Big5 面板，含早盘推算角及临场客角补漏边界。"""
    return pd.DataFrame([
        {"match_id": 1001, "round_no": 8, "hk_odds": .80, "season": "2024-25", "pool": "all_20", "is_star": 0, "market": "goal_ft", "market_key": "goal_ft", "mcat": "goal", "kind": "total", "is_half": 0, "side_tag": "over", "line": 2.5, "score": 1.90, "price_origin": "observed"},
        {"match_id": 1001, "round_no": 8, "hk_odds": .82, "season": "2024-25", "pool": "all_20", "is_star": 0, "market": "全场客队角球*", "market_key": "away_corner_ft", "mcat": "corner", "kind": "total", "is_half": 0, "side_tag": "over", "line": 4.5, "score": 1.60, "price_origin": "observed"},
        {"match_id": 1002, "round_no": 9, "hk_odds": .80, "season": "2024-25", "pool": "all_20", "is_star": 0, "market": "全场客队角球*", "market_key": "away_corner_ft", "mcat": "corner", "kind": "total", "is_half": 0, "side_tag": "over", "line": 4.5, "score": 1.60, "price_origin": "observed"},
        {"match_id": 1003, "round_no": 9, "hk_odds": .90, "season": "2024-25", "pool": "all_20", "is_star": 0, "market": "corner_ft", "market_key": "corner_ft", "mcat": "corner", "kind": "total", "is_half": 0, "side_tag": "over", "line": 9.5, "score": 2.10, "price_origin": "model_derived", "is_star": 1},
        {"match_id": 1004, "round_no": 4, "hk_odds": .90, "season": "2024-25", "pool": "all_20", "is_star": 0, "market": "goal_ft", "market_key": "goal_ft", "mcat": "goal", "kind": "total", "is_half": 0, "side_tag": "over", "line": 2.5, "score": 2.40, "price_origin": "observed"},
    ])


class Big5PolicyTests(unittest.TestCase):
    def test_corner_mask_agrees_with_both_frozen_interfaces_after_reindex(self):
        from model.core.selector import is_derived_corner_mask as positional_mask
        from model.pipelines.predict_daily import _is_derived_corner_mask as indexed_mask

        frame = big5_panel().set_axis([107, 12, 95, 44, 23]).iloc[[3, 0, 2, 1]]
        actual = is_derived_corner_mask(frame)
        pd.testing.assert_series_equal(actual, indexed_mask(frame), check_names=False)
        np.testing.assert_array_equal(actual.to_numpy(), positional_mask(frame))
        self.assertEqual(frame.loc[actual].index.tolist(), [44])

    def test_early_matches_selector_and_split_contract(self):
        panel = big5_panel()
        expected_input = panel.loc[panel.round_no.ge(5) & panel.hk_odds.ge(.76)].copy()
        expected_input = expected_input.loc[~expected_input.match_id.eq(1003)]
        expected_input["score"] = legacy_apply_zpen(expected_input, "score", .30)
        policy = SelectorPolicy(regular_threshold=1.85, min_season_round=5, min_hk=.76, drop_derived_corner=True)
        expected = select_official_picks(expected_input, score_col="score", policy=policy, prepared=True)
        expected_split = split_daily_tiers(expected_input, thresholds={"regular": 1.85})

        actual = run_big5_early_policy(panel, config=Big5EarlyPolicy())
        self.assertEqual(actual["official"]["match_id"].tolist(), expected.match_id.tolist())
        self.assertEqual(actual["official"]["market_key"].tolist(), expected.market_key.tolist())
        self.assertEqual(actual["official"]["match_id"].tolist(), expected_split[0].match_id.tolist())
        self.assertNotIn(1003, actual["eligible"].match_id.tolist())
        self.assertFalse(actual["official"].market_key.str.contains("away_corner").any())
        self.assertEqual(actual["official"]["match_id"].tolist(), [1001])

    def test_live_corner_floor_only_fills_empty_match(self):
        panel = big5_panel()
        panel = filter_eligible_candidates(panel, pool="all_20", min_season_round=5, min_hk=.76)
        panel["score"] = legacy_apply_zpen(panel, "score", .15)
        expected = select_official_picks(
            panel, score_col="score",
            policy=SelectorPolicy(regular_threshold=1.82, min_season_round=5, min_hk=.76,
                                  market_regular_thresholds={"全场客队角球*": 1.55}),
            prepared=True,
        )
        actual = run_big5_live_policy(big5_panel(), config=Big5LivePolicy())
        self.assertEqual(actual["official"]["match_id"].tolist(), expected.match_id.tolist())
        self.assertEqual(actual["official"]["market_key"].tolist(), expected.market_key.tolist())
        self.assertIn((1001, "goal_ft"), list(zip(actual["official"].match_id, actual["official"].market_key)))
        self.assertIn((1002, "away_corner_ft"), list(zip(actual["official"].match_id, actual["official"].market_key)))
        self.assertNotIn(1001, actual["official"].loc[actual["official"].market_key.eq("away_corner_ft"), "match_id"].tolist())

    def test_big5_zpen_wrapper_matches_legacy(self):
        panel = big5_panel().iloc[:2].copy()
        expected = legacy_apply_zpen(panel, "score", .15)
        actual = apply_zpen(panel, "score", .15)
        np.testing.assert_allclose(actual.score, expected)


class AddonPolicyTests(unittest.TestCase):
    def setUp(self):
        self.candidates = [
            {"match_id": "m1", "round_no": 8, "p7": [.04, .04, .04, .10, .12, .33, .33], "b365_h": 1.60, "b365_d": 3.5, "b365_a": 5.0, "ah_line": -1.0, "had_h": 1.50, "lh_mkt": 1.5, "la_mkt": .8},
            {"match_id": "m2", "round_no": 9, "p7": [.34, .10, .04, .10, .10, .20, .12], "b365_h": 2.0, "b365_d": 3.2, "b365_a": 3.8, "ah_line": 0.0, "had_a": 1.70, "lh_mkt": 1.3, "la_mkt": 1.2},
            {"match_id": "m3", "round_no": 10, "p7": [.20, .10, .04, .10, .10, .20, .26], "had_h": 1.40, "had_d": 3.1, "had_a": 5.0, "hhad_h": 3.5, "hhad_d": 3.3, "hhad_a": 1.45, "hhad_goal_line": -1},
        ]

    def test_ww_selection_and_90_minute_settlement(self):
        expected = select_ww_win_dd_v2(self.candidates)
        actual = run_ww_policy(self.candidates)
        self.assertEqual(actual, expected)
        self.assertTrue(actual, "合成 WW 面板应覆盖至少一张现役规则入选票")
        for pick in actual:
            score = (2, 1) if pick["option"] in {"win_home", "dd_home"} else (1, 2)
            direct_won = ((pick["option"] == "win_home" and score[0] > score[1]) or
                          (pick["option"] == "win_away" and score[0] < score[1]) or
                          (pick["option"] == "dd_home" and score[0] - score[1] in (0, 1)) or
                          (pick["option"] == "dd_away" and score[0] - score[1] in (0, -1)))
            settled = settle_ww_pick(pick, score)
            self.assertEqual(settled["result"], "won" if direct_won else "lost")
            self.assertEqual(settled["pnl_u"], round(pick["display_odds"] - 1, 3) if direct_won else -1.0)

    def test_jc_tickets_and_90_minute_settlement(self):
        expected = build_jc_parlays_rule_b(self.candidates)
        actual = run_jc_policy(self.candidates, config=JCPolicy())
        self.assertEqual(actual, expected)
        self.assertTrue(actual, "合成 JC 面板应覆盖至少一张现役规则 B 票")
        for ticket in actual:
            scores = {ticket["legs"][0]["match_id"]: (2, 0), ticket["legs"][1]["match_id"]: (0, 1)}
            settled = settle_jc_ticket(ticket, scores)
            self.assertEqual([leg["match_id"] for leg in settled["legs"]], [leg["match_id"] for leg in ticket["legs"]])
            direct_wins = []
            for leg in ticket["legs"]:
                home, away = scores[leg["match_id"]]
                gd, goal_line, option = home - away, int(leg.get("goal_line") or 0), leg["option"]
                direct_wins.append((option == "had_h" and gd > 0) or (option == "had_a" and gd < 0)
                                   or (option == "hhad_h" and gd + goal_line > 0)
                                   or (option == "hhad_a" and gd + goal_line < 0)
                                   or (option == "double_draw" and (gd == 0 or gd + goal_line == 0)))
            expected_result = "lost" if not all(direct_wins) else "won"
            self.assertEqual(settled["result"], expected_result)
            self.assertEqual(settled["pnl_u"], -1.0 if expected_result == "lost" else round(ticket["combined_odds"] - 1, 3))

    def test_zc_completeness_gate_budget_and_official_result(self):
        probs = [(.55, .25, .20), (.48, .30, .22), (.60, .23, .17), (.44, .32, .24),
                 (.51, .27, .22), (.58, .24, .18), (.47, .31, .22), (.53, .26, .21),
                 (.49, .29, .22), (.56, .25, .19), (.46, .30, .24), (.52, .28, .20),
                 (.57, .24, .19), (.50, .27, .23)]
        cfg = ZCPolicy(rj9_top50_threshold=0.0, sfc14_top50_threshold=0.0)
        actual = run_zc_policy(probs, config=cfg)
        self.assertEqual(actual["rj9"], solve_rj9_multi_rects(probs, cfg.rj9_budget, cfg.rj9_max_slips))
        self.assertEqual(actual["sfc14"], solve_sfc14_rect1(probs, cfg.sfc14_budget))
        with self.assertRaises(ValueError):
            run_zc_policy(probs[:-1], config=cfg)
        blocked = run_zc_policy(probs, config=ZCPolicy(rj9_top50_threshold=1.01, sfc14_top50_threshold=1.01))
        self.assertIsNone(blocked["rj9"])
        self.assertIsNone(blocked["sfc14"])
        self.assertFalse(blocked["rj9_pass"])
        self.assertEqual(settle_zc_match({"selected": ("3", "1")}, "3")["hit"], True)
        self.assertEqual(settle_zc_match({"selected": ("0",)}, "1")["hit"], False)

    def test_common_market_settlement_delegates_90_minute_contract(self):
        pick = {"match_id": "fixture-1", "mcat": "goal", "kind": "total", "side_tag": "over", "exec_line": 2.5, "is_half": False}
        settled = settle_market_rows([pick], {"fixture-1": {"actual_home_score": 2, "actual_away_score": 1}})
        self.assertEqual(settled[0]["unit"], 1.0)
        self.assertEqual(settled[0]["actual_metric_value"], 3)

    def test_open_season_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_no_open_season_leak(["2024-25", "2026-27"], ["2023-24", "2024-25", "2025-26"])
        self.assertEqual(validate_no_open_season_leak(["2024-25"], ["2023-24", "2024-25", "2025-26"]), ("2024-25",))


# 基准时刻是 2025-02-01 20:00 北京时间；偏移均以分钟表示。
ONLINE_AT = pd.Timestamp("2025-02-01T12:00:00Z")


def online_row(match_id, minute, score, key=None, **updates):
    return {"match_id": np.int64(match_id), "opportunity_key": key or f"pick-{match_id}",
            "ev_unit": score, "kickoff_utc": ONLINE_AT + pd.Timedelta(minutes=minute + 20),
            "eligible": True, "label_available_at": pd.NaT, "model_id": "fixture-v1", **updates}


def online(rows, mode="live_wave", **opts):
    from products.policy import select_v4_online

    # 空波次也携带相同的输入 Schema。
    frame = pd.DataFrame(rows) if rows else pd.DataFrame([online_row(1, 0, 0)]).iloc[:0]
    # 固定夹具的模型身份独立于历史行，不能从 history 反推期望值。
    opts.setdefault("model_id", "fixture-v1")
    return select_v4_online(frame, mode=mode, **opts)


class OnlinePolicyTests(unittest.TestCase):
    def test_fixed_cap_stable_ties_and_int64(self):
        # 相邻的大整数连 float64 都无法逐个精确表示，排序不能用浮点 ID。
        lo = 2**53
        rows = [online_row(lo + 1, 0, .5, "c"), online_row(lo, 0, .5, "b"),
                online_row(lo, 0, .5, "a"), online_row(lo + 2, 0, .5, "d")]
        for ordered in (rows, rows[::-1], rows[2:] + rows[:2]):
            picks, _ = online(ordered, cap=2, hard_cap=3)
            self.assertEqual(picks["opportunity_key"].tolist(), ["a", "c"])
            self.assertEqual(picks["match_id"].tolist(), [lo, lo + 1])
            self.assertEqual(picks["match_id"].dtype, np.dtype("int64"))

    def test_density_uses_known_fixtures_not_candidate_count_and_respects_hard_cap(self):
        rows = [online_row(i, 0, 1 - i / 100) for i in range(1, 5)]
        for n, expected in ((4, 1), (8, 2), (16, 3)):
            # 所有分支候选评分完全相同；新增的是已知赛程空位，而不是未来高分。
            plan = {"2025-02-01": [ONLINE_AT] * 4 + [ONLINE_AT + pd.Timedelta(hours=1)] * (n - 4)}
            picks, meta = online(rows, cap=3, hard_cap=3, density_per_slot=4, schedule=plan)
            self.assertEqual(picks["match_id"].tolist(), list(range(1, expected + 1)))
            self.assertEqual(meta["waves"][0]["cap"], expected)

    def test_dynamic_quality_can_wait_then_accept_without_filling_quota(self):
        mature = ONLINE_AT - pd.Timedelta(minutes=1)
        hist = pd.DataFrame([online_row(90 + i, -1440, x, label_available_at=mature)
                             for i, x in enumerate((.1, .3, .5, .9))])
        times = [ONLINE_AT + pd.Timedelta(hours=i) for i in range(4)]
        opts = dict(cap=1, hard_cap=1, dynamic_quality=True, history=hist,
                    schedule={"2025-02-01": times})
        # 4 个机会抢 1 个名额时，成熟样本的 q75=.6；剩最后一场，q25=.25 仍是下限。
        rows = [online_row(1, 0, .4), online_row(4, 180, .4)]
        got, meta = online(rows, **opts)
        self.assertEqual(got["match_id"].tolist(), [4])
        self.assertAlmostEqual(meta["waves"][0]["threshold"], .6)
        self.assertAlmostEqual(meta["waves"][-1]["threshold"], .25)
        weak, _ = online([rows[0], dict(rows[1], ev_unit=.24)], **opts)
        self.assertTrue(weak.empty)
        # 最后一场尚未到达时，也不能从可见候选行数推断剩余赛程。
        prefix, before = online(rows[:1], **opts)
        self.assertTrue(prefix.empty)
        self.assertEqual(meta["waves"][0]["threshold"], before["waves"][0]["threshold"])

    def test_q25_expanding_and_finite_history_are_not_the_same_recipe(self):
        rows = [online_row(1, 0, .4)]
        history = pd.DataFrame([online_row(2, -3 * 1440, .1, label_available_at=ONLINE_AT - pd.Timedelta(days=2)),
                                online_row(3, -600, .7, label_available_at=ONLINE_AT - pd.Timedelta(hours=2))])
        expanding, all_waves = online(rows, history=history)
        recent, one_day = online(rows, history=history, history_days=1)
        self.assertAlmostEqual(all_waves["waves"][0]["q25"], .25)
        self.assertAlmostEqual(one_day["waves"][0]["q25"], .7)
        self.assertEqual(expanding["match_id"].tolist(), [1])
        self.assertTrue(recent.empty)

    def test_fixed_quantiles_hand_calculated_and_q25_default_parity(self):
        mature = ONLINE_AT - pd.Timedelta(minutes=1)
        history = pd.DataFrame([online_row(90 + i, -1440, x, label_available_at=mature)
                                for i, x in enumerate((.125, .375, .625, .875))])
        rows = [online_row(i, 0, x) for i, x in enumerate((.5, .44, .4), 1)]
        default, before = online(rows, history=history)
        explicit, after = online(rows, history=history, q_quantile=.25)
        pd.testing.assert_frame_equal(default, explicit, check_exact=True)
        self.assertEqual(before, after)  # 包含全部回执字段而非只比较选单数。
        for q, threshold, ids in ((.25, .3125, [1, 2, 3]), (.4, .425, [1, 2]), (.5, .5, [1])):
            picks, meta = online(rows, history=history, q_quantile=q, cap=8, hard_cap=8)
            self.assertEqual(picks.match_id.tolist(), ids)
            for record in (meta, meta["waves"][0]):
                self.assertEqual(record["q_quantile"], q)
                self.assertAlmostEqual(record["q_threshold"], threshold)
            self.assertEqual(meta["waves"][0]["q25"], .3125)
            self.assertAlmostEqual(meta["waves"][0]["threshold"], threshold)

    def test_invalid_quantile_fails_closed_even_if_disabled_or_no_history(self):
        from products.policy import prior_positive_ev_q25

        for q in (0., 1., -.1, True, np.bool_(False), float("nan"), float("inf"), "0.4"):
            with self.subTest(q=repr(q)):
                with self.assertRaisesRegex(ValueError, "q_quantile"):
                    online([], q25_mode="disabled", q_quantile=q)
                with self.assertRaisesRegex(ValueError, "q_quantile"):
                    prior_positive_ev_q25(pd.DataFrame(), ONLINE_AT, q_quantile=q)

    def test_early_batch_uses_one_1900_anchor_instead_of_live_arrival_order(self):
        rows = [online_row(1, 0, .20), online_row(2, 60, .90)]
        early, em = online(rows, mode="early_batch", cap=1)
        live, lm = online(rows, cap=1)
        self.assertEqual((early["match_id"].tolist(), live["match_id"].tolist()), ([2], [1]))
        self.assertEqual(pd.Timestamp(early.iloc[0]["decision_at"]), pd.Timestamp("2025-02-01T11:00:00Z"))
        self.assertFalse(em["is_hindsight_oracle"] or lm["is_hindsight_oracle"])

    def test_early_batch_accepts_1855_and_rejects_after_1900(self):
        planned = pd.Timestamp("2025-02-01T11:00:00Z")
        early = online([online_row(1, 0, .8, decision_at=planned - pd.Timedelta(minutes=5))],
                       mode="early_batch")
        late = online([online_row(2, 0, .8, decision_at=planned + pd.Timedelta(minutes=1))],
                      mode="early_batch")
        self.assertEqual(early[0]["match_id"].tolist(), [1])
        self.assertTrue(late[0].empty)

    def test_water_gates_allow_empty_filtered_pools_but_fail_closed_for_live_rows(self):
        candidate = online_row(1, 0, .8, hk_odds=.8)
        empty = online([], q25_mode="disabled")
        picks, _ = online([candidate], history=empty[0], history_water_min=.6, exec_water_min=.7)
        self.assertEqual(picks["match_id"].tolist(), [1])
        none, _ = online([], history=empty[0], history_water_min=.6, exec_water_min=.7)
        self.assertTrue(none.empty)

        cancelled = dict(online_row(2, 0, .8, hk_odds=np.nan), status="cancelled")
        filtered, _ = online([cancelled], history=empty[0], history_water_min=.6, exec_water_min=.7)
        self.assertTrue(filtered.empty)
        for bad in (online_row(3, 0, .8), online_row(4, 0, .8, hk_odds=np.nan)):
            with self.subTest(match_id=int(bad["match_id"])), self.assertRaisesRegex(ValueError, "hk_odds"):
                online([bad], exec_water_min=.7)

    def test_history_model_binding_column_fails_closed(self):
        ready = ONLINE_AT - pd.Timedelta(minutes=1)
        candidate = online_row(1, 0, .8)
        for column in ("model_id", "model_recipe_id"):
            history = pd.DataFrame([online_row(90, -500, .4, label_available_at=ready, **{column: "old"})])
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, "history .* does not match model_id"):
                online([candidate], history=history, model_id="new")

    def test_external_history_requires_independent_expected_and_observed_ids(self):
        row = online_row(1, 0, .8)
        hist = pd.DataFrame([online_row(90, -500, .4), online_row(91, -500, .6)])
        no_id = hist.drop(columns="model_id")
        wrong = hist.assign(model_id=["fixture-v1", "other"])
        missing = hist.assign(model_id=pd.array(["fixture-v1", None], dtype="string"))
        for bad, opts in (
            (no_id, {}), (no_id, {"history_model_id": "fixture-v1"}),  # 两个相同字符串不能自证
            (hist, {"model_id": None}), (hist, {"model_id": " "}), (wrong, {}), (missing, {}),
            (hist.assign(model_recipe_id=["fixture-v1", "other"]), {}),
            (hist.assign(model_recipe_id=["fixture-v1", None]), {}),
        ):
            with self.subTest(options=opts, columns=tuple(bad.columns)), self.assertRaisesRegex(ValueError, "model"):
                online([row], history=bad, **opts)
        for valid in (hist, hist.rename(columns={"model_id": "model_recipe_id"}),
                      hist.assign(model_recipe_id="fixture-v1")):
            picks, _ = online([row], history=valid)
            self.assertEqual(picks.match_id.tolist(), [1])

    def test_history_unit_changes_population_and_reports_unique_matches(self):
        ready = ONLINE_AT - pd.Timedelta(minutes=1)
        hist = pd.DataFrame([
            online_row(90, -500, .10, "a", label_available_at=ready),
            online_row(90, -500, .90, "b", label_available_at=ready),
            online_row(90, -400, .70, "d", label_available_at=ready),
            online_row(91, -300, .50, "c", label_available_at=ready),
        ])
        row = online_row(1, 0, .8)
        _, best = online([row], history=hist, history_unit="wave_fixture_best")
        _, rows = online([row], history=hist, history_unit="opportunity_row")
        self.assertEqual(best["waves"][0]["history_n"], 3)
        self.assertEqual(best["waves"][0]["history_unique_matches"], 2)
        self.assertEqual(rows["waves"][0]["history_n"], 4)
        self.assertNotEqual(best["waves"][0]["q_threshold"], rows["waves"][0]["q_threshold"])

    def test_execution_water_does_not_change_history_reference_pool(self):
        ready = ONLINE_AT - pd.Timedelta(minutes=1)
        hist = pd.DataFrame([online_row(90 + i, -500, x, label_available_at=ready, hk_odds=.7)
                             for i, x in enumerate((.2, .4, .6, .8))])
        rows = [online_row(1, 0, .7, hk_odds=.8), online_row(2, 60, .9, hk_odds=.5)]
        _, loose = online(rows, history=hist, history_water_min=.65, exec_water_min=.4)
        _, strict = online(rows, history=hist, history_water_min=.65, exec_water_min=.75)
        for a, b in zip(loose["waves"], strict["waves"]):
            for key in ("history_n", "history_unique_matches", "history_keys_sha256", "q_threshold"):
                self.assertEqual(a[key], b[key])

    def test_history_clock_conflict_missing_label_and_model_scale_fail_closed(self):
        ready = ONLINE_AT - pd.Timedelta(minutes=1)
        hist = [online_row(90, -500, .4, "a", label_available_at=ready),
                online_row(90, -500, .5, "b", label_available_at=ready + pd.Timedelta(seconds=1))]
        with self.assertRaisesRegex(ValueError, "conflicting history clocks"):
            online([online_row(1, 0, .8)], history=pd.DataFrame(hist))
        hist = pd.DataFrame([online_row(91, -500, .4, label_available_at=pd.NaT)])
        _, info = online([online_row(1, 0, .8)], history=hist)
        self.assertEqual(info["waves"][0]["history_n"], 0)
        with self.assertRaisesRegex(ValueError, "model_id"):
            online([online_row(1, 0, .8)], history=hist, model_id="new", history_model_id="old")

    def test_warmup_no_action_and_prior_mature_window_limit(self):
        ready = ONLINE_AT - pd.Timedelta(minutes=1)
        history = pd.DataFrame([
            online_row(91, -500, .8, label_available_at=ready, window_id=1),
            online_row(92, -400, .4, label_available_at=ready, window_id=2),
        ])
        row = [online_row(1, 0, .6, window_id=3)]
        cold, meta = online(row, history=history.iloc[:0], warmup_action="no_action")
        self.assertTrue(cold.empty)
        _, recent = online(row, history=history, history_scope="prior_mature_windows",
                           history_lookback_windows=1)
        self.assertEqual(recent["waves"][0]["history_n"], 1)
        self.assertAlmostEqual(recent["waves"][0]["q_threshold"], .4)

    def test_overlapping_history_is_deduplicated_and_conflicts_are_rejected(self):
        first = online_row(10, 0, .4, "same", label_available_at=ONLINE_AT + pd.Timedelta(minutes=180))
        later = online_row(11, 300, .8, "later")
        _, info = online([first, later], history=pd.DataFrame([first]))
        self.assertEqual(info["waves"][1]["history_n"], 1)
        conflict = dict(first, ev_unit=.9)
        with self.assertRaisesRegex(ValueError, "conflicting opportunity history"):
            online([first, later], history=pd.DataFrame([conflict]))

    def test_same_match_competition_is_separate_from_capacity_rejection(self):
        rows = [online_row(1, 0, .9, "a"), online_row(1, 0, .8, "b"),
                online_row(2, 0, .7, "c"), online_row(3, 0, .6, "d")]
        picks, info = online(rows, cap=1, hard_cap=1, q25_mode="disabled")
        self.assertEqual(picks["opportunity_key"].tolist(), ["a"])
        rejected = info["waves"][0]["rejected_counts"]
        self.assertEqual(rejected["same_match"], 1)
        self.assertEqual(rejected["cap"], 2)


if __name__ == "__main__":
    unittest.main()



