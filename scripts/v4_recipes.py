"""V4 研究配方。只存可直接写入 JSON 回执的数据，保留原始臂名和列顺序。"""

THEORY = "B04_B_5state_init_score"
EMPIRICAL = "B04_C_hist_freq_prior_resid_xgb"
DUAL = {"lightgbm": THEORY, "xgboost": EMPIRICAL}
SEEDS = [42, 2024, 7, 100, 2025]
POLICY = dict(ev_gt=.10, hk_min=.70, days=60, quantile=.70, cap=.30)
BASEGATE = (POLICY["ev_gt"], POLICY["quantile"], POLICY["cap"])
KEY = ["match_id", "market_key", "side_tag", "line", "price_origin"]
PROVENANCE_COLS = [
    "price_origin", "quote_timing", "source_bookmaker", "quote_bookmaker", "quote_time",
    "quote_timestamp", "has_crown_parent", "quote_price_kind", "fixture_uses_close_proxy",
    "has_titan_close_parent", "referee_valid", "evidence_scope",
]
META = [
    "match_id", "market_key", "side_tag", "line", "is_star", "price_origin", "season", "kind",
    "mcat", "market", "is_half", "kickoff_utc", "decision_at", "label_available_at", "hk_odds",
    "unit", "y_unb", "league", "team_played_min", "pool_tag"
]
PACKET_META = list(dict.fromkeys(META + ["pair_id", "eligible", "referee_valid", "window_id"] +
    PROVENANCE_COLS + ["shift_unit", "shift_line", "shift_hk", "legal_mask", "sales_day",
    "opportunity_key", "pure_unit", "pnl_w", "unbeaten", "hit", "_decision", "_ready", "partition"]))

FEATURES_51 = [
    "margin_mean", "margin_sharpe", "margin_r3", "tgt_margin_sharpe", "line_adv", "tgt_unit_mean",
    "is_max100", "r3_unit_min", "water_edge_eff", "mkt_water_skew", "imp_1x2_h_prob",
    "imp_1x2_d_prob", "imp_1x2_gap", "xm_hcap_cor_dir", "xm_cor_to_goal", "xm_half_cor_ratio",
    "ev11_rate_edge", "ev11_r5_edge", "sos_edge_all", "xg_edge_all", "luck_overperf", "pts_gap_dir",
    "rank_diff_dir", "relegation_pressure_dir", "euro_race_dir", "rest_days_dir", "games_7d_dir",
    "games_14d_dir", "fifa_callups_dir", "fifa_starters_dir", "fifa_longhaul_dir", "fifa_mins_dir",
    "ref_cards_bayes", "ref_cards_r5", "ref_home_bias_dir", "ref_fouls_bayes", "card_ref_inter",
    "card_clash_edge", "ref_mkt_unit", "new_coach_w5_dir", "continuity_w_dir",
    "live_xi_overlap_dir", "live_unexpected_out_dir", "live_unexpected_in_dir", "live_gk_chg_dir",
    "live_xi_foul_dir", "live_xi_cards_dir", "live_xi_mins_share_dir", "state_adj_event_edge",
    "state_adj_corner_shift", "ad_event_edge"
]
WATER = ("water_edge_eff", "mkt_water_skew")
DYNAMIC = ("quote_age_min", "early_to_t20_line_delta", "early_to_t20_water_delta")
DORMANT = ("ppda_edge","field_tilt_edge","box_touches_edge","xg_edge_r5","ev11_h1_ratio_edge",
           "ev11_late_push_edge","cond_style_edge","sandwich_euro_dir",
           "is_int_line","is_quarter_line","ref_cards_std","ref_red_rate")

# 一律在实际送入学习器的特征名上验，不因原始底表含未消费的审计字段而误拒整表。
def check_train_features(cols):
    banned=[c for c in cols if c.startswith(("tm_injury_", "tm_fresh_injury_", "tm_susp_"))]
    if banned:
        raise ValueError("禁止动态历史伤停列入模：" + ", ".join(banned))


# R0 只用盘口与固定类别，water_edge_eff 含球队历史。
MARKET_X = ("line", "eff_line", "hk_odds", "opp_hk_odds", "is_half", "is_star",
            "is_int_line", "is_quarter_line", "mkt_water_skew",
            "imp_1x2_h_prob", "imp_1x2_d_prob", "imp_1x2_gap", "open_bm_spread",
            "open_line_shift_abs", "quote_age_min", "early_to_t20_line_delta",
            "early_to_t20_water_delta")
MARKETS = ("goal", "corner", "card")
ONE_HOT = (("mcat", MARKETS), ("kind", ("hcap", "total", "team_total")),
           ("side_tag", ("home", "away", "over", "under")))
R0_FEATURES = list(MARKET_X) + [col+"_"+v for col, values in ONE_HOT for v in values]

COMMON = dict(features=FEATURES_51, seeds=SEEDS, priors=DUAL, policy=POLICY,
              missing="v4.native_missing.v1", provenance=PROVENANCE_COLS)
# 冻结参照的牌专头覆盖双树牌预测。六窗锚点的牌头独立训练双树。
V4_LOCKED_51F_31W = dict(COMMON, name="V4_LOCKED_51F_31W", windows=31,
    heads=[[list(MARKETS), 36], [["card"], 36]],
    card_override=dict(model="C_resid_reg_xgb", priors={"xgboost": "smooth"}, seeds=[42]))

SPLIT_60 = [[["goal"], 60], [["corner"], 60], [["card"], 36]]
SPLIT_48 = [[["goal"], 48], [["corner"], 48], [["card"], 36]]
REBUILD = dict(COMMON, windows=6, heads=SPLIT_60, card_override=None)
# M1 的历史执行合同是 60/60/36；48/48/36 对照对应诊断 M1a。
V4_REBUILD_6W = {
    "A0_51f_v3_base": dict(REBUILD, name="A0_anchor", heads=[[["goal", "corner"], 48], [["card"], 36]]),
    "M1_split3_60m": dict(REBUILD, name="M1_split_60m"),
    "M2_split3_60m_cat": dict(REBUILD, name="M2_catboost", priors=dict(DUAL, catboost=THEORY)),
    "P1_prior_b04c": dict(REBUILD, name="P1_emp_prior", priors=dict.fromkeys(DUAL, EMPIRICAL)),
    "P2_prior_free_cat": dict(REBUILD, name="P2_no_prior", priors=dict.fromkeys([*DUAL, "catboost"], "none")),
    "D1_water_bin05": dict(REBUILD, name="D1_water_desens", bin_width=.05, bin_columns=list(WATER)),
    "D2_zero_water_skew": dict(REBUILD, name="D2_compact", zero_column="mkt_water_skew"),
    "F1_dormant_plus_dyn": dict(REBUILD, name="L1_dynamic", optional=list(DORMANT), dynamic=list(DYNAMIC)),
}
# 新臂显式点名才运行。与 A0 共用窗口、种子、特征顺序和分头，各臂只改一个因素。
ANCHOR = V4_REBUILD_6W["A0_51f_v3_base"]
BUCKET_PRIOR = "B04_C_mcat_half_mask_shrunk"
PRIOR_STRENGTH = 12.   # 等价 12 个父桶样本，预先固定，不根据验证/压力季调节。
EV_FLOORS = (.06, .08, .10, .12)
GRID_RANKINGS = ("ev", "p_nb", .1, .25, .5)
# Historical arm label Slim38F is retained; the registered contract has 39 columns.
SLIM_DROP = (
    "live_unexpected_out_dir", "live_unexpected_in_dir", "is_max100", "water_edge_eff",
    "imp_1x2_gap", "fifa_callups_dir", "fifa_starters_dir", "fifa_mins_dir",
    "pts_gap_dir", "relegation_pressure_dir", "tgt_margin_sharpe", "games_7d_dir",
)
SLIM_FEATURES = [c for c in FEATURES_51 if c not in SLIM_DROP]
CORE_KEEP = (
    "margin_mean", "margin_sharpe", "line_adv", "tgt_unit_mean", "mkt_water_skew",
    "imp_1x2_h_prob", "imp_1x2_d_prob", "xm_hcap_cor_dir", "xm_cor_to_goal",
    "xm_half_cor_ratio", "sos_edge_all", "luck_overperf", "rank_diff_dir",
    "games_14d_dir", "ref_cards_bayes", "ref_home_bias_dir", "card_ref_inter",
    "ref_mkt_unit", "new_coach_w5_dir", "live_xi_overlap_dir", "live_xi_foul_dir",
    "live_xi_cards_dir", "live_xi_mins_share_dir", "state_adj_event_edge",
    "state_adj_corner_shift", "ad_event_edge",
)
CORE_FEATURES = [c for c in FEATURES_51 if c in CORE_KEEP]
CENTER_15 = (
    "imp_1x2_h_prob", "imp_1x2_d_prob", "xm_cor_to_goal", "xm_half_cor_ratio",
    "xg_edge_all", "rest_days_dir", "games_14d_dir", "ref_cards_bayes",
    "ref_cards_r5", "ref_fouls_bayes", "continuity_w_dir", "live_xi_overlap_dir",
    "live_xi_foul_dir", "live_xi_cards_dir", "live_xi_mins_share_dir",
)
CENTER_HCAP_MATCH_7 = (
    "imp_1x2_h_prob", "imp_1x2_d_prob", "xm_cor_to_goal", "xm_half_cor_ratio",
    "ref_cards_bayes", "ref_cards_r5", "ref_fouls_bayes",
)
PLUS_READY = (
    "early_to_t20_water_delta", "ppda_edge", "box_touches_edge", "field_tilt_edge",
    "is_half", "is_star", "is_int_line", "season_round",
)
EXTRA_REBUILD = {
    "R0_market_only": dict(ANCHOR, name="R0_market_only", features=R0_FEATURES, one_hot=True),
    "Slim38F_dyn3": dict(ANCHOR, name="Slim38F_dyn3", features=SLIM_FEATURES+list(DYNAMIC), margin_sharpe_clip=[-3.,3.]),
    "M1a_split3_48m": dict(ANCHOR, name="M1a_split3_48m", heads=SPLIT_48),
    "Slim38F_D1_bin05": dict(ANCHOR, name="Slim38F_D1_bin05", features=SLIM_FEATURES,
        margin_sharpe_clip=[-3.,3.], bin_width=.05, bin_columns=["mkt_water_skew"]),
    "Slim38F_D2_zero_water": dict(ANCHOR, name="Slim38F_D2_zero_water", features=SLIM_FEATURES,
        margin_sharpe_clip=[-3.,3.], zero_column="mkt_water_skew"),
    "Core26F": dict(ANCHOR, name="Core26F", features=CORE_FEATURES, margin_sharpe_clip=[-3., 3.]),
    "Slim38F": dict(ANCHOR, name="Slim38F", features=SLIM_FEATURES, margin_sharpe_clip=[-3., 3.]),
    "F_center": dict(ANCHOR, name="F_center", features=SLIM_FEATURES+["is_over"],
        margin_sharpe_clip=[-3., 3.], center_by_kind={
            "total": list(CENTER_15), "team_total": list(CENTER_15), "hcap": list(CENTER_HCAP_MATCH_7)}),
    "F_plus_ready": dict(ANCHOR, name="F_plus_ready", features=SLIM_FEATURES+list(PLUS_READY),
        margin_sharpe_clip=[-3., 3.]),
    "X49_no_xi_discipline": dict(ANCHOR, name="X49_no_xi_discipline",
        features=[c for c in FEATURES_51 if c not in ("live_xi_foul_dir","live_xi_cards_dir")]),
    "X50_no_xi_out": dict(ANCHOR, name="X50_no_xi_out",
        features=[c for c in FEATURES_51 if c != "live_unexpected_out_dir"]),
    "P3_bucket_b04c": dict(ANCHOR, name="P3_bucket_b04c", priors=dict(DUAL,xgboost=BUCKET_PRIOR),
        prior_strength=PRIOR_STRENGTH),
    "W1_match": dict(ANCHOR, name="W1_match", train_weight="match"),
    "W2_match_market": dict(ANCHOR, name="W2_match_market", train_weight="match_market", weight_unit="one per match, equal shares per available market"),
}
# Preserve every historical name/config verbatim. Explicit new arms never enter default runs.
SLIM39 = dict(EXTRA_REBUILD["Slim38F"], name="Slim39F")
SLIM39_ARMS = {
    "Slim39F": SLIM39,
    "Slim39F_WmatchNorm": dict(SLIM39, name="Slim39F_WmatchNorm", train_weight="match_norm"),
    "Slim39F_TimeDecay": dict(SLIM39, name="Slim39F_TimeDecay", train_weight="time_decay"),
    "Slim39F_RefRelative": dict(SLIM39, name="Slim39F_RefRelative", ref_relative=True),
    "Slim39F_is_over": dict(SLIM39, name="Slim39F_is_over", features=SLIM_FEATURES+["is_over"]),
    "Slim39F_center": dict(EXTRA_REBUILD["F_center"], name="Slim39F_center"),
    "Slim39F_D1_bin05": dict(EXTRA_REBUILD["Slim38F_D1_bin05"], name="Slim39F_D1_bin05"),
    "Slim39F_D2_zero_water": dict(EXTRA_REBUILD["Slim38F_D2_zero_water"], name="Slim39F_D2_zero_water"),
}
SLIM39_ARMS.update({
    "Slim39F_WaterDelta": dict(SLIM39, name="Slim39F_WaterDelta", features=SLIM_FEATURES+["early_to_t20_water_delta"]),
    "Slim39F_LineDelta": dict(SLIM39, name="Slim39F_LineDelta", features=SLIM_FEATURES+["early_to_t20_line_delta"]),
    "Slim39F_Titan365_w1": dict(SLIM39, name="Slim39F_Titan365_w1", extra_train_weight=1.0),
    "Slim39F_Titan365_w05": dict(SLIM39, name="Slim39F_Titan365_w05", extra_train_weight=0.5),
})
CORNER_CLOSE_AH = ("corner_asian","corner_asian_half","home_corner_ft","away_corner_ft","home_corner_h1","away_corner_h1")
CORNER_CLOSE_ALL = (*CORNER_CLOSE_AH,"corner_line","corner_line_half")
SLIM39_ARMS.update({
    "Slim39F_CornerAH_AllClose": dict(SLIM39,name="Slim39F_CornerAH_AllClose",corner_close_markets=list(CORNER_CLOSE_AH)),
    "Slim39F_AllCorner_AllClose": dict(SLIM39,name="Slim39F_AllCorner_AllClose",corner_close_markets=list(CORNER_CLOSE_ALL)),
})
# Phase 2B 每臂只改学习器一列；掩码仅作供数审计，禁止同时加进模型。
PHASE2B_ADDS = ("ct_prevxi_collision8", "cross_accuracy8", "finishgap_sot8")
PHASE2B_ARMS = {
    **{"Slim39F_add_" + col: dict(SLIM39, name="Slim39F_add_" + col,
        features=SLIM_FEATURES + [col]) for col in PHASE2B_ADDS},
    "Slim39F_no_ev11_rate": dict(SLIM39, name="Slim39F_no_ev11_rate",
        features=[c for c in SLIM_FEATURES if c != "ev11_rate_edge"]),
}
if set(SLIM39_ARMS) & set(PHASE2B_ARMS):
    raise ValueError("重复注册 Phase 2B 实验臂")
SLIM39_ARMS.update(PHASE2B_ARMS)
EXTRA_REBUILD.update(SLIM39_ARMS)
DIAGNOSTIC = dict(COMMON, heads=SPLIT_48)
V4_DIAGNOSTICS = {
    "R0_market_only": dict(DIAGNOSTIC, name="R0_market_only", market_x=list(MARKET_X), features=R0_FEATURES),
    "M1a_split3_48m": dict(DIAGNOSTIC, name="M1a_split3_48m"),
    "W_crown_weight": dict(DIAGNOSTIC, name="W_crown_weight", weights=[1., .5, .25, 0.]),
}


# Presentation-only helpers; existing registries and artifacts remain unchanged.
def resolve_recipe_alias(name: str) -> str:
    """Resolve only proven aliases; never guess from the spelling of an arm."""
    if name not in ("Slim38F", "Slim39F"):
        return name
    old, new = EXTRA_REBUILD["Slim38F"], SLIM39_ARMS["Slim39F"]
    old_cols, new_cols = tuple(old["features"]), tuple(new["features"])
    if (len(old_cols) != 39 or old_cols != new_cols
            or {k: v for k, v in old.items() if k != "name"}
            != {k: v for k, v in new.items() if k != "name"}):
        raise ValueError("Slim38F/Slim39F recipe equivalence no longer holds")
    return "Slim39F"


def build_config_card(*, system_version, feature_recipe, training_quote,
                      model_recipe, training_environment, decision_recipe):
    """Return an independent JSON-compatible card; full hash binds six dimensions."""
    import hashlib
    import json

    if isinstance(feature_recipe, str):
        feature_recipe = resolve_recipe_alias(feature_recipe)
    card = dict(system_version=system_version, feature_recipe=feature_recipe,
                training_quote=training_quote, model_recipe=model_recipe,
                training_environment=training_environment,
                decision_recipe=decision_recipe)
    canonical = json.dumps(card, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False, allow_nan=False)
    result = json.loads(canonical)
    result["config_id"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return result
