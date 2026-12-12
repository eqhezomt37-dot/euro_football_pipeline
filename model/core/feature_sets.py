"""单一真源特征清单（Single Source of Truth）。

所有生产配置、训练/推理流水线与回测脚本均统一引用本模块，杜绝特征清单多处复制粘贴导致的口径漂移。
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Big5 v3 冻结特征集（Iter 3E / Iter 4 B_Tri）
# ---------------------------------------------------------------------------
V3_CORE: list[str] = [
    "bayes_unb_8", "bayes_win_4", "ewm_unit_mean",
    "r3_unit_mean", "trend_unit", "ha_win_mean", "is_max100",
    "margin_sharpe_avg", "margin_r3_avg", "tgt_margin_sharpe", "tgt_margin_avg",
    "line_adv", "tgt_unit_mean", "tgt_vs_hist_gap", "cur_line_z",
    "xm_hcap_cor_dir", "xm_half_ratio",
    "act_edge_all", "act_edge_r3", "act_edge_trend",
    "sos_edge_all", "xg_edge_all", "xg_edge_r5", "luck_overperf",
    "proc_edge", "cor_style_edge",
    "form_def_dir", "form_att_dir", "form_wb_dir", "form_chg_dir",
    "ref_dir_dev", "card_ref_inter", "ref_mkt_unit",
    "fatigue_c_dir", "rest_c_dir",
    "xi_overlap_dir", "xi_m14_c_dir", "xi_spec_c_dir",
    "xi_foul_c_dir", "xi_drawn_c_dir", "xi_fxd_dir",
    "gk_chg_dir", "att_avail_dir",
]

V3_DOM: dict[str, list[str]] = {
    "goal": [
        "bayes_unb_8", "ewm_unit_mean", "r3_unit_mean", "trend_unit", "is_max100",
        "margin_sharpe_avg", "tgt_margin_sharpe", "line_adv", "tgt_unit_mean", "tgt_vs_hist_gap",
        "xm_hcap_cor_dir", "xm_half_ratio",
        "act_edge_all", "act_edge_r3", "act_edge_trend", "sos_edge_all",
        "xg_edge_all", "xg_edge_r5", "luck_overperf", "proc_edge", "hproc_edge",
        "att_avail_dir", "xi_spec_c_dir", "xi_foul_c_dir", "gk_chg_dir", "xi_overlap_dir",
        "form_def_dir", "form_att_dir", "form_chg_dir", "fatigue_c_dir", "rest_c_dir",
    ],
    "corner": [
        "bayes_unb_8", "ewm_unit_mean", "r3_unit_mean", "trend_unit", "is_max100",
        "margin_sharpe_avg", "margin_r3_avg", "tgt_margin_sharpe", "line_adv", "tgt_unit_mean", "tgt_vs_hist_gap",
        "xm_hcap_cor_dir", "xm_half_ratio", "xm_cor_to_goal",
        "act_edge_all", "act_edge_r3", "act_edge_trend", "sos_edge_all", "sos_edge_r5",
        "xg_edge_all", "xg_edge_r5", "proc_edge", "cor_style_edge",
        "form_att_dir", "form_wb_dir", "form_chg_dir",
        "fatigue_c_dir", "rest_c_dir", "xi_m14_c_dir", "xi_drawn_c_dir", "xi_overlap_dir",
    ],
    "card": [
        "bayes_unb_8", "ewm_unit_mean", "ha_win_mean", "ha_unb_mean", "trend_unit",
        "line_adv", "tgt_unit_mean", "tgt_vs_hist_gap", "margin_sharpe_avg",
        "ref_dir_dev", "card_ref_inter", "ref_mkt_unit",
        "act_edge_all", "act_edge_r3", "sos_edge_all", "xg_edge_all",
        "xi_spec_c_dir", "xi_foul_c_dir", "xi_drawn_c_dir", "xi_fxd_dir",
        "form_wb_dir", "form_att_dir", "gk_chg_dir", "att_avail_dir",
        "fatigue_c_dir", "rest_c_dir", "xi_m14_c_dir",
    ],
}

# ---------------------------------------------------------------------------
# Big5 v4-Clean 净化物理特征集（Iter 11 开发 + Iter 12 Holdout 验真）
#   - 剔除 pair_diff 恒为 0 的 2 个死特征 (cur_line_z, xm_half_ratio)
#   - 仅注入跨时期同号高置信物理特征（坚决剔除高方差/已被充分定价的 goal phys_ev）
# ---------------------------------------------------------------------------
DEAD_COLS: frozenset[str] = frozenset({"cur_line_z", "xm_half_ratio"})

V3_CLEAN_CORE: list[str] = [c for c in V3_CORE if c not in DEAD_COLS]

V3_PHYS_DOM: dict[str, list[str]] = {
    "goal": [c for c in V3_DOM["goal"] if c not in DEAD_COLS] + [
        "is_max_win90", "gk_save_dir", "cor_micro_edge", "ref_mkt_unit", "ha_win_mean",
    ],
    "corner": [c for c in V3_DOM["corner"] if c not in DEAD_COLS] + [
        "ewm_fund_edge", "gk_save_dir", "r3_unit_min", "ref_mkt_unit",
    ],
    "card": [c for c in V3_DOM["card"] if c not in DEAD_COLS] + [
        "card_clash_edge", "form_def_dir", "poss_dom_dir",
    ],
}


# ---------------------------------------------------------------------------
# Big5 模型 v2 多季特征集（严格隔离纯早盘 V2_EARLY 与临场首发 V2_LIVE_ONLY）
# ---------------------------------------------------------------------------
V2_EARLY_CORE: list[str] = [
    # 1. 纯当季快变量 + 条件跨季盘口/均势状态
    "season_unb_bayes", "season_win_bayes", "ewm_unit_mean", "r3_unit_mean", "r5_unit_mean",
    "trend_unit", "ha_win_bayes", "ha_unb_bayes", "cond_unit_prior",
    "margin_mean", "margin_sharpe", "margin_r3", "tgt_margin_mean", "tgt_margin_sharpe",
    "line_adv", "tgt_unit_mean", "tgt_vs_hist_gap", "is_int_line", "is_quarter_line",
    # 2. 水位感知盘口与开盘跨庄分歧（严禁偷看收盘变盘）
    "water_edge_eff", "open_bm_spread", "open_line_shift_abs",
    "xm_hcap_cor_dir", "xm_cor_to_goal", "xm_half_cor_ratio",
    # 3. 11v11 均势基本面 & 分段节奏 & PitchAPI 微观统计
    "ev11_rate_edge", "ev11_r5_edge", "ev11_h1_ratio_edge", "ev11_late_push_edge",
    "cond_style_edge", "xg_edge_all", "xg_edge_r5", "luck_overperf",
    "ppda_edge", "field_tilt_edge", "box_touches_edge", "has_pitch_mask", "has_ev11_mask",
    # 4. 积分榜战意 & 三明治赛程 & FIFA 国脚跨洲损耗
    "pts_gap_dir", "rank_diff_dir", "relegation_pressure_dir", "euro_race_dir",
    "rest_days_dir", "games_7d_dir", "games_14d_dir", "sandwich_euro_dir",
    "fifa_callups_dir", "fifa_starters_dir", "fifa_longhaul_dir", "fifa_mins_dir",
    # 5. 裁判多周期画像 + 换帅窗口 + TM 伤停折损
    "ref_cards_bayes", "ref_cards_r5", "ref_cards_r10", "ref_cards_std",
    "ref_red_rate", "ref_home_bias_dir", "ref_fouls_bayes", "card_ref_inter",
    "new_coach_w5_dir", "continuity_w_dir",
    "tm_injury_loss_dir", "tm_fresh_injury_dir", "tm_susp_loss_dir",
]

V2_LIVE_ONLY_CORE: list[str] = [
    # 严格仅在赛前 ~45 分钟首发公布后可得的特征（Track 2 & Track 3 专用）
    "live_xi_overlap_dir", "live_unexpected_out_dir", "live_unexpected_in_dir",
    "live_gk_chg_dir", "live_form_chg_dir", "live_form_att_dir", "live_form_def_dir",
    "live_xi_foul_dir", "live_xi_cards_dir", "live_xi_mins_share_dir", "has_live_xi_mask",
]

V2_FULL_CORE: list[str] = V2_EARLY_CORE + V2_LIVE_ONLY_CORE

# v2.1 净化与真值补强特征集（剔除 v2.0 实证零方差/高噪特征，加入 1x2 隐含概率、水位倾斜与 SOS 校正）
V2_1_EARLY_CORE: list[str] = [
    # 高 ICIR 盘口状态与目标线真重算
    "season_unb_bayes", "season_win_bayes", "ewm_unit_mean", "r3_unit_mean", "r5_unit_mean",
    "trend_unit", "ha_win_bayes", "ha_unb_bayes", "cond_unit_prior",
    "margin_mean", "margin_sharpe", "margin_r3", "tgt_margin_mean", "tgt_margin_sharpe",
    "line_adv", "tgt_unit_mean", "tgt_vs_hist_gap",
    # 水位感知等效线 + 庄家压水倾斜 + 1x2 隐含实力 + 跨市场错位
    "water_edge_eff", "mkt_water_skew", "imp_1x2_h_prob", "imp_1x2_d_prob", "imp_1x2_gap",
    "open_line_shift_abs", "xm_hcap_cor_dir", "xm_cor_to_goal", "xm_half_cor_ratio",
    # 11v11 均势 + SOS 对手强度校正 + 真实半全场占比 + Pitch 微观
    "ev11_rate_edge", "ev11_r5_edge", "sos_edge_all", "ev11_h1_ratio_edge", "ev11_late_push_edge",
    "cond_style_edge", "xg_edge_all", "xg_edge_r5", "luck_overperf",
    "ppda_edge", "field_tilt_edge", "box_touches_edge", "has_pitch_mask", "has_ev11_mask",
    # 战意 + 赛程休息 + FIFA 跨洲损耗 + 裁判/换帅/伤停
    "pts_gap_dir", "rank_diff_dir", "relegation_pressure_dir", "euro_race_dir",
    "rest_days_dir", "games_7d_dir", "games_14d_dir",
    "fifa_callups_dir", "fifa_starters_dir", "fifa_longhaul_dir", "fifa_mins_dir",
    "ref_cards_bayes", "ref_cards_r5", "ref_home_bias_dir", "ref_fouls_bayes", "card_ref_inter",
    "new_coach_w5_dir", "continuity_w_dir",
    "tm_injury_loss_dir", "tm_fresh_injury_dir", "tm_susp_loss_dir",
]

V2_1_DOM: dict[str, list[str]] = {
    "goal": [c for c in V2_1_EARLY_CORE if not c.startswith(("ref_", "card_ref_"))] + ["ref_fouls_bayes"],
    "corner": [c for c in V2_1_EARLY_CORE if not c.startswith(("ref_", "card_ref_", "luck_"))] + ["ref_fouls_bayes"],
    "card": [c for c in V2_1_EARLY_CORE if c not in ("xg_edge_all", "xg_edge_r5", "luck_overperf", "box_touches_edge")],
}

V2_1_FULL_CORE: list[str] = V2_1_EARLY_CORE + V2_LIVE_ONLY_CORE

# v2.1 干净主线：移除跨庄分歧信号，并用数值标记明确区分 Bet365 与皇冠来源。
_V2_CLEAN_DROP: frozenset[str] = frozenset({"open_bm_spread", "open_line_shift_abs"})
V2_1_EARLY_CLEAN_CORE: list[str] = [
    c for c in V2_1_EARLY_CORE if c not in _V2_CLEAN_DROP
] + ["is_bookmaker_crown"]
V2_1_CLEAN_DOM: dict[str, list[str]] = {
    k: [c for c in cols if c not in _V2_CLEAN_DROP] + ["is_bookmaker_crown"]
    for k, cols in V2_1_DOM.items()
}
V2_1_FULL_CLEAN_CORE: list[str] = V2_1_EARLY_CLEAN_CORE + V2_LIVE_ONLY_CORE

# v2.4 融合特征集：在 V2_1 基础上恢复 V1 验真过的毒丸/短板/牌冲突/裁判盘口 4 大特征
V2_4_EXTRA: list[str] = ["is_max100", "r3_unit_min", "card_clash_edge", "ref_mkt_unit"]
V2_4_EARLY_CORE: list[str] = V2_1_EARLY_CORE + V2_4_EXTRA
V2_4_DOM: dict[str, list[str]] = {
    "goal": V2_1_DOM["goal"] + ["is_max100", "r3_unit_min", "ref_mkt_unit"],
    "corner": V2_1_DOM["corner"] + ["is_max100", "r3_unit_min", "ref_mkt_unit"],
    "card": V2_1_DOM["card"] + ["is_max100", "r3_unit_min", "card_clash_edge", "ref_mkt_unit"],
}
V2_4_FULL_CORE: list[str] = V2_4_EARLY_CORE + V2_LIVE_ONLY_CORE

# v2.4 干净主线沿用 v2.1 的去跨庄规则，并保留 v2.4 各玩法增补项。
V2_4_EARLY_CLEAN_CORE: list[str] = V2_1_EARLY_CLEAN_CORE + V2_4_EXTRA
V2_4_CLEAN_DOM: dict[str, list[str]] = {
    k: V2_1_CLEAN_DOM[k] + [
        c for c in V2_4_DOM[k][len(V2_1_DOM[k]):] if c not in _V2_CLEAN_DROP
    ]
    for k in ("goal", "corner", "card")
}
V2_4_FULL_CLEAN_CORE: list[str] = V2_4_EARLY_CLEAN_CORE + V2_LIVE_ONLY_CORE

# V2.5 早盘干净候选：严格复用月度复核 v25_decay10_prune 的 17 项基本面噪声剔除口径。
V2_5_PRUNE: frozenset[str] = frozenset({
    "box_touches_edge", "cond_style_edge", "cond_unit_prior", "ev11_h1_ratio_edge",
    "ev11_late_push_edge", "ewm_unit_mean", "field_tilt_edge", "ha_unb_bayes",
    "ha_win_bayes", "has_pitch_mask", "ppda_edge", "r3_unit_mean", "r5_unit_mean",
    "season_unb_bayes", "season_win_bayes", "trend_unit", "xg_edge_r5",
})
V2_5_EARLY_CLEAN_CORE: list[str] = [c for c in V2_4_EARLY_CLEAN_CORE if c not in V2_5_PRUNE]
V2_5_CLEAN_DOM: dict[str, list[str]] = {
    k: [c for c in cols if c not in V2_5_PRUNE]
    for k, cols in V2_4_CLEAN_DOM.items()
}

# V3.0 删除未使用实时快照的历史伤停列；临场集再拼接首发特征。
V3_0_DROP_ABSENCE: frozenset[str] = frozenset({
    "tm_injury_loss_dir", "tm_fresh_injury_dir", "tm_susp_loss_dir",
})
V3_0_EARLY_CLEAN_CORE: list[str] = [
    c for c in V2_5_EARLY_CLEAN_CORE if c not in V3_0_DROP_ABSENCE
]
V3_0_CLEAN_DOM: dict[str, list[str]] = {
    k: [c for c in cols if c not in V3_0_DROP_ABSENCE]
    for k, cols in V2_5_CLEAN_DOM.items()
}
V3_0_LIVE_CLEAN_CORE: list[str] = V3_0_EARLY_CLEAN_CORE + V2_LIVE_ONLY_CORE
V3_0_LIVE_CLEAN_DOM: dict[str, list[str]] = {
    k: V3_0_CLEAN_DOM[k] + V2_LIVE_ONLY_CORE for k in ("goal", "corner", "card")
}

# V3.1 只删除标定确认恒零的遮罩列；早盘基于 V3.0 核心，临盘再拼接 V2 首发列。
# V2_LIVE_ONLY_CORE 含 has_live_xi_mask，V3_0_EARLY_CLEAN_CORE 含 has_ev11_mask 与 is_bookmaker_crown，
# 因此临盘需统一删除三列，避免早盘恒零列被继承、临盘遮罩也残留。
V3_1_DROP_ZERO_EARLY: frozenset[str] = frozenset({"has_ev11_mask", "is_bookmaker_crown"})
V3_1_DROP_ZERO_LIVE: frozenset[str] = frozenset({"has_ev11_mask", "is_bookmaker_crown", "has_live_xi_mask"})
V3_1_EARLY_CLEAN_CORE: list[str] = [
    c for c in V3_0_EARLY_CLEAN_CORE if c not in V3_1_DROP_ZERO_EARLY
]
V3_1_CLEAN_DOM: dict[str, list[str]] = {
    k: [c for c in cols if c not in V3_1_DROP_ZERO_EARLY]
    for k, cols in V3_0_CLEAN_DOM.items()
}
V3_1_LIVE_CLEAN_CORE: list[str] = [
    c for c in V3_1_EARLY_CLEAN_CORE + V2_LIVE_ONLY_CORE if c not in V3_1_DROP_ZERO_LIVE
]
V3_1_LIVE_CLEAN_DOM: dict[str, list[str]] = {
    k: [c for c in V3_1_CLEAN_DOM[k] + V2_LIVE_ONLY_CORE if c not in V3_1_DROP_ZERO_LIVE]
    for k in ("goal", "corner", "card")
}

# V3.2 临场在 V3.1 上剔除两个 T4 冗余盘口列，并加入三项赛果历史基本面。
V3_2_T4_DROP: frozenset[str] = frozenset({"tgt_margin_mean", "tgt_vs_hist_gap"})
V3_2_NEW_LIVE_FEATURES: tuple[str, ...] = (
    "state_adj_event_edge", "state_adj_corner_shift", "ad_event_edge",
)
V3_2_LIVE_CLEAN_CORE: list[str] = [
    c for c in V3_1_LIVE_CLEAN_CORE if c not in V3_2_T4_DROP
] + list(V3_2_NEW_LIVE_FEATURES)
V3_2_LIVE_CLEAN_DOM: dict[str, list[str]] = {
    k: [c for c in V3_1_LIVE_CLEAN_DOM[k] if c not in V3_2_T4_DROP]
       + list(V3_2_NEW_LIVE_FEATURES)
    for k in ("goal", "corner", "card")
}

# V3.3 C1 复用现役干净特征列（改动在去偏底座而非新增列），提供语义别名避免版本名割裂。
V3_3_EARLY_CLEAN_CORE: list[str] = V3_1_EARLY_CLEAN_CORE
V3_3_CLEAN_DOM: dict[str, list[str]] = V3_1_CLEAN_DOM
V3_3_LIVE_CLEAN_CORE: list[str] = V3_2_LIVE_CLEAN_CORE
V3_3_LIVE_CLEAN_DOM: dict[str, list[str]] = V3_2_LIVE_CLEAN_DOM
FEATURE_SET_ALIASES: dict[str, str] = {
    "V3_3_EARLY_CLEAN": "V3_1_EARLY_CLEAN",
    "V3_3_LIVE_CLEAN": "V3_2_LIVE_CLEAN",
}


def canonical_feature_set_name(name: str) -> str:
    """将语义别名归一回底层特征列真源名，保证历史与冻结模型包 recipe_hash 逐位不变。"""
    key = str(name or "").upper()
    return FEATURE_SET_ALIASES.get(key, key)


def get_feature_set(name: str) -> tuple[list[str], dict[str, list[str]]]:
    """按特征集名称返回 (core_cols, dom_dict)。"""
    key = canonical_feature_set_name(name)
    if key == "V3":
        return list(V3_CORE), {k: list(v) for k, v in V3_DOM.items()}
    if key == "V3_PHYS":
        return list(V3_CLEAN_CORE), {k: list(v) for k, v in V3_PHYS_DOM.items()}
    if key == "V2_EARLY":
        return list(V2_EARLY_CORE), {k: list(V2_EARLY_CORE) for k in ("goal", "corner", "card")}
    if key == "V2_LIVE_ONLY":
        return list(V2_LIVE_ONLY_CORE), {k: list(V2_LIVE_ONLY_CORE) for k in ("goal", "corner", "card")}
    if key == "V2_FULL":
        return list(V2_FULL_CORE), {k: list(V2_FULL_CORE) for k in ("goal", "corner", "card")}
    if key == "V2_1_EARLY":
        return list(V2_1_EARLY_CORE), {k: list(V2_1_DOM[k]) for k in ("goal", "corner", "card")}
    if key == "V2_1_FULL":
        return list(V2_1_FULL_CORE), {k: list(V2_1_DOM[k]) + list(V2_LIVE_ONLY_CORE) for k in ("goal", "corner", "card")}
    if key == "V2_1_EARLY_CLEAN":
        return list(V2_1_EARLY_CLEAN_CORE), {k: list(V2_1_CLEAN_DOM[k]) for k in ("goal", "corner", "card")}
    if key == "V2_1_FULL_CLEAN":
        return list(V2_1_FULL_CLEAN_CORE), {k: list(V2_1_CLEAN_DOM[k]) + list(V2_LIVE_ONLY_CORE) for k in ("goal", "corner", "card")}
    if key == "V2_4_EARLY":
        return list(V2_4_EARLY_CORE), {k: list(V2_4_DOM[k]) for k in ("goal", "corner", "card")}
    if key == "V2_4_FULL":
        return list(V2_4_FULL_CORE), {k: list(V2_4_DOM[k]) + list(V2_LIVE_ONLY_CORE) for k in ("goal", "corner", "card")}
    if key == "V2_4_EARLY_CLEAN":
        return list(V2_4_EARLY_CLEAN_CORE), {k: list(V2_4_CLEAN_DOM[k]) for k in ("goal", "corner", "card")}
    if key == "V2_4_FULL_CLEAN":
        return list(V2_4_FULL_CLEAN_CORE), {k: list(V2_4_CLEAN_DOM[k]) + list(V2_LIVE_ONLY_CORE) for k in ("goal", "corner", "card")}
    if key == "V2_5_EARLY_CLEAN":
        return list(V2_5_EARLY_CLEAN_CORE), {k: list(V2_5_CLEAN_DOM[k]) for k in ("goal", "corner", "card")}
    if key == "V3_0_EARLY_CLEAN":
        return list(V3_0_EARLY_CLEAN_CORE), {k: list(V3_0_CLEAN_DOM[k]) for k in ("goal", "corner", "card")}
    if key == "V3_0_LIVE_CLEAN":
        return list(V3_0_LIVE_CLEAN_CORE), {k: list(V3_0_LIVE_CLEAN_DOM[k]) for k in ("goal", "corner", "card")}
    if key == "V3_1_EARLY_CLEAN":
        return list(V3_1_EARLY_CLEAN_CORE), {k: list(V3_1_CLEAN_DOM[k]) for k in ("goal", "corner", "card")}
    if key == "V3_1_LIVE_CLEAN":
        return list(V3_1_LIVE_CLEAN_CORE), {k: list(V3_1_LIVE_CLEAN_DOM[k]) for k in ("goal", "corner", "card")}
    if key == "V3_2_LIVE_CLEAN":
        return list(V3_2_LIVE_CLEAN_CORE), {k: list(V3_2_LIVE_CLEAN_DOM[k]) for k in ("goal", "corner", "card")}
    raise ValueError(f"未知特征集名称: {name}")
