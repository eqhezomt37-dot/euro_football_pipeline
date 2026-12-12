"""特征中文辞典单一真源，供解释模块与 Markdown 辞典共同使用。"""
from __future__ import annotations

import sys
from pathlib import Path

from model.core.feature_sets import V2_1_EARLY_CLEAN_CORE, V2_4_EARLY_CLEAN_CORE, V2_LIVE_ONLY_CORE


_LABELS = {
    "season_unb_bayes": "本赛季不败概率", "season_win_bayes": "本赛季胜率估计", "ewm_unit_mean": "近期加权收益",
    "r3_unit_mean": "近 3 场平均收益", "r5_unit_mean": "近 5 场平均收益", "trend_unit": "近期收益趋势",
    "ha_win_bayes": "主客场胜率估计", "ha_unb_bayes": "主客场不败率估计", "cond_unit_prior": "条件历史收益基准",
    "margin_mean": "历史盘口平均优势", "margin_sharpe": "历史盘口优势稳定度", "margin_r3": "近 3 场盘口优势",
    "tgt_margin_mean": "目标盘口历史平均优势", "tgt_margin_sharpe": "目标盘口优势稳定度", "line_adv": "目标盘口与历史盘口差",
    "tgt_unit_mean": "目标盘口历史收益", "tgt_vs_hist_gap": "目标盘口相对历史偏差", "water_edge_eff": "水位修正后的盘口优势",
    "mkt_water_skew": "市场水位倾斜", "imp_1x2_h_prob": "隐含主胜概率方向值", "imp_1x2_d_prob": "隐含平局概率方向值",
    "imp_1x2_gap": "隐含胜负概率差方向值", "open_bm_spread": "开盘公司间分歧", "open_line_shift_abs": "开盘盘口变化幅度",
    "xm_hcap_cor_dir": "亚洲盘与大小球联动", "xm_cor_to_goal": "角球与进球市场联动", "xm_half_cor_ratio": "半场市场联动比例",
    "ev11_rate_edge": "11 人阵容效率差", "ev11_r5_edge": "近 5 场 11 人效率差", "ev11_h1_ratio_edge": "上半场效率差",
    "ev11_late_push_edge": "末段进攻效率差", "cond_style_edge": "球队风格匹配度", "xg_edge_all": "预期进球实力差",
    "xg_edge_r5": "近 5 场预期进球差", "luck_overperf": "实际表现与预期差", "ppda_edge": "高位逼抢强度差",
    "field_tilt_edge": "前场控球区域占比差", "box_touches_edge": "禁区触球差", "has_pitch_mask": "Pitch 数据可用标记",
    "has_ev11_mask": "11 人效率数据可用标记", "sos_edge_all": "赛程对手强度修正", "pts_gap_dir": "积分差方向",
    "rank_diff_dir": "排名差方向", "relegation_pressure_dir": "保级压力差", "euro_race_dir": "欧战竞争压力差",
    "rest_days_dir": "休息天数差", "games_7d_dir": "近 7 天赛程密度差", "games_14d_dir": "近 14 天赛程密度差",
    "sandwich_euro_dir": "欧战夹心赛程影响", "fifa_callups_dir": "国脚征召人数差", "fifa_starters_dir": "国脚主力人数差",
    "fifa_longhaul_dir": "国脚长途飞行影响", "fifa_mins_dir": "国脚出场时间差", "ref_cards_bayes": "裁判预期出牌数",
    "ref_cards_r5": "裁判近 5 场出牌数", "ref_cards_r10": "裁判近 10 场出牌数", "ref_cards_std": "裁判出牌数波动",
    "ref_red_rate": "裁判红牌率", "ref_home_bias_dir": "裁判主场判罚倾向", "ref_fouls_bayes": "裁判预期判罚犯规数",
    "card_ref_inter": "裁判与牌数盘口匹配度", "new_coach_w5_dir": "新帅前 5 场影响", "continuity_w_dir": "阵容连续性",
    "tm_injury_loss_dir": "伤停阵容损失", "tm_fresh_injury_dir": "近期新增伤停影响", "tm_susp_loss_dir": "停赛阵容损失",
    "is_max100": "历史全不败盘口标记", "r3_unit_min": "近 3 场短板收益", "card_clash_edge": "对抗强度与牌数差",
    "ref_mkt_unit": "裁判与牌数市场差异", "is_bookmaker_crown": "皇冠盘口来源", "is_int_line": "整数盘口标记",
    "is_quarter_line": "四分之一盘口标记", "live_xi_overlap_dir": "临场首发重合度", "live_unexpected_out_dir": "首发意外缺阵影响",
    "live_unexpected_in_dir": "首发意外回归影响", "live_gk_chg_dir": "临场门将变化", "live_form_chg_dir": "临场阵型变化",
    "live_form_att_dir": "临场进攻阵容变化", "live_form_def_dir": "临场防守阵容变化", "live_xi_foul_dir": "首发球员犯规倾向",
    "live_xi_cards_dir": "首发球员吃牌倾向", "live_xi_mins_share_dir": "首发球员出场时间占比", "has_live_xi_mask": "临场首发数据可用标记",
    "shared_card_intensity": "两队共同纪律强度", "shared_pace_sum": "两队历史节奏总和", "shared_missing_rate": "赛前上下文缺失率",
    "shared_card_ref_inter": "两队纪律与裁判交互", "att_elo": "进攻状态强度差", "def_elo": "防守状态强度差",
    "elo_att_vs_opp_def_edge": "攻防对位优势", "elo_total_expected": "预期总进球强度", "elo_net_strength_diff": "攻守净实力差",
    "state_00_rate": "历史零比零状态比例", "state_trailing_corner_push": "落后时角球推进率", "state_leading_turtle_idx": "领先时收缩指数",
    "state_11v11_clean_rate": "十一人完整比赛比例", "cor_for_vs_against_edge": "角球攻守净优势", "cor_pressure_clash": "角球压力对抗",
    "card_ref_foul_synergy": "裁判犯规与牌数协同", "card_rivalry_tension": "德比对抗紧张度", "card_trailing_tilt": "落后局面牌数倾向",
    "xi_contrib_weighted_edge": "首发加权贡献差", "bench_dropoff_risk": "替补实力落差风险", "team_form_volatility_sum": "两队状态波动总和",
    "state_estimation_uncertainty": "状态估计不确定性",
    "cur_line_z": "当前盘口标准分", "xm_half_ratio": "半场市场比例",
}

_ACTIVE = set(V2_1_EARLY_CLEAN_CORE) | set(V2_4_EARLY_CLEAN_CORE) | set(V2_LIVE_ONLY_CORE)
# 已淘汰原型 EXP-P6-01（deep_features.py 已删除）的历史特征名集合，仅用于辞典状态标注。
_DEEP = {
    "shared_card_intensity", "shared_pace_sum", "shared_missing_rate", "shared_card_ref_inter",
    "att_elo", "def_elo", "elo_att_vs_opp_def_edge", "elo_total_expected", "elo_net_strength_diff",
    "state_00_rate", "state_trailing_corner_push", "state_leading_turtle_idx", "state_11v11_clean_rate",
    "cor_for_vs_against_edge", "cor_pressure_clash", "card_ref_foul_synergy", "card_rivalry_tension", "card_trailing_tilt",
    "xi_contrib_weighted_edge", "bench_dropoff_risk", "team_form_volatility_sum", "state_estimation_uncertainty",
}
_RETIRED = {"open_bm_spread", "open_line_shift_abs", "cur_line_z", "xm_half_ratio", "is_int_line", "is_quarter_line", "sandwich_euro_dir", "ref_cards_r10", "ref_cards_std", "ref_red_rate"}

# feature_audit.csv 的多市场重复行按特征去重；这里保留干净版数据审计的稳定结论。
_AUDIT_DEAD = {"box_touches_edge", "field_tilt_edge",
               "has_ev11_mask", "has_pitch_mask", "is_bookmaker_crown"}
_AUDIT_HIGH_MISSING = {"box_touches_edge", "field_tilt_edge", "ppda_edge", "xg_edge_r5"}
_AUDIT_CROSS_SEASON_UNSTABLE = {
    "line_adv", "tgt_vs_hist_gap", "imp_1x2_gap", "xm_cor_to_goal", "xm_half_cor_ratio",
    "luck_overperf", "relegation_pressure_dir", "games_7d_dir", "ref_cards_bayes",
    "ref_cards_r5", "ref_home_bias_dir", "tm_injury_loss_dir", "tm_fresh_injury_dir",
    "sos_edge_all", "euro_race_dir", "ewm_unit_mean", "tgt_margin_sharpe",
    "xm_hcap_cor_dir", "ha_unb_bayes",
}


def _group(name: str) -> str:
    if name in _DEEP:
        return "阶段 7 深层特征"
    if name in _RETIRED:
        return "已淘汰特征"
    if name in V2_LIVE_ONLY_CORE:
        return "临场首发"
    if name.startswith(("xm_", "mkt_", "imp_", "water_", "open_")):
        return "跨市场联动" if name.startswith("xm_") else "盘口与水位"
    if name.startswith(("ref_", "card_", "tm_", "new_coach", "continuity")):
        return "裁判与换帅与伤停"
    if name.startswith(("rest_", "games_", "pts_", "rank_", "relegation_", "euro_", "fifa_", "sandwich_")):
        return "赛程与战意"
    if name.startswith(("ev11_", "cond_", "xg_", "luck_", "ppda_", "field_", "box_", "sos_", "has_pitch", "has_ev11")):
        return "基本面与节奏"
    return "盘口与水位" if name in {"line_adv", "margin_mean", "margin_sharpe", "margin_r3", "tgt_margin_mean", "tgt_margin_sharpe", "tgt_unit_mean", "tgt_vs_hist_gap", "is_max100", "r3_unit_min", "is_bookmaker_crown"} else "基本面与节奏"


def _formula(name: str, label: str) -> str:
    deep_formulas = {
        "shared_card_intensity": "两队历史场均牌数之和 + 两队历史场均犯规数之和 × 0.05。",
        "shared_pace_sum": "主队历史场均节奏 + 客队历史场均节奏。",
        "shared_missing_rate": "赛前上下文缺失项数 ÷ 赛前上下文项数。",
        "shared_card_ref_inter": "（两队历史场均牌数之和 + 犯规数之和 × 0.05）× 裁判严格度。",
        "att_elo": "主队进攻状态值 − 客队进攻状态值。", "def_elo": "主队防守状态值 − 客队防守状态值。",
        "elo_att_vs_opp_def_edge": "（主队进攻状态 − 客队防守状态）−（客队进攻状态 − 主队防守状态）。",
        "elo_total_expected": "max（0.2，2.5 + 主队攻对客队防的优势 + 客队攻对主队防的优势）。",
        "elo_net_strength_diff": "（主队进攻状态 − 主队防守状态）−（客队进攻状态 − 客队防守状态）。",
        "state_00_rate": "两队赛前历史事件中，首次进球分钟 ÷ 90 的平均值。",
        "state_trailing_corner_push": "两队赛前历史落后时角球数 ÷ 历史角球数的平均值。",
        "state_leading_turtle_idx": "两队赛前历史领先状态下的收缩指数平均值。",
        "state_11v11_clean_rate": "两队赛前历史 11 人完整比赛分钟（扣红牌惩罚）÷ 90 的平均值。",
        "cor_for_vs_against_edge": "主队角球进攻 − 主队被角球 + 客队被角球 − 客队角球进攻。",
        "cor_pressure_clash": "abs（主客角球进攻差）+ 两队历史节奏总和 ÷ 100。",
        "card_ref_foul_synergy": "裁判严格度 × 两队历史犯规数之和 ÷ 2。",
        "card_rivalry_tension": "德比/对抗标记 ×（1 + 裁判严格度）。",
        "card_trailing_tilt": "max（0，主队落后率 + 客队落后率）。",
        "xi_contrib_weighted_edge": "主队首发贡献 × 主队出场概率 − 客队首发贡献 × 客队出场概率。",
        "bench_dropoff_risk": "主队首发与替补贡献差绝对值 + 客队首发与替补贡献差绝对值。",
        "team_form_volatility_sum": "主队近况净胜差标准差 + 客队近况净胜差标准差。",
        "state_estimation_uncertainty": "1 ÷ sqrt（min（主客队已赛场数）+ 1）。",
    }
    if name in deep_formulas:
        return deep_formulas[name]
    if name.endswith("_mask") or name.startswith("has_") or name in {"is_max100", "is_bookmaker_crown", "is_int_line", "is_quarter_line"}:
        return "符合数据可用或盘口类别条件记 1，否则记 0。"
    if name.startswith("season_"):
        return "（本赛季历史成功场数 + 贝叶斯先验成功量）÷（本赛季历史场数 + 贝叶斯先验样本量）。"
    if name.startswith(("ewm_", "r3_", "r5_")) or name in {"trend_unit", "margin_r3"}:
        return "按时间衰减权重求历史收益均值；r3/r5 取最近 3/5 场均值，trend_unit = r3_unit_mean − ewm_unit_mean。"
    if name.startswith(("margin_", "tgt_margin_", "tgt_unit_", "line_adv", "tgt_vs_hist_")):
        return "按相同玩法/方向/盘口筛选历史样本后求盘口优势或收益均值；稳定度 = 平均优势 ÷（标准差 + 0.5）。"
    if name.startswith("imp_1x2_"):
        return "由 1X2 赔率去除庄家水钱得到隐含概率，再乘玩法方向因子。"
    if name.startswith("ref_cards_") or name == "ref_red_rate":
        return "由该裁判赛前可用历史场次计算对应出牌/红牌统计；贝叶斯项按先验收缩。"
    if name.startswith(("live_xi_", "live_unexpected_")):
        return "比较官方首发与赛前预计阵容的球员、位置或贡献差，再按目标玩法方向对齐。"
    if name.startswith(("rest_", "games_", "fifa_", "pts_", "rank_", "relegation_", "euro_", "live_")) or name.endswith("_dir") or name.endswith("_edge"):
        return "按对应玩法方向因子 ×（主队赛前统计 − 客队赛前统计）计算；大小盘按大/小方向对齐。"
    if "sharpe" in name:
        return "历史平均盘口优势 ÷（历史盘口优势标准差 + 0.5）。"
    if "trend" in name:
        return "近 3 场平均值 − 近期指数加权平均值。"
    if name.startswith("r3_"):
        return "最近 3 场对应指标的算术平均值。"
    if name.startswith("r5_"):
        return "最近 5 场对应指标的算术平均值。"
    if "bayes" in name or "prob" in name:
        return "（历史成功次数 + 先验成功量）÷（历史样本数 + 先验样本量）。"
    if name.startswith("shared_"):
        return "按两队赛前近况汇总；缺失率 = 缺失上下文项数 ÷ 上下文项数。"
    return f"根据赛前历史数据计算“{label}”；方向型特征按玩法方向对齐，差值为主队侧减客队侧。"


def _applicable_markets(name: str) -> tuple[str, ...]:
    if name in {"card_clash_edge", "card_ref_inter", "ref_cards_bayes", "ref_cards_r5", "ref_cards_r10", "ref_cards_std", "ref_red_rate", "ref_home_bias_dir", "shared_card_intensity", "shared_card_ref_inter", "card_ref_foul_synergy", "card_rivalry_tension", "card_trailing_tilt"}:
        return ("card",)
    if name in {"cor_for_vs_against_edge", "cor_pressure_clash", "state_trailing_corner_push"}:
        return ("corner",)
    return ("goal", "corner", "card")


def _entry(name: str) -> dict:
    label = _LABELS.get(name, name.replace("_", " "))
    group = _group(name)
    if name in _RETIRED:
        status, note = "已淘汰", "历史特征已退出当前活跃特征集；不应作为现役模型输入，也不要据此解释当前推荐。"
    elif name in V2_LIVE_ONLY_CORE:
        status, note = "临场专用", "仅在赛前首发公布后可计算；早盘流程不得使用。当前特征集包含该列不代表单项贡献已独立验证。"
    elif name in _DEEP:
        status, note = "实验待验", "阶段 7 深层状态特征；计算仅使用赛前已完赛历史，仍需按玩法和赛季做样本外验证。"
    else:
        status, note = "现役核心", "当前 V2.1/V2.4 活跃特征集使用；单项入模不等于已证明稳定增益，须看跨季样本外结果。"
    # 审计结论按特征而非市场行展示；重叠问题（死特征且高缺失）同时保留。
    audit_notes = []
    if name in _AUDIT_DEAD:
        audit_notes.append("当前数据快照的 ALL 组对偶差分判定为死特征（5 项之一）；结论仅适用于该快照与对偶变换")
    if name in _AUDIT_HIGH_MISSING:
        audit_notes.append("干净版 feature_audit.csv 标记为高缺失（4 个特征之一），使用前须核对可用覆盖")
    if name in _AUDIT_CROSS_SEASON_UNSTABLE:
        audit_notes.append("干净版 feature_audit.csv 标记为跨季不稳定（19 个特征之一），不得据单季相关性推断稳定增益")
    if audit_notes:
        note = "；".join(audit_notes) + "。"
    definition = f"它用赛前数据描述{label}，数值方向需结合对应玩法和盘口方向理解。"
    # 例子明确标为口径演示，避免读者误认为是历史比赛实测值。
    if name.endswith("_mask") or name.startswith("has_") or name in {"is_max100", "is_bookmaker_crown", "is_int_line", "is_quarter_line"}:
        example = "例：阿森纳 - 切尔西这条盘口有完整首发数据，has_live_xi_mask = 1；无数据时为 0。"
    elif "rate" in name or "prob" in name or "bayes" in name:
        example = "例：阿森纳赛前 10 场赢 6 场，按简单频率演示为 6 ÷ 10 = 0.60；正式贝叶斯项另含先验。"
    elif "std" in name or "volatility" in name or "sharpe" in name:
        example = "例：阿森纳近况均值 0.30、标准差 0.50，稳定度示算为 0.30 ÷（0.50 + 0.50）= 0.30。"
    elif name in _DEEP:
        example = "例：利物浦近 5 场场均角球 6.2、埃弗顿 4.8，净差 = 6.2 − 4.8 = 1.4。"
    else:
        example = "例：阿森纳赛前该项统计为 1.8、切尔西为 1.2，主客差 = 1.8 − 1.2 = 0.6（口径演示）。"
    formulas = {
        "r3_unit_min": "hcap/team_total 取对应历史序列近 3 场单位收益均值；其他玩法分别计算主客候选方向近 3 场均值并取较小值（缺一侧时回退到总体近 3 场均值）。",
        "live_unexpected_out_dir": "统计上场首发但本场官方首发未列入、且不在已知 TM 伤停名单的球员数，再取主队减客队；没有上场首发历史时回退为 0。",
        "is_max100": "hcap/team_total 要求至少 4 场且对应历史序列全不败；其他玩法要求任一侧至少 4 场且该侧历史全不败。",
        "ev11_rate_edge": "按玩法、方向和半场缩放 11 人预期表现并扣除目标线；让球取方向化主客预期差，球队总进球取该队预期，总进球取双方预期和，角球以 2.4 为基线。",
        "card_clash_edge": "仅 card 市场非零：牌数方向 ×（双方预期进球之和 − 4）×（裁判预期牌数 ÷ 4）；goal/corner 固定为 0。",
        "card_ref_inter": "仅 card 市场非零：牌数方向 ×（裁判预期牌数 − 4）；goal/corner 固定为 0。",
    }
    depends_market = name.startswith(("season_", "ewm_", "r3_", "r5_", "trend_", "ha_", "cond_unit", "margin_", "tgt_", "ref_mkt_unit")) or name == "is_max100"
    depends_quote = name.startswith(("water_", "imp_1x2_")) or name == "mkt_water_skew"
    depends_line = name.startswith(("tgt_", "line_adv")) or name == "ev11_rate_edge"
    role = "market_condition" if depends_market or depends_quote or depends_line else "candidate_projection" if name.startswith(("ev11_", "xg_", "live_")) else "match_state"
    track = "live" if name in V2_LIVE_ONLY_CORE else "experimental" if name in _DEEP else "early"
    availability = {"data_source": "临场官方首发与历史名单" if track == "live" else "盘口历史/外部赛前数据" if depends_market or depends_quote or depends_line else "赛前比赛与球队状态数据", "timing": track, "missing_degradation": "缺失按构造逻辑回退或由可用标记区分；使用前检查覆盖率。"}
    evidence = "当前数据快照审计结论仅代表该快照与对偶差分口径；适用玩法以 applicable_markets 为准。"
    return {"name": name, "cn_name": label, "group": group, "plain_def": definition,
            "formula_cn": formulas.get(name, _formula(name, label)), "example_cn": example,
            "direction_and_markets": "方向由玩法、盘口线和公式共同确定；该值也可能表示风险、疲劳或缺失状态，不统一解释为正值更强。",
            "status": status, "importance_note": note, "applicable_markets": _applicable_markets(name),
            "availability": availability, "depends_on_market": depends_market, "depends_on_quote": depends_quote,
            "depends_on_target_line": depends_line, "feature_role": role, "evidence": evidence}


_ALL_NAMES = sorted(_ACTIVE | _DEEP | _RETIRED)
FEATURE_CATALOG: dict[str, dict[str, str]] = {name: _entry(name) for name in _ALL_NAMES}
FEATURE_CN_LABELS: dict[str, str] = {name: meta["cn_name"] for name, meta in FEATURE_CATALOG.items()}


def format_feature_quick_card(name: str) -> str:
    """返回固定五行速查卡；未知名称明确报错，避免静默丢失解释。"""
    meta = FEATURE_CATALOG[name]
    return "\n".join((f"中文名：{meta['cn_name']}", f"大白话：{meta['plain_def']}",
                      f"中文公式：{meta['formula_cn']}", f"数值例子：{meta['example_cn']}",
                      f"状态与避坑：{meta['status']}；{meta['importance_note']}"))


def render_feature_dictionary_md() -> str:
    """按分组生成纯 Markdown 索引和逐项详情。"""
    groups: dict[str, list[dict[str, str]]] = {}
    for meta in FEATURE_CATALOG.values():
        groups.setdefault(meta["group"], []).append(meta)
    lines = ["# 特征中文辞典", "", "本辞典由 `model.core.feature_catalog` 生成；赛前统计示例用于说明计算口径。", "", "## 分组索引", ""]
    for group, items in groups.items():
        lines.extend((f"### {group}", "", "| 特征名 | 中文名称 | 状态 |", "| --- | --- | --- |"))
        lines.extend(f"| `{m['name']}` | {m['cn_name']} | {m['status']} |" for m in items)
        lines.append("")
    lines.extend(("## 逐项详情", ""))
    for group, items in groups.items():
        lines.extend((f"### {group}", ""))
        for meta in items:
            lines.extend((f"#### `{meta['name']}`", "", f"- 中文名称：{meta['cn_name']}",
                          f"- 大白话：{meta['plain_def']}", f"- 中文公式：{meta['formula_cn']}",
                          f"- 数值例子：{meta['example_cn']}", f"- 方向与玩法：{meta['direction_and_markets']}",
                          f"- 适用玩法：{', '.join(meta['applicable_markets'])}", f"- 特征角色：{meta['feature_role']}",
                          f"- 依赖谱系：盘口历史={meta['depends_on_market']}；赔率水位={meta['depends_on_quote']}；目标盘口线={meta['depends_on_target_line']}",
                          f"- 可用性：{meta['availability']['data_source']}；{meta['availability']['timing']}；{meta['availability']['missing_degradation']}",
                          f"- 审计证据：{meta['evidence']}", f"- 状态：{meta['status']}", f"- 实证与避坑：{meta['importance_note']}", ""))
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    """仅在显式 --write 时生成项目辞典文件。"""
    if "--write" not in sys.argv[1:]:
        print(render_feature_dictionary_md())
        return
    path = Path(__file__).resolve().parents[2] / "docs" / "特征中文辞典.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_feature_dictionary_md(), encoding="utf-8")
    print(f"已写入：{path}")


if __name__ == "__main__":
    main()
