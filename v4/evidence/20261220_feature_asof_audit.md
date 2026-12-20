# M0.08 特征与标签时点证据审计台账

- 审计日期：2026-12-20（Asia/Shanghai）。
- 代码基线：`21d2268`（`refactor/v4-clean-architecture`）。
- 审计范围：承接 [20261219_dev_join_coverage.md](20261219_dev_join_coverage.md) 下一步清单，只读核查 `model/features/early1900_builder.py`、`model/features/build_big5_v2.py`、`model/features/match_spine.py`、`model/features/history_buffer.py`、`model/core/feature_sets.py`、主库 `fixtures` 表结构及 M1.07 离线终态收据，逐组登记 99 个特征列的生成入口、截断逻辑与 `available_at` 证据状态。

## 1. 核心硬结论（只读实测）

- **标签成熟时间 `label_available_at` 来源**：只读查询主库 `PRAGMA table_info(fixtures)` 确认当前表仅含 19 列，**不存在** `actual_end_at`、`available_at`、`label_available_at` 三列（`OPT_AVAIL = []`）。`match_spine.py` L217 透传结果恒为 `None`，因此 `build_big5_v2.py` L902 调用 `compute_ready_at()` 时 **100% 退化为 `kickoff_utc + 150min` 硬下限代理**，且落盘仅保留时间字符串，未保留来源字段。
- **M1.07 离线单窗收据**：`output/v4/m107-early-receipt-20261219/early/manifest.terminal.json` 仅记录窗级 `train_cutoff_utc`、`cal_sha256`、`valid_sha256` 与 `asof_status = "LEGACY_PROOF_INCOMPLETE"`，**不含逐特征列的 `available_at` 或上游来源时间清单**。
- **两轨底表列差异**：早盘底表 `big5_v32_early1900_dataset.parquet` 共 143 列，比临盘底表 `big5_v32_dataset.parquet` 多 14 列（`cutoff_1900_utc`、`decision_as_of_utc`、`quote_time`、`price_origin`、`source_quote_ids`、`source_bookmaker`、`odds_source`、`bookmaker`、`opening_covered`、`exec_hk`、`_opening_hk`、`opp_hk_odds`、`snapshot_id`、`price_origin_x/y`）；临盘底表无 `decision_as_of_utc` 与 `quote_time`，属于硬终盘代理（`quote_timing = "closing_proxy"`）。
- **早盘 `_repair_asof()` 覆盖边界**：`early1900_builder.py` L839–L923 仅对存在滞后完赛影响的场次按 `cutoff_1900_utc` 重算了 18 列（积分榜 4 列、xG/luck 3 列、裁判 9 列、`sos_edge_all`、`ref_mkt_unit`），并通过 `_opening_frame()` 重定价盘口/水边/1x2 列、通过 `_target_history()` 重算目标盘口历史列；其余特征列（如 PitchAPI 微观 3 列、11v11 细分 3 列、赛程 4 列、FIFA 4 列、教练 2 列、TM 伤停 6 列、S 级事件边 3 列）仍直接继承终盘基座在 `kickoff_utc` 时刻的滚动状态，**未按 `cutoff_1900_utc` 单独回放**。

## 2. 99 个数值特征列分组与 `available_at` 证据台账

按证据强度分为四类：`OBSERVED_QUOTE_TS`（早盘有逐行 `quote_time <= cutoff_1900_utc`）、`PROXY_150MIN_NO_UPSTREAM_TS`（依赖 `HistoryEventBuffer` 的 `kickoff + 150min` 下限代理，无独立上游发布时间）、`KNOWN_ARCHIVE_PROXY`（已拍板接受的历史归档近似前提）、`UNKNOWN`（无逐列精确 UTC 可用时间证据）。

| 分组 | 列数 | 代表列名 | 生成入口 | 早盘 19:00 重算 | 临盘底表状态 | `available_at` 证据等级 |
| --- | ---: | --- | --- | --- | --- | --- |
| 盘口与水位特征 | 10 | `is_int_line`, `is_quarter_line`, `water_edge_eff`, `mkt_water_skew`, `imp_1x2_*` (3), `xm_*` (3) | `build_big5_v2.py` + `early1900_builder._opening_frame` | 是（`<=19:00` Bet365 历史 tick 重定价） | 硬终盘代理（无 `quote_time`） | 早盘 `OBSERVED_QUOTE_TS`；临盘 `UNKNOWN` |
| 盘口来源/开盘漂移 | 3 | `open_bm_spread`, `open_line_shift_abs`, `is_bookmaker_crown` | `build_big5_v2.py` + `early1900_builder.py` | 早盘前两列置 `0.0`，现役均已剔除 | 现役 `V3_1/V3_2` 均已剔除 | `UNKNOWN`（现役不使用） |
| 历史盘口与目标线重算 | 19 | `season_unb/win_bayes`, `ewm/r3/r5_unit_mean`, `trend_unit`, `ha_*`, `cond_unit_prior`, `margin_*`, `tgt_*`, `line_adv`, `is_max100`, `r3_unit_min` | `build_big5_v2.py` + `early1900_builder._target_history` | 目标线相关列重算；其余继承 `kickoff` 滚动 | `HistoryEventBuffer` 150min 缓冲 | `PROXY_150MIN_NO_UPSTREAM_TS` |
| 积分榜与战意 | 4 | `pts_gap_dir`, `rank_diff_dir`, `relegation_pressure_dir`, `euro_race_dir` | `multi_season_state.build_multi_season_state` | 是（`_repair_asof` 按 `cutoff_1900_utc` 回放） | `HistoryEventBuffer` 150min 缓冲 | `PROXY_150MIN_NO_UPSTREAM_TS` |
| xG / 运气 / Pitch 微观 | 7 | `xg_edge_all`, `xg_edge_r5`, `luck_overperf`, `ppda_edge`, `field_tilt_edge`, `box_touches_edge`, `has_pitch_mask` | `multi_season_state.py` + `build_big5_v2.py` | 仅前 3 列在 `_repair_asof` 重算；后 4 列未重算（早盘现役已剔除后 4 列） | `HistoryEventBuffer` 150min 缓冲 | `PROXY_150MIN_NO_UPSTREAM_TS` |
| 11v11 均势与 SOS | 6 | `ev11_rate_edge`, `ev11_r5_edge`, `sos_edge_all`, `ev11_h1_ratio_edge`, `ev11_late_push_edge`, `has_ev11_mask` | `build_big5_v2.py` + `early1900_builder._repair_asof` | 仅 `sos_edge_all` 与 `ev11_rate_edge` 更新；其余未重算 | `HistoryEventBuffer` 150min 缓冲 | `PROXY_150MIN_NO_UPSTREAM_TS` |
| 裁判多周期与牌冲突 | 10 | `ref_cards_bayes/r5/r10/std`, `ref_red_rate`, `ref_home_bias_dir`, `ref_fouls_bayes`, `card_ref_inter`, `card_clash_edge`, `ref_mkt_unit` | `context_align.compute_match_referee_features` + `build_big5_v2.py` | 是（`_repair_asof` 按 `cutoff_1900_utc` 重算） | `HistoryEventBuffer` 150min 缓冲 | `PROXY_150MIN_NO_UPSTREAM_TS`（裁判任命发布时间 `UNKNOWN`） |
| 赛程疲劳与 FIFA 国脚 | 8 | `rest_days_dir`, `games_7d/14d_dir`, `sandwich_euro_dir`, `fifa_*` (4) | `build_big5_v2.py` | 未按 `cutoff_1900_utc` 单独重算 | 按赛程日期滚动 | 赛程 `PROXY_150MIN_NO_UPSTREAM_TS`；FIFA `UNKNOWN` |
| 换帅与延续性 | 3 | `new_coach_w5_dir`, `continuity_w_dir`, `cond_style_edge` | `build_big5_v2.py` | 未按 `cutoff_1900_utc` 单独重算 | 跨场次滚动状态 | `UNKNOWN`（无换帅公告 UTC 时间戳） |
| TM 历史伤停（含 lag1d） | 6 | `tm_injury_loss_dir`, `tm_fresh_injury_dir`, `tm_susp_loss_dir`, `tm_*_lag1d_dir` (3) | `build_big5_v2.py` | 未重算；早盘/临盘现役均已剔除 | 现役 `V3_1/V3_2` 均已剔除 | `UNKNOWN`（历史按日期近似） |
| 临场首发 XI | 11 | `live_xi_*` (10), `has_live_xi_mask` | `v3_common.project_live_xi_features` | 早盘现役不使用 | 历史 4 季使用 ESPN 归档首发近似 | `KNOWN_ARCHIVE_PROXY`（用户已拍板前提） |
| S 级事件边（V3.2 新增） | 3 | `state_adj_event_edge`, `state_adj_corner_shift`, `ad_event_edge` | `v32_new_features.compute_event_edge_features` | 早盘现役不使用 | `as_of_utc=decision_as_of_utc`（离线基座为 `None`） | `PROXY_150MIN_NO_UPSTREAM_TS` |

## 3. 对 M0.08 准入与 M2 迁移的直接结论

1. **保持诚实边界**：`22/23` 英超亚盘的 `576` 行同线交集继续保留为「结构交集 + 150min 下限成熟代理」，不升级为“全特征已具独立上游 `available_at` 证明的严格准入数”。
2. **现役特征风险聚焦**：现役早盘 `V3_3_EARLY_CLEAN`（42 列）与临盘 `V3_3_LIVE_CLEAN`（53 列）已剔除 TM 伤停、恒零遮罩及 `open_bm_spread` 等高疑点列；主要待在 M2.04（三时钟）与 M2.06（增量特征工厂）中根治的是：
   - 废除“先用终盘基座算特征、再在 `early1900_builder` 局部打补丁 `_repair_asof`”的两段式模式，改为所有特征统一按显式 `Decision Context` 先截断后计算；
   - 在 `label_available_at` 旁显式落盘 `label_ready_source`（区分 `explicit_end_ts` 与 `floor_150min_proxy`），不再丢失来源证据。
