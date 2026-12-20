# V4 实证索引

截至 2026-12-20。状态按当前可用的后续实证标注；历史快照保留其原始结论，不作为当前准入结论。

## M0 · 冻结盘点与数据覆盖

| 文件 | 日期 | 核心主题 | 状态 |
| --- | --- | --- | --- |
| [20261218_db001_benchmark.md](20261218_db001_benchmark.md) | 2026-12-18 | SQLite / Parquet 与 DB-001 技术选型 | 历史快照（后续 M2.05 单窗对账补充） |
| [20261218_early_f1_root_cause.md](20261218_early_f1_root_cause.md) | 2026-12-18 | Early 585 vs 714 根因核查 | 历史快照（后续 R0 双轨回放闭合） |
| [20261218_odds_freshness_audit.md](20261218_odds_freshness_audit.md) | 2026-12-18 | 赔率时效审计 | 历史快照（后续时钟与覆盖矩阵补充） |
| [20261218_products_h02_audit.md](20261218_products_h02_audit.md) | 2026-12-18 | 五产品调用链与配方审计 | 历史快照（后续 M0 深审与 M1 收据补充） |
| [20261218_r0_aa_check.md](20261218_r0_aa_check.md) | 2026-12-18 | 冻结资产哈希与 36 窗 A/A | 历史快照（后续 12-19 R0 双轨复验） |
| [20261218_research_h03_h05_audit.md](20261218_research_h03_h05_audit.md) | 2026-12-18 | 历史研究索引与缺陷审计初稿 | 历史快照（后续 M0.03 精读审计补录） |
| [20261218_sqlite_table_audit.md](20261218_sqlite_table_audit.md) | 2026-12-18 | SQLite 表分类与保留建议 | 历史快照（后续 M0.04 物理资产盘点补充） |
| [20261219_m0_physical_assets_and_h06.md](20261219_m0_physical_assets_and_h06.md) | 2026-12-19 | 锁包结构、H06 与磁盘物理资产 | 当前最新有效 |
| [20261219_m03_deep_research_audit.md](20261219_m03_deep_research_audit.md) | 2026-12-19 | 79 份原报告精读与缺陷映射 | 当前最新有效 |
| [20261219_m06_m08_local_acceptance.md](20261219_m06_m08_local_acceptance.md) | 2026-12-19 | M0.06 / M0.08 本机验收入口 | 历史快照（后续 12-20 全量覆盖与特征时点审计补充） |
| [20261219_m06_production_aa.md](20261219_m06_production_aa.md) | 2026-12-19（12-20 更新） | 五线生产档案 A/A 与缺失字段 | 当前最新有效（M0.06 仍受完整输入阻塞） |

## M1 · 评估、策略与运行收据

| 文件 | 日期 | 核心主题 | 状态 |
| --- | --- | --- | --- |
| [20261220_dot_local_verification.md](20261220_dot_local_verification.md) | 2026-12-20 | M0.08、M1.01/04/06/07 及 M2 隔离验收 | 历史快照（后续 M1.07 清洁复用收据补充） |
| [20261220_m101_formula_dict.md](20261220_m101_formula_dict.md) | 2026-12-20 | M1.01 / M1.04 公式字典与手算收据 | 当前最新有效（真数据全候选验收仍 PARTIAL） |

## M2 · 数据、治理与工程核心

| 文件 | 日期 | 核心主题 | 状态 |
| --- | --- | --- | --- |
| [20261220_m2_static_audit.md](20261220_m2_static_audit.md) | 2026-12-20 | SYNC01 与 Pandas 依赖前置静态审计 | 当前最新有效（静态范围） |
| [20261220_m2_local_verification.md](20261220_m2_local_verification.md) | 2026-12-20 | M2.03–M2.07 四轨真数据验收 | 历史快照（后续下半场报告补充 M2.01/02/08/09） |
| [20261220_m2_part2_local_verification.md](20261220_m2_part2_local_verification.md) | 2026-12-20 | M2.01/02/08/09 与 M1.07 清洁复用 | 历史快照（后续 12-20 三轨收口报告补充 M2.02/05/06/07/08） |
| [20261220_m2_pre_m3_closure.md](20261220_m2_pre_m3_closure.md) | 2026-12-20 | M2.05 72 窗 Polars、M2.02 103 场扩样、M2.06/07 成熟来源与 M1 冻结 36 窗集成 | 当前最新有效（M2.08 已由下方实证闭合） |
| [20261220_m208_adapter_repro.md](20261220_m208_adapter_repro.md) | 2026-12-20 | M2.08 五族单线程适配器与确定性序列化（英超 760 行三季切片 0.0 复现误差） | 当前最新有效 |
| [20261220_m301_step_a_smoke.md](20261220_m301_step_a_smoke.md) | 2026-12-20 | M3.01 Step A 双轨单窗端到端冒烟与耗时 Profiling（Early 11.9s / Live 25.8s，续跑 0 fit，复现 0.0） | 历史快照（已被下方 M3.01 Step B 五线全量 B1 实证覆盖） |
| [20261220_m301_b1_five_lines.md](20261220_m301_b1_five_lines.md) | 2026-12-20 | M3.01 Step B 五线冻结 B1 基线全量实证（Early/Live 94 窗 167.3s + WW/JC/ZC 1.7s）与非劣效门槛锁定提案 | 当前最新有效（M3.01 `PASS`，门槛已锁入协议） |
| [20261220_m302_arch_screen_and_finalist.md](20261220_m302_arch_screen_and_finalist.md) | 2026-12-20 | M3.02 五线架构初筛（12 代表窗）与全量 47 窗 × 双 seed 决赛四者对照（`B1/A2/A4/A5` + 市场分组 + 三副线） | 当前最新有效（M3.02 `PASS`） |
| [20261220_m303_feature_ablation.md](20261220_m303_feature_ablation.md) | 2026-12-20 | M3.03 五大主线特征家族消融（12 窗快筛 + 41 窗双 seed 决赛 + `goal/corner/card` 分市场切片 + `26/27` 压测） | 当前最新有效（已拍板锁定 17/30 维） |
| [20261220_m305_expanded_and_history.md](20261220_m305_expanded_and_history.md) | 2026-12-20 | M3.05 纯血五大历史权重周期（41 窗双 seed 决赛）与全生态扩池 6 组独立基线（对齐 `y_unb` 口径） | 当前最新有效（已拍板锁定） |
| [20261220_m306_and_pre_freeze_controls.md](20261220_m306_and_pre_freeze_controls.md) | 2026-12-20 | M3.05 连续月重训快检 + `cal_tail` 落盘、M3.06 真 T-20 vs J0/J1/J2/J3 及 TGT/老特征/扩池三强 4 项前置对照 | 当前最新有效 |
| [20261220_m307_to_m311_finalist_freeze.md](20261220_m307_to_m311_finalist_freeze.md) | 2026-12-20 | M3.07 零重训校准融合、M3.08 策略水门、M3.09 早临联动、M3.10 三副线真实票规与官方浮动奖金、M3.11 五线决赛冻结 | 历史快照（已被下方 P0-1~P0-5 核查暂停进 M4） |
| [20261220_p0_reconciliation_and_step1_t20.md](20261220_p0_reconciliation_and_step1_t20.md) | 2026-12-20 | P0-1~P0-5 只读核查全账与步骤 1 真 T-20 逐键修复对账（双 seed 确认淘汰 J1） | 当前最新有效（步骤 2 运行中） |
| [20261220_v4_perf_audit.md](20261220_v4_perf_audit.md) | 2026-12-20 | V4 24 文件全链路无损提速静态审计 Top 5 | 当前最新有效 |
| [20261220_m201_source_matrix.md](20261220_m201_source_matrix.md) | 2026-12-20 | M2.01 来源与运行责任静态矩阵 | 当前最新有效（ECS 宿主机运行态 PARTIAL） |

## 数据治理与覆盖

| 文件 | 日期 | 核心主题 | 状态 |
| --- | --- | --- | --- |
| [20261219_corner_overlay.md](20261219_corner_overlay.md) | 2026-12-19 | 球探角球 Open / Close 补充资产底稿 | 历史快照（12-20 治理收口补充资产与乌龙场排除） |
| [20261219_data_recheck.md](20261219_data_recheck.md) | 2026-12-19 | 补录前数据复核 | 历史快照（后续补录及全库矩阵更新） |
| [20261219_dev_clock_coverage.md](20261219_dev_clock_coverage.md) | 2026-12-19 | 五大四季历史时点库存 | 历史快照（12-20 全库/特征时点矩阵细化边界） |
| [20261219_dev_join_coverage.md](20261219_dev_join_coverage.md) | 2026-12-19 | 英超亚盘 Dev 联键试点 | 历史快照（12-20 四季×10 市场矩阵更新覆盖） |
| [20261219_fixture_exceptions.md](20261219_fixture_exceptions.md) | 2026-12-19 | 比赛结果与源记录例外 | 历史快照（12-20 治理报告补充西甲开球冲突） |
| [20261219_full_data_gap_and_titan_audit.md](20261219_full_data_gap_and_titan_audit.md) | 2026-12-19 | 全库缺口与球探角球审计 | 历史快照（12-20 全库矩阵与治理修补更新） |
| [20261219_history_gaps.md](20261219_history_gaps.md) | 2026-12-19 | 五大历史逐笔盘口缺口 | 历史快照（后续补录状态见 12-20 覆盖矩阵） |
| [20261219_source_actions.md](20261219_source_actions.md) | 2026-12-19 | 补录后跨源对齐 | 历史快照（12-20 全库原始覆盖矩阵更新） |
| [20261219_titan_recovery.md](20261219_titan_recovery.md) | 2026-12-19 | Titan 角球剩余缺口定向复核 | 历史快照（12-20 非五大角球资产收口） |
| [20261219_tm_mapping.md](20261219_tm_mapping.md) | 2026-12-19 | TM 历史名单球队映射底稿 | 历史快照（12-20 完成 10 映射、21 项隔离） |
| [20261220_data_governance_fixes.md](20261220_data_governance_fixes.md) | 2026-12-20 | TM 命名空间、重复赔率 ID、红牌、标签成熟来源及资产边界 | 当前最新有效 |
| [20261220_dev_join_matrix.md](20261220_dev_join_matrix.md) | 2026-12-20 | 四季×10 市场联键覆盖矩阵 | 当前最新有效（不等同 M0.08 准入） |
| [20261220_feature_asof_audit.md](20261220_feature_asof_audit.md) | 2026-12-20 | 特征可用时间与标签成熟来源审计 | 当前最新有效 |
| [20261220_feature_lineage_static.md](20261220_feature_lineage_static.md) | 2026-12-20 | 早盘特征血缘与标签成熟静态审计 | 当前最新有效 |
| [20261220_full_db_coverage_matrix.md](20261220_full_db_coverage_matrix.md) | 2026-12-20 | SQLite 全库原始覆盖总表 | 当前最新有效（原始覆盖不等于时钟准入） |
