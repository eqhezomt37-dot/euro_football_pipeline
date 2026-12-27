# V4 历史证据索引

原证据正文保持不变。下列状态描述“在新研究体系可用来证明什么”，不是对原文件标题、日期或原实验数值的改写。当前状态以[交接](../HANDOFF.md)为准；[研究结论](../FINDINGS.md)逐项解释[实验台账](../../../research/ledger.csv)中 5 条 `EXP-V4-*` 的历史适用范围：原表不动，晋级均 HOLD。

KEEP＝可继承此条事实或合同；CONDITIONAL＝仅在所列分母/时点/协议成立；REVOKED＝撤销指定结论，不删除其收据；DIAGNOSTIC_ONLY＝仅用于诊断或追溯。

65 份日期证据分属 [data](data/)、[engineering](engineering/)、[baseline](baseline/) 和 [research](research/)；下表按原阶段保留各条证据的适用边界。

## M0 · 冻结盘点与数据覆盖

| 原始证据 | 核心主题 | 新体系处置 | 适用限定 |
| --- | --- | --- | --- |
| [20261218_db001_benchmark.md](engineering/20261218_db001_benchmark.md) | SQLite / Parquet 与 DB-001 技术选型 | DIAGNOSTIC_ONLY | 单次 SQLite/Parquet 耗时不代表全部窗口或选型验收。 |
| [20261218_early_f1_root_cause.md](baseline/20261218_early_f1_root_cause.md) | Early 585 vs 714 根因核查 | KEEP | 保留对 585/714 差异的历史归因；新 P1 仍逐键比。 |
| [20261218_odds_freshness_audit.md](data/20261218_odds_freshness_audit.md) | 赔率时效审计 | CONDITIONAL | 覆盖与时效率仅限当时源和样本，不能推出可执行价格。 |
| [20261218_products_h02_audit.md](engineering/20261218_products_h02_audit.md) | 五产品调用链与配方审计 | KEEP | 五线调用点作查找入口；配方须与冻结包核对。 |
| [20261218_r0_aa_check.md](engineering/20261218_r0_aa_check.md) | 冻结资产哈希与 36 窗 A/A | CONDITIONAL | 冻结资产与同输入 R0 可复用，不是生产档案 A/A。 |
| [20261218_research_h03_h05_audit.md](research/20261218_research_h03_h05_audit.md) | 历史研究索引与缺陷审计初稿 | DIAGNOSTIC_ONLY | 初稿用于检索；结论核对后续原报告精读。 |
| [20261218_sqlite_table_audit.md](data/20261218_sqlite_table_audit.md) | SQLite 表分类与保留建议 | KEEP | 分类清单可复用，不是删库或迁移许可。 |
| [20261219_m0_physical_assets_and_h06.md](engineering/20261219_m0_physical_assets_and_h06.md) | 锁包结构、H06 与磁盘物理资产 | KEEP | 仅历史锁包、落盘大小与 H06 盘点，现存身份仍需核验。 |
| [20261219_m03_deep_research_audit.md](research/20261219_m03_deep_research_audit.md) | 79 份原报告精读与缺陷映射 | KEEP | 原报告与缺陷索引可追溯；评级不直接升为新协议证据。 |
| [20261219_m06_m08_local_acceptance.md](engineering/20261219_m06_m08_local_acceptance.md) | M0.06 / M0.08 本机验收入口 | CONDITIONAL | 验收入口和缺输入清单；不补齐生产全候选或时点来源。 |
| [20261219_m06_production_aa.md](engineering/20261219_m06_production_aa.md) | 五线生产档案 A/A 与缺失字段 | KEEP | 保留 Early 47 结算、WW 2 单、JC 1 票和 ZC 26183；不外推五线全量。 |

## M1 · 评估、策略与运行收据

| 原始证据 | 核心主题 | 新体系处置 | 适用限定 |
| --- | --- | --- | --- |
| [20261220_dot_local_verification.md](engineering/20261220_dot_local_verification.md) | M0.08、M1.01/04/06/07 及 M2 隔离验收 | CONDITIONAL | 区分合成合同、静态血缘与少量本机切片；不作全量验收。 |
| [20261220_m101_formula_dict.md](engineering/20261220_m101_formula_dict.md) | M1.01 / M1.04 公式字典与手算收据 | KEEP | 公式与手算范围可复用；五线真数据分母待 M1。 |

## M2 · 数据、治理与工程核心

| 原始证据 | 核心主题 | 新体系处置 | 适用限定 |
| --- | --- | --- | --- |
| [20261220_m2_static_audit.md](engineering/20261220_m2_static_audit.md) | SYNC01 与 Pandas 依赖前置静态审计 | KEEP | 限静态同步行为与 Pandas 清单，不推断线上数据损失。 |
| [20261220_m2_local_verification.md](engineering/20261220_m2_local_verification.md) | M2.03–M2.07 四轨真数据验收 | CONDITIONAL | 临时库、接口和本机子集对账有效；不等于全链退出。 |
| [20261220_m2_part2_local_verification.md](engineering/20261220_m2_part2_local_verification.md) | M2.01/02/08/09 与 M1.07 清洁复用 | CONDITIONAL | 来源、单窗和干净复用各按原收据范围；未验全线。 |
| [20261220_m2_pre_m3_closure.md](engineering/20261220_m2_pre_m3_closure.md) | M2.05 72 窗 Polars、M2.02 103 场扩样、M2.06/07 成熟来源与 M1 冻结 36 窗集成 | CONDITIONAL | 72 窗 Polars 等价、局部成熟来源及旧协议集成保留；不证明 ALL_20 或源时点全面可得。 |
| [20261220_m208_adapter_repro.md](baseline/20261220_m208_adapter_repro.md) | M2.08 五族单线程适配器与确定性序列化（英超 760 行三季切片 0.0 复现误差） | KEEP | 英超 760 行、五族单线程序列化误差 0.0 的复现合同；不证明模型优劣。 |
| [20261220_v4_perf_audit.md](engineering/20261220_v4_perf_audit.md) | V4 24 文件全链路无损提速静态审计 Top 5 | DIAGNOSTIC_ONLY | 静态热点与加速上限是建议，非真实全链性能回执。 |
| [20261220_m201_source_matrix.md](data/20261220_m201_source_matrix.md) | M2.01 来源与运行责任静态矩阵 | KEEP | 来源和运行责任按代码清单；ECS 部署实况未由此验证。 |
| [20261222_m2_champion_base_p1_p2_p3_verification.md](baseline/20261222_m2_champion_base_p1_p2_p3_verification.md) | M2 Champion Base 五线 P1/P2/P3 真数据验收与源头分账回执 | KEEP | 五线 P1 全量零误差、P2 五线 `0.000e+00`、P3 分账与 M0.06/M0.08 诚实例外已落盘。 |

## M3 · 科学研究（Research Base v1）

| 原始证据 | 核心主题 | 新体系处置 | 适用限定 |
| --- | --- | --- | --- |
| [20261222_m3_six_cell_capability_map.md](research/20261222_m3_six_cell_capability_map.md) | M3 首轮 Big5 Early / Live 31 窗 3×2 六格能力地图四层诊断（12 格全量 + 双种子独立追溯 + 冻结策略桥接） | CONDITIONAL | 限 Research Base v1 31 Dev 窗；Live 为 `closing_J1_proxy` 非真 T−20；成熟时间记账 `m008_floor_proxy_150m`；仅作能力地图，不作冠军选拔或发布依据。 |
| [20261223_m3_night_batch_experiments.md](research/20261223_m3_night_batch_experiments.md) | M3 第一批夜间 58 项单变量科学实验（P0 目标/消融/市场拆分 + P1 历史/衰减/权重）与修正评价合同看板 | CONDITIONAL | 限 Research Base v1 31 Dev 窗 LightGBM Full；Live 为 `closing_J1_proxy`；成熟时间 `m008_floor_proxy_150m`；严格区分已验证规律与探索性发现，不晋升 Champion。 |
| [20261224_m3_batch2_history_and_zero_retrain.md](research/20261224_m3_batch2_history_and_zero_retrain.md) | M3 Batch 2 历史记忆专项（30 组桥接/长度/目标对照 + 预热审计 + 分市场补采决策）与零重训纯 Unit 产品地图 | CONDITIONAL | 限 7 季本地历史包（GC16 共同合法特征、31 Dev 窗）与 Batch 1 已有 OOF；Live 为 `closing_J1_proxy`；成熟时间 `m008_floor_proxy_150m`；不补采外部历史、不晋升 Champion。 |
| [20261224_m3_batch3_target_market_product.md](research/20261224_m3_batch3_target_market_product.md) | M3 Batch 3 目标对齐、异构 5 种子、五态盘口审计、分市场专业化（B2）、均衡权重（B3）、纯 Unit 产品策略（C2–C4）及上轮补齐（A01–A05） | CONDITIONAL | 限 Research Base v1 31 Dev 窗与 A03.1 7 季本地包（GC16）；Live 为 `closing_J1_proxy`；成熟时间 `m008_floor_proxy_150m`；收拢 Pareto 候选池 `R0–R5`，不晋升 Champion。 |
| [20261225_m3_c0_final_convergence_ledger.md](engineering/20261225_m3_c0_final_convergence_ledger.md) | M3-C0 Final Convergence（整块退役 + 薄桥切断 + 架构棘轮 + 跨会话永久无损性能优化）15 项最终验收总账 | KEEP | 覆盖 `2ecf155..HEAD` 统一代码量账本、M2 五产品黄金回执、0.0 漂移证据、冷/热缓存真实 benchmark、科研资产保护与 M4 保留队列。 |
| [20261225_decision_api_poc_phase0_to_1_1.md](research/20261225_decision_api_poc_phase0_to_1_1.md) | Decision Model API（`gemini-decision-2`）Phase 0–1.1 四方向 80 例实证、零 API 调用阈值扫描与代价敏感决策研究 | CONDITIONAL | 只读隔离与 Shadow 边界；Phase 1.1 holdout 结果标为探索性，正式阈值待 Phase 2 新独立样本验证；P04 为 `CONDITIONAL_GO`，P01–P03 为 `MORE_EVIDENCE`。 |
| [20261225_jepa_lejepa_poc_j0_to_j2.md](research/20261225_jepa_lejepa_poc_j0_to_j2.md) | M3 特征表示学习研究：JEPA / LeJEPA（Phase J0–J2）防塌缩消融、三目标适配、跨三季双 Seed 验证与 9 问收敛报告 | CONDITIONAL | 限 Research Base v1 隔离验证（`m008_floor_proxy` 与 Live J1 代理）；H3 `CONDITIONAL_GO`，H1/H2/H4/H5 `MORE_EVIDENCE`，H6 与 31 窗 J3 判 `HOLD`；不建独立 J3 Pipeline。 |
| [20261225_decision_api_poc_phase2.md](research/20261225_decision_api_poc_phase2.md) | Decision Model API（`gemini-decision-2`）Phase 2 独立 83 例压力验证、零 API B5 评价口径修正与阶段收官报告 | CONDITIONAL | 只读隔离边界、压力分布不直接外推生产；`B2` 判别力显著优于 `B1`，修正后 `B5_080_fixed` 覆盖 27.7% / 0/23 高代价错（Wilson 上限 14.3%）；Phase 2C 标 `HOLD / UNMEASURED`，暂不启动 Phase 3。 |
| [20261226_m3_batch4_34arm_evaluation.md](research/20261226_m3_batch4_34arm_evaluation.md) | M3 Batch 4 合法五态、连续盘口特征、先验残差与水位鲁棒性 34 臂六层科学评估及 Batch 3 同键配对检验主报告 | CONDITIONAL | 限 M3-D0 干净独立包 31 Dev 窗（5 种子、`m008_floor_proxy_150m`、Live 为 `closing_J1_proxy`）；`B04_B / B04_C` 五态先验残差族晋级候选池，淘汰 `B02_C / B02_D` 与 `UNB` 单特征分支；不自动晋升 Champion。 |
| [20261226_m3_t_timing_causality_and_robustness_audit.md](research/20261226_m3_t_timing_causality_and_robustness_audit.md) | M3-T 时点因果性、盘口真实性与抗扰动专项审计（T0–T6 源码因果 + 9 份严格快照 + T3 四阶段拆解 + 34 臂剂量响应 + 机制裁决与六层成熟度） | KEEP | 历史机制研究 `GO`、严格时点候选复验 `CONDITIONAL_GO`、Champion/M4 `HOLD`；纠偏跨目标 `prob_mad` 与标量 EV 融合口径，明确 T3-C 需代表窗严格时点重训实测。 |
| [20261226_m3_mic_integration_and_convergence.md](research/20261226_m3_mic_integration_and_convergence.md) | M3-MIC 机制集成与收敛 10 轨总报告（Agent B–F/J 本地零重训实证 + Dot G/H/I/K 审计、消融预注册、HPO 适用矩阵与算力规范） | CONDITIONAL | 历史机制 `KEEP`、严格时点复验 `CONDITIONAL_GO`、HPO/拆模/Champion/M4 维持 `HOLD`；Live OOF 仍为 J1 代理，`2026-27` 零参与；M3-T2 严格时点 6 窗重训 POC 收官后单独补充。 |
| [20261226_m4_release_readiness_audit.md](engineering/20261226_m4_release_readiness_audit.md) | M4-PRE-L 产品发布准备专项只读审计（L2–L8 Readiness Matrix、14 项监控、关键路径、Shadow 候选方案与 7 要素回滚） | KEEP | 只读审计；M4 维持 `HOLD`，明确 `PRE_CHAMPION`（10–20 人日：CI/M0.06/严格输入/发布指纹幂等）与 `POST_CHAMPION`（5–10 人日+观察期）关键路径。 |
| [20261226_v4_predictive_architecture_p0_p2_freeze.md](research/20261226_v4_predictive_architecture_p0_p2_freeze.md) | V4-PREDICTIVE-ARCHITECTURE P0–P2 证据清算、Early 37F/Live 54F 输入公平性与 6 冻结代表窗 | KEEP | 0 新增拟合；冻结 6 个事前无偷看 Dev 代表窗与 A/N/D/C/S/L/DC 预算方案，记录 Early 5 列与生存者偏差 P1 预警。 |
| [20261227_early_causal_audit_handoff_to_agent_a.md](research/20261227_early_causal_audit_handoff_to_agent_a.md) | Early 19:00 五列因果疑点与终盘左连生存者偏差主库只读量化取证（Agent B → Agent A 交接） | KEEP | 限 2022-23 至 2025-26 主库只读取证；确认赛程 3 列 1,020/30/144 行差异须 `REBUILD`、`ev11_*` 标 `UNKNOWN`、19:00 池撤盘 128 keys（0.0512%）、早→终变线 31,126 行；Early 42 fits 保持 `HOLD`。 |
| [20261227_v4_predictive_architecture_p3_live_screening_and_early_audit.md](research/20261227_v4_predictive_architecture_p3_live_screening_and_early_audit.md) | V4-PREDICTIVE-ARCHITECTURE Live 36 fits 六窗机制筛选、六层评估、12 图与 P6/P7 候选收敛主报告 | CONDITIONAL | 限独立研究分支 Live 54F 6 非连续 Dev 代表窗（36 新 fits，扰动覆盖 5/6 窗/3 季，`2026-27` 隔离）；P1 科学结论纠偏、旧 Chart 10/12 修复、零参数先验对照与 P6 去重预算以下方接手收口报告为准；31 窗/Shadow/Champion 继续 `HOLD`。 |
| [20261227_v4_predictive_architecture_handover_p0_p6_closure.md](research/20261227_v4_predictive_architecture_handover_p0_p6_closure.md) | V4-PREDICTIVE-ARCHITECTURE 接手独立验收（P0）、P1 结论分级纠偏、P3 零重训组合/先验收缩/误差互补与 `select_v4_online` 深诊、P4 截断审计与 P6 去重预算审查（0 新 fits） | CONDITIONAL | 限独立研究分支 Live 54F 6 非连续代表窗 0-fit 复核（`2026-27` 隔离）；`select_v4_online` 仅在 6 非连续窗内因果积累不代表 31 窗自然单量；零参数先验收缩逼平 `A+L_eq` LL、`S_blend50_L20_all` 领跑在线策略、本机 `p3_runs` 0 权重；所有新训练/Early/31 窗继续 `HOLD`。 |
| [20261227_early_asof_agent_a_reconciliation_handoff.md](research/20261227_early_asof_agent_a_reconciliation_handoff.md) | Early 19:00 五列差异对账（Agent A `84b817f` vs 前任 Agent B 审计）、128 新增撤盘键质量核查与 `PROD-EVIDENCE-AUDIT` 状态交接（Agent B → Agent A / Owner） | KEEP | 只读核查主仓 `a29be80`（`84b817f`）与主库（`mode=ro`，`2026-27` 排除）；定位触发器全局联赛过宽、`team_total` 误加对手权重（占 98.4%–98.7% 赛程改动）与 `ev11_*` 三处公式漂移，及 128 键仅 4 行可结算/5 列模板未重算；Early 42 fits 继续 `HOLD`。 |
| [20261227_v4_pred_arch_stage2_p4_p6_s31w_and_stat_audit.md](research/20261227_v4_pred_arch_stage2_p4_p6_s31w_and_stat_audit.md) | V4-PREDICTIVE-ARCHITECTURE Stage-2 统一科研驾驶舱：P4 13 fits 微消融、P6 S 完整 31 窗 7 臂评价、L 条件门禁（省 31 fits）、L7 跨市场标尺与统计/可靠性工程门禁总报告 | CONDITIONAL | 限独立研究分支 Live 54F 31 Dev 窗（`184,534` 行、`2026-27` 0 行，已暴露 Dev 研究验证非盲验）；`DUAL_eq` 维持唯一主力 `KEEP`，`L` 31w `HOLD_OR_SKIP_L_31W`，`D` 31w/生产 `RETIRE/HOLD`，`S` 局部有效维持 `CONDITIONAL`（额外 2 种子与全组合端到端冷载 `HOLD/BLOCKED`）；Early 42 fits、Shadow、Champion 继续 `HOLD`。 |
| [20261227_v4_regime_adaptation_ra0_ra6_report.md](research/20261227_v4_regime_adaptation_ra0_ra6_report.md) | V4 预测架构补充专项：Regime Adaptation（RA0–RA6）能力清算、31 窗全市场漂移地图、严格因果轻量校准评价、M0.06 10 项字段缺口与 12 张 300 DPI 图总报告（0 预测模型 fits） | CONDITIONAL | 限 Live 31 Dev 窗 OOF 零预测重训研究（`10,586` 轻量校准更新单列，`2026-27` 仅隔离只读对照）；`RA2_C/D` 7 日块实水差 CI 跨零判 `HOLD`，`RA2_E` 只读监控判 `CONDITIONAL`；不作为 V4 上线硬门禁，Early 旧基座不用于机制证明。 |
| [20261226_prod_v34_performance_and_cards_rca.md](engineering/20261226_prod_v34_performance_and_cards_rca.md) | PROD-RCA-M 现役 V3.4 产品表现异常与牌盘全黑根因调查（深圳 ECS/魔搭/主库逐单对账、12,000 次块 Bootstrap、H0–H7 裁决与 V4 能力矩阵） | KEEP | 只读生产诊断，排除重大 A/B 故障；明确 12 月 20 日 Live 3 单小牌全黑由同向暴露集中×实出偏高×盘口下移叠加且未超历史波动，`2026-27` 严禁用于 V4 训练/选参/晋级。 |
| [20261226_prod_resilience_audit.md](engineering/20261226_prod_resilience_audit.md) | PROD-RESILIENCE 现役生产健壮性与容错独立审计（20.8 天 ECS 8 项实测补证终版、五线容错矩阵、PRE_CHAMPION 防阻塞审查与 V4 推理冻结资产清单） | KEEP | 只读审计（`AUDIT_ONLY`）；明确 20.8 天观测边界与 9 项必继承能力，不冒充完整 30 天或实机发布验收，M4 维持 `HOLD`。 |
| [20261226_m3_mic_supplement_and_h2h_14d.md](research/20261226_m3_mic_supplement_and_h2h_14d.md) | M3-MIC 补充专项（N1–N3 / E-P19 2×2）、全历史 M3-H2H 对决与近期 14 日反事实补证（含 Track C-F14 纯 Dev 冻结参数恢复） | CONDITIONAL | 历史专项为 Dev OOF 探索性证据，全历史 H2H 维持 `HOLD`；14 日反事实严格隔离于 `2026-27` 且 Live 完整 40 候选池仍为 `BLOCKED`，不用于科研选型或晋级。 |
| [20261226_m3_t2_strict_t20_6win_poc.md](research/20261226_m3_t2_strict_t20_6win_poc.md) | M3-T2 跨季 6 代表窗严格 `T-20` 重训 POC（180 fits、`Q1/Q2/Q3 × P0-A..P3` 共同池/完整池对照与严格 `T-20` 扰动剂量响应） | CONDITIONAL | 限 6 跨季代表窗有限样本 POC；坐实 `P2 (B04_B)` 在严格 `T-20` 下反超且抗扰动优势保留，不直接冒充 31 窗最终验收或晋级依据。 |
| [20261226_m3_final_convergence.md](research/20261226_m3_final_convergence.md) | M3-FINAL-CONVERGENCE 终局机制收敛（166 配置继承总表、Track A 54-fit、Track B H2H 归因与严格 `T-20` P19 复盘、Track C 五层状态、最终候选配方与 31 窗验证预算） | CONDITIONAL | 6 窗严格 `T-20` 淘汰 `G2/P5` 锁定最简 `B04_B`；Track C 达隔离 `INTEGRATION_PASS` 未实机验收；31 窗终局验证待审批，Champion/HPO/M4 维持 `HOLD`。 |
| [20261226_m3_final_validation.md](research/20261226_m3_final_validation.md) | M3-FINAL-VALIDATION 终局验证（310-fit 31 窗严格 `T-20`、Early 19:00 A2 因果审计、双轨策略网与五级 H2H、Track B 生产调用链六层状态与全局进度看板） | CONDITIONAL | Early `DUAL_eq` 获 `PASS_FOR_CANDIDATE_FREEZE`，Live 严格 `T-20` 判 `CONDITIONAL`（注：该报告 Live P11/P19 为全天排序 hindsight oracle，已由下表 M3-S 报告逐波因果纠偏）；Champion/HPO/Shadow/M4 维持 `HOLD`。 |
| [20261226_m3_strategy_convergence_and_m4_candidate_readiness.md](research/20261226_m3_strategy_convergence_and_m4_candidate_readiness.md) | M3-S 策略终局收敛、Track R 科学闭环、CAP4 逐波因果纠偏、五线 M0.06 接线与 Live 10 fits 候选部署权重冷加载 A/A 报告 | CONDITIONAL | 0-fit 科研收官 + Live 10 fits 冷加载 `0.0` 误差 A/A（Early 10 fits 因 A2 六列 `UNKNOWN` 暂 `HOLD`）；`Zpen`/停推算角/机械波次预留 `RETIRE`，固定 `Cap3/5+q25` 保留，隔离私库 `BLOCKED`，Shadow/Champion/M4 `HOLD`。 |

## 历史 M3 · 候选与失效裁决

| 原始证据 | 核心主题 | 新体系处置 | 适用限定 |
| --- | --- | --- | --- |
| [20261220_m301_step_a_smoke.md](baseline/20261220_m301_step_a_smoke.md) | M3.01 Step A 双轨单窗端到端冒烟与耗时 Profiling（Early 11.9s / Live 25.8s，续跑 0 fit，复现 0.0） | DIAGNOSTIC_ONLY | 单窗可运行/性能记录，不是生产准入。 |
| [20261220_m301_b1_five_lines.md](baseline/20261220_m301_b1_five_lines.md) | M3.01 Step B 五线冻结 B1 基线全量实证（Early/Live 94 窗 167.3s + WW/JC/ZC 1.7s）与非劣效门槛锁定提案 | DIAGNOSTIC_ONLY | 原 B1 与阈值是旧基线；双基座未建成，不锁新门槛。 |
| [20261220_m302_arch_screen_and_finalist.md](baseline/20261220_m302_arch_screen_and_finalist.md) | M3.02 五线架构初筛（12 代表窗）与全量 47 窗 × 双 seed 决赛四者对照（`B1/A2/A4/A5` + 市场分组 + 三副线） | CONDITIONAL | A4 是旧筛选支持的候选，非唯一冠军；副线占位票规不晋级。 |
| [20261220_m303_feature_ablation.md](baseline/20261220_m303_feature_ablation.md) | M3.03 五大主线特征家族消融（12 窗快筛 + 41 窗双 seed 决赛 + `goal/corner/card` 分市场切片 + `26/27` 压测） | CONDITIONAL | 17/30 仅作瘦身候选；新池需与合法 Full 重比。 |
| [20261220_m305_expanded_and_history.md](baseline/20261220_m305_expanded_and_history.md) | M3.05 纯血五大历史权重周期（41 窗双 seed 决赛）与全生态扩池 6 组独立基线（对齐 `y_unb` 口径） | CONDITIONAL | 限旧六盘分母、时窗及独立域；不永久冻结周期或淘汰联赛。 |
| [20261220_m306_and_pre_freeze_controls.md](baseline/20261220_m306_and_pre_freeze_controls.md) | M3.05 连续月重训快检 + `cal_tail` 落盘、M3.06 真 T-20 vs J0/J1/J2/J3 及 TGT/老特征/扩池三强 4 项前置对照 | CONDITIONAL | 保留目标/补测/周期对照；旧小分母 T-20 和 J1 淘汰解读失效。 |
| [20261220_m307_to_m311_finalist_freeze.md](baseline/20261220_m307_to_m311_finalist_freeze.md) | 旧 M3.07–M3.11 冻结提案 | REVOKED | 撤销五线冠军与发布放行，M3.11 HOLD；算子及诊断数字仍可追溯。 |
| [20261220_p0_reconciliation_and_step1_t20.md](research/20261220_p0_reconciliation_and_step1_t20.md) | P0 核查与步骤 1 早期 T-20 逐键重跑 | CONDITIONAL | 保留 P0 问题复核；正文 §2.4 旧 J1 淘汰建议已被 85aa7d6 后大分母回执覆盖，CI 跨零；副线 55F 只适用于 WW/JC，ZC 为 5F。 |

## 数据治理与覆盖

| 原始证据 | 核心主题 | 新体系处置 | 适用限定 |
| --- | --- | --- | --- |
| [20261219_corner_overlay.md](data/20261219_corner_overlay.md) | 球探角球 Open / Close 补充资产底稿 | CONDITIONAL | 仅 Open/Close 资产，未证明决策时点可用。 |
| [20261219_data_recheck.md](data/20261219_data_recheck.md) | 补录前数据复核 | DIAGNOSTIC_ONLY | 补录前快照，不当当前覆盖分母。 |
| [20261219_dev_clock_coverage.md](data/20261219_dev_clock_coverage.md) | 五大四季历史时点库存 | CONDITIONAL | 历史时点库存，不等于合法快照；与后续联键矩阵合看。 |
| [20261219_dev_join_coverage.md](data/20261219_dev_join_coverage.md) | 英超亚盘 Dev 联键试点 | CONDITIONAL | 英超亚盘试点，不外推五大或 ALL_20。 |
| [20261219_fixture_exceptions.md](data/20261219_fixture_exceptions.md) | 比赛结果与源记录例外 | KEEP | 保留已识别的赛果及源异常；按场和时间版本复证。 |
| [20261219_full_data_gap_and_titan_audit.md](data/20261219_full_data_gap_and_titan_audit.md) | 全库缺口与球探角球审计 | CONDITIONAL | 球探审计及全库缺口属当时盘点；不放宽准入。 |
| [20261219_history_gaps.md](data/20261219_history_gaps.md) | 五大历史逐笔盘口缺口 | CONDITIONAL | 五大逐笔缺口随补录变化；未观察不得填造报价。 |
| [20261219_source_actions.md](data/20261219_source_actions.md) | 补录后跨源对齐 | DIAGNOSTIC_ONLY | 补录操作与跨源对齐记录，不替代逐时点价证。 |
| [20261219_titan_recovery.md](data/20261219_titan_recovery.md) | Titan 角球剩余缺口定向复核 | CONDITIONAL | 定向核查的角球缺口不能代表全市场、全时间可用。 |
| [20261219_tm_mapping.md](data/20261219_tm_mapping.md) | TM 历史名单球队映射底稿 | KEEP | 球队映射按文件版本保留；不解除隔离项。 |
| [20261220_data_governance_fixes.md](data/20261220_data_governance_fixes.md) | TM 命名空间、重复赔率 ID、红牌、标签成熟来源及资产边界 | KEEP | 已识别的映射、重复、红牌及修订问题保留；不覆盖缺来源行。 |
| [20261220_dev_join_matrix.md](data/20261220_dev_join_matrix.md) | 四季×10 市场联键覆盖矩阵 | CONDITIONAL | 四季×10 市场账只说明矩阵内覆盖，不是 M0.08 联合准入。 |
| [20261220_feature_asof_audit.md](data/20261220_feature_asof_audit.md) | 特征可用时间与标签成熟来源审计 | KEEP | 记录可用时点与成熟来源的边界；150 分钟代理仍单列。 |
| [20261220_feature_lineage_static.md](data/20261220_feature_lineage_static.md) | 早盘特征血缘与标签成熟静态审计 | KEEP | 证明生成链可定位；静态 UNKNOWN 不得按已知处理。 |
| [20261220_full_db_coverage_matrix.md](data/20261220_full_db_coverage_matrix.md) | SQLite 全库原始覆盖总表 | CONDITIONAL | 原始覆盖是库内库存，不代表决策时钟可用。 |
