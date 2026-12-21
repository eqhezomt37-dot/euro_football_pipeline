# V4 Clean Architecture：一个公共工程，两套基座，五条独立产品线

当前进度与阻塞只查 [V4 交接](HANDOFF.md)；实施顺序见 [执行手册](EXECUTION_PLAN.md)，研究范围见 [总计划](MASTER_PLAN.md)，决策边界见 [决策契约](DECISIONS.md) 与 [ADR-008](../docs/decisions/ADR-008_V4双轨五线与公平策略适配.md)。本文区分“已有模块能做什么”和“还需要哪种复刻证据”，不登记发布结论。

## 基座和比较对象

- **Champion Base** 是现役 V3.4 的复刻对照，不是新研究赢家。P1 先用冻结预测、合法机会、票规与结算复刻逐键账本；P2 用冻结训练底表和配方重跑对照；P3 从更上游按时点重建，分别登记历史代理和因果修正。Big5 按 P1→P2→P3；WW/JC/ZC 先补票规输入做 P1，再从现役生成路径导出冻结 55F/5F 底表。历史 R0 到 R5 是迁移实验，不等于这三级通过。
- **Research Base** 是版本化、稳定的研究标尺。M2 起步建议 LightGBM + Logistic、通过因果审计的合法 Full 特征、36 月历史、逐月重训、无时间衰减、等权；最终配方待 M2 确认。单次胜出不改基座。17/30 不是强制宽度；A4 保留为候选；修复后的 J0/J1 配对区间跨零，不淘汰 J1。
- 两个基座用配置选择数据、配方与时钟，复用数据/特征/训练预测/评估/执行/追溯，**不另建两套工程**。五线独立产品配方与发布/回滚。Big5 Early 与 Live 各自冻结；WW 与 JC 使用独立 55F 七档头，ZC 独立 5F，见 [附加产品构造与归档](../model/pipelines/predict_addons.py)、[WW 头](../model/heads/ww.py)、[JC 头](../model/heads/jc.py)。不得用 16F 三分类壳复刻这三线。
- **研究方式**：冻结基座与共同机会键，一次改一个变量；只对事先写明机制的有限交互做联合对照。按 D29 分开记模型、策略、产品及适用域结论。局部有效但产品不采用，也是结果；Pareto 候选只保留少量互补角色，写明休眠与重新启用条件，不把局部胜负写成永久淘汰。
- **边界**：现役 V3.4、main 与 active.json 不变，旧 M3.11 卡 HOLD，M4 暂停。2026-27 已暴露，永久只读压测，不能训练、校准、选参或晋级。新研究用 ALL_20，不加 BTTS；Derived_Star 理论价可与真价统一核算实水，但必须带来源，可拆账，不能称为真实成交。新业务口径不得反改历史 P1；因果修正独立出账。

## L0–L9 职责与现有落点

下表是职责归属，不是十轮依序选冠军，也不新建十套目录或服务。**VL0–VL4** 是 D156 验证等级（历史代码/收据可能仍写 L0–L4）；**CAP01–CAP14** 是总计划原 L01–L14 能力盘点；**RV00–RV12** 是研究变量；只有下面的 L0–L9 表示业务职责。

| 职责 | 实际接口与数据去向 | 验收边界 |
|---|---|---|
| L0 原始事实、来源、身份 | [odds_expand](odds_expand.py) 的 `expand_5dollar_ticks` 展开 Bet365 tick；[odds](odds.py) 的 `standardize_corner_quotes` 保留角球来源与阶段；[polars_ops](polars_ops.py) 用 `normalize_ids` 和精确盘口键关联 | 比赛 ID 为 Int64，原始异常与来源不丢；有时间值不等于有可得性证据 |
| L1 时钟与快照 | [clock](clock.py) 的 `schedule_asof / planned_cutoff / latest_asof` 按赛程版本、来源时间及可得时间截断；[contracts](contracts.py) 提供 `assert_asof` | Early 18:55 触发、19:00 计划；Live 真 T−20 与 closing 代理分账；ZC 截售时钟独立 |
| L2 市场池与机会 | [contracts](contracts.py) 的 `CandidateKey`、[扩域合同](expanded_domain_contract.py) 与 [历史 B1 准入](m3_b1_pipeline.py) 的 `admit_legal_quotes` 定义机会身份或筛选 | 历史准入并非已覆盖新 ALL_20；比较固定市场、方向、线、来源与时点，共同键和未配对量分列 |
| L3 特征与配方 | [feature_registry](feature_registry.py) 登记依赖与缺失策略；[features_asof](features_asof.py) 截历史，[统一表](unified_feature_builder.py) 为已有计算路径 | 注册不等于计算或可得性证明；古早快照缺证明标未知，Full 先逐源核因果 |
| L4 目标、标签、样本、权重 | [sample_recipe](sample_recipe.py) 的 `five_state_target / prepare_fold / prepare_jc_fold / prepare_zc_fold` 区分市场、整票、期；[B1 串联](m3_b1_pipeline.py) 在 `prepare_b1_fold` 调用折内配方 | 成熟标签严格早于训练截止、同场不跨集合，缺奖或缺报价不填零 |
| L5 模型族与视角 | [engine](engine.py) 的 `Engine.fit` 消费指定 View/Family/Recipe，产出冻结预测器；[model_adapters](model_adapters.py) 提供确定性序列化及各族适配 | P2 比较依赖冻结底表、种子与配方；共享工程不等于共享头或阈值 |
| L6 历史、周期、衰减 | [历史日历算子](m3_schedule_utils.py) 的 `retrain_schedule / exponential_weights / effective_sample_size`，由 M3.05 历史 runner 调用 | 记录实际 fit 窗数、间隔与 ESS，不把代理周期冒充实际拟合 |
| L7 融合、标尺、校准、分歧 | [engine](engine.py) 的 `ScoreStages` 分开原始预测、融合、cal-tail 标尺、可选概率校准；[原始 OOF](../model/core/raw_oof_store.py) 在现役口径融合并计算族间分歧 | 分数单位与机会集合必须匹配；不能把 A4 概率直接送进现役策略分门槛 |
| L8 排序、过滤、选单、组票 | [policy](policy.py) 的 `run_big5_early_policy / run_big5_live_policy` 先用完整打分批次后筛资格，副线复用 `select_ww_win_dd_v2 / build_jc_parlays_rule_b` 和 ZC 组票函数 | 全候选、资格、选中与轮空逐键对账；固定预测的策略比较不重训 |
| L9 投入、结算、风险 | [policy](policy.py) 的 `settle_market_rows / settle_jc_ticket / settle_zc_issue`；[eval_protocol](eval_protocol.py) 的 `evaluate_15col_bridge` 调用 [现役评估器](../scripts/eval_benchmark.py) | 北京时间正午切销售日；纯单位、来源可拆的港水和真实票款分账，WW 同报命中日与净盈利日 |
| 跨层：执行、评估、身份、回放 | [executor](executor.py) 的 `run_windows` 接收 fit/evaluate 回调，用 [manifest](manifest.py) 校验逐窗资产与复用身份；[replay](replay.py) 读取 RawOOF/尾段，调用现役 selector/评估器；[eval_protocol](eval_protocol.py) 为共享评估入口 | 同一份已备好的输入通过 selector A/A，不等于独立生产 A/A；版本与资产身份不符禁止复用 |

**已连通示例**：[B1 串联器](m3_b1_pipeline.py) 的 `execute_b1_windows → run_windows`、`prepare_b1_fold → prepare_fold`、`fit_and_verify → Engine.fit` 是三个可复用的调用边界；不是上述 14 个模块已端到端打通的证明。公共执行与评估仍需 M1 收敛。

## 历史 M3/M4 文件处置清单

盘点范围：基线 `cc5912c` 下 `git ls-files 'v4/m3_*.py' 'v4/m4_*.py'` 实有 **27 + 3 = 30** 个文件。曾列的第 31 个 `m3_10_side_products.py` 不在该树；真实 16F 构造与消费见下表。不用测试文件或同名 JSON 凑数。每个文件按主要用途只归一类；候选算子需在公共协议上另验，不背书历史晋级。文件原地保留，不移动、不删除，不新增 m3_13+ runner。

| 分类 | 现有文件（均在 v4/） | 保留什么 / 不再用于什么 |
|---|---|---|
| 有价值独立算法 | [m3_03_feature_ablation.py](m3_03_feature_ablation.py) | 折内缩放与消融登记；须固定 fit 名单 |
| 有价值独立算法 | [m3_04_window_runner.py](m3_04_window_runner.py)、[m3_schedule_utils.py](m3_schedule_utils.py) | 只取共同分母、窗口规划、半衰期与 ESS；前者文件名 .04、历史节点为 M3.05 |
| 有价值独立算法 | [m3_06_t20_compare.py](m3_06_t20_compare.py)、[m3_09_early_live_contract.py](m3_09_early_live_contract.py) | 同键配对、盘口偏差、早临冻结机会对照；不凭键合同宣告来源合法 |
| 有价值独立算法 | [m3_postprocess.py](m3_postprocess.py)、[m3_07_calibration_sweep.py](m3_07_calibration_sweep.py)、[m3_08_policy_sweep.py](m3_08_policy_sweep.py) | 冻结分数融合、前向校准、等预算阈值对照；预测与选单分账 |
| 有价值独立算法 | [m3_10_real_ticket_contract.py](m3_10_real_ticket_contract.py) | 取完整票面、现金缺失与取消合同；现有 WW 的命中日统计不等价于净盈利日 |
| 有价值独立算法 | [m3_wave_spec.py](m3_wave_spec.py) | 保留配方去重、合法报价与应屏蔽机会；旧波次顺序不再驱动晋级 |
| 有价值独立算法 | [m4_01_release_bundle.py](m4_01_release_bundle.py)、[m4_02_monitor_rules.py](m4_02_monitor_rules.py)、[m4_03_shadow_gate.py](m4_03_shadow_gate.py) | 锁包/回滚身份、监控状态机、按线影子审批合同；保留代码，M4 不开跑 |
| 重复执行器 | [m3_02_arch_runner.py](m3_02_arch_runner.py)、[m3_03_ablation_runner.py](m3_03_ablation_runner.py)、[m3_05_expanded_and_history_runner.py](m3_05_expanded_and_history_runner.py) | 架构、特征、历史窗各自调度与拟合；只取参数与资产来源，不扩写执行入口 |
| 重复执行器 | [m3_b1_big5_runner.py](m3_b1_big5_runner.py)、[m3_b1_pipeline.py](m3_b1_pipeline.py) | 旧 B1 批量入口及桥接；后者已经调用公共 executor，可提取桥接，不另立一套 |
| 重复评估实现 | [m3_eval_cards.py](m3_eval_cards.py)、[m3_eval_fast.py](m3_eval_fast.py) | 保留卡片渲染、聚簇与切片缓存；五线指标的分母和主尺统一由评估合同裁决 |
| 重复评估实现 | [m3_finalist_gate.py](m3_finalist_gate.py)、[m3_11_finalist_freeze.py](m3_11_finalist_freeze.py) | 保留双 seed、逐键 CI、邻域与覆盖检查；旧门槛不能驱动新基座晋级 |
| 错误业务实现 | [m3_b1_addons_runner.py](m3_b1_addons_runner.py)、[m3_10_real_ticket_runner.py](m3_10_real_ticket_runner.py) | 前者的特征构造被后者复用；16F 壳及错误 WW/JC 口径不能替代现役独立头、票规与实赔率 |
| 错误业务实现 | [m3_07_09_zero_retrain_runner.py](m3_07_09_zero_retrain_runner.py)、[m3_11_finalist_freeze_runner.py](m3_11_finalist_freeze_runner.py) | 旧阈值前视/单 seed 与摘要式冻结卡不作证；不撤销独立后处理算子 |
| 仅用于历史证据复现 | [m3_protocol.py](m3_protocol.py)、[m3_pre_freeze_controls.py](m3_pre_freeze_controls.py) | 前者为旧严格预注册快照，后者为目标/特征/扩池受控诊断；回看保留原提交 |
| 仅用于历史证据复现 | [m3_06_t20_runner.py](m3_06_t20_runner.py)、[m3_12_all20_pool_runner.py](m3_12_all20_pool_runner.py) | 真 T−20 与 closing 在共同键上比较；ALL_20 对比只诊断池子、特征，不是现役策略复刻或生产晋级 |

## 复刻验收和旧接口

- 现役冻结锚点：Big5 Live 历史三季 J1 代理应为 1,382 单、不败率 64.54%、纯 +287.5u（纯 DD 8.0u）、实水 +153.15u（实水 DD 10.01u）。Big5 Early 旧参考锚点 714 单 / 65.55% / 纯 +166u / DD 9u，保持独立时钟、排除推算角。数字吻合不等于同键；需对所用赛季、完整候选与选单、来源、方向、盘口、水位、分数与结算逐键复核。
- [历史筛选计划](plans/architecture_screen.json) 与 [离线产品目录](products.json) 不是线上配置源。`python -B -m v4 doctor` 只检查配置/导入；`assets --track both --verify-hashes` 是资产身份预检；`screen --track both --run-id <新ID>` 只诊断现役冻结 OOF、cal-tail 与筛选对照，不能替代独立线上候选回执。不同逐窗资产、代码、输入、策略须留独立身份。
- [M3 预注册配置](configs/m3_preregistration.yaml) 保留历史 waves、旧 B1 数值与来源，当前状态 `unfrozen_pending_m2_dual_base`；不得凭旧阈值晋级。旧 [严格读取器](m3_protocol.py) 比对原 schema 的所有键和值，必将拒绝解冻配置。这是待本机审阅的迁移阻塞，**不要跳过校验**；旧实验按基线提交连同旧配置复现，M2 双基座验收后才另行批准新协议及运行器接线。
- 现役、生产、回滚包与历史 OOF 不改；阶段退出、真实资产证据与阻断项查 [HANDOFF](HANDOFF.md)。新基座的公共 A/A、合法特征来源、票级实际结算须本机补证；这次配置与文档验收最多 UNIT_PASS。

## M2 黄金账本锁死后的物理目录归位蓝图（当前绝不提前搬迁）

- **结构原则**：以 `v4/` 为起点，大部分代码只展开 1 层，仅确实需要独立组织的小模块展开第 2 层，绝不建单文件同名子目录或 3+ 层套娃；代码内部始终遵守 `/ponytail` 最小完备实现、不写多余包装层。
- **目标一级目录**：`data/`（含必要二级如 `features/`）、`prediction/`、`products/`（按真实独立实现组织，不建空壳）、`bases/`（`champion/` + `research/`）、`infrastructure/`、`verification/`、`research/`、`release/`、`legacy/`（提纯后真正历史专属的 `m3_*` 入口）、`configs/`、`evidence/`。
- **单向依赖红线**：`data` 禁调 `prediction`/`products`，`prediction` 禁调 `products`，公共模块禁调 `bases`，新工程禁调 `legacy`，无循环依赖；当前已由 `tests/test_v4_m1_static_contracts.py` 的 AST 依赖红线先行锁死，待 M2 黄金账本锁死后再按本蓝图做行为不变的分批归位。
