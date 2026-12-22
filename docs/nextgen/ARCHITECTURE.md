# V4 Clean Architecture：一个公共工程，两套基座，五条独立产品线

当前进度与阻塞只查 [V4 交接](HANDOFF.md)；实施顺序见 [执行手册](EXECUTION_PLAN.md)，研究范围见 [总计划](MASTER_PLAN.md)，决策边界见 [决策契约](DECISIONS.md) 与 [ADR-008](../decisions/ADR-008_V4双轨五线与公平策略适配.md)。本文区分“已有模块能做什么”和“还需要哪种复刻证据”，不登记发布结论。

## 基座和比较对象

- **Champion Base** 是现役 V3.4 的复刻对照，不是新研究赢家。P1 先用冻结预测、合法机会、票规与结算复刻逐键账本；P2 用冻结训练底表和配方重跑对照；P3 从更上游按时点重建，分别登记历史代理和因果修正。五线 P1/P2/P3 真数据验收见 [M2 验收回执](evidence/20261222_m2_champion_base_p1_p2_p3_verification.md)。
- **Research Base** 是版本化、稳定的研究标尺。M2 起步建议 LightGBM + Logistic（含 XGBoost 挑战者）、通过因果审计的合法 Full 特征、36 月历史、逐月重训、无时间衰减、等权；最终配方待用户正式确认。单次胜出不改基座。17/30 不是强制宽度；A4 保留为候选；修复后的 J0/J1 配对区间跨零，不淘汰 J1。
- 两个基座用配置选择数据、配方与时钟，复用数据/特征/训练预测/评估/执行/追溯，**不另建两套工程**。五线独立产品配方与发布/回滚。Big5 Early 与 Live 各自冻结；WW 与 JC 使用独立 55F 七档头，ZC 独立 5F，见 [附加产品构造与归档](../../model/pipelines/predict_addons.py)、[WW 头](../../model/heads/ww.py)、[JC 头](../../model/heads/jc.py)。不得用 16F 三分类壳复刻这三线。
- **研究方式**：冻结基座与共同机会键，一次改一个变量；只对事先写明机制的有限交互做联合对照。按 D29 分开记模型、策略、产品及适用域结论。局部有效但产品不采用，也是结果；Pareto 候选只保留少量互补角色，写明休眠与重新启用条件，不把局部胜负写成永久淘汰。
- **边界**：现役 V3.4、main 与 active.json 不变，旧 M3.11 卡 HOLD，M4 暂停。2026-27 已暴露，永久只读压测，不能训练、校准、选参或晋级。新研究用 ALL_20，不加 BTTS；Derived_Star 理论价可与真价统一核算实水，但必须带来源，可拆账，不能称为真实成交。新业务口径不得反改历史 P1；因果修正独立出账。

## L0–L9 职责与已归位目录落点

下表是职责归属，不是十轮依序选冠军，也不新建十套目录或服务。**VL0–VL4** 是 D156 验证等级（历史代码/收据可能仍写 L0–L4）；**CAP01–CAP14** 是总计划原 L01–L14 能力盘点；**RV00–RV12** 是研究变量；只有下面的 L0–L9 表示业务职责。

| 职责 | 实际接口与数据去向 | 验收边界 |
|---|---|---|
| L0 原始事实、来源、身份 | [odds_expand](../../dataprep/odds_expand.py) 的 `expand_5dollar_ticks` 展开 Bet365 tick；[odds](../../dataprep/odds.py) 的 `standardize_corner_quotes` 保留角球来源与阶段；[polars_ops](../../dataprep/polars_ops.py) 用 `normalize_ids` 和精确盘口键关联 | 比赛 ID 为 Int64，原始异常与来源不丢；有时间值不等于有可得性证据 |
| L1 时钟与快照 | [clock](../../dataprep/clock.py) 的 `schedule_asof / planned_cutoff / latest_asof` 按赛程版本、来源时间及可得时间截断；[contracts](../../infrastructure/contracts.py) 提供 `assert_asof` | Early 18:55 触发、19:00 计划；Live 真 T−20 与 closing 代理分账；ZC 截售时钟独立 |
| L2 市场池与机会 | [contracts](../../infrastructure/contracts.py) 的 `CandidateKey`、[all20_pool](../../dataprep/all20_pool.py)、[扩域合同](../../dataprep/expanded_domain_contract.py) 与 [历史 B1 准入](https://github.com/eqhezomt37-dot/euro_football_pipeline/blob/815324e7cefb51f299638ac3408ba034bceebec6/legacy/m3_b1_pipeline.py) 定义机会身份或筛选 | 比较固定市场、方向、线、来源与时点，共同键和未配对量分列；ALL_20 不含 BTTS |
| L3 特征与配方 | [feature_registry](../../dataprep/features/feature_registry.py) 登记依赖与缺失策略；[features_asof](../../dataprep/features/features_asof.py) 截历史，[统一表](../../dataprep/features/unified_feature_builder.py) 为已有计算路径 | 注册不等于计算或可得性证明；古早快照缺证明标未知，Full 先逐源核因果 |
| L4 目标、标签、样本、权重 | [sample_recipe](../../prediction/sample_recipe.py) 的 `five_state_target / prepare_fold / prepare_jc_fold / prepare_zc_fold` 区分市场、整票、期 | 成熟标签严格早于训练截止、同场不跨集合，缺奖或缺报价不填零 |
| L5 模型族与视角 | [engine](../../prediction/engine.py) 的 `Engine.fit` 消费指定 View/Family/Recipe，产出冻结预测器；[model_adapters](../../prediction/model_adapters.py) 提供确定性序列化及各族适配 | P2 比较依赖冻结底表、种子与配方；共享工程不等于共享头或阈值 |
| L6 历史、周期、衰减 | [历史日历算子](../../legacy/m3_schedule_utils.py) 的 `retrain_schedule / exponential_weights / effective_sample_size` | 记录实际 fit 窗数、间隔与 ESS，不把代理周期冒充实际拟合 |
| L7 融合、标尺、校准、分歧 | [engine](../../prediction/engine.py) 的 `ScoreStages` 分开原始预测、融合、cal-tail 标尺、可选概率校准；[原始 OOF](../../model/core/raw_oof_store.py) 在现役口径融合并计算族间分歧 | 分数单位与机会集合必须匹配；不能把 A4 概率直接送进现役策略分门槛 |
| L8 排序、过滤、选单、组票 | [policy](../../products/policy.py) 的 `run_big5_early_policy / run_big5_live_policy` 先用完整打分批次后筛资格，副线复用 `select_ww_win_dd_v2 / build_jc_parlays_rule_b` 和 ZC 组票函数 | 全候选、资格、选中与轮空逐键对账；固定预测的策略比较不重训 |
| L9 投入、结算、风险 | [policy](../../products/policy.py) 的 `settle_market_rows / settle_jc_ticket / settle_zc_issue`；[eval_protocol](../../infrastructure/eval_protocol.py) 的 `evaluate_15col_bridge` 调用 [现役评估器](../../scripts/eval_benchmark.py) | 北京时间正午切销售日；纯单位、来源可拆的港水和真实票款分账，WW 同报命中日与净盈利日 |
| 双基座与核验 | [Big5 复刻](../../bases/big5_parity.py)、[WW/JC 复刻](../../bases/addons_parity.py)、[ZC 复刻](../../bases/zc_parity.py)、[Research Base](../../bases/research_base.py)、[生产 A/A 核验](../../verification/production_aa_verifier.py) | 五线 P1/P2/P3 黄金账本已锁死；生产 A/A 拒绝由已选单反推全候选 |
| 跨层：执行、评估、身份、回放 | [executor](../../infrastructure/executor.py) 的 `run_windows` 用 [manifest](../../infrastructure/manifest.py) 校验逐窗资产；[replay](../../infrastructure/replay.py) 调用现役 selector/评估器；[eval_protocol](../../infrastructure/eval_protocol.py) 为共享评估入口（含日聚合 Bootstrap 无损提速） | 版本与资产身份不符禁止复用；全核心包 0 循环依赖、0 核心→legacy 依赖 |

## 历史 M3/M4 文件处置清单（已归位至 `legacy/` 与 `release/`）

盘点范围：基线 `cc5912c` 下 27 个 M3 历史脚本已整体迁入 `legacy/`、3 个 M4 发布模块迁入 `release/`，Wave 3 已退役其中 12 个历史执行器（下表相应链接固定为旧 SHA）。当前 **15** 个 M3 oracle 与 **3** 个 M4 模块由 AST 测试锁定；不新增 `m3_13+` runner。

| 分类 | 现有文件 | 保留什么 / 不再用于什么 |
|---|---|---|
| 有价值独立算法 | [m3_03_feature_ablation.py](../../legacy/m3_03_feature_ablation.py)、[m3_04_window_runner.py](../../legacy/m3_04_window_runner.py)、[m3_schedule_utils.py](../../legacy/m3_schedule_utils.py) | 折内缩放、共同分母、窗口规划、半衰期与 ESS |
| 有价值独立算法 | [m3_06_t20_compare.py](../../legacy/m3_06_t20_compare.py)、[m3_09_early_live_contract.py](../../legacy/m3_09_early_live_contract.py)、[m3_postprocess.py](../../legacy/m3_postprocess.py)、[m3_07_calibration_sweep.py](../../legacy/m3_07_calibration_sweep.py)、[m3_08_policy_sweep.py](../../legacy/m3_08_policy_sweep.py) | 同键配对、盘口偏差、冻结分数后处理、前向校准与等预算阈值对照 |
| 有价值独立算法 | [m3_10_real_ticket_contract.py](../../legacy/m3_10_real_ticket_contract.py)、[m3_wave_spec.py](../../legacy/m3_wave_spec.py) | 完整票面合同与合法报价规则；不再驱动旧波次晋级 |
| 发布与监控（M4 暂停） | [m4_01_release_bundle.py](../../release/m4_01_release_bundle.py)、[m4_02_monitor_rules.py](../../release/m4_02_monitor_rules.py)、[m4_03_shadow_gate.py](../../release/m4_03_shadow_gate.py) | 锁包/回滚身份、监控状态机、按线影子审批合同；保留代码，M4 不开跑 |
| 重复执行器 | [m3_02_arch_runner.py](https://github.com/eqhezomt37-dot/euro_football_pipeline/blob/815324e7cefb51f299638ac3408ba034bceebec6/legacy/m3_02_arch_runner.py)、[m3_03_ablation_runner.py](https://github.com/eqhezomt37-dot/euro_football_pipeline/blob/815324e7cefb51f299638ac3408ba034bceebec6/legacy/m3_03_ablation_runner.py)、[m3_05_expanded_and_history_runner.py](https://github.com/eqhezomt37-dot/euro_football_pipeline/blob/815324e7cefb51f299638ac3408ba034bceebec6/legacy/m3_05_expanded_and_history_runner.py)、[m3_b1_big5_runner.py](https://github.com/eqhezomt37-dot/euro_football_pipeline/blob/815324e7cefb51f299638ac3408ba034bceebec6/legacy/m3_b1_big5_runner.py)、[m3_b1_pipeline.py](https://github.com/eqhezomt37-dot/euro_football_pipeline/blob/815324e7cefb51f299638ac3408ba034bceebec6/legacy/m3_b1_pipeline.py) | 仅作历史参数与资产追溯，固定提交复现，不再作为当前入口 |
| 重复评估实现 | [m3_eval_cards.py](../../legacy/m3_eval_cards.py)、[m3_eval_fast.py](../../legacy/m3_eval_fast.py)、[m3_finalist_gate.py](../../legacy/m3_finalist_gate.py)、[m3_11_finalist_freeze.py](../../legacy/m3_11_finalist_freeze.py) | 仅保留历史卡片/门禁追溯；新五线指标统一由 `infrastructure/eval_protocol.py` 裁决 |
| 错误业务实现 | [m3_b1_addons_runner.py](https://github.com/eqhezomt37-dot/euro_football_pipeline/blob/815324e7cefb51f299638ac3408ba034bceebec6/legacy/m3_b1_addons_runner.py)、[m3_10_real_ticket_runner.py](https://github.com/eqhezomt37-dot/euro_football_pipeline/blob/815324e7cefb51f299638ac3408ba034bceebec6/legacy/m3_10_real_ticket_runner.py)、[m3_07_09_zero_retrain_runner.py](https://github.com/eqhezomt37-dot/euro_football_pipeline/blob/815324e7cefb51f299638ac3408ba034bceebec6/legacy/m3_07_09_zero_retrain_runner.py)、[m3_11_finalist_freeze_runner.py](https://github.com/eqhezomt37-dot/euro_football_pipeline/blob/815324e7cefb51f299638ac3408ba034bceebec6/legacy/m3_11_finalist_freeze_runner.py) | 16F 壳与旧冻结卡已废弃，不替代现役独立头与实赔率 |
| 仅用于历史证据复现 | [m3_protocol.py](../../legacy/m3_protocol.py)、[m3_pre_freeze_controls.py](https://github.com/eqhezomt37-dot/euro_football_pipeline/blob/815324e7cefb51f299638ac3408ba034bceebec6/legacy/m3_pre_freeze_controls.py)、[m3_06_t20_runner.py](https://github.com/eqhezomt37-dot/euro_football_pipeline/blob/815324e7cefb51f299638ac3408ba034bceebec6/legacy/m3_06_t20_runner.py)、[m3_12_all20_pool_runner.py](https://github.com/eqhezomt37-dot/euro_football_pipeline/blob/815324e7cefb51f299638ac3408ba034bceebec6/legacy/m3_12_all20_pool_runner.py) | 保留历史预注册快照与诊断证据复现 |

## 物理目录结构与依赖红线（已落盘并由 AST 强制锁死）

- **结构原则**：根目录按业务职责直接设包，一层为主、两层封顶；入口为 `python -m football_cli`，不保留版本号包或转发垫片。
- **已落盘目录**：`infrastructure/`、`dataprep/`（含 `features/`；根 `data/` 仍为资产目录）、`prediction/`、`products/`、`bases/`（两套基座模块平铺）、`verification/`、`release/`、`legacy/`、`configs/`、`docs/nextgen/evidence/`。
- **单向依赖红线**：由 `tests/test_v4_m1_static_contracts.py` 使用 `graphlib.TopologicalSorter` 与 `importlib.util.resolve_name` 静态锁死：
  - `infrastructure` 禁反向依赖业务层，仅保留 `infrastructure.executor → dataprep.clock` 精确例外，且该边仍参与环检测；
  - `dataprep` 禁调 `prediction`/`products`/`bases`/`verification`/`release`/`legacy`；
  - `prediction` 禁调 `products`/`bases`/`verification`/`release`/`legacy`；
  - `products` 禁调 `bases`/`verification`/`release`/`legacy`；
  - 非 `legacy` 核心包禁调 `legacy`（0 条豁免）；
  - 全核心包严格 0 循环依赖。
