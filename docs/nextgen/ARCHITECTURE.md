# 下一代工程：系统结构与 L0–L9 代码地图

从 [football_cli.py](../../football_cli.py) 进入。两套基座共用同一条数据、预测和评估链，不是两套部署。
本图回答“某个规则在哪里实现”；阶段进度查 [HANDOFF](HANDOFF.md)，实验效果查 [FINDINGS](FINDINGS.md)。

## 从输入到产品

```text
报价、赛程、赛果 → 按决策时间冻结快照 → 合法机会与特征
                                               ↓
逐窗评估与收据 ← 选单 / 组票 / 结算 ← 冻结预测与校准
```

| 职责 | 唯一落点或入口 | 读接口时要区分的事 |
| --- | --- | --- |
| L0 来源与身份 | [赔率展开](../../dataprep/odds_expand.py)、[来源标准化](../../dataprep/odds.py)、[键转换](../../dataprep/polars_ops.py) | 原始报价和模型推导值不能混作一条观测 |
| L1 时钟与快照 | [clock](../../dataprep/clock.py)、[as-of 合同](../../infrastructure/contracts.py) | 按冻结赛程的决策时刻截断；执行迟到不扩大信息范围 |
| L2 机会空间 | [ALL_20](../../dataprep/all20_pool.py)、[域准入](../../dataprep/expanded_domain_contract.py) | 以比赛、市场、方向、盘口、来源与时点配对；未配对量另列 |
| L3 特征 | [注册表](../../dataprep/features/feature_registry.py)、[as-of](../../dataprep/features/features_asof.py)、[统一构表器](../../dataprep/features/unified_feature_builder.py) | 列存在不等于在决策时可得 |
| L4 标签与训练样本 | [sample_recipe](../../prediction/sample_recipe.py) | 市场行、整票和期次用各自目标，按成熟时间切训练折 |
| L5 视角与模型族 | [引擎](../../prediction/engine.py)、[适配器](../../prediction/model_adapters.py)、[V4 研究配方](../../scripts/v4_recipes.py) | 同一配方、底表和种子才可比较重训输出 |
| L6 记忆、衰减、重训 | [研究基座配置入口](../../bases/research_base.py)；[历史日历算子](../../legacy/m3_schedule_utils.py)只作对照 | 实际可用历史可能短于名义训练窗 |
| L7 融合、标尺与校准 | [ScoreStages](../../prediction/engine.py)；[旧锁包 OOF](../../model/core/raw_oof_store.py)用于复刻 | 原始概率、融合值及策略分不是同一尺度 |
| L8 资格、排序与组票 | [policy](../../products/policy.py)（V4 唯一权威在线算子 `select_v4_online`）与 [v4_inference_bundle](../../verification/v4_inference_bundle.py)（`v2_decision_contract` 独立版本化验签与 `strategy_recipe_to_online_kwargs`） | 保留完整打分批次与逐波收据；`history_water_min` / `exec_water_min` 真正解耦、权威 5 步成熟与每波每场 Top1（`wave_fixture_best`）及 `history_binding` 模型尺度隔离由唯一算子与 v2 Schema 硬锁；旧 v1 Release 保留追溯但禁止静默升级 |
| L9 结算与评价 | [结算](../../products/settlement.py)、[共用结算函数](../../infrastructure/settlement_leaves.py)、[评价协议](../../infrastructure/eval_protocol.py) | 纯单位、港水盈亏、整票实赔、期级奖金独立核算 |

L0–L9 表示业务职责，不是十轮实验；历史验证等级、变量编号见[归档总计划](archive/20261221_master_plan_v4.md)。

## 两套基座，各验证什么

- **Champion Base**：[Big5](../../bases/big5_parity.py)、[WW / JC](../../bases/addons_parity.py)、[ZC](../../bases/zc_parity.py)复刻现役口径，只对声明的输入和分母作承诺。
- P1 对冻结预测与历史账本；P2 对固定配方重训后的预测；P3 对更上游来源与时点，历史代理和因果修正分账。
- **Research Base**：[research_base](../../bases/research_base.py)从版本化配置展开研究对照；换预测器不自动更换产品策略。
- [生产 A/A 核验](../../verification/production_aa_verifier.py)与两者不同：逐级比较有来源的生产快照和重放记录。

## 身份与六维配置卡

系统版本管理工程合同和功能里程碑，配置卡管理每次实验变量；版本改名不等于生产切流。六维字段为 system_version、feature_recipe（有序列、变换与缺失合同）、training_quote（市场、时点及来源）、model_recipe（目标、先验、模型、窗长和种子）、training_environment（实际版本、设备与线程，按分片记录）、decision_recipe（分数、资格与排序）。
scripts/v4_recipes.py::build_config_card 将六维规范化为 UTF-8 JSON（键排序、紧凑分隔、拒绝非有限浮点），以完整 SHA256 为 config_id，短码仅展示；调用者提供完整合同，未知环境不伪造。产品 ID、底表及窗口签名、运行 ID、Git SHA、发布状态作为独立来源元数据。
旧路径、注册键、权重、回执和签名只读兼容；Slim38F 历史名解析为 Slim39F 前验证完整有序特征及除名称外配方等价，其他别名不猜测。不改变既有签包哈希，不修改 active.json。

## 运行、资产与发布

- [执行器](../../infrastructure/executor.py)维护逐窗运行状态；[manifest](../../infrastructure/manifest.py)绑定逐窗身份；[replay](../../infrastructure/replay.py)处理回放。
- [资产检查](../../infrastructure/assets.py)与实际消费分别验收；文件存在或哈希一致不代表训练、回放已通过。
- `configs/` 存版本化输入，`artifacts/` 存生成物，`data/` 是数据资产，不是 `dataprep/` 源码包。
- [发布包门禁](../../release/release_guard.py)、[影子对比](../../release/shadow_diff.py)与 [五线指针存储](../../code/app/release/lane_pointers.py)（`rollback_lane` 忠实恢复目标不可变 Release 的 `READY`/`EMPTY` 状态并做 CAS 校验）负责逐线核验；有模块不代表获准切流。

## 依赖方向

- [AST 静态合同](../../tests/test_v4_m1_static_contracts.py)锁定无环 DAG；核心不得依赖 `legacy/`。
- [架构门禁](../../tests/test_architecture_fitness.py)禁止核心层反向导入 `scripts/`，并已硬锁定禁止 V4 核心层回流导入已解除的旧入口（`model.pipelines.{predict_daily,predict_addons}`、`model.policy.auto_adapt`、`model.registry.deployment`、`code.ingest.sync_ultra_5dollar`）；标准指标与回放共用计算由 [eval_protocol](../../infrastructure/eval_protocol.py) 提供。
- `infrastructure/` 不反向依赖业务包；唯一精确例外为 executor → dataprep.clock，同样参加环检测。
- `dataprep/` 不调用预测或产品层；`prediction/` 不调用选单、基座和发布层；`products/` 不反向调用基座或发布。
- `legacy/` 保留研究对照与历史 oracle；不可新增历史 runner 来绕开统一入口。现役冻结包 joblib 类路径（Cat D，共 13 文件，含字节级实证锁定的 `model/core/canonical_center.py`、`v2_engine.py`、`settlement_probability_head.py` 等）在 M4 切流与冷载替代前保持保护。
- 已退役执行器在[固定历史树](https://github.com/eqhezomt37-dot/euro_football_pipeline/tree/815324e7cefb51f299638ac3408ba034bceebec6/legacy)查看，不是当前可调用入口。

## 边界的原始定义

- [ADR：双轨五线与公平适配](../archive/decisions/ADR-008_V4双轨五线与公平策略适配.md)说明为什么共享引擎而不共享各线配方。
- [决策原文](archive/20261221_decisions_d01_d171.md)与[原执行合同](archive/20261221_execution_plan_m0_m4.md)提供设计依据，不取代现行代码与回执。
