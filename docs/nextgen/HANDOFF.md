# 下一代工程交接：M3 Batch 2 历史记忆专项与零重训审计收官

这是当前进度的唯一入口。上半场工程收敛、M2 五线历史复刻、Research Base v1 冻结、M3 首轮 12 格能力地图、Batch 1 夜间 58 项单变量实验及 **Batch 2 历史记忆专项（30 组 Kaggle 4 核并行实验）+ 零重训纯 Unit 产品地图 + Evidence 分类整理** 已全部完成；当前处于 M3 科学研究阶段（非发布切流）。
现役 V3.4、`main`、`active.json` 和生产部署保持冻结；线上实际运行状态查[根交接](../../HANDOFF.md)。

## 阶段一览

| 阶段 | 当前状态 | 接手动作 |
| --- | --- | --- |
| M0 数据与生产对账 | 主体完成；M0.06、M0.08 保留已知例外 | 例外只限制对应结论，见下文 |
| M1 公共合同 | 时钟、数据、独立配方、结算与评估受合同保护；38 条 [Decision 不变量测试](../../tests/test_decision_invariants.py)覆盖关键反例 | 改实现先跑相应合同 |
| M2 双基座 | 五线 Champion Base 锁死；Big5 Early / Live 各 36 窗、合计 72 窗 P2 真重训，最大绝对差 `0.000e+00` | 对账读本机回执，不把历史 J1 当真 T−20 |
| ARCH-2 架构 | Wave 0–3 全部收官 | 停止主动扩大重构，只为具体研究需求改工程 |
| M3 研究 | 首轮 12 格能力地图、Batch 1 58 项实验与 Batch 2 历史记忆专项（30/30 完成）+ 零重训纯 Unit 地图 + Evidence 整理均已完成归档 | 下一阶段围绕 `M01_split_mcat`（进球 `36M–60M`、角球 `60M–72M`、牌盘 `36M`）× `T02_UNIT + 5STATE_EV_unit` 多种子融合、独立因果选单桥接与本机 4 个高敏族预热消融推进；不补采更早外部盘口 |
| M4 发布 | 旧 M3.11 冻结卡 HOLD，发布暂停 | 不切流；不把单测当作影子期验收 |

## M2 回执：哪里看数字

- P1 逐键重放：`artifacts/m2_p1_parity/`。P2 冻结底表重训：`artifacts/m2_p2_parity/`。
- Big5 全窗结果以 `artifacts/m2_p2_parity/big5_p2_full_36w.json` 为准；P3 源头分账见 `artifacts/m2_p3_parity/`。
- [五线历史验收回执](evidence/baseline/20261222_m2_champion_base_p1_p2_p3_verification.md)保留当时的单窗范围，不用旧报告替代后续全窗机器回执。
- [基线锁定测试](../../tests/test_v4_m2_baseline_lock.py)是入口；本机必须备齐真实资产并设置 `NEXTGEN_REQUIRE_M2_RECEIPTS=1`。
- 全窗复刻须区分 Dev 窗和暴露季评估窗；暴露季对账不等于允许用该季数据拟合或选择配方。

## 两个仍缺证的地方

- **M0.06**：生产历史缺全候选、资格或排序归档。[生产 A/A](../../verification/production_aa_verifier.py)缺层就阻断，不能从选中的单反推。
- **M0.08**：历史成熟时间含地板代理。`historical_parity` 保留原账，`causal_fixed` 必须另有可得时间与成熟证据。
- 真 T−20 的报价/特征时点、标签成熟、市场与来源覆盖分开核对。通过其中一项不等于完成其余两项。

## M3：Batch 1 与 Batch 2 历史专项均已完成

1. [冻结配置](../../configs/research_base_v1.yaml)仍是四组有序特征、模型参数、双 seed、数据指纹与成熟规则的唯一真源；首轮 12 格产物在 `artifacts/m3_six_cell_v1/`，报告见 [20261222_m3_six_cell_capability_map.md](evidence/research/20261222_m3_six_cell_capability_map.md)。
2. 第一批夜间 58 项单变量实验（58/58 DONE）报告见 [20261223_m3_night_batch_experiments.md](evidence/research/20261223_m3_night_batch_experiments.md)，产物在 `artifacts/m3_night_batch_v1/`。
3. **Batch 2 三线并行收官**（详见主报告 [20261224_m3_batch2_history_and_zero_retrain.md](evidence/research/20261224_m3_batch2_history_and_zero_retrain.md)，核心规律已沉淀至 [FINDINGS](FINDINGS.md)）：
   - **工作流 A（历史记忆专项）**：Kaggle 4 核并行（`caliyritwagner/euro-football-v4-m3-hist-full-gpu4w`）30/30 完成，评估落盘于 `artifacts/m3_history_memory_v1/eval_full/`。明确结论：**现阶段不补采 `15/16–18/19` 外部盘口**，`UNIT` 在 `60M` 达双轨峰值，角球优先用分治吃满本地 `60M–72M`。
   - **工作流 B（零重训纯 Unit 产品地图）**：0 次重训完成 Early/Live 每日 1/2/3/5/10 手因果容量矩阵、有无水门对照、消融选单差异与连续盘口格点审计，落盘于 `artifacts/m3_zero_retrain_b2/`。
   - **工作流 C（Evidence 整理）**：46 份历史证据按 `data/engineering/baseline/research` 归位（0 断链，`archive/` 未动）。
4. Live 仍固定为 `closing_J1_proxy_not_true_T20` 历史对照，成熟时间仍显式记账 `m008_floor_proxy_150m`；不自动晋升 Champion，不修改 Research Base v1。

`2026-27` 永久只读压测：不进 Kaggle 开发包，不参与训练、校准、选参或晋级。
WW、JC、ZC 按各自独立基座开展，不混入 Big5 的比较分母。

## 最小检查

- 项目配置：`python -B -m football_cli doctor`。返回 `CONFIG_OK_ONLY` 只说明配置能读取，不是资产验收。
- 机器生成文档：`python -B code/app/sync_docs.py --root . --check`。检查源文件与视图是否一致，不重写正文。

## 分工与追溯

- 协作红线看 [AGENTS](AGENTS.md)，找模块看 [ARCHITECTURE](ARCHITECTURE.md)，判断旧结论可否复用看 [FINDINGS](FINDINGS.md)。
- 只读归档：[总计划](archive/20261221_master_plan_v4.md)、[原实施合同](archive/20261221_execution_plan_m0_m4.md)、[决策原文](archive/20261221_decisions_d01_d171.md)。
- 归档保留原字节；跟随原文中的相对链接，请用[迁移前固定版本](https://github.com/eqhezomt37-dot/euro_football_pipeline/tree/fc0a7d32fd95bea615aa7b5e692bca7f8f2dd8db/docs/nextgen)。
- [证据索引](evidence/README.md)与[证据路径迁移表](evidence/MIGRATION_INDEX.md)连接原始收据，不在此重抄。
