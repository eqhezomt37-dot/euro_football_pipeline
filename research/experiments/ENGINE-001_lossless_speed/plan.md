# 实验计划

- **实验 ID**：ENGINE-001_lossless_speed
- **状态**：completed
- **假设**：通过正确性协议收口、确定性节点复用、标尺原始输出重用、Raw OOF 持久化和全局资源调度，可在不改变正式模型规格的前提下减少重复计算，并通过规定的等价验收。
- **基线与唯一变量**：基线为 `clean-baseline-20261129-v24-v23`，在 AMD Ryzen 7 7840HS（8 物理核 / 16 逻辑线程、约 28 GB RAM）及项目锁定运行环境下冻结。每次性能对照仅改变一个工程实现变量；正确性协议修复单独建立协议与基准，不与 E0 提速差异混算。
- **数据范围与指纹**：基准月度 33 窗口及对应冻结数据快照；每个 run 回填 `data_snapshot_sha`、展开配方哈希、代码 SHA、运行锁文件 SHA 与协议 SHA。具体指纹：待实测回填。
- **评估指标与判定规则**：默认要求 E0 逐位等价；若事先获准采用 E1，须记录显式容差且决策全一致。记录节点计数、cache 命中、CPU/wall time、峰值 RSS、磁盘 I/O 与等价差异。不得用效果非劣替代等价验收。
- **运行用途**：development
- **风险与停止条件**：缓存身份不完整、树后端随缓存开关改变、主训练与标尺上下文混用、全局资源超额、原始输出或最终决策出现未授权差异时，停止该优化并保留旧后端/实现作为默认。正确性修复导致的差异独立记录。
- **产物**：每个 `run_id` 的运行清单、任务计划、等价检查、计时和缓存统计；经验证的窗口级 `valid_raw_duals` 与 `cal_tail_raw_duals`；finding 证据与总结。实测结果尚未产生，不预填加速倍数。

## 阶段范围

- **阶段 A：正确性收口与基准冻结**。核对训练标签可用时点、标尺切分、缓存节点依赖和断点身份；先单独处理协议修复，再冻结正确基准并 profile 代表窗口。
- **阶段 B：最小严格无损提速包**。复用确定性族与真实同输入节点；纯融合函数复用一次标尺尾部预测；隔离主训练、标尺 head/tail 与 valid 上下文；保持原 `sklearn` 树后端。
- **阶段 C：全局资源调度与 Raw OOF 资产**。统一 CPU/RAM 预算、BLAS 线程控制及 single-flight；持久化 valid/cal 原始对偶输出，并验证融合/策略重放 `fit_count = 0`。
- 阶段 D 的事务变更日志特征增量、BT 直接求解器和原生树分箱替换仅列备选延后项；减少 seed、季度重训或更换标尺进入阶段 5/6 效果研究。

## 性能 run 最小记录字段

参照指南 §15.1，每次运行至少记录以下字段；具体值在实测后回填：

```yaml
run_id: REQUIRED
purpose: engineering_equivalence
baseline_run_id: clean-baseline-20261129-v24-v23
recipe_ids: [v23_early_clean, v24_early_clean]
expanded_recipe_hash: REQUIRED
engine_code_sha: REQUIRED
runtime_lock_sha: REQUIRED
data_snapshot_sha: REQUIRED
protocol_sha: REQUIRED
hardware: AMD Ryzen 7 7840HS, 8 physical cores / 16 logical threads, ~28 GB RAM
cache_state: cold | disk_warm | process_warm | local_change
resource_profile: REQUIRED
windows_expected: 33
windows_completed: REQUIRED
nodes_total: REQUIRED
nodes_unique: REQUIRED
nodes_fitted: REQUIRED
cache_hits: REQUIRED
wall_seconds: REQUIRED
peak_rss_gb: REQUIRED
equivalence_class: E0 | E1 | failed
max_raw_diff: REQUIRED
max_final_diff: REQUIRED
selected_candidate_diff_count: REQUIRED
settlement_diff_count: REQUIRED
status: planned | running | passed | failed
```

每个 run 还需记录节点未命中及原因、CPU time、磁盘读写和线程信息。冷跑、磁盘热、进程热与局部改参分开测量；完整性能重复次数和中位数待主控实测回填。

## E0 对照检查表

- [ ] 输入 schema、dtype、NaN/Inf、候选唯一键、行序、as-of 与训练标签可用时点一致。
- [ ] 展开配方、seed、decay、视角/组、特征顺序、超参、fallback 与 backend 一致。
- [ ] 对照每个模型族 raw dual、`cal_tail_raw_duals`、族 `ref_scales` 和融合 zpen SD。
- [ ] final score、同 dtype/NaN 规则、反对称和单场/同批一致性逐位核对。
- [ ] 逐组排序、同分 tie-break、全部 Top-K 与选中候选完全一致。
- [ ] 报价线选择、阈值、同场去重、五档结算及收益/风险序列完全一致。
- [ ] 分别记录冷跑、热跑和局部改参；不以热缓存结果代表冷跑收益。
- [ ] 若调整融合权重，从 `cal_tail_raw_duals` 重算 zpen SD；纯重放验证 `fit_count = 0`。

## 结论状态

已完成 7840HS 代表窗实测（`runs/engine001-bench-20261129/benchmark_summary.json`），结论状态 `supported`，详细数据与边界见 `summary.md` 及 `findings/F001..F003.md`。
