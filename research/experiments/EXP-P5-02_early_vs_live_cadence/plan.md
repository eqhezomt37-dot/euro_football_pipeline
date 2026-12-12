# EXP-P5-02：早盘 vs 临场与重训频率 × 时间衰减

- **实验 ID**：EXP-P5-02
- **状态**：planned
- **假设**：在相同 Dev 滚动窗口和真实主盘候选集上，临场首发信息可能改善命中与收益；重训频率与衰减速度的效果需分别比较，不能预设结论。
- **基线与唯一变量**：早盘 `v24_early_clean` 对临场 `v24_live_clean`，仅特征轨道不同；频率实验固定 `v24_early_clean`，比较 `season_frozen`、`half_season`、`monthly` 与多个 `decay`。
- **数据范围与指纹**：开发季 `2023-24`、`2024-25`、`2025-26`；使用运行时记录的数据指纹。验证窗口采用 S10 `availability_buffer_min=150`。
- **评估指标与判定规则**：`Real_Executable / orig_main` Top-3、Top-5 不败率、去走胜率、真实港水净收益、单日/单轮最差回撤、最大回撤与逐季一致性；早盘/临场调用 `paired_model_test` 报告 Delta 与 Bootstrap 检验。只有配对差异及区间支持时才讨论显著增益，不据单点均值下结论。
- **运行用途**：development
- **风险与停止条件**：首发特征可用性或主盘报价缺失会减少配对候选；smoke 与 formal 使用隔离断点。若数据/协议指纹不一致，停止合并结果。
- **产物**：`model/experiments/run_phase5_track_and_cadence.py`、窗口 OOF、配对明细、指标 CSV、频率衰减汇总与 Markdown 报告；真实结论待正式运行后写入 `summary.md`。
