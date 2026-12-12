# 实验计划

- **实验 ID**：EXP-P5-01
- **状态**：completed（2026-11-29 实跑归档）
- **假设**：相较固定 V2.4 `score >= 2.1`，因果滚动分位数、轮次 Top-K、每日 Top-1 或结构性风控可能改善命中率与回撤；任何改进须结合逐季一致性审视。实盘主池与理论退档池不得混算。
- **基线与唯一变量**：输入为冻结干净基线 V2.4/V2.3 OOF；主评估只使用 `Real_Executable / orig_main`、同场最高分单注和真实港水结算。单项策略只改变门槛/限额；理论退档研究池单列比较 `exec_hk >= 0.75` 与 `>= 1.00`。
- **数据范围与指纹**：`model/artifacts/runs/clean-baseline-20261129-v24-v23/` 内 `v24_early_clean_dev_oof.parquet`、`v23_early_clean_dev_oof.parquet`（Dev：2023-24 至 2025-26）及两份 `*_ref2627_oof.parquet`（2026-27 只读参考）。流程只读 OOF，`fit_count = 0`。运行目录与产物见 `outputs/`。
- **评估指标与判定规则**：汇总注数、不败率、去走胜率、任何盈利率、单日/单轮最差净收益、最大回撤、最大连黑、真实港水累计净收益与平注 ROI；另按赛季和联赛、玩法、方向展开。细分结论必须同时通过逐季一致性、样本量门槛与因果滚动验证，否则仅列研究假设，不产生线上黑白名单。
- **运行用途**：development
- **风险与停止条件**：2026-27 仅只读评估，不选门槛；滚动分位数只用同赛季严格早于当前轮次的最近 12/20 轮，同场先按最高分去重，历史不足时采用固定基线门槛 2.1。策略对照不构成部署授权，稀疏赛季与切片不作确定性结论。
- **产物**：`outputs/strategy_comparison.csv`、`outputs/seasonal_consistency.csv`、`outputs/slice_diagnostics.csv`、`outputs/strategy_report.md`；实跑结论见 `summary.md`。
