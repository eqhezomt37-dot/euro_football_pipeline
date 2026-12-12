# 发现卡

- **发现 ID / 日期**：F002 / 2026-11-29
- **结论状态**：supported
- **证据状态**：7840HS 真实小窗实测通过 E0 逐位等价与 `fit_count = 0`（`engine001-bench-20261129`）
- **适用范围**：标尺尾部预测融合复用，以及基于已持久化 valid/cal 原始对偶分数的融合与策略重放。
- **观察**：抽离 `combine_view_family_duals` 与 `compute_ref_scales_from_duals` 消除标尺二次预测，实测 `max_diff = 0.000e+00`。基于 `RawOOFStore` 落盘 `valid_raw_duals` 与 `cal_tail_raw_duals` 后，单窗原配方重放仅需 `0.1706s`（`fit_count = 0`，diff `0.000e+00`）；去掉 `xgb_reg` 并调整 `zpen_gamma=0.20` 的新融合重放仅需 `0.1758s`（`fit_count = 0`，相对 legacy `67.06s` 提速 381.4x）。
- **证据与来源实验**：ENGINE-001 `runs/engine001-bench-20261129/benchmark_summary.json`；`tests/test_strategy_replay.py`；指南 §7.3、§8、§13.2。
- **限制条件**：必须保留族 SD、clip（`[-3, 3]`）、族加权、视角均值、zpen 与子包融合的原处理顺序。改变权重时须用对应 `cal_tail_raw_duals` 重新计算 zpen SD；不得先平均再 zpen，也不得以历史 OOF 替代当前标尺定义。
- **复用建议**：阶段 5 所有融合权重、模型族消融、zpen、阈值与策略研究统一通过 `RawOOFStore` 在 `fit_count = 0` 下重放。
