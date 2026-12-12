# EXP-P6-03：V2.4 水位倾斜特征消融

## 实验目的与假设

检验路线 A：盘口水位继续用于计算等效盘口档位 `water_edge_eff`，但不作为独立模型输入，移除 `mkt_water_skew` 后是否能缓解 V2.4 约 93% 的低水侧选单偏差，并改善港水分桶分布、不败率、回撤和真实含港水净收益。

核心假设是训练标签 `unit` 不含港水收益，而 `mkt_water_skew` 将水位倾斜作为独立预测信号，可能强化低水侧偏差。实验仅检验这一项特征的增量作用。

## 设计边界与评估口径

- 严格读取冻结基线 `v24_early_clean_dev_oof.parquet` 与 `v24_early_clean_ref2627_oof.parquet`，不重跑基线、不改生产特征集或模型包。
- 候选从 `V2_4_EARLY_CLEAN` 同步移除 core 与各玩法 dom 清单中的 `mkt_water_skew`，完整保留 `water_edge_eff` 和其他特征；沿用模型 ID `big5.closing_proxy_early.multi.v24_clean-v2.4.0`、原 `decay=0.992`、固定 OOS 标尺与 150 分钟赛果可用缓冲。
- 路线 A 不改盘口、水位的等效档位计算、标签、模型结构或报价执行规则。路线 B 属于独立后续研究，不与本实验混合，也不据本实验结果推断其效果。
- 评估沿用 `Real_Executable / orig_main / min_hk=0.76`、同场最多一单、Top-3/Top-5 分数底线 `0.8`、固定门槛 `2.1`。以港水与配对 `pair_id` 还原对手港水，计算低水侧比例；真实净收益按冻结基线的 `_real_pnl` 口径。
- Dev 严格限定 2023-24、2024-25、2025-26；`all` 仅合并这三季。2026-27 是只读参考季，不参与统计决策。按轮配对 Bootstrap 使用 Dev 数据、10,000 次重采样。

## 执行顺序

1. 先用 `season_frozen` 快筛：3 个 Dev 赛季与只读参考季各 1 窗，默认 4 个窗口，目标约 5 分钟。确认特征、低水侧比例及收益指标没有明显恶化后再继续；快筛输出留在 `outputs/season_frozen/`。
2. 再用 4 个进程执行 `monthly` 正式复核：按 clean baseline 同口径每 4 个相对轮次一窗，Dev 共 33 窗，并对 2026-27 做只读参考切窗，目标 15–20 分钟。输出留在 `outputs/monthly/formal/`；窗口可断点续跑。

## 停损与验收

- 快筛若 Top-5 Dev 不败率下降超过 1 个百分点，或真实含水净收益显著转差，暂停正式复核并记录停损原因。
- 按 ADR-001 的“命中率优先、回撤其次、ROI 再次”门槛评估：候选 Top-5 Dev 不败率须提升至少 0.5 个百分点，最大回撤不得恶化，且至少 2/3 个 Dev 赛季不败率改善；按轮 Bootstrap 95% 区间与双侧显著性作为一致性证据，真实含水净收益及 ROI 单独报告。未达门槛时不推广该特征变更，结果标记为 rejected 或 inconclusive，并按证据强弱区分。
- 所有判断只依据 Dev 数据；2026-27 结果仅描述，不参与阈值选择或推广判决。实测完成后再补实验结果与研究总账，不预填结论。

## 产物

- Dev 与 2026-27 候选 OOF、`comparison.csv`、`water_bucket_diagnostics.csv`、`paired_bootstrap.csv` 和简洁中文 `report.md`。
- `--window-limit` 结果隔离到相应 cadence 下的 `smoke/` 目录；完整结果写入 `formal/`。
