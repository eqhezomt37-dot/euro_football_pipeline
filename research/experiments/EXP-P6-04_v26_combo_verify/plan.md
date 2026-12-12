# EXP-P6-04：V2.6 终极叠加实验

## 目标与口径

- 在 V2.4 早盘干净特征集上同时剔除阶段 5 的 17 项噪声特征及 `mkt_water_skew`，保留 `water_edge_eff`。
- 仅对内存数据副本按 `eff_line - line` 向量化修正历史盘口边际，不回写数据集。`hcap` 与 `under` 的 `line_adv`、`tgt_margin_mean`、`tgt_vs_hist_gap` 加 `delta`；`over` 减 `delta`。Sharpe 用原均值/Sharpe 反推分母（最小 0.5），不可反推时采用 1.5。
- 对比 `v26_d0992_combo` 与 `v26_d1000_combo`，训练仍沿用 V2.4 模型规格、150 分钟可用性缓冲及 sklearn 后端。
- `season_frozen` 每赛季一个冻结训练窗口；`monthly` 每四轮一个训练窗口。窗口任务展开到统一进程池，Windows `spawn`，worker 内 `outer_workers=1`、`inner_threads=2`、无模型磁盘缓存，并逐窗口 checkpoint。

## 选单和执行扫描

- 真实可执行池，原主盘最低港水 0.76，按 score 降序，同场最多一单。
- 九种选单：`top3`、`top5`、`top8`、`top10`（每轮底线 0.8）；固定阈值 2.1、1.8、1.5；`tiered_quota`（2.1 及以上全选 1u，其余 1.5 至 2.1 按分补至 10 单并计 0.5u）；`diversified_top8`（每轮 8 单以内且单一玩法至多 4 单）。
- 原主盘和四档安全退档 0.76、0.72、0.70、0.68；只有 `shift_hk` 达阈值且 `shift_unit` 非空才按退档盘口与结算，否则保留主盘结算。
- 先在完整双边 OOF 按 `pair_id` 还原对侧港水，再执行去重选单，以计算低水侧占比。

## 评估

- 对照冻结 V2.4 按月 OOF；若存在则附加同口径 `v25_decay10_prune` OOF。与 `season_frozen` 候选相比，冻结基线 cadence 不同，报告中标记该差异。
- 输出分季、全期及 2026-27 指标，并计算 Dev 加权不败率/ROI（20% / 35% / 45%）和含 2026-27 的综合观察分（15% / 30% / 40% / 15%）。
- 晋级标准以 top5 原主盘作为候选总评：风控要求 Dev 最大回撤不超过基线 1.5u、2025-26 回撤不超过基线，且 Dev 任一季不败率至少 55%、净收益不低于 -10u。`promote` 还要求全期不败率提升至少 1.5pp、3 季盈利、配对轮次 Bootstrap p < 0.10、2026-27 不败率不低于基线 2pp 以上；`shadow` 要求近季加权不败率提升至少 1pp、整体回撤不高于基线、盈利季不少于基线且全期净收益更高；其余为 `reject`。

## 产物

- `outputs/<cadence>/<formal|smoke>/<candidate>/dev_oof.parquet`
- `outputs/<cadence>/<formal|smoke>/<candidate>/ref2627_oof.parquet`
- `outputs/<cadence>/<formal|smoke>/summary_matrix.csv`
- `outputs/<cadence>/<formal|smoke>/seasonal_detail.csv`
- `outputs/<cadence>/<formal|smoke>/report.md`
