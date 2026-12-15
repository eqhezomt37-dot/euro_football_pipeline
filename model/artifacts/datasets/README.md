# `model/artifacts/datasets/` 底表目录速查

> 本目录同时存放现役主底表与历史回放保留旧表。引用前请先核对下表，严禁把已退役旧表当作现役数据或真实 `T-20` 参照表（详细依据见 [数据已知事实与例外台账.md](../../../docs/数据已知事实与例外台账.md)）。

## 现役有效底表（唯二主表 + 辅助列）

- `big5_v32_dataset.parquet`：**五大临盘现役主底表**（硬终盘代理报价，配合训练期反对称水位抖动 `J1 σ=0.008` 与 `V3.4` 临盘模型训练/评估）。
- `big5_v32_early1900_dataset.parquet`：**五大早盘现役主底表**（严格因果 `19:00` 重定价，用于 `V3.4` 早盘与扩展线对齐）。
- `big5_v32_s_tier_early_cols.parquet` / `big5_v32_s_tier_live_cols.parquet`：早/临盘 S 级扩展特征辅助列（由 `scripts/retrain_monthly.py` 月训自动刷新）。

## 已退役 / 仅历史回放保留（严禁当作现役或真 `T-20`）

- `big5_v32_live_t20_train_clean.parquet` & `big5_v32_live_t20_dataset.parquet`：**已彻底退役**。因 `fixture_odds_history` 角/牌缺少临场高频 tick，实际存的是赛前 `26～70h` 稀疏软初盘（与线上真 `T-20` 水位相关仅 `-0.014`）；仅留给 `scripts/eval_benchmark.py --track live` 历史兼容，禁止用于任何新实验或对比参照。
- `big5_v3_dataset.parquet`、`big5_v2_dataset.parquet`、`big5_v31_*`、`big5_v32_*_ablation_cols.parquet`、`big5_v32_move_t20_cols.parquet`：**历史版本或已结案消融缓存**，仅留作旧实验追溯，不参与现役训练与评估。
