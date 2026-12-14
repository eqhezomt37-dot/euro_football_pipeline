# `v32_new_features.py` 规范球队键隔离排雷终审报告（EXP-V34-V32-CANONICAL-AUDIT）

> **最终结论：主轨（早盘/临场）有条件 `GO`，但 `2027-01-04` 月训前有 1 个必补缓存断链（`retrain_monthly.py` 未刷新 `big5_v32_s_tier_early_cols.parquet`）必须一并补齐，否则 `JC-V3.3` 与 `ww_win_dd` 会继续吃旧 raw-ID 缓存且缺失新月场次。**

## 一、隔离与数据底表核验（生产零污染）

- 全程在 `research/experiments/EXP-V34-V32-CANONICAL-AUDIT/` 内隔离运行，主库只读，线上缓存 `data/runtime/cache/v32_event_edges_state.joblib` SHA-256 前后完全不变（`d18154d2...`），现役代码与模型包零改动。
- 59/59 单元测试与特征测试全绿；因果防泄漏与缓存失活键校验通过（`schema_ver == 2` + `alias_hash` + `db_stat`）。
- **核心归因（`outputs/event_edge_attribution.json` + `outputs/event_edge_diff_summary.json`）**：
  - 现行 `model/artifacts/datasets/big5_v32_dataset.parquet`（312,772 行 / 7,724 场）**本身已按规范球队键构建**：与隔离重建版对比，`state_adj_corner_shift` 0 行变化，`state_adj_event_edge` / `ad_event_edge` 超过 `1e-4` 为 **0 行**（最大差 `5.0e-5` 仅浮点舍入）。
  - 同库 `raw-ID` vs `规范键` 反事实差异仅集中于少量改名/合表场次：`state_adj_event_edge` / `state_adj_corner_shift` 实质变动 946 行（0.30%），`ad_event_edge` 实质变动 11,314 行（3.62%）。
  - 真正残留旧 raw-ID 的是 **`big5_v32_s_tier_live_cols.parquet`** 与 **`big5_v32_s_tier_early_cols.parquet`**：集中在英超、西甲 `2025-26` / `2026-27` 两季，共 **504 场 / 19,774 行**；注入 `EXP-JC-V33-BIG5/big5_jc_base_cache.parquet` 后 6,823/7,673 行 `state_adj_event_edge` 发生变化（`p95=0.090`、`max=0.656`，无新增 NaN）。

## 二、冻结现役包打分与 36 窗全量规范键回测（无任何退化）

1. **冻结现役临盘包打分（`prod-v33-live-20261214-c1-j1`，2025-26 + 2026-27 共 100,640 行 / 2,404 场）**：
   - 最大分差 `0.0273`，平均绝对分差 `1.30e-5`，**跨 `1.80` 门槛翻转 `0` 单（上翻 0、下翻 0）**。
2. **36 窗原生 J1（`σ=0.008`, `seed=42`）严格同宇宙 184,253 行北极星终审**（详见 `final_audit_metrics.md`）：
   - **现役口径（`zpen=0.30 @ 1.80`）**：
     - 原基准：1,140 单，不败 `64.21%`，纯 unit `+221.5`（回撤 `7.0`），实水 `+111.97u`（ROI `+9.82%`），连黑 `6/6`，26-27 `+9.0`。
     - 规范键：1,135 单，不败 `64.14%`，纯 unit `+219.0`（回撤 `7.0`），实水 `+110.30u`（ROI `+9.72%`），连黑 `6/6`，26-27 `+10.0`。
     - **等量 Top-K（1,140 单）**：不败 **`64.30%`**，纯 unit **`+224.0`**（回撤 `7.0`），实水 **`+114.36u`**（ROI **`+10.03%`**），全指标略优于原基准。
   - **V3.4 新临盘基准（`zpen=0.15 @ 1.82`）**：
     - 原基准：1,143 单，不败 `64.04%`，纯 unit `+219.0`（回撤 `6.5`），连黑 `4/6`，26-27 `+9.0`。
     - 规范键：1,150 单，不败 `63.91%`，纯 unit `+217.5`（回撤 `6.5`），连黑 `4/6`，26-27 `+9.0`。
     - **等量 Top-K（1,143 单）**：不败 **`64.04%`**，纯 unit `+218.5`（回撤 `6.5`），实水 `+108.50u`（ROI `+9.49%`），连黑 `4/6`，26-27 `+9.0`；9 切片与四季出单率漂移完全等价、无退化。

## 三、`2027-01-04` 月训链路审计（抓出 1 个必补实坑）

- `scripts/retrain_monthly.py` 当前执行顺序：
  1. `model.features.build_big5_v2` → 刷新 `big5_v32_dataset.parquet`（已走规范键，OK）
  2. `model.features.early1900_builder` → **只刷新 `big5_v32_early1900_dataset.parquet`**，**不会刷新 `big5_v32_s_tier_early_cols.parquet`**！
  3. `model.pipelines.predict_addons --train-all --refresh-inputs` → 经 `run_jc_v33_ww_explore.load_or_build_explore_base(refresh=True)` 调用 `run_jc_v33_big5.build_feature_table()`，直接读取 `big5_v32_s_tier_early_cols.parquet`！
- **结论**：月训脚本必须在 `early1900_builder` 之后、`predict_addons --train-all --refresh-inputs` 之前，补一步刷新 `big5_v32_s_tier_early_cols.parquet`（调用 `python -B -u -m model.features.v32_new_features --mode early`），同时顺手确认 `big5_v32_early1900_ablation_cols.parquet` 刷新链路，彻底杜绝新月样本 `NaN` 与旧 raw-ID 残留。

## 四、早盘 A 档单分（`z0.30`）× V7 纯双确认 VIP 精确对账

- 在生产早盘只保留一个 `F1_tree75 + zpen=0.30 + 停推算角` 分数列的前提下，与 V3.4 临盘（`F0_eq6 + zpen=0.15 @ 1.82`）做同场同盘同向双确认：
  - **`V7_A档单分_1.90`（`early z0.30 >= 1.90 ∩ live >= 1.82`）**：Dev `286` 单（占临盘 `24.2%`），整盘占比 **`33.2%`**，不败 **`67.83%`**，去走胜率 **`65.41%`**，独立纯 unit **`+76.0`**（回撤 `4.0`，连黑 `4/4`），四季全正（`123单/+17.5` / `132单/+49.5` / `31单/+9.0` \| 26-27 `5单/+3.0`），1.5u 叠加总临盘纯 unit `+224.5 → +262.5 (+38.0u)`，与原测 `z0.15`（`68.04% / +79.0`）基本等价，且生产早盘无需双套打分。
  - 备选 `V7_A档单分_1.85`（直接取 A 档正式早盘单与临盘单重合）：`322` 单（`27.2%`），不败 `66.77%`，独立纯 unit `+79.0`（回撤 `5.0`，连黑 `4/4`），1.5u 叠加 `+264.0 (+39.5u)`，规则极简零额外门槛。
