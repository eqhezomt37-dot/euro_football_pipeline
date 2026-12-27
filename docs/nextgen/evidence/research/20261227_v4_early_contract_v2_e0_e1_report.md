# V4 Early Contract V2 独立验收（E0）与 24-fit 科学评估报告（E1）

- **日期**：2026-12-27
- **科研工作树与分支**：`D:\euro_football_pipeline_v34_h2h`（`research/v34-h2h-advantage-decomposition`）
- **工程只读参考**：`D:\euro_football_pipeline`（`refactor/v4-clean-architecture @ a4c2e2e4c5b057170bc3e9bc3ff571ab2b0b026d`）
- **生产红线**：`main`、`active.json`、Champion Base、ECS、Shadow、生产 ModelScope 及 `2026-27` 暴露季严格冻结（`2026-27 == 0` 行参与）；Live 新增 `0 fits`；E2（`12 fits`）严格 `HOLD` 未动用。

## 1. 一句话裁决

- **E0 数据合同独立验收：`PASS`（0 fits）**——全部 10 项门禁独立核验通过，确认 Agent A 签发的 `big5_early_dev_43f_v2.parquet`（`250,024 × 144`）无泄露、无权威漂移且明确区分了版本更新与特征消融；旧 Early OOF 不可复用为新 43F/37F 结果，仅 31 窗日历、同键标签与 128 隔离账本可复用。
- **E1 6 窗配对评估（24/24 fits `VERIFIED`，冷载差 `0.0`）**：在统一新表上，**恢复后的 6 列（FIFA 4 列 + 严格教练 2 列）未带来统计显著增益**——6 项预注册 LL/RPS 配对检验经 Holm 校正全部 `p_holm = 1.0`，且 `new37F` 在全池、FIFA 活跃子集（330 场）及 2025-26 季均不劣于甚至略优于 `new43F`。
- **预算与 E2 裁决（保持科学结论边界）**：**E2 维持 `HOLD`（保留剩余 `17 / 116 fits` 预算）**；**`new37F + DUAL`（`B04_B + B04_C_xgb`）列为优先研究候选**，**`new43F` 保留为有效研究对照、不永久淘汰**，**六列特征计算能力继续保留，Early 生产数据合同保持不变**。六窗、单种子、整体六列消融及非因果批选诊断，不足以证明六列特征永久无效，也不足以支持修改生产数据依赖。

## 2. E0 独立门禁与版本差异核验（0 fits）

运行脚本：`research/experiments/EXP-V4-PRED-ARCH/e0_early_v2_contract_gate.py`
机器回执：`research/experiments/EXP-V4-PRED-ARCH/receipts/e0_early_v2_gate_receipt.json`（原字节 SHA-256：`c6de581c571a99fe8ab49a964c713ca75764bc8cd838b7b9db93c73f516c8e52`）
逐列差异表：`research/experiments/EXP-V4-PRED-ARCH/receipts/e0_early_v2_feature_diff.csv`

| 核验维度 | 门禁要求 | 实测结果 | 状态 |
| --- | --- | --- | --- |
| 新 43F Dev 表指纹与类型 | 精确 SHA + `250,024 × 144` + 物理 `int64` + `2026-27 == 0` | `4c13f4ca...`，`250,024` 行，`stress_rows=0`，`legal_mask_zero=0` | PASS |
| 5 份新旧 Parquet 原字节验签 | 单次读取验签，不读 `2026-27` 行入研究 | `dev_43f_v2` / `early_v2_full` / `strict_six_source` / `frozen_early_full` / `frozen_early_dev` 全部匹配 | PASS |
| 同表 `new43F` / `new37F` 投影 | 有序 43 列与剔除 6 列投影 SHA 锁定 | `new43F: 55ca9fef...`，`new37F: 9810e1b9...` | PASS |
| 5 列权威公式零漂移 | `ev11_rate_edge`、`ev11_r5_edge`、`rest_days_dir`、`games_7d_dir`、`games_14d_dir` | 全部 `0` 行变化、`0` 缺失掩码变化 | PASS |
| `tgt_*` 四列与工程回执一致 | 统一 19:00 合法桶（`P1-Early-01`） | `10,462` / `40,657` / `10,291` / `10,462` 行变化，逐列完全匹配 | PASS |
| FIFA 4 列恢复与成熟时间护栏 | 精确恢复 414 行且无越界成熟时间 | 变化并集 `414` 行（`2022-23`: 204、`2023-24`: 210、`2024-25/2025-26`: 0），`fifa_maturity_bound_violations=0` | PASS |
| 教练 2 列 / 裁判 6 列 / xG 2 列版本变化 | 逐季核对并与特征消融分离 | 教练 `7,656` / `75,934` 行、裁判 `18,156–89,428` 行、xG `1,746` 行；旧 Early OOF 不可复用为新结果 | PASS |
| 128 键隔离与 31 窗合同 | 128 键零入池 + 31 窗截止时间与成熟下限一致 | 128 键零入池，31 窗完全对齐，非偷看选出 6 窗（每季 1 低 + 1 高密度，5 窗含 FIFA 活动） | PASS |

选出的 6 个 outcome-blind 验证窗（共 `37,540` 行 / `1,049` 场，其中 `330` 场 / `10,826` 行含 FIFA 活跃）：`2023-24_2023-11`（144 场 / 50 FIFA）、`2023-24_2024-04`（196 场 / 53 FIFA）、`2024-25_2025-02`（195 场 / 0 FIFA）、`2024-25_2025-03`（163 场 / 38 FIFA）、`2025-26_2025-10`（163 场 / 95 FIFA）、`2025-26_2025-11`（188 场 / 94 FIFA）。

## 3. E1 24-fit 科学评估结果（6 窗 × 43F/37F × LGBM/XGB × seed42）

运行脚本：`research/experiments/EXP-V4-PRED-ARCH/e1_early_v2_24fit_runner.py`
机器回执：`research/experiments/EXP-V4-PRED-ARCH/receipts/e1_early_v2_eval_summary.json`、`research/experiments/EXP-V4-PRED-ARCH/receipts/e1_24fit_ledger.json`
执行校验：24/24 单元 `VERIFIED`，`actual_executed_fits=24`、`failed_fits=0`、`unknown_interrupted_starts=0`、`successful_model_assets_saved=24`；所有单元 `max_warm_cold=0.0`、`max_cold_oof=0.0`、`max_illegal_mass=0.0`。

### 3.1 六臂全池与 FIFA 活跃子集表现

| 臂名 | 全池 LL | 全池 RPS | 全池 ECE | 全池 IC (all / card / corner / goal) | FIFA 子集 LL / RPS / all_IC | 批选诊断 EV>0 Cap8（533 单，非因果 q25） |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `new43F_B04_B` | 0.91766 | 0.23571 | 0.01211 | 0.05714 / 0.09689 / 0.06332 / 0.02966 | 0.92002 / 0.23583 / 0.04815 | +69.0u / +7.78w |
| `new37F_B04_B` | 0.91732 | 0.23551 | 0.01394 | 0.06166 / 0.09664 / 0.06831 / 0.03683 | 0.91778 / 0.23494 / 0.06756 | +63.0u / +3.95w |
| `new43F_B04_C_xgb` | 0.91990 | 0.23547 | 0.00708 | 0.05463 / 0.10319 / 0.07537 / 0.01504 | 0.92149 / 0.23563 / 0.04083 | +60.0u / -0.90w |
| `new37F_B04_C_xgb` | 0.92000 | 0.23549 | 0.00787 | 0.05407 / 0.10525 / 0.07616 / 0.01191 | 0.92075 / 0.23533 / 0.04953 | +66.5u / +4.11w |
| `new43F_DUAL`（0 fit） | 0.91758 | 0.23538 | 0.00733 | 0.05779 / 0.10262 / 0.07118 / 0.02342 | 0.91945 / 0.23550 / 0.04627 | +62.0u / +0.82w |
| **`new37F_DUAL`（0 fit）** | **0.91747** | **0.23529** | **0.00763** | **0.05989 / 0.10329 / 0.07413 / 0.02606** | **0.91811 / 0.23493 / 0.06069** | **+72.5u / +9.56w** |

### 3.2 预注册配对推断（`new43F − new37F`，窗内独立 7 日循环块 Bootstrap `B=2000`，Holm 校正）

注：LL 与 RPS 越小越好，因此 `delta > 0` 表示 `new43F` 劣于 `new37F`。

| 配方 | 指标 | `Δ (43F − 37F)` | 95% CI | 双侧 `p` | Holm 校正 `p` | 结论 |
| --- | --- | ---: | --- | ---: | ---: | --- |
| `B04_B` | `five_state_ll` | +0.000342 | [-0.000466, +0.001095] | 0.381 | 1.000 | 无显著差异（点估计 37F 略优） |
| `B04_B` | `five_state_rps` | +0.000196 | [-0.000110, +0.000520] | 0.217 | 1.000 | 无显著差异（点估计 37F 略优） |
| `B04_C_xgb` | `five_state_ll` | -0.000094 | [-0.000535, +0.000334] | 0.682 | 1.000 | 无显著差异 |
| `B04_C_xgb` | `five_state_rps` | -0.000022 | [-0.000163, +0.000124] | 0.773 | 1.000 | 无显著差异 |
| `DUAL` | `five_state_ll` | +0.000109 | [-0.000435, +0.000619] | 0.684 | 1.000 | 无显著差异（点估计 37F 略优） |
| `DUAL` | `five_state_rps` | +0.000087 | [-0.000124, +0.000301] | 0.421 | 1.000 | 无显著差异（点估计 37F 略优） |

### 3.3 关键科学洞察

- **严格无泄露 6 列未证明增量价值**：加入严格护栏 FIFA 4 列与教练 2 列后，全池 6 项配对检验全部不显著（`p_holm = 1.0`）；在最应受益的 **FIFA 活跃子集（330 场）** 上，`new43F` 反而劣于 `new37F`（`DUAL` LL `0.91945` vs `0.91811`、all_IC `0.04627` vs `0.06069`），说明稀疏 FIFA 与教练特征在严格无泄露口径下引入的是拟合噪声而非稳定信号。
- **异构 `DUAL` 优势在 Early V2 再次复现**：零新增拟合的等权合法五态 `DUAL` 在 `new37F` 与 `new43F` 上均取得最佳全池 RPS（`0.23529` / `0.23538`）与低 ECE（`0.00763` / `0.00733`），且 `new37F_DUAL` 在 Early 批选诊断中达 `+72.5u / +9.56w`（高于单模与 `new43F_DUAL`）。
- **跨季牌域切换与 `new37F` 稳定性**：2023-24 与 2024-25 牌域排序强劲（`card_IC 0.12–0.17`），2025-26 牌域排序同样走弱（`0.002–0.016`），但 `new37F_DUAL` 在 2025-26 的全池 LL（`0.92394` vs `0.92466`）与全池 IC（`0.03557` vs `0.02446`）均明显稳于 `new43F_DUAL`。

## 4. 预算总账、资产清单与后续建议

- **拟合预算总账**：总上限 `116 fits`；Stage-2 保守占用 `75 fits` + Stage-3 Live `0 fits` + Early E0 `0 fits` + Early E1 `24 fits` = **累计 `99 / 116 fits`**，**剩余 `17 fits`**（E2 `12 fits` 未动用）。
- **本地模型与图表资产（位于科研工作树 `.gitignore` 目录，不入库）**：
  - 24 份模型权重、OOF 与 6 态日志：`D:\euro_football_pipeline_v34_h2h\artifacts\m4_pred_arch\e1_early_v2_runs\`
  - 3 张 300 DPI 中文图：`D:\euro_football_pipeline_v34_h2h\artifacts\m4_pred_arch\charts_early_v2\`（`E1_01_43f_vs_37f_prob_and_ic.png`、`E1_02_fifa_active_window_and_seasons.png`、`E1_03_paired_delta_forest_and_budget.png`）
- **后续最小行动建议（严格边界）**：
  1. **E2 维持 `HOLD`**：暂不消耗 12 fits 在稀疏 6 窗上继续扩训，保留剩余 `17 fits` 预算。
  2. **双轨研究基座定位**：将 **`new37F + DUAL`** 列为 Early V2 优先研究候选，**`new43F` 保留为有效对照、不永久淘汰**；**六列特征计算能力继续保留，Early 生产合同不变**（六窗、单种子、整体六列消融及非因果批选诊断不足以证明六列永久无效或支持修改生产数据依赖）。
  3. **若需进入 Early 完整 31 窗因果验收**：后续单独审批专项 31 窗预算时，再评估完整因果 `select_v4_online`（含真实历史 `q25` 与跨季回撤）及是否需要保留 43F 同步对照。
