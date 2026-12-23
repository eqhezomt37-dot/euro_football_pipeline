# M3.05 锁定复核、M3.06 真 T-20 及 4 项冻结前轻量受控对照实证（2026-12-20）

本报告记录用户拍板锁定 M3.05 历史周期后，在进入 M3.07–M3.11 冻结阶段前完成的底座防御修补、连续 41 窗重训周期快检、`cal_tail` 零重训底座落盘，以及 4 项轻量前置受控对照（TGT 目标函数、老特征回检、M3.06 真 T-20 vs J0/J1/J2/J3、扩池三强缺失掩码与轻量联赛编码）。所有实验均在 `D:\euro_football_pipeline`（`refactor/v4-clean-architecture`）下以 10 进程并发、无缓存方式（`python -B -u`）、严格隔离 `2026-27` 只读压测完成。

## 1. 底座防御修补与 M3.05 连续月重训快检 + `cal_tail` 落盘

- **防御与记账修补**：
  - [v4/m3_b1_pipeline.py](https://github.com/eqhezomt37-dot/euro_football_pipeline/blob/777ef214bbcd7a859477fb877d5ace3630c78a54/v4/m3_b1_pipeline.py) 准入黑名单补入 `"model_derived"`；
  - [v4/unified_feature_builder.py](https://github.com/eqhezomt37-dot/euro_football_pipeline/blob/777ef214bbcd7a859477fb877d5ace3630c78a54/v4/unified_feature_builder.py) 修复 `_labels()` 中 1X2 平局/主客走盘记账缺陷并支持优先读取 `fixture_events`；
  - 对应不变量单测全部通过（`23 passed`）。
- **连续 41 窗 Dev + 5 窗压测 `1M / 2M / 3M` 重训快检（固定 `36M` 无衰减，seed `37`）**：

| 轨道 | 臂 | Dev Top-25% | LogLoss | IC | 纯单位 | 回撤 | 26/27 压测 | Fits | 对比 1M 门禁 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Early | `H_36M_NONE_1M` | **60.99%** | **0.68893** | 0.06059 | **+171.0u** | 15.5u | **+5.5u** | 46 | 基准（锁定） |
| Early | `H_36M_NONE_2M` | 60.87% | 0.68894 | 0.06049 | +164.0u | 13.5u | -9.5u | 24 | FAIL (`-0.12pp`) |
| Early | `H_36M_NONE_3M` | 60.28% | 0.68893 | 0.06063 | +142.0u | 14.0u | -4.0u | 17 | FAIL (`-0.71pp`) |
| Live | `H_36M_NONE_1M` | 61.13% | 0.68857 | 0.06701 | +185.0u | 16.5u | -3.5u | 46 | 基准（保留） |
| Live | `H_36M_NONE_2M` | 61.13% | 0.68860 | 0.06662 | +187.0u | 15.0u | -2.0u | 24 | FAIL（持平） |
| Live | `H_36M_NONE_3M` | **61.83%** | **0.68854** | **0.06755** | **+205.5u** | **15.0u** | **+0.0u** | **17** | **PASS（`+0.70pp`, CI 低 `-0.40pp`）** |

- **`cal_tail` 零重训底座落盘**（双 seed `37 & 101`）：
  - `output/v4/m3_05_history/raw_oof/big5_early_locked_with_cal.parquet`（1,130,708 行，含 963,164 `cal_tail` + 167,544 eval，33.8 MB）
  - `output/v4/m3_05_history/raw_oof/big5_live_locked_with_cal.parquet`（1,984,358 行，含 1,645,310 `cal_tail` + 339,048 eval，59.7 MB）

## 2. Check 1：TGT 目标函数受控对照（17/30 维 + `36M`，双 seed 均值）

脚本：[v4/m3_pre_freeze_controls.py](https://github.com/eqhezomt37-dot/euro_football_pipeline/blob/777ef214bbcd7a859477fb877d5ace3630c78a54/v4/m3_pre_freeze_controls.py)（`--mode tgt`），输出 `output/v4/pre_freeze_controls/check1_tgt_summary.json`。

| 轨道 | 目标臂 | Top-25% | LogLoss | IC | 纯单位 | 回撤 | 26/27 (s37) | 双 seed 门禁 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Early | **`TGT_UNB`**（锁定） | **61.19%** | **0.68891** | **0.06081** | +178.0u | 14.0u | +5.5u | 基准 |
| Early | `TGT_WIN` | 60.31% | 0.69812 | 0.05141 | +183.0u | 16.0u | +18.0u | FAIL / FAIL |
| Early | `TGT_3CLS_UNB` | 60.90% | 0.68914 | 0.05884 | +161.0u | 13.8u | -3.0u | FAIL / FAIL |
| Early | `TGT_3CLS_EU` | 61.16% | 0.69207 | 0.05113 | +192.8u | 12.5u | +0.5u | FAIL / FAIL |
| Early | `TGT_5CLS_UNB` | 60.43% | 0.68914 | 0.05993 | +148.5u | 14.5u | +11.0u | FAIL / FAIL |
| Early | `TGT_5CLS_EU` | 59.96% | 0.69222 | 0.04810 | +188.0u | 17.0u | +9.0u | FAIL / FAIL |
| Live | **`TGT_UNB`**（主线） | 61.33% | 0.68858 | 0.06684 | +194.2u | 14.2u | -3.5u | 基准 |
| Live | `TGT_WIN` | 60.98% | 0.69770 | 0.05798 | +226.8u | 17.8u | +22.0u | FAIL / FAIL |
| Live | `TGT_3CLS_UNB`（备忘） | **62.18%** | **0.68854** | **0.06787** | **+207.0u** | **14.2u** | **+15.0u** | FAIL / FAIL（CI 低 `-0.97/-1.26pp`） |
| Live | `TGT_3CLS_EU` | 60.98% | 0.69144 | 0.06053 | +210.8u | 19.5u | +8.5u | FAIL / FAIL |
| Live | `TGT_5CLS_UNB` | 60.81% | **0.68823** | **0.07219** | +188.0u | 14.0u | +0.0u | FAIL / FAIL |
| Live | `TGT_5CLS_EU` | 60.17% | 0.69141 | 0.06022 | +208.0u | 19.2u | -17.5u | FAIL / FAIL |

- **结论**：双轨主线维持简洁的二分类不败率 **`TGT_UNB`**；Live `TGT_3CLS_UNB` 点估计全优但选场漂移导致配对 CI 下界未过硬门禁，记入备忘不替换主线。

## 3. Check 2：老特征小回检（`F_HIST_LINE` / `F_REF_CARD`，`36M` 底座，冻结表 41 窗）

输出 `output/v4/pre_freeze_controls/check2_old_feat_summary.json`。

| 轨道 | 臂 | Top-25% | LogLoss | IC | 纯单位 | 回撤 | 牌盘 Top-25% / 单位 | 对比 SLIM 门禁 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Early | `SLIM_LOCKED` (17f) | 69.74% | 0.68543 | 0.08710 | +172.0u | 11.0u | 62.37% / +221.0u | 基准 |
| Early | `SLIM_PLUS_HIST_LINE` | **70.62%** | 0.68548 | 0.08655 | +185.5u | 11.0u | 63.27% / +238.0u | **PASS**（CI 低 `-0.38pp`） |
| Early | `SLIM_PLUS_REF_CARD` | 69.68% | 0.68537 | 0.08776 | +181.5u | 12.5u | 62.31% / +215.0u | FAIL |
| Early | `SLIM_PLUS_BOTH` | 69.62% | 0.68545 | 0.08690 | +183.5u | 18.5u | 62.11% / +195.0u | FAIL |
| Live | **`SLIM_LOCKED` (30f)** | **68.59%** | **0.68592** | **0.08948** | **+345.0u** | 10.5u | 63.28% / +236.0u | 基准 |
| Live | `SLIM_PLUS_HIST_LINE` | 67.89% | 0.68597 | 0.08892 | +320.0u | 9.5u | 62.84% / +234.0u | FAIL (`-0.70pp`) |
| Live | `SLIM_PLUS_REF_CARD` | 68.07% | 0.68594 | 0.08929 | +331.5u | 12.5u | 63.91% / +270.0u | FAIL (`-0.52pp`) |
| Live | `SLIM_PLUS_BOTH` | 67.54% | 0.68598 | 0.08885 | +319.5u | 11.5u | 62.59% / +234.0u | FAIL (`-1.05pp`) |

- **结论**：Live 删老特征彻底无遗憾；Early 删 `F_REF_CARD` 无遗憾，`SLIM_PLUS_HIST_LINE` 在 `36M` 底座小幅回暖（`+0.88pp`，但 LL/IC 微降），建议主线维持极简 17 维并保留记录供用户决策。

## 4. Check 3：M3.06 真 `T-20` vs 终盘代理 `J0/J1/J2/J3`

脚本：[v4/m3_06_t20_runner.py](https://github.com/eqhezomt37-dot/euro_football_pipeline/blob/777ef214bbcd7a859477fb877d5ace3630c78a54/v4/m3_06_t20_runner.py)（复用 [v4/m3_06_t20_compare.py](https://github.com/eqhezomt37-dot/euro_football_pipeline/blob/777ef214bbcd7a859477fb877d5ace3630c78a54/v4/m3_06_t20_compare.py) 合同），输出 `output/v4/m3_06_t20/m3_06_t20_compare_summary.json`。

- **主库逐刻真 T-20 提取与严格配对**：Big5 共提取 `13,769` 条真 T-20 双边报价、`13,769` 条终盘报价，同庄家/玩法/盘口线/赛程严配 **`13,237`** 对（单侧未配各 `532`）。
- **分市场报价年龄（`age_seconds`）与 Dev `skew` 残差**：
  - `goals`：P50 **`511s`（8.5 分钟）**、P75 `23 分钟`，`mean_abs_delta = 0.004801`，`sigma = 0.007871`（与旧版 `J1_SIGMA = 0.008` 高度一致）；
  - `corners`：P50 **`273,398s`（76 小时）**，`mean_abs_delta = 0.000554`，`sigma = 0.004786`；
  - `cards`：P50 **`201,615s`（56 小时）**，`mean_abs_delta = 0.000768`，`sigma = 0.005171`。
  - 实证证实角/牌盘临场极少变动，不设角牌硬年龄门禁完全正确。
- **共同真 T-20 评估分母（Dev `1,471` 场，验证集统一使用真 T-20 `mkt_water_skew`）**：

| 训练臂 | Top-25% | LogLoss | IC | 纯单位 | 回撤 | 球/角/牌 Top-25% | 26/27 压测 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `real_t20` | 62.50% | **0.68900** | **0.05956** | +54.5u | 7.0u | 60.3% / 56.2% / 61.2% | +7.5u |
| `j0`（终盘无抖动） | 62.77% | 0.68905 | 0.05876 | +56.5u | **6.0u** | 59.8% / 56.8% / 61.2% | **+9.5u** |
| `j1`（全市场 `0.008`） | 61.41% | 0.68906 | 0.05862 | +50.0u | 11.0u | 58.4% / 55.7% / 61.8% | +3.5u |
| `j2`（分市场高斯 sigma） | 61.41% | 0.68913 | 0.05763 | +55.5u | 8.0u | 57.3% / 54.3% / 59.8% | +7.5u |
| `j3`（分市场经验残差） | **63.04%** | 0.68906 | 0.05877 | **+65.0u** | **6.0u** | 58.7% / 56.5% / 61.0% | +3.0u |

- **结论**：`real_t20` 概率校准（LL/IC）最优；对无真 T-20 的历史窗口，`j0` 与分市场经验残差 `j3` 全面优于全市场一刀切加噪的 `j1`（`j1` 对几乎不动盘的角/牌盘强加 `0.008` 噪声导致回撤升至 `11.0u`）。

## 5. Check 4：扩池三强 `ADD_MISSING_MASK` + 轻量 `league_id` 对照（`36M` 底座）

输出 `output/v4/pre_freeze_controls/check4_expanded_ctrl_summary.json`。

| 域/轨 | 场次 | `BASE` | `ADD_MISSING_MASK` | `ADD_MASK_PLUS_LEAGUE_OH` | 结论 |
| --- | --- | --- | --- | --- | --- |
| `early/non_big5_secondary` | 7,908 | **61.20% / +151.5u / DD 12.5u** | 61.05% / +138.0u / DD 14.0u | 61.00% / +137.5u / DD 11.0u | 维持 `BASE` |
| `live/non_big5_secondary` | 7,919 | 60.96% / +163.5u / DD 16.5u | 61.16% / +174.5u / DD 14.0u | **62.12% / +204.0u / DD 15.0u (PASS)** | **升级 `MASK+LEAGUE_OH`** |
| `early/cup` | 2,184 | **57.69% / +44.5u / DD 12.0u** | 55.86% / +25.5u / DD 20.0u | 57.69% / +37.5u / DD 14.5u | 维持 `BASE` |
| `live/cup` | 2,238 | 61.79% / +88.5u / DD 9.5u | 60.89% / +77.5u / DD 9.5u | 61.96% / +87.0u / **DD 7.5u** | 维持 `BASE`（牌盘 68.6%） |
| `early/uefa` | 1,858 | 58.19% / +37.5u / DD 10.0u | 58.19% / +45.0u / DD 10.5u | 58.62% / +45.5u / **DD 8.5u** | 备选 `MASK+LEAGUE_OH` |
| `live/uefa` | 1,858 | 56.68% / +27.0u / DD 15.0u | **58.19% / +39.0u / DD 10.5u** | 57.54% / +36.0u / **DD 7.5u** | 备选 `MASK`（压回撤） |
