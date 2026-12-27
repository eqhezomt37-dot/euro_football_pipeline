# V4 Early 数据合同终局（43F 恢复 / `P1-Early-01` 收口）与发布工程 W1–W2 收口报告

> **范围与边界**：本轮仅在 `refactor/v4-clean-architecture` 分支推进工程、数据合同与发布就绪准备；**`0` 次新增预测模型训练**，`main`（`6f711fa`）、V3.4 现役生产、Champion Base、ECS 与生产 ModelScope 均保持完全冻结零改动；`2026-27` 严格 `0` 行进入 Dev 研究表。
> **远端轻量审查回执**：`research/experiments/EXP-V4-EARLY-CONTRACT-V2/receipts/`（`early_contract_v2_manifest.json`、`early_43f_v2_summary.md`、`fifa_shadow_freshness.json`）；本机独立版本化新资产位于 `artifacts/v4_early_contract_v2/`（旧冻结资产逐字节未变）。

## 一、Early 数据合同终局裁决（`P1-Early-01` + 六列全部恢复）

### 1.1 `P1-Early-01`（`tgt_*` 四列分母分支差异）最终裁决与修复

- **唯一权威业务公式**：`build_big5_v2.py` 与 `v2_prematch.py` 共享的合法可结算市场历史桶语义（仅合法可结算的历史市场线 + 实绩入桶；`total` 先入桶再去重按历史 `kickoff/id` 取 `tail(15)`；`tgt_margin_mean = mean(t)`、`tgt_margin_sharpe = mean(t)/(std_pop(t)+0.5)`、`tgt_unit_mean = sum(unit)/(n+4)`、`tgt_vs_hist_gap = mean(t) - mean(m)`）。
- **根因闭环**：原 `early1900_builder.py:1093–1095` 仅在未来终盘变线时调用 `_target_history`，且旧 `_target_history` 以 `fixture` 任意实绩存在作为入口（混入无历史可结算盘口场次、且 `total` 先 `tail(15)` 再取市场实绩）。
- **最小修复落地（W1 `8690e01`）**：
  - 在 `model/features/v2_loaders.py` 收敛唯一共享纯函数 `target_market_stats` 与 `recent_total_history`，`build_big5_v2.py` / `v2_prematch.py` / `early1900_builder.py` 共用同一公式，现役默认路径零数值漂移。
  - `early1900_builder.py:_target_history` 改用未裁剪原始底表合法市场桶 + `HistoryEventBuffer`（`ready_at <= cutoff_1900_utc`），对**全部 `opening_covered` 合法行**走统一 19:00 路径，彻底删除依赖未来本场终盘是否变线的分支。
  - 新增反事实不变量测试（固定 19:00 输入仅改未来终盘线/水位，四列 `tgt_*` 严格 `0.0` 差）。

### 1.2 Early 六列恢复护栏（按 Owner 决议恢复完整 43F）

- **FIFA 4 列（`fifa_callups_dir` / `fifa_starters_dir` / `fifa_longhaul_dir` / `fifa_mins_dir`）**：
  - 在 `model/features/v2_loaders.py` 集中实现 `fifa_window_row` 与 `fifa_window_features`，保持 `kickoff - window_end ∈ [0.5, 14.0]` 天业务窗口，并强制校验 `最晚国脚出场UTC + 150m <= decision_cutoff_utc`（仅实际出场类负荷要求出场 UTC，纯征召 0 出场允许空戳；实测全表 4,998 行中 164 行纯征召 0 出场全部合理豁免，真实出场记录缺戳为 `0/4,998`）。
  - 在 `model/features/build_big5_v2.py` 补齐 `strict_early_1900` 模式下的拉丁队名 `loose_key` 兜底索引，修复历史 `AC Ajaccio` / `Salernitana` 失配（全量 4 季找回 `414` 行真实 FIFA 损耗）。
  - 在 `code/app/check_freshness.py` 新增 `--fifa-shadow` 国际比赛日历新鲜度门禁（区分 `OK / STALE / UNKNOWN`，本机实测 `OK`，不阻断现役五线热路径）；在 `code/app/cloud_scheduler.py` 新增默认关闭的低峰原子换代钩子 `_refresh_fifa`（失败保留 last-good）。
- **教练与连续性 2 列（`new_coach_w5_dir` / `continuity_w_dir`）**：
  - 在 `model/features/v2_loaders.py` 新增共享纯函数 `select_active_coach_asof`、`coach_cutoff_day` 与 `coach_projection`，强制联赛当地日历 `start_date < cutoff_date`、去重后按最近合法起点确定，同日多教练冲突返回 `None`（`UNKNOWN / NaN`），彻底覆盖本机实证的 4 场同日上任（`961813975`、`1074415068`、`1926486067`、`163284204`）与 `tm_club_id=1038` 5 例任期重叠。

### 1.3 43F 恢复与 37F 对照全量实证资产签名（0 fits，总耗时 385.3s）

| 资产角色 | 路径 | 行 × 列 | 字节数 | SHA-256 | 状态与复用边界 |
| --- | --- | ---: | ---: | --- | --- |
| **新 43F Dev 研究基座（同表有序 37F 投影即公平对照）** | `artifacts/v4_early_contract_v2/big5_early_dev_43f_v2.parquet` | `250,024 × 144` | 37,879,718 | `4c13f4ca6871c604a354c113778c3aaaea5e716fb592bd7cf7971af297e663de` | **新权威 Early 43F/37F 基座**（`2026-27 == 0`；覆盖键与旧 Dev `250,024/250,024` 100% 对齐） |
| **新 Early v2 全量底表** | `artifacts/v4_early_contract_v2/big5_early1900_v2_full.parquet` | `312,772 × 144` | 45,130,000 | `4518ed210f0b892628877e39850a9059c66437095bc40b500579c735d660a85d` | 新全量 Early 19:00 表（含 27,452 行只读 `2026-27` 压测行） |
| **严格 19:00 六列补丁源** | `artifacts/v4_early_contract_v2/big5_v32_strict_six_1900.parquet` | `482,614 × 11` | 1,055,434 | `9d1e40101276dfc4e05f63bdf2e77e07cf43139b1a9b1016fd74e7c37cc213b8` | 独立 `--strict-early-1900` 产出 |
| **旧冻结 Early 全量表（保留原字节）** | `model/artifacts/datasets/big5_v32_early1900_dataset.parquet` | `312,772 × 143` | 45,378,063 | `1c7a4d2e68be943c74ee920cf367545917e4cdc38bdf233249e6f61cc0a744af` | **冻结未动（历史诊断对照）** |
| **旧冻结 Early 37F 表（保留原字节）** | `artifacts/m3_d0_clean/rb_v1_clean/big5_early_dev_clean.parquet` | `276,188 × 143` | 30,879,940 | `7dc2587f42ca08226d264321f484219a75b6d7815de35ebf4b5174fedb2a2f58` | **冻结未动（历史 37F 追溯对照）** |

- **共同 250,024 覆盖键 43 列差异归因（零隐蔽 Bug）**：
  - `tgt_*` 4 列：`tgt_margin_mean / tgt_vs_hist_gap` 变化 `10,462` 行（`4.18%`）、`tgt_unit_mean` 变化 `10,291` 行（`4.12%`）、`tgt_margin_sharpe` 变化 `40,657` 行（`16.26%`，P95 为 `1.11e-16` 浮点舍入），全部来自 `P1-Early-01` 统一权威母集修复。
  - 已修复 5 列（`ev11_rate_edge` / `ev11_r5_edge` / `rest_days_dir` / `games_7d_dir` / `games_14d_dir`）：**`0` 漂移（100.00% 精确一致）**。
  - FIFA 4 列：`414` 行（`0.1656%`）找回 `AC Ajaccio / Salernitana` 真实负荷，`0` 违规。
  - 教练/连续性 2 列：`new_coach_w5_dir` 变 `7,656` 行（含 `164` 行合法 `NaN`）、`continuity_w_dir` 变 `75,934` 行（`2022-23` 季占 `63,828` 行，源于主库已补齐 `2021-22` 暖机季核心阵容；Dev 3 季 `11,550` 行含 `556` 行合法 `NaN` 与最新教练同步）。
  - 裁判 6 列与 xG 2 列：继承自最新终盘底表 `big5_v32_dataset.parquet`（`c38af59a...`，12 月补库数据，`old_vs_base = 86,188`）。
  - 128 新增机会键：继续沿用 `research/experiments/EXP-V4-PROD-EVIDENCE-AUDIT/receipts/e3_128_keys_full_audit.csv` 三层隔离账本（124 缺标不填零、不复制 FT 模板）。
- **资产复用与重训边界（交 Agent B 独立验收）**：
  - **直接复用**：旧冻结 37F/全量表原字节、128 键隔离账本、31 窗切分日历、唯一键、候选池、结算标签 `unit/y_unb`。
  - **需独立验收后重定训练预算**：因 `tgt_*` 4 列、6 列恢复（含 `2021-22` 暖机与严格 as-of）及最新裁判底座均已更新，旧 Early OOF/权重不可冒充新 43F 重训结果（仅作敏感性诊断）；Live / WW / JC / ZC / Champion **无需连带重训**。

## 二、发布工程 W1–W2 收口进展

- **F14 冻结参数在线消费 + 3 列 S-tier 无损 `float64` 齐平（`66c76c1` / `76c1c02`）**：
  - 本机全量实证确认 `big5_v32_s_tier_live_cols.parquet`（310,744 行）与 `big5_live_dev_clean.parquet`（276,152 行）三列底层 **100% 为 `Float32` 精度（与 `float32 → float64` 差严格 `0.0`）**。
  - `model/features/v32_new_features.py` 与 `model/features/v2_prematch.py` 已落地 `frozen_f14_bytes`（直接消费 Stage-1 验签原字节，禁止重拟合、禁止写旧缓存、未知新队零偏置冷启、缺失 fail-closed 拒收）与 `s_tier_dtype="float64"` 无损升型；现役无参 V3.4 零漂移；已通过本机真实 `f14_dev_frozen_20260701.json` 实测验签。
- **两阶段冻包验签 + 决策合同 P1 + 不可变 Release 升版（`ac6b724` / `1583234` / `4385c1e`）**：
  - `verification/v4_inference_bundle.py` 拆分 `verify_bundle_assets_stage1` 与 `verify_feature_frame_stage2`，落地 6 项独立 `history_binding` 与 `tie_break` 校验。
  - `products/policy.py` 闭环 `P1-Policy-01`（Early 单日计划批禁混多截点拆波）与 `P1-Policy-02`（非空外部 `history` 强制模型身份列绑定）。
  - `run_a4_three_layer_aa.py` 闭环 `P1-Release-01`（原子占位 + 同字节幂等、异字节 `FileExistsError`、禁覆写旧 `v3_contract`、`tie_break` 精确对齐）并补齐 `tests/test_v4_release_immutable_versioning.py`。
- **M0.06 证据边界核验**：本机 `output/v4/m0-06-ecs-return/`（53 文件 / 2 子目录）覆盖 12-05..12-13，WW 2 单 / JC 1 双腿票 / ZC 26183 14 场零差复放；Big5 历史缺全候选与完整资格上下文（新热路径已接线、默认 OFF）。

## 三、诚实状态分层与真实阻断清单

| 类别 | 项目 | 状态 |
| --- | --- | --- |
| **已完成（已验证）** | `P1-Early-01` 权威公式收口、Early 六列护栏、FIFA 新鲜度门禁、新 43F/37F 全量资产与合同签发、F14 在线消费 + S-tier `float64` 齐平、`P1-Policy-01/02`、`P1-Release-01`、本机真实 `f14_dev_frozen_20260701.json` 验签 | **DONE / VERIFIED** |
| **待 Agent B 独立验收** | 在 `research/v34-h2h-advantage-decomposition` 独立验收 `big5_early_dev_43f_v2.parquet`（`4c13f4ca...`）与同表 37F 对照，重新核定 Early 训练计划与实际预算（不机械沿用旧 42 fits） | **PENDING_AGENT_B** |
| **真实环境阻断** | 隔离非生产私有 ModelScope 仓库与独立密钥（`.env` 与当前环境均未配置）；非生产 2C2G 跨波高低密度压测与真实 M0.06 开启归档 | **BLOCKED** |
| **待 Owner 授权** | 正式启动 Shadow、开启生产 M0.06 旁路归档、任何生产切流或 Champion 晋级 | **HOLD（待授权）** |
