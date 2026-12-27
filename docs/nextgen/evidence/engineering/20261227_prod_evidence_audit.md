# V4 生产实证审计与 Early As-Of 对账闭环报告（PROD-EVIDENCE-AUDIT & EARLY-ASOF-RECONCILIATION）

> **审计性质与安全边界**：只读访问深圳 ECS（`39.108.73.127`）与 ModelScope 实时 feed，隔离本地只读复核主库 SQLite（`mode=ro`）与冻结 Parquet，**`0` 次新增预测模型训练**，未触碰 `main`、`active.json`、Champion Base、ECS 现役服务或生产 ModelScope；`2026-27` 仅用于工程可靠性、时钟与特征可得性核验，零参与任何训练、校准、选参或晋级。
> **轻量化远端回执**：`research/experiments/EXP-V4-PROD-EVIDENCE-AUDIT/receipts/`（6 份轻量 CSV/JSON，共约 75 KB）；本机完整 12 张 300 DPI 实证图表位于 `artifacts/v4_prod_evidence_audit/charts/01..12.png`，复现脚本位于 `artifacts/v4_prod_evidence_audit/`。

## 一、交接总览与生产资产可用性矩阵

### 1.1 真实仓库交接核验

- **V4 工程分支**：`refactor/v4-clean-architecture`，交接基线 HEAD `a29be806f838d749b28095f1b5a268ea0b2f3c2f`（含 `811c0cb` 唯一决策合同与 v2 Release Schema、`84b817f` Early 5 列与 128 键修改、`a29be80` 文档与回执）。
- **现役生产基线**：`main` 本地与 `origin` 均为 `6f711fa814115bd7f16d881609ac20e26499c61e`（完全冻结，零改动）。
- **Agent B 科研工作树**：`D:\euro_football_pipeline_v34_h2h`（分支 `research/v34-h2h-advantage-decomposition`），核验最新提交 `679911d6cade0df1c414d5da66e4ea127c99e27b`（`fd00f9f` 完成 Live 36 fits P3–P6 筛选、`679911d` 交付 Early `84b817f` 独立对账报告；Early 42 fits 维持 `HOLD` 等待本次闭环验收）。
- **已确认的前任完成项**：`811c0cb` 的唯一决策算子 `products/policy.py:select_v4_online` 与 `v2_decision_contract` 22 字段 Release Schema 主体正确且通过 31 窗 Layer A / 10-model Layer B 零漂移 A/A；`test_architecture_fitness.py` 当前已全绿（`20261227_early_asof_contract_closure.md` 所记失败已过期）。
- **已确认并完成最小修复的阻断**：① `84b817f` 在 `early1900_builder.py` 中因全局任意联赛触发器 + 4 处公式/符号 Bug 制造了 27%–59% 语义污染并破坏性复制 128 键模板（已最小修复并回归权威公式）；② `build_big5_v2.py` 赛程 SQL 未排除 `canceled/postponed` 非完赛场次（已修复）；③ `811c0cb` 存在 3 处生产边缘崩溃/拒单 Bug（空历史或取消盘触发水门崩溃、`strategy_recipe_to_online_kwargs` 自比较 `history_model_id`、`early_batch` 严判 `==19:00:00` 拒绝 18:55 生产触发，均已最小修复）。
- **剩余真实阻断（不扩大工程范围）**：① Shadow 接线前需补 `v32_new_features.py` 对冻结 F14 参数的在线消费与 3 列 S-tier `float32 -> float64` 齐平；② 隔离私有验证库仍 `BLOCKED`；③ 首批 6 列（FIFA 4 列自动运维 vs 弃用、教练 2 列恢复与否）与 Early 矩阵变更待 Owner 拍板。

### 1.2 真实生产资产可用性矩阵（深圳 ECS 只读实盘盘点）

| 资产类别 | 实盘路径 / 来源 | 覆盖周期与规模 | 证据等级 | 核心核验发现 |
| --- | --- | --- | --- | --- |
| ECS 主机资源 | `39.108.73.127` | 运行 21d 17h；内存 209/1,736 MiB；磁盘 15G/40G（38%） | 真实归档证据 | 资源裕度充足，无 OOM/磁盘告警 |
| `systemd` 全量日志 | `journalctl`（只读拉取 `28,977` 行） | `2026-12-05T20:29` 至 `2026-12-27T14:06`（21.7 天） | 真实归档证据 | 137 条 `wave_stage`（去重 **45 波次**）、**28,545** 条 CPU 消耗、**295** 次 ModelScope `Commit succeeded` |
| 调度状态账本 | `/var/lib/euro-football/data/runtime/cloud_scheduler_state.json` | `2026-12-05` 至 `2026-12-27` | 真实归档证据 | Big5 Early `22/22`、Big5 Live `77/79`、Backup `22/22`、Settle `12/12 + 33/33`、ZC `132/132` |
| 生产主库 SQLite | `europe_football.sqlite3`（只读） | `fixtures` 25,961、`odds_snapshots` 3,456、`lineup_snapshots` 5,499、`tm_coach_tenures` 3,152、`v2_forecasts` 6,880、`v2_decisions` 525、`v2_settlements` 525 | 真实归档证据 | 覆盖全量实时快照与 12 月结算闭环 |
| Early/副线审计快照 | `output/studio_feed/snapshots/audit/`（62 份） | `2026-12-12` 至 `2026-12-26` | 真实归档证据 | 提取 **90 场**真实生产 Early `asian_handicap/home` 特征快照，可直接校验覆盖率、非零率与 19:00 截点 |
| FIFA 国脚损耗表 | ECS `output/分析基础/球队FIFA国脚损耗.csv` | 4,998 行（含 `最晚国脚出场UTC`，窗口至 `2026-11-17`） | 真实归档证据 | 文件修改时间 `2026-11-30 18:57`；**`cloud_scheduler.py` 无自动更新任务**（手动滞后） |
| 教练同步日志 | `tm_coach_sync_log`（15 条） | `2026-11-24` 至 `2026-12-04` | 真实归档证据 | 本地 Windows 计划任务（周二/周五 09:00）经 `sync_coaches_local_to_ecs.ps1` 推送，非 ECS 闭环 |
| 现役模型包 | `prod-v34-early-20261214` | 66/66 模型头（`train_max_kickoff_utc: 2026-12-03`） | 真实归档证据 | 首批 6 列均在 66/66 模型头输入特征中 |
| ModelScope 实时 feed | `api/feed?force=1`（HTTP 200） | `updated_at_bjt: 2026-12-27T14:05:32+08:00` | 真实归档证据 | 与末次 `Commit succeeded`（`14:05:39`）一致，完整保留合法空仓日状态 |
| 生产 vs V4 代码比对 | `main @ 6f711fa` vs V4 | `v2_prematch.py` / `build_big5_v2.py` / `settlement.py` / WW/JC/ZC | 源码逐行复核 | 核心特征、结算与副线选择器语义零漂移 |

---

## 二、Early 11 列逐列实证审计总表（E1 首批 6 列 + E2 第二批 5 列）

下表严格区分**当前线上可得性**、**历史训练因果性**与**线上线下一致性**，无法验证项标 `UNKNOWN`（绝不填 `0` 冒充已排除）：

| 列名 | 原始业务定义 | 生产计算与实盘可得（ECS 90 场 `12-12..26`） | 历史训练计算（7,009 场 / 250,032 共同键） | 已确认未来信息违规 | 84b817f 语义变化占比 | 线上线下一致性 | 最终裁决（历史 / 线上） | 证据入口 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fifa_callups_dir` | 已结束国家队比赛窗口的征召负荷（`0.5 <= kickoff - window_end <= 14.0d`） | 90/90 有限值、非零 `0.0%`（12 月无 FIFA 窗口）；但 CSV `11-30 18:57` 才手动更新（**晚于 11-17 窗口赛程**） | 1,362 场 / 2,724 队侧在窗口内；2,603 有分钟队侧 **100% 满足 `最晚国脚出场UTC + 150m <= cutoff_1900_utc`**（最小裕度 `+32.5h`，中位 `+224.0h`）；121 缺时间戳队侧全表 `mins == 0` | **0 / 2,603（0.00%）** | — | 公式一致；运维存在窗口滞后 | **历史 `KEEP`（加时间戳护栏） / 线上 `REBUILD-OPS`（补自动同步或按运维简化主动弃用）** | `e1_6cols_audit.csv` |
| `fifa_starters_dir` | 同上（已结束国家队窗口首发人数） | ECS 快照未单独落盘该列（`UNKNOWN`），模型头 66/66 消费，共用同一 FIFA CSV | 历史覆盖 100%，非零 `16.60%`（1,338 场），同上 `0` 违规 | **0 / 2,603（0.00%）** | — | 公式一致；受同一 CSV 运维滞后影响 | **历史 `KEEP` / 线上 `REBUILD-OPS`** | `e1_6cols_audit.csv` |
| `fifa_longhaul_dir` | 同上（已结束国家队窗口洲际长途负荷） | ECS 快照未单独落盘（`UNKNOWN`），模型头 66/66 消费，共用同一 FIFA CSV | 历史覆盖 100%，非零 `16.24%`（1,330 场），同上 `0` 违规 | **0 / 2,603（0.00%）** | — | 公式一致；受同一 CSV 运维滞后影响 | **历史 `KEEP` / 线上 `REBUILD-OPS`** | `e1_6cols_audit.csv` |
| `fifa_mins_dir` | 同上（已结束国家队窗口累计出场千分钟） | ECS 快照未单独落盘（`UNKNOWN`），模型头 66/66 消费，共用同一 FIFA CSV | 历史覆盖 100%，非零 `17.85%`（1,358 场），同上 `0` 违规 | **0 / 2,603（0.00%）** | — | 公式一致；受同一 CSV 运维滞后影响 | **历史 `KEEP` / 线上 `REBUILD-OPS`** | `e1_6cols_audit.csv` |
| `new_coach_w5_dir` | 新帅上任前 5 场窗口指示；历史场次由 `HistoryEventBuffer`（150m）推进，当场 `c_id` 查 `tm_coach_tenures` | 90/90 有限值、非零 **`4.44%`（4/90）**、NaN `0%`；本地周二/五 09:00 同步 | 14,018 队侧：`start_date > cutoff_day` **0 例**；仅 **4 场（`0.0285%`）同日上任**（`961813975` 水晶宫、`1926486067` 南安普顿、`163284204` 沃尔夫斯堡、`1074415068` 莱万特）；5 例任期重叠 | **0 跨日违规；4 场（0.0285%）同日待清边界** | — | 公式一致；需监控本地同步断链 | **历史与线上 `KEEP`（加 `start_date < k_date` 最小护栏消除 4 场同日歧义）** | `e1_6cols_audit.csv` |
| `continuity_w_dir` | 阵容连续性（核心 11 人重叠度与换帅连续度），历史状态严格由 `HistoryEventBuffer`（150m）推进 | 90/90 有限值、非零 **`97.78%`（88/90）**、范围 `[-0.65, +0.6842]`、NaN `0%` | 历史覆盖 100%、非零 `69.06%`（5,174 场）；与 `unit`/`y_unb` 单变量相关为 6 列最高（`-0.0182 / -0.0279`）；同上仅 4 场同日上任边界 | **0 跨日违规；4 场（0.0285%）同日边界** | — | 公式一致，线上实盘高度活跃 | **历史与线上 `KEEP`（加 `start_date < k_date` 护栏）** | `e1_6cols_audit.csv` |
| `ev11_rate_edge` | 11v11 历史 15 场速率差（按盘口投影、减去真实 `line`、半场乘队史 `h1_ratio`） | 90/90 有限值、非零 `98.89%`（均值 `-0.2845`）；`v2_prematch` 权威公式 | 修复后权威版 vs 旧 Early：**`r = 1.0000`、`MAE = 0.0`、100.00% 一致**；`19:00->kickoff` 本队完赛 **0 场** | **0 / 250,032（0.00%）** | **`146,528 / 146,528`（100.00% D 类 Bug）** | 生产与修复后 Early **100% 一致** | **`KEEP`（本次已撤销 84b817f 错误重算，回归权威公式）** | `e2_5cols_attribution.csv`、`e2_three_way_matrix.json` |
| `ev11_r5_edge` | 11v11 最近 5 场速率差（带跨季风格先验回退与真实 `line` / `h1_ratio`） | 90/90 有限值、非零 `98.89%`（均值 `-0.3410`）；`v2_prematch` 权威公式 | 修复后权威版 vs 旧 Early：**`r = 1.0000`、`MAE = 0.0`、100.00% 一致**；本队晚熟 **0 场** | **0 / 250,032（0.00%）** | **`147,740 / 147,740`（100.00% D 类 Bug）** | 生产与修复后 Early **100% 一致** | **`KEEP`（本次已撤销 84b817f 错误重算，回归权威公式）** | `e2_5cols_attribution.csv`、`e2_three_way_matrix.json` |
| `rest_days_dir` | 距目标赛开球的休息天数投影（业务参考点=`kickoff_utc`，信息截点=`cutoff - 150m`；`team_total` 仅投影目标队） | 90/90 有限值、非零 `88.89%`；`v3_common.compute_schedule_load` | 19:00 后己队晚熟 **0 场**；旧 `build_big5_v2` SQL 混入 2 场 `canceled` 赛程（60 行 `0.024%`，Dev 评估为 **0 行**）；修复后权威版 vs 旧 Early `r=1.0000` | **0 场 19:00 晚熟；60 行（0.024%）取消赛程脏数据** | **`94,190 / 94,592`（99.575% D 类 Bug）** | 生产与修复后 Early **100% 一致** | **`KEEP`（已修 `build_big5_v2` 取消过滤 + 复用 `v3_common` 与 `loose_key`）** | `e2_5cols_attribution.csv`、`e2_three_way_matrix.json` |
| `games_7d_dir` | 距目标赛开球 7.5 日内比赛负荷投影（同上参考点与 `v3_common` 符号） | 90/90 有限值、非零 `26.67%`；`v3_common.compute_schedule_load` | 19:00 后己队晚熟 **0 场**；取消赛程影响 30 行（`0.012%`，Dev 评估为 **0 行**）；修复后权威版 vs 旧 Early `r=1.0000` | **0 场 19:00 晚熟；30 行（0.012%）取消赛程脏数据** | **`68,026 / 68,062`（99.947% D 类 Bug）** | 生产与修复后 Early **100% 一致** | **`KEEP`（已修 `build_big5_v2` + `_repair_schedule_asof`）** | `e2_5cols_attribution.csv`、`e2_three_way_matrix.json` |
| `games_14d_dir` | 距目标赛开球 14.5 日内比赛负荷投影（同上参考点与 `v3_common` 符号） | 90/90 有限值、非零 `40.00%`；`v3_common.compute_schedule_load` | 19:00 后己队晚熟 **0 场**；取消赛程影响 134 行（`0.054%`，Dev 评估为 **0 行**）；修复后权威版 vs 旧 Early `r=1.0000` | **0 场 19:00 晚熟；134 行（0.054%）取消赛程脏数据** | **`87,662 / 87,808`（99.834% D 类 Bug）** | 生产与修复后 Early **100% 一致** | **`KEEP`（已修 `build_big5_v2` + `_repair_schedule_asof`）** | `e2_5cols_attribution.csv`、`e2_three_way_matrix.json` |

> **关键发现（推翻前任 `SUPERSEDED` 误判）**：
> 1. 同一球队单日最多踢 1 场比赛，且早盘 `kickoff - cutoff_1900 <= 17h`，因此全 4 季 7,009 场中**己队在 `(cutoff_1900_utc, kickoff_utc]` 之间成熟的新完赛场次严格为 `0`**。
> 2. `84b817f` 报出的 27%–59% 数值变化中，**99.58%–100.00% 系其自身 4 处公式/符号/触发器 Bug 所致**（与 Agent B `679911d` 独立对账完全一致）。
> 3. 三方实测对照证明：**修复后权威 Early builder 与修复前 `big5_v32_early1900_dataset.parquet` 在全部 `250,032` 共同键的 5 列上严格 `r = 1.0000`、`MAE = 0.0`、`exact_lt_1e-9 = 100.00%`**；而 `84b817f` 把 `ev11_rate_edge` 相关性打崩至 `0.5161`（最大差 `24.0`）。旧 Early 资产（含 `big5_early_dev_clean.parquet`）原本就未受 5 列未来信息污染，此前将其标记 `SUPERSEDED` 系假阳性，本次正式撤销该误判。

---

## 三、专项 E2：5 列变化 A–F 互斥归因、真实案例与三方对照

### 3.1 A–F 互斥归因闭环表（250,032 共同键 / 7,009 场）

| 特征列 | 84b817f 变化行数 | A：真实未来信息 / 非完赛脏数据 | B：改参考时间 | C：名称归一覆盖变化 | D：84b817f 公式/符号/默认值 Bug | E：候选池变化 | F：其余未解释 | 闭环校验 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `ev11_rate_edge` | 146,528 (58.60%) | 0 (0.000%) | 0 | 0 | **146,528 (100.000%)** | 0 | 0 | 闭环 OK |
| `ev11_r5_edge` | 147,740 (59.09%) | 0 (0.000%) | 0 | 0 | **147,740 (100.000%)** | 0 | 0 | 闭环 OK |
| `rest_days_dir` | 94,592 (37.83%) | 60 (0.063%, 2 场 canceled) | 0 | 6 (0.006%) | **94,190 (99.575%)** | 0 | 336 (0.355%) | 闭环 OK |
| `games_7d_dir` | 68,062 (27.22%) | 30 (0.044%, 1 场 canceled) | 0 | 6 (0.009%) | **68,026 (99.947%)** | 0 | 0 | 闭环 OK |
| `games_14d_dir` | 87,808 (35.12%) | 134 (0.153%, 5 场 canceled) | 0 | 12 (0.014%) | **87,662 (99.834%)** | 0 | 0 | 闭环 OK |

### 3.2 代表性真实比赛案例（全部可复现，见 `e2_real_cases.json`）

| 案例类型 | 比赛 ID / 对阵 / 盘口 | 19:00 截点 → 开球（UTC） | 旧 Early 值 | `84b817f` 值 | 本次修复后权威值 | 根因与是否泄漏 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **D 类极致反号（`max Δ=24.0`）** | `3496070827`（22-23 西甲 Celta Vigo vs Real Madrid，`corner_asian / away`，`line=-1.0`） | `2022-08-20 11:00Z → 20:00Z` | `+11.000` | **`-13.000`** | `+11.000` | `84b817f` 对 `hcap` 客侧漏乘 `-1` 且 `line` 方向错加，**非泄漏** |
| **D 类 `team_total` 硬减 `2.4`** | `111088`（23-24 西甲 Osasuna vs Cadiz，`home_corner_ft / under`，`line=5.75`） | `2024-02-17 11:00Z → 15:15Z` | `+1.880` | **`-1.470`** | `+1.880` | `84b817f` 把真实盘口 `5.75` 硬编码成 `2.4`，差值 `3.35 = 5.75 - 2.4`，**非泄漏** |
| **D 类 `rest_days` 混入对手权重** | `111088`（同场，`home_goal_ft / under`，主休 7.0d、客休 7.802d） | `2024-02-17 11:00Z → 15:15Z` | `-7.000` | **`-14.802`** | `-7.000` | `v3_common.py:22` 单队盘对手权重为 `0`；`84b817f` 错把客队 `7.802d` 叠加进主队，**非泄漏** |
| **D 类 `r5` 跨季先验漂移** | `7068752`（23-24 德甲 Leverkusen vs RB Leipzig，`goal_line / under`，`line=2.75`） | `2023-08-19 11:00Z → 13:30Z` | `-0.669` | **`+0.150`** | `-0.669` | 赛季首轮无同季 r5 样本，`84b817f` 丢弃跨季风格先验直接退回默认均值，**非泄漏** |
| **A 类非完赛 `canceled` 赛程** | `3711286766`（23-24 意甲 Fiorentina vs Inter Milan，`rest_days_dir`） | `2024-01-28 11:00Z → 19:45Z` | `-14.000` | `-28.000`（叠加错号） | `-14.000` | 主库含 `1310320266`（`2024-01-18 Inter vs AC Milan`，`status='canceled'`）；`build_big5_v2.py` 已补 SQL 过滤排除非完赛 |
| **C 类队名归一差异** | `1213069641`（25-26 西甲 Athletic Club vs Real Sociedad，`games_14d_dir`） | `2026-02-01 11:00Z → 19:45Z` | `-1.000` | `+2.000` | `-1.000` | 欧战/杯赛别名在 `translate_name` 下多命中 3 场赛程；同时定位 `AC Ajaccio`（38 场）与 `Salernitana`（73 场）因缺 `loose_key` 兜底致 `norm_team` 失配，本次已在 `_repair_schedule_asof` 用 `loose_key` 100% 对齐 |

### 3.3 业务参考时间声明（回应 E2.2）

- 休息天数与 7/14 日赛程负荷的**信息截点**为 `cutoff_1900_utc - 150m`（决定哪些历史比赛已完赛成熟），而**业务参考时间**保持目标赛已知 `kickoff_utc`（衡量开球时球队真实休息天数与赛程密度），与现役 `v2_prematch.py` 和 `v3_common.py:compute_schedule_load` 完全一致，不机械改为 19:00 制造语义漂移。

---

## 四、专项 E3：128 个 Early 新增机会键三层核验与处置

全量逐键核验 `22` 场、`128` 个仅在 19:00 lookup 出现而终盘底表缺失的键（`64` 组完整双侧配对，`ALL20` 合法 `128/128`，`legal_mask > 0` `128/128`，原生 `82` / 派生 `46`）：

1. **终盘缺失根因（96.9% 非终盘撤盘！）**：
   - **`124 / 128` 键（21 场，96.9%）**：终盘 Bet365 报价**全部存在**（82/82 原生半场盘均有终盘真报价）；其被 `build_big5_v2.py:1179` 跳过是因为 5Dollar 上游原始事件流存在同分钟重复推送/VAR 取消进球（如 `85395207` Le Havre vs Nantes 全场 `3:2` 但半场脏值 `4:1`；`2507932887` RB Leipzig vs Cologne 全场 `2:2` 但半场脏值 `3:1`），被 `_clean_half_label` 依法过滤，导致 `unit = NaN`（不可直接从 `fixtures` 结算）。
   - **`4 / 128` 键（1 场 `3410889743` Wolves vs Man City，3.1%，占全表 `0.0016%`）**：终盘泊松派生半场单队线跌至 `<= 0` 被过滤，而 19:00 为 `0.25`（港水 `0.099`），为唯一可直接结算子集。
2. **`84b817f` `_expand_opening_candidates` 模板严重污染**：
   - **26/26 `home_goal_h1` 误抄 `away_goal_ft`**（错队 + 错时段 + 反符号）；**128/128 把全场（FT）模板直接抄进半场（H1）**，使 `margin_mean`（102/128）、`season_unb_bayes`（105/128）、`ewm_unit_mean`（102/128）、`r3_unit_mean`（104/128）、`hist_n`（122/128）等全部继承错位模板；40 行新增 `goal_line_half` 的有符号 `water_edge_eff` 均值高达 **`+1.3462`**（正常同类均值 `-0.0013`）。
3. **三层独立分账与真实半场比分可重建核查**：
   - **层 1（19:00 合法预测机会）**：128 键在 19:00 均有合法实时报价；线上 `v2_schedule_reader.py + v2_prematch.py` 直接从实时 `odds_snapshots` 构造候选池，**天然无终盘左连生存者偏差**（此为纯历史离线表问题，非生产故障）。
   - **层 2（完整特征合法机会）**：因底表无此 124 键半场历史特征，强行从 FT 模板复制只会毒化训练分布。本次最小修复**已彻底移除 `_expand_opening_candidates`**，保证离线特征零污染。
   - **层 3（成熟结算标签与可重建核查）**：经逐场深查主库，`124` 缺标键中 **`18` 场（`106` 键）** 在 `fixture_events.period_score`（`first_half`）保留了满足 `0 <= h1 <= ft` 的干净半场比分，余 **`3` 场（`18` 键：`2102382210`、`2507932887`、`3705330627`）** 在 `fd_matches` 有官方 `hthg/htag`。遵循“不为了 0.05% 样本重构整套 Early 特征工厂、缺失标签严禁填 0 且严禁静默进入训练”原则，本次将这 128 键显式隔离在离线审计账本 `e3_128_keys_full_audit.csv` 中，并新增不变量测试锁死 `_opening_labels` 缺失半场比分必须保留 `NaN`。

---

## 五、专项 E4：五条产品线生产实证健康审计（2026-12-05 至 2026-12-27，21.7 天）

### 5.1 五条产品线运行可靠性（区分正常空仓与真实失败）

| 产品线 | 观测周期 | 调度/状态记录 | 成功 / 失败 | 成功率 | 可观测合法空仓 / 跳过 | 真实运行评价 |
| --- | --- | --- | ---: | ---: | --- | --- |
| **Big5 Early** | `12-05..12-26` | `scheduler jobs: early` | `22 / 0`（重试 1 次恢复） | **100.00%** | `feed.daily_status` 观测到 2/3 天为合法 `done_empty` | 运行极稳；90 场实盘截点在 `19:00 BJT` 前 `0.0–4.15m`（P50 `2.35m`），赔率领先开球 P50 `319.2m` |
| **Big5 Live** | `12-05..12-26` | `scheduler jobs: live` | `77 / 2` | **97.47%** | 多波次无达标选单属正常空仓 | 2 次失败均集中在 `12-06` 早期单日，此后连续 20 天零失败 |
| **WW** | `12-12..12-26` | `addons_ww_status` | `10 / 0`（重试 1 次恢复） | **100.00%** | `feed` 16 天中 13 天合法空仓 | 稳定，正常空仓未误报失败 |
| **JC** | `12-12..12-26` | `addons_jc_status` | `10 / 0`（重试 1 次恢复） | **100.00%** | `feed` 16 天中 14 天合法空仓 | 稳定，正常空仓未误报失败 |
| **ZC** | `12-10..12-27` | `zc_scan(47)/predict(8)/prize(18)/score(59)` | `132 / 0` | **100.00%** | `feed` 8 期中 5 期因冷门/跳过规避 | 稳定，四阶段任务零失败 |
| **公共底座** | `12-05..12-27` | `backup(22)` / `settle(12)` / `settle_wave(33)` / ModelScope | `67 / 0`，**295** 次 `Commit succeeded` | **100.00%** | — | 备份、结算与 ModelScope 读回一致 |

### 5.2 真实同波次端到端延迟与资源消耗（严禁阶段 P95 相加）

基于 `ecs_journal_metrics.txt`（`28,977` 行）去重解析 **45 个完整实盘波次**（`2026-12-14..12-26`）：

| 指标（单位：秒） | 样本量 `n` | Min | P50 | P90 | P95 | P99 | Max | 说明 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **同波 E2E（`scheduled_at -> published_at`）** | 45 | 57.0 | **133.0** | 181.8 | **196.8** | 491.32 | 721.0 | 含计划触发等待，P95 约 `3.28` 分钟（远低于 T-20 预算） |
| **同波 E2E（`started_at -> published_at`）** | 45 | 33.0 | **108.0** | 158.4 | **171.0** | 466.88 | 697.0 | 真正执行端到端，P95 约 `2.85` 分钟 |
| 阶段：`presnap_seconds` | 45 | 0.0 | 28.0 | 56.2 | 58.0 | 90.84 | 108.0 | 抓盘与快照阶段 |
| 阶段：`predict_seconds` | 45 | 6.0 | 38.0 | 97.0 | 104.8 | 109.12 | 110.0 | 推理预测阶段 |
| 阶段：`feed_built_seconds` | 45 | 6.0 | 16.0 | 40.2 | 43.8 | 399.68 | 676.0 | 单次长尾 `676s` 推高总 E2E Max 至 `721s` |
| 阶段：`publish_seconds` | 45 | 2.0 | 3.0 | 3.6 | 4.0 | 4.56 | 5.0 | ModelScope 推送极快且稳定 |
| 单次 tick CPU 消耗 | 28,545 | 1.79 | **2.29** | 2.54 | **2.61** | 2.81 | 59.40 | 2C2G 主机负载极健康 |

### 5.3 问题严重性分级（P0–P3，区分证实与排除）

- **P0（确认严重生产错误）：`0` 项**。现役 V3.4 运行良好，无错误盘口、错误结算、未来信息泄漏或发布错乱。
- **P1（代码缺陷与待接线项）**：
  - **已确认且本次最小修复（3 项）**：① `84b817f` 在 V4 研究分支破坏 Early 5 列与 128 键模板（已修复，不影响现役 V3.4）；② `811c0cb` 中 `select_v4_online` 水门遇空历史/空候选/取消盘 `NaN` 崩毁 + `strategy_recipe_to_online_kwargs` 自比较 `history_model_id`（已修复）；③ `early_batch` 严判 `== 19:00:00 BJT` 误杀 `18:55` 生产触发（已放宽为 `<= planned`）。
  - **已确认但延后至 Shadow 接线期（1 项）**：V4 冻结 `F14` 参数在 `v32_new_features.py` 尚无在线消费者，且 `v2_prematch.py` 产出 3 列 S-tier 为 `float32` vs `model_manifest.json` 声明 `float64`。
- **P2（可容忍延迟/局部滞后/偶发异常）：`3` 项**：① ECS FIFA CSV 手动维护滞后（`11-30` 才更新 `11-17` 窗口）；② Big5 Live `12-06` 偶发 2 次失败（后续 20 天全绿）；③ `build_big5_v2.py` 历史赛程 SQL 曾含 2 场 `canceled`（已修复，Dev 评估影响 `0` 行）。
- **P3（低影响边界债务）：`2` 项**：① 教练表 4 场同日上任边界（`0.0285%`）；② TM 教练依赖本机 Windows 任务单点推送。
- **已通过真实证据排除的伪问题**：`products/settlement.py` vs `main` 语义等价；WW/JC/ZC 选择器逐字节一致；`v2_prematch.py` 与 `build_big5_v2.py` 在 `main` 与 V4 基线无代码分歧；线上 Early 不存在终盘左连生存者偏差。

---

## 六、专项 D0：独立红队审查与 Dot（`GPT-6.2 Astra Ultra`）真实终审复核

> **双阶段复核说明**：首轮因 Gmail API 两次返回 `502 (i/o timeout)`，先由两路独立只读红队子代理完成全量盲审；`7f8670a` 推送后 Gmail 通道恢复，已实发云端 **Dot（`GPT-6.2 Astra Ultra` × 2 原生子代理，`0` 二级代理，`Task-ID: V4-EARLY-RECON-AUDIT-20261227`）** 完成独立只读终审（回信线程 `1a2b6806941495f2`），以下逐项给出「Dot 发现 → 主代理本机实证复核 → 最终裁决」。

### 6.1 Dot（`GPT-6.2 Astra Ultra`）真实终审发现 → 主代理实证复核 → 最终裁决

| Dot 编号 | Dot 独立发现（文件与行号） | 主代理本机实证复核 | 最终裁决与动作 |
| --- | --- | --- | --- |
| **Dot P2-A1（实锤新引入 Bug）** | `early1900_builder.py:836-841` 对已是中文标准名的 `target.norm_home`（如 `"阿森纳"`）因 `translate_name(s)==s` 落入 `else loose_key(s)`，而 `loose_key` 只保留 ASCII 会把中文折成空串 `""` | **100% 实证实锤**：本机直测 `"阿森纳" -> ''`、`"皇家马德里" -> ''` | **立即最小修复**：新增 `_schedule_team_key`（含非 ASCII 中文直接保留、英文译中文失败再回退 `loose_key`）并补 `"阿森纳"/"切尔西"` 回归断言（`6 passed in 3.95s`） |
| **Dot P1-Early-01（历史旧债）** | `early1900_builder.py:1089-1092` 仅在未来终盘变线（`closing != opening`）时重算 `tgt_margin_mean / tgt_margin_sharpe / tgt_unit_mean / tgt_vs_hist_gap`，而 `_target_history` 与 `build_big5_v2` 继承的历史母集口径可能不同 | **本机 3 季 Dev 零-fit 反事实实测**（`159,442` 同线行强制重算）：4 列分别有 **`21,299 (13.36%) / 21,590 (13.54%) / 20,604 (12.92%) / 21,299 (13.36%)`** 行存在差异（均差 `0.050–0.107`，P95 `0.118–0.368`，`nan_mask_changed=0`；底层历史本身严格 `<=19:00`） | **采纳并如实披露，交 Owner/Agent B 拍板**：不静默改写冻结 `big5_early_dev_clean.parquet`；若追求 37 列 0 终盘分支依赖，仅需 1 行改 `changed = covered` 并版本化新 Early 表后再跑 42 fits；若接受现存轻度母集分支差异，可直接放行原 37F 机制筛选 |
| **Dot P1-Release-01** | 修改 `products/policy.py` 后字节 SHA 变更，重跑旧 `run_a4_three_layer_aa.py` 可能覆盖原 `v3_contract` Release 目录 | **证实**：`a4_three_layer_aa_summary.json` 确绑定旧 `d4fc1706...` | **采纳为硬纪律**：绝不原路径重跑/覆写旧 Release，下次授权签发时独立升版并做两版冷加载与回滚对照 |
| **Dot P1-Policy-01 / P1-Policy-02** | ① `early_batch <= planned` 若同日混入不同时刻（`18:55` vs `18:59`）会被拆成两波；② 非空独立 `history` 完全缺失 `model_id/model_recipe_id` 列且未传 `history_model_id` 时仍可进入 `q25` | **证实属 V4 未接入前的 Shadow 前置契约**（现役生产未用 V4，A4 走 `history=None` 自滚） | **采纳并排入 Shadow 接线前置清单**（与 F14 消费、3 列 `float64` 齐平及 `tie_break` 校验一并闭环，本轮不扩 scope） |
| **Dot 证据精度修正（3 处）** | ① `build_big5_v2.py` 本轮已改 SQL 状态过滤，仅修改前与 `main` 一致；② 教练 `sd < k_date` 系待批建议尚未落地；③ `e3_128_keys_full_audit.csv` 的 `odds`/`all20_legal` 须结合 Agent B CSV 交叉确认 | **全部核实准确** | **采纳**：已在正文严格限定表述，不夸大覆盖或已落地范围 |
| **Dot 总裁决与排除项** | 确认撤销 `84b817f` 漂移正确、不重造 128 键特征工厂、现役 V3.4 在观测范围内无 P0、停止对 `settlement`/WW/JC/ZC/共同公式做推测性重构 | **双方完全一致** | **定稿执行** |

### 6.2 双路本地红队子代理初审汇总（与 Agent B `679911d` 交叉核验）

| 编号 | 红队独立挑战点（文件与行号） | 主代理实证复核结果 | 最终裁决与动作 |
| --- | --- | --- | --- |
| R1 | `early1900_builder.py:905-914` 全局任意联赛触发器拖入 5,406 场 | 证实：己队晚熟严格 `0` 场，全局触发致 77% 场次误入重算 | **采纳并已修复**：移除全局掩码，新增己队专属 `_repair_schedule_asof` |
| R2 | `early1900_builder.py:948,955,1021-1035` EV11 与赛程 4 处公式/符号 Bug | 证实：构成 99.58%–100.00% 数值变化，制造 `max Δ=24.0` | **采纳并已修复**：撤销手写公式，复用权威 `v3_common` 与 `build_big5_v2` 输出 |
| R3 | `early1900_builder.py:655-691` `_expand_opening_candidates` 模板污染 + 124 `NaN` 标签 | 证实：26/26 `home_goal_h1` 误抄 `away_goal_ft`，124 键缺标签 | **采纳并已修复**：移除模板复制，128 键在审计账本显式三层隔离 |
| R4 | `build_big5_v2.py:623` 赛程 SQL 未过滤 `canceled/postponed` | 证实：影响 2 场取消赛程（60/30/134 行，Dev 评估 0 行） | **采纳并已修复**：SQL 增加非完赛状态排除 |
| R5 | Agent B `679911d` 检出 2 队名（`AC Ajaccio`/`Salernitana`，114 场）未匹配 | 证实：`_repair_schedule_asof` 缺 `match_spine._norm_team` 的 `loose_key` 回退 | **采纳并已修复**：导入 `loose_key` 对齐键规范并补回归单测 |
| R6 | `test_early1900_builder_and_train_guards.py` 原有 3 条测试存在假绿（空 spine/单行零基线） | 证实：原测试未触发非空 spine 与非零反例 | **采纳并已修复**：全部改写为带非零基线、晚熟后移对照与 `loose_key`/`NaN` 的硬测试 |
| R7 | `products/policy.py:1130-1135` 水门校验遇空历史/空候选/取消盘 `NaN` 崩溃 | 证实：冷启动、休赛日或全取消盘直接抛 `ValueError` | **采纳并已修复**：先经 `_online_pool` 过滤再校验，空池安全跳过 |
| R8 | `verification/v4_inference_bundle.py:275` `history_model_id` 自比较失效 | 证实：把同一字段传给 `model_id` 与 `history_model_id` 绕过尺度隔离 | **采纳并已修复**：移除自比较，并在 `select_v4_online` 强验 `history` 列模型绑定 |
| R9 | `products/policy.py:977` `early_batch` 严判 `== 19:00:00` 拒收 18:55 生产单 | 证实：ECS 90 场实盘均在 `18:55:51–18:59:59` 触发 | **采纳并已修复**：改为 `decision_at <= planned` |
| R10 | F14 冻结参数无在线消费者 + `v2_prematch.py` 3 列 S-tier 为 `float32` | 证实：仅影响未来 Shadow 接线，不影响当前科研训练或现役 V3.4 | **采纳并登记**：排入 Shadow 接线前置清单，本轮不扩 scope |
| R11 | 首批 6 列被一刀切标 `UNKNOWN` 是否过于保守 | 证实：FIFA 4 列历史 `0` 违规（仅线上缺自动刷新）；教练 2 列仅 4 场同日边界 | **采纳**：给出分层裁决，提交 Owner 审批而非偷改 Agent B 基座 |
| R12 | 怀疑 `settlement.py` / WW / JC / ZC 或 `v2_prematch.py` 存在跨版本漂移 | 实证排除：逐行比对语义/字节一致 | **排除**：停止无收益投入 |

---

## 七、真实科研图表索引（全部 12 张 300 DPI PNG）

所有图表均由真实实盘/回放数据绘制于 `artifacts/v4_prod_evidence_audit/charts/`（缺证字段显式留空标注，绝不填 0 伪造）：

1. `01_early_43f_verdict_dist.png` — Early 43F 最终逐列裁决分布（32 清洁 + 5 修复回正 + 2 教练加护栏 + 4 FIFA 历史清洁/线上运维待批；0 列强制 DROP）。
2. `02_6cols_prod_coverage_nonzero_update.png` — 首批 6 列历史 vs ECS 90 场实盘覆盖率/非零率与更新机制。
3. `03_5cols_delta_distribution.png` — 第二批 5 列（`84b817f` vs 旧 Early）绝对变化量 P50/P90/P99/Max 分布。
4. `04_5cols_attribution_stacked.png` — 5 列变化行互斥 A–F 归因 100% 堆叠图（99.58%–100.00% 为 D 类 Bug）。
5. `05_real_match_timeline_calc.png` — 代表性真实比赛时间线与旧值 / `84b817f` / 权威修复值对照。
6. `06_three_way_parity_heatmap.png` — 修复后权威版 vs 修复前 Early vs `84b817f` 三方逐列一致性热力图（含 ECS 90 场实盘分布说明）。
7. `07_128_keys_validity_audit.png` — 128 个新增机会键终盘缺失根因、模板污染与官方半场比分可重建边界。
8. `08_five_lines_reliability.png` — 五条产品线 21.7 天运行成功率、失败与合法空仓统计。
9. `09_true_e2e_latency_dist.png` — 去重 45 波次真实同波端到端延迟与各阶段耗时分布。
10. `10_confirmed_issues_impact.png` — 已确认问题 P0–P3 分级与实际影响规模。
11. `11_redteam_audit_vs_final_verdict.png` — 独立红队审查发现 vs 主代理实证复核与最终裁决对照。
12. `12_v4_remaining_blockers_roadmap.png` — V4 剩余阻断与三阶段最小行动路线图。

---

## 八、权威 Early 数据资产、SHA 与 Agent B 稳定研究接口交接

| 资产 / 文件 | 绝对/相对路径 | 字节数 | SHA-256 | 裁决状态 |
| --- | --- | ---: | --- | --- |
| Early 权威全量底表 | `model/artifacts/datasets/big5_v32_early1900_dataset.parquet` | 45,378,063 | `1C7A4D2E68BE943C74EE920CF367545917E4CDC38BDF233249E6F61CC0A744AF` | **恢复有效（`VALID_AUTHORITY`）**；与修复后权威 builder 5 列 100.00% 精确一致 |
| Early 干净研究基座（Agent B 直接使用） | `artifacts/m3_d0_clean/rb_v1_clean/big5_early_dev_clean.parquet` | 30,879,940 | `7DC2587F42CA08226D264321F484219A75B6D7815DE35EBF4B5174FEDB2A2F58` | **恢复有效（`VALID_FOR_EARLY_37F`）**；3 季 Dev 评估 5 列污染 `0` 行 |
| 本次三方重放矩阵回执 | `research/experiments/EXP-V4-PROD-EVIDENCE-AUDIT/receipts/e2_three_way_matrix.json` | 6,371 | `1880E52A3F0D06133488A0B104F1BFE119E9224C0DFE8098F19DB3DF75AFE05E` | 250,032 共同键全量逐列 `r=1.0000 / MAE=0.0` 证明 |

- **给 Agent B 的明确放行接口**：继续沿用 [20261226_v4_agent_b_research_interface.md](../research/20261226_v4_agent_b_research_interface.md) 与唯一在线选择器 `products/policy.py:select_v4_online`；**可以直接基于干净冻结基座 `big5_early_dev_clean.parquet`（Early 37F）恢复已批准的 Early 42 fits 七臂机制筛选**，无需推倒重算数据，也不要在未获 Owner 审批前把 6 列悄悄并入当前七臂矩阵。

---

## 九、最终 10 问直答（§12.5 决策摘要）

1. **第一批 6 列究竟能恢复多少？** 从**历史因果合法性**看，**6 列全部可合法构建**（FIFA 4 列 `0/2,603` 违规；教练/连续性 2 列加 `start_date < k_date` 护栏即消 4 场同日歧义）。但从**生产运维可得性**看，**2 列（`continuity_w_dir`、`new_coach_w5_dir`）线上已稳定活跃**（仅需监控本地周二/五同步），而 **4 列 FIFA 线上缺自动刷新**——是否恢复取决于 Owner 愿意补一条国际比赛日后自动拉取任务，还是为运维简洁放弃该 4 列。
2. **第二批 5 列究竟修复了什么？** 本次最小修复真正解决的只有两件实事：① 清理 `build_big5_v2.py` 赛程查询里 2 场 `canceled` 非完赛脏记录（`0.012%–0.054%` 非 Dev 行）；② 撤销 `84b817f` 引入的 4 处公式/符号/触发器 Bug，并用复用权威 `v3_common` + `loose_key` 的 `_repair_schedule_asof` 提供真正的己队晚熟防御（同时根治 `AC Ajaccio`/`Salernitana` 114 场队名失配）。
3. **有多少变化属于真正的未来信息修复？** **`0` 行（0.00%）**属于 `19:00 -> kickoff` 己队晚熟未来信息泄漏；仅有 `60 / 30 / 134` 行（`0.012%–0.054%`，Dev 评估集为 `0` 行）属于 `build_big5_v2.py` 未过滤 `canceled` 赛程的脏数据清理。
4. **是否存在不必要的业务语义变化？** **此前 `84b817f` 存在严重的不必要语义破坏**（占变化的 99.58%–100.00%）；本次最小修复已将其彻底清零，恢复与 `v2_prematch.py` / `v3_common.py` 100% 一致的业务语义与开球参考时间。
5. **现役 V3.4 是否实际受到影响？** **完全不受影响**。`84b817f` 仅存在于 V4 研究分支；现役 V3.4（`main @ 6f711fa`）运行良好，唯一线上小瑕疵是 FIFA CSV 手动更新滞后（P2）与 12-06 两次 Live 偶发失败（已自愈 20 天全绿）。
6. **Early 37F 是否仍是合理的当前研究基座？** **是**。Early 37F 历史完全清洁、零 5 列泄漏，非常适合作为当前七臂预测架构机制筛选的干净对照基座。
7. **是否需要调整 Agent B 当前实验？** **无需推倒或扩大预算**。解除因 `84b817f` 误判导致的 Early `HOLD`，按已批准的 42 fits 预算继续七臂筛选；若 Owner 后续批准恢复 6 列（或其中 2 列教练/连续性），将其登记为独立后续变量做受控对照，不污染当前七臂矩阵。
8. **V4 工程是否还有值得修复的重大问题？** 当前仅剩 **Shadow 接线前的 1 项前置任务**（给 `v32_new_features.py` 接上冻结 F14 消费并将 3 列 S-tier 齐平为 `float64`）；本次已修完决策合同全部 3 处 P1 边界缺陷。
9. **哪些问题已经可以通过真实生产证据排除？** ① 现役 V3.4 无 P0 生产错误、无时钟错乱、无发布脱节；② 线上 Early 无终盘左连生存者偏差；③ `settlement.py`、WW/JC/ZC 与 `v2_prematch.py` 无跨分支语义漂移；④ 首批 6 列在历史训练集并非“黑箱高危泄漏”；⑤ 旧 Early 5 列并非“27%–59% 严重泄漏”。
10. **哪些事项应该停止继续投入？** ① 停止围绕 128 个缺失半场脏键（0.05%）重写第二套 Early 特征工厂；② 停止对已实证一致的现役模块做无业务收益的理论重构；③ 停止用纯源码推测替代实盘数据核验。

---

## 十、无缓存验收记录

- `python -B code/app/sync_docs.py --root . --check`：**PASS**（机器文档与当前真源一致）。
- 定向受改核心套件（`test_early1900_builder_and_train_guards.py`、`test_v4_policy.py`、`test_v4_candidate_bundle_versioning.py`、`test_architecture_fitness.py`）：**`80 passed, 12 subtests passed in 13.80s`**（另新增 `test_schedule_repair_normalizes_unmapped_teams_and_preserves_label_boundaries` 单测通过）。
- V4 全核心合同与建筑门禁逐文件剖面（82 个测试文件）：**`81/82 PASS`**（0 失败），另 `test_v4_assets.py` 其余 `7/7 PASS (1.05s)`。
- **意外发现的既有测试瓶颈（诚实披露）**：`tests/test_v4_assets.py:96-113` 的 `test_asset_root_cli_reads_external_assets_without_workspace_changes` 对整个 `artifacts/`（2,861 文件 / `10.25 GiB`）连续执行两次全字节 `read_bytes()`，导致单个 pytest worker 暴涨至 `20.5 GiB` 内存并阻塞全仓 98% 阶段超 13 分钟；该既有测试缺陷不涉及本次业务代码，将在紧随其后的 `TEST-PERF` 专项中首当其冲根治并补跑全仓绿灯验证。
