# EARLY-ASOF-CONTRACT-CLOSURE

> [!WARNING]
> **勘误与撤销声明（2026-12-27，见 [20261227_prod_evidence_audit.md](../engineering/20261227_prod_evidence_audit.md) 与 Agent B `679911d` 对账报告）**：
> 1. 本文所记 `84b817f` 的 5 列 27%–59% 数值变化经实证三方重放与 A–F 闭环归因，**99.58%–100.00% 系 `84b817f` 自身 4 处公式/符号/触发器 Bug 所致**，19:00→开球区间己队晚熟完赛实际为 `0` 场；
> 2. 本文所记 128 个新增机会键中 `124` 键（96.9%）并非终盘撤盘，而是 5Dollar 上游半场脏比分被 `_clean_half_label` 依法过滤，且 `_expand_opening_candidates` 造成了 FT 模板错抄进 H1；
> 3. **正式撤销本文对 `big5_v32_early1900_dataset.parquet` 与 `big5_early_dev_clean.parquet` 的 `SUPERSEDED` 标记**（经修复后权威 builder 三方重放 5 列 `r=1.0000 / MAE=0.0`）；本文末所记 `test_architecture_fitness` 失败亦已过时清零。原正文保留不动仅供追溯。

## 范围与结论

本专项以分支 `refactor/v4-clean-architecture`、基线 `5c91fb8` 为准，仅分析 `2022-23..2025-26`；Dev 为 `2023-24..2025-26`。`2026-27` 未纳入底表分区或历史脊柱。主库通过 `open_readonly_db` 只读访问，未训练模型、未写主库、未改生产或 Live 研究基座。

核验确认两项合同缺口：`_repair_asof` 未重算 5 列；终盘候选表漏掉了少量当时真实有盘的机会。五列差异及候选键差异已在真实历史数据上量化，权威构建入口已补因果重算和早盘键扩展。

## 量化结果

历史早盘报价共覆盖 `7,068` 场、`250,160` 个键；终盘候选底表有 `285,320` 个键。两者共同 `250,032` 个键。另有 `128` 个键（`22` 场）仅在 19:00 真实报价中出现，原候选池会因终盘缺行而漏掉；修复后这 `128` 个键全部 materialize。终盘独有键为 `35,288` 个、涉及 `4,692` 场，代表 19:00 无报价而不应作为早盘实盘机会。

| 特征 | 可比早盘行 | 变化行 | 变化场次 | 最大绝对差 | 变化行平均绝对差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ev11_rate_edge` | 250,032 | 146,528 | 5,405 | 24.000 | 1.086 |
| `ev11_r5_edge` | 250,032 | 147,740 | 5,405 | 24.000 | 1.138 |
| `rest_days_dir` | 250,032 | 94,592 | 5,405 | 21.000 | 6.749 |
| `games_7d_dir` | 250,032 | 68,062 | 4,476 | 3.000 | 1.231 |
| `games_14d_dir` | 250,032 | 87,808 | 5,165 | 6.000 | 2.051 |

变化行按终盘存档值与 19:00 重建值逐键比较，仅统计双方均有真实 19:00 报价且两值可比较的行。`feature_impact_by_season.csv` 给出各赛季拆分；其中 `2022-23` 标作历史基线，后三季标作 Dev。逐赛季数据也显示影响覆盖四季，并非单季异常。

仅 19:00 有盘键按市场分布：`asian_handicap_half` 40、`goal_line_half` 40、`home_goal_h1` 26、`away_goal_h1` 20、`corner_line_half` 2；按赛季分布：`2022-23` 42、`2023-24` 6、`2024-25` 74、`2025-26` 6。完整双向差异表见 `artifacts/v4_early_asof/candidate_key_diff.csv`。

## 修复与边界

- `_repair_asof` 为受影响场次重算 EV11 全量与最近 5 场边缘值，并以 19:00 为成熟截点重算休息日和 7/14 日负荷；成熟条件为 `kickoff + 150m <= cutoff_1900_utc`。
- 赛程重算使用 SQLite 全赛事 `fixtures`（包括杯赛和非五大），因为这些比赛同样影响球队休息和负荷；数据仍按只读路径读取。
- 权威 Early 构建先按 19:00 lookup 扩展终盘底表缺失的候选键，再做报价重定价。新增候选继承同场同类别特征模板，使用真实 lookup 报价，并进入目标历史重算。
- 报价键差异是 `(match_id, market_key, side_tag)`；它不把 19:00 以后出现的盘口纳入早盘机会。回执中的五列数值是历史旧 Early 与修复后重建值的差异，不代表策略收益变化。

## 旧资产处理

- 标记 `SUPERSEDED`：`big5_v31_*early1900_dataset*`、`big5_v32_early1900_dataset*`、`big5_early_dev_clean.parquet`、`calibrated_best_oof_early.parquet`。不得作为当前 Early 训练或评估权威输入。
- 保留为 `HISTORICAL_DIAGNOSTIC_ONLY`：`big5_early_B04_B_*`、`big5_early_B04_C_*` 及相关 receipts/扰动文件。它们仍可说明旧实验现象，但其结果依赖旧 Early 合同，不能据此宣称修复后模型表现。
- 所有列举资产的路径、字节数、SHA-256 和状态均记录在 `artifacts/v4_early_asof/early_asof_closure_summary.json`。

## 机器回执与复核

量化入口：`artifacts/v4_early_asof/audit_early_asof_contract.py`。回执保存五列影响统计、赛季拆分所需签名、机会键差异及资产 SHA。`base_eligible_rows_signature`、`old_early_eligible_rows_signature`、`repaired_early_rows_signature` 是按 `(match_id, market_key, side_tag)` 与五个专项特征列形成的确定性 SHA-256 指纹；不代表整张 Parquet 文件哈希。

不变量测试覆盖：19:00 后成熟的同队比赛不影响五列；追加未来赛程不改变历史 as-of 特征和目标机会键；终盘撤盘时，仍有 19:00 报价的候选键与报价值保留。

指定无缓存验收命令执行结果：`51 passed，1 failed`。Early builder 与 V4 M1 static contracts 通过；唯一失败为 `tests/test_architecture_fitness.py::test_repository_fitness`，发现 `research/experiments/EXP-V4-DECISION-CONTRACT/receipts/run_a1_a2_contract_study.py` 与 `run_a4_three_layer_aa.py` 的 `sys.path.insert` 新债务。这两个文件不在本专项白名单，因此未修改。

Agent B 可直接核对本报告、回执 JSON、赛季 CSV 与本次 diff。
