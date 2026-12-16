# V4 重构接手手册

更新日期：2026-12-16（北京时间）。本文件是 `refactor/v4-clean-architecture` 分支的接手入口。先读根目录 [AGENTS.md](../AGENTS.md)，再读本文件与 [V4 架构迁移契约](../docs/V4_CLEAN_ARCHITECTURE.md)。线上现役、历史决策、已否决实验与补库原始记录见 [根交接手册](../HANDOFF.md) 和 [评估规范](../docs/模型评估与实验规范.md)。本文件只维护 V4 增量任务。

## 1. 接手目标和分支边界

用户希望重建一个低复杂度、可持续迭代的足球预测工程：统一数据/特征定义、训练与评估入口、决策流程；按真实可用时间区分早盘和临场；五条产品分别保留适合自身目标的预测头、策略配置、发布与回滚能力。通过公平实验淘汰冗余视角、模型族、重训频率、失效策略和旧工程路径。任何删减都要有质量、稳定性、覆盖和工程成本证据。现役表现是对照，实验结论决定最终架构。

- 仓库 `eqhezomt37-dot/euro_football_pipeline`，V4 分支 `refactor/v4-clean-architecture`。
- V3.5 冻结基线与历史资产恢复点：`e722333d05def9691d74019e0c254eaf027be471`。
- V4 初始骨架提交：[a57be47](https://github.com/eqhezomt37-dot/euro_football_pipeline/commit/a57be4767c11d2be5d8832c20a67e1b2993f505b)。
- 第一轮归档提交：[fffe4a9](https://github.com/eqhezomt37-dot/euro_football_pipeline/commit/fffe4a9b30bcccef270eb0b00690d70289bbcc9d)。
- V4 是离线研究分支。现役 V3.4、V3.5 分支、main、ECS、ModelScope、生产指针与回滚资产维持原有状态。本轮交接只改文档。历史实验结果不得直接视为新 V4 验收结果。

## 2. 当前进度（已实现和已验证分别记账）

| 事项 | 状态 | 证据与范围 |
| --- | --- | --- |
| V4 五产品语义目录 | 已实现 | [products.json](products.json)，早盘和临场为 legacy replay bridge，WW/JC/ZC 目前仍走 legacy |
| 实验契约与入口 | 已实现 | [contracts.py](contracts.py)、[__main__.py](__main__.py)，doctor 与 screen |
| R2 零训练筛选桥 | 已实现、待真实资产验证 | [replay.py](replay.py) 复用原 RawOOFStore / selector / 评估器，同窗重算 ablation 标尺 |
| 五臂筛选计划 | 已声明 | [architecture_screen.json](plans/architecture_screen.json)，冠军、四视角、三视角、单视角、四视角三族 |
| 历史资产第一轮归档 | 已提交 | 2,392 个已跟踪文件、36,903,280 字节（18 棵 checkpoint 子树及旧生成明细）；归档提交 fffe4a9 的树统计 1,307 个文件、约 34.75 MB。详见 [归档说明](../research/archive/README.md) 及索引 |
| 独立纯契约测试 | 已通过 | 2026-12-16 在 Linux/Python 3.12 的临时目录，用 fffe4a9 原始文件跑 `test_v4_contracts.py`，6/6 通过，无数据库 |
| doctor 配置检查 | LF 字节阻塞；CRLF 临时副本通过 | 已定位为换行格式造成的原始字节哈希差异（见 §3）；配置通过仅意味着 CONFIG_OK_ONLY |
| 原有全仓测试、归档依赖扫描、完整 OOF 回放 | 未执行 | 需要完整仓库、真实本地资产及资源状态 |
| R0/R1/R3/R4/R5、独立实单 A/A、真实训练、五产品迁移与上线 | 未完成 | 尚无 V4 新冠军、无收益提升承诺、无生产发布结论 |

归档保留原 Git 历史和核心研究证据，只移除当前 Git 树生成资产；未操作用户本机 SQLite、模型包、未跟踪 RawOOF、运行日志或缓存。旧脚本重放可能需历史 worktree 恢复对应证据。Git 历史体积不会自动缩小。勿将旧 checkpoint 恢复进新训练。

## 3. 接手后的第一步（立即执行，先轻后重）

在用户本机 Windows PowerShell 核对现状。不要在正在运行补库的工作树强行切换分支、执行 git clean/reset 或重启任务。

```powershell
Set-Location 'D:\euro_football_pipeline'
git status --short
git branch --show-current
git fetch origin
git log -5 --oneline origin/refactor/v4-clean-architecture
Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" | Select-Object ProcessId, CommandLine
Get-Content output/logs/backfill_1922_ultra.log -Tail 20
Get-Content output/logs/backfill_tm_1922.log -Tail 20
```

确认工作树状态与后台任务后，可用独立 worktree 获取 V4 代码，例如未存在该目录时运行 `git worktree add --detach ../football-v4-review origin/refactor/v4-clean-architecture`。独立工作树通常没有未跟踪资产，先只跑无资产测试。别复制大数据库或模型包来凑测试；对接本机资产时先核对身份、权限和路径，保留原工作树。

```powershell
python -B -m unittest discover -s tests -p test_v4_contracts.py -v
python -B -m v4 doctor
python -B -m pytest -p no:cacheprovider tests/test_doc_contract.py tests/test_eval_benchmark.py tests/test_registry_and_cleanup.py tests/test_v35_core_refactor_suite.py -q
```

**已知待修问题**（这次仅记录，不擅自改代码、配置或测试）：

- GitHub 上 `active.json` 原始 LF blob 为 `c52927012029b40b265e5cb980991f61d9e0c93c`，SHA-256 为 `206bc8b4cc952caca7540be6f0d1431c44b55f2431609a6317cdf3f9e7011133`。计划当前固定 `9fa28881b2d6a3cca3cf278d06808ce19d682d0039589adfcf60977c87bdc2ac`，恰好等于相同内容 CRLF 字节的 SHA-256。临时副本转 CRLF 后 doctor 返回 CONFIG_OK_ONLY。须核对本机实际 SHA、Git 换行设置及冻结资产合同，再显式修正跨平台身份契约并补 LF/CRLF/真实语义改动测试。不能通过随意覆盖哈希、改生产配置、放宽 A/A 来绕过失败。
- `tests/test_doc_contract.py` 原本要求 docs/ 顶层精确为 8 份中文主文档，初始 V4 提交新增了 `docs/V4_CLEAN_ARCHITECTURE.md`，静态检查已可预见文档目录断言冲突。应按项目文档分区规则收口 V4 专属文档位置和所有链接，或确立明确目录例外后修改对应测试；不要删除整类测试。此问题尚未跑全仓确认。
- 审计归档后现役与回滚读路径、实验总账摘要、文档链接、研究脚本是否依赖已归档文件，按实际依赖修复。必要时仅在独立 V3.5 历史 worktree 查证，不复活旧 checkpoint。

## 4. 数据与资产前置

根交接手册记录截至 2026-12-15 15:50 的两项补库任务，接手时实际运行状态未知。先查看进程、日志、数据库只读验收和套餐期限：

- 5Dollar Ultra 补 19/20–21/22 的 12 联赛及杯赛赔率/事件，验收后按既有用户决策在 2026-12-27 降级 Pro 前补五大 `--markets fast` 逐笔 history（真 19:00 切片）。同源不要重复启动。旧脚本路径与续传方法见根交接手册。
- Transfermarkt 老赛季名单、身价、历史伤停独立验收。尊重源端限制。ClubElo、Football-Data、PitchAPI 的既有覆盖结论参照根交接手册。老季牌盘缺失不可造盘，opening 不可冒充 19:00。
- V4 R2 老协议先固定 Dev 为 2023-24、2024-25、2025-26，预期 36 窗。2026-27 已暴露只做压力报告。若补库使 22/23 可晋级为第 4 Dev 季，应新建显式协议并重新生成冠军基线，不改写旧 36 窗证据，不能把已暴露 26/27 称为新盲测。

| 轨道 | RawOOF 根目录与模型名 | 数据集 |
| --- | --- | --- |
| Early | `research/experiments/EXP-V33-CLEAN-REBASE/raw_oof_early` / `CLEAN_EARLY_1900` | `model/artifacts/datasets/big5_v32_early1900_dataset.parquet` |
| Live J1 | `research/experiments/EXP-V33-ODDS-SHIFT/raw_oof_j1` / `J1_CLOSING_on_CLOSING` | `model/artifacts/datasets/big5_v32_dataset.parquet` |

以上读路径来自当前 `scripts/eval_benchmark.py`、`model/pipelines/train.py`。先确认两轨每窗 valid_raw、cal_tail_raw、metadata、data_snapshot_sha、protocol_sha 和训练截止可读取，校验数据文件哈希并保留回执。主库只读，缺资产明确登记并重建相同协议。重型任务不在 2C2G ECS 运行，本机先单窗冒烟、遵循项目资源上限（workers ≤ 6、inner_threads=1、native_bin_cache=False、Windows BelowNormal）。先确认补库未占用重型资源。

## 5. 阶段路线与退出标准

| 阶段 | 操作 | 完成条件 |
| --- | --- | --- |
| R0 数据与 A/A | 验收补库/时间/报价/结算，跑契约和原有测试，复现冠军 | 固定 36 窗原生分数误差 ≤ 1e-12、selector 合同键完全相同、Dev 锚点一致。补独立生产轨迹逐键和结算 A/A，明确时点证据缺口 |
| R1 特征必要性 | 梳理因果特征目录和可用时间，按家族消融 | 以纯模型指标、等覆盖和成本实测审查去留，无未经验证的删减 |
| R2 视角/族/seed | 先复用冻结 OOF 快筛，再按统一训练协议复核入围者 | 记录每臂裸分/等量 Top-K/旧策略、差异台账；快筛不能晋级生产，正式非劣效需新实验 |
| R3 历史/衰减/重训周期 | 预注册历史长度×衰减×1/2/3 月重训，真实按各周期拟合 | 公平统一数据、窗、训练预算、指标，计算配对不确定性和实测时间/内存/包体；月训默认保留至挑战者通过 |
| R4 产品策略 | 共用 selector/settlement；五线独立目标、资格、阈值和风险配置；Dev 内等预算嵌套前向适配 | 逐线提供标准 15 列、必附明细、单项 LOO，固定覆盖及配对置信区间；26/27 禁调参 |
| R5 正式确认 | 入围候选双 seed、完整窗口、真正新鲜前向影子、逐线对照 | 按现行评估晋级规则完成报告、ledger、同步文档和独立影子验收，再走既有逐线发布/回滚 |
| 工程收口 | 两轨共用时点特征定义、可复用训练引擎，五独立预测/策略头，统一评估和资产登记；清理重复或死路径 | 生产和研究共用实现，依赖/回滚/原始证据可验证；无双写、双裁决、双部署；每线可独立验证/回滚 |

R0 验证完才能解释 R2 结果。当前已有 R2 快筛入口，命令为：

```powershell
python -B -u -m v4 screen --track early --run-id r2-early-first
python -B -u -m v4 screen --track live_j1 --run-id r2-live-first
```

也可在资源允许时使用 `--track both --run-id r2-first`。每次使用唯一 run-id，成功后查看 `output/v4/<run-id>/summary.json`、`report.md`，归档输入身份、冠军与逐窗回执。任一校验失败先定位并修复桥接。当前 replay 仍有 LEGACY_PROOF_INCOMPLETE，J1 历史终盘代理并非真 T-20，尚无嵌套策略适配、proper scores、配对 CI 或真实训练提速证据。

冻结 Dev 锚点（来自现役 V3.4，不是新 V4 成绩）：

| 产品 | 单数 | 不败率 | 纯 unit | 日级纯 unit 回撤 |
| --- | ---: | ---: | ---: | ---: |
| Early | 714 | 65.55% | +166.0 | 9 |
| Live J1 | 1,382 | 64.54% | +287.5 | 8 |

早盘禁正式推算角。临场原生 J1 σ=0.008、现役客角补漏、VIP 双确认维持现役对照。五条线具体参数以冻结 active、既有 registry 和决策文档为准。WW CatBoost 组件、JC 线性头、ZC 独立轻量头不能因五大主线简化而误删。

## 6. 已知研究结论与待决策项

- 以前的 4 视角研究有支持证据，3 视角去 Lfh 掉点；本轮需按一致协议重新核验，不能认定四视角已经是 V4 终态。
- 根交接手册 §3 及 ADR-006/007 记录永久止损项。保留 M2 联合训练、跨任务硬共享、五大主线 CatBoost/HPO、旧概率头加注等历史否决结论。涉及 M1/M2 的新分域协议须遵循现有用户拍板与补库验收，不能无新证据复活旧方案。
- 非劣效阈值、最低覆盖、计算成本目标、扩大 Dev 的确切协议、最终训练周期和各产品迁移顺序中的取舍尚待预注册/评审。当前配置保持冻结，影子时间安排以真实新鲜样本和现行发布规则为准。
- 历史架构归档只完成第一轮。下一轮先列实际依赖、保留/归档候选和测试结果，按用户授权清理，尤其不能删除回滚包、活跃数据修复工具和原始证据。

## 7. 每次交接须更新的记录

后续 AI 每完成一个阶段，在本文件追加日期、分支及提交 SHA、修改范围、执行命令、测试结果、数据与协议哈希、实验报告路径、下一项任务及明确阻塞。真实实验登记 `research/ledger.csv`，按项目规范运行 `python -B code/app/sync_docs.py --check`，必要时使用生成入口同步受影响文档。纯快筛只写诊断，不写生产冠军。没有新运行证据的阶段保留未验证标记。

接手时先做 §3 和 §4，再进入 R0；其他独立工作可并行推进，以实际资源状态为准。不要重复已归档文件的清理，不要将本机未知状态当作成功或失败，不要未经验证合并上线。
