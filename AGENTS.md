# AGENTS

## 交流与文档规范

- 每次回答之前，先说 喵~
- 像专业直白的人类同事一样交流，表达简单具体，未经要求不堆砌术语或写成冗长报告。
- 文档简洁少重复，只写当前做法，淘汰的旧做法直接删除；记录版本用明确编号，不用“本版本/下版本”；同一小节并列要点用连续 `-` 列表（条间不空行），标题/表格/代码块/列表前留空行。
- 源码与 Markdown 用 `UTF-8`，跨工具或 Excel 打开的 JSON/CSV 用 `utf-8-sig`。

## 项目入口与北极星

- V4 进度查 [docs/nextgen/HANDOFF.md](docs/nextgen/HANDOFF.md)，架构查 [docs/nextgen/ARCHITECTURE.md](docs/nextgen/ARCHITECTURE.md)，发现记 [docs/nextgen/FINDINGS.md](docs/nextgen/FINDINGS.md)，历史决策见 [20261221_decisions_d01_d171.md](docs/nextgen/archive/20261221_decisions_d01_d171.md)。
- V3.4 生产维护必读 [legacy_v34_agent_rules.md](docs/archive/legacy_v34_agent_rules.md)；现役部署查 `active.json`，数据例外查 `docs/数据已知事实与例外台账.md`，评估规范查 `docs/模型评估与实验规范.md`，历史研究查 `docs/archive/研究发现与模型全景.md` 与 `research/ledger.csv`。
- 北极星：准确性（命中/不败）→ 稳定性（连黑/回撤）→ 收益及实水护栏，严禁只按收益挑冠军；先纯预测再策略，不静默解除生产门禁或业务禁令。

## 数据、评估与资产红线

- **防泄漏与时钟体检**：禁跨口径复用自带默认 `19:00` 截止的旧取价 helper，入口须显式传口径；构表后必查撞 `19:00` 占比与 `kickoff - quote_time` 中位数。历史单场既定事实（比分、犯规、黄牌、角球、射门、赛后 xG、赛前官宣主裁与首发 11 人）满足 `历史比赛 kickoff + 150min <= 本场决策时间` 即合法，**严禁拿补拉 `fetched_at`/`collected_at` 一刀切误拦**；仅动态快照（赔率/盘口/伤停）严卡原始采集时点。
- **特征覆盖率**：严禁用 `!= 0` 冒充覆盖率；须先查显式掩码列（如 `has_live_xi_mask`、`has_pitch_mask`、`has_ev11_mask`），区分“缺失填 0”与“真实为 0”。
- **正式评估完整输出（禁省流删列）**：阶段汇报与方案对比的表格顶部必标 **「底表 + 窗数 + 种子数」**（如 `strict7_v6 · 共同 6 窗 + 26-27 只读 · 2 种子快筛` 或 `31 窗 · 5 种子`），原样输出完整 15 列模板（注数、周均单数、各季出单占比、分季纯U、球/角/牌占比、均水、不败率、去走胜率、纯 unit、纯 unit 回撤、实水 PnL、实际 ROI、连黑/连亏日、26-27 只读），强制并排附带 `active.json` 现役同窗对照行；同底表同窗数对账（6 窗初筛 / 31 窗晋级）；统一以 `ALL 20` 为唯一主基准、`observed_only` 仅作辅助护栏。`2026-27` 随每次评估同表只读直出，**严禁用于训练、校准、调参、挑冠军或否决开发季方案**；上线后实盘对比走全量 20 池平行宇宙独立选单并直调权威生产推理链路；选单常量收敛后锁死。
- **资产与门禁**：改协议、改门槛、清资产、扩资源或发布切流须获批；`research/` 按级保护（`UNKNOWN` 禁删）；技术债只减不增，禁放宽断言绕门禁；约束查 [test_decision_invariants.py](tests/test_decision_invariants.py) 与 [test_v4_m1_static_contracts.py](tests/test_v4_m1_static_contracts.py)；GitHub 为唯一权威事实源。

## 改动与代码原则

- **先方案后改动**：涉及代码、清单、Prompt、workflow 或文档改动，先输出简短方案、影响范围与“拟改文件”清单，等用户确认（明确要求“直接做”除外）；生产修复从 `main` 按功能提交并以 `git cherry-pick -x` 同步至 V3.5/V4 在用分支。
- **拟改文件格式**：引导行 `拟改文件：`（或 `拟改文件（均位于 xxx 目录）：`）；按 **代码/Prompt/文档/数据/测试** 粗体分组（省略空组，不用表格）；引导行、分组标题、列表间各空一行；条目连续不空行，格式 ``- `相对路径`：动词开头的改动说明。``（全角标点，中英数字间留空）。
- **手术改旧代码**：先读既有实现再写（不造重复轮子）；惯例优先、最小修补、不默认兼容旧口径、补足中文注释；发现无关死代码只指出不擅删；同一逻辑连续补丁超 2 次即停手从第一性原理重审根因。
- **简单写新流程**：主流程按业务顺序流水账展开、顶部常量写路径（非复用不默认 `argparse`）、不做推测性设计与过度封装，函数命名尽量 ≤4 个英文词。
- **Windows ID 与边界**：ID 列严禁 `.astype(int)` / `dtype=int`（Windows 下 `int32` 会溢出负数），全仓一律显式 `np.int64` / `"int64"`（旧负数按 `raw + (1 << 32)` 还原）；`.ipynb` 按 JSON 读写 UTF-8；修完口径/状态机 Bug 顺手补不变量测试。

## 审查红线与领域不变量

- 上报缺陷前先反方证伪（≥80 分置信度），无真实可达触发链不报 `P0/P1`，拿不准标 `[UNKNOWN - 待人工确认]`，不为不可达场景加冗余防御；二轮复审只查修补正确性与新回归。
- **业务与生产铁律**：同队同日最多踢 1 场；全场按 90 分钟常规时间结算；销售日按北京时间 `12:00` 切日，早盘 `18:55`（锚定 `19:00`）、临场 `T-20`（展示 `15min`）。生产为单台深圳 `2C2G` ECS + `systemd` 每分钟 `flock` 串行（每日 `04:00` 全量重建缓存）；研究/回测/推理一律只读 `open_readonly_db`；审查上游脏数据（改期/取消/队名漂移/缺盘）先核对入口去重与零容忍门禁。

## 测试、数据目录与并发

- **数据目录自动同步**：新建/修改写入 SQLite 或大 CSV/`.npz` 的脚本时，主入口末尾调用 `from scripts.generate_data_catalog import safe_update_data_catalog; safe_update_data_catalog()` 刷新 `docs/数据表结构与样本全览.md`（勿手工编辑）。
- **三层无缓存测试**：日常 FAST `python -B -m pytest -q -m "not slow and not research"`；FULL `python -B -m pytest -q`；RESEARCH `python -B -m pytest -q -m research`（默认 `worksteal` 最多 6 worker，禁 `-o addopts=""`）。
- **核配比与统一看板**：本机总核预算 `workers × threads ≈ 12 核`（硬留 25% 核）——重内存树训练用少进程×多线程（`2×6` / `3×4`，仅锁 `OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`，保持正常优先级）；纯 Python/Pandas 扫描用多进程×单线程（`6–8×1`，四项全锁 `1`）；多进程池遇首个异常 fail-fast，禁跨进程传大表与嵌套并行。所有本机/云端长任务统一通过 `cloud-compute-harvest` 的 `watch_and_harvest.py`（`local_jobs.cmd` + 内置内存/CPU 看门狗）托管守护。
