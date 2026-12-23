# V4 M2 前置静态审计：SYNC01 与 Pandas 依赖

基线：`21d226899d3f2adc40bd099f98d785467f1eb5c2`。只读 Git 源码；未读取本地/ECS 的 SQLite、Parquet、RawOOF 或模型包，未启动采集、训练、同步或修改生产。本文只覆盖 M2.03 / M2.05 的前置盘点，不是 M2 实施或真实验收收据。正式合同见 [D57–D58、D80–D90](https://github.com/eqhezomt37-dot/euro_football_pipeline/blob/777ef214bbcd7a859477fb877d5ace3630c78a54/v4/DECISIONS.md) 与 [M2.03、M2.05](https://github.com/eqhezomt37-dot/euro_football_pipeline/blob/777ef214bbcd7a859477fb877d5ace3630c78a54/v4/EXECUTION_PLAN.md)。

## SYNC01：同键到包后为什么丢，包又何时可能没拿到

当前 [增量脚本](../../../../code/app/sync_cloud_delta.py#L17-L28) 仅管 `odds_snapshots`、`lineup_snapshots`、`v2_forecasts`、`v2_quotes`、`v2_decisions`、`v2_settlements`。改期和 `fixtures` 赛果是**将来扩表的验收场景**，不是这个脚本现有的六表写入路径；独立竞彩及传足归档也不经此六表同步。

| 位置 | 现有码路径与风险 |
|---|---|
| [脚本 L70–107](../../../../code/app/sync_cloud_delta.py#L70-L107) | 快照按 `collected_at`，预测/决策按 `run_date`；结算按 `settled_at_utc` 或近期父 `decision_id` 的并集导出。老决策经显式重结算刷新 `settled_at_utc` 时，即使父决策早于窗口，也能经时间支路进包。若修订发生但没有可导出的更新时间，且父决策也过窗，或下次恢复时已经超过滑动窗，则不能靠键去重找回。 |
| [脚本 L175–187](../../../../code/app/sync_cloud_delta.py#L175-L187) | 导入取双方字段交集，同包按键先见先收；如快照自然键相同但内容不同，第二条不比较内容就算跳过。现有四个 V2 表的正常导出由主键约束，不能把同包多修订说成当前正常数据生产路径。 |
| [脚本 L188–197](../../../../code/app/sync_cloud_delta.py#L188-L197) | 本地查 `SELECT 1`，匹配即跳过，不看 payload、来源、版本。这是已存在结算键丢弃新修订的直接原因，**在执行 SQL 插入前就拒了**。dry-run 也用同一判断，无法分辨等内容、旧版、新版或冲突。 |
| [脚本 L198–218](../../../../code/app/sync_cloud_delta.py#L198-L218) | 对四个 V2 表用 `INSERT OR IGNORE`，零行数与已有键合并记作“跳过”；因此其他被 IGNORE 的可忽略约束也难从收据区分。仅替换 SQL 不会修复上方提前跳过。现有 `BEGIN IMMEDIATE` / commit / rollback 可保留。快照 WHERE 自然键忽略本地 surrogate `id` 的设计也应保留。 |
| [生产结算写者](../../../../code/app/predictions.py#L302-L315)、[写入 L405–412](../../../../code/app/predictions.py#L405-L412) | `v2_settlements` 的 PK 是 `decision_id`；`settle_v2_decisions(..., overwrite=True)` 能同键重算，使用 `INSERT OR REPLACE` 并刷新写入 UTC 时间。但[默认 CLI](../../../../code/app/predictions.py#L443-L457)与[收尾调度](../../../../code/app/local_auto_refresh.py#L88-L100)未打开 overwrite。写入时间不是供应商结果版本，也不能判定不同来源的权威次序。故可证**有条件的同步缺口**，不可声称线上已发生、已丢多少条或默认会自动生成修订。 |
| [周同步外层](../../../../scripts/sync_cloud_delta_weekly.ps1#L69-L96) | 仓库入口用滚动 `-Days`（默认 14）调用 export/merge，没有持久化成功水位；“遇并发锁时简单重试”是注释，实际此处只执行一次 merge，非零退出。是否安装或现网运行未核。包装器 `-DryRun` 仍会 SSH、下载并处理临时包，**不是**只读本机预检；已取得的离线包才可直接交 Python merge 的 `--dry-run`。 |

已有测试保护了两条不能破坏的行为：[同包重复合并且不覆盖既有结算](../../../../tests/test_sync_cloud_delta.py#L116-L137)，以及[快照 surrogate ID 碰撞按自然键合入](../../../../tests/test_sync_cloud_delta.py#L140-L160)。前者本地 `settled_at_utc='local-value'` 并未提供可排序版本，证明的是当前“保留本地”语义，不是已证明新旧版本排序。结算生产者的 [overwrite 合成用例](../../../../tests/test_phase4_daily_v2.py#L227-L241)也没有经过 export/merge。没有实盘修订损失收据。

**建议的最小改法（未实现）**：在原 importer 分开处理 Append 和可修订 settlement，不建新同步框架。Append（快照与当前冻结决策、预测、报价记录）比较同身份的业务内容，删除仅传输/本地代理键的差异后，真重复幂等；同键异内容报告冲突，不通配覆盖。Settlement 保留 `decision_id` 活跃行，先确认数据生产端已有的权威/单调版本能否复用；不能证明的同键差异保留现值并记冲突，不能把同步时间或单独一个 `settled_at_utc` 当授权。只有具备可信来源且严格较新的修订，才在**同一事务**中保留修订前值及新值身份/证据引用并更新活跃行；旧版本不回滚，同版本异内容冲突。用确定的列与类型对账，明确拒绝缺少键或必需版本字段，避免 `OR IGNORE` 掩盖约束问题。同包重复、插入、接受修订、忽略陈旧、身份冲突分计数，dry-run 输出同口径但不推进水位。保留兼容读旧包；不为旧包伪造版本。D84 水位按来源/范围及稳定顺序推进，包落地与合并校验成功才确认；可恢复失败按 D85 复用同一包重试一次，不用更新收件时间补作赛前证据。版本/权威映射须由本机事实确认，不能借本建议绕过既有门禁。

**下一轮最小验收**：在临时合成库串起 export→merge，覆盖同包重导、旧父决策本周权威修订成功、随后旧包不反向覆盖、同版异内容冲突、无版本旧包保留现值、故障回滚后重试且水位不跨断档、快照键冲突与 surrogate ID。随后本机只读对照实际云端修订链/字段、最近一次已成功窗口及本地同键样本；脱敏输出各类计数和差异证据，不提交数据库或原始盘。

## MG01–MG03：Pandas 文件清单与运行入口

按固定 Git 树对 372 个已跟踪 Python 源码作 AST 扫描，零解析失败，寻找所有层次的 `import pandas` / `from pandas…`，并复核本仓同名 import、文档 CLI、subprocess 分派。246 个 Python 文件显式引用：`code` 5、`model` 35、`scripts` 4、`v4` 2、`research` 146、`tests` 54；树中未跟踪到 `.ipynb`。46 个非 research/test 直接引用文件**全部**列于下表。该扫描发现没有显式 `to_pandas/from_pandas` 调用或字面 `import_module("pandas")`；不证明动态能力、包反序列化或第三方内部不加载。研究实验目录与测试不直接算正式业务；正式训练/回放引用目录中的 Parquet 是**资产依赖**而非导入实验脚本。未受控外部任务、归档工具或未来纳入的实验能力按 MG02 重新判定，不批量迁移或删除。可复核入口：`git -c core.quotePath=false grep -Il -E '(^|[;[:space:]])(import[[:space:]]+pandas|from[[:space:]]+pandas)' 21d2268 -- '*.py'`；再逐条对照 AST 与以下调用链。

| 顺序 / 主要 MG | 静态分组（每个直接引用文件列一次） | 入口／归属和迁移边界 |
|---|---|---|
| 1 · 数据、时间和特征（MG04–06） | `model/features/{match_spine,history_buffer,context_align,multi_season_state,v2_loaders,build_big5_v2,early1900_builder,v2_prematch,v32_new_features,v33_micro_features,water_lines,addon_features}.py`；`code/ingest/oddspapi_quotes.py` | [本机重训包装](../../../../scripts/retrain_monthly.py#L38-L68)指向 Big5/Early builder；[云调度缓存刷新](../../../../code/app/cloud_scheduler.py#L582-L594)走 build/prematch。daily/add-ons 使用 prematch；`oddspapi_quotes` 是 daily 的条件报价路径，不能推断每波都调用。先迁键、UTC、Null、as-of join、可用时间、标签成熟和样本；SQLite 写事务仍 sqlite3。 |
| 2 · 模型外围及缓存（MG04、MG06–07、MG10–11） | `model/core/{antisym,cache_store,canonical_center,node_identity,oof_replay,postprocess,raw_oof_store,serving,settlement_probability_head,v2_engine}.py`；`model/pipelines/{train,predict,predict_daily}.py`；`model/heads/goal_margin.py`；`code/core/{zc_elo,zc_history}.py` | [本机刷新](../../../../code/app/local_auto_refresh.py#L662-L681)调用 daily；独立 `predict` 是手工 CLI；训练由月度包装发起、未运行。daily/serving 到 engine，train 到 RawOOF，screen 只回放。迁帧处理、序列化边界及身份的必要适配；不改 NumPy/原生模型算法。goal_margin 经 WW/JC head，ZC 历史经 add-ons。不要把 shared import 当作每波 fit 或每头都被调用。 |
| 3 · 候选与选单（MG04–05、MG08） | `code/core/picks_common.py`；`model/core/{pools,selector}.py`；`model/pipelines/predict_addons.py`；`model/policy/auto_adapt.py`；`v4/policy.py` | daily/replay 使用 picks_common、selector，V4 policy 复用已存在适配器。WW/JC 扩展与 ZC 的 `--zc-issue`/结算由 [local_auto_refresh](../../../../code/app/local_auto_refresh.py#L480-L492) / [ZC 分派](../../../../code/app/local_auto_refresh.py#L537-L555) 触发；研测适配不是线上自调阈值。保留分产品选择、合法盘、同场、冻结扣罚/标尺等行为，以同候选逐键验，不看总单量冒充等价。 |
| 4 · 结算和监控（MG04、MG09） | `code/app/predictions.py`；`model/pipelines/monitor_v2.py` | [run_pipeline](../../../../code/app/run_pipeline.py#L80-L89) 和 [light settle](../../../../code/app/local_auto_refresh.py#L88-L100) 调结算；monitor 单独入口按实际运行验。发布器无直接 Pandas import，但会经部署包/策略读取依赖 serving/cache，并消费结算 CSV；仅替换上层发布不解依赖。五产品等价至少逐单、逐票、逐期，不能只对汇总收益。 |
| 5 · 评估与回放（MG04、MG07–10） | `model/core/evaluation.py`；`model/pipelines/backtest.py`；`scripts/{eval_benchmark,exp}.py`；`v4/replay.py` | `backtest → evaluation` 是文档中的本机 CLI；`scripts/exp.py → eval_benchmark/auto_adapt`；`v4 screen → replay → RawOOF / selector / eval_benchmark`，而 doctor 不执行 screen。V4 eval_protocol 没直接 import、评估函数仍委派 eval_benchmark。锁 15 列/附录、键、分母和聚合，不把旧诊断等同上线门禁。 |
| 6 · 诊断、工具和待验（MG02、MG11–12） | `scripts/{audit_live_feature_parity,generate_data_catalog}.py`；`model/core/{explainability,walkforward_icir}.py` | 前两项分别为本机等价审计和有条件的数据清单辅助；不等于线上调度。解释性与 ICIR 在冻结树可找到内部互调和测试，未定位非测试/生产入口，保为待验，不强迁不删。验证期允许旧对照仅作为显式例外候选。 |

`requirements.txt` / `requirements.lock.txt` 显式固定传统 Pandas 运行环境（[依赖表](../../../../requirements.txt#L5-L12)，[锁表](../../../../requirements.lock.txt#L2-L8)）；[V4 单独的依赖文件](https://github.com/eqhezomt37-dot/euro_football_pipeline/blob/777ef214bbcd7a859477fb877d5ace3630c78a54/v4/requirements.txt) pin Polars 并不意味着正式命令已脱离 Pandas。MG03 优先建立统一键型/时间/Null/稳定排序合同和唯一实现，再迁共享层；旧路径只作对照，保持现役 V3.4 / V3.5 原样。本轮未批准任何 Pandas 例外。

## MG04–MG12：各关卡最低收据

| 关卡 | 本机须证明（目前均未验） |
|---|---|
| MG04 主键/形状 | 每阶段总行数和按 source/season/clock 分母、键集合双差、唯一性/Join 基数、列顺序/dtype/Null/NaN、稳定排序。显式 Int64，用超 2³¹ ID 和缺失/零成对样例；Pandas 与 Polars 的 Null join 默认不能想当然。 |
| MG05 时间 | 对同一历史冻结窗分别核对截断与可用证据、成熟先于 fit、无当前/未来赛果泄漏；区分 Early 历史重建、真实 Early、真实 Live T−20 与 J1 代理。只对 UTC 字符串或行数不够。 |
| MG06 特征 | 在运行前登记每类容忍度及聚合口径。整数、身份、Null/零和类别要求分别验；浮点按预注册容忍度。检查并列排序、as-of 关联、窗口间泄漏和回填，缺字段不补作数值 0。 |
| MG07 冻结预测 A/A | 固定锁包、特征顺序与同键输入，逐窗、逐键比较模型原生分数及校准身份，不训练；沿用 M0.05/R0 既有原生分数容忍度，不在迁移中改门槛。 |
| MG08 策略 A/A | 逐键核候选及 lawful quote、score_stage、冻结尺度、同场去重、排序 tie-break、选单和产品间隔离；分别保留漏斗与无候选批次，不拿等量 Top-K 代替自然选单。 |
| MG09 结算 | 同键同版对账 90 分钟 FW/HW/P/HL/FL及未决/撤回，纯单位、实水、仓位、JC 实际固定预算和 ZC 逐期票分别核；修订不得重复计入。 |
| MG10 资源 | 同输入量、same threads，先单窗再全量，记录耗时、峰值 RSS、IO/缓存与空运行。本机和 ECS 环境分开实测；不在 ECS 训练，不把只测 doctor 当性能。 |
| MG11 例外 | 仅必要第三方输入或对照验证，登记入口/对象/边界、原因、所有者和退出条件。保留 NumPy、原生算法、sqlite3 不等于批准业务 Pandas。 |
| MG12 封口 | 用最小依赖环境验证正式 CLI 的实际动态 imports、subprocess、包加载与各线道路；阻止未登记 Pandas 业务依赖。盘点及静态零引用都不能代替运行证据。 |

验证记录：固定 Git 对象扫描及调用链逐点检查；`python -B -m v4 doctor` exit 0，`CONFIG_OK_ONLY`。仅审计 Markdown，无改动目标 Python 测试，未执行 pytest、同步、真实 A/A、Polars 对照或生产运行。下一步先本机完成 SYNC01 临时库复现并确认权威修订身份，同时用真实冻结盘做 MG04–MG06 单窗基线；之后才串 MG07–MG12 和 R1。
