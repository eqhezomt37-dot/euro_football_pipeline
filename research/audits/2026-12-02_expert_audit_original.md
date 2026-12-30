# 欧洲足球预测项目：完整审阅与 P0 / P1 / P2 整改指导

**审阅日期：2026-12-02，Asia/Shanghai。**  
**对象：`euro_football_review_pack_2026-12-02.7z`。**  
**用途：工程整改、研究协议重建、模型升级与实盘验收指导。**

所有源码路径均相对于附件解压根目录；行号按本次附件原始文件计算，逗号分隔的行号列出定位锚点。本文提出的是整改方案，没有修改原项目、切换生产模型或执行下注。

---

## 目录

1. 审阅结论、证据等级与当前真实状态
2. P0：先恢复预测、回测和实盘账本的可信度
3. P1：修正方向语义、统计评价和部署接口
4. P1：数学与建模升级的近期路线
5. P1：代码清理与单一特征真源
6. P1：E0 / E1 / E2 提速与内存方案
7. P2：分布模型、收盘特权信息与组合风控
8. 分批实施顺序、验收标准与必须补充的信息
9. 复现方法、覆盖清单与参考资料

---

## 1. 审阅结论、证据等级与当前真实状态

### 1.1 最重要的判断

**当前最紧迫的工作，是把“某个决策时点可见的信息 → 明确的盘口合同 → 模型分数 → 实际报价/成交 → 正确结算”连成可验证的完整链条。** 新增模型族、进一步扫阈值、凯利加仓，应放在这个闭环通过之后。

本次发现不只是原审计的重复项。已用构造输入确认：单队盘可以把全赢结成全输；同日重跑可以改写盘口却保留旧盈利；19:00 历史评估可以读到之后才成熟的其他比赛结果；离线休息天数把本场计入历史；解释消融会错误地清零全部特征；若干统计和缓存接口可以正常输出，却已不再回答声称的问题。

这不等于证明项目没有预测能力，也不等于证明所有历史收益均为假。它意味着：**当前附件不足以支持“现役混池收益已被严格验证、修复已经贯穿生产链路”的结论。** 需要修复后，以同一时间合同、同一候选机会集、同一真实执行政策重新建立证据。

### 1.2 证据等级

| 标记 | 含义 | 可以下的结论 |
| --- | --- | --- |
| A：已复现 | 使用原模块、原函数 AST 或原代码片段，构造输入实际运行 | 函数/接口存在确定行为错误；不自动代表实库发生比例 |
| B：源码确认 | 调用链、参数、公式或官方平台语义足以确认 | 缺陷存在；触发范围按条目说明 |
| C：待核实 | 注释、文档或缺少的包外实现提示风险 | 提出明确核查材料，不能当成已发生事故 |
| D：研究提案 | 新模型、仓位、性能目标、结构假设 | 必须实验验证，不声称已提升收益或速度 |

P0/P1/P2 表示处理优先级；A/B/C/D 表示证据性质，两者不要混用。

### 1.3 本次实际验证范围

- 解压得到 **98 个文件，1,811,732 字节**，其中 **62 个 Python 文件、33 个 Markdown 文件、1 个 PowerShell、1 个 JSON、1 个 CSV**。
- 按 `PROMPT_FOR_EXPERT_AI.md:14,20` 与 `PROJECT_MANIFEST_AND_SCHEMA.md` 的地图，对盘口数学、特征、训练引擎、实验、日报、结算、监控、配置、测试及文档交叉审阅。生成字典、Schema 和历史长表用于核对字段、依赖及结论边界，不把其中历史统计当作本次独立回测成绩。
- 62 个 Python 文件均通过 AST 语法解析；另运行四份有针对性的复现脚本，分别覆盖业务执行、特征时间、引擎缓存、数学统计。AST 通过只证明语法可解析，不等于所有运行路径通过测试；原件哈希一致只证明未被修改，不等于逐条历史统计已经复算。生成长字典、重复 Schema 和历史长表按结构、字段及相关条目交叉核查，未逐项人工审定全部映射。
- 逐文件重新读取原 7z 并比较 SHA-256，**98/98 原文件保持不变**。附件 SHA-256：`1a885c35f0ff19e4e78878503ee713a71aa0d3ad412577665e3faac589bfaf2b`。
- 附件不包含真实 SQLite、Parquet、生产 joblib、完整依赖锁以及部分 registry/实验/测试源码。本环境也缺 LightGBM、XGBoost、PyArrow、pytest。因此没有运行完整项目测试、真实 35 窗训练或生产推理，没有复算项目报告的 ROI，也没有在目标 Windows 机器上测性能。
- RawOOF 故障复现仅用 pickle 替换不可用的 Parquet IO，原类的写入顺序、失败点和读取控制流保持一致；这是事务语义验证，不是完整 Parquet 训练链测试。

### 1.4 先纠正几个会影响判断的前提

| 项目 | 附件实际状态 | 依据 |
| --- | --- | --- |
| 现役 | V3.0 early，`all_20` 训练；18 项正式候选，2 项观察 | `model/registry/deployments/active.json:4,28` |
| 正式规则 | `hk≥0.76`；`score≥1.8` 为 1u；`1.6≤score<1.8` 为 0.5u；单场最多 1 单 | `model/registry/deployments/active.json:7,24`；`code/core/picks_common.py:226,228` |
| 实际模型规模 | **6 视图、6 模型族、2 seeds**，另有 head/tail 标尺重训；不是提问单中的 3 视图、5 族 | `model/configs/__init__.py:149,175` |
| 真实盘数量 | `Real_Asian` 包含星标半场让角；真正直出真盘须同时满足 `is_star=0`，共有 9 类；再按当前观察名单排除全场让角，正式真盘范围是 8 类 | `model/core/pools.py:36,76`；`model/registry/deployments/active.json:8,10` |
| NB 修复 | 求解器已存在，独立 V3.1 实验使用；离线构表及在线 prematch 仍有拆半旧公式 | 见 P0-06 |
| 19:00 修复 | 若干线相关特征已补，但原 V30 调用仍不提供历史重结算序列；更深层的状态时钟仍按 kickoff | 见 P0-01、P0-07 |
| `2026-27` | 已打开的参考区，不再是未触碰盲测集 | `docs/模型版本演进志.md:12,15` |
| 回滚 | 当前 `shadow=null`、`rollback_target=null` | `model/registry/deployments/active.json:13,14` |

### 1.5 已经修过的内容，不应重复报错

1. `model/features/water_lines.py:244,248,338,342` 已检查求解器输出有限性及方程残差；不能再写“只检查 success”。
2. `model/experiments/run_v30_live_ab.py:139,171` 已分离纯 unit 和仓位加权 pnl，并处理同开球时点聚合；通用 `model/core/evaluation.py` 的另一条回撤路径仍有问题。
3. `model/core/v2_engine.py:726,782,826,834` 已逐组释放矩阵并在校准前清理主训练工作集；剩余峰值应查宽表副本、Nyström/Ridge 临时数组和进程并发。
4. `model/pipelines/predict_daily.py:847,870` 当前影子选单已补同口径过滤；不能照抄旧审计说影子完全未过滤。
5. `_opening_frame` 已补 `ev11_r5_edge / sos_edge_all / xm_*` 等重算；本文指出的是未闭合的调用和时间语义，而非笼统声称原问题全部未修。

---

## 2. P0：先恢复预测、回测和实盘账本的可信度

### P0-01｜19:00 不是 kickoff：更换盘口快照没有更换信息集

**等级：A+B。影响：真实 19:00 历史评估、历史 as-of 回放；当前在线是否受影响取决于数据库/检查点的可见时点。**

**位置：**

- `model/features/v2_prematch.py:426,435`：按目标比赛最早 kickoff 恢复/冲刷状态，读取所有已完赛脊柱。
- `model/features/v2_prematch.py:563,564`：裁判与跨季状态仍交给按 kickoff 推进的函数。
- `model/features/build_big5_v2.py:734,736`：离线按每场 kickoff 冲刷历史。
- `model/features/multi_season_state.py:257,259`：历史状态的推进时钟。
- `model/features/history_buffer.py:43,49`：单调 watermark 不能自动回退到更早决策时点。
- `model/experiments/run_v30_early_dewater.py:709,718,750,756`：读取原收盘代理特征表，再局部重定价为 19:00。
- `model/experiments/run_v31_derived_nb_fix.py:815,824,872,883`：新增历史序列仍以目标 kickoff−150min 截断。

**最小反例：** 当日 19:00 北京时间（11:00Z）预测次日 00:00 北京时间（当日 16:00Z）的 H–A；另有 B–C 在当日 21:00 北京时间（13:00Z）开球，按 150 分钟规则在 23:30 才进入历史。现有按目标 kickoff 回放，会把 B–C 的 2:0 计入积分榜，令 H–A 的 `rank_diff` 从 1 变成 2。目标球队当天没有连踢两场，泄漏仍可通过联赛排名发生。

这里区分两件事：当前实时数据库通常不会预知今晚赛果；但拿今天已完整的数据回放旧日 19:00，或拿按 kickoff 生成的整季底表改盘口，确实会破坏早盘时点。故“盘口 tick 不晚于 19:00”只能证明盘口时间，不能证明整行特征无未来信息。

**整改：**

1. 引入唯一 `decision_as_of_utc`。每条依赖同时记录 `event_time`、`observed_at`、`available_at`、`revision_id`。
2. 状态更新条件统一为 `available_at <= decision_as_of_utc`。在暂缺准确完赛发布时刻时，至少按项目约定使用 `kickoff+150min`，并同时要求数据在当时已被采集/发布；异常延赛不能只靠固定 150 分钟假装成熟。
3. `HistoryState.advance_to(as_of)`、裁判、积分榜、球队状态、跨季先验、伤停、阵容与价格全部使用同一时钟。晚于 as-of 的检查点不能直接加载，必须取最近一个不晚于 as-of 的检查点并重放。
4. 真实 19:00 数据集从事件和当时快照重新构建。不要继续把 `_opening_frame` 当作通用时间穿越修复器。
5. 时间变更是正确性协议变更，重新生成特征、OOF、标尺、模型及研究结论；不得包装成 E0 提速。

**验收：** 修改、添加或删除 as-of 之后的所有结果/上下文，as-of 特征和预测必须完全不变；边界覆盖 149/150/151 分钟、同刻比赛、跨销售日、延赛、历史修订及不同起点检查点。离线回放与在线算子对相同 as-of 输出同一候选键、特征值及缺失掩码。

### P0-02｜单队盘的正式结算器把“单队计数”算成“主减客”

**等级：A。影响：正式四表账本中 `team_total` 的比分推导结算。**

**位置：** `code/app/predictions.py:220,271`，核心错误在 `code/app/predictions.py:251,252`；`code/app/predictions.py:256,267` 随后按大小结算。`v2_forecasts` 的列定义 `code/app/predictions.py:40,42` 没有显式目标队字段。`tests/test_phase4_daily_v2.py:101,149` 测试了派生盘入库，但没有覆盖这些盘的自动结算；`tests/test_phase4_daily_v2.py:270,340` 仍主要覆盖九类真实盘。

当前逻辑只有 `kind=total` 时取主客之和，其余取主客之差。单队角球、牌数、进球均可能错用差值。

| 输入 | 正确指标/结果 | 当前指标/结果 |
| --- | --- | --- |
| 主角 6、客角 4；主队大 5.5 | 6，全赢 +1 | 2，全输 −1 |
| 主角 6、客角 4；客队大 3.5 | 4，全赢 +1 | 2，全输 −1 |

**整改：** 用 `Contract(kind, metric, period, target_team, side, line, ruleset_id)` 统一提取结算变量：总盘 H+A，让盘 H−A，主队总数 H，客队总数 A。`over/under` 只表示下注方向，不能代替目标队。结算读取冻结的执行合同，不读后来被覆盖的预测行。

**存量处理：** 先冻结原账本快照；对全部 `team_total` 决策按历史执行合同重算，生成差异表。若原执行线已被覆盖，标记“无法还原”，不能用今天盘口代填。修订结算追加 revision，保留旧值和原因，不能静默更新历史战绩。

**验收：** 20 类市场 × 双方向 × 整数/半档/四分之一档各自合法可行的结算状态，外加无结果、取消/腰斩/改判。必须用主客明显不等的案例覆盖单队盘，避免偶然数值相等掩盖 bug。

### P0-03｜同日重跑会覆盖决策，但旧结算仍然挂在上面

**等级：A+B。影响：历史预测不可追溯、账户收益可能对应错误合同。**

**位置：**

- `model/pipelines/predict_daily.py:814,815,877,885`：把模型包 `run_id` 当预测运行 ID；decision ID 只有销售日/role/比赛/pair/方向。
- `code/app/predictions.py:53,61`：forecast/quote ID 构造。
- `code/app/predictions.py:200,213`：三个表都 `INSERT OR REPLACE`。
- `code/app/predictions.py:274,303`：已结算记录默认跳过。

**复现：** 大 2.5 @0.80、总进球 3，先结算 +1 unit/+0.80 pnl；同 ID 重录大 3.5 @0.90 后，决策已是新盘口，结算仍为 +1/+0.80。现合同应是 −1。历史只剩一个 forecast 版本。

另外，同一次运行内的“单场最多一单”不约束同销售日多次运行。方向、市场或时段变更后，历史已有风险敞口是否重复累加，当前没有完整账户层语义。

**整改：**

1. 分开 `model_build_id`、`prediction_run_id`、`recommendation_id`、`decision_id`、`quote_id`、`order_id/fill_id`。
2. 预测运行 ID 绑定 as-of、输入快照、模型包、策略版本。完全相同请求使用同一幂等键；输入变化生成新版本。
3. Forecast、Quote、Decision 一旦被发布/引用，只追加不可变版本。更新推荐用 `supersedes_id` 或状态事件；已成交不能被“撤销推荐”抹去。
4. Settlement 绑定不可变 fill/合同和规则版本；赛果更正追加结算修订。
5. 账户层读取已成交、已接受未成交、未结算暴露后再控制单场限额。参考单和正式单是同一经济账本中的不同预算，不是各限一次。
6. SQLite 启用真实 FK 约束、短事务及明确冲突行为。报价可以被多条预测引用，不应通过覆盖 Quote.forecast_id 悄悄改变血缘。

**验收：** 同输入重跑不新增经济头寸；新快照重跑留下旧版本；相反方向/换市场必须显式确认净风险；结算后改预测不能改变既有合同；并发重跑不重复成交。

### P0-04｜推算盘仍可进入“真实报价”和“正式出单”账本

**等级：B。影响：把理论收益误写成可实现/已实现收益。**

**位置：** `model/pipelines/predict_daily.py:619,633` 允许派生池参与选单；`model/pipelines/predict_daily.py:834,842` 对所有报价写死 `pool_tag="real_main"`；`model/pipelines/predict_daily.py:889,894` 使用候选理论线和水位写 official_pick/exec 字段。`code/app/predictions.py:72,76` 报价表只接受两个真实池枚举。`model/features/v2_prematch.py:967,974` 对理论候选也写 `bookmaker=Bet365`、可能用 as-of 代替缺失报价时间。

日报展示可以标“推算盘”，但底层 Quote 和 PnL 仍可能把它视为真实成交条件。`code/core/settlement.py:39,44` 自己也明确区分理论盘。

**整改：**

- `source_type` 至少分 `observed_main`、`observed_alt`、`synthetic`；`signal_reference_quote` 与 `execution_quote` 分开。
- 推导盘口允许用于研究、排序或辅助训练；只有真实平台在当时确实提供相同市场/目标队/方向/线/规则/水位，且报价仍有效，才能升级成可执行建议。
- 收益分三账：理论敏感度、真实报价纸面策略、实际成交账户。第三类必须有 accepted/filled 记录，不能用 `official_pick` 代替成交。
- 人工核价 CSV 的字段要通过明确导入/确认流程进入冻结执行合同；不能在 CSV 手填后，监控仍按模型理论水位结算。
- 单队角/牌常见 0.5 步长与离线 0.25 步长不一致时，应对真实新线重估分布、EV 和历史标签；不能把邻线当原线执行。

**近期决策建议：** 建立 9 类真实直出盘口的独立研究基线；按当前观察名单，正式真盘基线为 8 类。派生盘暂列研究/待核价，不因“NB 求解成功”获得真实报价资格。是否保留派生训练辅助，按第 4 节独立验证，不应与能否真实下注捆绑。

**验收：** 无真实 quote receipt 的 synthetic 候选永不产生 filled PnL；市场、目标队、方向、盘口线、赔率制式、抓取时间、结算规则任一不匹配均拒绝执行。

### P0-05｜离线赛程把本场纳入“过去”，导致确定的 Train–Serve Skew

**等级：A。影响：当前源码的离线重建与线上生成，对仍在现役特征集中的 rest/games 采用不同含义；冻结生产模型是否已受影响，需核对其数据构建 commit、recipe hash 和构建时间。**

**位置：** `model/features/build_big5_v2.py:875,886` 使用 `bisect_right` 后把 `[:split]` 当历史；`model/features/v2_prematch.py:705,715` 使用 `bisect_left` 取过去、`bisect_right` 取未来，两者不一致。

同一球队赛程为本场前 10 天、前 5 天、本场：离线得到 `rest=0, games7=2, games14=3`；在线得到 `rest=5, games7=1, games14=2`。这不是数据量问题，而是本场边界定义错误。

**整改：** 同一个 `schedule_features(team, kickoff, decision_as_of, schedule_snapshot)` 函数同时服务离线和在线。过去场次严格 `< kickoff` 且按 as-of 当时已知；未来赛事严格 `> kickoff`，同时剔除当前 fixture 的别名/重排重复。历史赛程回放须考虑当时已知的改期版本，不能把后来改期后的日程当成当时先验。

**验收：** 对全部目标场次输出离线/在线列级差异；本场永远不进入历史；同刻重复赛程、取消/推迟、杯赛、队名别名均覆盖。修正后必须重建数据和模型，不能只修在线而继续用错误训练分布。

### P0-06｜“NB 修复已完成”尚未贯穿离线构表与线上推理

**等级：B。这是代码接线问题，和求解器本身是否合理是两个问题。**

**位置：**

- 新的联合反解入口已实现于 `model/features/water_lines.py:251,342`。
- 离线 `model/features/build_big5_v2.py:1472,1491` 仍用 `0.5*(total_eff ± handicap_eff)` 当角/牌均值。
- 在线 `model/features/v2_prematch.py:92,110` 仍用相同拆半法。
- 旧实验 `model/experiments/run_v30_early_dewater.py:285,315` 仍保留旧派生链。
- 独立 V3.1 实验在 `model/experiments/run_v31_derived_nb_fix.py:229,248` 调用新求解器，但 `model/experiments/run_v31_derived_nb_fix.py:389,394` 在新报价求不出时又回退到旧盘口和水位。

因此，提问单中的“已修复”应理解为新求解函数和独立验证已存在，不能推断生产底表及实盘生成器都已使用它。即便 V3.1 的一部分行完成新求解，静默回退也会把新旧口径混在同一数据版本中。

**整改：** 抽出唯一 `derive_market_contracts(snapshot, pricing_spec)`，离线、在线和实验共用。求解失败输出 typed reason，并剔除该派生候选；如需保留旧口径对照，另建 `legacy_pricing` 研究组，不得混进 `nb_fix` 正式数据。产物记录 solver version、r、去水法、截断支持集、残差及实际使用的 fallback 类型。

**验收：** 给同一真实总盘/让盘快照，三个入口输出相同 derived contract；每行都能证明其来源；失败行不以旧值冒充修复成功。然后重新构表、OOF、标尺和模型，冻结新的 recipe，而不是把旧模型直接接到新线。

### P0-07｜19:00 重定价仍有依赖不闭合，等价检查还会漏掉 NaN 变化

**等级：A+B。影响：修复验收可能误报通过，早盘模型仍使用旧线相关输入。**

**位置与问题：**

1. `model/experiments/run_v30_early_dewater.py:337,338,406,423` 的 `tgt_unit_history` 是可选参数；`model/experiments/run_v30_early_dewater.py:537` 和 `model/experiments/run_v30_early_dewater.py:756` 的实际调用没有提供，故 `tgt_unit_mean` 仍沿用旧目标线的历史值。
2. `model/experiments/run_v30_early_dewater.py:382,387` 用 `old_mean/old_sharpe` 反推标准差；旧均值、旧 Sharpe 为零时退回常数 1.5，无法恢复真实历史波动。应直接保存/重算足够统计量，不能从有损派生值反演。
3. `model/experiments/run_v31_derived_nb_fix.py:768,842` 新建了历史序列，但仍按 kickoff 截断；它按可取得赛果组织历史，和原构表“哪些市场有历史报价才入队”的样本集合是否完全相同，也需要逐键核对。总盘双队历史还涉及交锋去重、最近 15 条的排序及截断口径，不能以函数名字相似假定等价。
4. `model/experiments/run_v31_derived_nb_fix.py:522,541` 只比较双方都 finite 的交集。原 `line=2.5`、重放 `line=NaN`，实际返回差异 `0.0`，已复现。
5. `model/experiments/run_v31_derived_nb_fix.py:986` 把 `1e-8` 作为“E0”阈值；`tests/test_v2_engine_e0_mem.py:82` 允许 `1e-12`。这都是容差验收，不能称逐位相等。

**整改：** 为每列登记实际依赖，不按 `tgt_` 等前缀猜。改线后必须重算所有依赖列、盘型结构、结算标签和相关历史指标；用于训练时，`unit/y_win/y_unb/y_push/outcome` 必须来自同一个最终合同。重定价器仅负责价格依赖，时点重建仍由 P0-01 的回放器负责。

**等价验收应先比较：** canonical keys、行数、顺序、列集合、dtype、NaN/±inf 掩码、字符串/类别标签，然后才比较数值。E0 使用同环境下逐位/严格数组一致与决策一致；E1 明示容差，同时记录阈值附近翻转数。正确性修复本来就会改值，应建立新正确基准，不能为了 E0 去保留旧 bug。

### P0-08｜缓存身份和多文件提交允许“旧数据/旧模型伪装新实验”

**等级：A+B；部分事故需覆盖、并发、中断或输入修订才触发。**

| 层级 | 位置 | 确认的问题 |
| --- | --- | --- |
| 特征 generation | `model/features/v2_loaders.py:280,318`；`model/features/build_big5_v2.py:233,253` | 指纹没有完整特征源码/算子版本，修代码后可直接返回旧 Parquet |
| 逐场输入签名 | `model/features/v2_loaders.py:336,406` | 漏掉实际消费的 Pitch raw 和 5Dollar source_raw 事件内容；仅改这些 payload 的反例中签名完全不变 |
| 实验模型缓存 | `model/experiments/run_v31_derived_nb_fix.py:699,706` | 只要 variant/season/month 路径存在就反序列化，无本次数据/spec/代码/协议身份比对 |
| 实验窗口断点 | `model/experiments/run_v30_early_dewater.py:903,913` | 签名主要是数据文件元信息与脚本自身；不能涵盖导入的 solver、features、config 变化及全部实验语义 |
| RawOOF 提交 | `model/core/raw_oof_store.py:191,211` | valid、cal、metadata 分别原子替换，整体不原子；读端不核 generation/hash/键集合 |

**RawOOF 故障反例：** A 代 valid/cal 都为 1；写 B 代时先把 valid 改为 2，随后中断。读回得到 metadata=A、valid=2、cal=1，未拒绝。零训练重放由此可能把新预测与旧标尺拼在一起。

**整改：**

1. 把身份拆清楚：`source_snapshot_hash`、`feature_recipe_hash`、`pricing_spec_hash`、`training_universe_hash`、`model_recipe_hash`、`split_protocol_hash`、`policy_hash`、`runtime_lock_hash`。
2. 数值节点键只包含其真实依赖；策略改阈值只失效决策结果，不应失效模型拟合。反过来，改特征或训练池必须失效相应模型。
3. 正式产物写不可变 `generation/`，全部文件、候选键和身份哈希校验后，最后原子切换一个 `CURRENT`/完成清单。读端只接收完整代。
4. 数据追加和语义版本分别管理。当前 `model/features/v2_loaders.py:288,302` 把 fixtures 全表 COUNT/MAX 纳入参考指纹，新增比赛可能导致全量重建；不能用更粗指纹同时承担安全和增量效率。
5. 旧缓存先隔离、清单化再重建。保留正式证据与原模型保险箱，不要把“清缓存”做成清除审计历史。

**验收：** 改任一真实依赖都命中恰当失效范围；重复运行相同语义可复用；新增未来赛程不重算无关历史；每一个写入阶段故障注入均只能读到完整旧代、完整新代或明确失败。

### P0-09｜Windows 共享缓存锁用 `os.kill(pid, 0)` 探活，会终止进程

**等级：B，官方平台语义确认。条件性 P0：共享缓存实际启用并发生超过 300 秒的锁争用；若现役全绕过则列为启用前 P1 必修。**

**位置：** `model/core/cache_store.py:359,384`，关键 `model/core/cache_store.py:366,375`。

在 POSIX 上 signal 0 可用来探活；Python 官方文档明确，Windows 上除 `CTRL_C_EVENT/CTRL_BREAK_EVENT` 外，其他 `sig` 通过 `TerminateProcess` 终止目标，0 也不例外，退出码还可能是 0。该代码可能杀掉仍正常训练的锁持有者，却继续把它标为 alive。[外部资料 R1]

当前 V3.1 专用多进程实验显式 `disk_cache=None`（`model/experiments/run_v31_derived_nb_fix.py:719`），因此不要把此风险说成所有现行实验都必然触发。没有在本次环境执行任何 Windows 杀进程试验。

**整改：** 用操作系统释放的进程锁/文件锁，或 Windows 的只读进程状态 API；若使用 PID，再核创建时间防 PID 重用。增加有界等待、正常退出/中断恢复与完整完成标记。不要用“进程退出码 0”单独证明训练已完成。

**验收：** 在隔离 Windows 测试进程中，持锁超过 300 秒仍存活；自然退出后可恢复；同 PID 不同创建时间不能误判；并发和断电恢复不产生混代结果。

### P0-Q1｜需要核实：全局 κ 是否使用了参考季赛果标定

**等级：C，优先核查，不作为已证实收益污染。**

**位置：** `model/features/water_lines.py:20,34` 注释明确写 2022-23 至 2026-27 五季 7,619 场标定，定义涉及 `actual-line`；`model/features/water_lines.py:154,156` 用这些常量计算有效盘口。

若注释准确，部分未来赛果统计已进入全局特征常量，后续仅按时间切 scaler/模型不能消除它。若注释过期，则需要真实标定来源证明。这里也不能夸大：联合求解器中 κ 主要影响初始化，充分收敛到同一解时未必改变最终参数；有效线及近似定价链是更直接的影响路径。

**请补：** 标定脚本、fixture ID、最晚可用时间、是否消费赛果、参数文件 hash、部署时版本。若确有跨窗信息，改成热身期冻结参数或逐窗因果估计，重新比较固定 κ/滚动 κ；不要在已打开 2026-27 上选择最漂亮的方案。

---

## 3. P1：修正方向语义、统计评价和部署接口

### P1-01｜单队目标身份没有贯穿特征与 zpen

**等级：A+B，特征损失大小需实测。**

**先保留已经正确的部分：** `model/features/build_big5_v2.py:1243,1253`、`model/features/v2_prematch.py:914,924` 的物理 ev11/SOS 已按 home/away 选目标队，不应全部推翻。

**仍需改的部分：**

- `model/features/build_big5_v2.py:1264,1269`、`model/features/v2_prematch.py:935,939,1012,1037` 对非 hcap 多数通用状态统一使用双方同号；xG、赛程、FIFA、教练/连续性变成双方和；主客排名差和裁判主队偏置又没有统一转成目标队视角。
- 双方和可以是有用的共享背景，但不能与目标队水平、对手水平、目标相对优势混在同一不明语义列里。
- `model/core/postprocess.py:46,62` 的半全场 peer key 缺 `target_team`，把主队大、客队大都当同一个 over 对照。构造中每队 FT/H1 完全一致的 +2/−2 信号，正 2 被减至 1.4，已复现。

**设计：** 先得到 `S_home/S_away`，投影器明确生成 target/opponent/shared/relative 四类状态，按场景少量选用；`target_team_id` 进入配对、zpen、解释、报价和结算的统一合同。市场角色通过结构字段表达，不依赖中文市场名解析。

**验收：** 主客互换等变性；切换目标队影响 target 列但不影响共享列；添加另一队单队盘不改变本队 zpen；全部反对称特征有清晰交换规则。

### P1-02｜日报“精确消融解释”至少有三层错误

**等级：A。位置：`model/pipelines/predict_daily.py:652,683`。**

1. `model/pipelines/predict_daily.py:677` 的 `.iloc[row_array, col_array] = 0` 是行列笛卡尔积选择，不是逐元素配对。两列各自消融的构造本应只改各自副本一列，实际全部四行两列都清零。
2. `model/pipelines/predict_daily.py:654,662` 只保留展示 pair，丢掉 zpen 所需同场另一时段 peer。无需改变任何水位特征，原 1.7 分即可变 2.0，伪造 `water_delta=-0.3`。
3. `model/pipelines/predict_daily.py:673,678` 只隔离 pair_id，没有隔离 match_id。不同消融副本会通过 zpen 交叉聚合；应各为 1.7/1.4 的场景可都变 1.55。

**整改：** 每个实验副本保留目标比赛完整候选上下文；显式 `scenario_id` 纳入所有分组键；在 NumPy 同质特征矩阵中逐元素赋值，或按列逐副本赋值；最后才抽展示行。先用单独循环重推作为正确基准，再做批量化。

消融差值只说明对这种置中操作的模型敏感性，不自动等于因果贡献。未修前应停用错误的百分比和“精确”理由，原始排序分数与报价事实仍可展示。

**验收：** zero-ablation 必须完全复现原分数；批量和逐个实验一致；不同场景、不同比赛互不串扰；水位消融不得改变 peer 机会集。

### P1-03｜评估统计量与报告含义不一致

**等级：A+B。**

| 问题 | 精确位置 | 反例/边界 | 修复 |
| --- | --- | --- | --- |
| 通用回撤按评分顺序累加 | `model/core/evaluation.py:476,480,536,562` | 时序 `[-1,+1,-1,+1]` 的 DD=1u，策略入口得到 2u；其他排序可低估 | 统一按真实结算时间计算；只有 kickoff 时明确叫赛事时点代理，同刻聚合 |
| 等权 block 均值不等于下注 ROI | `model/core/evaluation.py:568,584` | 一周 1 单 +1，另一周 100 单各 −.1：函数 +.45，逐注 −.0891089 | 整块重抽后重算总 pnl/总 stake，保留机会周和未下注周 |
| candidate 交集差恒为零 | `model/core/evaluation.py:646,655` | 同一输入表一列 unit，两模型只改变 score；唯一且同合同候选在交集中的 unit 必然相同 | 交集用于合同核验；模型比较用共同机会集上的策略收益/损失差 |
| 随机挑盘检验不能证明经济 alpha | `model/core/evaluation.py:166,243` | 随机基线若不匹配赔率、走盘、市场和可下注机会，显著命中率不等于正收益能力 | 同水位/市场/日期机会集的条件基线与真实成本下的收益检验 |

每次报告必须并列：未加仓位的五态命中统计、纯 unit 选择曲线、`stake×unit` 风险曲线、`stake×real_payoff` 金额曲线。明确 ROI 分母是成交 stake，空单不算一注；周均单量的分母保留所有可服务销售周，不应只取出现选单的周。

多策略比较还要记录模型×训练池×门槛×水位×执行方式的全部尝试数量。多次择优之后的单次 p 值不再具有原始解释；可使用内层历史选参、外层滚动评价和整块置信区间。[外部资料 R4]

### P1-04｜现役 1.8/1.6 两档政策没有进入同一套实验回放

**等级：B。位置：** `model/registry/deployments/active.json:16,20`；`code/core/picks_common.py:226,228`；`model/experiments/run_v30_live_ab.py:32,124,135`。

当前生产是 1.8/1.6；扫描的二档只有 1.7/1.6 和 1.8/1.5。固定 1.8 漏掉参考半仓单；固定 1.6 把全部参考单记全仓；1.8/1.5 又额外买入生产不买的 1.5–1.6 区间。它们都不能替代整套现役策略的收益和回撤。

抽出 `PolicyConfig`，同时包含门槛、仓位、单场约束、观察市场、报价条件、销售日、版本与 hash。研究与日推调用同一 `select_decisions`。相同 score/candidates 下，两入口必须产生完全相同的合同、决策和 stake 集合。

### P1-05｜真实替代线与配对输入需要强合同

**等级：A。**

- `model/core/pools.py:102,110`：`require_quote_meta=True` 在所有来源列缺失时仍放行。严格模式应先验证 required columns，再验证值。
- `model/core/pools.py:119,131`：改 `exec_line/exec_hk` 后，缺 `alt_unit` 会保留旧标签。大 2.5、总进球 3 改为大 3.5 后，函数仍给 +1，已复现。当前生产默认 orig_main；这是替代线研究/跨庄执行启用前的阻断。
- `model/core/antisym.py:21,27,49,55`：快路径只看相邻 pair_id 相同，不检查全组恰好两行且方向互补。四条同 ID 的结果随行序改变；合法双边两行输入不受该反例影响。
- `model/core/pools.py:191` 和 `model/core/prob_distribution.py:118` 对 away handicap 的 line 分别采用选中侧线与主队线。各自可有约定，但必须转换为同一明确 API，不能共用无语义的 `line` 参数。

**验收：** 候选键包含 match/metric/period/target/side/line/quote_as_of；每个双边 pair 恰好两条，属于同一基础盘口、同一报价快照的一对互补合同；相同 candidate ID 不可指向不同合同。让球两边的选中侧线可互为相反数，不能要求两个方向的 Contract 全字段相同。缺失的单侧特征不能静默填 0 伪造优势；线变化后所有历史结算标签统一重算。

### P1-06｜事件质量和裁判来源会把“缺失”伪装成可信观测

**等级：A+B；真实覆盖损失比例需要数据库。**

1. **不完整事件流成为真实零值。** `model/features/v2_loaders.py:163,239` 对非空事件列表最终给 `has_ev11=1`。实际构造官方比分 2:1、角球 8:6，而事件仅一张黄牌时，双方进球/角球指标全部为 0，仍标有覆盖。
2. **补时及时间类型。** `model/features/v2_loaders.py:187,195,210,215` 默认红牌边界为 90，忽略更晚事件，且只接受数值分钟。无红牌的第 93 分钟进球被丢弃已复现；字符串 `"90+3"/"10"` 是否大量存在需实库统计。
3. **两黄红归并粒度。** `code/core/settlement.py:171,185` 用同队同分钟黄/红估计两黄红。不同球员同分钟、重复事件、不同分钟编码会误计。需要显式 second_yellow/player_id/event_id，而不是长期把时间碰撞当事实。
4. **Pitch JSON 信封不一致。** `code/core/pitch_data.py:207,209` 保存 `{"raw": payload}`；`model/features/context_align.py:285,298` 只认顶层或 data.referee；`model/features/match_spine.py:435,439` 也没解 raw。裸 data 能读出的裁判，按采集器真实保存结构就变空，已复现。
5. **未来赛前裁判的来源仍需核实。** `model/features/v2_schedule_reader.py:245` 来自历史 match CSV，`model/features/v2_prematch.py:479,481` upcoming 的外源 ID 置空。要确认未开赛比赛的裁判任命如何进入线上，而不是仅证明历史完赛裁判覆盖高。

**整改：** 来源 adapter 统一出 `CanonicalEvent/CanonicalFixture`；为 goal/corner/card 分别给覆盖质量、有效暴露时长、样本数。部分事件流与官方总数冲突时保留未知或有定义的降级值，不写成高置信零。先导出 source×season×event_type×minute_type×completeness 的覆盖矩阵，再决定修订范围。

### P1-07｜live 模型与线上特征尚未闭环

**等级：B；当前 early 正式轨不因这 11 列缺失直接失败。**

`model/core/feature_sets.py:201,203` 定义 live=45+11；离线 `model/features/build_big5_v2.py:893,941,1415,1417` 有新增列；线上 `model/features/v2_prematch.py:408,416,944,1047` 接收 track 却没有生成这 11 列。正常日报在 `model/pipelines/predict_daily.py:596,599` 会明确拒绝缺列，不能说它必然静默填零；其他直接 serving 路径则需核对输入契约。

首发门禁也不能靠展示字符串：`model/features/v2_prematch.py:242,250` 只排除几个回退名称；`model/features/v2_schedule_reader.py:131,159,228,236` 的“预测名单/仅阵型/未命中球员 ID”可以都包装成快照字符串，从而通过粗门禁。

**整改：** 明确 `lineup_status=confirmed/predicted/formation_only/missing`，两队官方首发人数、唯一 ID、公布时刻和质量都进入数据合同。缺数据时切到独立校准的 early 模型并标降级，不能假装 live。11 项算子抽成离线/在线共用后，才能启用临场轨或声称两阶段流程完成。

### P1-08｜训练、标尺、通用 CLI 和服务时间门禁不统一

**等级：A+B。**

- **训练池分叉：** `model/pipelines/train.py:28,35,55,57` 筛 all_20；`model/pipelines/backtest.py:47,59,65` 直接训练全表，可能额外包含 BTTS。构造 3 行在前者剩 2 行，后者仍 3 行。当前专用实验未必走该错路，需区分。
- **默认 CLI 失效：** V30 `default_pool=all_20`，但 `model/core/pools.py:36,76` 不支持；`model/pipelines/backtest.py:73,76`、`model/pipelines/predict.py:38,51` 可报“未知候选池”。应修到同一合同，或撤下已失效入口。
- **内部标尺没有 purge：** `model/core/v2_engine.py:836,842,861,876,927,940`、`model/core/execution_plan.py:86,91` 以周桶切 head/tail，未检查 150 分钟成熟。构造 head 末场只早 30 分钟仍进入训练。它是标尺时间合同问题，不自动等于外层验证已泄漏。
- **服务只核 kickoff：** `model/core/serving.py:181,203` 允许训练末场 10:00Z、目标 12:00Z、决策 11:00Z，尽管标签按 150 分钟需 12:30Z 才可用。正常训练截止远早于决策时不触发，但后续自动高频重训会放大风险。
- **标尺可回退当前批次：** `model/pipelines/train.py:141,144,155,162` 允许无 ref_scales 保存正式格式；`model/core/raw_oof_store.py:39,47` 缺标尺/缺某 key 使用 valid 本批标准差。生产应要求完整固定标尺，调试包标 nondeployable。是否另有包外 registry 门禁，需要补源码确认。

**统一要求：** 训练集 keys/hash、标签 available_at、校准截止、feature recipe、完整标尺、实际环境与 package hash 都进入 ModelManifest。相同比赛的完整上下文，单独预测或与其他比赛拼批，结果必须一致；同一 spec/cutoff/dataset 在 train/backtest/专用实验入口使用同一训练行及顺序。

### P1-09｜健康检查、模型年龄与核价状态存在“看起来通过”的空档

**等级：B；相关额外包外防线待核实。**

1. `code/app/check_freshness.py:247,250,352,354,401,413,428,429` 接受 `max_model_age_days` 但没有执行模型年龄检查。dataset mtime 新不代表训练信息新。
2. `model/pipelines/monitor_v2.py:265,277` 的 `--check` 不带 `--shadow` 时主要核模型 ID，即可返回 ok；不能把它当包完整性、特征时效、成交/结算闭环的全部证明。
3. `model/pipelines/predict_daily.py:561,579` 读取本地快照；`--fetch-oddspapi` 在 `model/pipelines/predict_daily.py:704,708` 补的是入选场跨庄报价，不等于刷新主模型 Bet365 输入。必须确认调用前的采集流程。
4. `model/features/v2_prematch.py:184,207,214` 默认接受最长 36 小时赔率；缺时间不拒绝，未来于 as-of、早于 kickoff 的 quote 也可过直接 API，已复现。正常 schedule loader 另有过滤，故这是统一契约缺失。
5. `model/pipelines/predict_daily.py:130,145,172,183` 读取跨庄表不检查报价时间，“已核价”主要由数值非空决定。应区分“有历史报价”“本次已刷新”“可接受/过期/已成交”。
6. `model/pipelines/monitor_v2.py:191,208` 的回滚函数只替换 prod 身份，未整体迁移 packages/policy；当前 rollback_target 为空。将来启用回滚须原子切换完整部署快照，而不是只改模型名。

**整改：** 分层 health：数据依赖、报价可执行、模型契约、策略参数、账本完整性、资金可用性，各自给原因码。策略级新鲜度以 `train_data_end` 等明确字段计算；报价 TTL 用真实采集/报价时间，按市场和执行 SLA 决定，不能用空字段替成 now。销售日按 Asia/Shanghai 12:00 边界，而非随意用 UTC 日期聚合账户风险。

### P1-10｜状态回放和试运行入口还有收尾缺口

**等级：B，逐项区分触发范围。**

- `model/features/build_big5_v2.py:693,696` 已修离线教练状态延迟更新；但线上 `model/features/v2_prematch.py:381,382` 只加教练比赛计数，没有同步教练 ID，后续 `model/features/v2_prematch.py:661,663` 连续性可能仍读旧身份。发生于 checkpoint 尾部 pending 包含换帅后比赛。
- 离线 `model/features/build_big5_v2.py:713,732` 有跨季归档；在线从上季 checkpoint 服务新赛季首场的 rollover 需补同一逻辑，实际是否触发依日常构建流程。
- `model/experiments/run_v31_derived_nb_fix.py:1067,1078` 的 today 比较导入不存在的 `build_v2_prematch_features`、`_load_daily_candidates`；真实入口分别是 `build_v2_prematch_rows` 与当前 schedule/discover 路径。该命令当前不能作为上线 dry-run 证据。
- `code/app/cleanup_runtime.py:122,150` 查 `.joblib + .json`，`model/core/cache_store.py:277,291` 生成 `.joblib + .manifest.json`；当该 Store 位于 v2_nodes 时，容量设 0 仍无清理候选，已复现。统一缓存对象枚举接口，保留正式 runs 和活跃租约。
- `model/core/feature_catalog.py:51,188,195` 的 active 与盘口依赖靠旧集/前缀推断，不能指导自动重定价。文档从算子真实依赖注册表生成。

---

## 4. P1：数学与建模升级的近期路线

### 4.1 先回答“真盘还是派生盘”：执行与训练分开决策

**建议：执行端以有真实可验证报价的盘口为硬边界；研究主基线先用 9 类真盘，派生盘作为训练辅助是否保留，单独实验决定。** 不能依据旧 all_20 优胜报告直接删除或永久保留派生训练，也不能把“盲买恢复负抽水”当成价格已经正确。

旧比较同时改变了训练池、特征列、价格算法、候选覆盖、门槛和单量；例如 `research/experiments/EXP-V30-upgrade-verify/summary.md:23,32,47,50` 的若干组不是单变量实验。由此推断“派生盘提供正则化、全面压制过拟合”仍缺隔离证据。

**最小可判定实验矩阵：**

| 组 | 训练输入 | 测试执行机会集 | 目的 |
| --- | --- | --- | --- |
| A | 真实 9 类盘口 | 同一批真实 9 类报价；另报政策允许的 8 类 | 最干净基线 |
| B | A + 单队进球派生辅助 | 与 A 完全相同 | 测泊松辅助任务的净贡献 |
| C | A + 已修复角/牌派生辅助 | 与 A 完全相同 | 测 NB 辅助是否增加真盘泛化 |
| 权重因子 | A/B/C 各自再跑比赛级归一权重，与原行权重组成 3×2 六格 | 与 A 完全相同 | 区分辅助任务效应与同场重复加权效应 |

全部组固定：数据可用时点、特征集、模型族、训练 cutoff、真实测试合同、watchlist、报价过滤、单场规则。计算预算不足时，至少让真盘 A 与预先选定的一个辅助组同时跑两种权重，形成四格；辅助组只能在内层历史选择，不能先看外层结果再挑胜者。先比较同场同量 Top-K 排序，再在内层历史窗口校准阈值和仓位，外层评价经济结果。对各组只有自己能覆盖的场次单独报覆盖和选择偏差，不把缺盘删除后的“共同交集”冒充全部服务机会。

只有真实派生对应报价到位后，才另外做执行池扩容实验：固定模型、在真实新合约上估值和结算。它回答“多买这些合约是否改善组合”，不再与“训练辅助是否有效”混为一个问题。

### 4.2 同场展开不是新增独立样本：训练权重回到比赛单位

当前一场可展开多个市场、两个方向，再进入多个视图。样本行数上升不等于有效比赛数上升；报价覆盖多的比赛会被重复赋权，市场缺失模式还可能隐含赛季/来源/联赛选择。

可用以下权重作为 E2 挑战者：

\[
w_{m,k,s}=w^{time}_m\,\frac{a_{m,k}}{2\sum_{j\in K_m}a_{m,j}},\qquad s\in\{+,-\}.
\]

每场总权重为 `w_time`，其中 `a` 表示预先定义的市场可靠性/辅助任务预算，不使用验证结果反向调权。先试等权 `a=1`；派生辅助任务的总预算单独固定，避免一个比赛因为合成出更多行而支配训练。

**落地位置：** `model/core/v2_engine.py:215,240,655,711` 的样本准备、权重和小组尺度；树的 `min_child_samples/min_child_weight` 在 `model/core/v2_engine.py:335,407` 也受行数/权重影响。只改 sample_weight 而不核正则尺度、叶子门槛和 ratio，会引入另一组不透明变化。

训练权重全局乘常数可能改变某些模型的有效正则强度，因此记录归一方式并保持正则定义可比。多视图融合的重复消费者是另一层权重，不应误删后重新均分。

### 4.3 五态合同下，EV 应怎样定义

设港水为 \(h\)，五种结果概率为 \(p_{FW},p_{HW},p_P,p_{HL},p_{FL}\)。每下注 1 单位的净收益为：

\[
R=(h,\;h/2,\;0,\;-1/2,\;-1).
\]

定义：

\[
W=p_{FW}+\tfrac12p_{HW},\qquad L=p_{FL}+\tfrac12p_{HL}.
\]

则：

\[
EV(h)=hW-L-c,\qquad h_{BE}=\frac{L+c}{W}\quad(W>0),
\]

其中 c 为与该成交相关的可计量成本；若无成本可取 0。预测不败概率是 \(p_{FW}+p_{HW}+p_P\)，不能直接代入二元 EV 公式。

由真实五态概率定义的公平有效份额为：

\[
q=\frac{W}{W+L},\qquad EV+c=(W+L)\big[(h+1)q-1\big].
\]

当前比例去水使用归一化倒数欧赔 `q_hat=(1/d_A)/(1/d_A+1/d_B)` 估计 q；它依赖比例分配抽水的假设，不保证等于真实 q。上式 EV 恒等式对由五态概率定义的 q 成立。这里 q **不是**简单的“任何赢盘/剔除整注走盘”事件胜率；半赢、半输的半注暴露必须进入。整数线不可能有半赢半输；半数线无走盘和半赢半输；四分之一线只允许其几何结构对应的半态。概率模型应施加结构零和总和为 1 的约束。

### 4.4 真实 EV 不反对称：这是当前架构的实质边界

对同一互补盘口两侧，收益质量互换，但报价可以不同。以下暂不计额外成本；计入后两侧 EV 之和还要减去 `c_A+c_B`：

\[
EV_A=h_AW-L,\qquad EV_B=h_BL-W,
\]

\[
EV_A+EV_B=(h_A-1)W+(h_B-1)L.
\]

其和一般不为 0；两边同时负 EV 是抽水市场的正常结果。把 EV/W/L 模型硬塞进 `add_dual`，会抹掉对两边共同不利的成本，或者强迫本不应互补的输出互补。

**建议分两部分：**

- odd 方向头：表达相对强弱，可保留当前反对称排序优势。
- even 上下文头：表达走盘结构、分散度、缺失质量、联赛/时期、价格不确定性，或用于调制 odd 头。

最后由真实合同和报价计算五态概率/EV。双边相同的 mask 在差分后恒零，并不表示数据质量没有预测价值；它应进入对称上下文或与方向信号交互。

### 4.5 避免“校准后掉单”的落地顺序

1. 修好时间和合同后，保留排序器，先给所有历史 OOF 行附上 `score, market, line_type, q_market, available_at`。
2. 只用过去 OOF 训练小型共享/分层校准器，不在基模型训练内样本上校准；验证标签成熟后才进入下一窗校准。[外部资料 R2]
3. 先试两条简单路线：市场 logit 的残差校准；或按盘口结构预测合法五态。优先少参数、跨市场部分共享，不给每个联赛×市场×线型单独拟合高自由度曲线。
4. 单列排序性能和校准性能：同量 Top-K 不败/收益、概率可靠性、Brier/log loss、按有效样本量分层的误差。Brier/log loss 同时受区分度和不确定性影响，不宜用一个跨池统一数值门槛机械淘汰校准器。[外部资料 R2]
5. 先把概率层当报价解释/最低可接水位工具，保持原排序；再比较“原排序+EV下界门禁”和“EV主排序”。两者服务目标不同，不能只看注数减少就判坏。
6. 新的门槛只在内层 Dev 窗口选择，外层冻结评价；已打开的 2026-27 不再调参。之后新发生的销售日形成真正前瞻段。

**量化判据：** 同一真实机会集、同等下注数或同等风险预算下，报告 Δ不败率、Δ去走胜率、Δ真实 pnl/ROI、DD、空仓率、覆盖率与置信区间。用户的准度优先目标可以保留，但应增加可执行性和不为负的经济预期底线，避免低赔/高走盘率机械刷命中。

### 4.6 NB 修好拆半后，仍有多大残余偏置？

**从附件不能估计实际平均偏差；可以证明它尚未被唯一识别。** 两条主盘价格约束，只能在固定分散度、独立性和去水法的假设下识别两个均值。若同时允许 \(\mu_H,\mu_A,r_H,r_A,\rho\) 改变，约束不足。

基于实际求解器的构造敏感度：总牌 4.5、欧赔 1.90/1.90；让牌 0、欧赔 2.10/1.70；只改变 r 并重新求解：

| r | 主队均值 | 主队理论线 | 主队大港水 |
| ---: | ---: | ---: | ---: |
| 2 | 2.3401 | 1.75 | 0.845 |
| 5 | 2.2616 | 2.00 | 0.938 |
| 10 | 2.2382 | 2.00 | 0.883 |
| 100 | 2.2185 | 2.00 | 0.826 |

都能满足输入的两个方程，单队盘却仍差 0.25 档或约 0.1 水位。这是构造敏感度，不是实测真实市场误差。

另一个确定问题：`model/features/water_lines.py:314,325` 卡牌/半场角 solver 截到 18；`model/features/water_lines.py:348,355` 前向 pricer 截到 25，两者各自归一化。`r=5, μ=8` 时，截掉尾质量分别约 2.683%/0.253%；到更大均值更明显。反解和前向应共用同一分布支持集，按尾概率误差预算选网格/使用可靠 CDF，记录边界、残差和 Jacobian 条件数。

**验证设计：** 对同场同时间的真实总盘、让盘、多个单队/替代线报价，拟合 r/相关性/去水法并做跨时间验证；同时用训练窗内真实计数检验分布尾部与协方差。比较的是实际单队报价误差、校准、可成交 EV，不只是盲买是否回到负值。数据不足时报告价格区间和拒绝区域，比输出三位小数的假精确水位更诚实。

---

## 5. P1：代码清理与单一特征真源

### 5.1 应该重构的核心边界

当前 `model/features/build_big5_v2.py` 1,583 行、`model/features/v2_prematch.py` 1,047 行。问题不只是长度，而是同一历史状态、主客投影、赛程边界、派生盘口和结算公式重复出现；修一份很容易漏另一份。目标应是让离线/在线成为薄适配器，公式只有一个实现。

建议的新模块是设计提案，以下文件名尚未在附件实现：

| 目标模块 | 主要对象/函数 | 职责与不变量 | 从哪里迁移 |
| --- | --- | --- | --- |
| `domain/contracts.py` | MatchId、Contract、Quote、ModelManifest、PolicyConfig | 明确 metric/period/target/side/line/ruleset/as-of；真实与合成来源不能混淆 | pools、predictions、daily、feature spec 的重复约定 |
| `data/adapters.py` | normalize_fixture、normalize_event、normalize_quote | 只处理外源信封、单位、身份、时间与质量；下游不再猜 raw/data | pitch_data、v2_loaders、match_spine、context_align |
| `features/state.py` | RollingState、apply_event、advance_to、advance_season | 事件按 available_at 恰好更新一次；可重放、可修订 | builder 的 flush/state 更新、prematch 的 restore/update |
| `features/operators.py` | schedule_features、team_state、referee_state、lineup_features | 同一快照给同一值；显式输入/输出/缺失/时间依赖 | builder 与 prematch 两套公式 |
| `features/project.py` | project_candidate | 唯一处理总盘/让盘/单队/BTTS 语义，返回声明的 odd/even 列 | 两处 emit/rows_out 投影 |
| `pricing/contracts.py` | derive_contracts、settle_contract、expected_payoff | 统一价格与结算；solver/pricer 同分布；标签一次派生 | water_lines、settlement、pools 及实验重定价 |
| `training/runner.py` | prepare_universe、purged_windows、fit_window | 统一训练行、时间隔离、模型/标尺/OOF | train、backtest、三个专用 runner |
| `model/fit_nodes.py` | fit_family、predict_raw | 数值拟合与预测，不承担日推策略/解释/历史 CLI | v2_engine |
| `model/ensemble.py` | fixed_scale、zpen、blend | 固定尺度、完整 peer 身份、明确权重 | v2_engine、postprocess、raw_oof_store |
| `artifacts/store.py` | commit_generation、load_verified | 内容身份、原子发布、租约、回收 | cache_store、RawOOF、实验路径缓存 |
| `execution/ledger.py` | record_signal、accept_quote、record_fill、settle_revision | 幂等、不可变版本、真实执行与资金敞口 | predictions、daily、核价 CSV |
| `pipelines/daily.py` | orchestrate_daily | 选快照→调算子→模型→政策→记录；不写业务公式 | predict_daily |

新结构的关键调用形态：

```python
# 设计接口，不是现有可直接执行命令。
snapshot = source.read_snapshot(match_id, decision_as_of)
state = state_store.restore_before(decision_as_of, feature_recipe)
state.advance_to(decision_as_of, available_events)
match_features = compute_match_state(state, snapshot, feature_plan)
candidates = project_candidates(match_features, snapshot.quotes, contract_spec)
scores = predictor.predict(candidates, manifest=validated_manifest)
decisions = select_decisions(candidates, scores, policy, current_exposure)
ledger.append_decisions(decisions, prediction_run_id)
```

离线回放循环调用同一接口，在线对少量目标调用同一接口。未来赛程是当时已知的先验，历史赛果是已成熟的观测；二者可以同时存在，但必须通过不同依赖定义进入。

### 5.2 哪些可以直接清理，哪些必须保留兼容

| 对象 | 具体位置 | 建议动作 | 必须满足的条件 |
| --- | --- | --- | --- |
| 被覆盖的旧发现/阵容实现 | `model/pipelines/predict_daily.py:209,486`，`model/pipelines/predict_daily.py:490` 重新绑定函数 | 移除失活函数体；保留必要公开名称的薄转发 | `rg` 查调用者、完整包补齐后做入口 smoke |
| 三份实验的重复协议 | `model/experiments/run_v30_early_dewater.py`、`model/experiments/run_v30_live_ab.py`、`model/experiments/run_v31_derived_nb_fix.py` | 统一窗口/池/政策/指标/缓存/报告，实验只给配置和变换 | 先冻结各旧实验原始证据，迁移后逐键对照 |
| native 树分支 | `model/core/v2_engine.py:337,353,361,375,384,402,729,742` | 当前生产锁 sklearn 时移到研究后端 | 不是删除仍需复现的历史实现；不暗改训练 API |
| 老 V1 配方与 legacy 执行 | `model/configs/__init__.py:71,121`；`model/core/v2_engine.py:1014,1032` | 移版本档案/测试参考，不进生产导入链 | 登记旧 ID 生命周期；实际需要的回滚包可加载 |
| BTTS 独立研究头 | `model/core/v2_engine.py:1121,1159` | 移研究区、单独 universe/评价协议 | 不混入正式 all_20 的默认训练池 |
| 旧包重签工具 | `model/core/serving.py:119,127` | 移离线迁移工具 | 正式服务不隐式替旧包改身份 |
| 已退役特征 | feature_sets 的 V30 排除项 | 从生产 dependency plan 删除无用读取/计算 | 历史模型/实验的复现入口保留版本实现 |
| `_WeightedRidge` 旧路径 | `model/core/v2_engine.py:62,90`；`model/core/serving.py:59,60,95` | 拆分时保留导入别名或重打包 | joblib 序列化引用旧模块路径，直接删会加载失败 |
| 证据、原始 OOF、内容身份 | cache/raw_oof/runs | 保留并简化接口，修事务与身份 | 不为减少行数删除可追溯性 |

**不要一刀切的三件事：**

1. 不按 V1/V2 名字删除模块。当前 V3 配方仍实际复用 v2_engine/v2_prematch。
2. 不凭“特征差分为零”直接宣称删除属于 E0。Nyström 的 gamma 和树抽列会受维数影响。
3. 不把分布挑战者旧成绩差当作整个范式无效；其实现还有明确数学问题，见第 7 节。

代码减少 40%–60% 可以作为**生产业务公式与热路径**的目标；不能在未补齐 registry/调用图时承诺整个仓库减少同样比例。应计量生产可执行代码、重复公式数、导入边数和测试覆盖，而不是删除历史报告制造漂亮行数。

### 5.3 最值得建立的合同/属性验证

这些测试直接针对已复现缺陷，不是照着实现重复断言：

1. **未来信息不变性：** 改 as-of 后信息不改变旧预测。
2. **离线/在线一致：** 同输入快照输出同一特征、缺失位置和候选键。
3. **主客/目标身份等变：** 交换主客后，指标按声明规则变换。
4. **盘口依赖闭包：** 改某个 quote，仅且全部重算其依赖列；目标标签跟最终合同一致。
5. **增量=全量：** 新增、更正、删除、赛季切换、换帅 pending 重放均一致。
6. **配对完整性：** 同一基础盘口/报价快照恰好两条互补合同；明确选中侧线与主队线的转换；行序不改变结果。
7. **批次不变性：** 完整比赛单独/拼批推理相同；解释场景互不影响。
8. **账本不变性：** 预测重跑不改已成交合同；结算修订有历史。
9. **缓存故障完整性：** 任一阶段崩溃或并发都不产生可读混代。
10. **研究/生产政策一致：** 同候选/score 选出相同 stake/contract/decision。

---

## 6. P1：E0 / E1 / E2 提速与内存方案

### 6.1 先把“35 窗 3–5 分钟、峰值 <3 GiB、日推 <2 秒”定义清楚

这些是验收目标，附件不足以证明一定达成。应分别记录：

| 场景 | 定义 | 合理的计时范围 |
| --- | --- | --- |
| 冷重训 | 所有必要模型/变换缓存未命中，完成 35 窗真实拟合 | 读数、特征/矩阵准备、各族拟合、标尺再训、预测、OOF 完整提交 |
| 热拟合复用 | 已有合法内容寻址拟合资产 | 键校验、读盘、预测和重新融合 |
| RawOOF 策略重放 | 模型参数不变、只改允许的融合/政策 | 0 次 fit；需要时从 cal raw 重算融合尺度 |
| 常驻日推 | 行情已到本地、模型常驻、状态已增量推进 | 10 场特征/模型/政策/轻量记录的 P50/P95/P99 |
| 冷启动日推 | 新进程和模型首次加载 | 模型验证/加载、状态恢复、完整推理 |
| 端到端日推 | 包含网络报价、解释、文件导出 | 单列，不可用本地推理时间冒充 |

内存同时报告进程树的总峰值和每 worker 峰值；Windows 记录 private bytes/working set 等实际口径，不只报父进程 RSS。共享映射页如何计费要声明，避免“每进程都小于 3G”而总量超过限制。

现役 6 视图×6 族×分组×seeds×主/标尺训练，不能简化成 35 次 fit。真正加速要先统计 unique fit nodes 和各阶段 CPU 时间；重复组可以复用，独立随机模型仍要计算。

### 6.2 三级等价边界

| 级别 | 允许改变 | 验收 |
| --- | --- | --- |
| E0 | 只减少重复工作、复用完全相同数组/节点、缩短对象生命周期 | 同数值环境下原始输出、标尺、最终分数、排序、选单、结算逐位/严格一致；NaN/类别/顺序也一致 |
| E1 | 改浮点顺序、分块 Gram、dtype/BLAS 等数值近似 | 误差落在事前容差内，且选单/仓位/结算一致；报告 max/p99 误差及排序变化。若有实质决策变化，转 E2 评价，不仅报翻转数量就称无损 |
| E2 | 删特征/模型/seed、减少频率、改变校准/目标/权重 | 新 OOF、重新校准政策、独立效果与风险评价 |

修 bug 是语义修复，单独变更版本。不要要求修后的模型与错误基线 E0，也不要把修复引起的成绩变化算成提速收益。

### 6.3 高价值 E0 候选，按投入产出排序

| 顺序 | 改造与位置 | 如何做 | 为什么仍需验证 |
| ---: | --- | --- | --- |
| 1 | 窄列加载：`model/pipelines/train.py:55`；`model/core/v2_engine.py:578,623` | 只读实际特征、标签、时间、pair/group列；展示元数据另存 | 保留原 dtype、行序、缺失与分组键 |
| 2 | 分组保存整数索引：`model/core/v2_engine.py:619,667` | `groupby.indices` + 一份只读矩阵，避免 list(groupby) 持有大量宽表副本 | 不改变组顺序和行选择；不要每 view 复制大 tuple |
| 3 | 每组一次内容哈希：`model/core/v2_engine.py:680,689`；`model/core/node_identity.py:58,63` | X_tr/X_s/标签/权重各算一次摘要，family key 组合摘要 | 真实依赖不能漏；不同算法实际消费不同数组 |
| 4 | 重用 pairdiff：`model/core/v2_engine.py:226,424` | 配对不被分组拆开时，先按原 float64 顺序求差，再按原位置转 dtype | 提前 float32 或重排减法是 E1；缺对侧必须先拒绝 |
| 5 | 精确预测节点去重：`model/core/v2_engine.py:512,537` | 同模型节点+同输入身份只 predict 一次 | 融合仍保留各消费者原权重和次数 |
| 6 | 固定标尺免算批次标准差：`model/core/postprocess.py:27,41` | 完整 grp_sd_map 直接索引；缺键正式报错 | 不能把缺标尺的调试行为带进生产 |
| 7 | 减少重复序列化：`model/core/cache_store.py:273,328` | 一次序列化得到长度/hash；节点分片，减少大量小文件 | 仍保留校验、故障恢复及缓存身份 |
| 8 | 日推状态增量：`model/features/v2_prematch.py:431,564` | 预先维护裁判/联赛/球队状态；只回放新增成熟事件 | 必须先解决 as-of 回放和历史修订一致性 |
| 9 | 按真实特征依赖读数据：`model/features/v2_prematch.py:547,571` | early 不做已剔除伤停列或仅 live 需要的全球员 join | 不是删模型输入，先证明没有依赖 |
| 10 | 模型常驻与不可变版本加载：`model/core/serving.py:146,163` | 包切换时验证一次并持有；请求只读固定 generation | 不可对会覆盖的路径永久缓存 hash |

上述是 E0 **候选**。最终只有真实同环境验收通过才能叫 E0，不能凭“数学上相同”直接宣布。

### 6.4 已经优化的工作，不要再重复算功劳

- `model/core/v2_engine.py:73,90,305,312` 已复用 Ridge Gram 求多组 alpha。
- `model/core/node_identity.py:13,14,48,63` 已对确定性家族跨 seed 复用身份。
- `model/core/v2_engine.py:726,782,826,834` 已释放组矩阵和主训练工作集。
- `model/core/raw_oof_store.py:218,287` 已具备零训练重放基础，只是需要补齐身份/事务。

### 6.5 3 GiB 的真正压力：Nyström 临时矩阵和并发重叠

`model/core/v2_engine.py:249,261` 最多 240 维 Nyström；`model/core/v2_engine.py:73,80` 又形成 float64 的 x64、中心化 xc 和加权乘积。约 300,000×240 的一个 float64 矩阵为：

\[
300000\times240\times8 / 2^{30}\approx0.536\text{ GiB}.
\]

三份约 1.61 GiB，float32 映射另约 0.268 GiB；尚未计宽 DataFrame、树、索引、Python 对象和子进程。`model/core/v2_engine.py:191,211` 的 BT 软标签还复制矩阵，`model/core/v2_engine.py:754,758` 可与这些任务并行。这里是数量级估算，不是实测峰值。

**E0 优先：** 减少无用副本、及时释放、禁止大内存任务重叠；worker 只传只读矩阵路径+索引，Windows spawn 不反复 pickle 全宽表。  
**E1 备选：** 分块累计 Gram/加权统计、改矩阵乘法顺序、降低精度，分别验证误差和阈值翻转。按 `docs/模型评估与实验规范.md:37`，还必须验证决策一致；有选单/仓位/结算变化时转入 E2 效果与风险评价。  
**E2 备选：** 降 Nyström 维数或去该族、减少 seed/视图、改标尺方法，必须完整效果研究。

删恒零列也会改变 `gamma=0.15/n_features`（`model/core/v2_engine.py:255,260`）和树的 `colsample_bytree=.65`（`model/core/v2_engine.py:355,357,377,379`），不是天然 E0。删除重复视图后直接重新平均也会改融合权重。

### 6.6 并发必须由一个总预算管理

`model/core/resource_scheduler.py:35,53` 是预算协商，不是进程树硬上限；`model/core/v2_engine.py:754,768` 线性池与树池的 RAM 管理不同；外层多个窗口又可能各自领取完整预算。简单把 outer_workers 和 inner_threads 都调大，会造成超订阅和内存峰值。

建议一个全局任务调度器给 CPU/RAM token；大 Nyström/BT 任务限制同时数，小树或轻量组再填空。入口在导入数值库前设线程，运行时核实 BLAS 实际线程；`model/core/v2_engine.py:16,17` 的 setdefault 不能覆盖已有高线程环境。

`model/core/execution_plan.py:39,40,64,76,98,99` 本身会准备矩阵、变换、hash，甚至读缓存对象。不要每个窗口先完整“计划”一遍、再正式重新算一遍；计划要么纯元数据，要么产物直接复用。

### 6.7 最先跑的 E2 精简实验

只预注册少量可解释候选，避免一轮暴扫几十个组合：

1. 当前全六族冻结基线。
2. 一个线性方向头 + 一种浅树头。
3. 当前配方去 Nyström。
4. 固定模型结构，用过去 OOF 标尺替换每窗 80% head 再训。

第 4 项有潜在大收益：减少重复拟合；但标尺时变性、阈值稳定性都变了，属于 E2。必须让校准仅来自过去已成熟 OOF，在同机会集上重验。

**性能验收流程：** 在目标 Windows 先测最早/中间/最近三个代表窗，分别记 prepare/hash/各族 fit/ref_scales/predict/IO 和进程树内存；选 1/2/4 worker 中满足总内存约束的配置；再跑完整 35 窗并出冷/热两个报告。未测前不能承诺 3–5 分钟；如果 CPU 工作量下界已经超过目标，则明确需要 E2 或更改预算，而不是将热重放成绩写成冷训成绩。

---

## 7. P2：分布模型、收盘特权信息与组合风控

### 7.1 先修分布挑战者，再判断分布范式

当前 `model/core/prob_distribution.py` 是非生产挑战者，存在以下明确实现问题：

- `model/core/prob_distribution.py:32,38` 的 Dixon–Coles 低比分修正对 rho 的符号处理错误，并交换 `tau(0,1)`/`tau(1,0)` 中的主客均值。
- `model/core/prob_distribution.py:175,180,188` 即使 is_handicap=True，仍把主客进球矩阵投影成 H+A，再做让盘结算；正确投影应为 H−A。
- `model/core/prob_distribution.py:182,188` 的角/牌仅 aggregate NB，同样没有完整主客差分布。
- `model/core/prob_distribution.py:82,83,184,186` 又把盘口线按比例混进均值，重现“盘口中心当均值”的概念错误。
- `model/core/prob_distribution.py:105,108` 将非法盘口步长静默 round，与正式结算器明确拒绝不一致。

正确 Dixon–Coles 四格修正为：[外部资料 R5]

\[
\tau(0,0)=1-\lambda_H\lambda_A\rho,\quad
\tau(0,1)=1+\lambda_H\rho,
\]

\[
\tau(1,0)=1+\lambda_A\rho,\quad
\tau(1,1)=1-\rho.
\]

必须约束各格非负；不能任意 clip 后再归一化掩盖非法参数。构造 `λH=2, λA=.5, ρ=−.1`，当前实现归一化前总质量为 1.018469，归一化后边缘均值偏为 1.987911/.484888，已复现。

旧 EXP-P5-04 runner 没在附件中，不能确定它实际喂入哪些市场；因此既不能说旧失败完全由这些错误造成，也不能据其失败宣判分布建模无效。

### 7.2 从比赛联合分布到所有合同，而非每个盘口各拟一套概率

一个可逐步验证的结构：

1. 进球先建 H/A 联合计数分布，处理低比分相关；总盘投影 H+A，让盘 H−A，单队盘取对应边缘，BTTS 用双方非零事件。
2. 角/牌引入部分共享的节奏/裁判随机效应，让总量与主客分配分开。简单共享 Gamma 节奏可以表达正相关；若需要负相关或状态依赖，必须由数据支持，不预设所有市场相关方向相同。
3. 半场/全场使用 H1 与 H2 增量构造，保证全场计数不少于半场、总和一致，避免独立拟两个盘后靠 zpen 修矛盾。
4. r/相关性以联赛×赛季×市场的层级收缩估计，稀疏层回退共享先验；不要为每个小切片拟合自由参数。
5. 模型输出价格不确定区间。真实执行报价进入后再算收益分布；合成报价仅作为参考和诊断。

**验收：** 非负、概率和为 1、尾质量预算、主客交换等变、跨盘口单调性、半全场一致性、互补结算质量一致性；然后再看时间外推 log loss/可靠性和真实策略表现。结构自洽是必要条件，不是盈利保证。

### 7.3 收盘盘口可以做训练期特权信息，但必须彻底隔离推理

这个方向值得做，但应在完整真实 19:00 数据集通过 P0 验收后开始。蒸馏与特权信息方法允许训练阶段使用更丰富表示，再训练只见部署输入的 student；这里的迁移设计仍是项目研究提案，不是文献已验证本项目收益。[外部资料 R3]

设 `X19` 是完整 19:00 可见特征，`Zclose` 是之后才观察到的收盘信息，`Y` 是最终结果/合法五态标签。

**路线 A：辅助目标，优先级更高。**

\[
\mathcal L=\mathcal L_{outcome}(f(X_{19}),Y)
+\lambda\mathcal L_{move}(g(X_{19}),Z_{close}-Z_{19}).
\]

这里必须共享能影响结果预测的参数，例如 \(f=h_Y\circ e_\theta\)、\(g=h_M\circ e_\theta\)，使用共享编码器和两个输出头。若 f、g 完全独立，辅助损失对 f 的参数没有梯度，就不是辅助学习。若改用独立的市场移动预测器，则只把其因果 OOF 预测接入 student，并在部署提供同口径预测，不能把真实未来移动作为 student 输入。

student 只输入 X19。辅助目标可用标准化盘口中心变化或同一合同上的市场公平份额变化；盘口线改变时，不能直接拿不同合同的两笔欧赔相减。需要定义同一 metric/period/target/line 下的可比量，并记录报价缺失与插值不确定性。

**路线 B：教师蒸馏。**

\[
\mathcal L=(1-\alpha)\mathcal L_{outcome}(p_S(X_{19}),Y)
+\alpha T^2 KL(p_T^{OOF}(X_{19},Z_{close};T)\;||\;p_S(X_{19};T)).
\]

教师和学生的五态目标必须固定为同一份 19:00 合同，包括 metric/period/target/side/line/ruleset。Closing 只作为教师的特权输入，不能把收盘盘口的五态概率直接教给早盘另一条线的学生。两者共用合法状态 mask，仅在共同合法状态上归一化和计算 KL；必要的数值平滑也只在合法状态内进行。

教师 soft labels 用历史内部时间 OOF 生成；student 不见 closing 列。教师只能用该训练截止之前已成熟的历史训练，不能用整个五季拟教师后再给早期折产生“OOF”标签。T、α、λ 只在内层 Dev 定义，按同一组外层窗口比较。

**必须同时跑的对照：** 无辅助的 X19 基线、真实 closing 辅助、打乱/置空 closing 的安慰剂、轻量市场移动预测。安慰剂和外层评价有助于识别“只是多拟了一个模型”或后见选择，但有限样本不能保证排除它们。对照需使用相同外层窗口、相近模型与调参预算，并报告配对差异的不确定性区间。

**上线硬验收：** 删除所有 closing 数据列及源文件后，student 推理完全不变；任意改变未来 closing，当前预测不变；模型包输入 schema 明确拒绝 privileged 列。CLV 可作为诊断，但不自动等于正 EV，尤其在规则、盘口线和流动性不同时。

### 7.4 从“1u/0.5u”走向可解释的资金预算

先明确：**1u 应是一笔预先设定的风险预算单位，不是账户本金的 100%。** 现有分档可以保留为产品展示，但账户预算另层计算。

五态单注 Kelly：

\[
f^*=\arg\max_{0\le f\le f_{max}}\sum_k p_k\log(1+fR_k^{net}),
\qquad R^{net}_k=R_k-c_k,
\quad R=(h,h/2,0,-1/2,-1).
\]

其中 \(c_k\) 为按本金计的状态成本；须对所有 \(p_k>0\) 满足 \(1+fR_k^{net}>0\)。EV 中的期望成本与这里的 \(\sum p_kc_k\) 保持一致，不能净 EV 筛选却按毛收益决定仓位。

在小 f 的二阶局部展开下，\(f_{quad}=\operatorname{clip}(E[R^{net}]/E[(R^{net})^2],0,f_{max})\)，二阶矩为零时取零，并继续满足上述可行域。分母是二阶矩，不是随意拿胜率或 score 做比例。真实部署还要应对概率估计误差，采用保守概率集合/EV 下界，再做分数缩放和绝对暴露上限。

固定概率与成本下的赔率敏感度是：

\[
\frac{\partial EV}{\partial h}=W.
\]

给定当前固定概率、按本金计的期望成本 c 和要求的最小 edge e，每笔最低可接受港水：

\[
h_{min}=\frac{L+c+e}{W}\quad(W>0).
\]

上述偏导不是通常意义的无量纲“弹性”。如果赔率还影响模型概率，或成本随赔率改变，总导数还有相应变化项；重估后须重算 h_min。这比把 0.76 当通用盈利线有明确含义；0.76 仍可作为产品/流动性过滤，但不能保证各合同盈利。报价变化时重新估值并重新校验盘口线，不能在原信号高分的理由下无条件追价。

**近期资金层最小实现：** 可用现金、接受但未成交订单、已成交未结算暴露、冻结资金、已实现 PnL 分账；先执行单场/同队/同市场族/同销售日总暴露约束，再讨论最优组合。没有账户和真实成交历史，本报告不凭代码替你定“应该下注本金的几成”。

### 7.5 同日相关性、回撤与两阶段推荐状态

当同日多注存在相关情景 \(R_s\)，可研究：

\[
\max_{f_i\ge0}\sum_s\pi_s\log\left(1+\sum_i f_iR^{net}_{si}\right)
\]

对所有 \(\pi_s>0\) 必须满足 \(1+\sum_i f_iR^{net}_{si}>0\)，并限制总未结算暴露、单场、同队、同联赛、同市场族、同开球时段及报价来源集中度。只有一场限一单，并不能消除“多个牌盘共同暴露于裁判/联赛风格”“同队不同时间重复风险”或“同一信号源系统性出错”。

开始可用少量分组预算和情景压力测试，等真实成交样本积累后，再研究收缩协方差/鲁棒优化。复杂 CVaR/混合整数优化不应抢在账本和概率校准之前。

回撤降仓反映风险偏好，不自动提高预测能力。连亏后减仓、定期重置、阈值停机都需要用因果规则回放，不能事后在最深回撤前选一个漂亮开关。风险约束 Kelly 的理论保证依赖收益分布等假设，原文包含 IID 重复收益设定；不能把分数 Kelly 或回撤阈值直接宣传为保证本项目最大回撤。[外部资料 R6]

**建议把停机分三类：**

- 数据/执行故障：未来数据、过期报价、非法合同、账本不一致、资金不足，立即停止相关执行。
- 模型契约失效：输入 schema、模型版本、标尺或数据覆盖超范围，降级/影子，并保留原因。
- 统计表现变化：概率校准、CLV、错误率和实际回撤在预注册窗口持续异常，触发复核；避免把任何随机连亏都解释为模型失效。

两阶段状态机建议使用不可覆盖事件：`EARLY_DRAFT → CONFIRMED / DOWNGRADED / CANCELLED`；临场 `ADDED` 是独立事件。必须另存订单/成交状态：推荐 CANCELLED 不能取消已经发生的 filled 风险；后续结算仍按真实已成交合同。上线前先补 P1-07 的 live 特征与确认首发合同。

### 7.6 仍值得保留的低优先级疑点

| 对象 | 路径与行号 | 风险/核查方式 |
| --- | --- | --- |
| deep 状态更新 | `model/features/deep_features.py:89,165,191` | 缺统一成熟时间；同名队作为 key、重复行/交叠时点需验证；当前非生产 |
| deep 防守符号 | `model/features/deep_features.py:116,117,169,172` | 预测用 attack−opponent_def，更新期望却用 1.2+opponent_def；统一状态方程后再实验 |
| deep 特征投影 | `model/features/deep_features.py:195,201` | 同一 match 值复制双边会被 pairdiff 抵消；若有额外正确投影需补 runner 核实 |
| 最近 5 次观测不是最近 5 场 | `model/features/multi_season_state.py:225,227` | 跳过缺失后 deque 的时间跨度变长；未来复用时记录 age/n_eff |
| 跨季先验跳变 | `model/features/multi_season_state.py:313` | n<4 做收缩、n=4 突然全信本季；可试连续 shrinkage，属 E2 |
| 外源比赛匹配歧义 | `model/features/match_spine.py:106,125,154,174` | ±1日同距候选取第一个；已有重复链接过滤，但防线外应返回 ambiguous |
| 旧 dict ctx | `model/core/v2_engine.py:172,188,477,492,1065,1077` | 可绕过 ExecutionContext 身份验证；是否跨窗复用需调用方确认 |
| 配方并不完全不可变 | `model/configs/__init__.py:10,40`；`model/core/v2_engine.py:912` | frozen dataclass 内 dict 可变；zip 长度不符静默截断；补构造验证 |
| 并发清单写入 | `model/core/cache_store.py:139,150` | 读改写无跨进程互斥，可能丢记录；改主进程单写或不可变记录 |
| 环境身份不完整 | `model/core/cache_store.py:60,73`；`model/core/serving.py:100,110` | SciPy/BLAS/线程/特征实现未全部进入运行兼容核验 |
| 置换重要性 | `model/core/explainability.py:118,135` | 只按 block 长度匹配，市场结构不同可能错位；不能直接据此删特征 |

---

## 8. 分批实施顺序、验收标准与必须补充的信息

### 8.1 建议拆成六个可审查工作包

不要把账本修复、特征改值、缓存加速、删模型和阈值重选混进同一个版本。否则即使最后收益上升，也无法知道来源；收益下降时更无法可靠定位。

| 顺序 | 交付物 | 本批必须通过的验收 | 暂不纳入本批 |
| --- | --- | --- | --- |
| 0：保全证据与确认部署 | 原 SQLite/数据集/模型包/active.json/策略/环境锁的只读快照、hash、运行血缘；现役真实代码和包的对应表 | 历史运行可定位到其输入、模型、策略及结算合同；明确哪些历史行已不可恢复 | 不覆盖原收益，不把未知补成“正确” |
| 1：合同与账本 | 统一 Contract、单队结算、不可变预测/报价/成交、幂等键、真实/合成来源门禁、替代线重结算 | P0-02/03/04 反例全部修复；同请求重跑不重复经济头寸；缺执行报价不进入实盘收益账 | 不调整选单阈值来掩盖结算后收益变化 |
| 2：时间与特征真源 | as-of 状态机、成熟事件、检查点、公共算子、赛程修复、目标队投影、NB 主链统一、数据质量状态 | 改未来信息不改过去预测；相同快照离线/在线相同；新缓存无法读取旧语义结果 | 不把语义变更作为 E0 优化 |
| 3：重建研究基线 | 真实 19:00 数据版本、同政策 OOF、纯 unit 与真实港水 PnL 双口径、时间正确的回撤/置信区间 | 原样回放现役 1.8/1.6 政策；所有决策能追到真实合同；先报告旧结论哪些保留、哪些失效 | 不用已打开参考季继续选超参 |
| 4：精简和提速 | 单一 fit/predict 路径、内容寻址节点、RawOOF 事务提交、窄表/索引复用、常驻增量推理 | E0/E1/E2 分开报告；目标机冷/热/日推和进程树内存独立计量；兼容包可回滚 | 不同时删一半特征和模型再声称严格等价 |
| 5：概率与风险升级 | 五态概率/EV 旁路、训练权重实验、分布挑战者、closing 辅助、资金暴露管理 | 过去 OOF 校准、固定外层评价、成交后账户对账、预先设定的上线/退回规则 | 不承诺某模型或仓位公式保证盈利 |

其中，Windows 锁修复与缓存多文件事务属于工作包 1/2 的基础设施阻断，可以提前独立落地。其验收不能以“日常路径暂时未触发”替代故障注入。

**数据修复的回填顺序：** 原始来源/可用时间 → 比赛身份与事件质量 → 状态与上下文 → 市场合同/特征/标签 → OOF/标尺 → 模型包 → 策略回放 → 收益/监控报告。下游只读已发布数据版本，不在读取时顺便改变上游。历史账本修订另走追加 revision，不能与研究数据回填混成一次全表覆盖。

### 8.2 每次合并和上线的明确门槛

**代码/研究合并门槛：**

- 变更声明：属于正确性修复、E0、E1 还是 E2；列出改变的合同/特征/标签/样本和需要失效的资产。
- 对应反例修复，并保留会在旧版失败、在新版通过的验证；至少覆盖合法边界、缺失输入和无序/重复输入。
- 数据与模型记录 schema、代码、配置、时间边界、依赖包、输入及产物 hash。模型构建 ID 与日推运行 ID 分离。
- 迁移兼容有明确终止条件。旧 joblib 类路径、历史报告重现和未迁移数据库不能靠 `try/except` 默默“最佳努力”继续。
- 发布结果附可审计差异：候选增减、无效原因、特征缺失、分数变化、选单变化、仓位变化、结算变化。只给最终 ROI 不足以评审。

**正式执行门槛：**

- quote 的来源、observed_at、盘口线、目标队、结算规则与决策一致；过期/未来/缺失报价均有明确拒绝原因。
- 模型、标尺和特征版本匹配，训练使用信息的最晚 available_at 不晚于决策时点；年龄检查实际生效。
- 单场限额同时考虑历史未结算成交和待成交订单；重复运行、重新选边、重新报价不会绕过限额。
- 资金充足、订单状态明确、成交价和拒单可追踪；paper 信号无法被误计为 filled。
- 回滚包已验证可加载，回滚同时切换模型/特征 schema/标尺/策略的兼容组合；不能只改 active.json 里的一个 ID。
- 监控分别报告数据就绪、模型就绪、报价就绪、策略就绪、账本一致。单个绿色 `ok` 不代表五项都通过。

上线样本量、最低有效报价覆盖、允许模型年龄、最大报价年龄、资金暴露和回撤预算，需要结合真实使用场景确定。应在下一段前瞻数据开始前写进配置；本报告不在缺少账户/成交数据时给出貌似精确的仓位百分比或收益门槛。

### 8.3 我需要你确认的具体问题

这些是后续实施和结论升级所需材料，不影响本次已经确认的缺陷。可以分批提供；首选只读导出、去掉凭据和账户身份的样本，不需要 API 密钥。

| 编号 | 要确认什么 / 最有用的材料 | 为什么会改变结论 | 未确认前的处理 |
| --- | --- | --- | --- |
| Q01 | `DEFAULT_WATER_KAPPAS` 的标定脚本、样本 fixture ID、训练/可用时间、是否含 2026-27 赛果 | 决定 P0-Q1 是实质跨窗泄漏还是仅注释不清 | κ 版本列入待审；旧收益不升格为严格盲测证据 |
| Q02 | 当前生产模型包 hash、训练时间、训练特征快照和生成时代码版本 | 当前源码的赛程/NB 问题是否已进入冻结现役包，附件无法单独证明 | 区分“源码路径确定”与“现役历史受影响比例” |
| Q03 | 五季 19:00 tick 的实际字段：报价发布时间、抓取时间、修订时间、来源、比赛/市场/方向/线；缺失率与补抓覆盖 | 历史抓取时间不一定等于当时可见时间，补抓也不能重建缺失上下文 | 保留 observed/available 的未知标记；不得静默用 kickoff/as-of 填补 |
| Q04 | 派生单队角/牌在实际下注平台是否有同线真实报价？哪些有记录的 accepted/filled 证明？ | 决定派生池是否只是研究信号、纸面交易，还是可执行策略 | 理论盘不能进入实际成交 ROI |
| Q05 | 正式执行是否完全人工？手工改线/换庄/追价如何回写？历史 CSV 与数据库可否一一对应？ | 目前 CSV 核价与数据库执行合同可能脱节 | 对无法还原合同的历史收益单列，不补造执行价 |
| Q06 | 取消、腰斩、加时、红牌/两黄一红、球员/教练牌、角球更正的具体庄家 ruleset | 相同比赛统计不必然等于同一结算合同 | ruleset_id 缺失的市场暂不做跨庄收益比较 |
| Q07 | 事件流是否有 complete/final 标志、发布/修订时间、球员 ID、补时表示和覆盖期？ | 决定非空事件列表能否作为全场计数；决定黄红牌去重方案 | 官方总统计与逐事件差异暴露为质量状态，不把缺失计零 |
| Q08 | Pitch 裁判字段在真实库的 JSON 信封；未来赛程是否提供 referee/external ID；有无包外适配器？ | 源码已见 raw 封装不一致；真实损失比例及线上补偿未知 | 用真实脱敏样本做解析合同，统计解析成功率 |
| Q09 | 当前训练前是否另有修复赛程列、强制补 live 特征、补 target_team 的包外流程？ | 决定已见源码问题的运行触发范围 | 无证据时按附件主调用链处理，不假设隐藏步骤已经修复 |
| Q10 | “确认首发”的权威字段与发布时间；formation、预测首发和确认首发怎样区分？ | 影响是否能宣称 live 完整可用；字符串非空不足以证明确认 | 首发状态为 unknown 时保持 early 或 shadow |
| Q11 | 同日/同销售日是否会多次正式推单？旧推荐会否真实下注？重跑后如何撤单/对冲？ | 决定 P0-03 在真实资金敞口中的严重程度 | 按已接受/已成交累计风险，而不是只看当前一张选单表 |
| Q12 | 1.8/1.6 政策何时、在哪段数据上选定？2026-27 已用于多少次模型/阈值选择？ | 决定参考季还能承担何种验证角色；选择自由度需入账 | 已看过结果的区间作为参考，不叫新盲测 |
| Q13 | 目标 Windows 的 CPU、磁盘、Python/数值库版本、BLAS 线程、cold/warm 用时和各阶段 RSS/private bytes | 决定 3–5 分钟/<3 GiB/2 秒目标的真实瓶颈和可行范围 | 只给优化顺序与测量协议，不编加速倍数 |
| Q14 | 缓存是否共享、多进程/多终端并发情况、最长单节点拟合时间；有没有 Windows 异常进程退出日志？ | 决定 P0-09 是否实际触发、RawOOF 是否有跨进程竞争 | 修复探活与事务；不把未见日志当作没有风险 |
| Q15 | 账户可承受总亏损、单日/单场/未结算预算、最小注额、可成交限额、拒单/滑点/抽佣 | 决定仓位公式能否转换成真实执行约束 | 先保留现有显示分档和独立绝对限额，不外推本金比例 |
| Q16 | 是否允许保留 9 真盘研究基线、当前 8 正式真盘执行基线，并将派生辅助与执行资格分开？ | 影响迁移顺序，但不影响已确认数学/账本错误 | 先并列报告三种口径，不把研究池规模等同可执行机会 |
| Q17 | 当前真实调用的 registry、未随包提供的 runner/测试/部署脚本、完整依赖锁 | 决定兼容代码能否删除及变更是否全链路生效 | 缺文件作为审阅范围限制，不误报“源仓库根本不存在” |

Q01/Q02/Q03/Q04/Q05/Q11 是最先补齐的六项；它们直接决定旧收益如何解释、哪些历史资产必须重建。Q13 用于性能承诺，Q15 用于仓位，不应互相替代。

### 8.4 一份可以直接落实的下一轮研究协议

1. **冻结数据与机会集。** 以真实 19:00 和事件 available_at 构建版本化数据；保留所有符合服务条件的比赛，并报告缺盘/无预测/被门禁拒绝的原因。主评价机会集事先定义，不能事后只取成绩较好的可覆盖子集。
2. **重放现役。** 先用修复后的数据和结算，以现役完整 1.8/1.6、0.76、watchlist、单场规则跑一份审计基线。不要先重调阈值再把变化归因于修 bug。
3. **限定主要比较。** 先跑第 4.1 节真实/辅助训练池 × 两种权重的预注册对照；预算不足时选定四格。再在胜出前预定的路线中比较“历史收盘特征训练 → X19 推理”与“历史 X19 训练 → X19 推理”。两者外层推理输入与执行合同必须相同。
4. **嵌套时间训练。** 2022-23 为冷启动；2023-24/2024-25/2025-26 用固定外层滚动窗口。每窗全部特征、标尺、校准、超参只能由该窗开始前可用数据得到；head/tail 按 available_at 严格隔开。2026-27 已打开部分单列参考，之后新发生且尚未参与选择的销售日构成前瞻段。
5. **双层比较。** 首先按同场同量 Top-K 比排序，再按内层确定并冻结的执行政策比较净 PnL、总 stake、ROI、无下注机会和暴露。不能只提高阈值减少样本就宣布模型更强。
6. **并列报告项目北极星。** 不败率、去走胜率、纯 unit、港水净 PnL/ROI、各开发季结果、自然时间回撤、最长亏损期、出单量/覆盖率和市场/联赛分布。明确“去走胜率”对半赢/半输的定义，避免从字面猜测分母。
7. **统计单位与 estimand 一致。** 同场多候选不能当独立样本；按适合依赖结构的连续销售日/周 block 重抽，块内保留比赛和市场关联。每次重抽后重算总 PnL/总 stake；若要“每周等权平均”，另行命名。比较 A/B 应在同一机会集和同一块上比较两套策略的整体账户增量，不能仅比较同时选中的相同候选标签。
8. **登记选择过程。** 主比较、辅助比较、阈值和模型尝试数量入 ledger。PBO/多重检验诊断可以辅助识别策略选择风险，但不能补救时间泄漏或把已调过的参考季重新变成独立样本。[外部资料 R4]
9. **先影子、再前瞻。** 发布前先检查合同、报价、预测和结算链路；前瞻期固定协议，记录拒单、滑点、人工改线及无下注日。验证期长度和失败条件事先约定，不能赢几天就提前终止。

模型或策略达不到原阈值，不必立即优化到“看上去恢复历史收益”。首先解释修复差异，留下可信基线；只有新证据支持时，才升级性能和风险承诺。

---

## 9. 复现方法、覆盖清单与参考资料

### 9.1 交付内容与文件布局

本指导文档是完整主交付。配套证据包保留以下目录，解压到任意可写目录后可以直接运行脚本：

| 位置 | 内容 |
| --- | --- |
| `deliverables/euro_football_expert_audit_and_implementation_guide_2026-12-02.md` | 本完整指导文档 |
| `review_project/` | 附件全部 98 个原文件，内容未改；正文行号均相对这些文件 |
| `upload/euro_football_review_pack_2026-12-02.7z` | 原附件，供再次核验 |
| `audit_work/reproduce_execution_findings.py` | 单队盘结算、账本覆盖、解释消融、E0 NaN 漏检 |
| `audit_work/feature_counterexamples.py` | 赛程时差、19:00 状态泄漏、事件缺失、签名、裁判信封、preflight |
| `audit_work/engine_repro.py` | 训练池、解释批次、服务/标尺时间门禁、清理、RawOOF 混代 |
| `audit_work/pricing_math_repro.py` | zpen、回撤、报价门禁、替代线、配对、DC、NB 敏感性与统计量 |
| `audit_work/*repro*.json`、`feature_counterexamples.json` | 本次已运行结果；具体文件名见下表 |
| `audit_work/source_inventory.json`、`source_integrity.json` | 原件全清单、行数/字节数/SHA-256，与归档逐文件比较结果 |
| `audit_work/verify_source_integrity.py` | 使用 libarchive 逐项比对归档和解压文件的核验程序 |

这是一份审计与复现交付，不是已整改的生产补丁包。脚本会在 `audit_work/` 写出对应 JSON；不访问网络、不拟合生产模型、不修改原项目文件。

### 9.2 本次实际运行命令与边界

在证据包根目录运行：

```bash
python -B audit_work/reproduce_execution_findings.py
python -B audit_work/feature_counterexamples.py
python -B audit_work/engine_repro.py
python -B audit_work/pricing_math_repro.py
```

本次运行环境使用 NumPy 2.3.5、pandas 2.2.3，以及环境内已有的 SciPy/scikit-learn；具体环境版本另见证据包的 `audit_work/runtime_versions.json`。这些脚本需要相应 Python 数值依赖，但不需要下载完整生产数据库、LightGBM 或 XGBoost。它们通过 AST 提取、合成数据和受限替身隔离待验证的原逻辑，不能替代完整项目回归。

其中 RawOOF 复现因缺 PyArrow，用 pickle 替换 Parquet 编解码接口，保留原文件提交和读取控制流。`verify_source_integrity.py` 需要系统 libarchive，在本次 Linux 环境已成功；Windows 没有该库时，可以用正常 7z 工具解压并按 `source_inventory.json` 中的 SHA-256 比较，不必为了复现业务缺陷安装 libarchive。

全部四份复现均已再次运行，退出码均为 0；结果如下。下面的数字证明具体函数行为，不表示真实库中的事故发生频率。

| 输出文件 | 部分关键观测 |
| --- | --- |
| `execution_reproductions.json` | 单队角球主 6/客 4 都被算成 2；全赢变全输。结算后换 2.5→3.5，旧 +0.80 仍在。逐场景消融把整个 4×2 矩阵清零。2.5→NaN 等价检查报告差异 0 |
| `feature_counterexamples.json` | 离线/在线 rest=0/5、7日场次=2/1；19:00 安全 rank_diff=1，kickoff 回放=2；部分事件表却 has_ev11=1；未来 quote 可通过直接 preflight；raw 来源变化不改签名；保存信封中的裁判变空 |
| `engine_repro.json` | 训练池 2/3 行分歧；解释剔除同场 peer 后 score 1.7→2；拼接消融场景 1.7/1.4→1.55/1.55；训练标签未成熟仍可过服务门禁；RawOOF 元数据 A、valid B、cal A 可被读取 |
| `pricing_math_repro.json` | zpen 两目标混组把正确 +2 改成 +1.4；时间回撤 1 被报告成 2；缺来源严格模式仍放行；换线保留旧 unit；重复 pair 对行序敏感；DC 均值偏移；固定报价下 r 改变派生价；相同候选 paired test 恒为零；按周均值 +.45 与逐注均值 −.0891 不同 |

Windows `os.kill(pid, 0)` 风险来自源码调用与 Python 官方平台语义，**没有为验证它而主动终止任何进程**。本文的性能内存数字是矩阵字节量估算，**没有当成目标 Windows 的实测峰值**。没有真实历史 quote/成交日志，就不能将任何构造反例换算成“历史 ROI 应下降多少个百分点”。

### 9.3 阅读地图与覆盖边界

| 阅读层 | 主要材料 | 核查重点 |
| --- | --- | --- |
| 任务与系统状态 | 根目录 PROMPT、MANIFEST、HANDOFF、README、现行 ADR、运行/评价规范、active.json | 真正现役配方、销售日、时点、市场、数据权限和部署口径 |
| 数学与业务合同 | water_lines、settlement、pools、predictions、prob_distribution、postprocess | 去水、盘口分解、方向、单队目标、五态结算、实际价格 |
| 数据与特征主链 | loaders、match_spine、history_buffer、context_align、multi_season、build_big5_v2、v2_prematch、feature_sets/catalog、ingest | 可用时间、身份映射、缓存血缘、缺失、离线在线一致 |
| 训练与数值引擎 | antisym、v2_engine、cache_store、raw_oof、execution_plan、scheduler、evaluation、serving、configs | 样本结构、标尺、节点复用、并发、内存、时间门禁和兼容性 |
| 日推与运营 | train/backtest/predict、predict_daily、monitor、freshness、run_pipeline、cleanup、任务脚本 | 同政策执行、真实报价、幂等、账本、健康与回滚 |
| 研究与证据 | 三份最新实验、ledger、审计和 latest 摘要、已有测试 | 修复是否实际接线、统计量含义、测试盲区、参考季被使用情况 |
| 历史与生成文档 | archive、generated feature_dictionary、schema 长表、历史实验表 | 结构/字段/定点交叉验证；不把文档宣称视作独立复算 |

主链源码按模块分工阅读全文，并对关键跨模块调用由主审复核；本文的具体缺陷均落实到原路径和关键行。完整性清单中的每个文件被纳入项目审阅范围，**不等于声称所有长表的每一单元格都人工核准，或所有 62 个 Python 文件的所有运行路径都执行过**。附件明确未提供的数据库、产物、测试和包外调用是后续验证输入，不能从审阅包缺失推断真实仓库也缺失。

### 9.4 外部一手资料

外部资料只支持平台行为、数学背景和验证方法；本项目缺陷的直接证据来自附件源码和上述复现。

- **R1｜Python 官方 `os.kill` 文档。** Windows 除专门的控制台信号以外走进程终止语义，包含将 `0` 作为其他信号的情形。用于 P0-09 平台行为核实。[原文](https://docs.python.org/3/library/os.html#os.kill)
- **R2｜scikit-learn 官方 Probability calibration 文档。** 训练基模型和校准器应使用合适分离的数据；校准指标与排序、总体预测质量有区别。用于第 4.5 节验证设计。[原文](https://scikit-learn.org/stable/modules/calibration.html)
- **R3｜Lopez-Paz、Bottou、Schölkopf、Vapnik，Generalized Distillation。** 训练期特权信息/教师信息的框架背景；不构成本项目 closing 蒸馏必然有效的证据。[原文](https://arxiv.org/abs/1511.03643)
- **R4｜Bailey、Borwein、López de Prado、Zhu，The Probability of Backtest Overfitting。** 大量策略选择下回测过拟合的研究；不代替因果时间合同或真正前瞻数据。[原文](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf)
- **R5｜Dixon、Coles（1997），Modelling Association Football Scores and Inefficiencies in the Football Betting Market。** 四个低比分单元的修正模型；DOI：10.1111/1467-9876.00065。原文镜像：[原文](https://ajbuckeconbikesail.net/wkpapers/Airports/MVPoisson/soccer_betting.pdf)。本报告另以源码数值反例确认当前实现改变边际均值。
- **R6｜Busseti、Ryu、Boyd，Risk-Constrained Kelly Gambling。** 风险约束 Kelly 的设定和推导；理论条件不能直接外推到估计有误、相关、非平稳的本项目下注序列。[原文](https://web.stanford.edu/~boyd/papers/pdf/kelly.pdf)

### 9.5 原附件逐文件清单

以下行数为本次原附件文本行数；完整 SHA-256 另见 `audit_work/source_inventory.json`。源码引用已展开为完整相对路径；多行号以逗号分隔定位。同名 `__init__.py` 按其目录区分。







| 完整相对路径 | 行数 | 字节数 |
| --- | ---: | ---: |
| `HANDOFF.md` | 92 | 15,836 |
| `PROJECT_MANIFEST_AND_SCHEMA.md` | 357 | 69,758 |
| `PROMPT_FOR_EXPERT_AI.md` | 63 | 6,947 |
| `README.md` | 127 | 8,576 |
| `code/app/__init__.py` | 1 | 35 |
| `code/app/audit_data.py` | 327 | 20,835 |
| `code/app/check_freshness.py` | 485 | 24,294 |
| `code/app/cleanup_runtime.py` | 199 | 9,422 |
| `code/app/daily_picks.py` | 76 | 3,614 |
| `code/app/export_review_bundle.py` | 154 | 9,000 |
| `code/app/install_daily_task.ps1` | 58 | 3,031 |
| `code/app/predictions.py` | 505 | 30,664 |
| `code/app/run_pipeline.py` | 218 | 9,292 |
| `code/app/sync_docs.py` | 146 | 8,058 |
| `code/core/__init__.py` | 1 | 36 |
| `code/core/common.py` | 469 | 20,293 |
| `code/core/picks_common.py` | 410 | 20,837 |
| `code/core/pitch_data.py` | 248 | 12,986 |
| `code/core/settlement.py` | 218 | 9,653 |
| `code/core/team_lookup.py` | 242 | 10,636 |
| `code/ingest/sync_odds_history_5dollar.py` | 384 | 17,948 |
| `code/ingest/sync_presnap.py` | 242 | 12,362 |
| `docs/V3演进蓝图与产品策略指导.md` | 150 | 19,933 |
| `docs/archive/五大联赛模型实验报告.md` | 268 | 33,925 |
| `docs/archive/多玩法建模与特征蓝图.md` | 85 | 11,992 |
| `docs/archive/工程架构设计方案.md` | 63 | 7,531 |
| `docs/archive/数据来源与口径.md` | 131 | 32,330 |
| `docs/archive/运行流程.md` | 238 | 33,238 |
| `docs/archive/项目进度与后续计划.md` | 39 | 11,612 |
| `docs/archive/decisions/ADR-001_核心产品北极星与阶段1至5拍板口径.md` | 42 | 6,523 |
| `docs/archive/decisions/ADR-002_严格无损计算引擎.md` | 32 | 2,690 |
| `docs/archive/decisions/ADR-003_跨庄执行与水位特征边界口径.md` | 46 | 5,094 |
| `docs/archive/decisions/ADR-004_V3扩池评估与双口径迭代规范.md` | 43 | 6,074 |
| `docs/generated/current_deployment.md` | 26 | 2,184 |
| `docs/generated/feature_dictionary.md` | 1,792 | 135,798 |
| `docs/generated/model_evolution.md` | 15 | 2,235 |
| `docs/generated/research_ledger.md` | 41 | 5,700 |
| `docs/数据口径与运行手册.md` | 76 | 9,011 |
| `docs/数据已知事实与例外台账.md` | 82 | 12,348 |
| `docs/模型版本演进志.md` | 16 | 1,371 |
| `docs/模型评估与实验规范.md` | 47 | 5,724 |
| `docs/特征中文辞典.md` | 11 | 533 |
| `docs/archive/研究发现与模型全景.md` | 36 | 3,732 |
| `docs/进度说明.md` | 49 | 12,837 |
| `docs/项目复盘与后续迭代方案.md` | 35 | 3,898 |
| `model/configs/__init__.py` | 263 | 12,687 |
| `model/core/__init__.py` | 1 | 127 |
| `model/core/antisym.py` | 98 | 3,878 |
| `model/core/cache_store.py` | 516 | 23,883 |
| `model/core/evaluation.py` | 742 | 35,015 |
| `model/core/execution_plan.py` | 116 | 7,109 |
| `model/core/experiment_ledger.py` | 188 | 9,531 |
| `model/core/explainability.py` | 199 | 13,364 |
| `model/core/feature_catalog.py` | 256 | 21,639 |
| `model/core/feature_sets.py` | 242 | 13,705 |
| `model/core/node_identity.py` | 95 | 4,301 |
| `model/core/pools.py` | 229 | 11,495 |
| `model/core/postprocess.py` | 93 | 3,908 |
| `model/core/prob_distribution.py` | 199 | 10,334 |
| `model/core/raw_oof_store.py` | 287 | 14,298 |
| `model/core/resource_scheduler.py` | 129 | 5,046 |
| `model/core/serving.py` | 216 | 10,446 |
| `model/core/v2_engine.py` | 1,159 | 57,542 |
| `model/core/walkforward_icir.py` | 124 | 4,544 |
| `model/experiments/run_v30_early_dewater.py` | 1,002 | 62,583 |
| `model/experiments/run_v30_live_ab.py` | 383 | 22,162 |
| `model/experiments/run_v31_derived_nb_fix.py` | 1,186 | 59,576 |
| `model/features/__init__.py` | 1 | 64 |
| `model/features/build_big5_v2.py` | 1,583 | 91,849 |
| `model/features/context_align.py` | 526 | 23,422 |
| `model/features/deep_features.py` | 202 | 12,660 |
| `model/features/history_buffer.py` | 73 | 3,546 |
| `model/features/match_spine.py` | 519 | 21,905 |
| `model/features/multi_season_state.py` | 377 | 16,801 |
| `model/features/v2_loaders.py` | 500 | 23,916 |
| `model/features/v2_prematch.py` | 1,047 | 57,770 |
| `model/features/v2_schedule_reader.py` | 250 | 12,523 |
| `model/features/water_lines.py` | 459 | 18,992 |
| `model/pipelines/__init__.py` | 1 | 108 |
| `model/pipelines/backtest.py` | 123 | 5,472 |
| `model/pipelines/monitor_v2.py` | 294 | 17,230 |
| `model/pipelines/paths.py` | 28 | 738 |
| `model/pipelines/predict.py` | 118 | 4,588 |
| `model/pipelines/predict_daily.py` | 975 | 49,976 |
| `model/pipelines/train.py` | 169 | 7,291 |
| `model/registry/deployments/active.json` | 33 | 956 |
| `research/audits/2026-12-02_global_quant_perf_audit.md` | 106 | 15,018 |
| `research/experiments/EXP-P7-05_derived_star_eval/summary.md` | 270 | 70,419 |
| `research/experiments/EXP-V30-early-dewater/outputs/eval_1900/summary_1900.md` | 41 | 6,130 |
| `research/experiments/EXP-V30-early-dewater/outputs/formal/summary.md` | 246 | 59,777 |
| `research/experiments/EXP-V30-live-ab/outputs/formal/summary.md` | 246 | 98,847 |
| `research/experiments/EXP-V30-upgrade-verify/summary.md` | 70 | 8,544 |
| `research/ledger.csv` | 24 | 12,769 |
| `tests/test_doc_contract.py` | 187 | 7,634 |
| `tests/test_phase4_daily_v2.py` | 490 | 28,963 |
| `tests/test_v2_core.py` | 396 | 20,349 |
| `tests/test_v2_engine_e0_mem.py` | 98 | 4,851 |
| `tests/test_v31_derived_nb_fix.py` | 212 | 11,025 |

**使用建议：** 工程实施按第 8.1 节顺序推进；定位某个问题时先查对应 P0/P1 条目，再运行其复现脚本，最后按验收条件验证整改。需要补充的数据和部署事实集中在第 8.3 节。
