# V3.5 终态冻结契约：五线单向迁移、自动研究裁决、抗漂移与十二联赛边界

日期：2026-12-15｜性质：源码审计、架构决策和待执行的验收契约；**不是已实现代码或已跑出的新实验结果**。

**唯一施工入口：本文。** 本次开始审计时远端 main 为 `58b6b5eb287603604f387ae5cfa16ae66e043dc2`；写入前更新为 `1081cbd8307d8a827fb2a1fe06d2c630eff629e8`。逐提交比较确认后一提交仅新增 [并行施工手册](2026-12-15_V3.4五线单向重构与自动研发终态施工手册.md)，未改变源码、配置及原实验。保留该手册作为历史审计，本文独立整合并进一步冻结关键冲突的处理方式。施工基线取后者，实际执行先校验源 blob 与生产包摘要。本文不修改生产配置。

## 0. 最终裁定（先读这一页）

- **生产四层、离线一个入口、五个独立发布指针。** 共享的是赛前事实、纯评分协议和确定性执行规则，而不是统一五线头、同一阈值或共同成败。早盘、临场保留各自特征与 as-of；JC/WW 可以共用 55 列和纯先验函数，不能共同加载包、共同 retry、共同发布。
- **先迁工程、再挑战模型。** 迁移时冻结 V3.4 包、标尺、选择语义、展示和结算；100% 逐键 A/A 不等同于只比正式选单数量。切换后只回滚兼容包/发布指针，不回滚架构、不让旧热路径复活。失败的新模型永久保留证据、生产继续现役。
- **主线保留 Z 排序＋冻结参考标尺＋zpen＋绝对质量门。** 首选 L1c 温和收缩，第二项只验证尾部结算概率残差及有条件的单参数尺度锚；不把概率头/EV 排序硬替换现役。第三项是跨玩法正交残差的两路最小复核，不重启同品类投影或全域特征扩张。
- **准、稳、可持续优先于单量。** 市场空间真实缩小就减量；排序没坏、标尺变了才允许影子重标；没有可识别证据就不动作。模型不因短期连黑自动降权、调门槛、追损或砍掉某品类。
- **M2 选择②的最小版本。** 五大训练和标尺永久独立；保留现役 ZC 次级赛事覆盖；仅准 M2 真报价牌一次离线转移资格检验，默认不上线，不新增第六条生产线。
- **“零返工”是工程约束，不是统计承诺。** 实验可能无解、样本可能不够、上线后可能亏损。保证不了零假冠军、零误杀、永不腐坏；可以保证一切可逆发布、一切失效证据、无事后重挑参数，未知结果不获晋升。Dev 已被多轮使用，不能再把三季内的漂亮 p 值叫独立确认。

## 1. 原始证据与发现：为什么不能简单再套一个模型

### 1.1 核对基线及源码

下表引用为仓库相对路径，基准源码以 `58b6b5e` 的 blob 为准（`1081cbd` 只加文档）。已读取所要求核心源码、部署、数据说明、总账和报告，下面列出实质性冲突。历史产物不在 GitHub 内的一部分（完整 raw OOF、生产 SQLite/快照、部署包、实际 ECS 资源数据）必须由本地代理封存校验；**本审计未执行新训练、未生成新回放结果、未验证生产 A/A。**

|证据|现态 / 必须改什么|
|---|---|
|[active.json](../../model/registry/deployments/active.json)、[configs](../../model/configs/__init__.py)|五大临场 J1，等权六族、decay=.991、zpen=.15，regular=1.82、客角空场 1.55；早盘 F1_tree75（三树各 .25，其余三族各 1/12）、decay=1、zpen=.30、regular=1.85、禁推算角。双 seed 与训练身份按包校验，不手抄包路径作永恒常量。共同 R5、min_hk=.76、cap=1。六个观察玩法：全场让角、半场主让角*、半场大小角、全场主队角球*、半场大小球、半场让球。V3.0 回滚包须保留，不当成五线万能回滚。|
|[predict_daily.py](../../model/pipelines/predict_daily.py) 约 2015 行，`run_daily_v2`、`_load_league_card_drift`、`_apply_board_fields`、`_load_early_consensus_keys`；[selector.py](../../model/core/selector.py)、[picks_common.py](../../code/core/picks_common.py#L182)|生产仍经旧 split_daily_tiers，纯 selector 已存在但非所有三档、确认、显示语义的统一来源。已关牌漂移阈仍计算、旧 6h/独角/概率 VIP 分支仍在。VIP 源码现匹配 fixture+market 标识/中文名+side，不含数值 line；不能把口头“同盘同向”偷偷改为严格线位等价。冻结 A/A 后，若要严格同线，须单列新实验；缺 early 收据不可升级。|
|[pools.py](../../model/core/pools.py)、[exp.py 真报价检查](../../scripts/exp.py#L299)|Real_Asian 不等于严格 observed，某些派生角仍在；缺 price_origin 的默认值存在风险。星号是玩法命名，不是报价证书。实验 observed 资格必须核对 is_star、kind、price_origin、半场派生类型、同源同线对边及赛前时点。历史“可买”不能补造历史真实价格。|
|[predict_addons.py](../../model/pipelines/predict_addons.py) 约 2761 行（`addon_matrix`、`predict_addon_probs`、`_predict_big5_probs_for_day`、`run_early_addons`、`run_zc_issue`）|JC 与 WW 共矩阵、共同校验/加载包，JC linear avg、WW linear+LGB+CatBoost 一起算；先 WW 写、后 JC 写不代表隔离。传足已有独立 5feat 但共享大入口、训练/结算杂糅。拆头、拆 runner、拆状态。WW 的 CatBoost 是合法现役，不删。|
|[local_auto_refresh.py](../../code/app/local_auto_refresh.py#L279)、[cloud_scheduler.py](../../code/app/cloud_scheduler.py)、[publish_to_modelscope.py](../../code/app/publish_to_modelscope.py#L1435)|共同 early_addons best-effort job、共同 marker、共同状态覆盖，能造成单包失败连坐。改五个指针，上传者只拼接不可变已发行投影；不重复做选择。|
|[v2_engine.py](../../model/core/v2_engine.py#L546)、[antisym.py](../../model/core/antisym.py)、[raw_oof_store.py](../../model/core/raw_oof_store.py)、[feature_sets.py](../../model/core/feature_sets.py)、[strategy_plugins.py](../../model/core/strategy_plugins.py)、[postprocess.py](../../model/core/postprocess.py)|沿用模型/特征/原始双向输出和后处理数学；尾部 20% 轮次校准、成熟时间 gate、自参考标尺、逐 component 融合。禁止把 eval-self SD fallback 当生产标尺、把 raw Z 当概率。|
|[exp.py](../../scripts/exp.py#L477)、[eval_benchmark.py](../../scripts/eval_benchmark.py#L63)|已有 lane profiles、裸分字段、replay-check 和裁决，但可依赖裸分 passed 布尔，部分风险指标缺失被跳过；只比现役而未证明 A 自己适配的最优策略；WW ROI / ZC cost 等声明未全部硬执行。原 zpen 缓存数值误差约束不是全链 A/A。改现有入口，不并立研发框架。|

JC Rule B 原始默认 leg_odds≥1.25、ticket odds 2.00–2.70、p_min=.35、ev_min=-.08、cap1、无单平；WW 原阈值 p_win=.66、ev_win=-.04、odds 1.40–1.95；p_dd=.58、ev_dd=0、odds 1.45–2.20、haircut 不劣于 -.06，不做早盘主单硬去重；历史双平有 bet365_eh_calibrated，不能当 observed。ZC 现役 5feat OOF、任9预算1296/最多4票，任14预算6144/1票、top_frac=.5，现役 OOF 冻结阈以包内值（报告 .3929/.05548）为准；黄金期 9/15–5/10。五大早临重点共识 1.90/1.82、1.5u 属现役发布语义，不作为研究旋钮。

### 1.2 实验事实（不同报告不拼收益）

- [失败总账](../ledger.csv)、[HANDOFF §3](../../docs/archive/HANDOFF_v34_legacy.md)、[评估规范](../../AGENTS.md) 优先于新设想。cap>1 已明确永久止损，因此不放进搜索空间；观察名单也不能借“自由调参”把被否决玩法转正式。
- [ZERO-RETRAIN-PROBES 原报告](../experiments/EXP-V35-ZERO-RETRAIN-PROBES/report.md)、[视角及 Gate-0 JSON](../experiments/EXP-V35-ZERO-RETRAIN-PROBES/views_and_gate0_summary.json)、[字段 JSON](../experiments/EXP-V35-ZERO-RETRAIN-PROBES/feature_gap_l1_summary.json)：36 窗恒等式 max误差 8.88e-16；临场 Top-900 62.89→64.22% / +19u，早盘61.78→63.22% / +22u。临场 Dev 全池 IC .05830→.05786；开放季 A=.04519、B=.04013、C=.05667。**关键审计：** [run_views_and_gate0.py](../experiments/EXP-V35-ZERO-RETRAIN-PROBES/run_views_and_gate0.py) 的视角探针显式使用 `eb.FAMILY_WEIGHTS`，并非现役早盘 tree75。故早盘漂亮结果不证明现役去 L1c 改善；须按真实双轨权重重新聚合、重算参考与 zpen。共享视角具抗漂移线索，但不是已证实的因果正则。
- 总角 H1 C=1/.2 两档 5/5 联赛及开放季败 H0，LL .69205→.69318/.69297；不做静态联赛偏置。对手诱牌 p=.2687、11v11 连角 p=.2985、回补约97.98%/96.73%，后者跨季翻号。[数据表结构](../../docs/数据表结构与样本全览.md) 的 fetched_at 不等于当时存在；两字段封存。
- [HEALTH-AUDIT](../experiments/EXP-V34-HEALTH-AUDIT/report.md) / [DRIFT](../experiments/EXP-V34-DRIFT/report.md)：tm 伤停曾停更10日；margin_sharpe 低值须按同轮次比较，不自动报警为坏模型。牌盘 abs(skew) P90 .0526→.0395、过1.82 比例18.6→6.3%，角约8.9→2.9%。开放季 Top15% 仅描述性，不复活空场分位漏斗；旧 A8-30/强上漂/6h 删红且亏收益，不能回炉。
- [E1-CARD-ATTRIB](../experiments/EXP-V34-E1-CARD-ATTRIB/report.md)：旧 C1 的盲买小牌 Dev 3643 注 ROI+4.38%，开放季381注 -5.02%；真全场牌 M0 Top476 去走62.90%、ROI+14.25%，C1 60.09%、+9.60%；全池足球独立增量 CI 跨0。这是旧实验的归因，不是 V3.4 当前所有盘口收益分解；足以说明历史收益部分靠市场结构、推算盘与真价有实质差异。
- [E2](../experiments/EXP-V34-E2-CONTRACT/report.md)、[V4.0](../experiments/EXP-V40-CARD-COUNT/report.md)：合约级概率拟合改善低分区不等于高分区，固定交易区 [1.8,∞) 的 E2/V4 排序或过滤实绩弱于原分。不能为全池 Brier 的小进步牺牲真正交易区。
- [CROSS-MARKET-L1](../experiments/EXP-V34-CROSS-MARKET-L1/report.md)：同品类主盘代数投影已否。跨品类仅保留临场让球→球队角及球大→牌反向两路的候选线索（报告 Top-1382 +1.08pp/+26.5u、DD -31%，近季退化）；WW/JC 55 列反补角牌已失败；19:00 与终盘差值不可冒充新因子。早盘单路让球→球队角只作预注册独立诊断，失败 K1 不复活。
- [ADDON-DENOISE](../experiments/EXP-V34-ADDON-DENOISE/report.md)、[AWAY-CORNER-FLOOR](../experiments/EXP-V34-AWAY-CORNER-FLOOR/report.md)：55列去噪已成现役，保留 WW ensemble/JC lin_avg，不能再把已证伪的删 tm 52列当升级；客角补漏只占原本空场，不挤常规。
- [M2 L3 w03](../experiments/EXP-V34-M2-EXPLORE/report_l3_w03.md)、[L2](../experiments/EXP-V34-M2-EXPLORE/report_l2.md)：同种子 200066 行/5041 场；w03 裸选仅1/3季过、策略1221单63.39%/+236u vs 1344单64.73%/+280u，八档专武仍败；季度代理无法救真实月窗。M2 真牌唯一正向切片117 Dev 单 +28u / +14.10%，三季 +10/+4/+14u，开放15单 +4u/+14.8%；小样本且多轮筛选，不能直接立项上线。
- [主线 CatBoost 裸分原报告](../experiments/EXP-V35-L2-SCREEN/catboost_bare_audit.md)：0/3 季胜，个别汇总 +.38pp/+3u 不是可靠独立优势。主线永久关闭，WW 不受影响。

### 1.3 冻结红线与冲突解决

**A/A 原样保留现役展示及其模拟价格，但新增研究只认严格真报价。** 同一条交易分两账：observed_executable 与 estimated/derived/research。数据源、实际买入方向、实际线位、水位、quote timestamp、first_seen 均可核对；无对边不得声称可去水。历史 all_20 不删除、不伪装；WW 的估价分账；候选若要替换全部产品，须全生产宇宙安全通过；如果只验证了 observed，不能拿结论覆盖 derived。若用户选择将展示改为真价 only，这是迁移完成后单独的产品变更，绝非“无损重构”。没有凭空新增数据，ECS 不训练、无付费数据；FBref/Understat 禁止绕过边界。

## 2. 四层终态架构、单一离线入口、唯一迁移顺序

### 2.1 文件边界（新增名称是实施目标，不是声称已存在）

|层|唯一职责与最终文件|
|---|---|
|L1 MatchState| `model/state/contracts.py` 定义只读类型、键、时间；`assemble.py` 组装客观事实；`adapters.py` SQLite/JC/ZC 来源、as-of/报价配对；`features.py` 现有特征装配与轨道 schema 映射。模型、策略、赛果不得反向依赖。|
|L2 Model Heads| `model/heads/big5.py` 仅封装现有 v2_engine、antisym、feature_sets、raw_oof_store 与 configs；`goal_margin.py` 提取 addons 55 列纯 prior/标准化函数；`ww.py`、`jc.py`、`zc.py` 各自加载自身包并打分。原 core 数学与缓存保留，禁止复制。|
|L3 Policy & Selector| `model/core/selector.py` 是五大唯一正规、参考、观察、空场、共识及阶段计数的选择协议；`model/policy/{big5,ww,jc,zc}.py` 各自确定性策略；`settlement.py` 共用有类型结算，独立维护规则；`postprocess.py` 保留 zpen 纯数学，`strategy_plugins.py` 只保留可用插件。禁止直接网络、写文件、读当前时钟或包路径。|
|L4 Per-Lane Release & Monitor| `code/app/release/{repository,fan_in,monitor,receipts}.py` 版本化产物、五线指针、单个 outbox、逐线事务/rollback；`local_auto_refresh.py`、`cloud_scheduler.py` 仅调度与重试，`publish_to_modelscope.py` 仅上传已发行投影。SQLite+systemd/flock，沿用前端协议。|
|离线唯一入口| `scripts/exp.py` 保留 validate/replay-check/card，新增 freeze/aa/adapt/placebo/drift-replay/verdict/verify 作为待实现 CLI；`scripts/eval_benchmark.py` 变只读评估/归档库，禁止成为第二套 selector。历史散脚本移研究归档或锁 commit，可复现但不得热 import。|

### 2.2 数据契约与接口（类型名是拟新增 Python 协议）

```python
@dataclass(frozen=True)
class WaveRequest:
    lane: Lane
    wave_id: str
    as_of_utc: datetime
    sales_day_bjt: date
    cutoff_utc: datetime
    snapshot_id: str

assemble(snapshot: ReadSnapshot, request: WaveRequest) -> MatchStateBatch
load_verified(lane: Lane, artifact: ArtifactRef) -> VerifiedBundle
score(state: MatchStateBatch, bundle: VerifiedBundle) -> ScoreBatch
select(state: MatchStateBatch, scores: ScoreBatch,
       policy: FrozenPolicy, early_ref: ReceiptRef | None = None) -> DecisionBatch
settle(decisions: DecisionBatch, results: MatureResultBatch) -> SettlementBatch
stage(lane: Lane, wave: WaveRequest, decisions: DecisionBatch) -> ArtifactRef
commit_lane(ref: ArtifactRef, expected_rev: int) -> LaneCommit
assemble_feed(as_of: datetime, vector: LanePointerVector) -> ReleaseManifest
publish(manifest: ReleaseManifest) -> UploadReceipt
run_experiment(manifest: ExperimentManifest) -> DecisionCard
```

- Lane 枚举固定 big5_live / big5_early / ww_win_dd / jc_big5_2x1 / zc_leadgen。任9、14是 zc 子型，各自票/中奖/成本独立，不新增产品线。键为 lane、wave、source fixture/issue、market/kind/period、精确盘口 line（Decimal canonical，不舍入吞重复）、side；彩票组/票使用规范化腿/号码和顺序稳定的 contract ID。展示 ID 与内部事件键分离。共识保留旧键语义，并额外记录数值线差供后续评估。
- MatchStateBatch：league/season/round、home/away ID、kickoff、球队及特征值、market contract、raw odds/hk、对边、source、quote_at、first_seen、price_origin、asof_status、feature_schema_hash、snapshot_digest、缺失 reason。全部 tz-aware UTC，展示/销售日 BJT。每个输入须 `max(event_time, available_at/first_seen) <= as_of`，不能用晚补 fetched_at 伪造真实过去。历史缺可信时间标 asof_unknown 隔离。赛果不可进入 L1/L2。
- ScoreBatch：keys、raw_odd、view/family component ref、prior/q/probs 如适用、模型/标尺/特征摘要、skip_reason；不决定正式/观察/拒绝。L2 不读取 live 时钟、结果或 L4 状态；只有经过验证的本 lane 包。WW 缺 JC 包不应影响打分。冻结每头 feature_names/order、dtype、missing mask、seed、训练截止和 cal_origin。
- DecisionBatch：原始 score、zpen、post、market threshold、逐阶段 eligible reason、正式/参考/观察（参考 .5u、观察 0u 保留现态）、共识升级、stake、quote proof、selection_reason、immutable policy hash、关联 early receipt/issue、sales cutoff；常规优先，空场补漏仅对未有正式单的场，观察不占 cap；不在 publisher 做二次选单。阈值比较边界与 tie-break 必须与现役逐键一致。WW/JC/ZC 按官方可售和出票契约，不硬套港水/R5 给彩票期。
- SettlementBatch：win/half_win/push/half_loss/loss/void/unsettled 区分；比分修正使用新 revision append-only，不改原决策。模拟与实价、不含水纯 unit、原执行 stake 分开。训练 label maturity 取 kickoff+150min、available_at、actual_end_at、label_available_at 可核对的最大值，缺成熟证明不进 fit。
- Receipt：code/data/model/cal/policy/input/output SHA256、window_id、quote source/version、lane rev、previous rev、成熟截止、all counters、wall time/rss、errors。CanonJSON UTF-8 sorted keys、显式 None/NaN 哨兵（禁止 NaN/inf 变有效分数）、精确十进制合约；中间浮点用稳定 float64 字节序摘要，**禁止先粗略四舍五入再声称等价**。生成时间、trace ID 可经预先批准的白名单排除，决策内容不排除。

### 2.3 精确拆解清单

|旧边界|迁移目的地 / 切换后处理|
|---|---|
|predict_daily: 数据读取、fixture/quote、早临时间、feature build|L1 adapters/assemble；现有可复用 core 特征不重复实现。|
|predict_daily: model load、score、shadow 打分|L2 big5 + 公共 bundle 验证；实验影子不写正式文件。|
|predict_daily: split_daily_tiers、threshold/filter、观察、客角补漏、早临确认、_apply_board_fields|L3 selector/big5；把真实 production 三档与排序 tie-break 合并到现有 selector。若 prepared 路径绕资格，收口到同一个 validated input。参考、观察、拒绝同样输出；picks_common 旧 split wrapper 只在 A/A 阶段作为旧入口，切完删除重复实现与无消费者壳。|
|predict_daily: _load_league_card_drift、_annotate_card_drift_columns、_apply_live_steam_veto/_calc_live_steam_6h、独角副线、跨庄/VIP H0+F2|删关闭策略的热计算、分支、配置激活口；漂移诊断若监控用，重写为 L4 只读成熟账，不进入选单。prob_head_path 等先做引用与 UI 字段扫描，若显示仍需，保留只读投影，绝不恢复旧概率/VIP 决策。|
|predict_addons: addon_matrix、predict_addon_probs、_predict_big5_probs_for_day|公共纯 55 列/goal_margin；WW/JC 独立 load/validate/score；同一 state/hash 的纯函数缓存可共享，包之间无 import、无共同 fail flag。|
|predict_addons: select_ww_win_dd_v2、build_jc_parlays_rule_b、ZC 票构造|L3 各 lane 策略/结算；保持现役赔率、预算、票数和规则。|
|predict_addons: run_early_addons、run_zc_issue、train/settle 杂入口|五线独立 runner；训练转本地实验/冻结产物，ZC 发行与开奖分离。删共同早盘 runner，原文件名仅有必要 CLI 时保留薄调度，其余壳零调用后删。|
|local_auto_refresh _run_early_addons_best_effort / scheduler common early_addons / publisher 共同抑制|拆成独立 lane job / retry / marker / state；publisher 拼 pointer vector，删共同失败覆盖及任何重新挑单分支。|
|configs 与 registry|active.json 迁为五 lane 版本契约及兼容只读视图；旧 alias 无消费者即删。保留历史包、V3.0、训练配置与摘要、原始实验、OOF、赛果、账本、历史发布、审计。涉及 joblib/pickle 旧类路径，离线迁移/加载夹具先过；禁止一删旧 import 导致已发包无法加载。|

### 2.4 一次施工 DAG（不跳关，阶段失败停在影子，不是返工线上）

|阶段|唯一工作 / 通过条件|
|---|---|
|S0 封存|本地锁定 git SHA、环境/依赖、实际五线包 digest、特征/schema/cal/策略、SQLite consistent snapshot（WAL 一致）、实际 sales/quote/result、现役发布及对外投影。至少14个真实销售日、2次真实ZC正常发行和可得空盘/延期，36月窗 raw/cal；采集现 ECS RSS/P95/截止。缺真实样本 BLOCKED，不用合成夹具顶替。冻结 gate 注册后不改。|
|S1 L1|新建纯状态与 adapters，旧生产唯一写；逐轨 state keys、时间、特征和报价 A/A，包含早临不同 universe、同场跨折、晚 fetched_at。只沙箱影子。|
|S2 L2|原模型函数直接封装、拆 JC/WW/ZC；实际现役包和签名不变，逐键 raw/各 component/标尺/score 校验；WW CatBoost 仍可跑。|
|S3 L3|单 selector 与每线策略接齐三档、共识、预算、出票、结算；旧入口 vs 新链全部正常用例 A/A；替换离线 exp 使用同一入口。36窗旧 OOF 重放与真实五线生产快照分别通过。|
|S4 L4|先独立 pointers 和 outbox，顺序 ZC→JC→WW→early→live 逐线验证，JC/WW 都拆独立状态再开放消费者；并行旧链仍唯一正式源，严禁双写。准备完整 pointer vector 后在发布锁内**整块切消费者**，无 partial 混 schema。切点只读已验证现役包，非新模型。|
|S5 收口|连续14个销售日及至少2次ZC正常发行无正常行为差、超期写或重复，逐线故障测试过；删旧热路径、旧配置、共同 retry 与重复入口。按引用扫描确认 systemd、cron、import、脚本、joblib、publish 消费者清零。旧版本保留在归档/commit，不在生产复活。|
|S6 模型研究|只跑 §5 三路线及 §6 M2 资格，不跨越 S0–S5。每线独立晋级，所有包和策略可分别回退；没有证据则冻结 V3.4，不为了交付而硬挑冠军。|

**A/A 断言 E0**：同一冻结快照、时钟、包、政策、销售截止。对每个阶段逐键检查集合、顺序、完整原因、三档、stakes、tie-break、quote lineage、票组、结算、feed payload 的 SHA256 100% 相同；拒绝重复、漏键、NaN、missing 的伪通过。中间原始浮点字节 hash 应一致；跨 BLAS/序列差必须明确定位，额外 `max_abs<=1e-12` 仅诊断，门槛边、并列和正式决策必须仍逐键100%一致。不同 stage schema 只准预先注册语义投影（固定字段列表），不能事后改白名单消差。没有历史保存的中间产物时可在冻结旧代码本地重跑，不可伪造。故障语义刻意改变另用夹具对照：新系统不继承旧连坐错误，不要求错误输出等价。

最少夹具：hk=.76/低1ulp；R4/R5；等1.82/1.85/1.55与±1ulp；同分并列、空场客角不挤原单、观察不占 cap、缺对边/主客标识反转、半场/派生类型、早临不同线位共识原语义、无 early receipt、延迟发布/重复波次、JC leg/ticket 边界/空售、WW DD 估价及 haircut、ZC 两型预算/错期/无中奖、四分盘半输赢走水/void、修正比分与重复结算。所有 fixture 注册 input/expected digest 并保存逐键失败差异，不能 SKIP。

**故障矩阵**：JC 包丢/WW 成功后 JC 抛错、反向 WW 失败、ZC 错期、早盘失效、临场失败；只有相关 lane 状态变，其他 lane artifact 与对照 SHA 相等。blob fsync/rename 前后、事务、outbox enqueue、上传响应未返回处 kill，重启只重试同 manifest digest，不重取后来的赔率，不重新打分。缺 early receipt 不阻断临场，仅不升级。所有指针 CAS expected_rev、单 writer flock、SQLite 事务、发送前重核 latest rev，远端响应不明先按 digest 核实，未知就暂停发布者，不盲刷。故障线沿用最后有效投影且明确 stale/expired/原发行时刻（或经拍板隐藏），新波次不伪发；各线 EMPTY/MISSING/FAILED/READY/STALE/EXPIRED 不混。

资源约束：深圳2C2G，单进程只加载一头，必要共享纯计算按 state+bundle hash 缓存；所有训练/1000置换在本地。新链 RSS峰值≤1.4GiB、P95≤旧P95×1.10，且距实际截止至少60秒，按真实 ECS 基线压测。不能做到则不切、不增机器、不擅自松门。部署前现有 feature parity、无缓存 tests、生产包摘要、root/cache/permission、systemd/flock、ModelScope feed 网关全部验收。回滚：正常换兼容 lane pointer/最近有效 artifact；跨 schema 不兼容先 HOLD，不自动回滚源码。

## 3. 唯一自动研发裁决：公平策略、最小自由度、不造假冠军

### 3.1 注册与公平比较

A=冻结 V3.4，B=一个登记候选。永远五列：裸分 A/B、A/P0、B/P0、A/P_A*、B/P_B*（裸分列可分两列显示，实质四个策略臂）。B 必须同时对 A/P0 和 A/P_A* 过北极星和风险，不能拿 B 的适配去赢 A 的故意僵硬策略。全体实验 exact universe/observed quote keys、按季 K、cap、真实价格、side、结算与成本、窗口/训练成熟时间、特征、模型/标尺、候选家族/数量、grid、seed、alpha、终点、最小效应在读候选结果前写 immutable manifest。任何 fit-id/data-id/window-id 不匹配、期号重复、必填字段空、阈值跨折、26/27 入适配均 INVALID，不接受人工 passed 字段。失败的原始数值、键和报告仍归档，不给 B 追加试验。两臂同 policy_id、同实际候选数、相同 inner folds、同 seed、相同计算预算；失败不重搜。计时超限整个对照 BLOCKED。原模型族未齐时 L2 只是筛查，不能冒充 full main。

**硬边界**：五大 R5+、min_hk=.76、真实报价、同场1条、正式/观察隔离；cap>1 和六项现行禁正式玩法不作为候选旋钮，尊重 HANDOFF。若将来新观察市场具备真价证据且未在失败总账，先单独 Gate-0 审核资格并登记下一协议，不能临时放进本轮网格。合法政策可以自然调整各自量，不能为固定单量挑赛事；不复活旧分位漏斗。WW/JC/ZC 同各自赔率、销售、预算合同。

### 3.2 策略空间（小网格，非任意联赛阈值搜索）

本轮建议锁以下候选 ID；各线 budget 不要求相同，但同一线 A/B **真实去重后的候选数和评估次数严格相同**。全部在现役 P0 合法空间，变化最多两个轴。绝对阈值适用于同标尺 Z；概率型输出不得直接将 Z 阈值挪给概率，用独立协议，本文不批准 EV 替换排名。

|Lane|参数与枚举|等预算 K|
|---|---|---|
|big5_live|常规 θ∈{1.78,1.82,1.86} × 客角共享空场补漏∈{off,1.55,1.60}；另外固定 P0 θ=1.82、客角1.55，只对球/角/牌常规其中一组加 δ=±.04（客角阈不跟组变化），六个单轴 ID。常规所有合资格门先通过后选择，补漏只空场。|15|
|big5_early|θ∈{1.81,1.85,1.89}；固定 P0，再对球/角/牌之一 δ=±.04，六个单轴 ID；禁推算角与观察保持。|9|
|ww_win_dd|p_win∈{.64,.66,.68} × p_dd∈{.56,.58,.60}；另外固定两 p 为 P0 单轴 ev_win∈{-.06,-.02} 或 ev_dd∈{-.02,.02}；既有赔率、haircut、cap、去重红线不动。双平估价及实际价两账，负 EV 允许域只是研究旋钮，最终真价护栏不过不晋升。|13|
|jc_big5_2x1|p_min∈{.33,.35,.37} × ev_min∈{-.10,-.08,-.06}；leg≥1.25、ticket2–2.7、无单平、cap1、官方价格锁死。|9|
|zc_leadgen|两子型各自 top_frac∈{.45,.50,.55}；仅用过去 OOF 按原算法从训练 top_frac 映射 cut，禁止直接对未来期强行补量。预算1296/6144、票数4/1、黄金期锁定。各自三档、不得联合 Cartesian。|各3|

网格是**建议的预注册实验参数，不是验证过的线上阈**。若源规则/失败总账明确禁止其中某 ID，S0 在任何结果前同删双方、登记合法集合；不能事后替换。先比较同 A/B K=1 vs 上表 K 的策略自由度负控，不得以 B 后续加档救失败。group 偏移仅用于原本允许正式玩法，不扩大市场清单。候选统一模型级最多一个自由系数另按 §5 预注册计入家族预算。

### 3.3 Nested Walk-Forward（36月窗时间单位，季是压力单位）

1. 锁 23/24、24/25、25/26 三 Dev 季，原始36个窗口，以 manifest 的实际 fit/cal/valid 时间为准。每月 T：训练标签严格成熟且 fit_cutoff<T；按原生尾部20%轮次另存 calibration OOF、自参考标尺；不能把训练末尾的 in-sample 分拿作 cal。cal_end<T，valid 的特征/quote at as-of。跨折同 fixture/组/期清除；附加 embargo 一销售周，实际跨期成熟按更严者。
2. 第一完整 Dev 季 warm-up；其裸分及固定 P0 三季仍报，但不充作独立策略验证。后续 outer 月窗 T 只测一次；inner 只读 T 前已成熟的最近12个可用月窗，前段6窗预热，后6窗分连续3个双月折。每折策略/标尺拟合只在折前，结算成熟后计算成绩。缺3折用 P0 并标 insufficient。若已有合法更早历史仍不得冒充独立 Dev，只作 warm-up 证据。训练与 inner 适配不得共用外窗标签。
3. inner 每臂每个 η 计算分季/分块风险，先删硬失败，再做本线字典序主目标。对当前比较分量以该 lane 的最小实际意义 δ 标准化：
   `J(η)=gain(η)/δ - SE_block(gain(η)/δ) - 0.25*d(η)`，d 为非零旋钮轴数（最多2）。前一北极星达非劣才比较后一项，不能加权相抵。相同主尺的不确定区间内取离 P0 最近者，policy_id 稳定打破并列。
4. plateau：每个启用轴至少一个合法单步邻居；在3个 inner 双月块至少2块中心及邻居共同过风险且主指标差≤δ；所有实际合法邻居≥2/3守护栏。对单轴端点不得因只有一个邻居误称宽平台，同时要求基线方向一致。多个平台取最少 d 后最靠 P0。没有平台返回 P0，不降要求，不补格。早盘/临场独立决定策略。
5. outer 冻结后运行生产 L1–L3，只有结果成熟才结算；固定 K 对照仅裸分诊断，同赛季共同可资格全集，按比赛合并，K 预注册，不根据候选自然量动态改。自然出单按各自合法策略产生，按 C=共同/N=新增/R=移除、同键但价格/发行内容变动另列。大表静默归档。
6. L2 预算筛选固定真实月窗的早/中/晚（预注册每季3窗），**不是季度代理训练**；无重训挑战可直接全36窗聚合。L3 必须原生36月窗＋双 seed 的同种子公平对照及实际部署 ensemble 复验；L2 阳性不晋升。三季已看历史家族选择误差无法靠 nested 消灭；26/27 全段 stress_seen 物理隔离，不参与 fit/scale/grid/排序/方向选择/alpha，不作独立阳性证据。只能揭示失败，不因压力季输而改权再试。
7. 前瞻固定起止、样本功效与候选清单；默认 27/28 下一完全未使用赛季开始，至少16成熟销售周、统计功效事先≥80%，各 lane 达样本门。可按用户签字允许注册以后真正未见 26/27 波次作独立前瞻验收，但任何已看/重复更新部分排除，仍完全不调参。中途只可为安全暂停并判不足/失败，不按盈亏延长停表；原本的现役维护/正常月更不因新挑战阻断。

### 3.4 五线北极星、单位和状态机

结算以现役 golden fixtures 复核；非彩票 pure_unit={1,.5,0,-.5,-1}；real HK return 正份乘 hk、负份按本金；void 独列不计，push 进入不败分母、去走胜率另列，明确半输赢分类；不败率的现役定义不另造。日级 DD 以北京时间 sales_day 聚合含初始0；报告平注与真实现役 stake 视图，不用加仓伪装模型增量。使用 sales-week block bootstrap 2000次、成对共享 index，竞彩同组/跨组共享比赛的同一销售块，传足同一期完整，禁止把行/正反方向/票条当独立样本。多候选/多线家族 Holm 控 FWER=.05；单侧95%界、主目标达到 δ 点值且改善下界>0，非劣界也必须过，必要指标缺失 INVALID。以下是拟冻结风险契约（依据现役 lane profile；补齐缺项）：

|lane|北极星顺序、非劣与优势线|
|---|---|
|big5_live|不败 Δ≥-.20pp；去走 Δ≥-.30pp；日级 pure DD增≤1u、最长连黑增≤1、连亏日不增；累计纯 unit 不降，真水 ROI≥0；优势为不败≥+.30pp 或在不败非劣后纯 unit/成熟周≥+.10u。每个 Dev 季不败≥55%、pure亏损不低于-10u；N 真价新增不败单侧下界≥55%且净额下界≥0。|
|big5_early|不败 Δ≥-.30pp、去走 Δ≥-.30pp，日级pure DD增≤.5u、连黑/连亏日不增、真水 ROI≥0；优先不败改善≥.30pp，守稳后允许合资格自然覆盖/出单≥+5%，N 同 live 边际要求。不得牺牲质量硬凑覆盖。|
|ww_win_dd|WIN/DD 分型及固定混合权重命中主尺，Δ≥-.30pp，优势≥+.50pp，日低分位不恶化>1pp、最长连不中增≤1、真水 ROI≥0（估价另列）；空轮不计0%，分母已结算；新单边际也需命中/真实收益非劣。|
|jc_big5_2x1|每组模拟¥1000官方实赔净收益，Δ净收益≥0，日级 DD 不增，优势≥¥100/成熟销售周且比较相同发行时间/投注金额；命中辅助。退款、void 和每组成本必须完整，暴露和新增组分账。|
|zc_leadgen|任9/14 分开：黄金期中奖率不降、连不中不增、每中奖一期成本不增、固定预算、全部可发行黄金期覆盖不降；主指标优势≥1pp，或主指标严格非劣且成本有明确正向改善。已结算发行黄金期中奖/分母、全部可发行期中奖/分母同时展示；无中奖成本不可估而非0。不允许合并子型抵消、未改子型逐期 hash 不变。|

门槛数值若与本机经签字的现役定义冲突，S0 先根据源码和业务契约纠正并固定，不能看候选结果才动。最低有效正式样本：五大/WW 各≥200、≥16周、N≥50才单独估边际；JC≥40组；ZC 每子型≥30成熟黄金期、有中奖样本。原型期功效不足允许诚实缺证据，不硬凑。主指标选择、风险次序固定，不发跨线总分。裸分门：高分固定 anchor proper loss 不恶化>.001，等 K 不败不劣于-.50pp、三 Dev 季至少2季满足非劣，模型专项目标另见 §5。不能用全池低分区好转补高分区败。

判词短路、互斥：
`INVALID`（证据/时间/预算/报价/schema/收据不合规）→
`REJECT_CLOSED_FAMILY`（禁止新实验重开；历史回归测试不靠此条通过）→
`INSUFFICIENT_EVIDENCE`（缺成熟样本/功效/可比较 support）→
`REJECT_MODEL`（裸分硬败）→
`REJECT_POLICY`（公平适配后任一风险或北极星硬败）→
`NO_CHANGE`（实质无改进）→
`DEV_ONLY`（开发过但未独立验证）→
`PASS_SHADOW`（前瞻过，待唯一发布审批）→
`READY_FOR_RELEASE`（L4真实夹具/兼容/资源合格且签字）。 
若点值无法确认且区间跨非劣/优势线，INSUFFICIENT 而不是 PASS；如果历史反例硬败已可确定，不可用欠功效逃避 REJECT。任何已知开放季表现不能将 NO_CHANGE 升成 PASS。各 lane 分别裁决，不自动触发重训或发布。

### 3.5 防作弊最小验收

- T01 安慰剂：固定1000 seeds，完整重跑裸分、inner 选优、outer、家族校正、状态机。候选相对 A 的新增信号以 fixture/销售周完整块在同联赛/季/玩法/价格支持集置换，双方向同行、同场联合玩法不拆；JC 组、ZC 期不可拆；必要时在同块 cyclic shift 保留自相关，无法合理交换则不足。A、报价、结算、时间固定。以“任何 lane/候选假通过”计家族错误；要求观测≤3% 且单侧95% Clopper-Pearson 上界≤5%；若不达，冻结引擎，不看原候选调阈；必须独立负控再验。千次计算只本地。
- T02 真实历史负控：原 M2 四混训臂＋八档专武（同月度原始基线）、主线 CatBoost 原始 OOF/报告/数据与原有政策重放。**收据齐全时100% REJECT_MODEL 或 REJECT_POLICY**。不准 hardcode 名称、用黑名单捷径、用缺字段 INVALID 或删除失败行冒充统计 REJECT；产物不全则 BLOCKED、列缺项，不能宣称100%已达成。已结案仅作只读负控，绝不重训寻找反胜。
- T03 收据攻击：裸 passed=true 但底层数据错、JC 无DD、WW ROI 缺、ZC 一型输另一型赢、重复窗不同 ID、26/27 混入、late fetched_at、缺反面、伪 observed、derived 填真价、ref fallback、A/B grid 不等、反复 seed、任意丢失成熟场。断言所有相应 INVALID/REJECT、无 PASS。控制复杂度 K=1/完整网格：只提升 inner 而 outer 不过则回 P0，不能继续扫。
- T04 正控：只用预制合成数据，注入可识别的强信号、合法收益/命中改善，确保裁判不是“所有候选一律 REJECT”的空实现；通过率功效≥80%。正控不能替代真实证据。所有 test 原始随机种子和失败 trace 固化。

**主理人极简裁决单（每线一次、不超过8行；不是实验结果示例）**：

```text
1 [ID | lane | VERDICT] 下一步唯一动作
2 证据：base SHA / 成熟周(期) / 是否独立 / 资格通过
3 主尺：A/P0 → A* → B* ｜差值及校正下界
4 风险：最紧护栏/日DD/连黑/成本 ｜通过或唯一失败
5 自然量：C/N/R、真价新增质量/估价隔离
6 裸分：等K/高分区非劣、三季方向；A/B 实际预算 K/K
7 压力季：只读/未用调参；独立验收固定终点
8 审计收据：manifest/hash/大表路径
```

归档目录 `runs/<exp_id>/{manifest.json,sha256.json,fold_receipts.parquet,policy_grid.parquet,raw_scores.parquet,decisions.parquet,settlement.parquet,paired_tests.json,placebo.json,negative_controls.json,decision_card.md,full_report.md}`；15列、逐季明细、九切片、waterfall、LOO、大表不发主理人，仍完整可追溯。exp 是唯一写裁决入口。

## 4. 跨季漂移：三账、四因子、低自由度防线

### 4.1 数学输出不混用

依 raw_oof_store 与 antisym，对每个视角 v、族 f 的双边评分：
`d_vf=(f(side)-f(opp))/2`，
`z_vf=clip(d_vf/σ_vf, -3,3)`，
`s_v=Σ_f a_f z_vf / Σ_f a_f`，
现役 `S=score_raw_odd=(1/6)Σ_v s_v`。每个 σ 由其冻结校准尾、component 和域生成；不能用当日 valid SD 代替。多个 component 按现役权重组合，不把早临族权重混合。
zpen 用 peer 对应组尺度和同场关系，形式 `P=σ_group*mean(S_peer/σ_peer_group)`、`T=S-γ max(0,S-P)`（具体 pair/group/target_team、skip 原源码为准，缺 peer 不补）。γ=.15/.30；政策分 T 不一定反号，
`score_post_odd=(T_+-T_-)/2`，
`penalty_even=-(T_++T_-)/2`。
改 view/λ 要重算对应冻结 group scales 与冲突，不用旧扣分冒充新策略。纯排序用原分，不直接称概率。

双边同合同真实港水 h1,h2：
`q_1=(1/(1+h1))/(1/(1+h1)+1/(1+h2))`。它是可识别的二向去水锚，而非完整亚洲盘五态概率；整数/四分盘含边界时，必须有冻结且共同的条件边界分布/五态模型才可评真实期望。五态 p=(FW,HW,P,HL,FL)，
`EV_h=h*(pFW+.5*pHW)-(pFL+.5*pHL)`；
`E[pure]=pFW+.5*pHW-.5*pHL-pFL`。
推算价、无对边、估计边界、不成熟标签单独标记，不能将 q 填入五态充作 EV。主线保留 Z 排名，概率只做市场残差与尾部诊断；E2/V4.0 已否决直接概率接管。单参数锚不强行恢复旧单量，也不依临场同盘跨庄择优。

### 4.2 三账的数据与四因子诊断

1. **O 机会/数据账**（未选也记录）：eligible fixture/issue 母集、真价存在、双边可配、as-of/source/freshness、必需特征与伤停/裁判质量、R5、HK 与 quote_kind、门级通过/拒绝、abs(skew)、market line/价格变化、raw 与 post 分位、ref hash。按轨道×销售日×品类×联赛×round_band×源分层，阶段母集不随缺失缩小。
2. **Q 质量账**（成熟后）：每个未筛选的合法候选的市场 baseline、固定原模型分与固定校准 p、条件去水 logloss/Brier、配对 market uplift、rank IC（原报告口径）及对市场残差的 rank IC、固定 incumbent 高分区≥1.80 的 proper loss、共同等覆盖率及相同价格带结果。未成熟不当负样本。概率对照仅非边界二态或有可信共同五态的样本。
3. **R 兑现/风险账**：原决策（C/N/R、选择理由、价格/stake）与真实可核对结算、日纯unit/真水净额、连黑/回撤、期数/成本、未发时的固定影子反事实。原单账永不被风险过滤重写；没有真价只报模拟。

对每一波次，发行量写成完整选择函数 `N·r_quote·r_exec·r_score·r_select + 空场补漏项`。定义 D=供给/抓取可用性，M=市场条件（同源线位/hk/q/overround/abs(skew)/赛前距离），S=raw/penalty 分布与标尺，C=条件质量。先按相同 round_band、品类、source、报价类别、价格带做重叠样本 matching 或截断重权；保存 support 覆盖、有效 n 与不可识别比例。对 D/M/S 的量差在共同完整 match vector 上做 2^3 替换（保持同场 cap/相关结构），以全部排列 Shapley 平均给贡献；这只是标准化关联分解，不把 C 当作无依据的剩余差。C 用独立成熟质量对照：
`U_t=E[L(q,Y)-L(p_frozen,Y)]`，
`I_t=corr_rank(S,Y-E_market[Y])`（后者须有可识别市场期望），按同价带共同基准；`ΔU,ΔI` 的成对周块 CI，以及固定高分区与等覆盖率。无共同支持或 q/成熟标签不足就输出 UNKNOWN/MIXED，不能数学上宣称仅四因子可唯一因果识别。

|因子|必要证据 / 反事实|动作|
|---|---|---|
|D 数据抓取|真实母集覆盖或配对、as-of、关键字段/训练schema明显失常；同轮次/同源控制；冻结旧快照能恢复或确认断源。|相关 lane HOLD/MISSING，告警抓取；冻结其他线，不改阈不重训。|
|M 市场压缩|供给正常，匹配支持内价格/盘口与 abs(skew) 变，市场条件化后兑现和增量可赚空间的置信证据下降。|允许量缩；不以分位、最低数量、跨庄或新类别凑数；不把 abs(skew) 单项下降等同无 α。|
|S 标尺漂移|共同市场条件 raw/阈值通过大变，但 fixed-tail U、I 与等覆盖排序仍非劣，排除 D/C 且无可证 M 压缩；原尺度反事实解释掉主要越线变化。|仅启动单参数影子锚；无确证先不动。|
|C 真实腐坏|供给正常、条件市场共同支持，固定高分区 market uplift/残差 rank IC 持续不劣失败，非单周盈亏；同覆盖量也失去市场增量。|模型退位候选、同配方本地刷新/前瞻 challenger；不自动上线或对某品类砍单。|

### 4.3 固定报警和行动规则

先 S0 用冻结历史评估可识别支持，建立同阶段基准；波次必需 schema/hash/时间/price_origin 硬故障即时 lane-specific HOLD。建议每4个不重叠成熟销售周且≥100同键作一次预警，8周≥200用于确认，26周≥600长窗用于慢腐坏；按实际 n/power 不足 UNKNOWN，不反复缩窗。供给下降≥20%或关键缺率升≥10pp先查 D；raw MAD/P90 比出 [.8,1.25] 或阈值通过率降≥30%报 S 观察。S-only 还需市场/质量非劣下界通过：ΔU≥-.001（loss单位），ΔI≥-.005，固定高分质量与等覆盖率同向；不满足不自动重标。供给正常且连续2个不重叠成熟块的 tail U 上界≤0 或相对冻结基准显著跌（并且 ΔI 上界<-.005），才进入 MODEL_REVIEW；不得因模型 q 校准未知直接判死。已知健康报告开放季牌 abs(skew) 与通过率下降，只能作 D/M/S/C 联合假说，不能自动降门槛。

- **慢腐坏**：保留现役月更/时间衰减机制，`w_i=decay^(age_i-1)/mean(w)`，临场 .991 约77相对轮半衰，早盘1；确认实际成熟截止、覆盖、effective n=`(Σw)^2/Σw²`、ref_scales/标签版本。旧已否早盘 .991、分玩法衰减、半月/开季加速不再开。仅 C 确认或按现役维护契约触发同 recipe 新包影子，现役/新包同口径复验，不能因月更自动迁入新超参。
- **突变偏移**：先保存受影响波次，查数据或规则/线位结构；D硬错暂停故障 lane；M/S/C 分辨后执行相应动作，不拿漂移统计当单场硬 veto。只有已证数据不可靠/独立风险预算耗尽才暂停发行。
- **短期方差**：以成熟周整块 bootstrap 估计日 DD、连黑的95/99%参考包络，95%告警、99%暂停新增风险并交人工风险契约；绝不跟着短期输赢增加 stake、反向追损、删除某玩法。若选择启用，按固定每场/日/跨产品共享比赛 exposure 上限，在下单前限制总新增暴露，不挑后见红单。暂停线的原始模型仍影子打分/完整结算。风险限额是主理人的绝对可承受损失，不从 Dev 反向挑到最好 ROI；真实收益无保证。

## 5. 模型天花板与只准三条研究队列

在既有数据边界内，真正优势是六族非同质残差＋六视角的偏差/方差平衡，盘口结构、比分方向/球队状态的条件排序，以及校准尾部避免 batch 尺度假象；旧牌顺风与真/推算报价差有相当解释力。free/owned 数据缺稳定逐事件和真实时点，当前弱信号 IC 量级不代表可以再加树/超参提高收益。无法用已看三季精确量化距离信息论天花板；必须用同真价、固定市场基线、未来独立数据评估 residual。现役扩展55列和先验保持，不另开 X55 升级第四路线。

三个原型均在本地，前置 S0–S5、T01–T04 过。以下所有数值是**实验注册/验收规范**，未实测。CLI 是待实现入口，不是假装现在能执行的命令。执行人须先实现 manifest schema、unit fixtures、verify 和真实输入解析，之后运行：
```sh
python scripts/exp.py freeze --manifest research/specs/v35/freeze.json
python scripts/exp.py aa --manifest research/specs/v35/lanes-aa.json
python scripts/exp.py adapt --manifest research/specs/v35/policy-budget.json
python scripts/exp.py placebo --manifest research/specs/v35/negative-controls.json
python scripts/exp.py adapt --manifest research/specs/v35/p1-l1c.json
python scripts/exp.py drift-replay --manifest research/specs/v35/p2-tail-scale.json
python scripts/exp.py adapt --manifest research/specs/v35/p3-cross-orthogonal.json
python scripts/exp.py verify --manifest research/specs/v35/final.json
```
所有 manifest 是施工产物：字段必须至少含 exp_id、lane、base_commit、snapshot/model/cal/feature/policy hashes、windows与cutoffs、price eligibility、K/grid、seeds、candidate_family、objectives/δ/risk/multiplicity、fixed_end、output_dir。缺原始输入 BLOCKED，不造假数据。

### P1. L1c 收缩混权：最高胜率、零重训（先验证现役早临 A/A）

输入：36窗 valid/cal 的逐 view×family 双方向 raw dual，真实各轨训练组件/族权重、冻结标尺、pair keys、现役政策及同真报价/成熟标签。先对 `A=(5B+C)/6` 在原探针等权复现 max error≤1e-12；再用早盘 tree75、临场现役等权从实际 component 重算，w=1/6 对各自真实部署 A/A 100%（离线可比 keys）；若不等价停查数据/族权，不试权重。

`S_w=(1-w)B_noL1c+w C_onlyL1c`。A=1/6；候选 w∈{1/12,1/8,1/4}（一轨一全局 w，四档含 A 预注册，不分别按球/角/牌或联赛调）。w=0/1 仅解释诊断，不准晋级，特别是去 L1c 不能从开放季回推。每 component 对 weighted cal dual 重算 group scale、family_std、同批 zpen；w=1/6 保持原聚合路径和原结果，避免计算顺序新误差。B 各固定 w 同样 §3 等预算适配，family 校正含三候选；不得扫更细。门：固定尾部 proper loss/IC 不劣、同 K 三季至少2季非劣且最差季守线，最终自然策略同时胜 A* 和 A/P0 的北极星/风险；真正前瞻过方可换轨。开放季 IC A>B 是压力风险，不据它选择下一 w；失败维持1/6。默认研究优先 1/12，非事先宣称赢家。

### P2. 尾部对齐结算诊断＋单参数尺度锚（不做 EV 排名替换）

P2a 概率诊断：输入同合同 q、冻结原 S/T、成熟 settlement、固定 incumbent 高分区 score≥1.80，按盘口边界分层。A 市场去水 q 与现役冻结校准对照；B `logit(p)=logit(q)+β*S_odd`，β≥0、固定 L2=1、仅一系数、无玩法/联赛截距；只在前缀成熟数据上，以固定 anchor 高分区拟合/测试，低分区不优化。若需五态 EV，双方共享冻结边界头；不可识别则只做非边界 proper loss，禁止执行含边界 EV。**B 不重排、不删原正式单、不单独加仓**，原键 hash=100%；仅记录候选诊断净边际与原本单，避免 E2/V4.0 的高分败局。通过：固定高分配对 ΔNLL 上界<0 且点改善≥.001、全池 ΔNLL≤.001非劣、同季2/3方向一致，可靠性/EV 偏差无硬败。不能在低分区好转补高分恶化；不过继续原分与市场 baseline。即使通过只准旁路 Q 账，若未来想作成本门须另立产品假设/实证，本轮不做。

P2b 尺度影子：固定前8成熟周、≥200同键，按同源/round/market support 对比 frozen reference MAD；仅 S-only 通过 §4.3 时计算全轨唯一
`λ=clip(MAD_ref/MAD_past,.90,1.10)`；
A λ=1、B λ如上（无条件时自动回1），`S'_odd=λ S_odd` 并重算 zpen，保持 absolute policy 质量门和冻结匹配价，不能逐 market λ、不能强行补历史数量、不能以滚动 percentile 自填 cap。B 仅影子，固定窗口/上下界不搜索；新过门单独审新增真水净额下界、不败下界、尾部 U/I 及日风险。若空间压缩/腐坏/混杂不启动。试验 §3 不全过则 λ=1。

T05 合成可识别夹具：同向乘 .95/1.05 的纯分数尺度变动（逆变换在 cap 内），预期 raw 排序100%保持、重标后越线/决策≥99%恢复（严格线位浮点边界单测）；更大 .8 缩放的逆变换超 cap，**只报警/保留 λ=1 或有界影子，不要求恢复90%单量**；分别注入20%缺数、仅价带收缩、条件标签/增量翻转、短期连黑，断言无尺度自动激活；D lane HOLD，M 不补量，C 评审，连黑只风险动作。混杂不能识别必须 UNKNOWN；不能利用合成标签证明真实效果。真实回放 §3 与未来前瞻全过才可申请使用 λ，旧原分及账仍保留。

### P3. 跨品类正交增量：仅两路、一次验证，不升级大联合头

使用 [跨品类原始报告](../experiments/EXP-V34-CROSS-MARKET-L1/report.md) 的候选方向与原始共场双向 OOF：临场让球→球队角（固定方向按原实验）及球大→牌反向；早盘只在同一早盘 as-of 有上述合法输入时按原报告单路复核，不复活早盘失败 K1。A 原分；B1 仅角残差、B2 仅牌反向残差，不合臂扫系数。输入必须同源同 as-of、真实价格、合法正式宇宙、原始 maturity；禁止异时点 19:00−closing、同品类盘口代数、WW/JC X55 回灌。

对每一路，前缀内冻结 `g_hat`：用目标自身分、q/线位/hk、季/联赛/round_band 作固定 ridge(α=1) 回归源信号，不使用当前场结果。取正交残差 `r=g_source-g_hat(context)`，由前缀 SD 缩放并 clip[-3,3]，做换边奇对称投影；候选 `S'=S+βr`，方向固定、β∈[0,.15] 单非负系数（L2=1，训练前缀拟合一次，不扫），冻结 cal scales 重算 zpen。同一路只一个系数，不能给不同联赛截距或权重。Gate-0：确认两路原历史输入/方向/对照，近季衰减公开；任一异时点/不可配即封存。L1：共同 tail residual increment proper/Rank IC 方向至少2/3季一致、固定高分 Δloss 非劣≤.001；L2 真实月窗筛；L3 全36窗双seed公平策略、风险与未来前瞻全过。任何一路不通过不找邻近系数；两路均过也不在本轮合并，防联合复杂度偷渡。默认未通过就永久封存 P3；不称 3×3 全玩法联合建模。比 P1/P2 成本高，排最后。

### 永久止损索引（不改名字重开）

M2 联训补五大四臂、八档专武及混权；静态 league bias H1；主线 CatBoost/HPO（WW现役 CatBoost 合法）；独立角球拆训/专项注入、已否跨玩法路和同品类代数投影；同盘跨庄择优 X1、X2 重复55+prior、55列反补主线、删 tm 特征；旧牌强上漂/球角硬漂移、6h 避雷针、A8-30、空场分位漏斗、同场角换牌、多单 cap、六族分歧/top1-top2、旧 H0+F2 概率 VIP、E2/V4.0 替代高分排名、早盘 .991/分市场衰减/半月开季加速。对手诱牌、11v11 连角回补字段不作赛前特征。以失败总账为完整权威，若有冲突以已关闭结论为先，不借更名重试。继续保留历史代码/报告/OOF/包作为只读证据。

## 6. 十二联赛最终去留（唯一建议②，带退出线）

纯五大冻结底座：训练 league universe、标签、feature fit/standardizer、校准 tail/ref_scales、超参搜索、发布 artifact 均不可读取 M2/ZC 样本；schema 合法 fixture 可以共享 MatchState。ZC 继续官方赛事覆盖（含次级），原5feat/票型策略与其 own OOF 保持；不是强制将五大模型灌入 ZC。M2 全外盘关闭，唯一真牌资格试验完成一次即止；没有可信净收益/工时则不默认新线。工程单向：
`Frozen Big5 scorer + L1 MatchState → optional M2 adapter`，不向 L2 training 回边。M2 包不能改变任一五大 hash。实际部署不上第六线、不加服务/定时器/数据源、不增加日常值守。

M1 最小一次资格：12联赛历史中 M2 仅严格真实全场牌（七次级按原样本，数据不足不填），同源同线双边、R5、hk≥.76、可靠 as-of、结果成熟，排除派生。用每月冻结 Big5 模型逐时间打分，禁止拿 2026 年最终包回算早期样本当 OOF；Big5 train/cal/scale 完全未见 M2。A0 市场 q/不启用外盘；A1 冻结 Big5 原分和原策略（不单独调联赛）；B 仅一全 M2 斜率 `logit(p)-logit(q)=β*S_frozen`，β≥0、L2=1、前缀拟合，不设 league intercept、不反哺。先同量比较固定高分区增量，再按同一个事前绝对规则评估真价净额，可信五态不可得则概率仅诊断且不进入 EV 策略。使用真实现役 Z 阈作为 A1；B 若要在 A1 正式键中用成本过滤，须在 manifest 只指定 EV≥0、边界同模型、保持原排名、不新增单，B 必须同时胜 A1 与零启用 A0。否则只是一参数诊断，不假装变成交易政策。

硬门：历史同月 Dev 每季≥30真牌结算、3/3 正净额，固定高分市场增量配对下界>0、B 对 A1 实质非劣且真价模拟总净额下界>0、日DD/连黑守预注册五大真价风险界，不能以减少到极少单刷 ROI。117+15 单只是报告的现有样本，达不到未来功效不得晋升。下一未见期固定至少30成熟周且≥100真牌结算、事前功效≥80%，若不足按一完整季固定终点判不足；不得用开放季15单补样本。增量维护只允许一个纯 adapter、每月维护≤2小时、日 P95额外开销≤5%且不影响五大截止；无需新源/采集/daemon。净收益效率＝未来模拟净收益单侧下界扣可核实的新增成本，除实际新增维护小时（最小分母1小时，不宣称实际利润）。任一门不过关闭 M2 外盘试验永久不重启，ZC与五大保持。即使过，也只给单独产品提案，不自动新增线上 lane。四季正样本太小、选后偏差太大，不足以证明维护复杂度值得。

## 7. 主理人一次性拍板（只留不可由实验决定的五条）

1. **报价口径**：A 保留现役显示，严格真价/估价分账，新研究只真价（推荐，保障无损迁移）；B 迁移完成后另案把对外正式改为真价 only，接受可能缩量。不允许在 A/A 内偷偷改变。
2. **量与准冲突**：A 不败、稳定优先，空间没了接受减量，机会不足不凑（推荐）；B 明确覆盖为产品第一指标，但只能重注册新风险契约、不得突破真价/cap红线。不允许临时改权重救冠军。
3. **风险与故障展示**：A 按 §4 风险预算、95%警告/99%暂停新增暴露，故障线保留上一次且标过期（推荐，需用户填写每场/日/跨产品绝对风险单位上限）；B 仅给模拟风险警报、不自动改暴露，故障线隐藏新内容历史可查。两者皆不连坐、不追损、不伪发。未填写风险上限则不启用自动新增暴露限制，仅保持现役规则和警报。
4. **未见证据时间**：A 27/28 完全未使用季固定16周起跑、功效和各线样本达标才晋升（推荐）；B 明确签署后未见的26/27未来波次可作一次固定独立验证（严禁用已看样本或调参），相同功效门，不足继续现役。工程迁移不等这个时间。
5. **M2 维护预算**：A ②保留 ZC、仅一次 M1 真牌离线资格、≤2h/月维护，未过即封、不自动开第六线（推荐）；B 保留 ZC、外盘 M2 完全封存，连 M1 也不做。

**签署后冻结**：记录 choices、签署 UTC、本文 SHA、代码/数据/包/策略哈希、lane profiles、风险限额、manifest 与候选家族 ID。所有其余技术选择执行实验自动判，不再手工看15列表。建议 A/A/A/A/A；其中风险绝对上限仍须用户给值。代理从 S0 开始，任何阶段 BLOCKED 就停在未切影子，当前 V3.4 仍正常。交付物为本文件；所有新接口、阈值试验、回放/统计/资源达标须由本地代理实际完成验证，不能将“原型规范”写成“实验已通过”。
