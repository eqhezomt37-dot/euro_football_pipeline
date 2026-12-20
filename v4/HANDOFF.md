# V4 重构接手手册

## 当前接手入口（2026-12-20）

**先读 [详细执行手册](EXECUTION_PLAN.md)**：逐节点前置、验收合同、决策覆盖及 Persistent 循环。再读根/V4 AGENTS、DECISIONS、MASTER_PLAN、ARCHITECTURE。全部 32 份 V4 实证文件见[证据索引](evidence/README.md)；旧检查点保留原始记录，当前状态以本入口和对应最新证据为准。

**当前基线**：实际检出目录 `D:\euro_football_pipeline`（分支 `refactor/v4-clean-architecture`；`main` 与 `active.json` 保持冻结不动）。最新无缓存回归 **367 passed + 42 subtests passed**（含看板 4 passed、文档契约 10 passed）；`python -B -u -m v4 doctor` 为 `CONFIG_OK_ONLY`。

**总控看板与本轮收官结果**：
- **单页可视化总控看板**：支持静态打开 `D:\euro_football_pipeline\output\v4\v4_board.html` 与本地只读实时模式 `python -B -u scripts/render_v4_board.py --serve`（仅监听 `127.0.0.1:8765`，含手动刷新 / 5s 自动刷新与本机进程/收据/脏文件/已 fetch 远端分支只读全局监控）；已修复 `node_status()` 正文误判 Bug（M0.03 归回 `PASS`）。
- **M3 预注册与云端 Dot 6 轨合入**：用户已拍板「M3 防穷举 6 条预注册规矩」（Dev 四季分层与 `26/27` 压测隔离、每组 4–6 臂预算、北极星与 90%/80% 观察线、五线独立主尺、三波次顺序）；云端 Dot 6 轨零数据骨架与单测（`origin/dot/v4-cloud-m3-prep-20261220` @ `d966b1c`，含 `v4/configs/m3_preregistration.yaml` 等 14 个文件）已合入 `2accf92`；并已按最新口径对齐 `m3_preregistration.yaml` / `m3_protocol.py`：明确按 **`(league, market)` 存在真实 `legal_quote`** 准入（不因默认年份一刀切丢弃早期已有真盘的联赛、双臂对比强制共同有效分母），显式区分「必过代码实活门禁（M2.06/M2.07/M2.08）」与「已登记不挡 M3.01 的历史外部例外（M0.08/M2.01/M2.03/M2.04）」，维持 `2026-27`（含补拉 60 场角球）仅作暴露压测严禁训练/选参，以及 JC `2×1` 主尺 `returns → stability`（命中率仅诊断）与五大主线 `accuracy → stability → returns` 的区分。
- **M3 前三轨本机真数据收口**（见 [三轨收口实证](evidence/20261220_m2_pre_m3_closure.md)）：
  - **M2.05 Polars 72 窗全量等价 `PASS`**：Early 36 窗 + Live proxy 36 窗（每轨 217,140 行，排除 `26/27`）逐窗主键、顺序、类型、Null 与数值全一致，最大误差 `0.0`；Polars 读入快 8.8–13.7 倍、内存省 41–44%。
  - **M2.02 赔率展开扩样 `PASS`**：五大四季 103 场、10 市场、16,517 条 tick（含 30 个 `> 2^31` 大 ID）行数完全守恒，UTC/四分之一盘/冲突与开球标记全过。
  - **M2.06/M2.07 先截断特征核心与五线目标配方**：`v4/features_asof.py` 已落地统一按 `cutoff_1900_utc` 先截断再计算核心（120 场英超实测排除 70 场滞后完赛影响，换帅/FIFA 退回 T-1 标 `KNOWN_ARCHIVE_PROXY`）；`v4/sample_recipe.py` 已补齐显式 `label_ready_source`、`prepare_jc_fold` 与 `prepare_zc_fold`（隔离未来滚存），12-12 JC 实票与 ZC 26183 期 14 场对账一致。
  - **M2.08 原生模型族适配器与确定性序列化 `PASS`**（见 [M2.08 实证](evidence/20261220_m208_adapter_repro.md)）：`v4/model_adapters.py` 落地 Logistic/Ridge/LightGBM/XGBoost/CatBoost 单线程适配器与无 pickle 可校验 JSON artifact，`FittedRun.save_artifacts()` 已接入；英超三季 760 行切片固定 seed `37` 独立拟合两次，三族 `fit_sha` 与 artifact 字节 SHA-256 全一致，raw/prob/reload 误差均为 `0.0`。
  - **M1 冻结 36 窗真数据集成**：Early / Live J1 标准 15 列、Top-K 双账隔离、Nested Forward + 季级 LOO 及 `26/27` 篡改隔离（Dev 0 变化）全部通过；历史/外部不可逆例外（`M0.08`/`M2.01`/`M2.03`/`M2.04`）已在看板单列「已知例外」不挡进 M3；**挡在 M3.01 前的最后 1 件代码实活（M2.08）已清零**。
- **非五大角球资产与 `26/27` 补拉**：`26/27` 91 场缺口中唯一匹配 72 场，已补入 **60/72**（本轮新增 53 场，剩余 12 场 `network_error` 熔断止损，19 场无唯一 Titan 匹配留空）；`D:\euro_football_pipeline\output\v4\corner_overlay_20261220_nonbig5\` 已重建（`corner_overlay` **18,998 行**、`titan_half_ou_open` **26,026 行**，排除乌龙场 `4267814228`；SQLite `quick_check=ok`）。
- **线上「全维足球」近 30 天黄牌小/客队牌小高黑只读排查**：未发现 `Derived_Star` 双泊松推导/方向/港水 Bug，五大联赛近 30 天场均黄牌 `3.85` 未抬头；低水 `0.76` 门禁与 `card_drift_breaker=null` 均为现役配置（历史消融误拦好单已关闭）；20/22（91%）牌盘占比偏高属短期结构集中，本机缺近 30 天 ECS `live/prod` 明细未定性漂移（严禁拿 `26/27` 调参）。
- **四方协作分工**：侧边对话负责与用户沟通分派；主对话负责总控验收与决策把关；本地 Codex（`gpt-6-luna`，`high`）负责有本地数据/主库/资产依赖的重活；云端 Dot（`GPT-6.2 Sol Ultra`，5–6 轨并行）负责无本地数据依赖的纯代码与协议架子。

**阶段状态**：M0.01–M0.05、M0.07 `PASS`，M0.08 登记为 `已知例外`（150min 终场代理，不挡 M3.01），M0.06 `BLOCKED`（缺完整生产同波次候选档案）。M1.07 `PASS`，M1.02/M1.05 `UNIT_PASS`，M1.01/M1.03/M1.04/M1.06/M1.08 `PARTIAL`（冻结 36 窗主线集成通过，五线全候选完整 A/A 待 M3.01 后闭环）。M2.02、M2.05（72 窗）、M2.07（五线配方）、M2.08（五族适配器与确定性序列化）、M2.09（三窗续跑）均 `PASS`；M2.06 `PARTIAL`（先截断核心已落地，部分细分源合同待补）；M2.01/M2.03/M2.04 登记为 `已知例外`（不挡 M3.01）；M2.10 待全链路最终退出。不得将局部 `PASS` 汇总成阶段 `VERIFIED`。

- **M3.01 五线冻结 B1 基线 `PASS`**（见 [M3.01 五线实证](evidence/20261220_m301_b1_five_lines.md)）：
  - **五大主线 94 窗全量（167.27s，6 进程无损提速）**：`big5_early` Dev 四季（41 窗，115,984 行 / 6,807 场）不败率 **54.45%**（95% CI `[54.33%, 54.57%]`）、Top-25% **61.93%**、纯收益 **+50.5u**、回撤 **33.5u**；`big5_live`（`closing_J1_proxy_not_true_T20`，278,874 行 / 6,866 场）不败率 **53.43%**（95% CI `[53.35%, 53.51%]`）、Top-25% **60.84%**、纯收益 **+364.5u**、回撤 **33.0u**；`2026-27` 5 窗严格独立只读压测。
  - **三条副线全量（1.67s）**：`ww_win_dd` 选单 2,080 命中率 **62.36%**、有效命中日率 **84.31%**；`jc_big5_2x1`（主尺 `returns → stability`）选单 44 票净收益 **-773.8 元**（V3.4 三季 +370.8 元）；`zc_leadgen`（无未来滚存）RJ9 272 黄金期命中率 **5.51%** / 最长不中 43 期、SFC14 243 黄金期命中率 **2.47%** / 最长不中 89 期。
- **M3.02 五线架构价值初筛与全量双 Seed 决赛复核 `PASS`**（见 [M3.02 实证](evidence/20261220_m302_arch_screen_and_finalist.md)）：
  - **已锁入预注册门槛**：五线精确非劣效与覆盖下限已锁入 [v4/configs/m3_preregistration.yaml](configs/m3_preregistration.yaml) 与 [v4/m3_protocol.py](m3_protocol.py)（`locked_after_m3_01`）。
  - **五大主线全量 47 窗 × 双 seed（`37` & `101`）决赛**：**`A4_STD_LGBM_XGB`（折内标准化 Logistic + LightGBM + XGBoost，全市场共享）** 唯一在 Early & Live 双轨 × 双 seed 全部通过门禁（Early Top-25% **68.92%** vs B1 64.04%，+4.88pp；Live Top-25% **65.10%** vs B1 62.00%，+3.10pp，回撤 13.0u 与 B1 持平；全面压倒 `A5_STD_5FAMILY` 且快 2 倍）。`A2_LGBM_ONLY` 早盘极强（69.92%，快 6 倍）保留作早盘备选，Live 因回撤翻倍（25.5u）淘汰；`A5_STD_5FAMILY`（含 CatBoost）及全部 3 个市场拆分方案正式淘汰。
  - **三条副线独立晋级**：`ww_win_dd` 与 `zc_leadgen(RJ9)` 晋级 **`A4_BLEND_LIN_LGBM`**，`jc_big5_2x1`（主尺 `returns → stability`）晋级 **`A1_LOGIT_C01`**（净收益翻正至 `+226.2 元`）。
- **云端 Dot 5 轨工具包合入（`3d69f46`）与 V4 四层文档分工**：已审阅并合入 `origin/dot/v4-cloud-m3-next-pack-20261220`（`m3_03_feature_ablation.py`、`m3_04_window_runner.py`［对齐看板 **M3.05 历史权重周期**］、`features_asof_batch.py`、`m3_eval_fast.py`、`shadow_diff.py` 及 99 项新单测；V4 全量无缓存回归 **834 passed, 42 subtests passed**）。V4 文档严格四层分工：`v4/DECISIONS.md` 只放 D01–D171 设计契约；`v4/evidence/` 存详细实证；[v4/FINDINGS.md](FINDINGS.md) 存已证实结论与淘汰坑位；[research/ledger.csv](../research/ledger.csv) 登记每轮实验摘要（已写入 `EXP-V4-M302-ARCH-FINALIST`）；V3.4 现役 `docs/` 保持只读不动至 M4 上线。
- **M3.03 五大主线特征家族消融 `PASS`（已拍板锁定）**（见 [M3.03 实证](evidence/20261220_m303_feature_ablation.md)）：完成 12 代表窗逐族快筛与 41 有效 Dev 窗 + 5 窗 `2026-27` 只读压测 × 双 seed（`37`/`101`）决赛。用户已正式拍板锁定 **`SLIM_NO_SCHED_COACH_HIST_REF`（早盘 17 维 / 临场 30 维，剔除 `F_SCHED_FIFA + F_COACH + F_HIST_LINE + F_REF_CARD`）** 作为 V4 正式特征配方，保留 `B1` 全量特征（43/54 维）作 M3.11 轻量对照。双轨均值全面领先 B1：Early Top-25% **70.09%**（`+1.18pp`、DD `10.50u`、提速 `2×`、`26/27` `71.85%`），Live Top-25% **66.58%**（`+1.49pp`、DD `10.25u`、提速 `1.5×`）；双轨 `goal/corner/card` 切片 Top-25% 与纯单位收益均正提升。
- **云端 Dot Wave 2 & Wave 3 全量合入（`d07d186` / `b021ebb`）**：M3/M4 全部纯代码契约架子（Wave 1 + 2 + 3）均已审 diff 零冲突合入；全量 54 个测试文件无缓存回归 **1,107 passed, 42 subtests passed**，`v4 doctor` = `CONFIG_OK_ONLY`，0 缓存残留。
- **M2.06 全生态统一特征表构建 `PASS`（8 季 42,537 场真算收口）**：基于只读 `data/europe_football.sqlite3` 与已锁定的 17/30 维配方及 `v4/expanded_domain_contract.py` 完成全生态真算建表（[v4/unified_feature_builder.py](unified_feature_builder.py)，单测 8/8 通过，0 缓存残留）。产物落盘 `output/v4/unified_features/`：`unified_early1900_slim17.parquet`（24.36 MB，718,622 行 / 41,707 场）、`unified_live_slim30.parquet`（34.76 MB，727,784 行 / 42,020 场）及 `manifest.json`，完整覆盖五域（`big5` 含补齐的 `19/20–21/22` 共 13,061 场、`non_big5` 19,345 场、`cup` 4,318 场、`uefa` 3,141 场、`national` 2,155 场）；Big5 `2024-01` 真算对账 `y/unit` 100% 一致，Early 17 维全达 `0.971–1.000`（11 列 `1.0000 / diff=0.0`），Live `ad_event_edge` 达 `0.9700`，Titan 角球 overlay 因 `decision_snapshot_eligible=false` 严格排除。
- **M3.05 纯血五大历史权重周期与扩池定性已正式锁定**（见 [M3.05 与扩池实证](evidence/20261220_m305_expanded_and_history.md)）：Early 锁定 `H_36M_NONE_1M`；Live 双留 `H_36M_NONE_1M` 与 `H_24M_NONE_1M` 进 M3.11（连续 41 窗快检另发现 Live `H_36M_NONE_3M` 直接 PASS，`61.83% / +205.5u / 17 fits`）；`non_big5_secondary`、`cup`、`uefa` 晋级扩池第一梯队，`portugal_eredivisie` 淘汰，`national` 暂缓，五大坚持纯血独立训练；锁定臂含 `cal_tail` 完整 RawOOF 已落盘供 M3.07 零重训。
- **M3.06 真 `T-20` 与 4 项冻结前轻量受控对照全部完成**（见 [M3.06 与前置对照实证](evidence/20261220_m306_and_pre_freeze_controls.md)）：已补 `model_derived` 黑名单与统一表 1X2 记账修复；① TGT：双轨维持 `TGT_UNB`（Live `TGT_3CLS_UNB` 点估计 `62.18% / +207.0u` 记备忘）；② 老特征回检：Live 彻底无遗憾，Early `F_REF_CARD` 无遗憾（`F_HIST_LINE` 小幅回暖 `+0.88pp`）；③ M3.06 真 T-20（13,237 严配对 / 1,471 场）：`real_t20` LL/IC 最优，无真 T-20 历史窗 `j0`/`j3` 全面优于一刀切 `j1`；④ 扩池三强：`live/non_big5_secondary` 升级 `ADD_MASK_PLUS_LEAGUE_OH` 直接 PASS（`62.12% / +204.0u`）。
- **M3.07–M3.11 历史冻结卡已正式标 `HOLD`（仅作历史诊断记录，禁止作为进 M4 依据）**（见 [P0 核查与步骤 1 实证](evidence/20261220_p0_reconciliation_and_step1_t20.md) 与历史快照 [M3.07–M3.11 实证](evidence/20261220_m307_to_m311_finalist_freeze.md)）：
  - **止损原因**：经 P0-1 ~ P0-5 只读复核与云端 Dot 5 轨交叉审计，发现旧 `m3_11_freeze_card.json` 未调用真晋级门禁且依赖多项口径缺陷（旧 `m3_06` 联赛 ID 仅匹配英超且未锁 Bet365 / 缺辅助价继承终盘；旧 `m3_08` 跨季前视且单 seed；旧 `m3_10` 16 维三分类壳子全面失真；旧 6 盘主线未与现役 `all_20` 分来源对决）。
  - **`85aa7d6` 最新 `m3_06` 修复结果**：共用 `unified_feature_builder.LEAGUE_ID_TO_CANONICAL` 且锁 `bet365` 后，五大覆盖恢复至 **95.8%–96.3%**（73,288 行 / 6,864 场）；主账 `j0`（62.18% / +229.0u）vs `j1`（61.77% / +210.5u）paired 95% CI 跨 0（`[-0.94pp, +1.85pp]`），**未正式淘汰 `J1`**。
  - **用户已拍板口径**：① `BTTS` 踢出候选池，聚焦 **`ALL_20`**；② `Derived_Star` 理论派生价允许与真报价统一算实水（保留来源标记）；③ 不再死锁 `17/30` 瘦身（`ALL_20 hk>=0.76` 下 `a4_full 43f/54f` 显著强于 `a4_slim`）；④ 三副线彻底弃用 16F 壳子，**WW/JC 回归现役独立 55F 七档架构、ZC 回归独立 5F 架构（非 55F）**。
- **最新接手唯一主线（取代旧 M3.12+ 临时 runner 路线；严禁提前进入 M4.01–M4.03）**：
  - 保留 V4 公共基础设施（`engine`/`policy`/`eval_protocol`/`executor`/`manifest`/`replay`），**不再新建 `m3_13+` runner**（历史 `m3_01~m3_12` 仅作提取/归档参考）；
  - **第一步 `V4-PARITY`**：1:1 逐键复刻现役 V3.4 五线（Big5 Live 目标：`1,382` 单 / `64.54%` / 纯 `+287.5u` / 实水 `+153.15u` / DD `10.01u`；WW/JC 独立 55F 七档；ZC 独立 5F）；
  - **第二步 四格实验**：`V3.4/V4 模型 × V3.4/裸策略` 零重训拆解 143u 差距；
  - **第三步 单变量 `G0–G9` 阶梯**：收敛到唯一 `executor + eval_protocol` 逐层冻结（优先 `M3.04` 断源、`WGT`、赔率过程特征、真牌数计数头）。

更新日期：2026-12-20（北京时间）。本文件是 `refactor/v4-clean-architecture` 分支的接手入口。先读根目录 [AGENTS.md](../AGENTS.md)、[V4 AGENTS](AGENTS.md)、[总计划](MASTER_PLAN.md)、[决策](DECISIONS.md)，再读本文件与 [V4 架构迁移契约](ARCHITECTURE.md) 及 [ADR-008](../docs/decisions/ADR-008_V4双轨五线与公平策略适配.md)。线上现役、历史决策、已否决实验与补库原始记录见 [根交接手册](../HANDOFF.md) 和 [评估规范](../docs/模型评估与实验规范.md)。本文件只维护 V4 增量任务。

## 1. 接手目标和分支边界

用户希望重建一个低复杂度、可持续迭代的足球预测工程：统一数据/特征定义、训练与评估入口、决策流程；按真实可用时间区分早盘和临场；五条产品分别保留适合自身目标的预测头、策略配置、发布与回滚能力。通过公平实验淘汰冗余视角、模型族、重训频率、失效策略和旧工程路径。任何删减都要有质量、稳定性、覆盖和工程成本证据。现役表现是对照，实验结论决定最终架构。

- 仓库 `eqhezomt37-dot/euro_football_pipeline`，V4 分支 `refactor/v4-clean-architecture`。
- V3.5 冻结基线与历史资产恢复点：`e722333d05def9691d74019e0c254eaf027be471`。
- V4 初始骨架提交：[a57be47](https://github.com/eqhezomt37-dot/euro_football_pipeline/commit/a57be4767c11d2be5d8832c20a67e1b2993f505b)。
- 第一轮归档提交：[fffe4a9](https://github.com/eqhezomt37-dot/euro_football_pipeline/commit/fffe4a9b30bcccef270eb0b00690d70289bbcc9d)。
- V4 是离线研究分支。现役 V3.4、V3.5 分支、main、ECS、ModelScope、生产指针与回滚资产维持原有状态。主理人已确认先推进无本地数据依赖的实施事项，补库完成后共享资产。历史实验结果不得直接视为新 V4 验收结果。

## 2. 当前进度（已实现和已验证分别记账）

2026-12-17 同步共用模块的队名和杯赛补抓（`540122c`）、赛果回查（`5273af9`）及手机导航（`6ef0d02`）。V4 工作区相关回归共 197 项通过，含临时补齐本机冻结包和输出目录后复验的 4 项。后续继续按下表推进离线迁移。

| 事项 | 状态 | 证据与范围 |
| --- | --- | --- |
| V4 五产品语义目录 | 已实现 | [products.json](products.json)，早盘和临场为 legacy replay bridge，WW/JC/ZC 目前仍走 legacy |
| 实验契约与入口 | 已实现 | [contracts.py](contracts.py)、[__main__.py](__main__.py)，doctor、assets 与 screen |
| R2 零训练筛选桥 | 已实现、待真实资产验证 | [replay.py](replay.py) 复用原 RawOOFStore / selector / 评估器，同窗重算 ablation 标尺 |
| 五臂筛选计划 | 已声明 | [architecture_screen.json](plans/architecture_screen.json)，冠军、四视角、三视角、单视角、四视角三族 |
| 历史资产第一轮归档 | 已提交 | 2,392 个已跟踪文件、36,903,280 字节（18 棵 checkpoint 子树及旧生成明细）；归档提交 fffe4a9 的树统计 1,307 个文件、约 34.75 MB。详见 [归档说明](../research/archive/README.md) 及索引 |
| 独立纯契约测试 | 已通过 | 2026-12-16 Linux/Python 3.12 的隔离源码副本，配置与资产预检共 17/17 通过，无数据库 |
| doctor 配置检查 | 已通过 | schema 2 配置语义身份跨 LF/CRLF/BOM，拒绝真实改动，原始字节单独留痕；CONFIG_OK_ONLY |
| assets 只读资产预检 | 已实现、合成测试通过 | [assets.py](assets.py)，两轨底表、36 窗血缘、6 份冻结锁包（五线及回滚）；缺实际资产的云端返回 BLOCKED/exit 2 |
| 归档依赖静态复核 | 已完成静态范围 | 354 份 Python 源码，71 条 ledger 摘要全部存在，已知旧汇总脚本读取两个归档 CSV；见 [归档说明](../research/archive/README.md) |
| 现有公平适配器隔离 | 已加固、合成测试通过 | 复用 `model/policy/auto_adapt.py`，只允许按顺序使用冻结 Dev 季，拒绝开放参考季、重复/乱序季与零 warmup；临场诊断卡不再将 26/27 叫盲测，也不冒称标准 15 列报告 |
| 原有全仓测试、动态归档依赖、完整 OOF 回放 | 未执行 | 需要完整仓库、真实本地资产及资源状态 |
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
python -B -m unittest discover -s tests -p 'test_v4*.py' -v
python -B -m v4 doctor
python -B -m v4 assets --track both
python -B -m pytest -p no:cacheprovider tests/test_doc_contract.py tests/test_eval_benchmark.py tests/test_registry_and_cleanup.py tests/test_v35_core_refactor_suite.py -q
```

**已修复的 R0 配置前置问题**：

- 核对冻结基线与接手提交 `de2ac1f` 的 active.json Git blob 完全一致（`c52927012029b40b265e5cb980991f61d9e0c93c`）。原始 LF SHA-256 为 `206bc8b4cc952caca7540be6f0d1431c44b55f2431609a6317cdf3f9e7011133`，原 schema 1 绑定的是 CRLF 字节哈希。schema 2 固定规范 JSON 语义 SHA-256 `11e12034dd847dd601f98f7a5e8abab725623cd572c452d51185f3d4a0580e5f`，doctor 与 replay 读取同一字节快照并记录原始 SHA-256。拒绝旧 schema、重复键、非有限数及真实内容变化；生产 active、数据/协议合同与 A/A 锚点均未修改。
- V4 专属架构文档迁至 [v4/ARCHITECTURE.md](ARCHITECTURE.md)，保持 docs 顶层精确 8 份中文主文档，文档链接测试增加 V4 两份文档。根手册与历史归档内四处指向未跟踪运行日志/生成 CSV 的链接改为本机路径文字，保留原历史结论。

**仍待完成**：

- 静态归档路径和 ledger 摘要已复核，仍须在完整工作树执行原有测试与动态读路径验证。必要时仅在独立 V3.5 历史 worktree 查证，不复活旧 checkpoint。

## 4. 数据与资产前置

根交接手册记录截至 2026-12-15 15:50 的两项补库任务，接手时实际运行状态未知。先查看进程、日志、数据库只读验收和套餐期限：

- 5Dollar Ultra 补 19/20–21/22 的 12 联赛及杯赛赔率/事件，用户已确认续费计划，取消2026-12-27降级硬期限；验收后补五大 `--markets fast` 逐笔 history（真 19:00 切片）。同源不要重复启动。旧脚本路径与续传方法见根交接手册。
- Transfermarkt 老赛季名单、身价、历史伤停独立验收。尊重源端限制。ClubElo、Football-Data、PitchAPI 的既有覆盖结论参照根交接手册。老季牌盘缺失不可造盘，opening 不可冒充 19:00。
- V4 R2 老协议先固定 Dev 为 2023-24、2024-25、2025-26，预期 36 窗。2026-27 已暴露只做压力报告。若补库使 22/23 可晋级为第 4 Dev 季，应新建显式协议并重新生成冠军基线，不改写旧 36 窗证据，不能把已暴露 26/27 称为新盲测。

| 轨道 | RawOOF 根目录与模型名 | 数据集 |
| --- | --- | --- |
| Early | `research/experiments/EXP-V33-CLEAN-REBASE/raw_oof_early` / `CLEAN_EARLY_1900` | `model/artifacts/datasets/big5_v32_early1900_dataset.parquet` |
| Live J1 | `research/experiments/EXP-V33-ODDS-SHIFT/raw_oof_j1` / `J1_CLOSING_on_CLOSING` | `model/artifacts/datasets/big5_v32_dataset.parquet` |

以上读路径统一由 `model/pipelines/paths.py` 提供，原评估与训练辅助头引用值不变。先运行 `python -B -m v4 assets --track both`，仅检查文件存在、大小、正式 metadata、锁定包路径与窗内及跨窗身份。补库结束、冻结资产静止后再运行 `python -B -m v4 assets --track both --verify-hashes` 流式校验两轨 valid/cal 和五线+回滚包 SHA-256，记录底表原始哈希（底表未绑定预期哈希，不能据此证明快照相符）。默认不读大文件字节；有错误返回 BLOCKED/exit 2；通过仅返回 PRESENCE_PRECHECK_ONLY 或 HASH_PRECHECK_ONLY。预检不读 Parquet 行、不加载 joblib、不碰数据库、不写文件、不证明实际选单与时间因果，也不检查未锁定的辅助产物、票池历史证据或部署机。真正读取和数值验证须继续 R0。主库只读，缺资产明确登记并重建相同协议。重型任务不在 2C2G ECS 运行，本机先单窗冒烟、遵循项目资源上限（workers ≤ 6、inner_threads=1、native_bin_cache=False、Windows BelowNormal）。先确认补库未占用重型资源。

## 5. 阶段路线与退出标准

| 阶段 | 操作 | 完成条件 |
| --- | --- | --- |
| R0 数据与 A/A | 验收补库/时间/报价/结算，跑契约和原有测试，复现冠军 | 固定 36 窗原生分数误差 ≤ 1e-12、selector 合同键完全相同、Dev 锚点一致。补独立生产轨迹逐键和结算 A/A，明确时点证据缺口 |
| R1 数据/特征/引擎等价及特征必要性 | 先单窗及36窗对账，梳理因果特征目录和可用时间，按需家族消融 | 以纯模型指标、等覆盖和成本实测审查去留，无未经验证的删减 |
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

早盘禁正式推算角。临场原生 J1 σ=0.008、现役客角补漏、VIP 双确认维持现役对照。五条线具体参数以冻结 active、既有 registry 和决策文档为准。WW CatBoost 组件、JC 线性头、ZC 独立轻量头不能因五大主线简化而误删。除六份 SHA 锁包外，`active.prob_head_path` 也由旧 registry 保护（其路径未绑定 package SHA）；旧训练辅助头 sidecar、加成产品票池输入仍须独立核验，不把 assets 预检当完整资产验收。

## 6. 已知研究结论与待决策项

- 以前的 4 视角研究有支持证据，3 视角去 Lfh 掉点；本轮需按一致协议重新核验，不能认定四视角已经是 V4 终态。
- 根交接手册 §3 及 ADR-006/007 记录永久止损项。保留 M2 联合训练、跨任务硬共享、五大主线 CatBoost/HPO、旧概率头加注等历史否决结论。涉及 M1/M2 的新分域协议须遵循现有用户拍板与补库验收，不能无新证据复活旧方案。
- 主理人确认准度优先、覆盖约束、等预算策略适配、原则上不降质、自动裁决但人工上线审批、分阶段提交。**「M3 防穷举 6 条预注册规矩」已于 2026-12-20 拍板并落地 [m3_preregistration.yaml](configs/m3_preregistration.yaml)**（合入提交 `2accf92`）：总量 90% 与单季 80% 维持初始观察线，精确非劣效与各线覆盖阈值在 M3.01 B1 重建后一次性锁死。当前生产配置保持冻结。
- 历史架构归档只完成第一轮。下一轮先列实际依赖、保留/归档候选和测试结果，按用户授权清理，尤其不能删除回滚包、活跃数据修复工具和原始证据。

## 7. 每次交接须更新的记录

后续 AI 每完成一个阶段，在本文件追加日期、分支及提交 SHA、修改范围、执行命令、测试结果、数据与协议哈希、实验报告路径、下一项任务及明确阻塞。真实实验登记 `research/ledger.csv`，按项目规范运行 `python -B code/app/sync_docs.py --check`，必要时使用生成入口同步受影响文档。纯快筛只写诊断，不写生产冠军。没有新运行证据的阶段保留未验证标记。

### 2026-12-16 · R0 配置前置

- 接手提交 `de2ac1ffde4f5ba13ddef6efb7e94f71cc2c85d6`；本阶段提交主题 `fix(v4): freeze semantic config identity and restore doc contract`，当前提交 SHA 以 Git 记录为准。
- 变更：schema 2、配置签名与字节回执、纯契约测试、V4 文档分区、ADR-008。计划语义 SHA-256 `df1938a24ba883bfa7fb7162f7ace0b777ef888e29b559ccb1c04d4bff7c23fc`。
- Linux/Python 3.12 独立副本执行 `python -B -m unittest discover -s tests -p test_v4_contracts.py -v` 10/10，`python -B -m v4 doctor` CONFIG_OK_ONLY；独立临时副本 CLI 验证 LF/CRLF 均通过、真实阈值变化 BLOCKED、4 个 Python 文件 AST 通过；基于完整 Git tree 的 27 份文档局部链接静态核验与顶层 8 文档目录检查通过。无本地资产，未运行真实 OOF、训练、全仓 pytest 或 sync_docs.py；当前云端缺 pytest 与训练依赖，完整测试待完整工作树环境执行。
- 下一步：不依赖本地数据的资产路径/身份预验收及实际依赖扫描。用户补库结束后再对接冻结真实资产，完成 R0 原生分数、逐键实单与结算 A/A；不要将合约测试等同于模型效果复现。

### 2026-12-16 · R0 只读资产预检

- 父提交 `b5552a937c2c9a891f0a854bfe4f70b38d38acca`（配置前置修复已验证远端）；本阶段提交主题 `feat(v4): preflight frozen assets without loading models`，当前提交 SHA 以 Git 记录为准。
- 两轨既有评估与辅助头 RawOOF 路径集中到 paths.py，保留原值和兼容变量；新增 assets CLI，读取冻结 active 与 RawOOF metadata，默认仅存在性预检，可选 SHA-256；不复制资产、不训练、不产生新配置。六份模型包以现有 active 锁为准。
- 独立副本执行 `python -B -m unittest discover -s tests -p 'test_v4*.py' -v` 17/17（配置 10、资产 7）；验证路径原值、缺资产、未提交窗口、校准为空、跨窗身份混用、损坏字节、非法锁和只读性，测试中的占位文件不是 Parquet。六个修改/新增 Python 文件 AST 通过；doctor CONFIG_OK_ONLY。实际云端缺两轨底表、36+36 窗及六个包，assets 返回 BLOCKED/exit 2；这不代表用户本机缺失。未执行原完整训练/评估测试或真实资产哈希校验。
- 计划与冻结 active 语义 SHA 维持前一阶段，未改生产参数和 R0 锚点；无新实验、无 ledger 成绩、未执行 sync_docs.py。下一步：归档依赖检查、现有纯决策路径验证；等真实资产共享后验收 R0 完整 A/A 与独立生产轨迹。

### 2026-12-16 · 归档依赖与公平适配前置

- 父提交 `22064d03bb694fc7a9d25c20c9a6e82b48461a5d`；本阶段提交主题 `fix(v4): guard forward policy adaptation and audit archive`，当前提交 SHA 以 Git 记录为准。
- 基于完整 Git tree 与 archive_index 检查 354 份 Python 源码路径文本，71/71 ledger 摘要保留；确认旧 T3 ensemble 汇总依赖两个历史生成 CSV，独立 V3.5 worktree 查阅。原现役与回滚锁路径、两轨 OOF、辅助头与 add-on 输入未在归档索引中被删除。静态检查不穷尽动态路径；无真实包、无完整原仓测试。
- 已有 `model/policy/auto_adapt.py` 实现临场 A/P0、B/P0、独立等预算 A*/B*、按季前向、双账与安慰剂；不另建策略搜索器。修复自定义季列表可绕开开放季禁调参的问题；已有旧协议只允许按序选择 23/24–25/26，未来新增 Dev 协议需显式重新登记。将极简卡列名改为 26/27 压测、归档标注为适配明细。无生产选择逻辑/门槛变化。
- `python -B -u -m unittest discover -s tests -p 'test_v4_adapt.py' -v` 3/3；在合成面板上改变参考季全部分数/结算标签，Dev 策略选择、指标、逐键拆账保持一致，参考季报告变化；恶意季列表被拒绝。直接提取并执行原 `test_free_explore_nested_adapt_placebo_and_8line_card` 测试函数（保留原测试逻辑，更新压测列名）通过，非 pytest 全模块运行。
- 现有适配器固定临场 pool/R5/水门与客角补漏网格、内层旧北极星目标；其旧 `scripts/exp.py adapt` 仅作临场诊断，不能替代 R4 五产品公平适配、早盘资格限制、按产品非劣效/覆盖/季漂移护栏、完整 15 列及 LOO，不能凭卡晋级。待 R0 基线复现后，扩展现有适配器和评估入口，不并行另造。
- R0 冻结语义 SHA 与计划 SHA 不变，无新实验或发布、全仓 pytest/sync_docs 尚待完整工作树。下一步：共享资产后按 §4 预检、逐窗真实原生分数及独立实单/结算 A/A，再进入真实 R1/R2。继续保留 V4 离线边界。

接手时先做 §3 和 §4，再进入 R0；无数据依赖事项可并行推进。不要重复已归档文件的清理，不要将本机未知状态当作成功或失败，不要未经验证合并上线。

### 2026-12-18 · 设计收口与交接准备

- 22章、D01–D171已确认；检查决策表171个ID连续且无重复。设计提交 556aea2932dfd4ae0e95e7786dab868992ba9f9d / 0aab3e033dbafaff68150da86e8ee1656d6b0743。此次统一过时章节状态、补库期限、策略算子、Q013及R1语义；不改变冻结门禁。尚未完成逐条历史证据/源码核验。
- 现有ADR-008离线授权与安全门禁保留；本轮仅文档和只读交接准备，不启动训练或部署。历史永久禁令/ADR解除仍须明确授权。实际本地资产、进程、覆盖、全仓测试未核，保留BLOCKED；历史报告称补库自然退出并非覆盖验收。
- 下一步：在MASTER_PLAN现有H/Q/OD/DEP及各研究组登记内细化任务合同，先核五产品实际链路及评估规范、历史证据映射；不新建平行研究账本。

### 2026-12-18 · M0.1–M0.3 资产核验、只读盘点与 R0 初查

- M0.1：为 `v4 assets` 和 `v4 screen` 增加 `--asset-root`；独立根路径只覆盖冻结底表、RawOOF 与锁包解析，计划、`active.json` 和 `output/v4/` 仍取当前工作树默认位置。外部根 `D:\euro_football_pipeline` 的只读哈希预检为 `HASH_PRECHECK_ONLY`，两轨各 36 窗、6 个锁包均校验通过；未读 Parquet 内容、写数据库或复制资产。
- M0.2：旧 V3.4 规则归档至 `docs/archive/` 并更新链接；落盘 SQLite、H02、H03–H05 与 R0 四份审计证据。修正 SQLite 总表 `tm_clubs`、`tm_coach_tenures`、`zc_issues` 三行 D05 分类为“标准主数据”，V4 建议为 `KEEP`。
- M0.3：R0 初查记录为 Live J1 通过；Early R0 的候选数 `714 vs 585` 差异仍在排查中，未将其记作通过。
- 验证：`python -B -m unittest discover -s tests -p "test_v4*.py" -v` 21 项通过；`python -B -m v4 doctor` 返回 `CONFIG_OK_ONLY`；`python -B -m v4 assets --track both --asset-root "D:\euro_football_pipeline" --verify-hashes` 返回 `HASH_PRECHECK_ONLY`；`python -B -m pytest -p no:cacheprovider tests/test_doc_contract.py tests/test_eval_benchmark.py tests/test_registry_and_cleanup.py tests/test_v35_core_refactor_suite.py -q` 42 项通过。提交前按要求复验。
- 证据：[SQLite 表审计](evidence/20261218_sqlite_table_audit.md)、[H02 产品审计](evidence/20261218_products_h02_audit.md)、[H03–H05 研究审计](evidence/20261218_research_h03_h05_audit.md)、[R0 AA 检查](evidence/20261218_r0_aa_check.md)。
- 下一步：继续排查 Early R0 `714 vs 585` 计数差异，完成逐键核对后再更新其结论；不把只读哈希预检等同于 Parquet 内容或独立实单 A/A 验收。

### 2026-12-19 · M0 冻结回放子任务完成：Early F1 权重契约、R0 双轨与 M0.4

- 契约与回放：计划增加轨道级 `family_weights`；Early 冻结 `F1_tree75`（树族各 `0.25`、线性/分类/核族各 `1/12`），Live J1 使用原生等权。权重先应用再做 arm 子集过滤；原生 OOF F0 重放误差仍独立校验 `<=1e-12`。计划语义 SHA-256 为 `b8d7b1a2996080a6257bd1013ab62a2afab007de08f24812c75e83c88403ef43`；冻结 active 语义 SHA 未变。
- R0 双轨：Early `714 / 65.55% / +166.0u / DD 9`，Dev-only 合同键 SHA-256 `82cc061c62169e18b4e2c054464cad0e6d698f4901241569a2e3bebd76dc3462`；Live J1 `1,382 / 64.54% / +287.5u / DD 8`，Dev-only 合同键 SHA-256 `8061135d94a67df83a05933b9be9f79b1317176045cd4020bed16127fd86959a`。两条轨道均精确命中冻结指标与键摘要前缀；原生 OOF 最大重放误差均为 `0.0`，selector 与旧入口合同键一致。此处不是独立实时轨迹 A/A。
- Early 根因证据：[20261218_early_f1_root_cause.md](evidence/20261218_early_f1_root_cause.md)。
- M0.4：R2 零训练五臂快筛已完成，`fit_count=0`。所有下表均为 Dev 三季；Equal-K 为固定冠军覆盖，旧策略列为冻结策略诊断。R2 快筛仅作诊断线索，不作生产晋级依据；参考季已暴露，不用于臂选择。

| Early 臂 | Dev IC | Equal-K：单数 / 不败率 / 纯 unit / DD | 冻结策略：单数 / 不败率 / 纯 unit / DD |
|---|---:|---:|---:|
| champion | 0.06173 | 714 / 64.71% / +156.5u / 5 | 714 / 65.55% / +166.0u / 9 |
| slim4 | 0.06044 | 714 / 64.15% / +151.5u / 9 | 539 / 67.16% / +143.0u / 5 |
| slim3 | 0.06077 | 714 / 63.03% / +135.0u / 7 | 466 / 66.95% / +126.0u / 6.5 |
| single_category | 0.06237 | 714 / 64.01% / +149.5u / 8 | 1,046 / 62.33% / +176.0u / 13.5 |
| slim4_linear_tree | 0.05914 | 714 / 64.71% / +150.5u / 8 | 584 / 66.27% / +142.0u / 8 |

| Live J1 臂 | Dev IC | Equal-K：单数 / 不败率 / 纯 unit / DD | 冻结策略：单数 / 不败率 / 纯 unit / DD |
|---|---:|---:|---:|
| champion | 0.05830 | 1,382 / 61.79% / +222.5u / 7.5 | 1,382 / 64.54% / +287.5u / 8 |
| slim4 | 0.05790 | 1,382 / 61.43% / +208.5u / 8.5 | 1,267 / 64.48% / +264.5u / 6.5 |
| slim3 | 0.05847 | 1,382 / 62.08% / +225.5u / 6.5 | 1,308 / 63.15% / +245.0u / 9.5 |
| single_category | 0.05775 | 1,382 / 62.37% / +224.5u / 6 | 1,926 / 61.58% / +288.5u / 10.5 |
| slim4_linear_tree | 0.05724 | 1,382 / 61.65% / +208.5u / 8 | 1,387 / 63.88% / +262.0u / 7 |

- R2 快筛报告与完整 JSON 回执保存在本地忽略目录 output/v4/r2-m0-final/，文件名为 report.md 和 summary.json。
- 验证：`python -B -u -m unittest discover -s tests -p 'test_v4*.py' -v` 23/23；`python -B -u -m v4 doctor` exit 0（`CONFIG_OK_ONLY`）；`python -B -u -m v4 assets --track both --asset-root "D:\euro_football_pipeline" --verify-hashes` exit 0（`HASH_PRECHECK_ONLY`）；`python -B -u -m v4 screen --track both --asset-root "D:\euro_football_pipeline" --run-id r2-first` exit 0；Dev-only SHA 补充回执运行 `--run-id r2-m0-final` exit 0；指定 pytest 套件 42/42。所有 Python 运行设置四个线程环境变量为 `1`，pytest 禁用缓存插件。
- 状态：M0 资产哈希预检、契约验证、R0 双轨冻结锚点重放和 R2 诊断快筛完成。没有训练、生产晋级、SQLite 写入、后台补库操作、Git 提交或推送。

### 2026-12-19 · M1 初版模块落地（状态：`UNIT_PASS`，尚未 `VERIFIED`）

- 父提交 `fd613f1`；本阶段落地 V4 M1 初版模块与合成单测，未改现役 V3.4 生产代码、未写 SQLite（对照 `EXECUTION_PLAN.md`，当前属于 `UNIT_PASS`，**不得视为 M1 阶段 `VERIFIED`**）：
  - **M1.01/M1.04 初版（评估协议与 K01 补测）**：新增 `v4/configs/eval_protocol.yaml`（语义 SHA `51ecdc508d6cc05000e450aecabbab7ab683e75ee7850069b3cf960430bbf0cd`，标注 `provisional_until_m3_lock`）与 `v4/eval_protocol.py`；`tests/test_v4_invariants.py` 补齐 ZC 未来滚存、90 分钟常规结算、纯 unit / 实水 ROI 分母隔离、Windows `uint32` 大 ID 边界 4 项回归测试。尚待补齐公式手算样例、分布指标（NLL/MAE/Bias/CRPS）及每百场漏斗。
  - **M1.05 初版（公共策略算子与五产品合成 A/A）**：新增 `v4/policy.py` 与 `tests/test_v4_policy.py`（8 项合成单测通过）。尚待补真实生产/历史五线逐键逐票与结算 A/A（M0.06 / M1.05 / M1.08）。
  - **M1.07 初版（12 维版本身份与 Manifest 门禁）**：新增 `v4/manifest.py` 与 `tests/test_v4_manifest.py`（10 项单测通过）。尚待接入 `v4/replay.py` 与 `v4/__main__.py` 真实 runner。
  - **M1.02（公共数据合同）与 M1.06（五产品公平适配扩展）**：仍为 `PENDING`。
- 无缓存单测验收：`python -B -m unittest discover -s tests -p "test_v4*.py" -v` **48/48 通过**；`python -B -m v4 doctor` `CONFIG_OK_ONLY`；`python -B -m pytest -p no:cacheprovider tests/test_doc_contract.py tests/test_eval_benchmark.py tests/test_registry_and_cleanup.py tests/test_v35_core_refactor_suite.py tests/test_v4_eval_protocol.py tests/test_v4_invariants.py tests/test_v4_policy.py tests/test_v4_manifest.py -q` **67 passed**；无 `__pycache__` / `.pytest_cache` 残留。
- 下一步：先补齐 M0 非补库剩余项（M0.01 包内结构核验、M0.02 H06 迁移清单、M0.03 75 篇原报告精读深审、M0.04 磁盘物理资产清单、M0.06 真实生产档案五线 A/A），再按 `EXECUTION_PLAN.md` 补齐 M1.01–M1.08 至真 `VERIFIED`；M0.08 最终 `COV` 待凌晨杯赛补库自然结束后验收。

### 2026-12-19 · M0 剩余缺口深审补齐与全库数据/球探网大扫描

- 本轮完成 M0 非补库项深审与全库缺口扫描（全只读，未写 SQLite、未删文件、未改生产）：
  - **M0.01 / M0.02 / M0.04**：落盘 [20261219_m0_physical_assets_and_h06.md](evidence/20261219_m0_physical_assets_and_h06.md)（6 份 `.joblib` 包内结构实锤 Early `F1_tree75` / Live `F0_eq6`；磁盘物理资产 `data/` 4.72 GB、`model/artifacts/` 1.18 GB、`research/` 19.35 GB 完整登记；L01–L14 H06 迁移清单）。
  - **M0.03**：落盘 [20261219_m03_deep_research_audit.md](evidence/20261219_m03_deep_research_audit.md)（实读两树 79 份原报告，确认正文无分叉、登记 30 个未入账目录、重定重点实验 D07 评级，13 类缺陷映射 8 `COVERED` / 4 `PARTIAL` / 1 `MISSING`）。
  - **M0.06**：落盘 [20261219_m06_production_aa.md](evidence/20261219_m06_production_aa.md)（Big5 Early 本机可重放结算 **22/22 一致**、0 差异；Live / WW / JC / ZC 因真实近期生产档案在 ECS 未回流本机，如实登记 `BLOCKED` 与解除条件）。
  - **全库数据缺口与球探网补角球审计**：落盘 [20261219_full_data_gap_and_titan_audit.md](evidence/20261219_full_data_gap_and_titan_audit.md)（25/26 五大缺 5Dollar 让角 1,468 场均已在独立球探表找到，其中 1,130 皇冠 / 338 Bet365；19/20–21/22 五大缺让角 451 场列为 A 类候选；另发现五大 `fixture_odds_history` 每季约 370–380 场，待补库结束后在 M0.08 逐联赛核查）。
- 当前状态：M0 节点中 `M0.01/02/03/04/05/07` 已完成深审验真，`M0.06` 标记 `PARTIAL/BLOCKED`（待 ECS 生产档案回流），`M0.08` 标记 `DEFERRED`（待凌晨杯赛补库自然结束后正式验收）；M1 保持 `UNIT_PASS`，待补齐 M1.01–M1.08 剩余缺口至 `VERIFIED`。

### 2026-12-19 · M0.08 数据覆盖复核（补录前快照）

- 旧 `hcov` 扫描按组键覆盖，已按市场重核：25/26 五大 1,748 场各市场均有 history 行；`corner_asian` 有 tick 280 场，另 1,468 场为空。该覆盖不证明历史 19:00 或 T-20 报价新鲜。
- Football-Data 与 PitchAPI 赛季标签已按源字段更正。26/27 Big5 的 ESPN `context_raw` 为 0，但 `source_raw` 和 `match_links` 各有 608 场双方 11 人首发，`pitch_raw` 有 608 份 stats。25/26 法甲底表缺 3 场，另 1 场腰斩；26/27 的 49 条缺行候选含 1 条重复，先按 48 场唯一比赛核查。TM 历史名单有 2,030 行缺 `team_id`；当前五大伤停来自另一条链路，12/18 核验 10/10。
- M0.08 尚未通过。优先核实法甲 4 场差额和 48 场 history 缺行，再核清 TM 31 个未映射俱乐部 ID 与 2 场老季球探角盘缺口；随后整理分赛季、联赛、市场及时点覆盖结论。证据见[数据复核](evidence/20261219_data_recheck.md)、[历史数据缺口](evidence/20261219_history_gaps.md)及[全库扫描](evidence/20261219_full_data_gap_and_titan_audit.md)。

### 2026-12-19 · 补录后数据快照

- 本轮补入 12/04–07 的 48 场和 12/11–18 的 51 场，共 99 场完赛比赛。10 个市场共 990 条逐笔记录均非空，相关事件与赔率覆盖均为 99 场；5Dollar source_raw 新增 99 条。补录不等于 M0.08 COV 完成，仍需按赛季、联赛、市场及时点核验。
- 21/22–24/25 次级联赛 TM 新增 59 个队季组合、2,158 行球员名单，主库名单总量 61,565 行；球队身份映射仍待核。25/26 法甲三场 5Dollar unknown 仅作为独立补充，未并入正式主源。五场 25/26 空让角重探仍为空。
- Titan half_ou 15,603/15,951 行已有 Open 与 Close 原始字段；角球补充资产每阶段新增 102 场半场大小角报价。详情见[角球补充资产](evidence/20261219_corner_overlay.md)和[Titan 定向复核](evidence/20261219_titan_recovery.md)。
- 20261219_history_gaps.md 与 20261219_data_recheck.md 的表格保留补录前快照，当前缺口状态以本节和对应复核证据为准。M0.08 仍未通过。
- ESPN 已补入 99 场双方完整首发，PitchAPI 已补入 297 行。26/27 五大联赛现有 707 场通过关联导出核验。跨源入库结果见[跨源对齐](evidence/20261219_source_actions.md)。另见[TM 名称核对](evidence/20261219_tm_mapping.md)及[法甲与西甲异常](evidence/20261219_fixture_exceptions.md)。

### 2026-12-19 · M0.08 复核与 M0.06 早盘结算复验

- 26/27 五大完赛源记录 708 条，折叠西甲一组双 ID 后为 707 场。Bet365 十个市场均有 707 场的逐笔记录。非空 tick、按截止时间重建的历史报价和线上实际采集各自统计，见[补录后覆盖](evidence/20261219_source_actions.md)。M0.08 仍待四季 Dev 按玩法、时钟、报价身份及标签的准入验收。
- TM 历史 31 个俱乐部已确认其中 6 个对应标准球队实体，25 个尚无可靠标准 ID。六个历史名单的 team_id 仍为空，现有映射流程只处理已有 tm_clubs 的球队。
- M0.06 Early 原 47 条决策（28 条正式单、19 条观察单）现均可独立重算结算，覆盖 45 场。逐条核对 unit、玩法实际值及主客比分，188 项差异 0。早盘全候选选单回放仍待同源完整档案。
- 复算口径：通过 v2_decisions 按 forecast_id、decision_id 分别连接 v2_forecasts 和 v2_settlements，取 forecast.track 为 early，保留观察单。用 core.settlement.load_finished_fixtures 读取完赛事实，再交 v4.policy.settle_market_rows 重算。数值容差 1e-9，空值必须两边一致。
- ECS 真实生产档案已回流本地 V4 工作树的 output/v4/m0-06-ecs-return/，47 个快照与 latest_picks.json 共 48 份已核对 SHA-256，复验步骤记录在同目录 README.md。12-12 的早盘稳选 2 单、主任 2 串 1 的 1 张双腿票，按审计输入重放后，赛事、选项、概率、赔率及结算均与生产档案一致。该结果限上述销售日与样本。
- 任 9／任 14 第 26183 期用冻结模型配置和同一期 14 场概率成功重放，正式票面及官方结算一致。第 26182 期仍缺当时概率。五大早盘和临场逐票选单仍待同波次的完整策略输入。M0.06 保持部分通过。详见[生产 A/A 报告](evidence/20261219_m06_production_aa.md)。

### 2026-12-19 · 独立分支 M1 合成验证与 M0 本机验收清单

- 基线 `c1882bb367d4f8cb5b04874cc1a202323b450a13`。**M1.01–M1.04 合成增量**：补实盘候选 Int64／UTC／四分之一盘口与 `null`；理论推算盘口不改。传足保持 14 位并分轨判缺数，复用现役整期结算覆盖取消位与复式注数；补固定整数支撑 NLL/MAE/Bias/CRPS 和每百合法机会漏斗。未改现役 15 列或晋级阈值。
- **M1.05/M1.08**：补策略接口合成回归。Early/Live 准入前评分与 peer 池会影响 zpen；归档 `score_policy` 不应再扣。Live 补漏规则用冻结配置的中文 `market`，原型默认英文 `market_key` 映射不能视为等价。正式/参考/观察及 VIP、裁判牌盘细路由仍须真实档案逐键核，不在本轮默改原型或开启下一阶段。
- 无缓存验证（Dot 云端）：`python -B -u -m pytest -p no:cacheprovider -p no:faulthandler --capture=no tests/test_v4_m1_slice.py tests/test_v4_policy_interfaces.py tests/test_v4_policy.py tests/test_v4_eval_protocol.py tests/test_v4_invariants.py tests/test_settlement.py tests/test_v4_adapt.py -q`：39 个用例及 21 个子测试通过。`python -B -m v4 doctor`：`CONFIG_OK_ONLY`。仅验证所列范围，未做全仓回归、真实 screen 或数据验收。
- 五线真实 A/A、四季 Dev 联合准入、M1.06 五线公平适配和 M1.07 真实收据仍未签署；26183 仍待本机同一期复验。现役、冻结配置、训练入口、数据库和 M1.07 runner 未改；26/27 不参与调参，不启动 M2。

### 2026-12-19 · 离线 screen 真实运行收据

- Early 本地目录为 output/v4/m107-early-receipt-20261219/early/，终态收据 SHA-256 为 feff955af1f27389f873b1f9a4403ab105e093802b1770a7fdf6b115158683f3。
- Live J1 本地目录为 output/v4/m107-live-j1-receipt-20261219/live_j1/，终态收据 SHA-256 为 8e6fc2512c6ea019ec408348f7d1465c7b74c01a322fa81e34e3425eb3547db5。
- 通过现有 screen 入口以两轨各自的原始冻结资产完成无训练重放。两轨终态均为 COMPLETED，验证了报告哈希和 L1 拒绝晋级门禁。生产选单 A/A 及 M1 阶段验收继续按独立门禁执行。
- 本轮无缓存定向回归 136 项通过，另有 35 个子用例通过；BeautifulSoup 仍有两条既有解析器弃用警告。

### 2026-12-20 · 本机依赖、V4 全套单测与 M0.06/M0.08 只读复核

- **依赖及单测**：按 `v4/requirements.txt` 安装 `polars==1.44.2` 到本机默认 `D:\Anaconda\python.exe`。以四个线程环境变量均为 `1`、`python -B -u` 和 pytest cache provider 关闭运行全部 `tests/test_v4_*.py`（含 `test_v4_odds.py`）：**89 passed、35 subtests passed**。`python -B -u -m v4 doctor` 返回 `CONFIG_OK_ONLY`。未改业务代码。
- **M0.08**：新增[四季联键矩阵](evidence/20261220_dev_join_matrix.md)，只读扫描两张指定 Parquet 与 `data/europe_football.sqlite3`，形成 200 个五大×赛季×市场切片。矩阵分别记录双轨行/场、基键交集、精确盘口线交集、早盘 observed 且报价不晚于决策点、99 数值候选字段完整数与缺失字段、标签字段值相对下季早盘首个截点、报价年龄 P50/P90/P95/max。`1x2` 在两张底表均无行；21/22 主库有五大 1,758 场 finished 记录，但底表无 21/22 样本；25/26 杯赛/欧战在主库另有 league_id，未混进 Big5 矩阵。跨轨同线交集和 150 分钟成熟代理均不作为 M0.08 通过证据。
- **M0.06**：更新[生产 A/A 报告](evidence/20261219_m06_production_aa.md)。回流档案包含 Early 6 波次 3,400 行、Live 6 波次 2,960 行 `_scores.csv`；两轨候选字段均缺完整资格/过滤上下文、原评分各阶段和稳定确认顺序。12-08 至 12-10 没有候选分数快照。不能补成任何一波完整策略输入，故 Early 选单回放仍 BLOCKED（结算 47/47、188 项 0 差异不变），Live 仍 BLOCKED；WW/JC/ZC 已复放子集范围不变。报告列出 ECS 下一次补采的字段和同波次解除条件。
- **边界与状态**：本轮未写 SQLite、未改底表/冻结阈值/生产代码，未做 M1.06 `auto_adapt` 云端纯代码任务，也未提交或推送。M0.06 不得标 VERIFIED；M0.08 仍未通过，逐特征可用时间及实际标签成熟来源证明缺失。

### 2026-12-20 · Dot M1 交付合入与本机真数据验收

- Dot 轨道 A–E 的 5 个提交已快进合入，当前 HEAD `c0d9300`；没有合并冲突、提交或推送。按 `v4/requirements.txt` 使用本机 `polars==1.44.2`。
- 全套 `tests/test_v4_*.py` 无缓存回归：**132 passed、42 subtests passed**；`python -B -u -m v4 doctor` 返回 `CONFIG_OK_ONLY`。
- 新增 [Dot 本机验收报告](evidence/20261220_dot_local_verification.md)。轨道 D M0.08 为 `PARTIAL`：99 项旧试点列身份未知，目标历史 3,802 次使用仅可按 150 分钟代理计数，缺实际成熟来源证明；轨道 A M1.06 为 `BLOCKED`：回流候选缺全资格、原始评分阶段及稳定顺序；轨道 B M1.07 为 `PARTIAL`：Early screen 36 窗完成，但 reuse 因 dirty code SHA 被拒，未证明正向复用；轨道 C M1.01/M1.04 为 `PARTIAL`：已存真实子集核对一致，但缺全候选同波次机会和完整配对分母；轨道 E M2 隔离复现 `PASS`（仅 SYNC01 现状和一个冻结窗口的 Pandas/Polars 对账，不代表 M2 实施）。
- M0.06 Early 结算仍为 47/47、188 项差异 0；选单重放和 Live 仍受完整档案字段/键阻塞。完整字段缺口、ECS 补采解除条件与真实子集见 [生产 A/A 报告](evidence/20261219_m06_production_aa.md)。
- 禁止事项均未触碰：未改 `active.json`、生产 SQLite、冻结底表，未启动 M2 改造、未 `git push`。根目录忽略 cache 文件保持原状；本机一次性分析脚本已清理。
- 待人类拍板：是否提交当前 V4 检查点（是否推送另行决策）；根工作区 `sync_titan_corner.py` 等 3 个未提交改动是否处理；TM 25 个未映射俱乐部；25/26 法甲异常及相关源差额后续处置。TM/法甲事项均未在本轮改写。

### 2026-12-20 · M1.07 Early 收据复用门禁复核

- 按授权使用 run ID `m107-reuse-clean-src-20261220` 完成 Early 36/36 窗，源 manifest 终态 `COMPLETED`；再用 `m107-reuse-clean-dst-20261220 --reuse-from m107-reuse-clean-src-20261220` 验证复用，结果 `BLOCKED`，错误为 `reuse requires a clean and known code SHA`，未绕过门禁。
- 两份 manifest 的 `code_sha` 均为 `57c84365341ac87955118128cfcaa23982a6d514+DIRTY`。`_code_identity()` 以 `git status --porcelain` 判定工作树状态；当时唯一未跟踪项是用户要求保留的 `docs/数据表结构与样本全览.cache.json`，因此源收据被标 dirty。文件未读取内容、未修改、未纳入提交。
- Source manifest / summary / report 文件 SHA-256：`c99cff9c7612cb0a1e2310e75b2a6ea5e80b33dd25fdc23b45811faa4a1ae8a4` / `bdf040ef4405576ee7ec47ba500c469f12899da194a3e1210fc3a8091b9c6e51` / `48c79ee0050f7258c7521bfd5a980a47c28f6ad124ac51d8c534762a3e87234b`。Destination 拒绝收据 / summary / report 文件 SHA-256：`cb80370e57cdac554098d55bfc4c67a239673b42ee2de3550dce5fd1b725748a` / `8d6d147ad6b074c58b7c6270a5500d492b0bef71ae2990a39a2b4b1612b4a5ee` / `3d5afb359d1febeeaedcdf5e2ef8b8260a17505bb22b85395c7acdbf37c58eea`。完整上下文见 [Dot 本机验收报告](evidence/20261220_dot_local_verification.md)。
- M1.07 正向复用仍未通过，需在不含该 dirty 项的工作树另行验收。未触碰生产、冻结资产或 `active.json`。

### 2026-12-20 · Dot M2 四轨合入与全库覆盖盘点

- **合入与回归**：`origin/dot/v4-cloud-m2-prep-20261220` 已合入 `refactor/v4-clean-architecture`，当前 HEAD `22c9ce9`。在四线程环境变量均为 `1` 下，以 PowerShell `Get-ChildItem tests/test_v4_*.py | ForEach-Object FullName` 显式枚举文件，再加 `tests/test_sync_cloud_delta.py`，运行 `python -B -u -m pytest -p no:cacheprovider ... -q`，结果 **244 passed、42 subtests passed**；`python -B -u -m v4 doctor` 为 `CONFIG_OK_ONLY`。
- **M2 四轨真数据验收**：M2.03 SYNC01 `PARTIAL`（真实结算行结构、合成修订值在隔离副本验证事务回滚/重试/重复包保护；缺主库权威修订事件）；M2.04 三时钟 `PARTIAL`（Early 决策晚于 19:00 截点 1,893 秒、Live 决策晚于 T−20 87 秒且报价晚 39 秒，ZC 更新时间早于截点 213 秒但不能证明实际可用；无赛程修订版本链）；M2.05 单窗 Pandas/Polars 对账 `PASS`（两轨各 760 行、逐键/类型/Null/顺序一致、最大误差 0；Live 为 T−20 代理，扩 36 窗 `PARTIAL`）；M2.06/07 `PARTIAL`（760 行五态标签可映射，成熟时间全为开球后 150 分钟代理，无成熟来源；20 个 `ppda_edge` 空值缺逐行来源；缺分折上下文/权重配方，JC 整票和 ZC 期级目标未接入）。细节见[Dot M2 本机验收](evidence/20261220_m2_local_verification.md)。
- **全库原始覆盖**：新增[SQLite 全库覆盖总表](evidence/20261220_full_db_coverage_matrix.md)，只读盘点 19/20–26/27 共 **42,539 场、42,537 场完赛、40 个赛事桶×赛季切片**，列出终盘赔率、十类历史市场非空 tick 场次、ESPN/Pitch/Titan 和 TM 原始覆盖。五大与部分次级联赛有持续逐笔市场基础；杯赛/欧战及老季覆盖随市场明显不均。原始行与非空 tick 不等于可回放时钟、完整报价或 M3 准入；ESPN/Pitch 关联和 TM 队季资料存在连接边界。
- **安全边界**：生产 SQLite 仅以 `mode=ro` 访问，所有 SYNC01 写入在系统临时目录的隔离副本中；未改 `active.json`、冻结底表或 V3.4 生产代码，未切周任务、未提交或推送。本轮临时脚本已清理，工作树扫描未发现 `__pycache__`、`.pytest_cache` 或 `.tmp_*` 残留；忽略的 `docs/数据表结构与样本全览.cache.json` 保持原样。
- **待拍板**：是否提交本轮 M2 证据与 HANDOFF 更新，以及后续是否推送；不建议把四轨整体标为 VERIFIED，M2.03、M2.04、M2.06/07 与 M2.05 扩窗仍有明确证据缺口。

### 2026-12-20 · M2 下半场与五项数据治理收口

- **检查点与合入**：M2 上半场证据先提交 `1da0d9f`；`origin/dot/v4-cloud-m2-part2-20261220` 四提交合入提交 `7e6d248`；本地 cache ignore 提交 `f90cf6f`。未 push。`.gitignore` 仅忽略 `docs/数据表结构与样本全览.cache.json`，本地缓存内容未读写。
- **M2 下半场真数据验收**：细节见[本机验收报告](evidence/20261220_m2_part2_local_verification.md)。M2.08 `PARTIAL`：同一 seed 两次运行 `fit_sha` 一致，760 行 raw score 与概率最大差均为 0，但模型文件 SHA 不同；M2.09 `PASS`：真实 2025-26 三窗中断续跑结果逐字节一致、配置和产物篡改均拒绝复用、仅改策略 `fit_calls=0`；M2.02 `PASS`：真实 Bet365 tick 抽样与 `3308019339`/`2716010485` 归并通过；M2.01 `PARTIAL`：部署配置本机证据缺失。M1.07 清洁源收据 Early 36/36，目标 `--reuse-from` 放行且收据 code SHA 一致、不含 `+DIRTY`，判 `PASS`。
- **数据治理**：见[数据治理报告](evidence/20261220_data_governance_fixes.md)。31 个 TM 历史队落实 10 个同赛季/同联赛唯一 ID 映射、21 个显式 `TM:<club_id>` 隔离；球队入口拒绝无 source 的裸数字 ID。重复 API 赔率 ID 归并到规范 ID，测试保留同刻异价。`4019389726` 当前证据偏向 `2026-12-09 19:00 UTC`、0–5，但本机主库四表均无该场记录，判 `PARTIAL`。红牌全库实扫为 7,900 个缺 `count` 事件，其中 7,598 可按权威逐队总数精确重建、302 保留缺失；“17 场”分母无法从主库复现。新增保守 JSON 读取 helper 与不变量测试。`label_ready_source` 贯通注册表与单窗样本，760 行历史切片标记 150 分钟代理来源。
- **最终回归**：四线程环境变量均设为 `1`；PowerShell 显式枚举 `tests/test_v4_*.py` 并追加 `tests/test_sync_cloud_delta.py`，`python -B -u -m pytest -p no:cacheprovider ... -q` 结果 **321 passed、42 subtests passed**（92.88 秒）。`python -B -u -m v4 doctor` 返回 `CONFIG_OK_ONLY`。
- **边界**：生产 SQLite 始终只读，验证写入仅在隔离 scratch；未触碰 `active.json`，没有对 2026-27 开放季调参或选择模型，未推送。所有未能由物理证据满足的项保留 `PARTIAL`，没有用代理数据宣称真实部署或源站事实。
- **并行数据资产与抽查补登**：离线导出非五大 7 联赛 + 欧战 `corner_overlay`（18,712 行 / 6,638 场，排除乌龙场 `4267814228`）与 `titan_half_ou_open.parquet`（25,889 行）至 `output/v4/corner_overlay_20261220_nonbig5/`；`26/27` 球探缺口补入 7 场（65 场受本机无头浏览器启动失败中止，SQLite `quick_check=ok`）；法甲 3 场因缺 5Dollar 主键未硬写，`746714` 保持腰斩；PitchAPI `23/24` 德/意/法/西甲 4 场 `advanced` 抽查 4/4 返回 `HTTP 404`，确认永久缺失。

### 2026-12-20 · M2.01 本机配置与部署入口收口

- 本段对应 HEAD `6b2e6de355ec3e7d8dca94fe86d2dfc45533e368`（`docs(v4): complete M2.01 local config evidence`）；前序 `53c724a`（`docs(v4): record non-big5 corner overlay, half_ou open, and PitchAPI 404 checks`）补记非五大角球资产与 PitchAPI 4/4 `advanced` 404 实证。
- 只读核实主仓 `.env` 指定键名状态；来源矩阵 37 个唯一仓库链接路径在 V4 工作树和主仓 checkout 均存在。脱敏回流样本中 Early 5 行、Live 15 行的 `lineup_source` / `quote_origin` 结构及允许来源标签与矩阵相符。
- M2.01 判定为**本机配置与入口 `PASS` / ECS 宿主机运行态 `PARTIAL`**：本机无 systemd/cron 单元副本，ECS 实际单元、环境文件和启用状态仍需远端核验。未读写 SQLite、未运行采集、未触碰 `active.json` 或隔离角球目录，未调参或推送。
- 细节与仅变量名/布尔状态的记录见 [M2 下半场本机验收](evidence/20261220_m2_part2_local_verification.md) 和 [M2.01 来源矩阵](evidence/20261220_m201_source_matrix.md)。
