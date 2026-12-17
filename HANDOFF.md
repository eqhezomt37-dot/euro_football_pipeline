# 项目交接手册（HANDOFF）

本手册供新窗口快速接管：现役配置以 [部署视图](docs/generated/current_deployment.md) 和 [active.json](model/registry/deployments/active.json) 为准，主理人历次拍板查 [决策总索引](docs/decisions/README.md)（最新 [ADR-007](docs/decisions/ADR-007_V3.5两套统一底座与早盘瘦身拍板.md)），研究结论查 [模型全景](docs/研究发现与模型全景.md)，晋级规则查 [评估规范](docs/模型评估与实验规范.md)，历史过程见[交接归档](docs/archive/交接历史日志_2026-12-08至12-14.md)。

## 1. 当前线上现役快照（截至 2026-12-14 V3.4 全线投产）

- **五大早盘**：`prod-v34-early-20261214`（`big5.closing_proxy_early.multi.v34_clean-v3.4.0`，`F1_tree75 + zpen=0.30 @ 1.85 + 停推算角`），北京时间 18:55 运行、赛程窗口锚定 19:00；早盘预览按完整销售日 `[19:00, 次日 12:00)`。
- **五大临场**：`prod-v34-live-20261214-j1`（`big5.closing_proxy_live.multi.v34_clean-v3.4.0`，`F0_eq6 + zpen=0.15 @ 1.82` + 客队角球`*`空场补漏 `>= 1.55`，原生硬终盘 `J1` `σ=0.008`），`live_j1` 为现役评估锚点；结算按 90 分钟常规时间。
- **数据源**：API-Football 提供赛前主裁备用抓取；ESPN 确认首发优先，API-Football 仅补 ESPN 未确认首发。赛前主裁/首发已移除 PitchAPI 抓取；历史和进阶数据仍按独立管道维护。
- **策略**：`route_b_layered`，每场最多一条最强主推；观察名单 6 项；早盘启用 `early_drop_derived_corner=true`（推算角球仅入研究观察）；临场启用 `live_market_regular_thresholds`（仅 `全场客队角球*` 与 `半场客队角球*` 按 `>= 1.55` 空场补漏，不抢占原 `>= 1.82` 正式单且 `半场主队角球*` 维持 `>= 1.82`）。牌盘漂移熔断、临盘 6h 避雷针、角球跨庄拉升和独立角球 VIP 均已关停；临场 VIP 切换为 `early_live_consensus`（同销售日早盘正式单 `>= 1.90` ∩ 临场正式单同场同盘同向双确认升 `1.5u` 并展示 `★ 重点`，彻底废弃旧 `H0+F2` 概率头加注）。
- **四条产品线（全线 V3.4 同步投产）**：五大早临主线（V3.4）；`ww_win_dd` 胜/双平早盘辅助池（`WW-V3.4` / `ww_win_dd_v34_ens_55f`，55 列去跨庄噪列、胜单取消早盘硬去重）；竞彩五大 `jc_big5_2x1` 规则 B（`JC-V3.4` / `jc_big5_v34_lin_avg_55f`，55 列去跨庄噪列）；传足 `zc_leadgen`（`ZC-V3.4` / `zc_leadgen_v34_5feat_oof`，任 9 `1,296 元 / 最多 4 票`、任 14 `6,144 元 / 1 票`，严格因果 OOF 门槛）。
- **运行环境**：深圳单台 `2C2G` ECS 由 `systemd` 定时器和单机 `flock` 串行调度；模型托管看板为 ModelScope `kenny12334/data_board`。V3.4 代码、双轨模型包与看板前端（`5952fa9`）已全线同步至 GitHub、深圳 ECS（SHA-256 与实机加载验绿）及魔搭创空间（`Running`）。

## 2. 最新阶段进展与待办清单

- **2026-12-17 V3.5 发布与调度联动修复（仅重构分支，禁止未验收上线）**：
  - 实际 Feed 的 `ww_win_dd / jc_parlay / zc_lottery` 与销售日逐线提取完整合同指纹；正常路径保持 V3.4 Feed 正文不变，仅附加 `lane_release_status`。缺失、轮空、失败、STALE 分开；部分失败由云调度按单线次数继续恢复。
  - 魔搭仍读取 `latest_picks.json`；上传成功后才更新本地已发行收据与指针，失败不推进。显式 `--rollback-lane <lane> --release-id <id>` 使用已确认上传的当日 Feed 重组单线并实际重发，拒绝跨日、跨期历史及已结算合同变更；这是一次性人工回滚，下一次正常发布会按现有快照更新，不是模型回滚或远端瞬时原子指针切换。未上线前不要执行该命令。
  - 漂移只读消费 `snapshots/audit/drift_metrics_<销售日>.json`（`sales_date / matured=true / lanes`，各 lane 指标为 `evaluate_three_ledgers` 参数）；无成熟收据显示 UNAVAILABLE，不自动改阈值。实时指标采集与线上读回验收仍待接入/确认。
  - 新增 `tests/test_v35_release_integration.py`，在隔离环境以 unittest 运行 12 项通过（实际发布、调度源码 + 模拟网络上传，冻结配置直接读取）；当前环境缺 pytest、主库及冻结包，完整套件和五线同源 A/A **未完成**。上线前须在用户本地执行 `python -B -m pytest -p no:cacheprovider tests -q`、`python -B scripts/audit_live_feature_parity.py`（按实际参数）及冻结包 SHA-256、全链路同源对账；此次不更改 `active.json`、模型、主分支或线上。

- **2026-12-14 V3.4 全线投产并同步 ECS 与魔搭（均已登记 [研究总账](docs/generated/research_ledger.md)）**：
  - **产品主尺定稿**：竞彩二串一以 `1000` 元一手实赔收益为主；五大全维临盘以纯 `unit` + 不败率/连黑/纯 `unit` 回撤为先；五大早盘稳选以不败率/去走胜率 + 稳健度为先（均已落入 `AGENTS.md` 与 [评估规范](docs/模型评估与实验规范.md)）。
  - **V3.4 双轨 + V7 VIP 锁定并实训上线**：临盘 `F0_eq6 + zpen=0.15 @ 1.82`（Dev 1,183 单，不败 `63.74%`，纯 `unit` `+224.5` / 回撤 `6.5` / 连黑 `4`，26-27 `+11.0`）；早盘 A 档 `F1_tree75 + zpen=0.30 @ 1.85 + 停推算角`（Dev 714 单，不败 `65.55%`，去走 `62.90%`，纯 `unit` `+166.0` / 连亏日 `4`）；纯双确认 VIP（`early >= 1.90 ∩ live >= 1.82`，286 单，整盘仅 `33.2%`，不败 `67.83%`，独立纯 `unit` `+76.0` / 回撤 `4.0`，叠加总临盘纯 `unit` `+262.5`）。
  - **硬终盘 `σ` 零训练连续探针（`EXP-V34-J1-SIGMA-BRACKET`）**：确认 `σ=0.008` 为清晰单峰顶点，正式锁峰不再扩扫。
  - **`v32_new_features.py` 规范球队键隔离排雷（`EXP-V34-V32-CANONICAL-AUDIT`）**：主底表已规范化、36 窗无任何退化、冻结临盘包跨 1.80 翻转 0 单；同时抓出并修复 `scripts/retrain_monthly.py` 漏刷 `big5_v32_s_tier_early_cols.parquet` 的月训隐患，本机已刷新该表并重训出包。
- **2026-12-14 晚间健康体检、S1 止损与扩展线 55 列去噪升级**：
  - **`EXP-V34-HEALTH-AUDIT`**：确认 `margin_sharpe` 黄灯良性、`S1` 第零关资格门裁决 `INCONCLUSIVE` 止损（核实 5Dollar 牌盘历史采集频次存在跨赛季断层）；抓出 ECS `tm_absences_snapshot` 停更 10 天隐患，并补齐本机双周同步脚本 `scripts/sync_absences_local_to_ecs.ps1`（周二/五 09:15 定时任务，已实刷五大 10 批 317 条至 `2026-12-14` 并推送 ECS）。
  - **`EXP-V34-ADDON-DENOISE`**：按扩展线“先纯模型本体+Top-K 裸选、再逐层叠插件与单项 LOO”两阶段流程（已写入 [评估规范](docs/模型评估与实验规范.md) §2.1），证实 55 列 `F1_no_dead_xbm4`（删 2 个恒零列 + 2 个重复计价的 Pinnacle 跨庄噪列、保留有效 `tm` 伤停 3 列；52 列删 `tm` 致二串一收益暴跌 80% 已证伪）在 4 季纯概率 4/4 全降，二串一 Dev 实赔 `+12,734 → +23,862 元`（日 DD 腰斩 `7,891 → 4,023 元`），`ww_win_dd` 叠加取消胜单早盘硬去重后 Dev 由 `70.2% / +13.29u / DD 7.49u` 升至 `73.4% / +27.64u / DD 5.32u`（4 季全正增厚；另复核纯线性 `lin_120` 误杀 117 笔 70.1% 好单，维持 `F1_ens` 不动）。新 55 列扩展包已重训并同步 ECS 验绿，同时提前解除 12-27 降级 Pro 断 Pinnacle 特征依赖。
  - **`EXP-V34-OPPORTUNITY-GATE`、临场客队角球`*` `>= 1.55` 补漏（[独立归档](research/experiments/EXP-V34-AWAY-CORNER-FLOOR/report.md)）、纯 `unit` 连亏日口径与全线 V3.4 升代**：① G0-a 验证评测与生产选单逐键 0 误差，查明 `1,220 = 1,183 Dev + 37 (26/27)`；② G0-b / G1 零训练重放彻底证伪真报价空场分位漏斗（`A1_fixed / A1_roll84`）及同场角球替换牌单（`A2`）；③ 核查 `X2` 结案，修正 `eval_benchmark.py` 默认轨为 `live_j1`，将标准 15 列「最长连亏日」统一改为**纯 `unit` 日级净负口径**（另留 `water_max_losing_days` 副字段），补齐 `sync_absences_tm.py` 10 批次完整性与 7 天新鲜度校验；④ 经用户实盘核实 Bet365 客队角球 `*` 可买且不偏，并完成无条件偏差检定与全档位扫描后，正式上线临场单峰顶点 `live_market_regular_thresholds = {"全场客队角球*": 1.55, "半场客队角球*": 1.55}` 空场补漏（不抢占 `>= 1.82` 原单、不放宽 `半场主队角球*`、早盘零影响），临场 Dev 由 `1,183` 单（不败 `63.74%`，纯 `+224.5`，实水 `+109.97u`）升至 **`1,382` 单（不败 `64.54%` / 去走 `61.87%`，纯 `+287.5` / 回撤 `8.0`，实水 `+153.15u / +11.08%` / 回撤 `10.01u`，连黑 `6` / 纯 `unit` 连亏日 `4` 天 / 实水连亏日 `5` 天，26/27 `52` 单不败 `69.2%` 纯 `+16.5`）**，4 季新增 4/4 全正；⑤ 同步将三条扩展线正式升代为 `JC-V3.4`（`jc_big5_v34_lin_avg_55f`）、`WW-V3.4`（`ww_win_dd_v34_ens_55f`）与 `ZC-V3.4`（`zc_leadgen_v34_5feat_oof`）。
- **2026-12-15 三级提速漏斗固化、跨品类 L1 排雷、M2 补训五大 L3 全臂终审结案与架构审计拉取（`EXP-V34-CROSS-MARKET-L1` / `EXP-V34-M2-EXPLORE` / `EXP-V34-M2-L3`）**：
  - **三级提速漏斗固化与两份专家审计入库**：将「L1 零训练秒诊 → L2 代理快筛 → L3 完整 6 族两段式无损 36 窗定版」及“新底座允许在 Dev 上等预算重标定专属策略插件/阈值（严禁碰 `26/27` 调参）”固化入 `AGENTS.md` 与 [评估规范](docs/模型评估与实验规范.md) §5；已拉取两份远端专家审计——[V3.4 下一代研究路线审计](research/audits/2026-12-14_V3.4下一代研究路线与实验立项审计.md)（`3ec8b37`：默认守现役 V3.4，优先级 `E1 M3-STATE-90 > E2 EARLY-WIND-ASOF > E3 TICK-IDENTIFIABILITY`）与 [高频研发与逐线发布流水线重构审计](research/audits/2026-12-15_高频研发与逐线发布流水线重构审计.md)（`18fc376`：不靠冻结换稳定，靠契约解耦支持高频迭代，首票 `P0-EXP-CONTRACT`）。
  - **结案判否：`EXP-V34-M2-L3`（M2 联赛联合训练补充五大临盘，全臂闭环证伪、永久结案不再重提）**，完整报告见 [L2 报告](research/experiments/EXP-V34-M2-EXPLORE/report_l2.md)、[L3 w=1.0 报告](research/experiments/EXP-V34-M2-EXPLORE/report_l3.md)、[季度降权快筛](research/experiments/EXP-V34-M2-EXPLORE/report_fast_w03.md) 与 [L3 w=0.30 终审报告](research/experiments/EXP-V34-M2-EXPLORE/report_l3_w03.md)：
    - **全四臂闭环结果（严格对齐五大 200,066 行 / 5,041 场）**：① L2（3 族）中 `A2` 曾 4/4 季跑赢 `A0`；② 晋级 L3 完整 6 族单 seed（`seed=42`）后，`A2_w10`（`w=1.0`）虽纯模型微升（`all_20` IC `+0.05823 → +0.06172`，裸 Top-1344 `63.17% / +256.0u`），但叠加现役客角补漏后策略层明显落后同 seed 纯五大基准 `J1_s008_seed42`（`63.35% / +232.5u` vs `64.73% / +280.0u`），且 `J1 + A2` 线性/分品类融合均证伪；③ `A3_NL_PT_w03`（仅荷甲+葡超 `w=0.30`）在季度 6 族快筛即败给季度基准 `A0_q`（`61.68% / +220.0u` vs `62.27% / +232.5u`）；④ `A2_w03`（M2 6 联赛纯真报价 `observed` 精确权重 `0.30` + 纯五大独立 20% `ref_scales`）虽在季度代理快筛跑赢 `A0_q`（`62.65% / +250.5u`），但在**标准月度 36 窗 L3 终审中全线落败**：纯模型硬早停仅 `1/3` 季通过（`23-24 FAIL / 24-25 PASS / 25-26 FAIL`），裸 Top-1344 `61.61% / +218.0u` 落后基准 `62.65% / +233.5u`，现役全策略 `1,221` 单 `63.39% / 去走 60.93% / 纯 +236.0 / 纯 DD 9.0 / 实水 +116.20u (+9.52%) / 26-27 +7.0 (62.9%)` 全面落后同 seed `J1_s008_seed42`（`1,344` 单 `64.73% / 去走 61.99% / 纯 +280.0 / 实水 +149.92u (+11.15%) / 26-27 +13.5 (69.6%)`，其中 `24-25` 单季掉 `-47.5u`、新增 `59.6%` < 移除 `65.3%`），且**双方等预算 8 档专武扫档（`1.85~1.75 × 有无客角补漏`）`A2_w03` 最好一档仅 `63.75% / +248.5u` 仍全档落后 `J1`**，已在 `seed=42` 触发自动止损不跑 `seed=2024`。
    - **方法论硬教训**：季度重训代理快筛因模型偏老会产生“外加次级联赛样本平滑”的假阳性；后续升级 L2 快筛时**必须保持月度重训口径下的固定锚点窗抽样**，不得以季度重训代理月度重训。
    - **方向 A（纯五大裸打 M2）**：全 M2 不可全线上（荷甲+葡超 `26/27` 崩盘 `-17.0%`），唯独「M2 真报价 - 牌」在 L2 中 4/4 季全正（Dev 117 单 `64.96% / +28.0 / +14.10%`，`26/27` 15 单 `66.7% / +4.0`），仅留档不主动排期。
  - **跨品类 L1 排雷与补测（`EXP-V34-CROSS-MARKET-L1`）**：
    - **候选金矿（暂不上生产）**：五大实证赛前让球/让角线正相关 `+0.948` 但赛果负相关 `-0.166`，而赛前模型分跨品类几乎零相关——临场「球让 → 4 球队单边角球 `*`」单玩法等量 Top-K 4/4 全涨（早盘 4/4 季偏 IC 递增 `+0.0149 → +0.0473`），「球大 → 全场大小牌反向」Dev 3/3 季全负；保方差双联动 `CK` 将全池等量 Top-1382 从 `62.81% / +234.5` 拉升至 `63.89% / +261.0`（`+1.08pp / +26.5u`）、策略层不败 `65.35%`、纯/水回撤降至 `6.0 / 6.87u`（砍 31%），单开 `K1` Dev 不败 `65.04%` / 纯 `+291.5` / 连黑 `6 → 5`；因 `25-26` 与 `26/27`（`64.4%~64.7%`）偏弱暂不投产，早盘 `K1` 放大回撤不适用。
    - **同步排雷结案（淘汰）**：同品类主盘代数投影（`总牌−让牌 → 客牌`、`总角−让角 → 客角`，与自身分相关 `0.544 / 0.826` 导致 Dev 等量 Top-K 全线倒退）、上半场大小球反向 → 大小牌（`H1~H3`）、55 列 `WW/JC-V3.4` 7 档净胜球反补五大（`W1/W2/J1`，不败跌 ~1pp / 纯 unit 少 16–18u；且抓出 `ww_margin(19:00) + ah_line(终盘)` 混入 19:00→终盘移盘假象）、其余 9 路跨品类噪声与控球零和。
  - **免费外部数据源覆盖盘点**：`fixtures` 无球场，ESPN `source_raw` 仅 `25/26` 起 1,829/2,359 条含 `venue.fullName`（无经纬度/屋顶）；`lineup_snapshots` 仅近 3 周快照无历史发布时间；**FBref 已于 `2026-01` 遭 Opta 断供下架高级指标（不可用）**；**Understat 无官方 API、无荷甲/葡超且 `robots.txt` 禁爬**；API-Football 免费仅 100 req/天（只够向前增量采集，不够回补历史）。
- **2026-12-17 体彩全历史队名双向补齐、四层消歧与 `zc_scan` 失配告警上线 ECS**：
  - **双向词典与消歧升级**：全量核查体彩历史（传足 `9,910` 场 + 竞彩 `12,552` 场）并补齐 `data/reference/球队对照.csv`（`+188` 队）与 `data/reference/球队别名.csv`（`+501` 条双向别名，`NAME_CONFLICTS=0`），传足覆盖由 `82.5%` 升至 `92.7%`（`+1,012` 场）、竞彩由 `82.7%` 升至 `94.1%`（`+1,439` 场）；同步将 `code/core/team_lookup.py` 升级为 `league → country → team_type(国家队/俱乐部) → global` 四层消歧，消除升降机与 `Andorra` 同名冲突。
  - **传足巡检前置告警**：在 `code/app/local_auto_refresh.py` 新增 `_alert_zc_team_name_mismatches()` 并挂入 `zc_scan`（`12:05` / `14:05` / `18:05`），只读非阻断巡检在售传足期次中已覆盖赛事的未匹配队名，按期号与失配签名去重发送 `[足球队名失配告警]` 邮件（去重状态落 `snapshots/audit/zc_team_alerted.json`）。上述 4 个文件均已通过本机回归验证并同步深圳 ECS（`football:football`）。
  - **分支与后台补库状态**：当前主目录仍在 `refactor/v35-architecture`（用户前台 PowerShell 正运行 `run_5dollar_backfill_queue.py` 补跑 `19/20–21/22` 欧战/非五大 `history`），**V4 离线重构分支 `refactor/v4-clean-architecture` 独立隔离在 `.worktrees/v4`**（已与 GitHub `origin/refactor/v4-clean-architecture` `a4397a4` 对齐，待补库结束后再对接本机资产进入 R0 验收）。
- **当前分支隔离与后台运行状态（截至 2026-12-15 23:45 BJT，新窗口必读）**：
  - **Git 双分支状态**：`main`（`9287913`）与深圳 ECS / 魔搭线上现役 V3.4 **100% 保持原样零改动**；所有 V3.5 工程重构、P0 评估器修复（`EXP-V35-RESEARCH-RESET`）、v2 实验总账与资产清理均隔离在 **`refactor/v35-architecture`** 分支，待全套验证通过并获主理人拍板后再合并上线。
  - **后台补库进展**：
    - **Transfermarkt 五大 `19/20–21/22` 名单身价 + 历史伤停**：**已圆满收工**（新增名单 `8,481`、历史伤停 `45,993`，数据目录 `docs/数据表结构与样本全览.md` 已自动刷新）。
    - **5Dollar Ultra 三季赔率/事件（12-27 降级 Pro 前核心抢救）**：用户终端继续顺序运行（`sync_ultra_5dollar.py --scope leagues`，`21/22` 已 100% 完成、`20/21` 事件正平稳入库，随后自动续跑 `19/20`、杯赛与五大 `--markets fast` 逐笔 history）。**运行期间严禁并发启动第二个 5Dollar 脚本**。
  - **老赛季免费数据源已落袋 & 实测边界**：
    - **`ClubElo`**：已补齐 `2017-07-01 ~ 2026-12-15` 共 `122,890` 条（230 个半月/实时快照）。
    - **`Football-Data 19/20–21/22`**：36/36 联赛-赛季已全量入库（`fd_matches = 32,841` 行）。
    - **`PitchAPI 2021/2022`**：已全量补齐 12 项有覆盖赛事（新增葡超+欧冠/欧联/欧协联 674 赛程 + 成功入库 **`6,137 / 6,146`** `coach/advanced/stats/referee`；实测 `19/20–20/21` 上游 0 场已跳过），数据目录已刷新；`21/22` 暖机到位，可让 `22/23` 升格为第 4 个完整 Dev 季、彻底封死 `26/27` 盲测。
    - **`ESPN 19/20–21/22`**：本机代理（`127.0.0.1:7897`）与直连均报 `ReadTimeout`；因免费公开不受 12-27 限制，待后续切欧美节点再补。
    - **`5Dollar 17/18–21/22` 实测边界**：`card_line/card_asian` 在 `22/23` 之前全为 `None`（球/角 8 盘完整）；实测五大 `opening` vs `19:00` 进球盘 `skew` 相关仅 `+0.012/+0.003`（不可用 `opening` 替代五大早盘 `19:00` 进球切片，仅角球盘高相关 `+0.65~+0.75`）；`/odds/history` 默认只拉 `bet365`（已达最小请求开销）。
- **待办事项（新窗口按顺序直接接管）**：
  1. **【P0 数据验收 · 12-27 降级前】验收 5Dollar 三季补库并加跑逐笔 history**：查看 `output/logs/backfill_1922_ultra.log` 确认 12 联赛 + 杯赛全部收工、校验 `19/20–21/22` 完整度；**主理人已拍板确认**在 **2026-12-27 降级 Pro 前** 加跑一晚五大 `19/20–21/22` `--markets fast` 逐笔 history（~6.5h，专供五大早盘/JC/WW `19:00` 真切片）。
  2. **【P1 工程收口与训练提速 · `refactor/v35-architecture`（已全部收口）】**：
     - 已完成：S0 冻结（`research/manifests/s0_baseline_freeze.json`）、切 1–4（JC/WW 头与重试彻底解耦、唯一 `selector` 收口、`predict_daily.py` 死路径裁剪、`model/policy/auto_adapt.py` 嵌套适配/探索/安慰剂、`code/app/release/` 五线独立指针与三账本漂移监控）。
     - 2026-12-15 下午收口 3 项已全部落位验绿：① `model/policy/auto_adapt.py::format_human_verdict_card` 已改为「1 句结论 + 精简对齐 Markdown 表格」；② `model/core/v2_engine.py::run_windows_parallel_v2` 已落地窗口级多进程并行（硬限 `workers<=6, inner_threads=1, BelowNormal, native_bin_cache=False`）与单 `seed=42` 早停并通过多进程逐位等价单测；③ 已完成 `26/27` 只读三账本漂移回放与尾部校准诊断（归档 `research/runs/p2_2627_readonly_drift_audit.json`：`big5_early` IC 无衰减 `0.0606→0.0604` 仅纯标尺微收窄 `λ_shadow=1.0674`；`big5_live` IC `0.0582→0.0444` 仅报警不调参），并将 `LanePointerStore` 五线独立指针与 `ADR-006 3A` 故障隔离接入 `code/app/publish_to_modelscope.py`。
  3. **【P2 四季大重训、重训周期总考与 `S1-A` 早盘瘦身】**：等 5Dollar 三季补库到位后，以 `21/22` 暖机 + `22/23–25/26` 四季 Dev（彻底封死 `26/27` 纯盲测），一次性联合评估 **「4 正交视角 `L3c+L7d+Lfh+L1c`（`EXP-V35-VIEW-SLIM` 提速 `1.34x`，早盘不败 `+1.72pp`/回撤 `9→6`，临场持平回撤更稳）+ 双月 vs 月度重训（重估 36 窗）+ 历史窗口长度与 `decay`」**，并按 [ADR-007](docs/decisions/ADR-007_V3.5两套统一底座与早盘瘦身拍板.md) 落地 **`S1-A`** 早盘共享特征管线与双入口收拢（保留 `WW` CatBoost 保每周 `2.6` 单、`JC` 纯线性头与 `ZC` 独立超轻插件），达标后走 2–4 周实盘影子验证。
  4. **【2026-12-15 零重训实验与重置审计已结案清单（禁重复造轮子）】**：
     - **`EXP-V35-RESEARCH-RESET`（P0 评估器修复 + 五线 A/A + v2 台账收口，[总报告](research/audits/V35_RESEARCH_RESET/20261215_reset/MASTER_REPORT.md)）**：修复 `BUG-01~13`（早盘漏停推算角 `714` vs 旧 `788`、临盘连黑按开球时间排序 `6` vs 旧 `8`、双账本严校验、`26/27` 默认隔离、五线 fail-closed 路由、整场多市场向量全族块置换提速 `15x+`），Early `714` 与 Live `1,382` 与生产选单逐键 0 误差；同步升级 `research/ledger.csv` 至 v2 结构化账本并清理冗余缓存。
     - **`EXP-ZC-V34-55F-SWAP`（已由 `INCONCLUSIVE` 正式改判 `REJECT / ADR_CLOSED`）**：查出原 `3,893` 场替换含 `2,612` 场（`67.1%`）`19:00 > sale_end - 3h` 未来穿越；仅替严格合法 `1,281` 场后黄金期任 9 降 `-3/-4` 期、任 14 重选连不中炸至 `11/12`，永久保留 `3.6 KB` 独立 `ZC-V3.4`。
     - **`EXP-V34-EARLY-VOLUME`（已由 `INCONCLUSIVE` 正式改判 `REJECT`）**：真 `714` 早盘降门槛新增单仅 `55.4%~57.0%` 不败、回撤升至 `11.0~14.0`，锁定 `1.85` 不动。
     - **`EXP-V35-CATBOOST-AUDIT`**（CatBoost 主线历史裸分 0/3 季胜 `REJECT` 永久止损）、**`EXP-V34-CROSS-MARKET-L1`** L1.5（C 路径 `p=0.194` 淘汰、K 路径 `26/27` 反转暂缓）、**`EXP-V35-ZERO-RETRAIN-PROBES`**（总角 `H1` 5/5 联赛败于 `H0` 淘汰；诱牌/连角 L1 均 `p>0.26` 淘汰）、**`EXP-V35-P1-L1C`**（200 次整场全族置换 Live `p=0.8209` / Early `p=0.1493, FPR=0.22` 维持 `REJECT`，保持 `w_L1c=1/6`，[报告](research/experiments/EXP-V35-P1-L1C/report.md)）、**`EXP-V35-W12-POLICY-AUDIT`**（`INCONCLUSIVE / RESEARCH_ONLY`，[报告](research/experiments/EXP-V35-W12-POLICY-AUDIT/report.md)）、**`EXP-V35-M1M2-POLICY-AUDIT`**（`REJECT / ADR_CLOSED`，9/15 档等预算适配纯 unit 掉 `-81~-85.5u`，[报告](research/experiments/EXP-V35-M1M2-POLICY-AUDIT/report.md)）、**`EXP-V35-VIEW-SLIM`（唯一保留进 P2 重训高价值候选 `SUPPORTED / SHADOW_ELIGIBLE`：4 正交视角 `L3c+L7d+Lfh+L1c` 提速 `1.34x`，修完早盘尺子后 Early 嵌套 `B*` 达 `68.91% (+1.82pp) / +106.0u / DD 5.0`、临场不败 `+0.16pp` 回撤持平，[报告](research/experiments/EXP-V35-VIEW-SLIM/report.md)）**。
  5. **【线上例行跟踪】**：跟踪 V3.4 早盘包与 55 列扩展包实战结算、每周二/五 `tm_absences_snapshot` 同步、`2026-12-27` 5Dollar 降级 Pro 复核及 `2027-01-04` 月度例行重训。
- A/B 评估与晋级结论统一按 [评估规范](docs/模型评估与实验规范.md) 输出，基准和榜单由 [统一评测入口](scripts/eval_benchmark.py) 与 [模型实验冠军总榜](docs/模型实验冠军总榜.md) 维护。

## 3. 已拍板核心红线与永久淘汰黑名单

- 研究、回测、推理只读主库，统一使用 `open_readonly_db()`；生产更新走正式调度。不得在 `2C2G` ECS 上训练或运行重型回测。本机重型多进程回测统一遵守 **`workers <= 6, inner_threads = 1, native_bin_cache = False`** 与 `BelowNormal` 优先级（防 16 核与 28 GB 内存打满卡机），并通过单窗重负载冒烟后再全量启动。
- Windows 下处理 `match_id` / `fixture_id` 等无符号 32 位大整数 ID 一律显式使用 `np.int64` / `"int64"`，严禁 `.astype(int)` 触发有符号 `int32` 静默溢出（旧 Parquet 负数 ID 按 `raw + (1 << 32)` 还原）。
- 比分按 90 分钟常规时间；销售日北京时间 12:00 切日；早盘 18:55 触发、窗口从 19:00 起；临场 `T-20` 触发、对外展示 15 分钟。同一球队同一比赛日最多一场。
- 评估先比较红黑走、不败率与覆盖，再比较连黑、连亏日、纯 `unit` 和实水日级回撤，最后看纯 `unit`、实盘港水 PnL / ROI；不得只按 ROI 排名。临盘现役基准是原生 J1 36 窗 `live_j1`，不可退回无抖动旧 OOF。
- watchlist 6 项只观察不推正式单；早盘禁推模型推算角球；不得恢复牌盘强上漂熔断、临盘 6h 避雷针、角球跨庄 VIP、独立角球 VIP 或旧 `H0+F2` 概率头 `1.5u` 加注（现役 VIP 仅允许 V3.4 纯早临同场同盘同向双确认 `early >= 1.90 ∩ live >= 1.82` 升 `1.5u`）。
- `L5b` 旧 `+147u` 等无抖动旧账已被 2026-12-14 干净双轨北极星复核替代；`A8-30` 已弃用，禁止作为候选或安排前向影子。
- 永久止损的产品与策略：M2 次级联赛外盘干净池、M2 主任模型/迁移/救腿/细粒度挑池与进球线；竞彩 `TTG/HAFU`、传足盈利化；**用早盘 55 列包（`JC/WW-V3.4`）跨时点替换传足五大预测（`EXP-ZC-V34-55F-SWAP` 实测 67.1% 未来穿越、严格合法场次任 9 降 `-3/-4` 期且任 14 连不中炸至 `11/12`，永久保留 `3.6 KB` 独立 `ZC-V3.4`）**；纯赔率不带基本面、`cap>1`、单平腿、低于规则 B 的总赔门槛、`1X/X2`；传足不加欧战剔除开关或 S 级人工标签。
- 永久止损的插件与模型方向：`A8-30`、牌盘强上漂熔断、临盘 6h 避雷针、角球跨庄/独立副赛道、同场 `top1-top2` 门控、6 族分歧/共识门控、球角盘口漂移熔断、V4.0 参数头替换高分选单、角球独立拆训及角球专项特征注入、**同盘口跨庄择优执行（`X1`，用户拍板永久不做）**、**五大临场真报价分位漏斗扩量（`A1_fixed / A1_roll84`）与同场角球替换牌单（`A2`）**、**同品类主盘代数投影（`总牌−让牌→客牌`、`总角−让角→客角`）、上半场大小球反牌（`H1~H3`）、55 列 `WW/JC-V3.4` 反补五大角球/牌盘（`W1/W2/J1`）与其余 9 路跨品类噪声**（另严禁把 `ww_margin(19:00) + ah_line(终盘)` 跨时刻移盘差误当纯强弱信号；纯五大裸打 M2 仅「真报价-牌」待 L3 复核，全 M2 / 荷甲葡超推算角不可全线上）。
- 已证伪的特征与训练路线不得静默复活：`C1_early(decay=0.991)`、`F2+F5` 重训、分品类衰减、半月/开季加速重训、`Over` 放宽、`bm_goal_disp`、跨庄反对踢单或跨庄强挺救单、M2 进球玩法、**M2 联赛联合训练补充五大临盘（`EXP-V34-M2-L3`：`A1/A2_w10/A3_NL_PT_w03/A2_w03` 及 `J1+A2` 线性/分品类融合全线判否结案，不再重提；且确认季度代理快筛不可替代月度重训口径）**；**跨任务硬共享与神经网络底座（[ADR-007](docs/decisions/ADR-007_V3.5两套统一底座与早盘瘦身拍板.md)：`S2` 压缩表征共享、`S3` 单底座 7 档硬共享、`U2/U3` Embedding MLP / Shared Bottom 神经网络均已实测证伪，不再投入 PyTorch / MMoE / PLE，且严禁拿 `WW_ens` 喂 `JC`）**；以及 `F15_role` / `F08_pin` / `F09_tm` / `HK_move` / `Move_T20` / `v25_h1_pace` / `v25_ha_prior` / `deep_features` / **五大主线 `CatBoost/HPO`（`EXP-V35-CATBOOST-AUDIT` 已剥离旧阈值复核历史原始裸分 0/3 季胜，永久止损；注意 WW 扩展线现役仍合法使用 CatBoost 组件，不可误删）**（注：`EXP-V33-OVERNIGHT` 的 `E1/E3/E4` 仍保留待复用主线 `v2_engine` 的真 6 族短窗引擎复测）。
- 保留已评估资产：V3.0 回滚包不可删；研究工具和历史数据修复脚本不得仅因暂未在线调用而清理。上游缺盘、延期、取消和队名漂移按入口去重、唯一匹配及缺失门禁处理，不补造数据。

## 4. 新窗口第一步自检命令与文档导航

```powershell
Set-Location "D:\euro_football_pipeline"
Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" | Select-Object ProcessId, CommandLine
Get-Content "output\logs\backfill_1922_ultra.log" -Tail 15
git branch --show-current; git status --short
# 线上魔搭验收走网关（脚本直连 ms.show 会 403；需带 .env 的 MODELSCOPE_TOKEN）
python -B code/app/sync_docs.py --check
python -B -m pytest -p no:cacheprovider tests/test_doc_contract.py -q
```

- [模型实验冠军总榜](docs/模型实验冠军总榜.md) · [模型评估与实验规范](docs/模型评估与实验规范.md) · [研究发现与模型全景](docs/研究发现与模型全景.md)
- [数据口径与运行手册](docs/数据口径与运行手册.md) · [线上运维与排障手册](docs/线上运维与排障手册.md) · [交接历史归档](docs/archive/交接历史日志_2026-12-08至12-14.md)
