# V4 M2.01：采集来源与运行责任静态矩阵

- 基线：`95269eb37d055743e57a86d1f3bb2e78dbb20ac8`。本次仅按固定 Git 树核查（两个目录共 35 个跟踪路径，含三个包入口） [M2.01](https://github.com/eqhezomt37-dot/euro_football_pipeline/blob/777ef214bbcd7a859477fb877d5ace3630c78a54/v4/EXECUTION_PLAN.md#M201-采集与来源) 与 [D42–D54](https://github.com/eqhezomt37-dot/euro_football_pipeline/blob/777ef214bbcd7a859477fb877d5ace3630c78a54/v4/DECISIONS.md#第04章执行定义d42d54)，未运行采集器、查询供应商/生产环境、读取真实数据或修改业务代码。表中赛事/赛季是代码配置或分支上限，不是有效覆盖；端点、套餐、授权、部署开关及最近一批收据仍待本机核对。
- DS1 核心生产、DS2 生产补充、DS3 历史研究、DS4 候选、DS5 退役。按能力分，不按供应商一刀切。`ECS代码`表示仓库调度入口可达，不等于该配置已在现网启用；`本机代码`表示编排/脚本面向本机，不证明任务实际安装。旧接口或缺调用证据不等于批准删除。
- 本机配置补核见 [M2 下半场本机验收](../engineering/20261220_m2_part2_local_verification.md#M201-来源矩阵partial)：来源矩阵的 37 个唯一仓库链接路径在 V4 工作树存在，主仓 checkout 对应路径也存在；主仓 `.env` 仅核对指定变量键名及 `present` / `non_empty` 布尔状态。仓库入口与键名状态不证明权限或 ECS 已安装、启用；宿主机 systemd/cron 运行态仍需远端核验。
- 五大 = 英超、西甲、意甲、德甲、法甲；12 联赛 = 五大＋英冠/西乙/意乙/德乙/法乙/荷甲/葡超（不含荷乙）。[公共赛事与赛季表](../../../../code/core/common.py#L43-L73)；以各脚本筛选为准。实存范围请查 [M0.08 来源核对](20261219_source_actions.md) 和 [历史报价时钟库存](20261219_dev_clock_coverage.md)，本表不复算、不把 26/27 开放季用作调参。

## 1. 来源、运行端与采集行为

| 来源 / 分级 | 能力 | 入口 / 运行端 | 代码所覆盖的范围与产物 | 分页、节流、重试与缺口 |
|---|---|---|---|---|
| 5Dollar 实时 / DS1 | DC01、02、06、13 | [sync_presnap.py](../../../../code/ingest/sync_presnap.py#L77-L212)，ECS代码 Early/Live 与本机代码共用 | 12 联赛当季赛程；将来 24 小时候选，Bet365 赔率快照，单场分支可补 Bet365/Crown/Pinnacle；`upcoming_fixtures`、`odds_snapshots`、`fixture_odds_multi` | 赛程每页 50、最多 15 页；联赛与单场分支各 3 worker；批量缺足时逐场核价，不能把每批的多庄覆盖当完整。每线程 Client 默认 1.6 秒节拍，不是跨线程/进程总额度；三次尝试、可按 Retry-After 退避，401/403 是独立权限问题。 |
| 5Dollar 完赛 / DS1；补收盘 DS3 | DC01、02、03、04、05、07、13 | [sync_big5.py](../../../../code/ingest/sync_big5.py#L162-L240)；[本机和 ECS 结算分支](../../../../code/app/local_auto_refresh.py#L87-L100) 用 `--results-only`；本机完整编排额外走赔率补录 | 26/27 五大；完赛比分、角牌、事件、统计及列表附带盘口，写 `source_raw`、`fixtures`、`fixture_events`、`fixture_odds` | 50/页、最多 15 页；扩展 include 不可用时收敛到 stats，按数据缺口用详情；云结算可限定指定 ID。已见 ID 可跳过，不是修订跟踪；单场赔率 CLI 默认 50 场且等待额度是可选模式。 |
| 5Dollar Ultra 历史 / DS3 | DC01–05、07、13 | [sync_ultra_5dollar.py](../../../../code/ingest/sync_ultra_5dollar.py#L218-L250)，本机手动补库 | 默认 `leagues` + 22/23–26/27；另有杯赛、国家队 scope；分赛程/赔率/事件阶段，配置 8 个庄家；写 `fixtures`、`fixture_odds`、`fixture_odds_multi`、`fixture_events` | 赛程每页 100、代码至第 29 页；默认 3 worker、共用 1.58 秒发车；可按失败重试并等额度，单次连续 429 等待上限在客户端。接口许可、是否完整填到末页及每庄同线有效量需实查；收盘不是实时快照。 |
| 5Dollar Bet365 逐笔 / DS3 | DC07、13 | [sync_odds_history_5dollar.py](../../../../code/ingest/sync_odds_history_5dollar.py#L170-L216)，本机 `run_pipeline` 有 26/27 五大增量，其余按 scope/比赛清单执行 | 默认 10 市场（1X2、亚洲、大小、角、牌及所列半场/亚洲子项）；`fixture_odds_history` 按比赛/市场/公司；历史切点重建 | 500/页，读 `has_more`；默认 4 worker、1.58 秒，网络复试和失败市场尾部复试；早停记不完整。`complete`、非空、切点合法双边、实际采集证明是四项不同证据；不把补拉时间当作赛前可用时间。 |
| ESPN 五大赛后 / DS2/3 | DC01–05、08、11、13 | [sync_big5.py](../../../../code/ingest/sync_big5.py#L72-L159)，本机完整编排；`--results-only` 不调用 | 26/27 五大 `scoreboard`/`summary`；写 `source_raw`，包括名单/事件和可用比赛详情 | 按月查询、scoreboard 上限 1000；增量复用本地详情，`--full` 扩月，不等于完整重取；赛后 summary 中首发不能证明早盘/T−20 时点。 |
| ESPN 和 API-Football 赛前 / DS2（补充） | DC08、11、13 | [sync_presnap.py API-Football](../../../../code/ingest/sync_presnap.py#L285-L436) 与 [ESPN](../../../../code/ingest/sync_presnap.py#L491-L590)，ECS代码与本机代码 | ESPN 五大约 2 小时内确认的双方名单；API-Football 有配置密钥时按 UTC 日查看未来 48 小时内 12 联赛主裁，仅五大约 2 小时内对 ESPN 缺口按需查首发；写 `lineup_snapshots`，保留命名空间 | ESPN 最多 3 尝试、5 worker，临开赛停止相关复试；API-Football 按 UTC 日期批量、必要时逐场，5/15 秒网络超时；失效告警非阻断。姓名、确认 XI、该时钟可用、历史样本成熟各自核对，不能互代。 |
| ESPN 上下文 / DS2/3 | DC01–05、08、11、13 | [sync_espn_context.py](../../../../code/ingest/sync_espn_context.py#L205-L434)，ECS代码低峰与本机代码；历史参数本机 | 当季默认欧战、国内杯赛、次级/荷甲/葡超和配置的国家队赛事；历史显式参数可扩 12 联赛及国际赛事，另有 FIFA 窗口名单模式；`context_raw` 的 `fixture`、`summary` 等 | 按月份/赛程窗口，HTTP 最多 3 尝试；历史缺项可封存，默认与 `--full`/历史参数范围不同。不能只数 `context_raw` 就判定五大 ESPN 无资料，五大原始另有 `source_raw`。 |
| PitchAPI / DS2/3 | DC01、02、04、05、08、11、13 | [sync_pitch_fixtures_and_officials.py](../../../../code/ingest/sync_pitch_fixtures_and_officials.py#L95-L241)，ECS代码低峰与本机；[Big5 扩展公共实现](../../../../code/core/pitch_data.py#L110-L177) | 当季欧冠/欧联/欧协联 + 12 联赛；欧战完赛阵容/事件、联赛完赛临场主帅/阵型、完赛或近 7 天裁判，`context_raw`；另有五大关联后的 `pitch_raw` stats/advanced | 赛事整季列表后按需逐场，6 worker；`pitch_get` 3 尝试，429 等待限 1–30 秒，5xx/网络有界。旧缺裁判可封存；完赛名单/裁判不证明赛前时间；`context_raw` 不等于全部高级统计。 |
| Football-Data / DS3；现行上下文补充待验 | DC01–03、05、07、13 | [sync_football_data_history.py](../../../../code/ingest/sync_football_data_history.py#L30-L45)；[现季编排](../../../../code/app/run_pipeline.py#L42-L53)；ECS代码低峰有 `--current-only` | 代码常量 12 联赛 × 19/20–26/27（模块标题的 11 联赛 × 5 季已过时）；日期、球队、常规时间赛果、角牌/犯规等在有列时保留，历史 Open/Close 盘口；`fd_matches` 与原始 CSV | 按联赛/赛季 CSV，最长 3 次请求并可复用本地缓存；默认和 `--current-only` 不等于全量更新。缺联赛/字段、补赛时点、英国当地时间转 UTC 分开核；Open/Close 不证明 19:00/T−20。 |
| 次级混合源 / DS2/3 待实际用途 | DC01–03、05、07、13 | [sync_secondary.py](../../../../code/ingest/sync_secondary.py#L27-L147)，本机代码 | 当季英冠/西乙/意乙/法乙/荷甲的 Football-Data CSV，另德乙由 5Dollar；源字段兼容后导出 CSV；德乙可复用本地 `fixtures`/`fixture_odds` | FD 校验必要列与联赛后落缓存，失败读本地缓存；德乙每页 50、最多 15 页。导出中推算球队盘口不是真价；此入口不代表 12 联赛都能取相同字段。 |
| Transfermarkt 伤停 / DS2（本机负责） | DC02、09、13 | [sync_absences_tm.py](../../../../code/ingest/sync_absences_tm.py#L523-L604)，[本机至 ECS 的导入脚本](../../../../scripts/sync_absences_local_to_ecs.ps1)，不由 ECS 抓网页 | 12 联赛伤病/停赛快照，`tm_absences_snapshot` 与运行批次 `tm_absences_runs`；缺失/失败可保留旧快照 | 按分区翻页最多 15，使用现行 1.6 秒节拍与共用 HTTP 退避。旧快照保留不等于通过新鲜度；访问校验停止，不用替代手段。确切覆盖与健康检查分母以部署配置和真实批次为准。 |
| Transfermarkt 主帅 / DS2；历史任期 DS3 | DC02、05、13 | [sync_coaches_tm.py](../../../../code/ingest/sync_coaches_tm.py#L831-L895)，本机变动扫描/补库；[ECS 只导入 JSON 的路径](../../../../scripts/sync_coaches_local_to_ecs.ps1) | 12 联赛 22/23–26/27；俱乐部、主帅任期及时间轴，`tm_clubs`、`tm_coach_tenures`。默认两种变动扫描范围不同 | 逐队写库可续传；1.6 秒；最多 4 次请求，429/5xx 有界退避，访问挑战停止；变动扫页的 dry-run 仍可查公共赛程/页面，不是纯离线。历史任期结束日不能冒充当时已知；人员身份须映射。 |
| ClubElo / DS2 当日、DS3 归档 | DC02、10、13 | [sync_clubelo.py](../../../../code/ingest/sync_clubelo.py#L148-L245)，本机编排且 ECS代码低峰也有 `--today` | 全欧俱乐部；归档默认自 2020-07-01 半月节点，官网补档后取当日；`elo_club_ratings` | 归档 CSV 45 秒，官网单日期 20 秒，已存在日期可跳过；官网调用能力≠ECS 可达。当前 ZC 评分以比赛日之前的合法快照连接，不能拿当日新评级/晚到档补旧比赛。 |
| EloRatings / DS2/3 待赛事核验 | DC01、02、10、13 | [sync_eloratings.py](../../../../code/ingest/sync_eloratings.py#L82-L194)，本机代码 | 国家队字典、全年逐场 TSV，CLI 2018–2026，主编排只传 2026；`elo_national_teams`、`elo_national_matches`；以赛后 Elo 和逐场增量还原赛前值 | 整个 TSV 下载，20 秒，保存原始文件；未见统一分页供给、历史当时可用证明或 ECS 周期入口。按赛事逐场核主客/中立场与运算口径。 |
| 中国体彩网竞彩足球 / DS1 销售；使用分支受开关 | DC06（体彩口径）、12、13 | [sync_sporttery_onsale.py](../../../../code/ingest/sync_sporttery_onsale.py#L277-L318)，ECS代码 Early 开关默认关；ZC 运行分支另有 best-effort 调用 | 官网在售竞彩足球场次/对阵及已返回的市场、水位，独立 `jingcai_lottery.sqlite3` 与 runtime 摘要，不写足球主库 | 单 JSON 入口、默认 15 秒；Early 外层默认 25 秒，ZC 调用外层 45 秒；best-effort 失败可退出 0。不能以退出码证明在售覆盖/新鲜或当批实际参与。 |
| 中国体彩网胜负彩/任九 / DS1 | DC01、02、03（官方开奖结果/奖）、12、13 | [sync_sporttery_zc.py](../../../../code/ingest/sync_sporttery_zc.py#L384-L438)，[ZC 运行档位](../../../../code/app/local_auto_refresh.py#L534-L558) | 当期在售期号、截售、14 场对阵、任九/任十四开奖结果与奖额；独立竞彩库及 runtime JSON | 首页加各在售期查询；开奖为首个列表页默认 5 期再读逐期详情或显式期号，15 秒；子期失败可告警继续。空名单、某期缺开奖、官方零奖金不同，未审 14 场完整性与覆盖。 |
| OddsPapi / DS4（现行存在可选核价调用） | DC02、06、13 | [oddspapi_quotes.py](../../../../code/ingest/oddspapi_quotes.py#L52-L200)，[刷新显式开启分支](../../../../code/app/local_auto_refresh.py#L662-L682) 及 [模型调用证据](../../../../model/pipelines/predict_daily.py#L1720-L1731) | 对符合条件的候选号核角球与牌盘口，并非全场全联赛报价库存；以映射及对阵身份配对后存本地报价 | 配置密钥、请求日范围赛事及有条件逐场查询，20 秒；截止后不补早盘新核价。条件可达不等于该供应商能替代标准 Bet365 真盘或独立认证上线。 |
| 球探网 / DS4 | DC01、02、07、13 | [sync_titan_corner.py](../../../../code/ingest/sync_titan_corner.py#L1424-L1454)，本机候选补档 | 配置最多 11 联赛，公开赛程身份、全场角让/大小初终盘与半场角球终盘（有则保留）；写独立 `titan_corner_odds` 的 `raw_json`/采集时点 | 本地赛程缓存、按匹配队列可续传、CLI 默认 250 场；按源边界访问公开资料，遇限制不扩权限。`--direct-schedule` 是写入流程而非只读，存在记录不等于双侧同线，Open/Close 不是逐笔。 |
| BetArchives / DS3 本地旧档，DS4 待核；浏览器新抓已停用 | DC02、07、13 | [sync_betarchives.py](../../../../code/ingest/sync_betarchives.py#L1-L6)，本机 `--fill-only` | 读 `betarchives_match` / `betarchives_odds`，仅用已存档角/牌盘回填次级盘口 CSV 的空列 | 无外部请求、分页、重试。映射和已有价格可用于旧数据核对，不依旧档存在就标真实目标时钟；不停采/不删除指现行资产，不能将来源全家标 DS5。 |
| 队名和跨源键 / 治理配套，不另指定 DS | DC02、13 | [sync_teams.py](../../../../code/ingest/sync_teams.py#L254-L301)，本机代码 | 按现有缓存/CSV 汇总 26/27 中英文名、来源 ID 与别名，必要时显式刷新 5Dollar 中文名 | 默认治理汇总；`--names-only` 处理现有导出，并非网络采集。不因模糊包名静默合并或以两个来源行计两个比赛；待核 alias 及葡超范围按实际链。 |

## 2. DC01–13 对照与字段边界

| 编号 | 首选/补充证据（不新增已确认的字段优先级） | 最小对账键与不能混用的事实 |
|---|---|---|
| DC01 赛程 | 5Dollar；ESPN/PitchAPI 补充，体彩期次独立 | 主比赛 ID、赛事、开球 UTC、赛程版本与获知时间；改期、取消及双 ID 单列。 |
| DC02 实体 | 5Dollar 主比赛/队/联赛 ID；跨源别名、体彩桥及 TM/Elo 定向映射 | 来源命名空间、已确认匹配、异常隔离；不靠姓名覆盖。 |
| DC03 赛果 | 5Dollar 常规时间；ESPN/PitchAPI/FD 补充核对；官方开奖保持独立 | 常规 90 分钟比分、加时分开、完赛及修订版本；期级兑奖不可由比赛输赢代替。 |
| DC04 事件 | 5Dollar、ESPN、PitchAPI | 主源比赛 ID、事件类型/分钟及可得时间；牌的 count 缺失不能填零。 |
| DC05 统计 | 5Dollar 统计，PitchAPI stats/advanced，FD/ESPN 补充 | 半/全场定义、来源、字段与成熟时间；主帅阵型为上下文证据，不当赛果。 |
| DC06 实时赔率 | 5Dollar Bet365 等现采；体彩与 OddsPapi 各自口径 | 公司、市场、方向、盘口、时点、真实采集及波次；跨庄不得拼双边。 |
| DC07 历史赔率 | 5Dollar 逐笔；多庄/FD/球探/BetArchives Open/Close 单列 | 历史 tick 与 Open/Close 代理分别登记；赛前可用、当地档案、真实输入不是同一等级。 |
| DC08 阵容 | ESPN 确认 XI，API-Football 有条件补充，PitchAPI/其他赛后档案 | 逐时点的确认阵容与历史首发、球员分钟独立；名单不齐明确标缺。 |
| DC09 伤停 | Transfermarkt 赛前伤停/停赛运行批次 | 快照日期、抓取/可读时间及队/球员身份；旧快照失败留存但不当新数据。 |
| DC10 实力 | ClubElo 俱乐部、EloRatings 国家队 | 联赛/比赛用途、数据版本、先前合法快照；严禁以未来结果倒灌。 |
| DC11 裁判 | API-Football、ESPN、PitchAPI，按供应商能力分补 | 任命/赛后姓名、事件、历史发牌/犯规统计和时点分列；近况样本未成熟不算名裁判证据。 |
| DC12 销售 | 体彩 JC 与 ZC 单独库存 | 在售期号/场次/玩法/截止、官方开奖与奖额，分别保原始取数与适用范围。 |
| DC13 采集元数据 | 各来源 fetched/collected/recorded、批次/失败和时钟收据 | 保留源时间、实际抓取、可用、解析/写入/决策分别；`EMPTY/PARTIAL/FAILED/UNSUPPORTED/INVALID/PENDING` 不得折作 `SUCCESS`。 |

## 3. 应用入口边界

- [cloud_scheduler.py](../../../../code/app/cloud_scheduler.py#L476-L614) 默认通过 [local_auto_refresh.py](../../../../code/app/local_auto_refresh.py#L385-L424) 调用赛前采集；可被配置覆盖，真实安装/启用待核。早盘 18:55–19:00 共用标记不等于模型原始评分快照；不得把漏采补成真实波次。低峰默认可同步 ESPN、PitchAPI、FD、ClubElo；外层默认最多 2 次尝试、间隔 5 秒、单项 180 秒。子进程内部仍有各自重试；返回 0 不是逐项数据质量收据。
- [run_pipeline.py](../../../../code/app/run_pipeline.py#L32-L101) 是本机多波编排；[install_daily_task.ps1](../../../../code/app/install_daily_task.ps1) 是安装脚本，不是已安装证明。 [sync_cloud_delta.py](../../../../code/app/sync_cloud_delta.py) 是实盘表回流/增量导入，不是供应商抓取。六表范围、旧包缺项及修订水位另见 [SYNC01 审计](../engineering/20261220_m2_static_audit.md)；模型/彩票生产资产不由普通六表包替代。
- 非体育源采集的 Python/PowerShell 路径： [audit_data.py](../../../../code/app/audit_data.py) 和 [check_freshness.py](../../../../code/app/check_freshness.py) 审计/提示； [cleanup_runtime.py](../../../../code/app/cleanup_runtime.py) 运行资产保留； [feed_state.py](../../../../code/app/feed_state.py) 状态； [predictions.py](../../../../code/app/predictions.py) 预测决策台账/结算； [publish_to_modelscope.py](../../../../code/app/publish_to_modelscope.py) 发布、验收/告警； [sync_docs.py](../../../../code/app/sync_docs.py) 文档； [release/drift_monitor.py](../../../../code/app/release/drift_monitor.py) / [release/lane_pointers.py](../../../../code/app/release/lane_pointers.py) 监测和版本指针。各目录的 `__init__.py` 是包入口，不是采集器。

## 4. 下一次本机验收

- 先查真实任务定义、开关与部署 SHA（不导出秘钥）、已批准套餐、已调度端和一批脱敏收据。按 `来源 × 能力 × 联赛 × 赛季 × 市场 × 时钟` 建分母；分别记录尝试、权限/端点不支持、合法空、部分、异常与成功，验证真实可用时刻与所用报价身份。无论数量多少，不把跨源修复数量或可调用代码当作覆盖认证。
- 单波核对原始记录、下游采用及缓存复用；用合成/库副本测可恢复一次复试、401/403 不反复请求、429、分页末页、断点、幂等、旧快照和迟到更正。现有嵌套重试尚不等于 D85 统一收据；正式调度/无重复采集不在本轮结论。未决定任何整源 DS5、未改变授权或预算。
