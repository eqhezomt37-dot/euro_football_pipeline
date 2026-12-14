# 项目交接手册（HANDOFF）

本交接手册沉淀跨窗口即时接手所需的现役生产锚点、最新未收口改动与研究结论、线上红线、已淘汰黑名单与下一阶段执行路线，不重复展开装机细节或历史实验过程。云端部署与排障命令见 [线上运维与排障手册](docs/线上运维与排障手册.md)，多生态路线与结论定级见 [研究发现与模型全景](docs/研究发现与模型全景.md)，数据运行与评估规范见 [数据口径与运行手册](docs/数据口径与运行手册.md) 与 [模型评估与实验规范](docs/模型评估与实验规范.md)。

- 交接日期：2026-12-14 11:25（北京时间）
- **2026-12-14 上午白盒深度体检 + 第一梯队线上风控/数据源升级 + 第二梯队离线实证全部完工（本地验绿，待同步 ECS 与魔搭前端）**：
  - **先前 `1561ec3`（三批工程/看板/技术债）已完成深圳 ECS 实机同步与魔搭上线验收**：5/5 文件 SHA-256 逐位一致（回滚备份 `output/backups/pre-ops-studio-20261214.tar.gz`，`ROOT_OWNED=0`、`CACHE_DIRS=0`、`euro-football-scheduler.timer` `active`，ECS `.env` 覆写命令均指向 `cloud_job.sh` 统一入口无绕过），魔搭 `/board` 与 ECS Bearer `/api/feed?force=1` 均 HTTP 200。
  - **第一梯队生产代码升级（本地全量无缓存回归验绿，待推 GitHub 并同步 ECS / 魔搭）**：
    1. **全量真缺失特征中心化严格归 `0.0`**（[canonical_center.py](model/core/canonical_center.py)、[v2_prematch.py](model/features/v2_prematch.py)、[build_big5_v2.py](model/features/build_big5_v2.py)）：堵死缺主裁（西甲/意甲放大 `+0.40~+0.56` 假分）、缺临场首发（最多放大 `-13.5 sigma`）、缺历史赛程/阵容连续性及缺跨市场/1x2 盘口时填哨兵常量被 `CanonicalPrefixCenterer` 放大成假偏移的根因；保留真实零值（`new_coach_w5_dir`、`fifa_*`）正常变换，兼容已冻结 `model_package.joblib`（`hcap` 行缺失同步归 `0.0`）。
    2. **无有效赛前主裁硬拦截牌盘 + 去重邮件告警**（[predict_daily.py](model/pipelines/predict_daily.py)、[local_auto_refresh.py](code/app/local_auto_refresh.py)）：全量 `scores` 列表与 `*_scores.csv` 统一输出 `referee_valid` / `card_ref_blocked`；无主裁场次仅拦截所有 `card` 类正式与观察候选，保留同场进球/角球正常推单（且裁判特征归 `0.0`），并按 `(sales_date, slot, match_id)` 持久去重发送中文告警邮件。
    3. **暂停临场 VIP `1.5u` 加注**（[predict_daily.py](model/pipelines/predict_daily.py)、[publish_to_modelscope.py](code/app/publish_to_modelscope.py)、[web_studio/index.html](web_studio/index.html)）：通过 `LIVE_VIP_STAKING_ENABLED = False` / `LIVE_FOCUS_ENABLED = false` 三端锁定统一按 `1.0u` 推单、关闭 VIP 标记、百分制封顶 `89`，保留 `H0+F2` 原始 `p_unb`/`ev` 落盘便于后续复研。
    4. **彻底移除赛前 PitchAPI 抓取并接入 API-Football 免费备用源**（[sync_presnap.py](code/ingest/sync_presnap.py)、[v2_schedule_reader.py](model/features/v2_schedule_reader.py)）：赛前采集取消对 `PITCHAPI_KEY` 的依赖及 9 个次级联赛冗余拉取（`08:00` 历史完赛 `sync_pitch_fixtures_and_officials.py` 保持不变）；新增 `API_FOOTBALL_KEY`（免费 `100` 次/天，实测 2026-27 五大+五小+荷甲+葡超 12 联赛全开放、12-13 五大主裁 `19/19`），按 UTC 日期批量落盘 12 联赛赛前主裁，仅在赛前 2h 内、五大联赛且 ESPN（经 `translate_name` 队名归一化比对）漏抓双边 11 人确认首发时按需补查 `/fixtures/lineups`；读取侧优先级 `ESPN 确认 > API-Football 确认 > 历史 PitchAPI`，支持跨源主裁合并且不让主裁-only 快照覆盖确认首发。**注意：部署 ECS 前需将 `API_FOOTBALL_KEY` 同步写入 `/opt/euro_football_pipeline/.env`（本地 `.env` 已配置）。**
    5. **`08:00` 上游同步自动重试告警 + `zc_scan` 三次巡检 + 早盘扩展 `19:00` 硬窗口**（[cloud_scheduler.py](code/app/cloud_scheduler.py)、[predict_addons.py](model/pipelines/predict_addons.py)）：`08:00` 上游 6 项同步全部加自动重试（默认 2 次）、明细写入 `cloud_scheduler_state.json` 并在任意项最终失败时汇总发邮件（不阻断备份与日间任务）；基于 836 期历史开售规律，传足 `zc_scan` 保留 `12:05`（`zc_scan:{day}`）并新增 `14:05`（`:1405`）与 `18:05`（`:1805`）两次轻量补扫；早盘扩展（`ww_win_dd` / `jc_big5_2x1`）统一过滤 `19:00 <= kickoff_bjt < 次日 12:00`。
  - **第二梯队 36 窗严格因果离线实证全部完工（纯离线只读实验，未改动生产参数）**：
    1. **`H0+F2` 概率头支撑类型修复回测**（[EXP-T2-H0F2-LINEFIX/report.md](research/experiments/EXP-T2-H0F2-LINEFIX/report.md)）：`Fix-A/B` 将整体 ECE 由 `3.99%` 降至 `1.26%`，但 `p_unb >= 0.66` 规则天生歧视零走盘半盘（正式池 `n=1,438` 中 `Fix-A` 389 单 VIP 有 385 单全是整盘），且 `Fix-A/B` 在赢半/输半上出现反向过矫正、正式池纯 EV 区分度反逊于平注。**结论：继续暂停临场 VIP `1.5u` 加注，不恢复 `H0+F2` 加注，留待第三梯队新底座重新设计价值分层。**
    2. **`zpen` 与牌盘漂移硬熔断 `> +0.06` 严格消融**（[EXP-T2-ZPEN-DRIFT-ABLATION/report.md](research/experiments/EXP-T2-ZPEN-DRIFT-ABLATION/report.md)，37.7s 全量复放，数值误差 `≤ 1.1e-15`）：① **牌盘漂移熔断四个阈值档（`+0.04/+0.06/+0.08/+0.10`）拦的全是赚钱红单**（现役 `>+0.06` 拦 9 单，去走胜率 `75%`、净赚 `+2.95u`、ROI `+32.77%`），**已按拍板在 `active.json` 将 `card_drift_breaker_threshold` 置 `null` 关停**；② **`zpen` 现役 `0.30` 对角球压制偏重**，降至 `0.15` 角球净利翻倍（`+7.00u → +13.96u`）、总净利 `+5.30u` 且回撤持平（`14.30u`），纳入第三梯队前向验证候选。
- **2026-12-14 上午三批工程/看板/技术债全面打磨收口（已完成本地验绿、推库、ECS 同步与魔搭上线验收）**：
  - **第一批（实盘正确性与调度 Bug，已审阅并验绿）**：[cloud_scheduler.py](code/app/cloud_scheduler.py)、[local_auto_refresh.py](code/app/local_auto_refresh.py)、[publish_to_modelscope.py](code/app/publish_to_modelscope.py)、[predict_addons.py](model/pipelines/predict_addons.py) 及新增 [test_schedule_boundaries_and_timing.py](tests/test_schedule_boundaries_and_timing.py)——统一云端、本机、发布端临场排程窗口自销售日 `12:00` 起算（早盘仍锁 `[19:00, 次日 12:00)`）并护住恰好 `19:00` 开球场次防状态倒退；补齐私有 `run_status_DAY.json` 的端到端波次时间戳（`scheduled_at_utc` → `started_at_utc` → `presnap_done_at_utc` → `predict_done_at_utc` → `feed_built_at_utc` → `published_at_utc`）与分段耗时日志（不扩展公开 Feed）；临场失败首档冷却缩至默认 `45s`（`CLOUD_LIVE_RETRY_COOLDOWN_SEC` 可覆写）、剩余开球不足 `5min` 停止新采集但仍允许 `pending_publish_wave` 单独重发、同分钟临场先于普通结算，云端默认临场命令接回统一刷新入口；传足过定稿线（`T-3h`）无合规冻结文件记 `deadline_expired` 终态停抓，有合规冻结文件允许安全重发。
  - **第二批（魔搭看板低成本体验修复，已审阅并验绿；按拍板保留早临评分标尺不变）**：[web_studio/index.html](web_studio/index.html) 与 [test_web_studio_v2.py](tests/test_web_studio_v2.py)——新增 `跟随当前销售日 / 手动历史浏览` 状态（跨 `12:00` 切日自动跟随新日，手动看历史不跳走）；默认首页「主任 2串1」空态按当日真实有效内容展示「早盘稳选 / 全维足球 / 未完结传足期次」一键跳转；全维顶栏与单场待复核文案升级为服务器时间校准的真实预计复核时刻与下波场数（无重复文案）；公告关闭/确认/遮罩统一持久化已读并兼容 `localStorage` 异常；手动刷新对比版本号给出短暂 toast 反馈（`已更新 / 当前已是最新 / 刷新失败`），100% 通过敏感词门禁。
  - **第三批（线下技术债、历史挂红单测与文档漂移清零）**：修复全部 5 条长期挂红历史单测（[test_context_align.py](tests/test_context_align.py)、[test_freshness.py](tests/test_freshness.py) ×2、[test_mapping_aliases.py](tests/test_mapping_aliases.py)、[test_v2_core.py](tests/test_v2_core.py)）；对齐 [README.md](README.md)、[线上运维与排障手册.md](docs/线上运维与排障手册.md) 与 [数据口径与运行手册.md](docs/数据口径与运行手册.md) 至现役 6 项观察名单 / 原生 J1 概率头 / 停用 6h 避雷针与角球跨庄 / `08:00` 维护口径；[.gitignore](.gitignore) 补齐 `research/**/raw_oof*/` 消除 OOF `metadata.json` 噪音。**注意：本批 4 个后端文件待同步 ECS、`web_studio/index.html` 待执行 `--deploy-studio` 推魔搭；本机 `model/features/v32_new_features.py` 继续严格隔离未推 ECS。**
- **2026-12-14 隔夜四阶段收口与早间拍板落地（ECS 止血与原生 J1 概率头上线、放回 `半场主队角球*`、2027-01-04 月训防爆拆弹与双轨干净底座 7 项北极星重验全部完工并推库）**：
  - **阶段 1 & 早间拍板生效（深圳 ECS 同步验绿）**：`active.json` 关停伤害性角球跨庄拉升（`corner_ext_vip_threshold: 0.02 → null`），同步第二波 4 路已验证修复代码与本机 [球队FIFA国脚损耗.csv](output/分析基础/球队FIFA国脚损耗.csv)；早间用户拍板后进一步落地两项现役更新——① **选定路线 B（早临共识 + 概率头打金标）并正式晋升原生 J1 36 窗校准版概率头** `model/artifacts/prob_heads/h0_f2_live_v33_closing_j1.joblib`（SHA-256 `09cb77fc...`，`Brier 0.24423 / mean_p 53.6% vs 53.6%`）；② **将 `半场主队角球*` 移出观察名单放回正式池**（观察名单由 7 项精简为 6 项，Dev 放回净增 `+31红/18黑/4走` 替换 `-8红/7黑/0走`，不败率 `63.43% → 63.67%`、`+5.13u`、实水 DD 不变 `9.25u`），`baseline_run_id` 切至 `EXP-V33-CLEAN-REBASE`；本地 `model/features/v32_new_features.py` 继续严格隔离未同步，现役模型主权重与历史推单记录零改动。
  - **阶段 2（`2027-01-04` 月度重训 P0 排雷全部落地并通过不变量单测）**：新建独立无泄漏 19:00 早盘重定价模块 [early1900_builder.py](model/features/early1900_builder.py)（彻底切断 `corner_asian` 收盘盘口回填，强制校验 `quote_time <= cutoff_1900_utc`，实测 `corner_asian_fallback_fixtures=0`）；沉淀 36 窗 OOF 通用回放模块 [oof_replay.py](model/core/oof_replay.py)；改造 [train.py](model/pipelines/train.py) 移除对 `research/experiments/` 的动态导入，且缺失 `>=30` 窗原生 `J1_CLOSING_on_CLOSING` OOF 时硬报错拦截静默回退；改造 [retrain_monthly.py](scripts/retrain_monthly.py) 在重训前自动刷新 `big5_v32_dataset.parquet` 与无泄漏 `big5_v32_early1900_dataset.parquet`（新增 `--skip-dataset-rebuild`，live run-id 统一为 `-c1-j1`）；新增 [test_early1900_builder_and_train_guards.py](tests/test_early1900_builder_and_train_guards.py)。
  - **阶段 3–4（双轨干净底表重建 + 36 窗原生 J1 / 无泄漏早盘 OOF + 7 项北极星重验完工，总报告见 [EXP-V33-CLEAN-REBASE/report.md](research/experiments/EXP-V33-CLEAN-REBASE/report.md) 与 [j1_36w_report.md](research/experiments/EXP-V33-ODDS-SHIFT/j1_36w_report.md)）**：
    1. **原生 `J1 (σ=0.008)` 36 窗全面胜过纯硬终盘**：`>=1.80` 线上池由纯终盘 `62.3% / +90.1u (+8.23%) / DD 14.7u` 升至 **`63.2% / +106.6u (+9.65%) / DD 12.7u`**；在保留 `card_asian` 的生产口径 `L2 1u` 基准下，Dev 113 周 `1,143` 单（`640红/418黑/85走`）不败 **`63.43%`**、实水 **`+101.06u`（ROI `+8.84%`，DD `9.25u`）**，`26-27` 参考季 `33` 单不败 **`75.8%`**（`+13.0` 纯 unit）。
    2. **VIP 质量核验与跨庄拉升彻底证伪**：`corner_ext_vip_threshold=0.02` 单独拉升的 73 单不败率仅 **`58.90%`**（比非重点 `63.80%` 低 `-4.90pp`），已彻底关停；拍板坚守路线 B（`L4+熔断`，169 重点单占比 `14.8%`，重点不败 **`69.23%`** / `+6.81pp` vs 非重点，全盘 `+109.79u / DD 10.25u`），保留“极简纯早临共识 = `1.5u`（`+129.95u / DD 9.59u`）”作历史备查。
    3. **真盘 vs 推算盘与观察名单复盘**：`A0` 混合池中推算盘（433 单，**`63.97%`** 不败）反超真盘（710 单，`63.10%`），其中牌盘推算* 达 **`66.27%`**、角球推算* 随原生 J1 涨至 `60.47%`（与角球真盘 `60.19%` 齐平），**绝不可一刀切砍推算盘**；剔除 `card_asian` 反伤不败率与回撤（DD `9.25 → 13.69u`），继续保留；观察名单中 `半场大小角` 坚决维持踢除（`-0.64pp / -9.29u`），唯一正向的 **`半场主队角球*`** 已按拍板放回正式池。
    4. **水门/门槛、无泄漏早盘与模型瘦身**：临盘继续守死 **`hk >= 0.76` + `sc >= 1.80`**；无泄漏早盘 19:00（36 窗双 seed）Dev `716` 单不败 **`62.85%`**、实水 **`+59.84u`（ROI `+8.36%`）**，剥离旧 1,941 场收盘泄漏后实水回撤反而从 `16.72u` 改善至 **`12.04u`**；6 族瘦身挑战者中线性双雄 Dev 收益略高但回撤翻倍（`18.93u`）且 `26-27` 崩至 `63.6%`，去 `zpen=0.30` 全面退化，**继续坚守 6 族 6 视角 + `zpen=0.30`**。
    5. **近季缩量根因查明**：`25/26 → 26/27` 出单率从 `32.3% → 16.0% → 8.0%` 非代码故障，系 Bet365 牌盘均线相对实发牌的虚高空间由 `23/24 +0.39`、`24/25 +0.41` 收窄至 `25/26 +0.27`、`26/27 +0.05`，模型在高水位线逼近真实发牌时主动控单防守，且 `26/27` 实测不败率跃升至 **`75.76%`（ROI `+26.97%`）**。
- **2026-12-14 凌晨第二波全产线体检修复与方案 C 消融实验（本地验收全绿，已随阶段 1 同步深圳 ECS）**：
  - **四路并行缺陷修复（本地 44 项核心与新增不变量单测全过，`sync_docs.py --check` 通过；`v32_new_features.py` 继续严格隔离未触碰）**：
    1. **FIFA 4 维线上失效 + 3 队 TM 主帅漏配 + TM 停更告警**（[v2_prematch.py](model/features/v2_prematch.py)、[球队别名.csv](data/reference/球队别名.csv)、[test_fifa_and_coach_parity.py](tests/test_fifa_and_coach_parity.py)）：修复 `FIFA_CSV` 因 `loose_key` 清空汉字导致 96.3% 中文队名掉零的 Bug（11 月 FIFA 窗口 90 队侧实测 82 侧四维非零）；补齐布雷斯特（`Stade Brestois 29`, 3911）、斯特拉斯堡（`RC Strasbourg Alsace`, 667）、西班牙人（`RCD Espanyol Barcelona`, 714）三条 TM 别名，本季五大主帅映射达 `96/96` 全命中；`_load_tm_absences` 对超 7 天快照发 `RuntimeWarning` 不改返回值。**注意：同步 ECS 时须一并上传本机 [球队FIFA国脚损耗.csv](output/分析基础/球队FIFA国脚损耗.csv) 至 `/opt/euro_football_pipeline/output/分析基础/`（ECS 当前缺此文件）**。
    2. **多庄 `fetched_at` 覆盖保护 + 早盘球探角球让盘防终盘泄漏**（[sync_presnap.py](code/ingest/sync_presnap.py)、[build_big5_v2.py](model/features/build_big5_v2.py)、[v2_loaders.py](model/features/v2_loaders.py)、[test_multi_odds_and_titan_early.py](tests/test_multi_odds_and_titan_early.py)）：`fixture_odds_multi` 改为 `ON CONFLICT` 保留最早 `fetched_at` 与首次 `opening`（允许更新 `closing`），杜绝晚间重试导致早盘 `fetched_at <= as_of` 丢多庄；早盘构建路径（`early` / `cutoff_1900`）读 `titan_corner_odds` 严格改用 `corner_ah_open_*`（不回退 `close`，封堵 2024-25 27.3% / 2025-26 84.3% `corner_asian` 终盘泄漏），输入签名纳入开盘列。
    3. **`Prior_V2` 单庄口径对齐 + `_scores.csv` `quote_origin` 补齐**（[predict_addons.py](model/pipelines/predict_addons.py)、[predict_daily.py](model/pipelines/predict_daily.py)、[test_addons_prior_and_scores_origin.py](tests/test_addons_prior_and_scores_origin.py)）：未显式声明 `prior_uses_multi_1x2=True` 的现役冻结包在线上严格走 Bet365 单庄 `Prior_V2`（训练缓存 `pin_1900_*` / `crn_1900_*` 均为 0/7,673，消除 12-13 高达 `1.82pp` 的概率偏移），训练入口按实际有效多庄覆盖率自动写入声明；全量打分 `*_scores.csv` 按 `price_origin` 补齐 `quote_origin`（真实盘/推算盘）。
    4. **上线特征体检脚本 5 盲区封堵 + 纳管 `addons` 与 `zc`**（[audit_live_feature_parity.py](scripts/audit_live_feature_parity.py)、[test_audit_live_feature_parity.py](tests/test_audit_live_feature_parity.py)）：改按销售日/开球波次独立 `as_of` 回放（跳过早于 checkpoint watermark 时点）、增加 FIFA 窗口期全零标红、`ref_cards_bayes` `|值|=4.0` 兜底占比检测、逐列 NaN 率监控，新增 `--track addons / zc / all` 并实测 ECS 审计 JSON 去噪精准无假红。
  - **方案 C 36 窗消融实验（[EXP-ADDON-ABLATION-TIME-TM/report.md](research/experiments/EXP-ADDON-ABLATION-TIME-TM/report.md)）与临盘 6h 避雷针停用**：严格同底座验证 `B0_full59`（与既有 OOF 最大差 `0`，基线账本逐单一致）vs `A1_no_move4`（去 4 列 6h/24h 变盘，55 列）vs `A2_no_tm3`（去 3 列 TM 伤停，56 列）vs `A3_planC_no7`（方案 C 全去 7 列，52 列）。结果：7 档 LogLoss 全在噪音线内（`A1` Dev 反降 `-0.00026`、`A3` 仅 `+0.00003`）；主任 `2串1` 去变盘反涨（`+12.73u → +13.80u`）、去 TM 更涨（`+15.12u`，DD `7.89u → 4.55u`），方案 C 四季全正（Dev `+9.85u`）；`ww` 合并池点估计回落（`+12.70u → +5.20u`，主要受 24/25 双平小样本波动影响，但现役线上 59 列实际拿不到真 24h 与新鲜 TM）。**已拍板定案**：2026-12-27 降级 5Dollar Pro 省费用，并于 `2027-01-04` 月度重训切至 52 列方案 C（先挂影子对照观察）。另于现役新版硬终盘 `J1 (σ=0.008)` 三季考卷实证关闭临盘 6h 避雷针（`live_steam_veto_threshold: -0.035 → null`）：硬终盘被拦 123 单实际不败 `65.04% / +12.97u (+10.54%)`，模拟 `T-20` 被拦 160 单实际不败 `63.75% / +12.99u (+8.12%)`，新硬终盘模型已消化最新水位，后置避雷针反而误杀高水红单，已停用并彻底消除线上临盘对 `/odds/history` 的依赖。
- **2026-12-14 凌晨止血升级（已提交推送 GitHub `0153047` 并完成深圳 ECS 实机部署验收全绿）**：
  - **根因定位与口径纠偏**：排查 12/12–12/13 线上五大临盘连续黑单，实证揪出三大训练/线上断层：① 旧临盘训练表 `big5_v32_live_t20_train_clean.parquet` 因 `fixture_odds_history` 角/牌稀疏 tick 实际为赛前 `26～70h` 软初盘（与线上真实 `T-20` `card_line` 水位相关 `-0.014`，而终盘与线上 `T-20` 相关 `+0.794 ~ +0.985`）；② 线上 12 个联赛赛前主裁覆盖 **`0.0%`**（PitchAPI 列表接口与 ESPN 赛前 `officials` 均不返主裁，已实测 PitchAPI 单场 `/matches/{id}` 返回 `100%` 主裁）；③ `v2_prematch.py` 的 `tm_clubs` / `_load_schedule_window` 因 `loose_key` 剥离中文字符导致纯中文队名匹配失败。另已实测确认五大早盘水位与线上 77 场实抓严丝合缝（`card_line std 0.0265 vs 0.0272`）、竞彩/`ww` 不含裁判与 `T-20`、传足 `T-3h` 严格对齐 `sale_end - 185m`（亚盘中位滞后 `0.5h`），均无需重训。
  - **五大临盘 36 窗硬终盘新基准与 B 方案上线包**：36 窗双 seed 硬终盘复验确认 `V3.3 C1` 仍为四季全正真实盈利模型（[odds_shift_36w_report.md](research/experiments/EXP-V33-ODDS-SHIFT/odds_shift_36w_report.md)：`>=1.80` Dev `1,154` 单不败 `61.44%` / 实水 `+64.45u` / ROI **`+5.59%`**，`>=2.10` 高纯度档 ROI **`+8.82%`**，推算盘 `model_derived` ROI **`+8.45%`** 绝不可删；此前 `+9.7%~+12%` 回测含约 `4pp` 软初盘水分）；3 整季快筛（[skew_jitter_screen_report.md](research/experiments/EXP-V33-ODDS-SHIFT/skew_jitter_screen_report.md)）确认反对称训练水位抖动 `J1 (σ=0.008)` 在硬终盘与模拟真实 `T-20` 双考卷均稳胜纯终盘且回撤更小，淘汰 `J2` 与软死区 `J3`。已全量重训 **`prod-v33-live-20261214-c1-j1`**（终盘底表 `big5_v32_dataset.parquet` + `skew_jitter_sigma=0.008`，SHA-256 `3db4b9b7...`）并基于 36 窗终盘双 seed OOF 重标定 **`h0_f2_live_v33_closing_j1.joblib`**（SHA-256 `cc4d2694...`，因果 OOF `Brier 0.24422`、`mean_p 53.6% vs 实测 53.6%` 零偏差；实测 `J1` 与纯终盘 OOF 的 `score_raw_odd` 相关达 `0.998249`），同步更新 `active.json` 的 `prod_live` 指针（不动早盘、回滚包与三扩展包）。
  - **ECS 实机上线与防再犯闭环**：11 个改动文件已于 2026-12-14 00:56 同步深圳 ECS（回滚备份 `output/backups/pre-live-j1-20261214.tar.gz`，SHA-256 逐位一致，`ROOT_OWNED=0`、`CACHE_DIRS=0`、`euro-football-scheduler.timer` `active`）；ECS 以 `football` 身份实测新包与 VIP 头正常加载、未来 48h 14 项赛事赛前主裁抓取 **`21/21 (100.0%)`**（`0% → 100%`），赶在当日 `01:10` 起的 6 场五大临盘前生效；`predict_daily.py` 已接入 3 项线上特征健康红灯邮件告警（裁判掉零、临盘确认首发 `<50%`、牌盘水位异常），本机新增上线前 54 特征实抓体检脚本 [audit_live_feature_parity.py](scripts/audit_live_feature_parity.py)。
  - **Codex 6.3 全栈诊断报告归档**：Codex（`gpt-6.3-astra / medium`）18 章独立诊断报告已归档至 [2026-12-13_codex_astra63_full_diagnosis.md](research/audits/2026-12-13_codex_astra63_full_diagnosis.md)，核心结论与 30 天优先级已并入本文第 3 节。
- **2026-12-13 最新收口（传足 `1,296 / 6,144` 上线、早盘锁定 `0.76`、方案 C 牌盘熔断、Astra 4 刀性能/内存优化上线 ECS、角球闭环证伪与真全量累计看板）**：
  - **生产与线上**：传足已于 2026-12-13 升级至 **`1,296 元 / 最多 4 票`（任 9）+ `6,144 元 / 1 票`（任 14）**，重建 `zc_leadgen_base.joblib`（严格因果 OOF 门槛 **`39.290% / 5.548%`**，SHA-256 `be253aa6...`）并完成深圳 ECS 同步验收（历史 `26182 / 26183` 零变动，下期生效）；五大早盘水位拍板**维持 `0.76`**；**方案 C（联赛发牌强上漂硬熔断 `card_drift_breaker_threshold = 0.06` + 私有快照自解释 3 列留档，早盘 `18:55` 与临场 `T-20` 统一生效）**、Codex 批 1 修复（早盘 `[19:00, 次日 12:00)` 硬窗口 + 阶段耗时观测，`1c51843`）、结算防陈旧导出覆盖主库修复 + 4 组随机属性测试（`9807427`）、魔搭看板真全量累计 + `累计` 模式近 30 天明细下拉加载（`bc8a03b` / `3129fc5`），以及 **Astra 4 刀等价性能/内存优化 + 56 行死代码清理（`caf61ee`，脊柱内存 `1,302 → 189 MiB`、检查点 `18.7×`、UTC 解析 `7×`、看板 `7.9×`、ECS 读检查点 `0.607s`）** 均已完成本地验收、推送 GitHub `origin/main` 并同步深圳 ECS / 魔搭 `Running`（本地 `v32_new_features.py` 继续严格隔离不推 ECS）。
  - **证据与研究**：竞彩 / `ww` 历史逐单底稿已归档至 [对账报告](research/experiments/EXP-JC-V33-BIG5/outputs/ledgers/report.md)；五大 [E1 牌盘优势归因](research/experiments/EXP-V34-E1-CARD-ATTRIB/report.md) 证实现役优势来自真实足球规律；[V4.0 牌数共同计数分布 MVP](research/experiments/EXP-V40-CARD-COUNT/report.md) 与 [L5b 全赛道 + M2 跨生态模拟](research/experiments/EXP-V40-CARD-COUNT/l5b_full_sim_report.md) 否决 GLM EV 替换，实证 `delta_log_mkt > +0.06` 硬熔断小牌四战场全胜（已按方案 C 投产，**`2026-12-20` 前后复盘首周私有快照落盘与误/漏触发**），`A8-30` 正式弃用；同日补跑**球/角 `delta_log_mkt` 零调参离线体检**与 **角球专项 Step 0–Step 2 完整闭环**（M2 四强半场角 `25/26` 全亏 `-26.9%`、五大被挤角球 `-10.8%`、纯角球拆训等量少赚 `-14u`/DD 翻倍、PitchAPI 3 正交角球特征 36 窗高分区少赚 `-14.1u`/角球 DD 翻倍），确认现役 `V3.3 C1` 角球主推已是当前数据帕累托最优，正式否决上述角球改造与 `top1 - top2` 分差门控。
- **五大联赛 V3.4 四阶段及 E2 合约基率四臂实验均已完成离线复核，生产维持 V3.3 C1。** [E2 合约基率与高分加权报告](research/experiments/EXP-V34-E2-CONTRACT/report.md)确认 `D_组合` 仅改善普通场四分线全池 Brier（`-0.001654`），但在固定 905 笔原单上反弱于现役 `A`（`+0.002978`，误删 7 红 0 黑），正式否决替换概率头；`6 族分歧门控`（E3 主方向）亦已于 12-06 在 `EXP-V33-STRATEGY-LAB` 测过 13 档无增益；V3.4 第四阶段 `A8-30` 经跨季与 60/100 场窗口复核已正式弃用，不启动线上影子记录。传足已于 `7025626` 修复任 9 浮点平局并补齐严格因果 OOF 门槛，[统一 OOF 预算复核](research/experiments/EXP-ZC-V33/outputs/budget_unified_oof/report.md)确认任 9 `1,296 元` 与任 14 `6,144 元` 为唯一有效扩容组合（现已上线 ECS），`1,536 / 5,184` 明确淘汰。
- **接手先看第 3 节和[未来方向](docs/研究发现与模型全景.md#未来方向与验收顺序)**。已认可候选方向，目标版本未指定，生产参数未改。评估先看同批机会的红黑走和覆盖，再看连黑、连亏日与回撤，最后看收益和 ROI。
- 球队简称修正只影响配对，不需要重训。规范球队键会改变历史分组。V3.3 C1 早盘主包不使用这三项事件特征，临场主包使用 F09/F14，竞彩和胜/双平的 59 列中包含 `state_adj_event_edge`。切换前需隔离刷新受影响的历史特征与逐月预测，再核验临场、H0+F2 及两个扩展包。直接跑月训可能复用旧输入。
- 2026-12-12 复查（本地未部署）：云端日报隔离、冻结批次重试、体彩双向匹配和扩展独立恢复已修改。调度与看板 107 项测试通过，包括跨定稿线恢复及发布重试。临时库还原训练身份后，原分组三项特征误差均为 0，单独切换规范球队键可复现 F14 差异 0.004876。24 条历史临场展示记录最大评分变化 0.00240，无记录跨 1.80。旧离线基线一致性测试仍未通过，勿直接整包上线。
- 2026-12-12 研究复核：[五大水位扫描](research/experiments/EXP-V33-WATER-GATE/water_gate_scan_v33.md)为 1u 独立选单，另已按 36 个月重放 VIP 分层。下文传足旧命中率不能作为生产预期，以[截售前 185 分钟审计](research/experiments/EXP-ZC-V33/ZC_production_audit.md)为准。
- 项目目录：`D:\euro_football_pipeline`（独立 Git 仓库；已完成研发收口与首波 4 大产品系列全链路时间表拍板，正式推进生产化接入与魔搭四板块上线）
- 当前阶段：**四大产品线后端在深圳 ECS 稳定运行（`euro-football-scheduler.timer` `active`，最新回滚备份 `output/backups/pre-live-j1-20261214.tar.gz`，魔搭看板 `kenny12334/data_board` `Running`，本地 `main` 与 GitHub `origin/main` 同步）。仅本机 `model/features/v32_new_features.py`（方案 B 规范球队键）继续严格隔离未推 ECS，留待 `2027-01-04` 月训一并隔离刷新上线。**
- **当前交接上下文（2026-12-13 18:55）**：五大 `V3.3 C1` 在现有特征与 6 族树集成下，已连续多轮观察到“全池 Brier/IC 微升，但高分区 `>=1.80` 尾部过拟合反亏”现象；用户正准备将本仓库（GitHub 最新 `main`）发给外部专家评估——① 五大是否已撞当前数据天花板、② 本地 SQLite 6 大未用原始库存（`fixture_odds_history` 跨市场变盘传导、`elo_club_ratings`、`fixture_odds_multi` 8 庄初盘、`PitchAPI` 过人/推进带球/对抗、`fixture_events` H2H 火药味、`tm_player_roster` 首发身价轮换/Top-2 吃牌大户/4 黄临界）中是否有值得用低自由度方式试水的方向，或③ 直接封板五大、把研发火力转向 **欧战杯赛 `M3` 外盘专项**。新接手 AI 收到专家建议后，直接按 [模型评估与实验规范](docs/模型评估与实验规范.md) 和本文第 4 节红线快速验真假即可。

---

## 1. 全局状态一眼定锚

- **生产后端已部署，扩展包与 V3.3 主轨分开管理。** 竞彩、ww 各用 7,673 场样本重训；传足用 8,843 场校准，已于 2026-12-13 升级为 `1,296 / 6,144` 元预算与严格因果 OOF 门槛（任 9 `39.290%`、任 14 `5.548%`，SHA-256 `be253aa6...`）并同步上线 ECS。ECS `active.json` 仅更新 `addons.zc_leadgen`，早盘与临场主轨及 `jc_big5_2x1` / `ww_win_dd` 指针不变。
- **历史特征问题已定位并修复。** 上游重写了 14 场西甲球队 ID，其中一场开球时间也变化。`data/reference/v33_event_history.json` 冻结训练时的历史分组；成熟门禁采用修订前后较晚时点，事件缓存按映射指纹失效重建，主库原始记录未改。首尾 10 场三项事件特征与实验底表最大误差归零。

- **现役生产配置（精确指针与参数以 [active.json](model/registry/deployments/active.json) 与 [current_deployment.md](docs/generated/current_deployment.md) 为准）**：
  - 早盘包：`big5.closing_proxy_early.multi.v33_clean-v3.3.0`（`prod-v33-early-20261207-c1`，`equal_6fam`，`decay=1.0`，零 `κ` 泊松，内置非进球 `luck_overperf=0.0` + 冻结 `CanonicalPrefixCenterer`；**2026-12-08 36 窗双 seed 验证已正式否决早盘改 `decay=0.991`**，维持 `decay=1.0`）。
  - 临场包：`big5.closing_proxy_live.multi.v33_clean-v3.3.0`（`prod-v33-live-20261214-c1-j1`，`equal_6fam`，`decay=0.991`，零 `κ` 泊松，训练底表切换为终盘 `big5_v32_dataset.parquet` + 反对称水位抖动 `skew_jitter_sigma=0.008` + 内置非进球 `luck_overperf=0.0` + 冻结 `CanonicalPrefixCenterer`），挂接原生 `J1` 轻量 `H0+F2` 概率头 `model/artifacts/prob_heads/h0_f2_live_v33_closing_j1.joblib`（`J1_CLOSING_on_CLOSING` 36 窗双 seed 原生 OOF 拟合，SHA-256 `09cb77fc...`，`Brier 0.24423 / LogLoss 0.68193 / StateNLL 0.93351`，预测均值与实测 `53.6%` 完全对齐）。
  - 回滚基线：`prod-v30-early-20261202`（冻结留存，严禁删改；旧 `prod-v32-*-20261206-clean` 与 `h0_f2_live.joblib` 亦原样保留）。
  - 现役线上策略（`L4+熔断` 去跨庄版，已抽象至 [strategy_plugins.py](model/core/strategy_plugins.py)，`active.json` 已于 2026-12-14 关停 `corner_ext_vip_threshold=null` 与 `live_steam_veto_threshold=null`）：
    1. `round_guard`：每季前 4 轮停推（`min_season_round=5`）+ 原盘港水 `min_hk=0.76`；
    2. `watchlist_filter`：6 个弱子玩法（`全场让角`/`半场主让角*`/`半场大小角`/`全场主队角球*`/`半场大小球`/`半场让球`）踢出正式池仅作观察单；`半场主队角球*` 已于 2026-12-14 经原生 J1 36 窗放回验尸正向（`+0.24pp / +5.13u / DD 9.25u`）放回正式池；
    3. `card_drift_breaker` 与 `live_steam_veto`（均已于 2026-12-14 实证关停）：原联赛发牌强上漂硬熔断（`card_drift_breaker_threshold`）经 `EXP-T2-ZPEN-DRIFT-ABLATION` 36 窗复放证实四档（`+0.04/+0.06/+0.08/+0.10`）均误杀盈利红单（`+0.06` 拦 9 单净赚 `+2.95u`），已置 `null` 关停；原临盘 6h 逆势避雷针（`live_steam_veto_threshold`）经硬终盘 `J1` 实证误杀高水红单（`+12.97u`）亦已置 `null` 停用；
    4. `prob_head_vip` + `early_live_layer`（`route_b_layered`，`corner_ext_vip_threshold=null`）：早盘 `19:00` 预告（绝不标重心/百分制），临场 `T-20` 放行每场最多 1 条 `score >= 1.80` 最强主推；早临同大类共识且 `H0+F2` 达标（`p_unb >= 0.66 & ev >= 0`）授 `90+` 重点（`1.5u`）；其余临场首发新晋一律锁 `1.0u` 常规且封顶 `89.0` 分；原角球跨庄拉升（`corner_ext_vip_threshold=0.02`）经原生 J1 36 窗实证单独拉升的 73 单不败仅 `58.90%`（`-4.90pp` 低于非重点），已于 2026-12-14 关停；`enable_corner_solo=false`；
    5. 特殊赛况兜底：改期/延期/腰斩锁定早盘态，赛后红算红、非红/终止/过期折叠撤回不计黑。
  - 魔搭极简去敏感前端：`web_studio/index.html` 4 栏等宽移动优先体系（默认首屏 `主任 2串1` → `任9 · 任14` → `全维足球`〔顶部内嵌暖橘玻璃双白光 5.6s 扫光 `早盘稳选` + 下方绿色 `临场多维`〕→ `历史回顾`），全站严格执行 [web_studio/README.md](web_studio/README.md) 禁用敏感词红线（清零 `亚盘`/`盘口`/`赔率`/`稳胆`/`博弈`/`VIP`/`今日主推`/`1.5u`/`竞彩`/`出单`/`每单`/`高胜率` 等）；全站主绿提亮为球场翡翠松绿（`#093c2b → #0d4f38 → #116045`），`综合 2.48x` 改为亮琥珀金描边徽章，`战绩` 副标改为正红；顶部引流新增微信小程序 **`有米记单`**（站长文字解析），四栏顶部均挂接通透冰川天青 **`现役模型`**（Microsoft YaHei 800 加粗，桌面 `12px` / 手机 `11px`）科技感铭牌（`jc_big5_lin_avg_06_12_20 / Rule-B`、`zc_leadgen_5feat_temp_v1 / Top50%`、`ww_win_dd_v2_ens_l2_120`、`big5.v33_clean-v3.3.0 / route_b_layered`）及浅天青 `？说明` 按钮与渐变展开卡；三栏日期条与 `任9 · 任14` 期数条统一为独立白色吸顶条；临场多维支持单行筛选（`全部/已复核/仅初筛/仅临场/已撤回`）、`已复核 X / 共 Y 场` 进度及手机端 `赛前15分确认` 居中落位；修复轮空期含下期预告时 `任9/14` 未读点点击不消的签名 Bug；历史回顾升级为 `累计/30日/7日/3日` 分段条、真实日期轴“前平后升”走势图、提亮暖金色金额及任 9/任 14 `上次命中奖金`；前端与 `web_studio/app.py`（修复 Gradio iframe 视口高度）已通过 `88 passed` 验收、通过 `publish_to_modelscope.py --deploy-studio` 推送上线至 `kenny12334/data_board`（`Running`）并同步至深圳 ECS。
- **云端运维与本地环境实时状态**：
  - 深圳 ECS `39.108.73.127`（SSH 登录固定使用 `root` + `aliyun_ecs_ed25519`，命令见[线上运维与排障手册](docs/线上运维与排障手册.md)；`football` 仅为业务运行用户，不是 SSH 登录账号；目录 `/opt/euro_football_pipeline`）：`euro-football-scheduler.timer` `active`，每日 `18:55` 早盘（对外展示 `19:00`）、逐波 `T-20` 临场（对外展示 `15min`）、`08:00` 热备 + 上游 4 源 API 增量 + `--ckpt-only` + 上下文缓存预热、赛后自动 `settle`；直连验绿 API：`https://kenny12334-data-board.ms.show/api/feed?force=1`。
  - **本地 5Dollar 后台补抓进程已全部结束（22:55 实查无任何 `python` 进程运行）**：Wave 1（荷甲/葡超/法乙/意乙 `asian_half,goalline_half,corner_asian` 100% 完工）与后续补抓已退出，本机 `data/europe_football.sqlite3` 现可安全执行补数写入（研究与回测脚本仍一律保持 `open_readonly_db`）。
  - 5Dollar Ultra 套餐将于 **2026-12-27**（官方续费日 `Renews 27 Dec 2026`）到期，降级 Pro 预评估见 [线上运维与排障手册](docs/线上运维与排障手册.md) 第 7 节。

---

## 2. 2026-12-08 至 2026-12-09 完整进展与关键结论

### 2.1 生产链路与运维已完成项（已同步 ECS 并已提交 Git）

- **ECS 每日报错大清扫与策略插件化**：
  - [sync_presnap.py](code/ingest/sync_presnap.py)：修复 ESPN `scoreboard` 跨 UTC 日期 `HTTP 400`；为 `/fixtures/{id}/odds` 补齐 `bookmakers='bet365,crown,pinnacle'` 解决 ECS 多庄表 `crown/pinnacle` 归零问题。
  - [cloud_scheduler.py](code/app/cloud_scheduler.py) & [local_auto_refresh.py](code/app/local_auto_refresh.py)：移除无权限 `journalctl` 改临时文件捕获 `stderr`，加 `CLOUD_MANAGES_FAILURE_ALERT=1` 消除重复/空白故障邮件。
  - [feature_sets.py](model/core/feature_sets.py)、[model/configs/__init__.py](model/configs/__init__.py)、[strategy_plugins.py](model/core/strategy_plugins.py)、[predict_daily.py](model/pipelines/predict_daily.py)、[publish_to_modelscope.py](code/app/publish_to_modelscope.py)、[active.json](model/registry/deployments/active.json)：统一 `V3_3_EARLY_CLEAN` / `V3_3_LIVE_CLEAN` 语义别名，落地 **`L5b 合并 VIP`**（`corner_ext_vip_threshold = 0.02` + `ext_vip_boost` 路线 B `added` 分层豁免）。
- **TM 严格样本外大反转与路线 2 落地**：
  - 严格样本外（`25-26 + 26-27`）证实 `new_coach_w5_dir` 是关键“换帅避雷扣分器”（停抓新帅净亏 `-4.00u`，清空两列净亏 `-16.72u`）。
  - 已拆分为：**TM 伤停**移出 ECS 自动抓取；**TM 教练**保留特征，ECS 停抓网页（遇 CloudFront WAF 止损），改由本机 [sync_coaches_local_to_ecs.ps1](scripts/sync_coaches_local_to_ecs.ps1) 周二/周五 `09:00` 扫换帅并按俱乐部幂等推回 ECS（代码已同步 ECS 并验绿，**本机计划任务待注册**）。
- **`L5b 合并 VIP` 业务基准与 `26-27` 补数复核（阶段 0.1 已完成）**：
  - Dev 3 季（`1u` 均注）：完整 VIP `321` 单（周均 `3.15` 单），不败 `71.03%`、实水 `+51.14u`、ROI `+15.93%`；非 VIP 普通单 `781` 单，不败 `63.12%`、实水 `+80.70u`、ROI `+10.33%`；`1.5u/1.0u` 分层大盘 `+154.48u`（回撤 `17.64u`、ROI `+12.31%`），4 季逐季全正。
  - `26-27` 五大多庄表 `fixture_odds_multi` 已补齐并重跑 `run_strategy_plugin_matrix.py` 完成复核，`L5b` 四季全正（`26-27` 实水 `+10.7u`、ROI `+17.6%`）。

### 2.2 研究进展 1：M2 六大次级联赛摸底与干净池双 seed 验证（主线 A 已止损）

- 摸底报告：[M2_6leagues_20markets_V33_C1_report.md](research/experiments/EXP-V33-M2-FULL20/M2_6leagues_20markets_V33_C1_report.md)，缓存底表 `research/experiments/EXP-V33-M2-FULL20/full20_dataset.parquet`（`10,283` 场 / `311,406` 合同行，英冠/西乙/意乙/法乙/荷甲/葡超，排除德乙/荷乙）。
- **干净池 4 玩法双 seed 复验与止损（[M2_clean_pool_V33_C1_report.md](research/experiments/EXP-V33-M2-CLEAN/M2_clean_pool_V33_C1_report.md)）**：
  - 仅保留 4 个真实 T-20 玩法（全场让角/全场大小角/半场大小角/全场大小牌），剔除全部进球与派生 `*` 盘，按 `V3.3 C1` 双 seed（`42, 2024`）36 窗重训。
  - `score ≥ 1.5`：Dev `1,171` 单（周均 `10.36` 单），不败 `60.03%`，实水 `+60.47u`（ROI `+5.16%`），但 **`25-26` 单季大亏 `-26.80u`（回撤 `45.48u`）**，且 **`26-27` 参考季实水 `-1.10u`**（`88` 单，不败 `54.55%`）。
  - 去英冠（5 联赛）及英冠加门槛（`+0.1/+0.2`）、调水门（`1.4/1.6`）共 7 档全部未通过准入门槛（均在 `25-26` 大亏且 `26-27` 负实水）；**主线 A 正式止损，不接入现役外盘主线**。

### 2.3 研究进展 2：外盘胜平负 / 双平 / 变盘规律与 `v32` 退化根因审计（已完成）

- **查明 `EXP-JC-v32-FULL-ECO` 为何退化**：`v32` 删掉了全部俱乐部基本面，退回纯外盘泊松去水，导致五大联赛 `2 串 1` 从 `v31 M2_ww` 的 `138` 单（Dev `+1.42%` / `26-27 +18.86%`）坍缩到 `14` 单（`-29.7%`），且双平腿几乎消失（仅 `1` 票）。
- **真盘亚盘 → 1X2 赔率锚实证（7,253 场）**：亚盘 `-0.5`（主任 `1.76` / B365 `1.91`）、`-0.75`（`1.55` / `1.70`）、**`-1.0` 一球盘（主任 `1.40` / B365 `1.55`）**、`-1.25`（`1.29` / `1.42`）。
- **已验证并由用户拍板的新赔率底线**：
  - 外盘 `ww` 亚盘/角球/罚牌主线：继续守死港水 **`≥ 0.76`**（欧赔 `≥ 1.76`）。
  - 外盘 `ww` 胜平负稳胆辅助池：**不买单平**，只买主胜/客胜；下限锚定一球盘外盘中位数 **`1.55`**（对比考察 `1.50–1.85` 与 `1.55–1.85`）；纯赔率去水在 `≥ 1.76` 全亏，且在 `1.50–1.85` 也是 0 单或亏损，**哪怕去外盘玩胜平负也必须带基本面**。
  - 主任竞彩 `2 串 1`：单腿底线 **`≥ 1.25`**（由用户从 `1.23` 修正）、总赔 **`≥ 1.80`**；彻底**踢掉单平**，保留主胜、客胜、让胜、让负、**双平（`|H|=1`）**。
  - 外盘 `1X/X2`（双选不败）：`1.50–2.20` 全模型亏损（`-3.6% ~ -7.4%`），放弃；纯平手盘退盘变盘（`≠0 → 0` 平局率飙至 `30.3%–32.9%`）可作为后续特征，不单独成策略。

### 2.4 研究进展 3：五大联赛 `JC-V3.3` 首轮 7 档残差原型打擂（已完成）

- 脚本与报告：[run_jc_v33_big5.py](research/experiments/EXP-JC-V33-BIG5/run_jc_v33_big5.py)、[JC_V33_big5_report.md](research/experiments/EXP-JC-V33-BIG5/JC_V33_big5_report.md)、单测 [test_jc_v33_big5.py](research/experiments/EXP-JC-V33-BIG5/test_jc_v33_big5.py)（`3 passed`，全流程 36 窗 8 进程仅 `105s`）。
- **主任 `2 串 1`（`19:00` 真早盘，单腿 `≥ 1.25`、总赔 `≥ 1.80`、无单平，对齐 `4,026` 场 Dev / `490` 场 `26/27`）**：
  - 纯赔率基线彻底废掉（3 年仅 `2` 单全黑）；正收益档中 **42.8%–42.9% 的票带双平**。
  - **新版集成 · 高赔价值档（均赔 `2.85`，`cap2`）**：Dev `243` 单（周均 `2.19` 单），命中 `39.1%`，实盘 **`+28.17u`**（ROI **`+11.59%`**）；`26/27` `18` 单（周均 `1.38` 单），命中 `38.9%`，实盘 **`+1.93u`**（ROI **`+10.69%`**）。**瓶颈**：`23/24` 冷启动亏 `-6.29u`，日级最大回撤达 **`29.59u`**、最长连黑 `11` 单 / `9` 天，**尚未达上线标准**。
  - **新版含主任 · 偏稳价值档（均赔 `2.53`，`cap2`）**：Dev `84` 单（周均 `0.76` 单），命中 **`47.6%`**，实盘 **`+17.22u`**（回撤 `13.41u`，ROI **`+20.50%`**，连黑 `8` 单 / `5` 天）；`26/27` `10` 单，命中 `40.0%`，实盘 **`+0.15u`**（ROI `+1.53%`），4 季中 3 季盈利。**瓶颈**：仅靠五大联赛单量偏少（周均 `< 1` 单）。
- **`ww` 外盘 `19:00` 胜平负稳胆池（全五大 `5,247` 场 Dev / `607` 场 `26/27`，只买主/客胜）**：
  - 纯赔率基线 `0` 单；树模型集成全亏（`-6.81u ~ -16.36u`）；**仅正则化纯线性版双正**：
    - `1.50–1.85 (EV > 0)`：Dev `511` 单（周均 **`4.52` 单**），胜率 **`61.1%`**，纯 `unit +113.0`（回撤 `7.0`），实水 **`+11.10u`**（回撤 `16.26u`，ROI **`+2.17%`**，连黑 `6` 单 / `7` 天）；`26/27` `58` 单，胜率 `60.3%`，纯 `unit +12.0`，实水 **`+0.93u`**（ROI `+1.61%`）。
    - `1.55–1.85 (EV > 0)`：Dev `460` 单（周均 `4.07` 单），胜率 `59.8%`，纯 `unit +90.0`，实水 **`+5.84u`**（回撤 `13.35u`，ROI `+1.27%`）；`26/27` `54` 单，实水 `+0.43u`（ROI `+0.80%`）。
  - **定性**：高胜率保本微赚的补量辅助池（均赔 `1.68`，安全垫较薄，`25/26` 胜率掉到 `57.3%` 即微亏 `-5.94u`）。
- **核心问题诊断**：首版一次性塞入全部 **59 项特征**（含大量噪声项），导致 `23/24` 冷启动严重过拟合（大回撤来源）且 `26/27` 概率 LogLoss 略逊于老版 `v31`（`1.7560` vs `1.7502`）。

### 2.5 研究进展 4：`JC-V3.3` 主任 `2 串 1` 策略定型、M2 亏损诊断与数据补齐收口（2026-12-09 晚，已完成）

- 详细报告：[JC_V33_m1_m2_strategy_and_data_report.md](research/experiments/EXP-JC-V33-BIG5/JC_V33_m1_m2_strategy_and_data_report.md)；数据台账同步记录至 [数据已知事实与例外台账](docs/数据已知事实与例外台账.md)。
- **M1 主任 `2 串 1` 规则定型与 2026-12-10 复核修正（`lin_avg_06_12_20`, `R5+`, 单档不拆 VIP）**：
  - 证实 **`cap = 1`（零复场）必守**：`cap = 2/3` 均致 `26/27` 退化且拉爆回撤/连黑/单日亏；总赔 `< 1.80` 在 `EV >= -0.08` 下 `0` 单；排序保留 `p_hit`。
  - **2026-12-10 1A 复核修正（回退 `腿>=1.15` 网格尖峰，锁定规则 B + 三档 L2 平滑底座）**：
    - 原先 `V2_lin_l2_120` 配合 `腿>=1.15, [2.00, 2.70]`（`+20.29%`）系从 `3,780` 组网格取 Dev ROI 第 1 名的局部尖峰（切换相邻 `L2` 波动大），且放宽至 `1.15` 新增的 `22` 张稳胆腿票命中率反降（`45.5%` vs `51.2%`）、将最大回撤从 `8.40u` 拉大至 `12.80u / 13.40u`，并与 `单腿 >= 1.25` 红线冲突。
    - **最终拍板定型**：守回 **规则 B（单腿 `>= 1.25` + 总赔 `[2.00, 2.70]`, `cap=1`, `p>=0.35`, `EV>=-0.08`, `p_hit`）**，底座升级为同源三档正则等权平滑 **`lin_avg_06_12_20`**（`L2 = 0.6 / 1.2 / 2.0` 概率均值，36 窗仅 `3.06s`）。在 `jc.parquet` 全量 M1 底表上：Dev `97` 注（周均 `0.87`）、命中 `48.5%`、均赔 `2.42`、实盘 **`+15.78u`**（**DD `7.89u`**、ROI `+16.27%`、**连黑 `5` 单 / `4` 天**，`23/24` 冷启动缩至 `-0.59u`），`26/27` 盲测 `10` 注 / `50.0%` / **`+2.72u`**；周边 36 组邻域 **`100%` 盈利**（中位数 `+6.99%`），**实盘长期预期按 `+7%~10%` 记账**（不按 `+20%` 尖峰规划）。
- **M2 主任 `2 串 1` 亏损诊断**：
  - 竞彩实际仅开 **5 个 M2 联赛**（英冠/葡超/荷甲/德乙/法乙；西乙/意乙 = `0`），`19:00` 返还率（`~88.4%`）与 M1 一致。
  - 简版 12 特征线性模型（单打 `-6.20u / -26.94%`）及纯 `Prior_V2` 配合联赛/HAD/EV 过滤（Step 1 A–G 方案，涉及 M2 全亏 `-18.1% ~ -100%`）均证伪，联合混拼会严重稀释 M1（`+20.11u → +3.79u`）。
- **M2 本地数据永久补丁与物理边界定案**：
  - 补齐 **10 队 PitchAPI 桥接**（`球队对照.csv` + `球队别名.csv`）、**德乙 `SC Preussen Munster` ClubElo 别名**（`elo_team_aliases.json`）与 **英冠 `朴次茅斯` 竞彩官译别名**（`球队别名.csv` + `EXP-JC-v32-FULL-ECO/load_data.py`，已刷新 `jc.parquet`）。
  - 补丁后 `23/24~26/27` M2 核心 4 联赛（**英冠/葡超/荷甲/德乙**）覆盖率：Bet365 19:00 走势 **`100.0%`**、PitchAPI `stats` **`99.4%~100.0%`**、有效早盘 ClubElo **`99.68%`**（`R5+` 仅缺 `1` 场）、竞彩桥接 **`98.25%`**（剩 `40` 场为附加赛/改期 `>1` 天）、Pinnacle/Crown `opening` **`85.7%~100%`**。
  - 确认 3 处永久系统性物理边界不再折腾外部爬虫：① 无历史 `19:00` 盘中 Pinnacle/Crown 截面（仅可用 `opening`，**严禁使用 `closing`**）；② 法乙 `22/23~24/25` PitchAPI = `0%`（先剔除法乙）；③ `22/23` 葡超/德乙/法乙 multi = `0%` 及早期 `advanced`/PPDA = `0%`。
- **M2 四联赛全特征专属模型验真与正式止损（[JC_V33_m2_fullfeat_report.md](research/experiments/EXP-JC-V33-BIG5/JC_V33_m2_fullfeat_report.md)）**：
  - 独立构建英冠/葡超/荷甲/德乙 4 联赛 19:00 真早盘全特征底表（28 项全特征 vs 16 项精简特征，覆盖率 `xg 93.9% / 24h变盘 100.0% / opening跨庄 95.9% / Elo 99.7%`，全流程 `10.3s`、暖启动滚动训练 `1.87s`，单测 `3 passed`）。
  - **7 档 LogLoss 全败于 `Prior_V2`**：Dev 汇总 `Prior_V2 = 1.71235`，最优 `M2F_slim16_l2_200 = 1.71348` / `M2F_full28_l2_200 = 1.71388`；
  - **主任 `2 串 1`（`R5+, cap=1`）单打全亏且严重稀释 M1**：`M2F_slim16_l2_200` 稳胆配价值单打 Dev `17` 注 / 命中 `17.6%` / **`-9.78u` (`-57.55%`)**（3 季全亏，`26/27` 0 注），`M2F_full28_l2_200` 单打 Dev `25` 注 **`-1.17u` (`-4.67%`)**；`M1+M2` 联合将 M1 从 **`+20.11u` (`+18.80%`, DD `13.40u`)** 稀释至 **`+3.72u` (`+2.48%`, DD `22.29u`)**。
  - **2026-12-10 二次终审补测（强正则 `L2→20` + 分域对齐 `M1→M2` 零样本迁移 + `M1+M2` 联合训练 + 零稀释「孤腿救腿」）**：`M1→M2` 迁移（`T_aligned_l2_10`）确能在概率上小幅反超 `Prior_V2`（Dev LL7 `1.71172` vs `1.71235`，`Δ=-0.00063`；`26/27` `1.68028` vs `1.68361`），但该微弱边际跨不过竞彩 `2 串 1` 约 `22%` 双腿抽水——规则 B 下全线 M2 单打仍深亏（`-35.6% ~ -100%`），且即使锁死全部纯 `M1+M1` 票、仅用落单 M1 孤腿配 M2 救腿，所有路线新增救腿票 Dev **100% 亏损**（`-0.16% ~ -23.89%`）、`26/27` **全部 0 命中**（`-2.00u ~ -3.00u`）。**M2 主任线经完整终审正式永久止损，主任 `2 串 1` 锁定纯 M1 五大联赛。**
- **主线 C 传统足彩 `任 9` 换芯复验止损与引流基线定型（[ZC_V33_rj9_report.md](research/experiments/EXP-ZC-V33/ZC_V33_rj9_report.md)）**：
  - 独立复现 `EXP-ZC-v2` 零泄漏双账本（不含派奖基础奖金 + 自稀释 `J/(L+n)`、严格 `draw_date < sale_date` 因果 B0 避火锅、`Rect9/T3/T4`），3 组同场打擂（`Arm 0` 老 V1 基线、`Arm 1` 新多庄外盘共识先验、`Arm 2` `JC-V3.3` M1 严格截售前 `3,706` 场换芯），单测 `3 passed`，全流程 `29.1s`。
  - **盈利线彻底止损（含 2026-12-10 复核证伪）**：受传足 36% 法定抽水（64% 返还率）硬制约，三组在全覆盖零泄漏口径下自稀释 ROI 全面深亏（`b0_rect` ALL：`-29.69% ~ -33.97%`；5 万封顶 `-37.86% ~ -41.83%`）；经 2026-12-10 复核 `EXP-ZC-v2/outputs/metrics.json` 确认老 `H2 +22.22%` 系 2 期巨奖离群幻觉（封顶 5 万 `-7.08%`，去 Top2 `-40.47%`），反众望/期望奖金 8 路探针亦全线深亏（`-21% ~ -44%`）。**主线 C 盈利线正式永久止损。**
  - **2026-12-10 拍板定型传统足彩「高命中引流产品」基线**（不作自营盈利主线；去花哨开关、极简抗过拟合）：
    - **统一运行窗口**：每年 **`9 月 15 日 ~ 次年 5 月 10 日`**（一口气剔除五大夏休、开季前 4 轮磨合期及 5 月底无欲无求收官战；其余时段挂休赛期停更）。
    - **升级版全生态预测底座**：五大联赛沿用 `JC-V3.3`，其余 68% 非五大（欧战/次级/国家队/杯赛）融合截售前 Bet365 1X2 + 亚盘/大小球双泊松反解 + 竞彩主任赔率，加因果温度校准（`alpha ≈ 1.08`）与精选 5 项跨 4 年有效特征（欧战 LL `-0.00120`、国家队 `-0.00244`、国内杯赛 `-0.00391` 全面优于 `Arm 2`；核实历史 `fixture_odds_history` 无赛前 Pinnacle/Crown，多庄分歧待未来线上实时积累）。
    - **任 9 主打引流基线**：**`1,024` 元 · 最多 `4` 票（贪心高密度标准复式）· 严格因果 `Top 50%` 挑期** —— 2023Q2–2026 黄金季实测 `180` 期（**`1.68 期/周`**），均花 `948` 元，实测命中 **`58.3%`**、最大连黑 **`4 期`**、均奖 `1,628` 元、自稀释 ROI **`+0.2%`**（4 个赛季稳守 `52.5%–61.0%`、连黑全 `<= 4` 期）。
    - **任 14 大预算副栏基线**：**`4,096` 元 · `1` 票标准复式（`Rect14`，不拆 4 票）· 严格因果 `Top 50%`（或 `Top 40%`）挑期** —— 2023Q2–2026 黄金季 `Top 50%` 实测 `118` 期（**`1.16 期/周`**），实测一等 **`12.7%`** / 任意奖 **`32.2%`**、任意连黑 `10 期`、自稀释 ROI `-0.1%`（封顶 5 万 `-8.4%`）；不加“跳过欧战开关”与“S 级重点标签”。
    - **前端排雷标签（仅展示、严禁改算票概率）**：对热门场（`p_fav >= 55%`）展示 5 条跨 4 年同向实证红灯提示——低大小球闷战（`<= 2.25` 球，`+5.78pp`）、Elo 名气虚胖（`< 盘口 - 8%`，`+3.42pp`）、欧赔退热（`> 2.5%`，`+3.39pp`）、平赔悄悄压低（`> 1.0%`，`+2.42pp`）、欧亚倒挂（`< -1.5%`，`+2.34pp`）；红灯绝不用于手动扣减算票引擎底层概率（实测会劣化命中与 ROI）。
    - **2026-12-11 出单时机与国家队/欧战期实证定案**：
      - **截售前 `T-3h` 黄金出单点**：基于黄金季 `465` 期逐笔外盘/竞彩赔率实测，`T-3h` 覆盖率与 `T-0.5h` 完全齐平（`70.9% / 70.3%`），LogLoss 仅差 `+0.00037`（概率偏差 `0.40%`），任 9/任 14 命中无折损（提前至 `T-6h` 或 `T-24h` 均明显掉覆盖与一等率）；黄金季 `571` 期按 `T-3h` 有 `86.1%` 落于 `17:30–19:00`（`55.3%` 在 `19:00` 整点），后台提前 5 分钟启动，同刻先传足后早盘。
      - **国家队期与欧战期全留存（不加人工剔期开关）**：黄金季拆解实测国家队期（`nat >= 6`）任 9 `23` 期命中 **`69.6%` / ROI `+68.1%`**、任 14 `12` 期一等 `16.7%` / 任意 **`50.0%`**（剔除致任 9 ROI 暴跌至 `-9.9% ~ -13.3%`）；欧战期（`eu >= 6`）任 14 `21` 期任意 **`38.1%` / ROI `+42.5%`**（剔除致任 9 连黑扩至 `5–6` 期、任 14 ROI 恶化至 `-9.1% ~ -10.9%`），确认全保留最均衡且国际比赛周不断更。
- **主任总进球数（`TTG`）全量补抓、摸底与强模型终极验真止损（[JC_V33_ttg_report.md](research/experiments/EXP-JC-V33-TTG/JC_V33_ttg_report.md)、[JC_V33_ttg_sota_report.md](research/experiments/EXP-JC-V33-TTG/JC_V33_ttg_sota_report.md)）**：
  - 经官方公开接口 `getFixedBonusV1.qry` 无报错补齐五大联赛 **`5,806` 场**历史秒级流水落入隔离库 `data/jingcai_lottery.sqlite3`（`jc_ttg_history` `20,503` 条 + `jc_extra_odds_raw` 同步留存 `hafuList` 半全场 / `crsList` 比分 / `singleList` 单关标记）；同步新建每日在售实时快照脚本 [sync_sporttery_onsale.py](code/ingest/sync_sporttery_onsale.py)（直连 `getMatchCalculatorV1.qry`，含 `HAD/HHAD/TTG/HAFU/CRS` + 单关 + 玩家支持率 `vote`，已在 `cloud_scheduler.py` 预埋 `CLOUD_SYNC_SPORTTERY_ONSALE` 非阻塞开关，**暂未推 ECS 投产**）。
  - **真实返还率与概率打擂（R5+ `3,710` Dev / `338` 盲测 `26/27`）**：主任 `19:00` 总进球数真实返还率均值仅 **`81.67%`**（中位数 `83.01%`，尾部重抽：`7+球` 盲买 `-52.4%`、`6球` `-29.3%`）。**纯零参数外盘泊松（`M1_WW_Poisson`）全场最优**（Dev LogLoss `1.84702` vs 主任去水 `1.85227`，`26/27` `1.86960` vs `1.87492`）；升级 58 项大小球专属特征 + Pinnacle 跨庄 + 双变量泊松 Dixon-Coles（`rho = -0.0038`）+ LightGBM（`1.86829`）+ CatBoost（`1.85433`）+ 集成（`1.85202`）36 窗全部劣于纯外盘泊松。
  - **玩法与物理天花板定案**：① 强模型在单选与任意双选上全线亏损（`-10% ~ -35%`），且抬高 EV 门槛因赢家诅咒反而更亏；② 仅零参数 `M1_WW_Poisson` 中赔 `2.5–6.0` 单选（`EV>=0`）有极低频捡漏（Dev 3 年 `41` 注 `+13.30u / +32.4%`，`26/27` `2` 注 `+2.50u`，月均仅 ~1 单）；③ **双选总进球（不管相邻或任意双选）受泊松方差锁死，实用单量命中率上限仅 `53%–56%`**，中赔区（`[1.65, 2.60]`）`EV >= 0` 三年为 `0` 单，强行压低总球数冲 `60%+` 致 `26/27` `0` 单；④ 若纯做高命中率引流展示，三选 `1/2/3 球` 可达 `72.8%–75.0%`（但均赔仅 `1.18–1.20` 且 ROI `-11% ~ -13%`），远不如已验绿的 **胜平负/双平稳胆池（`70.2%` 命中 + `+5.19%` 正 ROI）**。**主任总进球数（含双选高命中线）正式永久止损。**
- **主任半全场（`HAFU`）与 `ww` 胜/双平池临场避雷针及特征终审收口（2026-12-10 晚，已完成）**：
  - **主任半全场（`HAFU`，`5,772` 场历史 `19:00` 流水）正式止损**：均值返还率仅 `81.87%`（9 项盲买全亏 `-10.3% ~ -27.8%`），`胜胜+平胜` 合买赔率（`1.614`）略差于直买主胜（`1.620`），逐利 EV 单 3 年仅 `23–45` 单；重点核查高命中搏单甜点（`单选赔率 >= 1.80 & p >= 46%`，`H3` Dev 表面 `115` 单 `51.3%` 命中、均赔 `1.86`、`-4.84u / -4.2%`，其中 `胜胜 89` 单 `52.8% / -1.4%`、`负负 26` 单 `46.2% / -14.0%`）的分季结构后抓出致命断层——**体彩自 `25/26` 起再砍半全场返还率至 `79.76%`（`26/27` `80.65%`）**，`p0 >= 46%` 场次最高赔率被封死在 **`1.72`**（`>= 1.80` 甜点在 `25/26` 骤降至 `3` 单、`26/27` `4` 单，零参数融合版直接 **`0` 单**）。**半全场正式止损，不纳入上线。**
  - **`ww` 胜/双平池（改良 2）特征渊源、`T-20` 临场避雷针与首发特征终审**：
    - 特征渊源确认：现行 `59` 项特征系 **100% 纯 `19:00` 早盘体系**（`41` 项复用 V3.3 早盘底座 + `18` 项 1X2/大小球/24h-6h早盘变盘/Elo/Pinnacle 开盘分歧与攻防状态，含 `0` 项临场首发）。
    - `T-20` 临场避雷针实证否决：按生产 `predict_daily.py` 精确口径现算全部命中单的亚盘 6h 泊松等效线 `steam_6h`（覆盖 `100%`），`<-0.035` 拦全池 `66` 单在 Dev 未止损（被拦单命中 `66.7% / +0.19u`），且在 **`26/27` 误杀 `7` 单大肉（`+3.06u`，将 `+5.12u` 砍至 `+2.06u`）**；仅拦胜单在 `26/27` 同样全线误杀（`-1.34u ~ -3.06u`），拦双平四档全线误杀（被拦命中 `66.7%–100%`）；改用 `19:00 → T-20` 1X2 胜率跌幅呈明显非单调噪音（跌幅最深的 `<-4.0%` 反而 `4` 战全红 `+1.83u`，`26/27` 拦 `2` 单全红 `-0.90u`）。
    - 特征优化与临场首发消融（36 窗严格因果）：叠加 `11` 项 `V2_LIVE_ONLY_CORE` 临场首发特征后集成与纯线全面退化（LL7 均劣化，集成 Dev `+13.39u → +12.21u` / DD `7.94 → 9.68` / `26/27` `+5.12u → +4.67u`，纯线从 `+11.57u` 崩至 `+0.88u`）；套用 `V2_5_PRUNE` 删特征致 Dev 收益腰斩（`+6.27u / +2.40%`）；精简 24 核纯线性明显弱于 59 特征（`+5.99u` vs `+11.57u`）。**彻底定案锁定现行 `59` 特征纯 `19:00` 早盘 `V2_ens_l2_120` 改良 2，不接临场避雷针、不加临场首发。**

### 2.6 工作区状态与禁提项

- **2026-12-12 晚间线上早盘抢修与本地根治方案 B 收口（线上 4 板块已全部恢复；方案 B 已纳入 Git，暂未推 ECS）**：
  - **12-12 线上早盘抢修与 4 个踩坑沉淀**（排障标准处置已落入 [线上运维与排障手册](docs/线上运维与排障手册.md) §4）：
    1. **属主污染导致 19:00 断单**：前期 `root` 模拟残留 `root:root` 的 `output/每日推荐/v2_picks_2026-12-12.html`，致 `18:57` `football` 定时任务报 `PermissionError` 并耗尽 3 次重试（`early:2026-12-12: exhausted`）；已全目录 `chown -R football:football` 根除。
    2. **过 `19:00` 自动调度器晚盘拦截**：重置 `cloud_scheduler_state.json` 后走自动调度器因内置 `CLOUD_MANAGES_FAILURE_ALERT=1` 触发“已过早盘定稿时间，禁止使用晚盘补算”；改用 `football` 直跑 `local_auto_refresh.py --once --slot early --date 2026-12-12` 成功补出全维早盘并回写 `success`。
    3. **手动补跑漏带 `CLOUD_RUN_ADDONS=1`**：直跑 `local_auto_refresh.py` 时未传 `CLOUD_RUN_ADDONS=1` 跳过扩展早盘，需显式带该变量或单补 `predict_addons --early-date`。
    4. **体彩最新快照被晚盘覆盖致主任 2串1 `missing_data`**：`19:29` 重试覆盖了 `data/runtime/sporttery_onsale_latest.json`，超出 `run_early_addons` 严格的 `18:55–19:00` 校验窗导致 `matched_onsale_matches=0`；已从隔离库 `data/jingcai_lottery.sqlite3`（`jc_onsale_snapshots`）取回 `18:56:37` 原始 41 场早盘快照补算并重发魔搭（`19:48:14` 上传完成）。当日 4 板块已齐全上线：全维早盘（3 条记录 / 看板 1 条主推）、早盘稳选 2 单（斯图加特主胜、皇家贝蒂斯主胜）、主任 2串1 1 注（匹配 11 场，周六007 卡利亚里让负(-1) + 周六010 伊普斯维奇让胜(+1)，综合 `2.544x`）、传足 `26183` 期（18:56 上线，任9/任14 均出票）。
  - **体彩简称对齐与上游历史 `team_id` 漂移根治（本地方案 B，暂未推 ECS）**：
    - 涉及文件：`code/ingest/sync_sporttery_onsale.py`、`data/reference/球队别名.csv`、`model/pipelines/predict_addons.py`、`model/features/v32_new_features.py`、`code/app/audit_data.py`、删除 `data/reference/v33_event_history.json` 及对应单测（`tests/test_sync_sporttery_onsale.py`、`tests/test_predict_addons.py`、`tests/test_production_parity.py`、`tests/test_audit_data.py`）。
    - 核心改动：① `sync_sporttery_onsale.py` 解析并入库 `home_team_all` / `away_team_all`（含 SQLite 自动迁列），`球队别名.csv` 安全回填 125 条无冲突体彩简称，`predict_addons.py` 将 `CN_NAME_PATCH` 收缩至 6 条次级兜底，匹配改为「全称 → 简称 → 同联赛同日唯一前缀兜底」并输出 `[addons-early][WARN]` 与 `unmatched_big5_onsale`；② `v32_new_features.py` 移除 `v33_event_history.json` 静态补丁，改用 `_canonical_team_key` 按规范 `球队ID` 统一归并历史漂移 `team_id`，事件缓存升至 `schema_ver=2` 并绑定 `球队对照.csv + 球队别名.csv` 哈希自动失效；`audit_data.py` 新增 `fixtures-multi-team-id` 巡检。
    - 影响与验收：近 80 场五大（320 行）仅 3 场西甲 F09 有合理合并修正（英/德/意/法 0 差异）；6 组相关单测 **33 passed, 1 failed**（唯一失败为 `tests/test_v32_online_parity.py::test_s_tier_event_features_match_saved_offline_cols`，`state_adj_event_edge`/`state_adj_corner_shift` 误差 `< 1e-6`，`ad_event_edge` 对比旧合并前离线 parquet 差 `0.004876`，推 ECS 前需确认是否同步更新该离线基线）。

- **2026-12-12 傍晚收口（轮空参考关闭、全量 21 场模拟与体彩简称急救补丁，已同步 ECS 与魔搭并已提交 Git）**：
  - **关闭传足轮空单场参考并清旧**：`predict_addons.py` 整期轮空不再输出 `2x3` 单场参考（`ref_selections=None`、`reference_strategy=None`），`web_studio/index.html` 无参考时直接展示简洁轮空提示卡片；已备份并清空 ECS 上第 `26182` 期旧参考并手动重发魔搭生效。
  - **全量 21 场 `18:55` 隔离模拟验通**：在 ECS 跑完 `sync_presnap.py`（53 场赔率、96 份阵容，覆齐今日 21 场五大）+ 体彩在售 41 场 + V3.3 早盘（1 正式 + 3 稳健）+ `ww`（3 单）+ 传足 `26183`（实时补抓达 14/14，任 9 `35.46%` 差 `-0.445%` 轮空，任 14 `4.442%` 过线出票 3,888 元）+ 看板 Feed 组装。
  - **抓出并急救修复线上体彩简称漏匹配**：发现体彩在售接口返回简称导致今日 2 场（`周六010` `伊普斯`、`周六011` `布伦特`）及明日 2 场（`周日009` `诺丁汉`、`周日012` `拉科`）未匹配，其中 `周六010` 正是今日唯一过线 2 串 1 的一条腿；已紧急将 4 条简称补入 `predict_addons.py` `CN_NAME_PATCH`（`13 passed`）并同步 ECS（今日五大匹配 `9/11 → 11/11`）。已核实历史训练走主库英文队名/ID、历史回测走离线 `lottery_fixture_bridge`（4 队历史已桥接），均不受该缩写影响。
- **2026-12-12 传足 V3.3 [预警与轮空参考专项](research/experiments/EXP-ZC-V33/ZC_production_audit.md#2026-12-12-预警与轮空参考专项)**。正式任 9 维持上限 1,024 元、4 票，6 种历史策略均亏损。基准 107/214 期中奖，36 期回款超过成本，按官方基础奖净亏 89,664 元。旧库 24 期汇总金额与基础奖明细不一致，复核优先读明细。轮空参考切换到精选 3 场双选，覆盖 492/576，192 期无全错。看板正式展示胜、平、负。

- **2026-12-12 看板 V3.3 已部署魔搭**。渠道改为单行，保留英文模型铭牌、四栏数字角标和动态定稿时间。任 9 每张票、任 14 各自独立显示 14 格赛果，整套和单票只展示金额、不展示注数；页面赛果和选号统一显示“胜、平、负”，底层结算仍用 `3 / 1 / 0`。轮空时展示概率合计最高的 3 场双选参考，不作为正式票或战绩。前端与生产推理变更均已发布，旧快照与历史结算不回写。
- **传足 V3.3 [四季输入对照](research/experiments/EXP-ZC-V33/ZC_production_audit.md#2026-12-12-传足-v33-四季输入对照)**。修正后任 9 命中 107/214，任 14 一等奖 9/125、一二等合计 35/125。保留自动 1～4 票及预算。历史回放未验证线上固定门槛，也未改历史战绩。

- **2026-12-12 生产后端部署**。轮空期已切换为概率合计最高的 3 场双选参考，任 9 / 任 14 正式出票策略和预算保持不变。同步 16 个生产文件至 ECS，三个冻结包均通过清单 SHA 校验，回滚包为 `/opt/euro_football_pipeline/output/backups/codex-20261212.tar.gz`，调度器 timer 已恢复 `active`。下期预测将采用新轮空规则，第 26182 期原实单仍记录 0/5。
- **2026-12-12 本轮新增运行与交接要点**：
  - 早盘修复轮次恒为 0 和训练/线上特征不齐，校验 59 列及顺序，缺列直接失败；轮次按主客队较少已赛场数加一。竞彩在售数据增加销售日、销售状态和时间校验。
  - 传足统一截售前 185 分钟的报价窗口；18:55 启动，截售前 3 小时定稿。任 9 以多票评分对应多票门槛。报价按场次 ID、比赛日和球队核验。定稿后重发保留原文件。
  - 传足与 18:55 早盘共用本批赛前采集，临场独立采集。过定稿时点后拒绝晚到报价。扩展运行失败写入状态并触发现有告警，发布端排除失败/计算中日期，避免显示为正常空单。
  - 每次定稿的私有输入、报价、特征、概率、推荐和模型指纹存入 `output/studio_feed/snapshots/audit/`，不随公开 feed 发布。
  - 模型包训练量：JC `7,673` 场、ww `7,673` 场、传足 `8,843` 场。同步前先用独立候选目录验包和复算，ECS `active.json` 中登记 SHA-256。后续复核发现，JC/ww 缓存最新开球时间为 `2026-12-03`；截至 `12-12`，主库另有 48 场已完赛且已成熟比赛未进入这次训练。尚未逐场确认它们是否都具备实验要求的 19:00 报价等训练条件。虽然已给月训增加刷新选项，但本次训练没有使用它，新包仍沿用截至 `12-03` 的缓存。
  - **传足模型与实验口径已对齐上线（2026-12-13）**：`predict_addons.py` 已固化任 9 / 任 14 求解器确定性并按赛季严格因果 OOF 估算门槛，且已于 2026-12-13 按新预算 `1,296 / 6,144` 重建 `zc_leadgen_base.joblib`（新门槛 `39.290% / 5.548%`）并同步上线 ECS，历史已推 `26182 / 26183` 不回写。
  - 同一冻结输入线上、本地逐项复算一致：昨日 4 场和今日 15 场早盘；昨日传足 13 场有效比赛。ECS 预热后今日 15 场推理约 `8.6` 秒，峰值内存约 `528 MB`。完整冷启动曾用约 `252` 秒，接手时继续观察每日预热和缓存失效后的耗时。
  - 回滚文件位于 `/opt/parity-20261212-1302/previous.tar.gz`；历史映射补丁前的事件特征代码在同目录 `before-event.tar.gz`；新增文件列在 `new-files.json`。上述 2026-12-12 生产改动已随后续提交入库（含 `4504cc7` / `5feaadf` / `fb8be57`）。私有快照复算命令为 python -B -u scripts/audit_production_parity.py --packages model/artifacts/addons output/studio_feed/snapshots/audit/early_日期.json。
  - 接手后先检查 `2026-12-12 18:55` 早盘日志、audit 快照、扩展状态和实际定稿，再用同一快照复算并跟进首次结算。传足后续按每期截售时间 `T-3h` 定稿、提前 `5` 分钟启动。
**2026-12-12 传足定稿与赛果**：对外按截售前 3 小时定稿，后台提前 5 分钟启动，取消 18:50 固定错峰。传足从单场开球后 110 分钟起独立补查至 4 小时，体彩结果覆盖预估；轮空不显示整票输赢，单场选号、赛果和复制按主队视角展示胜、平、负，底层仍用 3 / 1 / 0。详见[线上运维与排障手册](docs/线上运维与排障手册.md)。

- **魔搭看板 2026-12-12 视觉与交互精修收口（`88 passed`，已推魔搭 `kenny12334/data_board` `Running`、同步深圳 ECS 并已提交 Git）**：
  - 涉及文件：`web_studio/index.html`、`web_studio/app.py`、`web_studio/README.md`、`tests/test_web_studio_v2.py`、`HANDOFF.md`（本机另有未追踪预览样例 `output/studio_feed/_local_preview_feed.json`，已 gitignore 勿提交）。
  - 核心改动：四栏统一冰川天青 `现役模型` 铭牌（Microsoft YaHei 800 加粗，桌面 `12px` / 手机 `11px`）；`早盘稳选` 升级为暖橘玻璃 + 双道不等宽柔白光 `5.6s` 匀速扫光；全站主绿由深墨绿提亮为球场翡翠松绿（`#093c2b → #0d4f38 → #116045`），`综合 2.48x` 换亮琥珀金徽章，`战绩` 副标改正红，全站暖金提亮；`？说明` 按钮与展开说明卡统一浅天青渐变；`任9 · 任14` 期数条与 `全维足球` 日期条抽出为独立吸顶条与 `主任 2串1` 对齐；`待赛前15分确认` 精简为 `赛前15分确认` 并在手机端落至 `早盘初筛` 与开赛倒计时中间；修复轮空期含下期预告（如 `26183`）时 `tabSignature("lottery")` 为空导致红点点击不消的 Bug。
- **魔搭前端 4 栏初版上线、30 天全维历史聚合与 ECS 首轮实跑排雷（2026-12-11 历史记录；轮空规则已于 12-12 更新）**：
  - `web_studio/index.html` 与 `web_studio/README.md` 按体系收敛为 4 栏（默认首屏 `主任 2串1` → `任9 · 任14` → `全维足球`〔顶部内嵌独立暖金 `★ 早盘稳选`，标 `19:00 定稿 · 无需等临场` 并保留 `1.46x` 参考倍数〕→ `历史回顾`）；全站统一 `竞彩 → 主任`、`出单 / 19:00 更新 → 定稿 / 19:00 定稿`；手机端 4 格图标导航（附动态节奏副标 `19点定 / XX点定 / 稳选+临场 / 战绩`）在直连 `https://kenny12334-data-board.ms.show/board` 时固定底部并支持**上划隐藏、下划立刻弹回**，在 `www.modelscope.cn` 外层超高 `<iframe>` 中自动检测 `window.self !== window.top` 切回顶栏下方吸顶（`body.in-iframe`，同时弹窗顶部对齐避免被 iframe 吞底栏/偏下），桌面端深色高对比导航胶囊，顶栏下方常驻两行微信/快手原版图标引流条，首次访问弹出 V3.3 五项更新公告弹窗（`localStorage` 键 `zz_notice_dismissed_v20261211`）；
  - `主任 2串1` 标 `19:00 定稿 · 临场不变`，赛果统一为 `✓/=/×` + `⚽ H:A`，历史回顾按 `每单 ¥1,000 模拟` 展示元级模拟净盈亏与等比走势图；`早盘稳选` 历史回顾独立仅统计准确率；`全维足球` 保留纯净手数并接入内联自定义 `hand-warm.svg`，**后端 `publish_to_modelscope.py` 新增 `_load_football_history()` 聚合近 30 日已完赛有效单至 `addons_recap.football_settled`**（不动旧 `recent_settled=[]` 契约；线上已验绿下发 `12-05 / 12-06` 共 8 条真实实盘记录，且在 `主任 2串1` 尚无完赛单时「历史回顾」默认自动优先展示 `全维足球`）；
  - `任9 · 任14` 顶栏期号胶囊上限 3 期，将下期定稿预告上移至期号胶囊上方（`_load_addons_feed` 已修复跳过已定稿期号，发完 `26182` 后立刻预告 `26183` 期）；票卡各自显示概率、14 格赛果与金额，不展示注数；历史全期明细表 `任9 / 任14` 两列各自独立渲染 `轮空 / 进行中 / 命中 / 未中`。旧版“互不重叠”文案与“轮空方案 A”已由 2026-12-12 新规则取代。
  - **当前轮空参考规则**：轮空单场参考功能暂未完善，新定稿的轮空期已关闭输出（`ref_selections=None`、`reference_strategy=None`），看板仅展示简洁轮空提示卡片，不参与正式票、奖金或命中战绩；任 9 / 任 14 正式组票策略和预算不变，旧期历史不回写。
  - **全链路实跑审计并修复 6 项生产 Bug（`2bac663` + `116b9c1` + ECS 环境修复）**：
    1. `predict_addons.py` `_norm_cn_team()` 曾调用 `loose_key(translate_name())` 清空全部中文致队名匹配 100% 失效 → 改为保留 `0-9a-z\u4e00-\u9fff`，并审计 `lottery_fixture_bridge` 全量 `31,514` 条历史记录，补齐 8 处别名差异及次级队名至 `CN_NAME_PATCH` 实现 **100% 历史桥接覆盖**；
    2. `_extract_1x2_from_odds_json()` / `_extract_ah_gl_from_odds_json()` 未解包 5Dollar 嵌套 `{"opening": {...}, "closing": {...}}` 结构致 `odds_snapshots` 解析归零 → 新增 `_unwrap_odds_phase()` 与 `_extract_1x2_open_from_odds_json()`，同步恢复开盘 4 字爆冷预警；
    3. `fetch_zc_extra_odds()` 曾跳过五大且误调无赔率端点 → 改写为仅对 `already_have` 缺失场次调 `/fixtures/{id}/odds` + `odds_block()`；
    4. `cloud_scheduler.py` 截售前 185 分钟的 `zc_predict` 同步刷新 `sporttery_onsale_latest.json`（此前仅 `early` 触发）；
    5. **ECS `.env` 损坏换行修复**：查出 ECS `/opt/euro_football_pipeline/.env` 末尾被拼成 `nCLOUD_SYNC_SPORTTERY_ONSALE=1nnCLOUD_RUN_ADDONS=1n`，已拆分为独立两行并重置 `football:football` 属主；
    6. **ECS `venv` 补装 `catboost-1.2.10`**：查出 `18:57` 早盘 `predict_addons --early-date` 因缺 `catboost` 无法加载 `ww_win_dd_ens.joblib` 而跳过产出，已在 ECS `venv` 安装 `catboost-1.2.10` 并补跑今日早盘 addons（`0.7s` 产出 `ww 0 单 / jc 0 注`）重发魔搭验绿。
  - **上线口径澄清与运维备忘**：
    - **历史回顾冷启动与窗口口径**：新上线 3 个附加系列（`主任 2串1`、`任9 · 任14`、`早盘稳选`）历史回顾从 2026-12-11 起随 ECS 实跑自动累计，不会回填离线回测；后端 `publish_to_modelscope.py` 对全维足球、`ww_win_dd`、`jc_parlay` 与传统足彩均全量累计下发（不限 365 天；传足仅裁剪 3 期外明细），前端 `web_studio/index.html` 默认展示近 `30` 日，切到 `累计` 时顶部统计与走势用全量、下方明细默认先渲染近 `30` 天并支持下拉触底或点击按 30 天续载；
    - **传足 `任14` 完备性门槛与 `荷乙` 备忘**：`solve_sfc14_rect1` 要求 14 场赔率全非空（缺任意 1 场返回 `None`），`solve_rj9_multi_rects` 仅需 `>= 9` 场；周五小期（如 `26182`）含荷乙暂未入 `ZC_LEAGUE_ALIAS_TO_5D`（可后续按需补充荷乙 5Dollar 联赛 ID），周六 `26183` / 周日 `26184` 已验 14/14 全覆盖；
    - **ECS 同步说明**：本机 `D:\euro_football_pipeline` 为本地独立 Git 仓（无远端 remote），同步 ECS 统一按 [线上运维与排障手册](docs/线上运维与排障手册.md) §3.2 用 `scp` + `chown football:football`；今晚所有改动均已同步 ECS 并完成 12-11 首轮实跑验绿；
  - **传足爆冷预警历史实证（只读审计 `zc.parquet` `3,850` 场 `p_fav >= 55%` 热门场）**：热门未胜（爆冷）中稳定约 **`61%–63%` 为平局、`37%–39%` 为爆冷输球**（全热门基线爆冷 `31.4%` = 平 `19.3%` + 负 `12.1%`；`低大小球闷战 <=2.25` 爆冷 **`43.8%`** = 平 `27.7%` + 负 `16.1%`；`热门退热` **`36.9%`**；`平赔压低` **`35.6%`**；`欧亚倒挂` `28.0%`）；
  - 已清理 `data/runtime/` 下全部临时演示/统计脚本（`demo_full_feed.json`、`_quick_audit.py`、`_redflag_stats.py` 等）。
- **重训时点实证（2026-12-11，详见 [研究发现与模型全景](docs/研究发现与模型全景.md) 第 4 节）**：4 系列对比「每月 1 号 vs 每月第一个周一」及频率 / 锚定日扫描（周、双周、月 1/8/15/22 号、双月、季），LL / Spearman / 任 9 命中均无可检出差别，ROI 差异属小样本噪声；选中单平均预测概率稳定于 `65.8%~66.2%`，换重训日**无需重调阈值**。结论：维持「每月第一个周一」本机重训，阈值不动；仅在换模型结构 / 加特征 / 概率尺度明显漂移时重核（重训后对比选中单预测概率与近期实际命中率，漂移 > 约 3 个点再调）。验证脚本为一次性临时脚本，未入库。

- **首波 4 系列历史提交与同步记录（`eb0b0ab` → `2bac663` → `ad5b257` → `116b9c1`；本地仓库无远端 remote）**：这些提交包含最初的生产链路、4 栏看板和文档。2026-12-12 至 12-13 后续修复、独立审查归档与 UI 更新已随 `4504cc7` / `5feaadf` / `fb8be57` 提交；后续提交前仍须先审阅 `git status --short`，勿将 `raw_oof/`、`checkpoint/`、大型 `.parquet` 等研究缓存加入版本库。
- **更早已提交收口（`8bcedc8`）**：上述已同步 ECS 且验绿的生产代码/配置、单测、文档、轻量实验脚本/报告与 `scripts/sync_coaches_local_to_ecs.ps1` 均已纳入 `8bcedc8` 提交；`tools/gemini_antigravity_ext/`（含本机扩展内联审批、思考区合并单行与进度展开记忆）及 `D:\mcp-hand\client\daemon.mjs`（`ws_grep` 异步防卡死修复）属本机辅助工具，已在 `.gitignore` 忽略。
- **严禁 `git add` 的大产物**：`research/experiments/EXP-V33-C0-C1/raw_oof/`、`research/experiments/EXP-V33-M2-CLEAN/windows_*/`、`research/experiments/EXP-V33-M2-FULL20/checkpoint/` 以及实验目录下所有大 `.parquet` 缓存（如 `full20_dataset.parquet`、`clean4_oof_2seed.parquet`、`jc_v33_big5_oof.parquet` 等）。

---

## 3. 下一步行动路线（按优先级执行）

### 2026-12-14 最新优先级与待办（止血已上线，接续 Codex 6.3 诊断 30 天路线图；目标版本未指定）

1. ~~五大临盘在线偏移根治、B 方案终盘+抖动包（`prod-v33-live-20261214-c1-j1`）与重标定 VIP 头上线、PitchAPI 单场赛前主裁 `0% → 100%` 修复、中文队名匹配修复、线上特征红灯邮件告警与 54 特征体检脚本~~（已于 2026-12-14 00:56 全部完成、推 `0153047` 并实机验绿深圳 ECS）。
2. **Codex 6.3 全栈诊断报告核心结论与待落地清单（全文见 [2026-12-13_codex_astra63_full_diagnosis.md](research/audits/2026-12-13_codex_astra63_full_diagnosis.md)）**：
   - **总架构判断**：模型成熟度已明显领先于实盘服务与产品运营成熟度；未来 30 天**暂不进入杯赛 `M3`**，重心放在**实盘兑现、端到端时延、风险监控与魔搭产品摩擦修复**（先让 `V3.3` 的每一次判断及时、准确、清楚送达并可复核）。
   - **5 组实测锚点**：早盘原玩法原方向留存仅 `61.17%`（482/788）；最终推荐中早盘完全未出现占 `49.43%`（563/1,139，临场触达决定一半策略价值）；其他五大线有内容时默认首页「主任 2串1」仍为空占 `79.13%`（仅 86 天 vs 412 天）；全维牌盘占 `78.84%`，单日最高总投入 `13.5u` / 最差日 `-5.868u`（但实测简单设每日固定限额反降总收益且未改善最差日）；M1 对偶差分后跨市场特征高度共线（`xm_cor_to_goal` vs `xm_half_cor_ratio` 达 `0.991`），43/54 列并非等价独立信息。
   - ~~**第一批（第 1–3 天，实盘正确性与时间可观测性）**~~（已于 2026-12-14 上午完成本地开发、审阅与 207 项联合回归全绿，待同步深圳 ECS）。
   - ~~**第二批（第 4–7 天，魔搭低成本体验修复，不改四栏布局与后端全量累计）**~~（已于 2026-12-14 上午完成日期跟随、主任空态跳转、复核进度/公告持久化/手动刷新反馈改造并通过敏感词与 14 项看板测试，按拍板跳过评分标尺修改，待执行 `--deploy-studio` 推魔搭）。
   - **第三批（第 8–30 天，实盘数据复盘与 3 个受控轻实验）**：① **`2026-12-20` 线上首周联合复盘**：同步云端增量后运行 `python -B scripts/audit_live_feature_parity.py --track live --days 7` 核验主裁 `100%` 与全部 54 列全绿，复盘新版终盘+抖动临盘首周实盘表现、牌盘方案 C 3 列落盘及真实波次延迟 P95；② 做 3 个只读/轻实验（M1 执行滑点压力测试、合并 4 产线的统一只读敞口监控表、主任空状态跳转对照）；③ **`2026-12-27` 5Dollar Ultra 到期**前 2–3 天拍板续费或降级 Pro；④ **`2027-01-04` 每月第一个周一常规月训**一并隔离刷新本机 `v32_new_features.py` 规范球队键并重训四套模型；⑤ 若需评估 M2，仅保留德乙 1 次零调参资格核验，且务必先查 ESPN 能否补齐 M2 确认首发（当前 M2 PitchAPI 赛前确认首发仅 `0%–50%`）。
   - **30 天坚决不做**：不再给 `M1` 无差别塞库存字段、不重启 6 族 HPO/概率头替换/独立角球、不把 `M2` 拉回生产训练、不下调正式门槛、不把早盘提前到 `17:00/18:00`、不设固定每日累计限额、不取消后端全量累计历史。

### 2026-12-13 已收口历史待办（留档）

1. ~~传足任 9 浮点平局根治、严格 OOF 统一预算复核与 `1,296 / 6,144` 上线 ECS~~（已于 2026-12-13 全部完成，下期生效）。
2. ~~五大早盘 `0.72` vs `0.76` 水位评估与路线 B 重放~~（已于 2026-12-13 拍板维持早临统一 `0.76`，放弃 `0.72`）。
3. ~~竞彩 `Rule B` 与外盘 `ww` 改良 2 历史逐单底稿补齐对账~~（已于 2026-12-13 归档至 `research/experiments/EXP-JC-V33-BIG5/outputs/ledgers/`）。
4. ~~五大 E1 牌盘优势拆解、V4.0 牌数共同计数分布 MVP 与方案 C 硬熔断投产~~（已于 2026-12-13 完工：`card_drift_breaker_threshold = 0.06` + 私有快照自解释留档早临统一上线 ECS，`A8-30` 正式弃用）。
5. ~~第一性原理深审、4 组随机属性测试 + 结算防陈旧导出修复、真全量累计看板、Astra 4 刀性能/内存优化 + 56 行死代码清理上线 ECS~~（已于 2026-12-13 全部完工并推 GitHub `origin/main` 与深圳 ECS，备份 `pre-perf4-20261213.tar.gz`，脊柱峰值内存 `1,302 → 189 MiB`、检查点读写 `18.7×`、UTC 解析 `7×`、看板 `7.9×`）。
6. ~~球/角 `delta_log_mkt` 零调参体检与角球专项 Step 0–Step 2 完整闭环证伪~~（已于 2026-12-13 全部结案：确认仅牌盘需熔断，现役 `V3.3 C1` 角球主推已是现有数据帕累托最优）。
7. **新接手 AI 待办清单（按时间与优先级）**：
   - ① **承接外部专家评估结论**：若专家从 6 大未用库存里给出高物理机制 + 低自由度融合方案，先跑单特征去方向正交偏 IC 与小步证伪实验（严防 `>=1.80` 尾部过拟合）；若确认五大已撞天花板，直接封板五大并开干 **欧战杯赛 `M3` 外盘专项**（此前 500+ 场零爬取 MVP 仅用 `ClubElo + 盘口` 亚盘即达 `+26.62u / +16.14%`）；
   - ② **`2026-12-20` 线上首周复盘点**：核对 ECS 私有快照与 `*_scores.csv` 中牌盘方案 C 3 列（`league_card_drift_delta` / `card_drift_breaker_status` / `card_drift_breaker_reason`）落盘及首周有无误/漏触发，同时抓取一周 `[v2_daily]` / `[v2_serving]` / `[v2_builder]` 阶段耗时核验本次 4 刀优化的云端冷启动实效；
   - ③ **`2026-12-27` 5Dollar Ultra 到期**：临近前 2–3 天拍板续费或降级 Pro（降级仅需调整 `FIVEDOLLAR_MIN_INTERVAL>=6.5` 并验证抓盘耗时）；
   - ④ **`2027-01-04` 每月第一个周一常规月训**：趁月训将本机隔离的方案 B（`v32_new_features.py` 规范球队键）与 12 月新完赛一并隔离刷新历史特征、重训四套模型并更新 `big5_v32_s_tier_live_cols.parquet` 基线后统一推 ECS（**切勿提前单推 `v32_new_features.py`**）。

以下阶段 0–2 保留原阶段记录与运维时间表。策略取舍及待验证项以本节和[研究全景](docs/研究发现与模型全景.md#未来方向与验收顺序)为准。

### 阶段 0：低成本运维与仓库收口（已全部完成）

1. ~~**阶段 0.1：补齐 `26/27` 五大缺失多庄赔率并复核 VIP**~~（已完成，`L5b` 四季全正）。
2. ~~**阶段 0.2：注册本机 TM 换帅双周同步计划任务**~~（已完成：已注册 `EuroFootballSyncCoachesTwiceWeekly` 周二/周五 `09:00` 任务，并完成首次增量推送 3 队 34 行至深圳 ECS）。
3. ~~**阶段 0.3：整理干净 Git 提交**~~（已完成：提交号 `8bcedc8`，57 个文件，已严格排除 `raw_oof/` 与大缓存）。

### 阶段 1：核心研发主线（主线 A 已止损，新窗口直接推进主线 B）

1. ~~**主线 A（M2 六联赛去噪干净池双 seed 验证）**~~（已完成并正式止损：双 seed 复验 `25-26` 亏 `-26.80u` 且 `26-27` 负实水，全档未过准入门槛，不接入生产外盘线）。
2. ~~**主线 B：`JC-V3.3` M1 主任 `2 串 1` 定型与 M2 四联赛全特征专属模型验真**~~（M1 经 2026-12-10 复核已锁定 **`lin_avg_06_12_20`, `R5+`, `cap=1`, 规则 B `腿>=1.25, [2.00, 2.70]`, `p_hit`**，长期预期按 `+7%~10%` 记账；M2 四联赛经补测 `L2→20`、`M1→M2` 零样本迁移、`M1+M2` 联合与零稀释孤腿救腿后全部亏损，**正式确认永久止损**）。
3. ~~**主线 C：传统足彩 `任 9` 换芯复验与引流基线定型**~~（盈利线已永久止损；2026-12-10 正式定型为极简高命中引流产品基线：运行窗 **`9/15–5/10`** + 全生态多源温度 5 特征底座 + 任 9 **`1,024` 元 / 最多 `4` 票 / 因果 `Top 50%`** [`58.3%` 命中、连黑 `4` 期] + 任 14 **`4,096` 元 / `1` 票 / 因果 `Top 50%`** [`12.7%` 一等 / `32.2%` 任意奖] + 5 条前端排雷红灯标签只展示不改概率）。

### 阶段 2：生产落地与上线收口（研发探索已全部收口，欧战 `M3` 顺延下周）

1. ~~**上轮研发大收口 Git 提交**~~（已完成：提交号 `6bdb5e1`，54 个文件，严格排除 `.parquet` 与临时缓存；本轮收口文档沉淀完成后单独轻量提交）。
2. **首波 4 大系列一步到位生产接入与全链路调度定稿（欧战杯赛 `M3` 顺延下周）**：
   - **全站 4 大产品系列定锚（常规活跃周合计 `~14.5–15` 笔/周，统一魔搭看板分区展示）**：
     1. **外盘 V3.3 主线（`全维足球` / `今日焦点`）**：全站唯一保留 `★ 重点`（内部 VIP，`1.5u`，仅临场 `T-20` 达标授予）与常规（`1.0u`）分层的系列；按完整 113 活跃周计周均 `9.75` 单（重点 `2.71` 单 / 306 单，常规 `7.04` 单；旧 102 周口径 `3.15` 不再沿用），`19:00` 早盘预告 → `T-20` 临场定稿；
     2. **外盘 `ww` 胜平负/双平稳胆池（`胜负/双平`）**：单档不拆 VIP，周均 `2.28` 单（胜 `~1.73` 去重 V3.3 早盘 + 双平 `~0.55`），命中 `70.2%`、均赔 `1.51`、Dev `+5.19%`；`19:00` 纯早盘定稿（不跑临场，双平按 Bet365 实盘/校准展示 + `-0.06 / >= 1.45` 护栏）；
     3. **竞彩 `JC-V3.3` 纯五大 `2 串 1`（`竞彩 2串1`）**：单档不拆 VIP，周均 `0.87` 注，命中 `48.5%`、均赔 `2.42`（规则 B `lin_avg_06_12_20`, `cap=1`, `腿>=1.25, [2.00, 2.70]`, 长期预期 `+7%~10%`）；`19:00` 纯早盘定稿（不跑临场）；
     4. **传统足彩引流基线（`传统足彩`）**：单档不拆 VIP，`9/15–5/10` 黄金季按期 `T-3h` 出单（不踢国家队与欧战期）；2026-12-13 已升级上线 **`1,296 元 / 最多 4 票`（任 9，严格因果 OOF 门槛 `39.290%`）+ `6,144 元 / 1 票`（任 14，门槛 `5.548%`）** + 热门场 5 类展示红灯。
   - **接手后第一时间核对（首轮实跑已于 12-11 验绿，次日跟进项）**：① 核对 12-12 周六大赛程 `19:00` 第 `26183` 期定稿、`18:55` 早盘含 addons 出单与魔搭 4 栏展示；② 次日 `10:00/11:00` 传足奖金回填与赛后 `+2.5h` 动态结算；③ 首个「每月第一个周一」本机重训用 `scripts/retrain_monthly.py`（2027-01-04 前后；6–7 月跳过，8 月初必跑）。
   - **待办 / 顺延**：**本地根治方案 B 验收与推 ECS**（体彩简称与历史 `team_id` 漂移根治代码已在本地完成且 33/34 单测通过，待确认 `tests/test_v32_online_parity.py` 对比旧离线 parquet 的 `ad_event_edge` 0.004876 差异口径后同步 ECS 并提交 Git）；欧战杯赛 `M3` 下周开发；按需补充荷乙 5Dollar 联赛 ID 至 `ZC_LEAGUE_ALIAS_TO_5D`（覆盖周五传足小期）；5Dollar Ultra 到期 2026-12-27，降级 Pro 需 `FIVEDOLLAR_MIN_INTERVAL>=6.5` 并复核 ECS 抓取；已知 5 个与本任务无关的存量测试失败（`test_context_align`、`test_freshness` ×2、`test_mapping_aliases`、`test_v2_core::test_v3_prematch_prefers_latest_asof_absence_snapshot`）。
   - **最终定稿全链路自动化节奏（24h 深圳 ECS 运行，不依赖本机开机）**：
     - **每日 `08:00` 绝对低峰维护**（由 `04:00` 迁至 `08:00`，确保冬令时 `04:00` 开球晚场越过 `06:30` 150 分钟冲刷线且不与 `03:40` 临场撞锁）：隔夜赛果总兜底结算 → SQLite 热备（7 天）→ 4 源 API 增量 → 滚动 V3 检查点 + 上下文缓存预热 → 同步传足开奖与在售期次；
     - **次日 `10:00 / 11:00 / 12:05` 传足官方奖金回填**（仅存在待开奖期次时轮询 `getFootBallDrawInfoV1.qry`，拿到 `prizeLevelList` 算出命中奖级与实付金额即停）；
     - **每日 `12:05` 销售日切日巡检**：拉取体彩官网传足在售期号、14 场对阵与精确 `sale_end_time`，挂出看板倒计时预告并动态排入 `T-3h` 任务；
     - **传足每期 `T-3h` 独立出单**（截售前 3 小时 5 分钟启动，同一时间先传足后早盘）：仅按当期 14 场名单按需补抓 1~3 个非五大/欧战/国家队 5Dollar 赔率（均值 `1.18` 联赛，缺外盘退体彩 HAD 兜底）→ 算票推送；
     - **每日 `18:55` 早盘发车**（对外锚定 `19:00`）：[sync_sporttery_onsale.py](code/ingest/sync_sporttery_onsale.py) 抓竞彩实时赔率 + `sync_presnap.py` 抓外盘三庄与预计阵容 → 串行产出外盘 V3.3 早盘 + 竞彩 `2 串 1` + `ww` 胜/双平 → 推送魔搭；
     - **每波 `T-20` 临场复核**（仅外盘 V3.3 主线，对外展示 `15min`）+ **每波赛后 `+2.5h` 动态结算**（未完赛自动每 `30min` 补查，最多 3 次至 `+4.0h`，刷新全维、早盘稳选与主任组合）；
     - **本机统一周期维护**：周一 `09:00` 拉云端实盘增量、周二/周五 `09:00` 推 TM 换帅、**每月第一个周一**（6–7 月夏休跳过，8 月初必跑 1 次）在本机一键重训全部 4 套模型底座并过门禁后上传 ECS（严禁在 `2C2G` ECS 上跑重训）。

---

## 4. 线上已拍板口径红线与永久黑名单（切勿推翻/重踩）

- **不可破坏资产**：严禁删改 `prod-v30-early-20261202` 回滚包；研究/推理代码严禁写本地主库 `data/europe_football.sqlite3`（一律 `open_readonly_db` / `?mode=ro`）；严禁绕过任何网站 CAPTCHA / AWS WAF。
- **底层口径**：全系统比分只认 **90 分钟常规时间**；Windows 下 `match_id` 必显式 `np.int64`；运行 Python/pytest 一律加 `-B` / `-p no:cacheprovider`，不残留 `__pycache__` / `.pytest_cache`；本地 CSV/JSON 写 `utf-8-sig`；缺失真盘/前置盘零容忍门禁。
- **已接受的客观数据前提（2026-12-13 用户拍板，非隐患/非问题，后续审查与排障勿重复上报或回溯审计）**：
  1. 历史角球/罚牌 `T-20` 逐笔 tick 极少更新；
  2. 历史 4 季临盘回测使用 ESPN 赛后归档首发作为近似（线上实时仍只读 `lineup_snapshots`）；
  3. 单队派生盘水位按无参数双泊松公式推算。
- **防误改与已评估保留清单（2026-12-13 第一性原理深审后用户拍板，后续勿重复提删或误改）**：
  1. [publish_to_modelscope.py](code/app/publish_to_modelscope.py) 后端对四板块均采用**真全量累计下发**（不再截断 365 天，传足仅裁剪 3 期外明细）以支撑魔搭看板「历史回顾」的 `累计` 视图；前端 [web_studio/index.html](web_studio/index.html) 默认选中 `30日`，且在 `累计` 模式下明细默认仅先渲染近 `30` 天、展开后下拉触底或点击再按 30 天渐进加载，**严禁误判为 Bug 而把后端改回 `30` 天**；
  2. [sync_titan_corner.py](code/ingest/sync_titan_corner.py)（1,345 行，球探网独立角球历史补录脚本）保留不删；
  3. [walkforward_icir.py](model/core/walkforward_icir.py)、[explainability.py](model/core/explainability.py)（独立研究诊断工具）及 `2C2G` ECS 单机按次短进程调度（不做常驻内存守护进程）均已评估保留，后续不再反复建议删除或重构。
- **执行、赔率底线与展示**：
  - `ww` 亚盘/角球/罚牌主线：原盘直打，港水 `≥ 0.76`（「退水」= 安全退 `0.25` 档换低水）；`v2_settlements.real_pnl_u` 恒存每 `1u` 基准实水盈亏；魔搭前端严禁出现 `VIP` / `主推` / `1.5u` / `赔率` / `竞彩` / `出单` 等敏感词。
  - `ww` 胜平负 / 胜负双平辅助池：必须带基本面、绝不买单平；纯胜平负单池下限沿用一球盘外盘中位数 `1.55`，高胜率 **胜负双平池（改良 2，`p胜 >= 0.66`）** 专属下限锁定 `O胜 >= 1.40`（`p>=0.66` 下 `O>=1.45` 倒亏、`O>=1.55` 几乎无单），线上 `XX 双平` 预计赔率统一按 **Bet365 单庄真实水位** 展示（无实盘欧让报价时按实测校准档 `R_eh_b365 = clip(R_1x2 - 4.5%, 89%, 92.5%)` 推算），双平选单信号保持 `EV_est >= 0.00`、严禁改用真欧让降门槛重选。
  - 主任竞彩 `2 串 1`：必须带基本面，守死单腿 `≥ 1.25`、总赔 `[2.00, 2.70]`、`cap = 1`，彻底剔除单平，保留双平（`|H|=1`）；纯 `19:00` 早盘出稿，不做逐场临场追单。
- **永久淘汰方向（2026-12-10 终审更新）**：
  - 主任竞彩半全场（`HAFU` 9 项，含盈利 EV 单与单选高命中搏单：真实 `19:00` 均返还率 `81.87%` 且体彩自 `25/26` 起进一步下压至 `79.76%–80.65%`，高概率单选赔率封死 `1.72`、`>= 1.80` 甜点在近两季绝迹，正式止损）；
  - `ww` 胜/双平池（改良 2）叠加 `T-20` 临场避雷针（亚盘 6h `steam_6h` 或 `19:00→T-20` 1X2 胜率跌幅均在 `26/27` 误杀红单且非单调）、叠加 `11` 项 `V2_LIVE_ONLY_CORE` 临场首发特征或照搬 `V2_5_PRUNE` 删特征（36 窗 LL7 与实盘 PnL 全面劣化，坚守纯 `19:00` 早盘 `59` 特征底座）；
  - 主任竞彩总进球数（`TTG` 0–7+ 球，含单选、任意双选、双选 60%+ 高命中线及 2 串 1：`EXP-JC-V33-TTG` 与 `SOTA` 实证主任 `19:00` 真实返还率仅 `81.67%`，全量 58 项大小球专属特征 + Dixon-Coles + LightGBM + CatBoost 36 窗残差全部劣于零参数外盘泊松，单选/任意双选全线亏损 `-10% ~ -35%`，双选实用单量物理命中率上限仅 `53%–56%`、冲 `60%+` 致 `26/27` `0` 单，正式止损）；
  - 传统足彩 `任 9` / `任 14` 盈利化（`EXP-ZC-V33` 与 2026-12-10 反众望复核证实无法克服 36% 法定抽水，老 `EXP-ZC-v2` `H2 +22%` 为 2 期离群幻觉，盈利线永久止损；现役已定型为 `9/15–5/10` 高命中引流产品基线，前端 5 条排雷红灯只展示、严禁手动篡改算票引擎概率，不加欧战过滤开关与 S 级标签）；
  - 主任 `2 串 1` 放开 `cap > 1`（`cap=2/3` 致 `26/27` 全面退化、DD/LS/单日亏暴增，必守 `cap=1` 单档不拆 VIP）；主任 `2 串 1` 总赔 `< 1.80`（`EV >= -0.08` 下 `0` 单）；M2 次级联赛接入主任 `2 串 1`（无论是 12 特征简版、纯 `Prior_V2` 还是补全 xG/24h 走势/opening 跨庄后的 28/16 特征专属模型，单打全亏且严重稀释 M1，正式止损）；`fixture_odds_multi.closing` 终盘特征（严禁泄露）；为 M2 3 处永久系统性边界额外开发外部爬虫；
  - M2 六大次级联赛干净池 4 玩法独立外盘接入（2026-12-08 双 seed 复验 `25-26` 亏 `-26.80u` 且 `26-27` 负实水，全档未过准入门槛，正式止损）；
  - 竞彩/外盘胜平负纯赔率不带基本面模型（`v32` 已证伪）；外盘 `1X/X2`（`1.50–2.20` 全亏）；M2 次级联赛按单联赛×单玩法细粒度过拟合挑池（`26-27` 反亏 `-2.20%`）；M2 次级联赛进球玩法；
  - `A8-30` 近 30 场概率误差过滤（2026-12-13 正式弃用：Dev 3 季净亏 `-2.25u`、最长连亏日 `5 → 7`、三状态 Brier/NLL 全劣化、`26/27` 盈利依赖 2026-10-24 单日离群且 60/100 场窗口倒挂）；
  - 球/角扩展 `delta_log_mkt` 硬熔断、球/角 V4.0 共同计数分布与参数头/纯 GLM EV 替换 `V3.3 C1` 高分区选单（2026-12-13 零调参离线体检证伪：进球纯噪声、角球现役 `V3.3 C1` 在 `>+0.04` 反而 `8/1/0 +54.3%` 误杀高胜率红单；牌数 V4.0 与全品类 E2 双重证实参数头在实盘高分区 `[1.8, inf)` 选单显著弱于 `V3.3 C1`）；
  - `top1 - top2` 同场分差门控（2026-12-13 支线快速复核否决跳过）与 `6 族分歧度/共识度门控`（`EXP-V33-STRATEGY-LAB` 13 档无增益）；
  - 角球专项四条证伪路线（2026-12-13 Step 0–Step 2 闭环）：M2 四强（荷甲/葡超/法乙/意乙）半场大小角（`25/26` 四联赛全亏 `-26.9%`、`26/27` 负）、五大解放被同场牌盘挤掉的角球（34 单亏 `-10.76%`）、五大纯角球独立拆训（丢掉跨品类正则化，等量少赚 `-14u` 且 DD 翻倍）、以及向现役 `V3.3 C1` 角球域注入 PitchAPI 3 个物理特征（全池 IC 微升但高分区 `>=1.80` 少赚 `-14.07u` 且角球 DD 翻倍）；
  - `C1_early (decay=0.991)`（36 窗双 seed 全季劣于 `decay=1.0`）；
  - 多庄大小球盘口分歧度 `bm_goal_disp`；跨庄反对直接踢单；进球/让球全池跨庄强挺救单；
  - 残余独立角球副赛道（`enable_corner_solo=true`）、放开半场大小角、同场跨大类双单/双押（注：`半场主队角球*` 已于 2026-12-14 经原生 J1 36 窗验证正向并放回正式池）；
  - `F2+F5` 硬塞 6 族主模型重训、分品类衰减、半月/赛季初加速重训、五大 `Over` 放宽与进球独立赛道、特征 `F15_role` / `F08_pin` / `F09_tm` / `HK_move` / `Move_T20` / `v25_h1_pace` / `v25_ha_prior` / `deep_features`、异构新族/六族 HPO/E1/E3/COMBO、德乙/荷乙、传足 14 场滚存冲刺与避空开规则。
- **测试基线备注**：全仓核心测试绿灯（`tests/test_doc_contract.py`、`tests/test_cloud_scheduler.py`、`tests/test_schedule_boundaries_and_timing.py`、`tests/test_web_studio_v2.py`、`tests/test_predict_daily_guards.py` 等）；原 5 条历史基线旧失败已于 2026-12-14 全部清零，仅本机隔离的 `v32_new_features.py` 对应 1 条离线基线断言（`tests/test_v32_online_parity.py`）留待 `2027-01-04` 月训刷新底表后一并对齐。

---

## 5. 新窗口第一步自检与文档导航

```powershell
Set-Location "D:\euro_football_pipeline"
# 1. 确认无外部后台抓取进程写主库
Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" | Select-Object ProcessId, CommandLine
# 2. 查看当前未提交工作区改动
git status --short
# 3. 核对线上看板 API 实时状态（只读）
Invoke-RestMethod -Uri "https://kenny12334-data-board.ms.show/api/feed?force=1" -TimeoutSec 20 | Select-Object updated_at_bjt, slot, current_sales_date
# 4. 本地文档契约与部署指针一致性快速校验
python -B code/app/sync_docs.py --check; python -B -m pytest -p no:cacheprovider tests/test_doc_contract.py -q
```

- 线上部署、运维排障与 Ultra 到期备忘：[docs/线上运维与排障手册.md](docs/线上运维与排障手册.md)
- 里程碑、版本原则与多生态研究全景：[docs/研究发现与模型全景.md](docs/研究发现与模型全景.md)
- 模型评估规范与 14 列模板：[docs/模型评估与实验规范.md](docs/模型评估与实验规范.md)
- 数据口径与例外台账：[docs/数据口径与运行手册.md](docs/数据口径与运行手册.md)、[docs/数据已知事实与例外台账.md](docs/数据已知事实与例外台账.md)
- 最新核心报告：[干净双轨北极星总验收](research/experiments/EXP-V33-CLEAN-REBASE/report.md)、[原生 J1 36 窗验算](research/experiments/EXP-V33-ODDS-SHIFT/j1_36w_report.md)、[Codex 6.3 全栈诊断报告](research/audits/2026-12-13_codex_astra63_full_diagnosis.md)、[五大临盘 36 窗盘口偏移对照](research/experiments/EXP-V33-ODDS-SHIFT/odds_shift_36w_report.md)、[3 整季水位抖动快筛](research/experiments/EXP-V33-ODDS-SHIFT/skew_jitter_screen_report.md)、[第一性原理深审](research/audits/2026-12-13_第一性原理架构与不变量深审.md)、[V33_C1_strategy_plugin_matrix.md](research/experiments/EXP-V33-C0-C1/V33_C1_strategy_plugin_matrix.md)、[C1_early_d991_36w_2seed_validation.md](research/experiments/EXP-V33-C0-C1/C1_early_d991_36w_2seed_validation.md)、[EXP-V34-E1-CARD-ATTRIB](research/experiments/EXP-V34-E1-CARD-ATTRIB/report.md)、[EXP-V40-CARD-COUNT](research/experiments/EXP-V40-CARD-COUNT/report.md)、[JC/ww 逐单对账](research/experiments/EXP-JC-V33-BIG5/outputs/ledgers/report.md)、[传足统一 OOF 预算复核](research/experiments/EXP-ZC-V33/outputs/budget_unified_oof/report.md)、[JC_V33_big5_report.md](research/experiments/EXP-JC-V33-BIG5/JC_V33_big5_report.md)、[JC_V33_m1_m2_strategy_and_data_report.md](research/experiments/EXP-JC-V33-BIG5/JC_V33_m1_m2_strategy_and_data_report.md)、[JC_V33_m2_fullfeat_report.md](research/experiments/EXP-JC-V33-BIG5/JC_V33_m2_fullfeat_report.md)、[ZC_V33_rj9_report.md](research/experiments/EXP-ZC-V33/ZC_V33_rj9_report.md)、[JC_V33_ttg_sota_report.md](research/experiments/EXP-JC-V33-TTG/JC_V33_ttg_sota_report.md)
