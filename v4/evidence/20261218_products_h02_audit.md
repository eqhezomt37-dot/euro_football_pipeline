# M0.2-B 五产品调用链与现役配方审计（H02 + DEP01）

- 审计对象：`D:\euro_football_pipeline\.worktrees\v4` 源码树、`model/registry/deployments/active.json`、`v4/products.json` 与 `web_studio/index.html`。
- 审计日期：2026-12-18。按只读方式完成；没有改动仓库文件、写 SQLite、启动训练或重型回测。
- 状态判断：V4 产品清单将自身标为 `offline_only`；Big5 两轨是 `legacy_replay_bridge`，WW/JC/ZC 是 `legacy_only`。下文追踪的是工作树中可见的调度和实现链，不据此宣称 V4 已投产。
- 证据优先级：运行实现与配置 > 发布卡/计划文档。引用行号基于本次读取的工作树。

## 一、五产品总览（L01–L14）

| 产品 | L01 数据源/输入 | L02 决策时钟 | L03 特征数量与构建入口 | L04 样本范围 | L05 目标/标签 | L06 视角 | L07 模型族 | L08 训练/冻结信息 | L09 融合 | L10 校准 | L11 策略规则 | L12 风控 | L13 评估/结算 | L14 发布/界面 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Big5 Early (`big5_early` / `early`)** | 本地主库 `europe_football.sqlite3`：赔率快照、赛程、历史赛果/盘口、历史阵容/比赛上下文；ESPN 首发/赛程与 API-Football 备用首发、PitchAPI 背景数据由采集流程写入本地。外部需 OddsPapi 核价时仅候选出单后请求。当前 V3 特征不含 TM 伤停列或 ClubElo。 | 18:55 触发采集及推理，19:00 为早盘报价/展示锚点；销售日 BJT 12:00 切换，赛程 `[19:00, 次日 12:00)`。 | 43 列 `V3_3_EARLY_CLEAN`（别名归一到 `V3_1_EARLY_CLEAN`）；`model/core/feature_sets.py::get_feature_set` + `model/features/v2_prematch.py::build_v2_prematch_rows`。 | 五大联赛早盘主盘/候选市场；仅正式选单再过真盘池、R5 起售等门禁。 | 盘口方向 score（无败边际/结构化输出）；赛后按 90 分钟比分和结算字段记 unit/港水。 | 包内视角配置不可从缺失的主包核验；发布卡只证实 `V3_3_EARLY_CLEAN`。 | V2 引擎多视角、多模型族架构；**本次无法读到现役包内逐视角/族权重，标记 UNKNOWN**。 | `prod-v34-early-20261214`；active SHA `f165…aa8f`；训练最大开球 `2026-12-03`。包缺失，哈希/参数加载不可现场验证。 | 融合分数由包内视角/族组合及 `ref_scales`/zpen 运行；确切权重包不可见。 | 没有独立概率校准头的配置证据；`prob_head_path` 是 live 历史辅助头，`vip_policy=early_live_consensus`，不参与 early 主打分。 | `pool=all_20`；R5+；早盘正式单阈值 1.85；同场最多 1；一场最强候选；早盘推算角球只观察、不正式推；watchlist 六类；早盘没有 1.55 补漏。 | 最低港水 `0.76`（发布卡验证口径）；裁判无效时牌盘退出正式及观察候选；最小赛季轮次 5；开奖前/过时输入门禁。 | `v2_decisions` 后由 `settle_v2_decisions` 对照主库 fixtures，常规时间结算；展示同时有 early/live 复核状态。V4 新评估仍离线。 | snapshots `early_YYYY-MM-DD.csv` / scores CSV；可写 V2 预测账本；前端为“全维足球”19:00 早盘区。 |
| **Big5 Live (`big5_live` / `live_j1`)** | 与 early 共用本地赛程/赔率/历史/阵容上下文；额外需要临场约 45 分钟首发数据。ESPN 优先、API-Football 补未确认首发；赛事/赔率历史由 5Dollar 等采集写本地。未发现生产路径依赖 OddsPapi 作为 live 必需项。 | 调度器按每场开球 `T-20` 触发；展示锚点为赛前 15 分钟。销售日规则同上。配置/历史评估轨为 `live_j1`，但历史 J1 是终盘代理，非真实 T-20。 | 54 列 `V3_3_LIVE_CLEAN`（底层 `V3_2_LIVE_CLEAN`；early 43 + 首发/状态调整增量）；同 `build_v2_prematch_rows`，track=`live`。 | 五大赛程按开球波次；主线每场最多一条，允许客队角球空场补漏。 | 同 early，预测方向及盘口 score；标签按 90 分钟常规时间。 | 包内视角未知；release card 只给 feature set。 | V2 多视角/族推理；确切权重未知（锁包缺失）。 | `prod-v34-live-20261214-j1`；SHA `e6a7…28b2`；训练最大开球 `2026-12-07`。 | 确切融合配方不可验证。 | 未配置 live 概率校准接入；`prob_head_path=h0_f2_live_v33_closing_j1.joblib` 是仍被保留/锁定的 legacy 概率头路径，但 `vip_policy=early_live_consensus`，当前 VIP 走早临双确认。 | `all_20`；普通正式线 1.82；只对 `全场客队角球*`、`半场客队角球*` 空池补漏至 1.55，不顶替原 1.82 主推；同场 cap=1；route B layered。早盘推算角禁推与 live 不同。 | 牌漂移熔断、6h steam veto、角球独立 VIP/替代玩法均为 null/false；早盘正式单 `>=1.90` 与 live 同场同盘同向 `>=1.82` 才 VIP 1.5u；通常 1u。 | 临场 snapshots 按波次合并；主库终场 fixtures 结算，依盘口合约计算 unit/港水。评估锚 `live_j1` 不等于生产 T-20 历史真切片。 | `live_YYYY-MM-DD.csv` 及 wave receipt；前端“临场多维/赛前 15 分复核”，展示状态可显示早盘到临场变化。 |
| **WW (`ww_win_dd`)** | `europe_football.sqlite3` 赛程、Bet365 19:00 赔率及 1X2/AH/大小球；早盘特征由共享 55 列状态构建。还依赖本地 TM 伤停快照/历史及球员身份映射、ClubElo；事件/xG 可能用 `fixture_events`/`web_odds_5d`/`source_raw(5Dollar)`、`match_stats` 或 `context_raw`。 | 18:55 随早盘扩展执行，输入截止不晚于 19:00。 | 55 列 `WW_55_COLS`；`_prepare_big5_early_state(... addon_features=True)` + `extract_addon_matrix`。 | 五大 R5+ 可用比赛；Bet365 1X2 和 AH 必须可用。 | 7 档净胜球分布，汇总胜/平/负与双平概率；外盘真实展示赔率。 | 单一 55 列输入视角；不借用 JC 输出。 | 结构化线性 + LightGBM + CatBoost，概率对数融合；`score_ww_probs`。 | `ww_win_dd_v34_ens_55f`；`model/artifacts/addons/ww_win_dd_ens.joblib`，active SHA `8358…a657`（本地 SHA 匹配）；`DECAY=0.991` 是代码训练常量。 | 线性、LGB、Cat 三路按 `blend_log_probs` 等权几何平均；先验源根据包旗标限制为 Bet365 单庄或允许多庄。 | 没有独立后验校准步骤的证据；由市场 7 档先验 + 残差模型直接产概率。 | 胜单：AH 绝对值 `>=1.0`、赔率 1.40–1.95、概率 `>=0.66`、EV `>=-0.04`；双平：AH `<=1.25`、概率 `>=0.58`、估算 EV `>=0`、赔率 1.45–2.20 且真实展示价折价 `>=-0.06`；胜单现不与 Big5 早盘硬去重。 | R5+；无 Bet365 AH/1X2 或先验无效的场次剔除；模型包单线独立加载，WW 缺 CatBoost/包不连坐 JC。 | 由 90 分钟比分结算胜/双平；赢按展示赔率-1，输 -1u。历史产品收益/不败率是 WW 专属评估口径。 | JSON `ww_win_dd_YYYY-MM-DD.json`；前端“早盘稳选”内嵌足球区，赢/输/进行中。 |
| **JC (`jc_big5_2x1`)** | 同 WW 的 55 列 Big5 特征及 Bet365 外盘先验，另依赖独立体彩库 `jingcai_lottery.sqlite3` / `sporttery_onsale_latest.json` 的在售期次、HAD/HHAD赔率与唯一赛事匹配；5Dollar/本地 ESPN、TM、ClubElo 等通过 55 列间接依赖。 | 同一 early 状态，19:00 定稿；JC 体彩赛程与外盘行匹配后出票。 | 55 列，与 WW 同列名/顺序但独立提取、独立预测头。 | 五大体彩在售场次；匹配歧义/没有体彩批次则不出票。 | 7 档净胜球分布；单关玩法概率转换成串关命中概率。 | 单一 55 列视角；JC 绝不使用 WW 模型头或输出。 | 独立结构化线性多 L2 参数头（非 CatBoost/LightGBM）；`score_jc_probs`。 | `jc_big5_v34_lin_avg_55f`；`model/artifacts/addons/jc_big5_lin_avg.joblib`，SHA `cc11…2ab3` 匹配 active；常量 decay `0.991`。 | 包内 `thetas` 多 L2 结构化参数概率平均；先验单庄/多庄以包标志为准。 | 无另设概率校准头的路径；先验和结构化 logits 直接 softmax。 | 规则 B：腿最低赔率 1.25；票总赔率 2.00–2.70；`p_hit>=0.35`；`EV>=-0.08`；剔除单平腿；让球双平只支持 `|让球|=1`；按 p_hit/EV 排序、每场最多进 1 注。 | R5+；赔率和盘口完整性；彩票在售匹配必须唯一；计算错误按独立线失败记录。 | 每条腿以 90 分钟比分判 HAD/HHAD/双平；两腿都中按组合赔率-1，否则 -1u。 | JSON `jc_parlay_YYYY-MM-DD.json`；前端独立“主任 2串1”标签页/19:00锁定；1,000 元/注历史产品单位口径见评估文档而非本代码默认。 |
| **ZC (`zc_leadgen`)** | `jingcai_lottery.sqlite3` 在售 14 场期次/官方赔率/赛果/开奖奖金；本地 `europe_football.sqlite3` 赛程、Bet365 最新/开盘欧赔、AH、大小球、ClubElo/国家队 Elo；缺外盘时用 JC HAD 或体彩参考 1X2 赔率。可联网补非五大 5Dollar 赔率（可 `--no-extra-fetch` 禁用），不是所有输入都只来自本地。 | 按截售时间：销售截售前 3h05m 启动，在截售前 3h 定稿；非黄金季 9/15–5/10 休赛。 | 5 个冻结校准特征：`2.65-total_line`、Elo与市场热门差、开盘到现盘热门退热、平赔变化、欧亚热门差；`zc_features`。 | 每期 14 场，必须编号 1–14 完整；期次来自体彩在售表。 | 每场 3/1/0 赛果概率，优化任9/胜负彩票面命中/奖金。 | 单一 5 维线性残差/温度先验。 | 5 特征强正则 1X2 温度缩放 logits，theta 参数包。 | `zc_leadgen_v34_5feat_oof`；`model/artifacts/addons/zc_leadgen_base.joblib`，SHA `2a2a…669e6` 匹配 active；包记录训练最大截售时间 2026-11-30。 | 市场 1X2 与 AH+大小球推断概率融合；投注优化用冻结概率。 | **启用**冻结标准化与温度缩放 `zc_calibrate`。 | 任9：预算 1,296 元、最多 4 票；胜负彩14：预算 6,144 元、单票；票面命中门槛包内 `rj9_top50_threshold=0.3929`、`sfc14_top50_threshold=0.05548`；不足门槛不推荐。 | 明确冻结前 5 分钟批次与 3h 定稿边界；冻结快照存在时只重用不重算；赔率来源兜底顺序；休赛季停更。 | 体彩官方 3/1/0 逐场结果优先；主库比分或 5Dollar API 补比分；奖金须有官方开奖数据才显示结算金额。 | JSON `zc_issue_<期号>.json`、`zc_latest.json`；前端“任9·任14”展示 14 场概率、红灯和奖金进度。 |

### Big5 配方和资产检查限制

- `active.json` 指向早盘包 `model/artifacts/runs/prod-v34-early-20261214/model_package.joblib`，临场包 `model/artifacts/runs/prod-v34-live-20261214-j1/model_package.joblib`；两者在本工作树均不存在。`resolve_deployed_package()` 校验路径及 SHA 后才加载，当前 checkout 对 Big5 预测不可达；没有从包内取出 L06/L07 权重、seed 或 calibrator 的证据。
- 发布卡只写早盘 `raw_dual_oos` 标尺 34 轮、`zpen_sd≈0.877/0.876`，临场 `zpen_sd≈0.872/0.869`，验证池 `Real_Executable/orig_main`、最低港水 0.76；`active.json` 则运行池为 `all_20`。这些是不同层级的部署/训练与策略口径，不能把发布卡验证池写成现行池。
- 三份 add-on 二进制包本地 SHA 与 `active.json` 配置一致；Big5 两份包当前因缺文件无法作同样校验。这里只读计算了文件哈希，没反序列化 add-on 包。

## 二、逐线深度调用链

### 1. Big5 Early（早盘 19:00 / `early`）

1. **定时触发**：`code/app/cloud_scheduler.py::build_plan` 为 BJT 18:55 创建 `early` job；`command_for("early")` 调 `code/app/local_auto_refresh.py --once --slot early --date …`；`local_auto_refresh.py::run_refresh` 做锁、早盘截止与恢复期限控制。`code/app/install_daily_task.ps1` 另有 Windows 每日任务默认 12:30，但它并非上述 18:55/T-20 调度器。
2. **读数据/快照**：`run_refresh` 的 `_collect_presnap` 汇总赛前赔率/名单；early 冻结批次固定为不晚于 19:00 的 `frozen_at`。`model/pipelines/predict_daily.py::_discover_v2_sales_day_matches` 拉取 19:00 至次日 12:00 窗口赛程；`evaluate_match_preflight_gate` 检查数据完整度和报价可用性。
3. **构建特征**：`run_daily_v2` → `build_v2_prematch_rows(track="early", feature_version="v3")`，限定 active feature set 43 列；盘口/赔率需可用，历史特征从本地主库已成熟历史生成。
4. **载模推理**：`resolve_deployed_package("prod")` 按 `active.json` 锁包加载并校 SHA；`V2ResidentPredictor.predict_batch` 输出 `score_policy` 与 `score_raw_odd`。当前工作树缺该锁包，因此此环节按代码抛 `FileNotFoundError`。
5. **策略选单**：`_apply_min_season_round`、裁判有效性过滤、`filter_pool(all_20)`、early 派生角观察降级；`_formal_daily_candidates` + `split_daily_tiers`，阈值 1.85、同场 cap=1，最多一条最强正式推单；六类 watchlist 不进正式单。
6. **落库/发布**：产出 BOM CSV 与 scores CSV；带 `--record` 时 `app.predictions::record_v2_daily_bundle` 将 forecasts/quotes/decisions 写主 SQLite 四表；`local_auto_refresh` 保存 snapshots/状态并调用 `publish_to_modelscope.py`。
7. **结算**：`app.predictions::settle_v2_decisions` 优先用主库 `fixtures` 常规时间比分计算盘口 unit；`local_auto_refresh::_run_light_settle` 被早/临场后触发。记录写 `v2_settlements`。

**现役关键参数**：模型 ID `big5.closing_proxy_early.multi.v34_clean-v3.4.0`；`feature_version=v3`；决策时点 18:55 采集冻结、展示 19:00；`pool=all_20`；阈值 1.85；`min_hk=0.76`；`min_season_round=5`；`max_picks_per_match=1`；`early_drop_derived_corner=true`；VIP 不在 early 加注。

### 2. Big5 Live（临场 T-20 / `live_j1`）

1. **定时触发**：`cloud_scheduler::build_plan` 以 `kickoff - 20m` 为每场/波次建 `live` job，`command_for` 进入 `local_auto_refresh --slot live`；`live_wave_times`、`due_for_live` 限定本次要处理的波次。调度按 BJT 销售日规则，并把到期 live 放在同刻任务优先级前。
2. **读数据**：`local_auto_refresh::run_refresh` 执行 `_collect_presnap` 赛前刷新；`run_daily_v2` 用 live `as_of` 重读赛程、赔率、名单。名单优先 ESPN、API-Football 仅补 ESPN 未确认项（调用逻辑在采集路径），不是读取某个最终固定历史 J1 时间切片。
3. **特征**：`build_v2_prematch_rows(track="live", …)` 形成 54 列 live 集，包含赛前首发/状态增量列 `live_xi_*` 及 `state_adj_event_edge`、`state_adj_corner_shift`、`ad_event_edge`。
4. **载模推理**：`resolve_deployed_package("prod_live")`（deployment 中映射到 live 锁包）→ `V2ResidentPredictor.predict_batch`。锁包缺失时同样不可在本 checkout 推理。
5. **策略**：active `all_20`，threshold `1.82`，仅全场/半场客队角球 `*` 各有 1.55 空场补漏；watchlist/派生角/牌盘门禁与 early 轨分别处理；live 不改写 early 主合同。
6. **落库/发布**：live 快照每波只合并已到期场次，已有开赛合同保留；live 轨不会带 `--record` 写成 early ledger，发布状态记录 wave receipt、last wave、pending publish。
7. **结算**：每波 kickoff+150 分钟执行 `settle_wave`，30 分钟冷却重查到 +4h；另有最后场 kickoff+3h 汇总结算。主库完赛比分优先，常规时间算结算。

**现役关键参数**：model `big5.closing_proxy_live.multi.v34_clean-v3.4.0`；策略轨 `live`，研究锚点名 `live_j1`；T-20 执行而非 19:00；`regular=1.82`；客队角球市场补漏 `>=1.55`；J1 抖动参数 σ=0.008 的历史验证信息存在于评估证据，但 active 不含 σ 字段，工作树缺包无法核验包内应用；VIP 为早临同场同盘同向双确认，早盘 score>=1.90、临场正式单>=1.82、stake=1.5u。

### 3. WW（早盘稳选 / `ww_win_dd`）

1. **触发**：Big5 early `run_refresh` 完成主线快照后调用 `_run_early_addons_best_effort` → `model.pipelines.predict_addons::run_early_addons`；若失败，`cloud_scheduler::early_addons_job` 最多三次恢复计算/发布。
2. **读数据**：`_prepare_big5_early_state` 读主库 R5+ Big5 的 19:00 窗口、赛前盘口与历史状态。读取来源包括 5Dollar 事件回退表、比赛统计/上下文、TM 伤停及球员对齐、ClubElo；建立 `AH + GL + 1X2` 先验。
3. **构特征**：`build_v2_prematch_rows(... addon_features=True)`；`addon_features::attach_history` 补 xG、对手强度与 ClubElo；按 `WW_55_COLS` 的固定列顺序交给 `extract_addon_matrix`。
4. **推理**：`load_addon(..., "ww_win_dd")` 校验 active 路径/SHA；`_score_single_early_lane` → `build_single_bundle_prior` → `score_ww_probs`（结构化线性 + LightGBM + CatBoost）。
5. **策略**：`select_ww_win_dd_v2` 构建胜/双平稳胆池，参数见总览；胜平/双平只取合规赔率方向。
6. **输出**：原子写 `audit/early_ww_<date>.json` 和 `ww_win_dd_<date>.json`；之后由 publish feed 发布。WW 自己捕获错误，不使 JC 连坐。
7. **结算**：`settle_addons` 读取主库 `fixtures` 完赛比分，改写近期快照 `result/full_score/pnl_u`；只认 finished/FT/completed 且按 90 分钟。

**依赖可达性重点**：active 包 SHA 本地吻合。ClubElo/TM 数据不是调用外部实时服务，而是模型推理需要的本地库特征输入；缺失值处理见 DEP01。代码的 `DECAY=0.991` 用于训练路径，冻结推理直接读 bundle，不在日常调用链重训。

### 4. JC（主任 2串1 / `jc_big5_2x1`）

1. **触发与基础状态**：同 WW，调用 `run_early_addons`；同次 `_prepare_big5_early_state` 构建一次客观状态，WW/JC 各自预测头独立。
2. **读源/构特征**：同 55 列流水线；另由 `_load_onsale_batch(target_day, as_of, lottery_db, jc_onsale_json)` 读取体彩在售快照/隔离彩票 SQLite，`_match_onsale_rows` 匹配五大场次、校验队名/唯一映射。
3. **载模推理**：`load_addon(...,"jc_big5_2x1")` 校验 SHA → `_score_single_early_lane` → `score_jc_probs` 线性 7 档概率；它不加载 WW bundle，也不调用 WW 输出。
4. **策略**：每个候选按真实体彩 HAD/HHAD赔率构造腿，再 `build_jc_parlays_rule_b` 组成二串一；门槛、剔单平、按 p_hit 排序及每场 cap 见总览。
5. **落盘**：原子写 `audit/early_jc_<date>.json` 与 `jc_parlay_<date>.json`；缺体彩有效批次时 `status=missing_data`，不会凭外盘构造正式体彩票。
6. **结算**：`settle_addons` 对近 7 天 JC JSON 按主库 FT 赛果更新两腿结果；两腿皆中组合派彩 `combined_odds-1`，有一腿失则 -1u。

**本地专属依赖**：体彩在售批次/赔率匹配是 JC 独有硬依赖；add-on 55 列中的 TM、ClubElo 与 5Dollar/历史事件输入为 WW/JC 共同依赖。WW 包失效不影响 JC 独立预测，反之亦然。

### 5. ZC（任9·任14 / `zc_leadgen`）

1. **触发**：`cloud_scheduler::build_plan` 每日 12:05/14:05/18:05 扫描体彩期次；按售止时间 `sale_end-3h-5m` 建 `zc_predict`。运行 `local_auto_refresh --slot zc --draw-num`。
2. **读期次与赔率**：`run_refresh` 先同步 Sporttery 在售与赛程（`sync_sporttery_onsale.py`、`sync_sporttery_zc.py --mode onsale`），然后 `predict_addons --zc-issue`。`run_zc_issue` 从彩票库读14场、主库绑定真实 fixture ID；赔率来自主库 Bet365 最新/开盘快照，若启用 `fetch_extra` 可从 5Dollar 补非五大赔率；主库有 ClubElo 时读 ClubElo/国家队 Elo。
3. **构特征**：`zc_features` 将赔率映射成5列；赛事/外盘缺列时继续用先验/体彩参考回退，之后 `zc_calibrate` 用 bundle 的 med/mu/sd/theta 温度缩放。
4. **选票**：`solve_rj9_multi_rects`（budget 1296/max slips 4）与 `solve_sfc14_rect1`（6144）优化票面；以包内 top50 门槛决定是否推荐。若市场信息不足且体彩参考也不可用，则该场概率可能为空，无法形成完整推荐。
5. **冻结输出**：`zc_issue_<draw>.json`、`zc_latest.json` 和审计快照。定稿后发现合规冻结文件即原样重用，拒绝拿定稿后的报价重算。
6. **结算**：`settle_zc` 先以官方彩票逐场结果覆盖模型比分，否则主库/5Dollar API 补单场终场比分；查开奖库奖金金额后给出中奖等级和奖金。常规 3/1/0结果与官方奖金分步回填。

## 三、DEP01 本地专属依赖与缺失行为

| 产品/来源 | 直接使用字段/特征 | 当前缺失行为 | 依赖性质与影响 |
|---|---|---|---|
| Big5 Early：TM | active early 43 列中没有 `tm_*` 特征；代码仍读 TM/教练表用于上下文，但早盘主包实际选列不包含伤停特征。 | 对最终早盘预测分数无直接 TM 列依赖。`addon_features=True` 另属 WW/JC。 | Early 主模型非 TM 伤停强依赖。 |
| Big5 Live：ESPN/API-Football 阵容 | `live_xi_overlap_dir`、`live_unexpected_out_dir`、`live_unexpected_in_dir`、`live_gk_chg_dir`、`live_form_chg_dir`、`live_form_att_dir`、`live_form_def_dir`、`live_xi_foul_dir`、`live_xi_cards_dir`、`live_xi_mins_share_dir`（mask 列 `has_live_xi_mask` 在 V3.1 live 清理中删除）。 | 读取后 `compute_live_xi_sides` 根据快照可用性构造字段；真实主包若缺 required feature 列会在 `run_daily_v2` 检查时报错。缺阵容的具体特征/行级默认值按 builder 的 missing flags；本 checkout 未做数据样本核验。 | 临场强依赖及时首发信息；ESPN 首发未确认时 API-Football 仅作为回补。不能以历史 J1 终盘代理代替真 T-20 信息。 |
| Big5 Live：5Dollar/PitchAPI历史上下文 | `state_adj_event_edge`、`state_adj_corner_shift`、`ad_event_edge`；依赖历史成熟事件、角球/射门统计等。 | 关闭 `include_event_edges` 时 builder 对 event feature tuple 填 `0.0`；live 调用默认 include，历史源缺失是否内部补零/NaN 要按 `v32_new_features` 逐列处理；该缺失模式可能静默变中性。 | 数据缺口可弱化/中性化状态调整分，非所有列强阻断。 |
| WW + JC：TM 伤停 | `tm_injury_lag1d_dir`、`tm_fresh_injury_lag1d_dir`、`tm_susp_lag1d_dir`。由 `tm_absences_snapshot` 优先、无有效快照时 `tm_player_absences_history` 回退；需要 `tm_clubs`、`tm_player_roster` 市值、`player_links` ESPN↔TM 对齐及历史首发。 | 缺少伤停行/映射会使累加量保持 0；没有 snapshot/history 时 `_load_tm_absences` 返回空映射，故三个列通常输出 0.0，属于**静默零值中性化**。TM 快照旧于7天只 `warnings.warn`，仍继续选旧快照/历史回退。 | WW/JC 明确训练列依赖 TM；不是 hard fail，缺源时模型仍能运行但会将“未知伤停”表现为“零伤停风险”。属于需监控的静默回退。 |
| WW + JC：ClubElo | `elo_mean`、`elo_diff_dir`、`elo_win_prob_gap`；`addon_features::attach_history` 调 `core.zc_elo::pull_elo(... club_only=True)`，按 fixture ID/截止时间查 clubelo。 | 三列缺失后 `.fillna(0.)`，随后 `elo_win_prob_gap` 以零差算 0；即静默回退到“双方 Elo 相同”。 | 两个扩展头训练特征之一组；源缺失不会阻断推理。 |
| WW + JC：5Dollar/事件历史 | 事件源顺序 `fixture_events` → `web_odds_5d` → `source_raw(source='5Dollar')`；xG/统计读取 `match_stats`，缺时 `context_raw` PitchAPI 解析回补；派生 `luck_overperf_goal`、`xga_edge_all`、`xg_xga_matchup`、`sos_edge_loo`。 | 事件源无有效行则 merge 后为空；球队 xG 缺失可能保留 NaN，最终由冻结 `med` 中位数代填（`apply_standardizer`），不是特征工厂显式报错；Elo单独置零。 | 本地历史表是部署时数据依赖；没有可保证的联网即时补数。需要区分“源无记录”和“真实为0”。 |
| WW + JC：Bet365/多庄赔率 | 55 列中赔率、水位及 1X2/AH/大小球先验；`valid_mask` 要求 `prior7` 有效且 Bet365 1X2 完整，否则剔除该场。训练包未声明多庄时强制只用 Bet365，避免误将不完整的 Pinnacle/Crown 赔率纳入先验。 | 基础报价缺失为硬剔除，不会无条件填出一场可选概率；6h/24h变化特征当前 `.fillna(0.)`，即缺历史报价静默代表“无盘口变化”。 | Bet365 19:00基础报价是 WW/JC 推理硬依赖；跨庄只按包声明启用。 |
| JC 独有：体彩网 | `zc_onsale` 不相关；从 `jingcai_lottery.sqlite3` 与 `sporttery_onsale_latest.json` 读 HAD/HHAD 和期次，按队名/赛日唯一匹配。 | 读取批次失败/匹配不到时设 `missing_data` 并不出单；会打印 unmatched/歧义警告，不转用外盘做体彩正式票。 | JC 的本地专属强依赖。 |
| ZC：ClubElo/国家队 Elo | `club_elo_diff`、`national_elo_diff` 作为 5 特征中的 `elo弱边` 输入；`pull_elo` 合并至 frame。 | 若无主库/ID，ClubElo与国家队列均设 NaN；`zc_features` 优先 ClubElo，缺时回退国家队 Elo，再缺则该项 `0.0`。 | ClubElo 非硬阻断，有国家队 Elo 及 0 值双层回退；其余外部市场先验仍可计算。 |
| ZC：5Dollar及体彩网赔率 | 现/初盘 `ww_*` 1X2、AH、大小球；从5Dollar本地赔率表读取，支持联网 `fetch_zc_extra_odds` 补非五大；最终体彩 `ref_h/ref_d/ref_a` 或 JC HAD 作替代先验。 | 缺一组外盘时 `zc_features` 从另一有效盘口组构 `p_base`；两组皆无效时逐场尝试 JC HAD，再尝试有效时段体彩参考赔率；都缺则 base 仍不可用、该场概率为空。截止时间后拒绝纳入补抓报价。 | 主市场非唯一来源；体彩参考报价为 fallback。官方开奖结果/奖金用于结算，不能由模型分替代。 |
| Big5主线：OddsPapi | 仅 `--fetch-oddspapi` 对最终候选核价；本地采集之后调用。 | 属于核价/比较输入，实际主打分仍用现有 feature frame。不可据此认为 Big5 主线每次联网调用它。 | 非主模型本地硬依赖。 |
| 本地数据写入边界 | 推理本身可只读，但 `--record` 写 `v2_forecasts/v2_quotes/v2_decisions`；settle 写 `v2_settlements`；addon JSON 原子落到输出目录。 | 本次审计没有调用以上运行入口；静态分析确认这些生产路径是写入路径。 | 报告审计按只读完成；切勿把生产脚本当只读盘点工具运行。 |

## 四、代码与文档/配置差异、时钟回退及硬编码规则

1. **V4 产品状态与旧现役配置是两种口径。** `v4/products.json` 的 `mode=offline_only`，Early/Live 标注 `legacy_replay_bridge`，WW/JC/ZC 标注 `legacy_only`；`active.json` 却保留 V3.4 生产指针与加成包。故 V4 实际离线项目不能描述成 V4 正在生产运行；当前运行实现仍是旧 V3.4 pipeline。
2. **当前工作树的 Big5 运行阻塞。** active 指向的两个 `model_package.joblib` 不存在，`resolve_deployed_package` 要先检查文件与 SHA 再 `load_v2_model_package`；真实 Big5 日/临场推理在当前 checkout 会失败。发布卡或 `active.json` 只能证明期望身份，不能证明二进制资产当前可达。
3. **开发树配置与发布卡记录不完全同口径。** 两份 V34 发布卡“部署与回滚配置”段仍写 `current prod=v33`、阈值 regular=1.8；根 `active.json` 已指 V34，并配置 early 1.85/live 1.82、all_20 与市场补漏。应以 active + 运行代码作为当前策略依据，发布卡该段为过时记录。
4. **训练验证池和出单池不同。** 发布卡描述 `Real_Executable/orig_main`，active/代码运行 `all_20`，并由代码执行早盘派生角观察降级、live市场阈值补漏。不能从发布卡宣称上线只推训练评估池。
5. **Live 研究时钟与产品时钟不同。** `v4/products.json` 明示历史证据为 `closing_J1_proxy_not_true_T20`；实际 `cloud_scheduler` 根据 fixture kickoff 计算 T-20。J1 只是历史评估锚点名称，不能代表有历史真 T-20 报价/阵容，也不能把它说成现役触发点。
6. **调度配置来源有混用风险。** `cloud_scheduler` 是动态 18:55/T-20/ZC 定时计划；`install_daily_task.ps1` 注册的是默认 12:30 的 `run_pipeline.py` + `predict_daily --record` 顺序，不是 cloud_scheduler 的每分钟守护。若部署误用了 Windows 计划任务来代替动态调度，早盘窗口与临场 T-20 会失真。实际 ECS systemd timer/service 配置不在本次限定文件中，故部署端是否正确启动调度器标记未验证。
7. **周边数据更新脚本不等于五产品推理。** `code/app/run_pipeline.py` 的 WAVES 执行抓取、导出和 `predictions.py --settle-v2`，不含 daily predict 或 add-on 出单；不能据该入口单独推断产品每天有推理任务。推理入口是 `local_auto_refresh.py` → `predict_daily`/`predict_addons`。
8. **早盘产品名和时钟是易混点。** early 实际调度18:55启动；赔率/出单窗口和前端文案锚定19:00。WW、JC 同 18:55任务读取截至 19:00 的早盘切片，非 18:55 即刻报价。
9. **隐藏硬编码：早盘错误恢复窗口。** `local_auto_refresh.run_refresh` 将18:55视作采集开始，19:00后仅可复用冻结输入恢复，19:15 后终止早盘失败恢复；定稿后用冻结输入且跳过刷新 OddsPapi。WW/JC add-on 自身也把 `as_of` 截至19:00，默认批次从18:55开始。
10. **隐藏硬编码：ZC的票面与时限。** `run_zc_issue` 固定售止前3小时为截止、提前5分钟启动；非黄金季 9/15–5/10休赛；任9 1296/4票、任14 6144；只接受连续1–14场，且冻结JSON优先于重算。ZC补抓超过截止时点直接失败。
11. **缺失源可被中性化，存在不可观测风险。** WW/JC的TM伤停特征默认累加器为0，ClubElo缺失 `.fillna(0.)`，盘口变化缺失 `.fillna(0.)`；老TM快照只告警继续使用。它们不会让调用显式失败，可能把“缺源”编码成“无影响”。
12. **前端产品文案不等于代码可达性。** `web_studio/index.html` 展示“JC-V3.4 模型上线”“WW-V3.4”等静态公告，且显示19:00、赛前15分复核、任9/14；`v4/products.json` 明确V4离线。前端是 V3.4产品/feed呈现，不证明V4发布，也不证明当前工作树锁包可加载。
13. **结算数据时点。** Big5 `settle_v2_decisions` 主路径从主库 `fixtures` 读最终字段；WW/JC 同样读该主库比分；ZC官方彩票逐场赛果优先，非官方时用主库/5Dollar补。路径接受 FT/finished 等完赛状态，比分口径为常规时间；如果第三方赛事源另提供加时/点球字段，该字段不在这里用于胜负判断。
14. **仓库有一个审计前已存在未跟踪文件。** 起始 `git status --short` 显示 `docs/数据表结构与样本全览.cache.json` 未跟踪；本次未读取或改动它。仓库内容无其他写入。

## 五、审计覆盖与证据索引

- 配置：`model/registry/deployments/active.json`、`v4/products.json`。
- 调度与运行：`code/app/cloud_scheduler.py`（`build_plan`/`command_for`/`run_job`）、`code/app/local_auto_refresh.py`（`run_refresh`）、`code/app/run_pipeline.py`、`code/app/install_daily_task.ps1`。
- Big5模型/策略/结算：`model/pipelines/predict_daily.py`（`run_daily_v2`、`_filter_early_kickoff_window`）、`model/core/feature_sets.py`、`model/features/v2_prematch.py`、`model/core/selector.py`、`model/registry/deployment.py`、`code/app/predictions.py`。
- Add-on：`model/pipelines/predict_addons.py`、`model/features/addon_features.py`、`model/heads/goal_margin.py`、`model/heads/jc.py`、`model/heads/ww.py`、`model/core/zc_elo.py`。
- 展示：`web_studio/index.html`。
- 非代码对照：`model/registry/releases/prod-v34-early-20261214/model_card.md`、`model/registry/releases/prod-v34-live-20261214-j1/model_card.md`、`v4/MASTER_PLAN.md`、`v4/ARCHITECTURE.md`、`v4/HANDOFF.md`。文档只用于差异核对，所有产品调用链结论以代码/配置为准。

## 结论

五条旧产品线的代码入口和策略分层清晰，且 JC/WW 是共享特征生成、模型包与错误处理相互独立；ZC 有独立彩票数据库和独立售止时钟。DEP01 最显著的风险是 WW/JC 的 TM、ClubElo及若干历史源列在缺失时静默归零/中位数代填；Big5主线中 early 不用 TM，live 依赖临场阵容/事件状态，但本工作树缺现役 Big5包，无法在这里实际运行或核验包内视角/权重。部署状态和真实在线定时器还需结合目标主机timer与资产盘点，不由源码树推定。
