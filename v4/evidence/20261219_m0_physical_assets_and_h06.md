# M0.01 / M0.02 / M0.04 · 锁包、H06 与物理资产盘点

- 盘点时间：2026-12-19（本机 Asia/Shanghai）；来源主仓 `D:\euro_football_pipeline`。
- 范围：执行计划 M0.01、M0.02、M0.04；参考 `v4/evidence/20261218_products_h02_audit.md`、`v4/EXECUTION_PLAN.md`、`v4/MASTER_PLAN.md` 与 `v4/DECISIONS.md` 的 D05/D21/D22/D78。
- 方法：只读读取 active、joblib 包、源码和文件属性；无 SQLite 连接/查询，无业务 runner，无删除/移动/复制。物理目录大小统计递归枚举所有普通文件；表中目录深度为主仓目标根下 1 或 2，目录 mtime 是其子树最近文件 mtime。扫描期间主库 WAL 仍增长，非原子快照；统计是本机观察值，不代表部署机状态。
- 状态边界：`KEEP / MIGRATE / REVALIDATE / MERGE / REBUILD / ARCHIVE / DELETE / UNKNOWN` 为建议分类；删除未授权。本报告仅盘点，未授权删除。

## M0.01 六份锁包与概率头结构验真

活动指针来自主仓 `model/registry/deployments/active.json`。六份包的磁盘 SHA-256 均与 active 锁定值一致；三份主线包按 `model/core/serving.py::load_v2_model_package` 结构解包并读取内部 bundle。SHA 匹配证明字节身份，不等于预测/策略验收。

| 角色 | 相对路径 | 大小 | Active SHA 匹配 | 顶层结构 / 内容摘要 |
|---|---|---:|---|---|
| prod / Early | `model/artifacts/runs/prod-v34-early-20261214/model_package.joblib` | 17,222,115 B | 是 | 外层键 `bundle_bytes, content_sha256, meta, package_id, saved_at_utc, schema_ver`；身份 `v34_early_clean` / `V3_3_EARLY_CLEAN` / `v3`；特征 43 列，名称摘要前 10：`margin_mean, margin_sharpe, margin_r3, tgt_margin_mean, tgt_margin_sharpe, line_adv, tgt_unit_mean, tgt_vs_hist_gap, water_edge_eff, mkt_water_skew`；全列 SHA-256 `2cf767c0dee201284319e5e48886eceb7a607d074403c98b8786058cebf1f02c`。训练截止 `2026-12-03T20:00:00+00:00`，训练轮次 225。 |
| prod_live / Live | `model/artifacts/runs/prod-v34-live-20261214-j1/model_package.joblib` | 18,088,497 B | 是 | 同上外层键；身份 `v34_live_clean` / `V3_3_LIVE_CLEAN` / `v3`；特征 54 列，名称摘要前 10：`margin_mean, margin_sharpe, margin_r3, tgt_margin_sharpe, line_adv, tgt_unit_mean, water_edge_eff, mkt_water_skew, imp_1x2_h_prob, imp_1x2_d_prob`；全列 SHA-256 `63ba59ae89ed60f7e2cca6124fa663e311a85e40d410288c1ad57eddb377a9bf`。训练截止 `2026-12-07T20:00:00+00:00`，训练轮次 226。 |
| rollback_target | `model/artifacts/runs/prod-v30-early-20261202/model_package.joblib` | 17,152,049 B | 是 | 同上外层键；身份 `v30_early_clean` / `V3_0_EARLY_CLEAN` / `v3`；特征 45 列，名称摘要与 Early 前 10 项一致；全列 SHA-256 `dc5ff2efd3b37f296c6af45c3a6a316f4a761fc5eeafbb3ef35fad3744c380fa`。训练截止 `2026-11-29T20:00:00+00:00`，训练轮次 225。 |
| ww_win_dd | `model/artifacts/addons/ww_win_dd_ens.joblib` | 226,869 B | 是 | 顶层键 `cat_model, feature_cols, lgb_model_str, max_kickoff_utc, med, model_name, mu, prior_uses_multi_1x2, rule, schema_version, sd, theta_l2_120, train_matches, trained_at_utc`；55 特征；模型名 `ww_win_dd_v34_ens_55f`，7673 场。含 LightGBM + CatBoost + 线性头所需参数。 |
| jc_big5_2x1 | `model/artifacts/addons/jc_big5_lin_avg.joblib` | 5,737 B | 是 | 顶层键 `feature_cols, max_kickoff_utc, med, model_name, mu, prior_uses_multi_1x2, rule, schema_version, sd, thetas, train_matches, trained_at_utc`；55 特征；模型名 `jc_big5_v34_lin_avg_55f`，7673 场，线性七档头。 |
| zc_leadgen | `model/artifacts/addons/zc_leadgen_base.joblib` | 3,688 B | 是 | 顶层键 `hist_rj9_multi, hist_sfc14_h0, max_sale_end, med, model_name, mu, rj9_top50_threshold, rule, schema_version, sd, sfc14_top50_threshold, tau, theta, train_matches, trained_at_utc, window`；模型名 `zc_leadgen_v34_5feat_oof`，8843 场，独立轻量头。 |

Early 与 Live 包均含两个 seed 组件、权重各 `0.5`；六视角 `L6d/L6c/L3c/L7d/Lfh/L1c`，六族 `lin_reg/cls_bt/krr_nys/lgb_reg/xgb_reg/lgb_cls`。Early 内部融合实测为 `F1_tree75`：树族各 `0.25`，其余三族各 `1/12`；Live 内部为 `F0_eq6`：六族各 `1/6`。两者 bundle 都含 `mkt_zcal`、`ref_scales` 分数字段/标尺能力；这不是额外监督概率校准模型。

外部 `active.prob_head_path`：`model/artifacts/prob_heads/h0_f2_live_v33_closing_j1.joblib`，2,159 B，可加载，键为 `schema_version, head, metadata`，头类型 `SettlementProbabilityHead`。metadata 标注 live、J1 closing RawOOF、基座 v33、特征 `foul_supply_demand_edge`、cutoff `2026-12-13T20:40:00.640451+00:00`、最大标签可用时刻 `2026-12-03T22:30:00+00:00`。当前 active 的 `vip_policy=early_live_consensus`，故此 legacy prob head 虽被 active 路径引用并受保护，不能据存在性推定它参与当前 VIP 线上判定。

## M0.04 主仓物理资产清单

下方表自动按所有文件递归统计目标一级/二级目录，含隐藏目录及文件；只统计普通文件字节数，不读内容。最近修改时间为本地时区。D05=是表示该项含原始付费事实、生产档案、冻结/回滚基线或可能不可重建证据；D05=否表示从现有证据看可重建/属运行缓存，不构成删除许可；未知项按保护处理。

| 主仓子树 | 处置建议 | D05保护 | 依据、恢复路径与建议 |
|---|---|---|---|
| `data/europe_football.sqlite3` 与 WAL | KEEP | 是 | 主事实库及生产/采集事实；DB 文件约 4.23 GB，WAL 约 5.26 MB（扫描时增长）。按现有源同步/受保护备份恢复；未验证备份介质与恢复演练，迁移前先核账与恢复。禁止触碰数据库。 |
| `data/jingcai_lottery.sqlite3`、`data/isolated/jingcai/` | KEEP | 是 | JC 销售批次/赔率硬依赖及隔离彩票库；保留原文件与本地来源，恢复入口/一致性须单独验证。 |
| `data/raw/` | KEEP | 是 | 原始来源输入；其中 `salimt` 约 70.7 MB、`clubelo` 约 11.1 MB、`titan_schedules` 约 5.25 MB；原始源可追溯性优先，按来源原样归档并核验补采权限。 |
| `data/reference/` | MIGRATE | 否 | 可从权威映射/人工校验重建，但须保留差异证据；导入 V4 标准实体映射前校验。 |
| `data/runtime/` | REBUILD / UNKNOWN | 部分是 | cache、临时 pytest 文件可重建；browser profile / 身份映射文件可能包含运行态或人工积累，未逐项判明前按 UNKNOWN 保护。不得批量清理。 |
| `model/artifacts/runs/prod-v34-*`、`prod-v30-*` | KEEP | 是 | 当前 Early/Live 冻结锁包与回滚包；SHA 已核验匹配。按 active 路径原位恢复并重新核 SHA。 |
| `model/artifacts/addons/`、`prob_heads/` | KEEP | 是 | active 锁定 WW/JC/ZC 六线依赖及 legacy 概率头；核对 active SHA（概率头无 active SHA 字段）；保留冻结身份与读取验证。 |
| `model/artifacts/datasets/` | REVALIDATE | 是 | 24 文件、468.8 MB；含运行/研究输入候选，须逐文件对应配方、snapshot/hash、回滚与 RawOOF 依赖，未完成前保护。按数据源和构建版本重建仅作为经验证恢复方案。 |
| `model/artifacts/predictions/` | KEEP / REVALIDATE | 是 | 预测产物可支撑生产对账或结算审计；逐文件识别是否正式实际档案，建立产品/日期映射后再决定迁移。 |
| `model/artifacts/cache/` | REBUILD | 否 | 346.4 MB，含 714 个 checkpoint 文件、约 228.0 MB；若确认无正式引用，可由数据集/特征构建重建。现阶段只标候选，不删除。 |
| `model/artifacts/runs/` 其他版本及 `releases/` | ARCHIVE / REVALIDATE | 部分是 | 非 active 训练/发布包可能是复现基线；核对 registry、研究报告、回滚引用及恢复可用性后归档。不得因旧版本标签删除。 |
| `research/experiments/` | REVALIDATE / ARCHIVE | 是 | 约 19.35 GB、6654 文件；混有 RawOOF、窗口产物、关键原始证据及可重建中间件。优先按 H03–H05/Q/manifest 与有效能力依赖登记，保留不可重建证据和被引用输入；明确可重建缓存可列后续白名单候选。 |
| `research/audits/`、`manifests/`、`runs/` | KEEP / MIGRATE | 是 | 审计、身份清单与运行收据是恢复/追溯索引；迁移到 V4 evidence/manifest 仍需保留来源路径、hash 与关联研究问题。 |
| `output/` | KEEP / REVALIDATE / ARCHIVE | 部分是 | 约 49.2 MB，混有正式每日推荐、studio 冻结输出、DB001证据和可重建 CSV 导出；正式票面/预测/结算、审计报告保护，其余按源生成脚本和引用关系重建或归档。 |
| `output/logs/`、`logs/` | ARCHIVE / UNKNOWN | 部分是 | 同步/backfill 与队列日志可能是唯一失败/恢复证据；先索引来源、任务、时间区间及是否被问题引用，保留有证据价值的日志。不可将“日志”一概认作缓存。 |

### 一级/二级目录物理统计

| 目标根 | 子目录层级 | 文件数（子树递归） | 字节 | 最近修改（本地） |
|---|---:|---:|---:|---|
| `data` | 根目录 | 7531 | 4,717,298,852 | 2026-12-19 00:35:23 |
| `data\isolated` | 1 | 2 | 1,587,032 | 2026-12-03 12:03:48 |
| `data\raw` | 1 | 188 | 105,252,847 | 2026-12-18 21:37:26 |
| `data\reference` | 1 | 7 | 358,717 | 2026-12-17 09:51:45 |
| `data\runtime` | 1 | 7327 | 255,960,160 | 2026-12-18 22:18:52 |
| `data\isolated\jingcai` | 2 | 2 | 1,587,032 | 2026-12-03 12:03:48 |
| `data\raw\clubelo` | 2 | 1 | 11,057,235 | 2026-12-15 16:01:41 |
| `data\raw\eloratings` | 2 | 11 | 502,732 | 2026-12-04 16:51:24 |
| `data\raw\salimt` | 2 | 4 | 70,741,694 | 2026-11-26 16:19:21 |
| `data\raw\titan_schedules` | 2 | 52 | 5,245,503 | 2026-12-07 16:18:09 |
| `data\runtime\_pytest_tmp` | 2 | 684 | 20,122,192 | 2026-12-17 19:41:49 |
| `data\runtime\cache` | 2 | 2 | 95,958 | 2026-12-14 10:05:27 |
| `data\runtime\logs` | 2 | 6 | 9,239 | 2026-12-18 09:15:34 |
| `data\runtime\ref_counterfactual_20261214` | 2 | 27 | 2,983,647 | 2026-12-14 10:21:22 |
| `data\runtime\titan_browser_profile` | 2 | 6566 | 225,764,863 | 2026-12-07 20:53:36 |
| `model/artifacts` | 根目录 | 792 | 1,183,212,246 | 2026-12-15 05:29:11 |
| `model\artifacts\addons` | 1 | 3 | 236,294 | 2026-12-14 23:35:51 |
| `model\artifacts\cache` | 1 | 722 | 346,376,726 | 2026-12-14 21:59:16 |
| `model\artifacts\datasets` | 1 | 24 | 468,847,196 | 2026-12-15 05:29:11 |
| `model\artifacts\predictions` | 1 | 16 | 79,096,630 | 2026-11-29 18:22:46 |
| `model\artifacts\prob_heads` | 1 | 3 | 6,446 | 2026-12-14 04:40:02 |
| `model\artifacts\releases` | 1 | 2 | 3,446 | 2026-12-06 03:27:16 |
| `model\artifacts\runs` | 1 | 22 | 288,645,508 | 2026-12-14 20:34:37 |
| `model\artifacts\weights` | 1 | 0 | 0 | — |
| `model\artifacts\cache\.leases` | 2 | 0 | 0 | — |
| `model\artifacts\cache\builder_ckpt` | 2 | 6 | 95,392,860 | 2026-12-14 21:59:16 |
| `model\artifacts\cache\checkpoints` | 2 | 714 | 228,029,354 | 2026-12-02 18:40:27 |
| `model\artifacts\cache\v31_clean_dataset` | 2 | 2 | 22,954,512 | 2026-12-05 02:40:12 |
| `model\artifacts\releases\prod-v32-early-20261206` | 2 | 1 | 1,725 | 2026-12-06 03:22:23 |
| `model\artifacts\releases\prod-v32-live-20261206` | 2 | 1 | 1,721 | 2026-12-06 03:27:16 |
| `model\artifacts\runs\clean-baseline-20261129-v24-v23` | 2 | 7 | 55,626,337 | 2026-11-29 14:43:53 |
| `model\artifacts\runs\prod-v24-early-20261129` | 2 | 1 | 18,211,819 | 2026-11-29 18:31:10 |
| `model\artifacts\runs\prod-v25-early-20261130` | 2 | 2 | 17,242,494 | 2026-11-30 21:03:46 |
| `model\artifacts\runs\prod-v30-early-20261202` | 2 | 1 | 17,152,049 | 2026-12-02 13:11:07 |
| `model\artifacts\runs\prod-v32-early-20261206` | 2 | 1 | 17,145,794 | 2026-12-06 03:22:23 |
| `model\artifacts\runs\prod-v32-early-20261206-clean` | 2 | 1 | 17,145,794 | 2026-12-06 21:52:32 |
| `model\artifacts\runs\prod-v32-live-20261206` | 2 | 1 | 17,810,423 | 2026-12-06 03:27:16 |
| `model\artifacts\runs\prod-v32-live-20261206-clean` | 2 | 1 | 17,795,837 | 2026-12-06 21:52:53 |
| `model\artifacts\runs\prod-v32b0-early-20261205` | 2 | 1 | 17,139,571 | 2026-12-05 20:13:14 |
| `model\artifacts\runs\prod-v33-early-20261207-c1` | 2 | 1 | 17,250,806 | 2026-12-07 23:22:23 |
| `model\artifacts\runs\prod-v33-live-20261207-c1` | 2 | 1 | 17,972,227 | 2026-12-07 23:25:14 |
| `model\artifacts\runs\prod-v33-live-20261214-c1-j1` | 2 | 1 | 18,092,182 | 2026-12-14 00:46:37 |
| `model\artifacts\runs\prod-v34-early-20261214` | 2 | 1 | 17,222,115 | 2026-12-14 20:31:28 |
| `model\artifacts\runs\prod-v34-live-20261214-j1` | 2 | 1 | 18,088,497 | 2026-12-14 20:34:37 |
| `model\artifacts\runs\shadow-v23-early-20261129` | 2 | 1 | 4,749,563 | 2026-11-29 18:31:12 |
| `research` | 根目录 | 6703 | 19,350,377,002 | 2026-12-15 23:49:16 |
| `research\audits` | 1 | 40 | 1,661,902 | 2026-12-15 23:48:57 |
| `research\decisions` | 1 | 0 | 0 | — |
| `research\experiments` | 1 | 6654 | 19,348,239,388 | 2026-12-15 23:49:16 |
| `research\manifests` | 1 | 2 | 5,412 | 2026-12-15 15:03:37 |
| `research\runs` | 1 | 1 | 3,447 | 2026-12-15 16:30:18 |
| `research\templates` | 1 | 4 | 1,092 | 2026-11-29 11:46:45 |
| `research\audits\V35_RESEARCH_RESET` | 2 | 19 | 473,427 | 2026-12-15 23:48:57 |
| `research\experiments\2026-11-29_audit_features` | 2 | 4 | 2,205 | 2026-11-29 11:47:03 |
| `research\experiments\2026-11-29_cadence_decay` | 2 | 4 | 127,586 | 2026-11-29 11:47:03 |
| `research\experiments\2026-11-29_challenger_pk` | 2 | 4 | 4,392 | 2026-11-29 11:47:03 |
| `research\experiments\2026-11-29_components` | 2 | 4 | 9,152 | 2026-11-29 11:47:03 |
| `research\experiments\2026-11-29_market_ablation_4groups` | 2 | 3 | 2,570 | 2026-11-29 11:47:03 |
| `research\experiments\2026-11-29_season_scope` | 2 | 3 | 1,862 | 2026-11-29 11:47:03 |
| `research\experiments\ENGINE-001_lossless_speed` | 2 | 6 | 17,619 | 2026-11-29 15:58:21 |
| `research\experiments\EXP-ADDON-ABLATION-TIME-TM` | 2 | 3 | 3,422,167 | 2026-12-14 02:05:47 |
| `research\experiments\EXP-JC-calibration` | 2 | 1 | 10,474 | 2026-12-03 12:03:48 |
| `research\experiments\EXP-JC-v1` | 2 | 5 | 53,689,730 | 2026-12-15 23:49:16 |
| `research\experiments\EXP-JC-v31` | 2 | 43 | 7,989,080 | 2026-12-15 23:49:16 |
| `research\experiments\EXP-JC-v32-FULL-ECO` | 2 | 21 | 8,183,649 | 2026-12-12 11:53:05 |
| `research\experiments\EXP-JC-V33-BIG5` | 2 | 62 | 26,975,644 | 2026-12-13 14:15:59 |
| `research\experiments\EXP-JC-V33-TTG` | 2 | 7 | 78,283 | 2026-12-10 01:44:00 |
| `research\experiments\EXP-M1-6MINES-SCREEN` | 2 | 2 | 85,336 | 2026-12-13 19:32:35 |
| `research\experiments\EXP-P5-01_strategies` | 2 | 6 | 1,167,322 | 2026-12-01 20:26:24 |
| `research\experiments\EXP-P5-02_early_vs_live_cadence` | 2 | 49 | 461,959,349 | 2026-12-12 23:57:48 |
| `research\experiments\EXP-P5-03_ablations` | 2 | 5 | 25,032 | 2026-12-01 20:26:24 |
| `research\experiments\EXP-P5-04_dist_challenger` | 2 | 4 | 14,799,044 | 2026-11-29 16:42:03 |
| `research\experiments\EXP-P6-01_deep_features` | 2 | 8 | 94,313 | 2026-11-29 22:23:05 |
| `research\experiments\EXP-P6-02_v25_monthly_pk` | 2 | 20 | 83,952,414 | 2026-12-12 23:57:48 |
| `research\experiments\EXP-P6-03_water_skew_ablation` | 2 | 8 | 28,150,982 | 2026-11-29 22:23:05 |
| `research\experiments\EXP-P6-04_v26_combo_verify` | 2 | 14 | 80,710,162 | 2026-11-30 01:13:12 |
| `research\experiments\EXP-P7-01_cross_mcat_and_tiers` | 2 | 6 | 52,610 | 2026-11-30 22:41:49 |
| `research\experiments\EXP-P7-02_water_decouple_screen` | 2 | 19 | 182,217,984 | 2026-11-30 23:40:25 |
| `research\experiments\EXP-P7-03_prob_calibrator` | 2 | 4 | 172,138 | 2026-12-01 13:02:15 |
| `research\experiments\EXP-P7-04_cross_line_robustness` | 2 | 4 | 48,252 | 2026-12-01 16:39:36 |
| `research\experiments\EXP-P7-05_derived_star_eval` | 2 | 9 | 69,095,906 | 2026-12-15 23:49:16 |
| `research\experiments\EXP-STAKE-EXPLORE` | 2 | 3 | 22,204 | 2026-12-03 23:23:03 |
| `research\experiments\EXP-T2-H0F2-LINEFIX` | 2 | 9 | 26,134,761 | 2026-12-14 11:22:43 |
| `research\experiments\EXP-T2-ZPEN-DRIFT-ABLATION` | 2 | 9 | 465,099 | 2026-12-14 11:18:56 |
| `research\experiments\EXP-T3-ADDONS-AUDIT` | 2 | 9 | 62,658 | 2026-12-14 14:27:46 |
| `research\experiments\EXP-T3-ENSEMBLE-WEIGHTS` | 2 | 9 | 4,649,039 | 2026-12-15 23:49:16 |
| `research\experiments\EXP-T3-HPARAM-FAMILIES` | 2 | 1089 | 642,371,719 | 2026-12-14 13:22:42 |
| `research\experiments\EXP-T3-J1-CLOSING-SIGMA` | 2 | 440 | 1,629,233,347 | 2026-12-14 18:23:03 |
| `research\experiments\EXP-T3-SKEW-ROBUSTNESS` | 2 | 264 | 1,536,620,435 | 2026-12-14 17:04:19 |
| `research\experiments\EXP-T3-V34-FUSION` | 2 | 437 | 1,638,331,633 | 2026-12-14 14:46:04 |
| `research\experiments\EXP-V30-early-dewater` | 2 | 45 | 539,257,517 | 2026-12-02 21:01:48 |
| `research\experiments\EXP-V30-live-ab` | 2 | 14 | 20,810,126 | 2026-12-02 21:01:48 |
| `research\experiments\EXP-V30-upgrade-verify` | 2 | 49 | 133,574,850 | 2026-12-12 23:57:48 |
| `research\experiments\EXP-V31-derived-nb-fix` | 2 | 3 | 32,708,280 | 2026-12-02 20:38:38 |
| `research\experiments\EXP-V31-DIAGNOSTICS` | 2 | 11 | 255,284 | 2026-12-05 00:00:28 |
| `research\experiments\EXP-V31-HARVEST` | 2 | 4 | 6,753 | 2026-12-12 23:57:48 |
| `research\experiments\EXP-V31-PIPELINE` | 2 | 33 | 53,238,748 | 2026-12-04 15:18:36 |
| `research\experiments\EXP-V31-WAVE1` | 2 | 10 | 19,042,570 | 2026-12-04 18:03:04 |
| `research\experiments\EXP-V31-WAVE1B` | 2 | 4 | 4,762,802 | 2026-12-04 21:02:19 |
| `research\experiments\EXP-V31-WAVE2-BASELINE` | 2 | 69 | 198,723,580 | 2026-12-15 23:49:16 |
| `research\experiments\EXP-V31-WAVE3-CARDS` | 2 | 9 | 1,175,352 | 2026-12-15 23:49:16 |
| `research\experiments\EXP-V31-WAVE4-PK` | 2 | 30 | 233,706,964 | 2026-12-05 09:49:08 |
| `research\experiments\EXP-V31-ZERO-RETRAIN` | 2 | 5 | 120,577 | 2026-12-05 00:03:47 |
| `research\experiments\EXP-V32-FAST-LAB` | 2 | 26 | 204,680 | 2026-12-05 22:18:55 |
| `research\experiments\EXP-V32-L2-COMBO` | 2 | 18 | 48,849,134 | 2026-12-05 23:11:02 |
| `research\experiments\EXP-V32-L3-PK` | 2 | 339 | 2,024,950,293 | 2026-12-06 01:06:01 |
| `research\experiments\EXP-V32-LUPI-PROBE` | 2 | 3 | 9,950 | 2026-12-03 23:26:52 |
| `research\experiments\EXP-V32-P04-CLEAN-VERIFY` | 2 | 4 | 5,765,305 | 2026-12-12 23:57:48 |
| `research\experiments\EXP-V32-RETRAIN-CADENCE` | 2 | 4 | 9,941 | 2026-12-05 20:24:38 |
| `research\experiments\EXP-V32-W1-BASELINE` | 2 | 267 | 1,504,599,518 | 2026-12-05 19:55:44 |
| `research\experiments\EXP-V32-W2-SCREEN` | 2 | 17 | 32,337,488 | 2026-12-05 21:16:28 |
| `research\experiments\EXP-V32-W4-STRATEGY` | 2 | 11 | 151,700 | 2026-12-06 02:18:23 |
| `research\experiments\EXP-V33-AUDIT` | 2 | 3 | 19,726 | 2026-12-07 19:47:59 |
| `research\experiments\EXP-V33-C0-C1` | 2 | 572 | 2,147,209,011 | 2026-12-08 23:35:05 |
| `research\experiments\EXP-V33-CAT-DECAY` | 2 | 451 | 1,245,971,792 | 2026-12-07 01:37:41 |
| `research\experiments\EXP-V33-CLEAN-REBASE` | 2 | 182 | 597,842,907 | 2026-12-14 04:40:02 |
| `research\experiments\EXP-V33-DIAG` | 2 | 2 | 89,833 | 2026-12-06 21:55:48 |
| `research\experiments\EXP-V33-F2-F5-L3-PK` | 2 | 291 | 1,360,105,119 | 2026-12-07 00:21:49 |
| `research\experiments\EXP-V33-FAST-LAB` | 2 | 1 | 1,884,006 | 2026-12-06 11:02:16 |
| `research\experiments\EXP-V33-M2-CLEAN` | 2 | 47 | 19,080,058 | 2026-12-08 23:11:59 |
| `research\experiments\EXP-V33-M2-FULL20` | 2 | 48 | 106,781,670 | 2026-12-08 17:08:45 |
| `research\experiments\EXP-V33-MEMBER-BOARD` | 2 | 8 | 35,829 | 2026-12-07 03:01:26 |
| `research\experiments\EXP-V33-ODDS-SHIFT` | 2 | 421 | 1,477,257,400 | 2026-12-14 04:36:51 |
| `research\experiments\EXP-V33-OVERNIGHT` | 2 | 385 | 275,135,249 | 2026-12-12 23:57:48 |
| `research\experiments\EXP-V33-PROB-HEAD` | 2 | 2 | 44,182 | 2026-12-07 19:44:42 |
| `research\experiments\EXP-V33-RETRAIN-CADENCE-FINAL` | 2 | 4 | 30,637 | 2026-12-07 04:25:36 |
| `research\experiments\EXP-V33-SECONDARY-CORNER` | 2 | 6 | 8,584,905 | 2026-12-07 03:15:18 |
| `research\experiments\EXP-V33-STRATEGY-LAB` | 2 | 3 | 52,356 | 2026-12-06 10:03:20 |
| `research\experiments\EXP-V33-WATER-GATE` | 2 | 4 | 2,736,793 | 2026-12-15 23:49:16 |
| `research\experiments\EXP-V34-ADDON-DENOISE` | 2 | 7 | 8,509,685 | 2026-12-14 22:23:35 |
| `research\experiments\EXP-V34-AWAY-CORNER-FLOOR` | 2 | 3 | 55,467 | 2026-12-15 05:16:24 |
| `research\experiments\EXP-V34-CROSS-MARKET-L1` | 2 | 4 | 23,561 | 2026-12-15 11:36:55 |
| `research\experiments\EXP-V34-DRIFT` | 2 | 18 | 8,027,838 | 2026-12-13 09:47:51 |
| `research\experiments\EXP-V34-E1-CARD-ATTRIB` | 2 | 3 | 7,923,403 | 2026-12-13 14:03:29 |
| `research\experiments\EXP-V34-E2-CONTRACT` | 2 | 3 | 2,850,276 | 2026-12-13 11:46:31 |
| `research\experiments\EXP-V34-EARLY-VOLUME` | 2 | 3 | 49,091 | 2026-12-15 11:39:22 |
| `research\experiments\EXP-V34-HEALTH-AUDIT` | 2 | 3 | 28,535 | 2026-12-14 22:20:21 |
| `research\experiments\EXP-V34-J1-SIGMA-BRACKET` | 2 | 2 | 18,221 | 2026-12-14 19:47:35 |
| `research\experiments\EXP-V34-M2-EXPLORE` | 2 | 312 | 93,187,482 | 2026-12-15 08:49:06 |
| `research\experiments\EXP-V34-NORTHSTAR-VERIFY` | 2 | 10 | 1,373,883 | 2026-12-15 23:49:16 |
| `research\experiments\EXP-V34-OPPORTUNITY-GATE` | 2 | 4 | 361,175 | 2026-12-14 23:03:05 |
| `research\experiments\EXP-V34-V32-CANONICAL-AUDIT` | 2 | 212 | 610,222,214 | 2026-12-14 20:21:36 |
| `research\experiments\EXP-V35-L2-SCREEN` | 2 | 3 | 12,137 | 2026-12-15 11:37:49 |
| `research\experiments\EXP-V35-M1M2-POLICY-AUDIT` | 2 | 5 | 3,071,834 | 2026-12-15 23:49:16 |
| `research\experiments\EXP-V35-P1-L1C` | 2 | 3 | 185,695 | 2026-12-15 15:40:07 |
| `research\experiments\EXP-V35-VIEW-SLIM` | 2 | 3 | 93,314 | 2026-12-15 15:47:26 |
| `research\experiments\EXP-V35-W12-POLICY-AUDIT` | 2 | 4 | 872,277 | 2026-12-15 22:00:14 |
| `research\experiments\EXP-V35-ZERO-RETRAIN-PROBES` | 2 | 5 | 52,205 | 2026-12-15 14:43:38 |
| `research\experiments\EXP-V40-CARD-COUNT` | 2 | 4 | 97,325 | 2026-12-13 14:59:49 |
| `research\experiments\EXP-ZC-v1` | 2 | 14 | 6,672,459 | 2026-12-15 23:49:16 |
| `research\experiments\EXP-ZC-v2` | 2 | 5 | 1,972,272 | 2026-12-15 23:49:16 |
| `research\experiments\EXP-ZC-V33` | 2 | 19 | 4,486,660 | 2026-12-15 23:49:16 |
| `research\experiments\EXP-ZC-V34-55F-SWAP` | 2 | 3 | 33,342 | 2026-12-15 11:38:26 |
| `output` | 根目录 | 111 | 49,247,460 | 2026-12-19 00:35:14 |
| `output\benchmarks` | 1 | 14 | 392,533 | 2026-12-18 15:32:59 |
| `output\logs` | 1 | 7 | 723,071 | 2026-12-19 00:35:14 |
| `output\studio_feed` | 1 | 36 | 890,047 | 2026-12-17 10:10:34 |
| `output\v2_monitor` | 1 | 2 | 31 | 2026-12-01 20:18:13 |
| `output\zc_flags_20261212` | 1 | 12 | 266,306 | 2026-12-12 15:32:20 |
| `output\五大联赛` | 1 | 3 | 6,124,902 | 2026-12-04 16:52:46 |
| `output\分析基础` | 1 | 14 | 19,361,837 | 2026-12-18 21:22:28 |
| `output\历史基座` | 1 | 1 | 8,440,616 | 2026-12-15 15:17:14 |
| `output\次级联赛` | 1 | 3 | 553,441 | 2026-12-04 16:52:46 |
| `output\每日推荐` | 1 | 13 | 517,759 | 2026-12-05 13:57:25 |
| `output\赛程与阵容` | 1 | 5 | 11,721,400 | 2026-12-18 21:20:29 |
| `output\benchmarks\v4_db_001` | 2 | 14 | 392,533 | 2026-12-18 15:32:59 |
| `output\studio_feed\audit_backup_20261212` | 2 | 4 | 242,565 | 2026-12-11 01:21:58 |
| `output\studio_feed\candidate_20261212` | 2 | 12 | 378,625 | 2026-12-12 13:19:39 |
| `output\studio_feed\lane_releases` | 2 | 6 | 3,704 | 2026-12-17 10:10:34 |
| `output\studio_feed\snapshots` | 2 | 11 | 241,789 | 2026-12-05 13:57:26 |
| `output\每日推荐\v2_tables` | 2 | 4 | 484,682 | 2026-12-04 18:44:03 |
| `logs` | 根目录 | 2 | 130,129 | 2026-12-04 08:59:36 |

## M0.02 H06 有效能力迁移清单（初版）

能力登记遵循 `v4/MASTER_PLAN.md` 的 L01–L14 定义；产品仍是五条独立配方，共享能力只登记一次。迁移为 V4 目标动作建议，须保留现役产品独立策略和现役安全门禁；不能从目录或模型存在性推定 V4 已上线。

| 能力 ID / 层级 | 有效能力与当前证据 | 现役源码入口 | 依赖产品 | 迁移处置与理由 |
|---|---|---|---|---|
| L01 数据 | 读主事实 SQLite、原始赛事/盘口/统计、TM/ESPN/Elo；JC/ZC另有销售批次与彩票源。缺源行为依 DEP01/H02 显式区分。 | `code/app/local_auto_refresh.py::run_refresh`；`code/app/cloud_scheduler.py`；`model/pipelines/predict_addons.py`；`model/core` 的 DB/来源读取 | Early、Live、WW、JC、ZC | MIGRATE：源适配/质量/事实合同成为共享底层，保留来源责任、JC隔离库与 ZC 官方赛果。SQLite 为权威事实（D55），派生不得覆盖原始。 |
| L02 时钟 | Early 18:55触发、19:00冻结窗口；Live按每场 kickoff−20m；ZC按停售前 3h−5m；结算按常规时间与成熟等待。 | `code/app/cloud_scheduler.py::build_plan/command_for`；`code/app/local_auto_refresh.py::run_refresh` | 五线 | MIGRATE：公共 Clock/Decision Context，产品时钟独立注册；不得用 J1 closing 代理真 T20，也不得将不同窗口合并。 |
| L03 特征 | Early 43列、Live 54列；WW/JC 55列；ZC 5个市场/Elo弱边输入。Live 增量含 XI/事件状态；add-on 含 xG/Elo/TM/历史。 | `model/features/v2_prematch.py::build_v2_prematch_rows`；`model/features/addon_features.py`；`model/pipelines/predict_addons.py` 中 `zc_features` | 五线 | MIGRATE：按 Clock 可用性和唯一公式迁移 Polars；冻结特征集合 ID。逐列等价与缺失语义先验收，未知不得静默填零（D57/D63/D73）。 |
| L04 样本 | 五大主线历史训练池 `all_20`；WW/JC各 7673 场，ZC 8843 场；Live J1 历史基准是 closing J1，不等于真 T20。 | `model/pipelines` 训练/数据集构建入口；`model/artifacts/datasets/` 的冻结 dataset；历史训练脚本须从调用链定位 | 五线 | REBUILD：按已确认 V4 新协议重建训练样本与窗身份，不默认继承旧 Parquet；旧数据保留供对照。 |
| L05 标签 | 进球/盘口预测与多市场目标；add-on胜平负/比分及彩票命中目标；settlement 以90分钟赛果/官方开奖。具体标签字段按训练入口逐配方登记，当前有待深入审计。 | `model/heads/goal_margin.py`；`model/heads/ww.py`；`model/heads/jc.py`；ZC 预测/结算入口；`code/app/predictions.py` | 五线 | REBUILD：迁移统一标签和常规时间结算合同；按真实输入及标签可用时刻重建，边界未核明前标待验。 |
| L06 视角 | 三主线锁包均实测六视角 `L6d/L6c/L3c/L7d/Lfh/L1c`；add-on 为固定特征矩阵头，ZC 独立5特征。 | `model/core` 模型执行/训练接口；主包组件 `bundle.views`；`model/pipelines/predict_addons.py` | Early、Live、WW、JC、ZC | MIGRATE：视角作为模型配方身份/可复用转换迁移；视角最优性按新协议重验，不把旧冠军定义为 V4终态。 |
| L07 模型 | 主线6族 `lin_reg/cls_bt/krr_nys/lgb_reg/xgb_reg/lgb_cls`；WW LightGBM+CatBoost+线性；JC线性七档；ZC独立轻量头。 | `model/core/serving.py`；`model/heads/ww.py`、`jc.py`、`goal_margin.py`；`model/pipelines/predict_daily.py` | 五线 | MIGRATE：复用原生算法与已有 WW/JC/ZC 独立头；遵守 D17，模型族挑战按研究证据另行裁决。 |
| L08 训练 | 锁包两组件 seed 权重各0.5；主线训练截止 Early 12/03、Live 12/07；early decay=1、live `skew_jitter_sigma=0.008`；配方/训练流水线需进一步核配置全量超参。 | `model/pipelines/` 的训练入口、`model/core/serving.py::save/load_v2_model_package`；`research` 训练运行收据 | 五线 | MIGRATE：迁移统一训练引擎、配置身份、窗/seed/预算收据；只按依赖重训，保持 V3.4 冻结包只读。 |
| L09 融合 | 主线两 seed 各0.5；Early `F1_tree75` 树族75%，其余三族等分；Live `F0_eq6` 六族等权。WW/JC/ZC有自有头，不可共用主线冠军。 | `model/core/serving.py` 与主线 bundle `components[].bundle.family_weights`；add-on `score_ww_probs/score_jc_probs` | 五线 | MIGRATE：统一融合算子并做数值等价；按产品分别配置，WW/JC/ZC 保留独立融合定义。 |
| L10 校准 | 主线包含 `mkt_zcal/ref_scales`；active另指 legacy Live 概率头，但 active VIP 策略为 early/live consensus；ZC 独有 med/mu/sd/theta缩放。 | `model/core/serving.py`；`model/heads/goal_margin.py`；`model/pipelines/predict_addons.py`；`model/registry/deployment.py` | 五线 | MERGE：共享分数标准化/校准接口，保留产品专属参数；prob head 属 legacy 资产，先证实新调用需求再接入，禁止隐式复活。 |
| L11 策略 | Big5 all_20 与分轨门槛、每场最多1单、早盘推算角降级；Live客队角补漏；WW胜/双平；JC官方赔率二串一；ZC任9/任14冻结票。 | `model/core/selector.py`；`model/pipelines/predict_daily.py`；`model/pipelines/predict_addons.py`；`model/heads/jc.py` | 五线 | MIGRATE：迁移共享资格/排序/选单算子，各线配置单独保留；保持 Early/Live/WW/JC/ZC规则，不建重复裁决。 |
| L12 风控 | 市场准入、水位门槛、候选池、单场上限、Live 补漏阈值、VIP 双确认、ZC 票池预算/阈值、冻结后不重算。 | `model/core/selector.py`；`model/registry/deployment.py`；`model/pipelines/predict_addons.py`；`code/app/local_auto_refresh.py` | 五线 | MERGE：将分散门禁收敛为公共校验与独立产品配置；真实旧规则为等价基线，任何阈值变化须独立研究/批准。 |
| L13 评估 | 预测分数、选择/票面与90分钟结算分层；冻结 R0 Early714 / Live1382复放存在，但独立生产逐键 A/A 仍缺。 | `model/core/selector.py`；`code/app/predictions.py::settle_v2_decisions/settle_addons/settle_zc`；`v4/eval_protocol.py`（V4初版） | 五线 | MIGRATE：共享结算与六维评估，先补真生产逐键/逐票 A/A；历史指标只作冻结对照，不能代替新协议验收。 |
| L14 发布 | active 锁包 SHA、回滚包、部署解析；每日快照/JSON/CSV发布；ModelScope发布产物。V4当前 offline_only，未切生产。 | `model/registry/deployment.py::resolve_deployed_package`；`code/app/local_auto_refresh.py`；`code/app/publish_to_modelscope.py`；`v4/manifest.py` 初版 | 五线 | MERGE：形成单一冻结身份、manifest、发布/回滚路径；五线独立发布审批，生产与研究隔离，未授权不切流。 |

## 当前缺口与后续边界

- 已完成 M0.01 锁包内部结构核验（6/6 SHA 匹配，内容可解包）及 M0.04 本机磁盘一级/二级物理统计；M0.02 H06 为结合 H02 与实包结构的注册初版，不等同逐条全源码依赖验收。
- 多数资产子目录统计仅反映物理规模，研究文件尚未逐个对齐 `research/ledger.csv`、manifest 和动态读取路径；H03–H05及恢复演练仍需补齐后才可生成可靠清理白名单。
- `data/europe_football.sqlite3-wal` 在只读扫描期间继续变化；无需读写 SQLite 即能观察到活跃写入。此项记录为采样限制，不据此推断写入进程身份或完整数据快照一致性。
- 在任何未来审批清理前，需先确认主仓/现役生产分支边界、逐文件依赖、D05 分类、恢复副本及抽样恢复；本报告不批准 `DELETE`。
