# Big5 Live：切流前核验与原路回滚（2026-12-30）

**当前不切。** 已在本机独立分支验过正式权重、选单、原始波次旁路及临时指针回滚；未在隔离 Linux 2C2G 上形成“原始波次 → 54 列独立时间证据 → 首选/空单 → 发布读回 → 回滚读回”的联合回执。没有这份回执，CLI 拒绝 switch。此次改动不改变 active.json、Early、WW、JC、ZC。

## 这条线实际运行什么

- 入口：原有 `app.cloud_scheduler` 的 live 子进程 → `model.pipelines.predict_daily.run_daily_v2`。只有 `prod_live` 显式指向本包的内容哈希才走新适配器；默认仍是 V3.4。缺真实输入时拒绝当前波，不悄悄换成别的模型出单。
- 双树：5 种子 ×（LGBM + XGB），合法五态等权；牌盘替换为固定线性先验与残差 XGB；全池镜像后只走已有的 `select_v4_online`。固定条件：单位期望严格大于 0.06，可执行港水不低于 0.70，过去 60 天**已成熟**的每波每场最佳机会取 70% 分位，等于分位可入；可见场数 ×30% 向上取整，至少 2，无固定 5 单上限。历史绑定当前配方，不能覆盖此前波次已发布的首选。
- 冻结验证：`verification/live_cutover.py` 对清单和每份文件校验 SHA、顺序和时间；10 个基础权重 + 历史先验 1 份、牌头 2 份和 F14 完整；列 54、拟合截止严格早于 2026-07-01、暴露季训练行 0。F14 原件和 schema 来自另一个受验目录，**没有借用该目录的旧模型权重**。本次不需要补跑训练。
- 单一广告牌和发布路径沿用现役。原始归档只在 `V4_M06_ARCHIVE_ROOT` 非空时开启，`V4_M06_ARCHIVE_SPOOL` 建议放独立持久盘；全池原始 JSON、采集 UTC、原生/推算双边、首发及裁判分别保存；晚于 T−20 的版本不回填，空/单边照实保留，首次可见时间不明即 UNKNOWN。源采集延迟不等于严格 T−20 当时可用。

## AGY 在正式切换前

1. 暂不改现役指针。校对交付 commit、54F 清单与三个冻结 SHA，CPU 单线程、`PYTHONPATH=code:.`。先在只读资产上执行：
   ```sh
   export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
   export PYTHONPATH=code:.
   python -u -B -m scripts.v4_live_cutover verify --assets "$ASSETS"
   python -u -B -m scripts.v4_live_cutover_parity --assets "$ASSETS" --sample-rows 480
   ```
   越权或缺件先补原冻结字节；不要替换同名包或重训。第二个命令仅用于有指定 Dev 包和科研依赖的本机，绝不在生产机运行研究对照。
2. **采集交接未验通。** 让实际采集端按波 UTC Unix 纳秒发布 `V4_LIVE_INPUT_ROOT/<ns>/`：从原始观测生成 `matches.json`、`current.parquet`、当日先前决策的 `day_prefix.parquet`、同配方 `mature_history.parquet` 及 `proof.json`。`packet.json` 保存这些文件的 SHA、销售日内此前的已出单身份、当前配方、F14、计划时间、逐场 roster；文件落稳后，最后原子发布只含 manifest SHA 的 `packet.ready`。每行按 `match_id/opportunity_key` 提供各字段的原始来源与首次/实际已知时间，不得从 feature 表逆填证据。启动适配器需要 `V4_LIVE_ASSETS_ROOT` 和 `V4_LIVE_CHECKPOINT`，调度器提供当波 `CLOUD_SCHEDULED_AT_UTC`、`V4_LIVE_WAVE_FIXTURES`。已有代码是验证及消费端，**不是已安装的源采集生产者**。
3. AGY 在真正隔离的 Linux 2C2G 环境核验正常、无合法机会、漏/迟到快照、部分归档失败、并发触发及隔离发布端回滚读回。观测 RSS/CPU、swap、真实锁等待、超时、积压、前后五线哈希；现役五线不作为试验目标。对照发布选单的 `pick_id/line/hk_odds/stake_units`、已发布的当日波次、按同一 run 追加的结算；如果最新看板还是错误产物，仅换回模型指针不会自动恢复旧看板，必须单独回滚该线的不可变发布目标。旁路 raw 事件与预测分别按原始证据产生摘要，通过计划波次关联；不把单条 raw 或发布事件当候选/资格/排序/结算全链证据。
4. 实机验收通过并经 Owner 同意后，生成独立签审的 `live_cutover_acceptance_v1`：`release/pointer_before/sequence_sha256` 锁定原件，`environment=isolated_linux_2c2g`，以及 `strict_t20_raw,reconciled_prefix,actual_publish_readback,normal_empty_missing,rollback_readback,resource_pass`。这些是**必须有底层回执**的声明，不能自填 true 冒充验收。
5. 正式操作时先停止新调度，等活动波次完毕，保留当前 immutable 看板 revision/五线指针/文件 SHA/属主权限，备份不覆盖。只有 AGY 在获批后才使用以下命令；不用 Shadow，不写其余四线：
   ```sh
   python -u -B -m scripts.v4_live_cutover switch --assets "$ASSETS" --pointer "$ACTIVE" --backup "$NEW_BACKUP" --expected "$V34_SHA" --scheduler-lock "$EXACT_SCHEDULER_LOCK" --preflight "$ACCEPTANCE" --preflight-sha "$INDEPENDENTLY_APPROVED_SHA"
   # 如需回退，停止新波次，EXPECTED 为刚才读回的 V4 指针文件 SHA：
   python -u -B -m scripts.v4_live_cutover rollback --assets "$ASSETS" --pointer "$ACTIVE" --backup "$NEW_BACKUP" --expected "$V4_POINTER_SHA" --backup-sha "$V34_SHA" --scheduler-lock "$EXACT_SCHEDULER_LOCK"
   ```
   同盘原子更新，复核存档哈希、其他键/四线 unchanged；恢复定时器，核对下一波不重复发单及真实远端读回。遇合法质量非零、缺永久来源、历史不全、资源失守或发布读回不符则停止，不用训练补数据。

## 本机证据

- 12 场 408 个历史机会（192 球、192 角、24 牌）+ 原冻结权重，逐行与独立科研预测比较，最大五态绝对误差 0，非法质量 0；Windows 双核亲和，不限 RAM，纯新模型预测 **0.70 秒**，读取验证+两实现对照 **4.50 秒**，峰值 **497.2 MiB**；不等于线上波次耗时或 2GiB 限额验收。无训练，无发布。
- 真历史波次 `3327390000`：T−20 为 12-20 19:40Z；Bet365 19:25:22Z 全 20 盘 40 边，ESPN 19:25:17Z 双边 11 人且源端标记 confirmed，API-Football 19:25:27Z 有裁判但没有首发。另一场 `2924361578` 保留 18 个原生边、22 个推算边；仅裁判的记录不算 XI。
- 任务目录 outputs：`tests-recheck.txt`、`parity-final.json`、`raw-xi-summary.json`、`raw-demo-summary.json`。模拟输入登记/投影及文件 CAS 与真实权重回放分开，不能拼成已验证真实现场全链。
