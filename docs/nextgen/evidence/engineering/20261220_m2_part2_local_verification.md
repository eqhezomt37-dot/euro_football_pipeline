# V4 M2 下半场本机真数据验收

- 日期：2026-12-20；分支：`refactor/v4-clean-architecture`。
- 生产 SQLite `D:\euro_football_pipeline\data\europe_football.sqlite3` 全程使用 `mode=ro`；训练复现产物写入隔离 scratch。未改 `active.json`，未向主库写入，未 `git push`。
- Dot 下半场合入提交：`7e6d248`；基线证据检查点：`1da0d9f`。

## M2.08 引擎：PARTIAL

- 数据集：`D:\euro_football_pipeline\model\artifacts\datasets\big5_v32_early1900_dataset.parquet`，SHA-256 `1c7a4d2e68be943c74ee920cf367545917e4cdc38bdf233249e6f61cc0a744af`。固定英超 AH 历史切片按赛季 2022-23 / 2023-24 / 2024-25 各 760 行，分别作为 train / cal-tail / predict；不含 2026-27。
- 可用时间切分有序：训练标签最大成熟时间 `2023-05-28T18:00:00Z`，cal-tail 最大成熟时间 `2024-05-19T17:30:00Z`，预测窗最早决策时间 `2024-08-16T11:00:00Z`。三份切片 SHA 分别为 `bb56523b1d70f5d9dd3d65ea05844af332ca01374692fe723fb900828a800cc1`、`bc99b9b9a04607732c00ca9384bb0a55c1ea937075fbc47234beea4b17ed30cc`、`3b81cf4b94fd75521a06316e2f2095a38f7b762d52dda44f3a8a7d1bc3940749`。
- 四层显式分离：原生模型分数、融合 `native_single_v1`、cal-tail 标准化 `cal_tail_std_v1`、概率映射 `logistic_v1`。固定 seed `37` 独立拟合两次，`fit_sha` 相同；760 行 raw score 最大绝对差 `0.0`，概率最大绝对差 `0.0`。
- 模型文件字节哈希不同：`ec0d0b66e32d4ff836cb1866056165204fdb9712cdbb41900bd638c8ac29896b` 与 `eafbc03eee946b562713cf41b255e64742494d8035e9beb0917dafcd2708bc4f`。因此数值与配方身份可复现，但模型字节级复现未通过；不把两者等同。

## M2.09 续跑执行器：PASS（3 窗范围）

- 使用冻结 OOF 派生的 2025-26 年 8、9、10 月三窗；计划 SHA `6cf162336045d55c2190e7c940546505689c3e37c7cd8d6d6e3297cae9a8bbd3`，固定 seed `37`。执行器与模型缓存均只写入隔离 scratch。
- 连续运行与“w2 第一次尝试抛出模拟中断后恢复”产生的 w1/w2/w3 `result.csv` 逐字节一致。w2/000001 终态 `CANCELLED`、`window_status=FAILED`；恢复后的 w2/000002 终态 `COMPLETED`、`window_status=DONE`，且 `fit_reused=true`。
- 改配置 seed 后复用拒绝；改写隔离拟合缓存 `cal_tail.json` 后复用拒绝。仅改 policy 参数运行时 `fit_calls` 增量 `0`。未用开放赛季调参。

## M2.02 赔率展开：PASS（抽样口径）

- 只读来源：`fixture_odds_history`、`fixture_odds`、`fixtures`、`match_links`。`v4.odds_expand.expand_5dollar_ticks` 将大 ID 保持为 `Int64`，UTC 时间、Decimal 四分之一盘口及结构/脏 tick 标记均按原值展开。
- `fixture_id=111088` 对账样本涵盖全场与半场 1x2 双边/三方价格、亚洲盘和半场大小盘；`fixture_id=4577340` 的 Bet365 亚洲盘有 112 条 tick，保留 2 条同刻异价记录并标 `conflicting_quote`，另将开球后的 tick 标为不可用于开球前决策。开球后标记不是删除记录。
- 重复 ID 主键 `3308019339` ↔ `2716010485`：只读主库中规范 ID 的亚洲盘历史为空，重复 ID 有 17 条；展开时归并为规范 ID `3308019339`，类型 `Int64`。相同逐笔键去重，同刻不同价保留并冲突标记。相关不变量见 `tests/test_v4_odds_expand.py`。
- 边界：目前验证的是指定真实抽样及重复 ID 链路，不代表全库每个市场的完整时间字段覆盖均已通过。

## M2.01 来源矩阵：PARTIAL

- 判定：**本机配置与入口 `PASS` / ECS 宿主机运行态 `PARTIAL`**。来源矩阵 37 个唯一仓库内链接路径在 V4 工作树均存在；对应路径在主仓 checkout 也存在。代码入口包括 `code/ingest/` 供应商采集器、`code/app/cloud_scheduler.py`、`code/app/local_auto_refresh.py`、`code/app/run_pipeline.py`，以及 `scripts/` 下本机至 ECS 导入/调度脚本。`code/app/install_daily_task.ps1` 是 Windows 计划任务安装入口，不证明任务已安装或启用。
- `.env` 键名状态仅对主仓 `D:\euro_football_pipeline\.env` 做本地只读核验；只解析键名及空值状态，未读取、打印或记录任何值：`FIVEDOLLAR_API_KEY`、`PITCHAPI_KEY`、`API_FOOTBALL_KEY`、`ODDSPAPI_API_KEY`、`MODELSCOPE_TOKEN` 均为 `present=true; non_empty=true`；`ALERT_SMTP_USER`、`ALERT_SMTP_PASS`、`ALERT_EMAIL_TO`、`CLOUD_SYNC_UPSTREAM`、`CLOUD_SYNC_SPORTTERY_ONSALE`、`CLOUD_RUN_ADDONS`、`CLOUD_SCORE_IDS`、`CLOUD_DB_PATH`、`CLOUD_STATE_PATH` 均为 `present=false; non_empty=false`。ESPN 本机采集代码未发现凭据环境变量读取。键存在不证明权限、额度、端点可用或运行配置已生效。
- 本机仓库未发现 `deploy/` 目录或 systemd/cron 单元副本。ECS 宿主机 `/etc/systemd/system/...` 的实际单元、覆盖配置、环境文件、启用状态和当前部署 SHA 本机不可见，必须远端核验；故不将仓库调度入口当作线上安装或运行证明。
- 只读抽查既有脱敏回流收据 `output/v4/m0-06-ecs-return/snapshots/early_2026-12-12.csv` 与 `live_2026-12-12.csv`：前者 5 行、后者 15 行；两份的 `lineup_source` 均非空且归属 ESPN/PitchAPI，`quote_origin` 均非空且标为 Bet365。仅验证了抽样字段结构及来源标签与矩阵一致，不证明完整供应商权限、全量覆盖或 ECS 当前运行态。

## M1.07 清洁工作树复用：PASS

- `.gitignore` 已忽略 `docs/数据表结构与样本全览.cache.json`，本地文件内容未读写；清洁工作树源运行 ID `m107-reuse-clean-src-20261220b` 完成 Early 36/36 窗。源和复用目标收据 `code_sha` 均为 `f90cf6f0037e954a28f8f1a9c5afb1ccb4cd461c`，不含 `+DIRTY`。
- `--reuse-from` 正向验收门禁放行，目标收据复用源收据；输出状态为 `COMPLETED`。入口是 `python -B -u -m v4 screen --track early --asset-root D:\euro_football_pipeline --run-id m107-reuse-clean-src-20261220b`，其后以目标 run-id 执行 `--reuse-from m107-reuse-clean-src-20261220b`。
- 这是 `SCREEN_ONLY` 重放，没有做参数选择；流程内的 2026-27 数据仅是计划既有的参考窗，不作为调参依据或晋级结论。

## 总体验收

- M2.08 `PARTIAL`（模型字节 SHA 不同）；M2.09 `PASS`（三窗续跑及拒复用门禁）；M2.02 `PASS`（抽样及重复 ID）；M2.01 `PARTIAL`（部署配置证据缺失）；M1.07 清洁复用 `PASS`。
- 合入后全套无缓存回归：311 passed、42 subtests passed；`python -B -u -m v4 doctor` 返回 `CONFIG_OK_ONLY`。数据治理后最终回归见 `v4/HANDOFF.md` 对应记录。
