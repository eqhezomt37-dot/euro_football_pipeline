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

- 对照 [来源矩阵](20261220_m201_source_matrix.md) 检查本机工作树配置入口、环境变量名称存在性及权限入口；没有发现本机部署 `.env`、`config`、`v4_context_stage` 或相应环境变量/计划任务。只检查名称和存在性，不读取或输出密钥值。
- 本地找到脱敏 ECS 回流收据：`output/v4/m0-06-ecs-return/snapshots/early_2026-12-12.csv`、`output/v4/m0-06-ecs-return/snapshots/live_2026-12-12.csv` 及该目录 README。它们可证明回流样本存在，但无法证明完整线上部署配置、权限或采集环境变量已在本机映射。
- 因缺少本机部署配置实物，部署权限及全量变量核验仍为 `PARTIAL`。

## M1.07 清洁工作树复用：PASS

- `.gitignore` 已忽略 `docs/数据表结构与样本全览.cache.json`，本地文件内容未读写；清洁工作树源运行 ID `m107-reuse-clean-src-20261220b` 完成 Early 36/36 窗。源和复用目标收据 `code_sha` 均为 `f90cf6f0037e954a28f8f1a9c5afb1ccb4cd461c`，不含 `+DIRTY`。
- `--reuse-from` 正向验收门禁放行，目标收据复用源收据；输出状态为 `COMPLETED`。入口是 `python -B -u -m v4 screen --track early --asset-root D:\euro_football_pipeline --run-id m107-reuse-clean-src-20261220b`，其后以目标 run-id 执行 `--reuse-from m107-reuse-clean-src-20261220b`。
- 这是 `SCREEN_ONLY` 重放，没有做参数选择；流程内的 2026-27 数据仅是计划既有的参考窗，不作为调参依据或晋级结论。

## 总体验收

- M2.08 `PARTIAL`（模型字节 SHA 不同）；M2.09 `PASS`（三窗续跑及拒复用门禁）；M2.02 `PASS`（抽样及重复 ID）；M2.01 `PARTIAL`（部署配置证据缺失）；M1.07 清洁复用 `PASS`。
- 合入后全套无缓存回归：311 passed、42 subtests passed；`python -B -u -m v4 doctor` 返回 `CONFIG_OK_ONLY`。数据治理后最终回归见 `v4/HANDOFF.md` 对应记录。
